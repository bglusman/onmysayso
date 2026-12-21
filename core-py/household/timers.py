"""Persistent SQLite-backed timer scheduler for household mode.

Stores pending timers in ``state_dir / "timers.sqlite"`` (table ``timers``: ``id, device_id, label, duration_s,
due_epoch, fired``) with ``WAL`` and ``synchronous=FULL`` so timers survive ``SIGKILL`` + restart. Before delivering a
``notify`` frame to connected idle client(s), the timer is atomically marked ``fired = 1`` in SQLite so it fires at
most once across restarts. If the owning device has no connected idle session when the timer comes due, it stays
unfired until the device next completes ``hello`` or finishes its active turn.

Off-the-record turns set ephemeral in-memory timers so nothing is written under ``state_dir``.

Each timer remembers who set it and under which visibility (``household`` for a normal turn, ``person`` for a private
one, never persisted for off-the-record). ``remaining`` returns only the timers a given ``Viewer`` may see, by the same
``Viewer.can_see`` rule as memory events: a hosted turn (non-local) never sees a private or off-the-record label, and a
guest or child turn never sees another tier's.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from librarian_memory.memory import Event, Viewer
from librarian_protocol import messages as m
from librarian_tools.logic import _norm_label, describe_duration

from household.llm import CancelHandle, TurnCancelled

log = logging.getLogger("core_py.timers")


class NotifyTarget(Protocol):
    """Minimal connection interface used to deliver timer notifications outside active turns."""

    @property
    def busy(self) -> bool: ...

    async def send_msg(self, msg: m.ServerMessage) -> None: ...


@dataclass
class _EphemeralTimer:
    timer_id: int
    device_id: str
    label: str
    duration_s: int
    due_epoch: float
    said_by: str
    visibility: str
    guest: bool


def _visible(viewer: Viewer, *, said_by: str, visibility: str, guest: bool, no_store: bool) -> bool:
    """The memory rule applied to a timer label: a timer is an event its setter made."""
    return viewer.can_see(Event(
        session_id="", said_by=said_by, kind="utterance", text="", visibility=visibility, no_store=no_store,
        guest=guest,
    ))


class PersistentTimerScheduler:
    """Asyncio due-epoch timer scheduler backed by SQLite under ``state_dir``."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        time_scale: float = 1.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.time_scale = time_scale
        self._clock = clock
        self._db_lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS timers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                label TEXT NOT NULL,
                duration_s INTEGER NOT NULL,
                due_epoch REAL NOT NULL,
                fired INTEGER NOT NULL DEFAULT 0,
                said_by TEXT NOT NULL DEFAULT '',
                visibility TEXT NOT NULL DEFAULT 'household',
                guest INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS timers_pending ON timers(fired, due_epoch);
        """)
        have = {str(r[1]) for r in self._db.execute("PRAGMA table_info(timers)")}
        for col, ddl in (("said_by", "TEXT NOT NULL DEFAULT ''"), ("visibility", "TEXT NOT NULL DEFAULT 'household'"),
                         ("guest", "INTEGER NOT NULL DEFAULT 0")):
            if col not in have:
                self._db.execute(f"ALTER TABLE timers ADD COLUMN {col} {ddl}")
        self._db.commit()
        self._ephemeral: dict[int, _EphemeralTimer] = {}
        self._next_ephemeral = -1
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closed = False
        self._conns: dict[str, list[NotifyTarget]] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}

    @property
    def started(self) -> bool:
        return self._started

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind to ``loop`` and schedule all pending (unfired) persisted timers."""
        if self._started or self._closed:
            return
        self._loop = loop
        self._started = True
        with self._db_lock:
            rows = self._db.execute(
                "SELECT id, due_epoch FROM timers WHERE fired = 0 ORDER BY due_epoch ASC"
            ).fetchall()
        for tid, due_epoch in rows:
            self._schedule_task(int(tid), float(due_epoch))

    async def shutdown(self) -> None:
        """Cancel in-memory wakeup tasks (leaving unfired timers intact in SQLite) and close SQLite."""
        self._closed = True
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with self._db_lock:
            self._db.close()

    # --------------------------------------------------------------------------------- connection tracking

    async def register_connection(self, device_id: str, conn: NotifyTarget) -> None:
        """Register a connected device after ``hello.ok`` and deliver any overdue unfired timers."""
        conns = self._conns.setdefault(device_id, [])
        if conn not in conns:
            conns.append(conn)
        await self.deliver_due(device_id)

    def unregister_connection(self, device_id: str, conn: NotifyTarget) -> None:
        conns = self._conns.get(device_id)
        if not conns:
            return
        if conn in conns:
            conns.remove(conn)
        if not conns:
            self._conns.pop(device_id, None)

    def _idle_targets(self, device_id: str) -> list[NotifyTarget]:
        return [c for c in list(self._conns.get(device_id, ())) if not c.busy]

    # --------------------------------------------------------------------------------- thread-safe tool API

    def set_timer(
        self,
        device_id: str,
        seconds: int,
        label: str = "",
        *,
        ephemeral: bool,
        said_by: str,
        visibility: str,
        guest: bool,
    ) -> int:
        """Schedule a timer for ``device_id`` (real seconds = ``seconds * time_scale``). Thread-safe.

        ``said_by``, ``visibility`` and ``guest`` say who may later see the label (see ``remaining``).
        """
        now = self._clock()
        clean_label = (label or "").strip() or describe_duration(seconds)
        due_epoch = now + (seconds * self.time_scale)
        if ephemeral:
            with self._db_lock:
                tid = self._next_ephemeral
                self._next_ephemeral -= 1
                self._ephemeral[tid] = _EphemeralTimer(tid, device_id, clean_label, seconds, due_epoch, said_by, visibility, guest)
        else:
            with self._db_lock:
                with self._db:
                    cur = self._db.execute(
                        "INSERT INTO timers(device_id, label, duration_s, due_epoch, fired, said_by, visibility, guest)"
                        " VALUES (?,?,?,?,0,?,?,?)",
                        (device_id, clean_label, int(seconds), float(due_epoch), said_by, visibility, int(guest)),
                    )
                    tid = int(cur.lastrowid or 0)
        self._schedule_from_any_thread(tid, due_epoch)
        return tid

    def cancel_all(self, device_id: str) -> int:
        """Cancel all unfired timers belonging to ``device_id``. Thread-safe."""
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                rows = self._db.execute(
                    "SELECT id FROM timers WHERE device_id = ? AND fired = 0", (device_id,)
                ).fetchall()
                cancelled.extend(int(r[0]) for r in rows)
                if rows:
                    self._db.execute("DELETE FROM timers WHERE device_id = ? AND fired = 0", (device_id,))
            eph_ids = [tid for tid, t in self._ephemeral.items() if t.device_id == device_id]
            for tid in eph_ids:
                self._ephemeral.pop(tid, None)
                cancelled.append(tid)
        self._cancel_tasks_from_any_thread(cancelled)
        return len(cancelled)

    def cancel_ids(self, tids: list[int]) -> None:
        """Cancel the given unfired timers (the ones one turn created). Thread-safe."""
        with self._db_lock:
            with self._db:
                real = [t for t in tids if t > 0]
                if real:
                    self._db.execute(f"DELETE FROM timers WHERE fired = 0 AND id IN ({','.join('?' * len(real))})", real)
            for tid in tids:
                if tid < 0:
                    self._ephemeral.pop(tid, None)
        self._cancel_tasks_from_any_thread(list(tids))

    def cancel_label(self, device_id: str, label: str) -> int:
        """Cancel unfired timers for ``device_id`` matching ``label``. Thread-safe."""
        want = _norm_label(label)
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                rows = self._db.execute(
                    "SELECT id, label FROM timers WHERE device_id = ? AND fired = 0", (device_id,)
                ).fetchall()
                ids = [int(r[0]) for r in rows if _norm_label(str(r[1])) == want]
                if ids:
                    placeholders = ",".join("?" * len(ids))
                    self._db.execute(f"DELETE FROM timers WHERE id IN ({placeholders})", ids)
                    cancelled.extend(ids)
            eph_ids = [
                tid for tid, t in self._ephemeral.items()
                if t.device_id == device_id and _norm_label(t.label) == want
            ]
            for tid in eph_ids:
                self._ephemeral.pop(tid, None)
                cancelled.append(tid)
        self._cancel_tasks_from_any_thread(cancelled)
        return len(cancelled)

    def remaining(self, device_id: str, *, viewer: Viewer) -> list[tuple[str, int]]:
        """Unfired timers for ``device_id`` that ``viewer`` may see, as ``(label, whole_seconds_left)``, soonest first."""
        now = self._clock()
        out: list[tuple[str, int]] = []
        with self._db_lock:
            rows = self._db.execute(
                "SELECT label, due_epoch, said_by, visibility, guest FROM timers WHERE device_id = ? AND fired = 0",
                (device_id,),
            ).fetchall()
            for lab, due, said_by, vis, guest in rows:
                if _visible(viewer, said_by=str(said_by), visibility=str(vis), guest=bool(guest), no_store=False):
                    out.append((str(lab), max(0, round((float(due) - now) / self.time_scale))))
            for t in self._ephemeral.values():
                if t.device_id == device_id and _visible(
                    viewer, said_by=t.said_by, visibility=t.visibility, guest=t.guest, no_store=True
                ):
                    out.append((t.label, max(0, round((t.due_epoch - now) / self.time_scale))))
        return sorted(out, key=lambda x: x[1])

    # --------------------------------------------------------------------------------- scheduling & delivery

    def _schedule_from_any_thread(self, tid: int, due_epoch: float) -> None:
        loop = self._loop
        if loop is None or self._closed or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._schedule_task, tid, due_epoch)
        except RuntimeError:
            return

    def _cancel_tasks_from_any_thread(self, tids: list[int]) -> None:
        loop = self._loop
        if not tids or loop is None or self._closed or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._cancel_tasks, tids)
        except RuntimeError:
            return

    def _cancel_tasks(self, tids: list[int]) -> None:
        for tid in tids:
            task = self._tasks.pop(tid, None)
            if task is not None and not task.done():
                task.cancel()

    def _schedule_task(self, tid: int, due_epoch: float) -> None:
        if self._closed:
            return
        prev = self._tasks.pop(tid, None)
        if prev is not None and not prev.done():
            prev.cancel()
        task = asyncio.create_task(self._wait_and_fire(tid, due_epoch))
        self._tasks[tid] = task

    async def _wait_and_fire(self, tid: int, due_epoch: float) -> None:
        me = asyncio.current_task()
        try:
            delay = due_epoch - self._clock()
            if delay > 0:
                await asyncio.sleep(delay)
            extra = due_epoch - self._clock()
            if extra > 0:
                await asyncio.sleep(extra)
            await self._try_fire(tid)
        except asyncio.CancelledError:
            raise
        finally:
            if self._tasks.get(tid) is me:
                self._tasks.pop(tid, None)

    async def deliver_due(self, device_id: str) -> None:
        """Deliver any due, unfired timers belonging to ``device_id`` if an idle connection is available."""
        if self._closed or not self._idle_targets(device_id):
            return
        now = self._clock()
        with self._db_lock:
            rows = self._db.execute(
                "SELECT id FROM timers WHERE device_id = ? AND fired = 0 AND due_epoch <= ? ORDER BY due_epoch ASC",
                (device_id, now),
            ).fetchall()
            due_ids = [int(r[0]) for r in rows]
            due_ids.extend(
                tid for tid, t in sorted(self._ephemeral.items(), key=lambda kv: kv[1].due_epoch)
                if t.device_id == device_id and t.due_epoch <= now
            )
        for tid in due_ids:
            await self._try_fire(tid)

    async def _try_fire(self, tid: int) -> None:
        if self._closed:
            return
        info = self._peek(tid)
        if info is None:
            return
        device_id, due_epoch = info
        if due_epoch > self._clock():
            self._schedule_task(tid, due_epoch)
            return
        targets = self._idle_targets(device_id)
        if not targets:
            return  # keep unfired until the device next connects or finishes its active turn
        claimed = self._claim(tid)
        if claimed is None:
            return  # already claimed/fired or cancelled
        c_device_id, label, duration_s = claimed.device_id, claimed.label, claimed.duration_s
        notify_id = f"timer-{tid}" if tid > 0 else f"etimer-{-tid}"
        clean_label = (label or "").strip()[:100] or None
        spoken = clean_label or describe_duration(duration_s)
        msg = m.Notify(
            kind="timer",
            notify_id=notify_id,
            text=f"Your {spoken} timer is done.",
            label=clean_label,
            duration_s=duration_s,
        )
        delivered = False
        try:
            for target in targets:
                try:
                    await target.send_msg(msg)
                    delivered = True
                except (ConnectionError, OSError, RuntimeError):
                    log.warning("timer notify delivery failed for device=%s", c_device_id)
                    self.unregister_connection(c_device_id, target)  # a dead connection must not stay registered
        finally:
            if not delivered:
                # Nothing was told (every send failed, or this task was cancelled mid-send): the timer is due again
                # when a connection (re)registers.
                self._release(tid, claimed)

    def _peek(self, tid: int) -> tuple[str, float] | None:
        with self._db_lock:
            if tid < 0:
                eph = self._ephemeral.get(tid)
                return (eph.device_id, eph.due_epoch) if eph is not None else None
            row = self._db.execute(
                "SELECT device_id, due_epoch FROM timers WHERE id = ? AND fired = 0", (tid,)
            ).fetchone()
            return (str(row[0]), float(row[1])) if row is not None else None

    def _claim(self, tid: int) -> _EphemeralTimer | None:
        """Atomically mark ``tid`` as fired in SQLite (or pop ephemeral) so one path delivers it.

        ``_try_fire`` hands the claim back with ``_release`` when no connection accepted the notify, so a failed
        delivery does not lose the timer. Only a hard kill between claim and send still can (at-most-once).
        """
        with self._db_lock:
            if tid < 0:
                return self._ephemeral.pop(tid, None)
            with self._db:
                row = self._db.execute(
                    "SELECT device_id, label, duration_s, due_epoch, said_by, visibility, guest"
                    " FROM timers WHERE id = ? AND fired = 0", (tid,)
                ).fetchone()
                if row is None:
                    return None
                cur = self._db.execute("UPDATE timers SET fired = 1 WHERE id = ? AND fired = 0", (tid,))
                if cur.rowcount != 1:
                    return None
                return _EphemeralTimer(tid, str(row[0]), str(row[1]), int(row[2]), float(row[3]), str(row[4]),
                                       str(row[5]), bool(row[6]))

    def _release(self, tid: int, claimed: _EphemeralTimer) -> None:
        """Undo ``_claim`` after a delivery that reached nobody (unless the timer was cancelled meanwhile)."""
        with self._db_lock:
            if tid < 0:
                self._ephemeral[tid] = claimed
            else:
                with self._db:
                    self._db.execute("UPDATE timers SET fired = 0 WHERE id = ? AND fired = 1", (tid,))


class DeviceTimers:
    """``TimerManager``-compatible adapter scoped to one device and one turn.

    ``viewer`` is the turn's memory viewer: ``remaining`` (the list/query tools) shows only what that viewer may see.
    A timer set while the turn is cancelled is refused, and ``rollback`` removes the ones this turn already made, so
    a turn the client was told failed leaves no timer behind (a light call already in flight cannot be recalled).
    """

    def __init__(
        self,
        scheduler: PersistentTimerScheduler,
        device_id: str,
        *,
        viewer: Viewer,
        visibility: str,
        ephemeral: bool,
        cancel: CancelHandle,
    ) -> None:
        self._scheduler = scheduler
        self._device_id = device_id
        self._viewer = viewer
        self._visibility = visibility
        self._ephemeral = ephemeral
        self._cancel = cancel
        self._lock = threading.Lock()
        self._made: list[int] = []

    def set(self, seconds: int, label: str = "") -> int:
        with self._lock:
            if self._cancel.is_set():
                raise TurnCancelled("turn cancelled")
            tid = self._scheduler.set_timer(
                self._device_id, seconds, label, ephemeral=self._ephemeral, said_by=self._viewer.profile,
                visibility=self._visibility, guest=self._viewer.guest,
            )
            self._made.append(tid)
            return tid

    def rollback(self) -> None:
        """Abort the turn's handle, then cancel the timers it made; later ``set`` calls are refused."""
        with self._lock:
            self._cancel.abort()
            made, self._made = self._made, []
        if made:
            self._scheduler.cancel_ids(made)

    def cancel_all(self) -> int:
        return self._scheduler.cancel_all(self._device_id)

    def cancel_label(self, label: str) -> int:
        return self._scheduler.cancel_label(self._device_id, label)

    def remaining(self) -> list[tuple[str, int]]:
        return self._scheduler.remaining(self._device_id, viewer=self._viewer)
