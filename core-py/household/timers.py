"""Persistent SQLite-backed timer scheduler with owner scoping, quiet redaction, and Announcer delivery.

Stores timers in ``state_dir / "timers.sqlite"`` (``WAL``, ``synchronous=FULL``) so pending timers survive
``SIGKILL`` + restart. Before delivering, each timer is atomically claimed (``fired = 1``) in SQLite. If no channel
accepts the announcement, the timer is un-claimed (``fired = 0``, ``attempts += 1``) and re-scheduled with exponential
backoff up to ``max_attempts``, after which ``fired = 2`` (gave up) is recorded. A crash between claim and delivery
still loses that timer (at-most-once).

``register_connection`` and ``schedule_deliver_due`` never block the caller or WebSocket handshake: overdue delivery
runs in tracked background asyncio tasks cancelled on shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, assert_never

from onmysayso_protocol import messages as m
from onmysayso_tools.announce import announcement
from onmysayso_tools.logic import _norm_label, describe_duration

from household.authority import ProfileName
from household.config import AnnounceMode

if TYPE_CHECKING:
    from onmysayso_memory.people import PersonId

    from household.llm import CancelHandle
    from household.policy import TurnDecision

log = logging.getLogger("core_py.timers")

UNKNOWN_OWNER = "~unknown"
DEVICE_OWNER = "~device"  # timers set on a shared household device, which outlive any one connection
TIMER_PENDING = 0
TIMER_FIRED = 1
TIMER_GAVE_UP = 2
DEFAULT_MAX_ATTEMPTS = 6
DEFAULT_LATE_AFTER_S = 30.0
NOTICE_KEPT_S = 3600.0  # a notice nobody could hear for this long is old news


def default_backoff_s(attempts: int) -> float:
    """Exponential retry backoff in seconds, capped at 300 s."""
    return float(min(300.0, 5.0 * (2**attempts)))


def timer_scope(
    *,
    decision: TurnDecision,
    roster_person: PersonId | None = None,
) -> tuple[str, bool]:
    """Derive ``(owner, quiet)`` for timer scoping and announcement redaction from a turn's ``TurnDecision``.

    - ``owner``: roster id when resolved, else lower-cased named user, else ``UNKNOWN_OWNER`` for
      unattested/demoted/unlisted/guest/unknown turns.
    - ``quiet``: True for guest, unknown, or child profiles (label stored empty; plain announcement on every channel).
    """
    if decision.guest or decision.profile == ProfileName.UNKNOWN:
        return UNKNOWN_OWNER, True
    if roster_person is not None:
        owner = str(roster_person)
    elif decision.person and decision.person.strip():
        owner = decision.person.strip().lower()
    else:
        return UNKNOWN_OWNER, True
    quiet = decision.child or decision.lowered_adult or owner == UNKNOWN_OWNER
    return owner, quiet


def _format_left(seconds: int) -> str:
    mins, sec = divmod(max(0, int(seconds)), 60)
    if mins >= 60:
        hours, mins = divmod(mins, 60)
        return f"{hours} hour{'s' if hours != 1 else ''}" + (
            f" {mins} minute{'s' if mins != 1 else ''}" if mins else ""
        )
    if mins:
        return f"{mins} minute{'s' if mins != 1 else ''}" + (
            f" {sec} second{'s' if sec != 1 else ''}" if sec else ""
        )
    return f"{sec} second{'s' if sec != 1 else ''}"


class NotifyTarget(Protocol):
    """Minimal connection interface used to deliver timer notifications outside active turns."""

    @property
    def busy(self) -> bool: ...

    async def send_msg(self, msg: m.ServerMessage) -> None: ...


@dataclass(frozen=True)
class _Notice:
    """One sentence for ``owner``, kept for a connection of theirs. In memory only."""

    device_id: str
    owner: str
    text: str
    at: float


class PersistentTimerScheduler:
    """Asyncio due-epoch timer scheduler backed by SQLite under ``state_dir``."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        time_scale: float = 1.0,
        clock: Callable[[], float] = time.time,
        mode: AnnounceMode | str = AnnounceMode.WS_ONLY,
        announcer: Callable[[str], bool] | None = None,
        late_after_s: float = DEFAULT_LATE_AFTER_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_fn: Callable[[int], float] | None = None,
        on_alert: Callable[[str], None] | None = None,
    ) -> None:
        self._on_alert = on_alert
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.time_scale = time_scale
        self._clock = clock
        self.mode = AnnounceMode(mode)
        self._announcer = announcer
        self.late_after_s = float(late_after_s)
        self.max_attempts = int(max_attempts)
        self._backoff_fn = default_backoff_s if backoff_fn is None else backoff_fn
        self._db_lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS timers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                owner TEXT NOT NULL DEFAULT '',
                label TEXT NOT NULL,
                duration_s INTEGER NOT NULL,
                due_epoch REAL NOT NULL,
                fired INTEGER NOT NULL DEFAULT 0,
                quiet INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS timers_pending ON timers(fired, due_epoch);
        """)
        self._migrate()
        self._db.commit()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closed = False
        self._conns: dict[str, list[NotifyTarget]] = {}
        self._connection_owner: dict[int, Callable[[], str | tuple[str | None, ...] | None]] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._in_flight: set[int] = set()
        self._next_try: dict[int, float] = {}
        self._notices: list[_Notice] = []  # not heard yet; event loop only
        self._waiting_on_tool: set[int] = set()  # id() of voice connections whose turn is only waiting for a tool
        self._smoke: set[int] = set()  # id() of smoke-check connections: nothing of the household goes to them
        self._smoke_owners: set[str] = set()  # smoke session owners: never spoken via HA fallback

    def _migrate(self) -> None:
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(timers)").fetchall()}
        if "owner" not in cols:
            self._db.execute("ALTER TABLE timers ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
        if "quiet" not in cols:
            self._db.execute("ALTER TABLE timers ADD COLUMN quiet INTEGER NOT NULL DEFAULT 0")
        if "attempts" not in cols:
            self._db.execute("ALTER TABLE timers ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")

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
                "SELECT id, due_epoch FROM timers WHERE fired = ? ORDER BY due_epoch ASC",
                (TIMER_PENDING,),
            ).fetchall()
        for tid, due_epoch in rows:
            self._schedule_task(int(tid), float(due_epoch))

    async def shutdown(self) -> None:
        """Cancel in-memory wakeup and delivery tasks (leaving unfired timers in SQLite) and close SQLite."""
        self._closed = True
        tasks = [*self._tasks.values(), *self._bg_tasks]
        self._tasks.clear()
        self._bg_tasks.clear()
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with self._db_lock:
            self._db.close()

    # --------------------------------------------------------------------------------- connection tracking

    async def register_connection(
        self, device_id: str, conn: NotifyTarget, *,
        owner: Callable[[], str | tuple[str | None, ...] | None] = lambda: "",
        smoke: bool = False,
    ) -> None:
        """Register a connected device after ``hello.ok`` and schedule overdue delivery without blocking.

        When ``smoke`` is True, the connection is excluded from household delivery targets and overdue delivery is not
        scheduled on connect; only notifications created for its own session owner may reach it.
        """
        self._connection_owner[id(conn)] = owner
        if smoke:
            self._smoke.add(id(conn))
            for o in self._owners_of(conn):
                if o:
                    self._smoke_owners.add(o)
        else:
            self._smoke.discard(id(conn))
        conns = self._conns.setdefault(device_id, [])
        if conn not in conns:
            conns.append(conn)
        if not smoke:
            self.schedule_deliver_due(device_id)

    def unregister_connection(self, device_id: str, conn: NotifyTarget) -> None:
        if id(conn) in self._smoke:
            owner_fn = self._connection_owner.get(id(conn))
            if owner_fn is not None and not self._closed:
                mine = owner_fn()
                for o in (mine if isinstance(mine, tuple) else (mine,)):
                    if o and not self.pending_ids(device_id, owner=o):
                        self._smoke_owners.discard(o)
        self._connection_owner.pop(id(conn), None)
        self._waiting_on_tool.discard(id(conn))
        self._smoke.discard(id(conn))
        conns = self._conns.get(device_id)
        if not conns:
            return
        if conn in conns:
            conns.remove(conn)
        if not conns:
            self._conns.pop(device_id, None)

    def schedule_deliver_due(self, device_id: str, *, owner: str | None = None) -> None:
        """Run ``deliver_due(device_id)`` in a tracked background task so handshake/turn completion never blocks."""
        if self._closed:
            return
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        if loop.is_closed():
            return
        task = loop.create_task(self.deliver_due(device_id, owner=owner))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _idle_targets(self, device_id: str, owner: str | None = None) -> list[NotifyTarget]:
        return [
            c for c in list(self._conns.get(device_id, ()))
            if (not c.busy or id(c) in self._waiting_on_tool)
            and (owner is not None or id(c) not in self._smoke)
            and (owner is None or owner in self._owners_of(c))
        ]

    def set_waiting_on_tool(self, device_id: str, conn: NotifyTarget, *, waiting: bool) -> None:
        """A turn on ``conn`` started (or finished) running a tool. While it waits, a due timer is delivered to it as if it
        were idle, so a slow tool does not hold the timer back. Event loop only; voice gateway connections only."""
        if not waiting:
            self._waiting_on_tool.discard(id(conn))
        elif conn in self._conns.get(device_id, ()):
            self._waiting_on_tool.add(id(conn))
            if id(conn) not in self._smoke:
                self.schedule_deliver_due(device_id)

    def _owners_of(self, conn: NotifyTarget) -> tuple[str | None, ...]:
        mine = self._connection_owner.get(id(conn), lambda: None)()
        return mine if isinstance(mine, tuple) else (mine,)

    def tell(self, device_id: str, owner: str, text: str) -> None:
        """Say ``text`` to ``owner`` on a connection of theirs: now, or once they are connected and idle. Never on the house speaker,
        whatever the mode: it is about what this person asked for. Thread-safe."""
        loop = self._loop
        if loop is None or self._closed or loop.is_closed():
            return
        notice = _Notice(device_id, owner, text, self._clock())

        def queue() -> None:
            self._notices.append(notice)
            self.schedule_deliver_due(device_id)

        try:
            loop.call_soon_threadsafe(queue)
        except RuntimeError:
            return

    async def _deliver_notices(self, device_id: str, *, owner: str | None = None) -> None:
        for notice in [n for n in self._notices if n.device_id == device_id and (owner is None or n.owner == owner)]:
            if notice not in self._notices:
                continue  # another delivery has it
            self._notices.remove(notice)
            if self._clock() - notice.at > NOTICE_KEPT_S:
                continue
            heard = False
            msg = m.Notify(kind="announcement", notify_id=f"notice-{uuid.uuid4().hex[:12]}", text=notice.text)
            for target in self._idle_targets(device_id, notice.owner):
                try:
                    await target.send_msg(msg)
                    heard = True
                except (ConnectionError, OSError, RuntimeError):
                    log.warning("notice delivery failed device=%s", device_id)
                    self.unregister_connection(device_id, target)
            if not heard:
                self._notices.append(notice)

    # --------------------------------------------------------------------------------- thread-safe tool API

    def set_timer(
        self,
        device_id: str,
        seconds: int,
        label: str = "",
        *,
        owner: str = "",
        quiet: bool = False,
    ) -> int:
        """Schedule a persistent timer for ``(device_id, owner)`` (real seconds = ``seconds * time_scale``)."""
        now = self._clock()
        stored_label = "" if quiet else ((label or "").strip() or describe_duration(seconds))
        due_epoch = now + (seconds * self.time_scale)
        with self._db_lock:
            with self._db:
                cur = self._db.execute(
                    "INSERT INTO timers(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts) "
                    "VALUES (?,?,?,?,?,?,?,0)",
                    (device_id, owner, stored_label, int(seconds), float(due_epoch), TIMER_PENDING, 1 if quiet else 0),
                )
                tid = int(cur.lastrowid or 0)
        self._schedule_from_any_thread(tid, due_epoch)
        return tid

    def cancel_ids(self, ids: list[int]) -> None:
        """Remove pending timers created by an unsuccessful turn."""
        if not ids:
            return
        with self._db_lock:
            if self._closed:
                return
            with self._db:
                marks = ",".join("?" for _ in ids)
                self._db.execute(f"DELETE FROM timers WHERE id IN ({marks})", ids)
        self._cancel_tasks_from_any_thread(ids)

    def pending_ids(self, device_id: str, *, owner: str = "", label: str | None = None,
                    quiet_only: bool = False) -> list[int]:
        """Snapshot matching pending IDs without changing their delivery."""
        with self._db_lock:
            rows = self._db.execute(
                "SELECT id, label, duration_s, quiet FROM timers WHERE device_id = ? AND owner = ? AND fired = ?",
                (device_id, owner, TIMER_PENDING),
            ).fetchall()
        return [int(tid) for tid, lab, dur, quiet in rows if (quiet or not quiet_only)
                and (label is None or _norm_label(str(lab) or describe_duration(int(dur))) == _norm_label(label))]

    def cancel_all(self, device_id: str, *, owner: str = "") -> int:
        """Cancel all unfired timers belonging to ``(device_id, owner)``. Thread-safe."""
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                rows = self._db.execute(
                    "SELECT id FROM timers WHERE device_id = ? AND owner = ? AND fired = ?",
                    (device_id, owner, TIMER_PENDING),
                ).fetchall()
                cancelled.extend(int(r[0]) for r in rows)
                if rows:
                    self._db.execute(
                        "DELETE FROM timers WHERE device_id = ? AND owner = ? AND fired = ?",
                        (device_id, owner, TIMER_PENDING),
                    )
        self._cancel_tasks_from_any_thread(cancelled)
        return len(cancelled)

    def cancel_label(self, device_id: str, label: str, *, owner: str = "") -> int:
        """Cancel unfired timers for ``(device_id, owner)`` matching ``label``. Thread-safe."""
        want = _norm_label(label)
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                rows = self._db.execute(
                    "SELECT id, label, duration_s FROM timers WHERE device_id = ? AND owner = ? AND fired = ?",
                    (device_id, owner, TIMER_PENDING),
                ).fetchall()
                ids = [
                    int(r[0])
                    for r in rows
                    if _norm_label(str(r[1]) or describe_duration(int(r[2]))) == want
                ]
                if ids:
                    placeholders = ",".join("?" * len(ids))
                    self._db.execute(f"DELETE FROM timers WHERE id IN ({placeholders})", ids)
                    cancelled.extend(ids)
        self._cancel_tasks_from_any_thread(cancelled)
        return len(cancelled)

    def remaining(self, device_id: str, *, owner: str = "") -> list[tuple[str, int]]:
        """Unfired timers for ``(device_id, owner)`` as ``(label_or_duration, whole_seconds_left)``, soonest first."""
        now = self._clock()
        out: list[tuple[str, int]] = []
        with self._db_lock:
            rows = self._db.execute(
                "SELECT label, duration_s, due_epoch, quiet FROM timers "
                "WHERE device_id = ? AND owner = ? AND fired = ?",
                (device_id, owner, TIMER_PENDING),
            ).fetchall()
            for lab, dur, due, row_quiet in rows:
                display = describe_duration(int(dur)) if (row_quiet or not lab) else str(lab)
                left = max(0, round((float(due) - now) / self.time_scale))
                out.append((display, left))
        return sorted(out, key=lambda x: x[1])

    def open_items(self, device_id: str, *, owner: str = "", quiet: bool = False) -> list[str]:
        """Prompt lines for ``(device_id, owner)``: ``label (time left)``, or durations only when ``quiet``."""
        now = self._clock()
        items: list[tuple[int, str]] = []
        with self._db_lock:
            rows = self._db.execute(
                "SELECT label, duration_s, due_epoch, quiet FROM timers "
                "WHERE device_id = ? AND owner = ? AND fired = ? ORDER BY due_epoch ASC",
                (device_id, owner, TIMER_PENDING),
            ).fetchall()
            for lab, dur, due, row_quiet in rows:
                left = max(0, round((float(due) - now) / self.time_scale))
                left_txt = _format_left(left)
                if quiet or row_quiet or not lab:
                    items.append((left, f"{describe_duration(int(dur))} ({left_txt} left)"))
                else:
                    items.append((left, f"{lab} ({left_txt} left)"))
        items.sort(key=lambda pair: pair[0])
        return [text for _, text in items]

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
            self._next_try.pop(tid, None)
            task = self._tasks.pop(tid, None)
            if task is not None and not task.done():
                task.cancel()

    def _schedule_task(self, tid: int, wake_epoch: float) -> None:
        if self._closed:
            return
        prev = self._tasks.pop(tid, None)
        if prev is not None and not prev.done():
            prev.cancel()
        task = asyncio.create_task(self._wait_and_fire(tid, wake_epoch))
        self._tasks[tid] = task

    async def _wait_and_fire(self, tid: int, wake_epoch: float) -> None:
        me = asyncio.current_task()
        try:
            delay = wake_epoch - self._clock()
            if delay > 0:
                await asyncio.sleep(delay)
            extra = wake_epoch - self._clock()
            if extra > 0:
                await asyncio.sleep(extra)
            await self._try_fire(tid)
        except asyncio.CancelledError:
            raise
        finally:
            if self._tasks.get(tid) is me:
                self._tasks.pop(tid, None)

    async def deliver_due(self, device_id: str, *, owner: str | None = None) -> None:
        """Deliver due, unfired timers belonging to ``device_id`` (optionally restricted to ``owner``)."""
        if self._closed:
            return
        await self._deliver_notices(device_id, owner=owner)
        if owner is not None and owner in self._smoke_owners:
            if self.mode == AnnounceMode.HA_ONLY or not self._idle_targets(device_id, owner):
                return
        if self.mode == AnnounceMode.WS_ONLY and not self._idle_targets(device_id, owner):
            return
        now = self._clock()
        with self._db_lock:
            if self._closed:
                return
            rows = self._db.execute(
                "SELECT id FROM timers WHERE device_id = ? AND (? IS NULL OR owner = ?) AND fired = ? AND due_epoch <= ? "
                "ORDER BY due_epoch ASC",
                (device_id, owner, owner, TIMER_PENDING, now),
            ).fetchall()
            due_ids = [int(r[0]) for r in rows]
        ignore_backoff = self.mode == AnnounceMode.WS_THEN_HA and bool(self._idle_targets(device_id, owner))
        for tid in due_ids:
            await self._try_fire(tid, ignore_backoff=ignore_backoff)

    async def _try_fire(self, tid: int, *, ignore_backoff: bool = False) -> None:
        if self._closed or tid in self._in_flight:
            return
        if not ignore_backoff:
            next_at = self._next_try.get(tid)
            if next_at is not None and next_at > self._clock():
                return
        self._in_flight.add(tid)
        try:
            info = self._peek(tid)
            if info is None:
                return
            device_id, due_epoch, owner = info
            if due_epoch > self._clock():
                self._schedule_task(tid, due_epoch)
                return
            smoke_owned = owner in self._smoke_owners
            if smoke_owned and self.mode == AnnounceMode.HA_ONLY:
                return
            if (self.mode == AnnounceMode.WS_ONLY or smoke_owned) and not self._idle_targets(device_id, owner):
                return  # keep unfired until the device next connects or finishes its active turn
            claimed = self._claim(tid)
            if claimed is None:
                return  # already claimed/fired, gave up, or cancelled
            c_device_id, label, duration_s, c_due_epoch, quiet, attempts = claimed
            late = (self._clock() - c_due_epoch) > self.late_after_s

            try:
                match self.mode:
                    case AnnounceMode.WS_ONLY:
                        delivered = await self._deliver_ws(tid, c_device_id, label, duration_s, owner=owner, quiet=quiet, late=late)
                    case AnnounceMode.WS_THEN_HA:
                        delivered = await self._deliver_ws(tid, c_device_id, label, duration_s, owner=owner, quiet=quiet, late=late)
                        if not delivered and not smoke_owned:
                            delivered = await self._deliver_ha(tid, c_device_id, label, quiet=quiet, late=late)
                    case AnnounceMode.HA_ONLY:
                        delivered = (
                            False if smoke_owned else await self._deliver_ha(tid, c_device_id, label, quiet=quiet, late=late)
                        )
                    case _:
                        assert_never(self.mode)
            except asyncio.CancelledError:
                # A cancelled delivery must remain available for a later connection.
                with self._db_lock:
                    if not self._closed:
                        with self._db:
                            self._db.execute("UPDATE timers SET fired = ? WHERE id = ? AND fired = ?",
                                             (TIMER_PENDING, tid, TIMER_FIRED))
                raise

            if delivered:
                self._next_try.pop(tid, None)
                return

            new_attempts = self._unclaim_or_give_up(tid, c_device_id, attempts)
            if new_attempts is not None:
                if smoke_owned:
                    self._smoke_owners.add(owner)
                wake_at = self._clock() + self._backoff_fn(new_attempts)
                self._next_try[tid] = wake_at
                self._schedule_task(tid, wake_at)
            else:
                self._next_try.pop(tid, None)
        finally:
            self._in_flight.discard(tid)

    async def _deliver_ws(
        self,
        tid: int,
        device_id: str,
        label: str,
        duration_s: int,
        *,
        owner: str,
        quiet: bool,
        late: bool,
    ) -> bool:
        targets = self._idle_targets(device_id, owner)
        if not targets:
            return False
        if quiet:
            clean_label: str | None = None
            text = announcement("", late=late)
        else:
            clean_label = (label or "").strip()[:100] or None
            spoken = clean_label or describe_duration(duration_s)
            text = announcement(spoken, late=late)
        msg = m.Notify(
            kind="timer",
            notify_id=f"timer-{tid}",
            text=text,
            label=clean_label,
            duration_s=duration_s,
        )
        ok = False
        for target in targets:
            try:
                await target.send_msg(msg)
                ok = True
            except (ConnectionError, OSError, RuntimeError):
                log.warning("timer notify delivery failed timer=%d device=%s", tid, device_id)
                self.unregister_connection(device_id, target)
        if ok and self._on_alert is not None:
            self._on_alert(device_id)
        return ok

    async def _deliver_ha(
        self,
        tid: int,
        device_id: str,
        label: str,
        *,
        quiet: bool,
        late: bool,
    ) -> bool:
        if self._announcer is None:
            return False
        text = announcement("" if quiet else label, late=late)
        try:
            announced = bool(await asyncio.to_thread(self._announcer, text))
        except Exception as exc:  # noqa: BLE001 - retry via un-claim; log IDs and error type only
            log.warning("timer ha delivery failed timer=%d device=%s err=%s", tid, device_id, type(exc).__name__)
            return False
        if announced and self._on_alert is not None:  # ringing, however it was announced
            self._on_alert(device_id)
        return announced

    def _peek(self, tid: int) -> tuple[str, float, str] | None:
        with self._db_lock:
            if self._closed:
                return None
            row = self._db.execute(
                "SELECT device_id, due_epoch, owner FROM timers WHERE id = ? AND fired = ?",
                (tid, TIMER_PENDING),
            ).fetchone()
            return (str(row[0]), float(row[1]), str(row[2])) if row is not None else None

    def _claim(self, tid: int) -> tuple[str, str, int, float, bool, int] | None:
        """Atomically mark ``tid`` as fired in SQLite before delivery (at-most-once across crashes)."""
        with self._db_lock:
            if self._closed:
                return None
            with self._db:
                row = self._db.execute(
                    "SELECT device_id, label, duration_s, due_epoch, quiet, attempts "
                    "FROM timers WHERE id = ? AND fired = ?",
                    (tid, TIMER_PENDING),
                ).fetchone()
                if row is None:
                    return None
                cur = self._db.execute(
                    "UPDATE timers SET fired = ? WHERE id = ? AND fired = ?",
                    (TIMER_FIRED, tid, TIMER_PENDING),
                )
                if cur.rowcount != 1:
                    return None
                return str(row[0]), str(row[1]), int(row[2]), float(row[3]), bool(row[4]), int(row[5])

    def _unclaim_or_give_up(self, tid: int, device_id: str, prev_attempts: int) -> int | None:
        """Un-claim for retry (``fired=0``, ``attempts+=1``), or give up at ``max_attempts`` (``fired=2``)."""
        new_attempts = prev_attempts + 1
        with self._db_lock:
            if self._closed:
                return None
            if new_attempts >= self.max_attempts:
                with self._db:
                    self._db.execute(
                        "UPDATE timers SET fired = ?, attempts = ? WHERE id = ? AND fired = ?",
                        (TIMER_GAVE_UP, new_attempts, tid, TIMER_FIRED),
                    )
                log.error("timer delivery gave up timer=%d device=%s attempts=%d", tid, device_id, new_attempts)
                return None
            with self._db:
                cur = self._db.execute(
                    "UPDATE timers SET fired = ?, attempts = ? WHERE id = ? AND fired = ?",
                    (TIMER_PENDING, new_attempts, tid, TIMER_FIRED),
                )
                if cur.rowcount != 1:
                    return None
            return new_attempts


class DeviceTimers:
    """``TimerManager``-compatible adapter scoped strictly to one ``(device_id, owner)``."""

    def __init__(
        self,
        scheduler: PersistentTimerScheduler,
        device_id: str,
        owner: str = "",
        *,
        quiet: bool = False,
        cancel: CancelHandle | None = None,
    ) -> None:
        self._scheduler = scheduler
        self._device_id = device_id
        self._owner = owner
        self._quiet = quiet
        self._cancel = cancel
        self._lock = threading.Lock()
        self._made: list[int] = []
        self._pending: list[tuple[int, str]] = []
        self._cancelled: set[int] = set()

    def set(self, seconds: int, label: str = "") -> int:
        with self._lock:
            if self._cancel is not None and self._cancel.is_set():
                from household.llm import TurnCancelled
                raise TurnCancelled("turn cancelled")
            if self._cancel is not None:
                self._pending.append((seconds, label))
                return -len(self._pending)
            tid = self._scheduler.set_timer(self._device_id, seconds, label, owner=self._owner, quiet=self._quiet)
            self._made.append(tid)
            return tid

    def rollback(self) -> None:
        """Prevent late timer writes and remove timers created by this failed turn."""
        with self._lock:
            if self._cancel is not None:
                self._cancel.abort()
            self._scheduler.cancel_ids(self._made)
            self._made.clear()
            self._pending.clear()
            self._cancelled.clear()

    def _stage_cancel(self, label: str | None) -> int:
        with self._lock:
            if self._cancel is not None and self._cancel.is_set():
                from household.llm import TurnCancelled
                raise TurnCancelled("turn cancelled")
            kept = [(s, lab) for s, lab in self._pending
                    if label is not None and _norm_label(lab or describe_duration(s)) != _norm_label(label)]
            removed = len(self._pending) - len(kept)
            self._pending = kept
            # A quiet (child or guest) view never cancels a timer set with a fuller view of the same owner.
            ids = set(self._scheduler.pending_ids(self._device_id, owner=self._owner, label=label,
                                                  quiet_only=self._quiet))
            ids -= self._cancelled
            if self._cancel is None:
                self._scheduler.cancel_ids(list(ids))
            else:
                self._cancelled.update(ids)
            return len(ids) + removed

    def cancel_all(self) -> int:
        return self._stage_cancel(None)

    def cancel_label(self, label: str) -> int:
        return self._stage_cancel(label)

    def commit(self) -> None:
        """Publish timer changes only after a successful turn."""
        with self._lock:
            self._scheduler.cancel_ids(list(self._cancelled))
            for seconds, label in self._pending:
                self._scheduler.set_timer(self._device_id, seconds, label, owner=self._owner, quiet=self._quiet)
            self._pending.clear()
            self._cancelled.clear()
            self._made.clear()

    def remaining(self) -> list[tuple[str, int]]:
        staged = [(describe_duration(s) if self._quiet or not lab else lab, s) for s, lab in self._pending]
        if not self._cancelled and not self._quiet:
            return sorted(self._scheduler.remaining(self._device_id, owner=self._owner) + staged, key=lambda x: x[1])
        with self._scheduler._db_lock:
            rows = self._scheduler._db.execute(
                "SELECT id, label, duration_s, due_epoch, quiet FROM timers "
                "WHERE device_id = ? AND owner = ? AND fired = ?",
                (self._device_id, self._owner, TIMER_PENDING),
            ).fetchall()
        now = self._scheduler._clock()
        return sorted([(describe_duration(int(dur)) if self._quiet or quiet or not label else str(label),
                        max(0, round((float(due) - now) / self._scheduler.time_scale)))
                       for tid, label, dur, due, quiet in rows if tid not in self._cancelled] + staged, key=lambda x: x[1])
