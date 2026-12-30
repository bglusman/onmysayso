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
import datetime as dt
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, assert_never

from onmysayso_protocol import messages as m
from onmysayso_tools.alarm_time import format_clock, next_occurrence, resolve_tz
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
ENTRY_RINGING = 3
ALARM_RING_INTERVAL_S, ALARM_RING_MAX_S, ALARM_RING_MAX_COUNT, DEFAULT_SNOOZE_S = 60.0, 600.0, 10, 540
DEFAULT_MAX_ATTEMPTS = 6
DEFAULT_LATE_AFTER_S = 30.0
NOTICE_KEPT_S = 3600.0  # a notice nobody could hear for this long is old news
_TABLE, _PEND, _DONE, _RING = "timers", 0, 1, 3


def _alarm_text(wall_time: str, label: str, *, quiet: bool, missed: bool) -> str:
    if quiet or (not wall_time and not label):
        return "You missed an alarm (late)." if missed else "Your alarm is ringing."
    name = f"{format_clock(*(int(p) for p in wall_time.split(':', 1)))} alarm" if ":" in wall_time else (f"{label} alarm" if label else "alarm")
    return f"You missed your {name} (late)." if missed else f"Your {name} is ringing."


def _reminder_text(label: str, *, quiet: bool, late: bool) -> str:
    sfx = " (late)" if late else ""
    return f"You have a reminder{sfx}." if (quiet or not label) else f"Reminder: {label}{sfx}."


def _entry_notify(kind: str, tid: int, due: float, text: str) -> m.Notify:
    """One id for each time it rings: a client says an id once, so with one id for the alarm, only its first ring would be heard."""
    return m.Notify(kind="alarm" if kind == "alarm" else "reminder", notify_id=f"{kind}-{tid}-{int(due)}", text=text)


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


@dataclass(frozen=True)
class _QueuedAnnouncement:
    device_id: str
    conn_id: int
    room: str
    notify_id: str
    text: str
    at: float
    expires_after_s: float
    asker_device_id: str
    asker_owner: str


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
        on_ringing: Callable[[str], None] | None = None,
        tz_name: str | None = None,
    ) -> None:
        self._on_alert = on_alert
        self._on_ringing = on_ringing  # an alarm on that device began to ring, rang again, or ended
        self._rang_in: dict[int, frozenset[str]] = {}  # ringing alarm -> the rooms it was heard in
        self.tz_name = tz_name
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
                attempts INTEGER NOT NULL DEFAULT 0,
                kind TEXT NOT NULL DEFAULT 'timer',
                wall_time TEXT NOT NULL DEFAULT '',
                recur TEXT NOT NULL DEFAULT '',
                tz TEXT NOT NULL DEFAULT '',
                ring_count INTEGER NOT NULL DEFAULT 0,
                ring_until REAL NOT NULL DEFAULT 0.0,
                target_owner TEXT NOT NULL DEFAULT ''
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
        self._room_lock = threading.Lock()
        self._conn_rooms: dict[int, str] = {}
        self._known_rooms: set[str] = set()
        self._room_queue: list[_QueuedAnnouncement] = []  # FIFO; event loop only
        self._expiry_handles: list[asyncio.TimerHandle] = []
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
        for col, ddl in (
            ("kind", "TEXT NOT NULL DEFAULT 'timer'"),
            ("wall_time", "TEXT NOT NULL DEFAULT ''"),
            ("recur", "TEXT NOT NULL DEFAULT ''"),
            ("tz", "TEXT NOT NULL DEFAULT ''"),
            ("ring_count", "INTEGER NOT NULL DEFAULT 0"),
            ("ring_until", "REAL NOT NULL DEFAULT 0.0"),
            ("target_owner", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in cols:
                self._db.execute(f"ALTER TABLE {_TABLE} ADD COLUMN {col} {ddl}")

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
                f"SELECT id, due_epoch FROM {_TABLE} WHERE fired IN (?, ?) ORDER BY due_epoch ASC",
                (_PEND, _RING),
            ).fetchall()
        for tid, due_epoch in rows:
            self._schedule_task(int(tid), float(due_epoch))

    async def shutdown(self) -> None:
        """Cancel in-memory wakeup and delivery tasks (leaving unfired timers in SQLite) and close SQLite."""
        self._closed = True
        for h in self._expiry_handles:
            h.cancel()
        self._expiry_handles.clear()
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
        room: str | None = None,
    ) -> None:
        """Register a connected device after ``hello.ok`` and schedule overdue delivery without blocking.

        When ``smoke`` is True, the connection is excluded from household delivery targets and overdue delivery is not
        scheduled on connect; only notifications created for its own session owner may reach it.
        """
        with self._room_lock:
            self._connection_owner[id(conn)] = owner
            if smoke:
                self._smoke.add(id(conn))
                for o in self._owners_of(conn):
                    if o:
                        self._smoke_owners.add(o)
            else:
                self._smoke.discard(id(conn))
                if isinstance(room, str) and room.strip():
                    self._conn_rooms[id(conn)] = room.strip()
                    self._known_rooms.add(room.strip())
            conns = self._conns.setdefault(device_id, [])
            if conn not in conns:
                conns.append(conn)
        if not smoke:
            self.schedule_deliver_due(device_id)

    def unregister_connection(self, device_id: str, conn: NotifyTarget) -> None:
        with self._room_lock:
            if id(conn) in self._smoke:
                owner_fn = self._connection_owner.get(id(conn))
                if owner_fn is not None and not self._closed:
                    mine = owner_fn()
                    for o in (mine if isinstance(mine, tuple) else (mine,)):
                        if o and not self._has_pending(device_id, o):
                            self._smoke_owners.discard(o)
            self._connection_owner.pop(id(conn), None)
            self._conn_rooms.pop(id(conn), None)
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

    def _owner_targets(self, target_owner: str) -> list[tuple[str, NotifyTarget]]:
        return [(d, c) for d, cs in list(self._conns.items()) for c in list(cs)
                if (not c.busy or id(c) in self._waiting_on_tool) and id(c) not in self._smoke and target_owner in self._owners_of(c)]

    def set_entry(self, device_id: str, *, kind: str, due_epoch: float, label: str = "", owner: str = "", quiet: bool = False,
                  wall_time: str = "", recur: str = "", tz: str = "", target_owner: str = "", duration_s: int = 0) -> int:
        """Schedule a persisted alarm or reminder on the shared scheduler."""
        stored = "" if quiet else (label or "").strip()
        with self._db_lock:
            with self._db:
                cur = self._db.execute(
                    f"INSERT INTO {_TABLE}(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts, "
                    "kind, wall_time, recur, tz, ring_count, ring_until, target_owner) VALUES (?,?,?,?,?,?,?,0,?,?,?,?,0,0.0,?)",
                    (device_id, owner, stored, int(duration_s), float(due_epoch), _PEND, 1 if quiet else 0,
                     kind, wall_time, recur, tz or self.tz_name or "", target_owner))
                eid = int(cur.lastrowid or 0)
        self._schedule_from_any_thread(eid, float(due_epoch))
        return eid

    def list_entries(self, device_id: str, *, kind: str, owner: str = "") -> list[dict[str, object]]:
        """List pending/ringing alarms or reminders visible to ``(device_id, owner)``."""
        with self._db_lock:
            rows = self._db.execute(
                f"SELECT id, device_id, owner, label, due_epoch, fired, quiet, wall_time, recur, tz, target_owner FROM {_TABLE} "
                "WHERE kind = ? AND fired IN (?, ?) AND ((device_id = ? AND owner = ? AND target_owner = '') OR (target_owner = ? AND target_owner != '')) ORDER BY due_epoch ASC",
                (kind, _PEND, _RING, device_id, owner, owner)).fetchall()
        keys = ("id", "device_id", "owner", "label", "due_epoch", "fired", "quiet", "wall_time", "recur", "tz", "target_owner")
        return [{k: (bool(v) if k == "quiet" else v) for k, v in zip(keys, r, strict=True)} for r in rows]

    def cancel_entries(self, device_id: str, *, kind: str, owner: str = "", wall_time: str | None = None,
                       label: str | None = None, entry_id: int | None = None, quiet_only: bool = False,
                       target_date: str | None = None, weekday: int | None = None, recur: str | None = None,
                       period: str | None = None) -> list[dict[str, object]]:
        """Cancel matching alarms or reminders and return the removed records."""
        want = (label or "").strip().lower()
        p_hi = {"morning": (5, 11), "afternoon": (12, 17), "evening": (17, 21), "night": (19, 23), "tonight": (18, 23)}
        def _ok(r: dict[str, object]) -> bool:
            if (quiet_only and not r["quiet"]) or (entry_id is not None and r["id"] != entry_id) or (wall_time is not None and r["wall_time"] != wall_time) or (recur is not None and str(r.get("recur") or "") != recur) or (want and want not in str(r["label"]).lower()):
                return False
            if target_date is None and weekday is None and period is None:
                return True
            due = dt.datetime.fromtimestamp(float(str(r["due_epoch"])), resolve_tz(str(r.get("tz") or "") or self.tz_name))
            lo, hi = p_hi.get(period, (0, -1)) if period else (0, 23)
            return (target_date is None or due.date().isoformat() == target_date) and (weekday is None or due.weekday() == weekday) and (period is None or lo <= due.hour <= hi)
        matched = [r for r in self.list_entries(device_id, kind=kind, owner=owner) if _ok(r)]
        if matched:
            self.cancel_ids([int(str(r["id"])) for r in matched])
        return matched

    def update_entry_time(self, entry_id: int, device_id: str, *, owner: str, due_epoch: float,
                          wall_time: str = "", recur: str | None = None, tz: str = "") -> bool:
        """Move an existing pending reminder or alarm to a new time."""
        with self._db_lock:
            with self._db:
                row = self._db.execute(
                    f"SELECT recur, tz FROM {_TABLE} WHERE id = ? AND fired IN (?, ?) AND "
                    "((device_id = ? AND owner = ? AND target_owner = '') OR (target_owner = ? AND target_owner != ''))",
                    (entry_id, _PEND, _RING, device_id, owner, owner)).fetchone()
                if row is None:
                    return False
                self._db.execute(
                    f"UPDATE {_TABLE} SET due_epoch = ?, wall_time = ?, recur = ?, tz = ?, fired = ?, ring_count = 0, ring_until = 0.0 WHERE id = ?",
                    (float(due_epoch), wall_time, str(row[0]) if recur is None else recur, tz or str(row[1]) or self.tz_name or "", _PEND, entry_id))
        self._schedule_from_any_thread(entry_id, float(due_epoch))
        return True

    def is_ringing(self, device_id: str, *, owner: str | None = None, room: str | None = None) -> bool:
        """True when an alarm is actively ringing on ``device_id``; with ``owner`` or ``room``, one that is theirs or rang there."""
        with self._db_lock:
            return not self._closed and self._active_alarm(device_id, owner or "", room=room) is not None

    def _active_alarm(self, device_id: str, owner: str, *, room: str | None = None) -> tuple[int, str, str, str, str] | None:
        """``owner``'s alarm, else one that was heard in ``room``: as with an alarm clock, whoever is in the room may end it."""
        rows = self._db.execute(
            f"SELECT id, wall_time, label, recur, tz, owner FROM {_TABLE} WHERE device_id = ? AND kind = 'alarm' AND fired = ? "
            "ORDER BY due_epoch ASC", (device_id, _RING)).fetchall()
        anybody = not owner and room is None
        mine = [r for r in rows if anybody or str(r[5]) == owner or str(r[5]).startswith("~unknown:")]
        here = [r for r in rows if room is not None and room in self._rang_in.get(int(r[0]), ())]
        row = next(iter([*mine, *here]), None)
        return (int(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4])) if row is not None else None

    def _alarm_over(self, entry_id: int, device_id: str) -> None:
        self._rang_in.pop(entry_id, None)
        if self._on_ringing is not None:
            self._on_ringing(device_id)

    def snooze_ringing(self, device_id: str, *, owner: str = "", room: str | None = None, seconds: int = DEFAULT_SNOOZE_S) -> dict[str, object] | None:
        """Snooze the currently ringing alarm while preserving any recurring ``wall_time``."""
        due = self._clock() + max(1, int(seconds))
        with self._db_lock:
            with self._db:
                if (row := self._active_alarm(device_id, owner, room=room)) is None:
                    return None
                self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, ring_until = 0.0, attempts = 0 WHERE id = ?", (_PEND, float(due), row[0]))
        self._schedule_from_any_thread(row[0], float(due))
        self._alarm_over(row[0], device_id)
        return {"id": row[0], "wall_time": row[1], "label": row[2], "recur": row[3], "snooze_s": int(seconds)}

    def stop_ringing(self, device_id: str, *, owner: str = "", room: str | None = None) -> dict[str, object] | None:
        """Stop an actively ringing alarm; repeating alarms advance strictly after ``now``."""
        now, next_due = self._clock(), None
        with self._db_lock:
            with self._db:
                if (row := self._active_alarm(device_id, owner, room=room)) is None:
                    return None
                eid, wt, label, recur, tz = row
                if recur and wt:
                    next_due, _ = next_occurrence(wt, recur, tz or self.tz_name, after_epoch=now, allow_today_past_fold=False)
                    self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, ring_until = 0.0, attempts = 0 WHERE id = ?", (_PEND, float(next_due), eid))
                else:
                    self._db.execute(f"UPDATE {_TABLE} SET fired = ?, ring_count = 0, ring_until = 0.0 WHERE id = ?", (_DONE, eid))
        self._cancel_tasks_from_any_thread([eid])
        if next_due is not None:
            self._schedule_from_any_thread(eid, next_due)
        self._alarm_over(eid, device_id)
        return {"id": eid, "wall_time": wt, "label": label, "recur": recur}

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

    def _countdowns(self, device_id: str, owner: str) -> list[tuple[int, str, int, float, bool]]:
        """``(id, label, duration, due, quiet)`` of what counts down here for ``owner``, soonest first: never an alarm or a reminder."""
        with self._db_lock:
            rows = self._db.execute(
                f"SELECT id, label, duration_s, due_epoch, quiet FROM {_TABLE} "
                "WHERE device_id = ? AND owner = ? AND fired = ? AND kind = 'timer' ORDER BY due_epoch ASC",
                (device_id, owner, _PEND)).fetchall()
        return [(int(i), str(lab or ""), int(dur), float(due), bool(q)) for i, lab, dur, due, q in rows]

    def _has_pending(self, device_id: str, owner: str) -> bool:
        with self._db_lock:
            return self._db.execute(f"SELECT 1 FROM {_TABLE} WHERE device_id = ? AND owner = ? AND fired IN (?, ?) LIMIT 1",
                                    (device_id, owner, _PEND, _RING)).fetchone() is not None

    def pending_ids(self, device_id: str, *, owner: str = "", label: str | None = None,
                    quiet_only: bool = False) -> list[int]:
        """Snapshot matching pending IDs without changing their delivery."""
        return [tid for tid, lab, dur, _due, quiet in self._countdowns(device_id, owner) if (quiet or not quiet_only)
                and (label is None or _norm_label(lab or describe_duration(dur)) == _norm_label(label))]

    def cancel_all(self, device_id: str, *, owner: str = "") -> int:
        """Remove everything ``(device_id, owner)`` still has to come, alarms and reminders too: that visit is over. Thread-safe."""
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                mine = (device_id, owner, _PEND, _RING)
                rows = self._db.execute("SELECT id FROM timers WHERE device_id = ? AND owner = ? AND fired IN (?, ?)", mine).fetchall()
                cancelled.extend(int(r[0]) for r in rows)
                if rows:
                    self._db.execute("DELETE FROM timers WHERE device_id = ? AND owner = ? AND fired IN (?, ?)", mine)
        self._cancel_tasks_from_any_thread(cancelled)
        return len(cancelled)

    def cancel_label(self, device_id: str, label: str, *, owner: str = "") -> int:
        """Cancel unfired timers for ``(device_id, owner)`` matching ``label``. Thread-safe."""
        ids = self.pending_ids(device_id, owner=owner, label=label)
        self.cancel_ids(ids)
        return len(ids)

    def remaining(self, device_id: str, *, owner: str = "") -> list[tuple[str, int]]:
        """Unfired timers for ``(device_id, owner)`` as ``(label_or_duration, whole_seconds_left)``, soonest first."""
        now = self._clock()
        out = [(describe_duration(dur) if (quiet or not lab) else lab, max(0, round((due - now) / self.time_scale)))
               for _tid, lab, dur, due, quiet in self._countdowns(device_id, owner)]
        return sorted(out, key=lambda x: x[1])

    def open_items(self, device_id: str, *, owner: str = "", quiet: bool = False) -> list[str]:
        """Prompt lines for ``(device_id, owner)``: ``label (time left)``, or durations only when ``quiet``."""
        now = self._clock()
        items = [(max(0, round((due - now) / self.time_scale)), describe_duration(dur) if quiet or row_quiet or not lab else lab)
                 for _tid, lab, dur, due, row_quiet in self._countdowns(device_id, owner)]
        return [f"{name} ({_format_left(left)} left)" for left, name in sorted(items, key=lambda pair: pair[0])]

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

    def connected_voice_clients(self, *, exclude_conn: NotifyTarget | None = None) -> list[tuple[str, NotifyTarget, str, tuple[str | None, ...]]]:
        """Snapshot ``(device_id, conn, room, owners)`` for connected non-smoke voice clients."""
        with self._room_lock:
            return [(dev_id, c, room, self._owners_of(c)) for dev_id, conns in self._conns.items() for c in conns
                    if id(c) not in self._smoke and c is not exclude_conn and (room := self._conn_rooms.get(id(c)))]

    def known_rooms(self) -> frozenset[str]:
        with self._room_lock:
            return frozenset(self._known_rooms)

    def queue_room_announcement(self, device_id: str, conn: NotifyTarget, room: str, text: str, *, asker_device_id: str, asker_owner: str, expires_after_s: float = 120.0) -> bool:
        """Queue one announcement for ``conn`` (FIFO, once per client). Returns True if idle now."""
        loop = self._loop
        if loop is None or self._closed or loop.is_closed():
            return False
        entry = _QueuedAnnouncement(device_id, id(conn), room, f"ann-{uuid.uuid4().hex[:12]}", text, self._clock(), expires_after_s, asker_device_id, asker_owner)
        idle_now = not conn.busy

        def enqueue() -> None:
            if not self._closed:
                self._room_queue.append(entry)
                self._expiry_handles.append(loop.call_later(expires_after_s + 0.01, self.sweep_expired_announcements))
                self.schedule_deliver_due(device_id)

        try:
            loop.call_soon_threadsafe(enqueue)
        except RuntimeError:
            return False
        return idle_now

    def sweep_expired_announcements(self) -> None:
        if self._closed:
            return
        self._expiry_handles = [h for h in self._expiry_handles if not h.cancelled()]
        now, kept, expired = self._clock(), list[_QueuedAnnouncement](), list[_QueuedAnnouncement]()
        for entry in self._room_queue:
            (expired if now - entry.at > entry.expires_after_s else kept).append(entry)
        self._room_queue = kept
        for entry in expired:
            self.tell(entry.asker_device_id, entry.asker_owner, f"My announcement to the {entry.room} expired before it could be played.")

    async def _deliver_room_queue(self, device_id: str) -> None:
        self.sweep_expired_announcements()
        for entry in [e for e in self._room_queue if e.device_id == device_id]:
            if entry not in self._room_queue:
                continue
            target = next((c for c in list(self._conns.get(device_id, ())) if id(c) == entry.conn_id and id(c) not in self._smoke), None)
            if target is None or target.busy:
                continue
            self._room_queue.remove(entry)
            try:
                await target.send_msg(m.Notify(kind="announcement", notify_id=entry.notify_id, text=entry.text, household=True))
            except (ConnectionError, OSError, RuntimeError):
                log.warning("announcement delivery failed device=%s", device_id)
                self.unregister_connection(device_id, target)
                self.tell(entry.asker_device_id, entry.asker_owner, f"Couldn't reach the {entry.room} for your announcement.")

    async def deliver_due(self, device_id: str, *, owner: str | None = None) -> None:
        """Deliver due, unfired timers belonging to ``device_id`` (optionally restricted to ``owner``)."""
        if self._closed:
            return
        await self._deliver_notices(device_id, owner=owner)
        await self._deliver_room_queue(device_id)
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
                f"SELECT id FROM {_TABLE} WHERE fired IN (?, ?) AND due_epoch <= ? AND ("
                "(device_id = ? AND target_owner = '' AND (? IS NULL OR owner = ?)) OR "
                "(target_owner != '' AND (? IS NULL OR target_owner = ?))"
                ") ORDER BY due_epoch ASC",
                (_PEND, _RING, now, device_id, owner, owner, owner, owner),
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
            device_id, due_epoch, owner, kind, target_owner = info
            now = self._clock()
            if due_epoch > now:
                self._schedule_task(tid, due_epoch)
                return
            if kind != "timer":
                await self._try_fire_entry(tid, now=now, owner=owner, kind=kind, target_owner=target_owner)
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

    async def _try_fire_entry(self, tid: int, *, now: float, owner: str, kind: str, target_owner: str) -> None:
        with self._db_lock:
            row = None if self._closed else self._db.execute(
                f"SELECT device_id, label, due_epoch, fired, quiet, wall_time, recur, tz, ring_count, ring_until FROM {_TABLE} WHERE id = ? AND fired IN (?, ?)",
                (tid, _PEND, _RING)).fetchone()
        if row is None:
            return
        dev_id, label, due_ep, _fired, quiet, wt, recur, tz, rcnt, runtil = str(row[0]), str(row[1]), float(row[2]), int(row[3]), bool(row[4]), str(row[5]), str(row[6]), str(row[7]), int(row[8]), float(row[9])
        eff_owner, is_cross = target_owner or owner, bool(target_owner)
        if kind == "alarm":
            missed = (rcnt == 0 and (now - due_ep) > ALARM_RING_MAX_S) or (runtil > 0 and now >= runtil) or rcnt >= ALARM_RING_MAX_COUNT
            text, ha_text = _alarm_text(wt, label, quiet=quiet, missed=missed), _alarm_text(wt, label, quiet=True, missed=missed)
            ok = await self._deliver_entry(tid, dev_id, text, due_ep, owner=eff_owner, kind=kind, ha_text=ha_text, allow_ha=not is_cross and owner not in self._smoke_owners)
            if not ok and not missed:
                self._next_try[tid] = (wake := now + self._backoff_fn(0))
                self._schedule_task(tid, wake)
                return
            self._next_try.pop(tid, None)
            if ok and not missed and self._on_alert is not None:
                self._on_alert(dev_id)
            if not ok and missed:
                return
            if missed or rcnt + 1 >= ALARM_RING_MAX_COUNT:
                self._finish_entry(tid, now=now, wall_time=wt, recur=recur, tz=tz)
                self._alarm_over(tid, dev_id)
            else:
                next_ring = now + ALARM_RING_INTERVAL_S
                with self._db_lock:
                    if not self._closed:
                        with self._db:
                            self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = ?, ring_until = ? WHERE id = ? AND fired IN (?, ?)",
                                             (_RING, float(next_ring), rcnt + 1, float(runtil if runtil > 0 else now + ALARM_RING_MAX_S), tid, _PEND, _RING))
                self._schedule_task(tid, next_ring)
                if self._on_ringing is not None:
                    self._on_ringing(dev_id)
            return
        late = (now - due_ep) > self.late_after_s
        ws_txt, ha_txt = _reminder_text(label, quiet=quiet or eff_owner.startswith("~unknown"), late=late), _reminder_text("", quiet=True, late=late)
        ok = await (self._deliver_cross_person(tid, eff_owner, ws_txt, ha_txt, due_ep) if is_cross else self._deliver_entry(tid, dev_id, ws_txt, due_ep, owner=eff_owner, kind=kind, ha_text=ha_txt, allow_ha=owner not in self._smoke_owners))
        if ok:
            self._next_try.pop(tid, None)
            if self._on_alert is not None:
                self._on_alert(dev_id)
            self._finish_entry(tid, now=now, wall_time=wt, recur=recur, tz=tz)

    def _finish_entry(self, tid: int, *, now: float, wall_time: str, recur: str, tz: str) -> None:
        next_due: float | None = None
        with self._db_lock:
            if not self._closed:
                with self._db:
                    if recur and wall_time:
                        next_due, _ = next_occurrence(wall_time, recur, tz or self.tz_name, after_epoch=now, allow_today_past_fold=False)
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, ring_until = 0.0, attempts = 0 WHERE id = ? AND fired IN (?, ?)", (_PEND, float(next_due), tid, _PEND, _RING))
                    else:
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, ring_count = 0, ring_until = 0.0 WHERE id = ? AND fired IN (?, ?)", (_DONE, tid, _PEND, _RING))
        if next_due is not None:
            self._schedule_task(tid, next_due)

    def _others_there(self, device_id: str, owner: str) -> bool:
        """Somebody else the core knows by name is connected to this device, and would hear it too."""
        return any(o and not o.startswith("~unknown:") and o != owner
                   for c in list(self._conns.get(device_id, ())) for o in self._owners_of(c))

    async def _deliver_cross_person(self, tid: int, target_owner: str, text: str, least: str, due: float) -> bool:
        targets, ok = self._owner_targets(target_owner), False
        for dev_id, conn in targets:
            msg = _entry_notify("reminder", tid, due, least if self._others_there(dev_id, target_owner) else text)
            try:
                await conn.send_msg(msg)
                ok = True
            except (ConnectionError, OSError, RuntimeError):
                log.warning("reminder notify delivery failed id=%d device=%s", tid, dev_id)
                self.unregister_connection(dev_id, conn)
        return ok

    async def _deliver_entry(self, tid: int, device_id: str, text: str, due: float, *, owner: str, kind: str, ha_text: str, allow_ha: bool) -> bool:
        ok = False
        targets = self._idle_targets(device_id, owner) if self.mode != AnnounceMode.HA_ONLY else []
        if kind == "alarm":  # the house speaker is heard in every room of this device
            heard_by = targets or list(self._conns.get(device_id, ()))
            self._rang_in[tid] = frozenset(r for c in heard_by if (r := self._conn_rooms.get(id(c))))
        if targets:
            shared = kind == "reminder" and self._others_there(device_id, owner)
            msg = _entry_notify(kind, tid, due, ha_text if shared else text)
            for target in targets:
                try:
                    await target.send_msg(msg)
                    ok = True
                except (ConnectionError, OSError, RuntimeError):
                    log.warning("entry notify delivery failed id=%d device=%s", tid, device_id)
                    self.unregister_connection(device_id, target)
        if not ok and allow_ha and self.mode in (AnnounceMode.WS_THEN_HA, AnnounceMode.HA_ONLY) and self._announcer is not None:
            try:
                ok = bool(await asyncio.to_thread(self._announcer, ha_text))
            except Exception as exc:  # noqa: BLE001
                log.warning("entry ha delivery failed id=%d device=%s err=%s", tid, device_id, type(exc).__name__)
        return ok

    def _peek(self, tid: int) -> tuple[str, float, str, str, str] | None:
        with self._db_lock:
            row = None if self._closed else self._db.execute(
                f"SELECT device_id, due_epoch, owner, kind, target_owner FROM {_TABLE} WHERE id = ? AND fired IN (?, ?)",
                (tid, _PEND, _RING)).fetchone()
            return (str(row[0]), float(row[1]), str(row[2]), str(row[3]), str(row[4])) if row is not None else None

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
        known_people: Mapping[str, str] | None = None,
        remind_others_fn: Callable[[], bool] | None = None,
        room: str | None = None,
    ) -> None:
        self._room = room
        self._scheduler = scheduler
        self._device_id = device_id
        self._owner = owner
        self._quiet = quiet
        self._cancel = cancel
        self._known_people: dict[str, str] = dict(known_people or {})
        self._remind_others_fn = remind_others_fn
        self._lock = threading.Lock()
        self._made: list[int] = []
        self._pending: list[tuple[int, str]] = []
        self._cancelled: set[int] = set()

    def alarm_env(self) -> dict[str, object]:
        return {"now_epoch": self._scheduler._clock(), "tz_name": self._scheduler.tz_name or "",
                "known_people": self._known_people, "can_remind_others": self.can_remind_others(),
                "alarm_ringing": self.has_ringing()}

    @property
    def tz_name(self) -> str | None:
        return self._scheduler.tz_name

    def can_remind_others(self) -> bool:
        return bool(self._remind_others_fn()) if self._remind_others_fn is not None else False

    def _set_entry(self, **entry: Any) -> int:
        """Kept at once, unlike a countdown, but gone again with a turn that is broken off."""
        with self._lock:
            if self._cancel is not None and self._cancel.is_set():
                from household.llm import TurnCancelled
                raise TurnCancelled("turn cancelled")
            made = self._scheduler.set_entry(self._device_id, **entry)
            self._made.append(made)
            return made

    def set_alarm(self, due_epoch: float, *, wall_time: str = "", recur: str = "", label: str = "") -> int:
        return self._set_entry(kind="alarm", due_epoch=due_epoch, label=label, owner=self._owner, quiet=self._quiet, wall_time=wall_time, recur=recur)

    def list_alarms(self) -> list[dict[str, object]]:
        return self._scheduler.list_entries(self._device_id, kind="alarm", owner=self._owner)

    def cancel_alarms(self, *, wall_time: str | None = None, label: str | None = None,
                      target_date: str | None = None, weekday: int | None = None, recur: str | None = None,
                      period: str | None = None) -> list[dict[str, object]]:
        return self._scheduler.cancel_entries(self._device_id, kind="alarm", owner=self._owner, wall_time=wall_time, label=label, quiet_only=self._quiet,
                                              target_date=target_date, weekday=weekday, recur=recur, period=period)

    def snooze_alarm(self, seconds: int = DEFAULT_SNOOZE_S) -> dict[str, object] | None:
        return self._scheduler.snooze_ringing(self._device_id, owner=self._owner, room=self._room, seconds=seconds)

    def stop_alarm(self) -> dict[str, object] | None:
        return self._scheduler.stop_ringing(self._device_id, owner=self._owner, room=self._room)

    def has_ringing(self) -> bool:
        return self._scheduler.is_ringing(self._device_id, owner=self._owner, room=self._room)

    def set_reminder(self, due_epoch: float, *, label: str, wall_time: str = "", recur: str = "", target_owner: str = "") -> int:
        return self._set_entry(kind="reminder", due_epoch=due_epoch, label=label, owner=self._owner, quiet=self._quiet if not target_owner else False, wall_time=wall_time, recur=recur, target_owner=target_owner)

    def list_reminders(self) -> list[dict[str, object]]:
        return self._scheduler.list_entries(self._device_id, kind="reminder", owner=self._owner)

    def cancel_reminders(self, *, label: str | None = None, entry_id: int | None = None) -> list[dict[str, object]]:
        return self._scheduler.cancel_entries(self._device_id, kind="reminder", owner=self._owner, label=label, entry_id=entry_id, quiet_only=self._quiet)

    def update_reminder(self, entry_id: int, due_epoch: float, *, wall_time: str = "", recur: str | None = None) -> bool:
        return self._scheduler.update_entry_time(entry_id, self._device_id, owner=self._owner, due_epoch=due_epoch, wall_time=wall_time, recur=recur)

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
        now = self._scheduler._clock()
        return sorted([(describe_duration(dur) if self._quiet or quiet or not label else label,
                        max(0, round((due - now) / self._scheduler.time_scale)))
                       for tid, label, dur, due, quiet in self._scheduler._countdowns(self._device_id, self._owner) if tid not in self._cancelled] + staged, key=lambda x: x[1])
