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
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, assert_never

from onmysayso_protocol import messages as m
from onmysayso_tools.alarm_pick import hour_minute, skipped_days
from onmysayso_tools.alarm_skills import QUIET_S, VISITOR_S
from onmysayso_tools.alarm_time import day_of, format_clock, next_occurrence, recur_is_known, resolve_local_dt, resolve_tz
from onmysayso_tools.announce import announcement
from onmysayso_tools.announce_skill import normalize_room
from onmysayso_tools.logic import _norm_label, describe_duration

from household.authority import ProfileName
from household.config import AnnounceMode

if TYPE_CHECKING:
    from onmysayso_memory.people import PersonId

    from household.llm import CancelHandle
    from household.policy import TurnDecision

log = logging.getLogger("core_py.timers")

UNKNOWN_OWNER = "~unknown"
VISITOR = "~visitor:"  # + room: alarms and reminders of guests and unknown voices belong to the room, not to one connection
DEVICE_OWNER = "~device"  # timers set on a shared household device, which outlive any one connection
TIMER_PENDING = 0
TIMER_FIRED = 1
ENTRY_GAVE_UP = 2
ENTRY_RINGING = 3
ALARM_RING_INTERVAL_S, ALARM_RING_MAX_S, ALARM_RING_MAX_COUNT, DEFAULT_SNOOZE_S = 60.0, 600.0, 10, 540
DEFAULT_MAX_ATTEMPTS = 6
DEFAULT_LATE_AFTER_S = 30.0
SATELLITE_GRACE_S = 3.0  # a satellite drops an announcement by its own clock, and says so: it is given this long
MISSED_AFTER_S = 7200.0  # an alarm that comes later than this (the core was off, the clock jumped) is told as missed; before, it rings
LOOK_AGAIN_S = 30.0  # never sleep longer without looking at the clock: it may have been set
WORDS_KEPT_S = 86400.0  # what a finished entry was about
UNHEARD_S = 600.0  # a reminder for somebody else that nobody heard: tell the one who set it
NOTICE_KEPT_S = 3600.0  # a notice nobody could hear for this long is old news ...
UNHEARD_KEPT_S = 86400.0  # ... but that a reminder was not heard is worth knowing for a day
VISITOR_TOLD_S = 7 * 86400.0  # an alarm of a visitor that never rang is told as missed when somebody is there again
_TABLE, _PEND, _DONE, _RING, _KINDS = "timers", 0, 1, 3, ("timer", "alarm", "reminder")


def _is_nobody(owner: str | None) -> bool:
    """An owner that names no person."""
    return not owner or owner.startswith(("~unknown", VISITOR))


def _alarm_text(wall_time: str, label: str, *, quiet: bool, missed: bool, late: bool = False) -> str:
    if quiet or (not wall_time and not label):
        return "You missed an alarm (late)." if missed else "Your alarm is ringing."
    name = f"{format_clock(*(int(p) for p in wall_time.split(':', 1)))} alarm" if ":" in wall_time else (f"{label} alarm" if label else "alarm")
    return f"You missed your {name} (late)." if missed else f"Your {name} is ringing{' (late)' if late else ''}."


def _reminder_text(label: str, *, quiet: bool, late: bool) -> str:
    sfx = " (late)" if late else ""
    return f"You have a reminder{sfx}." if (quiet or not label) else f"Reminder: {label}{sfx}."


def speaks_hosted(conn: object) -> bool:
    """Whether the client on ``conn`` has a hosted voice: only such a client is told what must stay home."""
    return m.HOSTED_SPEECH in ((getattr(conn, "caps", None) or {}).get(m.SPEECH) or ())


def _set_private(conn: object) -> bool:
    """Whether the device on ``conn`` is set to private or off the record: by its settings, or as its last turn said."""
    return (getattr(conn, "standing_mode", False) is True
            or getattr(getattr(conn, "device", None), "default_mode", "normal") not in ("normal", None))


def _mark(conn: object, *, keep: bool) -> bool | None:
    return True if (keep or _set_private(conn)) and speaks_hosted(conn) else None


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
    kept_s: float = NOTICE_KEPT_S
    household: bool = False  # nothing private in it: it is said as it is, whoever is in the room
    stays_home: bool = False  # not to be said by a hosted voice


@dataclass(eq=False)
class _QueuedAnnouncement:
    """For a room, not for one of its connections: a satellite that comes back is told what waited for it."""

    device_id: str
    room: str
    notify_id: str
    text: str
    at: float
    expires_after_s: float
    asker_device_id: str
    asker_owner: str
    sent: bool = False  # the satellite has it, and says when it begins to play it
    known: threading.Event = field(default_factory=threading.Event)  # it began to play, or it is lost
    playing: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    asking: bool = False  # the asker's answer still waits for this: they hear there that it is lost, and not once more
    stays_home: bool = False

    def state(self, timeout: float) -> bool | None:
        """Whether it has begun to play, after waiting up to so many seconds; None: nobody will hear it."""
        self.known.wait(timeout)
        with self.lock:
            self.asking = False
            return self.playing if self.playing or not self.known.is_set() else None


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
        allow_ha_for: Callable[[str], bool] | None = None,
        same_place: Callable[[str, str], bool] | None = None,
        late_after_s: float = DEFAULT_LATE_AFTER_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_fn: Callable[[int], float] | None = None,
        on_alert: Callable[[str], None] | None = None,
        on_ringing: Callable[[str], None] | None = None,
        tz_name: str | None = None,
        may_say_hosted: Callable[[], bool],
    ) -> None:
        self._may_say_hosted = may_say_hosted  # the household's choice for a line said outside any turn
        self._on_alert = on_alert
        self.name_of: Callable[[str], str] = str.capitalize  # how a person is called
        self._on_ringing = on_ringing  # an alarm on that device began to ring, rang again, or ended
        self.tz_name = tz_name
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.time_scale = time_scale
        self._clock = clock
        self.mode = AnnounceMode(mode)
        self._announcer = announcer
        self._allow_ha_for = allow_ha_for
        self._same_place = same_place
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
                target_owner TEXT NOT NULL DEFAULT '',
                room TEXT NOT NULL DEFAULT '',
                skips TEXT NOT NULL DEFAULT '',
                quieted INTEGER NOT NULL DEFAULT 0,
                unsaid INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS timers_pending ON timers(fired, due_epoch);
        """)
        self._migrate()
        self._mend()
        self._db.commit()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._closed = False
        self._conns: dict[str, list[NotifyTarget]] = {}
        self._connection_owner: dict[int, Callable[[], str | tuple[str | None, ...] | None]] = {}
        self._belongs_to: dict[int, Callable[[], str | None]] = {}
        self._sure: dict[int, Callable[[], bool]] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._in_flight: set[int] = set()
        self._next_try: dict[int, float] = {}
        self._notices: list[_Notice] = []  # not heard yet; event loop only
        self._room_lock = threading.Lock()
        self._conn_rooms: dict[int, str] = {}
        self._house_rooms: dict[int, str] = {}  # id() of a satellite's connection -> its room of the house: never a chat or a call
        self._known_rooms: dict[str, str] = {}  # device -> its room, also while it is away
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
            ("room", "TEXT NOT NULL DEFAULT ''"),
            ("skips", "TEXT NOT NULL DEFAULT ''"),
            ("quieted", "INTEGER NOT NULL DEFAULT 0"),
            ("unsaid", "INTEGER NOT NULL DEFAULT 0"),
            ("stays_home", "INTEGER NOT NULL DEFAULT 0"),  # set in a conversation kept at home: its words stay there
        ):
            if col not in cols:
                self._db.execute(f"ALTER TABLE {_TABLE} ADD COLUMN {col} {ddl}")

    def _mend(self) -> None:
        """One damaged row must not stop the others. What can still ring, rings; the rest is kept aside."""
        for eid, due, kind, wt, recur, tz, skips in self._db.execute(
                f"SELECT id, due_epoch, kind, wall_time, recur, tz, skips FROM {_TABLE} WHERE fired IN (?, ?)", (_PEND, _RING)).fetchall():
            fixes: dict[str, object] = {}
            if not isinstance(due, (int, float)) or not math.isfinite(due) or kind not in _KINDS:
                fixes = {"fired": ENTRY_GAVE_UP}
            else:
                try:
                    resolve_tz(str(tz) or self.tz_name)
                except (ValueError, OSError, KeyError):
                    fixes["tz"] = ""
                if wt and hour_minute(str(wt)) is None:
                    local = dt.datetime.fromtimestamp(float(due), resolve_tz("" if "tz" in fixes else str(tz) or self.tz_name))
                    fixes["wall_time"] = f"{local.hour:02d}:{local.minute:02d}"
                if recur and not recur_is_known(str(recur)):
                    fixes["recur"] = ""
                try:
                    skipped_days({"skips": skips})
                except ValueError:
                    fixes["skips"] = ""
            if fixes:
                log.warning("damaged entry id=%s: %s", eid, "left out" if "fired" in fixes else f"mended {', '.join(sorted(fixes))}")
                self._db.execute(f"UPDATE {_TABLE} SET {', '.join(f'{k} = ?' for k in fixes)} WHERE id = ?", (*fixes.values(), eid))

    def drop_words(self) -> None:
        """What is over keeps its words for a day, for "what was it?", and no longer."""
        with self._db_lock:
            if not self._closed:
                with self._db:
                    self._db.execute(f"UPDATE {_TABLE} SET label = '', unsaid = 0 WHERE fired IN (?, ?) AND label != '' AND due_epoch < ?",
                                     (_DONE, ENTRY_GAVE_UP, self._clock() - WORDS_KEPT_S))
                    self._db.execute(f"UPDATE {_TABLE} SET fired = ? WHERE fired = ? AND owner LIKE '{VISITOR}%' AND due_epoch < ?", (ENTRY_GAVE_UP, _PEND, self._clock() - VISITOR_TOLD_S))

    async def _drop_words_every_hour(self) -> None:
        while not self._closed:
            self.drop_words()
            await asyncio.sleep(3600.0)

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
        words = loop.create_task(self._drop_words_every_hour())
        self._bg_tasks.add(words)
        words.add_done_callback(self._bg_tasks.discard)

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
        belongs_to: Callable[[], str | None] = lambda: None,
        sure: Callable[[], bool] = lambda: True,
        smoke: bool = False,
        room: str | None = None,
        in_house: bool = True,
    ) -> None:
        """Register a connected device after ``hello.ok`` and schedule overdue delivery without blocking.

        ``owner``: for whom it speaks now, that is who spoke there last. ``belongs_to``: whose account it is, whoever spoke last.
        ``sure``: False when the last voice there may have been somebody else's; then no words of a reminder are said.

        When ``smoke`` is True, the connection is excluded from household delivery targets and overdue delivery is not
        scheduled on connect; only notifications created for its own session owner may reach it.
        ``in_house`` False: ``room`` is a chat or a call and no room of the house, so nothing is announced there.
        """
        with self._room_lock:
            self._connection_owner[id(conn)] = owner
            self._belongs_to[id(conn)] = belongs_to
            self._sure[id(conn)] = sure
            if smoke:
                self._smoke.add(id(conn))
                for o in self._owners_of(conn):
                    if o:
                        self._smoke_owners.add(o)
            else:
                self._smoke.discard(id(conn))
                if isinstance(room, str) and room.strip():
                    self._conn_rooms[id(conn)] = room.strip()
                    if in_house:
                        self._house_rooms[id(conn)] = room.strip()
                        self._known_rooms[device_id] = room.strip()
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
            self._belongs_to.pop(id(conn), None)
            self._sure.pop(id(conn), None)
            self._conn_rooms.pop(id(conn), None)
            self._house_rooms.pop(id(conn), None)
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

    def _idle(self, conn: NotifyTarget) -> bool:
        return (not conn.busy or id(conn) in self._waiting_on_tool) and id(conn) not in self._smoke

    def _account_targets(self, device_id: str, owner: str) -> list[NotifyTarget]:
        """Idle connections of ``owner``'s own account on which somebody else spoke last: they are heard there, their words are not."""
        return [c for c in list(self._conns.get(device_id, ())) if self._idle(c) and not _is_nobody(owner) and self._belongs_to.get(id(c), lambda: None)() == owner]

    def _room_targets(self, device_id: str, room: str) -> list[NotifyTarget]:
        """One idle connection of this device in ``room``, whoever it is for."""
        return [c for c in list(self._conns.get(device_id, ())) if self._idle(c) and (not room or self._conn_rooms.get(id(c)) == room)][:1]

    def _targets_of(self, target_owner: str, *, from_device: str | None = None) -> list[tuple[str, NotifyTarget, bool]]:
        """Where somebody can be told something: ``(device, connection, it speaks for them now)``."""
        out = [(d, c, target_owner in self._owners_of(c)) for d, cs in list(self._conns.items()) for c in list(cs)
               if self._idle(c) and (from_device is None or self._same_place is None or self._same_place(from_device, d))
               and (target_owner in self._owners_of(c) or self._belongs_to.get(id(c), lambda: None)() == target_owner)]
        return out

    def set_entry(self, device_id: str, *, kind: str, due_epoch: float, label: str = "", owner: str = "", quiet: bool = False,
                  wall_time: str = "", recur: str = "", tz: str = "", target_owner: str = "", duration_s: int = 0, room: str = "",
                  stays_home: bool = False) -> int:
        """Schedule a persisted alarm or reminder on the shared scheduler. The same one twice is one."""
        stored = "" if quiet else (label or "").strip()
        if (same := self.same_entry(device_id, kind=kind, due_epoch=due_epoch, label=stored, owner=owner, wall_time=wall_time, recur=recur, target_owner=target_owner, room=room)) is not None:
            if stays_home:
                self.keep_at_home([same])
            return same
        with self._db_lock:
            with self._db:
                cur = self._db.execute(
                    f"INSERT INTO {_TABLE}(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts, "
                    "kind, wall_time, recur, tz, ring_count, ring_until, target_owner, room, stays_home) VALUES (?,?,?,?,?,?,?,0,?,?,?,?,0,0.0,?,?,?)",
                    (device_id, owner, stored, int(duration_s), float(due_epoch), _PEND, 1 if quiet else 0,
                     kind, wall_time, recur, tz or self.tz_name or "", target_owner, room, int(stays_home)))
                eid = int(cur.lastrowid or 0)
        self._schedule_from_any_thread(eid, float(due_epoch))
        return eid

    def same_entry(self, device_id: str, *, kind: str, due_epoch: float, label: str, owner: str, wall_time: str, recur: str, target_owner: str, room: str, but: int = 0) -> int | None:
        """One that is equal: a repeating one also while it rings, is snoozed or leaves out a day. A reminder without words is equal to none."""
        if not wall_time or (kind == "reminder" and not label):
            return None
        with self._db_lock:
            row = None if self._closed else self._db.execute(
                f"SELECT id FROM {_TABLE} WHERE device_id = ? AND owner = ? AND room = ? AND kind = ? AND wall_time = ? AND recur = ? AND label = ? AND target_owner = ? AND id != ? "
                "AND fired IN (?, ?) AND (recur != '' OR ABS(due_epoch - ?) < 60)", (device_id, owner, room, kind, wall_time, recur, label, target_owner, but, _PEND, _RING, float(due_epoch))).fetchone()
        return int(row[0]) if row is not None else None

    def bring_back(self, entry_id: int, day: dt.date | None = None) -> bool:
        """Days that were left out (``day``, or all) come again. False: none was."""
        with self._db_lock:
            with self._db:
                wt, recur, tz, skips, due, fired = self._db.execute(f"SELECT wall_time, recur, tz, skips, due_epoch, fired FROM {_TABLE} WHERE id = ?", (entry_id,)).fetchone()
                left = [x for x in str(skips).split(",") if x]
                kept = ",".join(x for x in left if day is not None and x != day.isoformat())
                if kept == ",".join(left):
                    return False
                soonest = min(float(due), next_occurrence(str(wt), str(recur), str(tz) or self.tz_name, after_epoch=self._clock(), skips=kept)[0])
                self._db.execute(f"UPDATE {_TABLE} SET skips = ?, due_epoch = ? WHERE id = ?", (kept, soonest, entry_id))
        if fired == _PEND:
            self._schedule_from_any_thread(entry_id, soonest)
        return True

    def list_entries(self, device_id: str, *, kind: str, owner: str = "", room: str | None = None) -> list[dict[str, object]]:
        """Alarms or reminders still to come that ``owner`` may see: theirs on this device, those they set for somebody else or somebody set
        for them, and those a voice nobody knew set in ``room`` (they carry no words)."""
        keys = ("id", "device_id", "owner", "label", "due_epoch", "fired", "quiet", "wall_time", "recur", "tz", "target_owner", "skips", "kind", "room", "stays_home")
        with self._db_lock:
            rows = self._db.execute(
                f"SELECT {', '.join(keys)} FROM {_TABLE} WHERE kind = ? AND fired IN (?, ?) AND ("
                "(device_id = ? AND owner = ? AND target_owner = '') OR (target_owner != '' AND target_owner = ?) OR (target_owner != '' AND owner = ? AND ?) "
                "OR (device_id = ? AND owner = ?)) ORDER BY due_epoch ASC",
                (kind, _PEND, _RING, device_id, owner, owner, owner, not _is_nobody(owner) and owner != DEVICE_OWNER, device_id, f"{VISITOR}{room or ''}")).fetchall()
        return [{k: (bool(v) if k == "quiet" else v) for k, v in zip(keys, r, strict=True)} for r in rows]

    def skip_day(self, entry_id: int, day: dt.date) -> float:
        """Leave out one day of a repeating entry. Returns when it comes next."""
        with self._db_lock:
            with self._db:
                wt, recur, tz, skips, due = self._db.execute(f"SELECT wall_time, recur, tz, skips, due_epoch FROM {_TABLE} WHERE id = ?", (entry_id,)).fetchone()
                now = self._clock()
                today = dt.datetime.fromtimestamp(now, resolve_tz(str(tz) or self.tz_name)).date().isoformat()
                kept = ",".join(sorted({*(x for x in str(skips).split(",") if x >= today), day.isoformat()}))
                zone = resolve_tz(str(tz) or self.tz_name)
                due = float(due)
                if moves := day_of(dt.datetime.fromtimestamp(due, zone), (hour_minute(str(wt)) or (0, 0))[0]) == day:  # else what is snoozed, or comes before that day, stays
                    due, _ = next_occurrence(str(wt), str(recur), str(tz) or self.tz_name, after_epoch=now, skips=kept)
                self._db.execute(f"UPDATE {_TABLE} SET skips = ? WHERE id = ?", (kept, entry_id))
                if moves:
                    self._db.execute(f"UPDATE {_TABLE} SET due_epoch = ?, fired = ?, ring_count = 0 WHERE id = ?", (due, _PEND, entry_id))
        if moves:
            self._schedule_from_any_thread(entry_id, due)
        h, m = hour_minute(str(wt)) or (0, 0)
        after = max(now, resolve_local_dt(day, h, m, zone)[0].timestamp())
        return next_occurrence(str(wt), str(recur), str(tz) or self.tz_name, after_epoch=after, skips=kept)[0]

    def update_entry_time(self, entry_id: int, *, due_epoch: float, wall_time: str = "", recur: str = "") -> bool:
        """Move a pending reminder or alarm to a new time. Whose it is, is for the caller to know (``DeviceTimers``)."""
        with self._db_lock:
            with self._db:
                cur = self._db.execute(
                    f"UPDATE {_TABLE} SET due_epoch = ?, wall_time = ?, recur = ?, skips = '', fired = ?, ring_count = 0, attempts = 0 WHERE id = ? AND fired IN (?, ?)",
                    (float(due_epoch), wall_time, recur, _PEND, entry_id, _PEND, _RING))
                if cur.rowcount != 1:
                    return False
        self._schedule_from_any_thread(entry_id, float(due_epoch))
        return True

    def is_smoke(self, owner: str) -> bool:
        return owner in self._smoke_owners

    def ringing(self, device_id: str, *, owner: str | None = None, room: str | None = None) -> list[dict[str, object]]:
        """Alarms that ring on ``device_id``: all of them, or ``owner``'s and those of ``room``. As with an alarm clock, whoever is in the
        room may end one."""
        keys = ("id", "owner", "room", "quieted", "wall_time", "recur", "tz", "skips")
        with self._db_lock:
            rows = [] if self._closed else self._db.execute(
                f"SELECT {', '.join(keys)} FROM {_TABLE} WHERE device_id = ? AND kind = 'alarm' AND fired = ? ORDER BY due_epoch ASC", (device_id, _RING)).fetchall()
        found: list[dict[str, object]] = [dict(zip(keys, r, strict=True)) for r in rows]
        return [r for r in found if (owner is None and room is None) or r["owner"] == owner or (r["room"] == (room or "") and (room or _is_nobody(str(r["owner"]))))]

    def is_ringing(self, device_id: str, *, owner: str | None = None, room: str | None = None) -> bool:
        """True when an alarm is actively ringing on ``device_id``; with ``owner`` or ``room``, one that is theirs or rings there."""
        return bool(self.ringing(device_id, owner=owner, room=room))

    def end_ringing(self, entry_ids: list[int], device_id: str, *, again_in_s: int = 0, quieted: bool = False) -> None:
        """Stop these ringing alarms (a repeating one rings again on its next day), or let them ring again in ``again_in_s``."""
        now, wake, over = self._clock(), dict[int, float](), list[int]()
        with self._db_lock:
            if self._closed:
                return
            with self._db:
                for eid in entry_ids:
                    row = self._db.execute(f"SELECT wall_time, recur, tz, skips FROM {_TABLE} WHERE id = ? AND fired = ?", (eid, _RING)).fetchone()
                    if row is None:
                        continue
                    wt, recur, tz, skips = (str(x) for x in row)
                    if again_in_s > 0:
                        wake[eid] = now + again_in_s
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, attempts = 0, quieted = CASE WHEN ? THEN quieted + 1 ELSE 0 END WHERE id = ?",
                                         (_PEND, wake[eid], quieted, eid))
                    elif recur and wt:
                        wake[eid], _ = next_occurrence(wt, recur, tz or self.tz_name, after_epoch=now, skips=skips)
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, attempts = 0, quieted = 0 WHERE id = ?", (_PEND, wake[eid], eid))
                    else:
                        over.append(eid)
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, ring_count = 0 WHERE id = ?", (_DONE, eid))
        self._cancel_tasks_from_any_thread(over)
        for eid, due in wake.items():
            self._schedule_from_any_thread(eid, due)
        if self._on_ringing is not None:
            self._on_ringing(device_id)

    def tell_unsaid(self, owner: str) -> list[tuple[str, str, float, str, bool]]:
        """Reminders that came without their words because others were there: ``(label, wall time, due, tz, stays home)``. Told once."""
        with self._db_lock:
            if self._closed or _is_nobody(owner):
                return []
            with self._db:
                rows = self._db.execute(f"SELECT id, label, wall_time, due_epoch, tz, stays_home FROM {_TABLE} WHERE unsaid != 0 AND label != '' AND (target_owner = ? OR (owner = ? AND target_owner = '')) "
                                        "ORDER BY due_epoch ASC", (owner, owner)).fetchall()
                self._db.executemany(f"UPDATE {_TABLE} SET unsaid = 0 WHERE id = ?", [(r[0],) for r in rows])
        return [(str(r[1]), str(r[2]), float(r[3]), str(r[4]), bool(r[5])) for r in rows]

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

    def keep_at_home(self, ids: list[int]) -> None:
        with self._db_lock:
            if not self._closed:
                with self._db:
                    self._db.executemany(f"UPDATE {_TABLE} SET stays_home = 1 WHERE id = ?", [(i,) for i in ids])

    def kept_home(self, tid: int) -> bool:
        with self._db_lock:
            row = None if self._closed else self._db.execute(f"SELECT stays_home FROM {_TABLE} WHERE id = ?", (tid,)).fetchone()
        return row is not None and bool(row[0])

    def holds_kept_home(self, device_id: str, owner: str) -> bool:
        """Whether a countdown of theirs here has words that stay home."""
        return any(self.kept_home(row[0]) for row in self._countdowns(device_id, owner))

    def _stays_home(self, tid: int) -> bool:
        """For a line said outside any turn: its words stay home, or the household wants such lines said at home."""
        return self.kept_home(tid) or not self._may_say_hosted()

    def tell(self, device_id: str, owner: str, text: str, *, kept_s: float = NOTICE_KEPT_S, household: bool = False,
             stays_home: bool = False) -> None:
        """Say ``text`` to ``owner`` on a connection of theirs: now, or once they are connected and idle. Never on the house speaker,
        whatever the mode: it is about what this person asked for. Thread-safe."""
        loop = self._loop
        if loop is None or self._closed or loop.is_closed():
            return
        notice = _Notice(device_id, owner, text, self._clock(), kept_s, household, stays_home)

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
            if self._clock() - notice.at > notice.kept_s:
                continue
            heard = False
            msg = m.Notify(kind="announcement", notify_id=f"notice-{uuid.uuid4().hex[:12]}", text=notice.text, household=True if notice.household else None)
            for target in self._idle_targets(device_id, notice.owner):
                try:
                    await target.send_msg(replace(msg, stays_home=_mark(target, keep=notice.stays_home or not self._may_say_hosted())))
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
        stays_home: bool = False,
    ) -> int:
        """Schedule a persistent timer for ``(device_id, owner)`` (real seconds = ``seconds * time_scale``)."""
        now = self._clock()
        stored_label = "" if quiet else ((label or "").strip() or describe_duration(seconds))
        due_epoch = now + (seconds * self.time_scale)
        with self._db_lock:
            with self._db:
                cur = self._db.execute(
                    "INSERT INTO timers(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts, stays_home) "
                    "VALUES (?,?,?,?,?,?,?,0,?)",
                    (device_id, owner, stored_label, int(seconds), float(due_epoch), TIMER_PENDING, 1 if quiet else 0, int(stays_home)),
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

    def cancel_owner(self, owner: str) -> int:
        """Remove every pending or ringing scheduled entry owned by or targeting ``owner``. Thread-safe."""
        if not owner or _is_nobody(owner):
            return 0
        cancelled: list[int] = []
        with self._db_lock:
            with self._db:
                mine = (owner, owner, _PEND, _RING)
                rows = self._db.execute(
                    f"SELECT id FROM {_TABLE} WHERE (owner = ? OR target_owner = ?) AND fired IN (?, ?)",
                    mine,
                ).fetchall()
                cancelled.extend(int(r[0]) for r in rows)
                if rows:
                    self._db.execute(
                        f"DELETE FROM {_TABLE} WHERE (owner = ? OR target_owner = ?) AND fired IN (?, ?)",
                        mine,
                    )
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
            while (delay := wake_epoch - self._clock()) > 0:  # noqa: ASYNC110 - it waits for the clock on the wall
                await asyncio.sleep(min(delay, LOOK_AGAIN_S))
            await self._try_fire(tid)
        except asyncio.CancelledError:
            raise
        finally:
            if self._tasks.get(tid) is me:
                self._tasks.pop(tid, None)

    def connected_voice_clients(
        self, *, exclude_conn: NotifyTarget | None = None, device_filter: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, NotifyTarget, str, tuple[str | None, ...]]]:
        """Snapshot ``(device_id, conn, room, owners)`` for connected non-smoke voice clients."""
        with self._room_lock:
            return [(dev_id, c, room, self._owners_of(c)) for dev_id, conns in self._conns.items() for c in conns
                    if (device_filter is None or device_filter(dev_id))
                    and c is not exclude_conn and (room := self._house_rooms.get(id(c)))]

    def satellite_rooms(self, *, device_filter: Callable[[str], bool] | None = None) -> dict[str, str]:
        """device -> the room of the house it speaks in, also while it is away."""
        with self._room_lock:
            return {d: r for d, r in self._known_rooms.items() if device_filter is None or device_filter(d)}

    def known_rooms(self, *, device_filter: Callable[[str], bool] | None = None) -> frozenset[str]:
        with self._room_lock:
            return frozenset(r for d, r in self._known_rooms.items() if device_filter is None or device_filter(d))

    def queue_room_announcement(self, device_id: str, conn: NotifyTarget, room: str, text: str, *, asker_device_id: str, asker_owner: str,
                                stays_home: bool, expires_after_s: float = 120.0) -> Callable[[float], bool | None]:
        """Announce something in ``room`` through ``conn``'s device, after what waits there already. What is returned waits up to so many
        seconds (never on the event loop) and says whether it has begun to play (None: it was dropped); it is to be called once. Where somebody is talking it does not wait: not yet."""
        loop = self._loop
        if loop is None or self._closed or loop.is_closed():
            return lambda _timeout: False
        entry = _QueuedAnnouncement(device_id, room, f"ann-{uuid.uuid4().hex[:12]}", text, self._clock(), expires_after_s, asker_device_id, asker_owner,
                                    stays_home=stays_home)
        idle_now = not conn.busy
        entry.asking = idle_now

        def enqueue() -> None:
            if not self._closed:
                self._room_queue.append(entry)
                for after in (expires_after_s + 0.01, expires_after_s + SATELLITE_GRACE_S + 0.01):
                    self._expiry_handles.append(loop.call_later(after, self.sweep_expired_announcements))
                self.schedule_deliver_due(device_id)

        try:
            loop.call_soon_threadsafe(enqueue)
        except RuntimeError:
            return lambda _timeout: False
        return entry.state if idle_now else lambda _timeout: entry.state(0)

    def announcement_state(self, device_id: str, notify_id: str, state: str) -> None:
        """A satellite says what became of an announcement (``notify.state``). Event loop only."""
        entry = next((e for e in self._room_queue if e.notify_id == notify_id and e.device_id == device_id and e.sent), None)
        if entry is None:
            return
        self._room_queue.remove(entry)
        if state == "playing":
            entry.playing = True
            entry.known.set()
        else:
            self._announcement_lost(entry)

    def _announcement_lost(self, entry: _QueuedAnnouncement) -> None:
        with entry.lock:
            entry.known.set()
            if entry.asking:
                return
        self.tell(entry.asker_device_id, entry.asker_owner, f"My announcement to the {entry.room} expired before it could be played.", household=True)

    def sweep_expired_announcements(self) -> None:
        if self._closed:
            return
        self._expiry_handles = [h for h in self._expiry_handles if not h.cancelled() and h.when() > self._loop_time()]
        now = self._clock()
        for entry in [e for e in self._room_queue if now - e.at > e.expires_after_s + (SATELLITE_GRACE_S if e.sent else 0.0)]:
            self._room_queue.remove(entry)
            self._announcement_lost(entry)

    def _loop_time(self) -> float:
        return self._loop.time() if self._loop is not None else 0.0

    async def _deliver_room_queue(self, device_id: str) -> None:
        self.sweep_expired_announcements()
        for entry in [e for e in self._room_queue if e.device_id == device_id]:
            if entry.sent or entry not in self._room_queue:
                continue  # another delivery has it
            here = [c for c in self._idle_targets(device_id) if normalize_room(self._house_rooms.get(id(c), "")) == normalize_room(entry.room)]
            for target in here:
                entry.sent = True
                left = max(0, int(entry.expires_after_s - (self._clock() - entry.at)))
                try:
                    await target.send_msg(m.Notify(kind="announcement", notify_id=entry.notify_id, text=entry.text, household=True, expires_in_s=left,
                                                  stays_home=_mark(target, keep=entry.stays_home)))
                    break
                except (ConnectionError, OSError, RuntimeError):
                    log.warning("announcement delivery failed device=%s", device_id)
                    entry.sent = False  # it waits for the satellite to come back
                    self.unregister_connection(device_id, target)

    async def deliver_due(self, device_id: str, *, owner: str | None = None) -> None:
        """Deliver due, unfired timers belonging to ``device_id`` (optionally restricted to ``owner``)."""
        if self._closed:
            return
        await self._deliver_notices(device_id, owner=owner)
        await self._deliver_room_queue(device_id)
        if owner is not None and owner in self._smoke_owners:
            if self.mode == AnnounceMode.HA_ONLY or not self._idle_targets(device_id, owner):
                return
        if self._waits_for_device(device_id) and not self._idle_targets(device_id, owner):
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

    def _waits_for_device(self, device_id: str) -> bool:
        """Nothing but a connection can tell it: also at a place that the announcements of the house do not reach. It waits, however long."""
        return self.mode == AnnounceMode.WS_ONLY or (
            self.mode == AnnounceMode.WS_THEN_HA and self._allow_ha_for is not None and not self._allow_ha_for(device_id))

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
            if (self._waits_for_device(device_id) or smoke_owned) and not self._idle_targets(device_id, owner) and not self._account_targets(device_id, owner):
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
            targets, quiet = self._account_targets(device_id, owner), True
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
        keep = self._stays_home(tid)
        for target in targets:
            try:
                await target.send_msg(replace(msg, stays_home=_mark(target, keep=keep)))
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
        if self._allow_ha_for is not None and not self._allow_ha_for(device_id):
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
                f"SELECT device_id, label, due_epoch, quiet, wall_time, recur, tz, ring_count, room, attempts FROM {_TABLE} WHERE id = ? AND fired IN (?, ?)",
                (tid, _PEND, _RING)).fetchone()
        if row is None:
            return
        dev_id, label, due, quiet, wt, recur, tz, rings, room, attempts = str(row[0]), str(row[1]), float(row[2]), bool(row[3]), str(row[4]), str(row[5]), str(row[6]), int(row[7]), str(row[8]), int(row[9])
        late = (now - due) > self.late_after_s
        smoke = owner in self._smoke_owners
        if kind == "alarm":
            missed = (now - due) > MISSED_AFTER_S
            ha_text = _alarm_text(wt, label, quiet=True, missed=missed, late=late)
            targets = self._idle_targets(dev_id, owner) or ([] if smoke else self._account_targets(dev_id, owner) or self._room_targets(dev_id, room))
            ok = await self._send_entry(tid, kind, due, [(dev_id, t, _alarm_text(wt, label, quiet=quiet, missed=missed, late=late)) for t in targets], ha_text=None if smoke else ha_text, device_id=dev_id)
            if not ok:
                if not missed:
                    self._try_again(tid, now)
                return
            self._next_try.pop(tid, None)
            if missed or rings + 1 >= ALARM_RING_MAX_COUNT:
                self._finish_entry(tid, now=now, wall_time=wt, recur=recur, tz=tz)
            else:
                next_ring = now + ALARM_RING_INTERVAL_S
                with self._db_lock:
                    if not self._closed:
                        with self._db:
                            self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = ? WHERE id = ? AND fired IN (?, ?)", (_RING, next_ring, rings + 1, tid, _PEND, _RING))
                self._schedule_task(tid, next_ring)
                if self._on_alert is not None:
                    self._on_alert(dev_id)
            if self._on_ringing is not None:
                self._on_ringing(dev_id)
            return
        person = target_owner or owner
        text, least = _reminder_text(label, quiet=quiet or _is_nobody(person), late=late), _reminder_text("", quiet=True, late=late)
        whole: list[tuple[str, NotifyTarget, str]] = []
        if target_owner:
            whole = [(d, c, text if theirs and self._is_sure(c) and not self._others_there(d, person) else least) for d, c, theirs in self._targets_of(person, from_device=dev_id)]
        elif found := self._idle_targets(dev_id, person):
            whole = [(dev_id, c, text if self._is_sure(c) and not self._others_there(dev_id, person) else least) for c in found]
        elif not smoke:
            whole = [(dev_id, c, least) for c in (self._room_targets(dev_id, room) if _is_nobody(person) else self._account_targets(dev_id, person))]
        if await self._send_entry(tid, kind, due, whole, ha_text=None if smoke or target_owner else least, device_id=dev_id):
            self._next_try.pop(tid, None)
            if self._on_alert is not None:
                self._on_alert(dev_id)
            said = any(t == text for _, _, t in whole)
            self._finish_entry(tid, now=now, wall_time=wt, recur=recur, tz=tz, unsaid=bool(label) and not quiet and not said)
        elif target_owner:
            self._tell_unheard(tid, dev_id, owner, target_owner, due=due, wall_time=wt, now=now, told=attempts > 0)
        elif self.mode != AnnounceMode.WS_ONLY:
            self._try_again(tid, now)

    def _try_again(self, tid: int, now: float) -> None:
        self._next_try[tid] = (wake := now + self._backoff_fn(0))
        self._schedule_task(tid, wake)

    def _tell_unheard(self, tid: int, device_id: str, owner: str, target: str, *, due: float, wall_time: str, now: float, told: bool) -> None:
        """Nobody has heard it for ten minutes: the one who set it should know. It is still given when that person is there."""
        if told:
            return
        if now - due < UNHEARD_S:
            self._schedule_task(tid, due + UNHEARD_S)
            return
        with self._db_lock:
            if self._closed:
                return
            with self._db:
                self._db.execute(f"UPDATE {_TABLE} SET attempts = 1 WHERE id = ?", (tid,))
        hm = hour_minute(wall_time)
        self.tell(device_id, owner, f"{self.name_of(target)} hasn't heard the {format_clock(*hm) + ' ' if hm else ''}reminder yet. I'll say it when I can reach them.", kept_s=UNHEARD_KEPT_S,
                  stays_home=self.kept_home(tid))

    def _finish_entry(self, tid: int, *, now: float, wall_time: str, recur: str, tz: str, unsaid: bool = False) -> None:
        next_due: float | None = None
        with self._db_lock:
            if not self._closed:
                with self._db:
                    if recur and wall_time:
                        skips = str(self._db.execute(f"SELECT skips FROM {_TABLE} WHERE id = ?", (tid,)).fetchone()[0])
                        next_due, _ = next_occurrence(wall_time, recur, tz or self.tz_name, after_epoch=now, skips=skips)
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, due_epoch = ?, ring_count = 0, attempts = 0, quieted = 0, unsaid = ? WHERE id = ? AND fired IN (?, ?)", (_PEND, float(next_due), unsaid, tid, _PEND, _RING))
                    else:
                        self._db.execute(f"UPDATE {_TABLE} SET fired = ?, ring_count = 0, unsaid = ? WHERE id = ? AND fired IN (?, ?)", (_DONE, unsaid, tid, _PEND, _RING))
        if next_due is not None:
            self._schedule_task(tid, next_due)

    def _is_sure(self, conn: NotifyTarget) -> bool:
        return self._sure.get(id(conn), lambda: True)()

    def _others_there(self, device_id: str, owner: str) -> bool:
        """Somebody else the core knows by name is connected to this device, and would hear it too."""
        return any(o and not _is_nobody(o) and o != owner for c in list(self._conns.get(device_id, ())) for o in self._owners_of(c))

    async def _send_entry(self, tid: int, kind: str, due: float, to: list[tuple[str, NotifyTarget, str]], *, ha_text: str | None, device_id: str | None = None) -> bool:
        """To these connections; on the house speaker (``ha_text``) when none has it and the household allows that."""
        ok = False
        keep = self._stays_home(tid)
        for dev_id, conn, text in to if self.mode != AnnounceMode.HA_ONLY else ():
            try:
                await conn.send_msg(replace(_entry_notify(kind, tid, due, text), stays_home=_mark(conn, keep=keep)))
                ok = True
            except (ConnectionError, OSError, RuntimeError):
                log.warning("entry notify delivery failed id=%d device=%s", tid, dev_id)
                self.unregister_connection(dev_id, conn)
        allow_ha = device_id is None or self._allow_ha_for is None or self._allow_ha_for(device_id)
        if not ok and ha_text is not None and allow_ha and self.mode != AnnounceMode.WS_ONLY and self._announcer is not None:
            try:
                ok = bool(await asyncio.to_thread(self._announcer, ha_text))
            except Exception as exc:  # noqa: BLE001
                log.warning("entry ha delivery failed id=%d err=%s", tid, type(exc).__name__)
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
                        (ENTRY_GAVE_UP, new_attempts, tid, TIMER_FIRED),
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


@dataclass
class TurnKept:
    """What one turn has to do with keeping things at home: whether it leaves its things to stay there, and whether it
    heard of something that does."""

    stays_home: bool = False
    heard: bool = False
    read_private: Callable[[], bool] = lambda: False  # a private record read since: what is set after may be worded from it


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
        ids: Mapping[str, str] | None = None,
        stop_rule: Callable[[bool, bool, int], str] | None = None,
        tz_name: str | None = None,
        kept: TurnKept | None = None,
    ) -> None:
        """``room``: where this turn was said. ``ids``: spoken name -> the owner that person's connections have. ``stop_rule(own, snooze,
        how often it was only put off)``: ``end``, ``quiet`` or ``ignore`` (policy ``alarm_stop``)."""
        self._room = room or ""
        self._tz_name = tz_name
        self._ids, self._stop_rule = dict(ids or {}), stop_rule
        self._visitor = owner.startswith("~unknown") and not scheduler.is_smoke(owner)
        self._entries_owner = f"{VISITOR}{self._room}" if self._visitor else owner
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
        self._turn_kept = kept if kept is not None else TurnKept()
        # The prompt names what counts down, so such words are in front of the model without any tool having read them.
        if not quiet and scheduler.holds_kept_home(device_id, owner):
            self._turn_kept.heard = True

    def alarm_env(self) -> dict[str, object]:
        return {"now_epoch": self._scheduler._clock(), "tz_name": self.tz_name or "",
                "known_people": self._known_people, "can_remind_others": self.can_remind_others(),
                "alarm_ringing": self.has_ringing()}

    @property
    def tz_name(self) -> str | None:
        return self._tz_name or self._scheduler.tz_name

    def can_remind_others(self) -> bool:
        return bool(self._remind_others_fn()) if self._remind_others_fn is not None else False

    def _set_entry(self, *, kind: str, due_epoch: float, recur: str, **entry: Any) -> int | str | tuple[bool, str]:
        """Kept at once, unlike a countdown, but gone again with a turn that is broken off. For a voice we do not know: once, and soon;
        ``(kept or not, what to say about it)``. There is one like it: what to say, and nothing is made."""
        note = ""
        if self._visitor:
            if due_epoch > self._scheduler._clock() + VISITOR_S:
                return False, f"I don't know your voice, so I can only keep {'an alarm' if kind == 'alarm' else 'a reminder'} for the next 24 hours"
            note, recur = ("I don't know your voice, so it comes only this once." if recur else ""), ""
        with self._lock:
            if self._cancel is not None and self._cancel.is_set():
                from household.llm import TurnCancelled
                raise TurnCancelled("turn cancelled")
            label = "" if entry.get("quiet") else str(entry.get("label") or "").strip()
            if (same := self._scheduler.same_entry(self._device_id, kind=kind, due_epoch=due_epoch, label=label, owner=self._entries_owner, wall_time=str(entry.get("wall_time") or ""), recur=recur,
                                                   target_owner=str(entry.get("target_owner") or ""), room=self._room)) is not None:
                return "You already have that one, and now it leaves out no day." if self._scheduler.bring_back(same) else "You already have that one."
            made = self._scheduler.set_entry(self._device_id, kind=kind, due_epoch=due_epoch, owner=self._entries_owner, recur=recur, room=self._room, tz=self.tz_name or "",
                                             stays_home=self.stays_home, **entry)
            self._made.append(made)
        if kind == "reminder" and entry.get("quiet") and entry.get("label"):
            note = f"{note} Then I'll only say that you have a reminder.".strip()
        return (True, note) if note else made

    def unsure(self) -> bool:
        """This turn has a child's, a guest's or a lowered view of what may be somebody's own."""
        return self._quiet

    def now(self) -> float:
        return self._scheduler._clock()

    def set_alarm(self, due_epoch: float, *, wall_time: str = "", recur: str = "", label: str = "") -> int | str | tuple[bool, str]:
        return self._set_entry(kind="alarm", due_epoch=due_epoch, label=label, quiet=self._quiet, wall_time=wall_time, recur=recur)

    def set_reminder(self, due_epoch: float, *, label: str, wall_time: str = "", recur: str = "", target_owner: str = "") -> int | str | tuple[bool, str]:
        return self._set_entry(kind="reminder", due_epoch=due_epoch, label=label, quiet=self._quiet if not target_owner else False, wall_time=wall_time, recur=recur,
                               target_owner=self._ids.get(target_owner, target_owner))

    @property
    def stays_home(self) -> bool:
        return bool(self._turn_kept.stays_home or self._turn_kept.heard or self._turn_kept.read_private())

    @stays_home.setter
    def stays_home(self, value: bool) -> None:
        self._turn_kept.stays_home = value

    @property
    def read_kept(self) -> bool:
        return self._turn_kept.heard

    def _heard(self, stays_home: object) -> None:
        self._turn_kept.heard = self._turn_kept.heard or bool(stays_home)

    def entries(self, kind: str, *, to_change: bool = False) -> list[dict[str, object]]:
        """What this turn may hear of, or (``to_change``) cancel and move. A quiet view (a child, a guest, a voice that is not sure) hears no
        words of a fuller one and changes nothing of it, as with countdowns."""
        rows = self._scheduler.list_entries(self._device_id, kind=kind, owner=self._entries_owner, room=self._room)
        out = []
        for r in rows:
            self._heard(r["stays_home"])
            if self._quiet and not r["quiet"]:
                if to_change:
                    continue
                r["label"] = ""
            if r["target_owner"] and r["target_owner"] != self._entries_owner:
                r["target_name"] = self._scheduler.name_of(str(r["target_owner"]))
            out.append(r)
        return out

    def list_alarms(self) -> list[dict[str, object]]:
        return self.entries("alarm")

    def list_reminders(self) -> list[dict[str, object]]:
        return self.entries("reminder")

    def _mine(self, entry_id: int) -> bool:
        return any(r["id"] == entry_id for kind in ("alarm", "reminder") for r in self.entries(kind, to_change=True))

    def remove(self, ids: list[int]) -> None:
        self._scheduler.cancel_ids([i for i in ids if self._mine(i)])

    def skip(self, entry_id: int, day: dt.date) -> float:
        if not self._mine(entry_id):
            raise PermissionError("not theirs to change")
        return self._scheduler.skip_day(entry_id, day)

    def unskip(self, entry_id: int, day: dt.date) -> bool:
        return self._mine(entry_id) and self._scheduler.bring_back(entry_id, day)

    def move(self, entry_id: int, due_epoch: float, *, wall_time: str, recur: str) -> str:
        """``moved``, ``merged`` with an equal one, or "" when nothing moved."""
        row = next((r for kind in ("alarm", "reminder") for r in self.entries(kind, to_change=True) if r["id"] == entry_id), None)
        if row is None:
            return ""
        same = self._scheduler.same_entry(str(row["device_id"]), kind=str(row["kind"]), due_epoch=due_epoch, label=str(row["label"]), owner=str(row["owner"]), wall_time=wall_time, recur=recur,
                                          target_owner=str(row["target_owner"]), room=str(row["room"]), but=entry_id)
        if same is not None:
            self._scheduler.cancel_ids([entry_id])
            return "merged"
        return "moved" if self._scheduler.update_entry_time(entry_id, due_epoch=due_epoch, wall_time=wall_time, recur=recur) else ""

    def copy_once(self, row: Mapping[str, object], due_epoch: float, *, wall_time: str) -> int:
        """The one day of a repeating entry that was moved."""
        tz = str(row.get("tz") or "") or self.tz_name or ""
        return self._scheduler.set_entry(self._device_id, kind=str(row["kind"]), due_epoch=due_epoch, label=str(row["label"]), owner=str(row["owner"]), quiet=bool(row["quiet"]),
                                         wall_time=wall_time, target_owner=str(row["target_owner"]), room=str(row["room"]), tz=tz,
                                         stays_home=bool(row["stays_home"]) or self.stays_home)

    def has_ringing(self) -> bool:
        return self._scheduler.is_ringing(self._device_id, owner=self._entries_owner, room=self._room)

    def end_ringing(self, snooze_s: int = 0) -> str | None:
        """Everything that rings here: ``ended``, ``snoozed`` or only put off (``quiet``); None: nothing rings, or it is not theirs to end."""
        did: str | None = None
        for r in self._scheduler.ringing(self._device_id, owner=self._entries_owner, room=self._room):
            rule = self._stop_rule(r["owner"] == self._entries_owner, snooze_s > 0, int(str(r["quieted"]))) if self._stop_rule is not None else "end"
            if rule == "ignore":
                continue
            quiet = rule == "quiet"
            self._scheduler.end_ringing([int(str(r["id"]))], self._device_id, again_in_s=QUIET_S if quiet else snooze_s, quieted=quiet)
            did = "quiet" if quiet else ("snoozed" if snooze_s > 0 else "ended")
        return did

    def tell_unsaid(self) -> str:
        """ "It was: check the oven, at 5:00 PM.": only to the person themselves, when their voice is known."""
        if self._quiet or self._visitor:
            return ""
        rows = self._scheduler.tell_unsaid(self._entries_owner)
        self._heard(any(keep for *_, keep in rows))
        told = [f"{label}, at {format_clock(*hm)}" if (hm := hour_minute(wt)) else label for label, wt, _due, _tz, _keep in rows]
        return f"Your last reminder{'s were' if len(told) > 1 else ' was'}: {'; '.join(told)}." if told else ""

    def set(self, seconds: int, label: str = "") -> int:
        with self._lock:
            if self._cancel is not None and self._cancel.is_set():
                from household.llm import TurnCancelled
                raise TurnCancelled("turn cancelled")
            if self._cancel is not None:
                self._pending.append((seconds, label))
                return -len(self._pending)
            tid = self._scheduler.set_timer(self._device_id, seconds, label, owner=self._owner, quiet=self._quiet, stays_home=self.stays_home)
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
                self._scheduler.set_timer(self._device_id, seconds, label, owner=self._owner, quiet=self._quiet, stays_home=self.stays_home)
            self._pending.clear()
            self._cancelled.clear()
            self._made.clear()

    def remaining(self) -> list[tuple[str, int]]:
        self._heard(self._scheduler.holds_kept_home(self._device_id, self._owner))
        staged = [(describe_duration(s) if self._quiet or not lab else lab, s) for s, lab in self._pending]
        if not self._cancelled and not self._quiet:
            return sorted(self._scheduler.remaining(self._device_id, owner=self._owner) + staged, key=lambda x: x[1])
        now = self._scheduler._clock()
        return sorted([(describe_duration(dur) if self._quiet or quiet or not label else label,
                        max(0, round((due - now) / self._scheduler.time_scale)))
                       for tid, label, dur, due, quiet in self._scheduler._countdowns(self._device_id, self._owner) if tid not in self._cancelled] + staged, key=lambda x: x[1])
