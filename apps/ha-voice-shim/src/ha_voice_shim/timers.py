"""Persistent timers for the HA voice path, and how a finished one is announced.

The HA conversation API is request/response, so nothing can push into the chat: when a timer is due the shim calls
Home Assistant services itself, on the targets the site configures (nothing is hardcoded here):

* ``SHIM_ANNOUNCE_NOTIFY``: a ``notify.<service>`` (a phone push), with or without the ``notify.`` prefix;
* ``SHIM_ANNOUNCE_TTS_ENGINE`` + ``SHIM_ANNOUNCE_MEDIA_PLAYER``: ``tts.speak`` with that ``tts.<engine>`` entity on that
  ``media_player.<name>`` entity. Both are needed together.

Either, both or neither may be set. With neither, the timers still work and the reply says honestly that nothing will
announce them.

Timers live in a stdlib sqlite3 file (``SHIM_TIMER_DB``) so they survive a restart. A timer is claimed with one
``UPDATE ... WHERE state = 'pending'`` before it is announced, so it can never fire twice, even with two schedulers or
a tick racing a cancel; the price is at-most-once (an announcement HA refuses is logged, not retried forever). Timers
that came due while the service was down fire once at startup and say "(late)". An off-the-record turn stores no label.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onmysayso_tools.ha import AllowlistError, HaClient, HaError
from onmysayso_tools.logic import describe_duration, describe_timers

log = logging.getLogger("ha_voice_shim")

NOTHING_SET_UP = "I'll note it, but nothing is set up to announce it."
NOT_CONNECTED = "I'll note it, but Home Assistant is in dry-run or has no token, so nothing will be sent."
MAX_WAIT_S = 30.0  # the loop wakes at least this often, so a clock jump cannot strand a timer for long
ANNOUNCE_TRIES = 2
DEFAULT_DB = "~/ha-voice/timers.sqlite"


@dataclass(frozen=True)
class AnnounceConfig:
    notify: str | None = None        # "notify.<service>"
    tts_engine: str | None = None    # "tts.<engine>"
    media_player: str | None = None  # "media_player.<name>"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AnnounceConfig:
        """Read and validate the config. Raises ValueError for a malformed entity or half a tts pair."""
        e = os.environ if env is None else env
        notify = (e.get("SHIM_ANNOUNCE_NOTIFY") or "").strip().lower() or None
        if notify and "." not in notify:
            notify = f"notify.{notify}"
        engine = (e.get("SHIM_ANNOUNCE_TTS_ENGINE") or "").strip().lower() or None
        player = (e.get("SHIM_ANNOUNCE_MEDIA_PLAYER") or "").strip().lower() or None
        for value, domain, name in ((notify, "notify", "SHIM_ANNOUNCE_NOTIFY"), (engine, "tts", "SHIM_ANNOUNCE_TTS_ENGINE"),
                                    (player, "media_player", "SHIM_ANNOUNCE_MEDIA_PLAYER")):
            if value and not re.fullmatch(rf"{domain}\.[a-z0-9_]{{1,80}}", value):
                raise ValueError(f"{name} must look like {domain}.<name>")
        if bool(engine) != bool(player):
            raise ValueError("SHIM_ANNOUNCE_TTS_ENGINE and SHIM_ANNOUNCE_MEDIA_PLAYER must be set together")
        return cls(notify, engine, player)

    @property
    def configured(self) -> bool:
        return bool(self.notify or self.tts_engine)

    def describe(self) -> str:
        """How a finished timer will be announced, in a spoken-style phrase (empty when nothing is set up)."""
        parts = []
        if self.notify:
            parts.append("send it to your phone")
        if self.tts_engine:
            parts.append("say it on the speaker")
        return "I'll " + " and ".join(parts) + " when it's done." if parts else ""

    def channels(self) -> str:
        """The same fact for the system prompt (third person, empty when nothing is set up)."""
        return " and ".join(c for c, on in (("a phone notification", self.notify), ("speech on a speaker", self.tts_engine)) if on)


class Announcer:
    """Say one short sentence on every configured target. A failing target never stops the others."""

    def __init__(self, ha: HaClient, config: AnnounceConfig) -> None:
        self.ha, self.config = ha, config

    def __call__(self, text: str) -> bool:
        ok = False
        c = self.config
        if c.notify:
            ok |= self._try("notify", lambda: self.ha.notify(c.notify or "", text))
        if c.tts_engine and c.media_player:
            ok |= self._try("tts.speak", lambda: self.ha.tts_speak(c.tts_engine or "", c.media_player or "", text))
        return ok

    @staticmethod
    def _try(what: str, send: Callable[[], Any]) -> bool:
        for attempt in range(ANNOUNCE_TRIES):
            try:
                send()
                return True
            except (HaError, AllowlistError) as e:
                log.warning("timer announcement via %s failed (try %d): %s", what, attempt + 1, str(e)[:120])
        return False


def announcement(label: str, *, late: bool = False) -> str:
    """The short sentence. An empty label (an off-the-record timer) gives a plain 'Your timer is done.'"""
    name = f"{label} " if label else ""
    return f"Your {name}timer is done{' (late)' if late else ''}."


_SCHEMA = """
CREATE TABLE IF NOT EXISTS timers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    duration_s INTEGER NOT NULL,
    due REAL NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'fired', 'cancelled'))
)"""


class TimerScheduler:
    """Drop-in for ``onmysayso_tools.logic.TimerManager`` (set, cancel_all, cancel_label, remaining) that persists.

    ``clock`` is wall-clock seconds (injectable); ``announce(text)`` is called once per due timer. Tests call
    ``tick`` directly; production calls ``start`` for the background loop and the startup catch-up.
    """

    def __init__(self, db_path: Path | str, announce: Callable[[str], Any] | None = None,
                 config: AnnounceConfig | None = None, clock: Callable[[], float] = time.time,
                 *, can_deliver: bool = True) -> None:
        self.config = config or AnnounceConfig()
        self.can_deliver = can_deliver  # False: HA is in dry-run or has no token, so nothing would really be sent
        self._announce, self._clock = announce, clock
        path = Path(db_path).expanduser()
        if str(db_path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path) if str(db_path) == ":memory:" else str(path), check_same_thread=False,
                                   isolation_level=None)  # autocommit: each statement is durable on its own
        self._db.execute(_SCHEMA)
        # Timers from a private or off-the-record turn live here only: nothing about them reaches the file.
        self._mem = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._mem.execute(_SCHEMA)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fired: list[str] = []
        self._started: float | None = None  # set by start(): the line between 'came due while down' and 'came due since'

    # ------------------------------------------------------------------ the TimerManager surface
    @property
    def _stores(self) -> tuple[sqlite3.Connection, sqlite3.Connection]:
        return self._db, self._mem

    def set(self, seconds: int, label: str = "", *, no_store: bool = False, ephemeral: bool = False) -> int:
        """Start a timer. ``no_store`` (off the record): no label is kept, only the duration and the due time.
        ``ephemeral`` (a private or off-the-record turn): the timer lives in memory only, never in the file, and is
        lost on a restart."""
        name = "" if no_store else (label or describe_duration(seconds))
        with self._lock:
            cur = (self._mem if ephemeral else self._db).execute(
                "INSERT INTO timers (label, duration_s, due) VALUES (?, ?, ?)", (name, int(seconds), self._clock() + seconds))
        self._wake.set()
        return int(cur.lastrowid or 0)

    def cancel_all(self) -> int:
        with self._lock:
            return sum(db.execute("UPDATE timers SET state = 'cancelled' WHERE state = 'pending' AND due > ?",
                                  (self._floor(),)).rowcount for db in self._stores)

    def cancel_label(self, label: str) -> int:
        """Cancel the timers whose label matches (case-insensitive; "10 minutes" also matches "ten minutes")."""
        from onmysayso_tools.logic import _norm_label
        want = _norm_label(label)
        n = 0
        with self._lock:
            for db in self._stores:
                rows = db.execute("SELECT id, label, duration_s FROM timers WHERE state = 'pending' AND due > ?",
                                  (self._floor(),)).fetchall()
                for i, lab, d in rows:
                    if _norm_label(lab or describe_duration(d)) == want:
                        n += db.execute("UPDATE timers SET state = 'cancelled' WHERE id = ? AND state = 'pending'",
                                        (i,)).rowcount
        return n

    def remaining(self) -> list[tuple[str, int]]:
        """(label, whole seconds left), soonest first. A timer without a label shows its length."""
        now = self._clock()
        with self._lock:
            rows = [r for db in self._stores for r in db.execute(
                "SELECT label, duration_s, due FROM timers WHERE state = 'pending' AND due > ?", (self._floor(),)).fetchall()]
        return sorted(((lab or describe_duration(d), max(0, round(due - now))) for lab, d, due in rows),
                      key=lambda x: x[1])

    @property
    def pending(self) -> int:
        with self._lock:
            return sum(int(db.execute("SELECT COUNT(*) FROM timers WHERE state = 'pending'").fetchone()[0])
                       for db in self._stores)

    # ------------------------------------------------------------------ firing
    @property
    def can_announce(self) -> bool:
        """An announcer exists and HA can really send: only then may a timer be claimed (marked fired)."""
        return self._announce is not None and self.deliverable

    def _floor(self) -> float:
        """With nothing able to announce, a timer that came due before this process started is left pending (not marked
        fired, not shown, never announced) so it can still fire late once a target is configured and the shim restarts."""
        return self._started if self._started is not None and not self.can_announce else float("-inf")

    def _due(self, db: sqlite3.Connection) -> list[tuple[int, str]]:
        with self._lock:
            return db.execute("SELECT id, label FROM timers WHERE state = 'pending' AND due > ? AND due <= ? ORDER BY due",
                              (self._floor(), self._clock())).fetchall()

    def tick(self, *, late: bool = False) -> int:
        """Fire every timer that is due. Returns how many this call fired. ``late`` marks the startup catch-up."""
        n = 0
        if late and not self.can_announce:
            return 0  # startup catch-up with nothing to announce on: leave them, see _floor
        for db in self._stores:
            for tid, label in self._due(db):
                with self._lock:  # the claim: only the call that flips pending -> fired may announce
                    claimed = db.execute("UPDATE timers SET state = 'fired' WHERE id = ? AND state = 'pending'",
                                         (tid,)).rowcount == 1
                if not claimed:
                    continue
                n += 1
                text = announcement(label, late=late)
                self.fired.append(text)
                self._send(text)
        return n

    def _send(self, text: str) -> None:
        if self._announce is None:
            log.warning("a timer is done and nothing is set up to announce it")
            return
        try:
            if self._announce(text) is False:
                log.error("timer announcement was not delivered by any target")
        except Exception as e:  # noqa: BLE001 - the loop must survive any announcer failure; error logged
            log.error("timer announcement failed: %s: %s", type(e).__name__, str(e)[:120])

    def _next_wait(self) -> float:
        with self._lock:
            nxt = [r[0] for r in (db.execute("SELECT MIN(due) FROM timers WHERE state = 'pending' AND due > ?",
                                             (self._floor(),)).fetchone() for db in self._stores) if r[0] is not None]
        if not nxt:
            return MAX_WAIT_S
        return min(MAX_WAIT_S, max(0.05, min(nxt) - self._clock()))

    def start(self) -> None:
        """Fire what came due while the service was down (marked late), then run the loop on a daemon thread."""
        if self._thread is not None:
            return
        self._started = self._clock()
        caught_up = self.tick(late=True)
        if caught_up:
            log.warning("%d timer(s) came due while the shim was down; announced as late", caught_up)

        def loop() -> None:
            while not self._stop.is_set():
                wait = MAX_WAIT_S
                try:
                    self.tick()
                    wait = self._next_wait()
                except Exception as e:  # noqa: BLE001 - keep the loop alive (a locked file may clear); error logged
                    log.error("timer loop error: %s: %s", type(e).__name__, str(e)[:120])
                self._wake.wait(wait)
                self._wake.clear()
        self._thread = threading.Thread(target=loop, daemon=True, name="timer-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(2)

    # ------------------------------------------------------------------ what the replies say
    @property
    def deliverable(self) -> bool:
        """A finished timer would really be sent: a target is configured and HA is neither in dry-run nor token-less."""
        return self.config.configured and self.can_deliver

    def announce_note(self) -> str:
        """The honest tail of a 'timer set' reply."""
        if not self.config.configured:
            return NOTHING_SET_UP
        return self.config.describe() if self.can_deliver else NOT_CONNECTED

    def describe(self) -> str:
        return describe_timers(self.remaining())
