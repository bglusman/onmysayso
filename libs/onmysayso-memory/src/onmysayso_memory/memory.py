"""Conversation memory for the PTT agent: a pluggable ``MemoryStore`` behind one ``MemoryPolicy``.

Interface and defaults:

* Backends (``[memory] backend`` in the app config, e.g. the demo's config.toml, or ``--memory``):
  ``log`` (default) an append-only SQLite + FTS5 event log under ~/onmysayso-data/memory/ (outside the repo, FTS over
  ``text`` and ``raw_transcript``); ``none``; or ``"package.module:factory"``, a callable taking the ``[memory]``
  table and returning any object that implements ``MemoryStore``. (A hosted
  backend once stubbed here was dropped.)
* ``MemoryPolicy`` wraps every backend: it filters reads by the viewer BEFORE ranking, keeps off-the-record and
  guest events in the in-process session window only, and writes through a background thread (off the voice
  hot path).

Privacy modes, least to most restrictive:

* ``normal``: stored, household-visible.
* ``private`` ("keep this private" by default): ``visibility="person"``. Stored, readable only by the same user
  and only by a LOCAL consumer (``Viewer.local``): local model, no web.
* ``off_the_record`` ("off the record" by default): ``no_store``. Kept in the session window for the local model,
  never persisted.

The mode on a turn is the most restrictive of the device default, the user default and any phrase in the
utterance (``Privacy.resolve``). Phrase lists are configurable per household (``[privacy]``), per user
(``[users.<name>]``) and per device (``[devices.<name>]``); user and device phrases add to the household list.

Guests (no known user) keep only this session's window in memory: nothing is persisted, and they get no hot
profile and no search over the stored log.
"""

from __future__ import annotations

import json
import queue
import re
import sqlite3
import threading
import time
import tomllib
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_PATH = Path.home() / "onmysayso-data" / "memory" / "events.sqlite"
BACKENDS = ("log", "none")
KINDS = ("utterance", "assistant", "tool_call", "tool_result", "correction", "remember", "forget")
MODES = ("normal", "private", "off_the_record")  # least to most restrictive
DEFAULT_PHRASES: dict[str, tuple[str, ...]] = {
    # "Just for me": who in the household may hear it. "Keep this at home" is at least that, for every reader of these phrases.
    "private": ("just for me", "keep this private", "keep that private", "keep it private", "private", "privately",
                "keep this at home", "keep that at home",
                "keep it at home"),
    "off_the_record": ("off the record",),
}
GUEST = "guest"
# "Keep this at home": no hosted model may see the words. Not a mode: it says nothing about saving or about who may hear.
KEEP_HOME_PHRASES = ("keep this at home", "keep that at home", "keep it at home")


@dataclass
class Event:
    session_id: str
    said_by: str  # profile (the --user, default "household")
    kind: str  # one of KINDS
    text: str  # corrected / final text
    raw_transcript: str = ""
    turn_id: str = ""
    visibility: str = "household"  # "household" | "person"
    no_store: bool = False
    guest: bool = False  # said in guest mode: session window only, never persisted
    refs: list[int] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)
    id: int | None = None

    @property
    def private(self) -> bool:
        return self.visibility == "person" or self.no_store


@dataclass
class Viewer:
    """Who reads, and whether the reader is local. Person-private events need the same profile AND local.
    Guest and household events never cross in either direction: a guest reader sees only guest events, and a
    household reader never sees a guest's."""
    profile: str
    local: bool = False
    guest: bool = False

    def can_see(self, e: Event) -> bool:
        if self.guest != e.guest:
            return False
        if e.visibility == "person" or e.no_store:
            return self.local and e.said_by == self.profile
        return True


# ------------------------------------------------------------------------------------------- privacy modes

def _check_mode(m: str) -> str:
    if m not in MODES:
        raise ValueError(f"unknown privacy mode {m!r}; choose from {MODES}")
    return m


def most_restrictive(*modes: str) -> str:
    return max((_check_mode(m) for m in modes), key=MODES.index, default="normal")


def mode_flags(mode: str) -> tuple[str, bool]:
    """(visibility, no_store) for a privacy mode."""
    _check_mode(mode)
    return ("household", False) if mode == "normal" else ("person", mode == "off_the_record")


def _phrase_re(phrases: tuple[str, ...], between: str = r"[\s-]+") -> re.Pattern[str] | None:
    alts = [between.join(map(re.escape, p.split())) for p in phrases if p.strip()]  # "off-the-record", as a speech model may write it
    return re.compile(r"\b(" + "|".join(alts) + r")\b", re.IGNORECASE) if alts else None


@dataclass(frozen=True)
class Privacy:
    """Resolved privacy settings for one user on one device."""
    phrases: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_PHRASES))
    device_mode: str = "normal"
    user_mode: str = "normal"
    device: str = ""

    def phrase_mode(self, text: str) -> str:
        for mode in ("off_the_record", "private"):
            rx = _phrase_re(tuple(self.phrases.get(mode, ())))
            if rx is not None and rx.search(text or ""):
                return mode
        return "normal"

    def resolve(self, text: str) -> str:
        """The mode for a turn: the most restrictive of device default, user default and utterance phrase."""
        return most_restrictive(self.device_mode, self.user_mode, self.phrase_mode(text))


def keeps_at_home(text: str) -> bool:
    rx = _phrase_re(KEEP_HOME_PHRASES, r"[\s,-]+")  # also "keep this, at home"
    return rx is not None and rx.search(text or "") is not None


def _section_phrases(sec: dict[str, Any], mode: str) -> tuple[str, ...]:
    v = sec.get(f"{mode}_phrases", [])
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"{mode}_phrases must be a list of strings, got {v!r}")
    return tuple(v)


def known_users(cfg: dict[str, Any]) -> set[str]:
    return {k.lower() for k in cfg.get("users", {})}


def privacy_from_config(cfg: dict[str, Any], user: str | None, device: str | None) -> Privacy:
    """Household ``[privacy]`` defaults, then ``[devices.<device>]`` (``device`` None: ``[devices] default``),
    then ``[users.<user>]``. A level's phrases add to the household list; its ``default_mode`` combines by most
    restrictive. Household phrase lists replace the built-in defaults when set."""
    house = cfg.get("privacy", {})
    devices = cfg.get("devices", {})
    name = device or devices.get("default") or ""
    dev = {}
    if name:
        dev = devices.get(name)
        if not isinstance(dev, dict):
            names = sorted(k for k, v in devices.items() if isinstance(v, dict))
            raise ValueError(f"unknown device {name!r}; configured devices: {names}")
    usr = cfg.get("users", {}).get((user or "").lower(), {}) if user else {}
    phrases = {}
    for mode in ("private", "off_the_record"):
        base = _section_phrases(house, mode) if f"{mode}_phrases" in house else DEFAULT_PHRASES[mode]
        phrases[mode] = base + _section_phrases(dev, mode) + _section_phrases(usr, mode)
    return Privacy(phrases=phrases,
                   device_mode=most_restrictive(_check_mode(house.get("default_mode", "normal")),
                                                _check_mode(dev.get("default_mode", "normal"))),
                   user_mode=_check_mode(usr.get("default_mode", "normal")), device=name)


class MemoryStore(Protocol):
    """Backend protocol. Backends may push the viewer filter down; MemoryPolicy re-checks anyway."""
    name: str

    def append(self, event: Event) -> int: ...

    def recent(self, session_id: str, n: int, viewer: Viewer) -> list[Event]: ...

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5,
               session_id: str | None = None) -> list[Event]: ...

    def profile(self, viewer: Viewer, max_chars: int = 1500) -> str: ...

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int: ...

    def health(self) -> str: ...

    def capabilities(self) -> dict[str, bool]: ...


class NoMemory:
    name = "none"

    def can_store(self, event: Event) -> bool:
        return False

    def append(self, event: Event) -> int:
        return 0

    def recent(self, session_id, n, viewer):
        return []

    def search(self, query, viewer, scope="person", limit=5, session_id=None):
        return []

    def profile(self, viewer, max_chars=1500):
        return ""

    def forget(self, selector, viewer):
        return 0

    def health(self) -> str:
        return "ok"

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": False}


_STOP = frozenset(["the", "a", "an", "is", "was", "what", "when", "where", "who", "how", "do", "does", "did", "my", "me", "i", "you", "it", "of", "to", "for", "and", "or", "in", "on", "at", "that", "this", "be", "are", "about", "can", "tell", "please"])


def words(text: str) -> set[str]:
    """Tokens as FTS5 unicode61 sees them: letters and digits, split on anything else (apostrophes too)."""
    return set(re.findall(r"[^\W_]+", (text or "").lower()))


def fts_query(q: str) -> str:
    """User words -> a safe FTS5 OR query (quoted terms, no operators)."""
    ws = [w for w in re.findall(r"[^\W_]+", (q or "").lower()) if len(w) > 1 and w not in _STOP]
    return " OR ".join('"' + w + '"' for w in dict.fromkeys(ws))


class LogMemory:
    """Append-only SQLite + FTS5 event log. ``forget`` sets ``forgotten_at`` (hidden from reads), never deletes."""

    name = "log"
    _COLS = "id, ts, session_id, turn_id, said_by, kind, text, raw_transcript, visibility, refs, meta"

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path).expanduser() if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, ts REAL, session_id TEXT, turn_id TEXT, said_by TEXT, kind TEXT,
                text TEXT, raw_transcript TEXT, visibility TEXT, refs TEXT, meta TEXT, forgotten_at REAL);
            CREATE INDEX IF NOT EXISTS events_session ON events(session_id, id);
            CREATE INDEX IF NOT EXISTS events_user ON events(said_by, kind, id);
            CREATE VIRTUAL TABLE IF NOT EXISTS events_fts
                USING fts5(text, raw_transcript, content='events', content_rowid='id');
            CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
                INSERT INTO events_fts(rowid, text, raw_transcript) VALUES (new.id, new.text, new.raw_transcript);
            END;
        """)

    def _rows(self, sql: str, args: tuple) -> list[Event]:
        with self._lock:
            rows = self.db.execute(sql, args).fetchall()
        return [Event(id=r[0], ts=r[1], session_id=r[2], turn_id=r[3], said_by=r[4], kind=r[5], text=r[6],
                      raw_transcript=r[7] or "", visibility=r[8], refs=json.loads(r[9] or "[]"),
                      meta=json.loads(r[10] or "{}")) for r in rows]

    def append(self, event: Event) -> int:
        if event.no_store or event.guest:
            raise ValueError("no_store and guest events must not reach a backend")
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO events(ts, session_id, turn_id, said_by, kind, text, raw_transcript, visibility, refs,"
                " meta) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (event.ts, event.session_id, event.turn_id, event.said_by, event.kind, event.text,
                 event.raw_transcript, event.visibility, json.dumps(event.refs), json.dumps(event.meta, default=str)))
            self.db.commit()
            event.id = cur.lastrowid
        return event.id or 0

    @staticmethod
    def _vis(viewer: Viewer, alias: str = "") -> tuple[str, tuple]:
        """Push-down of Viewer.can_see."""
        if viewer.local:
            return f" AND ({alias}visibility != 'person' OR {alias}said_by = ?)", (viewer.profile,)
        return f" AND {alias}visibility != 'person'", ()

    def recent(self, session_id: str, n: int, viewer: Viewer) -> list[Event]:
        vis, va = self._vis(viewer)
        rows = self._rows(f"SELECT {self._COLS} FROM events WHERE session_id = ? AND forgotten_at IS NULL "
                          f"AND kind IN ('utterance','assistant','tool_result','correction'){vis} "
                          "ORDER BY id DESC LIMIT ?", (session_id, *va, n))
        return rows[::-1]

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5,
               session_id: str | None = None) -> list[Event]:
        """scope: "session" (needs session_id), "person" (said by the viewer), "household" (anyone, shareable)."""
        q = fts_query(query)
        if not q:
            return []
        vis, va = self._vis(viewer, "e.")
        where, args = "", []
        if scope == "session":
            where, args = " AND e.session_id = ?", [session_id]
        elif scope == "person":
            where, args = " AND e.said_by = ?", [viewer.profile]
        cols = ", ".join(f"e.{c.strip()}" for c in self._COLS.split(","))
        return self._rows(f"SELECT {cols} FROM events_fts f JOIN events e ON e.id = f.rowid WHERE events_fts MATCH ?"
                          f" AND e.forgotten_at IS NULL AND e.kind != 'forget'{where}{vis} "
                          "ORDER BY bm25(events_fts) LIMIT ?", (q, *args, *va, limit))

    def profile(self, viewer: Viewer, max_chars: int = 1500) -> str:
        """Hot profile: the viewer's explicit remember() facts, newest first, cut to ``max_chars``."""
        vis, va = self._vis(viewer)
        rows = self._rows(f"SELECT {self._COLS} FROM events WHERE said_by = ? AND kind = 'remember' "
                          f"AND forgotten_at IS NULL{vis} ORDER BY id DESC LIMIT 50", (viewer.profile, *va))
        out, n = [], 0
        for r in rows:
            if n + len(r.text) > max_chars:
                break
            out.append(r.text)
            n += len(r.text) + 2
        return "; ".join(out[::-1])

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        """Mark the viewer's matching events forgotten. selector: {"ids": [...]} | {"query": "..."} |
        {"session_id": "..."} | {"texts": [...]}, exactly these. Never touches another profile's events, nor (for a non-local viewer) person-visibility
        ones: a non-local viewer can neither delete nor learn of private memories."""
        vis, va = self._vis(viewer)
        where, args = ["said_by = ?", "forgotten_at IS NULL" + vis], [viewer.profile, *va]
        if selector.get("ids"):
            ids = [int(i) for i in selector["ids"]]
            where.append(f"id IN ({','.join('?' * len(ids))})")
            args.extend(ids)
        elif selector.get("query"):
            q = fts_query(selector["query"])
            if not q:
                return 0
            where.append("id IN (SELECT rowid FROM events_fts WHERE events_fts MATCH ?)")
            args.append(q)
        elif selector.get("session_id"):
            where.append("session_id = ?")
            args.append(selector["session_id"])
        elif selector.get("texts"):
            where.append(f"text IN ({','.join('?' * len(selector['texts']))})")
            args.extend(selector["texts"])
        else:
            raise ValueError("forget needs ids, query, session_id or texts")
        with self._lock:
            n = self.db.execute(f"UPDATE events SET forgotten_at = ? WHERE {' AND '.join(where)}",
                                (time.time(), *args)).rowcount
            self.db.commit()
        return n

    def clear_person(self, profile: str) -> int:
        """Mark every non-forgotten event recorded for ``profile`` as forgotten (used when removing a voice-introduced account)."""
        with self._lock:
            n = self.db.execute(
                "UPDATE events SET forgotten_at = ? WHERE said_by = ? AND forgotten_at IS NULL",
                (time.time(), profile),
            ).rowcount
            self.db.commit()
        return n

    def health(self) -> str:
        try:
            with self._lock:
                self.db.execute("SELECT 1").fetchone()
            return "ok"
        except sqlite3.Error:
            return "down"

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": False}


class MemoryPolicy:
    """The single front door. Use this, never a backend directly.

    * session window: one session per space; a new session id after ``idle_minutes`` without a turn
    * ``append``: no-store and guest events go to the in-process window only; other writes are queued to a
      background thread (``flush()`` waits for them)
    * reads: filtered by ``Viewer.can_see`` (pushed down, then re-checked) before anything is returned; a guest
      viewer reads only its own session window (no profile, no log search)
    """

    def __init__(self, backend: MemoryStore, *, idle_minutes: float = 30.0, recent_n: int = 12,
                 profile_max_chars: int = 1500, open_items: Callable[[], list[str]] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.backend, self.idle_s, self.recent_n = backend, idle_minutes * 60, recent_n
        self.profile_max_chars = profile_max_chars
        self.open_items_fn, self.clock = open_items, clock
        self._session: str | None = None
        self._last = 0.0
        self._window: list[Event] = []  # this session, including no-store events (in memory only)
        self._q: queue.Queue[Event | None] = queue.Queue()
        self.errors: list[str] = []
        self._worker = threading.Thread(target=self._drain, daemon=True, name="memory-writer")
        self._worker.start()

    @property
    def name(self) -> str:
        return self.backend.name

    # ------------------------------------------------------------------ session window
    def session_id(self) -> str:
        now = self.clock()
        if self._session is None or now - self._last > self.idle_s:
            self._session = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + uuid.uuid4().hex[:6]
            self._window = []
        self._last = now
        return self._session

    # ------------------------------------------------------------------ writes
    def can_store(self, event: Event) -> bool:
        check = getattr(self.backend, "can_store", None)
        return check is None or check(event)

    def place_keeps(self, event: Event) -> bool:
        """Whether where this was said keeps such a turn at all, whoever said it. Only a memory zone has places."""
        check = getattr(self.backend, "place_keeps", None)
        return check is None or check(event)

    def append(self, event: Event) -> None:
        self._window.append(event)
        if not (event.no_store or event.guest):
            self._q.put(event)

    def _drain(self) -> None:
        while (e := self._q.get()) is not None:
            try:
                self.backend.append(e)
            except Exception as ex:  # noqa: BLE001 - memory degrades, the turn goes on; error recorded
                self.errors.append(f"{type(ex).__name__}: {ex}")
            finally:
                self._q.task_done()

    def flush(self) -> None:
        self._q.join()

    # ------------------------------------------------------------------ reads
    def recent(self, viewer: Viewer, n: int | None = None) -> list[Event]:
        """The session window: in-process events (includes no-store) for this session, viewer-filtered."""
        n = n or self.recent_n
        sid = self._session
        win = [e for e in self._window if e.session_id == sid and e.kind != "remember" and viewer.can_see(e)]
        return win[-n:]

    def _window_matches(self, query: str, viewer: Viewer) -> list[Event]:
        q = set(fts_query(query).replace('"', "").split(" OR ")) - {""}
        return [e for e in self._window if e.session_id == self._session and e.kind != "remember"
                and viewer.can_see(e) and q & words(e.text)]

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5, *, strict: bool = False) -> list[Event]:
        """``strict``: raises when a backend could not be searched, for who must not take that for "nothing there"."""
        if viewer.guest:
            return self._window_matches(query, viewer)[:limit]
        self.flush()
        try:
            # A store in front of others may answer with what it has: it says so by ``strict_search``.
            more = {"strict": True} if strict and getattr(self.backend, "strict_search", False) else {}
            hits = self.backend.search(query, viewer, scope, limit * 2, self._session, **more)
        except Exception as ex:
            self.errors.append(f"search: {type(ex).__name__}: {ex}")
            if strict:
                raise
            return []
        return [h for h in hits if viewer.can_see(h)][:limit]

    def profile(self, viewer: Viewer) -> str:
        if viewer.guest:
            return ""
        try:
            return self.backend.profile(viewer, self.profile_max_chars)
        except Exception as ex:  # noqa: BLE001 - memory degrades, the turn goes on; error recorded
            self.errors.append(f"profile: {type(ex).__name__}: {ex}")
            return ""

    def open_items(self, viewer: Viewer) -> list[str]:
        """From live skill state (timers), never from the log."""
        return self.open_items_fn() if self.open_items_fn else []

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        self.flush()
        n = 0 if viewer.guest else self.backend.forget(selector, viewer)
        if selector.get("ids"):
            ids = {int(i) for i in selector["ids"]}
            match = lambda e: e.id in ids
        elif selector.get("query"):
            q = set(fts_query(selector["query"]).replace('"', "").split(" OR ")) - {""}
            match = lambda e: bool(q & words(e.text))
        elif selector.get("session_id"):
            match = lambda e: e.session_id == selector["session_id"]
        elif selector.get("texts"):
            match = lambda e: e.text in selector["texts"]
        else:
            return n
        before = len(self._window)
        # Same rules as the log: only the viewer's own events, and only ones this viewer may see.
        self._window = [e for e in self._window if not (
            e.said_by == viewer.profile and viewer.can_see(e) and match(e))]
        return max(n, before - len(self._window))

    def clear_person(self, profile: str) -> int:
        """Forget every event recorded for ``profile`` in both the backend (if supported) and the in-process window."""
        self.flush()
        fn: Callable[[str], int] | None = getattr(self.backend, "clear_person", None)
        n = int(fn(profile)) if fn is not None else 0
        before = len(self._window)
        self._window = [e for e in self._window if e.said_by != profile]
        return max(n, before - len(self._window))

    def health(self) -> str:
        return self.backend.health()

    def capabilities(self) -> dict[str, bool]:
        return self.backend.capabilities()

    def close(self) -> None:
        self._q.put(None)
        if threading.current_thread() is not self._worker:
            self._worker.join(timeout=5.0)


def load_config(path: Path | None) -> dict[str, Any]:
    """The app's config TOML (``[memory]``, ``[privacy]``, ...); no path or a missing file gives the defaults."""
    return tomllib.loads(path.read_text()) if path is not None and path.exists() else {}


def make_backend(name: str, cfg: dict[str, Any]) -> MemoryStore:
    """``log``, ``none``, or ``"package.module:factory"`` (factory(cfg) -> a MemoryStore) for another store."""
    if name == "log":
        return LogMemory(cfg.get("log", {}).get("path"))
    if name == "none":
        return NoMemory()
    if ":" in name:
        import importlib
        mod, _, attr = name.partition(":")
        return getattr(importlib.import_module(mod), attr)(cfg)
    raise ValueError(f"unknown memory backend {name!r}; choose from {BACKENDS} or 'package.module:factory'")


def make_memory(backend: str | None = None, config: dict[str, Any] | None = None,
                open_items: Callable[[], list[str]] | None = None) -> MemoryPolicy:
    """``--memory`` wins over ``[memory] backend``; default ``log``."""
    cfg = (config or {}).get("memory", {})
    return MemoryPolicy(make_backend(backend or cfg.get("backend", "log"), cfg),
                        idle_minutes=float(cfg.get("session_idle_minutes", 30)),
                        recent_n=int(cfg.get("recent_n", 12)),
                        profile_max_chars=int(cfg.get("profile_max_chars", 1500)),
                        open_items=open_items)
