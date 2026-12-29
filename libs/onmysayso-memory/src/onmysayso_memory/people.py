"""Per-person memory: who is speaking, what the assistant knows about them, and what each turn adds.

``PeopleMemory`` is the pluggable source (``SHIM_MEMORY_BACKEND`` local | honcho). Every backend answers the same five
calls for a ``PersonId`` from the household ``Roster``; nothing backend-specific (Honcho peers, workspaces, sessions)
crosses this interface:

* ``context(person, utterance)``: a short text about the person for the system prompt (callers bound the latency with
  ``ContextFetcher``, which caches per person and gives up on a budget).
* ``write_turn(session, person, text, reply)``: the person's words and the assistant's reply, in one conversation.
* ``remember(person, fact, session)`` / ``search(person, query, limit)`` / ``forget(person, query)``: the explicit
  memory tools (a forgotten fact is never searched or put in context again).
* ``capabilities()``: what the backend can do (``remote``, ``semantic_search``, ``dialectic``).

``LocalPeopleMemory`` is the default and needs nothing outside the process: it is the SQLite event log
(``LogMemory``) read per person. ``PeopleStore`` lets the existing ``MemoryPolicy`` and its tools (``remember``,
``memory_search``, ``forget``) read and write through any ``PeopleMemory``. Every fact is written to the local log first
(durable); a household-visible fact of a roster person the site stores is then copied to the backend, and a copy that
failed is retried from the log (``sync_pending``). Person-private facts stay local (a remote backend may be read by
hosted models).

The roster maps identities to people: Matrix accounts, HA voice devices and voice-ID labels. An identity nobody lists
is no person (a guest): no context, and nothing written unless the site sets ``store_guests`` (default false: the
memory model never persists a guest's words; their data is about other people).
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
import tomllib
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NewType, Protocol

from onmysayso_memory.memory import Event, LogMemory, MemoryStore, Viewer

if TYPE_CHECKING:
    from onmysayso_memory.storage import EventStorage, ScanEntries

log = logging.getLogger("onmysayso_memory")

PersonId = NewType("PersonId", str)
GUEST_PERSON = PersonId("guest")  # where a guest's turns go when the site stores guests (never a roster entry)
_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


class PeopleMemory(Protocol):
    name: str

    def context(self, person: PersonId, utterance: str) -> str: ...

    def write_turn(self, session: str, person: PersonId, text: str, reply: str) -> None: ...

    def remember(self, person: PersonId, fact: str, session: str) -> None: ...

    def search(self, person: PersonId, query: str, limit: int = 5) -> list[str]: ...

    def forget(self, person: PersonId, query: str) -> int: ...

    def forget_texts(self, person: PersonId, texts: Collection[str]) -> int: ...  # exactly these

    def capabilities(self) -> dict[str, bool]: ...


# --------------------------------------------------------------------------------------------- the roster

@dataclass(frozen=True)
class Person:
    id: PersonId
    profile: str = "adult"  # the identity profile a site gives this person (adult | household | child)
    matrix: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    voice_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class Roster:
    """The household: who exists and which identities name them. Lookups are exact (no fuzzy matching on a name that
    picks whose memory is read)."""
    people: tuple[Person, ...] = ()
    store_guests: bool = False
    store_children: bool = True
    _by: Mapping[tuple[str, str], PersonId] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        by: dict[tuple[str, str], PersonId] = {}
        for p in self.people:
            for kind, values in (("matrix", p.matrix), ("device", p.devices), ("voice", p.voice_labels),
                                 ("person", (p.id,))):
                for v in values:
                    if (kind, v) in by and by[(kind, v)] != p.id:
                        raise ValueError(f"{kind} identity {v!r} names both {by[(kind, v)]} and {p.id}")
                    by[(kind, v)] = p.id
        object.__setattr__(self, "_by", by)

    def by_matrix(self, account: str | None) -> PersonId | None:
        return self._by.get(("matrix", (account or "").strip()))

    def by_device(self, device: str | None) -> PersonId | None:
        return self._by.get(("device", (device or "").strip()))

    def by_voice(self, label: str | None) -> PersonId | None:
        return self._by.get(("voice", (label or "").strip().lower()))

    def by_name(self, name: str | None) -> PersonId | None:
        return self._by.get(("person", (name or "").strip().lower()))

    def known(self, name: str | None) -> PersonId | None:
        """A roster person by name (a memory event's ``said_by``); anything else, including the guest, is None."""
        return self.by_name(name)

    def get(self, person: PersonId) -> Person | None:
        return next((p for p in self.people if p.id == person), None)

    def stores(self, person: PersonId | None) -> bool:
        """Whether this speaker's turns are written (an off-the-record turn never is; the caller checks that)."""
        if person is None or person == GUEST_PERSON:
            return self.store_guests
        p = self.get(person)
        return p is not None and (self.store_children or p.profile != "child")

    @classmethod
    def from_toml(cls, cfg: Mapping[str, Any]) -> Roster:
        """``[people.<name>]`` tables (matrix, devices, voice_labels lists, profile) and ``[privacy]``
        store_guests (default false) / store_children (default true)."""
        people = []
        for name, sec in (cfg.get("people") or {}).items():
            if not isinstance(sec, dict) or not _NAME.match(name) or name == GUEST_PERSON:
                raise ValueError(f"[people.{name}] must be a table with a lower-case name other than {GUEST_PERSON!r}")
            people.append(Person(PersonId(name), str(sec.get("profile", "adult")), _strs(sec, "matrix"),
                                 _strs(sec, "devices"), tuple(v.lower() for v in _strs(sec, "voice_labels"))))
        priv = cfg.get("privacy") or {}
        return cls(tuple(people), bool(priv.get("store_guests", False)), bool(priv.get("store_children", True)))


def _strs(sec: Mapping[str, Any], key: str) -> tuple[str, ...]:
    v = sec.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
        raise ValueError(f"{key} must be a list of non-empty strings, got {v!r}")
    return tuple(x.strip() for x in v)


def load_people_config(path: Path | str | None) -> dict[str, Any]:
    p = Path(path).expanduser() if path else None
    return tomllib.loads(p.read_text()) if p is not None and p.exists() else {}


# --------------------------------------------------------------------------------------------- local backend

class LocalPeopleMemory:
    """The default backend: the local event log, per person. Context is the person's remembered facts; a person's raw
    turns are person-visible (``visibility="person"``), so no other person reads them through a household search."""

    name = "local"

    def __init__(self, store: MemoryStore, max_chars: int = 600) -> None:
        self.store, self.max_chars = store, max_chars

    def context(self, person: PersonId, utterance: str) -> str:  # the log has no relevance ranking: utterance unused
        del utterance
        return self.store.profile(Viewer(person), self.max_chars)

    def write_turn(self, session: str, person: PersonId, text: str, reply: str) -> None:
        for kind, t in (("utterance", text), ("assistant", reply)):
            self.store.append(Event(session_id=session, said_by=person, kind=kind, text=t, visibility="person"))

    def remember(self, person: PersonId, fact: str, session: str) -> None:
        self.store.append(Event(session_id=session, said_by=person, kind="remember", text=fact))

    def search(self, person: PersonId, query: str, limit: int = 5) -> list[str]:
        return [e.text for e in self.store.search(query, Viewer(person, local=True), "person", limit)]

    def forget(self, person: PersonId, query: str) -> int:
        return self.store.forget({"query": query}, Viewer(person, local=True))

    def forget_texts(self, person: PersonId, texts: Collection[str]) -> int:
        return self.store.forget({"texts": list(texts)}, Viewer(person, local=True)) if texts else 0

    def capabilities(self) -> dict[str, bool]:
        return self.store.capabilities()


REMOTE_MOST = 20  # what a people backend is asked for at once: it ranks by meaning. The local log, with every private record, has no such limit


class PeopleStore:
    """A ``MemoryStore`` over a ``PeopleMemory``, so ``MemoryPolicy`` and the memory tools need no change.

    Every event goes to the local log first (durable: "Remembered" is true even with the backend down). A household
    ``remember`` of a person ``allowed`` names (a roster person the site stores; anyone else, a guest included, stays
    local) is then copied to the backend; a copy that fails stays pending in the log and ``sync_pending`` retries it
    (at start and before every later write). ``forget`` removes the fact locally and in the backend. Reads merge the local
    hits with the backend's for the same person. ``changed(person)`` is called after a write or forget (the context cache
    drops that person)."""

    def __init__(self, people: PeopleMemory, local: LogMemory, *, allowed: Callable[[str], PersonId | None],
                 changed: Callable[[PersonId], None] | None = None) -> None:
        self.people, self.local, self.allowed = people, local, allowed
        self.changed = changed or (lambda _p: None)
        self.name = f"people:{people.name}"
        self._lock = threading.Lock()
        with local._lock:
            local.db.execute("CREATE TABLE IF NOT EXISTS remote_sync (event_id INTEGER PRIMARY KEY)")
            local.db.commit()
        self.sync_pending()

    def _push(self, event_id: int, person: PersonId, text: str, session: str) -> bool:
        try:
            self.people.remember(person, text, session)
        except Exception as e:  # noqa: BLE001 - the fact is durable locally and retried; type logged
            log.warning("people remember failed, kept locally and retried later: %s", type(e).__name__)
            return False
        with self.local._lock:
            self.local.db.execute("INSERT OR IGNORE INTO remote_sync(event_id) VALUES (?)", (event_id,))
            self.local.db.commit()
        self.changed(person)
        return True

    def pending(self) -> list[tuple[int, str, str, str]]:
        with self.local._lock:
            return self.local.db.execute(
                "SELECT id, json_extract(meta, '$.remote_person'), text, session_id FROM events WHERE kind = 'remember'"
                " AND forgotten_at IS NULL AND json_extract(meta, '$.remote_person') IS NOT NULL"
                " AND id NOT IN (SELECT event_id FROM remote_sync) ORDER BY id").fetchall()

    def sync_pending(self) -> int:
        with self._lock:
            return sum(self._push(i, PersonId(p), t, s) for i, p, t, s in self.pending())

    def append(self, event: Event) -> int:
        if event.no_store or event.guest:
            raise ValueError("no_store and guest events must not reach a backend")
        person = self.allowed(event.said_by) if event.visibility != "person" and event.kind == "remember" else None
        if person is not None:
            event.meta = {**event.meta, "remote_person": person}
        n = self.local.append(event)
        if person is not None:
            self.sync_pending()
        return n

    strict_search = True

    def recent(self, session_id: str, n: int, viewer: Viewer) -> list[Event]:
        return self.local.recent(session_id, n, viewer)

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5,
               session_id: str | None = None, *, strict: bool = False) -> list[Event]:
        hits = self.local.search(query, viewer, scope, limit, session_id)
        person = self.allowed(viewer.profile)
        if scope == "session" or viewer.guest or person is None:
            return hits
        seen = {e.text for e in hits}
        try:
            remote = self.people.search(person, query, min(limit, REMOTE_MOST))
        except Exception as e:
            log.warning("people search failed: %s", type(e).__name__)
            if strict:
                raise
            remote = []
        hits += [Event(session_id="", said_by=viewer.profile, kind="remember", text=t, meta={"source": self.people.name})
                 for t in remote if t not in seen]
        return hits[:limit]

    def profile(self, viewer: Viewer, max_chars: int = 1500) -> str:
        return self.local.profile(viewer, max_chars)

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        person = self.allowed(viewer.profile)
        stays = self._only_local(viewer.profile, selector.get("texts") or ()) if person is not None else set()
        n = self.local.forget(selector, viewer)
        if person is not None and selector.get("query"):
            n = max(n, self.people.forget(person, str(selector["query"])))  # raises: the caller must not say "forgot"
            self.changed(person)
        elif person is not None and selector.get("texts"):
            if there := [str(text) for text in selector["texts"] if text not in stays]:
                n = max(n, self.people.forget_texts(person, there))
            self.changed(person)
        return n

    def _only_local(self, said_by: str, texts: Collection[str]) -> set[str]:
        """Those that are in the log and were never copied: the backend is not told of them, not even to forget them."""
        with self.local._lock:
            rows = self.local.db.execute(
                "SELECT text, MAX(json_extract(meta, '$.remote_person') IS NOT NULL) FROM events WHERE said_by = ?"
                f" AND text IN ({','.join('?' * len(texts))}) GROUP BY text", (said_by, *texts)).fetchall()
        return {text for text, copied in rows if not copied}

    def health(self) -> str:
        return self.local.health()

    def capabilities(self) -> dict[str, bool]:
        return {**self.local.capabilities(), **self.people.capabilities()}


# --------------------------------------------------------------------------------------------- per-turn context

class ContextFetcher:
    """Per-person context for one utterance under a latency budget (a backend may rank by relevance to the words).

    Keyed by (person, utterance): a fresh cached value is returned at once, a stale one at once with a background
    refresh; with nothing cached the caller waits up to ``budget_s`` and then goes on without context (the fetch fills
    the cache for a repeat). ``warm`` at the top of a turn overlaps the fetch with routing. Never raises.
    ``invalidate`` drops the person and bumps their generation, so a fetch already in flight never writes back."""

    def __init__(self, people: PeopleMemory, *, budget_s: float = 0.3, ttl_s: float = 180.0, max_entries: int = 256,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.people, self.budget_s, self.ttl_s, self.max_entries, self.clock = people, budget_s, ttl_s, max_entries, clock
        self._cache: dict[tuple[PersonId, str], tuple[str, float]] = {}
        self._pending: dict[tuple[PersonId, str], Any] = {}
        self._gen: dict[PersonId, int] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="people-context")

    @staticmethod
    def _key(person: PersonId, utterance: str) -> tuple[PersonId, str]:
        return person, " ".join(utterance.lower().split())[:300]

    def _start(self, key: tuple[PersonId, str]) -> Any:
        with self._lock:
            fut = self._pending.get(key)
            if fut is None:
                fut = self._pool.submit(self._fetch, key, self._gen.get(key[0], 0))
                self._pending[key] = fut
            return fut

    def _fetch(self, key: tuple[PersonId, str], gen: int) -> str:
        try:
            text = self.people.context(*key)
        except Exception as e:  # noqa: BLE001 - a turn without context is still a turn; type logged
            log.warning("people context failed for a person: %s", type(e).__name__)
            text = None
        with self._lock:
            fresh = self._gen.get(key[0], 0) == gen  # an invalidate since the start: drop this (stale) result
            if fresh:
                self._pending.pop(key, None)
                if text is not None:
                    self._cache[key] = (text, self.clock())
                    while len(self._cache) > self.max_entries:
                        self._cache.pop(next(iter(self._cache)))
        return (text or "") if fresh else ""

    def get(self, person: PersonId, utterance: str = "") -> str:
        key = self._key(person, utterance)
        with self._lock:
            held = self._cache.get(key)
        if held is not None:
            if self.clock() - held[1] > self.ttl_s:
                self._start(key)
            return held[0]
        fut = self._start(key)
        try:
            return fut.result(timeout=self.budget_s)
        except TimeoutError:
            return ""

    def warm(self, person: PersonId, utterance: str = "") -> None:
        """Start the fetch now if nothing fresh is cached, so ``get`` later in the turn waits less (or not at all)."""
        key = self._key(person, utterance)
        with self._lock:
            held = self._cache.get(key)
        if held is None or self.clock() - held[1] > self.ttl_s:
            self._start(key)

    def invalidate(self, person: PersonId) -> None:
        with self._lock:
            for k in [k for k in self._cache if k[0] == person]:
                self._cache.pop(k)
            for k in [k for k in self._pending if k[0] == person]:
                self._pending.pop(k)
            self._gen[person] = self._gen.get(person, 0) + 1

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class TurnWriter:
    """Writes turns off the voice path, one background thread, in order, through a bounded queue: when the backend is
    slow and the queue is full a new turn is dropped (counted, logged), never blocking the voice path. ``close`` drains
    what is queued within a deadline. Errors are counted and logged, never raised."""

    def __init__(self, people: PeopleMemory, *, max_queue: int = 256) -> None:
        self.people = people
        self.errors = self.dropped = 0
        self._q: queue.Queue[tuple[str, PersonId, str, str] | None] = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._run, daemon=True, name="people-writer")
        self._thread.start()

    def write(self, session: str, person: PersonId, text: str, reply: str) -> bool:
        try:
            self._q.put_nowait((session, person, text, reply))
        except queue.Full:
            self.dropped += 1
            log.warning("people writer queue full: a turn was not written")
            return False
        return True

    def _run(self) -> None:
        while (item := self._q.get()) is not None:
            try:
                self.people.write_turn(*item)
            except Exception as e:  # noqa: BLE001 - memory degrades, the turn is already answered; type logged
                self.errors += 1
                log.warning("people write failed: %s", type(e).__name__)
            finally:
                self._q.task_done()
        self._q.task_done()

    def flush(self) -> None:
        self._q.join()

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop after the queued turns (or the deadline, whichever is first)."""
        try:
            self._q.put(None, timeout=timeout_s)
        except queue.Full:
            log.warning("people writer: queue still full at shutdown, %d turns not written", self._q.qsize())
            return
        self._thread.join(timeout_s)


class NullPeopleMemory:
    """Stateless no-op PeopleMemory (backed by no storage; reads empty, writes ignored)."""

    name = "none"

    def context(self, person: PersonId, utterance: str) -> str:
        del person, utterance
        return ""

    def write_turn(self, session: str, person: PersonId, text: str, reply: str) -> None:
        del session, person, text, reply

    def remember(self, person: PersonId, fact: str, session: str) -> None:
        del person, fact, session

    def search(self, person: PersonId, query: str, limit: int = 5) -> list[str]:
        del person, query, limit
        return []

    def forget(self, person: PersonId, query: str) -> int:
        del person, query
        return 0

    def forget_texts(self, person: PersonId, texts: Collection[str]) -> int:
        del person, texts
        return 0

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": False}


class StoragePeopleMemory:
    """PeopleMemory backed by any EventStorage (local SQLite, in-memory, Azure Blob, or encrypted wrapper)."""

    def __init__(
        self,
        storage: EventStorage,
        local_cache: LogMemory | None = None,
        *,
        max_chars: int = 600,
        allow_person_private: bool | None = None,
    ) -> None:
        allow_private = (not storage.is_remote) if allow_person_private is None else allow_person_private
        if storage.is_remote and allow_private:
            raise ValueError("person-private facts are not allowed on remote storage")
        self.storage = storage
        self.local_cache = local_cache
        self.max_chars = max_chars
        self.allow_person_private = allow_private
        self.name = f"storage:{storage.name}"

    def context(self, person: PersonId, utterance: str) -> str:
        del utterance
        rows = [
            e
            for e in self.storage.scan(person=person, kinds=("remember",), limit=100_000)
            if e.visibility != "person"
        ]
        if str(person) != "household":
            house_rows = [
                e
                for e in self.storage.scan(person="household", kinds=("remember",), limit=100_000)
                if e.visibility != "person"
            ]
            rows.extend(house_rows)
        rows.sort(key=lambda e: (e.ts, e.id or 0), reverse=True)
        out: list[str] = []
        used = 0
        for row in rows[:50]:
            if used + len(row.text) > self.max_chars:
                break
            out.append(row.text)
            used += len(row.text) + 2
        return "; ".join(out[::-1])

    def write_turn(self, session: str, person: PersonId, text: str, reply: str) -> None:
        vis = "household" if self.storage.is_remote else "person"
        for kind, content in (("utterance", text), ("assistant", reply)):
            self.storage.append(Event(session_id=session, said_by=person, kind=kind, text=content, visibility=vis))

    def remember(
        self,
        person: PersonId,
        fact: str,
        session: str,
        *,
        visibility: str = "household",
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        if visibility == "person" and (self.storage.is_remote or not self.allow_person_private):
            raise ValueError("person-private facts are not allowed in this storage")
        self.storage.append(
            Event(
                session_id=session,
                said_by=person,
                kind="remember",
                text=fact,
                visibility=visibility,
                meta=dict(meta or {}),
            )
        )

    def search(self, person: PersonId, query: str, limit: int = 5) -> list[str]:
        hits = self.storage.search(query, person=person, limit=limit)
        out = [e.text for e in hits]
        if len(out) < limit and str(person) != "household":
            seen = set(out)
            for e in self.storage.search(query, person="household", limit=limit):
                if e.visibility != "person" and e.text not in seen:
                    out.append(e.text)
                    seen.add(e.text)
                    if len(out) >= limit:
                        break
        return out[:limit]

    def forget(self, person: PersonId, query: str) -> int:
        return self.storage.tombstone(person=person, query=query, reason="forget")

    def forget_texts(self, person: PersonId, texts: Collection[str]) -> int:
        scan_entries: ScanEntries | None = getattr(self.storage, "scan_entries", None)
        ids = [i for i, e in scan_entries(person=person, limit=100_000) if e.text in texts] if callable(scan_entries) else []
        return self.storage.tombstone(event_ids=ids, person=person, reason="forget") if ids else 0

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": self.storage.is_remote}


def make_people_memory(backend: str, cfg: Mapping[str, Any], *, log_path: Path | str | None = None,
                       env: Mapping[str, str] | None = None) -> PeopleMemory:
    """``local`` (default): the SQLite event log; ``honcho``: the Honcho adapter (``[memory.honcho]``)."""
    if backend == "local":
        return LocalPeopleMemory(LogMemory(log_path))
    if backend == "honcho":
        from onmysayso_memory.honcho import HonchoPeopleMemory
        return HonchoPeopleMemory.from_config(cfg, env)
    raise ValueError(f"unknown people memory backend {backend!r}; choose local or honcho")
