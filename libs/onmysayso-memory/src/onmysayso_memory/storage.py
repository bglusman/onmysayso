"""EventStorage protocol and core adapters: LocalSQLiteStorage, MemoryStorage, and EncryptedStorage.

Core adapters are stdlib-only and preserve the existing LogMemory SQLite schema unchanged.
"""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol

from onmysayso_memory.memory import Event, LogMemory, fts_query, words
from onmysayso_memory.storage_crypto import Cipher


def _query_tokens(query: str) -> set[str]:
    q = fts_query(query)
    return set(q.replace('"', "").split(" OR ")) - {""} if q else set()


def _clone_event(event: Event) -> Event:
    return replace(event, refs=list(event.refs), meta=dict(event.meta))


def _check_storable(event: Event, *, is_remote: bool) -> None:
    if event.no_store or event.guest:
        raise ValueError("no_store and guest events must not reach storage")
    if is_remote and event.visibility == "person":
        raise ValueError("person-private events must not reach remote storage")


# The optional ``scan_entries`` method (backends that can hand back ids); not part of ``EventStorage``.
ScanEntries = Callable[..., list[tuple[str, Event]]]


class EventStorage(Protocol):
    """Low-level append-only event storage with soft tombstones."""

    name: str
    is_remote: bool

    def append(self, event: Event) -> str: ...

    def scan(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[Event]: ...

    def search(
        self,
        query: str,
        *,
        person: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Event]: ...

    def tombstone(
        self,
        *,
        event_ids: Sequence[str] = (),
        person: str | None = None,
        query: str | None = None,
        before: float | None = None,
        reason: str = "forget",
    ) -> int: ...

    def list_sessions(
        self,
        *,
        person: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[str]: ...

    def health(self) -> str: ...


class MemoryStorage:
    """In-memory EventStorage fake for fast, offline tests."""

    name = "memory"
    is_remote = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._events: list[tuple[str, Event]] = []
        self._tombstoned: dict[str, tuple[float, str]] = {}

    def append(self, event: Event) -> str:
        _check_storable(event, is_remote=self.is_remote)
        with self._lock:
            row_id = self._next_id
            self._next_id += 1
            eid = str(row_id)
            stored = _clone_event(event)
            stored.id = row_id
            event.id = row_id
            self._events.append((eid, stored))
            return eid

    def scan_entries(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[tuple[str, Event]]:
        with self._lock:
            out: list[tuple[str, Event]] = []
            for eid, e in self._events:
                if not include_tombstoned and eid in self._tombstoned:
                    continue
                if person is not None and e.said_by != person:
                    continue
                if session_id is not None and e.session_id != session_id:
                    continue
                if since is not None and e.ts < since:
                    continue
                if until is not None and e.ts > until:
                    continue
                if kinds is not None and e.kind not in kinds:
                    continue
                out.append((eid, _clone_event(e)))
        out.sort(key=lambda pair: (pair[1].ts, pair[1].id or 0))
        return out[:limit]

    def scan(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[Event]:
        return [
            e
            for _, e in self.scan_entries(
                person=person,
                session_id=session_id,
                since=since,
                until=until,
                kinds=kinds,
                include_tombstoned=include_tombstoned,
                limit=limit,
            )
        ]

    def search(
        self,
        query: str,
        *,
        person: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Event]:
        tokens = _query_tokens(query)
        if not tokens:
            return []
        scored: list[tuple[int, float, int, Event]] = []
        with self._lock:
            for eid, e in self._events:
                if eid in self._tombstoned or e.kind == "forget":
                    continue
                if person is not None and e.said_by != person:
                    continue
                if session_id is not None and e.session_id != session_id:
                    continue
                overlap = len(tokens & (words(e.text) | words(e.raw_transcript)))
                if overlap:
                    scored.append((overlap, e.ts, e.id or 0, _clone_event(e)))
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
        return [item[3] for item in scored[:limit]]

    def tombstone(
        self,
        *,
        event_ids: Sequence[str] = (),
        person: str | None = None,
        query: str | None = None,
        before: float | None = None,
        reason: str = "forget",
    ) -> int:
        if not event_ids and person is None and query is None and before is None:
            raise ValueError("tombstone requires at least one selector")
        id_set = set(event_ids)
        tokens = _query_tokens(query) if query is not None else None
        if query is not None and not tokens:
            return 0
        now = time.time()
        count = 0
        with self._lock:
            for eid, e in self._events:
                if eid in self._tombstoned:
                    continue
                if id_set and eid not in id_set:
                    continue
                if person is not None and e.said_by != person:
                    continue
                if before is not None and e.ts >= before:
                    continue
                if tokens is not None and not (tokens & (words(e.text) | words(e.raw_transcript))):
                    continue
                self._tombstoned[eid] = (now, reason)
                count += 1
        return count

    def list_sessions(
        self,
        *,
        person: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[str]:
        latest: dict[str, float] = {}
        with self._lock:
            for eid, e in self._events:
                if eid in self._tombstoned or not e.session_id:
                    continue
                if person is not None and e.said_by != person:
                    continue
                if since is not None and e.ts < since:
                    continue
                prev = latest.get(e.session_id)
                if prev is None or e.ts > prev:
                    latest[e.session_id] = e.ts
        ordered = sorted(latest.items(), key=lambda kv: (-kv[1], kv[0]))
        return [sid for sid, _ in ordered[:limit]]

    def health(self) -> str:
        return "ok"


class LocalSQLiteStorage:
    """EventStorage backed directly by LogMemory's SQLite + FTS5 database without schema changes."""

    name = "sqlite"
    is_remote = False
    _COLS = LogMemory._COLS

    def __init__(self, log: LogMemory) -> None:
        self.log = log

    def append(self, event: Event) -> str:
        _check_storable(event, is_remote=self.is_remote)
        return str(self.log.append(event))

    def scan_entries(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[tuple[str, Event]]:
        clauses: list[str] = []
        args: list[Any] = []
        if not include_tombstoned:
            clauses.append("forgotten_at IS NULL")
        if person is not None:
            clauses.append("said_by = ?")
            args.append(person)
        if session_id is not None:
            clauses.append("session_id = ?")
            args.append(session_id)
        if since is not None:
            clauses.append("ts >= ?")
            args.append(since)
        if until is not None:
            clauses.append("ts <= ?")
            args.append(until)
        if kinds is not None:
            if not kinds:
                return []
            clauses.append(f"kind IN ({','.join('?' * len(kinds))})")
            args.extend(kinds)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {self._COLS} FROM events{where} ORDER BY ts ASC, id ASC LIMIT ?"
        rows = self.log._rows(sql, (*args, limit))
        return [(str(e.id), e) for e in rows]

    def scan(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[Event]:
        return [
            e
            for _, e in self.scan_entries(
                person=person,
                session_id=session_id,
                since=since,
                until=until,
                kinds=kinds,
                include_tombstoned=include_tombstoned,
                limit=limit,
            )
        ]

    def search(
        self,
        query: str,
        *,
        person: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Event]:
        q = fts_query(query)
        if not q:
            return []
        clauses = ["events_fts MATCH ?", "e.forgotten_at IS NULL", "e.kind != 'forget'"]
        args: list[Any] = [q]
        if person is not None:
            clauses.append("e.said_by = ?")
            args.append(person)
        if session_id is not None:
            clauses.append("e.session_id = ?")
            args.append(session_id)
        cols = ", ".join(f"e.{c.strip()}" for c in self._COLS.split(","))
        sql = (
            f"SELECT {cols} FROM events_fts f JOIN events e ON e.id = f.rowid"
            f" WHERE {' AND '.join(clauses)} ORDER BY bm25(events_fts) LIMIT ?"
        )
        return self.log._rows(sql, (*args, limit))

    def tombstone(
        self,
        *,
        event_ids: Sequence[str] = (),
        person: str | None = None,
        query: str | None = None,
        before: float | None = None,
        reason: str = "forget",
    ) -> int:
        del reason  # LogMemory schema tracks forgotten_at timestamp only
        if not event_ids and person is None and query is None and before is None:
            raise ValueError("tombstone requires at least one selector")
        clauses = ["forgotten_at IS NULL"]
        args: list[Any] = []
        if event_ids:
            int_ids: list[int] = []
            for raw_id in event_ids:
                try:
                    int_ids.append(int(raw_id))
                except ValueError:
                    continue
            if not int_ids:
                return 0
            clauses.append(f"id IN ({','.join('?' * len(int_ids))})")
            args.extend(int_ids)
        if person is not None:
            clauses.append("said_by = ?")
            args.append(person)
        if before is not None:
            clauses.append("ts < ?")
            args.append(before)
        if query is not None:
            q = fts_query(query)
            if not q:
                return 0
            clauses.append("id IN (SELECT rowid FROM events_fts WHERE events_fts MATCH ?)")
            args.append(q)
        with self.log._lock:
            cur = self.log.db.execute(
                f"UPDATE events SET forgotten_at = ? WHERE {' AND '.join(clauses)}",
                (time.time(), *args),
            )
            self.log.db.commit()
            return cur.rowcount

    def list_sessions(
        self,
        *,
        person: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[str]:
        clauses = ["forgotten_at IS NULL", "session_id != ''"]
        args: list[Any] = []
        if person is not None:
            clauses.append("said_by = ?")
            args.append(person)
        if since is not None:
            clauses.append("ts >= ?")
            args.append(since)
        sql = (
            f"SELECT session_id FROM events WHERE {' AND '.join(clauses)}"
            " GROUP BY session_id ORDER BY MAX(ts) DESC, session_id ASC LIMIT ?"
        )
        with self.log._lock:
            rows = self.log.db.execute(sql, (*args, limit)).fetchall()
        return [str(r[0]) for r in rows]

    def health(self) -> str:
        return self.log.health()


class EncryptedStorage:
    """EventStorage wrapper encrypting ``{text, raw_transcript, meta}`` with AAD = ``zone|enc_id|person``."""

    def __init__(self, inner: EventStorage, cipher: Cipher, *, zone: str = "") -> None:
        self.inner = inner
        self.cipher = cipher
        self.zone = zone
        self.name = f"encrypted:{inner.name}"
        self.is_remote = inner.is_remote

    def _aad(self, enc_id: str, person: str) -> bytes:
        return f"{self.zone}|{enc_id}|{person}".encode()

    def _encrypt_event(self, event: Event) -> Event:
        enc_id = uuid.uuid4().hex
        payload = json.dumps(
            {"text": event.text, "raw_transcript": event.raw_transcript, "meta": event.meta},
            default=str,
        ).encode("utf-8")
        ct = base64.b64encode(self.cipher.encrypt(payload, aad=self._aad(enc_id, event.said_by))).decode("ascii")
        return Event(
            session_id=event.session_id,
            said_by=event.said_by,
            kind=event.kind,
            text="",
            raw_transcript="",
            turn_id=event.turn_id,
            visibility=event.visibility,
            no_store=event.no_store,
            guest=event.guest,
            refs=list(event.refs),
            ts=event.ts,
            meta={"encrypted": True, "v": 1, "enc_id": enc_id, "ct": ct},
        )

    def _decrypt_event(self, event: Event) -> Event:
        meta = event.meta or {}
        if not meta.get("encrypted"):
            return event
        enc_id = str(meta.get("enc_id") or "")
        ct_b64 = str(meta.get("ct") or "")
        if not enc_id or not ct_b64:
            raise ValueError("malformed encrypted event envelope")
        raw_ct = base64.b64decode(ct_b64.encode("ascii"))
        pt = self.cipher.decrypt(raw_ct, aad=self._aad(enc_id, event.said_by))
        body = json.loads(pt.decode("utf-8"))
        return Event(
            session_id=event.session_id,
            said_by=event.said_by,
            kind=event.kind,
            text=str(body.get("text") or ""),
            raw_transcript=str(body.get("raw_transcript") or ""),
            turn_id=event.turn_id,
            visibility=event.visibility,
            no_store=event.no_store,
            guest=event.guest,
            refs=list(event.refs),
            ts=event.ts,
            meta=dict(body.get("meta") or {}),
            id=event.id,
        )

    def _inner_scan_entries(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[tuple[str, Event]]:
        scan_entries: ScanEntries | None = getattr(self.inner, "scan_entries", None)
        if callable(scan_entries):
            return list(
                scan_entries(
                    person=person,
                    session_id=session_id,
                    since=since,
                    until=until,
                    kinds=kinds,
                    include_tombstoned=include_tombstoned,
                    limit=limit,
                )
            )
        events = self.inner.scan(
            person=person,
            session_id=session_id,
            since=since,
            until=until,
            kinds=kinds,
            include_tombstoned=include_tombstoned,
            limit=limit,
        )
        return [(str(e.id) if e.id is not None else "", e) for e in events]

    def append(self, event: Event) -> str:
        _check_storable(event, is_remote=self.is_remote)
        wrapped = self._encrypt_event(event)
        eid = self.inner.append(wrapped)
        event.id = wrapped.id
        return eid

    def scan_entries(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[tuple[str, Event]]:
        entries = self._inner_scan_entries(
            person=person,
            session_id=session_id,
            since=since,
            until=until,
            kinds=kinds,
            include_tombstoned=include_tombstoned,
            limit=limit,
        )
        return [(eid, self._decrypt_event(e)) for eid, e in entries]

    def scan(
        self,
        *,
        person: str | None = None,
        session_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        kinds: tuple[str, ...] | None = None,
        include_tombstoned: bool = False,
        limit: int = 200,
    ) -> list[Event]:
        return [
            e
            for _, e in self.scan_entries(
                person=person,
                session_id=session_id,
                since=since,
                until=until,
                kinds=kinds,
                include_tombstoned=include_tombstoned,
                limit=limit,
            )
        ]

    def search(
        self,
        query: str,
        *,
        person: str | None = None,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[Event]:
        tokens = _query_tokens(query)
        if not tokens:
            return []
        entries = self.scan_entries(person=person, session_id=session_id, include_tombstoned=False, limit=100_000)
        scored: list[tuple[int, float, int, Event]] = []
        for idx, (_, e) in enumerate(entries):
            if e.kind == "forget":
                continue
            overlap = len(tokens & (words(e.text) | words(e.raw_transcript)))
            if overlap:
                scored.append((overlap, e.ts, idx, e))
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
        return [item[3] for item in scored[:limit]]

    def tombstone(
        self,
        *,
        event_ids: Sequence[str] = (),
        person: str | None = None,
        query: str | None = None,
        before: float | None = None,
        reason: str = "forget",
    ) -> int:
        if not event_ids and person is None and query is None and before is None:
            raise ValueError("tombstone requires at least one selector")
        if query is None:
            return self.inner.tombstone(
                event_ids=event_ids,
                person=person,
                before=before,
                reason=reason,
            )
        tokens = _query_tokens(query)
        if not tokens:
            return 0
        id_set = set(event_ids)
        entries = self.scan_entries(person=person, include_tombstoned=False, limit=100_000)
        matched_ids: list[str] = []
        for eid, e in entries:
            if id_set and eid not in id_set:
                continue
            if before is not None and e.ts >= before:
                continue
            if tokens & (words(e.text) | words(e.raw_transcript)):
                matched_ids.append(eid)
        if not matched_ids:
            return 0
        return self.inner.tombstone(event_ids=matched_ids, person=person, reason=reason)

    def list_sessions(
        self,
        *,
        person: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[str]:
        return self.inner.list_sessions(person=person, since=since, limit=limit)

    def health(self) -> str:
        return self.inner.health()
