"""Azure Blob Storage adapter for EventStorage (immutable per-event + per-tombstone block blobs).

Core imports stay stdlib-only: ``azure-storage-blob`` and ``azure-identity`` are imported lazily ONLY when no
``container_client_factory`` is injected, using ``DefaultAzureCredential`` exclusively. Config validation rejects
connection strings, account keys, and SAS tokens.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from onmysayso_memory.memory import Event, fts_query, words
from onmysayso_memory.storage import _query_tokens

_SAFE_SEG = re.compile(r"[^A-Za-z0-9._-]+")
_FORBIDDEN_KEYS = frozenset({
    "connectionstring",
    "connstr",
    "accountkey",
    "sas",
    "sastoken",
    "sharedaccesssignature",
    "signature",
    "secret",
})
_FORBIDDEN_VALUE_SUBSTRINGS = (
    "?sig=",
    "&sig=",
    "accountkey=",
    "sharedaccesssignature=",
    "defaultendpointsprotocol=",
)


class BlobDownloader(Protocol):
    def readall(self) -> bytes: ...


class ContainerClientLike(Protocol):
    def upload_blob(self, name: str, data: bytes, *, overwrite: bool = False) -> Any: ...

    def list_blobs(self, *, name_starts_with: str | None = None) -> Iterable[Any]: ...

    def download_blob(self, name: str) -> BlobDownloader: ...


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _check_value_no_secret(value: Any) -> None:
    if not isinstance(value, str):
        return
    low = value.lower()
    for bad in _FORBIDDEN_VALUE_SUBSTRINGS:
        if bad in low:
            raise ValueError(
                "Azure config must not contain connection strings, account keys, or SAS tokens; "
                "use DefaultAzureCredential"
            )


def validate_azure_location(cfg: Mapping[str, Any]) -> None:
    """Validate an Azure blob location table, rejecting any secret material or insecure URL."""
    for k, v in cfg.items():
        if _norm_key(str(k)) in _FORBIDDEN_KEYS:
            raise ValueError(
                f"forbidden Azure config key {k!r}: secrets, connection strings, account keys, and SAS tokens "
                "are not allowed; use DefaultAzureCredential"
            )
        _check_value_no_secret(v)
    url = str(cfg.get("account_url") or "").strip()
    if not url.startswith("https://") or "?" in url or "#" in url:
        raise ValueError("Azure account_url must be a clean https:// URL without query parameters")
    container = str(cfg.get("container") or "").strip()
    if not container or "/" in container:
        raise ValueError("Azure container must be a non-empty container name")


def _safe_seg(text: str) -> str:
    cleaned = _SAFE_SEG.sub("_", (text or "").strip()).strip("._-")
    return cleaned or "unknown"


def _default_container_client(account_url: str, container: str) -> ContainerClientLike:
    try:
        from azure.identity import DefaultAzureCredential  # pyright: ignore[reportMissingImports] - optional [azure] extra
        from azure.storage.blob import ContainerClient  # pyright: ignore[reportMissingImports] - optional [azure] extra
    except ImportError as exc:
        raise ImportError(
            "azure-storage-blob and azure-identity are required for AzureBlobStorage; "
            "install onmysayso-memory[azure]"
        ) from exc
    return ContainerClient(account_url=account_url, container_name=container, credential=DefaultAzureCredential())


class AzureBlobStorage:
    """EventStorage backed by immutable per-event and per-tombstone block blobs + a disposable local SQLite cache."""

    name = "azure_blob"
    is_remote = True

    def __init__(
        self,
        account_url: str,
        container: str,
        prefix: str = "",
        *,
        local_cache: Path | str | None = None,
        container_client_factory: Callable[[], ContainerClientLike] | None = None,
        writer_id: str | None = None,
    ) -> None:
        validate_azure_location({"account_url": account_url, "container": container, "prefix": prefix})
        self.account_url = account_url.rstrip("/")
        self.container = container.strip()
        self.prefix = prefix.strip("/")
        self.writer_id = _safe_seg(writer_id or uuid.uuid4().hex[:8])
        self._client_factory = container_client_factory
        self._client: ContainerClientLike | None = None
        self._lock = threading.Lock()
        self._cache_path: Path | None = None
        if local_cache is not None:
            p = Path(local_cache).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path = p
            self._db = sqlite3.connect(p, check_same_thread=False)
            os.chmod(p, 0o600)
        else:
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS seen_blobs (
                blob_name TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS blob_events (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                blob_name TEXT NOT NULL,
                ts REAL NOT NULL,
                session_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                said_by TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                raw_transcript TEXT NOT NULL,
                visibility TEXT NOT NULL,
                refs TEXT NOT NULL,
                meta TEXT NOT NULL,
                forgotten_at REAL
            );
            CREATE INDEX IF NOT EXISTS blob_events_person ON blob_events(said_by, ts);
            CREATE INDEX IF NOT EXISTS blob_events_session ON blob_events(session_id, ts);
            CREATE VIRTUAL TABLE IF NOT EXISTS blob_events_fts
                USING fts5(text, raw_transcript, content='blob_events', content_rowid='rowid');
            CREATE TRIGGER IF NOT EXISTS blob_events_ai AFTER INSERT ON blob_events BEGIN
                INSERT INTO blob_events_fts(rowid, text, raw_transcript)
                VALUES (new.rowid, new.text, new.raw_transcript);
            END;
            CREATE TABLE IF NOT EXISTS tombstones (
                blob_name TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            """
        )

    def _get_client(self) -> ContainerClientLike:
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory()
            else:
                self._client = _default_container_client(self.account_url, self.container)
        return self._client

    def _blob_path(self, *parts: str) -> str:
        segs = [p.strip("/") for p in (self.prefix, *parts) if p and p.strip("/")]
        return "/".join(segs)

    @staticmethod
    def _blob_name(item: Any) -> str:
        return str(item.name if hasattr(item, "name") else item)

    def _insert_event_locked(self, blob_name: str, rec: Mapping[str, Any]) -> None:
        self._db.execute(
            """
            INSERT OR IGNORE INTO blob_events(
                event_id, blob_name, ts, session_id, turn_id, said_by, kind, text,
                raw_transcript, visibility, refs, meta, forgotten_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL)
            """,
            (
                str(rec["event_id"]),
                blob_name,
                float(rec["ts"]),
                str(rec.get("session_id") or ""),
                str(rec.get("turn_id") or ""),
                str(rec.get("said_by") or ""),
                str(rec.get("kind") or ""),
                str(rec.get("text") or ""),
                str(rec.get("raw_transcript") or ""),
                str(rec.get("visibility") or "household"),
                json.dumps(rec.get("refs") or []),
                json.dumps(rec.get("meta") or {}, default=str),
            ),
        )
        self._db.execute("INSERT OR IGNORE INTO seen_blobs(blob_name) VALUES (?)", (blob_name,))

    def _apply_one_tombstone_locked(self, rec: Mapping[str, Any]) -> None:
        forgotten_at = float(rec.get("forgotten_at") or time.time())
        target_ids = [str(x) for x in (rec.get("target_ids") or [])]
        person = rec.get("person")
        before = rec.get("before")
        query = rec.get("query")
        if target_ids:
            clauses = ["forgotten_at IS NULL", f"event_id IN ({','.join('?' * len(target_ids))})"]
            args: list[Any] = list(target_ids)
            if person is not None:
                clauses.append("said_by = ?")
                args.append(str(person))
            self._db.execute(
                f"UPDATE blob_events SET forgotten_at = ? WHERE {' AND '.join(clauses)}",
                (forgotten_at, *args),
            )
            return
        clauses = ["forgotten_at IS NULL", "ts <= ?"]
        args = [forgotten_at]
        if person is not None:
            clauses.append("said_by = ?")
            args.append(str(person))
        if before is not None:
            clauses.append("ts < ?")
            args.append(float(before))
        if query is not None:
            q = fts_query(str(query))
            if not q:
                return
            clauses.append("rowid IN (SELECT rowid FROM blob_events_fts WHERE blob_events_fts MATCH ?)")
            args.append(q)
        self._db.execute(
            f"UPDATE blob_events SET forgotten_at = ? WHERE {' AND '.join(clauses)}",
            (forgotten_at, *args),
        )

    def _sync_locked(self) -> None:
        client = self._get_client()
        seen = {r[0] for r in self._db.execute("SELECT blob_name FROM seen_blobs").fetchall()}
        changed = False

        events_prefix = self._blob_path("events") + "/"
        for item in client.list_blobs(name_starts_with=events_prefix):
            name = self._blob_name(item)
            if name in seen:
                continue
            raw = client.download_blob(name).readall()
            rec = json.loads(raw.decode("utf-8"))
            self._insert_event_locked(name, rec)
            seen.add(name)
            changed = True

        tomb_prefix = self._blob_path("tombstones") + "/"
        for item in client.list_blobs(name_starts_with=tomb_prefix):
            name = self._blob_name(item)
            if name in seen:
                continue
            raw = client.download_blob(name).readall()
            text = raw.decode("utf-8")
            self._db.execute("INSERT OR IGNORE INTO tombstones(blob_name, payload) VALUES (?, ?)", (name, text))
            self._db.execute("INSERT OR IGNORE INTO seen_blobs(blob_name) VALUES (?)", (name,))
            seen.add(name)
            changed = True

        if changed:
            for (payload,) in self._db.execute("SELECT payload FROM tombstones").fetchall():
                self._apply_one_tombstone_locked(json.loads(payload))
            self._db.commit()

    def append(self, event: Event) -> str:
        if event.no_store or event.guest:
            raise ValueError("no_store and guest events must not reach remote storage")
        if event.visibility == "person":
            raise ValueError("person-private events must not reach remote storage")
        dt = datetime.datetime.fromtimestamp(event.ts, tz=datetime.UTC).strftime("%Y-%m-%d")
        ts_ms = int(event.ts * 1000)
        eid = f"{ts_ms:013d}-{uuid.uuid4().hex[:12]}"
        blob_name = self._blob_path("events", _safe_seg(event.said_by), f"dt={dt}", f"{eid}-{self.writer_id}.json")
        record = {
            "v": 1,
            "event_id": eid,
            "ts": event.ts,
            "session_id": event.session_id,
            "turn_id": event.turn_id,
            "said_by": event.said_by,
            "kind": event.kind,
            "text": event.text,
            "raw_transcript": event.raw_transcript,
            "visibility": event.visibility,
            "refs": list(event.refs),
            "meta": dict(event.meta),
        }
        payload = json.dumps(record, default=str).encode("utf-8")
        with self._lock:
            self._get_client().upload_blob(blob_name, payload, overwrite=False)
            self._insert_event_locked(blob_name, record)
            self._db.commit()
        return eid

    @staticmethod
    def _row_to_entry(row: tuple[Any, ...]) -> tuple[str, Event]:
        event = Event(
            id=int(row[0]),
            ts=float(row[2]),
            session_id=str(row[3]),
            turn_id=str(row[4]),
            said_by=str(row[5]),
            kind=str(row[6]),
            text=str(row[7]),
            raw_transcript=str(row[8]),
            visibility=str(row[9]),
            refs=json.loads(row[10] or "[]"),
            meta=json.loads(row[11] or "{}"),
        )
        return str(row[1]), event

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
        sql = (
            "SELECT rowid, event_id, ts, session_id, turn_id, said_by, kind, text, raw_transcript,"
            f" visibility, refs, meta FROM blob_events{where} ORDER BY ts ASC, rowid ASC LIMIT ?"
        )
        with self._lock:
            self._sync_locked()
            rows = self._db.execute(sql, (*args, limit)).fetchall()
        return [self._row_to_entry(r) for r in rows]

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
        clauses = ["blob_events_fts MATCH ?", "e.forgotten_at IS NULL", "e.kind != 'forget'"]
        args: list[Any] = [q]
        if person is not None:
            clauses.append("e.said_by = ?")
            args.append(person)
        if session_id is not None:
            clauses.append("e.session_id = ?")
            args.append(session_id)
        sql = (
            "SELECT e.rowid, e.event_id, e.ts, e.session_id, e.turn_id, e.said_by, e.kind, e.text,"
            " e.raw_transcript, e.visibility, e.refs, e.meta"
            " FROM blob_events_fts f JOIN blob_events e ON e.rowid = f.rowid"
            f" WHERE {' AND '.join(clauses)} ORDER BY bm25(blob_events_fts) LIMIT ?"
        )
        with self._lock:
            self._sync_locked()
            rows = self._db.execute(sql, (*args, limit)).fetchall()
        return [self._row_to_entry(r)[1] for r in rows]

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
        tokens = _query_tokens(query) if query is not None else None
        if query is not None and not tokens:
            return 0
        with self._lock:
            self._sync_locked()
            clauses = ["forgotten_at IS NULL"]
            args: list[Any] = []
            if event_ids:
                clauses.append(f"event_id IN ({','.join('?' * len(event_ids))})")
                args.extend(str(x) for x in event_ids)
            if person is not None:
                clauses.append("said_by = ?")
                args.append(person)
            if before is not None:
                clauses.append("ts < ?")
                args.append(before)
            sql = f"SELECT event_id, text, raw_transcript FROM blob_events WHERE {' AND '.join(clauses)}"
            candidates = self._db.execute(sql, args).fetchall()
            matched_ids: list[str] = []
            for eid, text, raw_tr in candidates:
                if tokens is not None and not (tokens & (words(str(text)) | words(str(raw_tr)))):
                    continue
                matched_ids.append(str(eid))
            if not matched_ids:
                return 0

            now = time.time()
            dt = datetime.datetime.fromtimestamp(now, tz=datetime.UTC).strftime("%Y-%m-%d")
            ts_ms = int(now * 1000)
            person_seg = _safe_seg(person) if person is not None else "_all"
            tomb_name = self._blob_path(
                "tombstones",
                person_seg,
                f"dt={dt}",
                f"{ts_ms:013d}-{uuid.uuid4().hex[:12]}-{self.writer_id}.json",
            )
            record = {
                "v": 1,
                "target_ids": matched_ids,
                "person": person,
                "query": query,
                "before": before,
                "forgotten_at": now,
                "reason": reason,
            }
            payload_text = json.dumps(record, default=str)
            self._get_client().upload_blob(tomb_name, payload_text.encode("utf-8"), overwrite=False)
            self._db.execute(
                "INSERT OR IGNORE INTO tombstones(blob_name, payload) VALUES (?, ?)",
                (tomb_name, payload_text),
            )
            self._db.execute("INSERT OR IGNORE INTO seen_blobs(blob_name) VALUES (?)", (tomb_name,))
            self._apply_one_tombstone_locked(record)
            self._db.commit()
            return len(matched_ids)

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
            f"SELECT session_id FROM blob_events WHERE {' AND '.join(clauses)}"
            " GROUP BY session_id ORDER BY MAX(ts) DESC, session_id ASC LIMIT ?"
        )
        with self._lock:
            self._sync_locked()
            rows = self._db.execute(sql, (*args, limit)).fetchall()
        return [str(r[0]) for r in rows]

    def health(self) -> str:
        try:
            with self._lock:
                next(iter(self._get_client().list_blobs(name_starts_with=self._blob_path("events") + "/")), None)
            return "ok"
        except Exception:  # noqa: BLE001 - health check returns status string
            return "down"
