"""Booklore shelf client, reading-place resolution, safe write-back, and save schedule.

Only uses the REST endpoints documented in ``.data/booklore-facts2.txt`` (never a
database). Keeps credentials and bearer tokens strictly in memory and never logs
or formats them into exceptions or ``repr``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from onmysayso_books.cfi import CfiMatchKind, CfiPlace, _load_layout, cfi_to_position, position_to_cfi
from onmysayso_books.epub import EpubLimits
from onmysayso_books.mobi import detect_book_format, is_kf8_file, read_book
from onmysayso_books.place import (
    DEFAULT_TIMEOUT,
    MAX_RESPONSE_BYTES,
    HttpResponse,
    KoreaderSync,
    PlaceAuthError,
    PlaceConfigError,
    PlaceError,
    PlaceNotFoundError,
    PlaceResponseError,
    PlaceUnreachableError,
    SyncAction,
    TextPlace,
    Transport,
    _default_transport,
    decide,
    validate_server_url,
    xpointer_to_position,
)
from onmysayso_books.speak import write_private_bytes

DEFAULT_MAX_BOOK_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_LIST_BYTES = 32 * 1024 * 1024
DEFAULT_SAVE_INTERVAL_S = 180.0
DEFAULT_PCT_TOLERANCE = 0.01
_TS_TIE_TOLERANCE_S = 1.0

log = logging.getLogger(__name__)

_BY_SPLIT_RE = re.compile(r"\s+\bby\b\s+", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_ONLY_ARTICLE = frozenset({"the", "a", "an"})
_SAFE_BOOK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ZIP_MAGIC = b"PK\x03\x04"
_MOBI_MAGICS = (b"BOOKMOBI", b"TEXtREAd")


@dataclass(frozen=True)
class BookProgress:
    """Combined web-reader and KOReader progress for one Booklore book (percentages are 0..100)."""

    book_id: str
    book_file_id: int | None = None
    epub_progress: str = ""
    epub_href: str = ""
    epub_percentage: float | None = None
    epub_updated_at: float | None = None
    tts_position_cfi: str | None = None
    koreader_progress: str = ""
    koreader_percentage: float | None = None
    koreader_updated_at: float | None = None
    koreader_hash: str = ""
    read_status: str = ""
    finished: bool = False
    shared_timestamp: bool = False

    @property
    def has_web_progress(self) -> bool:
        return bool(self.epub_progress.strip()) or self.epub_percentage is not None

    @property
    def has_koreader_progress(self) -> bool:
        return bool(self.koreader_progress.strip()) or self.koreader_percentage is not None

    @property
    def has_any(self) -> bool:
        return self.has_web_progress or self.has_koreader_progress

    @property
    def latest_timestamp(self) -> float | None:
        ts = [t for t in (self.epub_updated_at, self.koreader_updated_at) if t is not None]
        return max(ts) if ts else None


@dataclass(frozen=True)
class BookRecord:
    """Metadata and reading progress for one book on a shelf."""

    book_id: str
    title: str
    authors: tuple[str, ...]
    formats: tuple[str, ...]
    last_read_at: float | None
    progress: BookProgress
    warnings: tuple[str, ...] = ()

    @property
    def author(self) -> str:
        return ", ".join(self.authors)

    @property
    def latest_read_at(self) -> float | None:
        ts = [t for t in (self.last_read_at, self.progress.latest_timestamp) if t is not None]
        return max(ts) if ts else None


@dataclass(frozen=True)
class ResolvedPlace:
    """Newest reading place across web reader and KOReader, with provenance."""

    place: TextPlace
    source: Literal["web", "koreader", "none"]
    match_kind: CfiMatchKind | Literal["start"]
    reason: str
    web_place: CfiPlace | None = None
    koreader_place: TextPlace | None = None
    has_progress: bool = False
    book_file_id: int | None = None


@dataclass(frozen=True)
class WriteOutcome:
    """Result of attempting to write a reading place back to Booklore."""

    action: SyncAction
    written: bool
    dry_run: bool
    verified: bool
    cfi: str
    percentage: float
    reason: str
    before: TextPlace | None = None
    server_now: TextPlace | None = None


@runtime_checkable
class Shelf(Protocol):
    """Narrow ebook shelf interface with no core imports."""

    def find(self, query: str) -> list[BookRecord]: ...
    def reading(self) -> list[BookRecord]: ...
    def get_book(self, book_id: str) -> BookRecord: ...
    def fetch(self, book_id: str, dest: Path | None = None) -> Path: ...
    def get_progress(self, book_id: str) -> BookProgress: ...
    def put_progress(self, book_id: str, progress: BookProgress) -> None: ...


# ------------------------------------------------------------------ Parsing & spoken matching


def _norm_text(text: str) -> str:
    """As a title is said: "&" is "and", apostrophes and accents are not heard, other marks only part words."""
    said = unicodedata.normalize("NFKD", text.lower().replace("&", " and "))
    said = "".join(c for c in said if not unicodedata.combining(c) and c not in "'\u2019")
    return _NON_ALNUM_RE.sub(" ", said).strip()


def _strip_article(norm: str) -> str:
    return _LEADING_ARTICLE_RE.sub("", norm).strip()


def parse_book_query(query: str) -> tuple[str, str]:
    """Split a spoken query like ``'Harbour Lights by Ada Quillfeather'`` into ``(title, author)``."""
    cleaned = query.strip()
    if not cleaned:
        return "", ""
    if cleaned.lower().startswith("by ") and len(cleaned) > 3:
        return "", cleaned[3:].strip()
    parts = _BY_SPLIT_RE.split(cleaned, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return cleaned, ""


def _score_book(book: BookRecord, title_q: str, author_q: str) -> float:
    raw_nt_q = _norm_text(title_q)
    if raw_nt_q in _ONLY_ARTICLE:
        return 0.0
    nt_q = _strip_article(raw_nt_q)
    na_q = _norm_text(author_q)
    nt_b = _strip_article(_norm_text(book.title))
    na_b = _norm_text(book.author)

    if not nt_q and not na_q:
        return 0.0

    title_score = 0.0
    if nt_q:
        q_tokens = nt_q.split()
        b_tokens = set(nt_b.split())
        if nt_b == nt_q:
            title_score = 1.0
        elif q_tokens and b_tokens and all(t in b_tokens for t in q_tokens):
            # All query words must match whole words in the title (no partial/substring hits).
            if f" {nt_q} " in f" {nt_b} ":
                title_score = 0.72 + 0.18 * (len(nt_q) / max(len(nt_b), 1))
            else:
                title_score = 0.65 * (len(q_tokens) / max(len(b_tokens), 1))
        else:
            return 0.0

    if na_q:
        a_tokens = na_q.split()
        b_a_tokens = set(na_b.split())
        if not a_tokens or not b_a_tokens or not all(t in b_a_tokens for t in a_tokens):
            return 0.0
        author_score = 1.0 if na_b == na_q else (0.85 if f" {na_q} " in f" {na_b} " else 0.70)
        return (title_score * 0.65 + author_score * 0.35) if nt_q else author_score

    return title_score


def match_books(books: list[BookRecord], query: str) -> list[BookRecord]:
    """Match books by spoken title and optional ``'by <author>'``, best matches first.

    Tries the full query as a title first so titles like ``'Stand by Me'`` match,
    requires every query word to appear as a whole word, and returns only exact
    matches when an exact title match exists.
    """
    cleaned = query.strip()
    if not cleaned:
        return []
    title_q, author_q = parse_book_query(cleaned)
    scored: list[tuple[float, bool, float, BookRecord]] = []
    for book in books:
        full_score = _score_book(book, cleaned, "")
        split_score = _score_book(book, title_q, author_q) if (author_q or title_q != cleaned) else 0.0
        s = max(full_score, split_score)
        if s > 0.0:
            nt_full = _strip_article(_norm_text(cleaned))
            nt_t = _strip_article(_norm_text(title_q))
            nt_b = _strip_article(_norm_text(book.title))
            exact = (full_score > 0.0 and nt_b == nt_full) or (split_score > 0.0 and nt_b == nt_t)
            scored.append((s, exact, book.latest_read_at or 0.0, book))
    exact_hits = [item for item in scored if item[1]]
    chosen = exact_hits if exact_hits else scored
    chosen.sort(key=lambda item: (-item[0], -item[2], item[3].title.lower()))
    return [item[3] for item in chosen]


def _parse_timestamp(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        if not math.isfinite(f):
            return None
        # Heuristic: milliseconds since epoch are > 1e12.
        return f / 1000.0 if f > 1e12 else f
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            f = float(raw)
        except ValueError:
            pass
        else:
            if math.isfinite(f):
                return f / 1000.0 if f > 1e12 else f
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt.timestamp()
    return None


def _norm_percentage(value: Any, *, field_name: str) -> float | None:
    """Parse a Booklore 0..100 percentage without guessing 0..1 vs 0..100."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlaceResponseError(f"Booklore field {field_name!r} must be a number in 0..100")
    f = float(value)
    if not math.isfinite(f) or not 0.0 <= f <= 100.0:
        raise PlaceResponseError(f"Booklore field {field_name!r} is outside 0..100")
    return f


def _parse_progress(book_id: str, book_file_id: int | None, obj: dict[str, Any]) -> BookProgress:
    """Parse Booklore's ``Book`` DTO progress fields (unknown fields ignored)."""
    epub_raw = obj.get("epubProgress")
    epub_cfi = ""
    epub_href = ""
    epub_pct: float | None = None
    tts_cfi: str | None = None
    if epub_raw is not None:
        if not isinstance(epub_raw, dict):
            raise PlaceResponseError("book field 'epubProgress' must be a JSON object")
        cfi_val = epub_raw.get("cfi")
        if cfi_val is not None:
            if not isinstance(cfi_val, str):
                raise PlaceResponseError("book field 'epubProgress.cfi' must be a string")
            epub_cfi = cfi_val.strip()
        href_val = epub_raw.get("href")
        if href_val is not None:
            if not isinstance(href_val, str):
                raise PlaceResponseError("book field 'epubProgress.href' must be a string")
            epub_href = href_val.strip()
        epub_pct = _norm_percentage(epub_raw.get("percentage"), field_name="epubProgress.percentage")
        tts_val = epub_raw.get("ttsPositionCfi")
        if tts_val is not None:
            if not isinstance(tts_val, str):
                raise PlaceResponseError("book field 'epubProgress.ttsPositionCfi' must be a string")
            tts_cfi = tts_val.strip() or None

    ko_raw = obj.get("koreaderProgress")
    ko_pct: float | None = None
    if ko_raw is not None:
        if not isinstance(ko_raw, dict):
            raise PlaceResponseError("book field 'koreaderProgress' must be a JSON object")
        ko_pct = _norm_percentage(ko_raw.get("percentage"), field_name="koreaderProgress.percentage")

    last_read_ts = _parse_timestamp(obj.get("lastReadTime"))
    has_web = bool(epub_cfi or epub_pct is not None)
    epub_ts = last_read_ts if has_web else None
    ko_ts = last_read_ts if ko_pct is not None else None
    shared_ts = has_web and ko_pct is not None and last_read_ts is not None

    raw_status = obj.get("readStatus")
    read_status = ""
    if raw_status is not None:
        if not isinstance(raw_status, str):
            raise PlaceResponseError("book field 'readStatus' must be a string")
        read_status = raw_status.strip().upper()
    finished = bool(obj.get("dateFinished")) or read_status == "READ"

    return BookProgress(
        book_id=book_id,
        book_file_id=book_file_id,
        epub_progress=epub_cfi,
        epub_href=epub_href,
        epub_percentage=epub_pct,
        epub_updated_at=epub_ts,
        tts_position_cfi=tts_cfi,
        koreader_percentage=ko_pct,
        koreader_updated_at=ko_ts,
        read_status=read_status,
        finished=finished,
        shared_timestamp=shared_ts,
    )


def _parse_book_record(obj: Any) -> BookRecord:
    """Parse one Booklore ``Book`` DTO from ``GET /api/v1/books`` or ``GET /api/v1/books/{id}``."""
    if not isinstance(obj, dict):
        raise PlaceResponseError("book entry from Booklore is not a JSON object")
    if "id" not in obj or obj["id"] is None or isinstance(obj["id"], bool):
        raise PlaceResponseError("book entry from Booklore is missing required field 'id'")
    book_id = str(obj["id"]).strip()
    if not _SAFE_BOOK_ID_RE.fullmatch(book_id):
        raise PlaceResponseError("book entry from Booklore has an invalid 'id'")

    meta = obj.get("metadata")
    if not isinstance(meta, dict):
        raise PlaceResponseError(f"book {book_id} from Booklore is missing required field 'metadata'")
    raw_title = meta.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise PlaceResponseError(f"book {book_id} from Booklore is missing required field 'metadata.title'")
    title = raw_title.strip()

    raw_authors = meta.get("authors")
    if not isinstance(raw_authors, list) or not all(isinstance(a, str) for a in raw_authors):
        raise PlaceResponseError(f"book {book_id} from Booklore is missing required field 'metadata.authors'")
    authors = tuple(a.strip() for a in raw_authors if a.strip())

    primary = obj.get("primaryFile")
    if not isinstance(primary, dict):
        raise PlaceResponseError(f"book {book_id} from Booklore is missing required field 'primaryFile'")
    pf_id = primary.get("id")
    if isinstance(pf_id, bool) or not isinstance(pf_id, int) or pf_id <= 0:
        raise PlaceResponseError(f"book {book_id} from Booklore is missing required field 'primaryFile.id'")

    formats: list[str] = []
    raw_fmt = primary.get("bookType")
    if isinstance(raw_fmt, str) and raw_fmt.strip():
        formats.append(raw_fmt.strip().lower().lstrip("."))
    if not formats:
        fname = primary.get("fileName")
        if isinstance(fname, str) and "." in fname:
            formats.append(fname.rsplit(".", 1)[1].lower())

    last_read_at = _parse_timestamp(obj.get("lastReadTime"))
    progress = _parse_progress(book_id, pf_id, obj)
    return BookRecord(
        book_id=book_id,
        title=title,
        authors=authors,
        formats=tuple(formats),
        last_read_at=last_read_at,
        progress=progress,
    )


def _check_book_id(book_id: str) -> str:
    clean = str(book_id).strip()
    if not _SAFE_BOOK_ID_RE.fullmatch(clean):
        raise PlaceConfigError("invalid book id")
    return clean


# ------------------------------------------------------------------ Booklore REST client


class BookloreClient:
    """REST client for Booklore's auth, library, content, and progress endpoints."""

    def __init__(
        self,
        server: str,
        user: str,
        password: str,
        *,
        books_prefix: str = "/api/v1/books",
        auth_prefix: str = "/api/v1/auth",
        timeout: float = DEFAULT_TIMEOUT,
        max_book_bytes: int = DEFAULT_MAX_BOOK_BYTES,
        max_list_bytes: int = DEFAULT_MAX_LIST_BYTES,
        transport: Transport | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.server = validate_server_url(server)
        if not user or not password:
            raise PlaceConfigError("Booklore user and password must not be empty")
        if not math.isfinite(timeout) or timeout <= 0:
            raise PlaceConfigError("timeout must be a positive number")
        if max_book_bytes <= 0:
            raise PlaceConfigError("max_book_bytes must be positive")
        if max_list_bytes <= 0:
            raise PlaceConfigError("max_list_bytes must be positive")
        self._user = user
        self._password = password
        self._books_prefix = books_prefix.rstrip("/")
        self._auth_prefix = auth_prefix.rstrip("/")
        self.timeout = float(timeout)
        self.max_book_bytes = int(max_book_bytes)
        self.max_list_bytes = int(max_list_bytes)
        self._transport: Transport = transport or _default_transport
        self._cache_dir = cache_dir
        self._lock = threading.Lock()
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self.last_skipped_books: int = 0
        self.last_list_warnings: tuple[str, ...] = ()

    @classmethod
    def from_env(
        cls,
        server: str,
        *,
        user_env: str = "BOOKLORE_USER",
        password_env: str = "BOOKLORE_PASSWORD",
        books_prefix: str = "/api/v1/books",
        auth_prefix: str = "/api/v1/auth",
        timeout: float = DEFAULT_TIMEOUT,
        max_book_bytes: int = DEFAULT_MAX_BOOK_BYTES,
        max_list_bytes: int = DEFAULT_MAX_LIST_BYTES,
        transport: Transport | None = None,
        cache_dir: Path | None = None,
    ) -> BookloreClient:
        user = os.environ.get(user_env, "")
        password = os.environ.get(password_env, "")
        if not user:
            raise PlaceConfigError(f"environment variable {user_env!r} is not set or empty")
        if not password:
            raise PlaceConfigError(f"environment variable {password_env!r} is not set or empty")
        return cls(
            server,
            user,
            password,
            books_prefix=books_prefix,
            auth_prefix=auth_prefix,
            timeout=timeout,
            max_book_bytes=max_book_bytes,
            max_list_bytes=max_list_bytes,
            transport=transport,
            cache_dir=cache_dir,
        )

    def __repr__(self) -> str:
        return f"BookloreClient(server={self.server!r}, timeout={self.timeout!r})"

    def _raw_send(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: bytes | None = None,
        max_bytes: int = MAX_RESPONSE_BYTES,
    ) -> HttpResponse:
        try:
            if self._transport is _default_transport:
                resp = _default_transport(
                    method, f"{self.server}{path}", headers, body, self.timeout, max_bytes=max_bytes
                )
            else:
                resp = self._transport(method, f"{self.server}{path}", headers, body, self.timeout)
        except PlaceError:
            raise
        except TimeoutError as exc:
            raise PlaceUnreachableError(f"Booklore timed out after {self.timeout:g}s") from exc
        except OSError as exc:
            raise PlaceUnreachableError(f"Booklore is not reachable ({type(exc).__name__})") from exc
        return resp

    def _store_tokens(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise PlaceResponseError("Booklore auth response was not a JSON object")
        access = payload.get("accessToken")
        if not isinstance(access, str) or not access.strip():
            raise PlaceResponseError("Booklore auth response is missing required field 'accessToken'")
        refresh = payload.get("refreshToken")
        if not isinstance(refresh, str) or not refresh.strip():
            raise PlaceResponseError("Booklore auth response is missing required field 'refreshToken'")
        self._access_token = access.strip()
        self._refresh_token = refresh.strip()

    def _login_locked(self) -> None:
        body = json.dumps({"username": self._user, "password": self._password}).encode("utf-8")
        resp = self._raw_send(
            "POST",
            f"{self._auth_prefix}/login",
            headers={"content-type": "application/json", "accept": "application/json"},
            body=body,
        )
        if resp.status in (401, 403):
            raise PlaceAuthError("Booklore login refused: check user and password environment variables")
        if resp.status != 200:
            raise PlaceResponseError(f"Booklore login returned unexpected HTTP {resp.status}")
        self._store_tokens(_parse_json(resp.body, max_bytes=MAX_RESPONSE_BYTES))

    def _refresh_locked(self) -> bool:
        if not self._refresh_token:
            return False
        body = json.dumps({"refreshToken": self._refresh_token}).encode("utf-8")
        resp = self._raw_send(
            "POST",
            f"{self._auth_prefix}/refresh",
            headers={"content-type": "application/json", "accept": "application/json"},
            body=body,
        )
        if resp.status in (401, 403):
            self._refresh_token = None
            return False
        if resp.status != 200:
            return False
        self._store_tokens(_parse_json(resp.body, max_bytes=MAX_RESPONSE_BYTES))
        return True

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        accept: str = "application/json",
        max_bytes: int = MAX_RESPONSE_BYTES,
    ) -> HttpResponse:
        with self._lock:
            if not self._access_token:
                self._login_locked()
            refreshed = False
            relogged = False
            while True:
                token = self._access_token or ""
                headers = {"accept": accept, "authorization": f"Bearer {token}"}
                if body is not None:
                    headers["content-type"] = "application/json"
                resp = self._raw_send(method, path, headers=headers, body=body, max_bytes=max_bytes)
                if len(resp.body) > max_bytes:
                    raise PlaceResponseError("Booklore response exceeded size limit")
                # Booklore may return 401 or 403 for expired/missing tokens.
                if resp.status in (401, 403):
                    if not refreshed:
                        refreshed = True
                        if self._refresh_locked():
                            continue
                    if not relogged:
                        relogged = True
                        self._login_locked()
                        continue
                    raise PlaceAuthError("Booklore rejected the session token after renewal")
                return resp

    def list_books(self) -> list[BookRecord]:
        """Return every valid book known to Booklore; skips individual malformed entries and records warnings."""
        resp = self._request("GET", self._books_prefix, max_bytes=self.max_list_bytes)
        if resp.status != 200:
            raise PlaceResponseError(f"Booklore book list returned unexpected HTTP {resp.status}")
        data = _parse_json(resp.body, max_bytes=self.max_list_bytes)
        if not isinstance(data, list):
            raise PlaceResponseError("Booklore book list response was not a JSON array")
        records: list[BookRecord] = []
        warnings: list[str] = []
        first_err: PlaceResponseError | None = None
        for item in data:
            try:
                records.append(_parse_book_record(item))
            except PlaceResponseError as exc:
                if first_err is None:
                    first_err = exc
                warnings.append(str(exc))
        self.last_skipped_books = len(warnings)
        self.last_list_warnings = tuple(warnings)
        if warnings:
            log.warning("Booklore list skipped %d malformed book record(s)", len(warnings))
        if data and not records and first_err is not None:
            raise first_err
        return records

    def find(self, query: str) -> list[BookRecord]:
        """Find books matching a spoken query (e.g. ``'Harbour Lights by Ada Quillfeather'``)."""
        return match_books(self.list_books(), query)

    def reading(self) -> list[BookRecord]:
        """List books currently being read, newest first (``'my book'`` is index 0)."""
        in_progress = [b for b in self.list_books() if b.progress.has_any and not b.progress.finished]
        in_progress.sort(key=lambda b: (b.latest_read_at is not None, b.latest_read_at or 0.0), reverse=True)
        return in_progress

    def get_book(self, book_id: str) -> BookRecord:
        """Fetch metadata and current reading progress for one book."""
        bid = _check_book_id(book_id)
        resp = self._request("GET", f"{self._books_prefix}/{urllib.parse.quote(bid, safe='')}")
        if resp.status == 404:
            raise PlaceNotFoundError(f"book {bid} not found on Booklore")
        if resp.status != 200:
            raise PlaceResponseError(f"Booklore book fetch returned unexpected HTTP {resp.status}")
        rec = _parse_book_record(_parse_json(resp.body, max_bytes=MAX_RESPONSE_BYTES))
        if rec.book_id != bid:
            raise PlaceResponseError(f"Booklore returned book id {rec.book_id} for requested book {bid}")
        return rec

    def fetch(self, book_id: str, dest: Path | None = None) -> Path:
        """Download the ebook file to ``dest`` (private 0600, atomic write, bounded size)."""
        bid = _check_book_id(book_id)
        target = dest
        expected_ext = ""
        if target is None:
            if self._cache_dir is None:
                raise PlaceConfigError("dest or cache_dir is required to fetch a book file")
            book = self.get_book(bid)
            expected_ext = f".{book.formats[0]}" if book.formats else ".bin"
            target = self._cache_dir / f"{bid}{expected_ext}"
        else:
            expected_ext = target.suffix.lower()
        resp = self._request(
            "GET",
            f"{self._books_prefix}/{urllib.parse.quote(bid, safe='')}/content",
            accept="application/octet-stream",
            max_bytes=self.max_book_bytes,
        )
        if resp.status == 404:
            raise PlaceNotFoundError(f"book {bid} content not found on Booklore")
        if resp.status != 200:
            raise PlaceResponseError(f"Booklore content download returned unexpected HTTP {resp.status}")
        if not resp.body:
            raise PlaceResponseError("Booklore returned an empty book file")
        _validate_book_bytes(resp.body, expected_ext)
        write_private_bytes(target, resp.body, sync=True)
        return target

    def get_progress(self, book_id: str) -> BookProgress:
        """Read current progress for ``book_id`` through the Booklore REST API."""
        return self.get_book(book_id).progress

    def put_progress(self, book_id: str, progress: BookProgress) -> None:
        """Write progress via ``POST /api/v1/books/progress`` using ``fileProgress`` (expects HTTP 204)."""
        bid = _check_book_id(book_id)
        if progress.book_file_id is None or progress.book_file_id <= 0:
            raise PlaceConfigError("bookFileId (primaryFile.id) is required to write Booklore progress")
        if progress.epub_percentage is None or not 0.0 <= progress.epub_percentage <= 100.0:
            raise ValueError("progressPercent (epub_percentage) must be between 0 and 100")
        numeric_id: int | str = int(bid) if bid.isdigit() else bid
        file_progress: dict[str, Any] = {
            "bookFileId": int(progress.book_file_id),
            "positionData": progress.epub_progress,
            "positionHref": progress.epub_href,
            "progressPercent": round(float(progress.epub_percentage), 6),
            "ttsPositionCfi": progress.tts_position_cfi,
        }
        payload: dict[str, Any] = {
            "bookId": numeric_id,
            "fileProgress": file_progress,
        }
        body = json.dumps(payload).encode("utf-8")
        resp = self._request("POST", f"{self._books_prefix}/progress", body=body)
        if resp.status == 404:
            raise PlaceNotFoundError(f"book {bid} not found on Booklore")
        if resp.status != 204:
            raise PlaceResponseError(f"Booklore progress write returned unexpected HTTP {resp.status} (expected 204)")


def _validate_book_bytes(data: bytes, expected_ext: str) -> None:
    """Reject HTML/JSON error pages returned with HTTP 200 before overwriting a cached ebook."""
    head = data[:128]
    stripped = head.lstrip().lower()
    if stripped.startswith((b"<!doctype", b"<html", b"<?xml", b"{", b"[")):
        raise PlaceResponseError("Booklore returned an error page instead of an ebook file")
    is_epub = head.startswith(_ZIP_MAGIC)
    is_mobi = len(head) >= 68 and head[60:68] in _MOBI_MAGICS
    if expected_ext == ".epub" and not is_epub:
        raise PlaceResponseError("Booklore content response is not a valid EPUB archive")
    if expected_ext in (".mobi", ".azw3", ".azw", ".prc") and not is_mobi:
        raise PlaceResponseError("Booklore content response is not a valid MOBI/AZW3 file")


def _parse_json(body: bytes, *, max_bytes: int) -> Any:
    if len(body) > max_bytes:
        raise PlaceResponseError("Booklore response exceeded size limit")
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PlaceResponseError("Booklore returned invalid JSON") from exc


# ------------------------------------------------------------------ Place resolution & safe write-back


def resolve_book_place(
    book_path: str | Path,
    progress: BookProgress,
    *,
    koreader_sync: KoreaderSync | None = None,
    include_skipped: bool = False,
) -> ResolvedPlace:
    """Resolve the newest reading place across Booklore's web reader and KOReader."""
    p = Path(book_path)
    fmt = detect_book_format(p)
    web_res: CfiPlace | None = None
    ko_res: TextPlace | None = None

    if progress.has_web_progress:
        web_res = cfi_to_position(
            p,
            progress.epub_progress,
            progress.epub_percentage,
            include_skipped=include_skipped,
        )

    ko_prog = progress.koreader_progress
    ko_pct = progress.koreader_percentage
    ko_ts = progress.koreader_updated_at
    live_ko_used = False
    if koreader_sync is not None and fmt == "epub":
        try:
            live_ko = koreader_sync.get(p, include_skipped=include_skipped)
        except PlaceNotFoundError:
            live_ko = None
        if live_ko is not None:
            # Booklore's lastReadTime is shared across readers and can be slightly ahead of KOReader's
            # integer-second timestamp; only discard live KOReader when a distinct newer timestamp exists.
            if (
                ko_ts is None
                or progress.shared_timestamp
                or live_ko.timestamp is None
                or live_ko.timestamp >= ko_ts - _TS_TIE_TOLERANCE_S
            ):
                ko_res = live_ko
                ko_ts = live_ko.timestamp
                live_ko_used = True

    if ko_res is None and progress.has_koreader_progress:
        if fmt == "epub":
            raw_ko = xpointer_to_position(
                p, ko_prog, 0.0 if ko_pct is None else ko_pct / 100.0, include_skipped=include_skipped
            )
            ko_res = TextPlace(
                raw_ko.chapter_index, raw_ko.paragraph, raw_ko.char, raw_ko.chapter_char,
                raw_ko.sentence_id, raw_ko.pct, raw_ko.exact, raw_ko.fallback_reason,
                raw_ko.xpointer, "koreader", "", ko_ts,
            )
        else:
            # MOBI books do not use KOReader XPointer syntax; fall back to percentage.
            fb = cfi_to_position(p, "", ko_pct, include_skipped=include_skipped)
            ko_res = TextPlace(
                fb.place.chapter_index, fb.place.paragraph, fb.place.char, fb.place.chapter_char,
                fb.place.sentence_id, fb.place.pct, False, "KOReader percentage fallback for MOBI",
                "", "koreader", "", ko_ts,
            )

    if web_res is None and ko_res is None:
        book = read_book(p, include_skipped=include_skipped)
        first_ch = next((c for c in (book.chapters if include_skipped else book.active_chapters) if c.sentences), None)
        if first_ch is None:
            raise PlaceError("book has no readable text")
        first_sent = first_ch.sentences[0]
        start_place = TextPlace(
            chapter_index=first_ch.index,
            paragraph=first_sent.anchor.paragraph,
            char=first_sent.anchor.char_start,
            sentence_id=first_sent.id,
            pct=0.0,
            exact=True,
        )
        return ResolvedPlace(
            place=start_place,
            source="none",
            match_kind="start",
            reason="book has no saved reading progress",
            has_progress=False,
            book_file_id=progress.book_file_id,
        )

    if web_res is not None and ko_res is None:
        return ResolvedPlace(
            place=web_res.place,
            source="web",
            match_kind=web_res.match_kind,
            reason=web_res.reason,
            web_place=web_res,
            has_progress=True,
            book_file_id=progress.book_file_id,
        )
    if ko_res is not None and web_res is None:
        kind = CfiMatchKind.EXACT if ko_res.exact else CfiMatchKind.PERCENTAGE
        return ResolvedPlace(
            place=ko_res,
            source="koreader",
            match_kind=kind,
            reason=ko_res.fallback_reason,
            koreader_place=ko_res,
            has_progress=True,
            book_file_id=progress.book_file_id,
        )

    assert web_res is not None and ko_res is not None
    web_ts = progress.epub_updated_at
    timestamps_tied = (
        (progress.shared_timestamp and not live_ko_used)
        or (web_ts is None and ko_ts is None)
        or (web_ts is not None and ko_ts is not None and abs(ko_ts - web_ts) < _TS_TIE_TOLERANCE_S)
    )
    if timestamps_tied:
        web_pct = progress.epub_percentage if progress.epub_percentage is not None else web_res.place.pct
        ko_pct_val = ko_res.pct if live_ko_used or ko_pct is None else ko_pct
        if ko_pct_val > web_pct:
            kind = CfiMatchKind.EXACT if ko_res.exact else CfiMatchKind.PERCENTAGE
            label = "timestamps tied (shared lastReadTime); chose further place (KOReader)" if (progress.shared_timestamp and not live_ko_used) else "timestamps tied; chose further place (KOReader)"
            return ResolvedPlace(
                place=ko_res,
                source="koreader",
                match_kind=kind,
                reason=ko_res.fallback_reason or label,
                web_place=web_res,
                koreader_place=ko_res,
                has_progress=True,
                book_file_id=progress.book_file_id,
            )
        label = "timestamps tied (shared lastReadTime); chose further place (web reader)" if (progress.shared_timestamp and not live_ko_used) else "timestamps tied; chose further place (web reader)"
        return ResolvedPlace(
            place=web_res.place,
            source="web",
            match_kind=web_res.match_kind,
            reason=web_res.reason or label,
            web_place=web_res,
            koreader_place=ko_res,
            has_progress=True,
            book_file_id=progress.book_file_id,
        )
    # Distinct timestamps: take whichever is genuinely newer.
    if ko_ts is not None and (web_ts is None or ko_ts > web_ts):
        kind = CfiMatchKind.EXACT if ko_res.exact else CfiMatchKind.PERCENTAGE
        return ResolvedPlace(
            place=ko_res,
            source="koreader",
            match_kind=kind,
            reason=ko_res.fallback_reason or "KOReader place is newer than web reader",
            web_place=web_res,
            koreader_place=ko_res,
            has_progress=True,
            book_file_id=progress.book_file_id,
        )
    return ResolvedPlace(
        place=web_res.place,
        source="web",
        match_kind=web_res.match_kind,
        reason=web_res.reason or "web reader place is newer than KOReader",
        web_place=web_res,
        koreader_place=ko_res,
        has_progress=True,
        book_file_id=progress.book_file_id,
    )


def _server_place_from_progress(
    book_path: str | Path,
    progress: BookProgress,
    *,
    koreader_sync: KoreaderSync | None = None,
    include_skipped: bool = False,
) -> TextPlace | None:
    if progress.has_web_progress:
        cfi_res = cfi_to_position(
            book_path,
            progress.epub_progress,
            progress.epub_percentage,
            include_skipped=include_skipped,
        )
        return cfi_res.place
    if progress.has_koreader_progress or koreader_sync is not None:
        resolved = resolve_book_place(
            book_path,
            progress,
            koreader_sync=koreader_sync,
            include_skipped=include_skipped,
        )
        if resolved.has_progress:
            return resolved.place
    return None


def _verify_readback(
    written_cfi: str,
    written_pct: float,
    readback: BookProgress,
    *,
    expected_file_id: int | None = None,
    pct_tolerance: float = DEFAULT_PCT_TOLERANCE,
) -> tuple[bool, str]:
    if not readback.has_web_progress:
        return False, "read-back returned empty progress"
    if expected_file_id is not None and readback.book_file_id != expected_file_id:
        return False, "read-back bookFileId did not match what was written"
    if readback.epub_progress.strip() != written_cfi.strip():
        return False, "read-back CFI did not match what was written"
    if readback.epub_percentage is None:
        return False, "read-back is missing percentage"
    if abs(readback.epub_percentage - written_pct) > pct_tolerance:
        return False, f"read-back percentage {readback.epub_percentage:.4f} differed from written {written_pct:.4f}"
    return True, ""


def _chapter_href(book_path: str | Path, chapter_index: int, *, include_skipped: bool) -> str:
    try:
        if detect_book_format(book_path) != "epub":
            return ""
        layout = _load_layout(book_path, include_skipped=include_skipped, limits=EpubLimits())
        ch = next((c for c in layout.book.chapters if c.index == chapter_index), None)
        return ch.spine_path if ch is not None else ""
    except (OSError, PlaceError, ValueError):
        return ""


def _past_koreader_pct(
    book_path: str | Path,
    ko_pct: float,
    ours: TextPlace,
    *,
    include_skipped: bool = False,
) -> bool:
    """True once ``ours`` has finished the sentence covering ``ko_pct`` (0..100)."""
    layout = _load_layout(book_path, include_skipped=include_skipped, limits=EpubLimits())
    book = layout.book
    sents = [s for ch in (book.chapters if include_skipped else book.active_chapters) for s in ch.sentences]
    if not sents:
        return False
    idx = next((i for i, s in enumerate(sents) if s.pct_end > ko_pct), None)
    if idx is None:
        last = sents[-1]
        return ours.key >= (last.chapter_index, last.anchor.paragraph, last.anchor.char_end)
    if idx + 1 < len(sents):
        nxt = sents[idx + 1]
        return ours.key >= (nxt.chapter_index, nxt.anchor.paragraph, nxt.anchor.char_start)
    last = sents[-1]
    return ours.key >= (last.chapter_index, last.anchor.paragraph, last.anchor.char_end)


def write_reading_place(
    shelf: Shelf,
    book_id: str,
    book_path: str | Path,
    ours: TextPlace,
    *,
    before: TextPlace | None,
    expected_file_id: int | None = None,
    koreader_sync: KoreaderSync | None = None,
    known_own_cfis: Mapping[str, TextPlace] | None = None,
    on_sending: Callable[[str, float, int | None], None] | None = None,
    allow_koreader_pct_overwrite: float | None = None,
    allow_back: bool = False,
    dry_run: bool = False,
    as_range: bool = False,
    include_skipped: bool = False,
    now_ts: float | None = None,
) -> WriteOutcome:
    """Safely write our reading place back through ``shelf`` (never a DB).

    Always reads before writing, refuses to overwrite if another device moved
    the place meanwhile, refuses to write KF8/AZW3 until skeleton layout is
    implemented, refuses if ``primaryFile.id`` changed, recovers cleanly when a
    prior lost reply actually stored our own CFI, supports ``dry_run``, and
    verifies by reading back after writing.
    """
    if is_kf8_file(book_path):
        return WriteOutcome(
            action=SyncAction.KEEP,
            written=False,
            dry_run=dry_run,
            verified=False,
            cfi="",
            percentage=round(float(ours.pct), 6),
            reason="KF8/AZW3 reading place is not written until skeleton layout is implemented",
            before=before,
            server_now=None,
        )

    server_prog = shelf.get_progress(book_id)
    if expected_file_id is not None and server_prog.book_file_id != expected_file_id:
        return WriteOutcome(
            action=SyncAction.ASK,
            written=False,
            dry_run=dry_run,
            verified=False,
            cfi="",
            percentage=round(float(ours.pct), 6),
            reason=(
                f"book file changed on server (expected {expected_file_id}, "
                f"got {server_prog.book_file_id}); not overwriting"
            ),
            before=before,
            server_now=None,
        )

    server_now = _server_place_from_progress(
        book_path,
        server_prog,
        koreader_sync=koreader_sync,
        include_skipped=include_skipped,
    )
    effective_before = before
    if (
        known_own_cfis
        and server_prog.has_web_progress
        and server_now is not None
        and server_now.exact
        and server_prog.epub_progress.strip() in known_own_cfis
    ):
        # A previous save whose reply was lost or unverified actually landed on the server.
        effective_before = server_now

    if (
        allow_koreader_pct_overwrite is not None
        and effective_before is None
        and not server_prog.has_web_progress
        and server_prog.has_koreader_progress
        and server_prog.koreader_percentage is not None
    ):
        if server_prog.koreader_percentage > allow_koreader_pct_overwrite + DEFAULT_PCT_TOLERANCE:
            action = SyncAction.ASK
        else:
            action = SyncAction.WRITE
    else:
        action = decide(effective_before, server_now, ours, allow_back=allow_back)
    cfi, pct = position_to_cfi(book_path, ours, as_range=as_range, include_skipped=include_skipped)

    if action is SyncAction.ASK:
        return WriteOutcome(
            action=SyncAction.ASK,
            written=False,
            dry_run=dry_run,
            verified=False,
            cfi=cfi,
            percentage=pct,
            reason="another device moved the reading place meanwhile; not overwriting",
            before=effective_before,
            server_now=server_now,
        )
    if action is SyncAction.KEEP:
        return WriteOutcome(
            action=SyncAction.KEEP,
            written=False,
            dry_run=dry_run,
            verified=True,
            cfi=cfi,
            percentage=pct,
            reason="server reading place is already at or ahead of ours",
            before=effective_before,
            server_now=server_now,
        )
    if dry_run:
        return WriteOutcome(
            action=SyncAction.WRITE,
            written=False,
            dry_run=True,
            verified=False,
            cfi=cfi,
            percentage=pct,
            reason=f"dry run: would write {cfi} ({pct:.1f}%)",
            before=effective_before,
            server_now=server_now,
        )

    href = _chapter_href(book_path, ours.chapter_index, include_skipped=include_skipped)
    new_prog = BookProgress(
        book_id=book_id,
        book_file_id=server_prog.book_file_id,
        epub_progress=cfi,
        epub_href=href,
        epub_percentage=pct,
        epub_updated_at=time.time() if now_ts is None else now_ts,
        tts_position_cfi=server_prog.tts_position_cfi,
        koreader_progress=server_prog.koreader_progress,
        koreader_percentage=server_prog.koreader_percentage,
        koreader_updated_at=server_prog.koreader_updated_at,
        koreader_hash=server_prog.koreader_hash,
        read_status=server_prog.read_status,
        finished=server_prog.finished,
    )
    if on_sending is not None:
        on_sending(cfi, pct, server_prog.book_file_id)
    shelf.put_progress(book_id, new_prog)
    readback = shelf.get_progress(book_id)
    verified, mismatch = _verify_readback(cfi, pct, readback, expected_file_id=server_prog.book_file_id)
    return WriteOutcome(
        action=SyncAction.WRITE,
        written=True,
        dry_run=False,
        verified=verified,
        cfi=cfi,
        percentage=pct,
        reason="" if verified else mismatch,
        before=effective_before,
        server_now=server_now,
    )


class ReadingSession:
    """Tracks one active reading session and writes progress at pause, end, and intervals."""

    def __init__(
        self,
        shelf: Shelf,
        book_id: str,
        book_path: str | Path,
        resolved: ResolvedPlace,
        *,
        expected_file_id: int | None = None,
        koreader_sync: KoreaderSync | None = None,
        save_interval_s: float = DEFAULT_SAVE_INTERVAL_S,
        dry_run: bool = False,
        as_range: bool = False,
        started_at: float | None = None,
    ) -> None:
        if save_interval_s <= 0:
            raise ValueError("save_interval_s must be positive")
        if expected_file_id is not None and resolved.book_file_id is not None and expected_file_id != resolved.book_file_id:
            raise PlaceConfigError(
                f"expected_file_id ({expected_file_id}) does not match resolved book_file_id ({resolved.book_file_id})"
            )
        file_id = expected_file_id if expected_file_id is not None else resolved.book_file_id
        if file_id is None or file_id <= 0:
            raise PlaceConfigError("expected_file_id is required for ReadingSession")
        self.shelf = shelf
        self.book_id = book_id
        self.book_path = Path(book_path)
        self.resolved = resolved
        if resolved.web_place is not None:
            self.before: TextPlace | None = resolved.web_place.place
        elif resolved.koreader_place is not None and resolved.koreader_place.exact:
            self.before = resolved.koreader_place
        else:
            self.before = None
        self._koreader_place: TextPlace | None = resolved.koreader_place
        self.expected_file_id: int = file_id
        self.koreader_sync = koreader_sync
        self.save_interval_s = save_interval_s
        self.dry_run = dry_run
        self.as_range = as_range
        self.last_save_at: float | None = started_at
        self.conflict: WriteOutcome | None = None
        self.history: list[WriteOutcome] = []
        self._pending_own_cfis: dict[str, TextPlace] = {}

    def _save(self, place: TextPlace, now: float, *, allow_back: bool = False) -> WriteOutcome:
        if self.conflict is not None:
            return self.conflict

        allow_ko_pct: float | None = None
        if not is_kf8_file(self.book_path) and self._koreader_place is not None:
            ko = self._koreader_place
            if ko.exact:
                if place.key < ko.key:
                    self.last_save_at = now
                    outcome = WriteOutcome(
                        action=SyncAction.KEEP,
                        written=False,
                        dry_run=self.dry_run,
                        verified=False,
                        cfi="",
                        percentage=round(float(place.pct), 6),
                        reason="reading place is still behind KOReader's place; not overwriting",
                        before=self.before,
                        server_now=None,
                    )
                    self.history.append(outcome)
                    return outcome
            else:
                if not _past_koreader_pct(self.book_path, ko.pct, place):
                    self.last_save_at = now
                    outcome = WriteOutcome(
                        action=SyncAction.KEEP,
                        written=False,
                        dry_run=self.dry_run,
                        verified=False,
                        cfi="",
                        percentage=round(float(place.pct), 6),
                        reason="reading place is not yet past KOReader's percentage; not overwriting",
                        before=self.before,
                        server_now=None,
                    )
                    self.history.append(outcome)
                    return outcome
                if self.before is None:
                    allow_ko_pct = ko.pct

        def _record_sending(sent_cfi: str, _sent_pct: float, _file_id: int | None) -> None:
            self._pending_own_cfis[sent_cfi.strip()] = place
            if len(self._pending_own_cfis) > 32:
                oldest = next(iter(self._pending_own_cfis))
                del self._pending_own_cfis[oldest]

        try:
            outcome = write_reading_place(
                self.shelf,
                self.book_id,
                self.book_path,
                place,
                before=self.before,
                expected_file_id=self.expected_file_id,
                koreader_sync=self.koreader_sync,
                known_own_cfis=self._pending_own_cfis,
                on_sending=_record_sending,
                allow_koreader_pct_overwrite=allow_ko_pct,
                allow_back=allow_back,
                dry_run=self.dry_run,
                as_range=self.as_range,
                now_ts=now,
            )
        finally:
            self.last_save_at = now
        self.history.append(outcome)
        if outcome.action is SyncAction.ASK:
            self.conflict = outcome
        elif outcome.written and outcome.verified:
            self.before = TextPlace(
                place.chapter_index, place.paragraph, place.char, place.chapter_char,
                place.sentence_id, outcome.percentage, True, "", outcome.cfi,
            )
            self._pending_own_cfis.pop(outcome.cfi.strip(), None)
        return outcome

    def on_progress(self, place: TextPlace, now: float) -> WriteOutcome | None:
        """Save periodically once ``save_interval_s`` has elapsed since the last save."""
        if self.last_save_at is None:
            self.last_save_at = now
            return None
        if (now - self.last_save_at) < self.save_interval_s:
            return None
        return self._save(place, now)

    def on_pause(self, place: TextPlace, now: float, *, allow_back: bool = False) -> WriteOutcome:
        """Save immediately when reading pauses."""
        return self._save(place, now, allow_back=allow_back)

    def on_end(self, place: TextPlace, now: float, *, allow_back: bool = False) -> WriteOutcome:
        """Save immediately when reading ends."""
        return self._save(place, now, allow_back=allow_back)
