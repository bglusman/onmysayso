"""Reading place sync over KOReader's protocol, EPUB XPointer mapping, and write-back decision rule."""

from __future__ import annotations

import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import time
import urllib.parse
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from onmysayso_books.epub import (
    Book,
    Chapter,
    EpubLimits,
    Sentence,
    _ChapterParser,
    _DomElem,
    _DomText,
    _local_name,
    _read_spine_context,
    read_epub,
)
from onmysayso_books.where import INEXACT_REWIND_SENTENCES, pick_place_index

KOREADER_ACCEPT = "application/vnd.koreader.v1+json"
DEFAULT_TIMEOUT = 10.0
MAX_RESPONSE_BYTES = 1_000_000

_DEFAULT_LIMITS = EpubLimits()
_PARTIAL_MD5_BLOCK = 1024
_PARTIAL_MD5_OFFSETS = (0, *(1024 * (4 ** i) for i in range(11)))
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_STEP_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.:-]*)(?:\[(\d+)\])?$")
_TEXT_RE = re.compile(r"^text\(\)(?:\[(\d+)\])?(?:\.(\d+))?$")
_ELEM_OFF_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.:-]*)(?:\[(\d+)\])?\.(\d+)$")


class PlaceError(RuntimeError):
    """Base error for reading-place sync and XPointer resolution."""


class PlaceConfigError(PlaceError): ...
class PlaceAuthError(PlaceError): ...
class PlaceNotFoundError(PlaceError): ...
class PlaceUnreachableError(PlaceError): ...
class PlaceResponseError(PlaceError): ...


class SyncAction(StrEnum):
    WRITE = "write"
    KEEP = "keep"
    ASK = "ask"


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes


Transport = Callable[[str, str, dict[str, str], bytes | None, float], HttpResponse]


@dataclass(frozen=True)
class RemoteProgress:
    document: str
    progress: str
    percentage: float
    device: str = ""
    device_id: str = ""
    timestamp: float | None = None


@dataclass(frozen=True)
class TextPlace:
    """A position in an EPUB in the same chapter/paragraph/character units that ``where`` uses."""

    chapter_index: int
    paragraph: int
    char: int
    chapter_char: int = 0
    sentence_id: str = ""
    pct: float = 0.0
    exact: bool = True
    fallback_reason: str = ""
    xpointer: str = ""
    device: str = ""
    device_id: str = ""
    timestamp: float | None = None

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.chapter_index, self.paragraph, self.char)


@runtime_checkable
class ReadingPlace(Protocol):
    def check(self) -> None: ...
    def get(self, book: str | Path) -> TextPlace: ...
    def put(self, book: str | Path, position: TextPlace) -> RemoteProgress: ...


def partial_md5(path: str | Path) -> str:
    """Compute KOReader's partial MD5 over 1024-byte blocks at 0 and 1024 * 4^i (i = 0..10)."""
    h = hashlib.md5(usedforsecurity=False)
    with open(Path(path), "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        for offset in _PARTIAL_MD5_OFFSETS:
            if offset >= size:
                break
            fh.seek(offset)
            chunk = fh.read(_PARTIAL_MD5_BLOCK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_private_or_localhost(host: str) -> bool:
    h = host.rstrip(".").lower()
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_unspecified or ip.is_multicast:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT)


def validate_server_url(url: str) -> str:
    """Validate a sync server base URL: ``http://`` only for localhost or a private IP, else ``https://``."""
    raw = url.strip()
    if not raw or not raw.isascii() or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise PlaceConfigError("invalid sync server URL: pass an http:// or https:// base URL")
    u = urllib.parse.urlsplit(raw)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise PlaceConfigError("invalid sync server URL: pass an http:// or https:// URL with a host")
    if u.username is not None or u.password is not None:
        raise PlaceConfigError("do not put credentials in the sync server URL; pass --user and --password-env")
    if u.query or u.fragment:
        raise PlaceConfigError("sync server base URL must not contain a query string or fragment")
    try:
        _ = u.port
    except ValueError as exc:
        raise PlaceConfigError("invalid port in sync server URL") from exc
    if u.scheme == "http" and not _is_private_or_localhost(u.hostname):
        raise PlaceConfigError("http:// is only allowed for localhost or a private IP address; use https://")
    return raw.rstrip("/")


def _check_header_value(value: str, label: str) -> None:
    if not value or not value.isascii() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise PlaceConfigError(f"{label} contains characters that cannot be sent in an HTTP header")


class _DeadlineRawStream(io.RawIOBase):
    """Socket stream wrapper that enforces a single overall deadline across every recv call."""

    def __init__(self, sock: Any, deadline: float) -> None:
        self._sock = sock
        self._raw = sock.makefile("rb", buffering=0)  # holds the connection open after ``http.client`` has let go of the socket
        self._deadline = deadline

    def close(self) -> None:
        self._raw.close()
        super().close()

    def readable(self) -> bool:
        return True

    def _set_rem(self) -> None:
        rem = self._deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("request deadline exceeded")
        self._sock.settimeout(rem)

    def readinto(self, b: Any) -> int:
        self._set_rem()
        return self._raw.readinto(b)


class _DeadlineSocketProxy:
    def __init__(self, sock: Any, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline

    def makefile(self, mode: str = "r", buffering: int | None = None, **_kw: Any) -> Any:
        raw = _DeadlineRawStream(self._sock, self._deadline)
        return io.BufferedReader(raw, buffer_size=buffering if buffering and buffering > 0 else io.DEFAULT_BUFFER_SIZE)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


def _body_shorter_than_content_length(method: str, resp: Any, data: bytes) -> bool:
    if method.upper() == "HEAD" or resp.status in (204, 304) or 100 <= resp.status < 200:
        return False
    remaining = getattr(resp, "length", None)
    if isinstance(remaining, int) and remaining > 0:
        return True
    getheader = getattr(resp, "getheader", None)
    if getheader is None:
        return False
    te = getheader("Transfer-Encoding") or ""
    if "chunked" in te.lower():
        return False
    raw_cl = getheader("Content-Length")
    if raw_cl is not None and raw_cl.strip().isdigit() and len(data) < int(raw_cl.strip()):
        return True
    return False


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    *,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> HttpResponse:
    u = urllib.parse.urlsplit(url)
    assert u.hostname is not None
    target = (u.path or "/") + (f"?{u.query}" if u.query else "")
    deadline = time.monotonic() + timeout

    def _remaining() -> float:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("request deadline exceeded")
        return rem

    for k, v in headers.items():
        _check_header_value(v, k)
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(u.hostname, u.port, timeout=timeout, context=ssl.create_default_context())
        if u.scheme == "https"
        else http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    )
    if hasattr(conn, "response_class"):
        orig_cls = conn.response_class

        def _deadline_resp(sock: Any, *args: Any, **kwargs: Any) -> Any:
            return orig_cls(_DeadlineSocketProxy(sock, deadline), *args, **kwargs)  # type: ignore[arg-type]

        conn.response_class = _deadline_resp  # type: ignore[assignment]
    try:
        try:
            conn.request(method, target, body=body, headers=headers)
        except (ValueError, UnicodeEncodeError) as exc:
            raise PlaceConfigError("invalid HTTP header value") from exc
        rem = _remaining()
        sock = getattr(conn, "sock", None)
        if sock is not None:
            sock.settimeout(rem)
        resp = conn.getresponse()
        read1 = getattr(resp, "read1", None)
        if read1 is not None:
            buf = bytearray()
            while len(buf) <= max_bytes:
                rem = _remaining()
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    sock.settimeout(rem)
                chunk = read1(min(65536, max_bytes + 1 - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)
            data = bytes(buf)
        else:
            _remaining()
            data = resp.read(max_bytes + 1)
            _remaining()
        if len(data) > max_bytes:
            raise PlaceResponseError("sync server response was too large; check the server URL")
        if _body_shorter_than_content_length(method, resp, data):
            raise PlaceResponseError("sync server response was incomplete (shorter than Content-Length)")
        return HttpResponse(status=resp.status, body=data)
    except PlaceError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        raise PlaceUnreachableError(f"sync server timed out after {timeout:g}s: check that the server is running") from exc
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        raise PlaceUnreachableError(
            f"sync server is not reachable ({type(exc).__name__}): check the server URL and network"
        ) from exc
    finally:
        conn.close()


def _finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise PlaceResponseError(f"sync server response has an invalid {label}")
    return float(val)


def _parse_json_body(body: bytes, *, require_object: bool = False, allow_empty: bool = False) -> Any:
    if allow_empty and not body.strip():
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PlaceResponseError(
            "sync server answer not understood: check that the URL points to a KOReader sync endpoint"
        ) from exc
    if require_object and not isinstance(payload, dict):
        raise PlaceResponseError(
            "sync server answer not understood (expected a JSON object): check that the URL points to a KOReader sync endpoint"
        )
    return payload


def _parse_remote_progress(body: bytes, fallback_document: str) -> RemoteProgress:
    payload = _parse_json_body(body, require_object=True)
    if not payload or (payload.get("percentage") is None and not payload.get("progress")):  # never read: empty fields
        raise PlaceNotFoundError("book is not known on the sync server: both sides must have the exact same EPUB file")
    pct = _finite_float(payload.get("percentage"), "percentage (expected 0..1)")
    if not 0.0 <= pct <= 1.0:
        raise PlaceResponseError("sync server returned a percentage outside 0..1")
    prog = "" if payload.get("progress") is None else payload.get("progress")
    dev, dev_id = payload.get("device") or "", payload.get("device_id") or ""
    if not isinstance(prog, str) or not isinstance(dev, str) or not isinstance(dev_id, str):
        raise PlaceResponseError("sync server returned non-string progress or device metadata")
    doc = payload.get("document")
    doc_id = doc if isinstance(doc, str) and doc else fallback_document
    ts = None if payload.get("timestamp") is None else _finite_float(payload.get("timestamp"), "timestamp")
    return RemoteProgress(document=doc_id, progress=prog, percentage=pct, device=dev, device_id=dev_id, timestamp=ts)


class KoreaderSync:
    """KOReader sync protocol client (works with KOReader sync server and Booklore ``/api/koreader``)."""

    def __init__(
        self,
        server: str,
        user: str,
        password: str,
        *,
        device: str = "onmysayso-books",
        device_id: str = "onmysayso-books",
        timeout: float = DEFAULT_TIMEOUT,
        transport: Transport | None = None,
    ) -> None:
        self.server = validate_server_url(server)
        _check_header_value(user, "sync username")
        if not password:
            raise PlaceConfigError("sync password must not be empty")
        if not math.isfinite(timeout) or timeout <= 0:
            raise PlaceConfigError("timeout must be a positive number")
        self.user = user
        self._auth_key = hashlib.md5(password.encode("utf-8"), usedforsecurity=False).hexdigest()
        self.device = device or "onmysayso-books"
        self.device_id = device_id or "onmysayso-books"
        self.timeout = float(timeout)
        self._transport: Transport = transport or _default_transport

    def __repr__(self) -> str:
        return f"KoreaderSync(server={self.server!r}, user={self.user!r}, device={self.device!r}, timeout={self.timeout!r})"

    def _send(self, method: str, path: str, body: bytes | None = None) -> HttpResponse:
        _check_header_value(self.user, "sync username")
        _check_header_value(self._auth_key, "sync auth key")
        hdrs = {"accept": KOREADER_ACCEPT, "x-auth-user": self.user, "x-auth-key": self._auth_key}
        if body is not None:
            hdrs["content-type"] = "application/json"
        try:
            return self._transport(method, f"{self.server}{path}", hdrs, body, self.timeout)
        except PlaceError:
            raise
        except (TimeoutError, socket.timeout) as exc:
            raise PlaceUnreachableError(
                f"sync server timed out after {self.timeout:g}s: check that the server is running"
            ) from exc
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise PlaceUnreachableError(
                f"sync server is not reachable ({type(exc).__name__}): check the server URL and network"
            ) from exc

    def _expect(self, resp: HttpResponse, ok: tuple[int, ...], *, not_found_404: bool = False) -> None:
        if resp.status in ok:
            return
        if resp.status in (401, 403):
            raise PlaceAuthError("wrong login for sync server: check --user and the password environment variable")
        if not_found_404 and resp.status == 404:
            raise PlaceNotFoundError("book is not known on the sync server: both sides must have the exact same EPUB file")
        raise PlaceResponseError(
            f"sync server returned unexpected HTTP {resp.status}: check that the URL points to a KOReader sync endpoint"
        )

    def check(self) -> None:
        """Verify login against ``GET {base}/users/auth``."""
        resp = self._send("GET", "/users/auth")
        self._expect(resp, (200,))
        _parse_json_body(resp.body, require_object=True)

    def get_raw(self, document: str) -> RemoteProgress:
        """Fetch raw KOReader progress for a ``document`` partial MD5."""
        if not _DOC_ID_RE.fullmatch(document):
            raise PlaceConfigError("invalid document identifier")
        resp = self._send("GET", f"/syncs/progress/{document}")
        self._expect(resp, (200,), not_found_404=True)
        return _parse_remote_progress(resp.body, document)

    def put_raw(self, document: str, progress: str, percentage: float) -> RemoteProgress:
        """Upload raw KOReader progress for a ``document`` partial MD5."""
        if not _DOC_ID_RE.fullmatch(document):
            raise PlaceConfigError("invalid document identifier")
        if not math.isfinite(percentage) or not 0.0 <= percentage <= 1.0:
            raise ValueError("percentage must be between 0 and 1")
        body = json.dumps({
            "document": document,
            "progress": progress,
            "percentage": percentage,
            "device": self.device,
            "device_id": self.device_id,
        }, ensure_ascii=False).encode("utf-8")
        resp = self._send("PUT", "/syncs/progress", body=body)
        self._expect(resp, (200, 202))
        _parse_json_body(resp.body, allow_empty=True)
        return RemoteProgress(document, progress, percentage, self.device, self.device_id)

    def get(self, book: str | Path, *, include_skipped: bool = False, limits: EpubLimits = _DEFAULT_LIMITS) -> TextPlace:
        """Fetch this book's reading place and map its XPointer (or percentage) onto the EPUB."""
        remote = self.get_raw(partial_md5(book))
        p = xpointer_to_position(book, remote.progress, remote.percentage, include_skipped=include_skipped, limits=limits)
        return TextPlace(
            p.chapter_index, p.paragraph, p.char, p.chapter_char, p.sentence_id, p.pct, p.exact, p.fallback_reason,
            p.xpointer or remote.progress, remote.device, remote.device_id, remote.timestamp,
        )

    def put(self, book: str | Path, position: TextPlace, *, include_skipped: bool = False, limits: EpubLimits = _DEFAULT_LIMITS) -> RemoteProgress:
        """Convert ``position`` to a KOReader XPointer + percentage and write it to the sync server."""
        xpointer, pct = position_to_xpointer(book, position, include_skipped=include_skipped, limits=limits)
        return self.put_raw(partial_md5(book), xpointer, pct)


# ------------------------------------------------------------------ DOM & XPointer mapping


def _index_chapter_html(
    html: str,
    *,
    skip_ids: dict[str, str] | None = None,
    include_skipped: bool = False,
) -> _ChapterParser:
    parser = _ChapterParser(record_positions=True, skip_ids=skip_ids, include_skipped=include_skipped)
    parser.feed(html)
    parser.close()
    parser.finalize()
    return parser


def _parse_xpointer(progress: str) -> tuple[int, tuple[tuple[str, int], ...], int | None, int] | None:
    s = progress.strip()
    if not s.startswith("/"):
        return None
    parts = s.split("/")[1:]
    if len(parts) < 2 or parts[0] != "body":
        return None
    fm = (_ELEM_OFF_RE.fullmatch(parts[1]) if len(parts) == 2 else None) or _STEP_RE.fullmatch(parts[1])
    if not fm or fm.group(1) != "DocFragment":
        return None
    spine_idx = int(fm.group(2)) if fm.group(2) is not None else 1
    if spine_idx < 1:
        return None
    char_offset = int(fm.group(3)) if fm.re is _ELEM_OFF_RE else 0
    tail = parts[2:]
    text_index: int | None = None
    if tail and (tm := _TEXT_RE.fullmatch(tail[-1])):
        text_index = int(tm.group(1)) if tm.group(1) is not None else 1
        char_offset = int(tm.group(2)) if tm.group(2) is not None else 0
        if text_index < 1:
            return None
        tail = tail[:-1]
    steps: list[tuple[str, int]] = []
    for idx, seg in enumerate(tail):
        if idx == len(tail) - 1 and text_index is None and (em := _ELEM_OFF_RE.fullmatch(seg)):
            pos = int(em.group(2)) if em.group(2) is not None else 1
            if pos < 1:
                return None
            steps.append((_local_name(em.group(1)), pos))
            char_offset = int(em.group(3))
        elif sm := _STEP_RE.fullmatch(seg):
            pos = int(sm.group(2)) if sm.group(2) is not None else 1
            if pos < 1:
                return None
            steps.append((_local_name(sm.group(1)), pos))
        else:
            return None
    return spine_idx, tuple(steps), text_index, char_offset


_WHITESPACE = " \r\n\t"
_BLOCK_TAGS = frozenset(
    "address article aside blockquote body caption center dd dir div dl dt fieldset figcaption figure footer h1 h2 h3 h4 h5 h6 "
    "header hr li main menu nav ol p pre section table tbody td tfoot th thead tr ul".split())


def _kept_texts(elem: _DomElem) -> list[_DomText]:
    """The text nodes of ``elem`` that ``text()[n]`` counts in KOReader's engine (crengine), which drops some that are only
    white space: a block element's first child (``ldomElementWriter::onText``), and, beside block elements, any that does not
    stand between two pieces of inline content (``removeStandaloneWhitespaceTextChildrenInMixedContent``). None in ``pre``."""
    def blank(node: _DomElem | _DomText) -> bool:
        return isinstance(node, _DomText) and not node.text.strip(_WHITESPACE)

    def inline(node: _DomElem | _DomText) -> bool:
        return isinstance(node, _DomText) or node.tag not in _BLOCK_TAGS

    up: _DomElem | None = elem
    while up is not None and up.tag != "pre":
        up = up.parent
    children = elem.children
    if up is not None:
        return [c for c in children if isinstance(c, _DomText)]
    if elem.tag in _BLOCK_TAGS:
        first = next((i for i, c in enumerate(children) if not blank(c)), len(children))
        children = children[first:]
    mixed = any(not inline(c) for c in children)
    solid = [i for i, c in enumerate(children) if not blank(c)]
    kept = []
    for i, child in enumerate(children):
        if not isinstance(child, _DomText):
            continue
        if mixed and blank(child):
            before = max((j for j in solid if j < i), default=None)
            after = min((j for j in solid if j > i), default=None)
            if before is None or after is None or not (inline(children[before]) and inline(children[after])):
                continue
        kept.append(child)
    return kept


def _locate_dom_element(body: _DomElem, steps: tuple[tuple[str, int], ...]) -> _DomElem | None:
    if not steps:
        return body
    if steps[0] != ("body", 1):
        return None
    cur = body
    for tag, idx in steps[1:]:
        matches = [c for c in cur.children if isinstance(c, _DomElem) and c.tag == tag]
        if idx > len(matches):
            return None
        cur = matches[idx - 1]
    return cur


def _format_xpointer(spine_index: int, body: _DomElem, node: _DomText, raw_offset: int) -> str:
    parts: list[str] = []
    cur: _DomElem | None = node.parent
    while cur is not None:
        if cur is body:
            parts.append("body")
            break
        parts.append(cur.tag if cur.sibling_index == 1 else f"{cur.tag}[{cur.sibling_index}]")
        cur = cur.parent
    parts.reverse()
    index = next((n for n, t in enumerate(_kept_texts(node.parent), 1) if t is node), node.text_index)
    text_seg = "text()" if index == 1 else f"text()[{index}]"
    return f"/body/DocFragment[{spine_index}]/{'/'.join(parts)}/{text_seg}.{raw_offset}"


def _sentence_for_pos(chapter: Chapter, paragraph: int, char: int) -> Sentence | None:
    if not chapter.sentences:
        return None
    for sent in chapter.sentences:
        if sent.anchor.paragraph == paragraph and sent.anchor.char_start <= char < sent.anchor.char_end:
            return sent
    for sent in chapter.sentences:
        if (sent.anchor.paragraph, sent.anchor.char_end) > (paragraph, char):
            return sent
    return chapter.sentences[-1]


def _pct_for_pos(chapter: Chapter, paragraph: int, char: int) -> float:
    sent = _sentence_for_pos(chapter, paragraph, char)
    if sent is None:
        return 0.0
    if sent.anchor.paragraph == paragraph and sent.anchor.char_end > sent.anchor.char_start:
        frac = max(0.0, min(1.0, (char - sent.anchor.char_start) / (sent.anchor.char_end - sent.anchor.char_start)))
        return sent.pct_start + frac * (sent.pct_end - sent.pct_start)
    return sent.pct_start


def _chapter_char(ch_map: _ChapterParser | None, paragraph: int, char: int) -> int:
    if ch_map is None or not ch_map.para_offsets:
        return char
    return ch_map.para_offsets[max(0, min(paragraph, len(ch_map.para_offsets) - 1))] + char


def _place_from_sentence(
    sent: Sentence,
    spine_docs: list[tuple[int, str | None, str | None]],
    *,
    exact: bool,
    pct: float | None = None,
    fallback_reason: str = "",
    xpointer: str = "",
    skip_ids_by_path: dict[str, dict[str, str]] | None = None,
    include_skipped: bool = False,
) -> TextPlace:
    html = next((h for _, p, h in spine_docs if p == sent.anchor.spine_path), None)
    skip_ids = (skip_ids_by_path or {}).get(sent.anchor.spine_path)
    ch_map = _index_chapter_html(html, skip_ids=skip_ids, include_skipped=include_skipped) if html is not None else None
    return TextPlace(
        chapter_index=sent.chapter_index,
        paragraph=sent.anchor.paragraph,
        char=sent.anchor.char_start,
        chapter_char=_chapter_char(ch_map, sent.anchor.paragraph, sent.anchor.char_start),
        sentence_id=sent.id,
        pct=round(sent.pct_start if pct is None else pct, 4),
        exact=exact,
        fallback_reason=fallback_reason,
        xpointer=xpointer,
    )


def _fallback_by_percentage(
    book: Book,
    spine_docs: list[tuple[int, str | None, str | None]],
    percentage: float,
    *,
    include_skipped: bool,
    reason: str,
    skip_ids_by_path: dict[str, dict[str, str]] | None = None,
) -> TextPlace:
    pct100 = max(0.0, min(100.0, percentage * 100.0))
    sents = [s for ch in (book.chapters if include_skipped else book.active_chapters) for s in ch.sentences]
    if not sents:
        raise PlaceError("book has no readable text")
    chosen = next((s for s in sents if s.pct_end >= pct100), sents[-1])
    return _place_from_sentence(
        chosen,
        spine_docs,
        exact=False,
        pct=pct100,
        fallback_reason=reason,
        skip_ids_by_path=skip_ids_by_path,
        include_skipped=include_skipped,
    )


def _next_spoken_after(
    book: Book,
    spine_docs: list[tuple[int, str | None, str | None]],
    after_spine_idx: int,
    *,
    exact: bool = True,
    fallback_reason: str = "",
    xpointer: str = "",
    skip_ids_by_path: dict[str, dict[str, str]] | None = None,
    include_skipped: bool = False,
) -> TextPlace:
    by_path = {ch.spine_path: ch for ch in book.chapters}
    for s_idx, s_path, _ in spine_docs:
        if s_idx > after_spine_idx and s_path is not None:
            ch = by_path.get(s_path)
            if ch is not None and not ch.skipped and ch.sentences:
                return _place_from_sentence(
                    ch.sentences[0],
                    spine_docs,
                    exact=exact,
                    fallback_reason=fallback_reason,
                    xpointer=xpointer,
                    skip_ids_by_path=skip_ids_by_path,
                    include_skipped=include_skipped,
                )
    last_ch = next((ch for ch in reversed(book.chapters) if not ch.skipped and ch.sentences), None)
    if last_ch is None:
        raise PlaceError("book has no readable text")
    return _place_from_sentence(
        last_ch.sentences[-1],
        spine_docs,
        exact=exact,
        fallback_reason=fallback_reason,
        xpointer=xpointer,
        skip_ids_by_path=skip_ids_by_path,
        include_skipped=include_skipped,
    )


def xpointer_to_position(
    epub_path: str | Path,
    progress: str,
    percentage: float,
    *,
    include_skipped: bool = False,
    limits: EpubLimits = _DEFAULT_LIMITS,
) -> TextPlace:
    """Map a KOReader XPointer onto our EPUB text position; fall back to ``percentage`` when it does not fit."""
    book = read_epub(epub_path, limits=limits, include_skipped=include_skipped)
    spine_docs, skip_ids_by_path = _read_spine_context(epub_path, limits=limits)

    def _fb(reason: str) -> TextPlace:
        return _fallback_by_percentage(
            book,
            spine_docs,
            percentage,
            include_skipped=include_skipped,
            reason=reason,
            skip_ids_by_path=skip_ids_by_path,
        )

    clean = progress.strip()
    if not clean:
        return _fb("missing xpointer")
    parsed = _parse_xpointer(clean)
    if parsed is None:
        return _fb("unrecognized xpointer format")
    spine_idx, elem_steps, text_index, char_offset = parsed
    if spine_idx > len(spine_docs):
        return _fb(f"spine document {spine_idx} out of range")
    if text_index is None and char_offset > 0:
        return _fb("non-zero offset on element pointer")

    _, spine_path, html = spine_docs[spine_idx - 1]
    if html is None or spine_path is None:
        if elem_steps or text_index is not None:
            return _fb(f"spine document {spine_idx} is not XHTML")
        return _next_spoken_after(
            book,
            spine_docs,
            spine_idx,
            exact=True,
            xpointer=clean,
            skip_ids_by_path=skip_ids_by_path,
            include_skipped=include_skipped,
        )

    ch_map = _index_chapter_html(
        html,
        skip_ids=skip_ids_by_path.get(spine_path),
        include_skipped=include_skipped,
    )
    elem = _locate_dom_element(ch_map.body, elem_steps)
    if elem is None:
        return _fb("element path not found in chapter")

    target_text: _DomText | None = None
    if text_index is not None:
        text_children = _kept_texts(elem)
        if text_index > len(text_children):
            return _fb("text node index out of range")
        if char_offset > len(text_children[text_index - 1].text):
            return _fb("character offset out of range")
        target_text = text_children[text_index - 1]

    chapter = next((ch for ch in book.chapters if ch.spine_path == spine_path), None)
    if chapter is None or chapter.skipped or not chapter.sentences:
        is_image_page = chapter is not None and chapter.skip_reason == "empty" and elem.tag == "img"
        reason = "" if is_image_page else (
            f"position is in skipped {chapter.skip_reason}"
            if (chapter is not None and chapter.skip_reason)
            else "position is in skipped section"
        )
        return _next_spoken_after(
            book,
            spine_docs,
            spine_idx,
            exact=is_image_page,
            fallback_reason=reason,
            xpointer=clean,
            skip_ids_by_path=skip_ids_by_path,
            include_skipped=include_skipped,
        )

    pos: tuple[int, int] | None = None
    in_skipped_text = False
    if target_text is not None:
        mapped = ch_map.text_to_pos.get(id(target_text))
        if mapped is not None:
            if char_offset < len(mapped):
                pos = mapped[char_offset]
            else:
                p_idx, last_k = mapped[-1]
                pos = (p_idx, last_k + 1) if last_k + 1 < len(ch_map.paragraphs[p_idx]) else (p_idx, last_k)
        else:
            in_skipped_text = True
            slot = bisect_right(ch_map.spoken_orders, target_text.doc_order)
            if slot < len(ch_map.spoken_positions):
                pos = ch_map.spoken_positions[slot]
    else:
        if id(elem) in ch_map.skipped_elems:
            in_skipped_text = True
        slot = bisect_right(ch_map.spoken_orders, elem.doc_order - 1)
        if slot < len(ch_map.spoken_positions):
            pos = ch_map.spoken_positions[slot]

    if pos is None:
        return _next_spoken_after(
            book,
            spine_docs,
            spine_idx,
            exact=not in_skipped_text,
            fallback_reason="position is in skipped text" if in_skipped_text else "",
            xpointer=clean,
            skip_ids_by_path=skip_ids_by_path,
            include_skipped=include_skipped,
        )

    p_idx, char_off = pos
    sent = _sentence_for_pos(chapter, p_idx, char_off)
    return TextPlace(
        chapter_index=chapter.index,
        paragraph=p_idx,
        char=char_off,
        chapter_char=_chapter_char(ch_map, p_idx, char_off),
        sentence_id=sent.id if sent is not None else "",
        pct=round(_pct_for_pos(chapter, p_idx, char_off), 4),
        exact=not in_skipped_text,
        fallback_reason="position is in skipped text" if in_skipped_text else "",
        xpointer=clean,
    )


def position_to_xpointer(
    epub_path: str | Path,
    position: TextPlace,
    *,
    include_skipped: bool = False,
    limits: EpubLimits = _DEFAULT_LIMITS,
) -> tuple[str, float]:
    """Map our ``TextPlace`` back to a KOReader ``(xpointer, percentage_0_to_1)`` pair."""
    book = read_epub(epub_path, limits=limits, include_skipped=include_skipped)
    chapter = next((c for c in book.chapters if c.index == position.chapter_index), None)
    if chapter is None:
        raise PlaceError(f"chapter {position.chapter_index} not found in EPUB")
    spine_docs, skip_ids_by_path = _read_spine_context(epub_path, limits=limits)
    match = next(((idx, html) for idx, sp, html in spine_docs if sp == chapter.spine_path and html is not None), None)
    if match is None:
        raise PlaceError(f"chapter {position.chapter_index} has no XHTML spine document")
    spine_idx, html = match
    ch_map = _index_chapter_html(
        html,
        skip_ids=skip_ids_by_path.get(chapter.spine_path),
        include_skipped=include_skipped,
    )
    if not 0 <= position.paragraph < len(ch_map.paragraphs):
        raise PlaceError(f"paragraph {position.paragraph} out of range for chapter {position.chapter_index}")
    para = ch_map.paragraphs[position.paragraph]
    if not 0 <= position.char < len(para):
        raise PlaceError(f"char {position.char} out of range for chapter {position.chapter_index} paragraph {position.paragraph}")

    srcs = ch_map.para_sources[position.paragraph]
    src = srcs[position.char]
    if src is not None:
        node, raw_off = src
    elif prev_src := next((srcs[i] for i in range(position.char - 1, -1, -1) if srcs[i] is not None), None):
        node, raw_off = prev_src[0], prev_src[1] + 1
    elif next_src := next((srcs[i] for i in range(position.char + 1, len(srcs)) if srcs[i] is not None), None):
        node, raw_off = next_src
    else:
        raise PlaceError("paragraph has no mappable text nodes")

    xp = _format_xpointer(spine_idx, ch_map.body, node, raw_off)
    pct = max(0.0, min(1.0, _pct_for_pos(chapter, position.paragraph, position.char) / 100.0))
    return xp, round(pct, 6)


# ------------------------------------------------------------------ Write-back decision & start sentence


def decide(
    before: TextPlace | None,
    server_now: TextPlace | None,
    ours: TextPlace,
    *,
    allow_back: bool = False,
) -> SyncAction:
    """Decide whether to write our reading place back, keep the server's, or ask the person."""
    server_moved = (before is None) != (server_now is None) or (
        before is not None
        and server_now is not None
        and (
            before.key != server_now.key
            or (
                not server_now.exact
                and (
                    before.pct != server_now.pct
                    or (bool(before.xpointer) and bool(server_now.xpointer) and before.xpointer != server_now.xpointer)
                )
            )
        )
    )
    if server_moved:
        return SyncAction.KEEP if (server_now is not None and server_now.exact and server_now.key == ours.key) else SyncAction.ASK
    if server_now is None:
        return SyncAction.WRITE
    if not server_now.exact:
        return SyncAction.WRITE if allow_back else SyncAction.ASK
    if ours.key > server_now.key:
        return SyncAction.WRITE
    if ours.key == server_now.key:
        return SyncAction.KEEP
    return SyncAction.WRITE if allow_back else SyncAction.KEEP


def choose_start_sentence(
    book: Book,
    place: TextPlace,
    *,
    include_skipped: bool = False,
    inexact_rewind: int = INEXACT_REWIND_SENTENCES,
) -> tuple[Sentence, int]:
    """Choose ``(start_sentence, rewound_sentences)`` for ``make`` via the shared rewind rule."""
    sents = [s for ch in (book.chapters if include_skipped else book.active_chapters) for s in ch.sentences]
    if not sents:
        raise PlaceError("book has no readable text")
    rows = [(s.id, s.chapter_index, s.anchor.paragraph, s.anchor.char_end, s.pct_end) for s in sents]
    idx, rewound = pick_place_index(rows, place, inexact_rewind=inexact_rewind)
    return sents[idx], rewound


def start_sentence_for_place(
    book: Book,
    place: TextPlace,
    *,
    include_skipped: bool = False,
    inexact_rewind: int = INEXACT_REWIND_SENTENCES,
) -> Sentence:
    """Choose the starting sentence for ``make``: the exact sentence when exact, or a few earlier when approximate."""
    return choose_start_sentence(book, place, include_skipped=include_skipped, inexact_rewind=inexact_rewind)[0]


def place_to_dict(place: TextPlace) -> dict[str, Any]:
    return asdict(place)


def place_from_dict(data: dict[str, Any]) -> TextPlace:
    try:
        return TextPlace(
            chapter_index=int(data["chapter_index"]),
            paragraph=int(data["paragraph"]),
            char=int(data["char"]),
            chapter_char=int(data.get("chapter_char", 0)),
            sentence_id=str(data.get("sentence_id", "")),
            pct=float(data.get("pct", 0.0)),
            exact=bool(data.get("exact", True)),
            fallback_reason=str(data.get("fallback_reason", "")),
            xpointer=str(data.get("xpointer", "")),
            device=str(data.get("device", "")),
            device_id=str(data.get("device_id", "")),
            timestamp=float(data["timestamp"]) if data.get("timestamp") is not None else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PlaceError(f"invalid reading place JSON: {exc}") from exc
