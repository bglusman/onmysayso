"""Fake Booklore REST server (in-memory transport) and synthetic MOBI/AZW3 builders for tests.

Uses invented book titles and authors only, except the prompt's single query example.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from onmysayso_books.place import HttpResponse


def compress_palmdoc(raw: bytes) -> bytes:
    """Minimal valid PalmDOC LZ77 encoder exercising literals, space+char, and back-references."""
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        # Try a simple back-reference of length 3..10 within the last 1024 bytes.
        best_len = 0
        best_dist = 0
        window_start = max(0, i - 1024)
        max_len = min(10, n - i)
        if max_len >= 3:
            target = raw[i:i + 3]
            pos = raw.rfind(target, window_start, i)
            if pos != -1:
                dist = i - pos
                length = 3
                while length < max_len and raw[pos + length] == raw[i + length]:
                    length += 1
                best_len = length
                best_dist = dist
        if best_len >= 3:
            code = 0x8000 | (best_dist << 3) | (best_len - 3)
            out.append((code >> 8) & 0xFF)
            out.append(code & 0xFF)
            i += best_len
            continue
        b = raw[i]
        if b == 0x20 and i + 1 < n and 0x40 <= raw[i + 1] <= 0x7F:
            out.append(raw[i + 1] ^ 0x80)
            i += 2
        elif 0x09 <= b <= 0x7F:
            out.append(b)
            i += 1
        elif b == 0:
            out.append(0)
            i += 1
        else:
            out.append(1)
            out.append(b)
            i += 1
    return bytes(out)


def _build_exth(entries: list[tuple[int, bytes]]) -> bytes:
    body = bytearray()
    for rec_type, val in entries:
        body.extend(struct.pack(">II", rec_type, 8 + len(val)))
        body.extend(val)
    total_len = 12 + len(body)
    return b"EXTH" + struct.pack(">II", total_len, len(entries)) + bytes(body)


def _build_header_rec(
    *,
    compression: int,
    text_length: int,
    text_record_count: int,
    encryption_type: int,
    encoding_code: int,
    title: str,
    authors: tuple[str, ...],
    language: str,
    identifier: str,
    kf8_boundary: int | None = None,
    extra_data_flags: int = 0,
    fdst_index: int | None = None,
    mobi_version: int = 6,
) -> bytes:
    enc = "utf-8" if encoding_code == 65001 else "cp1252"
    exth_entries: list[tuple[int, bytes]] = []
    if title:
        exth_entries.append((503, title.encode(enc)))
    for a in authors:
        exth_entries.append((100, a.encode(enc)))
    if identifier:
        exth_entries.append((104, identifier.encode(enc)))
    if language:
        exth_entries.append((524, language.encode(enc)))
    if kf8_boundary is not None:
        exth_entries.append((121, struct.pack(">I", kf8_boundary)))

    exth = _build_exth(exth_entries) if exth_entries else b""
    mobi_hdr_len = 232
    rec = bytearray(_16 := struct.pack(">HHIHHHH", compression, 0, text_length, text_record_count, 4096, encryption_type, 0))
    mobi = bytearray(mobi_hdr_len)
    mobi[0:4] = b"MOBI"
    struct.pack_into(">I", mobi, 4, mobi_hdr_len)
    struct.pack_into(">I", mobi, 8, 2)  # mobi type = book
    struct.pack_into(">I", mobi, 12, encoding_code)
    struct.pack_into(">I", mobi, 20, mobi_version)
    full_name_bytes = title.encode(enc)
    full_name_off = 16 + mobi_hdr_len + len(exth)
    struct.pack_into(">II", mobi, 68, full_name_off, len(full_name_bytes))
    struct.pack_into(">I", mobi, 112, 0x40 if exth else 0)
    if fdst_index is not None:
        struct.pack_into(">I", mobi, 176, fdst_index)
    else:
        struct.pack_into(">I", mobi, 176, 0xFFFFFFFF)
    struct.pack_into(">I", mobi, 224, extra_data_flags)
    rec.extend(mobi)
    rec.extend(exth)
    rec.extend(full_name_bytes)
    return bytes(rec)


def _pack_pdb(name: str, type_creator: bytes, records: list[bytes]) -> bytes:
    header = bytearray(78)
    raw_name = name.encode("latin-1", errors="replace")[:31]
    header[:len(raw_name)] = raw_name
    header[60:68] = type_creator
    struct.pack_into(">H", header, 76, len(records))
    offset = 78 + len(records) * 8
    table = bytearray()
    for idx, rec in enumerate(records):
        table.extend(struct.pack(">IB3s", offset, 0, idx.to_bytes(3, "big")))
        offset += len(rec)
    return bytes(header) + bytes(table) + b"".join(records)


def make_mobi(
    path: Path,
    html: str,
    *,
    title: str = "The Copper Compass",
    authors: tuple[str, ...] = ("M. Meridian",),
    language: str = "en",
    identifier: str = "mobi-001",
    compressed: bool = True,
    compression_override: int | None = None,
    encryption_type: int = 0,
    encoding_code: int = 65001,
    chunk_size: int = 512,
    extra_data_flags: int = 0,
    kf8_encryption_type: int | None = None,
    kf8_html: str | None = None,
    include_fdst: bool = False,
) -> Path:
    """Write a synthetic PalmDB/MOBI (or combo MOBI+KF8) ebook to ``path``."""
    enc = "utf-8" if encoding_code == 65001 else "cp1252"
    raw = html.encode(enc)
    raw_chunks = [raw[i:i + chunk_size] for i in range(0, len(raw), chunk_size)] or [b""]

    compression = compression_override if compression_override is not None else (2 if compressed else 1)
    text_recs: list[bytes] = []
    for chunk in raw_chunks:
        payload = compress_palmdoc(chunk) if compression == 2 else chunk
        if extra_data_flags & 1:
            # Append 2 trailing multibyte overlap bytes (last byte & 3 == 1 -> strip 2 bytes).
            payload += b"\xC3\x01"
        text_recs.append(payload)

    records: list[bytes] = []
    kf8_boundary: int | None = None
    if kf8_html is not None or kf8_encryption_type is not None:
        kf8_boundary = 1 + len(text_recs)

    hdr0 = _build_header_rec(
        compression=compression,
        text_length=len(raw),
        text_record_count=len(text_recs),
        encryption_type=encryption_type,
        encoding_code=encoding_code,
        title=title,
        authors=authors,
        language=language,
        identifier=identifier,
        kf8_boundary=kf8_boundary,
        extra_data_flags=extra_data_flags,
    )
    records.append(hdr0)
    records.extend(text_recs)

    if kf8_boundary is not None:
        k_raw = (kf8_html if kf8_html is not None else html).encode(enc)
        k_payload = compress_palmdoc(k_raw) if compression == 2 else k_raw
        if include_fdst:
            # Append a second flow (CSS) after HTML so FDST flow 0 slicing is exercised.
            css = b"body { color: black; }"
            k_full = k_raw + css
            k_payload = compress_palmdoc(k_full) if compression == 2 else k_full
            fdst_rec = b"FDST" + struct.pack(">IIIIII", 12, 2, 0, len(k_raw), len(k_raw), len(k_full))
            fdst_rel_idx = 2  # relative to kf8_boundary
        else:
            k_full = k_raw
            fdst_rec = b""
            fdst_rel_idx = None
        kf8_hdr = _build_header_rec(
            compression=compression,
            text_length=len(k_full),
            text_record_count=1,
            encryption_type=0 if kf8_encryption_type is None else kf8_encryption_type,
            encoding_code=encoding_code,
            title=title,
            authors=authors,
            language=language,
            identifier=identifier,
            fdst_index=fdst_rel_idx,
            mobi_version=8,
        )
        records.append(kf8_hdr)
        records.append(k_payload)
        if fdst_rec:
            records.append(fdst_rec)

    path.write_bytes(_pack_pdb(title, b"BOOKMOBI", records))
    return path


class FakeBooklore:
    """In-memory Booklore REST API simulator with realistic quirks for tests."""

    def __init__(
        self,
        *,
        user: str = "reader",
        password: str = "test-shelf-pass",
        expired_status: int = 401,
        require_token_403: bool = True,
    ) -> None:
        self.user = user
        self.password = password
        self.expired_status = expired_status
        self.require_token_403 = require_token_403

        self.books: dict[str, dict[str, Any]] = {}
        self.files: dict[str, bytes] = {}
        self.requests: list[tuple[str, str, dict[str, str], bytes | None]] = []

        self._token_seq = 0
        self.valid_access_tokens: set[str] = set()
        self.valid_refresh_tokens: set[str] = set()
        self.fail_next_write_mode: str = ""  # "", "drop", "alter_cfi", "alter_pct"
        self.on_before_write: Any = None  # optional callable() simulating another device moving progress
        self.on_before_read: Any = None

    def add_book(self, book_id: str, data: dict[str, Any], content: bytes = b"") -> None:
        entry = dict(data)
        entry.setdefault("id", int(book_id) if book_id.isdigit() else book_id)
        self.books[str(book_id)] = entry
        if content:
            self.files[str(book_id)] = content

    def expire_all_access_tokens(self) -> None:
        self.valid_access_tokens.clear()

    def expire_all_refresh_tokens(self) -> None:
        self.valid_refresh_tokens.clear()

    def move_progress_externally(
        self, book_id: str, *, cfi: str, percentage: float, href: str = "", last_read_time: str = "2026-12-30T22:59:00Z"
    ) -> None:
        row = self.books[str(book_id)]
        row["epubProgress"] = {"cfi": cfi, "href": href, "percentage": percentage, "ttsPositionCfi": None}
        row["lastReadTime"] = last_read_time
        row["readStatus"] = "READING"

    def _issue_tokens(self) -> dict[str, str]:
        self._token_seq += 1
        access = f"fake-access-{self._token_seq}"
        refresh = f"fake-refresh-{self._token_seq}"
        self.valid_access_tokens.add(access)
        self.valid_refresh_tokens.add(refresh)
        return {"accessToken": access, "refreshToken": refresh, "isDefaultPassword": "false"}

    def _json(self, status: int, payload: Any) -> HttpResponse:
        return HttpResponse(status, json.dumps(payload).encode("utf-8"))

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, _timeout: float
    ) -> HttpResponse:
        path = url.split("://", 1)[1].split("/", 1)[1]
        path = "/" + path
        self.requests.append((method, path, dict(headers), body))

        if method == "POST" and path == "/api/v1/auth/login":
            data = json.loads((body or b"{}").decode("utf-8"))
            if data.get("username") != self.user or data.get("password") != self.password:
                return self._json(401, {"message": "Invalid credentials"})
            return self._json(200, self._issue_tokens())

        if method == "POST" and path == "/api/v1/auth/refresh":
            data = json.loads((body or b"{}").decode("utf-8"))
            rt = data.get("refreshToken", "")
            if rt not in self.valid_refresh_tokens:
                return self._json(401, {"message": "Refresh token expired"})
            self.valid_refresh_tokens.discard(rt)
            return self._json(200, self._issue_tokens())

        # Odd side #1: Booklore returns 403 when no token is provided.
        auth = headers.get("authorization", "")
        if not auth.startswith("Bearer ") or not auth[7:].strip():
            return self._json(403 if self.require_token_403 else 401, {"message": "Forbidden"})
        token = auth[7:].strip()
        if token not in self.valid_access_tokens:
            return self._json(self.expired_status, {"message": "Token expired"})

        if method == "GET" and path == "/api/v1/books":
            return self._json(200, list(self.books.values()))

        if method == "POST" and path == "/api/v1/books/progress":
            if self.on_before_write is not None:
                cb = self.on_before_write
                self.on_before_write = None
                cb()
            payload = json.loads((body or b"{}").decode("utf-8"))
            if "epubProgress" in payload:
                return self._json(400, {"message": "deprecated epubProgress field rejected"})
            bid = str(payload.get("bookId", ""))
            if bid not in self.books:
                return self._json(404, {"message": "Book not found"})
            fp = payload.get("fileProgress")
            if not isinstance(fp, dict):
                return self._json(400, {"message": "fileProgress is required"})
            pf = self.books[bid].get("primaryFile") or {}
            if fp.get("bookFileId") is None or fp.get("bookFileId") != pf.get("id"):
                return self._json(400, {"message": "fileProgress.bookFileId mismatch"})
            pct = fp.get("progressPercent")
            if not isinstance(pct, (int, float)) or isinstance(pct, bool) or not 0.0 <= float(pct) <= 100.0:
                return self._json(400, {"message": "fileProgress.progressPercent must be in 0..100"})
            mode = self.fail_next_write_mode
            self.fail_next_write_mode = ""
            if mode == "drop":
                return HttpResponse(204, b"")
            cfi = str(fp.get("positionData") or "")
            href = str(fp.get("positionHref") or "")
            tts_cfi = fp.get("ttsPositionCfi")
            if mode == "alter_cfi":
                cfi = "epubcfi(/6/2!/4/2/1:0)"
            elif mode == "alter_pct":
                pct = max(0.0, min(100.0, float(pct) + 25.0))
            self.books[bid]["epubProgress"] = {
                "cfi": cfi,
                "href": href,
                "percentage": float(pct),
                "ttsPositionCfi": tts_cfi,
            }
            self.books[bid]["lastReadTime"] = "2026-12-30T23:00:00Z"
            self.books[bid]["readStatus"] = "READ" if float(pct) >= 100.0 else "READING"
            return HttpResponse(204, b"")

        if method == "GET" and path.startswith("/api/v1/books/"):
            rest = path[len("/api/v1/books/"):]
            if rest.endswith("/content"):
                bid = rest[:-len("/content")]
                if bid not in self.files:
                    return self._json(404, {"message": "Content not found"})
                return HttpResponse(200, self.files[bid])
            bid = rest
            if self.on_before_read is not None:
                cb = self.on_before_read
                self.on_before_read = None
                cb()
            if bid not in self.books:
                return self._json(404, {"message": "Book not found"})
            return self._json(200, self.books[bid])

        return self._json(404, {"message": "Unknown route"})
