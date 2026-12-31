"""Pure-stdlib reader for unprotected MOBI / KF8 (AZW3) ebooks with DRM refusal.

Follows the documented PalmDB / PalmDOC / MOBI / EXTH / KF8 binary layout:
- Refuses any book whose PalmDOC encryption field is non-zero (never works around DRM).
- Decompresses uncompressed (type 1) and PalmDOC LZ77 (type 2) text records.
- Strips trailing extra-data entries (including multibyte UTF-8 overlap bytes).
- Splits HTML at ``<mbp:pagebreak>`` boundaries and parses each section with
  browser-like HTML rules so element counts match a web reader.
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from onmysayso_books.epub import (
    Book,
    Chapter,
    EpubError,
    EpubLimits,
    Sentence,
    Anchor,
    _ChapterParser,
    _collapse_ws,
    _WORD_RE,
    read_epub,
    split_sentences,
)

_DEFAULT_LIMITS = EpubLimits()
_PDB_HEADER_LEN = 78
_PDB_RECORD_INFO_LEN = 8
_PALMDOC_HEADER_LEN = 16
_MOBI_MAGIC = b"MOBI"
_EXTH_MAGIC = b"EXTH"
_FDST_MAGIC = b"FDST"
_BOOKMOBI_TYPE_CREATOR = b"BOOKMOBI"
_TEXTREAD_TYPE_CREATOR = b"TEXtREAd"
_ZIP_MAGIC = b"PK\x03\x04"
_TOPAZ_MAGIC = b"TPZ"
_KFX_DRMION_MAGICS = (b"\xe0DRMION\xee", b"\xeaDRMION\xee")

_COMP_NONE = 1
_COMP_PALMDOC = 2
_COMP_HUFFCDIC = 17480

_ENC_NONE = 0

_EXTH_AUTHOR = 100
_EXTH_IDENTIFIER = 104
_EXTH_KF8_BOUNDARY = 121
_EXTH_TITLE = 503
_EXTH_LANGUAGE = 524

_PAGEBREAK_RE = re.compile(r"<\s*(?:mbp\s*:\s*)?pagebreak[^>]*>", re.IGNORECASE)
_FILEPOS_RE = re.compile(rb'<[^<>]+filepos=[\'"]?(\d+)[^<>]*>', re.IGNORECASE)
_META_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


class MobiError(EpubError):
    """Raised when a MOBI/AZW3 file is malformed, unsupported, or exceeds limits."""


class MobiDrmError(MobiError):
    """Raised when a MOBI/AZW3 file is DRM-protected."""


@dataclass(frozen=True)
class MobiSection:
    index: int  # 1-based section index
    path: str
    html: str


@dataclass(frozen=True)
class _MobiHeaderInfo:
    compression: int
    text_record_count: int
    encryption_type: int
    encoding: str
    full_name: str
    extra_data_flags: int
    exth_title: str
    exth_authors: tuple[str, ...]
    exth_identifier: str
    exth_language: str
    kf8_boundary: int | None
    fdst_index: int | None
    mobi_version: int = 0

    @property
    def is_kf8(self) -> bool:
        return self.mobi_version >= 8 or self.fdst_index is not None


def _parse_pdb_records(data: bytes, max_records: int) -> tuple[str, bytes, list[tuple[int, int]]]:
    if data.startswith(_TOPAZ_MAGIC):
        raise MobiError("Topaz ebooks are not supported")
    if any(data.startswith(m) for m in _KFX_DRMION_MAGICS):
        raise MobiError("KFX/DRMION ebooks are not supported")
    if len(data) < _PDB_HEADER_LEN:
        raise MobiError("file is too short to be a PalmDB/MOBI ebook")
    raw_name = data[:32].split(b"\x00", 1)[0]
    name = raw_name.decode("latin-1", errors="replace").replace("_", " ").strip()
    type_creator = data[60:68]
    if type_creator not in (_BOOKMOBI_TYPE_CREATOR, _TEXTREAD_TYPE_CREATOR):
        raise MobiError("file is not a MOBI or AZW3 PalmDB ebook")
    num_records = struct.unpack_from(">H", data, 76)[0]
    if num_records == 0:
        raise MobiError("MOBI archive contains no records")
    if num_records > max_records:
        raise MobiError(f"MOBI archive has {num_records} records (limit {max_records})")
    table_end = _PDB_HEADER_LEN + num_records * _PDB_RECORD_INFO_LEN
    if len(data) < table_end:
        raise MobiError("MOBI record table is truncated")

    offsets: list[int] = []
    for i in range(num_records):
        off = struct.unpack_from(">I", data, _PDB_HEADER_LEN + i * _PDB_RECORD_INFO_LEN)[0]
        if off > len(data):
            raise MobiError(f"MOBI record {i} offset is past end of file")
        offsets.append(off)
    if offsets != sorted(offsets):
        raise MobiError("MOBI record offsets are not monotonic")

    records: list[tuple[int, int]] = []
    for i, start in enumerate(offsets):
        end = offsets[i + 1] if i + 1 < len(offsets) else len(data)
        records.append((start, end))
    return name, type_creator, records


def _parse_encoding(code: int) -> str:
    if code == 65001:
        return "utf-8"
    if code == 1252 or code == 0:
        return "cp1252"
    raise MobiError(f"unsupported MOBI text encoding code: {code}")


def _parse_exth(rec: bytes, offset: int, encoding: str) -> tuple[str, list[str], str, str, int | None]:
    if offset + 12 > len(rec) or rec[offset:offset + 4] != _EXTH_MAGIC:
        return "", [], "", "", None
    exth_len, count = struct.unpack_from(">II", rec, offset + 4)
    end = min(len(rec), offset + exth_len)
    pos = offset + 12
    title = ""
    authors: list[str] = []
    identifier = ""
    language = ""
    kf8_boundary: int | None = None
    for _ in range(count):
        if pos + 8 > end:
            break
        rec_type, rec_len = struct.unpack_from(">II", rec, pos)
        if rec_len < 8 or pos + rec_len > end:
            break
        val = rec[pos + 8:pos + rec_len]
        pos += rec_len
        if rec_type == _EXTH_TITLE:
            decoded = val.decode(encoding, errors="replace").strip()
            if decoded:
                title = decoded
        elif rec_type == _EXTH_AUTHOR:
            decoded = val.decode(encoding, errors="replace").strip()
            if decoded:
                authors.append(decoded)
        elif rec_type == _EXTH_IDENTIFIER:
            decoded = val.decode(encoding, errors="replace").strip()
            if decoded and not identifier:
                identifier = decoded
        elif rec_type == _EXTH_LANGUAGE:
            decoded = val.decode(encoding, errors="replace").strip()
            if decoded and not language:
                language = decoded
        elif rec_type == _EXTH_KF8_BOUNDARY and len(val) >= 4:
            kf8_boundary = struct.unpack_from(">I", val, 0)[0]
    return title, authors, identifier, language, kf8_boundary


def _parse_header_record(rec: bytes) -> _MobiHeaderInfo:
    if len(rec) < _PALMDOC_HEADER_LEN:
        raise MobiError("MOBI header record is truncated")
    compression, _unused, _text_len, text_record_count, _rec_size, encryption_type, _unknown = struct.unpack_from(">HHIHHHH", rec, 0)
    if encryption_type != _ENC_NONE:
        raise MobiDrmError(f"book is DRM-protected (encryption type {encryption_type}); refusing to open")
    if compression == _COMP_HUFFCDIC:
        raise MobiError("HUFF/CDIC-compressed MOBI files are not supported")
    if compression not in (_COMP_NONE, _COMP_PALMDOC):
        raise MobiError(f"unsupported MOBI compression type: {compression}")

    encoding = "cp1252"
    full_name = ""
    extra_data_flags = 0
    exth_title = ""
    exth_authors: list[str] = []
    exth_identifier = ""
    exth_language = ""
    kf8_boundary: int | None = None
    fdst_index: int | None = None
    mobi_version = 0

    if len(rec) >= _PALMDOC_HEADER_LEN + 16 and rec[_PALMDOC_HEADER_LEN:_PALMDOC_HEADER_LEN + 4] == _MOBI_MAGIC:
        mobi_off = _PALMDOC_HEADER_LEN
        hdr_len = struct.unpack_from(">I", rec, mobi_off + 4)[0]
        if hdr_len < 16 or mobi_off + hdr_len > len(rec):
            raise MobiError("MOBI header length is invalid")
        enc_code = struct.unpack_from(">I", rec, mobi_off + 12)[0]
        encoding = _parse_encoding(enc_code)
        if hdr_len >= 24:
            mobi_version = struct.unpack_from(">I", rec, mobi_off + 20)[0]

        if hdr_len >= 76:
            fn_off, fn_len = struct.unpack_from(">II", rec, mobi_off + 68)
            if fn_len > 0 and fn_off + fn_len <= len(rec):
                full_name = rec[fn_off:fn_off + fn_len].decode(encoding, errors="replace").strip()

        exth_flags = struct.unpack_from(">I", rec, mobi_off + 112)[0] if hdr_len >= 116 else 0
        if hdr_len >= 228:
            extra_data_flags = struct.unpack_from(">I", rec, mobi_off + 224)[0]
        if hdr_len >= 196 and mobi_version >= 8:  # before version 8 this field is the range of content records
            raw_fdst = struct.unpack_from(">I", rec, mobi_off + 176)[0]
            if raw_fdst != 0xFFFFFFFF and raw_fdst > 0:
                fdst_index = raw_fdst

        if exth_flags & 0x40:
            exth_title, exth_authors, exth_identifier, exth_language, kf8_boundary = _parse_exth(
                rec, mobi_off + hdr_len, encoding
            )

    return _MobiHeaderInfo(
        compression=compression,
        text_record_count=text_record_count,
        encryption_type=encryption_type,
        encoding=encoding,
        full_name=full_name,
        extra_data_flags=extra_data_flags,
        exth_title=exth_title,
        exth_authors=tuple(exth_authors),
        exth_identifier=exth_identifier,
        exth_language=exth_language,
        kf8_boundary=kf8_boundary,
        fdst_index=fdst_index,
        mobi_version=mobi_version,
    )


def _strip_trailing_data(rec: bytes, flags: int) -> bytes:
    """Strip MOBI trailing extra-data entries according to ``extra_data_flags``."""
    if not flags or not rec:
        return rec
    end = len(rec)
    flag_bits = flags >> 1
    while flag_bits:
        if flag_bits & 1:
            size = 0
            shift = 0
            while end > 0:
                b = rec[end - 1]
                end -= 1
                size |= (b & 0x7F) << shift
                shift += 7
                if b & 0x80:
                    break
                if shift > 28:
                    raise MobiError("invalid trailing entry size in MOBI text record")
            if size == 0 or size > end + 1:
                raise MobiError("truncated trailing entry in MOBI text record")
            # size includes the encoded length bytes themselves.
            to_strip = size - (shift // 7)
            if to_strip < 0 or to_strip > end:
                raise MobiError("invalid trailing entry length in MOBI text record")
            end -= to_strip
        flag_bits >>= 1
    if flags & 1:
        if end == 0:
            return b""
        overlap = (rec[end - 1] & 0x03) + 1
        if overlap > end:
            raise MobiError("invalid trailing multibyte overlap in MOBI text record")
        end -= overlap
    return rec[:end]


def decompress_palmdoc(data: bytes, *, max_output_bytes: int) -> bytes:
    """Decompress a PalmDOC LZ77 byte stream into raw bytes."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        i += 1
        if b == 0:
            out.append(0)
        elif 1 <= b <= 8:
            if i + b > n:
                raise MobiError("truncated literal run in PalmDOC stream")
            out.extend(data[i:i + b])
            i += b
        elif b <= 0x7F:
            out.append(b)
        elif b <= 0xBF:
            if i >= n:
                raise MobiError("truncated back-reference in PalmDOC stream")
            b2 = data[i]
            i += 1
            dist = (((b & 0x3F) << 8) | b2) >> 3
            length = (b2 & 0x07) + 3
            if dist == 0 or dist > len(out):
                raise MobiError("invalid back-reference distance in PalmDOC stream")
            for _ in range(length):
                out.append(out[-dist])
        else:
            out.append(0x20)
            out.append(b ^ 0x80)
        if len(out) > max_output_bytes:
            raise MobiError(f"decompressed MOBI text exceeds limit ({max_output_bytes} bytes)")
    return bytes(out)


def _extract_fdst_flow0(data: bytes, records: list[tuple[int, int]], fdst_rec_idx: int, raw_text: bytes) -> bytes:
    if fdst_rec_idx >= len(records):
        return raw_text
    start, end = records[fdst_rec_idx]
    fdst = data[start:end]
    if len(fdst) < 12 or fdst[:4] != _FDST_MAGIC:
        return raw_text
    sec_off, count = struct.unpack_from(">II", fdst, 4)
    if count == 0 or sec_off + 8 > len(fdst):
        return raw_text
    flow_start, flow_end = struct.unpack_from(">II", fdst, sec_off)
    if 0 <= flow_start <= flow_end <= len(raw_text):
        return raw_text[flow_start:flow_end]
    return raw_text


def _split_mobi_sections_bytes(raw_bytes: bytes, encoding: str, *, insert_filepos: bool) -> tuple[MobiSection, ...]:
    """Split raw MOBI bytes at every ``<(mbp:)?pagebreak...>`` like ``foliate-mobi.js``.

    Keeps every section (including the preamble and any blank sections) so
    CFI spine steps ``/6/2``, ``/6/4``, ..., ``/6/2n`` match foliate 1-to-1.
    For MOBI6, inserts ``<a id="fileposN"></a>`` anchors before decoding and
    stripping pagebreak tags, matching ``MOBI6.loadText`` in ``foliate-mobi.js``.
    """
    raw_latin = raw_bytes.decode("latin-1")
    starts = [0] + [m.start() for m in _PAGEBREAK_RE.finditer(raw_latin)]
    filepos_list: list[tuple[int, bytes]] = []
    if insert_filepos:
        seen: set[int] = set()
        for m in _FILEPOS_RE.finditer(raw_bytes):
            fp_bytes = m.group(1)
            fp_num = int(fp_bytes)
            if fp_num not in seen:
                seen.add(fp_num)
                filepos_list.append((fp_num, fp_bytes))
        filepos_list.sort(key=lambda item: item[0])

    sections: list[MobiSection] = []
    for idx, start in enumerate(starts, 1):
        end = starts[idx] if idx < len(starts) else len(raw_bytes)
        chunk = raw_bytes[start:end]
        if filepos_list:
            hits = [(num - start, fp) for num, fp in filepos_list if start <= num < end]
            if hits:
                parts = [chunk[:hits[0][0]]]
                for i, (off, fp) in enumerate(hits):
                    nxt = hits[i + 1][0] if i + 1 < len(hits) else len(chunk)
                    anchor = b'<a id="filepos' + fp + b'"></a>'
                    parts.append(anchor)
                    parts.append(chunk[off:nxt])
                chunk = b"".join(parts)
        text = _PAGEBREAK_RE.sub("", chunk.decode(encoding, errors="replace"))
        sections.append(MobiSection(index=idx, path=f"section-{idx:03d}.html", html=text))
    return tuple(sections)


def _read_mobi_raw(
    path: Path, limits: EpubLimits
) -> tuple[_MobiHeaderInfo, str, tuple[MobiSection, ...], str]:
    size = path.stat().st_size
    if size > limits.max_total_bytes:
        raise MobiError(f"MOBI file exceeds size limit ({size} > {limits.max_total_bytes} bytes)")
    data = path.read_bytes()
    content_id = hashlib.sha256(data).hexdigest()

    pdb_name, _type_creator, records = _parse_pdb_records(data, limits.max_entries)
    s0, e0 = records[0]
    hdr0 = _parse_header_record(data[s0:e0])

    # Combo MOBI+KF8: prefer the KF8 part if boundary points to a valid header record.
    base_idx = 0
    hdr = hdr0
    if hdr0.kf8_boundary is not None and 0 < hdr0.kf8_boundary < len(records):
        ks, ke = records[hdr0.kf8_boundary]
        kf8_hdr = _parse_header_record(data[ks:ke])  # also refuses DRM inside KF8 part!
        base_idx = hdr0.kf8_boundary
        hdr = _MobiHeaderInfo(
            compression=kf8_hdr.compression,
            text_record_count=kf8_hdr.text_record_count,
            encryption_type=kf8_hdr.encryption_type,
            encoding=kf8_hdr.encoding,
            full_name=kf8_hdr.full_name or hdr0.full_name,
            extra_data_flags=kf8_hdr.extra_data_flags,
            exth_title=kf8_hdr.exth_title or hdr0.exth_title,
            exth_authors=kf8_hdr.exth_authors or hdr0.exth_authors,
            exth_identifier=kf8_hdr.exth_identifier or hdr0.exth_identifier,
            exth_language=kf8_hdr.exth_language or hdr0.exth_language,
            kf8_boundary=hdr0.kf8_boundary,
            fdst_index=(base_idx + kf8_hdr.fdst_index) if kf8_hdr.fdst_index is not None else None,
            mobi_version=max(kf8_hdr.mobi_version, 8),
        )

    first_text = base_idx + 1
    last_text = first_text + hdr.text_record_count
    if last_text > len(records):
        raise MobiError("MOBI text record count exceeds archive record count")

    chunks = bytearray()
    for rec_idx in range(first_text, last_text):
        rs, re_end = records[rec_idx]
        raw_rec = _strip_trailing_data(data[rs:re_end], hdr.extra_data_flags)
        if hdr.compression == _COMP_PALMDOC:
            dec = decompress_palmdoc(raw_rec, max_output_bytes=limits.max_total_bytes - len(chunks))
        else:
            dec = raw_rec
            if len(chunks) + len(dec) > limits.max_total_bytes:
                raise MobiError(f"MOBI text exceeds limit ({limits.max_total_bytes} bytes)")
        chunks.extend(dec)

    raw_bytes = bytes(chunks)
    is_kf8 = hdr.is_kf8
    if hdr.fdst_index is not None:
        raw_bytes = _extract_fdst_flow0(data, records, hdr.fdst_index, raw_bytes)

    html = raw_bytes.decode(hdr.encoding, errors="replace")
    sections = _split_mobi_sections_bytes(raw_bytes, hdr.encoding, insert_filepos=not is_kf8)

    title = hdr.exth_title or hdr.full_name
    if not title:
        m = _META_TITLE_RE.search(html[:4096])
        if m:
            title = _collapse_ws(m.group(1))
    title = title or pdb_name or path.stem
    return hdr, title, sections, content_id


def is_kf8_file(path: str | Path, *, limits: EpubLimits = _DEFAULT_LIMITS) -> bool:
    """Return True if ``path`` is a standalone KF8/AZW3 or combo MOBI+KF8 ebook."""
    p = Path(path)
    if detect_book_format(p) != "mobi":
        return False
    size = p.stat().st_size
    if size > limits.max_total_bytes:
        raise MobiError(f"MOBI file exceeds size limit ({size} > {limits.max_total_bytes} bytes)")
    data = p.read_bytes()
    _pdb_name, _tc, records = _parse_pdb_records(data, limits.max_entries)
    s0, e0 = records[0]
    hdr0 = _parse_header_record(data[s0:e0])
    if hdr0.is_kf8:
        return True
    return hdr0.kf8_boundary is not None and 0 < hdr0.kf8_boundary < len(records)


def read_mobi_sections(path: str | Path, *, limits: EpubLimits = _DEFAULT_LIMITS) -> tuple[MobiSection, ...]:
    """Return the unpacked HTML sections of an unprotected MOBI/AZW3 file."""
    _hdr, _title, sections, _cid = _read_mobi_raw(Path(path), limits)
    return sections


def _build_mobi_book(
    hdr: _MobiHeaderInfo,
    title: str,
    sections: tuple[MobiSection, ...],
    content_id: str,
    *,
    limits: EpubLimits = _DEFAULT_LIMITS,
    include_skipped: bool = False,
) -> Book:
    raw_chapters: list[tuple[str, str, str | None, list[tuple[int, int, int, str]], int, tuple[str, ...]]] = []
    for sec in sections:
        parser = _ChapterParser(include_skipped=include_skipped, browser_html=True, limits=limits)
        parser.feed(sec.html)
        parser.close()
        paragraphs = parser.finalize()
        ch_title = (parser.headings[0] if parser.headings else "") or f"Section {sec.index}"
        sent_tuples: list[tuple[int, int, int, str]] = []
        for p_idx, para in enumerate(paragraphs):
            for cs, ce, st in split_sentences(para):
                sent_tuples.append((p_idx, cs, ce, st))
        skip_reason = "empty" if not sent_tuples else None
        raw_chapters.append(
            (sec.path, ch_title, skip_reason, sent_tuples, parser.skipped_inline, tuple(parser.skipped_parts))
        )

    total_chars = sum(
        len(s_text)
        for _p, _t, skip, sents, _sk, _sp in raw_chapters
        if include_skipped or skip is None
        for _pi, _cs, _ce, s_text in sents
    )

    chapters: list[Chapter] = []
    cursor = 0
    for c_idx, (sp_path, c_title, skip_reason, sent_tuples, skipped_inline, skipped_parts) in enumerate(raw_chapters, 1):
        active = include_skipped or skip_reason is None
        sent_objs: list[Sentence] = []
        for s_idx, (p_idx, cs, ce, s_text) in enumerate(sent_tuples, 1):
            if active and total_chars > 0:
                length = len(s_text)
                share = length / total_chars
                pct_start = (cursor / total_chars) * 100.0
                cursor += length
                pct_end = (cursor / total_chars) * 100.0
            else:
                share = 0.0
                pct_start = (cursor / total_chars) * 100.0 if total_chars > 0 else 0.0
                pct_end = pct_start
            sent_objs.append(
                Sentence(
                    id=f"c{c_idx:03d}-s{s_idx:05d}",
                    chapter_index=c_idx,
                    anchor=Anchor(spine_path=sp_path, paragraph=p_idx, char_start=cs, char_end=ce),
                    text=s_text,
                    share=share,
                    pct_start=pct_start,
                    pct_end=pct_end,
                )
            )
        chapters.append(
            Chapter(
                index=c_idx,
                spine_path=sp_path,
                title=c_title,
                linear=True,
                skip_reason=None if include_skipped else skip_reason,
                sentences=tuple(sent_objs),
                skipped_inline=skipped_inline,
                skipped_parts=() if include_skipped else skipped_parts,
            )
        )

    authors = hdr.exth_authors or ("Unknown Author",)
    return Book(
        title=title,
        author=", ".join(authors),
        authors=authors,
        language=hdr.exth_language or "en",
        identifier=hdr.exth_identifier,
        cover=None,
        chapters=tuple(chapters),
        warnings=(),
        content_id=content_id,
    )


def read_mobi(
    path: str | Path, *, limits: EpubLimits = _DEFAULT_LIMITS, include_skipped: bool = False
) -> Book:
    """Read an unprotected MOBI or AZW3 file into a ``Book`` parsed like a browser."""
    hdr, title, sections, content_id = _read_mobi_raw(Path(path), limits)
    return _build_mobi_book(hdr, title, sections, content_id, limits=limits, include_skipped=include_skipped)


def detect_book_format(path: str | Path) -> str:
    """Detect ``'epub'`` or ``'mobi'`` from file magic bytes (falls back to suffix)."""
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(68)
    if head.startswith(_TOPAZ_MAGIC):
        raise MobiError("Topaz ebooks are not supported")
    if any(head.startswith(m) for m in _KFX_DRMION_MAGICS):
        raise MobiError("KFX/DRMION ebooks are not supported")
    if head.startswith(_ZIP_MAGIC):
        return "epub"
    if len(head) >= 68 and head[60:68] in (_BOOKMOBI_TYPE_CREATOR, _TEXTREAD_TYPE_CREATOR):
        return "mobi"
    ext = p.suffix.lower()
    if ext == ".epub":
        return "epub"
    if ext in (".mobi", ".azw3", ".azw", ".prc"):
        return "mobi"
    raise EpubError(f"unsupported ebook format: {p.name}")


def read_book(
    path: str | Path, *, limits: EpubLimits = _DEFAULT_LIMITS, include_skipped: bool = False
) -> Book:
    """Read an EPUB or unprotected MOBI/AZW3 book into a ``Book``."""
    fmt = detect_book_format(path)
    if fmt == "epub":
        return read_epub(path, limits=limits, include_skipped=include_skipped)
    return read_mobi(path, limits=limits, include_skipped=include_skipped)


def mobi_word_count(book: Book) -> int:
    """Return total active word count (convenience helper)."""
    return sum(len(_WORD_RE.findall(s.text)) for ch in book.active_chapters for s in ch.sentences)
