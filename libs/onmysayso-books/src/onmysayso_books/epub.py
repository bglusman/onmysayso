"""Stdlib-only EPUB 2/3 reader with zip-bomb/path/XML hardening and prose-aware sentence splitting."""

from __future__ import annotations

import hashlib
import lzma
import posixpath
import re
import struct
import urllib.parse
import zipfile
import zlib
from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from xml.parsers import expat

DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_ENTRIES = 5000
DEFAULT_MAX_COMPRESSION_RATIO = 100.0
DEFAULT_RATIO_MIN_BYTES = 64 * 1024
DEFAULT_MAX_XML_DEPTH = 200
DEFAULT_MAX_XML_NODES = 200_000
DEFAULT_MAX_HTML_DEPTH = 8192
DEFAULT_MAX_HTML_NODES = 200_000
DEFAULT_MAX_AFE_LENGTH = 64
DEFAULT_MAX_COVER_BYTES = 8 * 1024 * 1024

_FONT_OBFUSCATION_ALGORITHMS = frozenset({
    "http://www.idpf.org/2008/embedding",
    "http://ns.adobe.com/pdf/enc#RC",
})
_FONT_MEDIA_TYPES = frozenset({
    "font/ttf", "font/otf", "font/woff", "font/woff2",
    "application/x-font-ttf", "application/x-font-truetype", "application/x-font-opentype",
    "application/font-woff", "application/font-woff2", "application/vnd.ms-opentype",
})

_READ_CHUNK = 64 * 1024
_SYMLINK_MODE = 0o120000
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_ENTITY_DECL_RE = re.compile(r"<!\s*ENTITY\b", re.IGNORECASE)
_DOCTYPE_SUBSET_RE = re.compile(r"<!\s*DOCTYPE\b[^>]*\[", re.IGNORECASE | re.DOTALL)
_XML_ENC_RE = re.compile(rb'encoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']', re.IGNORECASE)
_BARE_AMP_RE = re.compile(rb"&(?!(?:[A-Za-z][A-Za-z0-9]*|#\d+|#x[0-9A-Fa-f]+);)")

_XHTML_MEDIA_TYPES = frozenset({"application/xhtml+xml", "text/html", "application/xml", "text/xml"})
_IMAGE_MEDIA_TYPES = frozenset({"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"})

_SKIP_SECTION_TOKENS: dict[str, str] = {
    "copyright-page": "copyright",
    "colophon": "copyright",
    "doc-colophon": "copyright",
    "toc": "contents",
    "doc-toc": "contents",
    "loi": "contents",
    "lot": "contents",
    "landmarks": "landmarks",
    "page-list": "page list",
    "doc-pagelist": "page list",
    "notes": "notes",
    "endnotes": "notes",
    "footnotes": "notes",
    "rearnotes": "notes",
    "doc-endnotes": "notes",
    "index": "index",
    "doc-index": "index",
    "cover": "cover",
    "doc-cover": "cover",
}
_LINK_SKIP_REASONS = frozenset({"contents", "landmarks", "page list"})
_COVER_MAX_WORDS = 200
_PG_LICENSE_RE = re.compile(r"^(?:the )?(?:full )?project gutenberg(?:\u2122|\(tm\)|-tm)? license$", re.I)

_SKIP_INLINE_EPUB_TYPES = frozenset({"pagebreak", "noteref", "footnote", "rearnote", "endnote"})
_SKIP_INLINE_ROLES = frozenset({"doc-pagebreak", "doc-noteref", "doc-footnote", "doc-endnote"})
_SKIP_INLINE_CLASSES = frozenset({
    "pagebreak", "page-num", "pagenum", "page-number", "pagenumber",
    "footnote", "endnote", "noteref", "fnref", "footnote-ref", "footnote-marker", "endnote-ref",
})
_ALWAYS_SKIP_TAGS = frozenset({"head", "script", "style", "title"})
_BLOCK_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre",
    "dt", "dd", "figcaption", "tr", "div", "section", "article", "aside", "header", "footer", "nav",
})
_HEADING_TAGS = frozenset({"h1", "h2", "h3"})
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
_HTML5_VOID_TAGS = _VOID_TAGS | frozenset({"basefont", "bgsound", "frame", "keygen"})
_HTML5_HEAD_TAGS = frozenset({"base", "basefont", "bgsound", "link", "meta", "noframes", "script", "style", "template", "title"})
_HTML5_FORMATTING_TAGS = frozenset({"a", "b", "big", "code", "em", "font", "i", "nobr", "s", "small", "strike", "strong", "tt", "u"})
_HTML5_AFE_MARKERS = frozenset({"applet", "caption", "marquee", "object", "table", "td", "template", "th"})
_HTML5_BODY_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_HTML5_SCOPE_TAGS = frozenset({"applet", "caption", "html", "marquee", "object", "table", "td", "template", "th"})
_HTML5_BUTTON_SCOPE = _HTML5_SCOPE_TAGS | frozenset({"button"})
_HTML5_LIST_SCOPE = _HTML5_SCOPE_TAGS | frozenset({"ol", "ul"})
_HTML5_SPECIAL_END_STOP = frozenset({
    "address", "applet", "area", "article", "aside", "base", "basefont", "bgsound", "blockquote", "body",
    "br", "button", "caption", "center", "col", "colgroup", "dd", "details", "dir", "div", "dl", "dt",
    "embed", "fieldset", "figcaption", "figure", "footer", "form", "frame", "frameset", "h1", "h2", "h3",
    "h4", "h5", "h6", "head", "header", "hgroup", "hr", "html", "iframe", "img", "input", "keygen",
    "li", "link", "listing", "main", "marquee", "menu", "meta", "nav", "noembed", "noframes", "noscript",
    "object", "ol", "p", "param", "plaintext", "pre", "script", "search", "section", "select", "source",
    "style", "summary", "table", "tbody", "td", "template", "textarea", "tfoot", "th", "thead", "title",
    "tr", "track", "ul", "wbr", "xmp",
})
_P_CLOSERS = frozenset({
    "address", "article", "aside", "blockquote", "dd", "details", "dialog", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "hgroup", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "ul",
})
_HTML5_P_CLOSERS = _P_CLOSERS | frozenset({"center", "dir", "listing", "menu", "plaintext", "search", "summary", "xmp"})
_HTML5_TABLE_ROW_PARENTS = frozenset({"table", "tbody", "thead", "tfoot"})
_HTML5_RAW_HEAD_CONTENT = frozenset({"title", "style", "script", "noframes", "template"})
_HTML5_PRE_STRIP_NEWLINE = frozenset({"pre", "listing", "textarea"})
_HTML5_SCOPE_END_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "button", "center", "dd", "details", "dialog",
    "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "header",
    "hgroup", "listing", "main", "menu", "nav", "ol", "pre", "search", "section", "summary", "ul",
})
_HTML5_INLINE_RECONSTRUCT = frozenset({"br", "img", "input", "embed", "span", "sub", "sup", "abbr", "cite", "dfn", "kbd", "mark", "q", "samp", "time", "var", "wbr", "ins", "del", "ruby", "rt", "rp", "bdi", "bdo", "data", "label", "output", "progress", "meter"})
_FOOTNOTE_SUP_RE = re.compile(r"^[\s\[\]()*†‡§¶#\d]+$|^[ivxlcdm]+$", re.I)
_SPACED_ELLIPSIS_RE = re.compile(r"\.\s+\.\s+\.")
_SPACED_ELLIPSIS_FULL_RE = re.compile(r"\.(?:\s+\.){2,}")
_WORD_PREFIX_RE = re.compile(r"[A-Za-z]+")

_STRONG_ABBREVS = frozenset({
    "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "jr", "st", "rev", "fr",
    "gen", "col", "maj", "capt", "lt", "sgt", "cpl", "pvt", "adm",
    "gov", "sen", "rep", "pres", "hon", "esq", "no", "vol", "ch", "fig",
    "p", "pp", "ed", "eds", "trans", "dept", "univ", "sec", "approx", "est",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "ave", "blvd", "rd", "ln", "ct", "ft", "yd", "mi", "lb", "lbs", "oz", "kg", "km", "cm", "mm",
    "hr", "hrs", "min", "vs", "v", "cf", "al", "inc", "ltd", "co", "corp",
})
_SOFT_ABBREVS = frozenset({"etc", "e.g", "i.e", "a.m", "p.m", "ph.d", "m.d", "b.a", "m.a", "ll.d", "d.d.s"})
_GEO_DOTTED = frozenset({"u.s", "u.k", "u.n", "n.y", "d.c"})
_SENTENCE_STARTERS = frozenset({"the", "he", "she", "it", "we", "they", "but", "and", "however", "then", "there", "this", "that"})
_OPEN_QUOTES = "\"'“‘"
_CLOSE_QUOTES = "\"'”’"
_CLOSE_WRAPPERS = "\"'”’)]"
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


class EpubError(ValueError):
    """Raised when an EPUB is malformed, unsafe, or exceeds safety limits."""


class EpubDrmError(EpubError):
    """Raised when an EPUB contains encrypted content documents (DRM)."""


@dataclass(frozen=True)
class EpubLimits:
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    max_entries: int = DEFAULT_MAX_ENTRIES
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO
    ratio_min_bytes: int = DEFAULT_RATIO_MIN_BYTES
    max_xml_depth: int = DEFAULT_MAX_XML_DEPTH
    max_xml_nodes: int = DEFAULT_MAX_XML_NODES
    max_html_depth: int = DEFAULT_MAX_HTML_DEPTH
    max_html_nodes: int = DEFAULT_MAX_HTML_NODES
    max_afe_length: int = DEFAULT_MAX_AFE_LENGTH
    max_cover_bytes: int = DEFAULT_MAX_COVER_BYTES


@dataclass(frozen=True)
class Cover:
    media_type: str
    data: bytes
    filename: str


@dataclass(frozen=True)
class Anchor:
    spine_path: str
    paragraph: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Sentence:
    id: str
    chapter_index: int
    anchor: Anchor
    text: str
    share: float
    pct_start: float
    pct_end: float


@dataclass(frozen=True)
class Chapter:
    index: int  # 1-based spine order among readable document items
    spine_path: str
    title: str
    linear: bool
    skip_reason: str | None
    sentences: tuple[Sentence, ...]
    skipped_inline: int = 0
    skipped_parts: tuple[str, ...] = ()

    @property
    def word_count(self) -> int:
        return sum(len(_WORD_RE.findall(s.text)) for s in self.sentences)

    @property
    def skipped(self) -> bool:
        return self.skip_reason is not None


@dataclass(frozen=True)
class Book:
    title: str
    author: str
    authors: tuple[str, ...]
    language: str
    identifier: str
    cover: Cover | None
    chapters: tuple[Chapter, ...]
    warnings: tuple[str, ...] = ()
    content_id: str = ""

    @property
    def active_chapters(self) -> tuple[Chapter, ...]:
        return tuple(c for c in self.chapters if not c.skipped)

    @property
    def word_count(self) -> int:
        return sum(c.word_count for c in self.active_chapters)

    def estimate_hours(self, wpm: float = 150.0) -> float:
        if wpm <= 0:
            raise ValueError("wpm must be positive")
        return self.word_count / wpm / 60.0


@dataclass(frozen=True)
class _ManifestItem:
    id: str
    href: str
    path: str
    media_type: str
    properties: frozenset[str]


@dataclass
class _XmlNode:
    tag: str
    local: str
    attrs: dict[str, str]
    text_parts: list[str] = field(default_factory=list)
    children: list[_XmlNode] = field(default_factory=list)

    def text(self) -> str:
        out = list(self.text_parts)
        for child in self.children:
            out.append(child.text())
        return "".join(out)

    def iter_nodes(self):
        yield self
        for child in self.children:
            yield from child.iter_nodes()

    def attr_local(self, name: str, default: str = "") -> str:
        if name in self.attrs:
            return self.attrs[name]
        suffix = f":{name}"
        for k, v in self.attrs.items():
            if k == name or k.endswith(suffix) or k.rsplit(" ", 1)[-1] == name:
                return v
        return default


def _local_name(name: str) -> str:
    if "}" in name:
        name = name.rsplit("}", 1)[1]
    if ":" in name:
        name = name.rsplit(":", 1)[1]
    return name.lower()


def _validate_zip_path(name: str) -> str:
    if not name or "\x00" in name:
        raise EpubError("zip entry contains empty or NUL path")
    if "\\" in name:
        raise EpubError(f"zip entry contains backslash: {name!r}")
    if name.startswith("/") or _DRIVE_RE.match(name):
        raise EpubError(f"zip entry is absolute: {name!r}")
    parts = name.split("/")
    if any(p == ".." for p in parts):
        raise EpubError(f"zip entry escapes archive root: {name!r}")
    norm = posixpath.normpath(name)
    if norm.startswith("/") or norm == ".." or norm.startswith("../"):
        raise EpubError(f"zip entry escapes archive root: {name!r}")
    return norm


def _resolve_href(base_path: str, href: str) -> str:
    raw = href.split("#", 1)[0].split("?", 1)[0]
    unquoted = urllib.parse.unquote(raw)
    if not unquoted:
        return base_path
    if "\x00" in unquoted or "\\" in unquoted:
        raise EpubError(f"invalid href path: {href!r}")
    if _SCHEME_RE.match(unquoted) or _DRIVE_RE.match(unquoted) or unquoted.startswith("/"):
        raise EpubError(f"href escapes archive root: {href!r}")
    base_dir = posixpath.dirname(base_path)
    joined = posixpath.normpath(posixpath.join(base_dir, unquoted)) if base_dir else posixpath.normpath(unquoted)
    if joined.startswith("/") or joined == ".." or joined.startswith("../"):
        raise EpubError(f"href escapes archive root: {href!r}")
    return joined


def _safe_decode(data: bytes, *, check_dtd: bool = False, label: str = "document") -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        text = data[3:].decode("utf-8", errors="replace")
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        enc = "utf-8"
        m = _XML_ENC_RE.search(data[:256])
        if m:
            candidate = m.group(1).decode("ascii", errors="ignore")
            try:
                b"".decode(candidate)
            except (LookupError, UnicodeError, ValueError, TypeError) as exc:
                raise EpubError(f"{label}: unknown text encoding {candidate!r}") from exc
            enc = candidate
        try:
            text = data.decode(enc, errors="replace")
        except (LookupError, UnicodeError, ValueError, TypeError) as exc:
            raise EpubError(f"{label}: unknown text encoding {enc!r}") from exc
    if check_dtd:
        if _DOCTYPE_SUBSET_RE.search(text):
            raise EpubError(f"{label}: XML internal DTD subset refused")
        if _ENTITY_DECL_RE.search(text):
            raise EpubError(f"{label}: XML entity declaration refused")
    return text


def _safe_parse_xml(data: bytes, limits: EpubLimits, *, label: str) -> _XmlNode:
    parser = expat.ParserCreate()
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)

    stack: list[_XmlNode] = []
    root: list[_XmlNode] = []
    nodes = 0

    def _start_doctype(doctype_name: str, system_id: str | None, public_id: str | None, has_internal_subset: int) -> None:
        if has_internal_subset:
            raise EpubError(f"{label}: XML internal DTD subset refused")

    def _refuse_entity(*_args: object) -> None:
        raise EpubError(f"{label}: XML entity declaration refused")

    def _refuse_external(*_args: object) -> int:
        raise EpubError(f"{label}: external XML entity refused")

    def _start(name: str, attrs: dict[str, str]) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > limits.max_xml_nodes:
            raise EpubError(f"{label}: XML node limit exceeded")
        if len(stack) >= limits.max_xml_depth:
            raise EpubError(f"{label}: XML depth limit exceeded")
        node = _XmlNode(tag=name, local=_local_name(name), attrs=dict(attrs))
        if stack:
            stack[-1].children.append(node)
        else:
            root.append(node)
        stack.append(node)

    def _end(_name: str) -> None:
        if stack:
            stack.pop()

    def _chars(chunk: str) -> None:
        if stack:
            stack[-1].text_parts.append(chunk)

    parser.StartDoctypeDeclHandler = _start_doctype
    parser.EntityDeclHandler = _refuse_entity
    parser.UnparsedEntityDeclHandler = _refuse_entity
    parser.NotationDeclHandler = _refuse_entity
    parser.ExternalEntityRefHandler = _refuse_external
    parser.StartElementHandler = _start
    parser.EndElementHandler = _end
    parser.CharacterDataHandler = _chars

    try:
        parser.Parse(data, True)
    except EpubError:
        raise
    except (LookupError, UnicodeError) as exc:
        raise EpubError(f"{label}: unknown text encoding") from exc
    except expat.ExpatError as exc:
        if "unknown encoding" in str(exc).lower():
            raise EpubError(f"{label}: unknown text encoding") from exc
        raise EpubError(f"{label}: malformed XML ({exc})") from exc

    if not root:
        raise EpubError(f"{label}: empty XML document")
    return root[0]


class _SafeArchive:
    def __init__(self, path: Path, limits: EpubLimits) -> None:
        self.limits = limits
        self._total_read = 0
        try:
            self._zf = zipfile.ZipFile(path, "r")
        except (OSError, zipfile.BadZipFile, zlib.error, lzma.LZMAError, EOFError, struct.error) as exc:
            raise EpubError(f"cannot open EPUB archive: {exc}") from exc

        infos = self._zf.infolist()
        if len(infos) > limits.max_entries:
            self._zf.close()
            raise EpubError(f"archive has {len(infos)} entries (limit {limits.max_entries})")

        self._entries: dict[str, zipfile.ZipInfo] = {}
        try:
            for info in infos:
                if (info.external_attr >> 16) & 0o170000 == _SYMLINK_MODE:
                    raise EpubError(f"archive contains symlink: {info.filename!r}")
                if info.is_dir():
                    _validate_zip_path(info.filename.rstrip("/") or "dir")
                    continue
                norm = _validate_zip_path(info.filename)
                if norm in self._entries:
                    raise EpubError(f"duplicate archive entry: {norm!r}")
                self._entries[norm] = info
        except Exception:
            self._zf.close()
            raise

    def __enter__(self) -> _SafeArchive:
        return self

    def __exit__(self, *_args: object) -> None:
        self._zf.close()

    def has(self, path: str) -> bool:
        return path in self._entries

    def read(self, path: str, *, max_bytes: int | None = None) -> bytes:
        info = self._entries.get(path)
        if info is None:
            raise EpubError(f"missing archive entry: {path!r}")
        file_limit = self.limits.max_file_bytes if max_bytes is None else min(max_bytes, self.limits.max_file_bytes)
        if info.file_size > file_limit:
            raise EpubError(f"entry {path!r} exceeds max_file_bytes ({info.file_size} > {file_limit})")
        if info.file_size >= self.limits.ratio_min_bytes:
            ratio = info.file_size / max(info.compress_size, 1)
            if ratio > self.limits.max_compression_ratio:
                raise EpubError(f"entry {path!r} exceeds compression ratio limit ({ratio:.1f}x)")
        buf = bytearray()
        try:
            with self._zf.open(info, "r") as fh:
                while chunk := fh.read(_READ_CHUNK):
                    buf.extend(chunk)
                    self._total_read += len(chunk)
                    if len(buf) > file_limit:
                        raise EpubError(f"entry {path!r} exceeded file size limit ({file_limit} bytes)")
                    if self._total_read > self.limits.max_total_bytes:
                        raise EpubError(f"archive exceeded total size limit ({self.limits.max_total_bytes} bytes)")
        except EpubError:
            raise
        except (OSError, zipfile.BadZipFile, zlib.error, lzma.LZMAError, EOFError, struct.error, RuntimeError, ValueError) as exc:
            raise EpubError(f"cannot read EPUB entry {path!r}: damaged zip data") from exc

        if len(buf) >= self.limits.ratio_min_bytes:
            ratio = len(buf) / max(info.compress_size, 1)
            if ratio > self.limits.max_compression_ratio:
                raise EpubError(f"entry {path!r} exceeded compression ratio limit ({ratio:.1f}x)")
        return bytes(buf)


def _attr_tokens(attrs: dict[str, str], *names: str) -> frozenset[str]:
    tokens: set[str] = set()
    for key, val in attrs.items():
        if _local_name(key) in names and val:
            tokens.update(t.lower() for t in val.split())
    return frozenset(tokens)


def _attr_value(attrs: list[tuple[str, str | None]], *names: str) -> str:
    for key, val in attrs:
        if _local_name(key) in names and val is not None:
            return val
    return ""


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _skip_reason_from_tokens(tokens: frozenset[str]) -> str | None:
    for tok in tokens:
        if tok in _SKIP_SECTION_TOKENS:
            return _SKIP_SECTION_TOKENS[tok]
    return None


class _NavParser(HTMLParser):
    """Extract EPUB 3 TOC titles and landmark skip hints from the navigation document."""

    def __init__(self, base_path: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_path = base_path
        self.toc_titles: dict[str, str] = {}
        self.toc_file_titles: dict[str, str] = {}
        self.landmarks: dict[str, str] = {}
        self.landmark_fragments: dict[str, dict[str, str]] = {}
        self._nav_kind: str | None = None
        self._nav_depth = 0
        self._current_href: str | None = None
        self._current_tokens: frozenset[str] = frozenset()
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k: (v or "") for k, v in attrs}
        tokens = _attr_tokens(attr_map, "type", "role")
        if t == "nav":
            self._nav_depth += 1
            if "toc" in tokens or "doc-toc" in tokens:
                self._nav_kind = "toc"
            elif "landmarks" in tokens:
                self._nav_kind = "landmarks"
        elif self._nav_kind and t == "a":
            href = _attr_value(attrs, "href")
            if href:
                self._current_href = href
                self._current_tokens = tokens
                self._text_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._current_href is not None:
            label = _collapse_ws("".join(self._text_parts))
            try:
                resolved = _resolve_href(self.base_path, self._current_href)
            except EpubError:
                resolved = ""
            if resolved:
                frag = urllib.parse.unquote(self._current_href.split("#", 1)[1]) if "#" in self._current_href else ""
                if self._nav_kind == "toc" and label:
                    key = f"{resolved}#{frag}" if frag else resolved
                    self.toc_titles.setdefault(key, label)
                    self.toc_file_titles.setdefault(resolved, label)
                elif self._nav_kind == "landmarks":
                    reason = _skip_reason_from_tokens(self._current_tokens)
                    if reason:
                        if frag:
                            self.landmark_fragments.setdefault(resolved, {}).setdefault(frag, reason)
                        else:
                            self.landmarks.setdefault(resolved, reason)
            self._current_href = None
            self._text_parts = []
        elif t == "nav" and self._nav_depth > 0:
            self._nav_depth -= 1
            if self._nav_depth == 0:
                self._nav_kind = None

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._text_parts.append(data)


def _inline_skip_reason(tag: str, attr_map: dict[str, str]) -> str | None:
    if tag in _ALWAYS_SKIP_TAGS:
        return tag
    tokens = _attr_tokens(attr_map, "type", "role", "class")
    if tokens & {"pagebreak", "doc-pagebreak", "page-num", "pagenum", "page-number", "pagenumber"}:
        return "pagebreak"
    if (
        _attr_tokens(attr_map, "type") & _SKIP_INLINE_EPUB_TYPES
        or _attr_tokens(attr_map, "role") & _SKIP_INLINE_ROLES
        or _attr_tokens(attr_map, "class") & _SKIP_INLINE_CLASSES
    ):
        return "footnote"
    return None


def _is_inline_skip(tag: str, attr_map: dict[str, str]) -> bool:
    return _inline_skip_reason(tag, attr_map) is not None


def _non_link_word_count(elem: _DomElem) -> int:
    """Count words under ``elem`` that are not inside ``<a href=...>`` or always-skipped tags."""
    words = 0
    stack: list[tuple[_DomElem | _DomText, bool]] = [(c, False) for c in reversed(elem.children)]
    while stack:
        node, in_link = stack.pop()
        if isinstance(node, _DomText):
            if not in_link:
                words += len(_WORD_RE.findall(node.text))
            continue
        if node.tag in _ALWAYS_SKIP_TAGS:
            continue
        child_link = in_link or (node.tag == "a" and bool(node.attrs.get("href", "").strip()))
        stack.extend((c, child_link) for c in reversed(node.children))
    return words


def _link_text_stats(
    elem: _DomElem,
    base_path: str = "",
    valid_paths: frozenset[str] = frozenset(),
) -> tuple[int, int, int]:
    """Return ``(total_chars, any_link_chars, other_file_link_chars)`` for non-whitespace text under ``elem``."""
    total = any_link = other_link = 0
    stack: list[tuple[_DomElem | _DomText, bool, bool]] = [(c, False, False) for c in reversed(elem.children)]
    while stack:
        node, in_link, in_other = stack.pop()
        if isinstance(node, _DomText):
            n = sum(1 for ch in node.text if not ch.isspace())
            total += n
            if in_link:
                any_link += n
            if in_other:
                other_link += n
            continue
        if node.tag in _ALWAYS_SKIP_TAGS:
            continue
        child_link, child_other = in_link, in_other
        if node.tag == "a":
            href = node.attrs.get("href", "").strip()
            if href:
                child_link = True
                if not href.startswith("#") and base_path:
                    try:
                        target = _resolve_href(base_path, href)
                    except EpubError:
                        target = ""
                    if target and target != base_path and (not valid_paths or target in valid_paths):
                        child_other = True
        stack.extend((c, child_link, child_other) for c in reversed(node.children))
    return total, any_link, other_link


@dataclass(eq=False, repr=False, slots=True)
class _DomText:
    text: str
    parent: _DomElem
    text_index: int
    doc_order: int


@dataclass(eq=False, repr=False, slots=True)
class _DomElem:
    tag: str
    attrs: dict[str, str]
    parent: _DomElem | None
    sibling_index: int
    doc_order: int
    children: list[_DomElem | _DomText] = field(default_factory=list)
    tag_counts: dict[str, int] = field(default_factory=dict)
    text_count: int = 0


def _sup_is_footnote(elem: _DomElem) -> bool:
    parts: list[str] = []
    has_link = forced_skip = False
    stack: list[_DomElem | _DomText] = list(reversed(elem.children))
    while stack:
        node = stack.pop()
        if isinstance(node, _DomText):
            parts.append(node.text)
        else:
            if node.tag == "a":
                has_link = True
                forced_skip = forced_skip or _is_inline_skip(node.tag, node.attrs)
            stack.extend(reversed(node.children))
    stripped = "".join(parts).strip()
    return forced_skip or (bool(stripped) and (has_link or bool(_FOOTNOTE_SUP_RE.match(stripped))))


class _ChapterParser(HTMLParser):
    """Extract ordered paragraphs, source positions, headings, section skip tokens, and inline skip counts."""

    def __init__(
        self,
        *,
        record_positions: bool = False,
        skip_ids: dict[str, str] | None = None,
        include_skipped: bool = False,
        browser_html: bool = False,
        limits: EpubLimits | None = None,
    ) -> None:
        super().__init__(convert_charrefs=True)
        self._record_positions = record_positions
        self._skip_ids: dict[str, str] = skip_ids or {}
        self._include_skipped = include_skipped
        self._browser_html = browser_html
        self._limits = limits if limits is not None else EpubLimits()
        self._html_nodes = 0
        self._pending_cr = False
        self._skip_next_newline = False
        self._order = 0
        self.root = _DomElem("#root", {}, None, 1, 0)
        self.body: _DomElem = self.root
        self._stack: list[_DomElem] = [self.root]
        self._stack_ids: set[int] = {id(self.root)}
        self._stack_tag_counts: dict[str, int] = {self.root.tag: 1}
        self._finalized = False
        self._mode = "body"
        self._html: _DomElem | None = None
        self._head: _DomElem | None = None
        self._body: _DomElem | None = None
        self._afe: list[tuple[str, list[tuple[str, str | None]], _DomElem] | None] = []
        if browser_html:
            self._html = self._new_child(self.root, "html", [])
            self._head = self._new_child(self._html, "head", [])
            self._body = self._new_child(self._html, "body", [])
            self.body = self._body
            self._set_stack([self.root, self._html])
            self._mode = "initial"

        self.paragraphs: list[str] = []
        self.headings: list[str] = []
        self.section_tokens: set[str] = set()
        self.skipped_inline = 0
        self.skipped_parts: list[str] = []
        self.skipped_section_reasons: list[str] = []
        self.skipped_elems: set[int] = set()
        self.para_sources: list[list[tuple[_DomText, int] | None]] = []
        self.text_to_pos: dict[int, list[tuple[int, int]]] = {}
        self.spoken_orders: list[int] = []
        self.spoken_positions: list[tuple[int, int]] = []
        self.para_offsets: list[int] = []
        self._body_text_chars: int = -1

        self._buf: list[tuple[str, _DomText | None, int]] = []
        self._heading_buf: list[str] | None = None

    def _record_skip_part(self, reason: str) -> None:
        if reason not in self.skipped_parts:
            self.skipped_parts.append(reason)

    def _mark_skipped_subtree(self, elem: _DomElem) -> None:
        stack: list[_DomElem] = [elem]
        while stack:
            cur = stack.pop()
            self.skipped_elems.add(id(cur))
            for child in cur.children:
                if isinstance(child, _DomElem):
                    stack.append(child)

    def _section_skip_reason(self, elem: _DomElem) -> str | None:
        if self._include_skipped:
            return None
        reason = _skip_reason_from_tokens(_attr_tokens(elem.attrs, "type", "role"))
        if reason is None:
            elem_id = elem.attrs.get("id", "").strip()
            if elem_id and elem_id in self._skip_ids and elem.tag not in _HEADING_TAGS:
                reason = self._skip_ids[elem_id]
        if reason in _LINK_SKIP_REASONS:
            if self._body_text_chars < 0:
                self._body_text_chars = _link_text_stats(self.body)[0]
            total, any_link, _ = _link_text_stats(elem)
            if self._body_text_chars > 0 and total == self._body_text_chars and any_link / total < 0.80:
                return None
        if reason == "cover" and _non_link_word_count(elem) > _COVER_MAX_WORDS:
            return None
        return reason

    def _next_order(self) -> int:
        self._order += 1
        return self._order

    def feed(self, data: str) -> None:
        if not data:
            return
        if self._pending_cr:
            self._pending_cr = False
            if data[0] == "\n":
                data = data[1:]
                if not data:
                    return
        if data.endswith("\r"):
            self._pending_cr = True
        if "\r" in data:
            data = data.replace("\r\n", "\n").replace("\r", "\n")
        super().feed(data)

    def _set_stack(self, new_stack: list[_DomElem]) -> None:
        self._stack = new_stack
        self._stack_ids = {id(e) for e in new_stack}
        counts: dict[str, int] = {}
        for e in new_stack:
            counts[e.tag] = counts.get(e.tag, 0) + 1
        self._stack_tag_counts = counts

    def _push_stack(self, elem: _DomElem) -> None:
        if len(self._stack) >= self._limits.max_html_depth:
            raise EpubError(f"HTML depth limit exceeded ({self._limits.max_html_depth})")
        self._stack.append(elem)
        self._stack_ids.add(id(elem))
        self._stack_tag_counts[elem.tag] = self._stack_tag_counts.get(elem.tag, 0) + 1

    def _pop_stack(self) -> _DomElem:
        elem = self._stack.pop()
        self._stack_ids.discard(id(elem))
        self._dec_tag(elem.tag)
        return elem

    def _dec_tag(self, tag: str) -> None:
        cnt = self._stack_tag_counts.get(tag, 0) - 1
        if cnt > 0:
            self._stack_tag_counts[tag] = cnt
        else:
            self._stack_tag_counts.pop(tag, None)

    def _trunc_stack(self, idx: int) -> None:
        for e in self._stack[idx:]:
            self._stack_ids.discard(id(e))
            self._dec_tag(e.tag)
        del self._stack[idx:]

    def _remove_from_stack(self, elem: _DomElem) -> None:
        self._stack.remove(elem)
        self._stack_ids.discard(id(elem))
        self._dec_tag(elem.tag)

    def _new_child(self, parent: _DomElem, t: str, attrs: list[tuple[str, str | None]]) -> _DomElem:
        self._html_nodes += 1
        if self._html_nodes > self._limits.max_html_nodes:
            raise EpubError(f"HTML node limit exceeded ({self._limits.max_html_nodes})")
        sib_idx = parent.tag_counts.get(t, 0) + 1
        parent.tag_counts[t] = sib_idx
        elem = _DomElem(t, {k: (v or "") for k, v in attrs}, parent, sib_idx, self._next_order())
        parent.children.append(elem)
        return elem

    def _add_elem(self, tag: str, attrs: list[tuple[str, str | None]]) -> _DomElem:
        t = tag.lower() if self._browser_html else _local_name(tag)
        return self._new_child(self._stack[-1], t, attrs)

    @staticmethod
    def _merge_attrs(elem: _DomElem, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k not in elem.attrs:
                elem.attrs[k] = v or ""

    def _reindex_children(self, parent: _DomElem) -> None:
        counts: dict[str, int] = {}
        text_count = 0
        for child in parent.children:
            if isinstance(child, _DomElem):
                child.parent = parent
                idx = counts.get(child.tag, 0) + 1
                counts[child.tag] = idx
                child.sibling_index = idx
            else:
                child.parent = parent
                text_count += 1
                child.text_index = text_count
        parent.tag_counts = counts
        parent.text_count = text_count

    def _in_scope(self, target: str | frozenset[str], scope: frozenset[str] = _HTML5_SCOPE_TAGS) -> int:
        targets = (target,) if isinstance(target, str) else target
        if not any(t in self._stack_tag_counts for t in targets):
            return -1
        for i in range(len(self._stack) - 1, 0, -1):
            cur = self._stack[i].tag
            if cur in targets:
                return i
            if cur in scope:
                return -1
        return -1

    def _clear_to(self, ctx: frozenset[str]) -> None:
        idx = next((i for i in range(len(self._stack) - 1, 0, -1) if self._stack[i].tag in ctx), -1)
        if idx < 0 or self._stack[idx].tag == "html":
            return
        self._close_from(idx + 1)

    def _close_from(self, idx: int) -> None:
        markers = sum(1 for e in self._stack[idx:] if e.tag in _HTML5_AFE_MARKERS)
        self._trunc_stack(idx)
        for _ in range(markers):
            while self._afe and self._afe.pop() is not None:
                pass

    def _ensure_body(self) -> None:
        assert self._html is not None and self._body is not None
        if self._mode != "body":
            self._mode = "body"
            self._set_stack([self.root, self._html, self._body])

    def _close_p_if_in_button_scope(self) -> None:
        idx = self._in_scope("p", _HTML5_BUTTON_SCOPE)
        if idx >= 0:
            self._trunc_stack(idx)

    def _afe_find_last(self, tag: str) -> int:
        for i in range(len(self._afe) - 1, -1, -1):
            entry = self._afe[i]
            if entry is None:
                return -1
            if entry[0] == tag:
                return i
        return -1

    def _push_afe(self, tag: str, attrs: list[tuple[str, str | None]], elem: _DomElem) -> None:
        attr_key = tuple(sorted((k.lower(), v or "") for k, v in attrs))
        matches: list[int] = []
        for i in range(len(self._afe) - 1, -1, -1):
            entry = self._afe[i]
            if entry is None:
                break
            if entry[0] == tag and tuple(sorted((k.lower(), v or "") for k, v in entry[1])) == attr_key:
                matches.append(i)
        if len(matches) >= 3:
            del self._afe[matches[-1]]
        if len(self._afe) >= self._limits.max_afe_length:
            # Bound active formatting elements to avoid quadratic reconstruction on hostile markup.
            raise EpubError(f"HTML active formatting element limit exceeded ({self._limits.max_afe_length})")
        self._afe.append((tag, attrs, elem))

    def _reconstruct_afe(self) -> None:
        if not self._afe or self._afe[-1] is None:
            return
        if id(self._afe[-1][2]) in self._stack_ids:
            return
        idx = len(self._afe) - 1
        while idx > 0:
            prev = self._afe[idx - 1]
            if prev is None or id(prev[2]) in self._stack_ids:
                break
            idx -= 1
        while idx < len(self._afe):
            entry = self._afe[idx]
            assert entry is not None
            tag, attrs, _old = entry
            cloned = self._new_child(self._stack[-1], tag, attrs)
            self._push_stack(cloned)
            self._afe[idx] = (tag, attrs, cloned)
            idx += 1

    def _adoption_agency(self, tag: str) -> None:
        for _ in range(8):
            afe_idx = self._afe_find_last(tag)
            if afe_idx < 0:
                return
            entry = self._afe[afe_idx]
            assert entry is not None
            fmt_elem = entry[2]
            if fmt_elem not in self._stack:
                del self._afe[afe_idx]
                return
            fmt_stack_idx = self._stack.index(fmt_elem)
            if self._in_scope(tag) < 0:
                return
            furthest_idx = -1
            for j in range(fmt_stack_idx + 1, len(self._stack)):
                if self._stack[j].tag in _HTML5_SPECIAL_END_STOP:
                    furthest_idx = j
                    break
            if furthest_idx < 0:
                self._trunc_stack(fmt_stack_idx)
                del self._afe[afe_idx]
                return
            furthest = self._stack[furthest_idx]
            common = self._stack[fmt_stack_idx - 1]
            bookmark = afe_idx
            node_idx = furthest_idx
            last_node = furthest
            for inner in range(1, 4):
                node_idx -= 1
                if node_idx < 0:
                    break
                cur = self._stack[node_idx]
                if cur is fmt_elem:
                    break
                cur_afe_idx = next((k for k, e in enumerate(self._afe) if e is not None and e[2] is cur), -1)
                if inner > 3 or cur_afe_idx < 0:
                    if cur_afe_idx < 0:
                        removed = self._stack.pop(node_idx)
                        self._stack_ids.discard(id(removed))
                        self._dec_tag(removed.tag)
                    continue
                cur_entry = self._afe[cur_afe_idx]
                assert cur_entry is not None
                new_elem = _DomElem(cur_entry[0], {k: (v or "") for k, v in cur_entry[1]}, None, 1, self._next_order())
                self._afe[cur_afe_idx] = (cur_entry[0], cur_entry[1], new_elem)
                self._stack_ids.discard(id(self._stack[node_idx]))
                self._dec_tag(self._stack[node_idx].tag)
                self._stack[node_idx] = new_elem
                self._stack_ids.add(id(new_elem))
                self._stack_tag_counts[new_elem.tag] = self._stack_tag_counts.get(new_elem.tag, 0) + 1
                if last_node is furthest:
                    bookmark = cur_afe_idx + 1
                if last_node.parent is not None and last_node in last_node.parent.children:
                    last_node.parent.children.remove(last_node)
                    self._reindex_children(last_node.parent)
                new_elem.children.append(last_node)
                self._reindex_children(new_elem)
                last_node = new_elem
            if last_node.parent is not None and last_node in last_node.parent.children:
                last_node.parent.children.remove(last_node)
                self._reindex_children(last_node.parent)
            common.children.append(last_node)
            self._reindex_children(common)
            creator = _DomElem(entry[0], {k: (v or "") for k, v in entry[1]}, furthest, 1, self._next_order())
            moved = list(furthest.children)
            furthest.children.clear()
            furthest.tag_counts.clear()
            furthest.text_count = 0
            creator.children.extend(moved)
            self._reindex_children(creator)
            furthest.children.append(creator)
            self._reindex_children(furthest)
            del self._afe[afe_idx]
            if bookmark > afe_idx:
                bookmark -= 1
            self._afe.insert(min(bookmark, len(self._afe)), (entry[0], entry[1], creator))
            self._remove_from_stack(fmt_elem)
            new_pos = self._stack.index(furthest) + 1
            self._stack.insert(new_pos, creator)
            self._stack_ids.add(id(creator))
            self._stack_tag_counts[creator.tag] = self._stack_tag_counts.get(creator.tag, 0) + 1

    def _handle_html5_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        self._skip_next_newline = False
        assert self._html is not None and self._head is not None and self._body is not None
        if t == "html":
            self._merge_attrs(self._html, attrs)
            return
        if t == "head":
            if self._mode == "initial":
                self._merge_attrs(self._head, attrs)
                self._mode = "head"
                self._set_stack([self.root, self._html, self._head])
            return
        if t == "body":
            self._merge_attrs(self._body, attrs)
            self._ensure_body()
            return
        if self._mode in ("initial", "head") and t in _HTML5_HEAD_TAGS:
            if self._mode == "initial":
                self._mode = "head"
                self._set_stack([self.root, self._html, self._head])
            elem = self._new_child(self._stack[-1], t, attrs)
            if t not in _HTML5_VOID_TAGS:
                self._push_stack(elem)
            return
        if self._mode == "head":
            self._mode = "after_head"
            self._set_stack([self.root, self._html])
        if self._mode == "after_head" and t in _HTML5_HEAD_TAGS:
            elem = self._new_child(self._head, t, attrs)
            if t not in _HTML5_VOID_TAGS:
                self._push_stack(elem)
            return
        self._ensure_body()
        if t in _HTML5_P_CLOSERS and t != "table":
            self._close_p_if_in_button_scope()
        if t in _HTML5_BODY_HEADINGS and self._stack[-1].tag in _HTML5_BODY_HEADINGS:
            self._pop_stack()
        elif t in ("li", "dd", "dt"):
            same = ("li",) if t == "li" else ("dd", "dt")
            for i in range(len(self._stack) - 1, 0, -1):
                cur = self._stack[i].tag
                if cur in same:
                    self._trunc_stack(i)
                    break
                if cur in _HTML5_SPECIAL_END_STOP and cur not in ("address", "div", "p"):
                    break
        elif t in ("td", "th"):
            self._clear_to(frozenset({"tr", "tbody", "thead", "tfoot", "table", "template", "html"}))
            if self._stack[-1].tag == "table":
                self._push_stack(self._new_child(self._stack[-1], "tbody", []))
            if self._stack[-1].tag in ("tbody", "thead", "tfoot"):
                self._push_stack(self._new_child(self._stack[-1], "tr", []))
        elif t == "tr":
            self._clear_to(frozenset({"tbody", "thead", "tfoot", "table", "template", "html"}))
            if self._stack[-1].tag == "table":
                self._push_stack(self._new_child(self._stack[-1], "tbody", []))
        elif t in ("tbody", "thead", "tfoot"):
            self._clear_to(frozenset({"table", "template", "html"}))
        elif t == "a":
            if self._afe_find_last("a") >= 0:
                self._adoption_agency("a")
                idx = self._afe_find_last("a")
                if idx >= 0:
                    entry = self._afe.pop(idx)
                    if entry is not None and id(entry[2]) in self._stack_ids:
                        self._remove_from_stack(entry[2])
        if t in _HTML5_FORMATTING_TAGS or t in _HTML5_INLINE_RECONSTRUCT:
            self._reconstruct_afe()
        elem = self._new_child(self._stack[-1], t, attrs)
        if t not in _HTML5_VOID_TAGS:
            self._push_stack(elem)
            if t in _HTML5_PRE_STRIP_NEWLINE:
                self._skip_next_newline = True
            if t in _HTML5_FORMATTING_TAGS:
                self._push_afe(t, attrs, elem)
            elif t in _HTML5_AFE_MARKERS:
                self._afe.append(None)

    def _handle_html5_endtag(self, tag: str) -> None:
        t = tag.lower()
        self._skip_next_newline = False
        assert self._html is not None and self._head is not None and self._body is not None
        if t == "head":
            if self._mode == "head":
                self._mode = "after_head"
                self._set_stack([self.root, self._html])
            return
        if t in ("body", "html"):
            return
        if t in _HTML5_RAW_HEAD_CONTENT and self._mode == "head":
            for i in range(len(self._stack) - 1, 1, -1):
                if self._stack[i].tag == t:
                    self._trunc_stack(i)
                    break
            return
        if self._mode != "body":
            self._ensure_body()
        if t == "br":
            self._reconstruct_afe()
            self._new_child(self._stack[-1], "br", [])
            return
        if t == "p":
            if self._in_scope("p", _HTML5_BUTTON_SCOPE) < 0:
                self._new_child(self._stack[-1], "p", [])
            else:
                self._close_p_if_in_button_scope()
            return
        if t in _HTML5_FORMATTING_TAGS:
            self._adoption_agency(t)
            return
        if t in _HTML5_BODY_HEADINGS:
            idx = self._in_scope(_HTML5_BODY_HEADINGS)
            if idx >= 0:
                self._trunc_stack(idx)
            return
        if t in ("table", "tr", "tbody", "thead", "tfoot"):
            idx = self._in_scope(t, frozenset({"table", "template", "html"}))
            if idx >= 0:
                self._close_from(idx)
            return
        if t in _HTML5_AFE_MARKERS:
            idx = self._in_scope(t)
            if idx >= 0:
                markers = sum(1 for e in self._stack[idx:] if e.tag in _HTML5_AFE_MARKERS)
                self._trunc_stack(idx)
                for _ in range(markers):
                    while self._afe and self._afe.pop() is not None:
                        pass
            return
        if t == "li":
            idx = self._in_scope("li", _HTML5_LIST_SCOPE)
            if idx >= 0:
                self._trunc_stack(idx)
            return
        if t in _HTML5_SCOPE_END_TAGS:
            idx = self._in_scope(t)
            if idx >= 0:
                self._trunc_stack(idx)
            return
        for i in range(len(self._stack) - 1, 0, -1):
            cur = self._stack[i].tag
            if cur == t:
                self._trunc_stack(i)
                break
            if cur in _HTML5_SPECIAL_END_STOP:
                break

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._browser_html:
            self._handle_html5_starttag(tag, attrs)
            return
        elem = self._add_elem(tag, attrs)
        if elem.tag not in _VOID_TAGS:
            self._push_stack(elem)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._browser_html:
            # In HTML5 text/html parsing, trailing '/' on non-void tags is ignored.
            self._handle_html5_starttag(tag, attrs)
            return
        self._add_elem(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self._browser_html:
            self._handle_html5_endtag(tag)
            return
        t = _local_name(tag)
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == t:
                self._trunc_stack(i)
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._browser_html:
            if "\x00" in data:
                data = data.replace("\x00", "")
            if self._skip_next_newline:
                self._skip_next_newline = False
                if data.startswith("\n"):
                    data = data[1:]
                    if not data:
                        return
            if self._mode == "head" and self._stack[-1].tag in _HTML5_RAW_HEAD_CONTENT:
                parent = self._stack[-1]
            elif self._mode != "body":
                if not data.strip():
                    return
                self._ensure_body()
                self._reconstruct_afe()
                parent = self._stack[-1]
            else:
                self._reconstruct_afe()
                parent = self._stack[-1]
        else:
            parent = self._stack[-1]
        if parent.children and isinstance(parent.children[-1], _DomText):
            parent.children[-1].text += data
        else:
            parent.text_count += 1
            parent.children.append(_DomText(data, parent, parent.text_count, self._next_order()))

    def _body_element(self) -> _DomElem:
        queue: deque[_DomElem] = deque([self.root])
        while queue:
            cur = queue.popleft()
            if cur.tag == "body":
                return cur
            for c in cur.children:
                if isinstance(c, _DomElem):
                    queue.append(c)
        return self.root

    def _record(self, node: _DomText | None, raw_off: int, pos: tuple[int, int]) -> None:
        if node is None:
            return
        nid = id(node)
        arr = self.text_to_pos.get(nid)
        if arr is None:
            arr = [pos] * len(node.text)
            self.text_to_pos[nid] = arr
        arr[raw_off] = pos

    def _flush(self) -> None:
        buf = self._buf
        lo, hi = 0, len(buf)
        while lo < hi and buf[lo][0].isspace():
            lo += 1
        while hi > lo and buf[hi - 1][0].isspace():
            hi -= 1
        if lo >= hi:
            buf.clear()
            return
        p_idx = len(self.paragraphs)
        out_chars: list[str] = []
        rec = self._record_positions
        out_srcs: list[tuple[_DomText, int] | None] = []
        if rec:
            for _ch, node, raw_off in buf[:lo]:
                self._record(node, raw_off, (p_idx, 0))
        in_ws, ws_idx = False, 0
        for ch, node, raw_off in buf[lo:hi]:
            if ch.isspace():
                if not in_ws:
                    ws_idx = len(out_chars)
                    out_chars.append(" ")
                    if rec:
                        out_srcs.append((node, raw_off) if node is not None else None)
                    in_ws = True
                elif rec and out_srcs[ws_idx] is None and node is not None:
                    out_srcs[ws_idx] = (node, raw_off)
                if rec:
                    self._record(node, raw_off, (p_idx, ws_idx))
            else:
                in_ws = False
                k = len(out_chars)
                out_chars.append(ch)
                if rec:
                    out_srcs.append((node, raw_off) if node is not None else None)
                    self._record(node, raw_off, (p_idx, k))
                    if node is not None:
                        self.spoken_orders.append(node.doc_order)
                        self.spoken_positions.append((p_idx, k))
        if rec:
            last_k = len(out_chars) - 1
            for _ch, node, raw_off in buf[hi:]:
                self._record(node, raw_off, (p_idx, last_k))
            self.para_sources.append(out_srcs)
        self.paragraphs.append("".join(out_chars))
        buf.clear()

    def finalize(self) -> list[str]:
        if self._finalized:
            return self.paragraphs
        self._finalized = True
        body = self._body_element()
        self.body = body
        if body.tag == "body":
            self.section_tokens.update(_attr_tokens(body.attrs, "type", "role"))

        stack: list[tuple[int, _DomElem | _DomText | None, bool]] = [
            (0, c, False) for c in reversed(body.children)
        ]
        while stack:
            kind, node, inside_sup = stack.pop()
            if kind == 1:
                self._flush()
                continue
            if kind == 2:
                if self._heading_buf is not None:
                    h = _collapse_ws("".join(self._heading_buf))
                    if h:
                        self.headings.append(h)
                    self._heading_buf = None
                continue
            if isinstance(node, _DomText):
                self._buf.extend((ch, node, r) for r, ch in enumerate(node.text))
                if self._heading_buf is not None:
                    self._heading_buf.append(node.text)
                continue
            assert isinstance(node, _DomElem)
            if inside_sup:
                stack.extend((0, c, True) for c in reversed(node.children))
                continue
            inline_reason = _inline_skip_reason(node.tag, node.attrs)
            if inline_reason is not None:
                self._mark_skipped_subtree(node)
                if node.tag not in _ALWAYS_SKIP_TAGS:
                    self.skipped_inline += 1
                    self._record_skip_part(inline_reason)
                continue
            sec_reason = self._section_skip_reason(node)
            if sec_reason is not None:
                self._flush()
                self._mark_skipped_subtree(node)
                self.skipped_section_reasons.append(sec_reason)
                self._record_skip_part(sec_reason)
                self.skipped_inline += 1
                continue
            if node.tag == "sup":
                if _sup_is_footnote(node):
                    self._mark_skipped_subtree(node)
                    self.skipped_inline += 1
                    self._record_skip_part("footnote")
                else:
                    stack.extend((0, c, True) for c in reversed(node.children))
                continue
            if node.tag == "br":
                self._buf.append((" ", None, 0))
                if self._heading_buf is not None:
                    self._heading_buf.append(" ")
                continue
            if node.tag in _BLOCK_TAGS:
                self._flush()
                stack.append((1, None, False))
            if node.tag in _HEADING_TAGS and self._heading_buf is None:
                self._heading_buf = []
                stack.append((2, None, False))
            stack.extend((0, c, False) for c in reversed(node.children))

        self._flush()
        if self._record_positions:
            acc = 0
            for para in self.paragraphs:
                self.para_offsets.append(acc)
                acc += len(para) + 1
        return self.paragraphs


def _prev_word(text: str, dot_index: int) -> str:
    i = dot_index - 1
    while i >= 0 and (text[i].isalpha() or text[i] == "."):
        i -= 1
    return text[i + 1:dot_index]


def _next_nonspace(text: str, start: int) -> int:
    i = start
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    return i


def _is_initial(text: str, dot_index: int, word: str) -> bool:
    if len(word) != 1 or not word.isupper():
        return False
    next_i = _next_nonspace(text, dot_index + 1)
    if next_i >= len(text):
        return False
    nxt = text[next_i]
    if word == "I":
        # Only treat "I." as an initial if preceded by another initial (e.g. "J. I. Smith").
        before = dot_index - 2
        while before >= 0 and text[before].isspace():
            before -= 1
        return before >= 1 and text[before] == "." and text[before - 1].isupper()
    return nxt.isupper() or nxt in _OPEN_QUOTES


def _is_abbrev_no_split(text: str, dot_index: int, next_idx: int) -> bool:
    word = _prev_word(text, dot_index)
    if not word:
        return False
    low = word.lower().strip(".")
    if low in _STRONG_ABBREVS:
        return True
    nxt_char = text[next_idx] if next_idx < len(text) else ""
    if low in _SOFT_ABBREVS:
        if nxt_char.islower() or nxt_char.isdigit() or nxt_char in ",;:)]":
            return True
        if low in ("e.g", "i.e"):
            return True
        return False
    if low in _GEO_DOTTED:
        if nxt_char.islower() or nxt_char.isdigit() or nxt_char in ",;:":
            return True
        nxt_word_m = _WORD_PREFIX_RE.match(text, next_idx)
        if nxt_word_m and nxt_word_m.group(0).lower() not in _SENTENCE_STARTERS:
            return True
        return False
    if _is_initial(text, dot_index, word):
        return True
    # Dotted multi-letter abbreviation like "a.b." or "ph.d." followed by lowercase
    if "." in word and len(word) <= 8 and all(len(p) <= 2 for p in word.split(".") if p):
        if nxt_char.islower() or nxt_char.isdigit():
            return True
    return False


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split a paragraph into ``(char_start, char_end, sentence_text)`` spans.

    Keeps dialogue attributions, common abbreviations, initials, decimal numbers,
    and ellipses intact.
    """
    n = len(text)
    if n == 0 or not text.strip():
        return []

    spans: list[tuple[int, int, str]] = []
    sent_start = 0
    while sent_start < n and text[sent_start].isspace():
        sent_start += 1

    i = sent_start
    while i < n:
        ch = text[i]
        if ch not in ".!?…":
            i += 1
            continue

        # Handle ASCII ellipsis ("...", "....") and spaced ellipsis (". . .") and Unicode "…".
        is_ellipsis = False
        punct_end = i
        if ch == "…":
            is_ellipsis = True
            while punct_end + 1 < n and text[punct_end + 1] == "…":
                punct_end += 1
        elif ch == ".":
            if i + 1 < n and text[i + 1] == ".":
                is_ellipsis = True
                while punct_end + 1 < n and text[punct_end + 1] == ".":
                    punct_end += 1
            elif _SPACED_ELLIPSIS_RE.match(text, i):
                is_ellipsis = True
                m = _SPACED_ELLIPSIS_FULL_RE.match(text, i)
                if m:
                    punct_end = m.end() - 1
        else:
            # Collapse "?!", "!!", "!?"
            while punct_end + 1 < n and text[punct_end + 1] in "!?":
                punct_end += 1

        # Decimal / version number (e.g. 3.14)
        if ch == "." and not is_ellipsis and i > 0 and text[i - 1].isdigit() and punct_end + 1 < n and text[punct_end + 1].isdigit():
            i = punct_end + 1
            continue

        # Consume closing quotes / parens / brackets attached to the terminator.
        wrap_end = punct_end
        saw_close_quote = False
        while wrap_end + 1 < n and text[wrap_end + 1] in _CLOSE_WRAPPERS:
            if text[wrap_end + 1] in _CLOSE_QUOTES:
                saw_close_quote = True
            wrap_end += 1

        next_i = _next_nonspace(text, wrap_end + 1)
        if next_i >= n:
            # End of paragraph
            break
        if wrap_end + 1 == next_i:
            # No whitespace separating terminator from next character (e.g. URL, "e.g.foo", "a!b")
            i = wrap_end + 1
            continue

        nxt = text[next_i]

        # Ellipses do not split mid-paragraph unless a closed quote immediately precedes a new quoted speaker.
        if is_ellipsis:
            if saw_close_quote and nxt in _OPEN_QUOTES:
                pass
            else:
                i = wrap_end + 1
                continue

        # Dialogue attribution after closing quote: `"Wait!" she said.` -> keep together.
        if saw_close_quote and (nxt.islower() or nxt in ",;:"):
            i = wrap_end + 1
            continue

        # Lowercase continuation after any terminator never splits.
        if nxt.islower():
            i = wrap_end + 1
            continue

        # Abbreviations and initials before a dot.
        if ch == "." and not is_ellipsis and _is_abbrev_no_split(text, i, next_i):
            i = wrap_end + 1
            continue

        # Split only before uppercase, digit, or opening quote/paren.
        if nxt.isupper() or nxt.isdigit() or nxt in _OPEN_QUOTES or nxt in "([":
            end = wrap_end + 1
            while end > sent_start and text[end - 1].isspace():
                end -= 1
            if end > sent_start:
                spans.append((sent_start, end, text[sent_start:end]))
            sent_start = next_i
            i = next_i
            continue

        i = wrap_end + 1

    end = n
    while end > sent_start and text[end - 1].isspace():
        end -= 1
    if end > sent_start:
        spans.append((sent_start, end, text[sent_start:end]))
    return spans


def _parse_ncx(data: bytes, base_path: str, limits: EpubLimits, warnings: list[str] | None = None) -> dict[str, str]:
    _safe_decode(data, check_dtd=True, label=base_path)
    try:
        root = _safe_parse_xml(data, limits, label=base_path)
    except EpubError as exc:
        if "malformed XML" not in str(exc):
            raise
        patched = _BARE_AMP_RE.sub(b"&amp;", data)
        try:
            root = _safe_parse_xml(patched, limits, label=base_path)
        except EpubError as exc2:
            if "malformed XML" not in str(exc2):
                raise
            if warnings is not None:
                warnings.append(f"NCX skipped: {exc2}")
            return {}
    titles: dict[str, str] = {}
    for node in root.iter_nodes():
        if node.local != "navpoint":
            continue
        label = ""
        src = ""
        for child in node.children:
            if child.local == "navlabel":
                for sub in child.children:
                    if sub.local == "text":
                        label = _collapse_ws(sub.text())
                        break
            elif child.local == "content":
                src = child.attrs.get("src", "")
        if label and src:
            try:
                resolved = _resolve_href(base_path, src)
            except EpubError:
                continue
            titles.setdefault(resolved, label)
    return titles


def _guess_cover_ext(media_type: str) -> str:
    mt = media_type.lower()
    if mt in ("image/jpeg", "image/jpg"):
        return ".jpg"
    if mt == "image/png":
        return ".png"
    if mt == "image/webp":
        return ".webp"
    if mt == "image/gif":
        return ".gif"
    return ".img"


def _extract_cover(
    archive: _SafeArchive,
    manifest: dict[str, _ManifestItem],
    cover_meta_id: str,
    limits: EpubLimits,
    warnings: list[str],
) -> Cover | None:
    candidate: _ManifestItem | None = None
    for item in manifest.values():
        if "cover-image" in item.properties and item.media_type in _IMAGE_MEDIA_TYPES:
            candidate = item
            break
    if candidate is None and cover_meta_id and cover_meta_id in manifest:
        item = manifest[cover_meta_id]
        if item.media_type in _IMAGE_MEDIA_TYPES:
            candidate = item
    if candidate is None:
        for item in manifest.values():
            if item.media_type in _IMAGE_MEDIA_TYPES and ("cover" in item.id.lower() or "cover" in posixpath.basename(item.path).lower()):
                candidate = item
                break
    if candidate is None or not archive.has(candidate.path):
        return None
    try:
        data = archive.read(candidate.path, max_bytes=limits.max_cover_bytes)
    except EpubError as exc:
        warnings.append(f"cover skipped: {exc}")
        return None
    return Cover(media_type=candidate.media_type, data=data, filename=f"cover{_guess_cover_ext(candidate.media_type)}")


def _find_opf_path(archive: _SafeArchive, limits: EpubLimits) -> str:
    container_xml = _safe_parse_xml(archive.read("META-INF/container.xml"), limits, label="META-INF/container.xml")
    opf_path = ""
    for node in container_xml.iter_nodes():
        if node.local == "rootfile":
            fp = node.attrs.get("full-path", "").strip()
            mt = node.attrs.get("media-type", "").strip()
            if fp and (mt == "application/oebps-package+xml" or not opf_path):
                opf_path = _validate_zip_path(urllib.parse.unquote(fp))
                if mt == "application/oebps-package+xml":
                    break
    if not opf_path:
        raise EpubError("container.xml declares no OPF rootfile")
    return opf_path


def _parse_manifest_spine(
    opf_root: _XmlNode, opf_path: str
) -> tuple[dict[str, _ManifestItem], list[tuple[str, bool]], str]:
    manifest: dict[str, _ManifestItem] = {}
    spine_refs: list[tuple[str, bool]] = []
    spine_toc_id = ""
    for child in opf_root.children:
        if child.local == "manifest":
            for item in child.children:
                if item.local != "item":
                    continue
                item_id = item.attrs.get("id", "").strip()
                href = item.attrs.get("href", "").strip()
                mt = item.attrs.get("media-type", "").strip().lower()
                props = frozenset(p.lower() for p in item.attrs.get("properties", "").split())
                if item_id and href:
                    if href.lower().startswith(("http://", "https://")):
                        continue
                    manifest[item_id] = _ManifestItem(item_id, href, _resolve_href(opf_path, href), mt, props)
        elif child.local == "spine":
            spine_toc_id = child.attrs.get("toc", "").strip()
            for ref in child.children:
                if ref.local == "itemref":
                    idref = ref.attrs.get("idref", "").strip()
                    if idref:
                        spine_refs.append((idref, ref.attrs.get("linear", "yes").strip().lower() != "no"))
    return manifest, spine_refs, spine_toc_id


def _collect_skip_fragments(
    archive: _SafeArchive,
    opf_root: _XmlNode,
    opf_path: str,
    manifest: dict[str, _ManifestItem],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, dict[str, str]]]:
    guide_reasons: dict[str, str] = {}
    skip_frags: dict[str, dict[str, str]] = {}
    for child in opf_root.children:
        if child.local != "guide":
            continue
        for ref in child.children:
            if ref.local != "reference":
                continue
            rtype = ref.attrs.get("type", "").strip().lower()
            href = ref.attrs.get("href", "").strip()
            if rtype and href:
                try:
                    resolved = _resolve_href(opf_path, href)
                except EpubError:
                    continue
                reason = _SKIP_SECTION_TOKENS.get(rtype)
                if reason:
                    frag = urllib.parse.unquote(href.split("#", 1)[1]) if "#" in href else ""
                    if frag:
                        skip_frags.setdefault(resolved, {}).setdefault(frag, reason)
                    else:
                        guide_reasons.setdefault(resolved, reason)

    nav_titles: dict[str, str] = {}
    landmark_reasons: dict[str, str] = {}
    nav_item = next((m for m in manifest.values() if "nav" in m.properties), None)
    if nav_item is not None and archive.has(nav_item.path):
        nav_text = _safe_decode(archive.read(nav_item.path), check_dtd=True, label=nav_item.path)
        nav_parser = _NavParser(nav_item.path)
        nav_parser.feed(nav_text)
        nav_parser.close()
        nav_titles = nav_parser.toc_file_titles
        landmark_reasons = nav_parser.landmarks
        for path_key, frag_map in nav_parser.landmark_fragments.items():
            dest = skip_frags.setdefault(path_key, {})
            for frag_id, reason in frag_map.items():
                dest.setdefault(frag_id, reason)

    return nav_titles, landmark_reasons, guide_reasons, skip_frags


def _check_encryption(
    archive: _SafeArchive,
    limits: EpubLimits,
    manifest: dict[str, _ManifestItem],
) -> None:
    """Refuse EPUBs whose ``META-INF/encryption.xml`` encrypts content documents (font obfuscation is allowed)."""
    if not archive.has("META-INF/encryption.xml"):
        return
    enc_root = _safe_parse_xml(archive.read("META-INF/encryption.xml"), limits, label="META-INF/encryption.xml")
    media_by_path = {item.path: item.media_type for item in manifest.values()}
    for node in enc_root.iter_nodes():
        if node.local != "encrypteddata":
            continue
        algo = ""
        uris: list[str] = []
        for sub in node.iter_nodes():
            if sub.local == "encryptionmethod":
                algo = sub.attrs.get("Algorithm", "").strip()
            elif sub.local == "cipherreference":
                uri = sub.attrs.get("URI", "").strip()
                if uri:
                    uris.append(uri)
        for uri in uris:
            try:
                norm_path = _validate_zip_path(urllib.parse.unquote(uri.split("#", 1)[0]))
            except EpubError as exc:
                raise EpubDrmError(f"EPUB encryption.xml references invalid path: {uri!r}") from exc
            mt = media_by_path.get(norm_path, "")
            is_font_obfuscation = algo in _FONT_OBFUSCATION_ALGORITHMS and (
                mt in _FONT_MEDIA_TYPES
                or (not mt and norm_path.lower().endswith((".ttf", ".otf", ".woff", ".woff2")))
            )
            if is_font_obfuscation:
                continue
            if mt in _XHTML_MEDIA_TYPES or norm_path.lower().endswith((".xhtml", ".html", ".htm", ".xml")):
                raise EpubDrmError(f"EPUB is DRM-protected (encrypted content document {norm_path!r}); refusing to open")
            if algo not in _FONT_OBFUSCATION_ALGORITHMS:
                raise EpubDrmError(f"EPUB is DRM-protected (encrypted entry {norm_path!r}); refusing to open")


def _read_spine_context(
    path: str | Path,
    *,
    limits: EpubLimits | None = None,
) -> tuple[list[tuple[int, str | None, str | None]], dict[str, dict[str, str]]]:
    """Return ``(spine_docs, skip_ids_by_path)`` for XPointer mapping."""
    eff = limits if limits is not None else EpubLimits()
    with _SafeArchive(Path(path), eff) as archive:
        opf_path = _find_opf_path(archive, eff)
        opf_root = _safe_parse_xml(archive.read(opf_path), eff, label=opf_path)
        manifest, spine_refs, _ = _parse_manifest_spine(opf_root, opf_path)
        _check_encryption(archive, eff, manifest)
        if not spine_refs:
            raise EpubError("OPF spine is empty")
        _, _, _, skip_ids_by_path = _collect_skip_fragments(archive, opf_root, opf_path, manifest)
        docs: list[tuple[int, str | None, str | None]] = []
        doc_idx = 0
        for idref, _linear in spine_refs:
            item = manifest.get(idref)
            if item is None:
                continue
            doc_idx += 1
            if item.media_type in _XHTML_MEDIA_TYPES and archive.has(item.path):
                docs.append((doc_idx, item.path, _safe_decode(archive.read(item.path), check_dtd=True, label=item.path)))
            else:
                docs.append((doc_idx, item.path, None))
        return docs, skip_ids_by_path


def _read_spine_documents(
    path: str | Path,
    *,
    limits: EpubLimits | None = None,
) -> list[tuple[int, str | None, str | None]]:
    """Return ``(1-based spine index, resolved path or None, decoded XHTML or None)`` for each OPF spine item."""
    return _read_spine_context(path, limits=limits)[0]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_READ_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def read_epub(path: str | Path, *, limits: EpubLimits = EpubLimits(), include_skipped: bool = False) -> Book:
    """Read an EPUB file into structured metadata, ordered chapters, and anchored sentences."""
    epub_path = Path(path)
    warnings: list[str] = []

    with _SafeArchive(epub_path, limits) as archive:
        opf_path = _find_opf_path(archive, limits)

        opf_root = _safe_parse_xml(archive.read(opf_path), limits, label=opf_path)

        titles: list[str] = []
        authors: list[str] = []
        language = ""
        identifier = ""
        cover_meta_id = ""
        manifest, spine_refs, spine_toc_id = _parse_manifest_spine(opf_root, opf_path)
        _check_encryption(archive, limits, manifest)

        for child in opf_root.children:
            if child.local == "metadata":
                for meta in child.children:
                    if meta.local == "title":
                        t = _collapse_ws(meta.text())
                        if t:
                            titles.append(t)
                    elif meta.local == "creator":
                        a = _collapse_ws(meta.text())
                        if a:
                            authors.append(a)
                    elif meta.local == "language" and not language:
                        language = _collapse_ws(meta.text())
                    elif meta.local == "identifier" and not identifier:
                        identifier = _collapse_ws(meta.text())
                    elif meta.local == "meta" and meta.attrs.get("name", "").lower() == "cover":
                        cover_meta_id = meta.attrs.get("content", "").strip()

        if not spine_refs:
            raise EpubError("OPF spine is empty")

        nav_titles, landmark_reasons, guide_reasons, skip_ids_by_path = _collect_skip_fragments(
            archive, opf_root, opf_path, manifest
        )

        ncx_titles: dict[str, str] = {}
        ncx_item = manifest.get(spine_toc_id) if spine_toc_id else None
        if ncx_item is None:
            ncx_item = next((m for m in manifest.values() if m.media_type == "application/x-dtbncx+xml"), None)
        if ncx_item is not None and archive.has(ncx_item.path):
            ncx_titles = _parse_ncx(archive.read(ncx_item.path), ncx_item.path, limits, warnings)

        cover = _extract_cover(archive, manifest, cover_meta_id, limits, warnings)

        manifest_paths = frozenset(m.path for m in manifest.values())
        raw_chapters: list[tuple[str, str, bool, str | None, list[tuple[int, int, int, str]], int, tuple[str, ...]]] = []
        seen_paths: set[str] = set()
        doc_index = 0
        for idref, linear in spine_refs:
            item = manifest.get(idref)
            if item is None:
                warnings.append(f"spine references unknown manifest item {idref!r}")
                continue
            if item.media_type not in _XHTML_MEDIA_TYPES:
                warnings.append(f"skipping non-text spine item {item.path!r} ({item.media_type})")
                continue
            if item.path in seen_paths:
                warnings.append(f"duplicate spine item skipped: {item.path!r}")
                continue
            seen_paths.add(item.path)
            if not archive.has(item.path):
                warnings.append(f"missing chapter file {item.path!r}")
                continue

            doc_index += 1
            raw_html = _safe_decode(archive.read(item.path), check_dtd=True, label=item.path)
            parser = _ChapterParser(
                skip_ids=skip_ids_by_path.get(item.path),
                include_skipped=include_skipped,
                limits=limits,
            )
            parser.feed(raw_html)
            parser.close()
            paragraphs = parser.finalize()

            raw_nav_title = nav_titles.get(item.path) or ncx_titles.get(item.path) or ""
            chapter_title = raw_nav_title or (parser.headings[0] if parser.headings else "") or f"Chapter {doc_index}"

            total_chars, any_link_chars, other_link_chars = _link_text_stats(parser.body, item.path, manifest_paths)
            skip_reason: str | None = None
            if not linear:
                skip_reason = "non-linear"
            else:
                marked = (
                    landmark_reasons.get(item.path)
                    or guide_reasons.get(item.path)
                    or _skip_reason_from_tokens(frozenset(parser.section_tokens))
                )
                if marked in _LINK_SKIP_REASONS:
                    if total_chars == 0 or (any_link_chars / total_chars) >= 0.80:
                        skip_reason = marked
                elif marked == "cover":
                    if _non_link_word_count(parser.body) <= _COVER_MAX_WORDS:
                        skip_reason = marked
                elif marked is not None:
                    skip_reason = marked
                if skip_reason is None and not paragraphs and parser.skipped_section_reasons:
                    skip_reason = parser.skipped_section_reasons[0]
                if skip_reason is None and total_chars > 0 and (other_link_chars / total_chars) >= 0.80:
                    skip_reason = "links"
                if skip_reason is None and (
                    _PG_LICENSE_RE.match(chapter_title)
                    or (parser.headings and _PG_LICENSE_RE.match(parser.headings[0]))
                ):
                    skip_reason = "copyright"

            sent_tuples: list[tuple[int, int, int, str]] = []
            for p_idx, para in enumerate(paragraphs):
                for s_start, s_end, s_text in split_sentences(para):
                    sent_tuples.append((p_idx, s_start, s_end, s_text))

            if skip_reason is None and not sent_tuples:
                skip_reason = "empty"

            raw_chapters.append(
                (item.path, chapter_title, linear, skip_reason, sent_tuples, parser.skipped_inline, tuple(parser.skipped_parts))
            )

        # Compute share and cumulative percent over non-skipped text (or all chapters when include_skipped=True).
        total_chars = sum(
            len(s_text)
            for _p, _t, _l, skip, sents, _sk, _sp in raw_chapters
            if include_skipped or skip is None
            for _pi, _cs, _ce, s_text in sents
        )

        chapters: list[Chapter] = []
        cursor = 0
        for c_idx, (spine_path, c_title, linear, skip_reason, sent_tuples, skipped_inline, skipped_parts) in enumerate(raw_chapters, 1):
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
                        anchor=Anchor(spine_path=spine_path, paragraph=p_idx, char_start=cs, char_end=ce),
                        text=s_text,
                        share=share,
                        pct_start=pct_start,
                        pct_end=pct_end,
                    )
                )
            chapters.append(
                Chapter(
                    index=c_idx,
                    spine_path=spine_path,
                    title=c_title,
                    linear=linear,
                    skip_reason=None if include_skipped else skip_reason,
                    sentences=tuple(sent_objs),
                    skipped_inline=skipped_inline,
                    skipped_parts=() if include_skipped else skipped_parts,
                )
            )

    book_title = titles[0] if titles else epub_path.stem
    author_tuple = tuple(authors) if authors else ("Unknown Author",)
    return Book(
        title=book_title,
        author=", ".join(author_tuple),
        authors=author_tuple,
        language=language or "en",
        identifier=identifier,
        cover=cover,
        chapters=tuple(chapters),
        warnings=tuple(warnings),
        content_id=_file_sha256(epub_path),
    )
