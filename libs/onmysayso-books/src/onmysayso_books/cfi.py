"""EPUB CFI (point and range) <-> TextPlace translation for EPUB and MOBI/AZW3 books.

Implements EPUB CFI 1.1 element/text-slot numbering:
- Even step ``/2k`` selects the ``k``-th element child (1-based).
- Odd step ``/2k+1`` selects the text slot immediately after element ``k``
  (``/1`` before the 1st element, ``/3`` between the 1st and 2nd, etc.),
  with an optional ``:offset`` character offset into the logical text chunk.
- Indirection ``!`` steps from the OPF ``<itemref>`` into the content document root.
- Ranges ``epubcfi(parent,start,end)`` resolve from ``parent + start`` (top of page).

Translation returns ``CfiPlace`` with ``match_kind``:
- ``exact``: DOM step resolved into spoken text.
- ``text``: fell back to matching a text assertion or caller hint snippet.
- ``percentage``: fell back to percentage, rewound a few sentences earlier.
"""

from __future__ import annotations

import re
import threading
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from onmysayso_books.epub import (
    Book,
    Chapter,
    EpubLimits,
    _ChapterParser,
    _DomElem,
    _DomText,
    _SafeArchive,
    _find_opf_path,
    _read_spine_context,
    _safe_parse_xml,
    read_epub,
)
from onmysayso_books.mobi import _build_mobi_book, _read_mobi_raw, detect_book_format
from onmysayso_books.place import (
    PlaceError,
    TextPlace,
    _chapter_char,
    _pct_for_pos,
    _sentence_for_pos,
)
from onmysayso_books.where import INEXACT_REWIND_SENTENCES, pick_place_index

_DEFAULT_LIMITS = EpubLimits()
_WS_RE = re.compile(r"\s+")
_NORM_RE = re.compile(r"[^a-z0-9]+")
_STEP_RE = re.compile(r"/(\d+)")
_CFI_WRAP_RE = re.compile(r"^\s*epubcfi\((.*)\)\s*$", re.DOTALL)
_OFFSET_RE = re.compile(r":(\d+)")
_ESCAPABLE = set("^[](),;@~")


class CfiMatchKind(StrEnum):
    EXACT = "exact"
    TEXT = "text"
    PERCENTAGE = "percentage"


@dataclass(frozen=True)
class CfiPlace:
    """Result of translating an EPUB CFI (or CFI range) into a ``TextPlace``."""

    place: TextPlace
    match_kind: CfiMatchKind
    reason: str = ""
    start_cfi: str = ""


@dataclass(frozen=True)
class _CfiStep:
    index: int  # positive integer: even=element, odd=text slot
    id_assert: str = ""
    pre_text: str = ""
    post_text: str = ""


@dataclass(frozen=True)
class _ParsedCfi:
    spine_steps: tuple[_CfiStep, ...]
    doc_steps: tuple[_CfiStep, ...]
    char_offset: int | None
    start_cfi: str
    hint_text: str


@dataclass(frozen=True)
class _SpineLayout:
    book: Book
    spine_step: int  # package child step for <spine>, normally 6 (/6)
    body_step: int  # html child step for <body>, normally 4 (/4)
    spine_docs: list[tuple[int, str | None, str | None]]
    skip_ids_by_path: dict[str, dict[str, str]]
    browser_html: bool
    is_kf8: bool = False


_LAYOUT_CACHE_MAX = 8
_LAYOUT_CACHE_LOCK = threading.Lock()
_LAYOUT_CACHE: OrderedDict[tuple[str, int, int, bool, EpubLimits], _SpineLayout] = OrderedDict()


def _utf16_len(text: str) -> int:
    """Return DOM/JS UTF-16 code unit length (non-BMP chars like emoji count as 2)."""
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def _py_to_utf16_off(text: str, py_off: int) -> int:
    """Convert a Python code-point offset into a UTF-16 code-unit offset."""
    if py_off <= 0:
        return 0
    return _utf16_len(text[:py_off])


def _utf16_to_py_off(text: str, u16_off: int) -> int:
    """Convert a UTF-16 code-unit offset into a Python code-point offset."""
    if u16_off <= 0:
        return 0
    units = 0
    for i, ch in enumerate(text):
        w = 2 if ord(ch) > 0xFFFF else 1
        if units + w > u16_off:
            return i
        units += w
        if units == u16_off:
            return i + 1
    return len(text)


def _unescape_cfi(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "^" and i + 1 < n and raw[i + 1] in _ESCAPABLE:
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_range(inner: str) -> tuple[str, str, str] | None:
    """Split ``parent,start,end`` on top-level commas outside ``[...]`` assertions."""
    parts: list[str] = []
    start = 0
    in_bracket = False
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "^" and i + 1 < n:
            i += 2
            continue
        if ch == "[" and not in_bracket:
            in_bracket = True
        elif ch == "]" and in_bracket:
            in_bracket = False
        elif ch == "," and not in_bracket:
            parts.append(inner[start:i])
            start = i + 1
        i += 1
    parts.append(inner[start:])
    if len(parts) == 1:
        return None
    if len(parts) != 3:
        return None
    return parts[0], parts[1], parts[2]


def _parse_assertion(raw: str) -> tuple[str, str, str]:
    """Parse ``id_or_,pre,post;params`` inside ``[...]``."""
    # Drop parameters after unescaped ';'.
    main = raw
    in_esc = False
    for i, ch in enumerate(raw):
        if in_esc:
            in_esc = False
            continue
        if ch == "^":
            in_esc = True
        elif ch == ";":
            main = raw[:i]
            break
    if "," not in main:
        return _unescape_cfi(main), "", ""
    # Split on unescaped commas.
    segs: list[str] = []
    start = 0
    i = 0
    while i < len(main):
        if main[i] == "^" and i + 1 < len(main):
            i += 2
            continue
        if main[i] == ",":
            segs.append(_unescape_cfi(main[start:i]))
            start = i + 1
        i += 1
    segs.append(_unescape_cfi(main[start:]))
    if len(segs) == 2:
        return segs[0], segs[1], ""
    if len(segs) >= 3:
        return segs[0], segs[1], segs[2]
    return "", "", ""


def _parse_steps(path: str) -> tuple[tuple[_CfiStep, ...], int | None] | None:
    steps: list[_CfiStep] = []
    offset: int | None = None
    i = 0
    n = len(path)
    while i < n:
        m = _STEP_RE.match(path, i)
        if not m:
            if path[i] == ":" and offset is None:
                om = _OFFSET_RE.match(path, i)
                if not om:
                    return None
                offset = int(om.group(1))
                i = om.end()
                continue
            return None
        step_num = int(m.group(1))
        if step_num < 1:
            return None
        i = m.end()
        id_assert = pre = post = ""
        if i < n and path[i] == "[":
            j = i + 1
            while j < n:
                if path[j] == "^" and j + 1 < n:
                    j += 2
                    continue
                if path[j] == "]":
                    break
                j += 1
            if j >= n:
                return None
            id_assert, pre, post = _parse_assertion(path[i + 1:j])
            i = j + 1
        if i < n and path[i] == ":":
            om = _OFFSET_RE.match(path, i)
            if not om:
                return None
            offset = int(om.group(1))
            i = om.end()
        if i < n and path[i] == "[":
            j = i + 1
            while j < n:
                if path[j] == "^" and j + 1 < n:
                    j += 2
                    continue
                if path[j] == "]":
                    break
                j += 1
            if j >= n:
                return None
            extra_id, extra_pre, extra_post = _parse_assertion(path[i + 1:j])
            id_assert = id_assert or extra_id
            pre = pre or extra_pre
            post = post or extra_post
            i = j + 1
        if i < n and path[i] == "~":
            # Temporal offset not used for text; stop parsing suffix.
            return None
        if i < n and path[i] == "@":
            return None
        steps.append(_CfiStep(step_num, id_assert, pre, post))
    return tuple(steps), offset


def parse_cfi(cfi: str) -> _ParsedCfi | None:
    """Parse a point or range ``epubcfi(...)`` string; ranges resolve to their start point."""
    m = _CFI_WRAP_RE.match(cfi)
    if not m:
        return None
    inner = m.group(1).strip()
    if not inner:
        return None
    rng = _split_range(inner)
    if rng is not None:
        parent, start_part, _end_part = rng
        full = f"{parent}{start_part}"
    else:
        if "," in inner and "[" not in inner:
            return None
        full = inner

    # Split on the first indirection '!' outside assertions.
    bang = -1
    in_bracket = False
    i = 0
    while i < len(full):
        ch = full[i]
        if ch == "^" and i + 1 < len(full):
            i += 2
            continue
        if ch == "[" and not in_bracket:
            in_bracket = True
        elif ch == "]" and in_bracket:
            in_bracket = False
        elif ch == "!" and not in_bracket:
            bang = i
            break
        i += 1
    if bang < 0:
        return None

    spine_res = _parse_steps(full[:bang])
    doc_res = _parse_steps(full[bang + 1:])
    if spine_res is None or doc_res is None:
        return None
    spine_steps, spine_off = spine_res
    doc_steps, doc_off = doc_res
    if spine_off is not None or not spine_steps:
        return None
    hint = ""
    for st in reversed(doc_steps):
        if st.pre_text or st.post_text:
            hint = f"{st.pre_text}{st.post_text}".strip()
            break
    return _ParsedCfi(
        spine_steps=spine_steps,
        doc_steps=doc_steps,
        char_offset=doc_off,
        start_cfi=f"epubcfi({full})",
        hint_text=hint,
    )


def _load_layout(path: str | Path, *, include_skipped: bool, limits: EpubLimits) -> _SpineLayout:
    p = Path(path)
    st = p.stat()
    cache_key = (str(p.resolve()), st.st_size, st.st_mtime_ns, include_skipped, limits)
    with _LAYOUT_CACHE_LOCK:
        cached = _LAYOUT_CACHE.get(cache_key)
        if cached is not None:
            _LAYOUT_CACHE.move_to_end(cache_key)
            return cached

    fmt = detect_book_format(p)
    if fmt == "mobi":
        hdr, title, sections, content_id = _read_mobi_raw(p, limits)
        book = _build_mobi_book(hdr, title, sections, content_id, limits=limits, include_skipped=include_skipped)
        spine_docs: list[tuple[int, str | None, str | None]] = [(s.index, s.path, s.html) for s in sections]
        layout = _SpineLayout(
            book=book,
            spine_step=6,
            body_step=4,
            spine_docs=spine_docs,
            skip_ids_by_path={},
            browser_html=True,
            is_kf8=hdr.is_kf8,
        )
    else:
        book = read_epub(p, limits=limits, include_skipped=include_skipped)
        spine_docs, skip_ids_by_path = _read_spine_context(p, limits=limits)
        spine_step = 6
        with _SafeArchive(p, limits) as archive:
            opf_path = _find_opf_path(archive, limits)
            opf_root = _safe_parse_xml(archive.read(opf_path), limits, label=opf_path)
            for idx, child in enumerate(opf_root.children, 1):
                if child.local == "spine":
                    spine_step = idx * 2
                    break
        layout = _SpineLayout(
            book=book,
            spine_step=spine_step,
            body_step=4,
            spine_docs=spine_docs,
            skip_ids_by_path=skip_ids_by_path,
            browser_html=False,
            is_kf8=False,
        )

    with _LAYOUT_CACHE_LOCK:
        _LAYOUT_CACHE[cache_key] = layout
        _LAYOUT_CACHE.move_to_end(cache_key)
        while len(_LAYOUT_CACHE) > _LAYOUT_CACHE_MAX:
            _LAYOUT_CACHE.popitem(last=False)
    return layout


def _index_html(
    html: str,
    *,
    skip_ids: dict[str, str] | None = None,
    include_skipped: bool = False,
    browser_html: bool = False,
    limits: EpubLimits = _DEFAULT_LIMITS,
) -> _ChapterParser:
    parser = _ChapterParser(
        record_positions=True,
        skip_ids=skip_ids,
        include_skipped=include_skipped,
        browser_html=browser_html,
        limits=limits,
    )
    parser.feed(html)
    parser.close()
    parser.finalize()
    return parser


def _body_step_for_root(parser: _ChapterParser) -> int:
    html_elem = next((c for c in parser.root.children if isinstance(c, _DomElem) and c.tag == "html"), None)
    if html_elem is None:
        return 4
    elem_idx = 0
    for c in html_elem.children:
        if isinstance(c, _DomElem):
            elem_idx += 1
            if c is parser.body:
                return elem_idx * 2
    return 4


def _cfi_slot_for_node(parent: _DomElem, target: _DomText) -> int:
    """Return the EPUB CFI odd step ``2*k + 1`` for ``target`` under ``parent``."""
    elems_seen = 0
    for child in parent.children:
        if child is target:
            return elems_seen * 2 + 1
        if isinstance(child, _DomElem):
            elems_seen += 1
    raise PlaceError("text node is not a direct child of its parent")


def _cfi_steps_for_elem(elem: _DomElem, body: _DomElem) -> list[int]:
    steps: list[int] = []
    cur: _DomElem | None = elem
    while cur is not None and cur is not body:
        parent = cur.parent
        if parent is None:
            raise PlaceError("element is not under body")
        idx = 0
        for child in parent.children:
            if isinstance(child, _DomElem):
                idx += 1
                if child is cur:
                    steps.append(idx * 2)
                    break
        cur = parent
    steps.reverse()
    return steps


def _resolve_text_slot(elem: _DomElem, slot_step: int) -> list[_DomText]:
    """Return text nodes occupying CFI odd slot ``slot_step`` (``2*k + 1``) under ``elem``."""
    target_elems_before = (slot_step - 1) // 2
    elems_seen = 0
    nodes: list[_DomText] = []
    for child in elem.children:
        if isinstance(child, _DomElem):
            elems_seen += 1
            if elems_seen > target_elems_before:
                break
        elif elems_seen == target_elems_before:
            nodes.append(child)
    return nodes


def _normalize(text: str) -> str:
    return _NORM_RE.sub(" ", text.lower()).strip()


def _fallback_by_text(
    book: Book,
    hint: str,
    target_chapter: Chapter | None,
    *,
    include_skipped: bool,
    start_cfi: str,
) -> CfiPlace | None:
    needle = _normalize(hint)
    if len(needle) < 4:
        return None

    chapters = ([target_chapter] if target_chapter is not None and not target_chapter.skipped else []) + [
        c for c in (book.chapters if include_skipped else book.active_chapters)
        if target_chapter is None or c.index != target_chapter.index
    ]
    for ch in chapters:
        for sent in ch.sentences:
            norm_s = _normalize(sent.text)
            if needle in norm_s:
                place = TextPlace(
                    chapter_index=ch.index,
                    paragraph=sent.anchor.paragraph,
                    char=sent.anchor.char_start,
                    sentence_id=sent.id,
                    pct=round(sent.pct_start, 4),
                    exact=False,
                    fallback_reason="matched by text",
                    xpointer=start_cfi,
                )
                return CfiPlace(
                    place=place,
                    match_kind=CfiMatchKind.TEXT,
                    reason="CFI step did not fit DOM; matched by text",
                    start_cfi=start_cfi,
                )
    return None


def _fallback_by_percentage(
    book: Book,
    percentage: float | None,
    *,
    include_skipped: bool,
    reason: str,
    start_cfi: str,
    inexact_rewind: int = INEXACT_REWIND_SENTENCES,
) -> CfiPlace:
    sents = [s for ch in (book.chapters if include_skipped else book.active_chapters) for s in ch.sentences]
    if not sents:
        raise PlaceError("book has no readable text")
    pct100 = 0.0 if percentage is None else max(0.0, min(100.0, float(percentage)))
    dummy = TextPlace(sents[0].chapter_index, 0, 0, pct=pct100, exact=False, fallback_reason=reason, xpointer=start_cfi)
    rows = [(s.id, s.chapter_index, s.anchor.paragraph, s.anchor.char_end, s.pct_end) for s in sents]
    idx, rewound = pick_place_index(rows, dummy, inexact_rewind=inexact_rewind)
    chosen = sents[idx]
    note = f"{reason} (rewound {rewound} sentence{'s' if rewound != 1 else ''})" if rewound else reason
    place = TextPlace(
        chapter_index=chosen.chapter_index,
        paragraph=chosen.anchor.paragraph,
        char=chosen.anchor.char_start,
        sentence_id=chosen.id,
        pct=round(pct100, 4),
        exact=False,
        fallback_reason=note,
        xpointer=start_cfi,
    )
    return CfiPlace(place=place, match_kind=CfiMatchKind.PERCENTAGE, reason=note, start_cfi=start_cfi)


def _format_point_cfi(
    spine_step: int,
    spine_idx: int,
    body_step: int,
    elem_steps: list[int],
    text_slot: int,
    char_offset: int,
) -> str:
    prefix = f"/{spine_step}/{spine_idx * 2}!/{body_step}"
    tail = "".join(f"/{s}" for s in elem_steps)
    return f"epubcfi({prefix}{tail}/{text_slot}:{char_offset})"


def format_cfi_range(start_cfi: str, end_cfi: str) -> str:
    """Combine two point CFIs into a minimal ``epubcfi(parent,start,end)`` range."""
    ms = _CFI_WRAP_RE.match(start_cfi)
    me = _CFI_WRAP_RE.match(end_cfi)
    if not ms or not me:
        raise PlaceError("cannot build CFI range from malformed point CFI")
    s_raw, e_raw = ms.group(1), me.group(1)
    common = 0
    limit = min(len(s_raw), len(e_raw))
    while common < limit and s_raw[common] == e_raw[common]:
        common += 1
    # Cut back to the last step boundary ('/' or '!').
    cut = max(s_raw.rfind("/", 0, common), s_raw.rfind("!", 0, common))
    if cut <= 0:
        return start_cfi
    if s_raw[cut] == "!":
        cut += 1
    parent = s_raw[:cut]
    return f"epubcfi({parent},{s_raw[cut:]},{e_raw[cut:]})"


def _node_and_offset_for_pos(
    ch_map: _ChapterParser, paragraph: int, char: int
) -> tuple[_DomText, int]:
    if not 0 <= paragraph < len(ch_map.paragraphs):
        raise PlaceError(f"paragraph {paragraph} out of range")
    para = ch_map.paragraphs[paragraph]
    if not 0 <= char < len(para):
        raise PlaceError(f"char {char} out of range for paragraph {paragraph}")
    srcs = ch_map.para_sources[paragraph]
    src = srcs[char]
    if src is not None:
        return src
    prev_src = next((srcs[i] for i in range(char - 1, -1, -1) if srcs[i] is not None), None)
    if prev_src is not None:
        return prev_src[0], prev_src[1] + 1
    next_src = next((srcs[i] for i in range(char + 1, len(srcs)) if srcs[i] is not None), None)
    if next_src is not None:
        return next_src
    raise PlaceError("paragraph has no mappable text nodes")


def _single_point_cfi(
    layout: _SpineLayout,
    chapter: Chapter,
    spine_idx: int,
    ch_map: _ChapterParser,
    paragraph: int,
    char: int,
) -> str:
    node, raw_off = _node_and_offset_for_pos(ch_map, paragraph, char)
    parent = node.parent
    body_step = _body_step_for_root(ch_map)
    elem_steps = _cfi_steps_for_elem(parent, ch_map.body)
    slot = _cfi_slot_for_node(parent, node)
    u16_off = _py_to_utf16_off(node.text, raw_off)
    return _format_point_cfi(layout.spine_step, spine_idx, body_step, elem_steps, slot, u16_off)


def position_to_cfi(
    book_path: str | Path,
    position: TextPlace,
    *,
    as_range: bool = False,
    include_skipped: bool = False,
    limits: EpubLimits = _DEFAULT_LIMITS,
) -> tuple[str, float]:
    """Convert ``position`` into ``(epub_cfi, percentage_0_to_100)`` for EPUB or MOBI6 books."""
    layout = _load_layout(book_path, include_skipped=include_skipped, limits=limits)
    if layout.is_kf8:
        raise PlaceError("KF8/AZW3 reading place write-back is not supported yet (skeleton layout not implemented)")
    chapter = next((c for c in layout.book.chapters if c.index == position.chapter_index), None)
    if chapter is None:
        raise PlaceError(f"chapter {position.chapter_index} not found in book")
    match = next(((idx, html) for idx, sp, html in layout.spine_docs if sp == chapter.spine_path and html is not None), None)
    if match is None:
        raise PlaceError(f"chapter {position.chapter_index} has no readable spine document")
    spine_idx, html = match
    ch_map = _index_html(
        html,
        skip_ids=layout.skip_ids_by_path.get(chapter.spine_path),
        include_skipped=include_skipped,
        browser_html=layout.browser_html,
        limits=limits,
    )
    start_cfi = _single_point_cfi(layout, chapter, spine_idx, ch_map, position.paragraph, position.char)
    pct = max(0.0, min(100.0, _pct_for_pos(chapter, position.paragraph, position.char)))
    if not as_range:
        return start_cfi, round(pct, 6)

    sent = _sentence_for_pos(chapter, position.paragraph, position.char)
    if sent is None:
        return start_cfi, round(pct, 6)
    end_char = max(position.char, sent.anchor.char_end - 1) if sent.anchor.paragraph == position.paragraph else position.char
    end_cfi = _single_point_cfi(layout, chapter, spine_idx, ch_map, position.paragraph, end_char)
    if end_cfi == start_cfi:
        return start_cfi, round(pct, 6)
    return format_cfi_range(start_cfi, end_cfi), round(pct, 6)


def cfi_to_position(
    book_path: str | Path,
    cfi: str,
    percentage: float | None = None,
    *,
    hint_text: str = "",
    include_skipped: bool = False,
    limits: EpubLimits = _DEFAULT_LIMITS,
    inexact_rewind: int = INEXACT_REWIND_SENTENCES,
) -> CfiPlace:
    """Translate an EPUB CFI (point or range) into a ``TextPlace`` for EPUB or MOBI/AZW3.

    Tries exact DOM resolution first, then text matching (from CFI assertions or
    ``hint_text``), then percentage rewound a few sentences earlier.
    """
    layout = _load_layout(book_path, include_skipped=include_skipped, limits=limits)
    book = layout.book

    def _fb(reason: str, target_ch: Chapter | None = None, hint: str = "", start_cfi: str = "") -> CfiPlace:
        combined_hint = hint_text or hint
        if combined_hint:
            hit = _fallback_by_text(book, combined_hint, target_ch, include_skipped=include_skipped, start_cfi=start_cfi)
            if hit is not None:
                return hit
        return _fallback_by_percentage(
            book, percentage, include_skipped=include_skipped, reason=reason, start_cfi=start_cfi, inexact_rewind=inexact_rewind
        )

    clean = cfi.strip()
    if layout.is_kf8:
        return _fallback_by_percentage(
            book,
            percentage,
            include_skipped=include_skipped,
            reason="KF8/AZW3 skeleton layout not implemented; using percentage",
            start_cfi=clean,
            inexact_rewind=inexact_rewind,
        )
    if not clean:
        return _fb("missing CFI")
    parsed = parse_cfi(clean)
    if parsed is None:
        return _fb("unrecognized CFI format")

    if len(parsed.spine_steps) < 2 or parsed.spine_steps[0].index != layout.spine_step:
        return _fb("spine root step does not match OPF", hint=parsed.hint_text, start_cfi=parsed.start_cfi)
    item_step = parsed.spine_steps[1].index
    if item_step % 2 != 0:
        return _fb("spine item step is not an element", hint=parsed.hint_text, start_cfi=parsed.start_cfi)
    spine_idx = item_step // 2
    if not 1 <= spine_idx <= len(layout.spine_docs):
        return _fb(f"spine document {spine_idx} out of range", hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    _, spine_path, html = layout.spine_docs[spine_idx - 1]
    if html is None or spine_path is None:
        return _fb(f"spine document {spine_idx} is not readable text", hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    chapter = next((c for c in book.chapters if c.spine_path == spine_path), None)
    ch_map = _index_html(
        html,
        skip_ids=layout.skip_ids_by_path.get(spine_path),
        include_skipped=include_skipped,
        browser_html=layout.browser_html,
        limits=limits,
    )
    if not parsed.doc_steps:
        return _fb("empty document path in CFI", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    expected_body_step = _body_step_for_root(ch_map)
    if parsed.doc_steps[0].index != expected_body_step:
        return _fb("document body step mismatch", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    cur_elem = ch_map.body
    text_slot: int | None = None
    for idx, step in enumerate(parsed.doc_steps[1:], 1):
        if step.index % 2 == 1:
            if idx != len(parsed.doc_steps) - 1:
                return _fb("text step before end of CFI", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)
            text_slot = step.index
            break
        elem_num = step.index // 2
        elem_children = [c for c in cur_elem.children if isinstance(c, _DomElem)]
        if elem_num > len(elem_children):
            return _fb("element step out of range", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)
        cur_elem = elem_children[elem_num - 1]

    if chapter is None or chapter.skipped or not chapter.sentences:
        return _fb("CFI points into a skipped or empty chapter", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    pos: tuple[int, int] | None = None
    in_skipped = False
    if text_slot is not None:
        nodes = _resolve_text_slot(cur_elem, text_slot)
        if not nodes:
            return _fb("text node slot is empty", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)
        raw_off = 0 if parsed.char_offset is None else parsed.char_offset
        rem = raw_off
        target_node: _DomText | None = None
        local_off = 0
        for node in nodes:
            node_u16_len = _utf16_len(node.text)
            if rem < node_u16_len:
                target_node = node
                local_off = _utf16_to_py_off(node.text, rem)
                break
            rem -= node_u16_len
        if target_node is None:
            # Allow offset exactly equal to total length (end of text node).
            if rem == 0:
                target_node = nodes[-1]
                local_off = len(target_node.text)
            else:
                return _fb("character offset out of range", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)
        mapped = ch_map.text_to_pos.get(id(target_node))
        if mapped is not None:
            if local_off < len(mapped):
                pos = mapped[local_off]
            else:
                p_idx, last_k = mapped[-1]
                pos = (p_idx, last_k + 1) if last_k + 1 < len(ch_map.paragraphs[p_idx]) else (p_idx, last_k)
        else:
            in_skipped = True
            slot = bisect_right(ch_map.spoken_orders, target_node.doc_order)
            if slot < len(ch_map.spoken_positions):
                pos = ch_map.spoken_positions[slot]
    else:
        if id(cur_elem) in ch_map.skipped_elems:
            in_skipped = True
        slot = bisect_right(ch_map.spoken_orders, cur_elem.doc_order - 1)
        if slot < len(ch_map.spoken_positions):
            pos = ch_map.spoken_positions[slot]

    if pos is None:
        return _fb("CFI position has no following spoken text", target_ch=chapter, hint=parsed.hint_text, start_cfi=parsed.start_cfi)

    p_idx, char_off = pos
    sent = _sentence_for_pos(chapter, p_idx, char_off)
    place = TextPlace(
        chapter_index=chapter.index,
        paragraph=p_idx,
        char=char_off,
        chapter_char=_chapter_char(ch_map, p_idx, char_off),
        sentence_id=sent.id if sent is not None else "",
        pct=round(_pct_for_pos(chapter, p_idx, char_off), 4),
        exact=not in_skipped,
        fallback_reason="position is in skipped text" if in_skipped else "",
        xpointer=parsed.start_cfi,
    )
    if in_skipped:
        return CfiPlace(
            place=place,
            match_kind=CfiMatchKind.PERCENTAGE,
            reason="CFI pointed into skipped text; advanced to next spoken sentence",
            start_cfi=parsed.start_cfi,
        )
    return CfiPlace(place=place, match_kind=CfiMatchKind.EXACT, reason="", start_cfi=parsed.start_cfi)
