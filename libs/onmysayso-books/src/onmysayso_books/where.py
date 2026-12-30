"""Look up text <-> audio positions from a book's ``map.jsonl``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

INEXACT_REWIND_SENTENCES = 3
_NORM_RE = re.compile(r"[^a-z0-9]+")


class PlaceLike(Protocol):
    @property
    def chapter_index(self) -> int: ...
    @property
    def paragraph(self) -> int: ...
    @property
    def char(self) -> int: ...
    @property
    def sentence_id(self) -> str: ...
    @property
    def pct(self) -> float: ...
    @property
    def exact(self) -> bool: ...


@dataclass(frozen=True)
class MapEntry:
    id: str
    chapter_index: int
    chapter_title: str
    spine_path: str
    paragraph: int
    char_start: int
    char_end: int
    text: str
    share: float
    pct_start: float
    pct_end: float
    start_s: float
    end_s: float
    book_id: str = ""


@dataclass(frozen=True)
class Location:
    second: float
    sentence_id: str
    chapter_index: int
    chapter_title: str
    pct: float
    text: str
    spine_path: str
    paragraph: int
    char_start: int
    char_end: int
    in_pause: bool = False
    rewound_sentences: int = 0
    fallback_reason: str = ""


@dataclass(frozen=True)
class PhraseMatch:
    second: float
    sentence_id: str
    chapter_index: int
    chapter_title: str
    pct: float
    errors: int
    score: float
    matched_text: str
    context: str


def _normalize(text: str) -> str:
    return _NORM_RE.sub(" ", text.lower()).strip()


def _entry_from_row(row: dict[str, object], *, start_s: float | None = None, end_s: float | None = None) -> MapEntry:
    return MapEntry(
        id=str(row["id"]),
        chapter_index=int(str(row["chapter_index"])),
        chapter_title=str(row["chapter_title"]),
        spine_path=str(row["spine_path"]),
        paragraph=int(str(row["paragraph"])),
        char_start=int(str(row["char_start"])),
        char_end=int(str(row["char_end"])),
        text=str(row["text"]),
        share=float(str(row["share"])),
        pct_start=float(str(row["pct_start"])),
        pct_end=float(str(row["pct_end"])),
        start_s=float(str(row["start_s"])) if start_s is None else round(start_s, 6),
        end_s=float(str(row["end_s"])) if end_s is None else round(end_s, 6),
        book_id=str(row.get("book_id", "")),
    )


def _load_parts_map(parts_dir: Path) -> list[MapEntry]:
    entries: list[MapEntry] = []
    offset_s = 0.0
    for ch_dir in sorted(parts_dir.glob("c[0-9][0-9][0-9]")):
        ch_map = ch_dir / "map.jsonl"
        if not ch_map.is_file():
            continue
        by_id: dict[str, dict[str, object]] = {}
        for raw in ch_map.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict) and "id" in row and "duration_s" in row:
                by_id[str(row["id"])] = row
        if not by_id:
            continue
        ch_cursor, prev_para, last_ch_pause = 0.0, None, 1.50
        for sid in sorted(by_id):
            rec = by_id[sid]
            para = int(str(rec["paragraph"]))
            if prev_para is not None:
                ch_cursor += float(str(rec.get("paragraph_pause_s", 0.75))) if para != prev_para else float(str(rec.get("sentence_pause_s", 0.30)))
            prev_para = para
            dur = float(str(rec["duration_s"]))
            entries.append(_entry_from_row(rec, start_s=offset_s + ch_cursor, end_s=offset_s + ch_cursor + dur))
            ch_cursor += dur
            last_ch_pause = float(str(rec.get("chapter_pause_s", 1.50)))
        offset_s += ch_cursor + last_ch_pause
    return entries


def load_map(path: str | Path) -> list[MapEntry]:
    """Load ``map.jsonl`` from a file path, a book directory, or a live work directory."""
    p = Path(path)
    if p.is_dir():
        if (p / "map.jsonl").is_file():
            p = p / "map.jsonl"
        elif (p / "parts").is_dir():
            return _load_parts_map(p / "parts")
        else:
            p = p / "map.jsonl"
    if not p.is_file():
        raise FileNotFoundError(f"map file not found: {p}")
    return [_entry_from_row(json.loads(raw)) for raw in p.read_text(encoding="utf-8").splitlines() if raw.strip()]


def _loc_from_entry(
    entry: MapEntry,
    second: float,
    *,
    in_pause: bool = False,
    rewound_sentences: int = 0,
    fallback_reason: str = "",
) -> Location:
    return Location(
        second=second,
        sentence_id=entry.id,
        chapter_index=entry.chapter_index,
        chapter_title=entry.chapter_title,
        pct=round(entry.pct_start, 2),
        text=entry.text,
        spine_path=entry.spine_path,
        paragraph=entry.paragraph,
        char_start=entry.char_start,
        char_end=entry.char_end,
        in_pause=in_pause,
        rewound_sentences=rewound_sentences,
        fallback_reason=fallback_reason,
    )


def at_second(entries: list[MapEntry], second: float) -> Location | None:
    """Resolve an audio timestamp (seconds) to sentence, chapter, and text percent."""
    if second < 0:
        raise ValueError("second must be non-negative")
    if not entries:
        return None
    if second < entries[0].start_s:
        return _loc_from_entry(entries[0], second, in_pause=True)

    last_started = entries[0]
    for entry in entries:
        if entry.start_s <= second < entry.end_s:
            return _loc_from_entry(entry, second, in_pause=False)
        if entry.start_s <= second:
            last_started = entry
        else:
            break
    return _loc_from_entry(last_started, second, in_pause=True)


def at_percent(entries: list[MapEntry], percent: float) -> Location | None:
    """Resolve a text percent (0..100) to the starting second of that sentence, or ``None`` if unsynthesized."""
    if not 0.0 <= percent <= 100.0:
        raise ValueError("percent must be between 0 and 100")
    if not entries:
        return None
    eps = 1e-4
    for entry in entries:
        if entry.pct_start - eps <= percent <= entry.pct_end + eps:
            return _loc_from_entry(entry, entry.start_s)
    return None


def at_chapter(entries: list[MapEntry], chapter: int | str) -> Location | None:
    """Resolve a 1-based chapter number or title to its starting second."""
    if not entries:
        return None
    if isinstance(chapter, int) or chapter.strip().isdigit():
        target = int(chapter)
        for entry in entries:
            if entry.chapter_index == target:
                return _loc_from_entry(entry, entry.start_s)
        return None

    needle = chapter.strip().lower()
    if not needle:
        return None
    for entry in entries:
        if entry.chapter_title.strip().lower() == needle:
            return _loc_from_entry(entry, entry.start_s)
    for entry in entries:
        if needle in entry.chapter_title.lower():
            return _loc_from_entry(entry, entry.start_s)
    return None


def pick_place_index(
    items: Sequence[tuple[str, int, int, int, float]],
    place: PlaceLike,
    *,
    inexact_rewind: int = INEXACT_REWIND_SENTENCES,
) -> tuple[int, int]:
    """Return ``(chosen_index, rewound_sentences)`` for ``place`` over ``(id, chapter, paragraph, char_end, pct_end)``."""
    if place.exact:
        if place.sentence_id:
            for i, (sid, _ch, _p, _ce, _pe) in enumerate(items):
                if sid == place.sentence_id:
                    return i, 0
        key = (place.chapter_index, place.paragraph, place.char)
        for i, (_sid, ch, p, ce, _pe) in enumerate(items):
            if (ch, p, ce) > key:
                return i, 0
        return len(items) - 1, 0

    idx = next((i for i, (_sid, _ch, _p, _ce, pe) in enumerate(items) if pe >= place.pct), len(items) - 1)
    chosen = max(0, idx - max(0, inexact_rewind))
    return chosen, idx - chosen


def at_place(
    entries: list[MapEntry], place: PlaceLike, *, inexact_rewind: int = INEXACT_REWIND_SENTENCES
) -> Location | None:
    """Resolve a reading place to a starting second, or ``None`` if that place has no sound yet."""
    if not entries:
        return None
    if place.exact:
        if place.sentence_id:
            for entry in entries:
                if entry.id == place.sentence_id:
                    return _loc_from_entry(entry, entry.start_s, rewound_sentences=0, fallback_reason="")
            return None
        for entry in entries:
            if (
                entry.chapter_index == place.chapter_index
                and entry.paragraph == place.paragraph
                and entry.char_end > place.char
            ):
                return _loc_from_entry(entry, entry.start_s, rewound_sentences=0, fallback_reason="")
        return None

    eps = 1e-4
    idx = next(
        (i for i, e in enumerate(entries) if e.pct_start - eps <= place.pct <= e.pct_end + eps),
        None,
    )
    if idx is None:
        return None
    chosen_idx = max(0, idx - max(0, inexact_rewind))
    chosen = entries[chosen_idx]
    reason = str(getattr(place, "fallback_reason", ""))
    return _loc_from_entry(chosen, chosen.start_s, rewound_sentences=idx - chosen_idx, fallback_reason=reason)


def _bounded_levenshtein(a: str, b: str, limit: int) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return limit + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > limit:
            return limit + 1
        prev = curr
    return prev[lb]


def _default_max_errors(norm_query: str) -> int:
    length = len(norm_query)
    if length <= 3:
        return 0
    if length <= 10:
        return 1
    return max(2, length // 5)


def _context_for(entries: list[MapEntry], start_idx: int, end_idx: int, pad: int) -> str:
    lo = max(0, start_idx - pad)
    hi = min(len(entries), end_idx + pad + 1)
    return " ".join(e.text for e in entries[lo:hi])


def find_phrase(
    entries: list[MapEntry],
    phrase: str,
    *,
    max_errors: int | None = None,
    context_sentences: int = 1,
) -> list[PhraseMatch]:
    """Find all occurrences of ``phrase`` (tolerant of small typos and punctuation), with context."""
    query = _normalize(phrase)
    if not query or not entries:
        return []
    q_words = query.split()
    limit = _default_max_errors(query) if max_errors is None else max(0, max_errors)
    q_len = len(query)

    # Flatten normalized words across entries so phrases spanning sentence boundaries match cleanly.
    tokens: list[tuple[str, int]] = []  # (normalized_word, entry_index)
    for idx, entry in enumerate(entries):
        norm = _normalize(entry.text)
        if not norm:
            continue
        for word in norm.split():
            tokens.append((word, idx))

    if not tokens:
        return []

    win_min = max(1, len(q_words) - 1)
    win_max = len(q_words) + 1
    raw_hits: list[tuple[int, int, int, int, int]] = []  # (errors, start_tok, end_tok, start_entry, end_entry)

    n_tok = len(tokens)
    for i in range(n_tok):
        for wlen in range(win_min, win_max + 1):
            j = i + wlen
            if j > n_tok:
                continue
            cand = " ".join(tokens[k][0] for k in range(i, j))
            if abs(len(cand) - q_len) > limit:
                continue
            dist = _bounded_levenshtein(query, cand, limit)
            if dist <= limit:
                score = 1.0 - (dist / max(q_len, len(cand), 1))
                if dist == 0 or score >= 0.65:
                    raw_hits.append((dist, i, j, tokens[i][1], tokens[j - 1][1]))

    if not raw_hits:
        return []

    # Deduplicate overlapping windows, keeping the lowest-error match per occurrence.
    raw_hits.sort(key=lambda h: (h[0], abs((h[2] - h[1]) - len(q_words)), h[1]))
    chosen: list[tuple[int, int, int, int, int]] = []
    for hit in raw_hits:
        _dist, s_tok, e_tok, _se, _ee = hit
        if any(not (e_tok <= cs or s_tok >= ce) for _cd, cs, ce, _cse, _cee in chosen):
            continue
        chosen.append(hit)

    chosen.sort(key=lambda h: h[1])
    matches: list[PhraseMatch] = []
    for dist, s_tok, e_tok, start_entry_idx, end_entry_idx in chosen:
        entry = entries[start_entry_idx]
        cand = " ".join(tokens[k][0] for k in range(s_tok, e_tok))
        score = round(1.0 - (dist / max(q_len, len(cand), 1)), 4)
        matches.append(
            PhraseMatch(
                second=entry.start_s,
                sentence_id=entry.id,
                chapter_index=entry.chapter_index,
                chapter_title=entry.chapter_title,
                pct=round(entry.pct_start, 2),
                errors=dist,
                score=score,
                matched_text=cand,
                context=_context_for(entries, start_entry_idx, end_entry_idx, context_sentences),
            )
        )
    return matches
