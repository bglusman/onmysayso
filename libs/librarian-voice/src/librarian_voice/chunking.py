"""Group a streamed LLM token stream into speakable clauses for streaming TTS."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_CLAUSE_END = re.compile(r"[.!?;:,\n]")
ABBREV_END = re.compile(r"(?:^|\s)(?:e\.g|i\.e|mr|mrs|ms|dr|prof|vs|st|[a-z](?:\.[a-z])+)\.$", re.IGNORECASE)


def clause_chunks(tokens: Iterable[str], min_chars: int = 12, first_min_chars: int = 5) -> Iterator[str]:
    """Group a token stream into speakable clauses for TTS.

    Emit when the buffer ends in punctuation (.,;:!?) or newline and holds at least ``min_chars`` characters
    (``first_min_chars`` for the very first chunk, to cut TTFA). Decimal points ("3.5") and ellipsis-like
    runs are not boundaries until followed by whitespace. The remainder is flushed at the end.
    """
    buf = ""
    first = True
    for tok in tokens:
        buf += tok
        while True:
            need = first_min_chars if first else min_chars
            cut = _find_cut(buf, need)
            if cut is None:
                break
            chunk, buf = buf[:cut].strip(), buf[cut:]
            if chunk:
                first = False
                yield chunk
    tail = buf.strip()
    if tail:
        yield tail


def _find_cut(buf: str, need: int) -> int | None:
    for m in _CLAUSE_END.finditer(buf):
        end = m.end()
        if end < need:
            continue
        if m.group() == "." and ABBREV_END.search(buf[:end]):
            continue  # "e.g." and "Dr." end a word, not a clause
        # only a boundary once we see what follows (whitespace) so "3.5" is not split
        if end < len(buf) and buf[end].isspace():
            return end
        if m.group() == "\n":
            return end
    return None


# ---------------------------------------------------------------- memory
