"""Group a streamed LLM token stream into speakable clauses for streaming TTS."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

_CLAUSE_END = re.compile(r"[.!?;:,\n]")
ABBREV_END = re.compile(r"(?:^|\s)(?:e\.g|i\.e|mr|mrs|ms|dr|prof|vs|st|[a-z](?:\.[a-z])+)\.$", re.IGNORECASE)


class Clauses:
    """Speakable clauses of a reply that arrives in pieces: ``feed`` each one, then ``rest``.

    A clause is ready when the buffer ends in punctuation (.,;:!?) or newline and holds at least ``min_chars`` characters
    (``first_min_chars`` for the very first one, to cut TTFA). Decimal points ("3.5") and ellipsis-like runs are not
    boundaries until followed by whitespace."""

    def __init__(self, min_chars: int = 12, first_min_chars: int = 5) -> None:
        self._min, self._first_min = min_chars, first_min_chars
        self._buf, self._first = "", True

    def feed(self, token: str) -> list[str]:
        self._buf += token
        out: list[str] = []
        while True:
            cut = _find_cut(self._buf, self._first_min if self._first else self._min)
            if cut is None:
                return out
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:]
            if chunk:
                self._first = False
                out.append(chunk)

    def rest(self) -> list[str]:
        tail, self._buf = self._buf.strip(), ""
        return [tail] if tail else []


def clause_chunks(tokens: Iterable[str], min_chars: int = 12, first_min_chars: int = 5) -> Iterator[str]:
    """Group a token stream into speakable clauses for TTS (see ``Clauses``); the remainder is flushed at the end."""
    clauses = Clauses(min_chars, first_min_chars)
    for tok in tokens:
        yield from clauses.feed(tok)
    yield from clauses.rest()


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
