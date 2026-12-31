"""Normalize household and personal word lists used as speech-to-text hints.

Hints are recognition bias only: never authority, never identity, never spoken back, and never logged.
No count or length ceiling lives here; limits belong in household policy.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from onmysayso_voice.wake import whisper_hint_prompt

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_SPACE = re.compile(r"\s+")


def clean_words(words: Iterable[str]) -> tuple[str, ...]:
    """Strip control chars, collapse whitespace, drop blanks, deduplicate case-insensitively."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in words:
        word = _SPACE.sub(" ", _CONTROL.sub(" ", raw)).strip()
        if not word:
            continue
        key = word.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(word)
    return tuple(out)


def hint_prompt(words: Sequence[str]) -> str | None:
    """Plain comma-separated prompt for Whisper-style ``initial_prompt`` (no label)."""
    cleaned = clean_words(words)
    return whisper_hint_prompt(list(cleaned)) if cleaned else None
