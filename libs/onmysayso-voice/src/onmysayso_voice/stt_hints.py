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


def bound_words(words: Iterable[str], *, max_count: int, max_bytes: int) -> tuple[str, ...]:
    """Clean and bound hints to at most ``max_count`` entries and ``max_bytes`` aggregate UTF-8 bytes.

    Limits are supplied explicitly by the caller (from settings or policy); no ceiling is hard-coded here.
    """
    if max_count < 0 or max_bytes < 0:
        raise ValueError("max_count and max_bytes must be non-negative")
    if max_count == 0 or max_bytes == 0:
        return ()
    out: list[str] = []
    total_bytes = 0
    seen: set[str] = set()
    for raw in words:
        if len(out) >= max_count:
            break
        if not isinstance(raw, str):
            continue
        word = _SPACE.sub(" ", _CONTROL.sub(" ", raw)).strip()
        if not word:
            continue
        key = word.casefold()
        if key in seen:
            continue
        size = len(word.encode("utf-8"))
        if total_bytes + size > max_bytes:
            continue
        seen.add(key)
        out.append(word)
        total_bytes += size
    return tuple(out)


def hint_prompt(words: Sequence[str]) -> str | None:
    """Plain comma-separated prompt for Whisper-style ``initial_prompt`` (no label)."""
    cleaned = clean_words(words)
    return whisper_hint_prompt(list(cleaned)) if cleaned else None
