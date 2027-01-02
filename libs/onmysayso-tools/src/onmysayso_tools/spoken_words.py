"""The words somebody meant, out of what a transcript wrote down of how they said them."""

from __future__ import annotations

import re

# "D-d-dinner", "di-di-dinner"; not "t-shirt", "re-read", "so-so" or "no-no-no".
STARTED_AGAIN_RE = re.compile(r"\b(?:([a-z])-(?:\1-)*(?=\1[a-z])|([a-z]{2,3})-(?:\2-)+(?=\2[a-z]))", re.I)
# Only words that a sentence never needs twice in a row: "bye bye" and "no no no" are meant, "the light is on on the porch" and "log in in a
# minute" need both, and so does "what it is is a mess".
_SAID_AGAIN_RE = re.compile(r"\b(?:(the)(?:,?\s+\1)+|(the|a|and|we|i|to|(?<!it )is)(?:(?:-|\s+)\2)+)(?![\w'-])", re.I)


def without_stutter(text: str) -> str:
    return _SAID_AGAIN_RE.sub(lambda m: m.group(1) or m.group(2), STARTED_AGAIN_RE.sub("", text))

# A request taken back in its last words, after a pause. Without the pause the words may be its own ("tell Theo never mind").
TAKEN_BACK_RE = re.compile(r"[.,;!?]\s*(?:(?:no|oh|actually)[,\s]+)*(?:never\s*mind|don'?t(?:\s+do\s+(?:that|it))?)[.!\s]*$", re.I)
