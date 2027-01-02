"""The words somebody meant, out of what a transcript wrote down of how they said them."""

from __future__ import annotations

import re
from collections.abc import Callable

# "D-d-dinner", "di-di-dinner"; not "t-shirt", "re-read", "so-so" or "no-no-no".
STARTED_AGAIN_RE = re.compile(r"\b(?:([a-z])-(?:\1-)*(?=\1[a-z])|([a-z]{2,3})-(?:\2-)+(?=\2[a-z]))", re.I)
# Only words that a sentence never needs twice in a row: "bye bye" and "no no no" are meant, "the light is on on the porch" and "log in in a
# minute" need both, and so does "what it is is a mess".
_SAID_AGAIN_RE = re.compile(r"\b(?:(the)(?:,?\s+\1)+|(the|a|and|we|i|to|(?<!it )is)(?:(?:-|\s+)\2)+)(?![\w'-])", re.I)


def without_stutter(text: str) -> str:
    return _SAID_AGAIN_RE.sub(lambda m: m.group(1) or m.group(2), STARTED_AGAIN_RE.sub("", text))

# A request taken back in its last words, after a pause. Without the pause the words may be its own ("tell Theo never mind").
TAKEN_BACK_RE = re.compile(r"[.,;!?]\s*(?:(?:no|oh|actually)[,\s]+)*(?:never\s*mind|don'?t(?:\s+do\s+(?:that|it))?)[.!\s]*$", re.I)

# Asked to wait in a sentence of its own after a request. As above, without the pause the words may be the request's own.
HELD_BACK_RE = re.compile(r"[.,;!?]\s*(?:(?:no|oh|ok|okay|actually)[,\s]+)*(?:hold\s+on|hang\s+on|wait(?:\s+a\s+(?:second|sec|minute|moment))?"
                          r"|(?:one|just\s+a)\s+(?:second|sec|minute|moment))[.!?\s]*$", re.I)
# A question put to a request just made: "...? why would I do that". A question mark is what tells it from "ask why the bill went up".
ASKED_AFTER_RE = re.compile(r"\?\s*(?:(?:but|and|or|actually)\s+)?(?:why|how|what|who|is\s+(?:that|this)|was\s+that|(?:should|would|do|did|am)\s+I|did\s+you)\b", re.I)

# Asked to wait and nothing else, in answer to a question of ours: no answer, and no refusal. "No, wait" is not here: it takes something back.
WAIT_ONLY_RE = re.compile(
    r"^\s*(?:(?:um+|uh+|er|hmm|oh|ok|okay|yes|yeah|actually)\b[\s,.]*)*"
    r"(?:(?:(?:hold\s+on|hang\s+on|wait)(?:[\s,]+(?:(?:just\s+)?(?:a|one)\s+(?:sec|second|moment|minute)))?"
    r"|(?:just|give\s+(?:me|us))\s+(?:a|one)\s+(?:sec|second|moment|minute)|one\s+(?:sec|second|moment))\b[\s,.!]*)+"
    r"(?:please)?[\s.!]*$",
    re.I,
)
# In what a reminder is for these are its own words ("tell Theo to hold on"), not a time taken back or a word that says where.
_OWN_WAIT_RE = re.compile(
    r"(?:(?<=\bto )|(?<=\bto just )|(?<=\band )|(?<=\bshould )|(?<=\bthe ))"
    r"(?:(?:hold|hang)\s+on|wait(?:\s+a\s+(?:second|sec|minute|moment))?)\b",
    re.I,
)


def set_aside_waits(text: str) -> tuple[str, Callable[[str], str]]:
    """``text`` with such words swapped for ones that no rule reads anything into, and what puts them back word for word."""
    kept: list[str] = []

    def _aside(m: re.Match[str]) -> str:
        kept.append(m.group(0))
        return f"zzkept{chr(ord('a') + len(kept) - 1)}"

    return _OWN_WAIT_RE.sub(_aside, text), lambda said: re.sub(r"zzkept([a-z])", lambda m: kept[ord(m.group(1)) - ord("a")], said)
