"""Wake-word matching on STT output, and the Whisper hint prompt format.

Whisper hears the
wake word "Librarian" as "Librarians" without a hint, and a labelled hint
("Names: Librarian.") makes it drop the word entirely. A plain-name prompt
fixed it. Matching tolerates the plural/possessive mishearing so any backend
works even without hints.
"""

import re

_WORD = re.compile(r"[a-z0-9']+")
_OPTIONAL_PREFIXES = ("hey", "ok", "okay")
# Delimiters between the wake phrase and the command, incl. hyphen, en dash and em dash.
_STRIP = " ,.!?;:-\u2013\u2014"


def _variants(word: str) -> set[str]:
    return {word, word + "s", word + "'s", word + "s'"}


def match_wake(text: str, wake: str = "librarian") -> str | None:
    """Return the command after a leading wake phrase, or None if there is none.

    The wake phrase may be several words ("mr librarian", "hey jarvis"); its tokens must appear in
    order. The last token also accepts "<w>s", "<w>'s" and "<w>s'" (any case, straight or curly
    apostrophe). An optional "hey"/"ok"/"okay" may come first, unless the phrase starts with it.
    """
    wake_toks = _WORD.findall(wake.lower().replace("\u2019", "'"))
    if not wake_toks:
        return None
    # ASR and LLM output often uses a curly apostrophe; same length, so offsets still index ``text``.
    low = text.lower().replace("\u2019", "'")
    words = list(_WORD.finditer(low))
    for start in (0, 1):
        if start == 1 and not (words and words[0].group() in _OPTIONAL_PREFIXES):
            break
        got = words[start:start + len(wake_toks)]
        if len(got) < len(wake_toks):
            break
        if all(g.group() == w for g, w in zip(got[:-1], wake_toks[:-1], strict=True)) and \
                got[-1].group() in _variants(wake_toks[-1]):
            return text[got[-1].end():].lstrip(_STRIP).strip()
    return None


def whisper_hint_prompt(names: list[str]) -> str | None:
    """Whisper initial_prompt for vocabulary biasing: plain names, no label."""
    if not names:
        return None
    return ", ".join(names) + "."


def wake_exact(text: str, wake: str = "librarian") -> bool:
    """True if the text starts with the wake phrase spelled exactly (no plural/possessive mishearing).

    Stricter than ``match_wake``: used to score whether a backend *hears* the wake word, not whether the
    tolerant matcher would still fire.
    """
    wake_toks = _WORD.findall(wake.lower().replace("\u2019", "'"))
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    if not wake_toks:
        return False
    if words[:1] and words[0] in _OPTIONAL_PREFIXES and wake_toks[0] not in _OPTIONAL_PREFIXES:
        words = words[1:]
    return words[:len(wake_toks)] == wake_toks
