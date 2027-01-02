"""Wake-word matching on STT output, and the Whisper hint prompt format.

Whisper hears the
wake word "Librarian" as "Librarians" without a hint, and a labelled hint
("Names: Librarian.") makes it drop the word entirely. A plain-name prompt
fixed it. Matching tolerates the plural/possessive mishearing so any backend
works even without hints.
"""

import unicodedata


def is_word_char(ch: str) -> bool:
    """A letter, digit or combining mark of any script, an apostrophe, or a joiner inside a word (Persian, Indic)."""
    return unicodedata.category(ch)[0] in "LNM" or ch in "'\u200c\u200d"


def word_spans(text: str) -> list[tuple[str, int]]:
    """``(word, end)`` for each word of ``text``, in any script. A script written without spaces (Chinese, Japanese,
    Thai) gives one word per run."""
    out: list[tuple[str, int]] = []
    start: int | None = None
    for i, ch in enumerate(text + " "):
        if is_word_char(ch):
            start = i if start is None else start
        elif start is not None:
            word, start = text[start:i], None
            if any(c.isalnum() or c == "'" for c in word):  # not a lone mark (the one in an emoji) or joiner
                out.append((word, i))
    return out


def _split(text: str) -> list[str]:
    return [w for w, _ in word_spans(unicodedata.normalize("NFC", text).lower().replace("\u2019", "'"))]

_OPTIONAL_PREFIXES = ("hey", "ok", "okay")
# Delimiters between the wake phrase and the command, incl. hyphen, en dash and em dash.
_STRIP = " ,.!?;:-\u2013\u2014"


def _variants(word: str) -> set[str]:
    return {word, word + "s", word + "'s", word + "s'"}


def _match_tokens(words: list[str], start: int, wake_toks: list[str], *, allow_variants: bool) -> int | None:
    """Index just past ``wake_toks`` if ``words`` matches from ``start``, else None.

    Two adjacent wake tokens also match when speech-to-text joins them into one word
    (e.g. ``"say so"`` matches ``"SaySo"`` / ``"Sayso"``).
    """
    i, j = start, 0
    while j < len(wake_toks):
        if i >= len(words):
            return None
        is_last = j == len(wake_toks) - 1
        want = wake_toks[j]
        if words[i] == want or (allow_variants and is_last and words[i] in _variants(want)):
            i += 1
            j += 1
            continue
        if j + 1 < len(wake_toks):
            joined = want + wake_toks[j + 1]
            pair_last = j + 1 == len(wake_toks) - 1
            if words[i] == joined or (allow_variants and pair_last and words[i] in _variants(joined)):
                i += 1
                j += 2
                continue
        return None
    return i


def match_wake(text: str, wake: str = "librarian") -> str | None:
    """Return the command after a leading wake phrase, or None if there is none.

    The wake phrase may be several words ("mr librarian", "hey jarvis"); its tokens must appear in
    order. Two adjacent words of the phrase also match when joined as one ("say so" matches "SaySo").
    The last token (or joined final pair) also accepts "<w>s", "<w>'s" and "<w>s'" (any case, straight
    or curly apostrophe). An optional "hey"/"ok"/"okay" may come first, unless the phrase starts with it.
    """
    wake_toks = _split(wake)
    if not wake_toks:
        return None
    # ASR and LLM output often uses a curly apostrophe; same length, so offsets still index ``text``.
    text = unicodedata.normalize("NFC", text)
    spans = word_spans(text.lower().replace("\u2019", "'"))
    words = [word for word, _ in spans]
    for start in (0, 1):
        if start == 1 and not (words and words[0] in _OPTIONAL_PREFIXES):
            break
        end = _match_tokens(words, start, wake_toks, allow_variants=True)
        if end is not None:
            return text[spans[end - 1][1]:].lstrip(_STRIP).strip()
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
    wake_toks = _split(wake)
    words = _split(text)
    if not wake_toks:
        return False
    start = 1 if words[:1] and words[0] in _OPTIONAL_PREFIXES and wake_toks[0] not in _OPTIONAL_PREFIXES else 0
    return _match_tokens(words, start, wake_toks, allow_variants=False) is not None
