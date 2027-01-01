"""Tell "some jazz" (a kind of music, a mood, an occasion, a decade) from the title of something."""

from __future__ import annotations

import re

from onmysayso_tools.spotify import key

# A genre or a decade names a kind by itself ("play jazz").
_GENRES = (
    "acoustic", "ambient", "bluegrass", "blues", "bossa nova", "classical", "country", "dance", "disco", "drum and bass",
    "dubstep", "electronic", "folk", "funk", "gospel", "grunge", "hip hop", "house", "indie", "instrumental", "jazz", "k pop",
    "latin", "lo fi", "lofi", "metal", "heavy metal", "opera", "piano", "pop", "punk", "r and b", "rap", "reggae", "reggaeton",
    "rock", "rock and roll", "salsa", "ska", "soul", "swing", "techno", "trance",
    "50s", "60s", "70s", "80s", "90s", "2000s", "2010s", "2020s",
)
# These are also everyday titles ("Happy", "Christmas"): a kind only when the request says so ("some", "music", "songs").
_MOODS = (
    "birthday", "calm", "chill", "christmas", "cooking", "dinner", "focus", "halloween", "happy", "holiday", "love", "meditation",
    "mellow", "party", "peaceful", "relaxing", "romantic", "sad", "sleep", "study", "summer", "upbeat", "wedding", "workout",
)
_SAME = {"fifties": "50s", "sixties": "60s", "seventies": "70s", "eighties": "80s", "nineties": "90s",
         "1950s": "50s", "1960s": "60s", "1970s": "70s", "1980s": "80s", "1990s": "90s", "xmas": "christmas"}
_AROUND = frozenset("some any a an the of and for to me my few bit little something kind sort good nice best great play "
                    "music song songs track tracks tunes hits stuff mix playlist radio station".split())
_CUE = re.compile(r"\b(?:some|something|music|songs|tracks|tunes|hits|playlist|radio|station)\b", re.I)
# "the song Jazz", "a song called Jazz", "the band Blues": a name was asked for, whatever it is also a word for.
_TITLE_SAID = re.compile(r"\b(?:the|that) (?:song|track|album|single|artist|band|group)\b|"
                         r"\b(?:song|track|album|single|artist|band|group) (?:called|named|titled)\b", re.I)


def kind_words(text: str) -> list[str]:
    """The words of ``text`` as kinds are compared: "the Eighties" and "80's" are "80s"."""
    return [_SAME.get(w, w) for w in key(text).split()]


def _phrases(words: list[str], known: tuple[str, ...]) -> list[str]:
    """``words`` without the longest known phrases in them."""
    text = f" {' '.join(words)} "
    for phrase in sorted(known, key=len, reverse=True):
        text = text.replace(f" {phrase} ", " ")
    return text.split()


def kind_asked(query: str, said: str = "") -> str:
    """The kind of music asked for ("jazz", "dinner", "80s"), or "" when ``query`` may be the name of something."""
    low = query.replace("\u2019", "'").lower()
    if any(mark in low for mark in (" by ", " from ")) or _TITLE_SAID.search(said):
        return ""
    words = kind_words(query)
    # Fillers go after the phrases, which may hold one ("drum and bass").
    moodless = _phrases(words, _GENRES)
    if [w for w in _phrases(moodless, _MOODS) if w not in _AROUND]:
        return ""
    has_genre = len(moodless) < len(words)
    has_mood = any(w in _MOODS for w in moodless)
    if not has_genre and not (has_mood and (_CUE.search(query) or _CUE.search(said))):
        return ""
    kept = f" {' '.join(words)} "
    for phrase in sorted(_GENRES + _MOODS, key=len, reverse=True):
        kept = kept.replace(f" {phrase} ", f" {phrase.replace(' ', '_')} ")
    return " ".join(w.replace("_", " ") for w in kept.split() if w not in _AROUND)
