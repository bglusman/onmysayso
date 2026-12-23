"""Echo and barge-in policy hooks. The default is mute-while-playing: while the reply plays nobody is heard and
nobody can interrupt, so the agent never answers its own voice coming back through a speaker. A transport whose
clients cancel echo can ship a policy that listens while playing and allows barge-in."""

from __future__ import annotations

import re
import unicodedata
from typing import Protocol

from librarian_voice.transport.types import Speaker


class PlaybackPolicy(Protocol):
    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        """False: drop this speaker's audio (it is not even segmented)."""
        ...

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        """True: cut the playing reply now (asked only while audio is being listened to). ``speech_ms`` is how much speech
        (audio time) the speaker's current utterance holds; ``played_ms`` how long the reply has been playing."""
        ...


class MuteWhilePlaying:
    ignore_ms = 0

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not playing

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        return False


class BargeIn:
    """Listen while the reply plays and cut it when someone talks over it: at least ``min_speech_ms`` of speech, heard once
    the reply has played ``ignore_ms`` (its start can echo back before a client's echo canceller settles). Only for
    transports whose clients cancel echo (browsers in a call do); a loudspeaker room needs ``MuteWhilePlaying``."""

    def __init__(self, *, min_speech_ms: int = 250, ignore_ms: int = 200) -> None:
        self._min, self._ignore = min_speech_ms, ignore_ms

    @property
    def ignore_ms(self) -> int:
        """Speech heard before the reply has played this long does not count toward a cut."""
        return self._ignore

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return True

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        return playing and speaking and played_ms >= self._ignore and speech_ms >= self._min


FILLERS = frozenset({"uh", "um", "uhm", "umm", "er", "erm", "ah", "eh", "oh", "hm", "hmm", "hmmm", "mm", "mmm", "mhm",
                     "mmhmm", "huh", "uhhuh",
                     "э", "ээ", "эээ", "эм", "хм", "мм",  # Russian
                     "えっと", "えーと", "えー", "あのー", "あの", "うーん", "まあ"})  # Japanese
# Whole transcripts Whisper invents from near-silence or noise; a real interruption is never only one of these.
HALLUCINATIONS = frozenset({"thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
                            "you", "bye", "bye bye", "the", "i", "so", "okay", "ok", "yeah",
                            "спасибо за просмотр", "продолжение следует", "ご視聴ありがとうございました"})
MAX_REPEATS = 3  # one word said more often than this in a row is taken for a speech-to-text loop
_CJK = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FFFF))  # kana and Han


def _is_cjk(ch: str) -> bool:
    return any(lo <= ord(ch) <= hi for lo, hi in _CJK)


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM" or ch == "'"  # letters, digits and combining marks of any script


def _tokens(text: str) -> list[str]:
    """Words and CJK runs: maximal runs of letters/digits of one kind (CJK or not), split on whitespace and punctuation."""
    out: list[str] = []
    cur = ""
    for ch in unicodedata.normalize("NFC", text):
        if _is_letter(ch) and (not cur or _is_cjk(ch) == _is_cjk(cur[-1])):
            cur += ch
            continue
        if cur:
            out.append(cur)
        cur = ch if _is_letter(ch) else ""
    return [*out, cur] if cur else out


def echo_words(text: str) -> list[str]:
    """The words of ``text`` in order, in any script, to compare speech with a reply. A Japanese or Chinese run has no spaces, so
    it is given as its overlapping pairs of characters: a part of a run then still matches."""
    out: list[str] = []
    for w in (t.strip("'") for t in _tokens(text.lower().replace("\u2019", "'"))):
        out += [w[i:i + 2] for i in range(max(1, len(w) - 1))] if w and _is_cjk(w[0]) else [w] if w else []
    return out


def count_real_words(text: str) -> int:
    """Words in a transcript that count as someone talking, in any script: not filler ('uh', 'um', 'えっと'), not
    punctuation, not a bracketed sound tag ('[BLANK_AUDIO]', '(music)'), and not a known Whisper hallucination on its own
    ('thank you', 'you'). Fillers go first, so 'um thank you' is a hallucination too; 'thank you' inside a longer
    sentence still counts. A word is a run of letters/digits between whitespace or punctuation. Japanese and Chinese
    have no spaces, so a run of kana/Han characters counts ceil(len / 2) words (two characters are about one word).
    Thai and other unspaced scripts are not split (each run is one word)."""
    t = re.sub(r"[\[(][^\])]*[\])]", " ", text.lower().replace("\u2019", "'"))
    tokens = [w for w in _tokens(t) if w.strip("'") and w not in FILLERS]
    if " ".join(tokens) in HALLUCINATIONS or "".join(tokens) in HALLUCINATIONS:
        return 0
    sentences = [p for p in re.split(r"[.!?。！？]+", t) if _tokens(p)]
    if len(sentences) > 1 and not any(count_real_words(p) for p in sentences):
        return 0  # 'Thank you. Thank you.', 'Thank you. Bye.': several inventions are still inventions
    if len(set(tokens)) == 1 and len(tokens) > 1 and (len(tokens) > MAX_REPEATS or tokens[0] in HALLUCINATIONS):
        return 1  # 'you you you', or a decoder loop, is one word, repeated; 'no, no' and 'wait, wait, wait' are said
    return sum((len(w) + 1) // 2 if _is_cjk(w[0]) else 1 for w in tokens)
