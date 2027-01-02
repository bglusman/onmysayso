"""Wake-phrase gating for the shared voice loop: a turn counts only after a wake phrase, then a conversation stays open.

Every utterance is already transcribed, so v1 gates on the TRANSCRIPT (``TranscriptWakeDetector``). The gate asks a
``WakeDetector``, so an acoustic detector (a keyword spotter on the audio, e.g. openWakeWord) can replace it later without
touching the core: it gets the transcript AND the utterance audio. Nothing here stores or logs text: only counts.

Two listening modes, switchable at run time for the life of one call (state is in memory, never persisted):
``always``     every utterance is a turn (today's behaviour);
``wake_word``  a turn needs a wake phrase, which is stripped before the text goes on. A bare wake phrase opens the
               conversation with a short acknowledgement. After a wake, follow-ups need no phrase until ``idle_s``
               passes in silence, or the speaker says "stop" or "that's all". Each speaker has their own window.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from onmysayso_voice.wake import is_word_char, word_spans

log = logging.getLogger("onmysayso_voice.wake")

ALWAYS, WAKE_WORD = "always", "wake_word"
LISTENING_MODES = (ALWAYS, WAKE_WORD)
DEFAULT_PHRASES = ("librarian", "hey librarian")
DEFAULT_IDLE_S = 20.0

_DELIMS = " ,.!?;:-–—…\"'“”‘’«»()"
# Leading filler words an utterance may open with before the wake phrase ("um, librarian ...").
_FILLERS = frozenset({"um", "uh", "uhm", "er", "erm", "ah", "hmm", "so", "well", "ok", "okay", "hey", "hi", "oh", "yo"})
_MAX_FILLERS = 3
_BARE_ONLY = frozenset({"library"})  # a mishearing of "librarian" that counts only when it is the whole utterance
_CLOSERS = frozenset({"stop", "stop listening", "that's all", "that is all", "thats all", "that will be all",
                      "that's it", "that is it", "all done"})
_DISMISSALS = frozenset({"never mind", "nevermind", "forget it", "forget about it", "cancel", "cancel that"})
_CLOSER_LEAD = ("please ", "ok ", "okay ", "alright ", "all right ", "thanks ", "thank you ", "um ", "uh ")
_CLOSER_TAIL = (" thanks", " thank you", " please", " now")


@dataclass(frozen=True)
class WakeMatch:
    """A detected wake. ``command`` is the utterance with the wake phrase (and leading fillers) removed; it is the
    empty string for a bare wake phrase."""

    command: str


class WakeDetector(Protocol):
    def detect(self, text: str, pcm: bytes) -> WakeMatch | None:
        """A match when this utterance starts with the wake phrase, else None. ``pcm`` is the 16 kHz mono utterance
        audio, for a detector that listens rather than reads."""


def _fold(text: str) -> str:
    """Lower case with curly quotes straightened, keeping the length (so offsets still index the original text)."""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text).translate(_QUOTES)


_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1:]


def _token_matches(heard: str, want: str) -> bool:
    """One word of the phrase. STT variants: plural or possessive ("librarians", "librarian's"), and one slipped letter on
    a long word ("librarien"). A short word must match exactly, and a different word ("library") never does."""
    if heard == want:
        return True
    if len(want) < 7:
        return False
    base = heard
    for suffix in ("'s", "s'", "s"):
        if base.endswith(suffix) and len(base) > len(suffix):
            base = base[:-len(suffix)]
            break
    return base == want or _within_one_edit(base, want) or _within_one_edit(heard, want)


def _exact_patterns(phrase: tuple[str, ...]) -> list[re.Pattern[str]]:
    """Exact regexes for ``phrase`` and any single pair of neighbouring words joined (e.g. ``"say so"`` -> ``"sayso"``)."""
    forms = [phrase]
    for i in range(len(phrase) - 1):
        forms.append((*phrase[:i], phrase[i] + phrase[i + 1], *phrase[i + 2:]))
    return [
        re.compile(r"^\s*" + r"\s+".join(re.escape(w) for w in form))
        for form in dict.fromkeys(forms)
    ]


class TranscriptWakeDetector:
    """Matches the configured phrases at the start of the transcript, after up to three filler words."""

    def __init__(self, phrases: tuple[str, ...] = DEFAULT_PHRASES) -> None:
        cleaned = [tuple(_tokens(p)) for p in phrases]
        self._phrases = sorted((p for p in cleaned if p), key=len, reverse=True)
        if not self._phrases:
            raise ValueError("a wake detector needs at least one non-blank phrase")
        self._exact = tuple(pat for phrase in self._phrases for pat in _exact_patterns(phrase))

    def detect_exact(self, text: str, pcm: bytes = b"") -> WakeMatch | None:
        """Match only an exact configured phrase at the start (including two neighbouring words joined, e.g. ``SaySo``;
        no fillers, plural, possessive, typo, split words, or punctuation inside the phrase)."""
        del pcm
        text = unicodedata.normalize("NFC", text)
        low = _fold(text)
        for pat in self._exact:
            m = pat.match(low)
            if m is not None and not (m.end() < len(low) and is_word_char(low[m.end()])):  # ends at a word's end
                rest = text[m.end():].lstrip(_DELIMS).strip()
                return WakeMatch(rest if _tokens(rest) else "")
        return None

    def detect(self, text: str, pcm: bytes) -> WakeMatch | None:
        text = unicodedata.normalize("NFC", text)
        low = _fold(text)  # same length, so offsets still index ``text``
        words = [(w.strip("'"), end) for w, end in word_spans(low) if w.strip("'")]
        for skip in range(_MAX_FILLERS + 1):
            if skip and (len(words) < skip or words[skip - 1][0] not in _FILLERS):
                break
            for phrase in self._phrases:
                end = _match_phrase(words, skip, phrase)
                if end is not None:
                    rest = text[words[end - 1][1]:].lstrip(_DELIMS).strip()
                    return WakeMatch(rest if _tokens(rest) else "")  # only punctuation left: a bare wake
            # A muffled "librarian" often comes out as just "library". Alone that is a bare wake (the cost of a false one is a
            # "Yes?"); with more words after it, it stays ordinary speech ("library, start the timer").
            if len(words) == skip + 1 and words[skip][0] in _BARE_ONLY:
                return WakeMatch("")
        return None


def _match_phrase(words: list[tuple[str, int]], start: int, phrase: tuple[str, ...]) -> int | None:
    """Index just past the phrase if ``words`` holds it from ``start``, else None. A long word may arrive split in two
    by the STT ("library an", "libra rian"): the two parts, each at least two letters, are tried joined. Two adjacent
    words of the phrase may also arrive joined as one ("say so" as "SaySo" / "Sayso")."""
    i, j = start, 0
    while j < len(phrase):
        want = phrase[j]
        if i >= len(words):
            return None
        if _token_matches(words[i][0], want):
            i += 1
            j += 1
        elif (j + 1 < len(phrase) and words[i][0] == want + phrase[j + 1]):
            i += 1
            j += 2
        elif (len(want) >= 7 and i + 1 < len(words) and min(len(words[i][0]), len(words[i + 1][0])) >= 2
              and _token_matches(words[i][0] + words[i + 1][0], want)):
            i += 2
            j += 1
        else:
            return None
    return i


def _tokens(text: str) -> list[str]:
    return [w for w in (m.strip("'") for m, _ in word_spans(_fold(unicodedata.normalize("NFC", text)))) if w]


def plain_words(text: str) -> str:
    """Without the politeness around it, and said once: "Okay, thanks, stop, stop!" is "stop"."""
    t = " ".join(_tokens(text))
    changed = True
    while changed:  # politeness words may stack ("um, okay, that's all, thanks, now")
        changed = False
        for lead in _CLOSER_LEAD:
            if t.startswith(lead):
                t, changed = t[len(lead):], True
        for tail in _CLOSER_TAIL:
            if t.endswith(tail):
                t, changed = t[:-len(tail)], True
    return re.sub(r"^(.+?)(?: \1)+$", r"\1", t)  # said several times ("stop, stop!") it is said once


def is_closer(text: str) -> bool:
    """"stop" or "that's all" (with a little politeness around it): the speaker ends the conversation window."""
    return plain_words(text) in _CLOSERS


# A stop or a pause that can only be about what plays. Anything more in the sentence is for the model.
PLAIN_STOP_PAUSE = re.compile(
    r"(stop|pause)(?: (?:it|that|playing(?: it| that)?|(?:playing )?(?:the |this |my )?(?:music|song|track|book|audiobook|playback)))?"
)


def says_stop(text: str) -> bool:
    """A bare "stop", with a little politeness around it."""
    return plain_words(text) == "stop"


def asks_stop_or_pause(text: str) -> bool:
    """A plain "stop" or "pause" (e.g. "stop the music", "pause it"), with a little politeness around it."""
    return PLAIN_STOP_PAUSE.fullmatch(plain_words(text)) is not None


Action = Literal["pass", "drop", "ack", "closed"]


@dataclass(frozen=True)
class GateDecision:
    """``pass``: continue with ``text``. ``drop``: not for the assistant. ``ack``: a bare wake, speak ``text``.
    ``closed``: the window was closed on request, speak ``text``."""

    action: Action
    text: str = ""
    kind: Literal["wake", "followup", "engaged"] | None = None


class WakeGate:
    def __init__(self, detector: WakeDetector | None = None, *, mode: str = ALWAYS, idle_s: float = DEFAULT_IDLE_S,
                 ack: str = "Yes?", close_ack: str = "Okay.", clock: Callable[[], float] = lambda: time.monotonic(),  # looked up at each use: tests make up time
                 switchable: bool = True) -> None:
        """``switchable=False``: nobody can change the mode by asking (a device that is always in the room, not one call)."""
        if mode not in LISTENING_MODES:
            raise ValueError(f"listening mode must be one of {LISTENING_MODES}, got {mode!r}")
        if idle_s <= 0:
            raise ValueError("the conversation window needs a positive idle timeout")
        self._detector = detector or TranscriptWakeDetector()
        self._mode, self._idle_s, self._ack, self._close_ack, self._clock = mode, idle_s, ack, close_ack, clock
        self.switchable = switchable
        self._open_until: dict[str, float] = {}
        self._after_bare_wake: set[str] = set()  # per speaker: the next admitted utterance counts as "wake"
        self.counts = {"wakes": 0, "bare_wakes": 0, "ignored": 0, "followups": 0, "closed_by_request": 0,
                       "closed_by_timeout": 0, "mode_changes": 0}

    @property
    def mode(self) -> str:
        return self._mode

    def window_open(self, identity: str) -> bool:
        return self._open_until.get(identity, 0.0) > self._clock()

    def just_woke(self, identity: str) -> bool:
        """What ``identity`` says next is the first thing after a bare wake word."""
        return identity in self._after_bare_wake

    def set_mode(self, mode: str, *, identity: str | None = None) -> None:
        """Change the mode for the rest of this call. Going to ``wake_word`` counts as a wake by ``identity`` (the
        speaker who asked), so the conversation continues without saying the phrase again."""
        if mode not in LISTENING_MODES:
            raise ValueError(f"listening mode must be one of {LISTENING_MODES}, got {mode!r}")
        changed = mode != self._mode
        self._mode = mode
        if changed:  # asking for the mode the call is already in must not close anyone else's conversation
            self._open_until.clear()
            self._after_bare_wake.clear()
        if mode == WAKE_WORD and identity is not None:
            self._open_until[identity] = self._clock() + self._idle_s
        self.counts["mode_changes"] += changed
        log.info("wake_gate mode=%s changed=%s mode_changes=%d", mode, changed, self.counts["mode_changes"])

    def open_window(self, identity: str, seconds: float, *, woke: bool = False) -> None:
        """A short conversation window for ``identity`` without a wake phrase (the assistant spoke first: a timer is due,
        and "snooze" or "stop" should work). Never shortens a window already open; no effect in ``always`` mode."""
        if self._mode == WAKE_WORD and seconds > 0:
            self._open_until[identity] = max(self._open_until.get(identity, 0.0), self._clock() + seconds)
            if woke:  # the wake model heard them: what comes next counts as said after a wake word
                self._after_bare_wake.add(identity)

    def hand_over(self, old: str, new: str) -> None:
        """The conversation at one microphone goes on with another person."""
        if old in self._open_until:
            self._open_until[new] = max(self._open_until.get(new, 0.0), self._open_until[old])
        if old in self._after_bare_wake:
            self._after_bare_wake.add(new)
            if old != new:
                self._after_bare_wake.discard(old)

    def close_window(self, identity: str) -> None:
        """End ``identity``'s conversation without a word (they muted their microphone): the phrase is needed again."""
        self._open_until.pop(identity, None)
        self._after_bare_wake.discard(identity)

    def touch(self, identity: str) -> None:
        """Activity (a reply was heard): an open window restarts its idle timer, so a long answer cannot eat it."""
        if self._mode == WAKE_WORD and identity in self._open_until:  # even if the idle time ran out during a long reply
            self._open_until[identity] = self._clock() + self._idle_s

    def for_us(self, identity: str, text: str, pcm: bytes) -> bool:
        """Whether ``admit`` would let this through, without changing anything."""
        return self._mode == ALWAYS or self.window_open(identity) or self._detector.detect(text, pcm) is not None

    def is_followup(self, identity: str, text: str, pcm: bytes) -> bool:
        """True when ``wake_word`` mode is on and this utterance rides an open window with no wake phrase (read-only)."""
        return (self._mode == WAKE_WORD and not self.just_woke(identity)
                and self.window_open(identity) and self._detector.detect(text, pcm) is None)

    def starts_anew(self, text: str, pcm: bytes) -> bool:
        """A goodbye, a "never mind" or the wake phrase: never the rest of the sentence before it."""
        return is_closer(text) or plain_words(text) in _DISMISSALS or self._detector.detect(text, pcm) is not None

    def commands(self, text: str, pcm: bytes) -> bool:
        """``text`` asks for silence or attention in any mode: a closer ("stop") or something that starts with the wake phrase."""
        return is_closer(text) or self._detector.detect(text, pcm) is not None

    def _match_exact(self, text: str, pcm: bytes) -> WakeMatch | None:
        if isinstance(self._detector, TranscriptWakeDetector):
            return self._detector.detect_exact(text, pcm)
        return self._detector.detect(text, pcm)

    def strip_wake(self, text: str, pcm: bytes) -> str:
        """Remove a leading exact wake phrase when more words follow, without changing any window state."""
        match = self._match_exact(text, pcm)
        return match.command if match is not None and match.command else text

    def admit(self, identity: str, text: str, pcm: bytes, *, engaged: bool = False) -> GateDecision:
        """``engaged``: an activity (a game) is waiting on this speaker, so their answer is for us without a wake phrase."""
        if self._mode == ALWAYS:
            match = self._match_exact(text, pcm)
            if match is not None:
                return GateDecision("pass", match.command if match.command else text, kind="wake")
            return GateDecision("pass", text, kind="followup")
        if engaged:
            match = self._detector.detect(text, pcm)
            self._open_until[identity] = self._clock() + self._idle_s
            self._after_bare_wake.discard(identity)
            self.counts["followups"] += 1
            return GateDecision("pass", match.command if match is not None and match.command else text, kind="engaged")
        now = self._clock()
        match = self._detector.detect(text, pcm)
        if match is not None:
            self.counts["wakes"] += 1
            if match.command and is_closer(match.command) and not says_stop(match.command):
                # "Librarian, that's all": the phrase plus a goodbye ends the conversation. A bare "stop" after the
                # phrase still goes to the core, where it stops a game or an answer.
                self._open_until.pop(identity, None)
                self._after_bare_wake.discard(identity)
                self.counts["closed_by_request"] += 1
                self._log("close")
                return GateDecision("closed", self._close_ack)
            self._open_until[identity] = now + self._idle_s
            bare = not match.command
            if bare:
                self._after_bare_wake.add(identity)
            else:
                self._after_bare_wake.discard(identity)
            self.counts["bare_wakes"] += bare
            self._log("wake", bare=bare)
            return GateDecision("ack", self._ack, kind="wake") if bare else GateDecision("pass", match.command, kind="wake")
        until = self._open_until.get(identity)
        if until is not None and until > now:
            after_bare = identity in self._after_bare_wake
            self._after_bare_wake.discard(identity)
            if is_closer(text):
                del self._open_until[identity]
                self.counts["closed_by_request"] += 1
                self._log("close")
                return GateDecision("closed", self._close_ack)
            self._open_until[identity] = now + self._idle_s
            self.counts["followups"] += 1
            return GateDecision("pass", text, kind="wake" if after_bare else "followup")
        if until is not None:
            del self._open_until[identity]
            self._after_bare_wake.discard(identity)
            self.counts["closed_by_timeout"] += 1
            self._log("timeout")
        self.counts["ignored"] += 1
        self._log("ignored")
        return GateDecision("drop")

    def _log(self, event: str, **extra: object) -> None:
        c = self.counts
        log.info("wake_gate event=%s wakes=%d ignored=%d followups=%d closed=%d timeouts=%d%s", event, c["wakes"],
                 c["ignored"], c["followups"], c["closed_by_request"], c["closed_by_timeout"],
                 "".join(f" {k}={v}" for k, v in extra.items()))
