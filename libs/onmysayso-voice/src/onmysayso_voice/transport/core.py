"""The transport-neutral voice core: per speaker, VAD segmenting -> speech to text -> access -> brain -> speech.

Everything platform- or vendor-specific is injected: the ``Transport`` (audio in and out), the ``Transcriber`` and
``Synthesizer`` (Wyoming in the LiveKit app), the ``Brain`` (the shim's OpenAI endpoint) and an optional ``VoiceId``.
Speakers are served concurrently (the P1 ``AgentSession`` hears one participant at a time); replies are spoken one at
a time, so the room has a single voice. Transcripts are household content and are never logged here.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import re
import time
import uuid
from pathlib import Path
from collections import Counter, deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Collection, Coroutine
from dataclasses import dataclass, field, replace
from typing import Any, NewType, Protocol, cast

from onmysayso_voice.handsfree import looks_unfinished
from onmysayso_voice.speakerid.access import Cap, TurnAccess
from onmysayso_voice.speakerid.policy import Decision, Tier
from onmysayso_voice.speakerid.picker import KnownBy, judged_from_turn
from onmysayso_voice.transport.access import access_for
from onmysayso_voice.transport.policy import MuteWhilePlaying, PlaybackPolicy, count_real_words, echo_words
from onmysayso_voice.transport.careful_stt import CarefulTranscriber
from onmysayso_voice.transport.child_training import ChildTraining
from onmysayso_voice.transport.raw_audio import EVERYONE, CallAudioLog, RawAudioCapture, prune_old_calls, recording_status
from onmysayso_voice.transport.reply_budget import (DEFAULT_DETAIL_WORDS, OFFER, absolute_for, budget, early_prefix,
                                                     early_sentence, is_continue, last_question, wants_detail)
from onmysayso_voice.transport.segment import FRAME_MS, EnergyVad, Segmenter, VoiceActivity
from onmysayso_voice.transport.types import SAMPLE_RATE, KeptHomeLine, Speaker, SpeakerStream, Transport, TurnCheck, VoicePermit
from onmysayso_voice.transport.wake_gate import (ALWAYS, LISTENING_MODES, WakeGate, asks_stop_or_pause, is_closer,
                                                 plain_words, says_stop)

log = logging.getLogger("onmysayso_voice.transport")
_CLOCK_DOMAIN = uuid.uuid4().hex  # one process lifetime, so restarts cannot be mixed in reports
HISTORY_TURNS = 3  # turns (question and answer) kept per ACCOUNT for the life of the call (never shared between accounts)
REST_TTL_S = 90.0  # the part of a long reply held back for "go on" is forgotten after this long
NOTIFY_FOLLOWUP_S = 10.0  # after the assistant speaks first (a timer is due), a short window needs no wake phrase
# What is said instead when somebody who is not an adult would hear it too: no label, and nothing about an errand.
# An announcement (and a reminder) waits while somebody is saying something to the assistant, this long at most, and is then said
# anyway. A timer or an alarm does not wait: how those ring is not settled (issue #186).
ANNOUNCE_WAIT_S = 30.0
WAITING_KINDS = frozenset({"announcement", "reminder"})
ANSWER_WAIT_S = 10.0  # how long after a question an announcement leaves room for the answer to begin
COMMAND_CHECK_MS = 1200  # speech with no wake word heard yet is transcribed once at this length, to see whether it opens with one
NOTIFY_LEAST = {"timer": "A timer is done.", "alarm": "An alarm is ringing.", "reminder": "You have a reminder."}
# A due timer is announced once by the core, so a speaker that fails just then is tried again, for about ten minutes.
ANNOUNCE_RETRY_S = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0)
ROSTER_S = 0.5  # how long a turn waits to hear who is in the call; longer counts as others being there
HOUSEHOLD_KEPT_S = 120.0  # what somebody announces to a room is not begun later than this after it came
DRAIN_TIMEOUT_S = 30.0  # a playout that has not finished after this long is cut, so it cannot hold the reply lock forever
ECHO_GUARD_S = 0.3  # keep muting this long after a reply has been drained: the room's own echo outlives the queue
BARGE_VERIFY_MS = 700  # speech over a reply that is captured before it is transcribed to see whether it is words
OFF_THE_RECORD = re.compile(r"\boff[\s-]+the[\s-]+record\b", re.I)  # as the core's phrase
RECORDING_MAX_S = 86400.0  # one recording covers at most this long
BARGE_PAUSE_MAX_S = 3.0  # a reply that fell silent for somebody goes on after this long when no words came of it
BARGE_VOICE_MS = 240  # voiced audio (by the speech model) speech over a reply needs before it is transcribed at all
REST_NOISES, REST_MAX_S = 3, 15.0  # it is not waited for longer than this, whatever noise there is
REST_WINDOW_S = 2.0  # a conversation that ran out while a sentence waited for its rest stays open this long for it
HEARING_MS = 150  # shorter than this it may be a knock
STILL_RUNNING = "I stopped listening, but a program is still running."
STILL_RUNNING_MANY = "I stopped listening, but programs are still running."
MAX_JOINED_BYTES = 30 * 2 * SAMPLE_RATE  # halves of a sentence are joined up to about half a minute
QUEUE = 4  # finished utterances waiting for one speaker; more are dropped (and counted in the log)
STALE_TURN_S = 6.0  # an utterance older than this when its work begins goes into history without an answer
WAIT_SIGN_S = 2.0  # one short spoken sign if a reply takes longer than this to begin (0: off)
WAIT_SIGN_TEXT = "One moment, please."  # matches core-py/household/wait_line.py
QUEUE_WARN_S = 2.0  # warn in voice_turn when queue wait exceeds this
UNTOLD_S = 60.0  # how long what came of a request that was talked over is worth telling with the next answer
# What is told of it instead when it was asked for alone and others listen now. The second does not say that it worked: a failure
# may be worded in a way that is not recognized as one.
UNTOLD_FAILED = "Something you asked for earlier didn't work. Ask me again when we are alone."
UNTOLD_RESULT = "I have a result for something you asked for earlier. Ask me again when we are alone."
WAITING_TEXT = "Somebody joined, so my answer is waiting. Ask me again when we are alone."  # said instead of the answer
# Who else is in a call, one entry per participant ("?": somebody unknown); None: the call cannot say. () outside calls.
Audience = tuple[str, ...] | None


def _somebody_joined(before: Audience, now: Audience) -> bool:
    return before is not None and (now is None or bool(Counter(now) - Counter(before)))


def _company(audience: Audience) -> str | None:
    """An opaque name for exactly these listeners. None: alone, or somebody there is not known."""
    if not audience or "?" in audience:
        return None
    return hashlib.sha256("\n".join(audience).encode()).hexdigest()[:32]
_PREEMPT_PHRASES = frozenset({
    "never mind", "nevermind", "forget it", "forget about it", "cancel", "cancel that",
    "wait", "wait a second", "wait a minute", "wait a moment", "hold on", "one second", "one moment",
    "hang on", "stop talking", "quiet", "be quiet",
})
_BACKCHANNELS = frozenset({
    "ok", "okay", "alright", "all right", "thanks", "thank you", "thank you very much", "thanks a lot",
    "got it", "gotcha", "i got it", "i see", "oh i see", "i understand", "makes sense", "that makes sense",
    "right", "cool", "nice", "nice one", "good", "great", "neat", "awesome", "sounds good", "all good",
    "good to know", "fair enough", "no worries", "no problem", "fine", "that's fine", "thats fine",
    "that's nice", "thats nice", "okay then", "ok then", "yep", "yup", "yes", "yeah", "sure",
    "uh huh", "uhhuh", "mm hm", "mmhm", "mm hmm", "mmhmm", "mhm", "hmm", "hm", "mm", "mmm",
    "ah", "oh", "eh", "uh", "um", "er", "erm", "huh", "interesting", "wow",
    "oh cool", "oh nice", "oh okay", "oh ok", "oh good", "oh really", "thanks for that",
})


def _is_preempt_command(text: str) -> bool:
    return asks_stop_or_pause(text) or is_closer(text) or plain_words(text) in _PREEMPT_PHRASES


def _is_backchannel(text: str) -> bool:
    return count_real_words(text) == 0 or plain_words(text) in _BACKCHANNELS


ENGAGED_TTL_S = 30.0  # speech that interrupted a game's countdown counts as the player's answer for this long
ECHO_MIN_WORDS, ECHO_SHARE = 3, 0.8  # speech over a reply that is 3+ words, 80% of them the reply's own, is its echo
ECHO_QUESTION_COVERAGE = 0.6  # a reply that asked something is answered in its own words ("the kitchen light"): speech is its echo only if it repeats most of the question
REST_MIN_SCORE = 0.6  # "go on" is spoken only for a voice check at least this good (the core's reidentify_min_score default)
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+")
_MD_BULLET = re.compile(r"^[ \t]*[-*\u2022][ \t]+")
_MD_NUMBER = re.compile(r"^[ \t]*\d+[.)][ \t]+")
_MD_MARK = re.compile(r"\*{1,3}|`+|~~|__")


_ONES = ("twelve one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty")
_CLOCK = re.compile(r"(?<![\d:.])(0\d|1?\d|2[0-3]):([0-5]\d)(?![\d:]|\.\d)(?=(\s*[ap]\.?m\b)?)", re.I)
_RANGE = re.compile(r"(:[0-5]\d(?:\s*[ap]\.?m\b\.?)?)\s*[-\u2013]\s*(?=\d{1,2}:[0-5]\d)", re.I)
_CURRENCY = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "€": ("euro", "euros", "cent", "cents"),
}
_SCALE = r"(?:thousand|million|billion|trillion)"
_MONEY = re.compile(
    rf"(?<![A-Za-z0-9_])([$£€])(\d{{1,3}}(?:,\d{{3}})*|\d+)"
    rf"(?:(\.\d+)\s+({_SCALE})\b|\s+({_SCALE})\b|\.(\d{{2}}))?"
    rf"(?![A-Za-z0-9_]|[.,]\d)"
    # Left as written when more of the amount follows (a range, "bn", "Million", "hundred"): half read is another amount.
    rf"(?!\s?(?:[-\u2013\u2014+]|to\s|(?i:hundred|thousand|million|billion|trillion|grand|bn|mn|tn|[kmb]\b|dollars?|pounds?|euros?)))"
)
_UNITS: dict[str, tuple[str, str]] = {
    "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "°C": ("degree Celsius", "degrees Celsius"),
    "° F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "° C": ("degree Celsius", "degrees Celsius"),
    "%": ("percent", "percent"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"),
    "m/s": ("meter per second", "meters per second"),
    "kWh": ("kilowatt-hour", "kilowatt-hours"),
    "kW": ("kilowatt", "kilowatts"),
    "tbsp": ("tablespoon", "tablespoons"),
    "tsp": ("teaspoon", "teaspoons"),
    "mins": ("minute", "minutes"),
    "min": ("minute", "minutes"),
    "secs": ("second", "seconds"),
    "sec": ("second", "seconds"),
    "hrs": ("hour", "hours"),
    "hr": ("hour", "hours"),
    "lbs": ("pound", "pounds"),
    "lb": ("pound", "pounds"),
    "yds": ("yard", "yards"),
    "yd": ("yard", "yards"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "mi": ("mile", "miles"),
    "ft": ("foot", "feet"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "oz": ("ounce", "ounces"),
    "ml": ("milliliter", "milliliters"),
    "mL": ("milliliter", "milliliters"),
    "ms": ("millisecond", "milliseconds"),
    "g": ("gram", "grams"),
}
_UNIT = re.compile(
    r"(?<![A-Za-z0-9_./:])(?<!\w-)(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d+))?\s?("
    + "|".join(re.escape(k) for k in sorted(_UNITS, key=len, reverse=True))
    + r")(?![A-Za-z0-9_/-])"
)


def _in_words(n: int) -> str:
    return _ONES[n] if n < 20 else _TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else "")


_RANGE_BEFORE = re.compile(r"[$£€]\d[\d.,]*\s?(?:to|[-\u2013\u2014])\s*$")


def _say_money(m: re.Match[str]) -> str:
    if _RANGE_BEFORE.search(m.string, 0, m.start()):
        return m[0]  # the second end of a range: read only with the first, which was left as written
    sing, plur, csing, cplur = _CURRENCY[m[1]]
    whole, dec_scale, scale, cents = m[2], m[3], m[4] or m[5], m[6]
    if scale:
        return f"{whole}{dec_scale or ''} {scale} {plur}"
    n = int(whole.replace(",", ""))
    if cents is None:
        return f"{whole} {sing if n == 1 else plur}"
    c = int(cents)
    if n == 0 and c > 0:
        return f"{c} {csing if c == 1 else cplur}"
    major = f"{whole} {sing if n == 1 else plur}"
    return major if c == 0 else f"{major} and {c} {csing if c == 1 else cplur}"


def _say_unit(m: re.Match[str]) -> str:
    whole, frac, unit = m[1], m[2], m[3]
    if unit == "g" and frac is None and whole in ("2", "3", "4", "5", "6"):
        return m[0]  # "5g" is a mobile network far more often than five grams
    sing, plur = _UNITS[unit]
    num = f"{whole}.{frac}" if frac is not None else whole
    label = sing if frac is None and int(whole.replace(",", "")) == 1 else plur
    return f"{num} {label}"


def spoken_times(text: str) -> str:
    """"11:47" as "eleven forty-seven", plus English money and common units. A speech model reads raw digits or
    symbols awkwardly. Only for the voice: what is shown and remembered keeps the written text."""

    def say(m: re.Match[str]) -> str:
        hour, minute = int(m[1]), int(m[2])
        if m[1] == "0":
            return m[0]  # "0:45" is how long, not when
        after = " " if m[3] and not m[3][0].isspace() else ""
        if minute == 0:
            return _in_words(hour) + (after if m[3] else " o'clock" if hour <= 12 else " hundred")
        return f"{_in_words(hour)} {'oh ' if minute < 10 else ''}{_in_words(minute)}{after}"

    return _UNIT.sub(_say_unit, _MONEY.sub(_say_money, _CLOCK.sub(say, _RANGE.sub(r"\1 to ", text))))


def plain_speech(text: str) -> str:
    """Markdown the text-to-speech voice would read out ("star star", bullets, links) turned into plain sentences; a
    reply is meant to be plain already, so this is a net for a model that ignores that."""
    if not any(c in text for c in "*`~_#-\u2022[\n") and not text[:1].isdigit():
        return text
    text = _MD_LINK.sub(r"\1", text)
    lines = []
    raws = text.splitlines()
    # "1969. That was the year..." is a sentence that starts with a number; "1. a  2. b" is a list. Only a text with at
    # least two list lines (bullets or numbers; a heading is not an item) loses its leading numbers, and a line loses
    # its bullet or its number, never both ("- 1969. First landing" keeps the year).
    is_list = sum(bool(_MD_BULLET.match(r) or _MD_NUMBER.match(r)) for r in raws) >= 2
    for raw in raws:
        line = _MD_HEADING.sub("", raw)
        if _MD_BULLET.match(line):
            line = _MD_BULLET.sub("", line, count=1)
        elif is_list:
            line = _MD_NUMBER.sub("", line, count=1)
        line = _MD_MARK.sub("", line).strip()
        if line:
            lines.append(line if line[-1] in ".!?:;," else line + ".")
    return " ".join(lines) if lines else text.strip()


@dataclass
class _Turn:
    caps: Cap  # what the turn was allowed to do: a later turn at a lower tier never sees it (same rule as the shim's context guard)
    user: str
    reply: str | None = None  # None until the answer was actually heard


SYNTH_LEAD_S = 1.0  # how long before the audio runs out the next early sentence is synthesized


class _TooLate(Exception):
    """An announcement whose time has passed: it is dropped, not said late."""


class _Talk:
    """One thing the assistant says, in one playback or (``_EarlyReply``) several. ``cut``: it was interrupted, so what is
    left of it is not said, even when the word check answers between two of its playbacks."""

    cut = False
    paused = False  # it fell silent for somebody once already
    held = False  # somebody joined the call: ``WAITING_TEXT`` was said in its place
    announcement = False  # a due timer, not an answer: ``hold_replies`` leaves it alone
    household = False  # a room-wide household announcement: keep text intact, open no follow-up window, treat no '?' as asked


@dataclass(eq=False)
class _Spoken:
    """One playback of a reply: what its echo sounds like."""

    talk: _Talk
    words: list[str]  # in order; a reply that is still arriving adds to them
    asked: bool = False  # it asked a question: its answer reuses its words


class _EarlyReply(_Talk):
    """Speaks the start of a reply while the brain is still working on the rest (``stream_first_sentence``).

    The first sentence is spoken as soon as it is complete. While its audio plays, the rest (cut to the word budget by the
    core once the whole reply is known) joins the same playback with ``finish``. When the audio runs out first, because a
    tool is running or the model is slow, the playback ends and the floor is given up: a due timer can be announced in the
    gap. What the brain writes next takes the floor again. A cut by barge-in ends it all; ``finish`` then reports it was not
    heard and the rest is dropped, as for a reply that was cut.

    ``interim`` is a line the brain wants said while a tool runs ("Just a moment."). It is spoken the same way but is no part
    of the reply: it is not in what the budget measures, and it is dropped once it is out of date."""

    def __init__(self, core: VoiceCore, transport: Transport, limit: int | None, mark: Callable[[str], None],
                 identity: str, *, stays_home: Callable[[], VoicePermit | None], is_superseded: Callable[[], bool] = lambda: False,
                 on_talk: Callable[[_Talk], None] = lambda _t: None,
                 joined: Callable[[], Awaitable[bool]] | None = None) -> None:
        super().__init__()
        self._joined = joined
        self._core, self._transport, self._limit, self._mark = core, transport, limit, mark
        self._identity = identity
        self._stays_home = stays_home  # whether what is written so far has to be spoken at home
        self._is_superseded = is_superseded
        self._on_talk = on_talk
        self._buffer = ""
        self._news = asyncio.Event()  # the buffer grew, or ``finish`` was called
        self._final: str | None = None  # what is left to say, once the whole reply is known
        self._over = False  # the final part was queued: the playback in progress is the last
        self._task: asyncio.Task[bool] | None = None
        self.first: str | None = None  # the first sentence; "" when an interim line was said before there was one
        self._spoken = ""  # everything queued so far, always the start of the reply
        self.heard_len = 0  # chars of ``_spoken`` from non-interim playbacks that finished draining
        self.closed = False  # finish or abort has run: nothing is left to clean up
        self._reply_ready = False  # the brain returned: an unstarted interim line is already out of date

    def feed(self, delta: str) -> None:
        """Called with each piece of the reply as the brain produces it."""
        self._buffer = (self._buffer + delta).lstrip()  # the final reply is stripped too: ``_spoken`` must start it
        if self.first is None:
            if (sentence := early_sentence(self._buffer, self._limit)) is None:
                return
            self.first = self._spoken = sentence
            self._task = asyncio.create_task(self._speak_all(sentence))
        self._news.set()

    def interim(self, line: str) -> None:
        """Called with a line to say now, before anything of the reply. Ignored when the reply has begun."""
        if self._task is None and line.strip():
            self.first = ""
            self._task = asyncio.create_task(self._speak_all(line.strip(), interim=True))

    def mark_done(self) -> None:
        self._reply_ready = True

    def _out_of_date(self) -> bool:
        """The floor was busy when the interim line came, and now the reply is here, or its asker has spoken again."""
        return (self.closed or self._reply_ready or self._is_superseded() or self._final is not None
                or bool(self._buffer) or self._core.has_more_to_hear(self._identity))

    def _more(self) -> str | None:
        """The next part to say: the final rest, or the sentences completed since."""
        if self._over:
            return None
        if self._final is not None:
            self._over = True
            return self._final or None
        head = early_prefix(self._buffer, self._limit, len(self._spoken)) if self._spoken else early_sentence(self._buffer, self._limit)
        if head is None or not head.startswith(self._spoken):
            return None
        part, self._spoken = head[len(self._spoken):].strip(), head
        return part or None

    async def _source(self, part: str) -> AsyncIterator[str]:
        """``part``, then what follows while its audio still plays: the final rest as soon as it is known, or else, shortly
        before the audio runs out (so the next piece can be synthesized in time), the sentences completed by then."""
        yield part
        while not self._over:
            more: str | None = None
            while True:
                left = self._core.audio_left_s()
                if self._final is not None or left <= SYNTH_LEAD_S:
                    more = self._more()
                if more is not None or self._over or left <= 0:
                    break
                self._news.clear()
                try:
                    await asyncio.wait_for(self._news.wait(), left - SYNTH_LEAD_S if left > SYNTH_LEAD_S else left)
                except TimeoutError:
                    pass
            if more is None:
                return
            yield more

    async def _speak_all(self, part: str, *, interim: bool = False) -> bool:
        first = True
        while True:
            async with self._core._floor:
                if self.cut or self._is_superseded():
                    return False
                if not (interim and self._out_of_date()):
                    if first:
                        self._mark("tts_start")
                    self._on_talk(self)
                    end_pos = len(self._spoken)
                    # ``unmarked[0]``: the piece being said is the line said while a tool runs, no part of the reply, so no mark
                    unmarked = [interim]

                    async def tracked_source(first_part: str, unmarked: list[bool] = unmarked) -> AsyncIterator[str]:
                        nonlocal end_pos
                        async for piece in self._source(first_part):
                            end_pos = len(self._spoken)
                            yield piece
                            unmarked[0] = False

                    heard = await self._core._speak(
                        self._transport, "", pieces=tracked_source(part), talk=self, joined=self._joined, ungated=int(interim),
                        stays_home=lambda unmarked=unmarked: None if unmarked[0] else self._stays_home(),
                        first_audio=(lambda: self._mark("tts_first_audio")) if first else None,
                        first_queued=(lambda: self._mark("tts_first_queued")) if first else None)
                    first = False
                    if not heard:
                        return False
                    if self.held:  # nothing more of this reply is said
                        return True
                    if not interim:
                        self.heard_len = max(self.heard_len, end_pos)
            interim = False
            while (more := self._more()) is None:  # the floor is free here
                if self._over:
                    return True
                self._news.clear()
                await self._news.wait()
            part = more

    def rest_of(self, fitted: str) -> str:
        """What is left to say once the early sentences are out. ``fitted`` always starts with them (see ``early_prefix``);
        if it does not (the core ended the turn with an error text instead), everything is spoken after it, never lost."""
        if fitted.startswith(self._spoken):  # also when only an interim line was said: all of it is left
            return fitted[len(self._spoken):].strip()
        log.warning("what was streamed is not the start of the final reply: speaking the whole reply after it")
        return fitted

    async def finish(self, fitted: str) -> bool:
        """The whole reply (cut to its budget) is known: say what is left of it and return whether all of it was heard."""
        assert self._task is not None
        self._final = self.rest_of(fitted) if fitted else ""
        self._news.set()
        try:
            return await self._task  # a cancel of this turn cancels the playback too
        finally:
            self.closed = True

    async def abort(self, *, cancelled: bool) -> None:
        """The turn ended without ``finish`` (the brain or a step after it failed, or the turn was cancelled). The playback
        must end either way or it would hold the floor for good: on an error the sentence already begun is allowed to be
        heard out, on a cancel it is dropped (what is already queued in the transport plays, as for any cancelled turn)."""
        if self._task is None or self.closed:
            return
        self.closed = True
        if cancelled:
            self._task.cancel()
        else:
            self._final = ""
            self._news.set()
        await asyncio.gather(self._task, return_exceptions=True)


@dataclass
class _Heard:
    """A finished utterance on its way to a turn."""

    pcm: bytes
    speech_end: float
    endpoint: float
    echo_of: Collection[_Spoken]  # if it began under a reply: that one and any later one it was heard over
    text: str | None = None  # its transcript, when a check before the turn already needed one
    read: tuple[float, float] | None = None  # when that transcription began and ended, if the turn would have had to do it
    error: Exception | None = None  # why it failed
    abandoned: int = 0  # how often the speaker had called something off before they said this
    read_task: asyncio.Task[None] | None = None  # in-flight transcription so it is never run twice
    check: TurnCheck | None = None  # the voice check this was read with
    waited_turn: bool = False  # waited behind another turn it could not take over
    checked: bool = False  # ``check`` was made, and ``text`` is of what it left of the sound


@dataclass
class _SpeakerState:
    """Per-speaker turn scheduling state: immediate transcription, preemption, coalescing, and detached acting turns."""

    pending: deque[_Heard] = field(default_factory=deque)
    inflight_stt: int = 0
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    closed: bool = False
    active_task: asyncio.Task[None] | None = None
    active_gen: int = 0
    in_brain: bool = False
    asker: str = ""  # whose turn the active one is, once that is known (a shared microphone has several people)
    active_talk: _Talk | None = None
    holding: bool = False
    hold_untold: bool = False  # "holding" ended, but whoever was told it started has not heard so yet
    superseded: set[int] = field(default_factory=set)
    prev_cancelled: asyncio.Task[None] | None = None
    acting: asyncio.Task[None] | None = None  # a turn that was talked over while it changed something: it is let finish
    freed_at: float = float("-inf")  # when it had: what was said meanwhile waited for that, not in a queue


@dataclass
class _Overlap:
    """The utterance in progress and the replies it is heard over. It belongs to the utterance: a reply that starts later
    changes nothing of what is known, it can only be added."""

    began: _Spoken | None = None  # the reply that was playing when it began
    later: list[_Spoken] = field(default_factory=list)  # other replies it was long enough to cut (the policy's call)
    confirmed: bool = False  # it holds words: it has cut a reply and is a turn whatever a later transcript says
    next_ms: int = 0  # speech over the playing reply it needs before it is transcribed again
    check: asyncio.Task[None] | None = None  # the transcription of what was said so far

    @property
    def replies(self) -> list[_Spoken]:
        return [self.began, *self.later] if self.began is not None else self.later


class _VoiceMeter:
    """The segmenter's voice detector with the speech model listening beside it while ``on``: ``ms`` is how much of the
    utterance in progress the model called a voice. Energy alone cannot tell a voice from a tap or a chair."""

    def __init__(self, vad: VoiceActivity, model: VoiceActivity | None) -> None:
        self._vad, self._model, self.on, self.ms = vad, model, False, 0

    def is_speech(self, frame: bytes) -> bool:
        if self.on and self._model is not None and self._model.is_speech(frame):
            self.ms += FRAME_MS
        return self._vad.is_speech(frame)

    def heard(self, ms: int) -> bool:
        return self._model is None or self.ms >= ms


class Transcriber(Protocol):
    async def transcribe(self, pcm: bytes) -> str:
        """16 kHz mono 16-bit PCM -> text ('' when nothing was said)."""
        ...


class Synthesizer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        """Mono 16-bit PCM chunks at ``sample_rate``."""
        ...


class Brain(Protocol):
    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        """The spoken reply. ``access`` is what this turn may do: a brain must not exceed it."""
        ...


class VoiceId(Protocol):
    async def identify(self, pcm: bytes) -> Decision | None:
        """Who this voice is, or None without evidence. Can only lower the transport's ceiling."""


MatchedAccount = NewType("MatchedAccount", str)


class PersonPicker(Protocol):
    async def pick(self, pcm: bytes) -> str:
        """The account of whoever is speaking, one of the transport's own speakers. A picker with ``accepts_text`` also takes
        ``text``, what was said: a name counts for something there. One with ``known_by`` (``speakerid.picker.KnownBy``) says how it
        knows, about the last turn; a brain with ``accepts_known_by`` is told. One with ``accepts_defer = True`` also takes
        ``defer=True`` and defers recording, learning, and session/unclear-audio mutations until ``commit_pick()`` or
        ``discard_pick()`` is called."""
        ...


class TurnChecker(Protocol):
    async def check(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        """Per-turn voice check (returns filtered PCM when mixed, or None when no check applies)."""


SECOND_LOOK_DISAGREE_DELTA = 0.15


_ACTION_FAIL = re.compile(
    r"^(?:sorry\b|error:|refused:|i couldn['\u2019]t\b|i could not\b|i can['\u2019]t\b|i cannot\b|"
    r"i wasn['\u2019]t able\b|i did not\b|i didn['\u2019]t\b|that failed\b|failed\b|unable\b)",
    re.I,
)


def _is_action_failure(text: str) -> bool:
    return bool(_ACTION_FAIL.match(text.strip()))


def _disagrees_materially(initial: TurnCheck | None, late: TurnCheck | None) -> bool:
    if late is None:
        return False
    if initial is None:
        return late.score is not None or late.mixed
    if late.mixed != initial.mixed:
        return True
    if late.score is None:
        return False
    if initial.score is None:
        return True
    return abs(late.score - initial.score) >= SECOND_LOOK_DISAGREE_DELTA


class VoiceCore:
    def __init__(self, *, transcriber: Transcriber, synthesizer: Synthesizer, brain: Brain,
                 policy: PlaybackPolicy | None = None, voice_id: VoiceId | None = None, person_picker: PersonPicker | None = None,
                 turn_checker: TurnChecker | None = None, keep_history: bool = True,
                 vad_factory: Callable[[], VoiceActivity] = EnergyVad,
                 segmenter_factory: Callable[[VoiceActivity], Segmenter] = Segmenter,
                 guard_s: float = ECHO_GUARD_S, drain_timeout_s: float = DRAIN_TIMEOUT_S,
                 raw_audio_dir: str | None = None, raw_audio_account: str | None = None,
                 game_timeout_s: float = 8.0, wake_gate: WakeGate | None = None,
                 reply_target_words: int | None = None, reply_absolute_words: int | None = None,
                 reply_detail_words: int = DEFAULT_DETAIL_WORDS, rest_min_score: float = REST_MIN_SCORE,
                 stream_first_sentence: bool = False, unfinished_wait_s: float = 0.8, barge_words: int = 0, barge_verify_ms: int = BARGE_VERIFY_MS,
                 voice_gate: Callable[[], VoiceActivity] | None = None, barge_voice_ms: int = BARGE_VOICE_MS,
                 barge_pause: bool = True, open_room: bool = False,
                 on_event: Callable[[str, str], None] | None = None,
                 announce_wait_s: float = ANNOUNCE_WAIT_S,
                 stale_turn_s: float = STALE_TURN_S, wait_sign_s: float = WAIT_SIGN_S,
                 clock: Callable[[], float] = lambda: time.perf_counter(),  # looked up at each use: tests make up time
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        # Told what the loop is doing, for a state display or a microphone gate: ("turn", "start" | the outcome),
        # ("speech", "start" | "end") around each playback, ("cut", "") when a speaker interrupts,
        # ("announce", the account) before speaking outside a turn, ("person", the account) when the voice says whose turn it is,
        # ("holding", "start" | "end") while what was said is transcribed and, if unfinished, waits for its rest,
        # ("hearing", "start" | "end") while somebody speaks into an open microphone,
        # ("overlap", why) when it is decided whether speech over a reply stops it. Never any text.
        self._on_event = on_event
        self._stale_turn_s = stale_turn_s
        self._announce_wait_s = announce_wait_s  # 0: an announcement does not wait for anybody
        self._answer_until = 0.0  # a question was asked, and no answer has been heard yet
        # identity -> (milliseconds of speech so far, the sound so far), only while that microphone is hearing speech
        self._speaking_now: dict[str, Callable[[], tuple[int, bytes] | None]] = {}
        self._holding: set[str] = set()  # identities whose sentence is being read, or waits for its rest
        self._for_us: dict[str, bool] = {}  # identity -> whether the speech under way opened with the wake word
        self._wait_sign_s = wait_sign_s
        self._clock = clock
        self._sleep = sleep
        self._rest_min_score = rest_min_score
        self._stt, self._tts, self._brain, self._voice_id = CarefulTranscriber(transcriber), synthesizer, brain, voice_id
        if hasattr(synthesizer, "synthesize_at_home") and (declare := getattr(brain, "declare_hosted_voice", None)):
            declare()
        self._person_picker = person_picker
        self._turn_checker, self._keep_history = turn_checker, keep_history
        self._policy: PlaybackPolicy = policy if policy is not None else MuteWhilePlaying()
        self._vad_factory, self._segmenter_factory = vad_factory, segmenter_factory
        self._raw_audio_account = raw_audio_account.strip() if raw_audio_account else None
        self._raw_audio_dir = raw_audio_dir if self._raw_audio_account else None
        status = recording_status(raw_audio_dir, raw_audio_account)
        if status.error is not None:
            log.error("%s", status.line)  # the old behaviour was silence: a whole trial went unrecorded
        elif status.enabled:
            log.info("%s", status.line)
        self._raw_audio_root = raw_audio_dir  # pruned even when recording is off, so old calls still expire
        self._prune_recordings()
        self._audio_log: CallAudioLog | None = None
        self._recording_stopped = False
        self._recording_failed = False  # a microphone track of the open recording is not being written
        self._child_training: ChildTraining | None = None
        self._captures: dict[str, RawAudioCapture | None] = {}  # each speaker's microphone track in the open recording
        self._off_record: dict[int, bool] = {}  # requests under way that were said off the record, by their sound
        self._unrecorded: set[str] = set()  # what an off-the-record turn left to be said later: not recorded then either
        self._floor = asyncio.Lock()  # one reply voice
        self._playing = False
        self._guard_s, self._muted_until, self._drain_timeout_s = guard_s, 0.0, drain_timeout_s
        self._told_not_kept: set[str] = set()  # who has heard that a reply could not be kept at home
        self._history: dict[str, list[_Turn]] = {}  # by authenticated account, so a republished microphone keeps its context
        self._playback: asyncio.Task[None] | None = None
        self._replies_held = False
        self._spoken = _Spoken(_Talk(), [])  # what is being said, or was last
        self._play_start: float | None = None
        self._play_gen = 0
        self._play_s = 0.0  # seconds of audio queued in this playback
        self._ignore_ms = int(getattr(self._policy, "ignore_ms", 0))
        self._drain_limit: asyncio.Timeout | None = None  # on the playback that is being heard out
        self._paused_at: float | None = None  # the playback is silent since then, for somebody who talks over it
        # With barge_words > 0 what the policy calls a barge-in is only a candidate: the reply falls silent (``barge_pause``, once
        # per reply, so that its echo cannot make it stutter) or plays on while the overlap is transcribed, and is cut only by a
        # voice (at least barge_voice_ms, by the speech model) saying that many real words. Otherwise it goes on where it was.
        self._barge_pause = barge_pause
        self._barge_words, self._barge_verify_ms = barge_words, barge_verify_ms
        self._voice_gate, self._barge_voice_ms = voice_gate, barge_voice_ms
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._turn_seq = 0
        self._game_timeout_s = game_timeout_s
        self._game_timer: asyncio.Task[None] | None = None
        self._game_timer_identity: str | None = None
        self._game_timer_intro = False  # the countdown belongs to an open introduction, not a game (never grants engaged)
        self._game_due: str | None = None  # whose move it is, kept while speech or noise holds the countdown
        self._game_teardowns = 0
        self._game_generation = 0
        self._game_sleeping = False
        self._engaged: tuple[str, float] | None = None  # (speaker, expiry): speech that interrupted their game countdown
        # Listening mode for THIS call only (a new call builds a new core): "always" unless the site asks for a wake word.
        self._gate = wake_gate if wake_gate is not None else WakeGate()
        # This microphone hears a whole room (a television, people talking to each other), not one person's telephone: words
        # without the wake phrase end an answer being worked on only when the voice is clearly the asker's.
        self._open_room = open_room
        # person -> [(reply, caps, expiry, asked alone, stays home), ...] talked over while acting
        self._untold: dict[str, list[tuple[str, Cap, float, bool, bool]]] = {}
        # Spoken-reply limits in words (None: no limit). The reply is only ever cut, never lengthened; see reply_budget.
        self._reply_target, self._reply_absolute, self._reply_detail = reply_target_words, reply_absolute_words, reply_detail_words
        self._abandoned = self._mic_closed = 0
        self._spoken_question: str | None = None
        self._ack_owed: dict[str, str] = {}  # identity -> a "Yes?" held back because more words seemed to follow
        # identity -> (unspoken rest, expiry, detail, caps of the turn it came from, whether that was alone,
        # whether it stays home): "go on" speaks it
        self._rest: dict[str, tuple[str, float, bool, Cap, bool, bool]] = {}
        self._rest_audience: dict[str, Audience] = {}  # identity -> who else heard the reply that ``_rest`` is the rest of
        self._speaker_streams: dict[str, SpeakerStream] = {}  # which stream registered each speaker (a rejoin replaces it)
        self._unfinished_wait_s = unfinished_wait_s  # how much longer to wait for the rest of a sentence that trails off (0: not)
        self._stream_first = stream_first_sentence  # speak the reply's first sentence while the brain writes the rest
        self._hears: set[str] = set()
        self._more_to_hear: dict[str, Callable[[], bool]] = {}  # by identity: is that speaker talking, or an utterance of theirs waiting?
        self._speakers: dict[str, Speaker] = {}  # lower-cased identity -> speaker, for who is in the call now
        self._transport: Transport | None = None

    @property
    def listening_mode(self) -> str:
        return self._gate.mode

    def _tell(self, event: str, detail: str = "") -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event, detail)
        except Exception as e:  # noqa: BLE001 - a failing display must not end the call
            log.warning("event hook failed: %s", type(e).__name__)

    def _cancel_game_timer(self, *, force: bool = False) -> asyncio.Task[None] | None:
        """Make the pending countdown stale. Speech cancels only the waiting phase: once the umpire is announcing,
        interruption belongs to the playback policy (``barge_in``), and a cancelled report would lose a ruling the
        server already made. ``force`` (call or speaker teardown) cancels in every phase."""
        self._game_generation += 1
        if force:
            self._game_teardowns += 1
        task = self._game_timer
        self._game_timer = None
        self._game_timer_identity = None
        self._game_timer_intro = False
        if task is not None and task is not asyncio.current_task() and (self._game_sleeping or force):
            task.cancel()
        return task

    def _note_speech(self, identity: str) -> None:
        """Speech began (or an utterance ended). Only the speaker a countdown waits on stops it, and what they say is then
        their answer: remember that, because stopping the countdown also forgets who it was waiting on."""
        if self._game_timer_identity not in (None, identity):
            return  # somebody else's talk does not stop (or take over) the player's countdown
        if self._game_timer_identity == identity and not self._game_timer_intro:
            self._engaged = (identity, time.monotonic() + ENGAGED_TTL_S)
        self._cancel_game_timer()

    def _take_engaged(self, identity: str) -> bool:
        """True once if a game was waiting on ``identity`` when they spoke (their answer needs no wake phrase)."""
        held = self._engaged
        if held is not None and held[0] == identity:
            self._engaged = None
            if held[1] > time.monotonic():
                return True
        return self._game_timer_identity == identity and not self._game_timer_intro

    @staticmethod
    def _is_echo(text: str, replies: Collection[_Spoken]) -> bool:
        """The speech is (nearly) the words of one of ``replies``: the room's echo, not a person. They are the replies it was
        heard over, none when it did not begin under one: only speech that overlapped playback counts, so someone repeating
        a request the reply quoted is still heard. An answer that picks one of a question's options uses only a few of its
        words; a real echo of a question repeats most of them."""
        words = echo_words(text)
        return len(words) >= ECHO_MIN_WORDS and any(
            sum(w in reply.words for w in words) >= ECHO_SHARE * len(words)
            and (not reply.asked or len(set(words) & set(reply.words)) >= ECHO_QUESTION_COVERAGE * len(set(reply.words)))
            for reply in replies)

    def _clear_game_for(self, identity: str) -> None:
        if self._game_timer_identity == identity:
            self._cancel_game_timer()
        if self._game_due == identity:
            self._game_due = None
        if self._engaged is not None and self._engaged[0] == identity:
            self._engaged = None

    def _turn_flags(self, identity: str) -> tuple[bool, bool] | None:
        flags: Callable[[str], tuple[bool, bool] | None] | None = getattr(self._brain, "turn_flags", None)
        return flags(identity) if flags is not None else None

    def _arm_game_timer(self, transport: Transport, identity: str) -> None:
        if self._game_timeout_s <= 0 or self._replies_held or not hasattr(self._brain, "game_timeout"):
            return
        if (got := self._turn_flags(identity)) is not None and not got[0]:
            self._clear_game_for(identity)
            return
        self._cancel_game_timer()
        generation = self._game_generation
        self._game_timer_identity = self._game_due = identity
        self._game_timer_intro = bool(getattr(self._brain, "meeting_open", False))
        teardowns = self._game_teardowns

        async def expire() -> None:
            try:
                self._game_sleeping = True
                try:
                    await asyncio.sleep(self._game_timeout_s)
                finally:
                    self._game_sleeping = False
                if generation != self._game_generation:
                    return
                # Optional on a Brain (checked above), so it is not part of the protocol.
                on_timeout: Callable[[str], str | Awaitable[str]] | None = getattr(self._brain, "game_timeout", None)
                if on_timeout is None:
                    return
                timeout = on_timeout(identity)
                result = await timeout if inspect.isawaitable(timeout) else timeout
                # The core has already scored this: speech meanwhile must not lose the ruling. Only teardown drops it.
                if teardowns != self._game_teardowns:
                    return
                if not result:  # no game is waiting on this speaker: nothing is counting down any more
                    if (waiting := getattr(self._brain, "waiting_quietly", None)) is not None and callable(waiting) and waiting(identity):
                        if generation == self._game_generation:
                            self._arm_game_timer(transport, identity)
                        return
                    if generation == self._game_generation:
                        self._game_timer_identity = self._game_due = None
                    return
                if (got := self._turn_flags(identity)) is not None and not got[0]:
                    self._clear_game_for(identity)
                async with self._floor:
                    if (teardowns == self._game_teardowns and await self._speak(transport, result, stays_home=_anywhere)
                            and generation == self._game_generation):
                        self._arm_game_timer(transport, identity)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - silence handling must not end the call
                log.warning("game timeout failed: %s", type(e).__name__)

        self._game_timer = asyncio.create_task(expire())

    def _return_countdown(self, transport: Transport, identity: str, engaged: bool) -> None:
        """What ``identity`` was heard saying was nothing. Noise from another speaker must not take over the countdown of the
        player who is due to speak; noise from the player themselves (who ``engaged`` it) returns the countdown to them."""
        if engaged or self._game_timer_identity in (None, identity):
            self._arm_game_timer(transport, self._game_due or identity)

    @property
    def floor(self) -> asyncio.Lock:
        """Held by whatever is speaking."""
        return self._floor

    def hears(self, identity: str) -> bool:
        """``identity`` speaks into an open microphone right now."""
        return identity.lower() in self._hears

    def has_more_to_hear(self, identity: str) -> bool:
        """``identity`` is talking, or has said something this call has not answered yet, after the turn being handled."""
        check = self._more_to_hear.get(identity.lower())
        return check is not None and check()

    def audio_left_s(self) -> float:
        """How much of the audio queued in this playback has not been heard yet, by the clock."""
        if self._play_start is None:
            return 0.0
        return max(0.0, self._play_start + self._play_s - (self._paused_at or asyncio.get_running_loop().time()))

    @property
    def recording_stopped(self) -> bool:
        """Asked to record, but it could not start, writing it failed, or somebody joined who has not agreed."""
        return self._recording_stopped or self._recording_failed

    @property
    def playing(self) -> bool:
        return self._playing

    async def run(self, transport: Transport) -> None:
        """Join, serve every speaker until the call ends, then leave (also on cancellation or error)."""
        if callable(wire := getattr(self._brain, "wire_transport", None)):
            wire(transport)
        try:
            await transport.join()
        except BaseException:
            if callable(unwire := getattr(self._brain, "unwire_transport", None)):
                unwire()
            raise
        self._recording_stopped = self._recording_failed = False
        tasks: set[asyncio.Task[None]] = set()
        self._transport = transport
        if callable(set_sink := getattr(self._brain, "set_notify_sink", None)):
            set_sink(self._on_notify)  # the core announces a due timer: speak it into this call
        if callable(set_room := getattr(self._brain, "set_household_notify_sink", None)):
            set_room(self._on_household_notify)
        self._tell("ready")
        if callable(learn := getattr(self._brain, "learn_device_mode", None)):
            self._keep(cast(Callable[[], Coroutine[Any, Any, None]], learn)())  # until it has answered, a device's sound is not recorded
        try:
            async for stream in transport.streams():
                t = asyncio.create_task(self._serve(transport, stream))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
                t.add_done_callback(_report)
        finally:
            if callable(unwire := getattr(self._brain, "unwire_transport", None)):
                unwire()
            if callable(set_sink := getattr(self._brain, "set_notify_sink", None)):
                set_sink(None)
            if callable(set_room := getattr(self._brain, "set_household_notify_sink", None)):
                set_room(None)
            self._transport = None
            timer = self._cancel_game_timer(force=True)
            if timer is not None:
                await asyncio.gather(timer, return_exceptions=True)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._bg_tasks:
                for bg in list(self._bg_tasks):
                    bg.cancel()
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            if (close := getattr(self._brain, "close", None)) is not None:
                try:
                    res = close()
                    if inspect.isawaitable(res):
                        await res
                except Exception as e:  # noqa: BLE001 - brain cleanup must not prevent transport.leave()
                    log.warning("brain close failed: %s", type(e).__name__)
            await transport.stop()
            await transport.leave()
            if self._audio_log is not None:
                self._audio_log.close()
                self._audio_log = None
                self._prune_recordings()
            self._child_training = None

    def _open_recording(self, directory: str) -> None:
        try:
            self._audio_log = CallAudioLog(directory, self._tts.sample_rate)
            self._child_training = ChildTraining(self._audio_log)
            self._recording_failed = False
            log.warning("full call audio capture started path=%s", self._audio_log.path)
        except OSError as exc:
            self._recording_stopped = True
            log.warning("full call audio capture unavailable: %s", exc)

    def _capture(self, who: Speaker) -> RawAudioCapture | None:
        """``who``'s microphone track in the recording that is open now."""
        if self._audio_log is None or self._recording_stopped:
            return None
        try:
            capture = RawAudioCapture(str(self._audio_log.path), who.identity)
        except OSError as exc:
            self._recording_failed = True
            log.warning("raw microphone capture unavailable: %s", exc)
            return None
        self._audio_log.event("microphone_start", identity=who.identity, file=capture.path.name, rate=16000)
        return capture

    def _roll_recording(self) -> None:
        """A device in a room has one "call" that never ends. Retention deletes whole recordings, so one covers a day at most."""
        old = self._audio_log
        if (old is None or not self._raw_audio_dir or time.monotonic() - old.opened < RECORDING_MAX_S or self._floor.locked()
                or (self._child_training is not None and self._child_training.phase != "idle")):
            return
        old.close()
        self._audio_log = self._child_training = None
        self._open_recording(self._raw_audio_dir)  # which also deletes what is too old

    def _prune_recordings(self) -> None:
        if not self._raw_audio_root:
            return
        try:
            prune_old_calls(Path(self._raw_audio_root))
        except OSError as exc:
            log.warning("could not prune old recordings: %s", exc)

    async def _serve(self, transport: Transport, stream: SpeakerStream) -> None:
        who, checking = stream.speaker, self._barge_words > 0
        voice = _VoiceMeter(self._vad_factory(), self._voice_gate() if checking and self._voice_gate is not None else None)
        seg = self._segmenter_factory(voice)
        capture = None
        # Whole-call capture is an explicit single-adult consent mode. Stop the
        # recording if another account joins, including assistant playback.
        if self._raw_audio_dir and self._raw_audio_account != EVERYONE and (who.identity != self._raw_audio_account or who.ceiling != Tier.ADULT):
            self._recording_stopped = True
            self._child_training = None
            log.warning("full call audio capture stopped: unconsented speaker")
        if self._raw_audio_dir and not self._recording_stopped and self._audio_log is None:
            self._open_recording(self._raw_audio_dir)
        capture, capture_log = self._capture(who), self._audio_log
        self._captures[who.identity] = capture
        state = _SpeakerState()
        bg_tasks: set[asyncio.Task[None]] = set()
        worker = asyncio.create_task(self._work(transport, who, state, bg_tasks))

        in_speech = hears = False  # the segmenter was in speech on the previous frame; ... for long enough to be speech

        def hearing(now: bool) -> None:
            nonlocal hears
            if now != hears:
                hears = now
                (self._hears.add if now else self._hears.discard)(who.identity.lower())
                self._tell("hearing", "start" if now else "end")

        ov = _Overlap()
        checks: set[asyncio.Task[None]] = set()  # word checks running, beside the worker (it may be speaking the very reply)
        last_vet: asyncio.Task[None] | None = None
        pause: asyncio.Task[None] | None = None

        def waiting_count() -> int:
            return len(state.pending) + state.inflight_stt

        def start(work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
            task = asyncio.create_task(work)
            checks.add(task)
            task.add_done_callback(checks.discard)
            task.add_done_callback(_report)
            return task

        def preempt_active() -> None:
            gen, task = state.active_gen, state.active_task
            if task is None or task.done():
                return
            if not state.in_brain and state.active_talk is None and (self._turn_checker is not None or self._person_picker is not None):
                return  # nobody knows yet whose turn that is: it goes on, and this one waits for it
            state.superseded.add(gen)
            if state.active_talk is not None and not state.active_talk.cut:
                start(self._cut_talk(transport, state.active_talk))
            if state.in_brain and self._brain_acting(state.asker or who.identity):
                # Do not cut a house action mid-way; let it finish silently and tell its result with the next answer.
                bg_tasks.add(task)
                self._bg_tasks.add(task)
                task.add_done_callback(bg_tasks.discard)
                task.add_done_callback(self._bg_tasks.discard)
                state.active_task, state.acting = None, task
                state.active_talk = None
                log.info("detached acting turn for %s", who.identity)
            elif state.in_brain:
                state.prev_cancelled = task
                task.cancel()
                state.active_task = None
                state.active_talk = None

        def enqueue(item: _Heard, *, takes_over: bool = False) -> None:
            """``takes_over``: it ends what is being worked on or said, and what waits before it. Anything else keeps its place."""
            if item.error is None and item.text and state.pending and not state.holding:
                prev = state.pending[-1]
                if self._can_join(who, prev, item):
                    log.info("joined an utterance of %s to the one waiting before it", who.identity)
                    state.pending[-1] = self._joined(prev, item)
                    state.wake.set()
                    return
                if (takes_over and prev.error is None and prev.text and self._person_picker is None and self._turn_checker is None
                        and (self._gate.starts_anew(item.text, item.pcm) or _is_preempt_command(item.text))):
                    self._record_unanswered(who, state.pending.pop(), "superseded")
            if takes_over:
                preempt_active()
            if not takes_over and (state.active_task is not None or state.acting is not None or state.pending):
                item.waited_turn = True
            state.pending.append(item)
            state.wake.set()

        def drop(why: str) -> None:
            log.info("dropped an overlap utterance from %s: %s", who.identity, why)
            if not self._playing:  # else the reply's own turn starts the countdown when it has been heard
                self._return_countdown(transport, who.identity, self._take_engaged(who.identity))

        async def check(ov: _Overlap, pcm: bytes, talk: _Talk) -> None:
            """The person is still talking over the reply: cut it as soon as what they said so far is words."""
            _, _, cuts = await self._overlap_words(who, pcm, ov.replies)
            if cuts:
                ov.confirmed = True
                await self._cut_talk(transport, talk)

        async def vet(item: _Heard, ov: _Overlap, talk: _Talk | None, over: bool, before: asyncio.Task[None] | None) -> None:
            """A finished utterance that overlapped a reply. ``talk``: what it may cut. ``over``: it began and ended under that
            reply, so it is a turn only if it cuts it. Otherwise that reply is over: one real word is enough, and speech that
            could not be transcribed is left to the turn, which tries again."""
            if ov.check is not None:
                await asyncio.wait({ov.check})
            keep = ov.confirmed
            backchannel = False
            if not keep or (talk is not None and not talk.cut):
                item.text, count, cuts = await self._overlap_words(who, item.pcm, ov.replies)
                backchannel = (over and item.text is not None and not cuts
                               and self._is_backchannel_now(who, item.text, item.pcm, ov.replies))
                keep = (keep or cuts
                        or (not over and not backchannel
                            and (ov.began is None or item.text is None or count > 0 or is_continue(item.text))))
                if cuts:
                    await self._cut_talk(transport, talk)
            if before is not None:
                await asyncio.wait({before})  # turns stay in the order they were said
            if keep:
                if self._turn_checker is not None and item.text is not None:
                    item.text = None  # read whole to decide the cut: the turn is what the voice check leaves of it
                    await self._read(who, item)
                enqueue(item, takes_over=await self._takes_over(transport, who, item, state))
            else:
                if item.text and self._is_echo(item.text, item.echo_of):
                    self._record_unanswered(who, item, "echo", record_history=False)
                drop("backchannel" if backchannel else "not words")

        async def eager_read(item: _Heard, before: asyncio.Task[None] | None, *, can_drop_backchannel: bool) -> None:
            """Transcribe speech that arrived while thinking or speaking at once, so stale turns never queue up."""
            try:
                await self._read(who, item)
                if before is not None:
                    await asyncio.wait({before})
                if item.abandoned != self._abandoned:
                    if not self._playing:
                        self._return_countdown(transport, who.identity, self._take_engaged(who.identity))
                    return
                if state.holding or item.error is not None:
                    enqueue(item)
                    return
                if not item.text or self._is_echo(item.text, item.echo_of):
                    if item.text:
                        self._record_unanswered(who, item, "echo", record_history=False)
                    drop("echo" if item.text else "empty")
                    return
                if can_drop_backchannel and self._is_backchannel_now(who, item.text, item.pcm, item.echo_of):
                    drop("backchannel")
                    return
                enqueue(item, takes_over=await self._takes_over(transport, who, item, state))
            finally:
                state.inflight_stt -= 1

        def offer(utt: bytes, silence_ms: int, cutting: bool) -> None:
            """``cutting``: the utterance is long enough to cut the reply that is playing."""
            nonlocal last_vet
            endpoint = self._clock()
            item = _Heard(utt, endpoint - silence_ms / 1000, endpoint, ov.replies if ov.began is not None else (),
                          abandoned=self._abandoned)
            waiting = last_vet if last_vet is not None and not last_vet.done() else None
            over = ov.began is not None and self._play_start is not None and ov.began.talk is self._spoken.talk
            can_cut = cutting and voice.heard(self._barge_voice_ms)
            self_busy = state.active_task is not None or (self._playing and state.active_talk is self._spoken.talk)
            # Talk that began and ended under one reply without being able to cut it (a murmur, "oh", the reply's echo) is not
            # a turn: queued, it would be answered after the reply, out of context. An utterance that began before the reply,
            # or over the one before it, is a real turn that merely ended late.
            if ov.began is not None and ov.check is None and not (can_cut if over else voice.heard(1)):
                if over:
                    self._judged(who, "too little speech", stops=False)
                drop("spoken over a playing reply" if over else "not a voice")
            elif checking and (can_cut or (ov.began is not None and not ov.confirmed)):
                last_vet = start(vet(item, ov, self._spoken.talk if can_cut else None, over, waiting))
            elif waiting is not None or self_busy or state.holding or state.pending or state.inflight_stt or self._playing:
                if waiting_count() >= QUEUE:
                    log.warning("dropped an utterance from %s: still handling earlier ones", who.identity)
                    return
                state.inflight_stt += 1
                last_vet = start(eager_read(item, waiting, can_drop_backchannel=self_busy or over))
            else:
                enqueue(item)  # nothing is before it: the worker reads it at once, and only once

        marked = -1
        log.info("speaker %s joined (ceiling %s)", who.identity, who.ceiling.name.lower())
        self._speakers[who.identity.lower()] = who
        self._speaker_streams[who.identity.lower()] = stream

        def speech_so_far() -> tuple[int, bytes] | None:
            return (seg.speech_ms, seg.snapshot()) if hears and seg.speaking else None

        self._speaking_now[who.identity] = speech_so_far
        self._more_to_hear[who.identity.lower()] = lambda: seg.speaking or bool(state.pending) or state.inflight_stt > 0 or bool(checks)
        try:
            async for frame in stream.frames:
                if capture is not None and not self._recording_stopped:
                    self._roll_recording()
                    if capture_log is not self._audio_log:
                        capture.close()
                        capture, capture_log = self._capture(who), self._audio_log
                        self._captures[who.identity] = capture
                if capture is not None and not self._recording_stopped and not self._device_off_record:
                    capture.write(frame)  # best effort: a write failure stops the capture, not the call
                    if capture.failed:
                        self._recording_failed = True
                loop_now = asyncio.get_running_loop().time()
                if not self._policy.listen(who, playing=self._playing or loop_now < self._muted_until):
                    seg.reset()
                    hearing(False)
                    ov, voice.ms = _Overlap(), 0
                    continue
                played_ms = self._played_ms(loop_now)
                if played_ms is not None and played_ms >= self._ignore_ms and marked != self._play_gen:
                    seg.mark()
                    marked = self._play_gen
                    ov.next_ms = 0
                    if ov.began is None or ov.began is self._spoken:
                        voice.ms = 0  # as for the speech counted by the segmenter: it may be the reply's own echo
                voice.on = self._playing or ov.began is not None
                done = seg.push(frame)
                if seg.speaking or done:
                    self._note_speech(who.identity)
                    if not in_speech and played_ms is not None:
                        ov.began = self._spoken
                in_speech = seg.speaking
                hearing(in_speech and (hears or seg.speech_ms >= HEARING_MS))
                speech_ms = max([seg.speech_ms, *seg.finished_speech_ms])
                cutting = played_ms is not None and self._policy.barge_in(
                    who, playing=True, speaking=seg.speaking or bool(done), speech_ms=speech_ms, played_ms=played_ms)
                if cutting and self._spoken not in ov.replies:
                    ov.later.append(self._spoken)
                silence = getattr(seg, "end_silence_ms", [])
                for index, utt in enumerate(done):
                    quiet = silence[index] if index < len(silence) else 0
                    # Numbers only, so two turn detectors can be compared in real use.
                    log.info("utterance ended: %.1fs long, after %d ms of quiet, detector %s", len(utt) / 2 / SAMPLE_RATE, quiet,
                             getattr(getattr(seg, "_turn_detector", None), "name", "?"))
                    offer(utt, quiet, cutting)
                if done or not seg.speaking:  # too short to be an utterance, or handed on: the next one starts afresh
                    ov, voice.ms = _Overlap(self._spoken if seg.speaking and played_ms is not None else None), 0
                talk = self._spoken.talk
                if (cutting and checking and self._barge_pause and seg.speaking and voice.heard(self._barge_voice_ms)
                        and not talk.paused and not talk.cut):
                    talk.paused = True
                    pause = asyncio.create_task(self._pause(transport, talk, lambda: seg.speaking or bool(checks)))
                    pause.add_done_callback(_report)
                if cutting and not checking:
                    self._judged(who, "somebody spoke", stops=True)
                    await self._cut(transport)
                elif (cutting and not done and not self._spoken.talk.cut and (ov.check is None or ov.check.done())
                      and voice.heard(self._barge_voice_ms) and speech_ms >= max(ov.next_ms, self._barge_verify_ms)):
                    ov.next_ms = speech_ms + self._barge_verify_ms
                    ov.check = start(check(ov, seg.snapshot(), self._spoken.talk))
            if (tail := seg.flush()) is not None:  # the speaker left in the middle of a sentence
                silence = getattr(seg, "end_silence_ms", [])
                if (playing := self._play_start is not None) and self._spoken not in ov.replies:
                    ov.later.append(self._spoken)
                offer(tail, silence[0] if silence else 0, playing)
            await asyncio.gather(*checks, return_exceptions=True)
            state.closed = True
            state.wake.set()
            await worker
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks), return_exceptions=True)
        finally:
            hearing(False)
            if callable(close_seg := getattr(seg, "close", None)):
                close_seg()
            for c in (waiting := [*checks, *([pause] if pause is not None else [])]):
                c.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            if self._child_training is not None:
                self._child_training.reset_if_owner(who.identity)
            if self._game_timer_identity == who.identity:
                self._cancel_game_timer(force=True)
            if self._game_due == who.identity:
                self._game_due = None
            if capture is not None:
                capture.close()
                if self._audio_log is not None and self._audio_log is capture_log:
                    self._audio_log.event("microphone_end", identity=who.identity, file=capture.path.name)
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            for extra in ([state.active_task, state.prev_cancelled]):
                if extra is not None and not extra.done():
                    extra.cancel()
                    await asyncio.gather(extra, return_exceptions=True)
            for bg in list(bg_tasks):
                bg.cancel()
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks), return_exceptions=True)
            if (left := getattr(self._brain, "speaker_left", None)) is not None:
                try:
                    res = left(who.identity)
                    if inspect.isawaitable(res):
                        await res
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - speaker cleanup must not mask exit
                    log.warning("speaker_left for %s failed: %s", who.identity, type(e).__name__)
            if self._speaker_streams.get(who.identity.lower()) is stream:  # a rejoin may already have replaced this entry
                self._speakers.pop(who.identity.lower(), None)
                self._speaker_streams.pop(who.identity.lower(), None)
                self._more_to_hear.pop(who.identity.lower(), None)
                self._speaking_now.pop(who.identity, None)
                self._holding.discard(who.identity)
                self._for_us.pop(who.identity, None)
            self._rest.pop(who.identity, None)
            self._untold.pop(who.identity, None)
            self._ack_owed.pop(who.identity, None)
            self._told_not_kept.discard(who.identity)
            log.info("speaker %s left", who.identity)

    def _played_ms(self, now: float) -> int | None:
        if not self._playing or self._play_start is None:
            return None
        return int(((self._paused_at or now) - self._play_start) * 1000)

    async def _pause(self, transport: Transport, talk: _Talk, talking: Callable[[], bool]) -> None:
        """Silent while somebody talks over ``talk`` and until it is known whether that was words. A cut ends it; otherwise ``talk``
        goes on where it was."""
        playback, began = self._play_gen, asyncio.get_running_loop().time()
        if not await transport.hold(True):
            return
        self._paused_at = began
        if (limit := self._drain_limit) is not None and (when := limit.when()) is not None and not limit.expired():
            limit.reschedule(when + BARGE_PAUSE_MAX_S)  # the silence is not the reply's
        try:
            while (self._playing and self._play_gen == playback and not talk.cut and talking()  # noqa: ASYNC110 - no event for these
                   and asyncio.get_running_loop().time() < began + BARGE_PAUSE_MAX_S):
                await asyncio.sleep(0.03)
        finally:
            self._paused_at = None
            if self._play_start is not None and self._play_gen == playback:
                self._play_start += asyncio.get_running_loop().time() - began
            await transport.hold(False)
            if not talk.cut:
                log.info("the reply goes on: no words so far in what was heard over it")

    async def interrupt(self) -> None:
        """Cut what is being said (a stop key), as a barge-in would: also what is still to come of a reply that is spoken while the
        brain writes it. Nothing happens when nothing is being said."""
        if self._transport is not None:
            await self._cut_talk(self._transport, self._spoken.talk)

    async def hold_replies(self, on: bool) -> None:
        """While ``on``, only announcements are spoken: an answer that plays is cut, one that is still to come is dropped, and a
        game does not count down. For a client whose sound would now go somewhere else, such as into a call in another app."""
        self._replies_held = on
        if on:
            self._cancel_game_timer()
            if not self._spoken.talk.announcement:
                await self.interrupt()

    async def _cut(self, transport: Transport) -> None:
        self._tell("cut")
        if self._playback is not None:
            self._playback.cancel()
        await transport.stop()

    async def _cut_talk(self, transport: Transport, talk: _Talk | None) -> None:
        """Cut ``talk`` if it is still being said: a check that answers late must not cut the next reply."""
        if talk is None:
            return
        talk.cut = True
        if self._playing and self._spoken.talk is talk:
            log.info("reply cut")
            await self._cut(transport)

    def _judged(self, who: Speaker, why: str, *, stops: bool) -> None:
        what = f"{'it stops' if stops else 'it goes on'}: {why}"
        log.info("speech of %s over the reply, %s", who.identity, what)
        self._tell("overlap", what)

    def _brain_acting(self, identity: str) -> bool:
        fn: Callable[[str], bool] | None = getattr(self._brain, "action_in_progress", None)
        return bool(fn(identity)) if callable(fn) else False

    def _engaged_for(self, identity: str) -> bool:
        held = self._engaged
        return self._game_timer_identity == identity or (held is not None and held[0] == identity and held[1] > time.monotonic())

    def _is_backchannel_now(self, who: Speaker, text: str, pcm: bytes, replies: Collection[_Spoken]) -> bool:
        """Rule 1c: a murmur/backchannel while a reply plays or turn runs leaves it alone and is not answered later."""
        if self._engaged_for(who.identity) or who.identity in self._rest:
            return False
        if count_real_words(text) and any(r.asked for r in replies):
            return False  # "yes" over a question is its answer
        if self._gate.commands(text, pcm) or _is_preempt_command(text):
            return False
        return _is_backchannel(text)

    async def _takes_over(self, transport: Transport, who: Speaker, item: _Heard, state: _SpeakerState) -> bool:
        """Whether this ends the turn that is being worked on or spoken. Only what is meant for the assistant does, and only when it
        is the asker who speaks: at a microphone several people share, that must be clear from this very sound. Decides nothing
        about rights, and leaves no trace in the picker: whose turn it is, the turn itself still finds out."""
        if item.error is not None or not item.text or self._is_echo(item.text, item.echo_of):
            return False
        if self._gate.commands(item.text, item.pcm):
            return True  # "stop" and the wake phrase count from anybody, as over a reply
        if not self._gate.for_us(who.identity, item.text, item.pcm):
            return False  # people talking to each other
        if (c := item.check) is not None and (c.mixed or (c.score is not None and c.score < self._rest_min_score)):
            return False  # another voice than the account's
        picker: Any = self._person_picker
        if picker is not None:
            person: str | None = await picker.clearly(item.pcm) if hasattr(picker, "clearly") else None
            if person is not None:
                return person == state.asker
            return bool(getattr(picker, "accepts_default_speaker", False)) and state.asker in ("", who.identity) and not self._open_room
        return not self._open_room

    def _can_join(self, who: Speaker, first: _Heard, second: _Heard) -> bool:
        """Rule 1b: what one person says while something else is worked on is one request, not several. Sync queue coalescing
        stays off with a picker or voice check (those async checks run in ``_whole`` instead)."""
        if self._unfinished_wait_s <= 0 or self._turn_checker is not None or self._person_picker is not None:
            return False
        if first.error is not None or not first.text or not second.text or first.abandoned != second.abandoned:
            return False
        if len(first.pcm) + len(second.pcm) > MAX_JOINED_BYTES or self._is_echo(second.text, second.echo_of):
            return False
        if not self._gate.for_us(who.identity, first.text, first.pcm):
            return False  # that was not said to the assistant: it is no part of a request
        if self._open_room and not self._trails_off(who, first):
            return False  # the next voice in a room may be anybody's, or the television's
        return not self._gate.starts_anew(second.text, second.pcm) and not _is_preempt_command(second.text)

    @staticmethod
    def _joined(first: _Heard, second: _Heard) -> _Heard:
        text = (first.text or "").rstrip(" .\u2026") if looks_unfinished(first.text or "") else first.text
        return _Heard(first.pcm + second.pcm, second.speech_end, second.endpoint, (*first.echo_of, *second.echo_of),
                      f"{text} {second.text}", second.read, abandoned=second.abandoned)

    def _too_late(self, item: _Heard, state: _SpeakerState) -> bool:
        """An answer nobody waits for any more. What only waited because it could not take over is still answered, but of several
        such utterances only the newest: with all of them, someone whose voice is not clear is answered further and further behind."""
        if item.waited_turn and not state.pending:
            return False
        return self._stale_turn_s > 0 and self._clock() - max(item.endpoint, state.freed_at) > self._stale_turn_s

    def _record_unanswered(self, who: Speaker, item: _Heard, outcome: str, *, record_history: bool = True) -> None:
        """Record an out-of-date or superseded utterance in history (without an answer) and emit voice_turn telemetry."""
        if record_history and item.text and self._keep_history and self._person_picker is None:
            past = self._history.setdefault(who.identity, [])
            past.append(_Turn(access_for(who.ceiling, None).caps, item.text, None))
            del past[:-HISTORY_TURNS]
        origin = item.speech_end
        now = self._clock()
        marks = {"speech_end_estimate": 0.0, "vad_end": (item.endpoint - origin) * 1000,
                 "processing_start": (now - origin) * 1000}
        if item.read is not None:
            marks |= {"stt_start": (item.read[0] - origin) * 1000, "stt_end": (item.read[1] - origin) * 1000}
        queue_ms = round(max(0.0, (now - item.endpoint) * 1000), 3)
        self._emit_turn_log(origin, outcome, marks, queue_ms)

    def _emit_turn_log(self, origin: float, outcome: str, marks: dict[str, float], queue_ms: float) -> None:
        log.info("voice_turn %s", json.dumps({"version": 1, "heard": outcome == "heard", "outcome": outcome,
                 "clock_domain": _CLOCK_DOMAIN, "clock_start_ms": round(origin * 1000, 3), "queue_ms": queue_ms,
                 "timestamps_ms": {key: round(value, 3) for key, value in marks.items()}}, separators=(",", ":")))
        if queue_ms > QUEUE_WARN_S * 1000:
            log.warning("queue wait too long: %.0f ms exceeded %.0f ms (outcome=%s)", queue_ms, QUEUE_WARN_S * 1000, outcome)

    async def _overlap_words(self, who: Speaker, pcm: bytes, replies: Collection[_Spoken]) -> tuple[str | None, int, bool]:
        """The transcript of speech over ``replies``, how many real words it holds (none when it is the echo of one), and
        whether they cut the reply. Enough words do, and so does a closer, preempt command or the wake phrase alone;
        backchannels leave it playing; and never a run of a reply's own words, which may be a part of its echo too short
        for the echo test. ``(None, 0, False)`` when it could not be transcribed."""
        try:
            text = (await self._stt.transcribe(pcm)).strip()
        except Exception as e:  # noqa: BLE001 - a failed check leaves the reply playing; logged
            log.error("barge-in check for %s failed: %s", who.identity, type(e).__name__)
            self._judged(who, "it could not be transcribed", stops=False)
            return None, 0, False
        if self._is_echo(text, replies):
            self._judged(who, "its own echo", stops=False)
            return text, 0, False
        count, words = count_real_words(text), echo_words(text)
        own = [r for r in replies if f" {' '.join(words)} " in f" {' '.join(r.words)} "]
        if len(words) > 1 and any(not r.asked for r in own):
            count = 0  # no option of a question was picked: it is a part of the echo
        cmd = self._gate.commands(text, pcm) or _is_preempt_command(text)
        back = not own and not cmd and self._is_backchannel_now(who, text, pcm, replies)
        cuts = not own and not back and (count >= self._barge_words or cmd)
        self._judged(who, "its own echo" if own else "a backchannel" if back and count
                     else f"{count} words" if count >= self._barge_words else "a stop or wake phrase" if cuts
                     else f"{count} of {self._barge_words} words", stops=cuts)
        return text, count, cuts

    async def _work(self, transport: Transport, who: Speaker, state: _SpeakerState,
                    bg_tasks: set[asyncio.Task[None]]) -> None:
        while True:
            await self._pay_ack(transport, who, state)
            while not state.pending and not state.closed:
                state.wake.clear()
                if state.pending or state.closed:
                    break
                await state.wake.wait()
            if state.acting is not None:  # its result comes first, and what is said meanwhile becomes one request
                await asyncio.wait({state.acting})
                state.acting, state.freed_at = None, self._clock()
            if not state.pending:
                return
            item = state.pending.popleft()
            if item.abandoned != self._abandoned:
                log.info("a request of %s was called off before it was looked at", who.identity)
                self._return_countdown(transport, who.identity, self._take_engaged(who.identity))
                continue
            if self._too_late(item, state):
                log.warning("dropped stale utterance from %s before work began", who.identity)
                self._record_unanswered(who, item, "stale")
                continue
            try:
                if (item := await self._whole(transport, who, item, state)) is None:
                    continue
                if self._too_late(item, state):
                    log.warning("dropped stale utterance from %s before work began", who.identity)
                    self._record_unanswered(who, item, "stale")
                    continue
                if state.prev_cancelled is not None:
                    prev, state.prev_cancelled = state.prev_cancelled, None
                    if not prev.done():
                        await asyncio.gather(prev, return_exceptions=True)
                state.active_gen += 1
                gen = state.active_gen
                task = asyncio.create_task(self._turn(
                    transport, who, item.pcm, bg_tasks, speech_end=item.speech_end, endpoint=item.endpoint,
                    echo_of=item.echo_of, text=item.text, read=item.read, error=item.error, state=state, gen=gen, checked=(item.check,) if item.checked else None,
                ))
                state.active_task, state.asker = task, ""
                while not task.done():
                    if state.active_task is not task:
                        break  # detached (acting) or cancelled and replaced by newer speech
                    state.wake.clear()
                    if state.active_task is not task or task.done():
                        break
                    wake_wait = asyncio.create_task(state.wake.wait())
                    try:
                        await asyncio.wait({task, wake_wait}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        wake_wait.cancel()
                        await asyncio.gather(wake_wait, return_exceptions=True)
                if state.active_task is task:
                    await asyncio.gather(task, return_exceptions=True)
                    if not task.cancelled() and (exc := task.exception()) is not None:
                        log.error("turn from %s failed: %s", who.identity, type(exc).__name__)
                    state.active_task = None
                    state.active_talk = None
            except Exception as e:  # noqa: BLE001 - one failed turn must not end the speaker's session; logged
                log.error("turn from %s failed: %s", who.identity, type(e).__name__)
            finally:
                self._tell_hold_over(state)  # no turn came of it

    async def _clearly(self, pcm: bytes) -> MatchedAccount | None:
        """The account this sound alone is clearly recognized as (side-effect-free), or None when unsure or unsupported."""
        picker: Any = self._person_picker
        if picker is None or not hasattr(picker, "clearly"):
            return None
        acct = await picker.clearly(pcm)
        return MatchedAccount(acct) if isinstance(acct, str) and acct else None

    def _check_ok(self, item: _Heard) -> bool:
        """Whether ``item``'s voice check allows joining it with another part (always True when no turn checker is set)."""
        if self._turn_checker is None:
            return True
        c = item.check
        return (c is not None and not c.mixed and c.score is not None
                and math.isfinite(c.score) and c.score >= self._rest_min_score)

    @staticmethod
    def _merge_checks(first: TurnCheck | None, second: TurnCheck | None, first_pcm: bytes, second_pcm: bytes) -> TurnCheck | None:
        if first is None and second is None:
            return None
        p1 = first.pcm if first is not None else first_pcm
        p2 = second.pcm if second is not None else second_pcm
        # A merge only moves toward restriction: an unscored fragment makes the merge unscored; otherwise keep the lower score.
        score = (min(first.score, second.score)
                 if (first is not None and second is not None
                     and first.score is not None and second.score is not None
                     and math.isfinite(first.score) and math.isfinite(second.score))
                 else None)
        return TurnCheck(score=score,
                         mixed=bool((first is not None and first.mixed) or (second is not None and second.mixed)),
                         pcm=p1 + p2)

    async def _whole(self, transport: Transport, who: Speaker, item: _Heard, state: _SpeakerState) -> _Heard | None:
        """``item``, or with what follows it when it trails off ("turn on the ..."): the answer waits a little for the rest.
        None when the speaker dropped it meanwhile (``abandon``).

        When a ``person_picker`` is set, both halves must independently be clearly recognized by voice (side-effect-free
        ``clearly()``) as the exact same account; otherwise nothing is held or joined and a non-matching follow-up stays queued.
        When a ``turn_checker`` is set, both halves must already be checked/filtered with no mixing and score >= ``_rest_min_score``,
        and the joined transcript reuses the checked audio without re-transcribing raw PCM."""
        if self._unfinished_wait_s <= 0:
            return item
        dropped, closed, noises = self._abandoned, self._mic_closed, 0
        first_person: MatchedAccount | None = None
        state.holding = state.hold_untold = True
        self._holding.add(who.identity)
        self._tell("holding", "start")
        try:
            while True:
                await self._read(who, item)
                if self._abandoned != dropped:
                    log.info("a request of %s was called off before it was answered", who.identity)
                    self._return_countdown(transport, who.identity, self._take_engaged(who.identity))
                    return None
                if not self._trails_off(who, item) or len(item.pcm) >= MAX_JOINED_BYTES:
                    return item
                if not self._check_ok(item):
                    return item
                if self._person_picker is not None and first_person is None:
                    first_person = await self._clearly(item.pcm)
                    if first_person is None:
                        return item
                until = item.endpoint + self._unfinished_wait_s
                while (not state.pending and not state.closed and self._abandoned == dropped
                       and (self._mic_closed == closed or state.inflight_stt > 0)
                       and (self._clock() < until
                            or (self.has_more_to_hear(who.identity) and self._clock() < until + REST_MAX_S))):
                    await self._sleep(0.03)
                if self._mic_closed != closed and not state.pending:
                    log.info("an unfinished sentence of %s was dropped: the microphone was closed", who.identity)
                    self._return_countdown(transport, who.identity, self._take_engaged(who.identity))
                    return None
                if self._abandoned != dropped:
                    continue  # to the check above
                self._gate.open_window(who.identity, REST_WINDOW_S)  # it was open, or this is a wake, when these words were said
                if not state.pending:
                    return item
                rest = state.pending.popleft()
                await self._read(who, rest)
                if self._abandoned != dropped:
                    continue
                if rest.error is not None:
                    log.info("an unfinished sentence of %s was dropped: its rest could not be read", who.identity)
                    return rest  # its turn reports the failure; half a request is not carried out
                if rest.text and self._gate.starts_anew(rest.text, rest.pcm):
                    log.info("an unfinished sentence of %s was dropped for the next one", who.identity)
                    item = rest
                    first_person = None
                    continue
                if not rest.text or self._is_echo(rest.text, rest.echo_of):
                    noises += 1  # or our own voice: the rest may still come
                    if noises >= REST_NOISES:
                        return item
                    continue
                if not self._check_ok(rest):
                    log.info("unfinished sentence of %s not joined: follow-up failed voice check", who.identity)
                    state.pending.appendleft(rest)
                    return item
                if self._person_picker is not None and (first_person is None or await self._clearly(rest.pcm) != first_person):
                    log.info("unfinished sentence of %s not joined: follow-up speaker did not match", who.identity)
                    state.pending.appendleft(rest)
                    return item
                log.info("joined an utterance of %s to the unfinished one before it", who.identity)
                merged_check = (self._merge_checks(item.check, rest.check, item.pcm, rest.pcm)
                                if self._turn_checker is not None else None)
                item = _Heard(item.pcm + rest.pcm, rest.speech_end, rest.endpoint, (*item.echo_of, *rest.echo_of),
                              f"{(item.text or '').rstrip(' .\u2026')} {rest.text}", rest.read,
                              check=merged_check, checked=item.checked and rest.checked)
        finally:
            state.holding = False  # told by _tell_hold_over, once what follows has been told
            self._holding.discard(who.identity)

    def _tell_hold_over(self, state: _SpeakerState) -> None:
        """Not when ``_whole`` returns: the turn begins a step of the event loop later, and a microphone gate that saw neither
        in between closed, which ended the listening and turned the music up before the request was carried out."""
        if state.hold_untold:
            state.hold_untold = False
            self._tell("holding", "end")

    def _start_read(self, who: Speaker, item: _Heard) -> None:
        if item.text is not None or item.error is not None or item.read_task is not None:
            return

        async def do_read() -> None:
            began = self._clock()
            try:
                pcm = item.pcm
                if self._turn_checker is not None:  # only what is left of a second voice is read, and once
                    item.check = await self._turn_checker.check(who, pcm)
                    pcm = item.check.pcm if item.check is not None else pcm
                item.text = (await self._stt.transcribe(pcm)).strip()
                item.checked = self._turn_checker is not None
            except Exception as e:  # noqa: BLE001 - raised again by the turn
                item.error = e
            item.read = (began, self._clock())

        item.read_task = asyncio.create_task(do_read())

    async def _read(self, who: Speaker, item: _Heard) -> None:
        """Its transcript. A failure is kept for the turn, which reports it. Never runs STT twice for the same item."""
        if item.text is not None or item.error is not None:
            return
        self._start_read(who, item)
        assert item.read_task is not None
        await asyncio.shield(item.read_task)

    def _trails_off(self, who: Speaker, item: _Heard) -> bool:
        text = item.text
        if not text or not looks_unfinished(text) or is_continue(text) or self._is_echo(text, item.echo_of):
            return False  # "go on" is whole
        asked = self._game_timer_identity == who.identity or (self._engaged is not None and self._engaged[0] == who.identity)
        return asked or self._gate.for_us(who.identity, text, item.pcm)

    def abandon(self) -> None:
        """The person called off what they were saying (a button): a request that has not become a turn yet is dropped."""
        self._abandoned += 1
        self._spoken_question = None
        self._answer_until = 0.0
        self._ack_owed.clear()

    def microphone_closed(self) -> None:
        """The rest of an unfinished sentence cannot come any more: it is dropped. What was said whole is still answered."""
        self._mic_closed += 1
        self._spoken_question = None
        self._answer_until = 0.0
        self._ack_owed.clear()

    async def _pay_ack(self, transport: Transport, who: Speaker, state: _SpeakerState) -> None:
        """Say the "Yes?" that was held back for more words, if what followed the bare phrase was only noise."""
        while who.identity in self._ack_owed and not state.pending and self.has_more_to_hear(who.identity):  # noqa: ASYNC110 - speech dying away sets no event
            await asyncio.sleep(0.03)
        if state.pending or (text := self._ack_owed.pop(who.identity, None)) is None:
            return
        try:
            async with self._floor:
                await self._speak(transport, text, stays_home=_anywhere)
            self._gate.touch(who.identity)
        except Exception as e:  # noqa: BLE001 - as for a failed turn: it must not end the speaker's session; logged
            log.error("acknowledgement for %s failed: %s", who.identity, type(e).__name__)

    async def _run_second_look(self, who: Speaker, pcm: bytes, initial: TurnCheck | None, turn_ref: Any) -> None:
        assert self._turn_checker is not None
        try:
            second_look = getattr(self._turn_checker, "second_look", None)
            if second_look is None or (initial is not None and initial.mixed):
                return  # a mixed turn holds another voice: scoring the whole clip would blame it on the account
            late = await second_look(who, pcm)
            if _disagrees_materially(initial, late):
                late_check = getattr(self._brain, "late_check", None)
                if late_check is not None:
                    await late_check(turn_ref, late)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - background second look must not crash the session
            log.warning("second_look for %s failed: %s", who.identity, type(e).__name__)

    async def _turn(self, transport: Transport, who: Speaker, utt: bytes, *args: Any, **kwargs: Any) -> None:
        """One request. "Off the record" in it: its sound and the reply's are taken out of the recordings again."""
        audio_log = self._audio_log
        reply_from = audio_log.reply.bytes_written if audio_log is not None else 0
        own_from = transport.recording_mark()
        held = self._held_for_later()
        try:
            await self._answer_turn(transport, who, utt, *args, **kwargs)
        finally:
            said_off = self._off_record.pop(id(utt), False)
            if said_off:
                self._unrecorded |= self._held_for_later() - held
            if said_off or self._device_off_record:  # also the first turn, before which the setting was not known
                if (capture := self._captures.get(who.identity)) is not None:
                    capture.forget(utt)
                if audio_log is not None:
                    audio_log.reply.erase(reply_from)
                    audio_log.event("forgotten", identity=who.identity)
                transport.forget_recording(utt, own_from)

    def _held_for_later(self) -> set[str]:
        return {r[0] for r in self._rest.values()} | {e[0] for entries in self._untold.values() for e in entries}

    @property
    def _device_off_record(self) -> bool:
        """The brain says that this device is set off the record: a standing setting, not something said."""
        return bool(getattr(self._brain, "keeps_no_sound", False))

    async def _answer_turn(self, transport: Transport, who: Speaker, utt: bytes,
                    bg_tasks: set[asyncio.Task[None]] | None = None, *, speech_end: float | None = None,
                    endpoint: float | None = None,
                    echo_of: Collection[_Spoken] = (), text: str | None = None,
                    read: tuple[float, float] | None = None, error: Exception | None = None,
                    state: _SpeakerState | None = None, gen: int | None = None,
                    checked: tuple[TurnCheck | None] | None = None) -> None:
        origin = speech_end if speech_end is not None else self._clock()
        marks = {"speech_end_estimate": 0.0, "vad_end": ((endpoint or origin) - origin) * 1000,
                 "processing_start": (self._clock() - origin) * 1000}
        if read is not None:
            marks |= {"processing_start": (read[0] - origin) * 1000, "stt_start": (read[0] - origin) * 1000, "stt_end": (read[1] - origin) * 1000}
        outcome = "error"
        if state is not None:
            self._tell_hold_over(state)  # with nothing awaited before the next line
        self._tell("turn", "start")
        try:
            if error is not None:
                raise error
            outcome = await self._turn_impl(transport, who, utt, bg_tasks, origin, marks, echo_of, text, state, gen, checked)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            self._tell("turn", outcome)
            stt_wait = max(0.0, marks["processing_start"] - marks["vad_end"])
            work_wait = max(0.0, marks["brain_start"] - marks["stt_end"]) if "brain_start" in marks and "stt_end" in marks else 0.0
            self._emit_turn_log(origin, outcome, marks, round(stt_wait + work_wait, 3))

    async def _turn_impl(self, transport: Transport, who: Speaker, utt: bytes,
                         bg_tasks: set[asyncio.Task[None]] | None, origin: float,
                         marks: dict[str, float],
                         echo_of: Collection[_Spoken] = (), heard_text: str | None = None,
                         state: _SpeakerState | None = None, gen: int | None = None,
                         checked: tuple[TurnCheck | None] | None = None) -> str:
        early: list[_EarlyReply] = []  # the first sentence being spoken early, if any: it must never outlive the turn
        try:
            return await self._turn_body(transport, who, utt, bg_tasks, origin, marks, echo_of, early, heard_text, state, gen, checked)
        except asyncio.CancelledError:
            for e in early:
                await e.abort(cancelled=True)
            raise
        except Exception:
            for e in early:
                await e.abort(cancelled=False)
            raise

    async def _pick_person(self, utt: bytes, text: str, *, defer: bool = False,
                           default_speaker: Speaker | None = None,
                           followup: bool = False) -> tuple[Speaker, KnownBy | None, bool]:
        """Ask the picker whose turn this is without handing the conversation over. Returns ``(person, known, dropped)``.
        With ``defer=True``, a picker that supports it holds off recording and learning until ``_finish_pick`` runs."""
        assert self._person_picker is not None
        picker: Any = self._person_picker
        kw: dict[str, Any] = {}
        if getattr(picker, "accepts_text", False):
            kw["text"] = text
        if defer and getattr(picker, "accepts_defer", False):
            kw["defer"] = True
        if default_speaker is not None and getattr(picker, "accepts_default_speaker", False):
            kw["default_speaker"] = default_speaker
            kw["followup"] = followup
        account = await picker.pick(utt, **kw)
        known: KnownBy | None = getattr(picker, "known_by", None)
        ceiling: Tier | None = getattr(picker, "ceiling", None)  # a picker that knows whose turn may do what, turn by turn
        person = self._speakers.get(account.lower())
        if person is None:
            is_intro = getattr(picker, "is_introduced_account", None)
            if ceiling is not None and (getattr(picker, "accepts_default_speaker", False) or (callable(is_intro) and is_intro(account))):
                return Speaker(account, ceiling), known, bool(getattr(picker, "drop", False))
            raise RuntimeError("the voice belongs to an account that is not in this room")
        if ceiling is not None:
            person = replace(person, ceiling=ceiling)
        return person, known, bool(getattr(picker, "drop", False))

    def _finish_pick(self, *, keep: bool) -> None:
        method = "commit_pick" if keep else "discard_pick"
        if callable(fn := getattr(self._person_picker, method, None)):
            fn()

    def _hand_over(self, old: Speaker, new: Speaker) -> None:
        """From here on the conversation at this microphone is ``new``'s."""
        self._gate.hand_over(old.identity, new.identity)
        self._tell("person", new.identity)

    async def _turn_body(self, transport: Transport, who: Speaker, utt: bytes,
                         bg_tasks: set[asyncio.Task[None]] | None, origin: float,
                         marks: dict[str, float], echo_of: Collection[_Spoken],
                         early_holder: list[_EarlyReply], heard_text: str | None = None,
                         state: _SpeakerState | None = None, gen: int | None = None,
                         checked: tuple[TurnCheck | None] | None = None) -> str:

        def mark(name: str) -> None:
            marks[name] = (self._clock() - origin) * 1000

        def is_superseded() -> bool:
            return state is not None and gen is not None and gen in state.superseded

        def set_talk(talk: _Talk) -> None:
            if state is not None and gen is not None and state.active_gen == gen:
                state.active_talk = talk

        check = (checked[0] if checked is not None
                 else await self._turn_checker.check(who, utt) if self._turn_checker is not None else None)
        stt_pcm = check.pcm if check is not None else utt
        if heard_text is not None and (checked is not None or stt_pcm == utt):  # this very audio is transcribed already
            text = heard_text
            for name in ("stt_start", "stt_end"):
                if name not in marks:
                    mark(name)
        else:
            mark("stt_start")
            text = (await self._stt.transcribe(stt_pcm)).strip()
            mark("stt_end")
        if OFF_THE_RECORD.search(text):
            self._off_record[id(utt)] = True  # read by ``_turn``, which holds ``utt`` until then
        if self._child_training is not None and not self._recording_stopped and not self._device_off_record:
            training_reply = self._child_training.handle(who.identity, who.ceiling, text, utt)
            if training_reply is not None:
                async with self._floor:
                    await self._speak(transport, training_reply, stays_home=_anywhere)
                return "training"
        engaged = self._take_engaged(who.identity)  # a game was waiting on this speaker when they spoke
        if not text:
            self._return_countdown(transport, who.identity, engaged)
            return "empty"
        if self._is_echo(text, echo_of):
            return "echo"  # the room played our own reply back: not a person, not answered, not stored
        self._ack_owed.pop(who.identity, None)  # these words get their own answer
        self._answer_until = 0.0  # an answer that was waited for has been heard
        room_who = who
        known: KnownBy | None = None
        picked = False
        has_flags = getattr(self._brain, "turn_flags", None) is not None
        # Something plays in this room: anybody may stop it, so it does not matter that a "stop" is too short to tell whose it is.
        here = callable(plays := getattr(self._brain, "plays_here", None)) and bool(plays())
        maybe_stop = not engaged and self._gate.window_open(room_who.identity) and says_stop(text) and (has_flags or here)
        woke = self._gate.just_woke(room_who.identity)

        def flagged(identity: str) -> bool:
            return (got := self._turn_flags(identity)) is not None and any(got)

        def has_program(identity: str) -> bool:
            return (got := self._turn_flags(identity)) is not None and got[1]

        room_flagged = maybe_stop and flagged(room_who.identity)
        program_speakers = [s for s in self._speakers.values() if has_program(s.identity)] if maybe_stop else []
        any_flagged = maybe_stop and (
            room_flagged or any(flagged(s.identity) for k, s in self._speakers.items() if k != room_who.identity.lower())
        )
        picked_who = room_who
        sure = False
        too_short = False
        pick_finished = False
        if maybe_stop and self._person_picker is not None and (any_flagged or here):
            picked_who, known, dropped = await self._pick_person(
                utt, text, defer=True, default_speaker=room_who,
                followup=self._gate.is_followup(room_who.identity, text, utt),
            )
            picked = True
            too_short = known is not None and (
                (known.how == "none" and known.why == "too_short")
                or (known.how == "session" and bool(getattr(self._person_picker, "too_short", False))
                    and len(program_speakers) == 1 and picked_who.identity == program_speakers[0].identity)
            )
            if dropped:
                self._finish_pick(keep=False)
                pick_finished = True
                # Only a "stop" that counts as the speaker's own ends their program: any other may be a guest, or the television.
                too_short = too_short and known is not None and known.how == "session"
                if too_short and len(program_speakers) == 1:
                    pass  # a short "stop" still ends the single running program, with restricted rights
                elif not here:
                    self._gate.close_window(room_who.identity)
                    self._rest.pop(room_who.identity, None)
                    return "no_wake"  # not answered, not stored: window closed and held rest dropped
                else:
                    picked_who, known = replace(room_who, ceiling=Tier.RESTRICTED), None
            else:
                sure = judged_from_turn(self._person_picker, known)
        forward_who = picked_who
        if not maybe_stop:
            stop_core = False
        elif not picked:
            stop_core = room_flagged
        elif sure:
            stop_core = flagged(picked_who.identity)
        elif too_short and len(program_speakers) == 1:
            # A stop too short for the voice check counts as the single running program's owner, with restricted rights.
            stop_core = True
            forward_who = replace(program_speakers[0], ceiling=Tier.RESTRICTED)
        elif too_short and len(program_speakers) > 1:
            stop_core = False
        elif room_flagged and picked_who.identity == room_who.identity:
            stop_core = True
        else:
            stop_core = False
        if maybe_stop and here and not stop_core and not has_program(picked_who.identity):  # else it would end that program, unsure
            stop_core = True
        verdict = self._gate.admit(room_who.identity, text, utt, engaged=engaged or stop_core)
        if verdict.action == "drop":
            if picked:
                self._finish_pick(keep=False)
            meeting_reply = getattr(self._brain, "meeting_reply", None)
            if callable(meeting_reply) and bool(getattr(self._brain, "meeting_open", False)):
                if self._person_picker is not None:
                    who, known, dropped = await self._pick_person(utt, text, default_speaker=room_who, followup=True)
                    if dropped:
                        return "no_wake"
                voice = await self._voice_id.identify(utt) if self._voice_id is not None else None
                access = replace(access_for(who.ceiling, voice), person=who.identity)
                got = await cast(Awaitable[str], meeting_reply(text, access))
                reply = str(got).strip()
                if isinstance(got, KeptHomeLine):
                    reply = KeptHomeLine(reply)
                if not reply:
                    return "no_wake"
                talk = _Talk()
                set_talk(talk)
                async with self._floor:
                    if is_superseded():
                        return "superseded"
                    mark("tts_start")
                    heard = await self._speak(transport, reply, stays_home=_anywhere, talk=talk, first_audio=lambda: mark("tts_first_audio"),
                                              first_queued=lambda: mark("tts_first_queued"))
                if heard:
                    self._arm_game_timer(transport, room_who.identity)
                return "heard" if heard else "cut"
            return "no_wake"  # people talking to each other: not a turn, not answered, not stored
        if verdict.action in ("ack", "closed"):
            if picked:
                self._finish_pick(keep=False)
            spoken = verdict.text
            if verdict.action == "closed":
                # Per-speaker here (multi-mic transports exist); shared-mic satellites close the room on "window_closed".
                close_who = picked_who.identity if sure else room_who.identity
                self._rest.pop(room_who.identity, None)  # "stop" dismisses the held rest of a long reply
                if close_who != room_who.identity:
                    self._gate.close_window(close_who)
                    self._rest.pop(close_who, None)
                if callable(closed := getattr(self._brain, "window_closed", None)):
                    closed(close_who)
                if program_speakers:
                    spoken = STILL_RUNNING if len(program_speakers) == 1 else STILL_RUNNING_MANY
            if verdict.action == "ack" and self.has_more_to_hear(who.identity):  # "Librarian ... turn on": no "Yes?" over it
                self._ack_owed[who.identity] = spoken
            else:
                async with self._floor:
                    await self._speak(transport, spoken, stays_home=_anywhere)
            if verdict.action == "ack":
                self._gate.touch(who.identity)
            return "wake" if verdict.action == "ack" else "window_closed"
        if maybe_stop:
            self._rest.pop(room_who.identity, None)
        text = verdict.text
        if picked:
            if not pick_finished:
                self._finish_pick(keep=True)
            who = forward_who
            self._hand_over(room_who, who)
        elif self._person_picker is not None:
            followup = (self._gate.mode == "wake_word" and verdict.kind != "wake"
                        and getattr(transport, "turn_source", None) != "wake")
            who, known, dropped = await self._pick_person(utt, text, default_speaker=room_who, followup=followup)
            if dropped:
                if not (here and asks_stop_or_pause(text)):
                    return "no_wake"  # not answered, not stored: as talk that was not for the assistant
                who, known = replace(room_who, ceiling=Tier.RESTRICTED), None
            self._hand_over(room_who, who)
        if stop_core:
            self._gate.close_window(room_who.identity)
            self._gate.close_window(who.identity)
        audience = await self._audience(transport, room_who.identity)
        others_listening = audience != ()

        async def joined() -> bool:  # asked again just before anything of an answer is spoken
            return _somebody_joined(audience, await self._audience(transport, room_who.identity))
        held = self._rest.pop(who.identity, None)  # the rest of a long reply: "go on" speaks it, anything else drops it
        voice = await self._voice_id.identify(utt) if self._voice_id is not None else None
        # The account is the transport's authenticated identity (never what was said): the brain may name the speaker with it.
        access = replace(access_for(who.ceiling, voice), person=who.identity)
        held_go_on = False
        if held is not None and held[4] and others_listening:
            held = None  # somebody joined: the rest of a reply that began without them is not read out to them
        if held is not None and held[1] > time.monotonic() and is_continue(text):
            held_go_on = True
            if check is not None and (check.mixed or check.score is None or check.score < self._rest_min_score):
                # Not clearly the speaker whose reply it was (a second voice at the same microphone saying "yes"): the
                # rest is dropped, and the turn goes to the core with the check, which counts a failed check.
                log.info("held reply not spoken: the voice check did not pass")
            elif not held[3] & ~access.caps:  # a lower voice on the account is not read the rest of a higher turn's reply
                if held[0] in self._unrecorded:
                    self._off_record[id(utt)] = True
                return await self._speak_rest(transport, who, held[0], held[2], access.caps, alone=held[4], stays_home=held[5])
            else:
                log.info("held reply not spoken: this voice holds fewer capabilities than the turn it came from")
        if is_superseded() and state is not None and state.pending:  # they went on speaking before anybody was asked
            mine = _Heard(utt, origin, origin, echo_of, text)
            if self._can_join(room_who, mine, state.pending[0]):
                state.pending[0] = self._joined(mine, state.pending[0])
            return "superseded"
        log.info("turn from %s at %s (%d chars)", who.identity, access.profile, len(text))
        messages: list[dict[str, str]] = []
        past: list[_Turn] | None = None
        if self._keep_history:
            past = self._history.setdefault(who.identity, [])
            for t in past:
                if t.caps & ~access.caps:
                    continue  # held at a higher tier than this turn: cut, never shown to a lower one
                messages.append({"role": "user", "content": t.user})
                if t.reply is not None:
                    messages.append({"role": "assistant", "content": t.reply})
        self._turn_seq += 1
        mark("brain_start")
        detail = wants_detail(text)
        kwargs: dict[str, Any] = {}
        if getattr(self._brain, "accepts_check", False):
            kwargs["check"] = check
        if known is not None and getattr(self._brain, "accepts_known_by", False):
            kwargs["known_by"] = known
        if others_listening and getattr(self._brain, "accepts_others_listening", False):
            kwargs["others_listening"] = True
        if (company := _company(audience)) is not None and getattr(self._brain, "accepts_company", False):
            kwargs["company"] = company
        if getattr(self._brain, "accepts_voice_context", False):
            if self._gate.switchable:  # without it the core offers no way to change the mode
                kwargs["listening_mode"] = self._gate.mode  # the model is told what the call is doing, not left to guess
            if self._reply_target is not None:
                kwargs["reply_max_words"] = self._reply_detail if detail else self._reply_target
        spoken_q, self._spoken_question = self._spoken_question, None
        if getattr(self._brain, "accepts_turn_source", False):  # a wake word, or follow-up listening with none
            if not (engaged or held_go_on) and (src := getattr(transport, "turn_source", None) or ("wake" if stop_core and woke else verdict.kind)) in ("wake", "followup"):
                kwargs["turn_source"] = src
                if src == "followup" and spoken_q is not None and getattr(self._brain, "accepts_spoken_question", False):
                    kwargs["spoken_question"] = spoken_q
        told: str | None = None
        notice_text = ""
        permit = VoicePermit(told=self._told_not_kept, who=who.identity)
        if getattr(self._brain, "accepts_voice_permit", False):
            kwargs["voice_permit"] = permit

        def reply_kept() -> VoicePermit | None:
            return _kept(permit)

        taken_untold: list[tuple[str, Cap, float, bool, bool]] = []
        untold_heard = False

        def with_untold(start: str) -> str:
            """The start of the answer, after what came of every request this person talked over (failures first)."""
            nonlocal told
            if told is not None or not start.strip():
                return start
            told = ""
            entries = self._untold.get(who.identity)
            if entries:
                now = self._clock()
                fresh = [e for e in entries if e[2] > now]
                ready = [e for e in fresh if not e[1] & ~access.caps]
                kept = [e for e in fresh if e not in ready]
                if kept:
                    self._untold[who.identity] = kept
                else:
                    self._untold.pop(who.identity, None)
                if ready:
                    taken_untold.extend(ready)
                    if any(e[0] in self._unrecorded for e in ready):
                        self._off_record[id(utt)] = True
                    ordered = sorted(ready, key=lambda e: 0 if _is_action_failure(e[0]) else 1)
                    lines = [(UNTOLD_FAILED if _is_action_failure(e[0]) else UNTOLD_RESULT) if e[3] and others_listening else e[0]
                             for e in ordered]
                    told = " ".join(dict.fromkeys(lines)) + " "
                    permit.note(any(e[4] for e in ready))
            return told + start

        def restore_untold() -> None:
            if not taken_untold or untold_heard:
                return
            now = self._clock()
            still_fresh = [e for e in taken_untold if e[2] > now]
            taken_untold.clear()
            if still_fresh:
                existing = self._untold.get(who.identity, [])
                self._untold[who.identity] = [*still_fresh, *existing]

        early: _EarlyReply | None = None
        stream = self._stream_first and getattr(self._brain, "accepts_stream", False)
        interim = getattr(self._brain, "accepts_interim", False)
        if stream or interim or self._wait_sign_s > 0:
            early = _EarlyReply(self, transport, self._reply_detail if detail else self._reply_target, mark, who.identity,
                                stays_home=reply_kept, is_superseded=is_superseded, on_talk=set_talk, joined=joined)
            early_holder.append(early)
            if stream:
                kwargs["on_delta"] = lambda delta, e=early: e.feed(with_untold(delta))
            if interim:  # also without early speech: the core takes the line as said
                kwargs["on_interim"] = early.interim
        wait_task: asyncio.Task[None] | None = None
        # Not for a follow-up without the wake phrase or an answer in a game: the core may find it was not for us, or stay silent.
        if early is not None and self._wait_sign_s > 0 and not engaged and kwargs.get("turn_source") != "followup":
            async def wait_sign() -> None:
                await self._sleep(self._wait_sign_s)
                if not is_superseded() and early.first is None and not early.closed:
                    early.interim(WAIT_SIGN_TEXT)
            wait_task = asyncio.create_task(wait_sign())
        if state is not None and gen is not None and state.active_gen == gen:
            state.in_brain, state.asker = True, who.identity
        try:
            try:
                reply = (await self._brain.reply(text, messages, access, **kwargs)).strip()
            except asyncio.CancelledError:
                if is_superseded() and past is not None:
                    past.append(_Turn(access.caps, text))
                    del past[:-HISTORY_TURNS]
                if early is not None:
                    await early.abort(cancelled=True)
                raise
            except Exception:
                if early is not None:
                    await early.abort(cancelled=False)
                raise
            finally:
                if early is not None:
                    early.mark_done()
                if state is not None and gen is not None and state.active_gen == gen:
                    state.in_brain = False
                if wait_task is not None:
                    wait_task.cancel()  # not waited for: whatever comes with the answer (a due timer) would take the floor before it
            mark("brain_end")
            verbatim = callable(take := getattr(self._brain, "take_verbatim", None)) and bool(take(who.identity))
            self._apply_listening_request(who, access)
            if (self._turn_checker is not None and getattr(self._brain, "accepts_check", False)
                    and hasattr(self._turn_checker, "second_look") and hasattr(self._brain, "late_check")):
                last_ref_fn = getattr(self._brain, "last_turn_ref", None)
                turn_ref = last_ref_fn(who.identity) if callable(last_ref_fn) else (who.identity, f"t-{self._turn_seq}")
                if turn_ref is not None:
                    bg = asyncio.create_task(self._run_second_look(who, utt, check, turn_ref))
                    self._bg_tasks.add(bg)
                    bg.add_done_callback(self._bg_tasks.discard)
                    if bg_tasks is not None:
                        bg_tasks.add(bg)
                        bg.add_done_callback(bg_tasks.discard)
            if is_superseded():  # only now: what it changed about listening counts, and so does the second look at the voice
                if early is not None:
                    await early.abort(cancelled=True)
                if past is not None:
                    past.append(_Turn(access.caps, text, reply or None))
                    del past[:-HISTORY_TURNS]
                if reply:
                    self._untold.setdefault(who.identity, []).append(
                        (reply, access.caps, self._clock() + UNTOLD_S, not others_listening, permit.stays_home))
                log.info("detached action turn finished for %s", who.identity)
                return "superseded"
            if not reply:
                if early is not None and early.first is not None:
                    await early.finish("")
                if callable(take_ig := getattr(self._brain, "take_ignored", None)) and bool(take_ig(who.identity)):
                    self._gate.close_window(who.identity)
                    return "no_wake"
                self._arm_game_timer(transport, who.identity)
                return "no_reply"
            notice_heard = False
            try:
                answer = reply
                reply = with_untold(reply) if told is None else told + reply
                reply = self._fit(who.identity, reply, detail=detail, verbatim=verbatim, caps=access.caps, alone=not others_listening,
                                  audience=audience, stays_home=permit.stays_home)
                defer_notice = last_question(plain_speech(reply)) is not None and who.identity not in self._rest
                if not defer_notice and callable(take_notice := getattr(self._brain, "take_notice", None)):
                    notice_text = str(take_notice(who.identity))
                turn: _Turn | None = None
                if past is not None:
                    turn = _Turn(access.caps, text)
                    past.append(turn)
                # In one utterance with the reply: after a second one a speaker would not listen, and the note may be a question.
                said = f"{reply} {notice_text}" if notice_text else reply
                if early is not None and early.first is not None:  # the first sentence is already playing: add the rest
                    heard = await early.finish(said)
                    waiting = early.held
                else:
                    talk = _Talk()
                    set_talk(talk)
                    async with self._floor:
                        if is_superseded():
                            return "superseded"
                        mark("tts_start")
                        heard = await self._speak(transport, said, stays_home=reply_kept, talk=talk,
                                                  first_audio=lambda: mark("tts_first_audio"),
                                                  first_queued=lambda: mark("tts_first_queued"), joined=joined)
                    waiting = talk.held
                if waiting:  # "waiting" was said instead: the answer is not heard, and is kept for when they are alone
                    heard = False
                    self._hold(who.identity, answer, access.caps, stays_home=permit.stays_home)
                notice_heard = heard
                untold_heard = heard
                if heard and turn is not None:  # an answer that was cut before it was heard is not remembered
                    turn.reply = reply
            finally:
                if notice_text and not notice_heard and callable(restore_notice := getattr(self._brain, "restore_notice", None)):
                    restore_notice(who.identity, notice_text)
        finally:
            if not untold_heard and told and early is not None and early.heard_len >= len(told.rstrip()):
                untold_heard = True
            restore_untold()
        mark("playout_end")
        self._spoken_question = last_question(plain_speech(notice_text or reply)) if heard and who.identity not in self._rest else None
        if not stop_core:
            self._gate.touch(who.identity)
        if heard:
            self._arm_game_timer(transport, who.identity)
        if past is not None:
            del past[:-HISTORY_TURNS]
        return "heard" if heard else "cut"

    def _hold(self, identity: str, answer: str, caps: Cap, *, stays_home: bool) -> None:
        """An answer that somebody joined before: told with the next one, as what came of a request made alone is."""
        self._rest.pop(identity, None)
        self._untold.setdefault(identity, []).append((answer, caps, self._clock() + UNTOLD_S, True, stays_home))

    def _fit(self, identity: str, reply: str, *, detail: bool, verbatim: bool, stays_home: bool, caps: Cap = Cap.NONE,
             alone: bool = True, audience: Audience = ()) -> str:
        """The part of ``reply`` to speak now. A game ruling is spoken whole; otherwise a reply over the limit is cut at a
        sentence boundary with an offer to go on, and the rest is kept for "go on" (never lengthened, never padded)."""
        self._rest.pop(identity, None)
        if self._reply_target is None or verbatim:
            return reply
        target = self._reply_detail if detail else self._reply_target
        fitted = budget(reply, target, absolute_for(target, None if detail else self._reply_absolute))
        if fitted.cut:
            self._rest[identity] = (fitted.rest, time.monotonic() + REST_TTL_S, detail, caps, alone, stays_home)
            self._rest_audience[identity] = audience
            log.info("reply cut to its word limit (target %d)", target)
        return fitted.say

    async def _speak_rest(self, transport: Transport, who: Speaker, rest: str, detail: bool, caps: Cap = Cap.NONE, *,
                          stays_home: bool, alone: bool = True) -> str:
        """"Go on": speak the next chunk of the held reply without asking the model again."""
        before = self._rest_audience.get(who.identity, () if alone else None)
        chunk = self._fit(who.identity, rest, detail=detail, verbatim=False, caps=caps, alone=alone, audience=before,
                          stays_home=stays_home)

        async def joined() -> bool:
            return _somebody_joined(before, await self._audience(transport, who.identity))

        talk = _Talk()
        async with self._floor:
            permit = VoicePermit(stays_home=stays_home)
            permit.claim_notice()  # said with the start of the reply
            heard = await self._speak(transport, chunk, stays_home=lambda: _kept(permit), talk=talk, joined=joined)
        if talk.held:
            heard = False
            self._hold(who.identity, rest, caps, stays_home=stays_home)
        self._spoken_question = last_question(plain_speech(chunk)) if heard and who.identity not in self._rest else None
        self._gate.touch(who.identity)
        if heard:
            self._arm_game_timer(transport, who.identity)
        return "heard" if heard else "cut"

    def _on_household_notify(self, account: str, notify_id: str, text: str, expires_in_s: float | None) -> None:
        """Somebody in another room announced something here. The core hears whether it began to play, or was dropped."""
        report = getattr(self._brain, "notify_state", None)

        def became(state: str) -> None:
            if callable(report):
                report(account, notify_id, state)

        transport = self._transport
        if transport is None:
            became("dropped")
            return
        until = asyncio.get_running_loop().time() + (HOUSEHOLD_KEPT_S if expires_in_s is None else expires_in_s)
        self._keep(self._announce(transport, account, "announcement", text, household=True, until=until, became=became))

    def _keep(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _on_notify(self, account: str, kind: str, text: str, label: str | None, duration_s: int | None) -> None:
        """The core announced something outside a turn (a timer is due): speak it into the call. Called from the
        brain's reader, so it only schedules; the floor lock queues it behind a reply that is playing."""
        transport = self._transport
        if transport is None:
            return
        self._keep(self._announce(transport, account, kind, text))

    async def _audience(self, transport: Transport, account: str) -> Audience:
        """Who besides ``account`` is in the call now, with a microphone or without. Only a transport that says it knows
        (``knows_listeners``) is asked: in a room at home everybody present is trusted. Who sits beside a caller, and who
        joins while a part of a reply is being played, is not known here."""
        if not transport.capabilities().knows_listeners:
            return ()
        try:
            # Somebody nothing explains yet may take seconds to look up, and is not ``account``: no need to wait for it.
            roster = await asyncio.wait_for(transport.roster(), ROSTER_S)
        except Exception as e:  # noqa: BLE001 - a call that cannot say who is there is taken for one with others in it
            log.warning("who is in the call is not known: %s", type(e).__name__)
            return None
        if roster is None:
            return None
        return tuple(sorted("?" if s is None else s.identity.lower() for s in roster if s is None or s.identity.lower() != account.lower()))

    async def _announcement_text(self, transport: Transport, account: str, kind: str, text: str,
                                 *, household: bool = False) -> str:
        """The core leaves the label out for a guest, child or unknown owner. Anyone else in the call who is not an adult
        also hears it, so a label (a private errand) is not read out to them either, nor what came of something that was asked for
        earlier. Judged at the moment of speaking, from
        the call's roster when the transport has one (a listener who has published no microphone is still in the room), and
        an unknown participant counts as not an adult. Household announcements (``household=True``) were already cleared
        for the room by the core's policy and never carry private errands."""
        if household:
            return text
        least = NOTIFY_LEAST.get(kind, "Something you asked me for earlier has ended.")
        try:
            roster = await transport.roster()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - when the room cannot be read, say the least
            log.warning("announcement roster failed: %s", type(e).__name__)
            return least
        # Everyone the call has heard from, plus (when the transport can say) everyone in the room: a listener who has
        # published no microphone, or who joined while the roster was being read, still counts.
        others: list[Speaker | None] = [s for k, s in self._speakers.items() if k != account.lower()]
        others += [s for s in (roster or []) if s is None or s.identity.lower() != account.lower()]
        if any(s is None or s.ceiling != Tier.ADULT for s in others):
            return least
        return text

    async def _command_under_way(self, transport: Transport) -> bool:
        """Somebody is saying something to the assistant, or is about to: after its wake word or button, or its own question.
        Not other talk in the room. Where only the words can tell (no wake word heard yet), speech counts until it is long
        enough to be read, and then if it opens with the wake word."""
        if transport.awaiting_command() or self._holding or asyncio.get_running_loop().time() < self._answer_until:
            return True
        if any(self._gate.just_woke(i) and self._gate.window_open(i) for i in self._speaking_now):
            return True
        for identity, so_far in list(self._speaking_now.items()):
            if (heard := so_far()) is None:
                self._for_us.pop(identity, None)
                continue
            if self._gate.mode == ALWAYS or self._gate.window_open(identity) or self._engaged_for(identity):
                return True
            ms, pcm = heard
            if ms < COMMAND_CHECK_MS:
                return True
            if identity not in self._for_us:
                try:
                    text = (await self._stt.transcribe(pcm)).strip()
                except Exception as e:  # noqa: BLE001 - unknown is waited for, which is bounded
                    log.warning("could not tell whether speech is for the assistant: %s", type(e).__name__)
                    return True
                self._for_us[identity] = self._gate.for_us(identity, text, pcm)
            if self._for_us[identity]:
                return True
        return False

    async def _announce(self, transport: Transport, account: str, kind: str, text: str, *, household: bool = False,
                        until: float | None = None, became: Callable[[str], None] = lambda _state: None) -> None:
        """``until``: a time of the event loop after which it is not begun any more. A household announcement always has one."""
        now = asyncio.get_running_loop().time
        if household and until is None:
            until = now() + HOUSEHOLD_KEPT_S
        # Waited for command speech until then, and no later than leaves a second to begin it before ``until``: never lost by waiting.
        wait_until = now() + (self._announce_wait_s if kind in WAITING_KINDS else 0.0)
        if until is not None:
            wait_until = min(wait_until, until - 1.0)
        for wait in (*ANNOUNCE_RETRY_S, None):
            try:
                await self._announce_once(transport, account, kind, text, household=household, until=until, became=became,
                                          wait_until=wait_until)
                return
            except _TooLate:
                log.warning("announcement dropped kind=%s: its time had passed", kind)
                became("dropped")
                return
            except Exception as e:  # noqa: BLE001 - an announcement must not end the call
                if wait is None or (until is not None and now() + wait >= until):
                    log.error("announcement given up kind=%s: %s", kind, type(e).__name__)
                    became("dropped")
                    return
                log.warning("announcement failed kind=%s: %s; trying again in %g s", kind, type(e).__name__, wait)
            await asyncio.sleep(wait)  # without the floor: the call goes on meanwhile

    async def _announce_once(self, transport: Transport, account: str, kind: str, text: str, *, wait_until: float = 0.0,
                             household: bool = False, until: float | None = None,
                             became: Callable[[str], None] = lambda _state: None) -> None:
        def in_time() -> None:
            if until is not None and asyncio.get_running_loop().time() >= until:
                raise _TooLate

        queued = False

        def on_queued() -> None:
            nonlocal queued
            queued = True
            if household:
                self._keep(begun())

        async def begun() -> None:
            wait = getattr(transport, "begun", None)  # a device that fetches what it plays has not begun by being told to
            if not callable(wait) or bool(await cast(Awaitable[bool], wait())):
                became("playing")

        talk = _Talk()
        talk.announcement = True
        talk.household = household
        now = asyncio.get_running_loop().time
        while True:
            while now() < wait_until and await self._command_under_way(transport):
                await self._sleep(0.05)  # without the floor: what is said is answered meanwhile
            async with self._floor:
                # asked again: the reply just heard may have ended in a question, or somebody began while it played
                if now() < wait_until and await self._command_under_way(transport):
                    continue
                in_time()  # the reply before it may have been long
                # Re-decided under the lock: who is in the call can change while a reply plays and this waits.
                owner = self._speakers.get(account.lower())
                self._tell("announce", account)
                spoken_text = await self._announcement_text(transport, account, kind, text, household=household)
                heard = await self._speak(transport, spoken_text, stays_home=_anywhere, talk=talk, first_audio=in_time, first_queued=on_queued)
                break
        if not queued:  # stopped before a sound of it was played
            became("dropped")
        if heard and owner is not None and not household:
            self._gate.open_window(owner.identity, NOTIFY_FOLLOWUP_S)
        log.info("announcement spoken kind=%s heard=%s", kind, heard)

    def _apply_listening_request(self, who: Speaker, access: TurnAccess) -> None:
        """The brain asked to change the listening mode for the rest of this call. The core (``set_listening_mode``) has
        already refused anyone but an identified adult; this is the second lock, on the transport's own ceiling, so a
        brain that is wrong or compromised cannot change a room's mode for a guest, child or unknown voice."""
        take = getattr(self._brain, "take_listening_mode", None)
        mode = take(who.identity) if callable(take) else None
        if mode is None:
            return
        if not self._gate.switchable or mode not in LISTENING_MODES or access.profile != "adult" or who.ceiling != Tier.ADULT:
            log.warning("listening mode request refused (profile %s)", access.profile)
            return
        self._gate.set_mode(mode, identity=who.identity)

    async def _speak(self, transport: Transport, reply: str, *, stays_home: Callable[[], VoicePermit | None],
                     first_audio: Callable[[], None] | None = None,
                     first_queued: Callable[[], None] | None = None, pieces: AsyncIterator[str] | None = None,
                     talk: _Talk | None = None, joined: Callable[[], Awaitable[bool]] | None = None, ungated: int = 0) -> bool:
        """True if the whole reply was heard; False if a barge-in cut it. ``pieces`` (instead of ``reply``) is a reply
        that is still arriving: each piece is synthesized as it comes, into the same playback. ``stays_home`` is asked before
        each piece: the reply's permit when it has to be said at home, else None. A ``KeptHomeLine`` always has to.
        ``joined`` is asked before the first sound of each piece but the first ``ungated``: if it says so, ``WAITING_TEXT``
        is said instead of that piece and all after it, and ``talk.held`` is set (the True returned is then about that line)."""
        if self._replies_held and not (talk is not None and talk.announcement):
            return False

        whole_kept = VoicePermit(stays_home=True) if isinstance(reply, KeptHomeLine) else None

        async def whole() -> AsyncIterator[str]:
            yield reply

        async def waits(ask: Callable[[], Awaitable[bool]] | None) -> bool:
            """Whether somebody joined, so that the answer waits and ``WAITING_TEXT`` is said in place of it."""
            if ask is None or not await ask():
                return False
            spoken.talk.held = True
            spoken.words += echo_words(WAITING_TEXT)
            spoken.asked = False
            return True

        async def say() -> None:
            try:
                audio_bytes = 0
                audio_log = self._audio_log if not (self._recording_stopped or self._device_off_record) else None
                if audio_log is not None:
                    audio_log.event("reply_start", offset_bytes=audio_log.reply.bytes_written)
                ask, free = joined, ungated
                async for part in source:
                    if pieces is not None:
                        part = plain_speech(part)
                        spoken.words += echo_words(part)
                        spoken.asked = spoken.asked or "?" in part.removesuffix(OFFER)
                    if pieces is not None and not part.strip():
                        continue
                    voice = self._tts.synthesize_pcm
                    # A core that does not mark what is to stay home leaves everything to the voice at home, where there is one.
                    if not getattr(self._brain, "core_marks_pieces", True):
                        voice = getattr(self._tts, "synthesize_at_home", None) or voice
                    keep = stays_home() or whole_kept
                    if keep is not None and hasattr(self._tts, "synthesize_at_home"):  # a hosted voice is set up
                        at_home = getattr(self._tts, "synthesize_at_home")  # noqa: B009 - a plain synthesizer has none
                        if at_home is not None:
                            voice = at_home
                        elif keep.claim_notice():
                            spoken.words += echo_words(NOT_KEPT_HOME)
                            part = NOT_KEPT_HOME + part
                    # spoken_times writes English words, so it is only for a core that answers in English.
                    said = spoken_times(part) if getattr(self._brain, "english_replies", True) else part
                    gated, free = ask is not None and free <= 0, free - 1
                    held = checked = False

                    if held := gated and await waits(ask):  # before synthesis, and again before the first sound: synthesis takes a while
                        said, ask = WAITING_TEXT, None
                    sound = voice(said)
                    try:
                        while (chunk := await anext(sound, None)) is not None:
                            if chunk and not checked:
                                checked = True
                                if not held and (held := gated and await waits(ask)):
                                    if isinstance(sound, AsyncGenerator):
                                        await sound.aclose()
                                    ask, sound = None, voice(WAITING_TEXT)
                                    continue
                            if chunk and self._play_start is None:
                                self._play_start, self._play_gen = asyncio.get_running_loop().time(), self._play_gen + 1
                            if not audio_bytes and chunk and first_audio is not None:
                                first_audio()
                            audio_bytes += len(chunk)
                            self._play_s = audio_bytes / (2 * self._tts.sample_rate)
                            await transport.play(chunk, self._tts.sample_rate)
                            if audio_bytes == len(chunk) and chunk and first_queued is not None:
                                first_queued()
                            if audio_log is not None and not self._recording_stopped:
                                audio_log.reply.write(chunk)
                    finally:  # closed at once when cut: a hosted voice must not keep its connection open
                        if (aclose := getattr(sound, "aclose", None)) is not None:
                            await aclose()
                    if held:
                        break
                log.info("reply synthesis queued bytes=%d", audio_bytes)
                if audio_log is not None and not self._recording_stopped:
                    audio_log.event("reply_queued", offset_bytes=audio_log.reply.bytes_written)
                # the reply is "playing" until it has been heard, not until it is queued
                async with asyncio.timeout(self._drain_timeout_s + (BARGE_PAUSE_MAX_S if spoken.talk.paused else 0)) as self._drain_limit:
                    await transport.drain()
                log.info("reply playout drained bytes=%d", audio_bytes)
                if audio_log is not None and not self._recording_stopped:
                    audio_log.event("reply_drained", offset_bytes=audio_log.reply.bytes_written)
            except (TimeoutError, Exception) as e:  # a failed or stalled reply must not keep playing, nor hold the reply lock
                await transport.stop()
                if isinstance(e, TimeoutError):
                    log.warning("a reply did not finish playing within %g s: cut", self._drain_timeout_s)
                    raise asyncio.CancelledError from e  # not heard: treated like a cut reply
                raise

        source, reply = (whole(), plain_speech(reply)) if pieces is None else (pieces, "")
        self._spoken_question = None
        # the offer to go on is a question we add, not one asked
        self._spoken = spoken = _Spoken(
            talk or _Talk(), echo_words(reply), False if (talk is not None and talk.household) else ("?" in reply.removesuffix(OFFER)),
        )
        self._playing = True
        self._tell("speech", "start")
        self._play_start, self._play_s = None, 0.0
        self._playback = task = asyncio.create_task(say())
        try:
            await task
            if spoken.asked and not spoken.talk.announcement:
                self._answer_until = asyncio.get_running_loop().time() + ANSWER_WAIT_S
            return True
        except asyncio.CancelledError:
            if not task.cancelled() or (cur := asyncio.current_task()) is None or cur.cancelling():
                raise  # the whole turn was cancelled, not just the reply cut by a barge-in
            return False
        finally:
            self._playing = False
            self._play_start = None
            self._drain_limit = None
            self._playback = None
            self._muted_until = asyncio.get_running_loop().time() + self._guard_s
            self._tell("speech", "end")


def _anywhere() -> None:
    """For the client's own fixed lines: nothing in them has to stay home."""
    return None


def _kept(permit: VoicePermit) -> VoicePermit | None:
    return permit if permit.stays_home else None


NOT_KEPT_HOME = "I couldn't keep this reply at home: there is no voice here. "



def _report(t: asyncio.Task[None]) -> None:
    if not t.cancelled() and (e := t.exception()) is not None:
        log.error("speaker task failed: %s", type(e).__name__)
