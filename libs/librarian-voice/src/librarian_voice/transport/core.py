"""The transport-neutral voice core: per speaker, VAD segmenting -> speech to text -> access -> brain -> speech.

Everything platform- or vendor-specific is injected: the ``Transport`` (audio in and out), the ``Transcriber`` and
``Synthesizer`` (Wyoming in the LiveKit app), the ``Brain`` (the shim's OpenAI endpoint) and an optional ``VoiceId``.
Speakers are served concurrently (the P1 ``AgentSession`` hears one participant at a time); replies are spoken one at
a time, so the room has a single voice. Transcripts are household content and are never logged here.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from pathlib import Path
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol

from librarian_voice.speakerid.access import Cap, TurnAccess
from librarian_voice.speakerid.policy import Decision, Tier
from librarian_voice.transport.access import access_for
from librarian_voice.transport.policy import MuteWhilePlaying, PlaybackPolicy
from librarian_voice.transport.child_training import ChildTraining
from librarian_voice.transport.raw_audio import CallAudioLog, RawAudioCapture, prune_old_calls, recording_status
from librarian_voice.transport.reply_budget import (DEFAULT_DETAIL_WORDS, OFFER, absolute_for, budget, early_prefix,
                                                     early_sentence, is_continue, wants_detail)
from librarian_voice.transport.segment import EnergyVad, Segmenter, VoiceActivity
from librarian_voice.transport.types import Speaker, SpeakerStream, Transport, TurnCheck
from librarian_voice.transport.wake_gate import LISTENING_MODES, WakeGate

log = logging.getLogger("librarian_voice.transport")
_CLOCK_DOMAIN = uuid.uuid4().hex  # one process lifetime, so restarts cannot be mixed in reports
HISTORY_TURNS = 3  # turns (question and answer) kept per ACCOUNT for the life of the call (never shared between accounts)
REST_TTL_S = 90.0  # the part of a long reply held back for "go on" is forgotten after this long
NOTIFY_FOLLOWUP_S = 10.0  # after the assistant speaks first (a timer is due), a short window needs no wake phrase
DRAIN_TIMEOUT_S = 30.0  # a playout that has not finished after this long is cut, so it cannot hold the reply lock forever
ECHO_GUARD_S = 0.3  # keep muting this long after a reply has been drained: the room's own echo outlives the queue
QUEUE = 4  # finished utterances waiting for one speaker; more are dropped (and counted in the log)
ENGAGED_TTL_S = 30.0  # speech that interrupted a game's countdown counts as the player's answer for this long
ECHO_MIN_WORDS, ECHO_SHARE = 3, 0.8  # speech over a reply that is 3+ words, 80% of them the reply's own, is its echo
ECHO_QUESTION_COVERAGE = 0.6  # a reply that asked something is answered in its own words ("the kitchen light"): speech is its echo only if it repeats most of the question
REST_MIN_SCORE = 0.6  # "go on" is spoken only for a voice check at least this good (the core's reidentify_min_score default)
_ECHO_WORD = re.compile(r"[a-z0-9']+")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+")
_MD_BULLET = re.compile(r"^[ \t]*[-*\u2022][ \t]+")
_MD_NUMBER = re.compile(r"^[ \t]*\d+[.)][ \t]+")
_MD_MARK = re.compile(r"\*{1,3}|`+|~~|__")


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


def _echo_words(text: str) -> list[str]:
    return [w.strip("'") for w in _ECHO_WORD.findall(text.lower()) if w.strip("'")]


@dataclass
class _Turn:
    caps: Cap  # what the turn was allowed to do: a later turn at a lower tier never sees it (same rule as the shim's context guard)
    user: str
    reply: str | None = None  # None until the answer was actually heard


SYNTH_LEAD_S = 1.0  # how long before the audio runs out the next early sentence is synthesized


class _EarlyReply:
    """Speaks the start of a reply while the brain is still working on the rest (``stream_first_sentence``).

    The first sentence is spoken as soon as it is complete. While its audio plays, the rest (cut to the word budget by the
    core once the whole reply is known) joins the same playback with ``finish``. When the audio runs out first, because a
    tool is running or the model is slow, the playback ends and the floor is given up: a due timer can be announced in the
    gap. What the brain writes next takes the floor again. A cut by barge-in ends it all; ``finish`` then reports it was not
    heard and the rest is dropped, as for a reply that was cut.

    ``interim`` is a line the brain wants said while a tool runs ("Just a moment."). It is spoken the same way but is no part
    of the reply: it is not in what the budget measures, and it is dropped once it is out of date."""

    def __init__(self, core: VoiceCore, transport: Transport, limit: int | None, mark: Callable[[str], None],
                 identity: str) -> None:
        self._core, self._transport, self._limit, self._mark = core, transport, limit, mark
        self._identity = identity
        self._buffer = ""
        self._news = asyncio.Event()  # the buffer grew, or ``finish`` was called
        self._final: str | None = None  # what is left to say, once the whole reply is known
        self._over = False  # the final part was queued: the playback in progress is the last
        self._task: asyncio.Task[bool] | None = None
        self.first: str | None = None  # the first sentence; "" when an interim line was said before there was one
        self._spoken = ""  # everything queued so far, always the start of the reply
        self.closed = False  # finish or abort has run: nothing is left to clean up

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

    def _out_of_date(self) -> bool:
        """The floor was busy when the interim line came, and now the reply is here, or its asker has spoken again."""
        return self._final is not None or bool(self._buffer) or self._core.has_more_to_hear(self._identity)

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
                if not (interim and self._out_of_date()):
                    if first:
                        self._mark("tts_start")
                    heard = await self._core._speak(
                        self._transport, "", pieces=self._source(part),
                        first_audio=(lambda: self._mark("tts_first_audio")) if first else None,
                        first_queued=(lambda: self._mark("tts_first_queued")) if first else None)
                    first = False
                    if not heard:
                        return False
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


class TurnChecker(Protocol):
    async def check(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        """Per-turn voice check (returns filtered PCM when mixed, or None when no check applies)."""


SECOND_LOOK_DISAGREE_DELTA = 0.15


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
                 policy: PlaybackPolicy | None = None, voice_id: VoiceId | None = None,
                 turn_checker: TurnChecker | None = None, keep_history: bool = True,
                 vad_factory: Callable[[], VoiceActivity] = EnergyVad,
                 segmenter_factory: Callable[[VoiceActivity], Segmenter] = Segmenter,
                 guard_s: float = ECHO_GUARD_S, drain_timeout_s: float = DRAIN_TIMEOUT_S,
                 raw_audio_dir: str | None = None, raw_audio_account: str | None = None,
                 game_timeout_s: float = 8.0, wake_gate: WakeGate | None = None,
                 reply_target_words: int | None = None, reply_absolute_words: int | None = None,
                 reply_detail_words: int = DEFAULT_DETAIL_WORDS, rest_min_score: float = REST_MIN_SCORE,
                 stream_first_sentence: bool = False) -> None:
        self._rest_min_score = rest_min_score
        self._stt, self._tts, self._brain, self._voice_id = transcriber, synthesizer, brain, voice_id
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
        self._child_training: ChildTraining | None = None
        self._floor = asyncio.Lock()  # one reply voice
        self._playing = False
        self._guard_s, self._muted_until, self._drain_timeout_s = guard_s, 0.0, drain_timeout_s
        self._history: dict[str, list[_Turn]] = {}  # by authenticated account, so a republished microphone keeps its context
        self._playback: asyncio.Task[None] | None = None
        self._play_start: float | None = None
        self._play_gen = 0
        self._play_s = 0.0  # seconds of audio queued in this playback
        self._ignore_ms = int(getattr(self._policy, "ignore_ms", 0))
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._turn_seq = 0
        self._game_timeout_s = game_timeout_s
        self._game_timer: asyncio.Task[None] | None = None
        self._game_timer_identity: str | None = None
        self._game_due: str | None = None  # whose move it is, kept while speech or noise holds the countdown
        self._game_teardowns = 0
        self._game_generation = 0
        self._game_sleeping = False
        self._engaged: tuple[str, float] | None = None  # (speaker, expiry): speech that interrupted their game countdown
        self._echo_words: frozenset[str] = frozenset()  # words of the reply last spoken, to spot its echo in the STT
        self._echo_asked = False  # that reply asked a question: its answer reuses its words
        # Listening mode for THIS call only (a new call builds a new core): "always" unless the site asks for a wake word.
        self._gate = wake_gate if wake_gate is not None else WakeGate()
        # Spoken-reply limits in words (None: no limit). The reply is only ever cut, never lengthened; see reply_budget.
        self._reply_target, self._reply_absolute, self._reply_detail = reply_target_words, reply_absolute_words, reply_detail_words
        self._rest: dict[str, tuple[str, float, bool, Cap]] = {}  # identity -> (unspoken rest, expiry, detail, caps of the turn it came from): "go on" speaks it
        self._speaker_streams: dict[str, SpeakerStream] = {}  # which stream registered each speaker (a rejoin replaces it)
        self._stream_first = stream_first_sentence  # speak the reply's first sentence while the brain writes the rest
        self._more_to_hear: dict[str, Callable[[], bool]] = {}  # by identity: is that speaker talking, or an utterance of theirs waiting?
        self._speakers: dict[str, Speaker] = {}  # lower-cased identity -> speaker, for who is in the call now
        self._transport: Transport | None = None

    @property
    def listening_mode(self) -> str:
        return self._gate.mode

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
        if task is not None and task is not asyncio.current_task() and (self._game_sleeping or force):
            task.cancel()
        return task

    def _note_speech(self, identity: str) -> None:
        """Speech began (or an utterance ended). Only the speaker a countdown waits on stops it, and what they say is then
        their answer: remember that, because stopping the countdown also forgets who it was waiting on."""
        if self._game_timer_identity not in (None, identity):
            return  # somebody else's talk does not stop (or take over) the player's countdown
        if self._game_timer_identity == identity:
            self._engaged = (identity, time.monotonic() + ENGAGED_TTL_S)
        self._cancel_game_timer()

    def _take_engaged(self, identity: str) -> bool:
        """True once if a game was waiting on ``identity`` when they spoke (their answer needs no wake phrase)."""
        held = self._engaged
        if held is not None and held[0] == identity:
            self._engaged = None
            if held[1] > time.monotonic():
                return True
        return self._game_timer_identity == identity

    @staticmethod
    def _is_echo(text: str, echo_of: tuple[frozenset[str], bool] | None) -> bool:
        """The speech began under a playing reply and is (nearly) that reply's words: the room's echo, not a person.
        ``echo_of`` is the reply that was playing when the utterance ended (its words, and whether it asked a question),
        None when the speech did not begin under a reply: only speech that overlapped playback counts, so someone repeating
        a request the reply quoted is still heard. An answer that picks one of a question's options uses only a few of its
        words; a real echo of a question repeats most of them."""
        words = _echo_words(text)
        if echo_of is None or len(words) < ECHO_MIN_WORDS:
            return False
        reply_words, asked = echo_of
        if sum(w in reply_words for w in words) < ECHO_SHARE * len(words):
            return False
        return not asked or len(set(words) & reply_words) >= ECHO_QUESTION_COVERAGE * len(reply_words)

    def _arm_game_timer(self, transport: Transport, identity: str) -> None:
        if self._game_timeout_s <= 0 or not hasattr(self._brain, "game_timeout"):
            return
        self._cancel_game_timer()
        generation = self._game_generation
        self._game_timer_identity = self._game_due = identity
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
                    if generation == self._game_generation:
                        self._game_timer_identity = None
                    return
                async with self._floor:
                    if (teardowns == self._game_teardowns and await self._speak(transport, result)
                            and generation == self._game_generation):
                        self._arm_game_timer(transport, identity)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - silence handling must not end the call
                log.warning("game timeout failed: %s", type(e).__name__)

        self._game_timer = asyncio.create_task(expire())

    def has_more_to_hear(self, identity: str) -> bool:
        """``identity`` is talking, or has said something this call has not answered yet, after the turn being handled."""
        check = self._more_to_hear.get(identity.lower())
        return check is not None and check()

    def audio_left_s(self) -> float:
        """How much of the audio queued in this playback has not been heard yet, by the clock."""
        if self._play_start is None:
            return 0.0
        return max(0.0, self._play_start + self._play_s - asyncio.get_running_loop().time())

    @property
    def playing(self) -> bool:
        return self._playing

    async def run(self, transport: Transport) -> None:
        """Join, serve every speaker until the call ends, then leave (also on cancellation or error)."""
        await transport.join()
        self._recording_stopped = False
        tasks: set[asyncio.Task[None]] = set()
        self._transport = transport
        if callable(set_sink := getattr(self._brain, "set_notify_sink", None)):
            set_sink(self._on_notify)  # the core announces a due timer: speak it into this call
        try:
            async for stream in transport.streams():
                t = asyncio.create_task(self._serve(transport, stream))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
                t.add_done_callback(_report)
        finally:
            if callable(set_sink := getattr(self._brain, "set_notify_sink", None)):
                set_sink(None)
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

    def _prune_recordings(self) -> None:
        if not self._raw_audio_root:
            return
        try:
            prune_old_calls(Path(self._raw_audio_root))
        except OSError as exc:
            log.warning("could not prune old recordings: %s", exc)

    async def _serve(self, transport: Transport, stream: SpeakerStream) -> None:
        who, seg = stream.speaker, self._segmenter_factory(self._vad_factory())
        capture = None
        # Whole-call capture is an explicit single-adult consent mode. Stop the
        # recording if another account joins, including assistant playback.
        if self._raw_audio_dir and (who.identity != self._raw_audio_account or who.ceiling != Tier.ADULT):
            self._recording_stopped = True
            self._child_training = None
            log.warning("full call audio capture stopped: unconsented speaker")
        if self._raw_audio_dir and not self._recording_stopped and self._audio_log is None:
            try:
                self._audio_log = CallAudioLog(self._raw_audio_dir, self._tts.sample_rate)
                self._child_training = ChildTraining(self._audio_log)
                log.warning("full call audio capture started path=%s", self._audio_log.path)
            except OSError as exc:
                self._recording_stopped = True
                log.warning("full call audio capture unavailable: %s", exc)
        if self._audio_log is not None and not self._recording_stopped:
            try:
                capture = RawAudioCapture(str(self._audio_log.path), who.identity)
                self._audio_log.event("microphone_start", identity=who.identity, file=capture.path.name, rate=16000)
            except OSError as exc:
                log.warning("raw microphone capture unavailable: %s", exc)
        queue: asyncio.Queue[tuple[bytes, float, float, tuple[frozenset[str], bool] | None] | None] = asyncio.Queue(maxsize=QUEUE)
        bg_tasks: set[asyncio.Task[None]] = set()
        worker = asyncio.create_task(self._work(transport, who, queue, bg_tasks))

        overlapped = False  # speech was heard while a reply played since the last utterance was queued
        in_speech = False  # the segmenter was in speech on the previous frame

        def offer(utt: bytes, silence_ms: int = 0) -> None:
            nonlocal overlapped
            try:
                endpoint = time.perf_counter()
                # the reply this speech overlapped, as it is now: a later reply must not change what counts as its echo
                echo_of = (self._echo_words, self._echo_asked) if overlapped else None
                queue.put_nowait((utt, endpoint - silence_ms / 1000, endpoint, echo_of))
                overlapped = False
            except asyncio.QueueFull:
                log.warning("dropped an utterance from %s: still handling earlier ones", who.identity)

        marked = -1
        began_over = False
        log.info("speaker %s joined (ceiling %s)", who.identity, who.ceiling.name.lower())
        self._speakers[who.identity.lower()] = who
        self._speaker_streams[who.identity.lower()] = stream
        self._more_to_hear[who.identity.lower()] = lambda: seg.speaking or not queue.empty()
        try:
            async for frame in stream.frames:
                if capture is not None and not self._recording_stopped:
                    capture.write(frame)  # best effort: a write failure stops the capture, not the call
                loop_now = asyncio.get_running_loop().time()
                if not self._policy.listen(who, playing=self._playing or loop_now < self._muted_until):
                    seg.reset()
                    continue
                played_ms = self._played_ms(loop_now)
                if played_ms is None:
                    began_over = False  # the reply it began under is over (ended or cut): a later one did not start it
                if played_ms is not None and played_ms >= self._ignore_ms and marked != self._play_gen:
                    seg.mark()
                    marked = self._play_gen
                done = seg.push(frame)
                if seg.speaking or done:
                    self._note_speech(who.identity)
                    if not in_speech:
                        began_over = played_ms is not None  # did this utterance START under a playing reply?
                    overlapped = overlapped or began_over
                    in_speech = seg.speaking
                elif in_speech:
                    in_speech, overlapped = False, False  # noise under the minimum ended with no utterance: it must not taint the next turn
                speech_ms = max([seg.speech_ms, *seg.finished_speech_ms])
                cutting = played_ms is not None and self._policy.barge_in(
                    who, playing=True, speaking=seg.speaking or bool(done), speech_ms=speech_ms, played_ms=played_ms)
                if done and played_ms is not None and not cutting and began_over:
                    # Talk that began and ended under the playing reply without cutting it (a murmur, "oh", the reply's
                    # echo): not a turn. Queued, it would be answered after the reply, out of context. An utterance that
                    # began BEFORE the reply started is a real turn that merely ended late: it is kept.
                    log.info("dropped %d overlap utterance(s) from %s: spoken over a playing reply", len(done), who.identity)
                    done, overlapped = [], False
                if done:
                    began_over = played_ms is not None and seg.speaking
                silence = getattr(seg, "end_silence_ms", [])
                for index, utt in enumerate(done):
                    offer(utt, silence[index] if index < len(silence) else 0)
                if cutting:
                    await self._cut(transport)
            if (tail := seg.flush()) is not None:
                silence = getattr(seg, "end_silence_ms", [])
                offer(tail, silence[0] if silence else 0)
            await queue.put(None)
            await worker
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks), return_exceptions=True)
        finally:
            if self._child_training is not None:
                self._child_training.reset_if_owner(who.identity)
            if self._game_timer_identity == who.identity:
                self._cancel_game_timer(force=True)
            if self._game_due == who.identity:
                self._game_due = None
            if capture is not None:
                capture.close()
                if self._audio_log is not None:
                    self._audio_log.event("microphone_end", identity=who.identity, file=capture.path.name)
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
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
            self._rest.pop(who.identity, None)
            log.info("speaker %s left", who.identity)

    def _played_ms(self, now: float) -> int | None:
        if not self._playing or self._play_start is None:
            return None
        return int((now - self._play_start) * 1000)

    async def _cut(self, transport: Transport) -> None:
        if self._playback is not None:
            self._playback.cancel()
        await transport.stop()

    async def _work(self, transport: Transport, who: Speaker, queue: asyncio.Queue[tuple[bytes, float, float, tuple[frozenset[str], bool] | None] | None],
                    bg_tasks: set[asyncio.Task[None]]) -> None:
        while (item := await queue.get()) is not None:
            utt, speech_end, endpoint, echo_of = item
            try:
                await self._turn(transport, who, utt, bg_tasks, speech_end=speech_end, endpoint=endpoint,
                                 echo_of=echo_of)
            except Exception as e:  # noqa: BLE001 - one failed turn must not end the speaker's session; logged
                log.error("turn from %s failed: %s", who.identity, type(e).__name__)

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

    async def _turn(self, transport: Transport, who: Speaker, utt: bytes,
                    bg_tasks: set[asyncio.Task[None]] | None = None, *, speech_end: float | None = None,
                    endpoint: float | None = None,
                    echo_of: tuple[frozenset[str], bool] | None = None) -> None:
        origin = speech_end if speech_end is not None else time.perf_counter()
        marks = {"speech_end_estimate": 0.0, "vad_end": ((endpoint or origin) - origin) * 1000,
                 "processing_start": (time.perf_counter() - origin) * 1000}
        outcome = "error"
        try:
            outcome = await self._turn_impl(transport, who, utt, bg_tasks, origin, marks, echo_of)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            log.info("voice_turn %s", json.dumps({"version": 1, "heard": outcome == "heard", "outcome": outcome,
                     "clock_domain": _CLOCK_DOMAIN, "clock_start_ms": round(origin * 1000, 3),
                     "timestamps_ms": {key: round(value, 3) for key, value in marks.items()}}, separators=(",", ":")))

    async def _turn_impl(self, transport: Transport, who: Speaker, utt: bytes,
                         bg_tasks: set[asyncio.Task[None]] | None, origin: float,
                         marks: dict[str, float],
                         echo_of: tuple[frozenset[str], bool] | None = None) -> str:
        early: list[_EarlyReply] = []  # the first sentence being spoken early, if any: it must never outlive the turn
        try:
            return await self._turn_body(transport, who, utt, bg_tasks, origin, marks, echo_of, early)
        except asyncio.CancelledError:
            for e in early:
                await e.abort(cancelled=True)
            raise
        except Exception:
            for e in early:
                await e.abort(cancelled=False)
            raise

    async def _turn_body(self, transport: Transport, who: Speaker, utt: bytes,
                         bg_tasks: set[asyncio.Task[None]] | None, origin: float,
                         marks: dict[str, float], echo_of: tuple[frozenset[str], bool] | None,
                         early_holder: list[_EarlyReply]) -> str:

        def mark(name: str) -> None:
            marks[name] = (time.perf_counter() - origin) * 1000

        check = await self._turn_checker.check(who, utt) if self._turn_checker is not None else None
        stt_pcm = check.pcm if check is not None else utt
        mark("stt_start")
        text = (await self._stt.transcribe(stt_pcm)).strip()
        mark("stt_end")
        if self._child_training is not None and not self._recording_stopped:
            training_reply = self._child_training.handle(who.identity, who.ceiling, text, utt)
            if training_reply is not None:
                async with self._floor:
                    await self._speak(transport, training_reply)
                return "training"
        engaged = self._take_engaged(who.identity)  # a game was waiting on this speaker when they spoke
        if not text:
            # Noise from another speaker must not take over the countdown of the player who is due to speak; noise
            # from the player themselves (who engaged it) returns the countdown to them.
            if engaged or self._game_timer_identity in (None, who.identity):
                self._arm_game_timer(transport, self._game_due or who.identity)
            return "empty"
        if self._is_echo(text, echo_of):
            return "echo"  # the room played our own reply back: not a person, not answered, not stored
        verdict = self._gate.admit(who.identity, text, utt, engaged=engaged)
        if verdict.action == "drop":
            return "no_wake"  # people talking to each other: not a turn, not answered, not stored
        if verdict.action in ("ack", "closed"):
            if verdict.action == "closed":
                self._rest.pop(who.identity, None)  # "stop" dismisses the held rest of a long reply
            async with self._floor:
                await self._speak(transport, verdict.text)
            if verdict.action == "ack":
                self._gate.touch(who.identity)
            return "wake" if verdict.action == "ack" else "window_closed"
        text = verdict.text
        held = self._rest.pop(who.identity, None)  # the rest of a long reply: "go on" speaks it, anything else drops it
        voice = await self._voice_id.identify(utt) if self._voice_id is not None else None
        # The account is the transport's authenticated identity (never what was said): the brain may name the speaker with it.
        access = replace(access_for(who.ceiling, voice), person=who.identity)
        if held is not None and held[1] > time.monotonic() and is_continue(text):
            if check is not None and (check.mixed or check.score is None or check.score < self._rest_min_score):
                # Not clearly the speaker whose reply it was (a second voice at the same microphone saying "yes"): the
                # rest is dropped, and the turn goes to the core with the check, which counts a failed check.
                log.info("held reply not spoken: the voice check did not pass")
            elif not held[3] & ~access.caps:  # a lower voice on the account is not read the rest of a higher turn's reply
                return await self._speak_rest(transport, who, held[0], held[2], access.caps)
            else:
                log.info("held reply not spoken: this voice holds fewer capabilities than the turn it came from")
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
        if getattr(self._brain, "accepts_voice_context", False):
            kwargs["listening_mode"] = self._gate.mode  # the model is told what the call is doing, not left to guess
            if self._reply_target is not None:
                kwargs["reply_max_words"] = self._reply_detail if detail else self._reply_target
        early: _EarlyReply | None = None
        stream = self._stream_first and getattr(self._brain, "accepts_stream", False)
        interim = getattr(self._brain, "accepts_interim", False)
        if stream or interim:
            early = _EarlyReply(self, transport, self._reply_detail if detail else self._reply_target, mark, who.identity)
            early_holder.append(early)
            if stream:
                kwargs["on_delta"] = early.feed
            if interim:  # also without early speech: the core takes the line as said
                kwargs["on_interim"] = early.interim
        reply = (await self._brain.reply(text, messages, access, **kwargs)).strip()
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
        if not reply:
            if early is not None and early.first is not None:
                await early.finish("")
            self._arm_game_timer(transport, who.identity)
            return "no_reply"
        reply = self._fit(who.identity, reply, detail=detail, verbatim=verbatim, caps=access.caps)
        turn: _Turn | None = None
        if past is not None:
            turn = _Turn(access.caps, text)
            past.append(turn)
        if early is not None and early.first is not None:  # the first sentence is already playing: add the rest
            heard = await early.finish(reply)
            if heard and turn is not None:
                turn.reply = reply
        else:
            async with self._floor:
                mark("tts_start")
                heard = await self._speak(transport, reply, first_audio=lambda: mark("tts_first_audio"),
                                          first_queued=lambda: mark("tts_first_queued"))
                if heard and turn is not None:  # an answer that was cut before it was heard is not remembered
                    turn.reply = reply
        mark("playout_end")
        self._gate.touch(who.identity)
        if heard:
            self._arm_game_timer(transport, who.identity)
        if past is not None:
            del past[:-HISTORY_TURNS]
        return "heard" if heard else "cut"

    def _fit(self, identity: str, reply: str, *, detail: bool, verbatim: bool, caps: Cap = Cap.NONE) -> str:
        """The part of ``reply`` to speak now. A game ruling is spoken whole; otherwise a reply over the limit is cut at a
        sentence boundary with an offer to go on, and the rest is kept for "go on" (never lengthened, never padded)."""
        self._rest.pop(identity, None)
        if self._reply_target is None or verbatim:
            return reply
        target = self._reply_detail if detail else self._reply_target
        fitted = budget(reply, target, absolute_for(target, None if detail else self._reply_absolute))
        if fitted.cut:
            self._rest[identity] = (fitted.rest, time.monotonic() + REST_TTL_S, detail, caps)
            log.info("reply cut to its word limit (target %d)", target)
        return fitted.say

    async def _speak_rest(self, transport: Transport, who: Speaker, rest: str, detail: bool, caps: Cap = Cap.NONE) -> str:
        """"Go on": speak the next chunk of the held reply without asking the model again."""
        chunk = self._fit(who.identity, rest, detail=detail, verbatim=False, caps=caps)
        async with self._floor:
            heard = await self._speak(transport, chunk)
        self._gate.touch(who.identity)
        if heard:
            self._arm_game_timer(transport, who.identity)
        return "heard" if heard else "cut"

    def _on_notify(self, account: str, kind: str, text: str, label: str | None, duration_s: int | None) -> None:
        """The core announced something outside a turn (a timer is due): speak it into the call. Called from the
        brain's reader, so it only schedules; the floor lock queues it behind a reply that is playing."""
        transport = self._transport
        if transport is None:
            return
        task = asyncio.create_task(self._announce(transport, account, kind, text))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _announcement_text(self, transport: Transport, account: str, kind: str, text: str) -> str:
        """The core leaves the label out for a guest, child or unknown owner. Anyone else in the call who is not an adult
        also hears it, so a label (a private errand) is not read out to them either. Judged at the moment of speaking, from
        the call's roster when the transport has one (a listener who has published no microphone is still in the room), and
        an unknown participant counts as not an adult."""
        if kind != "timer":
            return text
        try:
            roster = await transport.roster()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - when the room cannot be read, say the least
            log.warning("announcement roster failed: %s", type(e).__name__)
            return "A timer is done."
        # Everyone the call has heard from, plus (when the transport can say) everyone in the room: a listener who has
        # published no microphone, or who joined while the roster was being read, still counts.
        others: list[Speaker | None] = [s for k, s in self._speakers.items() if k != account.lower()]
        others += [s for s in (roster or []) if s is None or s.identity.lower() != account.lower()]
        if any(s is None or s.ceiling != Tier.ADULT for s in others):
            return "A timer is done."
        return text

    async def _announce(self, transport: Transport, account: str, kind: str, text: str) -> None:
        try:
            async with self._floor:
                # Re-decided under the lock: who is in the call can change while a reply plays and this waits.
                owner = self._speakers.get(account.lower())
                heard = await self._speak(transport, await self._announcement_text(transport, account, kind, text))
            if heard and owner is not None:
                self._gate.open_window(owner.identity, NOTIFY_FOLLOWUP_S)
            log.info("announcement spoken kind=%s heard=%s", kind, heard)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - an announcement must not end the call
            log.warning("announcement failed: %s", type(e).__name__)

    def _apply_listening_request(self, who: Speaker, access: TurnAccess) -> None:
        """The brain asked to change the listening mode for the rest of this call. The core (``set_listening_mode``) has
        already refused anyone but an identified adult; this is the second lock, on the transport's own ceiling, so a
        brain that is wrong or compromised cannot change a room's mode for a guest, child or unknown voice."""
        take = getattr(self._brain, "take_listening_mode", None)
        mode = take(who.identity) if callable(take) else None
        if mode is None:
            return
        if mode not in LISTENING_MODES or access.profile != "adult" or who.ceiling != Tier.ADULT:
            log.warning("listening mode request refused (profile %s)", access.profile)
            return
        self._gate.set_mode(mode, identity=who.identity)

    async def _speak(self, transport: Transport, reply: str, *, first_audio: Callable[[], None] | None = None,
                     first_queued: Callable[[], None] | None = None, pieces: AsyncIterator[str] | None = None) -> bool:
        """True if the whole reply was heard; False if a barge-in cut it. ``pieces`` (instead of ``reply``) is a reply
        that is still arriving: each piece is synthesized as it comes, into the same playback."""
        async def whole() -> AsyncIterator[str]:
            yield reply

        async def say() -> None:
            try:
                audio_bytes = 0
                audio_log = self._audio_log if not self._recording_stopped else None
                if audio_log is not None:
                    audio_log.event("reply_start", offset_bytes=audio_log.reply.bytes_written)
                async for part in source:
                    if pieces is not None:
                        part = plain_speech(part)
                        self._echo_words |= frozenset(_echo_words(part))
                        self._echo_asked = self._echo_asked or "?" in part.removesuffix(OFFER)
                    if pieces is not None and not part.strip():
                        continue
                    async for chunk in self._tts.synthesize_pcm(part):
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
                log.info("reply synthesis queued bytes=%d", audio_bytes)
                if audio_log is not None and not self._recording_stopped:
                    audio_log.event("reply_queued", offset_bytes=audio_log.reply.bytes_written)
                # the reply is "playing" until it has been heard, not until it is queued
                await asyncio.wait_for(transport.drain(), self._drain_timeout_s)
                log.info("reply playout drained bytes=%d", audio_bytes)
                if audio_log is not None and not self._recording_stopped:
                    audio_log.event("reply_drained", offset_bytes=audio_log.reply.bytes_written)
            except (TimeoutError, Exception) as e:  # a failed or stalled reply must not keep playing, nor hold the reply lock
                await transport.stop()
                if isinstance(e, TimeoutError):
                    log.warning("a reply did not finish playing within %g s: cut", self._drain_timeout_s)
                    raise asyncio.CancelledError from e  # not heard: treated like a cut reply
                raise

        if pieces is None:
            reply = plain_speech(reply)
            self._echo_words = frozenset(_echo_words(reply))
            self._echo_asked = "?" in reply.removesuffix(OFFER)  # the offer to go on is a question we add, not one asked
            source = whole()
        else:
            self._echo_words, self._echo_asked = frozenset(), False
            source = pieces
        self._playing = True
        self._play_start, self._play_s = None, 0.0
        self._playback = task = asyncio.create_task(say())
        try:
            await task
            return True
        except asyncio.CancelledError:
            if not task.cancelled() or (cur := asyncio.current_task()) is None or cur.cancelling():
                raise  # the whole turn was cancelled, not just the reply cut by a barge-in
            return False
        finally:
            self._playing = False
            self._play_start = None
            self._playback = None
            self._muted_until = asyncio.get_running_loop().time() + self._guard_s


def _report(t: asyncio.Task[None]) -> None:
    if not t.cancelled() and (e := t.exception()) is not None:
        log.error("speaker task failed: %s", type(e).__name__)
