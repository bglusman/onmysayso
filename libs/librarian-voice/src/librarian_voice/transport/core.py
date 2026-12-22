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
import time
import uuid
from pathlib import Path
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol

from librarian_voice.speakerid.access import Cap, TurnAccess
from librarian_voice.speakerid.policy import Decision, Tier
from librarian_voice.transport.access import access_for
from librarian_voice.transport.policy import MuteWhilePlaying, PlaybackPolicy
from librarian_voice.transport.child_training import ChildTraining
from librarian_voice.transport.raw_audio import CallAudioLog, RawAudioCapture, prune_old_calls
from librarian_voice.transport.segment import EnergyVad, Segmenter, VoiceActivity
from librarian_voice.transport.types import Speaker, SpeakerStream, Transport, TurnCheck

log = logging.getLogger("librarian_voice.transport")
_CLOCK_DOMAIN = uuid.uuid4().hex  # one process lifetime, so restarts cannot be mixed in reports
HISTORY_TURNS = 3  # turns (question and answer) kept per ACCOUNT for the life of the call (never shared between accounts)
DRAIN_TIMEOUT_S = 30.0  # a playout that has not finished after this long is cut, so it cannot hold the reply lock forever
ECHO_GUARD_S = 0.3  # keep muting this long after a reply has been drained: the room's own echo outlives the queue
QUEUE = 4  # finished utterances waiting for one speaker; more are dropped (and counted in the log)


@dataclass
class _Turn:
    caps: Cap  # what the turn was allowed to do: a later turn at a lower tier never sees it (same rule as the shim's context guard)
    user: str
    reply: str | None = None  # None until the answer was actually heard


class Transcriber(Protocol):
    async def transcribe(self, pcm: bytes) -> str:
        """16 kHz mono 16-bit PCM -> text ('' when nothing was said)."""


class Synthesizer(Protocol):
    sample_rate: int

    def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        """Mono 16-bit PCM chunks at ``sample_rate``."""


class Brain(Protocol):
    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        """The spoken reply. ``access`` is what this turn may do: a brain must not exceed it."""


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
                 game_timeout_s: float = 8.0) -> None:
        self._stt, self._tts, self._brain, self._voice_id = transcriber, synthesizer, brain, voice_id
        self._turn_checker, self._keep_history = turn_checker, keep_history
        self._policy: PlaybackPolicy = policy if policy is not None else MuteWhilePlaying()
        self._vad_factory, self._segmenter_factory = vad_factory, segmenter_factory
        self._raw_audio_account = raw_audio_account.strip() if raw_audio_account else None
        self._raw_audio_dir = raw_audio_dir if self._raw_audio_account else None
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
                timeout = self._brain.game_timeout(identity)
                result = await timeout if inspect.isawaitable(timeout) else timeout
                # The core has already scored this: speech meanwhile must not lose the ruling. Only teardown drops it.
                if teardowns != self._game_teardowns or not result:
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

    @property
    def playing(self) -> bool:
        return self._playing

    async def run(self, transport: Transport) -> None:
        """Join, serve every speaker until the call ends, then leave (also on cancellation or error)."""
        await transport.join()
        self._recording_stopped = False
        tasks: set[asyncio.Task[None]] = set()
        try:
            async for stream in transport.streams():
                t = asyncio.create_task(self._serve(transport, stream))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
                t.add_done_callback(_report)
        finally:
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
        queue: asyncio.Queue[tuple[bytes, float, float] | None] = asyncio.Queue(maxsize=QUEUE)
        bg_tasks: set[asyncio.Task[None]] = set()
        worker = asyncio.create_task(self._work(transport, who, queue, bg_tasks))

        def offer(utt: bytes, silence_ms: int = 0) -> None:
            try:
                endpoint = time.perf_counter()
                queue.put_nowait((utt, endpoint - silence_ms / 1000, endpoint))
            except asyncio.QueueFull:
                log.warning("dropped an utterance from %s: still handling earlier ones", who.identity)

        marked = -1
        log.info("speaker %s joined (ceiling %s)", who.identity, who.ceiling.name.lower())
        try:
            async for frame in stream.frames:
                if capture is not None and not self._recording_stopped:
                    capture.write(frame)  # best effort: a write failure stops the capture, not the call
                loop_now = asyncio.get_running_loop().time()
                if not self._policy.listen(who, playing=self._playing or loop_now < self._muted_until):
                    seg.reset()
                    continue
                played_ms = self._played_ms(loop_now)
                if played_ms is not None and played_ms >= self._ignore_ms and marked != self._play_gen:
                    seg.mark()
                    marked = self._play_gen
                done = seg.push(frame)
                if seg.speaking or done:
                    self._cancel_game_timer()
                silence = getattr(seg, "end_silence_ms", [])
                for index, utt in enumerate(done):
                    offer(utt, silence[index] if index < len(silence) else 0)
                speech_ms = max([seg.speech_ms, *seg.finished_speech_ms])
                if played_ms is not None and self._policy.barge_in(
                        who, playing=True, speaking=seg.speaking or bool(done), speech_ms=speech_ms, played_ms=played_ms):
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
            log.info("speaker %s left", who.identity)

    def _played_ms(self, now: float) -> int | None:
        if not self._playing or self._play_start is None:
            return None
        return int((now - self._play_start) * 1000)

    async def _cut(self, transport: Transport) -> None:
        if self._playback is not None:
            self._playback.cancel()
        await transport.stop()

    async def _work(self, transport: Transport, who: Speaker, queue: asyncio.Queue[tuple[bytes, float, float] | None],
                    bg_tasks: set[asyncio.Task[None]]) -> None:
        while (item := await queue.get()) is not None:
            utt, speech_end, endpoint = item
            try:
                await self._turn(transport, who, utt, bg_tasks, speech_end=speech_end, endpoint=endpoint)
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
                    endpoint: float | None = None) -> None:
        origin = speech_end if speech_end is not None else time.perf_counter()
        marks = {"speech_end_estimate": 0.0, "vad_end": ((endpoint or origin) - origin) * 1000,
                 "processing_start": (time.perf_counter() - origin) * 1000}
        outcome = "error"
        try:
            outcome = await self._turn_impl(transport, who, utt, bg_tasks, origin, marks)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            log.info("voice_turn %s", json.dumps({"version": 1, "heard": outcome == "heard", "outcome": outcome,
                     "clock_domain": _CLOCK_DOMAIN, "clock_start_ms": round(origin * 1000, 3),
                     "timestamps_ms": {key: round(value, 3) for key, value in marks.items()}}, separators=(",", ":")))

    async def _turn_impl(self, transport: Transport, who: Speaker, utt: bytes,
                         bg_tasks: set[asyncio.Task[None]] | None, origin: float,
                         marks: dict[str, float]) -> str:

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
        if not text:
            # Noise from another speaker must not take over the countdown of the player who is due to speak.
            if self._game_timer_identity in (None, who.identity):
                self._arm_game_timer(transport, self._game_due or who.identity)
            return "empty"
        voice = await self._voice_id.identify(utt) if self._voice_id is not None else None
        # The account is the transport's authenticated identity (never what was said): the brain may name the speaker with it.
        access = replace(access_for(who.ceiling, voice), person=who.identity)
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
        if getattr(self._brain, "accepts_check", False):
            reply = (await self._brain.reply(text, messages, access, check=check)).strip()  # type: ignore[call-arg]
        else:
            reply = (await self._brain.reply(text, messages, access)).strip()
        mark("brain_end")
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
            self._arm_game_timer(transport, who.identity)
            return "no_reply"
        turn: _Turn | None = None
        if past is not None:
            turn = _Turn(access.caps, text)
            past.append(turn)
        async with self._floor:
            mark("tts_start")
            heard = await self._speak(transport, reply, first_audio=lambda: mark("tts_first_audio"),
                                      first_queued=lambda: mark("tts_first_queued"))
            if heard and turn is not None:  # an answer that was cut before it was heard is not remembered
                turn.reply = reply
        mark("playout_end")
        if heard:
            self._arm_game_timer(transport, who.identity)
        if past is not None:
            del past[:-HISTORY_TURNS]
        return "heard" if heard else "cut"

    async def _speak(self, transport: Transport, reply: str, *, first_audio: Callable[[], None] | None = None,
                     first_queued: Callable[[], None] | None = None) -> bool:
        """True if the whole reply was heard; False if a barge-in cut it."""
        async def say() -> None:
            try:
                audio_bytes = 0
                audio_log = self._audio_log if not self._recording_stopped else None
                if audio_log is not None:
                    audio_log.event("reply_start", offset_bytes=audio_log.reply.bytes_written)
                async for chunk in self._tts.synthesize_pcm(reply):
                    if chunk and self._play_start is None:
                        self._play_start, self._play_gen = asyncio.get_running_loop().time(), self._play_gen + 1
                    if not audio_bytes and chunk and first_audio is not None:
                        first_audio()
                    audio_bytes += len(chunk)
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

        self._playing = True
        self._play_start = None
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
