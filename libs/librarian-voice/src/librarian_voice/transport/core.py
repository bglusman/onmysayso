"""The transport-neutral voice core: per speaker, VAD segmenting -> speech to text -> access -> brain -> speech.

Everything platform- or vendor-specific is injected: the ``Transport`` (audio in and out), the ``Transcriber`` and
``Synthesizer`` (Wyoming in the LiveKit app), the ``Brain`` (the shim's OpenAI endpoint) and an optional ``VoiceId``.
Speakers are served concurrently (the P1 ``AgentSession`` hears one participant at a time); replies are spoken one at
a time, so the room has a single voice. Transcripts are household content and are never logged here.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Protocol

from librarian_voice.speakerid.access import Cap, TurnAccess
from librarian_voice.speakerid.policy import Decision
from librarian_voice.transport.access import access_for
from librarian_voice.transport.policy import MuteWhilePlaying, PlaybackPolicy
from librarian_voice.transport.segment import EnergyVad, Segmenter, VoiceActivity
from librarian_voice.transport.types import Speaker, SpeakerStream, Transport

log = logging.getLogger("librarian_voice.transport")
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


class VoiceCore:
    def __init__(self, *, transcriber: Transcriber, synthesizer: Synthesizer, brain: Brain,
                 policy: PlaybackPolicy | None = None, voice_id: VoiceId | None = None,
                 vad_factory: Callable[[], VoiceActivity] = EnergyVad,
                 segmenter_factory: Callable[[VoiceActivity], Segmenter] = Segmenter,
                 guard_s: float = ECHO_GUARD_S, drain_timeout_s: float = DRAIN_TIMEOUT_S) -> None:
        self._stt, self._tts, self._brain, self._voice_id = transcriber, synthesizer, brain, voice_id
        self._policy: PlaybackPolicy = policy if policy is not None else MuteWhilePlaying()
        self._vad_factory, self._segmenter_factory = vad_factory, segmenter_factory
        self._floor = asyncio.Lock()  # one reply voice
        self._playing = False
        self._guard_s, self._muted_until, self._drain_timeout_s = guard_s, 0.0, drain_timeout_s
        self._history: dict[str, list[_Turn]] = {}  # by authenticated account, so a republished microphone keeps its context
        self._playback: asyncio.Task[None] | None = None
        self._play_start: float | None = None  # loop time the current reply's first chunk was handed to the transport
        self._play_gen = 0  # counts replies that began playing, so a speaker marks its segmenter once per reply
        self._ignore_ms = int(getattr(self._policy, "ignore_ms", 0))

    @property
    def playing(self) -> bool:
        return self._playing

    async def run(self, transport: Transport) -> None:
        """Join, serve every speaker until the call ends, then leave (also on cancellation or error)."""
        await transport.join()
        tasks: set[asyncio.Task[None]] = set()
        try:
            async for stream in transport.streams():
                t = asyncio.create_task(self._serve(transport, stream))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
                t.add_done_callback(_report)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await transport.stop()
            await transport.leave()

    async def _serve(self, transport: Transport, stream: SpeakerStream) -> None:
        who, seg = stream.speaker, self._segmenter_factory(self._vad_factory())
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=QUEUE)
        worker = asyncio.create_task(self._work(transport, who, queue))

        def offer(utt: bytes) -> None:
            try:
                queue.put_nowait(utt)
            except asyncio.QueueFull:
                log.warning("dropped an utterance from %s: still handling earlier ones", who.identity)

        marked = -1  # the reply (``_play_gen``) whose self-trigger window this speaker's segmenter has already marked
        log.info("speaker %s joined (ceiling %s)", who.identity, who.ceiling.name.lower())
        try:
            async for frame in stream.frames:
                loop_now = asyncio.get_running_loop().time()
                if not self._policy.listen(who, playing=self._playing or loop_now < self._muted_until):
                    seg.reset()
                    continue
                played_ms = self._played_ms(loop_now)
                if played_ms is not None and played_ms >= self._ignore_ms and marked != self._play_gen:
                    seg.mark()  # speech heard until now may be the reply's own echo (or began before it): it does not count
                    marked = self._play_gen
                done = seg.push(frame)
                for utt in done:
                    offer(utt)
                speech_ms = max([seg.speech_ms, *seg.finished_speech_ms])
                if played_ms is not None and self._policy.barge_in(
                        who, playing=True, speaking=seg.speaking or bool(done), speech_ms=speech_ms, played_ms=played_ms):
                    await self._cut(transport)
            if (tail := seg.flush()) is not None:
                offer(tail)
            await queue.put(None)
            await worker
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            log.info("speaker %s left", who.identity)

    def _played_ms(self, now: float) -> int | None:
        """How long the current reply has been audible; None while nothing is playing or it is still being synthesized."""
        if not self._playing or self._play_start is None:
            return None
        return int((now - self._play_start) * 1000)

    async def _cut(self, transport: Transport) -> None:
        if self._playback is not None:
            self._playback.cancel()
        await transport.stop()

    async def _work(self, transport: Transport, who: Speaker, queue: asyncio.Queue[bytes | None]) -> None:
        while (utt := await queue.get()) is not None:
            try:
                await self._turn(transport, who, utt)
            except Exception as e:  # noqa: BLE001 - one failed turn must not end the speaker's session; logged
                log.error("turn from %s failed: %s", who.identity, type(e).__name__)

    async def _turn(self, transport: Transport, who: Speaker, utt: bytes) -> None:
        text = (await self._stt.transcribe(utt)).strip()
        if not text:
            return
        voice = await self._voice_id.identify(utt) if self._voice_id is not None else None
        access = access_for(who.ceiling, voice)
        log.info("turn from %s at %s (%d chars)", who.identity, access.profile, len(text))
        past = self._history.setdefault(who.identity, [])
        messages: list[dict[str, str]] = []
        for t in past:
            if t.caps & ~access.caps:
                continue  # held at a higher tier than this turn: cut, never shown to a lower one
            messages.append({"role": "user", "content": t.user})
            if t.reply is not None:
                messages.append({"role": "assistant", "content": t.reply})
        reply = (await self._brain.reply(text, messages, access)).strip()
        if not reply:
            return
        turn = _Turn(access.caps, text)
        past.append(turn)
        async with self._floor:
            if await self._speak(transport, reply):  # an answer that was cut before it was heard is not remembered
                turn.reply = reply
        del past[:-HISTORY_TURNS]

    async def _speak(self, transport: Transport, reply: str) -> bool:
        """True if the whole reply was heard; False if a barge-in cut it."""
        async def say() -> None:
            try:
                async for chunk in self._tts.synthesize_pcm(reply):
                    if self._play_start is None:  # the first audible chunk starts the self-trigger clock, not the synthesis
                        self._play_start, self._play_gen = asyncio.get_running_loop().time(), self._play_gen + 1
                    await transport.play(chunk, self._tts.sample_rate)
                # the reply is "playing" until it has been heard, not until it is queued
                await asyncio.wait_for(transport.drain(), self._drain_timeout_s)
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
