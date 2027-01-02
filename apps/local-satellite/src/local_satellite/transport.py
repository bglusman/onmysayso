"""The computer's own microphone and speaker as a ``Transport``: one speaker stream in, one voice out. ``VoiceCore`` does the rest."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Callable

import numpy as np

from onmysayso_client.hearing import Ear, MicLevelLog, Recorder, TurnSource
from onmysayso_voice.transport import (
    PlaybackPolicy, SAMPLE_RATE, Speaker, SpeakerStream, StreamSinkAdapter, Transport, TransportCapabilities,
)
from local_satellite.audio_io import Backend, DuplexAudio
from local_satellite.echo import SoftwareEcho
from local_satellite.mic_gate import Block, MicGate

log = logging.getLogger("local_satellite.transport")
_RESET = bytes(2)  # handed to the core with the policy saying "do not listen", which makes it drop a half-heard utterance
QUEUE_FRAMES = 1000  # 30 s; the core reads far faster than real time, so this only fills if it hangs


def wake_tone(rate: int = SAMPLE_RATE, level: float = 0.06) -> bytes:
    """Two short rising notes, quiet, with soft edges."""
    def note(hz: float, s: float) -> np.ndarray:
        t = np.arange(int(rate * s)) / rate
        return np.sin(2 * math.pi * hz * t) * np.sin(math.pi * t / s) ** 0.5
    return (np.concatenate([note(660, 0.06), note(990, 0.08)]) * level * 32767).astype("<i2").tobytes()


class _LocalStreamSink:
    """Routes background audio stream samples into ``LocalTransport.audio``'s separate duckable buffer."""

    def __init__(self, transport: LocalTransport) -> None:
        self._transport = transport

    @property
    def sample_rate(self) -> int:
        return self._transport.sample_rate

    def write(self, pcm: bytes, sample_rate: int) -> None:
        self._transport.write(pcm, sample_rate)

    def stop(self) -> None:
        self._transport.stop_stream()


class LocalTransport(Transport):
    """``speakers`` are who this microphone can stand for, first the default one, set by the site's config, never by what is heard."""

    def __init__(self, speakers: list[Speaker], backend: Backend, *, input_name: str, output_name: str, gate: MicGate,
                 echo: SoftwareEcho | None = None, on_state: Callable[[str | None], None] = lambda _p: None,
                 retry_s: float = 2.0) -> None:
        self.speakers, self.gate, self._echo, self._routing = speakers, gate, echo, Ear(speakers, lambda _i: self._offer(_RESET))
        self.more_to_hear: Callable[[str], bool] = lambda _: False
        self.awaiting: Callable[[], bool] = lambda: False  # told to listen, and nothing has answered yet
        self.recorder: Recorder | None = None
        self.mic_level = MicLevelLog(logger=log)
        self.audio = DuplexAudio(backend, input_name, output_name, on_mic=self._heard,
                                 on_reference=echo.played if echo is not None else None, on_state=self._device_state,
                                 retry_s=retry_s)
        self._tell_state = on_state
        self._frames: dict[str, asyncio.Queue[bytes | None]] = {s.identity: asyncio.Queue(maxsize=QUEUE_FRAMES) for s in speakers}
        self._over = asyncio.Event()
        self.resetting: set[str] = set()
        self.pressed = False  # this listening was asked for by the talk key, until something comes of it

    def capabilities(self) -> TransportCapabilities:
        return TransportCapabilities(stream=StreamSinkAdapter(_LocalStreamSink(self)))

    def recording_mark(self) -> int:
        return self.recorder.mark if self.recorder is not None else 0

    def forget_recording(self, heard: bytes, reply_mark: int) -> None:
        if self.recorder is not None:
            self.recorder.forget(heard, reply_mark)

    async def join(self) -> None:
        await self.audio.start()

    async def leave(self) -> None:
        self.hang_up()
        await self.audio.close()

    def hang_up(self) -> None:
        """End the session: the core finishes and calls ``leave``."""
        if not self._over.is_set():
            self._over.set()
            for q in self._frames.values():
                if q.full():
                    q.get_nowait()
                q.put_nowait(None)

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        for s in self.speakers:
            yield SpeakerStream(s, self._stream(s.identity))
        await self._over.wait()

    @property
    def speaker(self) -> Speaker:
        return self._routing.speaker

    @property
    def _ear(self) -> str:
        return self._routing.identity

    def talking_with(self, account: str, *, active: bool = True) -> None:
        """The voice says whose turn this is: move the ear there when the old stream is idle."""
        if active:
            self._routing.point_to(account)
            self.sync_ear()

    def announcing_for(self, account: str) -> None:
        """The assistant is about to speak first, to this account: route what is said back to its stream."""
        self._routing.reset(account)

    def sync_ear(self) -> None:
        """Move the ear to the active speaker once the previous stream has nothing left to hear."""
        self._routing.follow(idle=not self.more_to_hear(self._ear))

    def reset_ear(self) -> None:
        """Return microphone routing to the default (unknown) speaker."""
        self._routing.reset()

    @property
    def turn_source(self) -> TurnSource | None:
        """``BUTTON`` after the talk key, which the voice loop leaves out, so the core never asks whether it was meant for it (as
        for a button on a room speaker). None: the voice loop decides between "wake" and "followup" itself."""
        return TurnSource.BUTTON if self.pressed else None

    def drop_heard(self) -> None:
        """What was being said is called off: close the gate and make the core forget a half-heard utterance."""
        self._offer(_RESET)  # to the stream that has it, so before the ear moves
        self.gate.interrupt()

    def awaiting_command(self) -> bool:
        return self.awaiting()

    async def roster(self) -> list[Speaker | None] | None:
        return None  # a microphone cannot tell who else is in the room

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        self.audio.play(pcm, sample_rate)

    @property
    def sample_rate(self) -> int:
        return self.audio.output_rate

    def write(self, pcm: bytes, sample_rate: int) -> None:
        self.audio.play_stream(pcm, sample_rate)

    def stop_stream(self) -> None:
        self.audio.stop_stream()

    async def drain(self) -> None:
        await self.audio.drain()

    async def hold(self, on: bool) -> bool:
        self.audio.hold(on)
        return True

    async def stop(self) -> None:
        self.audio.stop()

    def tone(self, pcm: bytes) -> None:
        if self.audio.up:
            self.audio.play(pcm, SAMPLE_RATE)

    async def mute(self, on: bool) -> None:
        if on:
            self.gate.block(Block.MUTED)
        try:
            await self.audio.set_mic(not on)
        finally:
            if not on:
                self.gate.unblock(Block.MUTED)

    @property
    def microphone_silent(self) -> bool:
        """Nothing but zeros for five seconds: what macOS delivers when the microphone permission is missing."""
        return self.mic_level.zero_samples > 5 * SAMPLE_RATE

    def _device_state(self, problem: str | None) -> None:
        if problem is not None:
            self.gate.interrupt()  # what was being said is cut off: never joined to what is heard after the return
        self._tell_state(problem)

    # -- microphone ----------------------------------------------------------------------------------------------
    def _heard(self, pcm: bytes) -> None:
        self.mic_level.feed(pcm)
        if self._echo is not None:
            pcm = self._echo.clean(pcm)
        was_open = self.gate.is_open
        out = self.gate.push(pcm)
        if self.gate.take_dirty():
            self._offer(_RESET)
        if self.recorder is not None and out and not was_open:
            self.recorder.run_started(self._ear)
        for f in out:
            if self.recorder is not None:
                self.recorder.write(self._ear, f)
            self._offer(f)

    def _offer(self, frame: bytes | None) -> None:
        if self._over.is_set() and frame is not None:
            return  # the end marker is, or was, the last thing in the queue
        q = self._frames[self._ear]
        if q.full():
            log.warning("the voice loop is not reading the microphone: dropping audio")
            while not q.empty():
                q.get_nowait()
            q.put_nowait(_RESET)  # what comes next must not run into what was before the gap
        q.put_nowait(frame)

    async def _stream(self, identity: str) -> AsyncIterator[bytes]:
        while (f := await self._frames[identity].get()) is not None:
            (self.resetting.add if f is _RESET else self.resetting.discard)(identity)
            yield f


class GatedPolicy:
    """The site's echo policy, plus: the reset marker is not listened to, which clears the core's half-heard utterance."""

    def __init__(self, inner: PlaybackPolicy) -> None:
        self._inner = inner
        self.transport: LocalTransport | None = None
        self.ignore_ms = int(getattr(inner, "ignore_ms", 0))

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not (self.transport is not None and speaker.identity in self.transport.resetting) and self._inner.listen(speaker, playing=playing)

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0, played_ms: int = 0) -> bool:
        return self._inner.barge_in(speaker, playing=playing, speaking=speaking, speech_ms=speech_ms, played_ms=played_ms)
