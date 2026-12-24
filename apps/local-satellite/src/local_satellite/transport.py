"""The computer's own microphone and speaker as a ``Transport``: one speaker stream in, one voice out. ``VoiceCore`` does the rest."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Callable

import numpy as np

from librarian_voice.transport import PlaybackPolicy, SAMPLE_RATE, Speaker, SpeakerStream, Transport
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


class LocalTransport(Transport):
    """``speaker`` is who this microphone belongs to, set by the site's config, never by what is heard."""

    def __init__(self, speaker: Speaker, backend: Backend, *, input_name: str, output_name: str, gate: MicGate,
                 echo: SoftwareEcho | None = None, on_state: Callable[[str | None], None] = lambda _p: None,
                 retry_s: float = 2.0) -> None:
        self.speaker, self.gate, self._echo = speaker, gate, echo
        self.audio = DuplexAudio(backend, input_name, output_name, on_mic=self._heard,
                                 on_reference=echo.played if echo is not None else None, on_state=self._device_state,
                                 retry_s=retry_s)
        self._tell_state = on_state
        self._frames: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=QUEUE_FRAMES)
        self._over = asyncio.Event()
        self.resetting = False
        self._zeros = 0  # samples of exact digital silence in a row: a real microphone always has some noise

    async def join(self) -> None:
        await self.audio.start()

    async def leave(self) -> None:
        self.hang_up()
        await self.audio.close()

    def hang_up(self) -> None:
        """End the session: the core finishes and calls ``leave``."""
        self._over.set()
        self._offer(None)

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        yield SpeakerStream(self.speaker, self._stream())
        await self._over.wait()

    async def roster(self) -> list[Speaker | None] | None:
        return None  # a microphone cannot tell who else is in the room

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        self.audio.play(pcm, sample_rate)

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
        return self._zeros > 5 * SAMPLE_RATE

    def _device_state(self, problem: str | None) -> None:
        if problem is not None:
            self.gate.interrupt()  # what was being said is cut off: never joined to what is heard after the return
        self._tell_state(problem)

    # -- microphone ----------------------------------------------------------------------------------------------
    def _heard(self, pcm: bytes) -> None:
        self._zeros = 0 if pcm.strip(b"\0") else self._zeros + len(pcm) // 2
        if self._echo is not None:
            pcm = self._echo.clean(pcm)
        out = self.gate.push(pcm)
        if self.gate.take_dirty():
            self._offer(_RESET)
        for f in out:
            self._offer(f)

    def _offer(self, frame: bytes | None) -> None:
        if self._over.is_set() and frame is not None:
            return  # the end marker is, or was, the last thing in the queue
        if self._frames.full():
            log.warning("the voice loop is not reading the microphone: dropping audio")
            while not self._frames.empty():
                self._frames.get_nowait()
            self._frames.put_nowait(_RESET)  # what comes next must not run into what was before the gap
        self._frames.put_nowait(frame)

    async def _stream(self) -> AsyncIterator[bytes]:
        while (f := await self._frames.get()) is not None:
            self.resetting = f is _RESET
            yield f


class GatedPolicy:
    """The site's echo policy, plus: the reset marker is not listened to, which clears the core's half-heard utterance."""

    def __init__(self, inner: PlaybackPolicy) -> None:
        self._inner = inner
        self.transport: LocalTransport | None = None
        self.ignore_ms = int(getattr(inner, "ignore_ms", 0))

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not (self.transport is not None and self.transport.resetting) and self._inner.listen(speaker, playing=playing)

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0, played_ms: int = 0) -> bool:
        return self._inner.barge_in(speaker, playing=playing, speaking=speaking, speech_ms=speech_ms, played_ms=played_ms)
