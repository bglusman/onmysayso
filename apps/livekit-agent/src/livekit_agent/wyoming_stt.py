"""LiveKit Agents STT plugin for a Wyoming ASR server (Whisper and compatible).

Wyoming ASR is one request per utterance: Transcribe, AudioStart, AudioChunk..., AudioStop, then a Transcript.
It is not streaming, so wrap it with ``livekit.agents.stt.StreamAdapter`` and a VAD (``WyomingSTT.streaming``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt, utils
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient

log = logging.getLogger("livekit_agent.stt")
WIRE_RATE, WIRE_WIDTH, WIRE_CHANNELS = 16000, 2, 1  # what Wyoming Whisper expects
CHUNK_SAMPLES = 1600  # 100 ms


def to_wire_pcm(frame: rtc.AudioFrame) -> bytes:
    """Mono 16 kHz 16-bit little-endian PCM from any frame."""
    pcm = np.frombuffer(frame.data, dtype="<i2")
    if frame.num_channels > 1:
        pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype("<i2")
    if frame.sample_rate == WIRE_RATE:
        return pcm.tobytes()
    resampler = rtc.AudioResampler(frame.sample_rate, WIRE_RATE, num_channels=1)
    mono = rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, len(pcm))
    out = resampler.push(mono) + resampler.flush()
    return b"".join(bytes(f.data) for f in out)


class WyomingSTT(stt.STT):
    def __init__(self, host: str, port: int, *, language: str = "en", timeout: float = 30.0,
                 client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._host, self._port, self._language, self._timeout = host, port, language, timeout
        self._client_factory = client_factory

    @property
    def model(self) -> str:
        return "wyoming-asr"

    @property
    def provider(self) -> str:
        return "wyoming"

    def streaming(self, vad: Any) -> stt.StreamAdapter:
        return stt.StreamAdapter(stt=self, vad=vad)

    async def _recognize_impl(self, buffer: utils.AudioBuffer, *, language: NotGivenOr[str] = NOT_GIVEN,
                              conn_options: APIConnectOptions) -> stt.SpeechEvent:
        lang = language if isinstance(language, str) else self._language
        text = await self.transcribe(to_wire_pcm(utils.combine_frames(buffer)), lang)
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                               alternatives=[stt.SpeechData(language=LanguageCode(lang), text=text)])

    async def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        """16 kHz mono 16-bit PCM -> text, bounded by the timeout. Also the transport core's ``Transcriber``."""
        try:
            return await asyncio.wait_for(self._transcribe(pcm, language or self._language), timeout=self._timeout)
        except (OSError, asyncio.TimeoutError, EOFError) as e:
            raise APIConnectionError(f"Wyoming STT {self._host}:{self._port} failed: {type(e).__name__}") from e

    async def _transcribe(self, pcm: bytes, language: str) -> str:
        client = self._client_factory(self._host, self._port)
        async with client:
            await client.write_event(Transcribe(language=language).event())
            await client.write_event(AudioStart(rate=WIRE_RATE, width=WIRE_WIDTH, channels=WIRE_CHANNELS).event())
            step = CHUNK_SAMPLES * WIRE_WIDTH
            for i in range(0, len(pcm), step):
                await client.write_event(AudioChunk(rate=WIRE_RATE, width=WIRE_WIDTH, channels=WIRE_CHANNELS,
                                                    audio=pcm[i:i + step]).event())
            await client.write_event(AudioStop().event())
            while (event := await client.read_event()) is not None:
                if Transcript.is_type(event.type):
                    return Transcript.from_event(event).text.strip()
        raise EOFError("server closed before sending a transcript")
