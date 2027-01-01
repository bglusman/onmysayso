"""LiveKit Agents STT plugin for a Wyoming ASR server (Whisper and compatible).

The Wyoming exchange itself is ``onmysayso_client.wyoming_client``. It is not streaming, so wrap it with ``livekit.agents.stt.StreamAdapter`` and a VAD (``WyomingSTT.streaming``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt, utils
from livekit.agents.language import LanguageCode
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from wyoming.client import AsyncTcpClient

from onmysayso_client.wyoming_client import (
    DEFAULT_MAX_HINTS,
    DEFAULT_MAX_HINT_BYTES,
    WIRE_RATE,
    WyomingError,
    WyomingTranscriber,
)
from onmysayso_voice.transport.careful_stt import TranscriptResult

log = logging.getLogger("livekit_agent.stt")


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
                 names: Sequence[str] = (), terms: Sequence[str] = (),
                 max_hints: int = DEFAULT_MAX_HINTS, max_hint_bytes: int = DEFAULT_MAX_HINT_BYTES,
                 client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._language = language
        self._client = WyomingTranscriber(host, port, language=language, timeout=timeout,
                                          names=names, terms=terms, max_hints=max_hints,
                                          max_hint_bytes=max_hint_bytes, client_factory=client_factory)

    def set_hints(self, names: Sequence[str] = (), terms: Sequence[str] = ()) -> None:
        """Replace recognition bias hints (names take priority over terms). Never logged."""
        self._client.set_hints(names, terms)

    @property
    def hints(self) -> tuple[str, ...]:
        """Current recognition bias hints (names then terms). Never logged."""
        return self._client.hints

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

    async def transcribe_with_hints(self, pcm: bytes, language: str | None = None) -> TranscriptResult:
        """16 kHz mono 16-bit PCM -> ``TranscriptResult`` carrying this request's own hint state."""
        try:
            return await self._client.transcribe_with_hints(pcm, language)
        except WyomingError as e:
            raise APIConnectionError(str(e), retryable=e.retryable) from e

    async def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        """16 kHz mono 16-bit PCM -> text, bounded by the timeout. Also the transport core's ``Transcriber``."""
        return (await self.transcribe_with_hints(pcm, language)).text
