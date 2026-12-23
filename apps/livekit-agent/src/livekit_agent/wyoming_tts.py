"""LiveKit Agents TTS plugin for a Wyoming TTS server (Chatterbox and compatible).

One Synthesize request per reply; the server streams AudioStart, AudioChunk... and AudioStop, and each chunk is
pushed to the session as it arrives, so first audio follows the first model chunk.
"""

from __future__ import annotations

import contextlib
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from livekit.agents import APIConnectionError, APIConnectOptions, tts
from wyoming.client import AsyncTcpClient

from librarian_client.wyoming_client import WyomingError, WyomingSynthesizer

log = logging.getLogger("livekit_agent.tts")


class WyomingTTS(tts.TTS):
    def __init__(self, host: str, port: int, *, voice: str | None = None, sample_rate: int = 24000, timeout: float = 30.0,
                 client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sample_rate, num_channels=1)
        self._client = WyomingSynthesizer(host, port, voice=voice, sample_rate=sample_rate, timeout=timeout,
                                          client_factory=client_factory)

    @property
    def model(self) -> str:
        return "wyoming-tts"

    @property
    def provider(self) -> str:
        return "wyoming"

    def synthesize(self, text: str, *, conn_options: APIConnectOptions | None = None) -> _Stream:
        return _Stream(tts=self, input_text=text, conn_options=conn_options or APIConnectOptions())

    async def synthesize_pcm(self, text: str, on_start: Callable[[], None] | None = None) -> AsyncIterator[bytes]:
        """The reply as raw mono 16-bit PCM chunks at ``sample_rate`` as the server streams them. ``on_start`` runs once
        the server's AudioStart has been checked against the configured format. Also the core's ``Synthesizer``."""
        try:
            async with contextlib.aclosing(self._client.synthesize_pcm(text, on_start)) as chunks:
                async for chunk in chunks:  # closed with us: a reply that is cut must not leave its connection open
                    yield chunk
        except WyomingError as e:
            raise APIConnectionError(str(e), retryable=e.retryable) from e


class _Stream(tts.ChunkedStream):
    _tts: WyomingTTS

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        t = self._tts

        def start() -> None:
            output_emitter.initialize(request_id=uuid.uuid4().hex, sample_rate=t.sample_rate, num_channels=1,
                                      mime_type="audio/pcm")

        async for chunk in t.synthesize_pcm(self.input_text, start):
            output_emitter.push(chunk)
        output_emitter.flush()
