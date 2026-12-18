"""LiveKit Agents TTS plugin for a Wyoming TTS server (Chatterbox and compatible).

One Synthesize request per reply; the server streams AudioStart, AudioChunk... and AudioStop, and each chunk is
pushed to the session as it arrives, so first audio follows the first model chunk.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from livekit.agents import APIConnectionError, APIConnectOptions, tts
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.tts import Synthesize, SynthesizeVoice

log = logging.getLogger("livekit_agent.tts")


class WyomingTTS(tts.TTS):
    def __init__(self, host: str, port: int, *, voice: str | None = None, sample_rate: int = 24000, timeout: float = 30.0,
                 client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sample_rate, num_channels=1)
        self._host, self._port, self._voice = host, port, voice
        self._client_factory, self._timeout = client_factory, timeout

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
        voice = SynthesizeVoice(name=self._voice) if self._voice else None
        try:
            async with contextlib.AsyncExitStack() as stack:  # connect and every read are bounded: a stalled host fails
                client = await asyncio.wait_for(stack.enter_async_context(self._client_factory(self._host, self._port)),
                                                self._timeout)
                await client.write_event(Synthesize(text=text, voice=voice).event())
                started = False
                while (event := await asyncio.wait_for(client.read_event(), self._timeout)) is not None:
                    if AudioStart.is_type(event.type):
                        start = AudioStart.from_event(event)
                        if (start.rate, start.channels, start.width) != (self.sample_rate, 1, 2):
                            raise APIConnectionError(
                                f"Wyoming TTS sent {start.rate} Hz/{start.channels} ch/{start.width * 8}-bit; "
                                f"configured {self.sample_rate} Hz mono 16-bit (set [tts] sample_rate)", retryable=False)
                        if on_start is not None:
                            on_start()
                        started = True
                    elif AudioChunk.is_type(event.type) and started:
                        yield AudioChunk.from_event(event).audio
                    elif Error.is_type(event.type):
                        raise APIConnectionError(f"Wyoming TTS error: {Error.from_event(event).text}")
                    elif AudioStop.is_type(event.type):
                        return
        except TimeoutError as e:
            raise APIConnectionError(f"Wyoming TTS {self._host}:{self._port} timed out after {self._timeout:g}s") from e
        except OSError as e:
            raise APIConnectionError(f"Wyoming TTS {self._host}:{self._port} failed: {type(e).__name__}") from e
        raise APIConnectionError("Wyoming TTS closed before AudioStop")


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
