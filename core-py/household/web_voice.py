"""The core's ears and voice for a client that sends sound (the web page's microphone): the Wyoming servers of the ``stt`` and
``tts`` settings, through the same clients and clean-up a satellite uses. Nothing said is kept or logged here.

A satellite hears and speaks by itself and sends the core text, so none of this is in its way.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from typing import Any

from onmysayso_client.settings import SttSettings, TtsSettings
from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.chunking import Clauses
from onmysayso_voice.transport.careful_stt import CarefulTranscriber
from onmysayso_voice.transport.core import plain_speech, spoken_times
from wyoming.client import AsyncTcpClient

log = logging.getLogger("household.web_voice")


class WyomingSpeech:
    def __init__(self, stt: SttSettings | None, tts: TtsSettings | None,
                 *, client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        self._stt, self._tts, self._client_factory = stt, tts, client_factory

    @property
    def hears(self) -> bool:
        return self._stt is not None

    @property
    def stt_host(self) -> str | None:
        """Where the sound goes, for the policy on which recognition hints may go along."""
        return None if self._stt is None else self._stt.endpoint.host

    @property
    def sample_rate(self) -> int | None:
        """Of the sound ``speak`` gives; None when no voice is set up."""
        return None if self._tts is None else self._tts.sample_rate

    async def transcribe(self, pcm: bytes, names: Sequence[str] = (), terms: Sequence[str] = ()) -> str:
        """16 kHz mono 16-bit PCM -> the words, or "" when nothing was said."""
        assert self._stt is not None
        server = WyomingTranscriber(self._stt.endpoint.host, self._stt.endpoint.port, language=self._stt.language,
                                    names=names, terms=terms, client_factory=self._client_factory)
        return await CarefulTranscriber(server).transcribe(pcm)

    async def speak(self, pieces: AsyncIterator[str]) -> AsyncGenerator[bytes]:
        """The reply, as it arrives, as 16-bit mono PCM at ``sample_rate``, clause by clause."""
        assert self._tts is not None
        voice = WyomingSynthesizer(self._tts.endpoint.host, self._tts.endpoint.port, voice=self._tts.voice,
                                   sample_rate=self._tts.sample_rate, client_factory=self._client_factory)
        clauses = Clauses()
        async for piece in pieces:
            for clause in clauses.feed(piece):
                async for chunk in self._say(voice, clause):
                    yield chunk
        for clause in clauses.rest():
            async for chunk in self._say(voice, clause):
                yield chunk

    async def _say(self, voice: WyomingSynthesizer, clause: str) -> AsyncGenerator[bytes]:
        if text := spoken_times(plain_speech(clause)).strip():
            async for chunk in voice.synthesize_pcm(text):
                yield chunk
