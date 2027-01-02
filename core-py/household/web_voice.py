"""The core's ears and voice for a client that sends sound (the web page's microphone): the Wyoming servers of the ``stt`` and
``tts`` settings, through the same clients and clean-up a satellite uses. Nothing said is kept or logged here.

A satellite hears and speaks by itself and sends the core text, so none of this is in its way.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from typing import Any

from onmysayso_client.settings import SttSettings, TtsSettings
from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.chunking import Clauses
from onmysayso_voice.transport.careful_stt import CarefulTranscriber
from onmysayso_voice.transport.core import plain_speech, spoken_times
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info

log = logging.getLogger("household.web_voice")

DESCRIBE_TIMEOUT_S = 3.0  # how long a check waits for a speech server to say what it is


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
    def speaks(self) -> bool:
        return self._tts is not None

    async def report(self) -> tuple[str, str, list[str]]:
        """For a check: whether the web page's microphone is on (``on``, ``text_only``, ``off`` or ``down``), a line saying so,
        and which configured servers do not answer. Each is only asked to describe itself: no sound, no words."""
        named = [(what, s.endpoint, kind) for what, s, kind in
                 (("speech-to-text", self._stt, "asr"), ("text-to-speech", self._tts, "tts")) if s is not None]
        answered = await asyncio.gather(*(self._answers(e.host, e.port, kind) for _, e, kind in named))
        problems = [f"web voice: the {what} server at {e.host}:{e.port} does not answer"
                    for (what, e, _), ok in zip(named, answered, strict=True) if not ok]
        if self._stt is None:
            return "off", "web voice: off (no speech-to-text server is configured)", problems
        if problems:
            return "down", "web voice: on, but not working", problems
        if self._tts is None:
            return "text_only", "web voice: on, replies are text only (no text-to-speech server is configured)", problems
        return "on", "web voice: on, speech-to-text and text-to-speech answer", problems

    async def _answers(self, host: str, port: int, kind: str) -> bool:
        async def ask() -> bool:
            async with self._client_factory(host, port) as client:
                await client.write_event(Describe().event())
                while (event := await client.read_event()) is not None:
                    if Info.is_type(event.type):
                        return bool(getattr(Info.from_event(event), kind))
            return False
        try:
            return await asyncio.wait_for(ask(), DESCRIBE_TIMEOUT_S)
        except (TimeoutError, OSError, EOFError, ValueError, KeyError) as exc:
            log.debug("%s:%d did not describe itself: %s", host, port, type(exc).__name__)
            return False

    async def transcribe(self, pcm: bytes, names: Sequence[str] = (), terms: Sequence[str] = ()) -> str:
        """16 kHz mono 16-bit PCM -> the words, or "" when nothing was said."""
        assert self._stt is not None
        server = WyomingTranscriber(self._stt.endpoint.host, self._stt.endpoint.port, language=self._stt.language,
                                    names=names, terms=terms, client_factory=self._client_factory)
        return await CarefulTranscriber(server).transcribe(pcm)

    async def speak(self, pieces: AsyncIterator[str], *, english: bool = True) -> AsyncGenerator[tuple[int, bytes]]:
        """The reply, as it arrives, clause by clause: 16-bit mono PCM, each chunk with the rate the server says it is at.
        The ``sample_rate`` setting is a satellite's, whose speaker is opened before the server answers; here it is not used. ``english``: as on a satellite, times
        are written out in English words only for a core that answers in English."""
        assert self._tts is not None
        voice = WyomingSynthesizer(self._tts.endpoint.host, self._tts.endpoint.port, voice=self._tts.voice,
                                   sample_rate=self._tts.sample_rate, accept_server_format=True,
                                   client_factory=self._client_factory)
        clauses = Clauses()
        async for piece in pieces:
            for clause in clauses.feed(piece):
                async for chunk in self._say(voice, clause, english=english):
                    yield chunk
        for clause in clauses.rest():
            async for chunk in self._say(voice, clause, english=english):
                yield chunk

    async def _say(self, voice: WyomingSynthesizer, clause: str, *, english: bool) -> AsyncGenerator[tuple[int, bytes]]:
        said = plain_speech(clause)
        if text := (spoken_times(said) if english else said).strip():
            async for chunk in voice.synthesize_pcm(text):
                assert voice.audio_format is not None  # set by the AudioStart that came before any sound
                rate, channels, _width = voice.audio_format
                if channels != 1:
                    raise ValueError("the text-to-speech server sends more than one channel")
                yield rate, chunk
