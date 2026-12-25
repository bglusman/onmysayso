"""An in-memory transport and stub speech services, for tests of the core and of every adapter's contract."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.transport.types import Speaker, SpeakerStream, Transport


class FakeTransport(Transport):
    """``add_speaker`` registers a speaker whose frames the test feeds with ``feed`` and ends with ``end_speaker``;
    ``close`` ends the call. Queued audio lands in ``played`` as (pcm, rate); ``drain`` takes ``play_seconds``; ``stops`` and ``drains`` count calls."""

    def __init__(self, play_seconds: float = 0.0) -> None:
        self.joined = self.left = False
        self.played: list[tuple[bytes, int]] = []
        self.stops = self.drains = 0
        self._play_seconds = play_seconds
        self.roster_of: list[Speaker | None] | None = None  # everyone in the call (listeners included); None: unknown
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._mics: dict[str, asyncio.Queue[bytes | None]] = {}

    async def join(self) -> None:
        self.joined = True

    async def leave(self) -> None:
        self.left = True

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        while (s := await self._new.get()) is not None:
            yield s

    async def roster(self) -> list[Speaker | None] | None:
        return self.roster_of

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        self.played.append((pcm, sample_rate))

    async def drain(self) -> None:
        self.drains += 1
        if self._play_seconds:  # the reply "takes" this long to be heard
            await asyncio.sleep(self._play_seconds)

    async def stop(self) -> None:
        self.stops += 1

    def add_speaker(self, speaker: Speaker) -> None:
        mic: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._mics[speaker.identity] = mic

        async def frames() -> AsyncIterator[bytes]:
            while (f := await mic.get()) is not None:
                yield f

        self._new.put_nowait(SpeakerStream(speaker, frames()))

    def feed(self, identity: str, pcm: bytes) -> None:
        self._mics[identity].put_nowait(pcm)

    def end_speaker(self, identity: str) -> None:
        self._mics[identity].put_nowait(None)

    def close(self) -> None:
        self._new.put_nowait(None)


class StubTranscriber:
    """Returns the scripted text for each call, in order ('' once the script runs out); records the audio it got."""

    def __init__(self, *texts: str) -> None:
        self.texts, self.heard = list(texts), []

    async def transcribe(self, pcm: bytes) -> str:
        self.heard.append(pcm)
        return self.texts.pop(0) if self.texts else ""


class StubSynthesizer:
    sample_rate = 24_000

    def __init__(self, chunks: int = 1) -> None:
        self.said: list[str] = []
        self._chunks = chunks

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        self.said.append(text)
        for i in range(self._chunks):
            yield bytes([i + 1]) * 8


class StubBrain:
    """Replies ``reply`` and records every (text, history, access) it was asked."""

    def __init__(self, reply: str = "ok") -> None:
        self.reply_text, self.asked = reply, []

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        self.asked.append((text, history, access))
        return self.reply_text
