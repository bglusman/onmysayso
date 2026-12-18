"""LiveKit as a voice transport: wraps a room that is ALREADY connected (the caller owns the connection, its end-to-end
encryption options and its disconnect) and presents each remote microphone as a ``SpeakerStream``.

A speaker's identity is ``participant.identity``, which the token (our token service, or a homeserver's JWT service)
set; the display name is never read. Its ceiling comes from the directory, so an unlisted identity is restricted.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from livekit import rtc
from librarian_voice.speakerid.livekit import ParticipantDirectory
from librarian_voice.transport import SAMPLE_RATE, Speaker, SpeakerStream, Transport, ceiling_for

log = logging.getLogger("livekit_agent.transport")
FRAME_MS = 10


class LiveKitTransport(Transport):
    def __init__(self, room: Any, directory: ParticipantDirectory, *, agent_identity: str, playback_rate: int = 24000,
                 audio_stream: Callable[..., Any] = rtc.AudioStream, audio_source: Callable[..., Any] = rtc.AudioSource,
                 make_track: Callable[[str, Any], Any] = lambda n, s: rtc.LocalAudioTrack.create_audio_track(n, s)) -> None:
        self._room, self._directory, self._agent = room, directory, agent_identity
        self._rate, self._audio_stream, self._audio_source, self._make_track = playback_rate, audio_stream, audio_source, make_track
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._open: dict[str, tuple[Any, Any]] = {}  # identity -> (its microphone track, its AudioStream)
        self._source: Any = None
        self._track: Any = None
        self._attached = False
        self._tasks: set[asyncio.Task[None]] = set()

    async def join(self) -> None:
        self._source = self._audio_source(self._rate, 1)
        self._track = self._make_track("librarian", self._source)
        await self._room.local_participant.publish_track(
            self._track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        self._room.on("track_subscribed", self._on_track)
        self._room.on("track_unsubscribed", self._on_gone)
        self._room.on("participant_disconnected", self._on_left)
        self._room.on("disconnected", self._on_disconnected)  # the call is over: end the speaker stream
        self._attached = True
        for p in list(self._room.remote_participants.values()):  # already in the room, already subscribed
            for pub in list(p.track_publications.values()):
                if pub.track is not None:
                    self._on_track(pub.track, pub, p)

    async def leave(self) -> None:
        if self._attached:
            self._attached = False
            for ev, cb in (("track_subscribed", self._on_track), ("track_unsubscribed", self._on_gone),
                           ("participant_disconnected", self._on_left),
                           ("disconnected", self._on_disconnected)):
                self._room.off(ev, cb)
        for ident in list(self._open):
            await self._close(self._open.pop(ident)[1])
        self._new.put_nowait(None)
        if self._source is not None:
            await self._source.aclose()
            self._source = None

    def streams(self) -> AsyncIterator[SpeakerStream]:
        async def gen() -> AsyncIterator[SpeakerStream]:
            while (s := await self._new.get()) is not None:
                yield s
        return gen()

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        src = self._source
        if src is None:
            raise RuntimeError("play before join")
        if sample_rate != self._rate:
            resampler = rtc.AudioResampler(sample_rate, self._rate, num_channels=1)
            frames = resampler.push(rtc.AudioFrame(pcm, sample_rate, 1, len(pcm) // 2)) + resampler.flush()
            pcm = b"".join(bytes(f.data) for f in frames)
        step = self._rate * FRAME_MS // 1000 * 2
        for i in range(0, len(pcm) - len(pcm) % 2, step):
            chunk = pcm[i:i + step]
            await src.capture_frame(rtc.AudioFrame(chunk, self._rate, 1, len(chunk) // 2))

    async def drain(self) -> None:
        if self._source is not None:
            await self._source.wait_for_playout()

    async def stop(self) -> None:
        if self._source is not None:
            self._source.clear_queue()

    # -- room events (called on the event loop) ----------------------------------------------------------------
    def _on_track(self, track: Any, pub: Any, participant: Any) -> None:
        ident = participant.identity
        if not self._is_microphone(track, pub):
            return
        if ident == self._agent:
            return  # our own voice must never come back as a speaker
        if ident in self._open:
            if self._open[ident][0] is track:
                return
            self._spawn(self._close(self._open.pop(ident)[1]))  # a republished microphone replaces the old one
        stream = self._audio_stream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        self._open[ident] = (track, stream)

        async def frames() -> AsyncIterator[bytes]:
            async for ev in stream:
                yield bytes(ev.frame.data)

        self._new.put_nowait(SpeakerStream(Speaker(ident, ceiling_for(ident, self._directory)), frames()))

    @staticmethod
    def _is_microphone(track: Any, pub: Any) -> bool:
        return track.kind == rtc.TrackKind.KIND_AUDIO and pub.source == rtc.TrackSource.SOURCE_MICROPHONE

    def _on_gone(self, track: Any, pub: Any, participant: Any) -> None:
        """Close the stream of THIS microphone track only: a camera or screen share going away, or a late removal of an
        older microphone after a newer one has been subscribed, says nothing about the current stream."""
        ident = participant.identity
        if self._is_microphone(track, pub) and ident in self._open and self._open[ident][0] is track:
            self._spawn(self._close(self._open.pop(ident)[1]))  # forgotten at once: a resubscribe is not mistaken for it

    def _on_left(self, participant: Any) -> None:
        if participant.identity in self._open:
            self._spawn(self._close(self._open.pop(participant.identity)[1]))

    def _on_disconnected(self, *_: Any) -> None:
        self._new.put_nowait(None)

    def _spawn(self, coro: Any) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _close(stream: Any) -> None:
        await stream.aclose()
