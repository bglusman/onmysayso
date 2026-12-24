"""LiveKit as a voice transport: wraps a room that is ALREADY connected (the caller owns the connection, its end-to-end
encryption options and its disconnect) and presents each remote microphone as a ``SpeakerStream``.

A speaker's identity is ``participant.identity``, which the token (our token service, or a homeserver's JWT service)
set; the display name is never read. Its ceiling comes from the directory, so an unlisted identity is restricted.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from livekit import rtc
from librarian_voice.speakerid.livekit import ParticipantDirectory
from librarian_voice.transport import SAMPLE_RATE, Speaker, SpeakerStream, Transport, ceiling_for

Resolve = Callable[[str], Awaitable[Speaker | None]]  # LiveKit identity -> the speaker it stands for (None: not a speaker)


def directory_resolver(directory: ParticipantDirectory) -> Resolve:
    """The LiveKit path: the token's identity IS the account, and the directory gives its ceiling."""
    async def resolve(identity: str) -> Speaker | None:
        return Speaker(identity, ceiling_for(identity, directory))
    return resolve

log = logging.getLogger("livekit_agent.transport")
FRAME_MS = 10
SOURCE_QUEUE_MS = 1000  # how much LiveKit takes in advance (its default)


class LiveKitTransport(Transport):
    def __init__(self, room: Any, resolve: Resolve, *, agent_identity: str, playback_rate: int = 24000,
                 audio_stream: Callable[..., Any] = rtc.AudioStream, audio_source: Callable[..., Any] = rtc.AudioSource,
                 make_track: Callable[[str, Any], Any] = lambda n, s: rtc.LocalAudioTrack.create_audio_track(n, s)) -> None:
        self._room, self._resolve, self._agent = room, resolve, agent_identity
        self._rate, self._audio_stream, self._audio_source, self._make_track = playback_rate, audio_stream, audio_source, make_track
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._open: dict[str, tuple[Any, Any, Speaker | None]] = {}  # identity -> (its microphone track, its AudioStream, who)
        self._source: Any = None
        self._track: Any = None
        self._attached = False
        self._tasks: set[asyncio.Task[None]] = set()
        self._recent = bytearray()  # the last sound handed over, a little more than LiveKit can have queued
        self._unheard = b""  # taken back by ``hold``
        self._sounding = asyncio.Event()
        self._sounding.set()
        self._dropped: dict[str, Any] = {}  # accounts reconcile dropped (left or removed) -> their last microphone track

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

    async def roster(self) -> list[Speaker | None]:
        """Everyone in the room but the agent, with or without a published microphone (None: not explained)."""
        out: list[Speaker | None] = []
        for p in list(self._room.remote_participants.values()):
            if p.identity == self._agent:
                continue
            try:
                out.append(await self._resolve(p.identity))
            except Exception as e:  # noqa: BLE001 - an unresolvable participant counts as not an adult
                log.error("cannot resolve participant: %s", type(e).__name__)
                out.append(None)
        return out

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
        self._unheard = b""
        self._sounding.set()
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
            await self._sounding.wait()
            await self._hand_over(src, pcm[i:i + step])

    async def _hand_over(self, src: Any, chunk: bytes) -> None:
        self._recent += chunk
        del self._recent[:-(2 * self._rate * (SOURCE_QUEUE_MS + 100) // 1000)]
        await src.capture_frame(rtc.AudioFrame(chunk, self._rate, 1, len(chunk) // 2))

    async def drain(self) -> None:
        while (src := self._source) is not None:
            await self._sounding.wait()
            await src.wait_for_playout()  # also returns when ``hold`` takes the queue back
            if self._sounding.is_set():
                return

    async def hold(self, on: bool) -> bool:
        """LiveKit cannot pause: what it has not sent yet is taken back and handed over again."""
        if (src := self._source) is None:
            return False
        if on and self._sounding.is_set():
            self._sounding.clear()
            unheard = min(len(self._recent), 2 * round(src.queued_duration * self._rate))
            self._unheard = bytes(self._recent[len(self._recent) - unheard:])
            src.clear_queue()
        elif not on and not self._sounding.is_set():
            step = self._rate * FRAME_MS // 1000 * 2
            try:
                while self._unheard:  # ``stop`` empties it
                    chunk, self._unheard = self._unheard[:step], self._unheard[step:]
                    await self._hand_over(src, chunk)
            finally:
                self._sounding.set()  # whatever happens: a reply must not wait for ever
        return True

    async def stop(self) -> None:
        self._unheard = b""
        self._recent.clear()
        self._sounding.set()
        if self._source is not None:
            self._source.clear_queue()

    # -- room events (called on the event loop) ----------------------------------------------------------------
    def _on_track(self, track: Any, pub: Any, participant: Any) -> None:
        ident = participant.identity
        if not self._is_microphone(track, pub):
            return
        if ident == self._agent:
            return  # our own voice must never come back as a speaker
        if ident in self._dropped:
            self._dropped[ident] = track  # a removed account is not heard again, not even as an unknown speaker
            return
        if ident in self._open:
            if self._open[ident][0] is track:
                return
            self._spawn(self._close(self._open.pop(ident)[1]))  # a republished microphone replaces the old one
        stream = self._audio_stream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        self._open[ident] = (track, stream, None)
        self._spawn(self._announce(ident, stream))

    async def _announce(self, ident: str, stream: Any) -> None:
        """Resolve who this LiveKit identity is, then hand the core its stream. An unresolvable or non-speaker identity
        is dropped (its stream closed)."""
        try:
            speaker = await self._resolve(ident)
        except Exception as e:  # noqa: BLE001 - a failed lookup must not leave an unlabelled stream open; logged
            log.error("cannot resolve participant: %s", type(e).__name__)
            speaker = None
        entry = self._open.get(ident)
        if speaker is None or entry is None or entry[1] is not stream:
            # not a speaker, or the participant left or republished while the lookup was pending: this stream is stale
            if entry is not None and entry[1] is stream:
                del self._open[ident]
            await self._close(stream)
            return

        async def frames() -> AsyncIterator[bytes]:
            async for ev in stream:
                yield bytes(ev.frame.data)

        self._open[ident] = (entry[0], stream, speaker)
        self._new.put_nowait(SpeakerStream(speaker, frames()))

    async def reconcile(self, now: Callable[[str], Speaker | None]) -> None:
        """Re-check who every open microphone belongs to. ``now(identity)`` is the speaker as of now, or None when nothing
        explains the identity (any longer). An account that was resolved earlier and is explained no more has left: its stream
        is dropped, and it stays dropped (a republished microphone is ignored) until a membership explains it again. One that
        changed (a new ceiling, or an unknown identity that is now explained) is reopened as the new speaker. An identity that
        never was explained stays as it was."""
        for ident, track in list(self._dropped.items()):
            if (back := now(ident)) is not None:
                del self._dropped[ident]
                self._reopen(ident, track, back)
        for ident, (track, stream, was) in list(self._open.items()):
            if was is None:
                continue  # still being announced
            new = now(ident)
            if new is None:
                if was.identity != ident:
                    self._open.pop(ident, None)
                    self._dropped[ident] = track
                    await self._close(stream)
            elif new != was:
                self._open.pop(ident, None)
                await self._close(stream)
                self._reopen(ident, track, new)

    def _reopen(self, ident: str, track: Any, speaker: Speaker) -> None:
        stream = self._audio_stream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        self._open[ident] = (track, stream, None)
        self._spawn(self._announce_known(ident, stream, speaker))

    async def _announce_known(self, ident: str, stream: Any, speaker: Speaker) -> None:
        entry = self._open.get(ident)
        if entry is None or entry[1] is not stream:  # the participant left or republished meanwhile: this stream is stale
            await self._close(stream)
            return
        self._open[ident] = (entry[0], stream, speaker)

        async def frames() -> AsyncIterator[bytes]:
            async for ev in stream:
                yield bytes(ev.frame.data)

        self._new.put_nowait(SpeakerStream(speaker, frames()))

    def _spawn(self, coro: Any) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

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
        self._dropped.pop(participant.identity, None)  # it left the call: nothing of it is left to hold back or reopen
        if participant.identity in self._open:
            self._spawn(self._close(self._open.pop(participant.identity)[1]))

    def _on_disconnected(self, *_: Any) -> None:
        self._new.put_nowait(None)

    @staticmethod
    async def _close(stream: Any) -> None:
        await stream.aclose()
