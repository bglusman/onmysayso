"""The voice-transport boundary: what a call platform (LiveKit, Matrix, Discord, ...) must give the core and take back.

A transport delivers one audio stream per SPEAKER, tagged with an authenticated account or device identity and the
CEILING that account may reach. The identity names a login, not a person: one remote microphone can carry several
people, so the ceiling is only an upper bound that a voice can lower and never raise (``access.py``). The core never
learns anything else about the platform, so an adapter owns joining, encryption keys, resampling and playback.
"""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from onmysayso_voice.speakerid.policy import Tier

SAMPLE_RATE = 16_000  # Hz; frames are mono signed 16-bit little-endian PCM, any length (the core re-slices them)


@dataclass(frozen=True)
class Speaker:
    """``identity``: the platform-authenticated account or device id (never a display name or anything the speaker
    typed). ``ceiling``: the most this account may do. Both are required: there is no default tier."""

    identity: str
    ceiling: Tier

    def __post_init__(self) -> None:
        if not isinstance(self.identity, str) or not self.identity.strip():
            raise ValueError("a speaker needs a non-blank authenticated identity")
        if not isinstance(self.ceiling, Tier):
            raise TypeError(f"a speaker's ceiling must be a Tier, got {self.ceiling!r}")


@dataclass(frozen=True)
class SpeakerStream:
    """One speaker's microphone. ``frames`` ends when the speaker leaves the call."""

    speaker: Speaker
    frames: AsyncIterator[bytes]


@contextlib.asynccontextmanager
async def closing_stream(chunks: AsyncIterator[bytes]) -> AsyncIterator[AsyncIterator[bytes]]:
    """``chunks``, closed on the way out (a cut reply must not keep its connection open), if it is something that closes."""
    try:
        yield chunks
    finally:
        if (aclose := getattr(chunks, "aclose", None)) is not None:
            await aclose()


class KeptHomeLine(str):
    """Words from the household core that stay home (``stays_home``): a voice at home says them where there is one. Any
    other text is an ordinary string and is said by whatever voice the household chose."""


class VoicePermit:
    """Where one reply may be spoken. Anywhere, until a piece comes marked by the household core as staying home; then
    at home for the rest of the reply."""

    def __init__(self, *, stays_home: bool = False, told: set[str] | None = None, who: str = "") -> None:
        """``told``: who has heard in their conversation that it could not be kept at home; ``who``: whose reply this is."""
        self.stays_home = stays_home
        self._told = False
        self._told_before, self._who = told, who

    def note(self, stays_home: bool) -> None:
        self.stays_home = self.stays_home or stays_home

    def claim_notice(self) -> bool:
        """True once per reply, and once in a conversation where ``told`` is kept: for saying that it could not be kept
        at home."""
        told, self._told = self._told, True
        if told or (self._told_before is not None and self._who in self._told_before):
            return False
        if self._told_before is not None:
            self._told_before.add(self._who)
        return True


@dataclass(frozen=True)
class TurnCheck:
    """Per-turn voice check result. ``pcm`` is the audio to transcribe (filtered when ``mixed``)."""

    score: float | None
    mixed: bool
    pcm: bytes


@dataclass(frozen=True)
class StreamSinkAdapter:
    """Plays core-proxied audio streams via a ``SampleSink`` decoded by ``StreamPlayer``."""

    sink: Any  # SampleSink (sample_rate, write, stop)


@dataclass(frozen=True)
class StreamUrlAdapter:
    """Plays core-proxied audio streams by handing a reachable HTTP ``/stream/<token>`` URL to the device."""

    play: Callable[[str, str, str, str, float | None, int | None], None]
    control: Callable[[str, str, int | None], None] | None = None
    bind_state: Callable[[Callable[[str], None] | None], None] | None = None


@dataclass(frozen=True)
class TransportCapabilities:
    """What a transport or device adapter can do; one shared place turns this into ``Hello.capabilities`` and wiring."""

    stream: StreamSinkAdapter | StreamUrlAdapter | None = None
    knows_listeners: bool = False  # ``roster()`` names every account that hears a reply (a call; a room's microphone cannot tell)


class Transport(ABC):
    """A call the core talks in. One reply voice out, one stream per speaker in."""

    def capabilities(self) -> TransportCapabilities:
        """What this transport or device adapter can do (default: basic voice turns only)."""
        return TransportCapabilities()

    def recording_mark(self) -> int:
        """Where this device's own recording of replies is now; 0 when it makes none."""
        return 0

    def forget_recording(self, heard: bytes, reply_mark: int) -> None:
        """Erase from this device's own recording the request ``heard`` and what was played since ``reply_mark``."""
        return None

    def awaiting_command(self) -> bool:
        """The device was told to listen (its button, its wake word) and what is to be said has not been heard to its end. An
        announcement waits for that (``VoiceCore(announce_wait_s=...)``). A call has no such thing of its own."""
        return False

    @abstractmethod
    async def join(self) -> None:
        """Enter the call. Raises if it cannot (the core does not retry)."""

    @abstractmethod
    async def leave(self) -> None:
        """Leave the call and release everything. Idempotent."""

    @abstractmethod
    def streams(self) -> AsyncIterator[SpeakerStream]:
        """Yield a stream for each speaker as they appear; ends when the call is left or over."""

    async def roster(self) -> list[Speaker | None] | None:
        """Everyone in the call besides the agent, whether or not they have a microphone, as the speaker each stands for
        (``None`` for a participant nothing explains). ``None`` when the transport cannot say."""
        return None

    @abstractmethod
    async def play(self, pcm: bytes, sample_rate: int) -> None:
        """Queue these mono 16-bit samples for the call, in order. May wait for room in the transport's buffer, but not for
        the audio to be heard: the core queues a reply chunk by chunk so the output never runs dry between chunks."""

    @abstractmethod
    async def drain(self) -> None:
        """Return when everything queued by ``play`` has been heard, or ``stop`` was called."""

    async def hold(self, on: bool) -> bool:
        """``on``: fall silent at once and keep what has not been heard; ``drain`` then waits. Off: go on from there. ``stop`` ends it
        too. False when the transport cannot do this."""
        return False

    @abstractmethod
    async def stop(self) -> None:
        """Cut whatever is playing now. Safe to call when nothing is playing."""
