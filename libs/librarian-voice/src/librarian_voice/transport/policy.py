"""Echo and barge-in policy hooks. The default is mute-while-playing: while the reply plays nobody is heard and
nobody can interrupt, so the agent never answers its own voice coming back through a speaker. A transport whose
clients cancel echo can ship a policy that listens while playing and allows barge-in."""

from __future__ import annotations

from typing import Protocol

from librarian_voice.transport.types import Speaker


class PlaybackPolicy(Protocol):
    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        """False: drop this speaker's audio (it is not even segmented)."""
        ...

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        """True: cut the playing reply now (asked only while audio is being listened to). ``speech_ms`` is how much speech
        (audio time) the speaker's current utterance holds; ``played_ms`` how long the reply has been playing."""
        ...


class MuteWhilePlaying:
    ignore_ms = 0

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not playing

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        return False


class BargeIn:
    """Listen while the reply plays and cut it when someone talks over it: at least ``min_speech_ms`` of speech, heard once
    the reply has played ``ignore_ms`` (its start can echo back before a client's echo canceller settles). Only for
    transports whose clients cancel echo (browsers in a call do); a loudspeaker room needs ``MuteWhilePlaying``."""

    def __init__(self, *, min_speech_ms: int = 250, ignore_ms: int = 200) -> None:
        self._min, self._ignore = min_speech_ms, ignore_ms

    @property
    def ignore_ms(self) -> int:
        """Speech heard before the reply has played this long does not count toward a cut."""
        return self._ignore

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return True

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0,
                 played_ms: int = 0) -> bool:
        return playing and speaking and played_ms >= self._ignore and speech_ms >= self._min
