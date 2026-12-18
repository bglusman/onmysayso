"""Echo and barge-in policy hooks. The default is mute-while-playing: while the reply plays nobody is heard and
nobody can interrupt, so the agent never answers its own voice coming back through a speaker. A transport whose
clients cancel echo can ship a policy that listens while playing and allows barge-in."""

from __future__ import annotations

from typing import Protocol

from librarian_voice.transport.types import Speaker


class PlaybackPolicy(Protocol):
    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        """False: drop this speaker's audio (it is not even segmented)."""

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool) -> bool:
        """True: cut the playing reply now (asked only while audio is being listened to)."""


class MuteWhilePlaying:
    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not playing

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool) -> bool:
        return False
