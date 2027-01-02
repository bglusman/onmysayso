"""What decides whether microphone audio leaves this process's memory. Pure logic: no device, no model, no network.

CLOSED: audio goes to the wake detector and a ring buffer of under two seconds, and nowhere else. Nothing here writes it, and the
voice core never sees it, so it is not transcribed, recorded or sent.
OPEN: after the wake phrase, frames (starting with the phrase itself) go to the voice core. It stays open for a few seconds after a
wake, while a turn is being answered or spoken, and while the core's conversation window is open. When the last of those ends it
closes at once, whoever is talking.
BLOCKED: nothing is heard at all: muted by the owner, or our own voice is playing and cannot be cancelled here. The one exception is
the short tail after our own voice: once the sound itself is over, what comes in is kept, and if someone is talking when the tail
ends, it is treated as heard from where they began (people answer within the tail, and their first word was lost).

The transcript check (``WakeGate``) still runs behind this: an utterance that let the gate open but does not start with the wake
phrase is dropped by the core, and the gate closes again.
"""

from __future__ import annotations

import enum
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS

log = logging.getLogger("local_satellite.gate")

# How far back the wake phrase can have begun when the detector fires (measured on synthetic voices: 1.2 s and 1.6 s at most).
PHRASE_S = {"LIBRARIAN": 1.35, "LIBRARIANS": 1.35}
LONG_PHRASE_S = 1.7
LEAD_S = 0.3  # silence kept before the phrase, so its onset is not clipped
PAUSE_S = 0.09  # a gap this long in the speech check's answer (which itself bridges 0.1 s) is where the phrase began
GRACE_S = 5.0  # after a wake with nothing said yet
QUIET_S = 1.2  # speech this recent keeps the gate open (longer than the core's own end-of-speech wait)
ECHO_S = 0.1  # of the tail after our own voice, once its sound has come back: the room's echo, never kept
HARD_S = 17.0  # speech alone cannot hold it open longer than this: a TV is not a conversation (one utterance is 15 s at most)


def _lead(frames: Sequence[tuple[bytes, bool]], start: int) -> int:
    """Where to begin so that the speech at ``start`` keeps up to ``LEAD_S`` of silence before it, and no earlier speech."""
    first = start
    while first > 0 and (start - first) * FRAME_MS < LEAD_S * 1000 and not frames[first - 1][1]:
        first -= 1
    return first


class WakeSpotter(Protocol):
    heard: str

    def feed(self, x: np.ndarray) -> bool:
        """True on the frame where the wake phrase is recognised (16 kHz float samples)."""
        ...

    def reset(self) -> None: ...


class Block(enum.Enum):
    MUTED = "muted"
    OWN_VOICE = "own_voice"  # this machine's speaker, without echo cancellation


class MicGate:
    def __init__(self, spotter: WakeSpotter | None, is_speech: Callable[[bytes], bool], *, engaged: Callable[[], bool],
                 on_wake: Callable[[], None] = lambda: None, on_close: Callable[[], None] = lambda: None,
                 clock: Callable[[], float] = lambda: time.monotonic()) -> None:  # looked up at each use: tests make up time
        """``spotter`` None: no acoustic wake, the gate stands open (the core's transcript gate decides alone).
        ``engaged``: the core is in a conversation (its window is open, or it listens always)."""
        self._spotter, self._is_speech, self._engaged, self._on_wake, self._on_close, self._clock = (
            spotter, is_speech, engaged, on_wake, on_close, clock
        )
        self._ring: deque[tuple[bytes, bool]] = deque(maxlen=int(max(LONG_PHRASE_S, *PHRASE_S.values()) * 1000) // FRAME_MS)
        self._carry = b""
        self._open = spotter is None
        self._since = self._last_speech = self._grace_until = float("-inf")
        self._turns = 0
        self._speaking = self._held = False
        self._blocks: dict[Block, float] = {}  # reason -> until when (inf: until lifted)
        self._tail_from = float("inf")  # when the echo of our own voice is over, while its tail still blocks
        self._tail: list[tuple[bytes, bool]] = []
        self._dirty = False  # the core may hold half an utterance that must not be joined to what comes next
        self.wakes = 0

    # -- what the core is doing (``VoiceCore`` on_event) ------------------------------------------------------------
    def turn_started(self) -> None:
        self._turns += 1

    def turn_ended(self) -> None:
        self._turns = max(0, self._turns - 1)

    def speech(self, playing: bool) -> None:
        """Our reply started or ended playing."""
        self._speaking = playing

    # -- blocking --------------------------------------------------------------------------------------------------
    def block(self, why: Block, seconds: float = float("inf")) -> None:
        self._blocks[why] = max(self._blocks.get(why, 0.0), self._clock() + seconds)
        self._tail_from = float("inf")
        if why is Block.MUTED:
            self._close()  # after a mute the phrase is needed again
        self._forget()

    def unblock(self, why: Block, tail_s: float = 0.0, *, echo_s: float | None = None) -> None:
        """Lift a block, after ``tail_s`` more (the room's own echo outlives the sound). ``echo_s``: how much of that the sound itself
        still needs to come back; after it, someone who starts to talk is not lost."""
        if tail_s > 0 or why in self._blocks:  # also when its limit has just passed: the tail still counts
            self._blocks[why] = self._clock() + tail_s
            if echo_s is not None:
                self._tail_from = self._clock() + echo_s + ECHO_S

    def blocked(self) -> Block | None:
        now = self._clock()
        self._blocks = {k: t for k, t in self._blocks.items() if t > now}
        return next(iter(self._blocks), None)

    def blocked_by(self, why: Block) -> bool:
        return self._blocks.get(why, 0.0) > self._clock()

    @property
    def is_open(self) -> bool:
        return self._open and self.blocked() is None

    def _forget(self) -> None:
        self._ring.clear()
        self._tail.clear()
        self._carry = b""
        self._dirty = True
        if self._spotter is not None:
            self._spotter.reset()

    def _close(self) -> None:
        if self._spotter is not None and self._open:
            self._open = self._held = False
            self._forget()
            self._on_close()

    def interrupt(self) -> None:
        """The microphone went away: whatever was being said ends here."""
        self._close()
        self._forget()

    def take_dirty(self) -> bool:
        """True once when the audio handed out before now must not run into the audio handed out next."""
        was, self._dirty = self._dirty, False
        return was

    # -- audio -----------------------------------------------------------------------------------------------------
    def push(self, pcm: bytes) -> list[bytes]:
        """16 kHz audio in; the frames the core may hear out."""
        blocked = self.blocked() is not None
        if blocked and (self._clock() < self._tail_from or self.blocked_by(Block.MUTED)):
            return []
        data = self._carry + pcm
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self._carry = data[n:]
        heard = [(f, self._is_speech(f)) for f in (data[i:i + FRAME_BYTES] for i in range(0, n, FRAME_BYTES))]
        if blocked:
            self._tail += heard
            return []
        if self._tail:
            heard, self._tail = self._still_talking(self._tail) + heard, []
        return [f for frame, speech in heard for f in self._frame(frame, speech)]

    @staticmethod
    def _still_talking(tail: list[tuple[bytes, bool]]) -> list[tuple[bytes, bool]]:
        """The tail from the start of the talk that is still going on at its end (with the silence before it); else nothing: an echo
        dies away, a person goes on."""
        if not tail[-1][1]:
            return []
        start = len(tail)
        while start > 0 and tail[start - 1][1]:
            start -= 1
        return tail[_lead(tail, start):]

    def _frame(self, frame: bytes, speech: bool) -> list[bytes]:
        if self._spotter is None:
            self._engaged()  # ends a conversation that has gone on too long without the phrase
            return [frame]
        now = self._clock()
        if self._open and not self._stays_open(now, speech):
            self._close()
        if self._open:
            return [frame]
        if self._engaged() or self._speaking:  # the core opened a conversation itself (a timer is due): no phrase needed
            self._open, self._since = True, now
            return [frame]
        self._ring.append((frame, speech))
        if not self._spotter.feed(np.frombuffer(frame, "<i2").astype(np.float32) / 32768):
            return []
        self.wakes += 1
        self._open, self._since, self._last_speech, self._grace_until = True, now, now, now + GRACE_S
        kept = self._phrase()
        self._ring.clear()
        self._on_wake()
        return kept

    def _phrase(self) -> list[bytes]:
        """The ring from where the phrase began: the start of this stretch of speech, or as far back as the phrase can reach."""
        assert self._spotter is not None
        frames = list(self._ring)[-(int(PHRASE_S.get(self._spotter.heard, LONG_PHRASE_S) * 1000) // FRAME_MS):]
        start, quiet = 0, 0
        for i in range(len(frames) - 1, -1, -1):
            if frames[i][1]:
                start, quiet = i, 0
            elif start:
                quiet += 1
                if quiet * FRAME_MS >= PAUSE_S * 1000:
                    break
        else:  # no pause within reach (or no speech seen at all): the phrase may have begun anywhere in it
            start = 0
        return [f for f, _ in frames[_lead(frames, start):]]

    def _stays_open(self, now: float, speech: bool) -> bool:
        """A wake opens the gate until its first turn; from then on only the core's own state holds it."""
        if self._turns or self._speaking or self._engaged():
            self._held = True
            return True
        if self._held or now - self._since > HARD_S:
            return False
        fresh = now < self._grace_until or now - self._last_speech < QUIET_S
        if speech:
            self._last_speech = now
        return fresh
