"""Hands-free mode, pure logic: pre-trigger ring buffer, end-of-turn timer, wake state machine.

Flow per frame (16 kHz, ~32 ms frames):
  IDLE      audio goes to the wake detector and a short in-memory ring buffer only (never stored or sent)
  RECORDING after a wake trigger: ring-buffer pre-roll (holds the wake word) + new audio, until end of turn
  BUSY      STT -> wake confirm -> pipeline -> TTS; the mic is ignored (no barge-in in this mode)
  TAIL      a short echo tail after the assistant stops speaking; the mic is still ignored
The runner (``__main__``) feeds frames and acts on the returned events; no audio or model code lives here.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

SR = 16000


class RingBuffer:
    """Last ``seconds`` of audio, in memory only. ``take()`` drains it (pre-roll for a triggered turn)."""

    def __init__(self, seconds: float, sr: int = SR) -> None:
        if seconds <= 0:
            raise ValueError(f"ring buffer needs a positive length, got {seconds}")
        self.cap = int(seconds * sr)
        self._q: deque[np.ndarray] = deque()
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float32)
        if len(x) >= self.cap:
            self._q.clear()
            self._q.append(x[-self.cap:].copy())
            self._n = self.cap
            return
        self._q.append(x.copy())
        self._n += len(x)
        while self._n > self.cap:
            over = self._n - self.cap
            head = self._q[0]
            if len(head) <= over:
                self._q.popleft()
                self._n -= len(head)
            else:
                self._q[0] = head[over:]
                self._n -= over

    def take(self) -> np.ndarray:
        out = np.concatenate(list(self._q)) if self._q else np.zeros(0, np.float32)
        self.clear()
        return out

    def clear(self) -> None:
        self._q.clear()
        self._n = 0


# Words a sentence rarely ends on: a candidate end of turn after one of these waits longer.
_UNFINISHED = frozenset(["and", "or", "but", "because", "if", "when", "then", "to", "the", "a", "an", "of", "for", "with", "my", "your", "at", "from", "um", "uh", "er", "about", "set", "turn", "what", "is"])
# No sentence ends on these, even when the transcriber puts a full stop after them.
_NEVER_LAST = frozenset(["and", "or", "but", "because", "the", "a", "an", "my", "your", "um", "uh", "er"])
_WORD = re.compile(r"[a-z0-9']+")


def looks_unfinished(text: str) -> bool:
    """Heuristic: the partial transcript ends on a conjunction/article/filler, or a trailing comma/dash."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if t[-1] in ",-–—…" or t.endswith("..."):
        return True
    words = _WORD.findall(t)
    return bool(words) and t[-1] not in "?!" and words[-1] in (_NEVER_LAST if t[-1] == "." else _UNFINISHED)


@dataclass
class EndOfTurn:
    """Trailing-silence end of turn on per-frame VAD decisions.

    ``silence_ms`` of non-speech after some speech ends the turn. If ``extend`` is asked for at the candidate
    point (mid-sentence heuristic), the deadline moves out by ``extra_ms`` once. ``max_s`` caps any turn, and
    ``no_speech_s`` gives up when nobody speaks after the trigger.
    """
    silence_ms: float = 500.0
    extra_ms: float = 700.0
    max_s: float = 15.0
    no_speech_s: float = 4.0
    t: float = 0.0
    speech_s: float = 0.0
    silent_ms: float = 0.0
    extended: bool = False

    def reset(self) -> None:
        self.t = self.speech_s = self.silent_ms = 0.0
        self.extended = False

    @property
    def deadline_ms(self) -> float:
        return self.silence_ms + (self.extra_ms if self.extended else 0.0)

    def feed(self, frame_s: float, is_speech: bool) -> str | None:
        """-> None (keep recording), "candidate" (silence reached; caller may ``extend()``), "end", "timeout"."""
        self.t += frame_s
        if is_speech:
            self.speech_s += frame_s
            self.silent_ms = 0.0
        else:
            self.silent_ms += frame_s * 1000
        if self.t >= self.max_s:
            return "end" if self.speech_s else "timeout"
        if not self.speech_s:
            return "timeout" if self.t >= self.no_speech_s else None
        if self.silent_ms >= self.deadline_ms:
            return "end" if self.extended else "candidate"
        return None

    def extend(self) -> None:
        self.extended = True


@dataclass
class HandsFree:
    """Wake state machine. ``frame()`` returns events: "wake", "turn" (with ``audio``), "dropped"."""
    ring_s: float = 2.0
    tail_ms: float = 300.0
    eot: EndOfTurn = field(default_factory=EndOfTurn)
    state: str = "idle"
    audio: np.ndarray | None = None
    _rec: list[np.ndarray] = field(default_factory=list)
    _tail_left: float = 0.0

    def __post_init__(self) -> None:
        self.ring = RingBuffer(self.ring_s)

    @property
    def listening_for_wake(self) -> bool:
        return self.state == "idle"

    def frame(self, x: np.ndarray, is_speech: bool, woke: bool,
              unfinished: Callable[[np.ndarray], bool] | None = None) -> str | None:
        """One mic frame. ``woke``: the wake detector fired on this frame (only looked at when idle).

        ``unfinished(audio_so_far)`` is asked once, at the first candidate end of turn (mid-sentence heuristic or
        DuplexJev); True waits ``eot.extra_ms`` longer."""
        frame_s = len(x) / SR
        if self.state in ("busy",):
            return None  # assistant is thinking or speaking: mic ignored (echo), never buffered
        if self.state == "tail":
            self._tail_left -= frame_s * 1000
            if self._tail_left <= 0:
                self.state = "idle"
            return None
        if self.state == "idle":
            self.ring.push(x)
            if not woke:
                return None
            self._rec = [self.ring.take()]
            self.eot.reset()
            self.state = "recording"
            return "wake"
        # recording
        self._rec.append(np.asarray(x, np.float32).copy())
        ev = self.eot.feed(frame_s, is_speech)
        if ev == "candidate":
            if unfinished is not None and not self.eot.extended and unfinished(self.recorded()):
                self.eot.extend()
                return None
            ev = "end"
        if ev == "end":
            self.audio = np.concatenate(self._rec)
            self._rec = []
            self.state = "busy"
            return "turn"
        if ev == "timeout":
            self._rec = []
            self.audio = None
            self.state = "idle"
            return "dropped"
        return None

    def recorded(self) -> np.ndarray:
        """Audio recorded so far in this turn (for the mid-sentence check)."""
        return np.concatenate(self._rec) if self._rec else np.zeros(0, np.float32)

    def mute(self) -> None:
        """Something else is speaking (e.g. a timer announcement): drop the ring and restart the echo tail."""
        if self.state in ("idle", "tail"):
            self.done_speaking()

    def done_speaking(self) -> None:
        """The assistant finished its reply: ignore the mic for ``tail_ms`` more, then listen for wake."""
        self.audio = None
        self.ring.clear()  # never let audio from before/while speaking leak into the next turn
        self._tail_left = self.tail_ms
        self.state = "tail" if self.tail_ms > 0 else "idle"
