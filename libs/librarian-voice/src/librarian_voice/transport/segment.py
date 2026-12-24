"""Cut one speaker's continuous 16 kHz audio into utterances: a small hangover VAD segmenter (pure, no I/O)."""

from __future__ import annotations

import array
import math
from typing import Protocol

from librarian_voice.transport.types import SAMPLE_RATE

FRAME_MS = 30
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
# Kept from before speech was noticed. A model VAD needs 200 to 400 ms to notice a quiet voice, and the first word is lost without them.
LEAD_MS = 450


class VoiceActivity(Protocol):
    def is_speech(self, frame: bytes) -> bool:
        """One ``FRAME_MS`` frame."""
        ...


class EnergyVad:
    """RMS above a fixed level. Good enough for tests and quiet rooms; inject a model VAD for noisy ones."""

    def __init__(self, rms: float = 500.0) -> None:
        self.rms = rms

    def is_speech(self, frame: bytes) -> bool:
        s = array.array("h")
        s.frombytes(frame[: len(frame) // 2 * 2])
        return bool(s) and math.sqrt(sum(x * x for x in s) / len(s)) >= self.rms


class Segmenter:
    """Feed arbitrary-sized chunks; ``push`` returns each finished utterance (PCM, leading lead-in included). An
    utterance ends after ``hang_ms`` of silence or at ``max_s``; speech shorter than ``min_ms`` is dropped."""

    def __init__(self, vad: VoiceActivity, *, hang_ms: int = 600, min_ms: int = 240, max_s: float = 15.0,
                 lead_ms: int = LEAD_MS) -> None:
        self._vad = vad
        self._hang, self._min = hang_ms // FRAME_MS, max(1, min_ms // FRAME_MS)
        self._max, self._lead = int(max_s * 1000) // FRAME_MS, lead_ms // FRAME_MS
        self._carry = b""
        self.end_silence_ms: list[int] = []
        self._finished: list[int] = []
        self._reset_state()

    def _reset_state(self) -> None:
        self._utt: list[bytes] = []
        self._speech = 0
        self._base = 0
        self._quiet = 0
        self._recent: list[bytes] = []

    @property
    def speaking(self) -> bool:
        return bool(self._utt)

    @property
    def speech_ms(self) -> int:
        return (self._speech - self._base) * FRAME_MS

    @property
    def finished_speech_ms(self) -> list[int]:
        return list(self._finished)

    def mark(self) -> None:
        self._base = self._speech

    def snapshot(self) -> bytes:
        """The utterance in progress so far (lead-in included), without ending it; empty when none."""
        return b"".join(self._utt)

    def reset(self) -> None:
        self._carry = b""
        self._reset_state()

    def push(self, pcm: bytes) -> list[bytes]:
        self.end_silence_ms = []
        self._finished = []
        data, out = self._carry + pcm, []
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self._carry = data[n:]
        for i in range(0, n, FRAME_BYTES):
            if (u := self._frame(data[i:i + FRAME_BYTES])) is not None:
                out.append(u)
        return out

    def flush(self) -> bytes | None:
        """The utterance in progress when the stream ends (None if too short or none)."""
        u = self._finish()
        self.end_silence_ms = [self._quiet * FRAME_MS] if u is not None else []
        self.reset()
        return u

    def _frame(self, f: bytes) -> bytes | None:
        if self._vad.is_speech(f):
            if not self._utt:
                self._utt = list(self._recent)
            self._utt.append(f)
            self._speech += 1
            self._quiet = 0
        elif self._utt:
            self._utt.append(f)
            self._quiet += 1
            if self._quiet >= self._hang:
                return self._end()
        else:
            self._recent = (self._recent + [f])[-self._lead:] if self._lead else []
        if self._utt and len(self._utt) >= self._max:
            return self._end()
        return None

    def _finish(self) -> bytes | None:
        if self._utt and self._speech >= self._min:
            return b"".join(self._utt[: len(self._utt) - self._quiet])  # trailing silence trimmed
        return None

    def _end(self) -> bytes | None:
        u = self._finish()
        if u is not None:
            self.end_silence_ms.append(self._quiet * FRAME_MS)
            self._finished.append((self._speech - self._base) * FRAME_MS)
        self._reset_state()
        return u
