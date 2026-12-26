"""Cut one speaker's continuous 16 kHz audio into utterances: a small hangover VAD segmenter (pure, no I/O)."""

from __future__ import annotations

import array
import logging
import math
from collections.abc import Callable
from typing import Protocol

from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import SilenceHangDetector, StreamingTurnDetector, TurnSignal

log = logging.getLogger(__name__)

FRAME_MS = 30
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
# Kept from before speech was noticed. A model VAD needs 200 to 400 ms to notice a quiet voice, and the first word is lost without them.
LEAD_MS = 450


def _detector_name(obj: object) -> str:
    try:
        name = getattr(obj, "name", None)
    except Exception:  # noqa: BLE001 - diagnostic label must never mask the original error
        name = None
    if isinstance(name, str) and name:
        return name
    try:
        qual = getattr(obj, "__name__", None)
    except Exception:  # noqa: BLE001 - diagnostic label must never mask the original error
        qual = None
    if isinstance(qual, str) and qual:
        return qual
    return type(obj).__name__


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
    utterance ends after ``hang_ms`` of silence or at ``max_s``; speech shorter than ``min_ms`` is dropped.

    Pass ``turn_detector_factory`` to construct one ``StreamingTurnDetector`` per ``Segmenter`` (one per speaker).
    Frames delivered to ``push`` (idle, speech, and trailing silence) are forwarded contiguously in arrival order;
    frames dropped upstream by a playback policy (for example, while a reply plays under ``MuteWhilePlaying``) never
    reach the detector, and redundant ``reset()`` calls with no frames pushed since the previous reset are skipped.
    ``end_of_turn`` is consulted only on trailing-silence frames during an utterance. If the factory or detector
    raises or returns a non-``TurnSignal``, only the exception type name is logged (once) and this ``Segmenter``
    falls back to ``SilenceHangDetector``.
    """

    def __init__(self, vad: VoiceActivity, *, hang_ms: int = 600, min_ms: int = 240, max_s: float = 15.0,
                 lead_ms: int = LEAD_MS,
                 turn_detector_factory: Callable[[], StreamingTurnDetector] | None = None,
                 eot_threshold: float = 0.5) -> None:
        self._vad = vad
        self._hang, self._min = hang_ms // FRAME_MS, max(1, min_ms // FRAME_MS)
        self._max, self._lead = int(max_s * 1000) // FRAME_MS, lead_ms // FRAME_MS
        self._fallback = SilenceHangDetector(hang_ms=self._hang * FRAME_MS)
        self._detector_failed = False
        self._turn_detector: StreamingTurnDetector = self._fallback
        if turn_detector_factory is not None:
            try:
                det = turn_detector_factory()
            except Exception as exc:  # noqa: BLE001 - an opt-in detector must never prevent a speaker from joining
                self._fallback_to_silence(_detector_name(turn_detector_factory), "__init__", exc)
            else:
                self._turn_detector = det
        self._eot_threshold = eot_threshold
        self._carry = b""
        self.end_silence_ms: list[int] = []
        self._finished: list[int] = []
        self._pushed_since_reset = False
        self._reset_state(force_detector_reset=True)

    def _fallback_to_silence(self, name: str, where: str, exc: Exception) -> None:
        if not self._detector_failed:
            self._detector_failed = True
            log.warning(
                "turn detector %s failed in %s (%s); falling back to %s (hang_ms=%d)",
                name,
                where,
                type(exc).__name__,
                self._fallback.name,
                self._fallback.hang_ms,
            )
        self._turn_detector = self._fallback

    def _reset_state(self, *, force_detector_reset: bool = False) -> None:
        self._utt: list[bytes] = []
        self._speech = 0
        self._base = 0
        self._quiet = 0
        self._recent: list[bytes] = []
        if not force_detector_reset and not self._pushed_since_reset:
            return
        self._pushed_since_reset = False
        if self._turn_detector is self._fallback:
            self._fallback.reset()
            return
        det = self._turn_detector
        try:
            det.reset()
        except Exception as exc:  # noqa: BLE001 - an opt-in detector must never kill the speaker's audio loop
            self._fallback_to_silence(_detector_name(det), "reset", exc)
            self._fallback.reset()

    def _push_detector(self, frame: bytes, *, is_speech: bool, silence_ms: int) -> TurnSignal:
        self._pushed_since_reset = True
        if self._turn_detector is self._fallback:
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
        det = self._turn_detector
        try:
            utterance = b"".join(self._utt) if (self._utt and det.needs_utterance) else b""
            sig = det.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms, utterance=utterance)
            if not isinstance(sig, TurnSignal):
                raise TypeError(f"expected TurnSignal, got {type(sig).__name__}")
            return sig
        except Exception as exc:  # noqa: BLE001 - an opt-in detector must never kill the speaker's audio loop
            self._fallback_to_silence(_detector_name(det), "push_frame", exc)
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)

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
            # end_of_turn is ignored on speech frames; push keeps stateful detectors contiguous.
            self._push_detector(f, is_speech=True, silence_ms=0)
        elif self._utt:
            self._utt.append(f)
            self._quiet += 1
            sig = self._push_detector(f, is_speech=False, silence_ms=self._quiet * FRAME_MS)
            if sig.end_of_turn >= self._eot_threshold:
                return self._end()
        else:
            self._recent = (self._recent + [f])[-self._lead:] if self._lead else []
            # end_of_turn is ignored on idle frames; push keeps stateful detectors contiguous.
            self._push_detector(f, is_speech=False, silence_ms=0)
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
