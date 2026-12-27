"""Swappable streaming turn-detector interface and offline evaluation helpers.

Apache-2.0 contract providing one per-session streaming interface (``StreamingTurnDetector``)
used by both the live ``Segmenter`` and offline ``evaluate_detector``, so what is measured is
what runs. Permissive defaults (``SilenceHangDetector`` matching the live trailing-silence
hangover rule, Smart Turn v3, VAP) and user-downloaded opt-in detectors plug into the exact
same slot without copying any non-permissive code into this repo.
"""

from __future__ import annotations

import array
import math
import numbers
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from onmysayso_voice.transport.segment import VoiceActivity


def _check_prob(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number in [0, 1], got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be a finite real number in [0, 1], got {value!r}")
    return out


def _check_elapsed_ms(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"elapsed_ms must be a finite non-negative real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"elapsed_ms must be a finite non-negative real number, got {value!r}")
    return out


@dataclass(frozen=True)
class TurnSignal:
    """Turn-taking probabilities for one audio frame.

    ``end_of_turn`` is always required so every candidate can be compared apples-to-apples.
    Optional fields stay ``None`` when a detector does not expose that capability.
    Any non-``bool`` ``numbers.Real`` (for example, ``numpy.float32``) is accepted and stored as ``float``.
    """

    end_of_turn: float
    will_continue: float | None = None
    backchannel: float | None = None
    interrupt: float | None = None
    is_speech: float | None = None
    elapsed_ms: float = 0.0
    undecided: bool = False  # no opinion yet: never counts as "wait", so the silence rule still ends the turn

    def __post_init__(self) -> None:
        object.__setattr__(self, "end_of_turn", _check_prob("end_of_turn", self.end_of_turn))
        object.__setattr__(self, "will_continue", _check_prob("will_continue", self.will_continue))
        object.__setattr__(self, "backchannel", _check_prob("backchannel", self.backchannel))
        object.__setattr__(self, "interrupt", _check_prob("interrupt", self.interrupt))
        object.__setattr__(self, "is_speech", _check_prob("is_speech", self.is_speech))
        object.__setattr__(self, "elapsed_ms", _check_elapsed_ms(self.elapsed_ms))


class StreamingTurnDetector(Protocol):
    """Single per-session streaming interface used by both live ``Segmenter`` and offline eval.

    ``Segmenter`` constructs one detector instance per stream via a factory and calls
    ``push_frame`` in arrival order for every frame handed to ``Segmenter.push``
    (idle, speech, and trailing silence), so stateful models receive contiguous audio including
    lead-in frames. Audio dropped upstream by the playback policy (for example, muted mic frames
    while a reply plays under ``MuteWhilePlaying``) never reaches the detector.

    - ``is_speech`` is the VAD decision for ``frame``.
    - ``silence_ms`` is trailing silence after speech within the current utterance (``0`` while
      idle or on a speech frame).
    - ``utterance`` is populated only when ``needs_utterance`` is ``True`` and an utterance is in
      progress (``b""`` otherwise).
    - ``end_of_turn`` is consulted only on trailing-silence frames during an utterance; values
      returned on idle or speech frames are ignored.
    - ``reset()`` is called at construction, and when an utterance ends, on ``Segmenter.reset()``,
      or on ``Segmenter.flush()`` if any frame was pushed since the previous reset.
    - Detectors may optionally set ``is_slow = True`` (defaults to ``False`` when omitted) so
      ``Segmenter`` scores ``push_frame`` and ``reset`` on a per-speaker daemon worker thread
      instead of blocking the caller's audio loop. When an ``is_slow`` detector falls behind,
      ``Segmenter`` coalesces queued contiguous frames into one ``push_frame`` call
      (``len(frame)`` is a positive multiple of ``FRAME_BYTES``, with ``is_speech``,
      ``silence_ms``, and ``utterance`` taken from the last frame in the step), skipping
      intermediate decisions rather than audio. ``evaluate_detector`` still runs synchronously
      with one ``FRAME_BYTES`` frame per call.
    """

    name: str
    capabilities: frozenset[str]
    needs_utterance: bool

    def reset(self) -> None: ...

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal: ...


class SilenceHangDetector:
    """Default streaming detector matching ``Segmenter``'s exact trailing-silence hangover rule."""

    name = "silence_hang"
    capabilities = frozenset({"end_of_turn", "is_speech"})
    needs_utterance = False

    def __init__(self, *, hang_ms: int = 600) -> None:
        if hang_ms < 0:
            raise ValueError("hang_ms must be non-negative")
        self.hang_ms = hang_ms

    def reset(self) -> None:
        return None

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        if is_speech:
            return TurnSignal(end_of_turn=0.0, is_speech=1.0)
        return TurnSignal(end_of_turn=1.0 if silence_ms >= self.hang_ms else 0.0, is_speech=0.0)


@dataclass(frozen=True)
class TurnExample:
    """One labeled offline evaluation window (16 kHz mono normalized float PCM in ``[-1, 1]``).

    Labels for optional heads may be ``None``.
    """

    id: str
    pcm: tuple[float, ...]
    sample_rate_hz: int
    end_of_turn: bool
    backchannel: bool | None = None
    interrupt: bool | None = None


@dataclass(frozen=True)
class EvalReport:
    """Summary metrics from running a ``StreamingTurnDetector`` through ``Segmenter``."""

    detector: str
    total: int
    eot_accuracy: float
    false_cutoff_rate: float
    missed_eot_rate: float
    p50_ms: float
    p95_ms: float
    max_ms: float = 0.0
    backchannel_accuracy: float | None = None
    interrupt_accuracy: float | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _float_to_pcm16(pcm: Sequence[float]) -> bytes:
    """Convert normalized mono float samples in ``[-1, 1]`` to signed 16-bit LE PCM bytes."""
    samples = array.array("h")
    for x in pcm:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"pcm sample must be a finite float, got {x!r}")
        clamped = max(-1.0, min(1.0, float(x)))
        samples.append(max(-32768, min(32767, round(clamped * 32767.0))))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class _RecordingDetector:
    """Wraps a candidate detector during eval to record signals, decision latency, and errors."""

    def __init__(self, inner: StreamingTurnDetector, *, eot_threshold: float) -> None:
        self._inner = inner
        self._eot_threshold = eot_threshold
        self.name = inner.name
        self.capabilities = inner.capabilities
        self.needs_utterance = inner.needs_utterance
        self.last_signal: TurnSignal | None = None
        self.decision_signal: TurnSignal | None = None
        self.decision_latencies_ms: list[float] = []
        self.had_utt_silence = False
        self.has_internal_pause = False
        self.end_fired = False
        self.speech_after_end = False
        self.ended_after_last_speech = False
        self.error: Exception | None = None

    def reset(self) -> None:
        try:
            self._inner.reset()
        except Exception as exc:
            self.error = exc
            raise

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        started = time.perf_counter()
        try:
            sig = self._inner.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms, utterance=utterance)
            if not isinstance(sig, TurnSignal):
                raise TypeError(f"expected TurnSignal, got {type(sig).__name__}")
        except Exception as exc:
            self.error = exc
            raise
        wall_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self.last_signal = sig
        if is_speech:
            if self.had_utt_silence:
                self.has_internal_pause = True
            if self.end_fired:
                self.speech_after_end = True
            self.ended_after_last_speech = False
        elif silence_ms > 0:
            self.had_utt_silence = True
            self.decision_latencies_ms.append(sig.elapsed_ms if sig.elapsed_ms > 0.0 else wall_ms)
            if sig.end_of_turn >= self._eot_threshold:
                self.end_fired = True
                self.ended_after_last_speech = True
                self.decision_signal = sig
        return sig


def evaluate_detector(
    detector_factory: Callable[[], StreamingTurnDetector],
    examples: Sequence[TurnExample],
    *,
    vad_factory: Callable[[], VoiceActivity] | None = None,
    hang_ms: int = 600,
    min_ms: int = 240,
    max_s: float = 15.0,
    lead_ms: int | None = None,
    eot_threshold: float = 0.5,
    backchannel_threshold: float = 0.5,
    interrupt_threshold: float = 0.5,
) -> EvalReport:
    """Replay ``examples`` through live ``Segmenter`` with a fresh detector instance per example.

    Uses the same framing (``FRAME_BYTES`` at 16 kHz) and ``Segmenter`` turn-ending path as the
    live voice loop, and defaults to ``EnergyVad`` (an RMS threshold VAD). Live satellite apps
    run Silero VAD, so pass the deployment's ``vad_factory`` to match a live app.

    Scoring replays each clip in full:
    - On a negative example (``end_of_turn=False``), any end decision on trailing silence (or
      ``max_s`` emission) counts as a false cutoff, even if ``Segmenter`` discards short speech.
    - On a positive example (``end_of_turn=True``), an end decision followed by more speech counts
      as a false cutoff (premature cut) rather than a correct end-of-turn.
    - Latency (``p50_ms``, ``p95_ms``, ``max_ms``) is measured over trailing-silence frames within
      an utterance, where an end decision can happen.

    Any exception or malformed signal from the candidate detector is re-raised rather than masked
    by the live silence fallback.
    """
    if not examples:
        raise ValueError("examples must not be empty")

    from onmysayso_voice.transport.segment import FRAME_BYTES, LEAD_MS, EnergyVad, Segmenter
    from onmysayso_voice.transport.types import SAMPLE_RATE

    actual_vad_factory = vad_factory if vad_factory is not None else EnergyVad
    actual_lead_ms = LEAD_MS if lead_ms is None else lead_ms

    detector_name = ""
    correct = 0
    false_cutoffs = 0
    cutoff_opportunities = 0
    missed_eots = 0
    actual_eots = 0
    latencies: list[float] = []
    bc_ok = bc_total = 0
    int_ok = int_total = 0

    for ex in examples:
        if ex.sample_rate_hz != SAMPLE_RATE:
            raise ValueError(f"example {ex.id!r}: sample_rate_hz must be {SAMPLE_RATE}, got {ex.sample_rate_hz}")
        pcm_bytes = _float_to_pcm16(ex.pcm)
        recorder = _RecordingDetector(detector_factory(), eot_threshold=eot_threshold)
        if not detector_name:
            detector_name = recorder.name
        seg = Segmenter(
            actual_vad_factory(),
            hang_ms=hang_ms,
            min_ms=min_ms,
            max_s=max_s,
            lead_ms=actual_lead_ms,
            turn_detector_factory=lambda rec=recorder: rec,
            eot_threshold=eot_threshold,
        )
        if recorder.error is not None:
            raise recorder.error

        emitted_end = False
        for offset in range(0, len(pcm_bytes), FRAME_BYTES):
            done = seg.push(pcm_bytes[offset:offset + FRAME_BYTES])
            if recorder.error is not None:
                raise recorder.error
            if done:
                emitted_end = True
                if recorder.decision_signal is None:
                    recorder.decision_signal = recorder.last_signal

        decision_signal = recorder.decision_signal if recorder.decision_signal is not None else recorder.last_signal
        latencies.extend(recorder.decision_latencies_ms)
        if ex.end_of_turn:
            actual_eots += 1
            early_cut = recorder.speech_after_end
            ended_final = recorder.ended_after_last_speech or (emitted_end and not recorder.end_fired)
            if recorder.has_internal_pause:
                cutoff_opportunities += 1
            if early_cut:
                false_cutoffs += 1
            if not ended_final:
                missed_eots += 1
            if ended_final and not early_cut:
                correct += 1
        else:
            cutoff_opportunities += 1
            if recorder.end_fired or emitted_end:
                false_cutoffs += 1
            else:
                correct += 1
        if ex.backchannel is not None and decision_signal is not None and decision_signal.backchannel is not None:
            bc_total += 1
            if (decision_signal.backchannel >= backchannel_threshold) == ex.backchannel:
                bc_ok += 1
        if ex.interrupt is not None and decision_signal is not None and decision_signal.interrupt is not None:
            int_total += 1
            if (decision_signal.interrupt >= interrupt_threshold) == ex.interrupt:
                int_ok += 1

    return EvalReport(
        detector=detector_name,
        total=len(examples),
        eot_accuracy=correct / len(examples),
        false_cutoff_rate=(false_cutoffs / cutoff_opportunities) if cutoff_opportunities else 0.0,
        missed_eot_rate=(missed_eots / actual_eots) if actual_eots else 0.0,
        p50_ms=_percentile(latencies, 0.50),
        p95_ms=_percentile(latencies, 0.95),
        max_ms=max(latencies) if latencies else 0.0,
        backchannel_accuracy=(bc_ok / bc_total) if bc_total else None,
        interrupt_accuracy=(int_ok / int_total) if int_total else None,
    )
