from __future__ import annotations

import asyncio
import functools
import inspect
import logging

import numpy as np
import pytest

import onmysayso_voice.turn_detector as td
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport.core import VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, EnergyVad, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE, Speaker
from onmysayso_voice.turn_detector import (
    SilenceHangDetector,
    StreamingTurnDetector,
    TurnExample,
    TurnSignal,
    evaluate_detector,
)

FRAME_SAMPLES = FRAME_BYTES // 2


class _StubVad:
    def __init__(self, flags: list[bool]) -> None:
        self._flags = iter(flags)

    def is_speech(self, frame: bytes) -> bool:
        return next(self._flags, False)


def _float_frames(amp: float, ms: int) -> tuple[float, ...]:
    return (amp,) * (SAMPLE_RATE * ms // 1000)


def _pcm_frame(tag: int) -> bytes:
    return tag.to_bytes(2, "little", signed=True) * FRAME_SAMPLES


def _silence_bytes(ms: int) -> bytes:
    return b"\x00\x00" * (SAMPLE_RATE * ms // 1000)


def _loud_bytes(ms: int, value: int = 8000) -> bytes:
    return value.to_bytes(2, "little", signed=True) * (SAMPLE_RATE * ms // 1000)


def test_single_streaming_interface_only() -> None:
    assert hasattr(td, "StreamingTurnDetector")
    assert not hasattr(td, "TurnDetector")
    assert not hasattr(td, "SilenceVadDetector")
    sig = inspect.signature(Segmenter.__init__)
    assert "turn_detector_factory" in sig.parameters
    assert "turn_detector" not in sig.parameters
    with pytest.raises(TypeError):
        Segmenter(EnergyVad(), turn_detector=SilenceHangDetector())  # type: ignore[call-arg]


def test_turn_signal_validates_probabilities() -> None:
    sig = TurnSignal(end_of_turn=0.8, will_continue=0.2, backchannel=None)
    assert sig.end_of_turn == 0.8 and sig.backchannel is None
    with pytest.raises(ValueError, match="end_of_turn"):
        TurnSignal(end_of_turn=1.2)
    with pytest.raises(ValueError, match="backchannel"):
        TurnSignal(end_of_turn=0.5, backchannel=-0.1)


def test_turn_signal_accepts_numpy_real_types_and_rejects_bool_or_nonfinite() -> None:
    sig = TurnSignal(
        end_of_turn=np.float32(0.9),  # type: ignore[arg-type]
        will_continue=np.float64(0.1),  # type: ignore[arg-type]
        backchannel=np.int64(1),  # type: ignore[arg-type]
        elapsed_ms=np.float32(2.5),  # type: ignore[arg-type]
    )
    assert type(sig.end_of_turn) is float and sig.end_of_turn == pytest.approx(0.9)
    assert type(sig.will_continue) is float and sig.will_continue == pytest.approx(0.1)
    assert type(sig.backchannel) is float and sig.backchannel == 1.0
    assert type(sig.elapsed_ms) is float and sig.elapsed_ms == pytest.approx(2.5)
    for bad in (True, np.bool_(True), float("nan"), float("inf"), np.float32("nan"), np.float32(1.1), np.float32(-0.1)):
        with pytest.raises(ValueError, match="end_of_turn"):
            TurnSignal(end_of_turn=bad)  # type: ignore[arg-type]
    for bad_ms in (True, np.bool_(False), -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="elapsed_ms"):
            TurnSignal(end_of_turn=0.5, elapsed_ms=bad_ms)  # type: ignore[arg-type]


def test_negative_hang_ms_rejected() -> None:
    with pytest.raises(ValueError, match="hang_ms"):
        SilenceHangDetector(hang_ms=-1)
    with pytest.raises(ValueError, match="hang_ms"):
        Segmenter(EnergyVad(), hang_ms=-10)


def test_segmenter_default_matches_silence_hang_detector() -> None:
    speech = _pcm_frame(1)
    silence = _pcm_frame(0)
    # 10 speech frames (300 ms) followed by 20 silence frames (600 ms).
    flags = [True] * 10 + [False] * 20
    pcm = speech * 10 + silence * 20
    for hang_ms in (600, 610, 0):
        expected_sil = (hang_ms // FRAME_MS) * FRAME_MS
        if hang_ms == 0:
            expected_sil = FRAME_MS
        seg_default = Segmenter(_StubVad(flags), hang_ms=hang_ms, min_ms=240, lead_ms=0)
        seg_explicit = Segmenter(
            _StubVad(flags),
            hang_ms=hang_ms,
            min_ms=240,
            lead_ms=0,
            turn_detector_factory=lambda h=hang_ms: SilenceHangDetector(hang_ms=(h // FRAME_MS) * FRAME_MS),
        )
        assert seg_default.push(pcm) == seg_explicit.push(pcm) == [speech * 10]
        assert seg_default.end_silence_ms == seg_explicit.end_silence_ms == [expected_sil]


def test_default_segmenter_preserves_main_behavior() -> None:
    # Lead-in kept, short speech dropped, max_s caps, non-frame-aligned chunking identical.
    audio = _silence_bytes(300) + _loud_bytes(600) + _silence_bytes(900)
    whole = Segmenter(EnergyVad()).push(audio)
    seg_chunked = Segmenter(EnergyVad())
    chunked: list[bytes] = []
    for i in range(0, len(audio), 777):
        chunked.extend(seg_chunked.push(audio[i:i + 777]))
    assert whole == chunked and len(whole) == 1
    assert Segmenter(EnergyVad()).push(_silence_bytes(100) + _loud_bytes(60) + _silence_bytes(900)) == []
    assert len(Segmenter(EnergyVad(), max_s=1.0).push(_loud_bytes(2500))) >= 2


def test_offline_silence_baseline_matches_live_segmenter() -> None:
    click_tail = _float_frames(0.0, 500) + (0.02,) + _float_frames(0.0, 100)
    cases = (
        ("empty", (), False),
        ("all_silent", _float_frames(0.0, 1200), False),
        ("short_speech", _float_frames(0.2, 60) + _float_frames(0.0, 600), False),
        ("trail_270ms", _float_frames(0.2, 300) + _float_frames(0.0, 270), False),
        ("trail_300ms", _float_frames(0.2, 300) + _float_frames(0.0, 300), False),
        ("trail_510ms", _float_frames(0.2, 300) + _float_frames(0.0, 510), False),
        ("trail_600ms", _float_frames(0.2, 300) + _float_frames(0.0, 600), True),
        ("click_in_silence", _float_frames(0.2, 300) + click_tail, True),
    )
    examples = [TurnExample(id=name, pcm=pcm, sample_rate_hz=SAMPLE_RATE, end_of_turn=expected)
                for name, pcm, expected in cases]

    # Live Segmenter agrees with every expected label (including dropping short_speech).
    for name, pcm, expected in cases:
        pcm_bytes = td._float_to_pcm16(pcm)
        live_ended = bool(Segmenter(EnergyVad()).push(pcm_bytes))
        assert live_ended is expected, f"live mismatch on {name}"

    non_short = [ex for ex in examples if ex.id != "short_speech"]
    report = evaluate_detector(SilenceHangDetector, non_short)
    assert report.detector == "silence_hang"
    assert report.total == len(non_short)
    assert report.eot_accuracy == 1.0
    assert report.false_cutoff_rate == 0.0
    assert report.missed_eot_rate == 0.0
    assert report.backchannel_accuracy is None
    assert report.interrupt_accuracy is None

    # Including short_speech: SilenceHangDetector still emits end_of_turn=1.0 at 600 ms,
    # which eval counts as a false cutoff even though Segmenter discards the 60 ms audio.
    full_report = evaluate_detector(SilenceHangDetector, examples)
    assert full_report.total == len(examples)
    assert full_report.eot_accuracy == pytest.approx(7 / 8)
    assert full_report.false_cutoff_rate == pytest.approx(1 / 6)
    assert full_report.missed_eot_rate == 0.0


def test_evaluate_detector_rejects_wrong_sample_rate() -> None:
    examples = (TurnExample(id="bad_sr", pcm=(0.2,) * 100, sample_rate_hz=100, end_of_turn=False),)
    with pytest.raises(ValueError, match="16000"):
        evaluate_detector(SilenceHangDetector, examples)


def test_evaluate_detector_runs_custom_streaming_detector_through_segmenter() -> None:
    class _EarlyEnd:
        name = "early_end"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = True

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return TurnSignal(end_of_turn=1.0 if (not is_speech and silence_ms >= 90 and utterance) else 0.0)

    examples = (
        TurnExample(
            id="hold_60ms",
            pcm=_float_frames(0.2, 300) + _float_frames(0.0, 60),
            sample_rate_hz=SAMPLE_RATE,
            end_of_turn=False,
        ),
        TurnExample(
            id="end_90ms",
            pcm=_float_frames(0.2, 300) + _float_frames(0.0, 90),
            sample_rate_hz=SAMPLE_RATE,
            end_of_turn=True,
        ),
        # end_of_turn on speech/idle frames is ignored by Segmenter, so no turn ends here.
        TurnExample(
            id="silent",
            pcm=_float_frames(0.0, 600),
            sample_rate_hz=SAMPLE_RATE,
            end_of_turn=False,
        ),
    )
    report = evaluate_detector(_EarlyEnd, examples)
    assert report.detector == "early_end"
    assert report.total == 3
    assert report.eot_accuracy == 1.0

    # Matches live Segmenter directly.
    live_seg = Segmenter(EnergyVad(), turn_detector_factory=_EarlyEnd)
    live_out = live_seg.push(_loud_bytes(300) + _silence_bytes(90))
    assert len(live_out) == 1 and live_seg.end_silence_ms == [90]


def test_evaluate_detector_computes_nonzero_error_metrics_heads_and_percentiles() -> None:
    # 5 examples:
    # - 2 actual end_of_turn=True: 1 predicted True (hit), 1 predicted False (miss) -> missed_eot_rate = 0.5
    # - 3 actual end_of_turn=False: 1 predicted True (false cutoff), 2 predicted False -> false_cutoff_rate = 1/3
    # - accuracy = 3/5 = 0.6
    # Backchannel scored on 4 examples: 3 right, 1 wrong -> 0.75
    # Interrupt scored on 3 examples: 1 right, 2 wrong -> 1/3
    class _Scripted:
        name = "scripted"
        capabilities = frozenset({"end_of_turn", "backchannel", "interrupt"})
        needs_utterance = False

        def __init__(self, *, eot_at_ms: int | None, bc: float, intr: float, ms: float) -> None:
            self._eot_at_ms = eot_at_ms
            self._bc = bc
            self._intr = intr
            self._ms = ms

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            eot = 1.0 if (self._eot_at_ms is not None and not is_speech and silence_ms >= self._eot_at_ms) else 0.0
            return TurnSignal(end_of_turn=eot, backchannel=self._bc, interrupt=self._intr, elapsed_ms=self._ms)

    configs = iter([
        (30, 0.9, 0.1, 1.0),   # pred True  (actual True  -> TP), bc pred T (actual T), int pred F (actual F)
        (None, 0.9, 0.9, 2.0), # pred False (actual True  -> FN), bc pred T (actual F), int pred T (actual F)
        (30, 0.1, 0.1, 3.0),   # pred True  (actual False -> FP), bc pred F (actual F), int pred F (actual T)
        (None, 0.1, 0.9, 4.0), # pred False (actual False -> TN), bc pred F (actual F), int omitted
        (None, 0.9, 0.9, 20.0),# pred False (actual False -> TN), bc omitted,           int omitted
    ])
    clip = _float_frames(0.2, 300) + _float_frames(0.0, 60)
    examples = (
        TurnExample(id="e1", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=True, backchannel=True, interrupt=False),
        TurnExample(id="e2", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=True, backchannel=False, interrupt=False),
        TurnExample(id="e3", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=False, backchannel=False, interrupt=True),
        TurnExample(id="e4", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=False, backchannel=False, interrupt=None),
        TurnExample(id="e5", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=False, backchannel=None, interrupt=None),
    )

    def _factory() -> StreamingTurnDetector:
        eot_at_ms, bc, intr, ms = next(configs)
        return _Scripted(eot_at_ms=eot_at_ms, bc=bc, intr=intr, ms=ms)

    report = evaluate_detector(_factory, examples)
    assert report.total == 5
    assert report.eot_accuracy == pytest.approx(0.6)
    assert report.missed_eot_rate == pytest.approx(0.5)
    assert report.false_cutoff_rate == pytest.approx(1 / 3)
    assert report.backchannel_accuracy == pytest.approx(0.75)
    assert report.interrupt_accuracy == pytest.approx(1 / 3)
    assert report.p50_ms < report.p95_ms
    assert report.p95_ms == 20.0
    assert report.max_ms == 20.0


def test_evaluate_detector_handles_single_class_and_captures_turn_end_signal() -> None:
    class _EndEarlyWithHeads:
        name = "heads"
        capabilities = frozenset({"end_of_turn", "backchannel"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            ended = not is_speech and silence_ms >= 30
            return TurnSignal(end_of_turn=1.0 if ended else 0.0, backchannel=0.9 if ended else 0.1)

    # Extra frames follow the 30 ms end point; the decision signal must still be the triggering frame.
    clip = _float_frames(0.2, 300) + _float_frames(0.0, 300)
    all_eot = evaluate_detector(
        _EndEarlyWithHeads,
        (TurnExample(id="only_eot", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=True, backchannel=True),),
    )
    assert all_eot.eot_accuracy == 1.0
    assert all_eot.false_cutoff_rate == 0.0
    assert all_eot.missed_eot_rate == 0.0
    assert all_eot.backchannel_accuracy == 1.0

    all_cont = evaluate_detector(
        SilenceHangDetector,
        (TurnExample(id="only_cont", pcm=_float_frames(0.2, 300), sample_rate_hz=SAMPLE_RATE, end_of_turn=False),),
    )
    assert all_cont.eot_accuracy == 1.0
    assert all_cont.false_cutoff_rate == 0.0
    assert all_cont.missed_eot_rate == 0.0


def test_evaluate_detector_reraises_candidate_errors() -> None:
    class _BoomPush:
        name = "boom_push"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            raise RuntimeError("detector crashed")

    class _BadSignal:
        name = "bad_signal"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return None  # type: ignore[return-value]

    examples = (TurnExample(id="x", pcm=_float_frames(0.2, 300), sample_rate_hz=SAMPLE_RATE, end_of_turn=False),)
    with pytest.raises(RuntimeError, match="detector crashed"):
        evaluate_detector(_BoomPush, examples)
    with pytest.raises(TypeError, match="TurnSignal"):
        evaluate_detector(_BadSignal, examples)

    # F8: reset() raising on the initial call or at utterance end must propagate, never fall back.
    class _BoomInitReset:
        name = "boom_init_reset"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            raise RuntimeError("init reset exploded")

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return TurnSignal(end_of_turn=0.0)

    class _BoomEndReset:
        name = "boom_end_reset"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1
            if self.resets >= 2:
                raise RuntimeError("end reset exploded")

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return TurnSignal(end_of_turn=1.0 if (not is_speech and silence_ms >= 30) else 0.0)

    with pytest.raises(RuntimeError, match="init reset exploded"):
        evaluate_detector(_BoomInitReset, examples)
    end_examples = (
        TurnExample(
            id="end_clip",
            pcm=_float_frames(0.2, 300) + _float_frames(0.0, 90),
            sample_rate_hz=SAMPLE_RATE,
            end_of_turn=True,
        ),
    )
    with pytest.raises(RuntimeError, match="end reset exploded"):
        evaluate_detector(_BoomEndReset, end_examples)


def test_evaluate_detector_counts_short_speech_cutoff_and_internal_pause_cut() -> None:
    class _ImmediateEnd:
        name = "immediate_end"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return TurnSignal(end_of_turn=1.0 if (not is_speech and silence_ms >= 30) else 0.0)

    # F2: negative example where detector ends after 150 ms (< min_ms=240 ms) so live Segmenter drops it.
    short_neg_with_speech = TurnExample(
        id="short_cut_then_speech",
        pcm=_float_frames(0.2, 150) + _float_frames(0.0, 300) + _float_frames(0.2, 600),
        sample_rate_hz=SAMPLE_RATE,
        end_of_turn=False,
    )
    short_neg_only = TurnExample(
        id="short_cut_only",
        pcm=_float_frames(0.2, 150) + _float_frames(0.0, 300),
        sample_rate_hz=SAMPLE_RATE,
        end_of_turn=False,
    )
    f2_report = evaluate_detector(_ImmediateEnd, (short_neg_with_speech, short_neg_only))
    assert f2_report.eot_accuracy == 0.0
    assert f2_report.false_cutoff_rate == 1.0

    # F3: positive example with an internal 90 ms pause; cutting at 30 ms must count as a false cutoff.
    internal_pause_pos = TurnExample(
        id="internal_pause",
        pcm=(
            _float_frames(0.2, 300)
            + _float_frames(0.0, 90)
            + _float_frames(0.2, 900)
            + _float_frames(0.0, 700)
        ),
        sample_rate_hz=SAMPLE_RATE,
        end_of_turn=True,
    )
    f3_eager = evaluate_detector(_ImmediateEnd, (internal_pause_pos,))
    assert f3_eager.eot_accuracy == 0.0
    assert f3_eager.false_cutoff_rate == 1.0
    assert f3_eager.missed_eot_rate == 0.0

    f3_baseline = evaluate_detector(SilenceHangDetector, (internal_pause_pos,))
    assert f3_baseline.eot_accuracy == 1.0
    assert f3_baseline.false_cutoff_rate == 0.0
    assert f3_baseline.missed_eot_rate == 0.0


def test_evaluate_detector_measures_latency_on_decision_frames_and_reports_max() -> None:
    class _GatedSlow:
        name = "gated_slow"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            # Gated model runs only on the 210 ms trailing-silence frame (elapsed_ms=200.0).
            if not is_speech and silence_ms == 210:
                return TurnSignal(end_of_turn=1.0, elapsed_ms=200.0)
            return TurnSignal(end_of_turn=0.0, elapsed_ms=0.001)

    # Plenty of idle and speech frames before the 210 ms pause would dilute p95 toward 0.001 if pooled.
    clip = (
        _float_frames(0.0, 1500)
        + _float_frames(0.2, 1500)
        + _float_frames(0.0, 210)
    )
    report = evaluate_detector(
        _GatedSlow,
        (TurnExample(id="gated", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=True),),
    )
    # 7 trailing-silence frames (30..210 ms); ceil(0.95 * 7) - 1 = 6 -> 200.0 ms.
    assert report.p95_ms == 200.0
    assert report.max_ms == 200.0


def test_eot_threshold_boundary_and_forwarding() -> None:
    def _make_score(score: float) -> type[StreamingTurnDetector]:
        class _ConstScore:
            name = f"const_{score}"
            capabilities = frozenset({"end_of_turn"})
            needs_utterance = False

            def reset(self) -> None:
                return None

            def push_frame(
                self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b""
            ) -> TurnSignal:
                return TurnSignal(end_of_turn=score if (not is_speech and silence_ms >= 90) else 0.0)

        return _ConstScore

    clip = _float_frames(0.2, 300) + _float_frames(0.0, 90)
    pcm = _loud_bytes(300) + _silence_bytes(90)
    ex_end = (TurnExample(id="end", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=True),)
    ex_hold = (TurnExample(id="hold", pcm=clip, sample_rate_hz=SAMPLE_RATE, end_of_turn=False),)

    for score in (0.5, 0.7):
        factory = _make_score(score)
        # Default threshold 0.5: score >= 0.5 ends the turn.
        seg_default = Segmenter(EnergyVad(), turn_detector_factory=factory)
        assert len(seg_default.push(pcm)) == 1 and seg_default.end_silence_ms == [90]
        assert evaluate_detector(factory, ex_end).eot_accuracy == 1.0

        # Raised threshold 0.8: score < 0.8 must not end the turn.
        seg_high = Segmenter(EnergyVad(), turn_detector_factory=factory, eot_threshold=0.8)
        assert seg_high.push(pcm) == []
        assert evaluate_detector(factory, ex_hold, eot_threshold=0.8).eot_accuracy == 1.0
        assert evaluate_detector(factory, ex_end, eot_threshold=0.8).missed_eot_rate == 1.0


def test_streaming_detector_receives_contiguous_frames_exact_sequence_and_resets() -> None:
    class _Recorder:
        name = "recorder"
        capabilities = frozenset({"end_of_turn"})

        def __init__(self, *, needs_utterance: bool, eot_on_idle_or_speech: float = 0.0) -> None:
            self.needs_utterance = needs_utterance
            self._bad_eot = eot_on_idle_or_speech
            self.calls: list[tuple[bool, int, bytes, bytes]] = []
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            self.calls.append((is_speech, silence_ms, frame, utterance))
            if is_speech or silence_ms == 0:
                return TurnSignal(end_of_turn=self._bad_eot)
            return TurnSignal(end_of_turn=1.0 if silence_ms >= 90 else 0.0)

    idle = [_pcm_frame(10 + i) for i in range(5)]
    speech = [_pcm_frame(20 + i) for i in range(3)]
    sil = [_pcm_frame(30 + i) for i in range(3)]
    lead = idle[-3:]  # lead_ms=90 keeps 3 frames

    # 1. needs_utterance=True + adversarial eot=1.0 on idle/speech frames.
    rec = _Recorder(needs_utterance=True, eot_on_idle_or_speech=1.0)
    seg = Segmenter(
        _StubVad([False] * 5 + [True] * 3 + [False] * 3),
        hang_ms=600,
        min_ms=90,
        lead_ms=90,
        turn_detector_factory=lambda: rec,
    )
    assert rec.resets == 1
    out = seg.push(b"".join(idle + speech + sil))
    assert out == [b"".join(lead + speech)]
    assert seg.end_silence_ms == [90]
    assert rec.resets == 2  # reset after utterance ended

    expected_calls: list[tuple[bool, int, bytes, bytes]] = [
        (False, 0, idle[0], b""),
        (False, 0, idle[1], b""),
        (False, 0, idle[2], b""),
        (False, 0, idle[3], b""),
        (False, 0, idle[4], b""),
        (True, 0, speech[0], b"".join(lead + speech[:1])),
        (True, 0, speech[1], b"".join(lead + speech[:2])),
        (True, 0, speech[2], b"".join(lead + speech[:3])),
        (False, 30, sil[0], b"".join(lead + speech + sil[:1])),
        (False, 60, sil[1], b"".join(lead + speech + sil[:2])),
        (False, 90, sil[2], b"".join(lead + speech + sil[:3])),
    ]
    assert rec.calls == expected_calls

    # 2. Mid-utterance reset() and flush() each call detector.reset().
    rec2 = _Recorder(needs_utterance=False)
    seg2 = Segmenter(
        _StubVad([True] * 10),
        hang_ms=600,
        min_ms=90,
        lead_ms=90,
        turn_detector_factory=lambda: rec2,
    )
    assert rec2.resets == 1
    seg2.push(b"".join(speech))
    assert all(utt == b"" for _, _, _, utt in rec2.calls)
    seg2.reset()
    assert rec2.resets == 2
    seg2.push(b"".join(speech))
    assert seg2.flush() == b"".join(speech)
    assert rec2.resets == 3


def test_raising_detector_falls_back_to_silence_logs_once_and_preserves_prior_utterance(caplog) -> None:
    speech = _pcm_frame(1)
    silence = _pcm_frame(0)

    # Complete utterance 1 normally, then raise on utterance 2's 600 ms frame.
    class _PassThenFail:
        name = "pass_then_fail"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.utts_ended = 0
            self.calls_after_fail = 0
            self.failed = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            if self.failed:
                self.calls_after_fail += 1
            if self.utts_ended == 0 and not is_speech and silence_ms >= 90:
                self.utts_ended = 1
                return TurnSignal(end_of_turn=1.0)
            if self.utts_ended == 1 and not is_speech and silence_ms >= 600:
                self.failed = True
                raise RuntimeError("boom on second")
            return TurnSignal(end_of_turn=0.0)

    det = _PassThenFail()
    flags = [True] * 10 + [False] * 3 + [True] * 10 + [False] * 25
    pcm = speech * 10 + silence * 3 + speech * 10 + silence * 25
    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport.segment"):
        seg = Segmenter(_StubVad(flags), hang_ms=600, min_ms=240, lead_ms=0, turn_detector_factory=lambda: det)
        out = seg.push(pcm)
    assert out == [speech * 10, speech * 10]
    assert seg.end_silence_ms == [90, 600]
    assert det.failed and det.calls_after_fail == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "pass_then_fail" in warnings[0] and "push_frame" in warnings[0] and "RuntimeError" in warnings[0]
    assert "boom on second" not in warnings[0]

    # Factory error, reset error, and malformed signal each log once with type name only and fall back cleanly.
    caplog.clear()

    def _broken_factory() -> StreamingTurnDetector:
        raise ValueError("https://example.test/model?token=SENTINELTOKEN")

    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport.segment"):
        seg_fac = Segmenter(_StubVad([True] * 10 + [False] * 20), hang_ms=600, min_ms=240, lead_ms=0,
                            turn_detector_factory=_broken_factory)
        assert seg_fac.push(speech * 10 + silence * 20) == [speech * 10]
    assert len(caplog.records) == 1
    fac_msg = caplog.records[0].getMessage()
    assert "_broken_factory" in fac_msg and "__init__" in fac_msg and "ValueError" in fac_msg
    assert "SENTINELTOKEN" not in fac_msg and "token=" not in fac_msg

    caplog.clear()

    class _BoomReset:
        name = "boom_reset"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.n = 0

        def reset(self) -> None:
            self.n += 1
            if self.n >= 2:
                raise RuntimeError("my bank pin is 4321")

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return TurnSignal(end_of_turn=0.0)

    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport.segment"):
        seg_rst = Segmenter(_StubVad([True] * 11 + [False] * 20), hang_ms=600, min_ms=240, lead_ms=0,
                            turn_detector_factory=_BoomReset)
        seg_rst.push(speech)  # push one frame so reset() is not a no-op
        seg_rst.reset()
        assert seg_rst.push(speech * 10 + silence * 20) == [speech * 10]
    assert len(caplog.records) == 1
    rst_msg = caplog.records[0].getMessage()
    assert "boom_reset" in rst_msg and "reset" in rst_msg and "RuntimeError" in rst_msg
    assert "4321" not in rst_msg and "bank pin" not in rst_msg

    caplog.clear()

    class _BadReturn:
        name = "bad_return"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def reset(self) -> None:
            return None

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            return "oops"  # type: ignore[return-value]

    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport.segment"):
        seg_bad = Segmenter(_StubVad([True] * 10 + [False] * 20), hang_ms=600, min_ms=240, lead_ms=0,
                            turn_detector_factory=_BadReturn)
        assert seg_bad.push(speech * 10 + silence * 20) == [speech * 10]
    assert len(caplog.records) == 1
    assert "bad_return" in caplog.records[0].getMessage() and "TypeError" in caplog.records[0].getMessage()


def test_factory_gives_each_speaker_its_own_detector_instance() -> None:
    created: list[_Tracker] = []

    class _Tracker:
        name = "tracker"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.resets = 0
            self.frames = 0
            created.append(self)

        def reset(self) -> None:
            self.resets += 1

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            self.frames += 1
            return TurnSignal(end_of_turn=1.0 if (not is_speech and silence_ms >= 600) else 0.0)

    speech = _pcm_frame(1)
    silence = _pcm_frame(0)
    seg_a = Segmenter(_StubVad([True] * 5), lead_ms=0, turn_detector_factory=_Tracker)
    seg_b = Segmenter(_StubVad([True] * 5 + [False] * 20), lead_ms=0, turn_detector_factory=_Tracker)
    assert len(created) == 2 and created[0] is not created[1]
    det_a, det_b = created
    assert det_a.resets == 1 and det_b.resets == 1

    seg_a.push(speech * 5)
    seg_b.push(speech * 5 + silence * 20)
    seg_b.reset()
    # B ending and resetting must not touch A.
    assert det_a.frames == 5 and det_a.resets == 1
    assert det_b.frames == 25 and det_b.resets >= 2


def test_voice_core_isolates_detectors_and_survives_raising_detector(caplog) -> None:
    created: list[_CoreDet] = []

    class _CoreDet:
        name = "core_det"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.idx = len(created)
            self.resets = 0
            created.append(self)

        def reset(self) -> None:
            self.resets += 1

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            if self.idx == 0 and not is_speech and silence_ms >= 30:
                raise RuntimeError("speaker 0 detector boom")
            return TurnSignal(end_of_turn=1.0 if (not is_speech and silence_ms >= 600) else 0.0)

    async def _run() -> None:
        t = FakeTransport()
        stt = StubTranscriber("hello there", "hi again")
        brain = StubBrain("hi back")
        core = VoiceCore(
            transcriber=stt,
            synthesizer=StubSynthesizer(),
            brain=brain,
            guard_s=0,
            segmenter_factory=functools.partial(Segmenter, turn_detector_factory=_CoreDet),
        )
        alice = Speaker("acct-alice", Tier.ADULT)
        bob = Speaker("acct-bob", Tier.ADULT)
        task = asyncio.create_task(core.run(t))
        try:
            t.add_speaker(alice)
            t.add_speaker(bob)
            await asyncio.sleep(0.05)
            t.feed(alice.identity, _loud_bytes(360) + _silence_bytes(700))
            for _ in range(40):
                if len(stt.heard) >= 1 and len(t.played) >= 1:
                    break
                await asyncio.sleep(0.05)
            assert len(stt.heard) == 1
            t.feed(bob.identity, _loud_bytes(360) + _silence_bytes(700))
            for _ in range(40):
                if len(stt.heard) >= 2:
                    break
                await asyncio.sleep(0.05)
            assert len(stt.heard) == 2
        finally:
            t.end_speaker(alice.identity)
            t.end_speaker(bob.identity)
            t.close()
            await task

    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport.segment"):
        asyncio.run(asyncio.wait_for(_run(), 5))
    assert len(created) == 2 and created[0] is not created[1]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "core_det" in warnings[0] and "RuntimeError" in warnings[0]
    assert "speaker 0 detector boom" not in warnings[0]


def test_muted_playback_frames_do_not_reset_detector_per_frame() -> None:
    created: list[_MuteTracker] = []

    class _MuteTracker:
        name = "mute_tracker"
        capabilities = frozenset({"end_of_turn"})
        needs_utterance = False

        def __init__(self) -> None:
            self.resets = 0
            self.pushes = 0
            created.append(self)

        def reset(self) -> None:
            self.resets += 1

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
            self.pushes += 1
            return TurnSignal(end_of_turn=0.0)

    async def _run() -> None:
        t = FakeTransport()
        core = VoiceCore(
            transcriber=StubTranscriber("hello"),
            synthesizer=StubSynthesizer(),
            brain=StubBrain("hi"),
            guard_s=5.0,
            segmenter_factory=functools.partial(Segmenter, turn_detector_factory=_MuteTracker),
        )
        alice = Speaker("acct-alice", Tier.ADULT)
        task = asyncio.create_task(core.run(t))
        try:
            t.add_speaker(alice)
            await asyncio.sleep(0.05)
            # Simulate active playback guard window so every incoming frame is muted by policy.
            core._muted_until = asyncio.get_running_loop().time() + 10.0
            for _ in range(20):
                t.feed(alice.identity, _silence_bytes(FRAME_MS))
            await asyncio.sleep(0.1)
        finally:
            t.end_speaker(alice.identity)
            t.close()
            await task

    asyncio.run(asyncio.wait_for(_run(), 5))
    assert len(created) == 1
    assert created[0].pushes == 0
    assert created[0].resets == 1
