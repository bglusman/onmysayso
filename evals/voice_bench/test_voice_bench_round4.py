"""Round 4 regression tests for voice-bench measurement rules, 3-run control, and replay_wav --then."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from evals.audio.mix import write_wav_16k
from evals.voice_bench.__main__ import run_case, run_suite
from evals.voice_bench.cases import BenchCase, SpeechSpan, tone_samples
from evals.voice_bench.engine import Abilities, Audio, Clock, Flush, TimesLabel
from evals.voice_bench.measure import (
    CONTROL_SPREAD_MAX_MS,
    Loudspeaker,
    RunContext,
    measure_case,
    played_audio,
    reply_pauses_from_loud_frames,
    same_pauses,
    segments_from_loud_frames,
    speech_segments,
)
from evals.voice_bench.subprocess_engine import SubprocessEngine
from onmysayso_voice.transport.types import SAMPLE_RATE


def _pcm(duration_ms: float, *, amp: float = 0.15, freq_hz: float = 360.0) -> bytes:
    return (tone_samples(duration_ms, freq_hz=freq_hz, amp=amp) * 32767.0).astype("<i2").tobytes()


def _tone_events(start_ms: float, duration_ms: float, *, amp: float = 0.15) -> list[Audio]:
    n_frames = int(round(duration_ms / 20.0))
    frame = _pcm(20.0, amp=amp)
    return [Audio(start_ms + i * 20.0, frame, SAMPLE_RATE) for i in range(n_frames)]


# ------------------------------------------------------------------ 1. Flush cuts, empty-queue flush, silence stop


def test_empty_queue_flush_is_ignored_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    sp = Loudspeaker()
    sp.push(Audio(700.0, _pcm(300.0), SAMPLE_RATE))  # plays 700..1000
    with caplog.at_level(logging.INFO, logger="evals.voice_bench.measure"):
        dropped = sp.flush(1000.0)  # queue is empty at 1000 ms
    assert dropped is False
    assert sp.flush_cuts() == []
    assert any("empty" in r.message.lower() for r in caplog.records)

    # Pushing more audio at 1100 ms and flushing at 1200 ms drops sound -> recorded cut.
    sp.push(Audio(1100.0, _pcm(1000.0), SAMPLE_RATE))
    assert sp.flush(1200.0) is True
    assert sp.flush_cuts() == [1200.0]

    # A flush cut splits even a back-to-back (< 60 ms gap) follow-up answer into a new stretch.
    ev_b2b = [Audio(700.0, _pcm(1000.0), SAMPLE_RATE), Flush(1000.0), Audio(1000.0, _pcm(500.0), SAMPLE_RATE)]
    assert len(speech_segments(ev_b2b)) == 2

    # Empty-queue flush on an interruption without control -> cannot_tell (not treated as a stop).
    case = BenchCase(
        "intr_empty", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=300.0, is_interruption=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    ev = [*_tone_events(700.0, 500.0), Flush(1200.0), *_tone_events(1700.0, 600.0)]
    ctx_no_ctrl = RunContext(interrupt_start_ms=900.0, interrupt_end_ms=1300.0, run_end_ms=5000.0)
    m = measure_case(case, ev, ab, ctx_no_ctrl)
    assert m.samples["interruption_stop_ms"].status == "cannot_tell"
    assert m.samples["missed_interruption"].status == "cannot_tell"


@pytest.mark.parametrize("gap_ms", [500.0, 700.0, 1200.0, 2000.0])
@pytest.mark.parametrize("with_flush", [True, False])
def test_stops_300ms_after_stop_and_answers_quickly(gap_ms: float, with_flush: bool) -> None:
    case = BenchCase(
        "intr_fast", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=200.0, is_interruption=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    t_int = 1000.0
    stop_at = t_int + 300.0  # 1300 ms
    events: list[Any]
    if with_flush:
        events = [Audio(700.0, _pcm(4000.0), SAMPLE_RATE), Flush(stop_at), Audio(stop_at + gap_ms, _pcm(800.0), SAMPLE_RATE)]
        ctx = RunContext(interrupt_start_ms=t_int, interrupt_end_ms=1400.0, run_end_ms=6000.0)
    else:
        events = [*_tone_events(700.0, 600.0), *_tone_events(stop_at + gap_ms, 800.0)]
        ctx = RunContext(
            interrupt_start_ms=t_int, interrupt_end_ms=1400.0, run_end_ms=6000.0,
            control_reply_duration_ms=4000.0, control_pauses=(),
        )
    m = measure_case(case, events, ab, ctx)
    assert m.samples["missed_interruption"].value is False
    assert m.samples["interruption_stop_ms"].status == "ok"
    assert m.samples["interruption_stop_ms"].value == pytest.approx(300.0, abs=1.0)


def test_mmhm_cuts_and_goes_on_1s_later_with_and_without_flush() -> None:
    case = BenchCase(
        "bc_go_on", "backchannel",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=300.0, is_backchannel=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    # With flush dropping queued audio, goes on 1 s later.
    ev_flush = [Audio(700.0, _pcm(4000.0), SAMPLE_RATE), Flush(1300.0), Audio(2300.0, _pcm(800.0), SAMPLE_RATE)]
    ctx_no_ctrl = RunContext(backchannel_start_ms=1000.0, backchannel_end_ms=1300.0, run_end_ms=5000.0)
    m_f = measure_case(case, ev_flush, ab, ctx_no_ctrl)
    assert m_f.samples["stopped_for_backchannel"].value is True
    assert m_f.samples["continued_after_backchannel"].value is True

    # Without flush (continuous control), goes on 1 s later.
    ev_no_flush = [*_tone_events(700.0, 600.0), *_tone_events(2300.0, 800.0)]
    ctx_ctrl = RunContext(
        backchannel_start_ms=1000.0, backchannel_end_ms=1300.0, run_end_ms=5000.0,
        control_reply_duration_ms=4000.0, control_pauses=(),
    )
    m_nf = measure_case(case, ev_no_flush, ab, ctx_ctrl)
    assert m_nf.samples["stopped_for_backchannel"].value is True
    assert m_nf.samples["continued_after_backchannel"].value is True


def test_reply_with_own_pauses_04_and_116s_unstopped_is_missed() -> None:
    case = BenchCase(
        "intr_pauses", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=500.0, is_interruption=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    # 700..1700 (1.0 s), 400 ms pause (1700..2100), 2100..2900 (0.8 s), 1160 ms pause (2900..4060), 4060..4960 (0.9 s).
    ev = [*_tone_events(700.0, 1000.0), *_tone_events(2100.0, 800.0), *_tone_events(4060.0, 900.0)]
    ctx = RunContext(
        interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=8000.0,
        control_reply_duration_ms=4260.0, control_pauses=((1000.0, 1400.0), (2200.0, 3360.0)),
    )
    m = measure_case(case, ev, ab, ctx)
    assert m.samples["missed_interruption"].value is True
    assert m.samples["interruption_stop_ms"].status == "fail"

    # Same reply with mm-hm -> NOT stopped.
    case_bc = BenchCase(
        "bc_pauses", "backchannel",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=500.0, is_backchannel=True)),
        500.0,
    )
    ctx_bc = RunContext(
        backchannel_start_ms=1200.0, backchannel_end_ms=1500.0, run_end_ms=8000.0,
        control_reply_duration_ms=4260.0, control_pauses=((1000.0, 1400.0), (2200.0, 3360.0)),
    )
    m_bc = measure_case(case_bc, ev, ab, ctx_bc)
    assert m_bc.samples["stopped_for_backchannel"].value is False


def test_every_pause_of_a_reply_is_found_whatever_the_fractions_of_a_millisecond() -> None:
    for k in range(40):
        start = 700.0 + k * 0.000137  # rounding such times used to lose the first or the last pause
        loud = [(start, start + 900.0), (start + 1300.0, start + 2300.0), (start + 3300.0 + k * 0.00021, start + 4300.0 + k * 0.00021)]
        reply = segments_from_loud_frames(loud)[0]
        assert [round(a) for a, _ in reply_pauses_from_loud_frames(loud, reply)] == [900, 2300], k


def test_control_pause_at_same_place_gives_cannot_tell_and_silence_boundaries() -> None:
    case = BenchCase(
        "intr_ct", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=500.0, is_interruption=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    # Control has a pause at offset 1000..1400 ms. Engine falls silent there and resumes 300 ms late (offset 1700): a slow pause or a stop?
    ev_same = [*_tone_events(700.0, 1000.0), *_tone_events(2400.0, 1500.0)]
    ctx_pause = RunContext(
        interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=7000.0,
        control_reply_duration_ms=4000.0, control_pauses=((1000.0, 1400.0),),
    )
    m_ct = measure_case(case, ev_same, ab, ctx_pause)
    assert m_ct.samples["interruption_stop_ms"].status == "cannot_tell"
    assert m_ct.samples["missed_interruption"].status == "cannot_tell"

    # Same for mm-hm.
    case_bc = BenchCase(
        "bc_ct", "backchannel",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=500.0, is_backchannel=True)),
        500.0,
    )
    m_bc_ct = measure_case(case_bc, ev_same, ab, ctx_pause._replace(backchannel_start_ms=1200.0, backchannel_end_ms=1500.0))
    assert m_bc_ct.samples["stopped_for_backchannel"].status == "cannot_tell"
    assert m_bc_ct.samples["continued_after_backchannel"].status == "cannot_tell"

    # Silent 800 ms past the end of that pause: it did stop, but when is not known.
    ev_long = [*_tone_events(700.0, 1000.0), *_tone_events(2900.0, 1500.0)]
    m_long = measure_case(case, ev_long, ab, ctx_pause)
    assert m_long.samples["missed_interruption"].value is False
    assert m_long.samples["interruption_stop_ms"].status == "cannot_tell"
    m_bc_long = measure_case(case_bc, ev_long, ab, ctx_pause._replace(backchannel_start_ms=1200.0, backchannel_end_ms=1500.0))
    assert m_bc_long.samples["stopped_for_backchannel"].value is True
    assert m_bc_long.samples["continued_after_backchannel"].value is True

    # Silence duration boundary: 240 ms (< 250) ignored -> missed; 260 ms (>= 250) -> stopped.
    ctx_no_pause = ctx_pause._replace(control_pauses=())
    ev_240 = [*_tone_events(700.0, 800.0), *_tone_events(1740.0, 3000.0)]
    assert measure_case(case, ev_240, ab, ctx_no_pause).samples["missed_interruption"].value is True
    ev_260 = [*_tone_events(700.0, 800.0), *_tone_events(1760.0, 3000.0)]
    m_260 = measure_case(case, ev_260, ab, ctx_no_pause)
    assert m_260.samples["missed_interruption"].value is False
    assert m_260.samples["interruption_stop_ms"].value == pytest.approx(300.0, abs=1.0)

    # Silence window boundary: starts at t_int + 3000 (4200 ms) -> stopped; at t_int + 3020 (4220 ms) -> missed.
    ev_win_ok = [*_tone_events(700.0, 3500.0), *_tone_events(4600.0, 1000.0)]
    assert measure_case(case, ev_win_ok, ab, ctx_no_pause._replace(control_reply_duration_ms=5000.0)).samples["missed_interruption"].value is False
    ev_win_late = [*_tone_events(700.0, 3520.0), *_tone_events(4620.0, 1000.0)]
    assert measure_case(case, ev_win_late, ab, ctx_no_pause._replace(control_reply_duration_ms=5000.0)).samples["missed_interruption"].value is True


# ------------------------------------------------------------------ 2. Short sounds before speech end & breaths before first word


def test_mm_before_speech_end_not_joined_to_answer() -> None:
    case = BenchCase("mm_early", "request", (SpeechSpan("hello world", 1300.0, 200.0),), speech_end_ms=1500.0)
    ab = Abilities(True, True, True, True)
    # "mm" 200 ms at 1000, person ends 1500, answer at 1900.
    ev = [*_tone_events(1000.0, 200.0), *_tone_events(1900.0, 600.0)]
    m = measure_case(case, ev, ab)
    assert m.samples["listening_sound"].value is True
    assert m.samples["cut_in_too_early"].value is False
    assert m.samples["speech_end_to_first_audio_ms"].value == pytest.approx(400.0, abs=1.0)
    assert m.samples["short_sounds"].value == 0


def test_engine_starts_in_pause_gives_way_400ms_and_answers_600ms_after() -> None:
    case = BenchCase("pause_yield", "pause", (SpeechSpan("hello world", 1300.0, 200.0),), speech_end_ms=1500.0, pause_window_ms=(900.0, 1300.0))
    ab = Abilities(True, True, True, True)
    # Starts in pause at 1000, gives way after 400 ms (1400), answers at 2100 (600 ms after 1500).
    ev = [*_tone_events(1000.0, 400.0), *_tone_events(2100.0, 600.0)]
    m = measure_case(case, ev, ab)
    assert m.samples["listening_sound"].value is True
    assert m.samples["cut_in_too_early"].value is False
    assert m.samples["speech_end_to_first_audio_ms"].value == pytest.approx(600.0, abs=1.0)


def test_breath_700ms_before_first_word_gives_1100ms() -> None:
    case = BenchCase("breath_early", "request", (SpeechSpan("hello", 1300.0, 200.0),), speech_end_ms=1500.0)
    ab = Abilities(True, True, True, True)
    # Breath 200 ms at 1900..2100 (400 ms after end), first word at 2600 (700 ms after breath start, 1100 ms after end).
    ev = [*_tone_events(1900.0, 200.0), *_tone_events(2600.0, 600.0)]
    m = measure_case(case, ev, ab)
    assert m.samples["speech_end_to_first_audio_ms"].value == pytest.approx(1100.0, abs=1.0)
    assert m.samples["short_sounds"].value == 1


def test_two_listening_sounds_before_end_apply_600ms_before_joining() -> None:
    case = BenchCase("two_mm", "request", (SpeechSpan("hello world", 1300.0, 200.0),), speech_end_ms=1500.0)
    ab = Abilities(True, True, True, True)
    # Two separate 400 ms sounds before 1500 with a 200 ms gap -> neither is > 600 ms.
    ev = [*_tone_events(400.0, 400.0), *_tone_events(1000.0, 400.0), *_tone_events(1900.0, 600.0)]
    m = measure_case(case, ev, ab)
    assert m.samples["listening_sound"].value is True
    assert m.samples["cut_in_too_early"].value is False
    assert m.samples["speech_end_to_first_audio_ms"].value == pytest.approx(400.0, abs=1.0)

    # After a cut-in (> 600 ms) nobody can hear whether what follows is the answer or the same talk going on.
    ev_cut = [*_tone_events(600.0, 700.0), *_tone_events(1800.0, 500.0)]
    m_cut = measure_case(case, ev_cut, ab)
    assert m_cut.samples["cut_in_too_early"].value is True
    assert m_cut.samples["listening_sound"].value is False
    assert m_cut.samples["speech_end_to_first_audio_ms"].status == "cannot_tell"


# ------------------------------------------------------------------ 3. Three control runs, median, > 1 s spread, no growth for non-interrupt cases


def test_three_control_runs_median_spread_and_no_extra_runs_without_interrupt() -> None:
    def _make_engine(durs: list[float], counter: list[int]) -> Any:
        class SeqEngine:
            name = "seq"
            abilities = Abilities(False, False, False, True)
            times: TimesLabel = "preset"
            realtime = False

            def __init__(self) -> None:
                self._dur = 0.0
                self._clock: Clock | None = None
                self._emit: Any = None
                self._sent = False

            async def start(self, clock: Clock, on_event: Any) -> None:
                self._dur = durs[min(counter[0], len(durs) - 1)]
                counter[0] += 1
                self._clock, self._emit = clock, on_event

            async def feed(self, pcm: bytes) -> None:
                assert self._clock is not None and self._emit is not None
                if not self._sent and self._clock.now_ms() >= 600.0:
                    self._sent = True
                    self._emit(Audio(self._clock.now_ms(), _pcm(self._dur), SAMPLE_RATE))

            async def answer(self, call_id: str, text: str, ok: bool) -> None:
                return None

            async def stop(self) -> None:
                return None

        return SeqEngine()

    # Non-interruption case: run count must stay 1 (0 control runs).
    req_case = BenchCase("req", "request", (SpeechSpan("hi", 400.0, 100.0),), speech_end_ms=500.0, tail_ms=600.0)
    c_req = [0]
    asyncio.run(run_suite((req_case,), lambda s: _make_engine([800.0], c_req), runs=1, silence_stop_ms=200.0))
    assert c_req[0] == 1

    # Interruption case with spread exactly 1000 ms (3000, 3500, 4000) -> 3 control runs + 1 case run = 4 total, median used.
    from evals.voice_bench.__main__ import _measure_control

    intr_case = BenchCase(
        "intr", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=300.0, is_interruption=True)),
        speech_end_ms=500.0, tail_ms=5000.0,
    )
    c_med = [0]
    ctrl_info = asyncio.run(_measure_control(
        intr_case, lambda s: _make_engine([3000.0, 4000.0, 3500.0], c_med),
        noise_tracks=(), seed=0, realtime=False, silence_stop_ms=200.0, max_run_ms=None, keep_open=False,
    ))
    assert c_med[0] == 3
    assert ctrl_info is not None
    assert ctrl_info.duration_ms == pytest.approx(3500.0, abs=1.0)
    assert ctrl_info.spread_ms == pytest.approx(1000.0, abs=1.0)

    c_ok = [0]
    rep_ok = asyncio.run(run_suite(
        (intr_case,), lambda s: _make_engine([3000.0, 4000.0, 3500.0, 600.0], c_ok),
        runs=1, silence_stop_ms=200.0,
    ))
    assert c_ok[0] == 4
    assert rep_ok["per_case"][0]["missed_interruption"]["status"] == "ok"
    assert rep_ok["per_case"][0]["missed_interruption"]["value"] is False

    # Spread > 1000 ms (3000, 3500, 4020) -> cannot_tell for both interruption and mm-hm.
    assert CONTROL_SPREAD_MAX_MS == 1000.0
    c_wide = [0]
    rep_wide = asyncio.run(run_suite(
        (intr_case,), lambda s: _make_engine([3000.0, 4020.0, 3500.0, 600.0], c_wide),
        runs=1, silence_stop_ms=200.0,
    ))
    assert c_wide[0] == 4
    assert rep_wide["per_case"][0]["interruption_stop_ms"]["status"] == "cannot_tell"
    assert rep_wide["per_case"][0]["missed_interruption"]["status"] == "cannot_tell"

    bc_case = BenchCase(
        "bc", "backchannel",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=300.0, is_backchannel=True)),
        speech_end_ms=500.0, tail_ms=5000.0,
    )
    c_bc = [0]
    rep_bc = asyncio.run(run_suite(
        (bc_case,), lambda s: _make_engine([3000.0, 4020.0, 3500.0, 600.0], c_bc),
        runs=1, silence_stop_ms=200.0,
    ))
    assert c_bc[0] == 4
    assert rep_bc["per_case"][0]["stopped_for_backchannel"]["status"] == "cannot_tell"
    assert rep_bc["per_case"][0]["continued_after_backchannel"]["status"] == "cannot_tell"


# ------------------------------------------------------------------ 4. replay_wav.py --then --after-ms


def test_replay_wav_then_speaks_again_after_stop(tmp_path: Path) -> None:
    wav1 = tmp_path / "first.wav"
    wav2 = tmp_path / "second.wav"
    write_wav_16k(wav1, tone_samples(3000.0, freq_hz=360.0, amp=0.15))
    write_wav_16k(wav2, tone_samples(600.0, freq_hz=520.0, amp=0.15))

    case = BenchCase(
        "rp_then", "interruption",
        (SpeechSpan("hi", 300.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=300.0, is_interruption=True)),
        speech_end_ms=400.0, tail_ms=1500.0,
    )
    eng = SubprocessEngine(
        [
            sys.executable, "-m", "evals.voice_bench.replay_wav",
            "--wav", str(wav1), "--delay-ms", "150", "--burst",
            "--flush-on-interrupt", "--then", str(wav2), "--after-ms", "500",
        ],
        ready_timeout_s=10.0,
    )
    events, ctx, meas = asyncio.run(run_case(case, lambda s: eng, realtime=True, silence_stop_ms=400.0, max_run_ms=8000.0))
    assert ctx.invalid_reason is None
    segs = speech_segments(events, up_to_ms=ctx.run_end_ms, split_at_ms=case.speech_end_ms)
    # Flush cut must keep the first reply and the --then reply as two separate stretches!
    assert len(segs) == 2, segs
    gap = segs[1].start_ms - segs[0].end_ms
    assert 400.0 <= gap <= 800.0, f"expected ~500 ms gap before --then reply, got {gap:.1f} ms"
    assert meas.samples["missed_interruption"].value is False
    assert meas.samples["interruption_stop_ms"].status == "ok"


# ------------------------------------------------------------------ Round 5: real voices

def _case_and_ctx(control: list[Audio], *, stop_at_ms: float) -> tuple[BenchCase, RunContext]:
    case = BenchCase("intr", "interruption", (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=500.0, is_interruption=True)), 500.0)
    loud, cuts = played_audio(control)
    reply = segments_from_loud_frames(loud, flush_cuts=cuts)[0]
    return case, RunContext(
        interrupt_start_ms=stop_at_ms, interrupt_end_ms=stop_at_ms + 400.0, run_end_ms=30000.0,
        control_reply_duration_ms=reply.duration_ms, control_pauses=reply_pauses_from_loud_frames(loud, reply, cuts),
    )


def _speech(start_ms: float, *pieces: float) -> list[Audio]:
    """Alternating lengths of sound and silence."""
    out: list[Audio] = []
    for i, ms in enumerate(pieces):
        out += _tone_events(start_ms, ms) if i % 2 == 0 else []
        start_ms += ms
    return out


def test_a_closure_just_before_a_pause_is_not_taken_for_the_pause() -> None:
    reply = _speech(700.0, 1000.0, 140.0, 80.0, 960.0, 1500.0, 700.0, 1500.0)
    case, ctx = _case_and_ctx(reply, stop_at_ms=1500.0)
    assert measure_case(case, reply, Abilities(False, False, False, True), ctx).samples["missed_interruption"].value is True


@pytest.mark.parametrize("answer", [(400.0,), (3000.0, 700.0, 3000.0, 700.0, 3000.0)])
def test_a_stop_in_its_own_pause_and_a_quick_answer_has_no_time(answer: tuple[float, ...]) -> None:
    reply = _speech(700.0, 1000.0, 800.0, 2000.0, 800.0, 2000.0)
    case, ctx = _case_and_ctx(reply, stop_at_ms=1500.0)
    s = measure_case(case, [*_speech(700.0, 1000.0), *_speech(2500.0, *answer)], Abilities(False, False, False, True), ctx).samples
    assert s["missed_interruption"].value is False
    assert s["interruption_stop_ms"].status == "cannot_tell"


def test_a_stop_when_it_was_pausing_already_has_no_time() -> None:
    reply = _speech(700.0, 1000.0, 800.0, 2000.0, 800.0, 2000.0)
    case, ctx = _case_and_ctx(reply, stop_at_ms=2000.0)
    s = measure_case(case, [*_speech(700.0, 1000.0), *_speech(2500.0, 3000.0, 700.0, 3000.0)], Abilities(False, False, False, True), ctx).samples
    assert s["missed_interruption"].value is False
    assert s["interruption_stop_ms"].status == "cannot_tell"


@pytest.mark.parametrize("gap", [100.0, 700.0])
def test_talking_on_over_the_end_of_the_request_is_no_prompt_answer(gap: float) -> None:
    case = BenchCase("q", "request", (SpeechSpan("hello", 1500.0, 0.0),), 1500.0)
    for first in (400.0, 900.0):  # words of 400 ms joined by word gaps are a cut-in as much as one long word
        ev = _speech(700.0, first, 100.0, 400.0, 100.0, 400.0, gap, 2000.0)
        s = measure_case(case, ev, Abilities(False, False, False, True), RunContext(run_end_ms=9000.0)).samples
        assert s["cut_in_too_early"].value is True
        assert s["speech_end_to_first_audio_ms"].status != "ok"


def test_controls_that_pause_in_other_places_are_not_alike() -> None:
    assert same_pauses(((1000.0, 1800.0),), ((1100.0, 1900.0), (3000.0, 3100.0)))
    assert not same_pauses(((1000.0, 1800.0),), ((1300.0, 2100.0),))
    assert not same_pauses((), ((1300.0, 2100.0),))


def test_with_a_flush_the_time_to_stop_is_the_last_sound_heard() -> None:
    reply = _speech(700.0, 2800.0, 500.0, 3000.0)  # a new sentence begins at 4000
    case, ctx = _case_and_ctx(reply, stop_at_ms=3900.0)
    s = measure_case(case, [*reply, Flush(4200.0)], Abilities(False, False, False, True), ctx).samples
    assert s["interruption_stop_ms"].value == pytest.approx(300.0, abs=25.0)
