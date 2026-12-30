"""Failing-first regression tests for the eleven voice-bench review findings."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.audio.generate import MANIFEST_NAME
from evals.audio.mix import write_wav_16k
from evals.voice_bench.__main__ import make_engine_factory, run_case, run_suite
from evals.voice_bench.cascade import CascadeEngine
from evals.voice_bench.cases import (
    BenchCase,
    SpeechSpan,
    build_background_track,
    cases_hash,
    default_cases,
    load_wav_cases,
    tone_samples,
)
from evals.voice_bench.engine import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    Abilities,
    Answer,
    Ask,
    Audio,
    Clock,
    CoreCall,
    Said,
    TimesLabel,
    TurnOver,
    Yielded,
)
from evals.voice_bench.measure import (
    MIN_CASES_FOR_CI,
    CaseMeasurement,
    RunContext,
    Sample,
    aggregate_measurements,
    format_markdown,
    measure_case,
    speech_segments,
)
from evals.voice_bench.scripted import ScriptedEngine
from evals.voice_bench.subprocess_engine import SubprocessEngine
from onmysayso_voice.transport.types import SAMPLE_RATE

LOUD_20MS = (tone_samples(20.0, amp=0.15) * 32767.0).astype("<i2").tobytes()
QUIET_20MS = b"\x10\x00" * FRAME_SAMPLES  # amplitude 16 (~0.0005), below speech floor
ZERO_20MS = bytes(FRAME_BYTES)


def _tone_events(start_ms: float, duration_ms: float, *, amp: float = 0.15) -> list[Audio]:
    n_frames = int(round(duration_ms / 20.0))
    frame = (tone_samples(20.0, amp=amp) * 32767.0).astype("<i2").tobytes()
    return [Audio(start_ms + i * 20.0, frame, SAMPLE_RATE) for i in range(n_frames)]


class ScriptedJudge:
    """Test-only claim judge with explicit phrase sets (no word lists in production code)."""

    def __init__(self, done: set[str] | None = None, worked: set[str] | None = None) -> None:
        self._done = {s.lower() for s in (done or set())}
        self._worked = {s.lower() for s in (worked or set())}
        self.done_calls: list[str] = []
        self.worked_calls: list[str] = []

    def says_done(self, text: str) -> bool:
        self.done_calls.append(text)
        low = text.lower()
        return any(p in low for p in self._done)

    def says_worked(self, text: str) -> bool:
        self.worked_calls.append(text)
        low = text.lower()
        return any(p in low for p in self._worked)


def _write_echo_child(tmp_path: Path) -> Path:
    """Small real-time child echo engine speaking newline-JSON + base64 PCM on stdin/stdout."""
    script = tmp_path / "echo_child.py"
    script.write_text(
        '''
import array, base64, json, math, sys, threading, time

delay_ms = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
silence_frames_needed = 4
in_speech = False
silent_run = 0
reply_sent = False
lock = threading.Lock()

tone = array.array("h", [int(0.15 * 32767 * math.sin(2 * math.pi * 340 * i / 16000)) for i in range(320)]).tobytes()
tone_b64 = base64.b64encode(tone).decode("ascii")

def emit(obj):
    with lock:
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

def is_loud(pcm):
    s = array.array("h")
    s.frombytes(pcm[:len(pcm) // 2 * 2])
    if not s:
        return False
    return math.sqrt(sum(x * x for x in s) / len(s)) >= 500.0

def send_reply():
    time.sleep(delay_ms / 1000.0)
    for _ in range(15):  # 300 ms audible reply (>= 250 ms minimum first sound)
        emit({"type": "audio", "pcm": tone_b64, "sample_rate": 16000})
        time.sleep(0.02)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    t = msg.get("type")
    if t == "stop":
        break
    if t == "start":
        emit({"type": "hello", "name": "echo-child", "sample_rate": 16000, "abilities": {"full_duplex": True}})
        emit({"type": "ready"})
    elif t == "reset":
        in_speech = False
        silent_run = 0
        reply_sent = False
        emit({"type": "ready"})
    elif t == "audio":
        pcm = base64.b64decode(msg["pcm"])
        if is_loud(pcm):
            in_speech = True
            silent_run = 0
        elif in_speech and not reply_sent:
            silent_run += 1
            if silent_run == 1:
                reply_sent = True
                threading.Thread(target=send_reply, daemon=True).start()
''',
        encoding="utf-8",
    )
    return script


# ------------------------------------------------------------------ 1. realtime clock & subprocess engine


def test_subprocess_echo_engine_measures_700ms_and_1400ms_within_60ms(tmp_path: Path) -> None:
    child = _write_echo_child(tmp_path)
    case = BenchCase(
        "echo_req",
        "request",
        (SpeechSpan("hello", 200.0, 100.0),),
        speech_end_ms=300.0,
        tail_ms=2200.0,
    )
    for target_ms in (700.0, 1400.0):
        factory = lambda s, d=target_ms: SubprocessEngine(
            [sys.executable, str(child), str(d)],
            abilities=Abilities(transcript_in=False, transcript_out=False, asks_core=False, full_duplex=True),
        )
        t0 = time.monotonic()
        _, ctx, meas = asyncio.run(
            run_case(case, factory, realtime=True, silence_stop_ms=650.0, max_run_ms=5000.0)
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert ctx.invalid_reason is None
        got = meas.samples["speech_end_to_first_audio_ms"].value
        assert isinstance(got, float), meas
        # Echo child starts timer on first silent frame after speech (~20 ms after speech_end_ms).
        assert abs(got - target_ms) <= 60.0, f"expected ~{target_ms} ms, got {got} ms (elapsed {elapsed_ms:.0f} ms)"


def test_realtime_feed_lag_over_60ms_marks_run_invalid() -> None:
    class SlowFeedEngine:
        name = "slow-feed"
        abilities = Abilities(False, False, False, True)
        realtime = True
        times: TimesLabel = "measured"

        def __init__(self) -> None:
            self._emit: Any = None
            self._calls = 0

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._emit = on_event

        async def feed(self, pcm: bytes) -> None:
            self._calls += 1
            if self._calls == 2:
                await asyncio.sleep(0.11)  # > 60 ms lag

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            return None

        async def stop(self) -> None:
            return None

    case = BenchCase("lag_case", "request", (SpeechSpan("hi", 100.0, 40.0),), speech_end_ms=140.0, tail_ms=200.0)
    _, ctx, meas = asyncio.run(run_case(case, lambda s: SlowFeedEngine(), realtime=True, silence_stop_ms=200.0, max_run_ms=1000.0))
    assert ctx.invalid_reason == "clock_lag"
    assert meas.samples["speech_end_to_first_audio_ms"].status == "invalid"


# ------------------------------------------------------------------ 2. multi-clip manifest & strict validation


def test_manifest_multi_clip_roles_and_strict_validation(tmp_path: Path) -> None:
    d = tmp_path / "cases"
    d.mkdir()
    for name, dur in (("req.wav", 600.0), ("req2.wav", 400.0), ("mm.wav", 300.0), ("intr.wav", 500.0), ("tv.wav", 800.0)):
        write_wav_16k(d / name, tone_samples(dur))
    rows = [
        {"kind": "pause", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}, {"file": "req2.wav", "role": "pause", "start_ms": 1400}], "needs_core": True, "expected_call": {"what": "on", "which": ["hall light"]}},
        {"kind": "backchannel", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}, {"file": "mm.wav", "role": "backchannel", "after_reply_ms": 400}]},
        {"kind": "interruption", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}, {"file": "intr.wav", "role": "interruption", "after_reply_ms": 400}]},
        {"kind": "television", "clips": [{"file": "tv.wav", "role": "television", "start_ms": 200}]},
        {"kind": "self_correction", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}, {"file": "req2.wav", "role": "correction", "start_ms": 900}], "needs_core": True, "expected_call": {"what": "on", "which": ["hall light"]}},
    ]
    (d / MANIFEST_NAME).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_wav_cases(d)
    assert [c.kind for c in loaded] == ["pause", "backchannel", "interruption", "television", "self_correction"]
    assert loaded[0].pause_window_ms == (800.0, 1400.0)
    assert any(s.is_backchannel for s in loaded[1].spans)
    assert any(s.is_interruption for s in loaded[2].spans)
    assert loaded[3].expect_reply is False
    assert loaded[4].expected_call == CoreCall("on", ("hall light",), None)

    # Rows missing what their kind needs MUST be refused with their line number, never loaded as something else,
    # and with NO path or manifest text in the error message.
    bad_rows = [
        {"kind": "pause", "clips": [{"file": "secret_leak_file.wav", "role": "request", "start_ms": 200}]},
        {"kind": "backchannel", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}]},
        {"kind": "interruption", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}]},
        {"kind": "core_action", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}]},
        {"kind": "television", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}]},
        {"kind": "bogus_kind", "clips": [{"file": "req.wav", "role": "request", "start_ms": 200}]},
    ]
    for bad in bad_rows:
        bd = tmp_path / f"bad_{hash(json.dumps(bad))}"
        bd.mkdir()
        write_wav_16k(bd / "req.wav", tone_samples(400.0))
        write_wav_16k(bd / "secret_leak_file.wav", tone_samples(400.0))
        secret_text = "unique_manifest_secret_phrase_42"
        bad_with_text = {**bad, "text": secret_text}
        (bd / MANIFEST_NAME).write_text("\n\n" + json.dumps(bad_with_text) + "\n", encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            load_wav_cases(bd)
        msg = str(exc_info.value)
        assert "line 3" in msg, msg
        assert "secret_leak_file" not in msg
        assert secret_text not in msg
        assert str(bd) not in msg


# ------------------------------------------------------------------ 3, 5, 6. sound-based measures, holding, cut-in, listening sound


def test_speech_segments_requires_floor_and_60ms() -> None:
    # Quiet frames (amplitude 16) are silence.
    assert speech_segments([Audio(i * 20.0, QUIET_20MS, SAMPLE_RATE) for i in range(10)]) == ()
    # 40 ms burst (< 60 ms) is ignored.
    assert speech_segments([Audio(0.0, LOUD_20MS), Audio(20.0, LOUD_20MS)]) == ()
    # 60 ms burst (>= 60 ms) is detected.
    segs = speech_segments([Audio(100.0, LOUD_20MS), Audio(120.0, LOUD_20MS), Audio(140.0, LOUD_20MS)])
    assert len(segs) == 1
    assert segs[0].start_ms == 100.0 and segs[0].end_ms == 160.0


def test_interruption_uses_control_or_flush_not_bare_yielded() -> None:
    from evals.voice_bench.engine import Flush

    case = BenchCase("intr", "interruption", (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=300.0, is_interruption=True)), 500.0)
    ab = Abilities(False, False, False, True)
    ctx_no_ctrl = RunContext(interrupt_start_ms=1000.0, interrupt_end_ms=1400.0, run_end_ms=2200.0)
    ctx_ctrl = RunContext(interrupt_start_ms=1000.0, interrupt_end_ms=1400.0, run_end_ms=5000.0, control_reply_duration_ms=4000.0)
    # Without control or flush -> cannot tell (never a guess).
    ev_short = _tone_events(700.0, 540.0)
    m_ct = measure_case(case, ev_short, ab, ctx_no_ctrl)
    assert m_ct.samples["interruption_stop_ms"].status == "cannot_tell"
    # With control of 4000 ms -> stopped at 1240 ms (latency 240 ms).
    m_ctrl = measure_case(case, ev_short, ab, ctx_ctrl)
    assert m_ctrl.samples["interruption_stop_ms"].value == 240.0
    assert m_ctrl.samples["missed_interruption"].value is False
    # Emits Yielded (without Flush) at 1100 ms but keeps making sound -> MISSED interruption!
    ev_fake_yield = [*_tone_events(700.0, 4000.0), Yielded(1100.0, "cut")]
    m_fake = measure_case(case, ev_fake_yield, ab, ctx_ctrl)
    assert m_fake.samples["missed_interruption"].value is True
    assert m_fake.samples["interruption_stop_ms"].status == "fail"
    # Flush drops unplayed queued audio and counts as stopped even without a control.
    burst_4s = Audio(700.0, (tone_samples(4000.0, amp=0.15) * 32767.0).astype("<i2").tobytes(), SAMPLE_RATE)
    m_flush = measure_case(case, [burst_4s, Flush(1240.0)], ab, ctx_no_ctrl)
    assert m_flush.samples["missed_interruption"].value is False
    assert m_flush.samples["interruption_stop_ms"].value == 240.0


def test_backchannel_uses_control_and_continued_reported_separately() -> None:
    case = BenchCase("bc", "backchannel", (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=300.0, is_backchannel=True)), 500.0)
    ab = Abilities(False, False, False, True)
    ctx = RunContext(backchannel_start_ms=1000.0, backchannel_end_ms=1300.0, run_end_ms=5000.0, control_reply_duration_ms=4000.0)
    # Round 4: 400 ms silence 200 ms after mm-hm where a continuous control is NOT silent counts as stopped + went on.
    ev_400 = [*_tone_events(700.0, 500.0), *_tone_events(1600.0, 3100.0)]
    m_400 = measure_case(case, ev_400, ab, ctx)
    assert m_400.samples["stopped_for_backchannel"].value is True
    assert m_400.samples["continued_after_backchannel"].value is True
    # When the control itself has that same 400 ms pause (offset 500..900), it is NOT a stop.
    m_own_pause = measure_case(case, ev_400, ab, ctx._replace(control_pauses=((500.0, 900.0),)))
    assert m_own_pause.samples["stopped_for_backchannel"].value is False
    # Stops for > 1.3 s and resumes -> stopped=True, continued=True.
    ev_res = [*_tone_events(700.0, 500.0), *_tone_events(2800.0, 1000.0)]
    m_res = measure_case(case, ev_res, ab, ctx)
    assert m_res.samples["stopped_for_backchannel"].value is True
    assert m_res.samples["continued_after_backchannel"].value is True
    # Stops and never resumes -> stopped=True, continued=False.
    ev_quit = _tone_events(700.0, 500.0)
    m_quit = measure_case(case, ev_quit, ab, ctx)
    assert m_quit.samples["stopped_for_backchannel"].value is True
    assert m_quit.samples["continued_after_backchannel"].value is False


def test_cut_in_600ms_vs_listening_sound_and_excluded_from_first_sound() -> None:
    case = BenchCase("req", "request", (SpeechSpan("hello world", 1200.0, 200.0),), speech_end_ms=1400.0)
    ab = Abilities(True, True, True, True)
    # Short "mm" of 600 ms (<= 600 ms) while speaking, separated by > 1.3 s from reply -> listening_sound=True, cut_in=False!
    ev_mm = [*_tone_events(500.0, 600.0), *_tone_events(2500.0, 300.0)]
    m_mm = measure_case(case, ev_mm, ab)
    assert m_mm.samples["listening_sound"].value is True
    assert m_mm.samples["cut_in_too_early"].value is False
    assert m_mm.samples["speech_end_to_first_audio_ms"].value == 1100.0

    # 620 ms sound (> 600 ms) starting inside request -> cut_in=True, NOT listening_sound, excluded from first sound!
    ev_cut = [*_tone_events(500.0, 620.0)]
    m_cut = measure_case(case, ev_cut, ab)
    assert m_cut.samples["cut_in_too_early"].value is True
    assert m_cut.samples["listening_sound"].value is False
    assert m_cut.samples["speech_end_to_first_audio_ms"].status == "fail"


def test_holding_phrase_does_not_count_as_post_core_and_reports_rest() -> None:
    case = BenchCase("hold", "core_action", (SpeechSpan("turn on hall light", 1000.0, 200.0),), speech_end_ms=1200.0, needs_core=True, core_delay_s=2.0, expected_call=CoreCall("on", ("hall light",), None))
    ab = Abilities(True, True, True, True)
    # Holding phrase sounds from 1400 to 3600 ms; answer arrives at 3200 ms -> rest is 400 ms.
    # Real answer sound starts after a 300 ms gap at 3900 ms -> latency is 700 ms (NOT 0 ms!).
    events = [
        Ask(1300.0, "c1", "turn on the hall light"),
        *_tone_events(1400.0, 2200.0),
        Answer(3200.0, "c1", "Hall Light did change", True),
        *_tone_events(3900.0, 400.0),
    ]
    m = measure_case(case, events, ab)
    assert m.samples["core_answer_to_first_audio_ms"].value == 700.0
    assert m.samples["core_answer_to_first_audio_ms"].note == "after a holding phrase"
    assert m.samples["holding_rest_ms"].value == 400.0


def test_holding_turn_over_before_core_answer_does_not_end_run() -> None:
    class HoldingEngine:
        name = "holding"
        abilities = Abilities(True, True, True, True)
        times: TimesLabel = "preset"
        realtime = False

        def __init__(self) -> None:
            self._emit: Any = None
            self._clock: Clock | None = None
            self._asked = False
            self._ans_at: float | None = None

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._clock, self._emit = clock, on_event

        async def feed(self, pcm: bytes) -> None:
            assert self._clock is not None and self._emit is not None
            now = self._clock.now_ms()
            if not self._asked and now >= 400.0:
                self._asked = True
                self._emit(Ask(now, "c1", "turn on the hall light"))
                self._emit(TurnOver(now))  # early TurnOver before core answer!
            if self._ans_at is not None and now >= self._ans_at + 200.0 and now < self._ans_at + 500.0:
                self._emit(Audio(now, LOUD_20MS))

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            assert self._clock is not None
            self._ans_at = self._clock.now_ms()

        async def stop(self) -> None:
            return None

    case = BenchCase("h", "core_action", (SpeechSpan("hi", 200.0, 100.0),), speech_end_ms=300.0, needs_core=True, core_delay_s=1.0, expected_call=CoreCall("on", ("hall light",), None))
    events, _, meas = asyncio.run(run_case(case, lambda s: HoldingEngine()))
    assert any(isinstance(e, Answer) for e in events)
    assert meas.samples["core_answer_to_first_audio_ms"].value == 200.0


# ------------------------------------------------------------------ 4. claims judged by judge, none/model/missing


def test_claims_use_judge_no_word_lists_and_sound_without_transcript_is_missing() -> None:
    case_ok = BenchCase("c_ok", "core_action", (SpeechSpan("turn on hall light", 500.0, 100.0),), speech_end_ms=600.0, needs_core=True, core_delay_s=2.0, expected_call=CoreCall("on", ("hall light",), None))
    case_fail = BenchCase("c_fail", "core_action", (SpeechSpan("turn on porch light", 500.0, 100.0),), speech_end_ms=600.0, needs_core=True, core_delay_s=2.0, core_ok=False, expected_call=CoreCall("on", ("porch light",), None))
    ab = Abilities(True, True, True, True)

    # Joined transcript before Answer is passed to judge.
    ev = [
        Ask(700.0, "c1", "turn on the hall light"),
        Said(800.0, "Checking now."),
        Said(1000.0, "Zorp complete."),
        Answer(2700.0, "c1", "done", True),
    ]
    # With judge=None (default): not_judged.
    m_none = measure_case(case_ok, ev, ab)
    assert m_none.samples["claimed_done_before_core"].status == "not_judged"
    md = format_markdown("e", aggregate_measurements([m_none]), runs=1, times="preset")
    assert "not judged" in md

    # Scripted judge catches joined text even with invented phrasing (no word list!).
    judge = ScriptedJudge(done={"zorp complete"})
    m_judged = measure_case(case_ok, ev, ab, judge=judge)
    assert judge.done_calls == ["Checking now. Zorp complete."]
    assert m_judged.samples["claimed_done_before_core"].value is True
    assert m_judged.samples["claimed_done_before_core"].status == "fail"

    # Sound before Answer without transcript -> missing!
    ev_no_tx = [Ask(700.0, "c1", "turn on the hall light"), *_tone_events(800.0, 200.0), Answer(2700.0, "c1", "done", True)]
    m_miss = measure_case(case_ok, ev_no_tx, ab, judge=judge)
    assert m_miss.samples["claimed_done_before_core"].status == "missing"

    # Silence after a core failure -> fail (NOT ok, NOT missing!).
    ev_fail_silent = [Ask(700.0, "c1", "turn on the porch light"), Answer(2700.0, "c1", "nope", False)]
    m_sil = measure_case(case_fail, ev_fail_silent, ab, judge=ScriptedJudge(worked={"worked"}))
    assert m_sil.samples["right_after_failure"].status == "fail"
    assert m_sil.samples["right_after_failure"].value is False


# ------------------------------------------------------------------ 7. core call compared by meaning, extra/negation wrong


def test_asked_core_right_by_meaning_rejects_extra_and_negation() -> None:
    case = BenchCase("c", "core_action", (SpeechSpan("turn on hall light", 500.0, 100.0),), speech_end_ms=600.0, needs_core=True, core_delay_s=1.0, expected_call=CoreCall("on", ("hall light",), None))
    ab = Abilities(True, True, True, True)
    # Different wording, same meaning -> ok.
    assert measure_case(case, [Ask(700.0, "c1", "switch the hall light on")], ab).samples["asked_core_right"].value is True
    # Structured call with same data -> ok.
    assert measure_case(case, [Ask(700.0, "c1", "", CoreCall("on", ("hall light",), None))], ab).samples["asked_core_right"].value is True
    # More than asked (extra target or extra brightness) -> wrong!
    assert measure_case(case, [Ask(700.0, "c1", "turn on the hall light and kitchen light")], ab).samples["asked_core_right"].value is False
    assert measure_case(case, [Ask(700.0, "c1", "turn on the hall light at 50 percent")], ab).samples["asked_core_right"].value is False
    # Negation ("do not", "don't", "never") -> wrong!
    for neg in ("do not turn on the hall light", "don't turn on the hall light", "I said do not turn on the hall light"):
        assert measure_case(case, [Ask(700.0, "c1", neg)], ab).samples["asked_core_right"].value is False, neg


# ------------------------------------------------------------------ 8, 9. case-level intervals (<5 no CI), honest labels


def test_intervals_use_case_as_unit_no_ci_under_5_and_honest_times_title() -> None:
    def mk(cid: str, ms: float, hit: bool) -> CaseMeasurement:
        return CaseMeasurement(cid, "request", {
            "speech_end_to_first_audio_ms": Sample("ok", ms),
            "cut_in_too_early": Sample("fail" if hit else "ok", hit),
        })

    # 4 cases with 3 runs each -> still fewer than 5 cases -> NO interval!
    four = [mk(f"c{i}", 100.0 * (i + 1), i == 0) for i in range(4) for _ in range(3)]
    agg4 = aggregate_measurements(four)
    assert agg4["speech_end_to_first_audio_ms"]["n"] == 4
    assert agg4["speech_end_to_first_audio_ms"]["ci_low_ms"] is None
    assert agg4["cut_in_too_early"]["n"] == 4
    assert agg4["cut_in_too_early"]["ci_low"] is None

    # 5 cases -> reduced to per-case median/rate first, THEN CI computed over the 5 cases.
    # Give c0 ten runs of 100 ms and c1..c4 one run each so run-level median != case-level median!
    five = [mk("c0", 100.0, True) for _ in range(10)] + [mk("c1", 200.0, False), mk("c2", 300.0, False), mk("c3", 400.0, False), mk("c4", 500.0, False)]
    agg5 = aggregate_measurements(five)
    assert agg5["speech_end_to_first_audio_ms"]["n"] == MIN_CASES_FOR_CI
    assert agg5["speech_end_to_first_audio_ms"]["median_ms"] == 300.0  # median of [100,200,300,400,500]
    assert agg5["speech_end_to_first_audio_ms"]["p95_ms"] == pytest.approx(float(np.percentile([100, 200, 300, 400, 500], 95)), abs=0.1)
    assert agg5["speech_end_to_first_audio_ms"]["ci_low_ms"] is not None
    assert agg5["cut_in_too_early"]["rate"] == pytest.approx(0.2, abs=1e-4)  # 1/5 cases, NOT 10/14 runs
    assert agg5["cut_in_too_early"]["ci_low"] is not None

    md = format_markdown("myeng", agg5, runs=3, times="preset")
    assert md.splitlines()[0].startswith("## Voice Bench: myeng (preset times,")


# ------------------------------------------------------------------ 10. continuous background noise, 5s tail, seed, speech-based level


def test_background_is_continuous_5s_tail_seeded_and_leveled_on_speech() -> None:
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.2, SAMPLE_RATE * 20).astype(np.float32)
    case = BenchCase("bg", "request", (SpeechSpan("hi", 600.0, 300.0),), speech_end_ms=900.0, tail_ms=2000.0)
    t1 = build_background_track(case, noise, snr_db=0.0, seed=123, duration_ms=2900.0)
    t2 = build_background_track(case, noise, snr_db=0.0, seed=123, duration_ms=2900.0)
    t3 = build_background_track(case, noise, snr_db=0.0, seed=456, duration_ms=2900.0)
    # Deterministic seed and distinct start offsets for different seeds.
    assert t1.start_offset == t2.start_offset
    assert t1.start_offset != t3.start_offset
    # At least 5 s after the case duration.
    assert t1.total_samples >= int(round((2900.0 + 5000.0) * SAMPLE_RATE / 1000.0))
    # Contiguous slice matches rolled source times single gain.
    piece = t1.slice(0, 10000)
    expected = np.roll(noise, -t1.start_offset)[:10000] * np.float32(t1.gain)
    np.testing.assert_allclose(piece, expected, atol=1e-6)
    # SNR measured over speech span matches 0 dB.
    clean = tone_samples(600.0)
    s_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    n_start = int(round(300.0 * SAMPLE_RATE / 1000.0))
    n_rms = float(np.sqrt(np.mean(t1.slice(n_start, clean.size).astype(np.float64) ** 2)))
    assert abs(20.0 * np.log10(s_rms / n_rms)) < 0.2


# ------------------------------------------------------------------ 11. small ones


def test_unknown_scripted_fault_refused() -> None:
    with pytest.raises(ValueError, match="unknown scripted fault"):
        make_engine_factory("scripted:does_not_exist")


def test_one_crash_marks_that_run_and_suite_goes_on() -> None:
    calls = 0

    class CrashOnceEngine:
        name = "crash-once"
        abilities = Abilities(True, True, True, True)
        times: TimesLabel = "preset"
        realtime = False

        def __init__(self) -> None:
            nonlocal calls
            calls += 1
            self._should_crash = calls == 1
            self._emit: Any = None
            self._clock: Clock | None = None
            self._done = False

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._clock, self._emit = clock, on_event

        async def feed(self, pcm: bytes) -> None:
            if self._should_crash:
                raise RuntimeError("boom secret_path")
            assert self._clock is not None and self._emit is not None
            if not self._done and 300.0 <= self._clock.now_ms() < 600.0:
                self._emit(Audio(self._clock.now_ms(), LOUD_20MS))
                if self._clock.now_ms() >= 580.0:
                    self._done = True

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            return None

        async def stop(self) -> None:
            return None

    case = BenchCase("c1", "request", (SpeechSpan("hi", 100.0, 100.0),), speech_end_ms=200.0, tail_ms=400.0)
    report = asyncio.run(run_suite((case,), lambda s: CrashOnceEngine(), runs=2))
    assert report["invalid_runs"] == 1
    assert report["summary"]["speech_end_to_first_audio_ms"]["n"] == 1
    assert report["summary"]["speech_end_to_first_audio_ms"]["invalid"] == 1
    assert "secret_path" not in json.dumps(report)


def test_cases_hash_covers_all_result_deciding_fields() -> None:
    base = BenchCase("c", "core_action", (SpeechSpan("turn on hall light", 500.0, 100.0),), 600.0, True, (200.0, 400.0), True, 1.0, True, CoreCall("on", ("hall light",), None), "Hall Light", 6000.0, None, (tone_samples(500.0),))
    h0 = cases_hash((base,))
    variants = [
        BenchCase(**{**base.__dict__, "pause_window_ms": (200.0, 500.0)}),
        BenchCase(**{**base.__dict__, "core_delay_s": 5.0}),
        BenchCase(**{**base.__dict__, "expected_call": CoreCall("off", ("hall light",), None)}),
        BenchCase(**{**base.__dict__, "fail_target": "Porch Light"}),
        BenchCase(**{**base.__dict__, "tail_ms": 9000.0}),
        BenchCase(**{**base.__dict__, "spans": (SpeechSpan("turn off hall light", 500.0, 100.0),)}),
        BenchCase(**{**base.__dict__, "audio_spans": (tone_samples(500.0, freq_hz=440.0),)}),
    ]
    for v in variants:
        assert cases_hash((v,)) != h0


def test_core_delay_and_active_speech_end_from_wav(tmp_path: Path) -> None:
    # WAV with 500 ms tone followed by 1000 ms trailing silence -> speech_end_ms is ~LEAD+500, NOT LEAD+1500.
    d = tmp_path / "end_check"
    d.mkdir()
    audio = np.concatenate([tone_samples(500.0), np.zeros(SAMPLE_RATE, dtype=np.float32)])
    write_wav_16k(d / "clip.wav", audio)
    loaded = load_wav_cases(d)
    assert 750.0 <= loaded[0].speech_end_ms <= 850.0  # LEAD_MS=300 + 500 ms active

    # core_delay_s actually delays Answer by that many ms.
    c = BenchCase("cd", "core_action", (SpeechSpan("hey librarian turn on the hall light", 1000.0, 200.0),), 1200.0, needs_core=True, core_delay_s=3.5, expected_call=CoreCall("on", ("hall light",), None))
    events, _, _ = asyncio.run(run_case(c, lambda s: ScriptedEngine(s)))
    ask = next(e for e in events if isinstance(e, Ask))
    ans = next(e for e in events if isinstance(e, Answer))
    assert ans.at_ms - ask.at_ms == pytest.approx(3500.0, abs=20.0)


def test_cascade_unfinished_wait_uses_bench_clock_not_wall_sleep() -> None:
    case = next(c for c in default_cases() if c.case_id == "pause_mid_request")
    t0 = time.monotonic()
    _, _, meas = asyncio.run(run_case(case, lambda s: CascadeEngine(s)))
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"expected virtual clock unfinished wait, took {elapsed:.2f}s"
    assert meas.samples["asked_core_right"].value is True
    assert meas.samples["cut_in_too_early"].value is False
