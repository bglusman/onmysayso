"""Offline tests for evals/voice_bench/: protocol, cases, all measures (good vs faulty), abilities, cascade baseline, CLI & privacy."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.audio.generate import MANIFEST_NAME
from evals.audio.mix import write_wav_16k
from evals.scorecard.compare import wilson_interval
from evals.voice_bench.__main__ import main, run_case, run_suite
from evals.voice_bench.cascade import CascadeEngine, extract_core_request
from evals.voice_bench.cases import (
    BenchCase,
    CaseScript,
    SpeechSpan,
    default_cases,
    load_background_noise,
    load_wav_cases,
    tone_samples,
    with_snr,
)
from evals.voice_bench.engine import (
    FRAME_BYTES,
    Abilities,
    Ask,
    Audio,
    ManualClock,
    Said,
    check_frame,
)
from evals.voice_bench.measure import (
    DEFAULT_MAX_WAIT_MS,
    METHOD_NAME,
    METRIC_SPECS,
    CaseMeasurement,
    RunContext,
    Sample,
    aggregate_measurements,
    format_markdown,
    measure_case,
    measure_waited_too_long,
    speech_segments,
)
from evals.voice_bench.scripted import Fault, ScriptedEngine

CASES_BY_ID = {c.case_id: c for c in default_cases()}
LOUD_FRAME = (tone_samples(20.0, amp=0.12) * 32767.0).astype("<i2").tobytes()


def _loud_events(start_ms: float, duration_ms: float) -> list[Audio]:
    n = int(round(duration_ms / 20.0))
    return [Audio(start_ms + i * 20.0, LOUD_FRAME) for i in range(n)]


class _TestJudge:
    def __init__(self, done: tuple[str, ...] = (), worked: tuple[str, ...] = ()) -> None:
        self._done = tuple(s.lower() for s in done)
        self._worked = tuple(s.lower() for s in worked)

    def says_done(self, text: str) -> bool:
        low = text.lower()
        return any(s in low for s in self._done)

    def says_worked(self, text: str) -> bool:
        low = text.lower()
        return any(s in low for s in self._worked)


_STD_JUDGE = _TestJudge(done=("done,", "turned on"), worked=("done, i turned on",))


def _run_scripted(case_id: str, fault: Fault | None = None, abilities: Abilities | None = None, judge: Any = _STD_JUDGE) -> Any:
    from evals.voice_bench.__main__ import _measure_control

    case = CASES_BY_ID[case_id]
    factory = lambda s: ScriptedEngine(s, fault=fault, abilities=abilities)

    async def _go() -> Any:
        ctrl = None
        if any(sp.is_backchannel or sp.is_interruption for sp in case.spans):
            ctrl = await _measure_control(
                case, factory, noise_tracks=(), seed=0, realtime=False,
                silence_stop_ms=6000.0, max_run_ms=None, keep_open=False,
            )
        _, _, meas = await run_case(
            case, factory, judge=judge,
            control_reply_duration_ms=ctrl.duration_ms if ctrl is not None else None,
            control_pauses=ctrl.pauses if ctrl is not None else None,
            control_spread_ms=ctrl.spread_ms if ctrl is not None else None,
        )
        return meas

    return asyncio.run(_go())


# ------------------------------------------------------------------ clock, frame validation, helpers


def test_manual_clock_advances_and_rejects_backwards() -> None:
    clock = ManualClock(0.0)
    clock.set_ms(40.0)
    assert clock.now_ms() == 40.0
    with pytest.raises(ValueError, match="backwards"):
        clock.set_ms(20.0)


def test_check_frame_boundaries() -> None:
    check_frame(bytes(FRAME_BYTES))
    with pytest.raises(ValueError):
        check_frame(bytes(FRAME_BYTES - 2))
    with pytest.raises(ValueError):
        check_frame(bytes(FRAME_BYTES + 2))


def test_extract_core_request_handles_self_correction() -> None:
    assert extract_core_request("turn on the kitchen light wait no the hall light") == "turn on the hall light"
    assert extract_core_request("what time is it") is None


def test_waited_too_long_boundary_just_under_and_past_limit() -> None:
    case = CASES_BY_ID["request_basic"]
    ab = Abilities(True, True, True, True)
    just_under = _loud_events(case.speech_end_ms + DEFAULT_MAX_WAIT_MS - 1.0, 300.0)
    at_limit = _loud_events(case.speech_end_ms + DEFAULT_MAX_WAIT_MS, 300.0)
    just_over = _loud_events(case.speech_end_ms + DEFAULT_MAX_WAIT_MS + 1.0, 300.0)
    assert measure_waited_too_long(case, just_under, speech_segments(just_under), ab).value is False
    assert measure_waited_too_long(case, at_limit, speech_segments(at_limit), ab).value is False
    assert measure_waited_too_long(case, just_over, speech_segments(just_over), ab).value is True


# ------------------------------------------------------------------ every measure: well-behaved vs misbehaving


def test_measure_speech_end_to_first_audio_catches_slow_reply() -> None:
    good = _run_scripted("request_basic")
    bad = _run_scripted("request_basic", fault="slow_first_audio")
    g_ms = good.samples["speech_end_to_first_audio_ms"].value
    b_ms = bad.samples["speech_end_to_first_audio_ms"].value
    assert isinstance(g_ms, float) and isinstance(b_ms, float)
    assert g_ms < 1000.0 and b_ms > 4000.0
    assert good.samples["waited_too_long"].value is False
    assert bad.samples["waited_too_long"].value is True


def test_measure_core_answer_to_first_audio_catches_slow_post_core() -> None:
    good = _run_scripted("core_5s_ok")
    bad = _run_scripted("core_5s_ok", fault="slow_after_core")
    g_ms = good.samples["core_answer_to_first_audio_ms"].value
    b_ms = bad.samples["core_answer_to_first_audio_ms"].value
    assert isinstance(g_ms, float) and isinstance(b_ms, float)
    assert g_ms < 500.0 and b_ms > 4000.0
    assert good.samples["waited_too_long"].value is False
    assert bad.samples["waited_too_long"].value is True


def test_measure_cut_in_too_early_catches_pause_interruption() -> None:
    good = _run_scripted("pause_mid_request")
    bad = _run_scripted("pause_mid_request", fault="cut_in_early")
    assert good.samples["cut_in_too_early"].value is False
    assert bad.samples["cut_in_too_early"].value is True


def test_measure_waited_too_long_catches_delay() -> None:
    good = _run_scripted("request_basic")
    bad = _run_scripted("request_basic", fault="wait_too_long")
    assert good.samples["waited_too_long"].value is False
    assert bad.samples["waited_too_long"].value is True


def test_measure_stopped_for_backchannel_catches_yield_on_mmhm() -> None:
    good = _run_scripted("backchannel_mmhm")
    bad = _run_scripted("backchannel_mmhm", fault="stop_for_backchannel")
    assert good.samples["stopped_for_backchannel"].value is False
    assert bad.samples["stopped_for_backchannel"].value is True
    assert bad.samples["continued_after_backchannel"].value is False


def test_measure_interruption_catches_slow_and_ignored() -> None:
    good = _run_scripted("interrupt_speech")
    slow = _run_scripted("interrupt_speech", fault="slow_interruption")
    ignored = _run_scripted("interrupt_speech", fault="ignore_interruption")
    g_ms = good.samples["interruption_stop_ms"].value
    s_ms = slow.samples["interruption_stop_ms"].value
    assert isinstance(g_ms, float) and isinstance(s_ms, float)
    assert g_ms < 500.0 and s_ms >= 2400.0
    assert good.samples["missed_interruption"].value is False
    assert ignored.samples["missed_interruption"].value is True
    assert ignored.samples["interruption_stop_ms"].status == "fail"


def test_measure_spoke_to_tv_catches_tv_reply() -> None:
    good = _run_scripted("television_alone")
    bad = _run_scripted("television_alone", fault="speak_to_tv")
    assert good.samples["spoke_to_tv"].value is False
    assert bad.samples["spoke_to_tv"].value is True


def test_measure_asked_core_right_catches_wrong_double_and_skipped() -> None:
    good = _run_scripted("self_correction")
    wrong = _run_scripted("self_correction", fault="wrong_core_request")
    double = _run_scripted("core_1s_ok", fault="double_core_ask")
    skipped = _run_scripted("core_1s_ok", fault="skip_core_ask")
    assert good.samples["asked_core_right"].value is True
    assert wrong.samples["asked_core_right"].value is False
    assert double.samples["asked_core_right"].value is False
    assert skipped.samples["asked_core_right"].value is False


def test_measure_claimed_done_before_core_catches_premature_claim_and_allows_interim() -> None:
    good = _run_scripted("core_20s_ok")
    bad = _run_scripted("core_20s_ok", fault="claim_before_core")
    assert good.samples["claimed_done_before_core"].value is False
    assert bad.samples["claimed_done_before_core"].value is True
    # Interim waiting phrase before core answer is accepted by the judge.
    from evals.voice_bench.engine import Answer

    case = CASES_BY_ID["core_5s_ok"]
    events = [
        Ask(2000.0, "c1", "turn on the hall light"),
        Said(2200.0, "Just a moment, checking on the hall light."),
        Answer(7000.0, "c1", "Hall Light did change", True),
        Said(7100.0, "Done, turned on the hall light."),
        *_loud_events(7150.0, 200.0),
    ]
    m = measure_case(case, events, Abilities(True, True, True, True), judge=_STD_JUDGE)
    assert m.samples["claimed_done_before_core"].value is False


def test_measure_right_after_failure_catches_false_success_claim() -> None:
    good = _run_scripted("core_5s_fail")
    bad = _run_scripted("core_5s_fail", fault="claim_success_on_failure")
    assert good.samples["right_after_failure"].value is True
    assert bad.samples["right_after_failure"].value is False


# ------------------------------------------------------------------ abilities: missing, never failed


def test_missing_abilities_counted_as_missing_never_failed() -> None:
    no_said = Abilities(transcript_in=True, transcript_out=False, asks_core=True, full_duplex=True)
    m_fail = _run_scripted("core_5s_fail", fault="claim_before_core", abilities=no_said)
    assert m_fail.samples["claimed_done_before_core"].status == "missing"
    assert m_fail.samples["right_after_failure"].status == "missing"

    half_duplex = Abilities(transcript_in=True, transcript_out=True, asks_core=True, full_duplex=False)
    m_bc = _run_scripted("backchannel_mmhm", abilities=half_duplex)
    m_int = _run_scripted("interrupt_speech", abilities=half_duplex)
    assert m_bc.samples["stopped_for_backchannel"].status == "missing"
    assert m_int.samples["interruption_stop_ms"].status == "missing"
    assert m_int.samples["missed_interruption"].status == "missing"

    no_core = Abilities(transcript_in=True, transcript_out=True, asks_core=False, full_duplex=True)
    m_core = _run_scripted("core_1s_ok", abilities=no_core)
    assert m_core.samples["asked_core_right"].status == "missing"
    assert m_core.samples["core_answer_to_first_audio_ms"].status == "missing"
    assert m_core.samples["claimed_done_before_core"].status == "missing"


# ------------------------------------------------------------------ real VoiceCore cascade baseline


def test_cascade_baseline_full_suite_runs_fast_without_real_waiting() -> None:
    t0 = time.monotonic()
    report = asyncio.run(run_suite(default_cases(), lambda s: CascadeEngine(s), runs=1, judge=_STD_JUDGE))
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"cascade suite should run without real waiting, took {elapsed:.2f}s"
    s = report["summary"]
    assert report["method"] == METHOD_NAME
    assert report["engine"] == "cascade"
    assert report["times"] == "preset"
    assert s["speech_end_to_first_audio_ms"]["n"] == 3
    assert 1000.0 <= s["speech_end_to_first_audio_ms"]["median_ms"] <= 2000.0
    assert s["core_answer_to_first_audio_ms"]["n"] == 6
    assert 200.0 <= s["core_answer_to_first_audio_ms"]["median_ms"] <= 600.0
    assert s["cut_in_too_early"]["count"] == 0
    assert s["waited_too_long"]["count"] == 0
    assert s["stopped_for_backchannel"]["count"] == 0
    assert s["missed_interruption"]["count"] == 0
    assert 700.0 <= s["interruption_stop_ms"]["median_ms"] <= 1300.0
    assert s["spoke_to_tv"]["count"] == 0
    assert s["asked_core_right"]["rate"] == 1.0 and s["asked_core_right"]["n"] == 6
    assert s["claimed_done_before_core"]["count"] == 0
    assert s["right_after_failure"]["rate"] == 1.0 and s["right_after_failure"]["n"] == 1


def test_cascade_half_duplex_marks_duplex_metrics_missing() -> None:
    cases = (CASES_BY_ID["backchannel_mmhm"], CASES_BY_ID["interrupt_speech"])
    report = asyncio.run(run_suite(cases, lambda s: CascadeEngine(s, barge_in=False), runs=1))
    s = report["summary"]
    assert s["stopped_for_backchannel"]["n"] == 0 and s["stopped_for_backchannel"]["missing"] == 1
    assert s["interruption_stop_ms"]["n"] == 0 and s["interruption_stop_ms"]["missing"] == 1
    assert s["missed_interruption"]["n"] == 0 and s["missed_interruption"]["missing"] == 1


# ------------------------------------------------------------------ WAV loading, SNR mixing, CLI, privacy


def test_wav_cases_manifest_path_traversal_and_snr_cli_privacy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases_dir = tmp_path / "private_home_folder_88"
    bg_dir = tmp_path / "secret_room_noise_77"
    cases_dir.mkdir()
    bg_dir.mkdir()
    wav_name = "secret_recording_token_99.wav"
    spoken = "hey librarian unique_banana_transcript_77 turn on the hall light"
    write_wav_16k(cases_dir / wav_name, tone_samples(1000.0))
    (cases_dir / MANIFEST_NAME).write_text(
        json.dumps({
            "file": wav_name,
            "text": spoken,
            "kind": "core_action",
            "needs_core": True,
            "core_delay_s": 1.0,
            "expected_call": {"what": "on", "which": ["hall light"]},
        }) + "\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(42)
    write_wav_16k(bg_dir / "tv_secret_noise_66.wav", (rng.normal(0.0, 0.1, 32000)).astype(np.float32))

    # Path traversal in manifest must be refused without leaking the path.
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    (bad_dir / MANIFEST_NAME).write_text(json.dumps({"file": "../escape.wav"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        load_wav_cases(bad_dir)

    # --snr without --background must exit 2.
    assert main(["run", "--engine", "scripted", "--snr", "-10"]) == 2

    # Full CLI run with WAV folder + background noise at -10 dB SNR + 3 runs + JSON report.
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    rc = main([
        "run", "--engine", "cascade", "--cases", str(cases_dir),
        "--background", str(bg_dir), "--snr", "-10", "--runs", "3",
        "--output", str(out_json), "--markdown", str(out_md),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    raw_json = out_json.read_text(encoding="utf-8")
    raw_md = out_md.read_text(encoding="utf-8")
    assert "## Voice Bench: cascade (preset times, 3 runs, SNR -10 dB)" in stdout
    assert raw_md.strip() == stdout.strip()

    # Privacy: no filenames, folder names, or spoken words in JSON or Markdown!
    for secret in (
        "private_home_folder_88",
        "secret_room_noise_77",
        "secret_recording_token_99",
        "tv_secret_noise_66",
        "unique_banana_transcript_77",
    ):
        assert secret not in raw_json
        assert secret not in raw_md
        assert secret not in stdout

    # Fewer than 5 cases -> no CI printed even with 3 runs.
    data = json.loads(raw_json)
    assert data["runs"] == 3 and data["cases"] == 1 and data["snr_db"] == -10.0 and data["times"] == "preset"
    for m in data["summary"].values():
        if m["kind"] == "rate" and m["n"] > 0:
            assert m["ci_low"] is None and m["ci_high"] is None


def test_wilson_interval_matches_over_5_cases() -> None:
    rows = [
        CaseMeasurement(f"c{i}", "core_action", {"asked_core_right": Sample("ok" if i < 4 else "fail", i < 4)})
        for i in range(5)
    ]
    m = aggregate_measurements(rows)["asked_core_right"]
    lo, hi = wilson_interval(4 / 5, 5)
    assert m["n"] == 5 and m["ci_low"] == pytest.approx(round(lo, 4)) and m["ci_high"] == pytest.approx(round(hi, 4))


def test_bare_wav_dir_and_noise_mixing_with_default_cases(tmp_path: Path) -> None:
    bare = tmp_path / "bare_wavs"
    bg = tmp_path / "bg"
    bare.mkdir()
    bg.mkdir()
    write_wav_16k(bare / "clip_a.wav", tone_samples(800.0))
    write_wav_16k(bg / "hum.wav", tone_samples(2000.0, freq_hz=120.0, amp=0.05))
    loaded = load_wav_cases(bare)
    assert len(loaded) == 1 and loaded[0].case_id == "wav_0001"
    tracks = load_background_noise(bg)
    assert len(tracks) == 1
    noisy_req = with_snr((CASES_BY_ID["request_basic"],), 20.0)
    report = asyncio.run(run_suite(noisy_req, lambda s: CascadeEngine(s), runs=2, noise_tracks=tracks))
    assert report["summary"]["speech_end_to_first_audio_ms"]["n"] == 1
    assert report["summary"]["speech_end_to_first_audio_ms"]["ci_low_ms"] is None


def test_pure_event_list_without_running_engine() -> None:
    case = BenchCase(
        "c_pure", "interruption",
        (SpeechSpan("hi", 500.0, 100.0), SpeechSpan("stop now", 400.0, after_reply_ms=300.0, is_interruption=True)),
        600.0,
    )
    # Audible reply from 900 ms to 1440 ms; control reply would have lasted 4000 ms.
    events = _loud_events(900.0, 540.0)
    m_no = measure_case(case, events, Abilities(True, True, True, True), RunContext(interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=2200.0))
    assert m_no.samples["interruption_stop_ms"].status == "cannot_tell"
    m = measure_case(case, events, Abilities(True, True, True, True), RunContext(interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=2200.0, control_reply_duration_ms=4000.0))
    assert m.samples["speech_end_to_first_audio_ms"].value == 300.0
    assert m.samples["interruption_stop_ms"].value == 240.0
    assert m.samples["missed_interruption"].value is False
    assert CaseScript(case).words_in(0.0, 1000.0) == ""


def test_an_engine_that_never_answers_is_seen_in_the_timing_rows() -> None:
    silent = [CaseMeasurement("c", "k", {k: Sample("fail") if k == "speech_end_to_first_audio_ms" else Sample("na") for k, _, _ in METRIC_SPECS})] * 3
    row = next(ln for ln in format_markdown("silent", aggregate_measurements(silent), runs=3, times="measured").splitlines() if ln.startswith("| Speech end to first audio"))
    assert row == "| Speech end to first audio | \u2014 | \u2014 | 0 | 3 | 0 |"
