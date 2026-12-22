"""Checks for budget arithmetic and reports from the actual log format."""

import tomllib

import pytest

from evals.latency.report import DEFAULT_BUDGET, check_budget, overlap_ms, percentile, report


def test_budget_and_overlap() -> None:
    budget = tomllib.loads(DEFAULT_BUDGET.read_text())
    check_budget(budget)
    with pytest.raises(ValueError, match="exceed"):
        check_budget({**budget, "slo_ms": 1})
    assert overlap_ms([(0, 4), (2, 6), (5, 7)]) == 3
    assert percentile([1, 2, 3, 4], .95) == 4


def test_report_uses_timestamps_and_keeps_outcomes_separate() -> None:
    budget = tomllib.loads(DEFAULT_BUDGET.read_text())
    data = report([
        'INFO voice_turn {"version":1,"heard":true,"timestamps_ms":{"speech_end_estimate":0,'
        '"vad_end":200,"processing_start":201,"stt_start":201,"stt_end":451,'
        '"brain_start":451,"brain_end":1100,"tts_start":1100,"tts_first_audio":1300,"tts_first_queued":1300}}',
        'INFO core_turn {"version":1,"outcome":"timeout","ms":{"core_total":900}}',
        'INFO voice_turn {"version":1,"heard":false,"timestamps_ms":{"speech_end_estimate":0,"tts_first_queued":1}}',
        'INFO core_turn {"version":1,"outcome":"complete","ms":{},"timestamps_ms":'
        '{"llm_start_0":100,"llm_end_0":150,"llm_start_1":500,"first_token":520}}',
        'INFO voice_turn malformed',
    ], budget)
    assert data["counts"] == {"voice_turn:heard": 1, "core_turn:timeout": 1,
                              "voice_turn:cut": 1, "core_turn:complete": 1, "invalid_record": 1}
    assert "core.core_total" not in data["stages_ms"]
    assert data["stages_ms"]["core.llm_first_token"]["p95"] == 70
    assert data["stages_ms"]["voice.first_audio_queued"]["n"] == 1
    assert data["stages_ms"]["voice.first_audio_queued"]["p95"] == 1300
    assert data["stages_ms"]["voice.stage_overlap"]["p95"] == 0
    assert data["counts"]["invalid_record"] == 1
    assert data["first_audio_queued_p95_met"] is None


def test_report_scopes_concurrency_and_requires_complete_timing() -> None:
    import json

    budget = tomllib.loads(DEFAULT_BUDGET.read_text())
    def line(domain, offset, heard=True):
        record = {"version": 1, "heard": heard, "clock_domain": domain, "clock_start_ms": offset,
                  "timestamps_ms": {"speech_end_estimate": 0, "tts_first_queued": 30,
                                    "stt_start": 0, "stt_end": 20, "brain_start": 10, "brain_end": 25}}
        return "voice_turn " + json.dumps(record)

    one = report([line("a", 0), line("b", 0)], budget)
    assert one["concurrent_voice_overlap_ms"] == 0
    assert one["first_audio_queued_p95_met"] is True
    two = report([line("a", 0), line("a", 15, False)], budget)
    assert two["concurrent_voice_overlap_ms"] == 10
    assert two["first_audio_queued_p95_met"] is None
    bad = report(['voice_turn {"version":1,"heard":true,"timestamps_ms":{}}'], budget)
    assert bad["first_audio_queued_p95_met"] is None
    assert overlap_ms([(5, 2), (0, 4), (2, 3)]) == 1
