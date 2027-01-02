"""The regression test of ``evals.perf``: one short real run against the stored baseline, with wide limits."""

import copy
import json

import pytest

from evals.perf import run


def baseline() -> dict:
    return json.loads(run.BASELINE.read_text())


def test_a_spoken_request_is_not_far_slower_or_bigger_than_the_baseline(tmp_path):
    result = run.measure(2, tmp_path)
    assert run.problems(result, baseline()) == [], run.table(result)


@pytest.mark.parametrize(("what", "worse"), [
    (("stages_ms", "light", "core_own", "min"), 600.0),
    (("stages_ms", "question", "core_policy_setup", "min"), 600.0),
    (("stages_ms", "no_model", "response", "min"), 600.0),
    (("peak_memory_mb", "core"), 500.0),
    (("peak_memory_mb", "satellite"), 500.0),
    (("calls_per_round", "model"), 4.0),
    (("calls_per_round", "home_assistant"), 2.0),
])
def test_each_kind_of_regression_is_reported(what, worse):
    result = copy.deepcopy(baseline())
    assert run.problems(result, baseline()) == []
    place = result
    for key in what[:-1]:
        place = place[key]
    place[what[-1]] = worse
    found = run.problems(result, baseline())
    assert len(found) == 1 and what[1] in found[0]


def test_core_time_and_transport_are_separated_from_the_round_trip():
    voice = {"timestamps_ms": {"speech_end_estimate": 0, "vad_end": 600, "stt_start": 601, "stt_end": 603, "brain_start": 604,
                               "brain_end": 624, "tts_start": 624, "tts_first_audio": 627, "tts_first_queued": 628}}
    core = {"ms": {"policy_setup": 2, "core_total": 15, "llm_step0": 4, "llm_step1": 3, "tool_step0": 1}}
    got = run.stages(voice, core)
    assert (got["core_model_calls"], got["core_tools"], got["core_own"], got["transport"], got["response"]) == (7, 1, 7, 3, 28)
