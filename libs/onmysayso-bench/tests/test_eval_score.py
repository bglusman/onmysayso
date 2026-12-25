import numpy as np

from onmysayso_bench.eval_score import (
    arg_matches,
    cost_per_hour,
    grade_turn,
    median,
    parse_stress_answer,
    percentile,
    speech_end_s,
    stress_pr,
    summarize_turns,
)

TIMER = {"name": "set_timer", "args": {"duration_seconds": 600}}


def test_percentile_and_median():
    assert percentile([5, 1, 3, 2, 4], 95) == 5
    assert percentile([], 50) is None
    assert median([4, 1, 3, 2]) == 2.5


def test_speech_end_finds_last_loud_frame():
    sr = 16000
    x = np.concatenate([np.zeros(sr // 2), 0.5 * np.ones(sr), np.zeros(sr)]).astype(np.float32)
    assert abs(speech_end_s(x, sr) - 1.5) < 0.021


def test_arg_matches_normalises_and_accepts_alternatives():
    assert arg_matches("The Living Room", "living room")
    assert arg_matches(600.0, 600)
    assert arg_matches(900, (900, 15))
    assert arg_matches(["Eggs", "milk"], ["milk", "eggs"])
    assert arg_matches(30, lambda v: 25 <= v <= 35)
    assert not arg_matches("kitchen", "bedroom")


def test_grade_correct_call():
    g = grade_turn([{"name": "set_timer", "args": {"duration_seconds": 600}}], [TIMER])
    assert g["correct"] and g["arg_acc"] == 1.0 and not g["wrong_call"]


def test_grade_right_tool_wrong_arg():
    g = grade_turn([{"name": "set_timer", "args": {"duration_seconds": 60}}], [TIMER])
    assert not g["correct"] and g["arg_acc"] == 0.0 and not g["wrong_call"]


def test_grade_no_tool_expected_but_called_is_wrong_call():
    assert grade_turn([{"name": "set_timer", "args": {}}], [None])["wrong_call"]


def test_grade_no_call_when_none_acceptable_is_correct():
    assert grade_turn([], [None, TIMER])["correct"]


def test_grade_missed_call():
    g = grade_turn([], [TIMER])
    assert g["missed"] and not g["correct"]


def test_grade_wrong_tool_name():
    assert grade_turn([{"name": "set_light", "args": {}}], [TIMER])["wrong_call"]


def test_grade_repeated_calls_to_same_tool():
    exp = [{"name": "add_to_list", "args": {"list_name": "shopping"}}]
    calls = [{"name": "add_to_list", "args": {"list_name": "shopping", "items": ["milk"]}},
             {"name": "add_to_list", "args": {"list_name": "shopping", "items": ["eggs"]}}]
    assert grade_turn(calls, exp)["correct"]


def test_summarize_turns():
    s = summarize_turns([grade_turn([], [None]), grade_turn([{"name": "x", "args": {}}], [TIMER])])
    assert s["correct_rate"] == 0.5 and s["wrong_calls"] == 1


def test_parse_stress_answer():
    words = "This is all your fault".split()
    assert parse_stress_answer("Your.", words) == "your"
    assert parse_stress_answer("None.", words) is None
    assert parse_stress_answer("The stressed word is fault.", words) == "fault"
    assert parse_stress_answer("banana", words) is None


def test_stress_pr():
    items = [{"stressed": True, "pred": "your", "targets": {"your"}},
             {"stressed": True, "pred": "fault", "targets": {"your"}},
             {"stressed": False, "pred": None, "targets": set()},
             {"stressed": False, "pred": "is", "targets": set()}]
    m = stress_pr(items)
    assert m["precision"] == round(1 / 3, 3) and m["recall"] == 0.5 and m["plain_not_flagged"] == 0.5


def test_cost_per_hour():
    assert cost_per_hour(0.005, 0.018, 1.0, 0.5) == 0.84
