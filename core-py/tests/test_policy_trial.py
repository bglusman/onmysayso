"""``household.policy_trial``: what an editor is told about a script is what the running core would do with it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CORE_PY = Path(__file__).resolve().parents[1]
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.policy_engine import DECISION_NAMES, PolicySpec  # noqa: E402
from household.policy_trial import check_script, decision_shapes, try_policy  # noqa: E402

FACTS = {"in_band": True}


def lua(body: str) -> PolicySpec:
    return PolicySpec("lua", f"function decide(facts) {body} end", ("builtin",))


def test_every_decision_has_a_shape() -> None:
    assert {s.name for s in decision_shapes()} == DECISION_NAMES
    assert all(s.facts and s.answer for s in decision_shapes())


def test_a_sound_script_answers_and_can_ask_the_builtin_rule() -> None:
    assert try_policy("unsure_wake", FACTS).answer == {"mode": "ask"}
    assert try_policy("unsure_wake", FACTS, lua('return {mode = "answer"}')).answer == {"mode": "answer"}
    assert try_policy("unsure_wake", FACTS, lua('return delegate("builtin", facts)')).answer == {"mode": "ask"}


@pytest.mark.parametrize("body", ['return {mode = "shout"}', "return nothing.here", "while true do end", "return 1"])
def test_a_failing_script_says_why_and_shows_the_cautious_answer(body: str) -> None:
    trial = try_policy("unsure_wake", FACTS, lua(body))
    assert trial.error and trial.answer == {"mode": "silent"}


@pytest.mark.parametrize("source", ["function decide(", "x = 1", "error('no')"])
def test_a_script_the_core_would_not_start_with_is_refused(source: str) -> None:
    assert check_script("unsure_wake", source)
    assert check_script("unsure_wake", "function decide(f) return {mode='ask'} end") == ""


def test_facts_that_do_not_fit_the_decision_are_an_error() -> None:
    with pytest.raises(ValueError):
        try_policy("unsure_wake", {"in_band": True, "extra": 1})
    with pytest.raises(ValueError):
        try_policy("no_such_decision", {})
