"""The named-decision boundary itself: what a result may hold, and that no authority input can be left out."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.decisions import DecisionResult, DecisionStatus, TurnAccessFacts, unwrap_decision


def test_a_result_holds_a_value_exactly_when_it_is_decided():
    with pytest.raises(ValueError):
        DecisionResult(status=DecisionStatus.DECIDED, value=None)
    with pytest.raises(ValueError):
        DecisionResult(status=DecisionStatus.NEEDS_CONFIRMATION, value="yes")


def test_a_decision_that_asks_for_confirmation_is_not_taken_for_a_yes():
    with pytest.raises(ValueError, match="confirmation"):
        unwrap_decision(DecisionResult(status=DecisionStatus.NEEDS_CONFIRMATION, value=None, confirmation_reason="who?"))


def test_no_authority_input_has_a_default_that_could_stand_in_for_a_forgotten_one():
    assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
               for f in dataclasses.fields(TurnAccessFacts))
