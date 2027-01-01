"""The named-decision boundary itself: what a result may hold, and that no authority input can be left out."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.decisions import (
    AskFirstFacts, DecisionResult, DecisionStatus, OpenQuestionFacts, OpenQuestionOutcome,
    TurnAccessFacts, decide, unwrap_decision,
)
from household.gateway import SlotState, SlotView
from household.memory_view import ConnectionHistory, memory_for_turn
from household.policy import TurnDecision, decide_turn
from onmysayso_memory.memory import Viewer
from onmysayso_voice.speakerid.access import PROFILES, Cap


def test_a_result_holds_a_value_exactly_when_it_is_decided():
    with pytest.raises(ValueError):
        DecisionResult(status=DecisionStatus.DECIDED, value=None)
    with pytest.raises(ValueError):
        DecisionResult(status=DecisionStatus.NEEDS_CONFIRMATION, value="yes")


def test_a_decision_that_asks_for_confirmation_is_not_taken_for_a_yes():
    with pytest.raises(ValueError, match="confirmation"):
        unwrap_decision(DecisionResult(status=DecisionStatus.NEEDS_CONFIRMATION, value=None, confirmation_reason="who?"))


def test_no_authority_input_has_a_default_that_could_stand_in_for_a_forgotten_one():
    for cls in (TurnAccessFacts, AskFirstFacts, OpenQuestionFacts):
        assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
                   for f in dataclasses.fields(cls))


@pytest.mark.parametrize(
    ("enabled", "in_activity", "wondering", "asked_previously", "expected"),
    [
        (False, False, True, False, "none"),
        (False, False, False, True, "none"),
        (True, True, True, False, "none"),
        (True, True, False, True, "none"),
        (True, False, False, False, "none"),
        (True, False, True, False, "ask"),
        (True, False, False, True, "explain"),
        (True, False, True, True, "explain"),
    ],
)
def test_ask_first_decision_table(
    enabled: bool, in_activity: bool, wondering: bool, asked_previously: bool, expected: str
) -> None:
    facts = AskFirstFacts(
        enabled=enabled,
        in_activity=in_activity,
        wondering=wondering,
        asked_previously=asked_previously,
    )
    assert unwrap_decision(decide("ask_first", facts)) == expected


@pytest.mark.parametrize(
    ("turn_source", "within_window", "expected"),
    [
        ("followup", True, True),
        ("followup", False, False),
        ("wake", True, False),
        (None, True, False),
        ("engaged", True, False),
    ],
)
def test_open_question_decision_table(turn_source: str | None, within_window: bool, expected: bool) -> None:
    facts = OpenQuestionFacts(
        turn_source=turn_source, speaker_profile="child", speaker_lowered=True, speaker_guest=False,
        asked_by_profile="adult", same_account=True, room="kitchen", within_window=within_window,
    )
    assert unwrap_decision(decide("open_question", facts)) == OpenQuestionOutcome(allow=expected)


@pytest.mark.parametrize("ceiling", ["adult", "teen", "child"])
def test_others_listening_takes_only_the_hearing_of_private_things(ceiling: str) -> None:
    """Rights to do something, the person and the profile stay; a limit that lowered the turn stays the reason."""
    def turn(others: bool, limit: str | None = None) -> TurnDecision:
        slot = SlotView(account="a", state=SlotState.IDENTIFIED, person="Alice", ceiling=ceiling, caps=PROFILES[ceiling],
                        others_listening=others)
        return decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot, limit=limit).with_own_memory()

    alone, group = turn(False), turn(True)
    assert alone.own_private_reader or alone.allows(Cap.READ_PRIVATE_MEMORY)
    assert not group.own_private_reader and not group.allows(Cap.READ_PRIVATE_MEMORY)
    assert group.access.caps == alone.access.caps & ~Cap.READ_PRIVATE_MEMORY
    assert (group.profile, group.person, group.keeps_to_self) == (alone.profile, alone.person, alone.keeps_to_self)
    assert turn(True, "restricted").lowered == turn(False, "restricted").lowered


@pytest.mark.parametrize(("ceiling", "takes", "compared"), [
    ("adult", Cap.NONE, True), ("teen", Cap.NONE, True), ("adult", Cap.READ_PRIVATE_MEMORY, False)])
def test_with_others_listening_private_records_are_compared_with_and_never_read(ceiling: str, takes: Cap, compared: bool) -> None:
    """Only the core's own look finds them, and only for somebody who alone would hear them: as private as alone, no more."""
    class Policy:
        def search(self, query: str, viewer: Viewer, **_kw: object) -> list[bool]:
            return [viewer.local]

    def looks(others: bool) -> tuple[bool, bool, bool]:
        slot = SlotView(account="a", state=SlotState.IDENTIFIED, person="Alice", ceiling=ceiling, caps=PROFILES[ceiling] & ~takes,
                        others_listening=others)
        turn = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
        view = memory_for_turn(Policy(), ConnectionHistory(), session_id="s", access=turn.access, no_store=False, guest=False,  # type: ignore[arg-type]
                               private_reader="Alice" if turn.own_private_reader else None, unsure_whose=False)
        me = Viewer("Alice", local=True)
        before = view.search("clinic", me)[0]
        with view.allow_core_private():  # type: ignore[union-attr]
            inside = view.search("clinic", me)[0]
        return before, inside, view.search("clinic", me)[0]  # type: ignore[return-value]

    assert looks(others=True) == (False, compared, False)
    assert looks(others=False) == (compared, compared, compared)
