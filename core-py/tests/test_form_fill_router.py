"""Timers and weather on the form, through the router: private turns, the call cap, and never unasked."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_tools.form import ChoiceQuestion, Executed, Field, FieldType, Form, FormKey, FormStore, FormTurnCall, HandOnCounter
from onmysayso_tools.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import _TurnLog
from household.llm import CancelHandle
from household.policy import decide_turn
from household.skill_router import MAX_FILL_CALLS, SkillRouter, run_routed_skill


class _Backend:
    def __init__(self, pick: str) -> None:
        self.pick = pick
        self.routed = 0
        self.filled = 0

    def choose(self, _m: str, _s: str, _i: str, options: Mapping[str, str]) -> tuple[dict[str, float], None, float]:
        self.routed += 1
        return {k: (0.96 if k == self.pick else 0.01) for k in options}, None, 1.0

    def choose_many(self, _m: str, _s: str, prompts: Mapping[str, tuple[str, Mapping[str, str]]]) -> tuple[dict[str, dict[str, float]], None, float]:
        self.filled += 1
        return {name: {k: (0.96 if k == next(iter(o)) else 0.01) for k in o} for name, (_i, o) in prompts.items()}, None, 1.0


def _skill(form: Form, ran: list[dict[str, Any]]) -> Skill:
    return Skill(
        name="count", description="Record a number.", examples=("count 7",), read_args=lambda _t: None,
        run=lambda args, _c: (ran.append(dict(args)), SkillResult(SkillStatus.OK, "done"))[1],
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True,
        allow_child=True, form=form,
    )


def _route(skill: Skill, router: SkillRouter, *, mode: str = "normal", kept: bool = False) -> str | None:
    assistant = SimpleNamespace(skills=SkillRegistry((skill,)), home=None, mcp=None, skill_extra={}, timers=None)
    ctx = ToolContext(assistant, None, "person_a", "s1", False, False, "t0", False, False)  # type: ignore[arg-type]
    return run_routed_skill(
        "record 7", router=router, registry=assistant.skills, ctx=ctx,
        decision=replace(decide_turn(ceiling="adult", user="person_a", mode=mode, guest_hint=False), kept_home=kept), mcp=None,
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _b: None, turn_log=_TurnLog(),
        form_store=FormStore(), form_handons=HandOnCounter(), form_key=FormKey("dev", "person_a"),
    )


def _number_form(**kw: Any) -> Form:
    from onmysayso_tools.form import fill_form, number_candidates

    fields = (Field("n", FieldType.NUMBER, "Which number?", candidates=number_candidates),)
    inner = Form(name="count", fields=fields)

    def turn(call: FormTurnCall) -> Any:
        return fill_form(inner, call.text, ctx=call.ctx, decision_client=call.decision_client, allow_ask=False)

    return Form(name="count", fields=fields, run_turn=turn, **kw)


def test_a_turn_kept_at_home_fills_the_form_with_the_local_decision_model_only() -> None:
    hosted, local, ran = _Backend("count"), _Backend("count"), []
    assert _route(_skill(_number_form(picked_only=True), ran), SkillRouter(client=hosted), kept=True) is None
    assert (hosted.routed, hosted.filled, ran) == (0, 0, [])
    assert _route(_skill(_number_form(picked_only=True), ran), SkillRouter(client=hosted, local_client=local), kept=True) == "done"
    assert (hosted.routed, hosted.filled) == (0, 0)
    assert (local.routed, local.filled, ran) == (1, 1, [{"n": 7.0}])


@pytest.mark.parametrize("pick", ["none", "count"])
def test_a_picked_only_form_runs_only_when_the_model_picked_the_skill(pick: str) -> None:
    ran: list[dict[str, Any]] = []
    seen: list[str] = []

    def turn(call: FormTurnCall) -> Executed:
        seen.append(call.text)
        return Executed("ran")

    form = Form(name="count", fields=(Field("n", FieldType.NUMBER, "?"),), run_turn=turn, picked_only=True)
    backend = _Backend(pick)
    assert _route(_skill(form, ran), SkillRouter(client=backend)) == ("ran" if pick == "count" else None)
    assert seen == (["record 7"] if pick == "count" else [])


def test_one_skill_cannot_make_more_than_five_fill_calls() -> None:
    answered: list[bool] = []

    def turn(call: FormTurnCall) -> Executed:
        assert call.decision_client is not None
        ask = {"x": ChoiceQuestion("Pick.", {"a": "A"})}
        answered.extend(call.decision_client.choose_many(ask, {"utterance": call.text}) is not None for _ in range(8))
        return Executed("ran")

    form = Form(name="count", fields=(Field("x", FieldType.CHOICE, "?"),), run_turn=turn, picked_only=True)
    backend = _Backend("count")
    _route(_skill(form, []), SkillRouter(client=backend))
    assert MAX_FILL_CALLS == 5 == backend.filled
    assert answered == [True] * 5 + [False] * 3


def test_without_a_decision_model_picked_only_forms_are_not_added_to_the_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from household.brain import build_household_config
    from household.config import parse_config

    for name in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = parse_config({
        "version": 1, "state_dir": str(tmp_path), "devices": [], "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True},
        "llm": {"url": "http://127.0.0.1:9", "model": "stub", "private_capable": True},
    })
    brain = build_household_config(config).brain
    assert brain is not None and brain._skill_router is None
    assert "timer_set" not in brain._skills and "weather_query" not in brain._skills
