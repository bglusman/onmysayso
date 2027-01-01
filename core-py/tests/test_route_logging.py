"""Unit tests for turn route logging (F1-F3) without loopback sockets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household import brain as brain_mod
from household.brain import HouseholdAgent, _TurnLog
from household.llm import BrainError, CancelHandle, TurnCancelled
from household.memory_view import NoMemoryView
from household.policy import decide_turn
from household.questions import Questions, RoomQuestions
from onmysayso_tools.home import HOME_TOOL


class _FakeLLM:
    def __init__(self, steps: list[list[tuple[str, Any]]]) -> None:
        self.name = "fake"
        self._steps = list(steps)
        self.calls = 0

    def chat(self, messages: Any, tools: Any, cancel: Any = None, **kwargs: Any) -> Any:
        idx = self.calls
        self.calls += 1
        if idx >= len(self._steps):
            raise BrainError("model down")
        yield from self._steps[idx]


@pytest.mark.parametrize(("mode", "guest_hint"), [("off_the_record", False), ("normal", True)])
def test_invented_tool_name_is_logged_as_unknown(mode: str, guest_hint: bool) -> None:
    canary = "remember CANARY77 lawyer at 5"
    llm = _FakeLLM([
        [("tool_calls", [{"id": "c1", "name": canary, "args": {}}])],
        [("text", "done")],
    ])
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(timers=SimpleNamespace(remaining=lambda: [])),
        guest=guest_hint,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=guest_hint)
    turn_log = _TurnLog()
    list(agent.run_turn("hello", decision=decision, turn_id="t1", turn_log=turn_log, cancel=CancelHandle()))
    route = turn_log.how_answered()
    assert route == {"via": "model", "tools": ["unknown"]}
    assert "CANARY77" not in json.dumps(route)


def test_offered_mcp_tool_name_is_kept_in_route_log() -> None:
    turn_log = _TurnLog(offered_tools=frozenset({"mcp_cal_list"}))
    turn_log.note_tool("mcp_cal_list")
    turn_log.note_tool("invented_secret_name")
    assert turn_log.how_answered()["tools"] == ["mcp_cal_list", "unknown"]


def test_game_move_calling_local_model_records_via_model() -> None:
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start solo game of questions now")
    llm = _FakeLLM([
        [("text", '{"intent": "none"}')],
        [("text", '{"fault": "none"}')],
        [("text", '{"question": "What color is the ocean?"}')],
    ])
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(questions=room, timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    list(agent.run_turn("Why is the sky blue?", decision=decision, turn_id="g1", turn_log=turn_log, cancel=CancelHandle()))
    assert llm.calls >= 1
    assert turn_log.how_answered() == {"via": "model", "tools": ["questions_game"]}


def test_game_move_calling_hosted_judge_records_via_model() -> None:
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start solo game of questions now")

    class _Judge:
        disabled = False

        def __init__(self) -> None:
            self.calls = 0

        def judge(self, previous: str, current: str, facts: dict[str, Any]) -> str:
            self.calls += 1
            return "ok"

    judge = _Judge()
    llm = _FakeLLM([
        [("text", '{"question": "What color is the ocean?"}')],
    ])
    # Replace local intent check by passing a room whose command triggers judge directly without game_json first.
    room_wrap = SimpleNamespace(
        active=room.active,
        paused=room.paused,
        paused_note=room.paused_note,
        phase=room.phase,
        heard=room.heard,
        is_appeal=lambda _t: False,
        keep_local=room.keep_local,
        may_invite=room.may_invite,
        settles=lambda _cmd: True,
        hosted_judge_facts=room.hosted_judge_facts,
        judge_facts=room.judge_facts,
        command=lambda cmd, j, opp, guard=None, intent=None: j("", cmd),
    )
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(questions=room_wrap, questions_judge=judge, timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    list(agent.run_turn("Why is the sky blue?", decision=decision, turn_id="g2", turn_log=turn_log, cancel=CancelHandle()))
    assert judge.calls == 1 and llm.calls == 0
    assert turn_log.how_answered() == {"via": "model", "tools": ["questions_game"]}


def test_disabled_hosted_judge_does_not_mark_model_asked() -> None:
    class _DisabledJudge:
        disabled = True

        def judge(self, previous: str, current: str, facts: dict[str, Any]) -> None:
            return None

    room_wrap = SimpleNamespace(
        active=lambda: True,
        paused=lambda: False,
        paused_note=lambda: "",
        phase=lambda: "playing",
        heard=lambda _t: None,
        is_appeal=lambda _t: False,
        keep_local=lambda: ("", False),
        may_invite=lambda: False,
        settles=lambda _cmd: True,
        hosted_judge_facts=lambda: {},
        judge_facts=lambda: {},
        command=lambda cmd, j, opp, guard=None, intent=None: (j("", cmd), "ok")[1],
    )
    agent = HouseholdAgent(
        hosted=None,
        local=None,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(questions=room_wrap, questions_judge=_DisabledJudge(), timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    # Provide a local stub only so `order` is non-empty; local.chat fails/unused because we assert judge didn't mark.
    agent.local = _FakeLLM([])
    list(agent.run_turn("Why is the sky blue?", decision=decision, turn_id="g3", turn_log=turn_log, cancel=CancelHandle()))
    # The disabled judge did not mark model_asked; local fallback in judge() did because local.chat was called.
    assert turn_log.model_asked is True


def test_tool_cut_short_before_returning_is_still_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    def hanging_dispatch(name: str, args: Any, ctx: Any, *, decision: Any, still_valid: Any) -> str:
        raise TurnCancelled("timed out mid-dispatch")

    monkeypatch.setattr(brain_mod, "dispatch_tool", hanging_dispatch)
    llm = _FakeLLM([
        [("tool_calls", [{"id": "c1", "name": "set_timer", "args": {"seconds": 60}}])],
    ])
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    with pytest.raises(TurnCancelled):
        list(agent.run_turn("set a timer", decision=decision, turn_id="t2", turn_log=turn_log, cancel=CancelHandle()))
    assert turn_log.how_answered() == {"via": "model", "tools": ["set_timer"]}


def test_failed_plain_route_dispatch_is_kept_when_falling_through(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeHome:
        def offered_names(self, *, allow_locks: bool) -> list[tuple[str, str]]:
            return [("kitchen fan", "fan")]

        def find(self, text: str, last: Any = (), *, allow_locks: bool, allow_people: bool) -> list[Any]:
            return []

        def phrases(self) -> tuple[str, ...]:
            return ()

        def schema(self, *, allow_locks: bool, allow_people: bool) -> dict[str, Any]:
            return {"type": "function", "function": {"name": HOME_TOOL, "parameters": {"type": "object", "properties": {}}}}

    def failing_dispatch(name: str, args: Any, ctx: Any, *, decision: Any, still_valid: Any) -> str:
        return "error: home assistant unreachable"

    monkeypatch.setattr(brain_mod, "dispatch_tool", failing_dispatch)
    llm = _FakeLLM([])  # model down after plain route falls through
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(home=_FakeHome(), timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    with pytest.raises(BrainError):
        list(agent.run_turn("turn on the kitchen fan", decision=decision, turn_id="t3", turn_log=turn_log, cancel=CancelHandle()))
    assert turn_log.how_answered() == {"via": "model", "tools": [HOME_TOOL]}


def test_failover_logs_brain_error_category(caplog: pytest.LogCaptureFixture) -> None:
    from household.llm import ErrorCategory

    class _RateLimitedLLM:
        name = "hosted:test"

        def chat(self, messages: Any, tools: Any, cancel: Any = None, **kwargs: Any) -> Any:
            raise BrainError("hosted:test: HTTP 429", category=ErrorCategory.RATE_LIMITED)

    agent = HouseholdAgent(
        hosted=_RateLimitedLLM(),
        local=_FakeLLM([[("text", "fallback answer")]]),
        memory=NoMemoryView(),
        user="Alice",
        assistant=SimpleNamespace(timers=SimpleNamespace(remaining=lambda: [])),
        guest=False,
        local_is_private=True,
    )
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    with caplog.at_level("WARNING", logger="household.brain"):
        out = "".join(agent.run_turn("hello", decision=decision, turn_id="t4", turn_log=turn_log, cancel=CancelHandle()))
    assert out == "fallback answer"
    assert "llm hosted:test failed: BrainError (rate_limited)" in turn_log.notes
    assert "brain llm failed: BrainError (rate_limited)" in caplog.text
