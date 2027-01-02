"""Conversions and sums through the real core: the decision model picks, code answers, no chat model is called."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.authority import dispatch_skill
from household.policy import decide_turn
from household.skill_router import is_compound
from household.skill_spec import SkillStatus
from household.socratic import ASK_FIRST_PROMPT
from onmysayso_tools.calculator_skill import CALCULATOR_SKILL
from onmysayso_tools.outside import TurnOutside
from test_gateway_ws import _text_of, _WSSession
from test_skill_router import FakeDecisionClient, FakeLLM
from test_timer_routes_ws import _make_routed_app

PHRASINGS = (
    ("how many tablespoons in a cup", "1 cup is 16 tablespoons."),
    ("what is 18 percent of 64?", "18 percent of 64 is 11.52."),
    ("what is 5 plus 7", "5 plus 7 is 12."),
    ("what is twenty five plus seventeen", "25 plus 17 is 42."),
    ("convert 10 miles to kilometers", "10 miles are about 16.09 kilometers."),
    ("350 fahrenheit in celsius", "350 degrees Fahrenheit is about 176.67 degrees Celsius."),
    ("how many grams in a cup", "I can't turn cups into grams: one measures volume and the other weight."),
)


def test_conversions_and_sums_are_answered_without_the_chat_model(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores={"calculator": 0.97, "none": 0.03})
    app, cfg = _make_routed_app(tmp_path, local, client, decisions_cfg={"router": "gemini-decision-2", "routes": ["calculator"]})
    replies: list[Any] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, (text, _) in enumerate(PHRASINGS):
                    await s.send({"type": "turn.start", "turn_id": f"c-{n}", "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert replies == [said for _, said in PHRASINGS]
    assert local.requests == []
    assert len(client.calls) == len(PHRASINGS)


def test_plus_between_numbers_is_one_sum_and_elsewhere_still_two_requests() -> None:
    assert not is_compound("what is 5 plus 7")
    assert not is_compound("what is twenty five plus seventeen")
    assert is_compound("set a timer for 5 plus play some jazz")
    assert is_compound("turn on the light plus 2 other things")


def test_a_person_who_is_asked_to_think_first_is_not_given_the_answer(tmp_path: Path) -> None:
    """The decision model picks the calculator all the same, and the chat model would ask it if it were offered."""
    wondering = "what is 7 times 8"
    local = FakeLLM(("calculator", {"question": wondering}))
    client = FakeDecisionClient(scores={"calculator": 0.97, "none": 0.03})
    app, cfg = _make_routed_app(tmp_path, local, client, decisions_cfg={"router": "gemini-decision-2", "routes": ["calculator"]},
                                people={"Alice": {"ask_first": True}})
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for turn_id, text in (("w", wondering), ("p", "convert 10 miles to kilometers")):
                    await s.send({"type": "turn.start", "turn_id": turn_id, "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ASK_FIRST_PROMPT in local.requests[0]["messages"][0]["content"]
    assert "calculator" not in local.requests[0]["tools"]
    assert replies[0] == f"local heard: {wondering}"


def test_code_answers_again_once_nothing_asks_them_to_think_first(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores={"calculator": 0.97, "none": 0.03})
    app, cfg = _make_routed_app(tmp_path, local, client, decisions_cfg={"router": "gemini-decision-2", "routes": ["calculator"]},
                                people={"Alice": {"ask_first": True}})
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "c", "input": "text", "text": "convert 10 miles to kilometers"})
                replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert replies == ["10 miles are about 16.09 kilometers."]
    assert local.requests == []


def test_a_call_nobody_offered_is_refused_on_such_a_turn() -> None:
    ctx = SimpleNamespace(assistant=SimpleNamespace(thinking_first=True), outside=TurnOutside())
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    result = dispatch_skill(CALCULATOR_SKILL, {"question": "what is 7 times 8"}, ctx, decision=decision)  # type: ignore[arg-type]
    assert result.status is SkillStatus.REFUSED and result.value is None
    ctx.assistant.thinking_first = False
    assert dispatch_skill(CALCULATOR_SKILL, {"question": "what is 7 times 8"}, ctx, decision=decision).value == "7 times 8 is 56."  # type: ignore[arg-type]
