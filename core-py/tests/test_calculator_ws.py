"""Conversions and sums through the real core: the decision model picks, code answers, no chat model is called."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.skill_router import is_compound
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
