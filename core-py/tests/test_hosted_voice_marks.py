"""``reply.text.hosted_voice``: the core says which pieces of a reply may be spoken by a hosted voice, and no other piece may.

Through the real endpoint; only the model is a script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_context_private import ALICE, SECRET, House, join, say
from test_gateway_ws import _WSSession


async def marks(s: _WSSession, text: str, hint: str | None = None, *, account: str | None = None) -> list[bool]:
    """One turn: for each piece of the reply, whether it was marked."""
    seen: list[bool] = []
    until = s.until

    async def watched(type_: str, *a, **k):
        msgs = await until(type_, *a, **k)
        seen.extend(x.get("hosted_voice") is True for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")
        return msgs

    s.until = watched  # type: ignore[method-assign]
    try:
        await say(s, text, hint, account=account)
    finally:
        s.until = until  # type: ignore[method-assign]
    assert seen, "the turn had a reply"
    return seen


def test_an_ordinary_adult_turn_is_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert all(await marks(s, "hello there"))

    house.run(case)


@pytest.mark.parametrize("text,hint", [
    ("hello there", "private"), ("hello there", "off_the_record"), ("hello there", "guest"),
    ("keep this private, hello there", None), ("off the record, hello there", None),
])
def test_a_private_off_the_record_or_guest_turn_is_not_marked(tmp_path: Path, text: str, hint: str | None) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, text, hint))

    house.run(case)


@pytest.mark.parametrize("hint", ["private", "off_the_record"])
def test_a_normal_turn_whose_prompt_holds_private_content_is_not_marked(tmp_path: Path, hint: str) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, hint)
            assert not any(await marks(s, "what did I just say"))
            assert SECRET in house.local.turns[-1][0], "positive control: this turn's prompt carries the private one"

    house.run(case)


def test_a_speaker_who_may_not_use_hosted_models_is_not_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            assert all(await marks(s, "hello there", account=ALICE)), "positive control"
            assert not any(await marks(s, "hello there", "restricted", account=ALICE))

    house.run(case)
