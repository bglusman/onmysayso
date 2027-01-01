"""``reply.text.hosted_voice``: the core says which pieces of a reply may be spoken by a hosted voice, and no other piece may.

Through the real endpoint; only the model is a script.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from household.brain import _BrainAnnounceHost
from household.decisions import HostedVoiceFacts, decide, unwrap_decision
from household.timers import PersistentTimerScheduler
from test_context_private import ALICE, SECRET, House, ScriptedModel, join, say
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


# ------------------------------------------------------------------ policy ``hosted_voice``

def _script(tmp_path: Path, lua: str) -> dict[str, Any]:
    (tmp_path / "hv.lua").write_text(lua, encoding="utf-8")
    return {"dir": str(tmp_path), "decisions": {"hosted_voice": {"engine": "lua", "file": "hv.lua"}}}


NEVER = "function decide(facts)\n    return { allowed = false }\nend\n"
NOT_NOTICES = 'function decide(facts)\n    if facts.notice then\n        return { allowed = false }\n    end\n    return delegate("builtin", facts)\nend\n'


def test_the_default_answer_of_hosted_voice_is_that_of_hosted_allowed() -> None:
    for said in (True, False):
        facts = HostedVoiceFacts(caps=0, guest=False, notice=False, hosted_allowed=said)
        assert unwrap_decision(decide("hosted_voice", facts)).allowed is said


@pytest.mark.parametrize("lua", [NEVER, "function decide(facts)\n    return { allowed = 'yes' }\nend\n"])
def test_a_household_that_says_no_or_a_broken_script_marks_nothing(tmp_path: Path, lua: str) -> None:
    house = House(tmp_path, policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, "hello there"))

    house.run(case)


# ------------------------------------------------------------------ ``notify.hosted_voice``

class _SetsTimers(ScriptedModel):
    """Also takes what the core adds when a request must end in a tool call."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any) -> Any:
        return super().chat(messages, tools, cancel=cancel)


def _timer_house(tmp_path: Path, said: str, name: str = "", **raw: Any) -> House:
    house = House(tmp_path, **raw)
    house.local = house.brain._local_llm = _SetsTimers("local")
    house.local.script[said] = ("set_timer", {"seconds": 1, **({"label": name} if name else {})})
    return house


async def _rung(s: _WSSession, said: str) -> dict[str, Any]:
    await say(s, said)
    return (await s.until("notify"))[-1]


@pytest.mark.parametrize("name,marked", [("", True), ("pasta", False)])
def test_a_timer_is_marked_only_when_nobody_named_it(tmp_path: Path, name: str, marked: bool) -> None:
    said = "start the countdown"
    house = _timer_house(tmp_path, said, name)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            note = await _rung(s, said)
            assert (note.get("hosted_voice") is True) is marked, note

    house.run(case)


@pytest.mark.parametrize("lua", [NEVER, NOT_NOTICES])
def test_a_household_can_keep_a_rung_timer_at_home(tmp_path: Path, lua: str) -> None:
    house = _timer_house(tmp_path, "start the countdown", policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert (await _rung(s, "start the countdown")).get("hosted_voice") is None

    house.run(case)


@pytest.mark.parametrize("kind,label,wall,marked", [
    ("alarm", "", "06:30", True), ("alarm", "dentist", "06:30", True), ("alarm", "dentist", "", False),
    ("reminder", "", "", True), ("reminder", "take the pills", "", False),
])
def test_a_ring_is_marked_only_when_it_says_no_words_of_anybody(tmp_path: Path, kind: str, label: str, wall: str, marked: bool) -> None:
    async def case() -> None:
        sent: list[m.Notify] = []

        class Conn:
            busy = False

            async def send_msg(self, msg: m.Notify) -> None:
                sent.append(msg)

        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        await sched.register_connection("d1", Conn(), owner=lambda: "alice")
        eid = sched.set_entry("d1", kind=kind, due_epoch=time.time(), label=label, owner="alice", wall_time=wall)
        await sched._try_fire(eid)
        await sched.shutdown()
        assert sent and (sent[0].hosted_voice is True) is marked, sent

    asyncio.run(case())


@pytest.mark.parametrize("carried,may,marked", [(False, True, True), (True, True, False), (False, False, False)])
def test_words_carried_over_from_an_earlier_turn_are_not_marked(carried: bool, may: bool, marked: bool) -> None:
    got: list[bool] = []

    class Sched:
        def queue_room_announcement(self, *_a: Any, hosted_voice: bool, **_kw: Any) -> None:
            got.append(hosted_voice)

    host = _BrainAnnounceHost(**{f.name: None for f in dataclasses.fields(_BrainAnnounceHost)} | {"_scheduler": Sched(), "_may_share": lambda: may})
    host.queue_to("d", object(), "office", "dinner", carried=carried)
    assert got == [marked]
