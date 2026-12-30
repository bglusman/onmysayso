"""A slow tool with nothing said yet: the core speaks one short line itself, and never one that claims a result."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import ALICE, HomeAssistant, tool_results, voice_call

from household.config import parse_config
from household.questions import FIRST_REPLIES
from household.wait_line import LINES

OWNER = "Okay, turn on the office lights, then wait five seconds, then turn them off again."
RESULT = "I've turned on the office lights, waited five seconds, and then turned them off."
ON, OFF = 'call("home_assistant", {request = "turn on the office lights"})', 'call("home_assistant", {request = "turn off the office lights"})'


def program(seconds: float = 2) -> str:
    return f'{ON}\nsleep({seconds:g})\n{OFF}\nprint("done")'


def model_for(*calls: tuple[Any, ...], text: str = "", result: str = RESULT) -> Any:
    """A model like the local one: it calls its tools without a word (or with ``text``), then reports."""
    def model(body: Any) -> list[tuple[Any, ...]]:
        if tool_results(body):
            return [("call", "no_action", {}) if body.get("tool_choice") else ("text", result)]
        return [*([("text", text)] if text else []), *calls]
    return model


def run(coro: Any) -> None:
    asyncio.run(asyncio.wait_for(coro, 60))


def slow_home(seconds: float) -> HomeAssistant:
    ha = HomeAssistant()
    ha.slow_s = seconds
    return ha


SWITCH = ("call", "home_assistant", {"request": "turn on the office lights, then turn them off"})


# ------------------------------------------------------------------------------------------ over the websocket


def test_a_program_that_waits_gets_a_general_line_at_once_and_the_result_after(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": program(3)})), programs={}) as (call, ha, _llm):
            said = await call.say(OWNER, voice=True)
            assert len(call.waits) == 1 and call.waits[0].strip() in LINES
            assert call.at(call.waits[0]) < 0.9 < 3.0 < call.at("I've turned on")  # sooner than the second a slow tool gets
            assert said == RESULT  # the line is no part of the reply, so it is not repeated and costs none of its words
            assert ha.asked == ["turn on the office lights", "turn off the office lights"]

    run(case())


def test_a_program_of_short_waits_is_timed_like_any_slow_tool(tmp_path: Path) -> None:
    async def case() -> None:
        code = "for i = 1, 6 do sleep(0.4) end"
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": code}), result="I waited."), programs={}) as (call, _, _llm):
            assert await call.say(OWNER, voice=True) == "I waited."
            assert len(call.waits) == 1 and 0.9 < call.at(call.waits[0]) < 1.6

    run(case())


def test_a_slow_tool_gets_a_line_after_a_second_and_a_fast_one_gets_none(tmp_path: Path) -> None:
    async def case() -> None:
        ha = slow_home(2.0)
        async with voice_call(tmp_path, model_for(SWITCH), ha=ha) as (call, _, _llm):
            assert await call.say(OWNER, voice=True) == RESULT
            assert len(call.waits) == 1 and call.waits[0].strip() in LINES
            assert 0.9 < call.at(call.waits[0]) < 1.6 < call.at("I've turned on")
            ha.slow_s = 0.3
            assert await call.say(OWNER, voice=True) == RESULT and call.waits == []

    run(case())


def test_a_program_that_fails_at_once_is_not_announced(tmp_path: Path) -> None:
    async def case() -> None:
        code = program(5) + "\nthis is not lua"
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": code}), result="That did not work."), programs={}) as (call, ha, _llm):
            assert await call.say(OWNER, voice=True) == "Sorry, that stopped before it was finished. That did not work." and call.waits == [] and ha.asked == []

    run(case())


def test_the_delay_is_configurable_and_zero_turns_it_off(tmp_path: Path) -> None:
    async def case(after: float, expected: int) -> None:
        async with voice_call(tmp_path / str(after), model_for(SWITCH), ha=slow_home(0.8), wait_line_after_s=after) as (call, _, _llm):
            await call.say(OWNER, voice=True)
            assert len(call.waits) == expected

    run(case(0.3, 1))
    run(case(0, 0))


def test_a_program_wait_is_silent_too_when_it_is_off(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": program(1)})), programs={},
                              wait_line_after_s=0) as (call, _, _llm):
            await call.say(OWNER, voice=True)
            assert call.waits == []

    run(case())


def test_at_most_one_line_in_a_turn(tmp_path: Path) -> None:
    async def case() -> None:
        def model(body: Any) -> list[tuple[Any, ...]]:
            return [("text", RESULT)] if len(tool_results(body)) >= 3 else [SWITCH, SWITCH] if tool_results(body) else [SWITCH]
        async with voice_call(tmp_path, model, ha=slow_home(1.2), wait_line_after_s=0.3) as (call, _, _llm):
            await call.say(OWNER, voice=True)
            assert len(call.waits) == 1

    run(case())


def test_several_tools_that_are_slow_together_get_the_line(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(SWITCH, SWITCH, SWITCH), ha=slow_home(0.6)) as (call, _, _llm):
            await call.say(OWNER, voice=True)
            assert len(call.waits) == 1 and 0.9 < call.at(call.waits[0]) < 1.7

    run(case())


def test_no_line_when_the_model_spoke_first(tmp_path: Path) -> None:
    async def case() -> None:
        calls = ("call", "run_program", {"code": program(2)})
        async with voice_call(tmp_path, model_for(calls, text="Turning on the office lights."), programs={}) as (call, _, _llm):
            said = await call.say(OWNER, voice=True)
            assert said.startswith("Turning on the office lights. ") and call.waits == []

    run(case())


def test_a_client_that_is_not_a_voice_call_gets_no_line(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": program(2)})), programs={}) as (call, _, _llm):
            assert await call.say(OWNER) == RESULT and call.waits == []

    run(case())


def test_no_line_while_a_game_is_on(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []

        def model(body: Any) -> list[tuple[Any, ...]]:
            return [("text", RESULT)] if tool_results(body) else [("call", "run_program", {"code": program(1.5)})]
        async with voice_call(tmp_path, model, programs={}, before=kept.append) as (call, ha, _llm):
            assert await call.say("Would you like to play a game of questions?", voice=True) in FIRST_REPLIES
            # The game takes a player's words itself; force the turn past it to the model, which starts a slow tool.
            from household.questions import RoomQuestions
            original = RoomQuestions.command
            RoomQuestions.command = lambda self, *a, **k: None  # type: ignore[method-assign]
            try:
                await call.say(OWNER, voice=True)
            finally:
                RoomQuestions.command = original  # type: ignore[method-assign]
            assert len(ha.asked) == 2 and call.waits == []

    run(case())


def test_the_plain_command_route_gets_the_line_too(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(), ha=slow_home(1.8)) as (call, _, llm):
            assert await call.say("turn off the office lights", voice=True) == "Turned off the Office Lights."
            assert len(call.waits) == 1 and call.waits[0].strip() in LINES and llm.seen == []

    run(case())


def test_the_model_knows_the_line_was_said_but_later_turns_do_not_see_it(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": program(1.5)})), programs={}) as (call, _, llm):
            await call.say(OWNER, voice=True)
            line = call.waits[0].strip()
            asked = [msg for msg in llm.seen[-1][2]["messages"] if msg.get("tool_calls")]
            assert [msg["content"] for msg in asked] == [line]
            await call.say("how are you today", voice=True)
            later = json.dumps(llm.seen[-1][2]["messages"][0])
            assert "waited five seconds" in later and line not in later  # it would learn to write it every time

    run(case())


def test_a_timer_due_while_the_program_waits_is_announced(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, model_for(("call", "run_program", {"code": program(3)})), programs={},
                              before=kept.append) as (call, _, _llm):
            await call.say("office lights on", voice=True)  # an attested turn, so the timer has its owner in the call
            state = next(iter(kept[0]._sessions.values()))
            kept[0].timers.set_timer("gw", 1, "pasta", owner=state.delivery_owner)
            await call.say(OWNER, voice=True)
            assert call.at(call.waits[0]) < call.at("pasta") < 2.5 < call.at("I've turned on")

    run(case())


@pytest.mark.parametrize("after", [0.2, 0.8])  # cancelled after the line, and before it was due
def test_a_cancelled_turn_says_nothing_more(tmp_path: Path, after: float) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, model_for(SWITCH), ha=slow_home(1.5), wait_line_after_s=after) as (call, _, _llm):
            await call._send({"type": "turn.start", "turn_id": "x", "input": "text", "text": OWNER, "speaker": {"account": ALICE},
                              "listening_mode": "always"})
            await asyncio.sleep(0.5)
            await call._send({"type": "turn.cancel", "turn_id": "x"})
            seen, until = [], time.monotonic() + 1.8
            while (left := until - time.monotonic()) > 0:
                try:
                    seen.append(json.loads((await asyncio.wait_for(call._out.get(), left))["text"]))
                except TimeoutError:
                    break
            done = next(i for i, msg in enumerate(seen) if msg["type"] == "reply.done")
            assert seen[done]["reason"] == "cancelled" and not [msg for msg in seen[done:] if msg["type"] == "reply.text"]
            assert len([msg for msg in seen if msg.get("interim")]) == (1 if after == 0.2 else 0)

    run(case())


# ------------------------------------------------------------------------------------------ what it says


def test_the_lines_are_long_enough_to_be_spoken_early() -> None:
    from onmysayso_voice.transport.reply_budget import early_sentence
    for line in LINES:
        assert early_sentence(line + " ", 40) == line and len(line.split()) <= 5


@pytest.mark.parametrize("bad", [-1, "soon", True, float("nan"), float("inf")])
def test_a_bad_delay_is_a_startup_error(bad: Any, tmp_path: Path) -> None:
    raw = {"version": 1, "state_dir": str(tmp_path), "devices": [], "llm": {"url": "http://127.0.0.1:1/v1", "model": "x"},
           "ha": {"url": "http://127.0.0.1:1", "dry_run": True}}
    assert parse_config(raw, environ={}).wait_line_after_s == 1.0
    with pytest.raises(ValueError, match="wait_line_after_s"):
        parse_config({**raw, "wait_line_after_s": bad}, environ={})


def test_a_look_up_keeps_its_own_filler_in_the_reply(tmp_path: Path, monkeypatch: Any) -> None:
    """The filler is part of the reply, so a voice client hears it whether or not it speaks early."""
    from onmysayso_tools.tools import BY_NAME

    async def case() -> None:
        monkeypatch.setattr(BY_NAME["web_search"], "fn", lambda ctx, args: "a result")
        async with voice_call(tmp_path, model_for(("call", "web_search", {"query": "x"}), result="Here it is.")) as (call, _, _llm):
            assert await call.say("what is new in the world", voice=True) == "Let me look that up. Here it is." and call.waits == []

    run(case())


@pytest.mark.parametrize(("seconds", "waits"), [(2.0, 0), (5.0, 1)])
def test_what_is_heard_when_it_works_gets_no_line_unless_it_takes_really_long(tmp_path: Path, seconds: float, waits: int) -> None:
    """A line such as "Okay, working on that." before every song is one too many."""
    class SlowSearch(HomeAssistant):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            if "music_assistant/search" in path:
                time.sleep(seconds)
            return super()._answer(method, path, body)

    async def case() -> None:
        async with voice_call(tmp_path, model_for(("call", "media", {"action": "play", "query": "Heavy Water"}), result="Playing."),
                              ha=SlowSearch(), music={"backend": "music_assistant"}, turn_deadline_s=20) as (call, ha, _llm):
            await call.say("play Heavy Water", voice=True)
            assert any("play_media" in path for _, path, _ in ha.seen)
            assert len(call.waits) == waits

    run(case())
