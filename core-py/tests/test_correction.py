"""Speech cannot be unsaid: when something already spoken turns out false, the core takes it back aloud."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from call_rig import ALICE, HomeAssistant, tool_results, voice_call  # noqa: E402
from household.action_facts import TurnFacts  # noqa: E402
from librarian_tools.outcome import Changed, Failed, Unsure  # noqa: E402

BOTH = "turn off the office lights and then the bedroom fan"
LIGHTS = ("call", "home_assistant", {"request": "turn off the office lights"})
FAN = ("call", "home_assistant", {"request": "turn off the bedroom fan"})
SAID = "Turning off the office lights. "
WHOOPS = "Oh, whoops, that didn't work for the office lights."
UNSURE = "I didn't hear back about the office lights."


def run(coro: Any) -> None:
    asyncio.run(asyncio.wait_for(coro, 60))


def model_for(*first: tuple[Any, ...], then: str) -> Any:
    def model(body: Any) -> list[tuple[Any, ...]]:
        return ([("text", then)] if then else []) if tool_results(body) else list(first)
    return model


class Home(HomeAssistant):
    """Fails (500) or answers too late for requests that contain a word."""

    def __init__(self, *, fails: str = "", late: str = "") -> None:
        self.fails, self.late = fails, late
        super().__init__()

    def _answer(self, method: str, path: str, body: Any) -> Any:
        if path == "/api/states":
            return [*super()._answer(method, path, body), {"entity_id": "fan.bedroom", "attributes": {"friendly_name": "Bedroom Fan"}},
                    {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Lights"}}]
        if "conversation" in path:
            if self.fails and self.fails in body["text"]:
                return 500, "boom"
            self.slow_s = 1.0 if self.late and self.late in body["text"] else 0.0
        return super()._answer(method, path, body)


def impatient(brain: Any) -> None:
    brain._home._ha.timeout = 0.3


async def said(tmp_path: Path, model: Any, ha: HomeAssistant, command: str = BOTH, **kw: Any) -> tuple[str, dict[str, Any]]:
    async with voice_call(tmp_path, model, ha=ha, before=impatient, **kw) as (call, _, _llm):
        return await call.say(command, voice=True), call.events[-1][1]


# ------------------------------------------------------------------------------------------ over the websocket


@pytest.mark.parametrize("then", [
    "I've turned off the office lights.", "", "The office lights are off. Good night!", "Sorry, that didn't work.",
    "Not a bad time for a nap.", "Let me know if there's anything else you may need.", "Anything else you need, I'm still here."])  # F1
def test_a_failure_is_told_by_the_core_whatever_the_model_writes(tmp_path: Path, then: str) -> None:
    async def case() -> None:
        text, done = await said(tmp_path / "a", model_for(("text", SAID), LIGHTS, then=then), Home(fails="lights"))
        assert text == SAID + WHOOPS and done["verbatim"] is True  # a voice client may not cut it off
        text, done = await said(tmp_path / "b", model_for(LIGHTS, then=then), Home(fails="lights"))
        assert text == "Sorry, that didn't work for the office lights." and done["verbatim"] is True  # nothing to take back

    run(case())


def test_after_a_timeout_it_only_says_it_is_not_sure(tmp_path: Path) -> None:
    async def case() -> None:
        text, _ = await said(tmp_path / "a", model_for(("text", SAID), LIGHTS, then="They are off."), Home(late="lights"))
        assert text == SAID + "Oh, whoops, " + UNSURE
        text, _ = await said(tmp_path / "b", model_for(LIGHTS, then="It didn't work."), Home(late="lights"))
        assert text == "Sorry, " + UNSURE

    run(case())


def test_of_several_actions_it_says_what_did_not_happen_and_what_did(tmp_path: Path) -> None:
    async def case() -> None:
        first = "Turning off the office lights and the bedroom fan. "
        text, _ = await said(tmp_path, model_for(("text", first), LIGHTS, FAN, then="Both are off."), Home(fails="fan"))
        assert text == first + "Oh, whoops, that didn't work for the bedroom fan. The office lights did change."

    run(case())


def test_a_later_success_on_another_device_does_not_hide_a_failure(tmp_path: Path) -> None:  # F2
    async def case() -> None:
        porch, kitchen = (("call", "home_assistant", {"request": f"turn off the {n}"}) for n in ("porch light", "kitchen lights"))
        text, _ = await said(tmp_path, model_for(porch, kitchen, then="I've turned off the porch light."), Home(fails="porch"),
                             "turn off the porch light and the kitchen lights")
        assert text == "Sorry, one of those didn't work. The kitchen lights did change."

    run(case())


def test_a_call_that_was_no_good_is_not_held_against_a_better_one(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        tries = len(tool_results(body))
        return [("text", "Your timer is on.")] if tries == 3 else [[("call", "start_timer", {}), ("call", "set_timer", {}),
                                                                    ("call", "set_timer", {"seconds": 60})][tries]]

    async def case() -> None:
        assert (await said(tmp_path, model, Home(), "set a timer for a minute"))[0] == "Your timer is on."
        text, _ = await said(tmp_path / "never", model_for(("text", "Setting it. "), ("call", "set_timer", {}), then="It is set."), Home(), "a timer")
        assert text == "Setting it. Oh, whoops, that didn't work. It is set."  # the plain fact first, then the model

    run(case())


def test_a_refused_change_is_a_failure(tmp_path: Path) -> None:
    async def case() -> None:
        door = ("call", "home_assistant", {"request": "unlock the front door"})
        text, _ = await said(tmp_path, model_for(("text", "Unlocking it. "), door, then="It's open."), Home(), "open up, please", caps=None)
        assert text == "Unlocking it. Oh, whoops, I may not control locks and covers on this turn."

    run(case())


def test_a_success_is_not_corrected(tmp_path: Path) -> None:
    async def case() -> None:
        text, done = await said(tmp_path, model_for(("text", SAID), LIGHTS, then="They are off."), Home())
        assert text == SAID + "They are off." and "verbatim" not in done

    run(case())


def test_a_second_try_that_works_is_not_corrected_either(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        results = tool_results(body)
        if len(results) == 1:
            ha.fails = ""
        return [("text", "They are off.")] if len(results) == 2 else [("text", SAID if not results else "Once more. "), LIGHTS]

    ha = Home(fails="lights")

    async def case() -> None:
        assert (await said(tmp_path, model, ha))[0] == SAID + "Once more. They are off."

    run(case())


def test_the_correction_comes_even_when_the_model_breaks_down(tmp_path: Path) -> None:
    def model(body: Any) -> Any:
        if tool_results(body):
            raise RuntimeError("the model server died")
        return [("text", SAID), LIGHTS]

    async def case() -> None:
        assert (await said(tmp_path, model, Home(fails="lights")))[0] == SAID + WHOOPS

    run(case())


def test_the_word_limit_does_not_cut_the_correction(tmp_path: Path) -> None:
    async def case() -> None:
        long = "It is a quarter past nine on a cold and rather windy evening " * 4 + "now. "
        text, done = await said(tmp_path, model_for(("text", long + SAID), LIGHTS, then="Good night."), Home(fails="lights"))
        assert text == long + SAID + WHOOPS and done["verbatim"] is True

    run(case())


@pytest.mark.parametrize("fails,note", [(True, WHOOPS), (False, "Oh, whoops, I didn't hear back about that.")])
def test_an_interrupted_turn_leaves_the_failure_for_the_next_answer(tmp_path: Path, fails: bool, note: str) -> None:
    """Cut short after "Turning it off.": once the failure is known, or while the call is still out."""
    async def case() -> None:
        kept: list[Any] = []
        gone = asyncio.Event()
        loop = asyncio.get_running_loop()

        def model(body: Any) -> list[tuple[Any, ...]]:
            said = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            if said != BOTH:
                return [("text", "Let me think.")]
            if tool_results(body):
                asyncio.run_coroutine_threadsafe(gone.wait(), loop).result(10)  # the user speaks before it has answered
                return [("text", "Sorry.")]
            return [("text", SAID), LIGHTS]
        ha = Home(fails="lights") if fails else Home(late="lights")
        async with voice_call(tmp_path, model, ha=ha, before=kept.append) as (call, _, llm):
            await call._send({"type": "turn.start", "turn_id": "x", "input": "text", "text": BOTH, "speaker": {"account": ALICE},
                              "listening_mode": "always"})
            await asyncio.sleep(0.5)
            await call._send({"type": "turn.cancel", "turn_id": "x"})
            while (await call._recv())["type"] != "reply.done":
                pass
            gone.set()
            await asyncio.sleep(0.8)
            await call.say("did that work", voice=True)
            assert SAID + note in json.dumps(llm.seen[-1][2]["messages"], ensure_ascii=False)

    run(case())


@pytest.mark.parametrize("hint,visibility,no_store", [(None, "household", False), ("private", "person", False), ("off_the_record", "person", True)])
def test_the_note_of_an_interrupted_turn_is_as_private_as_the_turn(
        tmp_path: Path, hint: str | None, visibility: str, no_store: bool) -> None:  # F15
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, model_for(("text", SAID), LIGHTS, then="ok"), ha=Home(late="lights"), before=kept.append) as (call, _, _llm):
            await call._send({"type": "turn.start", "turn_id": "x", "input": "text", "text": BOTH, "speaker": {"account": ALICE},
                              **({"privacy_hint": hint} if hint else {})})
            await asyncio.sleep(0.5)
            await call._send({"type": "turn.cancel", "turn_id": "x"})
            while (await call._recv())["type"] != "reply.done":
                pass
            state = next(iter(kept[0]._sessions.values()))
            turns = [t for h in state.histories.values() for t in h._turns]
            assert [(t.visibility, t.no_store) for t in turns] == [(visibility, no_store)] and "hear back" in turns[0].reply_text

    run(case())


# ------------------------------------------------------------------------------------------ the wording


def test_it_names_nothing_that_was_not_said_in_this_turn_already() -> None:
    lamp = Failed("error: no", name="Dana's Lamp", named="Dana's Lamp didn't change")
    for command, spoken, expected in (
            ("turn off my lamp", "Turning it off. ", "Oh, whoops, that didn't work."), ("turn off Dana's lamp", "", "Sorry, Dana's Lamp didn't change."),
            ("make it dark", "Turning off Dana's lamp. ", "Oh, whoops, Dana's Lamp didn't change.")):
        facts = TurnFacts(command, True, spoken=spoken)
        facts.add("home_assistant", {}, lamp)
        assert facts.report() == expected


def test_failed_unsure_and_done_together_each_once() -> None:
    facts = TurnFacts("turn it all off", True, step=1)
    for i, out in enumerate((Failed("a"), Failed("b"), Unsure("c"), Changed("d"), Changed("e", "the timer is set"))):
        facts.add("home_assistant", {"request": str(i)}, out)
    assert facts.report() == "Sorry, two of those didn't work. I'm not sure one of those went through. Part of it did go through. The timer is set."
