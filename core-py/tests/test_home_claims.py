"""What is said about a device is true. A house with real state, and a model as bad as the real one was: it answers
without a tool and ignores being made to choose. Judged by the light and by whether what was said is so."""

from __future__ import annotations

import asyncio
import functools
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from call_rig import HouseThatKnows, Library, tool_results, voice_call  # noqa: E402
from household import brain  # noqa: E402
from household.action_facts import NO_ACTION, declines  # noqa: E402
from household.home_route import switch_directive  # noqa: E402
from household.memory_view import FOLLOW_S, ConnectionHistory, HistoryTurn  # noqa: E402
from onmysayso_memory.memory import Viewer  # noqa: E402
from onmysayso_tools import home as home_mod  # noqa: E402
from onmysayso_tools.ha import OFFICE_LIGHT, HaClient, abilities  # noqa: E402
from onmysayso_tools.home import HomeTool, say_name, state_sentence  # noqa: E402
from onmysayso_tools.ha import Device  # noqa: E402
from onmysayso_tools.outcome import Untried  # noqa: E402

LIGHT = "light.office_spots"


def user_said(body: Any) -> str:
    return next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")


def classifies(body: Any) -> bool:
    return body["messages"][0]["content"].startswith("Classify")


def bad_model(answers: dict[str, str], asks: dict[str, str] | None = None, *, after: str = "Done.") -> Any:
    """Says ``answers[what was said]`` and never calls a tool, also when made to choose. ``asks``: how it classifies a request (none:
    it does not manage that either and writes prose)."""
    def model(body: Any) -> list[tuple[Any, ...]]:
        if classifies(body):
            found = next((a for q, a in (asks or {}).items() if q in json.loads(user_said(body))["user"]), None)
            return [("text", found or "The user wants something.")]
        return [("text", after if tool_results(body) else answers[user_said(body)])]
    return model


def talk(tmp_path: Path, model: Any, *commands: str, ha: HouseThatKnows | None = None, **kw: Any) -> Any:
    """Every reply, the house, and the model's requests, a list for each turn."""
    async def case() -> Any:
        async with voice_call(tmp_path, model, ha=ha or HouseThatKnows(), **kw) as (call, home, llm):
            said, seen = [], []
            for command in commands:
                before = len(llm.seen)
                said.append(await call.say(command, voice=True))
                seen.append([b for _, _, b in llm.seen[before:]])
            return said, home, seen
    return asyncio.run(asyncio.wait_for(case(), 60))


def light(state: str, level: int | None = None) -> HouseThatKnows:
    ha = HouseThatKnows()
    ha.devices[LIGHT][1] = state
    ha.devices[LIGHT][2]["brightness"] = None if level is None else round(level * 2.55)
    return ha


# ------------------------------------------------------------------------------------------ one request, no conversation

SET = '{"asks": "change", "request": "set the office light to %d%% brightness"}'


@pytest.mark.parametrize("command,claim,level", [
    # Put as questions: a plain "set the office light to 50%" is the lights skill's, which needs no model.
    ("I was telling you to set the office light to 50%", "The office light is already on, so there's nothing to do.", 50),
    ("I was telling you to set the office light to 10%", "I can only turn it on or off.", 10),
    ("I was telling you to make the office a bit dimmer", "It's already at 10 percent.", 40)])
@pytest.mark.parametrize("state", ["on", "off"])
def test_a_change_the_model_only_talks_about_is_made(tmp_path: Path, command: str, claim: str, level: int, state: str) -> None:
    said, ha, _ = talk(tmp_path, bad_model({command: claim}, {command: SET % level}), command, ha=light(state, 80 if state == "on" else None))
    assert said == ["Done."] and ha.devices[LIGHT][1] == "on" and round(ha.devices[LIGHT][2]["brightness"] / 2.55) == level


@pytest.mark.parametrize("state,truth", [("on", "The office lights are on, at 80 percent brightness."), ("off", "The office lights are off.")])
@pytest.mark.parametrize("question", ["Is the office light on?", "What is the state of the office light?"])
def test_a_question_about_a_state_is_answered_from_the_house(tmp_path: Path, state: str, truth: str, question: str) -> None:
    wrong = "It's off." if state == "on" else "It's on."
    said, ha, _ = talk(tmp_path, bad_model({question: wrong}, {question: '```json\n{"asks": "state"}\n```'}), question,
                       ha=light(state, 80 if state == "on" else None))
    assert said == [truth] and ha.asked == []  # read from the states API, not asked in a sentence


@pytest.mark.parametrize("command", ["I was telling you to set the office light to 50%", "Is the office light on?", "I was telling you to make the office a bit dimmer"])
def test_a_model_that_manages_nothing_at_all_is_not_heard(tmp_path: Path, command: str) -> None:
    said, ha, _ = talk(tmp_path, bad_model({command: "It's already off, so there's nothing to do."}), command, ha=light("on", 80))
    assert said == ["I haven't changed anything. The office lights are on, at 80 percent brightness."] and ha.asked == []


def test_a_false_answer_is_not_saved_by_no_action(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        return [("text", '{"asks": "state"}')] if classifies(body) else [("call", NO_ACTION, {})] if body.get("tool_choice") else [("text", "It's off.")]
    said, _, seen = talk(tmp_path, model, "is the office light on", ha=light("on", 80))
    assert said == ["The office lights are on, at 80 percent brightness."] and len(seen[0]) == 2


def test_the_request_is_classified_once_in_a_turn(tmp_path: Path) -> None:
    command = "I was telling you to set the office light to 50%"
    model = bad_model({command: "Done."}, {command: '{"asks": "change", "request": "is the office light on"}'})  # a question: it changes nothing
    said, ha, seen = talk(tmp_path, model, command, ha=light("on", 80))
    assert said == ["I haven't changed anything. The office lights are on, at 80 percent brightness."] and ha.asked == []
    assert [classifies(b) for b in seen[0]].count(True) == 1


def test_on_the_last_step_too_a_false_answer_is_not_said(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(brain, "HouseholdAgent", functools.partial(brain.HouseholdAgent, max_steps=1))
    said, _, _ = talk(tmp_path, bad_model({"is the office light on": "It's off."}), "is the office light on", ha=light("on", 80))
    assert said == ["I haven't changed anything. The office lights are on, at 80 percent brightness."]


def test_a_model_that_goes_on_talking_instead_of_choosing_is_cut_short(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if classifies(body):
            return [("text", "?")]
        return [("text", "It's off. " * 20), ("call", NO_ACTION, {})] if body.get("tool_choice") else [("text", "It's off.")]
    assert talk(tmp_path, model, "is the office light on", ha=light("on", 80))[0] == [
        "I haven't changed anything. The office lights are on, at 80 percent brightness."]


def test_without_a_state_it_only_says_that_nothing_was_done(tmp_path: Path) -> None:
    ha = light("on")
    ha.fail["/api/states/"] = (500, "boom")
    said, _, _ = talk(tmp_path, bad_model({"is the office light on": "It's off."}, {"office": '{"asks": "state"}'}), "is the office light on", ha=ha)
    assert said == ["Sorry, I haven't done or checked anything for that."]


def test_a_slow_house_does_not_hold_the_turn_up(tmp_path: Path, monkeypatch: Any) -> None:
    class Slow(HouseThatKnows):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            if path.startswith("/api/states/"):
                time.sleep(2)
            return super()._answer(method, path, body)
    monkeypatch.setattr(home_mod, "READ_WITHIN_S", 0.2)
    started = time.monotonic()
    talk(tmp_path, bad_model({"is the office light on": "It's off."}), "is the office light on", ha=Slow())
    assert time.monotonic() - started < 1.8


def test_the_request_made_for_the_model_is_only_about_the_devices_of_the_turn(tmp_path: Path) -> None:
    command = "I was telling you to set the office light to 50%"
    for i, other in enumerate(("turn on the kitchen lights", "turn on the office lights and the kitchen lights", "turn on something", "unlock the front door",
                               "turn on the office light and open the sunroom shade")):
        said, ha, _ = talk(tmp_path / str(i), bad_model({command: "Done."}, {command: f'{{"asks": "change", "request": "{other}"}}'}), command, ha=light("on", 80))
        assert ha.asked == [] and said[0].startswith("I haven't changed anything."), other


@pytest.mark.parametrize("more", [" and lower the shade", " and everything else", ", then the fan"])
def test_nor_does_it_carry_more_than_those_devices(tmp_path: Path, more: str) -> None:
    _, ha, _ = talk(tmp_path, bad_model({"office light off, will you": "It is."}, {"office": json.dumps({"asks": "change", "request": f"turn off the office light{more}"})}),
                    "office light off, will you")
    assert ha.asked == []


@pytest.mark.parametrize("later", [
    "in ten minutes", "when I leave", "at 9", "if it is dark", "at nine", "at sunset", "at bedtime", "at night", "on Friday", "next week",
    "in 5 min", "ten minutes from now", "an hour from now", "in a sec", "at half past nine", "the moment I leave", "at dinner time",
    "in a bit", "in a little bit", "in a little", "in just a bit", "for a bit"])
def test_nor_does_it_do_at_once_what_was_asked_for_later(tmp_path: Path, later: str) -> None:
    command = f"turn off the office light {later}"
    _, ha, _ = talk(tmp_path, bad_model({command: "I will."}, {command: '{"asks": "change", "request": "turn off the office light"}'}), command)
    assert ha.asked == [] and ha.devices[LIGHT][1] == "on"
    _, ha, _ = talk(tmp_path / "now", bad_model({"I was telling you to make the office light at 50%": "It is."}, {"50": SET % 50}), "I was telling you to make the office light at 50%")
    assert ha.asked == [json.loads(SET % 50)["request"]]


@pytest.mark.parametrize("command", ["don't turn off the office light", "I didn't ask you to turn off the office light", "no, do not turn off the office light"])
def test_nor_what_was_forbidden(tmp_path: Path, command: str) -> None:
    _, ha, _ = talk(tmp_path, bad_model({command: "Okay."}, {command: '{"asks": "change", "request": "turn off the office light"}'}), command)
    assert ha.asked == []


@pytest.mark.parametrize("question", ["is the heat on", "is that oven on", "is it warm on the porch", "is it still raining"])
def test_a_question_about_something_else_is_not_answered_with_the_last_light(tmp_path: Path, question: str) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if classifies(body):
            return [("text", '{"asks": "state"}')]
        return [("text", "Yes, it is.")] if tool_results(body) else [("call", "home_assistant", {"request": "is the kitchen light off"})]
    said, _, _ = talk(tmp_path, model, "turn on the office lights", question)
    assert said[1] == "Yes, it is."


@pytest.mark.parametrize("text,own", [
    ("turn the light off", True), ("is the light on", True), ("turn that light off", True), ("no, I said turn it off", True), ("make it 40%", True),
    ("turn it off for me", True), ("turn it off, thank you", True), ("then turn it off", True), ("go ahead and turn it off", True),
    ("turn it all the way off", True), ("change it to 50%", True), ("turn it off in a bit", False), ("turn it on for a bit", False),
    ("is it warm on the porch", False), ("is it still raining", False), ("is it late", False), ("turn the fan off", False), ("turn it off at nine", False),
])
def test_a_follow_up_is_about_the_last_light_only_when_every_word_fits(text: str, own: bool) -> None:
    assert [d.entity_id for d in home_tool().find(text, last=(LIGHT,), allow_locks=False, allow_people=True)] == ([LIGHT] if own else [])


@pytest.mark.parametrize("command", [
    "There are no lights in the office off.", "No, I was telling you to turn the office light off.", "The office light is on. I'd like you to turn it to 50%.",
    "just set the office light to 50% a few minutes ago", "Can you make the office lights blue?", "could you please set the office light at 40 percent",
])
def test_ordinary_ways_to_ask_are_understood_to_the_last_word(command: str) -> None:
    tool = home_tool()
    light = [d for d in tool.devices if d.entity_id == LIGHT]
    assert light and tool.only_about(command, light)


def test_it_is_the_office_light_after_its_own_tool_too(tmp_path: Path) -> None:
    ha = HouseThatKnows({OFFICE_LIGHT: ["Office Lights", "on", {}]})

    def model(body: Any) -> list[tuple[Any, ...]]:
        if classifies(body):
            return [("text", "?")]
        dark = "dark" in user_said(body) and not tool_results(body)
        return [("call", "office_light", {"on": False})] if dark else [("text", "It's already on.")]
    said, _, _ = talk(tmp_path, model, "make it dark", "turn it on", ha=ha)
    assert "already" not in said[1]


def test_a_cover_is_never_moved_on_a_classification(tmp_path: Path) -> None:
    command = "raise the sunroom shade"
    said, ha, seen = talk(tmp_path, bad_model({command: "It's up."}, {command: '{"asks": "change", "request": "raise the sunroom shade"}'}), command)
    assert ha.asked == [] and said == ["I haven't changed anything. The sunroom shade is open."] and len(seen[0]) == 3


# ------------------------------------------------------------------------------------------ the conversation of the issue

CALL = [  # (said, what the model answered, the light before it)
    ("There are no lights in the office off.", "It sounds like you're saying the office light is off.", ("on", 80)),
    ("No, I was telling you to turn the office light off.", "It's already off, so there's nothing to do.", ("on", 80)),
    ("The office light is on. I'd like you to turn it to 50%.", "I don't have a way to set a light to a percentage.", ("on", 80)),
    ("that the office likes 10%.", "I don't have a way to set a light to a percentage.", ("on", 50)),
    ("just set it to 50% a few minutes ago", "I don't have a way to set a light to a percentage.", ("on", 10)),
    ("Turn it on.", "It's already on, so there's nothing to do.", ("off", None)),
    ("No it's not, it's off.", "I'm not finding an office light in the system right now.", ("off", None))]


@pytest.mark.parametrize("classified", [False, True])
def test_the_issues_conversation_is_true_from_end_to_end(tmp_path: Path, classified: bool) -> None:
    asks = {CALL[0][0]: '{"asks": "state"}', CALL[1][0]: '{"asks": "change", "request": "turn off the office light"}', CALL[2][0]: SET % 50,
            CALL[3][0]: SET % 10, CALL[4][0]: SET % 50, CALL[6][0]: '{"asks": "state"}'} if classified else {}
    after = {1: ("off", None), 2: ("on", 50), 3: ("on", 10), 4: ("on", 50)} if classified else {}
    model = bad_model({said: answer for said, answer, _ in CALL}, asks)

    async def case() -> None:
        async with voice_call(tmp_path, model, ha=HouseThatKnows()) as (call, ha, _):
            for i, (command, lie, (state, level)) in enumerate(CALL):
                ha.devices[LIGHT][1:] = [state, {**ha.devices[LIGHT][2], "brightness": level and round(level * 2.55)}]
                said = await call.say(command, voice=True)
                now, at = ha.devices[LIGHT][1], ha.devices[LIGHT][2].get("brightness")
                assert lie not in said, command
                for claim in re.findall(r"office lights are (on|off)", said):
                    assert claim == now, command
                if command == "Turn it on.":
                    assert (said, now) == ("Turned on the Office Lights.", "on")  # without the model
                elif i in after:
                    assert said == "Done." and (now, at and round(at / 2.55)) == after[i], command
                else:
                    assert f"The office lights are {state}" in said and now == state, command
    asyncio.run(asyncio.wait_for(case(), 60))


# ------------------------------------------------------------------------------------------ talk is talk


@pytest.mark.parametrize("command,answer", [
    ("Tell me a story about the office lights.", "The office lights were off. Someone was typing in the dark."),
    ("Why do office lights make people tired?", "Bright light late in the day keeps the body awake."),
    ("I like the office lights.", "Glad to hear it."), ("What does a fan do in an oven?", "It moves the hot air around.")])
def test_talk_that_mentions_a_device_is_answered_by_a_model_that_cannot_choose(tmp_path: Path, command: str, answer: str) -> None:
    said, ha, seen = talk(tmp_path, bad_model({command: answer}, {command: '{"asks": "talk"}'}), command)
    assert said == [answer] and ha.asked == [] and len(seen[0]) == 2


def test_no_action_may_be_written_too(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        return [("text", "`no_action`" if body.get("tool_choice") else "Glad to hear it.")]
    assert talk(tmp_path, model, "I like the office lights.")[0] == ["Glad to hear it."]
    assert declines(' "No_action". ') and not declines("no_action, the light is off") and not declines("")


def sets_when_made_to(body: Any) -> list[tuple[Any, ...]]:
    if classifies(body):
        return [("text", '{"asks": "change"}')]
    if tool_results(body):
        return [("text", "Your timer is set.")]
    return [("call", "set_timer", {"seconds": 300})] if body.get("tool_choice") else [("text", "The 5-minute timer is set.")]


def test_a_timer_that_is_only_claimed_is_set_after_all(tmp_path: Path) -> None:
    said, _, seen = talk(tmp_path, sets_when_made_to, "set a timer for five minutes", "how long is left")
    assert said[0] == "Your timer is set." and any("Timer set for 5 minutes" in r for b in seen[0] for r in tool_results(b))


@pytest.mark.parametrize("command", ["Set a timer for five minutes.", "Remind me when the wash is done.", "Cancel the timers."])
def test_a_timer_no_tool_was_called_for_is_not_claimed(tmp_path: Path, command: str) -> None:
    said, _, _ = talk(tmp_path, bad_model({command: "Done, that's taken care of."}, {command: '{"asks": "change"}'}), command)
    assert said == ["I haven't changed anything. There are no timers running." if "timer" in command
                    else "Sorry, I haven't done or checked anything for that."]


def test_a_reminder_for_a_time_is_set_without_the_model(tmp_path: Path) -> None:
    said, _, seen = talk(tmp_path, bad_model({}, {}), "Remind me in ten minutes.", "What reminders do I have?")
    assert said[0].startswith("Reminder at ") and said[1].startswith("You have 1 reminder: ") and seen[0] == []


@pytest.mark.parametrize("command", ["Is the alarm armed?", "Did the smoke alarm go off?", "Did you remind Sam?"])
def test_a_question_that_only_sounds_like_a_timer_gets_no_timers_for_an_answer(tmp_path: Path, command: str) -> None:
    said, _, _ = talk(tmp_path, bad_model({command: "I can't check that from here."}, {command: '{"asks": "state"}'}), command)
    assert "timer" not in said[0]


def test_a_question_about_a_timer_is_answered_from_the_timers(tmp_path: Path) -> None:
    ask = "How long is left on the pasta timer?"

    def model(body: Any) -> list[tuple[Any, ...]]:
        if user_said(body).startswith("set") and not tool_results(body):
            return [("call", "set_timer", {"seconds": 3000, "label": "pasta"})]
        return bad_model({ask: "About a minute."}, {ask: '{"asks": "state"}'})(body)
    said, _, _ = talk(tmp_path, model, ask, "set a pasta timer", ask)
    assert said[0] == "There are no timers running." and re.fullmatch(r"\d+ minutes( \d+ seconds)? left on the pasta timer\.", said[2])


def test_talk_about_timers_is_answered(tmp_path: Path) -> None:
    command = "Why do people call it an egg timer?"
    assert talk(tmp_path, bad_model({command: "It was made for boiling eggs."}, {command: '{"asks": "talk"}'}), command)[0] == [
        "It was made for boiling eggs."]


def test_a_turn_that_is_not_about_the_home_costs_nothing_also_after_one_that_was(tmp_path: Path) -> None:
    turns = ["thanks", "what time is it", "tell me a joke about cats", "who wrote that book"]
    said, ha, seen = talk(tmp_path, lambda body: [("text", "Fine.")], "turn on the office lights", *turns)
    assert said[1:] == ["Fine."] * 4 and [len(s) for s in seen] == [0, 1, 1, 1, 1]
    switched = next(i for i, (m, p, _) in enumerate(ha.seen) if m == "POST" and "conversation" in p)
    assert ha.seen[switched + 1:] == []  # the light was read before it was switched; no later turn asked the house anything
    assert all("Read from the home" not in s[0]["messages"][0]["content"] for s in seen[1:])


# ------------------------------------------------------------------------------------------ what "it" is


def test_a_follow_up_is_about_the_last_device(tmp_path: Path) -> None:
    lies = {"no it's not": "It is.", "is it still on": "No."}
    for i, (command, lie) in enumerate(lies.items()):
        said, _, seen = talk(tmp_path / str(i), bad_model(lies), "turn on the office lights", command)
        assert said[1] == "I haven't changed anything. The office lights are on, at 100 percent brightness.", (command, lie)
        assert "the office lights are on" in seen[1][0]["messages"][0]["content"]  # the model was told as well
    said, ha, seen = talk(tmp_path / "chain", bad_model(lies), "turn on the office lights", "is it still on", "turn it off", "turn them on")
    assert said[2:] == ["Turned off the Office Lights.", "Turned on the Office Lights."] and seen[2:] == [[], []] and ha.devices[LIGHT][1] == "on"
    said, ha, seen = talk(tmp_path / "level", bad_model({}), "turn on the office lights", "now 10%")
    assert said[1] == "Set the Office Lights to 10 percent." and seen[1] == [] and round(ha.devices[LIGHT][2]["brightness"] / 2.55) == 10


def test_it_is_no_longer_the_light_once_something_else_was_done(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        timer = "timer" in user_said(body) and not tool_results(body)
        return [("call", "set_timer", {"seconds": 60})] if timer else [("text", "Turning it off.")]
    said, ha, _ = talk(tmp_path, model, "turn on the office lights", "set a timer for a minute", "turn it off")
    assert said[2] == "Turning it off." and ha.asked == ["turn on the Office Lights"]
    said, ha, _ = talk(tmp_path / "later", model, "turn on the office lights", "good morning", "turn it off")
    assert ha.asked == ["turn on the Office Lights"]  # not at once, with a turn in between: that is for the model
    assert said[2] == "I haven't changed anything. The office lights are on, at 100 percent brightness."


@pytest.mark.parametrize("first", ["turn on the office lights", "good morning"])
def test_nor_after_a_turn_that_names_the_light_and_does_something_else(tmp_path: Path, first: str) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if classifies(body):
            return [("text", '{"asks": "talk"}')]
        timer = "minutes" in user_said(body) and not tool_results(body)
        return [("call", "set_timer", {"seconds": 600})] if timer else [("text", "Okay.")]
    said, ha, _ = talk(tmp_path, model, first, "remind me in 10 minutes about the office lights", "turn it off")
    assert said[2] == "Okay." and "turn off the office lights" not in [a.lower() for a in ha.asked] and ha.devices[LIGHT][1] == "on"


def test_nor_after_an_audiobook_the_core_started_without_the_model(tmp_path: Path) -> None:
    wants_light = bad_model({"turn it off": "Okay."}, {"turn it off": '{"asks": "change", "request": "turn off the office light"}'})
    library = Library()
    said, ha, _ = talk(tmp_path, wants_light, "turn on the office lights", "play me an audiobook", "turn it off", library=library)
    assert ha.asked == ["turn on the Office Lights"] and said[2] == "Okay."


def turn(devices: tuple[str, ...] | None, **kw: Any) -> HistoryTurn:
    return HistoryTurn("x", "y", **{"said_by": "Alice", "visibility": "household", "no_store": False, "guest": False, "devices": devices, **kw})


def test_how_long_and_for_whom_a_device_is_the_last_one() -> None:
    def last(*turns: HistoryTurn, local: bool = False) -> Any:
        history = ConnectionHistory()
        for t in turns:
            history.add(t)
        return history.last_devices(Viewer("Alice", local=local, guest=False))
    quiet, lamp = turn(None), turn(("light.a",))
    assert last(lamp) == (("light.a",), True) and last(lamp, quiet, quiet) == (("light.a",), False)
    assert last(lamp, quiet, quiet, quiet) == ((), False) == last() == last(turn(("light.a",), at=time.monotonic() - FOLLOW_S - 1))
    assert last(lamp, turn(())) == ((), True)  # something else was done since
    for private in ({"visibility": "person"}, {"no_store": True}, {"guest": True}):
        hidden = turn(("light.b",), **private)
        assert last(hidden) == ((), False) == last(lamp, hidden), private  # a hosted turn hears nothing of it, nor guesses past it
    assert last(turn(("light.b",), visibility="person"), local=True) == (("light.b",), True)


def test_it_needs_one_switchable_device() -> None:
    devices = [("Office Lights", "light"), ("Bedroom Fan", "fan"), ("Hall Thermostat", "climate")]
    for it, expected in (("Bedroom Fan", "bedroom fan"), ("Office Lights", None), ("", None), ("Hall Thermostat", None), ("Attic Lights", None)):
        ask = switch_directive("turn it off", devices, it=it)
        assert (ask.target if ask else None) == expected
    assert switch_directive("turn it off in an hour", devices, it="Bedroom Fan") is None


# ------------------------------------------------------------------------------------------ who may have a state read


def home_tool(ha: HouseThatKnows | None = None) -> HomeTool:
    fake = ha or HouseThatKnows()

    class Client(HaClient):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            fake.seen.append((method, path, body))
            return fake._answer(method, path, body)
    fake.stop()
    tool = HomeTool(Client(token="t", dry_run=False))
    tool.refresh()
    return tool


def test_a_state_is_read_only_where_the_request_would_be_run() -> None:
    tool = home_tool()

    def found(text: str, locks: bool = True, people: bool = True, last: tuple[str, ...] = ()) -> list[str]:
        return [d.entity_id for d in tool.find(text, last=last, allow_locks=locks, allow_people=people)]
    assert found("is the sunroom shade open") == ["cover.shade"] and found("is the sunroom shade open", locks=False) == []
    assert found("is the sunroom shade up", locks=False) == [] == found("is the front door locked") == found("where is Dana")
    assert found("turn it up", last=("cover.shade",)) == ["cover.shade"] and found("turn it up", locks=False, last=("cover.shade",)) == []
    assert found("unlock it", locks=False, last=(LIGHT,)) == [] and found("turn it on for Dana", people=False, last=(LIGHT,)) == []
    assert found("is the office light on for Dana", people=False) == [] and found("is the office light on", locks=False, people=False) == [LIGHT]
    tool.screen_names = None  # not known yet what to screen
    assert found("is the office light on", locks=False) == []


def test_a_turn_without_the_right_to_covers_is_told_nothing_of_them(tmp_path: Path) -> None:
    said, ha, seen = talk(tmp_path, bad_model({"is the sunroom shade down": "It's down."}), "is the sunroom shade down", caps=None)
    assert "open" not in said[0] and "is open" not in str(seen) and not any("/api/states/cover" in p for _, p, _ in ha.seen)


def test_a_device_is_found_by_its_name_or_its_kind_and_place() -> None:
    ha = HouseThatKnows({"light.study_ceiling": ["Study Study  Lamps", "on", {"supported_color_modes": ["brightness"]}],
                         "switch.study_status": ["Study Status Dot", "off", {}], "light.den": ["Den Lamp", "off", {}], "light.den_desk": ["Den Lamp Desk", "off", {}]})
    tool = home_tool(ha)
    for text, expected in (("is the study light on", ["light.study_ceiling"]), ("the study is too bright, turn it down", ["light.study_ceiling"]),
                           ("turn on the den lamp desk", ["light.den_desk"]), ("turn on the den lamp", ["light.den"]), ("den lights", ["light.den", "light.den_desk"]),
                           ("a story set in the study", []), ("turn on the lights", []), ("the light of my life", [])):
        found = tool.find(text, allow_locks=True, allow_people=True)
        assert [d.entity_id for d in found] == expected, text
    assert say_name("Study Study  Lamps") == "Study Lamps" and tool.read(tool.find("study light", allow_locks=True, allow_people=True)) == ["the study lamps are on"]


# ------------------------------------------------------------------------------------------ what a device can do and is doing


def test_the_tool_says_what_each_device_can_do() -> None:
    text = home_tool().schema(allow_locks=False)["function"]["description"]
    assert "set the office light to 40% brightness" in text and text.endswith("Devices: Kitchen Lights (brightness, colour, warm or cool white); Office Lights (brightness); Bedroom Fan (speed); Outdoor Temperature.")


@pytest.mark.parametrize("domain,attributes,can", [
    ("light", {"supported_color_modes": ["onoff"]}, ()), ("light", {"supported_color_modes": ["brightness"]}, ("brightness",)), ("light", {}, ()),
    ("light", {"supported_color_modes": None, "supported_features": None}, ()), ("light", {"supported_color_modes": ["rgb"]}, ("brightness", "colour")),
    ("light", {"supported_color_modes": ["color_temp"]}, ("brightness", "warm or cool white")), ("fan", {"supported_features": 1}, ("speed",)),
    ("fan", {"supported_features": 2}, ()), ("climate", {"supported_features": 2}, ("temperature",)), ("cover", {"supported_features": 3}, ()),
    ("cover", {"supported_features": 15}, ("position",)), ("media_player", {"supported_features": 4}, ("volume",)), ("switch", {"supported_features": 1}, ())])
def test_what_a_device_can_do_comes_from_home_assistant(domain: str, attributes: dict[str, Any], can: tuple[str, ...]) -> None:
    assert abilities(domain, attributes) == can


@pytest.mark.parametrize("name,state,attributes,said", [
    ("Office Lights", "on", {"brightness": 128}, "the office lights are on, at 50 percent brightness"), ("Hall Lamp", "off", {"brightness": None}, "the hall lamp is off"),
    ("Dana's Lamp", "unavailable", {}, "Dana's Lamp is not responding"), ("Fan", "on", {"percentage": 33}, "the fan is on, at 33 percent"),
    ("Thermostat", "heat_cool", {"temperature": 21, "current_temperature": 19.5}, "the thermostat is heat cool, set to 21 degrees, with 19.5 degrees in the room"),
    ("Outdoor", "4", {"unit_of_measurement": "°C"}, "the outdoor is 4 °C"), ("Lamp", None, {}, "")])
def test_a_state_in_words(name: str, state: Any, attributes: dict[str, Any], said: str) -> None:
    assert state_sentence(Device(name, "light", "light.x"), {"state": state, "attributes": attributes}) == said


def test_the_home_tool_reads_a_state_and_sends_no_sentence_for_it() -> None:
    ha = light("on", 80)
    tool = home_tool(ha)

    def run(request: str) -> str:
        return tool.run({"request": request}, allow_locks=True)
    now = "done: right now the office lights are on, at 80 percent brightness. Nothing was changed."
    for question in ("what is the state of the office light", "office light", "is the office light on", "office light brightness"):
        assert run(question) == now, question
    assert ha.asked == []
    assert run("office light off") != now and run("check the office light and turn off the office light") != now and len(ha.asked) >= 2  # these ask for something
    ha.devices[LIGHT][1] = "on"
    missed = run("make the office light cosy")
    assert missed.startswith("failed: that was not understood, so nothing was changed. Right now the office lights are on")
    assert isinstance(missed, Untried) and missed.tell(lambda n: False) == "the home didn't understand that"  # no state: it may be another by the time it is said


def test_a_partial_reading_is_not_told_as_the_whole(monkeypatch: Any) -> None:
    many = HouseThatKnows({f"light.study_{i}": [f"Study Spot {i}", "off", {}] for i in range(home_mod.MAX_READ + 1)})
    home_tool(many).run({"request": "are the study lights on"}, allow_locks=True)
    assert many.asked == ["are the study lights on"]  # Home Assistant knows about all of them
    two = HouseThatKnows({"light.den": ["Den Lamp", "off", {}], "light.den_desk": ["Den Lamp Desk", "on", {}]})
    tool = home_tool(two)
    two.fail = ["/api/states/light.den_desk"]
    assert tool.read(tool.find("den lights", allow_locks=True, allow_people=True)) == ["the den lamp is off", "the den lamp desk could not be read"]


def test_a_sensor_is_never_read_past_home_assistants_own_rules(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        return [("text", "I can't tell.")] if tool_results(body) else [("call", "ha_state", {"entity_id": "sensor.outdoor"})]
    _, ha, seen = talk(tmp_path, model, "what is the outdoor temperature")
    assert not any("/api/states/sensor" in p for _, p, _ in ha.seen) and "is 4" not in str(seen)


def test_a_made_up_entity_id_is_read_as_a_name(tmp_path: Path) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if out := tool_results(body):
            return [("call", NO_ACTION, {}) if body.get("tool_choice") else ("text", f"tool said: {out[-1]}")]
        return [("call", "ha_state", {"entity_id": wanted})]
    for wanted, caps, expected in (("light.office_lights", "all", "the office lights are on"), ("cover.sunroom_shade", "all", "the sunroom shade is open"),
                                   ("cover.sunroom_shade", None, "refused"), ("person.dana", "all", "refused")):
        said, ha, _ = talk(tmp_path / f"{wanted}{caps}", model, "have a look for me", caps=caps)
        assert expected in said[0], (wanted, caps)
        assert not any("/api/states/person" in p or "/api/states/lock" in p for _, p, _ in ha.seen)
