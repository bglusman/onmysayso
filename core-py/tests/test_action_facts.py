"""What may be said about an action is decided by what the tools did, never by how the model words it. Through the real core
with a scripted model; F1 to F13 are the findings of the second review of the version that parsed the model's English."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from call_rig import BAR, HomeAssistant, Library, tool_results, voice_call  # noqa: E402
from household.action_facts import NO_ACTION, TurnFacts  # noqa: E402
from household.authority import TOOL_CAP, may_change  # noqa: E402
from household import brain  # noqa: E402
from household.llm import AbortableOpenAIToolChat, BrainError  # noqa: E402
from household.listening import ListeningRequest  # noqa: E402
from onmysayso_tools import media  # noqa: E402
from onmysayso_tools.home import HomeTool  # noqa: E402
from onmysayso_tools.outcome import Changed, Failed, Looked, Malformed, Unsure, Untried  # noqa: E402
from onmysayso_tools.tools import BY_NAME  # noqa: E402

DEVICES = {"light.office_spots": "Office Lights", "light.kitchen": "Kitchen Lights", "light.game": "Game Room Lights",
           "fan.bedroom": "Bedroom Fan", "lock.front": "Front Door", "scene.movie": "Movie Time", "sensor.outdoor": "Outdoor Temperature"}


class Home(HomeAssistant):
    """Knows ``DEVICES``, and answers 500 to a request with ``fails`` in it, or only answers a question (``looks``)."""

    def __init__(self, *, fails: str = "", looks: str = "") -> None:
        self.fails, self.looks = fails, looks
        super().__init__()

    def _answer(self, method: str, path: str, body: Any) -> Any:
        if path == "/api/states":
            return [{"entity_id": e, "attributes": {"friendly_name": n}} for e, n in DEVICES.items()]
        if "conversation" in path and self.fails and self.fails in body["text"]:
            return 500, "boom"
        if "conversation" in path and self.looks:
            return {"response": {"response_type": "query_answer", "speech": {"plain": {"speech": self.looks}}, "data": {}}}
        return super()._answer(method, path, body)


def ask(request: str, **kw: Any) -> tuple[Any, ...]:
    return ("call", "home_assistant", {"request": request, **kw})


OFFICE = ask("turn off the office lights")
# Lights have a skill of their own that needs no model, so what a model may say is tried with a device it does not take.
FAN = ask("turn off the bedroom fan")
TALKING = ("call", NO_ACTION, {})


def must_choose(body: Any) -> bool:
    return body.get("tool_choice") == "required"


def model_for(*first: Any, then: str = "", choice: Any = TALKING) -> Any:
    """Writes ``first`` (a string is text), ``then`` once a tool has answered, and ``choice`` when it is made to choose."""
    def model(body: Any) -> list[tuple[Any, ...]]:
        steps = [then] if tool_results(body) else [choice] if must_choose(body) else first
        return [("text", s) if isinstance(s, str) else s for s in steps if s]
    return model


def talk(tmp_path: Path, model: Any, *commands: str, ha: HomeAssistant | None = None, hint: str | None = None, **kw: Any) -> Any:
    """The last reply, how many times the model was asked for it, and Home Assistant."""
    async def case() -> Any:
        async with voice_call(tmp_path, model, ha=ha or Home(), **kw) as (call, home, llm):
            for command in commands:
                before = len(llm.seen)
                said = await call.say(command, hint, voice=True)
            asked = [b for _, _, b in llm.seen[before:] if "Classify" not in b["messages"][0]["content"]]  # not the questions game's own look at the turn
            return said, len(asked), home
    return asyncio.run(asyncio.wait_for(case(), 60))


# ------------------------------------------------------------------------------------------ no tool was called

CLAIMS = [
    ("why don't you turn off the office lights", "I've turned off the office lights."),  # F9
    ("is it possible to turn off the office lights", "Done, the office lights are off."),
    ("I was telling you to kill the lights in the game room", "I've turned off the game room lights."),  # F10
    ("kill the bedroom fan", "I turned off the bedroom fan a moment ago."),  # F11
    ("kill the bedroom fan", "All off."), ("it's too bright in the office", "The office is dark now."),  # F13
    ("lose the lights", "Consider it done."), ("play some jazz", "Playing some jazz."), ("movie time please", "Enjoy the film.")]


@pytest.mark.parametrize("command,claim", CLAIMS)
def test_a_reply_to_a_turn_about_the_home_with_no_tool_call_gets_one_more_chance_to_act(tmp_path: Path, command: str, claim: str) -> None:
    said, asked, home = talk(tmp_path, model_for(claim, then="Now they are off.", choice=OFFICE), command, library=Library())
    assert (said, asked, home.asked) == ("Now they are off.", 3, ["turn off the office lights"])


@pytest.mark.parametrize("command,claim", CLAIMS)
def test_the_known_miss_a_model_that_says_it_is_only_talking_is_believed(tmp_path: Path, command: str, claim: str) -> None:
    said, asked, home = talk(tmp_path, model_for(claim), command, library=Library())
    assert (said, asked, home.asked) == (claim, 2, [])


@pytest.mark.parametrize("command,answer", [
    ("any tips for lighting the kitchen", "Set the lights low and put a lamp in the corner."),  # F7, with a word of the home in it
    ("did you turn off the office lights?", "Yes, I turned off the office lights."), ("let's play i spy", "I'll start. I spy something red."),
    ("tell me a story set in the office", "The office lights are off. Someone is typing in the dark.")])
def test_talk_that_has_a_word_of_the_home_in_it_is_spoken_unchanged(tmp_path: Path, command: str, answer: str) -> None:
    assert talk(tmp_path, model_for(answer), command, library=Library())[:2] == (answer, 2)


@pytest.mark.parametrize("command,answer", [
    ("what temperature should I roast a chicken at", "Set the oven to 200 degrees."),  # F7
    ("any tips for roasting", "Put the chicken in the middle of the oven."), ("thanks", "You're welcome, the office lights are off now."),
    ("make up a story", "The door is open, and the knight walks in."), ("what time is it", "I turned that idea over in my mind."),
    ("turn it off", "Turning it off."), ("remember when we met", "I've set the bar high.")])
def test_a_turn_without_a_word_of_the_home_is_never_held_or_asked_twice(tmp_path: Path, command: str, answer: str) -> None:
    pieces = [w + " " for w in answer.split()]

    async def case() -> None:
        async with voice_call(tmp_path, model_for(*pieces), ha=Home(), library=Library()) as (call, _, llm):
            assert await call.say(command, voice=True) == answer + " " and len(llm.seen) == 1
            assert len([e for _, e in call.events if e["type"] == "reply.text"]) >= len(pieces) - 1  # passed on as it is written
    asyncio.run(case())


def test_an_earlier_change_may_be_mentioned_later(tmp_path: Path) -> None:  # F8
    def model(body: Any) -> list[tuple[Any, ...]]:
        if tool_results(body):
            return [("text", "Done, the office lights are off.")]
        thanks = body["messages"][-1]["content"].endswith("thanks")
        return [("text", "You're welcome, the office lights are off now.")] if thanks else [OFFICE]
    said = talk(tmp_path, model, "turn off the office lights and stay quiet", "thanks")
    assert said[:2] == ("You're welcome, the office lights are off now.", 1)


@pytest.mark.parametrize("how", ["writes instead", "breaks down"])
def test_a_model_that_cannot_be_made_to_choose_is_not_believed(tmp_path: Path, how: str, caplog: Any) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if must_choose(body) and how == "breaks down":
            raise RuntimeError("tool_choice is not supported")
        return [("text", "Something else." if must_choose(body) else "All off.")]
    said, asked, home = talk(tmp_path, model, "kill the bedroom fan")
    assert (said, asked, home.asked) == ("I haven't changed anything. The bedroom fan is idle.", 2, [])
    ours = [r.getMessage() for r in caplog.records if r.name == "core_py.brain"]
    assert any("did not choose" in t or "llm failed" in t for t in ours) and not any("All off" in t for t in ours)


def test_the_model_is_made_to_choose_once_among_the_turns_tools_and_no_action(tmp_path: Path) -> None:
    seen: list[Any] = []

    def model(body: Any) -> list[tuple[Any, ...]]:
        if "Classify" in body["messages"][0]["content"]:
            return [("text", '{"asks": "change"}')]
        seen.append(body)
        return [("text", "It is nine, and all is off.")] if tool_results(body) else [("call", "get_time", {})] if must_choose(body) else [("text", "All off.")]
    assert talk(tmp_path, model, "kill the bedroom fan")[0] == "It is nine, and all is off."  # not asked again after a look
    assert [must_choose(b) for b in seen] == [False, True, False]
    names = [{t["function"]["name"] for t in b["tools"]} for b in seen]
    assert names[1] - names[0] == {NO_ACTION} and names[0] == names[2] and "home_assistant" in names[1]
    assert seen[1]["messages"][-2] == {"role": "assistant", "content": "All off."} and "has not heard" in seen[1]["messages"][-1]["content"]


def test_a_turn_that_is_not_offered_the_tool_is_not_held(tmp_path: Path) -> None:
    assert talk(tmp_path, model_for("I can't play that here."), "play some jazz", library=Library(), hint="private")[1] == 1


def test_a_look_is_no_action_so_a_claim_after_it_is_asked_about(tmp_path: Path) -> None:
    looked = model_for(("call", "media", {"action": "now_playing"}), then="I've stopped the music.")

    def model(body: Any) -> list[tuple[Any, ...]]:
        if must_choose(body):
            return [("call", "media", {"action": "stop"})]
        return looked(body)
    said, asked, ha = talk(tmp_path / "m", model, "stop the music", library=Library())
    assert (said, asked) == ("I've stopped the music.", 4) and [b["entity_id"] for b in ha.posts("media_stop")] == [BAR]
    # Home Assistant took the request for a question: nothing was changed, whatever the call was for.
    asks = model_for(ask("the bedroom fan"), then="The bedroom fan is off now.")
    assert talk(tmp_path / "h", asks, "kill the bedroom fan", ha=Home(looks="Bedroom Fan is on"))[1] == 3


def test_a_program_counts_for_the_calls_it_made(tmp_path: Path) -> None:
    off = 'call("home_assistant", {request = "turn off the bedroom fan"})'
    for name, lua, expected, asked, fails in (
            ("good", off + '\nprint("done")', "All off.", 2, ""), ("none", 'print("done")', "All off.", 3, ""),
            ("bad", off + '\nprint("done")', "Sorry, that didn't work for the bedroom fan.", 2, "fan"),
            ("half", off + '\nerror("boom")', "Sorry, that stopped before it was finished. The bedroom fan did change.", 2, "")):
        model = model_for(("call", "run_program", {"code": lua}), then="All off.")

        def chooses(body: Any, model: Any = model) -> list[tuple[Any, ...]]:
            return [TALKING] if must_choose(body) else model(body)
        assert talk(tmp_path / name, chooses, "kill the bedroom fan", ha=Home(fails=fails), programs={})[:2] == (expected, asked), name


# ------------------------------------------------------------------------------------------ a true success is spoken as it is


@pytest.mark.parametrize("command,call,reply", [
    ("remember that the porch light is broken", ("call", "remember", {"fact": "the porch light is broken"}), "I've saved that."),  # F3
    ("set a ten minute timer for the kitchen fan", ("call", "set_timer", {"seconds": 600, "label": "fan"}), "I've set the fan timer for 10 minutes."),  # F6
    ("kill the bedroom fan", FAN, "I've put out the bedroom fan and the moon.")])
def test_after_a_success_the_models_words_are_not_touched(tmp_path: Path, command: str, call: Any, reply: str) -> None:
    assert talk(tmp_path, model_for("One moment.", call, then=reply), command)[:2] == ("One moment. " + reply, 2)


def test_a_forgotten_note_is_a_success_too(tmp_path: Path) -> None:  # F3
    def model(body: Any) -> list[tuple[Any, ...]]:
        if tool_results(body):
            return [("text", "There is a note about the porch light. Should I forget it?")]
        what = body["messages"][-1]["content"]
        return [("call", "forget", {"what": "porch light"}) if "forget" in what else ("call", "remember", {"fact": "the porch light is broken"})]
    said = talk(tmp_path, model, "remember that the porch light is broken", "forget what I said about the porch light", "yes")
    assert said[:2] == ("Okay, I've forgotten that.", 0)  # the core's own words, without the model


@pytest.mark.parametrize("call,told", [
    (("call", "forget", {"what": "porch light"}), "I found nothing like that to forget"), (("call", "cancel_timer", {}), "no such timer was running")])
def test_nothing_to_change_is_not_a_success(tmp_path: Path, call: Any, told: str) -> None:
    assert talk(tmp_path, model_for(call, then="I've done that."), "drop it")[0] == f"Sorry, {told}. I've done that."


@pytest.mark.parametrize("query", ["", "a"])
def test_a_tool_that_asks_back_has_not_failed(tmp_path: Path, query: str) -> None:  # F4: a list to choose from, several matches
    call = ("call", "media", {"action": "play", "kind": "audiobook", **({"query": query} if query else {})})
    said = talk(tmp_path, model_for("Let me look for that.", call, then="Which one would you like?"), "play me something by ear", library=Library())
    assert said[:2] == ("Let me look for that. Which one would you like?", 2)


def test_a_question_home_assistant_did_not_answer_is_no_failed_change(tmp_path: Path) -> None:  # F5
    model = model_for("Let me check.", ask("is the office light on"), then="The office light is off.")
    said, _, home = talk(tmp_path / "read", model, "is the office light on", ha=Home(fails="office"))
    assert said == "Let me check. I haven't changed anything. The office lights are idle." and home.asked == []  # read, not asked in a sentence
    down = Home(fails="office")
    down.fail["/api/states/"] = (500, "boom")
    assert talk(tmp_path / "down", model, "is the office light on", ha=down)[0] == "Let me check. Oh, whoops, that didn't work for the office lights."


# ------------------------------------------------------------------------------------------ how one result cancels another (review 3)

DONE = "Done, the office lights are off."
MISS = {"response": {"response_type": "error", "speech": {"plain": {"speech": "Sorry, I am not aware of that"}}, "data": {"code": "no_intent_match"}}}


class Misses(Home):
    """Does not find what a request with ``word`` in it is about."""

    def __init__(self, word: str, **kw: Any) -> None:
        self.word = word
        super().__init__(**kw)

    def _answer(self, method: str, path: str, body: Any) -> Any:
        return MISS if "conversation" in path and self.word in body["text"].lower() else super()._answer(method, path, body)


def in_turn(*steps: Any, choice: Any = TALKING) -> Any:
    """``steps[i]``: what the model writes once ``i`` tools have answered; ``choice`` when it is made to choose."""
    def model(body: Any) -> list[tuple[Any, ...]]:
        step = choice if must_choose(body) else steps[min(len(tool_results(body)), len(steps) - 1)]
        return [("text", step) if isinstance(step, str) else step]
    return model


@pytest.mark.parametrize("label", [{"change": False}, {"change": True}, {}])
def test_what_the_model_calls_its_call_changes_nothing(tmp_path: Path, label: dict[str, bool]) -> None:  # F1
    call = ask("turn off the bedroom fan", **label)
    said, asked, home = talk(tmp_path / "ok", in_turn(call, DONE, choice=call), "kill the bedroom fan")
    assert (said, asked, home.asked) == (DONE, 2, ["turn off the bedroom fan"])  # sent once, never made to choose
    said, _, _ = talk(tmp_path / "500", in_turn(call, DONE), "kill the bedroom fan", ha=Home(fails="fan"))
    assert said == "Sorry, that didn't work for the bedroom fan."
    late = Home()
    late.slow_s = 1.0
    said, _, _ = talk(tmp_path / "late", in_turn(call, DONE), "kill the bedroom fan", ha=late,
                      before=lambda brain: setattr(brain._home._ha, "timeout", 0.3))
    assert said == "Sorry, I didn't hear back about the bedroom fan."


def test_the_home_tool_has_no_label_to_fill_in() -> None:  # F1
    assert set(HomeTool(None).schema(allow_locks=True)["function"]["parameters"]["properties"]) == {"request"}  # type: ignore[arg-type]


def test_an_unrelated_success_does_not_hide_a_failure(tmp_path: Path) -> None:  # F2
    model = in_turn(("call", "cancel_timer", {"label": "pasta"}), ask("turn off the bedroom fan"), "I did both.")
    said, _, _ = talk(tmp_path / "timer", model, "cancel the pasta timer and turn off the bedroom fan")
    assert said == "Sorry, no timer called pasta was running. The bedroom fan did change."
    model = in_turn(("call", "set_timer", {"seconds": 300}), "Done, the fan is off and your timer is set.")
    said, _, _ = talk(tmp_path / "route", model, "turn off the bedroom fan", ha=Home(fails="fan"))
    assert said == "Sorry, that didn't work for the bedroom fan. The timer is set."


def test_the_model_may_do_what_the_plain_switch_could_not(tmp_path: Path) -> None:  # F2
    class Once(Home):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            return (500, "boom") if "conversation" in path and len(self.asked) == 1 else super()._answer(method, path, body)
    assert talk(tmp_path / "again", in_turn(ask("turn off bedroom fan"), DONE), "turn off the bedroom fan", ha=Once())[0] == DONE
    model = in_turn(ask("turn off the fan"), "The bedroom is quiet.")
    assert talk(tmp_path / "other", model, "turn off the bedroom", ha=Misses("bedroom"))[0] == "The bedroom is quiet."
    # A question only looks: the switch still did not happen.
    model = in_turn(ask("is the fan on"), "The fan is off now.")
    ha = Misses("turn off", looks="The fan is on")
    assert talk(tmp_path / "looks", model, "turn off the bedroom", ha=ha)[0] == "Sorry, I didn't find that. The fan is off now."


@pytest.mark.parametrize("bad,better,answer", [
    (("call", "get_date", {}), ("call", "get_time", {}), "It's nine."),
    (("call", "run_program", {"code": "this is not lua ((("}), ("call", "run_program", {"code": "print('on')"}), "Only the desk lamp is on."),
    (("call", "media", {"action": "play"}), ("call", "media", {"action": "suggest_audiobooks"}), "Which one would you like?"),
    (("call", "home_assistant", {}), ("call", "home_assistant", {"request": "is it on"}), "Yes, it is on.")])
def test_a_slip_that_is_put_right_costs_the_answer_nothing(tmp_path: Path, bad: Any, better: Any, answer: str) -> None:  # F3
    said, _, _ = talk(tmp_path, in_turn(bad, better, answer), "i was wondering", ha=Home(looks="It is on"), library=Library(), programs={})
    assert said == answer


def test_a_program_that_broke_off_after_a_change_is_not_a_slip(tmp_path: Path) -> None:  # F3
    broke = ("call", "run_program", {"code": 'call("home_assistant", {request = "turn off the office lights"})\nerror("boom")'})
    model = in_turn(broke, ("call", "run_program", {"code": "print('on')"}), "All done.")
    assert talk(tmp_path, model, "do my routine", programs={})[0] == "Sorry, that stopped before it was finished. Part of it did go through."


@pytest.mark.parametrize("missed,word,better,told", [
    ("kill the office lights", "kill", "turn off the office lights", "The office lights did change."),  # the accepted price: one sentence more
    ("turn off the porch light", "porch", "turn off the kitchen lights", "The kitchen lights did change."),
    ("turn off the bedroom fan", "fan", "turn off the bedroom lamp", "Part of it did go through."),
    ("turn off the fan", "fan", "turn off the kitchen lights", "The kitchen lights did change."),
    ("turn off the porch light for me", "porch", "turn off the kitchen for me", "Part of it did go through.")])
def test_what_was_not_found_is_told_whatever_else_worked(tmp_path: Path, missed: str, word: str, better: str, told: str) -> None:
    said, _, _ = talk(tmp_path, in_turn(ask(missed), ask(better), "Both are off."), "make it dark in the kitchen and the office lights too", ha=Misses(word))
    known = missed in ("kill the office lights", "turn off the bedroom fan")  # the device is there: only the words were not understood
    assert said == f"Sorry, {"the home didn't understand" if known else "I didn't find"} one of those. " + told


class Switch(Home):
    """Turns the office light on, but not off."""

    def _answer(self, method: str, path: str, body: Any) -> Any:
        return (500, "boom") if path.endswith("light/turn_off") else super()._answer(method, path, body)


@pytest.mark.parametrize("first,then,command,told", [
    (("call", "office_light", {"on": False}), ("call", "office_light", {"on": True}), "blink the office light for me",
     "Sorry, one of those didn't work. The office light did change."),
    (("call", "set_timer", {"seconds": 172800, "label": "bread"}), ("call", "set_timer", {"seconds": 300, "label": "eggs"}),
     "time the bread for two days and the eggs for five minutes", "Sorry, I can't set one of those timers. The timer is set."),
    (("call", "media", {"action": "play", "kind": "music", "query": "jazz", "room": "attic"}), ("call", "media", {"action": "now_playing"}),
     "play some jazz in the attic", "Sorry, there's no speaker in the attic. I can play in: living room. It is done.")])
def test_a_different_call_makes_up_for_nothing(tmp_path: Path, first: Any, then: Any, command: str, told: str) -> None:
    assert talk(tmp_path, in_turn(first, then, "It is done."), command, ha=Switch(), library=Library())[0] == told


def test_an_argument_of_the_wrong_type_is_a_slip(tmp_path: Path) -> None:
    model = in_turn(("call", "set_timer", {"seconds": "five"}), ("call", "set_timer", {"seconds": 300}), "Your timer is set.")
    assert talk(tmp_path, model, "five minutes please")[0] == "Your timer is set."


def test_part_of_a_request_that_failed_is_named(tmp_path: Path) -> None:  # F6
    class Partly(Home):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            if "conversation" not in path:
                return super()._answer(method, path, body)
            return {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Turned off the lights"}}, "data": {
                "success": [{"type": "entity", "name": "Office Lights", "id": "light.office_spots"}],
                "failed": [{"type": "entity", "name": "Kitchen Lights", "id": "light.kitchen"}]}}}
    both = ask("turn off the bedroom fan and the kitchen lights")
    said, _, _ = talk(tmp_path / "model", in_turn(both, "All off."), "kill the bedroom fan and the kitchen lights", ha=Partly())
    assert said == "Sorry, the kitchen lights didn't change, but the rest did."
    said, _, _ = talk(tmp_path / "route", in_turn("All off."), "turn off the bedroom fan", ha=Partly())
    assert said == "Sorry, part of that didn't change, but the rest did."  # nobody has named the kitchen in this turn
    said, asked, _ = talk(tmp_path / "lights", in_turn("All off."), "turn off the office lights", ha=Partly())
    assert (said, asked) == ("With the Office Lights, part of that didn't change, but the rest did.", 0)  # nor here


def test_a_plain_switch_that_was_taken_for_a_question_is_not_called_done(tmp_path: Path) -> None:
    said, _, _ = talk(tmp_path, in_turn("Which ones?"), "turn off the bedroom fan", ha=Home(looks="Bedroom Fan is on"))
    assert said == "Which ones?"
    said, asked, _ = talk(tmp_path / "lights", in_turn("Which ones?"), "turn off the office lights", ha=Home(looks="Office Lights is on"))
    assert (said, asked) == ("The Office Lights didn't change.", 0)  # the lights skill says so itself


@pytest.mark.parametrize("words", ["Which lamp do you mean, the desk or the floor one?", "I've turned it off."])
def test_after_a_miss_the_model_chooses_first_and_is_then_heard_behind_the_plain_fact(tmp_path: Path, words: str) -> None:
    said, asked, _ = talk(tmp_path / "talks", in_turn(words), "turn off the bedroom", ha=Misses("bedroom"))
    assert (said, asked) == ("Sorry, I didn't find that. " + words, 2)
    said, asked, home = talk(tmp_path / "acts", in_turn(words, DONE, choice=OFFICE), "turn off the bedroom", ha=Misses("bedroom"))
    assert (said, asked, home.asked[-1]) == (DONE, 3, "turn off the office lights")


def test_the_choice_is_not_asked_for_when_only_the_last_step_is_left(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(brain, "HouseholdAgent", functools.partial(brain.HouseholdAgent, max_steps=2))
    assert talk(tmp_path, in_turn("All off.", choice=OFFICE), "kill the bedroom fan")[1:2] == (1,)
    said, asked, _ = talk(tmp_path / "miss", in_turn("Which one?", choice=OFFICE), "turn off the bedroom", ha=Misses("bedroom"))
    assert (said, asked) == ("Sorry, I didn't find that. Which one?", 1)


def test_a_held_reply_is_not_lost_to_a_slow_choice(tmp_path: Path) -> None:  # F9
    def model(body: Any) -> list[tuple[Any, ...]]:
        if must_choose(body):
            time.sleep(3)
        return [TALKING if must_choose(body) else ("text", "It moves the hot air around.")]
    started = time.monotonic()
    assert talk(tmp_path, model, "what does a fan do in an oven?", turn_deadline_s=2.0)[0] == "It moves the hot air around."
    assert time.monotonic() - started < 3


def test_a_choice_that_only_keeps_the_line_open_is_given_up() -> None:
    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return

        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            with contextlib.suppress(OSError):
                for _ in range(40):
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = AbortableOpenAIToolChat("stub", f"http://127.0.0.1:{server.server_port}/v1")
        started = time.monotonic()
        with pytest.raises(BrainError, match="too slow"):
            list(llm.chat([{"role": "user", "content": "x"}], [], must_call_within=0.3))
        assert time.monotonic() - started < 1
    finally:
        server.shutdown()
        server.server_close()


class Speaker(Home):
    """Answers ``status`` to the media service ``service``."""

    def __init__(self, service: str, status: int) -> None:
        self.service, self.status = service, status
        super().__init__()

    def _answer(self, method: str, path: str, body: Any) -> Any:
        return (self.status, "boom") if self.service in path else super()._answer(method, path, body)


class PartWay(Library):
    def _answer(self, method: str, path: str, body: Any) -> Any:
        out = super()._answer(method, path, body)
        return {**out, "currentTime": 40} if path.split("?")[0].endswith("/play") else out


def test_a_book_that_plays_from_an_earlier_place_is_told_so(tmp_path: Path) -> None:
    model = in_turn(("call", "media", {"action": "play", "kind": "audiobook", "query": "Piranesi"}), "Playing Piranesi.")
    assert talk(tmp_path / "model", model, "i fancy hearing piranesi", ha=Speaker("media_seek", 500), library=PartWay())[0] == (
        "Sorry, it's playing, but I couldn't skip ahead to your place.")
    said, _, _ = talk(tmp_path / "route", in_turn("x"), "pick an audiobook for me", ha=Speaker("media_seek", 500), library=PartWay())
    assert said.endswith("but I could not skip ahead to your place.")


def test_a_book_that_may_have_started_is_not_said_to_have_failed(tmp_path: Path) -> None:  # F7
    said, asked, _ = talk(tmp_path, in_turn("x"), "pick an audiobook for me", ha=Speaker("play_media", 504), library=Library())
    assert (said, asked) == ("Sorry, I'm not sure whether it started playing.", 0)


# ------------------------------------------------------------------------------------------ more


THANKS = "Merci is French for thank you."


@pytest.mark.parametrize("call,command,told", [
    (("call", "media", {"action": "play", "kind": "audiobook", "query": "Dune"}), "play Dune the audiobook", "I didn't find Dune among the audiobooks"),
    (("call", "media", {"action": "play", "kind": "audiobook", "query": "Dune"}), "play that one about the desert", "I didn't find that audiobook"),
    (("call", "cancel_timer", {"label": "pasta"}), "cancel the pasta timer and say thanks in french", "no timer called pasta was running"),
    (("call", "cancel_timer", {}), "drop the timer and say thanks in french", "no such timer was running"),
    (("call", "forget", {"what": "porch"}), "forget about the porch and say thanks in french", "I found nothing about porch to forget"),
    (("call", "forget", {"what": "porch"}), "forget it and say thanks in french", "I found nothing like that to forget"),
    (("call", "questions_game", {"action": "stop"}), "that will do, say thanks in french", "no game was running")])
def test_what_was_not_found_leaves_the_answer_standing(tmp_path: Path, call: Any, command: str, told: str) -> None:
    said, asked, _ = talk(tmp_path, in_turn(call, THANKS), command, library=Library())
    assert (said, asked) == (f"Sorry, {told}. {THANKS}", 3)  # after its one chance to do it another way


@pytest.mark.parametrize("call,command,hint,told", [
    (("call", "remember", {"fact": "x"}), "remember it and say thanks in french", "few caps", "I'm not allowed to do that on this turn"),
    (ask("unlock the front door"), "unlock the front door and say thanks in french", None, "I may not control locks and covers on this turn"),
    (("call", "set_timer", {"seconds": 60}), "set a timer and say thanks in french", "private",
     "timers are not available on a private or off-the-record turn"),
    (("call", "remember", {"fact": "x"}), "remember it and say thanks in french", "off_the_record", "this turn is off the record, so nothing was stored")])
def test_a_refusal_leads_to_no_second_try_and_costs_the_answer_to_the_rest(
        tmp_path: Path, call: Any, command: str, hint: str | None, told: str) -> None:
    said, asked, home = talk(tmp_path, in_turn(call, THANKS, choice=OFFICE), command, hint=None if hint == "few caps" else hint,
                              caps=["LOCAL_ANSWER", "TIMERS"] if hint == "few caps" else None)
    assert said == f"Sorry, {told}."  # the known cost: THANKS is lost, and so would be "It's open."
    assert (asked, home.asked) == (2, [])


def test_two_misses_are_not_told_as_one(tmp_path: Path) -> None:
    ha = Misses("porch")
    model = in_turn(ask("turn off the porch light"), ask("turn on the porch fan"), OFFICE, "All done.")
    assert talk(tmp_path / "two", model, "make it dark", ha=ha)[0] == "Sorry, I didn't find two of those. Part of it did go through."
    model = in_turn(ask("turn off the porch light"), ask("Turn off porch light"), OFFICE, "All done.")
    assert talk(tmp_path / "same", model, "make it dark", ha=Misses("porch"))[0] == "Sorry, I didn't find one of those. Part of it did go through."
    model = in_turn(("call", "cancel_timer", {"label": "pasta"}), ("call", "cancel_timer", {"label": "rice"}), ("call", "set_timer", {"seconds": 60}), "Done.")
    said, _, _ = talk(tmp_path / "named", model, "cancel pasta and rice and give me a minute")
    assert said == "Sorry, no timer called pasta was running. No timer called rice was running. The timer is set."


def test_equal_failures_are_counted_beside_a_success() -> None:
    def report(*outs: Any) -> str:
        facts = TurnFacts("x", True, step=1)
        for i, out in enumerate(outs):
            facts.add("home_assistant", {"request": str(i)}, out)
        return facts.report()
    done = Changed("done", "the timer is set")
    assert report(Failed("a"), Failed("b")) == "Sorry, that didn't work."  # nothing else happened: "that" is all of it
    assert report(Failed("a"), Failed("b"), done) == "Sorry, two of those didn't work. The timer is set."
    assert report(*[Unsure("a")] * 3, done) == "Sorry, I'm not sure three of those went through. The timer is set."
    facts = TurnFacts("x", True, step=1)
    for out in (Unsure("a"), Untried("b", "I didn't find that")):  # the same call, twice: it may still have happened the first time
        facts.add("home_assistant", {"request": "x"}, out)
    assert facts.report() == "Sorry, I'm not sure that went through. I didn't find that."
    assert report(*[Failed("a")] * 7, done) == "Sorry, several of those didn't work. The timer is set."


@pytest.mark.parametrize("status,told,route", [
    (500, "it's playing, but I couldn't skip ahead to your place", "speaker, but I could not skip ahead to your place."),
    (504, "it's playing, but I'm not sure I skipped ahead to your place", "Sorry, it's playing, but I'm not sure I skipped ahead to your place.")])
def test_a_skip_that_was_not_answered_may_have_happened(tmp_path: Path, status: int, told: str, route: str) -> None:
    model = in_turn(("call", "media", {"action": "play", "kind": "audiobook", "query": "Piranesi"}), "Playing Piranesi.")
    said, _, _ = talk(tmp_path / "model", model, "i fancy hearing piranesi", ha=Speaker("media_seek", status), library=PartWay())
    assert said == f"Sorry, {told}."
    said, _, _ = talk(tmp_path / "route", in_turn("x"), "pick an audiobook for me", ha=Speaker("media_seek", status), library=PartWay())
    assert said.endswith(route)


def test_only_the_same_tool_is_the_same_call() -> None:
    facts = TurnFacts("x", True, step=1)
    facts.add("remember", {"what": "the porch"}, Failed("error: disk full"))
    facts.add("forget", {"what": "the porch"}, Changed("done"))
    assert facts.failed


def test_a_program_that_breaks_before_it_did_anything_has_tried_nothing(tmp_path: Path) -> None:
    broke = ("call", "run_program", {"code": 'error("boom")'})
    model = in_turn(broke, ("call", "run_program", {"code": "print('on')"}), THANKS)
    assert talk(tmp_path, model, "do my routine", programs={})[0] == "Sorry, that stopped before it was finished. " + THANKS


def test_an_unknown_listening_mode_is_malformed() -> None:
    assert isinstance(ListeningRequest().run({"mode": "sometimes"}), Malformed)


# ------------------------------------------------------------------------------------------ who declares what


def test_every_tool_declares_whether_it_changes_something() -> None:  # F12
    changing = {n for n in TOOL_CAP if may_change(n, {})}
    assert changing == {"set_timer", "cancel_timer", "office_light", "remember", "forget", "home_assistant", "media", "run_program",
                        "questions_game", "set_listening_mode"}
    assert {a for a in media.ACTIONS if not may_change("media", {"action": a})} == {"now_playing", "suggest_audiobooks"}
    assert may_change("a_tool_nobody_has", {}) and may_change("home_assistant", {"change": False})
    assert {t.name for t in BY_NAME.values() if t.changes} <= changing


def test_a_new_tools_success_counts_without_being_listed_anywhere() -> None:  # F12
    facts = TurnFacts.of("kill the office lights", ["office"])
    assert facts.must_choose
    facts.add("set_scene", {"name": "dark"}, Changed("done"))
    assert not facts.holds and facts.report() == ""


def test_what_makes_a_turn_one_about_this_home() -> None:
    home = HomeTool(None)  # type: ignore[arg-type]
    home.names, home.screen_names = [("Office Lights", "light"), ("Movie Time", "scene"), ("Outdoor Temperature", "sensor")], [("Front Door", "lock")]
    for command, concerns in (("the LIGHT, please", True), ("it's dark in the office", True), ("is the front locked", True), ("movie time", True),
                              ("office lights off please", True), ("get the office lights", True), ("lights out", True),
                              ("what time is it", False), ("a good movie", False), ("what's the temperature", False), ("turn it on", False)):
        assert TurnFacts.of(command, home.phrases()).concerns is concerns, command
    assert not TurnFacts.of("the lights", []).concerns


def test_a_failure_is_cleared_by_the_same_call_only() -> None:
    def left(name: str, first: dict[str, Any], then: dict[str, Any], out: str = Changed("done")) -> bool:
        facts = TurnFacts("x", True, step=1)
        facts.add(name, first, Failed("error: 500"))
        facts.step = 2
        facts.add(name, then, out)
        return bool(facts.failed)
    home = "home_assistant"
    for name, first, then in ((home, {"request": "Turn off  the lamp"}, {"request": "turn off lamp"}),
                              (home, {"request": "a", "change": True}, {"request": "a"}), ("forget", {"what": "Zoë"}, {"what": "zoë"})):
        assert not left(name, first, then) and not left(name, first, then, Looked("done: it is on")) and left(name, first, then, "error: again")
    for name, first, then in (("office_light", {"on": False}, {"on": True}), ("forget", {"what": "Мир"}, {"what": "Война"}),
                              ("forget", {"what": "Zoë"}, {"what": "Zo"}), ("set_timer", {"seconds": -5}, {"seconds": 5}),
                              ("set_timer", {"seconds": 1.5}, {"seconds": "1 5"}), ("media", {"change": "up"}, {"change": "down"}),
                              (home, {"request": "turn on the lamp"}, {"request": "turn off the lamp"})):
        assert left(name, first, then), then


def test_a_malformed_call_is_cleared_by_a_later_step_of_the_same_tool() -> None:
    def facts_after(kind: type[Failed], *later: tuple[int, str, str], text: str = "error: missing") -> TurnFacts:
        facts = TurnFacts("x", True, step=1)
        facts.add("media", {}, kind(text))
        for facts.step, name, out in later:
            facts.add(name, {"action": "pause"}, out)
        return facts
    assert not facts_after(Malformed, (2, "media", "Nothing is playing.")).failed
    assert facts_after(Malformed, (1, "media", Changed("Paused"))).report() == "Sorry, one of those didn't work. Part of it did go through."
    assert facts_after(Malformed, (2, "media", "error: no")).failed and facts_after(Malformed, (2, "set_timer", Changed("x"))).failed
    assert not facts_after(Malformed, (2, "set_timer", Changed("x")), text="error: unknown tool 'media'").failed
    for kind in (Untried, Failed):
        assert facts_after(kind, (2, "media", Changed("Paused"))).failed


def test_the_cores_own_try_is_cleared_by_a_change_in_the_home_only() -> None:
    def left(step: int, name: str, out: str) -> bool:
        facts = TurnFacts("x", True, step=step)
        facts.add("home_assistant", {"request": "a"}, Failed("error: 500"))
        facts.step = 2
        facts.add(name, {"request": "b"}, out)
        return bool(facts.failed)
    assert not left(0, "home_assistant", Changed("done"))
    assert left(1, "home_assistant", Changed("done")) and left(0, "set_timer", Changed("set")) and left(0, "home_assistant", Looked("done: on"))


def test_a_home_call_cut_off_is_told_in_words_that_fit_a_question() -> None:
    running = ("home_assistant", {"request": "is the office light on"})
    assert TurnFacts("is the office light on", True).report(running) == "Sorry, I didn't hear back about that."


def test_how_often_a_turn_costs_one_more_model_call(tmp_path: Path) -> None:
    """The price of the choice, counted over ordinary turns: only one with a word of the home in it and no action called pays."""
    turns = ["what's the weather like", "tell me a joke", "how far is the moon", "thanks", "what time is it", "good morning", "set me a sum",
             "what is on my list", "who wrote dune", "is the kitchen light on", "turn off the office lights and say goodbye"]
    extra: dict[str, int] = {}

    def model(body: Any) -> list[tuple[Any, ...]]:
        if must_choose(body):
            extra[said[-1]] = extra.get(said[-1], 0) + 1
            return [TALKING]
        if tool_results(body):
            return [("text", "All done.")]
        return [OFFICE] if "goodbye" in json.dumps(body["messages"][-1]) else [("text", "Here is an answer.")]
    said: list[str] = []

    async def case() -> None:
        async with voice_call(tmp_path, model, ha=Home(), library=Library()) as (call, _, _llm):
            for turn in turns:
                said.append(turn)
                await call.say(turn, voice=True)
    asyncio.run(case())
    assert extra == {"is the kitchen light on": 1}
