"""Unit tests for skill_spec (egress, tool routes), builtin_routes, and timer_routes readers."""

from __future__ import annotations

import pytest

from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes
from onmysayso_tools.outcome import Failed, Untried
from onmysayso_tools.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus, speak_tool_result
from onmysayso_tools.timer_routes import (
    TIMER_ROUTES,
    parse_cancel_timer_args,
    parse_list_timers_args,
    parse_query_timer_args,
    parse_set_timer_args,
)
from onmysayso_voice.speakerid.access import Cap


def test_skill_requires_egress_and_exactly_one_of_run_or_tool() -> None:
    with pytest.raises(TypeError, match="egress"):
        Skill(  # type: ignore[call-arg]
            name="no_egress",
            description="Missing egress flag.",
            examples=("do it",),
            read_args=lambda _t: {},
            run=lambda _a, _c: SkillResult(SkillStatus.OK),
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )

    with pytest.raises(ValueError, match="cannot set both run and tool"):
        Skill(
            name="both",
            description="Sets both run and tool.",
            examples=("do it",),
            read_args=lambda _t: {},
            run=lambda _a, _c: SkillResult(SkillStatus.OK),
            tool="set_timer",
            speak=lambda _r: "ok",
            cap=Cap.TIMERS,
            egress=False,
            allow_private=False,
            allow_guest=True,
            allow_child=True,
        )

    with pytest.raises(ValueError, match="must set either run or tool"):
        Skill(
            name="neither",
            description="Sets neither run nor tool.",
            examples=("do it",),
            read_args=lambda _t: {},
            run=None,
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )

    with pytest.raises(ValueError, match="invalid tool name"):
        Skill(
            name="bad_tool",
            description="Uses reserved none as tool.",
            examples=("do it",),
            read_args=lambda _t: {},
            run=None,
            tool="none",
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )


def test_builtin_routes_loads_timer_routes_and_rejects_unknown() -> None:
    assert "timers" in BUILTIN_ROUTE_NAMES
    assert load_builtin_routes(("timers",)) == TIMER_ROUTES
    assert [r.tool for r in TIMER_ROUTES] == ["set_timer", "query_timer", "list_timers", "cancel_timer"]
    assert all(r.run is None for r in TIMER_ROUTES)
    assert all(r.egress is False for r in TIMER_ROUTES)
    assert all(r.allow_private is False for r in TIMER_ROUTES)
    assert all(r.cap is Cap.TIMERS for r in TIMER_ROUTES)
    reg = SkillRegistry(TIMER_ROUTES)
    assert len(reg.all()) == 4
    with pytest.raises(ValueError, match="unknown decisions route group"):
        load_builtin_routes(("nope",))


def test_speak_tool_result_formats_ok_refused_and_failed() -> None:
    assert speak_tool_result(SkillResult(SkillStatus.OK, value="Timer set for 5 minutes.")) == "Timer set for 5 minutes."
    assert speak_tool_result(SkillResult(SkillStatus.OK, value="")) == "Done."
    err = Untried("error: seconds must be between 1 and 86400", "I can't set a timer of that length")
    assert speak_tool_result(SkillResult(SkillStatus.FAILED, value=err, reason=str(err))) == "I can't set a timer of that length."
    missing = Untried("No matching timers were running.", "no such timer was running", name="pasta", named="no timer called pasta was running")
    assert speak_tool_result(SkillResult(SkillStatus.FAILED, value=missing, reason=str(missing))) == "No timer called pasta was running."
    refused = Failed("refused: timers are not available on a private or off-the-record turn", "timers are not available on a private or off-the-record turn")
    assert speak_tool_result(SkillResult(SkillStatus.REFUSED, value=refused, reason=str(refused))) == "Timers are not available on a private or off-the-record turn."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("set a timer for 5 minutes", {"seconds": 300}),
        ("Set a timer for 5 minutes.", {"seconds": 300}),
        ("Please set a 5 minute timer", {"seconds": 300}),
        ("can you set a five-minute timer?", {"seconds": 300}),
        ("start a timer for half an hour", {"seconds": 1800}),
        ("set a timer for half a minute", {"seconds": 30}),
        ("set a timer for an hour and a half", {"seconds": 5400}),
        ("set a timer for 1 hour and 30 minutes", {"seconds": 5400}),
        ("set a timer for one hour and thirty minutes", {"seconds": 5400}),
        ("set a timer for 1 minute 30 seconds", {"seconds": 90}),
        ("set a timer for 1 hour, 20 minutes, and 15 seconds", {"seconds": 4815}),
        ("set a timer for a couple of minutes", {"seconds": 120}),
        ("set a timer for twenty-five minutes", {"seconds": 1500}),
        ("set a timer for twenty five minutes", {"seconds": 1500}),
        ("set a twenty-five-minute timer", {"seconds": 1500}),
        ("set a timer for 45 seconds", {"seconds": 45}),
        ("set a timer for 1.5 hours", {"seconds": 5400}),
        ("set a timer for 5 minutes for pasta", {"seconds": 300, "label": "pasta"}),
        ("set a timer for 5 minutes called pasta", {"seconds": 300, "label": "pasta"}),
        ("set a timer for 10 minutes named tea", {"seconds": 600, "label": "tea"}),
        ("set a timer for 20 minutes labeled sourdough bread", {"seconds": 1200, "label": "sourdough bread"}),
        ("set a pasta timer for 5 minutes", {"seconds": 300, "label": "pasta"}),
        ("set a 5 minute pasta timer", {"seconds": 300, "label": "pasta"}),
        ("set a timer named pasta for 10 minutes", {"seconds": 600, "label": "pasta"}),
        ("timer for 2 minutes", {"seconds": 120}),
        ("set a timer for 48 hours", {"seconds": 172800}),
        ("give me five minutes on the clock", {"seconds": 300}),
        ("put five minutes on the clock", {"seconds": 300}),
        ("put ten minutes on the timer for tea", {"seconds": 600, "label": "tea"}),
        ("can you put five minutes on the clock?", {"seconds": 300}),
        ("count down ten minutes", {"seconds": 600}),
        ("countdown for 5 minutes", {"seconds": 300}),
        ("start a five minute countdown", {"seconds": 300}),
        ("run a timer for 5 minutes", {"seconds": 300}),
        ("give me a ten minute timer", {"seconds": 600}),
    ],
)
def test_parse_set_timer_args_accepts_single_requests(text: str, expected: dict[str, int | str]) -> None:
    assert parse_set_timer_args(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "set a timer",
        "set a timer for pasta",
        "set it for 5 minutes",
        "make it 10 minutes instead",
        "change the timer to 10 minutes",
        "set a timer for 0 seconds",
        "set a timer for -5 minutes",
        "set a timer for 5 minutes and turn on the lights",
        "set a timer for 5 minutes and check the weather",
        "set a timer for 5 minutes to turn off the light",
        "set a timer for 5 minutes for pasta and turn on the kitchen light",
        "set a timer for 5 minutes and 10 minutes",
        "set two timers for 5 minutes and 10 minutes",
        "set a timer for 5 minutes every day",
        "set a timer for 5 minutes at 3pm",
        "don't set a timer for 5 minutes",
        "how long is left on the timer?",
        "cancel the 5 minute timer",
        "set a 5 minute timer for pasta, please, and remind me later",
        "set a timer for twenty-foo minutes",
        # F1: repeating, quantity, alert and visibility modifiers are never timer names
        "set a repeat timer for 5 minutes",
        "set a repeating timer for 5 minutes",
        "set a recurring timer for 5 minutes",
        "set an interval timer for 5 minutes",
        "set one more timer for 5 minutes",
        "set a quiet timer for 5 minutes",
        "set a silent timer for 5 minutes",
        "set a loud timer for 5 minutes",
        "set a hidden timer for 5 minutes",
        "set a quick timer for 5 minutes",
        # F2: extending a timer with "add <dur> to ..." must not create a new timer
        "add 5 minutes to pasta timer",
        "add 2 minutes to egg timer",
        "add 5 minutes onto pasta timer",
        "set a 5 minute to pasta timer",
        "set a 5 minute from pasta timer",
        # F4: trailing room, phone, preposition or correction words are not part of a timer name
        "set a timer for 5 minutes for pasta in kitchen",
        "set a timer for 5 minutes for pasta on alice's phone",
        "set a timer for 5 minutes for pasta actually ten",
        "set a timer for 5 minutes for pasta sorry",
        "set a timer for 5 minutes for pasta wait",
        "set a timer for 5 minutes for pasta with garlic",
        "set a timer for 5 minutes for pasta from oven",
        "set a kitchen timer for 5 minutes",
        "give me five minutes",
        "give me five minutes to think",
        "put five minutes on the clock and turn on the light",
        "don't put five minutes on the clock",
        "count down 5 minutes in kitchen",
        "five minutes on the clock",
        "two minutes on the clock!",
        "ten seconds on the clock for Brady",
        "five minute countdown for launch",
        "a five minute countdown",
        "give me a second on the clock",
        "give me one sec on the clock",
        "give me a minute on the clock",
        "put five minutes on the clock?",
    ],
)
def test_parse_set_timer_args_rejects_partial_compound_or_ambiguous(text: str) -> None:
    assert parse_set_timer_args(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "how long is left on the timer?",
        "how long is left on my timer",
        "how long is left on the pasta timer?",
        "how much time is left on the timer",
        "how much time remaining on my tea timer?",
        "check the timer",
        "check my timers",
        "what is the time left on the timer?",
        "when does my timer go off?",
        "when will the pasta timer finish?",
        "is the timer still running?",
        "is my pasta timer still going?",
        "please check my 5 minute timer",
    ],
)
def test_parse_query_timer_args_accepts_single_queries(text: str) -> None:
    assert parse_query_timer_args(text) == {}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "how long is left?",
        "how long is left on the timer and what is the weather?",
        "check my timer and turn on the office light",
        "is the timer not running?",
        "set a timer for 5 minutes",
    ],
)
def test_parse_query_timer_args_rejects_non_matches(text: str) -> None:
    assert parse_query_timer_args(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "list timers",
        "list my timers",
        "list all running timers",
        "show my timers",
        "what timers are running?",
        "what timers do I have?",
        "which timers are set?",
        "are there any timers running?",
        "do I have any timers?",
        "how many timers are running?",
        "tell me my timers",
    ],
)
def test_parse_list_timers_args_accepts_single_requests(text: str) -> None:
    assert parse_list_timers_args(text) == {}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "list my timers and cancel them",
        "what timers do I have and what time is it?",
        "list timers please and turn off the light",
        "set a timer for 5 minutes",
    ],
)
def test_parse_list_timers_args_rejects_non_matches(text: str) -> None:
    assert parse_list_timers_args(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cancel all timers", {}),
        ("cancel all my timers", {}),
        ("stop all timers", {}),
        ("clear my timers", {}),
        ("delete all the timers", {}),
        ("cancel the pasta timer", {"label": "pasta"}),
        ("stop my tea timer", {"label": "tea"}),
        ("cancel the timer called pasta", {"label": "pasta"}),
        ("cancel the timer for pasta", {"label": "pasta"}),
        ("cancel the 5 minute timer", {"label": "5 minutes"}),
        ("cancel the five minute timer", {"label": "5 minutes"}),
        ("cancel the timer for 10 minutes", {"label": "10 minutes"}),
    ],
)
def test_parse_cancel_timer_args_accepts_single_requests(text: str, expected: dict[str, str]) -> None:
    assert parse_cancel_timer_args(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "cancel",
        "stop",
        "cancel the other timer",
        "cancel the running timer",
        "cancel the pasta timer and turn off the light",
        "don't cancel the pasta timer",
        "cancel all timers and turn on the lamp",
        # F3: ordinals, superlatives, temporal/quantifier/state words and possessives are not timer names
        "cancel the newest timer",
        "cancel the oldest timer",
        "cancel the latest timer",
        "cancel the shortest timer",
        "cancel the longest timer",
        "cancel the third timer",
        "cancel the 3rd timer",
        "cancel any timer",
        "cancel the beeping timer",
        "cancel their timer",
        "stop the timer for now",
    ],
)
def test_parse_cancel_timer_args_rejects_non_matches(text: str) -> None:
    assert parse_cancel_timer_args(text) is None


@pytest.mark.parametrize("said", ["cancel the timer", "stop my timer", "please cancel our timer"])
def test_one_unnamed_timer_is_not_routed_to_cancel_everything(said: str) -> None:
    assert parse_cancel_timer_args(said) is None


@pytest.mark.parametrize(
    "said",
    [
        *[f"set a timer for 5 minutes for pasta {tail}" for tail in ("too", "as well", "okay", "cheers", "mate", "asap")],
        "cancel the 5-minute pasta timer",
        "cancel the five-minute egg timer",
        "cancel the 10-min egg timer",
        "cancel the second-to-last timer",
    ],
)
def test_filler_and_hyphenated_durations_are_not_timer_names(said: str) -> None:
    assert parse_set_timer_args(said) is None
    assert parse_cancel_timer_args(said) is None


def test_an_ordinary_hyphenated_name_still_routes() -> None:
    assert parse_cancel_timer_args("cancel the stir-fry timer") == {"label": "stir-fry"}
