"""Properties of the code that reads spoken words without a model: it never acts on a negated sentence, never makes up a number,
and neither crashes nor stalls on long or odd text. Hypothesis runs the same examples every time (``derandomize``)."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from onmysayso_tools.alarm_time import parse_when, said_once
from onmysayso_tools.form import HandOn, parse_bool_text, parse_duration_text, parse_number_text
from onmysayso_tools.list_parser import ParsedListTurn, parse_list_choice_answer, parse_list_turn, parse_split_correction, parse_yes_no_answer
from onmysayso_tools.timer_routes import parse_cancel_timer_args, parse_list_timers_args, parse_query_timer_args, parse_set_timer_args

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=200)
NOW = dt.datetime(2026, 6, 10, 14, 0, tzinfo=ZoneInfo("America/New_York")).timestamp()
SLOW_S = 2.0  # each case below took 3 to 17 seconds, or far less than this; the room is for a loaded CI machine

READERS: dict[str, Callable[[str], Any]] = {
    "set_timer": parse_set_timer_args,
    "cancel_timer": parse_cancel_timer_args,
    "query_timer": parse_query_timer_args,
    "list_timers": parse_list_timers_args,
    "list": parse_list_turn,
    "split": parse_split_correction,
    "yes_no_confirm": lambda s: parse_yes_no_answer(s, mode="confirm"),
    "yes_no_continue": lambda s: parse_yes_no_answer(s, mode="continue"),
    "choice": lambda s: parse_list_choice_answer(s, (("a", "shopping list"), ("b", "to do list"))),
    "bool": parse_bool_text,
    "number": parse_number_text,
    "duration": parse_duration_text,
    "when": lambda s: parse_when(s, now_epoch=NOW, tz_name="America/New_York"),
    "said_once": said_once,
}

WORDS = (
    "set cancel add put remove delete clear tick check read list what's make create a an the my our timer timers alarm "
    "reminder shopping to do for on from off of in at and then no not don't yes yeah please it that all pasta milk "
    "one two five seven twenty half quarter past hundred thousand second minute hour day week month year every "
    "monday june noon midnight tonight am pm o'clock couple few"
).split()
ODD = ("0", "5", "99", "9" * 12, "9" * 400, "9" * 5000, "1.5", "-", ",", ".", "?", "!", ":", "'", "’", "²", "٥", "\t", "\n", "   ")
SOUP = st.lists(st.sampled_from(WORDS + list(ODD)), max_size=25).map(" ".join)


# ---- no crash, no stall ---------------------------------------------------------------------------------------------------------

@PROPS
@given(text=st.one_of(st.text(max_size=120), SOUP))
def test_no_reader_raises(text: str) -> None:
    for read in READERS.values():
        read(text)


@PROPS
@given(
    head=st.sampled_from(["", "set a timer for ", "cancel the ", "how long is left on the ", "add ", "remove ", "yes "]),
    unit=st.sampled_from(["   ", "a ", "5 minutes ", "and ", "please ", "yes ", "no ", "the ", ", ", "to ", "from ", "on ", "7 "]),
    tail=st.sampled_from(["", "x", " timer", "?x"]),
)
@example(head="set a timer for ", unit="   ", tail="x")
@example(head="cancel the ", unit="   ", tail="?x")
@example(head="how long is left on the ", unit="   ", tail="x")
@example(head="set a timer for ", unit="   ", tail=" timer")
def test_long_text_is_read_quickly(head: str, unit: str, tail: str) -> None:
    text = head + unit * (1500 // len(unit)) + tail
    for name, read in READERS.items():
        began = time.perf_counter()
        read(text)
        assert time.perf_counter() - began < SLOW_S, name


@PROPS
@given(
    text=st.sampled_from(["set a timer for {} minutes", "set a timer for {} hours", "{} minutes", "in {} weeks", "in {} hours",
                          "{} weeks from monday at 9 am", "set an alarm for {} o'clock"]),
    digits=st.sampled_from(["9" * n for n in (6, 9, 10, 40, 400, 5000)]),
)
@example(text="{} minutes", digits="9" * 400)
@example(text="set a timer for {} hours", digits="9" * 5000)
@example(text="in {} weeks", digits="999999")
def test_a_huge_number_is_not_acted_on(text: str, digits: str) -> None:
    said = text.format(digits)
    assert parse_set_timer_args(said) is None
    assert parse_duration_text(said) is None
    if len(digits) >= 9 or text == "in {} weeks":  # 999999 minutes is two years: a reminder may be that far off
        assert parse_when(said, now_epoch=NOW, tz_name="America/New_York").kind not in ("clock", "relative")


# ---- no made-up numbers ---------------------------------------------------------------------------------------------------------

_ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty"}
_UNITS = {"hour": 3600, "minute": 60, "second": 1}


def _word(n: int) -> str:
    return _ONES[n - 1] if n < 20 else _TENS[n - n % 10] + (f" {_ONES[n % 10 - 1]}" if n % 10 else "")


@st.composite
def durations(draw: st.DrawFn) -> tuple[str, int]:
    units = draw(st.lists(st.sampled_from(list(_UNITS)), min_size=1, max_size=3, unique=True))
    parts, total = [], 0
    for unit in units:
        n = draw(st.integers(1, 59))
        parts.append(f"{draw(st.sampled_from([str(n), _word(n)]))} {unit}{'s' if n != 1 else ''}")
        total += n * _UNITS[unit]
    return draw(st.sampled_from([" and ", " ", ", "])).join(parts), total


@PROPS
@given(said=durations())
def test_a_duration_is_the_sum_of_what_was_said(said: tuple[str, int]) -> None:
    phrase, seconds = said
    assert parse_duration_text(phrase) == seconds
    assert parse_set_timer_args(f"set a timer for {phrase}") == {"seconds": seconds}


@PROPS
@given(first=st.integers(1, 59), second=st.integers(1, 59), unit=st.sampled_from(list(_UNITS)))
@example(first=5, second=5, unit="minute")
def test_a_unit_said_twice_is_not_added_up(first: int, second: int, unit: str) -> None:
    phrase = f"{first} {unit}s {second} {unit}s"
    assert parse_duration_text(phrase) is None
    assert parse_set_timer_args(f"set a timer for {phrase}") is None


@PROPS
@given(lead=st.sampled_from([("half an hour", 1800), ("a half hour", 1800), ("an hour and a half", 5400), ("one hour and a half", 5400)]),
       minutes=st.integers(1, 59), joint=st.sampled_from([" and ", " ", ", "]))
@example(lead=("half an hour", 1800), minutes=5, joint=" and ")
@example(lead=("an hour and a half", 5400), minutes=10, joint=" and ")
def test_minutes_said_after_a_fraction_of_an_hour_are_added(lead: tuple[str, int], minutes: int, joint: str) -> None:
    assert parse_duration_text(f"{lead[0]}{joint}{minutes} minutes") == lead[1] + minutes * 60


@PROPS
@given(n=st.integers(1, 3660), at=st.sampled_from(["9 am", "6:30 pm"]))
@example(n=262, at="9 am")
@example(n=365, at="9 am")
@example(n=3660, at="9 am")
def test_days_from_today_within_ten_years_are_understood(n: int, at: str) -> None:
    got = parse_when(f"set an alarm {n} days from today at {at}", now_epoch=NOW, tz_name="America/New_York")
    assert (got.kind, got.target_date) == ("clock", dt.date(2026, 6, 10) + dt.timedelta(days=n))


@pytest.mark.parametrize(("said", "understood"), [
    ("520 weeks from monday", True), ("523 weeks from monday", False), ("261 fortnights from monday", True),
    ("262 fortnights from monday", False), ("3661 days from today", False),
])
def test_the_limit_of_ten_years_counts_days(said: str, understood: bool) -> None:
    got = parse_when(f"set an alarm {said} at 9 am", now_epoch=NOW, tz_name="America/New_York")
    assert (got.kind == "clock") is understood, got


NUMBERLESS = "set cancel the my timer alarm reminder wake me up for at in on to please pasta monday tomorrow morning every day minutes hours seconds oclock pm".split()


@PROPS
@given(text=st.lists(st.sampled_from(NUMBERLESS), max_size=12).map(" ".join))
def test_no_number_said_means_no_time_or_length(text: str) -> None:
    assert parse_duration_text(text) is None
    assert parse_number_text(text) is None
    assert "seconds" not in (parse_set_timer_args(text) or {})
    assert parse_when(text, now_epoch=NOW, tz_name="America/New_York").kind not in ("clock", "relative", "ambiguous_ampm", "unclear_half")


@PROPS
@given(hour=st.integers(1, 12), minute=st.integers(0, 59), half=st.sampled_from(["am", "pm"]),
       lead=st.sampled_from(["", "set an alarm for ", "wake me at "]))
def test_a_time_of_day_is_the_one_said(hour: int, minute: int, half: str, lead: str) -> None:
    got = parse_when(f"{lead}{hour}:{minute:02d} {half}", now_epoch=NOW, tz_name="America/New_York")
    assert (got.kind, got.hour, got.minute) == ("clock", hour % 12 + (12 if half == "pm" else 0), minute)


# ---- nothing on a negated sentence ----------------------------------------------------------------------------------------------

NEGATIONS = ["don't", "do not", "don’t", "never", "please don't", "no, don't", "hey, never", "can you not", "I didn't ask you to", "please do not"]
THINGS = st.sampled_from(["milk", "eggs", "dog food", "batteries"])
NAMES = st.sampled_from(["pasta", "egg", "laundry"])
COMMANDS = st.one_of(
    st.builds("set a timer for {} minutes".format, st.integers(2, 59)),
    st.builds("set a {} timer for 5 minutes".format, NAMES),
    st.builds("cancel the {} timer".format, NAMES),
    st.just("cancel all timers"),
    st.just("how long is left on the timer"),
    st.just("list my timers"),
    st.builds("add {} to the shopping list".format, THINGS),
    st.builds("remove {} from the shopping list".format, THINGS),
    st.builds("tick off {} on the shopping list".format, THINGS),
    st.just("clear the shopping list"),
    st.just("delete the shopping list"),
    st.just("read the shopping list"),
)
ACTING = ("set_timer", "cancel_timer", "query_timer", "list_timers", "list")


def _acts(name: str, text: str) -> bool:
    got = READERS[name](text)
    return got is not None and not isinstance(got, HandOn)


@PROPS
@given(no=st.sampled_from(NEGATIONS), command=COMMANDS, end=st.sampled_from(["", ".", " please", ", thanks"]))
def test_a_negated_command_is_never_carried_out(no: str, command: str, end: str) -> None:
    assert any(_acts(name, command) for name in ACTING), "not a command at all, so this would prove nothing"
    for name in ACTING:
        assert not _acts(name, f"{no} {command}{end}"), name


@PROPS
@given(command=COMMANDS, after=st.sampled_from([", don't", ". No, don't", ", never mind", ", actually don't", ", don't do that"]))
@example(command="tick off milk on the shopping list", after=", don't")
def test_a_command_taken_back_is_never_carried_out(command: str, after: str) -> None:
    got = parse_list_turn(command + after)
    assert not isinstance(got, ParsedListTurn), got
    assert parse_set_timer_args(command + after) is None
    assert parse_cancel_timer_args(command + after) is None


YES = ["yes", "yeah", "yep", "sure", "go ahead", "do it", "ok", "please"]
NO = ["no", "nope", "don't", "do not", "not", "never mind", "cancel", "wait", "stop"]


@PROPS
@given(yes=st.lists(st.sampled_from(YES), max_size=2), no=st.sampled_from(NO), more=st.lists(st.sampled_from(YES), max_size=2),
       joint=st.sampled_from([" ", ", "]))
def test_an_answer_with_a_no_in_it_is_never_a_yes(yes: list[str], no: str, more: list[str], joint: str) -> None:
    answer = joint.join([*yes, no, *more])
    assert parse_yes_no_answer(answer, mode="confirm") != "yes"
    # "cancel" and "stop" do not end a "shall I read on?" that somebody then says yes to
    if no not in ("cancel", "stop", "wait") or not more:
        assert parse_yes_no_answer(answer, mode="continue") != "yes"
