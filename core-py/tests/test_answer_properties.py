"""Properties of how the core reads a yes or a no, and an alarm or reminder that was negated or taken back.
Hypothesis runs the same examples every time (``derandomize``)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from hypothesis import example, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.confirm import read_answer, read_offer_answer
from test_alarms_understood import Talk

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=300)
TURNS = settings(PROPS, max_examples=60)  # each makes a database

ACTIONS = st.sampled_from(["", "unlock the front door", "turn off the heating", "delete the shopping list"])
YES = ["yes", "yeah", "yep", "sure", "do it", "go ahead", "please", "ok"]
NO = ["no", "nope", "don't", "do not", "not", "never mind", "cancel", "wait", "stop", "not yet"]
WORDS = YES + NO + "the front door unlock it that but if later and , . ? ! ' 9".split()


@PROPS
@given(text=st.one_of(st.text(max_size=120), st.lists(st.sampled_from(WORDS), max_size=20).map(" ".join)), action=ACTIONS)
def test_no_answer_reader_raises(text: str, action: str) -> None:
    assert read_answer(text, action=action) in ("yes", "no", "yes and more", None)
    assert read_offer_answer(text) in ("yes", "no", None)


@PROPS
@given(yes=st.lists(st.sampled_from(YES), max_size=2), no=st.sampled_from(NO), more=st.lists(st.sampled_from(YES), max_size=2),
       joint=st.sampled_from([" ", ", "]), action=ACTIONS)
def test_an_answer_with_a_no_in_it_is_never_a_yes(yes: list[str], no: str, more: list[str], joint: str, action: str) -> None:
    answer = joint.join([*yes, no, *more])
    assert read_answer(answer, action=action) != "yes"
    assert read_offer_answer(answer) != "yes"


@PROPS
@given(unit=st.sampled_from(["yes ", "no ", "ok ", "please ", "it ", "do ", "   ", ", ", "the door "]),
       head=st.sampled_from(["", "yes ", "no ", "yes unlock "]), tail=st.sampled_from(["", "x", "?x"]))
def test_a_long_answer_is_read_quickly(unit: str, head: str, tail: str) -> None:
    text = head + unit * (1500 // len(unit)) + tail
    began = time.perf_counter()
    read_answer(text, action="unlock the front door")
    read_offer_answer(text)
    assert time.perf_counter() - began < 2.0


COMMANDS = st.sampled_from([
    "set an alarm for 7 am", "wake me up at 7 am", "remind me at 7 am to feed the cat", "set a reminder for 5 pm to call Theo",
])
NEGATIONS = ["don't", "do not", "never", "please don't", "no, don't", "can you not", "I didn't ask you to", "I don't want you to", "you shouldn't"]


def _rows(said: str) -> list[str]:
    with tempfile.TemporaryDirectory() as home:
        talk = Talk(Path(home))
        try:
            talk.say(said)
            return talk.rows()
        finally:
            talk.sched._db.close()


@TURNS
@given(command=COMMANDS, no=st.sampled_from(NEGATIONS))
def test_a_negated_alarm_or_reminder_is_not_set(command: str, no: str) -> None:
    assert _rows(command), "not a command at all, so this would prove nothing"
    assert _rows(f"{no} {command}") == []


@TURNS
@given(command=COMMANDS, pause=st.sampled_from([",", "."]),
       back=st.sampled_from([" never mind", " nevermind", " don't", " no, don't", " actually don't", " don't do that", " oh never mind"]))
@example(command="remind me at 7 am to feed the cat", pause=",", back=" never mind")
def test_an_alarm_or_reminder_taken_back_after_a_pause_is_not_set(command: str, pause: str, back: str) -> None:
    assert _rows(command + pause + back) == []


def test_words_of_the_reminders_own_are_kept() -> None:
    assert len(_rows("remind me at 7 am to tell Theo never mind")) == 1
    assert len(_rows("remind me at 7 am to ask Theo, never mind the rain")) == 1
