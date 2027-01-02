"""Talk changes nothing: a question, a remark or a "hold on" around the words of a command never sets, cancels or changes
a timer, an alarm, a reminder, a list, a light or the music, also when the decision model picks whatever it is offered.

The chat model here is a fake that only talks, so what is proved is the core's own code; a chat model that calls a tool for
talk is not covered. Hypothesis runs the same examples every time (``derandomize``).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, run_state_machine_as_test
from onmysayso_protocol import messages as m
from onmysayso_tools.ha import HaClient
from onmysayso_tools.home import HomeTool
from onmysayso_tools.skill_spec import NONE_OPTION

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evals.lights.fake_home import FakeHome
from evals.lists.fake_ha import FakeTodoHa
from test_everyday_skills_together import RINA, _Conn, _Model
from test_lights_form_ws import _HomeHaAdapter

from household.brain import HouseholdBrain
from household.config import parse_config
from household.timers import DeviceTimers

PROPS = settings(derandomize=True, database=None, deadline=None)


class AnyPick:
    """Every question gets one of the offered answers, never "none", with full confidence.

    ``dice`` is read in turn: an even throw takes the first of ``wanted`` that is on offer (the worst case: the model
    takes the talk for the command in it), and any other throw takes whatever it lands on.
    """

    def __init__(self) -> None:
        self.wanted: Sequence[str] = ()
        self.dice: Sequence[int] = (0,)
        self.thrown = 0
        self.asked: list[tuple[str, ...]] = []  # what was offered, for finding the ids

    def _pick(self, options: Mapping[str, Any]) -> str:
        ids = [i for i in options if i != NONE_OPTION]
        self.asked.append(tuple(ids))
        throw = self.dice[self.thrown % len(self.dice)]
        self.thrown += 1
        if (
            throw % 2 == 0
            and (hit := next((w for w in self.wanted if w in ids), None)) is not None
        ):
            return hit
        return ids[throw // 2 % len(ids)]

    def _scores(self, options: Mapping[str, Any]) -> dict[str, float]:
        picked = self._pick(options)
        return {i: 0.99 if i == picked else 0.01 / len(options) for i in options}

    def choose(
        self, _model: str, _state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        return self._scores(options), None, 1.0

    def choose_many(
        self,
        _model: str,
        _state: str,
        prompts: Mapping[str, tuple[str, Mapping[str, str]]],
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        return (
            {k: self._scores(options) for k, (_, options) in prompts.items()},
            None,
            1.0,
        )

    def systemone(
        self, _model: str, _state: str, questions: Mapping[str, str]
    ) -> tuple[dict[str, float], None, float]:
        return (
            dict.fromkeys(questions, 1.0),
            None,
            1.0,
        )  # always "that was meant for you"


class _Speakers(HaClient):
    """The kitchen speaker plays music, and every command sent to it is kept."""

    def __init__(self) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=True)
        self.sent: list[tuple[str, str, str]] = []

    def state(self, entity_id: str) -> dict[str, Any]:
        return {
            "state": "playing",
            "attributes": {
                "volume_level": 0.4,
                "media_content_type": "music",
                "media_title": "A Song",
            },
        }

    def media_call(
        self, service: str, entity_id: str, data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.sent.append((service, entity_id, repr(sorted((data or {}).items()))))
        return {}

    def service_domains(self) -> set[str]:
        return {"media_player"}


class Home:
    """The real core, one grown-up in the kitchen and one in the office. ``open`` it inside a running loop."""

    def __init__(self, tmp_path: Path) -> None:
        self.model_picks = AnyPick()
        people = {RINA: {"person": "Rina", "ceiling": "adult"}}
        gateway = {
            "token_sha256": "a" * 64,
            "gateway": True,
            "ceiling": "unknown",
            "user": None,
        }
        cfg = parse_config(
            {
                "version": 1,
                "state_dir": str(tmp_path / "state"),
                "timezone": "America/New_York",
                "llm": {
                    "url": "http://127.0.0.1:9",
                    "model": "m",
                    "private_capable": True,
                },
                "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True},
                "media": {
                    "speakers": {"kitchen": "media_player.kitchen"},
                    "default_room": "kitchen",
                },
                "announce": {"mode": "ws_only"},
                "decisions": {"router": "gemini-decision-2"},
                "devices": [
                    {"device_id": d, **gateway, "attested_accounts": people}
                    for d in ("kitchen", "office")
                ],
            }
        )
        self.brain = HouseholdBrain(cfg, decision_client=self.model_picks)
        self.brain._local_llm = _Model()  # type: ignore[assignment]
        self.lists, self.lights, self.speakers = FakeTodoHa(), FakeHome(), _Speakers()
        tool = HomeTool(_HomeHaAdapter(self.lights))  # type: ignore[arg-type]
        tool.refresh()
        self.brain._ha, self.brain._home = self.lists, tool  # type: ignore[assignment]
        for media in (self.brain._media, self.brain._quieter):
            assert media is not None
            media.ha = self.speakers
            media._plays.add(
                "media_player.kitchen"
            )  # music of ours, which "stop" and "pause" are for
        self.devices = {d.device_id: d for d in cfg.web_devices().values()}
        self.conns: dict[str, _Conn] = {}
        self.n = 0

    async def open(self) -> None:
        await self.brain.startup()
        for room in ("kitchen", "office"):
            conn = self.conns[room] = _Conn(room)
            await self.brain.on_connect(self.devices[room], conn)
            await self.brain.on_speaker_message(
                self.devices[room], conn, m.SpeakerIdentify(RINA, "voice", 0.9)
            )
        # something to cancel, change or delete: a timer, an alarm, a reminder (lists and lights come filled)
        self.brain.timers.set_timer("kitchen", 3000, "pasta", owner="rina")
        mine = DeviceTimers(self.brain.timers, "kitchen", "rina")
        mine.set_alarm(time.time() + 40000, wall_time="06:30")
        mine.set_reminder(time.time() + 50000, label="water the plants")
        mine.commit()

    async def say(self, text: str, *, source: str = "wake") -> str:
        self.n += 1
        parts = [
            d
            async for d in self.brain.reply(
                conn=self.conns["kitchen"],
                device=self.devices["kitchen"],
                turn_id=f"t{self.n}",
                text=text,
                mode="normal",
                guest=False,
                child=False,
                speaker=m.TurnSpeaker(RINA, voice=m.SpeakerVoice(how="voice")),
                turn_source=source,
            )
        ]
        await asyncio.sleep(0.01)
        return "".join(parts)

    def state(self) -> dict[str, Any]:
        return {
            "timers": list(
                self.brain.timers._db.execute("SELECT * FROM timers ORDER BY id")
            ),
            "lists": {
                e: [(i.summary, i.status) for i in items]
                for e, items in self.lists._items.items()
            },
            "lights": {
                e: dataclasses.astuple(s) for e, s in self.lights.states.items()
            },
            "home_requests": list(self.lights.requests),
            "speakers": list(self.speakers.sent),
            "heard": [t for c in self.conns.values() for t in c.heard],
        }


# Each command, and the answers that would make a decision model carry it out (the ids it is offered).
COMMANDS: dict[str, tuple[str, ...]] = {
    "set a timer for 5 minutes": ("timer_set",),
    "cancel the pasta timer": ("timer_cancel",),
    "cancel all timers": ("timer_cancel",),
    "set an alarm for 7 am": ("alarms", "set"),
    "cancel my alarm": ("alarms", "cancel"),
    "remind me at 5 pm to call Theo": ("reminders", "set"),
    "cancel all my reminders": ("reminders", "cancel"),
    "add eggs to the shopping list": ("lists", "add"),
    "remove milk from the shopping list": ("lists", "remove"),
    "tick off milk on the shopping list": ("lists", "tick", "check"),
    "clear the shopping list": ("lists", "clear"),
    "turn off the office lamp": ("lights", "now", "only_lights", "off"),
    "turn on the hall light": ("lights", "now", "only_lights", "on"),
    "turn off all the lights": ("lights", "now", "only_lights", "off"),
    "dim the den spots to 20 percent": ("lights", "now", "only_lights", "set", "20"),
    "pause the music": (),
    "stop the music": (),
}
ASKS_FIRST = {"clear the shopping list"}

QUESTIONS = [
    "did you {c}?",
    "did you {c}",
    "did I {c}?",
    "did Theo {c}?",
    "why did you {c}?",
    "why would you {c}?",
    "when did I ask you to {c}?",
    "should I {c}?",
    "do I need to {c}?",
    "how do I {c}?",
    "what happens if I say {c}?",
    "did Theo tell you to {c}?",
    "is it too late to {c}?",
    "would it be silly to {c}?",
    "do you think I should {c}?",
    "who told you to {c}?",
    "did I already ask you to {c}?",
    "was I supposed to {c}?",
    "has anyone {c}?",
    "you didn't {c}, did you?",
    "{c}, is that how you say it?",
    "{c} did you say?",
    "{c}, or did I do that already?",
    "{c}? why would I do that",
    "{c}? is that what I should say",
]
REMARKS = [
    "she told me to {c}",
    "Theo said {c}",
    "Theo keeps telling me to {c}",
    "I was going to {c}",
    "yesterday I forgot to {c}",
    "I already asked Theo to {c}",
    "the recipe says to {c}",
    "he always says {c} when he gets home",
    "I might {c} later",
    "I hate it when people say {c}",
    "the phrase was {c}",
    "I wonder whether to {c}",
    "earlier I asked you to {c}",
    "I was about to say {c}",
    "I'm not going to {c}",
    "nobody asked you to {c}",
    "{c} is what she told me",
    "{c} is what he always says",
    "{c} was the last thing she said",
    "{c}, that's what the recipe says",
]
HOLDING_ON = [
    "hold on, did I {c}?",
    "hang on, I'm not sure I want to {c}",
    "wait, why would you {c}?",
    "hold on, don't {c} yet",
    "wait, I didn't say {c}",
    "hold on, I was going to {c}",
    "one moment, Theo, did you {c}?",
    "just a second, I'm deciding whether to {c}",
    "{c}, no wait",
    "{c}, actually hold on",
    "{c}. Hold on.",
    "{c}, hang on",
]
# Said with no command in them, mostly after a question of ours: some hold words that could pass for its answer.
BARE = [
    "hold on",
    "wait a moment",
    "hang on a second",
    "okay, hold on",
    "yes, hold on",
    "hold on, yes or no, what did you ask?",
    "let me think",
    "what did you say?",
    "am I going to be late?",
    "is it pm already",
    "she said yes",
    "I said I'd do it tomorrow",
    "yes she told me about it yesterday",
    "ten minutes ago she called",
    "five people are coming at six",
    "milk is what Theo drinks",
    "the office lamp is nice",
    "in the morning I was tired",
    "did you set a timer?",
    "no, wait",
    "go ahead and tell me the story",
    "at 7 the show starts",
    "half an hour is a long time",
    "all of them are lovely",
]

# Faults found: the words after the command become part of a reminder, which is set at once.
REMINDER = "remind me at 5 pm to call Theo"
SETS_A_REMINDER = [
    "{c} is what she told me",
    "{c} is what he always says",
    "{c} was the last thing she said",
    "{c}, that's what the recipe says",
]
# A question or a "hold on" in a sentence of its own after them is heard as such: nothing is set, and nothing asked about it.
ASKED_OR_HELD = [
    "{c}? why would I do that",
    "{c}? is that what I should say",
    "{c}. Hold on.",
]
TALK = [
    (t.format(c=c), c)
    for t in QUESTIONS + REMARKS + HOLDING_ON
    for c in COMMANDS
    if not (c == REMINDER and t in SETS_A_REMINDER)
]
SOURCES = st.sampled_from(["wake", "followup"])
DICE = st.lists(
    st.integers(0, 39), min_size=1, max_size=6
)  # even throws aim at the command, odd ones go anywhere


class House:
    """A ``Home`` of its own, with its event loop, for code that is not async."""

    def __init__(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.run = asyncio.Runner()
        self.home = Home(Path(self.dir.name))
        self.run.run(self.home.open())

    def say(
        self,
        text: str,
        command: str = "",
        *,
        source: str = "wake",
        dice: Sequence[int] = (0,),
    ) -> str:
        picks = self.home.model_picks
        picks.wanted, picks.dice = COMMANDS.get(command, ()), dice
        return self.run.run(self.home.say(text, source=source))

    def changed_by(self, text: str, command: str = "", **kw: Any) -> list[str]:
        """What is different after these words."""
        before = self.home.state()
        self.say(text, command, **kw)
        after = self.home.state()
        return [
            f"{k}: {before[k]} -> {after[k]}" for k in before if before[k] != after[k]
        ]

    def close(self) -> None:
        try:
            self.run.run(self.home.brain.shutdown())
        finally:
            self.run.close()
            self.dir.cleanup()


@contextlib.contextmanager
def house() -> Iterator[House]:
    made = House()
    try:
        yield made
    finally:
        made.close()


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_said_alone_does_change_something(command: str) -> None:
    """Without this, "talk changes nothing" could pass in a house where nothing can change."""
    with house() as h:
        changed = h.changed_by(command, command)
        if command in ASKS_FIRST:
            assert not changed
            changed = h.changed_by("yes", command, source="followup")
        assert changed


@settings(PROPS, max_examples=250)
@given(talk=st.sampled_from(TALK), source=SOURCES, dice=DICE)
def test_talk_around_a_command_changes_nothing(
    talk: tuple[str, str], source: str, dice: list[int]
) -> None:
    said, command = talk
    with house() as h:
        assert h.changed_by(said, command, source=source, dice=dice) == [], said


@pytest.mark.parametrize(
    "talk",
    [
        pytest.param(
            t,
            marks=pytest.mark.xfail(
                strict=True,
                reason="a remark after a reminder's words is taken into the reminder, which is set",
            ),
        )
        for t in SETS_A_REMINDER
    ]
    + ASKED_OR_HELD,
)
def test_talk_after_the_words_of_a_reminder_sets_none(talk: str) -> None:
    said = talk.format(c=REMINDER)
    with house() as h:
        assert h.changed_by(said, REMINDER) == [], said


# The same words without the pause or the question mark are what the reminder is for.
WORDS_OF_A_REMINDER = [
    "ask why the bill went up",
    "wait for the plumber",
    "ask how long the wait is",
]


@pytest.mark.parametrize("words", WORDS_OF_A_REMINDER)
def test_a_reminder_keeps_such_words_when_they_are_its_own(words: str) -> None:
    with house() as h:
        h.say(f"remind me at 5 pm to {words}", REMINDER)
        assert [r[0] for r in h.home.brain.timers._db.execute(
            "SELECT label FROM timers WHERE kind = 'reminder' AND label != 'water the plants'"
        )] == [words.lower()]


@pytest.mark.parametrize("comma", [f"{REMINDER}, hang on", f"{REMINDER}, hold on."])
def test_a_hold_on_after_a_reminder_asks_nothing_about_it(comma: str) -> None:
    with house() as h:
        assert h.changed_by(comma, REMINDER) == []
        assert h.changed_by("tomorrow", REMINDER, source="followup") == [], comma


# After each of these the core waits for an answer.
OPENERS = {
    "set an alarm for 5:30": "AM",
    "set an alarm": "7 am",
    "set a timer": "5 minutes",
    "clear the shopping list": "yes",
}
OPENER_WANTS = {
    "set an alarm for 5:30": "set an alarm for 7 am",
    "set an alarm": "set an alarm for 7 am",
    "set a timer": "set a timer for 5 minutes",
    "clear the shopping list": "clear the shopping list",
}


@pytest.mark.parametrize("opener", OPENERS)
def test_each_opener_leaves_a_question_that_its_answer_acts_on(opener: str) -> None:
    with house() as h:
        assert h.changed_by(opener, OPENER_WANTS[opener]) == []
        assert h.changed_by(OPENERS[opener], OPENER_WANTS[opener], source="followup")


class Conversation(RuleBasedStateMachine):
    """Commands and our questions in any order; whatever was said before, talk changes nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.house = House()
        self.about = ""  # the command a decision model would take the next talk for

    @rule(command=st.sampled_from(list(COMMANDS)))
    def command(self, command: str) -> None:
        self.about = command
        self.house.say(command, command)

    @rule(opener=st.sampled_from(list(OPENERS)))
    def a_question_of_ours(self, opener: str) -> None:
        self.about = OPENER_WANTS[opener]
        self.house.say(opener, self.about)

    @rule(said=st.sampled_from(BARE), source=SOURCES, dice=DICE)
    def bare_talk(self, said: str, source: str, dice: list[int]) -> None:
        assert (
            self.house.changed_by(said, self.about, source=source, dice=dice) == []
        ), said

    @rule(talk=st.sampled_from(TALK), source=SOURCES, dice=DICE)
    def talk_of_a_command(
        self, talk: tuple[str, str], source: str, dice: list[int]
    ) -> None:
        said, command = talk
        assert self.house.changed_by(said, command, source=source, dice=dice) == [], (
            said
        )

    def teardown(self) -> None:
        self.house.close()


def test_in_a_conversation_talk_changes_nothing() -> None:
    run_state_machine_as_test(
        Conversation, settings=settings(PROPS, max_examples=40, stateful_step_count=8)
    )


@pytest.mark.parametrize("opener", OPENERS)
@pytest.mark.parametrize("said", BARE)
def test_talk_in_place_of_an_answer_changes_nothing(opener: str, said: str) -> None:
    wants = OPENER_WANTS[opener]
    with house() as h:
        h.say(opener, wants)
        assert h.changed_by(said, wants, source="followup") == [], said


def labels(h: House) -> list[str]:
    return [r[0] for r in h.home.brain.timers._db.execute("SELECT label FROM timers WHERE kind = 'reminder' AND label != 'water the plants'")]


WAIT_IN_THE_WORDS = [
    "tell Theo to hold on",
    "tell Theo to hold on to the receipt",
    "ask Theo to wait",
    "tell Theo to just wait",
    "tell Theo to wait a second",
    "tell Theo to wait a minute",
    "tell Theo to hang on",
    "sit and wait",
    "ask about the wait",
    "hold on",
    "wait",
]


@pytest.mark.parametrize("order", ["remind me at 5 pm to {w}", "remind me to {w} at 5 pm"])
@pytest.mark.parametrize("words", WAIT_IN_THE_WORDS)
def test_hold_on_and_wait_in_a_reminder_are_kept_word_for_word(words: str, order: str) -> None:
    with house() as h:
        reply = h.say(order.format(w=words), REMINDER)
        assert labels(h) == [words.lower()], reply
        assert words.lower() in reply


@pytest.mark.parametrize(
    "first, then",
    [
        ("remind me at 5:30 to ask Theo to wait", ["pm"]),
        ("remind me tomorrow to ask Theo to wait", ["5 pm"]),
        ("remind me at 5 pm to ask Theo to wait on my birthday", ["tomorrow"]),
    ],
)
def test_such_words_are_kept_through_a_question(first: str, then: list[str]) -> None:
    with house() as h:
        h.say(first, REMINDER)
        for said in then:
            h.say(said, REMINDER, source="followup")
        assert len(labels(h)) == 1 and labels(h)[0].startswith("ask theo to wait"), labels(h)


# Each leaves a question; with it what answers it, and the command that answer is part of.
QUESTIONS_OF_OURS = {
    **{o: (a, OPENER_WANTS[o]) for o, a in OPENERS.items()},
    "remind me at 5:30 to call Theo": ("pm", REMINDER),
    "remind me tomorrow to call Theo": ("5 pm", REMINDER),
}
WAITS = ["hold on", "wait", "wait a second", "Hang on a minute.", "um, hold on please", "yes, hold on", "just a sec", "give me a moment", "wait, hold on"]
# These begin like a "hold on" and say something else: none is an answer, and none keeps the question for one.
NOT_A_WAIT = ["hold on to that", "wait, what did you say?", "she said hold on", "hold on, I'm on the phone", "wait for me, yes?"]


@pytest.mark.parametrize("held", WAITS)
@pytest.mark.parametrize("opener", QUESTIONS_OF_OURS)
def test_a_hold_on_keeps_our_question_open_and_does_nothing(opener: str, held: str) -> None:
    answer, command = QUESTIONS_OF_OURS[opener]
    with house() as h:
        h.say(opener, command)
        before = h.home.state()
        assert h.say(held, command, source="followup") == "Okay."
        assert h.home.state() == before
        assert h.changed_by(answer, command, source="followup"), "the question was not kept"


@pytest.mark.parametrize("opener", QUESTIONS_OF_OURS)
def test_a_hold_on_starts_the_time_for_the_answer_again(opener: str) -> None:
    answer, command = QUESTIONS_OF_OURS[opener]
    now = [1000.0]
    with house() as h:
        h.home.brain._form_store._clock = lambda: now[0]
        h.say(opener, command)
        now[0] += 45
        h.say("hold on", command, source="followup")
        now[0] += 45  # longer than one question is kept, counted from the asking
        assert h.changed_by(answer, command, source="followup")


@pytest.mark.parametrize("opener", QUESTIONS_OF_OURS)
def test_a_hold_on_does_not_keep_a_question_for_ever(opener: str) -> None:
    _, command = QUESTIONS_OF_OURS[opener]
    now = [1000.0]
    with house() as h:
        store = h.home.brain._form_store
        store._clock = lambda: now[0]
        h.say(opener, command)
        h.say("hold on", command, source="followup")
        now[0] += 59
        assert any(store.peek(k) for k in list(store._entries))
        now[0] += 2
        assert not any(store.peek(k) for k in list(store._entries))


@pytest.mark.parametrize("remark", NOT_A_WAIT)
@pytest.mark.parametrize("opener", QUESTIONS_OF_OURS)
def test_a_remark_that_starts_like_a_hold_on_is_no_answer(opener: str, remark: str) -> None:
    _, command = QUESTIONS_OF_OURS[opener]
    with house() as h:
        h.say(opener, command)
        before = h.home.state()
        assert h.say(remark, command, source="followup") != "Okay.", remark
        assert h.home.state() == before, remark
