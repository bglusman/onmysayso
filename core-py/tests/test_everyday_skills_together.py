"""Alarms, timers, reminders, announcements and music in one conversation: nothing of one may get in the way of another."""
from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
from onmysayso_tools.announce_skill import ANNOUNCE_SKILL
from onmysayso_tools.skill_spec import Skill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import HouseholdBrain
from household.config import parse_config
from household.llm import CancelHandle, TurnCancelled
from household.timers import DeviceTimers

RINA, KAEL, TARIN, WHO = "@rina:example.org", "@kael:example.org", "@tarin:example.org", "@marek:example.org"


class _Conn:
    """A voice room's connection, which keeps what the core sends it."""

    def __init__(self, room: str) -> None:
        self.room, self.busy, self.smoke = room, False, False
        self.sent: list[Any] = []
        self.stoppable: list[tuple[bool, bool]] = []
        self.plays: Callable[[str], None] | None = None  # what a satellite says when it begins to play an announcement

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)
        if isinstance(msg, m.Notify) and msg.household and self.plays is not None:
            self.plays(msg.notify_id)

    async def send_stoppable(self, running: bool, here: bool) -> None:
        self.stoppable.append((running, here))

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        raise AssertionError((code, msg, turn_id))

    @property
    def heard(self) -> list[str]:
        return [x.text for x in self.sent if isinstance(x, m.Notify)]


class _Model:
    """The chat model: it answers one sentence and never calls anything."""

    label, private_capable = "local:fake", True

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.tools: list[set[str]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, **_: Any) -> Any:
        self.asked.append(next(str(x["content"]) for x in reversed(messages) if x["role"] == "user"))
        self.tools.append({t["function"]["name"] for t in tools or ()})
        yield ("text", "MODEL")


class House:
    """The real core with three rooms; ``say`` is one turn of somebody in one of them."""

    def __init__(self, tmp_path: Path, extra: dict[str, Any] | None = None) -> None:
        gateway = {"token_sha256": "a" * 64, "gateway": True, "ceiling": "unknown", "user": None}
        people = {RINA: {"person": "Rina", "ceiling": "adult"}, KAEL: {"person": "Kael", "ceiling": "adult"},
                  TARIN: {"person": "Tarin", "ceiling": "child"}, **(extra or {})}
        self.cfg = parse_config({
            "version": 1, "state_dir": str(tmp_path / "state"), "timezone": "America/New_York",
            "llm": {"url": "http://127.0.0.1:9", "model": "m"}, "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
            "media": {"speakers": {"kitchen": "media_player.kitchen"}, "default_room": "kitchen"},
            "announce": {"mode": "ws_only"},
            "devices": [{"device_id": d, **gateway, "attested_accounts": people} for d in ("kitchen", "office", "attic")]
            + [{"device_id": "hall", "token_sha256": "b" * 64, "ceiling": "household", "user": None}],
        })
        self.brain = HouseholdBrain(self.cfg)
        self.model = _Model()
        self.brain._local_llm = self.model  # type: ignore[assignment]
        self.devices = {d.device_id: d for d in self.cfg.web_devices().values()}
        self.conns: dict[tuple[str, str], _Conn] = {}
        self.n = 0

    async def enter(self, account: str, room: str) -> _Conn:
        conn = self.conns[(account, room)] = _Conn(room)
        conn.plays = lambda notify_id: self.brain.timers.announcement_state(room, notify_id, "playing")
        await self.brain.on_connect(self.devices[room], conn)
        await self.brain.on_speaker_message(self.devices[room], conn, m.SpeakerIdentify(account, "voice", 0.9))
        return conn

    async def say(self, text: str, account: str = RINA, room: str = "kitchen", *, how: str = "voice", source: str = "wake",
                  playing: bool = False, mode: str = "normal", hint: str | None = None) -> str:
        self.n += 1
        parts = [d async for d in self.brain.reply(
            conn=self.conns[(account, room)], device=self.devices[room], turn_id=f"t{self.n}", text=text, mode=mode, guest=False,
            child=False, speaker=m.TurnSpeaker(account, voice=m.SpeakerVoice(how=how, **({} if how == "voice" else {"why": "too_short"}))),
            turn_source=source, playing=playing, privacy_hint=hint)]
        await asyncio.sleep(0.02)
        return "".join(parts)

    def entries(self) -> list[tuple[str, str, int]]:
        return list(self.brain.timers._db.execute("SELECT kind, label, fired FROM timers ORDER BY id").fetchall())

    async def due(self) -> None:
        """Everything that is set comes due now."""
        await asyncio.sleep(0.02)  # what was set just now is waiting for its own time first
        for (tid,) in self.brain.timers._db.execute("SELECT id FROM timers WHERE fired IN (0, 3)").fetchall():
            self.brain.timers._db.execute("UPDATE timers SET due_epoch = ? WHERE id = ?", (time.time() - 0.01, tid))
            self.brain.timers._schedule_task(tid, time.time())
        await asyncio.sleep(0.15)


@asynccontextmanager
async def house(tmp_path: Path, extra: dict[str, Any] | None = None) -> AsyncIterator[House]:
    home = House(tmp_path, extra)
    await home.brain.startup()
    try:
        yield home
    finally:
        await home.brain.shutdown()


def scene(tmp_path: Path, play: Callable[[House], Awaitable[None]], extra: dict[str, Any] | None = None) -> None:
    async def run() -> None:
        async with house(tmp_path, extra) as home:
            await play(home)

    asyncio.run(asyncio.wait_for(run(), 30))


# ------------------------------------------------------------------ "cancel the timer" and "cancel the alarm"


@pytest.mark.parametrize("words", ["cancel the timer", "cancel all timers"])
def test_cancelling_timers_leaves_alarms_and_reminders(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        assert "Alarm for" in await home.say("set an alarm for 6:30 am")
        assert "Reminder to" in await home.say("remind me at 8 am to water the plants")
        timers = home.brain.timers
        assert timers.remaining("kitchen", owner="rina") == [] and timers.open_items("kitchen", owner="rina") == []
        mine = DeviceTimers(timers, "kitchen", "rina")
        assert mine.remaining() == []
        assert (mine.cancel_all() if "all" in words else mine.cancel_label("water the plants")) == 0
        assert mine.cancel_all() == 0
        assert [e[0] for e in home.entries()] == ["alarm", "reminder"]
        timers.set_timer("kitchen", 300, "tea", owner="rina")
        assert mine.cancel_all() == 1
        assert [e[0] for e in home.entries()] == ["alarm", "reminder"]

    scene(tmp_path, play)


def test_cancelling_the_alarm_leaves_the_timer(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        home.brain.timers.set_timer("kitchen", 300, "tea", owner="rina")
        assert await home.say("cancel the alarm") == "No matching alarms were set."
        assert await home.say("cancel all my reminders") == "No matching reminders found."
        assert [e[0] for e in home.entries()] == ["timer"]

    scene(tmp_path, play)


# ------------------------------------------------------------------ "stop"


def test_stop_ends_the_alarm_then_the_music_and_an_announcement_changes_nothing(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        await home.say("set an alarm for 6:30 am")
        quieter = home.brain._quieter
        assert quieter is not None
        asked: list[str] = []

        def plays_here(_room: str | None, words: str, *, device_id: str | None = None) -> dict[str, Any] | None:  # as if music of ours plays in the kitchen
            asked.append(words)
            return {"action": "stop", "room": "kitchen"} if words == "stop" else None

        quieter.asked_here = plays_here  # type: ignore[method-assign]
        await home.due()
        assert rina.heard == ["Your 6:30 AM alarm is ringing."] and rina.stoppable[-1] == (False, True)
        assert "Told the kitchen" in await home.say("tell the kitchen that dinner is ready", KAEL, "office")
        assert rina.heard[-1] == "Kael says: dinner is ready."
        # Beside music a short "stop" is no voice the core can be sure of: it may be the television, so the alarm is only put off.
        asked.clear()
        assert (await home.say("stop", source="followup", how="none", playing=True, hint="restricted")).endswith("It will ring again in 5 minutes.")
        await home.due()
        assert (await home.say("stop", source="followup", how="none", hint="restricted")).endswith("Alarm stopped.")
        assert "stop" not in asked  # the music was not touched
        assert not home.brain.timers.is_ringing("kitchen") and rina.stoppable[-1][1] is False
        said = await home.say("stop", source="followup")
        assert asked == ["stop"] and said not in ("Okay.", "MODEL")  # the next one is about the music, not about what rang

    scene(tmp_path, play)


def test_anybody_in_the_room_may_stop_an_alarm_but_nobody_elsewhere(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        for who, room in ((RINA, "kitchen"), (KAEL, "kitchen"), (TARIN, "office")):
            await home.enter(who, room)
        await home.say("wake me every day at 6:30 am")
        await home.due()
        timers = home.brain.timers
        assert await home.say("stop", TARIN, "office") != "Alarm stopped." and timers.is_ringing("kitchen")
        assert await home.say("snooze for five minutes", KAEL) == "Alarm snoozed for 5 minutes."
        await home.due()
        assert await home.say("stop", KAEL) == "Alarm stopped."
        assert home.entries() == [("alarm", "", 0)]  # every day: it rings again tomorrow

    scene(tmp_path, play)


@pytest.mark.parametrize("words", ["stop", "please stop", "turn it off", "turn off my alarm", "be quiet"])
def test_a_ringing_alarm_ends_in_the_usual_words_and_a_daily_one_stays_set(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("wake me every day at 6:30 am")
        await home.due()
        assert await home.say(words, source="followup") == "Alarm stopped."
        assert home.entries() == [("alarm", "", 0)]

    scene(tmp_path, play)


def test_each_ring_is_heard_and_so_is_tomorrows(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.say("wake me every day at 6:30 am")
        for _ in range(3):
            await home.due()
            await asyncio.sleep(1.0)  # an id counts in seconds: rings are a minute apart
        rings = [x.notify_id for x in rina.sent if isinstance(x, m.Notify)]
        assert len(rings) == 3 == len(set(rings))  # a voice client says one id once

    scene(tmp_path, play)


def test_snooze_said_to_a_timer_is_not_answered_with_there_is_no_alarm(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        assert await home.say("snooze") == "No alarm is ringing right now."
        home.brain.timers.set_timer("kitchen", 300, "tea", owner="rina")
        await home.due()
        assert await home.say("snooze", source="followup") == "MODEL"

    scene(tmp_path, play)


# ------------------------------------------------------------------ all at once


def test_a_timer_an_alarm_and_an_announcement_in_the_same_second_are_all_heard_once(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        await home.say("set an alarm for 6:30 am")
        home.brain.timers.set_timer("kitchen", 300, "tea", owner="rina")
        await asyncio.gather(home.due(), home.say("tell everybody dinner is ready", KAEL, "office"))
        await asyncio.sleep(0.1)
        assert sorted(rina.heard) == ["Kael says: dinner is ready.", "Your 6:30 AM alarm is ringing.", "Your tea timer is done."]
        kinds = {x.text: x.kind for x in rina.sent if isinstance(x, m.Notify)}
        assert kinds["Your 6:30 AM alarm is ringing."] == "alarm" and kinds["Your tea timer is done."] == "timer"
        assert await home.say("stop") == "Alarm stopped."
        assert not home.brain.timers.is_ringing("kitchen")

    scene(tmp_path, play)


# ------------------------------------------------------------------ whom a reminder reaches


def test_a_reminder_for_somebody_beside_others_says_only_that_there_is_one(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael, child = await home.enter(KAEL, "office"), await home.enter(TARIN, "office")
        assert "for Kael" in await home.say("remind kael at 5 pm to hide the presents")
        await home.due()
        assert kael.heard == ["You have a reminder."] and child.heard == []

    scene(tmp_path, play)


def test_a_reminder_reaches_somebody_in_a_private_conversation_and_only_them(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        tarin = await home.enter(TARIN, "attic")
        await home.say("remind kael at 5 pm to call the clinic")
        await home.say("what should I tell the doctor", KAEL, "office", mode="private")
        await home.due()
        assert kael.heard == ["Reminder: call the clinic."] and rina.heard == tarin.heard == []
        # and in private nobody is given one, nor is one kept for oneself
        before = home.entries()
        await home.say("remind rina at 6 pm to call the clinic", KAEL, "office", mode="private")
        await home.say("tell the kitchen that I am ill", KAEL, "office", mode="private")
        assert home.entries() == before and rina.heard == []

    scene(tmp_path, play)


# ------------------------------------------------------------------ an open question


def test_an_announcement_in_the_middle_of_a_question_does_not_lose_it(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        assert await home.say("set an alarm for 5:30") == "Did you mean 5:30 AM or 5:30 PM?"
        await home.say("tell the kitchen that dinner is ready", KAEL, "office")
        assert rina.heard == ["Kael says: dinner is ready."]
        assert "5:30" in await home.say("AM", source="followup") and [e[0] for e in home.entries()] == ["alarm"]

    scene(tmp_path, play)


def test_the_answer_to_whom_belongs_to_the_question_and_not_to_an_alarm(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        await home.say("set an alarm for 5:30")
        assert await home.say("tell everybody") == "What would you like me to say?"  # another question takes its place
        assert "Told the office" in await home.say("dinner is ready", source="followup")
        assert kael.heard == ["Rina says: dinner is ready."] and home.entries() == []

    scene(tmp_path, play)


# ------------------------------------------------------------------ the television


@pytest.mark.parametrize("words", [
    "set an alarm for 6:30 am", "wake me at 7 am", "remind me at 5 pm to buy one now", "remind kael at 5 pm to buy one now",
    "tell everybody dinner is ready", "announce that the show begins", "cancel all my alarms",
])
@pytest.mark.parametrize("source", ["wake", "followup"])
def test_a_voice_that_may_be_the_television_changes_and_announces_nothing(tmp_path: Path, words: str, source: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        await home.say("set an alarm for 9 am")
        before = home.entries()
        await home.say(words, how="none", source=source, playing=True)
        assert home.entries() == before and kael.heard == []

    scene(tmp_path, play)


# ------------------------------------------------------------------ what nobody promised


@pytest.mark.parametrize("words", [
    "tell everybody at six that dinner is ready", "tell everybody at six dinner is ready", "at six tell everybody dinner is ready",
    "tell the office in ten minutes that dinner is ready", "announce at 6 pm that dinner is ready", "in an hour tell everybody dinner is ready",
    "tell everybody tomorrow morning that the bus is late", "tomorrow at noon announce that lunch is ready",
    "tell the kids every evening at eight to go to bed", "tell kael at half past six to come down", "tell everybody at six",
])
def test_an_announcement_for_later_is_not_made_now(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael, tarin = await home.enter(KAEL, "office"), await home.enter(TARIN, "attic")
        said = await home.say(words)
        assert "MODEL" in said or "only announce right away" in said, said
        await home.say("everybody", source="followup")
        assert kael.heard == tarin.heard == [] and home.entries() == []

    scene(tmp_path, play)


@pytest.mark.parametrize(("words", "heard"), [
    ("tell everybody that we leave at six", "Rina says: we leave at six."),
    ("tell everybody dinner is at six", "Rina says: dinner is at six."),
    ("announce that we leave in ten minutes", "Rina says: we leave in ten minutes."),
    ("tell everybody tomorrow is a holiday", "Rina says: tomorrow is a holiday."),
    ("tell the office to come down at noon", "Rina asks the office to come down at noon."),
])
def test_a_time_in_the_message_belongs_to_the_message(tmp_path: Path, words: str, heard: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        await home.say(words)
        assert kael.heard == [heard]

    scene(tmp_path, play)


@pytest.mark.parametrize("words", [
    "remind everybody at 6 pm to come down", "remind everyone to come down at 6 pm", "remind the kids at 6 pm to come down",
    "remind us all at 6 pm to come down", "at 6 pm remind everybody to come down", "remind kael and rina at 6 pm to come down",
    "remind my sister at 6 pm to come down", "set a reminder for everybody at 6 pm to come down",
])
def test_a_reminder_for_everybody_is_neither_set_for_one_nor_announced(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        said = await home.say(words)
        assert "MODEL" in said or "one person at a time" in said, said
        assert home.entries() == [] and kael.heard == []

    scene(tmp_path, play)


def test_a_room_with_a_connection_for_each_person_hears_an_announcement_once(tmp_path: Path) -> None:
    """A voice satellite connects once for each account of its people, and speaks what any of them is sent."""
    async def play(home: House) -> None:
        for who in (RINA, KAEL, TARIN):
            await home.enter(who, "kitchen")
        office = [await home.enter(who, "office") for who in (RINA, KAEL, TARIN)]
        office[0].busy = True  # somebody is talking there on one of them; that does not make it two
        assert await home.say("tell everybody dinner is ready") == "Told the office."
        assert [t for c in office for t in c.heard] == ["Rina says: dinner is ready."]
        assert [t for (_, room), c in home.conns.items() if room == "kitchen" for t in c.heard] == []
        assert await home.say("tell kael to come down") == "Told the office."
        assert sorted(t for c in office for t in c.heard) == ["Kael, Rina asks you to come down.", "Rina says: dinner is ready."]

    scene(tmp_path, play)


# ------------------------------------------------------------------ the list of abilities (docs/skills.md) against the real core


@pytest.mark.parametrize(("label", "ceiling"), [
    ("grown-up", "adult"), ("teen", "teen"), ("guest", "guest"), ("child", "child"), ("unknown voice", "unknown"),
])
def test_what_the_list_says_people_may_do_is_what_the_core_does(tmp_path: Path, label: str, ceiling: str) -> None:
    def listed(skill: Skill, otherwise: str = "") -> bool:
        text = skill.who_may()
        less = {x for part in text.split("; ")[1:] if part.endswith(f": {otherwise}") for x in part.split(": ")[0].split(", ")}
        return label in text.split(" (")[0].split(", ") and not (otherwise and label in less)

    async def play(home: House) -> None:
        await home.enter(WHO, "kitchen")
        office = await home.enter(RINA, "office")
        beside = await home.enter(RINA, "kitchen")
        await home.say("tell the office that tea is ready", WHO)
        assert bool(office.heard) is listed(ANNOUNCE_SKILL, "only to the room they are in")
        said = await home.say("tell the kitchen that tea is ready", WHO)
        assert ("Told" in said or "connected" in said or "reach" in said) is listed(ANNOUNCE_SKILL), said
        assert not beside.heard or label == "guest"
        await home.say("remind rina at 5 pm to call the clinic", WHO)
        assert (len(home.entries()) == 1) is listed(REMINDER_SKILL, "only for themselves")
        home.brain.timers._db.execute("DELETE FROM timers")
        assert "Alarm for" in await home.say("set an alarm for 6:30 am", WHO) and listed(ALARM_SKILL)
        home.brain.on_disconnect(home.devices["kitchen"], home.conns[(WHO, "kitchen")])
        assert len(home.entries()) == 1  # kept for a visitor too, but once: see test_alarms_understood

    scene(tmp_path, play, extra={WHO: {"person": "Marek", "ceiling": ceiling}})


def test_what_the_list_says_of_a_shared_device_is_what_the_core_does(tmp_path: Path) -> None:
    """ "Household" in the list: a device of the house, and nobody knows who speaks. What is set on it stays there."""
    async def play(home: House) -> None:
        office = await home.enter(RINA, "office")
        hall, device = _Conn(""), home.devices["hall"]
        await home.brain.on_connect(device, hall)

        async def say(turn: str, text: str) -> str:
            return "".join([d async for d in home.brain.reply(conn=hall, device=device, turn_id=turn, text=text, mode="normal", guest=False, child=False)])

        await say("h1", "tell the office that tea is ready")
        await say("h2", "remind rina at 5 pm to call the clinic")
        await asyncio.sleep(0.05)
        assert office.heard == [] and home.entries() == []
        assert "Alarm for" in await say("h3", "set an alarm for 6:30 am")
        home.brain.on_disconnect(device, hall)
        assert [e[0] for e in home.entries()] == ["alarm"]
        for skill, otherwise in ((ANNOUNCE_SKILL, "only to the room they are in"), (REMINDER_SKILL, "only for themselves")):
            assert any("household" in part and part.endswith(otherwise) for part in skill.who_may().split("; ")[1:])
        assert "household" not in ALARM_SKILL.who_may().split("; ", 1)[1]

    scene(tmp_path, play)


def test_a_turn_that_is_broken_off_leaves_no_alarm(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        cancel = CancelHandle()
        mine = DeviceTimers(home.brain.timers, "kitchen", "rina", cancel=cancel)
        mine.set_alarm(time.time() + 600, wall_time="06:30")
        mine.commit()
        mine.set_reminder(time.time() + 600, label="water the plants")
        mine.rollback()  # the reply was never heard
        with pytest.raises(TurnCancelled):
            mine.set_alarm(time.time() + 900, wall_time="07:00")
        assert [e[0] for e in home.entries()] == ["alarm"]

    scene(tmp_path, play)


def test_a_voice_lowered_to_restricted_is_judged_as_unknown_for_announcements(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        said = await home.say("tell the office dinner is ready", account=RINA, room="kitchen", hint="restricted")
        assert kael.heard == []
        assert "don't recognize your voice" in said.lower(), said

    scene(tmp_path, play)
