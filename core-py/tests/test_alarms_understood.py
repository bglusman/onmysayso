"""An alarm or a reminder is set, moved or cancelled only when every word about it was understood, and it reaches its person."""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_tools.alarm_skills import ALARM_SKILL, ALARM_STOP_DECISION, REMINDER_SKILL, AlarmStopFacts
from onmysayso_tools.alarm_time import local_zone_name, next_occurrence, parse_when, resolve_when
from onmysayso_tools.form import Ask, Executed, FormKey, FormStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.config import AnnounceMode
from household.policy_engine import PolicyDispatcher
from household.timers import ENTRY_RINGING, DeviceTimers, PersistentTimerScheduler
from test_alarms_reminders import NY, _ep, _FakeClock, _FakeConn, _run_skill
from test_everyday_skills_together import KAEL, RINA, TARIN, WHO, House, scene

NOW = _ep(2026, 6, 10, 14, 0)  # a Wednesday


class Talk:
    """One adult and the two skills, without a model. ``say`` answers an open question first, as the core does."""

    def __init__(self, tmp_path: Path, now: float = NOW, *, quiet: bool = False, owner: str = "alice") -> None:
        self.tmp, self.clock = tmp_path, _FakeClock(now)
        self.sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=self.clock, tz_name="America/New_York", may_say_hosted=lambda: False)
        self.mine = DeviceTimers(self.sched, "dev", owner, quiet=quiet, known_people={"theo": "Theo"}, remind_others_fn=lambda: True)
        self.store, self.key = FormStore(), FormKey("dev", owner)

    def say(self, text: str) -> str:
        skill = REMINDER_SKILL if "remind" in text.lower() else ALARM_SKILL
        kw: dict[str, Any] = {"tmp_path": self.tmp, "store": self.store, "key": self.key}
        if (open_f := self.store.peek(self.key)) is not None:
            owner = REMINDER_SKILL if open_f.form_name == "reminders" else ALARM_SKILL
            if (out := _run_skill(owner, text, self.mine, open_only=True, **kw)) is not None:
                return self._said(out)
        return self._said(_run_skill(skill, text, self.mine, **kw))

    @staticmethod
    def _said(out: Any) -> str:
        return out.question if isinstance(out, Ask) else out.spoken if isinstance(out, Executed) else f"<{out.reason}>"

    def rows(self) -> list[str]:
        """ "Thu 11 06:30 daily water the plants" for each, soonest first."""
        got = self.sched._db.execute("SELECT due_epoch, recur, label FROM timers WHERE fired = 0 ORDER BY due_epoch, id").fetchall()
        return [" ".join(x for x in (dt.datetime.fromtimestamp(d, NY).strftime("%a %-d %H:%M"), r, lab) if x) for d, r, lab in got]


# ------------------------------------------------------------------ what is set. "" = nothing may be set (it asks, or hands on)

SENTENCES: tuple[tuple[str, str], ...] = (
    # minutes to and past the hour
    ("wake me at twenty five past six in the morning", "Thu 11 06:25"),
    ("set an alarm for ten to nine tonight", "Wed 10 20:50"),
    ("wake me at a quarter to five tomorrow morning", "Thu 11 04:45"),
    ("remind me at twenty past four pm to fetch Bea", "Wed 10 16:20 fetch bea"),
    ("remind me at five to eleven tonight to lock up", "Wed 10 22:55 lock up"),
    ("remind me at 20 to 9 tonight to ring Theo", "Wed 10 20:40 ring theo"),
    ("wake me at quarter past midnight", ""),
    ("set an alarm for three minutes to eight am", "Thu 11 07:57"),
    ("wake me at half five", ""),
    ("remind me at half eight to eat", ""),
    # every part of the day
    ("remind me every evening at quarter past seven to walk the dog", "Wed 10 19:15 daily walk the dog"),
    ("wake me every afternoon at 3", "Wed 10 15:00 daily"),
    ("remind me each night at eleven to take my drops", "Wed 10 23:00 daily take my drops"),
    ("remind me every weekday evening at six to stretch", "Wed 10 18:00 weekdays stretch"),
    ("remind me every Saturday night at 8 to charge the bike", "Sat 13 20:00 5 charge the bike"),
    ("remind me every night at one to turn over", "Thu 11 01:00 daily turn over"),
    # days and weeks from now
    ("remind me in four days at 10 am to water the ferns", "Sun 14 10:00 water the ferns"),
    ("set an alarm for two weeks from Saturday at 8 am", "Sat 27 08:00"),
    ("remind me in three weeks at 9 am to renew the pass", "Wed 1 09:00 renew the pass"),
    ("remind me on Monday week at 9 am to call the vet", "Mon 22 09:00 call the vet"),
    ("remind me five days from now at noon to post it", "Mon 15 12:00 post it"),
    ("remind me the day after tomorrow at 6 pm to bake", "Fri 12 18:00 bake"),
    ("remind me in a fortnight at 9 am to pay the gas", "Wed 24 09:00 pay the gas"),
    ("remind me in two days to pay the gas", ""),
    # how long
    ("remind me in 2 hours 20 minutes to turn the roast", "Wed 10 16:20 turn the roast"),
    ("remind me in an hour and ten minutes to turn the roast", "Wed 10 15:10 turn the roast"),
    ("wake me in one and a half hours", "Wed 10 15:30"),
    ("remind me in an hour and a quarter to stir", "Wed 10 15:15 stir"),
    ("wake me in a quarter of an hour", "Wed 10 14:15"),
    ("remind me in 90 minutes to stir", "Wed 10 15:30 stir"),
    # dates
    ("remind me on Saturday the 13th at 2 pm to mow", "Sat 13 14:00 mow"),
    ("remind me on Sunday the 28th of June at 2 pm to mow", "Sun 28 14:00 mow"),
    ("remind me on Friday the 13th at 2 pm to mow", ""),
    ("remind me on June 31st at 9 am to pay", ""),
    ("remind me on the 30th of February at 9 am to pay", ""),
    ("remind me on the 25th at 9 am to pay", "Thu 25 09:00 pay"),
    ("set an alarm for the 29th of February at 9 am", "Tue 29 09:00"),
    ("remind me on the second to last day of June at 9 am to pay", ""),
    ("remind me on the second Tuesday of July at 9 am to pay", ""),
    ("remind me the week after next at 9 am to pay", ""),
    # a change of mind, two times, doubt
    ("remind me at 5 pm, no, 6 pm to leave", ""),
    ("remind me at 5 pm actually 6 to leave", ""),
    ("remind me on Thursday or Friday at 9 am to pay", ""),
    ("remind me at 9 am on Thursday, sorry, Friday to pay", ""),
    ("remind me at 4 pm or maybe 5 pm to leave", ""),
    ("remind me from 3 to 5 pm to rest", ""),
    ("wake me at 6 am, wait, 7 am", ""),
    ("set an alarm for seven or half past seven", ""),
    ("remind me between 2 and 3 pm to call", ""),
    ("remind me two hours before midnight to call", ""),
    ("remind me the evening before the trip at 8 pm to pack", ""),
    ("remind me every third day at 9 am to water", ""),
    # numbers and small words that are no time
    ("remind me at 5 pm to buy sun cream", "Wed 10 17:00 buy sun cream"),
    ("remind me at 5 pm to buy twenty one roses", "Wed 10 17:00 buy twenty one roses"),
    ("remind me tomorrow at 9 am to book a table for five people", "Thu 11 09:00 book a table for five people"),
    ("remind me at 6 pm to fetch the kids from school", "Wed 10 18:00 fetch the kids from school"),
    ("remind me at 6 pm to put the cat out in the garden", "Wed 10 18:00 put the cat out in the garden"),
    ("remind me at 6 pm not to forget the keys", "Wed 10 18:00 forget the keys"),
    # which half of the day
    ("remind me at eight to ring Bea", ""),
    ("remind me at five to ring Bea", ""),
    ("remind me today at five to ring Bea", "Wed 10 17:00 ring bea"),
    ("set an alarm for 12 tonight", "Thu 11 00:00"),
    ("wake me tomorrow at two at night", "Fri 12 02:00"),
    ("set an alarm for midnight tonight", "Thu 11 00:00"),
)


@pytest.mark.parametrize(("said", "row"), SENTENCES, ids=[s for s, _ in SENTENCES])
def test_what_is_said_is_what_is_set_or_nothing_is(tmp_path: Path, said: str, row: str) -> None:
    talk = Talk(tmp_path)
    answer = talk.say(said)
    assert talk.rows() == ([row] if row else []), answer
    assert not row or answer.startswith(("Alarm for", "Reminder")), answer


def test_there_are_sixty_four_sentences_of_our_own() -> None:
    assert len(SENTENCES) == len({s for s, _ in SENTENCES}) == 64


def test_at_eight_is_this_evening_only_when_that_is_near(tmp_path: Path) -> None:
    near = Talk(tmp_path, _ep(2026, 6, 10, 17, 30))
    assert near.say("remind me at eight to take my pills") == "Reminder to take your pills 8:00 PM today."
    far = Talk(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, _ep(2026, 6, 10, 12, 0))
    assert far.say("remind me at eight to take my pills") == "Did you mean 8 AM or 8 PM?"
    assert far.say("in the evening") == "Reminder to take your pills 8:00 PM today."


def test_when_only_the_time_is_unclear_it_asks_and_keeps_what_it_is_for(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    assert talk.say("remind me at 7 tomorrow no wait at 8 to pack the bags") == "I'm not sure when. Please say just the day and the time."
    assert talk.say("tomorrow at 8 am") == "Reminder to pack the bags 8:00 tomorrow morning."
    assert talk.rows() == ["Thu 11 08:00 pack the bags"]


# ------------------------------------------------------------------ an open question


@pytest.mark.parametrize("asked", ["set an alarm", "set an alarm for tomorrow", "remind me to call mum tomorrow"])
@pytest.mark.parametrize("reply", [
    "good night", "never mind, I get up at 7 am by myself", "what is on tv at 8 pm", "play the news at 9 am", "don't, not at 7 am",
    "what's the weather tomorrow morning", "I was at work until 6 pm", "tell everybody that dinner is at 7 pm",
])
def test_a_sentence_about_something_else_closes_the_question(tmp_path: Path, asked: str, reply: str) -> None:
    talk = Talk(tmp_path)
    assert talk.say(asked) == "What time?"
    talk.say(reply)
    assert talk.rows() == [] and talk.store.peek(talk.key) is None
    talk.say("at 7 am")  # it was closed: this is no answer any more
    assert talk.rows() == []


@pytest.mark.parametrize(("reply", "row"), [
    ("seven", "Thu 11 07:00"), ("um, at ten to seven", "Thu 11 06:50"), ("make it 7:15 am please", "Thu 11 07:15"), ("Friday at 9 am", "Fri 12 09:00"),
])
def test_a_time_and_little_else_answers_it(tmp_path: Path, reply: str, row: str) -> None:
    talk = Talk(tmp_path)
    talk.say("set an alarm for tomorrow")
    talk.say(reply)
    assert talk.rows() == [row]


@pytest.mark.parametrize(("reply", "row"), [("noon", "Thu 11 12:30"), ("at night", "Thu 11 00:30"), ("midnight", "Thu 11 00:30"), ("pm", "Thu 11 12:30"), ("no, 6:30 am", "Thu 11 06:30")])
def test_half_past_twelve_keeps_its_minutes(tmp_path: Path, reply: str, row: str) -> None:
    talk = Talk(tmp_path)
    assert talk.say("set an alarm for 12:30") == "Did you mean 12:30 in the afternoon or at night?"
    talk.say(reply)
    assert talk.rows() == [row]


@pytest.mark.parametrize("reply", ["never mind", "cancel", "forget it", "nothing", "stop"])
def test_never_mind_is_an_answer_too(tmp_path: Path, reply: str) -> None:
    talk = Talk(tmp_path)
    talk.say("set an alarm")
    assert talk.say(reply) == "Okay, I haven't set an alarm." and talk.rows() == []


# ------------------------------------------------------------------ cancel and move


def _set(talk: Talk, *said: str) -> None:
    for s in said:
        assert talk.say(s).startswith(("Alarm for", "Reminder")), s


@pytest.mark.parametrize(("said", "answer", "left"), [
    ("cancel my alarm", "Which one: 6:30 AM tomorrow or 8:00 AM tomorrow?", 2),
    ("cancel my alarm for tomorrow", "Which one: 6:30 AM tomorrow or 8:00 AM tomorrow?", 2),
    ("cancel the 6:30 alarm", "Cancelled the 6:30 AM tomorrow alarm.", 1),
    ("cancel the first alarm", "Cancelled the 6:30 AM tomorrow alarm.", 1),
    ("cancel the alarm at 7", "No matching alarms were set.", 2),
    ("cancel my alarm for Friday", "No matching alarms were set.", 2),
    ("cancel all my alarms for Friday", "No matching alarms were set.", 2),
    ("cancel my alarms", "Cancelled 2 alarms.", 0),
])
def test_cancelling_touches_what_was_named(tmp_path: Path, said: str, answer: str, left: int) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me at 6:30 am tomorrow", "wake me at 8 am tomorrow")
    assert talk.say(said) == answer and len(talk.rows()) == left


@pytest.mark.parametrize(("reply", "left"), [
    ("the 6:30 one", ["Thu 11 08:00"]), ("eight", ["Thu 11 06:30"]), ("the second one", ["Thu 11 06:30"]), ("the last one", ["Thu 11 06:30"]),
    ("both", []), ("neither", ["Thu 11 06:30", "Thu 11 08:00"]), ("good night", ["Thu 11 06:30", "Thu 11 08:00"]),
])
def test_the_answer_to_which_one(tmp_path: Path, reply: str, left: list[str]) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me at 6:30 am tomorrow", "wake me at 8 am tomorrow")
    talk.say("cancel my alarm")
    talk.say(reply)
    assert talk.rows() == left


@pytest.mark.parametrize("said", ["cancel my alarm for tomorrow", "cancel tomorrow's alarm", "turn off my alarm for Thursday", "skip tomorrow's alarm", "cancel my 6:30 alarm tomorrow"])
def test_one_day_of_a_repeating_alarm_is_left_out_and_only_that(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every weekday at 6:30 am")
    assert talk.say(said) == "I'll skip tomorrow; it rings again on Friday."
    assert talk.rows() == ["Fri 12 06:30 weekdays"]
    assert talk.say("cancel my alarm for Monday") == "I'll skip Monday; it rings again on Tuesday."
    assert talk.rows() == ["Fri 12 06:30 weekdays"]  # Friday comes first
    due, skips = talk.sched._db.execute("SELECT due_epoch, skips FROM timers").fetchone()
    after = next_occurrence("06:30", "weekdays", "America/New_York", after_epoch=due, skips=skips)[0]
    assert dt.datetime.fromtimestamp(after, NY).strftime("%a %d") == "Tue 16"


@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "rang to its end"])
def test_the_day_left_out_is_still_left_out_after_the_ring_before_it(tmp_path: Path, stopped: bool) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every day at 6:30 am")
    assert talk.say("cancel my alarm for Friday") == "I'll skip Friday; it rings again on Saturday."
    assert talk.rows() == ["Thu 11 06:30 daily"]
    talk.clock.now = _ep(2026, 6, 11, 6, 30)
    talk.sched._db.execute("UPDATE timers SET fired = ?", (ENTRY_RINGING,))
    if stopped:
        assert talk.mine.end_ringing() == "ended"
        assert talk.rows() == ["Sat 13 06:30 daily"]
    else:
        async def finish() -> None:
            talk.sched._finish_entry(1, now=talk.clock.now, wall_time="06:30", recur="daily", tz="")
            assert talk.rows() == ["Sat 13 06:30 daily"]
            await talk.sched.shutdown()

        asyncio.run(finish())


def test_a_snooze_survives_when_tomorrow_is_left_out(tmp_path: Path) -> None:
    talk = Talk(tmp_path, _ep(2026, 6, 10, 6, 0))
    _set(talk, "wake me every day at 6:30 am")
    talk.clock.now = _ep(2026, 6, 10, 6, 31)
    talk.sched._db.execute("UPDATE timers SET fired = ?", (ENTRY_RINGING,))
    assert talk.mine.end_ringing(540) == "snoozed"
    assert talk.say("what alarms do I have") == "You have 1 alarm: 6:30 AM every day, snoozed until 6:40 AM."
    assert talk.say("cancel my alarm for tomorrow") == "I'll skip tomorrow; it rings again on Friday."
    assert talk.rows() == ["Wed 10 06:40 daily"]


@pytest.mark.parametrize(("said", "answer", "left"), [
    ("cancel all my reminders for tomorrow", "Cancelled reminder to call the dentist.", 3),
    ("cancel all my reminders for Friday", "Cancelled 2 reminders.", 2),
    ("cancel the reminder to call", "Which one: call the dentist at 9:00 AM tomorrow or call mum at 10:00 AM Friday?", 4),
    ("cancel my reminder to call the dentist", "Cancelled reminder to call the dentist.", 3),
    ("cancel my reminder to pay the re", "No matching reminders found.", 4),
    ("cancel the car reminder", "Cancelled reminder to pick up the car.", 3),
    ("cancel my dent reminder", "No matching reminders found.", 4),
    ("move my plumber reminder to 5 pm", "No matching reminder found.", 4),
    ("move my call reminder to 5 pm", "Which one do you want to move: call the dentist at 9:00 AM tomorrow or call mum at 10:00 AM Friday?", 4),
    ("change my reminder to call mum to 5 pm tomorrow", "Moved reminder to call mum to 5:00 PM tomorrow.", 4),
])
def test_reminders_are_found_by_whole_words_and_every_condition(tmp_path: Path, said: str, answer: str, left: int) -> None:
    talk = Talk(tmp_path)
    _set(talk, "remind me tomorrow at 9 am to call the dentist", "remind me on Friday at 10 am to call mum", "remind me on Friday at 11 am to pay the rent",
         "remind me on Saturday at noon to pick up the car")
    before = talk.rows()
    assert talk.say(said) == answer and len(talk.rows()) == left
    assert answer.startswith(("Cancelled", "Moved")) or talk.rows() == before


@pytest.mark.parametrize(("set_as", "said", "answer", "rows"), [
    ("wake me at 6:30 am tomorrow", "move my alarm to 7", "Moved alarm to 7:00 AM tomorrow.", ["Thu 11 07:00"]),
    ("set an alarm for 6:30 pm", "change my alarm to 7", "Moved alarm to 7:00 PM today.", ["Wed 10 19:00"]),
    ("wake me every weekday at 6:30 am", "move my alarm to 7", "Moved alarm to 7:00 AM every weekday.", ["Thu 11 07:00 weekdays"]),
    ("wake me every weekday at 6:30 am", "move my alarm for tomorrow to 8", "Moved alarm to 8:00 AM tomorrow, only this once; after that it rings as before on Friday.",
     ["Thu 11 08:00", "Fri 12 06:30 weekdays"]),
    ("wake me at 6:30 am tomorrow", "move my alarm to 7 or 8", "<missing_time>", ["Thu 11 06:30"]),
    ("wake me at 6:30 am tomorrow", "move my alarm to today at 9 am", "That time has already passed.", ["Thu 11 06:30"]),
])
def test_an_alarm_can_be_moved_and_moved_is_said_only_then(tmp_path: Path, set_as: str, said: str, answer: str, rows: list[str]) -> None:
    talk = Talk(tmp_path)
    _set(talk, set_as)
    assert talk.say(said) == answer and talk.rows() == rows


# ------------------------------------------------------------------ whose it is, and where it is heard


@pytest.mark.parametrize("turn", [{"hint": "guest"}, {"how": "none", "hint": "restricted"}, {"how": "none", "source": "followup", "playing": True}])
def test_an_alarm_rings_whoever_spoke_there_last(tmp_path: Path, turn: dict[str, Any]) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.say("set an alarm for 6:30 am")
        await home.say("remind me at 5 pm to call the lawyer")
        await home.say("what time is it", **turn)
        await home.due()
        assert "Your 6:30 AM alarm is ringing." in rina.heard
        assert [h for h in rina.heard if "reminder" in h.lower()] in (["You have a reminder."], ["Reminder: call the lawyer."])
        if turn.get("hint") == "guest":
            assert "Reminder: call the lawyer." not in rina.heard  # a guest spoke there last, and would hear it

    scene(tmp_path, play)


@pytest.mark.parametrize("ceiling", ["guest", "unknown"])
def test_a_visitors_alarm_outlives_a_dropped_connection(tmp_path: Path, ceiling: str) -> None:
    async def play(home: House) -> None:
        await home.enter(WHO, "kitchen")
        soon = (dt.datetime.now(NY) + dt.timedelta(hours=3)).strftime("%-I:%M %p").lower()
        assert "Alarm for" in await home.say(f"set an alarm for {soon}", WHO)
        home.brain.on_disconnect(home.devices["kitchen"], home.conns[(WHO, "kitchen")])
        again = await home.enter(WHO, "kitchen")
        assert "You have 1 alarm" in await home.say("what alarms do I have", WHO)
        await home.due()
        assert again.heard == ["Your alarm is ringing."]
        assert (await home.say("stop", WHO)).endswith("Alarm stopped.") and home.entries()[0][2] == 1
        assert "comes only this once" in await home.say(f"set an alarm every day at {soon}", WHO)
        in_three_days = (dt.datetime.now(NY) + dt.timedelta(days=3)).strftime("%A")
        assert "for the next 24 hours" in await home.say(f"set an alarm for {in_three_days} at 9 am", WHO)
        assert [r[0] for r in home.brain.timers._db.execute("SELECT recur FROM timers WHERE fired = 0").fetchall()] == [""]

    scene(tmp_path, play, extra={WHO: {"person": "Marek", "ceiling": ceiling}})


def test_a_reminder_goes_to_the_identity_that_delivery_uses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings call him Kael, the people file kv: both names find him, and he hears it."""
    import test_everyday_skills_together as together

    people, zones = tmp_path / "people.toml", tmp_path / "zones.toml"
    people.write_text(f'[people.rina]\nprofile="adult"\nmatrix=["{RINA}"]\n[people.kv]\nprofile="adult"\nmatrix=["{KAEL}"]\n[people.tarin]\nprofile="child"\nmatrix=["{TARIN}"]\n')
    zones.write_text(f'default_zone="home"\n[zones.home]\nengine="log"\nreaders=["rina","kv"]\ncross_zone_read=[]\nallow_person_private=true\n'
                     f'[zones.home.location]\nkind="local"\npath="{tmp_path}/home.sqlite"\n')
    parse = together.parse_config
    monkeypatch.setattr(together, "parse_config", lambda raw: parse({**raw, "memory": {"zones_path": str(zones), "people_path": str(people)}}))

    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        assert "for Kael" in await home.say("remind kael at 5 pm to feed the cat")
        assert "for Kael" in await home.say("remind kv at 5 pm to feed the dog")
        await home.due()
        assert sorted(kael.heard) == ["Reminder: feed the cat.", "Reminder: feed the dog."]

    scene(tmp_path, play)


def test_who_sets_a_reminder_for_somebody_sees_and_cancels_it_and_hears_when_it_was_not_heard(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.enter(TARIN, "attic")
        await home.say("remind kael at 5 pm to hide the presents")
        assert "hide the presents for Kael" in await home.say("what reminders do I have")
        assert "You have no reminders." in await home.say("what reminders do I have", TARIN, "attic")
        db, timers = home.brain.timers._db, home.brain.timers
        ((tid, now),) = [(r[0], timers._clock()) for r in db.execute("SELECT id FROM timers")]
        db.execute("UPDATE timers SET due_epoch = ? WHERE id = ?", (now - 601, tid))
        await timers._try_fire(tid)
        await timers._try_fire(tid)
        await asyncio.sleep(0.05)
        assert [h for h in rina.heard if "Kael hasn't heard" in h] == [h for h in rina.heard] and len(rina.heard) == 1
        assert await home.say("cancel the presents reminder") == "Cancelled reminder to hide the presents." and home.entries() == []

    scene(tmp_path, play)


# ------------------------------------------------------------------ what it is for


def test_a_voice_that_is_not_sure_hears_no_words_and_moves_nothing(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("remind me at 5 pm to call the lawyer about the divorce")
        before = home.brain.timers._db.execute("SELECT * FROM timers").fetchall()
        for words in ("what reminders do I have", "move my lawyer reminder to 9 pm", "move my reminder to 9 pm", "cancel all my reminders", "cancel my reminder"):
            said = await home.say(words, how="none", hint="restricted")
            assert "lawyer" not in said and "divorce" not in said and "Moved" not in said and "Cancelled" not in said, words
        assert home.brain.timers._db.execute("SELECT * FROM timers").fetchall() == before
        assert "call the lawyer about the divorce" in await home.say("what reminders do I have")

    scene(tmp_path, play)


def test_on_a_satellite_of_several_the_words_are_told_to_the_known_voice_that_asks(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "kitchen")
        await home.say("remind me at 5 pm to check the oven")
        await home.due()
        assert rina.heard == ["You have a reminder."]
        assert "oven" not in await home.say("what was it", KAEL) and "oven" not in await home.say("what is it", how="none", hint="restricted")
        assert await home.say("what is it", source="followup") == "Your last reminder was: check the oven, at 5:00 PM."
        assert "oven" not in await home.say("what reminders do I have")  # told once

    scene(tmp_path, play)


def test_everybody_sees_and_cancels_only_their_own(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "kitchen")
        await home.say("set an alarm for 6:30 am")
        await home.say("remind me at 5 pm to buy a ring")
        assert await home.say("what alarms do I have", KAEL) == "You have no alarms set."
        assert await home.say("what reminders do I have", KAEL) == "You have no reminders."
        assert await home.say("cancel all my alarms", KAEL) == "No matching alarms were set."
        assert await home.say("cancel all my reminders", KAEL) == "No matching reminders found."
        assert len(home.entries()) == 2

    scene(tmp_path, play)


def test_a_childs_view_cancels_nothing_of_a_fuller_one(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    _set(talk, "set an alarm for 6:30 am")
    child = Talk.__new__(Talk)
    child.__dict__ = {**talk.__dict__, "mine": DeviceTimers(talk.sched, "dev", "alice", quiet=True), "store": FormStore()}
    assert child.say("cancel my alarm") == "I'm not sure enough that it's you to change that." and len(talk.rows()) == 1
    child.mine.remove([1])
    assert child.mine.move(1, NOW + 60, wall_time="14:01", recur="") == "" and talk.rows() == ["Thu 11 06:30"]
    with pytest.raises(PermissionError):
        child.mine.skip(1, dt.date(2026, 6, 11))


# ------------------------------------------------------------------ the zone, and the clock


def test_the_zone_is_a_name_and_never_todays_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "America/New_York")
    for day in ("December 3", "July 3"):  # one of them has another offset than today, whenever this runs
        due, said, _ = resolve_when(parse_when(f"on {day} at 10 am", now_epoch=NOW), now_epoch=NOW)
        assert dt.datetime.fromtimestamp(due, NY).hour == 10 and said.startswith("10:00 AM"), day
    (tmp_path / "etc").mkdir()
    assert local_zone_name(str(tmp_path)) is None
    (tmp_path / "etc" / "timezone").write_text("Europe/Berlin\n")
    assert local_zone_name(str(tmp_path)) == "Europe/Berlin"
    (tmp_path / "etc" / "localtime").symlink_to("/usr/share/zoneinfo/Asia/Tokyo")
    assert local_zone_name(str(tmp_path)) == "Asia/Tokyo"
    (tmp_path / "etc" / "timezone").write_text("Mars/Base\n")
    (tmp_path / "etc" / "localtime").unlink()
    assert local_zone_name(str(tmp_path)) is None


def test_the_core_says_which_zone_it_counts_with(tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    logging.getLogger("household.brain").disabled = False
    monkeypatch.setattr("household.brain.local_zone_name", lambda: None)
    with caplog.at_level("INFO"):
        home = House(tmp_path)
        assert home.brain.time_zone == "America/New_York"
        object.__setattr__(home.cfg, "timezone", None)
        from household.brain import HouseholdBrain
        assert HouseholdBrain(home.cfg).time_zone is None
    assert any("time zone: America/New_York" in r.message for r in caplog.records)
    assert any(r.levelname == "WARNING" and "not known by name" in r.message for r in caplog.records)


def _alarm(tmp_path: Path, clock: _FakeClock, *, recur: str = "", kind: str = "alarm", **kw: Any) -> tuple[PersistentTimerScheduler, int, _FakeConn]:
    sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", **kw, may_say_hosted=lambda: False)
    return sched, sched.set_entry("dev", kind=kind, due_epoch=_ep(2026, 6, 10, 15, 0), owner="alice", wall_time="15:00", recur=recur, label="water the plants" if kind == "reminder" else ""), _FakeConn()


@pytest.mark.parametrize(("late_s", "said"), [(3600, "Your 3:00 PM alarm is ringing (late)."), (7199, "Your 3:00 PM alarm is ringing (late)."), (7201, "You missed your 3:00 PM alarm (late).")])
def test_an_alarm_that_comes_late_still_rings_for_two_hours(tmp_path: Path, late_s: int, said: str) -> None:
    async def run() -> None:
        clock = _FakeClock(NOW)
        sched, eid, conn = _alarm(tmp_path, clock)
        await sched.register_connection("dev", conn, owner=lambda: "alice")
        clock.now = _ep(2026, 6, 10, 15, 0) + late_s
        await sched._try_fire(eid)
        assert [x.text for x in conn.sent if isinstance(x, m.Notify)] == [said]
        assert sched.is_ringing("dev") is ("ringing" in said)
        await sched.shutdown()

    asyncio.run(run())


def test_a_clock_that_is_set_forward_is_noticed_while_it_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("household.timers.LOOK_AGAIN_S", 0.02)

    async def run() -> None:
        clock = _FakeClock(NOW)
        sched, _, conn = _alarm(tmp_path, clock)
        await sched.register_connection("dev", conn, owner=lambda: "alice")
        sched.start(asyncio.get_running_loop())
        await asyncio.sleep(0.1)
        assert conn.sent == []
        clock.now = _ep(2026, 6, 10, 15, 0) + 1
        await asyncio.sleep(0.15)
        assert [x.text for x in conn.sent if isinstance(x, m.Notify)] == ["Your 3:00 PM alarm is ringing."]
        await sched.shutdown()

    asyncio.run(run())


def test_it_tries_again_while_nobody_is_reached(tmp_path: Path) -> None:
    async def run() -> None:
        spoken: list[str] = []
        works = False
        clock = _FakeClock(_ep(2026, 6, 10, 15, 0))
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, mode=AnnounceMode.WS_THEN_HA, announcer=lambda t: works and not spoken.append(t),
                                         backoff_fn=lambda _n: 0.03, tz_name="America/New_York", may_say_hosted=lambda: False)
        sched.set_entry("dev", kind="alarm", due_epoch=clock.now, owner="alice", wall_time="15:00")
        sched.set_entry("dev", kind="reminder", due_epoch=clock.now, owner="alice", wall_time="15:00", label="x")
        sched.start(asyncio.get_running_loop())
        await asyncio.sleep(0.05)
        works, clock.now = True, clock.now + 1
        await asyncio.sleep(0.3)
        assert sorted(set(spoken)) == ["You have a reminder.", "Your alarm is ringing."]
        await sched.shutdown()

    asyncio.run(run())


def test_a_ringing_alarm_goes_on_after_a_restart_and_anybody_there_can_stop_it(tmp_path: Path) -> None:
    async def run() -> None:
        clock = _FakeClock(NOW)
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, tz_name="America/New_York", may_say_hosted=lambda: False)
        eid = sched.set_entry("dev", kind="alarm", due_epoch=NOW - 1, owner="alice", wall_time="13:59", room="kitchen")
        sched._db.execute("UPDATE timers SET fired = ?, ring_count = 2 WHERE id = ?", (ENTRY_RINGING, eid))
        sched._db.commit()
        await sched.shutdown()
        again = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        conn = _FakeConn()
        again.start(asyncio.get_running_loop())
        assert eid in again._tasks
        await again.register_connection("dev", conn, owner=lambda: "alice", room="kitchen")
        await asyncio.sleep(0.05)
        assert len(conn.sent) == 1
        assert DeviceTimers(again, "dev", "bob", room="office").end_ringing() is None
        assert DeviceTimers(again, "dev", "bob", room="kitchen").end_ringing() == "ended" and not again.is_ringing("dev")
        await again.shutdown()

    asyncio.run(run())


# ------------------------------------------------------------------ stop


@pytest.mark.parametrize("words", [
    "stop stop", "stop stop stop", "alarm off", "stop alarm", "I'm awake", "I am up", "shut up", "shut it off", "cancel", "cancel the alarm", "cancel my alarm", "okay stop now", "enough", "turn the alarm off please",
])
def test_words_that_end_this_ringing_and_leave_the_daily_alarm(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("wake me every day at 6:30 am")
        await home.due()
        assert await home.say(words, source="followup") == "Alarm stopped."
        assert home.entries() == [("alarm", "", 0)]

    scene(tmp_path, play)


@pytest.mark.parametrize(("words", "said"), [
    ("snooze for an hour", "1 hour"), ("five more minutes", "5 minutes"), ("snooze 5", "5 minutes"), ("snooze for half an hour", "30 minutes"), ("another ten minutes please", "10 minutes"), ("snooze", "9 minutes"),
])
def test_words_that_put_it_off(tmp_path: Path, words: str, said: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("wake me every day at 6:30 am")
        await home.due()
        assert await home.say(words, source="followup") == f"Alarm snoozed for {said}."

    scene(tmp_path, play)


@pytest.mark.parametrize("words", ["thanks", "good morning", "okay", "what time is it"])
def test_other_words_leave_it_ringing(tmp_path: Path, words: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("wake me at 6:30 am")
        await home.due()
        await home.say(words, source="followup")
        assert home.brain.timers.is_ringing("kitchen")

    scene(tmp_path, play)


def test_one_stop_ends_all_that_ring_in_the_room_and_the_same_alarm_twice_is_one(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "kitchen")
        for who in (RINA, RINA, KAEL):
            await home.say("wake me at 6:30 am", who)
        assert len(home.entries()) == 2
        await home.due()
        assert await home.say("stop") == "Alarm stopped." and not home.brain.timers.is_ringing("kitchen")

    scene(tmp_path, play)


def test_the_television_only_puts_an_alarm_off_and_not_for_ever(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.say("wake me every day at 6:30 am")
        tv = {"how": "none", "playing": True, "source": "followup"}
        for expected in ("It will ring again in 5 minutes.", "It will ring again in 5 minutes.", "Alarm stopped."):
            await home.due()
            assert (await home.say("stop", **tv)).endswith(expected)
        await home.due()
        assert (await home.say("snooze for an hour", **tv)).endswith("It will ring again in 5 minutes.")
        await home.due()
        assert (await home.say("stop", how="none", playing=True, source="wake")).endswith("Alarm stopped.")  # it was called by its name

    scene(tmp_path, play)


def test_who_may_stop_an_alarm_is_the_households_to_decide(tmp_path: Path) -> None:
    facts = AlarmStopFacts("child", own=False, perhaps_the_tv=False, woke=False, snooze=False, quieted=0)
    assert PolicyDispatcher().decide(ALARM_STOP_DECISION, facts).value.action == "end"  # type: ignore[union-attr]

    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(TARIN, "kitchen")
        await home.say("wake me at 6:30 am")
        await home.due()
        decide = home.brain._policy.decide

        class Rule:
            def decide(self, name: str, facts: Any) -> Any:
                got = decide(name, facts)
                return type(got)(status=got.status, value=type(got.value)("ignore")) if name == ALARM_STOP_DECISION and not facts.own else got

        home.brain._policy = Rule()  # type: ignore[assignment]
        await home.say("stop", TARIN)
        assert home.brain.timers.is_ringing("kitchen")
        assert await home.say("stop") == "Alarm stopped."

    scene(tmp_path, play)


# ------------------------------------------------------------------ what is kept


@pytest.mark.parametrize(("column", "value", "rings"), [
    ("wall_time", "6.30", True), ("wall_time", "99:99", True), ("tz", "Mars/Base", True), ("recur", "hourly", True), ("recur", "9", True), ("skips", "someday", True), ("due_epoch", "abc", False), ("kind", "nap", False),
])
def test_one_damaged_row_does_not_stop_the_others(tmp_path: Path, caplog: pytest.LogCaptureFixture, column: str, value: str, rings: bool) -> None:
    async def run() -> None:
        clock = _FakeClock(NOW)
        sched, bad, _ = _alarm(tmp_path, clock, recur="daily")
        sched.set_entry("dev", kind="alarm", due_epoch=_ep(2026, 6, 10, 15, 0), owner="alice", wall_time="15:00", recur="weekdays")
        await sched.shutdown()
        with sqlite3.connect(tmp_path / "t.sqlite") as db:
            db.execute(f"UPDATE timers SET {column} = ? WHERE id = ?", (value, bad))
        logging.getLogger("core_py.timers").disabled = False
        with caplog.at_level("WARNING"):
            sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        assert any(f"damaged entry id={bad}" in r.message for r in caplog.records)
        conn = _FakeConn()
        await sched.register_connection("dev", conn, owner=lambda: "alice")
        sched.start(asyncio.get_running_loop())
        clock.now = _ep(2026, 6, 10, 15, 0)
        await sched.deliver_due("dev")
        await asyncio.sleep(0.05)
        assert len({x.notify_id for x in conn.sent if isinstance(x, m.Notify)}) == (2 if rings else 1)
        assert DeviceTimers(sched, "dev", "alice").end_ringing() == "ended"
        await sched.shutdown()

    asyncio.run(run())


def test_what_is_over_loses_its_words_after_a_day(tmp_path: Path) -> None:
    async def run() -> None:
        clock = _FakeClock(NOW)
        sched, eid, conn = _alarm(tmp_path, clock, kind="reminder")
        later = sched.set_entry("dev", kind="reminder", due_epoch=NOW + 9e5, owner="alice", wall_time="09:00", label="call mum")
        await sched.register_connection("dev", conn, owner=lambda: "alice")
        clock.now = _ep(2026, 6, 10, 15, 0)
        await sched._try_fire(eid)

        def words() -> dict[int, str]:
            return dict(sched._db.execute("SELECT id, label FROM timers").fetchall())

        clock.now += 86000
        sched.drop_words()
        assert words()[eid] == "water the plants"
        clock.now += 500
        sched.start(asyncio.get_running_loop())  # it looks by itself, at once and every hour
        await asyncio.sleep(0.03)
        assert words() == {eid: "", later: "call mum"}
        await sched.shutdown()

    asyncio.run(run())


# ------------------------------------------------------------------ days with a name

DECEMBER = _ep(2026, 12, 15, 16, 20)  # a Tuesday


@pytest.mark.parametrize(("said", "row"), [
    ("remind me on Christmas Eve at 5 pm to call Bea", "Thu 24 17:00 call bea"),
    ("remind me on Christmas at 9 am to call Bea", "Fri 25 09:00 call bea"),
    ("remind me to open the bottle on New Year's Eve at 11 pm", "Thu 31 23:00 open the bottle"),
    ("remind me at 9 am on New Year's Day to call Bea", "Fri 1 09:00 call bea"),
    ("remind me on Valentine's Day at 9 am to buy flowers", "Sun 14 09:00 buy flowers"),
    ("remind me on Halloween at 5 pm to buy sweets", "Sun 31 17:00 buy sweets"),
    ("remind me on the Fourth of July at noon to light the grill", "Sun 4 12:00 light the grill"),
    ("wake me on Christmas morning at 7", "Fri 25 07:00"),
    ("set an alarm for New Year's Day at 9 am", "Fri 1 09:00"),
    ("remind me at 5 pm to wrap christmas presents", "Tue 15 17:00 wrap christmas presents"),
])
def test_days_that_are_the_same_every_year_are_known(tmp_path: Path, said: str, row: str) -> None:
    talk = Talk(tmp_path, DECEMBER)
    answer = talk.say(said)
    assert talk.rows() == [row], answer


@pytest.mark.parametrize("said", [
    "remind me on my birthday at 9 am to call Bea", "remind me at 9 am on Bea's birthday to call her", "remind me to call Bea on her birthday at 9 am", "remind me on payday at 6 pm to pay the rent",
    "remind me at Easter at 9 am to hide the eggs", "remind me in the new year at 9 am to pay the rent", "remind me at the end of the month at 9 am to pay the rent", "remind me to pay the rent at the end of the month at 9 am",
    "remind me some day at 9 am to pay the rent", "remind me in spring at 9 am to prune the roses", "remind me on the holidays at 9 am to rest", "remind me the other day at 9 am to pay", "remind me during the match at 8 pm to record",
    "remind me to call Bea, Mother's Day, at 9 am", "remind me on Thanksgiving at 9 am to call Bea", "wake me on my birthday at 7 am", "set an alarm for Easter at 7 am", "wake me at 7 am on the last day of school",
])
def test_a_day_that_is_not_known_is_asked_for_and_the_words_are_kept(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path, DECEMBER)
    answer = talk.say(said)
    assert talk.rows() == [] and (answer == "What day is that?" or answer.startswith("<")), answer
    if answer == "What day is that?":
        assert talk.say("the 24th").startswith(("Alarm for", "Reminder"))
        (row,) = talk.rows()
        assert row.startswith("Thu 24 ") and (len(row.split()) > 3) is ("remind" in said)


@pytest.mark.parametrize("said", [
    "remind me at 6 pm to put the lamp on the table", "remind me at 6 pm to turn on the heating", "remind me at 6 pm to be at the school", "remind me at 6 pm to take the cake out in the kitchen", "remind me at 6 pm to buy milk, eggs and bread",
    "remind me tomorrow at 6 pm to hang the lights for the party on the roof", "remind me at 6 pm to call Bea from work", "remind me in 40 minutes to look in on Grandma", "remind me at 6 pm to check on the roast", "remind me at 6 pm I need to pay the rent",
    "remind me tomorrow at 6 pm to call Bea on her birthday",
])
def test_words_that_are_plainly_part_of_the_task_are_not_asked_about(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path, DECEMBER)
    answer = talk.say(said)
    assert len(talk.rows()) == 1, answer


@pytest.mark.parametrize(("reply", "row"), [
    ("today", "Tue 15 21:00 call bea"), ("no, just today", "Tue 15 21:00 call bea"), ("December 24th", "Thu 24 21:00 call bea"), ("Friday", "Fri 18 21:00 call bea"), ("Friday at 9 am", "Fri 18 09:00 call bea"),
    ("good night", ""), ("what's the weather on Friday", ""), ("never mind", ""), ("play music on Friday", ""),
])
def test_the_answer_to_what_day(tmp_path: Path, reply: str, row: str) -> None:
    talk = Talk(tmp_path, DECEMBER)
    assert talk.say("remind me on payday at 9 pm to call Bea") == "What day is that?"
    talk.say(reply)
    assert talk.rows() == ([row] if row else [])


def test_the_day_and_then_the_half_of_it(tmp_path: Path) -> None:
    talk = Talk(tmp_path, DECEMBER)
    assert talk.say("remind me on payday at 5 to call Bea") == "What day is that?"
    assert talk.say("the 24th") == "Did you mean 5 AM or 5 PM?"
    talk.say("pm")
    assert talk.rows() == ["Thu 24 17:00 call bea"]


# ------------------------------------------------------------------ moved over noon and midnight


@pytest.mark.parametrize(("was", "to", "answer", "row"), [
    ("11 am", "1", "Moved reminder to eat to 1:00 PM tomorrow.", "Thu 11 13:00 eat"), ("noon", "11", "Moved reminder to eat to 11:00 AM tomorrow.", "Thu 11 11:00 eat"),
    ("11 pm", "12", "Moved reminder to eat to midnight in the night from Thursday to Friday.", "Fri 12 00:00 eat"), ("11 pm", "1", "Moved reminder to eat to 1:00 AM Friday.", "Fri 12 01:00 eat"),
    ("1 am", "11", "Moved reminder to eat to 11:00 PM today.", "Wed 10 23:00 eat"), ("10 am", "2:30", "Moved reminder to eat to 2:30 PM tomorrow.", "Thu 11 14:30 eat"),
    ("6:30 am", "7", "Moved reminder to eat to 7:00 AM tomorrow.", "Thu 11 07:00 eat"), ("11 am", "1 am", "Moved reminder to eat to 1:00 AM tomorrow.", "Thu 11 01:00 eat"),
])
def test_moving_takes_the_time_that_is_nearer(tmp_path: Path, was: str, to: str, answer: str, row: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, f"remind me tomorrow at {was} to eat")
    assert talk.say(f"move my reminder to {to}") == answer and talk.rows() == [row]


@pytest.mark.parametrize(("was", "to", "question", "reply", "row"), [
    ("7 am", "1", "Do you mean 1 AM or 1 PM?", "pm", "Thu 11 13:00 eat"), ("6 am", "12", "Do you mean noon or midnight?", "noon", "Thu 11 12:00 eat"),
    ("6 pm", "12", "Do you mean noon or midnight?", "midnight", "Thu 11 00:00 eat"), ("7 am", "1", "Do you mean 1 AM or 1 PM?", "good night", "Thu 11 07:00 eat"),
])
def test_when_both_are_as_near_it_asks(tmp_path: Path, was: str, to: str, question: str, reply: str, row: str) -> None:
    talk = Talk(tmp_path, _ep(2026, 6, 10, 21, 0))
    _set(talk, f"remind me tomorrow at {was} to eat")
    assert talk.say(f"move my reminder to {to}") == question
    talk.say(reply)
    assert talk.rows() == [row]


# ------------------------------------------------------------------ a day that is left out, and equal ones


@pytest.mark.parametrize("said", ["don't skip tomorrow", "wake me tomorrow after all", "ring tomorrow after all", "don't cancel tomorrow's alarm", "bring back tomorrow's alarm", "don't skip it"])
def test_a_skipped_day_is_told_and_can_be_taken_back(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every day at 6:30 am")
    talk.say("cancel my alarm for tomorrow")
    assert talk.say("what alarms do I have") == "You have 1 alarm: 6:30 AM every day, but not tomorrow."
    assert talk.say(said) == "Okay, it rings at 6:30 AM tomorrow again."
    assert talk.rows() == ["Thu 11 06:30 daily"] and talk.say("what alarms do I have") == "You have 1 alarm: 6:30 AM every day."


@pytest.mark.parametrize("said", ["don't skip tomorrow", "don't skip this song", "ring the bell after all", "don't cancel the timer"])
def test_without_a_skipped_day_those_words_are_not_ours(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every day at 6:30 am")
    assert talk.say(said).startswith("<") and talk.rows() == ["Thu 11 06:30 daily"]


def test_an_equal_one_is_never_made_twice(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every day at 6:30 am", "wake me at 8 am tomorrow", "remind me tomorrow at 9 am to call mum")
    for said in ("wake me every day at 6:30 am", "wake me at 8 am tomorrow", "remind me tomorrow at 9 am to call mum"):
        assert talk.say(said) == "You already have that one."
    talk.say("cancel my 6:30 alarm for tomorrow")
    assert talk.say("wake me every day at 6:30 am") == "You already have that one, and now it leaves out no day."
    assert talk.rows() == ["Thu 11 06:30 daily", "Thu 11 08:00", "Thu 11 09:00 call mum"]
    _set(talk, "wake me at 7 am tomorrow", "remind me tomorrow at 9 am to call dad")
    assert talk.say("move my 7 am alarm to 8") == "Moved alarm to 8:00 AM tomorrow. You already had an alarm then, so there is only one now."
    assert len(talk.rows()) == 4


# ------------------------------------------------------------------ "Which one?"


@pytest.mark.parametrize("reply", ["what's the weather tomorrow", "play music at 9", "I get up at 8 tomorrow", "tell Theo I leave at 8", "Monday", "the noon one", "call the plumber", "turn on the light", "the fourth one"])
@pytest.mark.parametrize("kind", ["alarm", "reminder"])
def test_only_what_names_one_of_them_answers_which_one(tmp_path: Path, reply: str, kind: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, *(("wake me at 6:30 am tomorrow", "wake me at 8 am tomorrow") if kind == "alarm" else ("remind me tomorrow at 9 am to call mum", "remind me tomorrow at 8 am to pay the rent")))
    before = talk.rows()
    assert talk.say(f"cancel my {kind}").startswith("Which one")
    assert talk.say(reply) != "Done."
    assert talk.rows() == before and talk.store.peek(talk.key) is None


@pytest.mark.parametrize(("reply", "left"), [("the one about mum", "pay the rent"), ("call mum", "pay the rent"), ("the 9 o'clock one", "pay the rent"), ("I mean the first one", "call mum"), ("the rent", "call mum")])
def test_its_time_its_words_or_its_place_name_it(tmp_path: Path, reply: str, left: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "remind me tomorrow at 9 am to call mum", "remind me tomorrow at 8 am to pay the rent")
    talk.say("cancel my reminder")
    assert talk.say(reply).startswith("Cancelled reminder") and [r.split(" ", 3)[3] for r in talk.rows()] == [left]


# ------------------------------------------------------------------ who hears what, and who is told


def test_after_a_voice_that_is_not_sure_no_words_are_said(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        kael = await home.enter(KAEL, "office")
        await home.say("remind kael at 5 pm to hide the presents")
        await home.say("remind me at 5 pm to feed the cat", KAEL, "office")
        await home.say("hello", KAEL, "office", how="none", hint="restricted")
        await home.due()
        assert kael.heard == ["You have a reminder.", "You have a reminder."]
        assert "hide the presents" in await home.say("what is it", KAEL, "office")
        await home.say("remind me at 5 pm to feed the dog", KAEL, "office")
        await home.due()
        assert kael.heard[-1] == "Reminder: feed the dog."

    scene(tmp_path, play)


def test_a_visitors_alarm_that_never_rang_is_told_and_so_is_an_unheard_reminder_for_a_day(tmp_path: Path) -> None:
    async def run() -> None:
        clock = _FakeClock(NOW)
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        sched.start(asyncio.get_running_loop())
        DeviceTimers(sched, "dev", "~unknown:s1", quiet=True, room="k").set_alarm(NOW + 3600, wall_time="15:00")
        sched.set_entry("dev", kind="reminder", due_epoch=NOW + 60, owner="alice", label="hide it", wall_time="14:01", target_owner="bob", room="k")
        clock.now = NOW + 60 + 700
        await sched._try_fire(2)  # nobody at all is there
        clock.now = NOW + 60 + 700 + 86000
        sched.drop_words()
        conn = _FakeConn()
        await sched.register_connection("dev", conn, owner=lambda: "alice", room="k")
        await asyncio.sleep(0.05)
        said = [x.text for x in conn.sent if isinstance(x, m.Notify)]
        assert "You missed an alarm (late)." in said and any(t.startswith("Bob hasn't heard the 2:01 PM reminder") for t in said) and len(said) == 2
        await sched.shutdown()

    asyncio.run(run())


def test_it_looks_at_the_clock_at_least_every_minute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the value that is shipped: no single sleep is longer, however far away the alarm is."""
    slept: list[float] = []

    async def run() -> None:
        clock = _FakeClock(NOW)
        sched, eid, _ = _alarm(tmp_path, clock)

        async def sleep(seconds: float) -> None:
            slept.append(seconds)
            clock.now += seconds

        monkeypatch.setattr("household.timers.asyncio.sleep", sleep)
        await sched._wait_and_fire(eid, NOW + 600)
        monkeypatch.undo()
        await sched.shutdown()

    asyncio.run(run())
    assert len(slept) >= 10 and max(slept) <= 60 and sum(slept) == pytest.approx(600)


# ------------------------------------------------------------------ midnight, and the hours after it, belong to the evening before

FRIDAY_NIGHT = "midnight in the night from Friday to Saturday"


@pytest.mark.parametrize(("said", "answer", "row"), [
    ("set an alarm for midnight on Friday", f"Alarm for {FRIDAY_NIGHT}.", "Sat 13 00:00"), ("wake me on Friday night at midnight", f"Alarm for {FRIDAY_NIGHT}.", "Sat 13 00:00"),
    ("wake me on Friday night at 12", f"Alarm for {FRIDAY_NIGHT}.", "Sat 13 00:00"), ("set an alarm for midnight in the night from Friday to Saturday", f"Alarm for {FRIDAY_NIGHT}.", "Sat 13 00:00"),
    ("set an alarm for 12 am on Friday", "Alarm for midnight in the night from Thursday to Friday.", "Fri 12 00:00"), ("set an alarm for midnight", "Alarm for midnight tonight.", "Thu 11 00:00"),
    ("set an alarm for 12 am tomorrow", "Alarm for midnight tonight.", "Thu 11 00:00"), ("set an alarm for midnight tomorrow", "Alarm for midnight in the night from Thursday to Friday.", "Fri 12 00:00"),
    ("wake me on Friday night at one", "Alarm for 1:00 AM Saturday.", "Sat 13 01:00"), ("set an alarm for midnight on June 20", "Alarm for midnight in the night from Saturday to Sunday, June 21.", "Sun 21 00:00"),
    ("wake me every Friday at midnight", "Alarm for midnight at the end of every Friday.", "Sat 13 00:00 4"), ("wake me every Friday at 12 am", "Alarm for midnight at the start of every Friday.", "Fri 12 00:00 4"),
    ("wake me every weekday at midnight", "Alarm for midnight at the end of every weekday.", "Thu 11 00:00 weekdays"), ("wake me every weekend at midnight", "Alarm for midnight at the end of every weekend.", "Sun 14 00:00 weekends"),
    ("wake me every day at midnight", "Alarm for midnight every day.", "Thu 11 00:00 daily"), ("wake me every day at 12 am", "Alarm for midnight every day.", "Thu 11 00:00 daily"),
    ("wake me every Friday night at one", "Alarm for 1:00 AM in the night after every Friday.", "Sat 13 01:00 4"),
])
def test_which_night_is_meant_is_kept_and_said_and_listed_the_same(tmp_path: Path, said: str, answer: str, row: str) -> None:
    talk = Talk(tmp_path)
    assert talk.say(said) == answer and talk.rows() == [row]
    assert talk.say("what alarms do I have") == f"You have 1 alarm: {answer.removeprefix('Alarm for ')}"
    assert talk.say(said) == "You already have that one."
    # its own name finds it, and so does saying it again
    name = answer.removeprefix("Alarm for ").removesuffix(".")
    assert talk.say(f"cancel my alarm for {name}").startswith("Cancelled" if "every" in name or "tonight" in name or "night from" in name or "AM" in name else "?") and talk.rows() == []


@pytest.mark.parametrize("said", ["cancel my alarm for Friday", "cancel my alarm for Saturday", "cancel my midnight alarm on Saturday", "cancel my midnight alarm on Friday", "cancel my Friday night alarm", "cancel my 12 am alarm on Saturday",
                                  "cancel the alarm in the night from Friday to Saturday"])
def test_midnight_is_found_by_either_of_its_days(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "set an alarm for midnight on Friday", "set an alarm for noon on Sunday")
    assert talk.say(said) == f"Cancelled the alarm for {FRIDAY_NIGHT}." and talk.rows() == ["Sun 14 12:00"]


def test_when_two_fit_the_day_it_asks(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    _set(talk, "set an alarm for midnight on Friday", "wake me on Saturday at 8 am")
    assert talk.say("cancel my alarm for Saturday") == f"Which one: {FRIDAY_NIGHT} or 8:00 AM Saturday?"
    assert talk.say("the midnight one") == f"Cancelled the alarm for {FRIDAY_NIGHT}."
    _set(talk, "set an alarm for midnight on Friday", "set an alarm for midnight on Saturday")
    assert talk.say("cancel my midnight alarm on Saturday").startswith("Which one: midnight in the night from Friday to Saturday or midnight in the night from Saturday to Sunday?")


@pytest.mark.parametrize(("was", "to", "answer", "row"), [
    ("wake me on Friday at 10 pm", "midnight", f"Moved alarm to {FRIDAY_NIGHT}.", "Sat 13 00:00"), ("wake me on Friday at 1 am", "midnight", "Moved alarm to midnight in the night from Thursday to Friday.", "Fri 12 00:00"),
    ("set an alarm for midnight on Friday", "11", "Moved alarm to 11:00 PM Friday.", "Fri 12 23:00"), ("set an alarm for midnight on Friday", "1", "Moved alarm to 1:00 AM Saturday.", "Sat 13 01:00"),
    ("wake me on Friday at 10 pm", "Saturday at midnight", "Moved alarm to midnight in the night from Saturday to Sunday.", "Sun 14 00:00"), ("set an alarm for midnight on Friday", "Sunday", "Moved alarm to midnight in the night from Sunday to Monday.", "Mon 15 00:00"),
    ("wake me every Friday at 10 pm", "midnight", "Moved alarm to midnight at the end of every Friday.", "Sat 13 00:00 4"), ("wake me every weekday at 11 pm", "1", "Moved alarm to 1:00 AM in the night after every weekday.", "Thu 11 01:00 weekdays"),
    ("wake me every Friday at midnight", "11", "Moved alarm to 11:00 PM every Friday.", "Fri 12 23:00 4"), ("wake me every Friday at 1 am", "11", "Moved alarm to 11:00 PM every Thursday.", "Thu 11 23:00 3"),
    ("wake me every day at 11 pm", "midnight", "Moved alarm to midnight every day.", "Thu 11 00:00 daily"),
])
def test_moving_over_midnight_keeps_the_night(tmp_path: Path, was: str, to: str, answer: str, row: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, was)
    assert talk.say(f"move my alarm to {to}") == answer and talk.rows() == [row]


@pytest.mark.parametrize("day", ["Friday", "Saturday"])
def test_one_night_of_a_repeating_midnight_is_left_out_and_comes_back(tmp_path: Path, day: str) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every Friday at midnight")
    assert talk.say(f"cancel my alarm for {day}") == "I'll skip the night from Friday to Saturday; it rings again in the night from Friday to Saturday, June 20."
    assert talk.rows() == ["Sat 20 00:00 4"]
    assert talk.say("what alarms do I have") == "You have 1 alarm: midnight at the end of every Friday, but not the night from Friday to Saturday."
    assert talk.say(f"don't skip {day}") == f"Okay, it rings at {FRIDAY_NIGHT} again." and talk.rows() == ["Sat 13 00:00 4"]


def test_tonight_of_a_daily_midnight_is_left_out_and_not_tomorrow(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    _set(talk, "wake me every day at midnight")
    assert talk.say("cancel my alarm for tonight") == "I'll skip tonight; it rings again in the night from Thursday to Friday." and talk.rows() == ["Fri 12 00:00 daily"]


@pytest.mark.parametrize(("first", "answers", "row"), [
    ("remind me on Friday to call Bea", ["midnight"], "Sat 13 00:00 call bea"), ("remind me on Friday to call Bea", ["at two at night"], "Sat 13 02:00 call bea"), ("remind me every Friday to call Bea", ["midnight"], "Sat 13 00:00 4 call bea"),
    ("remind me on my birthday at midnight to call Bea", ["the 15th of June"], "Tue 16 00:00 call bea"), ("remind me on Friday at 12 to call Bea", ["midnight"], "Sat 13 00:00 call bea"),
    ("remind me on Friday at 12:30 to call Bea", ["at night"], "Sat 13 00:30 call bea"), ("remind me on Friday to call Bea", ["12 am"], "Fri 12 00:00 call bea"),
])
def test_the_answer_to_a_question_means_the_same_night(tmp_path: Path, first: str, answers: list[str], row: str) -> None:
    talk = Talk(tmp_path)
    talk.say(first)
    for a in answers:
        talk.say(a)
    assert talk.rows() == [row]


@pytest.mark.parametrize("said", ["remind me tomorrow at 9 am of the call to Bea", "remind me on Friday at 9 am of the trip to the zoo"])
def test_of_begins_what_it_is_for_when_the_day_is_known(tmp_path: Path, said: str) -> None:
    talk = Talk(tmp_path)
    assert talk.say(said).startswith("Reminder: the ") and len(talk.rows()) == 1


@pytest.mark.parametrize(("start", "change"), [((2026, 3, 1), "spring"), ((2026, 10, 20), "autumn")])
@pytest.mark.parametrize(("said", "wall", "hour", "nights"), [
    ("wake me every day at midnight", "24:00", "00:00", range(7)), ("wake me every Friday at midnight", "24:00", "00:00", [5]), ("wake me every Saturday at midnight", "24:00", "00:00", [6]),
    ("wake me every Sunday at 12 am", "00:00", "00:00", [6]), ("wake me every weekday at midnight", "24:00", "00:00", range(1, 6)), ("wake me every Saturday night at one", "25:00", "01:00", [6]),
])
def test_three_weeks_over_both_changes_of_the_clock(tmp_path: Path, start: tuple[int, int, int], change: str, said: str, wall: str, hour: str, nights: Any) -> None:
    """Each night once, at the time that was said, also in the night when the clocks change (Sunday at two)."""
    begin = _ep(*start, 12, 0)
    talk = Talk(tmp_path, begin)
    _set(talk, said)
    assert talk.sched._db.execute("SELECT wall_time FROM timers").fetchone()[0] == wall
    conn, rang = _FakeConn(), list[dt.datetime]()

    async def run() -> None:
        await talk.sched.register_connection("dev", conn, owner=lambda: "alice")
        while (due := talk.sched._db.execute("SELECT due_epoch FROM timers").fetchone()[0]) < begin + 21 * 86400:
            talk.clock.now = due
            await talk.sched._try_fire(1)
            assert talk.mine.end_ringing() == "ended"
            rang.append(dt.datetime.fromtimestamp(due, NY))
        await talk.sched.shutdown()

    asyncio.run(run())
    first = dt.datetime.fromtimestamp(begin, NY).date()
    expected = [d for i in range(1, 22) if (d := first + dt.timedelta(days=i)).weekday() in nights]
    assert [r.date() for r in rang] == expected and {r.strftime("%H:%M") for r in rang} == {hour}, change
    assert len(conn.sent) == len(expected) and {r.utcoffset() for r in rang} == {dt.timedelta(hours=-4), dt.timedelta(hours=-5)}


def test_a_midnight_alarm_is_called_that_when_it_rings_and_when_it_was_missed(tmp_path: Path) -> None:
    async def run() -> None:
        talk = Talk(tmp_path)
        _set(talk, "wake me every Friday at midnight")
        conn = _FakeConn()
        await talk.sched.register_connection("dev", conn, owner=lambda: "alice")
        talk.clock.now = _ep(2026, 6, 13, 0, 0)
        await talk.sched._try_fire(1)
        assert talk.mine.end_ringing(540) == "snoozed"
        assert talk.say("what alarms do I have") == "You have 1 alarm: midnight at the end of every Friday, snoozed until 12:09 AM."
        talk.clock.now = _ep(2026, 6, 13, 5, 0)
        await talk.sched._try_fire(1)
        assert [x.text for x in conn.sent if isinstance(x, m.Notify)] == ["Your midnight alarm is ringing.", "You missed your midnight alarm (late)."]
        assert talk.rows() == ["Sat 20 00:00 4"]
        await talk.sched.shutdown()

    asyncio.run(run())


# ------------------------------------------------------------------ a word that is said twice is one word


@pytest.mark.parametrize(("said", "row"), [
    ("wake me at seven seven", "Thu 11 07:00"), ("wake me at at seven", "Thu 11 07:00"), ("wake me at s-s-seven", "Thu 11 07:00"), ("wake me at sev- seven", "Thu 11 07:00"), ("wake wake me at six six thirty", "Thu 11 06:30"),
    ("wake me me me at seven", "Thu 11 07:00"), ("w-w-wake me at seven, seven", "Thu 11 07:00"), ("wake me at seven uh seven", "Thu 11 07:00"), ("set set an an alarm for for 7 7 am", "Thu 11 07:00"),
    ("wake me at seven oh seven", "Thu 11 07:07"), ("wake me at 7:07", "Thu 11 07:07"), ("wake me at five fifty five am", "Thu 11 05:55"), ("wake me tomorrow tomorrow at 7:30 7:30", "Thu 11 07:30"),
    ("wake me in ten ten minutes", "Wed 10 14:10"), ("wake me at ten ten thirty", "Thu 11 10:30"), ("wake me every every weekday at seven", "Thu 11 07:00 weekdays"),
    ("remind me at at 5 pm to to call mum", "Wed 10 17:00 call mum"), ("remind re- remind me at five five pm to call mum", "Wed 10 17:00 call mum"), ("remind me at 5 pm to say bye bye", "Wed 10 17:00 say bye bye"),
    ("remind me to say bye bye at at five five pm", "Wed 10 17:00 say bye bye"), ("remind me to buy two two euro stamps at 5 pm", "Wed 10 17:00 buy two two euro stamps"), ("remind me at 5 pm to log in in the kitchen", "Wed 10 17:00 log in in the kitchen"),
    ("remind me at 5 pm to put the heating on", "Wed 10 17:00 put the heating on"), ("remind me to turn the porch light on at 5 pm", "Wed 10 17:00 turn the porch light on"),
    ("remind me at 5 pm to hand the form in", "Wed 10 17:00 hand the form in"),
    ("remind me at 5 pm to re-read the letter", "Wed 10 17:00 re-read the letter"), ("remind me m-me tomorrow at t-ten to six pm to leave", "Thu 11 17:50 leave"),
])
def test_what_is_said_twice_is_one_word(tmp_path: Path, said: str, row: str) -> None:
    talk = Talk(tmp_path)
    answer = talk.say(said)
    assert talk.rows() == [row], answer


@pytest.mark.parametrize(("said", "question", "reply", "row"), [
    ("wake me at ten ten", "Do you mean 10 or 10:10?", "ten", "Thu 11 10:00"), ("wake me at ten ten", "Do you mean 10 or 10:10?", "ten ten", "Thu 11 10:10"), ("wake me at ten ten", "Do you mean 10 or 10:10?", "10:10", "Thu 11 10:10"),
    ("wake me tomorrow at 11 11 am", "Do you mean 11 or 11:11?", "the second one", "Thu 11 11:11"), ("wake me at ten ten", "Do you mean 10 or 10:10?", "good night", ""),
    ("remind me at ten ten pm to call mum", "Do you mean 10 or 10:10?", "just ten", "Wed 10 22:00 call mum"), ("remind me to call mum tomorrow at ten ten am", "Do you mean 10 or 10:10?", "ten ten", "Thu 11 10:10 call mum"),
])
def test_ten_ten_is_asked(tmp_path: Path, said: str, question: str, reply: str, row: str) -> None:
    talk = Talk(tmp_path)
    assert talk.say(said) == question and talk.rows() == []
    talk.say(reply)
    assert talk.rows() == ([row] if row else [])


def test_answers_may_be_repeated_too(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    talk.say("set an alarm for tomorrow")
    assert talk.say("seven seven") == "Alarm for 7:00 tomorrow morning."
    talk.say("set an alarm for Friday")
    assert talk.say("ten ten") == "Do you mean 10 or 10:10?"
    assert talk.say("ten ten") == "Alarm for 10:10 AM Friday."
    assert talk.say("cancel cancel my s-seven seven o'clock alarm") == "Cancelled the 7:00 AM tomorrow alarm."


def test_after_midnight_the_night_of_yesterday_is_still_to_come(tmp_path: Path) -> None:
    talk = Talk(tmp_path, _ep(2026, 6, 13, 0, 30))  # Saturday, half past midnight
    assert talk.say("wake me every Friday night at one") == "Alarm for 1:00 AM in the night after every Friday."
    assert talk.rows() == ["Sat 13 01:00 4"]


def test_remind_me_tomorrow_without_a_time_asks_what_time_and_at_five_asks_half_of_day(tmp_path: Path) -> None:
    talk = Talk(tmp_path)
    assert talk.say("remind me tomorrow to buy milk") == "What time?"
    assert talk.rows() == []
    assert talk.say("at five") == "Did you mean 5 AM or 5 PM?"
    assert talk.say("evening") == "Reminder to buy milk 5:00 PM tomorrow."
    assert talk.rows() == ["Thu 11 17:00 buy milk"]
