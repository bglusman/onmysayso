"""Announcements inside the house with the real core: who is where, what the asker is told, and what comes too late."""
from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from onmysayso_protocol import messages as m

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

from test_everyday_skills_together import KAEL, RINA, TARIN, House, _Conn, scene  # noqa: E402

import household.brain as brain_mod  # noqa: E402
from household.decisions import PLAYING_UNRECOGNIZED  # noqa: E402

NOWHERE = "I don't know where Kael is. Which room should I tell, or everybody?"


async def satellites(home: House, *rooms: str) -> None:
    """What a satellite does when it starts: one connection for each account of its people, before anybody has spoken."""
    for room in rooms:
        for account in (RINA, KAEL, TARIN):
            conn = home.conns[(account, room)] = _Conn(room)
            conn.plays = lambda notify_id, room=room: home.brain.timers.announcement_state(room, notify_id, "playing")
            await home.brain.on_connect(home.devices[room], conn)
            await home.brain.on_speaker_message(home.devices[room], conn, m.SpeakerIdentify(account, "account"))


def heard(home: House) -> dict[str, list[str]]:
    """What was said in each room since the last time this was asked."""
    out: dict[str, list[str]] = {}
    for (_, room), conn in home.conns.items():
        if conn.heard:
            out.setdefault(room, []).extend(conn.heard)
        conn.sent.clear()
    return out


# ------------------------------------------------------------------ where somebody is


def test_an_account_on_a_satellite_is_not_a_person_in_the_room(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office", "attic")
        assert await home.say("tell Kael the test results came back positive") == NOWHERE
        assert await home.say("tell the kids it is bedtime") == "I don't know where the kids are. Which room should I tell, or everybody?"
        assert heard(home) == {}
        await home.say("what time is it", KAEL, "office")
        assert await home.say("tell Kael the test results came back positive") == "Told the office."
        assert heard(home) == {"office": ["Rina says: the test results came back positive."]}

    scene(tmp_path, play)


def test_somebody_is_where_their_voice_was_heard_last_and_not_for_long(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office", "attic")
        await home.say("what time is it", KAEL, "attic")
        await home.say("what time is it", KAEL, "office")
        await home.say("tell Kael to come down")
        assert list(heard(home)) == ["office"]
        for last, answer in ((brain_mod.HEARD_RECENTLY_S - 5, "Told the office."), (brain_mod.HEARD_RECENTLY_S + 5, NOWHERE)):
            device, room, _ = home.brain._heard_in["kael"]
            home.brain._heard_in["kael"] = (device, room, time.monotonic() - last)
            assert await home.say("tell Kael to come down") == answer

    scene(tmp_path, play)


@pytest.mark.parametrize("how", ["name", "none", "session"])
def test_a_voice_that_was_not_recognized_places_nobody(tmp_path: Path, how: str) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        await home.say("what time is it", KAEL, "office", how=how)
        assert await home.say("tell Kael to come down") == NOWHERE

    scene(tmp_path, play)


def test_a_private_turn_and_a_voice_that_was_not_theirs_leave_no_trace_of_where_they_are(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office", "attic")
        await home.say("what time is it", KAEL, "attic")
        await home.say("what time is it", KAEL, "office", mode="private")
        assert await home.say("tell Kael to come down") == NOWHERE
        await home.say("what time is it", KAEL, "office")
        home.brain._not_heard("office", KAEL)
        assert await home.say("tell Kael to come down") == NOWHERE

    scene(tmp_path, play)


def test_a_satellite_of_ones_own_is_where_one_is(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rec = home.brain._records["office"]
        home.brain._records = {**home.brain._records, "office": type(rec)(**{**rec.__dict__, "attested_accounts": {KAEL: rec.attested_accounts[KAEL]}})}
        await satellites(home, "kitchen", "attic")
        conn = home.conns[(KAEL, "office")] = _Conn("office")
        conn.plays = lambda notify_id: home.brain.timers.announcement_state("office", notify_id, "playing")
        await home.brain.on_connect(home.devices["office"], conn)
        assert await home.say("tell Kael to come down") == "Told the office."
        assert heard(home) == {"office": ["Kael, Rina asks you to come down."]}

    scene(tmp_path, play)


def test_the_room_that_is_named_is_the_only_one(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office", "attic")
        await home.say("what time is it", TARIN, "attic")
        assert await home.say("tell Tarin in the office to come down") == "Told the office."
        assert heard(home) == {"office": ["Tarin, Rina asks you to come down."]}

    scene(tmp_path, play)


async def spoken_with_check(home: House, turn: str, score: float | None) -> None:
    """A turn on Kael's account in the office as the endpoint makes it: ``on_turn_start`` first, then the reply."""
    conn, device = home.conns[(KAEL, "office")], home.devices["office"]
    speaker = m.TurnSpeaker(KAEL, check=m.InlineSpeakerCheck(score=score), voice=m.SpeakerVoice(how="voice"))
    await home.brain.on_turn_start(device, conn, turn, speaker)
    async for _ in home.brain.reply(conn=conn, device=device, turn_id=turn, text="hello there", mode="normal", guest=False, child=False, speaker=speaker, turn_source="wake"):
        pass


@pytest.mark.parametrize("how", ["with the turn", "after the turn", "in the reply alone"])
def test_a_voice_that_is_taken_back_leaves_nobody_in_the_room(tmp_path: Path, how: str) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        await home.say("what time is it", KAEL, "office")
        assert "kael" in home.brain._heard_in
        conn, device = home.conns[(KAEL, "office")], home.devices["office"]
        for turn in ("x1", "x2"):
            if how == "with the turn":
                await spoken_with_check(home, turn, 0.05)
            elif how == "after the turn":
                await spoken_with_check(home, turn, None)
                await home.brain.on_speaker_message(device, conn, m.SpeakerCheck(turn, KAEL, score=0.05))
            else:
                async for _ in home.brain.reply(conn=conn, device=device, turn_id=turn, text="hello", mode="normal", guest=False, child=False,
                                                speaker=m.TurnSpeaker(KAEL, check=m.InlineSpeakerCheck(score=0.05)), turn_source="wake"):
                    pass
        assert any(isinstance(x, m.SpeakerState) and x.reason == "demoted" for x in conn.sent)
        heard(home)
        assert await home.say("tell Kael the results came back positive") == NOWHERE and heard(home) == {}

    scene(tmp_path, play)


def test_one_bad_check_is_enough_not_to_place_somebody(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        await spoken_with_check(home, "x1", 0.05)
        assert "kael" not in home.brain._heard_in
        await spoken_with_check(home, "x2", 0.9)
        assert "kael" in home.brain._heard_in
        await home.brain.on_turn_start(home.devices["office"], home.conns[(KAEL, "office")], "x3", m.TurnSpeaker(KAEL, check=m.InlineSpeakerCheck(score=0.05)))
        assert "kael" not in home.brain._heard_in
        await spoken_with_check(home, "x4", 0.9)
        await spoken_with_check(home, "x5", None)
        await home.brain.on_speaker_message(home.devices["office"], home.conns[(KAEL, "office")], m.SpeakerCheck("x5", KAEL, score=0.05))
        assert "kael" not in home.brain._heard_in

    scene(tmp_path, play)


def test_the_television_and_a_check_of_the_installation_place_nobody_and_hear_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        decide = brain_mod.decide_turn
        monkeypatch.setattr(brain_mod, "decide_turn", lambda **kw: replace(d := decide(**kw), access=replace(d.access, reason=PLAYING_UNRECOGNIZED)))  # a household's policy may say so of any voice
        await home.say("buy now", KAEL, "office", source="followup", playing=True)
        assert "kael" not in home.brain._heard_in
        monkeypatch.undo()
        smoke = _Conn("attic")
        smoke.smoke = True
        await home.brain.on_connect(home.devices["attic"], smoke)
        assert await home.say("tell everybody dinner is ready") == "Told the office." and smoke.heard == []

    scene(tmp_path, play)


# ------------------------------------------------------------------ what the asker is told


def test_a_room_was_told_only_when_it_began_to_play_there(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.plays = None  # it has it, but another sound is in the way
        began = time.monotonic()
        assert await home.say("tell the office dinner is ready") == "I'll tell the office as soon as it's free."
        assert time.monotonic() - began < 3.0
        home.brain.timers.announcement_state("office", next(x.notify_id for x in office.sent if isinstance(x, m.Notify)), "dropped")
        await asyncio.sleep(0.05)
        assert home.conns[(RINA, "kitchen")].heard == ["My announcement to the office expired before it could be played."]

    scene(tmp_path, play)


def test_what_a_satellite_refuses_at_once_is_not_promised_and_is_said_once(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.plays = lambda notify_id: home.brain.timers.announcement_state("office", notify_id, "dropped")
        assert await home.say("tell the office dinner is ready") == "It couldn't be played in the office."
        await asyncio.sleep(0.05)
        assert rina.heard == []

    scene(tmp_path, play)


def test_what_a_satellite_has_is_not_sent_again_when_it_reconnects(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.plays = None
        await home.say("tell the office dinner is ready")
        home.brain.on_disconnect(home.devices["office"], office)
        back = await home.enter(KAEL, "office")
        await home.brain.timers.deliver_due("office")
        assert office.heard == ["Rina says: dinner is ready."] and back.heard == []

    scene(tmp_path, play)


def test_only_the_satellite_itself_can_say_what_became_of_it(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.plays = lambda notify_id: home.brain.timers.announcement_state("attic", notify_id, "playing")
        assert await home.say("tell the office dinner is ready") == "I'll tell the office as soon as it's free."

    scene(tmp_path, play)


def test_what_waits_for_a_room_survives_a_reconnect(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.busy = True
        assert await home.say("tell the office dinner is ready") == "I'll tell the office as soon as it's free."
        home.brain.on_disconnect(home.devices["office"], office)
        back = await home.enter(KAEL, "office")
        await asyncio.sleep(0.05)
        assert back.heard == ["Rina says: dinner is ready."] and office.heard == rina.heard == []
        sent = next(x for x in back.sent if isinstance(x, m.Notify))
        assert sent.household is True and sent.expires_in_s is not None and 110 <= sent.expires_in_s <= 120

    scene(tmp_path, play)


def test_a_connection_that_breaks_while_it_is_told_does_not_lose_it(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")

        async def gone(_msg: Any) -> None:
            raise ConnectionError("gone")

        office.send_msg = gone  # type: ignore[method-assign]
        assert await home.say("tell the office dinner is ready") == "I'll tell the office as soon as it's free."
        back = await home.enter(KAEL, "office")
        await asyncio.sleep(0.05)
        assert back.heard == ["Rina says: dinner is ready."]

    scene(tmp_path, play)


@pytest.mark.parametrize("has_it", [False, True])
def test_after_two_minutes_it_is_dropped_and_the_asker_hears_of_it_once(tmp_path: Path, has_it: bool) -> None:
    """Also when the satellite took it and was never heard of again."""
    async def play(home: House) -> None:
        rina = await home.enter(RINA, "kitchen")
        office = await home.enter(KAEL, "office")
        office.busy, office.plays = not has_it, None
        await home.say("tell the office dinner is ready")
        timers, clock = home.brain.timers, home.brain.timers._clock
        for passed, told in ((119, 0), (125, 1), (130, 1)):
            timers._clock = lambda passed=passed: clock() + passed
            office.sent.clear()
            office.busy = passed == 119 and not has_it
            timers.sweep_expired_announcements()
            await timers.deliver_due("office")
            await asyncio.sleep(0.05)
            assert office.heard == [] and len(rina.heard) == told

    scene(tmp_path, play)


# ------------------------------------------------------------------ rooms of the house


def test_a_chat_or_a_call_is_no_room_of_the_house(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        chat = _Conn("!kqzpp:example.org")
        chat.in_house = False  # type: ignore[attr-defined]  # what the endpoint takes from a hello without ``in_house``
        await home.brain.on_connect(home.devices["attic"], chat)
        await home.brain.on_speaker_message(home.devices["attic"], chat, m.SpeakerIdentify(KAEL, "voice", 0.9))
        assert await home.say("tell everybody dinner is ready") == "Told the office."
        assert await home.say("tell Kael dinner is ready") == NOWHERE
        home.brain.on_disconnect(home.devices["attic"], chat)
        assert await home.say("tell everybody dinner is ready") == "Told the office."
        assert chat.heard == []

    scene(tmp_path, play)


BRAM, GUS = "@bram:example.org", "@gus:example.org"


@pytest.mark.parametrize(("who", "says"), [(KAEL, "Kael says: dinner is ready."), (TARIN, "Tarin says: dinner is ready."), (GUS, "")])
@pytest.mark.parametrize("hint", [None, "restricted"])
def test_what_is_typed_in_a_chat_comes_from_the_person_and_never_from_an_id(tmp_path: Path, who: str, says: str, hint: str | None) -> None:
    if who == KAEL and hint is not None:
        pytest.skip("an adult's account that is restricted is an unknown voice, and announces nothing")

    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        room = "!xyzzy:example.org"
        chats = {}
        for account in (who, BRAM):
            chat = chats[account] = _Conn(room if account == who else "!other:example.org")
            chat.in_house = False  # type: ignore[attr-defined]
            await home.brain.on_connect(home.devices["attic"], chat)
            await home.brain.on_speaker_message(home.devices["attic"], chat, m.SpeakerIdentify(account, "account"))
        said = "".join([d async for d in home.brain.reply(conn=chats[who], device=home.devices["attic"], turn_id="c1", text="tell everybody dinner is ready", mode="normal",
                                                          guest=False, child=False, speaker=m.TurnSpeaker(who), privacy_hint=hint)])
        await asyncio.sleep(0.05)
        assert heard(home) == ({"kitchen": [says]} if says else {})
        assert all(c.heard == [] for c in chats.values()) and "!" not in said
        assert ("Told the kitchen." in said) is bool(says) and not home.brain._heard_in.get("kael")

    scene(tmp_path, play, {BRAM: {"person": "Bram", "ceiling": "adult"}, GUS: {"person": "Gus", "ceiling": "guest"}})


def test_a_call_with_a_voice_nobody_knows_gives_neither_a_name_nor_an_id(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        call = home.conns[(KAEL, "attic")] = _Conn("!xyzzy:example.org")
        call.in_house = False  # type: ignore[attr-defined]
        await home.brain.on_connect(home.devices["attic"], call)
        await home.brain.on_speaker_message(home.devices["attic"], call, m.SpeakerIdentify(KAEL, "account"))
        await home.say("tell everybody dinner is ready", KAEL, "attic", how="none")
        assert heard(home) == {"kitchen": ["Announcement: dinner is ready."]}

    scene(tmp_path, play)


def test_quiet_hours_are_those_of_the_house(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def play(home: House) -> None:
        hours: list[int] = []
        decide = home.brain._policy.decide
        monkeypatch.setattr(home.brain._policy, "decide", lambda name, facts: hours.append(facts.hour) if name == "announce" else None or decide(name, facts))
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        for name in ("Pacific/Kiritimati", "Pacific/Pago_Pago"):
            home.brain._places["home"] = replace(home.brain._places["home"], timezone=name)
            hours.clear()
            await home.say("tell the office dinner is ready")
            assert set(hours) <= {datetime.now(ZoneInfo(name)).hour, (datetime.now(ZoneInfo(name)).hour - 1) % 24} and hours

    scene(tmp_path, play)


# ------------------------------------------------------------------ the open question


@pytest.mark.parametrize("answer", ["never mind", "stop", "cancel", "what time is it?", "turn off the lights"])
@pytest.mark.parametrize("source", ["followup", "wake"])
def test_what_is_no_message_is_not_announced_and_closes_the_question(tmp_path: Path, answer: str, source: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        assert await home.say("tell everybody") == "What would you like me to say?"
        await home.say(answer, source=source)
        await home.say("dinner is on the table now", source="followup")
        assert heard(home) == {}

    scene(tmp_path, play)


@pytest.mark.parametrize("source", ["followup", "wake"])
def test_a_message_of_any_length_is_the_answer(tmp_path: Path, source: str) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        await home.say("tell everybody")
        assert await home.say("dinner is on the table now", source=source) == "Told the office."
        assert heard(home) == {"office": ["Rina says: dinner is on the table now."]}

    scene(tmp_path, play)


@pytest.mark.parametrize(("why", "answers"), [("not_alike", False), ("between_two", False), ("too_short", True)])
def test_another_voice_does_not_answer_for_the_asker(tmp_path: Path, why: str, answers: bool) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        await home.say("tell everybody")
        speaker = m.TurnSpeaker(RINA, voice=m.SpeakerVoice(how="none", why=why))
        async for _ in home.brain.reply(conn=home.conns[(RINA, "kitchen")], device=home.devices["kitchen"], turn_id="other", text="the show starts now",
                                        mode="normal", guest=False, child=False, speaker=speaker, turn_source="followup"):
            pass
        await asyncio.sleep(0.05)
        assert bool(heard(home)) is answers

    scene(tmp_path, play)


def test_somebody_who_cannot_be_placed_is_told_in_the_room_that_is_named_then(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office", "attic")
        assert await home.say("tell Kael to come down") == NOWHERE
        assert await home.say("the attic", source="followup") == "Told the attic."
        assert heard(home) == {"attic": ["Kael, Rina asks you to come down."]}

    scene(tmp_path, play)


def test_what_can_you_do_leaves_announcements_out_for_a_voice_that_may_not_make_any(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        said = await home.say("what can you do")
        assert "make announcements" in said and "alarms and reminders" in said and "say start learning mode" in said and len(said.split()) <= 45
        assert "announcements" not in await home.say("what can you do", hint="restricted", how="none")

    scene(tmp_path, play)




# ------------------------------------------------------------------ "Shall I?"


@pytest.mark.parametrize(("voice", "sends"), [
    ({"how": "voice"}, True), ({"how": "session"}, True), ({"how": "none", "why": "too_short"}, True), ({"how": "none", "why": "not_alike"}, False), ({"how": "none", "why": "between_two"}, False),
])
def test_a_short_yes_sends_what_was_read_back_with_the_name_of_who_asked(tmp_path: Path, voice: dict[str, str], sends: bool) -> None:
    """A yes takes less than a second, so a satellite never recognizes a voice by it."""
    async def play(home: House) -> None:
        await home.enter(RINA, "kitchen")
        await home.enter(KAEL, "office")
        assert await home.say("tell everybody the cake is hidden for the adults") == "I'd say in the office: \"Rina says: the cake is hidden for the adults.\" Shall I?"
        said = "".join([d async for d in home.brain.reply(conn=home.conns[(RINA, "kitchen")], device=home.devices["kitchen"], turn_id="yes", text="yes", mode="normal", guest=False,
                                                          child=False, speaker=m.TurnSpeaker(RINA, voice=m.SpeakerVoice(**voice)), turn_source="followup")])
        await asyncio.sleep(0.05)
        assert heard(home) == ({"office": ["Rina says: the cake is hidden for the adults."]} if sends else {}) and ("Told" in said) is sends

    scene(tmp_path, play)


@pytest.mark.parametrize("other", [{"playing": True, "how": "none"}, {"hint": "guest"}, {"hint": "restricted", "how": "none"}, {"account": TARIN}, {"account": KAEL, "room": "office"}])
def test_nobody_else_can_say_yes(tmp_path: Path, other: dict[str, Any]) -> None:
    async def play(home: House) -> None:
        for account in (RINA, TARIN):
            await home.enter(account, "kitchen")
        await home.enter(KAEL, "office")
        await home.say("tell everybody the cake is hidden for the adults")
        await home.say("yes", source="followup", **other)
        assert heard(home) == {}

    scene(tmp_path, play)


def test_taking_a_voice_back_forgets_the_place_by_itself(tmp_path: Path) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        await home.say("what time is it", KAEL, "office")
        state = home.brain._conn_state(home.devices["office"], home.conns[(KAEL, "office")])
        home.brain._take_back(home.devices["office"], state, KAEL)
        assert "kael" not in home.brain._heard_in and KAEL not in state.identities

    scene(tmp_path, play)


@pytest.mark.parametrize(("account", "marked"), [(RINA, True), (TARIN, False)])
def test_an_announcement_may_use_a_hosted_voice_only_if_the_turn_that_asked_may(tmp_path: Path, account: str, marked: bool) -> None:
    async def play(home: House) -> None:
        await satellites(home, "kitchen", "office")
        for conn in home.conns.values():
            conn.caps = {m.SPEECH: [m.HOSTED_SPEECH]}
        assert await home.say("tell everybody dinner is ready", account) == "Told the office."  # a child's words do not leave the house
        notes = [x for c in home.conns.values() for x in c.sent if isinstance(x, m.Notify)]
        assert notes and all((x.hosted_voice is True) is marked for x in notes), notes

    scene(tmp_path, play)
