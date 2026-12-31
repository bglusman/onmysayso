"""Somebody new is introduced by voice. A voice here is a constant level, and its embedding says which level it was."""

import asyncio
import functools
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from onmysayso_voice.speakerid.introduce import CONFIRM_S, EXPIRES_S, Introductions, answered, introduced
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, changing

ALEX, KID, SAM, PAT, NOBODY = 1, 2, 3, 4, 5
ACCOUNTS, NEW = {"alex": "k-alex", "kid": "k-kid"}, {"sam": "k-sam", "pat": "k-pat"}
YES = "Yes, you can learn my voice."


def sync(test):
    @functools.wraps(test)
    def run(**kwargs):
        asyncio.run(test(**kwargs))
    return run


def needs_client() -> None:
    """With the rights a satellite gives to a turn. This library is also tested alone, where that package is missing; the whole gate has it."""
    pytest.importorskip("onmysayso_client")


def sound(voice: float, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * 16000), int(voice * 3000), "<i2").tobytes()


def embed(x: np.ndarray) -> np.ndarray:
    level = float(np.mean(x)) * 32768 / 3000
    low = int(level + 1e-3)
    v = np.zeros(8)
    v[low], v[low + 1] = 1 - (level - low), level - low
    return v


@dataclass(frozen=True)
class Access:
    person: str


class Brain:
    accepts_stream = True

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.people: list[str] = []
        self.access: list[Any] = []

    async def reply(self, text, history, access, **kwargs):
        self.asked.append(text)
        self.people.append(access.person)
        self.access.append(access)
        return "from the core"


class House:
    def __init__(self, path, **more) -> None:
        self.more = more
        self.now, self.brain, self.path = 0.0, Brain(), path
        self.device = self.another()

    def another(self) -> Introductions:
        def picker(store, accounts):
            return VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.4))
        return Introductions(self.brain, embed, self.path, ACCOUNTS, NEW, "k-someone", picker, clock=lambda: self.now, **self.more)

    async def say(self, voice: float, text: str, seconds: float = 8.0) -> str:
        account = await self.device.pick(sound(voice, seconds), text)
        return await self.device.reply(text, [], Access(account))


@pytest.fixture
def house(tmp_path) -> House:
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [embed(np.frombuffer(sound(ALEX), "<i2") / 32768)])
    store.enroll("kid", Role.CHILD, [embed(np.frombuffer(sound(KID), "<i2") / 32768)])
    store.save(tmp_path / "voices.npz")
    return House(tmp_path / "voices.npz")


@pytest.mark.parametrize("text", ["Meet Sam.", "This is Sam.", "I'd like to introduce you to my mother-in-law, Sam!", "Say hello to Sam",
                                  "Create a new memory profile for Sam.", "Remember my friend Sam.", "Please learn Sam's voice",
                                  "Can you get to know Sam?", "Hi, meet Sam. She's my daughter.",
                                  "Hey, please meet Sam!", "I want you to remember my friend Sam.", "I'm late. Meet Sam."])
def test_ways_to_introduce_somebody(text):
    assert introduced(text, ["sam", "pat"]) == ["sam"]


@pytest.mark.parametrize("text", ["Remember that Sam likes tea.", "This is Sam's book.", "When do we meet Sam?", "Sam is here.",
                                  "What did Sam say?", "Meet me at noon.", "Remember the same thing.", "Forget Sam.",
                                  "Remind me to meet Sam at noon.", "I'm going to meet Sam tomorrow.", "Meet Sam at noon.", "Leave a voice note for Sam.",
                                  "Add training with Sam to the calendar.", "Meet Samm.", "Don't meet Sam.", "This is Sam, she needs an ambulance.", "Remember Sam, she is allergic to peanuts.", "This is Sam, turn on the light."])
def test_talking_about_somebody_is_no_introduction(text):
    assert introduced(text, ["sam", "pat"]) == []


@sync
async def test_a_new_person_agrees_talks_and_is_known_on_every_device(house):
    other = house.another()
    assert "Hi Sam" in await house.say(ALEX, "Meet Sam.")
    assert "Thank you" in await house.say(SAM, YES, 2)
    for _ in range(3):
        assert "?" in (r := await house.say(SAM, "I went for a walk.")) or "Tell me" in r
    assert "I know your voice now" in await house.say(SAM, "And then home.")
    assert house.brain.asked == []  # none of it went to the core
    assert await house.device.pick(sound(SAM)) == "k-sam" == await other.pick(sound(SAM))
    assert await house.device.pick(sound(ALEX)) == "k-alex"
    assert await house.say(SAM, "What time is it?") == "from the core"
    assert house.path.stat().st_mode & 0o777 == 0o600


@sync
async def test_nobody_can_agree_for_the_new_person(house):
    await house.say(ALEX, "Meet Sam.")
    assert "hear that from Sam" in await house.say(ALEX, "Yes, go ahead.")
    assert "won't learn" in await house.say(SAM, "No, I'd rather not.")
    assert await house.say(SAM, "What time is it?") == "from the core"


@pytest.mark.parametrize("voice", [KID, NOBODY])
@sync
async def test_only_a_known_adult_can_introduce_or_forget(house, voice):
    assert "an adult I know" in await house.say(voice, "Meet Sam.")
    await meet(house, "Meet Sam.", SAM)
    assert "adult" in await house.say(voice, "Forget Sam.")
    assert await house.device.pick(sound(SAM)) == "k-sam"


async def meet(house, text: str, voice: float) -> str:
    await house.say(ALEX, text)
    await house.say(voice, YES)
    for _ in range(2):
        await house.say(voice, "A long story.")
    return await house.say(voice, "The end of it.")


@sync
async def test_forgetting_a_voice(house):
    await meet(house, "Meet Sam.", SAM)
    assert await house.say(ALEX, "Don't forget Sam.") == "from the core"
    before = house.path.read_bytes()
    assert "yes, delete Sam's voice" in await house.say(ALEX, "Forget Sam's voice.")
    assert house.path.read_bytes() == before
    assert "no longer know" in await house.say(ALEX, "Yes.")
    assert await house.device.pick(sound(SAM)) == "k-someone"


@pytest.mark.parametrize("voice, text, reply", [
    (ALEX, "No.", "I kept Sam's voice"), (ALEX, "Cancel.", "I kept Sam's voice"), (ALEX, "Yes, but don't.", "from the core"),
    (ALEX, "Save her voice.", "from the core"), (ALEX, "That's okay.", "from the core"), (ALEX, "Save Sam's voice.", "from the core"), (ALEX, "Sure is cold.", "from the core"),
    (ALEX, "Delete my calendar entry.", "from the core"), (ALEX, "Yes, delete it?", "from the core"), (ALEX, "What time is it?", "from the core"), (ALEX, "Are you sure?", "from the core"),
    *[(ALEX, t, "I kept Sam's voice") for t in ("Forget it.", "Oh, forget it.", "Please forget it.", "Forget it, thanks.", "Forget that.", "Yes, forget it.", "Never mind.")],
    (ALEX, "Forget him.", "from the core"), (ALEX, "Yes, delete Pat's voice.", "from the core"), (ALEX, "Delete Pat.", "from the core"),
    (SAM, "Yes.", "from the core"), (KID, "Yes.", "from the core"), (NOBODY, "Yes.", "from the core")])
@sync
async def test_only_a_yes_from_who_asked_deletes_a_voice(house, voice, text, reply):
    await meet(house, "Meet Sam.", SAM)
    before = house.path.read_bytes()
    await house.say(ALEX, "Forget Sam.")
    assert reply in await house.say(voice, text)
    assert await house.say(ALEX, "Yes.") == "from the core"  # the question is over
    assert house.path.read_bytes() == before


@pytest.mark.parametrize("text", ["Yes, delete Sam's voice.", "Yes, forget him.", "Yes, please forget Sam.", "Delete it.", "Yes, I'm sure."])
@sync
async def test_ways_to_confirm_also_after_some_quiet(house, text):
    await meet(house, "Meet Sam.", SAM)
    await house.say(ALEX, "Forget Sam.")
    house.now += 11
    assert await house.device.game_timeout("k-alex") == ""  # nobody spoke for a while
    assert "no longer know" in await house.say(ALEX, text)


@sync
async def test_a_yes_to_what_a_game_asks_meanwhile_deletes_nothing(house):
    await meet(house, "Meet Sam.", SAM)
    before = saved(house)
    await house.say(ALEX, "Forget Sam.")
    house.brain.game_timeout = lambda identity: "Time is up. Ready for the next one?"
    assert "next one" in await house.device.game_timeout("k-alex")
    assert await house.say(ALEX, "Yes.") == "from the core" and saved(house) == before


def test_introductions_preserves_unknown_flags_from_older_core(house):
    house.brain.turn_flags = lambda identity: None
    assert house.device.turn_flags("k-alex") is None


@pytest.mark.parametrize("how", ["late", "stop"])
@sync
async def test_a_yes_to_no_open_question_deletes_nothing(house, how):
    await meet(house, "Meet Sam.", SAM)
    before = house.path.read_bytes()
    await house.say(ALEX, "Forget Sam.")
    if how == "late":
        house.now += CONFIRM_S + 1
    else:
        house.device.window_closed("k-alex")
    assert await house.say(ALEX, "Yes.") == "from the core" and house.path.read_bytes() == before


@sync
async def test_two_people_one_after_the_other(house):
    assert "Hi Pat" in await meet(house, "This is Sam and Pat.", SAM)
    await house.say(PAT, YES)
    for _ in range(3):
        last = await house.say(PAT, "A story.")
    assert "I know your voice now" in last


@sync
async def test_other_people_talking_are_not_learned(house):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES, 4)
    assert "somebody else" in await house.say(NOBODY, "Me too!")
    assert await house.say(ALEX, "Me too!") == await house.say(KID, "Me too!") == "from the core"
    assert len(house.device._meeting.clips) == 1
    assert await house.device.pick(sound(SAM)) == "k-someone"


@sync
async def test_a_voice_too_much_like_a_known_one_is_not_saved(house):
    before = house.path.read_bytes()
    await house.say(ALEX, "Meet Sam.")
    await house.say(KID + 0.3, YES, 4)
    replies = [await house.say(KID + 0.3, "A story.") for _ in range(9)]
    assert not any("I know your voice now" in r for r in replies) and house.path.read_bytes() == before
    clips = [np.frombuffer(sound(KID + 0.3), "<i2") / 32768] * 3
    assert house.device._learn("sam", clips) == "kid" and house.path.read_bytes() == before


@sync
async def test_the_refusal_of_a_voice_too_much_like_a_known_one_is_said(house, monkeypatch):
    before = saved(house)
    monkeypatch.setattr(house.device, "_learn", lambda name, clips: "kid")
    await house.say(ALEX, "Meet Sam.")
    assert "Thank you" in await house.say(SAM, YES)
    replies = [await house.say(SAM, "A story.") for _ in range(9)]
    assert any("sound too much like Kid" in r for r in replies) and not any("I know your voice now" in r for r in replies)
    assert saved(house) == before


@sync
async def test_cancel_and_expiry_give_the_device_back(house):
    await house.say(ALEX, "Meet Sam.")
    assert "stopped" in await house.say(ALEX, "Never mind.")
    assert await house.say(ALEX, "What time is it?") == "from the core"
    await house.say(ALEX, "Meet Sam.")
    house.now += EXPIRES_S + 1
    expired = await house.say(ALEX, "What time is it?")
    assert expired == "from the core"
    notice = house.device.take_notice("k-someone")
    assert "ran out of time" in notice and "saved nothing" in notice
    assert house.device.take_notice("k-someone") == ""
    assert await house.say(ALEX, "What time is it?") == "from the core"


@sync
async def test_too_little_speech_saves_nothing(house):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES, 1)
    replies = [await house.say(SAM, "Skip.", 1) for _ in range(9)]
    assert "didn't hear enough" in replies[-1]
    assert await house.device.pick(sound(SAM)) == "k-someone"


@sync
async def test_a_name_nobody_prepared(house):
    assert "add your name" in await house.say(ALEX, "Meet Robin.")
    assert await house.say(NOBODY, "Meet Robin.") == "from the core"


@sync
async def test_a_failure_is_said_and_ends_it(house, monkeypatch):
    await house.say(ALEX, "Meet Sam.")
    monkeypatch.setattr(house.device, "_consent", lambda *a: 1 / 0)
    assert "Something went wrong" in await house.say(SAM, YES)
    assert await house.say(SAM, "Hello") == "from the core"


OTHER_MIC = 3.7  # Sam at another microphone: too unlike what was learned


async def known_sam(house) -> None:
    await meet(house, "Meet Sam.", SAM)
    assert await house.device.pick(sound(OTHER_MIC)) == "k-someone"


@sync
async def test_somebody_known_is_introduced_again_and_known_at_both_microphones(house):
    await known_sam(house)
    assert "meet Sam" in await house.say(OTHER_MIC, "Hi, this is Sam.")
    assert "I know your voice now" in await meet(house, "Meet Sam.", OTHER_MIC)
    assert await house.device.pick(sound(OTHER_MIC)) == "k-sam" == await house.another().pick(sound(SAM))


@sync
async def test_somebody_known_can_ask_for_more_practice(house):
    assert "Alex" in await house.say(ALEX, "Please learn my voice better.")
    for _ in range(2):
        last = await house.say(ALEX, "A story.", 11)
    assert "I know your voice now" in last
    assert await house.say(NOBODY, "Learn my voice.") == "from the core"


@sync
async def test_an_adult_says_yes_for_a_child_who_stays_a_child(house):
    assert "Alex, if I may learn" in await house.say(ALEX, "Meet Kid.")
    assert "Alex, if I may learn" in await house.say(KID, "Yes!")
    assert "Thank you" in await house.say(ALEX, "Yes.")
    for _ in range(4):
        last = await house.say(KID, "A story.")
    assert "I know your voice now" in last
    assert ProfileStore.load(house.path).roles["kid"] is Role.CHILD
    assert await house.device.pick(sound(ALEX)) == "k-alex"


@pytest.mark.parametrize("text", ["This is Kid.", "Remember Kid.", "Say hello to Kid."])
@sync
async def test_small_talk_about_somebody_known_goes_to_the_core(house, text):
    assert await house.say(ALEX, text) == "from the core"
    assert await house.say(ALEX, "Hi, this is Alex.") == "from the core"


AWAY = 1.75  # Alex at another microphone: nearest to the kid here, so not believed
ODD_ALEX = 0.4  # Alex at another microphone: 0.55 like Alex, too little for the picker


@pytest.fixture
def learning(house, monkeypatch) -> House:
    """A house that is still learning, where the picker wants a voice to be nearly the same."""
    house.more = {"still_learning": True}
    house.device = house.another()
    house.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.95))
    house.device._voices.read()
    return house


@sync
async def test_a_name_is_believed_when_the_voice_is_nearest_to_it_and_then_learned(learning):
    assert await learning.say(ODD_ALEX, "What time is it?") == "from the core"
    assert await learning.say(ODD_ALEX, "Hi, it's Alex.") == "from the core"
    assert await learning.say(ODD_ALEX, "What time is it?", 2) == "from the core"
    assert learning.brain.people == ["k-someone", "k-alex", "k-alex"]
    assert await learning.device.pick(sound(NOBODY)) == "k-someone"  # somebody else at the same time
    assert await learning.device.pick(sound(KID)) == "k-kid"
    await learning.say(ODD_ALEX, "A long story.", 14)
    await learning.device._learning
    learning.now += 3600
    assert await learning.device.pick(sound(ODD_ALEX)) == "k-alex" == await learning.device.pick(sound(ALEX))


@pytest.mark.parametrize("voice", [KID + 0.3, NOBODY, AWAY])
@sync
async def test_a_name_is_not_believed_from_a_voice_nearer_to_another_or_to_nobody(learning, voice):
    assert "don't recognize" in await learning.say(voice, "Hi, this is Alex.")
    assert await learning.device.pick(sound(voice)) == "k-someone"


@sync
async def test_a_believed_name_lapses(learning):
    await learning.say(ODD_ALEX, "I'm Alex.", 2)
    assert await learning.device.pick(sound(ODD_ALEX, 2)) == "k-alex"
    learning.now += 601
    assert await learning.device.pick(sound(ODD_ALEX, 2)) == "k-someone"


@pytest.mark.parametrize("text", ["Keep this private: I lost my job.", "Go off the record.", "Between us, I lost my job."])
@sync
async def test_what_a_believed_person_says_in_private_is_theirs_and_not_learned_from(learning, text):
    learning.more["private_phrases"] = ["between us"]
    make = learning.device._voices._make
    learning.device = learning.another()
    learning.device._voices._make = make
    learning.device._voices.read()
    await learning.say(ODD_ALEX, "Hi, it's Alex.", 2)
    clips = len(learning.device._practice["alex"].clips)
    before = saved(learning)
    await learning.say(ODD_ALEX, text, 30)
    assert learning.brain.people[-1] == "k-alex"
    assert len(learning.device._practice["alex"].clips) == clips and learning.device._learning is None and saved(learning) == before


@sync
async def test_a_name_said_in_private_is_believed_and_not_learned_from(learning):
    before = saved(learning)
    await learning.say(ODD_ALEX, "Keep this private. It's Alex.", 30)
    assert learning.brain.people[-1] == "k-alex" and not learning.device._practice["alex"].clips
    assert learning.device._learning is None and saved(learning) == before


@sync
async def test_a_households_own_words_for_private_reach_the_core_during_an_introduction(house):
    house.more = {"private_phrases": ["between us"]}
    house.device = house.another()
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    clips = len(house.device._meeting.clips)
    assert await house.say(SAM, "Between  us, I've been ill.") == "from the core"
    assert len(house.device._meeting.clips) == clips


def test_names_are_lowercase(house, monkeypatch):
    monkeypatch.setitem(ACCOUNTS, "Robin", "k-robin")
    with pytest.raises(ValueError, match="lowercase.*Robin"):
        house.another()


@sync
async def test_names_are_not_believed_unless_that_is_chosen(house):
    house.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.95))
    house.device._voices.read()
    assert "don't recognize" in await house.say(ODD_ALEX, "Hi, it's Alex.")


@sync
async def test_a_new_child_is_agreed_for_by_the_adult_and_saved_as_a_child(house):
    house.more = {"children": ["sam"]}
    house.device = house.another()
    assert "Alex, if I may learn" in await house.say(ALEX, "Meet Sam. She's my daughter.")
    await house.say(SAM, "What is on my calendar?", 1.2)
    assert house.brain.people == ["k-someone"]  # right after the adult, and it is not the adult who speaks
    assert "Alex, if I may learn" in await house.say(SAM, "Yes.")
    assert "play" in await house.say(ALEX, "Yes, that's okay.")
    await house.say(SAM, "This is private.", 1.2)
    assert house.brain.people == ["k-someone"] * 2
    for n in range(1, 4):
        await house.say(SAM, "A story.", 1.2)
        assert len(house.device._meeting.clips) == n and len(house.brain.people) == 2
    for _ in range(4):
        last = await house.say(SAM, "A story.")
    assert "I know your voice now" in last
    assert ProfileStore.load(house.path).roles["sam"] is Role.CHILD


@sync
async def test_somebody_who_says_nothing_is_asked_again_a_few_times(house):
    assert await house.device.game_timeout("k-alex") == ""
    await house.say(ALEX, "Meet Sam.")
    for _ in range(2):
        assert "Sam, are you there?" in await house.device.game_timeout("k-alex")
    assert "wake me" in await house.device.game_timeout("k-alex")
    assert await house.device.game_timeout("k-alex") == ""
    assert "Thank you" in await house.say(SAM, YES)
    assert "are you there? What did you do today" in await house.device.game_timeout("k-someone")


@sync
async def test_a_child_does_not_agree_for_themselves(house):
    assert await house.say(KID, "Learn my voice.") == "from the core"


@sync
async def test_a_core_that_fails_is_not_reported_as_a_failed_introduction(learning, monkeypatch):
    async def fail(*_, **__):
        raise ConnectionError("core")
    monkeypatch.setattr(learning.brain, "reply", fail)
    with pytest.raises(ConnectionError):
        await learning.say(ODD_ALEX, "Hi, it's Alex.")


@sync
async def test_a_forgotten_voice_is_not_taken_for_the_one_just_heard(learning):
    await meet(learning, "Meet Sam.", SAM)
    assert await learning.device.pick(sound(SAM - 0.4)) == "k-someone"
    await learning.say(SAM - 0.4, "I'm Sam.", 2)
    assert await learning.device.pick(sound(SAM - 0.4, 2)) == "k-sam"
    await learning.say(ALEX, "Forget Sam.")
    await learning.say(ALEX, "Yes.")
    assert await learning.device.pick(sound(SAM - 0.4)) == "k-someone"


# -- whose voice, and whose yes ------------------------------------------------------------------------------------------------------

def saved(house) -> bytes:
    return house.path.read_bytes()


@pytest.mark.parametrize("start, voice", [("Learn my voice.", NOBODY), ("Learn my voice.", SAM)])
@sync
async def test_the_answers_must_be_in_the_voice_that_asked(house, start, voice):
    before = saved(house)
    await house.say(ALEX, start)
    for _ in range(9):
        await house.say(voice, "A story.")
    assert saved(house) == before and await house.device.pick(sound(voice)) == "k-someone"


@sync
async def test_a_stranger_is_not_learned_as_somebody_known(house):
    await meet(house, "Meet Sam.", SAM)
    before = saved(house)
    await house.say(ALEX, "Meet Sam.")
    assert "can't tell yet" in await house.say(NOBODY, YES)
    for _ in range(5):
        await house.say(NOBODY, "A story.")
    assert saved(house) == before


@sync
async def test_a_child_that_is_known_is_not_mixed_up_with_a_stranger(house):
    before = saved(house)
    await house.say(ALEX, "Meet Kid.")
    await house.say(ALEX, "Yes.")
    for _ in range(9):
        await house.say(NOBODY, "A story.")
    assert saved(house) == before


@pytest.mark.parametrize("voice", [ALEX, KID, ALEX + 0.7, KID + 0.4])
@sync
async def test_nobody_known_says_yes_for_somebody_new(house, voice, monkeypatch):
    house.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.95))
    house.device._voices.read()
    await house.say(ALEX, "Meet Sam.")
    assert "hear that from Sam" in await house.say(voice, "Yes!")
    assert not house.device._meeting.agreed and not house.device._meeting.clips


@pytest.mark.parametrize("text", ["Please don't learn my voice.", "Never learn my voice.", "Stop learning my voice."])
@sync
async def test_what_is_no_request_to_learn_goes_to_the_core(house, text):
    assert await house.say(ALEX, text) == "from the core"


@sync
async def test_status_question_gives_true_state_instead_of_starting_learning(house):
    assert "already know Alex's voice" in await house.say(ALEX, "Did you learn my voice?")
    assert house.device._meeting is None


NO_YES = ["Are you sure?", "Is that okay with everyone?", "Okay, what is this?", "Sure, but why", "What happens if I say yes?", "You can't learn my voice.",
          "You can't.", "You can't do that.", "You cannot.", "Sure is cold today.", "Okay, hold on a second.", "I'm fine, thanks.", "Okay, I changed my mind.",
          "No problem, but not now.", "Why not ask me later.", "I don't mind, but please don't.", "Okay, dinner is ready.", "Yes?", "Yesterday was fine.",
          "Yes, but not today.", "That's okay.", "It's okay, thanks.", "That's all right.", "Of course not.", "You can go home now.", "Don't learn my voice.", "Can you learn my voice?"]


@pytest.mark.parametrize("text", NO_YES)
def test_what_is_no_yes(text):
    assert answered(text) is not True


@pytest.mark.parametrize("name, voice", [("Sam", SAM), ("Kid", ALEX)])
@pytest.mark.parametrize("text", ["Okay, dinner is ready.", "You can't do that.", "Sure is cold today."])
@sync
async def test_nothing_is_learned_without_a_plain_yes(house, name, voice, text):
    await house.say(ALEX, f"Meet {name}.")
    await house.say(voice, text)
    m = house.device._meeting
    assert m is None or (not m.agreed and not m.clips)


@pytest.mark.parametrize("text", ["Yes.", "Sure, go ahead.", "No problem.", "I don't mind.", "Why not?", "Okay.", YES, "Yeah, sure!", "Oh yes please.", "Yes, that's fine.",
                                  "You can.", "Yes, you can.", "Okay, you may learn my voice.", "It's okay with me.", "I'm okay with that.", "Yes, thank you.", "Go ahead, learn my voice.", "Of course you can."])
@sync
async def test_ways_to_say_yes(house, text):
    await house.say(ALEX, "Meet Sam.")
    assert "Thank you" in await house.say(SAM, text)


@pytest.mark.parametrize("text", ["Please don't learn my voice.", "No, I changed my mind.", "Stop learning my voice.", "I don't want this.", "Cancel.", "No thanks.",
                                  "I don't want you to learn my voice.", "Actually, never mind.", "Oh, forget it.", "I want to stop.", "Stop recording me.", "Can we stop?",
                                  "You can't use my voice.", "I don't want to do this anymore.", "Delete my voice.", "Let's stop now, please."])
@sync
async def test_a_yes_can_be_taken_back(house, text):
    before = saved(house)
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    await house.say(SAM, "A story.")
    assert "saved nothing" in await house.say(SAM, text)
    assert await house.say(SAM, "A story.", 60) == "from the core" and saved(house) == before


@pytest.mark.parametrize("text", ["No, I just stayed home.", "I don't listen to much music.", "We don't record the shows, we watch them live.",
                                  "My kids like it but I don't want it too loud.", "No, I stop by the shop most days.", "I changed my mind about college twice.", "We never cancel a trip."])
@sync
async def test_ordinary_answers_do_not_end_it(house, text):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    assert "stopped" not in await house.say(SAM, text) and len(house.device._meeting.clips) == 2


@sync
async def test_private_words_go_to_the_core_and_are_not_kept(house):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    assert await house.say(SAM, "Go off the record.") == "from the core" and len(house.device._meeting.clips) == 1


@sync
async def test_somebody_else_who_is_known_can_still_ask_for_things(house):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    assert await house.say(ALEX, "Turn off the oven.") == "from the core" and house.brain.people[-1] == "k-alex"
    await house.say(SAM, "A story.")
    assert len(house.device._meeting.clips) == 2


@pytest.fixture
def alone(tmp_path) -> House:
    store = ProfileStore()
    for name, k in (("alex", 0), ("kid", 6)):
        store.enroll(name, Role.ADULT, [np.eye(8)[k]])
    store.save(tmp_path / "voices.npz")
    return House(tmp_path / "voices.npz", still_learning=True)


@sync
async def test_a_voice_only_a_little_like_a_known_one_is_not_added_to_it(alone):
    weak = 0.8  # 0.24 like Alex, who is at 0 here
    before = saved(alone)
    assert await alone.device.pick(sound(weak)) == "k-someone"
    alone.device._meeting = None
    await alone.say(6, "Meet Alex.")
    replies = [await alone.say(weak, YES), *[await alone.say(weak, "A story.") for _ in range(5)]]
    assert any("enough like the Alex I know" in r for r in replies) and saved(alone) == before


@sync
async def test_who_is_only_believed_cannot_change_the_voices(alone):
    weak = 0.8
    before = saved(alone)
    await alone.say(weak, "Hi, it's Alex.")
    assert alone.brain.people[-1] == "k-alex"
    assert "not sure enough" in await alone.say(weak, "Learn my voice.")
    assert "didn't recognize" in await alone.say(weak, "Meet Sam.")
    alone.device._voices.store.enroll("sam", Role.ADULT, [np.eye(8)[4]])
    assert "Only an adult" in await alone.say(weak, "Forget Sam.")
    assert alone.device._meeting is None and alone.device._forgetting is None and saved(alone) == before


@sync
async def test_a_voice_gone_from_the_file_is_not_recognized_any_more(house):
    before = house.path.stat()
    with changing(house.path) as store:
        store.forget("alex")
    os.utime(house.path, ns=(before.st_atime_ns, before.st_mtime_ns))  # within one tick of a coarse clock
    assert await house.device.pick(sound(ALEX)) == "k-someone" and await house.device.pick(sound(KID)) == "k-kid"


@sync
async def test_a_session_goes_on_when_the_voices_change(learning):
    learning.device._still_learning = False
    learning.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.9))
    learning.device._voices.read()
    assert await learning.device.pick(sound(ALEX)) == "k-alex"
    with changing(learning.path) as store:
        store.enroll("sam", Role.ADULT, [np.eye(8)[SAM]])
    assert await learning.device.pick(sound(1.4, 0.8)) == "k-alex"


@sync
async def test_stop_ends_it(house):
    await house.say(ALEX, "Meet Sam.")
    house.device.window_closed("k-alex")
    assert await house.say(SAM, "Yes.") == "from the core"


@sync
async def test_the_question_does_not_swallow_other_talk(house):
    await house.say(ALEX, "Meet Sam.")
    assert await house.say(ALEX, "What time is it?") == "from the core"
    assert "please say" in await house.say(SAM, "Hello there.")
    dropped = await house.say(SAM, "Nice weather.")  # the third that is no answer: dropped with a notice
    assert dropped == "from the core"
    notice = house.device.take_notice("k-someone")
    assert "didn't get an answer" in notice and "saved nothing" in notice
    assert house.device.take_notice("k-someone") == ""
    assert await house.say(SAM, "Yes.") == "from the core"


@sync
async def test_two_devices_and_a_practice_that_comes_late_do_not_undo_a_forget(learning):
    await meet(learning, "Meet Sam.", SAM)
    other = learning.another()
    clips = [np.frombuffer(sound(SAM), "<i2") / 32768] * 3
    await learning.say(ALEX, "Forget Sam.")
    await learning.say(ALEX, "Yes.")
    assert learning.device._learn("sam", clips, practice=True) is None and other._learn("sam", clips, practice=True) is None
    assert set(ProfileStore.load(learning.path).roles) == {"alex", "kid"}
    names = [np.load(f, allow_pickle=False)["names"] for f in learning.path.parent.glob("*.npz*") if f.suffix != ".lock"]
    assert all("sam" not in n for n in names)  # no copy is left either


@sync
async def test_changes_from_two_devices_are_both_kept(house):
    from concurrent.futures import ThreadPoolExecutor
    devices = [house.another() for _ in range(4)]
    clips = {n: [np.frombuffer(sound(v), "<i2") / 32768] * 3 for n, v in (("sam", SAM), ("pat", PAT))}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: devices[i]._learn(("sam", "pat")[i % 2], clips[("sam", "pat")[i % 2]]), range(4)))
    store = ProfileStore.load(house.path)
    assert {n: len(p) for n, p in store._prints.items()} == {"alex": 1, "kid": 1, "sam": 2, "pat": 2}


@sync
async def test_without_still_learning_nothing_is_learned_from_talk(house):
    before = saved(house)
    for _ in range(5):
        assert await house.device.pick(sound(ALEX + 0.4), "A story.") == "k-alex"
    assert house.device._learning is None and not house.device._practice and saved(house) == before


@sync
async def test_with_it_a_known_voice_improves(learning):
    learning.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.4))
    learning.device._voices.read()
    odd = 0.4  # 0.55 like Alex
    for _ in range(3):
        assert await learning.device.pick(sound(odd), "A story.") == "k-alex"
    await learning.device._learning
    assert ProfileStore.load(learning.path).scores(embed(np.frombuffer(sound(odd), "<i2") / 32768))["alex"] > 0.99


def test_practice_never_pushes_out_what_was_learned_on_purpose(tmp_path):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(8)[0]])
    store.enroll("alex", Role.ADULT, [np.eye(8)[1]], add=True)
    for i in range(2, 8):
        store.enroll("alex", Role.ADULT, [np.eye(8)[i]], add=True, practice=True)
    store.save(tmp_path / "v.npz")
    again = ProfileStore.load(tmp_path / "v.npz")
    assert [round(again.scores(np.eye(8)[i])["alex"]) for i in range(8)] == [1, 1, 0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("damage", [lambda b: b[:200], lambda b: b"", lambda b: b"PK" + b[2:300]])
@sync
async def test_a_damaged_voice_file_keeps_the_voices_that_are_known(house, damage):
    house.path.write_bytes(damage(saved(house)))
    assert await house.device.pick(sound(ALEX)) == "k-alex"
    with pytest.raises((ValueError, KeyError)):
        ProfileStore.load(house.path)


@pytest.mark.parametrize("accounts, unknown", [({"alex": "k-a", "kid": "k-a"}, "k-x"), ({"alex": "k-a", "kid": "k-b"}, "k-a")])
def test_people_who_share_an_account_cannot_introduce(house, accounts, unknown):
    with pytest.raises(ValueError, match="account of their own"):
        Introductions(Brain(), embed, house.path, accounts, {}, unknown, lambda s, a: None)


@sync
async def test_a_teen_can_neither_introduce_nor_forget_and_stays_a_teen(house):
    await meet(house, "Meet Sam.", SAM)
    with changing(house.path) as store:
        store.roles["alex"] = Role.TEEN
    assert "an adult I know" in await house.say(ALEX, "Meet Pat.")
    assert "Only an adult" in await house.say(ALEX, "Forget Sam.")
    await house.say(ALEX, "Learn my voice.")
    for _ in range(4):
        await house.say(ALEX, "A story.")
    store = ProfileStore.load(house.path)
    assert len(store._prints["alex"]) == 2 and store.roles["alex"] is Role.TEEN


@sync
async def test_only_somebody_introduced_can_be_forgotten_by_voice(house):
    before = saved(house)
    assert await house.say(ALEX, "Forget Kid.") == "from the core" and await house.say(ALEX, "Yes.") == "from the core"
    assert saved(house) == before


@sync
async def test_the_adult_who_says_yes_for_a_child_is_not_learned_as_the_child(house):
    await house.say(ALEX, "Meet Kid.")
    await house.say(ALEX, "Yes.")
    for _ in range(3):
        await house.say(ALEX, "A story.")
    assert house.device._meeting.agreed and house.device._meeting.clips == []


@pytest.mark.parametrize("text", ["Yes.", "Yes, delete it.", "Delete it.", "Yes, delete Sam's voice.", "Yes, I'm sure.", "Yes please, delete her voice."])
@sync
async def test_ways_to_confirm_deleting(house, text):
    await meet(house, "Meet Sam.", SAM)
    await house.say(ALEX, "Forget Sam.")
    assert "no longer know" in await house.say(ALEX, text)


@pytest.fixture
def strict(house) -> House:  # short replies are carried over to who spoke last
    house.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.9))
    house.device._voices.read()
    return house


@pytest.mark.parametrize("voice", [ALEX, 1.3])
@sync
async def test_a_yes_too_short_to_tell_whose_it_is_deletes_nothing(strict, voice):
    await meet(strict, "Meet Sam.", SAM)
    before = saved(strict)
    await strict.say(ALEX, "Forget Sam.")
    assert "a little more" in await strict.say(voice, "Yes.", 0.8)
    assert saved(strict) == before
    assert "no longer know" in await strict.say(ALEX, "Yes, delete Sam's voice.", 2)


@sync
async def test_for_a_child_only_a_clear_yes_of_who_introduced_them_counts(strict):
    with changing(strict.path) as store:
        store.enroll("sam", Role.ADULT, [np.eye(8)[SAM]])
    await strict.say(ALEX, "Meet Kid.")
    await strict.say(SAM, "Sure.")
    assert not strict.device._meeting.agreed
    strict.device._meeting = None
    await strict.say(ALEX, "Meet Kid.")
    assert "a little more" in await strict.say(1.3, "Yes.", 0.8) and not strict.device._meeting.agreed
    await strict.say(ALEX, "Yes, you can learn Kid's voice.", 2)
    assert strict.device._meeting.agreed


@pytest.mark.parametrize("text", ["Privately, I've been ill lately.", "That's private.", "Keep private: I lost my job."])
@sync
async def test_every_word_for_private_counts(house, text):
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES)
    assert await house.say(SAM, text) == "from the core" and len(house.device._meeting.clips) == 1


@sync
async def test_what_is_off_the_record_is_not_practised_on(learning):
    learning.device._voices._make = lambda store, accounts: VoicePicker(embed, store, accounts, "k-someone", policy=Policy(threshold=0.4))
    learning.device._voices.read()
    for _ in range(4):
        assert await learning.device.pick(sound(1.4), "Off the record, a story.") == "k-alex"
    assert not learning.device._practice and learning.device._learning is None


@pytest.mark.parametrize("how", ["deleted", "nobody of this device"])
@sync
async def test_without_saved_voices_nobody_is_recognized(house, how):
    if how == "deleted":
        house.path.unlink()
    else:
        with changing(house.path) as store:
            store.enroll("other", Role.ADULT, [np.eye(8)[7]])
            store.forget("alex")
            store.forget("kid")
    assert await house.device.pick(sound(ALEX)) == "k-someone"
    with changing(house.path) as store:
        store.enroll("alex", Role.ADULT, [np.eye(8)[ALEX]])
    assert await house.device.pick(sound(ALEX)) == "k-alex"


@sync
async def test_a_believed_name_is_not_called_a_recognized_voice(learning):
    saved = ("alex", "kid")
    await learning.say(ODD_ALEX, "What time is it?")
    assert learning.device.known_by == KnownBy("none", "not_alike", "alex", saved)
    await learning.say(ODD_ALEX, "Hi, it's Alex.")
    assert learning.device.known_by == KnownBy("name", saved=saved)
    await learning.say(ALEX, "What time is it?")
    assert learning.device.known_by == KnownBy("voice", saved=saved)


@sync
async def test_without_saved_voices_nobody_can_be_recognized(house):
    house.path.unlink()
    await house.say(ALEX, "What time is it?")
    assert house.device.known_by == KnownBy("none", "nobody_saved")


@sync
async def test_voices_saved_during_a_turn_do_not_change_how_it_was_known(learning, monkeypatch):
    voices, real = learning.device._voices, learning.device._practise

    async def saved_meanwhile(*args, **kwargs):
        voices.read()
        return await real(*args, **kwargs)

    monkeypatch.setattr(learning.device, "_practise", saved_meanwhile)
    await learning.say(ALEX, "What time is it?")
    assert learning.device.known_by.how == "voice" and voices.certain


def how(device, value, *, certain=False):
    """The next turns are Alex's, known in this way."""
    voices = device._voices

    async def pick(pcm):
        voices.certain, voices.known_by = certain, KnownBy(value, saved=("alex", "kid"))
        return "k-alex"

    voices.pick = pick


@sync
async def test_only_what_is_recognized_for_certain_is_learned_from(learning):
    how(learning.device, "voice")
    await learning.say(ALEX, "What time is it?")
    assert not learning.device._practice
    how(learning.device, "voice", certain=True)
    await learning.say(ALEX, "What time is it?")
    assert learning.device._practice["alex"].marks


@sync
async def test_deferred_pick_skips_practice_learning(learning):
    assert await learning.device.pick(sound(ALEX, 1.5), text="stop", defer=True) == "k-alex"
    assert not learning.device._practice
    assert await learning.device.pick(sound(ALEX, 1.5), text="stop", defer=False) == "k-alex"
    assert learning.device._practice["alex"].marks


@sync
async def test_deferred_pick_discard_leaves_picker_buffers_pcm_and_session_untouched(house):
    await house.say(ALEX, "Meet Sam.")
    vp = house.device._voices._picker
    vp._last = ("alex", 10.0)
    vp._unclear = [(np.ones(16000, np.float32), 10.0)]
    prev_pcm = house.device._pcm
    prev_only_said = house.device._only_said
    stop_pcm = sound(NOBODY, 0.8)
    await house.device.pick(stop_pcm, text="stop", defer=True)
    assert house.device._pcm == prev_pcm
    assert vp._last == ("alex", 10.0)
    assert len(vp._unclear) == 1
    house.device.discard_pick()
    assert house.device._pcm == prev_pcm
    assert house.device._only_said is prev_only_said
    assert vp._last == ("alex", 10.0)
    assert len(vp._unclear) == 1
    # Committing a deferred pick during a meeting applies _pcm and ends the session.
    await house.device.pick(stop_pcm, text="stop", defer=True)
    house.device.commit_pick()
    assert house.device._pcm == stop_pcm
    assert vp._last is None and vp._unclear == []


def session(device, nearest=""):
    voices = device._voices

    async def pick(pcm):
        voices.certain, voices.known_by = False, KnownBy("session", nearest=nearest, saved=("alex", "kid"))
        return "k-alex"

    voices.pick = pick


@sync
async def test_a_session_turn_goes_on_is_not_learned_from_and_a_name_that_is_said_comes_first(learning):
    session(learning.device)
    assert await learning.say(NOBODY, "What time is it?") == "from the core" and learning.brain.people == ["k-alex"]
    assert learning.device.known_by.how == "session" and not learning.device._practice
    heard, real = [], learning.device._heard
    learning.device._heard = lambda name, *args: (heard.append(name), real(name, *args))
    for text in ("It's Alex.", "And another thing."):  # by the name, then by the voice that said it
        await learning.say(ODD_ALEX, text)
        assert learning.brain.people[-1] == "k-alex" and learning.device.known_by.how == "session"
    assert learning.device._practice["alex"].until and not heard
    await learning.say(KID, "It's Kid.", 1.2)
    assert learning.brain.people[-1] == "k-kid" and learning.device.known_by.how == "name" and heard == ["kid"]


@pytest.mark.parametrize("known", ["session", "session alex", "voice"])
@pytest.mark.parametrize("children", [(), ("sam",)])
@pytest.mark.parametrize("text, wanted", [("Meet Sam.", "Sam"), ("Meet Kid again.", "Kid"), ("Meet Sam again.", "Sam"), ("Meet Kid.", "Kid"), ("Meet Sam and Pat.", "Sam and Pat")])
@sync
async def test_an_introduction_needs_an_adult_recognized_by_that_very_turn(house, known, children, text, wanted):
    house.more = {"children": children}
    house.device, before = house.another(), saved(house)
    if known == "voice":
        how(house.device, "voice")  # together with what was said before
    else:
        session(house.device, known.partition(" ")[2])
    line = await house.say(ALEX, text, 1.2)
    assert house.device._meeting is None and saved(house) == before
    ask = f"I would like you to meet {wanted}."
    assert line.startswith("I need to hear a little more") and line.endswith(ask)
    how(house.device, "voice", certain=True)
    for said in (ask, text):
        house.device._meeting = None
        assert "Hi " in await house.say(ALEX, said, 3) and house.device._meeting is not None


@sync
async def test_an_unsure_session_turn_goes_on_as_that_person_and_cannot_ask_to_delete_a_voice(house):
    await meet(house, "Meet Sam.", SAM)
    session(house.device)
    assert await house.say(NOBODY, "It's Alex.", 1.2) == "from the core"  # who it is taken for anyway
    line = await house.say(NOBODY, "Forget Sam.", 1.2)
    assert "a little more" in line and house.device._forgetting is None
    session(house.device, "alex")  # sure enough to be asked back
    assert "I can't undo it" in await house.say(ALEX, "Forget Sam.", 1.2) and house.device._forgetting == ("sam", "alex")
    how(house.device, "voice", certain=True)
    house.device._forgetting = None
    assert "I can't undo it" in await house.say(ALEX, line.split("Please say: ")[1])


@sync
async def test_a_picker_that_introduces_says_whether_it_is_certain(learning):
    await learning.say(ALEX, "What time is it?")
    assert learning.device.certain
    await learning.say(ODD_ALEX, "Hm.", 1.2)
    assert learning.device.known_by.how == "session" and not learning.device.certain
    how(learning.device, "voice", certain=True)
    learning.device._only_said = True
    assert not learning.device.certain


@sync
async def test_a_voice_is_learned_again_only_when_it_is_recognized_by_itself(house):
    before = saved(house)
    for nearest in ("alex", ""):
        session(house.device, nearest)
        assert "a little more" in await house.say(ALEX, "Learn my voice.", 2) and house.device._meeting is None
    how(house.device, "voice")  # together with what was said before
    assert "a little more" in await house.say(ALEX, "Learn my voice.", 2) and house.device._meeting is None and saved(house) == before
    how(house.device, "voice", certain=True)
    assert "Gladly" in await house.say(ALEX, "Could you please learn my voice better now.", 3)


@sync
async def test_an_unsure_yes_to_deleting_a_voice_is_asked_for_again(house):
    await meet(house, "Meet Sam.", SAM)
    await house.say(ALEX, "Forget Sam.")
    assert "a little more" in await house.say(NOBODY, "Yes.", 1.2) and "sam" in ProfileStore.load(house.path).roles
    assert "no longer know" in await house.say(ALEX, "Yes, delete Sam's voice.")


@sync
async def test_somebody_elses_name_ends_the_session(learning):
    await learning.say(ALEX, "What time is it?")
    picker = learning.device._voices._picker
    assert picker._last[0] == "alex"
    picker._policy = Policy(threshold=0.99)
    picker._embed = lambda x: np.eye(8)[ALEX] * 0.5 + np.eye(8)[KID] * 0.8
    learning.device._embed = picker._embed
    await learning.say(KID, "It's Kid.", 1.2)
    assert learning.brain.people[-1] == "k-kid" and picker._last is None


@sync
async def test_a_new_person_is_not_taken_for_the_one_who_introduces_them(house):
    await house.say(ALEX, "Meet Sam.")
    assert await house.device.pick(sound(SAM, 0.6)) == "k-someone"
    assert "few questions" in await house.say(SAM, "Yes, you can learn my voice.", 1.2)


@sync
async def test_somebody_listed_as_a_child_cannot_introduce_even_when_learnt_as_an_adult(house):
    house.more = {"children": ("alex",)}
    house.device = house.another()
    await house.say(ALEX, "Meet Sam.", 3)
    assert house.device._meeting is None


# -- A: real evening (close voice, no silent end, status, listen longer, ask once) ------------------------------------

def _vec_embed(mapping: dict[int, np.ndarray]):
    def emb(x: np.ndarray) -> np.ndarray:
        idx = int(round(float(np.mean(x)) * 32768 / 3000))
        return mapping[idx]
    return emb


@sync
async def test_answers_matching_this_meeting_more_than_a_known_voice_never_reach_the_core(tmp_path):
    """Real evening: Theo sounds close to Kael (who is NOT there). The picker says Kael, yet Theo's answers match
    the meeting's earlier clips more than Kael and stay in the meeting. Kael really speaking still reaches the core."""
    kael_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theo_yes = np.array([0.30, 0.0, 0.954, 0.0, 0.0, 0.0, 0.0, 0.0])  # < OTHER_MAX (0.35) vs Kael so consent passes
    theo_ans = np.array([0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0])  # picker says Kael (0.60 > 0.4), closer to theo_yes (0.94)
    kael_real = np.array([0.99, 0.0, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0])  # closer to Kael (0.99) than theo_yes (0.43)
    emb = _vec_embed({0: kael_v, 1: alex_v, 2: theo_yes, 3: theo_ans, 4: kael_real})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v])
    store.enroll("alex", Role.ADULT, [alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    now = [0.0]

    def make_picker(s, acc):
        return VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4))

    intro = Introductions(brain, emb, path, {"kael": "k-kael", "alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
                          make_picker, clock=lambda: now[0])

    async def say(idx: int, text: str, seconds: float = 8.0) -> str:
        account = await intro.pick(sound(idx, seconds), text)
        return await intro.reply(text, [], Access(account))

    assert "Hi Theo" in await say(1, "Meet Theo.")
    assert "Thank you" in await say(2, YES, 4.0)
    # During an open introduction, 0.60 < KNOWN_WELL (0.65), so pick() itself lowers to unknown immediately.
    assert await intro.pick(sound(3, 8.0), "I went hiking.") == "k-someone"
    reply = await intro.reply("I went hiking.", [], Access("k-someone"))
    assert reply != "from the core"
    assert brain.asked == [] and brain.people == []
    # Kael really speaking and asking something of his own still reaches the core as Kael.
    assert await say(4, "Turn off the oven.", 4.0) == "from the core"
    assert brain.asked == ["Turn off the oven."] and brain.people == ["k-kael"]


@sync
async def test_expiry_during_quiet_and_status_questions(house):
    assert "haven't learned Sam's voice" in await house.say(ALEX, "Are you done with Sam's voice?")
    await house.say(ALEX, "Meet Sam.")
    assert "waiting for Sam" in await house.say(ALEX, "Are you done with Sam's voice?")
    await house.say(SAM, YES, 4.0)
    st = await house.say(SAM, "Are you done with Sam's voice?")
    assert "Still learning Sam's voice" in st and "26 more seconds" in st
    # Expiry during quiet (game_timeout) is spoken aloud immediately.
    house.now += EXPIRES_S + 1
    timeout_line = await house.device.game_timeout("k-someone")
    assert "ran out of time" in timeout_line and "saved nothing" in timeout_line
    assert "timed out" in await house.say(ALEX, "Are you done with Sam's voice?")
    # Next turn after quiet expiry does not repeat the notice.
    assert await house.say(ALEX, "What time is it?") == "from the core"


@sync
async def test_close_voices_offer_to_listen_longer_then_report_honestly(house, monkeypatch):
    calls = []

    def learn_stub(name, clips):
        calls.append(len(clips))
        if len(calls) < 3:
            return "kid"
        with changing(house.path) as store:
            store.enroll(name, Role.ADULT, [np.eye(8)[SAM]])
        house.device._voices.refresh()
        return None

    monkeypatch.setattr(house.device, "_learn", learn_stub)
    await house.say(ALEX, "Meet Sam.")
    await house.say(SAM, YES, 8.0)
    await house.say(SAM, "First answer.", 8.0)
    await house.say(SAM, "Second answer.", 8.0)
    # 4th clip hits 32s >= ENOUGH_S; first _learn returns "kid" -> offers to listen longer!
    r1 = await house.say(SAM, "Third answer.", 8.0)
    assert "sound a lot like Kid" in r1 and "listen a bit longer" in r1
    assert "close to Kid" in await house.say(SAM, "Are you done with Sam's voice?")
    r2 = await house.say(SAM, "Fourth answer.", 8.0)
    assert "Still a bit too close to Kid" in r2
    r3 = await house.say(SAM, "Fifth answer.", 8.0)
    assert "I know your voice now" in r3
    assert "finished learning Sam's voice" in await house.say(ALEX, "Are you done with Sam's voice?")


@sync
async def test_close_pair_warns_at_learn_time_and_asks_once_per_conversation(tmp_path):
    """When a newly learned voice is close to an existing one, learning warns aloud and the first unclear turn asks
    'Is this ... or ...?' at most once per conversation without saving anything or granting higher rights."""
    kael_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Theo's clips are mostly orthogonal to Kael (mean cosine only ~0.24 vs Kael, looks apart by means),
    # yet 1 in 4 clips (t_a) lands close enough to Kael that recognition mistakes it for Kael -> "close".
    t_a = np.array([0.85, 0.0, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0])
    t_b = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    in_between = np.array([0.80, 0.0, 0.60, 0.0, 0.0, 0.0, 0.0, 0.0])  # ~0.80 vs Kael, ~0.77 vs Theo -> between_two
    toggle = [0]

    def emb(x: np.ndarray) -> np.ndarray:
        idx = int(round(float(np.mean(x)) * 32768 / 3000))
        if idx == 2:
            toggle[0] += 1
            return t_a if toggle[0] % 4 == 1 else t_b
        return {0: kael_v, 1: alex_v, 3: in_between}[idx]

    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v])
    store.enroll("alex", Role.ADULT, [alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()

    def make_picker(s, acc):
        return VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05))

    intro = Introductions(brain, emb, path, {"kael": "k-kael", "alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
                          make_picker, clock=lambda: 0.0)

    async def say(idx: int, text: str, seconds: float = 8.0) -> tuple[str, str]:
        account = await intro.pick(sound(idx, seconds), text)
        return account, await intro.reply(text, [], Access(account))

    await say(1, "Meet Theo.")
    # Seed meeting directly with alternating t_a/t_b clips (simulating Theo agreeing and talking)
    intro._meeting.agreed = True
    clips = [np.frombuffer(sound(2, 10.0), "<i2") / 32768 for _ in range(4)]
    intro._meeting.clips = clips
    intro._meeting.marks = [t_b]
    intro._meeting.turns = 4
    _, learned = await say(2, "Skip.", 2.0)
    assert "I know your voice now" in learned
    assert "sound a lot alike" in learned and "Kael" in learned and "I'll ask who it is" in learned
    # First unclear turn between Theo and Kael asks once and does NOT hit the core.
    acc1, q = await say(3, "Remember my tea preference.", 4.0)
    assert acc1 == "k-someone"
    assert q in ("Is this Kael or Theo?", "Is this Theo or Kael?")
    assert brain.asked == []
    # Answering holds for this conversation as something they said — still restricted (k-someone)!
    acc2, ans = await say(3, "Theo.", 2.0)
    assert acc2 == "k-someone" and "Got it, Theo" in ans
    acc3, who = await say(3, "Who am I?", 2.0)
    assert acc3 == "k-someone" and "You told me you're Theo" in who and "both may do" in who
    # Second turn where a name matters does NOT ask again in the same conversation.
    acc4, r4 = await say(3, "What are my reminders?", 2.0)
    assert acc4 == "k-someone" and r4 == "from the core"
    # New conversation clears the once-per-conversation flag.
    intro.window_closed("k-someone")
    acc5, q2 = await say(3, "Who am I?", 2.0)
    assert acc5 == "k-someone" and q2 in ("Is this Kael or Theo?", "Is this Theo or Kael?")


@sync
async def test_still_learning_claimed_name_never_skips_close_pair_double_margin(tmp_path):
    """P1-2(a): inside a close pair, claiming the adult's name 0.06 nearer never grants adult rights or learns."""
    parent = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    kid_near = np.array([0.75, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    kid_far = np.array([0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Leads parent by ~0.06-0.08 (> margin 0.05, < 2*margin 0.10).
    mid = np.array([0.80, 0.59, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emb = _vec_embed({0: parent, 1: kid_near, 2: mid})
    store = ProfileStore()
    store.enroll("mom", Role.ADULT, [parent, parent])
    store.enroll("junior", Role.CHILD, [kid_near, kid_far, kid_far])
    path = tmp_path / "voices.npz"
    store.save(path)

    def make_picker(s, acc):
        return VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05))

    intro = Introductions(Brain(), emb, path, {"mom": "k-mom", "junior": "k-junior"}, {}, "k-someone",
                          make_picker, children=("junior",), still_learning=True, clock=lambda: 0.0)
    acc = await intro.pick(sound(2, 4.0), "It's Mom.")
    assert acc == "k-someone"
    assert intro.known_by.why == "between_two" and set(intro.known_by.between) == {"junior", "mom"}
    assert "mom" not in intro._practice


@sync
async def test_meeting_near_tie_stays_in_meeting_or_strips_rights_and_account(tmp_path):
    """P2-3: a near-tie with a known look-alike never reaches the core as that known person."""
    kael_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theo_yes = np.array([0.30, 0.0, 0.954, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Nearly ties: vs kael_v = 0.72, vs theo_yes = 0.694 (difference 0.026 < margin 0.05).
    # Construct unit vector with kael ~ 0.72 and theo_yes ~ 0.694:
    tie = np.array([0.72, 0.0, 0.50, 0.48, 0.0, 0.0, 0.0, 0.0])
    tie = tie / np.linalg.norm(tie)
    emb = _vec_embed({0: kael_v, 1: alex_v, 2: theo_yes, 3: tie})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v])
    store.enroll("alex", Role.ADULT, [alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()

    def make_picker(s, acc):
        return VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05))

    intro = Introductions(brain, emb, path, {"kael": "k-kael", "alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
                          make_picker, clock=lambda: 0.0)
    await intro.pick(sound(1, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-alex"))
    await intro.pick(sound(2, 4.0), YES)
    await intro.reply(YES, [], Access("k-someone"))
    # Open question: tie belongs to the meeting and never reaches the core.
    await intro.pick(sound(3, 4.0), "I went to the park.")
    out = await intro.reply("I went to the park.", [], Access("k-kael"))
    assert "I couldn't tell you and Kael apart just then. Theo, please tell me again:" in out and brain.asked == []
    # Private phrase below KNOWN_WELL (0.55 < 0.65) gets nobody's account and unknown rights (simple P1 rule).
    from onmysayso_voice.speakerid.access import ALL, PROFILES, DeviceProfile, TurnAccess
    low_tie = np.array([0.55, 0.0, 0.50, 0.668, 0.0, 0.0, 0.0, 0.0])
    low_tie = low_tie / np.linalg.norm(low_tie)
    emb_low = _vec_embed({0: kael_v, 1: alex_v, 2: theo_yes, 3: low_tie})
    intro._embed = emb_low
    intro._voices._picker._embed = emb_low
    picked = await intro.pick(sound(3, 4.0), "Off the record, remember this.")
    assert picked == "k-someone"
    await intro.reply("Off the record, remember this.", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-kael"))
    assert brain.people == ["k-someone"]
    assert brain.access[-1].profile == "unknown"
    assert brain.access[-1].caps == PROFILES["unknown"]


@sync
async def test_notice_is_spoken_as_own_utterance_with_streaming_budget_and_ignored_turns(tmp_path):
    """P2-4: notice never breaks first-sentence streaming, word limit, or ignored turns."""
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(8)[ALEX]])
    path = tmp_path / "voices.npz"
    store.save(path)
    now = [0.0]

    class StreamBrain:
        accepts_stream = True

        def __init__(self):
            self.ignored = False
            self.calls = 0

        async def reply(self, text, history, access, on_delta=None, **kw):
            self.calls += 1
            if text == "background chatter":
                self.ignored = True
                return ""
            ans = "First sentence here. " + " ".join(["extra"] * 40) + "."
            if on_delta is not None:
                on_delta("First sentence here. ")
                on_delta(" ".join(["extra"] * 40) + ".")
            return ans

        def take_ignored(self, identity):
            v, self.ignored = self.ignored, False
            return v

    emb = _vec_embed({0: np.eye(8)[ALEX], 1: np.eye(8)[SAM]})
    intro = Introductions(StreamBrain(), emb, path, {"alex": "k-alex"}, {"sam": "k-sam"}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4)),
                          clock=lambda: now[0])
    # Start and expire a meeting so _pending_notice is set.
    await intro.pick(sound(0, 4.0), "Meet Sam.")
    await intro.reply("Meet Sam.", [], Access("k-alex"))
    now[0] += EXPIRES_S + 1
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("background chatter", "tell me"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=intro,
                     reply_target_words=10, stream_first_sentence=True)
    from onmysayso_voice.speakerid.policy import Tier
    core._speakers = {"k-alex": Speaker("k-alex", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}
    # 1. Ignored turn does not speak or consume the notice.
    await core._turn(t, Speaker("k-alex", Tier.ADULT), sound(0, 4.0), text="background chatter")
    assert tts.said == [] and intro._pending_notice is not None
    # 2. Next real streamed turn finishes without doubling, keeps word budget, and speaks notice separately.
    await core._turn(t, Speaker("k-alex", Tier.ADULT), sound(0, 4.0), text="tell me")
    assert intro._pending_notice is None
    assert sum("First sentence here." in s for s in tts.said) == 1
    assert any("ran out of time" in s for s in tts.said)
    total_reply_words = sum(len(s.split()) for s in tts.said if "ran out of time" not in s)
    assert total_reply_words < 30  # word budget was NOT disabled by the notice


@sync
async def test_status_checks_saved_voices_first_and_error_after_save_is_honest(house, monkeypatch):
    """P2-5: saved voices take precedence over stale failure notes, and post-save errors never say nothing was saved."""
    house.device._outcomes["sam"] = "No, learning Sam's voice timed out before we finished, so I saved nothing."
    # External save lands in the file.
    with changing(house.path) as store:
        store.enroll("sam", Role.ADULT, [np.eye(8)[SAM]])
    assert "Yes, I already know Sam's voice" in await house.say(ALEX, "Did you learn Sam's voice?")
    # Error AFTER store.save() succeeds must not claim "Nothing was saved".
    orig_refresh = house.device._voices.refresh

    def boom_once():
        if house.device._saved_during_turn:
            raise RuntimeError("disk glitch after save")
        orig_refresh()

    house.device._voices.refresh()
    await house.say(ALEX, "Forget Sam.")
    await house.say(ALEX, "Yes, delete Sam's voice.")
    await house.say(ALEX, "Meet Sam.")
    house.device._meeting.agreed = True
    house.device._meeting.clips = [np.frombuffer(sound(SAM, 8.0), "<i2") / 32768 for _ in range(4)]
    house.device._meeting.marks = [np.eye(8)[SAM]]
    house.device._meeting.turns = 4
    monkeypatch.setattr(house.device._voices, "refresh", boom_once)
    reply = await house.say(SAM, "Skip.", 2.0)
    low = reply.lower()
    assert "voice was saved" in low and "nothing was saved" not in low and "saved nothing" not in low


@sync
async def test_pair_question_keeps_request_skips_nameless_turns_and_resets_properly(tmp_path):
    """P2-6 & P2-7: keeps pending request, skips nameless turns, expires after 30s, resets on stop/keep_s/known voice."""
    kael_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theo_v = np.array([0.85, 0.0, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0])
    in_between = np.array([0.96, 0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0])  # kael=0.96, theo=0.964 -> gap 0.004 (< 0.05)
    emb = _vec_embed({0: kael_v, 1: alex_v, 2: theo_v, 3: in_between})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    store.enroll("theo", Role.CHILD, [theo_v, theo_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    now = [0.0]

    def make_picker(s, acc):
        return VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05), keep_s=180.0, clock=lambda: now[0])

    intro = Introductions(brain, emb, path, {"kael": "k-kael", "alex": "k-alex", "theo": "k-theo"}, {}, "k-someone",
                          make_picker, children=("theo",), clock=lambda: now[0])
    intro._newly_close.add("theo")

    async def say(idx: int, text: str) -> str:
        from onmysayso_voice.speakerid.access import ALL, DeviceProfile, TurnAccess
        acc = await intro.pick(sound(idx, 4.0), text)
        return await intro.reply(text, [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", acc))

    # Nameless turns are NOT asked about even for newly close voices.
    assert await say(3, "Turn off the oven.") == "from the core"
    assert await say(3, "What time is it?") == "from the core"
    # Name-requiring request asks once, keeps the request, and carries it out after the answer with lower rights.
    assert "Is this Kael or Theo?" == await say(3, "Remember my tea preference.")
    ans = await say(3, "Theo.")
    assert "Got it, Theo." in ans and "from the core" in ans
    assert brain.asked[-1] == "Remember my tea preference." and brain.people[-1] == "k-someone"
    # A clearly known person speaking (Alex) resets once-per-conversation.
    await say(1, "Hello.")
    assert "Is this Kael or Theo?" == await say(3, "What are my reminders?")
    # Unanswered question expires after 30 s.
    now[0] += CONFIRM_S + 1
    assert await say(3, "Theo.") == "from the core"
    # After keep_s, once-per-conversation resets too.
    now[0] += 181.0
    assert "Is this Kael or Theo?" == await say(3, "Who am I?")


@sync
async def test_game_timeout_at_8s_steps_reaches_expiry_notice(house):
    """P3: calling game_timeout every 8 s really reaches the expiry notice after EXPIRES_S."""
    await house.say(ALEX, "Meet Sam.")
    spoken = []
    for _ in range(int(EXPIRES_S // 8) + 2):
        house.now += 8.0
        line = await house.device.game_timeout("k-someone")
        if line:
            spoken.append(line)
        elif not house.device.waiting_quietly("k-someone"):
            break
    assert any("I'll wait." in s for s in spoken)
    assert any("ran out of time" in s and "saved nothing" in s for s in spoken)
    assert house.device._meeting is None


@sync
async def test_learn_checks_both_directions_and_warning_names_all_device_lookalikes(tmp_path):
    """P3: _learn rejects reverse collisions, and warning names every close look-alike on this device."""
    from onmysayso_voice.speakerid.policy import _unit

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_v = _unit(np.array([0.85, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    other_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_a = _unit(np.array([0.92, 0.25, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_b = _unit(np.array([0.20, 0.20, 0.96, 0.0, 0.0, 0.0, 0.0, 0.0]))
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    store.enroll("stranger", Role.ADULT, [other_v, other_v])  # NOT on this device
    path = tmp_path / "voices.npz"
    store.save(path)
    toggle = [0]

    def emb(x: np.ndarray) -> np.ndarray:
        toggle[0] += 1
        return theo_a if toggle[0] % 4 == 1 else theo_b

    intro = Introductions(Brain(), emb, path, {"kael": "k-kael", "alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          clock=lambda: 0.0)
    # Reverse collision: even with self-consistency >= 0.7, known voice kael matches new_print closely.
    # Direct unit test of warning naming both device look-alikes (and omitting 'stranger').
    store.enroll("theo", Role.ADULT, [theo_a, theo_b, theo_b, theo_b])
    store.save(path)
    intro._voices.refresh()
    # Trigger warning path via _gather with _learn returning None.
    from onmysayso_voice.speakerid.introduce import _Meeting
    intro._meeting = _Meeting("theo", "alex", [], agreed=True, clips=[np.frombuffer(sound(0, 8.0), "<i2") / 32768] * 4,
                              marks=[theo_b], turns=4)
    intro._learn = lambda name, clips, practice=False: None
    res = await intro._gather(intro._meeting, "Skip.", "theo", np.frombuffer(sound(0, 2.0), "<i2") / 32768, theo_b,
                              intro._voices.store.scores(theo_b))
    assert "Alex" in res and "Kael" in res and "Stranger" not in res
    # Reverse-direction check in _learn: forward gap is 0.15 (>= APART_MIN 0.10), while known voice's own LOO (0.28)
    # minus cross against the new voice (0.68) is -0.40 (< APART_MIN).
    store2 = ProfileStore()
    loose_a = _unit(np.array([0.80, 0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    loose_b = _unit(np.array([0.80, -0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    store2.enroll("kael", Role.ADULT, [loose_a, loose_b])  # print=[1,0,...], own LOO=0.28
    path2 = tmp_path / "voices2.npz"
    store2.save(path2)
    new_v = _unit(np.array([0.85, 0.0, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0]))  # own=1.0, vs kael=0.85 (fwd gap=0.15); rev gap=-0.40
    intro2 = Introductions(Brain(), lambda x: new_v, path2, {"kael": "k-kael"}, {"theo": "k-theo"}, "k-someone",
                           lambda s, acc: VoicePicker(lambda x: new_v, s, acc, "k-someone", policy=Policy(threshold=0.4)),
                           clock=lambda: 0.0)
    assert intro2._learn("theo", [np.frombuffer(sound(1, 6.0), "<i2") / 32768]) == "kael"


@sync
async def test_three_alike_voices_ask_all_three_and_carry_out_request(tmp_path):
    """P3: three alike voices get a question listing all three and carry out the request with lowest rights."""
    v1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v2 = np.array([0.98, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v3 = np.array([0.98, -0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mid = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [v1])
    store.enroll("kael", Role.ADULT, [v2])
    store.enroll("theo", Role.CHILD, [v3])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(brain, emb, path, {"alex": "k-alex", "kael": "k-kael", "theo": "k-theo"}, {}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          children=("theo",), clock=lambda: 0.0)
    await intro.pick(sound(0, 4.0), "What are my reminders?")
    q = await intro.reply("What are my reminders?", [], Access("k-someone"))
    assert q == "Is this Alex, Kael or Theo?"
    await intro.pick(sound(0, 4.0), "Kael.")
    ans = await intro.reply("Kael.", [], Access("k-someone"))
    assert "Got it, Kael." in ans and "from the core" in ans
    assert brain.asked == ["What are my reminders?"] and brain.people == ["k-someone"]


@sync
async def test_pair_streaming_speaks_kept_answer_once_without_stale_callbacks(tmp_path):
    """P2-1: first-sentence streaming must not speak the kept answer twice or leave _EarlyReply tasks running."""
    import asyncio
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    mom_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    jr_v = np.array([0.85, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mid = np.array([0.96, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("mom", Role.ADULT, [mom_v, mom_v])
    store.enroll("junior", Role.CHILD, [jr_v, jr_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    class StreamBrain:
        accepts_stream = True
        accepts_interim = True

        def __init__(self):
            self.calls = []
            self.got_callbacks = []
            self.accesses = []

        async def reply(self, text, history, access, on_delta=None, on_interim=None, **kw):
            self.calls.append(text)
            self.got_callbacks.append((on_delta is not None, on_interim is not None))
            self.accesses.append(access)
            if on_interim is not None:
                on_interim("Checking...")
            ans = "Your pills are at nine. The other ones are at ten."
            if on_delta is not None:
                on_delta("Your pills are at nine. ")
                on_delta("The other ones are at ten.")
            return ans

    brain = StreamBrain()
    intro = Introductions(brain, emb, path, {"mom": "k-mom", "junior": "k-junior"}, {}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          children=("junior",), clock=lambda: 0.0)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber(), synthesizer=tts, brain=intro,
                     guard_s=0, game_timeout_s=0, person_picker=intro, stream_first_sentence=True)
    core._speakers = {"k-mom": Speaker("k-mom", Tier.ADULT), "k-junior": Speaker("k-junior", Tier.RESTRICTED),
                      "k-someone": Speaker("k-someone", Tier.RESTRICTED)}
    await core._turn(t, Speaker("k-someone", Tier.RESTRICTED), sound(0, 4.0), text="Remember my pills at nine.")
    assert tts.said == ["Is this Junior or Mom?"]
    await core._turn(t, Speaker("k-someone", Tier.RESTRICTED), sound(0, 4.0), text="Mom.")
    await asyncio.sleep(0)
    assert brain.calls == ["Remember my pills at nine."]
    assert brain.got_callbacks == [(False, False)]
    assert sum("Your pills are at nine." in s for s in tts.said) == 1
    assert any("Got it, Mom." in s and "Your pills are at nine." in s for s in tts.said)
    assert not any("Checking..." in s for s in tts.said)


@sync
async def test_pair_clear_answer_carries_out_with_lowest_rights_and_third_person_clears(tmp_path):
    """P2-2 + P3 + test gap: clear voice from pair answers 'Mom.' / 'It is me, Mom.' with lowest rights; third person clears."""
    from onmysayso_voice.speakerid.access import ALL, PROFILES, DeviceProfile, TurnAccess

    mom_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    jr_v = np.array([0.85, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mid = np.array([0.96, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    emb = _vec_embed({0: mid, 1: mom_v, 2: alex_v})
    store = ProfileStore()
    store.enroll("mom", Role.ADULT, [mom_v, mom_v])
    store.enroll("junior", Role.CHILD, [jr_v, jr_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    class CaptureBrain:
        def __init__(self):
            self.calls = []

        async def reply(self, text, history, access, **kw):
            self.calls.append((text, access))
            return "Saved."

    brain = CaptureBrain()
    intro = Introductions(brain, emb, path, {"mom": "k-mom", "junior": "k-junior", "alex": "k-alex"}, {}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          children=("junior",), clock=lambda: 0.0)

    def high_access(person: str) -> TurnAccess:
        return TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", person)

    # 1. Clear Mom answering "Mom." carries out request with LOWEST rights (even when unknown_ceiling=adult).
    acc = await intro.pick(sound(0, 4.0), "Remember my pills at nine.")
    assert await intro.reply("Remember my pills at nine.", [], high_access(acc)) == "Is this Junior or Mom?"
    acc2 = await intro.pick(sound(1, 4.0), "Mom.")
    assert acc2 == "k-mom"  # clearly recognized as Mom
    out = await intro.reply("Mom.", [], high_access(acc2))
    assert out == "Got it, Mom. Saved."
    text, got = brain.calls[-1]
    assert text == "Remember my pills at nine."
    assert got.person == "k-someone" and got.profile == "unknown" and got.basis == "voice_lower"
    assert got.caps == PROFILES["unknown"]

    # 2. "It is me, Mom." also answers the question and keeps lowest rights (even if asker had k-mom access).
    await intro.pick(sound(2, 4.0), "Hello.")  # third person resets once-per-conversation
    await intro.pick(sound(0, 4.0), "What are my reminders?")
    assert await intro.reply("What are my reminders?", [], high_access("k-mom")) == "Is this Junior or Mom?"
    await intro.pick(sound(1, 4.0), "It is me, Mom.")
    out2 = await intro.reply("It is me, Mom.", [], high_access("k-mom"))
    assert out2 == "Got it, Mom. Saved."
    text2, got2 = brain.calls[-1]
    assert text2 == "What are my reminders?"
    assert got2.person == "k-someone" and got2.profile == "unknown" and got2.caps == PROFILES["unknown"]

    # 3. A clearly known third person (Alex) saying "Mom." clears the request and does NOT carry it out.
    await intro.pick(sound(2, 4.0), "Hello.")  # third person resets once-per-conversation
    calls_before = len(brain.calls)
    await intro.pick(sound(0, 4.0), "Remember my tea.")
    assert await intro.reply("Remember my tea.", [], high_access("k-someone")) == "Is this Junior or Mom?"
    await intro.pick(sound(2, 4.0), "Mom.")
    out3 = await intro.reply("Mom.", [], high_access("k-alex"))
    assert out3 == "Saved."
    assert len(brain.calls) == calls_before + 1
    assert brain.calls[-1][0] == "Mom."

    # 4. A clear pair member saying something unrelated clears the pair state and goes to core.
    await intro.pick(sound(2, 4.0), "Hello.")  # third person resets once-per-conversation
    await intro.pick(sound(0, 4.0), "Remember my hat.")
    assert await intro.reply("Remember my hat.", [], high_access("k-someone")) == "Is this Junior or Mom?"
    await intro.pick(sound(1, 4.0), "Turn off the oven.")
    out4 = await intro.reply("Turn off the oven.", [], high_access("k-mom"))
    assert out4 == "Saved." and brain.calls[-1][0] == "Turn off the oven."
    assert intro._asked_pair is None


@sync
async def test_meeting_ties_count_toward_most_turns(tmp_path):
    """P3: repeated near-ties during _gather use up turns and end cleanly at MOST_TURNS."""
    from onmysayso_voice.speakerid.introduce import MOST_TURNS
    kael_v = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    alex_v = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theo_v = np.array([0.92, 0.0, 0.39, 0.0, 0.0, 0.0, 0.0, 0.0])
    tie_v = np.array([0.983, 0.0, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0])  # kael=0.983, theo=0.975 -> near tie (< margin), closer to kael
    emb = _vec_embed({0: alex_v, 1: kael_v, 2: theo_v, 3: tie_v})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    intro = Introductions(Brain(), emb, path, {"kael": "k-kael", "alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          clock=lambda: 0.0)
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-alex"))
    assert intro._meeting is not None
    intro._meeting.agreed = True
    intro._meeting.marks = [theo_v]
    intro._meeting.ask = "What did you do today?"
    replies = []
    for _ in range(MOST_TURNS + 2):
        await intro.pick(sound(3, 4.0), "I went to the park.")
        replies.append(await intro.reply("I went to the park.", [], Access("k-kael")))
        if intro._meeting is None:
            break
    assert intro._meeting is None
    assert "saved nothing" in replies[-1].lower()
    assert len(replies) == MOST_TURNS


@sync
async def test_learn_rejects_pair_that_collisions_for_calls_indistinguishable(tmp_path):
    """P3: _learn rejects a candidate whose clip confusion >= 50% even when mean gap >= APART_MIN."""
    from onmysayso_voice.speakerid.policy import _unit

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # 4 close + 2 far clips: forward mean gap=0.102 (>= APART_MIN 0.10) and reverse gap=0.284 (>= 0.10),
    # yet 4/6 = 66.7% of clips are confused (>= 50%), so collisions_for marks it "indistinguishable".
    close_a = _unit(np.array([0.80, 0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    far_b = _unit(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    seq = [close_a, close_a, close_a, close_a, far_b, far_b]
    idx = [0]

    def emb(x):
        v = seq[idx[0] % len(seq)]
        idx[0] += 1
        return v

    intro = Introductions(Brain(), emb, path, {"kael": "k-kael"}, {"theo": "k-theo"}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          clock=lambda: 0.0)
    # Verify our constructed fixture really has collisions_for == indistinguishable AND check _learn rejects it.
    from onmysayso_voice.speakerid.policy import collisions_for
    probe = ProfileStore()
    probe.enroll("kael", Role.ADULT, [kael_v, kael_v])
    probe.enroll("theo", Role.ADULT, seq)
    cols = collisions_for(probe, "theo", Policy(threshold=0.4, margin=0.05))
    assert cols and cols[0].kind == "indistinguishable"
    assert cols[0].min_gap >= 0.10  # proves the old gap-only check missed it
    res = intro._learn("theo", [np.frombuffer(sound(1, 18.0), "<i2") / 32768])
    assert res == "kael"
    reloaded = ProfileStore.load(path)
    assert "theo" not in reloaded.roles


@sync
async def test_status_after_voice_deleted_on_another_satellite(house):
    """P3: if another satellite deletes a voice, status must not repeat the stale 'Yes, I finished learning' note."""
    with changing(house.path) as store:
        store.enroll("sam", Role.ADULT, [np.eye(8)[SAM]])
    house.device._voices.refresh()
    house.device._outcomes["sam"] = "Yes, I finished learning Sam's voice."
    with changing(house.path) as store:
        store.forget("sam")
    reply = await house.say(ALEX, "Did you learn Sam's voice?")
    assert not reply.startswith("Yes,")
    assert "finished learning" not in reply.lower()
    assert "haven't learned" in reply.lower()


@sync
async def test_practise_does_not_believe_followup_inside_close_pair(tmp_path):
    """Test gap: _practise must refuse a follow-up match inside 2 * margin of a close pair."""
    from onmysayso_voice.speakerid.policy import _unit
    mom_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    mom_close = _unit(np.array([0.94, 0.3412, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    jr_v = _unit(np.array([0.85, 0.5268, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Leads junior by ~0.090 (>= AHEAD_MIN 0.05, < 2*margin = 0.10), so ONLY unclear_pair rejects it.
    near_mom = _unit(np.array([0.9923, 0.1239, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: near_mom})
    store = ProfileStore()
    store.enroll("mom", Role.ADULT, [mom_v, mom_v, mom_v, mom_v, mom_close])
    store.enroll("junior", Role.CHILD, [jr_v, jr_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    intro = Introductions(Brain(), emb, path, {"mom": "k-mom", "junior": "k-junior"}, {}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
                          children=("junior",), still_learning=True, clock=lambda: 0.0)
    from onmysayso_voice.speakerid.introduce import _Practice
    intro._practice["mom"] = _Practice(marks=[mom_v], until=600.0)
    # Call _practise directly with voice=None (as when known_by.why == "not_alike").
    assert await intro._practise(np.frombuffer(sound(0, 2.0), "<i2") / 32768, None, keep=False) is None


@sync
async def test_close_pair_session_and_non_name_turn_never_use_private_identity(tmp_path):
    """Critical: a close-pair turn (even outside _NAME_MATTERS or with why != between_two) never reaches core with private identity."""
    from onmysayso_voice.speakerid.access import ALL, PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import _unit

    parent = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kid_near = _unit(np.array([0.75, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kid_far = _unit(np.array([0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0]))
    low = _unit(np.array([0.35, 0.214, 0.0, 0.912, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: parent, 1: low})
    store = ProfileStore()
    store.enroll("parent", Role.ADULT, [parent, parent])
    store.enroll("junior", Role.CHILD, [kid_near, kid_far, kid_far])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(
        brain, emb, path, {"parent": "k-parent", "junior": "k-junior"}, {}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=("junior",), clock=lambda: 0.0,
    )
    # Open parent's session, then speak an ambiguous turn whose wording is outside _NAME_MATTERS.
    assert await intro.pick(sound(0, 4.0), "Hello") == "k-parent"
    acc = await intro.pick(sound(1, 4.0), "Tell me about my trip last summer.")
    assert acc == "k-someone"
    assert intro.known_by.why == "between_two" and set(intro.known_by.between) == {"junior", "parent"}
    await intro.reply("Tell me about my trip last summer.", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-parent"))
    assert brain.people[-1] == "k-someone"
    assert brain.access[-1].profile == "unknown"
    assert brain.access[-1].caps == PROFILES["unknown"]
    # Also when a custom picker passes KnownBy("session", between=("parent", "junior")) directly:
    intro._voices.known_by = KnownBy("session", "", "", ("junior", "parent"), between=("junior", "parent"))
    reply = await intro.reply("What are my reminders?", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-parent"))
    assert reply == "Is this Junior or Parent?"
    # And for wording outside _NAME_MATTERS with why="session" + between=("junior", "parent"):
    intro._asked_pair = None
    intro._asked_request = None
    intro._pair_asked_once.clear()
    await intro.reply("Tell me about my trip last summer.", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-parent"))
    assert brain.people[-1] == "k-someone"
    assert brain.access[-1].profile == "unknown"
    assert brain.access[-1].caps == PROFILES["unknown"]


@sync
async def test_concurrent_learn_rechecks_collisions_under_file_lock(tmp_path, monkeypatch):
    """High: if another process enrolls a colliding voice before the lock is acquired, _learn rejects the second save."""
    import onmysayso_voice.speakerid.introduce as intro_mod
    from onmysayso_voice.speakerid.policy import _unit

    host_v = _unit(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    a_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    b_v = _unit(np.array([0.99, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    path = tmp_path / "voices.npz"
    base = ProfileStore()
    base.enroll("host", Role.ADULT, [host_v, host_v])
    base.save(path)
    emb = _vec_embed({0: a_v})
    intro = Introductions(
        Brain(), emb, path, {"host": "k-host"}, {"maya": "k-maya", "ida": "k-ida"}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    orig_collisions = intro_mod.collisions_for
    raced = [False]

    def race_once(store, name, policy, **kw):
        res = orig_collisions(store, name, policy, **kw)
        if not raced[0] and name == "maya":
            raced[0] = True
            with changing(path) as s:
                s.enroll("ida", Role.ADULT, [b_v, b_v, b_v, b_v])
        return res

    monkeypatch.setattr(intro_mod, "collisions_for", race_once)
    clips = [np.full(64000, 1000.0 / 32768.0)] * 4
    assert intro._learn("maya", clips) == "ida"
    saved = ProfileStore.load(path)
    assert "ida" in saved.roles and "maya" not in saved.roles


@sync
async def test_newcomer_matching_known_voice_above_margin_still_gets_unknown_access(tmp_path):
    """High: during an introduction, a turn that scores > margin above the sample for a known voice yet >= SAME_VOICE_MIN
    against the sample must NOT run with the known person's rights or private memory (open or private)."""
    from onmysayso_voice.speakerid.access import ALL, PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import _unit

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_yes = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Scores 0.55 vs kael (> 0.40) and 0.38 vs theo_yes (>= 0.25, gap 0.17 > margin 0.05).
    mix = _unit(np.array([0.55, 0.38, 0.74, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: theo_yes, 2: mix})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(
        brain, emb, path, {"kael": "k-kael"}, {"theo": "k-theo"}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-kael"))
    await intro.pick(sound(1, 4.0), YES)
    await intro.reply(YES, [], TurnAccess("unknown", PROFILES["unknown"], DeviceProfile.SHARED, "voice_lower", "k-someone"))
    for line in ("Read my private notes.", "Off the record, read my private notes."):
        acc = await intro.pick(sound(2, 4.0), line)
        await intro.reply(line, [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", acc))
        assert brain.people[-1] == "k-someone"
        assert brain.access[-1].profile == "unknown"
        assert brain.access[-1].caps == PROFILES["unknown"]


@sync
async def test_status_answer_denies_guest_and_child_asking_about_others(house):
    """Medium: guests and children cannot learn another person's enrollment status or look-alike details."""
    await house.say(ALEX, "Meet Sam.")
    # Guest (unknown voice) asking about Sam must not learn meeting status.
    guest_reply = await house.say(NOBODY, "Did you learn Sam's voice?")
    assert "only an adult" in guest_reply.lower()
    assert "waiting" not in guest_reply.lower() and "learning" not in guest_reply.lower()
    # Child asking about Sam or Alex must not learn enrollment status.
    kid_reply = await house.say(KID, "Did you learn Alex's voice?")
    assert "only an adult" in kid_reply.lower()
    assert "already know" not in kid_reply.lower()


@sync
async def test_pair_answer_keeps_pending_request_across_interjection_and_cancels_cleanly(tmp_path):
    """Medium: non-answer interjection keeps pending request; explicit cancel clears it and allows asking again."""
    from onmysayso_voice.speakerid.access import ALL, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import _unit

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_v = _unit(np.array([0.85, 0.527, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    in_between = _unit(np.array([0.96, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael_v, 1: theo_v, 2: in_between})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("theo", Role.CHILD, [theo_v, theo_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(
        brain, emb, path, {"kael": "k-kael", "theo": "k-theo"}, {}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=("theo",), clock=lambda: 0.0,
    )

    async def say(text: str) -> str:
        acc = await intro.pick(sound(2, 4.0), text)
        return await intro.reply(text, [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", acc))

    assert await say("Remember my tea preference.") == "Is this Kael or Theo?"
    # Interjection keeps the pending request alive.
    assert await say("Hold on a second.") == "from the core"
    assert brain.people[-1] == "k-someone"
    ans = await say("Theo.")
    assert "Got it, Theo." in ans and brain.asked[-1] == "Remember my tea preference."
    # Reset and verify explicit cancel lets the pair question be asked again.
    intro._clear_pair_state()
    assert await say("What are my reminders?") == "Is this Kael or Theo?"
    assert "never mind" in (await say("Never mind.")).lower()
    assert await say("What are my reminders?") == "Is this Kael or Theo?"


@sync
async def test_cancelled_learn_reconciles_meeting_after_worker_finishes(house, monkeypatch):
    """Medium: cancelling the turn while _learn is running still reconciles outcome and clears the meeting."""
    import threading

    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = threading.Event()
    real_learn = house.device._learn

    def slow_learn(name, clips, practice=False):
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5.0)
        return real_learn(name, clips, practice=practice)

    monkeypatch.setattr(house.device, "_learn", slow_learn)
    await house.say(ALEX, "Meet Sam.")
    house.device._meeting.agreed = True
    house.device._meeting.clips = [np.frombuffer(sound(SAM, 8.0), "<i2") / 32768 for _ in range(4)]
    house.device._meeting.marks = [np.eye(8)[SAM]]
    house.device._meeting.turns = 4
    turn = asyncio.create_task(house.say(SAM, "Skip.", 2.0))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    release.set()
    # Wait for the background worker's done-callback to reconcile.
    for _ in range(200):
        if house.device._meeting is None and "sam" in house.device._outcomes:
            break
        await asyncio.sleep(0.01)
    assert house.device._meeting is None
    assert house.device._outcomes.get("sam", "").startswith("Yes,")


@sync
async def test_interrupted_notice_is_restored_until_playback_succeeds(tmp_path):
    """Medium: if speaking the expiry notice fails/is interrupted, the notice is restored for the next turn."""
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(8)[ALEX]])
    path = tmp_path / "voices.npz"
    store.save(path)
    now = [0.0]
    emb = _vec_embed({0: np.eye(8)[ALEX], 1: np.eye(8)[SAM]})
    intro = Introductions(Brain(), emb, path, {"alex": "k-alex"}, {"sam": "k-sam"}, "k-someone",
                          lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4)),
                          clock=lambda: now[0])
    await intro.pick(sound(0, 4.0), "Meet Sam.")
    await intro.reply("Meet Sam.", [], Access("k-alex"))
    now[0] += EXPIRES_S + 1
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("hello", "again"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=intro)
    core._speakers = {"k-alex": Speaker("k-alex", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}
    # Simulate playback being cut on the notice turn.
    orig_speak = core._speak
    cut_once = [True]

    async def cut_notice(transport, text, **kw):
        if cut_once[0] and "ran out of time" in text:
            cut_once[0] = False
            return False
        return await orig_speak(transport, text, **kw)

    core._speak = cut_notice
    await core._turn(t, Speaker("k-alex", Tier.ADULT), sound(0, 4.0), text="hello")
    assert intro._pending_notice is not None and "ran out of time" in intro._pending_notice
    await core._turn(t, Speaker("k-alex", Tier.ADULT), sound(0, 4.0), text="again")
    assert intro._pending_notice is None
    assert any("ran out of time" in s for s in tts.said)


# -- Review alike4 fixes & surviving rule tests ----------------------------------------------------------------------


@sync
async def test_p1_meeting_simple_rule_across_all_reviewer_sequences(tmp_path):
    """P1-1 + P2-6: from meeting open until over, only voice-alone >= KNOWN_WELL keeps a known account (open and private,
    before yes, during child intro, after yes, poor turn, even with unknown_ceiling=adult). Clear adults below KNOWN_WELL
    hear a short explanation without naming the adult."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess
    from onmysayso_voice.transport.access import access_for
    from onmysayso_voice.speakerid.policy import Tier, _unit

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_yes = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    like_55 = _unit(np.array([0.55, 0.0, 0.835, 0.0, 0.0, 0.0, 0.0, 0.0]))
    poor_after_yes = _unit(np.array([0.50, 0.24, 0.832, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_60 = _unit(np.array([0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_65 = _unit(np.array([0.651, 0.0, np.sqrt(1.0 - 0.651**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: theo_yes, 2: like_55, 3: poor_after_yes, 4: adult_60, 5: adult_65})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo", "junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> tuple[str, Tier, str]:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        access = TurnAccess(
            access_for(cp.ceiling, None).profile, access_for(cp.ceiling, None).caps,
            DeviceProfile.SHARED, "voice_lower", acc,
        )
        out = await intro.reply(text, [], access)
        return acc, cp.ceiling, out

    # Open meeting for adult newcomer Theo.
    await turn(0, "Meet Theo.")
    # 1. Before yes, open question at 0.55 vs Kael -> unknown account and rights (even with unknown_ceiling=adult).
    acc, ceil, _ = await turn(2, "What is on my calendar?")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    # 2. Before yes, private phrase at 0.55 vs Kael -> unknown account and rights.
    acc, ceil, _ = await turn(2, "Off the record, read my notes.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    # 3. After Theo's yes, one poor turn (0.24 vs own, 0.50 vs Kael) -> unknown (open and private).
    assert "Thank you" in (await turn(1, YES))[2]
    for line in ("What is on my calendar?", "Off the record, read my notes."):
        before_n = len(brain.people)
        acc, ceil, _ = await turn(3, line)
        assert acc == "k-someone" and ceil == Tier.RESTRICTED
        if len(brain.people) > before_n:
            assert (brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
                "k-someone", "unknown", PROFILES["unknown"],
            )
    # 4. Clear adult below KNOWN_WELL (0.60) loses rights and queues one short explanation (without naming Kael).
    acc, ceil, out = await turn(4, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile) == ("k-someone", Tier.RESTRICTED, "k-someone", "unknown")
    note = intro.take_notice("k-someone")
    assert out == "from the core" and "guest" in note.lower() and "kael" not in note.lower()
    # 5. Clear adult at KNOWN_WELL (0.65) keeps adult account and rights with no explanation.
    acc, ceil, out = await turn(5, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1]) == ("k-kael", Tier.ADULT, "k-kael")
    assert out == "from the core" and Cap.MEMORY_READ in brain.access[-1].caps
    # 6. Child introduction, after adult's yes (no sample kept): child at 0.55 vs Kael never gets Kael's account.
    await turn(0, "Stop.")
    await turn(0, "Meet Junior.")
    await turn(0, "Yes, you can learn Junior's voice.")
    before_calls = len(brain.people)
    acc, ceil, _ = await turn(2, "I played with my dog today.")
    assert acc == "k-someone" and ceil == Tier.RESTRICTED
    if len(brain.people) > before_calls:
        assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"


@sync
async def test_p1_meeting_not_certain_session_turn_stays_unknown(tmp_path):
    """Surviving rule: during a meeting, a session (not certain) match stays unknown even if score >= KNOWN_WELL."""
    from onmysayso_voice.speakerid.access import ALL, PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import _unit

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(
        brain, emb, path, {"kael": "k-kael"}, {"theo": "k-theo"}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-kael"))

    async def fake_session_pick(pcm, *, defer=False, fresh=False):
        intro._voices.certain = False
        intro._voices.score = 0.95
        intro._voices.known_by = KnownBy("session", "", "kael", ("kael",))
        return "k-kael"

    intro._voices.pick = fake_session_pick
    assert await intro.pick(sound(0, 4.0), "Turn off the oven.") == "k-someone"
    assert intro.meeting_restricted is True and intro.certain is False
    await intro.reply("Turn off the oven.", [], TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "k-kael"))
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert brain.access[-1].caps == PROFILES["unknown"]


@sync
async def test_p1_meeting_blocks_held_rest_and_listening_mode_in_voice_core(tmp_path):
    """P1-1: VoiceCore checks the picker before held rest ('go on') and listening-mode changes."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import ALL
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    like_55 = _unit(np.array([0.55, 0.0, 0.835, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: like_55})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class ModeBrain(Brain):
        want_mode: str | None = None

        def take_listening_mode(self, _identity: str) -> str | None:
            m, self.want_mode = self.want_mode, None
            return m

    brain = ModeBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("go on", "keep listening"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-kael"))
    # Seed a held adult reply for Kael; newcomer at 0.55 saying "go on" must NOT hear it.
    import time
    core._rest["k-kael"] = ("Secret adult continuation.", time.monotonic() + 60.0, False, ALL)
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="go on")
    assert all("Secret adult continuation." not in s for s in tts.said)
    assert "k-kael" in core._rest
    # Even if brain requests a listening mode change, VoiceCore refuses because who.ceiling is RESTRICTED.
    mode_before = core._gate.mode
    brain.want_mode = "always" if mode_before != "always" else "wake"
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="keep listening")
    assert core._gate.mode == mode_before


@sync
async def test_p2_stop_during_save_cancels_and_deletes_nothing_left(tmp_path, monkeypatch):
    """P2-2: stopping while _learn runs sets cancel, waits, deletes if too late, and speaks truthfully."""
    import threading
    import onmysayso_voice.speakerid.introduce as intro_mod
    from onmysayso_voice.speakerid.policy import _unit

    alex_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_v = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: alex_v, 1: theo_v})
    path = tmp_path / "voices.npz"
    base = ProfileStore()
    base.enroll("alex", Role.ADULT, [alex_v, alex_v])
    base.save(path)

    def make_intro(brain=None):
        return Introductions(
            brain or Brain(), emb, path, {"alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )

    # 1. Cancel turn while _learn is blocked before changing(), then say "Stop.".
    intro = make_intro()
    in_learn = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    real_learn = intro._learn
    orig_save = ProfileStore.save
    save_count = [0]

    def count_save(self, p):
        save_count[0] += 1
        return orig_save(self, p)

    monkeypatch.setattr(ProfileStore, "save", count_save)

    def blocked_learn(name, clips, practice=False):
        loop.call_soon_threadsafe(in_learn.set)
        release.wait(timeout=5.0)
        return real_learn(name, clips, practice=practice)

    monkeypatch.setattr(intro, "_learn", blocked_learn)
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-alex"))
    intro._meeting.agreed = True
    intro._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro._meeting.marks = [theo_v]
    intro._meeting.turns = 4
    turn = asyncio.create_task(intro.reply("Skip.", [], Access("k-someone")))
    await asyncio.wait_for(in_learn.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    # Release after Stop triggers cancel flag inside _answer; file must never be written at all.
    async def stop_then_release():
        loop.call_later(0.05, release.set)
        await intro.pick(sound(1, 4.0), "Stop.")
        return await intro.reply("Stop.", [], Access("k-someone"))

    stop_reply = await stop_then_release()
    assert stop_reply == "Okay, I stopped. I saved nothing."
    assert save_count[0] == 0
    assert "theo" not in ProfileStore.load(path).roles
    assert await intro.pick(sound(1, 4.0), "Hello.") == "k-someone"
    monkeypatch.setattr(ProfileStore, "save", orig_save)

    # 1b. Cancel arriving right after entering changing() (past the pre-lock check) must still skip enroll/save.
    save_count[0] = 0
    monkeypatch.setattr(ProfileStore, "save", count_save)
    intro1b = make_intro()
    orig_changing = intro_mod.changing
    from contextlib import contextmanager

    @contextmanager
    def cancel_on_enter(p):
        with orig_changing(p) as st:
            intro1b._in_flight_learn["theo"].cancel.set()
            yield st

    monkeypatch.setattr(intro_mod, "changing", cancel_on_enter)
    await intro1b.pick(sound(0, 4.0), "Meet Theo.")
    await intro1b.reply("Meet Theo.", [], Access("k-alex"))
    intro1b._meeting.agreed = True
    intro1b._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro1b._meeting.marks = [theo_v]
    intro1b._meeting.turns = 4
    await intro1b.reply("Skip.", [], Access("k-someone"))
    assert save_count[0] == 0 and "theo" not in ProfileStore.load(path).roles
    monkeypatch.setattr(ProfileStore, "save", orig_save)
    monkeypatch.setattr(intro_mod, "changing", orig_changing)

    # 2. Forced late race: cancel.set() fires after store.enroll committed -> revert deletes theo.
    intro2 = make_intro()
    orig_changing = intro_mod.changing
    committed_evt = asyncio.Event()
    after_commit_release = threading.Event()

    from contextlib import contextmanager

    @contextmanager
    def slow_commit_changing(p):
        with orig_changing(p) as st:
            yield st
        loop.call_soon_threadsafe(committed_evt.set)
        after_commit_release.wait(timeout=5.0)

    monkeypatch.setattr(intro_mod, "changing", slow_commit_changing)
    await intro2.pick(sound(0, 4.0), "Meet Theo.")
    await intro2.reply("Meet Theo.", [], Access("k-alex"))
    intro2._meeting.agreed = True
    intro2._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro2._meeting.marks = [theo_v]
    intro2._meeting.turns = 4
    t2 = asyncio.create_task(intro2.reply("Skip.", [], Access("k-someone")))
    await asyncio.wait_for(committed_evt.wait(), timeout=2.0)
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2
    # theo IS on disk right now; Stop must revert/delete it!
    assert "theo" in ProfileStore.load(path).roles
    loop.call_later(0.05, after_commit_release.set)
    stop_reply2 = await intro2.reply("Stop.", [], Access("k-someone"))
    assert stop_reply2 == "Okay, I stopped. I saved nothing."
    assert "theo" not in ProfileStore.load(path).roles
    assert await intro2.pick(sound(1, 4.0), "Hello.") == "k-someone"

    # 3. Revert failure is reported truthfully (never claims "I saved nothing").
    monkeypatch.setattr(intro_mod, "changing", orig_changing)
    intro3 = make_intro()
    await intro3.pick(sound(0, 4.0), "Meet Theo.")
    await intro3.reply("Meet Theo.", [], Access("k-alex"))
    from onmysayso_voice.speakerid.introduce import _InFlightLearn
    done_task = asyncio.create_task(asyncio.sleep(0))
    await done_task
    intro3._in_flight_learn["theo"] = _InFlightLearn(task=done_task, cancel=threading.Event(), committed=True)

    def fail_revert(name, entry):
        entry.revert_failed = True

    monkeypatch.setattr(intro3, "_revert_learn", fail_revert)
    truthful = await intro3.reply("Stop.", [], Access("k-someone"))
    assert "couldn't remove" in truthful.lower() and "saved nothing" not in truthful.lower()


@sync
async def test_p2_stop_during_relearn_preserves_existing_adult_voice(tmp_path, monkeypatch):
    """P2-2: stopping while re-learning an already-enrolled adult restores their prior voice print instead of deleting them."""
    import threading
    import onmysayso_voice.speakerid.introduce as intro_mod
    from onmysayso_voice.speakerid.policy import _unit

    alex_old = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_new = _unit(np.array([0.92, 0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: alex_old, 1: alex_new})
    path = tmp_path / "voices.npz"
    base = ProfileStore()
    base.enroll("alex", Role.ADULT, [alex_old, alex_old])
    base.save(path)
    intro = Introductions(
        Brain(), emb, path, {"alex": "k-alex"}, {}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    orig_changing = intro_mod.changing
    loop = asyncio.get_running_loop()
    committed = asyncio.Event()
    release = threading.Event()
    from contextlib import contextmanager

    @contextmanager
    def pause_after_commit(p):
        with orig_changing(p) as st:
            yield st
        if not committed.is_set():
            loop.call_soon_threadsafe(committed.set)
            release.wait(timeout=5.0)

    monkeypatch.setattr(intro_mod, "changing", pause_after_commit)
    await intro.pick(sound(0, 4.0), "Learn my voice.")
    await intro.reply("Learn my voice.", [], Access("k-alex"))
    intro._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro._meeting.marks = [alex_new]
    intro._meeting.turns = 4
    turn = asyncio.create_task(intro.reply("Skip.", [], Access("k-alex")))
    await asyncio.wait_for(committed.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    asyncio.get_running_loop().call_later(0.05, release.set)
    assert await intro.reply("Stop.", [], Access("k-alex")) == "Okay, I stopped. I saved nothing."
    after = ProfileStore.load(path)
    assert "alex" in after.roles and len(after.prints_of("alex")) == 1


@sync
async def test_p2_outside_meeting_between_adults_keeps_unknown_ceiling(tmp_path):
    """P2-3: outside a meeting, two alike adults get the household's unknown_ceiling (adult/teen/restricted), never less."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.transport.access import access_for
    from onmysayso_voice.speakerid.policy import Tier, _unit

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_v = _unit(np.array([0.90, 0.436, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    mid = _unit(np.array([0.97, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    for unknown_ceiling, expected_profile in (
        (Tier.ADULT, "adult"),
        (Tier.TEEN, "teen"),
        (Tier.RESTRICTED, "unknown"),
    ):
        brain = Brain()
        people = People(path, "campplus", {"kael": "k-kael", "alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
        intro = Introductions(
            brain, emb, path, people.accounts, {}, people.unknown,
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )
        cp = CeilingPicker(intro, people, private=False, unknown_ceiling=unknown_ceiling, turn_source=lambda: TurnSource.WAKE)
        acc = await cp.pick(sound(0, 4.0), text="Turn off the oven.")
        assert acc == "k-someone" and cp.ceiling == unknown_ceiling
        base = access_for(cp.ceiling, None)
        access = TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc)
        await intro.reply("Turn off the oven.", [], access)
        assert brain.people[-1] == "k-someone"
        assert brain.access[-1].profile == expected_profile
        assert brain.access[-1].caps == base.caps


@sync
async def test_p3_status_empty_audio_during_meeting_does_not_end_meeting(tmp_path):
    """P3: status question with empty audio during a meeting never calls embed, raises, or ends the meeting."""
    embed_calls = [0]

    def guarded_embed(x: np.ndarray) -> np.ndarray:
        assert len(x) > 0, "embed called on empty audio"
        embed_calls[0] += 1
        return np.eye(8)[ALEX if float(np.mean(x)) * 32768 / 3000 < 2 else SAM]

    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(8)[ALEX]])
    path = tmp_path / "voices.npz"
    store.save(path)
    intro = Introductions(
        Brain(), guarded_embed, path, {"alex": "k-alex"}, {"sam": "k-sam"}, "k-someone",
        lambda s, acc: VoicePicker(guarded_embed, s, acc, "k-someone", policy=Policy(threshold=0.4)),
        clock=lambda: 0.0,
    )
    await intro.pick(sound(ALEX, 4.0), "Meet Sam.")
    await intro.reply("Meet Sam.", [], Access("k-alex"))
    intro._meeting.marks = [np.eye(8)[SAM]]
    await intro.pick(b"", "Did you learn Sam's voice?")
    r = await intro.reply("Did you learn Sam's voice?", [], Access("k-someone"))
    assert "only an adult" in r.lower()
    assert intro._meeting is not None
    await intro.pick(b"", "How's my voice?")
    r2 = await intro.reply("How's my voice?", [], Access("k-someone"))
    assert "waiting" in r2.lower() and intro._meeting is not None


@sync
async def test_p3_collision_blocker_allows_below_threshold_pair(tmp_path):
    """P3 (comment 9): _learn does not reject on mean gap < APART_MIN when cross score is below policy.threshold."""
    from onmysayso_voice.speakerid.policy import _unit

    kael_a = _unit(np.array([0.80, 0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_b = _unit(np.array([0.80, -0.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # New clips have own LOO ~0.35 and cross vs kael ~0.30 (gap=0.05 < APART_MIN 0.10, yet cross < threshold 0.50).
    theo_a = _unit(np.array([0.30, 0.0, 0.78, 0.549, 0.0, 0.0, 0.0, 0.0]))
    theo_b = _unit(np.array([0.30, 0.0, 0.78, -0.549, 0.0, 0.0, 0.0, 0.0]))
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_a, kael_b])
    path = tmp_path / "voices.npz"
    store.save(path)
    seq = [theo_a, theo_b]
    idx = [0]

    def emb(_x):
        v = seq[idx[0] % 2]
        idx[0] += 1
        return v

    intro = Introductions(
        Brain(), emb, path, {"kael": "k-kael"}, {"theo": "k-theo"}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.5, margin=0.05)),
        clock=lambda: 0.0,
    )
    clips = [np.full(64000, 1000.0 / 32768.0)] * 2
    assert intro._learn("theo", clips) is None
    assert "theo" in ProfileStore.load(path).roles


@sync
async def test_surviving_second_save_in_flight_is_refused(house):
    """Surviving rule: a second save for the same name while one is still in flight is refused."""
    import threading
    from onmysayso_voice.speakerid.introduce import _InFlightLearn

    await house.say(ALEX, "Meet Sam.")
    house.device._meeting.agreed = True
    house.device._meeting.clips = [np.frombuffer(sound(SAM, 8.0), "<i2") / 32768 for _ in range(4)]
    house.device._meeting.marks = [np.eye(8)[SAM]]
    house.device._meeting.turns = 4
    gate = asyncio.Event()
    pending_task = asyncio.create_task(gate.wait())
    house.device._in_flight_learn["sam"] = _InFlightLearn(task=pending_task, cancel=threading.Event())
    try:
        reply = await house.say(SAM, "Skip.", 2.0)
        assert "still finishing saving" in reply.lower()
    finally:
        gate.set()
        await pending_task
        house.device._in_flight_learn.pop("sam", None)


@sync
async def test_surviving_name_claim_inside_close_pair_is_refused(tmp_path):
    """Surviving rule: with still_learning=True, a voice inside a close pair saying 'I'm Kael' is not believed,
    even when its lead over the twin exceeds AHEAD_MIN (0.05) while staying below 2 * margin (0.10)."""
    from onmysayso_voice.speakerid.policy import _unit

    def at(degrees: float) -> np.ndarray:
        return _unit(np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    kael_v, alex_v = at(0), at(16)  # 0.96 alike: a close pair
    mid = at(-10)  # like kael 0.985, like alex 0.899: ahead by 0.086 (> AHEAD_MIN 0.05, < 2 * margin 0.10)
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)
    intro = Introductions(
        Brain(), emb, path, {"kael": "k-kael", "alex": "k-alex"}, {}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        still_learning=True, clock=lambda: 0.0,
    )
    scores = store.scores(mid)
    assert 0.05 < scores["kael"] - scores["alex"] < 0.10
    assert intro._voices.close_pairs["kael"] == ("alex",)
    assert intro._believed("kael", np.frombuffer(sound(0, 4.0), "<i2") / 32768, mid, keep=False) is False
    assert await intro.pick(sound(0, 4.0), "I'm Kael.") == "k-someone"


@sync
async def test_surviving_my_voice_status_guard_during_meeting(house):
    """Surviving rule: a recognized child asking 'How's my voice?' during another person's meeting gets no status leak."""
    await house.say(ALEX, "Meet Sam.")
    res = await house.device._status_answer("How's my voice?", "kid", "kid", np.frombuffer(sound(KID, 4.0), "<i2") / 32768)
    assert res is None


# -- Review alike5 fixes & demo scene ---------------------------------------------------------------------------------


@sync
async def test_child_yes_by_introducer_below_known_well_succeeds_and_hint_still_fires(tmp_path):
    """Review alike5 #1: the adult who opened a child intro may give yes/no with their normal certain voice even when
    scoring below KNOWN_WELL (0.65). Core rights stay restricted, non-certain/session/too_short/ambiguous/stranger yes
    still hears 'I need to hear a little more', and another adult at 0.55 cannot say yes."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_55 = _unit(np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_55 = _unit(np.array([0.0, 0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0]))
    stranger = _unit(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: alex, 2: kael_55, 3: alex_55, 4: stranger})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    store.enroll("alex", Role.ADULT, [alex, alex])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael", "alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str, dur: float = 4.0, *, defer: bool = False) -> tuple[str, Tier, str]:
        acc = await cp.pick(sound(idx, dur), text=text, defer=defer)
        if defer:
            cp.commit_pick()
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        access = TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc)
        return acc, cp.ceiling, await intro.reply(text, [], access)

    # Kael opens child intro cleanly.
    acc, ceil, out = await turn(0, "Meet Junior.")
    assert (acc, ceil) == ("k-kael", Tier.ADULT) and "Hi Junior!" in out

    # Non-certain voice (too short) saying yes -> hint still fires, not agreed.
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.", dur=0.5)
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and intro._meeting is not None and not intro._meeting.agreed

    # Unknown stranger saying yes -> hint still fires, not agreed.
    acc, ceil, out = await turn(4, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed

    # Session (not certain) match for Kael saying yes -> hint still fires.
    intro._meeting.missed = 0
    real_voices_pick = intro._voices.pick

    async def session_pick(pcm, *, defer=False, fresh=False):
        intro._voices.certain = False
        intro._voices.score = -1.0
        intro._voices.known_by = KnownBy("session", "", "kael", ("kael",))
        return "k-kael"

    intro._voices.pick = session_pick
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed

    # Ambiguous pair saying yes -> hint still fires.
    intro._meeting.missed = 0
    async def ambiguous_pick(pcm, *, defer=False, fresh=False):
        intro._voices.certain = True
        intro._voices.score = 0.55
        intro._voices.known_by = KnownBy("voice", "between_two", "", ("kael", "alex"), between=("kael", "alex"))
        return "k-kael"

    intro._voices.pick = ambiguous_pick
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed
    intro._voices.pick = real_voices_pick

    # Another adult (Alex) at 0.55 cannot say yes for Junior.
    intro._meeting.missed = 0
    acc, ceil, out = await turn(3, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert not intro._meeting.agreed and "Kael," in out

    # Kael at 0.55 asking a core question still goes to the core as unknown/guest with restricted rights.
    intro._meeting.missed = 0
    acc, ceil, out = await turn(2, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    assert out == "from the core" and "guest" in intro.take_notice("k-someone").lower()

    # Kael at 0.55 (normal certain voice, < KNOWN_WELL) saying yes IS accepted (including with defer=True)!
    intro._meeting.missed = 0
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.", defer=True)
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert intro._meeting.agreed is True and out.startswith("Thank you!")
    assert intro.take_notice("k-someone") == ""

    # Another certain adult (Alex) at 0.55 saying no still declines the child intro.
    await turn(0, "Stop.")
    await turn(0, "Meet Junior.")
    acc, ceil, out = await turn(3, "No.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert intro._meeting is None and "won't learn Junior's voice" in out


@sync
async def test_newcomer_resembling_adult_near_tie_stays_in_interview_and_counts(tmp_path):
    """Review alike5 #2: during an interview, a newcomer answer that resembles a known adult (score >= threshold,
    < KNOWN_WELL -> lowered_adult=True, near_tie=True) never goes to the core, counts toward MOST_TURNS, and closes
    cleanly without saving."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.introduce import MOST_TURNS
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_yes = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Like kael 0.58 (>= threshold 0.4, < KNOWN_WELL 0.65 -> lowered_adult=True) and like theo_yes 0.55 (near_tie: 0.55 >= 0.58 - 0.05).
    theo_near = _unit(np.array([0.58, 0.55, np.sqrt(1.0 - 0.58**2 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Clearly kael below KNOWN_WELL (0.58 vs kael, 0.05 vs theo_yes -> NOT near_tie).
    kael_remark = _unit(np.array([0.58, 0.05, np.sqrt(1.0 - 0.58**2 - 0.05**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: theo_yes, 2: theo_near, 3: kael_remark})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> str:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        return await intro.reply(text, [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))

    await turn(0, "Meet Theo.")
    assert "Thank you!" in await turn(1, YES)
    assert len(brain.asked) == 0

    # A clear adult remark below KNOWN_WELL (NOT near_tie) still goes to the core as guest with notice.
    out = await turn(3, "Turn off the oven.")
    assert out == "from the core" and brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert "guest" in intro.take_notice("k-someone").lower()
    calls_before = len(brain.asked)

    # Now Theo's answers resemble Kael (near_tie + lowered_adult): none go to core, every one counts.
    for turn_no in range(1, MOST_TURNS):
        out = await turn(2, "I went for a long walk in the park today.")
        assert len(brain.asked) == calls_before, f"answer {turn_no} leaked to core"
        assert "i couldn't tell you and kael apart just then." in out.lower()
        assert "theo, please tell me again:" in out.lower()
        assert intro._meeting is not None and intro._meeting.turns == turn_no
    final = await turn(2, "I also cooked dinner for everyone.")
    assert len(brain.asked) == calls_before
    assert "can't tell theo apart from kael" in final.lower() and "saved nothing" in final.lower()
    assert intro._meeting is None and "theo" not in ProfileStore.load(path).roles


@pytest.mark.parametrize("stream_first", [True, False])
@sync
async def test_meeting_lowered_adult_note_spoken_once_after_reply_early_speech_on_and_off(tmp_path, stream_first):
    """Review alike5 #3: with early speech on AND off, a lowered-adult guest reply is never repeated, and the
    guest explanation is spoken exactly once, strictly AFTER the reply."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_60 = _unit(np.array([0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: adult_60})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class StreamBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            self.asked.append(text)
            self.access.append(access)
            self.people.append(access.person)
            if text == "silent":
                return ""
            first, second = "First sentence here.", "Second sentence follows."
            if on_delta is not None:
                on_delta(first + " ")
                on_delta(second)
            return f"{first} {second}"

    brain = StreamBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("meet", "ask", "silent"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=stream_first)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}

    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="Meet Theo.")
    tts.said.clear()

    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="Turn off the oven.")
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert intro._pending_notice is None
    joined = " ".join(tts.said)
    assert joined.count("First sentence here.") == 1, f"reply repeated: {tts.said}"
    assert joined.count("Second sentence follows.") == 1, f"reply repeated: {tts.said}"
    note_idxs = [i for i, s in enumerate(tts.said) if "i wasn't sure who said that, so i answered the way i would for a guest." in s.lower()]
    reply_idxs = [i for i, s in enumerate(tts.said) if "First sentence here." in s or "Second sentence follows." in s]
    assert len(note_idxs) == 1, f"note not spoken once: {tts.said}"
    assert note_idxs[0] > max(reply_idxs), f"note spoken before reply: {tts.said}"
    assert "kael" not in tts.said[note_idxs[0]].lower()

    # Empty core reply still speaks the guest explanation once.
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="silent")
    assert len(tts.said) == 1 and "i wasn't sure who said that, so i answered the way i would for a guest." in tts.said[0].lower()


@sync
async def test_demo_noisy_room_stranger_introduction_line_by_line(tmp_path):
    """Demo scene: a stranger is introduced by an adult in a noisy room — check what is SAID at every single line:
    introduction, newcomer's question before yes, yes, three answers, adult's noisy remark in between, saved voice,
    and newcomer's first real request."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_noisy = _unit(np.array([0.58, 0.0, np.sqrt(1.0 - 0.58**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_noisy = _unit(np.array([0.05, 0.90, 0.0, np.sqrt(1.0 - 0.05**2 - 0.90**2), 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: kael_noisy, 2: theo, 3: theo_noisy})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class DemoBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            self.asked.append(text)
            self.access.append(access)
            self.people.append(access.person)
            if text == "What time is it?":
                ans = "It is ten o'clock."
            elif text == "Turn off the oven.":
                ans = "I cannot do that as a guest."
            elif text == "What is on my calendar?":
                ans = "You have dinner at seven."
            else:
                raise AssertionError(f"unexpected core request: {text!r}")
            if on_delta is not None:
                on_delta(ans)
            return ans

    brain = DemoBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("unused"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=True)
    core._speakers = {
        "k-kael": Speaker("k-kael", Tier.ADULT),
        "k-theo": Speaker("k-theo", Tier.ADULT),
        "k-someone": Speaker("k-someone", Tier.RESTRICTED),
    }

    async def say_line(idx: int, text: str, dur: float = 4.0) -> list[str]:
        tts.said.clear()
        await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(idx, dur), text=text)
        return list(tts.said)

    from onmysayso_voice.speakerid.introduce import QUESTIONS

    # 1. Adult introduces stranger.
    said = await say_line(0, "Meet Theo.")
    assert said == ["Hi Theo, nice to meet you! If I may learn your voice, please say: yes, you can learn my voice."]

    # 2. Newcomer asks a question before consenting: answered as guest, open question re-asked to Theo.
    said = await say_line(3, "What time is it?")
    assert said == [
        "It is ten o'clock.",
        "Theo, if I may learn your voice, please say: yes, you can learn my voice.",
    ]
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert intro._meeting is not None and not intro._meeting.agreed

    # 3. Newcomer agrees.
    said = await say_line(2, "Yes, you can learn my voice.")
    assert said == [f"Thank you! I'll ask a few questions so I can hear you talk. {QUESTIONS[0]}"]
    assert intro._meeting.agreed is True

    # 4. Answer 1 (noisy, 10 s: 4 s yes + 10 s = 14 s < halfway 15 s).
    said = await say_line(3, "I walked by the river and saw two herons this morning.", dur=10.0)
    assert said == [f"Thank you. {QUESTIONS[1]}"]

    # 5. Adult remark in between (noisy, score 0.58 < KNOWN_WELL): answered as guest, note then re-ask to Theo.
    said = await say_line(1, "Turn off the oven.")
    assert said == [
        "I cannot do that as a guest.",
        (
            "While I'm learning a new voice, I wasn't sure who said that, so I answered the way I would for a guest. "
            f"Theo, {QUESTIONS[1][0].lower()}{QUESTIONS[1][1:]}"
        ),
    ]
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"

    # 6. Answer 2 (noisy, crosses halfway: 24 s >= 15 s).
    said = await say_line(3, "I really love vegetable soup with crusty bread and garlic.", dur=10.0)
    assert said == [f"Thanks, we're more than halfway. {QUESTIONS[2]}"]

    # 7. Answer 3 (noisy, enough speech: 34 s >= 30 s -> voice saved!).
    said = await say_line(3, "Last summer I visited the mountains and hiked every day.", dur=10.0)
    assert said == ["Thank you, Theo! I know your voice now. You can ask me anything you like."]
    assert intro._meeting is None and "theo" in ProfileStore.load(path).roles

    # 8. Newcomer's first real request: recognized as Theo with adult rights, no guest note.
    said = await say_line(2, "What is on my calendar?")
    assert said == ["You have dinner at seven."]
    assert brain.people[-1] == "k-theo" and brain.access[-1].profile == "adult"


@pytest.mark.parametrize("stream_first", [True, False])
@sync
async def test_guest_note_dropped_when_cut_and_notice_waits_after_question_reply(tmp_path, stream_first):
    """Point 2: guest notes are dropped when cut off (only 'I stopped / I saved nothing' notices persist),
    and a reply ending in a question keeps its question last while the notice waits for the next reply."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.introduce import _MEETING_ADULT_NOTE
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_noisy = _unit(np.array([0.58, 0.0, np.sqrt(1.0 - 0.58**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: kael_noisy})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    now = [0.0]

    class QBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            if text == "ask question":
                ans = "I checked your list. Which day would you like?"
            elif text == "plain":
                ans = "Okay, done."
            else:
                ans = "It is ten o'clock."
            if on_delta is not None:
                on_delta(ans)
            return ans

    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        QBrain(), emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: now[0],
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("unused"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=stream_first)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}

    orig_speak = core._speak
    cut_notice = [False]

    async def maybe_cut(transport, text, **kw):
        if cut_notice[0] and ("guest" in text.lower() or "ran out of time" in text.lower()):
            cut_notice[0] = False
            return False
        return await orig_speak(transport, text, **kw)

    core._speak = maybe_cut

    # 1. Guest note cut off -> dropped (not restored for next turn).
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="Meet Theo.")
    cut_notice[0] = True
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="What time is it?")
    assert intro._guest_notice is None and intro._pending_notice is None and intro._reask_notice is None
    assert intro.take_notice("k-someone") == ""

    # 2. Direct restore_notice with guest note is dropped; persistent notice is kept.
    intro.restore_notice("k-someone", _MEETING_ADULT_NOTE)
    assert intro._pending_notice is None
    stopped_msg = "I stopped trying to learn Theo's voice because we ran out of time, so I saved nothing. Say meet Theo whenever you want to try again."
    intro.restore_notice("k-someone", stopped_msg)
    assert intro._pending_notice == stopped_msg
    assert intro.take_notice("k-someone") == stopped_msg

    # 3. Combined persistent + guest note cut off -> only persistent part is kept.
    intro._pending_notice = stopped_msg
    intro._guest_notice = _MEETING_ADULT_NOTE
    combined = intro.take_notice("k-someone")
    assert stopped_msg in combined and _MEETING_ADULT_NOTE in combined
    intro.restore_notice("k-someone", combined)
    assert intro._pending_notice == stopped_msg
    assert "guest" not in intro._pending_notice.lower()
    intro.take_notice("k-someone")

    # 4. Reply ending in a question keeps the question last; persistent notice waits for next reply.
    now[0] += EXPIRES_S + 1
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="ask question")
    assert " ".join(tts.said) == "I checked your list. Which day would you like?"
    assert tts.said[-1].endswith("Which day would you like?")
    assert intro._pending_notice is not None and "ran out of time" in intro._pending_notice
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="plain")
    assert tts.said[0] == "Okay, done."
    assert len(tts.said) == 2 and "ran out of time" in tts.said[1]
    assert intro._pending_notice is None


@sync
async def test_child_resembling_adult_first_answers_count_and_stay_out_of_core(tmp_path):
    """Point 3: after an adult's yes for a child, a child whose voice resembles a known adult has their
    first answers counted without going to the core or saving the adult's voice."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.introduce import MOST_TURNS
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    child_like_kael = _unit(np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: child_like_kael})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> str:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        return await intro.reply(text, [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))

    await turn(0, "Meet Junior.")
    # Interruption before child consent re-asks the introducer, not "Junior, Kael, ...".
    assert await turn(0, "What time is it?") == "from the core"
    assert intro.take_notice("k-someone") == "Kael, if I may learn Junior's voice, please say: yes, you can learn Junior's voice."

    assert "Thank you!" in await turn(0, "Yes, you can learn Junior's voice.")
    calls_before = len(brain.asked)
    for turn_no in range(1, MOST_TURNS):
        out = await turn(1, "I played with my dog today.")
        assert len(brain.asked) == calls_before, f"child answer {turn_no} leaked to core"
        assert intro._meeting is not None and intro._meeting.turns == turn_no
        assert intro._meeting.clips == []
        assert out.startswith("I think that was somebody else. Junior, ")
    final = await turn(1, "I like drawing rockets.")
    assert len(brain.asked) == calls_before
    assert "saved nothing" in final.lower()
    assert intro._meeting is None and "junior" not in ProfileStore.load(path).roles


@sync
async def test_window_closed_during_running_save_cancels_and_reverts(tmp_path, monkeypatch):
    """Point 4a: window_closed during a running save sets cancel, _reconcile_learn takes the cancel branch,
    and _gather reverts if cancel arrives between _learn's final check and resuming."""
    import threading
    from contextlib import contextmanager
    import onmysayso_voice.speakerid.introduce as intro_mod
    from onmysayso_voice.speakerid.policy import _unit

    alex_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_v = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: alex_v, 1: theo_v})
    path = tmp_path / "voices.npz"
    base = ProfileStore()
    base.enroll("alex", Role.ADULT, [alex_v, alex_v])
    base.save(path)

    def make_intro():
        return Introductions(
            Brain(), emb, path, {"alex": "k-alex"}, {"theo": "k-theo"}, "k-someone",
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )

    loop = asyncio.get_running_loop()

    # A. window_closed while _learn is blocked before changing(): sets cancel and never saves.
    intro_a = make_intro()
    in_learn = asyncio.Event()
    release_a = threading.Event()
    real_learn_a = intro_a._learn
    orig_save = ProfileStore.save
    saves = [0]

    def count_save(self, p):
        saves[0] += 1
        return orig_save(self, p)

    monkeypatch.setattr(ProfileStore, "save", count_save)

    def blocked_learn(name, clips, practice=False):
        loop.call_soon_threadsafe(in_learn.set)
        release_a.wait(timeout=5.0)
        return real_learn_a(name, clips, practice=practice)

    monkeypatch.setattr(intro_a, "_learn", blocked_learn)
    await intro_a.pick(sound(0, 4.0), "Meet Theo.")
    await intro_a.reply("Meet Theo.", [], Access("k-alex"))
    intro_a._meeting.agreed = True
    intro_a._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro_a._meeting.marks = [theo_v]
    intro_a._meeting.turns = 4
    turn_a = asyncio.create_task(intro_a.reply("Skip.", [], Access("k-someone")))
    await asyncio.wait_for(in_learn.wait(), timeout=2.0)
    entry_a = intro_a._in_flight_learn["theo"]
    intro_a.window_closed("k-someone")
    assert entry_a.cancel.is_set() is True
    assert intro_a._meeting is None
    turn_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn_a
    release_a.set()
    for _ in range(200):
        if "theo" not in intro_a._in_flight_learn and "removing" not in intro_a._outcomes.get("theo", ""):
            break
        await asyncio.sleep(0.01)
    assert saves[0] == 0
    assert "theo" not in ProfileStore.load(path).roles
    assert "theo" not in intro_a._in_flight_learn
    assert "saved nothing" in intro_a._outcomes["theo"].lower()
    monkeypatch.setattr(ProfileStore, "save", orig_save)

    # B. _gather cancelled and window_closed fired after commit -> _reconcile_learn cancel branch reverts disk save.
    intro_b = make_intro()
    orig_changing = intro_mod.changing
    committed_b = asyncio.Event()
    release_b = threading.Event()

    @contextmanager
    def pause_after_commit(p):
        with orig_changing(p) as st:
            yield st
        loop.call_soon_threadsafe(committed_b.set)
        release_b.wait(timeout=5.0)

    monkeypatch.setattr(intro_mod, "changing", pause_after_commit)
    await intro_b.pick(sound(0, 4.0), "Meet Theo.")
    await intro_b.reply("Meet Theo.", [], Access("k-alex"))
    intro_b._meeting.agreed = True
    intro_b._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro_b._meeting.marks = [theo_v]
    intro_b._meeting.turns = 4
    turn_b = asyncio.create_task(intro_b.reply("Skip.", [], Access("k-someone")))
    await asyncio.wait_for(committed_b.wait(), timeout=2.0)
    turn_b.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn_b
    assert "theo" in ProfileStore.load(path).roles
    intro_b.window_closed("k-someone")
    release_b.set()
    for _ in range(200):
        if "theo" not in intro_b._in_flight_learn and "saved nothing" in intro_b._outcomes.get("theo", "").lower():
            break
        await asyncio.sleep(0.01)
    assert "theo" not in ProfileStore.load(path).roles
    assert "theo" not in intro_b._in_flight_learn
    assert "saved nothing" in intro_b._outcomes["theo"].lower()
    monkeypatch.setattr(intro_mod, "changing", orig_changing)

    # C. Cancel flag set after _learn returns None (before _gather resumes) -> _gather reverts committed save.
    intro_c = make_intro()
    real_learn_c = intro_c._learn

    def commit_then_cancel(name, clips, practice=False):
        res = real_learn_c(name, clips, practice=practice)
        assert res is None and intro_c._in_flight_learn[name].committed is True
        intro_c._in_flight_learn[name].cancel.set()
        return res

    monkeypatch.setattr(intro_c, "_learn", commit_then_cancel)
    await intro_c.pick(sound(0, 4.0), "Meet Theo.")
    await intro_c.reply("Meet Theo.", [], Access("k-alex"))
    intro_c._meeting.agreed = True
    intro_c._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2") / 32768 for _ in range(4)]
    intro_c._meeting.marks = [theo_v]
    intro_c._meeting.turns = 4
    out_c = await intro_c.reply("Skip.", [], Access("k-someone"))
    assert out_c == "Okay, I stopped. I saved nothing."
    assert "theo" not in ProfileStore.load(path).roles
    assert "saved nothing" in intro_c._outcomes["theo"].lower()


@sync
async def test_adult_and_teen_pair_capped_to_teen(tmp_path):
    """Point 4b: an ambiguous adult + teen pair is capped to teen (never adult), and stays unknown under restricted ceiling."""
    needs_client()
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    teen_v = _unit(np.array([0.90, 0.436, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    mid = _unit(np.array([0.97, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("teen", Role.TEEN, [teen_v, teen_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    for unknown_ceiling, expected_profile in ((Tier.ADULT, "teen"), (Tier.RESTRICTED, "unknown")):
        brain = Brain()
        people = People(path, "campplus", {"kael": "k-kael", "teen": "k-teen"}, "k-someone", 0.4, 0.05, 180.0)
        intro = Introductions(
            brain, emb, path, people.accounts, {}, people.unknown,
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )
        cp = CeilingPicker(intro, people, private=False, unknown_ceiling=unknown_ceiling, turn_source=lambda: TurnSource.WAKE)
        acc = await cp.pick(sound(0, 4.0), text="Turn off the oven.")
        assert acc == "k-someone" and cp.ceiling == (Tier.TEEN if unknown_ceiling is Tier.ADULT else Tier.RESTRICTED)
        base = access_for(cp.ceiling, None)
        await intro.reply("Turn off the oven.", [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))
        assert brain.people[-1] == "k-someone"
        assert brain.access[-1].profile == expected_profile
        assert brain.access[-1].caps == PROFILES[expected_profile]

    # Direct _pair_access check: even if caller passed adult access, adult + teen pair lowers to teen.
    brain2 = Brain()
    people2 = People(path, "campplus", {"kael": "k-kael", "teen": "k-teen"}, "k-someone", 0.4, 0.05, 180.0)
    intro2 = Introductions(
        brain2, emb, path, people2.accounts, {}, people2.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    adult_access = TurnAccess("adult", PROFILES["adult"], DeviceProfile.SHARED, "voice_lower", "k-someone")
    await intro2.pick(sound(0, 4.0), text="Turn off the oven.")
    await intro2.reply("Turn off the oven.", [], adult_access)
    assert brain2.access[-1].profile == "teen" and brain2.access[-1].caps == PROFILES["teen"]

    # Asked-pair flow also executes the kept request at teen rights, never adult.
    ask = await intro2.reply("What is on my calendar?", [], adult_access)
    assert ask == "Is this Kael or Teen?"
    out = await intro2.reply("Kael.", [], adult_access)
    assert out == "Got it, Kael. from the core"
    assert brain2.access[-1].profile == "teen" and brain2.access[-1].caps == PROFILES["teen"]


@sync
async def test_discard_pick_restores_meeting_restriction_and_consent_voice(tmp_path):
    """Point 4c: discard_pick restores _meeting_restricted, _meeting_lowered_adult, and _meeting_consent_voice."""
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import _unit

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_55 = _unit(np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: kael_55})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    intro = Introductions(
        brain, emb, path, {"kael": "k-kael"}, {"junior": "k-junior"}, "k-someone",
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=("junior",), clock=lambda: 0.0,
    )
    await intro.pick(sound(0, 4.0), "Meet Junior.")
    await intro.reply("Meet Junior.", [], Access("k-kael"))

    # Non-deferred pick with Kael at 0.55 sets all three meeting flags.
    assert await intro.pick(sound(1, 4.0), text="Turn off the oven.") == "k-someone"
    assert intro._meeting_restricted is True
    assert intro._meeting_lowered_adult is True
    assert intro._meeting_consent_voice == "kael"
    assert intro.certain is False and intro.known_by.how == "none"

    # A deferred pick with strong Kael (>= KNOWN_WELL) clears those flags while pending.
    assert await intro.pick(sound(0, 4.0), text="stop", defer=True) == "k-kael"
    assert intro._meeting_restricted is False
    assert intro._meeting_lowered_adult is False
    assert intro._meeting_consent_voice is None

    # discard_pick must put all three back.
    intro.discard_pick()
    assert intro._meeting_restricted is True
    assert intro._meeting_lowered_adult is True
    assert intro._meeting_consent_voice == "kael"
    assert intro.certain is False and intro.known_by.how == "none"

    # Following reply still uses the restored restriction (guest access + guest note).
    out = await intro.reply("Turn off the oven.", [], TurnAccess("adult", PROFILES["adult"], DeviceProfile.SHARED, "voice_lower", "k-kael"))
    assert out == "from the core"
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert "i wasn't sure who said that, so i answered the way i would for a guest." in intro.take_notice("k-someone").lower()

    # And after another discard_pick, restored _meeting_consent_voice still accepts child consent.
    assert await intro.pick(sound(1, 4.0), text="Yes, you can learn Junior's voice.") == "k-someone"
    assert await intro.pick(sound(0, 4.0), text="stop", defer=True) == "k-kael"
    intro.discard_pick()
    consent_out = await intro.reply("Yes, you can learn Junior's voice.", [], Access("k-someone"))
    assert consent_out.startswith("Thank you!") and intro._meeting is not None and intro._meeting.agreed is True


@pytest.mark.parametrize("left", ["_guest_notice", "_reask_notice"])
@sync
async def test_a_note_about_the_last_turn_is_never_said_after_the_next(house, left):
    """It was held back because the reply ended in a question; the next turn may be somebody else's, and the introduction over."""
    setattr(house.device, left, "Something about the turn before.")
    await house.say(ALEX, "What time is it?")
    assert "turn before" not in house.device.take_notice("k-someone")
