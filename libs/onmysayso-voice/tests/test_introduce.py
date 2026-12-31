"""Somebody new is introduced by voice. A voice here is a constant level, and its embedding says which level it was."""

import asyncio
import functools
import os
from dataclasses import dataclass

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

    async def reply(self, text, history, access, **kwargs):
        self.asked.append(text)
        self.people.append(access.person)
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
    assert await house.say(ALEX, "Meet me.") == await house.say(ALEX, "meet everyone") == "from the core"  # nobody's name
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


@pytest.mark.parametrize("text", ["Please don't learn my voice.", "Did you learn my voice?", "Never learn my voice.", "Stop learning my voice."])
@sync
async def test_what_is_no_request_to_learn_goes_to_the_core(house, text):
    assert await house.say(ALEX, text) == "from the core"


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
    assert await house.say(SAM, "Nice weather.") == "from the core"  # the third that is no answer: the question is dropped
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
