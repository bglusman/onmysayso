"""Who is speaking at a shared microphone. The "voices" are directions; the embedder reads them from the first samples."""

import asyncio

import numpy as np
import pytest

from librarian_voice.speakerid.picker import VoicePicker, learn
from librarian_voice.speakerid.policy import Policy, ProfileStore, Role

ACCOUNTS = {"alex": "room-alex", "sam": "room-sam", "kid": "room-kid"}
VOICES = {"alex": (1, 0, 0, 0), "sam": (0, 1, 0, 0), "kid": (0, 0, 1, 0), "guest": (0, 0, 0, 1), "alex or kid": (1, 0, 1, 0)}


def embed(x):
    return np.asarray(x[:4], dtype=np.float64)


def said(voice, seconds=2.0):
    x = np.zeros(int(16000 * seconds), "<i2")
    x[:4] = np.array(VOICES[voice]) * 8000
    return x.tobytes()


@pytest.fixture
def picker():
    store, now = ProfileStore(), [0.0]
    for name, role in (("alex", Role.ADULT), ("sam", Role.ADULT), ("kid", Role.CHILD)):
        store.enroll(name, role, [np.array(VOICES[name], dtype=float)])
    p = VoicePicker(embed, store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), clock=lambda: now[0])
    p.now = now
    return p


def picks(p, *clips):
    return [asyncio.run(p.pick(c)) for c in clips]


def test_each_voice_gets_its_own_account(picker):
    assert picks(picker, said("alex"), said("sam"), said("kid")) == ["room-alex", "room-sam", "room-kid"]


def test_a_strange_or_unclear_voice_is_nobodys(picker):
    assert picks(picker, said("guest"), said("alex or kid"), b"") == ["room-someone"] * 3


def test_a_short_reply_stays_with_the_person_just_recognized_unless_it_is_more_like_another(picker):
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]
    assert picks(picker, said("alex"), said("alex", 0.5), said("kid", 0.5), said("alex", 0.5)) == [
        "room-alex", "room-alex", "room-someone", "room-someone"]
    picks(picker, said("alex"))
    picker.now[0] = 61.0
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]


def test_a_short_reply_from_a_stranger_does_not_stay_with_the_last_person(picker):
    assert picks(picker, said("alex"), said("guest", 0.5), said("alex", 0.5)) == ["room-alex", "room-someone", "room-someone"]


@pytest.mark.parametrize("like, seconds, account", [
    (0.4, 1.2, "room-alex"), (0.4, 2.0, "room-someone"), (0.2, 1.2, "room-someone"), (0.2, 0.5, "room-someone")])
def test_a_weak_match_stays_only_when_it_is_short_and_still_like_the_last_person(picker, like, seconds, account):
    x = np.zeros(int(16000 * seconds), "<i2")
    x[:4] = np.array([like, 0, 0, (1 - like**2) ** 0.5]) * 8000
    assert picks(picker, said("alex"), x.tobytes()) == ["room-alex", account]


def test_a_short_reply_nearly_as_much_like_somebody_else_stays_with_nobody(picker):
    x = np.zeros(8000, "<i2")
    x[:4] = np.array([0.72, 0, 0.69, 0]) * 8000
    assert picks(picker, said("alex"), x.tobytes()) == ["room-alex", "room-someone"]


def test_short_replies_do_not_make_the_hold_last_longer(picker):
    picks(picker, said("alex"))
    for at, account in ((50, "room-alex"), (100, "room-someone")):
        picker.now[0] = at
        assert picks(picker, said("alex", 0.5)) == [account]


def test_a_check_that_fails_makes_the_voice_unknown_and_forgets_who_it_was(picker):
    picks(picker, said("alex"))
    good, picker._embed = picker._embed, lambda x: 1 / 0
    assert picks(picker, said("alex")) == ["room-someone"]
    picker._embed = good
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]


def test_an_enrolled_voice_without_an_account_is_unknown_and_an_account_needs_a_voice(picker):
    p = VoicePicker(embed, picker._store, {"alex": "room-alex"}, "room-someone", policy=Policy(threshold=0.6))
    assert picks(p, said("sam")) == ["room-someone"]
    with pytest.raises(ValueError, match="nora"):
        VoicePicker(embed, picker._store, {"nora": "room-nora"}, "room-someone")


def test_learning_leaves_out_silence_and_needs_speech():
    store, loud = ProfileStore(), np.full(16000 * 7, 0.1, dtype=np.float32)
    assert learn(store, "alex", Role.ADULT, [loud, np.zeros(16000 * 5, dtype=np.float32)], embed) == 7
    assert store.roles == {"alex": Role.ADULT}
    with pytest.raises(ValueError, match="no speech"):
        learn(store, "sam", Role.ADULT, [np.zeros(16000 * 5, dtype=np.float32)], embed)


def test_the_picker_tells_how_it_knows_or_why_it_does_not(picker):
    def after(clip):
        picks(picker, clip)
        known = picker.known_by
        assert known.saved == ("alex", "kid", "sam")
        return known.how, known.why, known.nearest

    def like(alex, sam):
        x = np.zeros(32000, "<i2")
        x[:4] = np.array([alex, sam, 0, (1 - alex**2 - sam**2) ** 0.5]) * 8000
        return x.tobytes()

    assert after(said("alex", 0.5)) == ("none", "too_short", "alex")
    assert after(said("alex")) == ("voice", "", "")
    assert after(said("alex", 0.5)) == ("short_reply", "", "")
    assert after(like(0.4, 0)) == ("none", "not_alike", "alex")
    assert after(said("guest")) == ("none", "not_alike", "")
    assert after(said("alex or kid")) == ("none", "between_two", "")
    assert after(like(0.7, 0.7)) == ("none", "between_two", "")  # two adults
    assert after(like(0.2, 0)) == ("none", "not_alike", "")  # nearest to Alex, but by chance
    picker._embed = lambda x: 1 / 0
    assert after(said("alex")) == ("none", "failed", "")


@pytest.mark.parametrize("clip", [said("sam"), said("sam", 0.5)])
def test_a_voice_that_is_nobodys_of_this_device_is_not_called_recognized_or_named(picker, clip):
    p = VoicePicker(embed, picker._store, {"alex": "room-alex"}, "room-someone", policy=Policy(threshold=0.6))
    assert picks(p, said("sam"), clip) == ["room-someone"] * 2
    assert (p.known_by.how, p.known_by.nearest, p.known_by.saved) == ("none", "", ("alex",))
