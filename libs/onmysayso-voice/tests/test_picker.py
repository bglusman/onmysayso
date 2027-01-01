"""Who is speaking at a shared microphone. The "voices" are directions; the embedder reads them from the first samples."""

import asyncio

import numpy as np
import pytest

from onmysayso_voice.speakerid.picker import SENSITIVITY, VoicePicker, learn
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role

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


def weak(seconds, much, other="guest"):
    """A turn that is this much like Alex, and otherwise like ``other``."""
    x = np.zeros(int(16000 * seconds), "<i2")
    x[:4] = np.array([much, 0, 0, 0]) * 8000 + np.array(VOICES[other]) * (1 - much**2) ** 0.5 * 8000
    return x.tobytes()


def test_short_turns_after_a_match_stay_with_that_person_however_weak(picker):
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]  # nobody was recognized yet
    assert picks(picker, said("alex")) == ["room-alex"] and picker.certain
    for clip in (said("alex", 0.5), weak(1.2, 0.21), weak(1.1, 0.0), weak(0.6, 0.1), weak(1.2, 0.21)):
        assert picks(picker, clip) == ["room-alex"]
        assert picker.known_by.how == "session" and not picker.certain


@pytest.mark.parametrize("like, stays", [(0.5, True), (0.2, True), (0.1, False)])
def test_a_longer_turn_ends_it_only_when_it_is_clearly_unlike_that_person(picker, like, stays):
    after = said("alex", 0.5)
    assert picks(picker, said("alex"), weak(3.0, like), after) == ["room-alex"] + ["room-alex" if stays else "room-someone"] * 2
    assert picker.known_by.how == ("session" if stays else "none")


def test_every_turn_can_be_judged_whatever_its_length(picker):
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), judge_s=0)
    assert picks(p, said("alex"), weak(0.6, 0.2), weak(0.6, 0.1)) == ["room-alex", "room-alex", "room-someone"]


def test_another_voice_that_reaches_the_limit_takes_over(picker):
    assert picks(picker, said("alex"), said("kid"), weak(1.2, 0.0)) == ["room-alex", "room-kid", "room-kid"]


def test_a_very_short_turn_that_is_clearly_another_voice_ends_it_and_is_nobodys(picker):
    assert picks(picker, said("alex"), said("kid", 0.5), said("alex", 0.5)) == ["room-alex", "room-someone", "room-someone"]


def blend(seconds, **much):
    """Exactly this much like each of these, and otherwise like nobody."""
    v = np.array([much.get(n, 0) for n in ("alex", "sam", "kid")], dtype=float)
    x = np.zeros(int(16000 * seconds), "<i2")
    x[:4] = np.array([*v, (1 - v @ v) ** 0.5]) * 8000
    return x.tobytes()


@pytest.mark.parametrize("seconds", [0.6, 1.2, 3.0])
@pytest.mark.parametrize("much, stays", [
    ({"kid": 0.55, "alex": 0.52}, False), ({"kid": 0.5, "alex": 0.5}, False), ({"sam": 0.55, "alex": 0.52}, False),
    ({"kid": 0.7, "sam": 0.68, "alex": 0.2}, False),  # two others, and neither ahead
    ({"kid": 0.52, "alex": 0.55}, True), ({"kid": 0.38, "alex": 0.2}, True), ({"alex": 0.2}, True)])  # less like Alex, and nobody fits better
def test_a_turn_as_much_like_another_saved_voice_is_nobodys_and_ends_the_session(picker, seconds, much, stays):
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.4))
    assert picks(p, said("alex"), blend(seconds, **much)) == ["room-alex", "room-alex" if stays else "room-someone"]
    assert (p._last is not None) == stays


def test_it_lasts_from_the_last_turn_of_that_person_and_ends_after_a_pause(picker):
    picks(picker, said("alex"))
    for at, account in ((170, "room-alex"), (340, "room-alex"), (520, "room-someone"), (521, "room-someone")):
        picker.now[0] = at
        assert picks(picker, weak(1.2, 0.3)) == [account]


@pytest.mark.parametrize("level", SENSITIVITY)
@pytest.mark.parametrize("seconds", [0.9, 3.0])
@pytest.mark.parametrize("other, much, sure", [("kid", 0.52, False), ("sam", 0.52, False), ("kid", 0.4, True)])
def test_a_close_call_stays_with_the_person_who_fits_best_but_is_not_sure(picker, level, seconds, other, much, sure):
    limits = SENSITIVITY[level]
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=limits.threshold, margin=limits.margin), keep_s=limits.keep_s,
                    stay_threshold=limits.stay_threshold, judge_s=limits.judge_s, close_call_ends=limits.close_call_ends, clock=lambda: 7.0)
    p._last = "alex", 5.0
    ends = level == "strict" and other == "kid" and not sure  # it may be a child after an adult
    assert picks(p, blend(seconds, alex=0.55, **{other: much})) == ["room-someone" if ends else "room-alex"]
    if sure and seconds > 1:
        assert p.certain
    else:
        assert not p.certain and p.known_by.nearest == ("alex" if sure else "")
        assert p._last == (None if ends else ("alex", 7.0 if sure else 5.0))  # nor does it make the session last longer


@pytest.mark.parametrize("level", SENSITIVITY)
@pytest.mark.parametrize("seconds", [0.9, 3.0])
@pytest.mark.parametrize("alex, other, much", [(a, o, a - 0.01) for a in (0.27, 0.3, 0.39, 0.45, 0.49, 0.7) for o in ("kid", "sam")] + [(0.38, "kid", 0.6), (0.29, "kid", 0.295)])
def test_a_near_tie_is_unsure_however_high_or_low_the_scores(picker, level, seconds, alex, other, much):
    limits = SENSITIVITY[level]
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=limits.threshold, margin=limits.margin), keep_s=limits.keep_s,
                    stay_threshold=limits.stay_threshold, judge_s=limits.judge_s, close_call_ends=limits.close_call_ends, clock=lambda: 7.0)
    p._last = "alex", 5.0
    got = picks(p, blend(seconds, alex=alex, **{other: much}))
    if much == 0.6 and seconds > 1:
        assert got == ["room-kid"] and p.certain
    elif much == 0.6 or (level == "strict" and other == "kid"):
        assert got == ["room-someone"] and p._last is None
    else:
        assert got == ["room-alex"] and p._last == ("alex", 5.0)
        assert (p.known_by.how, p.known_by.nearest, p.certain) == ("session", "", False)


def test_an_adults_voice_near_a_childs_does_not_end_the_childs_session(picker):
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.5, margin=0.1), judge_s=0, close_call_ends=True)
    assert picks(p, said("kid"), blend(0.9, kid=0.55, alex=0.52)) == ["room-kid"] * 2 and p.known_by.nearest == ""


def test_turns_that_do_not_sound_most_like_that_person_do_not_make_it_last_longer(picker):
    picks(picker, said("alex"))
    for at, much, account in ((100, 0.0, "room-alex"), (179, 0.2, "room-alex"), (300, 0.1, "room-alex"), (358, 0.0, "room-alex"), (360, 0.0, "room-someone")):
        picker.now[0] = at
        assert picks(picker, weak(1.2, much)) == [account], at


def test_there_is_no_session_while_the_core_does_not_know_them(picker):
    known = [False]
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), sessions=lambda: known[0])
    assert picks(p, said("alex"), said("alex", 0.5)) == ["room-alex", "room-someone"]
    known[0] = True
    assert picks(p, said("alex"), said("alex", 0.5)) == ["room-alex", "room-alex"]


def test_it_can_be_turned_off_and_ended(picker):
    picks(picker, said("alex"))
    picker.end_session()
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), keep_s=0)
    assert picks(p, said("alex"), said("alex", 0.5)) == ["room-alex", "room-someone"]


@pytest.mark.parametrize("clip, nearest", [(weak(1.2, 0.22), "alex"), (weak(1.2, 0.1), ""), (weak(1.2, 0.4, "kid"), "")])
def test_a_session_turn_tells_whether_it_sounds_most_like_that_person(picker, clip, nearest):
    """Enough to confirm something with. Not by chance (0.1), and not when it is more like somebody else."""
    p = VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.95))
    assert picks(p, said("alex"), clip) == ["room-alex"] * 2
    assert (p.known_by.how, p.known_by.nearest) == ("session", nearest)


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
    assert picker.too_short is True
    assert after(said("alex")) == ("voice", "", "")
    assert picker.too_short is False
    assert after(said("alex", 0.5)) == ("session", "", "alex")
    assert picker.too_short is True
    assert after(like(0.2, 0.0)) == ("session", "", "alex")
    assert picker.too_short is False
    picker.end_session()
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


# -- unclear turns that add up --------------------------------------------------------------------------------


def mean(x):
    """A voice that is the average of what is heard, so that sounds can be added."""
    return x[: len(x) // 4 * 4].reshape(-1, 4).mean(0).astype(np.float64)


def like(seconds=1.2, **much):
    v = np.array([much.get(n, 0) for n in ("alex", "sam", "kid", "guest")], dtype=float)
    return np.tile((v * 8000).astype("<i2"), int(16000 * seconds) // 4).tobytes()


@pytest.fixture
def adding(picker):
    picker._embed = mean
    return picker


HALF_A, HALF_B = like(1.6, alex=0.55, guest=0.83), like(1.6, alex=0.55, guest=-0.83)  # each unclear, together Alex


def test_two_unclear_turns_together_are_recognized_but_not_for_certain(adding):
    assert picks(adding, HALF_A, HALF_B) == ["room-someone", "room-alex"]
    assert adding.known_by.how == "voice" and not adding.certain
    adding._last = None
    assert picks(adding, HALF_B) == ["room-someone"]  # what was added is used up


def test_turns_together_need_at_least_what_one_turn_needs(adding):
    p = VoicePicker(mean, adding._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.7, margin=0.2))
    assert (p._joined.threshold, p._joined.margin) == (0.7, 0.2)


@pytest.mark.parametrize("between, wait", [((like(sam=1),), 0), ((like(alex=1),), 0), ((like(alex=0.7, kid=0.7),), 0), ((), 60)])
def test_what_was_said_before_does_not_count_after_a_recognized_turn_or_a_long_wait(adding, between, wait):
    picks(adding, HALF_A, *between)
    adding._last = None  # what is left is the sound
    adding.now[0] = wait
    assert picks(adding, HALF_B) == ["room-someone"]


@pytest.mark.parametrize("off", [{"keep_s": 0}, {"sessions": lambda: False}])
def test_unclear_turns_do_not_add_up_when_every_turn_is_judged_by_itself(adding, off):
    p = VoicePicker(mean, adding._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), **off)
    assert picks(p, HALF_A, HALF_B) == ["room-someone"] * 2 and not p._unclear


@pytest.mark.parametrize("bad", [{"alex": np.nan, "sam": 0.1, "kid": 0.1}, {"alex": 0.5, "sam": np.nan, "kid": 0.1}, {"alex": np.inf, "sam": 0.1, "kid": 0.1}])
def test_scores_that_are_no_numbers_end_the_session_and_are_nobodys(picker, monkeypatch, bad):
    picks(picker, said("alex"))
    with monkeypatch.context() as m:
        m.setattr(picker._store, "scores", lambda mark: bad)
        assert picks(picker, said("alex", 0.5)) == ["room-someone"]
    assert picks(picker, said("alex", 0.5)) == ["room-someone"]


def test_a_check_that_fails_drops_what_was_said_before(adding):
    picks(adding, HALF_A)
    good, adding._embed = adding._embed, lambda x: 1 / 0
    picks(adding, HALF_B)
    adding._embed = good
    assert picks(adding, HALF_B) == ["room-someone"]


@pytest.mark.parametrize("last", [like(0.4, alex=0.2, guest=-0.98), like(0.4, alex=0.4, sam=0.5, guest=-0.77)])
def test_somebody_else_does_not_pass_on_what_was_said_before_them(adding, last):
    """Together these are Alex. The last one alone is nothing like Alex, or more like Sam."""
    assert picks(adding, like(3, alex=0.59, guest=0.81), last) == ["room-someone"] * 2


def test_only_the_last_two_unclear_turns_are_kept_and_the_joined_limit_is_its_own(adding):
    for n in (1.1, 1.2, 1.3, 1.4):
        picks(adding, like(n, guest=1))
    assert [round(len(x) / 16000, 1) for x, _ in adding._unclear] == [1.3, 1.4]
    strict = VoicePicker(mean, adding._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.6), joined=Policy(threshold=1.01))
    assert picks(strict, HALF_A, HALF_B) == ["room-someone"] * 2


def test_turns_that_add_up_start_a_session_too(adding):
    assert picks(adding, HALF_A, HALF_B, like(0.5, guest=1)) == ["room-someone", "room-alex", "room-alex"]
    assert adding.known_by.how == "session" and adding.known_by.nearest == ""


def test_the_turn_that_ends_a_session_can_add_up_with_the_next_one(adding):
    assert picks(adding, like(alex=1), like(3, sam=0.55, alex=-0.83)) == ["room-alex", "room-someone"]
    assert picks(adding, like(3, sam=0.55, alex=0.45, guest=0.7)) == ["room-sam"]


def test_ending_a_session_drops_what_was_unclear(adding):
    picks(adding, HALF_A)
    adding.end_session()
    assert picks(adding, HALF_B) == ["room-someone"]


@pytest.mark.parametrize("kid, account", [(0.44, "room-someone"), (0.41, "room-someone"), (0.3, "room-alex")])
def test_the_last_turn_of_several_must_itself_be_ahead_of_every_other_voice(adding, kid, account):
    adding._policy = Policy(threshold=0.5)
    adding._joined = Policy(threshold=0.5)
    first = like(1.6, alex=0.49, guest=0.87)
    assert picks(adding, first, like(0.9, alex=0.45, kid=kid, guest=-(1 - 0.45**2 - kid**2) ** 0.5)) == ["room-someone", account]


def test_deferred_pick_holds_session_and_unclear_audio_until_commit_or_discard(adding):
    import asyncio

    assert picks(adding, HALF_A) == ["room-someone"]
    assert len(adding._unclear) == 1
    assert asyncio.run(adding.pick(HALF_B, defer=True)) == "room-alex"
    assert adding._last is None and len(adding._unclear) == 1
    adding.discard_pick()
    assert adding._last is None and len(adding._unclear) == 1
    assert asyncio.run(adding.pick(HALF_B, defer=True)) == "room-alex"
    adding.commit_pick()
    assert adding._last is not None and adding._last[0] == "alex" and adding._unclear == []
    # Exception during deferred pick must not wipe existing session until committed.
    good, adding._embed = adding._embed, lambda x: 1 / 0
    try:
        assert asyncio.run(adding.pick(HALF_B, defer=True)) == "room-someone"
        assert adding._last is not None and adding._last[0] == "alex"
        adding.discard_pick()
        assert adding._last is not None and adding._last[0] == "alex"
    finally:
        adding._embed = good


def test_asking_whose_voice_it_clearly_is_changes_nothing(picker):
    """Asked between two turns. An introduction goes on what the last turn was: this must not be in its place."""
    picks(picker, said("alex"))
    before = picker.certain, picker.alike, picker.known_by, picker._last, list(picker._unclear)
    assert [asyncio.run(picker.clearly(c)) for c in (said("sam"), said("alex"), said("guest"), said("alex", 0.5), b"")] == [
        "room-sam", "room-alex", None, None, None]  # also not "still the one from before"
    assert (picker.certain, picker.alike, picker.known_by, picker._last, list(picker._unclear)) == before


def test_clearly_returns_none_for_a_close_pair():
    # Two voices close enough to be in close_pairs (an overlapping clip), with a probe strictly between margin (0.05)
    # and 2*margin (0.10): decide() alone returns "adult_a", so only the unclear_pair check makes clearly() return None.
    store = ProfileStore()
    store.enroll("adult_a", Role.ADULT, [np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])])
    store.enroll("child_b", Role.CHILD, [np.array([0.99, 0.141067, 0.0, 0.0]), np.array([0.85, 0.526783, 0.0, 0.0])])

    def embed(x: np.ndarray) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0])

    picker = VoicePicker(embed, store, {"adult_a": "acct-a", "child_b": "acct-b"}, "acct-unknown",
                         policy=Policy(threshold=0.4, margin=0.05))
    assert "adult_a" in picker.close_pairs
    scores = store.scores(embed(np.zeros(1)))
    assert 0.05 < scores["adult_a"] - scores["child_b"] < 0.10
    assert asyncio.run(picker.clearly(said("alex"))) is None


# -- C: voice collision detection, close-pair handling, and relaxed first-turn guard ----------------------------------

def test_collision_detection_uses_clips_not_only_means(tmp_path):
    from onmysayso_voice.speakerid.policy import find_collisions

    store = ProfileStore()
    a1 = np.array([1.0, 0.0, 0.0, 0.0])
    # B's mean is well apart from A, yet one clip of B overlaps A closely (score >= 0.4 and within margin).
    b_near = np.array([0.75, 0.66, 0.0, 0.0])
    b_far = np.array([0.0, 0.8, 0.6, 0.0])
    b_far2 = np.array([0.0, 0.6, 0.8, 0.0])
    store.enroll("a", Role.ADULT, [a1, a1])
    store.enroll("b", Role.ADULT, [b_near, b_far, b_far2, b_far])
    policy = Policy(threshold=0.4, margin=0.05)
    found = find_collisions(store, policy)
    assert len(found) == 1 and found[0].kind == "close" and (found[0].a, found[0].b) == ("a", "b")
    assert found[0].b_as_a > 0.0
    # Round-trip save/load preserves clip embeddings.
    path = tmp_path / "voices.npz"
    store.save(path)
    loaded = ProfileStore.load(path)
    assert find_collisions(loaded, policy) == found
    # Indistinguishable pair.
    store.enroll("c", Role.ADULT, [a1, a1])
    cols = find_collisions(store, policy)
    assert any(c.kind == "indistinguishable" and {c.a, c.b} == {"a", "c"} for c in cols)
    # Orthogonal voice is apart.
    store.enroll("d", Role.ADULT, [np.array([0.0, 0.0, 0.0, 1.0])])
    assert not any("d" in (c.a, c.b) for c in find_collisions(store, policy))
    # Forget removes clips too.
    store.forget("c")
    assert "c" not in store._clips


def test_close_pair_requires_double_margin_and_protects_child_from_parent_rights():
    store = ProfileStore()
    parent = np.array([1.0, 0.0, 0.0, 0.0])
    kid_near = np.array([0.75, 0.66, 0.0, 0.0])
    kid_far = np.array([0.0, 0.8, 0.6, 0.0])
    store.enroll("parent", Role.ADULT, [parent, parent])
    store.enroll("junior", Role.CHILD, [kid_near, kid_far, kid_far])
    p = VoicePicker(embed, store, {"parent": "room-parent", "junior": "room-junior"}, "room-someone",
                    policy=Policy(threshold=0.4, margin=0.05))
    assert "junior" in p._close_pairs.get("parent", ())
    # Parent leads junior by 0.08 (> margin 0.05, < 2*margin 0.10): MUST be between_two / unknown!
    x = np.zeros(32000, "<i2")
    x[:4] = np.array([0.80, 0.59, 0.0, 0.0]) * 8000
    assert picks(p, x.tobytes()) == ["room-someone"]
    assert p.known_by.why == "between_two" and set(p.known_by.between) == {"junior", "parent"}
    # Clearly ahead (>= 2*margin): recognized normally.
    xp = np.zeros(32000, "<i2")
    xp[:4] = parent * 8000
    assert picks(p, xp.tobytes()) == ["room-parent"]
    # Personal device with only parent in accounts has no collision ambiguity.
    solo = VoicePicker(embed, store, {"parent": "room-parent"}, "room-someone",
                       policy=Policy(threshold=0.4, margin=0.05))
    assert not solo._close_pairs
    assert picks(solo, x.tobytes()) == ["room-parent"]


def test_relaxed_first_turn_waits_for_more_speech_and_keeps_balanced_strict_defaults():
    assert SENSITIVITY["balanced"].threshold == 0.4 and SENSITIVITY["balanced"].margin == 0.05
    assert SENSITIVITY["strict"].threshold == 0.5 and SENSITIVITY["strict"].margin == 0.1
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0, 0.0, 0.0])])
    lim = SENSITIVITY["relaxed"]
    p = VoicePicker(mean, store, {"alex": "room-alex"}, "room-someone",
                    policy=Policy(threshold=lim.threshold, margin=lim.margin),
                    keep_s=lim.keep_s, stay_threshold=lim.stay_threshold, judge_s=lim.judge_s,
                    short_threshold=lim.short_threshold,
                    joined=Policy(threshold=lim.joined_threshold, margin=lim.joined_margin))
    # First loose turn (score 0.35, above relaxed 0.3 but below joined 0.4) -> unknown!
    loose = like(1.6, alex=0.35, guest=0.93)
    assert picks(p, loose) == ["room-someone"]
    assert p.known_by.why == "not_alike" and p.known_by.nearest == "alex"
    # Second agreeing loose turn (each < 0.4, together > 0.4) -> accepted with certain=False.
    more = like(1.6, alex=0.38, guest=-0.92)
    assert picks(p, more) == ["room-alex"]
    assert not p.certain


def test_close_pair_joined_turns_still_require_double_margin():
    store = ProfileStore()
    parent = np.array([1.0, 0.0, 0.0, 0.0])
    kid_near = np.array([0.75, 0.66, 0.0, 0.0])
    kid_far = np.array([0.0, 0.8, 0.6, 0.0])
    store.enroll("parent", Role.ADULT, [parent, parent])
    store.enroll("junior", Role.CHILD, [kid_near, kid_far, kid_far])
    p = VoicePicker(embed, store, {"parent": "room-parent", "junior": "room-junior"}, "room-someone",
                    policy=Policy(threshold=0.4, margin=0.05),
                    joined=Policy(threshold=0.5, margin=0.05),
                    short_threshold=0.3)
    # Two short/unclear turns where parent leads junior by 0.07 (> margin 0.05, < 2*margin 0.10).
    x = np.zeros(12000, "<i2")
    x[:4] = np.array([0.80, 0.59, 0.0, 0.0]) * 8000
    assert picks(p, x.tobytes()) == ["room-someone"]
    assert picks(p, x.tobytes()) == ["room-someone"]
    assert p.known_by.why == "between_two" and set(p.known_by.between) == {"junior", "parent"}


def test_close_pair_open_session_uses_double_margin_in_could_be():
    store = ProfileStore()
    parent = np.array([1.0, 0.0, 0.0, 0.0])
    kid_near = np.array([0.75, 0.66, 0.0, 0.0])
    kid_far = np.array([0.0, 0.8, 0.6, 0.0])
    store.enroll("parent", Role.ADULT, [parent, parent])
    store.enroll("junior", Role.CHILD, [kid_near, kid_far, kid_far])
    p = VoicePicker(embed, store, {"parent": "room-parent", "junior": "room-junior"}, "room-someone",
                    policy=Policy(threshold=0.4, margin=0.05))
    # Establish parent's open session clearly.
    xp = np.zeros(32000, "<i2")
    xp[:4] = parent * 8000
    assert picks(p, xp.tobytes()) == ["room-parent"]
    # Follow-up below threshold (0.35 parent, ~0.28 junior -> gap ~0.07, > margin 0.05 but < 2*margin 0.10).
    low = np.zeros(32000, "<i2")
    low[:4] = np.array([0.35, 0.214, 0.0, 0.912]) * 8000
    # Compute exact score vector directly via _could_be as well.
    scores = store.scores(np.array([0.35, 0.214, 0.0, 0.912]))
    assert "junior" in p._could_be("parent", scores)
    assert picks(p, low.tobytes()) == ["room-someone"]
    assert p.known_by.how == "none" and p.known_by.why == "between_two" and p.known_by.nearest == ""
    assert set(p.known_by.between) == {"junior", "parent"}


def test_relaxed_guard_depends_only_on_open_session_of_same_person():
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0, 0.0, 0.0])])
    store.enroll("sam", Role.ADULT, [np.array([0.0, 1.0, 0.0, 0.0])])
    lim = SENSITIVITY["relaxed"]
    now = [0.0]
    p = VoicePicker(mean, store, {"alex": "room-alex", "sam": "room-sam"}, "room-someone",
                    policy=Policy(threshold=lim.threshold, margin=lim.margin),
                    keep_s=lim.keep_s, stay_threshold=lim.stay_threshold, judge_s=lim.judge_s,
                    short_threshold=lim.short_threshold,
                    joined=Policy(threshold=lim.joined_threshold, margin=lim.joined_margin),
                    clock=lambda: now[0])
    # Alex speaks clearly, opening Alex's session.
    assert picks(p, like(2.0, alex=0.9, guest=0.4)) == ["room-alex"]
    # Someone else (matching Sam weakly at 0.35 < joined 0.4) right after Alex MUST still wait!
    assert picks(p, like(2.0, sam=0.35, guest=0.93)) == ["room-someone"]
    assert p.known_by.why == "not_alike"
    # Even a day later, Alex's old session is expired so a loose 0.35 turn for Alex MUST wait too!
    assert picks(p, like(2.0, alex=0.9, guest=0.4)) == ["room-alex"]
    now[0] += 86400.0
    assert picks(p, like(2.0, alex=0.35, guest=0.93)) == ["room-someone"]
    # Within an open session of the SAME person (Alex), a 0.35 turn IS accepted.
    assert picks(p, like(2.0, alex=0.9, guest=0.4)) == ["room-alex"]
    now[0] += 10.0
    assert picks(p, like(2.0, alex=0.35, guest=0.93)) == ["room-alex"]


def test_collision_detection_scores_per_print_and_ignores_single_outlier(tmp_path):
    from onmysayso_voice.speakerid.policy import _unit, find_collisions

    rng = np.random.default_rng(123)
    dim = 64

    def with_cos(base: np.ndarray, c: float) -> np.ndarray:
        noise = _unit(rng.normal(size=dim))
        noise = _unit(noise - float(noise @ base) * base)
        return _unit(c * base + np.sqrt(1 - c * c) * noise)

    a = _unit(rng.normal(size=dim))
    b = with_cos(a, 0.35)
    mic_dirs = [_unit(rng.normal(size=dim)) for _ in range(2)]
    store = ProfileStore()
    for name, center in (("a", a), ("b", b)):
        for m in range(2):
            mc = _unit(0.85 * center + 0.52 * mic_dirs[m])
            embs = [with_cos(mc, 0.78) for _ in range(16)]
            if name == "b" and m == 0:
                embs[0] = with_cos(a, 0.80)  # 1 stray outlier in 32 clips (3.1%)
            store.enroll(name, Role.ADULT, embs, add=(m > 0))
    policy = Policy(threshold=0.5, margin=0.1)
    assert find_collisions(store, policy) == []
    # Round-trip save/load preserves per-print clip_groups.
    path = tmp_path / "voices.npz"
    store.save(path)
    loaded = ProfileStore.load(path)
    assert len(loaded.clip_groups_of("b")) == 2
    assert find_collisions(loaded, policy) == []
    # When 4 of 32 clips (12.5% >= 10%) collide, the pair IS flagged as close.
    embs_bad = [with_cos(_unit(0.85 * b + 0.52 * mic_dirs[0]), 0.78) for _ in range(16)]
    for i in range(4):
        embs_bad[i] = with_cos(a, 0.80)
    store.enroll("b", Role.ADULT, embs_bad, add=False)
    store.enroll("b", Role.ADULT, [with_cos(_unit(0.85 * b + 0.52 * mic_dirs[1]), 0.78) for _ in range(16)], add=True)
    cols = find_collisions(store, policy)
    assert len(cols) == 1 and cols[0].kind == "close"


def test_non_close_ambiguous_pair_reports_between_voices():
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0, 0.0, 0.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.0, 1.0, 0.0, 0.0])])
    p = VoicePicker(embed, store, {"alex": "room-alex", "kid": "room-kid"}, "room-someone",
                    policy=Policy(threshold=0.4, margin=0.05))
    x = np.zeros(32000, "<i2")
    x[:4] = np.array([0.65, 0.63, 0.42, 0.0]) * 8000
    assert picks(p, x.tobytes()) == ["room-someone"]
    assert p.known_by.why == "between_two" and set(p.known_by.between) == {"alex", "kid"}


def test_unrelated_low_self_consistency_voice_not_flagged_indistinguishable():
    """Two voices whose cross scores stay well below threshold with 0% confusion are not indistinguishable."""
    from onmysayso_voice.speakerid.policy import _unit, find_collisions

    # Orthogonal-ish weak-consistency voice vs another voice: cross scores ~0.20 (< threshold 0.5), 0 confused clips.
    a = _unit(np.array([1.0, 0.0, 0.0, 0.0]))
    b1 = _unit(np.array([0.20, 0.98, 0.0, 0.0]))
    b2 = _unit(np.array([0.20, 0.0, 0.98, 0.0]))
    b3 = _unit(np.array([0.20, 0.0, 0.0, 0.98]))
    store = ProfileStore()
    store.enroll("alpha", Role.ADULT, [a, a, a])
    store.enroll("beta", Role.ADULT, [b1, b2, b3])
    policy = Policy(threshold=0.5, margin=0.05)
    assert find_collisions(store, policy) == []


def test_people_named_as_sounding_alike_need_twice_the_margin_though_their_saved_voices_look_apart(picker):
    def made(**more):
        return VoicePicker(embed, picker._store, ACCOUNTS, "room-someone", policy=Policy(threshold=0.4, margin=0.05), keep_s=0, **more)

    narrow, wide = blend(3.0, alex=0.60, sam=0.52), blend(3.0, alex=0.65, sam=0.52)
    plain, named = made(), made(sounds_alike=[("alex", "sam")])
    assert plain.close_pairs == {} and picks(plain, narrow) == ["room-alex"]  # off unless it is asked for
    assert named.close_pairs == {"alex": ("sam",), "sam": ("alex",)}
    assert picks(named, narrow) == ["room-someone"]
    assert named.known_by.why == "between_two" and named.known_by.between == ("alex", "sam")
    assert picks(named, wide, blend(3.0, alex=0.60, kid=0.52)) == ["room-alex"] * 2  # clearly ahead; and the others as before


def test_naming_people_as_alike_only_adds_to_what_the_saved_voices_show():
    store = ProfileStore()
    for name, v in (("parent", [1.0, 0, 0, 0]), ("junior", [0.99, 0.14, 0, 0]), ("guest", [0, 0, 1.0, 0])):
        store.enroll(name, Role.ADULT, [np.array(v)] * 2)
    accounts = {n: f"room-{n}" for n in ("parent", "junior", "guest")}
    p = VoicePicker(embed, store, accounts, "room-someone", sounds_alike=[("parent", "guest", "not-saved-yet")])
    assert p.close_pairs == {"guest": ("parent",), "junior": ("parent",), "parent": ("guest", "junior")}
