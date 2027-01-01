"""Tests for CallAccountPicker unrecognized-voice handling in calls (issue 57)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People
from onmysayso_voice.speakerid.picker import SENSITIVITY, KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel
from onmysayso_voice.transport import Speaker


class _StubInner:
    accepts_defer = True

    def __init__(self, account: str, known_by: KnownBy, *, certain: bool = False, alike: bool = False) -> None:
        self._account = account
        self.known_by = known_by
        self.certain = certain
        self.alike = alike
        self.meeting_restricted = False

    async def pick(self, _pcm: bytes, **_kw: Any) -> str:
        return self._account


def _vec() -> np.ndarray:
    return np.ones(8, dtype=np.float32) / np.sqrt(8)


@pytest.mark.parametrize("channel", [VoiceChannel.CALL, VoiceChannel.HOUSE])
@pytest.mark.parametrize("caller_tier,unknown_ceiling,expected", [
    (Tier.ADULT, Tier.RESTRICTED, Tier.RESTRICTED),
    (Tier.ADULT, Tier.TEEN, Tier.TEEN),
    (Tier.ADULT, Tier.ADULT, Tier.ADULT),
    (Tier.TEEN, Tier.ADULT, Tier.TEEN),
    (Tier.RESTRICTED, Tier.ADULT, Tier.RESTRICTED),
])
def test_unrecognized_voice_gets_unknown_account_and_min_ceiling_on_followup(
    tmp_path: Path,
    channel: VoiceChannel,
    caller_tier: Tier,
    unknown_ceiling: Tier,
    expected: Tier,
) -> None:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_vec()], channel=channel)
    store.save(path)
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    picker = CallAccountPicker(_StubInner("k-someone", KnownBy("none", "not_alike")), people, unknown_ceiling=unknown_ceiling)
    picked = asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", caller_tier), followup=True))
    assert picked == "k-someone"
    assert picker.ceiling is expected


@pytest.mark.parametrize("caller_tier", [Tier.ADULT, Tier.TEEN, Tier.RESTRICTED])
def test_unrecognized_voice_with_wake_phrase_counts_as_account_owner(tmp_path: Path, caller_tier: Tier) -> None:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_vec()], channel=VoiceChannel.CALL)
    store.save(path)
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    picker = CallAccountPicker(_StubInner("k-someone", KnownBy("none", "not_alike")), people, unknown_ceiling=Tier.RESTRICTED)
    picked = asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", caller_tier), followup=False))
    assert picked == "k-kael"
    assert picker.ceiling is caller_tier


def test_followup_session_not_sounding_like_owner_gets_unknown_rights(tmp_path: Path) -> None:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_vec()], channel=VoiceChannel.CALL)
    store.save(path)
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    owner = Speaker("k-kael", Tier.ADULT)

    # Session that does NOT sound like Kael (e.g. TV right after Kael's wake): unknown + RESTRICTED.
    picker_tv = CallAccountPicker(_StubInner("k-kael", KnownBy("session", nearest=""), alike=False), people, unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_tv.pick(b"", default_speaker=owner, followup=True)) == "k-someone"
    assert picker_tv.ceiling is Tier.RESTRICTED

    # Session that still sounds like Kael: keeps Kael's account and ceiling.
    picker_kael = CallAccountPicker(_StubInner("k-kael", KnownBy("session", nearest="kael"), alike=True), people, unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_kael.pick(b"", default_speaker=owner, followup=True)) == "k-kael"
    assert picker_kael.ceiling is Tier.ADULT

    # Same unalike session with wake phrase / wake_word off (followup=False): keeps owner account.
    picker_wake = CallAccountPicker(_StubInner("k-kael", KnownBy("session", nearest=""), alike=False), people, unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_wake.pick(b"", default_speaker=owner, followup=False)) == "k-kael"
    assert picker_wake.ceiling is Tier.ADULT


def test_unlearned_caller_keeps_own_account_when_nobody_is_learned_for_calls(tmp_path: Path) -> None:
    path = tmp_path / "empty.npz"
    ProfileStore().save(path)
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)

    for why in ("nobody_saved", "not_alike"):
        picker = CallAccountPicker(_StubInner("k-someone", KnownBy("none", why)), people, unknown_ceiling=Tier.RESTRICTED)
        picked = asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT)))
        assert picked == "k-kael"
        assert picker.ceiling is Tier.ADULT


def test_missing_or_corrupt_profile_store_fails_closed(tmp_path: Path) -> None:
    missing = tmp_path / "missing.npz"
    people_missing = People(missing, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    picker_missing = CallAccountPicker(_StubInner("k-someone", KnownBy("none", "failed")), people_missing, unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_missing.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT))) == "k-someone"
    assert picker_missing.ceiling is Tier.RESTRICTED

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not-an-npz")
    people_corrupt = People(corrupt, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    picker_corrupt = CallAccountPicker(_StubInner("k-someone", KnownBy("none", "failed")), people_corrupt, unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_corrupt.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT))) == "k-someone"
    assert picker_corrupt.ceiling is Tier.RESTRICTED


# -- people who sound alike ---------------------------------------------------------------------------------------------

VOICES = {"alex": ([1.0, 0, 0, 0], Role.ADULT), "sam": ([0, 1.0, 0, 0], Role.ADULT), "kid": ([0, 0, 1.0, 0], Role.CHILD)}
ACCOUNTS = {n: f"k-{n}" for n in VOICES}


def _like(alex: float = 0.0, sam: float = 0.0, kid: float = 0.0, *, seconds: float = 2.0) -> bytes:
    """A turn exactly this much like each of them, and otherwise like nobody."""
    v = np.array([alex, sam, kid])
    x = np.zeros(int(16000 * seconds), "<i2")
    x[:4] = np.array([*v, max(0.0, 1 - float(v @ v)) ** 0.5]) * 8000
    return x.tobytes()


def _real(tmp_path: Path, *, alike: tuple[tuple[str, ...], ...] = (), level: str = "balanced", room: bool = False,
          unknown_ceiling: Tier = Tier.RESTRICTED, voices: dict[str, tuple[list[float], Role]] | None = None) -> Any:
    path, store = tmp_path / "voices.npz", ProfileStore()
    for name, (v, role) in (voices or VOICES).items():
        store.enroll(name, role, [np.array(v)] * 2, channel=VoiceChannel.CALL)
    store.save(path)
    limits = SENSITIVITY[level]
    inner = VoicePicker(lambda x: np.asarray(x[:4], float), store, {n: ACCOUNTS[n] for n in store.roles}, "k-someone",
                        policy=Policy(threshold=limits.threshold, margin=limits.margin), channel=VoiceChannel.CALL, sounds_alike=alike,
                        keep_s=limits.keep_s, stay_threshold=limits.stay_threshold, judge_s=limits.judge_s, close_call_ends=limits.close_call_ends,
                        short_threshold=limits.short_threshold, joined=Policy(threshold=limits.joined_threshold, margin=limits.joined_margin))
    people = People(path, "campplus", ACCOUNTS, "k-someone", limits.threshold, limits.margin, limits.keep_s, sounds_alike=alike)
    if room:
        return CeilingPicker(inner, people, private=True, unknown_ceiling=unknown_ceiling, turn_source=lambda: TurnSource.FOLLOWUP)
    return CallAccountPicker(inner, people, unknown_ceiling=unknown_ceiling)


def _turn(picker: Any, pcm: bytes, *, followup: bool = True) -> tuple[str, Any]:
    kw: dict[str, Any] = {} if isinstance(picker, CeilingPicker) else {"default_speaker": Speaker("k-alex", Tier.ADULT), "followup": followup}
    return asyncio.run(picker.pick(pcm, **kw)), picker.ceiling


@pytest.mark.parametrize("stranger", [_like(0.05, 0.02), _like(0.25, 0.2, seconds=3.0)])
def test_a_stranger_after_the_caller_gets_no_rights_from_people_being_named_as_alike(tmp_path: Path, stranger: bytes) -> None:
    for alike in ((), (("alex", "sam"),)):
        call = _real(tmp_path, alike=alike)
        assert _turn(call, _like(alex=1.0), followup=False) == ("k-alex", Tier.ADULT)
        assert _turn(call, stranger) == ("k-someone", Tier.RESTRICTED)


def test_in_a_call_a_turn_between_two_who_are_named_as_alike_has_the_rights_of_an_unknown_voice(tmp_path: Path) -> None:
    near = _like(0.60, 0.52)
    assert _turn(_real(tmp_path), near) == ("k-alex", Tier.ADULT)
    named = _real(tmp_path, alike=(("alex", "sam"),))
    assert _turn(named, near) == ("k-someone", Tier.RESTRICTED)
    assert named.known_by.why == "between_two" and named.known_by.between == ("alex", "sam") and not named.known_by.resembles
    assert _turn(named, _like(0.65, 0.52)) == ("k-alex", Tier.ADULT)  # clearly ahead


def test_between_two_whose_saved_voices_are_close_a_turn_must_sound_like_one_of_them(tmp_path: Path) -> None:
    close = {"alex": ([1.0, 0, 0, 0], Role.ADULT), "sam": ([0.99, 0.14, 0, 0], Role.ADULT)}
    call = _real(tmp_path, voices=close)
    assert _turn(call, _like(0.55, -0.75), followup=False) == ("k-alex", Tier.ADULT)
    assert _turn(call, _like(0.05, -0.02)) == ("k-someone", Tier.RESTRICTED)  # like neither
    assert call.known_by.why == "between_two"
    assert _turn(call, _like(0.7, 0.0)) == ("k-someone", Tier.ADULT)  # like both
    _turn(call, _like(0.55, -0.75))
    assert _turn(call, _like(0.05, -0.02), followup=False)[1] is Tier.ADULT  # the wake phrase speaks for the caller, as for any unclear voice
    assert call.known_by.why == "between_two" and not call.known_by.resembles


@pytest.mark.parametrize("room", [False, True])
@pytest.mark.parametrize("level", SENSITIVITY)
@pytest.mark.parametrize("sam", list(Role))
def test_naming_people_as_alike_never_gives_a_turn_more_rights(tmp_path: Path, room: bool, level: str, sam: Role) -> None:
    """The same conversations with and without it, for every kind of household rule about unknown voices."""
    rng, voices = np.random.default_rng(7), {**VOICES, "sam": (VOICES["sam"][0], sam)}
    much, lowered = [0.0, 0.05, 0.2, 0.3, 0.35, 0.4, 0.42, 0.45, 0.5, 0.55], 0
    for unknown_ceiling in Tier:
        pair = [_real(tmp_path, alike=a, level=level, room=room, unknown_ceiling=unknown_ceiling, voices=voices) for a in ((), (("alex", "sam"),))]
        for _ in range(15):
            for p in pair:
                p._inner.end_session()
            said = []
            for _ in range(4):
                scores = [float(x) for x in rng.choice(much, 3)]
                seconds, followup = float(rng.choice([0.6, 1.5, 3.0])), bool(rng.random() < 0.7)
                said.append((scores, seconds, followup))
                without, named = (_turn(p, _like(*scores, seconds=seconds), followup=followup)[1] for p in pair)
                assert named <= without, (unknown_ceiling, said)
                lowered += named < without
    assert lowered  # it did matter in some of them
