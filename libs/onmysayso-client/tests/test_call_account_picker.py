"""Tests for CallAccountPicker unrecognized-voice handling in calls (issue 57)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from onmysayso_client.hearing import CallAccountPicker
from onmysayso_client.people import People, build_people_wiring, check_people
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.embedders import ModelMissing, load_embedder
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, VoiceChannel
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


async def test_without_a_voice_model_every_voice_is_unknown_and_the_call_rules_hold(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [np.array([1.0, 0.0])], channel=VoiceChannel.CALL)
    store.save(tmp_path / "voices.npz")
    people = People(tmp_path / "voices.npz", "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)

    picker, brain = build_people_wiring(people, "core", private=False, unknown_ceiling=Tier.RESTRICTED,
                                        channel=VoiceChannel.CALL, default_account_fallback=True)

    assert brain == "core" and "campplus" in picker.voice_problem and "NO VOICE RECOGNITION" in caplog.text
    caller = Speaker("k-kael", Tier.ADULT)
    # who starts with the wake phrase is their account's person, as with any voice that is not recognized
    assert await picker.pick(bytes(32000), default_speaker=caller) == "k-kael" and picker.ceiling is Tier.ADULT
    assert await picker.pick(bytes(32000), default_speaker=caller, followup=True) == "k-someone"
    assert picker.ceiling is Tier.RESTRICTED and picker.known_by.how == "none"


def test_the_missing_voice_model_is_named_with_its_folder_setting_and_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    people = People(tmp_path / "voices.npz", "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(people.profiles)
    with pytest.raises(ConfigError) as said:
        check_people(people)
    for part in ("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", str(tmp_path / "moved" / "sherpa-models"),
                 "HA_VENDOR_DIR, set to it", "https://github.com/k2-fsa/sherpa-onnx/releases/download/", "still starts"):
        assert part in str(said.value)
    monkeypatch.delenv("HA_VENDOR_DIR")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")
    with pytest.raises(ConfigError, match="not set, so the default"):
        check_people(people)


@pytest.mark.parametrize("model,name", [("wespeaker_resnet34", "wespeaker_en_voxceleb_resnet34.onnx"),
                                        ("ecapa", "voxceleb_ECAPA512.onnx"), ("redimnet2_b3", "repo")])
def test_every_voice_model_says_which_file_is_missing(tmp_path, monkeypatch, model, name):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path))
    with pytest.raises(ModelMissing, match=name):
        load_embedder(model)


def test_a_voice_model_that_will_not_load_for_another_reason_says_where_it_looks(tmp_path, monkeypatch):
    def broken(model):
        raise RuntimeError("no")

    monkeypatch.setattr("onmysayso_client.people.load_embedder", broken)
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path))
    people = People(tmp_path / "voices.npz", "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0)
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(people.profiles)
    with pytest.raises(ConfigError, match="RuntimeError.*HA_VENDOR_DIR"):
        check_people(people)
