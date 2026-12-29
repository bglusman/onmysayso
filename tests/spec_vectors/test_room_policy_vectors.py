"""Checks the Dafny-generated ``room_policy`` vectors against the real satellite policy code."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from esphome_satellite.config import Config, People, RecordingSettings
from local_satellite.config import Config as LocalConfig
from local_satellite.config import RoomKind
from local_satellite.session import ConfigError, recording_check
from onmysayso_voice.speakerid.policy import Role, Tier
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as sv

ROOM_POLICY = sv.load("room_policy")

_TIER_MAP = {
    "adult": Tier.ADULT,
    "teen": Tier.TEEN,
    "restricted": Tier.RESTRICTED,
}
_ROLE_MAP = {
    "adult": Role.ADULT,
    "teen": Role.TEEN,
    "restricted": Role.CHILD,
}


def _make_cfg(i: dict[str, Any]) -> Config:
    private = i["room_kind"] == "private"
    has_people = bool(i["has_people"])
    person = i["person"]
    accounts: dict[str, str] = {}
    newcomers: dict[str, str] = {}
    children: tuple[str, ...] = ()
    if person is not None:
        if person["enrolled"]:
            accounts["p1"] = "acct-p1"
        else:
            newcomers["p1"] = "acct-p1"
        if person["is_child"]:
            children = ("p1",)
    if not accounts:
        accounts["other"] = "acct-other"
    people = (
        People(
            profiles=Path("/tmp/nonexistent-profiles.npz"),
            model="campplus",
            accounts=accounts,
            unknown="acct-unknown",
            threshold=0.5,
            margin=0.05,
            keep_s=0.0,
            stay_threshold=0.4,
            judge_s=0.0,
            short_threshold=0.6,
            joined_threshold=0.5,
            joined_margin=0.05,
            newcomers=newcomers,
            children=children,
        )
        if has_people
        else None
    )
    return Config(
        host="test-sat.local",
        port=6053,
        audio_port=0,
        key_env=None,
        wake_words={},
        room="living room",
        private=private,
        account="acct-unknown" if has_people else "acct-default",
        core=None,  # type: ignore[arg-type]
        stt=None,  # type: ignore[arg-type]
        stt_language="en",
        tts=None,  # type: ignore[arg-type]
        tts_voice=None,
        tts_sample_rate=24000,
        listen_s=7.0,
        conversation_max_s=300.0,
        unfinished_wait_s=0.8,
        vad_gain_db=15.0,
        vad_model=Path("/tmp/vad.onnx"),
        barge_in=False,
        barge_in_ms=0,
        barge_in_min_words=0,
        target_words=40,
        detail_words=120,
        stream_first_sentence=False,
        people=people,
        speaker=None,
        recording=RecordingSettings(consent=bool(i["consent"])),
        unknown_ceiling=_TIER_MAP[i["unknown_ceiling"]],
    )


def _check_real_recording_gate(tmp_path: Path, i: dict[str, Any]) -> bool:
    """Exercise the real ``local_satellite.session.recording_check`` directly."""
    local_cfg: Any = SimpleNamespace(
        kind=RoomKind(i["room_kind"]),
        wake="acoustic",
        account="acct-default",
        recording=RecordingSettings(consent=bool(i["consent"])),
    )
    env: dict[str, str] = {}
    if i["recording_requested"]:
        env[DIR_ENV] = str(tmp_path)
        env[ACCOUNT_ENV] = EVERYONE if i["recording_everyone"] else "acct-default"
    try:
        return recording_check(local_cfg, env)
    except ConfigError as exc:
        msg = str(exc).lower()
        # recording_check checks shared-room without EVERYONE before checking consent.
        if i["room_kind"] == "shared" and not i["recording_everyone"]:
            assert "shared" in msg or "*" in msg or "everyone" in msg, (
                f"unexpected ConfigError for shared room without everyone: {exc}"
            )
        elif not i["consent"]:
            assert "consent" in msg, f"unexpected ConfigError for missing consent: {exc}"
        else:
            pytest.fail(f"unexpected ConfigError for {i}: {exc}")
        return False


@pytest.mark.parametrize("vec", ROOM_POLICY, ids=sv.ids(ROOM_POLICY))
def test_room_policy_vector(vec: dict[str, Any], tmp_path: Path) -> None:
    i, want = vec["input"], vec["expected"]
    cfg = _make_cfg(i)
    if not i["has_people"]:
        got_tier = cfg.speakers()[0].ceiling
        # Verify local_satellite.config.Config.speaker() agrees for no-[people] rooms.
        local_room_cfg: Any = SimpleNamespace(account="acct-default", kind=RoomKind(i["room_kind"]))
        assert LocalConfig.speaker(local_room_cfg).ceiling is got_tier
    else:
        person = i["person"]
        roles: dict[str, Role] = {}
        if person is not None and person["has_role"]:
            roles["p1"] = _ROLE_MAP[person["role"]]
        acct = "acct-p1" if person is not None else "acct-unknown"
        got_tier = cfg.ceiling(acct, roles, recognized=bool(i["recognized"]))
        # Also verify Config.speakers(roles) caps people.unknown at unknown_ceiling and matches acct-p1 when recognized.
        by_acct = {s.identity: s.ceiling for s in cfg.speakers(roles)}
        assert by_acct["acct-unknown"] is cfg.unknown_ceiling
        if person is not None and i["recognized"]:
            assert by_acct["acct-p1"] is got_tier
    got_name = got_tier.name.lower()
    assert got_name == want["ceiling"], f"{vec['id']}: got {got_name}, want {want['ceiling']} for {i}"
    assert int(got_tier) == want["ceiling_rank"], f"{vec['id']}: rank mismatch for {i}"
    rec = _check_real_recording_gate(tmp_path, i)
    assert rec == want["recording_active"], f"{vec['id']}: recording mismatch for {i}"


def test_shared_unknown_account_stays_capped() -> None:
    """When people.unknown shares an enrolled person's account, Config.speakers() still uses unknown_ceiling."""
    cfg = _make_cfg(
        {
            "room_kind": "shared",
            "consent": False,
            "has_people": True,
            "unknown_ceiling": "restricted",
            "person": {"enrolled": True, "has_role": True, "role": "adult", "is_child": False},
        }
    )
    assert cfg.people is not None
    shared_people = People(
        profiles=cfg.people.profiles,
        model=cfg.people.model,
        accounts={"p1": "acct-unknown"},
        unknown="acct-unknown",
        threshold=cfg.people.threshold,
        margin=cfg.people.margin,
        keep_s=cfg.people.keep_s,
        stay_threshold=cfg.people.stay_threshold,
        judge_s=cfg.people.judge_s,
        short_threshold=cfg.people.short_threshold,
        joined_threshold=cfg.people.joined_threshold,
        joined_margin=cfg.people.joined_margin,
        newcomers={},
        children=(),
    )
    shared_cfg = Config(**{**cfg.__dict__, "people": shared_people})
    by_acct = {s.identity: s.ceiling for s in shared_cfg.speakers({"p1": Role.ADULT})}
    assert by_acct["acct-unknown"] is Tier.RESTRICTED
