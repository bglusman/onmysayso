"""Unit tests for ``core-py/household/gateway.py``, gateway config validation, policy, and caps."""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import ProfileName  # noqa: E402
from household.config import AttestedAccount, DeviceRecord, GatewayConfig, parse_config  # noqa: E402
from household.gateway import (  # noqa: E402
    MAX_TURN_WINDOW,
    GatewayRegistry,
    SlotState,
    SlotView,
    SpeakerSlot,
    account_tag,
    caps_for,
)
from household.policy import decide_turn  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _base_cfg(tmp_path: Path, **over: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "gateway": {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": 2,
        },
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-tok"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                    "@bob:example.org": {"person": "Bob", "ceiling": "adult", "caps": "all"},
                },
            }
        ],
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "ha-tok"},
    }
    raw.update(over)
    return raw


def _make_registry(
    *,
    gw_cfg: GatewayConfig | None = None,
    accounts: dict[str, AttestedAccount] | None = None,
) -> GatewayRegistry:
    accts = accounts if accounts is not None else {
        "@alice:example.org": AttestedAccount(person="Alice", ceiling="adult"),
        "@bob:example.org": AttestedAccount(person="Bob", ceiling="adult"),
    }
    return GatewayRegistry(accts, gw_cfg or GatewayConfig())


# ---------------------------------------------------------------------------- 1. mixed-speaker filter


def test_1_mixed_speaker_filter_never_demotes_or_counts_as_bad() -> None:
    gw = GatewayConfig(demote_below=0.15, demote_after_consecutive=2, demote_hard_below=0.05)
    reg = _make_registry(gw_cfg=gw)

    ev = reg.identify("@alice:example.org", score=0.9, method="both")
    assert ev == m.SpeakerState("@alice:example.org", "identified", "identified")

    # One bad turn, then several mixed turns with very low scores (even below hard threshold):
    # mixed breaks the bad streak and never demotes.
    assert reg.begin_turn(
        "t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    assert reg.begin_turn(
        "t2", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.01, mixed=True))
    ) is None
    assert reg.begin_turn(
        "t3", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.0, mixed=True))
    ) is None
    # One more bad turn after mixed is only streak=1, so identity stays.
    assert reg.begin_turn(
        "t4", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None

    view = reg.view_for("@alice:example.org")
    assert view.state == SlotState.IDENTIFIED
    decision = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=view)
    assert decision.profile == ProfileName.ADULT
    assert decision.person == "Alice"
    assert decision.access.basis == "gateway_attestation"
    assert decision.logs_text is False


# ---------------------------------------------------------------------------- 2. bad turns, resets, null, hard


def test_2_consecutive_bad_turns_good_reset_null_score_and_hard_threshold() -> None:
    reg = _make_registry(gw_cfg=GatewayConfig(demote_below=0.15, demote_after_consecutive=2))
    reg.identify("@alice:example.org", score=0.8, method="voice")

    # One bad turn keeps identity.
    assert reg.begin_turn(
        "t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # A good turn (including exact boundary score == demote_below) resets the streak.
    assert reg.begin_turn(
        "t2", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.15, mixed=False))
    ) is None
    assert reg.begin_turn(
        "t3", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # A null score never counts as bad and breaks the bad streak.
    assert reg.begin_turn(
        "t4", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=None, mixed=False))
    ) is None
    assert reg.begin_turn(
        "t5", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # Second consecutive bad turn demotes and emits speaker.state unknown/demoted.
    ev = reg.begin_turn(
        "t6", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.09, mixed=False))
    )
    assert ev == m.SpeakerState("@alice:example.org", "unknown", "demoted")
    assert reg.view_for("@alice:example.org").state == SlotState.DEMOTED

    # Already demoted: another bad turn does not re-emit speaker.state.
    assert reg.begin_turn(
        "t7", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False))
    ) is None

    # demote_hard_below demotes immediately on one turn when set.
    hard_reg = _make_registry(
        gw_cfg=GatewayConfig(demote_below=0.20, demote_after_consecutive=3, demote_hard_below=0.05)
    )
    hard_reg.identify("@alice:example.org", score=0.9, method="voice")
    # Score == demote_hard_below is soft-bad, not hard-bad.
    assert hard_reg.begin_turn(
        "h1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False))
    ) is None
    assert hard_reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED
    # Score < demote_hard_below demotes at once.
    ev_hard = hard_reg.begin_turn(
        "h2", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.04, mixed=False))
    )
    assert ev_hard == m.SpeakerState("@alice:example.org", "unknown", "demoted")
    assert hard_reg.view_for("@alice:example.org").state == SlotState.DEMOTED


# ---------------------------------------------------------------------------- 3. post-demotion resolves to unknown


def test_3_after_demotion_next_turn_resolves_to_unknown_not_guest() -> None:
    reg = _make_registry(gw_cfg=GatewayConfig(demote_below=0.15, demote_after_consecutive=2))

    # Never identified -> unknown with basis gateway_unattested.
    unatt_view = reg.view_for("@alice:example.org")
    unatt_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=unatt_view)
    assert unatt_dec.profile == ProfileName.UNKNOWN
    assert unatt_dec.profile != ProfileName.GUEST
    assert unatt_dec.person is None
    assert unatt_dec.access.basis == "gateway_unattested"
    assert unatt_dec.access.caps == PROFILES["unknown"]
    assert unatt_dec.logs_text is False

    # Missing speaker -> unknown with basis gateway_unattested.
    missing_dec = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=reg.view_for(None)
    )
    assert missing_dec.profile == ProfileName.UNKNOWN
    assert missing_dec.person is None
    assert missing_dec.access.basis == "gateway_unattested"

    # Identify then demote -> next turn resolves to unknown with basis gateway_demoted, NOT guest.
    reg.identify("@alice:example.org", score=0.9, method="voice")
    reg.begin_turn("t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False)))
    reg.begin_turn("t2", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False)))

    demoted_view = reg.view_for("@alice:example.org")
    assert demoted_view.state == SlotState.DEMOTED
    demoted_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=demoted_view)
    assert demoted_dec.profile == ProfileName.UNKNOWN
    assert demoted_dec.profile != ProfileName.GUEST
    assert demoted_dec.person is None
    assert demoted_dec.access.basis == "gateway_demoted"
    assert demoted_dec.access.caps == PROFILES["unknown"]
    assert not demoted_dec.allows(Cap.DEVICE_CONTROL)
    assert not demoted_dec.allows(Cap.WEB_EGRESS)
    assert not demoted_dec.allows(Cap.HOSTED_MODELS)
    assert demoted_dec.allows(Cap.LOCAL_ANSWER)
    assert demoted_dec.allows(Cap.TIMERS)
    assert demoted_dec.logs_text is False

    # Even with guest_hint=True, an unknown gateway turn must never widen from unknown to guest.
    hinted_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=True, speaker=demoted_view)
    assert hinted_dec.profile == ProfileName.UNKNOWN
    assert hinted_dec.access.caps == PROFILES["unknown"]


# ---------------------------------------------------------------------------- 4. re-identification and min_score


def test_4_reidentification_restores_and_min_score_refusal_keeps_demoted() -> None:
    reg = _make_registry(
        gw_cfg=GatewayConfig(demote_below=0.15, demote_after_consecutive=1, identify_min_score=0.6)
    )

    # Initial identify below min_score is refused (stays NONE).
    ref1 = reg.identify("@alice:example.org", score=0.59, method="voice")
    assert ref1 == m.SpeakerState("@alice:example.org", "unknown", "identify_refused")
    assert reg.view_for("@alice:example.org").state == SlotState.NONE

    # Null score is accepted (transport auth, no voice check ran).
    ok1 = reg.identify("@alice:example.org", score=None, method="account")
    assert ok1 == m.SpeakerState("@alice:example.org", "identified", "identified")
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # Demote.
    dem = reg.begin_turn("t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False)))
    assert dem == m.SpeakerState("@alice:example.org", "unknown", "demoted")
    assert reg.view_for("@alice:example.org").state == SlotState.DEMOTED

    # Re-identify with score below min_score -> refused, stays DEMOTED.
    ref2 = reg.identify("@alice:example.org", score=0.40, method="voice")
    assert ref2 == m.SpeakerState("@alice:example.org", "unknown", "identify_refused")
    assert reg.view_for("@alice:example.org").state == SlotState.DEMOTED

    # Re-identify with score >= min_score -> restores IDENTIFIED and clears bad streak.
    ok2 = reg.identify("@alice:example.org", score=0.60, method="both")
    assert ok2 == m.SpeakerState("@alice:example.org", "identified", "identified")
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # Unlisted account and uppercase variant are refused.
    assert reg.identify("@mallory:example.org", score=0.99, method="both") == m.SpeakerState(
        "@mallory:example.org", "unknown", "identify_refused"
    )
    assert reg.identify("@Alice:example.org", score=0.99, method="both") == m.SpeakerState(
        "@Alice:example.org", "unknown", "identify_refused"
    )
    assert reg.view_for("@Alice:example.org").state == SlotState.NONE


# ---------------------------------------------------------------------------- 5. late speaker.check & window


def test_5_late_speaker_check_replaces_inline_can_demote_and_enforces_window() -> None:
    reg = _make_registry(gw_cfg=GatewayConfig(demote_below=0.15, demote_after_consecutive=2))
    reg.identify("@alice:example.org", score=0.9, method="voice")

    # Inline bad + late bad for the SAME turn_id replaces (counts once -> does NOT demote).
    assert reg.begin_turn(
        "t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    res_same = reg.apply_check("t1", "@alice:example.org", score=0.08, mixed=False)
    assert res_same.error is None and res_same.state_event is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # Late good replaces t1's inline bad -> streak back to 0.
    res_fix = reg.apply_check("t1", "@alice:example.org", score=0.80, mixed=False)
    assert res_fix.error is None and res_fix.state_event is None

    # Turn 2 inline bad (streak=1), then late bad on t1 replaces t1's good -> [t1: bad, t2: bad] -> DEMOTES!
    assert reg.begin_turn(
        "t2", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.10, mixed=False))
    ) is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED
    res_demote = reg.apply_check("t1", "@alice:example.org", score=0.05, mixed=False)
    assert res_demote.error is None
    assert res_demote.state_event == m.SpeakerState("@alice:example.org", "unknown", "demoted")
    assert reg.view_for("@alice:example.org").state == SlotState.DEMOTED

    # Next turn resolves to unknown / gateway_demoted.
    dec = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=reg.view_for("@alice:example.org")
    )
    assert dec.profile == ProfileName.UNKNOWN and dec.access.basis == "gateway_demoted"

    # Re-identify and push t1/t2 out of the 32-turn window.
    reg.identify("@alice:example.org", score=0.95, method="voice")
    for i in range(MAX_TURN_WINDOW):
        tid = f"w-{i}"
        reg.begin_turn(tid, m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.9, mixed=False)))
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED

    # Out-of-window turn_id (t1) and unknown turn_id are rejected with error and no state change.
    res_old = reg.apply_check("t1", "@alice:example.org", score=0.01, mixed=False)
    assert res_old.error is not None and res_old.state_event is None
    res_unknown = reg.apply_check("no-such-turn", "@alice:example.org", score=0.01, mixed=False)
    assert res_unknown.error is not None and res_unknown.state_event is None
    assert reg.view_for("@alice:example.org").state == SlotState.IDENTIFIED


# ---------------------------------------------------------------------------- 6. caps & config validation


def test_6_caps_grants_overrides_ceiling_intersection_and_startup_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Default attested adult lacks every HIGH_HARM cap and keeps standard adult caps.
    default_caps = caps_for("all_but_high_harm", "adult")
    assert (default_caps & HIGH_HARM) == Cap.NONE
    assert default_caps == (PROFILES["adult"] & ~HIGH_HARM)
    for c in (Cap.LOCAL_ANSWER, Cap.TIMERS, Cap.DEVICE_CONTROL, Cap.MEMORY_READ, Cap.MEMORY_WRITE, Cap.WEB_EGRESS,
              Cap.HOSTED_MODELS):
        assert c in default_caps

    # "all" grants every HIGH_HARM cap for adult.
    all_caps = caps_for("all", "adult")
    assert all_caps == PROFILES["adult"]
    assert (all_caps & HIGH_HARM) == HIGH_HARM

    # Explicit list intersects with ceiling.
    explicit = caps_for(["LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "LOCKS"], "adult")
    assert explicit == (Cap.LOCAL_ANSWER | Cap.TIMERS | Cap.DEVICE_CONTROL | Cap.LOCKS)
    assert Cap.PURCHASES not in explicit

    # Grant never exceeds the account's configured ceiling.
    assert caps_for("all", "child") == PROFILES["child"]
    assert Cap.LOCKS not in caps_for(["LOCAL_ANSWER", "LOCKS"], "child")
    assert caps_for("all", "household") == PROFILES["household"]

    # Unknown cap name rejected.
    with pytest.raises(ValueError):
        caps_for(["LOCAL_ANSWER", "NUKE_FROM_ORBIT"], "adult")
    with pytest.raises(ValueError):
        caps_for("some_preset", "adult")

    # No startup WARNING when no high-harm cap is granted.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        raw_safe = _base_cfg(tmp_path)
        raw_safe["devices"][0]["attested_accounts"] = {
            "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
        }
        cfg_safe = parse_config(raw_safe)
    assert cfg_safe.gateway.attested_adult_caps == "all_but_high_harm"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    # Per-account override ("all") and startup WARNING (cap names only, never account string).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cfg_warn = parse_config(_base_cfg(tmp_path))
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "LOCKS" in warnings[0] and "PURCHASES" in warnings[0]
    assert "@bob:example.org" not in warnings[0]

    # Registry uses per-account override for Bob and default for Alice.
    gw_dev = cfg_warn.device_records()["matrix-gw"]
    reg = GatewayRegistry(gw_dev.attested_accounts, cfg_warn.gateway)
    reg.identify("@alice:example.org", score=0.9, method="voice")
    reg.identify("@bob:example.org", score=0.9, method="voice")
    assert (reg.view_for("@alice:example.org").caps & HIGH_HARM) == Cap.NONE
    assert (reg.view_for("@bob:example.org").caps & HIGH_HARM) == HIGH_HARM


def test_config_validation_rules_for_gateway(tmp_path: Path) -> None:
    # Threshold bounds: 0 <= hard < demote_below <= 1, consecutive >= 1.
    with pytest.raises(ValueError):
        GatewayConfig(demote_below=0.15, demote_hard_below=0.15)
    with pytest.raises(ValueError):
        GatewayConfig(demote_below=0.15, demote_hard_below=0.20)
    with pytest.raises(ValueError):
        GatewayConfig(demote_below=1.5)
    with pytest.raises(ValueError):
        GatewayConfig(demote_after_consecutive=0)
    with pytest.raises(ValueError):
        GatewayConfig(identify_min_score=-0.1)

    # gateway:true requires user=null, ceiling="unknown", non-empty lowercase attested_accounts.
    tok = bytes(32)
    with pytest.raises(ValueError):
        DeviceRecord("gw", tok, user="Alice", ceiling="unknown", gateway=True,
                     attested_accounts={"@a:x": AttestedAccount("Alice", "adult")})
    with pytest.raises(ValueError):
        DeviceRecord("gw", tok, user=None, ceiling="adult", gateway=True,
                     attested_accounts={"@a:x": AttestedAccount("Alice", "adult")})
    with pytest.raises(ValueError):
        DeviceRecord("gw", tok, user=None, ceiling="unknown", gateway=True, attested_accounts={})
    with pytest.raises(ValueError):
        DeviceRecord("gw", tok, user=None, ceiling="unknown", gateway=True,
                     attested_accounts={"@Alice:x": AttestedAccount("Alice", "adult")})
    # attested_accounts on a non-gateway device is an error.
    with pytest.raises(ValueError):
        DeviceRecord("d", tok, user="Alice", ceiling="adult", gateway=False,
                     attested_accounts={"@a:x": AttestedAccount("Alice", "adult")})

    raw_bad_non_gw = _base_cfg(tmp_path)
    raw_bad_non_gw["devices"] = [
        {"device_id": "d1", "token_sha256": _sha("t"), "user": "Alice", "ceiling": "adult", "attested_accounts": {}}
    ]
    with pytest.raises(ValueError):
        parse_config(raw_bad_non_gw)

    # account_tag never returns the clear account.
    tag = account_tag("@alice:example.org")
    assert len(tag) == 12 and "@alice" not in tag


def test_slot_unit_view_and_epoch_isolation() -> None:
    slot = SpeakerSlot("@alice:example.org", person="Alice", ceiling="adult", caps=PROFILES["adult"] & ~HIGH_HARM)
    assert slot.view() == SlotView(
        account="@alice:example.org", state=SlotState.NONE, person=None, ceiling="unknown", caps=PROFILES["unknown"]
    )
    slot.identify(score=0.9, method="voice")
    view, still_valid = slot.snapshot()
    assert view.state == SlotState.IDENTIFIED and still_valid() is True
    slot.record_check("t1", score=0.05, mixed=False)
    assert still_valid() is True
    slot.record_check("t2", score=0.05, mixed=False)
    assert still_valid() is False
    # Re-identifying starts a new epoch; the old turn's still_valid stays False.
    slot.identify(score=0.95, method="voice")
    assert still_valid() is False
    _, new_valid = slot.snapshot()
    assert new_valid() is True


def test_demote_after_consecutive_above_the_history_window_is_refused_at_config_load() -> None:
    from household.config import GatewayConfig
    from household.gateway import MAX_TURN_WINDOW

    assert GatewayConfig(demote_after_consecutive=MAX_TURN_WINDOW).demote_after_consecutive == MAX_TURN_WINDOW
    with pytest.raises(ValueError, match="<= 32"):
        GatewayConfig(demote_after_consecutive=MAX_TURN_WINDOW + 1)


def test_an_attested_adult_is_not_a_child_turn_and_keeps_network_tools() -> None:
    """The gateway device record is `unknown` (CHILD-profiled); an identified adult must not inherit that."""
    from household.authority import offered_tools
    from household.config import AttestedAccount, GatewayConfig
    from household.gateway import GatewayRegistry
    from household.policy import decide_turn

    reg = GatewayRegistry({"@a:x": AttestedAccount(person="Alice", ceiling="adult")}, GatewayConfig())
    reg.identify("@a:x", score=None, method="account")
    d = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=reg.view_for("@a:x"))
    assert d.access.basis == "gateway_attestation" and d.child is False
    assert {"web_search", "fetch_url"} <= {t.name for t in offered_tools(decision=d)}


def test_unattested_voice_newcomer_stays_unknown_guest_with_no_person() -> None:
    """An unattested voice-<name>-<hex> account has no newcomer rights, no person, and counts as a guest."""
    from household.config import AttestedAccount, GatewayConfig
    from household.gateway import GatewayRegistry
    from household.policy import decide_turn
    from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES

    reg = GatewayRegistry({"@a:x": AttestedAccount(person="Alice", ceiling="adult")}, GatewayConfig())
    # Bare voice-<name> without hex tag is refused outright.
    bare = reg.identify("voice-robin", score=None, method="account")
    assert bare is not None and bare.state == "unknown" and bare.reason == "identify_refused"

    acct = "voice-robin-a1b2c3d4"
    reg.identify(acct, score=None, method="account", introduced_role=None)
    view = reg.view_for(acct)
    assert view.ceiling == "unknown"
    assert view.person is None
    assert view.caps == (PROFILES["unknown"] & ~HIGH_HARM)
    d = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=view)
    assert d.guest is True and d.child is True and d.person is None

    # A second unattested tag for the same name on the same connection is also refused.
    dup = reg.identify("voice-robin-deadbeef", score=None, method="account", introduced_role="adult")
    assert dup is not None and dup.reason == "identify_refused"

    # Dropping an attested newcomer back to unattested clears person immediately and revokes in-flight epoch.
    reg2 = GatewayRegistry({"@a:x": AttestedAccount(person="Alice", ceiling="adult")}, GatewayConfig())
    reg2.identify(acct, score=0.9, method="voice", introduced_role="adult")
    _, still_valid = reg2.snapshot_for_turn(acct)
    assert reg2.view_for(acct).person == "robin" and still_valid()
    reg2.identify(acct, score=0.9, method="voice", introduced_role=None)
    assert not still_valid()
    dropped = reg2.view_for(acct)
    assert dropped.ceiling == "unknown" and dropped.person is None
    assert decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=dropped).guest is True


def test_a_grant_of_none_connects_with_no_rights() -> None:
    assert caps_for(["NONE"], "adult") == Cap.NONE
    assert caps_for(["NONE", "TIMERS"], "adult") == Cap.TIMERS
    cfg = GatewayConfig(attested_adult_caps=("NONE",))
    registry = GatewayRegistry({"@a:example.org": AttestedAccount(person="Alice", ceiling="adult", caps=("NONE",))}, cfg)
    registry.identify("@a:example.org", score=0.9, method="voice")
    assert registry.view_for("@a:example.org").caps == Cap.NONE
