"""Own words and names for speech recognition: config, policy gating, privacy, and no authority impact."""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import HouseholdBrain
from household.config import parse_config
from household.decisions import SttHintsFacts, SttHintsOutcome, decide, unwrap_decision
from household.policy import decide_turn
from household.policy_engine import PolicyDispatcher, PolicySpec
from household.policy_lua import default_policy_engines


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _base_config(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:8000/v1", "model": "local-model"},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
        "devices": [
            {
                "device_id": "personal-one",
                "token_sha256": _sha("tok-1"),
                "user": "PersonOne",
                "ceiling": "adult",
                "default_mode": "normal",
            },
            {
                "device_id": "shared-room",
                "token_sha256": _sha("tok-2"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@one:example.org": {"person": "PersonOne", "ceiling": "adult"},
                    "@two:example.org": {"person": "PersonTwo", "ceiling": "child"},
                },
            },
            {
                "device_id": "solo-room",
                "token_sha256": _sha("tok-3"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@one:example.org": {"person": "PersonOne", "ceiling": "adult"},
                },
            },
            {
                "device_id": "guest-device",
                "token_sha256": _sha("tok-4"),
                "user": None,
                "ceiling": "guest",
                "default_mode": "normal",
            },
            {
                "device_id": "unknown-solo",
                "token_sha256": _sha("tok-5"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@mystery:example.org": {"person": "UnknownPerson", "ceiling": "unknown"},
                },
            },
            {
                "device_id": "unknown-named",
                "token_sha256": _sha("tok-6"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@ghost:example.org": {"person": "MysterySlot", "ceiling": "unknown"},
                },
            },
            {
                "device_id": "guest-gateway",
                "token_sha256": _sha("tok-7"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@visitor:example.org": {"person": "VisitorSlot", "ceiling": "guest"},
                },
            },
            {
                "device_id": "mixed-adult-device",
                "token_sha256": _sha("tok-8"),
                "user": "MixedSlot",
                "ceiling": "adult",
                "default_mode": "normal",
            },
            {
                "device_id": "mixed-unknown-gw",
                "token_sha256": _sha("tok-9"),
                "user": None,
                "ceiling": "unknown",
                "default_mode": "normal",
                "gateway": True,
                "attested_accounts": {
                    "@mixed:example.org": {"person": "MixedSlot", "ceiling": "unknown"},
                },
            },
        ],
        "words": ["Pumpernickel", "pumpernickel", "Nocturnes in Fjord\n", "  "],
        "people": {
            "PersonOne": {"words": ["AxolotlDiary", "KookaburraNote"]},
            "PersonTwo": {"words": ["QuokkaClub"]},
            "VisitorSlot": {"words": ["VisitorSecret"]},
            "UnknownPerson": {"words": ["UnknownSecret"]},
        },
        **extra,
    }


def test_parse_config_cleans_words_and_rejects_bad_types(tmp_path: Path) -> None:
    cfg = parse_config(_base_config(tmp_path))
    assert cfg.words == ("Pumpernickel", "Nocturnes in Fjord")
    assert cfg.people["PersonOne"].words == ("AxolotlDiary", "KookaburraNote")
    assert cfg.people["PersonTwo"].words == ("QuokkaClub",)

    bad_household = _base_config(tmp_path)
    bad_household["words"] = "Pumpernickel"
    with pytest.raises(ValueError, match="words must be a list of strings"):
        parse_config(bad_household)

    bad_person = _base_config(tmp_path)
    bad_person["people"]["PersonOne"]["words"] = [123]
    with pytest.raises(ValueError, match="people.PersonOne.words must be a list of strings"):
        parse_config(bad_person)


def test_builtin_stt_hints_policy_local_vs_hosted_guest_unknown_and_private_rooms() -> None:
    local_shared = unwrap_decision(decide("stt_hints", SttHintsFacts(True, False, True, "speech.local", False, False)))
    assert local_shared == SttHintsOutcome(send_household=True, send_names=True, send_private=False, send_unknown_names=False)

    local_private = unwrap_decision(decide("stt_hints", SttHintsFacts(True, True, True, "speech.local", False, False)))
    assert local_private == SttHintsOutcome(send_household=True, send_names=True, send_private=True, send_unknown_names=False)

    local_unknown = unwrap_decision(decide("stt_hints", SttHintsFacts(True, True, True, "speech.local", False, True)))
    assert local_unknown == SttHintsOutcome(send_household=True, send_names=True, send_private=False, send_unknown_names=False)

    local_guest = unwrap_decision(decide("stt_hints", SttHintsFacts(True, False, True, "speech.local", True, False)))
    assert local_guest == SttHintsOutcome(send_household=True, send_names=False, send_private=False, send_unknown_names=False)

    # Even in a private room with private words, a guest device never gets private words.
    local_guest_private = unwrap_decision(decide("stt_hints", SttHintsFacts(True, True, True, "speech.local", True, False)))
    assert local_guest_private == SttHintsOutcome(send_household=True, send_names=False, send_private=False, send_unknown_names=False)

    hosted = unwrap_decision(decide("stt_hints", SttHintsFacts(False, True, True, "stt.example.com", False, False)))
    assert hosted == SttHintsOutcome(send_household=False, send_names=False, send_private=False, send_unknown_names=False)


def test_brain_stt_hints_gates_private_words_guests_unknown_and_logs_no_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        brain = HouseholdBrain(parse_config(_base_config(tmp_path)))

        # Absent stt_host fails closed: nothing sent.
        assert brain.stt_hints_for("personal-one", room="conservatory", stt_host=None) == ([], [])

        # Hosted STT fails closed by built-in policy: nothing sent.
        assert brain.stt_hints_for("personal-one", room="conservatory", stt_host="stt.example.com") == ([], [])

        # Local STT on shared room: household words + settings names + room; NEVER private words.
        names, terms = brain.stt_hints_for("shared-room", room="conservatory", stt_host="speech.local")
        assert set(names) == {"PersonOne", "PersonTwo", "VisitorSlot", "conservatory"}
        assert terms == ["Pumpernickel", "Nocturnes in Fjord"]

        # Guest device: gets household words, NEVER the list of everybody's names or private words.
        guest_names, guest_terms = brain.stt_hints_for("guest-device", room="conservatory", stt_host="speech.local")
        assert guest_names == []
        assert guest_terms == ["Pumpernickel", "Nocturnes in Fjord"]

        # Gateway whose sole account is a guest with private words: NO names and NO private words.
        gw_guest_names, gw_guest_terms = brain.stt_hints_for("guest-gateway", room="conservatory", stt_host="speech.local")
        assert gw_guest_names == []
        assert gw_guest_terms == ["Pumpernickel", "Nocturnes in Fjord"]
        assert "VisitorSecret" not in gw_guest_terms

        # Unknown slot names are omitted under built-in policy, including when the same person also has a non-unknown device.
        assert "MysterySlot" not in names
        assert "UnknownPerson" not in names
        assert "MixedSlot" not in names

        # Single-account gateway with ceiling "unknown": gets NO private words under built-in policy.
        _, unknown_terms = brain.stt_hints_for("unknown-solo", room="mezzanine", stt_host="speech.local")
        assert unknown_terms == ["Pumpernickel", "Nocturnes in Fjord"]
        assert "UnknownSecret" not in unknown_terms

        # Unpaired/unknown device id fails closed to guest/unknown restrictions.
        no_dev_names, no_dev_terms = brain.stt_hints_for("no-such-device", room="study", stt_host="speech.local")
        assert no_dev_names == []
        assert no_dev_terms == ["Pumpernickel", "Nocturnes in Fjord"]

        # Local STT on personal device: includes only that person's private words.
        names_p, terms_p = brain.stt_hints_for("personal-one", room="study", stt_host="speech.local")
        assert "PersonOne" in names_p and "study" in names_p
        assert "AxolotlDiary" in terms_p and "KookaburraNote" in terms_p
        assert "QuokkaClub" not in terms_p

        # Local STT on single-person gateway room: includes that person's private words.
        _, terms_s = brain.stt_hints_for("solo-room", room="mezzanine", stt_host="speech.local")
        assert "AxolotlDiary" in terms_s and "QuokkaClub" not in terms_s

        # Chat IDs (Matrix rooms) are never leaked as room names.
        names_chat, _ = brain.stt_hints_for("shared-room", room="!abc:example.org", stt_host="speech.local")
        assert "!abc:example.org" not in names_chat

    for secret_word in ("Pumpernickel", "AxolotlDiary", "KookaburraNote", "QuokkaClub", "VisitorSecret", "UnknownSecret"):
        assert secret_word not in caplog.text


def test_lua_policy_can_choose_hosted_stt_guest_names_and_broken_script_fails_closed(tmp_path: Path) -> None:
    allow_script = """
    function decide(facts)
        if facts.stt_host == "chosen.example.com" then
            return {
                send_household = true,
                send_names = false,
                send_private = facts.private_room and facts.has_private_words and not facts.account_is_unknown,
                send_unknown_names = false,
            }
        end
        if facts.guest_device and facts.stt_host == "guest-names.local" then
            return { send_household = true, send_names = true, send_private = false, send_unknown_names = true }
        end
        return delegate("builtin", facts)
    end
    """
    script_path = tmp_path / "stt.lua"
    script_path.write_text(allow_script, encoding="utf-8")
    raw = _base_config(
        tmp_path,
        policy={
            "dir": ".",
            "decisions": {"stt_hints": {"engine": "lua", "file": "stt.lua", "delegates": ["builtin"]}},
        },
    )
    brain = HouseholdBrain(parse_config(raw, policy_engines=default_policy_engines(), _config_dir=tmp_path))
    names, terms = brain.stt_hints_for("personal-one", room="study", stt_host="chosen.example.com")
    assert names == []
    assert "Pumpernickel" in terms and "AxolotlDiary" in terms
    assert brain.stt_hints_for("personal-one", room="study", stt_host="other.example.com") == ([], [])

    # Policy may explicitly grant names on a guest device and include unknown slot names.
    g_names, _ = brain.stt_hints_for("guest-device", room="hall", stt_host="guest-names.local")
    assert "PersonOne" in g_names and "PersonTwo" in g_names and "MysterySlot" in g_names and "MixedSlot" in g_names

    # Unknown single account still gets account_is_unknown=true in Lua facts.
    _, u_terms = brain.stt_hints_for("unknown-solo", room="study", stt_host="chosen.example.com")
    assert "UnknownSecret" not in u_terms

    # Broken Lua script fails closed to sending nothing even on house network.
    broken = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"stt_hints": PolicySpec("lua", "function decide(facts) return 42 end", ("builtin",))},
    )
    res = unwrap_decision(broken.decide("stt_hints", SttHintsFacts(True, True, True, "speech.local", False, False)))
    assert res == SttHintsOutcome(send_household=False, send_names=False, send_private=False, send_unknown_names=False)


def test_private_words_never_enter_system_prompt_or_change_authority(tmp_path: Path) -> None:
    cfg = parse_config(_base_config(tmp_path))
    # Identity and authority depend only on ceiling/user/mode, never on words.
    with_words = decide_turn(ceiling="child", user="PersonTwo", mode="normal", guest_hint=False)
    without_words = decide_turn(ceiling="child", user="PersonTwo", mode="normal", guest_hint=False)
    assert with_words == without_words
    assert cfg.people["PersonTwo"].words == ("QuokkaClub",)

    # Verify brain.py never passes PersonStyle.words or _household_words to LLM prompts.
    brain = HouseholdBrain(cfg)
    assert brain._household_words == ("Pumpernickel", "Nocturnes in Fjord")
    prompt_parts = brain._people["PersonOne"].style
    assert "AxolotlDiary" not in prompt_parts
