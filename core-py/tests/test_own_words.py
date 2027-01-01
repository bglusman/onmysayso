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
    from household.authority import ProfileName
    from household.brain import HouseholdAgent, _AssistantAdapter, _TurnLog
    from household.policy_engine import PolicyDispatcher
    from household.timers import DeviceTimers
    from onmysayso_memory.memory import LogMemory, MemoryPolicy, Viewer
    from onmysayso_voice.speakerid.access import Cap, DeviceProfile

    raw_with = _base_config(tmp_path)
    raw_with["people"]["PersonOne"]["style"] = "Keep answers concise."
    cfg_with = parse_config(raw_with)

    raw_without = _base_config(tmp_path)
    raw_without["words"] = []
    raw_without["people"]["PersonOne"]["words"] = []
    raw_without["people"]["PersonOne"]["style"] = "Keep answers concise."
    raw_without["people"]["PersonTwo"]["words"] = []
    cfg_without = parse_config(raw_without)

    # Compare otherwise-equivalent configs with and without word lists AND assert exact expected decisions.
    brain_with = HouseholdBrain(cfg_with)
    brain_without = HouseholdBrain(cfg_without)
    child_slot_with = brain_with._records["shared-room"].attested_accounts["@two:example.org"]
    child_slot_without = brain_without._records["shared-room"].attested_accounts["@two:example.org"]
    assert cfg_with.people["PersonTwo"].words == ("QuokkaClub",)
    assert cfg_without.people["PersonTwo"].words == ()

    d_child_with = decide_turn(
        ceiling=child_slot_with.ceiling, user=child_slot_with.person, mode="normal", guest_hint=False,
        dispatcher=PolicyDispatcher(),
    )
    d_child_without = decide_turn(
        ceiling=child_slot_without.ceiling, user=child_slot_without.person, mode="normal", guest_hint=False,
        dispatcher=PolicyDispatcher(),
    )
    assert d_child_with == d_child_without
    assert d_child_with.access.profile == ProfileName.CHILD.value
    assert d_child_with.access.device_profile == DeviceProfile.CHILD
    assert d_child_with.access.caps == (Cap.LOCAL_ANSWER | Cap.TIMERS)
    assert d_child_with.child is True and d_child_with.guest is False
    assert d_child_with.person == "PersonTwo"
    assert not d_child_with.allows(Cap.LOCKS)

    adult_rec_with = brain_with._records["personal-one"]
    adult_rec_without = brain_without._records["personal-one"]
    d_adult_with = decide_turn(ceiling=adult_rec_with.ceiling, user=adult_rec_with.user, mode="normal", guest_hint=False)
    d_adult_without = decide_turn(ceiling=adult_rec_without.ceiling, user=adult_rec_without.user, mode="normal", guest_hint=False)
    assert d_adult_with == d_adult_without
    assert d_adult_with.access.profile == ProfileName.ADULT.value
    assert d_adult_with.access.device_profile == DeviceProfile.PERSONAL
    assert d_adult_with.child is False and d_adult_with.guest is False
    assert d_adult_with.person == "PersonOne"
    assert d_adult_with.allows(Cap.DEVICE_CONTROL) and d_adult_with.allows(Cap.TIMERS)

    # Exercise real HouseholdAgent.run_turn and capture the actual system prompt sent to the model.
    brain = brain_with
    assert brain._household_words == ("Pumpernickel", "Nocturnes in Fjord")
    captured_prompts: list[str] = []

    class _FakeLLM:
        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **_kw: Any) -> Any:
            captured_prompts.append(str(messages[0]["content"]))
            yield ("text", "ok")

    for mode, expected_host_path in (("normal", True), ("private", False)):
        mem = MemoryPolicy(LogMemory(tmp_path / f"mem-{mode}.sqlite"))
        adapter = _AssistantAdapter(
            timers=DeviceTimers(brain.timers, "personal-one", "PersonOne"),
            ha=None,
            child=None,
            style=brain._people["PersonOne"].style,
        )
        agent = HouseholdAgent(
            hosted=_FakeLLM() if expected_host_path else None,
            local=_FakeLLM(),
            memory=mem,
            assistant=adapter,
            user="PersonOne",
            guest=False,
            local_is_private=True,
        )
        decision = decide_turn(ceiling="adult", user="PersonOne", mode=mode, guest_hint=False)
        tlog = _TurnLog()
        reply = "".join(agent.run_turn("hello there", decision=decision, turn_id="t1", turn_log=tlog,
                                       cancel=type("C", (), {"is_set": lambda self: False})()))
        assert reply == "ok"
        direct = agent.system_prompt(Viewer("PersonOne", local=not expected_host_path, guest=False), "hello", tlog,
                                     hosted=expected_host_path)
        captured_prompts.append(direct)

    assert len(captured_prompts) == 4
    # Prove the real run_turn prompt includes PersonOne.style while omitting every household and private word.
    assert any("How this person wants to be talked to: Keep answers concise." in p for p in captured_prompts)
    for prompt in captured_prompts:
        for secret_word in ("Pumpernickel", "Nocturnes in Fjord", "AxolotlDiary", "KookaburraNote", "QuokkaClub"):
            assert secret_word not in prompt


def test_configured_device_stt_host_overrides_client_report(tmp_path: Path) -> None:
    raw = _base_config(tmp_path)
    raw["devices"][0]["stt_host"] = "hosted.example.com"  # personal-one is known hosted
    raw["devices"][2]["stt_host"] = "::1"  # solo-room is known local IPv6
    brain = HouseholdBrain(parse_config(raw))

    # Even if the client claims a local host, a device configured for hosted STT receives NO hints.
    assert brain.stt_hints_for("personal-one", room="study", stt_host="speech.local") == ([], [])
    assert brain.stt_hints_for("personal-one", room="study", stt_host="::1") == ([], [])

    # A device configured for local IPv6 receives hints even if client reports hosted or omits stt_host.
    names, terms = brain.stt_hints_for("solo-room", room="mezzanine", stt_host="stt.example.com")
    assert "PersonOne" in names and "AxolotlDiary" in terms
    names2, terms2 = brain.stt_hints_for("solo-room", room="mezzanine", stt_host=None)
    assert "PersonOne" in names2 and "AxolotlDiary" in terms2

    # Invalid configured stt_host is rejected at parse time.
    for bad in ("127.0.0.1:10300", "[not-ipv6]", "user@speech.local", "speech.local/path"):
        bad_raw = _base_config(tmp_path)
        bad_raw["devices"][0]["stt_host"] = bad
        with pytest.raises(ValueError, match="stt_host"):
            parse_config(bad_raw)


def test_ipv6_stt_hosts_work_and_public_ipv6_gets_no_hints(tmp_path: Path) -> None:
    brain = HouseholdBrain(parse_config(_base_config(tmp_path)))
    for local_v6 in ("::1", "[::1]", "fd00::1", "[fd00::1]", "fe80::1", "::ffff:127.0.0.1"):
        names, terms = brain.stt_hints_for("personal-one", room="study", stt_host=local_v6)
        assert "PersonOne" in names and "AxolotlDiary" in terms, local_v6
    for public_v6 in ("2001:4860:4860::8888", "[2001:4860:4860::8888]", "::ffff:8.8.8.8"):
        assert brain.stt_hints_for("personal-one", room="study", stt_host=public_v6) == ([], []), public_v6


def test_stt_hints_config_bounds_count_and_bytes(tmp_path: Path) -> None:
    raw = _base_config(tmp_path)
    raw["words"] = [f"TermWord{i:02d}" for i in range(20)]
    raw["stt_hints"] = {"max_count": 5, "max_bytes": 100}
    brain = HouseholdBrain(parse_config(raw))
    names, terms = brain.stt_hints_for("shared-room", room="conservatory", stt_host="speech.local")
    assert len(names) + len(terms) <= 5
    assert sum(len(w.encode("utf-8")) for w in (*names, *terms)) <= 100
    assert len(names) > 0  # names take priority over terms

    # Just under byte limit vs over byte limit.
    tight = _base_config(tmp_path)
    tight["words"] = ["Alpha", "Beta", "Gamma"]  # 5 + 4 + 5 = 14 bytes
    tight["stt_hints"] = {"max_count": 10, "max_bytes": 9}
    brain_tight = HouseholdBrain(parse_config(tight))
    _, g_terms = brain_tight.stt_hints_for("guest-device", room="hall", stt_host="speech.local")
    assert g_terms == ["Alpha", "Beta"]

    exact = _base_config(tmp_path)
    exact["words"] = ["Alpha", "Beta", "Gamma"]
    exact["stt_hints"] = {"max_count": 10, "max_bytes": 14}
    brain_exact = HouseholdBrain(parse_config(exact))
    _, e_terms = brain_exact.stt_hints_for("guest-device", room="hall", stt_host="speech.local")
    assert e_terms == ["Alpha", "Beta", "Gamma"]

    # Zero disables hints; negative rejected.
    zero = _base_config(tmp_path)
    zero["stt_hints"] = {"max_count": 0, "max_bytes": 100}
    assert HouseholdBrain(parse_config(zero)).stt_hints_for("personal-one", room="study", stt_host="speech.local") == ([], [])

    for bad_cfg in ({"max_count": -1}, {"max_bytes": -1}, {"max_count": True}, {"extra": 1}):
        bad = _base_config(tmp_path)
        bad["stt_hints"] = bad_cfg
        with pytest.raises(ValueError, match="stt_hints"):
            parse_config(bad)
