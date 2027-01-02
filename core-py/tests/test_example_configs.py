"""Tests for shipped example configs and policies under ``docs/examples/``."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CORE_PY = HERE.parent
REPO_ROOT = CORE_PY.parent
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

import endpoint  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import load_config  # noqa: E402
from household.decisions import (  # noqa: E402
    DecisionResult,
    DecisionStatus,
    HostedAllowedFacts,
    HostedAllowedOutcome,
)
from household.gateway import SlotState, SlotView  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicyLimits  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from onmysayso_voice.speakerid.access import PROFILES, Cap  # noqa: E402

EXAMPLE_JSON = REPO_ROOT / "docs" / "examples" / "household.example.json"
EXAMPLE_LUA = REPO_ROOT / "docs" / "examples" / "hosted_allowed.lua"


def _write_example_with_lua_policy(tmp_path: Path) -> Path:
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir()
    (policy_dir / "hosted_allowed.lua").write_text(EXAMPLE_LUA.read_text(encoding="utf-8"), encoding="utf-8")
    raw["state_dir"] = str(tmp_path / "state")
    raw["policy"] = {
        "dir": "policies",
        "decisions": {
            "hosted_allowed": {
                "engine": "lua",
                "file": "hosted_allowed.lua",
                "delegates": ["builtin"],
            },
        },
    }
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    return cfg_path


def test_household_example_loads_and_passes_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert EXAMPLE_JSON.is_file()
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    assert "api_key" not in raw["llm"]
    assert "token" not in raw["ha"]
    assert raw["llm"]["api_key_env"] == "LLM_API_KEY"
    assert raw["ha"]["token_env"] == "HA_TOKEN"
    assert raw["state_dir"] == "/var/lib/onmysayso"

    environ = {"LLM_API_KEY": "stub-llm", "HA_TOKEN": "stub-ha"}
    cfg = load_config(EXAMPLE_JSON, environ=environ)

    assert cfg.hosted is None
    assert cfg.llm.private_capable is False
    assert cfg.llm.url == "https://api.example.invalid/v1"
    assert cfg.ha.dry_run is True
    assert cfg.ha.home_tool is False
    assert cfg.decisions.router == "gemini-decision-2"
    assert cfg.decisions.target_picker == "exact"
    assert cfg.questions_judge == "local"
    assert cfg.questions_allow_children is False
    assert cfg.debug.save_requests is False
    assert cfg.debug.save_everyone is False
    assert cfg.media is not None
    assert dict(cfg.media.config.speakers) == {"kitchen": "media_player.kitchen"}
    assert cfg.media.config.default_room == "kitchen"
    assert cfg.media.config.music_backend == "none"

    assert len(cfg.devices) == 1
    dev = cfg.devices[0]
    assert dev.gateway is True
    assert dev.ceiling == "unknown"
    assert dev.user is None
    ceilings = sorted((acct.ceiling for acct in dev.attested_accounts.values()))
    assert ceilings == ["adult", "adult", "child", "unknown"]
    child_people = [acct.person for acct in dev.attested_accounts.values() if acct.ceiling == "child"]
    assert len(child_people) == 1
    assert cfg.people[child_people[0]].memory is False

    # endpoint.py --check initializes state_dir, so point only state_dir at a writable temp directory.
    check_cfg = tmp_path / "household.json"
    check_cfg.write_text(json.dumps({**raw, "state_dir": str(tmp_path / "state")}), encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "stub-llm")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "stub-decisions")
    monkeypatch.setenv("HA_TOKEN", "stub-ha")
    real_shutdown = HouseholdBrain.shutdown
    shutdown_calls = 0

    async def tracked_shutdown(self: HouseholdBrain) -> None:
        nonlocal shutdown_calls
        shutdown_calls += 1
        await real_shutdown(self)

    monkeypatch.setattr(HouseholdBrain, "shutdown", tracked_shutdown)
    assert endpoint.main(["--config", str(check_cfg), "--check"]) == 0
    assert "configuration valid" in capsys.readouterr().out
    assert shutdown_calls == 1


def test_household_example_allows_omitting_ha_token_env_when_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    raw["ha"].pop("token_env")
    raw["state_dir"] = str(tmp_path / "state")
    assert raw["ha"]["dry_run"] is True
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    cfg = load_config(cfg_path, environ={"LLM_API_KEY": "stub-llm"})
    assert cfg.ha.dry_run is True
    assert cfg.ha.token is None

    monkeypatch.setenv("LLM_API_KEY", "stub-llm")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "stub-decisions")
    monkeypatch.delenv("HA_TOKEN", raising=False)
    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 0
    assert "configuration valid" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["LLM_API_KEY", "HA_TOKEN"])
def test_household_example_refuses_missing_env_secret(missing: str) -> None:
    environ = {"LLM_API_KEY": "stub-llm", "HA_TOKEN": "stub-ha"}
    environ.pop(missing)
    with pytest.raises(ValueError, match=missing):
        load_config(EXAMPLE_JSON, environ=environ)


def test_hosted_allowed_example_loads_and_keeps_guests_children_and_unknown_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert EXAMPLE_LUA.is_file()
    cfg_path = _write_example_with_lua_policy(tmp_path)
    cfg = load_config(cfg_path, environ={"LLM_API_KEY": "stub-llm", "HA_TOKEN": "stub-ha"})
    dispatcher = PolicyDispatcher(
        engines=default_policy_engines(),
        policies=cfg.policy.decisions,
        limits=PolicyLimits(),
    )
    for ceiling, user, guest_hint, holds_private, expected in (
        ("guest", None, False, False, False),
        ("child", None, False, False, False),
        ("unknown", None, False, False, False),
        ("child", "Child One", False, False, False),
        ("adult", "Adult One", True, False, False),
        ("adult", "Adult One", False, True, False),
        ("adult", "Adult One", False, False, True),
    ):
        decision = decide_turn(
            ceiling=ceiling,
            user=user,
            mode="normal",
            guest_hint=guest_hint,
            dispatcher=dispatcher,
        )
        decision = replace(decision, context_private=holds_private)
        assert decision.hosted_allowed is expected

    # Gateway-attested accounts from household.example.json: kitchen-unknown has guest=False
    # (non-null person="Unknown") and must still be refused by missing hosted_models cap.
    dev = cfg.devices[0]
    for acct_id, expected_guest, expected_allowed in (
        ("kitchen-unknown", False, False),
        ("kitchen-child-one", False, False),
        ("kitchen-adult-one", False, True),
    ):
        acct = dev.attested_accounts[acct_id]
        caps = PROFILES[acct.ceiling]
        slot = SlotView(account=acct_id, state=SlotState.IDENTIFIED, person=acct.person, ceiling=acct.ceiling, caps=caps)
        decision = decide_turn(
            ceiling=dev.ceiling,
            user=None,
            mode="normal",
            guest_hint=False,
            speaker=slot,
            dispatcher=dispatcher,
        )
        assert decision.guest is expected_guest
        assert decision.hosted_allowed is expected_allowed

    # Demoted and unattested gateway slots are guest=True and refused.
    for state, account in ((SlotState.DEMOTED, "kitchen-adult-one"), (SlotState.NONE, None)):
        slot = SlotView(account=account, state=state, person=None, ceiling="unknown", caps=PROFILES["unknown"])
        decision = decide_turn(
            ceiling=dev.ceiling,
            user=None,
            mode="normal",
            guest_hint=False,
            speaker=slot,
            dispatcher=dispatcher,
        )
        assert decision.guest is True
        assert decision.hosted_allowed is False

    # Direct check that missing hosted_models cap is refused even for a non-guest, non-private turn.
    assert dispatcher.decide(
        "hosted_allowed",
        HostedAllowedFacts(caps=Cap.LOCAL_ANSWER.value, guest=False, holds_private=False),
    ).value == HostedAllowedOutcome(allowed=False)

    # Confirm the template delegates remaining cases to builtin rather than hard-coding allowed=True.
    adult_turn = decide_turn(
        ceiling="adult",
        user="Adult One",
        mode="normal",
        guest_hint=False,
        dispatcher=dispatcher,
    )
    delegated: list[object] = []

    def deny_builtin(name: str, facts: object, *, depth: int, active: frozenset[str]) -> DecisionResult[object]:
        delegated.append((name, facts))
        assert name == "hosted_allowed"
        return DecisionResult(status=DecisionStatus.DECIDED, value=HostedAllowedOutcome(allowed=False))

    monkeypatch.setattr(dispatcher, "_run_builtin", deny_builtin)
    assert adult_turn.hosted_allowed is False
    assert len(delegated) == 1


def test_household_example_does_not_start_without_its_decision_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({**raw, "state_dir": str(tmp_path / "state")}), encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "stub-llm")
    monkeypatch.setenv("HA_TOKEN", "stub-ha")
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 1
    captured = capsys.readouterr()
    assert "OPENCODE_GO_API_KEY" in captured.out + captured.err


def test_household_example_says_its_placeholder_token_opens_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    monkeypatch.setenv("LLM_API_KEY", "stub-llm")
    monkeypatch.setenv("HA_TOKEN", "stub-ha")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "stub-decisions")
    cfg_path = tmp_path / "household.json"
    for digest, warned in (("0" * 64, True), ("1" * 64, False)):
        raw["devices"][0]["token_sha256"] = digest
        cfg_path.write_text(json.dumps({**raw, "state_dir": str(tmp_path / "state")}), encoding="utf-8")
        caplog.clear()
        assert endpoint.main(["--config", str(cfg_path), "--check"]) == 0
        assert ("still has the example's token_sha256" in caplog.text) is warned


def test_check_names_state_dir_when_it_cannot_be_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = json.loads(EXAMPLE_JSON.read_text(encoding="utf-8"))
    monkeypatch.setenv("LLM_API_KEY", "stub-llm")
    monkeypatch.setenv("HA_TOKEN", "stub-ha")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "stub-decisions")
    (tmp_path / "file").write_text("")
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({**raw, "state_dir": str(tmp_path / "file" / "state")}), encoding="utf-8")
    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 1
    assert 'set "state_dir"' in capsys.readouterr().err
