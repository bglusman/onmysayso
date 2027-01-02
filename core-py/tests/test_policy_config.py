"""Tests for ``household`` config ``"policy"`` section, startup refusals, ``--check``, and file-loaded engines."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
CORE_PY = HERE.parent
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

import endpoint  # noqa: E402
from household.brain import HouseholdBrain, build_household_config  # noqa: E402
from household.config import PolicyConfig, load_config, parse_config  # noqa: E402
from household.decisions import HostedAllowedFacts, HostedAllowedOutcome  # noqa: E402
from household.policy_engine import CompiledPolicy, DelegateFn, PlainDict, PolicyLimits  # noqa: E402
from web_client.server import create_app  # noqa: E402


def _base_raw(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "devices": [
            {"device_id": "adult-dev", "token_sha256": hashlib.sha256(b"adult-tok").hexdigest(),
             "user": "Alice", "ceiling": "adult"},
            {"device_id": "guest-dev", "token_sha256": hashlib.sha256(b"guest-tok").hexdigest(),
             "user": None, "ceiling": "guest"},
        ],
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "local-stub", "private_capable": True},
        "hosted": {"url": "http://127.0.0.1:9/v1", "model": "hosted-stub", "prefer": True},
        "ha": {"url": "http://127.0.0.1:18123", "token": "stub", "dry_run": True, "home_tool": False},
        **extra,
    }


def _write_cfg(tmp_path: Path, raw: dict[str, Any], name: str = "household.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


class _RuleEngine:
    """In-test PolicyEngine interpreting simple line directives loaded from a file."""

    name = "test"

    def __init__(self, handlers: dict[str, Callable[[PlainDict, DelegateFn], PlainDict]]) -> None:
        self._handlers = handlers
        self.compiled: list[tuple[str, str]] = []

    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> CompiledPolicy:
        del limits
        self.compiled.append((name, source))
        rule = source.strip()
        if rule not in self._handlers:
            raise ValueError(f"syntax error in {name}: unknown rule {rule!r}")
        return self._handlers[rule]


def test_omitting_policy_or_using_builtin_preserves_defaults(tmp_path: Path) -> None:
    cfg_omitted = load_config(_write_cfg(tmp_path, _base_raw(tmp_path), "omitted.json"), environ={})
    assert cfg_omitted.policy == PolicyConfig()

    cfg_empty = parse_config(_base_raw(tmp_path, policy={}), environ={})
    assert cfg_empty.policy == PolicyConfig()

    cfg_builtin = parse_config(_base_raw(tmp_path, policy={
        "decisions": {"hosted_allowed": {"engine": "builtin"}},
    }), environ={})
    assert cfg_builtin.policy.decisions["hosted_allowed"].engine == "builtin"

    brain = HouseholdBrain(cfg_builtin)
    try:
        assert brain._policy.decide(
            "hosted_allowed", HostedAllowedFacts(caps=0, guest=True, holds_private=False),
        ).value == HostedAllowedOutcome(allowed=False)
    finally:
        asyncio.run(brain.shutdown())


def test_refuses_unknown_policy_keys_and_decisions(tmp_path: Path) -> None:
    for bad_policy, match in [
        ("bad", "policy must be an object"),
        ({"limits": {"timeout_ms": 20}}, "policy: unknown key.*limits"),
        ({"shared": {}}, "policy: unknown key.*shared"),
        ({"bogus": 1}, "policy: unknown key.*bogus"),
        ({"decisions": []}, "policy.decisions must be an object"),
        ({"decisions": {"not_a_decision": {"engine": "builtin"}}}, "unknown policy decision.*not_a_decision"),
        ({"decisions": {"hosted_allowed": "bad"}}, "must be an object"),
        ({"decisions": {"hosted_allowed": {"engine": "builtin", "extra": 1}}}, "policy.decisions.hosted_allowed: unknown key.*extra"),
        ({"decisions": {"hosted_allowed": {"engine": "builtin", "file": "a.txt"}}}, "builtin engine does not use a file"),
        ({"decisions": {"hosted_allowed": {"engine": "builtin", "delegates": ["turn_access"]}}}, "builtin engine does not take delegates"),
        ({"decisions": {"hosted_allowed": {"engine": ""}}}, "engine must be a non-empty string"),
    ]:
        with pytest.raises(ValueError, match=match):
            parse_config(_base_raw(tmp_path, policy=bad_policy), environ={})


def test_refuses_duplicate_decision_key_in_json(tmp_path: Path) -> None:
    raw_text = json.dumps(_base_raw(tmp_path))[:-1] + (
        ', "policy": {"decisions": {"hosted_allowed": {"engine": "builtin"}, '
        '"hosted_allowed": {"engine": "builtin"}}}}'
    )
    cfg_path = tmp_path / "dup.json"
    cfg_path.write_text(raw_text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: 'hosted_allowed'"):
        load_config(cfg_path, environ={})


def test_refuses_unavailable_engine(tmp_path: Path) -> None:
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "ha.lua").write_text("function decide(facts) return {allowed = true} end", encoding="utf-8")
    for eng in ("starlark", "missing"):
        raw = _base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": eng, "file": "ha.lua"}},
        })
        with pytest.raises(ValueError, match=f"unknown engine '{eng}'"):
            parse_config(raw, environ={})

    lua_raw = _base_raw(tmp_path, policy={
        "dir": str(pdir),
        "decisions": {"hosted_allowed": {"engine": "lua", "file": "ha.lua"}},
    })
    assert parse_config(lua_raw, environ={}).policy.decisions["hosted_allowed"].engine == "lua"
    with pytest.raises(ValueError, match="unknown engine 'lua'"):
        parse_config(lua_raw, environ={}, policy_engines={})


def test_refuses_missing_or_unreadable_policy_files_and_bad_dir(tmp_path: Path) -> None:
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "subdir").mkdir()
    bad_utf8 = pdir / "bad_utf8.test"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    unreadable = pdir / "unreadable.test"
    unreadable.write_text("allow_all", encoding="utf-8")

    eng = {"test": _RuleEngine({"allow_all": lambda _f, _d: {"allowed": True}})}

    with pytest.raises(ValueError, match="policy.dir must be an existing directory"):
        parse_config(_base_raw(tmp_path, policy={"dir": str(tmp_path / "nope")}), environ={}, policy_engines=eng)

    with pytest.raises(ValueError, match="policy.dir is required"):
        parse_config(_base_raw(tmp_path, policy={
            "decisions": {"hosted_allowed": {"engine": "test", "file": "x.test"}},
        }), environ={}, policy_engines=eng)

    with pytest.raises(ValueError, match="does not exist"):
        parse_config(_base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": "test", "file": "missing.test"}},
        }), environ={}, policy_engines=eng)

    for bad_file, match in [
        ("", "non-empty relative path"),
        ("subdir", "not a regular file"),
        (".", "not a regular file"),
        ("bad_utf8.test", "unreadable"),
    ]:
        with pytest.raises(ValueError, match=match):
            parse_config(_base_raw(tmp_path, policy={
                "dir": str(pdir),
                "decisions": {"hosted_allowed": {"engine": "test", "file": bad_file}},
            }), environ={}, policy_engines=eng)

    if os.geteuid() != 0:
        unreadable.chmod(0o000)
        try:
            with pytest.raises(ValueError, match="unreadable"):
                parse_config(_base_raw(tmp_path, policy={
                    "dir": str(pdir),
                    "decisions": {"hosted_allowed": {"engine": "test", "file": "unreadable.test"}},
                }), environ={}, policy_engines=eng)
        finally:
            unreadable.chmod(0o644)


def test_refuses_path_escaping_policy_dir_including_symlinks(tmp_path: Path) -> None:
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "sub").mkdir()
    outside = tmp_path / "outside.test"
    outside.write_text("allow_all", encoding="utf-8")
    sibling_dir = tmp_path / "policies_other"
    sibling_dir.mkdir()
    (sibling_dir / "trap.test").write_text("allow_all", encoding="utf-8")

    (pdir / "link_outside.test").symlink_to(outside)
    (pdir / "link_dangling.test").symlink_to(tmp_path / "does_not_exist.test")
    (pdir / "link_dir").symlink_to(tmp_path)
    (pdir / "loop_a.test").symlink_to(pdir / "loop_b.test")
    (pdir / "loop_b.test").symlink_to(pdir / "loop_a.test")

    eng = {"test": _RuleEngine({"allow_all": lambda _f, _d: {"allowed": True}})}
    for bad_path in (
        "../outside.test",
        "sub/../../outside.test",
        "../policies_other/trap.test",
        str(outside),
        "link_outside.test",
        "link_dangling.test",
        "link_dir/outside.test",
    ):
        with pytest.raises(ValueError, match="escapes policy.dir"):
            parse_config(_base_raw(tmp_path, policy={
                "dir": str(pdir),
                "decisions": {"hosted_allowed": {"engine": "test", "file": bad_path}},
            }), environ={}, policy_engines=eng)

    with pytest.raises(ValueError, match="policy.decisions.hosted_allowed.file is invalid"):
        parse_config(_base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": "test", "file": "loop_a.test"}},
        }), environ={}, policy_engines=eng)

    # A relative file or symlink staying inside policy.dir is allowed.
    (pdir / "sub" / "ok.test").write_text("allow_all", encoding="utf-8")
    (pdir / "link_inside.test").symlink_to(pdir / "sub" / "ok.test")
    for good_path in ("sub/ok.test", "link_inside.test"):
        cfg = parse_config(_base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": "test", "file": good_path}},
        }), environ={}, policy_engines=eng)
        assert cfg.policy.decisions["hosted_allowed"].source == "allow_all"


def test_refuses_unknown_delegates_and_delegation_cycles(tmp_path: Path) -> None:
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "rule.test").write_text("noop", encoding="utf-8")
    eng = {"test": _RuleEngine({"noop": lambda _f, _d: {"allowed": False}})}

    with pytest.raises(ValueError, match="unknown delegate target 'shared_helper'"):
        parse_config(_base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": ["shared_helper"]}},
        }), environ={}, policy_engines=eng)

    with pytest.raises(ValueError, match="delegates must be a list of strings"):
        parse_config(_base_raw(tmp_path, policy={
            "dir": str(pdir),
            "decisions": {"hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": "builtin"}},
        }), environ={}, policy_engines=eng)

    for bad_decisions in (
        {"hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": ["hosted_allowed"]}},
        {
            "hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": ["turn_access"]},
            "turn_access": {"engine": "test", "file": "rule.test", "delegates": ["hosted_allowed"]},
        },
        {"hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": ["model_route"]}},
        {
            "model_route": {"engine": "test", "file": "rule.test", "delegates": ["builtin"]},
            "hosted_allowed": {"engine": "test", "file": "rule.test", "delegates": ["model_route"]},
        },
    ):
        with pytest.raises(ValueError, match="delegation cycle"):
            parse_config(_base_raw(tmp_path, policy={"dir": str(pdir), "decisions": bad_decisions}),
                         environ={}, policy_engines=eng)


def test_endpoint_check_command_reports_policy_errors_and_passes_when_valid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    good_path = _write_cfg(tmp_path, _base_raw(tmp_path, policy={
        "decisions": {"hosted_allowed": {"engine": "builtin"}},
    }), "good.json")
    assert endpoint.main(["--config", str(good_path), "--check"]) == 0
    assert "configuration valid" in capsys.readouterr().out

    pdir = tmp_path / "policies"
    pdir.mkdir()
    outside = tmp_path / "outside.lua"
    outside.write_text("return {}", encoding="utf-8")
    (pdir / "escape.lua").symlink_to(outside)
    (pdir / "good.lua").write_text("function decide(facts) return {allowed = true} end", encoding="utf-8")
    (pdir / "bad_syntax.lua").write_text("function decide(facts return end", encoding="utf-8")
    (pdir / "no_decide.lua").write_text("local x = 1", encoding="utf-8")

    good_lua = _write_cfg(tmp_path, _base_raw(tmp_path, policy={
        "dir": str(pdir),
        "decisions": {"hosted_allowed": {"engine": "lua", "file": "good.lua"}},
    }), "good_lua.json")
    assert endpoint.main(["--config", str(good_lua), "--check"]) == 0
    assert "configuration valid" in capsys.readouterr().out

    for bad_name, raw_text in [
        ("dup_check.json", json.dumps(_base_raw(tmp_path))[:-1] + ', "policy": {"decisions": {"hosted_allowed": {"engine": "builtin"}, "hosted_allowed": {"engine": "builtin"}}}}'),
        ("eng_check.json", json.dumps(_base_raw(tmp_path, policy={"dir": str(pdir), "decisions": {"hosted_allowed": {"engine": "lua", "file": "escape.lua"}}}))),
        ("syntax_check.json", json.dumps(_base_raw(tmp_path, policy={"dir": str(pdir), "decisions": {"hosted_allowed": {"engine": "lua", "file": "bad_syntax.lua"}}}))),
        ("missing_decide_check.json", json.dumps(_base_raw(tmp_path, policy={"dir": str(pdir), "decisions": {"hosted_allowed": {"engine": "lua", "file": "no_decide.lua"}}}))),
        ("key_check.json", json.dumps(_base_raw(tmp_path, policy={"shared": {}}))),
    ]:
        p = tmp_path / bad_name
        p.write_text(raw_text, encoding="utf-8")
        assert endpoint.main(["--config", str(p), "--check"]) == 1
        captured = capsys.readouterr()
        assert "PROBLEM " in captured.err
        assert "configuration has problems" in captured.out
        assert endpoint.main(["--config", str(p)]) == 1


class _ScriptedLLM:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, Any]], _tools: list[dict[str, Any]], **_kw: Any) -> Iterator[tuple[str, str]]:
        self.calls.append(messages[-1]["content"])
        yield ("text", f"reply from {self.label}")


def test_file_loaded_test_engine_runs_through_config_and_brain(tmp_path: Path) -> None:
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "hosted_allowed.test").write_text("allow_guests_no_private\n", encoding="utf-8")
    (pdir / "broken.test").write_text("not_valid_syntax\n", encoding="utf-8")

    def _allow_guests(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
        if facts["guest"] and not facts["holds_private"]:
            return {"allowed": True}
        return delegate("builtin", None)

    engine = _RuleEngine({"allow_guests_no_private": _allow_guests})

    bad_cfg = load_config(_write_cfg(tmp_path, _base_raw(tmp_path, policy={
        "dir": "./policies",
        "decisions": {"hosted_allowed": {"engine": "test", "file": "broken.test"}},
    }), "bad_compile.json"), environ={}, policy_engines={"test": engine})
    with pytest.raises(ValueError, match="syntax error in hosted_allowed"):
        build_household_config(bad_cfg, policy_engines={"test": engine})

    # Without passing policy_engines to HouseholdBrain, the non-builtin engine is refused at brain startup too.
    good_path = _write_cfg(tmp_path, _base_raw(tmp_path, policy={
        "dir": "./policies",
        "decisions": {
            "hosted_allowed": {"engine": "test", "file": "hosted_allowed.test", "delegates": ["builtin"]},
        },
    }), "good_test.json")
    hh_cfg = load_config(good_path, environ={}, policy_engines={"test": engine})
    with pytest.raises(ValueError, match="unknown engine 'test'"):
        build_household_config(hh_cfg)

    cfg = build_household_config(hh_cfg, policy_engines={"test": engine})
    assert engine.compiled[-1] == ("hosted_allowed", "allow_guests_no_private\n")
    local_stub = _ScriptedLLM("local")
    hosted_stub = _ScriptedLLM("hosted")
    assert cfg.brain is not None
    cfg.brain._local_llm = local_stub  # type: ignore[assignment]
    cfg.brain._hosted_llm = hosted_stub  # type: ignore[assignment]
    app = create_app(cfg)

    async def _say(device_id: str, token: str, mode: str) -> str:
        in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await in_q.put({"type": "websocket.connect"})
        task = asyncio.create_task(app(
            {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "wss",
             "subprotocols": [], "client": ("stub", 0)},
            in_q.get, out_q.put,
        ))
        assert (await asyncio.wait_for(out_q.get(), 5.0))["type"] == "websocket.accept"
        await in_q.put({"type": "websocket.receive", "text": json.dumps({
            "type": "hello", "protocol": 1, "device_id": device_id, "token": token, "client_kind": "satellite",
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        })})
        assert json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])["type"] == "hello.ok"
        await in_q.put({"type": "websocket.receive", "text": json.dumps({
            "type": "turn.start", "turn_id": f"t-{device_id}", "input": "text", "text": "Hi.", "privacy_hint": mode,
        })})
        said = ""
        while True:
            ev = json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])
            if ev.get("type") == "reply.text" and not ev.get("interim"):
                said += ev["delta"]
            if ev.get("type") == "reply.done":
                assert ev["reason"] == "complete"
                break
        await in_q.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 3.0)
        return said

    async def _run() -> None:
        await cfg.brain.startup()  # type: ignore[union-attr]
        try:
            assert "reply from hosted" in await _say("guest-dev", "guest-tok", "normal")
            assert "reply from hosted" in await _say("adult-dev", "adult-tok", "private")
        finally:
            await cfg.brain.shutdown()  # type: ignore[union-attr]

    asyncio.run(_run())
    assert hosted_stub.calls == ["Hi.", "Hi."]  # the guest by the household's rule; "just for me" is no reason to stay home
    assert local_stub.calls == []


def test_a_key_written_twice_elsewhere_is_tolerated_but_two_policy_sections_are_not() -> None:
    from household.config import _load_config_json

    assert _load_config_json('{"language": "en", "language": "fr"}') == {"language": "fr"}
    assert _load_config_json('{"ha": {"url": "a", "url": "b"}, "policy": {}}')["ha"] == {"url": "b"}
    with pytest.raises(ValueError, match="duplicate JSON key: 'policy'"):
        _load_config_json('{"policy": {}, "policy": {}}')
