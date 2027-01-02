"""Tests for ``household.policy_lua``: Lua 5.4 sandbox, limits, isolation, delegation, and end-to-end turns."""

from __future__ import annotations

import gc
import asyncio
import dataclasses
import hashlib
import html
import itertools
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lupa")

HERE = Path(__file__).resolve().parent
CORE_PY = HERE.parent
REPO_ROOT = CORE_PY.parent
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))
sys.path.insert(0, str(HERE))

import call_rig  # noqa: E402

import endpoint  # noqa: E402
from household import policy_engine as pe  # noqa: E402
from onmysayso_tools.alarm_skills import AlarmStopFacts, RemindOthersFacts  # noqa: E402
from onmysayso_tools.books_skill import BooksFacts  # noqa: E402
from onmysayso_tools.list_skill import ListAccessFacts  # noqa: E402
from onmysayso_tools.calendar_skill import CalendarAccessFacts  # noqa: E402
from household.brain import build_household_config  # noqa: E402
from household.config import load_config  # noqa: E402
from household.decisions import (  # noqa: E402
    AskFirstFacts,
    CarriedYesFacts,
    DecisionStatus,
    HostedAllowedFacts,
    HostedVoiceFacts,
    HostedAllowedOutcome,
    MemoryKeepFacts,
    MemoryKeepOutcome,
    MemoryReadsFacts,
    MemoryReadsOutcome,
    MemoryStartFacts,
    MemoryVisibilityFacts,
    MistakeCaptureFacts,
    ModelRouteFacts,
    OpenQuestionFacts,
    SkillChoiceFacts,
    TurnAccessFacts,
    TurnAccessOutcome,
    SttHintsFacts,
    UnsureWakeFacts,
    decide,
)
from household.policy_engine import DECISION_NAMES, PolicyDispatcher, PolicyLimits, PolicySpec  # noqa: E402
from household.policy_lua import LuaPolicyEngine, script_time  # noqa: E402
from household.policy_trial import try_policy  # noqa: E402
from onmysayso_programs.runner import run_program  # noqa: E402
from onmysayso_voice.speakerid.access import Cap, DeviceProfile  # noqa: E402
from household.authority import ProfileName  # noqa: E402
from web_client.server import create_app  # noqa: E402

EXAMPLE_LUA = REPO_ROOT / "docs" / "examples" / "hosted_allowed.lua"


def _dispatcher(source: str, *, decision: str = "hosted_allowed", delegates: tuple[str, ...] = (),
                limits: PolicyLimits | None = None, engine: LuaPolicyEngine | None = None) -> PolicyDispatcher:
    return PolicyDispatcher(
        engines={"lua": engine or LuaPolicyEngine()},
        policies={decision: PolicySpec(engine="lua", source=source, delegates=delegates)},
        limits=limits or PolicyLimits(),
    )


def _guest_facts(*, caps: int = Cap.LOCAL_ANSWER.value, holds_private: bool = False) -> HostedAllowedFacts:
    return HostedAllowedFacts(caps=caps, guest=True, holds_private=holds_private)


class _ScriptedLLM:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, Any]], _tools: list[dict[str, Any]], **_kw: Any) -> Iterator[tuple[str, str]]:
        self.calls.append(messages[-1]["content"])
        yield ("text", f"reply from {self.label}")


def test_example_policy_runs_end_to_end_through_real_turns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert EXAMPLE_LUA.is_file()
    pdir = tmp_path / "policies"
    pdir.mkdir()
    shutil.copy2(EXAMPLE_LUA, pdir / "hosted_allowed.lua")
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "devices": [
            {"device_id": "adult-dev", "token_sha256": hashlib.sha256(b"adult-tok").hexdigest(),
             "user": "Alice", "ceiling": "adult"},
            {"device_id": "guest-dev", "token_sha256": hashlib.sha256(b"guest-tok").hexdigest(),
             "user": None, "ceiling": "guest"},
        ],
        "llm": {"url": "http://local.invalid/v1", "model": "local-stub", "private_capable": True},
        "hosted": {"url": "http://hosted.invalid/v1", "model": "hosted-stub", "prefer": True},
        "ha": {"url": "http://ha.invalid", "token": "stub", "dry_run": True, "home_tool": False},
        "policy": {
            "dir": "./policies",
            "decisions": {
                "hosted_allowed": {"engine": "lua", "file": "hosted_allowed.lua", "delegates": ["builtin"]},
            },
        },
    }), encoding="utf-8")

    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 0
    assert "configuration valid" in capsys.readouterr().out

    cfg = build_household_config(load_config(cfg_path, environ={}))
    local_stub = _ScriptedLLM("local")
    hosted_stub = _ScriptedLLM("hosted")
    assert cfg.brain is not None
    cfg.brain._local_llm = local_stub  # type: ignore[assignment]
    cfg.brain._hosted_llm = hosted_stub  # type: ignore[assignment]
    app = create_app(cfg)

    async def _say(device_id: str, token: str, mode: str, text: str) -> str:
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
            "type": "turn.start", "turn_id": f"t-{device_id}-{mode}", "input": "text", "text": text, "privacy_hint": mode,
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
            assert "reply from local" in await _say("guest-dev", "guest-tok", "normal", "guest public")
            assert "reply from local" in await _say("guest-dev", "guest-tok", "private", "guest private")
            assert "reply from hosted" in await _say("adult-dev", "adult-tok", "normal", "adult public")
            assert "reply from local" in await _say("adult-dev", "adult-tok", "private", "adult private")
        finally:
            await cfg.brain.shutdown()  # type: ignore[union-attr]

    asyncio.run(_run())
    assert hosted_stub.calls == ["adult public"]
    assert local_stub.calls == ["guest public", "guest private", "adult private"]


def test_example_policy_keeps_child_and_unidentified_turns_local() -> None:
    d_example = _dispatcher(EXAMPLE_LUA.read_text(encoding="utf-8"), delegates=("builtin",))
    for ceiling, user, guest_hint, holds_private, expected in (
        ("child", None, False, False, False),
        ("shared", None, False, False, False),
        ("guest", None, False, False, False),
        ("unknown", None, False, False, False),
        ("child", "Kid", False, False, False),
        ("teen", "Teen", False, False, False),
        ("adult", "Alice", True, False, False),
        ("adult", "Alice", False, True, False),
        ("adult", "Alice", False, False, True),
    ):
        ta = decide("turn_access", TurnAccessFacts(
            ceiling=ceiling, device_user=user, is_gateway=False, mode="normal", guest_hint=guest_hint,
            limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
            playing=False, turn_source=None, voice_recognized=False, place="home",
        )).value
        assert ta is not None
        hf = HostedAllowedFacts(
            caps=ta.caps,
            guest=ta.profile == ProfileName.GUEST.value or ta.person is None,
            holds_private=holds_private,
        )
        assert d_example.decide("hosted_allowed", hf).value == HostedAllowedOutcome(allowed=expected), (
            ceiling, user, guest_hint, holds_private,
        )


def test_delegate_builtin_omitted_and_cross_decision_with_empty_caps() -> None:
    d_omitted = _dispatcher(
        'function decide(facts) return delegate("builtin") end',
        delegates=("builtin",),
    )
    assert d_omitted.decide("hosted_allowed", _guest_facts(caps=0)).value == HostedAllowedOutcome(allowed=False)

    d_example = _dispatcher(EXAMPLE_LUA.read_text(encoding="utf-8"), delegates=("builtin",))
    assert d_example.decide("hosted_allowed", _guest_facts(caps=0, holds_private=False)).value == HostedAllowedOutcome(allowed=False)
    assert d_example.decide("hosted_allowed", _guest_facts(caps=0, holds_private=True)).value == HostedAllowedOutcome(allowed=False)

    d_cross = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies={
            "hosted_allowed": PolicySpec(
                engine="lua",
                source='function decide(f) return { allowed = f.guest and not f.holds_private } end',
            ),
            "model_route": PolicySpec(
                engine="lua",
                source=(
                    'function decide(f)\n'
                    '  local h = delegate("hosted_allowed", { caps = f.caps, guest = f.guest, holds_private = f.holds_private })\n'
                    '  return {\n'
                    '    use_hosted = f.prefer_hosted and h.allowed,\n'
                    '    private_model_available = f.has_local and f.local_is_private,\n'
                    '    viewer_local = false,\n'
                    '    prompt_is_hosted = f.prefer_hosted and h.allowed,\n'
                    '    private_warning_kind = "none",\n'
                    '  }\n'
                    'end\n'
                ),
                delegates=("hosted_allowed",),
            ),
        },
    )
    mr = d_cross.decide("model_route", ModelRouteFacts(
        caps=Cap.NONE.value, guest=True, private_turn=False, holds_private=False, no_store=False,
        own_private_reader=False, prefer_hosted=True, has_local=True, local_is_private=True,
        unsure_whose=False, zone_can_store=True,
    )).value
    assert mr is not None and mr.use_hosted is True


def test_isolation_nothing_survives_across_calls_policies_or_run_program() -> None:
    src_mutating = """
    local calls = 0
    leaked_global = (leaked_global or 0) + 1
    function decide(facts)
        calls = calls + 1
        table.insert = nil
        math.abs = function() return -1 end
        return { allowed = (calls > 1) or (leaked_global > 1) }
    end
    """
    src_reader = """
    function decide(facts)
        local t = {}
        table.insert(t, math.abs(-5))
        return { allowed = (leaked_global == nil) and (t[1] == 5) }
    end
    """
    dispatcher = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies={
            "hosted_allowed": PolicySpec(engine="lua", source=src_mutating),
            "memory_reads": PolicySpec(
                engine="lua",
                source=(
                    'function decide(f) local t = {}; table.insert(t, math.abs(-5)); '
                    'return { allow_core_private_lookup = (leaked_global == nil) and (t[1] == 5), '
                    'disallow_private_reads = false } end'
                ),
            ),
        },
    )
    assert dispatcher.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
    assert dispatcher.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
    assert dispatcher.decide("memory_reads", MemoryReadsFacts(use_hosted=False, viewer_local=True)).value == MemoryReadsOutcome(
        allow_core_private_lookup=True, disallow_private_reads=False,
    )
    assert _dispatcher(src_reader).decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=True)

    # Policy execution does not affect run_program and vice versa.
    class _StubHost:
        def names(self) -> frozenset[str]:
            return frozenset()
        def call(self, _n: str, _a: dict[str, Any]) -> str:
            return ""

    prog_res = run_program("leaked_global = 99; return 'ok'", _StubHost())
    assert prog_res.ok and prog_res.output == "ok"
    assert _dispatcher(src_reader).decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=True)


def test_limits_enforce_steps_time_memory_and_log_no_facts(caplog: pytest.LogCaptureFixture) -> None:
    # 1. Step limit
    d_steps = _dispatcher(
        "function decide(facts) while true do end end",
        limits=PolicyLimits(max_steps=500, timeout_ms=500),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res = d_steps.decide("hosted_allowed", _guest_facts())
    assert res.value == HostedAllowedOutcome(allowed=False)
    assert any("hosted_allowed" in r.message and "PolicyStepLimitError" in r.message for r in caplog.records)
    assert all("holds_private" not in r.message and "local_answer" not in r.message for r in caplog.records)

    # 2. Time limit (deterministic clock + real wall-clock timeout)
    caplog.clear()
    ticks = iter([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    d_clock = _dispatcher(
        "function decide(facts) local s = 0; for i = 1, 1000 do s = s + i end; return { allowed = true } end",
        limits=PolicyLimits(max_steps=100_000, timeout_ms=10),
        engine=LuaPolicyEngine(clock=lambda: next(ticks, 1.0)),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res_t = d_clock.decide("hosted_allowed", _guest_facts())
    assert res_t.value == HostedAllowedOutcome(allowed=False)
    assert any("hosted_allowed" in r.message and "TimeoutError" in r.message and "limit=cpu" in r.message for r in caplog.records)

    caplog.clear()
    d_cpu = _dispatcher(
        "function decide(facts) while true do end end",
        limits=PolicyLimits(max_steps=50_000_000, timeout_ms=2),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        assert d_cpu.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
    assert any("hosted_allowed" in r.message and "TimeoutError" in r.message and "limit=cpu" in r.message for r in caplog.records)

    # 3. Memory limit (then subsequent call in fresh VM still works)
    caplog.clear()
    d_mem = _dispatcher(
        'function decide(facts) if facts.guest then local s = "x"; for i = 1, 30 do s = s .. s end end; return { allowed = true } end',
        limits=PolicyLimits(max_memory_kb=128, max_steps=500_000, timeout_ms=500),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        assert d_mem.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
    assert any("hosted_allowed" in r.message and "LuaMemoryError" in r.message for r in caplog.records)
    assert d_mem.decide("hosted_allowed", HostedAllowedFacts(caps=0, guest=False, holds_private=False)).value == HostedAllowedOutcome(allowed=True)


ESCAPE_SCRIPTS = [
    pytest.param('function decide(f) os.execute("id"); return {allowed=true} end', id="os-execute"),
    pytest.param('function decide(f) return {allowed=(os.getenv("HOME") ~= nil)} end', id="os-getenv"),
    pytest.param('function decide(f) io.open("/etc/passwd", "r"); return {allowed=true} end', id="io-open"),
    pytest.param('function decide(f) io.popen("ls"); return {allowed=true} end', id="io-popen"),
    pytest.param('function decide(f) return {allowed=require("os") ~= nil} end', id="require"),
    pytest.param('function decide(f) return {allowed=load("return true")()} end', id="load"),
    pytest.param('function decide(f) return {allowed=loadstring("return true")()} end', id="loadstring"),
    pytest.param('function decide(f) dofile("/etc/passwd"); return {allowed=true} end', id="dofile"),
    pytest.param('function decide(f) loadfile("/etc/passwd"); return {allowed=true} end', id="loadfile"),
    pytest.param('function decide(f) debug.sethook(); while true do end end', id="debug-sethook"),
    pytest.param('function decide(f) debug.getinfo(1); return {allowed=true} end', id="debug-getinfo"),
    pytest.param('function decide(f) debug.getupvalue(delegate, 1); return {allowed=true} end', id="debug-getupvalue"),
    pytest.param('function decide(f) local ok = pcall(function() while true do end end); return {allowed=not ok} end', id="pcall"),
    pytest.param('function decide(f) local ok = xpcall(function() return 1 end, function() return true end); return {allowed=ok} end', id="xpcall"),
    pytest.param('function decide(f) local co = coroutine.create(function() while true do end end); return {allowed=true} end', id="coroutine-create"),
    pytest.param('function decide(f) local w = coroutine.wrap(function() end); w(); return {allowed=true} end', id="coroutine-wrap"),
    pytest.param('function decide(f) return {allowed=(getmetatable("") ~= nil)} end', id="getmetatable-str"),
    pytest.param('function decide(f) setmetatable({}, {}); return {allowed=true} end', id="setmetatable"),
    pytest.param('function decide(f) rawset({}, "a", 1); return {allowed=true} end', id="rawset"),
    pytest.param('function decide(f) return {allowed=(string.rep("a", 3) == "aaa")} end', id="string-rep"),
    pytest.param('function decide(f) return {allowed=(("a"):rep(3) == "aaa")} end', id="str-method-rep"),
    pytest.param('function decide(f) ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"):find("a?a?a?a?a?a?a?a?a?a?aaaaaaaaaa"); return {allowed=true} end', id="str-method-find"),
    pytest.param('function decide(f) string.gsub("aaaa", "a", "b"); return {allowed=true} end', id="string-gsub"),
    pytest.param('function decide(f) string.match("aaaa", "a+"); return {allowed=true} end', id="string-match"),
    pytest.param('function decide(f) string.gmatch("aaaa", "a"); return {allowed=true} end', id="string-gmatch"),
    pytest.param('function decide(f) string.dump(function() end); return {allowed=true} end', id="string-dump"),
    pytest.param('function decide(f) python.eval("1+1"); return {allowed=true} end', id="python-eval"),
    pytest.param('function decide(f) return {allowed=(_G.os ~= nil)} end', id="root-global"),
    pytest.param('function decide(f) return {allowed=(delegate.__globals__ ~= nil)} end', id="delegate-attr"),
    pytest.param('function decide(f) local t = {}; for i = 1, 1000000 do t[i] = string.sub("abcdefghij", 1, 10) .. i end; return {allowed=true} end', id="table-oom"),
    pytest.param('function decide(f) local t = {}; t.self = t; return t end', id="cyclic-return"),
    pytest.param('function decide(f) return nil end', id="nil-return"),
    pytest.param('function decide(f) return {allow = true} end', id="typo-key"),
    pytest.param('function decide(f) return {allowed = 1} end', id="int-bool"),
    pytest.param('function decide(f) return {allowed = 1.5} end', id="float-return"),
    pytest.param('function decide(f) return {allowed = function() return true end} end', id="fn-return"),
    pytest.param('function decide(f) return delegate("turn_access") end', id="undeclared-delegate"),
    pytest.param('function decide(f) return delegate(123) end', id="bad-delegate-target-type"),
    pytest.param('function decide(f) return delegate("builtin", "bad") end', id="bad-delegate-facts-type"),
    pytest.param('function decide(f) return {allowed=(_enter_host ~= nil)} end', id="hook-enter-host"),
    pytest.param('function decide(f) return {allowed=(_leave_host ~= nil)} end', id="hook-leave-host"),
    pytest.param('function decide(f) return {allowed=(_check_abort ~= nil)} end', id="hook-check-abort"),
    pytest.param('function decide(f) return {allowed=(_check_deadline ~= nil)} end', id="hook-check-deadline"),
    pytest.param('function decide(f) return {allowed=(_on_step_limit ~= nil)} end', id="hook-on-step-limit"),
    pytest.param('function decide(f) return {allowed=(_get_source ~= nil)} end', id="hook-get-source"),
    pytest.param(
        'function decide(f) _enter_host(); local s = "x"; for i = 1, 22 do s = s .. s end; '
        'return {allowed=(#s > 1000000)} end',
        id="hook-enter-host-lift-mem",
    ),
]


@pytest.mark.parametrize("source", ESCAPE_SCRIPTS)
def test_escape_and_invalid_result_attempts_fail_closed(source: str) -> None:
    d = _dispatcher(source, delegates=("builtin",), limits=PolicyLimits(max_steps=5000, max_memory_kb=256, timeout_ms=200))
    res = d.decide("hosted_allowed", _guest_facts())
    assert res.status is DecisionStatus.DECIDED
    assert res.value == HostedAllowedOutcome(allowed=False)


def test_startup_rejects_syntax_bytecode_missing_decide_and_bad_init(tmp_path: Path) -> None:
    engine = LuaPolicyEngine()
    for bad_syntax in ("function decide(f return end", "\x1bLua\x54\x00\x19\x93\r\n\x1a\n"):
        with pytest.raises(SyntaxError):
            engine.compile(bad_syntax, name="hosted_allowed", limits=PolicyLimits())

    for bad_init in (
        "local x = 1",
        "decide = true",
        "while true do end",
        'local s = "x"; for i = 1, 30 do s = s .. s end',
        'delegate("builtin")',
    ):
        with pytest.raises(ValueError):
            engine.compile(bad_init, name="hosted_allowed", limits=PolicyLimits(max_steps=500, max_memory_kb=128))

    # Through HouseholdBrain startup
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "broken.lua").write_text("function decide(f", encoding="utf-8")
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [],
        "llm": {"url": "http://local.invalid/v1", "model": "m"},
        "ha": {"url": "http://ha.invalid", "token": "t", "dry_run": True},
        "policy": {"dir": "./policies", "decisions": {"hosted_allowed": {"engine": "lua", "file": "broken.lua"}}},
    }), encoding="utf-8")
    hh_cfg = load_config(cfg_path, environ={})
    with pytest.raises(SyntaxError):
        build_household_config(hh_cfg)


def _listening_media_facts() -> Any:
    from onmysayso_tools.media import ListeningMediaFacts

    return ListeningMediaFacts(kind="music", room="living room", source="wake")


def _media_room_facts() -> Any:
    from onmysayso_tools.media import MediaRoomFacts

    return MediaRoomFacts(room_known=True, room_has_speaker=False, has_default_room=True, private_room=False, action_kind="start", single_speaker=False)


def _announce_facts() -> Any:
    from onmysayso_tools.announce_skill import AnnounceFacts

    return AnnounceFacts(
        speaker_profile="adult", speaker_guest=False, speaker_lowered=False, speaker_voice_known=True,
        perhaps_the_tv=False, private_turn=False, asking_room="kitchen", target_room="office",
        target_is_asking_room=False, target_scope="room", hour=12, minute=0, recent_count=0, text_chars=16,
    )


_ROUND_TRIP_CASES: list[tuple[str, Any]] = [
    ("turn_access", TurnAccessFacts(
        ceiling="shared", device_user=None, is_gateway=False, mode="normal", guest_hint=True,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )),
    ("turn_access", TurnAccessFacts(
        ceiling="adult", device_user="Alice", is_gateway=False, mode="normal", guest_hint=True,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )),
    ("turn_access", TurnAccessFacts(
        ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False,
        limit=None, speaker_state="identified", speaker_person="Alice", speaker_ceiling="adult",
        speaker_caps=Cap.LOCAL_ANSWER.value, others_listening=False,
        playing=True, turn_source="wake", voice_recognized=False, place="home",
    )),
    ("turn_access", TurnAccessFacts(
        ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False,
        limit="teen", speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )),
    ("hosted_allowed", HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False)),
    ("model_route", ModelRouteFacts(
        caps=(Cap.LOCAL_ANSWER | Cap.HOSTED_MODELS).value, guest=False, private_turn=False, holds_private=False,
        no_store=False, own_private_reader=False, prefer_hosted=True, has_local=True, local_is_private=True,
        unsure_whose=False, zone_can_store=True,
    )),
    ("memory_reads", MemoryReadsFacts(use_hosted=False, viewer_local=True)),
    ("memory_visibility", MemoryVisibilityFacts(private_turn=False, keeps_to_self=True, private_context=False)),
    ("memory_start", MemoryStartFacts(
        smoke=False, no_store=False, guest=False, may_write_memory=True,
        save_requests=True, save_everyone=False, history_all_storable=True, history_traceable_all=True,
    )),
    ("memory_keep", MemoryKeepFacts(
        storable=False, keeps_all=False, zone_can_store=None, place_keeps=None,
        save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
    )),
    ("memory_keep", MemoryKeepFacts(
        storable=True, keeps_all=False, zone_can_store=True, place_keeps=None,
        save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
    )),
    ("ask_first", AskFirstFacts(enabled=True, in_activity=False, wondering=True, asked_previously=False)),
    ("open_question", OpenQuestionFacts(
        turn_source="followup", speaker_profile="child", speaker_lowered=True, speaker_guest=False,
        asked_by_profile="adult", same_account=True, room="kitchen", within_window=True,
    )),
    ("unsure_wake", UnsureWakeFacts(in_band=True)),
    ("skill_choice", SkillChoiceFacts(reasons={"alpha": "own", "beta": "catalogue"}, order=("beta", "alpha"))),
    ("carried_yes", CarriedYesFacts(how="session", alike=False, kind="confirm")),
    ("hosted_voice", HostedVoiceFacts(caps=0, guest=True, notice=True)),
    ("mistake_capture", MistakeCaptureFacts(
        profile="adult", guest=False, lowered=False, voice_known=True, perhaps_the_tv=False,
        private_turn=False, no_store=False, count_today=0, room="kitchen", place="home",
    )),
    ("listening_media", _listening_media_facts()),
    ("media_room", _media_room_facts()),
    ("announce", _announce_facts()),
    ("stt_hints", SttHintsFacts(on_house_network=True, private_room=False, has_private_words=True, stt_host="speech.local", guest_device=False, account_is_unknown=False)),
    ("alarm_stop", AlarmStopFacts("child", own=False, perhaps_the_tv=False, woke=True, snooze=False, quieted=1)),
    ("books", BooksFacts("adult", speaker_guest=False, speaker_child=False, speaker_voice_known=True, perhaps_the_tv=False, private_turn=False,
                        speaker_is_owner=True, owner_set=True, other_adults=False)),
    ("calendar_access", CalendarAccessFacts("adult", lowered=False, guest=False, perhaps_the_tv=False, shared_room=True,
                                            voice_sure=True, personal=True, own=True, private=False)),
    ("list_access", ListAccessFacts("adult", lowered=False, guest=False, perhaps_the_tv=False, action="read")),
    ("remind_others", RemindOthersFacts("adult", lowered=False, guest=False, child=False, private_turn=False, perhaps_the_tv=False)),
]


def test_round_trip_cases_cover_all_decisions() -> None:
    assert {name for name, _ in _ROUND_TRIP_CASES} == DECISION_NAMES


@pytest.mark.parametrize(("decision_name", "facts"), _ROUND_TRIP_CASES)
@pytest.mark.parametrize("lua_src", [
    'function decide(f) return delegate("builtin") end',
    'function decide(f) return delegate("builtin", f) end',
], ids=["omitted-facts", "passed-facts"])
def test_delegate_builtin_round_trips_null_fields_for_every_decision(
    decision_name: str, facts: Any, lua_src: str,
) -> None:
    dispatcher = _dispatcher(lua_src, decision=decision_name, delegates=("builtin",))
    expected = PolicyDispatcher().decide(decision_name, facts) if decision_name not in pe._SCHEMAS else decide(decision_name, facts)  # type: ignore[arg-type]
    assert dispatcher.decide(decision_name, facts) == expected  # type: ignore[arg-type]


def test_lua_null_outcome_field_survives_while_missing_required_field_fails_closed() -> None:
    ta_facts = TurnAccessFacts(
        ceiling="guest", device_user=None, is_gateway=False, mode="normal", guest_hint=False,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )
    fallback = TurnAccessOutcome(
        profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
        device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
    )
    ok_d = _dispatcher(
        'function decide(f) return { profile="guest", caps={}, device_profile="shared", '
        'basis="custom", reason="custom", person=null } end',
        decision="turn_access",
    )
    assert ok_d.decide("turn_access", ta_facts).value == TurnAccessOutcome(
        profile="guest", caps=0, device_profile="shared", basis="custom", reason="custom", person=None,
    )

    for label, src in (
        ("omitted-person-nil", 'function decide(f) return { profile="guest", caps={}, device_profile="shared", basis="custom", reason="custom", person=nil } end'),
        ("missing-basis", 'function decide(f) return { profile="guest", caps={}, device_profile="shared", reason="custom", person=null } end'),
        ("forged-empty-table", 'function decide(f) return { profile="guest", caps={}, device_profile="shared", basis="custom", reason="custom", person={} } end'),
        ("return-null", 'function decide(f) return null end'),
        ("mutate-null", 'function decide(f) null.x = 1; return delegate("builtin") end'),
        ("delegate-null-override", 'function decide(f) return delegate("builtin", null) end'),
        ("null-in-caps", 'function decide(f) return { profile="guest", caps={null}, device_profile="shared", basis="custom", reason="custom", person=null } end'),
        ("null-for-required-str", 'function decide(f) return { profile=null, caps={}, device_profile="shared", basis="custom", reason="custom", person=null } end'),
    ):
        bad_d = _dispatcher(src, decision="turn_access", delegates=("builtin",))
        assert bad_d.decide("turn_access", ta_facts).value == fallback, label

    # delegate("builtin") carries explicit null for None fields (truthy in Lua), not nil.
    check_null_d = _dispatcher(
        'function decide(f)\n'
        '  local r = delegate("builtin")\n'
        '  assert(r.person == null and r.person ~= nil and ({} ~= null))\n'
        '  assert(r.person and true)\n'
        '  return r\n'
        'end\n',
        decision="turn_access", delegates=("builtin",),
    )
    assert check_null_d.decide("turn_access", ta_facts) == decide("turn_access", ta_facts)

    # Facts passed back into delegate may explicitly use null for nullable fields.
    explicit_null_facts_d = _dispatcher(
        'function decide(f)\n'
        '  return delegate("builtin", {\n'
        '    ceiling=f.ceiling, device_user=null, is_gateway=f.is_gateway, mode=f.mode,\n'
        '    guest_hint=f.guest_hint, limit=null, speaker_state=f.speaker_state,\n'
        '    speaker_person=null, speaker_ceiling=f.speaker_ceiling, speaker_caps=f.speaker_caps, others_listening=f.others_listening,\n'
        '    playing=f.playing, turn_source=null, voice_recognized=f.voice_recognized, place=f.place,\n'
        '  })\n'
        'end\n',
        decision="turn_access", delegates=("builtin",),
    )
    assert explicit_null_facts_d.decide("turn_access", ta_facts) == decide("turn_access", ta_facts)


def test_omitting_any_nullable_outcome_field_fails_closed() -> None:
    ta_facts = TurnAccessFacts(
        ceiling="guest", device_user=None, is_gateway=False, mode="normal", guest_hint=False,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )
    # Cover every decision schema that defines a nullable outcome field.
    sample_facts = {name: facts for name, facts in _ROUND_TRIP_CASES}
    checked = 0
    for name in sorted(DECISION_NAMES):
        spec = pe._ALL_SCHEMAS[name]
        nullable = [k for k, v in spec.out_fields.items() if v in ("bool?", "str?")]
        for field in nullable:
            checked += 1
            src = f'function decide(f) local r = delegate("builtin"); r.{field} = nil; return r end'
            d = _dispatcher(src, decision=name, delegates=("builtin",))
            facts = ta_facts if name == "turn_access" else sample_facts[name]
            res = d.decide(name, facts)  # type: ignore[arg-type]
            assert res.status is DecisionStatus.DECIDED
            assert res.value == spec.fallback(facts), (name, field)
    assert checked >= 1


def test_cross_decision_delegate_validation_failure_falls_back() -> None:
    # F2: named builtin delegate (memory_keep) missing zone_can_store raises ValueError inside builtin.
    d_mk = _dispatcher(
        'function decide(f) return delegate("memory_keep", {'
        'storable=true, keeps_all=false, save_requests=true, has_trace=true, '
        'history_all_storable=true, history_traceable_all=true}) end',
        decision="hosted_allowed", delegates=("memory_keep",),
    )
    assert d_mk.decide("hosted_allowed", HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False)).value == HostedAllowedOutcome(allowed=False)

    # Named builtin delegate (turn_access) with invalid mode also falls back instead of raising.
    d_ta = _dispatcher(
        'function decide(f) return delegate("turn_access", {'
        'ceiling="guest", is_gateway=false, mode="bogus_mode", guest_hint=false, '
        'speaker_state="none", speaker_ceiling="unknown", speaker_caps=0, others_listening=false, '
        'playing=false, voice_recognized=false, place="home"}) end',
        decision="hosted_allowed", delegates=("turn_access",),
    )
    assert d_ta.decide("hosted_allowed", HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False)).value == HostedAllowedOutcome(allowed=False)

    # Builtin target with override and invalid mode falls back instead of raising.
    d_bi = _dispatcher(
        'function decide(f) return delegate("builtin", {'
        'ceiling="guest", is_gateway=false, mode="bogus_mode", guest_hint=false, '
        'speaker_state="none", speaker_ceiling="unknown", speaker_caps=0, others_listening=false, '
        'playing=false, voice_recognized=false, place="home"}) end',
        decision="turn_access", delegates=("builtin",),
    )
    ta_facts = TurnAccessFacts(
        ceiling="guest", device_user=None, is_gateway=False, mode="normal", guest_hint=False,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )
    assert d_bi.decide("turn_access", ta_facts).value == TurnAccessOutcome(
        profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
        device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
    )


def test_nested_delegation_shares_deadline_and_step_budget(caplog: pytest.LogCaptureFixture) -> None:
    # 1. Wall-clock deadline shared across a 5-level chain (each level burns ~8 ms via builtin delegates before chaining).
    def _chain_src(next_target: str, override_lua: str, loops: int) -> str:
        return (
            f'function decide(f)\n'
            f'  for i = 1, {loops} do delegate("builtin") end\n'
            f'  return delegate("{next_target}", {override_lua})\n'
            f'end\n'
        )

    chain_policies = {
        "memory_keep": PolicySpec(
            engine="lua",
            source=_chain_src("memory_start", "{smoke=false,no_store=false,guest=false,may_write_memory=true,save_requests=false,save_everyone=false,history_all_storable=true,history_traceable_all=true}", 1500),
            delegates=("builtin", "memory_start"),
        ),
        "memory_start": PolicySpec(
            engine="lua",
            source=_chain_src("memory_visibility", "{private_turn=false,keeps_to_self=false,private_context=false}", 1500),
            delegates=("builtin", "memory_visibility"),
        ),
        "memory_visibility": PolicySpec(
            engine="lua",
            source=_chain_src("memory_reads", "{use_hosted=false,viewer_local=true}", 1500),
            delegates=("builtin", "memory_reads"),
        ),
        "memory_reads": PolicySpec(
            engine="lua",
            source=_chain_src("hosted_allowed", "{caps={},guest=false,holds_private=false}", 1500),
            delegates=("builtin", "hosted_allowed"),
        ),
        "hosted_allowed": PolicySpec(
            engine="lua",
            source='function decide(f) for i = 1, 3000 do delegate("builtin") end; return delegate("builtin") end',
            delegates=("builtin",),
        ),
    }
    mk_facts = MemoryKeepFacts(
        storable=False, keeps_all=False, zone_can_store=None, place_keeps=None,
        save_requests=False, has_trace=False, history_all_storable=True, history_traceable_all=True,
    )
    d_wall = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies=chain_policies,
        limits=PolicyLimits(timeout_ms=20, max_steps=5_000_000, max_delegate_depth=4),
    )
    caplog.clear()
    t0 = script_time()
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res_wall = d_wall.decide("memory_keep", mk_facts)
    cpu_ms = (script_time() - t0) * 1000.0
    assert res_wall.value == MemoryKeepOutcome(may_log=False, zone_refuses=True, write_request_log=False, append_memory=False)
    assert cpu_ms < 45.0, f"nested delegation outran shared CPU deadline: {cpu_ms:.1f}ms"
    assert any("TimeoutError" in r.message and "limit=cpu" in r.message for r in caplog.records)

    # 2. Deterministic clock: child timeout stops parent immediately after delegate returns.
    ticks = iter([0.0, 0.0, 0.0, 0.0, 0.0, 0.012, 0.012, 0.012])
    d_det = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine(clock=lambda: next(ticks, 1.0))},
        policies={
            "memory_reads": PolicySpec(
                engine="lua",
                source='function decide(f) local s=0; for i=1,200 do s=s+i end; delegate("hosted_allowed", {caps={},guest=true,holds_private=false}); return {allow_core_private_lookup=true, disallow_private_reads=false} end',
                delegates=("hosted_allowed",),
            ),
            "hosted_allowed": PolicySpec(
                engine="lua",
                source='function decide(f) local s=0; for i=1,200 do s=s+i end; return {allowed=true} end',
            ),
        },
        limits=PolicyLimits(timeout_ms=20, max_steps=100_000),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res_det = d_det.decide("memory_reads", MemoryReadsFacts(use_hosted=False, viewer_local=True))
    assert res_det.value == MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True)
    assert any("memory_reads" in r.message and "TimeoutError" in r.message for r in caplog.records)

    # 3. Shared step budget across a 3-level chain (~2400 Lua steps per level = ~7200 total).
    step_policies = {
        "memory_visibility": PolicySpec(
            engine="lua",
            source='function decide(f) local s=0; for i=1,1200 do s=s+i end; delegate("memory_reads", {use_hosted=false, viewer_local=true}); return {visibility="household"} end',
            delegates=("memory_reads",),
        ),
        "memory_reads": PolicySpec(
            engine="lua",
            source='function decide(f) local s=0; for i=1,1200 do s=s+i end; delegate("hosted_allowed", {caps={}, guest=false, holds_private=false}); return {allow_core_private_lookup=true, disallow_private_reads=false} end',
            delegates=("hosted_allowed",),
        ),
        "hosted_allowed": PolicySpec(
            engine="lua",
            source='function decide(f) local s=0; for i=1,1200 do s=s+i end; return {allowed=true} end',
        ),
    }
    mv_facts = MemoryVisibilityFacts(private_turn=False, keeps_to_self=False, private_context=False)
    d_enough = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies=step_policies,
        limits=PolicyLimits(timeout_ms=5000, max_steps=15_000),
    )
    assert d_enough.decide("memory_visibility", mv_facts).value == decide("memory_visibility", mv_facts).value.__class__(visibility="household")

    d_tight = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies=step_policies,
        limits=PolicyLimits(timeout_ms=5000, max_steps=5_000),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res_step = d_tight.decide("memory_visibility", mv_facts)
    assert res_step.value == decide("memory_visibility", mv_facts).value.__class__(visibility="person")
    assert any("PolicyStepLimitError" in r.message for r in caplog.records)

    # Subsequent top-level decision gets a fresh budget and succeeds.
    assert d_tight.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=True)


def test_delegate_override_keeps_left_out_nullable_facts() -> None:
    src = (
        'function decide(f) return delegate("builtin", {'
        'storable = f.storable, keeps_all = f.keeps_all, save_requests = f.save_requests, '
        'has_trace = f.has_trace, history_all_storable = f.history_all_storable, '
        'history_traceable_all = f.history_traceable_all}) end'
    )
    d = _dispatcher(src, decision="memory_keep", delegates=("builtin",))
    storable = MemoryKeepFacts(
        storable=True, keeps_all=False, zone_can_store=True, place_keeps=None,
        save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
    )
    keeps_all = MemoryKeepFacts(
        storable=False, keeps_all=True, zone_can_store=None, place_keeps=True,
        save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
    )
    builtin = PolicyDispatcher()
    for facts in (storable, keeps_all):
        assert d.decide("memory_keep", facts).value == builtin.decide("memory_keep", facts).value


@pytest.mark.parametrize("source", [
    pytest.param(
        'function decide(f) local s="a"; for i=1,15 do s=s..s end; '
        'local t={string.byte(s,1,20000)}; while true do table.sort(t) end end',
        id="sort-20k",
    ),
    pytest.param(
        'function decide(f) local s="a"; for i=1,15 do s=s..s end; '
        'local t={string.byte(s,1,20000)}; while true do local x=table.concat(t) end end',
        id="concat-20k",
    ),
    pytest.param(
        'function decide(f) local t={}; for i=1,5000 do table.insert(t,1,i) end; '
        'while true do table.insert(t,1,0); table.remove(t,1) end end',
        id="insert-front",
    ),
])
def test_table_heavy_loop_holds_decision_deadline(source: str) -> None:
    d = _dispatcher(source, limits=PolicyLimits())
    t0 = script_time()
    res = d.decide("hosted_allowed", _guest_facts())
    cpu_ms = (script_time() - t0) * 1000.0
    assert res.value == HostedAllowedOutcome(allowed=False)
    assert cpu_ms < 35.0, f"CPU deadline overrun: {cpu_ms:.1f}ms (limit 20ms)"


@pytest.mark.parametrize("size", [255, 256, 300])
def test_table_sort_around_deadline_guard_threshold(size: int) -> None:
    src = f'function decide(f) local t={{}}; for i=1,{size} do t[i]={size}-i end; table.sort(t); return {{allowed=(t[1]==0)}} end'
    assert _dispatcher(src, limits=PolicyLimits()).decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=True)


_FREEZE_PROBE_SCRIPT = """
import logging
import sys
logging.disable(logging.CRITICAL)
sys.path.insert(0, "core-py")
from household.decisions import HostedAllowedFacts, TurnAccessFacts
from household.policy_engine import PolicyDispatcher, PolicyLimits, PolicySpec
from household.policy_lua import LuaPolicyEngine

hf = HostedAllowedFacts(caps=1, guest=True, holds_private=False)
ta = TurnAccessFacts(ceiling="guest", device_user=None, is_gateway=False, mode="normal", guest_hint=True, limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False, playing=False, turn_source=None, voice_recognized=False, place="home")

def sweep_boundary(label, run_one, lo, hi, span=12):
    # Binary-search the transition where run_one(n) flips from "answered" to fallback/rejected.
    assert run_one(lo) == "answered", f"{label}: lo={lo} did not answer"
    assert run_one(hi) != "answered", f"{label}: hi={hi} did not fail"
    a, b = lo, hi
    while a + 1 < b:
        mid = (a + b) // 2
        if run_one(mid) == "answered":
            a = mid
        else:
            b = mid
    counts = {"answered": 0, "fell_back": 0, "rejected": 0}
    for n in range(max(lo, b - span), min(hi, b + span) + 1):
        counts[run_one(n)] += 1
    assert counts["answered"] > 0 and (counts["fell_back"] + counts["rejected"]) > 0, (label, b, counts)

def run_ha(lim):
    def _one(n):
        src = f"function decide(f) local h=nil; for i=1,{n} do h={{n=h}} end; local r=delegate('builtin'); return {{allowed=(h~=nil) and (type(r.allowed)=='boolean')}} end"
        d = PolicyDispatcher(engines={"lua": LuaPolicyEngine()}, policies={"hosted_allowed": PolicySpec(engine="lua", source=src, delegates=("builtin",))}, limits=lim)
        v = d.decide("hosted_allowed", hf).value.allowed
        assert isinstance(v, bool)
        return "answered" if v else "fell_back"
    return _one

def run_ta(lim):
    def _one(n):
        src = f"function decide(f) local h=nil; for i=1,{n} do h={{n=h}} end; local r=delegate('builtin'); if h~=nil then return r end end"
        d = PolicyDispatcher(engines={"lua": LuaPolicyEngine()}, policies={"turn_access": PolicySpec(engine="lua", source=src, delegates=("builtin",))}, limits=lim)
        v = d.decide("turn_access", ta).value
        assert v.profile in ("guest", "unknown")
        return "fell_back" if v.basis == "policy_error" else "answered"
    return _one

def run_init(lim):
    def _one(n):
        src = f"keep=nil; for i=1,{n} do keep={{n=keep}} end; function decide(f) return {{allowed=f.guest}} end"
        try:
            d = PolicyDispatcher(engines={"lua": LuaPolicyEngine()}, policies={"hosted_allowed": PolicySpec(engine="lua", source=src)}, limits=lim)
        except (ValueError, SyntaxError):
            return "rejected"
        v = d.decide("hosted_allowed", hf).value.allowed
        assert isinstance(v, bool)
        return "answered" if v else "fell_back"
    return _one

lim64 = PolicyLimits(max_memory_kb=64, max_steps=10_000_000, timeout_ms=5000)
lim1024 = PolicyLimits(max_memory_kb=1024, max_steps=10_000_000, timeout_ms=5000)

sweep_boundary("A-64KB-ha", run_ha(lim64), 500, 900)
sweep_boundary("A-1024KB-ha", run_ha(lim1024), 12000, 14000)
sweep_boundary("A-64KB-ta", run_ta(lim64), 500, 900)
sweep_boundary("B-64KB-init", run_init(lim64), 500, 900)

# Tiny memory caps fail cleanly during compile
eng = LuaPolicyEngine()
for cap_kb in (1, 4, 8):
    try:
        eng.compile("function decide(f) return {allowed=true} end", name="hosted_allowed", limits=PolicyLimits(max_memory_kb=cap_kb))
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for cap_kb={cap_kb}")

print("FREEZE_OK")
"""


def test_near_memory_cap_delegate_and_init_never_freeze_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _FREEZE_PROBE_SCRIPT],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "FREEZE_OK" in proc.stdout


def test_a_partial_override_keeps_the_teen_limit_unless_it_is_cleared() -> None:
    facts = TurnAccessFacts(
        ceiling="adult", device_user="Alice", is_gateway=False, mode="normal", guest_hint=False,
        limit="teen", speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )
    body = 'function decide(f) return delegate("builtin", {ceiling = f.ceiling, device_user = f.device_user, ' \
        'is_gateway = f.is_gateway, mode = f.mode, guest_hint = f.guest_hint, speaker_state = f.speaker_state, ' \
        'speaker_ceiling = f.speaker_ceiling, speaker_caps = f.speaker_caps, others_listening = f.others_listening, ' \
        'playing = f.playing, turn_source = null, voice_recognized = f.voice_recognized, place = f.place%s}) end'
    builtin = PolicyDispatcher().decide("turn_access", facts).value
    kept = _dispatcher(body % "", decision="turn_access", delegates=("builtin",)).decide("turn_access", facts).value
    cleared = _dispatcher(body % ", limit = null", decision="turn_access", delegates=("builtin",)).decide(
        "turn_access", facts).value
    assert kept == builtin
    assert kept is not None and cleared is not None and cleared.caps != kept.caps  # an explicit null is a choice


def test_a_missing_fact_is_nil_and_a_missing_delegate_result_is_null() -> None:
    """The two spellings the example header documents."""
    facts = TurnAccessFacts(
        ceiling="adult", device_user=None, is_gateway=False, mode="normal", guest_hint=False,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )
    src = ('function decide(f) local r = delegate("builtin", f); '
           'assert(f.limit == nil and f.limit ~= null); assert(r.person == null and r.person ~= nil); return r end')
    d = _dispatcher(src, decision="turn_access", delegates=("builtin",))
    assert d.decide("turn_access", facts).value == PolicyDispatcher().decide("turn_access", facts).value


def test_elapsed_time_jump_keeps_answer_and_wall_backstop_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    loop_src = "function decide(facts) local s = 0; for i = 1, 500 do s = s + i end; return { allowed = true } end"
    # Elapsed time jumps by 0.4 s while CPU time stays at 0.0: answer stays, nothing logged.
    wall_jumps = iter([0.0, 0.0, 0.0, 0.4])
    d_paused = _dispatcher(
        loop_src,
        limits=PolicyLimits(),
        engine=LuaPolicyEngine(clock=lambda: 0.0, wall_clock=lambda: next(wall_jumps, 0.4)),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        assert d_paused.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=True)
    assert caplog.records == []

    # Just under and just past timeout_ms (20 ms CPU time).
    for cpu_jump, expected in ((0.019, True), (0.021, False)):
        caplog.clear()
        cpu_ticks = iter([0.0, 0.0, 0.0, cpu_jump])
        d_cpu = _dispatcher(
            loop_src,
            limits=PolicyLimits(),
            engine=LuaPolicyEngine(clock=lambda t=cpu_ticks, j=cpu_jump: next(t, j), wall_clock=lambda: 0.0),
        )
        with caplog.at_level(logging.WARNING, logger=pe.__name__):
            assert d_cpu.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=expected)
        if expected:
            assert caplog.records == []
        else:
            assert any("hosted_allowed" in r.message and "limit=cpu" in r.message for r in caplog.records)
            assert all("holds_private" not in r.message and "local_answer" not in r.message for r in caplog.records)

    # Just under and just past wall_ms (500 ms elapsed time backstop).
    for wall_jump, expected in ((0.499, True), (0.501, False)):
        caplog.clear()
        wall_ticks = iter([0.0, 0.0, 0.0, wall_jump])
        d_wall = _dispatcher(
            loop_src,
            limits=PolicyLimits(),
            engine=LuaPolicyEngine(clock=lambda: 0.0, wall_clock=lambda t=wall_ticks, j=wall_jump: next(t, j)),
        )
        with caplog.at_level(logging.WARNING, logger=pe.__name__):
            assert d_wall.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=expected)
        if expected:
            assert caplog.records == []
        else:
            assert any("hosted_allowed" in r.message and "limit=wall" in r.message for r in caplog.records)
            assert all("holds_private" not in r.message and "local_answer" not in r.message for r in caplog.records)

    # The default clocks: elapsed time moves 30 ms at every look, more than timeout_ms (subprocess: the default binds after the patch).
    probe = (
        "import sys, time\n"
        "now = [0.0]\n"
        "def later():\n"
        "    now[0] += 0.03\n"
        "    return now[0]\n"
        "time.monotonic = later\n"
        "sys.path.insert(0, 'core-py')\n"
        "from household.decisions import HostedAllowedFacts, HostedAllowedOutcome\n"
        "from household.policy_engine import PolicyDispatcher, PolicyLimits, PolicySpec\n"
        "from household.policy_lua import LuaPolicyEngine\n"
        "d = PolicyDispatcher(engines={'lua': LuaPolicyEngine()}, "
        "policies={'hosted_allowed': PolicySpec(engine='lua', source="
        "'function decide(f) local s=0; for i=1,500 do s=s+i end; return {allowed=true} end')}, "
        "limits=PolicyLimits())\n"
        "res = d.decide('hosted_allowed', HostedAllowedFacts(caps=1, guest=True, holds_private=False))\n"
        "assert res.value == HostedAllowedOutcome(allowed=True), res\n"
        "endless = PolicyDispatcher(engines={'lua': LuaPolicyEngine(clock=lambda: 0.0)}, "
        "policies={'hosted_allowed': PolicySpec(engine='lua', source='function decide(f) while true do end end')}, "
        "limits=PolicyLimits(max_steps=10**9))\n"
        "worked = time.thread_time()\n"
        "res = endless.decide('hosted_allowed', HostedAllowedFacts(caps=1, guest=True, holds_private=False))\n"
        "assert res.value == HostedAllowedOutcome(allowed=False), res\n"
        "assert time.thread_time() - worked < 0.3, 'ended by processor time, not by elapsed time'\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, timeout=15, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    # Invalid wall_ms rejected.
    with pytest.raises(ValueError):
        PolicyLimits(wall_ms=0)
    with pytest.raises(ValueError):
        PolicyLimits(wall_ms=-5)


def test_a_garbage_collection_is_not_charged_to_the_rule(caplog: pytest.LogCaptureFixture) -> None:
    heap = [[i] for i in range(600_000)]
    spent = 0.0

    def collect_at_every_look() -> float:
        nonlocal spent
        before = time.thread_time()
        gc.collect()
        spent += time.thread_time() - before
        return 0.0

    d = _dispatcher(
        "function decide(f) return { allowed = true } end", limits=PolicyLimits(), engine=LuaPolicyEngine(wall_clock=collect_at_every_look),
    )
    spent = 0.0
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res = d.decide("hosted_allowed", _guest_facts())
    assert spent * 1000 > PolicyLimits().timeout_ms and heap, "the collector was too quick to prove anything"
    assert res.value == HostedAllowedOutcome(allowed=True), caplog.text


def test_nested_delegation_shares_wall_clock_budget(caplog: pytest.LogCaptureFixture) -> None:
    wall_ticks = iter([0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 2.5, 2.5])
    d = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine(clock=lambda: 0.0, wall_clock=lambda: next(wall_ticks, 2.5))},
        policies={
            "memory_reads": PolicySpec(
                engine="lua",
                source=(
                    'function decide(f) local s=0; for i=1,200 do s=s+i end; '
                    'delegate("hosted_allowed", {caps={},guest=true,holds_private=false}); '
                    'return {allow_core_private_lookup=true, disallow_private_reads=false} end'
                ),
                delegates=("hosted_allowed",),
            ),
            "hosted_allowed": PolicySpec(
                engine="lua",
                source='function decide(f) local s=0; for i=1,200 do s=s+i end; return {allowed=true} end',
            ),
        },
        limits=PolicyLimits(),
    )
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res = d.decide("memory_reads", MemoryReadsFacts(use_hosted=False, viewer_local=True))
    assert res.value == MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True)
    assert any("memory_reads" in r.message and "limit=wall" in r.message for r in caplog.records)


def test_timeout_warning_logged_once_per_decision_and_minute(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    now = [100.0]
    monkeypatch.setattr(pe.time, "monotonic", lambda: now[0])

    state = {"active": False, "n": 0}

    def _timeout_clock() -> float:
        if not state["active"]:
            return 0.0
        state["n"] += 1
        return 0.0 if state["n"] <= 3 else 1.0

    d = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine(clock=_timeout_clock, wall_clock=lambda: 0.0)},
        policies={
            "hosted_allowed": PolicySpec(
                engine="lua",
                source="function decide(f) local s=0; for i=1,500 do s=s+i end; return {allowed=true} end",
            ),
            "memory_reads": PolicySpec(
                engine="lua",
                source="function decide(f) local s=0; for i=1,500 do s=s+i end; return {allow_core_private_lookup=true, disallow_private_reads=false} end",
            ),
        },
        limits=PolicyLimits(),
    )
    state["active"] = True
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        state["n"] = 0
        assert d.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
        state["n"] = 0
        now[0] = 159.0
        assert d.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
        assert len(caplog.records) == 1
        assert "hosted_allowed" in caplog.records[0].message and "limit=cpu" in caplog.records[0].message
        assert "holds_private" not in caplog.records[0].message and "local_answer" not in caplog.records[0].message

        # Different decision still logs its own warning inside the same minute.
        state["n"] = 0
        assert d.decide("memory_reads", MemoryReadsFacts(use_hosted=False, viewer_local=True)).value == MemoryReadsOutcome(
            allow_core_private_lookup=False, disallow_private_reads=True,
        )
        assert len(caplog.records) == 2
        assert "memory_reads" in caplog.records[1].message and "limit=cpu" in caplog.records[1].message

        # After a full minute, hosted_allowed logs once more, then is suppressed again.
        state["n"] = 0
        now[0] = 160.0
        assert d.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
        state["n"] = 0
        now[0] = 160.5
        assert d.decide("hosted_allowed", _guest_facts()).value == HostedAllowedOutcome(allowed=False)
        assert len(caplog.records) == 3
        assert "hosted_allowed" in caplog.records[2].message and "limit=cpu" in caplog.records[2].message


def _rule(body: str) -> PolicySpec:
    return PolicySpec(engine="lua", source=f"function decide(facts) {body} end", delegates=("builtin",))


@pytest.mark.parametrize("body", [
    "if facts.holds_privat then return { allowed = false } end return { allowed = true }",
    "if facts['gest'] then return { allowed = false } end return { allowed = true }",
    "if facts.guest == nil or facts.Guest then return { allowed = false } end return { allowed = true }",
    "local r = delegate('builtin', facts) return { allowed = r.alowed == nil }",
])
def test_a_misspelled_name_gives_the_cautious_answer_and_says_which(body: str) -> None:
    """Read as nil, it would be taken for "no": these rules then send a guest's private turn to a hosted model."""
    facts = HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=True, holds_private=True)
    dispatcher = PolicyDispatcher(engines={"lua": LuaPolicyEngine()}, policies={"hosted_allowed": _rule(body)})
    assert dispatcher.decide("hosted_allowed", facts).value == HostedAllowedOutcome(allowed=False)
    trial = try_policy("hosted_allowed", {"caps": ["hosted_models"], "guest": True, "holds_private": True}, _rule(body))
    assert "unknown fact '" in trial.error or "unknown answer field 'alowed'" in trial.error


@pytest.mark.parametrize("read, error", [
    ("r.status == 'needs_confirmation' and r.allowed == nil", ""),
    ("r.staus == 'needs_confirmation'", "unknown answer field 'staus'"),
    ("r.alowed", "unknown answer field 'alowed'"),
])
def test_a_misspelled_name_in_an_answer_that_needs_confirmation_is_an_error(read: str, error: str) -> None:
    """Read as nil, "no confirmation needed" would be taken from a typo."""
    source = f"""function decide(facts)
        local r = delegate('hosted_allowed', {{ caps = {{}}, guest = true, holds_private = true }})
        if {read} then return {{ visibility = 'person' }} end
        return {{ visibility = 'household' }}
    end"""
    run = LuaPolicyEngine().compile(source, name="memory_visibility", limits=PolicyLimits())
    asks = lambda target, override: {"status": "needs_confirmation"}
    if error:
        with pytest.raises(Exception, match=error):
            run({}, asks)
    else:
        assert run({}, asks) == {"visibility": "person"}


@pytest.mark.parametrize("fact, hosted_asked", [("guest", True), ("gest", False)])
def test_a_misspelled_rule_keeps_a_turn_from_the_hosted_model(tmp_path: Path, fact: str, hosted_asked: bool) -> None:
    """From the call to the model, with the rule read from the household's file."""
    (tmp_path / "rule.lua").write_text(f"function decide(facts) return {{ allowed = not facts.{fact} }} end")
    hosted = call_rig.Server(lambda method, path, body: [("text", "Hosted.")])

    async def go() -> str:
        async with call_rig.voice_call(
                tmp_path, lambda body: [("text", "Local.")],
                hosted={"url": f"{hosted.url}/v1", "model": "stub-hosted", "prefer": True},
                policy={"dir": str(tmp_path), "decisions": {"hosted_allowed": {"engine": "lua", "file": "rule.lua"}}}) as (call, _, _):
            return await call.say("Tell me about otters.", voice=True, how="voice")

    try:
        said = asyncio.run(go())
    finally:
        hosted.stop()
    assert (said, bool(hosted.seen)) == (("Hosted.", True) if hosted_asked else ("Local.", False))


def test_a_script_may_still_add_to_walk_and_hand_on_its_facts() -> None:
    body = """
        facts.mine = true
        local n = 0
        for _ in pairs(facts) do n = n + 1 end
        if not facts.mine or n ~= 4 then return { allowed = false } end
        facts.mine = nil
        return delegate("builtin", facts)"""
    trial = try_policy("hosted_allowed", {"caps": ["hosted_models"], "guest": False, "holds_private": False}, _rule(body))
    assert (trial.answer, trial.error) == ({"allowed": True}, "")


def test_every_fact_of_every_decision_can_be_read() -> None:
    """Also one without a value: it is nil, not an error."""
    for name, facts in _ROUND_TRIP_CASES:
        reads = "\n".join(f"local _ = facts.{field.name}" for field in dataclasses.fields(facts))
        dispatcher = PolicyDispatcher(engines={"lua": LuaPolicyEngine()},
                                      policies={name: _rule(f"do {reads} end return delegate('builtin', facts)")})
        assert dispatcher.decide(name, facts) == PolicyDispatcher().decide(name, facts), name


def test_the_rule_on_the_website_is_the_example_and_runs() -> None:
    shown = re.search(r"<pre[^>]*><code>(function decide.*?)</code></pre>", (REPO_ROOT / "site" / "rules.html").read_text(), re.S)
    source = (REPO_ROOT / "docs" / "examples" / "hosted_allowed.lua").read_text()
    assert shown is not None and source.rstrip().endswith(html.unescape(shown[1]).strip())
    for caps, guest, private in itertools.product(([], ["hosted_models"]), (False, True), (False, True)):
        trial = try_policy("hosted_allowed", {"caps": caps, "guest": guest, "holds_private": private}, PolicySpec("lua", source, ("builtin",)))
        assert (trial.answer, trial.error) == ({"allowed": bool(caps) and not guest and not private}, "")
