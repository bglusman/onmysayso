"""Unit tests for sandboxed Lua ``run_program`` in ``core-py/household``."""

from __future__ import annotations

import asyncio
import hashlib
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_programs.registry import ActiveProgramRegistry
from onmysayso_programs.schema import PROGRAM_TOOL, program_schema
from onmysayso_programs.types import DEFAULT_LIMITS, ProgramLimits
from onmysayso_tools.ha import HaClient
from onmysayso_tools.home import HOME_TOOL, REFUSED_LOCKS, HomeTool
from onmysayso_tools.tools import BY_NAME, ToolContext
from onmysayso_voice.speakerid.access import Cap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import (  # noqa: E402
    REFUSED_PRIVATE_PROGRAM,
    REFUSED_PRIVATE_TIMER,
    TOOL_CAP,
    cap_for_tool,
    dispatch_tool,
    offered_tools,
)
from household.brain import HouseholdBrain  # noqa: E402
from household.config import AttestedAccount, GatewayConfig, parse_config  # noqa: E402
from household.gateway import GatewayRegistry  # noqa: E402
from household.llm import CancelHandle  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
from household.programs import CoreHostTools, TurnPrograms, program_key  # noqa: E402
from household.timers import DeviceTimers, PersistentTimerScheduler  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _make_fake_wait(clock: _FakeClock):
    def _wait(ev: threading.Event, seconds: float) -> bool:
        if ev.is_set():
            return True
        clock.advance(seconds)
        return ev.is_set()

    return _wait


class _FakeHA(HaClient):
    """In-memory HaClient recording every request without network I/O."""

    def __init__(self, *, on_converse=None) -> None:
        super().__init__(token="ha-tok", url="http://127.0.0.1:18123", dry_run=False)
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self._on_converse = on_converse

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.requests.append((method, path, body))
        if method == "GET" and path == "/api/states":
            return [
                {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Light"}},
                {"entity_id": "cover.garage_door", "attributes": {"friendly_name": "Garage Door"}},
                {"entity_id": "lock.front_door", "attributes": {"friendly_name": "Front Door"}},
            ]
        text = (body or {}).get("text", "") if isinstance(body, dict) else ""
        if self._on_converse is not None:
            self._on_converse(text)
        return {
            "response": {
                "response_type": "action_done",
                "speech": {"plain": {"speech": f"Executed: {text}"}},
                "data": {"success": []},
            }
        }

    @property
    def conversation_calls(self) -> list[dict[str, Any]]:
        return [b for m_, p, b in self.requests if m_ == "POST" and p == "/api/conversation/process" and b is not None]


def _raw_cfg(
    tmp_path: Path,
    *,
    turn_deadline_s: float = 10.0,
    programs: Any = ...,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "devices": [
            {"device_id": "hh-alice", "token_sha256": _sha("alice-tok"), "user": "Alice", "ceiling": "adult"}
        ],
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "ha-tok"},
    }
    if programs is not ...:
        cfg["programs"] = programs
    return cfg


def _attested_decision(grant: str | tuple[str, ...]) -> TurnDecision:
    reg = GatewayRegistry(
        {"@alice:example.org": AttestedAccount(person="Alice", ceiling="adult")},
        GatewayConfig(attested_adult_caps=grant),
    )
    reg.identify("@alice:example.org", score=0.9, method="both")
    return decide_turn(
        ceiling="unknown",
        user=None,
        mode="normal",
        guest_hint=False,
        speaker=reg.view_for("@alice:example.org"),
    )


def _make_ctx(
    tmp_path: Path,
    *,
    home: HomeTool | None = None,
    programs: TurnPrograms | None = None,
    timers: DeviceTimers | None = None,
    user: str = "Alice",
    session: str = "s-test",
    turn_id: str = "t-1",
    private: bool = False,
    no_store: bool = False,
) -> tuple[ToolContext, MemoryPolicy]:
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    assistant = SimpleNamespace(home=home, programs=programs, timers=timers)
    ctx = ToolContext(
        assistant,
        mem,
        user,
        session,
        private=private,
        no_store=no_store,
        turn_id=turn_id,
    )
    return ctx, mem


# -------------------------------------------------------------------- config & startup


def test_programs_config_absent_defaults_clamping_and_validation(tmp_path: Path) -> None:
    # Absent => disabled (None)
    cfg_off = parse_config(_raw_cfg(tmp_path))
    assert cfg_off.programs is None

    # Empty section => enabled with ProgramLimits defaults, max_runtime_s clamped to <= turn_deadline_s
    cfg_defaults = parse_config(_raw_cfg(tmp_path, turn_deadline_s=8.0, programs={}))
    assert cfg_defaults.programs is not None
    assert cfg_defaults.programs.max_runtime_s == 8.0
    assert cfg_defaults.programs.max_tool_calls == DEFAULT_LIMITS.max_tool_calls
    assert cfg_defaults.programs.max_sleep_s == DEFAULT_LIMITS.max_sleep_s
    assert cfg_defaults.programs.max_instructions == DEFAULT_LIMITS.max_instructions

    # Explicit max_runtime_s > turn_deadline_s is clamped; smaller value is preserved
    cfg_clamped = parse_config(
        _raw_cfg(
            tmp_path,
            turn_deadline_s=5.0,
            programs={"max_runtime_s": 25.0, "max_tool_calls": 12, "max_sleep_s": 4.0, "max_instructions": 50_000},
        )
    )
    assert cfg_clamped.programs is not None
    assert cfg_clamped.programs.max_runtime_s == 5.0
    assert cfg_clamped.programs.max_tool_calls == 12
    assert cfg_clamped.programs.max_sleep_s == 4.0
    assert cfg_clamped.programs.max_instructions == 50_000

    cfg_under = parse_config(_raw_cfg(tmp_path, turn_deadline_s=20.0, programs={"max_runtime_s": 7.5}))
    assert cfg_under.programs is not None
    assert cfg_under.programs.max_runtime_s == 7.5

    # Non-object and unknown keys name the offending key
    with pytest.raises(ValueError, match="programs"):
        parse_config(_raw_cfg(tmp_path, programs=True))
    with pytest.raises(ValueError, match="bogus_key"):
        parse_config(_raw_cfg(tmp_path, programs={"bogus_key": 1}))

    # Bad per-key values name the key
    with pytest.raises(ValueError, match="max_runtime_s"):
        parse_config(_raw_cfg(tmp_path, programs={"max_runtime_s": 0}))
    with pytest.raises(ValueError, match="max_runtime_s"):
        parse_config(_raw_cfg(tmp_path, programs={"max_runtime_s": True}))
    with pytest.raises(ValueError, match="max_sleep_s"):
        parse_config(_raw_cfg(tmp_path, programs={"max_sleep_s": -1}))
    with pytest.raises(ValueError, match="max_tool_calls"):
        parse_config(_raw_cfg(tmp_path, programs={"max_tool_calls": -1}))
    with pytest.raises(ValueError, match="max_tool_calls"):
        parse_config(_raw_cfg(tmp_path, programs={"max_tool_calls": True}))
    with pytest.raises(ValueError, match="max_instructions"):
        parse_config(_raw_cfg(tmp_path, programs={"max_instructions": 0}))
    with pytest.raises(ValueError, match="max_instructions"):
        parse_config(_raw_cfg(tmp_path, programs={"max_instructions": "1000"}))


def test_missing_lupa_is_startup_error_when_enabled_and_ignored_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mod in [k for k in sys.modules if k == "lupa" or k.startswith("lupa.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "lupa", None)

    # Programs disabled => brain starts cleanly without importing lupa
    cfg_off = parse_config(_raw_cfg(tmp_path / "off"))
    brain_off = HouseholdBrain(cfg_off)
    asyncio.run(brain_off.shutdown())

    # Programs enabled => startup fails loudly naming lupa
    cfg_on = parse_config(_raw_cfg(tmp_path / "on", programs={}))
    with pytest.raises(RuntimeError, match="lupa"):
        HouseholdBrain(cfg_on)


# -------------------------------------------------------------------- TOOL_CAP & offered_tools


def test_tool_cap_table_includes_run_program() -> None:
    assert TOOL_CAP[PROGRAM_TOOL] == Cap.DEVICE_CONTROL
    assert cap_for_tool(PROGRAM_TOOL) == Cap.DEVICE_CONTROL
    assert set(TOOL_CAP) == set(BY_NAME) | {HOME_TOOL, PROGRAM_TOOL, "questions_game", "set_listening_mode", "media", "recipe"}


def test_offered_tools_requires_section_device_control_and_normal_mode() -> None:
    limits = ProgramLimits(max_runtime_s=10.0, max_tool_calls=15)
    adult_normal = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    guest_normal = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)
    child_normal = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    unknown_normal = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False)
    adult_private = decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False)
    adult_otr = decide_turn(ceiling="adult", user="Alice", mode="off_the_record", guest_hint=False)

    # Disabled (programs=None) => never offered
    assert PROGRAM_TOOL not in {t.name for t in offered_tools(decision=adult_normal, programs=None)}

    # Enabled + DEVICE_CONTROL + normal => offered with expected schema
    adult_offers = offered_tools(decision=adult_normal, programs=limits)
    prog_offers = [t for t in adult_offers if t.name == PROGRAM_TOOL]
    assert len(prog_offers) == 1
    assert prog_offers[0].schema() == program_schema(10.0, 15)

    # Guests hold DEVICE_CONTROL so they are offered run_program in normal mode
    assert PROGRAM_TOOL in {t.name for t in offered_tools(decision=guest_normal, programs=limits)}

    # Child, unknown, private, off-the-record => never offered
    for dec in (child_normal, unknown_normal, adult_private, adult_otr):
        assert PROGRAM_TOOL not in {t.name for t in offered_tools(decision=dec, programs=limits)}


# -------------------------------------------------------------------- CoreHostTools.names()


def test_core_host_tools_names_excludes_run_program_and_obeys_decision(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)
    ctx, mem = _make_ctx(tmp_path, home=home)
    try:
        adult_dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
        guest_dec = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)
        child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
        unknown_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False)

        adult_names = CoreHostTools(ctx, decision=adult_dec, home=home).names()
        assert PROGRAM_TOOL not in adult_names
        assert {HOME_TOOL, "set_timer", "remember", "get_time"} <= adult_names

        adult_no_home = CoreHostTools(ctx, decision=adult_dec, home=None)
        # When home is omitted, falls back to ctx.assistant.home; clear ctx.assistant.home to verify absent home
        ctx_no_home, mem2 = _make_ctx(tmp_path / "nh", home=None)
        try:
            assert HOME_TOOL not in CoreHostTools(ctx_no_home, decision=adult_dec).names()
        finally:
            mem2.close()
        assert HOME_TOOL in adult_no_home.names()

        guest_names = CoreHostTools(ctx, decision=guest_dec, home=home).names()
        assert PROGRAM_TOOL not in guest_names
        assert {HOME_TOOL, "set_timer", "get_time"} <= guest_names
        assert not (guest_names & {"remember", "memory_search", "forget"})

        # Child and unknown decisions have no DEVICE_CONTROL => empty names()
        assert CoreHostTools(ctx, decision=child_dec, home=home).names() == frozenset()
        assert CoreHostTools(ctx, decision=unknown_dec, home=home).names() == frozenset()
    finally:
        mem.close()


# -------------------------------------------------------------------- nested refusals & dispatch gates


def test_nested_home_assistant_lock_gating_for_attested_adult_guest_and_all_grant(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)
    home.refresh()
    ha.requests.clear()

    reg = ActiveProgramRegistry()
    limits = ProgramLimits(max_runtime_s=10.0, max_tool_calls=10)
    prog = TurnPrograms(limits, registry=reg, key=program_key("s1", "t1"))
    ctx, mem = _make_ctx(tmp_path, home=home, programs=prog)
    try:
        garage_lua = 'return call("home_assistant", {request = "open the garage door"})'
        light_lua = 'return call("home_assistant", {request = "turn on the kitchen light"})'

        # Default-grant attested adult: garage door refused with Cap.LOCKS, zero HA conversation calls
        default_attested = _attested_decision("all_but_high_harm")
        out_att = dispatch_tool(PROGRAM_TOOL, {"code": garage_lua}, ctx, decision=default_attested)
        assert out_att == REFUSED_LOCKS
        assert ha.conversation_calls == []

        # Lights still work for default-grant attested adult
        out_light = dispatch_tool(PROGRAM_TOOL, {"code": light_lua}, ctx, decision=default_attested)
        assert out_light.startswith("done:")
        assert len(ha.conversation_calls) == 1
        ha.requests.clear()

        # Guest (both ceiling=guest and guest_hint): garage door refused, zero HA conversation calls
        for guest_dec in (
            decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False),
            decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=True),
        ):
            out_g = dispatch_tool(PROGRAM_TOOL, {"code": garage_lua}, ctx, decision=guest_dec)
            assert out_g == REFUSED_LOCKS
            assert ha.conversation_calls == []

        # Attested adult with grant "all": reaches HA
        all_attested = _attested_decision("all")
        out_all = dispatch_tool(PROGRAM_TOOL, {"code": garage_lua}, ctx, decision=all_attested)
        assert out_all.startswith("done:")
        assert len(ha.conversation_calls) == 1
        assert ha.conversation_calls[0]["text"] == "open the garage door"
        assert reg.active_count() == 0
    finally:
        mem.close()


def test_private_turn_refuses_program_before_running_and_refuses_nested_set_timer(tmp_path: Path) -> None:
    sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", may_say_hosted=lambda: False)
    timers = DeviceTimers(sched, "hh-alice", owner="alice", quiet=False)
    reg = ActiveProgramRegistry()
    prog = TurnPrograms(ProgramLimits(max_runtime_s=5.0, max_tool_calls=5), registry=reg, key="s1:t1")
    ctx, mem = _make_ctx(tmp_path, programs=prog, timers=timers, private=True)
    try:
        for mode in ("private", "off_the_record"):
            dec = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
            out = dispatch_tool(
                PROGRAM_TOOL,
                {"code": 'return call("set_timer", {seconds = 60, label = "secret"})'},
                ctx,
                decision=dec,
            )
            assert out == REFUSED_PRIVATE_PROGRAM
            assert sched.remaining("hh-alice", owner="alice") == []

            # Even if CoreHostTools is invoked directly on a private decision, set_timer is refused.
            host = CoreHostTools(ctx, decision=dec)
            assert host.call("set_timer", {"seconds": 60, "label": "secret"}) == REFUSED_PRIVATE_TIMER
            assert sched.remaining("hh-alice", owner="alice") == []
    finally:
        mem.close()
        asyncio.run(sched.shutdown())


def test_nested_call_refused_after_mid_turn_demotion_and_outer_gates(tmp_path: Path) -> None:
    valid = [True]

    def flip_after_first(_text: str) -> None:
        valid[0] = False

    ha = _FakeHA(on_converse=flip_after_first)
    home = HomeTool(ha)
    reg = ActiveProgramRegistry()
    prog = TurnPrograms(ProgramLimits(max_runtime_s=10.0, max_tool_calls=10), registry=reg, key="s1:t1")
    ctx, mem = _make_ctx(tmp_path, home=home, programs=prog)
    try:
        dec = _attested_decision("all_but_high_harm")
        code = (
            'local r1 = call("home_assistant", {request = "turn on kitchen light"})\n'
            'local r2 = call("home_assistant", {request = "turn off kitchen light"})\n'
            'print(r1)\n'
            'print(r2)\n'
        )
        out = dispatch_tool(PROGRAM_TOOL, {"code": code}, ctx, decision=dec, still_valid=lambda: valid[0])
        lines = out.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("done:")
        assert lines[1] == "refused: speaker identity was withdrawn"
        assert len(ha.conversation_calls) == 1

        # Outer withdrawal before run_program starts
        out_outer = dispatch_tool(
            PROGRAM_TOOL, {"code": 'return "hi"'}, ctx, decision=dec, still_valid=lambda: False
        )
        assert out_outer == "refused: speaker identity was withdrawn"

        # Missing / blank code argument
        for bad_args in ({}, {"code": ""}, {"code": "   "}, {"code": 42}):
            assert dispatch_tool(PROGRAM_TOOL, bad_args, ctx, decision=dec) == "error: missing argument(s) ['code']"

        # Child / unknown outer refusal
        child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
        assert dispatch_tool(PROGRAM_TOOL, {"code": 'return "hi"'}, ctx, decision=child_dec).startswith("refused:")

        # Disabled programs returns unknown tool error
        ctx_off, mem2 = _make_ctx(tmp_path / "off", home=home, programs=None)
        try:
            assert dispatch_tool(PROGRAM_TOOL, {"code": 'return "hi"'}, ctx_off, decision=dec) == (
                "error: unknown tool 'run_program'"
            )
        finally:
            mem2.close()
    finally:
        mem.close()


def test_tool_call_and_sleep_limits_with_injected_clock_and_wait_fn(tmp_path: Path) -> None:
    clock = _FakeClock(0.0)
    reg = ActiveProgramRegistry()
    limits = ProgramLimits(max_runtime_s=10.0, max_tool_calls=2, max_sleep_s=5.0)
    prog = TurnPrograms(limits, registry=reg, key="s1:t1", clock=clock, wait_fn=_make_fake_wait(clock))
    ctx, mem = _make_ctx(tmp_path, programs=prog)
    try:
        dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)

        # Tool call limit enforced
        out_calls = dispatch_tool(
            PROGRAM_TOOL,
            {"code": 'for i = 1, 3 do call("get_time", {}) end'},
            ctx,
            decision=dec,
        )
        assert "error (tool_call_limit)" in out_calls
        assert "2 tool calls already ran" in out_calls

        # Per-sleep limit enforced immediately on virtual clock
        t0 = time.monotonic()
        out_sleep = dispatch_tool(PROGRAM_TOOL, {"code": "sleep(6)"}, ctx, decision=dec)
        assert "error (sleep_limit)" in out_sleep
        assert clock() == 0.0
        assert time.monotonic() - t0 < 1.0

        # Cumulative sleeps hitting max_runtime_s enforced on virtual clock
        out_rt = dispatch_tool(
            PROGRAM_TOOL,
            {"code": "sleep(4)\nsleep(4)\nsleep(4)"},
            ctx,
            decision=dec,
        )
        assert "error (runtime_limit)" in out_rt
        assert clock() <= 10.0
        assert time.monotonic() - t0 < 1.0

        # Valid sleep advances virtual clock without real delay
        clock_ok = _FakeClock(0.0)
        prog_ok = TurnPrograms(limits, registry=reg, key="s1:t2", clock=clock_ok, wait_fn=_make_fake_wait(clock_ok))
        ctx_ok, mem_ok = _make_ctx(tmp_path / "ok", programs=prog_ok)
        try:
            t1 = time.monotonic()
            out_ok = dispatch_tool(PROGRAM_TOOL, {"code": 'sleep(3)\nreturn "slept"'}, ctx_ok, decision=dec)
            assert out_ok == "slept"
            assert clock_ok() == pytest.approx(3.0)
            assert time.monotonic() - t1 < 1.0
        finally:
            mem_ok.close()
    finally:
        mem.close()


def test_nested_run_program_refused_and_context_propagated(tmp_path: Path) -> None:
    reg = ActiveProgramRegistry()
    prog = TurnPrograms(ProgramLimits(max_runtime_s=10.0, max_tool_calls=5), registry=reg, key="s1:t1")
    ctx, mem = _make_ctx(tmp_path, programs=prog, session="sess-42", turn_id="turn-99")
    try:
        dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)

        # Recursion via Lua is blocked
        out_rec = dispatch_tool(
            PROGRAM_TOOL,
            {"code": 'return call("run_program", {code = "return 1"})'},
            ctx,
            decision=dec,
        )
        assert "run_program cannot call itself" in out_rec

        # Direct CoreHostTools.call("run_program", ...) is also refused
        host = CoreHostTools(ctx, decision=dec)
        direct = host.call(PROGRAM_TOOL, {"code": "return 1"})
        assert direct.startswith("refused:") and "run_program cannot call itself" in direct

        # Nested tool call receives the turn's exact ToolContext (session & turn_id)
        out_mem = dispatch_tool(
            PROGRAM_TOOL,
            {"code": 'return call("remember", {fact = "favorite tea is oolong"})'},
            ctx,
            decision=dec,
        )
        assert "error" not in out_mem.lower() and "refused" not in out_mem.lower()
        mem.flush()
        rows = mem.backend.db.execute("SELECT session_id, turn_id FROM events WHERE kind = 'remember'").fetchall()
        assert rows == [("sess-42", "turn-99")]
    finally:
        mem.close()


def test_cancel_handle_listener_and_key_scoping_and_shutdown(tmp_path: Path) -> None:
    # Keys include both connection session and turn id
    assert program_key("s-aaa", "t1") != program_key("s-bbb", "t1")
    assert program_key("s-aaa", "t1") != program_key("s-aaa", "t2")

    # CancelHandle listener fires on abort and immediately if already aborted
    handle = CancelHandle()
    ev1 = threading.Event()
    handle.add_listener(ev1)
    assert not ev1.is_set()
    handle.abort()
    assert ev1.is_set()

    ev2 = threading.Event()
    handle.add_listener(ev2)
    assert ev2.is_set()

    # Brain shutdown cancels all registered programs
    cfg = parse_config(_raw_cfg(tmp_path, programs={}))
    brain = HouseholdBrain(cfg)
    ev3 = threading.Event()
    brain.program_registry.register(program_key("s-1", "t-1"), ev3)
    assert brain.program_registry.active_count() == 1
    asyncio.run(brain.shutdown())
    assert ev3.is_set()
    assert brain.program_registry.active_count() == 0
