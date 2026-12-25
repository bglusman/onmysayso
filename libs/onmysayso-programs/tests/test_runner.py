"""Tests for onmysayso_programs runner, limits, cancellation, registry, and privacy-strict logging."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest

from onmysayso_programs.registry import ActiveProgramRegistry
from onmysayso_programs.runner import run_program
from onmysayso_programs.types import ProgramLimits


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_fake_wait(clock: FakeClock):
    def _wait(event: threading.Event, seconds: float) -> bool:
        if event.is_set():
            return True
        clock.advance(seconds)
        return event.is_set()

    return _wait


class RecordingHost:
    def __init__(
        self,
        allowed: set[str] | None = None,
        handler=None,
        clock: FakeClock | None = None,
    ) -> None:
        self._allowed = frozenset(allowed if allowed is not None else {"home_assistant", "noop"})
        self._handler = handler
        self._clock = clock
        self.calls: list[tuple[float, str, dict[str, Any]]] = []

    def names(self) -> frozenset[str]:
        return self._allowed

    def call(self, name: str, args: dict[str, Any]) -> str:
        t = self._clock() if self._clock is not None else 0.0
        self.calls.append((t, name, args))
        if self._handler is not None:
            return self._handler(name, args)
        return "Done"


# ------------------------------------------------------------------ core flows


def test_lights_blink_virtual_clock():
    clock = FakeClock(0.0)
    host = RecordingHost({"home_assistant"}, clock=clock)
    source = (
        'call("home_assistant", {request = "turn off the office light"})\n'
        "sleep(3)\n"
        'call("home_assistant", {request = "turn on the office light"})\n'
        'print("toggled office light")\n'
    )
    t0 = time.monotonic()
    res = run_program(source, host, clock=clock, wait_fn=make_fake_wait(clock))
    elapsed_real = time.monotonic() - t0

    assert res.ok is True
    assert res.error_code is None
    assert res.output == "toggled office light"
    assert res.sleep_total_s == pytest.approx(3.0)
    assert res.tool_calls == 2
    assert res.tools_called == (("home_assistant", 2),)
    assert host.calls == [
        (0.0, "home_assistant", {"request": "turn off the office light"}),
        (3.0, "home_assistant", {"request": "turn on the office light"}),
    ]
    assert elapsed_real < 1.0


def test_conditional_on_tool_result():
    source = (
        'local state = call("home_assistant", {request = "is the porch light on"})\n'
        'if icontains(state, "on") then\n'
        '  call("home_assistant", {request = "turn off the porch light"})\n'
        '  print("turned off")\n'
        "else\n"
        '  print("already off")\n'
        "end\n"
    )

    host_on = RecordingHost(
        {"home_assistant"},
        handler=lambda _n, a: "The porch light is currently ON" if "is the porch" in a["request"] else "Done",
    )
    r1 = run_program(source, host_on)
    assert r1.ok is True
    assert r1.output == "turned off"
    assert [a["request"] for _, _, a in host_on.calls] == [
        "is the porch light on",
        "turn off the porch light",
    ]

    host_off = RecordingHost(
        {"home_assistant"},
        handler=lambda _n, a: "off",
    )
    r2 = run_program(source, host_off)
    assert r2.ok is True
    assert r2.output == "already off"
    assert [a["request"] for _, _, a in host_off.calls] == ["is the porch light on"]


def test_string_helpers_tools_and_safe_stdlib():
    host = RecordingHost({"weather", "get_time", "run_program"})
    source = (
        "local ts = tools()\n"
        "assert(#ts == 2)\n"
        'assert(ts[1] == "get_time" and ts[2] == "weather")\n'
        'assert(contains("hello world", "world"))\n'
        'assert(icontains("Hello World", "WORLD"))\n'
        'assert(startswith("prefix_val", "pre"))\n'
        'assert(endswith("prefix_val", "val"))\n'
        'assert(lower("AbC") == "abc")\n'
        'assert(upper("AbC") == "ABC")\n'
        'assert(trim("  hi  ") == "hi")\n'
        'assert(replace("a-b-c", "-", "_") == "a_b_c")\n'
        'local parts = split("one,two,three", ",")\n'
        'assert(#parts == 3 and parts[2] == "two")\n'
        'local s = "Hello"\n'
        'assert(s:lower() == "hello" and s:upper() == "HELLO" and s:sub(1, 2) == "He" and s:len() == 5)\n'
        "assert(math.floor(3.7) == 3)\n"
        'local t = {"b", "a"}; table.sort(t); assert(table.concat(t, ",") == "a,b")\n'
        'return "all_good"\n'
    )
    res = run_program(source, host)
    assert res.ok is True
    assert res.output == "all_good"


def test_arg_sanitizer_plain_types_and_edge_cases():
    seen: list[dict[str, Any]] = []

    def capture(_name: str, args: dict[str, Any]) -> str:
        seen.append(args)
        return "ok"

    host = RecordingHost({"noop"}, handler=capture)
    source = (
        'call("noop")\n'
        'call("noop", {})\n'
        'call("noop", {"a", "b"})\n'
        'call("noop", {flag = true, count = 3, ratio = 1.5, nested = {items = {1, 2, 3}, d = {e = {f = "ok"}}}})\n'
    )
    res = run_program(source, host)
    assert res.ok is True
    assert seen == [
        {},
        {},
        {},
        {"flag": True, "count": 3, "ratio": 1.5, "nested": {"items": [1, 2, 3], "d": {"e": {"f": "ok"}}}},
    ]
    # Ensure everything is plain Python (no lupa table proxies leaked).
    assert type(seen[3]) is dict
    assert type(seen[3]["nested"]) is dict
    assert type(seen[3]["nested"]["items"]) is list


def test_arg_sanitizer_rejects_cyclic_deep_and_bad_args():
    host = RecordingHost({"noop"})

    cyclic = 'local t = {}; t.self = t; call("noop", t)'
    r_cyc = run_program(cyclic, host)
    assert r_cyc.ok is False and r_cyc.error_code == "invalid_args"

    depth5 = 'call("noop", {a = {b = {c = {d = {e = 1}}}}})'
    r_deep = run_program(depth5, host)
    assert r_deep.ok is False and r_deep.error_code == "invalid_args"

    nan_arg = 'call("noop", {x = 0 / 0})'
    r_nan = run_program(nan_arg, host)
    assert r_nan.ok is False and r_nan.error_code == "invalid_args"

    non_table = 'call("noop", 42)'
    r_nt = run_program(non_table, host)
    assert r_nt.ok is False and r_nt.error_code == "invalid_args"

    bad_key = 'call("noop", {[true] = 1})'
    r_bk = run_program(bad_key, host)
    assert r_bk.ok is False and r_bk.error_code == "invalid_args"

    fn_val = 'call("noop", {f = function() end})'
    r_fn = run_program(fn_val, host)
    assert r_fn.ok is False and r_fn.error_code == "invalid_args"

    big_arg = 'local s = "x"; for i = 1, 14 do s = s .. s end; call("noop", {big = s})'
    r_big = run_program(big_arg, host, ProgramLimits(max_arg_bytes=512))
    assert r_big.ok is False and r_big.error_code == "invalid_args"

    assert host.calls == []


# ------------------------------------------------------------------ cancellation


def test_cancel_mid_sleep():
    host = RecordingHost({"home_assistant"})
    cancel = threading.Event()
    source = (
        'call("home_assistant", {request = "before"})\n'
        "sleep(20)\n"
        'call("home_assistant", {request = "after"})\n'
    )
    box: dict[str, Any] = {}

    def worker() -> None:
        box["res"] = run_program(source, host, cancel_event=cancel)

    t0 = time.monotonic()
    th = threading.Thread(target=worker)
    th.start()
    time.sleep(0.03)
    cancel.set()
    th.join(timeout=2.0)
    elapsed = time.monotonic() - t0

    assert not th.is_alive()
    assert elapsed < 1.0
    res = box["res"]
    assert res.ok is False
    assert res.error_code == "cancelled"
    assert [a["request"] for _, _, a in host.calls] == ["before"]
    assert "1 tool call already ran" in res.to_tool_result()


def test_cancel_mid_cpu_loop():
    host = RecordingHost({"noop"})

    # Pre-set cancel event stops before VM execution.
    pre = threading.Event()
    pre.set()
    r_pre = run_program("while true do end", host, cancel_event=pre)
    assert r_pre.ok is False and r_pre.error_code == "cancelled"

    # Cancel raised from another thread while a CPU loop is spinning.
    cancel = threading.Event()
    box: dict[str, Any] = {}

    def worker() -> None:
        box["res"] = run_program(
            "while true do end",
            host,
            ProgramLimits(max_instructions=50_000_000, hook_interval=500),
            cancel_event=cancel,
        )

    th = threading.Thread(target=worker)
    th.start()
    time.sleep(0.03)
    cancel.set()
    th.join(timeout=2.0)

    assert not th.is_alive()
    assert box["res"].ok is False
    assert box["res"].error_code == "cancelled"


# ------------------------------------------------------------------ every cap violated


def test_sleep_per_call_limit():
    clock = FakeClock(0.0)
    host = RecordingHost({"noop"}, clock=clock)
    res = run_program("sleep(30.1)", host, clock=clock, wait_fn=make_fake_wait(clock))
    assert res.ok is False and res.error_code == "sleep_limit"
    assert clock() == 0.0


def test_many_small_sleeps_hit_runtime_limit():
    clock = FakeClock(0.0)
    host = RecordingHost({"noop"}, clock=clock)
    res = run_program("for i = 1, 5 do sleep(15) end", host, clock=clock, wait_fn=make_fake_wait(clock))
    assert res.ok is False and res.error_code == "runtime_limit"
    assert clock() <= 60.0


def test_slow_tool_calls_hit_runtime_limit():
    clock = FakeClock(0.0)

    def slow(_name: str, _args: dict[str, Any]) -> str:
        clock.advance(25.0)
        return "slow"

    host = RecordingHost({"noop"}, handler=slow, clock=clock)
    res = run_program(
        'for i = 1, 5 do call("noop", {}) end',
        host,
        clock=clock,
        wait_fn=make_fake_wait(clock),
    )
    assert res.ok is False and res.error_code == "runtime_limit"
    assert len(host.calls) == 3


def test_tool_call_limit():
    host = RecordingHost({"noop"})
    res_ok = run_program('for i = 1, 50 do call("noop", {}) end', host)
    assert res_ok.ok is True and res_ok.tool_calls == 50

    host2 = RecordingHost({"noop"})
    res_over = run_program('for i = 1, 51 do call("noop", {}) end', host2)
    assert res_over.ok is False and res_over.error_code == "tool_call_limit"
    assert res_over.tool_calls == 50


def test_instruction_limit():
    host = RecordingHost({"noop"})
    res = run_program("while true do end", host)
    assert res.ok is False and res.error_code == "instruction_limit"


def test_memory_limit_and_health_after():
    host = RecordingHost({"noop"})
    res_str = run_program('local s = "x"; for i = 1, 30 do s = s .. s end', host)
    assert res_str.ok is False and res_str.error_code == "memory_limit"

    res_tbl = run_program(
        'local t = {}; for i = 1, 1000000 do t[i] = string.sub("abcdefghij", 1, 10) .. i end',
        host,
        ProgramLimits(max_instructions=5_000_000),
    )
    assert res_tbl.ok is False and res_tbl.error_code in ("memory_limit", "instruction_limit")

    # Interpreter health check: fresh run immediately after OOM succeeds cleanly.
    res_clean = run_program('print("healthy")', host)
    assert res_clean.ok is True and res_clean.output == "healthy"


def test_output_truncation():
    host = RecordingHost({"noop"})
    source = 'for i = 1, 200 do print("01234567890123456789012345678901234567890123456789") end'
    res = run_program(source, host)
    assert res.ok is True
    assert res.truncated is True
    assert len(res.output) <= 2000
    assert "[truncated]" in res.output


def test_source_too_large():
    host = RecordingHost({"noop"})
    res = run_program("a = 1\n" * 2000, host)
    assert res.ok is False and res.error_code == "source_too_large"


def test_syntax_error_and_host_error_redaction(caplog):
    host = RecordingHost({"noop"})
    res_syn = run_program("if x != 1 then end", host)
    assert res_syn.ok is False and res_syn.error_code == "syntax_error"

    def boom(_name: str, _args: dict[str, Any]) -> str:
        raise RuntimeError("SECRET_INTERNAL_TRACE")

    host_err = RecordingHost({"noop"}, handler=boom)
    with caplog.at_level(logging.DEBUG, logger="onmysayso_programs"):
        res_err = run_program('call("noop", {})', host_err)
    assert res_err.ok is False and res_err.error_code == "host_error"
    assert "SECRET_INTERNAL_TRACE" not in (res_err.error_message or "")
    assert "SECRET_INTERNAL_TRACE" not in res_err.to_tool_result()
    assert "SECRET_INTERNAL_TRACE" not in caplog.text


def test_to_tool_result_formatting():
    host = RecordingHost({"noop"})
    res = run_program('call("noop", {})', host)
    assert res.ok is True and res.output == ""
    assert res.to_tool_result() == "ok (1 tool call)"

    res2 = run_program('return "done_val"', host)
    assert res2.ok is True and res2.to_tool_result() == "done_val"


# ------------------------------------------------------------------ privacy logging


def test_logs_never_contain_sensitive_text(caplog):
    host = RecordingHost({"home_assistant"}, handler=lambda _n, _a: "SECRET_RES_TOKEN")
    source = (
        '-- SECRET_SRC_TOKEN\n'
        'local r = call("home_assistant", {request = "SECRET_ARG_TOKEN"})\n'
        'print("SECRET_OUT_TOKEN " .. r)\n'
    )
    with caplog.at_level(logging.DEBUG, logger="onmysayso_programs"):
        res = run_program(source, host)
        err_res = run_program('error("SECRET_LUA_ERR_TOKEN")', host)

    assert res.ok is True
    assert err_res.ok is False and err_res.error_code == "runtime_error"

    sentinels = ("SECRET_SRC_TOKEN", "SECRET_ARG_TOKEN", "SECRET_RES_TOKEN", "SECRET_OUT_TOKEN", "SECRET_LUA_ERR_TOKEN")
    assert len(caplog.records) == 2
    for rec in caplog.records:
        assert rec.levelno == logging.INFO
        msg = rec.getMessage()
        blob = msg + " " + repr(rec.__dict__)
        for s in sentinels:
            assert s not in blob

    ok_rec = caplog.records[0]
    assert ok_rec.outcome == "ok"
    assert ok_rec.tool_calls == 1
    assert ok_rec.tools_called == {"home_assistant": 1}
    assert isinstance(ok_rec.duration_ms, int)
    assert ok_rec.source_chars == len(source)
    assert ok_rec.output_chars == len(res.output)
    assert ok_rec.truncated is False
    assert caplog.records[1].outcome == "runtime_error"


# ------------------------------------------------------------------ registry & concurrency


def test_active_program_registry_hygiene_and_isolation():
    reg = ActiveProgramRegistry()
    e1, e2, e3 = threading.Event(), threading.Event(), threading.Event()
    t1 = reg.register("office", e1)
    t2 = reg.register("kitchen", e2)
    assert reg.active_count() == 2

    assert reg.cancel("office") == 1
    assert e1.is_set() and not e2.is_set()
    assert reg.cancel("office") == 0

    # New registration on "office" is not clobbered by stale unregister of t1.
    t3 = reg.register("office", e3)
    reg.unregister("office", t1)
    assert reg.active_count("office") == 1

    # Default key fallback for empty string.
    e4 = threading.Event()
    t4 = reg.register("", e4)
    assert reg.active_count("default") == 1
    assert reg.cancel("") == 1
    assert e4.is_set()
    reg.unregister("", t4)

    assert reg.cancel_all() == 2
    assert e2.is_set() and e3.is_set()
    reg.unregister("kitchen", t2)
    reg.unregister("office", t3)
    assert reg.active_count() == 0


def test_concurrent_runs_in_separate_threads():
    results: dict[str, Any] = {}

    def run_one(tag: str) -> None:
        host = RecordingHost({"noop"}, handler=lambda _n, a: f"{tag}:{a['v']}")
        results[tag] = run_program(f'print(call("noop", {{v = "{tag}"}}))', host)

    t1 = threading.Thread(target=run_one, args=("A",))
    t2 = threading.Thread(target=run_one, args=("B",))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert results["A"].ok is True and results["A"].output == "A:A"
    assert results["B"].ok is True and results["B"].output == "B:B"


def test_a_blocked_host_call_is_cut_off_at_the_runtime_budget_and_reports_partial_effects():
    release = threading.Event()

    def handler(_name: str, args: dict[str, Any]) -> str:
        if args.get("slow"):
            release.wait(10)
        return "Done"

    host = RecordingHost({"noop"}, handler=handler)
    t0 = time.monotonic()
    res = run_program(
        'call("noop", {})\ncall("noop", {slow = true})\ncall("noop", {})',
        host,
        ProgramLimits(max_runtime_s=0.4),
    )
    elapsed = time.monotonic() - t0
    release.set()
    assert elapsed < 2.0
    assert res.ok is False and res.error_code == "runtime_limit"
    assert "1 tool call completed" in (res.error_message or "")
    assert len(host.calls) == 2  # the third step never started


def test_cancel_during_a_blocked_host_call_returns_promptly():
    release = threading.Event()
    cancel = threading.Event()
    host = RecordingHost({"noop"}, handler=lambda _n, _a: release.wait(10) and "Done" or "Done")
    threading.Timer(0.2, cancel.set).start()
    t0 = time.monotonic()
    res = run_program('call("noop", {})', host, ProgramLimits(max_runtime_s=30.0), cancel)
    release.set()
    assert time.monotonic() - t0 < 2.0
    assert res.ok is False and res.error_code == "cancelled"
