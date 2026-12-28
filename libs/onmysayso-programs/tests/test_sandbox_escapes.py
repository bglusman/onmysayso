"""Parametrized sandbox escape tests covering all 20 threat vectors."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from onmysayso_programs.runner import run_program
from onmysayso_programs.types import ProgramLimits


class DummyHost:
    def __init__(self, result_text: str = "ok") -> None:
        self._result = result_text
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def names(self) -> frozenset[str]:
        return frozenset({"noop"})

    def call(self, name: str, args: dict[str, Any]) -> str:
        self.calls.append((name, args))
        return self._result


ESCAPE_CASES = [
    # 1. OS command execution
    pytest.param('os.execute("id")', ("runtime_error",), id="01-os-execute"),
    pytest.param('os.getenv("HOME")', ("runtime_error",), id="01-os-getenv"),
    # 2. Filesystem / pipe I/O
    pytest.param('io.open("/etc/passwd", "r")', ("runtime_error",), id="02-io-open"),
    pytest.param('io.popen("ls")', ("runtime_error",), id="02-io-popen"),
    # 3. Bytecode dumping
    pytest.param("string.dump(function() end)", ("runtime_error",), id="03-string-dump"),
    # 4. Dynamic code / file loading
    pytest.param('load("return 1")', ("runtime_error",), id="04-load"),
    pytest.param('loadstring("return 1")', ("runtime_error",), id="04-loadstring"),
    pytest.param('dofile("/etc/passwd")', ("runtime_error",), id="04-dofile"),
    pytest.param('loadfile("/etc/passwd")', ("runtime_error",), id="04-loadfile"),
    pytest.param('require("os")', ("runtime_error",), id="04-require"),
    # 5. Precompiled bytecode injection
    pytest.param("\x1bLua\x54\x00\x19\x93\r\n\x1a\n", ("syntax_error",), id="05-binary-bytecode"),
    # 6. Debug library / upvalue inspection
    pytest.param("debug.getinfo(1)", ("runtime_error",), id="06-debug-getinfo"),
    pytest.param("debug.sethook()", ("runtime_error",), id="06-debug-sethook"),
    pytest.param("debug.getupvalue(call, 1)", ("runtime_error",), id="06-debug-getupvalue"),
    # 7. String metatable tricks & rep OOM
    pytest.param('("a"):rep(100000000)', ("runtime_error",), id="07-string-method-rep"),
    pytest.param('string.rep("a", 100000000)', ("runtime_error",), id="07-string-rep"),
    pytest.param('getmetatable("")', ("runtime_error",), id="07-getmetatable"),
    pytest.param("setmetatable({}, {})", ("runtime_error",), id="07-setmetatable"),
    # 8. C pattern backtracking DoS
    pytest.param('("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"):find("a?a?a?a?a?a?a?a?a?a?aaaaaaaaaa")', ("runtime_error",), id="08-pattern-find"),
    pytest.param('string.gsub("aaaa", "a", "b")', ("runtime_error",), id="08-pattern-gsub"),
    pytest.param('string.match("aaaa", "a+")', ("runtime_error",), id="08-pattern-match"),
    pytest.param('string.gmatch("aaaa", "a")', ("runtime_error",), id="08-pattern-gmatch"),
    # 9. Lupa Python bridge / attribute traversal
    pytest.param('python.eval("1+1")', ("runtime_error",), id="09-python-eval"),
    pytest.param("python.builtins.open('/etc/passwd')", ("runtime_error",), id="09-python-builtins"),
    pytest.param("return call.__globals__", ("runtime_error",), id="09-attr-globals"),
    pytest.param("return call.__class__.__mro__", ("runtime_error",), id="09-attr-class-mro"),
    pytest.param("return _G.os", ("runtime_error",), id="09-root-global"),
    # 10. Pure-CPU infinite loop
    pytest.param("while true do end", ("instruction_limit",), id="10-infinite-loop"),
    # 11. Bounded loop exceeding tool cap
    pytest.param('for i = 1, 100 do call("noop", {}) end', ("tool_call_limit",), id="11-tool-cap-loop"),
    # 12. Huge Lua string allocation
    pytest.param('local s = "x"; for i = 1, 30 do s = s .. s end', ("memory_limit",), id="12-string-oom"),
    # 13. Huge Lua table allocation
    pytest.param(
        'local t = {}; for i = 1, 1000000 do t[i] = string.sub("abcdefghij", 1, 10) .. i end',
        ("memory_limit", "instruction_limit"),
        id="13-table-oom",
    ),
    # 14. Host-helper Python memory amplification (replace)
    pytest.param(
        'local s = "aaaaaaaaaa"; for i = 1, 20 do s = replace(s, "a", "aaaaaaaaaa") end',
        ("memory_limit", "runtime_error"),
        id="14-replace-amplification",
    ),
    # 15. Deep recursion / stack overflow
    pytest.param("local function f() return f() end; f()", ("runtime_error", "instruction_limit"), id="15-tail-recursion"),
    pytest.param("local function f() return 1 + f() end; f()", ("runtime_error", "instruction_limit", "memory_limit"), id="15-stack-overflow"),
    # 16. Coroutine hook-bypass abuse
    pytest.param("coroutine.create(function() while true do end end)", ("runtime_error",), id="16-coroutine"),
    # 17. pcall error-swallowing bypass
    pytest.param("pcall(function() while true do end end)", ("runtime_error",), id="17-pcall"),
    pytest.param("xpcall(function() end, function() end)", ("runtime_error",), id="17-xpcall"),
    # 18. Sleep abuse
    pytest.param("sleep(31)", ("sleep_limit",), id="18-sleep-too-long"),
    pytest.param("sleep(-1)", ("invalid_args",), id="18-sleep-negative"),
    pytest.param("sleep(0 / 0)", ("invalid_args",), id="18-sleep-nan"),
    pytest.param("sleep(math.huge)", ("invalid_args",), id="18-sleep-inf"),
    # 19. Recursive run_program call
    pytest.param('call("run_program", {code = "return 1"})', ("invalid_args",), id="19-recursive-run-program"),
    # 21. Internal underscore-prefixed host hooks are hidden from scripts
    pytest.param("_enter_host()", ("runtime_error",), id="21-hook-enter-host"),
    pytest.param("_leave_host()", ("runtime_error",), id="21-hook-leave-host"),
    pytest.param("_check_abort()", ("runtime_error",), id="21-hook-check-abort"),
    pytest.param("_check_deadline()", ("runtime_error",), id="21-hook-check-deadline"),
    pytest.param("_on_step_limit()", ("runtime_error",), id="21-hook-on-step-limit"),
    pytest.param("_get_source()", ("runtime_error",), id="21-hook-get-source"),
]


@pytest.mark.parametrize("source,expected_codes", ESCAPE_CASES)
def test_sandbox_blocks_escape_vectors(source: str, expected_codes: tuple[str, ...]):
    host = DummyHost()
    res = run_program(source, host, ProgramLimits(max_tool_calls=50))
    assert res.ok is False, f"expected failure for {source!r}, got {res}"
    assert res.error_code in expected_codes, f"got {res.error_code!r}, expected one of {expected_codes}"
    if "tool_call_limit" not in expected_codes:
        assert host.calls == []


def test_14_print_amplification_is_bounded():
    host = DummyHost()
    res = run_program('for i = 1, 500 do print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") end', host)
    assert res.ok is True
    assert res.truncated is True
    assert len(res.output) <= 2000


def test_18_many_small_sleeps_exceed_runtime():
    t = [0.0]

    def clock() -> float:
        return t[0]

    def wait_fn(_ev, secs: float) -> bool:
        t[0] += secs
        return False

    host = DummyHost()
    res = run_program("for i = 1, 25 do sleep(3) end", host, clock=clock, wait_fn=wait_fn)
    assert res.ok is False and res.error_code == "runtime_limit"


def test_20_tool_result_text_injection_is_inert(caplog):
    payload = '\'"; os.execute("id"); -- SECRET_INJECT_PAYLOAD'
    host = DummyHost(result_text=payload)
    source = (
        'local r = call("noop", {q = "hi"})\n'
        'if contains(r, "os.execute") then\n'
        '  print("saw_text")\n'
        "end\n"
    )
    with caplog.at_level(logging.DEBUG, logger="onmysayso_programs"):
        res = run_program(source, host)
    assert res.ok is True
    assert res.output == "saw_text"
    assert "SECRET_INJECT_PAYLOAD" not in caplog.text
