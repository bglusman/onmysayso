"""Subprocess memory-boundary tests verifying host->Lua conversions never deadlock or panic."""

from __future__ import annotations

import subprocess
import sys

import pytest

_HELPER_SWEEP_SCRIPT = """
import dataclasses
from onmysayso_programs.runner import run_program
from onmysayso_programs.types import DEFAULT_LIMITS

class Host:
    def names(self):
        return frozenset({"noop", "other"})
    def call(self, _name, _args):
        return "tool_result_unique_value"

lim = dataclasses.replace(DEFAULT_LIMITS, max_memory_bytes=64 * 1024, max_instructions=10_000_000)

cases = [
    ("call", "local p = call('noop', {k = 'v'})", ("memory_limit",)),
    ("call_table", "local p = call('noop', h)", ("memory_limit", "invalid_args")),
    ("tools", "local p = tools()", ("memory_limit",)),
    ("split", "local p = split('a,b,c', ',')", ("memory_limit",)),
    ("split_err", "local p = split('a,b,c', '')", ("memory_limit", "invalid_args")),
    ("lower", "local p = lower('UNIQUE_LOWER_STR_12345')", ("memory_limit",)),
    ("upper", "local p = upper('unique_upper_str_12345')", ("memory_limit",)),
    ("trim", "local p = trim('  unique_trim_str_12345  ')", ("memory_limit",)),
    ("replace", "local p = replace('unique-str-val', '-', '_')", ("memory_limit",)),
    ("contains", "local p = contains('hello', 'ell')", ("memory_limit",)),
    ("icontains", "local p = icontains('Hello', 'ELL')", ("memory_limit",)),
    ("startswith", "local p = startswith('hello', 'hel')", ("memory_limit",)),
    ("endswith", "local p = endswith('hello', 'llo')", ("memory_limit",)),
    ("print", "print('unique_print_line')", ("memory_limit",)),
    ("sleep_ok", "sleep(0)", ("memory_limit",)),
    ("sleep_err", "sleep(-1)", ("memory_limit", "invalid_args")),
    ("bad_utf8", "local p = lower('\\\\xff')", ("memory_limit", "runtime_error")),
]

for label, stmt, allowed_errs in cases:
    for n in range(645, 705):
        src = f"local h = nil; for i = 1, {n} do h = {{ n = h }} end; {stmt}; return 'ok'"
        res = run_program(src, Host(), lim)
        if not res.ok:
            assert res.error_code in allowed_errs, (label, n, res)

print("SWEEP_OK")
"""

_EDGE_CASES_SCRIPT = """
from onmysayso_programs.runner import run_program
from onmysayso_programs.types import ProgramLimits

class Host:
    def __init__(self, out="ok"):
        self.out = out
    def names(self):
        return frozenset({"noop"})
    def call(self, _name, _args):
        return self.out

# Source exceeding max_memory_bytes must return memory_limit rather than panicking in lua_pushlstring.
r_src = run_program("local x = 1\\n" * 600, Host(), ProgramLimits(max_memory_bytes=4096, max_source_chars=20_000))
assert r_src.ok is False and r_src.error_code == "memory_limit", r_src

# Oversized tool result is rejected cleanly without unbounded Lua allocation.
r_tool = run_program("return call('noop', {})", Host("x" * 2_000_000), ProgramLimits(max_memory_bytes=64 * 1024))
assert r_tool.ok is False and r_tool.error_code == "memory_limit", r_tool

# Tiny memory caps fail cleanly during VM setup without panicking.
for cap in (1, 100, 1024, 4096, 8192):
    r_tiny = run_program("return 1", Host(), ProgramLimits(max_memory_bytes=cap))
    assert r_tiny.ok is False and r_tiny.error_code == "memory_limit", (cap, r_tiny)

# Instruction limit tripping on a nearly-full heap must not deadlock in store_raised_exception.
r_insn = run_program(
    "local h = nil; for i = 1, 661 do h = { n = h } end; while true do end",
    Host(),
    ProgramLimits(max_memory_bytes=64 * 1024, max_instructions=5_000),
)
assert r_insn.ok is False and r_insn.error_code in ("instruction_limit", "memory_limit"), r_insn

print("EDGES_OK")
"""


@pytest.mark.parametrize(
    ("script", "marker"),
    [
        (_HELPER_SWEEP_SCRIPT, "SWEEP_OK"),
        (_EDGE_CASES_SCRIPT, "EDGES_OK"),
    ],
    ids=["helper_sweep_near_memory_limit", "host_to_lua_edge_cases"],
)
def test_memory_boundary_never_hangs_or_panics(script: str, marker: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert marker in proc.stdout


def test_garbage_waiting_to_be_collected_does_not_fail_a_program() -> None:
    script = """
import dataclasses
from onmysayso_programs.runner import run_program
from onmysayso_programs.types import DEFAULT_LIMITS

class Host:
    def names(self):
        return frozenset({"noop"})
    def call(self, _name, _args):
        return "r" * 16_000

lim = dataclasses.replace(DEFAULT_LIMITS, max_memory_bytes=256 * 1024, max_instructions=50_000_000, max_runtime_s=30,
                          max_tool_calls=1000)
src = ("local keep = {} for i = 1, N do keep[i] = {i} end "
       "for k = 1, 60 do local g = {} for j = 1, 200 do g[j] = {j} end local r = call('noop', {}) end return 'ok'")
for n in (1000, 1100, 1200, 1600, 1700):
    res = run_program(src.replace("N", str(n), 1), Host(), lim)
    assert res.ok, (n, res.error_code)
print("OK")
"""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert out.stdout.strip() == "OK", out.stdout + out.stderr
