"""Tests for ``onmysayso_lua`` sandboxed Lua 5.4 VM construction and escape blocking."""

from __future__ import annotations

import importlib
import sys
from typing import Any

import pytest

from onmysayso_lua import INSTRUCTION_LIMIT_SENTINEL, create_vm, is_sequence_keys


class _StepLimit(RuntimeError):
    pass


def _make_vm(
    host_funcs: dict[str, Any] | None = None,
    *,
    max_memory_bytes: int = 256 * 1024,
    max_steps: int = 10_000,
    hook_interval: int = 100,
    max_source_chars: int | None = None,
    on_source_too_large: Any = None,
):
    return create_vm(
        host_funcs or {},
        max_memory_bytes=max_memory_bytes,
        max_steps=max_steps,
        hook_interval=hook_interval,
        chunk_name="test",
        check_abort=lambda: None,
        on_step_limit=lambda: (_ for _ in ()).throw(_StepLimit("step limit")),
        max_source_chars=max_source_chars,
        on_source_too_large=on_source_too_large,
    )


def test_importing_onmysayso_lua_does_not_import_lupa(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in [k for k in sys.modules if k == "lupa" or k.startswith("lupa.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "lupa", None)
    monkeypatch.delitem(sys.modules, "onmysayso_lua", raising=False)
    monkeypatch.delitem(sys.modules, "onmysayso_lua.sandbox", raising=False)

    mod = importlib.import_module("onmysayso_lua")
    assert mod.INSTRUCTION_LIMIT_SENTINEL == INSTRUCTION_LIMIT_SENTINEL


def test_create_vm_rejects_underscore_host_function_names() -> None:
    with pytest.raises(ValueError, match="cannot start with '_'"):
        create_vm(
            {"_x": lambda: None},
            max_memory_bytes=256 * 1024,
            max_steps=1000,
            hook_interval=100,
            chunk_name="test",
            check_abort=lambda: None,
            on_step_limit=lambda: None,
        )


def test_is_sequence_keys() -> None:
    assert is_sequence_keys([1]) is True
    assert is_sequence_keys([2, 1, 3]) is True
    assert is_sequence_keys([]) is False
    assert is_sequence_keys([0, 1]) is False
    assert is_sequence_keys([1, 3]) is False
    assert is_sequence_keys([True]) is False
    assert is_sequence_keys(["a"]) is False
    assert is_sequence_keys([1, 1]) is False


def test_max_source_chars_allows_at_limit_and_rejects_past_it() -> None:
    class _TooLarge(RuntimeError):
        pass

    vm = _make_vm(max_source_chars=10, on_source_too_large=_TooLarge)
    assert vm.run_chunk("return 123", 100) == (True, "123")
    with pytest.raises(_TooLarge, match="10 character limit"):
        vm.run_chunk("return 1234", 100)


VM_ESCAPE_CASES = [
    pytest.param('os.execute("id")', "lua", id="os-execute"),
    pytest.param('io.open("/etc/passwd", "r")', "lua", id="io-open"),
    pytest.param("string.dump(function() end)", "lua", id="string-dump"),
    pytest.param('load("return 1")', "lua", id="load"),
    pytest.param('loadstring("return 1")', "lua", id="loadstring"),
    pytest.param('dofile("/etc/passwd")', "lua", id="dofile"),
    pytest.param('loadfile("/etc/passwd")', "lua", id="loadfile"),
    pytest.param('require("os")', "lua", id="require"),
    pytest.param("\x1bLua\x54\x00\x19\x93\r\n\x1a\n", "syntax", id="binary-bytecode"),
    pytest.param("debug.getinfo(1)", "lua", id="debug-getinfo"),
    pytest.param("debug.sethook()", "lua", id="debug-sethook"),
    pytest.param("debug.getupvalue(echo, 1)", "lua", id="debug-getupvalue"),
    pytest.param('("a"):rep(100000000)', "lua", id="string-method-rep"),
    pytest.param('string.rep("a", 100000000)', "lua", id="string-rep"),
    pytest.param('getmetatable("")', "lua", id="getmetatable"),
    pytest.param("setmetatable({}, {})", "lua", id="setmetatable"),
    pytest.param('string.gsub("aaaa", "a", "b")', "lua", id="pattern-gsub"),
    pytest.param('python.eval("1+1")', "lua", id="python-eval"),
    pytest.param("return echo.__globals__", "lua", id="attr-globals"),
    pytest.param("return _G.os", "lua", id="root-global"),
    pytest.param("while true do end", "step", id="infinite-loop"),
    pytest.param('local s = "x"; for i = 1, 30 do s = s .. s end', "mem", id="string-oom"),
    pytest.param("coroutine.create(function() end)", "lua", id="coroutine"),
    pytest.param("pcall(function() end)", "lua", id="pcall"),
    pytest.param("xpcall(function() end, function() end)", "lua", id="xpcall"),
    pytest.param("_enter_host()", "lua", id="hook-enter-host"),
    pytest.param("_leave_host()", "lua", id="hook-leave-host"),
    pytest.param("_check_abort()", "lua", id="hook-check-abort"),
    pytest.param("_check_deadline()", "lua", id="hook-check-deadline"),
    pytest.param("_on_step_limit()", "lua", id="hook-on-step-limit"),
    pytest.param("_get_source()", "lua", id="hook-get-source"),
]


@pytest.mark.parametrize("source,kind", VM_ESCAPE_CASES)
def test_vm_blocks_escape_vectors(source: str, kind: str) -> None:
    calls: list[Any] = []
    vm = _make_vm({"echo": lambda x: calls.append(x)})
    if kind == "syntax":
        ok, _err = vm.run_chunk(source, 10_000)
        assert ok is False
    elif kind == "step":
        with pytest.raises(_StepLimit):
            vm.run_chunk(source, 1_000)
    elif kind == "mem":
        with pytest.raises(vm.mem_errs):
            vm.run_chunk(source, 10_000)
    else:
        with pytest.raises(vm.lua_errs):
            vm.run_chunk(source, 10_000)
    assert calls == []


def test_run_init_and_run_decide_with_lifted_memory() -> None:
    vm = _make_vm()
    ok, err = vm.load_chunk("function decide(facts) return facts.ok end")
    assert ok is True and err is None
    assert vm.run_init(1000) is True
    with vm.lifted_memory():
        facts = vm.lua.table_from({"ok": True})
    assert vm.run_decide(facts, 1000) is True


def test_lifted_memory_rejects_allocation_over_limit_on_exit() -> None:
    vm = _make_vm(max_memory_bytes=128 * 1024)
    kept: list[Any] = []
    with pytest.raises(MemoryError, match="memory limit exceeded"):
        with vm.lifted_memory():
            kept.append(vm.lua.table_from({f"k{i}": "x" * 4000 for i in range(100)}))
    assert kept
