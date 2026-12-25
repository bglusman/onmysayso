"""Lua 5.4 sandbox construction, allowlist environment, and Lua-to-Python argument sanitizer.

``lupa`` is imported lazily inside ``create_sandbox`` so callers that never execute programs
never load the C extension.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from onmysayso_programs.types import ProgramErrorCode, ProgramLimits

INSTRUCTION_LIMIT_SENTINEL = "__ONMYSAYSO_INSTRUCTION_LIMIT__"


class ProgramAbort(Exception):
    """Internal control-flow exception raised when a sandbox limit or cancel trips."""

    def __init__(self, code: ProgramErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ProgramErrorCode = code
        self.message = message


def _deny_all_attributes(obj: Any, attr_name: str, is_setting: bool) -> Any:
    raise AttributeError("attribute access disabled")


# Host-owned Lua 5.4 bootstrap:
# - Captures local refs to load, debug.sethook, getmetatable, error, tostring, type, select, table.concat
# - Locks the shared string metatable to the safe string subset only
# - Builds an allowlist-only sandbox_env (no os/io/debug/package/coroutine/load*/pcall/xpcall/raw*/_G/python)
# - Clears dangerous root globals on this fresh VM as defense-in-depth
# - Returns a runner closure that loads user code in text-only mode ("t") and runs it under debug.sethook
_BOOTSTRAP_LUA = """
return function(host_funcs, max_instructions, hook_interval)
    local _load = load
    local _sethook = debug.sethook
    local _getmetatable = getmetatable
    local _error = error
    local _tostring = tostring
    local _type = type
    local _select = select
    local _concat = table.concat

    local safe_string = {
        len = string.len,
        sub = string.sub,
        lower = string.lower,
        upper = string.upper,
        byte = string.byte,
    }

    local smt = _getmetatable("")
    if smt ~= nil then
        smt.__index = safe_string
        smt.__metatable = false
    end

    local safe_math = {
        abs = math.abs,
        ceil = math.ceil,
        floor = math.floor,
        max = math.max,
        min = math.min,
        fmod = math.fmod,
        modf = math.modf,
        sqrt = math.sqrt,
        huge = math.huge,
        pi = math.pi,
        tointeger = math.tointeger,
        type = math.type,
    }

    local safe_table = {
        insert = table.insert,
        remove = table.remove,
        concat = table.concat,
        sort = table.sort,
    }

    local check_abort = host_funcs.check_abort
    local on_instruction_limit = host_funcs.on_instruction_limit
    local host_print = host_funcs.print

    local function safe_print(...)
        local n = _select("#", ...)
        if n == 0 then
            host_print("")
            return
        end
        local parts = {}
        for i = 1, n do
            parts[i] = _tostring(_select(i, ...))
        end
        host_print(_concat(parts, " "))
    end

    local sandbox_env = {
        call = host_funcs.call,
        tools = host_funcs.tools,
        sleep = host_funcs.sleep,
        print = safe_print,
        contains = host_funcs.contains,
        icontains = host_funcs.icontains,
        startswith = host_funcs.startswith,
        endswith = host_funcs.endswith,
        lower = host_funcs.lower,
        upper = host_funcs.upper,
        trim = host_funcs.trim,
        split = host_funcs.split,
        replace = host_funcs.replace,
        type = _type,
        tostring = _tostring,
        tonumber = tonumber,
        pairs = pairs,
        ipairs = ipairs,
        next = next,
        select = _select,
        error = _error,
        assert = assert,
        math = safe_math,
        table = safe_table,
        string = safe_string,
    }

    os = nil
    io = nil
    debug = nil
    package = nil
    coroutine = nil
    dofile = nil
    loadfile = nil
    load = nil
    loadstring = nil
    collectgarbage = nil
    getmetatable = nil
    setmetatable = nil
    rawget = nil
    rawset = nil
    rawequal = nil
    rawlen = nil
    pcall = nil
    xpcall = nil
    python = nil

    return function(source)
        local fn, err = _load(source, "program", "t", sandbox_env)
        if fn == nil then
            return false, err
        end
        local count = 0
        local function hook()
            count = count + hook_interval
            if count > max_instructions then
                on_instruction_limit()
                _error("__ONMYSAYSO_INSTRUCTION_LIMIT__", 0)
            end
            check_abort()
        end
        _sethook(hook, "", hook_interval)
        local result = fn()
        _sethook()
        if result == nil then
            return true, nil
        end
        return true, _tostring(result)
    end
end
"""


def _is_sequence_keys(keys: list[Any]) -> bool:
    n = len(keys)
    if n == 0:
        return False
    seen: set[int] = set()
    for k in keys:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > n:
            return False
        seen.add(k)
    return len(seen) == n


def sanitize_args(
    raw: Any,
    *,
    lua_type_fn: Callable[[Any], str | None],
    max_depth: int,
    max_bytes: int,
) -> dict[str, Any]:
    """Convert a Lua table (or None) into a plain JSON-safe Python dict.

    An empty or 1-based array-like Lua table at top-level becomes ``{}``.
    Rejects non-string dict keys, cycles, excessive nesting/size, NaN/Inf, and Lua functions/userdata.
    """
    if raw is None:
        return {}
    if lua_type_fn(raw) != "table":
        raise ProgramAbort("invalid_args", "tool arguments must be a table")

    budget = [0]

    def charge(amount: int) -> None:
        budget[0] += amount
        if budget[0] > max_bytes:
            raise ProgramAbort("invalid_args", f"tool arguments exceed {max_bytes} byte limit")

    def convert(val: Any, depth: int, ancestors: list[Any]) -> Any:
        if val is None:
            charge(4)
            return None
        if isinstance(val, bool):
            charge(5)
            return val
        if isinstance(val, int):
            charge(8)
            return int(val)
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ProgramAbort("invalid_args", "non-finite number in tool arguments")
            charge(16)
            return float(val)
        if isinstance(val, str):
            charge(len(val.encode("utf-8")) + 2)
            return val
        if lua_type_fn(val) == "table":
            if depth > max_depth:
                raise ProgramAbort("invalid_args", f"tool arguments nested deeper than {max_depth}")
            for prev in ancestors:
                if val == prev:
                    raise ProgramAbort("invalid_args", "cyclic table in tool arguments")
            charge(16)
            ancestors.append(val)
            try:
                items: list[tuple[Any, Any]] = []
                for k, v in val.items():
                    charge(8)
                    items.append((k, v))
                if not items:
                    return {}
                keys = [k for k, _ in items]
                if _is_sequence_keys(keys):
                    by_idx = {k: convert(v, depth + 1, ancestors) for k, v in items}
                    return [by_idx[i] for i in range(1, len(items) + 1)]
                out_dict: dict[str, Any] = {}
                for k, v in items:
                    if not isinstance(k, str):
                        raise ProgramAbort("invalid_args", "table keys must be strings or 1-based integers")
                    charge(len(k.encode("utf-8")) + 2)
                    out_dict[k] = convert(v, depth + 1, ancestors)
                return out_dict
            finally:
                ancestors.pop()
        raise ProgramAbort("invalid_args", "unsupported value type in tool arguments")

    charge(16)
    top_items: list[tuple[Any, Any]] = []
    for k, v in raw.items():
        charge(8)
        top_items.append((k, v))
    if not top_items:
        return {}
    top_keys = [k for k, _ in top_items]
    if _is_sequence_keys(top_keys):
        # Empty or array-like top-level args table becomes {} (e.g. tools with no params).
        return {}
    clean: dict[str, Any] = {}
    ancestors = [raw]
    for k, v in top_items:
        if not isinstance(k, str):
            raise ProgramAbort("invalid_args", "tool argument keys must be strings")
        charge(len(k.encode("utf-8")) + 2)
        clean[k] = convert(v, 2, ancestors)
    encoded = json.dumps(clean).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ProgramAbort("invalid_args", f"tool arguments exceed {max_bytes} byte limit")
    return clean


def load_lupa() -> tuple[Any, Any, tuple[type[BaseException], ...], tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Lazily import lupa.lua54 and return runtime, lua_type, and error exception tuples."""
    import lupa
    from lupa import lua54

    runtime_cls = lua54.LuaRuntime
    lua_type_fn = getattr(lua54, "lua_type", lupa.lua_type)
    mem_errs = tuple({getattr(lua54, "LuaMemoryError", lupa.LuaMemoryError), lupa.LuaMemoryError, MemoryError})
    syn_errs = tuple({getattr(lua54, "LuaSyntaxError", lupa.LuaSyntaxError), lupa.LuaSyntaxError})
    lua_errs = tuple({getattr(lua54, "LuaError", lupa.LuaError), lupa.LuaError})
    return runtime_cls, lua_type_fn, mem_errs, syn_errs, lua_errs


def create_sandbox(
    host_funcs: dict[str, Any],
    limits: ProgramLimits,
) -> tuple[Any, Any, Callable[[Any], str | None], tuple[type[BaseException], ...], tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Create a fresh isolated Lua 5.4 runtime and return ``(lua, run_chunk, lua_type, mem_errs, syn_errs, lua_errs)``."""
    runtime_cls, lua_type_fn, mem_errs, syn_errs, lua_errs = load_lupa()
    lua = runtime_cls(
        unpack_returned_tuples=False,
        register_eval=False,
        register_builtins=False,
        attribute_filter=_deny_all_attributes,
        max_memory=limits.max_memory_bytes,
    )
    bootstrap = lua.execute(_BOOTSTRAP_LUA)
    effective_interval = min(limits.hook_interval, max(1, limits.max_instructions))
    # Pass host_funcs as a native Lua table so Lua table lookup does not trigger attribute_filter.
    lua_host_table = lua.table_from(host_funcs)
    run_chunk = bootstrap(lua_host_table, limits.max_instructions, effective_interval)
    return lua, run_chunk, lua_type_fn, mem_errs, syn_errs, lua_errs
