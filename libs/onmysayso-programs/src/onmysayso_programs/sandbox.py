"""Lua 5.4 sandbox construction, allowlist environment, and Lua-to-Python argument sanitizer.

``lupa`` is imported lazily inside ``create_sandbox`` so callers that never execute programs
never load the C extension.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from onmysayso_programs.types import ProgramErrorCode, ProgramLimits

INSTRUCTION_LIMIT_SENTINEL = "__ONMYSAYSO_INSTRUCTION_LIMIT__"


class ProgramAbort(Exception):
    """Internal control-flow exception raised when a sandbox limit or cancel trips."""

    def __init__(self, code: ProgramErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ProgramErrorCode = code
        self.message = message


def _short_error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:300]


def _deny_all_attributes(obj: Any, attr_name: str, is_setting: bool) -> Any:
    raise AttributeError("attribute access disabled")


def _live_memory(lua: Any, total_limit: int) -> int:
    """Bytes in use, collecting first when that looks like too many: Lua keeps garbage until it needs the room, and only
    what is still alive counts against a program. (A program cannot set a finalizer: it has no ``setmetatable``.)"""
    used = lua.get_memory_used(total=True)
    if used >= total_limit:
        lua.gccollect()
        used = lua.get_memory_used(total=True)
    return used


@contextmanager
def _lifted_memory(lua: Any, total_limit: int) -> Iterator[None]:
    """Temporarily lift Lua's memory cap around bounded host->Lua setup, then enforce it."""
    lua.set_max_memory(0)
    try:
        yield
    finally:
        lua.set_max_memory(total_limit, total=True)
    if _live_memory(lua, total_limit) >= total_limit:
        raise ProgramAbort("memory_limit", "memory limit exceeded")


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

    local enter_host = host_funcs.enter_host
    local leave_host = host_funcs.leave_host
    local get_source = host_funcs.get_source

    local function wrap_host(raw_fn)
        return function(...)
            enter_host()
            local res = raw_fn(...)
            if leave_host() then
                _error("__ONMYSAYSO_ABORT__", 0)
            end
            return res
        end
    end

    local check_abort = wrap_host(host_funcs.check_abort)
    local on_instruction_limit = wrap_host(host_funcs.on_instruction_limit)
    local host_print = wrap_host(host_funcs.print)
    local wrapped_get_source = wrap_host(get_source)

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
        call = wrap_host(host_funcs.call),
        tools = wrap_host(host_funcs.tools),
        sleep = wrap_host(host_funcs.sleep),
        print = safe_print,
        contains = wrap_host(host_funcs.contains),
        icontains = wrap_host(host_funcs.icontains),
        startswith = wrap_host(host_funcs.startswith),
        endswith = wrap_host(host_funcs.endswith),
        lower = wrap_host(host_funcs.lower),
        upper = wrap_host(host_funcs.upper),
        trim = wrap_host(host_funcs.trim),
        split = wrap_host(host_funcs.split),
        replace = wrap_host(host_funcs.replace),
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

    return function()
        local source = wrapped_get_source()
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
    total_limit: int = lua.get_max_memory(total=True)
    host_depth = [0]
    used_before = [lua.get_memory_used(total=True)]
    abort_box: list[ProgramAbort | None] = [None]
    pending_source: list[str | None] = [None]

    def enter_host() -> None:
        if host_depth[0] == 0:
            used_before[0] = lua.get_memory_used(total=True)
            lua.set_max_memory(0)
        host_depth[0] += 1

    def leave_host() -> bool:
        host_depth[0] -= 1
        if host_depth[0] == 0:
            lua.set_max_memory(total_limit, total=True)
            if abort_box[0] is None and _live_memory(lua, total_limit) >= total_limit:
                abort_box[0] = ProgramAbort("memory_limit", "memory limit exceeded")
        return abort_box[0] is not None

    def get_source() -> str:
        src = pending_source[0]
        if src is None:
            raise ProgramAbort("runtime_error", "missing program source")
        if len(src) > limits.max_source_chars:
            raise ProgramAbort("source_too_large", f"program exceeds {limits.max_source_chars} character limit")
        return src

    def wrap_python_host(fn: Callable[..., Any]) -> Callable[..., Any]:
        # Run with memory limit lifted (via enter_host/leave_host) and never raise Python exceptions into lupa,
        # because lupa's store_raised_exception/py_to_lua allocates into Lua's heap while holding the GIL.
        def wrapped(*args: Any) -> Any:
            try:
                res = fn(*args)
            except ProgramAbort as exc:
                if abort_box[0] is None:
                    abort_box[0] = exc
                return None
            except Exception as exc:  # noqa: BLE001 - sandbox boundary; never raise into lupa
                if abort_box[0] is None:
                    abort_box[0] = ProgramAbort("runtime_error", _short_error(exc))
                return None
            if isinstance(res, (str, bytes)):
                size = len(res.encode("utf-8")) if isinstance(res, str) else len(res)
                if size >= total_limit - used_before[0]:
                    lua.gccollect()  # garbage from before the call does not count against it
                    used_before[0] = lua.get_memory_used(total=True)
                if size >= total_limit - used_before[0]:
                    if abort_box[0] is None:
                        abort_box[0] = ProgramAbort("memory_limit", "memory limit exceeded")
                    return None
            return res

        return wrapped

    wrapped_host_funcs = {name: wrap_python_host(fn) for name, fn in host_funcs.items()}
    wrapped_host_funcs["enter_host"] = enter_host
    wrapped_host_funcs["leave_host"] = leave_host
    wrapped_host_funcs["get_source"] = wrap_python_host(get_source)

    bootstrap = lua.execute(_BOOTSTRAP_LUA)
    effective_interval = min(limits.hook_interval, max(1, limits.max_instructions))
    # Pass host_funcs as a native Lua table so Lua table lookup does not trigger attribute_filter.
    with _lifted_memory(lua, total_limit):
        lua_host_table = lua.table_from(wrapped_host_funcs)
    lua_run_chunk = bootstrap(lua_host_table, limits.max_instructions, effective_interval)

    def run_chunk(source: str) -> Any:
        pending_source[0] = source
        abort_box[0] = None
        host_depth[0] = 0
        try:
            out = lua_run_chunk()
        except Exception:
            if abort_box[0] is not None:
                raise abort_box[0] from None
            raise
        finally:
            pending_source[0] = None
            host_depth[0] = 0
            lua.set_max_memory(total_limit, total=True)
        if abort_box[0] is not None:
            raise abort_box[0]
        return out

    return lua, run_chunk, lua_type_fn, mem_errs, syn_errs, lua_errs
