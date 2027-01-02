"""Lua 5.4 sandbox construction and allowlist environment.

``lupa`` is imported lazily inside ``load_lupa`` / ``create_vm`` so callers that never execute Lua
never load the C extension.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

INSTRUCTION_LIMIT_SENTINEL = "__ONMYSAYSO_INSTRUCTION_LIMIT__"


class _LuaNull:
    __slots__ = ()

    def __repr__(self) -> str:
        return "null"


_LUA_NULL = _LuaNull()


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
def _lifted_memory(
    lua: Any,
    total_limit: int,
    on_memory_limit: Callable[[str], BaseException] | None = None,
) -> Iterator[None]:
    """Temporarily lift Lua's memory cap around bounded host->Lua setup, then enforce it."""
    lua.set_max_memory(0)
    try:
        yield
    finally:
        lua.set_max_memory(total_limit, total=True)
    if _live_memory(lua, total_limit) >= total_limit:
        if on_memory_limit is not None:
            raise on_memory_limit("memory limit exceeded")
        raise MemoryError("memory limit exceeded")


# Host-owned Lua 5.4 bootstrap:
# - Captures local refs to load, debug.sethook, getmetatable, error, tostring, type, select, table.concat, pairs
# - Locks the shared string metatable to the safe string subset only
# - Builds an allowlist-only sandbox_env (no os/io/debug/package/coroutine/load*/pcall/xpcall/raw*/_G/python)
# - Clears dangerous root globals on this fresh VM as defense-in-depth
# - Returns closures to load a text chunk and run it (either directly or via init + decide) under debug.sethook,
#   and one to make reading an unknown name from a table an error
_BOOTSTRAP_LUA = """
return function(host_funcs, hook_interval, chunk_name, null_val)
    local _load = load
    local _sethook = debug.sethook
    local _getmetatable = getmetatable
    local _error = error
    local _tostring = tostring
    local _type = type
    local _select = select
    local _concat = table.concat
    local _pairs = pairs
    local _setmetatable = setmetatable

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

    local enter_host = host_funcs._enter_host
    local leave_host = host_funcs._leave_host
    local get_source = host_funcs._get_source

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

    local check_abort = wrap_host(host_funcs._check_abort)
    local check_deadline = wrap_host(host_funcs._check_deadline)
    local on_step_limit = wrap_host(host_funcs._on_step_limit)
    local wrapped_get_source = wrap_host(get_source)

    local function guard_table(fn, min_args)
        return function(t, ...)
            if _type(t) == "table" and #t >= 256 and _select("#", ...) + 1 >= min_args then
                check_deadline()
            end
            return fn(t, ...)
        end
    end

    local safe_table = {
        insert = guard_table(table.insert, 3),
        remove = guard_table(table.remove, 2),
        concat = guard_table(table.concat, 1),
        sort = guard_table(table.sort, 1),
    }

    local sandbox_env = {
        type = _type,
        tostring = _tostring,
        tonumber = tonumber,
        pairs = _pairs,
        ipairs = ipairs,
        next = next,
        select = _select,
        error = _error,
        assert = assert,
        null = null_val,
        math = safe_math,
        table = safe_table,
        string = safe_string,
    }

    for k, fn in _pairs(host_funcs) do
        if safe_string.sub(k, 1, 1) ~= "_" then
            if k == "print" then
                local host_print = wrap_host(fn)
                sandbox_env.print = function(...)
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
            else
                sandbox_env[k] = wrap_host(fn)
            end
        end
    end

    os, io, debug, package, coroutine = nil, nil, nil, nil, nil
    dofile, loadfile, load, loadstring, collectgarbage = nil, nil, nil, nil, nil
    getmetatable, setmetatable, rawget, rawset, rawequal, rawlen = nil, nil, nil, nil, nil, nil
    pcall, xpcall, python, utf8, warn, print = nil, nil, nil, nil, nil, nil

    local function with_hook(max_steps, fn, arg)
        local count = 0
        local function hook()
            count = count + hook_interval
            if count > max_steps then
                on_step_limit()
                _error("__ONMYSAYSO_INSTRUCTION_LIMIT__", 0)
            end
            check_abort()
        end
        _sethook(hook, "", hook_interval)
        local res = fn(arg)
        _sethook()
        return res
    end

    local loaded_fn = nil
    local function load_chunk()
        local fn, err = _load(wrapped_get_source(), chunk_name, "t", sandbox_env)
        loaded_fn = fn
        if fn == nil then return false, err end
        return true, nil
    end

    local function run_chunk(max_steps)
        local ok, err = load_chunk()
        if not ok then return false, err end
        local result = with_hook(max_steps, loaded_fn)
        if result == nil then return true, nil end
        return true, _tostring(result)
    end

    local function run_init(max_steps)
        if loaded_fn == nil then _error("chunk not loaded", 0) end
        with_hook(max_steps, loaded_fn)
        return _type(sandbox_env.decide) == "function"
    end

    local function run_decide(facts, max_steps)
        local decide_fn = sandbox_env.decide
        if _type(decide_fn) ~= "function" then _error("missing decide function", 0) end
        return with_hook(max_steps, decide_fn, facts)
    end

    -- Reading a name that is not in ``known`` is an error instead of nil. A script has no ``setmetatable`` to undo it.
    local function strict_table(t, known, what)
        return _setmetatable(t, {
            __index = function(_, key)
                if known[key] then return nil end
                _error("unknown " .. what .. " '" .. _tostring(key) .. "'", 2)
            end,
            __metatable = false,
        })
    end

    return load_chunk, run_chunk, run_init, run_decide, strict_table
end
"""


def is_sequence_keys(keys: list[Any]) -> bool:
    """Return True if ``keys`` are the exact 1-based integer range ``1..n`` (never bool)."""
    n = len(keys)
    if n == 0:
        return False
    seen: set[int] = set()
    for k in keys:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > n:
            return False
        seen.add(k)
    return len(seen) == n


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


@dataclass
class LuaVM:
    """Isolated Lua 5.4 VM with host-boundary memory safety."""

    lua: Any
    lua_type: Callable[[Any], str | None]
    mem_errs: tuple[type[BaseException], ...]
    syn_errs: tuple[type[BaseException], ...]
    lua_errs: tuple[type[BaseException], ...]
    _total_limit: int
    _abort_box: list[BaseException | None]
    _host_depth: list[int]
    _pending_source: list[str | None]
    _load_chunk: Any
    _run_chunk: Any
    _run_init: Any
    _run_decide: Any
    _strict_table: Any
    _on_memory_limit: Callable[[str], BaseException]
    null: Any

    @contextmanager
    def lifted_memory(self) -> Iterator[None]:
        """Temporarily lift the VM memory cap around bounded host->Lua conversion."""
        with _lifted_memory(self.lua, self._total_limit, self._on_memory_limit):
            yield

    def strict_table(self, table: Any, known: Iterable[str], what: str) -> Any:
        """Make reading a name outside ``known`` an error in ``table``; a known name without a value still reads nil.
        Call it with the memory cap lifted (``lifted_memory`` or inside a host function)."""
        return self._strict_table(table, self.lua.table_from(dict.fromkeys(known, True)), what)

    def _call_guarded(self, fn: Callable[..., Any], *args: Any, source: str | None = None) -> Any:
        self._pending_source[0] = source
        self._abort_box[0] = None
        self._host_depth[0] = 0
        try:
            out = fn(*args)
        except Exception:
            if self._abort_box[0] is not None:
                raise self._abort_box[0] from None
            raise
        finally:
            self._pending_source[0] = None
            self._host_depth[0] = 0
            self.lua.set_max_memory(self._total_limit, total=True)
        if self._abort_box[0] is not None:
            raise self._abort_box[0]
        return out

    def load_chunk(self, source: str) -> tuple[bool, Any]:
        return cast(tuple[bool, Any], self._call_guarded(self._load_chunk, source=source))

    def run_chunk(self, source: str, max_steps: int) -> Any:
        return self._call_guarded(self._run_chunk, max_steps, source=source)

    def run_init(self, max_steps: int) -> bool:
        return bool(self._call_guarded(self._run_init, max_steps))

    def run_decide(self, facts: Any, max_steps: int) -> Any:
        return self._call_guarded(self._run_decide, facts, max_steps)


def create_vm(
    host_funcs: Mapping[str, Callable[..., Any]],
    *,
    max_memory_bytes: int,
    max_steps: int,
    hook_interval: int,
    chunk_name: str,
    check_abort: Callable[[], None],
    on_step_limit: Callable[[], None],
    check_deadline: Callable[[], None] | None = None,
    max_source_chars: int | None = None,
    on_source_too_large: Callable[[str], BaseException] | None = None,
    on_memory_limit: Callable[[str], BaseException] | None = None,
    on_host_error: Callable[[Exception], BaseException] | None = None,
    passthrough_errors: tuple[type[BaseException], ...] = (),
) -> LuaVM:
    """Create a fresh isolated Lua 5.4 VM with the shared allowlist and memory-safe host callbacks."""
    runtime_cls, lua_type_fn, mem_errs, syn_errs, lua_errs = load_lupa()
    lua = runtime_cls(
        unpack_returned_tuples=False,
        register_eval=False,
        register_builtins=False,
        attribute_filter=_deny_all_attributes,
        max_memory=max_memory_bytes,
    )
    total_limit: int = lua.get_max_memory(total=True)
    mem_err_fn = on_memory_limit or (lambda msg: mem_errs[0](msg))
    source_err_fn = on_source_too_large or ValueError
    host_err_fn = on_host_error or (lambda exc: exc)
    host_depth = [0]
    used_before = [lua.get_memory_used(total=True)]
    abort_box: list[BaseException | None] = [None]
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
                abort_box[0] = mem_err_fn("memory limit exceeded")
        return abort_box[0] is not None

    def get_source() -> str:
        src = pending_source[0]
        if src is None:
            raise RuntimeError("missing source")
        if max_source_chars is not None and len(src) > max_source_chars:
            raise source_err_fn(f"program exceeds {max_source_chars} character limit")
        return src

    def wrap_python_host(fn: Callable[..., Any]) -> Callable[..., Any]:
        # Run with memory limit lifted (via enter_host/leave_host) and never raise Python exceptions into lupa,
        # because lupa's store_raised_exception/py_to_lua allocates into Lua's heap while holding the GIL.
        def wrapped(*args: Any) -> Any:
            try:
                res = fn(*args)
            except passthrough_errors as exc:
                if abort_box[0] is None:
                    abort_box[0] = exc
                return None
            except Exception as exc:  # noqa: BLE001 - sandbox boundary; never raise into lupa
                if abort_box[0] is None:
                    abort_box[0] = host_err_fn(exc)
                return None
            if isinstance(res, (str, bytes)):
                size = len(res.encode("utf-8")) if isinstance(res, str) else len(res)
                if size >= total_limit - used_before[0]:
                    lua.gccollect()  # garbage from before the call does not count against it
                    used_before[0] = lua.get_memory_used(total=True)
                if size >= total_limit - used_before[0]:
                    if abort_box[0] is None:
                        abort_box[0] = mem_err_fn("memory limit exceeded")
                    return None
            return res

        return wrapped

    wrapped_host_funcs: dict[str, Any] = {}
    for name, fn in host_funcs.items():
        if name.startswith("_"):
            raise ValueError(f"host function name cannot start with '_': {name!r}")
        wrapped_host_funcs[name] = wrap_python_host(fn)
    wrapped_host_funcs["_enter_host"] = enter_host
    wrapped_host_funcs["_leave_host"] = leave_host
    wrapped_host_funcs["_check_abort"] = wrap_python_host(check_abort)
    wrapped_host_funcs["_check_deadline"] = wrap_python_host(check_deadline or check_abort)
    wrapped_host_funcs["_on_step_limit"] = wrap_python_host(on_step_limit)
    wrapped_host_funcs["_get_source"] = wrap_python_host(get_source)

    bootstrap = lua.execute(_BOOTSTRAP_LUA)
    effective_interval = min(hook_interval, max(1, max_steps))
    # Pass host_funcs as a native Lua table so Lua table lookup does not trigger attribute_filter.
    with _lifted_memory(lua, total_limit, mem_err_fn):
        lua_host_table = lua.table_from(wrapped_host_funcs)
    load_chunk_fn, run_chunk_fn, run_init_fn, run_decide_fn, strict_table_fn = bootstrap(
        lua_host_table, effective_interval, chunk_name, _LUA_NULL,
    )

    return LuaVM(
        lua=lua,
        lua_type=lua_type_fn,
        mem_errs=mem_errs,
        syn_errs=syn_errs,
        lua_errs=lua_errs,
        _total_limit=total_limit,
        _abort_box=abort_box,
        _host_depth=host_depth,
        _pending_source=pending_source,
        _load_chunk=load_chunk_fn,
        _run_chunk=run_chunk_fn,
        _run_init=run_init_fn,
        _run_decide=run_decide_fn,
        _strict_table=strict_table_fn,
        _on_memory_limit=mem_err_fn,
        null=_LUA_NULL,
    )
