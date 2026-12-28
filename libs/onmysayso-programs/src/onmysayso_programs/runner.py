"""Sandboxed program runner with budget tracking, cancellable sleep, and privacy-strict logging."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from onmysayso_lua.sandbox import (
    INSTRUCTION_LIMIT_SENTINEL,
    create_vm,
    is_sequence_keys,
)
from onmysayso_programs.types import (
    DEFAULT_LIMITS,
    ClockFn,
    HostTools,
    ProgramErrorCode,
    ProgramLimits,
    ProgramResult,
    WaitFn,
)

log = logging.getLogger(__name__)
_SPLIT_MAX_PARTS = 256
_TRUNC_MARKER = "\n[truncated]"
_HOST_POLL_S = 0.02


def _effects(completed: int) -> str:
    return f"{completed} tool call{'' if completed == 1 else 's'} completed before it"


def _default_wait(event: threading.Event, seconds: float) -> bool:
    return event.wait(seconds)


class ProgramAbort(Exception):
    """Internal control-flow exception raised when a sandbox limit or cancel trips."""

    def __init__(self, code: ProgramErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ProgramErrorCode = code
        self.message = message


def _short_error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:300]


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
                if is_sequence_keys(keys):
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
    if is_sequence_keys(top_keys):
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


def create_sandbox(
    host_funcs: dict[str, Any],
    limits: ProgramLimits,
) -> tuple[Any, Any, Callable[[Any], str | None], tuple[type[BaseException], ...], tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Create a fresh isolated Lua 5.4 runtime and return ``(lua, run_chunk, lua_type, mem_errs, syn_errs, lua_errs)``."""
    public_funcs = dict(host_funcs)
    check_abort = public_funcs.pop("check_abort")
    on_instruction_limit = public_funcs.pop("on_instruction_limit")
    vm = create_vm(
        public_funcs,
        max_memory_bytes=limits.max_memory_bytes,
        max_steps=limits.max_instructions,
        hook_interval=limits.hook_interval,
        chunk_name="program",
        check_abort=check_abort,
        on_step_limit=on_instruction_limit,
        max_source_chars=limits.max_source_chars,
        on_source_too_large=lambda msg: ProgramAbort("source_too_large", msg),
        on_memory_limit=lambda msg: ProgramAbort("memory_limit", msg),
        on_host_error=lambda exc: exc if isinstance(exc, ProgramAbort) else ProgramAbort("runtime_error", _short_error(exc)),
    )
    return vm.lua, lambda source: vm.run_chunk(source, limits.max_instructions), vm.lua_type, vm.mem_errs, vm.syn_errs, vm.lua_errs


class _RunState:
    def __init__(self, max_output_chars: int) -> None:
        self.max_output_chars = max_output_chars
        self.abort_code: ProgramErrorCode | None = None
        self.abort_message: str | None = None
        self.tool_calls = 0
        self.tools_called: dict[str, int] = {}
        self.sleep_total_s = 0.0
        self.output_parts: list[str] = []
        self.output_len = 0
        self.truncated = False

    def latch(self, code: ProgramErrorCode, message: str) -> ProgramAbort:
        if self.abort_code is None:
            self.abort_code = code
            self.abort_message = message
        return ProgramAbort(self.abort_code, self.abort_message or code)

    def append_output(self, text: str) -> None:
        if self.truncated:
            return
        sep = 1 if self.output_parts else 0
        avail = self.max_output_chars - self.output_len - sep
        if avail <= 0:
            self.truncated = True
            return
        if len(text) > avail:
            self.output_parts.append(text[:avail])
            self.output_len += sep + avail
            self.truncated = True
            return
        self.output_parts.append(text)
        self.output_len += sep + len(text)

    def final_output(self) -> str:
        out = "\n".join(self.output_parts)
        if not self.truncated:
            return out
        if len(_TRUNC_MARKER) <= self.max_output_chars:
            head = out[: self.max_output_chars - len(_TRUNC_MARKER)].rstrip("\n")
            return head + _TRUNC_MARKER
        return out[: self.max_output_chars]


def _log_result(result: ProgramResult, source_chars: int) -> None:
    """Emit one INFO record with counts and timing only; never source, args, results, output, or errors."""
    outcome = "ok" if result.ok else (result.error_code or "runtime_error")
    tools_map = dict(result.tools_called)
    log.info(
        "program_completed outcome=%s duration_ms=%d tool_calls=%d sleep_total_s=%.3f "
        "source_chars=%d output_chars=%d truncated=%s tools_called=%s",
        outcome,
        result.duration_ms,
        result.tool_calls,
        result.sleep_total_s,
        source_chars,
        len(result.output),
        result.truncated,
        tools_map,
        extra={
            "outcome": outcome,
            "duration_ms": result.duration_ms,
            "tool_calls": result.tool_calls,
            "tools_called": tools_map,
            "sleep_total_s": result.sleep_total_s,
            "source_chars": source_chars,
            "output_chars": len(result.output),
            "truncated": result.truncated,
        },
    )


def run_program(
    source: str,
    host: HostTools,
    limits: ProgramLimits = DEFAULT_LIMITS,
    cancel_event: threading.Event | None = None,
    *,
    clock: ClockFn = time.monotonic,
    wait_fn: WaitFn | None = None,
) -> ProgramResult:
    """Execute a short sandboxed Lua 5.4 program against ``host``. Never raises."""
    start_t = clock()
    state = _RunState(limits.max_output_chars)
    cancel = cancel_event if cancel_event is not None else threading.Event()
    wait = wait_fn if wait_fn is not None else _default_wait
    source_chars = len(source) if isinstance(source, str) else 0

    def finish(
        ok: bool,
        error_code: ProgramErrorCode | None = None,
        error_message: str | None = None,
    ) -> ProgramResult:
        duration_ms = max(0, int(round((clock() - start_t) * 1000)))
        result = ProgramResult(
            ok=ok,
            output=state.final_output(),
            error_code=error_code,
            error_message=error_message,
            tool_calls=state.tool_calls,
            tools_called=tuple(sorted(state.tools_called.items())),
            sleep_total_s=state.sleep_total_s,
            duration_ms=duration_ms,
            truncated=state.truncated,
        )
        _log_result(result, source_chars)
        return result

    # Pre-flight checks before allocating or importing Lua.
    if not isinstance(source, str):
        return finish(False, "invalid_args", "program code must be a string")
    if len(source) > limits.max_source_chars:
        return finish(False, "source_too_large", f"program exceeds {limits.max_source_chars} character limit")
    if cancel.is_set():
        return finish(False, "cancelled", "program cancelled")

    allowed_names = frozenset(n for n in host.names() if n != "run_program")
    max_helper_bytes = limits.max_string_helper_bytes

    def check_abort() -> None:
        if state.abort_code is not None:
            raise ProgramAbort(state.abort_code, state.abort_message or state.abort_code)
        if cancel.is_set():
            raise state.latch("cancelled", "program cancelled")
        if clock() - start_t > limits.max_runtime_s:
            raise state.latch("runtime_limit", f"exceeded {limits.max_runtime_s:g}s total runtime limit")

    def on_instruction_limit() -> None:
        raise state.latch("instruction_limit", f"exceeded {limits.max_instructions} instruction limit")

    def require_str(val: Any, what: str) -> str:
        check_abort()
        if not isinstance(val, str):
            raise state.latch("invalid_args", f"{what} must be a string")
        if len(val.encode("utf-8")) > max_helper_bytes:
            raise state.latch("memory_limit", f"{what} exceeds {max_helper_bytes} byte string helper limit")
        return val

    def bound_helper_str(val: str, what: str) -> str:
        if len(val.encode("utf-8")) > max_helper_bytes:
            raise state.latch("memory_limit", f"{what} exceeds {max_helper_bytes} byte string helper limit")
        return val

    lua_ref: list[Any] = [None]
    lua_type_ref: list[Any] = [None]

    def host_call(name: Any = None, raw_args: Any = None) -> str:
        check_abort()
        if not isinstance(name, str) or not name:
            raise state.latch("invalid_args", "tool name must be a non-empty string")
        if name == "run_program":
            raise state.latch("invalid_args", "run_program cannot call itself")
        if state.tool_calls >= limits.max_tool_calls:
            raise state.latch("tool_call_limit", f"exceeded {limits.max_tool_calls} tool call limit")
        try:
            clean_args = sanitize_args(
                raw_args,
                lua_type_fn=lua_type_ref[0],
                max_depth=limits.max_arg_depth,
                max_bytes=limits.max_arg_bytes,
            )
        except ProgramAbort as exc:
            raise state.latch(exc.code, exc.message) from None
        state.tool_calls += 1
        log_name = name if name in allowed_names else "<disallowed>"
        state.tools_called[log_name] = state.tools_called.get(log_name, 0) + 1
        completed_before = state.tool_calls - 1
        box: dict[str, Any] = {}
        done = threading.Event()

        def run_host() -> None:
            try:
                box["out"] = host.call(name, clean_args)
            except Exception as exc:  # noqa: BLE001 - host boundary; the raw text is never shown
                box["err"] = exc
            finally:
                done.set()

        threading.Thread(target=run_host, name="program-host-call", daemon=True).start()
        # A blocked host call must not hold the program past its budget or a cancel: wait in short slices.
        while not done.wait(_HOST_POLL_S):
            if cancel.is_set():
                raise state.latch("cancelled", f"program cancelled ({_effects(completed_before)})")
            if clock() - start_t > limits.max_runtime_s:
                raise state.latch(
                    "runtime_limit",
                    f"tool '{log_name}' was still running at the {limits.max_runtime_s:g}s limit and may still "
                    f"finish ({_effects(completed_before)})",
                )
        if "err" in box:
            raise state.latch("host_error", f"tool '{log_name}' failed")
        out = box.get("out")
        check_abort()
        out_str = out if isinstance(out, str) else str(out)
        if len(out_str.encode("utf-8")) >= limits.max_memory_bytes:
            raise state.latch("memory_limit", "tool result exceeds memory limit")
        return out_str

    def host_tools() -> Any:
        check_abort()
        names = sorted(allowed_names)
        if sum(len(n.encode("utf-8")) for n in names) >= limits.max_memory_bytes:
            raise state.latch("memory_limit", "tool list exceeds memory limit")
        return lua_ref[0].table_from(names)

    def host_sleep(seconds: Any = None) -> None:
        check_abort()
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise state.latch("invalid_args", "sleep duration must be a number")
        secs = float(seconds)
        if not math.isfinite(secs) or secs < 0:
            raise state.latch("invalid_args", "sleep duration must be a finite non-negative number")
        if secs > limits.max_sleep_s:
            raise state.latch("sleep_limit", f"sleep({secs:g}) exceeds {limits.max_sleep_s:g}s per-sleep limit")
        elapsed = clock() - start_t
        if elapsed + secs > limits.max_runtime_s:
            raise state.latch(
                "runtime_limit",
                f"sleep({secs:g}) would exceed {limits.max_runtime_s:g}s total runtime limit",
            )
        cancelled = wait(cancel, secs)
        if cancelled or cancel.is_set():
            raise state.latch("cancelled", "program cancelled")
        state.sleep_total_s += secs
        check_abort()

    def host_print(line: Any = "") -> None:
        check_abort()
        state.append_output(line if isinstance(line, str) else str(line))

    def helper_contains(s: Any = None, sub: Any = None) -> bool:
        return require_str(sub, "substring") in require_str(s, "text")

    def helper_icontains(s: Any = None, sub: Any = None) -> bool:
        return require_str(sub, "substring").lower() in require_str(s, "text").lower()

    def helper_startswith(s: Any = None, prefix: Any = None) -> bool:
        return require_str(s, "text").startswith(require_str(prefix, "prefix"))

    def helper_endswith(s: Any = None, suffix: Any = None) -> bool:
        return require_str(s, "text").endswith(require_str(suffix, "suffix"))

    def helper_lower(s: Any = None) -> str:
        return bound_helper_str(require_str(s, "text").lower(), "lower output")

    def helper_upper(s: Any = None) -> str:
        return bound_helper_str(require_str(s, "text").upper(), "upper output")

    def helper_trim(s: Any = None) -> str:
        return bound_helper_str(require_str(s, "text").strip(), "trim output")

    def helper_split(s: Any = None, sep: Any = None) -> Any:
        text = require_str(s, "text")
        if sep is not None:
            sep_s = require_str(sep, "separator")
            if sep_s == "":
                raise state.latch("invalid_args", "split separator cannot be empty")
            parts = text.split(sep_s, _SPLIT_MAX_PARTS)
        else:
            parts = text.split(None, _SPLIT_MAX_PARTS)
        if len(parts) > _SPLIT_MAX_PARTS:
            raise state.latch("memory_limit", f"split exceeded {_SPLIT_MAX_PARTS} parts")
        return lua_ref[0].table_from(parts)

    def helper_replace(s: Any = None, old: Any = None, new: Any = None) -> str:
        text = require_str(s, "text")
        old_s = require_str(old, "old")
        new_s = require_str(new, "new")
        count = (len(text) + 1) if old_s == "" else text.count(old_s)
        est = len(text.encode("utf-8")) + count * (len(new_s.encode("utf-8")) - len(old_s.encode("utf-8")))
        if est > max_helper_bytes:
            raise state.latch("memory_limit", f"replace output exceeds {max_helper_bytes} byte limit")
        out = text.replace(old_s, new_s)
        if len(out.encode("utf-8")) > max_helper_bytes:
            raise state.latch("memory_limit", f"replace output exceeds {max_helper_bytes} byte limit")
        return out

    host_funcs: dict[str, Any] = {
        "call": host_call,
        "tools": host_tools,
        "sleep": host_sleep,
        "print": host_print,
        "contains": helper_contains,
        "icontains": helper_icontains,
        "startswith": helper_startswith,
        "endswith": helper_endswith,
        "lower": helper_lower,
        "upper": helper_upper,
        "trim": helper_trim,
        "split": helper_split,
        "replace": helper_replace,
        "check_abort": check_abort,
        "on_instruction_limit": on_instruction_limit,
    }

    lua: Any = None
    run_chunk: Any = None
    mem_errs: tuple[type[BaseException], ...] = (MemoryError,)
    syn_errs: tuple[type[BaseException], ...] = ()
    lua_errs: tuple[type[BaseException], ...] = ()
    try:
        lua, run_chunk, lua_type_fn, mem_errs, syn_errs, lua_errs = create_sandbox(host_funcs, limits)
        lua_ref[0] = lua
        lua_type_ref[0] = lua_type_fn
        loaded, result_val = run_chunk(source)
        if not loaded:
            return finish(False, "syntax_error", _short_error(ValueError(str(result_val))))
        if result_val is not None:
            state.append_output(str(result_val))
        return finish(True)
    except ProgramAbort as exc:
        return finish(False, exc.code, exc.message)
    except Exception as exc:  # noqa: BLE001 - sandbox boundary; map all VM/lupa errors to structured results
        if state.abort_code is not None:
            return finish(False, state.abort_code, state.abort_message)
        if isinstance(exc, mem_errs):
            return finish(False, "memory_limit", "memory limit exceeded")
        if syn_errs and isinstance(exc, syn_errs):
            return finish(False, "syntax_error", _short_error(exc))
        if INSTRUCTION_LIMIT_SENTINEL in str(exc):
            return finish(False, "instruction_limit", f"exceeded {limits.max_instructions} instruction limit")
        if lua_errs and isinstance(exc, lua_errs):
            return finish(False, "runtime_error", _short_error(exc))
        return finish(False, "runtime_error", _short_error(exc))
    finally:
        lua_ref[0] = None
        lua_type_ref[0] = None
        run_chunk = None
        lua = None
