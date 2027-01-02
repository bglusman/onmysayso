"""Sandboxed Lua 5.4 policy engine using the shared sandbox with per-decision shared budgets."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, cast

from onmysayso_lua import LuaVM, create_vm, is_sequence_keys, load_lupa

from household.policy_engine import (
    _ALL_SCHEMAS, CompiledPolicy, DelegateFn, PlainDict, PolicyEngine, PolicyLimits, PolicyTimeoutError, _BuiltinError,
)

_MAX_DEPTH, _MAX_NODES, _MAX_BYTES = 8, 256, 16_384


class _Collector(threading.local):
    """How long Python's garbage collector has worked in this thread."""

    since: float | None = None
    total: float = 0.0

    def __call__(self, phase: str, _info: dict[str, int]) -> None:
        if phase == "start":
            self.since = time.thread_time()
        elif self.since is not None:
            self.total += time.thread_time() - self.since
            self.since = None


_collector = _Collector()
gc.callbacks.append(_collector)


def script_time() -> float:
    """Processor time of this thread without the garbage collector: it starts whenever it likes, takes 170 ms with a large heap where a
    rule takes 0.2 ms, and a rule that is out of time is answered by the fallback, which refuses."""
    return time.thread_time() - _collector.total


class PolicyStepLimitError(RuntimeError):
    """Raised when a Lua policy exceeds its instruction step budget."""


@dataclass
class _DecisionBudget:
    clock: Callable[[], float]
    deadline: float
    wall_clock: Callable[[], float]
    wall_deadline: float
    max_steps: int
    steps_used: int = 0

    def check(self, name: str) -> None:
        if self.steps_used > self.max_steps:
            raise PolicyStepLimitError(f"policy {name!r} exceeded {self.max_steps} steps")
        if self.clock() > self.deadline:
            raise PolicyTimeoutError(f"policy {name!r} exceeded cpu limit", limit="cpu")
        if self.wall_clock() > self.wall_deadline:
            raise PolicyTimeoutError(f"policy {name!r} exceeded wall limit", limit="wall")

    def consume(self, steps: int, name: str) -> None:
        self.steps_used += steps
        self.check(name)

    @property
    def remaining_steps(self) -> int:
        return max(1, self.max_steps - self.steps_used)


_CURRENT_BUDGET: ContextVar[_DecisionBudget | None] = ContextVar("policy_lua_budget", default=None)


def _to_lua(lua: Any, val: Any, *, null: Any = None) -> Any:
    if val is None:
        return null
    if type(val) in (bool, int, str):
        return val
    if isinstance(val, list):
        return lua.table_from([_to_lua(lua, x, null=null) for x in cast(list[Any], val)])
    if isinstance(val, Mapping):
        return lua.table_from({k: _to_lua(lua, v, null=null) for k, v in cast(Mapping[str, Any], val).items()})
    raise TypeError(f"unsupported value type {type(val).__name__}")


def _from_lua(raw: Any, *, lua_type_fn: Callable[[Any], str | None], null: Any) -> PlainDict:
    if raw is null or lua_type_fn(raw) != "table":
        raise TypeError("policy boundary requires a table")
    budget = [_MAX_NODES, _MAX_BYTES]

    def charge(nodes: int, byte_count: int) -> None:
        budget[0] -= nodes
        budget[1] -= byte_count
        if budget[0] < 0 or budget[1] < 0:
            raise ValueError("policy value exceeds bounds")

    def convert(val: Any, depth: int, ancestors: list[Any]) -> Any:
        if val is null:
            charge(1, 8)
            return None
        if val is None or type(val) in (bool, int):
            charge(1, 8)
            return val
        if type(val) is str:
            charge(1, len(val.encode("utf-8")) + 2)
            return val
        if lua_type_fn(val) != "table":
            raise TypeError(f"unsupported Lua value {lua_type_fn(val) or type(val).__name__}")
        if depth > _MAX_DEPTH:
            raise ValueError("policy value exceeds max depth")
        if any(val == prev for prev in ancestors):
            raise ValueError("policy value contains cycle")
        charge(1, 16)
        ancestors.append(val)
        try:
            items: list[tuple[Any, Any]] = []
            for k, v in val.items():
                charge(1, 8)
                items.append((k, v))
            if not items:
                return {} if depth == 0 else []
            keys = [k for k, _ in items]
            if depth > 0 and is_sequence_keys(keys):
                by_idx = {k: convert(v, depth + 1, ancestors) for k, v in items}
                return [by_idx[i] for i in range(1, len(items) + 1)]
            out: PlainDict = {}
            for k, v in items:
                if type(k) is not str:
                    raise TypeError("policy table keys must be strings")
                charge(0, len(k.encode("utf-8")) + 2)
                out[k] = convert(v, depth + 1, ancestors)
            return out
        finally:
            ancestors.pop()

    return cast(PlainDict, convert(raw, 0, []))


def _create_policy_vm(
    source: str,
    *,
    name: str,
    limits: PolicyLimits,
    budget: _DecisionBudget,
    delegate_fn: Callable[[Any, Any, Any], Any],
) -> LuaVM:
    budget.check(name)
    remaining = budget.remaining_steps
    hook_interval = min(200, max(1, remaining // 4)) if remaining >= 4 else 1
    vm_ref: list[LuaVM | None] = [None]

    def on_delegate(target: Any, override: Any = None) -> Any:
        vm = vm_ref[0]
        assert vm is not None
        return delegate_fn(vm.lua, target, override)

    def check_abort() -> None:
        budget.consume(hook_interval, name)

    def on_step_limit() -> None:
        budget.steps_used = budget.max_steps + 1
        raise PolicyStepLimitError(f"policy {name!r} exceeded {budget.max_steps} steps")

    vm = create_vm(
        {"delegate": on_delegate},
        max_memory_bytes=limits.max_memory_kb * 1024,
        max_steps=remaining,
        hook_interval=hook_interval,
        chunk_name=f"policy:{name}",
        check_abort=check_abort,
        check_deadline=lambda: budget.check(name),
        on_step_limit=on_step_limit,
        passthrough_errors=(_BuiltinError,),
    )
    vm_ref[0] = vm
    loaded, err = vm.load_chunk(source)
    if not loaded:
        raise SyntaxError(f"syntax error in {name}: {err}")
    return vm


class LuaPolicyEngine:
    """PolicyEngine executing each policy decision in a fresh sandboxed Lua 5.4 VM."""

    name: str = "lua"

    def __init__(
        self,
        *,
        clock: Callable[[], float] = script_time,
        wall_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock

    def _new_budget(self, limits: PolicyLimits) -> _DecisionBudget:
        return _DecisionBudget(
            clock=self._clock, deadline=self._clock() + limits.timeout_ms / 1000.0,
            wall_clock=self._wall_clock, wall_deadline=self._wall_clock() + limits.wall_ms / 1000.0,
            max_steps=limits.max_steps,
        )

    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> CompiledPolicy:
        if type(source) is not str:
            raise TypeError("lua policy source must be a string")
        _rt, _lt, mem_errs, syn_errs, lua_errs = load_lupa()

        def _no_delegate(_lua: Any, _target: Any, _override: Any) -> Any:
            raise ValueError("delegate cannot be called during policy initialization")

        compile_budget = self._new_budget(limits)
        try:
            vm = _create_policy_vm(
                source, name=name, limits=limits, budget=compile_budget, delegate_fn=_no_delegate,
            )
            has_decide = vm.run_init(compile_budget.remaining_steps)
        except syn_errs as exc:
            raise SyntaxError(f"syntax error in {name}: {exc}") from exc
        except (*mem_errs, *lua_errs, TimeoutError, PolicyStepLimitError, MemoryError, RuntimeError) as exc:
            raise ValueError(f"policy {name!r} failed to initialize: {type(exc).__name__}") from exc
        if not has_decide:
            raise ValueError(f"policy {name!r} must define a decide(facts) function")

        def _run(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
            active_budget = _CURRENT_BUDGET.get()
            token: Token[_DecisionBudget | None] | None = None
            if active_budget is None:
                budget = self._new_budget(limits)
                token = _CURRENT_BUDGET.set(budget)
            else:
                budget = active_budget
            try:
                vm_ref: list[LuaVM | None] = [None]

                def _call_delegate(vm_lua: Any, target: Any, override: Any = None) -> Any:
                    budget.consume(1, name)
                    if type(target) is not str:
                        raise TypeError("delegate target must be str")
                    cur_vm = vm_ref[0]
                    assert cur_vm is not None
                    plain_override = None if override is None else _from_lua(
                        override, lua_type_fn=cur_vm.lua_type, null=cur_vm.null,
                    )
                    res = delegate(target, plain_override)
                    budget.check(name)
                    # A result that needs confirmation has no outcome fields: a script may still look for them (they read nil).
                    fields = _ALL_SCHEMAS[name if target == "builtin" else target].out_fields
                    return cur_vm.strict_table(_to_lua(vm_lua, res, null=cur_vm.null), (*fields, "status", "confirmation_reason"), "answer field")

                vm = _create_policy_vm(
                    source, name=name, limits=limits, budget=budget, delegate_fn=_call_delegate,
                )
                vm_ref[0] = vm
                try:
                    vm.run_init(budget.remaining_steps)
                    with vm.lifted_memory():
                        # A misspelled fact would read nil, which is falsy, and could widen what the rule allows.
                        lua_facts = vm.strict_table(_to_lua(vm.lua, facts), facts, "fact")
                    budget.consume(1, name)
                    return _from_lua(vm.run_decide(lua_facts, budget.remaining_steps), lua_type_fn=vm.lua_type, null=vm.null)
                finally:
                    vm_ref[0] = None
            finally:
                if token is not None:
                    _CURRENT_BUDGET.reset(token)

        return _run


def default_policy_engines() -> dict[str, PolicyEngine]:
    """Return the built-in non-Python policy engines available to household config and brain."""
    return {"lua": LuaPolicyEngine()}
