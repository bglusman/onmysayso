"""Sandboxed Lua program host adapter and per-turn runner for ``core-py/household``.

Every nested tool call from a Lua program flows through ``dispatch_tool`` with the turn's own ``ToolContext``,
``TurnDecision``, and ``still_valid`` predicate, so caps, ``Cap.LOCKS`` gating of ``home_assistant``, mid-turn
demotion withdrawal, timer owner/quiet rules, and private refusals apply identically to nested calls.

Cancellation is scoped per connection session and turn id (``f"{conn_session}:{turn_id}"``), never per device.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from librarian_programs.registry import ActiveProgramRegistry
from librarian_programs.schema import PROGRAM_TOOL
from librarian_programs.types import ClockFn, ProgramLimits, WaitFn
from librarian_tools.home import HomeTool
from librarian_tools.outcome import Failed, Looked, Malformed, Outcome, Untried
from librarian_tools.tools import ToolContext

from household.authority import cap_for_tool, dispatch_tool, offered_tools

if TYPE_CHECKING:
    from household.llm import CancelHandle
    from household.policy import TurnDecision


def _always_valid() -> bool:
    return True


def program_key(conn_session: str, turn_id: str) -> str:
    """Cancellation registry key scoped to one connection session and one turn (never device id)."""
    return f"{conn_session}:{turn_id}"


def require_programs_runtime() -> None:
    """Verify ``librarian_programs.runner`` and ``lupa`` are importable at startup when ``programs`` is configured."""
    try:
        importlib.import_module("librarian_programs.runner")
    except ImportError as exc:
        raise RuntimeError(
            "programs config section requires package 'librarian-programs' and 'lupa'"
        ) from exc
    try:
        from librarian_programs.sandbox import load_lupa

        load_lupa()
    except ImportError as exc:
        raise RuntimeError(
            "programs config section requires package 'lupa' (install librarian-programs / lupa)"
        ) from exc


class CoreHostTools:
    """``HostTools`` implementation delegating every nested call through ``dispatch_tool``."""

    def __init__(
        self,
        ctx: ToolContext,
        *,
        decision: TurnDecision,
        home: HomeTool | None = None,
        still_valid: Callable[[], bool] = _always_valid,
        made: list[tuple[str, dict[str, Any], str]] | None = None,
    ) -> None:
        """``made``: gets every nested call with its result, for judging what the program really changed."""
        self._made = made
        self._ctx = ctx
        self._decision = decision
        self._home = home if home is not None else getattr(ctx.assistant, "home", None)
        self._still_valid = still_valid

    def names(self) -> frozenset[str]:
        """Tool names allowed for this turn (excluding ``run_program``); empty if programs are not permitted."""
        if self._decision.private_turn or not self._decision.allows(cap_for_tool(PROGRAM_TOOL)):
            return frozenset()
        return frozenset(
            t.name
            for t in offered_tools(decision=self._decision, home=self._home)
            if t.name != PROGRAM_TOOL
        )

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Execute a nested tool call through ``dispatch_tool`` using the turn's own ``ToolContext``."""
        if name == PROGRAM_TOOL:
            return "refused: run_program cannot call itself"
        out = dispatch_tool(
            name,
            args,
            self._ctx,
            decision=self._decision,
            still_valid=self._still_valid,
        )
        if self._made is not None:
            self._made.append((name, args, out))
        return out


class TurnPrograms:
    """Per-turn sandboxed Lua program runner attached to ``ctx.assistant.programs``."""

    def __init__(
        self,
        limits: ProgramLimits,
        *,
        registry: ActiveProgramRegistry,
        key: str,
        cancel: CancelHandle | None = None,
        clock: ClockFn | None = None,
        wait_fn: WaitFn | None = None,
    ) -> None:
        self.limits = limits
        self.registry = registry
        self.key = key
        self._cancel = cancel
        self._clock = clock
        self._wait_fn = wait_fn
        self.made: list[tuple[str, dict[str, Any], str]] = []  # the nested calls of this turn's programs, until taken
        self.on_sleep: Callable[[float], None] | None = None  # hears each sleep as it starts

    def take_made(self) -> list[tuple[str, dict[str, Any], str]]:
        made, self.made = self.made, []
        return made

    def _wait(self, event: threading.Event, seconds: float) -> bool:
        if self.on_sleep is not None and not event.is_set():
            self.on_sleep(seconds)
        return event.wait(seconds) if self._wait_fn is None else self._wait_fn(event, seconds)

    def run(
        self,
        code: str,
        *,
        ctx: ToolContext,
        decision: TurnDecision,
        still_valid: Callable[[], bool] = _always_valid,
    ) -> str:
        """Run ``code`` under ``self.limits`` with per-channel/per-turn cancellation; return tool result string."""
        from librarian_programs.runner import run_program

        host = CoreHostTools(
            ctx,
            decision=decision,
            home=getattr(ctx.assistant, "home", None),
            still_valid=still_valid,
            made=self.made,
        )
        cancel_event = threading.Event()
        if self._cancel is not None:
            self._cancel.add_listener(cancel_event)
        token = self.registry.register(self.key, cancel_event)
        try:
            kw: dict[str, Any] = {}
            if self._clock is not None:
                kw["clock"] = self._clock
            result = run_program(code, host, self.limits, cancel_event, wait_fn=self._wait, **kw)
        finally:
            self.registry.unregister(self.key, token)
            if self._cancel is not None:
                self._cancel.remove_listener(cancel_event)
        text = result.to_tool_result()
        if result.ok:
            return Looked(text)  # what it changed is known from its own calls
        tried = any(isinstance(out, Outcome) and not isinstance(out, Untried) for _, _, out in self.made)
        kind = Failed if tried else Malformed if result.error_code == "syntax_error" else Untried
        return kind(text, "that stopped before it was finished")
