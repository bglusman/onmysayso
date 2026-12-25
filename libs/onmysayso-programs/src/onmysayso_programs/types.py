"""Public types and limits for sandboxed tool-chaining programs."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

ProgramErrorCode = Literal[
    "syntax_error",
    "runtime_error",
    "tool_call_limit",
    "sleep_limit",
    "runtime_limit",
    "instruction_limit",
    "memory_limit",
    "cancelled",
    "invalid_args",
    "source_too_large",
    "host_error",
]


class HostTools(Protocol):
    """Host-provided tool surface for a single turn.

    Implementations MUST enforce the turn's access control on every ``call()``
    and MUST NOT expose ``run_program``.
    """

    def names(self) -> frozenset[str]:
        """Tool names currently allowed for this turn (excluding ``run_program``)."""
        ...

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Execute a tool call with turn access re-checked; return a short string."""
        ...


@dataclass(frozen=True)
class ProgramLimits:
    max_sleep_s: float = 30.0
    max_runtime_s: float = 60.0
    max_tool_calls: int = 50
    max_instructions: int = 100_000
    max_memory_bytes: int = 4 * 1024 * 1024  # 4 MiB Lua heap
    max_output_chars: int = 2_000
    max_source_chars: int = 8_192
    max_arg_depth: int = 4
    max_arg_bytes: int = 8_192
    max_string_helper_bytes: int = 65_536
    hook_interval: int = 1_000

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_sleep_s) or self.max_sleep_s <= 0:
            raise ValueError("max_sleep_s must be finite and > 0")
        if not math.isfinite(self.max_runtime_s) or self.max_runtime_s <= 0:
            raise ValueError("max_runtime_s must be finite and > 0")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be >= 0")
        if self.max_instructions <= 0:
            raise ValueError("max_instructions must be > 0")
        if self.max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be > 0")
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be > 0")
        if self.max_source_chars <= 0:
            raise ValueError("max_source_chars must be > 0")
        if self.max_arg_depth < 1:
            raise ValueError("max_arg_depth must be >= 1")
        if self.max_arg_bytes <= 0:
            raise ValueError("max_arg_bytes must be > 0")
        if self.max_string_helper_bytes <= 0:
            raise ValueError("max_string_helper_bytes must be > 0")
        if self.hook_interval <= 0:
            raise ValueError("hook_interval must be > 0")


DEFAULT_LIMITS = ProgramLimits()


@dataclass(frozen=True)
class ProgramResult:
    ok: bool
    output: str
    error_code: ProgramErrorCode | None = None
    error_message: str | None = None
    tool_calls: int = 0
    tools_called: tuple[tuple[str, int], ...] = ()
    sleep_total_s: float = 0.0
    duration_ms: int = 0
    truncated: bool = False

    def to_tool_result(self) -> str:
        """Short string returned to the LLM as the ``run_program`` tool result."""
        if self.ok:
            if self.output:
                return self.output
            plural = "" if self.tool_calls == 1 else "s"
            return f"ok ({self.tool_calls} tool call{plural})"
        code = self.error_code or "runtime_error"
        msg = self.error_message or code
        if self.tool_calls:
            plural = "" if self.tool_calls == 1 else "s"
            return f"error ({code}): {msg} ({self.tool_calls} tool call{plural} already ran)"
        return f"error ({code}): {msg}"


ClockFn = Callable[[], float]
WaitFn = Callable[[threading.Event, float], bool]
