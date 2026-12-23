"""Sandbox call and wait budgets (``sandbox_budget`` vectors) against ``librarian_programs.runner.run_program``.

Each vector's op list becomes a short Lua program run under a fake clock (integer milliseconds) with the runner's
injectable ``clock`` and ``wait_fn``; a tool call advances the clock by its duration, a sleep by the slept time.
A model ``tick`` (time passing between operations) is realised as a sleep of a few nanoseconds that the fake wait
turns into ``ms`` milliseconds, and its nanosecond share is subtracted from ``sleep_total_s``. After each operation
the program prints its number, so the per-operation outcome is read back from the output.

A vector whose last operation is a tick is
still run: the model checks the runtime budget lazily at the next operation, the runner at the tick itself, so after a
trailing tick the runner may already have latched ``runtime_limit`` where the model has no abort yet. For those vectors the
outcomes, call count and sleep total must still match exactly and the abort must equal the model's, or be
``runtime_limit`` when the model has none and the program's total time exceeds the runtime budget (otherwise a trailing tick could
hide any abort code).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as sv

from librarian_programs import runner, types

VECS = sv.load("sandbox_budget")
TICK_SECS_PER_MS = 1e-8  # a tick of N ms is sleep(N * 1e-8); the fake wait recognises it by being below 1e-4 s


class _Clock:
    def __init__(self) -> None:
        self.ms = 0

    def __call__(self) -> float:
        return self.ms / 1000


class _Host:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock

    def names(self) -> frozenset[str]:
        return frozenset({"t"})

    def call(self, name: str, args: dict[str, Any]) -> str:
        self.clock.ms += int(args["d"])
        return "ok"


def _program(ops: list[dict[str, Any]]) -> str:
    parts = []
    for n, op in enumerate(ops, start=1):
        if op["op"] == "call":
            parts.append(f'call("t", {{d={op["dur_ms"]}}}) print({n})')
        elif op["op"] == "sleep":
            parts.append(f"sleep({op['ms'] / 1000!r}) print({n})")
        else:
            parts.append(f"sleep({op['ms'] * TICK_SECS_PER_MS:.12f}) print({n})")
    return "\n".join(parts)


@pytest.mark.parametrize("vec", VECS, ids=sv.ids(VECS))
def test_sandbox_budget(vec: dict[str, Any]) -> None:
    lim, ops = vec["input"]["limits"], vec["input"]["ops"]
    clock = _Clock()

    def wait(_event: threading.Event, secs: float) -> bool:
        clock.ms += round(secs * 1e8) if 0 < secs < 1e-4 else round(secs * 1000)
        return False

    limits = types.ProgramLimits(
        max_sleep_s=lim["max_sleep_ms"] / 1000,
        max_runtime_s=lim["max_runtime_ms"] / 1000,
        max_tool_calls=lim["max_calls"],
    )
    res = runner.run_program(_program(ops), _Host(clock), limits, clock=clock, wait_fn=wait)
    done = {int(x) for x in res.output.split()}
    first_failure = next((n for n in range(1, len(ops) + 1) if n not in done), None)
    outcomes = [
        True if op["op"] == "tick" else (first_failure is None or n < first_failure)
        for n, op in enumerate(ops, start=1)
    ]
    tick_ms = sum(op["ms"] for op in ops if op["op"] == "tick")
    got = {
        "outcomes": outcomes,
        "abort": None if res.ok else res.error_code,
        "calls": res.tool_calls,
        "sleep_ms": round(res.sleep_total_s * 1000 - tick_ms * 1e-5),
    }
    want = dict(vec["expected"])
    if ops and ops[-1]["op"] == "tick" and want["abort"] is None and got["abort"] == "runtime_limit":
        # the runner refuses the trailing tick up front because it would take the total past the budget; the model only
        # notices at the next operation. So the whole program's time must really exceed the budget (not merely reach it).
        total_ms = sum(op.get("dur_ms", op.get("ms", 0)) for op in ops)
        assert total_ms > lim["max_runtime_ms"], f"runtime_limit with {total_ms} ms in total of {lim['max_runtime_ms']}"
        got["abort"] = None  # the runner latched the overrun at the tick; the model would at the next operation
    want_outcomes = [
        True if op["op"] == "tick" else want["outcomes"][n] for n, op in enumerate(ops)
    ]
    want["outcomes"] = want_outcomes
    assert got == want
