"""Deterministic virtual clock for ``evals/simhouse`` timing and expiry checks."""

from __future__ import annotations

import asyncio
import threading


class SimClock:
    """Thread-safe monotonic virtual clock.

    Advances when the simulator steps it (``advance``) or when the program waits
    on it via ``sleep``. Using a simulated clock keeps timing and conversation-window
    checks deterministic while still measuring waits inside the voice loop.
    """

    def __init__(self, start: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def now(self) -> float:
        return self()

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError(f"cannot advance clock backwards by {seconds}")
        with self._lock:
            self._now += float(seconds)
            return self._now

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.advance(seconds)
        await asyncio.sleep(0)
