"""Deterministic virtual clock for ``evals/simhouse`` timing and expiry checks."""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import threading
from collections.abc import Iterator


class SimClock:
    """Thread-safe monotonic virtual clock with concurrent-sleep scheduling.

    Each ``sleep`` registers its own wake-up time ``now + seconds``. Time only
    jumps forward to the earliest pending wake-up when nothing else is ready to
    run on the event loop and no synchronous work holds the clock via ``hold()``.
    Calling ``advance`` moves the clock immediately and wakes every sleeper whose
    wake-up time has been reached.
    """

    def __init__(self, start: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)
        self._seq = itertools.count()
        self._waiters: list[tuple[float, int, asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._tick_scheduled: set[asyncio.AbstractEventLoop] = set()
        self._hold_count = 0

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def now(self) -> float:
        return self()

    def _wake_expired_locked(self) -> list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]:
        due: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        while self._waiters:
            wake_at, _, loop, fut = self._waiters[0]
            if fut.done():
                heapq.heappop(self._waiters)
                continue
            if wake_at > self._now:
                break
            heapq.heappop(self._waiters)
            due.append((loop, fut))
        return due

    @staticmethod
    def _resolve(fut: asyncio.Future[None]) -> None:
        if not fut.done():
            fut.set_result(None)

    def _dispatch(self, due: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]) -> None:
        for loop, fut in due:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._resolve, fut)

    def _schedule_tick_locked(self, loop: asyncio.AbstractEventLoop) -> None:
        if loop.is_closed() or loop in self._tick_scheduled:
            return
        self._tick_scheduled.add(loop)
        loop.call_soon_threadsafe(self._tick, loop)

    def _reschedule_waiting_loops_locked(self) -> None:
        loops = {loop for _, _, loop, fut in self._waiters if not fut.done() and not loop.is_closed()}
        for loop in loops:
            self._schedule_tick_locked(loop)

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError(f"cannot advance clock backwards by {seconds}")
        with self._lock:
            self._now += float(seconds)
            now = self._now
            due = self._wake_expired_locked()
        self._dispatch(due)
        return now

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        """Keep ``sleep`` from jumping ahead while concurrent work advances the clock."""
        with self._lock:
            self._hold_count += 1
        try:
            yield
        finally:
            with self._lock:
                self._hold_count = max(0, self._hold_count - 1)
                if self._hold_count == 0:
                    self._reschedule_waiting_loops_locked()

    def _tick(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._tick_scheduled.discard(loop)
            while self._waiters and self._waiters[0][3].done():
                heapq.heappop(self._waiters)
            if not self._waiters or self._hold_count > 0:
                return
            if getattr(loop, "_ready", None):
                self._schedule_tick_locked(loop)
                return
            earliest = self._waiters[0][0]
            if earliest > self._now:
                self._now = earliest
            due = self._wake_expired_locked()
            still_waiting = any(not fut.done() for _, _, _, fut in self._waiters)
            if still_waiting and self._hold_count == 0:
                self._schedule_tick_locked(loop)
        for target_loop, fut in due:
            if target_loop is loop:
                self._resolve(fut)
            elif not target_loop.is_closed():
                target_loop.call_soon_threadsafe(self._resolve, fut)

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        with self._lock:
            heapq.heappush(self._waiters, (self._now + float(seconds), next(self._seq), loop, fut))
            if self._hold_count == 0:
                self._schedule_tick_locked(loop)
        try:
            await fut
        finally:
            if not fut.done():
                fut.cancel()
