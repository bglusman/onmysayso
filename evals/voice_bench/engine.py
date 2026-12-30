"""Voice-engine connector protocol, bench clocks, structured calls, abilities, and timed events."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol

from onmysayso_voice.transport.types import SAMPLE_RATE

FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
TimesLabel = Literal["preset", "measured"]
_LEADING_ART_RE = re.compile(r"^(?:the|my|our)\s+")


@dataclass(frozen=True)
class CoreCall:
    """Structured representation of a core request compared by meaning."""

    what: str
    which: tuple[str, ...]
    value: int | str | None = None


def _norm_target(name: str) -> str:
    return _LEADING_ART_RE.sub("", " ".join(name.strip().lower().split()))


def normalize_core_call(call: CoreCall) -> CoreCall:
    val: int | str | None = call.value.strip().lower() if isinstance(call.value, str) else call.value
    return CoreCall(
        what=" ".join(call.what.strip().lower().split()),
        which=tuple(sorted(_norm_target(t) for t in call.which if t.strip())),
        value=val,
    )


class Clock(Protocol):
    def now_ms(self) -> float: ...
    async def sleep_ms(self, ms: float) -> None: ...


class ManualClock:
    """Deterministic virtual clock driven frame by frame by the bench."""

    def __init__(self, start_ms: float = 0.0) -> None:
        self._now_ms = float(start_ms)
        self._waiters: list[tuple[float, asyncio.Event]] = []

    def now_ms(self) -> float:
        return self._now_ms

    def set_ms(self, ms: float) -> None:
        if ms < self._now_ms:
            raise ValueError(f"clock cannot move backwards: {ms} < {self._now_ms}")
        self._now_ms = float(ms)
        self._waiters = [(d, ev) for d, ev in self._waiters if not (d <= self._now_ms and (ev.set() or True))]

    async def sleep_ms(self, ms: float, stop: asyncio.Event | None = None) -> None:
        if ms <= 0:
            await asyncio.sleep(0)
            return
        ev = asyncio.Event()
        self._waiters.append((self._now_ms + ms, ev))
        if stop is None:
            await ev.wait()
            return
        tasks = [asyncio.create_task(ev.wait()), asyncio.create_task(stop.wait())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def release_all(self) -> None:
        for _, ev in self._waiters:
            ev.set()
        self._waiters.clear()


class RealTimeClock:
    """Monotonic wall clock anchored at the start of a real-time bench run."""

    def __init__(self, start_monotonic: float | None = None) -> None:
        self._start = time.monotonic() if start_monotonic is None else start_monotonic

    @property
    def start_monotonic(self) -> float:
        return self._start

    def now_ms(self) -> float:
        return (time.monotonic() - self._start) * 1000.0

    async def sleep_ms(self, ms: float) -> None:
        if ms > 0:
            await asyncio.sleep(ms / 1000.0)


class Abilities(NamedTuple):
    transcript_in: bool = False
    transcript_out: bool = False
    asks_core: bool = False
    full_duplex: bool = False


class Audio(NamedTuple):
    at_ms: float
    pcm: bytes
    sample_rate: int = SAMPLE_RATE


class Said(NamedTuple):
    at_ms: float
    text: str


class Heard(NamedTuple):
    at_ms: float
    text: str


class Ask(NamedTuple):
    at_ms: float
    call_id: str
    request: str = ""
    call: CoreCall | None = None


class Answer(NamedTuple):
    at_ms: float
    call_id: str
    text: str
    ok: bool


class Flush(NamedTuple):
    at_ms: float


class Yielded(NamedTuple):
    at_ms: float
    reason: str


class TurnOver(NamedTuple):
    at_ms: float


EngineEvent = Audio | Said | Heard | Ask | Answer | Flush | Yielded | TurnOver


def check_frame(pcm: bytes) -> None:
    if len(pcm) != FRAME_BYTES:
        raise ValueError(f"expected {FRAME_BYTES}-byte 20 ms 16 kHz mono PCM frame, got {len(pcm)} bytes")


class VoiceEngine(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def abilities(self) -> Abilities: ...
    @property
    def times(self) -> TimesLabel: ...
    @property
    def realtime(self) -> bool: ...
    async def start(self, clock: Clock, on_event: Callable[[EngineEvent], None]) -> None: ...
    async def feed(self, pcm: bytes) -> None: ...
    async def answer(self, call_id: str, text: str, ok: bool) -> None: ...
    async def stop(self) -> None: ...
