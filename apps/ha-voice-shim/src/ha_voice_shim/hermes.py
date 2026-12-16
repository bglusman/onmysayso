"""Hermes fall-through: a turn the owner addresses to Hermes ("ask Hermes ...") is answered by Hermes's voice agent
instead of the local model, with a hard deadline and a spoken fall back to the local model.

This module opens no connections (the egress rule keeps those in ``server.py``): it only decides which turns go to
Hermes and bounds the call. The HTTP call is the injected ``ask`` (``server.hermes_upstream``). Hosted data leaves the
house on this path, so the caller never offers it a private or off-the-record turn.
"""

from __future__ import annotations

import concurrent.futures
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

DEFAULT_PREFIXES = ("ask hermes",)
NOTICE = "Hermes did not answer, so I will try myself."
PRIVATE_NOTICE = "I did not ask Hermes about that, so I will answer myself."
MAX_INFLIGHT = 4
MAX_REPLY_CHARS = 1500  # a spoken answer; longer output is cut rather than read out for a minute
STRIP = " ,:;.-—"


class HermesError(Exception):
    """Hermes answered with nothing usable."""


def parse_prefixes(raw: str | None) -> tuple[str, ...]:
    """Comma-separated trigger phrases (``HERMES_TRIGGERS``), lowercased; empty or unset gives the default."""
    found = tuple(p.strip().lower() for p in (raw or "").split(",") if p.strip())
    return found or DEFAULT_PREFIXES


@dataclass
class HermesBackend:
    ask: Callable[[str], str]  # question -> spoken answer; raises on any failure
    prefixes: tuple[str, ...] = DEFAULT_PREFIXES
    timeout: float = 15.0
    _inflight: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _pool: concurrent.futures.ThreadPoolExecutor = field(
        default_factory=lambda: concurrent.futures.ThreadPoolExecutor(max_workers=MAX_INFLIGHT, thread_name_prefix="hermes"),
        repr=False)

    def match(self, text: str) -> str | None:
        """The question with the trigger phrase removed, or None when the turn is not addressed to Hermes."""
        t = text.strip()
        low = t.lower()
        for p in sorted(self.prefixes, key=len, reverse=True):
            if low.startswith(p) and (len(low) == len(p) or not low[len(p)].isalnum()):
                rest = t[len(p):].strip(STRIP).strip()
                if rest:
                    return rest
        return None

    def answer(self, question: str) -> str:
        """Hermes's reply within ``timeout`` seconds in total, else TimeoutError; empty replies raise HermesError."""
        with self._lock:  # a call that timed out still holds its worker: when all are held, fail at once
            if self._inflight >= MAX_INFLIGHT:
                raise HermesError("busy")
            self._inflight += 1

        def run() -> str:
            try:
                return self.ask(question)
            finally:
                with self._lock:
                    self._inflight -= 1
        reply = self._pool.submit(run).result(timeout=self.timeout)
        reply = (reply or "").strip()
        if not reply:
            raise HermesError("empty reply")
        return reply[:MAX_REPLY_CHARS]
