"""Router glue: hosted Jev (OpenCode Go /systemone + head) raced against a local router, finals only.

Mode ``hedged`` starts both at once; the hosted answer wins if it arrives within ``hosted_timeout_s`` without
error, otherwise the local answer is used. ``hosted`` falls back to local on any error. ``local`` never sends
anything out. ``route(text, private=True)`` always routes locally, whatever the mode. The caller passes the
RESOLVED decision (pipeline: privacy mode from device, user and phrases, or a guest turn); the router never
re-derives privacy from the text.

Hosted and local calls run on separate thread pools, so hosted calls stuck past the budget can never queue the
local path behind them.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

from onmysayso_router.route import RouteResult

log = logging.getLogger(__name__)


class Router(Protocol):
    name: str

    def route(self, text: str) -> RouteResult: ...


@dataclass
class Routed:
    result: RouteResult
    used: str  # "hosted" | "local"
    reason: str  # why that one was used
    ms: float


class HedgedRouter:
    def __init__(self, mode: str, hosted: Router | None, local: Router | None,
                 hosted_timeout_s: float = 1.5) -> None:
        if mode not in ("local", "hosted", "hedged"):
            raise ValueError(mode)
        self.mode, self.hosted, self.local, self.timeout = mode, hosted, local, hosted_timeout_s
        self.local_pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="router-local")
        self.hosted_pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="router-hosted")

    def _local(self, text: str, t0: float, reason: str, fut: cf.Future | None = None) -> Routed:
        if self.local is None:
            raise RuntimeError(f"no local router ({reason})")
        r = fut.result() if fut is not None else self.local.route(text)
        return Routed(r, "local", reason, (time.perf_counter() - t0) * 1000)

    def route(self, text: str, *, private: bool = False) -> Routed:
        t0 = time.perf_counter()
        if private:
            return self._local(text, t0, "private")
        if self.mode == "local" or self.hosted is None:
            return self._local(text, t0, "mode=local" if self.mode == "local" else "no hosted router")
        local_fut = self.local_pool.submit(self.local.route, text) if self.mode == "hedged" and self.local else None
        hosted_fut = self.hosted_pool.submit(self.hosted.route, text)
        try:
            r = hosted_fut.result(timeout=self.timeout if self.mode == "hedged" else None)
            return Routed(r, "hosted", "hosted ok", (time.perf_counter() - t0) * 1000)
        except cf.TimeoutError:
            reason = f"hosted timeout >{self.timeout}s"
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            reason = f"hosted error: {type(e).__name__}: {str(e)[:120]}"
        log.warning("router fallback to local: %s", reason)
        return self._local(text, t0, reason, local_fut)


class ChoiceRouter:
    """The tuned Gemini Decision 2 "choice" router run alone (not raced), with a short budget.

    A hosted turn goes to ``hosted`` (GeminiDecisionRouter, frozen v4 settings). A timeout or any error raises, so
    the caller sends the turn to the LLM with no skill: there is no local fallback for a normal turn. A private or
    off-the-record turn never leaves the machine: it routes on ``local`` (as HedgedRouter does), and raises when
    there is no local router, so it goes straight to the LLM. ``hosted`` may be None (no credentials): normal turns
    then raise and go to the LLM. Callers give the hosted client a short timeout and no retries.
    """

    USED = "gemini-choice"

    def __init__(self, hosted: Router | None, local: Router | None, timeout_s: float = 0.4) -> None:
        self.hosted, self.local, self.timeout = hosted, local, timeout_s
        self.mode = "gemini-choice"
        self.pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="router-choice")
        self.slots = threading.BoundedSemaphore(4)  # calls in flight, abandoned ones included

    def route(self, text: str, *, private: bool = False) -> Routed:
        t0 = time.perf_counter()
        if private:
            if self.local is None:
                raise RuntimeError("no local router (private)")
            return Routed(self.local.route(text), "local", "private", (time.perf_counter() - t0) * 1000)
        if self.hosted is None:
            raise RuntimeError("no hosted router")
        if not self.slots.acquire(blocking=False):  # hung calls fill every slot: fail fast, the LLM answers
            raise RuntimeError("choice router busy: all calls in flight")
        try:
            fut = self.pool.submit(self.hosted.route, text)
        except BaseException:
            self.slots.release()
            raise
        fut.add_done_callback(lambda _f: self.slots.release())
        try:
            r = fut.result(timeout=self.timeout)
        except cf.TimeoutError:
            fut.cancel()
            raise TimeoutError(f"choice router timeout >{self.timeout}s") from None
        return Routed(r, self.USED, "choice ok", (time.perf_counter() - t0) * 1000)


def scores_brief(r: RouteResult) -> dict[str, Any]:
    top = sorted(r.scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
    return {"skill": r.skill, "ambiguous": r.ambiguous, "top": [(k, round(v, 2)) for k, v in top]}
