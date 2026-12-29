"""Run the false-wake experiment (arms A, B, C, C2) through the core's real ``SkillRouter``.

Usage:
    .venv/bin/python -m evals.addressed.run --backend hosted --model gemini-decision-2 --arms A,B,C,C2
    .venv/bin/python -m evals.addressed.run --backend local --local-url http://127.0.0.1:8080 --local-model my-model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.authority import permitted_skills  # noqa: E402
from household.confirm import read_answer  # noqa: E402

from evals.models.metrics import is_local_url  # noqa: E402
from household.llm import CancelHandle  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.questions import is_stop  # noqa: E402
from household.skill_router import (  # noqa: E402
    INSTRUCTIONS,
    MIN_CONFIDENCE,
    MIN_MARGIN,
    NONE_DESCRIPTION,
    ROUTER_MODEL,
    ROUTER_TIMEOUT_S,
    SkillRouter,
    is_compound,
)
from household.skill_router import never_drop  # noqa: E402
from household.skill_spec import NONE_OPTION, Skill, SkillRegistry  # noqa: E402
from onmysayso_providers.opencode_go import (  # noqa: E402
    GO_BASE,
    USER_AGENT,
    BillingSourceError,
    MissingKey,
    OpenCodeGo,
    OpenCodeGoError,
    build_choice,
    build_systemone,
    parse_choice_answer,
    parse_noul_answers,
    parse_usage,
)
from onmysayso_tools.builtin_routes import load_builtin_routes  # noqa: E402
from onmysayso_voice.transport.reply_budget import is_continue  # noqa: E402
from onmysayso_voice.transport.wake_gate import is_closer  # noqa: E402

from evals.addressed.report import (  # noqa: E402
    DEFAULT_FOLLOWUP_THRESHOLD,
    DEFAULT_WAKE_THRESHOLD,
    UNINTENTIONAL_OPTION,
    format_report,
    latest_per_case,
    load_results,
    summarize,
)

DEFAULT_CASES = Path(__file__).with_name("cases.jsonl")
DEFAULT_OUT = REPO_ROOT / "results" / "addressed" / "runs.jsonl"
ARMS: tuple[str, ...] = ("A", "B", "C", "C2", "C3")  # C3: C, told what A is told (source, previous reply)
VALID_CATEGORIES: frozenset[str] = frozenset({
    "skill_request", "chat_request", "followup",
    "tv_radio", "family_chatter", "near_wake", "fragment", "to_other_person",
})

# Integrated arms extend the core's real ``INSTRUCTIONS`` and keep ``NONE_DESCRIPTION`` verbatim.
INSTRUCTIONS_INTEGRATED = (
    f"{INSTRUCTIONS} If the utterance was not addressed to the household voice assistant "
    f"(accidental wake), choose '{UNINTENTIONAL_OPTION}'."
)
UNINTENTIONAL_DESC_C = (
    "Speech not addressed to the household voice assistant (background chatter, TV, radio, "
    "fragments, or talk to another person). Ignore without replying."
)
UNINTENTIONAL_DESC_C2 = (
    "Accidental wake: the speaker is not talking to the assistant at all (overheard TV or radio, "
    "talking to someone else in the room, mentioning the wake word in conversation, or an "
    "incomplete fragment). Do not answer."
)

def _tell_context(router: Any, case: Any, asked: bool) -> None:
    """Add to the integrated call the same context the separate "addressed" call is given."""
    extra = {"source": "followup" if case.previous_reply else "wake"}
    if case.previous_reply:
        extra["previous_reply"] = case.previous_reply[:300]
    send = router._call_with_timeout

    def told(state: str, instructions: str, *args: Any, **kwargs: Any) -> Any:
        return send(json.dumps({**json.loads(state), **extra}, ensure_ascii=False), instructions, *args, **kwargs)

    router._call_with_timeout = told


_BILLING_RE = re.compile(
    r"\b(?:402|payment required|insufficient[_ ](?:balance|credits?|funds)|billing|quota exceeded)\b",
    re.IGNORECASE,
)


def _is_billing_error(exc: BaseException) -> bool:
    if isinstance(exc, BillingSourceError):
        return True
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 402:
        return True
    return bool(_BILLING_RE.search(str(exc)))


@dataclass(frozen=True)
class Case:
    case_id: str
    text: str
    source: str
    previous_reply: str | None
    addressed: bool
    expected_route: str
    category: str
    hard: bool
    split: str
    private: bool = False
    profile: str = "adult"
    style: str = "normal"


def load_cases(path: Path, *, private: bool = False) -> list[Case]:
    """Load and validate a labelled JSONL case file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out: list[Case] = []
    seen_ids: set[str] = set()
    for i, row in enumerate(rows, start=1):
        raw_id = str(row.get("id", f"row-{i}"))
        if raw_id in seen_ids:
            raise ValueError(f"duplicate case id {raw_id!r} in {path}")
        seen_ids.add(raw_id)
        src = row.get("source")
        if src not in ("wake", "followup"):
            raise ValueError(f"case {raw_id!r}: source must be 'wake' or 'followup'")
        if not isinstance(row.get("addressed"), bool):
            raise ValueError(f"case {raw_id!r}: addressed must be bool")
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"case {raw_id!r}: text must be a non-empty string")
        prev = row.get("previous_reply")
        if prev is not None and not isinstance(prev, str):
            raise ValueError(f"case {raw_id!r}: previous_reply must be string or null")
        expected = str(row.get("expected_route", UNINTENTIONAL_OPTION if not row["addressed"] else NONE_OPTION))
        if not row["addressed"] and expected != UNINTENTIONAL_OPTION:
            raise ValueError(f"case {raw_id!r}: unintended case must have expected_route='unintentional'")
        if row["addressed"] and expected == UNINTENTIONAL_OPTION:
            raise ValueError(f"case {raw_id!r}: addressed case cannot have expected_route='unintentional'")
        category = str(row.get("category", "private" if private else ""))
        if not private and category not in VALID_CATEGORIES:
            raise ValueError(f"case {raw_id!r}: unknown category {category!r}")
        split = str(row.get("split", "holdout"))
        if split not in ("tune", "holdout"):
            raise ValueError(f"case {raw_id!r}: split must be 'tune' or 'holdout'")
        profile = str(row.get("profile", "adult"))
        if profile not in ("adult", "child", "guest", "household", "teen"):
            raise ValueError(f"case {raw_id!r}: unknown profile {profile!r}")
        # Private cases never keep raw case IDs in output records.
        cid = f"priv-{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:12]}" if private else raw_id
        out.append(Case(
            case_id=cid,
            text=text,
            source=src,
            previous_reply=prev,
            addressed=row["addressed"],
            expected_route=expected,
            category=category,
            hard=bool(row.get("hard", False)),
            split=split,
            private=private,
            profile=profile,
            style=str(row.get("style", "normal")),
        ))
    return out


def is_exempt_from_drop(text: str, previous_reply: str | None) -> tuple[bool, bool]:
    """Match ``core-py/household/brain.py``'s exact drop-exemption logic. Returns ``(exempt, asked)``."""
    asked = previous_reply is not None and previous_reply.rstrip().endswith("?")
    exempt = (
        never_drop(text)
        or is_stop(text)
        or is_closer(text)
        or (asked and (read_answer(text) is not None or is_continue(text)))
    )
    return exempt, asked


def build_registry(target_picker: str = "model") -> SkillRegistry:
    """Build the core's real built-in skill registry (timers + lights)."""
    return SkillRegistry(load_builtin_routes(("timers", "lights"), target_picker=target_picker))


def _read_env_key(env_name: str, *, fallback_names: tuple[str, ...] = ()) -> str | None:
    """Read an API key strictly by environment variable name without ever logging its value."""
    for name in (env_name, *fallback_names):
        if name and (val := os.environ.get(name)):
            return val
    return None


def _open_direct(req: urllib.request.Request, *, timeout: float) -> Any:
    """Open ``req`` without any proxy: a local model is on this network, and a system proxy would take the words off it."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


class LocalSystemOneClient:
    """Local HTTP client speaking the ``/systemone`` JSON contract without requiring Go billing metadata."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = ROUTER_TIMEOUT_S) -> None:
        base = url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError("--local-url must be an http(s) URL")
        self.base = base
        self.api_key = api_key
        self.timeout = timeout

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        endpoint = self.base if self.base.endswith("/systemone") else f"{self.base}/systemone"
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with _open_direct(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:200]
            if exc.code == 402 or _BILLING_RE.search(detail):
                raise BillingSourceError(f"local endpoint payment/billing refusal (HTTP {exc.code})") from exc
            raise OpenCodeGoError(f"POST /systemone HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OSError(f"local endpoint unreachable: {type(exc.reason).__name__}") from exc
        usage = parse_usage(data)
        if usage.cost_usd > 0:
            raise BillingSourceError(f"unexpected metered cost {usage.cost_usd} from local endpoint")
        return data

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        t0 = time.perf_counter()
        data = self._post(build_systemone(model, state, questions))
        ms = (time.perf_counter() - t0) * 1000
        return parse_noul_answers(data, list(questions)), parse_usage(data), ms

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        t0 = time.perf_counter()
        data = self._post(build_choice(model, state, instructions, options))
        ms = (time.perf_counter() - t0) * 1000
        return parse_choice_answer(data, list(options)), parse_usage(data), ms


def make_backend(
    backend: str,
    *,
    model: str | None,
    local_url: str | None = None,
    api_key_env: str | None = None,
    timeout: float = ROUTER_TIMEOUT_S,
) -> tuple[Any, str]:
    """Create the underlying client and resolved model name using env-var key names only."""
    if backend == "hosted":
        resolved_model = model or ROUTER_MODEL
        env_name = api_key_env or "OPENCODE_GO_API_KEY"
        fallbacks = () if api_key_env else ("OPENCODE_API_KEY",)
        key = _read_env_key(env_name, fallback_names=fallbacks)
        if not key:
            names = env_name if not fallbacks else f"{env_name} / {fallbacks[0]}"
            raise MissingKey(f"API key environment variable not set: {names}")
        return OpenCodeGo(key=key, base=GO_BASE, timeout=timeout, retries=0), resolved_model
    if backend == "local":
        if not local_url or not model:
            raise ValueError("--backend local requires --local-url and --model (or --local-model)")
        key = _read_env_key(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise MissingKey(f"API key environment variable not set: {api_key_env}")
        return LocalSystemOneClient(local_url, api_key=key, timeout=timeout), model
    raise ValueError(f"unknown backend {backend!r}; expected 'hosted' or 'local'")


class _RecordingClient:
    """Wraps a real/fake backend for ``SkillRouter``: overrides model, captures raw scores/timings, and escalates billing errors."""

    def __init__(self, inner: Any, model: str) -> None:
        self.inner = inner
        self.model = model
        self.binary_noul = bool(getattr(inner, "binary_noul", False))
        self._local = threading.local()
        self._lock = threading.Lock()
        self._billing_error: BillingSourceError | None = None
        self.last_choose_scores: dict[str, float] | None = None
        self.last_choose_ms: float | None = None
        self.last_choose_error: str | None = None
        self.last_addr_ms: float | None = None
        self.last_addr_error: str | None = None
        self.choose_calls = 0
        self.addr_calls = 0
        self._bg_events: dict[str, threading.Event] = {}

    def reset_counts(self) -> None:
        with self._lock:
            self.last_choose_scores = None
            self.last_choose_ms = None
            self.last_choose_error = None
            self.last_addr_ms = None
            self.last_addr_error = None
            self.choose_calls = 0
            self.addr_calls = 0
            self._bg_events = {"choose": threading.Event(), "addr": threading.Event()}

    def wait_choose(self, timeout_s: float) -> None:
        with self._lock:
            ev = self._bg_events.get("choose")
        if ev is not None:
            ev.wait(timeout_s)

    def _record_billing(self, exc: BaseException) -> BillingSourceError:
        err = exc if isinstance(exc, BillingSourceError) else BillingSourceError(str(exc))
        with self._lock:
            self._billing_error = err
        return err

    def check_billing_error(self) -> None:
        with self._lock:
            err = self._billing_error
        if err is not None:
            raise err

    def systemone(self, _model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        with self._lock:
            self.addr_calls += 1
            ev = self._bg_events.get("addr")
        t0 = time.perf_counter()
        try:
            ans, usage, ms = self.inner.systemone(self.model, state, questions)
            wall_ms = (time.perf_counter() - t0) * 1000
            with self._lock:
                self.last_addr_ms = float(ms) if isinstance(ms, (int, float)) else wall_ms
            return ans, usage, ms
        except BaseException as exc:
            wall_ms = (time.perf_counter() - t0) * 1000
            with self._lock:
                self.last_addr_ms = wall_ms
                self.last_addr_error = type(exc).__name__
            if _is_billing_error(exc):
                raise self._record_billing(exc) from exc
            raise
        finally:
            if ev is not None:
                ev.set()

    def choose(self, _model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        with self._lock:
            self.choose_calls += 1
            ev = self._bg_events.get("choose")
        t0 = time.perf_counter()
        try:
            scores, usage, ms = self.inner.choose(self.model, state, instructions, options)
            wall_ms = (time.perf_counter() - t0) * 1000
            with self._lock:
                self.last_choose_scores = dict(scores) if isinstance(scores, dict) else None
                self.last_choose_ms = float(ms) if isinstance(ms, (int, float)) else wall_ms
            return scores, usage, ms
        except BaseException as exc:
            wall_ms = (time.perf_counter() - t0) * 1000
            with self._lock:
                self.last_choose_ms = wall_ms
                self.last_choose_error = type(exc).__name__
            if _is_billing_error(exc):
                raise self._record_billing(exc) from exc
            raise
        finally:
            if ev is not None:
                ev.set()


def _base_record(case: Case, *, model: str, arm: str, exempt: bool, asked: bool, compound: bool,
                 wake_threshold: float, followup_threshold: float) -> dict[str, Any]:
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "arm": arm,
        "case_id": case.case_id,
        "private": case.private,
        "source": case.source,
        "category": case.category,
        "hard": case.hard,
        "split": case.split,
        "addressed": case.addressed,
        "expected_route": case.expected_route,
        "exempt": exempt,
        "asked": asked,
        "is_compound": compound,
        "run_wake_threshold": wake_threshold,
        "run_followup_threshold": followup_threshold,
    }


def _route_with_router(
    router: SkillRouter,
    adapter: _RecordingClient,
    case: Case,
    permitted: Sequence[Skill],
    decision: Any,
    *,
    cancel: CancelHandle | None = None,
) -> tuple[Skill | None, float, bool]:
    t0 = time.perf_counter()
    chosen = router.choose(case.text, permitted, decision=decision, cancel=cancel)
    wall_ms = (time.perf_counter() - t0) * 1000
    adapter.check_billing_error()
    route_err = (not is_compound(case.text) and permitted and chosen is None and adapter.last_choose_scores is None
                 and (cancel is None or not cancel.is_set()))
    return chosen, wall_ms, bool(route_err)


def run_case_arm(
    case: Case,
    *,
    arm: str,
    client: Any,
    model: str,
    registry: SkillRegistry,
    wake_threshold: float = DEFAULT_WAKE_THRESHOLD,
    followup_threshold: float = DEFAULT_FOLLOWUP_THRESHOLD,
    timeout_s: float = ROUTER_TIMEOUT_S,
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
    counterfactual_route: bool = True,
) -> dict[str, Any]:
    """Run one ``(case, arm)`` through the core's real ``SkillRouter`` and return its JSONL record."""
    decision = decide_turn(ceiling=case.profile, user="User" if case.profile in ("adult", "teen", "child") else None,
                           mode="normal", guest_hint=False)
    permitted = permitted_skills(registry, decision=decision)
    exempt, asked = is_exempt_from_drop(case.text, case.previous_reply)
    compound = is_compound(case.text)
    thresh = followup_threshold if (case.source == "followup" and not asked) else wake_threshold
    adapter = _RecordingClient(client, model)
    # Disable cross-case backoff inside the experiment so one timeout never skips subsequent cases.
    router = SkillRouter(
        adapter,
        min_confidence=min_confidence,
        min_margin=min_margin,
        timeout_s=timeout_s,
        backoff_after=10**9,
    )
    rec = _base_record(
        case, model=model, arm=arm, exempt=exempt, asked=asked, compound=compound,
        wake_threshold=wake_threshold, followup_threshold=followup_threshold,
    )

    if arm == "C3":
        _tell_context(router, case, asked)
    if arm in ("C", "C2", "C3"):
        adapter.reset_counts()
        if exempt and compound:
            rec.update({
                "unintentional_prob": None,
                "choice_scores": None,
                "route_choice": NONE_OPTION,
                "error": None,
                "calls": 0,
                "measured_ms": 0.0,
                "route_ms": 0.0,
            })
            return rec
        options = {skill.name: skill.choice_text() for skill in permitted}
        options[UNINTENTIONAL_OPTION] = UNINTENTIONAL_DESC_C if arm != "C2" else UNINTENTIONAL_DESC_C2
        t0 = time.perf_counter()
        picked = router.choose_option(
            case.text,
            options,
            instructions=INSTRUCTIONS_INTEGRATED,
            none_description=NONE_DESCRIPTION,
            decision=decision,
        )
        measured_ms = (time.perf_counter() - t0) * 1000
        adapter.check_billing_error()
        if router.disabled:
            raise BillingSourceError("router disabled after billing refusal")
        scores = adapter.last_choose_scores
        err = adapter.last_choose_error
        if scores is None and err is None:
            err = "TimeoutOrInvalid"
        elif isinstance(scores, dict):
            expected_keys = set(options) | {NONE_OPTION}
            if set(scores) != expected_keys or not all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
                and 0.0 <= float(v) <= 1.0
                for v in scores.values()
            ):
                scores = None
                err = err or "InvalidScores"
        unint_prob = float(scores[UNINTENTIONAL_OPTION]) if isinstance(scores, dict) and UNINTENTIONAL_OPTION in scores else None
        route_choice = NONE_OPTION if (compound or picked is None or picked == UNINTENTIONAL_OPTION) else picked
        rec.update({
            "unintentional_prob": unint_prob,
            "choice_scores": scores,
            "route_choice": route_choice,
            "error": err,
            "calls": adapter.choose_calls,
            "measured_ms": round(measured_ms, 3),
            "route_ms": round(measured_ms, 3),
        })
        return rec

    if arm == "A":
        adapter.reset_counts()
        if exempt:
            chosen, route_ms, route_err = _route_with_router(router, adapter, case, permitted, decision)
            if router.disabled:
                raise BillingSourceError("router disabled after billing refusal")
            rec.update({
                "addr_prob": None,
                "addr_error": None,
                "addr_ms": 0.0,
                "addr_calls": 0,
                "route_choice": chosen.name if chosen is not None else NONE_OPTION,
                "route_scores": adapter.last_choose_scores,
                "route_error": adapter.last_choose_error or ("TimeoutOrInvalid" if route_err else None),
                "route_ms": round(route_ms, 3),
                "route_calls": adapter.choose_calls,
                "route_skipped": False,
                "measured_ms": round(route_ms, 3),
            })
            return rec
        t0 = time.perf_counter()
        addr_t0 = time.perf_counter()
        prob = router.addressed(case.text, turn_source=case.source, previous_reply=case.previous_reply, decision=decision)
        addr_ms = (time.perf_counter() - addr_t0) * 1000
        adapter.check_billing_error()
        if router.disabled:
            raise BillingSourceError("router disabled after billing refusal")
        addr_err = None if prob is not None else (adapter.last_addr_error or "TimeoutOrInvalid")
        ignored_now = prob is not None and prob < thresh
        if ignored_now:
            measured_ms = (time.perf_counter() - t0) * 1000
            cf_scores: dict[str, float] | None = None
            cf_choice = NONE_OPTION
            cf_err: str | None = None
            cf_ms = 0.0
            cf_calls = 0
            if counterfactual_route and not compound and permitted:
                cf_adapter = _RecordingClient(client, model)
                cf_adapter.reset_counts()
                cf_router = SkillRouter(cf_adapter, min_confidence=min_confidence, min_margin=min_margin,
                                        timeout_s=timeout_s, backoff_after=10**9)
                chosen, cf_ms, route_err = _route_with_router(cf_router, cf_adapter, case, permitted, decision)
                if cf_router.disabled:
                    raise BillingSourceError("router disabled after billing refusal")
                cf_scores = cf_adapter.last_choose_scores
                cf_choice = chosen.name if chosen is not None else NONE_OPTION
                cf_err = cf_adapter.last_choose_error or ("TimeoutOrInvalid" if route_err else None)
                cf_calls = cf_adapter.choose_calls
            rec.update({
                "addr_prob": prob,
                "addr_error": addr_err,
                "addr_ms": round(addr_ms, 3),
                "addr_calls": adapter.addr_calls,
                "route_choice": cf_choice,
                "route_scores": cf_scores,
                "route_error": cf_err,
                "route_ms": round(cf_ms, 3),
                "route_calls": cf_calls,
                "route_skipped": not counterfactual_route,
                "measured_ms": round(measured_ms, 3),
            })
            return rec
        chosen, route_ms, route_err = _route_with_router(router, adapter, case, permitted, decision)
        measured_ms = (time.perf_counter() - t0) * 1000
        if router.disabled:
            raise BillingSourceError("router disabled after billing refusal")
        rec.update({
            "addr_prob": prob,
            "addr_error": addr_err,
            "addr_ms": round(addr_ms, 3),
            "addr_calls": adapter.addr_calls,
            "route_choice": chosen.name if chosen is not None else NONE_OPTION,
            "route_scores": adapter.last_choose_scores,
            "route_error": adapter.last_choose_error or ("TimeoutOrInvalid" if route_err else None),
            "route_ms": round(route_ms, 3),
            "route_calls": adapter.choose_calls,
            "route_skipped": False,
            "measured_ms": round(measured_ms, 3),
        })
        return rec

    if arm == "B":
        adapter.reset_counts()
        if exempt:
            chosen, route_ms, route_err = _route_with_router(router, adapter, case, permitted, decision)
            if router.disabled:
                raise BillingSourceError("router disabled after billing refusal")
            rec.update({
                "addr_prob": None,
                "addr_error": None,
                "addr_ms": 0.0,
                "addr_calls": 0,
                "route_choice": chosen.name if chosen is not None else NONE_OPTION,
                "route_scores": adapter.last_choose_scores,
                "route_error": adapter.last_choose_error or ("TimeoutOrInvalid" if route_err else None),
                "route_ms": round(route_ms, 3),
                "route_calls": adapter.choose_calls,
                "route_skipped": False,
                "route_cancelled": False,
                "measured_ms": round(route_ms, 3),
            })
            return rec

        cancel = CancelHandle()
        t0 = time.perf_counter()
        addr_box: dict[str, Any] = {}
        route_box: dict[str, Any] = {}

        def _do_addr() -> None:
            at0 = time.perf_counter()
            p = router.addressed(case.text, turn_source=case.source, previous_reply=case.previous_reply, decision=decision)
            addr_box["prob"] = p
            addr_box["ms"] = (time.perf_counter() - at0) * 1000
            if p is not None and p < thresh:
                # Core cancels/discards the in-flight route as soon as addressed says ignore.
                cancel.abort()

        def _do_route() -> None:
            rt0 = time.perf_counter()
            route_box["skill"] = router.choose(case.text, permitted, decision=decision, cancel=cancel)
            route_box["ms"] = (time.perf_counter() - rt0) * 1000

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_addr = pool.submit(_do_addr)
            f_route = pool.submit(_do_route)
            f_addr.result()
            f_route.result()
        measured_ms = (time.perf_counter() - t0) * 1000
        adapter.check_billing_error()
        if router.disabled:
            raise BillingSourceError("router disabled after billing refusal")

        prob = addr_box.get("prob")
        addr_ms = float(addr_box.get("ms", 0.0))
        addr_err = None if prob is not None else (adapter.last_addr_error or "TimeoutOrInvalid")
        cancelled = cancel.is_set()
        if cancelled and counterfactual_route and not compound and permitted:
            # Wait off-clock for the underlying call to finish so threshold sweeps see its real scores (0 extra API calls).
            adapter.wait_choose(timeout_s + 0.5)
            adapter.check_billing_error()
        route_ms = float(adapter.last_choose_ms if (cancelled and adapter.last_choose_ms is not None) else route_box.get("ms", 0.0))
        chosen = route_box.get("skill")
        route_err = (not compound and permitted and adapter.last_choose_scores is None
                     and (not cancelled or (counterfactual_route and adapter.last_choose_error is not None)))
        rec.update({
            "addr_prob": prob,
            "addr_error": addr_err,
            "addr_ms": round(addr_ms, 3),
            "addr_calls": adapter.addr_calls,
            "route_choice": chosen.name if chosen is not None else NONE_OPTION,
            "route_scores": adapter.last_choose_scores,
            "route_error": adapter.last_choose_error or ("TimeoutOrInvalid" if route_err else None),
            "route_ms": round(route_ms, 3),
            "route_calls": adapter.choose_calls,
            "route_skipped": False,
            "route_cancelled": cancelled,
            "measured_ms": round(measured_ms, 3),
        })
        return rec

    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


def _completed_success_keys(path: Path) -> set[tuple[bool, str, str, str]]:
    done: set[tuple[bool, str, str, str]] = set()
    for row in latest_per_case(load_results(path)):
        has_err = bool(row.get("error") or row.get("addr_error") or row.get("route_error"))
        if not has_err:
            done.add((bool(row.get("private", False)), str(row["model"]), str(row["arm"]), str(row["case_id"])))
    return done


def run_experiment(
    cases: Sequence[Case],
    *,
    arms: Sequence[str],
    client: Any,
    model: str,
    out_path: Path,
    private_out_path: Path | None = None,
    wake_threshold: float = DEFAULT_WAKE_THRESHOLD,
    followup_threshold: float = DEFAULT_FOLLOWUP_THRESHOLD,
    timeout_s: float = ROUTER_TIMEOUT_S,
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
    resume: bool = False,
    counterfactual_route: bool = True,
) -> list[dict[str, Any]]:
    """Run all ``(arm, case)`` pairs, appending each JSONL line immediately. Stops on billing refusal."""
    registry = build_registry()
    done_pub = _completed_success_keys(out_path) if resume else set()
    done_priv = _completed_success_keys(private_out_path) if (resume and private_out_path is not None) else done_pub
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if private_out_path is not None:
        private_out_path.parent.mkdir(parents=True, exist_ok=True)

    written: list[dict[str, Any]] = []
    pub_fh = out_path.open("a", encoding="utf-8")
    priv_fh = private_out_path.open("a", encoding="utf-8") if private_out_path is not None else pub_fh
    try:
        for arm in arms:
            if arm not in ARMS:
                raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
            for case in cases:
                key = (case.private, model, arm, case.case_id)
                done = done_priv if case.private else done_pub
                if key in done:
                    continue
                rec = run_case_arm(
                    case,
                    arm=arm,
                    client=client,
                    model=model,
                    registry=registry,
                    wake_threshold=wake_threshold,
                    followup_threshold=followup_threshold,
                    timeout_s=timeout_s,
                    min_confidence=min_confidence,
                    min_margin=min_margin,
                    counterfactual_route=counterfactual_route,
                )
                fh = priv_fh if case.private else pub_fh
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                fh.flush()
                written.append(rec)
    finally:
        if priv_fh is not pub_fh:
            priv_fh.close()
        pub_fh.close()
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run false-wake routing experiment through the core SkillRouter.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--private-cases", type=Path, default=None, help="Extra uncommitted private cases file (aggregates only)")
    parser.add_argument("--private-out", type=Path, default=None, help="Optional separate JSONL output for private cases")
    parser.add_argument("--allow-private-hosted", action="store_true", help="Explicitly allow sending --private-cases to a hosted backend")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arms", default=",".join(ARMS), help="Comma-separated arms: A,B,C,C2,C3")
    parser.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    parser.add_argument("--model", default=None, help="Decision model name (default: gemini-decision-2 for hosted)")
    parser.add_argument("--local-url", default=os.environ.get("LOCAL_SYSTEMONE_URL"))
    parser.add_argument("--local-model", default=os.environ.get("LOCAL_SYSTEMONE_MODEL"))
    parser.add_argument("--api-key-env", default=None, help="Environment variable NAME holding the API key")
    parser.add_argument("--wake-threshold", type=float, default=DEFAULT_WAKE_THRESHOLD)
    parser.add_argument("--followup-threshold", type=float, default=DEFAULT_FOLLOWUP_THRESHOLD)
    parser.add_argument("--timeout", type=float, default=ROUTER_TIMEOUT_S)
    parser.add_argument("--resume", action="store_true", help="Skip (model, arm, case) whose latest record succeeded")
    parser.add_argument("--no-counterfactual-route", action="store_true", help="Skip counterfactual route calls on ignored Arm A/B turns")
    parser.add_argument("--max-tune-real-ignored-rate", type=float, default=0.0)
    args = parser.parse_args(argv)

    # "local" is only a label: the address it names must be one on this network, or private words would leave it.
    remote = args.backend == "hosted" or not is_local_url(args.local_url or "")
    if args.private_cases is not None and remote and not args.allow_private_hosted:
        print("Refusing to send --private-cases to hosted backend without --allow-private-hosted (use --backend local).", file=sys.stderr)
        return 2

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    model_arg = args.model or (args.local_model if args.backend == "local" else None)
    cases = load_cases(args.cases, private=False)
    if args.private_cases is not None:
        cases.extend(load_cases(args.private_cases, private=True))

    client, model = make_backend(
        args.backend,
        model=model_arg,
        local_url=args.local_url,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
    )
    try:
        run_experiment(
            cases,
            arms=arms,
            client=client,
            model=model,
            out_path=args.out,
            private_out_path=args.private_out,
            wake_threshold=args.wake_threshold,
            followup_threshold=args.followup_threshold,
            timeout_s=args.timeout,
            resume=args.resume,
            counterfactual_route=not args.no_counterfactual_route,
        )
    except BillingSourceError as exc:
        print(f"STOPPED on billing/payment refusal: {exc}", file=sys.stderr)
        return 3

    all_rows = load_results(args.out)
    if args.private_out is not None:
        all_rows.extend(load_results(args.private_out))
    summary = summarize(
        all_rows,
        wake_threshold=args.wake_threshold,
        followup_threshold=args.followup_threshold,
        max_tune_real_ignored_rate=args.max_tune_real_ignored_rate,
    )
    print(format_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
