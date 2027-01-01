"""Record missing and stale decision-model answers in place for the offline CI skill-router gate."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.router_gate.common import (
    DEFAULT_BASELINE, DEFAULT_OWN_CASES, DEFAULT_RECORDING, LICENCE_NOTE, MAX_RECORDING_BYTES,
    ScriptedDecisionClient, build_registry, default_decision, expected_request_hash,
    gold_skill_for_intent, request_hash, route_turn, served_massive_intents,
)
from evals.router_gate.replay import load_recording, replay_recording
import household.skill_router as _skill_router
from household.skill_router import ROUTER_TIMEOUT_S, SkillRouter
from household.skill_spec import SkillRegistry
from onmysayso_providers.opencode_go import (
    GO_BASE, USER_AGENT, BillingSourceError, MissingKey, OpenCodeGo, OpenCodeGoError,
    build_choice, parse_choice_answer, parse_usage,
)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def load_own_cases(path: Path) -> list[dict[str, Any]]:
    """Load hand-written household cases (fields: id, text, expected)."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        cid, text, expected = str(row["id"]).strip(), str(row["text"]).strip(), str(row["expected"]).strip()
        if not cid or not text or not expected:
            raise ValueError(f"{path}:{lineno}: id, text, and expected must be non-empty")
        if cid in seen:
            raise ValueError(f"{path}:{lineno}: duplicate case id {cid!r}")
        seen.add(cid)
        out.append({"id": cid, "source": "own", "intent": None, "text": text, "expected": expected})
    return out


def sample_massive(
    massive_path: Path, *, seed: int = 42, per_served_intent: int = 25,
    target_total: int = 500, own_count: int = 0, split: str = "test",
) -> list[dict[str, Any]]:
    """Deterministically sample MASSIVE utterances: up to ``per_served_intent`` per served intent, rest as ``'none'``."""
    if per_served_intent < 1 or target_total < 1:
        raise ValueError("per_served_intent and target_total must be >= 1")
    by_intent: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_utt: dict[str, set[str]] = defaultdict(set)
    with massive_path.open(encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if split != "all" and row.get("partition") not in (None, split):
                continue
            intent, utt = str(row.get("intent") or "").strip(), str(row.get("utt") or "").strip()
            if not intent or not utt or (key := _norm(utt)) in seen_utt[intent]:
                continue
            seen_utt[intent].add(key)
            by_intent[intent].append((str(row.get("id") or f"{len(by_intent[intent]) + 1}"), utt))

    rng, served = random.Random(seed), set(served_massive_intents())
    chosen: list[dict[str, Any]] = []
    for intent in sorted(served):
        pool = sorted(by_intent.get(intent, ()))
        rng.shuffle(pool)
        for rec_id, utt in pool[:per_served_intent]:
            chosen.append({"id": f"massive-{intent}-{rec_id}", "source": "massive", "intent": intent, "text": utt, "expected": gold_skill_for_intent(intent, utt)})

    none_needed = max(0, max(0, target_total - own_count) - len(chosen))
    if none_needed > 0:
        none_intents = sorted(i for i in by_intent if i not in served)
        pools = {i: sorted(by_intent[i]) for i in none_intents}
        for pool in pools.values():
            rng.shuffle(pool)
        rng.shuffle(none_intents)
        idx = added = 0
        while added < none_needed and none_intents:
            next_round: list[str] = []
            for intent in none_intents:
                if added >= none_needed:
                    break
                if idx < len(pools[intent]):
                    rec_id, utt = pools[intent][idx]
                    chosen.append({"id": f"massive-{intent}-{rec_id}", "source": "massive", "intent": intent, "text": utt, "expected": gold_skill_for_intent(intent, utt)})
                    added += 1
                    if idx + 1 < len(pools[intent]):
                        next_round.append(intent)
            none_intents = next_round
            idx += 1
    return chosen


class _LocalSystemOneClient:
    """Minimal local /systemone client (no proxy, no Go billing metadata required)."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = ROUTER_TIMEOUT_S) -> None:
        base = url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError("--local-url must be an http(s) URL")
        self.base, self.api_key, self.timeout = base, api_key, timeout

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        endpoint = self.base if self.base.endswith("/systemone") else f"{self.base}/systemone"
        req = urllib.request.Request(endpoint, data=json.dumps(build_choice(model, state, instructions, options)).encode("utf-8"), headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 402:
                raise BillingSourceError("local endpoint HTTP 402") from exc
            raise OpenCodeGoError(f"POST /systemone HTTP {exc.code}") from exc
        usage = parse_usage(data)
        if usage.cost_usd > 0:
            raise BillingSourceError(f"unexpected metered cost {usage.cost_usd}")
        return parse_choice_answer(data, list(options)), usage, 0.0


def make_client(
    backend: str, *, model: str | None = None, local_url: str | None = None,
    api_key_env: str | None = None, timeout: float = ROUTER_TIMEOUT_S,
) -> tuple[Any, str, bool]:
    """Return ``(client, resolved_model, is_synthetic)``."""
    resolved = model or _skill_router.ROUTER_MODEL
    if backend == "scripted":
        return ScriptedDecisionClient(), resolved, True
    if backend == "hosted":
        env_name = api_key_env or "OPENCODE_GO_API_KEY"
        key = os.environ.get(env_name) or (None if api_key_env else os.environ.get("OPENCODE_API_KEY"))
        if not key:
            raise MissingKey(f"API key environment variable not set: {env_name}")
        return OpenCodeGo(key=key, base=GO_BASE, timeout=timeout, retries=2), resolved, False
    if backend == "local":
        if not local_url or not model:
            raise ValueError("--backend local requires --local-url and --model")
        key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise MissingKey(f"API key environment variable not set: {api_key_env}")
        return _LocalSystemOneClient(local_url, api_key=key, timeout=timeout), model, False
    raise ValueError(f"unknown backend {backend!r}; expected hosted, local, or scripted")


class _RequestClient:
    """Captures exact per-row request hashes; when ``inner`` is None, dry-runs without calling a model."""

    def __init__(self, model: str, inner: Any = None) -> None:
        self.model, self.inner = model, inner
        self.called = False
        self.last_hash: str | None = None
        self.last_probs: dict[str, float] | None = None
        self.billing_error: BillingSourceError | None = None
        self.call_error: str | None = None

    def choose(self, _model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], Any, float]:
        self.called = True
        self.last_hash = request_hash(self.model, state, instructions, options)
        if self.inner is None:
            return {k: 0.0 for k in options}, None, 0.0
        try:
            probs, usage, ms = self.inner.choose(self.model, state, instructions, options)
        except BillingSourceError as exc:
            self.billing_error = exc
            raise
        except (OpenCodeGoError, TimeoutError, OSError, ValueError, TypeError, KeyError) as exc:
            self.call_error = f"{type(exc).__name__}: {exc}"
            raise
        self.last_probs = {k: round(float(v), 4) for k, v in probs.items()}
        return probs, usage, ms


def _is_fresh(prev: Mapping[str, Any] | None, *, model: str, req_hash: str, called: bool) -> bool:
    if prev is None or prev.get("model") != model or prev.get("request_hash") != req_hash or bool(prev.get("called_model")) != called:
        return False
    return (not called) or isinstance(prev.get("probs"), Mapping)


def _write_recording(out_path: Path, meta: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, max_bytes: int) -> int:
    lines = [json.dumps(meta, ensure_ascii=False, separators=(",", ":"))]
    lines.extend(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if len(payload) > max_bytes:
        raise ValueError(f"{out_path} is {len(payload)} bytes, exceeding the {max_bytes}-byte limit")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file() and out_path.read_bytes() == payload:
        return len(payload)
    tmp = out_path.with_suffix(".jsonl.tmp")
    tmp.write_bytes(payload)
    tmp.replace(out_path)
    return len(payload)


def record_cases(
    cases: Sequence[Mapping[str, Any]], *, client: Any, model: str, out_path: Path,
    registry: SkillRegistry | None = None, seed: int = 42, split: str = "test",
    synthetic: bool = False, today: str | None = None, force: bool = False,
    max_bytes: int = MAX_RECORDING_BYTES, timeout_s: float = ROUTER_TIMEOUT_S,
) -> tuple[int, int]:
    """Record missing and stale cases in place into ``out_path``. Returns ``(written, skipped)``."""
    reg, dec, date_str = (registry if registry is not None else build_registry()), default_decision(), (today or dt.date.today().isoformat())
    prev_meta: dict[str, Any] = {}
    existing: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        prev_meta, prev_rows = load_recording(out_path)
        existing = {str(r["id"]): r for r in prev_rows}

    order = [str(c["id"]) for c in cases]
    by_id: dict[str, dict[str, Any]] = {cid: existing[cid] for cid in order if cid in existing and not force}
    meta: dict[str, Any] = {
        "_meta": True, "dataset": prev_meta.get("dataset", "MASSIVE en-US v1.1"), "licence": LICENCE_NOTE,
        "seed": prev_meta.get("seed", seed), "split": prev_meta.get("split", split),
        "model": model, "synthetic": synthetic, "recorded_at": prev_meta.get("recorded_at", date_str) if prev_meta else date_str,
    }
    written = skipped = 0
    dirty = False
    try:
        for case in cases:
            cid, text, expected = str(case["id"]), str(case["text"]), str(case["expected"])
            probe = _RequestClient(model)
            route_turn(text, router=SkillRouter(probe, timeout_s=timeout_s, backoff_after=10_000), registry=reg, decision=dec)
            probe_hash = probe.last_hash if probe.called and probe.last_hash else expected_request_hash(text, model=model, registry=reg, decision=dec)
            prev = None if force else existing.get(cid)
            if _is_fresh(prev, model=model, req_hash=probe_hash, called=probe.called):
                assert prev is not None
                updated = {**prev, "source": case.get("source", prev.get("source", "own")), "intent": case.get("intent"), "expected": expected}
                dirty = dirty or (updated != prev)
                by_id[cid] = updated
                skipped += 1
                continue

            cap: _RequestClient | None = None
            for _attempt in range(3):  # one slow answer in 400 must not end the recording
                cap = _RequestClient(model, client)
                route_turn(text, router=SkillRouter(cap, timeout_s=timeout_s, backoff_after=10_000), registry=reg, decision=dec)
                if cap.last_probs is not None or not cap.called or cap.billing_error is not None:
                    break
            assert cap is not None
            if cap.billing_error is not None:
                raise cap.billing_error
            if cap.call_error is not None:
                raise OpenCodeGoError(f"case {cid!r} failed: {cap.call_error}")
            if cap.called and cap.last_probs is None:
                raise OpenCodeGoError(f"case {cid!r} timed out or returned no probabilities")

            by_id[cid] = {
                "id": cid, "source": case.get("source", "own"), "intent": case.get("intent"),
                "text": text, "expected": expected, "model": model, "recorded_at": date_str,
                "request_hash": cap.last_hash if cap.called and cap.last_hash else probe_hash,
                "called_model": cap.called, "probs": cap.last_probs if cap.called else None,
            }
            meta["recorded_at"] = date_str
            written += 1
            dirty = True
            if written % 10 == 0:
                _write_recording(out_path, meta, [by_id[i] for i in order if i in by_id], max_bytes=max_bytes)
                dirty = False
    finally:
        if dirty and by_id:
            _write_recording(out_path, meta, [by_id[i] for i in order if i in by_id], max_bytes=max_bytes)
    _write_recording(out_path, meta, [by_id[i] for i in order if i in by_id], max_bytes=max_bytes)
    return written, skipped


def _load_target_cases(
    *, massive_path: Path | None, own_cases_path: Path | None, out_path: Path,
    seed: int, per_intent: int, total: int, split: str,
) -> list[dict[str, Any]]:
    own = load_own_cases(own_cases_path) if own_cases_path else []
    if massive_path is not None:
        return [*sample_massive(massive_path, seed=seed, per_served_intent=per_intent, target_total=total, own_count=len(own), split=split), *own]
    existing_cases: list[dict[str, Any]] = []
    if out_path.is_file():
        for r in load_recording(out_path)[1]:
            if own and r.get("source") == "own":
                continue
            existing_cases.append({"id": str(r["id"]), "source": str(r.get("source") or "own"), "intent": r.get("intent"), "text": str(r["text"]), "expected": str(r["expected"])})
    seen: set[str] = set()
    return [c for c in [*existing_cases, *own] if not (c["id"] in seen or seen.add(c["id"]))]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record missing and stale decision-model answers for evals/router_gate.")
    ap.add_argument("--massive", type=Path, default=None, help="Path to local MASSIVE en-US JSONL (CC BY 4.0).")
    ap.add_argument("--own-cases", type=Path, default=DEFAULT_OWN_CASES)
    ap.add_argument("--out", type=Path, default=DEFAULT_RECORDING)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-intent", type=int, default=25)
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--split", choices=("train", "dev", "test", "all"), default="test")
    ap.add_argument("--backend", choices=("hosted", "local", "scripted"), default="hosted")
    ap.add_argument("--model", default=None)
    ap.add_argument("--local-url", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--timeout", type=float, default=ROUTER_TIMEOUT_S)
    ap.add_argument("--force", action="store_true", help="Re-record all cases even when already fresh.")
    args = ap.parse_args(argv)

    cases = _load_target_cases(
        massive_path=args.massive, own_cases_path=args.own_cases, out_path=args.out,
        seed=args.seed, per_intent=args.per_intent, total=args.total, split=args.split,
    )
    if not cases:
        print("error: no cases to record (pass --massive PATH or provide --own-cases)", file=sys.stderr)
        return 2
    client, resolved_model, is_synthetic = make_client(
        args.backend, model=args.model, local_url=args.local_url, api_key_env=args.api_key_env, timeout=args.timeout,
    )
    try:
        written, skipped = record_cases(
            cases, client=client, model=resolved_model, out_path=args.out,
            seed=args.seed, split=args.split, synthetic=is_synthetic, force=args.force, timeout_s=args.timeout,
        )
    except BillingSourceError as exc:
        print(f"FATAL billing error: {exc}", file=sys.stderr)
        return 3

    summary = replay_recording(args.out)
    print(
        f"Recorded {written} updated ({skipped} fresh) -> {args.out} ({args.out.stat().st_size} bytes; "
        f"asked for a skill and got it={summary.skill_hits}/{summary.skill_n} ({summary.skill_hit_rate:.1%}), "
        f"a skill started that should not={summary.wrong_starts}/{summary.none_n})"
    )
    if summary.stale == 0 and (stale_file := args.out.with_name("stale_since.json")).is_file():
        stale_file.unlink()
    if not args.no_baseline and args.baseline is not None:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(summary.to_baseline_dict(licence=LICENCE_NOTE), indent=2) + "\n", encoding="utf-8")
        print(f"Updated baseline -> {args.baseline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
