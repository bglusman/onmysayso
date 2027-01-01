"""The intents dataset (``intents.jsonl``: dev split trains heads, test split scores routers; hard_dev and hard hold the 2026-12-16 boundary cases, tuned on and held out respectively) and its scoring.

Pure: no network, no recording. The eval harness that runs routers and records rows is onmysayso_bench.router_eval.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_router.route import RouteResult, decide

INTENTS = Path(__file__).resolve().parent / "intents.jsonl"
PREFIX_FRAC = 0.6


def load() -> list[dict[str, Any]]:
    return [json.loads(line) for line in INTENTS.read_text().splitlines() if line.strip()]


def prefix(text: str, frac: float = PREFIX_FRAC) -> str:
    w = text.split()
    return " ".join(w[: max(1, math.ceil(len(w) * frac))])


def _norm(v: Any) -> str:
    return str(v).strip().lower().rstrip(".!?")


def params_match(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    """Exact match on every gold key (case-insensitive); extra predicted keys are ignored."""
    return all(k in pred and _norm(pred[k]) == _norm(v) for k, v in gold.items())


def _mean_or_none(vals: list[bool]) -> float | None:
    return round(float(np.mean(vals)), 3) if vals else None


def score(rows: list[dict[str, Any]], res: list[RouteResult]) -> dict[str, Any]:
    skill_rows = [(r, o) for r, o in zip(rows, res, strict=True) if r["kind"] == "skill"]
    nonskill = [(r, o) for r, o in zip(rows, res, strict=True) if r["kind"] != "skill"]
    amb = [(r, o) for r, o in zip(rows, res, strict=True) if r["kind"] == "ambiguous"]
    opn = [(r, o) for r, o in zip(rows, res, strict=True) if r["kind"] == "open"]
    correct = [o.skill == r["skill"] for r, o in zip(rows, res, strict=True)]
    routed_ok = [(r, o) for r, o in skill_rows if o.skill == r["skill"]]
    lat = np.array([o.latency_ms for o in res])
    m = {
        "n": len(rows),
        "skill_acc": _mean_or_none(correct),
        "skill_recall": _mean_or_none([o.skill == r["skill"] for r, o in skill_rows]),
        "wrong_skill_rate": _mean_or_none([o.skill is not None and o.skill != r["skill"] for r, o in skill_rows]),
        "false_fast_path_rate": _mean_or_none([o.skill is not None for _, o in nonskill]),
        "ffp_open": _mean_or_none([o.skill is not None for _, o in opn]),
        "ffp_ambiguous": _mean_or_none([o.skill is not None for _, o in amb]),
        "ambiguity_detection": _mean_or_none([o.ambiguous for _, o in amb]),
        "ambiguous_flag_on_skill": _mean_or_none([o.ambiguous for _, o in skill_rows]),
        "param_exact": _mean_or_none([params_match(r["params"], o.params) for r, o in routed_ok]),
        "p50_ms": round(float(np.percentile(lat, 50)), 1) if lat.size else None,
        "p95_ms": round(float(np.percentile(lat, 95)), 1) if lat.size else None,
        "cost_usd": round(sum(o.cost_usd for o in res), 6),
    }
    return m


def sweep(rows: list[dict[str, Any]], res: list[RouteResult]) -> dict[str, Any]:
    """Re-apply decide() at other thresholds to the same scores (no extra calls)."""
    out = {}
    for th in (0.4, 0.5, 0.6, 0.7, 0.8):
        preds = [decide(o.scores, threshold=th)[0] for o in res]
        sk = [p == r["skill"] for r, p in zip(rows, preds, strict=True) if r["kind"] == "skill"]
        ns = [p is not None for r, p in zip(rows, preds, strict=True) if r["kind"] != "skill"]
        out[str(th)] = {"skill_recall": round(float(np.mean(sk)), 3),
                        "false_fast_path_rate": round(float(np.mean(ns)), 3)}
    return out
