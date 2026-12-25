"""Gemini Decision 2 vs hosted Jev on the intents dataset, over OpenCode Go, with warm repeated latency runs.

Arms: ``jev`` (jev-1.14, 8 noul questions + head), ``d2_head`` (gemini-decision-2, same recipe), ``d2_choice``
(gemini-decision-2, one multiple-choice question; no training). Head arms are fit on dev each run, so dev scores
for them are in-sample and only test is held out. Also races jev against d2_choice (first answer wins) and scores
the "fast path only when both agree" variant from the same race.

Usage: uv run python -m onmysayso_bench.decision2_eval [--runs 3] [--out results/router_decision2_eval.json]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_router.gemini_decision import GeminiDecisionRouter
from onmysayso_router.hosted import DecisionsRouter, GoDecisionsRouter
from onmysayso_router.intents import load, score
from onmysayso_router.route import RouteResult, extract_params


def lat(ms: list[float]) -> dict[str, float]:
    a = np.array(ms)
    return {"n": len(ms), **{f"p{q}": round(float(np.percentile(a, q)), 1) for q in (50, 90, 99)}}


def metrics(rows: list[dict[str, Any]], res: list[RouteResult]) -> dict[str, Any]:
    m = score(rows, res)
    gold_ft = [r["kind"] != "skill" for r in rows]
    pred_ft = [o.skill is None for o in res]
    tp = sum(g and p for g, p in zip(gold_ft, pred_ft, strict=True))
    m["fallthrough_precision"] = round(tp / max(1, sum(pred_ft)), 3)
    m["fallthrough_recall"] = round(tp / max(1, sum(gold_ft)), 3)
    m["ambiguity_rate"] = round(float(np.mean([o.ambiguous for o in res])), 3)
    m["false_skill_rate"] = round(float(np.mean([o.skill is not None and o.skill != r["skill"]
                                                 for r, o in zip(rows, res, strict=True)])), 3)
    m["errors"] = [{"text": r["text"], "gold": r["skill"], "pred": o.skill, "amb": o.ambiguous}
                   for r, o in zip(rows, res, strict=True) if o.skill != r["skill"]]
    return m


def head_arm(model: str) -> GoDecisionsRouter:
    return GoDecisionsRouter(model, "head")


def run_arm(make, rows: list[dict[str, Any]]) -> tuple[list[RouteResult], Any]:
    """One cold-cache pass (every call is a real request) over rows; head arms are refit on dev first."""
    DecisionsRouter.cache.clear()
    r = make()
    if hasattr(r, "fit"):
        dev = [x for x in rows if x["split"] == "dev"]
        r.fit([x["text"] for x in dev], [x["skill"] for x in dev])
    return [r.route(x["text"]) for x in rows], r


def race(jev: GoDecisionsRouter, choice: GeminiDecisionRouter, text: str, pool: cf.ThreadPoolExecutor):
    DecisionsRouter.cache.pop((jev.model, text), None)
    t0 = time.perf_counter()
    futs = {pool.submit(jev.route, text): "jev", pool.submit(choice.route, text): "d2_choice"}
    done, pending = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
    first = next(iter(done))
    winner = futs[first]
    first_ms = (time.perf_counter() - t0) * 1000
    cf.wait(pending)
    both_ms = (time.perf_counter() - t0) * 1000
    res = {futs[f]: f.result() for f in futs}
    return winner, first_ms, both_ms, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="results/router_decision2_eval.json")
    a = ap.parse_args()
    rows = [r for r in load() if r["split"] in ("dev", "test")]  # the hard splits belong to choice_tuning
    test = [r for r in rows if r["split"] == "test"]
    arms = {"jev": lambda: head_arm("jev-1.14"), "d2_head": lambda: head_arm("gemini-decision-2"),
            "d2_choice": lambda: GeminiDecisionRouter(variant="v0", tau=0.7, nu=1.0)}
    out: dict[str, Any] = {"runs": a.runs, "n_dev": len(rows) - len(test), "n_test": len(test), "arms": {}}
    for name, make in arms.items():
        make().route("what time is it") if name == "d2_choice" else None  # connection warm-up, discarded
        per_run, all_ms, spent = [], [], 0.0
        for _ in range(a.runs):
            res, r = run_arm(make, rows)
            tres = [o for o, x in zip(res, rows, strict=True) if x["split"] == "test"]
            dres = [o for o, x in zip(res, rows, strict=True) if x["split"] == "dev"]
            per_run.append({"test": metrics(test, tres),
                            "dev": metrics([x for x in rows if x["split"] == "dev"], dres),
                            "preds": [o.skill for o in res]})
            all_ms += [o.latency_ms for o in res]
            spent += getattr(getattr(r, "client", None), "list_cost_usd", 0.0)
        out["arms"][name] = {"runs": per_run, "latency_all": lat(all_ms),
                             "preds_stable": all(p["preds"] == per_run[0]["preds"] for p in per_run),
                             "list_cost_usd": round(spent, 6)}
        print(name, json.dumps({k: per_run[0]["test"][k] for k in
                                ("skill_acc", "false_fast_path_rate", "p50_ms")}), lat(all_ms), flush=True)
    # Hedged race and agreement variant.
    jev, choice = head_arm("jev-1.14"), GeminiDecisionRouter(variant="v0", tau=0.7, nu=1.0)
    dev = [x for x in rows if x["split"] == "dev"]
    DecisionsRouter.cache.clear()
    jev.fit([x["text"] for x in dev], [x["skill"] for x in dev])
    race_runs = []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        race(jev, choice, "what time is it", pool)  # warm
        for _ in range(a.runs):
            got = [race(jev, choice, x["text"], pool) for x in rows]
            race_runs.append(got)
    block: dict[str, Any] = {"win_share": {}, "runs": []}
    allfirst, allboth = [], []
    for got in race_runs:
        win = [RouteResult(g[3][g[0]].skill, g[3][g[0]].scores, g[3][g[0]].params, g[3][g[0]].ambiguous,
                           g[1]) for g in got]
        agree = []
        for g in got:
            j, c = g[3]["jev"], g[3]["d2_choice"]
            sk = j.skill if j.skill == c.skill else None
            agree.append(RouteResult(sk, j.scores, extract_params(sk, ""), j.ambiguous and c.ambiguous, g[2]))
        ti = [i for i, x in enumerate(rows) if x["split"] == "test"]
        block["runs"].append({
            "first_wins_test": metrics(test, [win[i] for i in ti]),
            "both_agree_test": metrics(test, [agree[i] for i in ti]),
            "first_wins_all_acc": round(float(np.mean([w.skill == x["skill"] for w, x in zip(win, rows, strict=True)])), 3)})
        allfirst += [g[1] for g in got]
        allboth += [g[2] for g in got]
        for g in got:
            block["win_share"][g[0]] = block["win_share"].get(g[0], 0) + 1
    block["latency_first"], block["latency_both"] = lat(allfirst), lat(allboth)
    out["race"] = block
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("race", block["latency_first"], block["win_share"])


if __name__ == "__main__":
    main()
