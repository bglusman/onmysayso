"""Tune and then freeze the gemini-decision-2 choice router (prompt variant, tau, nu), then compare it with Jev.

``tune``: ask every variant (v0..v3) about dev + hard_dev once, keep the raw probabilities, and sweep the fast-path
rule (p(top) >= tau and p(none) <= nu) offline. Test and hard are never read here.
``final``: run the frozen config (and the v0 baseline, and Jev head) on test + hard, 3 cold runs each, plus the
Jev-vs-choice race. Reports accuracy and false-skill rate with Wilson 95% intervals.

Usage: python -m onmysayso_bench.choice_tuning tune [--out F]
       python -m onmysayso_bench.choice_tuning final --variant v4 --tau 0.7 --nu 0.1 [--runs 3] [--out F]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path
from typing import Any

from onmysayso_bench.local_bench import wilson_ci
from onmysayso_bench.decision2_eval import head_arm, lat, metrics, race
from onmysayso_router.gemini_decision import NONE, STATE, VARIANTS, GeminiDecisionRouter
from onmysayso_router.hosted import DecisionsRouter
from onmysayso_router.intents import load
from onmysayso_router.route import SKILLS, decide

TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
NUS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def wilson(k: int, n: int) -> tuple[float, float]:
    return wilson_ci(k, n) or (0.0, 1.0)


def fast_path(p: dict[str, float], tau: float, nu: float) -> str | None:
    skill, _ = decide({s: p[s] for s in SKILLS}, threshold=tau)  # same rule as GeminiDecisionRouter.route
    return skill if skill is not None and p[NONE] <= nu else None


def rates(rows: list[dict[str, Any]], preds: list[str | None]) -> dict[str, Any]:
    sk = [(r, p) for r, p in zip(rows, preds, strict=True) if r["kind"] == "skill"]
    false_skill = sum(p is not None and p != r["skill"] for r, p in zip(rows, preds, strict=True))
    correct = sum(p == r["skill"] for r, p in zip(rows, preds, strict=True))
    rec = sum(p == r["skill"] for r, p in sk)
    return {"n": len(rows), "false_skill": false_skill, "false_skill_rate": round(false_skill / len(rows), 3),
            "acc": round(correct / len(rows), 3), "acc_ci": wilson(correct, len(rows)),
            "fs_ci": wilson(false_skill, len(rows)), "recall": round(rec / len(sk), 3)}


def tune(out: str, reuse: bool = False) -> None:
    rows = [r for r in load() if r["split"] in ("dev", "hard_dev")]
    from onmysayso_providers.opencode_go import OpenCodeGo

    probs: dict[str, list[dict[str, float]]] = json.loads(Path(out).read_text())["probs"] if reuse else {}
    if not reuse:
        client = OpenCodeGo()
        for v, (instr, opts) in VARIANTS.items():
            probs[v] = [client.choose("gemini-decision-2", STATE.format(text=r["text"]), instr, opts)[0] for r in rows]
            print(v, "queried", len(rows), flush=True)
    base = rates(rows, [fast_path(p, 0.7, 1.0) for p in probs["v0"]])
    floor = base["recall"] - 0.05
    grid = []
    for v in probs:
        for tau in TAUS:
            for nu in NUS:
                m = rates(rows, [fast_path(p, tau, nu) for p in probs[v]])
                grid.append({"variant": v, "tau": tau, "nu": nu, **{k: m[k] for k in
                             ("false_skill", "false_skill_rate", "recall", "acc")}})
    ok = [g for g in grid if g["recall"] >= floor]
    key = lambda g: (g["false_skill"], -g["recall"], g["tau"], g["nu"])
    res = {"n_tune_rows": len(rows), "baseline_v0_t0.7_nu1": base, "recall_floor": round(floor, 3),
           "best": min(ok, key=key), "grid": grid,
           "per_variant_best": {v: min([g for g in ok if g["variant"] == v], key=key, default=None)
                                for v in probs},
           "rows": [{"text": r["text"], "kind": r["kind"], "gold": r["skill"], "split": r["split"]} for r in rows],
           "probs": probs}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print("baseline", base)
    print("best", res["best"])
    print("per variant", res["per_variant_best"])


def final(variant: str, tau: float, nu: float, runs: int, out: str) -> None:
    rows = load()
    dev = [r for r in rows if r["split"] == "dev"]
    ev = [r for r in rows if r["split"] in ("test", "hard")]
    arms = {"jev": lambda: head_arm("jev-1.14"),
            "choice_frozen": lambda: GeminiDecisionRouter(variant=variant, tau=tau, nu=nu),
            "choice_v0": lambda: GeminiDecisionRouter(variant="v0", tau=0.7, nu=1.0)}
    res: dict[str, Any] = {"config": {"variant": variant, "tau": tau, "nu": nu}, "n_test": sum(
        r["split"] == "test" for r in ev), "n_hard": sum(r["split"] == "hard" for r in ev), "arms": {}}
    for name, make in arms.items():
        per_run, ms = [], []
        for _ in range(runs):
            DecisionsRouter.cache.clear()
            r = make()
            if hasattr(r, "fit"):
                r.fit([x["text"] for x in dev], [x["skill"] for x in dev])
            got = [r.route(x["text"]) for x in ev]
            ms += [g.latency_ms for g in got]
            sub = {s: [(x, g) for x, g in zip(ev, got, strict=True) if s == "all" or x["split"] == s]
                   for s in ("test", "hard", "all")}
            run: dict[str, Any] = {s: {**rates([x for x, _ in v], [g.skill for _, g in v]),
                       "metrics": {k: metrics([x for x, _ in v], [g for _, g in v])[k] for k in (
                           "fallthrough_precision", "fallthrough_recall", "ambiguity_rate",
                           "ambiguity_detection", "wrong_skill_rate", "false_fast_path_rate")}}
                   for s, v in sub.items()}
            run["errors"] = [{"text": x["text"], "split": x["split"], "gold": x["skill"], "pred": g.skill}
                             for x, g in zip(ev, got, strict=True) if g.skill != x["skill"]]
            per_run.append(run)
        res["arms"][name] = {"runs": per_run, "latency": lat(ms)}
        print(name, per_run[0]["all"]["acc"], per_run[0]["all"]["false_skill_rate"], lat(ms), flush=True)
    jev, choice = head_arm("jev-1.14"), GeminiDecisionRouter(variant=variant, tau=tau, nu=nu)
    DecisionsRouter.cache.clear()
    jev.fit([x["text"] for x in dev], [x["skill"] for x in dev])
    first, both, share, race_runs = [], [], {}, []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        race(jev, choice, "what time is it", pool)
        for _ in range(runs):
            got = [race(jev, choice, x["text"], pool) for x in ev]
            win = [g[3][g[0]] for g in got]
            agree = [g[3]["jev"].skill if g[3]["jev"].skill == g[3]["d2_choice"].skill else None for g in got]
            race_runs.append({"first_wins": rates(ev, [w.skill for w in win]),
                              "both_agree": rates(ev, agree)})
            first += [g[1] for g in got]
            both += [g[2] for g in got]
            for g in got:
                share[g[0]] = share.get(g[0], 0) + 1
    res["race"] = {"runs": race_runs, "latency_first": lat(first), "latency_both": lat(both), "win_share": share}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print("race", res["race"]["latency_first"], share)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("--variant", default="v4")
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--nu", type=float, default=0.1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reuse", action="store_true", help="tune: re-sweep the stored probabilities, no calls")
    a = ap.parse_args()
    if a.stage == "tune":
        tune(a.out or "results/choice_tuning_dev.json", a.reuse)
    else:
        final(a.variant, a.tau, a.nu, a.runs, a.out or "results/choice_final.json")


if __name__ == "__main__":
    main()
