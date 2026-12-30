"""CLI runner for the MASSIVE en-US form-filling benchmark & flat-vs-grouped routing analysis.

Usage:
    python -m evals.massive_forms.run --massive /path/to/en-US.jsonl --split dev
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from evals.massive_forms.code_filler import fill_code_alone, score_fields
from evals.massive_forms.grouped_router import analyze_flat_vs_grouped
from evals.massive_forms.schema import INTENT_TO_SKILL, SKILL_FORMS, gold_form_fields, load_massive


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def evaluate_code_alone(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run deterministic Rung-0 field filling across all matching MASSIVE rows."""
    per_skill: dict[str, dict[str, int]] = {}
    t0 = time.perf_counter()
    total_rows = 0
    for row in rows:
        form = INTENT_TO_SKILL.get(row["intent"])
        if form is None:
            continue
        total_rows += 1
        gold = gold_form_fields(form, row["annot_utt"])
        pred = fill_code_alone(form, row["utt"])
        s = score_fields(gold, pred)
        acc = per_skill.setdefault(
            form.skill,
            {"rows": 0, "exact": 0, "wrong": 0, "missed": 0, "extra": 0, "gold_fields": 0, "matched_fields": 0},
        )
        acc["rows"] += 1
        for k, v in s.items():
            acc[k] += v
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary: dict[str, Any] = {
        "rows": total_rows,
        "elapsed_ms": round(elapsed_ms, 2),
        "per_skill": {},
    }
    tot_exact = 0
    tot_gold = 0
    tot_matched = 0
    for form in SKILL_FORMS:
        acc = per_skill.get(form.skill)
        if not acc or acc["rows"] == 0:
            continue
        n = acc["rows"]
        tot_exact += acc["exact"]
        tot_gold += acc["gold_fields"]
        tot_matched += acc["matched_fields"]
        summary["per_skill"][form.skill] = {
            **acc,
            "exact_rate": round(acc["exact"] / n, 3),
            "field_recall": round(acc["matched_fields"] / acc["gold_fields"], 3) if acc["gold_fields"] else 1.0,
        }
    summary["overall_exact_rate"] = round(tot_exact / total_rows, 3) if total_rows else 0.0
    summary["overall_field_recall"] = round(tot_matched / tot_gold, 3) if tot_gold else 1.0
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MASSIVE en-US form benchmark & grouped routing analysis.")
    ap.add_argument("--massive", type=Path, required=True, help="Path to MASSIVE en-US.jsonl")
    ap.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    ap.add_argument("--out-scorecard", type=Path, default=None, help="Optional docs/eval/scorecard/*.json output path")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional full JSON report output path")
    args = ap.parse_args()

    rows = load_massive(args.massive, split=args.split)
    code_res = evaluate_code_alone(rows)

    intents_by_scenario: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        intents_by_scenario[r["scenario"]].add(r["intent"])
    plans = analyze_flat_vs_grouped({k: sorted(v) for k, v in intents_by_scenario.items()})

    report = {
        "dataset": "MASSIVE en-US v1.1 (CC BY 4.0)",
        "split": args.split,
        "total_split_rows": len(rows),
        "code_alone": code_res,
        "routing_plans": [p.__dict__ for p in plans],
    }

    print(f"=== MASSIVE {args.split} ({code_res['rows']} matched rows, {code_res['elapsed_ms']} ms) ===")
    print(f"{'Skill':<10} {'Rows':>5} {'Exact':>7} {'FieldRecall':>12} {'Wrong':>6} {'Missed':>7} {'Extra':>6}")
    for skill, s in code_res["per_skill"].items():
        print(
            f"{skill:<10} {s['rows']:>5} {s['exact_rate']:>7.3f} {s['field_recall']:>12.3f} "
            f"{s['wrong']:>6} {s['missed']:>7} {s['extra']:>6}"
        )
    print(f"OVERALL    {code_res['rows']:>5} {code_res['overall_exact_rate']:>7.3f} {code_res['overall_field_recall']:>12.3f}")
    print("\n=== Flat vs Grouped Routing (option-count limits) ===")
    for p in plans:
        print(f"  {p.strategy:<22} intents={p.total_intents} max_opts/call={p.max_options_per_call} avg_calls={p.avg_calls_per_turn:.2f}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.out_scorecard is not None:
        today = dt.date.today().isoformat()
        card = {
            "metric": "form_field_exact_match",
            "value": code_res["overall_exact_rate"],
            "unit": "fraction",
            "better": "higher",
            "n": code_res["rows"],
            "limits": f"Rung-0 code-alone field exact-match given gold intent on typed MASSIVE en-US {args.split} (5 skills); no router/decision/chat model yet.",
            "source": f"evals/massive_forms (MASSIVE v1.1 CC BY 4.0, {args.split})",
            "commit": _git_sha(),
            "date": today,
            "parts": {k: v["exact_rate"] for k, v in code_res["per_skill"].items()},
        }
        args.out_scorecard.parent.mkdir(parents=True, exist_ok=True)
        args.out_scorecard.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
