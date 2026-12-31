"""CLI printing MASSIVE intent coverage split into four separate classes (never added up)."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from evals.coverage.table import BY_INTENT, COVERAGE, COVERAGE_DISCLAIMER, NOT_MEASURED

_CLASSES = ("own_skill", "chat_tool", "chat_only", "not_yet", "not_planned")


def summarize(weights: dict[str, int] | None = None) -> dict[str, Any]:
    """Compute separate class counts by kind; never combines classes into a 'served' sum."""
    by_kind: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {**{c: 0 for c in _CLASSES}, "total": 0}
    )
    overall: dict[str, int] = {**{c: 0 for c in _CLASSES}, "total": 0}
    for row in COVERAGE:
        w = 1 if weights is None else weights.get(row.intent, 0)
        by_kind[row.kind][row.status] += w
        by_kind[row.kind]["total"] += w
        overall[row.status] += w
        overall["total"] += w
    kinds_out: dict[str, dict[str, Any]] = {}
    for kind in sorted(by_kind):
        c = by_kind[kind]
        share = round(c["own_skill"] / c["total"], 3) if c["total"] else 0.0
        kinds_out[kind] = {**c, "own_skill_share": share}
    headline_share = round(overall["own_skill"] / overall["total"], 3) if overall["total"] else 0.0
    measured = sum(1 if weights is None else weights.get(r.intent, 0) for r in COVERAGE if r.status == "own_skill" and r.measured != NOT_MEASURED)
    own_skills = [
        {"intent": r.intent, "target": r.target, "measured": r.measured}
        for r in COVERAGE if r.status == "own_skill"
    ]
    return {
        "weighted_by_rows": weights is not None,
        "disclaimer": COVERAGE_DISCLAIMER,
        "headline": {"own_skill": overall["own_skill"], "total": overall["total"], "own_skill_share": headline_share,
                     "measured": measured, "not_measured": overall["own_skill"] - measured},
        "classes": {c: overall[c] for c in _CLASSES},
        "own_skill_evals": own_skills,
        "by_kind": kinds_out,
    }


def _load_intent_weights(path: Path) -> dict[str, int]:
    counts: dict[str, int] = collections.Counter()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            intent = json.loads(line).get("intent")
            if isinstance(intent, str) and intent in BY_INTENT:
                counts[intent] += 1
    return dict(counts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print MASSIVE intent coverage by separate class.")
    ap.add_argument("--massive", type=Path, default=None, help="Optional path to MASSIVE en-US.jsonl to weight by row count.")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    args = ap.parse_args(argv)
    weights = _load_intent_weights(args.massive) if args.massive is not None else None
    report = summarize(weights)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    unit = "rows" if report["weighted_by_rows"] else "intents"
    hl = report["headline"]
    cl = report["classes"]
    print(COVERAGE_DISCLAIMER)
    print(f"Headline — own skill ({unit}): {hl['own_skill']}/{hl['total']} ({hl['own_skill_share'] * 100:.1f}%)")
    print(f"  of these with a measured skill: {hl['measured']}, not measured: {hl['not_measured']}")
    print(f"Other classes (not added up): chat tool (not measured)={cl['chat_tool']}, chat only={cl['chat_only']}, "
          f"not yet={cl['not_yet']}, not planned={cl['not_planned']}")
    print(f"{'Kind':<16} {'Own':>6} {'Tool':>6} {'Chat':>6} {'NotYet':>7} {'NoPlan':>7} {'Total':>6}")
    for kind, c in report["by_kind"].items():
        print(f"{kind:<16} {c['own_skill']:>6} {c['chat_tool']:>6} {c['chat_only']:>6} "
              f"{c['not_yet']:>7} {c['not_planned']:>7} {c['total']:>6}")
    print("\nOwn skill measurements:")
    for item in report["own_skill_evals"]:
        print(f"  - {item['intent']} ({item['target']}): {item['measured']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
