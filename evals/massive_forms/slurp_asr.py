"""SLURP ASR-error sensitivity analysis for skill forms (CC BY-NC, testing only — no audio stored).

Reads SLURP ``test.jsonl`` from an external cache dir and buckets recordings by ``wer``
(0.0 clean, 0 < wer <= 0.35 mild ASR error, wer > 0.35 heavy ASR error, missing/null as ``unknown``).
``code_exact_rate`` is measured on clean reference text (``sentence``), not ASR transcripts.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from evals.massive_forms.code_filler import fill_code_alone, score_fields
from evals.massive_forms.schema import INTENT_TO_SKILL, gold_form_fields


def summarize_slurp(path: Path) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = {
        "clean_wer_0": {"recordings": 0, "ent_err": 0},
        "mild_wer_le_0.35": {"recordings": 0, "ent_err": 0},
        "heavy_wer_gt_0.35": {"recordings": 0, "ent_err": 0},
        "unknown_wer": {"recordings": 0, "ent_err": 0},
    }
    per_skill: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"rows": 0, "exact": 0, "missed": 0, "recordings": 0, "asr_ent_err_recs": 0}
    )
    total_rows = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            total_rows += 1
            recs = r.get("recordings") or []
            for rec in recs:
                raw_wer = rec.get("wer")
                raw_ent = rec.get("ent_wer")
                if raw_wer is None:
                    buckets["unknown_wer"]["recordings"] += 1
                    continue
                wer = float(raw_wer)
                key = "clean_wer_0" if wer == 0.0 else ("mild_wer_le_0.35" if wer <= 0.35 else "heavy_wer_gt_0.35")
                buckets[key]["recordings"] += 1
                if raw_ent is not None and float(raw_ent) > 0.0:
                    buckets[key]["ent_err"] += 1
            form = INTENT_TO_SKILL.get(r["intent"])
            if form is None:
                continue
            gold = gold_form_fields(form, r["sentence_annotation"])
            pred = fill_code_alone(form, r["sentence"])
            s = score_fields(gold, pred)
            acc = per_skill[form.skill]
            acc["rows"] += 1
            acc["exact"] += s["exact"]
            acc["missed"] += s["missed"]
            acc["recordings"] += len(recs)
            acc["asr_ent_err_recs"] += sum(1 for rec in recs if rec.get("ent_wer") is not None and float(rec["ent_wer"]) > 0.0)
    return {
        "dataset": "SLURP test.jsonl (CC BY-NC, testing only)",
        "total_rows": total_rows,
        "wer_buckets": {
            k: {**v, "ent_err_rate": round(v["ent_err"] / v["recordings"], 3) if v["recordings"] else 0.0}
            for k, v in buckets.items()
        },
        "per_skill": {
            k: {
                **v,
                "code_exact_rate": round(v["exact"] / v["rows"], 3) if v["rows"] else 0.0,
                "asr_ent_err_rate": round(v["asr_ent_err_recs"] / v["recordings"], 3) if v["recordings"] else 0.0,
            }
            for k, v in sorted(per_skill.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze SLURP ASR/entity-WER impact per skill form.")
    ap.add_argument("--slurp", type=Path, required=True, help="Path to SLURP test.jsonl")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = summarize_slurp(args.slurp)
    print(f"=== SLURP test ({res['total_rows']} utterances; CC BY-NC testing only) ===")
    print("WER bucket            Recordings  EntErr  EntErrRate")
    for k, v in res["wer_buckets"].items():
        print(f"  {k:<20} {v['recordings']:>9} {v['ent_err']:>7} {v['ent_err_rate']:>11.3f}")
    print("\nSkill       Rows  CodeExact  Recordings  ASR_EntErrRate")
    for k, v in res["per_skill"].items():
        print(f"  {k:<9} {v['rows']:>4} {v['code_exact_rate']:>10.3f} {v['recordings']:>11} {v['asr_ent_err_rate']:>15.3f}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
