"""Evaluate ``parse_weather_args`` against MASSIVE ``weather_query`` slots and 400 random other rows.

Gold day labels come from this module's own explicit table (never from ``weather_skill`` helpers).
Use ``--all`` to score all 855 MASSIVE ``weather_query`` rows across train/dev/test.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from evals.massive_forms.schema import parse_massive_slots
from onmysayso_tools.weather_skill import parse_weather_args

# Independent gold mapping from normalized MASSIVE `date` / `timeofday` slot text to canonical day.
GOLD_DAY_TABLE: dict[str, str] = {
    **{k: "today" for k in ("today", "today's", "todays", "this morning", "this afternoon", "this evening",
                            "this am", "morning", "afternoon", "evening", "noon")},
    "tonight": "tonight", "night": "tonight",
    **{k: "tomorrow" for k in ("tomorrow", "tomorrow's", "tomorrows", "next day")},
    "this weekend": "weekend", "weekend": "weekend",
    **{k: "week" for k in ("this week", "this week's", "this weeks", "coming week", "rest of the week",
                           "next few days", "five days", "five day", "week", "weekly")},
    **{d: d for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")},
    "monday this week": "monday",
    # Unsupported by code parser (must abstain, never answer "now").
    **{k: "unsupported" for k in (
        "next week", "one week", "in two weeks", "day after", "ten day", "next eight days", "school week",
        "this month", "yesterday", "yesterdays", "fifteenth march", "march sixteenth", "august fifteenth",
        "march twentieth two thousand and seventeen", "ninth february two thousand and seventeen",
        "twenty seventh march two thousand seventeen", "seventh", "march",
    )},
}


def gold_day_from_slots(slots: dict[str, str]) -> str:
    date_raw = " ".join(slots.get("date", "").lower().strip().split())
    if date_raw:
        return GOLD_DAY_TABLE.get(date_raw, "unknown")
    tod_raw = " ".join(slots.get("timeofday", "").lower().strip().split())
    if tod_raw:
        return GOLD_DAY_TABLE.get(tod_raw, "unknown")
    return ""


_HOME_SLOT_PLACES: frozenset[str] = frozenset({
    "home", "here", "outside", "this area", "my area", "our area", "my location", "our location", "local", "locally",
})


def evaluate_rows(rows: list[dict[str, Any]], *, seed: int = 0, neg_count: int = 400) -> dict[str, Any]:
    weather = [r for r in rows if r.get("intent") == "weather_query"]
    others = [r for r in rows if r.get("intent") != "weather_query"]
    rng = random.Random(seed)
    sample = rng.sample(others, min(neg_count, len(others)))
    matched = right_day = wrong_day = right_place = wrong_place = 0
    wrong_day_examples: list[dict[str, str]] = []
    for r in weather:
        utt = str(r.get("utt") or "")
        slots = parse_massive_slots(str(r.get("annot_utt") or ""))
        pred = parse_weather_args(utt)
        if pred is None:
            continue
        matched += 1
        gold_day = gold_day_from_slots(slots)
        pred_day = pred.get("day", "")
        if gold_day:
            if pred_day == gold_day:
                right_day += 1
            else:
                wrong_day += 1
                if len(wrong_day_examples) < 5:
                    wrong_day_examples.append({"utt": utt, "gold": gold_day, "pred": pred_day})
        gold_place, pred_place = slots.get("place_name", "").lower(), pred.get("place", "").lower()
        if gold_place and gold_place not in _HOME_SLOT_PLACES:
            if pred_place and (pred_place in gold_place or gold_place in pred_place):
                right_place += 1
            else:
                wrong_place += 1
    false_claims = [str(r.get("utt") or "") for r in sample if parse_weather_args(str(r.get("utt") or "")) is not None]
    day_total = right_day + wrong_day
    place_total = right_place + wrong_place
    return {
        "weather_rows": len(weather),
        "matched": matched,
        "abstained": len(weather) - matched,
        "right_day": right_day,
        "wrong_day": wrong_day,
        "wrong_day_rate": round(wrong_day / day_total, 4) if day_total else 0.0,
        "right_place": right_place,
        "wrong_place": wrong_place,
        "wrong_place_rate": round(wrong_place / place_total, 4) if place_total else 0.0,
        "negative_sample": len(sample),
        "wrong_claims": len(false_claims),
        "examples_wrong_day": wrong_day_examples,
        "examples_wrong_claims": false_claims[:5],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score weather skill parser on MASSIVE en-US.")
    ap.add_argument("--massive", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    ap.add_argument("--all", action="store_true", help="Score all 855 weather_query rows across all partitions.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.massive.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not args.all:
        rows = [r for r in rows if r.get("partition") == args.split]
    print(json.dumps(evaluate_rows(rows, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
