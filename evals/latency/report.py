"""Summarize content-free core and voice turn logs. All durations are milliseconds."""

from __future__ import annotations

import argparse
import json
import math
import random
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_BUDGET = Path(__file__).with_name("budget.toml")


def check_budget(budget: dict[str, Any]) -> None:
    stages = budget["stages"]
    values = [*stages.values(), budget["slack_ms"], budget["slo_ms"]]
    if not stages or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("budgets must be nonnegative integer milliseconds")
    if sum(stages.values()) + budget["slack_ms"] > budget["slo_ms"]:
        raise ValueError("stage budgets and slack exceed the SLO")


def percentile(values: list[float], p: float) -> float:
    if not values or not 0 < p <= 1:
        raise ValueError("percentile needs samples and 0 < p <= 1")
    return sorted(values)[math.ceil(p * len(values)) - 1]


def summary(values: list[float]) -> dict[str, Any]:
    # Bootstrap interval is descriptive, particularly for small or correlated samples.
    rng = random.Random(206)
    estimates = [percentile(rng.choices(values, k=len(values)), .95) for _ in range(500)]
    return {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p95_bootstrap_95pct": [percentile(estimates, .025), percentile(estimates, .975)]}


def overlap_ms(intervals: list[tuple[float, float]]) -> float:
    """Time covered by at least two measured intervals."""
    intervals = [(a, b) for a, b in intervals if valid_number(a) and valid_number(b) and b >= a]
    events = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals])
    active, previous, overlap = 0, 0.0, 0.0
    for timestamp, delta in events:
        if active >= 2:
            overlap += timestamp - previous
        active += delta
        previous = timestamp
    return overlap


def valid_number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def parse_line(line: str) -> tuple[str, dict[str, Any]] | None:
    for kind in ("voice_turn", "core_turn"):
        marker = kind + " "
        if marker in line:
            try:
                record = json.loads(line.split(marker, 1)[1])
            except json.JSONDecodeError:
                return None
            if isinstance(record, dict) and record.get("version") == 1:
                return kind, record
    return None


def report(lines: list[str], budget: dict[str, Any]) -> dict[str, Any]:
    check_budget(budget)
    samples: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    concurrent_voice: dict[str, list[tuple[float, float]]] = {}
    timed_heard = 0

    def add(name: str, value: float) -> None:
        if math.isfinite(value) and value >= 0:
            samples.setdefault(name, []).append(round(value, 3))

    for line in lines:
        parsed = parse_line(line)
        if parsed is None:
            if "voice_turn " in line or "core_turn " in line:
                counts["invalid_record"] = counts.get("invalid_record", 0) + 1
            continue
        kind, record = parsed
        label = kind + ":" + str(record.get("outcome", "heard" if record.get("heard") else "cut"))
        counts[label] = counts.get(label, 0) + 1
        # Failed and interrupted turns remain visible in counts, outside success percentiles.
        if kind == "core_turn" and record.get("outcome") != "complete":
            continue
        if kind == "core_turn":
            for name, value in record.get("ms", {}).items():
                if valid_number(value):
                    add("core." + name, value)
            t = record.get("timestamps_ms", {})
            # Count only LLM time up to the first token, excluding prompt setup and tools.
            if valid_number(t.get("first_token")):
                spans = [(v, t.get(k.replace("llm_start_", "llm_end_"), t["first_token"]))
                         for k, v in t.items() if k.startswith("llm_start_") and valid_number(v)
                         and v <= t["first_token"]]
                if spans:
                    add("core.llm_first_token", sum(max(0, min(b, t["first_token"]) - a)
                                                    for a, b in spans if valid_number(b)))
            continue
        t = record.get("timestamps_ms", {})
        pairs = {"endpoint": ("speech_end_estimate", "vad_end"), "queue": ("vad_end", "processing_start"),
                 "stt": ("stt_start", "stt_end"), "brain": ("brain_start", "brain_end"),
                 "tts": ("tts_start", "tts_first_audio"), "first_audio_queued": ("speech_end_estimate", "tts_first_queued")}
        intervals = []
        for name, (start, end) in pairs.items():
            if valid_number(t.get(start)) and valid_number(t.get(end)) and t[end] >= t[start]:
                if record.get("heard") is True:
                    add("voice." + name, t[end] - t[start])
                if name == "first_audio_queued" and record.get("heard") is True:
                    timed_heard += 1
                if name in ("stt", "brain", "tts"):
                    intervals.append((t[start], t[end]))
        if record.get("heard") is True:
            add("voice.stage_overlap", overlap_ms(intervals))
        domain = record.get("clock_domain")
        if isinstance(domain, str) and domain and valid_number(record.get("clock_start_ms")):
            offset = record["clock_start_ms"]
            concurrent_voice.setdefault(domain, []).extend((offset + a, offset + b)
                                                           for a, b in merge_intervals(intervals))
    stats = {name: summary(values) for name, values in sorted(samples.items())}
    total = samples.get("voice.first_audio_queued", [])
    measured = {"endpoint": "voice.endpoint", "stt": "voice.stt", "policy": "core.policy_setup",
                "llm": "core.llm_first_token", "tts": "voice.tts"}
    stage_budgets = {stage: {"budget_ms": limit, "p95_ms": stats.get(measured.get(stage, ""), {}).get("p95")}
                     for stage, limit in budget["stages"].items()}
    incomplete = (counts.get("invalid_record", 0)
                  or any(n for k, n in counts.items() if k.startswith("voice_turn:") and k != "voice_turn:heard")
                  or any(n for k, n in counts.items() if k.startswith("core_turn:") and k != "core_turn:complete")
                  or timed_heard != counts.get("voice_turn:heard", 0))
    return {"counts": counts, "stages_ms": stats, "slo_ms": budget["slo_ms"],
            "stage_budgets": stage_budgets,
            "concurrent_voice_overlap_ms": round(sum(overlap_ms(v) for v in concurrent_voice.values()), 3),
            "first_audio_queued_p95_met": percentile(total, .95) <= budget["slo_ms"] if total and not incomplete else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--budget", type=Path, default=DEFAULT_BUDGET)
    parser.add_argument("--check-budget", action="store_true")
    args = parser.parse_args()
    budget = tomllib.loads(args.budget.read_text())
    check_budget(budget)
    if args.check_budget:
        return
    if not args.logs:
        parser.error("provide at least one log")
    lines = [line for path in args.logs for line in path.read_text().splitlines()]
    print(json.dumps(report(lines, budget), indent=2))


if __name__ == "__main__":
    main()
