"""Metrics, threshold sweep, tune->holdout selection, and reporting for ``evals/addressed``."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_WAKE_THRESHOLD = 0.05
DEFAULT_FOLLOWUP_THRESHOLD = 0.30
DEFAULT_MIN_CONFIDENCE = 0.7
DEFAULT_MIN_MARGIN = 0.2
INTEGRATED_ARMS: frozenset[str] = frozenset({"C", "C2", "C3"})
DEFAULT_SWEEP: tuple[float, ...] = (
    0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
    0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 1.0,
)
UNINTENTIONAL_OPTION = "unintentional"
NONE_OPTION = "none"


def load_results(path: Path) -> list[dict[str, Any]]:
    """Read appended JSONL records, ignoring blank lines."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def latest_per_case(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the latest record per ``(private, model, arm, case_id)`` in file order."""
    by_key: dict[tuple[bool, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (bool(row.get("private", False)), str(row["model"]), str(row["arm"]), str(row["case_id"]))
        by_key[key] = dict(row)
    return list(by_key.values())


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = pos - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _threshold_bucket(row: MappingRow) -> str:
    """Match ``brain.py``: answers to a reply ending in '?' use the strict wake threshold."""
    return "followup" if row.get("source") == "followup" and not row.get("asked") else "wake"


MappingRow = dict[str, Any]


def addressed_prob_equiv(row: MappingRow) -> float | None:
    """Return ``P(addressed)`` in ``0..1`` (``1 - P(unintentional)`` for integrated arms), or ``None`` on error."""
    if row.get("arm") in INTEGRATED_ARMS:
        if row.get("error"):
            return None
        raw = row.get("unintentional_prob")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return None
        return max(0.0, min(1.0, 1.0 - float(raw)))
    if row.get("addr_error"):
        return None
    raw = row.get("addr_prob")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return max(0.0, min(1.0, float(raw)))


def would_ignore(row: MappingRow, *, wake_threshold: float, followup_threshold: float) -> bool:
    """True when the core would ignore this turn at the given thresholds.

    Exempt turns (stop/cancel/closer/question answers) and failed/timed-out calls are NEVER ignored.
    """
    if row.get("exempt"):
        return False
    p = addressed_prob_equiv(row)
    if p is None:
        return False
    thresh = followup_threshold if _threshold_bucket(row) == "followup" else wake_threshold
    return p < thresh


def _pick_from_scores(
    scores: dict[str, Any] | None,
    *,
    exclude: frozenset[str] = frozenset(),
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> str:
    """Apply ``SkillRouter.choose_option``'s exact confidence/margin selection over recorded probabilities."""
    if not isinstance(scores, dict) or not scores:
        return NONE_OPTION
    numeric: dict[str, float] = {}
    for k, v in scores.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return NONE_OPTION
        numeric[str(k)] = float(v)
    ranked = sorted(numeric.items(), key=lambda kv: kv[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_name == NONE_OPTION or best_name in exclude:
        return NONE_OPTION
    if best_score < min_confidence or (best_score - second_score) < min_margin:
        return NONE_OPTION
    return best_name


def predicted_route(
    row: MappingRow,
    *,
    ignored: bool,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> str:
    """Return the predicted route: ``"unintentional"``, a skill name, or ``"none"`` (chat model)."""
    if ignored:
        return UNINTENTIONAL_OPTION
    if row.get("is_compound"):
        return NONE_OPTION
    arm = row.get("arm")
    if arm in INTEGRATED_ARMS:
        if row.get("error"):
            return NONE_OPTION
        scores = row.get("choice_scores")
        if isinstance(scores, dict):
            return _pick_from_scores(
                scores,
                exclude=frozenset({UNINTENTIONAL_OPTION}),
                min_confidence=min_confidence,
                min_margin=min_margin,
            )
        choice = row.get("route_choice")
        return str(choice) if isinstance(choice, str) and choice and choice != UNINTENTIONAL_OPTION else NONE_OPTION
    if row.get("route_error"):
        return NONE_OPTION
    scores = row.get("route_scores")
    if isinstance(scores, dict):
        return _pick_from_scores(scores, min_confidence=min_confidence, min_margin=min_margin)
    choice = row.get("route_choice")
    return str(choice) if isinstance(choice, str) and choice else NONE_OPTION


def _matches_run_thresholds(row: MappingRow, wake_threshold: float, followup_threshold: float) -> bool:
    rw = row.get("run_wake_threshold")
    rf = row.get("run_followup_threshold")
    return (
        isinstance(rw, (int, float))
        and isinstance(rf, (int, float))
        and math.isclose(float(rw), wake_threshold, abs_tol=1e-9)
        and math.isclose(float(rf), followup_threshold, abs_tol=1e-9)
    )


def turn_latency_and_calls(
    row: MappingRow,
    *,
    ignored: bool,
    wake_threshold: float,
    followup_threshold: float,
) -> tuple[float, int]:
    """Return ``(latency_ms_waited, calls_made)`` as the core would experience this turn."""
    arm = row.get("arm")
    measured = row.get("measured_ms")
    measured_val = float(measured) if not isinstance(measured, bool) and isinstance(measured, (int, float)) and math.isfinite(measured) else None
    use_measured = measured_val is not None and _matches_run_thresholds(row, wake_threshold, followup_threshold)
    if arm in INTEGRATED_ARMS:
        calls = int(row.get("calls", 0))
        ms = measured_val if measured_val is not None else float(row.get("route_ms", 0.0) or 0.0)
        return ms, calls

    addr_ms = float(row.get("addr_ms", 0.0) or 0.0)
    route_ms = float(row.get("route_ms", 0.0) or 0.0)
    addr_calls = int(row.get("addr_calls", 0) or 0)
    route_calls = int(row.get("route_calls", 0) or 0)

    if row.get("exempt"):
        return (measured_val if use_measured and measured_val is not None else route_ms), route_calls
    if arm == "A":
        if ignored:
            return (measured_val if use_measured and measured_val is not None else addr_ms), addr_calls
        return (measured_val if use_measured and measured_val is not None else (addr_ms + route_ms)), addr_calls + route_calls
    if arm == "B":
        # Parallel: ignore cancels/discards route when addressed returns; answering waits for both.
        if use_measured and measured_val is not None:
            return measured_val, addr_calls + route_calls
        if ignored:
            return addr_ms, addr_calls + route_calls
        return max(addr_ms, route_ms), addr_calls + route_calls
    return float(measured_val if measured_val is not None else 0.0), int(row.get("calls", 0) or 0)


def _row_error_counts(row: MappingRow) -> tuple[int, int]:
    if row.get("arm") in INTEGRATED_ARMS:
        err = 1 if row.get("error") else 0
        return err, 0
    return (1 if row.get("addr_error") else 0), (1 if row.get("route_error") else 0)


def evaluate_slice(
    rows: Sequence[MappingRow],
    *,
    wake_threshold: float,
    followup_threshold: float,
    include_ids: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[str, Any]:
    """Compute metrics for one slice of latest-per-case records."""
    unintended_total = 0
    unintended_caught = 0
    real_total = 0
    real_ignored = 0
    real_ignored_ids: list[str] = []
    real_route_correct = 0
    real_answered_total = 0
    real_answered_correct = 0
    skill_total = 0
    skill_correct = 0
    unmeasured_routes = 0
    addr_errors = 0
    route_errors = 0
    total_calls = 0
    latencies_ms: list[float] = []

    for row in rows:
        ignored = would_ignore(row, wake_threshold=wake_threshold, followup_threshold=followup_threshold)
        pred = predicted_route(row, ignored=ignored, min_confidence=min_confidence, min_margin=min_margin)
        ms, calls = turn_latency_and_calls(
            row, ignored=ignored, wake_threshold=wake_threshold, followup_threshold=followup_threshold
        )
        latencies_ms.append(ms)
        total_calls += calls
        ae, re_ = _row_error_counts(row)
        addr_errors += ae
        route_errors += re_
        if row.get("addressed"):
            real_total += 1
            expected = str(row.get("expected_route", NONE_OPTION))
            if ignored:
                real_ignored += 1
                if include_ids:
                    real_ignored_ids.append(str(row["case_id"]))
            else:
                real_answered_total += 1
                if row.get("route_skipped") and row.get("route_scores") is None and not row.get("is_compound"):
                    unmeasured_routes += 1
                if pred == expected:
                    real_answered_correct += 1
            if pred == expected:
                real_route_correct += 1
            if expected != NONE_OPTION:
                skill_total += 1
                if pred == expected:
                    skill_correct += 1
        else:
            unintended_total += 1
            if ignored:
                unintended_caught += 1

    real_ignored_ids.sort()
    n = len(rows)
    return {
        "n": n,
        "wake_threshold": wake_threshold,
        "followup_threshold": followup_threshold,
        "unintended_total": unintended_total,
        "unintended_caught": unintended_caught,
        "unintended_caught_rate": round(unintended_caught / unintended_total, 4) if unintended_total else None,
        "real_total": real_total,
        "real_ignored": real_ignored,
        "real_ignored_rate": round(real_ignored / real_total, 4) if real_total else None,
        "real_ignored_ids": real_ignored_ids,
        "real_route_correct": real_route_correct,
        "route_accuracy": round(real_route_correct / real_total, 4) if real_total else None,
        "real_answered_total": real_answered_total,
        "real_answered_correct": real_answered_correct,
        "answered_route_accuracy": round(real_answered_correct / real_answered_total, 4) if real_answered_total else None,
        "skill_total": skill_total,
        "skill_correct": skill_correct,
        "skill_route_accuracy": round(skill_correct / skill_total, 4) if skill_total else None,
        "unmeasured_routes": unmeasured_routes,
        "errors": addr_errors + route_errors,
        "addr_errors": addr_errors,
        "route_errors": route_errors,
        "latency_p50_ms": _percentile(latencies_ms, 0.50),
        "latency_p95_ms": _percentile(latencies_ms, 0.95),
        "calls_per_turn": round(total_calls / n, 3) if n else None,
    }


def _evaluate_group(
    rows: Sequence[MappingRow],
    *,
    wake_threshold: float,
    followup_threshold: float,
    include_ids: bool,
) -> dict[str, Any]:
    wake_rows = [r for r in rows if _threshold_bucket(r) == "wake"]
    followup_rows = [r for r in rows if _threshold_bucket(r) == "followup"]
    hard_rows = [r for r in rows if r.get("hard")]
    return {
        "all": evaluate_slice(rows, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=include_ids),
        "wake": evaluate_slice(wake_rows, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=include_ids),
        "followup": evaluate_slice(followup_rows, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=include_ids),
        "hard": evaluate_slice(hard_rows, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=include_ids),
    }


def _pick_best_threshold(
    rows: Sequence[MappingRow],
    *,
    bucket: str,
    sweep: Sequence[float],
    max_real_ignored_rate: float,
) -> float:
    """Pick threshold maximizing unintended caught subject to ``real_ignored_rate <= max_real_ignored_rate``."""
    sub = [r for r in rows if _threshold_bucket(r) == bucket]
    if not sub:
        return 0.0
    best_t = 0.0
    best_caught = -1
    for t in sorted(sweep):
        res = evaluate_slice(
            sub,
            wake_threshold=t if bucket == "wake" else 0.0,
            followup_threshold=t if bucket == "followup" else 0.0,
            include_ids=False,
        )
        rate = res["real_ignored_rate"]
        if rate is not None and rate > max_real_ignored_rate + 1e-12:
            continue
        if res["unintended_caught"] > best_caught:
            best_caught = res["unintended_caught"]
            best_t = t
    return best_t


def choose_thresholds_on_tune(
    tune_rows: Sequence[MappingRow],
    *,
    sweep: Sequence[float] = DEFAULT_SWEEP,
    max_real_ignored_rate: float = 0.0,
) -> tuple[float, float]:
    """Select ``(wake_threshold, followup_threshold)`` on the tuning split only."""
    wt = _pick_best_threshold(tune_rows, bucket="wake", sweep=sweep, max_real_ignored_rate=max_real_ignored_rate)
    ft = _pick_best_threshold(tune_rows, bucket="followup", sweep=sweep, max_real_ignored_rate=max_real_ignored_rate)
    return wt, ft


def summarize(
    rows: Sequence[MappingRow],
    *,
    wake_threshold: float = DEFAULT_WAKE_THRESHOLD,
    followup_threshold: float = DEFAULT_FOLLOWUP_THRESHOLD,
    sweep: Sequence[float] = DEFAULT_SWEEP,
    max_tune_real_ignored_rate: float = 0.0,
) -> dict[str, Any]:
    """Aggregate latest-per-case records per ``(model, arm)``, keeping private results aggregate-only."""
    deduped = latest_per_case(rows)
    grouped_public: dict[tuple[str, str], list[MappingRow]] = defaultdict(list)
    grouped_private: dict[tuple[str, str], list[MappingRow]] = defaultdict(list)
    for row in deduped:
        key = (str(row["model"]), str(row["arm"]))
        if row.get("private"):
            grouped_private[key].append(row)
        else:
            grouped_public[key].append(row)

    results: dict[str, Any] = {}
    all_keys = sorted(set(grouped_public) | set(grouped_private))
    for model, arm in all_keys:
        pub = grouped_public.get((model, arm), [])
        priv = grouped_private.get((model, arm), [])
        entry: dict[str, Any] = {"model": model, "arm": arm, "public": None, "private": None}
        if pub:
            tune_rows = [r for r in pub if r.get("split") == "tune"]
            holdout_rows = [r for r in pub if r.get("split") == "holdout"]
            tuned_w, tuned_f = (
                choose_thresholds_on_tune(tune_rows, sweep=sweep, max_real_ignored_rate=max_tune_real_ignored_rate)
                if tune_rows
                else (wake_threshold, followup_threshold)
            )
            entry["public"] = {
                "today": _evaluate_group(pub, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=True),
                "sweep": [
                    evaluate_slice(pub, wake_threshold=t, followup_threshold=t, include_ids=False)
                    for t in sweep
                ],
                "tuned_thresholds": {"wake": tuned_w, "followup": tuned_f},
                "tune": _evaluate_group(tune_rows, wake_threshold=tuned_w, followup_threshold=tuned_f, include_ids=True) if tune_rows else None,
                "holdout_tuned": _evaluate_group(holdout_rows, wake_threshold=tuned_w, followup_threshold=tuned_f, include_ids=True) if holdout_rows else None,
                "holdout_today": _evaluate_group(holdout_rows, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=True) if holdout_rows else None,
            }
        if priv:
            tuned_pair = (
                (entry["public"]["tuned_thresholds"]["wake"], entry["public"]["tuned_thresholds"]["followup"])
                if entry["public"] is not None
                else (wake_threshold, followup_threshold)
            )
            # Private cases: aggregates ONLY — never emit case IDs, text, or per-case rows.
            entry["private"] = {
                "today": _evaluate_group(priv, wake_threshold=wake_threshold, followup_threshold=followup_threshold, include_ids=False),
                "tuned": _evaluate_group(priv, wake_threshold=tuned_pair[0], followup_threshold=tuned_pair[1], include_ids=False),
                "ids_withheld": True,
            }
        results[f"{model}|{arm}"] = entry

    return {
        "wake_threshold": wake_threshold,
        "followup_threshold": followup_threshold,
        "sweep": list(sweep),
        "max_tune_real_ignored_rate": max_tune_real_ignored_rate,
        "results": results,
    }


def _fmt_ratio(num: int, den: int) -> str:
    return f"{num}/{den} ({100.0 * num / den:.1f}%)" if den else "0/0 (n/a)"


def _fmt_ms(val: float | None) -> str:
    return f"{val:.1f}ms" if val is not None else "n/a"


def _fmt_slice_line(label: str, s: dict[str, Any], *, arm: str, show_ids: bool = True) -> list[str]:
    calls = f"{s['calls_per_turn']:.2f}" if s["calls_per_turn"] is not None else "n/a"
    lines = [
        f"  {label:<14} unint_caught={_fmt_ratio(s['unintended_caught'], s['unintended_total']):<16} "
        f"real_ignored={_fmt_ratio(s['real_ignored'], s['real_total']):<16} "
        f"route_acc={_fmt_ratio(s['real_route_correct'], s['real_total']):<16} "
        f"p50={_fmt_ms(s['latency_p50_ms']):<8} p95={_fmt_ms(s['latency_p95_ms']):<8} "
        f"calls={calls} errs={s['errors']}"
    ]
    if show_ids and s["real_ignored_ids"]:
        lines.append(f"    wrongly_ignored_ids ({arm}): {', '.join(s['real_ignored_ids'])}")
    return lines


def format_report(summary: dict[str, Any]) -> str:
    """Format a readable report covering today's thresholds, sweep, tune->holdout, and private aggregates."""
    tw = summary["wake_threshold"]
    tf = summary["followup_threshold"]
    lines = [f"Addressed experiment report (today: wake<{tw:.2f}, followup<{tf:.2f}; integrated uses p_unint > 1-t)"]
    for entry in summary["results"].values():
        model, arm = entry["model"], entry["arm"]
        lines.append(f"\n=== model={model} arm={arm} ===")
        pub = entry["public"]
        if pub is not None:
            today = pub["today"]
            lines.append("Public (today thresholds):")
            for k in ("all", "wake", "followup", "hard"):
                lines.extend(_fmt_slice_line(k, today[k], arm=arm, show_ids=(k == "all")))
            tt = pub["tuned_thresholds"]
            if pub["tune"] is not None:
                lines.append(f"Public tune->holdout (tuned on tune: wake<{tt['wake']:.2f}, followup<{tt['followup']:.2f}):")
                lines.extend(_fmt_slice_line("tune", pub["tune"]["all"], arm=arm, show_ids=False))
            if pub["holdout_today"] is not None:
                lines.extend(_fmt_slice_line("holdout_today", pub["holdout_today"]["all"], arm=arm, show_ids=True))
            if pub["holdout_tuned"] is not None:
                lines.extend(_fmt_slice_line("holdout_tuned", pub["holdout_tuned"]["all"], arm=arm, show_ids=True))
            lines.append("Sweep (uniform threshold t on public all):")
            for pt in pub["sweep"]:
                t = pt["wake_threshold"]
                t_label = f"t={t:.2f}" if arm not in INTEGRATED_ARMS else f"t={t:.2f}(u>{1.0 - t:.2f})"
                lines.extend(_fmt_slice_line(t_label, pt, arm=arm, show_ids=False))
        priv = entry["private"]
        if priv is not None:
            lines.append("Private (aggregates only; ids withheld):")
            lines.extend(_fmt_slice_line("today", priv["today"]["all"], arm=arm, show_ids=False))
            lines.extend(_fmt_slice_line("tuned", priv["tuned"]["all"], arm=arm, show_ids=False))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report metrics from an evals/addressed JSONL log.")
    parser.add_argument("results", type=Path, help="Path to appended JSONL results file")
    parser.add_argument("--wake-threshold", type=float, default=DEFAULT_WAKE_THRESHOLD)
    parser.add_argument("--followup-threshold", type=float, default=DEFAULT_FOLLOWUP_THRESHOLD)
    parser.add_argument("--max-tune-real-ignored-rate", type=float, default=0.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = load_results(args.results)
    summary = summarize(
        rows,
        wake_threshold=args.wake_threshold,
        followup_threshold=args.followup_threshold,
        max_tune_real_ignored_rate=args.max_tune_real_ignored_rate,
    )
    print(format_report(summary))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
