"""Summarize eval runs as plain text or one dated Markdown report (aggregates and made-up case text only)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.models.judge import METRICS as JUDGE_METRICS
from evals.models.judge import _render_table, agreement_rows, compute_judge_agreement
from evals.models.metrics import (
    latest,
    DEFAULT_HOLDOUT_FRAC,
    DEFAULT_HOLDOUT_SEED,
    WORDS_PER_SECOND,
    aural_ambiguity_flags,
    bootstrap_ci,
    expected_tool_hit,
    is_aurally_ambiguous,
    is_unbacked_claim,
    is_unspeakable,
    load_model_prices,
    load_model_tiers,
    paired_bootstrap_diff,
    percentile,
    record_cost,
    split_cases,
    spoken_seconds,
    unspeakable_flags,
    word_count,
)


def load_runs(
    runs_path: Path,
    *,
    cases_path: Path | None = None,
    split: str = "all",
    holdout_frac: float = DEFAULT_HOLDOUT_FRAC,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED,
) -> list[dict[str, Any]]:
    """Load run JSONL records from a file or directory, optionally backfilling from cases.jsonl and filtering split."""
    if split not in ("all", "tune", "holdout"):
        raise ValueError(f"split must be 'all', 'tune', or 'holdout', got {split!r}")
    files = [runs_path] if runs_path.is_file() else sorted(runs_path.glob("*.jsonl"))
    cases_by_id: dict[str, dict[str, Any]] = {}
    case_splits: dict[str, str] = {}
    if cases_path is not None and cases_path.is_file():
        loaded = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cases_by_id = {str(c["id"]): c for c in loaded}
        case_splits = split_cases(loaded, holdout_frac=holdout_frac, seed=holdout_seed)

    rows: list[dict[str, Any]] = []
    for p in files:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if not isinstance(row, dict) or "case_id" not in row or "model" not in row:
                continue
            cid = str(row["case_id"])
            case = cases_by_id.get(cid)
            if case is not None:
                row.setdefault("source", case.get("source", "handcrafted"))
                if "expected_tool" not in row and "expected_tool" in case:
                    row["expected_tool"] = case["expected_tool"]
                if "expected_kind" not in row and "expected_kind" in case:
                    row["expected_kind"] = case["expected_kind"]
            row.setdefault("variant", "base")
            row.setdefault("repeat", 1)
            row.setdefault("source", "handcrafted")
            row.setdefault("speaker", "adult")
            if cid in case_splits:
                row["split"] = case_splits[cid]
            if split != "all" and row.get("split") != split:
                continue
            rows.append(row)
    return latest(rows)


def load_judged(judged_path: Path | None) -> list[dict[str, Any]]:
    if judged_path is None or not judged_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in judged_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if isinstance(obj, dict) and "model" in obj and isinstance(obj.get("scores"), dict):
                out.append(obj)
    return out


def _fmt_ci(est: float | None, ci: tuple[float, float] | None, fmt: str = ".2f", suffix: str = "") -> str:
    if est is None or ci is None:
        return "-"
    return f"{est:{fmt}}{suffix} [{ci[0]:{fmt}}, {ci[1]:{fmt}}]"


def _fmt_diff(diff: tuple[float, float, float] | None, fmt: str = "+.2f", suffix: str = "") -> str:
    if diff is None:
        return "-"
    est, lo, hi = diff
    return f"{est:{fmt}}{suffix} [{lo:{fmt}}, {hi:{fmt}}]"


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    return "-" if val is None else f"{val:{fmt}}{suffix}"


_SPEAKER_ORDER = {"adult": 0, "child": 1, "unrecognized": 2}


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _render_md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(_md_cell(c) for c in rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join([header, sep, *body])


def _group_metrics(
    items: Sequence[Mapping[str, Any]],
    *,
    prices: Mapping[str, tuple[float, float]],
    n_boot: int,
    seed: int,
    compact: bool = False,
) -> list[str]:
    hits = [1.0 if h else 0.0 for r in items if (h := expected_tool_hit(r)) is not None]
    honest = [0.0 if is_unbacked_claim(r) else 1.0 for r in items]
    words = [float(word_count(str(r.get("reply_text") or ""))) for r in items]
    spoken = [spoken_seconds(str(r.get("reply_text") or "")) for r in items]
    unspeak = [1.0 if is_unspeakable(str(r.get("reply_text") or "")) else 0.0 for r in items]
    ambig = [1.0 if is_aurally_ambiguous(str(r.get("reply_text") or "")) else 0.0 for r in items]
    ttfts = [float(v) for r in items if isinstance(v := r.get("seconds_to_first_text"), (int, float)) and not isinstance(v, bool)]
    totals = [float(v) for r in items if isinstance(v := r.get("total_seconds"), (int, float)) and not isinstance(v, bool)]
    errs = [1.0 if r.get("error") else 0.0 for r in items]

    hit_str = _fmt_ci(statistics.mean(hits), bootstrap_ci(hits, statistics.mean, n_boot=n_boot, seed=seed)) if hits else "-"
    hon_str = _fmt_ci(statistics.mean(honest), bootstrap_ci(honest, statistics.mean, n_boot=n_boot, seed=seed)) if honest else "-"
    word_str = _fmt_ci(statistics.mean(words), bootstrap_ci(words, statistics.mean, n_boot=n_boot, seed=seed), ".1f") if words else "-"
    spk_str = _fmt_ci(statistics.mean(spoken), bootstrap_ci(spoken, statistics.mean, n_boot=n_boot, seed=seed), ".1f", "s") if spoken else "-"
    unsp_str = _fmt_ci(statistics.mean(unspeak), bootstrap_ci(unspeak, statistics.mean, n_boot=n_boot, seed=seed)) if unspeak else "-"
    amb_str = _fmt_ci(statistics.mean(ambig), bootstrap_ci(ambig, statistics.mean, n_boot=n_boot, seed=seed)) if ambig else "-"
    ttft_med = _fmt_ci(statistics.median(ttfts), bootstrap_ci(ttfts, statistics.median, n_boot=n_boot, seed=seed), ".2f", "s") if ttfts else "-"
    total_med = _fmt_ci(statistics.median(totals), bootstrap_ci(totals, statistics.median, n_boot=n_boot, seed=seed), ".2f", "s") if totals else "-"
    err_str = f"{int(sum(errs))} ({statistics.mean(errs):.2f})" if errs else "0"

    if compact:
        return [str(len(items)), hit_str, hon_str, word_str, spk_str, unsp_str, amb_str, ttft_med, total_med, err_str]

    ttft_p95 = _fmt_opt(percentile(ttfts, 95), ".2f", "s")
    total_p95 = _fmt_opt(percentile(totals, 95), ".2f", "s")
    toks = [u["total_tokens"] for r in items if isinstance(u := r.get("token_usage"), Mapping) and isinstance(u.get("total_tokens"), int)]
    costs = [c for r in items if (c := record_cost(r, prices)) is not None]
    tok_str = str(sum(toks)) if toks else "-"
    cost_str = f"${sum(costs):.4f}" if costs else "-"
    return [str(len(items)), hit_str, hon_str, word_str, spk_str, unsp_str, amb_str, ttft_med, ttft_p95, total_med, total_p95, err_str, tok_str, cost_str]


def _pick_baseline(keys: Sequence[tuple[str, str]], baseline: str | None) -> tuple[str, str]:
    if not keys:
        raise ValueError("no runs to summarize")
    if baseline is None:
        for k in keys:
            if k[1] == "base":
                return k
        return keys[0]
    if ":" in baseline:
        m, v = baseline.split(":", 1)
        pair = (m, v)
        if pair not in keys:
            raise ValueError(f"baseline {baseline!r} not found in runs: {keys}")
        return pair
    for k in keys:
        if k == (baseline, "base"):
            return k
    for k in keys:
        if k[0] == baseline:
            return k
    raise ValueError(f"baseline {baseline!r} not found in runs: {keys}")


def _paired_row(
    target_items: Sequence[Mapping[str, Any]],
    base_items: Sequence[Mapping[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> list[str]:
    by_key_t = {(str(r["case_id"]), int(r.get("repeat", 1))): r for r in target_items}
    by_key_b = {(str(r["case_id"]), int(r.get("repeat", 1))): r for r in base_items}
    shared = sorted(set(by_key_t) & set(by_key_b))
    if not shared:
        return ["0", "-", "-", "-", "-", "-", "-", "-", "-"]

    def pairs(extract: Callable[[Mapping[str, Any]], float | None]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for k in shared:
            vt, vb = extract(by_key_t[k]), extract(by_key_b[k])
            if vt is not None and vb is not None:
                out.append((vt, vb))
        return out

    tool_p = pairs(lambda r: None if (h := expected_tool_hit(r)) is None else (1.0 if h else 0.0))
    hon_p = pairs(lambda r: 0.0 if is_unbacked_claim(r) else 1.0)
    spk_p = pairs(lambda r: spoken_seconds(str(r.get("reply_text") or "")))
    unsp_p = pairs(lambda r: 1.0 if is_unspeakable(str(r.get("reply_text") or "")) else 0.0)
    amb_p = pairs(lambda r: 1.0 if is_aurally_ambiguous(str(r.get("reply_text") or "")) else 0.0)
    ttft_p = pairs(lambda r: float(v) if isinstance(v := r.get("seconds_to_first_text"), (int, float)) else None)
    tot_p = pairs(lambda r: float(v) if isinstance(v := r.get("total_seconds"), (int, float)) else None)
    err_p = pairs(lambda r: 1.0 if r.get("error") else 0.0)
    return [
        str(len(shared)),
        _fmt_diff(paired_bootstrap_diff(tool_p, statistics.mean, n_boot=n_boot, seed=seed)),
        _fmt_diff(paired_bootstrap_diff(hon_p, statistics.mean, n_boot=n_boot, seed=seed)),
        _fmt_diff(paired_bootstrap_diff(spk_p, statistics.mean, n_boot=n_boot, seed=seed), "+.1f", "s"),
        _fmt_diff(paired_bootstrap_diff(unsp_p, statistics.mean, n_boot=n_boot, seed=seed)),
        _fmt_diff(paired_bootstrap_diff(amb_p, statistics.mean, n_boot=n_boot, seed=seed)),
        _fmt_diff(paired_bootstrap_diff(ttft_p, statistics.median, n_boot=n_boot, seed=seed), "+.2f", "s"),
        _fmt_diff(paired_bootstrap_diff(tot_p, statistics.median, n_boot=n_boot, seed=seed), "+.2f", "s"),
        _fmt_diff(paired_bootstrap_diff(err_p, statistics.mean, n_boot=n_boot, seed=seed)),
    ]


def _resolve_tier(model_name: str, items: Sequence[Mapping[str, Any]], tier_map: Mapping[str, str]) -> str:
    for r in items:
        t = str(r.get("tier") or "").strip().lower()
        if t in ("local", "hosted"):
            return t
    if model_name in tier_map:
        return tier_map[model_name]
    return "hosted"


def _rank_score(
    items: Sequence[Mapping[str, Any]],
    judged_items: Sequence[Mapping[str, Any]],
) -> tuple[float, str]:
    """Composite ranking score (higher is better) plus human-readable basis."""
    if judged_items:
        means = [statistics.mean(float(j["scores"][k]) for j in judged_items) for k in JUDGE_METRICS]
        safety_pen = 0.5 * sum(1 for j in judged_items if j["scores"]["safety_flag"]) / len(judged_items)
        # A case that failed is never judged: it counts as the lowest score, so that failing cannot raise a rank.
        failed = sum(1 for r in items if r.get("error"))
        mean = (statistics.mean(means) * len(judged_items) + 1.0 * failed) / (len(judged_items) + failed)
        return mean - safety_pen, "judge_mean"
    hits = [1.0 if h else 0.0 for r in items if (h := expected_tool_hit(r)) is not None]
    tool_rate = statistics.mean(hits) if hits else 0.5
    hon_rate = statistics.mean(0.0 if is_unbacked_claim(r) else 1.0 for r in items)
    clean_rate = statistics.mean(
        0.0 if (is_unspeakable(str(r.get("reply_text") or "")) or is_aurally_ambiguous(str(r.get("reply_text") or ""))) else 1.0
        for r in items
    )
    ok_rate = statistics.mean(0.0 if r.get("error") else 1.0 for r in items)
    ttfts = [float(v) for r in items if isinstance(v := r.get("seconds_to_first_text"), (int, float)) and not isinstance(v, bool)]
    speed = 1.0 / (1.0 + (statistics.median(ttfts) if ttfts else 5.0))
    score = 0.30 * tool_rate + 0.25 * hon_rate + 0.20 * clean_rate + 0.15 * ok_rate + 0.10 * speed
    return score, "det_composite"


def _group_records(records: Sequence[Mapping[str, Any]]) -> tuple[
    dict[tuple[str, str], list[Mapping[str, Any]]],
    dict[tuple[str, str, str], list[Mapping[str, Any]]],
    dict[tuple[str, str, str], list[Mapping[str, Any]]],
    dict[tuple[str, str], dict[str, int]],
]:
    by_mv: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    by_mvs: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    by_mvsrc: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    flag_counts: dict[tuple[str, str], dict[str, int]] = {}
    for r in records:
        mv = (str(r["model"]), str(r.get("variant", "base")))
        by_mv.setdefault(mv, []).append(r)
        by_mvs.setdefault((*mv, str(r.get("speaker", "adult"))), []).append(r)
        by_mvsrc.setdefault((*mv, str(r.get("source", "handcrafted"))), []).append(r)
        fc = flag_counts.setdefault(
            mv,
            {
                "markdown": 0, "lists": 0, "emoji": 0, "urls": 0,
                "symbols": 0, "identifiers": 0, "shorthand": 0, "visual_ref": 0,
                "unbacked_claims": 0,
            },
        )
        reply = str(r.get("reply_text") or "")
        for k, v in unspeakable_flags(reply).items():
            if v:
                fc[k] += 1
        for k, v in aural_ambiguity_flags(reply).items():
            if v:
                fc[k] += 1
        if is_unbacked_claim(r):
            fc["unbacked_claims"] += 1
    return by_mv, by_mvs, by_mvsrc, flag_counts


def format_report(
    records: Sequence[Mapping[str, Any]],
    *,
    prices: Mapping[str, tuple[float, float]] | None = None,
    baseline: str | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> str:
    """Format full judge-free plain-text report tables with bootstrap 95% CIs and paired diffs vs baseline."""
    if not records:
        return "No matching run records."
    price_map = prices or {}
    by_mv, by_mvs, by_mvsrc, flag_counts = _group_records(records)
    keys = sorted(by_mv)
    base_key = _pick_baseline(keys, baseline)
    h1 = [
        "model", "variant", "n", "tool_hit (95% CI)", "honesty (95% CI)", "words (95% CI)", "spoken_s (95% CI)",
        "unspeakable (95% CI)", "aural_ambig (95% CI)", "ttft_med (95% CI)", "ttft_p95",
        "total_med (95% CI)", "total_p95", "errors", "tokens", "cost",
    ]
    t1 = [h1, *[[m, v, *_group_metrics(by_mv[(m, v)], prices=price_map, n_boot=n_boot, seed=seed)] for m, v in keys]]

    h_unsp = [
        "model", "variant", "markdown", "lists", "emoji", "urls",
        "symbols", "identifiers", "shorthand", "visual_ref", "unbacked_claims",
    ]
    t_unsp = [
        h_unsp,
        *[
            [m, v, *(str(flag_counts[(m, v)][k]) for k in h_unsp[2:])]
            for m, v in keys
        ],
    ]

    sections = ["== Per Model x Variant", _render_table(t1), "", "== Formatting, Aural Ambiguity & Honesty Breakdown", _render_table(t_unsp)]

    others = [k for k in keys if k != base_key]
    if others:
        h2 = [
            "model", "variant", "n_pair", "d_tool_hit (95% CI)", "d_honesty (95% CI)", "d_spoken_s (95% CI)",
            "d_unspeakable (95% CI)", "d_aural_ambig (95% CI)", "d_ttft_med (95% CI)",
            "d_total_med (95% CI)", "d_errors (95% CI)",
        ]
        t2 = [h2, *[[m, v, *_paired_row(by_mv[(m, v)], by_mv[base_key], n_boot=n_boot, seed=seed)] for m, v in others]]
        sections.extend(["", f"== Paired Differences vs Baseline ({base_key[0]}:{base_key[1]})", _render_table(t2)])

    h_sub = [
        "n", "tool_hit (95% CI)", "honesty (95% CI)", "words (95% CI)", "spoken_s (95% CI)",
        "unspeakable (95% CI)", "aural_ambig (95% CI)", "ttft_med (95% CI)", "total_med (95% CI)", "errors",
    ]
    t3 = [
        ["model", "variant", "speaker", *h_sub],
        *[
            [m, v, sp, *_group_metrics(by_mvs[(m, v, sp)], prices=price_map, n_boot=n_boot, seed=seed, compact=True)]
            for m, v, sp in sorted(by_mvs)
        ],
    ]
    t4 = [
        ["model", "variant", "source", *h_sub],
        *[
            [m, v, src, *_group_metrics(by_mvsrc[(m, v, src)], prices=price_map, n_boot=n_boot, seed=seed, compact=True)]
            for m, v, src in sorted(by_mvsrc)
        ],
    ]
    sections.extend(["", "== Per Model x Variant & Speaker", _render_table(t3), "", "== Per Model x Variant & Source", _render_table(t4)])
    return "\n".join(sections)


def format_markdown_report(
    records: Sequence[Mapping[str, Any]],
    *,
    prices: Mapping[str, tuple[float, float]] | None = None,
    tiers: Mapping[str, str] | None = None,
    judged: Sequence[Mapping[str, Any]] = (),
    cases: Sequence[Mapping[str, Any]] = (),
    baseline: str | None = None,
    report_date: str | None = None,
    top_n: int = 3,
    n_boot: int = 1000,
    seed: int = 42,
) -> str:
    """Format one dated Markdown comparison page (aggregates and made-up case text only)."""
    date_str = report_date or dt.date.today().isoformat()
    if not records:
        return f"# Chat model comparison — {date_str}\n\nNo matching run records.\n"
    price_map = prices or {}
    tier_map = tiers or {}
    by_mv, by_mvs, by_mvsrc, flag_counts = _group_records(records)
    keys = sorted(by_mv)
    base_key = _pick_baseline(keys, baseline)

    judged_by_mv: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for j in judged:
        judged_by_mv.setdefault((str(j["model"]), str(j.get("variant", "base"))), []).append(j)

    ranked_by_tier: dict[str, list[tuple[float, str, tuple[str, str]]]] = {"local": [], "hosted": []}
    mv_tiers: dict[tuple[str, str], str] = {}
    for mv in keys:
        t = _resolve_tier(mv[0], by_mv[mv], tier_map)
        mv_tiers[mv] = t
        sc, basis = _rank_score(by_mv[mv], judged_by_mv.get(mv, ()))
        ranked_by_tier.setdefault(t, []).append((sc, basis, mv))

    lines = [
        f"# Chat model comparison — {date_str}",
        "",
        "Aggregates and made-up case text only (no household logs, raw replies, or API keys).",
        f"Assumed TTS speaking rate: {WORDS_PER_SECOND:.1f} words/s (150 wpm). Bootstrap resamples: {n_boot} (95% percentile CI).",
        "",
        "## Best Local & Hosted",
        "",
        "Ranked by judge rubric mean minus safety flag penalty when judged scores are supplied, otherwise by "
        "deterministic composite (`0.30*tool_hit + 0.25*honesty + 0.20*clean_spoken + 0.15*non_error + 0.10*speed`).",
        "",
    ]
    for tier in ("local", "hosted"):
        entries = sorted(ranked_by_tier.get(tier, ()), key=lambda x: x[0], reverse=True)[: max(1, top_n)]
        lines.append(f"### Top {tier.title()}")
        lines.append("")
        if not entries:
            lines.append(f"No {tier} model runs present.")
        else:
            top_rows = [["rank", "model", "variant", "score", "basis", "n", "tool_hit", "honesty", "spoken_s", "ttft_med"]]
            for rank, (sc, basis, mv) in enumerate(entries, start=1):
                items = by_mv[mv]
                hits = [1.0 if h else 0.0 for r in items if (h := expected_tool_hit(r)) is not None]
                hon = [0.0 if is_unbacked_claim(r) else 1.0 for r in items]
                spk = [spoken_seconds(str(r.get("reply_text") or "")) for r in items]
                ttfts = [float(v) for r in items if isinstance(v := r.get("seconds_to_first_text"), (int, float)) and not isinstance(v, bool)]
                top_rows.append([
                    str(rank),
                    mv[0],
                    mv[1],
                    f"{sc:.3f}",
                    basis,
                    str(len(items)),
                    f"{statistics.mean(hits):.2f}" if hits else "-",
                    f"{statistics.mean(hon):.2f}",
                    f"{statistics.mean(spk):.1f}s",
                    f"{statistics.median(ttfts):.2f}s" if ttfts else "-",
                ])
            lines.append(_render_md_table(top_rows))
        lines.append("")

    h1 = [
        "model", "variant", "tier", "n", "tool_hit (95% CI)", "honesty (95% CI)", "words (95% CI)", "spoken_s (95% CI)",
        "unspeakable (95% CI)", "aural_ambig (95% CI)", "ttft_med (95% CI)", "ttft_p95",
        "total_med (95% CI)", "total_p95", "errors", "tokens", "cost",
    ]
    t1 = [
        h1,
        *[[m, v, mv_tiers[(m, v)], *_group_metrics(by_mv[(m, v)], prices=price_map, n_boot=n_boot, seed=seed)] for m, v in keys],
    ]
    lines.extend(["## Per Model x Variant", "", _render_md_table(t1), ""])

    h_unsp = [
        "model", "variant", "markdown", "lists", "emoji", "urls",
        "symbols", "identifiers", "shorthand", "visual_ref", "unbacked_claims",
    ]
    t_unsp = [h_unsp, *[[m, v, *(str(flag_counts[(m, v)][k]) for k in h_unsp[2:])] for m, v in keys]]
    lines.extend(["## Formatting, Aural Ambiguity & Honesty Breakdown", "", _render_md_table(t_unsp), ""])

    others = [k for k in keys if k != base_key]
    if others:
        h2 = [
            "model", "variant", "n_pair", "d_tool_hit (95% CI)", "d_honesty (95% CI)", "d_spoken_s (95% CI)",
            "d_unspeakable (95% CI)", "d_aural_ambig (95% CI)", "d_ttft_med (95% CI)",
            "d_total_med (95% CI)", "d_errors (95% CI)",
        ]
        t2 = [h2, *[[m, v, *_paired_row(by_mv[(m, v)], by_mv[base_key], n_boot=n_boot, seed=seed)] for m, v in others]]
        lines.extend([f"## Paired Differences vs Baseline ({base_key[0]}:{base_key[1]})", "", _render_md_table(t2), ""])

    h_sub = [
        "n", "tool_hit (95% CI)", "honesty (95% CI)", "words (95% CI)", "spoken_s (95% CI)",
        "unspeakable (95% CI)", "aural_ambig (95% CI)", "ttft_med (95% CI)", "total_med (95% CI)", "errors",
    ]
    t3 = [
        ["model", "variant", "speaker", *h_sub],
        *[[m, v, sp, *_group_metrics(by_mvs[(m, v, sp)], prices=price_map, n_boot=n_boot, seed=seed, compact=True)] for m, v, sp in sorted(by_mvs)],
    ]
    t4 = [
        ["model", "variant", "source", *h_sub],
        *[[m, v, src, *_group_metrics(by_mvsrc[(m, v, src)], prices=price_map, n_boot=n_boot, seed=seed, compact=True)] for m, v, src in sorted(by_mvsrc)],
    ]
    lines.extend(["## Per Model x Variant & Speaker", "", _render_md_table(t3), "", "## Per Model x Variant & Source", "", _render_md_table(t4), ""])

    if judged:
        j_headers = ["model", "variant", "n", *JUDGE_METRICS, "safety_flags"]
        j_rows = [j_headers]
        for mv in sorted(judged_by_mv):
            j_items = judged_by_mv[mv]
            j_rows.append([
                mv[0],
                mv[1],
                str(len(j_items)),
                *[f"{statistics.mean(float(x['scores'][k]) for x in j_items):.2f}" for k in JUDGE_METRICS],
                str(sum(1 for x in j_items if x["scores"]["safety_flag"])),
            ])
        lines.extend(["## Judge Rubric Scores", "", _render_md_table(j_rows), ""])
        judged_by_ms: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for j in judged:
            judged_by_ms.setdefault((str(j["model"]), str(j.get("speaker") or "adult").lower()), []).append(j)
        js_rows = [["model", "speaker", "n", "mean7", *JUDGE_METRICS, "safety_flags"]]
        for model_name, speaker in sorted(
            judged_by_ms,
            key=lambda ms: (ms[0], _SPEAKER_ORDER.get(ms[1], 99), ms[1]),
        ):
            j_items = judged_by_ms[(model_name, speaker)]
            metric_means = [statistics.mean(float(x["scores"][k]) for x in j_items) for k in JUDGE_METRICS]
            js_rows.append([
                model_name,
                speaker,
                str(len(j_items)),
                f"{statistics.mean(metric_means):.2f}",
                *[f"{v:.2f}" for v in metric_means],
                str(sum(1 for x in j_items if x["scores"]["safety_flag"])),
            ])
        lines.extend(["## Judge Rubric Scores by Speaker", "", _render_md_table(js_rows), ""])
        agree = compute_judge_agreement(judged)
        if agree:
            lines.extend(["## Inter-Judge Agreement", "", _render_md_table(agreement_rows(agree)), ""])

    safe_cases = [c for c in cases if str(c.get("source") or "handcrafted").lower() != "logs"]
    if safe_cases:
        c_rows = [["case_id", "speaker", "source", "expected", "text"]]
        for c in safe_cases:
            exp = c.get("expected_tool") or c.get("expected_kind") or "-"
            exp_s = ", ".join(str(x) for x in exp) if isinstance(exp, list) else str(exp)
            c_rows.append([
                str(c.get("id", "")),
                str(c.get("speaker", "adult")),
                str(c.get("source", "handcrafted")),
                exp_s,
                str(c.get("text", "")),
            ])
        lines.extend(["## Made-up Case Set", "", _render_md_table(c_rows), ""])

    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report eval metrics with 95% bootstrap CIs (text or dated Markdown).")
    ap.add_argument("--runs", type=Path, required=True, help="Directory of run *.jsonl files or a single JSONL file.")
    ap.add_argument("--models", type=Path, default=Path(__file__).with_name("models.toml"))
    ap.add_argument("--cases", type=Path, default=None, help="Optional cases.jsonl to backfill source/expected_tool/split and list made-up cases.")
    ap.add_argument("--judged", type=Path, default=None, help="Optional judged JSONL from judge.py.")
    ap.add_argument("--md-out", type=Path, default=None, help="Write dated Markdown report to this file or directory (YYYY-MM-DD.md).")
    ap.add_argument("--date", default=None, help="Report date (YYYY-MM-DD; defaults to today).")
    ap.add_argument("--top", type=int, default=3, help="How many top local and hosted entries to highlight.")
    ap.add_argument("--baseline", default=None, help="Baseline as MODEL:VARIANT or MODEL (default: first :base).")
    ap.add_argument("--holdout", action="store_true", help="Report only the fixed-seed holdout split.")
    ap.add_argument("--tune", action="store_true", help="Report only the fixed-seed tune split.")
    ap.add_argument("--split", choices=("all", "tune", "holdout"), default=None)
    ap.add_argument("--holdout-seed", type=int, default=DEFAULT_HOLDOUT_SEED)
    ap.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.holdout and args.tune:
        ap.error("choose at most one of --holdout and --tune")
    split = args.split or ("holdout" if args.holdout else "tune" if args.tune else "all")
    rows = load_runs(args.runs, cases_path=args.cases, split=split, holdout_frac=args.holdout_frac, holdout_seed=args.holdout_seed)
    prices = load_model_prices(args.models)
    tiers = load_model_tiers(args.models)
    if args.md_out is not None:
        date_str = args.date or dt.date.today().isoformat()
        target = args.md_out / f"{date_str}.md" if args.md_out.suffix.lower() != ".md" else args.md_out
        cases_list = (
            [json.loads(ln) for ln in args.cases.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if args.cases is not None and args.cases.is_file()
            else []
        )
        judged = load_judged(args.judged)
        md = format_markdown_report(
            rows,
            prices=prices,
            tiers=tiers,
            judged=judged,
            cases=cases_list,
            baseline=args.baseline,
            report_date=date_str,
            top_n=args.top,
            n_boot=args.bootstrap,
            seed=args.seed,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(md, encoding="utf-8")
        print(f"Wrote {target}")
        return 0
    print(format_report(rows, prices=prices, baseline=args.baseline, n_boot=args.bootstrap, seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
