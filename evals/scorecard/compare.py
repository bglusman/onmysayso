"""Statistical comparison and table rendering for the scorecard."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evals.scorecard.schema import HH_BUCKETS, METRIC_SPECS, PERSON_BUCKETS, MetricSpec, Result

_Z95 = 1.959963984540054
_BUCKETS = HH_BUCKETS + PERSON_BUCKETS


@dataclass(frozen=True)
class Row:
    spec: MetricSpec
    current: Result | None
    previous: Result | None
    change: str
    commit_missing: bool = False


def wilson_interval(rate: float, n: float, z: float = _Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, rate))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def poisson_rate_interval(per_hour: float, seconds: float, z: float = _Z95) -> tuple[float, float]:
    if seconds <= 0:
        return (0.0, math.inf)
    t_hr = seconds / 3600.0
    k = max(0.0, per_hour * t_hr)
    if k == 0.0:
        return (0.0, -math.log(0.025) / t_hr)
    z2 = z * z
    center, half = k + z2 / 2.0, z * math.sqrt(k + z2 / 4.0)
    return (max(0.0, center - half) / t_hr, (center + half) / t_hr)


def _interval(spec: MetricSpec, res: Result) -> tuple[float, float] | None:
    assert res.value is not None
    if spec.kind == "rate":
        return wilson_interval(res.value, res.n)
    if spec.kind == "per_hour":
        return poisson_rate_interval(res.value, res.n)
    return (res.parts["ci_low"], res.parts["ci_high"]) if res.parts and "ci_low" in res.parts else None


def format_value(spec: MetricSpec, res: Result | None) -> str:
    if res is None or res.value is None:
        return "not measured"
    val = f"{res.value * 100:.1f}%" if spec.kind == "rate" else (f"{res.value:.2f}/h" if spec.kind == "per_hour" else f"{res.value:.2f} {res.unit}")
    return f"{val} ({res.stage})" if res.stage else val


def format_n(spec: MetricSpec, res: Result | None) -> str:
    if res is None or res.value is None:
        return "—"
    n_val = int(res.n) if float(res.n).is_integer() else round(res.n, 1)
    return f"{n_val} s" if spec.kind == "per_hour" else str(n_val)


def compare_change(spec: MetricSpec, current: Result | None, previous: Result | None) -> str:
    if previous is None:
        return "—"
    if current is None or current.value is None or previous.value is None:
        return "not measured"
    if current.unit != previous.unit or current.method != previous.method or current.stage != previous.stage:
        return "measured differently"
    if spec.kind == "rate" and (current.cases_hash is None or previous.cases_hash is None):
        return "measured differently"
    if current.cases_hash != previous.cases_hash:
        return "measured differently"
    if current.n <= 0 or previous.n <= 0:
        return "cannot tell at this n"
    cur_iv, prev_iv = _interval(spec, current), _interval(spec, previous)
    if cur_iv is None or prev_iv is None:
        return "no interval"
    if cur_iv[0] <= prev_iv[1] and prev_iv[0] <= cur_iv[1]:
        return "cannot tell at this n"
    delta = current.value - previous.value
    better = (delta < 0) if spec.better == "lower" else (delta > 0)
    arrow, word = ("↑", "better") if better else ("↓", "worse")
    if spec.kind == "rate":
        return f"{arrow} {delta * 100:+.1f} pp ({word})"
    return f"{arrow} {delta:+.2f}/h ({word})" if spec.kind == "per_hour" else f"{arrow} {delta:+.2f} {current.unit} ({word})"


def _format_parts(parts: dict[str, float]) -> str:
    items: list[str] = []
    consumed: set[str] = set()
    for b in _BUCKETS:
        pk, tk = f"{b}_passed", f"{b}_total"
        if pk in parts and tk in parts:
            items.append(f"{b} {parts[pk]:g}/{parts[tk]:g}")
            consumed.update((pk, tk))
    items.extend(f"{k}={v:g}" for k, v in parts.items() if k not in consumed)
    return ", ".join(items)


def _limit_text(spec: MetricSpec, cur: Result | None, *, commit_missing: bool = False) -> str:
    if cur is None:
        return f"Not measured: {spec.how_to_measure}"
    text = f"{cur.limits} (to measure: {spec.how_to_measure})" if cur.value is None else cur.limits
    if spec.kind == "per_hour" and cur.value == 0.0 and cur.n > 0:
        text = f"{text} (95% upper bound {poisson_rate_interval(0.0, cur.n)[1]:.1f}/h)"
    if cur.parts:
        text = f"{text} [{_format_parts(cur.parts)}]"
    if commit_missing:
        text = f"{text} [commit {cur.commit} unreachable]"
    return text


def build_rows(
    by_date: dict[str, dict[str, Result]], date: str | None, compare_date: str | None,
    *, missing_commits: frozenset[str] = frozenset(),
) -> list[Row]:
    cur, prev = by_date.get(date or "", {}), by_date.get(compare_date or "", {})
    return [
        Row(
            s, cur.get(s.id), prev.get(s.id) if compare_date else None,
            compare_change(s, cur.get(s.id), prev.get(s.id) if compare_date else None),
            commit_missing=(r := cur.get(s.id)) is not None and r.commit in missing_commits,
        )
        for s in METRIC_SPECS
    ]


def format_terminal(rows: list[Row], *, date: str | None, compare_date: str | None) -> str:
    table = [(r.spec.label, format_value(r.spec, r.current), format_n(r.spec, r.current), r.change, _limit_text(r.spec, r.current, commit_missing=r.commit_missing)) for r in rows]
    w = [max(len(h), *(len(t[i]) for t in table)) for i, h in enumerate(("Metric", "Value", "n", "Change"))]
    lines = [
        f"Scorecard: {date or 'none'}" + (f" vs {compare_date}" if compare_date else ""),
        "Arrows: ↑ better, ↓ worse (95% interval overlap => cannot tell at this n)" if compare_date else "No earlier date to compare.",
        "",
        f"{'Metric':<{w[0]}}  {'Value':<{w[1]}}  {'n':<{w[2]}}  {'Change':<{w[3]}}  Limits",
        f"{'-' * w[0]}  {'-' * w[1]}  {'-' * w[2]}  {'-' * w[3]}  ------",
    ]
    return "\n".join([*lines, *(f"{m:<{w[0]}}  {v:<{w[1]}}  {n:<{w[2]}}  {c:<{w[3]}}  {lim}" for m, v, n, c, lim in table)])


def format_markdown(rows: list[Row], *, date: str | None, compare_date: str | None) -> str:
    esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
    lines = [f"## Scorecard: {date or 'none'}" + (f" (vs {compare_date})" if compare_date else ""), ""]
    if compare_date:
        lines += ["Arrows: ↑ better, ↓ worse (`cannot tell at this n` when 95% intervals overlap).", ""]
    lines += ["| Metric | Value | n | Change | Limits |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {esc(r.spec.label)} | {esc(format_value(r.spec, r.current))} | {esc(format_n(r.spec, r.current))} | {esc(r.change)} | {esc(_limit_text(r.spec, r.current, commit_missing=r.commit_missing))} |")
    return "\n".join(lines)
