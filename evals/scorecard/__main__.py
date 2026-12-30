"""CLI for the general-household scorecard (``python -m evals.scorecard``)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from checks import privacy_scan as ps
from evals.scorecard.compare import build_rows, format_markdown, format_terminal
from evals.scorecard.producers import git_commit, produce_all
from evals.scorecard.schema import DEFAULT_DIR, METRICS, METRIC_ORDER, ScorecardError, commit_exists, load_dir, validate_result, write_result

_NO_NAMES_LINE = "note: no privacy names list found; household name check was skipped."


def _warn_if_no_names() -> None:
    if ps.load_names() is None:
        print(_NO_NAMES_LINE, file=sys.stderr)


def _parse_parts(items: Sequence[str]) -> dict[str, float] | None:
    if not items:
        return None
    parts: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ScorecardError(f"--part must be NAME=NUMBER, got {item!r}")
        name, raw = item.split("=", 1)
        try:
            parts[name] = int(raw) if raw.lstrip("-").isdigit() else float(raw)
        except ValueError as exc:
            raise ScorecardError(f"--part {name!r} value must be a number, got {raw!r}") from exc
    return parts


def _parse_value(raw: str) -> float | None:
    if raw.strip().lower() in ("none", "null"):
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ScorecardError(f"--value must be a number or 'null', got {raw!r}") from exc


def _cmd_show(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.scorecard")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--date")
    ap.add_argument("--compare")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    by_date = load_dir(args.dir, require_commit=False)
    dates = sorted(by_date)
    date = args.date if args.date is not None else (dates[-1] if dates else None)
    cmp = args.compare if args.compare is not None else (([d for d in dates if d < date][-1:] or [None])[0] if date else None)
    cur_commits = {r.commit for r in by_date.get(date or "", {}).values()}
    missing = frozenset(sha for sha in cur_commits if not commit_exists(sha))
    rows = build_rows(by_date, date, cmp, missing_commits=missing)
    if args.as_json:
        print(json.dumps({
            "date": date, "compare": cmp,
            "rows": [{"metric": r.spec.id, "value": r.current.value if r.current else None, "n": r.current.n if r.current else 0,
                      "stage": r.current.stage if r.current else None, "method": r.current.method if r.current else None,
                      "change": r.change, "limits": r.current.limits if r.current else f"Not measured: {r.spec.how_to_measure}",
                      "parts": r.current.parts if r.current else None, "commit_unreachable": r.commit_missing} for r in rows],
        }, indent=2))
    else:
        print(format_markdown(rows, date=date, compare_date=cmp) if args.markdown else format_terminal(rows, date=date, compare_date=cmp))
    return 0


def _cmd_add(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.scorecard add")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--metric", required=True, choices=METRIC_ORDER)
    ap.add_argument("--value", required=True)
    ap.add_argument("--unit")
    ap.add_argument("--better", choices=("lower", "higher"))
    ap.add_argument("--n", required=True, type=float)
    ap.add_argument("--method", required=True)
    ap.add_argument("--stage")
    ap.add_argument("--cases-hash")
    ap.add_argument("--limits", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--commit")
    ap.add_argument("--date", required=True)
    ap.add_argument("--part", action="append", default=[])
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    spec = METRICS[args.metric]
    raw: dict[str, object] = {
        "metric": args.metric, "value": _parse_value(args.value), "unit": args.unit or spec.unit,
        "better": args.better or spec.better, "n": int(args.n) if args.n.is_integer() else args.n,
        "method": args.method, "limits": args.limits, "source": args.source,
        "commit": args.commit or git_commit(), "date": args.date,
    }
    for k, v in (("stage", args.stage), ("cases_hash", args.cases_hash), ("parts", _parse_parts(args.part))):
        if v is not None:
            raw[k] = v
    _warn_if_no_names()
    print(write_result(args.dir, validate_result(raw, source_name="add"), replace=args.replace))
    return 0


def _cmd_produce(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.scorecard produce")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--date")
    ap.add_argument("--commit")
    ap.add_argument("--only", nargs="+", choices=METRIC_ORDER)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args(argv)
    if args.write and not args.date:
        raise ScorecardError("--date is required with --write (never defaults to the baseline date)")
    date = args.date or dt.date.today().isoformat()
    _warn_if_no_names()
    results = produce_all(date=date, commit=args.commit, only=set(args.only) if args.only else None)
    if args.write:
        for res in results:
            write_result(args.out_dir, res, replace=args.replace)
    rows = build_rows({date: {r.metric: r for r in results}}, date, None)
    print(format_markdown(rows, date=date, compare_date=None) if args.markdown else format_terminal(rows, date=date, compare_date=None))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "add":
            return _cmd_add(args[1:])
        if args and args[0] == "produce":
            return _cmd_produce(args[1:])
        return _cmd_show(args[1:] if args and args[0] == "show" else args)
    except ScorecardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
