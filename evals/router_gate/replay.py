"""Offline replay and regression/staleness checks for the CI skill-router gate."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.router_gate.common import (
    DEFAULT_BASELINE, DEFAULT_RECORDING, MAX_REGRESSION_CASES, MAX_STALE_DAYS, RECORD_COMMAND,
    build_registry, compute_cases_hash, default_decision, expected_request_hash, request_hash, route_turn,
)
import household.skill_router as _skill_router
from household.policy import TurnDecision
from household.skill_router import SkillRouter
from household.skill_spec import NONE_OPTION, SkillRegistry

STALE_WARNING = f"recording is stale: run {RECORD_COMMAND}"
NOTE_COMMAND = ".venv/bin/python -m evals.router_gate.replay --note-stale"


@dataclass(frozen=True)
class SourceStats:
    n: int
    skill_n: int
    skill_hits: int
    none_n: int
    wrong_starts: int

    @property
    def misses(self) -> int: return self.skill_n - self.skill_hits
    @property
    def skill_hit_rate(self) -> float: return self.skill_hits / self.skill_n if self.skill_n else 0.0
    @property
    def wrong_start_rate(self) -> float: return self.wrong_starts / self.none_n if self.none_n else 0.0


@dataclass(frozen=True)
class RowOutcome:
    id: str
    source: str
    expected: str
    actual: str
    stale: bool
    text: str


@dataclass(frozen=True)
class ReplaySummary:
    n: int
    skill_n: int
    skill_hits: int
    none_n: int
    wrong_starts: int
    stale: int
    age_days: int
    stale_since: str | None
    recorded_at: str | None
    model: str
    synthetic: bool
    cases_hash: str
    by_source: dict[str, SourceStats]
    rows: tuple[RowOutcome, ...] = ()
    failures: tuple[dict[str, Any], ...] = ()

    @property
    def misses(self) -> int: return self.skill_n - self.skill_hits
    @property
    def correct(self) -> int: return self.skill_hits + (self.none_n - self.wrong_starts)
    @property
    def skill_hit_rate(self) -> float: return self.skill_hits / self.skill_n if self.skill_n else 0.0
    @property
    def wrong_start_rate(self) -> float: return self.wrong_starts / self.none_n if self.none_n else 0.0
    @property
    def noop_rate(self) -> float: return self.none_n / self.n if self.n else 0.0
    @property
    def own_n(self) -> int: return self.by_source["own"].n if "own" in self.by_source else 0

    def to_baseline_dict(self, *, licence: str) -> dict[str, Any]:
        return {
            "n": self.n, "skill_n": self.skill_n, "skill_hits": self.skill_hits,
            "none_n": self.none_n, "wrong_starts": self.wrong_starts, "misses": self.misses,
            "missed_skill_ids": sorted(r.id for r in self.rows if r.expected != NONE_OPTION and r.actual != r.expected),
            "wrong_start_ids": sorted(r.id for r in self.rows if r.expected == NONE_OPTION and r.actual != NONE_OPTION),
            "cases_hash": self.cases_hash, "recorded_at": self.recorded_at,
            "model": self.model, "synthetic": self.synthetic, "licence": licence,
        }


def load_recording(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a recording JSONL; latest record per case ``id`` wins."""
    meta: dict[str, Any] = {}
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object")
        if row.get("_meta"):
            meta.update(row)
            continue
        cid = str(row["id"])
        if cid not in by_id:
            order.append(cid)
        by_id[cid] = row
    return meta, [by_id[cid] for cid in order]


def load_baseline(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: baseline must be a JSON object")
    return data


def _parse_date(raw: Any) -> dt.date | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return dt.date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def load_stale_since(path: Path) -> dt.date | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return _parse_date(data.get("since")) if isinstance(data, dict) else None


def write_stale_since(path: Path, since: dt.date, *, stale: int, total: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"since": since.isoformat(), "stale": stale, "total": total}, indent=2) + "\n", encoding="utf-8")
    return path


class _ReplayClient:
    """Feeds one recorded probability map to ``SkillRouter`` without any network call."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        self._record = record
        self.called = self.stale = False

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        self.called = True
        cur_hash = request_hash(model, state, instructions, options)
        probs = self._record.get("probs")
        if cur_hash != self._record.get("request_hash") or model != self._record.get("model") or not isinstance(probs, Mapping):
            self.stale = True
            raw = probs if isinstance(probs, Mapping) else {}
            return {k: float(raw.get(k, 0.0)) for k in options}, None, 0.0
        return {k: float(v) for k, v in probs.items()}, None, 0.0


def replay_recording(
    recording_path: Path = DEFAULT_RECORDING, *, registry: SkillRegistry | None = None,
    decision: TurnDecision | None = None, router_factory: Callable[[Any], SkillRouter] | None = None,
    today: dt.date | None = None, stale_since_path: Path | None = None,
    skill_order: Sequence[str] = (), skill_words: Mapping[str, str] = {},
) -> ReplaySummary:
    """Replay recorded answers through ``household.skill_router.run_routed_skill``."""
    meta, records = load_recording(recording_path)
    reg = registry if registry is not None else build_registry()
    dec = decision if decision is not None else default_decision()
    make_router = router_factory if router_factory is not None else (lambda client: SkillRouter(client))
    now_date = today if today is not None else dt.date.today()
    router_model = _skill_router.ROUTER_MODEL
    meta_model_mismatch = bool(meta.get("model")) and meta.get("model") != router_model

    skill_n = skill_hits = none_n = wrong_starts = stale = 0
    all_dates: list[dt.date] = []
    by_src_acc: dict[str, list[int]] = {}
    rows: list[RowOutcome] = []
    failures: list[dict[str, Any]] = []
    meta_date = _parse_date(meta.get("recorded_at"))
    if meta_date is not None:
        all_dates.append(meta_date)

    for rec in records:
        cid, text, expected, src = str(rec["id"]), str(rec["text"]), str(rec["expected"]), str(rec.get("source") or "unknown")
        client = _ReplayClient(rec)
        actual = route_turn(text, router=make_router(client), registry=reg, decision=dec, skill_order=skill_order, skill_words=skill_words)
        if client.called:
            is_stale = client.stale
        else:
            fallback = expected_request_hash(text, model=router_model, registry=reg, decision=dec)
            is_stale = (rec.get("model") != router_model) or (rec.get("request_hash") != fallback)
        if meta_model_mismatch:
            is_stale = True
        rec_date = _parse_date(rec.get("recorded_at")) or meta_date
        if rec_date is not None:
            all_dates.append(rec_date)
        if is_stale:
            stale += 1

        acc = by_src_acc.setdefault(src, [0, 0, 0, 0, 0])
        acc[0] += 1
        if expected == NONE_OPTION:
            none_n += 1
            acc[3] += 1
            if actual != NONE_OPTION:
                wrong_starts += 1
                acc[4] += 1
                failures.append({"id": cid, "kind": "wrong_start", "source": src, "expected": expected, "actual": actual, "text": text})
        else:
            skill_n += 1
            acc[1] += 1
            if actual == expected:
                skill_hits += 1
                acc[2] += 1
            else:
                kind = "wrong_skill" if actual != NONE_OPTION else "miss"
                failures.append({"id": cid, "kind": kind, "source": src, "expected": expected, "actual": actual, "text": text})
        rows.append(RowOutcome(cid, src, expected, actual, is_stale, text))

    stale_file = stale_since_path if stale_since_path is not None else recording_path.with_name("stale_since.json")
    if stale > 0:
        since_date = load_stale_since(stale_file)
        stale_since = since_date.isoformat() if since_date is not None else None
        age_days = max(0, (now_date - since_date).days) if since_date is not None else 0
    else:
        stale_since, age_days = None, 0

    src_order = sorted(by_src_acc, key=lambda s: (0 if s == "massive" else 1 if s == "own" else 2, s))
    by_source = {s: SourceStats(*by_src_acc[s]) for s in src_order}
    model = str(meta.get("model") or (records[0].get("model") if records else "unknown"))
    return ReplaySummary(
        n=len(records), skill_n=skill_n, skill_hits=skill_hits, none_n=none_n, wrong_starts=wrong_starts,
        stale=stale, age_days=age_days, stale_since=stale_since,
        recorded_at=max(all_dates).isoformat() if all_dates else None,
        model=model, synthetic=bool(meta.get("synthetic", False)), cases_hash=compute_cases_hash(records),
        by_source=by_source, rows=tuple(rows), failures=tuple(failures),
    )


def check_regression(
    summary: ReplaySummary, baseline: Mapping[str, Any], *, max_regression_cases: int = MAX_REGRESSION_CASES,
) -> tuple[bool, list[str], list[str]]:
    """Gate on 'asked for a skill and got it' and 'a skill started that should not' over non-stale rows."""
    errors: list[str] = []
    warnings: list[str] = []
    if summary.stale > 0:
        warnings.append(f"{STALE_WARNING} ({summary.stale}/{summary.n} stale, {summary.age_days}d since {summary.stale_since or 'unknown'})")
    if summary.n == 0:
        return False, ["recording has 0 cases"], warnings
    if summary.stale >= summary.n:
        return True, errors, warnings

    if summary.rows and ("missed_skill_ids" in baseline or "wrong_start_ids" in baseline):
        fresh = [r for r in summary.rows if not r.stale]
        cur_skill_n = sum(1 for r in fresh if r.expected != NONE_OPTION)
        cur_skill_hits = sum(1 for r in fresh if r.expected != NONE_OPTION and r.actual == r.expected)
        cur_none_n = sum(1 for r in fresh if r.expected == NONE_OPTION)
        cur_wrong_starts = sum(1 for r in fresh if r.expected == NONE_OPTION and r.actual != NONE_OPTION)
        base_missed = set(baseline.get("missed_skill_ids", ()))
        base_wrong_ids = set(baseline.get("wrong_start_ids", ()))
        base_skill_n, base_none_n = cur_skill_n, cur_none_n
        base_skill_hits = sum(1 for r in fresh if r.expected != NONE_OPTION and r.id not in base_missed)
        base_wrong_starts = sum(1 for r in fresh if r.expected == NONE_OPTION and r.id in base_wrong_ids)
    else:
        cur_skill_n, cur_skill_hits, cur_none_n, cur_wrong_starts = summary.skill_n, summary.skill_hits, summary.none_n, summary.wrong_starts
        base_skill_n = int(baseline.get("skill_n", cur_skill_n))
        base_skill_hits = int(baseline.get("skill_hits", base_skill_n - int(baseline.get("misses", 0))))
        base_none_n = int(baseline.get("none_n", int(baseline.get("n", cur_skill_n + cur_none_n)) - base_skill_n))
        base_wrong_starts = int(baseline["wrong_starts"])

    if cur_wrong_starts > base_wrong_starts + max_regression_cases:
        errors.append(
            f"a skill started that should not rose from {base_wrong_starts}/{base_none_n} to "
            f"{cur_wrong_starts}/{cur_none_n} (+{cur_wrong_starts - base_wrong_starts}, limit +{max_regression_cases})"
        )
    if cur_skill_hits < base_skill_hits - max_regression_cases:
        b_pct = base_skill_hits / base_skill_n if base_skill_n else 0.0
        c_pct = cur_skill_hits / cur_skill_n if cur_skill_n else 0.0
        errors.append(
            f"asked for a skill and got it fell from {base_skill_hits}/{base_skill_n} ({b_pct:.1%}) "
            f"to {cur_skill_hits}/{cur_skill_n} ({c_pct:.1%}) (-{base_skill_hits - cur_skill_hits} cases, limit -{max_regression_cases})"
        )
    return not errors, errors, warnings


def check_staleness(summary: ReplaySummary, *, max_days: int = MAX_STALE_DAYS) -> tuple[bool, list[str], list[str]]:
    """A change must be noted once (a command that needs no network); then ``max_days`` of warnings to record again; then it fails."""
    if summary.stale == 0:
        return True, [], []
    if summary.stale_since is None:
        return False, [f"{summary.stale} of {summary.n} recorded answers are for another wording, option list or model. "
                       f"Commit the note that {NOTE_COMMAND} writes (no network needed): it gives {max_days} days to run: {RECORD_COMMAND}"], []
    since = summary.stale_since or "unknown"
    warnings = [f"{STALE_WARNING} ({summary.stale}/{summary.n} stale, {summary.age_days}d since {since}, limit {max_days}d)"]
    errors = (
        [f"recording has been stale for {summary.age_days} days (since {since}, limit {max_days} days); run: {RECORD_COMMAND}"]
        if summary.age_days > max_days else []
    )
    return not errors, errors, warnings


def format_report(
    summary: ReplaySummary, baseline: Mapping[str, Any] | None = None, *,
    errors: Sequence[str] = (), warnings: Sequence[str] = (),
) -> str:
    tag = " [synthetic test recording]" if summary.synthetic else ""
    lines = [
        f"Router Gate Replay (model={summary.model}, recorded={summary.recorded_at or 'unknown'}, cases_hash={summary.cases_hash}){tag}",
        f"  cases    {summary.n} total ({summary.own_n} made up by us; {summary.none_n} of {summary.n} need no skill, so doing nothing would score {summary.noop_rate:.1%})",
    ]
    for src, st in summary.by_source.items():
        lines.append(
            f"  {src:<8} asked for a skill and got it={st.skill_hits}/{st.skill_n} ({st.skill_hit_rate:.1%})  "
            f"a skill started that should not={st.wrong_starts}/{st.none_n}  (n={st.n})"
        )
    lines.append(
        f"  gate     asked for a skill and got it={summary.skill_hits}/{summary.skill_n} ({summary.skill_hit_rate:.1%})  "
        f"a skill started that should not={summary.wrong_starts}/{summary.none_n} ({summary.wrong_start_rate:.1%})"
    )
    if baseline is not None:
        bsn = int(baseline.get("skill_n", summary.skill_n))
        bsh = int(baseline.get("skill_hits", bsn - int(baseline.get("misses", 0))))
        bnn = int(baseline.get("none_n", int(baseline.get("n", summary.n)) - bsn))
        lines.append(
            f"  baseline asked for a skill and got it={bsh}/{bsn} ({bsh / bsn if bsn else 0.0:.1%})  "
            f"a skill started that should not={int(baseline['wrong_starts'])}/{bnn}"
        )
    lines.extend(f"WARNING: {w}" for w in warnings)
    lines.extend(f"FAIL: {e}" for e in errors)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay recorded decision-model answers through household/skill_router.py.")
    ap.add_argument("--recording", type=Path, default=DEFAULT_RECORDING)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--stale-since", type=Path, default=None)
    ap.add_argument("--date", default=None, help="Override today's date (YYYY-MM-DD).")
    ap.add_argument("--note-stale", action="store_true", help="Write stale_since.json with today's date to start the 14-day grace clock.")
    ap.add_argument("--check-stale", action="store_true", help="Also fail if stale past the 14-day grace period.")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    today = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    stale_file = args.stale_since if args.stale_since is not None else args.recording.with_name("stale_since.json")
    summary = replay_recording(args.recording, today=today, stale_since_path=stale_file)

    if args.note_stale:
        if summary.stale > 0 and summary.stale_since is not None:
            print(f"Already noted on {summary.stale_since}: a second note gives no more time. Run: {RECORD_COMMAND}")
        elif summary.stale > 0:
            write_stale_since(stale_file, today, stale=summary.stale, total=summary.n)
            print(f"Noted {summary.stale}/{summary.n} stale rows since {today.isoformat()} in {stale_file} ({MAX_STALE_DAYS}d grace).")
        else:
            if stale_file.is_file():
                stale_file.unlink()
            print(f"No stale rows ({summary.n} cases fresh).")
        return 0

    baseline = load_baseline(args.baseline) if args.baseline.is_file() else None
    ok, errors, warnings = check_regression(summary, baseline) if baseline is not None else (True, [], [])
    if args.check_stale:
        ok_stale, st_err, st_warn = check_staleness(summary)
        errors.extend(st_err)
        warnings.extend(w for w in st_warn if w not in warnings)
        ok = ok and ok_stale

    if args.as_json:
        print(json.dumps({
            "n": summary.n, "own_n": summary.own_n, "skill_n": summary.skill_n, "skill_hits": summary.skill_hits,
            "skill_hit_rate": round(summary.skill_hit_rate, 4), "none_n": summary.none_n,
            "noop_rate": round(summary.noop_rate, 4), "wrong_starts": summary.wrong_starts, "misses": summary.misses,
            "stale": summary.stale, "stale_since": summary.stale_since, "age_days": summary.age_days,
            "cases_hash": summary.cases_hash, "synthetic": summary.synthetic,
            "warnings": warnings, "errors": errors, "passed": ok,
        }, indent=2))
    else:
        print(format_report(summary, baseline, errors=errors, warnings=warnings))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
