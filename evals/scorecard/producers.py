"""Offline scorecard producers for test-driven metrics only."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from evals.scorecard.schema import HH_BUCKETS, METRICS, PERSON_BUCKETS, REPO_ROOT, Result, ScorecardError

HOMONYM_TEST = "tests/test_household_contracts.py::test_homonym_harmless_delayed_programs_never_trip_lock_guard"
SCENES_TEST = "apps/esphome-satellite/tests/test_scenes.py"
ROUTER_GATE_SOURCE = "evals/router_gate/replay.py"
ROUTER_GATE_RECORDING = "evals/router_gate/recording.jsonl"


@dataclass(frozen=True)
class CaseOutcome:
    scenario: str
    name: str
    status: str  # "passed" | "xfailed" | "failed" | "skipped"
    props: dict[str, str]


def git_commit(root: Path = REPO_ROOT) -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ScorecardError(f"could not determine git HEAD commit ({exc})") from exc
    if not sha:
        raise ScorecardError("git HEAD commit is empty")
    return sha


def _cases_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()[:16]


def parse_junit(xml_path: Path) -> list[CaseOutcome]:
    """Parse pytest JUnit XML keeping passed, xfailed, failed (incl. XPASS), and skipped."""
    out: list[CaseOutcome] = []
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        name, cls = case.attrib.get("name", ""), case.attrib.get("classname", "")
        base = name.partition("[")[0]
        scenario = f"{cls}::{base}" if cls else base
        props = {p.attrib["name"]: p.attrib.get("value", "") for p in case.findall("properties/property") if "name" in p.attrib}
        if case.find("failure") is not None or case.find("error") is not None:
            status = "failed"
        elif (skip := case.find("skipped")) is not None:
            status = "xfailed" if skip.attrib.get("type") == "pytest.xfail" else "skipped"
        else:
            status = "passed"
        out.append(CaseOutcome(scenario, name, status, props))
    return out


def run_pytest_junit(target: str, *, root: Path = REPO_ROOT, timeout_s: int = 240) -> list[CaseOutcome]:
    with tempfile.TemporaryDirectory(prefix="scorecard-junit-") as tmp:
        xml = Path(tmp) / "junit.xml"
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", f"--junitxml={xml}", target],
                              cwd=root, capture_output=True, text=True, timeout=timeout_s, check=False)
        if not xml.is_file():
            detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no junit output"]
            raise ScorecardError(f"pytest failed for {target}: {detail[0]}")
        return parse_junit(xml)


def _marker_meta(o: CaseOutcome) -> tuple[str, bool, str]:
    kind, fl, person = o.props.get("scorecard_kind", ""), o.props.get("scorecard_followup", ""), o.props.get("scorecard_person", "")
    if kind not in HH_BUCKETS or fl not in ("True", "False") or person not in PERSON_BUCKETS:
        raise ScorecardError(f"missing or invalid scorecard marker on {o.scenario}::{o.name}: {o.props!r}")
    return kind, fl == "True", person


def produce_false_refusals(
    *, date: str, commit: str, root: Path = REPO_ROOT, runner: Callable[[str], list[CaseOutcome]] | None = None,
) -> Result:
    outcomes = (runner or (lambda t: run_pytest_junit(t, root=root)))(HOMONYM_TEST)
    total = len(outcomes)
    skipped = sum(1 for o in outcomes if o.status == "skipped")
    xfailed = sum(1 for o in outcomes if o.status == "xfailed")
    refused = sum(1 for o in outcomes if o.status in ("failed", "xfailed"))
    value = round(refused / total, 4) if total and skipped == 0 else None
    note = f", {skipped} skipped (headline withheld)" if skipped else ""
    return Result(
        "false_refusal_rate", value, "rate", "lower", total if total else 0, "homonym-pytest-v1",
        f"{total}-case harmless delayed-program homonym corpus only with no live speech{note}.",
        HOMONYM_TEST, commit, date,
        cases_hash=_cases_hash([f"{o.scenario}::{o.name}" for o in outcomes]) if outcomes else None,
        parts={"false_refusals": refused, "cases": total, "skipped": skipped, "xfailed": xfailed},
    )


def produce_scenes(
    *, date: str, commit: str, root: Path = REPO_ROOT, runner: Callable[[str], list[CaseOutcome]] | None = None,
) -> tuple[Result, Result]:
    outcomes = (runner or (lambda t: run_pytest_junit(t, root=root)))(SCENES_TEST)
    if not outcomes:
        raise ScorecardError(f"no scene tests collected from {SCENES_TEST}")
    by_sc: dict[str, list[CaseOutcome]] = defaultdict(list)
    for o in outcomes:
        by_sc[o.scenario].append(o)

    by_hh: dict[str, list[bool]] = defaultdict(list)
    by_person: dict[str, list[bool]] = defaultdict(list)
    all_ok: list[bool] = []
    fu_ok: list[bool] = []
    fu_vars: list[CaseOutcome] = []
    for _, variants in sorted(by_sc.items()):
        tagged = [(v, *_marker_meta(v)) for v in variants]
        all_ok.append(all(v.status == "passed" for v in variants))
        sc_hh: dict[str, list[bool]] = defaultdict(list)
        sc_person: dict[str, list[bool]] = defaultdict(list)
        sc_fu: list[CaseOutcome] = []
        for v, kind, is_fu, person in tagged:
            ok = v.status == "passed"
            sc_hh[kind].append(ok)
            if is_fu:
                sc_fu.append(v)
                sc_person[person].append(ok)
        for kind, oks in sc_hh.items():
            by_hh[kind].append(all(oks))
        if sc_fu:
            fu_ok.append(all(v.status == "passed" for v in sc_fu))
            fu_vars.extend(sc_fu)
            for person, oks in sc_person.items():
                by_person[person].append(all(oks))

    def _counts(items: list[CaseOutcome]) -> dict[str, float]:
        return {
            "variants": len(items),
            "variants_xfail": sum(1 for v in items if v.status == "xfailed"),
            "variants_skipped": sum(1 for v in items if v.status == "skipped"),
            "variants_failed": sum(1 for v in items if v.status == "failed"),
        }

    def _bucket_counts(groups: dict[str, list[bool]], order: tuple[str, ...]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in order:
            if groups[k]:
                out[f"{k}_passed"] = sum(groups[k])
                out[f"{k}_total"] = len(groups[k])
        return out

    tc_c, fu_c = _counts(outcomes), _counts(fu_vars)
    tc_parts = {**_bucket_counts(by_hh, HH_BUCKETS), "scenarios": len(all_ok), **tc_c}
    fu_parts = {**_bucket_counts(by_person, PERSON_BUCKETS), "scenarios": len(fu_ok), **fu_c}
    task = Result(
        "task_completion", round(sum(all_ok) / len(all_ok), 4), "rate", "higher", len(all_ok), "scenes-pytest-v1",
        f"Per-scenario rate over {len(outcomes)} variants with fakes ({int(tc_c['variants_xfail'])} xfail, {int(tc_c['variants_skipped'])} skipped counted as not working).",
        SCENES_TEST, commit, date,
        cases_hash=_cases_hash([f"{o.scenario}::{o.name}" for o in outcomes]), parts=tc_parts,
    )
    surv = Result(
        "conversation_survives", round(sum(fu_ok) / len(fu_ok), 4) if fu_ok else None, "rate", "higher", len(fu_ok), "scenes-pytest-v1",
        f"Follow-up context scenarios only with fakes ({int(fu_c['variants_xfail'])} xfail, {int(fu_c['variants_skipped'])} skipped counted as not working).",
        SCENES_TEST, commit, date,
        cases_hash=_cases_hash([f"{o.scenario}::{o.name}" for o in fu_vars]) if fu_ok else None, parts=fu_parts,
    )
    return task, surv


def produce_routing_accuracy(
    *, date: str, commit: str, root: Path = REPO_ROOT, recording: Path | None = None,
) -> Result:
    from evals.router_gate.common import SCORECARD_METHOD
    from evals.router_gate.replay import replay_recording

    rec_path = recording if recording is not None else (root / ROUTER_GATE_RECORDING)
    if not rec_path.is_file():
        raise ScorecardError(f"router gate recording not found: {rec_path}")
    summary = replay_recording(rec_path)
    value = round(summary.skill_hits / summary.skill_n, 4) if summary.skill_n else None
    stale_note = f", {summary.stale} stale" if summary.stale else ""
    kind = "synthetic" if summary.synthetic else "text"
    noop_pct = f"{summary.noop_rate:.1%}"
    limits = (
        f"Offline {kind} replay of {summary.n} requests ({summary.own_n} made up by us, "
        f"{summary.none_n} of {summary.n} need no skill so doing nothing scores {noop_pct}); "
        f"value is asked for a skill and got it ({summary.skill_hits} of {summary.skill_n}), "
        f"wrong starts {summary.wrong_starts} of {summary.none_n}, no live speech or chat fallback{stale_note}."
    )
    return Result(
        "routing_accuracy",
        value,
        "rate",
        "higher",
        summary.skill_n,
        SCORECARD_METHOD,
        limits,
        ROUTER_GATE_SOURCE,
        commit,
        date,
        cases_hash=summary.cases_hash if summary.n else None,
        parts={
            "cases": summary.n,
            "own_cases": summary.own_n,
            "skill_cases": summary.skill_n,
            "skill_hits": summary.skill_hits,
            "none_cases": summary.none_n,
            "wrong_starts": summary.wrong_starts,
            "misses": summary.misses,
            "stale": summary.stale,
        },
    )


def produce_all(
    *, date: str, commit: str | None = None, root: Path = REPO_ROOT,
    only: set[str] | None = None, runner: Callable[[str], list[CaseOutcome]] | None = None,
) -> list[Result]:
    sha = commit or git_commit(root)
    want = only if only is not None else set(METRICS)
    out: dict[str, Result] = {}
    for m in ("first_audio_s", "false_wake_per_hour", "missed_request_rate", "hosted_only_share"):
        if m in want:
            s = METRICS[m]
            out[m] = Result(m, None, s.unit, s.better, 0, "not-measured-v1", "Added via result file only; not produced by this command.", "docs/ROADMAP.md", sha, date)
    if "routing_accuracy" in want:
        out["routing_accuracy"] = produce_routing_accuracy(date=date, commit=sha, root=root)
    if "false_refusal_rate" in want:
        out["false_refusal_rate"] = produce_false_refusals(date=date, commit=sha, root=root, runner=runner)
    if "task_completion" in want or "conversation_survives" in want:
        tc, cs = produce_scenes(date=date, commit=sha, root=root, runner=runner)
        if "task_completion" in want:
            out["task_completion"] = tc
        if "conversation_survives" in want:
            out["conversation_survives"] = cs
    return [out[m] for m in METRICS if m in out]
