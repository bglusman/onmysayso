"""Stable, balanced file-level sharding for the root pytest suite, plus count and job-result verification.

Only uses the Python standard library so the closing CI job can verify counts and job results without syncing uv.

    python3 -m checks.pytest_parts plan --parts N
    python3 -m checks.pytest_parts collect --out FULL_JSON [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts run K/N --counts-out PART_JSON [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts verify --full FULL_JSON --parts N PART_JSON...
    python3 -m checks.pytest_parts check-needs --expected a,b,c --results JSON
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TIMINGS_PATH = ROOT / "checks" / "pytest_timings.json"
# Guess for a test file missing from pytest_timings.json (higher than the 0.1 s median so new heavy files spread out).
UNKNOWN_FILE_SECONDS = 10.0

_PLUGIN_SOURCE = r'''
import json
import os
from collections import Counter
from pathlib import Path

_STATE = {
    "collected": 0,
    "by_file": {},
    "seen": set(),
    "passed": 0,
    "skipped": 0,
    "failed": 0,
    "xfailed": 0,
    "xpassed": 0,
    "outcomes": {},
}


def _norm_file(item) -> str:
    root = Path(item.config.rootpath).resolve()
    path = Path(str(item.path)).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def pytest_collection_finish(session) -> None:
    counts = Counter(_norm_file(item) for item in session.items)
    _STATE["collected"] = len(session.items)
    _STATE["by_file"] = dict(sorted(counts.items()))


def pytest_runtest_logreport(report) -> None:
    nid = report.nodeid
    _STATE["seen"].add(nid)
    prev = _STATE["outcomes"].get(nid)
    if report.outcome == "failed":
        _STATE["outcomes"][nid] = "failed"
    elif report.outcome == "skipped":
        if hasattr(report, "wasxfail"):
            if prev != "failed":
                _STATE["outcomes"][nid] = "xfailed"
        elif prev != "failed":
            _STATE["outcomes"][nid] = "skipped"
    elif report.when == "call" and report.outcome == "passed":
        if hasattr(report, "wasxfail"):
            if prev != "failed":
                _STATE["outcomes"][nid] = "xpassed"
        elif prev is None:
            _STATE["outcomes"][nid] = "passed"
    elif report.when == "setup" and report.outcome == "passed" and prev is None:
        _STATE["outcomes"][nid] = "setup_only"


def pytest_sessionfinish(session, exitstatus: int) -> None:
    out_path = os.environ.get("PYTEST_PARTS_OUT")
    if not out_path:
        return
    mode = os.environ.get("PYTEST_PARTS_MODE", "run")
    payload = {
        "by_file": _STATE["by_file"],
        "files": sorted(_STATE["by_file"]),
        "collected": _STATE["collected"],
        "exitstatus": int(exitstatus),
    }
    if mode == "run":
        part = os.environ.get("PYTEST_PARTS_NAME", "")
        counts = Counter(_STATE["outcomes"].values())
        payload.update({
            "part": part,
            "run": len(_STATE["seen"]),
            "passed": counts["passed"],
            "skipped": counts["skipped"],
            "failed": counts["failed"],
            "xfailed": counts["xfailed"],
            "xpassed": counts["xpassed"],
        })
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
'''


def parse_part(spec: str) -> tuple[int, int]:
    """Parse ``K/N`` (1-indexed) and reject malformed or out-of-range values."""
    if "/" not in spec:
        raise ValueError(f"invalid part {spec!r}: expected K/N")
    left, right = spec.split("/", 1)
    if not (left.isdigit() and right.isdigit()):
        raise ValueError(f"invalid part {spec!r}: expected positive integers K/N")
    index, total = int(left), int(right)
    if total < 1:
        raise ValueError(f"invalid part {spec!r}: total parts must be >= 1")
    if not (1 <= index <= total):
        raise ValueError(f"invalid part {spec!r}: part index must be in 1..{total}")
    return index, total


def load_timings(path: Path = TIMINGS_PATH) -> dict[str, float]:
    """Load known per-file durations in seconds from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object mapping file path to seconds")
    out: dict[str, float] = {}
    for key, value in data.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: bad entry {key!r}: {value!r}")
        sec = float(value)
        if not math.isfinite(sec) or sec < 0:
            raise ValueError(f"{path}: duration must be finite and >= 0 for {key!r}: {value!r}")
        out[key] = sec
    return out


def split_files(
    files: Sequence[str],
    total: int,
    timings: Mapping[str, float] | None = None,
    *,
    default_seconds: float = UNKNOWN_FILE_SECONDS,
) -> list[list[str]]:
    """Assign each unique file to exactly one of ``total`` balanced parts (LPT greedy, deterministic)."""
    if total < 1:
        raise ValueError(f"total parts must be >= 1, got {total}")
    if not math.isfinite(default_seconds) or default_seconds < 0:
        raise ValueError(f"default_seconds must be finite and >= 0, got {default_seconds}")
    known = timings or {}
    unique = sorted(set(files))
    loads = [0.0] * total
    parts: list[list[str]] = [[] for _ in range(total)]
    for path in sorted(unique, key=lambda p: (-known.get(p, default_seconds), p)):
        idx = min(range(total), key=lambda i: (loads[i], i))
        parts[idx].append(path)
        loads[idx] += known.get(path, default_seconds)
    for part in parts:
        part.sort()
    return parts


def _run_with_plugin(
    mode: str,
    out_path: Path,
    pytest_args: Sequence[str],
    *,
    root: Path = ROOT,
    part_name: str = "",
) -> int:
    with tempfile.TemporaryDirectory(prefix="pytest-parts-") as tmp:
        plugin_dir = Path(tmp)
        (plugin_dir / "_pytest_parts_plugin.py").write_text(_PLUGIN_SOURCE, encoding="utf-8")
        env = dict(os.environ)
        env["PYTEST_PARTS_MODE"] = mode
        env["PYTEST_PARTS_OUT"] = str(out_path.resolve())
        env["PYTEST_PARTS_NAME"] = part_name
        env["PYTHONPATH"] = f"{plugin_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(plugin_dir)
        cmd = [sys.executable, "-m", "pytest", "-p", "_pytest_parts_plugin", *pytest_args]
        proc = subprocess.run(cmd, cwd=root, env=env, check=False)
        return int(proc.returncode)


def collect_counts(
    out_path: Path,
    pytest_args: Sequence[str] = (),
    *,
    root: Path = ROOT,
) -> tuple[int, dict[str, Any]]:
    """Run full pytest collection and write exact item counts by file to ``out_path``."""
    args = ["--collect-only", "-q", "--no-header", "--color=no", *pytest_args]
    rc = _run_with_plugin("collect", out_path, args, root=root)
    if rc != 0:
        return rc, {}
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if data.get("exitstatus") != 0:
        return int(data.get("exitstatus") or 1), data
    return 0, data


def run_part(
    spec: str,
    counts_out: Path | None,
    pytest_args: Sequence[str] = (),
    *,
    root: Path = ROOT,
    timings_path: Path = TIMINGS_PATH,
) -> int:
    """Collect the suite, pick part ``K/N``, and run only that part's files."""
    index, total = parse_part(spec)
    timings = load_timings(timings_path) if timings_path.is_file() else {}
    with tempfile.TemporaryDirectory(prefix="pytest-parts-collect-") as tmp:
        full_path = Path(tmp) / "full.json"
        rc, full = collect_counts(full_path, root=root)
        if rc != 0:
            return rc
    part_files = split_files(full["files"], total, timings)[index - 1]
    name = f"{index}/{total}"
    print(f"== pytest part {name}: {len(part_files)} files (of {len(full['files'])})", flush=True)
    if not part_files:
        # Never invoke bare pytest with no file arguments (it would run the whole suite).
        payload = {
            "part": name,
            "by_file": {},
            "files": [],
            "collected": 0,
            "run": 0,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "xfailed": 0,
            "xpassed": 0,
            "exitstatus": 0,
        }
        if counts_out is not None:
            counts_out.parent.mkdir(parents=True, exist_ok=True)
            counts_out.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return 0
    if counts_out is not None:
        return _run_with_plugin("run", counts_out, [*pytest_args, *part_files], root=root, part_name=name)
    with tempfile.TemporaryDirectory(prefix="pytest-parts-run-") as tmp:
        return _run_with_plugin("run", Path(tmp) / "counts.json", [*pytest_args, *part_files], root=root, part_name=name)


def verify_counts(full: Mapping[str, Any], parts: Sequence[Mapping[str, Any]], expected_total: int) -> list[str]:
    """Return every discrepancy between full collection and the union of part results."""
    errors: list[str] = []
    if expected_total < 1:
        return [f"expected_total must be >= 1, got {expected_total}"]
    if full.get("exitstatus") != 0:
        errors.append(f"full collection exited with {full.get('exitstatus')!r}")
    full_by_file = full.get("by_file")
    if not isinstance(full_by_file, dict) or not all(isinstance(k, str) and isinstance(v, int) for k, v in full_by_file.items()):
        errors.append("full collection missing valid by_file counts")
        return errors
    full_collected = full.get("collected")
    if not isinstance(full_collected, int) or full_collected != sum(full_by_file.values()):
        errors.append(f"full collection count mismatch: collected={full_collected!r}, sum(by_file)={sum(full_by_file.values())}")

    expected_names = {f"{i}/{expected_total}" for i in range(1, expected_total + 1)}
    seen_parts: set[str] = set()
    seen_files: dict[str, str] = {}
    merged_by_file: dict[str, int] = {}
    sum_collected = 0
    sum_run = 0

    for entry in parts:
        pname = entry.get("part")
        if not isinstance(pname, str) or pname not in expected_names:
            errors.append(f"unexpected part label {pname!r} (expected one of {sorted(expected_names)})")
            continue
        if pname in seen_parts:
            errors.append(f"duplicate part report for {pname}")
            continue
        seen_parts.add(pname)
        if entry.get("exitstatus") != 0:
            errors.append(f"part {pname} exited with {entry.get('exitstatus')!r}")
        p_by_file = entry.get("by_file")
        if not isinstance(p_by_file, dict) or not all(isinstance(k, str) and isinstance(v, int) for k, v in p_by_file.items()):
            errors.append(f"part {pname} missing valid by_file counts")
            continue
        p_collected = entry.get("collected")
        p_run = entry.get("run")
        if not isinstance(p_collected, int) or p_collected != sum(p_by_file.values()):
            errors.append(f"part {pname} collected={p_collected!r} != sum(by_file)={sum(p_by_file.values())}")
        else:
            sum_collected += p_collected
        if not isinstance(p_run, int):
            errors.append(f"part {pname} missing valid run count {p_run!r}")
        else:
            sum_run += p_run
            if p_run != p_collected:
                errors.append(f"part {pname} ran {p_run} tests but collected {p_collected}")
        for fp, count in p_by_file.items():
            if fp in seen_files:
                errors.append(f"file {fp} ran in both part {seen_files[fp]} and part {pname}")
            else:
                seen_files[fp] = pname
                merged_by_file[fp] = count

    missing_parts = sorted(expected_names - seen_parts)
    if missing_parts:
        errors.append(f"missing part report(s): {', '.join(missing_parts)}")
    missing_files = sorted(set(full_by_file) - set(merged_by_file))
    if missing_files:
        errors.append(f"file(s) in no part: {', '.join(missing_files)}")
    extra_files = sorted(set(merged_by_file) - set(full_by_file))
    if extra_files:
        errors.append(f"file(s) not in full collection: {', '.join(extra_files)}")
    for fp in sorted(set(full_by_file) & set(merged_by_file)):
        if merged_by_file[fp] != full_by_file[fp]:
            errors.append(f"file {fp}: part collected {merged_by_file[fp]} but full collection has {full_by_file[fp]}")
    if isinstance(full_collected, int):
        if sum_collected != full_collected:
            errors.append(f"total collected {sum_collected} != full collection {full_collected}")
        if sum_run != full_collected:
            errors.append(f"total run {sum_run} != full collection {full_collected}")
    return errors


def verify_job_results(results: Mapping[str, str], expected: Iterable[str]) -> list[str]:
    """Every required job must report exactly ``'success'`` (skipped, cancelled, failure or missing all fail)."""
    errors: list[str] = []
    expected_list = list(expected)
    if not expected_list:
        return ["expected job list is empty"]
    for name in expected_list:
        state = results.get(name)
        if state != "success":
            errors.append(f"job {name}: expected 'success', got {state!r}")
    return errors


def _split_argv_after_dd(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = list(argv).index("--")
        return list(argv[:idx]), list(argv[idx + 1:])
    return list(argv), []


def main(argv: Sequence[str] | None = None) -> int:
    head, pytest_extra = _split_argv_after_dd(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="checks.pytest_parts")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--parts", type=int, required=True)
    p_plan.add_argument("--timings", type=Path, default=TIMINGS_PATH)

    p_collect = sub.add_parser("collect")
    p_collect.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("part")
    p_run.add_argument("--counts-out", type=Path, default=None)
    p_run.add_argument("--timings", type=Path, default=TIMINGS_PATH)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--full", type=Path, required=True)
    p_verify.add_argument("--parts", type=int, required=True)
    p_verify.add_argument("part_files", nargs="+", type=Path)

    p_needs = sub.add_parser("check-needs")
    p_needs.add_argument("--expected", required=True, help="comma-separated job ids")
    p_needs.add_argument("--results", required=True, help="JSON object mapping job id to result string")

    args = parser.parse_args(head)

    if args.cmd == "plan":
        with tempfile.TemporaryDirectory(prefix="pytest-parts-plan-") as tmp:
            full_path = Path(tmp) / "full.json"
            rc, full = collect_counts(full_path)
            if rc != 0:
                return rc
        timings = load_timings(args.timings) if args.timings.is_file() else {}
        parts = split_files(full["files"], args.parts, timings)
        for i, files in enumerate(parts, 1):
            est = sum(timings.get(f, UNKNOWN_FILE_SECONDS) for f in files)
            unknown = sum(1 for f in files if f not in timings)
            print(f"part {i}/{args.parts}: {len(files):3d} files, {est:6.1f}s ({est / 60:.2f}m), {unknown} unknown")
        return 0

    if args.cmd == "collect":
        rc, data = collect_counts(args.out, pytest_extra)
        if rc == 0:
            print(f"collected {data['collected']} tests across {len(data['files'])} files -> {args.out}")
        return rc

    if args.cmd == "run":
        return run_part(args.part, args.counts_out, pytest_extra, timings_path=args.timings)

    if args.cmd == "verify":
        full = json.loads(args.full.read_text(encoding="utf-8"))
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in args.part_files]
        errors = verify_counts(full, parts, args.parts)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(f"ok: all {full['collected']} tests across {len(full['files'])} files ran in {args.parts} parts, {sum(int(p.get('skipped', 0)) for p in parts)} of them skipped")
        return 0

    if args.cmd == "check-needs":
        expected = [x.strip() for x in args.expected.split(",") if x.strip()]
        results = json.loads(args.results)
        if not isinstance(results, dict):
            print("FAIL: --results must be a JSON object", file=sys.stderr)
            return 1
        errors = verify_job_results(results, expected)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(f"ok: all {len(expected)} required jobs succeeded")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
