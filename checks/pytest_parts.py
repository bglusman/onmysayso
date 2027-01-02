"""Stable, balanced file-level sharding for the root pytest suite, plus count, parallel, timing, and job-result checks.

Only uses the Python standard library so the closing CI job can verify counts and job results without syncing uv.

To keep the timings (checks/pytest_timings.json) fresh, run ``timings-from-ci`` and commit the file: it reads the seconds per test
file that the shards and the core job of a finished CI run measured (the latest green run on main, or RUN_ID). Needs ``gh``.

    python3 -m checks.pytest_parts plan --parts N
    python3 -m checks.pytest_parts collect --out FULL_JSON [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts run K/N --counts-out PART_JSON [--durations-out JSON] [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts run-suite --jobs auto|N [--durations-out JSON] [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts timings-from-ci [RUN_ID] [--timings PATH]
    python3 -m checks.pytest_parts refresh-timings [--timings PATH] [--replace] [-- PYTEST_ARGS...]
    python3 -m checks.pytest_parts verify --full FULL_JSON --parts N PART_JSON...
    python3 -m checks.pytest_parts check-needs --expected a,b,c --results JSON
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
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
    "is_worker": False,
    "rootpath": Path.cwd().resolve(),
    "collected": 0,
    "by_file": {},
    "by_file_serial": {},
    "serial_files": [],
    "first_worker_ids": None,
    "collection_mismatch": "",
    "seen": set(),
    "call_counts": Counter(),
    "outcomes": {},
    "durations": {},
}


def _norm_file(item) -> str:
    root = _STATE["rootpath"]
    path = Path(str(item.path)).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _file_from_nodeid(nodeid: str) -> str:
    raw = nodeid.split("::", 1)[0]
    p = Path(raw)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(_STATE["rootpath"]).as_posix()
        except ValueError:
            return p.resolve().as_posix()
    return p.as_posix()


def pytest_configure(config) -> None:
    _STATE["is_worker"] = hasattr(config, "workerinput")
    _STATE["rootpath"] = Path(config.rootpath).resolve()


def pytest_collection_finish(session) -> None:
    if _STATE["is_worker"]:
        return
    counts = Counter(_norm_file(item) for item in session.items)
    serial_counts = Counter(_norm_file(item) for item in session.items if item.get_closest_marker("serial") is not None)
    _STATE["collected"] = len(session.items)
    _STATE["by_file"] = dict(sorted(counts.items()))
    _STATE["by_file_serial"] = dict(sorted(serial_counts.items()))
    _STATE["serial_files"] = sorted(serial_counts)


def pytest_xdist_node_collection_finished(node, ids) -> None:
    sorted_ids = sorted(ids)
    wid = getattr(getattr(node, "gateway", None), "id", "worker")
    first = _STATE["first_worker_ids"]
    if first is None:
        _STATE["first_worker_ids"] = sorted_ids
        counts = Counter(_file_from_nodeid(nid) for nid in sorted_ids)
        _STATE["collected"] = len(sorted_ids)
        _STATE["by_file"] = dict(sorted(counts.items()))
    elif sorted_ids != first and not _STATE["collection_mismatch"]:
        _STATE["collection_mismatch"] = f"worker {wid} collected {len(sorted_ids)} items vs {len(first)}"


def pytest_runtest_logreport(report) -> None:
    if _STATE["is_worker"]:
        return
    nid = report.nodeid
    fp = _file_from_nodeid(nid)
    _STATE["durations"][fp] = _STATE["durations"].get(fp, 0.0) + float(getattr(report, "duration", 0.0) or 0.0)
    if os.environ.get("PYTEST_PARTS_MODE") == "timings":
        return
    _STATE["seen"].add(nid)
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _STATE["call_counts"][nid] += 1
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
        elif prev in (None, "setup_only"):
            _STATE["outcomes"][nid] = "passed"
    elif report.when == "setup" and report.outcome == "passed" and prev is None:
        _STATE["outcomes"][nid] = "setup_only"


def pytest_sessionfinish(session, exitstatus: int) -> None:
    if _STATE["is_worker"]:
        return
    durations_path = os.environ.get("PYTEST_PARTS_DURATIONS")
    if durations_path and os.environ.get("PYTEST_PARTS_MODE") == "run":
        # Added to what is there: the serial tests run in a pass of their own, and a file can have tests in both.
        target = Path(durations_path)
        total = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
        for key, seconds in _STATE["durations"].items():
            total[key] = round(total.get(key, 0.0) + seconds, 2)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(total, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_path = os.environ.get("PYTEST_PARTS_OUT")
    if not out_path:
        return
    mode = os.environ.get("PYTEST_PARTS_MODE", "run")
    if mode == "timings":
        payload = {
            "durations": {k: round(v, 2) for k, v in sorted(_STATE["durations"].items())},
            "exitstatus": int(exitstatus),
        }
    else:
        payload = {
            "by_file": _STATE["by_file"],
            "files": sorted(_STATE["by_file"]),
            "collected": _STATE["collected"],
            "exitstatus": int(exitstatus),
        }
        if mode == "collect":
            payload["by_file_serial"] = _STATE["by_file_serial"]
            payload["serial_files"] = _STATE["serial_files"]
        elif mode == "run":
            part = os.environ.get("PYTEST_PARTS_NAME", "")
            counts = Counter(_STATE["outcomes"].values())
            dups = sorted(nid for nid, c in _STATE["call_counts"].items() if c != 1)
            payload.update({
                "part": part,
                "run": sum(_STATE["call_counts"].values()),
                "unique_run": len(_STATE["call_counts"]),
                "duplicate_nodeids": dups,
                "collection_mismatch": _STATE["collection_mismatch"],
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


def parse_jobs(value: str) -> str | int:
    """Parse ``ONMYSAYSO_PYTEST_JOBS`` / ``--jobs``: ``'auto'`` or a positive integer."""
    if value == "auto":
        return "auto"
    if value.isdigit() and int(value) >= 1:
        return int(value)
    raise ValueError(f"invalid jobs value {value!r}: expected 'auto' or a positive integer")


def xdist_args(jobs: str | int) -> list[str]:
    """Return pytest-xdist CLI args for ``jobs`` (empty list for serial ``1``)."""
    parsed = parse_jobs(str(jobs))
    if parsed == 1:
        return []
    return ["-n", str(parsed), "--dist", "loadgroup"]


def _uses_xdist(pytest_args: Sequence[str]) -> bool:
    """True if ``pytest_args`` enables more than one xdist worker."""
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "--":
            break
        val: str | None = None
        if arg in ("-n", "--numprocesses") and i + 1 < len(pytest_args):
            val = pytest_args[i + 1]
            i += 1
        elif arg.startswith("--numprocesses="):
            val = arg.split("=", 1)[1]
        elif arg.startswith("-n") and len(arg) > 2:
            val = arg[2:].lstrip("=")
        if val is not None:
            return val not in ("0", "1")
        i += 1
    return False


def _strip_xdist_args(pytest_args: Sequence[str]) -> list[str]:
    """Drop xdist worker/dist flags so serial-marked tests run in one process."""
    out: list[str] = []
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "--":
            out.extend(pytest_args[i:])
            break
        if arg in ("-n", "--numprocesses", "--dist"):
            i += 2
            continue
        if arg.startswith(("--numprocesses=", "--dist=")) or (arg.startswith("-n") and len(arg) > 2):
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


def _serial_args(pytest_args: Sequence[str]) -> list[str]:
    """Force a single-process pytest run even when PYTEST_ADDOPTS enables xdist."""
    return ["-n", "0", *_strip_xdist_args(pytest_args)]


def _extract_marker_expr(pytest_args: Sequence[str]) -> tuple[list[str], str | None]:
    """Remove ``-m`` options (pytest keeps the last one) and return ``(rest, expr)``."""
    rest: list[str] = []
    expr: str | None = None
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "--":
            rest.extend(pytest_args[i:])
            break
        if arg == "-m" and i + 1 < len(pytest_args):
            expr = pytest_args[i + 1]
            i += 2
            continue
        if arg.startswith("-m") and len(arg) > 2:
            expr = arg[2:].lstrip("=")
            i += 1
            continue
        rest.append(arg)
        i += 1
    return rest, expr


def _with_marker_filter(pytest_args: Sequence[str], marker: str) -> list[str]:
    """Combine any caller ``-m`` expression with ``marker`` instead of passing competing ``-m`` flags."""
    rest, user_expr = _extract_marker_expr(pytest_args)
    combined = f"({user_expr}) and ({marker})" if user_expr else marker
    return ["-m", combined, *rest]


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


def untimed_files(files: Iterable[str], timings: Mapping[str, float]) -> list[str]:
    return sorted(set(files) - set(timings))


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


def _child_env() -> dict[str, str]:
    """Environment for a child pytest invocation, free of an outer pytest-xdist worker's marker vars."""
    env = dict(os.environ)
    for key in ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT", "PYTEST_CURRENT_TEST", "PYTEST_PARTS_DURATIONS"):
        env.pop(key, None)
    return env


def _run_with_plugin(
    mode: str,
    out_path: Path,
    pytest_args: Sequence[str],
    *,
    root: Path = ROOT,
    part_name: str = "",
    durations_out: Path | None = None,
) -> int:
    with tempfile.TemporaryDirectory(prefix="pytest-parts-") as tmp:
        plugin_dir = Path(tmp)
        (plugin_dir / "_pytest_parts_plugin.py").write_text(_PLUGIN_SOURCE, encoding="utf-8")
        env = _child_env()
        env["PYTEST_PARTS_MODE"] = mode
        env["PYTEST_PARTS_OUT"] = str(out_path.resolve())
        env["PYTEST_PARTS_NAME"] = part_name
        if durations_out is not None:
            env["PYTEST_PARTS_DURATIONS"] = str(durations_out.resolve())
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
    args = ["--collect-only", "-q", "--no-header", "--color=no", *_serial_args(pytest_args)]
    rc = _run_with_plugin("collect", out_path, args, root=root)
    if rc != 0:
        return rc, {}
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if data.get("exitstatus") != 0:
        return int(data.get("exitstatus") or 1), data
    return 0, data


def merge_part_reports(name: str, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge parallel and serial pass reports for one shard into a single count report."""
    by_file: dict[str, int] = {}
    dups: list[str] = []
    mismatches: list[str] = []
    exitstatus = 0
    collected = run = unique_run = passed = skipped = failed = xfailed = xpassed = 0
    for rep in reports:
        rc = int(rep.get("exitstatus", 0))
        if rc != 0 and exitstatus == 0:
            exitstatus = rc
        for fp, count in rep.get("by_file", {}).items():
            by_file[fp] = by_file.get(fp, 0) + int(count)
        collected += int(rep.get("collected", 0))
        run += int(rep.get("run", 0))
        unique_run += int(rep.get("unique_run", rep.get("run", 0)))
        passed += int(rep.get("passed", 0))
        skipped += int(rep.get("skipped", 0))
        failed += int(rep.get("failed", 0))
        xfailed += int(rep.get("xfailed", 0))
        xpassed += int(rep.get("xpassed", 0))
        dups.extend(rep.get("duplicate_nodeids", ()))
        mm = rep.get("collection_mismatch", "")
        if mm:
            mismatches.append(str(mm))
    return {
        "part": name,
        "by_file": dict(sorted(by_file.items())),
        "files": sorted(by_file),
        "collected": collected,
        "run": run,
        "unique_run": unique_run,
        "duplicate_nodeids": sorted(set(dups)),
        "collection_mismatch": "; ".join(mismatches),
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "xfailed": xfailed,
        "xpassed": xpassed,
        "exitstatus": exitstatus,
    }


def run_part(
    spec: str,
    counts_out: Path | None,
    pytest_args: Sequence[str] = (),
    *,
    root: Path = ROOT,
    timings_path: Path = TIMINGS_PATH,
    durations_out: Path | None = None,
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
            "unique_run": 0,
            "duplicate_nodeids": [],
            "collection_mismatch": "",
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

    serial_in_part = sorted(set(part_files) & set(full.get("serial_files", ())))
    if serial_in_part and _uses_xdist(pytest_args):
        _, user_expr = _extract_marker_expr(pytest_args)
        by_file_serial = full.get("by_file_serial", {})
        non_serial_count = sum(full["by_file"][f] - by_file_serial.get(f, 0) for f in part_files)
        reports: list[dict[str, Any]] = []
        rc_final = 0
        with tempfile.TemporaryDirectory(prefix="pytest-parts-split-") as tmp:
            if non_serial_count > 0:
                par_out = Path(tmp) / "par.json"
                par_args = _with_marker_filter(pytest_args, "not serial")
                rc_par = _run_with_plugin(
                    "run", par_out, [*par_args, *part_files], root=root, part_name=name, durations_out=durations_out
                )
                if rc_par != 0 and not (user_expr and rc_par == 5):
                    rc_final = rc_par
                if par_out.is_file():
                    reports.append(json.loads(par_out.read_text(encoding="utf-8")))
            ser_out = Path(tmp) / "ser.json"
            print(f"== pytest part {name} (serial): {len(serial_in_part)} files", flush=True)
            ser_args = _with_marker_filter(_serial_args(pytest_args), "serial")
            rc_ser = _run_with_plugin(
                "run", ser_out, [*ser_args, *serial_in_part], root=root, part_name=name, durations_out=durations_out
            )
            if rc_ser != 0 and not (user_expr and rc_ser == 5) and rc_final == 0:
                rc_final = rc_ser
            if ser_out.is_file():
                reports.append(json.loads(ser_out.read_text(encoding="utf-8")))
        if user_expr and rc_final == 0 and sum(int(r.get("collected", 0)) for r in reports) == 0:
            rc_final = 5
        merged = merge_part_reports(name, reports)
        if user_expr:
            merged["exitstatus"] = rc_final
        if counts_out is not None:
            counts_out.parent.mkdir(parents=True, exist_ok=True)
            counts_out.write_text(json.dumps(merged, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return rc_final

    with tempfile.TemporaryDirectory(prefix="pytest-parts-run-") as tmp:
        return _run_with_plugin(
            "run", counts_out or Path(tmp) / "counts.json", [*pytest_args, *part_files],
            root=root, part_name=name, durations_out=durations_out,
        )


def run_suite(
    jobs: str | int,
    pytest_args: Sequence[str],
    *,
    root: Path = ROOT,
    durations_out: Path | None = None,
) -> int:
    """Run a pytest command in parallel (with ``jobs`` workers), isolating any ``@pytest.mark.serial`` tests."""
    parsed = parse_jobs(str(jobs))
    env = _child_env()

    def run(args: Sequence[str]) -> int:
        if durations_out is None:
            return int(subprocess.run([sys.executable, "-m", "pytest", *args], cwd=root, env=env, check=False).returncode)
        with tempfile.TemporaryDirectory(prefix="pytest-suite-run-") as out_dir:
            return _run_with_plugin("run", Path(out_dir) / "counts.json", args, root=root, durations_out=durations_out)

    if parsed == 1:
        return run(_serial_args(pytest_args))
    args = xdist_args(parsed)
    with tempfile.TemporaryDirectory(prefix="pytest-suite-collect-") as tmp:
        full_path = Path(tmp) / "full.json"
        rc, full = collect_counts(full_path, pytest_args, root=root)
        if rc != 0:
            return rc
    serial_files = full.get("serial_files", ())
    if not serial_files:
        return run([*args, *pytest_args])
    by_file_serial = full.get("by_file_serial", {})
    non_serial_count = sum(v - by_file_serial.get(k, 0) for k, v in full.get("by_file", {}).items())
    rc_final = 0
    if non_serial_count > 0:
        par_args = _with_marker_filter(pytest_args, "not serial")
        rc_par = run([*args, *par_args])
        if rc_par != 0:
            rc_final = rc_par
    print(f"== serial pass: {len(serial_files)} file(s)", flush=True)
    ser_args = _with_marker_filter(_serial_args(pytest_args), "serial")
    rc_ser = run(ser_args)
    if rc_ser != 0 and rc_final == 0:
        rc_final = rc_ser
    return rc_final


def _timings_lock_path(timings_path: Path) -> Path:
    digest = hashlib.sha256(str(timings_path.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"onmysayso-pytest-timings-{digest}.lock"


def _write_merged_timings(
    timings_path: Path,
    measured: Mapping[str, float],
    *,
    replace: bool,
    root: Path,
) -> int:
    """Serialize read-merge-write with an exclusive file lock and replace ``timings_path`` atomically."""
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _timings_lock_path(timings_path)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        merged: dict[str, float] = {}
        if not replace and timings_path.is_file():
            for k, v in load_timings(timings_path).items():
                if (root / k).is_file():
                    merged[k] = v
        for k, v in measured.items():
            merged[str(k)] = round(float(v), 2)
        payload = json.dumps(dict(sorted(merged.items())), indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{timings_path.name}.", suffix=".tmp", dir=timings_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                tmp_fh.write(payload)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_name, timings_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return len(merged)


def _read_timings_payload(out_path: Path) -> tuple[int, dict[str, float] | None]:
    data = json.loads(out_path.read_text(encoding="utf-8"))
    if data.get("exitstatus") != 0:
        return int(data.get("exitstatus") or 1), None
    measured = data.get("durations", {})
    if not isinstance(measured, dict):
        print("FAIL: timings plugin wrote invalid durations payload", file=sys.stderr)
        return 1, None
    return 0, {str(k): float(v) for k, v in measured.items()}


def refresh_timings(
    timings_path: Path,
    pytest_args: Sequence[str] = (),
    *,
    replace: bool = False,
    root: Path = ROOT,
) -> int:
    """Measure per-file durations and update ``timings_path`` (only when every pass exits 0)."""
    measured: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="pytest-timings-") as tmp:
        tmp_path = Path(tmp)
        if _uses_xdist(pytest_args):
            rc, full = collect_counts(tmp_path / "full.json", pytest_args, root=root)
            if rc != 0:
                return rc
            serial_files = full.get("serial_files", ())
            if serial_files:
                by_file_serial = full.get("by_file_serial", {})
                non_serial_count = sum(v - by_file_serial.get(k, 0) for k, v in full.get("by_file", {}).items())
                if non_serial_count > 0:
                    par_out = tmp_path / "par.json"
                    rc_par = _run_with_plugin("timings", par_out, _with_marker_filter(pytest_args, "not serial"), root=root)
                    if rc_par != 0:
                        return rc_par
                    rc_p, par_dur = _read_timings_payload(par_out)
                    if rc_p != 0 or par_dur is None:
                        return rc_p
                    for k, v in par_dur.items():
                        measured[k] = round(measured.get(k, 0.0) + v, 2)
                print(f"== serial timings pass: {len(serial_files)} file(s)", flush=True)
                ser_out = tmp_path / "ser.json"
                rc_ser = _run_with_plugin(
                    "timings", ser_out, _with_marker_filter(_serial_args(pytest_args), "serial"), root=root
                )
                if rc_ser != 0:
                    return rc_ser
                rc_s, ser_dur = _read_timings_payload(ser_out)
                if rc_s != 0 or ser_dur is None:
                    return rc_s
                for k, v in ser_dur.items():
                    measured[k] = round(measured.get(k, 0.0) + v, 2)
            else:
                out_path = tmp_path / "timings.json"
                rc = _run_with_plugin("timings", out_path, pytest_args, root=root)
                if rc != 0:
                    return rc
                rc_d, single = _read_timings_payload(out_path)
                if rc_d != 0 or single is None:
                    return rc_d
                measured = single
        else:
            out_path = tmp_path / "timings.json"
            rc = _run_with_plugin("timings", out_path, _serial_args(pytest_args), root=root)
            if rc != 0:
                return rc
            rc_d, single = _read_timings_payload(out_path)
            if rc_d != 0 or single is None:
                return rc_d
            measured = single
    total = _write_merged_timings(timings_path, measured, replace=replace, root=root)
    print(f"updated {len(measured)} file(s) ({total} total) -> {timings_path}")
    return 0


def timings_from_ci(
    run_id: str | None,
    timings_path: Path = TIMINGS_PATH,
    *,
    root: Path = ROOT,
) -> int:
    """Merge the ``pytest-durations-*`` artifacts of a finished CI run into ``timings_path``; no test runs here."""
    gh = shutil.which("gh")
    if gh is None:
        print("FAIL: timings-from-ci needs the GitHub command line tool (gh)", file=sys.stderr)
        return 1
    if run_id is None:
        listing = subprocess.run(
            [gh, "run", "list", "--workflow", "ci.yml", "--branch", "main", "--status", "success", "--limit", "1",
             "--json", "databaseId", "--jq", ".[].databaseId"],
            cwd=root, capture_output=True, text=True, check=False,
        )
        run_id = listing.stdout.strip()
        if listing.returncode != 0 or not run_id:
            print(f"FAIL: no green ci run on main found {listing.stderr.strip()}", file=sys.stderr)
            return 1
    measured: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="pytest-timings-ci-") as tmp:
        download = subprocess.run(
            [gh, "run", "download", run_id, "--pattern", "pytest-durations-*", "--dir", tmp], cwd=root, check=False
        )
        if download.returncode != 0:
            print(f"FAIL: run {run_id} has no pytest-durations artifacts to download (they are kept 14 days)", file=sys.stderr)
            return 1
        for path in sorted(Path(tmp).rglob("*.json")):
            # load_timings refuses anything but file -> finite seconds; names that are no file here are dropped.
            for name, seconds in load_timings(path).items():
                if (root / name).is_file():
                    measured[name] = measured.get(name, 0.0) + seconds
    if not measured:
        print(f"FAIL: run {run_id} measured no test file of this checkout", file=sys.stderr)
        return 1
    total = _write_merged_timings(timings_path, measured, replace=False, root=root)
    print(f"updated {len(measured)} file(s) ({total} total) from CI run {run_id} -> {timings_path}")
    return 0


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
        if entry.get("collection_mismatch"):
            errors.append(f"part {pname} workers disagreed on collection: {entry.get('collection_mismatch')}")
        dups = entry.get("duplicate_nodeids")
        if dups:
            errors.append(f"part {pname} did not run every test exactly once: {', '.join(dups[:5])}")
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
        if "unique_run" in entry:
            p_unique = entry.get("unique_run")
            if not isinstance(p_unique, int) or p_unique != p_collected:
                errors.append(f"part {pname} ran {p_unique!r} unique tests but collected {p_collected}")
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


def verify_job_results(results: Mapping[str, str], expected: Iterable[str], skipped: Collection[str] = ()) -> list[str]:
    """Every required job must report exactly ``'success'`` (skipped, cancelled, failure or missing all fail), except that a job
    in ``skipped`` must report exactly ``'skipped'`` (checks/site_scope.py says which)."""
    errors: list[str] = []
    expected_list = list(expected)
    if not expected_list:
        return ["expected job list is empty"]
    for name in expected_list:
        state = results.get(name)
        want = "skipped" if name in skipped else "success"
        if state != want:
            errors.append(f"job {name}: expected {want!r}, got {state!r}")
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
    p_run.add_argument("--durations-out", type=Path, default=None)

    p_suite = sub.add_parser("run-suite")
    p_suite.add_argument("--jobs", default="auto")
    p_suite.add_argument("--durations-out", type=Path, default=None)

    p_ci = sub.add_parser("timings-from-ci")
    p_ci.add_argument("run_id", nargs="?", default=None)
    p_ci.add_argument("--timings", type=Path, default=TIMINGS_PATH)

    p_refresh = sub.add_parser("refresh-timings")
    p_refresh.add_argument("--timings", type=Path, default=TIMINGS_PATH)
    p_refresh.add_argument("--replace", action="store_true")

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--full", type=Path, required=True)
    p_verify.add_argument("--parts", type=int, required=True)
    p_verify.add_argument("part_files", nargs="+", type=Path)

    p_needs = sub.add_parser("check-needs")
    p_needs.add_argument("--expected", required=True, help="comma-separated job ids")
    p_needs.add_argument("--results", required=True, help="JSON object mapping job id to result string")
    p_needs.add_argument("--site-only", default="", help="'true' for a website-only pull request; anything else means a full run")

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
        return run_part(args.part, args.counts_out, pytest_extra, timings_path=args.timings, durations_out=args.durations_out)

    if args.cmd == "run-suite":
        try:
            jobs = parse_jobs(args.jobs)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
        return run_suite(jobs, pytest_extra, durations_out=args.durations_out)

    if args.cmd == "timings-from-ci":
        return timings_from_ci(args.run_id, args.timings)

    if args.cmd == "refresh-timings":
        return refresh_timings(args.timings, pytest_extra, replace=args.replace)

    if args.cmd == "verify":
        full = json.loads(args.full.read_text(encoding="utf-8"))
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in args.part_files]
        errors = verify_counts(full, parts, args.parts)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(f"ok: all {full['collected']} tests across {len(full['files'])} files ran in {args.parts} parts, {sum(int(p.get('skipped', 0)) for p in parts)} of them skipped")
        untimed = untimed_files(full["files"], load_timings(TIMINGS_PATH) if TIMINGS_PATH.is_file() else {})
        if untimed:
            # A report, not a failure: the parts are only less even. A new test file has no seconds until someone refreshes them.
            print(f"::notice::{len(untimed)} test file(s) have no seconds in checks/pytest_timings.json; "
                  "refresh with: python3 -m checks.pytest_parts timings-from-ci")
        return 0

    if args.cmd == "check-needs":
        expected = [x.strip() for x in args.expected.split(",") if x.strip()]
        results = json.loads(args.results)
        if not isinstance(results, dict):
            print("FAIL: --results must be a JSON object", file=sys.stderr)
            return 1
        from checks.site_scope import skipped_jobs

        skipped = skipped_jobs(expected, args.site_only == "true")
        errors = verify_job_results(results, expected, skipped)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(f"ok: {len(expected) - len(skipped)} required jobs succeeded, {len(skipped)} left out on purpose")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
