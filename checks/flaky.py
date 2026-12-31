"""Run changed (or given) test files repeatedly under varied conditions to catch flaky tests.

    python3 -m checks.flaky [--base REF] [--budget SECONDS] [--runs N] [--seed SEED] [FILES...]
    python3 -m checks.flaky --once --kind KIND --seed SEED [options] -- FILES...
    python3 -m checks.flaky --nightly-part PART [--seed SEED] [--busy-procs N]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from checks import impacted, pytest_parts

ROOT = impacted.ROOT
DEFAULT_BUDGET = 300.0
DEFAULT_RUNS = 50
RUN_CYCLE: tuple[str, ...] = ("plain", "slow-loop", "order", "busy", "slow-loop", "after-others", "before-others", "env")
# Extra time for each round of an asyncio loop: long enough that tasks that wake 10 ms apart come up in one round, and the one that was
# there first always wins. A race in a call (#49) showed at 11 and 15 ms in every second run; a busy machine did not show it in eighteen.
SLOW_LOOP_MS = (12, 16)
ALT_TIMEZONES: tuple[str, ...] = (
    "Pacific/Auckland",
    "America/Los_Angeles",
    "Asia/Tokyo",
    "Europe/Berlin",
    "Pacific/Honolulu",
    "America/New_York",
    "UTC",
)
_BUSY_WORKER_CODE = "x = 1\nwhile True:\n    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF\n"

_PLUGIN_SOURCE = r'''
import json
import os
import random
from pathlib import Path

_FAILED = set()
_OUTCOMES = {}
_COLLECTED = 0


def _norm_path(item) -> str:
    return str(Path(str(item.path)).resolve())


def pytest_collection_modifyitems(session, config, items) -> None:
    global _COLLECTED
    if os.environ.get("FLAKY_SHUFFLE") == "1":
        seed = int(os.environ.get("FLAKY_SEED", "0"))
        rng = random.Random(seed)
        by_file = {}
        file_order = []
        for item in items:
            key = _norm_path(item)
            if key not in by_file:
                by_file[key] = []
                file_order.append(key)
            by_file[key].append(item)
        if len(file_order) > 1:
            shuffled_files = list(file_order)
            rng.shuffle(shuffled_files)
            if shuffled_files == file_order:
                shuffled_files.reverse()
            file_order = shuffled_files
        new_items = []
        for key in file_order:
            group = by_file[key]
            if len(group) > 1:
                shuffled = list(group)
                rng.shuffle(shuffled)
                if shuffled == group:
                    shuffled.reverse()
                new_items.extend(shuffled)
            else:
                new_items.extend(group)
        items[:] = new_items
    _COLLECTED = len(items)


def pytest_collectreport(report) -> None:
    if report.failed:
        _FAILED.add(report.nodeid)
        _OUTCOMES[report.nodeid] = "failed"


def pytest_configure(config) -> None:
    if delay := float(os.environ.get("FLAKY_LOOP_MS") or 0) / 1000:
        import asyncio.base_events
        import time

        whole_round, most = asyncio.base_events.BaseEventLoop._run_once, 10.0  # seconds for each loop

        def _run_once(self):
            held_up = self.__dict__.get("_flaky_held_up", 0.0)
            if held_up < most:  # a test that counts thousands of empty rounds would take minutes
                self.__dict__["_flaky_held_up"] = held_up + delay
                time.sleep(delay)
            return whole_round(self)

        asyncio.base_events.BaseEventLoop._run_once = _run_once


def pytest_runtest_logreport(report) -> None:
    nid = report.nodeid
    prev = _OUTCOMES.get(nid)
    if report.outcome == "failed":
        _FAILED.add(nid)
        _OUTCOMES[nid] = "failed"
    elif report.outcome == "skipped":
        if hasattr(report, "wasxfail"):
            if prev != "failed":
                _OUTCOMES[nid] = "xfailed"
        elif prev != "failed":
            _OUTCOMES[nid] = "skipped"
    elif report.when == "call" and report.outcome == "passed":
        if hasattr(report, "wasxfail"):
            if prev != "failed":
                _OUTCOMES[nid] = "xpassed"
        elif prev is None:
            _OUTCOMES[nid] = "passed"


def pytest_sessionfinish(session, exitstatus: int) -> None:
    out_path = os.environ.get("FLAKY_OUT")
    if not out_path:
        return
    payload = {
        "collected": _COLLECTED,
        "exitstatus": int(exitstatus),
        "failed": sorted(_FAILED),
        "outcomes": _OUTCOMES,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
'''


@dataclass(frozen=True)
class RunResult:
    suite: str
    kind: str
    seed: int
    targets: tuple[str, ...]
    returncode: int
    failed: tuple[str, ...]
    outcomes: dict[str, str]
    output: str
    duration: float
    timed_out: bool = False
    companions: tuple[str, ...] = ()
    tz: str = ""
    hashseed: str = ""
    busy_procs: int = 0


def default_busy_count() -> int:
    return max(1, os.cpu_count() or 1) + 1


def split_suites(files: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Keep core-py tests in their own pytest process, matching checks/impacted.py."""
    core = sorted({f for f in files if f.startswith("core-py/")})
    other = sorted({f for f in files if not f.startswith("core-py/")})
    out: list[tuple[str, list[str]]] = []
    if other:
        out.append(("root", other))
    if core:
        out.append(("core", core))
    return out


def normalize_rel(path: str, root: Path) -> str:
    p = Path(path)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def select_targets(
    explicit_files: Sequence[str],
    *,
    base: str | None = None,
    root: Path = ROOT,
) -> tuple[list[str], str]:
    """Return sorted target test files and a note describing how they were selected."""
    if explicit_files:
        targets = sorted({normalize_rel(f, root) for f in explicit_files})
        missing = [f for f in targets if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"test file(s) not found: {', '.join(missing)}")
        return targets, "explicit files"
    ref, note = impacted.resolve_base(base, root)
    changed = impacted.changed_files(ref, root)
    discovered = set(impacted.discover_tests(root))
    targets = sorted(f for f in changed if f in discovered and (root / f).is_file())
    ref_label = ref[:12] if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref) else ref
    msg = f"changed vs {ref_label}" + (f" ({note})" if note else "")
    return targets, msg


def choose_companions(
    targets: Sequence[str],
    suite: str,
    all_tests: Sequence[str],
    seconds_map: Mapping[str, float],
    seed: int,
    count: int = 2,
) -> tuple[str, ...]:
    """Pick ``count`` short test files from the same suite, deterministically from ``seed``."""
    target_set = set(targets)
    candidates = [
        f
        for f in all_tests
        if f not in target_set and (f.startswith("core-py/") == (suite == "core"))
    ]
    if not candidates or count <= 0:
        return ()
    candidates.sort(key=lambda f: (seconds_map.get(f, impacted.DEFAULT_SECONDS), f))
    pool = candidates[: max(count, min(len(candidates), 40))]
    rng = random.Random(seed)
    return tuple(rng.sample(pool, min(count, len(pool))))


def choose_env(seed: int, base_env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Pick a deterministic non-default PYTHONHASHSEED and TZ from ``seed``."""
    env = os.environ if base_env is None else base_env
    rng = random.Random(seed)
    hs_int = rng.randint(1, 2**32 - 1)
    if str(hs_int) == env.get("PYTHONHASHSEED"):
        hs_int = (hs_int % (2**32 - 2)) + 1
    cur_tz = env.get("TZ", "")
    tz_choices = [z for z in ALT_TIMEZONES if z != cur_tz] or list(ALT_TIMEZONES)
    return str(hs_int), rng.choice(tz_choices)


@contextmanager
def busy_machine(count: int) -> Iterator[list[int]]:
    """Run ``count`` normal-priority CPU-burning child processes and stop them cleanly by PID."""
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for _ in range(max(0, count)):
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", _BUSY_WORKER_CODE],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        yield [p.pid for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 2.0
        for p in procs:
            if p.poll() is None:
                wait_for = max(0.05, deadline - time.monotonic())
                try:
                    p.wait(timeout=wait_for)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=2.0)


def format_repro(result: RunResult, *, python_exe: str | None = None) -> str:
    """Return ONE copy-pasteable command that replays the exact failing run."""
    exe = python_exe or sys.executable
    cmd = [exe, "-m", "checks.flaky", "--once", "--kind", result.kind, "--seed", str(result.seed)]
    if result.kind in ("after-others", "before-others") and result.companions:
        cmd.extend(["--companions", ",".join(result.companions)])
    elif result.kind == "env":
        if result.tz:
            cmd.extend(["--tz", result.tz])
        if result.hashseed:
            cmd.extend(["--hashseed", result.hashseed])
    elif result.kind == "busy" and result.busy_procs > 0:
        cmd.extend(["--busy-procs", str(result.busy_procs)])
    cmd.append("--")
    cmd.extend(result.targets)
    return shlex.join(cmd)


def run_once(
    kind: str,
    targets: Sequence[str],
    *,
    suite: str = "root",
    seed: int = 0,
    root: Path = ROOT,
    companions: Sequence[str] = (),
    tz: str = "",
    hashseed: str = "",
    busy_procs: int = 0,
    timeout: float | None = None,
    pytest_args: Sequence[str] = ("-q",),
) -> RunResult:
    """Execute one pytest invocation for ``targets`` under the requested ``kind``."""
    target_tuple = tuple(targets)
    comp_tuple = tuple(companions)
    if kind == "after-others":
        files_arg = [*comp_tuple, *target_tuple]
    elif kind == "before-others":
        files_arg = [*target_tuple, *comp_tuple]
    else:
        files_arg = list(target_tuple)

    if kind == "busy" and busy_procs <= 0:
        busy_procs = default_busy_count()

    with tempfile.TemporaryDirectory(prefix="flaky-run-") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "_flaky_plugin.py").write_text(_PLUGIN_SOURCE, encoding="utf-8")
        out_file = tmp_path / "result.json"
        basetemp = tmp_path / "basetemp"
        cachedir = tmp_path / "cache"

        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["FLAKY_OUT"] = str(out_file)
        env["FLAKY_SEED"] = str(seed)
        env["FLAKY_KIND"] = kind
        env["FLAKY_SHUFFLE"] = "1" if kind == "order" else "0"
        env["FLAKY_LOOP_MS"] = str(SLOW_LOOP_MS[seed % len(SLOW_LOOP_MS)]) if kind == "slow-loop" else ""
        env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(tmp_path)
        if kind == "env":
            if not hashseed or not tz:
                def_hs, def_tz = choose_env(seed, env)
                hashseed = hashseed or def_hs
                tz = tz or def_tz
            env["PYTHONHASHSEED"] = hashseed
            env["TZ"] = tz

        config_args = ["-c", str(root / "pyproject.toml")] if (root / "pyproject.toml").is_file() else []
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            *config_args,
            "-p",
            "_flaky_plugin",
            f"--basetemp={basetemp}",
            "-o",
            f"cache_dir={cachedir}",
            *pytest_args,
            *files_arg,
        ]
        t0 = time.monotonic()
        timed_out = False
        output = ""
        rc = 1
        try:
            if kind == "busy":
                with busy_machine(busy_procs):
                    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout, check=False)
            else:
                proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout, check=False)
            rc = int(proc.returncode)
            output = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            output = (stdout + ("\n" + stderr if stderr else "")).strip()

        duration = time.monotonic() - t0
        failed: tuple[str, ...] = ()
        outcomes: dict[str, str] = {}
        if out_file.is_file():
            data = json.loads(out_file.read_text(encoding="utf-8"))
            failed = tuple(data.get("failed", ()))
            outcomes = {str(k): str(v) for k, v in data.get("outcomes", {}).items()}

    return RunResult(
        suite=suite,
        kind=kind,
        seed=seed,
        targets=target_tuple,
        returncode=rc,
        failed=failed,
        outcomes=outcomes,
        output=output,
        duration=duration,
        timed_out=timed_out,
        companions=comp_tuple,
        tz=tz,
        hashseed=hashseed,
        busy_procs=busy_procs if kind == "busy" else 0,
    )


def _tail_lines(text: str, limit: int = 30) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-limit:]) if len(lines) > limit else text


def run_flaky(
    targets: Sequence[str],
    *,
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    max_runs: int = DEFAULT_RUNS,
    base_seed: int | None = None,
    busy_procs: int | None = None,
) -> int:
    """Run ``targets`` in turn across all flake-finding modes until failure, ``max_runs``, or ``budget``."""
    if not targets:
        print("flaky: no changed test files; nothing to run")
        return 0
    suites = split_suites(targets)
    all_tests = impacted.discover_tests(root)
    seconds_map = impacted.load_seconds(root)
    outer_seed = random.SystemRandom().randint(1, 2**31 - 1) if base_seed is None else base_seed
    n_busy = default_busy_count() if busy_procs is None else busy_procs
    deadline = time.monotonic() + budget
    runs_done = 0

    for run_idx in range(max_runs):
        kind = RUN_CYCLE[run_idx % len(RUN_CYCLE)]
        if run_idx > 0 and time.monotonic() >= deadline:
            print(f"flaky: stopped on {budget:g}s budget after {runs_done} passing run(s) (outer seed={outer_seed})")
            return 0
        run_seed = outer_seed + run_idx * 97
        for suite_name, suite_files in suites:
            remaining = deadline - time.monotonic()
            if run_idx > 0 and remaining <= 0:
                print(f"flaky: stopped on {budget:g}s budget after {runs_done} passing run(s) (outer seed={outer_seed})")
                return 0
            timeout = max(1.0, remaining) if budget > 0 else None
            companions: tuple[str, ...] = ()
            tz = ""
            hashseed = ""
            if kind in ("after-others", "before-others"):
                companions = choose_companions(suite_files, suite_name, all_tests, seconds_map, run_seed)
            elif kind == "env":
                hashseed, tz = choose_env(run_seed)

            res = run_once(
                kind,
                suite_files,
                suite=suite_name,
                seed=run_seed,
                root=root,
                companions=companions,
                tz=tz,
                hashseed=hashseed,
                busy_procs=n_busy if kind == "busy" else 0,
                timeout=timeout,
            )
            if res.timed_out:
                if run_idx == 0:  # says nothing about the tests: they run in full elsewhere, a hanging one shows there
                    print(f"flaky: stopped on {budget:g}s budget after 0 passing run(s): one plain run takes longer. Name fewer files or raise --budget.")
                    return 0
                print(
                    f"flaky: stopped on {budget:g}s budget after {runs_done} passing run(s) "
                    f"(run {run_idx + 1} {kind} hit budget; outer seed={outer_seed})"
                )
                return 0
            if res.returncode != 0:
                if run_idx == 0 and kind == "plain":
                    print(f"flaky: FAILING TEST (failed on first plain run, not flaky; suite={suite_name}, seed={run_seed})")
                else:
                    print(f"flaky: FLAKY TEST (run {run_idx + 1}, kind={kind}, suite={suite_name}, seed={run_seed})")
                if res.failed:
                    for nid in res.failed:
                        print(f"  failed: {nid}")
                else:
                    print("  failed: (pytest exited non-zero without a recorded failing nodeid)")
                print(f"repro: {format_repro(res)}")
                if res.output:
                    print(_tail_lines(res.output))
                return 1
            print(f"flaky: ok run {run_idx + 1}/{max_runs} [{suite_name}] kind={kind} seed={run_seed} ({res.duration:.2f}s)", flush=True)
        runs_done += 1

    print(f"flaky: passed {runs_done} run(s) across {len(targets)} file(s) (outer seed={outer_seed})")
    return 0


def compare_outcomes(runs: Sequence[Mapping[str, str]]) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    """Return ``(flaky, always_failed)`` across multiple runs' nodeid -> outcome maps."""
    all_ids = sorted({nid for run in runs for nid in run})
    flaky: list[tuple[str, list[str]]] = []
    always_failed: list[tuple[str, list[str]]] = []
    for nid in all_ids:
        states = [run.get(nid, "missing") for run in runs]
        has_pass = any(s == "passed" for s in states)
        has_fail = any(s == "failed" for s in states)
        if has_pass and has_fail:
            flaky.append((nid, states))
        elif has_fail and not has_pass:
            always_failed.append((nid, states))
    return flaky, always_failed


def _nightly_files(part: str, root: Path) -> list[str]:
    if part == "core":
        return sorted(f for f in impacted.discover_tests(root) if f.startswith("core-py/"))
    if "/" in part:
        idx, total = pytest_parts.parse_part(part)
        with tempfile.TemporaryDirectory(prefix="flaky-collect-") as tmp:
            full_path = Path(tmp) / "full.json"
            rc, full = pytest_parts.collect_counts(full_path, root=root)
            if rc != 0:
                raise RuntimeError(f"failed to collect pytest counts (exit {rc})")
        timings = pytest_parts.load_timings(pytest_parts.TIMINGS_PATH) if pytest_parts.TIMINGS_PATH.is_file() else {}
        return pytest_parts.split_files(full["files"], total, timings)[idx - 1]
    raise ValueError(f"invalid --nightly-part {part!r}: expected K/N or 'core'")


def _write_summary(markdown: str) -> None:
    print(markdown)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")


def run_nightly_part(
    part: str,
    *,
    root: Path = ROOT,
    seed: int = 0,
    busy_procs: int | None = None,
    files_override: Sequence[str] | None = None,
) -> int:
    """Run one split suite part three times (pass 3 busy) and report tests that flipped."""
    files = list(files_override) if files_override is not None else _nightly_files(part, root)
    n_busy = default_busy_count() if busy_procs is None else busy_procs
    suite = "core" if part == "core" else "root"
    if not files:
        _write_summary(f"### Nightly flaky ({part})\n\nNo files in this part.\n")
        return 0

    modes = ("plain", "plain", "busy")
    outcomes: list[dict[str, str]] = []
    for i, mode in enumerate(modes, 1):
        res = run_once(
            mode,
            files,
            suite=suite,
            seed=seed + i,
            root=root,
            busy_procs=n_busy if mode == "busy" else 0,
        )
        print(f"nightly {part} pass {i}/3 ({mode}): exit={res.returncode} failed={len(res.failed)} ({res.duration:.1f}s)", flush=True)
        outcomes.append(res.outcomes)

    flaky, always_failed = compare_outcomes(outcomes)
    lines = [f"### Nightly flaky ({part})", ""]
    if flaky:
        lines.append(f"Found {len(flaky)} flaky test(s) (passed in one run, failed in another):")
        lines.append("")
        lines.append("| Test | Pass 1 (plain) | Pass 2 (plain) | Pass 3 (busy) |")
        lines.append("| --- | --- | --- | --- |")
        for nid, states in flaky:
            lines.append(f"| `{nid}` | {states[0]} | {states[1]} | {states[2]} |")
        lines.append("")
        lines.append("Note: opening a GitHub issue requires `issues: write` permission, so it is omitted here.")
    else:
        lines.append("No flaky tests found across 3 runs (plain, plain, busy).")
    if always_failed:
        lines.append("")
        lines.append(f"Also failed in all runs where executed ({len(always_failed)}):")
        for nid, states in always_failed[:30]:
            lines.append(f"- `{nid}` ({', '.join(states)})")
    _write_summary("\n".join(lines))
    return 1 if flaky else 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Catch flaky tests by repeating them under varied conditions.")
    parser.add_argument("files", nargs="*", help="Optional explicit test files (default: changed since origin/main).")
    parser.add_argument("--base", default=None, help="Git ref to diff against (default: merge-base with origin/main).")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help=f"Time budget in seconds (default: {DEFAULT_BUDGET:g}).")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help=f"Max runs (default: {DEFAULT_RUNS}).")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic starting seed.")
    parser.add_argument("--busy-procs", type=int, default=None, help="Number of busy worker processes (default: cpu_count + 1).")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    # Replay a single run exactly as printed by a failure.
    parser.add_argument("--once", action="store_true", help="Run a single invocation (used by repro commands).")
    parser.add_argument("--kind", choices=sorted(set(RUN_CYCLE)), default="plain", help="Run kind for --once.")
    parser.add_argument("--companions", default="", help="Comma-separated companion files for --once after-others/before-others.")
    parser.add_argument("--tz", default="", help="TZ value for --once --kind env.")
    parser.add_argument("--hashseed", default="", help="PYTHONHASHSEED value for --once --kind env.")
    # Nightly 3-pass comparison for one split part.
    parser.add_argument("--nightly-part", default=None, help="Run a suite part (K/N or core) 3 times (one busy) and report flips.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.budget < 0:
        parser.error("--budget must be >= 0")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    root = args.root.resolve()

    if args.nightly_part is not None:
        return run_nightly_part(
            args.nightly_part,
            root=root,
            seed=0 if args.seed is None else args.seed,
            busy_procs=args.busy_procs,
            files_override=[normalize_rel(f, root) for f in args.files] if args.files else None,
        )

    try:
        targets, note = select_targets(args.files, base=args.base, root=root)
    except FileNotFoundError as exc:
        print(f"flaky: {exc}", file=sys.stderr)
        return 2

    if args.once:
        if not targets:
            print("flaky: --once needs at least one test file", file=sys.stderr)
            return 2
        companions = tuple(c for c in args.companions.split(",") if c)
        seed = 0 if args.seed is None else args.seed
        suites = split_suites(targets)
        if len(suites) > 1:
            print("flaky: --once cannot mix core-py and non-core test files in one process", file=sys.stderr)
            return 2
        suite_name, suite_files = suites[0]
        res = run_once(
            args.kind,
            suite_files,
            suite=suite_name,
            seed=seed,
            root=root,
            companions=companions,
            tz=args.tz,
            hashseed=args.hashseed,
            busy_procs=default_busy_count() if args.busy_procs is None else args.busy_procs,
        )
        if res.output:
            print(res.output)
        return res.returncode

    if not targets:
        print(f"flaky: no changed test files ({note}); nothing to run")
        return 0
    print(f"flaky: {len(targets)} file(s) ({note}), budget={args.budget:g}s, max_runs={args.runs}")
    return run_flaky(
        targets,
        root=root,
        budget=args.budget,
        max_runs=args.runs,
        base_seed=args.seed,
        busy_procs=args.busy_procs,
    )


if __name__ == "__main__":
    sys.exit(main())
