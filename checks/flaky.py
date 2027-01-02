"""Prove new and changed tests are steady before merge by running them across varied conditions.

    python3 -m checks.flaky [--base REF] [--budget SECONDS] [--runs N] [--min-rounds N] [--seed SEED] [FILES...]
    python3 -m checks.flaky plan --base REF --out PLAN_JSON [--target-seconds S] [--min-rounds N] [--sample-cap N] [--max-shards N] [--seed SEED]
    python3 -m checks.flaky part K/N --plan PLAN_JSON --out PART_JSON [--budget SECONDS] [--busy-procs N]
    python3 -m checks.flaky verify --plan PLAN_JSON [--parts N] PART_JSON...
    python3 -m checks.flaky --once --kind KIND --seed SEED [options] -- TARGETS...
    python3 -m checks.flaky --nightly-part PART [--seed SEED] [--busy-procs N]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from checks import impacted, pytest_parts

ROOT = impacted.ROOT
EXCEPTIONS_PATH = Path(__file__).resolve().parent / "flaky_exceptions.toml"
DEFAULT_BUDGET = 300.0
SHARD_TARGET_SECONDS = 180.0
INVOCATION_OVERHEAD_S = 2.0
DEFAULT_TEST_SECONDS = 2.0
DEFAULT_SAMPLE_CAP = 40
DEFAULT_MAX_SHARDS = 60
RUN_CYCLE: tuple[str, ...] = (
    "plain",
    "slow-loop",
    "order",
    "busy",
    "stall",
    "slow-loop",
    "after-others",
    "before-others",
    "env",
)
REQUIRED_KINDS: tuple[str, ...] = tuple(dict.fromkeys(RUN_CYCLE))
KIND_MULTIPLIER: dict[str, float] = {
    "plain": 1.0,
    "order": 1.0,
    "env": 1.0,
    "after-others": 1.15,
    "before-others": 1.15,
    "slow-loop": 1.5,
    "stall": 2.0,
    "busy": 2.5,
}
# Two full cycles of RUN_CYCLE (18 rounds): every distinct kind runs at least twice with different
# seeds, orders, companion pairs, envs, and stall timings (slow-loop runs four times).
DEFAULT_MIN_ROUNDS = len(RUN_CYCLE) * 2
DEFAULT_RUNS = DEFAULT_MIN_ROUNDS

# Extra time for each round of an asyncio loop: long enough that tasks that wake 10 ms apart come up in one round, and the one that was
# there first always wins. A race in a call (#49) showed at 11 and 15 ms in every second run; a busy machine did not show it in eighteen.
SLOW_LOOP_MS = (12, 16)
# GIL + event loop freeze duration range for kind="stall" (ms), simulating a loaded machine pause.
STALL_MS = (250, 400)
STALL_DELAY_MS = (1, 15)
STALL_MAX_TOTAL_S = 10.0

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
_DYNAMIC_CALLS = frozenset({"eval", "exec", "globals", "locals", "vars", "getattr", "__import__", "import_module"})
_XUNIT_MODULE_HOOKS = frozenset({"setup_module", "teardown_module", "setup_function", "teardown_function"})
_XUNIT_CLASS_HOOKS = frozenset({"setup_class", "teardown_class", "setup_method", "teardown_method"})
_GLOB_CHARS = frozenset("*?[]")

_PLUGIN_SOURCE = r'''
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import pytest

try:
    from _pytest.skipping import evaluate_skip_marks, evaluate_xfail_marks
except ImportError:
    evaluate_skip_marks = None
    evaluate_xfail_marks = None

_FAILED = set()
_OUTCOMES = {}
_MARKER_SKIPPED = {}
_SKIP_REASONS = {}
_DURATIONS = {}
_COLLECTED = 0
_COLLECTED_IDS = []

_STALL_ACTIVE = os.environ.get("FLAKY_KIND") == "stall"
_STALL_MIN_S = float(os.environ.get("FLAKY_STALL_MIN_MS") or 250) / 1000.0
_STALL_MAX_S = float(os.environ.get("FLAKY_STALL_MAX_MS") or 400) / 1000.0
_STALL_DELAY_MIN_S = float(os.environ.get("FLAKY_STALL_DELAY_MIN_MS") or 1) / 1000.0
_STALL_DELAY_MAX_S = float(os.environ.get("FLAKY_STALL_DELAY_MAX_MS") or 15) / 1000.0
_STALL_MAX_TOTAL_S = float(os.environ.get("FLAKY_STALL_MAX_TOTAL_S") or 10.0)
_STALL_LOCK = threading.Lock()
_STALL_RNG = random.Random(int(os.environ.get("FLAKY_SEED", "0")))
_STALL_STATE = {"total": 0.0, "test_stalled": False}
_real_monotonic = time.monotonic  # a test may make up the time; a stall that waited for that clock would never end


def _do_gil_stall(dur_s: float) -> None:
    if dur_s <= 0:
        return
    if not _STALL_LOCK.acquire(blocking=False):
        return
    try:
        if _STALL_STATE["test_stalled"] or _STALL_STATE["total"] >= _STALL_MAX_TOTAL_S:
            return
        actual = min(dur_s, _STALL_MAX_TOTAL_S - _STALL_STATE["total"])
        if actual <= 0:
            return
        _STALL_STATE["test_stalled"] = True
        _STALL_STATE["total"] += actual
        old = sys.getswitchinterval()
        sys.setswitchinterval(actual + 1.0)
        end = _real_monotonic() + actual
        try:
            while _real_monotonic() < end:
                pass
        finally:
            sys.setswitchinterval(old)
    finally:
        _STALL_LOCK.release()


def _norm_path(item) -> str:
    return str(Path(str(item.path)).resolve())


def pytest_collection_modifyitems(session, config, items) -> None:
    global _COLLECTED, _COLLECTED_IDS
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
    _COLLECTED_IDS = [item.nodeid for item in items]


def pytest_collectreport(report) -> None:
    if report.failed:
        _FAILED.add(report.nodeid)
        _OUTCOMES[report.nodeid] = "failed"


def pytest_configure(config) -> None:
    if delay := float(os.environ.get("FLAKY_LOOP_MS") or 0) / 1000:
        import asyncio.base_events

        whole_round, most = asyncio.base_events.BaseEventLoop._run_once, 10.0  # seconds for each loop

        def _run_once(self):
            held_up = self.__dict__.get("_flaky_held_up", 0.0)
            if held_up < most:  # a test that counts thousands of empty rounds would take minutes
                self.__dict__["_flaky_held_up"] = held_up + delay
                time.sleep(delay)
            return whole_round(self)

        asyncio.base_events.BaseEventLoop._run_once = _run_once
    elif _STALL_ACTIVE:
        import asyncio.base_events

        whole_round = asyncio.base_events.BaseEventLoop._run_once

        def _run_once_stall(self):
            if _STALL_RNG.random() < 0.25:
                _do_gil_stall(_STALL_RNG.uniform(_STALL_MIN_S, _STALL_MAX_S))
            return whole_round(self)

        asyncio.base_events.BaseEventLoop._run_once = _run_once_stall


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if not _STALL_ACTIVE:
        yield
        return
    with _STALL_LOCK:
        _STALL_STATE["total"] = 0.0
        _STALL_STATE["test_stalled"] = False
    delay = _STALL_RNG.uniform(_STALL_DELAY_MIN_S, _STALL_DELAY_MAX_S)
    dur = _STALL_RNG.uniform(_STALL_MIN_S, _STALL_MAX_S)
    stop = threading.Event()

    def _staller():
        if not stop.wait(delay):
            _do_gil_stall(dur)

    thread = threading.Thread(target=_staller, name="flaky-stall", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.outcome != "skipped":
        return
    nid = item.nodeid
    if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
        _SKIP_REASONS.setdefault(nid, str(report.longrepr[2]).removeprefix("Skipped: ").strip())
    elif hasattr(report, "wasxfail") and report.wasxfail:
        _SKIP_REASONS.setdefault(nid, str(report.wasxfail).strip())
    if call.when == "setup" and not hasattr(report, "wasxfail") and evaluate_skip_marks is not None:
        skip_res = evaluate_skip_marks(item)
        if skip_res is not None:
            _MARKER_SKIPPED[nid] = str(skip_res.reason or "skip marker")
    elif hasattr(report, "wasxfail") and evaluate_xfail_marks is not None:
        xfail_res = evaluate_xfail_marks(item)
        if xfail_res is not None:
            _MARKER_SKIPPED[nid] = f"xfail: {xfail_res.reason or 'xfail marker'}"


def pytest_runtest_logreport(report) -> None:
    nid = report.nodeid
    _DURATIONS[nid] = _DURATIONS.get(nid, 0.0) + float(getattr(report, "duration", 0.0))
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
        "collected_nodeids": _COLLECTED_IDS,
        "exitstatus": int(exitstatus),
        "failed": sorted(_FAILED),
        "outcomes": _OUTCOMES,
        "marker_skipped": _MARKER_SKIPPED,
        "skip_reasons": _SKIP_REASONS,
        "durations": _DURATIONS,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
'''

_NORMAL_PROBE_PLUGIN_SOURCE = r'''
import json
from pathlib import Path

_OUTCOMES = {}


def pytest_addoption(parser) -> None:
    parser.addoption("--flaky-normal-out", default="")


def pytest_runtest_logreport(report) -> None:
    nid = report.nodeid
    prev = _OUTCOMES.get(nid)
    if report.outcome == "failed":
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
    out_path = session.config.getoption("--flaky-normal-out")
    if not out_path:
        return
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"outcomes": _OUTCOMES}, sort_keys=True) + "\n", encoding="utf-8")
'''


@dataclass(frozen=True)
class ExceptionEntry:
    pattern: str
    reason: str


@dataclass(frozen=True)
class Selection:
    direct: tuple[str, ...]
    indirect: tuple[tuple[str, int], ...]
    note: str
    errors: tuple[str, ...] = ()
    head_nodeids: tuple[str, ...] | None = None
    added_nodeids: frozenset[str] = field(default_factory=frozenset)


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
    collected_nodeids: tuple[str, ...] = ()
    marker_skipped: dict[str, str] = field(default_factory=dict)
    skip_reasons: dict[str, str] = field(default_factory=dict)
    durations: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _ParsedModule:
    tests: dict[str, str]
    test_refs: dict[str, frozenset[str]]
    non_tests: dict[str, str]
    non_test_refs: dict[str, frozenset[str]]
    autouse: frozenset[str]
    hooks: dict[str, str]
    hook_refs: dict[str, frozenset[str]]
    other_stmts: tuple[str, ...]
    other_refs: frozenset[str]
    import_stars: tuple[str, ...]
    has_dynamic: bool
    class_tests: dict[str, tuple[str, ...]]
    class_headers: dict[str, str]
    class_header_refs: dict[str, frozenset[str]]
    class_non_tests: dict[str, dict[str, str]]
    class_non_test_refs: dict[str, dict[str, frozenset[str]]]
    class_autouse: dict[str, frozenset[str]]
    class_other: dict[str, tuple[str, ...]]
    class_bases: dict[str, frozenset[str]]
    risky_classes: frozenset[str]


def default_busy_count() -> int:
    return max(1, os.cpu_count() or 1) + 1


def split_suites(targets: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Keep core-py tests in their own pytest process, matching checks/impacted.py."""
    core = sorted({t for t in targets if t.split("::", 1)[0].startswith("core-py/")})
    other = sorted({t for t in targets if not t.split("::", 1)[0].startswith("core-py/")})
    out: list[tuple[str, list[str]]] = []
    if other:
        out.append(("root", other))
    if core:
        out.append(("core", core))
    return out


def normalize_rel(path: str, root: Path) -> str:
    if "::" in path:
        file_part, rest = path.split("::", 1)
        return f"{normalize_rel(file_part, root)}::{rest}"
    p = Path(path)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def nodeid_file(nodeid: str) -> str:
    return nodeid.split("[", 1)[0].split("::", 1)[0]


def nodeid_base(nodeid: str) -> str:
    return nodeid.split("[", 1)[0]


def selector_matches_nodeid(selector: str, nodeid: str) -> bool:
    return selector == nodeid or selector == nodeid_base(nodeid) or selector == nodeid_file(nodeid)


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _validate_exception_pattern(pattern: str, path: Path, index: int) -> str:
    pat = pattern.strip().replace("\\", "/")
    if not pat:
        raise ValueError(f"{path}: exception #{index} must have a non-empty 'pattern'")
    if pat.startswith("/"):
        raise ValueError(f"{path}: exception #{index} pattern must be repo-relative: {pat!r}")
    if pat.endswith("/"):
        raise ValueError(f"{path}: exception #{index}: folder-wide pattern {pat!r} is rejected")
    file_part = pat.split("::", 1)[0]
    if any(ch in file_part for ch in _GLOB_CHARS):
        raise ValueError(f"{path}: exception #{index}: glob pattern {pat!r} is rejected")
    if file_part in (".", "..") or ".." in PurePosixPath(file_part).parts:
        raise ValueError(f"{path}: exception #{index}: invalid pattern {pat!r}")
    if "::" not in pat and not file_part.endswith(".py"):
        raise ValueError(f"{path}: exception #{index}: folder-wide or non-file pattern {pat!r} is rejected")
    return pat


def load_exceptions(path: Path = EXCEPTIONS_PATH) -> tuple[ExceptionEntry, ...]:
    """Load and validate explicit flaky-test exceptions from TOML."""
    if not path.is_file():
        return ()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"exception"}:
        raise ValueError(f"{path}: only [[exception]] entries are allowed")
    raw_entries = data.get("exception", [])
    if not isinstance(raw_entries, list):
        raise ValueError(f"{path}: 'exception' must be a list of tables")
    entries: list[ExceptionEntry] = []
    for i, item in enumerate(raw_entries, 1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: exception #{i} must be a table")
        extra = set(item) - {"pattern", "reason"}
        if extra:
            raise ValueError(f"{path}: exception #{i} has unknown key(s): {', '.join(sorted(extra))}")
        pattern = item.get("pattern")
        reason = item.get("reason")
        if not isinstance(pattern, str):
            raise ValueError(f"{path}: exception #{i} must have a non-empty 'pattern'")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}: exception #{i} must have a non-empty 'reason'")
        entries.append(ExceptionEntry(pattern=_validate_exception_pattern(pattern, path, i), reason=reason.strip()))
    return tuple(entries)


def match_exception(target: str, exceptions: Sequence[ExceptionEntry]) -> ExceptionEntry | None:
    """Return the first exception matching a concrete file, base selector, or nodeid."""
    base = nodeid_base(target)
    file_part = nodeid_file(target)
    for entry in exceptions:
        pat = entry.pattern
        if target == pat or base == pat or file_part == pat:
            return entry
    return None


# ------------------------------------------------------------------ AST parsing & simple selection


def _fixture_info(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool, str, bool]:
    """Return ``(is_fixture, is_autouse, fixture_name, is_dynamic_name)``."""
    for dec in node.decorator_list:
        call_args: list[ast.keyword] = []
        target = dec
        if isinstance(dec, ast.Call):
            target = dec.func
            call_args = dec.keywords
        is_fix = (isinstance(target, ast.Name) and target.id == "fixture") or (
            isinstance(target, ast.Attribute) and target.attr == "fixture"
        )
        if not is_fix:
            continue
        is_auto = False
        fix_name = node.name
        dyn_name = False
        for kw in call_args:
            if kw.arg == "autouse":
                is_auto = bool(kw.value.value) if isinstance(kw.value, ast.Constant) else True
            elif kw.arg == "name":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    fix_name = kw.value.value
                else:
                    dyn_name = True
        return True, is_auto, fix_name, dyn_name
    return False, False, node.name, False


def _collect_refs(node: ast.AST, *, include_params: bool = False, include_self_attrs: bool = False) -> frozenset[str]:
    refs: set[str] = set()
    if include_params and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.arg not in ("self", "cls"):
                refs.add(arg.arg)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            refs.add(sub.id)
        elif include_self_attrs and isinstance(sub, ast.Attribute):
            if isinstance(sub.value, ast.Name) and sub.value.id in ("self", "cls"):
                refs.add(sub.attr)
        elif isinstance(sub, ast.Call):
            fn = sub.func
            attr = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if attr in ("usefixtures", "getfixturevalue"):
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        refs.add(arg.value)
    return frozenset(refs)


def _has_dynamic_lookup(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _DYNAMIC_CALLS:
                return True
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                return True
            if (isinstance(fn, ast.Attribute) and fn.attr == "getfixturevalue") or (
                isinstance(fn, ast.Name) and fn.id == "getfixturevalue"
            ):
                if not node.args or not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    return True
    return False


def _base_names(bases: Sequence[ast.expr]) -> frozenset[str]:
    names: set[str] = set()
    for b in bases:
        if isinstance(b, ast.Name):
            names.add(b.id)
        elif isinstance(b, ast.Attribute):
            names.add(b.attr)
    return frozenset(names)


def _dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _assign_names(stmt: ast.Assign | ast.AnnAssign) -> list[str] | None:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
    names: list[str] = []
    for t in targets:
        if isinstance(t, ast.Name):
            names.append(t.id)
        else:
            return None
    return names


def _strip_leading_docstring(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    items = list(body)
    if items and isinstance(items[0], ast.Expr) and isinstance(items[0].value, ast.Constant) and isinstance(items[0].value.value, str):
        return items[1:]
    return items


def _class_has_tests(stmt: ast.ClassDef) -> bool:
    for m in stmt.body:
        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test"):
            return True
        if isinstance(m, ast.ClassDef) and (m.name.startswith("Test") or _class_has_tests(m)):
            return True
    return False


def _reverse_closure(changed: set[str], deps: Mapping[str, frozenset[str]]) -> set[str]:
    rev: dict[str, set[str]] = defaultdict(set)
    for owner, refs in deps.items():
        for ref in refs:
            rev[ref].add(owner)
    affected = set(changed)
    q = deque(changed)
    while q:
        cur = q.popleft()
        for nxt in rev.get(cur, ()):
            if nxt not in affected:
                affected.add(nxt)
                q.append(nxt)
    return affected


def _parse_module_simple(source: str) -> _ParsedModule | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    tests: dict[str, str] = {}
    test_refs: dict[str, frozenset[str]] = {}
    non_tests: dict[str, str] = {}
    non_test_refs: dict[str, frozenset[str]] = {}
    autouse: set[str] = set()
    hooks: dict[str, str] = {}
    hook_refs: dict[str, frozenset[str]] = {}
    other_stmts: list[str] = []
    other_refs: set[str] = set()
    import_stars: list[str] = []
    has_dynamic = _has_dynamic_lookup(tree)
    class_tests: dict[str, tuple[str, ...]] = {}
    class_headers: dict[str, str] = {}
    class_header_refs: dict[str, frozenset[str]] = {}
    class_non_tests: dict[str, dict[str, str]] = {}
    class_non_test_refs: dict[str, dict[str, frozenset[str]]] = {}
    class_autouse: dict[str, frozenset[str]] = {}
    class_other: dict[str, tuple[str, ...]] = {}
    class_bases: dict[str, frozenset[str]] = {}
    risky_classes: set[str] = set()

    def walk_class(stmt: ast.ClassDef, prefix: str) -> list[str]:
        nonlocal has_dynamic
        cname = f"{prefix}::{stmt.name}" if prefix else stmt.name
        cbases = _base_names(stmt.bases)
        class_bases[cname] = cbases
        header_node = ast.ClassDef(
            name=stmt.name,
            bases=stmt.bases,
            keywords=stmt.keywords,
            body=[],
            decorator_list=stmt.decorator_list,
            type_params=getattr(stmt, "type_params", []),
        )
        class_headers[cname] = _dump(header_node)
        hdr_refs = set(_collect_refs(header_node))
        c_tests: list[str] = []
        c_other: list[str] = []
        c_nt: dict[str, str] = {}
        c_nt_refs: dict[str, frozenset[str]] = {}
        c_auto: set[str] = set()
        for m in _strip_leading_docstring(stmt.body):
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mdump = _dump(m)
                is_fix, is_auto, fix_name, dyn_name = _fixture_info(m)
                if is_fix:
                    if dyn_name:
                        has_dynamic = True
                    c_nt[fix_name] = mdump
                    c_nt_refs[fix_name] = _collect_refs(m, include_params=True, include_self_attrs=True)
                    if is_auto:
                        c_auto.add(fix_name)
                elif m.name in _XUNIT_CLASS_HOOKS or m.name.startswith("pytest_"):
                    c_other.append(mdump)
                    hdr_refs.update(_collect_refs(m, include_params=True, include_self_attrs=True))
                elif m.name.startswith("test"):
                    qid = f"{cname}::{m.name}"
                    tests[qid] = mdump
                    test_refs[qid] = _collect_refs(m, include_params=True, include_self_attrs=True)
                    c_tests.append(qid)
                else:
                    c_nt[m.name] = mdump
                    c_nt_refs[m.name] = _collect_refs(m, include_params=True, include_self_attrs=True)
            elif isinstance(m, ast.ClassDef):
                c_tests.extend(walk_class(m, cname))
                c_other.append(_dump(m))
                hdr_refs.update(_collect_refs(m))
            elif isinstance(m, (ast.Assign, ast.AnnAssign)):
                names = _assign_names(m)
                if names and "pytestmark" not in names and not any(n.startswith(("test", "Test")) for n in names):
                    mdump = _dump(m)
                    mrefs = _collect_refs(m, include_self_attrs=True)
                    for nm in names:
                        c_nt[nm] = mdump
                        c_nt_refs[nm] = mrefs
                else:
                    c_other.append(_dump(m))
                    hdr_refs.update(_collect_refs(m))
            else:
                c_other.append(_dump(m))
                hdr_refs.update(_collect_refs(m))
        class_tests[cname] = tuple(c_tests)
        class_header_refs[cname] = frozenset(hdr_refs)
        class_non_tests[cname] = c_nt
        class_non_test_refs[cname] = c_nt_refs
        class_autouse[cname] = frozenset(c_auto)
        class_other[cname] = tuple(c_other)
        return c_tests

    for stmt in _strip_leading_docstring(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dumped = _dump(stmt)
            is_fix, is_auto, fix_name, dyn_name = _fixture_info(stmt)
            if is_fix:
                if dyn_name:
                    has_dynamic = True
                non_tests[fix_name] = dumped
                non_test_refs[fix_name] = _collect_refs(stmt, include_params=True)
                if is_auto:
                    autouse.add(fix_name)
            elif stmt.name.startswith("pytest_") or stmt.name in _XUNIT_MODULE_HOOKS:
                hooks[stmt.name] = dumped
                hook_refs[stmt.name] = _collect_refs(stmt)
            elif stmt.name.startswith("test"):
                tests[stmt.name] = dumped
                test_refs[stmt.name] = _collect_refs(stmt, include_params=True)
            else:
                non_tests[stmt.name] = dumped
                non_test_refs[stmt.name] = _collect_refs(stmt)
        elif isinstance(stmt, ast.ClassDef):
            cbases = _base_names(stmt.bases)
            class_bases[stmt.name] = cbases
            is_tc = any("TestCase" in b for b in cbases)
            if stmt.name.startswith("Test") or is_tc or _class_has_tests(stmt):
                if not stmt.name.startswith("Test") or is_tc:
                    risky_classes.add(stmt.name)
                walk_class(stmt, "")
            else:
                non_tests[stmt.name] = _dump(stmt)
                non_test_refs[stmt.name] = _collect_refs(stmt)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            names = _assign_names(stmt)
            if names and "pytestmark" not in names and "pytest_plugins" not in names:
                dumped = _dump(stmt)
                refs = _collect_refs(stmt)
                for nm in names:
                    non_tests[nm] = dumped
                    non_test_refs[nm] = refs
            else:
                other_stmts.append(_dump(stmt))
                other_refs.update(_collect_refs(stmt))
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                non_tests[bound] = f"import {alias.name} as {bound}"
        elif isinstance(stmt, ast.ImportFrom):
            mod = "." * stmt.level + (stmt.module or "")
            for alias in stmt.names:
                if alias.name == "*":
                    import_stars.append(mod)
                else:
                    bound = alias.asname or alias.name
                    non_tests[bound] = f"from {mod} import {alias.name} as {bound}"
        else:
            other_stmts.append(_dump(stmt))
            other_refs.update(_collect_refs(stmt))

    if risky_classes:
        risky_classes = _reverse_closure(risky_classes, class_bases)

    return _ParsedModule(
        tests=tests,
        test_refs=test_refs,
        non_tests=non_tests,
        non_test_refs=non_test_refs,
        autouse=frozenset(autouse),
        hooks=hooks,
        hook_refs=hook_refs,
        other_stmts=tuple(other_stmts),
        other_refs=frozenset(other_refs),
        import_stars=tuple(import_stars),
        has_dynamic=has_dynamic,
        class_tests=class_tests,
        class_headers=class_headers,
        class_header_refs=class_header_refs,
        class_non_tests=class_non_tests,
        class_non_test_refs=class_non_test_refs,
        class_autouse=class_autouse,
        class_other=class_other,
        class_bases=class_bases,
        risky_classes=frozenset(risky_classes),
    )


def _changed_keys(old: Mapping[str, str], new: Mapping[str, str]) -> set[str]:
    return {k for k in set(old) | set(new) if old.get(k) != new.get(k)}


def _tests_using_names(mod: _ParsedModule, target_names: set[str]) -> set[str]:
    if not target_names:
        return set()
    expanded = _reverse_closure(target_names, mod.non_test_refs)
    if (expanded & mod.autouse) or (expanded & mod.other_refs):
        return set(mod.tests)
    selected: set[str] = set()
    for cname, c_tests in mod.class_tests.items():
        c_expanded = _reverse_closure(expanded, mod.class_non_test_refs.get(cname, {}))
        if (
            (expanded & mod.class_header_refs.get(cname, frozenset()))
            or (c_expanded & mod.class_header_refs.get(cname, frozenset()))
            or (c_expanded & mod.class_autouse.get(cname, frozenset()))
        ):
            selected.update(c_tests)
            continue
        for qid in c_tests:
            if mod.test_refs.get(qid, frozenset()) & c_expanded:
                selected.add(qid)
    for qid, refs in mod.test_refs.items():
        if "::" not in qid and (refs & expanded):
            selected.add(qid)
    return selected


def _all_module_refs(mod: _ParsedModule) -> set[str]:
    refs = set(mod.other_refs)
    for rs in (mod.test_refs.values(), mod.non_test_refs.values(), mod.hook_refs.values(), mod.class_header_refs.values()):
        for r in rs:
            refs.update(r)
    for c_refs in mod.class_non_test_refs.values():
        for r in c_refs.values():
            refs.update(r)
    return refs


def _diff_test_file(old_src: str, new_src: str) -> tuple[set[str], set[str], bool, bool]:
    """Compare base and current test file source.

    Returns ``(direct_qids, indirect_qids, indirect_whole, non_test_changed)``.
    """
    new_mod = _parse_module_simple(new_src)
    old_mod = _parse_module_simple(old_src)
    if new_mod is None or old_mod is None:
        return set(), set(), True, True

    # Direct: tests whose own body or decorators changed, or whose enclosing class header changed.
    direct: set[str] = {qid for qid, dump in new_mod.tests.items() if old_mod.tests.get(qid) != dump}
    for cname, c_tests in new_mod.class_tests.items():
        if cname in old_mod.class_headers and old_mod.class_headers[cname] != new_mod.class_headers[cname]:
            direct.update(c_tests)

    # Indirect: non-test code (helpers, fixtures, hooks, imports, module-level statements, class helpers/fixtures).
    ch_non_test = _changed_keys(old_mod.non_tests, new_mod.non_tests)
    ch_hooks = _changed_keys(old_mod.hooks, new_mod.hooks)
    other_diff = new_mod.other_stmts != old_mod.other_stmts or new_mod.import_stars != old_mod.import_stars
    indirect_whole = bool(other_diff or ch_hooks)
    non_test_changed = bool(ch_non_test or ch_hooks or other_diff)
    if new_mod.risky_classes and any(qid in direct for c in new_mod.risky_classes for qid in new_mod.class_tests.get(c, ())):
        non_test_changed = True

    expanded = _reverse_closure(ch_non_test, {**old_mod.non_test_refs, **new_mod.non_test_refs}) if ch_non_test else set()
    all_bases = set().union(*old_mod.class_bases.values(), *new_mod.class_bases.values()) if (old_mod.class_bases or new_mod.class_bases) else set()
    if (
        (expanded & (old_mod.autouse | new_mod.autouse | old_mod.other_refs | new_mod.other_refs | all_bases | set(new_mod.hook_refs)))
        or any(new_mod.hook_refs[h] & expanded for h in new_mod.hook_refs)
        or (expanded and (old_mod.has_dynamic or new_mod.has_dynamic))
        or (ch_non_test & (old_mod.risky_classes | new_mod.risky_classes))
    ):
        indirect_whole = True
    # Any changed or removed import referenced nowhere may have side effects.
    if ch_non_test and not indirect_whole:
        new_all_refs = _all_module_refs(new_mod)
        old_all_refs = _all_module_refs(old_mod)
        for nm in ch_non_test:
            new_v = new_mod.non_tests.get(nm, "")
            old_v = old_mod.non_tests.get(nm, "")
            if (new_v.startswith(("import ", "from ")) and nm not in new_all_refs) or (
                old_v.startswith(("import ", "from ")) and nm not in old_all_refs
            ):
                indirect_whole = True
                break

    indirect: set[str] = _tests_using_names(new_mod, expanded) if (expanded and not indirect_whole) else set()
    for cname, c_tests in new_mod.class_tests.items():
        if cname not in old_mod.class_tests:
            continue
        if new_mod.class_other.get(cname) != old_mod.class_other.get(cname):
            indirect.update(c_tests)
            non_test_changed = True
            continue
        if expanded & new_mod.class_header_refs.get(cname, frozenset()):
            indirect.update(c_tests)
        c_ch = _changed_keys(old_mod.class_non_tests.get(cname, {}), new_mod.class_non_tests.get(cname, {}))
        if not c_ch:
            continue
        non_test_changed = True
        c_deps = {**old_mod.class_non_test_refs.get(cname, {}), **new_mod.class_non_test_refs.get(cname, {})}
        c_exp = _reverse_closure(c_ch, c_deps)
        c_auto = old_mod.class_autouse.get(cname, frozenset()) | new_mod.class_autouse.get(cname, frozenset())
        if (c_exp & c_auto) or (c_exp & new_mod.class_header_refs.get(cname, frozenset())):
            indirect.update(c_tests)
        else:
            indirect.update(qid for qid in c_tests if new_mod.test_refs.get(qid, frozenset()) & c_exp)

    return direct, indirect, indirect_whole, non_test_changed


def _diff_conftest(old_src: str | None, new_src: str) -> tuple[bool, set[str]]:
    """Return ``(whole_scope, changed_names)`` for a changed conftest.py."""
    new_mod = _parse_module_simple(new_src)
    if new_mod is None or old_src is None:
        return True, set()
    old_mod = _parse_module_simple(old_src)
    if old_mod is None:
        return True, set()
    if new_mod.other_stmts != old_mod.other_stmts or new_mod.import_stars != old_mod.import_stars:
        return True, set()
    if _changed_keys(old_mod.hooks, new_mod.hooks):
        return True, set()
    changed = _changed_keys(old_mod.non_tests, new_mod.non_tests)
    if not changed:
        return False, set()
    expanded = _reverse_closure(changed, {**old_mod.non_test_refs, **new_mod.non_test_refs})
    if (
        (expanded & (old_mod.autouse | new_mod.autouse))
        or (expanded & (old_mod.other_refs | new_mod.other_refs))
        or (expanded & set(new_mod.hook_refs))
        or any(new_mod.hook_refs[h] & expanded for h in new_mod.hook_refs)
        or old_mod.has_dynamic
        or new_mod.has_dynamic
    ):
        return True, expanded
    return False, expanded


def _git_verify_base(base: str, root: Path) -> None:
    run = subprocess.run(
        ["git", "cat-file", "-e", f"{base}^{{commit}}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise ValueError(f"base ref {base!r} is not a valid commit in {root}")


def _resolve_flaky_base(base: str | None, root: Path, *, require_origin_main: bool) -> tuple[str, str]:
    if base:
        return base, ""
    if require_origin_main:
        run = subprocess.run(
            ["git", "merge-base", "HEAD", "origin/main"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0 or not run.stdout.strip():
            raise ValueError("origin/main not found; refusing to compare against HEAD")
        return run.stdout.strip(), ""
    return impacted.resolve_base(base, root)


def _git_show_optional(base: str, rel: str, root: Path) -> str | None:
    run = subprocess.run(
        ["git", "show", "--no-ext-diff", f"{base}:{rel}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return run.stdout if run.returncode == 0 else None


def _build_compiled(wt: Path, env_dir: Path) -> None:
    """Build the libraries with a compiled module (maturin) in ``wt``, from its own sources.

    A fresh worktree holds no build output, so its tests could not import them. The environment is a throwaway:
    ``uv sync`` leaves the module next to the library's sources, which is where base collection looks.
    """
    for project in sorted(wt.glob("libs/*/pyproject.toml")):
        data = tomllib.loads(project.read_text(encoding="utf-8"))
        if data.get("build-system", {}).get("build-backend") != "maturin":
            continue
        name = data["project"]["name"]
        build = subprocess.run(
            ["uv", "sync", "--locked", "--quiet", "--package", name, "--python", sys.executable],
            cwd=wt,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env_dir)},
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(f"building {name} in the base worktree failed: {build.stderr.strip()[-2000:]}")


@contextmanager
def _base_worktree(ref: str, root: Path) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="flaky-base-") as tmp:
        wt = (Path(tmp) / "wt").resolve()
        add = subprocess.run(
            ["git", "worktree", "add", "--detach", "--quiet", str(wt), ref],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if add.returncode != 0:
            raise RuntimeError(f"git worktree add failed for {ref}: {add.stderr.strip()}")
        try:
            _build_compiled(wt, Path(tmp) / "venv")
            yield wt
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=root,
                capture_output=True,
                check=False,
            )


def find_uncollected_test_files(paths: Sequence[str], root: Path = ROOT) -> list[str]:
    """Return existing ``test_*.py`` / ``*_test.py`` paths outside pytest's collected folders."""
    roots = [PurePosixPath(r) for r in impacted.collected_roots(root)]
    bad: list[str] = []
    for rel in paths:
        p = PurePosixPath(rel)
        if not (p.name.endswith(".py") and (p.name.startswith("test_") or p.name.endswith("_test.py"))):
            continue
        if not (root / rel).is_file():
            continue
        if not any(p.is_relative_to(r) for r in roots):
            bad.append(rel)
    return sorted(set(bad))


def _is_test_helper_py(rel: str, root: Path) -> bool:
    if not rel.endswith(".py"):
        return False
    p = PurePosixPath(rel)
    if "tests" in p.parts:
        return True
    if p.parts and p.parts[0] == "evals" and len(p.parts) >= 2:
        return f"evals/{p.parts[1]}" in set(impacted.collected_roots(root))
    return False


def _is_indirect_data_file(rel: str) -> bool:
    if rel.endswith(".py"):
        return False
    p = PurePosixPath(rel)
    if p.name == "pyproject.toml" or p.name.lower().startswith("readme"):
        return False
    return True


def _file_in_conftest_scope(test_rel: str, conftest_rel: str) -> bool:
    folder = PurePosixPath(conftest_rel).parent
    return folder == PurePosixPath(".") or PurePosixPath(test_rel).is_relative_to(folder)


def _dir_depth(test_rel: str, conftest_rel: str) -> int:
    folder = PurePosixPath(conftest_rel).parent
    test_dir = PurePosixPath(test_rel).parent
    if folder == PurePosixPath("."):
        return 0 if test_dir == PurePosixPath(".") else len(test_dir.parts)
    try:
        rel_dir = test_dir.relative_to(folder)
        return 0 if rel_dir == PurePosixPath(".") else len(rel_dir.parts)
    except ValueError:
        return len(test_dir.parts) + 1


def _conftest_fixture_users(
    conftest_rel: str,
    changed_names: set[str],
    scoped: Sequence[str],
    root: Path,
    parsed_cache: dict[str, _ParsedModule | None],
) -> tuple[set[str], dict[str, set[str]]]:
    """Find tests in ``scoped`` that reference ``changed_names`` (including via descendant conftest chains)."""
    def get_mod(rel: str) -> _ParsedModule | None:
        if rel not in parsed_cache:
            path = root / rel
            parsed_cache[rel] = _parse_module_simple(path.read_text(encoding="utf-8", errors="ignore")) if path.is_file() else None
        return parsed_cache[rel]

    base_dir = PurePosixPath(conftest_rel).parent
    desc_dirs: set[PurePosixPath] = set()
    for t in scoped:
        cur = PurePosixPath(t).parent
        while cur != base_dir and cur != PurePosixPath("."):
            desc_dirs.add(cur)
            cur = cur.parent
    desc_conftests = [
        (d / "conftest.py").as_posix()
        for d in sorted(desc_dirs, key=lambda x: (len(x.parts), x.as_posix()))
        if (d / "conftest.py").as_posix() != conftest_rel and (root / d / "conftest.py").is_file()
    ]

    extra_by_cf: dict[str, set[str]] = {}
    blocked_cfs: set[str] = set()
    for cf in desc_conftests:
        cf_parent = PurePosixPath(cf).parent
        active = set(changed_names)
        for prev_cf, prev_names in extra_by_cf.items():
            if cf_parent.is_relative_to(PurePosixPath(prev_cf).parent):
                active.update(prev_names)
        cf_mod = get_mod(cf)
        if cf_mod is None or cf_mod.has_dynamic:
            blocked_cfs.add(cf)
            continue
        cf_exp = _reverse_closure(active, cf_mod.non_test_refs)
        if (
            (cf_exp & cf_mod.autouse)
            or (cf_exp & cf_mod.other_refs)
            or (cf_exp & set(cf_mod.hook_refs))
            or any(cf_mod.hook_refs[h] & cf_exp for h in cf_mod.hook_refs)
        ):
            blocked_cfs.add(cf)
            continue
        extra_by_cf[cf] = cf_exp

    whole: set[str] = set()
    by_file: dict[str, set[str]] = defaultdict(set)
    for t in scoped:
        if any(_file_in_conftest_scope(t, cf) for cf in blocked_cfs):
            whole.add(t)
            continue
        t_names = set(changed_names)
        for cf, cf_names in extra_by_cf.items():
            if _file_in_conftest_scope(t, cf):
                t_names.update(cf_names)
        mod = get_mod(t)
        if mod is None or mod.has_dynamic or any(s.endswith("conftest") for s in mod.import_stars):
            whole.add(t)
            continue
        t_exp = _reverse_closure(t_names, mod.non_test_refs)
        if (t_exp & set(mod.hook_refs)) or any(mod.hook_refs[h] & t_exp for h in mod.hook_refs):
            whole.add(t)
        else:
            hits = _tests_using_names(mod, t_names)
            if hits:
                by_file[t].update(hits)
    return whole, by_file


def _source_paths(root: Path) -> tuple[str, ...]:
    paths: list[Path] = []
    for pattern in ("libs/*/src", "apps/*/src"):
        paths.extend(sorted(p for p in root.glob(pattern) if p.is_dir()))
    core = root / "core-py"
    if core.is_dir():
        paths.append(core)
    return tuple(str(p) for p in paths)


def _collect_all_ids(
    root: Path,
    *,
    extra_pythonpath: Sequence[str] = (),
    allow_failed_files: bool = False,
) -> tuple[list[str], set[str]]:
    """Collect pytest nodeids for ALL discovered test files under ``root``."""
    all_tests = impacted.discover_tests(root)
    if not all_tests:
        return [], set()
    errors: list[str] = []
    ids: set[str] = set()
    for suite_name, suite_files in split_suites(all_tests):
        suite_set = set(suite_files)
        res = run_once(
            "plain",
            suite_files,
            suite=suite_name,
            seed=0,
            root=root,
            collect_only=True,
            extra_pythonpath=extra_pythonpath,
        )
        if res.returncode not in (0, 5):
            failed_files = {nodeid_file(n) for n in res.failed}
            if allow_failed_files and failed_files and failed_files <= suite_set:
                print(
                    f"flaky: warning: base collection failed for {', '.join(sorted(failed_files))}; "
                    "treating all their head ids as new",
                    file=sys.stderr,
                )
                ids.update(nid for nid in res.collected_nodeids if nodeid_file(nid) not in failed_files)
                continue
            errors.append(f"collection failed for suite {suite_name} (exit {res.returncode}): {_tail_lines(res.output, 15)}")
            continue
        ids.update(res.collected_nodeids)
    return errors, ids


def _inherited_subclasses(owner: str, method: str, mod: _ParsedModule) -> set[str]:
    rev: dict[str, set[str]] = defaultdict(set)
    for cls, bases in mod.class_bases.items():
        for b in bases:
            rev[b].add(cls)
    found: set[str] = set()
    q = deque(rev.get(owner, ()))
    while q:
        sub = q.popleft()
        if sub in found or f"{sub}::{method}" in mod.tests:
            continue
        found.add(sub)
        q.extend(rev.get(sub, ()))
    return found


def _dedup_direct_selectors(selectors: set[str]) -> tuple[str, ...]:
    base_present = {s for s in selectors if "[" not in s}
    out = sorted(
        s for s in selectors
        if "[" not in s or nodeid_base(s) not in base_present
    )
    return tuple(out)


def select_changed_tests(
    *,
    base: str | None = None,
    root: Path = ROOT,
    require_origin_main: bool = False,
) -> Selection:
    """Select direct (new/changed) tests and ranked indirect candidates against ``base``."""
    ref, note = _resolve_flaky_base(base, root, require_origin_main=require_origin_main)
    _git_verify_base(ref, root)
    changed = impacted.changed_files(ref, root)
    uncollected = find_uncollected_test_files(changed, root)
    if uncollected:
        roots = ", ".join(impacted.collected_roots(root))
        raise ValueError(f"test file(s) outside collected pytest folders ({roots}): {', '.join(uncollected)}")

    ref_label = ref[:12] if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref) else ref
    msg = f"changed vs {ref_label}" + (f" ({note})" if note else "")
    if not changed:
        return Selection(direct=(), indirect=(), note=msg)

    all_tests = impacted.discover_tests(root)
    all_test_set = set(all_tests)

    # 1. Compare collection for ALL test files at head vs base (catches new parametrize cases from data files / production lists).
    head_errors, head_ids = _collect_all_ids(root)
    errors: list[str] = list(head_errors)
    added_ids: set[str] = set()
    base_ids: set[str] = set()
    if not head_errors:
        with _base_worktree(ref, root) as base_wt:
            base_errors, base_ids = _collect_all_ids(
                base_wt, extra_pythonpath=_source_paths(base_wt), allow_failed_files=True
            )
        if base_errors:
            errors.extend(f"base {err}" for err in base_errors)
        else:
            added_ids = head_ids - base_ids

    head_ids_by_file: dict[str, list[str]] = defaultdict(list)
    for nid in head_ids:
        head_ids_by_file[nodeid_file(nid)].append(nid)

    direct: set[str] = set(added_ids)
    uncollected_methods: list[tuple[str, str, str]] = []
    indirect_dist: dict[str, int] = {}
    indirect_test_files: set[str] = set()
    indirect_graph_changed: list[str] = []
    parsed_cache: dict[str, _ParsedModule | None] = {}

    def record_indirect(sel: str, dist: int) -> None:
        prev = indirect_dist.get(sel)
        if prev is None or dist < prev:
            indirect_dist[sel] = dist

    for rel in changed:
        p = PurePosixPath(rel)
        if p.name == "conftest.py":
            scoped = [t for t in all_tests if _file_in_conftest_scope(t, rel)]
            if not (root / rel).is_file():
                for t in scoped:
                    record_indirect(t, 1 + _dir_depth(t, rel))
                continue
            old_src = _git_show_optional(ref, rel, root)
            new_src = (root / rel).read_text(encoding="utf-8", errors="ignore")
            whole_scope, changed_names = _diff_conftest(old_src, new_src)
            if whole_scope:
                for t in scoped:
                    record_indirect(t, 1 + _dir_depth(t, rel))
            elif changed_names:
                whole_files, by_file = _conftest_fixture_users(rel, changed_names, scoped, root, parsed_cache)
                for t in whole_files:
                    record_indirect(t, 1 + _dir_depth(t, rel))
                for t, qids in by_file.items():
                    d = 1 + _dir_depth(t, rel)
                    for qid in qids:
                        record_indirect(f"{t}::{qid}", d)
            continue

        if rel in all_test_set:
            if not (root / rel).is_file():
                continue  # deleted test file
            old_src = _git_show_optional(ref, rel, root)
            new_src = (root / rel).read_text(encoding="utf-8", errors="ignore")
            if old_src is None:
                # Brand-new test file: added_ids covers it when base collection succeeded.
                if head_errors:
                    direct.add(rel)
                new_mod = _parse_module_simple(new_src)
                if new_mod is not None and new_mod.non_tests:
                    indirect_test_files.add(rel)
                    indirect_graph_changed.append(rel)
                continue
            d_qids, i_qids, i_whole, nt_changed = _diff_test_file(old_src, new_src)
            for qid in d_qids:
                sel = f"{rel}::{qid}"
                if head_errors or "::" not in qid or any(selector_matches_nodeid(sel, nid) for nid in head_ids_by_file.get(rel, ())):
                    direct.add(sel)
                else:
                    owner, method = qid.rsplit("::", 1)
                    uncollected_methods.append((rel, owner, method))
                    indirect_test_files.add(rel)
                    if rel not in indirect_graph_changed:
                        indirect_graph_changed.append(rel)
            if i_whole:
                record_indirect(rel, 0)
            else:
                for qid in i_qids:
                    record_indirect(f"{rel}::{qid}", 0)
            if nt_changed:
                indirect_test_files.add(rel)
                if rel not in indirect_graph_changed:
                    indirect_graph_changed.append(rel)
            continue

        # Production .py files, README*, and pyproject.toml select nothing in the indirect bucket.
        if _is_test_helper_py(rel, root) or _is_indirect_data_file(rel):
            indirect_graph_changed.append(rel)

    imp_files: list[str] = []
    if indirect_graph_changed:
        imp_plan = impacted.plan(indirect_graph_changed, root=root, budget=1e12, base=ref)
        for t, d, _s in imp_plan.impacted:
            imp_files.append(t)
            if t in indirect_test_files:
                continue  # same-file users already handled above at distance 0
            record_indirect(t, max(1, d))

    if uncollected_methods:
        def _get_mod(fp: str) -> _ParsedModule | None:
            if fp not in parsed_cache:
                path = root / fp
                parsed_cache[fp] = _parse_module_simple(path.read_text(encoding="utf-8", errors="ignore")) if path.is_file() else None
            return parsed_cache[fp]

        for rel, owner, method in uncollected_methods:
            candidates = sorted({rel, *imp_files})
            owners = {owner}
            seen_subs: set[str] = set()
            changed_owners = True
            while changed_owners:
                changed_owners = False
                for fp in candidates:
                    mod = _get_mod(fp)
                    if mod is None:
                        continue
                    for cur_owner in list(owners):
                        for sub in _inherited_subclasses(cur_owner, method, mod):
                            key = f"{fp}::{sub}"
                            if key in seen_subs:
                                continue
                            seen_subs.add(key)
                            sel = f"{key}::{method}"
                            if any(selector_matches_nodeid(sel, nid) for nid in head_ids_by_file.get(fp, ())):
                                direct.add(sel)
                            sub_name = sub.rsplit("::", 1)[-1]
                            if sub_name not in owners:
                                owners.add(sub_name)
                                changed_owners = True

    # If head collection failed on a changed test file, keep it in direct so build_plan reports the failure.
    if head_errors:
        for rel in changed:
            if rel in all_test_set and (root / rel).is_file():
                direct.add(rel)

    direct_tuple = _dedup_direct_selectors(direct)
    direct_set = set(direct_tuple)
    filtered_indirect = sorted(
        (
            (s, d) for s, d in indirect_dist.items()
            if s not in direct_set and nodeid_base(s) not in direct_set
        ),
        key=lambda kv: (kv[1], kv[0]),
    )
    return Selection(
        direct=direct_tuple,
        indirect=tuple(filtered_indirect),
        note=msg,
        errors=tuple(errors),
        head_nodeids=tuple(sorted(head_ids)) if not head_errors else None,
        added_nodeids=frozenset(added_ids),
    )


def select_targets(
    explicit_targets: Sequence[str],
    *,
    base: str | None = None,
    root: Path = ROOT,
    require_origin_main: bool = False,
) -> Selection:
    """Return a Selection (explicit targets are all direct; otherwise diff vs base)."""
    if explicit_targets:
        targets = tuple(sorted({normalize_rel(t, root) for t in explicit_targets}))
        missing = [t for t in targets if not (root / nodeid_file(t)).is_file()]
        if missing:
            raise FileNotFoundError(f"test target(s) not found: {', '.join(missing)}")
        return Selection(direct=targets, indirect=(), note="explicit targets")
    return select_changed_tests(base=base, root=root, require_origin_main=require_origin_main)


def choose_siblings(
    batch_nodeids: Sequence[str],
    siblings_by_file: Mapping[str, Sequence[str]],
    seed: int,
    count: int = 2,
) -> tuple[str, ...]:
    """Pick up to ``count`` non-exempt sibling nodeids from each target file, deterministically."""
    if count <= 0 or not siblings_by_file:
        return ()
    batch_set = set(batch_nodeids)
    rng = random.Random(seed)
    picked: list[str] = []
    for fp in sorted({nodeid_file(n) for n in batch_nodeids}):
        candidates = [str(n) for n in siblings_by_file.get(fp, ()) if str(n) not in batch_set]
        if candidates:
            picked.extend(rng.sample(candidates, min(count, len(candidates))))
    return tuple(picked)


def choose_companions(
    targets: Sequence[str],
    suite: str,
    all_tests: Sequence[str],
    seconds_map: Mapping[str, float],
    seed: int,
    count: int = 2,
) -> tuple[str, ...]:
    """Pick ``count`` short test files from the same suite, deterministically from ``seed``."""
    target_files = {nodeid_file(t) for t in targets}
    candidates = [
        f
        for f in all_tests
        if f not in target_files and (f.startswith("core-py/") == (suite == "core"))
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
    if result.kind in ("order", "after-others", "before-others") and result.companions:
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
    collect_only: bool = False,
    extra_pythonpath: Sequence[str] = (),
) -> RunResult:
    """Execute one pytest invocation for ``targets`` under the requested ``kind``."""
    target_tuple = tuple(targets)
    comp_tuple = tuple(companions)
    if kind == "after-others":
        files_arg = [*comp_tuple, *target_tuple]
    elif kind == "before-others":
        files_arg = [*target_tuple, *comp_tuple]
    elif kind == "order" and comp_tuple:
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
        if kind == "stall":
            env["FLAKY_STALL_MIN_MS"] = str(STALL_MS[0])
            env["FLAKY_STALL_MAX_MS"] = str(STALL_MS[1])
            env["FLAKY_STALL_DELAY_MIN_MS"] = str(STALL_DELAY_MS[0])
            env["FLAKY_STALL_DELAY_MAX_MS"] = str(STALL_DELAY_MS[1])
            env["FLAKY_STALL_MAX_TOTAL_S"] = str(STALL_MAX_TOTAL_S)
        py_paths = [str(tmp_path), *extra_pythonpath]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        if kind == "env":
            if not hashseed or not tz:
                def_hs, def_tz = choose_env(seed, env)
                hashseed = hashseed or def_hs
                tz = tz or def_tz
            env["PYTHONHASHSEED"] = hashseed
            env["TZ"] = tz

        config_args = ["-c", str(root / "pyproject.toml")] if (root / "pyproject.toml").is_file() else []
        extra = ["--collect-only", "--no-header", "--color=no", *pytest_args] if collect_only else list(pytest_args)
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
            *extra,
            *files_arg,
        ]
        t0 = time.monotonic()
        timed_out = False
        output = ""
        rc = 1
        try:
            if kind == "busy" and not collect_only:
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
        collected_nodeids: tuple[str, ...] = ()
        marker_skipped: dict[str, str] = {}
        skip_reasons: dict[str, str] = {}
        durations: dict[str, float] = {}
        if out_file.is_file():
            data = json.loads(out_file.read_text(encoding="utf-8"))
            failed = tuple(data.get("failed", ()))
            outcomes = {str(k): str(v) for k, v in data.get("outcomes", {}).items()}
            collected_nodeids = tuple(str(x) for x in data.get("collected_nodeids", ()))
            marker_skipped = {str(k): str(v) for k, v in data.get("marker_skipped", {}).items()}
            skip_reasons = {str(k): str(v) for k, v in data.get("skip_reasons", {}).items()}
            durations = {str(k): float(v) for k, v in data.get("durations", {}).items()}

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
        collected_nodeids=collected_nodeids,
        marker_skipped=marker_skipped,
        skip_reasons=skip_reasons,
        durations=durations,
    )


def run_normal_outcomes(
    nodeids: Sequence[str],
    *,
    root: Path = ROOT,
    timeout: float | None = None,
) -> dict[str, str]:
    """Run ``nodeids`` in a normal pytest environment (no FLAKY_* env vars) and return outcomes."""
    outcomes: dict[str, str] = {}
    if not nodeids:
        return outcomes
    for _suite, suite_nids in split_suites(nodeids):
        with tempfile.TemporaryDirectory(prefix="flaky-normal-") as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "_flaky_normal_probe.py").write_text(_NORMAL_PROBE_PLUGIN_SOURCE, encoding="utf-8")
            out_file = tmp_path / "normal.json"
            env = {k: v for k, v in os.environ.items() if not k.startswith("FLAKY_")}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(tmp_path)
            config_args = ["-c", str(root / "pyproject.toml")] if (root / "pyproject.toml").is_file() else []
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                *config_args,
                "-p",
                "_flaky_normal_probe",
                f"--flaky-normal-out={out_file}",
                f"--basetemp={tmp_path / 'basetemp'}",
                "-o",
                f"cache_dir={tmp_path / 'cache'}",
                "-q",
                *suite_nids,
            ]
            try:
                subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                for nid in suite_nids:
                    outcomes[nid] = "timeout"
                continue
            if out_file.is_file():
                data = json.loads(out_file.read_text(encoding="utf-8"))
                for k, v in data.get("outcomes", {}).items():
                    outcomes[str(k)] = str(v)
    return outcomes


def _tail_lines(text: str, limit: int = 30) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-limit:]) if len(lines) > limit else text


def _build_shards(
    expected_nodeids: Sequence[str],
    total_rounds: int,
    outer_seed: int,
    timings: Mapping[str, float],
    total_by_file: Mapping[str, int],
    *,
    parts: int | None,
    target_seconds: float | None,
    measured: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Pack ``(nodeid, round)`` units into balanced shards sized from ``measured`` and ``timings``.

    Same-file tests stay grouped within a round whenever the file's estimated round fits
    inside ``target_seconds`` so ``kind=order`` still shuffles intra-file order.
    """
    if not expected_nodeids or total_rounds <= 0:
        n_empty = max(1, parts or 1)
        return [{"id": f"{i}/{n_empty}", "est_seconds": 0.0, "batches": []} for i in range(1, n_empty + 1)]

    by_suite_file: dict[tuple[str, str], list[str]] = defaultdict(list)
    for nid in sorted(set(expected_nodeids)):
        fp = nodeid_file(nid)
        suite = "core" if fp.startswith("core-py/") else "root"
        by_suite_file[(suite, fp)].append(nid)

    test_sec: dict[str, float] = {}
    for (_suite, fp), nids in by_suite_file.items():
        if fp in timings:
            denom = max(1, total_by_file.get(fp, len(nids)))
            fallback = max(0.05, float(timings[fp]) / denom)
        else:
            fallback = DEFAULT_TEST_SECONDS
        for nid in nids:
            test_sec[nid] = max(0.05, float(measured[nid])) if (measured and nid in measured) else fallback

    batches: list[dict[str, Any]] = []
    for run_idx in range(total_rounds):
        kind = RUN_CYCLE[run_idx % len(RUN_CYCLE)]
        mult = KIND_MULTIPLIER.get(kind, 1.0)
        run_seed = outer_seed + run_idx * 97
        for (suite, _fp), nids in sorted(by_suite_file.items()):
            unit_est = INVOCATION_OVERHEAD_S + sum(test_sec[n] for n in nids) * mult
            if target_seconds is None or target_seconds <= 0 or unit_est <= target_seconds or len(nids) == 1:
                batches.append({
                    "round": run_idx,
                    "kind": kind,
                    "suite": suite,
                    "seed": run_seed,
                    "nodeids": list(nids),
                    "est_seconds": round(unit_est, 3),
                })
            else:
                chunks: list[tuple[float, list[str]]] = []
                for nid in sorted(nids, key=lambda n: (-test_sec[n], n)):
                    cost = test_sec[nid] * mult
                    placed = False
                    for idx, (load, items) in enumerate(chunks):
                        if load + cost <= target_seconds:
                            items.append(nid)
                            chunks[idx] = (load + cost, items)
                            placed = True
                            break
                    if not placed:
                        chunks.append((INVOCATION_OVERHEAD_S + cost, [nid]))
                for load, items in chunks:
                    items.sort()
                    batches.append({
                        "round": run_idx,
                        "kind": kind,
                        "suite": suite,
                        "seed": run_seed,
                        "nodeids": items,
                        "est_seconds": round(load, 3),
                    })

    if parts == 1 and (target_seconds is None or target_seconds <= 0):
        ordered = sorted(batches, key=lambda b: (b["round"], b["suite"], b["nodeids"][0]))
        return [{"id": "1/1", "est_seconds": round(sum(b["est_seconds"] for b in ordered), 3), "batches": ordered}]

    sorted_batches = sorted(batches, key=lambda b: (-b["est_seconds"], b["round"], b["suite"], b["nodeids"][0]))
    total_est = sum(b["est_seconds"] for b in sorted_batches)
    if target_seconds is not None and target_seconds > 0:
        n_shards = max(1, parts or 1, math.ceil(total_est / target_seconds))
        while True:
            bins: list[tuple[float, list[dict[str, Any]]]] = [(0.0, []) for _ in range(n_shards)]
            for b in sorted_batches:
                idx = min(range(n_shards), key=lambda i: (bins[i][0], i))
                load, items = bins[idx]
                items.append(b)
                bins[idx] = (load + b["est_seconds"], items)
            heaviest = max(load for load, _ in bins)
            if heaviest <= target_seconds or n_shards >= len(sorted_batches):
                break
            n_shards += 1
    else:
        n_shards = max(1, parts or 1)
        bins = [(0.0, []) for _ in range(n_shards)]
        for b in sorted_batches:
            idx = min(range(n_shards), key=lambda i: (bins[i][0], i))
            load, items = bins[idx]
            items.append(b)
            bins[idx] = (load + b["est_seconds"], items)

    shards: list[dict[str, Any]] = []
    for i, (load, items) in enumerate(bins, 1):
        items.sort(key=lambda b: (b["round"], b["suite"], b["nodeids"][0]))
        shards.append({"id": f"{i}/{n_shards}", "est_seconds": round(load, 3), "batches": items})
    return shards


def _measure_first_round(
    nodeids: Sequence[str],
    *,
    outer_seed: int,
    root: Path,
    timeout: float,
) -> tuple[dict[str, float], list[str]]:
    """Run one plain round for tests to size shards and return ``(durations, errors)``."""
    measured: dict[str, float] = {}
    errors: list[str] = []
    by_suite_file: dict[tuple[str, str], list[str]] = defaultdict(list)
    for nid in sorted(set(nodeids)):
        fp = nodeid_file(nid)
        suite = "core" if fp.startswith("core-py/") else "root"
        by_suite_file[(suite, fp)].append(nid)
    for (suite, fp), nids in sorted(by_suite_file.items()):
        res = run_once("plain", nids, suite=suite, seed=outer_seed, root=root, timeout=timeout)
        if res.timed_out:
            errors.append(f"timing probe timed out after {timeout:g}s for {fp} ({len(nids)} test(s))")
            continue
        fallback = max(0.05, res.duration / max(1, len(nids)))
        for nid in nids:
            measured[nid] = max(0.05, float(res.durations.get(nid, fallback)))
    return measured, errors


def build_plan(
    targets: Sequence[str],
    *,
    indirect_targets: Sequence[tuple[str, int]] = (),
    root: Path = ROOT,
    parts: int | None = None,
    target_seconds: float | None = None,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    max_runs: int | None = None,
    base_seed: int | None = None,
    exceptions_path: Path = EXCEPTIONS_PATH,
    timings_map: Mapping[str, float] | None = None,
    sample_cap: int = DEFAULT_SAMPLE_CAP,
    max_shards: int = DEFAULT_MAX_SHARDS,
    head_nodeids: Sequence[str] | None = None,
    added_nodeids: frozenset[str] = frozenset(),
    initial_errors: Sequence[str] = (),
    note: str = "",
    bootstrap: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Expand direct and sampled indirect selectors, measure missing timings, apply exceptions and caps, and shard."""
    if parts is not None and parts < 1:
        raise ValueError(f"parts must be >= 1, got {parts}")
    if min_rounds < 1:
        raise ValueError(f"min_rounds must be >= 1, got {min_rounds}")
    if sample_cap < 0:
        raise ValueError(f"sample_cap must be >= 0, got {sample_cap}")
    if max_shards < 1:
        raise ValueError(f"max_shards must be >= 1, got {max_shards}")

    total_rounds = min_rounds if max_runs is None else max_runs
    outer_seed = random.SystemRandom().randint(1, 2**31 - 1) if base_seed is None else base_seed
    exceptions = load_exceptions(exceptions_path)
    exc_label = _display_path(exceptions_path, root)
    timings = impacted.load_seconds(root) if timings_map is None else timings_map

    exempt: list[dict[str, str]] = []
    errors: list[str] = list(initial_errors)

    if parts is not None and parts > max_shards:
        errors.append(
            f"requested {parts} shard(s), exceeding hard cap of {max_shards}; "
            f"split the change or add explicit entries with reasons to {exc_label}"
        )

    active_direct: list[str] = []
    for sel in sorted(set(targets)):
        exc = match_exception(sel, exceptions)
        if exc is not None:
            exempt.append({"target": sel, "pattern": exc.pattern, "reason": exc.reason})
        else:
            active_direct.append(sel)

    active_indirect: list[tuple[str, int]] = []
    for sel, dist in indirect_targets:
        exc = match_exception(sel, exceptions)
        if exc is not None:
            exempt.append({"target": sel, "pattern": exc.pattern, "reason": exc.reason})
        else:
            active_indirect.append((sel, dist))

    collected_all: list[str] = []
    if head_nodeids is not None:
        collected_all = list(head_nodeids)
    else:
        all_active = sorted({*active_direct, *(s for s, _d in active_indirect)})
        for suite_name, suite_targets in split_suites(all_active):
            unique_files = sorted({nodeid_file(t) for t in suite_targets})
            res = run_once("plain", unique_files, suite=suite_name, seed=outer_seed, root=root, collect_only=True)
            if res.returncode == 5 or (res.returncode == 0 and not res.collected_nodeids):
                errors.append(f"nothing collected for suite {suite_name}: {', '.join(suite_targets)}")
                continue
            if res.returncode != 0:
                errors.append(f"collection failed for suite {suite_name} (exit {res.returncode}): {_tail_lines(res.output, 15)}")
                continue
            collected_all.extend(res.collected_nodeids)

    collected_by_file: dict[str, list[str]] = defaultdict(list)
    total_by_file: dict[str, int] = defaultdict(int)
    file_non_exempt: dict[str, set[str]] = defaultdict(set)
    for nid in collected_all:
        fp = nodeid_file(nid)
        collected_by_file[fp].append(nid)
        total_by_file[fp] += 1
        if match_exception(nid, exceptions) is None:
            file_non_exempt[fp].add(nid)

    direct_set: set[str] = set()
    for sel in active_direct:
        fp = nodeid_file(sel)
        matched = [nid for nid in collected_by_file.get(fp, ()) if selector_matches_nodeid(sel, nid)]
        if not matched:
            if not errors:
                errors.append(f"selector collected 0 tests: {sel}")
            continue
        for nid in matched:
            exc = match_exception(nid, exceptions)
            if exc is not None:
                exempt.append({"target": nid, "pattern": exc.pattern, "reason": exc.reason})
            else:
                direct_set.add(nid)

    indirect_min_dist: dict[str, int] = {}
    for sel, dist in active_indirect:
        fp = nodeid_file(sel)
        for nid in collected_by_file.get(fp, ()):
            if not selector_matches_nodeid(sel, nid):
                continue
            if nid in direct_set:
                continue
            exc = match_exception(nid, exceptions)
            if exc is not None:
                exempt.append({"target": nid, "pattern": exc.pattern, "reason": exc.reason})
                continue
            prev = indirect_min_dist.get(nid)
            if prev is None or dist < prev:
                indirect_min_dist[nid] = dist

    indirect_ranked = sorted(indirect_min_dist.items(), key=lambda kv: (kv[1], kv[0]))
    indirect_total = len(indirect_ranked)
    sampled_list = [nid for nid, _d in indirect_ranked[:sample_cap]]
    indirect_left = max(0, indirect_total - len(sampled_list))
    direct_list = sorted(direct_set)

    # Pre-check direct shard count with baseline estimates before spending time on timing probes.
    measured_seconds: dict[str, float] = {}
    pre_direct_shards = _build_shards(
        direct_list,
        total_rounds,
        outer_seed,
        timings,
        total_by_file,
        parts=parts,
        target_seconds=target_seconds,
    )
    if len(pre_direct_shards) > max_shards and direct_list:
        errors.append(
            f"new and changed tests need {len(pre_direct_shards)} shard(s) for {len(direct_list)} test(s), "
            f"exceeding hard cap of {max_shards}; split the change or add explicit entries with reasons to {exc_label}"
        )
    elif target_seconds is not None and target_seconds > 0:
        unmeasured = [
            *direct_list,
            *(nid for nid in sampled_list if nodeid_file(nid) not in timings or nid in added_nodeids),
        ]
        if unmeasured:
            probe_timeout = max(DEFAULT_BUDGET, float(target_seconds))
            measured_seconds, probe_errors = _measure_first_round(
                unmeasured, outer_seed=outer_seed, root=root, timeout=probe_timeout
            )
            errors.extend(probe_errors)

    direct_shards = _build_shards(
        direct_list,
        total_rounds,
        outer_seed,
        timings,
        total_by_file,
        parts=parts,
        target_seconds=target_seconds,
        measured=measured_seconds,
    )
    if len(direct_shards) > max_shards and direct_list:
        msg = (
            f"new and changed tests need {len(direct_shards)} shard(s) for {len(direct_list)} test(s), "
            f"exceeding hard cap of {max_shards}; split the change or add explicit entries with reasons to {exc_label}"
        )
        if msg not in errors:
            errors.append(msg)
        shards = direct_shards
        expected_nodeids = direct_list
    elif sampled_list:
        shards = _build_shards(
            [*direct_list, *sampled_list],
            total_rounds,
            outer_seed,
            timings,
            total_by_file,
            parts=parts,
            target_seconds=target_seconds,
            measured=measured_seconds,
        )
        if len(shards) > max_shards:
            lo, hi = 0, len(sampled_list)
            best_k = 0
            best_shards = direct_shards
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = _build_shards(
                    [*direct_list, *sampled_list[:mid]],
                    total_rounds,
                    outer_seed,
                    timings,
                    total_by_file,
                    parts=parts,
                    target_seconds=target_seconds,
                    measured=measured_seconds,
                )
                if len(cand) <= max_shards:
                    best_k = mid
                    best_shards = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            indirect_left += len(sampled_list) - best_k
            sampled_list = sampled_list[:best_k]
            shards = best_shards
        expected_nodeids = sorted(set(direct_list) | set(sampled_list))
    else:
        shards = direct_shards
        expected_nodeids = direct_list

    siblings_by_file = {fp: sorted(nids) for fp, nids in sorted(file_non_exempt.items()) if len(nids) > 1}
    run_selectors = sorted({
        s for s in [*active_direct, *(x for x, _d in active_indirect)]
        if any(selector_matches_nodeid(s, nid) for nid in expected_nodeids)
    })
    plan: dict[str, Any] = {
        "note": note,
        "bootstrap": bootstrap,
        "parts": len(shards),
        "min_rounds": min_rounds,
        "total_rounds": total_rounds,
        "required_kinds": list(REQUIRED_KINDS),
        "seed": outer_seed,
        "sample_cap": sample_cap,
        "max_shards": max_shards,
        "selectors": run_selectors,
        "direct_nodeids": direct_list,
        "sampled_nodeids": sampled_list,
        "indirect_total": indirect_total,
        "indirect_left": indirect_left,
        "expected_nodeids": expected_nodeids,
        "measured_seconds": {k: round(v, 3) for k, v in sorted(measured_seconds.items())},
        "siblings_by_file": siblings_by_file,
        "shards": shards,
        "exempt": exempt,
        "errors": errors,
    }
    return plan, errors


def _print_exemptions(exempt: Sequence[Mapping[str, str]]) -> None:
    seen: set[tuple[str, str]] = set()
    for item in exempt:
        key = (str(item["target"]), str(item["reason"]))
        if key in seen:
            continue
        seen.add(key)
        print(f"flaky: exempt {key[0]} — {key[1]}")


def _print_not_proven_here(items: Sequence[Mapping[str, Any]]) -> None:
    for item in items:
        print(f"flaky: not proven here: {item['target']} — {item['reason']}")


def classify_results(
    plan: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
    expected_parts: int | None = None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Verify shards and classify tests into ``(errors, proven_ids, not_proven_here_entries)``."""
    errors: list[str] = list(plan.get("errors", ()))
    shards = list(plan.get("shards", ()))
    n_parts = int(plan.get("parts", len(shards) or 1)) if expected_parts is None else expected_parts
    if n_parts < 1:
        return [*errors, f"expected_parts must be >= 1, got {n_parts}"], [], []
    min_rounds = int(plan.get("min_rounds", DEFAULT_MIN_ROUNDS))
    required_kinds = list(plan.get("required_kinds", REQUIRED_KINDS))
    expected_nodeids = list(plan.get("expected_nodeids", ()))
    total_rounds = int(plan.get("total_rounds", min_rounds))

    expected_labels = {f"{i}/{n_parts}" for i in range(1, n_parts + 1)}
    seen_labels: set[str] = set()
    seen_pairs: dict[tuple[str, int], str] = {}
    passed_counts: dict[str, dict[str, int]] = {nid: defaultdict(int) for nid in expected_nodeids}
    outcome_seen: dict[str, set[str]] = {nid: set() for nid in expected_nodeids}
    marker_skipped: dict[str, str] = {}
    skip_reasons: dict[str, str] = {}
    normal_outcomes: dict[str, str] = {}

    for rep in reports:
        label = rep.get("part")
        if not isinstance(label, str) or label not in expected_labels:
            errors.append(f"unexpected part report label {label!r} (expected one of {sorted(expected_labels)})")
            continue
        if label in seen_labels:
            errors.append(f"duplicate part report for {label}")
            continue
        seen_labels.add(label)
        if rep.get("exitstatus") != 0:
            err_detail = rep.get("error") or f"exitstatus={rep.get('exitstatus')!r}"
            errors.append(f"part {label} failed: {err_detail}")
        executed = rep.get("executed", {})
        if isinstance(executed, dict):
            for nid, rounds in executed.items():
                if not isinstance(rounds, list):
                    continue
                for r_idx in rounds:
                    pair = (str(nid), int(r_idx))
                    if pair in seen_pairs:
                        errors.append(f"duplicate execution for {pair[0]} round {pair[1] + 1} in {seen_pairs[pair]} and {label}")
                    else:
                        seen_pairs[pair] = label
        by_test = rep.get("passed", {})
        if isinstance(by_test, dict):
            for nid, kind_map in by_test.items():
                if nid in passed_counts and isinstance(kind_map, dict):
                    for k, cnt in kind_map.items():
                        passed_counts[nid][str(k)] += int(cnt)
        by_outcome = rep.get("outcomes", {})
        if isinstance(by_outcome, dict):
            for nid, states in by_outcome.items():
                if nid in outcome_seen and isinstance(states, list):
                    outcome_seen[nid].update(str(s) for s in states)
        by_marker = rep.get("marker_skipped", {})
        if isinstance(by_marker, dict):
            for nid, reason in by_marker.items():
                marker_skipped.setdefault(str(nid), str(reason))
        by_reason = rep.get("skip_reasons", {})
        if isinstance(by_reason, dict):
            for nid, reason in by_reason.items():
                skip_reasons.setdefault(str(nid), str(reason))
        by_normal = rep.get("normal_outcomes", {})
        if isinstance(by_normal, dict):
            for nid, state in by_normal.items():
                normal_outcomes.setdefault(str(nid), str(state))

    missing_parts = sorted(expected_labels - seen_labels)
    if missing_parts:
        errors.append(f"missing part report(s): {', '.join(missing_parts)}")

    if not expected_nodeids:
        return errors, [], []

    expected_pairs = {(nid, r_idx) for nid in expected_nodeids for r_idx in range(total_rounds)}
    missing_pairs = sorted(expected_pairs - set(seen_pairs))
    if missing_pairs:
        preview = ", ".join(f"{n} (r{r + 1})" for n, r in missing_pairs[:6])
        suffix = f" (+{len(missing_pairs) - 6} more)" if len(missing_pairs) > 6 else ""
        errors.append(f"incomplete run: {len(seen_pairs)}/{len(expected_pairs)} test-round(s) completed; missing {preview}{suffix}")

    proven: list[str] = []
    not_proven_here: list[dict[str, Any]] = []
    for nid in expected_nodeids:
        kmap = passed_counts[nid]
        total_passed = sum(kmap.values())
        missing_kinds = [k for k in required_kinds if kmap.get(k, 0) < 1]
        states = sorted(outcome_seen[nid])
        has_pass = bool(set(states) & {"passed", "xpassed"})
        has_skip = bool(set(states) & {"skipped", "xfailed"})
        normal_out = normal_outcomes.get(nid)

        if has_skip and has_pass:
            errors.append(f"test skipped only under the gate (observed outcomes: {', '.join(states)}): {nid}")
            continue
        if has_skip and normal_out is not None and normal_out not in ("skipped", "xfailed"):
            errors.append(f"test skipped only under the gate ({normal_out} in a normal run): {nid}")
            continue
        if total_passed >= min_rounds and not missing_kinds:
            proven.append(nid)
            continue

        marker_reason = marker_skipped.get(nid)
        raw_reason = skip_reasons.get(nid, "")
        non_pass = set(states) - {"passed", "xpassed"}
        if (
            "failed" not in states
            and non_pass
            and non_pass <= {"skipped", "xfailed"}
            and normal_out in ("skipped", "xfailed")
        ):
            not_proven_here.append({"target": nid, "reason": marker_reason or raw_reason or "skipped in ordinary run", "outcomes": states})
            continue

        detail = f"{total_passed}/{min_rounds} passing round(s)"
        if missing_kinds:
            detail += f"; missing kind(s): {', '.join(missing_kinds)}"
        if total_passed == 0 and states:
            detail += f"; observed outcomes: {', '.join(states)}"
        errors.append(f"test not proven steady: {nid} ({detail})")

    return errors, proven, not_proven_here


def verify_reports(
    plan: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
    expected_parts: int | None = None,
) -> list[str]:
    """Verify every shard succeeded and every non-exempt test passed required rounds and kinds."""
    errors, _proven, _not_proven = classify_results(plan, reports, expected_parts)
    return errors


def run_plan_part(
    part_spec: str,
    plan: Mapping[str, Any],
    *,
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    busy_procs: int | None = None,
) -> dict[str, Any]:
    """Execute the batches assigned to ``part_spec`` for ``plan`` and return a JSON-serializable report."""
    idx, total = pytest_parts.parse_part(part_spec)
    part_label = f"{idx}/{total}"
    total_rounds = int(plan.get("total_rounds", plan.get("min_rounds", DEFAULT_MIN_ROUNDS)))
    outer_seed = int(plan.get("seed", 0))
    expected_nodeids = list(plan.get("expected_nodeids", ()))
    shards = list(plan.get("shards", ()))
    shard = next((s for s in shards if s.get("id") == part_label), None)

    report: dict[str, Any] = {
        "part": part_label,
        "exitstatus": 0,
        "executed": {},
        "passed": {},
        "outcomes": {},
        "marker_skipped": {},
        "skip_reasons": {},
        "normal_outcomes": {},
        "error": "",
    }
    if plan.get("errors"):
        report["exitstatus"] = 1
        report["error"] = "; ".join(str(e) for e in plan["errors"])
        return report
    if shard is None:
        report["exitstatus"] = 1
        report["error"] = f"shard {part_label} not found in plan (expected {plan.get('parts')})"
        return report

    batches = list(shard.get("batches", ()))
    if not expected_nodeids or not batches:
        return report

    all_tests = impacted.discover_tests(root)
    seconds_map = impacted.load_seconds(root)
    siblings_by_file = plan.get("siblings_by_file", {})
    n_busy = default_busy_count() if busy_procs is None else busy_procs
    deadline = time.monotonic() + budget if budget > 0 else None
    executed_acc: dict[str, list[int]] = defaultdict(list)
    passed_acc: dict[str, dict[str, int]] = defaultdict(dict)
    outcomes_acc: dict[str, set[str]] = defaultdict(set)
    marker_acc: dict[str, str] = {}
    reason_acc: dict[str, str] = {}

    for b_idx, batch in enumerate(batches):
        if deadline is not None and time.monotonic() >= deadline:
            msg = f"stopped on {budget:g}s budget after {b_idx}/{len(batches)} batch(es) in part {part_label}"
            print(f"flaky: FAIL ({msg})")
            report["exitstatus"] = 1
            report["error"] = msg
            break
        run_idx = int(batch["round"])
        kind = str(batch["kind"])
        suite_name = str(batch["suite"])
        run_seed = int(batch["seed"])
        batch_nodeids = [str(n) for n in batch["nodeids"]]
        remaining = (deadline - time.monotonic()) if deadline is not None else None
        timeout = max(0.5, remaining) if remaining is not None else None
        companions: tuple[str, ...] = ()
        tz = ""
        hashseed = ""
        if kind in ("after-others", "before-others"):
            file_comps = choose_companions(batch_nodeids, suite_name, all_tests, seconds_map, run_seed)
            sib_comps = choose_siblings(batch_nodeids, siblings_by_file, run_seed)
            companions = (*sib_comps, *file_comps)
        elif kind == "order":
            companions = choose_siblings(batch_nodeids, siblings_by_file, run_seed)
        elif kind == "env":
            hashseed, tz = choose_env(run_seed)

        res = run_once(
            kind,
            batch_nodeids,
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
            msg = (
                f"stopped on {budget:g}s budget after {b_idx}/{len(batches)} batch(es) "
                f"(run {run_idx + 1} {kind} timed out; outer seed={outer_seed})"
            )
            print(f"flaky: FAIL ({msg})")
            report["exitstatus"] = 1
            report["error"] = msg
            break
        if res.returncode != 0:
            if run_idx == 0 and kind == "plain":
                header = f"flaky: FAILING TEST (failed on first plain run, not flaky; suite={suite_name}, seed={run_seed})"
            else:
                header = f"flaky: FLAKY TEST (run {run_idx + 1}, kind={kind}, suite={suite_name}, seed={run_seed})"
            print(header)
            if res.failed:
                for nid in res.failed:
                    print(f"  failed: {nid}")
            else:
                print("  failed: (pytest exited non-zero without a recorded failing nodeid)")
            print(f"repro: {format_repro(res)}")
            if res.output:
                print(_tail_lines(res.output))
            report["exitstatus"] = 1
            report["error"] = header
            break
        print(
            f"flaky: ok [{part_label}] run {run_idx + 1}/{total_rounds} [{suite_name}] kind={kind} "
            f"n={len(batch_nodeids)} seed={run_seed} ({res.duration:.2f}s)",
            flush=True,
        )
        for nid in batch_nodeids:
            executed_acc[nid].append(run_idx)
            outcome = res.outcomes.get(nid)
            if outcome is not None:
                outcomes_acc[nid].add(outcome)
                if outcome == "passed":
                    passed_acc[nid][kind] = passed_acc[nid].get(kind, 0) + 1
            if nid in res.marker_skipped:
                marker_acc.setdefault(nid, res.marker_skipped[nid])
            if nid in res.skip_reasons:
                reason_acc.setdefault(nid, res.skip_reasons[nid])

    # Confirm any skipped/xfailed tests also skip/xfail in a normal run (without FLAKY_* env vars).
    skipped_to_check = sorted(
        nid for nid, states in outcomes_acc.items()
        if (states & {"skipped", "xfailed"}) and "failed" not in states
    )
    if skipped_to_check:
        remaining = (deadline - time.monotonic()) if deadline is not None else None
        probe_timeout = max(5.0, remaining) if remaining is not None else None
        report["normal_outcomes"] = run_normal_outcomes(skipped_to_check, root=root, timeout=probe_timeout)

    report["executed"] = {nid: sorted(rs) for nid, rs in sorted(executed_acc.items())}
    report["passed"] = {nid: dict(sorted(km.items())) for nid, km in sorted(passed_acc.items())}
    report["outcomes"] = {nid: sorted(st) for nid, st in sorted(outcomes_acc.items())}
    report["marker_skipped"] = dict(sorted(marker_acc.items()))
    report["skip_reasons"] = dict(sorted(reason_acc.items()))
    return report


def run_flaky(
    targets: Sequence[str],
    *,
    indirect_targets: Sequence[tuple[str, int]] = (),
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    max_runs: int | None = None,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    base_seed: int | None = None,
    busy_procs: int | None = None,
    exceptions_path: Path = EXCEPTIONS_PATH,
    sample_cap: int = DEFAULT_SAMPLE_CAP,
    max_shards: int = DEFAULT_MAX_SHARDS,
    head_nodeids: Sequence[str] | None = None,
    added_nodeids: frozenset[str] = frozenset(),
    initial_errors: Sequence[str] = (),
) -> int:
    """Run ``targets`` (and sampled ``indirect_targets``) across all flake-finding kinds."""
    if not targets and not indirect_targets and not initial_errors:
        print("flaky: no new or changed tests; nothing to run")
        return 0
    plan, plan_errors = build_plan(
        targets,
        indirect_targets=indirect_targets,
        root=root,
        parts=1,
        target_seconds=None,
        min_rounds=min_rounds,
        max_runs=max_runs,
        base_seed=base_seed,
        exceptions_path=exceptions_path,
        sample_cap=sample_cap,
        max_shards=max_shards,
        head_nodeids=head_nodeids,
        added_nodeids=added_nodeids,
        initial_errors=initial_errors,
    )
    if plan["exempt"]:
        _print_exemptions(plan["exempt"])
    if plan["indirect_left"] > 0:
        print(
            f"flaky: sampled {len(plan['sampled_nodeids'])}/{plan['indirect_total']} affected test(s) "
            f"({plan['indirect_left']} left to the ordinary suite)"
        )
    if plan_errors:
        for err in plan_errors:
            print(f"flaky: FAIL: {err}")
        return 1
    if not plan["expected_nodeids"]:
        if plan["exempt"]:
            print(f"flaky: all {len(plan['exempt'])} selected test(s) are exempt; nothing to run")
        else:
            print("flaky: no new or changed tests; nothing to run")
        return 0

    report = run_plan_part("1/1", plan, root=root, budget=budget, busy_procs=busy_procs)
    errors, proven, not_proven = classify_results(plan, [report], 1)
    if not_proven:
        _print_not_proven_here(not_proven)
    if errors:
        for err in errors:
            print(f"flaky: FAIL: {err}")
        return 1
    print(
        f"flaky: proven {len(proven)} test(s) across {plan['total_rounds']} round(s) covering every kind"
        + (f" ({len(not_proven)} not proven here)" if not_proven else "")
        + f" (outer seed={plan['seed']})"
    )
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


def _failure_text(output: str, limit: int = 20_000) -> str:
    """What pytest said about its failures: from the FAILURES/ERRORS heading on, or else the end of the output."""
    heading = re.search(r"^=+ (?:FAILURES|ERRORS) =+$", output, re.MULTILINE)
    return output[heading.start():][:limit] if heading else output[-limit:]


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
    failures: list[tuple[str, str]] = []  # (which pass, what pytest said): a flip cannot be explained without it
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
        if res.returncode != 0:
            failures.append((f"pass {i}/3 ({mode})", _failure_text(res.output)))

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
    if flaky:
        for which, text in failures:  # the job log only: tracebacks are too long for the summary
            print(f"\n--- nightly {part} {which} output ---\n{text}", flush=True)
    return 1 if flaky else 0


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def _write_github_output(path: Path | None, plan: Mapping[str, Any]) -> None:
    if path is None:
        return
    shard_ids = [str(s["id"]) for s in plan.get("shards", ())]
    has_work = "true" if plan.get("expected_nodeids") and not plan.get("errors") else "false"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"shards={json.dumps(shard_ids, separators=(',', ':'))}\n")
        fh.write(f"parts={len(shard_ids)}\n")
        fh.write(f"has_work={has_work}\n")


def _format_plan_counts(plan: Mapping[str, Any]) -> str:
    base = f"{len(plan['direct_nodeids'])} new/changed + {len(plan['sampled_nodeids'])} sampled affected test(s)"
    left = int(plan.get("indirect_left", 0))
    if left > 0 or int(plan.get("indirect_total", 0)) > 0:
        return f"{base} ({left} left to the ordinary suite)"
    return base


def _main_subcommand(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="checks.flaky")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--base", default=None)
    p_plan.add_argument("--parts", type=int, default=None)
    p_plan.add_argument("--target-seconds", type=float, default=SHARD_TARGET_SECONDS)
    p_plan.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS)
    p_plan.add_argument("--sample-cap", type=int, default=DEFAULT_SAMPLE_CAP)
    p_plan.add_argument("--max-shards", type=int, default=DEFAULT_MAX_SHARDS)
    p_plan.add_argument("--seed", type=int, default=None)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--root", type=Path, default=ROOT)
    p_plan.add_argument("--exceptions", type=Path, default=None)
    p_plan.add_argument("--github-output", type=Path, default=None)
    p_plan.add_argument("--bootstrap", action="store_true", help="Mark plan as first-introduction bootstrap.")
    p_plan.add_argument("--empty", action="store_true", help="Emit an empty plan (used on non-PR pushes).")
    p_plan.add_argument("targets", nargs="*")

    p_part = sub.add_parser("part")
    p_part.add_argument("part")
    p_part.add_argument("--plan", type=Path, required=True)
    p_part.add_argument("--out", type=Path, required=True)
    p_part.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    p_part.add_argument("--busy-procs", type=int, default=None)
    p_part.add_argument("--root", type=Path, default=ROOT)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--plan", type=Path, required=True)
    p_verify.add_argument("--parts", type=int, default=None)
    p_verify.add_argument("part_files", nargs="+", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "plan":
        root = args.root.resolve()
        exc_path = args.exceptions if args.exceptions is not None else EXCEPTIONS_PATH
        if args.empty:
            shards = [{"id": "1/1", "est_seconds": 0.0, "batches": []}]
            plan: dict[str, Any] = {
                "note": "non-PR push (nightly-flaky runs the full suite on main)",
                "bootstrap": False,
                "parts": 1,
                "min_rounds": args.min_rounds,
                "total_rounds": args.min_rounds,
                "required_kinds": list(REQUIRED_KINDS),
                "seed": 0,
                "sample_cap": args.sample_cap,
                "max_shards": args.max_shards,
                "selectors": [],
                "direct_nodeids": [],
                "sampled_nodeids": [],
                "indirect_total": 0,
                "indirect_left": 0,
                "expected_nodeids": [],
                "measured_seconds": {},
                "shards": shards,
                "exempt": [],
                "errors": [],
            }
            _write_json(args.out, plan)
            _write_github_output(args.github_output, plan)
            print(f"flaky plan: empty ({plan['note']})")
            return 0
        try:
            sel = select_targets(args.targets, base=args.base, root=root, require_origin_main=True)
        except (FileNotFoundError, ValueError) as exc:
            print(f"flaky plan: FAIL: {exc}", file=sys.stderr)
            return 1
        target_s = None if args.target_seconds <= 0 else args.target_seconds
        plan, errors = build_plan(
            sel.direct,
            indirect_targets=sel.indirect,
            root=root,
            parts=args.parts,
            target_seconds=target_s,
            min_rounds=args.min_rounds,
            base_seed=args.seed,
            exceptions_path=exc_path,
            sample_cap=args.sample_cap,
            max_shards=args.max_shards,
            head_nodeids=sel.head_nodeids,
            added_nodeids=sel.added_nodeids,
            initial_errors=sel.errors,
            note=sel.note,
            bootstrap=args.bootstrap,
        )
        _write_json(args.out, plan)
        _write_github_output(args.github_output, plan)
        if plan["exempt"]:
            _print_exemptions(plan["exempt"])
        if errors:
            for err in errors:
                print(f"flaky plan: FAIL: {err}", file=sys.stderr)
            return 1
        if not plan["expected_nodeids"]:
            print(f"flaky plan: no new or changed tests ({sel.note}); nothing to run")
        else:
            print(
                f"flaky plan: {_format_plan_counts(plan)} ({sel.note}), "
                f"min_rounds={plan['min_rounds']}, shards={plan['parts']}, seed={plan['seed']}"
            )
        return 0

    if args.cmd == "part":
        root = args.root.resolve()
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        report = run_plan_part(args.part, plan, root=root, budget=args.budget, busy_procs=args.busy_procs)
        _write_json(args.out, report)
        return 0 if report["exitstatus"] == 0 else 1

    if args.cmd == "verify":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.part_files]
        if plan.get("exempt"):
            _print_exemptions(plan["exempt"])
        errors, proven, not_proven = classify_results(plan, reports, args.parts)
        if not_proven:
            _print_not_proven_here(not_proven)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        if not plan.get("expected_nodeids"):
            print("ok: no new or changed non-exempt tests to repeat")
        else:
            n_parts = int(plan.get("parts", 1)) if args.parts is None else args.parts
            print(
                f"ok: proven {len(proven)} test(s) >= {plan['min_rounds']} round(s) covering every kind across {n_parts} shard(s)"
                + (f" ({len(not_proven)} not proven here)" if not_proven else "")
            )
        return 0

    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prove new and changed tests are steady under varied conditions.")
    parser.add_argument("files", nargs="*", help="Optional explicit test files or nodeids (default: new/changed since origin/main).")
    parser.add_argument("--flaky-new", action="store_true", help="Strict PR mode: require origin/main and full default rounds.")
    parser.add_argument("--base", default=None, help="Git ref to diff against (default: merge-base with origin/main).")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help=f"Time budget in seconds (default: {DEFAULT_BUDGET:g}).")
    parser.add_argument("--runs", type=int, default=None, help=f"Total rounds to run (default: {DEFAULT_MIN_ROUNDS}).")
    parser.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS, help=f"Required passing rounds per test (default: {DEFAULT_MIN_ROUNDS}).")
    parser.add_argument("--sample-cap", type=int, default=DEFAULT_SAMPLE_CAP, help=f"Max affected indirect tests sampled (default: {DEFAULT_SAMPLE_CAP}).")
    parser.add_argument("--max-shards", type=int, default=DEFAULT_MAX_SHARDS, help=f"Hard cap on matrix shards (default: {DEFAULT_MAX_SHARDS}).")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic starting seed.")
    parser.add_argument("--busy-procs", type=int, default=None, help="Number of busy worker processes (default: cpu_count + 1).")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--exceptions", type=Path, default=None, help="Path to flaky exceptions TOML file.")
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
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ("plan", "part", "verify"):
        return _main_subcommand(raw_argv)

    parser = _build_parser()
    args = parser.parse_args(raw_argv)
    if args.budget < 0:
        parser.error("--budget must be >= 0")
    if args.min_rounds < 1:
        parser.error("--min-rounds must be >= 1")
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.sample_cap < 0:
        parser.error("--sample-cap must be >= 0")
    if args.max_shards < 1:
        parser.error("--max-shards must be >= 1")
    if args.flaky_new:
        if args.files:
            parser.error("--flaky-new does not accept explicit test files")
        if args.min_rounds < DEFAULT_MIN_ROUNDS:
            parser.error(f"--flaky-new refuses --min-rounds below {DEFAULT_MIN_ROUNDS} (got {args.min_rounds})")
        if args.runs is not None and args.runs < DEFAULT_MIN_ROUNDS:
            parser.error(f"--flaky-new refuses --runs below {DEFAULT_MIN_ROUNDS} (got {args.runs})")

    root = args.root.resolve()
    exc_path = args.exceptions if args.exceptions is not None else EXCEPTIONS_PATH

    if args.nightly_part is not None:
        return run_nightly_part(
            args.nightly_part,
            root=root,
            seed=0 if args.seed is None else args.seed,
            busy_procs=args.busy_procs,
            files_override=[normalize_rel(f, root) for f in args.files] if args.files else None,
        )

    try:
        sel = select_targets(args.files, base=args.base, root=root, require_origin_main=args.flaky_new)
    except (FileNotFoundError, ValueError) as exc:
        print(f"flaky: {exc}", file=sys.stderr)
        return 2

    if args.once:
        if not sel.direct:
            print("flaky: --once needs at least one test file or nodeid", file=sys.stderr)
            return 2
        companions = tuple(c for c in args.companions.split(",") if c)
        seed = 0 if args.seed is None else args.seed
        suites = split_suites(sel.direct)
        if len(suites) > 1:
            print("flaky: --once cannot mix core-py and non-core test targets in one process", file=sys.stderr)
            return 2
        suite_name, suite_targets = suites[0]
        res = run_once(
            args.kind,
            suite_targets,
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

    if not sel.direct and not sel.indirect and not sel.errors:
        print(f"flaky: no new or changed tests ({sel.note}); nothing to run")
        return 0
    total_rounds = args.min_rounds if args.runs is None else args.runs
    print(
        f"flaky: {len(sel.direct)} direct, {len(sel.indirect)} indirect selector(s) "
        f"({sel.note}), budget={args.budget:g}s, min_rounds={args.min_rounds}, runs={total_rounds}"
    )
    return run_flaky(
        sel.direct,
        indirect_targets=sel.indirect,
        root=root,
        budget=args.budget,
        max_runs=args.runs,
        min_rounds=args.min_rounds,
        base_seed=args.seed,
        busy_procs=args.busy_procs,
        exceptions_path=exc_path,
        sample_cap=args.sample_cap,
        max_shards=args.max_shards,
        head_nodeids=sel.head_nodeids,
        added_nodeids=sel.added_nodeids,
        initial_errors=sel.errors,
    )


if __name__ == "__main__":
    sys.exit(main())
