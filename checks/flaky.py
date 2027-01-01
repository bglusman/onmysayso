"""Prove new and changed tests are steady before merge by running them across varied conditions.

    python3 -m checks.flaky [--base REF] [--budget SECONDS] [--runs N] [--min-rounds N] [--seed SEED] [FILES...]
    python3 -m checks.flaky plan --base REF --parts N --out PLAN_JSON [--min-rounds N] [--seed SEED]
    python3 -m checks.flaky part K/N --plan PLAN_JSON --out PART_JSON [--budget SECONDS] [--busy-procs N]
    python3 -m checks.flaky verify --plan PLAN_JSON --parts N PART_JSON...
    python3 -m checks.flaky --once --kind KIND --seed SEED [options] -- TARGETS...
    python3 -m checks.flaky --nightly-part PART [--seed SEED] [--busy-procs N]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from checks import impacted, pytest_parts

ROOT = impacted.ROOT
EXCEPTIONS_PATH = ROOT / "checks" / "flaky_exceptions.toml"
DEFAULT_BUDGET = 300.0
DEFAULT_PARTS = 4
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
_DYNAMIC_CALLS = frozenset({"eval", "exec", "globals", "locals", "vars", "__import__", "import_module"})

_PLUGIN_SOURCE = r'''
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import pytest

_FAILED = set()
_OUTCOMES = {}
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
        end = time.monotonic() + actual
        try:
            while time.monotonic() < end:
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
        "collected_nodeids": _COLLECTED_IDS,
        "exitstatus": int(exitstatus),
        "failed": sorted(_FAILED),
        "outcomes": _OUTCOMES,
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
'''


@dataclass(frozen=True)
class ExceptionEntry:
    pattern: str
    reason: str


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


@dataclass(frozen=True)
class _ParsedModule:
    tests: dict[str, str]
    test_refs: dict[str, frozenset[str]]
    fixtures: dict[str, str]
    fixture_refs: dict[str, frozenset[str]]
    autouse_fixtures: frozenset[str]
    helpers: dict[str, str]
    helper_refs: dict[str, frozenset[str]]
    hooks: dict[str, str]
    hook_refs: dict[str, frozenset[str]]
    imports: dict[str, str]
    import_star: bool
    other_stmts: tuple[str, ...]
    other_refs: frozenset[str]
    has_dynamic: bool
    class_tests: dict[str, tuple[str, ...]]
    class_headers: dict[str, str]
    class_other: dict[str, tuple[str, ...]]
    class_helpers: dict[str, dict[str, str]]
    class_helper_refs: dict[str, dict[str, frozenset[str]]]
    class_fixtures: dict[str, dict[str, str]]
    class_fixture_refs: dict[str, dict[str, frozenset[str]]]
    class_autouse: dict[str, frozenset[str]]
    module_import_stars: tuple[str, ...]
    imported_names_from: dict[str, frozenset[str]]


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
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{path}: exception #{i} must have a non-empty 'pattern'")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}: exception #{i} must have a non-empty 'reason'")
        entries.append(ExceptionEntry(pattern=pattern.strip().replace("\\", "/"), reason=reason.strip()))
    return tuple(entries)


def match_exception(target: str, exceptions: Sequence[ExceptionEntry]) -> ExceptionEntry | None:
    """Return the first exception matching a selector or concrete nodeid, or None."""
    base = nodeid_base(target)
    file_part = nodeid_file(target)
    for entry in exceptions:
        pat = entry.pattern
        if pat.endswith("/"):
            if file_part.startswith(pat):
                return entry
        elif target == pat or base == pat or file_part == pat:
            return entry
    return None


# ------------------------------------------------------------------ AST change selection


def _is_fixture_decorator(dec: ast.expr) -> tuple[bool, bool]:
    """Return ``(is_fixture, is_autouse)`` for a decorator expression."""
    call_args: list[ast.keyword] = []
    target = dec
    if isinstance(dec, ast.Call):
        target = dec.func
        call_args = dec.keywords
    is_fix = (isinstance(target, ast.Name) and target.id == "fixture") or (
        isinstance(target, ast.Attribute) and target.attr == "fixture"
    )
    if not is_fix:
        return False, False
    for kw in call_args:
        if kw.arg == "autouse":
            if isinstance(kw.value, ast.Constant):
                return True, bool(kw.value.value)
            return True, True
    return True, False


def _fixture_info(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
    for dec in node.decorator_list:
        is_fix, is_auto = _is_fixture_decorator(dec)
        if is_fix:
            return True, is_auto
    return False, False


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
            if (isinstance(fn, ast.Attribute) and fn.attr == "usefixtures") or (
                isinstance(fn, ast.Name) and fn.id == "usefixtures"
            ):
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
            if isinstance(fn, ast.Attribute) and fn.attr in ("import_module",):
                return True
    return False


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


def _parse_module(source: str) -> _ParsedModule | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    tests: dict[str, str] = {}
    test_refs: dict[str, frozenset[str]] = {}
    fixtures: dict[str, str] = {}
    fixture_refs: dict[str, frozenset[str]] = {}
    autouse_fixtures: set[str] = set()
    helpers: dict[str, str] = {}
    helper_refs: dict[str, frozenset[str]] = {}
    hooks: dict[str, str] = {}
    hook_refs: dict[str, frozenset[str]] = {}
    imports: dict[str, str] = {}
    import_star = False
    other_stmts: list[str] = []
    other_refs: set[str] = set()
    class_tests: dict[str, tuple[str, ...]] = {}
    class_headers: dict[str, str] = {}
    class_other: dict[str, tuple[str, ...]] = {}
    class_helpers: dict[str, dict[str, str]] = {}
    class_helper_refs: dict[str, dict[str, frozenset[str]]] = {}
    class_fixtures: dict[str, dict[str, str]] = {}
    class_fixture_refs: dict[str, dict[str, frozenset[str]]] = {}
    class_autouse: dict[str, frozenset[str]] = {}
    module_import_stars: list[str] = []
    imported_names_from: dict[str, set[str]] = defaultdict(set)

    body = list(tree.body)
    # Ignore a module docstring when diffing top-level statements.
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]

    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dumped = _dump(stmt)
            is_fix, is_auto = _fixture_info(stmt)
            if is_fix:
                fixtures[stmt.name] = dumped
                fixture_refs[stmt.name] = _collect_refs(stmt, include_params=True)
                if is_auto:
                    autouse_fixtures.add(stmt.name)
            elif stmt.name.startswith("pytest_"):
                hooks[stmt.name] = dumped
                hook_refs[stmt.name] = _collect_refs(stmt)
            elif stmt.name.startswith("test_"):
                tests[stmt.name] = dumped
                test_refs[stmt.name] = _collect_refs(stmt, include_params=True)
            else:
                helpers[stmt.name] = dumped
                helper_refs[stmt.name] = _collect_refs(stmt)
        elif isinstance(stmt, ast.ClassDef):
            if stmt.name.startswith("Test"):
                cname = stmt.name
                header = ast.dump(
                    ast.ClassDef(
                        name=stmt.name,
                        bases=stmt.bases,
                        keywords=stmt.keywords,
                        body=[],
                        decorator_list=stmt.decorator_list,
                        type_params=getattr(stmt, "type_params", []),
                    ),
                    include_attributes=False,
                )
                class_headers[cname] = header
                c_tests: list[str] = []
                c_other: list[str] = []
                c_helpers: dict[str, str] = {}
                c_helper_refs: dict[str, frozenset[str]] = {}
                c_fixtures: dict[str, str] = {}
                c_fixture_refs: dict[str, frozenset[str]] = {}
                c_autouse: set[str] = set()
                c_body = list(stmt.body)
                if (
                    c_body
                    and isinstance(c_body[0], ast.Expr)
                    and isinstance(c_body[0].value, ast.Constant)
                    and isinstance(c_body[0].value.value, str)
                ):
                    c_body = c_body[1:]
                for m in c_body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        mdump = _dump(m)
                        is_fix, is_auto = _fixture_info(m)
                        if is_fix:
                            c_fixtures[m.name] = mdump
                            c_fixture_refs[m.name] = _collect_refs(m, include_params=True, include_self_attrs=True)
                            if is_auto:
                                c_autouse.add(m.name)
                        elif m.name.startswith("test_"):
                            qid = f"{cname}::{m.name}"
                            tests[qid] = mdump
                            test_refs[qid] = _collect_refs(m, include_params=True, include_self_attrs=True)
                            c_tests.append(qid)
                        else:
                            c_helpers[m.name] = mdump
                            c_helper_refs[m.name] = _collect_refs(m, include_params=True, include_self_attrs=True)
                    elif isinstance(m, (ast.Assign, ast.AnnAssign)):
                        names = _assign_names(m)
                        if names and "pytestmark" not in names:
                            mdump = _dump(m)
                            mrefs = _collect_refs(m, include_self_attrs=True)
                            for nm in names:
                                c_helpers[nm] = mdump
                                c_helper_refs[nm] = mrefs
                        else:
                            c_other.append(_dump(m))
                    else:
                        c_other.append(_dump(m))
                class_tests[cname] = tuple(c_tests)
                class_other[cname] = tuple(c_other)
                class_helpers[cname] = c_helpers
                class_helper_refs[cname] = c_helper_refs
                class_fixtures[cname] = c_fixtures
                class_fixture_refs[cname] = c_fixture_refs
                class_autouse[cname] = frozenset(c_autouse)
            else:
                helpers[stmt.name] = _dump(stmt)
                helper_refs[stmt.name] = _collect_refs(stmt)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            names = _assign_names(stmt)
            if names and "pytestmark" not in names:
                dumped = _dump(stmt)
                refs = _collect_refs(stmt)
                for nm in names:
                    helpers[nm] = dumped
                    helper_refs[nm] = refs
            else:
                other_stmts.append(_dump(stmt))
                other_refs.update(_collect_refs(stmt))
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                imports[bound] = f"import {alias.name} as {bound}"
        elif isinstance(stmt, ast.ImportFrom):
            mod = "." * stmt.level + (stmt.module or "")
            for alias in stmt.names:
                if alias.name == "*":
                    import_star = True
                    module_import_stars.append(mod)
                else:
                    bound = alias.asname or alias.name
                    imports[bound] = f"from {mod} import {alias.name} as {bound}"
                    imported_names_from[mod].add(alias.name)
        else:
            other_stmts.append(_dump(stmt))
            other_refs.update(_collect_refs(stmt))

    return _ParsedModule(
        tests=tests,
        test_refs=test_refs,
        fixtures=fixtures,
        fixture_refs=fixture_refs,
        autouse_fixtures=frozenset(autouse_fixtures),
        helpers=helpers,
        helper_refs=helper_refs,
        hooks=hooks,
        hook_refs=hook_refs,
        imports=imports,
        import_star=import_star,
        other_stmts=tuple(other_stmts),
        other_refs=frozenset(other_refs),
        has_dynamic=_has_dynamic_lookup(tree),
        class_tests=class_tests,
        class_headers=class_headers,
        class_other=class_other,
        class_helpers=class_helpers,
        class_helper_refs=class_helper_refs,
        class_fixtures=class_fixtures,
        class_fixture_refs=class_fixture_refs,
        class_autouse=class_autouse,
        module_import_stars=tuple(module_import_stars),
        imported_names_from={k: frozenset(v) for k, v in imported_names_from.items()},
    )


def _changed_dict_keys(old: Mapping[str, str], new: Mapping[str, str]) -> set[str]:
    return {k for k in set(old) | set(new) if old.get(k) != new.get(k)}


def _reverse_closure(
    changed_names: set[str],
    deps_by_name: Mapping[str, frozenset[str]],
) -> set[str]:
    """Transitively expand ``changed_names`` to every name that references them."""
    rev: dict[str, set[str]] = defaultdict(set)
    for owner, refs in deps_by_name.items():
        for ref in refs:
            rev[ref].add(owner)
    affected = set(changed_names)
    q = deque(changed_names)
    while q:
        cur = q.popleft()
        for nxt in rev.get(cur, ()):
            if nxt not in affected:
                affected.add(nxt)
                q.append(nxt)
    return affected


def _tests_using_names(mod: _ParsedModule, target_names: set[str]) -> set[str]:
    """Return all tests in ``mod`` that transitively use any name in ``target_names``."""
    if not target_names:
        return set()
    # Expand across module-level helpers and fixtures first.
    mod_deps: dict[str, frozenset[str]] = {**mod.helper_refs, **mod.fixture_refs}
    expanded = _reverse_closure(target_names, mod_deps)
    selected: set[str] = set()
    for qid, refs in mod.test_refs.items():
        if "::" in qid:
            cname = qid.split("::", 1)[0]
            c_deps = {**mod.class_helper_refs.get(cname, {}), **mod.class_fixture_refs.get(cname, {})}
            c_expanded = _reverse_closure(expanded, c_deps)
            if refs & c_expanded:
                selected.add(qid)
        elif refs & expanded:
            selected.add(qid)
    return selected


def _diff_module(old_src: str | None, new_src: str) -> tuple[bool, set[str], set[str]]:
    """Compare base and current source of a Python module.

    Returns ``(whole_file, selected_test_qids, changed_public_names)``.
    """
    new_mod = _parse_module(new_src)
    if new_mod is None:
        return True, set(), set()
    if old_src is None:
        return True, set(new_mod.tests), set(new_mod.helpers) | set(new_mod.fixtures)
    old_mod = _parse_module(old_src)
    if old_mod is None:
        return True, set(new_mod.tests), set(new_mod.helpers) | set(new_mod.fixtures)

    if new_mod.other_stmts != old_mod.other_stmts:
        return True, set(new_mod.tests), set()
    if new_mod.import_star != old_mod.import_star:
        return True, set(new_mod.tests), set()

    changed_helpers = _changed_dict_keys(old_mod.helpers, new_mod.helpers)
    changed_fixtures = _changed_dict_keys(old_mod.fixtures, new_mod.fixtures)
    changed_imports = _changed_dict_keys(old_mod.imports, new_mod.imports)
    changed_hooks = _changed_dict_keys(old_mod.hooks, new_mod.hooks)
    changed_module_names = changed_helpers | changed_fixtures | changed_imports

    # Hooks or autouse fixtures affect everything in scope.
    if changed_hooks:
        return True, set(new_mod.tests), changed_module_names
    all_autouse = old_mod.autouse_fixtures | new_mod.autouse_fixtures
    if changed_fixtures & all_autouse:
        return True, set(new_mod.tests), changed_module_names

    expanded_names = _reverse_closure(
        changed_module_names,
        {**new_mod.helper_refs, **new_mod.fixture_refs, **old_mod.helper_refs, **old_mod.fixture_refs},
    )
    if expanded_names & set(new_mod.hook_refs):
        return True, set(new_mod.tests), expanded_names
    if any(new_mod.hook_refs[h] & expanded_names for h in new_mod.hook_refs):
        return True, set(new_mod.tests), expanded_names
    if expanded_names & (new_mod.other_refs | old_mod.other_refs):
        return True, set(new_mod.tests), expanded_names
    if expanded_names and (new_mod.has_dynamic or old_mod.has_dynamic):
        return True, set(new_mod.tests), expanded_names

    # Any changed import that is referenced nowhere in tests/helpers/fixtures may have side effects.
    if changed_imports:
        all_refs = set(new_mod.other_refs)
        for rs in (
            new_mod.test_refs.values(),
            new_mod.helper_refs.values(),
            new_mod.fixture_refs.values(),
            new_mod.hook_refs.values(),
        ):
            for r in rs:
                all_refs.update(r)
        for ch_refs in new_mod.class_helper_refs.values():
            for r in ch_refs.values():
                all_refs.update(r)
        for cf_refs in new_mod.class_fixture_refs.values():
            for r in cf_refs.values():
                all_refs.update(r)
        for imp_name in changed_imports:
            if imp_name in new_mod.imports and imp_name not in all_refs:
                return True, set(new_mod.tests), expanded_names

    # Directly added or modified tests (including renamed or moved across classes).
    selected: set[str] = {qid for qid, dump in new_mod.tests.items() if old_mod.tests.get(qid) != dump}
    # Tests referencing changed module-level helpers/fixtures/imports.
    selected.update(_tests_using_names(new_mod, expanded_names))

    # Class-level diffs for Test* classes.
    for cname, c_tests in new_mod.class_tests.items():
        if cname not in old_mod.class_tests:
            selected.update(c_tests)
            continue
        if new_mod.class_headers.get(cname) != old_mod.class_headers.get(cname):
            selected.update(c_tests)
            continue
        if new_mod.class_other.get(cname) != old_mod.class_other.get(cname):
            selected.update(c_tests)
            continue
        c_ch_helpers = _changed_dict_keys(old_mod.class_helpers.get(cname, {}), new_mod.class_helpers.get(cname, {}))
        c_ch_fixtures = _changed_dict_keys(old_mod.class_fixtures.get(cname, {}), new_mod.class_fixtures.get(cname, {}))
        c_autouse = old_mod.class_autouse.get(cname, frozenset()) | new_mod.class_autouse.get(cname, frozenset())
        if c_ch_fixtures & c_autouse:
            selected.update(c_tests)
            continue
        c_changed = c_ch_helpers | c_ch_fixtures
        if c_changed:
            c_deps = {
                **new_mod.class_helper_refs.get(cname, {}),
                **new_mod.class_fixture_refs.get(cname, {}),
                **old_mod.class_helper_refs.get(cname, {}),
                **old_mod.class_fixture_refs.get(cname, {}),
            }
            c_expanded = _reverse_closure(c_changed, c_deps)
            for qid in c_tests:
                if new_mod.test_refs.get(qid, frozenset()) & c_expanded:
                    selected.add(qid)

    return False, selected, expanded_names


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


def _git_show_optional(base: str, rel: str, root: Path) -> str | None:
    run = subprocess.run(
        ["git", "show", "--no-ext-diff", f"{base}:{rel}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode == 0:
        return run.stdout
    return None


def _file_in_conftest_scope(test_rel: str, conftest_rel: str) -> bool:
    folder = PurePosixPath(conftest_rel).parent
    if folder == PurePosixPath("."):
        return True
    return PurePosixPath(test_rel).is_relative_to(folder)


def _select_cross_file_importers(
    changed_rel: str,
    changed_names: set[str],
    all_tests: Sequence[str],
    root: Path,
    parsed_cache: dict[str, _ParsedModule | None],
) -> tuple[set[str], dict[str, set[str]]]:
    """Find other test files that import changed helper names from ``changed_rel``."""
    stem = PurePosixPath(changed_rel).stem
    whole: set[str] = set()
    by_file: dict[str, set[str]] = defaultdict(set)
    if not changed_names:
        return whole, by_file
    for tref in all_tests:
        if tref == changed_rel:
            continue
        mod = parsed_cache.get(tref)
        if mod is None:
            continue
        for src_mod in mod.module_import_stars:
            if src_mod.split(".")[-1] == stem:
                whole.add(tref)
                break
        if tref in whole:
            continue
        hit_names: set[str] = set()
        for src_mod, names in mod.imported_names_from.items():
            if src_mod.split(".")[-1] == stem:
                hit_names.update(names & changed_names)
        if hit_names:
            if mod.has_dynamic:
                whole.add(tref)
            else:
                by_file[tref].update(_tests_using_names(mod, hit_names))
    return whole, by_file


def select_changed_tests(
    *,
    base: str | None = None,
    root: Path = ROOT,
) -> tuple[list[str], str]:
    """Select exact node-id selectors for new or changed tests against ``base``."""
    ref, note = impacted.resolve_base(base, root)
    _git_verify_base(ref, root)
    changed = impacted.changed_files(ref, root)
    all_tests = impacted.discover_tests(root)
    all_test_set = set(all_tests)

    ref_label = ref[:12] if len(ref) == 40 and all(c in "0123456789abcdef" for c in ref) else ref
    msg = f"changed vs {ref_label}" + (f" ({note})" if note else "")

    whole_files: set[str] = set()
    selected_by_file: dict[str, set[str]] = defaultdict(set)
    changed_test_exports: list[tuple[str, set[str]]] = []
    parsed_cache: dict[str, _ParsedModule | None] = {}

    def get_parsed(rel: str) -> _ParsedModule | None:
        if rel not in parsed_cache:
            path = root / rel
            parsed_cache[rel] = _parse_module(path.read_text(encoding="utf-8", errors="ignore")) if path.is_file() else None
        return parsed_cache[rel]

    for rel in changed:
        p = PurePosixPath(rel)
        if p.name == "conftest.py":
            scoped = [t for t in all_tests if _file_in_conftest_scope(t, rel)]
            if not (root / rel).is_file():
                whole_files.update(scoped)
                continue
            old_src = _git_show_optional(ref, rel, root)
            new_src = (root / rel).read_text(encoding="utf-8", errors="ignore")
            is_whole, _, changed_names = _diff_module(old_src, new_src)
            if is_whole:
                whole_files.update(scoped)
            elif changed_names:
                for t in scoped:
                    mod = get_parsed(t)
                    if mod is None or mod.has_dynamic or any(s.endswith("conftest") for s in mod.module_import_stars):
                        whole_files.add(t)
                    else:
                        selected_by_file[t].update(_tests_using_names(mod, changed_names))
            continue

        if rel in all_test_set:
            if not (root / rel).is_file():
                continue  # deleted test file: nothing to run
            old_src = _git_show_optional(ref, rel, root)
            new_src = (root / rel).read_text(encoding="utf-8", errors="ignore")
            if old_src is None:
                whole_files.add(rel)
                continue
            is_whole, test_qids, changed_names = _diff_module(old_src, new_src)
            if is_whole:
                whole_files.add(rel)
            elif test_qids:
                selected_by_file[rel].update(test_qids)
            if changed_names:
                changed_test_exports.append((rel, changed_names))

    if changed_test_exports:
        for t in all_tests:
            get_parsed(t)
        for src_rel, changed_names in changed_test_exports:
            w, by_f = _select_cross_file_importers(src_rel, changed_names, all_tests, root, parsed_cache)
            whole_files.update(w)
            for tf, qids in by_f.items():
                selected_by_file[tf].update(qids)

    selectors: set[str] = set(whole_files)
    for rel, qids in selected_by_file.items():
        if rel in whole_files:
            continue
        for qid in qids:
            selectors.add(f"{rel}::{qid}")
    return sorted(selectors), msg


def select_targets(
    explicit_targets: Sequence[str],
    *,
    base: str | None = None,
    root: Path = ROOT,
) -> tuple[list[str], str]:
    """Return sorted target selectors (explicit files/nodeids or changed tests vs base)."""
    if explicit_targets:
        targets = sorted({normalize_rel(t, root) for t in explicit_targets})
        missing = [t for t in targets if not (root / nodeid_file(t)).is_file()]
        if missing:
            raise FileNotFoundError(f"test target(s) not found: {', '.join(missing)}")
        return targets, "explicit targets"
    return select_changed_tests(base=base, root=root)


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
    collect_only: bool = False,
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
        if kind == "stall":
            env["FLAKY_STALL_MIN_MS"] = str(STALL_MS[0])
            env["FLAKY_STALL_MAX_MS"] = str(STALL_MS[1])
            env["FLAKY_STALL_DELAY_MIN_MS"] = str(STALL_DELAY_MS[0])
            env["FLAKY_STALL_DELAY_MAX_MS"] = str(STALL_DELAY_MS[1])
            env["FLAKY_STALL_MAX_TOTAL_S"] = str(STALL_MAX_TOTAL_S)
        env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(tmp_path)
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
        if out_file.is_file():
            data = json.loads(out_file.read_text(encoding="utf-8"))
            failed = tuple(data.get("failed", ()))
            outcomes = {str(k): str(v) for k, v in data.get("outcomes", {}).items()}
            collected_nodeids = tuple(str(x) for x in data.get("collected_nodeids", ()))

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
    )


def _tail_lines(text: str, limit: int = 30) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-limit:]) if len(lines) > limit else text


def build_plan(
    targets: Sequence[str],
    *,
    root: Path = ROOT,
    parts: int = 1,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    max_runs: int | None = None,
    base_seed: int | None = None,
    exceptions_path: Path = EXCEPTIONS_PATH,
    note: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """Expand ``targets`` via pytest collection, apply explicit exceptions, and return ``(plan, errors)``."""
    if parts < 1:
        raise ValueError(f"parts must be >= 1, got {parts}")
    if min_rounds < 1:
        raise ValueError(f"min_rounds must be >= 1, got {min_rounds}")
    total_rounds = min_rounds if max_runs is None else max_runs
    outer_seed = random.SystemRandom().randint(1, 2**31 - 1) if base_seed is None else base_seed
    exceptions = load_exceptions(exceptions_path)

    exempt: list[dict[str, str]] = []
    active_selectors: list[str] = []
    for sel in sorted(set(targets)):
        exc = match_exception(sel, exceptions)
        if exc is not None:
            exempt.append({"target": sel, "pattern": exc.pattern, "reason": exc.reason})
        else:
            active_selectors.append(sel)

    errors: list[str] = []
    expected_nodeids: list[str] = []
    suites = split_suites(active_selectors)
    for suite_name, suite_targets in suites:
        res = run_once("plain", suite_targets, suite=suite_name, seed=outer_seed, root=root, collect_only=True)
        if res.returncode == 5 or (res.returncode == 0 and not res.collected_nodeids):
            errors.append(f"nothing collected for suite {suite_name}: {', '.join(suite_targets)}")
            continue
        if res.returncode != 0:
            errors.append(f"collection failed for suite {suite_name} (exit {res.returncode}): {_tail_lines(res.output, 15)}")
            continue
        for sel in suite_targets:
            matched = [nid for nid in res.collected_nodeids if selector_matches_nodeid(sel, nid)]
            if not matched:
                errors.append(f"selector collected 0 tests: {sel}")
        for nid in res.collected_nodeids:
            exc = match_exception(nid, exceptions)
            if exc is not None:
                exempt.append({"target": nid, "pattern": exc.pattern, "reason": exc.reason})
            else:
                expected_nodeids.append(nid)

    expected_nodeids = sorted(set(expected_nodeids))
    # Active selectors that still have at least one non-exempt concrete test.
    run_selectors = sorted({s for s in active_selectors if any(selector_matches_nodeid(s, nid) for nid in expected_nodeids)})
    plan: dict[str, Any] = {
        "note": note,
        "parts": parts,
        "min_rounds": min_rounds,
        "total_rounds": total_rounds,
        "required_kinds": list(REQUIRED_KINDS),
        "seed": outer_seed,
        "selectors": run_selectors,
        "expected_nodeids": expected_nodeids,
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


def verify_reports(
    plan: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
    expected_parts: int,
) -> list[str]:
    """Verify every part succeeded and every non-exempt selected test passed required rounds and kinds."""
    errors: list[str] = list(plan.get("errors", ()))
    if expected_parts < 1:
        return [*errors, f"expected_parts must be >= 1, got {expected_parts}"]
    min_rounds = int(plan.get("min_rounds", DEFAULT_MIN_ROUNDS))
    required_kinds = list(plan.get("required_kinds", REQUIRED_KINDS))
    expected_nodeids = list(plan.get("expected_nodeids", ()))
    total_rounds = int(plan.get("total_rounds", min_rounds))

    expected_labels = {f"{i}/{expected_parts}" for i in range(1, expected_parts + 1)}
    seen_labels: set[str] = set()
    seen_rounds: dict[int, str] = {}
    passed_counts: dict[str, dict[str, int]] = {nid: defaultdict(int) for nid in expected_nodeids}
    outcome_seen: dict[str, set[str]] = {nid: set() for nid in expected_nodeids}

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
        for r_idx in rep.get("rounds", ()):
            if r_idx in seen_rounds:
                errors.append(f"round {r_idx} ran in both part {seen_rounds[r_idx]} and part {label}")
            else:
                seen_rounds[r_idx] = label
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

    missing_parts = sorted(expected_labels - seen_labels)
    if missing_parts:
        errors.append(f"missing part report(s): {', '.join(missing_parts)}")

    if not expected_nodeids:
        return errors

    missing_rounds = [i for i in range(total_rounds) if i not in seen_rounds]
    if missing_rounds:
        preview = ", ".join(str(i + 1) for i in missing_rounds[:10])
        suffix = f" (+{len(missing_rounds) - 10} more)" if len(missing_rounds) > 10 else ""
        errors.append(f"incomplete run: {len(seen_rounds)}/{total_rounds} round(s) completed; missing round(s) {preview}{suffix}")

    for nid in expected_nodeids:
        kmap = passed_counts[nid]
        total_passed = sum(kmap.values())
        missing_kinds = [k for k in required_kinds if kmap.get(k, 0) < 1]
        if total_passed < min_rounds or missing_kinds:
            states = sorted(outcome_seen[nid])
            detail = f"{total_passed}/{min_rounds} passing round(s)"
            if missing_kinds:
                detail += f"; missing kind(s): {', '.join(missing_kinds)}"
            if total_passed == 0 and states:
                detail += f"; observed outcomes: {', '.join(states)}"
            errors.append(f"test not proven steady: {nid} ({detail})")

    return errors


def run_plan_part(
    part_spec: str,
    plan: Mapping[str, Any],
    *,
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    busy_procs: int | None = None,
) -> dict[str, Any]:
    """Execute the rounds assigned to ``part_spec`` for ``plan`` and return a JSON-serializable report."""
    idx, total = pytest_parts.parse_part(part_spec)
    part_label = f"{idx}/{total}"
    total_rounds = int(plan.get("total_rounds", plan.get("min_rounds", DEFAULT_MIN_ROUNDS)))
    outer_seed = int(plan.get("seed", 0))
    selectors = list(plan.get("selectors", ()))
    expected_nodeids = list(plan.get("expected_nodeids", ()))
    expected_set = set(expected_nodeids)
    assigned = [i for i in range(total_rounds) if i % total == idx - 1]

    report: dict[str, Any] = {
        "part": part_label,
        "exitstatus": 0,
        "rounds": [],
        "passed": {nid: {} for nid in expected_nodeids},
        "outcomes": {nid: [] for nid in expected_nodeids},
        "error": "",
    }
    if plan.get("errors"):
        report["exitstatus"] = 1
        report["error"] = "; ".join(str(e) for e in plan["errors"])
        return report
    if not expected_nodeids or not assigned:
        return report

    suites = split_suites(selectors)
    all_tests = impacted.discover_tests(root)
    seconds_map = impacted.load_seconds(root)
    n_busy = default_busy_count() if busy_procs is None else busy_procs
    deadline = time.monotonic() + budget if budget > 0 else None
    outcomes_acc: dict[str, set[str]] = {nid: set() for nid in expected_nodeids}

    for run_idx in assigned:
        kind = RUN_CYCLE[run_idx % len(RUN_CYCLE)]
        if deadline is not None and time.monotonic() >= deadline:
            done = len(report["rounds"])
            msg = f"stopped on {budget:g}s budget after {done}/{len(assigned)} assigned round(s) in part {part_label}"
            print(f"flaky: FAIL ({msg})")
            report["exitstatus"] = 1
            report["error"] = msg
            break
        run_seed = outer_seed + run_idx * 97
        round_ok = True
        round_outcomes: dict[str, str] = {}

        for suite_name, suite_targets in suites:
            remaining = (deadline - time.monotonic()) if deadline is not None else None
            if remaining is not None and remaining <= 0:
                done = len(report["rounds"])
                msg = f"stopped on {budget:g}s budget after {done}/{len(assigned)} assigned round(s) in part {part_label}"
                print(f"flaky: FAIL ({msg})")
                report["exitstatus"] = 1
                report["error"] = msg
                round_ok = False
                break
            timeout = max(0.5, remaining) if remaining is not None else None
            companions: tuple[str, ...] = ()
            tz = ""
            hashseed = ""
            if kind in ("after-others", "before-others"):
                companions = choose_companions(suite_targets, suite_name, all_tests, seconds_map, run_seed)
            elif kind == "env":
                hashseed, tz = choose_env(run_seed)

            res = run_once(
                kind,
                suite_targets,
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
                done = len(report["rounds"])
                msg = (
                    f"stopped on {budget:g}s budget after {done}/{len(assigned)} assigned round(s) "
                    f"(run {run_idx + 1} {kind} timed out; outer seed={outer_seed})"
                )
                print(f"flaky: FAIL ({msg})")
                report["exitstatus"] = 1
                report["error"] = msg
                round_ok = False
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
                report["error"] = f"{header}"
                round_ok = False
                break
            print(
                f"flaky: ok run {run_idx + 1}/{total_rounds} [{suite_name}] kind={kind} seed={run_seed} ({res.duration:.2f}s)",
                flush=True,
            )
            for nid, outcome in res.outcomes.items():
                if nid in expected_set:
                    round_outcomes[nid] = outcome

        if not round_ok:
            break
        report["rounds"].append(run_idx)
        for nid, outcome in round_outcomes.items():
            outcomes_acc[nid].add(outcome)
            if outcome == "passed":
                kmap = report["passed"][nid]
                kmap[kind] = kmap.get(kind, 0) + 1

    report["outcomes"] = {nid: sorted(states) for nid, states in outcomes_acc.items()}
    return report


def run_flaky(
    targets: Sequence[str],
    *,
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    max_runs: int | None = None,
    min_rounds: int = DEFAULT_MIN_ROUNDS,
    base_seed: int | None = None,
    busy_procs: int | None = None,
    exceptions_path: Path = EXCEPTIONS_PATH,
) -> int:
    """Run ``targets`` across all flake-finding kinds and fail unless every test completes required rounds."""
    if not targets:
        print("flaky: no new or changed tests; nothing to run")
        return 0
    plan, plan_errors = build_plan(
        targets,
        root=root,
        parts=1,
        min_rounds=min_rounds,
        max_runs=max_runs,
        base_seed=base_seed,
        exceptions_path=exceptions_path,
    )
    if plan["exempt"]:
        _print_exemptions(plan["exempt"])
    if plan_errors:
        for err in plan_errors:
            print(f"flaky: FAIL: {err}")
        return 1
    if not plan["expected_nodeids"]:
        print(f"flaky: all {len(plan['exempt'])} selected test(s) are exempt; nothing to run")
        return 0

    report = run_plan_part("1/1", plan, root=root, budget=budget, busy_procs=busy_procs)
    verify_errors = verify_reports(plan, [report], 1)
    if verify_errors:
        for err in verify_errors:
            print(f"flaky: FAIL: {err}")
        return 1
    print(
        f"flaky: passed {len(report['rounds'])} round(s) covering every kind across "
        f"{len(plan['expected_nodeids'])} test(s) (outer seed={plan['seed']})"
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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def _main_subcommand(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="checks.flaky")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--base", default=None)
    p_plan.add_argument("--parts", type=int, default=DEFAULT_PARTS)
    p_plan.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS)
    p_plan.add_argument("--seed", type=int, default=None)
    p_plan.add_argument("--out", type=Path, required=True)
    p_plan.add_argument("--root", type=Path, default=ROOT)
    p_plan.add_argument("--exceptions", type=Path, default=None)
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
    p_verify.add_argument("--parts", type=int, required=True)
    p_verify.add_argument("part_files", nargs="+", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "plan":
        root = args.root.resolve()
        exc_path = args.exceptions if args.exceptions is not None else root / "checks" / "flaky_exceptions.toml"
        if args.empty:
            plan = {
                "note": "non-PR push (nightly-flaky runs the full suite on main)",
                "parts": args.parts,
                "min_rounds": args.min_rounds,
                "total_rounds": args.min_rounds,
                "required_kinds": list(REQUIRED_KINDS),
                "seed": 0,
                "selectors": [],
                "expected_nodeids": [],
                "exempt": [],
                "errors": [],
            }
            _write_json(args.out, plan)
            print(f"flaky plan: empty ({plan['note']})")
            return 0
        try:
            targets, note = select_targets(args.targets, base=args.base, root=root)
        except (FileNotFoundError, ValueError) as exc:
            print(f"flaky plan: FAIL: {exc}", file=sys.stderr)
            return 1
        plan, errors = build_plan(
            targets,
            root=root,
            parts=args.parts,
            min_rounds=args.min_rounds,
            base_seed=args.seed,
            exceptions_path=exc_path,
            note=note,
        )
        _write_json(args.out, plan)
        if plan["exempt"]:
            _print_exemptions(plan["exempt"])
        if errors:
            for err in errors:
                print(f"flaky plan: FAIL: {err}", file=sys.stderr)
            return 1
        if not plan["expected_nodeids"]:
            print(f"flaky plan: no new or changed tests ({note}); nothing to run")
        else:
            print(
                f"flaky plan: {len(plan['expected_nodeids'])} test(s) across {len(plan['selectors'])} selector(s) "
                f"({note}), min_rounds={plan['min_rounds']}, parts={args.parts}, seed={plan['seed']}"
            )
        return 0

    if args.cmd == "part":
        root = args.root.resolve()
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        report = run_plan_part(args.part, plan, root=root, budget=args.budget, busy_procs=args.busy_procs)
        _write_json(args.out, report)
        if report["exitstatus"] != 0:
            return 1
        return 0

    if args.cmd == "verify":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.part_files]
        if plan.get("exempt"):
            _print_exemptions(plan["exempt"])
        errors = verify_reports(plan, reports, args.parts)
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        if not plan.get("expected_nodeids"):
            print("ok: no new or changed non-exempt tests to repeat")
        else:
            print(
                f"ok: all {len(plan['expected_nodeids'])} selected test(s) passed "
                f">= {plan['min_rounds']} round(s) covering every kind across {args.parts} part(s)"
            )
        return 0

    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prove new and changed tests are steady under varied conditions.")
    parser.add_argument("files", nargs="*", help="Optional explicit test files or nodeids (default: new/changed since origin/main).")
    parser.add_argument("--base", default=None, help="Git ref to diff against (default: merge-base with origin/main).")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help=f"Time budget in seconds (default: {DEFAULT_BUDGET:g}).")
    parser.add_argument("--runs", type=int, default=None, help=f"Total rounds to run (default: {DEFAULT_MIN_ROUNDS}).")
    parser.add_argument("--min-rounds", type=int, default=DEFAULT_MIN_ROUNDS, help=f"Required passing rounds per test (default: {DEFAULT_MIN_ROUNDS}).")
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
    root = args.root.resolve()
    exc_path = args.exceptions if args.exceptions is not None else root / "checks" / "flaky_exceptions.toml"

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
    except (FileNotFoundError, ValueError) as exc:
        print(f"flaky: {exc}", file=sys.stderr)
        return 2

    if args.once:
        if not targets:
            print("flaky: --once needs at least one test file or nodeid", file=sys.stderr)
            return 2
        companions = tuple(c for c in args.companions.split(",") if c)
        seed = 0 if args.seed is None else args.seed
        suites = split_suites(targets)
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

    if not targets:
        print(f"flaky: no new or changed tests ({note}); nothing to run")
        return 0
    total_rounds = args.min_rounds if args.runs is None else args.runs
    print(f"flaky: {len(targets)} selector(s) ({note}), budget={args.budget:g}s, min_rounds={args.min_rounds}, runs={total_rounds}")
    return run_flaky(
        targets,
        root=root,
        budget=args.budget,
        max_runs=args.runs,
        min_rounds=args.min_rounds,
        base_seed=args.seed,
        busy_procs=args.busy_procs,
        exceptions_path=exc_path,
    )


if __name__ == "__main__":
    sys.exit(main())
