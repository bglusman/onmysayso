"""Select and run only the tests clearly impacted by a change (a help before a push, never the gate).

    python3 -m checks.impacted [--base REF] [--budget SECONDS] [--jobs N] [--dry-run]

Uses AST import analysis (direct and transitive), non-Python file/folder references, ``conftest.py`` scope,
and ``checks.lib_graph`` for package ``pyproject.toml`` changes. Orders impacted tests by nearness (and then
estimated seconds from ``checks/pytest_timings.json``) and stops at ``--budget`` (default 180 s), printing plainly
how many files were left to GitHub.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from checks import lib_graph, pytest_parts

ROOT = lib_graph.ROOT
SECONDS_FILE = "checks/pytest_timings.json"
DEFAULT_BUDGET = 180.0
DEFAULT_SECONDS = 1.0
MAX_JOBS = 4
SKIP_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".data", ".pytest_cache", ".ruff_cache"}
GENERIC_DIR_NAMES = {"src", "tests", "test", "docs", "apps", "libs", "checks", "evals", "core-py", "scripts"}
SKIP_NON_PY_EXTS = {".pyc", ".pyo", ".so", ".dylib", ".dll", ".o", ".a", ".class"}


@dataclass(frozen=True)
class FileFacts:
    strings: frozenset[str]
    div_paths: frozenset[str]
    with_names: frozenset[str]


@dataclass(frozen=True)
class Plan:
    base: str
    base_note: str
    changed: tuple[str, ...]
    all_tests: tuple[str, ...]
    impacted: tuple[tuple[str, int, float], ...]
    selected: tuple[str, ...]
    deferred: tuple[str, ...]
    budget: float
    estimated_seconds: float
    unknown_timing_count: int
    reasons: dict[str, str]


def load_seconds(root: Path = ROOT) -> dict[str, float]:
    path = root / SECONDS_FILE
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in raw.items()}


def _is_test_name(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _iter_py_files(root: Path) -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for fn in filenames:
            if fn.endswith(".py"):
                out.append((rel_dir / fn).as_posix() if rel_dir != Path(".") else fn)
    return sorted(out)


def collected_roots(root: Path = ROOT) -> list[str]:
    pyproject = root / "pyproject.toml"
    roots: list[str] = ["tests", "libs", "apps", "core-py/tests"]
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        tp = data.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("testpaths")
        if isinstance(tp, list):
            roots = [str(p) for p in tp]
            if "core-py/tests" not in roots:
                roots.append("core-py/tests")
    return roots


def discover_tests(root: Path = ROOT) -> list[str]:
    found: set[str] = set()
    for base in collected_roots(root):
        p = root / base
        if not p.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            rel_dir = Path(dirpath).relative_to(root)
            for fn in filenames:
                if _is_test_name(fn):
                    found.add((rel_dir / fn).as_posix())
    return sorted(found)


def _pkg_root(rel: str) -> str:
    parts = PurePosixPath(rel).parts
    if len(parts) >= 2 and parts[0] in ("libs", "apps", "evals"):
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else ""


def _module_name(rel: str) -> str | None:
    p = PurePosixPath(rel)
    if p.suffix != ".py":
        return None
    parts = list(p.parts)
    if not parts:
        return None
    if len(parts) >= 4 and parts[0] in ("libs", "apps") and parts[2] == "src":
        mod_parts = parts[3:]
    elif parts[0] == "core-py" and len(parts) >= 2 and parts[1] != "tests":
        mod_parts = parts[1:]
    elif parts[0] in ("checks", "evals", "tests"):
        mod_parts = parts
    else:
        return None
    if mod_parts[-1] == "__init__.py":
        mod_parts = mod_parts[:-1]
    else:
        mod_parts[-1] = mod_parts[-1][:-3]
    return ".".join(mod_parts) if mod_parts else None


def _norm_path_str(value: str) -> str:
    s = value.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.strip("/")


def _div_segments(node: ast.AST) -> list[str | None]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _div_segments(node.left) + _div_segments(node.right)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return [None]


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    ids.add(id(body[0].value))
    return ids


def _extract_facts(tree: ast.AST) -> FileFacts:
    doc_ids = _docstring_ids(tree)
    strings: set[str] = set()
    div_paths: set[str] = set()
    with_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            norm = _norm_path_str(node.value)
            if norm:
                strings.add(norm)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            segs = _div_segments(node)
            run: list[str] = []
            for seg in [*segs, None]:
                if seg is not None:
                    norm = _norm_path_str(seg)
                    if norm:
                        run.append(norm)
                else:
                    if len(run) >= 2:
                        div_paths.add("/".join(run))
                    run = []
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "with_name" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    norm = _norm_path_str(arg0.value)
                    if norm:
                        with_names.add(norm)
            elif node.func.attr == "joinpath" and node.args:
                run = []
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        norm = _norm_path_str(arg.value)
                        if norm:
                            run.append(norm)
                if len(run) >= 2:
                    div_paths.add("/".join(run))

    return FileFacts(
        strings=frozenset(strings | div_paths),
        div_paths=frozenset(div_paths),
        with_names=frozenset(with_names),
    )


def _resolve_candidate(base: Path, root: Path, all_py_set: set[str]) -> str | None:
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        try:
            rel = cand.relative_to(root).as_posix()
        except ValueError:
            continue
        if rel in all_py_set:
            return rel
    return None


def _resolve_imports(
    rel: str, tree: ast.AST, root: Path, mod_to_files: dict[str, set[str]], all_py_set: set[str]
) -> set[str]:
    deps: set[str] = set()
    file_path = root / rel
    parts = PurePosixPath(rel).parts
    in_tests = "tests" in parts

    def add_dotted(name: str) -> None:
        if name in mod_to_files:
            deps.update(mod_to_files[name])

    def add_sibling(mod: str) -> None:
        mod_rel = Path(*mod.split("."))
        # Walk up to enclosing tests/ directory so sibling helpers (e.g. call_rig, test_agent) resolve.
        cur = file_path.parent
        while True:
            hit = _resolve_candidate(cur / mod_rel, root, all_py_set)
            if hit is not None:
                deps.add(hit)
                return
            if not in_tests or cur.name == "tests" or cur == root:
                return
            cur = cur.parent

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add_dotted(alias.name)
                if in_tests:
                    add_sibling(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = file_path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                if node.module:
                    target = base / Path(*node.module.split("."))
                    if (hit := _resolve_candidate(target, root, all_py_set)) is not None:
                        deps.add(hit)
                    for alias in node.names:
                        if alias.name != "*":
                            if (hit := _resolve_candidate(target / alias.name, root, all_py_set)) is not None:
                                deps.add(hit)
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            if (hit := _resolve_candidate(base / alias.name, root, all_py_set)) is not None:
                                deps.add(hit)
            elif node.module:
                add_dotted(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        add_dotted(f"{node.module}.{alias.name}")
                if in_tests and not mod_to_files.get(node.module):
                    add_sibling(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            add_sibling(f"{node.module}.{alias.name}")
    deps.discard(rel)
    return deps


def _parent_init(rel: str, all_py_set: set[str]) -> str | None:
    p = PurePosixPath(rel)
    parent = p.parent
    if parent == PurePosixPath("."):
        return None
    init_rel = (parent / "__init__.py").as_posix()
    return init_rel if init_rel in all_py_set and init_rel != rel else None


def _matches_non_py(changed_rel: str, py_rel: str, facts: FileFacts) -> bool:
    p = PurePosixPath(changed_rel)
    parts = p.parts
    name = p.name
    parent = p.parent.as_posix()
    parent_parts = p.parent.parts if parent != "." else ()

    # 1. Full relative file path match (exact, suffix, or contained when it has a directory).
    match_parent = parent != "." and ("/" in parent or parent not in GENERIC_DIR_NAMES)
    for s in facts.strings:
        if s == changed_rel or s.endswith("/" + changed_rel):
            return True
        if "/" in changed_rel and changed_rel in s:
            return True
        # 2. Full relative folder path match (skip bare generic top-level dirs like "docs" or "tests").
        if match_parent and (s == parent or s.endswith("/" + parent)):
            return True

    same_pkg = _pkg_root(py_rel) == _pkg_root(changed_rel)
    same_dir = PurePosixPath(py_rel).parent == p.parent

    # 3. Multi-segment suffix match within the same package root (e.g. "src/household_admin/static").
    if same_pkg:
        for i in range(1, len(parts) - 1):
            suffix = "/".join(parts[i:])
            if any(s == suffix or s.endswith("/" + suffix) for s in facts.strings):
                return True
        for i in range(1, len(parent_parts) - 1):
            suffix = "/".join(parent_parts[i:])
            if any(s == suffix or s.endswith("/" + suffix) for s in facts.strings):
                return True

    # 4. Bare filename or folder name match within the same package/folder.
    if same_dir or same_pkg:
        if name in facts.strings:
            return True
        if parent != "." and p.parent.name not in GENERIC_DIR_NAMES and len(p.parent.name) >= 3:
            folder_name = p.parent.name
            if folder_name in facts.with_names:
                return True
            if any(folder_name in dp.split("/") for dp in facts.div_paths):
                return True

    return False


def _pyproject_dependents(changed_rel: str, root: Path, all_tests: list[str]) -> set[str]:
    parts = PurePosixPath(changed_rel).parts
    if len(parts) != 3 or parts[2] != "pyproject.toml" or parts[0] not in ("libs", "apps"):
        return set()
    target = parts[1]
    try:
        libs = lib_graph.declared(root)
        apps = lib_graph.declared_apps(root)
    except (FileNotFoundError, ValueError, KeyError, tomllib.TOMLDecodeError):
        return set()
    combined = {**libs, **apps}
    if target not in combined:
        return set()
    affected_pkgs = {name for name in combined if target in lib_graph.closure(name, combined)}
    prefixes = tuple(
        f"libs/{n}/" if n in libs else f"apps/{n}/"
        for n in affected_pkgs
    )
    return {t for t in all_tests if t.startswith(prefixes)}


def resolve_base(base: str | None, root: Path = ROOT) -> tuple[str, str]:
    if base:
        return base, ""
    run = subprocess.run(
        ["git", "merge-base", "HEAD", "origin/main"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode == 0 and run.stdout.strip():
        return run.stdout.strip(), ""
    return "HEAD", "origin/main not found; comparing against HEAD and uncommitted files"


def changed_files(base: str, root: Path = ROOT) -> list[str]:
    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--name-only", "-z", base],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", "surrogateescape").split("\0")
    untracked = subprocess.run(
        ["git", "ls-files", "-z", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", "surrogateescape").split("\0")
    return sorted({p.replace("\\", "/") for p in (*diff, *untracked) if p})


def plan(
    changed: list[str],
    root: Path = ROOT,
    budget: float = DEFAULT_BUDGET,
    base: str = "HEAD",
    base_note: str = "",
    seconds_map: dict[str, float] | None = None,
) -> Plan:
    all_tests = discover_tests(root)
    all_test_set = set(all_tests)
    timings = load_seconds(root) if seconds_map is None else seconds_map

    if not changed:
        return Plan(
            base=base,
            base_note=base_note,
            changed=(),
            all_tests=tuple(all_tests),
            impacted=(),
            selected=(),
            deferred=(),
            budget=budget,
            estimated_seconds=0.0,
            unknown_timing_count=0,
            reasons={},
        )

    all_py = _iter_py_files(root)
    all_py_set = set(all_py)
    mod_to_files: dict[str, set[str]] = defaultdict(set)
    for rel in all_py:
        if mod := _module_name(rel):
            mod_to_files[mod].add(rel)

    facts: dict[str, FileFacts] = {}
    rev_deps: dict[str, set[str]] = defaultdict(set)

    for rel in all_py:
        src = (root / rel).read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            facts[rel] = FileFacts(frozenset(), frozenset(), frozenset())
            continue
        facts[rel] = _extract_facts(tree)
        for dep in _resolve_imports(rel, tree, root, mod_to_files, all_py_set):
            rev_deps[dep].add(rel)
        if init_rel := _parent_init(rel, all_py_set):
            rev_deps[init_rel].add(rel)

    # Seed BFS distances for files directly impacted by the change.
    dist: dict[str, int] = {}
    reasons: dict[str, str] = {}
    queue: deque[str] = deque()

    def seed(path: str, distance: int, reason: str) -> None:
        if path not in dist or distance < dist[path]:
            dist[path] = distance
            reasons[path] = reason
            queue.append(path)

    for rel in changed:
        p = PurePosixPath(rel)
        if p.name == "conftest.py":
            folder = p.parent
            for t in all_tests:
                tp = PurePosixPath(t)
                if folder == PurePosixPath(".") or tp.is_relative_to(folder):
                    seed(t, 1, f"below {rel}")
            continue
        if rel in all_test_set:
            seed(rel, 0, "changed test")
            continue
        if rel.endswith(".py"):
            seed(rel, 0, f"changed {rel}")
            continue
        # Non-Python file: match string/path/folder references and lib/app pyproject.toml closure.
        if p.name == "pyproject.toml":
            for t in _pyproject_dependents(rel, root, all_tests):
                seed(t, 1, f"package {rel}")
        if p.suffix.lower() not in SKIP_NON_PY_EXTS:
            for py_rel in all_py:
                if _matches_non_py(rel, py_rel, facts[py_rel]):
                    seed(py_rel, 1 if py_rel in all_test_set else 0, f"refs {rel}")

    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if PurePosixPath(cur).name == "conftest.py":
            folder = PurePosixPath(cur).parent
            for t in all_tests:
                if folder == PurePosixPath(".") or PurePosixPath(t).is_relative_to(folder):
                    if t not in dist or cur_d + 1 < dist[t]:
                        dist[t] = cur_d + 1
                        reasons[t] = f"below {cur}"
                        queue.append(t)
        for nxt in rev_deps.get(cur, ()):
            nxt_d = cur_d + 1
            if nxt not in dist or nxt_d < dist[nxt]:
                dist[nxt] = nxt_d
                reasons[nxt] = f"imports {cur}" if cur_d == 0 else f"via {cur}"
                queue.append(nxt)

    impacted_rows = sorted(
        ((t, dist[t], timings.get(t, DEFAULT_SECONDS)) for t in all_test_set if t in dist),
        key=lambda row: (row[1], row[2], row[0]),
    )

    selected: list[str] = []
    deferred: list[str] = []
    spent = 0.0
    stopped = False
    for path, _d, sec in impacted_rows:
        if not stopped and spent + sec <= budget:
            selected.append(path)
            spent += sec
        else:
            stopped = True
            deferred.append(path)

    unknown = sum(1 for p in selected if p not in timings)
    return Plan(
        base=base,
        base_note=base_note,
        changed=tuple(changed),
        all_tests=tuple(all_tests),
        impacted=tuple(impacted_rows),
        selected=tuple(selected),
        deferred=tuple(deferred),
        budget=budget,
        estimated_seconds=round(spent, 3),
        unknown_timing_count=unknown,
        reasons={p: reasons[p] for p, _, _ in impacted_rows},
    )


def _partition(files: list[str], seconds_map: dict[str, float], jobs: int) -> list[list[str]]:
    """At most ``jobs`` balanced lists of files, but one more where it takes that to keep the core's tests in a process of their own:
    the full gate runs them so too, and together some of them fail that are fine."""
    def seconds(group: list[str]) -> float:
        return sum(seconds_map.get(f, DEFAULT_SECONDS) for f in group)

    core = [f for f in files if f.startswith("core-py/")]
    groups = [g for g in ([f for f in files if f not in core], core) if g]
    out: list[list[str]] = []
    for group in groups:
        share = 1 if len(groups) > 1 and jobs <= len(groups) else round(jobs * seconds(group) / max(seconds(files), 1e-9))
        count = max(1, min(share, len(group), jobs - (len(groups) - 1) if jobs > 1 else 1))
        buckets: list[tuple[float, list[str]]] = [(0.0, []) for _ in range(count)]
        for f in sorted(group, key=lambda p: (-seconds_map.get(p, DEFAULT_SECONDS), p)):
            idx = min(range(count), key=lambda i: buckets[i][0])
            load, items = buckets[idx]
            items.append(f)
            buckets[idx] = (load + seconds_map.get(f, DEFAULT_SECONDS), items)
        out += [sorted(items) for _, items in buckets if items]  # in the order of the full gate
    return out


def _run_chunk(
    chunk: list[str], root: Path, basetemp: Path, cachedir: Path, *, serial: bool = False
) -> tuple[int, str]:
    cmd = [
        sys.executable, "-m", "pytest", "-q",
        *(["-n", "0"] if serial else []),
        f"--basetemp={basetemp}",
        "-o", f"cache_dir={cachedir}",
        *chunk,
    ]
    run = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
    output = (run.stdout + ("\n" + run.stderr if run.stderr else "")).strip()
    return run.returncode, output


def _find_serial_files(files: list[str], root: Path) -> set[str]:
    """Collect each core/non-core group to find files containing ``@pytest.mark.serial`` tests.

    If collection fails for a group, mark the whole group serial so it runs alone and surfaces the error.
    """
    core = [f for f in files if f.startswith("core-py/")]
    non_core = [f for f in files if not f.startswith("core-py/")]
    serial: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="impacted-collect-") as tmp:
        for idx, group in enumerate((non_core, core)):
            if not group:
                continue
            out = Path(tmp) / f"collect-{idx}.json"
            rc, data = pytest_parts.collect_counts(out, group, root=root)
            if rc != 0:
                serial.update(group)
                continue
            serial.update(data.get("serial_files", ()))
    return serial


def run_pytest(selected: tuple[str, ...], root: Path = ROOT, seconds_map: dict[str, float] | None = None,
               jobs: int | None = None) -> int:
    if not selected:
        return 0
    timings = load_seconds(root) if seconds_map is None else seconds_map
    est = sum(timings.get(f, DEFAULT_SECONDS) for f in selected)
    if jobs is None:
        jobs = min(MAX_JOBS, max(1, os.cpu_count() or 1)) if len(selected) > 1 and est >= 5.0 else 1
    serial_set = _find_serial_files(list(selected), root) if jobs > 1 and len(selected) > 1 else set()
    parallel_files = [f for f in selected if f not in serial_set]
    serial_files = [f for f in selected if f in serial_set]
    par_chunks = _partition(parallel_files, timings, jobs) if parallel_files else []
    ser_groups = [
        g
        for g in (
            [f for f in serial_files if not f.startswith("core-py/")],
            [f for f in serial_files if f.startswith("core-py/")],
        )
        if g
    ]
    rc = 0
    with tempfile.TemporaryDirectory(prefix="impacted-pytest-") as tmp:
        tmp_path = Path(tmp)
        if len(par_chunks) == 1:
            code, out = _run_chunk(par_chunks[0], root, tmp_path / "b0", tmp_path / "c0")
            if out:
                print(out)
            if code != 0:
                rc = code
        elif len(par_chunks) > 1:
            with ThreadPoolExecutor(max_workers=len(par_chunks)) as pool:
                futs = [
                    pool.submit(_run_chunk, chunk, root, tmp_path / f"b{i}", tmp_path / f"c{i}")
                    for i, chunk in enumerate(par_chunks)
                ]
                for i, fut in enumerate(futs, 1):
                    code, out = fut.result()
                    print(f"-- worker {i}/{len(par_chunks)} (exit {code}, {len(par_chunks[i - 1])} files)")
                    if out:
                        print(out)
                    if code != 0 and rc == 0:
                        rc = code
        for j, group in enumerate(ser_groups):
            print(f"-- serial pass {j + 1}/{len(ser_groups)} ({len(group)} files)")
            code, out = _run_chunk(group, root, tmp_path / f"sb{j}", tmp_path / f"sc{j}", serial=True)
            if out:
                print(out)
            if code != 0 and rc == 0:
                rc = code
    return rc


def _format_summary(p: Plan, ran: bool) -> str:
    unimpacted = len(p.all_tests) - len(p.impacted)
    left = len(p.deferred) + unimpacted
    lines: list[str] = []
    if p.base_note:
        lines.append(f"note: {p.base_note}")
    base_label = p.base[:12] if len(p.base) == 40 and all(c in "0123456789abcdef" for c in p.base) else p.base
    lines.append(
        f"impacted: {len(p.changed)} changed file(s) vs {base_label}; "
        f"{len(p.selected)}/{len(p.impacted)} impacted test file(s) "
        f"({'ran' if ran else 'selected'}) (~{p.estimated_seconds:.1f}s / {p.budget:.0f}s budget)"
    )
    if p.unknown_timing_count:
        lines.append(f"note: {p.unknown_timing_count} selected file(s) had no entry in {SECONDS_FILE}; estimated {DEFAULT_SECONDS:.1f}s each")
    if p.deferred:
        lines.append(f"left to GitHub (over budget): {len(p.deferred)} impacted test file(s)")
        for path in p.deferred[:10]:
            lines.append(f"  deferred: {path} ({p.reasons.get(path, '')})")
        if len(p.deferred) > 10:
            lines.append(f"  ... and {len(p.deferred) - 10} more deferred")
    lines.append(f"left to GitHub: {left} of {len(p.all_tests)} test file(s) not run here (partial check, not full gate)")
    return "\n".join(lines)


def _resolve_jobs(jobs: str | int | None) -> int | None:
    if jobs is not None:
        parsed = pytest_parts.parse_jobs(str(jobs))
        return parsed if isinstance(parsed, int) else None
    raw = os.environ.get("ONMYSAYSO_PYTEST_JOBS")
    if not raw or raw == "auto":
        return None
    parsed = pytest_parts.parse_jobs(raw)
    return parsed if isinstance(parsed, int) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run only tests impacted by a change (not the full gate).")
    parser.add_argument("--base", default=None, help="Git ref to diff against (default: merge-base with origin/main).")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help=f"Time budget in seconds (default: {DEFAULT_BUDGET:g}).")
    parser.add_argument("--jobs", default=None, help="Number of parallel pytest processes: auto or positive integer (or ONMYSAYSO_PYTEST_JOBS).")
    parser.add_argument("--dry-run", action="store_true", help="Print selected and deferred test files without running pytest.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    args = parser.parse_args(argv)
    if args.budget < 0:
        parser.error("--budget must be >= 0")
    try:
        jobs = _resolve_jobs(args.jobs)
    except ValueError as exc:
        parser.error(str(exc))

    root = args.root.resolve()
    base, base_note = resolve_base(args.base, root)
    changed = changed_files(base, root)
    seconds_map = load_seconds(root)
    p = plan(changed, root=root, budget=args.budget, base=base, base_note=base_note, seconds_map=seconds_map)

    if args.dry_run:
        for path in p.selected:
            print(f"RUN   {path} ({p.reasons.get(path, '')})")
        for path in p.deferred:
            print(f"DEFER {path} ({p.reasons.get(path, '')})")
        print(_format_summary(p, ran=False))
        return 0

    rc = run_pytest(p.selected, root=root, seconds_map=seconds_map, jobs=jobs)
    print(_format_summary(p, ran=True))
    if rc != 0:
        print("impacted: FAIL")
        return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
