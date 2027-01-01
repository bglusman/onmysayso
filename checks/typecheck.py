"""The type gate: pyright over the shipped Python (``[tool.pyright]`` in pyproject.toml).

    python -m checks.typecheck          # from the workspace root, in the synced environment

Pyright exits 0 when its ``include`` matches nothing (a ``libs/*/src`` glob does that), so this
counts the files that must be checked itself and fails when pyright analysed fewer. It also fails when a ``strict``
entry names no file, which pyright ignores. Pyright and Node both come from the wheels pinned in uv.lock: nothing
is downloaded at run time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
# Directories excluded from type checking, each with a reason. Every other *.py file in the repository is in scope.
NOT_CHECKED: dict[str, str] = {
    "tests": "repository test suite",
    "core-py/tests": "core tests",
    "apps/*/tests": "app tests",
    "libs/*/tests": "library tests",
}
IGNORED_DIRS = frozenset({".claude", ".git", ".venv", ".data", ".pytest_cache", ".ruff_cache", "__pycache__", "node_modules", "build", "dist"})
# Fewer files than this means the scope itself went missing (433 when all non-test code entered the gate).
FLOOR = 400


def _is_ignored_dir(name: str) -> bool:
    return name in IGNORED_DIRS or name.endswith(".egg-info")


def _is_not_checked(rel: PurePosixPath, not_checked: dict[str, str]) -> bool:
    for pattern in not_checked:
        if any(rel == PurePosixPath(p) or rel.is_relative_to(p) for p in _expand_pattern(rel, pattern)):
            return True
    return False


def _expand_pattern(rel: PurePosixPath, pattern: str) -> list[str]:
    pat_parts = PurePosixPath(pattern).parts
    if "*" not in pattern:
        return [pattern]
    if len(rel.parts) < len(pat_parts):
        return []
    for rp, pp in zip(rel.parts, pat_parts, strict=False):
        if pp != "*" and rp != pp:
            return []
    return [PurePosixPath(*rel.parts[:len(pat_parts)]).as_posix()]


def scope_files(root: Path, not_checked: dict[str, str] = NOT_CHECKED) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        rel_dir = Path(dirpath).relative_to(root)
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            rel = PurePosixPath((rel_dir / name).as_posix())
            if not _is_not_checked(rel, not_checked):
                found.append(root / rel)
    return found


def uncovered_files(root: Path, include: list[str], not_checked: dict[str, str] = NOT_CHECKED) -> list[str]:
    """In-scope files not covered by any ``[tool.pyright] include`` entry."""
    entries = [root / p for p in include]
    missing: list[str] = []
    for f in scope_files(root, not_checked):
        if not any(f == e or f.is_relative_to(e) for e in entries):
            missing.append(f.relative_to(root).as_posix())
    return missing


def problems(root: Path = ROOT, floor: int = FLOOR, not_checked: dict[str, str] = NOT_CHECKED) -> list[str]:
    """Why the type gate fails on ``root``; empty when it passes."""
    config = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["pyright"]
    out = [f"strict entry {p} is not a file" for p in config.get("strict", []) if not (root / p).is_file()]
    for pattern, reason in not_checked.items():
        if not isinstance(reason, str) or not reason.strip():
            out.append(f"NOT_CHECKED entry {pattern} has no reason")
    include = config.get("include", [])
    missing = uncovered_files(root, include, not_checked)
    if missing:
        sample = ", ".join(missing[:5])
        more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        out.append(f"in-scope files not in [tool.pyright] include: {sample}{more}")
    # A user's environment must not swap the pinned checker or Node, or make the wrapper ask the network for news.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYRIGHT_PYTHON_")}
    env["PYRIGHT_PYTHON_IGNORE_WARNINGS"] = "1"
    run = subprocess.run([sys.executable, "-m", "pyright", "--project", str(root), "--pythonpath", sys.executable,
                          "--outputjson"], cwd=root, env=env, capture_output=True, text=True, check=False)
    try:
        report = json.loads(run.stdout)
        analysed, diagnostics = report["summary"]["filesAnalyzed"], report["generalDiagnostics"]
    except (ValueError, KeyError) as e:
        return [*out, f"pyright gave no report (exit {run.returncode}, {type(e).__name__}): {run.stderr.strip()[-2000:]}"]
    for d in diagnostics:
        if d["severity"] == "error":
            path = Path(d["file"])
            name = path.relative_to(root.resolve()) if path.is_relative_to(root.resolve()) else path
            out.append(f"{name}:{d['range']['start']['line'] + 1}: {d['message']} [{d.get('rule', 'pyright')}]")
    expected = len(scope_files(root, not_checked))
    if analysed < expected or expected < floor:
        out.append(f"pyright analysed {analysed} files; {expected} are in scope and at least {floor} are expected")
    if run.returncode != 0 and not out:
        out.append(f"pyright exited {run.returncode}: {run.stderr.strip()[-2000:]}")
    return out


def main() -> int:
    found = problems()
    for line in found:
        print(line)
    if not found:
        print(f"pyright: 0 errors, {len(scope_files(ROOT))} files in scope")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
