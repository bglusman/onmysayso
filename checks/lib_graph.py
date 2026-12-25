"""The lib dependency graph: documented (docs/STRUCTURE.md table), declared (libs/*/pyproject.toml) and the
dependency closure a standalone checkout of one lib needs.

    python3 -m checks.lib_graph dirs NAME              # dirs to sparse-check-out for libs/NAME (it + its deps)
    python3 -m checks.lib_graph affected NAME A..B     # exit 0 if A..B touches libs/NAME, a dep, or the gate
    python3 -m checks.lib_graph names                  # every lib dir name, one per line
    python3 -m checks.lib_graph matrix [A..B]          # JSON list of libs to test (all without a range)
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "onmysayso-"
# Files outside libs/ whose change re-runs every standalone lib job (the gate itself and the workspace root).
GATE = ("scripts/check", "scripts/uv-pin-check", "scripts/uv-pin.env", "checks/privacy_scan.py", "checks/privacy_allowlist.toml", "checks/lib_graph.py", "pyproject.toml", "uv.lock", ".github/workflows/ci.yml")
ROW = re.compile(r"^\|\s*`(onmysayso-[a-z]+)`[^|]*\|\s*([^|]*)\|")
APP_ROW = re.compile(r"^\|\s*app\s+`([a-z-]+)`[^|]*\|\s*([^|]*)\|")


def declared(root: Path = ROOT) -> dict[str, set[str]]:
    """lib dir name -> internal deps from [project].dependencies (each must also be a workspace source)."""
    out = {}
    for py in sorted((root / "libs").glob("*/pyproject.toml")):
        data = tomllib.loads(py.read_text())
        deps = {re.split(r"[\s<>=!~\[;]", d, maxsplit=1)[0] for d in data["project"].get("dependencies", [])}
        internal = {d for d in deps if d.startswith(PREFIX)}
        sources = data.get("tool", {}).get("uv", {}).get("sources", {})
        missing = [d for d in internal if sources.get(d) != {"workspace": True}]
        if missing:
            raise ValueError(f"{py}: {missing} need `{{ workspace = true }}` in [tool.uv.sources]")
        out[py.parent.name] = internal
    return out


def documented(root: Path = ROOT) -> dict[str, set[str]]:
    """lib -> deps from the table in docs/STRUCTURE.md (short names: `router` means onmysayso-router)."""
    out = {}
    for line in (root / "docs" / "STRUCTURE.md").read_text().splitlines():
        if m := ROW.match(line):
            cell = m.group(2).strip()
            out[m.group(1)] = set() if cell in ("-", "") else {PREFIX + d.strip() for d in cell.split(",")}
    return out


def _internal(data: dict, py: Path, apps: set[str]) -> set[str]:
    deps = {re.split(r"[\s<>=!~\[;]", d, maxsplit=1)[0] for d in data["project"].get("dependencies", [])}
    internal = {d for d in deps if d.startswith(PREFIX) or d in apps}
    sources = data.get("tool", {}).get("uv", {}).get("sources", {})
    missing = [d for d in internal if sources.get(d) != {"workspace": True}]
    if missing:
        raise ValueError(f"{py}: {missing} need `{{ workspace = true }}` in [tool.uv.sources]")
    return internal


def declared_apps(root: Path = ROOT) -> dict[str, set[str]]:
    """app dir name -> internal deps (libs and other apps) from [project].dependencies of apps/*/pyproject.toml."""
    pys = sorted((root / "apps").glob("*/pyproject.toml"))
    apps = {py.parent.name for py in pys}
    return {py.parent.name: _internal(tomllib.loads(py.read_text()), py, apps) for py in pys}


def documented_apps(root: Path = ROOT) -> dict[str, set[str]]:
    """app -> deps from the `app` rows of docs/STRUCTURE.md. A short name is a lib (`voice` = onmysayso-voice) or an
    app; `none` is no deps and `all libs except X, Y` is every documented lib but those."""
    libs = documented(root)
    out = {}
    for line in (root / "docs" / "STRUCTURE.md").read_text().splitlines():
        if not (m := APP_ROW.match(line)):
            continue
        cell = m.group(2).strip()
        if cell in ("-", "", "none"):
            out[m.group(1)] = set()
        elif cell.startswith("all libs except"):
            skip = {PREFIX + d.strip() for d in cell.removeprefix("all libs except").split(",")}
            out[m.group(1)] = set(libs) - skip
        else:
            out[m.group(1)] = {PREFIX + d if PREFIX + d in libs else d for d in (x.strip() for x in cell.split(","))}
    return out


def closure(name: str, graph: dict[str, set[str]]) -> list[str]:
    seen, todo = [], [name]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.append(n)
            todo += sorted(graph[n])
    return seen


def cycle(graph: dict[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}

    def visit(n: str, path: list[str]) -> list[str] | None:
        state[n] = 1
        for d in sorted(graph.get(n, ())):
            if state.get(d) == 1:
                return path + [n, d]
            if d not in state and (c := visit(d, path + [n])):
                return c
        state[n] = 2
        return None

    for n in sorted(graph):
        if n not in state and (c := visit(n, [])):
            return c
    return None


def affected(name: str, changed: list[str], graph: dict[str, set[str]]) -> bool:
    dirs = tuple(f"libs/{d}/" for d in closure(name, graph))
    return any(p.startswith(dirs) or p in GATE for p in changed)


def main(argv: list[str]) -> int:
    graph = declared()
    if argv[:1] == ["names"]:
        print("\n".join(graph))
        return 0
    if argv[:1] == ["matrix"] and len(argv) in (1, 2):
        import json
        if len(argv) == 1:
            print(json.dumps(sorted(graph)))
            return 0
        changed = subprocess.run(["git", "diff", "--no-ext-diff", "--name-only", argv[1]], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.split()
        print(json.dumps(sorted(n for n in graph if affected(n, changed, graph))))
        return 0
    if argv[:1] == ["dirs"] and len(argv) == 2:
        print(" ".join(f"libs/{d}" for d in closure(argv[1], graph)))
        return 0
    if argv[:1] == ["affected"] and len(argv) == 3:
        changed = subprocess.run(["git", "diff", "--no-ext-diff", "--name-only", argv[2]], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.split()
        return 0 if affected(argv[1], changed, graph) else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
