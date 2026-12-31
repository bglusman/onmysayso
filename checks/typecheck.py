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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What must be checked, apart from the config that says what is checked. Tests are not typed.
SCOPE = ("core-py", "apps/livekit-agent/src", "apps/local-satellite/src", "apps/esphome-satellite/src", "apps/household-admin/src", "apps/mlx-stt-server/src", "libs/*/src", "evals/scorecard", "evals/voice_bench", "evals/simhouse")
NOT_CHECKED = ("core-py/tests",)
# Fewer files than this means the scope itself went missing (157 when the gate was added).
FLOOR = 150


def scope_files(root: Path) -> list[Path]:
    skipped = [root / p for p in NOT_CHECKED]
    return [f for pattern in SCOPE for d in root.glob(pattern) for f in d.rglob("*.py")
            if not any(f.is_relative_to(s) for s in skipped)]


def problems(root: Path = ROOT, floor: int = FLOOR) -> list[str]:
    """Why the type gate fails on ``root``; empty when it passes."""
    config = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["pyright"]
    out = [f"strict entry {p} is not a file" for p in config.get("strict", []) if not (root / p).is_file()]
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
    expected = len(scope_files(root))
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
