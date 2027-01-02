"""Which of the changed lines of Python do the tests run? A report, never a gate.

    python3 -m checks.changed_coverage --base REF [--budget SECONDS] [--jobs N]

Runs the tests the change touches (checks/impacted.py) under coverage.py, subprocesses included, and writes a table to
standard output and, in GitHub Actions, to the job's summary. Exit 0 whatever the numbers and whether or not those tests
pass (the summary says so); not 0 only when the report itself could not be made. Needs coverage
(checks/coverage-requirements.txt): ``./scripts/check --part coverage`` installs it.

A line counts when a statement starts on it. Only the impacted tests run, so a line reached by a test the selection
does not see is listed as not run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from checks import lib_graph

ROOT = lib_graph.ROOT
# Seconds of tests, summed over files, not of waiting: the whole suite fits.
DEFAULT_BUDGET = 3600.0
_HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")


def is_product_file(name: str) -> bool:
    """Python that is not itself a test or a test's helper."""
    path = PurePosixPath(name)
    return (path.suffix == ".py" and "tests" not in path.parts and not path.name.startswith("test_")
            and not path.name.endswith("_test.py") and path.name != "conftest.py")


def added_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers per file, from a unified diff with no context lines."""
    out: dict[str, set[int]] = {}
    current: str | None = None
    in_header = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            current, in_header = None, True
        elif in_header and line.startswith("+++ "):
            target = line[4:].rstrip("\t")
            current = target[2:] if target.startswith("b/") else None  # /dev/null: the file is gone
        elif match := _HUNK.match(line):
            in_header = False
            count = int(match[2] if match[2] is not None else 1)
            if current is not None and count:
                out.setdefault(current, set()).update(range(int(match[1]), int(match[1]) + count))
    return out


def changed_lines(base: str, root: Path = ROOT) -> dict[str, set[int]]:
    diff = subprocess.run(
        ["git", "-c", "core.quotepath=false", "diff", "--no-ext-diff", "--no-color", "--unified=0", "--find-renames",
         "--src-prefix=a/", "--dst-prefix=b/", base, "--", "*.py"],
        cwd=root, capture_output=True, check=True,
    ).stdout.decode("utf-8", "replace")
    return {name: lines for name, lines in added_lines(diff).items() if is_product_file(name)}


def ranges(numbers: Iterable[int]) -> str:
    spans: list[list[int]] = []
    for number in sorted(numbers):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def report(changed: Mapping[str, Collection[int]], measured: Mapping[str, Any]) -> str:
    """Markdown. ``measured`` is the ``files`` object of ``coverage json``."""
    lines = ["### Coverage of changed lines", ""]
    if not changed:
        return "\n".join([*lines, "No changed lines of Python outside tests."])
    rows: list[str] = []
    unknown: list[str] = []
    total = run = 0
    for name in sorted(changed):
        entry = measured.get(name)
        if entry is None:
            unknown.append(name)
            continue
        hit = set(changed[name]) & set(entry.get("executed_lines", ()))
        missed = set(changed[name]) & set(entry.get("missing_lines", ()))
        if not hit and not missed:
            continue  # comments, blank lines, the inside of a statement
        total += len(hit) + len(missed)
        run += len(hit)
        safe = name.replace("`", "'").replace("|", "\\|")
        rows.append(f"| `{safe}` | {len(hit)} of {len(hit) + len(missed)} | {ranges(missed) or '-'} |")
    if total:
        lines += [f"**{run} of {total} changed statements run by the tests ({100 * run // total}%).**", "",
                  "| File | Run | Lines not run |", "| --- | --- | --- |", *rows]
    else:
        lines.append("No changed statements in the measured files.")
    if unknown:
        lines += ["", "Not measured (never imported, and not in a package coverage looks through): "
                  + ", ".join("`" + name.replace("`", "'") + "`" for name in unknown)]
    return "\n".join(lines)


def _measured(changed: Collection[str], rc_file: Path, out: Path, root: Path) -> dict[str, Any]:
    """The ``files`` object of ``coverage json``, for the changed files alone. Only they are read, and an unrestricted report
    fails on code whose source is not there: PyAV's compiled modules name ``generated/...`` relative to the working folder."""
    include = ",".join(str(root / name) for name in sorted(changed))
    made = subprocess.run(
        [sys.executable, "-m", "coverage", "json", f"--rcfile={rc_file}", f"--include={include}", "-o", str(out)],
        cwd=root, check=False, capture_output=True, text=True,
    )
    if made.returncode:
        if "No data to report." in made.stdout + made.stderr:  # none of them was measured: the report says so by name
            return {}
        sys.stderr.write(made.stdout + made.stderr)
        made.check_returncode()
    return json.loads(out.read_text(encoding="utf-8"))["files"]


def _coverage_json(
    changed: Collection[str], base: str, budget: float, jobs: str, root: Path, tmp: Path
) -> tuple[int, dict[str, Any]]:
    data, out, rc_file = tmp / "data", tmp / "coverage.json", tmp / "coveragerc"
    rc_file.write_text(
        f"[run]\nsource = {root}\nomit = */.venv/*\npatch = subprocess\nparallel = true\ndata_file = {data}\n",
        encoding="utf-8",
    )
    coverage = [sys.executable, "-m", "coverage"]
    tests = subprocess.run(
        [*coverage, "run", f"--rcfile={rc_file}", "-m", "checks.impacted",
         "--root", str(root), "--base", base, "--budget", str(budget), "--jobs", jobs],
        cwd=root, check=False,
    ).returncode
    subprocess.run([*coverage, "combine", f"--rcfile={rc_file}"], cwd=root, check=True)
    return tests, _measured(changed, rc_file, out, root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report which changed lines the tests run (no gate).")
    parser.add_argument("--base", required=True, help="Git ref to compare with.")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--jobs", default="4")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    changed = changed_lines(args.base, root)
    tests, measured = 0, {}
    if changed:
        with tempfile.TemporaryDirectory(prefix="changed-coverage-") as tmp:
            tests, measured = _coverage_json(changed, args.base, args.budget, args.jobs, root, Path(tmp))
    text = report(changed, measured)
    if tests:
        text += f"\n\n**The tests run for this report did not pass (exit {tests}); the numbers may be low.**"
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
