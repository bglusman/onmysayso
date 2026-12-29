"""scripts/check finds a cheap mistake before it spends half an hour on the tests."""

from __future__ import annotations

import re
from pathlib import Path

GATE = (Path(__file__).resolve().parents[2] / "scripts/check").read_text()


def test_cheap_checks_run_before_the_test_suites() -> None:
    steps = re.findall(r'^\s*step "([^"]+)"', GATE, re.M)
    first_slow = next(i for i, name in enumerate(steps) if "pytest" in name or "tests" in name)
    for cheap in ("commit_messages", "forbidden_files", "privacy_scan", "ruff", "pyright"):
        where = [i for i, name in enumerate(steps) if name.startswith(cheap)]
        assert len(where) == 1, f"{cheap}: expected once, found {len(where)}"
        assert where[0] < first_slow, f"{cheap} runs after the tests"
