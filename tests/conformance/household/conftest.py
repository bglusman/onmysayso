"""Pytest fixtures and options for the household conformance suite.

``--server-cmd`` (or ``CONFORMANCE_SERVER_CMD``) is registered in ``tests/conformance/conftest.py``. Without it,
``test_household.py`` skips cleanly while ``test_fakes.py`` and ``test_suite_catches_violations.py`` still run in the repo gate.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent))
from conformance_options import add_server_cmd_option
from household_harness import Household

HERE = Path(__file__).resolve().parent
# Self-tests that start no core from --server-cmd (the fakes, and the bundled reference core with its mutants).
SELF_TESTS = ("test_fakes.py", "test_suite_catches_violations.py")
SKIP_REASON = "household conformance tests require --server-cmd (or CONFORMANCE_SERVER_CMD)"


def pytest_addoption(parser: pytest.Parser) -> None:
    add_server_cmd_option(parser)  # no-op when tests/conformance/conftest.py already registered it
    parser.getgroup("household conformance").addoption(
        "--spec-known-gaps",
        default=os.environ.get("SPEC_KNOWN_GAPS"),
        help="file of model-vector ids and the fields this core is known to differ in (spec/README.md)",
    )
    parser.getgroup("household conformance").addoption(
        "--hh-keep",
        action="store_true",
        help="keep per-test household state directories, configs, and server logs after teardown",
    )
    parser.getgroup("household conformance").addoption(
        "--hh-time-slack",
        type=float,
        default=float(os.environ.get("CONFORMANCE_TIME_SLACK", "1.0")),
        help="multiplier (>= 1) on the wall-clock cancel bound only (200 ms); raise it on a loaded runner",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--server-cmd"):
        return
    skip = pytest.mark.skip(reason=SKIP_REASON)
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if item_path.parent == HERE and item_path.name not in SELF_TESTS:
            item.add_marker(skip)


@pytest.fixture
def household(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[..., Household]]:
    """Factory ``make(prefer_hosted=False, turn_deadline_s=3.0) -> Household`` with automatic teardown."""
    server_cmd = request.config.getoption("--server-cmd")
    if not server_cmd:
        pytest.skip(SKIP_REASON)
    keep = bool(request.config.getoption("--hh-keep"))
    created: list[Household] = []

    def make(
        prefer_hosted: bool = False,
        turn_deadline_s: float = 3.0,
        *,
        time_scale: float = 1.0,
        auto_start: bool = True,
    ) -> Household:
        idx = len(created)
        if keep:
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", request.node.name)[:40]
            root = Path(tempfile.mkdtemp(prefix=f"hh-{safe}-{idx}-"))
        else:
            root = tmp_path / f"hh-{idx}"
            root.mkdir(parents=True, exist_ok=True)
        hh = Household(
            server_cmd,
            root,
            prefer_hosted=prefer_hosted,
            turn_deadline_s=turn_deadline_s,
            time_scale=time_scale,
        )
        hh.time_slack = max(1.0, float(request.config.getoption("--hh-time-slack")))
        created.append(hh)
        if auto_start:
            hh.start()
        return hh

    try:
        yield make
    finally:
        for hh in created:
            hh.teardown()
