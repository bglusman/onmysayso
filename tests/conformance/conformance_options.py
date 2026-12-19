"""The ``--server-cmd`` option, defined once for every conformance suite under tests/conformance/.

Each suite's conftest calls ``add_server_cmd_option`` so the suite also runs standalone (``--confcutdir`` or
``--rootdir`` at the suite, which does not load tests/conformance/conftest.py). All callers use the same option group,
so a second registration is a ``ValueError`` from pytest's public API, which is ignored: the first definition wins.
"""

from __future__ import annotations

import os

import pytest

HELP = (
    "command that starts the server under test (e.g. a packaged binary); the suite starts it, tests it and stops it. "
    "client_protocol replaces {port} (a free loopback port); household replaces {port} and {config} (the per-test "
    "JSON config). A command written for one suite does not fit the other: pass the suite you run, or set "
    "CONFORMANCE_SERVER_CMD only when running one suite"
)


def add_server_cmd_option(parser: pytest.Parser) -> None:
    group = parser.getgroup("conformance")
    try:
        group.addoption("--server-cmd", default=os.environ.get("CONFORMANCE_SERVER_CMD"), help=HELP)
    except ValueError:
        pass  # already registered by tests/conformance/conftest.py or another suite's conftest
