"""Shared pytest options for the conformance suites under tests/conformance/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent))  # test dirs have no __init__ (importlib mode)
from conformance_options import add_server_cmd_option


def pytest_addoption(parser: pytest.Parser) -> None:
    add_server_cmd_option(parser)
