"""The suite must fail on a server that breaks a rule: run it against the seeded fakes (loopback, free port) and
check that exactly the cases for that rule fail, while the same cases pass against the unbroken mock."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from server_ports import free_port  # conftest.py has put its folder on the path
from ws_client import env_flag, other_port_origin, page_origin

HERE = Path(__file__).resolve().parent
SUITE = HERE / "test_client_protocol.py"


def clean_env() -> dict[str, str]:
    """The environment of the child suite: no CONFORMANCE_* option and no pytest option injection from the caller."""
    return {k: v for k, v in os.environ.items() if not k.startswith("CONFORMANCE_") and k != "PYTEST_ADDOPTS"}


def run_suite(url: str | None, select: str, *extra: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "pytest", str(SUITE), "-q", "-p", "no:cacheprovider", "-k", select,
           "--rootdir", str(HERE), "-o", "addopts=--import-mode=importlib", "-rf"]
    return subprocess.run(cmd + (["--ws-url", url] if url else []) + list(extra), capture_output=True, text=True,
                          timeout=120, env=clean_env())


def with_fake(kind: str, select: str) -> subprocess.CompletedProcess[str]:
    """Run the suite against a fake it starts itself (``--server-cmd``), so it can stop it and scan its log."""
    cmd = shlex.join([sys.executable, str(HERE / "fake_servers.py"), kind, "{port}"])
    return run_suite(None, select, "--server-cmd", cmd)


CASES = [
    ("loosen", "loosening or loosen or (final_mode and web-kid)", "test_a_client_trying_to_loosen_changes_nothing"),
    ("query_string", "query_string", "test_query_string_is_refused_so_a_token_cannot_ride_in_the_url"),
    ("lax_auth", "another_devices_valid_token", "test_another_devices_valid_token_is_refused_like_a_bad_token"),
    ("leak_log", "no_token_reaches", "test_no_token_reaches_the_server_log"),
    ("leak_print", "no_token_reaches", "test_no_token_reaches_the_server_log"),
    ("hello_only", "every_spec_example", "test_every_spec_example_replayed_gets_the_expected_replies"),
]


@pytest.mark.parametrize("kind,select,failing", CASES)
def test_the_suite_fails_on_a_seeded_violation(kind, select, failing):
    assert run_suite(None, select).returncode == 0, "the cases must pass against the unbroken mock first"
    broken = with_fake(kind, select)
    assert broken.returncode != 0, broken.stdout[-2000:]
    assert f"FAILED test_client_protocol.py::{failing}" in broken.stdout or failing in broken.stdout, broken.stdout[-2000:]


def test_the_baseline_leg_ignores_the_callers_conformance_env(monkeypatch):
    dead = free_port()  # nothing listens here: a child that obeyed the env would fail to connect
    monkeypatch.setenv("CONFORMANCE_WS_URL", f"ws://127.0.0.1:{dead}/ws")
    monkeypatch.setenv("CONFORMANCE_SERVER_CMD", "false")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-x --ws-url ws://127.0.0.1:1/ws")
    done = run_suite(None, "query_string")
    assert done.returncode == 0, done.stdout[-2000:]


@pytest.mark.parametrize("extra", [["--server-cmd", "true"], ["--clean-path"]])
def test_a_url_with_server_cmd_or_clean_path_is_a_usage_error(extra):
    done = run_suite("ws://127.0.0.1:1/ws", "query_string", *extra)
    assert done.returncode == 4 and "cannot be combined" in done.stderr, done.stderr[-2000:]


def test_clean_path_without_server_cmd_is_a_usage_error():
    done = run_suite(None, "query_string", "--clean-path")
    assert done.returncode == 4 and "--server-cmd" in done.stderr, done.stderr[-2000:]


@pytest.mark.parametrize("url,expected", [
    ("ws://127.0.0.1:8765/ws", "http://127.0.0.1:8765"),
    ("ws://localhost/ws", "http://localhost"),
    ("wss://core.example/ws", "https://core.example"),
    ("wss://core.example:8443/ws", "https://core.example:8443"),
    ("ws://[::1]:8765/ws", "http://[::1]:8765"),
])
def test_page_origin_is_serialized_as_a_browser_sends_it(url, expected):
    assert page_origin(url) == expected


@pytest.mark.parametrize("origin,expected", [
    ("http://127.0.0.1:8765", "http://127.0.0.1:8766"),
    ("http://localhost", "http://localhost:81"),
    ("https://core.example", "https://core.example:444"),
    ("http://[::1]:8765", "http://[::1]:8766"),
])
def test_other_port_origin_copes_with_a_missing_port_and_ipv6(origin, expected):
    assert other_port_origin(origin) == expected


@pytest.mark.parametrize("value,slow", [("0", False), ("false", False), ("", False), ("1", True), ("yes", True)])
def test_conformance_slow_env_parses_false_values(monkeypatch, value, slow):
    monkeypatch.setenv("CONFORMANCE_SLOW", value)
    assert env_flag("CONFORMANCE_SLOW") is slow
