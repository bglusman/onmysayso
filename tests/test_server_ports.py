"""Two test servers must never be given the same port: the second would be talked to as if it were the first."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tests" / "conformance" / "household"))
sys.path.append(str(ROOT / "apps" / "livekit-agent" / "tests"))
sys.path.append(str(ROOT / "tests" / "conformance"))

import core_fixture  # noqa: E402
import household_harness  # noqa: E402
import server_ports  # noqa: E402


@pytest.fixture
def offered(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[int]:
    """The ports the system offers next, in order; the lock files are this test's own."""
    ports: list[int] = []
    monkeypatch.setattr(server_ports.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(server_ports, "free_port", lambda: ports.pop(0))
    return ports


def next_given(offered: list[int]) -> int:
    offered[:] = [40001, 40002]
    port, lock = server_ports.reserve_port()
    lock.close()
    return port


def test_a_reserved_port_is_given_to_nobody_else(offered: list[int]) -> None:
    assert household_harness.reserve_port is server_ports.reserve_port
    offered[:] = [40001]
    first, first_lock = server_ports.reserve_port()
    with first_lock:
        assert first == 40001 and next_given(offered) == 40002
    assert next_given(offered) == 40001  # free once the first server is gone


def test_the_port_of_a_test_core_is_its_own_until_it_is_stopped(offered: list[int], tmp_path: Path) -> None:
    offered[:] = [40001]
    core = core_fixture.CoreProcess(tmp_path)
    try:
        assert core.port == 40001 and next_given(offered) == 40002
        core.kill()  # restarted on the same port: still taken
        assert next_given(offered) == 40002
    finally:
        core.stop()
    assert next_given(offered) == 40001


def test_the_port_of_the_protocol_server_is_its_own_until_the_suite_ends(offered: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    path = ROOT / "tests" / "conformance" / "client_protocol" / "conftest.py"
    spec = importlib.util.spec_from_file_location("_client_protocol_conftest", path)
    assert spec is not None and spec.loader is not None
    suite = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec.loader.exec_module(suite)

    class Started:
        returncode = 0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(suite.subprocess, "Popen", Started)
    monkeypatch.setattr(suite, "wait_listening", lambda port, proc: None)
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: None))
    offered[:] = [40001]
    running = suite.server.__wrapped__(request)
    assert next(running)["url"] == "ws://127.0.0.1:40001/ws"
    assert next_given(offered) == 40002
    running.close()
    assert next_given(offered) == 40001
