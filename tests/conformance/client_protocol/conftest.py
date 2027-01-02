"""Fixtures of the client-protocol conformance suite.

The suite talks to a running server over a real socket (``--ws-url`` or ``CONFORMANCE_WS_URL``). Without one it
starts the Python mock (``apps/web-client``) on a free loopback port and tests that, which is how it is checked
and how the repo gate runs it. Non-loopback targets are refused unless ``--allow-non-loopback`` is given.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # ws_client.py; test dirs have no __init__ (importlib mode)
sys.path.append(str(Path(__file__).resolve().parent.parent))
from conformance_options import add_server_cmd_option
from server_ports import reserve_port
from ws_client import LOOPBACK_HOSTS, env_flag, host_of, page_origin


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("client-protocol conformance")
    g.addoption("--ws-url", default=os.environ.get("CONFORMANCE_WS_URL"), help="ws:// URL of /ws on the server under test")
    g.addoption("--origin", default=os.environ.get("CONFORMANCE_ORIGIN"),
                help="an allowed page Origin (default: http://<host>:<port> of --ws-url)")
    g.addoption("--server-log", default=os.environ.get("CONFORMANCE_SERVER_LOG"),
                help="file with the server's stdout/stderr, logging at its most verbose level; checked for secrets "
                     "after the server has stopped (only a server started with --server-cmd or by default is stopped)")
    g.addoption("--slow", action="store_true", default=env_flag("CONFORMANCE_SLOW"),
                help="also run tests that take 20 s or more (the per-turn audio cap)")
    add_server_cmd_option(parser)  # no-op when tests/conformance/conftest.py already registered it
    g.addoption("--clean-path", action="store_true",
                help="start --server-cmd with PATH=/usr/bin:/bin only (a packaged artifact must not need a toolchain)")
    g.addoption("--allow-non-loopback", action="store_true", help="permit a server that is not on loopback")
    g.addoption("--timer-wait", type=float, default=float(os.environ.get("CONFORMANCE_TIMER_WAIT", "12")),
                help="seconds to wait for the notify of a 2 minute timer (the mock runs timers 60x faster)")


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--ws-url") and (config.getoption("--server-cmd") or config.getoption("--clean-path")):
        raise pytest.UsageError("--ws-url tests a server that is already running; it cannot be combined with "
                                "--server-cmd or --clean-path (which start one). Pass only one of them.")
    if config.getoption("--clean-path") and not config.getoption("--server-cmd"):
        raise pytest.UsageError("--clean-path only applies to a server started with --server-cmd")
    config.addinivalue_line("markers", "canned: relies on the stub brain's exact canned replies (mock_brain.py)")
    config.addinivalue_line("markers", "slow: takes 20 s or more; needs --slow")
    config.addinivalue_line("markers", "stops_server: stops the server it ran against; runs last")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    items.sort(key=lambda item: "stops_server" in item.keywords)  # stable: only moves them to the end
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="needs --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def wait_listening(port: int, proc: subprocess.Popen[bytes], seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("the server did not start listening")


@pytest.fixture(scope="session")
def server(request: pytest.FixtureRequest) -> Iterator[dict[str, Any]]:
    """``{"url", "origin", "log", "stop"}`` of the server under test; starts the Python mock when no URL was given.

    ``stop()`` ends a server the suite started (by PID, and waits for it to exit so buffered output reaches the log);
    it does nothing for a server that was already running."""
    url = request.config.getoption("--ws-url")
    log = request.config.getoption("--server-log")
    proc: subprocess.Popen[bytes] | None = None
    logfile = None
    port_lock = None  # kept while the server runs: no other test worker is given its port
    if not url:
        port, port_lock = reserve_port()
        logfile = tempfile.NamedTemporaryFile(prefix="server-", suffix=".log", delete=False)
        cmd_line = request.config.getoption("--server-cmd")
        cmd = ([a.replace("{port}", str(port)) for a in shlex.split(cmd_line)] if cmd_line else
               [sys.executable, "-m", "web_client", "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"])
        env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/")} if request.config.getoption("--clean-path") else dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"  # a print() must reach the log even if the server dies on SIGTERM without flushing
        proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT, env=env)
        try:
            wait_listening(port, proc)
        except Exception:
            proc.kill()
            proc.wait()  # reap it; the log is not kept for a server that never started
            logfile.close()
            Path(logfile.name).unlink(missing_ok=True)
            port_lock.close()
            raise
        url, log = f"ws://127.0.0.1:{port}/ws", logfile.name
    if host_of(url) not in LOOPBACK_HOSTS and not request.config.getoption("--allow-non-loopback"):
        pytest.exit(f"{url} is not on loopback; pass --allow-non-loopback to test another host", returncode=2)
    origin = request.config.getoption("--origin") or page_origin(url)

    def stop() -> None:
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()  # by its own PID, never pkill
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    try:
        yield {"url": url, "origin": origin, "log": log, "stop": stop}
    finally:
        stop()
        if logfile is not None:
            logfile.close()
            Path(logfile.name).unlink(missing_ok=True)
        if port_lock is not None:
            port_lock.close()


@pytest.fixture
def url(server: dict[str, Any]) -> str:
    assert server["url"]
    return server["url"]


@pytest.fixture
def origin(server: dict[str, Any]) -> str:
    assert server["origin"]
    return server["origin"]
