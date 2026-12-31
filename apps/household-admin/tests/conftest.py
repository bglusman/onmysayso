from __future__ import annotations

import ipaddress
import logging
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from household_admin.server import AdminApp

sys.path.insert(0, str(Path(__file__).parent))

from admin_rig import Home, Page


@pytest.fixture(autouse=True)
def _the_core_goes_on_logging() -> Iterator[None]:
    """`main` makes the core quiet for a program of its own; in this process other tests want to read what the core logs."""
    quiet = [(logger, logger.level) for logger in map(logging.getLogger, ("household", "core_py"))]
    yield
    for logger, level in quiet:
        logger.setLevel(level)


@pytest.fixture(autouse=True)
def _forbid_non_loopback_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee no test (even under a broken mutant) can ever bind a socket beyond loopback."""
    real_bind = socket.socket.bind

    def guarded_bind(self: socket.socket, address: object) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and address:
            host = str(address[0])
            if host != "localhost":
                try:
                    ok = ipaddress.ip_address(host).is_loopback
                except ValueError:
                    ok = False
                if not ok:
                    raise AssertionError(f"test tried to bind non-loopback address {address!r}")
        return real_bind(self, address)

    monkeypatch.setattr(socket.socket, "bind", guarded_bind)


@pytest.fixture
def home(tmp_path: Path) -> Home:
    return Home(tmp_path)


@pytest.fixture
def page(home: Home) -> Page:
    return home.owner()


@pytest.fixture
def served(home: Home) -> Iterator[tuple[Home, str]]:
    """The app on a real port of this machine."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    runner = uvicorn.Server(uvicorn.Config(AdminApp(home.engine, frozenset({address})), host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    until = time.monotonic() + 10
    while not runner.started and time.monotonic() < until:
        time.sleep(0.02)
    yield home, address
    runner.should_exit = True
    thread.join(5)
