from __future__ import annotations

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
