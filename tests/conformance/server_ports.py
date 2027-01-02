"""Loopback ports for servers under test, which parallel test workers must not share."""

from __future__ import annotations

import fcntl
import socket
import tempfile
from pathlib import Path
from typing import IO


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def reserve_port() -> tuple[int, IO[bytes]]:
    """A free port that no other caller, in this process or another, is given until the returned lock file is closed.

    A port is only free until somebody binds it, and a server binds it a second or so later. Two test workers given the same
    one would both find it listening, and one of them would then talk to the other's server."""
    while True:
        port = free_port()
        lock = (Path(tempfile.gettempdir()) / f"onmysayso-test-port-{port}.lock").open("ab")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
        else:
            return port, lock
