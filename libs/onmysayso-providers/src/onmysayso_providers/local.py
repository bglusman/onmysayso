"""Helpers for the household's LAN model servers (oMLX on the model servers, Ollama): key lookup and a reachability probe."""

from __future__ import annotations

import os
import socket
from urllib.parse import urlsplit


def studio_key() -> str | None:
    """oMLX bearer key from the environment (OMLX_API_KEY, shared by both model servers); never printed or logged."""
    return os.environ.get("OMLX_API_KEY") or None


def tcp_reachable(base: str, timeout: float = 1.0) -> bool:
    """Cheap TCP connect, so a server that is down costs ~1 s instead of a 120 s HTTP timeout."""
    u = urlsplit(base)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=timeout):
            return True
    except OSError:
        return False
