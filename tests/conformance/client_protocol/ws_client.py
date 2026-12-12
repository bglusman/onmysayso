"""A small synchronous WebSocket test client for the conformance suite: real sockets, loopback only.

Only the ``websockets`` package and the protocol parser are used; nothing here knows how the server is built.
"""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from typing import Any
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

CAPS = {"audio_in": ["pcm16le_16k"], "audio_out": ["pcm16le"], "notify": ["timer", "announcement"]}
# The fixture devices every server under test pairs (fake, not secrets; see apps/web-client/README.md).
TOKENS = {"web-alice": "mock-alice-token", "web-kitchen": "mock-kitchen-token", "web-kid": "mock-kid-token"}
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def host_of(url: str) -> str:
    return urlsplit(url).hostname or ""


def env_flag(name: str) -> bool:
    """An env switch: unset, empty, 0, false, no and off are false; anything else is true."""
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")


DEFAULT_PORTS = {"http": 80, "https": 443}


def _bracketed(host: str) -> str:
    return f"[{host}]" if ":" in host else host


def page_origin(url: str) -> str:
    """The origin of the page a server on ``url`` serves (scheme http, same host and port).

    Serialized as a browser sends it: an IPv6 host in brackets, and no port when it is the scheme's default.
    """
    u = urlsplit(url)
    scheme = "https" if u.scheme == "wss" else "http"
    port = f":{u.port}" if u.port and u.port != DEFAULT_PORTS[scheme] else ""
    return f"{scheme}://{_bracketed(u.hostname or '')}{port}"


def other_port_origin(origin: str) -> str:
    """The same origin with a different port (the scheme default counts when ``origin`` names no port)."""
    u = urlsplit(origin)
    port = u.port or DEFAULT_PORTS.get(u.scheme, 80)
    return f"{u.scheme}://{_bracketed(u.hostname or '')}:{port + 1}"


class Conn:
    """One open WebSocket. ``recv`` returns a JSON message (dict), audio (bytes) or a close code (int)."""

    def __init__(self, ws: ClientConnection, stack: ExitStack) -> None:
        self.ws, self._stack = ws, stack
        self.closed: int | None = None

    def close(self) -> None:
        try:
            self._stack.close()
        except ConnectionClosed:
            pass  # the server already ended it with a fatal close code; the test read that code itself

    def __enter__(self) -> Conn:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _send(self, data: str | bytes) -> None:
        try:
            self.ws.send(data)
        except ConnectionClosed:
            pass  # the server cut us off mid-flood; the next recv() reports the close code

    def send(self, obj: dict[str, Any]) -> None:
        self._send(json.dumps(obj))

    def send_text(self, raw: str) -> None:
        self._send(raw)

    def send_bytes(self, data: bytes) -> None:
        self._send(data)

    def recv(self, timeout: float = 5.0) -> dict[str, Any] | bytes | int:
        try:
            ev = self.ws.recv(timeout=timeout)
        except ConnectionClosed as e:
            self.closed = e.rcvd.code if e.rcvd else 1006
            return self.closed
        except TimeoutError:
            raise AssertionError(f"no message within {timeout} s") from None
        return ev if isinstance(ev, bytes) else json.loads(ev)

    def until(self, type_: str, timeout: float = 5.0) -> list[Any]:
        """Everything received up to and including the first JSON message of ``type_`` (a close code ends it too)."""
        out: list[Any] = []
        while True:
            ev = self.recv(timeout)
            out.append(ev)
            if isinstance(ev, int) or (isinstance(ev, dict) and ev["type"] == type_):
                return out

    def drain(self, timeout: float = 5.0) -> list[Any]:
        """Everything until the server closes the connection; the last item is the close code."""
        out: list[Any] = []
        while True:
            ev = self.recv(timeout)
            out.append(ev)
            if isinstance(ev, int):
                return out

    def hello(self, device: str = "web-alice", token: str | None = None, caps: dict | None = None,
              **kw: Any) -> dict[str, Any] | bytes | int:
        self.send({"type": "hello", "protocol": 1, "device_id": device,
                   "token": TOKENS.get(device, "x") if token is None else token, "client_kind": "web",
                   "capabilities": CAPS if caps is None else caps} | kw)
        return self.recv()

    def quiet(self, seconds: float = 0.3) -> bool:
        """True if the server sends nothing (and does not close) for ``seconds``."""
        try:
            self.ws.recv(timeout=seconds)
        except TimeoutError:
            return True
        except ConnectionClosed:
            return False
        return False


def open_ws(url: str, origin: str | None = None, timeout: float = 5.0) -> Conn:
    """Open a connection; a refused upgrade raises ``websockets.exceptions.InvalidStatus``."""
    stack = ExitStack()
    ws = stack.enter_context(connect(url, origin=origin, open_timeout=timeout, max_size=2**21))
    return Conn(ws, stack)


def types(msgs: list[Any]) -> list[str]:
    return [x["type"] if isinstance(x, dict) else "<audio>" if isinstance(x, bytes) else "<close>" for x in msgs]


def text_of(msgs: list[Any]) -> str:
    return "".join(x["delta"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")


def modes_of(msgs: list[Any]) -> list[dict[str, Any]]:
    return [x for x in msgs if isinstance(x, dict) and x["type"] == "mode"]
