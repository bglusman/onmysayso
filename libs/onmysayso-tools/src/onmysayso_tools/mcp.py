"""A small client for Model Context Protocol servers: list the tools of one server and call them, over stdio or streamable HTTP.

Standard library only. It speaks the current protocol (2026-07-28: no handshake, every request says its version) and falls back to
the ``initialize`` handshake of 2025-11-25 and earlier, as the specification describes for a client that supports both.

Every request has one deadline for all of it, however slowly the server sends, and can be given up from outside. Nothing a server
sends is logged or put in an error, except the message of its own JSON-RPC error, which is untrusted text like a tool's result.

Not supported, on purpose: OAuth, resources, prompts, questions back to the user, subscriptions, the old HTTP+SSE transport,
redirects, and tools that want arguments copied into HTTP headers (``x-mcp-header``).
"""

from __future__ import annotations

import http.client
import itertools
import json
import logging
import os
import select
import signal
import socket
import subprocess
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
CLIENT = {"name": "onmysayso", "version": "1"}
_MODERN_ERRORS = frozenset({-32020, -32021, -32022})  # header mismatch, missing capability, unsupported version
_META = "io.modelcontextprotocol/"
MAX_BYTES = 4_000_000  # of one message
MAX_PAGES = 20  # of tools/list
PROBE_S = 10.0  # for a stdio server that ignores what it does not know
_POLL_S = 0.05


class McpError(RuntimeError):
    """The server could not be asked. ``unsure``: it may have received the request, and done it."""

    def __init__(self, text: str, *, unsure: bool = False) -> None:
        super().__init__(text)
        self.unsure = unsure


class McpTimeout(McpError):
    """No answer in time."""


class RpcError(McpError):
    """The server answered with an error. Its text is the server's: untrusted."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class McpTool:
    name: str
    description: str
    schema: dict[str, Any]
    annotations: dict[str, Any] = field(default_factory=dict)  # hints of the server about itself: never a permission


@dataclass(frozen=True)
class McpAnswer:
    text: str
    failed: bool


class _Waiter:
    """One request that is under way."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.message: dict[str, Any] | None = None
        self.error: McpError | None = None
        self.sent = False
        self.sock: socket.socket | None = None  # ``http.client`` forgets it once an answer without a length has begun

    def finish(self, message: dict[str, Any] | None = None, error: McpError | None = None) -> None:
        if not self.done.is_set():
            self.message, self.error = message, error
            self.done.set()


def _never() -> bool:
    return False


class McpClient:
    """What both transports share. One connection; a new object after it broke."""

    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self.version = MODERN
        self.on_lost: Callable[[], None] = lambda: None  # hears that the server went away by itself

    # ---- the transport

    def _start(self, message: dict[str, Any], waiter: _Waiter, deadline: float) -> None:
        raise NotImplementedError

    def _give_up(self, message: dict[str, Any], waiter: _Waiter) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    # ---- requests

    def _request(self, method: str, params: dict[str, Any], timeout: float, stopped: Callable[[], bool] = _never) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        if self.version == MODERN:
            params = {**params, "_meta": {_META + "protocolVersion": MODERN, _META + "clientInfo": CLIENT, _META + "clientCapabilities": {}}}
        message = {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params}
        waiter = _Waiter()
        self._start(message, waiter, deadline)
        while not waiter.done.wait(max(0.0, min(_POLL_S, deadline - time.monotonic()))):
            if stopped() or time.monotonic() >= deadline:
                self._give_up(message, waiter)
                raise McpTimeout("given up" if stopped() else "no answer in time", unsure=waiter.sent)
        if waiter.error is not None:
            raise waiter.error
        answer = waiter.message or {}
        if isinstance(error := answer.get("error"), dict):
            code = error.get("code")
            raise RpcError(code if isinstance(code, int) else 0, str(error.get("message") or "error"))
        result = answer.get("result")
        if not isinstance(result, dict):
            raise McpError("the answer has no result", unsure=True)
        if (kind := result.get("resultType", "complete")) != "complete":
            raise McpError("the server wants more input, which is not supported" if kind == "input_required" else "unknown kind of result",
                           unsure=kind != "input_required")
        return result

    def connect(self, timeout: float, stopped: Callable[[], bool] = _never) -> None:
        """Find out which protocol the server speaks, with the handshake if it wants one."""
        deadline = time.monotonic() + timeout
        try:
            found = self._request("server/discover", {}, min(PROBE_S, timeout), stopped)
        except RpcError as e:
            if e.code in _MODERN_ERRORS:
                raise McpError(f"the server does not speak protocol {MODERN}") from None
        except McpTimeout:
            if stopped() or isinstance(self, HttpClient):
                raise
        else:
            versions = found.get("supportedVersions")
            if not isinstance(versions, list) or MODERN not in versions:
                raise McpError(f"the server does not speak protocol {MODERN}")
            return
        self.version = LEGACY[0]
        hello = self._request("initialize", {"protocolVersion": LEGACY[0], "capabilities": {}, "clientInfo": CLIENT},
                              max(0.1, deadline - time.monotonic()), stopped)
        if (version := hello.get("protocolVersion")) not in LEGACY:
            raise McpError("the server speaks no protocol version known here")
        self.version = str(version)
        note = _Waiter()
        self._start({"jsonrpc": "2.0", "method": "notifications/initialized"}, note, deadline)
        if isinstance(self, HttpClient) and not note.done.wait(max(0.1, deadline - time.monotonic())):
            raise McpTimeout("no answer in time")
        if note.error is not None:
            raise note.error

    def list_tools(self, timeout: float, stopped: Callable[[], bool] = _never) -> list[McpTool]:
        deadline, out, cursor = time.monotonic() + timeout, [], None
        for _ in range(MAX_PAGES):
            page = self._request("tools/list", {"cursor": cursor} if cursor else {}, max(0.1, deadline - time.monotonic()), stopped)
            for raw in _list(page.get("tools")):
                if isinstance(raw, dict) and isinstance(raw.get("name"), str) and isinstance(raw.get("inputSchema"), dict):
                    notes = raw.get("annotations")
                    out.append(McpTool(raw["name"], str(raw.get("description") or raw.get("title") or ""), raw["inputSchema"],
                                       notes if isinstance(notes, dict) else {}))
            cursor = page.get("nextCursor")
            if not isinstance(cursor, str) or not cursor:
                return out
        raise McpError("the list of tools does not end")

    def call_tool(self, name: str, args: dict[str, Any], timeout: float, stopped: Callable[[], bool] = _never) -> McpAnswer:
        result = self._request("tools/call", {"name": name, "arguments": args}, timeout, stopped)
        return McpAnswer(_text(result), result.get("isError") is True)


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(result: dict[str, Any]) -> str:
    """The text of a tool's result. Pictures and sound are left out, and links are not followed."""
    parts: list[str] = []
    for item in _list(result.get("content")):
        if not isinstance(item, dict):
            continue
        inner = item.get("resource")
        text = item.get("text") if item.get("type") == "text" else inner.get("text") if isinstance(inner, dict) else None
        if isinstance(text, str):
            parts.append(text)
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def _decode(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


class StdioClient(McpClient):
    """A server that runs as a child process. It gets ``env`` and nothing else of this process's environment."""

    def __init__(self, command: Sequence[str], env: Mapping[str, str], cwd: Path | None = None) -> None:
        super().__init__()
        self._command, self._env, self._cwd = list(command), dict(env), cwd
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._waiting: dict[int, _Waiter] = {}
        self._closing = False

    def connect(self, timeout: float, stopped: Callable[[], bool] = _never) -> None:
        try:
            # Its own process group, so that what it starts (npx, uvx) is stopped with it. What it prints as a log is not kept.
            self._proc = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          env=self._env, cwd=self._cwd, process_group=0)
        except OSError as e:
            raise McpError(f"the command could not be started: {type(e).__name__}") from None
        assert self._proc.stdin is not None
        os.set_blocking(self._proc.stdin.fileno(), False)
        threading.Thread(target=self._read, args=(self._proc,), daemon=True, name="mcp-read").start()
        super().connect(timeout, stopped)

    def _read(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        try:
            while line := proc.stdout.readline(MAX_BYTES + 1):
                if len(line) > MAX_BYTES:
                    log.warning("an MCP server sent a message that is too long")
                    break
                message = _decode(line)
                if message is None:
                    continue
                number = message.get("id")
                if "method" in message:
                    if isinstance(number, (int, str)):  # only older servers ask something; "are you there" is all we answer
                        answer = {"result": {}} if message["method"] == "ping" else {"error": {"code": -32601, "message": "Method not found"}}
                        self._write({"jsonrpc": "2.0", "id": number, **answer}, time.monotonic() + 1.0)
                    continue
                with self._lock:
                    waiter = self._waiting.pop(number, None) if isinstance(number, int) else None
                if waiter is not None:
                    waiter.finish(message)
        except (OSError, ValueError, McpError):  # closed under it: the same as the end of the output
            log.debug("the output of an MCP server ended early")
        with self._lock:
            self._closing, lost = True, not self._closing
            waiting, self._waiting = list(self._waiting.values()), {}
        for waiter in waiting:
            waiter.finish(error=McpError("the server went away", unsure=waiter.sent))
        if lost:
            self.on_lost()

    def _write(self, message: dict[str, Any], deadline: float) -> None:
        """All of it or an error: after half a message nothing else can be sent, so the server is stopped."""
        assert self._proc is not None and self._proc.stdin is not None
        data = memoryview(json.dumps(message).encode() + b"\n")
        if not self._writing.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise McpTimeout("no answer in time")
        try:
            pipe = self._proc.stdin.fileno()
            poll = select.poll()
            poll.register(pipe, select.POLLOUT)
            started = False
            while data:
                if not poll.poll(max(0.0, deadline - time.monotonic()) * 1000):
                    if started:
                        self._signal(signal.SIGKILL)
                    raise McpTimeout("the server does not read what it is sent")
                try:
                    data = data[os.write(pipe, data):]
                    started = True
                except BlockingIOError:
                    continue
        except (OSError, ValueError):
            raise McpError("the server went away") from None
        finally:
            self._writing.release()

    def _start(self, message: dict[str, Any], waiter: _Waiter, deadline: float) -> None:
        number = message.get("id")
        if number is not None:
            with self._lock:
                if self._closing:
                    raise McpError("the server went away")
                self._waiting[number] = waiter
        try:
            waiter.sent = True
            self._write(message, deadline)
        except McpError:
            with self._lock:
                self._waiting.pop(number, None)  # type: ignore[arg-type]
            raise

    def _give_up(self, message: dict[str, Any], waiter: _Waiter) -> None:
        with self._lock:
            self._waiting.pop(message["id"], None)
        if message["method"] in ("initialize", "server/discover"):  # neither may be cancelled
            return
        try:
            self._write({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": message["id"]}}, time.monotonic() + _POLL_S)
        except McpError as e:
            log.debug("an MCP request could not be cancelled: %s", e)

    def _signal(self, number: signal.Signals) -> None:
        if self._proc is not None:
            try:
                os.killpg(self._proc.pid, number)
            except (ProcessLookupError, PermissionError):
                log.debug("an MCP server had ended already")

    def close(self) -> None:
        proc = self._proc
        with self._lock:
            self._closing = True
        if proc is None:
            return
        assert proc.stdin is not None
        try:
            proc.stdin.close()  # asks it to end
        except OSError:
            log.debug("an MCP server had closed its input already")
        for number in (signal.SIGTERM, signal.SIGKILL, None):
            try:
                proc.wait(1.0)
                break
            except subprocess.TimeoutExpired:
                if number is not None:
                    self._signal(number)
        self._signal(signal.SIGKILL)  # what it started may still run: the group outlives its first process


class HttpClient(McpClient):
    """A server with an address: each request is one POST on a connection of its own. Redirects are not followed."""

    def __init__(self, url: str, token: str | None = None) -> None:
        super().__init__()
        self._url = urllib.parse.urlsplit(url)
        self._token = token
        self._session: str | None = None

    def _headers(self, message: dict[str, Any]) -> dict[str, str]:
        out = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": self.version}
        if self._token:
            out["Authorization"] = f"Bearer {self._token}"
        if self.version == MODERN:
            out["Mcp-Method"] = message["method"]
            if message["method"] == "tools/call":
                out["Mcp-Name"] = message["params"]["name"]
        elif self._session:
            out["Mcp-Session-Id"] = self._session
        return out

    def _start(self, message: dict[str, Any], waiter: _Waiter, deadline: float) -> None:
        kind = http.client.HTTPSConnection if self._url.scheme == "https" else http.client.HTTPConnection
        conn = kind(self._url.hostname or "", self._url.port, timeout=max(0.1, deadline - time.monotonic()) + 1.0)
        # In a thread of its own, and only a backstop: a socket's timeout starts again with every byte, and looking up a name has none.
        threading.Thread(target=self._post, args=(message, waiter, conn), daemon=True, name="mcp-post").start()

    def _post(self, message: dict[str, Any], waiter: _Waiter, conn: http.client.HTTPConnection) -> None:
        try:
            conn.connect()
            waiter.sock = conn.sock
            waiter.sent = True  # before the check: given up in between, it counts as sent, which is only too careful
            if waiter.done.is_set():
                return
            path = (self._url.path or "/") + (f"?{self._url.query}" if self._url.query else "")
            conn.request("POST", path, json.dumps(message).encode(), self._headers(message))
            waiter.finish(*self._answer(message, conn.getresponse()))
        except (OSError, http.client.HTTPException, ValueError) as e:
            waiter.finish(error=McpError(f"the server cannot be reached: {type(e).__name__}", unsure=waiter.sent))
        finally:
            conn.close()

    def _answer(self, message: dict[str, Any], resp: http.client.HTTPResponse) -> tuple[dict[str, Any] | None, McpError | None]:
        if resp.status in (401, 403):
            return None, McpError("the server refused the token" if self._token else "the server wants a token")
        if resp.status == 404 and self._session:  # whatever its body says: it wants a new "initialize"
            return None, McpError("the server ended the session")
        if message["method"] == "initialize":
            self._session = resp.getheader("Mcp-Session-Id")
        if "id" not in message and resp.status < 300:
            return None, None
        if resp.status < 300 and (resp.getheader("Content-Type") or "").lower().startswith("text/event-stream"):
            return self._event(message["id"], resp)
        raw = resp.read(MAX_BYTES + 1)
        found = _decode(raw) if len(raw) <= MAX_BYTES else None
        if resp.status < 300:
            return (found, None) if found is not None else (None, McpError("the answer is not JSON or too long", unsure=True))
        if found is not None and isinstance(found.get("error"), dict):
            return found, None
        if 400 <= resp.status < 500:
            return None, RpcError(0, f"HTTP {resp.status}")  # an older server that did not understand the request
        return None, McpError(f"HTTP {resp.status}", unsure=True)

    @staticmethod
    def _event(number: int, resp: http.client.HTTPResponse) -> tuple[dict[str, Any] | None, McpError | None]:
        """The answer to request ``number`` out of a stream of events; notifications before it are skipped."""
        data, size = b"", 0
        while size <= MAX_BYTES and (line := resp.readline(MAX_BYTES + 1)):
            size += len(line)
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data += line[5:].removeprefix(b" ") + b"\n"
            elif not line and data:
                found, data = _decode(data), b""
                if found is not None and found.get("id") == number and "method" not in found:
                    return found, None
        return None, McpError("the answer ended early", unsure=True)

    def _give_up(self, message: dict[str, Any], waiter: _Waiter) -> None:
        waiter.finish(error=McpTimeout("given up", unsure=waiter.sent))
        if waiter.sock is not None:
            try:
                waiter.sock.shutdown(socket.SHUT_RDWR)  # tells the server that nobody waits any more
            except OSError:
                log.debug("an MCP connection had closed already")

    def close(self) -> None:
        self._session = None
