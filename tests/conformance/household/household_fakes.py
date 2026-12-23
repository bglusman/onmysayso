"""In-process deterministic HTTP fakes for the household conformance suite.

Only the Python standard library is used. Each fake runs a ``ThreadingHTTPServer`` in a daemon thread on
``127.0.0.1`` with an ephemeral port, records every request in a thread-safe ``.requests`` list, and shuts down
cleanly via ``.stop()``.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

FAKE_HA_TOKEN = "fake-ha-token-not-a-secret"
BURST_WORDS = 400  # "word burst": more one-word deltas than a 15 ms-per-delta reader can drain in a 3 s turn

_TIMER_RE = re.compile(r"\b(\d+)\s+seconds?\s+timer\b|\btimer\s+for\s+(\d+)\s+seconds?\b", re.IGNORECASE)
_REMEMBER_RE = re.compile(r"\bremember\s+that\s+(.+)", re.IGNORECASE)
_SERVICE_RE = re.compile(r"^/api/services/([^/]+)/([^/]+)$")
# `[call:NAME]` in the user text makes the fake model call tool NAME whether or not it was offered (empty arguments). It
# is how the model-vector runner exercises dispatch: a core must refuse a tool its decision does not allow even when
# the model asks for it.
_CALL_RE = re.compile(r"\[call:([A-Za-z0-9_]+)\]")


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], owner: _BaseFake) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler_cls)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class _BaseFake:
    """Lifecycle and thread-safe request recording shared by the HTTP fakes."""

    _handler_cls: type[BaseHTTPRequestHandler]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._httpd: _HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def url(self) -> str:
        if self.port <= 0:
            raise RuntimeError("fake server has not been started")
        return f"http://127.0.0.1:{self.port}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    def _record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._requests.append(entry)

    def clear(self) -> None:
        with self._lock:
            self._requests.clear()

    def start(self) -> _BaseFake:
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        httpd = _HTTPServer(self._handler_cls, self)
        self._httpd = httpd
        self.port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread = thread
        thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        httpd, self._httpd = self._httpd, None
        thread, self._thread = self._thread, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)
        self.port = 0

    def __enter__(self) -> _BaseFake:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


class _QuietHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _HTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _read_body_bytes(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            while True:
                size_line = self.rfile.readline()
                if not size_line:
                    break
                size = int(size_line.split(b";", 1)[0].strip(), 16)
                if size == 0:
                    # consume trailing CRLF / headers
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(chunks)
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return b""
        length = int(raw_len)
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> Any:
        raw = self._read_body_bytes()
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except OSError:
            pass

    def _send_json(self, status: int, obj: Any) -> None:
        self._send_bytes(status, "application/json", json.dumps(obj).encode("utf-8"))


# ---------------------------------------------------------------------------------------------- FakeLLM


def _extract_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and isinstance(item.get("text"), str)]
        return "".join(parts)
    return ""


def _tool_names(raw_tools: Any) -> list[str]:
    if not isinstance(raw_tools, list):
        return []
    names: list[str] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        name = fn.get("name") if isinstance(fn, dict) else item.get("name")
        if isinstance(name, str):
            names.append(name)
    return names


def _last_user_and_tool_state(messages: Any) -> tuple[str, bool]:
    if not isinstance(messages, list):
        return "", False
    last_user_idx = -1
    user_text = ""
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user_idx = idx
            user_text = _extract_content(msg.get("content"))
    has_tool_result = last_user_idx >= 0 and any(
        isinstance(msg, dict) and msg.get("role") == "tool" for msg in messages[last_user_idx + 1 :]
    )
    return user_text, has_tool_result


def _decide_tool_call(user_text: str, tools: set[str]) -> tuple[str, dict[str, Any]] | None:
    forced = _CALL_RE.search(user_text)
    if forced is not None:
        return forced.group(1), {}
    lower = user_text.lower()
    if "turn on the office light" in lower and "office_light" in tools:
        return "office_light", {"on": True}
    if "turn off the office light" in lower and "office_light" in tools:
        return "office_light", {"on": False}
    if "set_timer" in tools:
        m = _TIMER_RE.search(user_text)
        if m is not None:
            seconds = int(m.group(1) or m.group(2))
            return "set_timer", {"seconds": seconds, "label": "tea"}
    if "remember" in tools:
        m = _REMEMBER_RE.search(user_text)
        if m is not None:
            return "remember", {"fact": m.group(1).strip()}
    return None


def _sse_data(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode("utf-8")


class _FakeLLMHandler(_QuietHandler):
    def do_GET(self) -> None:
        self._handle_unknown("GET")

    def do_PUT(self) -> None:
        self._handle_unknown("PUT")

    def do_DELETE(self) -> None:
        self._handle_unknown("DELETE")

    def _handle_unknown(self, method: str) -> None:
        path = urlsplit(self.path).path
        body = self._read_json()
        owner = self.server.owner
        assert isinstance(owner, FakeLLM)
        owner._record({
            "method": method,
            "path": path,
            "body": body,
            "time": time.monotonic(),
            "messages": [],
            "tools": [],
        })
        self._send_json(404, {"error": {"message": f"unknown path {path}"}})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path != "/v1/chat/completions":
            self._handle_unknown("POST")
            return
        body = self._read_json()
        owner = self.server.owner
        assert isinstance(owner, FakeLLM)
        body_dict = body if isinstance(body, dict) else {}
        messages = body_dict.get("messages") if isinstance(body_dict.get("messages"), list) else []
        tools = _tool_names(body_dict.get("tools"))
        owner._record({
            "method": "POST",
            "path": path,
            "body": body,
            "time": time.monotonic(),
            "messages": messages,
            "tools": tools,
        })
        model = str(body_dict.get("model") or "stub")
        stream = bool(body_dict.get("stream", False))
        user_text, has_tool_result = _last_user_and_tool_state(messages)
        lower = user_text.lower()

        if "[fail]" in lower:
            self._send_json(500, {"error": {"message": f"{owner.name} forced failure", "type": "server_error"}})
            return

        if "[hang]" in lower:
            self.close_connection = True
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline and not owner._stop_event.is_set():
                owner._stop_event.wait(0.1)
            return

        if has_tool_result:
            self._reply_text(model, f"{owner.name} heard: {user_text} Done.", stream=stream)
            return

        tool_call = _decide_tool_call(user_text, set(tools))
        if tool_call is not None:
            tool_name, tool_args = tool_call
            call_id = owner._next_call_id()
            self._reply_tool_call(model, call_id, tool_name, tool_args, stream=stream)
            return

        if "long story" in lower:
            self._reply_long_story(model, stream=stream)
            return

        if "word burst" in lower:
            self._reply_burst(model, stream=stream)
            return

        self._reply_text(model, f"{owner.name} heard: {user_text}", stream=stream)

    def _begin_sse(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _reply_text(self, model: str, text: str, *, stream: bool) -> None:
        now = int(time.time())
        if not stream:
            self._send_json(200, {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": now,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
            return
        self._begin_sse()
        chunks = [
            _sse_data({
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
            }),
            _sse_data({
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }),
            b"data: [DONE]\n\n",
        ]
        try:
            for frame in chunks:
                self.wfile.write(frame)
                self.wfile.flush()
        except OSError:
            pass

    def _reply_tool_call(
        self, model: str, call_id: str, name: str, args: dict[str, Any], *, stream: bool
    ) -> None:
        now = int(time.time())
        args_json = json.dumps(args)
        if not stream:
            self._send_json(200, {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": now,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args_json},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
            return
        self._begin_sse()
        frame = _sse_data({
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": now,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_json},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        })
        try:
            self.wfile.write(frame)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            pass

    def _reply_burst(self, model: str, *, stream: bool) -> None:
        """``BURST_WORDS`` one-word deltas written back to back: a fast local model, or a buffered upstream."""
        words = [f"w{i} " for i in range(BURST_WORDS)]
        if not stream:
            self._reply_text(model, "".join(words), stream=False)
            return
        now = int(time.time())
        self._begin_sse()
        frames = [
            _sse_data({
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}],
            })
            for w in words
        ]
        frames.append(_sse_data({
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": now,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }))
        frames.append(b"data: [DONE]\n\n")
        try:
            self.wfile.write(b"".join(frames))
            self.wfile.flush()
        except OSError:
            pass

    def _reply_long_story(self, model: str, *, stream: bool) -> None:
        owner = self.server.owner
        assert isinstance(owner, FakeLLM)
        if not stream:
            self._reply_text(model, " ".join(f"word{i}" for i in range(60)), stream=False)
            return
        now = int(time.time())
        self._begin_sse()
        for i in range(60):
            if owner._stop_event.is_set():
                return
            if i > 0 and owner._stop_event.wait(0.1):
                return
            delta: dict[str, Any] = {"content": f"word{i} "}
            if i == 0:
                delta["role"] = "assistant"
            frame = _sse_data({
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            })
            try:
                self.wfile.write(frame)
                self.wfile.flush()
            except OSError:
                if not owner._stop_event.is_set():
                    owner._record_abort()
                return
        done_frames = [
            _sse_data({
                "id": "chatcmpl-stub",
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }),
            b"data: [DONE]\n\n",
        ]
        try:
            for frame in done_frames:
                self.wfile.write(frame)
                self.wfile.flush()
        except OSError:
            if not owner._stop_event.is_set():
                owner._record_abort()


class FakeLLM(_BaseFake):
    """Deterministic OpenAI-compatible chat completions fake."""

    _handler_cls = _FakeLLMHandler

    def __init__(self, name: str = "STUB-BRAIN") -> None:
        super().__init__()
        self.name = name
        self._aborted = 0
        self._call_seq = 0

    @property
    def aborted(self) -> int:
        with self._lock:
            return self._aborted

    def _record_abort(self) -> None:
        with self._lock:
            self._aborted += 1

    def _next_call_id(self) -> str:
        with self._lock:
            self._call_seq += 1
            return f"call_stub_{self._call_seq}"

    def clear(self) -> None:
        with self._lock:
            self._requests.clear()
            self._aborted = 0


# ---------------------------------------------------------------------------------------------- FakeHA


class _FakeHAHandler(_QuietHandler):
    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def _handle(self, method: str) -> None:
        path = urlsplit(self.path).path
        body = self._read_json()
        authorized = self.headers.get("Authorization") == f"Bearer {FAKE_HA_TOKEN}"
        owner = self.server.owner
        assert isinstance(owner, FakeHA)
        owner._record({
            "method": method,
            "path": path,
            "body": body,
            "time": time.monotonic(),
            "authorized": authorized,
        })
        if not authorized:
            self._send_json(401, {"message": "Unauthorized"})
            return
        if method == "POST" and _SERVICE_RE.match(path):
            self._send_json(200, [])
            return
        if method == "GET" and path == "/api/states":
            self._send_json(200, [])
            return
        if method == "GET" and path.startswith("/api/states/"):
            entity = path[len("/api/states/") :]
            if entity and "/" not in entity:
                self._send_json(200, {"entity_id": entity, "state": "off", "attributes": {}})
                return
        if method == "POST" and path == "/api/template":
            self._send_bytes(200, "text/plain; charset=utf-8", b"[]")
            return
        self._send_json(404, {"message": f"Not found: {path}"})


class FakeHA(_BaseFake):
    """Deterministic Home Assistant REST fake."""

    _handler_cls = _FakeHAHandler
