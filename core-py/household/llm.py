"""Abortable OpenAI-compatible streaming chat client built on ``onmysayso_tools.agent.OpenAIToolChat``.

Uses ``http.client`` so an in-flight streaming or hung HTTP request can be aborted immediately from another thread
via ``CancelHandle.abort()`` (shutting down the underlying socket and closing response and connection), allowing
``turn.cancel`` and ``turn_deadline_s`` timeouts to complete well under 200 ms without leaking blocked threads.
"""

from __future__ import annotations

from household.speech import SpeechFilter

import contextlib
from enum import StrEnum
import http.client
import json
import socket
import ssl
import threading
import time
import urllib.parse
from collections.abc import Iterator, Mapping
from typing import Any

from onmysayso_tools.agent import OpenAIToolChat, _args, _openai_msgs

from household.config import normalize_llm_base
from household.request_log import ModelCall, TurnTrace


class ErrorCategory(StrEnum):
    """Why an LLM request failed, independent of the endpoint."""

    AUTH = "auth"
    BAD_REQUEST = "bad_request"
    RATE_LIMITED = "rate_limited"
    SERVER = "server"
    TIMEOUT = "timeout"
    NETWORK = "network"
    UNKNOWN = "unknown"


_STATUS_CATEGORIES = {
    400: ErrorCategory.BAD_REQUEST,
    401: ErrorCategory.AUTH,
    403: ErrorCategory.AUTH,
    404: ErrorCategory.BAD_REQUEST,
    408: ErrorCategory.TIMEOUT,
    422: ErrorCategory.BAD_REQUEST,
    429: ErrorCategory.RATE_LIMITED,
}


def _category_for_status(status: int) -> ErrorCategory:
    if (cat := _STATUS_CATEGORIES.get(status)) is not None:
        return cat
    if 500 <= status < 600:
        return ErrorCategory.SERVER
    return ErrorCategory.UNKNOWN


def _category_for_exception(exc: BaseException) -> ErrorCategory:
    if isinstance(exc, TimeoutError):
        return ErrorCategory.TIMEOUT
    if isinstance(exc, (OSError, http.client.HTTPException)):
        return ErrorCategory.NETWORK
    return ErrorCategory.UNKNOWN


class BrainError(RuntimeError):
    """Raised when an LLM endpoint fails (HTTP error, connection error, invalid stream) so a turn ends with error."""

    def __init__(self, message: str, *, category: ErrorCategory = ErrorCategory.UNKNOWN) -> None:
        super().__init__(message)
        self.category = category


class TurnCancelled(Exception):
    """Raised inside the worker thread when a turn is cancelled or timed out."""


def _shutdown_sock(sock: socket.socket | None) -> None:
    if sock is None:
        return
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def _close_quietly(obj: Any) -> None:
    if obj is None:
        return
    with contextlib.suppress(OSError):
        obj.close()


class CancelHandle:
    """Thread-safe cancellation handle that aborts active HTTP connections and notifies listeners immediately."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._conns: list[http.client.HTTPConnection] = []
        self._resps: list[http.client.HTTPResponse] = []
        self._socks: list[socket.socket] = []
        self._listeners: list[threading.Event] = []
        self._children: list[CancelHandle] = []
        self.trace: TurnTrace | None = None  # set when this turn's model calls are saved for debugging

    def is_set(self) -> bool:
        return self._event.is_set()

    def add_listener(self, event: threading.Event) -> None:
        """Set ``event`` immediately when (or if already) this handle is aborted."""
        with self._lock:
            if self._event.is_set():
                event.set()
                return
            if event not in self._listeners:
                self._listeners.append(event)

    def remove_listener(self, event: threading.Event) -> None:
        """Stop notifying ``event`` on future aborts."""
        with self._lock:
            if event in self._listeners:
                self._listeners.remove(event)

    def add_child(self, child: CancelHandle) -> None:
        """Abort ``child`` immediately when (or if already) this handle is aborted."""
        with self._lock:
            if not self._event.is_set():
                if child not in self._children:
                    self._children.append(child)
                return
        child.abort()

    def remove_child(self, child: CancelHandle) -> None:
        """Stop forwarding future aborts to ``child``."""
        with self._lock:
            if child in self._children:
                self._children.remove(child)

    def register(
        self,
        *,
        conn: http.client.HTTPConnection | None = None,
        sock: socket.socket | None = None,
        resp: http.client.HTTPResponse | None = None,
    ) -> None:
        with self._lock:
            if self._event.is_set():
                _shutdown_sock(sock)
                _close_quietly(resp)
                _close_quietly(conn)
                raise TurnCancelled("turn cancelled")
            if conn is not None and conn not in self._conns:
                self._conns.append(conn)
            if sock is not None and sock not in self._socks:
                self._socks.append(sock)
            if resp is not None and resp not in self._resps:
                self._resps.append(resp)

    def unregister(
        self,
        *,
        conn: http.client.HTTPConnection | None = None,
        sock: socket.socket | None = None,
        resp: http.client.HTTPResponse | None = None,
    ) -> None:
        with self._lock:
            if conn is not None and conn in self._conns:
                self._conns.remove(conn)
            if sock is not None and sock in self._socks:
                self._socks.remove(sock)
            if resp is not None and resp in self._resps:
                self._resps.remove(resp)

    def abort(self) -> None:
        """Signal cancellation, notify listeners, and forcibly close every tracked socket/response/connection."""
        self._event.set()
        with self._lock:
            socks, resps, conns, listeners, children = (
                list(self._socks),
                list(self._resps),
                list(self._conns),
                list(self._listeners),
                list(self._children),
            )
            self._socks.clear()
            self._resps.clear()
            self._conns.clear()
            self._listeners.clear()
            self._children.clear()
        for ev in listeners:
            ev.set()
        for child in children:
            child.abort()
        for sock in socks:
            _shutdown_sock(sock)
        for resp in resps:
            _close_quietly(resp)
        for conn in conns:
            _close_quietly(conn)


class AbortableOpenAIToolChat(OpenAIToolChat):
    """``OpenAIToolChat`` subclass with ``/v1`` base normalization, explicit HTTP errors, and immediate abort."""

    def __init__(
        self,
        model: str,
        base: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        *,
        label_prefix: str = "local",
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> None:
        """``headers`` and ``body``: what this server wants besides the usual (None in ``body``: leave that field out)."""
        super().__init__(model=model, base=normalize_llm_base(base), api_key=api_key, timeout=timeout)
        self.name = f"{label_prefix}:{model}"
        self._headers, self._body = dict(headers or {}), dict(body or {})

    def _open_connection(self, parsed: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        host = parsed.hostname
        if not host:
            raise BrainError(f"{self.name}: invalid URL host")
        if parsed.scheme == "https":
            return http.client.HTTPSConnection(
                host, parsed.port or 443, timeout=self.timeout, context=ssl.create_default_context()
            )
        if parsed.scheme == "http":
            return http.client.HTTPConnection(host, parsed.port or 80, timeout=self.timeout)
        raise BrainError(f"{self.name}: unsupported URL scheme {parsed.scheme!r}")

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: CancelHandle | None = None,
        must_call_within: float | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """``must_call_within``: the model has to call one of ``tools``, in so many seconds. A server may not support that and
        refuse or ignore it."""
        if cancel is not None and cancel.is_set():
            raise TurnCancelled("turn cancelled")

        parsed = urllib.parse.urlsplit(self.base)
        path = f"{parsed.path.rstrip('/')}/v1/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _openai_msgs(messages),
            "stream": True,
            "max_tokens": 400,
            "temperature": 0.3,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body = {k: v for k, v in {**body, **self._body}.items() if v is not None}
        if tools:
            body["tools"] = tools
            if must_call_within is not None:
                body["tool_choice"] = "required"
        headers = {"Content-Type": "application/json", "Connection": "close", **self._headers}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        payload = json.dumps(body).encode("utf-8")
        trace = cancel.trace if cancel is not None else None
        saved: ModelCall | None = trace.start(model=self.name, url=self.base, body=payload.decode(), key=self.key) if trace is not None else None

        conn = self._open_connection(parsed)
        until = None if must_call_within is None else time.monotonic() + must_call_within
        if must_call_within is not None:
            conn.timeout = min(self.timeout, must_call_within)
        sock: socket.socket | None = None
        resp: http.client.HTTPResponse | None = None
        try:
            conn.connect()
            sock = conn.sock
            if cancel is not None:
                cancel.register(conn=conn, sock=sock)
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            if cancel is not None:
                cancel.register(conn=conn, sock=sock, resp=resp)
            if saved is not None:
                saved.status = resp.status
            if resp.status >= 400:
                problem = resp.read(1024)
                if saved is not None:
                    saved.other.append(problem.decode("utf-8", "replace"))
                raise BrainError(f"{self.name}: HTTP {resp.status}", category=_category_for_status(resp.status))

            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" not in ctype and "application/json" in ctype:
                raw = resp.read(2_000_000)
                if cancel is not None and cancel.is_set():
                    raise TurnCancelled("turn cancelled")
                data = json.loads(raw.decode("utf-8", "replace"))
                if saved is not None:
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    saved.heard(text=msg.get("content"), calls=msg.get("tool_calls"))
                    saved.other.append(raw.decode("utf-8", "replace"))
                yield from _yield_non_stream(data)
                return

            acc: dict[int, dict[str, Any]] = {}
            speech = SpeechFilter()
            complete = False
            while True:
                if cancel is not None and cancel.is_set():
                    raise TurnCancelled("turn cancelled")
                if until is not None and time.monotonic() > until:
                    raise BrainError(f"{self.name}: too slow to choose", category=ErrorCategory.TIMEOUT)
                line = resp.readline()
                if not line:
                    break
                if cancel is not None and cancel.is_set():
                    raise TurnCancelled("turn cancelled")
                s = line.decode("utf-8", "replace").strip()
                if not s.startswith("data:"):
                    continue
                chunk_raw = s[5:].strip()
                if chunk_raw == "[DONE]":
                    complete = True
                    break
                chunk = json.loads(chunk_raw)
                ch = chunk.get("choices") or [{}]
                if ch[0].get("finish_reason") is not None:
                    complete = True
                delta = ch[0].get("delta") or {}
                if saved is not None:
                    if delta.get("content") or delta.get("tool_calls"):
                        saved.heard(text=delta.get("content"), calls=delta.get("tool_calls"))
                        if chunk.get("usage"):  # some providers put the figures on a chunk that also says something
                            saved.other.append(json.dumps({"usage": chunk["usage"]}))
                    else:  # a finish reason, reasoning, usage or an error
                        saved.other.append(chunk_raw)
                if tok := delta.get("content"):
                    if spoken := speech.feed(tok):
                        yield "text", spoken
                for tc in delta.get("tool_calls") or []:
                    slot = acc.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
            if cancel is not None and cancel.is_set():
                raise TurnCancelled("turn cancelled")
            if not complete:
                raise BrainError(f"{self.name}: incomplete stream")
            if spoken := speech.feed("", final=True):
                yield "text", spoken
            if acc:
                yield "tool_calls", [
                    {"id": v["id"] or f"call_{i}", "name": v["name"], "args": _args(v["args"])}
                    for i, v in sorted(acc.items())
                ]
        except (TurnCancelled, BrainError) as e:
            if saved is not None:
                saved.end(f"{type(e).__name__}: {e}")
            raise
        except AttributeError:
            if cancel is not None and cancel.is_set():
                raise TurnCancelled("turn cancelled") from None
            raise
        except (OSError, http.client.HTTPException, ValueError) as e:
            if cancel is not None and cancel.is_set():
                raise TurnCancelled("turn cancelled") from None
            if saved is not None:
                saved.end(type(e).__name__)  # its text can quote the key: "Invalid header value b'Bearer ..."
            raise BrainError(f"{self.name}: {type(e).__name__}", category=_category_for_exception(e)) from e
        finally:
            if saved is not None and saved.total_ms is None:
                saved.end()
            if cancel is not None:
                cancel.unregister(conn=conn, sock=sock, resp=resp)
            _close_quietly(resp)
            _close_quietly(conn)


def _yield_non_stream(data: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    choices = data.get("choices") or []
    if not choices:
        return
    msg = choices[0].get("message") or {}
    if msg.get("content"):
        if spoken := SpeechFilter().feed(msg["content"], final=True):
            yield "text", spoken
    calls = [
        {"id": c.get("id") or f"call_{i}", "name": c["function"]["name"], "args": _args(c["function"].get("arguments"))}
        for i, c in enumerate(msg.get("tool_calls") or [])
    ]
    if calls:
        yield "tool_calls", calls
