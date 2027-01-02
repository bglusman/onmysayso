"""Abortable OpenAI-compatible streaming chat client built on ``onmysayso_tools.agent.OpenAIToolChat``.

Uses ``http.client`` so an in-flight streaming or hung HTTP request can be aborted immediately from another thread
via ``CancelHandle.abort()`` (shutting down the underlying socket and closing response and connection), allowing
``turn.cancel`` and ``turn_deadline_s`` timeouts to complete well under 200 ms without leaking blocked threads.
"""

from __future__ import annotations

from household.speech import SpeechFilter

import contextlib
from enum import StrEnum
import functools
import http.client
import json
import logging
import re
import socket
import ssl
import threading
import time
import urllib.parse
from collections.abc import Iterator, Mapping
from typing import Any

from onmysayso_client.settings import on_house_network
from onmysayso_tools.agent import OpenAIToolChat, _args, _openai_msgs

from household.config import normalize_llm_base
from household.request_log import ModelCall, TurnTrace

log = logging.getLogger("core_py.llm")

_PARAM_WORDS = r"(?:parameter|field|argument|key|input|option|propert(?:y|ies))(?:\(s\)|s)?"
_REJECTION_WORD = (
    r"(?:unknown|unrecognized|unsupported|not\s+supported|not\s+allowed|not\s+permitted|"
    r"invalid|unexpected|extra|disallowed|does\s+not\s+support)"
)
_REJECTION_RE = re.compile(rf"\b{_REJECTION_WORD}\b", re.IGNORECASE)
_OTHER_PARAM_RE = re.compile(r"\b(?:tool_choice|tools|messages|max_tokens|temperature)\b", re.IGNORECASE)


def _text_rejects_field(text: str, field_name: str) -> bool:
    """True only when ``text`` rejects ``field_name`` itself as unknown, unsupported, or invalid."""
    f = re.escape(field_name)
    patterns = (
        rf"\b(?:unknown|unrecognized|unsupported|invalid|unexpected|extra|disallowed)\s+(?:request\s+)?{_PARAM_WORDS}(?:\s+supplied|\s+not\s+permitted)?\s*[:=]?\s*['\"`]?{f}['\"`]?\b",
        rf"\b(?:unknown|unrecognized|unsupported|invalid|unexpected|extra|disallowed)\s+(?:value\s+for\s+)?['\"`]?{f}['\"`]?\b",
        rf"\bdoes\s+not\s+support\s+(?:the\s+)?(?:{_PARAM_WORDS}\s*(?:[:=]\s*\[[^\]\n]*)?)?['\"`]?{f}['\"`]?\b",
        rf"['\"`]?{f}['\"`]?\s+does\s+not\s+support\b",
        rf"['\"`]?{f}['\"`]?\s+(?:is|are)\s+(?:not\s+supported|not\s+allowed|not\s+permitted|unknown|unrecognized|unsupported|invalid|unexpected|disallowed)\b",
        rf"['\"`]?{f}['\"`]?\s*[:=]\s*(?:unknown|unrecognized|unsupported|invalid|unexpected|extra|disallowed)(?:\s+{_PARAM_WORDS})?\b",
        rf"\bextra\s+(?:inputs?|fields?)\s+(?:are\s+)?not\s+permitted\b.*['\"`]?{f}['\"`]?",
        rf"['\"`]?{f}['\"`]?\s*\n[ \t]*extra\s+(?:inputs?|fields?)\s+(?:are\s+)?not\s+permitted\b",
    )
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _rejected_thinking_fields(problem: bytes, sent_defaults: set[str]) -> frozenset[str]:
    """Thinking fields sent by default that a 400/422 response specifically rejects; empty for any real error."""
    if not sent_defaults:
        return frozenset()
    text = problem.decode("utf-8", "replace")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            param = err.get("param")
            if isinstance(param, str) and param:
                if param not in sent_defaults:
                    return frozenset()
                msg = err.get("message")
                if isinstance(msg, str) and msg and (_OTHER_PARAM_RE.search(msg) or not _REJECTION_RE.search(msg)):
                    return frozenset()
                return frozenset({param})
            if isinstance(err.get("message"), str):
                text = err["message"]
        elif isinstance(err, str):
            text = err
        elif isinstance(data.get("message"), str):
            text = data["message"]
        detail = data.get("detail")
        if isinstance(detail, list):
            loc_fields: set[str] = set()
            for item in detail:
                loc = item.get("loc") if isinstance(item, dict) else None
                if not (isinstance(loc, list) and loc and isinstance(loc[-1], str)):
                    return frozenset()
                if not (len(loc) == 1 or (len(loc) == 2 and loc[0] == "body")):
                    return frozenset()
                msg = item.get("msg") if isinstance(item, dict) else None
                if isinstance(msg, str) and msg and (_OTHER_PARAM_RE.search(msg) or not _REJECTION_RE.search(msg)):
                    return frozenset()
                loc_fields.add(loc[-1])
            if loc_fields:
                return frozenset(loc_fields) if loc_fields <= sent_defaults else frozenset()
        elif isinstance(detail, str):
            text = detail
    if _OTHER_PARAM_RE.search(text):
        return frozenset()
    return frozenset(f for f in sent_defaults if _text_rejects_field(text, f))


class ErrorCategory(StrEnum):
    """Why an LLM request failed, independent of the endpoint."""

    AUTH = "auth"
    BAD_REQUEST = "bad_request"
    QUOTA = "quota"
    RATE_LIMITED = "rate_limited"
    REGION = "region"
    REDIRECT = "redirect"
    SERVER = "server"
    TIMEOUT = "timeout"
    NETWORK = "network"
    UNKNOWN = "unknown"


_STATUS_CATEGORIES = {
    400: ErrorCategory.BAD_REQUEST,
    401: ErrorCategory.AUTH,
    402: ErrorCategory.QUOTA,
    403: ErrorCategory.AUTH,
    404: ErrorCategory.BAD_REQUEST,
    408: ErrorCategory.TIMEOUT,
    422: ErrorCategory.BAD_REQUEST,
    429: ErrorCategory.RATE_LIMITED,
}


def _error_fields(problem: bytes) -> tuple[str, str, str]:
    """Lowercased (code, type, message) from an OpenAI-style JSON error body, or empty strings."""
    try:
        data = json.loads(problem.decode("utf-8", "replace"))
    except ValueError:
        return "", "", ""
    if not isinstance(data, dict):
        return "", "", ""
    err = data.get("error")
    if isinstance(err, dict):
        return (
            str(err.get("code") or "").lower(),
            str(err.get("type") or "").lower(),
            str(err.get("message") or "").lower(),
        )
    if isinstance(err, str):
        return "", "", err.lower()
    return "", "", str(data.get("message") or "").lower()


def _category_for_error_body(problem: bytes) -> ErrorCategory:
    code, etype, msg = _error_fields(problem)
    text = f"{code} {etype} {msg}"
    if any(w in text for w in ("insufficient_quota", "quota", "credit", "billing")):
        return ErrorCategory.QUOTA
    if any(w in text for w in ("rate_limit", "too many requests")):
        return ErrorCategory.RATE_LIMITED
    if any(w in text for w in ("unsupported_country_region_territory", "country", "region", "territory")):
        return ErrorCategory.REGION
    if any(w in text for w in ("invalid_api_key", "unauthorized", "authentication")):
        return ErrorCategory.AUTH
    return ErrorCategory.SERVER


def _category_for_status(status: int, problem: bytes = b"") -> ErrorCategory:
    if 300 <= status < 400:
        return ErrorCategory.REDIRECT
    if status == 429:
        code, etype, msg = _error_fields(problem)
        text = f"{code} {etype} {msg}"
        if any(w in text for w in ("insufficient_quota", "quota", "credit", "billing")):
            return ErrorCategory.QUOTA
        return ErrorCategory.RATE_LIMITED
    if status == 403:
        code, etype, msg = _error_fields(problem)
        text = f"{code} {etype} {msg}"
        if any(w in text for w in ("unsupported_country_region_territory", "country", "region", "territory")):
            return ErrorCategory.REGION
        return ErrorCategory.AUTH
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


@functools.cache
def _tls_context() -> ssl.SSLContext:
    """The verifying context for every HTTPS model call. Building one reads the whole CA store, so it is built once:
    a changed CA store or ``SSL_CERT_FILE`` takes effect at the next start."""
    return ssl.create_default_context()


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
        private_capable: bool | None = None,
    ) -> None:
        """``headers`` and ``body``: what this server wants besides the usual (None in ``body``: leave that field out)."""
        super().__init__(model=model, base=normalize_llm_base(base), api_key=api_key, timeout=timeout)
        self.name = f"{label_prefix}:{model}"
        self._headers, self._body = dict(headers or {}), dict(body or {})
        self._private_capable = private_capable
        self._dropped_fields: set[str] = set()
        self._drop_lock = threading.Lock()

    def _is_private_endpoint(self, parsed: urllib.parse.SplitResult) -> bool:
        if self._private_capable is not None:
            return self._private_capable
        host = (parsed.hostname or "").strip()
        if not host or host.endswith("."):
            return False
        return on_house_network(self.base)

    def _default_thinking_body(self, parsed: urllib.parse.SplitResult) -> dict[str, Any]:
        host = (parsed.hostname or "").rstrip(".").lower()
        if (host == "opencode.ai" or host.endswith(".opencode.ai")) and "deepseek" in self.model.lower():
            return {"thinking": {"type": "disabled"}}
        if self._is_private_endpoint(parsed):
            return {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
        return {"reasoning_effort": "none"}

    def _open_connection(self, parsed: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        host = parsed.hostname
        if not host:
            raise BrainError(f"{self.name}: invalid URL host")
        if parsed.scheme == "https":
            return http.client.HTTPSConnection(host, parsed.port or 443, timeout=self.timeout, context=_tls_context())
        if parsed.scheme == "http":
            return http.client.HTTPConnection(host, parsed.port or 80, timeout=self.timeout)
        raise BrainError(f"{self.name}: unsupported URL scheme {parsed.scheme!r}")

    def probe(self) -> str | None:
        """Send a minimal request through ``chat`` so ``endpoint.py --check`` catches rejected models or bodies.

        Returns a problem string when the server answers with an error, or ``None`` when accepted or unreachable.
        """
        cancel = CancelHandle()
        try:
            for _ in self.chat([{"role": "user", "content": "ok"}], [], cancel=cancel):
                break
        except TurnCancelled:
            return None
        except BrainError as exc:
            if exc.category in (ErrorCategory.NETWORK, ErrorCategory.TIMEOUT):
                log.warning("%s could not be checked: %s", self.name, exc.category)
                return None
            return str(exc)
        except (OSError, http.client.HTTPException) as exc:
            log.warning("%s could not be checked: %s", self.name, type(exc).__name__)
            return None
        finally:
            cancel.abort()
        return None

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
        until = None if must_call_within is None else time.monotonic() + must_call_within
        headers = {"Content-Type": "application/json", "Connection": "close", **self._headers}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        trace = cancel.trace if cancel is not None else None
        pending_drop: set[str] = set()

        max_attempts = len(self._default_thinking_body(parsed)) + 1

        for attempt in range(max_attempts):
            if cancel is not None and cancel.is_set():
                raise TurnCancelled("turn cancelled")
            defaults = self._default_thinking_body(parsed)
            with self._drop_lock:
                for field_name in self._dropped_fields:
                    defaults.pop(field_name, None)
            for field_name in pending_drop:
                defaults.pop(field_name, None)
            sent_defaults = {k for k in defaults if k not in self._body}
            body: dict[str, Any] = {
                "model": self.model,
                "messages": _openai_msgs(messages),
                "stream": True,
                "max_tokens": 400,
                "temperature": 0.3,
                **defaults,
            }
            body = {k: v for k, v in {**body, **self._body}.items() if v is not None}
            if tools:
                body["tools"] = tools
                if must_call_within is not None:
                    body["tool_choice"] = "required"
            payload = json.dumps(body).encode("utf-8")
            saved: ModelCall | None = (
                trace.start(model=self.name, url=self.base, body=payload.decode(), key=self.key) if trace is not None else None
            )

            conn = self._open_connection(parsed)
            if until is not None:
                remaining = until - time.monotonic()
                if remaining <= 0:
                    _close_quietly(conn)
                    if saved is not None:
                        saved.end("BrainError: too slow to choose")
                    raise BrainError(f"{self.name}: too slow to choose", category=ErrorCategory.TIMEOUT)
                conn.timeout = min(self.timeout, remaining)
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
                if 300 <= resp.status < 400:
                    raise BrainError(f"{self.name}: HTTP {resp.status}", category=ErrorCategory.REDIRECT)
                if resp.status >= 400:
                    problem = resp.read(2048)
                    if saved is not None:
                        saved.other.append(problem.decode("utf-8", "replace"))
                    if attempt < max_attempts - 1 and resp.status in (400, 422) and sent_defaults:
                        rejected = _rejected_thinking_fields(problem, sent_defaults)
                        if rejected:
                            pending_drop.update(rejected)
                            log.info("%s: server rejected %s (HTTP %d); retrying without it",
                                     self.name, ", ".join(sorted(rejected)), resp.status)
                            if saved is not None:
                                saved.end(f"retrying without {', '.join(sorted(rejected))}")
                            continue
                    raise BrainError(f"{self.name}: HTTP {resp.status}", category=_category_for_status(resp.status, problem))

                if pending_drop and not (cancel is not None and cancel.is_set()):
                    with self._drop_lock:
                        self._dropped_fields.update(pending_drop)
                    pending_drop.clear()

                ctype = (resp.getheader("Content-Type") or "").lower()
                if "text/event-stream" not in ctype and "application/json" in ctype:
                    raw = resp.read(2_000_000)
                    if cancel is not None and cancel.is_set():
                        raise TurnCancelled("turn cancelled")
                    data = json.loads(raw.decode("utf-8", "replace"))
                    if isinstance(data, dict) and data.get("error"):
                        if saved is not None:
                            saved.other.append(raw.decode("utf-8", "replace"))
                        raise BrainError(f"{self.name}: error in response body", category=_category_for_error_body(raw))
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
                    if isinstance(chunk, dict) and chunk.get("error"):
                        if saved is not None:
                            saved.other.append(chunk_raw)
                        raise BrainError(f"{self.name}: error in stream",
                                         category=_category_for_error_body(chunk_raw.encode("utf-8", "replace")))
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
                return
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
