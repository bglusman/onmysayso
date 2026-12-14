"""Minimal Ollama-compatible HTTP server (the subset HA's Ollama integration calls) in front of oMLX.

The oMLX bearer key comes from the environment (OMLX_API_KEY) and is never logged.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ha_voice_shim.translate import from_openai_response, to_openai_request

log = logging.getLogger("ha_voice_shim")
MODEL_NAME = "librarian"
UNAVAILABLE = "Sorry, my thinking brain is not answering right now."
MAX_BODY = 4_000_000
EMPTY = "Sorry, I did not catch an answer to that."


class BadBody(ValueError):
    pass


Upstream = Callable[[dict[str, Any]], dict[str, Any]]


def omlx_upstream(base: str, key: str | None, timeout: float = 45.0) -> Upstream:
    def call(body: dict[str, Any]) -> dict[str, Any]:
        h = {"Content-Type": "application/json"}
        if key:
            h["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{base.rstrip('/')}/v1/chat/completions", json.dumps(body).encode(), h)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    return call


def chat(body: dict[str, Any], upstream: Upstream, model: str) -> dict[str, Any]:
    """Handle one Ollama /api/chat request; any upstream failure becomes a short spoken apology."""
    try:
        req = to_openai_request(body, model)
        raw = upstream(req)
        message = from_openai_response(raw)
        if os.environ.get("SHIM_DEBUG"):  # tool names only: never the household content of tool results
            log.info("debug: sent=%s reply_tools=%s", [(t.get("function") or {}).get("name") for t in body.get("tools") or []],
                     [c["function"]["name"] for c in message.get("tool_calls", [])])
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        log.warning("upstream failed: %s %s", type(e).__name__, getattr(e, "code", ""))
        message = {"role": "assistant", "content": UNAVAILABLE}
    if not message.get("content", "").strip() and not message.get("tool_calls"):
        message = {"role": "assistant", "content": EMPTY}
    return {"model": body.get("model", MODEL_NAME), "created_at": _now(), "message": message, "done": True,
            "done_reason": "stop"}


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def make_handler(upstream: Upstream, model: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj: Any, status: int = 200, ndjson: bool = False) -> None:
            data = (json.dumps(obj) + ("\n" if ndjson else "")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/x-ndjson" if ndjson else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict[str, Any]:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                raise BadBody
            try:
                d = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return {}
            return d if isinstance(d, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/tags":
                self._send({"models": [{"name": MODEL_NAME, "model": MODEL_NAME, "modified_at": _now(), "size": 0,
                                        "digest": "librarian-shim", "details": {}}]})
            elif self.path in ("/", "/api/version"):
                self._send({"version": "0.6.0"})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._body()
            except BadBody:
                self._send({"error": "bad request body"}, 400)
                return
            if self.path == "/api/chat":
                out = chat(body, upstream, model)
                self._send(out, ndjson=bool(body.get("stream", True)))
            elif self.path == "/api/show":
                self._send({"details": {}, "model_info": {}, "capabilities": ["completion", "tools"]})
            elif self.path == "/api/pull":
                self._send({"status": "success"}, ndjson=bool(body.get("stream", True)))
            else:
                self._send({"error": "not found"}, 404)

        def log_message(self, fmt: str, *args: Any) -> None:  # no request bodies, no headers
            log.info("%s %s", self.command, self.path)

    return Handler


def serve(host: str, port: int, upstream: Upstream, model: str) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(upstream, model))
