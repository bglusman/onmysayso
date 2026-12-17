"""Minimal Ollama-compatible HTTP server (the subset HA's Ollama integration calls) in front of oMLX.

The oMLX bearer key comes from the environment (OMLX_API_KEY) and is never logged.
"""

from __future__ import annotations

import datetime
import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from ha_voice_shim.hermes import NOTICE, PRIVATE_NOTICE, HermesBackend, HermesError
from ha_voice_shim.translate import from_openai_response, new_user_text, to_openai_request

if TYPE_CHECKING:  # the fast path pulls in the librarian libs; the plain shim does not need them
    from ha_voice_shim.fastpath import FastPath, Turn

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


HERMES_ERRORS = (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, IndexError,
                 AttributeError, http.client.HTTPException, HermesError)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hermes answers on the first response: a redirect would re-send the bearer key to another place."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


# No ProxyHandler: the bearer key goes straight to HERMES_API_URL, never through an http(s)_proxy from the environment.
_HERMES_OPENER = urllib.request.OpenerDirector()
for _h in (_NoRedirect(), urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(), urllib.request.HTTPDefaultErrorHandler(),
           urllib.request.HTTPErrorProcessor()):
    _HERMES_OPENER.add_handler(_h)


def hermes_upstream(base: str, key: str | None, timeout: float = 15.0, model: str = "voice") -> Callable[[str], str]:
    """Ask Hermes's voice agent one question over its OpenAI-style API. ``base`` is the agent's API root (the site
    config supplies it, prefix included); the bearer key comes from the environment and is never logged."""
    def ask(question: str) -> str:
        h = {"Content-Type": "application/json"}
        if key:
            h["Authorization"] = f"Bearer {key}"
        body = {"model": model, "messages": [{"role": "user", "content": question}]}
        req = urllib.request.Request(f"{base.rstrip('/')}/v1/chat/completions", json.dumps(body).encode(), h)
        with _HERMES_OPENER.open(req, timeout=timeout) as r:
            content = json.load(r)["choices"][0]["message"]["content"]
        if not isinstance(content, str):  # a null or content-part list is not speakable: fall back
            raise ValueError("Hermes content is not text")
        return content
    return ask


MAX_SHIM_STEPS = 3  # LLM calls that may follow shim-run tools; the last one is offered no tools


def chat(body: dict[str, Any], upstream: Upstream, model: str, fast: FastPath | None = None,
         hermes: HermesBackend | None = None) -> dict[str, Any]:
    """Handle one Ollama /api/chat request; any upstream failure becomes a short spoken apology.

    With a fast path, a NEW user turn (the last message is a user message) is routed first and a confident skill is
    answered without the LLM. A request that carries tool results is the LLM's own follow-up and is never routed.

    A turn that starts with a Hermes trigger ("ask Hermes ...") goes to Hermes first, only when the fast path is on
    (its privacy rules decide: a private or off-the-record turn never leaves the house). If Hermes fails or is too slow,
    the turn continues as an ordinary turn with the trigger removed and the reply starts with a spoken notice."""
    messages = body.get("messages") or []
    note = hermes_ms = hermes_error = None
    if hermes is not None and fast is not None and (text := new_user_text(messages)):
        question = hermes.match(text)
        if question is not None and (fast.privacy.resolve(text) != "normal" or fast.mode == "local"):
            # Private, off-the-record, or a local-only install: nothing goes to Hermes; answer here and say so.
            hermes_error, note = "withheld", PRIVATE_NOTICE
            messages = [*messages[:-1], {**messages[-1], "content": question}]
            body = {**body, "messages": messages}
        elif question is not None:
            t0 = time.perf_counter()
            try:
                reply = hermes.answer(question)
            except Exception as e:  # noqa: BLE001 - any Hermes failure falls back to the local model; type logged
                hermes_error, note = type(e).__name__, NOTICE
                log.warning("hermes failed, using the local model: %s", hermes_error)
                messages = [*messages[:-1], {**messages[-1], "content": question}]
                body = {**body, "messages": messages}
            else:
                hermes_ms = (time.perf_counter() - t0) * 1000
                try:
                    fast.log_direct(text, messages, reply, backend="hermes", backend_ms=hermes_ms)
                except Exception as e:  # noqa: BLE001 - logging must never cost a turn; error logged
                    log.error("route log failed: %s: %s", type(e).__name__, e)
                return {"model": body.get("model", MODEL_NAME), "created_at": _now(),
                        "message": {"role": "assistant", "content": reply}, "done": True, "done_reason": "stop"}
            hermes_ms = (time.perf_counter() - t0) * 1000
    turn = None
    if fast is not None and (text := new_user_text(messages)):
        try:
            turn = fast.begin(text, messages)
        except Exception as e:  # noqa: BLE001 - the fast path must never cost a turn; error logged
            log.error("fast path failed, using the LLM: %s: %s", type(e).__name__, e)
    if turn is not None and hermes_error:
        turn.row["hermes_error"] = hermes_error
        if hermes_ms is not None:
            turn.row["hermes_ms"] = round(hermes_ms, 1)
    error = None
    llm_ms = None
    if turn is not None and turn.reply is not None:
        message = {"role": "assistant", "content": turn.reply}
    else:
        t0 = time.perf_counter()
        try:
            message = run_llm(body, upstream, model, fast, turn)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            log.warning("upstream failed: %s %s", type(e).__name__, getattr(e, "code", ""))
            message, error = {"role": "assistant", "content": UNAVAILABLE}, type(e).__name__
        llm_ms = (time.perf_counter() - t0) * 1000
    if not message.get("content", "").strip() and not message.get("tool_calls"):
        message = {"role": "assistant", "content": EMPTY}
    if note:
        message = {**message, "content": f"{note} {message.get('content', '')}".strip()}
    if fast is not None and turn is not None:
        fast.finish(turn, message.get("content") or "", llm_ms=llm_ms, error=error)
    return {"model": body.get("model", MODEL_NAME), "created_at": _now(), "message": message, "done": True,
            "done_reason": "stop"}


def run_llm(body: dict[str, Any], upstream: Upstream, model: str, fast: FastPath | None, turn: Turn | None) -> dict[str, Any]:
    """The LLM path: HA's tools (allowlisted) plus the shim's own read tools, which the shim runs and feeds back."""
    shim = fast.tools if fast is not None else None
    mode = fast.privacy.resolve(_last_user_text(body)) if fast is not None else "normal"
    req = {}
    if shim is not None:  # the timer tools only on a normal turn: private and off-the-record turns gain nothing
        from ha_voice_shim.allowlist import filter_tools
        ha_names = [(t.get("function") or {}).get("name", "") for t in filter_tools(body.get("tools"))]
        req = to_openai_request(body, model, shim_tools=shim.schemas_for(mode),
                                capabilities=shim.capabilities(mode, ha_names))
    else:
        req = to_openai_request(body, model)
    raw: dict[str, Any] = {}
    for step in range(MAX_SHIM_STEPS + 1):
        raw = upstream(req)
        msg = (raw.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        mine = [c for c in calls if shim is not None and (c.get("function") or {}).get("name") in shim.names]
        if not mine or step == MAX_SHIM_STEPS:
            break
        if len(mine) != len(calls):  # HA's tool calls win: the shim's own are dropped below
            break
        cid = turn.row["conversation_id"] if turn is not None else ""
        norm = [{"id": c.get("id") or f"shim_{step}_{i}", "type": "function", "function": c["function"]}
                for i, c in enumerate(calls)]
        req["messages"].append({"role": "assistant", "content": msg.get("content") or None, "tool_calls": norm})
        for c in norm:
            fn = c["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            out = shim.run(fn["name"], args, private=mode != "normal", no_store=mode == "off_the_record", turn_id=cid)
            req["messages"].append({"role": "tool", "tool_call_id": c["id"], "content": out})
        if step == MAX_SHIM_STEPS - 1:
            req.pop("tools", None)  # the last call has to answer
    if shim is not None:
        _strip_shim_calls(raw, shim.names)
    message = from_openai_response(raw)
    if os.environ.get("SHIM_DEBUG"):  # tool names only: never the household content of tool results
        log.info("debug: sent=%s reply_tools=%s", [(t.get("function") or {}).get("name") for t in body.get("tools") or []],
                 [c["function"]["name"] for c in message.get("tool_calls", [])])
    return message


def _last_user_text(body: dict[str, Any]) -> str:
    return next((str(m.get("content") or "") for m in reversed(body.get("messages") or []) if m.get("role") == "user"), "")


def _strip_shim_calls(raw: dict[str, Any], names: tuple[str, ...]) -> None:
    """Remove the shim's own tool calls from a reply before it is translated for HA (HA cannot run them)."""
    msg = ((raw.get("choices") or [{}])[0]).get("message") or {}
    if msg.get("tool_calls"):
        msg["tool_calls"] = [c for c in msg["tool_calls"] if (c.get("function") or {}).get("name") not in names]


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def make_handler(upstream: Upstream, model: str, fast: FastPath | None = None,
                 hermes: HermesBackend | None = None) -> type[BaseHTTPRequestHandler]:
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
                out = chat(body, upstream, model, fast, hermes)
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


def serve(host: str, port: int, upstream: Upstream, model: str, fast: FastPath | None = None,
          hermes: HermesBackend | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(upstream, model, fast, hermes))
