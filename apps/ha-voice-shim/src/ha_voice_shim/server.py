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

from onmysayso_voice.speakerid.access import ALL as _ALL
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, IdentityConfig, TurnAccess, device_access

from ha_voice_shim.allowlist import READ_ONLY_TOOLS, STATE_CHANGING_TOOLS
from ha_voice_shim.identity import acts_as_device_owner
from ha_voice_shim.hermes import NOTICE, PRIVATE_NOTICE, HermesBackend, HermesError
from ha_voice_shim.skills import ROOM_SHIM_TOOLS
from ha_voice_shim.translate import from_openai_response, new_user_text, to_openai_request

if TYPE_CHECKING:  # the fast path pulls in the onmysayso libs; the plain shim does not need them
    from ha_voice_shim.fastpath import FastPath, Turn
    from ha_voice_shim.identity import IdentityRuntime

log = logging.getLogger("ha_voice_shim")
MODEL_NAME = "sayso"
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

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002 - urllib override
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


# HA's own context tool returns the state of EVERY exposed entity (locks, alarm, cameras, people), so it bypasses the
# onmysayso_tools read denylist for guests and children: only a turn the device itself makes an adult is offered it.
OWNER_ONLY_TOOLS: frozenset[str] = frozenset({"homeassistant__GetLiveContext"})
MAX_SHIM_STEPS = 3  # LLM calls that may follow shim-run tools; the last one is offered no tools


def chat(body: dict[str, Any], upstream: Upstream, model: str, fast: FastPath | None = None,
         hermes: HermesBackend | None = None, *, actuate: bool = True,
         identity: IdentityRuntime | None = None, profile: Any = None) -> dict[str, Any]:
    """Handle one Ollama /api/chat request; any upstream failure becomes a short spoken apology.

    With a fast path, a NEW user turn (the last message is a user message) is routed first and a confident skill is
    answered without the LLM. A request that carries tool results is the LLM's own follow-up and is never routed.

    A turn that starts with a Hermes trigger ("ask Hermes ...") goes to Hermes first, only when the fast path is on
    (its privacy rules decide: a private or off-the-record turn never leaves the house). If Hermes fails or is too slow,
    the turn continues as an ordinary turn with the trigger removed and the reply starts with a spoken notice."""
    messages = body.get("messages") or []
    note = hermes_ms = hermes_error = None
    # Identity first: the tier is decided BEFORE any logging, hosted call, tool or memory use, and the conversation
    # is cut to what that tier may see (a child's follow-up never carries an adult's earlier turns). None = identity off.
    access: TurnAccess | None = None
    ident = fast.identity if fast is not None else identity
    if ident is not None and ident.active:  # no messages at all resolves as an unknown voice, never as no identity
        # A request carrying tool results is the same turn's follow-up: it keeps that turn's tier (HA re-sends its full
        # tool list and the whole history), and a follow-up whose turn is not known is restricted, never unrestricted.
        # This holds with the fast path off too: the tier never depends on the router.
        access = ident.access_for(messages, new_user_text(messages))
        messages = ident.cut_context(access, messages)[0]
        tools = body.get("tools")
        if not access.allows(Cap.DEVICE_CONTROL) and tools:  # this tier is offered the read-only HA tools only
            tools = [t for t in tools if (t.get("function") or {}).get("name") in READ_ONLY_TOOLS]
        if tools and not acts_as_device_owner(access):  # HA's context tool reads every exposed entity: owner only
            tools = [t for t in tools if (t.get("function") or {}).get("name") not in OWNER_ONLY_TOOLS]
        body = {**body, "messages": messages, **({"tools": tools} if tools is not None else {})}
    if not actuate:  # a room turn: the transport's profile may only LOWER what the turn may do
        base = access if access is not None else device_access(ident.cfg if ident is not None else IdentityConfig())
        access = room_access(base, profile)
    if access is not None and ident is not None and (text := new_user_text(messages)):
        refused = _refuse_directive(ident, access, text)
        if refused is not None:
            if fast is not None:
                try:
                    fast.log_direct(text, messages, refused, backend="gate", backend_ms=0.0, access=access, room=not actuate)
                except Exception as e:  # noqa: BLE001 - logging must never cost a turn; error logged
                    log.error("route log failed: %s: %s", type(e).__name__, e)
            return {"model": body.get("model", MODEL_NAME), "created_at": _now(),
                    "message": {"role": "assistant", "content": refused}, "done": True, "done_reason": "stop"}
    if hermes is not None and fast is not None and (text := new_user_text(messages)):
        question = hermes.match(text)
        # Hermes is a hosted agent: only a turn the device itself makes an adult reaches it (not a voice raise, not a lower tier)
        hosted_ok = access is None or (access.allows(Cap.HOSTED_MODELS) and acts_as_device_owner(access))
        if question is not None and (fast.privacy.resolve(text) != "normal" or fast.mode == "local" or not hosted_ok):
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
                    fast.log_direct(text, messages, reply, backend="hermes", backend_ms=hermes_ms, access=access)
                except Exception as e:  # noqa: BLE001 - logging must never cost a turn; error logged
                    log.error("route log failed: %s: %s", type(e).__name__, e)
                return {"model": body.get("model", MODEL_NAME), "created_at": _now(),
                        "message": {"role": "assistant", "content": reply}, "done": True, "done_reason": "stop"}
            hermes_ms = (time.perf_counter() - t0) * 1000
    turn = None
    if fast is not None and (text := new_user_text(messages)):
        try:
            turn = fast.begin(text, messages, actuate=actuate, access=access)
        except Exception as e:  # noqa: BLE001 - the fast path must never cost a turn; error logged
            log.error("fast path failed, using the LLM: %s: %s", type(e).__name__, e)
    if turn is not None and hermes_error:
        turn.row["hermes_error"] = hermes_error
        if hermes_ms is not None:
            turn.row["hermes_ms"] = round(hermes_ms, 1)
    error = None
    llm_ms = None
    message: dict[str, Any]
    if turn is not None and turn.reply is not None:
        message = {"role": "assistant", "content": turn.reply}
    else:
        t0 = time.perf_counter()
        try:
            message = run_llm(body, upstream, model, fast, turn, room=not actuate, access=access)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            log.warning("upstream failed: %s %s", type(e).__name__, getattr(e, "code", ""))
            message, error = {"role": "assistant", "content": UNAVAILABLE}, type(e).__name__
        llm_ms = (time.perf_counter() - t0) * 1000
    if access is not None and not acts_as_device_owner(access) and message.get("tool_calls"):
        # HA would run its context tool, which reads domains the guest and child read denylist protects
        message = {**message, "tool_calls": [c for c in message["tool_calls"]
                                             if (c.get("function") or {}).get("name") not in OWNER_ONLY_TOOLS]}
        if not message["tool_calls"]:
            message.pop("tool_calls")
    if access is not None and not access.allows(Cap.DEVICE_CONTROL) and message.get("tool_calls"):
        # A model that names a state-changing tool the tier was not offered does not get it through
        message = {**message, "tool_calls": [c for c in message["tool_calls"]
                                             if (c.get("function") or {}).get("name") not in STATE_CHANGING_TOOLS]}
        if not message["tool_calls"]:
            message.pop("tool_calls")
    if not message.get("content", "").strip() and not message.get("tool_calls"):
        message = {"role": "assistant", "content": EMPTY}
    if note:
        message = {**message, "content": f"{note} {message.get('content', '')}".strip()}
    if fast is not None and turn is not None:
        fast.finish(turn, message.get("content") or "", llm_ms=llm_ms, error=error)
    return {"model": body.get("model", MODEL_NAME), "created_at": _now(), "message": message, "done": True,
            "done_reason": "stop"}


def room_access(base: TurnAccess, profile: Any) -> TurnAccess:
    """A room request names the profile of the account that spoke (the ``user`` field of the OpenAI request, set by the voice
    transport from its ceiling and any voice result). It can only lower the turn: ``base`` (the identity layer's access, or the
    device default) is intersected with the named profile. A missing, non-string or unknown name is the ``unknown`` profile
    (never the device default), and a name that would raise the base changes nothing."""
    name = profile.strip().lower() if isinstance(profile, str) else ""
    lowered = base.lower_to(name if name in PROFILES else "unknown", "request_profile", None, "room_profile")
    # A room is a shared channel: never more than a shared device may do (no high-harm capability), whoever spoke.
    return TurnAccess(lowered.profile, lowered.caps & DeviceProfile.SHARED.ceiling, DeviceProfile.SHARED, lowered.basis, None,
                      lowered.reason)


DIRECTIVE_REFUSED = "Sorry, I can't change that from here."


def _refuse_directive(ident: IdentityRuntime, access: TurnAccess, text: str) -> str | None:
    """A spoken "use Gemini" or "tell everyone" loosens privacy: it needs a certain adult from the DEVICE or a second
    factor, so a child, guest, household or voice-raised turn is told no. None: nothing is refused."""
    from onmysayso_voice.speakerid.gate import authorize, classify_directives
    for action in sorted(classify_directives(text), key=lambda a: a.value):
        if not authorize(access, action, ident.factor, device=ident.device).allowed:
            return DIRECTIVE_REFUSED
    return None


ROOM_NOTE = (" This is a live voice room, not a home-control session: you have no tools to change devices here, so "
             "if asked to, say briefly that you cannot from this room.")


def _text(content: Any) -> str:
    """OpenAI message content is a string or a list of parts; keep the text parts."""
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def openai_chat(body: dict[str, Any], upstream: Upstream, model: str, fast: FastPath | None = None,
                identity: IdentityRuntime | None = None) -> dict[str, Any]:
    """Handle one OpenAI /v1/chat/completions request (the LiveKit agent's LLM entry point).

    Same router fast path and apology handling as ``chat``; no HA tools are offered or returned and the router's
    device skills are declined (a room session never actuates devices); tools in the request are ignored."""
    messages = [{"role": m["role"], "content": _text(m.get("content"))} for m in body.get("messages") or []
                if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")]
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] += ROOM_NOTE
    else:
        messages.insert(0, {"role": "system", "content": ROOM_NOTE.strip()})
    out = chat({"messages": messages}, upstream, model, fast, actuate=False, identity=identity, profile=body.get("user"))
    text = (out["message"].get("content") or "").strip() or EMPTY
    return {"id": f"chatcmpl-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model") or MODEL_NAME,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def sse_chunks(completion: dict[str, Any]) -> bytes:
    """One content chunk, a stop chunk and [DONE]: the whole reply is already known (the router or one LLM call)."""
    base = {"id": completion["id"], "object": "chat.completion.chunk", "created": completion["created"],
            "model": completion["model"]}
    text = completion["choices"][0]["message"]["content"]
    parts = [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
             {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    return ("".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n").encode()


def run_llm(body: dict[str, Any], upstream: Upstream, model: str, fast: FastPath | None, turn: Turn | None,
            *, room: bool = False, access: TurnAccess | None = None) -> dict[str, Any]:
    """The LLM path: HA's tools (allowlisted) plus the shim's own read tools, which the shim runs and feeds back.
    ``access``: the tier of a tool-result follow-up (no ``turn``); a new turn's own tier is ``turn.access``."""
    shim = fast.tools if fast is not None else None
    access = turn.access if turn is not None else access
    mode = fast.privacy.resolve(_last_user_text(body)) if fast is not None else "normal"
    if access is not None and mode == "normal":
        mode = access.privacy_floor  # text may only tighten the tier's floor, never loosen it
    if room and mode == "normal":
        mode = "private"  # a room has no per-person identity: its turns are never normal
    # A room is offered, and may run, only the stateless read-only tools (no memory, no timers, no device tools).
    runnable = tuple(n for n in shim.names if not room or n in ROOM_SHIM_TOOLS) if shim is not None else ()
    if access is not None:  # a tool the tier lacks the capability for is neither offered nor run
        from ha_voice_shim.identity import TOOL_CAP
        runnable = tuple(n for n in runnable if access.allows(TOOL_CAP.get(n, _ALL)))
    req = {}
    if shim is not None:  # the timer tools only on a normal turn: private and off-the-record turns gain nothing
        from ha_voice_shim.allowlist import filter_tools
        schemas = [s for s in shim.schemas_for(mode) if s["function"]["name"] in runnable]
        if room:  # the capabilities text would name tools a room does not have
            req = to_openai_request(body, model, shim_tools=schemas)
        else:
            ha_names = [(t.get("function") or {}).get("name", "") for t in filter_tools(body.get("tools"))]
            req = to_openai_request(body, model, shim_tools=schemas,
                                    capabilities=shim.capabilities(mode, ha_names, allowed=runnable))
    else:
        req = to_openai_request(body, model)
    raw: dict[str, Any] = {}
    for step in range(MAX_SHIM_STEPS + 1):
        raw = upstream(req)
        msg = (raw.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        mine = [c for c in calls if shim is not None and (c.get("function") or {}).get("name") in runnable]
        if not mine or step == MAX_SHIM_STEPS:
            break
        if len(mine) != len(calls):  # HA's tool calls win: the shim's own are dropped below
            break
        cid = turn.row["conversation_id"] if turn is not None else ""
        norm = [{"id": c.get("id") or f"shim_{step}_{i}", "type": "function", "function": c["function"]}
                for i, c in enumerate(calls)]
        req["messages"].append({"role": "assistant", "content": msg.get("content") or None, "tool_calls": norm})
        for c in norm:
            assert shim is not None
            fn = c["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            out = shim.run(fn["name"], args, private=mode != "normal", no_store=mode == "off_the_record", turn_id=cid,
                           access=access, factor=fast.identity.factor if fast is not None and fast.identity else None,
                           device=fast.identity.device if fast is not None and fast.identity else "")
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
                 hermes: HermesBackend | None = None, identity: IdentityRuntime | None = None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj: Any, status: int = 200, *, ndjson: bool = False) -> None:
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

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                self._send({"models": [{"name": MODEL_NAME, "model": MODEL_NAME, "modified_at": _now(), "size": 0,
                                        "digest": "sayso-shim", "details": {}}]})
            elif self.path == "/v1/models":
                self._send({"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "sayso"}]})
            elif self.path in ("/", "/api/version"):
                self._send({"version": "0.6.0"})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self) -> None:
            try:
                body = self._body()
            except BadBody:
                self._send({"error": "bad request body"}, 400)
                return
            if self.path == "/api/chat":
                out = chat(body, upstream, model, fast, hermes, identity=identity)
                self._send(out, ndjson=bool(body.get("stream", True)))
            elif self.path == "/v1/chat/completions":
                out = openai_chat(body, upstream, model, fast, identity)
                if body.get("stream"):
                    data = sse_chunks(out)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._send(out)
            elif self.path == "/api/show":
                self._send({"details": {}, "model_info": {}, "capabilities": ["completion", "tools"]})
            elif self.path == "/api/pull":
                self._send({"status": "success"}, ndjson=bool(body.get("stream", True)))
            else:
                self._send({"error": "not found"}, 404)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: ARG002 - no request bodies, no headers
            log.info("%s %s", self.command, self.path)

    return Handler


def serve(host: str, port: int, upstream: Upstream, model: str, fast: FastPath | None = None,
          hermes: HermesBackend | None = None, identity: IdentityRuntime | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(upstream, model, fast, hermes, identity))
