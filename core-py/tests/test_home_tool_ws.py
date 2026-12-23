"""End-to-end WebSocket tests for ``home_assistant`` through ``create_app(build_household_config(...))``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from web_client.server import Config, create_app

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- in-process HTTP fakes


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], owner: Any) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler_cls)


class _HomeLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        owner: _StubHomeLLM = self.server.owner
        messages = body.get("messages") or []
        raw_tools = body.get("tools") or []
        tools = [
            t["function"]["name"]
            for t in raw_tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        tool_schemas = {
            t["function"]["name"]: t
            for t in raw_tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        owner.record({"messages": messages, "tools": tools, "tool_schemas": tool_schemas})

        last_user = ""
        last_user_idx = -1
        for i, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = str(msg.get("content") or "")
                last_user_idx = i
        tool_msgs = [
            msg for msg in messages[last_user_idx + 1 :] if isinstance(msg, dict) and msg.get("role") == "tool"
        ]

        if tool_msgs:
            last_out = str(tool_msgs[-1].get("content") or "")
            self._sse_text(f"tool_out={last_out}")
            return

        if owner.force_home_call or "home_assistant" in tools:
            self._sse_tool("call_home_1", "home_assistant", {"request": last_user})
            return
        self._sse_text(f"no_home_tool: {last_user}")

    def _begin_sse(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

    def _sse_text(self, text: str) -> None:
        self._begin_sse()
        frame = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': text}}]})}\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _sse_tool(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self._begin_sse()
        tc = [
            {"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ]
        frame = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': tc}}]})}\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _StubHomeLLM:
    def __init__(self, *, force_home_call: bool = False) -> None:
        self.force_home_call = force_home_call
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_HomeLLMHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def record(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._reqs.append(item)

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._reqs)

    def clear(self) -> None:
        with self._lock:
            self._reqs.clear()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


_DEFAULT_STATES = [
    {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Light"}},
    {"entity_id": "climate.hallway", "attributes": {"friendly_name": "Hallway Thermostat"}},
    {"entity_id": "cover.garage_door", "attributes": {"friendly_name": "Garage Door"}},
    {"entity_id": "lock.front_door", "attributes": {"friendly_name": "Front Door"}},
]


class _HomeHAHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        owner: _StubHomeHA = self.server.owner
        owner.record({"method": "GET", "path": path, "body": None})
        if path == "/api/states":
            self._send_json(owner.states)
            return
        self._send_json({})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else None
        path = urlsplit(self.path).path
        owner: _StubHomeHA = self.server.owner
        owner.record({"method": "POST", "path": path, "body": body})
        if path == "/api/conversation/process":
            text = (body or {}).get("text", "") if isinstance(body, dict) else ""
            success = list(owner.next_success_targets)
            self._send_json({
                "response": {
                    "response_type": "action_done",
                    "speech": {"plain": {"speech": f"HA did: {text}"}},
                    "data": {"success": success},
                }
            })
            return
        self._send_json([])


class _StubHomeHA:
    def __init__(self) -> None:
        self.states: list[dict[str, Any]] = list(_DEFAULT_STATES)
        self.next_success_targets: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_HomeHAHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def record(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._reqs.append(item)

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._reqs)

    @property
    def conversation_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST" and r["path"] == "/api/conversation/process"]

    def clear(self) -> None:
        with self._lock:
            self._reqs.clear()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


# -------------------------------------------------------------------------- ASGI WS driver


class _WSSession:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.scope: dict[str, Any] = {
            "type": "websocket",
            "path": "/ws",
            "query_string": b"",
            "headers": [],
            "scheme": "ws",
            "subprotocols": [],
            "client": ("127.0.0.1", 55000),
        }
        self.task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> _WSSession:
        await self.to_app.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self.app(self.scope, self.to_app.get, self.from_app.put))
        ev = await asyncio.wait_for(self.from_app.get(), 3.0)
        assert ev["type"] == "websocket.accept"
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.to_app.put({"type": "websocket.disconnect", "code": 1000})
        assert self.task is not None
        await asyncio.wait_for(self.task, 3.0)

    async def send(self, obj: dict[str, Any]) -> None:
        await self.to_app.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def recv(self, wait_s: float = 5.0) -> dict[str, Any] | bytes | int:
        ev = await asyncio.wait_for(self.from_app.get(), wait_s)
        if ev["type"] == "websocket.close":
            return int(ev["code"])
        return ev["bytes"] if ev.get("bytes") is not None else json.loads(ev["text"])

    async def until(self, type_: str, wait_s: float = 5.0) -> list[Any]:
        out: list[Any] = []
        deadline = time.monotonic() + wait_s
        while True:
            rem = max(0.05, deadline - time.monotonic())
            ev = await self.recv(rem)
            out.append(ev)
            if isinstance(ev, int) or (isinstance(ev, dict) and ev["type"] == type_):
                return out

    async def hello(self, device_id: str, token: str) -> dict[str, Any] | bytes | int:
        await self.send({
            "type": "hello",
            "protocol": 1,
            "device_id": device_id,
            "token": token,
            "client_kind": "satellite",
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        })
        return await self.recv()


def _text_of(msgs: list[Any]) -> str:
    return "".join(x["delta"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")


def _make_endpoint(
    tmp_path: Path,
    llm: _StubHomeLLM,
    ha: _StubHomeHA,
    *,
    home_tool: bool = True,
    attested_adult_caps: str | list[str] = "all_but_high_harm",
) -> tuple[Any, Config]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "gateway": {
            "attested_adult_caps": attested_adult_caps,
            "demote_below": 0.15,
            "demote_after_consecutive": 1,
        },
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-tok"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                },
            },
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-tok"),
                "user": "Alice",
                "ceiling": "adult",
            },
            {
                "device_id": "hh-guest",
                "token_sha256": _sha("guest-tok"),
                "user": None,
                "ceiling": "guest",
            },
            {
                "device_id": "hh-kid",
                "token_sha256": _sha("kid-tok"),
                "user": "Sam",
                "ceiling": "child",
            },
        ],
        "llm": {"url": llm.url, "model": "stub-local"},
        "ha": {
            "url": ha.url,
            "token": "ha-tok",
            "dry_run": False,
            "home_tool": home_tool,
            "home_refresh_s": 60.0,
        },
    }
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    return create_app(cfg), cfg


async def _wait_for_names(cfg: Config, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        home = getattr(cfg.brain, "_home", None)
        if home is not None and home.names:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("HomeTool did not populate exposed device names before timeout")


# -------------------------------------------------------------------------- tests


def test_home_tool_disabled_by_default_is_never_offered_or_dispatched(tmp_path: Path) -> None:
    llm = _StubHomeLLM(force_home_call=True)
    ha = _StubHomeHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, home_tool=False)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                ok = await s.hello("hh-alice", "alice-tok")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t1",
                    "input": "text",
                    "text": "turn on the kitchen light",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "home_assistant" not in llm.requests[0]["tools"]
                assert "error: unknown tool 'home_assistant'" in [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"][-1]
                assert ha.conversation_requests == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_guest_child_unknown_unlisted_and_demoted_are_denied_end_to_end(tmp_path: Path) -> None:
    llm = _StubHomeLLM(force_home_call=True)
    ha = _StubHomeHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, home_tool=True)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            await _wait_for_names(cfg)

            # Guest device (guests hold DEVICE_CONTROL but never LOCKS): the tool is offered, a plain light request goes
            # through, and a garage-door request is refused without any call reaching Home Assistant.
            async with _WSSession(app) as s_guest:
                assert (await s_guest.hello("hh-guest", "guest-tok"))["type"] == "hello.ok"
                llm.clear()
                ha.clear()
                await s_guest.send({"type": "turn.start", "turn_id": "g0", "input": "text", "text": "make the kitchen light brighter"})
                msgs = await s_guest.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "home_assistant" in llm.requests[0]["tools"]
                assert len(ha.conversation_requests) == 1
                llm.clear()
                ha.clear()
                await s_guest.send({"type": "turn.start", "turn_id": "g1", "input": "text", "text": "open the garage door"})
                msgs = await s_guest.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "refused:" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_requests == []

            # Adult device with guest hint: lowered to guest caps, so locks and covers are refused.
            async with _WSSession(app) as s_hint:
                assert (await s_hint.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                llm.clear()
                ha.clear()
                await s_hint.send({
                    "type": "turn.start",
                    "turn_id": "gh1",
                    "input": "text",
                    "text": "unlock the front door",
                    "privacy_hint": "guest",
                })
                msgs = await s_hint.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "refused:" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_requests == []

            # Child device: tool absent and forced call refused.
            async with _WSSession(app) as s_kid:
                assert (await s_kid.hello("hh-kid", "kid-tok"))["type"] == "hello.ok"
                llm.clear()
                ha.clear()
                await s_kid.send({"type": "turn.start", "turn_id": "k1", "input": "text", "text": "turn on kitchen light"})
                msgs = await s_kid.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "home_assistant" not in llm.requests[0]["tools"]
                assert "refused:" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_requests == []

            # Gateway: missing speaker, unlisted account, and demoted slot all denied.
            async with _WSSession(app) as s_gw:
                assert (await s_gw.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"

                for tid, sp in (("m1", None), ("u1", {"account": "@mallory:example.org"})):
                    llm.clear()
                    ha.clear()
                    frame: dict[str, Any] = {
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": "turn on kitchen light",
                    }
                    if sp is not None:
                        frame["speaker"] = sp
                    await s_gw.send(frame)
                    msgs = await s_gw.until("reply.done")
                    assert msgs[-1]["reason"] == "complete"
                    assert "home_assistant" not in llm.requests[0]["tools"]
                    assert "refused:" in llm.requests[-1]["messages"][-1]["content"]
                    assert ha.conversation_requests == []

                # Identify Alice, then demote her immediately (demote_after_consecutive=1).
                await s_gw.send({"type": "speaker.identify", "account": "@alice:example.org", "score": 0.9, "method": "voice"})
                assert (await s_gw.recv())["state"] == "identified"
                llm.clear()
                ha.clear()
                await s_gw.send({
                    "type": "turn.start",
                    "turn_id": "d1",
                    "input": "text",
                    "text": "turn on kitchen light",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                msgs_dem = await s_gw.until("reply.done")
                assert msgs_dem[-1]["reason"] == "complete"
                assert "home_assistant" not in llm.requests[0]["tools"]
                assert "refused:" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_requests == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_an_adult_is_not_told_the_office_light_is_the_only_light_when_home_tool_is_on(tmp_path: Path) -> None:
    llm = _StubHomeLLM()
    ha = _StubHomeHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, home_tool=True, attested_adult_caps="all_but_high_harm")

    async def case() -> None:
        await cfg.brain.startup()
        try:
            await _wait_for_names(cfg)
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"
                await s.send({"type": "turn.start", "turn_id": "o1", "input": "text",
                              "text": "What lights can you control?", "speaker": {"account": "@alice:example.org"}})
                await s.until("reply.done")
                first = llm.requests[0]
                system = str(first["messages"][0]["content"])
                assert "only device you may switch" not in system and "home_assistant" in system
                assert "ONLY light" not in first["tool_schemas"]["office_light"]["function"]["description"]
                desc = first["tool_schemas"]["home_assistant"]["function"]["description"]
                assert "Kitchen Light" in desc and "Garage Door" not in desc  # any light; covers stay gated by LOCKS
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_attested_adult_default_grant_allows_lights_refuses_locks_and_logs_no_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    llm = _StubHomeLLM()
    ha = _StubHomeHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, home_tool=True, attested_adult_caps="all_but_high_harm")

    canary_light = "turn on the kitchen light CANARY_LIGHT_991"
    canary_garage = "open the garage door CANARY_GARAGE_992"
    canary_front = "unlock the front door CANARY_FRONT_993"

    async def case() -> None:
        await cfg.brain.startup()
        try:
            await _wait_for_names(cfg)
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"

                # Light command reaches HA conversation endpoint; cover is absent from offered schema.
                ha.clear()
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": canary_light,
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_ok = await s.until("reply.done")
                assert msgs_ok[-1]["reason"] == "complete"
                assert "home_assistant" in llm.requests[0]["tools"]
                desc = llm.requests[0]["tool_schemas"]["home_assistant"]["function"]["description"]
                assert "Kitchen Light" in desc
                assert "Garage Door" not in desc
                assert len(ha.conversation_requests) == 1
                assert ha.conversation_requests[0]["body"]["text"] == canary_light
                assert "done: HA did:" in _text_of(msgs_ok)

                # Garage door and front door are refused with ZERO HA conversation calls.
                ha.clear()
                for tid, text in (("a2", canary_garage), ("a3", canary_front)):
                    await s.send({
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": text,
                        "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                    })
                    msgs_ref = await s.until("reply.done")
                    assert msgs_ref[-1]["reason"] == "complete"
                    assert "refused: locks and covers need a higher permission for this turn" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_requests == []

                # Post-check detection over WS: HA reports a lock entity target on a non-lock-worded request.
                ha.next_success_targets = [{"name": "Front Door", "type": "entity", "id": "lock.front_door"}]
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a4",
                    "input": "text",
                    "text": "check hallway entry CANARY_BYPASS_994",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_byp = await s.until("reply.done")
                assert msgs_byp[-1]["reason"] == "complete"
                assert "failed:" in llm.requests[-1]["messages"][-1]["content"]
                assert "do not retry" in llm.requests[-1]["messages"][-1]["content"].lower()
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "home_lock_bypass" in logged
    for secret in (canary_light, canary_garage, canary_front, "CANARY_BYPASS_994", "lock.front_door", "cover.garage_door"):
        assert secret not in logged, f"leaked into logs: {secret}"


@pytest.mark.parametrize(
    "grant",
    [
        "all",
        ["LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "LOCKS"],
    ],
)
def test_attested_adult_with_locks_grant_opens_garage_door_end_to_end(
    tmp_path: Path, grant: str | list[str]
) -> None:
    llm = _StubHomeLLM()
    ha = _StubHomeHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, home_tool=True, attested_adult_caps=grant)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            await _wait_for_names(cfg)
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"

                ha.clear()
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "g1",
                    "input": "text",
                    "text": "open the garage door",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                desc = llm.requests[0]["tool_schemas"]["home_assistant"]["function"]["description"]
                assert "Garage Door" in desc
                assert len(ha.conversation_requests) == 1
                assert ha.conversation_requests[0]["body"]["text"] == "open the garage door"
                assert "done: HA did: open the garage door" in _text_of(msgs)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()
