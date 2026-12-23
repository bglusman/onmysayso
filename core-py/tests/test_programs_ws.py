"""End-to-end WebSocket tests for ``run_program`` through ``create_app(build_household_config(...))``."""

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


class _ProgramLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        owner: _StubProgramLLM = self.server.owner
        messages = body.get("messages") or []
        raw_tools = body.get("tools") or []
        tools = [
            t["function"]["name"]
            for t in raw_tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        owner.record({"messages": messages, "tools": tools})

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
            self._sse_text(f"prog_out={last_out}")
            return

        delay_s = owner.pre_call_delay_s
        if delay_s > 0:
            time.sleep(delay_s)

        code = owner.code_for(last_user)
        if code is not None and (owner.force_program_call or "run_program" in tools):
            self._sse_tool("call_prog_1", "run_program", {"code": code})
            return
        self._sse_text(f"no_program_tool: {last_user}")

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


class _StubProgramLLM:
    def __init__(
        self,
        code_by_prompt: dict[str, str] | None = None,
        *,
        default_code: str | None = None,
        force_program_call: bool = False,
        pre_call_delay_s: float = 0.0,
    ) -> None:
        self._code_by_prompt = dict(code_by_prompt or {})
        self._default_code = default_code
        self.force_program_call = force_program_call
        self.pre_call_delay_s = pre_call_delay_s
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_ProgramLLMHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def code_for(self, prompt: str) -> str | None:
        for key, code in self._code_by_prompt.items():
            if key in prompt:
                return code
        return self._default_code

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
    {"entity_id": "light.office", "attributes": {"friendly_name": "Office Light"}},
    {"entity_id": "cover.garage_door", "attributes": {"friendly_name": "Garage Door"}},
]


class _ProgramHAHandler(BaseHTTPRequestHandler):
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
        owner: _StubProgramHA = self.server.owner
        owner.record({"method": "GET", "path": path, "body": None})
        if path == "/api/states":
            self._send_json(_DEFAULT_STATES)
            return
        self._send_json({})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else None
        path = urlsplit(self.path).path
        owner: _StubProgramHA = self.server.owner
        owner.record({"method": "POST", "path": path, "body": body})
        if path == "/api/conversation/process":
            text = (body or {}).get("text", "") if isinstance(body, dict) else ""
            owner.notify_text(text)
            speech = owner.speech_override if owner.speech_override is not None else f"HA did: {text}"
            self._send_json({
                "response": {
                    "response_type": "action_done",
                    "speech": {"plain": {"speech": speech}},
                    "data": {"success": []},
                }
            })
            return
        self._send_json([])


class _StubProgramHA:
    def __init__(self, *, speech_override: str | None = None) -> None:
        self.speech_override = speech_override
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._waiters: dict[str, threading.Event] = {}
        self._srv = _QuietHTTPServer(_ProgramHAHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def record(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._reqs.append(item)

    def waiter_for(self, marker: str) -> threading.Event:
        with self._lock:
            ev = self._waiters.setdefault(marker, threading.Event())
            for req in self._reqs:
                if (
                    req["method"] == "POST"
                    and req["path"] == "/api/conversation/process"
                    and isinstance(req["body"], dict)
                    and marker in str(req["body"].get("text") or "")
                ):
                    ev.set()
            return ev

    def notify_text(self, text: str) -> None:
        with self._lock:
            for marker, ev in self._waiters.items():
                if marker in text:
                    ev.set()

    @property
    def conversation_texts(self) -> list[str]:
        with self._lock:
            return [
                str(r["body"].get("text") or "")
                for r in self._reqs
                if r["method"] == "POST" and r["path"] == "/api/conversation/process" and isinstance(r["body"], dict)
            ]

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
        await self.close()

    async def close(self) -> None:
        if self.task is not None and not self.task.done():
            await self.to_app.put({"type": "websocket.disconnect", "code": 1000})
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
    llm: _StubProgramLLM,
    ha: _StubProgramHA,
    *,
    turn_deadline_s: float = 5.0,
    programs: dict[str, Any] | None = None,
    include_programs: bool = True,
) -> tuple[Any, Config]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "time_scale": 1.0,
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-tok"),
                "user": "Alice",
                "ceiling": "adult",
            },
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
        ],
        "llm": {"url": llm.url, "model": "stub-local"},
        "ha": {
            "url": ha.url,
            "token": "ha-tok",
            "dry_run": False,
            "home_tool": True,
            "home_refresh_s": 60.0,
        },
    }
    if include_programs:
        raw["programs"] = programs if programs is not None else {
            "max_runtime_s": 5.0,
            "max_tool_calls": 15,
            "max_sleep_s": 5.0,
            "max_instructions": 100_000,
            "foreground_s": 5.0,  # the sleeps of these tests end within the turn
        }
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    return create_app(cfg), cfg


async def _wait_for_event(ev: threading.Event, timeout_s: float = 3.0) -> None:
    ok = await asyncio.to_thread(ev.wait, timeout_s)
    assert ok, "timed out waiting for event"


# -------------------------------------------------------------------------- core WS e2e


def test_program_chains_two_lights_and_a_timer_end_to_end(tmp_path: Path) -> None:
    lua = (
        'call("home_assistant", {request = "turn off the kitchen light"})\n'
        'call("home_assistant", {request = "turn on the office light"})\n'
        'call("set_timer", {seconds = 120, label = "tea"})\n'
        'print("chained lights and tea timer")\n'
    )
    llm = _StubProgramLLM(default_code=lua)
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t-chain",
                    "input": "text",
                    "text": "switch lights and set a tea timer",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "run_program" in llm.requests[0]["tools"]
                assert "chained lights and tea timer" in _text_of(msgs)
                assert ha.conversation_texts == [
                    "turn off the kitchen light",
                    "turn on the office light",
                ]
                rem = cfg.brain.timers.remaining("hh-alice", owner="alice")
                assert len(rem) == 1 and rem[0][0] == "tea"
                assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_program_infinite_loop_stopped_by_instruction_limit(tmp_path: Path) -> None:
    llm = _StubProgramLLM(default_code="while true do end")
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(
        tmp_path,
        llm,
        ha,
        programs={"max_runtime_s": 5.0, "max_tool_calls": 10, "max_sleep_s": 2.0, "max_instructions": 10_000},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t-loop",
                    "input": "text",
                    "text": "spin forever",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "error (instruction_limit)" in [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"][-1]
                assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_program_logs_never_leak_source_args_output_or_utterance(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    lua = (
        '-- CANARY_LUA_SRC_771\n'
        'local r = call("home_assistant", {request = "CANARY_TOOL_ARG_772"})\n'
        'print("CANARY_PRINT_OUT_774 " .. r)\n'
    )
    llm = _StubProgramLLM(default_code=lua)
    ha = _StubProgramHA(speech_override="CANARY_HA_OUT_773")
    app, cfg = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t-log",
                    "input": "text",
                    "text": "CANARY_UTTERANCE_775 run my routine",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "CANARY_PRINT_OUT_774" in _text_of(msgs)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    prog_records = [r for r in caplog.records if r.name.startswith("librarian_programs")]
    assert len(prog_records) == 1
    assert prog_records[0].tool_calls == 1
    assert prog_records[0].tools_called == {"home_assistant": 1}

    blob = "\n".join(f"{r.getMessage()} {r.__dict__!r}" for r in caplog.records)
    for secret in (
        "CANARY_LUA_SRC_771",
        "CANARY_TOOL_ARG_772",
        "CANARY_HA_OUT_773",
        "CANARY_PRINT_OUT_774",
        "CANARY_UTTERANCE_775",
    ):
        assert secret not in blob, f"leaked into logs: {secret}"


def test_programs_disabled_when_section_absent_over_ws(tmp_path: Path) -> None:
    llm = _StubProgramLLM(default_code='return "hi"', force_program_call=True)
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, include_programs=False)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t-off",
                    "input": "text",
                    "text": "run a program",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "run_program" not in llm.requests[0]["tools"]
                assert "error: unknown tool 'run_program'" in [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"][-1]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


# -------------------------------------------------------------------------- cancellation scoping


def test_cancel_on_conn_a_same_device_leaves_conn_b_running(tmp_path: Path) -> None:
    code_a = (
        'call("home_assistant", {request = "conn-a-start"})\n'
        "sleep(4)\n"
        'call("home_assistant", {request = "conn-a-end"})\n'
        'print("a-done")\n'
    )
    code_b = (
        'call("home_assistant", {request = "conn-b-start"})\n'
        "sleep(0.4)\n"
        'call("home_assistant", {request = "conn-b-end"})\n'
        'print("b-done")\n'
    )
    llm = _StubProgramLLM({"run-a": code_a, "run-b": code_b})
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, turn_deadline_s=12.0)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            a_started = ha.waiter_for("conn-a-start")
            b_started = ha.waiter_for("conn-b-start")
            async with _WSSession(app) as s_a, _WSSession(app) as s_b:
                assert (await s_a.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                assert (await s_b.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"

                # Both connections use the SAME device_id and even the SAME turn_id!
                await s_a.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "run-a"})
                await s_b.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "run-b"})
                await _wait_for_event(a_started)
                await _wait_for_event(b_started)

                t0 = time.monotonic()
                await s_a.send({"type": "turn.cancel", "turn_id": "t1"})
                msgs_a = await s_a.until("reply.done", wait_s=2.0)
                cancel_elapsed = time.monotonic() - t0
                assert msgs_a[-1]["reason"] == "cancelled"
                assert cancel_elapsed < 0.5

                msgs_b = await s_b.until("reply.done", wait_s=3.0)
                assert msgs_b[-1]["reason"] == "complete"
                assert "b-done" in _text_of(msgs_b)

            texts = ha.conversation_texts
            assert "conn-a-start" in texts
            assert "conn-b-start" in texts
            assert "conn-b-end" in texts
            assert "conn-a-end" not in texts
            assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_cancelling_t1_does_not_touch_later_t2(tmp_path: Path) -> None:
    code_1 = (
        'call("home_assistant", {request = "t1-start"})\n'
        "sleep(4)\n"
        'call("home_assistant", {request = "t1-end"})\n'
    )
    code_2 = (
        'call("home_assistant", {request = "t2-start"})\n'
        "sleep(0.05)\n"
        'call("home_assistant", {request = "t2-end"})\n'
        'print("t2-finished")\n'
    )
    llm = _StubProgramLLM({"first-turn": code_1, "second-turn": code_2})
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, turn_deadline_s=12.0)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            t1_started = ha.waiter_for("t1-start")
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "first-turn"})
                await _wait_for_event(t1_started)

                await s.send({"type": "turn.cancel", "turn_id": "t1"})
                msgs1 = await s.until("reply.done", wait_s=2.0)
                assert msgs1[-1]["turn_id"] == "t1" and msgs1[-1]["reason"] == "cancelled"

                await s.send({"type": "turn.start", "turn_id": "t2", "input": "text", "text": "second-turn"})
                msgs2 = await s.until("reply.done", wait_s=3.0)
                assert msgs2[-1]["turn_id"] == "t2" and msgs2[-1]["reason"] == "complete"
                assert "t2-finished" in _text_of(msgs2)

            texts = ha.conversation_texts
            assert "t1-start" in texts and "t1-end" not in texts
            assert "t2-start" in texts and "t2-end" in texts
            assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_disconnect_of_conn_a_cancels_only_conn_a(tmp_path: Path) -> None:
    code_a = (
        'call("home_assistant", {request = "disc-a-start"})\n'
        "sleep(4)\n"
        'call("home_assistant", {request = "disc-a-end"})\n'
    )
    code_b = (
        'call("home_assistant", {request = "disc-b-start"})\n'
        "sleep(0.4)\n"
        'call("home_assistant", {request = "disc-b-end"})\n'
        'print("disc-b-done")\n'
    )
    llm = _StubProgramLLM({"disc-a": code_a, "disc-b": code_b})
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha, turn_deadline_s=12.0)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            a_started = ha.waiter_for("disc-a-start")
            b_started = ha.waiter_for("disc-b-start")
            async with _WSSession(app) as s_b:
                assert (await s_b.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                s_a = _WSSession(app)
                await s_a.__aenter__()
                assert (await s_a.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"

                await s_a.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "disc-a"})
                await s_b.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "disc-b"})
                await _wait_for_event(a_started)
                await _wait_for_event(b_started)

                # Disconnect connection A while both programs are sleeping
                await s_a.close()

                msgs_b = await s_b.until("reply.done", wait_s=3.0)
                assert msgs_b[-1]["reason"] == "complete"
                assert "disc-b-done" in _text_of(msgs_b)

            texts = ha.conversation_texts
            assert "disc-a-start" in texts and "disc-a-end" not in texts
            assert "disc-b-start" in texts and "disc-b-end" in texts
            assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_turn_deadline_ends_program_with_error_and_no_leaked_thread(tmp_path: Path) -> None:
    # LLM waits 0.20s before returning a program that sleeps 0.38s (<= clamped 0.45s max_runtime_s),
    # so turn_deadline_s=0.45s fires mid-sleep (at 0.20 + 0.25s) and aborts the program cleanly.
    code = (
        "sleep(0.38)\n"
        'call("home_assistant", {request = "dl-end"})\n'
    )
    llm = _StubProgramLLM(default_code=code, pre_call_delay_s=0.20)
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(
        tmp_path,
        llm,
        ha,
        turn_deadline_s=0.45,
        programs={"max_runtime_s": 5.0, "max_tool_calls": 10, "max_sleep_s": 5.0, "max_instructions": 100_000,
                  "background_s": 0},  # programs end with their turn
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "dl1",
                    "input": "text",
                    "text": "deadline routine",
                })
                msgs = await s.until("reply.done", wait_s=3.0)
                assert msgs[-1]["turn_id"] == "dl1"
                assert msgs[-1]["reason"] == "error"
                assert cfg.brain.program_registry.active_count() == 0
                assert not any(t.name == "hh-turn-dl1" and t.is_alive() for t in threading.enumerate())
                assert "dl-end" not in ha.conversation_texts
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_gateway_attested_adult_default_grant_refuses_garage_door_in_program_over_ws(tmp_path: Path) -> None:
    lua = 'return call("home_assistant", {request = "open the garage door"})'
    llm = _StubProgramLLM(default_code=lua)
    ha = _StubProgramHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "gw-p1",
                    "input": "text",
                    "text": "open the garage door via program",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "refused: locks and covers need a higher permission for this turn" in llm.requests[-1]["messages"][-1]["content"]
                assert ha.conversation_texts == []
                assert cfg.brain.program_registry.active_count() == 0
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()
