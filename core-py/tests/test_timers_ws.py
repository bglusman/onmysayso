"""End-to-end WebSocket tests for timers (non-blocking handshake, owner scoping, quiet redaction, SIGKILL)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from web_client.server import Config, create_app
from websockets.sync.client import connect as ws_connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))

from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- deterministic HTTP fakes


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], owner: Any) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler_cls)


_SET_TIMER_RE = re.compile(r"set a (\d+) second timer(?: for ([\w .-]+))?", re.IGNORECASE)


class _TimerLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        owner: _StubTimerLLM = self.server.owner
        messages = body.get("messages") or []
        tools = [
            t["function"]["name"]
            for t in (body.get("tools") or [])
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
            self._sse_text(f"tool_out={tool_msgs[-1].get('content', '')}")
            return

        lower = last_user.lower()
        if owner.force_set_timer:
            self._sse_tool("call_force", "set_timer", {"seconds": 30, "label": "FORCED_SECRET_LABEL"})
            return
        if m_set := _SET_TIMER_RE.search(last_user):
            secs = int(m_set.group(1))
            label = (m_set.group(2) or "").strip()
            if "set_timer" in tools:
                args: dict[str, Any] = {"seconds": secs}
                if label:
                    args["label"] = label
                self._sse_tool("call_set", "set_timer", args)
                return
        if ("list timers" in lower or "what timers" in lower) and "list_timers" in tools:
            self._sse_tool("call_list", "list_timers", {})
            return
        if "cancel all timers" in lower and "cancel_timer" in tools:
            self._sse_tool("call_cancel", "cancel_timer", {})
            return
        self._sse_text(f"heard: {last_user}")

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


class _StubTimerLLM:
    def __init__(self, *, force_set_timer: bool = False) -> None:
        self.force_set_timer = force_set_timer
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_TimerLLMHandler, self)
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


class _TimerHAHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, obj: Any) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        owner: _StubTimerHA = self.server.owner
        if owner.block_requests:
            owner.hit_gate.set()
            owner.release_gate.wait(timeout=5.0)
        owner.record({"method": "GET", "path": path, "body": None, "time": time.monotonic()})
        if path.startswith("/api/states/"):
            entity = path[len("/api/states/") :]
            if entity in owner.states:
                self._send_json(200, owner.states[entity])
                return
            self._send_json(404, {"message": "not found"})
            return
        self._send_json(200, [])

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else None
        path = urlsplit(self.path).path
        owner: _StubTimerHA = self.server.owner
        if owner.block_requests:
            owner.hit_gate.set()
            owner.release_gate.wait(timeout=5.0)
        owner.record({"method": "POST", "path": path, "body": body, "time": time.monotonic()})
        self._send_json(200, [])


class _StubTimerHA:
    def __init__(self, *, states: dict[str, dict[str, Any]] | None = None) -> None:
        self.states: dict[str, dict[str, Any]] = dict(states or {"media_player.fake": {"state": "idle"}})
        self.block_requests = False
        self.hit_gate = threading.Event()
        self.release_gate = threading.Event()
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_TimerHAHandler, self)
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

    def service_calls(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == "POST" and r["path"].startswith("/api/services/")]

    def clear(self) -> None:
        with self._lock:
            self._reqs.clear()

    def stop(self) -> None:
        self.release_gate.set()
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


def _make_config_dict(
    tmp_path: Path,
    llm_url: str,
    ha_url: str,
    *,
    announce: dict[str, Any] | None = None,
    time_scale: float = 1.0,
    ha_dry_run: bool = False,
    ha_token: str | None = "fake-ha-tok",
) -> dict[str, Any]:
    ha_section: dict[str, Any] = {"url": ha_url, "dry_run": ha_dry_run}
    if ha_token is not None:
        ha_section["token"] = ha_token
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": time_scale,
        "gateway": {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": 2,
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
                    "@bob:example.org": {"person": "Bob", "ceiling": "adult"},
                },
            },
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-tok"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": llm_url, "model": "stub-local"},
        "ha": ha_section,
    }
    if announce is not None:
        raw["announce"] = announce
    return raw


def _make_endpoint(
    tmp_path: Path,
    llm: _StubTimerLLM,
    ha: _StubTimerHA,
    *,
    announce: dict[str, Any] | None = None,
    time_scale: float = 1.0,
    ha_dry_run: bool = False,
    ha_token: str | None = "fake-ha-tok",
) -> tuple[Any, Config]:
    raw = _make_config_dict(
        tmp_path,
        llm.url,
        ha.url,
        announce=announce,
        time_scale=time_scale,
        ha_dry_run=ha_dry_run,
        ha_token=ha_token,
    )
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    return create_app(cfg), cfg


# -------------------------------------------------------------------------- 1. non-blocking handshake


def test_connect_returns_hello_ok_immediately_before_overdue_timer_calls_ha(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Seed an overdue timer (> late_after_s=30) before the brain starts.
    with sqlite3.connect(state_dir / "timers.sqlite") as raw:
        raw.executescript("""
            CREATE TABLE timers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                owner TEXT NOT NULL DEFAULT '',
                label TEXT NOT NULL,
                duration_s INTEGER NOT NULL,
                due_epoch REAL NOT NULL,
                fired INTEGER NOT NULL DEFAULT 0,
                quiet INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0
            );
        """)
        raw.execute(
            "INSERT INTO timers(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts) "
            "VALUES ('hh-alice', 'alice', 'pasta', 60, ?, 0, 0, 0)",
            (time.time() - 90.0,),
        )

    llm = _StubTimerLLM()
    ha = _StubTimerHA(states={"media_player.fake": {"state": "idle"}})
    ha.block_requests = True
    app, cfg = _make_endpoint(
        tmp_path,
        llm,
        ha,
        announce={
            "mode": "ha_only",
            "notify": "notify.mobile_app_fake",
            "tts_engine": "tts.fake",
            "media_player": "media_player.fake",
            "late_after_s": 30,
        },
    )

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                t0 = time.monotonic()
                ok = await s.hello("hh-alice", "alice-tok")
                t_hello = time.monotonic()
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"
                # Handshake must not block even while HA is completely gated.
                assert t_hello - t0 < 0.5
                assert ha.requests == []

                # Unblock HA after hello.ok has already arrived.
                ha.release_gate.set()
                deadline = time.monotonic() + 3.0
                while len(ha.service_calls()) < 2 and time.monotonic() < deadline:  # noqa: ASYNC110 - polls an external fake
                    await asyncio.sleep(0.02)

                calls = ha.service_calls()
                assert len(calls) == 2
                assert calls[0]["time"] >= t_hello
                assert calls[0]["path"] == "/api/services/notify/mobile_app_fake"
                assert calls[0]["body"] == {"message": "Your pasta timer is done (late)."}
                assert calls[1]["path"] == "/api/services/tts/speak"
                assert calls[1]["body"] == {
                    "entity_id": "tts.fake",
                    "media_player_entity_id": "media_player.fake",
                    "message": "Your pasta timer is done (late).",
                }
        finally:
            ha.release_gate.set()
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


# -------------------------------------------------------------------------- 2. gateway owner scoping


def test_gateway_alice_timer_is_invisible_to_bob_in_list_cancel_and_prompt(tmp_path: Path) -> None:
    llm = _StubTimerLLM()
    ha = _StubTimerHA()
    app, cfg = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                for acct in ("@alice:example.org", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "score": 0.9, "method": "both"})
                    assert (await s.recv())["state"] == "identified"

                # Alice sets a timer.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": "set a 120 second timer for pasta",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_a = await s.until("reply.done")
                assert msgs_a[-1]["reason"] == "complete"
                assert "Timer set for 2 minutes." in _text_of(msgs_a)

                # Bob lists timers: does NOT see Alice's timer in tool output or system prompt.
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b1",
                    "input": "text",
                    "text": "list timers",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_b = await s.until("reply.done")
                assert msgs_b[-1]["reason"] == "complete"
                assert "no timers running" in _text_of(msgs_b).lower()
                assert "pasta" not in json.dumps(llm.requests)

                # Bob tries to cancel all timers: Alice's timer survives.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b2",
                    "input": "text",
                    "text": "cancel all timers",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_b2 = await s.until("reply.done")
                assert "no such timer was running" in _text_of(msgs_b2)

                # Alice lists timers: still sees her pasta timer in both prompt and tool result.
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a2",
                    "input": "text",
                    "text": "list timers",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_a2 = await s.until("reply.done")
                assert "pasta" in _text_of(msgs_a2)
                assert "pasta" in json.dumps(llm.requests[0]["messages"])
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


# -------------------------------------------------------------------------- 3. unattested speaker quiet timer


def test_unattested_speaker_timer_announces_without_label_on_ws_and_ha(tmp_path: Path) -> None:
    llm = _StubTimerLLM()
    ha = _StubTimerHA()
    app, cfg = _make_endpoint(
        tmp_path,
        llm,
        ha,
        time_scale=0.05,
        announce={"mode": "ws_then_ha", "notify": "notify.mobile_app_fake"},
    )

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"

                # Unattested turn sets a longer timer with a canary label to verify open_items redaction.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "u1",
                    "input": "text",
                    "text": "set a 120 second timer for CANARY_QUIET_LABEL",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"

                # Next unattested turn must see duration in open_items, never the canary label.
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "u2",
                    "input": "text",
                    "text": "hello",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                sys_prompt = llm.requests[0]["messages"][0]["content"]
                assert "Open items:" in sys_prompt
                assert "2 minutes" in sys_prompt
                assert "CANARY_QUIET_LABEL" not in sys_prompt

                # Cancel the 120s timer, then set a short timer that fires while WS is idle.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "u3",
                    "input": "text",
                    "text": "cancel all timers",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                await s.send({
                    "type": "turn.start",
                    "turn_id": "u4",
                    "input": "text",
                    "text": "set a 4 second timer for CANARY_QUIET_LABEL",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Timer fires via WS with no label field and plain text.
                ev = await s.recv(wait_s=3.0)
                assert isinstance(ev, dict) and ev["type"] == "notify" and ev["kind"] == "timer"
                assert ev["text"] == "Your timer is done."
                assert "label" not in ev
                assert ha.service_calls() == []

                # Canary label never landed on disk under state_dir.
                for path in (tmp_path / "state").rglob("*"):
                    if path.is_file():
                        assert b"CANARY_QUIET_LABEL" not in path.read_bytes()
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


# -------------------------------------------------------------------------- 4. private/OTR denial via WS + busy speaker


def test_private_and_otr_forced_timer_refused_over_ws_and_busy_speaker_notifies_phone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    llm = _StubTimerLLM(force_set_timer=True)
    ha = _StubTimerHA(states={"media_player.fake": {"state": "playing", "attributes": {"source": "TV"}}})
    app, cfg = _make_endpoint(
        tmp_path,
        llm,
        ha,
        time_scale=0.05,
        announce={
            "mode": "ws_then_ha",
            "notify": "notify.mobile_app_fake",
            "tts_engine": "tts.fake",
            "media_player": "media_player.fake",
            "when_busy": "skip",
        },
    )

    # Use a fresh conversation and store for the normal delivery case. A turn
    # carrying private history is intentionally restricted to local, non-network tools.
    normal_app, normal_cfg = _make_endpoint(
        tmp_path / "normal", llm, ha, time_scale=0.05,
        announce={"mode": "ws_then_ha", "notify": "notify.mobile_app_fake", "tts_engine": "tts.fake",
                  "media_player": "media_player.fake", "when_busy": "skip"},
    )

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                for tid, hint in (("p1", "private"), ("p2", "off_the_record")):
                    llm.clear()
                    await s.send({
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": "set a timer",
                        "privacy_hint": hint,
                    })
                    msgs = await s.until("reply.done")
                    assert msgs[-1]["reason"] == "complete"
                    assert "set_timer" not in llm.requests[0]["tools"]
                    assert "refused: timers are not available on a private or off-the-record turn" in llm.requests[-1]["messages"][-1]["content"]

            # Normal turn sets timer then disconnects -> HA fallback skips busy speaker and notifies phone.
            llm.force_set_timer = False
            async with _WSSession(normal_app) as s2:
                assert (await s2.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s2.send({
                    "type": "turn.start",
                    "turn_id": "n1",
                    "input": "text",
                    "text": "set a 4 second timer for tea",
                })
                assert (await s2.until("reply.done"))[-1]["reason"] == "complete"

            # Disconnected now -> wait for HA delivery.
            deadline = time.monotonic() + 3.0
            while not ha.service_calls() and time.monotonic() < deadline:  # noqa: ASYNC110 - polls an external fake
                await asyncio.sleep(0.02)

            calls = ha.service_calls()
            assert len(calls) == 1
            assert calls[0]["path"] == "/api/services/notify/mobile_app_fake"
            assert calls[0]["body"] == {"message": "Your tea timer is done."}

            for path in (tmp_path / "state").rglob("*"):
                if path.is_file():
                    assert b"FORCED_SECRET_LABEL" not in path.read_bytes()
        finally:
            await cfg.brain.shutdown()
            await normal_cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    assert "FORCED_SECRET_LABEL" not in caplog.text


# -------------------------------------------------------------------------- 5. timer survives kill -9


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_listening(port: int, proc: subprocess.Popen[bytes], seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"core exited early with code {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("core did not start listening")


def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10.0)


def test_timer_survives_sigkill_and_announces_once(tmp_path: Path) -> None:
    llm = _StubTimerLLM()
    ha = _StubTimerHA()
    cfg_path = tmp_path / "household.json"
    raw = _make_config_dict(
        tmp_path,
        llm.url,
        ha.url,
        time_scale=1.0,
        announce={
            "mode": "ws_then_ha",
            "notify": "notify.mobile_app_fake",
            "late_after_s": 30,
        },
    )
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    endpoint = ROOT / "core-py" / "endpoint.py"

    proc1: subprocess.Popen[bytes] | None = None
    proc2: subprocess.Popen[bytes] | None = None
    try:
        port1 = _free_port()
        proc1 = subprocess.Popen(
            [sys.executable, str(endpoint), "--port", str(port1), "--config", str(cfg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_listening(port1, proc1)

        with ws_connect(f"ws://127.0.0.1:{port1}/ws", open_timeout=5.0) as ws:
            ws.send(json.dumps({
                "type": "hello",
                "protocol": 1,
                "device_id": "hh-alice",
                "token": "alice-tok",
                "client_kind": "satellite",
                "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
            }))
            hello_ok = json.loads(ws.recv(timeout=5.0))
            assert hello_ok["type"] == "hello.ok"

            ws.send(json.dumps({
                "type": "turn.start",
                "turn_id": "k1",
                "input": "text",
                "text": "set a 3 second timer for tea",
            }))
            while True:
                ev = json.loads(ws.recv(timeout=5.0))
                if ev.get("type") == "reply.done":
                    assert ev["reason"] == "complete"
                    break

        # Kill core 1 immediately with SIGKILL by its own PID and reap it.
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=10.0)
        proc1 = None

        # Restart core 2 on the same state_dir with NO WS client connected -> fires once via HA.
        port2 = _free_port()
        proc2 = subprocess.Popen(
            [sys.executable, str(endpoint), "--port", str(port2), "--config", str(cfg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_listening(port2, proc2)

        deadline = time.monotonic() + 8.0
        while not ha.service_calls() and time.monotonic() < deadline:
            time.sleep(0.05)

        calls = ha.service_calls()
        assert len(calls) == 1
        assert calls[0]["path"] == "/api/services/notify/mobile_app_fake"
        # A slow restart may mark it late; the announcement is otherwise the plain sentence.
        assert calls[0]["body"]["message"] in ("Your tea timer is done.", "Your tea timer is done (late).")

        # Ensure it never fires a second time.
        time.sleep(1.5)
        assert len(ha.service_calls()) == 1
    finally:
        _stop_proc(proc1)
        _stop_proc(proc2)
        llm.stop()
        ha.stop()
