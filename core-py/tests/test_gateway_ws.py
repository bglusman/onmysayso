"""WebSocket tests through the real household endpoint (``create_app(build_household_config(...))``)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest
from onmysayso_protocol import messages as m
from onmysayso_tools.agent import _KNOWN_HOW, _UNKNOWN_WHY, speaker_note
from web_client.server import Config, create_app

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))

from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.gateway import account_tag  # noqa: E402
from household.llm import BrainError, ErrorCategory  # noqa: E402
from household.socratic import CHILD_PROMPT, PROMPT  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- in-process deterministic HTTP fakes


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], owner: Any) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler_cls)


class _LLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        owner: _StubLLM = self.server.owner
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

        if owner.pause_before_step0 and not tool_msgs:
            owner.in_step0.set()
            owner.release_step0.wait(timeout=5.0)

        if tool_msgs:
            last_out = str(tool_msgs[-1].get("content") or "")
            self._sse_text(f"{owner.name} tool_out={last_out}")
            return

        lower = last_user.lower()
        if "listening mode" in lower and "set_listening_mode" in tools:
            self._sse_tool("call_4", "set_listening_mode", {"mode": "wake_word" if "wake" in lower else "always"})
            return
        if "turn on the office light" in lower and "office_light" in tools:
            self._sse_tool("call_1", "office_light", {"on": True})
            return
        if "what time is it" in lower and "get_time" in tools:
            self._sse_tool("call_2", "get_time", {})
            return
        if lower == "set a timer for 5 minutes" and "set_timer" in tools:
            self._sse_tool("call_4", "set_timer", {"seconds": 300})
            return
        if lower.startswith("remember that ") and "remember" in tools:
            self._sse_tool("call_3", "remember", {"fact": last_user[len("remember that ") :]})
            return
        self._sse_text(f"{owner.name} heard: {last_user}")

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
        tc = [{"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        frame = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': tc}}]})}\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _StubLLM:
    def __init__(self, name: str = "LOCAL") -> None:
        self.name = name
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self.pause_before_step0 = False
        self.in_step0 = threading.Event()
        self.release_step0 = threading.Event()
        self._srv = _QuietHTTPServer(_LLMHandler, self)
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
        self.release_step0.set()
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


class _HAHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else None
        path = urlsplit(self.path).path
        self.server.owner.record({"method": "POST", "path": path, "body": body})
        payload = b"[]"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


class _StubHA:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_HAHandler, self)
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

    def clear(self) -> None:
        with self._lock:
            self._reqs.clear()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


# -------------------------------------------------------------------------- ASGI in-process WebSocket driver


class _WSSession:
    def __init__(
        self,
        app: Any,
        *,
        headers: list[tuple[bytes, bytes]] | None = None,
        client: tuple[str, int] | None = ("127.0.0.1", 55000),
        scheme: str = "ws",
    ) -> None:
        self.app = app
        self.to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.scope: dict[str, Any] = {
            "type": "websocket",
            "path": "/ws",
            "query_string": b"",
            "headers": headers or [],
            "scheme": scheme,
            "subprotocols": [],
            "client": client,
        }
        self.task: asyncio.Task[None] | None = None
        self.accepted = False
        self.closed: int | None = None

    async def __aenter__(self) -> _WSSession:
        await self.to_app.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self.app(self.scope, self.to_app.get, self.from_app.put))
        ev = await asyncio.wait_for(self.from_app.get(), 3.0)
        self.accepted = ev["type"] == "websocket.accept"
        if not self.accepted:
            self.closed = ev["code"]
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
            self.closed = ev["code"]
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

    async def hello(self, device_id: str, token: str, *, room: str | None = None) -> dict[str, Any] | bytes | int:
        payload = {
            "type": "hello",
            "protocol": 1,
            "device_id": device_id,
            "token": token,
            "client_kind": "satellite",
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        }
        if room is not None:
            payload["room"] = room
        await self.send(payload)
        return await self.recv()


def _text_of(msgs: list[Any]) -> str:
    return "".join(x["delta"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")


def _make_endpoint(
    tmp_path: Path,
    local: _StubLLM,
    ha: _StubHA,
    *,
    hosted: _StubLLM | None = None,
    prefer_hosted: bool = False,
    gateway_cfg: dict[str, Any] | None = None,
    extra_accounts: dict[str, dict[str, str]] | None = None,
) -> tuple[Any, Config]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "gateway": gateway_cfg or {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": 2,
        },
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-secret-token"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                    "@bob:example.org": {"person": "Bob", "ceiling": "adult"},
                    "@sam:example.org": {"person": "Sam", "ceiling": "child"},
                    "@gus:example.org": {"person": "Gus", "ceiling": "guest"},
                },
            },
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
            {
                "device_id": "hh-kid",
                "token_sha256": _sha("kid-secret-token"),
                "user": "Sam",
                "ceiling": "child",
            },
        ],
        "llm": {"url": local.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "fake-ha-tok", "dry_run": False},
        "decisions": {"router": "off"},
    }
    raw["devices"][0]["attested_accounts"].update(extra_accounts or {})
    if hosted is not None:
        raw["hosted"] = {"url": hosted.url, "model": "stub-hosted", "prefer": prefer_hosted}
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    return create_app(cfg), cfg


def test_socratic_mode_is_per_attested_speaker_and_clears_on_stop(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-secret-token"))["type"] == "hello.ok"
                for account in ("@alice:example.org", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": account,
                                  "score": 0.9, "method": "both"})
                    assert (await s.recv())["state"] == "identified"

                async def turn(tid: str, account: str, utterance: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": utterance,
                                  "speaker": {"account": account}})
                    return _text_of(await s.until("reply.done"))

                alice, bob = "@alice:example.org", "@bob:example.org"
                assert "Socratic dialogue is on" in await turn("s1", alice, "Start Socratic mode")
                assert local.requests == []  # changing style needs no model call
                await turn("s2", alice, "Why do shadows change length?")
                assert PROMPT in local.requests[-1]["messages"][0]["content"]
                alice_tools = local.requests[-1]["tools"]
                await turn("s3", bob, "Why do shadows change length?")
                assert PROMPT not in local.requests[-1]["messages"][0]["content"]
                assert local.requests[-1]["tools"] == alice_tools
                assert "Socratic dialogue is off" in await turn("s4", alice, "Please stop Socratic mode")
                await turn("s5", alice, "Why do shadows change length?")
                assert PROMPT not in local.requests[-1]["messages"][0]["content"]
                assert "Socratic dialogue is on" in await turn("s6", alice, "Start Socratic mode")
                await s.send({"type": "speaker.identify", "account": alice,
                              "score": 0.9, "method": "both"})
                await turn("s7", alice, "Why do shadows change length?")
                assert PROMPT not in local.requests[-1]["messages"][0]["content"]
                assert "Socratic dialogue is on" in await turn("s8", alice, "Start Socratic mode")
            async with _WSSession(app) as fresh:
                assert (await fresh.hello("matrix-gw", "gw-secret-token"))["type"] == "hello.ok"
                await fresh.send({"type": "speaker.identify", "account": "@alice:example.org",
                                  "score": 0.9, "method": "both"})
                assert (await fresh.recv())["state"] == "identified"
                await fresh.send({"type": "turn.start", "turn_id": "new1", "input": "text",
                                  "text": "Why do shadows change length?",
                                  "speaker": {"account": "@alice:example.org"}})
                await fresh.until("reply.done")
                assert PROMPT not in local.requests[-1]["messages"][0]["content"]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_socratic_child_prompt_is_available_but_not_default(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-kid", "kid-secret-token"))["type"] == "hello.ok"

                async def turn(tid: str, utterance: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": utterance})
                    return _text_of(await s.until("reply.done"))

                await turn("s1", "Why does the moon change shape?")
                assert PROMPT not in local.requests[-1]["messages"][0]["content"]
                assert "Socratic dialogue" in await turn("s2", "What learning modes do you have?")
                assert await turn("s3", "Teach me about moon phases Socratically")
                assert CHILD_PROMPT in local.requests[-1]["messages"][0]["content"]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_game_start_ends_socratic_mode_and_game_questions_keep_priority(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-secret-token", room="!study:example.org"))["type"] == "hello.ok"
                account = "@alice:example.org"
                await s.send({"type": "speaker.identify", "account": account,
                              "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"

                async def turn(tid: str, utterance: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": utterance,
                                  "speaker": {"account": account}})
                    return _text_of(await s.until("reply.done"))

                assert "Socratic dialogue is on" in await turn("g1", "Start Socratic mode")
                assert await turn("g2", "Start solo game of questions now")
                state = next(iter(cfg.brain._sessions.values()))
                assert not next(iter(state.socratic_sessions.values())).active
                assert cfg.brain.questions.active(("matrix-gw", "!study:example.org"))
                reply = await turn("g3", "Could we have a Socratic dialogue?")
                assert "stop the game before starting" not in reply.lower()
                assert next(iter(state.socratic_sessions.values())).active
                assert not cfg.brain.questions.active(("matrix-gw", "!study:example.org"))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_unattested_gateway_cannot_persist_learning_mode(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-secret-token"))["type"] == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "u1", "input": "text",
                              "text": "Start learning mode"})
                assert "recognized account" in _text_of(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "u2", "input": "text",
                              "text": "Stop learning mode"})
                assert "Socratic dialogue is off" in _text_of(await s.until("reply.done"))
                assert local.requests == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


@pytest.mark.parametrize(("failure", "words"), [
    (BrainError("scripted: 401 from secret-host", category=ErrorCategory.AUTH), "did not accept the key"),
    (BrainError("scripted: refused by secret-host", category=ErrorCategory.NETWORK), "cannot be reached"),
    (None, "took too long"),
])
def test_a_client_is_told_what_kind_of_failure_kept_the_model_from_answering(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BrainError | None, words: str) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    def fail_chat(*args: Any, **kwargs: Any) -> Any:
        if failure is not None:
            raise failure
        raise TimeoutError

    monkeypatch.setattr(cfg.brain._local_llm, "chat", fail_chat)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-secret-token"))["type"] == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "What is a heat pump?"})
                [error] = [f for f in await s.until("reply.done") if isinstance(f, dict) and f["type"] == "error"]
                assert error["code"] == "internal" and words in error["message"] and "secret-host" not in error["message"]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_failed_topic_launch_does_not_leave_learning_mode_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    def fail_chat(*args: Any, **kwargs: Any) -> Any:
        raise BrainError("scripted failure")

    monkeypatch.setattr(cfg.brain._local_llm, "chat", fail_chat)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-secret-token"))["type"] == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "fail1", "input": "text",
                              "text": "Teach me about gravity Socratically"})
                frames = await s.until("reply.done")
                assert frames[-1]["reason"] == "error"
                assert not _text_of(frames).startswith("Socratic dialogue is on")
                state = next(iter(cfg.brain._sessions.values()))
                assert not next(iter(state.socratic_sessions.values())).active
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


# ---------------------------------------------------------------------------- 7. non-gateway device


def test_7_non_gateway_device_rejects_speaker_msgs_and_ignores_turn_speaker(tmp_path: Path) -> None:
    local = _StubLLM("LOCAL")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                ok = await s.hello("hh-kid", "kid-secret-token")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                # speaker.identify on non-gateway gets non-fatal bad_message (same as unknown type).
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.99,
                    "method": "both",
                })
                err1 = await s.recv()
                assert isinstance(err1, dict) and err1["type"] == "error"
                assert err1["code"] == "bad_message" and err1["fatal"] is False

                await s.send({
                    "type": "speaker.check",
                    "turn_id": "t1",
                    "account": "@alice:example.org",
                    "score": 0.1,
                    "mixed": False,
                })
                err2 = await s.recv()
                assert isinstance(err2, dict) and err2["type"] == "error"
                assert err2["code"] == "bad_message" and err2["fatal"] is False

                # turn.start.speaker is ignored: hh-kid stays a child device (cannot toggle office_light).
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t1",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.99, "mixed": False}},
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert ha.requests == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


# ---------------------------------------------------------------------------- 8. gateway fail-closed & Origin/loopback


def test_a_gateway_elsewhere_is_let_in_over_an_encrypted_connection_only(tmp_path: Path) -> None:
    app, _ = _make_endpoint(tmp_path, _StubLLM("LOCAL"), _StubHA())
    away = ("203.0.113.7", 55000)

    async def hello(token: str, scheme: str, client: tuple[str, int] = away, headers: list[tuple[bytes, bytes]] | None = None) -> str:
        async with _WSSession(app, client=client, scheme=scheme, headers=headers) as s:
            answer = await s.hello("matrix-gw", token)
            assert isinstance(answer, dict)
            return answer.get("code") or answer["type"]

    async def case() -> None:
        assert await hello("gw-secret-token", "wss") == "hello.ok"
        assert await hello("gw-secret-token", "ws") == "unauthorized"
        assert await hello("gw-secret-token", "wss", headers=[(b"origin", b"http://127.0.0.1:8765")]) == "unauthorized"
        assert {await hello("gw-secret-token", "wss", ("203.0.113.9", 1)) for _ in range(12)} == {"hello.ok"}  # the right token never counts
        answers = [await hello("a guess", "wss") for _ in range(9)]
        assert answers[0] == "unauthorized" and answers[-1] == "rate_limited"
        assert await hello("gw-secret-token", "wss") == "rate_limited"  # the right one too: a guesser learns nothing
        assert await hello("gw-secret-token", "wss", ("203.0.113.8", 1)) == "hello.ok"  # another address is not held up
        async with _WSSession(app, client=away, scheme="wss") as s:  # nor is another device behind the same address
            assert (await s.hello("another", "a guess"))["code"] == "unauthorized"
        for _ in range(12):
            assert await hello("a guess", "ws", ("127.0.0.1", 1)) == "unauthorized"
        assert await hello("gw-secret-token", "ws", ("127.0.0.1", 1)) == "hello.ok"  # nor is this machine

    asyncio.run(case())


@pytest.mark.parametrize("args, complaint", [
    (["--host", "0.0.0.0", "--config", "x.json"], "needs --tls-cert"),
    (["--host", "0.0.0.0", "--tls-cert", "c", "--tls-key", "k"], "needs --config"),
    (["--tls-cert", "c"], "go together"),
    (["--tls-key", "k"], "go together"),
    (["--tls-cert", "c", "--tls-key", "k"], "need --config"),
    (["--allow-origin", "https://core.example.org"], "need --config"),
])
def test_the_core_does_not_listen_beyond_this_machine_in_the_clear(args: list[str], complaint: str, capsys: pytest.CaptureFixture[str]) -> None:
    import endpoint
    with pytest.raises(SystemExit):
        endpoint.main(args)
    assert complaint in capsys.readouterr().err


@pytest.mark.parametrize("tls", [[], ["--host", "0.0.0.0", "--tls-cert", "c.pem", "--tls-key", "k.pem"]])
def test_only_a_proxy_on_this_machine_is_believed_and_the_certificate_is_used(tls: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import endpoint
    ran: dict[str, Any] = {}
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    monkeypatch.setattr(endpoint, "_config_from_args", lambda args: None)
    monkeypatch.setattr(endpoint, "create_app", lambda cfg: None)
    monkeypatch.setattr(endpoint.uvicorn, "run", lambda app, **kw: ran.update(kw))
    assert endpoint.main(["--config", "x.json", *tls]) == 0
    assert (ran["proxy_headers"], ran["forwarded_allow_ips"]) == (True, "127.0.0.1,::1")
    files = ran["ssl_certfile"], ran["ssl_keyfile"]
    assert (ran["host"], *files) == (("0.0.0.0", Path("c.pem"), Path("k.pem")) if tls else ("127.0.0.1", None, None))


def test_guessing_is_slowed_after_ten_tries_and_again_one_at_a_time() -> None:
    from web_client.server import RefusedLogins
    now = [0.0]
    refused, peer = RefusedLogins(lambda: now[0], {"kitchen", "hall"}), ("2001:db8::1", 1)
    for _ in range(10):
        assert not refused.blocked(peer, "kitchen")
        refused.add(peer, "kitchen")
    assert refused.blocked(peer, "kitchen") and refused.blocked(("2001:db8::2", 9), "kitchen")  # one /64 is one address
    assert not refused.blocked(peer, "hall") and not refused.blocked(("2001:db8:0:1::1", 1), "kitchen")
    now[0] += 6.1
    assert not refused.blocked(peer, "kitchen")
    refused.add(peer, "kitchen")
    assert refused.blocked(peer, "kitchen")
    for i in range(1500):
        refused.add(peer, f"d{i}")
    assert refused.blocked(peer, "kitchen") and refused.blocked(peer, "another name")  # made-up names free nothing, and count as one
    assert not refused.blocked(peer, "hall")
    for i in range(1500):
        refused.add((f"10.0.{i // 250}.{i % 250}", 1), "kitchen")
    assert len(refused._left) == 1000 and refused.blocked(peer, "kitchen")


def test_an_ipv4_address_written_as_ipv6_is_still_one_address() -> None:
    from web_client.server import RefusedLogins
    refused = RefusedLogins(lambda: 0.0, {"kitchen"})
    for _ in range(10):
        refused.add(("::ffff:203.0.113.7", 1), "kitchen")
    assert refused.blocked(("203.0.113.7", 1), "kitchen") and not refused.blocked(("::ffff:198.51.100.9", 1), "kitchen")


@pytest.mark.parametrize("given, origin", [("https://Core.Example.org:443/", "https://core.example.org"), ("http://core.example.org:80", "http://core.example.org"),
                                           ("https://core.example.org:8765", "https://core.example.org:8765"), ("https://[2001:DB8::1]:8765", "https://[2001:db8::1]:8765")])
def test_the_command_line_reaches_the_household_and_an_origin_is_written_as_a_browser_does(given: str, origin: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import endpoint
    got: list[Any] = []
    monkeypatch.setattr("household.config.load_config", lambda path: SimpleNamespace(web_devices=list, time_scale=1.0, stt=None, tts=None))
    monkeypatch.setattr("household.brain.HouseholdBrain", lambda cfg: None)
    monkeypatch.setattr(endpoint, "create_app", got.append)
    monkeypatch.setattr(endpoint.uvicorn, "run", lambda app, **kw: None)
    endpoint.main(["--config", "x.json", "--port", "443", "--tls-cert", "c", "--tls-key", "k", "--allow-origin", given])
    assert got[0].allowed_origins == {"https://localhost", "https://127.0.0.1", origin}


@pytest.mark.parametrize("bad", ["*", "null", "core.example.org", "https://core.example.org/page", "ftp://core.example.org"])
def test_an_origin_that_no_browser_sends_is_refused(bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    import endpoint
    with pytest.raises(SystemExit):
        endpoint.main(["--config", "x.json", "--allow-origin", bad])
    assert "an origin is" in capsys.readouterr().err


def test_the_web_page_is_let_in_over_https_and_by_its_other_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("household.brain.HouseholdBrain", lambda cfg: None)
    household: Any = SimpleNamespace(web_devices=list, time_scale=1.0, stt=None, tts=None)
    origins = build_household_config(household, host="::1", port=1, tls=True, allow_origin=["https://core.example.org"]).allowed_origins
    assert origins == {"https://localhost:1", "https://127.0.0.1:1", "https://[::1]:1", "https://core.example.org"}


def test_8_gateway_unlisted_uppercase_missing_and_origin_nonloopback_refused(tmp_path: Path) -> None:
    local = _StubLLM("LOCAL")
    hosted = _StubLLM("HOSTED")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha, hosted=hosted, prefer_hosted=True)

    async def case() -> None:
        try:
            # Origin header on a gateway hello (even an allowed origin) -> fatal unauthorized + 4401.
            async with _WSSession(
                app,
                headers=[(b"origin", b"http://127.0.0.1:8765")],
                client=("127.0.0.1", 55001),
            ) as s_orig:
                assert s_orig.accepted
                err = await s_orig.hello("matrix-gw", "gw-secret-token")
                assert isinstance(err, dict) and err["type"] == "error"
                assert err["code"] == "unauthorized" and err["fatal"] is True
                assert await s_orig.recv() == 4401

            # Non-loopback peer on a gateway hello -> fatal unauthorized + 4401.
            async with _WSSession(app, headers=[], client=("10.0.0.5", 55002)) as s_rem:
                assert s_rem.accepted
                err = await s_rem.hello("matrix-gw", "gw-secret-token")
                assert isinstance(err, dict) and err["type"] == "error"
                assert err["code"] == "unauthorized" and err["fatal"] is True
                assert await s_rem.recv() == 4401

            # Missing peer info also fails closed.
            async with _WSSession(app, headers=[], client=None) as s_none:
                assert s_none.accepted
                err = await s_none.hello("matrix-gw", "gw-secret-token")
                assert isinstance(err, dict) and err["type"] == "error"
                assert err["code"] == "unauthorized" and err["fatal"] is True
                assert await s_none.recv() == 4401

            # Loopback without Origin succeeds; unlisted, uppercase, and missing speaker all resolve to unknown.
            async with _WSSession(app, headers=[], client=("::1", 55003)) as s:
                ok = await s.hello("matrix-gw", "gw-secret-token")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                # Identify lowercase @alice:example.org so uppercase check proves no case-folding.
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "both",
                })
                st = await s.recv()
                assert st == {
                    "type": "speaker.state",
                    "account": "@alice:example.org",
                    "state": "identified",
                    "reason": "identified",
                }

                cases = [
                    ("t1", {"account": "@mallory:example.org"}),  # unlisted
                    ("t2", {"account": "@Alice:example.org"}),  # uppercase variant
                    ("t3", None),  # missing speaker field
                ]
                for tid, sp in cases:
                    hosted.clear()
                    ha.clear()
                    payload: dict[str, Any] = {
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": "turn on the office light",
                    }
                    if sp is not None:
                        payload["speaker"] = sp
                    await s.send(payload)
                    msgs = await s.until("reply.done")
                    assert msgs[-1]["reason"] == "complete"
                    # Unknown profile: no DEVICE_CONTROL, no HOSTED_MODELS, guest marker present.
                    assert ha.requests == [], f"unexpected HA call for {tid}"
                    assert hosted.requests == [], f"unexpected hosted call for {tid}"
                    assert "guest mode" in _text_of(msgs).lower()

                # Positive control: exact lowercase @alice:example.org DOES work as attested adult.
                hosted.clear()
                ha.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t4",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_ok = await s.until("reply.done")
                assert msgs_ok[-1]["reason"] == "complete"
                assert len(ha.requests) == 1
                assert len(hosted.requests) >= 1
                assert "guest mode" not in _text_of(msgs_ok).lower()
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        hosted.stop()
        ha.stop()


# ---------------------------------------------------------------------------- 9. non-sticky across speakers


def test_9_speakers_on_one_socket_are_isolated_and_independent(tmp_path: Path) -> None:
    local = _StubLLM("LOCAL")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                ok = await s.hello("matrix-gw", "gw-secret-token")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                # Identify both Alice and Bob on the same connection.
                for acct in ("@alice:example.org", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "score": 0.9, "method": "both"})
                    st = await s.recv()
                    assert isinstance(st, dict) and st["type"] == "speaker.state" and st["state"] == "identified"

                # Alice has a turn with a distinctive topic and stores a fact.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": "remember that my secret destination is Lisbon",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Bob takes a turn on the SAME socket: must NEVER see Alice's history or person.
                local.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b1",
                    "input": "text",
                    "text": "where am I going",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                bob_prompt = json.dumps(local.requests)
                assert "Lisbon" not in bob_prompt
                assert "Alice" not in bob_prompt

                # Demoting Alice does NOT demote Bob.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a2",
                    "input": "text",
                    "text": "hello",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a3",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                msgs_a3 = await s.until("reply.done")
                assert any(
                    isinstance(x, dict) and x["type"] == "speaker.state"
                    and x["account"] == "@alice:example.org" and x["state"] == "unknown"
                    for x in msgs_a3
                )
                assert ha.requests == []

                # Bob is still identified and can toggle the office light.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b2",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                assert len(ha.requests) == 1
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


# ---------------------------------------------------------------------------- 10. mid-turn demotion


def test_10_mid_turn_demotion_refuses_non_local_answer_tools_but_keeps_local_answer(tmp_path: Path) -> None:
    local = _StubLLM("LOCAL")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                ok = await s.hello("matrix-gw", "gw-secret-token")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "voice",
                })
                st = await s.recv()
                assert isinstance(st, dict) and st["type"] == "speaker.state" and st["state"] == "identified"

                # Turn 1 (before demotion): 1st bad turn keeps identity -> office_light ALLOWED.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t1",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.10, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                assert len(ha.requests) == 1

                # Turn 2: pause the LLM in step 0, send late speaker.check that demotes mid-turn,
                # then let LLM request office_light -> must be REFUSED.
                ha.clear()
                local.pause_before_step0 = True
                local.in_step0.clear()
                local.release_step0.clear()

                await s.send({
                    "type": "turn.start",
                    "turn_id": "t2",
                    "input": "text",
                    "text": "turn on the office light",
                    "speaker": {"account": "@alice:example.org"},
                })
                assert await asyncio.to_thread(local.in_step0.wait, 5.0), "LLM did not enter step 0"

                await s.send({
                    "type": "speaker.check",
                    "turn_id": "t2",
                    "account": "@alice:example.org",
                    "score": 0.05,
                    "mixed": False,
                })
                dem_msgs = await s.until("speaker.state")
                assert dem_msgs[-1] == {
                    "type": "speaker.state",
                    "account": "@alice:example.org",
                    "state": "unknown",
                    "reason": "demoted",
                }

                local.release_step0.set()
                t2_msgs = await s.until("reply.done")
                assert t2_msgs[-1]["reason"] == "error"
                assert ha.requests == [], "tool call after mid-turn demotion reached HA"
                assert not _text_of(t2_msgs)

                # Reconnecting with an account claim cannot erase a prior demotion.
                await s.send({"type": "speaker.identify", "account": "@alice:example.org",
                              "score": None, "method": "account"})
                assert (await s.recv())["reason"] == "identify_refused"

                # Weak or absent voice evidence cannot restore a demoted account.
                for method, score in (("voice", None), ("voice", 0.15), ("both", 0.59)):
                    await s.send({"type": "speaker.identify", "account": "@alice:example.org",
                                  "score": score, "method": method})
                    assert (await s.recv())["reason"] == "identify_refused"

                # Re-identify and verify LOCAL_ANSWER tool (get_time) is STILL allowed after mid-turn demotion.
                local.pause_before_step0 = False
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "both",
                })
                assert (await s.recv())["state"] == "identified"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t3",
                    "input": "text",
                    "text": "hi",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.10, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                local.pause_before_step0 = True
                local.in_step0.clear()
                local.release_step0.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t4",
                    "input": "text",
                    "text": "what time is it",
                    "speaker": {"account": "@alice:example.org"},
                })
                assert await asyncio.to_thread(local.in_step0.wait, 5.0)
                await s.send({
                    "type": "speaker.check",
                    "turn_id": "t4",
                    "account": "@alice:example.org",
                    "score": 0.05,
                    "mixed": False,
                })
                await s.until("speaker.state")
                local.release_step0.set()
                t4_msgs = await s.until("reply.done")
                assert t4_msgs[-1]["reason"] == "error"
                assert not _text_of(t4_msgs)
        finally:
            local.release_step0.set()
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


# ---------------------------------------------------------------------------- 11. hello.ok.features & contract examples


def test_11_hello_ok_features_only_for_gateway_and_spec_examples_parse(tmp_path: Path) -> None:
    local = _StubLLM("LOCAL")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s_gw:
                ok_gw = await s_gw.hello("matrix-gw", "gw-secret-token")
                assert isinstance(ok_gw, dict) and ok_gw["type"] == "hello.ok"
                assert ok_gw.get("features") == ["speaker_attestation", "voice_session", "smoke_check", "voice_newcomers_adult"]
                parsed_gw = m.parse_server(json.dumps(ok_gw))
                assert isinstance(parsed_gw, m.HelloOk) and parsed_gw.features == [
                    "speaker_attestation",
                    "voice_session",
                    "smoke_check",
                    "voice_newcomers_adult",
                ]

            async with _WSSession(app) as s_plain:
                ok_plain = await s_plain.hello("hh-alice", "alice-secret-token")
                assert isinstance(ok_plain, dict) and ok_plain["type"] == "hello.ok"
                assert "features" not in ok_plain
                parsed_plain = m.parse_server(json.dumps(ok_plain))
                assert isinstance(parsed_plain, m.HelloOk) and parsed_plain.features is None
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()

    # Every json c2s / json s2c example in client-protocol.md parses and covers the new gateway messages.
    spec = (ROOT / "docs" / "interfaces" / "client-protocol.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```json (c2s|s2c)\n(.*?)\n```", spec, re.S)
    parsed = [(d, (m.parse_client if d == "c2s" else m.parse_server)(raw)) for d, raw in blocks]
    seen_types = {msg.type for _, msg in parsed}
    assert {"speaker.identify", "speaker.check", "speaker.state"} <= seen_types
    assert any(isinstance(msg, m.TurnStart) and msg.speaker is not None for _, msg in parsed)
    assert any(
        isinstance(msg, m.HelloOk) and msg.features == ["speaker_attestation", "voice_session", "smoke_check", "voice_newcomers_adult"]
        for _, msg in parsed
    )


# ---------------------------------------------------------------------------- 12. canary utterance never in logs


def test_12_canary_utterance_and_clear_account_never_appear_in_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    local = _StubLLM("LOCAL")
    ha = _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    canaries = (
        "CANARY_ATTESTED_UTTERANCE_111",
        "CANARY_DEMOTED_UTTERANCE_222",
        "CANARY_UNATTESTED_UTTERANCE_333",
    )

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                ok = await s.hello("matrix-gw", "gw-secret-token")
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                # Unattested turn.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "u1",
                    "input": "text",
                    "text": canaries[2],
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Attested turn.
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "both",
                })
                await s.recv()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": canaries[0],
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Demote then run a demoted turn.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "d1",
                    "input": "text",
                    "text": "check one",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "d2",
                    "input": "text",
                    "text": canaries[1],
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()

    logged = "\n".join(r.getMessage() for r in caplog.records)
    for canary in canaries:
        assert canary not in logged, f"canary leaked into logs: {canary}"
    assert "@alice:example.org" not in logged, "clear account leaked into logs"
    assert account_tag("@alice:example.org") in logged, "expected hashed account tag in logs"


# ---------------------------------------------------------------------------- set_listening_mode (wake-word toggle)


def _listening_case(tmp_path: Path, scenario: Any) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-secret-token"))["type"] == "hello.ok"
                await scenario(s, local)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


async def _identify(s: _WSSession, account: str) -> None:
    await s.send({"type": "speaker.identify", "account": account, "score": 0.9, "method": "both"})
    assert (await s.recv())["state"] == "identified"


async def _say(s: _WSSession, tid: str, account: str, text: str, hint: str | None = None) -> list[Any]:
    frame: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": text,
                             "speaker": {"account": account}}
    if hint:
        frame["privacy_hint"] = hint
    await s.send(frame)
    return await s.until("reply.done")


def test_an_identified_adult_switches_the_listening_mode_with_one_frame_before_reply_done(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        out = await _say_in_mode(s, "l1", "@alice:example.org", "the listening mode: wake word", "always")
        assert "set_listening_mode" in local.requests[-1]["tools"]
        frames = [x for x in out if x["type"] == "listening.mode"]
        assert frames == [{"type": "listening.mode", "turn_id": "l1", "mode": "wake_word"}]
        assert out[-1]["type"] == "reply.done" and out.index(frames[0]) < len(out) - 1
        assert m.parse_server(json.dumps(frames[0])) == m.ListeningMode("l1", "wake_word")
        out = await _say_in_mode(s, "l2", "@alice:example.org", "the listening mode: always", "wake_word")
        assert [x["mode"] for x in out if x["type"] == "listening.mode"] == ["always"]
        out = await _say(s, "l3", "@alice:example.org", "the listening mode: always")  # a device whose mode is fixed does not say
        assert "set_listening_mode" not in local.requests[-1]["tools"] and not [x for x in out if x["type"] == "listening.mode"]

    _listening_case(tmp_path, scenario)


@pytest.mark.parametrize("account,hint", [
    ("@sam:example.org", None),      # a child
    ("@gus:example.org", None),      # a guest ceiling
    ("@alice:example.org", "guest"),  # an adult lowered to guest by the client hint
])
def test_children_guests_and_hinted_guests_are_not_offered_the_tool_and_send_no_frame(
        tmp_path: Path, account: str, hint: str | None) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, account)
        out = await _say_in_mode(s, "l1", account, "the listening mode: wake word", "always", hint=hint)
        assert "set_listening_mode" not in local.requests[-1]["tools"]
        assert not [x for x in out if x["type"] == "listening.mode"]

    _listening_case(tmp_path, scenario)


def test_an_unidentified_speaker_cannot_change_the_listening_mode(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        out = await _say(s, "l1", "@alice:example.org", "the listening mode: wake word")  # never identified
        assert not [x for x in out if x["type"] == "listening.mode"]
        assert all("set_listening_mode" not in r["tools"] for r in local.requests)

    _listening_case(tmp_path, scenario)


def test_a_demoted_adult_cannot_change_the_listening_mode(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        for tid in ("d1", "d2"):  # two bad voice checks demote (demote_after_consecutive = 2)
            await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": "hello there",
                          "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}}})
            await s.until("reply.done")
        out = await _say(s, "l1", "@alice:example.org", "the listening mode: wake word")
        assert not [x for x in out if x["type"] == "listening.mode"]
        assert "set_listening_mode" not in local.requests[-1]["tools"]

    _listening_case(tmp_path, scenario)


def test_dispatching_the_tool_is_refused_without_the_adult_decision() -> None:
    """The dispatch gate stands on its own: a model that names the tool for a guest or child decision gets a refusal."""
    from household.authority import dispatch_tool
    from household.listening import ListeningRequest
    from household.policy import decide_turn
    from onmysayso_tools.tools import ToolContext

    class _Assistant:
        listening = ListeningRequest()

    ctx = ToolContext(_Assistant(), None, "x", "s")  # type: ignore[arg-type]
    for ceiling, user, hint in (("child", "Sam", False), ("guest", None, False), ("adult", "Alice", True),
                                ("unknown", None, False)):
        decision = decide_turn(ceiling=ceiling, user=user, mode="normal", guest_hint=hint)
        assert dispatch_tool("set_listening_mode", {"mode": "wake_word"}, ctx, decision=decision).startswith("refused")
    assert _Assistant.listening.requested is None
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert dispatch_tool("set_listening_mode", {"mode": "sometimes"}, ctx, decision=adult).startswith("error")
    assert dispatch_tool("set_listening_mode", {"mode": "always"}, ctx, decision=adult).startswith("ok")
    assert _Assistant.listening.requested == "always"


# ---------------------------------------------------------------------------- the call reports its listening mode


async def _say_in_mode(s: _WSSession, tid: str, account: str, text: str, mode: str | None,
                       max_words: int | None = None, hint: str | None = None) -> list[Any]:
    frame: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": text,
                             "speaker": {"account": account}}
    if mode is not None:
        frame["listening_mode"] = mode
    if max_words is not None:
        frame["reply_max_words"] = max_words
    if hint is not None:
        frame["privacy_hint"] = hint
    await s.send(frame)
    return await s.until("reply.done")


def test_the_model_is_told_the_listening_mode_the_call_reports(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        await _say_in_mode(s, "p1", "@alice:example.org", "hello there", "wake_word")
        system = str(local.requests[-1]["messages"][0]["content"])
        assert "Listening mode of this voice call right now: wake_word" in system
        await _say_in_mode(s, "p2", "@alice:example.org", "hello there", "always")
        assert "Listening mode of this voice call right now: always" in str(local.requests[-1]["messages"][0]["content"])
        await _say_in_mode(s, "p3", "@alice:example.org", "hello there", None)  # an older client says nothing: no claim
        assert "Listening mode of this voice call" not in str(local.requests[-1]["messages"][0]["content"])

    _listening_case(tmp_path, scenario)


def test_asking_for_the_mode_the_call_is_already_in_changes_nothing_and_says_so(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        out = await _say_in_mode(s, "w1", "@alice:example.org", "the listening mode: wake word", "wake_word")
        assert not [x for x in out if x["type"] == "listening.mode"]  # no frame: nothing changes
        said = _text_of(out)
        assert "no change" in said and "already in wake word mode" in said  # the tool's own truthful answer
        out = await _say_in_mode(s, "w2", "@alice:example.org", "the listening mode: always", "wake_word")
        assert [x["mode"] for x in out if x["type"] == "listening.mode"] == ["always"]  # a real change still goes out
        assert "ok: listening mode will change" in _text_of(out)

    _listening_case(tmp_path, scenario)


def test_a_sequence_of_disable_disable_enable_wake_word_over_the_websocket(tmp_path: Path) -> None:
    """A model can answer 'already set' to every request without ever calling the tool. Plain commands are
    handled by the core itself, with the mode the call reports, so a model that ignores the tool cannot get it wrong."""
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        out = await _say_in_mode(s, "o1", "@alice:example.org", "disable wake word", "wake_word")
        assert [x["mode"] for x in out if x["type"] == "listening.mode"] == ["always"]  # changed, one frame
        assert "always listening mode" in _text_of(out) and "already" not in _text_of(out)
        out = await _say_in_mode(s, "o2", "@alice:example.org", "disable wake word", "always")  # the client now reports always
        assert not [x for x in out if x["type"] == "listening.mode"]
        assert "already in always listening mode" in _text_of(out)
        out = await _say_in_mode(s, "o3", "@alice:example.org", "Enable wake word.", "always")
        assert [x["mode"] for x in out if x["type"] == "listening.mode"] == ["wake_word"]
        assert "wake word mode" in _text_of(out) and "already" not in _text_of(out)
        out = await _say_in_mode(s, "o4", "@alice:example.org", "Disable weak word.", "wake_word")  # a common mishearing
        assert [x["mode"] for x in out if x["type"] == "listening.mode"] == ["always"]
        assert local.requests == []  # none of this reached the model

    _listening_case(tmp_path, scenario)


def test_a_plain_listening_command_from_a_guest_or_unidentified_speaker_changes_nothing(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        out = await _say_in_mode(s, "g1", "@alice:example.org", "disable wake word", "wake_word")  # never identified
        assert not [x for x in out if x["type"] == "listening.mode"]
        await _identify(s, "@alice:example.org")
        await s.send({"type": "turn.start", "turn_id": "g2", "input": "text", "text": "disable wake word",
                      "speaker": {"account": "@alice:example.org"}, "privacy_hint": "guest", "listening_mode": "wake_word"})
        assert not [x for x in await s.until("reply.done") if x["type"] == "listening.mode"]

    _listening_case(tmp_path, scenario)


def test_the_word_limit_is_in_the_prompt_only_when_the_voice_client_asks_for_one(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")
        await _say_in_mode(s, "r1", "@alice:example.org", "hello there", "always", 40)
        assert "Answer in at most 40 words" in str(local.requests[-1]["messages"][0]["content"])
        await _say_in_mode(s, "r2", "@alice:example.org", "hello there", "always")
        assert "at most" not in str(local.requests[-1]["messages"][0]["content"])  # a text client is not asked to be brief

    _listening_case(tmp_path, scenario)


def test_a_game_reply_is_marked_verbatim_and_an_ordinary_reply_is_not(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-secret-token", room="!study:example.org"))["type"] == "hello.ok"
                await _identify(s, "@alice:example.org")
                out = await _say_in_mode(s, "v1", "@alice:example.org", "hello there", "always", 40)
                assert out[-1].get("verbatim") is None
                assert out[-1]["game_active"] is False and out[-1]["program_running"] is False
                out = await _say_in_mode(s, "v2", "@alice:example.org", "Start solo game of questions now", "always", 40)
                assert out[-1]["type"] == "reply.done" and out[-1]["verbatim"] is True
                assert m.parse_server(json.dumps(out[-1])) == m.ReplyDone("v2", "complete", verbatim=True, game_active=True, program_running=False)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_a_verbatim_mark_is_keyed_by_account_and_turn_so_another_account_cannot_take_it(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    _, cfg = _make_endpoint(tmp_path, local, ha)
    try:
        brain = cfg.brain
        brain._verbatim[("@alice:example.org", "t-1")] = None  # type: ignore[attr-defined]
        assert brain.take_verbatim("@bob:example.org", "t-1") is False  # type: ignore[attr-defined]
        assert brain.take_verbatim(None, "t-1") is False  # type: ignore[attr-defined]
        assert brain.take_verbatim("@alice:example.org", "t-1") is True  # type: ignore[attr-defined]
        assert brain.take_verbatim("@alice:example.org", "t-1") is False  # type: ignore[attr-defined]  # once only
    finally:
        local.stop()
        ha.stop()


async def _identified(s: _WSSession, account: str, room: str | None = None) -> None:
    assert (await s.hello("matrix-gw", "gw-secret-token", room=room))["type"] == "hello.ok"
    await s.send({"type": "speaker.identify", "account": account, "score": 0.9, "method": "both"})
    assert (await s.recv())["state"] == "identified"


async def _say_as(s: _WSSession, account: str, tid: str, text: str, score: float | None = None) -> list[Any]:
    speaker: dict[str, Any] = {"account": account}
    if score is not None:
        speaker["check"] = {"score": score, "mixed": False}
    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text, "speaker": speaker})
    return await s.until("reply.done")


def test_the_hosted_judge_hears_only_a_solo_game_and_review_needs_an_adult(tmp_path: Path) -> None:
    local, ha, hosted = _StubLLM(), _StubHA(), _StubLLM("HOSTED")
    app, cfg = _make_endpoint(tmp_path, local, ha, hosted=hosted,
                              extra_accounts={"@tina:example.org": {"person": "Tina", "ceiling": "teen"}})
    judged: list[str] = []

    class _Judge:
        def judge(self, previous: str, current: str, facts: Any) -> str:
            judged.append(current)
            return "valid"

    alice, bob, tina = "@alice:example.org", "@bob:example.org", "@tina:example.org"

    async def case() -> None:
        try:
            cfg.brain._questions_judge = _Judge()
            async with _WSSession(app) as a:
                await _identified(a, alice, room="!solo:example.org")
                await _say_as(a, alice, "a1", "Start solo game of questions now")
                await _say_as(a, alice, "a2", "Why is the sky blue?")
                await _say_as(a, alice, "a3", "Who painted it that colour?")
                assert judged, "positive control: an adult's solo move reaches the hosted judge"
            judged.clear()
            async with _WSSession(app) as a, _WSSession(app) as b:
                await _identified(a, alice, room="!pair:example.org")
                await _identified(b, bob, room="!pair:example.org")
                for who, sock, tid, text in ((alice, a, "p1", "start the game of questions"),
                                            (alice, a, "p2", "two on separate devices"),
                                            (bob, b, "p3", "we both know the rules"),
                                            (alice, a, "p4", "yes we know the rules, start"),
                                            (alice, a, "p5", "Why is the sea salty?"),
                                            (bob, b, "p6", "Who salted it?")):
                    await _say_as(sock, who, tid, text)
                game = cfg.brain.questions._get(("matrix-gw", "!pair:example.org"))
                assert game.phase == "playing" and len(game.players) == 2
                assert judged == [], "a shared game's moves stay local"
            cfg.brain.questions._review_sink = lambda exchanges: None
            async with _WSSession(app) as a:
                await _identified(a, alice, room="!review:example.org")
                reply = _text_of(await _say_as(a, alice, "r1", "Start a solo questions playtest"))
                assert "unavailable" not in reply.lower(), reply  # positive control: an adult is offered review
            async with _WSSession(app) as t:
                await _identified(t, tina, room="!teen:example.org")
                reply = _text_of(await _say_as(t, tina, "t1", "Start a solo questions playtest"))
                assert "unavailable for this account" in reply.lower(), reply
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
        hosted.stop()


def test_a_demotion_on_one_connection_holds_on_another(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    alice = "@alice:example.org"

    async def case() -> None:
        try:
            async with _WSSession(app) as a, _WSSession(app) as b:
                await _identified(a, alice)
                await _identified(b, alice)
                await _say_as(b, alice, "b1", "turn on the office light")
                assert len(ha.requests) == 1, "positive control: the second connection has the adult's authority"
                ha.clear()
                await _say_as(a, alice, "a1", "hi", score=0.05)
                await a.send({"type": "turn.start", "turn_id": "a2", "input": "text", "text": "hi",
                              "speaker": {"account": alice, "check": {"score": 0.05, "mixed": False}}})
                seen = await a.until("reply.done")
                assert any(x.get("reason") == "demoted" for x in seen if isinstance(x, dict))
                await _say_as(b, alice, "b2", "turn on the office light")
                assert ha.requests == [], "the demoted account kept its authority on another connection"
                await b.send({"type": "speaker.identify", "account": alice, "score": None, "method": "account"})
                assert (await b.until("speaker.state"))[-1]["reason"] == "identify_refused"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


@pytest.mark.parametrize("hint", ["guest", "restricted", "teen"])
def test_a_lowering_hint_on_an_identified_adult_withholds_devices(tmp_path: Path, hint: str) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    alice = "@alice:example.org"

    async def turn(s: _WSSession, tid: str, privacy_hint: str | None) -> list[str]:
        local.clear()
        msg: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text",
                               "text": "turn on the office light", "speaker": {"account": alice}}
        if privacy_hint:
            msg["privacy_hint"] = privacy_hint
        await s.send(msg)
        await s.until("reply.done")
        return local.requests[0]["tools"]

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                await _identified(s, alice)
                assert "office_light" in await turn(s, "t1", None), "positive control"
                ha.clear()
                offered = await turn(s, "t2", hint)
                if hint == "restricted":  # what [participants] grants an unlisted account: answers and timers only
                    assert not {"office_light", "web_search", "fetch_url", "remember", "memory_search"} & set(offered)
                    assert "set_timer" in offered
                    assert ha.requests == []
                elif hint == "teen":
                    assert "office_light" in offered and not {"web_search", "fetch_url"} & set(offered)
                else:
                    assert not {"remember", "memory_search", "forget"} & set(offered)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_a_restricted_accounts_timer_survives_leaving_the_call(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    alice = "@alice:example.org"
    cancelled: list[str] = []
    cancel_all = cfg.brain.timers.cancel_all

    def spy(device_id: str, *, owner: str) -> Any:
        cancelled.append(owner)
        return cancel_all(device_id, owner=owner)

    async def case() -> None:
        try:
            cfg.brain.timers.cancel_all = spy
            async with _WSSession(app) as s:
                await _identified(s, alice)
                await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "set a timer for 5 minutes",
                              "privacy_hint": "restricted", "speaker": {"account": alice}})
                await s.until("reply.done")
                assert cfg.brain.timers.open_items("matrix-gw", owner="alice", quiet=True), "the turn set no timer"
            await asyncio.sleep(0.1)
            assert cancelled and all(o.startswith("~unknown:") for o in cancelled)
            assert cfg.brain.timers.open_items("matrix-gw", owner="alice", quiet=True), "the person's timer was dropped"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


@pytest.mark.parametrize("ceiling", ["teen", "child"])
def test_a_teens_or_childs_game_moves_never_reach_the_hosted_judge(tmp_path: Path, ceiling: str) -> None:
    local, ha, hosted = _StubLLM(), _StubHA(), _StubLLM("HOSTED")
    kid = "@kit:example.org"
    app, cfg = _make_endpoint(tmp_path, local, ha, hosted=hosted,
                              extra_accounts={kid: {"person": "Kit", "ceiling": ceiling}})
    judged: list[str] = []

    class _Judge:
        def judge(self, previous: str, current: str, facts: Any) -> str:
            judged.append(current)
            return "valid"

    async def case() -> None:
        try:
            cfg.brain._questions_judge = _Judge()
            # The game is not offered to a child unless the household says so; the judge rule holds when it does.
            cfg.brain._cfg = dataclasses.replace(cfg.brain._cfg, questions_allow_children=True)
            async with _WSSession(app) as s:
                await _identified(s, kid, room="!kit:example.org")
                await _say_as(s, kid, "k1", "Start solo game of questions now")
                await _say_as(s, kid, "k2", "Why is the sky blue?")
                await _say_as(s, kid, "k3", "Who painted it that colour?")
                game = cfg.brain.questions._get(("matrix-gw", "!kit:example.org"))
                assert game.phase == "playing", "positive control: the moves were played"
                assert judged == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
        hosted.stop()


def test_private_and_context_private_turns_send_no_words_to_a_remote_memory(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    import household.brain as brain_module
    from onmysayso_memory.memory import Viewer

    local, ha = _StubLLM(), _StubHA()
    alice, tina = "@alice:example.org", "@tina:example.org"
    app, cfg = _make_endpoint(tmp_path, local, ha, extra_accounts={tina: {"person": "Tina", "ceiling": "teen"}})
    views: list[Any] = []
    queries: list[str] = []
    build = brain_module.memory_for_turn

    def spy(*args: Any, **kwargs: Any) -> Any:
        views.append(build(*args, **kwargs))
        return views[-1]

    monkeypatch.setattr(brain_module, "memory_for_turn", spy)

    async def case() -> None:
        try:
            backend = cfg.brain._memory_policy.backend
            backend.capabilities = lambda: {"remote": True}
            backend.search = lambda query, *a, **k: queries.append(query) or []
            async def said(s: _WSSession, account: str, tid: str, hint: str | None) -> None:
                msg: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": "my secret plan",
                                       "speaker": {"account": account}}
                if hint:
                    msg["privacy_hint"] = hint
                await s.send(msg)
                await s.until("reply.done")
                queries.clear()
                views[-1].search("my secret plan", Viewer(account, local=True, guest=False))

            async with _WSSession(app) as s:
                await _identified(s, alice)
                await said(s, alice, "n1", None)
                assert queries == ["my secret plan"], "positive control: a normal turn may search the remote backend"
                await said(s, alice, "p1", "private")
                assert queries == [], "a private turn sent its words to the remote backend"
            async with _WSSession(app) as s:
                await _identified(s, tina)
                await said(s, tina, "t1", None)
                assert queries == ["my secret plan"], "positive control: a teen's first turn holds nothing private"
                await said(s, tina, "t2", None)  # the history in the prompt is now private to the teen
                assert queries == [], "a context-private turn sent its words to the remote backend"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_the_model_is_told_how_a_shared_microphone_knows_who_speaks(tmp_path: Path) -> None:
    async def scenario(s: _WSSession, local: _StubLLM) -> None:
        await _identify(s, "@alice:example.org")

        async def told(tid: str, voice: dict[str, Any] | None) -> str:
            speaker = {"account": "@alice:example.org", **({} if voice is None else {"voice": voice})}
            await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": "hello there", "speaker": speaker})
            await s.until("reply.done")
            return str(local.requests[-1]["messages"][0]["content"])

        assert "You recognized this person by their voice" in await told("k1", {"how": "voice", "saved": ["alice"]})
        assert "It sounds most like Bob" in await told("k2", {"how": "none", "why": "not_alike", "nearest": "bob"})
        assert "told nothing about their voice" in await told("k3", None)  # a device of one person, or an older client

    _listening_case(tmp_path, scenario)


def test_everything_a_device_can_say_about_a_voice_has_words() -> None:
    for how in m.VOICE_HOW:
        for why in (None, *m.VOICE_WHY):
            assert speaker_note(m.SpeakerVoice(how, why), names=True)
    assert set(m.VOICE_HOW) == set(_KNOWN_HOW) and set(m.VOICE_WHY) == set(_UNKNOWN_WHY)


def test_only_a_gateway_device_can_say_how_a_voice_is_known(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-secret-token"))["type"] == "hello.ok"
                voice = {"how": "none", "why": "not_alike", "nearest": "bob", "saved": ["bob"]}
                await s.send({"type": "turn.start", "turn_id": "k1", "input": "text", "text": "hello there",
                              "speaker": {"account": "@alice:example.org", "voice": voice}})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
        prompt = str(local.requests[-1]["messages"][0]["content"])
    finally:
        local.stop()
        ha.stop()
    assert "told nothing about their voice" in prompt and "Bob" not in prompt


def test_reply_done_says_stop_has_something_to_reach_while_learning_mode_is_on(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                alice = "@alice:example.org"
                assert (await s.hello("matrix-gw", "gw-secret-token"))["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": alice, "score": 0.9, "method": "both"})
                assert (await s.recv())["state"] == "identified"

                async def done(tid: str, utterance: str) -> Any:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": utterance,
                                  "speaker": {"account": alice}})
                    return (await s.until("reply.done"))[-1]

                assert (await done("l1", "Start Socratic mode"))["program_running"] is True
                assert (await done("l2", "Please stop Socratic mode"))["program_running"] is False
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_game_timeout_reports_running_program_flag(tmp_path: Path) -> None:
    from household.programs import BackgroundPrograms, ProgramLimits, _Job

    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    cfg.brain._background = BackgroundPrograms(limits=ProgramLimits(), per_person=2, tell=lambda *a: None)  # type: ignore[attr-defined]

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                alice = "@alice:example.org"
                room = "!study:example.org"
                assert (await s.hello("matrix-gw", "gw-secret-token", room=room))["type"] == "hello.ok"
                await _identify(s, alice)
                out = await _say_in_mode(s, "g1", alice, "Start solo game of questions now", "always", 40)
                assert out[-1]["game_active"] is True and out[-1]["program_running"] is False
                # Put a live background job on Alice's owner id (different session id to prove owner match).
                st = next(iter(cfg.brain._sessions.values()))  # type: ignore[attr-defined]
                assert st.delivery_owner is not None
                job = _Job(owner=st.delivery_owner, session="other-session", device="matrix-gw", asked="", zone=None)
                assert cfg.brain._background.admit(job)  # type: ignore[attr-defined]
                # Pause the game via stop_asked timeout: game_active becomes False while job keeps running.
                game = cfg.brain.questions._get(("matrix-gw", room))  # type: ignore[attr-defined]
                assert game is not None
                game.phase = "playing"
                game.turn = alice
                game.stop_asked = True
                await s.send({"type": "turn.start", "turn_id": "gt1", "input": "game_timeout",
                              "speaker": {"account": alice}})
                msgs = await s.until("reply.done")
                assert any("paused" in x.get("delta", "").lower() for x in msgs if x["type"] == "reply.text")
                assert msgs[-1]["reason"] == "complete"
                assert msgs[-1]["game_active"] is False
                assert msgs[-1]["program_running"] is True
                # Once the job ends, a subsequent empty timeout clears program_running too.
                job.end()
                await s.send({"type": "turn.start", "turn_id": "gt2", "input": "game_timeout",
                              "speaker": {"account": alice}})
                msgs2 = await s.until("reply.done")
                assert msgs2[-1]["game_active"] is False and msgs2[-1]["program_running"] is False
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_empty_game_timeout_in_setup_keeps_game_active_flag(tmp_path: Path) -> None:
    from household.programs import BackgroundPrograms, ProgramLimits, _Job

    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    cfg.brain._background = BackgroundPrograms(limits=ProgramLimits(), per_person=2, tell=lambda *a: None)  # type: ignore[attr-defined]

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                alice = "@alice:example.org"
                room = "!study:example.org"
                assert (await s.hello("matrix-gw", "gw-secret-token", room=room))["type"] == "hello.ok"
                await _identify(s, alice)
                out = await _say_in_mode(s, "s1", alice, "Start the game of questions now", "always", 40)
                assert out[-1]["game_active"] is True
                assert cfg.brain.questions.active(("matrix-gw", room))  # type: ignore[attr-defined]
                # Empty timeout during setup: no ruling spoken, game still active.
                await s.send({"type": "turn.start", "turn_id": "gt1", "input": "game_timeout",
                              "speaker": {"account": alice}})
                msgs = await s.until("reply.done")
                assert not [x for x in msgs if x["type"] == "reply.text"]
                assert msgs[-1]["reason"] == "complete"
                assert msgs[-1]["game_active"] is True
                assert msgs[-1]["program_running"] is False
                # With a background job also running during setup, both flags stay True.
                st = next(iter(cfg.brain._sessions.values()))  # type: ignore[attr-defined]
                assert st.delivery_owner is not None
                job = _Job(owner=st.delivery_owner, session="other-session", device="matrix-gw", asked="", zone=None)
                assert cfg.brain._background.admit(job)  # type: ignore[attr-defined]
                await s.send({"type": "turn.start", "turn_id": "gt2", "input": "game_timeout",
                              "speaker": {"account": alice}})
                msgs2 = await s.until("reply.done")
                assert msgs2[-1]["game_active"] is True and msgs2[-1]["program_running"] is True
                # A guest hint must never receive live game or program flags.
                await s.send({"type": "turn.start", "turn_id": "gt3", "input": "game_timeout",
                              "privacy_hint": "guest", "speaker": {"account": alice}})
                msgs3 = await s.until("reply.done")
                assert msgs3[-1]["game_active"] is False and msgs3[-1]["program_running"] is False
                job.end()
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
