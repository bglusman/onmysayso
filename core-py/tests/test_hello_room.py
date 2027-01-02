"""Core-py unit/WebSocket tests for ``hello.room`` reaching ``TurnContext.room`` and gateway-only honouring."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from onmysayso_protocol import messages as m
from web_client.server import Config, create_app

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.brain import _HistoryKey, build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.gateway import account_tag  # noqa: E402
from household.memory_view import ConnectionHistory  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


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
        messages = body.get("messages") or []
        last_user = ""
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = str(msg.get("content") or "")
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        frame = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': f'noted: {last_user}'}}]})}\n\n"
        self.wfile.write(frame.encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _StubLLM:
    def __init__(self) -> None:
        self._srv = _QuietHTTPServer(_LLMHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self) -> None:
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
        if length > 0:
            self.rfile.read(length)
        urlsplit(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b"[]")
        self.wfile.flush()


class _StubHA:
    def __init__(self) -> None:
        self._srv = _QuietHTTPServer(_HAHandler, self)
        self.port = self._srv.server_address[1]
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._th.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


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


def _db_texts(db_path: Path) -> list[str]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT text FROM events WHERE forgotten_at IS NULL ORDER BY id").fetchall()
    return [str(r[0]) for r in rows]


def _make_endpoint(tmp_path: Path, llm: _StubLLM, ha: _StubHA, *, work_room: str) -> tuple[Any, Config, Path, Path]:
    db_dir = tmp_path / "zones_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    home_db = db_dir / "home.sqlite"
    work_db = db_dir / "work.sqlite"

    people_p = tmp_path / "people.toml"
    people_p.write_text(
        "[people.alice]\n"
        'profile = "adult"\n'
        'matrix = ["@alice:example.org"]\n'
        'devices = ["hh-alice"]\n'
        "\n"
        "[privacy]\n"
        "store_guests = false\n"
        "store_children = true\n",
        encoding="utf-8",
    )
    zones_p = tmp_path / "zones.toml"
    zones_p.write_text(
        'default_zone = "home"\n'
        "\n"
        "[zones.home]\n"
        'engine = "log"\n'
        'readers = ["alice"]\n'
        "cross_zone_read = []\n"
        "allow_person_private = true\n"
        "[zones.home.location]\n"
        'kind = "local"\n'
        f'path = "{home_db}"\n'
        "\n"
        "[zones.work]\n"
        'engine = "log"\n'
        'readers = ["alice"]\n'
        "cross_zone_read = []\n"
        "allow_person_private = true\n"
        "[zones.work.location]\n"
        'kind = "local"\n'
        f'path = "{work_db}"\n'
        "\n"
        "[[rules]]\n"
        'zone = "work"\n'
        f'rooms = ["{work_room}"]\n',
        encoding="utf-8",
    )
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "memory": {"zones_path": str(zones_p), "people_path": str(people_p)},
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
        ],
        "llm": {"url": llm.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "ha-tok", "dry_run": True},
    }
    cfg = build_household_config(parse_config(raw), host="127.0.0.1", port=8765)
    return create_app(cfg), cfg, home_db, work_db


def test_hello_room_reaches_zone_router_for_gateway_only_and_logs_tag_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    canary_room = "!CANARY_WORK_ROOM_77:example.org"
    llm = _StubLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha, work_room=canary_room)

    async def case() -> None:
        try:
            # Gateway device with hello.room matching the work zone rule -> memory lands in work.sqlite.
            async with _WSSession(app) as s_gw:
                await s_gw.send({
                    "type": "hello",
                    "protocol": 1,
                    "device_id": "matrix-gw",
                    "token": "gw-tok",
                    "client_kind": "satellite",
                    "room": canary_room,
                })
                ok = await s_gw.recv()
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"

                await s_gw.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": None,
                    "method": "account",
                })
                st = await s_gw.recv()
                assert isinstance(st, dict) and st["type"] == "speaker.state" and st["state"] == "identified"

                await s_gw.send({
                    "type": "turn.start",
                    "turn_id": "gw1",
                    "input": "text",
                    "text": "gateway work note",
                    "speaker": {"account": "@alice:example.org"},
                })
                assert (await s_gw.until("reply.done"))[-1]["reason"] == "complete"

            # Non-gateway device sending the SAME hello.room -> ignored; memory lands in default home.sqlite.
            async with _WSSession(app) as s_plain:
                await s_plain.send({
                    "type": "hello",
                    "protocol": 1,
                    "device_id": "hh-alice",
                    "token": "alice-tok",
                    "client_kind": "web",
                    "room": canary_room,
                })
                ok2 = await s_plain.recv()
                assert isinstance(ok2, dict) and ok2["type"] == "hello.ok"

                await s_plain.send({
                    "type": "turn.start",
                    "turn_id": "p1",
                    "input": "text",
                    "text": "non-gateway home note",
                })
                assert (await s_plain.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    assert any("gateway work note" in t for t in _db_texts(work_db))
    assert not any("gateway work note" in t for t in _db_texts(home_db))
    assert any("non-gateway home note" in t for t in _db_texts(home_db))
    assert not any("non-gateway home note" in t for t in _db_texts(work_db))

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert canary_room not in logged
    assert account_tag(canary_room) in logged
    turns = [json.loads(r.getMessage().removeprefix("core_turn ")) for r in caplog.records
             if r.getMessage().startswith("core_turn ")]
    assert len(turns) == 2
    assert all(t["outcome"] == "complete" and t["ms"]["core_total"] >= 0 for t in turns)
    assert all("policy_setup" in t["ms"] and "response_end" in t["timestamps_ms"] for t in turns)
    assert "gateway work note" not in json.dumps(turns)


def test_gateway_voice_disconnect_ends_room_game(tmp_path: Path) -> None:
    room = "!GAME_ROOM:example.org"
    llm = _StubLLM()
    ha = _StubHA()
    app, cfg, _, _ = _make_endpoint(tmp_path, llm, ha, work_room=room)

    async def case() -> None:
        try:
            async with _WSSession(app) as session:
                await session.send({
                    "type": "hello", "protocol": 1, "device_id": "matrix-gw",
                    "token": "gw-tok", "client_kind": "satellite", "room": room,
                })
                assert (await session.recv())["type"] == "hello.ok"
                await session.send({"type": "speaker.identify", "account": "@alice:example.org",
                                    "score": None, "method": "account"})
                assert (await session.recv())["state"] == "identified"
                await session.send({
                    "type": "turn.start", "turn_id": "game1", "input": "text",
                    "text": "Play the game of questions with two people on this phone",
                    "speaker": {"account": "@alice:example.org"},
                })
                assert (await session.until("reply.done"))[-1]["reason"] == "complete"
                assert cfg.brain.questions.exists(("matrix-gw", room))
            assert not cfg.brain.questions.exists(("matrix-gw", room))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_gateway_game_timeout_scores_silence_and_non_gateway_is_denied(tmp_path: Path) -> None:
    room = "!GAME_ROOM:example.org"
    account = "@alice:example.org"
    llm, ha = _StubLLM(), _StubHA()
    app, cfg, _, _ = _make_endpoint(tmp_path, llm, ha, work_room=room)

    async def case() -> None:
        try:
            async with _WSSession(app) as session:
                await session.send({"type": "hello", "protocol": 1, "device_id": "matrix-gw",
                                    "token": "gw-tok", "client_kind": "satellite", "room": room})
                assert (await session.recv())["type"] == "hello.ok"
                await session.send({"type": "speaker.identify", "account": account,
                                    "score": None, "method": "account"})
                assert (await session.recv())["state"] == "identified"
                key = ("matrix-gw", room)
                cfg.brain.questions.control(key, account, "start", solo=True, direct=True)
                assert cfg.brain.questions._games[key].phase == "playing"
                assert cfg.brain.questions._games[key].turn == account
                await session.send({"type": "turn.start", "turn_id": "silence0", "input": "game_timeout",
                                    "privacy_hint": "private", "speaker": {"account": account}})
                private = await session.until("reply.done")
                assert not any(f.get("type") == "reply.text" for f in private if isinstance(f, dict))
                assert cfg.brain.questions._games[key].score.points == [0, 0]  # a private turn scores nothing
                await session.send({"type": "turn.start", "turn_id": "silence1", "input": "game_timeout",
                                    "speaker": {"account": account}})
                frames = await session.until("reply.done")
                assert any(f.get("type") == "reply.text" and "Fault, hesitation" in f["delta"]
                           for f in frames if isinstance(f, dict))
                assert cfg.brain.questions._games[key].score.points[1] == 1
            async with _WSSession(app) as session:
                await session.send({"type": "hello", "protocol": 1, "device_id": "hh-alice",
                                    "token": "alice-tok", "client_kind": "web"})
                assert (await session.recv())["type"] == "hello.ok"
                await session.send({"type": "turn.start", "turn_id": "silence2", "input": "game_timeout",
                                    "speaker": {"account": account}})
                assert (await session.recv())["code"] == "bad_message"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


# ------------------------------------------------------------------ what a client with a hosted voice is sent

HOSTED_VOICE = {m.SPEECH: [m.HOSTED_SPEECH]}

@pytest.mark.parametrize(("hosted", "had_kept"), [(True, False), (False, False), (True, True)])
def test_the_line_after_a_silence_in_a_game_is_marked_when_it_is_to_stay_home(tmp_path: Path, hosted: bool, had_kept: bool) -> None:
    room, account = "!GAME_ROOM:example.org", "@alice:example.org"
    llm, ha = _StubLLM(), _StubHA()
    app, cfg, _, _ = _make_endpoint(tmp_path, llm, ha, work_room=room)
    cfg.brain._hosted_voice = lambda **_: hosted

    async def case() -> None:
        try:
            async with _WSSession(app) as session:
                await session.send({"type": "hello", "protocol": 1, "device_id": "matrix-gw", "token": "gw-tok",
                                    "client_kind": "satellite", "room": room, "capabilities": HOSTED_VOICE})
                assert "stays_home" in (await session.recv())["features"]
                await session.send({"type": "speaker.identify", "account": account, "score": None, "method": "account"})
                assert (await session.recv())["state"] == "identified"
                cfg.brain.questions.control(("matrix-gw", room), account, "start", solo=True, direct=True)
                if had_kept:  # a conversation of theirs that has held something kept
                    state = next(iter(cfg.brain._sessions.values()))
                    state.histories.setdefault(_HistoryKey(slot=account, zone=None), ConnectionHistory()).keep_voice_home()
                await session.send({"type": "turn.start", "turn_id": "silence", "input": "game_timeout",
                                    "speaker": {"account": account}})
                said = [f for f in await session.until("reply.done") if isinstance(f, dict) and f.get("type") == "reply.text"]
                assert [f.get("stays_home") is True for f in said] == [had_kept or not hosted], said
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


def test_only_a_client_with_a_hosted_voice_is_told_that_the_core_marks(tmp_path: Path) -> None:
    room = "!GAME_ROOM:example.org"
    llm, ha = _StubLLM(), _StubHA()
    app, cfg, _, _ = _make_endpoint(tmp_path, llm, ha, work_room=room)

    async def case() -> None:
        for told in (True, False):
            async with _WSSession(app) as s:
                await s.send({"type": "hello", "protocol": 1, "device_id": "matrix-gw", "token": "gw-tok",
                              "client_kind": "satellite", "room": room, **({"capabilities": HOSTED_VOICE} if told else {"capabilities": {}})})
                hello = await s.recv()
                assert ("stays_home" in hello["features"]) is told, hello
        await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()
