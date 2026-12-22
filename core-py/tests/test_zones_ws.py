"""End-to-end WebSocket tests for memory zones through ``create_app(build_household_config(...))``."""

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
from web_client.server import Config, create_app

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.gateway import account_tag  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- in-process deterministic HTTP fakes


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], owner: Any) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler_cls)


class _ZoneLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _QuietHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        owner: _StubZoneLLM = self.server.owner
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
            last_out = str(tool_msgs[-1].get("content") or "")
            self._sse_text(f"tool_out={last_out}")
            return

        lower = last_user.lower()
        rem_marker = "remember that "
        if rem_marker in lower and (owner.force_memory_tools or "remember" in tools):
            idx = lower.index(rem_marker) + len(rem_marker)
            self._sse_tool("call_rem", "remember", {"fact": last_user[idx:].strip()})
            return

        search_marker = "search memory for "
        if search_marker in lower and (owner.force_memory_tools or "memory_search" in tools):
            idx = lower.index(search_marker) + len(search_marker)
            raw_q = last_user[idx:].strip()
            scope = "person"
            if raw_q.endswith("[household]"):
                scope = "household"
                raw_q = raw_q[: -len("[household]")].strip()
            self._sse_tool("call_search", "memory_search", {"query": raw_q, "scope": scope})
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


class _StubZoneLLM:
    def __init__(self, *, force_memory_tools: bool = False) -> None:
        self.force_memory_tools = force_memory_tools
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
        self._srv = _QuietHTTPServer(_ZoneLLMHandler, self)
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

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._th.join(timeout=3.0)


# -------------------------------------------------------------------------- ASGI in-process WebSocket driver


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


def _db_rows(db_path: Path) -> list[tuple[str, str, str]]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT said_by, kind, text FROM events WHERE forgotten_at IS NULL ORDER BY id").fetchall()
    return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]


def _make_endpoint(
    tmp_path: Path,
    llm: _StubZoneLLM,
    ha: _StubHA,
    *,
    with_zones: bool = True,
    seed_fact: str | None = None,
    demote_after: int = 2,
) -> tuple[Any, Config, Path, Path]:
    db_dir = tmp_path / "zones_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    home_db = db_dir / "home.sqlite"
    work_db = db_dir / "work.sqlite"

    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "gateway": {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": demote_after,
        },
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-tok"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice Display", "ceiling": "adult"},
                    "@alice:corp.example": {"person": "Alice Corp", "ceiling": "adult"},
                    "@bob:example.org": {"person": "Bob Display", "ceiling": "adult"},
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
                "user": "Kid",
                "ceiling": "child",
            },
            {
                "device_id": "hh-stranger",
                "token_sha256": _sha("str-tok"),
                "user": "Stranger",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": llm.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "ha-tok", "dry_run": False},
    }

    if with_zones:
        people_p = tmp_path / "people.toml"
        people_p.write_text(
            "[people.alice]\n"
            'profile = "adult"\n'
            'matrix = ["@alice:example.org", "@alice:corp.example"]\n'
            'devices = ["hh-alice"]\n'
            "\n"
            "[people.bob]\n"
            'profile = "adult"\n'
            'matrix = ["@bob:example.org"]\n'
            "\n"
            "[people.kid]\n"
            'profile = "child"\n'
            'matrix = ["@kid:example.org"]\n'
            'devices = ["hh-kid"]\n'
            "\n"
            "[privacy]\n"
            "store_guests = false\n"
            "store_children = true\n",
            encoding="utf-8",
        )
        seed_line = ""
        if seed_fact is not None:
            seed_p = tmp_path / "seed.toml"
            seed_p.write_text(
                "[meta]\n"
                "version = 1\n"
                'target_zone = "home"\n'
                "[people.alice]\n"
                'name = "Alice"\n'
                'tier = "adult"\n'
                f'facts = ["{seed_fact}"]\n',
                encoding="utf-8",
            )
            seed_line = f'seed_file = "{seed_p}"\n'

        zones_p = tmp_path / "zones.toml"
        zones_p.write_text(
            'default_zone = "home"\n'
            f"{seed_line}"
            "\n"
            "[zones.home]\n"
            'engine = "log"\n'
            'readers = ["alice", "bob", "kid"]\n'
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
            "allow_person_private = false\n"
            "[zones.work.location]\n"
            'kind = "local"\n'
            f'path = "{work_db}"\n'
            "\n"
            "[[rules]]\n"
            'zone = "work"\n'
            'phrase = ["work mode"]\n'
            'exit_phrase = ["exit work mode"]\n'
            "ttl_minutes = 60\n"
            "\n"
            "[[rules]]\n"
            'zone = "work"\n'
            'matrix_accounts = ["@alice:corp.example"]\n',
            encoding="utf-8",
        )
        raw["memory"] = {"zones_path": str(zones_p), "people_path": str(people_p)}

    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    return create_app(cfg), cfg, home_db, work_db


# -------------------------------------------------------------------------- (a) default home + matrix_accounts rule


def test_a_default_turn_writes_to_home_and_matrix_account_rule_routes_to_work(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "t1",
                    "input": "text",
                    "text": "remember that home kettle needs descaling",
                })
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete"
                assert "Remembered" in _text_of(msgs)

                await s.send({
                    "type": "turn.start",
                    "turn_id": "t2",
                    "input": "text",
                    "text": "search memory for kettle",
                })
                msgs2 = await s.until("reply.done")
                assert msgs2[-1]["reason"] == "complete"
                assert "kettle needs descaling" in _text_of(msgs2)

            # Matrix corp account routes directly to work via matrix_accounts rule.
            async with _WSSession(app) as sgw:
                assert (await sgw.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await sgw.send({
                    "type": "speaker.identify",
                    "account": "@alice:corp.example",
                    "score": 0.95,
                    "method": "voice",
                })
                assert (await sgw.recv())["state"] == "identified"
                await sgw.send({
                    "type": "turn.start",
                    "turn_id": "c1",
                    "input": "text",
                    "text": "remember that corp sprint review is Thursday",
                    "speaker": {"account": "@alice:corp.example", "check": {"score": 0.95, "mixed": False}},
                })
                assert (await sgw.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    home_rows = _db_rows(home_db)
    work_rows = _db_rows(work_db)
    assert any(sb == "alice" and k == "remember" and "kettle" in t for sb, k, t in home_rows)
    assert not any("sprint review" in t for _, _, t in home_rows)
    assert any(sb == "alice" and k == "remember" and "sprint review" in t for sb, k, t in work_rows)
    assert not any("kettle" in t for _, _, t in work_rows)


# -------------------------------------------------------------------------- (b) per-speaker override on gateway


def test_b_work_mode_override_is_keyed_per_speaker_on_gateway(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                for acct in ("@alice:example.org", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "score": 0.9, "method": "both"})
                    assert (await s.recv())["state"] == "identified"

                # Alice activates work mode on her slot.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": "work mode, remember that Orion launch is Monday",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Alice's follow-up turn stays in work (sticky per-slot override).
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a2",
                    "input": "text",
                    "text": "remember that Orion budget is locked",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Bob on the SAME gateway socket still routes to home.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b1",
                    "input": "text",
                    "text": "remember that buy oat milk for breakfast",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Bob cannot read Alice's work facts.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "b2",
                    "input": "text",
                    "text": "search memory for Orion [household]",
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_b2 = await s.until("reply.done")
                assert msgs_b2[-1]["reason"] == "complete"
                assert "Nothing relevant found" in _text_of(msgs_b2)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    home_rows = _db_rows(home_db)
    work_rows = _db_rows(work_db)
    assert any(sb == "alice" and "Orion launch" in t for sb, _, t in work_rows)
    assert any(sb == "alice" and "Orion budget" in t for sb, _, t in work_rows)
    assert not any("oat milk" in t for _, _, t in work_rows)
    assert any(sb == "bob" and "oat milk" in t for sb, _, t in home_rows)
    assert not any(k == "remember" and "Orion" in t for _, k, t in home_rows)  # a search utterance may mention it


# -------------------------------------------------------------------------- (c) demotion & re-identify clears override


def test_c_alice_demoted_then_reidentified_clears_zone_override(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha, demote_after=2)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "voice",
                })
                assert (await s.recv())["state"] == "identified"

                # Enter work mode and store a fact.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": "work mode, remember that Vega launch is Friday",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Confirm override is active before demotion.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a2",
                    "input": "text",
                    "text": "search memory for Vega",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                msgs_a2 = await s.until("reply.done")
                assert "Vega launch is Friday" in _text_of(msgs_a2)

                # Two consecutive bad checks demote Alice.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "d1",
                    "input": "text",
                    "text": "hello",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "d2",
                    "input": "text",
                    "text": "hello again",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                msgs_d2 = await s.until("reply.done")
                assert any(
                    isinstance(x, dict)
                    and x["type"] == "speaker.state"
                    and x["account"] == "@alice:example.org"
                    and x["state"] == "unknown"
                    and x["reason"] == "demoted"
                    for x in msgs_d2
                )

                # Re-identify Alice: work mode override must have been cleared.
                await s.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.95,
                    "method": "voice",
                })
                assert (await s.recv())["state"] == "identified"

                # Next turn routes back to home: cannot see work fact Vega, writes to home.sqlite.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "a3",
                    "input": "text",
                    "text": "search memory for Vega",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.95, "mixed": False}},
                })
                msgs_a3 = await s.until("reply.done")
                assert msgs_a3[-1]["reason"] == "complete"
                assert "Nothing relevant found" in _text_of(msgs_a3)

                await s.send({
                    "type": "turn.start",
                    "turn_id": "a4",
                    "input": "text",
                    "text": "remember that back home grocery list needs apples",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.95, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    home_rows = _db_rows(home_db)
    work_rows = _db_rows(work_db)
    assert any("grocery list needs apples" in t for _, _, t in home_rows)
    assert not any("grocery list" in t for _, _, t in work_rows)
    assert any("Vega launch is Friday" in t for _, _, t in work_rows)
    assert not any(k == "remember" and "Vega launch" in t for _, k, t in home_rows)


# -------------------------------------------------------------------------- (d) cross-zone isolation + DB files


def test_d_zone_isolation_between_home_and_work_and_db_files(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"

                # Store a home fact.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "h1",
                    "input": "text",
                    "text": "remember that home sourdough starter is in the fridge",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # Switch to work and store a work fact.
                await s.send({
                    "type": "turn.start",
                    "turn_id": "w1",
                    "input": "text",
                    "text": "work mode, remember that work Q4 roadmap is confidential",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                # From work: cannot find home fact via search or prompt.
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "w2",
                    "input": "text",
                    "text": "search memory for sourdough",
                })
                msgs_w2 = await s.until("reply.done")
                assert msgs_w2[-1]["reason"] == "complete"
                assert "Nothing relevant found" in _text_of(msgs_w2)
                assert "sourdough" not in str(llm.requests[0]["messages"][0]["content"])
                assert "fridge" not in json.dumps(llm.requests)

                # Exit work mode -> back in home: cannot find work fact via search or prompt.
                llm.clear()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "h2",
                    "input": "text",
                    "text": "exit work mode, search memory for roadmap",
                })
                msgs_h2 = await s.until("reply.done")
                assert msgs_h2[-1]["reason"] == "complete"
                assert "Nothing relevant found" in _text_of(msgs_h2)
                assert "roadmap" not in str(llm.requests[0]["messages"][0]["content"])
                assert "confidential" not in json.dumps(llm.requests)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    home_rows = _db_rows(home_db)
    work_rows = _db_rows(work_db)
    assert any("sourdough" in t for _, _, t in home_rows)
    assert not any(k == "remember" and "roadmap" in t for _, k, t in home_rows)
    assert any("roadmap" in t for _, _, t in work_rows)
    assert not any(k == "remember" and "sourdough" in t for _, k, t in work_rows)


# -------------------------------------------------------------------------- (e) off-the-record writes nothing


def test_e_off_the_record_writes_nothing_in_any_zone_db(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha)
    c_home = "CANARY_OTR_HOME_771"
    c_work = "CANARY_OTR_WORK_772"

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "o1",
                    "input": "text",
                    "text": f"remember that {c_home}",
                    "privacy_hint": "off_the_record",
                })
                msgs1 = await s.until("reply.done")
                assert msgs1[-1]["reason"] == "complete"
                assert "off the record" in _text_of(msgs1).lower()

                await s.send({
                    "type": "turn.start",
                    "turn_id": "o2",
                    "input": "text",
                    "text": f"work mode, off the record remember that {c_work}",
                })
                msgs2 = await s.until("reply.done")
                assert msgs2[-1]["reason"] == "complete"
                assert "off the record" in _text_of(msgs2).lower()
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    assert _db_rows(home_db) == []
    assert _db_rows(work_db) == []
    for path in (tmp_path / "zones_db").rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            assert c_home.encode("utf-8") not in raw
            assert c_work.encode("utf-8") not in raw


# -------------------------------------------------------------------------- (f) guest / unknown / child / unrostered


def test_f_guest_unknown_child_and_unrostered_get_no_zone_reads(tmp_path: Path) -> None:
    llm = _StubZoneLLM(force_memory_tools=True)
    ha = _StubHA()
    seed_canary = "CANARY_SEED_FACT_441"
    home_canary = "CANARY_HOME_FACT_442"
    app, cfg, home_db, work_db = _make_endpoint(
        tmp_path, llm, ha, seed_fact=f"orchid {seed_canary}", demote_after=1
    )

    async def case() -> None:
        try:
            # First store a remembered fact as Alice in home and verify Alice CAN read both.
            async with _WSSession(app) as s_alice:
                assert (await s_alice.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s_alice.send({
                    "type": "turn.start",
                    "turn_id": "a1",
                    "input": "text",
                    "text": f"remember that orchid {home_canary}",
                })
                assert (await s_alice.until("reply.done"))[-1]["reason"] == "complete"

                await s_alice.send({
                    "type": "turn.start",
                    "turn_id": "a2",
                    "input": "text",
                    "text": "search memory for orchid",
                })
                msgs_a2 = await s_alice.until("reply.done")
                assert msgs_a2[-1]["reason"] == "complete"
                assert seed_canary in _text_of(msgs_a2)
                assert home_canary in _text_of(msgs_a2)

                # Adult device lowered by guest hint gets no zone reads.
                llm.clear()
                await s_alice.send({
                    "type": "turn.start",
                    "turn_id": "gh1",
                    "input": "text",
                    "text": "search memory for orchid [household]",
                    "privacy_hint": "guest",
                })
                msgs_gh = await s_alice.until("reply.done")
                assert msgs_gh[-1]["reason"] == "complete"
                assert "memory_search" not in llm.requests[0]["tools"]
                assert "refused:" in _text_of(msgs_gh)
                prompt_gh = json.dumps(llm.requests)
                assert seed_canary not in prompt_gh and home_canary not in prompt_gh

            # Guest device and child device (even though kid is on roster and in home.readers) get no zone reads.
            for dev_id, tok, tid in (("hh-guest", "guest-tok", "g1"), ("hh-kid", "kid-tok", "k1")):
                async with _WSSession(app) as s_r:
                    assert (await s_r.hello(dev_id, tok))["type"] == "hello.ok"
                    llm.clear()
                    await s_r.send({
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": "search memory for orchid [household]",
                    })
                    msgs_r = await s_r.until("reply.done")
                    assert msgs_r[-1]["reason"] == "complete"
                    assert "memory_search" not in llm.requests[0]["tools"]
                    assert "refused:" in _text_of(msgs_r)
                    prompt_r = json.dumps(llm.requests)
                    assert seed_canary not in prompt_r and home_canary not in prompt_r

            # Gateway unknown / unlisted / demoted speakers get no zone reads.
            async with _WSSession(app) as s_gw:
                assert (await s_gw.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                for tid, sp in (("m1", None), ("u1", {"account": "@mallory:example.org"})):
                    llm.clear()
                    frame: dict[str, Any] = {
                        "type": "turn.start",
                        "turn_id": tid,
                        "input": "text",
                        "text": "search memory for orchid [household]",
                    }
                    if sp is not None:
                        frame["speaker"] = sp
                    await s_gw.send(frame)
                    msgs_gw = await s_gw.until("reply.done")
                    assert msgs_gw[-1]["reason"] == "complete"
                    assert "memory_search" not in llm.requests[0]["tools"]
                    assert "refused:" in _text_of(msgs_gw)
                    prompt_gw = json.dumps(llm.requests)
                    assert seed_canary not in prompt_gw and home_canary not in prompt_gw

                # Identify Alice then demote her immediately (demote_after=1).
                await s_gw.send({
                    "type": "speaker.identify",
                    "account": "@alice:example.org",
                    "score": 0.9,
                    "method": "voice",
                })
                assert (await s_gw.recv())["state"] == "identified"
                llm.clear()
                await s_gw.send({
                    "type": "turn.start",
                    "turn_id": "d1",
                    "input": "text",
                    "text": "search memory for orchid [household]",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.05, "mixed": False}},
                })
                msgs_dem = await s_gw.until("reply.done")
                assert msgs_dem[-1]["reason"] == "complete"
                assert "memory_search" not in llm.requests[0]["tools"]
                assert "refused:" in _text_of(msgs_dem)
                prompt_dem = json.dumps(llm.requests)
                assert seed_canary not in prompt_dem and home_canary not in prompt_dem

            # Roster-less non-gateway adult device gets NoMemoryView-equivalent behaviour (reads nothing, writes nothing).
            async with _WSSession(app) as s_str:
                assert (await s_str.hello("hh-stranger", "str-tok"))["type"] == "hello.ok"
                llm.clear()
                await s_str.send({
                    "type": "turn.start",
                    "turn_id": "s1",
                    "input": "text",
                    "text": "search memory for orchid [household]",
                })
                msgs_s1 = await s_str.until("reply.done")
                assert msgs_s1[-1]["reason"] == "complete"
                assert "Nothing relevant found" in _text_of(msgs_s1)
                prompt_s1 = json.dumps(llm.requests)
                assert seed_canary not in prompt_s1 and home_canary not in prompt_s1

                await s_str.send({
                    "type": "turn.start",
                    "turn_id": "s2",
                    "input": "text",
                    "text": "remember that STRANGER_SHOULD_NOT_PERSIST_443",
                })
                assert (await s_str.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    assert not any("STRANGER_SHOULD_NOT_PERSIST_443" in t for _, _, t in _db_rows(home_db))
    assert not any("STRANGER_SHOULD_NOT_PERSIST_443" in t for _, _, t in _db_rows(work_db))


# -------------------------------------------------------------------------- (g) no memory section unchanged


def test_g_without_memory_section_existing_log_memory_path_unchanged(tmp_path: Path) -> None:
    llm = _StubZoneLLM()
    ha = _StubHA()
    app, cfg, home_db, work_db = _make_endpoint(tmp_path, llm, ha, with_zones=False)

    assert cfg.brain._zone_registry is None
    assert cfg.brain._log_memory is not None

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("hh-alice", "alice-tok"))["type"] == "hello.ok"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "p1",
                    "input": "text",
                    "text": "remember that porch bulb is warm white",
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
                await s.send({
                    "type": "turn.start",
                    "turn_id": "p2",
                    "input": "text",
                    "text": "search memory for porch bulb",
                })
                msgs2 = await s.until("reply.done")
                assert msgs2[-1]["reason"] == "complete"
                assert "porch bulb is warm white" in _text_of(msgs2)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    assert (tmp_path / "state" / "memory.sqlite").exists()
    assert not home_db.exists()
    assert not work_db.exists()


# -------------------------------------------------------------------------- (h) log canary


def test_h_log_canary_only_zone_names_and_account_tags_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    llm = _StubZoneLLM()
    ha = _StubHA()
    seed_canary = "CANARY_SEED_SECRET_901"
    utt_home = "CANARY_UTT_HOME_902"
    fact_work = "CANARY_FACT_WORK_903"
    utt_corp = "CANARY_UTT_CORP_904"
    app, cfg, _home_db, _work_db = _make_endpoint(tmp_path, llm, ha, seed_fact=seed_canary)

    async def case() -> None:
        try:
            async with _WSSession(app) as s:
                assert (await s.hello("matrix-gw", "gw-tok"))["type"] == "hello.ok"
                for acct in ("@alice:example.org", "@alice:corp.example", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "score": 0.9, "method": "both"})
                    assert (await s.recv())["state"] == "identified"

                await s.send({
                    "type": "turn.start",
                    "turn_id": "l1",
                    "input": "text",
                    "text": utt_home,
                    "speaker": {"account": "@bob:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                await s.send({
                    "type": "turn.start",
                    "turn_id": "l2",
                    "input": "text",
                    "text": f"work mode, remember that {fact_work}",
                    "speaker": {"account": "@alice:example.org", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"

                await s.send({
                    "type": "turn.start",
                    "turn_id": "l3",
                    "input": "text",
                    "text": utt_corp,
                    "speaker": {"account": "@alice:corp.example", "check": {"score": 0.9, "mixed": False}},
                })
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "zone=home" in logged
    assert "zone=work" in logged
    assert account_tag("@alice:example.org") in logged
    assert account_tag("@alice:corp.example") in logged
    assert account_tag("@bob:example.org") in logged

    for secret in (
        seed_canary,
        utt_home,
        fact_work,
        utt_corp,
        "@alice:example.org",
        "@alice:corp.example",
        "@bob:example.org",
    ):
        assert secret not in logged, f"leaked into logs: {secret}"
