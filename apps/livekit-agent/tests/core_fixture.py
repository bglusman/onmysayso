"""Synthetic end-to-end fixtures for ``CoreBrain`` tests.

Starts the real ``core-py/endpoint.py`` as a subprocess on a free loopback port against deterministic local HTTP
fakes for the OpenAI-compatible LLM and Home Assistant. Copies the fake HTTP servers here directly; never imports
``core-py`` tests or workspace packages outside ``livekit-agent``'s declared dependencies.
"""

from __future__ import annotations

import array
import asyncio
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web
from onmysayso_voice.transport import Speaker, TurnCheck

sys.path.append(str(Path(__file__).resolve().parents[3] / "tests" / "conformance"))
from server_ports import free_port, reserve_port  # noqa: F401 - other tests take free_port from here

ROOT = Path(__file__).resolve().parents[3]
ENDPOINT = ROOT / "core-py" / "endpoint.py"
GW_DEVICE_ID = "matrix-gw"
GW_TOKEN = "CANARY_GW_TOKEN_987654321"
SEED = 20261217


def sha256_hex(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def make_pcm(ms: int, amp: int, seed: int = SEED) -> bytes:
    rnd = random.Random(seed)
    n = 16 * ms
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(n))).tobytes()


def utterance_pcm(ms: int = 600) -> bytes:
    return make_pcm(300, 20) + make_pcm(ms, 8000) + make_pcm(900, 20)


# -------------------------------------------------------------------------- deterministic HTTP fakes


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
        owner: FakeLLM = self.server.owner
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
            if "slowly" in last_user.lower():
                owner.go_on.wait(20)
            self._sse_text(f"Done: {last_out}")
            return

        lower = last_user.lower()
        owner.asked.set()
        if "slowly" in lower:
            owner.go_on.wait(20)
        for words, tool, args in owner.calls:
            if words in lower and tool in tools:
                self._sse_tool("call_x", tool, args)
                return
        if any("Classify the speaker’s intent for the Game of Questions" in str(m.get("content", ""))
               for m in messages if m.get("role") == "system"):
            data = json.loads(last_user)
            utterance = str(data.get("utterance", "")).lower()
            intent = ("stop" if "stop" in utterance else "rules_known" if "know the rules" in utterance
                      else "start_solo" if "librarian" in utterance else "none")
            self._sse_text(json.dumps({"intent": intent}))
            return
        if any("You umpire" in str(m.get("content", "")) for m in messages if m.get("role") == "system"):
            self._sse_text('{"fault":"none"}')
            return
        if any("You are a witty player" in str(m.get("content", "")) for m in messages if m.get("role") == "system"):
            self._sse_text('{"question":"Why would you ask that?"}')
            return
        if "listening mode" in lower and "set_listening_mode" in tools:
            self._sse_tool("call_listen", "set_listening_mode", {"mode": "wake_word" if "wake" in lower else "always"})
            return
        if "turn on the office light" in lower and "office_light" in tools:
            self._sse_tool("call_light", "office_light", {"on": True})
            return
        if "turn off the office light" in lower and "office_light" in tools:
            self._sse_tool("call_light", "office_light", {"on": False})
            return
        if "set a 60 second timer" in lower and "set_timer" in tools:
            self._sse_tool("call_timer", "set_timer", {"seconds": 60, "label": "simulation"})
            return
        if "search memory for " in lower and "memory_search" in tools:
            query = last_user[lower.index("search memory for ") + len("search memory for "):]
            self._sse_tool("call_search", "memory_search", {"query": query, "scope": "person"})
            return
        if "remember that " in lower and "remember" in tools:
            fact = last_user[lower.index("remember that ") + len("remember that "):].strip()
            self._sse_tool("call_rem", "remember", {"fact": fact})
            return
        self._sse_text(f"Heard: {last_user}")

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


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []  # what is said -> the tool it calls, before the fixed ones
        self.asked, self.go_on = threading.Event(), threading.Event()  # a question that says "slowly" is answered after ``go_on``
        self._lock = threading.Lock()
        self._reqs: list[dict[str, Any]] = []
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
        self.server.owner.answers.wait(20)
        payload = b"[]"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


class FakeHA:
    def __init__(self) -> None:
        self.answers = threading.Event()  # cleared: a command it got is not answered yet
        self.answers.set()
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


# -------------------------------------------------------------------------- real core-py subprocess


def _wait_listening(port: int, proc: subprocess.Popen[bytes], seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"core-py exited early with code {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("core-py did not start listening in time")


class CoreProcess:
    """Real ``core-py/endpoint.py`` running in a subprocess on a fixed loopback port."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        with_zones_room: str | None = None,
        token: str = GW_TOKEN,
        env: dict[str, str] | None = None,
        **extra: Any,
    ) -> None:
        self.tmp_path = tmp_path
        self._env, self._extra = env or {}, extra
        self.token = token
        self.llm = FakeLLM()
        self.ha = FakeHA()
        self.port, self._port_lock = reserve_port()  # held until stop(): a restart uses the same port
        self.home_db: Path | None = None
        self.work_db: Path | None = None
        self.cfg_path = tmp_path / "household.json"
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_config(with_zones_room=with_zones_room)

    def _write_config(self, *, with_zones_room: str | None) -> None:
        raw: dict[str, Any] = {
            "version": 1,
            "state_dir": str(self.tmp_path / "core_state"),
            "turn_deadline_s": 5.0,
            "time_scale": 1.0,
            "gateway": {
                "attested_adult_caps": "all_but_high_harm",
                "demote_below": 0.15,
                "demote_after_consecutive": 2,
            },
            "devices": [
                {
                    "device_id": GW_DEVICE_ID,
                    "token_sha256": sha256_hex(self.token),
                    "user": None,
                    "ceiling": "unknown",
                    "gateway": True,
                    "attested_accounts": {
                        "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                        "@bob:example.org": {"person": "Bob", "ceiling": "adult"},
                    },
                },
            ],
            "llm": {"url": self.llm.url, "model": "stub-local"},
            "ha": {"url": self.ha.url, "token": "fake-ha-tok", "dry_run": False},
        }
        if with_zones_room is None:  # the zone roster (people.toml) lists adults only
            raw["devices"][0]["attested_accounts"]["@sam:example.org"] = {"person": "Sam", "ceiling": "child"}
        if with_zones_room is not None:
            db_dir = self.tmp_path / "zones_db"
            db_dir.mkdir(parents=True, exist_ok=True)
            self.home_db = db_dir / "home.sqlite"
            self.work_db = db_dir / "work.sqlite"
            people_p = self.tmp_path / "people.toml"
            people_p.write_text(
                "[people.alice]\n"
                'profile = "adult"\n'
                'matrix = ["@alice:example.org"]\n'
                "\n"
                "[people.bob]\n"
                'profile = "adult"\n'
                'matrix = ["@bob:example.org"]\n'
                "\n"
                "[privacy]\n"
                "store_guests = false\n"
                "store_children = true\n",
                encoding="utf-8",
            )
            zones_p = self.tmp_path / "zones.toml"
            zones_p.write_text(
                'default_zone = "home"\n'
                "\n"
                "[zones.home]\n"
                'engine = "log"\n'
                'readers = ["alice", "bob"]\n'
                "cross_zone_read = []\n"
                "allow_person_private = true\n"
                "[zones.home.location]\n"
                'kind = "local"\n'
                f'path = "{self.home_db}"\n'
                "\n"
                "[zones.work]\n"
                'engine = "log"\n'
                'readers = ["alice", "bob"]\n'
                "cross_zone_read = []\n"
                "allow_person_private = true\n"
                "[zones.work.location]\n"
                'kind = "local"\n'
                f'path = "{self.work_db}"\n'
                "\n"
                "[[rules]]\n"
                'zone = "work"\n'
                f'rooms = ["{with_zones_room}"]\n',
                encoding="utf-8",
            )
            raw["memory"] = {"zones_path": str(zones_p), "people_path": str(people_p)}
        self.cfg_path.write_text(json.dumps(raw | self._extra), encoding="utf-8")

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [sys.executable, str(ENDPOINT), "--port", str(self.port), "--config", str(self.cfg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, **self._env},
        )
        _wait_listening(self.port, self._proc)

    def kill(self) -> None:
        """Stop ONLY the core subprocess by its own PID (so the same port can be restarted)."""
        if self._proc is None:
            return
        if self._proc.poll() is None:
            os.kill(self._proc.pid, signal.SIGTERM)
            try:
                self._proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                os.kill(self._proc.pid, signal.SIGKILL)
                self._proc.wait(timeout=10.0)
        self._proc = None

    def stop(self) -> None:
        try:
            self.kill()
        finally:
            self.llm.go_on.set()
            self.ha.answers.set()
            self.llm.stop()
            self.ha.stop()
            self._port_lock.close()


# -------------------------------------------------------------------------- scripted TurnChecker & stub WS server


class ScriptedTurnChecker:
    """Returns a scripted ``TurnCheck | None`` per utterance, with optional scripted ``second_look``."""

    def __init__(
        self,
        checks: list[Callable[[Speaker, bytes], TurnCheck | None] | TurnCheck | None],
        second_looks: list[TurnCheck | None] | None = None,
    ) -> None:
        self._checks = list(checks)
        self._second = list(second_looks or [])
        self.seen_check: list[tuple[str, bytes]] = []
        self.seen_second: list[tuple[str, bytes]] = []

    async def check(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        self.seen_check.append((who.identity, pcm))
        if not self._checks:
            return None
        nxt = self._checks.pop(0)
        return nxt(who, pcm) if callable(nxt) else nxt

    async def second_look(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        self.seen_second.append((who.identity, pcm))
        return self._second.pop(0) if self._second else None


class StubWSServer:
    """In-process aiohttp WebSocket server for protocol-edge tests (old core, recording frames, timeouts, errors)."""

    def __init__(self, handler: Callable[[web.WebSocketResponse], Any]) -> None:
        self._handler = handler
        self._runner: web.AppRunner | None = None
        self.port: int = 0

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    async def __aenter__(self) -> StubWSServer:
        app = web.Application()

        async def _ws(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await self._handler(ws)
            return ws

        app.router.add_get("/ws", _ws)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None and site._server.sockets
        self.port = int(site._server.sockets[0].getsockname()[1])
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None


async def wait_until(pred: Callable[[], bool], timeout_s: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not pred():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.02)
