"""Drive the ASGI app in-process: no sockets, no threads, no network. One ``Session`` is one WebSocket."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from web_client.server import Config, create_app

TOKENS = {"web-alice": "mock-alice-token", "web-kitchen": "mock-kitchen-token", "web-kid": "mock-kid-token"}
CAPS = {"audio_in": ["pcm16le_16k"], "audio_out": ["pcm16le"], "notify": ["timer", "announcement"]}


def fast_config(**kw: Any) -> Config:
    base = dict(delay_s=0.0, time_scale=100000.0, allowed_origins=frozenset({"http://localhost:8765"}))
    return Config(**(base | kw))


class Session:
    def __init__(self, cfg: Config | None = None, headers: list[tuple[bytes, bytes]] | None = None,
                 path: str = "/ws", query: bytes = b"") -> None:
        self.app = create_app(cfg or fast_config())
        self.to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.scope = {"type": "websocket", "path": path, "query_string": query, "headers": headers or [],
                      "scheme": "ws", "subprotocols": []}
        self.task: asyncio.Task[None] | None = None
        self.accepted = False
        self.closed: int | None = None

    async def __aenter__(self) -> Session:
        await self.to_app.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self.app(self.scope, self.to_app.get, self.from_app.put))
        ev = await asyncio.wait_for(self.from_app.get(), 2)
        self.accepted = ev["type"] == "websocket.accept"
        if not self.accepted:
            self.closed = ev["code"]
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.to_app.put({"type": "websocket.disconnect", "code": 1000})
        assert self.task is not None
        await asyncio.wait_for(self.task, 2)

    async def send(self, obj: dict[str, Any]) -> None:
        await self.to_app.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def send_text(self, raw: str) -> None:
        await self.to_app.put({"type": "websocket.receive", "text": raw})

    async def send_bytes(self, data: bytes) -> None:
        await self.to_app.put({"type": "websocket.receive", "bytes": data})

    async def recv(self, timeout: float = 2.0) -> dict[str, Any] | bytes | int:  # noqa: ASYNC109 - timeout is this helper's API, not an asyncio.timeout wrapper
        """A JSON message (dict), audio (bytes) or a close code (int)."""
        ev = await asyncio.wait_for(self.from_app.get(), timeout)
        if ev["type"] == "websocket.close":
            self.closed = ev["code"]
            return ev["code"]
        return ev["bytes"] if ev.get("bytes") is not None else json.loads(ev["text"])

    async def until(self, type_: str, timeout: float = 2.0) -> list[Any]:  # noqa: ASYNC109 - timeout is this helper's API, not an asyncio.timeout wrapper
        """Everything received up to and including the first JSON message of ``type_``."""
        out: list[Any] = []
        while True:
            ev = await self.recv(timeout)
            out.append(ev)
            if isinstance(ev, dict) and ev["type"] == type_:
                return out

    async def hello(self, device: str = "web-alice", token: str | None = None, caps: dict | None = None,
                    **kw: Any) -> dict[str, Any] | int:
        await self.send({"type": "hello", "protocol": 1, "device_id": device,
                         "token": TOKENS.get(device, "x") if token is None else token, "client_kind": "web",
                         "capabilities": CAPS if caps is None else caps} | kw)
        return await self.recv()

    async def quiet(self, seconds: float = 0.05) -> bool:
        """True if the app sends nothing for a moment."""
        await asyncio.sleep(seconds)
        return self.from_app.empty()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def types(msgs: list[Any]) -> list[str]:
    return [x["type"] if isinstance(x, dict) else "<audio>" for x in msgs]


def text_of(msgs: list[Any]) -> str:
    return "".join(x["delta"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")
