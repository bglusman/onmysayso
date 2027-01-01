"""A voice call against the real core over its websocket: a scripted model, a recording Home Assistant, a fake library."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from web_client.server import create_app

ALICE = "@alice:example.org"
BAR = "media_player.test_bar"
Step = list[tuple[Any, ...]]  # ("text", str) | ("call", name, args)


class Server:
    def __init__(self, answer: Callable[[str, str, Any], Any]) -> None:
        """``answer(method, path, body)`` -> JSON to send, or (status, text), or a list of model steps for /v1."""
        outer = self
        self.seen: list[tuple[str, str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def _go(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else None
                outer.seen.append((self.command, self.path, body))
                out = answer(self.command, self.path, body)
                status, kind, data = 200, "application/json", b""
                if isinstance(out, tuple):
                    status, data = out[0], out[1].encode()
                elif "/chat/completions" in self.path:
                    kind, data = "text/event-stream", _sse(out)
                else:
                    data = json.dumps(out).encode()
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = _go

        class Quiet(ThreadingHTTPServer):
            daemon_threads = True

        self.srv = Quiet(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def posts(self, part: str) -> list[Any]:
        return [body for method, path, body in self.seen if method == "POST" and part in path]

    def stop(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _sse(steps: Step) -> bytes:
    out = b""
    for i, step in enumerate(steps):
        delta: dict[str, Any] = {"content": step[1]} if step[0] == "text" else {"tool_calls": [
            {"index": i, "id": f"c{i}", "type": "function", "function": {"name": step[1], "arguments": json.dumps(step[2])}}]}
        out += f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}\n\n".encode()
    return out + b"data: [DONE]\n\n"


def tool_results(body: Any) -> list[str]:
    msgs = body["messages"]
    last = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    return [m["content"] for m in msgs[last:] if m["role"] == "tool"]


class HomeAssistant(Server):
    def __init__(self, *, ma_players: set[str] | None = None,
                 ma_catalog: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.fail: dict[str, tuple[int, str]] = {}
        self.slow_s = 0.0
        self.ma_players: set[str] = {BAR} if ma_players is None else ma_players
        self.ma_catalog: dict[str, list[dict[str, Any]]] = ma_catalog or {
            "tracks": [{"media_type": "track", "uri": "library://track/1", "name": "Heavy Water", "version": "",
                        "image": None, "artists": [{"media_type": "artist", "uri": "library://artist/1", "name": "A. Band",
                                                    "version": "", "image": None}]}],
            "playlists": [{"media_type": "playlist", "uri": "library://playlist/2", "name": "Jazz Mix", "version": "",
                           "image": None}],
        }
        super().__init__(self._answer)

    def _answer(self, method: str, path: str, body: Any) -> Any:
        for part, failure in self.fail.items():
            if part in path:
                return failure
        if path == "/api/states":
            return [{"entity_id": "light.office_spots", "attributes": {"friendly_name": "Office Lights"}},
                    {"entity_id": "lock.front", "attributes": {"friendly_name": "Front Door"}}]
        if path.startswith("/api/states/"):
            return {"state": "idle", "attributes": {}}
        if path == "/api/services":
            return [{"domain": "media_player"}, {"domain": "light"}, {"domain": "music_assistant"}]
        if path == "/api/template":
            tpl = str((body or {}).get("template") or "")
            return "ma-entry-1" if any(f"'{e}'" in tpl for e in self.ma_players) else None
        if path == "/api/services/music_assistant/search?return_response":
            q = str((body or {}).get("name") or "").lower()
            res = {k: [] for k in ("artists", "albums", "tracks", "playlists", "radio", "audiobooks", "podcasts")}
            for k, items in self.ma_catalog.items():
                res[k] = [i for i in items if q and q in str(i.get("name") or "").lower()]
            return {"changed_states": [], "service_response": res}
        if "conversation" in path:
            time.sleep(self.slow_s)
            return {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Turned off the lights"}}, "data": {}}}
        return []

    @property
    def asked(self) -> list[str]:
        return [b["text"] for b in self.posts("/conversation/process")]


class HouseThatKnows(HomeAssistant):
    """A Home Assistant with real state: requests change it, and its sentences are the few the real one understands (it does
    not know "what is the state of"). ``devices``: entity id -> [name, state, attributes]."""

    def __init__(self, devices: dict[str, list[Any]] | None = None) -> None:
        self.devices = devices or {
            "light.office_spots": ["Office Lights", "on", {"supported_color_modes": ["brightness"], "brightness": 255}],
            "light.kitchen": ["Kitchen Lights", "off", {"supported_color_modes": ["color_temp", "xy"]}],
            "fan.bedroom": ["Bedroom Fan", "off", {"supported_features": 1}],
            "lock.front": ["Front Door", "locked", {}], "cover.shade": ["Sunroom Shade", "open", {}],
            "person.dana": ["Dana", "home", {}], "sensor.outdoor": ["Outdoor Temperature", "4", {"unit_of_measurement": "°C"}]}
        super().__init__()

    def _state(self, eid: str) -> dict[str, Any]:
        name, state, attributes = self.devices[eid]
        return {"entity_id": eid, "state": state, "attributes": {"friendly_name": name, **attributes}}

    def _answer(self, method: str, path: str, body: Any) -> Any:
        if any(part in path for part in self.fail):
            return super()._answer(method, path, body)
        if path == "/api/states":
            return [self._state(e) for e in self.devices]
        if path.startswith("/api/states/"):
            eid = path.rsplit("/", 1)[1]
            return self._state(eid) if eid in self.devices else (404, "{}")
        return self._converse(body["text"]) if "conversation" in path else super()._answer(method, path, body)

    def _converse(self, text: str) -> dict[str, Any]:
        def reply(kind: str, speech: str, **data: Any) -> dict[str, Any]:
            return {"response": {"response_type": kind, "speech": {"plain": {"speech": speech}}, "data": data}}

        said = " ".join(re.sub(r"[^a-z0-9% ]", " ", text.lower().replace(" percent", "%")).split())
        # By its name, or by its area and kind: "office light" for "light.office_spots", whatever it is called.
        names = {e: [" ".join(name.lower().split()).rstrip("s"), f"{e.split('.')[1].split('_')[0]} {e.split('.')[0]}"]
                 for e, (name, _, _) in self.devices.items()}
        eid = next((e for e, called in names.items() if any(n in said for n in called)), None)
        if eid is None:
            return reply("error", "Sorry, I couldn't understand that", code="no_intent_match")
        name = f"(?:{'|'.join(names[eid])})s?"
        done = {"success": [{"type": "entity", "name": self.devices[eid][0], "id": eid}]}
        the = rf"(?:the )?{name}"
        if m := re.fullmatch(rf"(?:turn|switch) (?:(on|off) {the}|{the} (on|off))", said):
            self.devices[eid][1] = m[1] or m[2]
            if self.devices[eid][1] == "off":
                self.devices[eid][2].pop("brightness", None)
            return reply("action_done", f"Turned {m[1] or m[2]} the light", **done)
        if m := re.fullmatch(rf"(?:set|dim|turn|change) {the}(?: brightness)? to (\d+)%?(?: brightness)?", said):
            self.devices[eid][1] = "on"
            self.devices[eid][2]["brightness"] = round(int(m[1]) * 2.55)
            return reply("action_done", "Brightness set", **done)
        if m := re.fullmatch(rf"(?:is|are) {the} (on|off)", said):
            return reply("query_answer", "Yes" if self.devices[eid][1] == m[1] else "No", **done)
        return reply("error", f"Sorry, I am not aware of any device called {self.devices[eid][0]}", code="no_valid_targets")


BOOKS = {"b1": ("D: Heavy Water", "Neal Stephenson"), "b2": ("Piranesi", "Susanna Clarke"), "b3": ("The Big U", "Neal Stephenson"),
         "b4": ("Jazz", "Toni Morrison")}


class Library(Server):
    """An Audiobookshelf with four books, two of them in progress."""

    def __init__(self) -> None:
        super().__init__(self._answer)

    @staticmethod
    def _item(i: str) -> dict[str, Any]:
        return {"id": i, "libraryId": "lib", "mediaType": "book",
                "media": {"metadata": {"title": BOOKS[i][0], "authorName": BOOKS[i][1]}}}

    def _answer(self, method: str, path: str, body: Any) -> Any:
        url = urlsplit(path)
        if url.path.endswith("/search"):
            q = parse_qs(url.query)["q"][0].lower()
            return {"book": [{"libraryItem": self._item(i)} for i, (title, _) in BOOKS.items() if q in title.lower()]}
        if url.path.endswith("/items-in-progress"):
            return {"libraryItems": [self._item("b3"), self._item("b2")]}
        if url.path.endswith("/items"):
            limit = int(parse_qs(url.query)["limit"][0])
            return {"results": [self._item(i) for i in list(BOOKS)[:limit]], "total": 149}
        if url.path.endswith("/play"):
            return {"currentTime": 0, "duration": 100,
                    "audioTracks": [{"startOffset": 0, "duration": 100, "contentUrl": "/public/session/s/track/1"}]}
        return {}

    @property
    def started(self) -> list[str]:
        return [path.split("/")[3] for method, path, _ in self.seen if method == "POST" and path.endswith("/play")]


class Call:
    """One identified adult in a voice room. ``say`` returns the whole reply; ``events`` keeps (seconds, frame)."""

    def __init__(self, app: Any) -> None:
        self._app, self._in, self._out, self._n = app, asyncio.Queue(), asyncio.Queue(), 0
        self.room = "!room:example.org"
        self.events: list[tuple[float, dict[str, Any]]] = []
        self.waits: list[str] = []  # the interim lines of the last ``say``: spoken, but no part of the reply it returns

    async def _send(self, obj: dict[str, Any]) -> None:
        await self._in.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def _recv(self) -> dict[str, Any]:
        ev = await asyncio.wait_for(self._out.get(), 10)
        return json.loads(ev["text"]) if ev.get("text") else ev

    async def open(self) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self._app({
            "type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws", "subprotocols": [],
            "client": ("127.0.0.1", 55000)}, self._in.get, self._out.put))
        assert (await self._recv())["type"] == "websocket.accept"
        await self._send({"type": "hello", "protocol": 1, "device_id": "gw", "token": "gw-tok", "client_kind": "satellite",
                          "room": self.room, "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}})
        hello = await self._recv()
        assert hello["type"] == "hello.ok"
        self.features: list[str] = hello["features"]
        await self._send({"type": "speaker.identify", "account": ALICE, "score": 0.9, "method": "both"})
        assert (await self._recv())["state"] == "identified"

    async def say(self, text: str, hint: str | None = None, *, voice: bool = False, how: str | None = None,
                  nearest: str | None = None, alike: bool | None = None) -> str:
        """``voice``: say it as the voice agent does, with the state of its call. ``how``: how a shared microphone knows whose voice it is, ``nearest``, whose it sounds like, and ``alike`` for a session match."""
        self._n += 1
        self.events, self.waits, started = [], [], time.monotonic()
        voice_block = ({"voice": {"how": how, **({"nearest": nearest} if nearest else {}),
                                  **({"alike": alike} if alike is not None else {})}} if how else {})
        await self._send({"type": "turn.start", "turn_id": f"t{self._n}", "input": "text", "text": text,
                          "speaker": {"account": ALICE, **voice_block}, **({"privacy_hint": hint} if hint else {}),
                          **({"listening_mode": "always", "reply_max_words": 40} if voice else {})})
        said = ""
        while True:
            msg = await self._recv()
            self.events.append((time.monotonic() - started, msg))
            if msg.get("type") == "reply.text" and msg.get("interim"):
                self.waits.append(msg["delta"])
            elif msg.get("type") == "reply.text":
                said += msg["delta"]
            if msg.get("type") == "reply.done":
                assert msg["reason"] == "complete", msg
                return said

    def at(self, text: str) -> float:
        """When the reply (or a notify) first contained ``text``."""
        said = ""
        for when, msg in self.events:
            said += msg.get("delta", "") if msg.get("type") == "reply.text" else msg.get("text") or ""
            if text in said:
                return when
        raise AssertionError(f"{text!r} was never said")

    async def close(self) -> None:
        await self._in.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(self.task, 3)


@asynccontextmanager
async def voice_call(tmp_path: Path, model: Callable[[Any], Step], *, ha: HomeAssistant | None = None,
                     library: Library | None = None, music: dict[str, Any] | None = None, before: Callable[[Any], None] | None = None,
                     caps: str | list[str] | None = "all", accounts: dict[str, Any] | None = None, llm_key: str | None = None, **extra: Any) -> AsyncIterator[tuple[Call, HomeAssistant, Server]]:
    """``model(request body)`` returns what the model streams for one completion. ``caps=None``: the default grant (no locks)."""
    ha = ha or HomeAssistant()
    llm = Server(lambda method, path, body: model(body))
    raw: dict[str, Any] = {
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 8.0,
        "devices": [{"device_id": "gw", "token_sha256": hashlib.sha256(b"gw-tok").hexdigest(), "user": None, "ceiling": "unknown",
                     "gateway": True, "attested_accounts": {ALICE: {"person": "Alice", "ceiling": "adult",
                                                                         **({"caps": caps} if caps is not None else {})}, **(accounts or {})}}],
        "llm": {"url": f"{llm.url}/v1", "model": "stub", **({"api_key_env": "LLM_T"} if llm_key else {})},
        "ha": {"url": ha.url, "token": "ha-secret-token", "dry_run": False, "home_tool": True, "home_refresh_s": 60.0}, **extra}
    if library is not None or music is not None:
        raw["media"] = {"speakers": {"living room": BAR}, "default_room": "living room", "aliases": {"sonos": "living room"},
                        "music": music if music is not None else {"backend": "music_assistant"},
                        **({"audiobookshelf": {"enabled": True, "url": library.url, "token_env": "ABS_T", "library_id": "lib"}}
                           if library is not None else {})}
    cfg = build_household_config(parse_config(raw, environ={"LLM_T": llm_key or "", "ABS_T": "abs-secret-token", "SP_ID": "id", "SP_SECRET": "secret"}))
    if before is not None:
        before(cfg.brain)
    call = Call(create_app(cfg))
    if "media" in raw:  # from a call, nothing plays in the house unasked: these are said in a room of it
        call.room = "living room"
    await cfg.brain.startup()
    try:
        for _ in range(200):
            if cfg.brain._home.names:
                break
            await asyncio.sleep(0.01)
        await call.open()
        try:
            yield call, ha, llm
        finally:
            await call.close()
    finally:
        await cfg.brain.shutdown()
        for server in (ha, llm, library):
            if server is not None:
                server.stop()
