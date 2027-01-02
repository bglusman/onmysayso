"""Media and recipe tools in the core: config, who is offered what, dispatch denials, and one end-to-end turn."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_tools.ha import HaClient
from onmysayso_tools.media import MEDIA_TOOL, MediaConfig, MediaTool, TvSource, _Playing
from onmysayso_tools.outcome import Heard
from onmysayso_tools.outside import plain
from onmysayso_tools.recipes import RECIPE_TOOL, RecipeTool
from onmysayso_tools.spotify import SpotifyClient
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import REFUSED_PRIVATE_NETWORK, TOOL_CAP, dispatch_tool, offered_tools  # noqa: E402
from household.brain import all_answered, build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.skills import capability_prompt, skill_listing  # noqa: E402

FIXTURES = HERE.parent.parent / "libs" / "onmysayso-tools" / "tests" / "fixtures"
BAR = "media_player.test_bar"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


class _Resp(io.BytesIO):
    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


class _FakeHA(HaClient):
    def __init__(self, *, ma_players: set[str] | None = None) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=False)
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.reads: list[tuple[str, dict[str, Any]]] = []
        self.ma_players = {BAR} if ma_players is None else ma_players

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            return {"state": "idle", "attributes": {}}
        data = body or {}
        if path == "/api/template":
            self.reads.append((path, data))
            tpl = str(data.get("template") or "")
            return "ma-entry-1" if any(f"'{e}'" in tpl for e in self.ma_players) else None
        if path == "/api/services/music_assistant/search?return_response":
            self.reads.append((path, data))
            q = str(data.get("name") or "")
            items = ([{"media_type": "playlist", "uri": "library://playlist/9", "name": "Jazz Mix", "version": "", "image": None}]
                     if "jazz" in q.lower() else [])
            return {"changed_states": [], "service_response": {
                "artists": [], "albums": [], "tracks": [], "playlists": items, "radio": [], "audiobooks": [], "podcasts": []}}
        self.posts.append((path, data))
        return []


def _tools() -> tuple[MediaTool, RecipeTool, _FakeHA]:
    ha = _FakeHA()
    return MediaTool(ha, MediaConfig(speakers={"living room": BAR}, default_room="living room", music_backend="music_assistant")), RecipeTool(), ha


def _ctx(tmp_path: Path, media: MediaTool | None, recipes: RecipeTool | None, urls: list[str]) -> ToolContext:
    def opener(url: str, timeout: float = 0) -> _Resp:
        urls.append(url)
        return _Resp((FIXTURES / "themealdb_search_arrabiata.json").read_bytes())
    ctx = ToolContext(SimpleNamespace(media=media, recipes=recipes, room=None), MemoryPolicy(LogMemory(tmp_path / "m.sqlite")),
                      "Alice", "s1")
    ctx.opener = opener
    return ctx


# ------------------------------------------------------------------------------------------- caps and offers

def test_tool_caps_are_the_existing_ones():
    assert TOOL_CAP[MEDIA_TOOL] == Cap.DEVICE_CONTROL and TOOL_CAP[RECIPE_TOOL] == Cap.WEB_EGRESS


@pytest.mark.parametrize("ceiling,user,mode,hint,want", [
    ("adult", "Alice", "normal", False, {"media", "recipe"}),
    ("adult", "Alice", "private", False, set()),  # nothing leaves the house, and a music search may
    ("adult", "Alice", "off_the_record", False, set()),
    ("adult", "Alice", "normal", True, {"media", "recipe"}),  # a guest may play music and may search the web
    ("guest", None, "normal", False, {"media", "recipe"}),
    ("household", None, "normal", False, {"media"}),  # no web egress on a shared household ceiling
    ("teen", "Sam", "normal", False, {"media"}),  # a teen's egress is stripped
    ("child", "Kid", "normal", False, set()),
    ("unknown", None, "normal", False, set()),
    ("nonsense", None, "normal", False, set()),
])
def test_who_is_offered_media_and_recipes(tmp_path, ceiling, user, mode, hint, want):
    media, recipes, _ = _tools()
    dec = decide_turn(ceiling=ceiling, user=user, mode=mode, guest_hint=hint)
    got = {t.name for t in offered_tools(decision=dec, media=media, recipes=recipes)} & {MEDIA_TOOL, RECIPE_TOOL}
    assert got == want
    assert not {t.name for t in offered_tools(decision=dec)} & {MEDIA_TOOL, RECIPE_TOOL}  # not configured: never offered


@pytest.mark.parametrize("backend", ["spotify", "music_assistant"])
@pytest.mark.parametrize("mode,context_private", [("private", False), ("off_the_record", False), ("normal", True)])
def test_music_search_never_leaves_in_private_modes(tmp_path, backend, mode, context_private):
    asked: list[str] = []

    def opener(req: Any, timeout: float = 0) -> _Resp:
        asked.append(req.full_url)
        return _Resp(b"{}")

    ha = _FakeHA()
    media = MediaTool(ha, MediaConfig(speakers={"living room": BAR}, default_room="living room", music_backend=backend),
                      spotify=SpotifyClient("id", "secret", opener=opener))
    dec = replace(decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False), context_private=context_private)
    out = dispatch_tool(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Miles Davis"}, _ctx(tmp_path, media, None, []),
                        decision=dec)
    assert out.startswith("refused:") and not asked and not ha.posts and not ha.reads


@pytest.mark.parametrize("ceiling,user,mode,media_ok,recipe_ok", [
    ("adult", "Alice", "normal", True, True),
    ("adult", "Alice", "private", False, False),
    ("child", "Kid", "normal", False, False),
    ("unknown", None, "normal", False, False),
    ("household", None, "normal", True, False),
])
def test_dispatch_enforces_the_same_rules_even_if_the_model_calls_anyway(tmp_path, ceiling, user, mode, media_ok, recipe_ok):
    media, recipes, ha = _tools()
    urls: list[str] = []
    ctx = _ctx(tmp_path, media, recipes, urls)
    dec = decide_turn(ceiling=ceiling, user=user, mode=mode, guest_hint=False)
    m = dispatch_tool(MEDIA_TOOL, {"action": "pause"}, ctx, decision=dec)
    r = dispatch_tool(RECIPE_TOOL, {"action": "search", "query": "arrabiata"}, ctx, decision=dec)
    assert m.startswith("refused:") != media_ok and r.startswith("refused:") != recipe_ok
    assert len(ha.posts) == (1 if media_ok else 0) and len(urls) == (1 if recipe_ok else 0)


def test_a_recipe_search_never_leaves_with_private_context_on_an_ordinary_turn(tmp_path):
    media, recipes, _ = _tools()
    urls: list[str] = []
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ask = {"action": "search", "query": "arrabiata"}
    out = dispatch_tool(RECIPE_TOOL, ask, _ctx(tmp_path, media, recipes, urls), decision=replace(dec, context_private=True))
    assert out == REFUSED_PRIVATE_NETWORK and urls == []


def test_dispatch_revoked_identity_and_unconfigured_tools(tmp_path):
    media, recipes, ha = _tools()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = _ctx(tmp_path, media, recipes, [])
    assert "withdrawn" in dispatch_tool(MEDIA_TOOL, {"action": "pause"}, ctx, decision=dec, still_valid=lambda: False)
    assert "withdrawn" in dispatch_tool(RECIPE_TOOL, {"action": "search", "query": "x"}, ctx, decision=dec, still_valid=lambda: False)
    bare = _ctx(tmp_path, None, None, [])
    assert dispatch_tool(MEDIA_TOOL, {"action": "pause"}, bare, decision=dec) == "error: unknown tool 'media'"
    assert dispatch_tool(RECIPE_TOOL, {"action": "search"}, bare, decision=dec) == "error: unknown tool 'recipe'"
    assert ha.posts == []


def test_a_recipe_turn_reads_through_the_real_dispatch_path(tmp_path):
    _, recipes, _ = _tools()
    ctx = _ctx(tmp_path, None, recipes, [])
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    out = dispatch_tool(RECIPE_TOOL, {"action": "search", "query": "arrabiata"}, ctx, decision=dec)
    assert json.loads(plain(out))["results"][0]["name"] == "Penne Arrabiata"


def test_prompt_and_skill_listing_mention_a_skill_only_when_it_is_offered():
    assert capability_prompt([]) == "" and "media tool" in capability_prompt([MEDIA_TOOL])
    assert "known_for" in capability_prompt([MEDIA_TOOL])
    assert "recipe tool" in capability_prompt([RECIPE_TOOL]) and "media tool" not in capability_prompt([RECIPE_TOOL])
    said = skill_listing("what can you do", {MEDIA_TOOL, RECIPE_TOOL})
    assert said is not None and "music" in said and "recipes" in said
    assert "music" not in (skill_listing("what can you do", {"get_time"}) or "")


# ------------------------------------------------------------------------------------------- config

def _raw(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {"version": 1, "state_dir": str(tmp_path / "s"),
            "devices": [{"device_id": "d", "token_sha256": _sha("t"), "user": "Alice", "ceiling": "adult"}],
            "llm": {"url": "http://127.0.0.1:1/v1", "model": "m"}, "ha": {"url": "http://ha.example:8123", "token": "x"},
            **extra}


def test_media_and_recipes_are_off_unless_configured(tmp_path):
    cfg = parse_config(_raw(tmp_path))
    assert cfg.media is None and cfg.recipes is None


def test_media_config_parses_and_hides_the_audiobookshelf_token(tmp_path):
    raw = _raw(tmp_path, media={
        "speakers": {"Living Room": BAR}, "default_room": "living room", "music": {"backend": "plex"}, "max_volume": 50,
        "audiobookshelf": {"enabled": True, "url": "http://abs.example:13378", "token_env": "ABS_T", "library_id": "L"}},
        recipes={"enabled": True})
    cfg = parse_config(raw, environ={"ABS_T": "abs-secret"})
    assert cfg.media is not None and cfg.media.config.music_backend == "plex" and cfg.media.config.audiobooks
    assert cfg.media.config.speakers == {"living room": BAR} and cfg.media.config.max_volume == 50
    assert cfg.media.audiobookshelf is not None and cfg.media.audiobookshelf.token == "abs-secret"
    assert "abs-secret" not in repr(cfg) and cfg.recipes is not None and cfg.recipes.api_key == "1"


def test_audiobooks_stay_off_when_the_flag_is_false_or_missing(tmp_path):
    base = {"speakers": {"den": BAR}, "default_room": "den"}
    for abs_cfg in (None, {"enabled": False, "url": "http://abs.example", "token_env": "UNSET_VAR"}):
        cfg = parse_config(_raw(tmp_path, media={**base, **({"audiobookshelf": abs_cfg} if abs_cfg else {})}), environ={})
        assert cfg.media is not None and not cfg.media.config.audiobooks and cfg.media.audiobookshelf is None


@pytest.mark.parametrize("media", [
    {"speakers": {}, "default_room": "x"},
    {"speakers": {"den": "light.den"}, "default_room": "den"},
    {"speakers": {"den": BAR}, "default_room": "attic"},
    {"speakers": {"den": BAR}, "default_room": "den", "bogus": 1},
    {"speakers": {"den": BAR}, "default_room": "den", "music": {"backend": "spotify"}},
    {"speakers": {"den": BAR}, "default_room": "den", "audiobookshelf": {"enabled": True, "url": "http://a", "token_env": "UNSET_VAR"}},
    {"speakers": {"den": BAR}, "default_room": "den", "audiobookshelf": {"enabled": True, "url": "ftp://a", "token_env": "X"}},
    {"speakers": {"den": BAR}, "default_room": "den", "tv": {"den": {}}},
    {"speakers": {"den": BAR}, "default_room": "den", "tv": {"attic": {"player": BAR}}},
    {"speakers": {"den": BAR}, "default_room": "den", "tv": {"den": {"player": "light.tv"}}},
    {"speakers": {"den": BAR}, "default_room": "den", "tv": {"den": {"input_sensor": BAR}}},
    {"speakers": {"den": BAR}, "default_room": "den", "tv": {"den": {"player": BAR, "extra": 1}}},
])
def test_bad_media_config_is_a_startup_error(tmp_path, media):
    with pytest.raises(ValueError):
        parse_config(_raw(tmp_path, media=media), environ={"X": "y"})


def test_media_tv_config_parses_through_parse_config(tmp_path):
    raw = _raw(tmp_path, media={
        "speakers": {"Living Room": BAR, "den": "media_player.den"},
        "default_room": "living room",
        "tv": {
            "Living Room": {"player": "media_player.living_tv", "input_sensor": "sensor.bar_input"},
            "den": {"input_sensor": "sensor.den_input"},
        },
    })
    cfg = parse_config(raw)
    assert cfg.media is not None
    assert cfg.media.config.tv == {
        "living room": TvSource(player="media_player.living_tv", input_sensor="sensor.bar_input"),
        "den": TvSource(input_sensor="sensor.den_input"),
    }
    assert parse_config(_raw(tmp_path, media={"speakers": {"den": BAR}, "default_room": "den", "tv": None})).media.config.tv == {}  # type: ignore[union-attr]


# ------------------------------------------------------------------------------------------- end to end

class _Quiet(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, handler: type[BaseHTTPRequestHandler], owner: Any) -> None:
        self.owner = owner
        super().__init__(("127.0.0.1", 0), handler)


class _LLM(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a: Any) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        owner = self.server.owner  # type: ignore[attr-defined]
        tools = [t["function"]["name"] for t in body.get("tools") or []]
        owner.offered.append(tools)
        msgs = body.get("messages") or []
        last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
        tool_out = [m for m in msgs[last_user + 1:] if m.get("role") == "tool"]
        owner.system = owner.system or str(msgs[0].get("content"))
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if tool_out:
            delta: dict[str, Any] = {"role": "assistant", "content": "tool_out=" + str(tool_out[-1].get("content"))}
        else:
            tc = [{"index": 0, "id": "c1", "type": "function",
                   "function": {"name": MEDIA_TOOL, "arguments": json.dumps({"action": "play", "kind": "music", "query": "jazz"})}}]
            delta = {"role": "assistant", "tool_calls": tc, **({"content": owner.first_words} if owner.first_words else {})}
        self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()


class _HA(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a: Any) -> None:
        return

    def _send(self, obj: Any) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self._send({"state": "idle", "attributes": {}})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw or b"{}")
        if self.path == "/api/template":
            self._send("ma-entry-1" if f"'{BAR}'" in str(body.get("template") or "") else None)
            return
        if self.path == "/api/services/music_assistant/search?return_response":
            q = str(body.get("name") or "")
            items = ([{"media_type": "playlist", "uri": "library://playlist/9", "name": "Jazz Mix", "version": "", "image": None}]
                     if "jazz" in q.lower() else [])
            self._send({"changed_states": [], "service_response": {
                "artists": [], "albums": [], "tracks": [], "playlists": items, "radio": [], "audiobooks": [], "podcasts": []}})
            return
        self.server.owner.posts.append((urlsplit(self.path).path, body))  # type: ignore[attr-defined]
        self._send([])


class _BrokenHA(_HA):
    def do_POST(self) -> None:
        if self.path.endswith("/play_media"):
            self.send_error(500)
            return
        super().do_POST()


class _Stub:
    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        self.offered: list[list[str]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.system = ""
        self.first_words = ""  # what the model says before its call
        self.srv = _Quiet(handler, self)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


async def _turn(app: Any, device: str, token: str, text: str, *, voice_of: str | None = None) -> str:
    to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    scope = {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws", "subprotocols": [],
             "client": ("127.0.0.1", 55000)}
    await to_app.put({"type": "websocket.connect"})
    task = asyncio.create_task(app(scope, to_app.get, from_app.put))
    assert (await asyncio.wait_for(from_app.get(), 3))["type"] == "websocket.accept"

    async def send(obj: dict[str, Any]) -> None:
        await to_app.put({"type": "websocket.receive", "text": json.dumps(obj)})

    await send({"type": "hello", "protocol": 1, "device_id": device, "token": token, "client_kind": "satellite",
                "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}})
    assert json.loads((await asyncio.wait_for(from_app.get(), 3))["text"])["type"] == "hello.ok"
    spoken: dict[str, Any] = {}
    if voice_of is not None:  # a satellite: it names the account, and how many words a spoken reply may take
        await send({"type": "speaker.identify", "account": voice_of, "method": "both", "score": 0.9})
        assert json.loads((await asyncio.wait_for(from_app.get(), 3))["text"])["type"] == "speaker.state"
        spoken = {"speaker": {"account": voice_of}, "reply_max_words": 60, "turn_source": "wake"}
    await send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": text, **spoken})
    said = ""
    while True:
        ev = await asyncio.wait_for(from_app.get(), 5)
        msg = json.loads(ev["text"]) if ev.get("text") else {}
        said += msg.get("delta", "") if msg.get("type") == "reply.text" else ""
        if msg.get("type") == "reply.done":
            break
    await to_app.put({"type": "websocket.disconnect", "code": 1000})
    await asyncio.wait_for(task, 3)
    return said


def _app(tmp_path: Path, llm: _Stub, ha: _Stub) -> tuple[Any, Any]:
    raw = _raw(tmp_path, media={"speakers": {"living room": BAR}, "default_room": "living room",
                                "music": {"backend": "music_assistant"}}, recipes={"enabled": True})
    raw["state_dir"] = str(tmp_path / "state")
    raw["turn_deadline_s"] = 5.0
    raw["devices"] = [{"device_id": "hh-alice", "token_sha256": _sha("a"), "user": "Alice", "ceiling": "adult"},
                      {"device_id": "hh-kid", "token_sha256": _sha("k"), "user": "Sam", "ceiling": "child"},
                      {"device_id": "room", "token_sha256": _sha("r"), "user": None, "ceiling": "unknown", "gateway": True,
                       "attested_accounts": {"@alice:example.org": {"person": "alice", "ceiling": "adult", "caps": "all"}}}]
    raw["llm"] = {"url": f"http://127.0.0.1:{llm.port}/v1", "model": "stub"}
    raw["ha"] = {"url": f"http://127.0.0.1:{ha.port}", "token": "t", "dry_run": False}
    cfg = build_household_config(parse_config(raw), host="127.0.0.1", port=8765)
    return create_app(cfg), cfg


def test_adult_turn_plays_on_the_configured_speaker_and_a_child_turn_is_refused(tmp_path):
    llm, ha = _Stub(_LLM), _Stub(_HA)
    app, cfg = _app(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            said = await _turn(app, "hh-alice", "a", "play some jazz")
            assert set(llm.offered[0]) >= {MEDIA_TOOL, RECIPE_TOOL}
            assert "media tool" in llm.system and "recipe tool" in llm.system
            assert "Playing Jazz Mix on the living room speaker." in said
            assert ha.posts == [("/api/services/music_assistant/play_media",
                                 {"media_id": "library://playlist/9", "media_type": "playlist", "enqueue": "replace",
                                  "entity_id": BAR})]
            llm.offered.clear()
            ha.posts.clear()
            said = await _turn(app, "hh-kid", "k", "play some jazz")
            assert not {MEDIA_TOOL, RECIPE_TOOL} & set(llm.offered[0])
            assert "not allowed" in said and ha.posts == []
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()


@pytest.mark.parametrize(("voice", "text", "broken", "calls", "words"), [
    ("@alice:example.org", "play some jazz", False, 1, ""),  # heard at once: nothing is said, and the model is not asked again
    (None, "play some jazz", False, 2, "Playing Jazz Mix"),  # in writing it answers
    ("@alice:example.org", "play some jazz and also tell me a joke", False, 2, "Playing Jazz Mix"),  # something else was asked
    ("@alice:example.org", "play some jazz and set a timer for ten minutes", False, 2, "Playing Jazz Mix"),
    ("@alice:example.org", "play some jazz", True, 2, "didn't work"),  # it did not start: told
])
def test_what_is_heard_at_once_is_not_told_as_well(tmp_path, voice, text, broken, calls, words):
    llm, ha = _Stub(_LLM), _Stub(_BrokenHA if broken else _HA)
    app, cfg = _app(tmp_path, llm, ha)

    async def case() -> str:
        await cfg.brain.startup()
        try:
            return await _turn(app, "room" if voice else "hh-alice", "r" if voice else "a", text, voice_of=voice)
        finally:
            await cfg.brain.shutdown()

    try:
        said = asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()
    assert (words in said) if words else said == ""
    assert len(llm.offered) == calls and (broken or len(ha.posts) == 1)


class _BookAbs:
    """An Audiobookshelf stand-in that records what it was asked; nothing is a real server."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(self, query: str, limit: int = 4) -> list[Any]:
        self.calls.append("search")
        return []

    def start(self, item_id: str, title: str = "") -> Any:
        self.calls.append("start")
        raise AssertionError("a refused turn must not open a session")

    def save_progress(self, *a: Any) -> None:
        self.calls.append("save")


@pytest.mark.parametrize("ceiling,user,hint,plays", [
    ("adult", "Alice", False, True),
    ("adult", "Alice", True, False),    # an adult lowered to guest by the client
    ("teen", "Tina", False, False),
    ("household", None, False, False),  # the shared device, nobody identified
    ("unknown", None, False, False),
])
def test_only_an_identified_adults_dispatch_may_play_an_audiobook(tmp_path, ceiling, user, hint, plays):
    ha = _FakeHA()
    book = _BookAbs()
    media = MediaTool(ha, MediaConfig(speakers={"living room": BAR}, default_room="living room", audiobooks=True), book)  # type: ignore[arg-type]
    ctx = _ctx(tmp_path, media, None, [])
    dec = decide_turn(ceiling=ceiling, user=user, mode="normal", guest_hint=hint)
    out = dispatch_tool(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "dune"}, ctx, decision=dec)
    if plays:
        assert book.calls == ["search"] and out.startswith("No audiobook")
    else:
        assert book.calls == []
        assert out.startswith("refused:")


def test_spotify_credentials_come_from_named_environment_variables_only(tmp_path):
    base = {"speakers": {"den": BAR}, "default_room": "den", "aliases": {"sonos": "den"}}
    music = {"backend": "spotify", "client_id_env": "SP_ID", "client_secret_env": "SP_SECRET"}
    cfg = parse_config(_raw(tmp_path, media={**base, "music": music}), environ={"SP_ID": "the-id", "SP_SECRET": "the-secret"})
    assert cfg.media is not None and cfg.media.spotify is not None and cfg.media.spotify.market == "US"
    assert cfg.media.config.aliases == {"sonos": "den"} and "the-secret" not in repr(cfg) and "the-id" not in repr(cfg)
    for bad in ({"backend": "spotify"}, {**music, "client_secret_env": "UNSET"}, {**music, "client_secret": "the-secret"},
                {**music, "market": "USA"}):
        with pytest.raises(ValueError) as e:
            parse_config(_raw(tmp_path, media={**base, "music": bad}), environ={"SP_ID": "the-id", "SP_SECRET": "the-secret"})
        assert "the-secret" not in str(e.value)


def test_a_media_section_without_a_music_backend_leaves_music_off(tmp_path):
    cfg = parse_config(_raw(tmp_path, media={"speakers": {"den": BAR}, "default_room": "den"}))
    assert cfg.media is not None and cfg.media.config.music_backend == "none"
    ha = _FakeHA()
    media = MediaTool(ha, MediaConfig(speakers={"den": BAR}, default_room="den"))
    assert "music isn't set up" in media.run({"action": "play", "kind": "music", "query": "jazz"}, may_send_out=True)
    assert ha.posts == []


@pytest.mark.parametrize("backend", ["spotify", "music_assistant"])
@pytest.mark.parametrize("ceiling,user,leaves", [
    ("adult", "Alice", True), ("guest", None, True), ("household", None, False), ("teen", "Sam", False)])
def test_a_music_search_leaves_the_house_only_on_a_turn_with_web_egress(tmp_path, backend, ceiling, user, leaves):
    asked: list[str] = []

    def opener(req: Any, timeout: float = 0) -> _Resp:
        asked.append(req.full_url)
        return _Resp(json.dumps({"access_token": "x", "expires_in": 3600}).encode() if "token" in req.full_url else b"{}")
    ha = _FakeHA()
    media = MediaTool(ha, MediaConfig(speakers={"living room": BAR}, default_room="living room", music_backend=backend),
                      spotify=SpotifyClient("id", "secret", opener=opener))
    dec = decide_turn(ceiling=ceiling, user=user, mode="normal", guest_hint=False)
    assert dec.allows(Cap.WEB_EGRESS) is leaves
    out = dispatch_tool(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Miles Davis"}, _ctx(tmp_path, media, None, []),
                        decision=dec)
    assert bool(asked or ha.posts or ha.reads) is leaves
    assert out.startswith("refused:") is not leaves
    if not leaves:
        assert "may not use the web" in out
        assert dispatch_tool(MEDIA_TOOL, {"action": "pause"}, _ctx(tmp_path, media, None, []), decision=dec).startswith("Paused")


def test_music_assistant_volume_cap_and_audit_through_dispatch(tmp_path):
    media, _, ha = _tools()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = _ctx(tmp_path, media, None, [])
    assert "70 percent" in dispatch_tool(MEDIA_TOOL, {"action": "volume", "level": 100}, ctx, decision=dec)
    assert ha.posts[-1] == ("/api/services/media_player/volume_set", {"volume_level": 0.7, "entity_id": BAR})
    assert ha.calls[-1]["path"] == "/api/services/media_player/volume_set"
    out = dispatch_tool(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "jazz"}, ctx, decision=dec)
    assert out == "Playing Jazz Mix on the living room speaker."
    assert ha.calls[-1]["path"] == "/api/services/music_assistant/play_media"
    assert ha.calls[-1]["body"]["media_id"] == "library://playlist/9"
    # Guest may play music, with the same volume cap and no audiobooks.
    guest = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)
    assert dispatch_tool(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "jazz"}, ctx, decision=guest).startswith("Playing")
    assert dispatch_tool(MEDIA_TOOL, {"action": "volume", "level": 95}, ctx, decision=guest).endswith("70 percent (the most I will set).")


class _TrackedBook:
    """A paused audiobook an adult started, on the living room speaker."""

    def __init__(self, reported: str = "http://abs.example/t/1") -> None:
        self.saved: list[Any] = []
        self.ha = _FakeHA()
        self.ha.state = lambda entity: {"state": "paused", "attributes": {  # type: ignore[method-assign]
            "media_content_id": reported, "media_position": 500, "media_duration": 1000}}
        self.media = MediaTool(self.ha, MediaConfig(speakers={"living room": BAR}, default_room="living room", audiobooks=True), self)  # type: ignore[arg-type]
        self.media._books[BAR] = _Playing("b1", 0, 1000, "http://abs.example/t/1", 1000)

    def save_progress(self, *a: Any) -> None:
        self.saved.append(a)


@pytest.mark.parametrize("ceiling,user,resumes", [("adult", "Alice", True), ("guest", None, False), ("teen", "Sam", False),
                                                  ("household", None, False)])
def test_only_an_identified_adult_resumes_a_paused_audiobook(tmp_path, ceiling, user, resumes):
    book = _TrackedBook()
    dec = decide_turn(ceiling=ceiling, user=user, mode="normal", guest_hint=False)
    out = dispatch_tool(MEDIA_TOOL, {"action": "resume"}, _ctx(tmp_path, book.media, None, []), decision=dec)
    assert (out == "Resumed in the living room.") is resumes and out.startswith("refused:") is not resumes
    assert bool(book.ha.posts) is resumes and book.saved == []


def test_a_guest_resumes_what_another_app_put_on_after_the_book(tmp_path):
    book = _TrackedBook("spotify:track:something-else")
    dec = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)
    assert dispatch_tool(MEDIA_TOOL, {"action": "resume"}, _ctx(tmp_path, book.media, None, []), decision=dec).startswith("Resumed")


@pytest.mark.parametrize(("command", "args", "all_of_it"), [
    ("pause the music", {"action": "pause"}, True),
    ("could you turn it down a bit please", {"action": "volume", "change": "down"}, True),
    ("set the volume to 30 percent", {"action": "volume", "level": 30}, True),
    ("play Hall and Oates", {"action": "play", "query": "Hall & Oates"}, True),
    ("play What It Sounds Like from KPop Demon Hunters", {"action": "play", "query": "What It Sounds Like", "from": "KPop Demon Hunters"}, True),
    ("pause the music and set a timer for ten minutes", {"action": "pause"}, False),
    ("pause the music, set a timer for ten minutes", {"action": "pause"}, False),
    ("turn it down, how long is left on my timer?", {"action": "volume", "change": "down"}, False),
    ("play Hall and Oates and dim the lights", {"action": "play", "query": "Hall & Oates"}, False),
    ("play some jazz quietly", {"action": "play", "query": "jazz"}, False),
    ("play some jazz at volume 20", {"action": "play", "query": "jazz"}, False),
    ("skip two songs", {"action": "next"}, False),
    ("stop the music, turn off the living room", {"action": "stop"}, False),
    ("stop the music in the living room", {"action": "stop"}, True),
    ("pause the sonos", {"action": "pause"}, True),
    ("play Beyonc\u00e9", {"action": "play", "query": "Beyonce"}, True),
])
def test_silence_only_when_every_word_was_answered(command, args, all_of_it):
    media, _, ha = _tools()
    media.config = replace(media.config, aliases={"sonos": "living room"})
    ha.state = lambda _e: {"state": "playing", "attributes": {"volume_level": 0.4}}  # type: ignore[method-assign]
    out = media._told(args, "living room", Heard("Done."))
    assert all_answered(command, [out]) is all_of_it
    if args["action"] != "play":  # what plays is searched for first: see the turns above
        out = media.run(args)
        assert isinstance(out, Heard) and all_answered(command, [out]) is all_of_it


@pytest.mark.parametrize("first_words", ["", "Sure! "])
def test_what_was_done_without_words_stays_in_the_conversation(tmp_path, first_words):
    """"No, the other one" has to refer to something."""
    llm, ha = _Stub(_LLM), _Stub(_HA)
    llm.first_words = first_words
    app, cfg = _app(tmp_path, llm, ha)

    async def case() -> list[str]:
        await cfg.brain.startup()
        try:
            await _turn(app, "room", "r", "play some jazz", voice_of="@alice:example.org")
            cfg.brain._memory_policy.flush()
            return [t for (t,) in cfg.brain._log_memory.db.execute("SELECT text FROM events WHERE kind = 'assistant'").fetchall()]
        finally:
            await cfg.brain.shutdown()

    try:
        kept = asyncio.run(case())
    finally:
        llm.stop()
        ha.stop()
    assert len(kept) == 1 and kept[0].startswith(first_words.strip()) and "Playing Jazz Mix" in kept[0]
