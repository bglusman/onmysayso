"""Quiet room media while listening, through the real core, protocol, Lua engine and satellites.

All tests run in-process with fake Home Assistant, fake Audiobookshelf, fake devices and in-memory WebSocket transport
(no loopback sockets needed).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))
LOCAL_SAT_TESTS = ROOT / "apps" / "local-satellite" / "tests"
ESP_SAT_TESTS = ROOT / "apps" / "esphome-satellite" / "tests"
for _fakes in (LOCAL_SAT_TESTS, ESP_SAT_TESTS):
    if str(_fakes) not in sys.path:
        sys.path.insert(0, str(_fakes))

from household.brain import HouseholdBrain, build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from onmysayso_protocol import messages as m  # noqa: E402
from onmysayso_tools.outside import TurnOutside  # noqa: E402
from onmysayso_tools.audiobookshelf import AbsClient, AbsPlayback  # noqa: E402
from onmysayso_tools.ha import HaClient, HaError  # noqa: E402
from onmysayso_tools.media import (  # noqa: E402
    LISTENING_DECISION,
    ListeningMediaFacts,
    ListeningMediaOutcome,
    MediaConfig,
    MediaTool,
)
from onmysayso_tools.outcome import Changed  # noqa: E402
from onmysayso_voice.speakerid.policy import Tier  # noqa: E402
from onmysayso_voice.transport import EnergyVad, Speaker, WakeGate  # noqa: E402
from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector  # noqa: E402
from web_client.server import Connection  # noqa: E402

BAR = "media_player.test_bar"
KITCHEN = "media_player.test_kitchen"
TOKEN = "CANARY_QUIET_TEST_TOKEN"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()
ACCT_1 = "@acct1:example.org"
ACCT_2 = "@acct2:example.org"
BOOK_URL = "http://abs.example/api/items/b1/file/1"


class FakeHA(HaClient):
    """Records every GET and POST; supports injected failures and simulates pause/play/volume changes."""

    def __init__(self) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=False)
        self.states: dict[str, dict[str, Any]] = {
            BAR: {"state": "idle", "attributes": {"volume_level": 0.40}},
            KITCHEN: {"state": "idle", "attributes": {"volume_level": 0.50}},
        }
        self.events: list[tuple[str, str, dict[str, Any] | None]] = []
        self.fail_get: Exception | None = None
        self.fail_post: Exception | None = None
        self._ha_lock = threading.Lock()

    def clear_events(self) -> None:
        with self._ha_lock:
            self.events.clear()

    def posts(self) -> list[tuple[str, dict[str, Any]]]:
        with self._ha_lock:
            return [(p, b or {}) for method, p, b in self.events if method == "POST"]

    def gets(self) -> list[str]:
        with self._ha_lock:
            return [p for method, p, _b in self.events if method == "GET"]

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        with self._ha_lock:
            self.events.append((method, path, body))
        if method == "GET":
            if self.fail_get is not None:
                raise self.fail_get
            if path == "/api/services":
                return [{"domain": "media_player"}, {"domain": "music_assistant"}]
            entity = path.rsplit("/", 1)[-1]
            return dict(self.states.get(entity, {"state": "idle", "attributes": {}}))
        if path == "/api/template":
            return "ma-entry-1"
        if path == "/api/services/music_assistant/search?return_response":
            return {
                "changed_states": [],
                "service_response": {
                    "artists": [],
                    "albums": [],
                    "tracks": [{
                        "media_type": "track",
                        "uri": "spotify://track/test-1",
                        "name": "Test Track",
                        "version": "",
                        "artists": [{"name": "Artist One"}],
                    }],
                    "playlists": [],
                    "radio": [],
                    "audiobooks": [],
                    "podcasts": [],
                },
            }
        if self.fail_post is not None:
            raise self.fail_post
        data = body or {}
        entity = str(data.get("entity_id") or "")
        st = self.states.setdefault(entity, {"state": "idle", "attributes": {}})
        attrs = dict(st.get("attributes") or {})
        if path == "/api/services/media_player/media_pause":
            st["state"] = "paused"
        elif path == "/api/services/media_player/media_play":
            st["state"] = "playing"
        elif path == "/api/services/media_player/media_stop":
            st["state"] = "idle"
        elif path == "/api/services/media_player/volume_set":
            attrs["volume_level"] = float(data["volume_level"])
        elif path == "/api/services/media_player/play_media":
            st["state"] = "playing"
            attrs["media_content_id"] = data.get("media_content_id")
        elif path == "/api/services/music_assistant/play_media":
            st["state"] = "playing"
            attrs["media_content_id"] = data.get("media_id")
        st["attributes"] = attrs
        return []


class FakeAbs(AbsClient):
    """Records every Audiobookshelf call so tests prove pause/resume never saves a bogus position."""

    def __init__(self) -> None:
        super().__init__(url="http://abs.example", token="tok", library_id="lib1")
        self.started: list[str] = []
        self.saved: list[tuple[str, float, float]] = []

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        self.started.append(item_id)
        return AbsPlayback(item_id=item_id, title=title or "Test Book", url=BOOK_URL,
                           offset_s=120.0, track_start_s=0.0, duration_s=3600.0, track_duration_s=3600.0)

    def save_progress(self, item_id: str, current_time: float, duration: float) -> None:
        self.saved.append((item_id, current_time, duration))


def _media_tool(tmp_path: Path, ha: FakeHA | None = None, abs_client: FakeAbs | None = None) -> tuple[MediaTool, FakeHA, FakeAbs]:
    ha = ha or FakeHA()
    abs_client = abs_client or FakeAbs()
    cfg = MediaConfig(
        speakers={"living room": BAR, "kitchen": KITCHEN},
        default_room="living room",
        music_backend="music_assistant",
        audiobooks=True,
    )
    tool = MediaTool(ha, cfg, abs_client, quiet_state_path=tmp_path / "quiet-players.json")
    return tool, ha, abs_client


def _start_book(tool: MediaTool, ha: FakeHA, room: str = "living room") -> None:
    out = tool.run({"action": "play", "kind": "audiobook", "item_id": "b1", "room": room},
                   may_play_audiobooks=True)
    assert isinstance(out, Changed), out
    entity = tool.config.speakers[room]
    ha.states[entity] = {
        "state": "playing",
        "attributes": {
            "media_content_id": BOOK_URL,
            "media_position": 125.0,
            "volume_level": 0.40,
        },
    }
    ha.clear_events()


def _start_music(tool: MediaTool, ha: FakeHA, room: str = "living room", volume: float = 0.40) -> None:
    out = tool.run({"action": "play", "kind": "music", "query": "Test Track", "media_type": "track", "room": room},
                   may_send_out=True)
    assert isinstance(out, Changed), out
    entity = tool.config.speakers[room]
    ha.states[entity] = {
        "state": "playing",
        "attributes": {
            "media_content_id": "spotify://track/test-1",
            "media_title": "Test Track",
            "volume_level": volume,
        },
    }
    ha.clear_events()


def _brain_cfg(tmp_path: Path, *, policy: dict[str, Any] | None = None, addressed: str = "off",
               ceiling_2: str = "adult") -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:9999/v1/chat/completions", "model": "fake-local"},
        "ha": {"url": "http://ha.example:8123", "token": "t", "dry_run": False},
        "media": {
            "speakers": {"living room": BAR, "kitchen": KITCHEN},
            "default_room": "living room",
            "music": {"backend": "music_assistant"},
            "audiobookshelf": {"enabled": True, "url": "http://abs.example", "token_env": "ABS_TOK", "library_id": "lib1"},
        },
        "devices": [
            {
                "device_id": "dev-1",
                "token_sha256": TOKEN_HASH,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ACCT_1: {"person": "one", "ceiling": "adult"},
                    ACCT_2: {"person": "two", "ceiling": ceiling_2},
                },
            },
            {
                "device_id": "dev-2",
                "token_sha256": TOKEN_HASH,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ACCT_1: {"person": "one", "ceiling": "adult"},
                },
            },
        ],
        "decisions": {"router": "off", "addressed": addressed},
    }
    if policy is not None:
        raw["policy"] = policy
    return raw


class _InMemoryConnPair:
    """Connects client code directly to web_client.server.Connection without any TCP socket."""

    def __init__(self, app_cfg: Any) -> None:
        self.to_server: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.to_client: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.conn = Connection(app_cfg, self.to_server.get, self.to_client.put, peer=("127.0.0.1", 50000))
        self.task = asyncio.create_task(self.conn.run())

    async def send(self, msg: m.ClientMessage) -> None:
        await self.to_server.put({"type": "websocket.receive", "text": m.encode(msg)})

    async def recv(self, wait_s: float = 3.0) -> dict[str, Any]:
        raw = await asyncio.wait_for(self.to_client.get(), wait_s)
        return json.loads(raw["text"])

    async def recv_until(self, pred: Any, wait_s: float = 3.0) -> list[dict[str, Any]]:
        seen: list[dict[str, Any]] = []
        deadline = time.monotonic() + wait_s
        while True:
            rem = max(0.05, deadline - time.monotonic())
            msg = await self.recv(rem)
            seen.append(msg)
            if pred(msg):
                return seen

    async def hello_and_identify(self, device_id: str, room: str, account: str = ACCT_1) -> None:
        await self.send(m.Hello(protocol=1, device_id=device_id, token=TOKEN, client_kind="satellite", room=room))
        ok = await self.recv()
        assert ok["type"] == "hello.ok"
        await self.send(m.SpeakerIdentify(account=account, method="account"))
        st = await self.recv()
        assert st["type"] == "speaker.state" and st["state"] == "identified"

    async def disconnect(self) -> None:
        await self.to_server.put({"type": "websocket.disconnect"})
        await asyncio.wait_for(self.task, 5.0)


async def _wait_for(pred: Any, wait_s: float = 30.0) -> None:  # long only where it fails: under coverage the first turn took over 3 s
    deadline = time.monotonic() + wait_s
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.01)


async def _make_brain(tmp_path: Path, **kw: Any) -> tuple[HouseholdBrain, Any, FakeHA, FakeAbs]:
    hh = parse_config(_brain_cfg(tmp_path, **kw), environ={"ABS_TOK": "tok"})
    app_cfg = build_household_config(hh, host="127.0.0.1", port=8765)
    brain: HouseholdBrain = app_cfg.brain
    fake_ha = FakeHA()
    fake_abs = FakeAbs()
    assert brain._media is not None
    brain._media.ha = fake_ha
    brain._media.abs = fake_abs
    await brain.startup()
    return brain, app_cfg, fake_ha, fake_abs


# ---------------------------------------------------------------------------- unit & policy tests


def test_command_during_book_pauses_then_resumes_without_saving_position_or_extra_reads(tmp_path: Path) -> None:
    tool, ha, abs_client = _media_tool(tmp_path)
    _start_book(tool, ha)

    tool.start_listening("c1", "living room", "wake")
    # Exactly 2 HA calls between wake and quiet: 1 GET state + 1 POST media_pause. Zero ABS calls.
    assert len(ha.gets()) == 1
    assert ha.posts() == [("/api/services/media_player/media_pause", {"entity_id": BAR})]
    assert abs_client.saved == []
    assert ha.states[BAR]["state"] == "paused"

    ha.clear_events()
    tool.end_listening("c1")
    assert ha.posts() == [("/api/services/media_player/media_play", {"entity_id": BAR})]
    assert ha.states[BAR]["state"] == "playing"
    assert abs_client.saved == []
    assert not (tmp_path / "quiet-players.json").exists()


def test_pause_command_during_book_stays_paused(tmp_path: Path) -> None:
    tool, ha, abs_client = _media_tool(tmp_path)
    _start_book(tool, ha)

    tool.start_listening("c1", "living room", "wake")
    assert ha.states[BAR]["state"] == "paused"
    ha.clear_events()

    out = tool.run({"action": "pause", "room": "living room"})
    assert isinstance(out, Changed)
    assert not (tmp_path / "quiet-players.json").exists()

    ha.clear_events()
    tool.end_listening("c1")
    assert ha.posts() == []
    assert ha.states[BAR]["state"] == "paused"
    assert abs_client.saved == [(("b1", 125.0, 3600.0))]


def test_louder_and_quieter_count_from_pre_quiet_volume_and_stand(tmp_path: Path) -> None:
    tool, ha, _ = _media_tool(tmp_path)
    _start_music(tool, ha, volume=0.40)

    tool.start_listening("c1", "living room", "wake")
    assert ha.posts() == [("/api/services/media_player/volume_set", {"entity_id": BAR, "volume_level": 0.1})]
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)

    ha.clear_events()
    out = tool.run({"action": "volume", "change": "up", "room": "living room"})
    assert "50 percent" in out
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.50)

    ha.clear_events()
    tool.end_listening("c1")
    assert ha.posts() == []
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.50)

    # Verify "quieter" also counts from pre-quiet volume (0.40 - 0.10 = 0.30, not 0.10 - 0.10 = 0.0).
    tool.monotonic = lambda: time.monotonic() + 60  # long after, somebody sets it by hand
    ha.states[BAR]["attributes"]["volume_level"] = 0.40
    ha.clear_events()
    tool.start_listening("c2", "living room", "wake")
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)
    out = tool.run({"action": "volume", "change": "down", "room": "living room"})
    assert "30 percent" in out
    ha.clear_events()
    tool.end_listening("c2")
    assert ha.posts() == []
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.30)


def test_someone_elses_music_tv_other_room_and_matrix_room_are_untouched(tmp_path: Path) -> None:
    tool, ha, _ = _media_tool(tmp_path)
    # 1. Somebody else's music: MediaTool never started anything on BAR.
    ha.states[BAR] = {"state": "playing", "attributes": {"volume_level": 0.50, "media_title": "Other"}}
    tool.start_listening("c1", "living room", "wake")
    assert ha.events == []

    # 2. Another room: start music in living room, wake in kitchen.
    _start_music(tool, ha, room="living room", volume=0.40)
    tool.start_listening("c2", "kitchen", "wake")
    assert ha.events == []

    # 3. Matrix room id: never falls back to default_room.
    tool.start_listening("c3", "!roomid:example.org", "wake")
    assert ha.events == []

    # 4. Book started by us, then switched to TV outside our assistant.
    _start_book(tool, ha, room="living room")
    ha.states[BAR] = {"state": "playing", "attributes": {"source": "TV", "media_content_id": BOOK_URL}}
    tool.start_listening("c4", "living room", "wake")
    assert ha.posts() == []

    # 5. Book started by us, then another app started a different track.
    ha.clear_events()
    tool.monotonic = lambda: time.monotonic() + 60
    ha.states[BAR] = {"state": "playing", "attributes": {"media_content_id": "spotify://track/other"}}
    tool.start_listening("c5", "living room", "wake")
    assert ha.posts() == []


def test_two_devices_in_one_room_and_wake_while_already_quiet(tmp_path: Path) -> None:
    tool, ha, _ = _media_tool(tmp_path)
    _start_music(tool, ha, volume=0.40)

    tool.start_listening("dev-1", "living room", "wake")
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)
    ha.clear_events()

    # Second device wakes in the same room: zero HA calls, no double-ducking.
    tool.start_listening("dev-2", "living room", "wake")
    assert ha.events == []
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)

    # First device wakes again while already quiet: zero HA calls, keeps original 0.40.
    tool.start_listening("dev-1", "living room", "wake")
    assert ha.events == []

    # First device finishes: stays quiet because dev-2 is still listening.
    tool.end_listening("dev-1")
    assert ha.posts() == []
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)

    # Second device finishes: now restores to exact pre-quiet 0.40.
    tool.end_listening("dev-2")
    assert ha.posts() == [("/api/services/media_player/volume_set", {"entity_id": BAR, "volume_level": 0.4})]
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.40)


def test_restart_restores_stale_quiet_speakers_and_skips_tv_or_changed_volume(tmp_path: Path) -> None:
    tool1, ha, _ = _media_tool(tmp_path)
    _start_book(tool1, ha, room="living room")
    _start_music(tool1, ha, room="kitchen", volume=0.60)
    tool1.start_listening("c1", "living room", "wake")
    tool1.start_listening("c2", "kitchen", "wake")
    assert ha.states[BAR]["state"] == "paused"
    assert ha.states[KITCHEN]["attributes"]["volume_level"] == pytest.approx(0.15)
    tool1.close_timers()
    assert (tmp_path / "quiet-players.json").exists()

    # Restart: new MediaTool reads disk state and restores both speakers.
    ha.clear_events()
    tool2, _, _ = _media_tool(tmp_path, ha=ha)
    tool2.restore_stale()
    assert ha.states[BAR]["state"] == "playing"
    assert ha.states[KITCHEN]["attributes"]["volume_level"] == pytest.approx(0.60)
    assert not (tmp_path / "quiet-players.json").exists()

    # If the speaker switched to TV or its volume changed while the core was down, leave it alone.
    (tmp_path / "quiet-players.json").write_text(json.dumps({
        BAR: {"volume": None, "quiet_volume": None, "resume": True, "at": time.time(), "content_id": None, "source": "", "app_name": ""},
        KITCHEN: {"volume": 0.60, "quiet_volume": 0.15, "resume": False, "at": time.time(), "content_id": None, "source": "", "app_name": ""},
    }))
    ha.states[BAR] = {"state": "paused", "attributes": {"source": "TV"}}
    ha.states[KITCHEN] = {"state": "playing", "attributes": {"volume_level": 0.45}}
    ha.clear_events()
    tool2.restore_stale()
    assert len(ha.gets()) == 2  # both were read from the file and looked at
    assert ha.posts() == []
    assert not (tmp_path / "quiet-players.json").exists()


def test_lua_policy_overrides_and_fails_cautiously_to_none(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    tool, ha, _ = _media_tool(tmp_path)
    _start_music(tool, ha, volume=0.50)

    # Custom Lua: 20% for music, none in kitchen.
    lua_src = """
    function decide(facts)
      if facts.room == "kitchen" then
        return { action = "none", percent = 0 }
      end
      if facts.kind == "music" then
        return { action = "volume", percent = 20 }
      end
      return { action = "pause", percent = 0 }
    end
    """
    dispatcher = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={LISTENING_DECISION: PolicySpec(engine="lua", source=lua_src)},
    )
    tool.quiet_policy = lambda facts: dispatcher.decide(LISTENING_DECISION, facts).value
    tool.start_listening("c1", "living room", "wake")
    assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.10)
    tool.end_listening("c1")

    # Broken Lua: falls back to action="none" (0 HA calls) and logs warning.
    bad_dispatcher = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={LISTENING_DECISION: PolicySpec(engine="lua", source="function decide(f) return { bad = 1 } end")},
    )
    tool.quiet_policy = lambda facts: bad_dispatcher.decide(LISTENING_DECISION, facts).value
    ha.clear_events()
    with caplog.at_level("WARNING"):
        tool.start_listening("c2", "living room", "wake")
    assert ha.posts() == []
    assert "policy decision=listening_media" in caplog.text

    # Built-in check: audiobook -> pause, music -> 25%.
    default_d = PolicyDispatcher()
    assert default_d.decide(LISTENING_DECISION, ListeningMediaFacts("audiobook", "living room", "wake")).value == \
        ListeningMediaOutcome("pause", 0)
    assert default_d.decide(LISTENING_DECISION, ListeningMediaFacts("music", "living room", "wake")).value == \
        ListeningMediaOutcome("volume", 25)


def test_ha_failure_never_raises_and_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    tool, ha, _ = _media_tool(tmp_path)
    _start_book(tool, ha)

    ha.fail_get = HaError("boom", "Home Assistant down")
    with caplog.at_level("WARNING"):
        tool.start_listening("c1", "living room", "wake")
    assert "could not read speaker state" in caplog.text

    ha.fail_get = None
    ha.fail_post = HaError("boom", "Home Assistant down")
    with caplog.at_level("WARNING"):
        tool.start_listening("c2", "living room", "wake")
    assert "could not quiet" in caplog.text

    ha.fail_post = None
    tool.end_listening("c2")
    assert not (tmp_path / "quiet-players.json").exists()
    tool.start_listening("c3", "living room", "wake")
    assert ha.states[BAR]["state"] == "paused"
    ha.fail_post = HaError("boom", "Home Assistant down")
    with caplog.at_level("WARNING"):
        tool.end_listening("c3")
    assert "could not restore" in caplog.text
    tool.close_timers()


# ---------------------------------------------------------------------------- real core + Connection tests


def test_core_connection_ignored_cancelled_disconnect_and_two_devices(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, abs_client = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        c1 = _InMemoryConnPair(app_cfg)
        c2 = _InMemoryConnPair(app_cfg)
        try:
            await c1.hello_and_identify("dev-1", "living room", ACCT_1)
            await c2.hello_and_identify("dev-2", "living room", ACCT_1)

            # Wake on dev-1 pauses book.
            await c1.send(m.ListenStart("wake"))
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            assert abs_client.saved == []

            # Wake on dev-2 while already quiet holds it open.
            await c2.send(m.ListenStart("wake"))
            await asyncio.sleep(0.05)

            # Empty audio turn on dev-1 releases dev-1's hold, but dev-2 still holds it!
            await c1.send(m.TurnStart("t-empty", "audio"))
            await c1.send(m.TurnEnd("t-empty"))
            await c1.recv_until(lambda x: x["type"] == "reply.done")
            await asyncio.sleep(0.05)
            assert ha.states[BAR]["state"] == "paused"

            # Disconnect on dev-2 restores at once!
            await c2.disconnect()
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")

            # A cancelled turn says nothing about the microphone: the satellite does.
            await c1.send(m.ListenStart("button"))
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            await c1.send(m.TurnStart("t-cancel", "audio"))
            await c1.send(m.TurnCancel("t-cancel"))
            await c1.recv_until(lambda x: x["type"] == "reply.done")
            await asyncio.sleep(0.05)
            assert ha.states[BAR]["state"] == "paused"
            await c1.send(m.ListenEnd())
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")
        finally:
            await c1.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_esphome_transport_sends_listen_start_at_wake_followup_and_end(tmp_path: Path) -> None:
    async def _run() -> None:
        from esphome_satellite.audio_server import AudioServer
        from esphome_satellite.transport import EspTransport, ResetPolicy
        from onmysayso_voice.transport import VoiceCore

        brain, app_cfg, ha, abs_client = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        await pair.hello_and_identify("dev-1", "living room", ACCT_1)

        events: list[tuple[str, str]] = []
        seen_before_stt: list[str] = []

        class FakeEspDevice:
            up = True
            muted = False
            wants_flac = False
            can_listen_while_playing = False

            async def run(self, _handler: Any) -> None:
                await asyncio.sleep(10)

            async def wake_words_on(self, _on: bool) -> None:
                return

            def event(self, _ev: Any, **_kw: Any) -> None:
                return

            def announce(self, _url: str, *, then_listen: bool) -> None:
                del then_listen

            def play(self, _url: str) -> None:
                return

            def stop_playing(self) -> None:
                return

        class FakeStt:
            async def transcribe(self, _pcm: bytes, sample_rate: int = 16000) -> str:
                del sample_rate
                seen_before_stt.append(ha.states[BAR]["state"])
                return "what time is it"

        class FakeTts:
            async def synthesize(self, _text: str) -> tuple[bytes, int]:
                return bytes(3200), 16000

        class FakeSatBrain:
            def listen_start(self, _acct: str, source: str) -> None:
                events.append(("start", source))
                asyncio.get_running_loop().create_task(pair.send(m.ListenStart(source)))

            def listen_end(self) -> None:
                events.append(("end", ""))
                asyncio.get_running_loop().create_task(pair.send(m.ListenEnd()))

            async def reply(self, _text: str, _history: list[dict[str, str]], _access: Any) -> str:
                return "It is noon."

        fake_dev = FakeEspDevice()
        sat_brain = FakeSatBrain()
        gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        transport = EspTransport(
            [Speaker(ACCT_1, Tier.ADULT)], fake_dev, AudioServer(None), gate, EnergyVad(),  # type: ignore[arg-type]
            listen_s=0.3, conversation_max_s=5.0, wake_words={"okay_nabu": ACCT_1},
        )
        transport.on_listen_start = sat_brain.listen_start
        transport.on_listen_end = sat_brain.listen_end
        core = VoiceCore(
            transcriber=FakeStt(), synthesizer=FakeTts(), brain=sat_brain,
            policy=ResetPolicy(), vad_factory=EnergyVad, keep_history=False, guard_s=0.0, wake_gate=gate,
        )
        try:
            # Wake word starts listening and pauses the book BEFORE any audio is judged.
            await transport.on_start("okay_nabu")
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            assert events == [("start", "wake")]
            assert abs_client.saved == []

            # Ignored wake / user aborts: restores immediately.
            await transport.on_stop(abort=True)
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")
            assert events[-1] == ("end", "")

            # Button press also sends listen.start("button").
            await transport.on_start(None)
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            assert events[-1] == ("start", "button")
            await transport.on_stop(abort=True)
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")
        finally:
            del core
            await transport.leave()
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_local_satellite_session_quiets_at_wake_before_stt_and_restores_on_close(tmp_path: Path) -> None:
    async def _run() -> None:
        from local_satellite.session import Session
        from satfakes import FakeRoom, Stt, Tts, config, parts, wake_and

        brain, app_cfg, ha, abs_client = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        await pair.hello_and_identify("dev-1", "living room", ACCT_1)

        events: list[tuple[str, str]] = []
        state_at_stt: list[str] = []

        class BridgeBrain:
            def listen_start(self, _acct: str, source: str) -> None:
                events.append(("start", source))
                asyncio.get_running_loop().create_task(pair.send(m.ListenStart(source)))

            def listen_end(self) -> None:
                events.append(("end", ""))
                asyncio.get_running_loop().create_task(pair.send(m.ListenEnd()))

            async def reply(self, _text: str, _history: list[dict[str, str]], _access: Any) -> str:
                return "Here is the answer."

        class ObservingStt(Stt):
            async def transcribe(self, pcm: bytes) -> str:
                state_at_stt.append(ha.states[BAR]["state"])
                return await super().transcribe(pcm)

        room = FakeRoom()
        tts = Tts()
        cfg = config(listening={"idle_s": 1.0, "conversation_max_s": 3.0})
        sat = Session(cfg, room, stt=ObservingStt("Librarian, what time is it?"), tts=tts, brain=BridgeBrain(), **parts())
        task = asyncio.create_task(sat.run())
        try:
            await _wait_for(lambda: sat.transport.audio.up or task.done())
            await asyncio.sleep(0.05)

            # Wake happens -> book is paused before STT runs.
            room.speak(wake_and())
            await _wait_for(lambda: sat.gate.wakes == 1)
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            await _wait_for(lambda: bool(tts.said) and not sat._playing, wait_s=10.0)
            assert events[0] == ("start", "wake") and ("start", "speaking") in events
            assert state_at_stt and state_at_stt[0] == "paused"
            assert abs_client.saved == []

            # After follow-up window expires with no speech, satellite sends listen.end and book resumes.
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing", wait_s=6.0)
            assert events[-1] == ("end", "")
        finally:
            sat.quit()
            await asyncio.wait_for(task, 5.0)
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_core_brain_listen_end_releases_original_speaker_after_switch() -> None:
    async def _run() -> None:
        from onmysayso_client.core_brain import CoreBrain, _CoreClient
        from onmysayso_client.settings import CoreConfig

        sent: list[dict[str, Any]] = []

        class FakeWs:
            closed = False

            async def send_str(self, data: str) -> None:
                sent.append(json.loads(data))

            async def close(self) -> None:
                self.closed = True

        cfg = CoreConfig(url="ws://127.0.0.1:8765/ws", device_id="dev-1", token_env="T")
        cb = CoreBrain(cfg, "tok", room="living room")
        c1 = _CoreClient(cfg, "tok", "living room", ACCT_1, lambda: None)
        c2 = _CoreClient(cfg, "tok", "living room", ACCT_2, lambda: None)
        c1._ws = FakeWs()  # type: ignore[assignment]
        c2._ws = FakeWs()  # type: ignore[assignment]
        cb._clients[ACCT_1] = c1
        cb._clients[ACCT_2] = c2

        cb.listen_start(ACCT_1, "wake")
        await asyncio.sleep(0.02)
        cb.listen_start(ACCT_2, "speaking")
        # Even if voice id switched active account to ACCT_2, listen_end releases ACCT_1's hold.
        cb.listen_end(ACCT_2)
        await asyncio.sleep(0.02)
        assert sent == [{"type": "listen.start", "source": "wake"}, {"type": "listen.start", "source": "speaking"},
                        {"type": "listen.end"}]
        await cb.close()

    asyncio.run(_run())


def test_core_addressed_ignored_turn_restores_at_once(tmp_path: Path) -> None:
    async def _run() -> None:
        class LowProbDecisionClient:
            binary_noul = False

            def systemone(self, _model: str, _state: str, _questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
                return {"addressed": 0.01}, None, 1.0

            def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
                return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0

        hh = parse_config(_brain_cfg(tmp_path, addressed="on"), environ={"ABS_TOK": "tok"})
        from dataclasses import replace as dc_replace
        hh_with_router = dc_replace(hh, decisions=dc_replace(hh.decisions, router="auto", addressed="on"))
        brain = HouseholdBrain(hh_with_router, decision_client=LowProbDecisionClient())
        from web_client.server import Config as AppConfig
        app_cfg = AppConfig(devices=build_household_config(hh, host="127.0.0.1", port=8765).devices, brain=brain)
        fake_ha = FakeHA()
        fake_abs = FakeAbs()
        assert brain._media is not None
        brain._media.ha = fake_ha
        brain._media.abs = fake_abs
        await brain.startup()
        _start_book(brain._media, fake_ha)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room", ACCT_1)
            await pair.send(m.ListenStart("wake"))
            await _wait_for(lambda: fake_ha.states[BAR]["state"] == "paused")

            await pair.send(m.TurnStart(
                "t-ign", "text", text="pass the salt please",
                speaker=m.TurnSpeaker(ACCT_1), turn_source="wake",
            ))
            msgs = await pair.recv_until(lambda x: x["type"] == "reply.done")
            done = msgs[-1]
            assert done.get("ignored") is True
            # Restored at once without waiting for listen.end or the 20s timeout.
            await _wait_for(lambda: fake_ha.states[BAR]["state"] == "playing")
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_core_normal_turn_keeps_quiet_until_listen_end(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, abs_client = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room", ACCT_1)
            await pair.send(m.ListenStart("wake"))
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")

            # Use a built-in deterministic route ("what timers do I have") so no LLM HTTP call is needed.
            await pair.send(m.TurnStart(
                "t-cmd", "text", text="list my timers",
                speaker=m.TurnSpeaker(ACCT_1), turn_source="wake",
            ))
            msgs = await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert msgs[-1].get("ignored") is None
            # Stays quiet through reply / follow-up until listen.end arrives.
            await asyncio.sleep(0.05)
            assert ha.states[BAR]["state"] == "paused"
            assert abs_client.saved == []

            await pair.send(m.ListenEnd())
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")
            assert abs_client.saved == []
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_esphome_followup_listening_keeps_quiet_until_run_end(tmp_path: Path) -> None:
    async def _run() -> None:
        from esphome_satellite.audio_server import AudioServer
        from esphome_satellite.transport import EspTransport

        brain, app_cfg, ha, abs_client = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        await pair.hello_and_identify("dev-1", "living room", ACCT_1)
        events: list[tuple[str, str]] = []

        class FakeEspDevice:
            up = True
            muted = False
            wants_flac = False
            can_listen_while_playing = True

            async def run(self, _handler: Any) -> None:
                await asyncio.sleep(10)

            async def wake_words_on(self, _on: bool) -> None:
                return

            def event(self, _ev: Any, **_kw: Any) -> None:
                return

            def announce(self, _url: str, *, then_listen: bool) -> None:
                del then_listen

            def play(self, _url: str) -> None:
                return

            def stop_playing(self) -> None:
                return

        gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        transport = EspTransport(
            [Speaker(ACCT_1, Tier.ADULT)], FakeEspDevice(), AudioServer(None), gate, EnergyVad(),  # type: ignore[arg-type]
            listen_s=0.3, conversation_max_s=5.0, wake_words={"okay_nabu": ACCT_1}, barge_in=True,
        )

        def ls(_acct: str, src: str) -> None:
            events.append(("start", src))
            asyncio.get_running_loop().create_task(pair.send(m.ListenStart(src)))

        def le() -> None:
            events.append(("end", ""))
            asyncio.get_running_loop().create_task(pair.send(m.ListenEnd()))

        transport.on_listen_start = ls
        transport.on_listen_end = le
        try:
            await transport.on_start("okay_nabu")
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            # Follow-up listen after reply emits listen.start("followup") and stays paused.
            transport._listen(0.3)
            await asyncio.sleep(0.05)
            assert ("start", "followup") in events
            assert ha.states[BAR]["state"] == "paused"
            assert abs_client.saved == []
            # Run ends -> listen.end -> resumed.
            transport._end_run()
            await _wait_for(lambda: ha.states[BAR]["state"] == "playing")
            assert events[-1] == ("end", "")
        finally:
            await transport.leave()
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def _on_fake_time(tool: MediaTool) -> Any:
    """Let the timers of ``tool`` run only when the test says so: ``pass_time(20)`` runs those due within 20 s."""
    due: list[list[Any]] = []

    class Timer:
        def __init__(self, entry: list[Any]) -> None:
            self.entry = entry

        def cancel(self) -> None:
            if self.entry in due:
                due.remove(self.entry)

    def later(seconds: float, then: Any) -> Timer:
        due.append([seconds, then])
        return Timer(due[-1])

    def pass_time(seconds: float) -> None:
        for entry in list(due):
            entry[0] -= seconds
            if entry[0] <= 0:
                due.remove(entry)
                entry[1]()

    tool.later = later
    return pass_time


def test_core_keeps_quiet_through_a_long_reply_and_restores_after_twenty_seconds_of_nothing(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        media, pass_time = brain._media, _on_fake_time(brain._media)
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.ListenStart("wake"))
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            await pair.send(m.TurnStart("t1", "text", text="list my timers", speaker=m.TurnSpeaker(ACCT_1), turn_source="wake"))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            await pair.send(m.ListenStart("speaking"))
            await _wait_for(lambda: {what for _, what in media._busy} == {"speaking"})
            pass_time(30)
            assert ha.states[BAR]["state"] == "paused"
            await pair.send(m.ListenStart("followup"))
            await _wait_for(lambda: not media._busy)
            await asyncio.get_running_loop().run_in_executor(brain._quiet_pools["home"], lambda: None)  # what was sent before is done
            pass_time(19)
            assert ha.states[BAR]["state"] == "paused"
            pass_time(1)
            assert ha.states[BAR]["state"] == "playing"

            # A turn without audio ends too: the watchdog still runs for the next wake.
            await pair.send(m.TurnStart("t2", "audio"))
            await pair.send(m.TurnEnd("t2"))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            await _wait_for(lambda: not media._busy)
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_a_turn_never_waits_for_a_slow_speaker(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        release, stuck, real = threading.Event(), threading.Event(), ha._req

        def slow(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if threading.current_thread().name.startswith("quiet"):
                stuck.set()
                assert release.wait(10)
            return real(method, path, body)

        ha._req = slow  # type: ignore[method-assign]
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.ListenStart("wake"))
            await _wait_for(stuck.is_set)
            await pair.send(m.TurnStart("t1", "text", text="list my timers", speaker=m.TurnSpeaker(ACCT_1), turn_source="wake"))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            await pair.send(m.ListenStart("speaking"))
            await pair.send(m.ListenEnd())
            # Neither does a command to that very speaker, nor the next turn.
            out = await asyncio.wait_for(asyncio.to_thread(brain._media.run, {"action": "volume", "change": "up"}), 3)
            assert isinstance(out, Changed)
            await pair.send(m.TurnStart("t2", "text", text="list my timers", speaker=m.TurnSpeaker(ACCT_1), turn_source="followup"))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert not release.is_set() and ha.states[BAR]["state"] == "playing"
            release.set()
            await _wait_for(lambda: [p.rsplit("/", 1)[-1] for p, _ in ha.posts()] == ["volume_set", "media_pause", "media_play"])
            assert ha.states[BAR]["attributes"]["volume_level"] == pytest.approx(0.5)
        finally:
            release.set()
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize("parts", [1, 2])
def test_esphome_says_that_it_speaks_until_every_part_of_the_answer_was_said(parts: int) -> None:
    async def _run() -> None:
        from esphome_satellite.audio_server import AudioServer
        from esphome_satellite.transport import EspTransport

        class Device:
            up, muted, wants_flac, can_listen_while_playing = True, False, False, False

            def __getattr__(self, _name: str) -> Any:
                return lambda *_a, **_k: None

        gate, server = WakeGate(TranscriptWakeDetector(), mode="wake_word"), AudioServer(None)
        server.offer = lambda _clip: "http://test/clip"  # type: ignore[method-assign]
        transport = EspTransport([Speaker(ACCT_1, Tier.ADULT)], Device(), server, gate, EnergyVad(),  # type: ignore[arg-type]
                                 listen_s=0.3, conversation_max_s=5.0, wake_words={"okay_nabu": ACCT_1})
        events: list[str] = []
        transport.on_listen_start = lambda _acct, source: events.append(source)
        transport.on_listen_end = lambda: events.append("end")
        await transport.on_start("okay_nabu")
        transport.turn_started()
        gate.close_window(ACCT_1)  # "goodbye": it does not listen again afterwards
        for _ in range(parts):
            await transport.play(bytes(3200), 16000)
            assert events[-1] == "speaking"
            assert transport._clip is not None
            transport._clip.fetched_at = time.monotonic()
            transport._played.set()
            await transport.drain()
            assert "end" not in events
        transport.turn_ended()
        assert events[0] == "wake" and events[-1] == "end" and events.count("end") == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------- the whole way: satellite, client, protocol, core, tool


class _House:
    """A real satellite session on the real core over a websocket of this machine; the device, the room and the player are fake."""

    def __init__(self, tmp_path: Path, satellite: str, playing: str, *heard: str, **brain: Any) -> None:
        self.tmp_path, self.satellite, self.playing, self.heard, self.brain_args = tmp_path, satellite, playing, heard, brain

    async def __aenter__(self) -> _House:
        import uvicorn
        from web_client.server import create_app

        self.brain, app_cfg, self.ha, _ = await _make_brain(self.tmp_path, **self.brain_args)
        assert self.brain._media is not None
        self.media = self.brain._media
        if self.playing:
            (_start_book if self.playing == "book" else _start_music)(self.media, self.ha)
        self.server = uvicorn.Server(uvicorn.Config(create_app(app_cfg), host="127.0.0.1", port=0, log_level="error", lifespan="off"))
        self.serving = asyncio.create_task(self.server.serve())
        await _wait_for(lambda: self.server.started)
        core = {"url": f"ws://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}/ws", "device_id": "dev-1"}
        room = {"name": "living room", "account": ACCT_1}
        if self.satellite == "esphome":
            import espfakes
            from esphome_satellite.session import Session as EspSession

            self.device, self.tts = espfakes.FakeDevice(), espfakes.Tts()
            self.stt: Any = espfakes.Stt(*self.heard)
            self.session: Any = EspSession(espfakes.config(core=core, room=room), environ={"ESP_TOKEN": TOKEN}, stt=self.stt, tts=self.tts,
                                           vad_factory=EnergyVad, make_client=self.device.client, retry_s=0.05)
        else:
            import satfakes
            from local_satellite.session import Session as LocalSession

            self.room, self.tts, self.stt = satfakes.FakeRoom(), satfakes.Tts(), satfakes.Stt(*self.heard)
            self.session = LocalSession(satfakes.config(core=core, room=room, listening={"idle_s": 3.0}), self.room, stt=self.stt,
                                        tts=self.tts, **satfakes.parts(environ={"SAT_TOKEN": TOKEN}))
        self.running = asyncio.create_task(self.session.run())
        await _wait_for(lambda: self.session.core_problem is None and self.session.transport.problem is None if self.satellite == "esphome"
                        else self.session._core_problem is None and self.session.transport.audio.up, 10)
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.session.quit()
        await asyncio.wait_for(self.running, 10)
        self.server.should_exit = True
        await asyncio.wait_for(self.serving, 10)
        await self.brain.shutdown()

    async def wake_and_speak(self) -> None:
        if self.satellite == "esphome":
            import espfakes

            await self.device.wake()
            await self.device.say(espfakes.noise(0.6))
        else:
            import satfakes

            self.room.speak(satfakes.wake_and())

    async def speak(self) -> None:
        """Without a wake word, in the window after a reply."""
        if self.satellite == "esphome":
            import espfakes

            await _wait_for(lambda: self.device.state == "STREAMING_MICROPHONE")
            await self.device.say(espfakes.noise(0.6))
        else:
            import numpy as np
            import satfakes

            self.room.speak(np.concatenate([satfakes.noise(0.7, satfakes.SPEECH_LEVEL), np.zeros(16000, "<i2")]))

    async def over(self) -> None:
        """The conversation has ended and the speaker is put back."""
        await _wait_for(lambda: not self.session.transport._listening if self.satellite == "esphome" else not self.session._listening, 10)
        await asyncio.sleep(0.1)
        await asyncio.get_running_loop().run_in_executor(self.brain._quiet_pools["home"], lambda: None)

    @property
    def sent(self) -> list[str]:
        return [p.rsplit("/", 1)[-1] for p, _ in self.ha.posts() if "/media_player/" in p]

    @property
    def now(self) -> tuple[str, float]:
        return self.ha.states[BAR]["state"], self.ha.states[BAR]["attributes"]["volume_level"]


SATELLITES = pytest.mark.parametrize("satellite", ["esphome", "local"])


@SATELLITES
@pytest.mark.parametrize(("playing", "word"), [("book", "stop"), ("music", "stop"), ("music", "Stop, please."), ("book", "okay stop")])
def test_a_bare_stop_on_a_satellite_really_stops_what_plays(tmp_path: Path, satellite: str, playing: str, word: str) -> None:
    async def _run() -> None:
        # The computer's satellite needs its own wake phrase only once: "stop" is said in the conversation that follows.
        heard = (word,) if satellite == "esphome" else ("Librarian", word)
        async with _House(tmp_path, satellite, playing, *heard) as house:
            await house.wake_and_speak()
            if satellite == "local":
                await _wait_for(lambda: house.tts.said == ["Yes?"] and not house.session.busy)
                await house.speak()
            await _wait_for(lambda: "media_stop" in house.sent)
            await house.over()
            assert house.sent == (["media_pause", "media_stop"] if playing == "book" else ["volume_set", "media_stop", "volume_set"])
            assert house.now == ("idle", 0.4)
            assert house.tts.said == ([] if satellite == "esphome" else ["Yes?"])  # the silence says it

    asyncio.run(_run())


@pytest.mark.parametrize("ceiling", ["unknown", "guest", "child"])
@pytest.mark.parametrize("word", ["stop", "turn off the lights and stop"])
def test_anybody_may_stop_what_plays_here_and_nothing_else(tmp_path: Path, ceiling: str, word: str) -> None:
    """A bare "stop" is mostly too short to tell whose voice it is."""

    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path, ceiling_2=ceiling)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.TurnStart("t1", "text", text=word, speaker=m.TurnSpeaker(ACCT_2)))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert [p.rsplit("/", 1)[-1] for p, _ in ha.posts()] == (["media_stop"] if word == "stop" else [])
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize("action", ["play", "resume", "volume", "next"])
def test_the_right_everybody_has_is_only_to_stop_or_pause(action: str) -> None:
    from types import SimpleNamespace

    from household.authority import dispatch_tool
    from household.policy import decide_turn

    nobody = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False)
    ctx: Any = SimpleNamespace(assistant=SimpleNamespace(), outside=TurnOutside())
    assert dispatch_tool("media", {"action": action}, ctx, decision=nobody, anybody=True).startswith("refused")
    for at_hand in ("stop", "pause"):
        assert not dispatch_tool("media", {"action": at_hand}, ctx, decision=nobody, anybody=True).startswith("refused")


@SATELLITES
@pytest.mark.parametrize("playing", ["", "ended"])
def test_a_bare_stop_with_nothing_of_ours_playing_is_the_goodbye_it_was(tmp_path: Path, satellite: str, playing: str) -> None:
    async def _run() -> None:
        heard = ("stop",) if satellite == "esphome" else ("Librarian", "stop")
        async with _House(tmp_path, satellite, "music" if playing else "", *heard) as house:
            house.media.monotonic = lambda: time.monotonic() + 60
            house.ha.states[BAR]["state"] = "idle"  # what we played came to its end
            await house.wake_and_speak()
            if satellite == "local":
                await _wait_for(lambda: house.tts.said == ["Yes?"] and not house.session.busy)
                await house.speak()
            await house.over()
            assert house.tts.said[-1] == "Okay." and house.sent == []

    asyncio.run(_run())


@SATELLITES
def test_what_was_just_asked_for_plays_on_and_a_stop_in_that_moment_stops_it(tmp_path: Path, satellite: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        # "Pick an audiobook for me" needs no model.
        async with _House(tmp_path, satellite, "", "Librarian, pick an audiobook for me", "stop") as house:
            from onmysayso_tools.audiobookshelf import AbsBook

            monkeypatch.setattr(house.media, "_pick_one", lambda: [AbsBook(item_id="b1", title="Test Book", author="A")])
            monkeypatch.setattr("household.brain.Heard", type("Told", (), {}))  # an answer with words, after which the microphone stays open
            await house.wake_and_speak()
            await _wait_for(lambda: bool(house.tts.said) and "play_media" in house.sent)
            if satellite == "esphome":
                await _wait_for(lambda: house.device.runs == 2)
            else:
                await _wait_for(lambda: not house.session.busy)
            await asyncio.sleep(0.2)
            assert house.now[0] == "playing" and "media_pause" not in house.sent  # the microphone is open, and nobody speaks
            house.ha.states[BAR]["attributes"]["media_content_id"] = BOOK_URL
            await house.speak()
            await _wait_for(lambda: "media_stop" in house.sent)
            assert "media_pause" not in house.sent  # what sounds like speech may be the book itself
            await house.over()
            assert house.now[0] == "idle"

    asyncio.run(_run())


@pytest.mark.parametrize("why", ["muted", "a television plays", "nothing of ours plays", "not meant for it"])
def test_after_a_silent_turn_the_device_does_not_listen_on_when(tmp_path: Path, why: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        async with _House(tmp_path, "esphome", "music", "stop" if why == "nothing of ours plays" else "pause") as house:
            transport = house.session.transport
            if why == "muted":
                monkeypatch.setattr(transport, "device", _Muted(transport.device))
            elif why == "a television plays":
                transport.playback_mode = lambda: "careful"
            elif why == "not meant for it":
                monkeypatch.setattr(transport, "turn_ended", _ending_as(transport, "no_wake"))
            house.media._note_locked = lambda *_: None if why != "nothing of ours plays" else type(house.media)._note_locked(house.media, *_)
            await house.wake_and_speak()
            await _wait_for(lambda: "media_stop" in house.sent or "media_pause" in house.sent)
            await house.over()
            await _wait_for(lambda: house.device.state == "IDLE")
            assert house.device.runs == 1

    asyncio.run(_run())


class _Muted:
    muted = True

    def __init__(self, device: Any) -> None:
        self._device = device

    def __getattr__(self, name: str) -> Any:
        return getattr(self._device, name)


def _ending_as(transport: Any, outcome: str) -> Any:
    ended = transport.turn_ended

    def turn_ended() -> None:
        transport.outcome = outcome
        ended()

    return turn_ended


def test_a_narrator_in_that_moment_is_answered_once_at_most(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Found in review: each answer opened the microphone again, for five minutes."""

    async def _run() -> None:
        async with _House(tmp_path, "esphome", "", "Librarian, pick an audiobook for me", "He walked to the window.", "It was raining.") as house:
            from onmysayso_tools.audiobookshelf import AbsBook

            monkeypatch.setattr(house.media, "_pick_one", lambda: [AbsBook(item_id="b1", title="Test Book", author="A")])
            await house.wake_and_speak()
            await _wait_for(lambda: house.device.runs == 2 and house.device.state == "STREAMING_MICROPHONE")
            await house.speak()
            await _wait_for(lambda: bool(house.tts.said))
            await house.over()
            await _wait_for(lambda: house.device.state == "IDLE")
            assert house.device.runs == 2 and len(house.tts.said) == 1

    asyncio.run(_run())


def test_a_noise_in_that_moment_does_not_end_it_and_a_timer_later_is_listened_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first notes of a song can be taken for speech without words."""

    async def _run() -> None:
        async with _House(tmp_path, "esphome", "", "Librarian, pick an audiobook for me", "", "stop") as house:
            from onmysayso_tools.audiobookshelf import AbsBook

            monkeypatch.setattr(house.media, "_pick_one", lambda: [AbsBook(item_id="b1", title="Test Book", author="A")])
            house.session.transport._listen_s = 4.0  # as on the device: longer than the noise
            await house.wake_and_speak()
            await _wait_for(lambda: house.device.runs == 2 and house.device.state == "STREAMING_MICROPHONE")
            await house.speak()
            await _wait_for(lambda: house.device.runs == 3 and house.device.state == "STREAMING_MICROPHONE")
            house.ha.states[BAR]["attributes"]["media_content_id"] = BOOK_URL
            await house.speak()
            await _wait_for(lambda: "media_stop" in house.sent)
            await house.over()
            await _wait_for(lambda: house.device.state == "IDLE")
            assert house.session.transport._after_silence is False and house.session.transport._go_on()

    asyncio.run(_run())


def test_an_answer_in_two_parts_opens_the_microphone_no_more_than_one_in_one_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Between the parts the device is idle: that is not the end of the conversation (found in review)."""

    async def _run() -> None:
        async with _House(tmp_path, "esphome", "", "Librarian, pick an audiobook for me", "He walked to the window.", "It was raining.") as house:
            from onmysayso_tools.audiobookshelf import AbsBook

            monkeypatch.setattr(house.media, "_pick_one", lambda: [AbsBook(item_id="b1", title="Test Book", author="A")])
            await house.wake_and_speak()
            await _wait_for(lambda: house.device.runs == 2 and house.device.state == "STREAMING_MICROPHONE")
            transport, played = house.session.transport, house.session.transport.play

            async def in_two_parts(pcm: bytes, rate: int) -> None:
                transport._turns += 1
                await played(pcm, rate)
                await transport.drain()
                await asyncio.sleep(0.3)
                transport._turns -= 1
                await played(pcm, rate)

            transport.play = in_two_parts
            await house.speak()
            await _wait_for(lambda: bool(house.tts.said))
            await asyncio.sleep(2)
            assert house.device.runs == 2 and len(house.tts.said) == 1

    asyncio.run(_run())


def test_stop_the_music_after_a_timer_rang_is_for_the_music(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_music(brain._media, ha)
        brain._alerts["dev-1"] = time.monotonic()
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.TurnStart("t1", "text", text="stop the music", speaker=m.TurnSpeaker(ACCT_1), turn_source=None))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert ha.states[BAR]["state"] == "idle"
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize(("source", "silent_before", "mode"), [("followup", True, "on"), ("followup", False, "log"), ("wake", True, "log")])
def test_right_after_a_silent_start_what_is_not_meant_for_it_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, silent_before: bool, mode: str) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path, addressed="log")
        assert brain._media is not None
        _start_book(brain._media, ha)
        if silent_before:
            brain._began_silently["dev-1"] = time.monotonic()
        seen: list[str] = []
        import household.brain as brain_module
        turn = brain_module.HouseholdAgent.run_turn

        def run_turn(self: Any, *a: Any, **k: Any) -> Any:
            seen.append(self.assistant.addressed_cfg[0])
            return turn(self, *a, **k)

        monkeypatch.setattr(brain_module.HouseholdAgent, "run_turn", run_turn)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.TurnStart("t1", "text", text="stop", speaker=m.TurnSpeaker(ACCT_1), turn_source=source))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert seen == [mode]
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


@SATELLITES
@pytest.mark.parametrize("then", ["stop", ""])
def test_after_a_silent_start_the_microphone_stays_open_for_a_moment(tmp_path: Path, satellite: str, then: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The volume is mostly changed right after something began to play."""

    async def _run() -> None:
        async with _House(tmp_path, satellite, "", "Librarian, pick an audiobook for me", then) as house:
            from onmysayso_tools.audiobookshelf import AbsBook

            monkeypatch.setattr(house.media, "_pick_one", lambda: [AbsBook(item_id="b1", title="Test Book", author="A")])
            await house.wake_and_speak()
            await _wait_for(lambda: "play_media" in house.sent)
            if satellite == "esphome":
                await _wait_for(lambda: house.device.runs == 2 and house.device.state == "STREAMING_MICROPHONE")
            else:
                await _wait_for(lambda: not house.session.busy)
            await asyncio.sleep(0.2)
            assert house.now[0] == "playing" and "media_pause" not in house.sent and house.tts.said == []
            if then:
                house.ha.states[BAR]["attributes"]["media_content_id"] = BOOK_URL
                await house.speak()
                await _wait_for(lambda: "media_stop" in house.sent)
            await house.over()
            assert house.now[0] == ("idle" if then else "playing") and house.tts.said == []
            if satellite == "esphome":
                await _wait_for(lambda: house.device.state == "IDLE")
                assert house.device.runs == 2  # after "stop" nothing of ours plays, and nobody is waited for

    asyncio.run(_run())


@pytest.mark.parametrize(("woke", "said", "state"), [(None, "Okay.", "playing"), ("wake", "Stopped in the living room.", "idle")])
@pytest.mark.parametrize("word", ["stop", "stop it", "okay, stop that"])
def test_a_stop_right_after_a_timer_rang_is_for_the_timer_unless_somebody_woke_it(tmp_path: Path, word: str, woke: Any, said: str, state: str) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        brain._alerts["dev-1"] = time.monotonic()
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.TurnStart("t1", "text", text=word, speaker=m.TurnSpeaker(ACCT_1), turn_source=woke))
            got = await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert "".join(x["delta"] for x in got if x["type"] == "reply.text") == said
            assert ha.states[BAR]["state"] == state
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_the_core_says_what_plays_here_to_every_connection_of_the_room(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        one, two, other = (_InMemoryConnPair(app_cfg) for _ in range(3))

        async def here(pair: _InMemoryConnPair) -> bool:
            return (await pair.recv_until(lambda x: x["type"] == "program.state"))[-1]["here"]

        try:
            await one.hello_and_identify("dev-1", "living room", ACCT_1)
            await other.hello_and_identify("dev-2", "kitchen", ACCT_1)
            _start_book(brain._media, ha)
            assert await here(one) is True and await here(other) is False
            await two.hello_and_identify("dev-1", "living room", ACCT_2)
            assert await here(two) is True  # it came later
            brain._media.run({"action": "pause", "room": "living room"})
            assert await here(one) is False and await here(two) is False
        finally:
            for pair in (one, two, other):
                await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


def test_a_long_request_and_a_turn_on_another_accounts_connection_keep_it_quiet(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        media, pass_time = brain._media, _on_fake_time(brain._media)
        _start_book(media, ha)
        woke, voice = _InMemoryConnPair(app_cfg), _InMemoryConnPair(app_cfg)
        release = asyncio.Event()

        async def slow_reply(**_kw: Any) -> Any:
            await release.wait()
            yield "Done."

        try:
            await woke.hello_and_identify("dev-1", "living room", ACCT_1)
            await voice.hello_and_identify("dev-1", "living room", ACCT_2)
            await woke.send(m.ListenStart("wake"))
            await _wait_for(lambda: ha.states[BAR]["state"] == "paused")
            await woke.send(m.ListenStart("speech"))
            await _wait_for(lambda: any(what == "speech" for _, what in media._busy))
            pass_time(24)
            assert ha.states[BAR]["state"] == "paused"
            await woke.send(m.ListenStart("followup"))  # they have finished
            await _wait_for(lambda: not media._busy)
            brain.reply = slow_reply  # type: ignore[method-assign,assignment]
            await voice.send(m.TurnStart("t1", "text", text="something long", speaker=m.TurnSpeaker(ACCT_2), turn_source="wake"))
            await _wait_for(lambda: len(media._busy) == 2)
            pass_time(60)
            assert ha.states[BAR]["state"] == "paused"
            release.set()
            await voice.recv_until(lambda x: x["type"] == "reply.done")
            await _wait_for(lambda: not media._busy)
            pass_time(20)
            assert ha.states[BAR]["state"] == "playing"
        finally:
            for pair in (woke, voice):
                await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())


@pytest.mark.parametrize(("said", "sent"), [
    ("stop", ["media_stop"]), ("pause", ["media_pause"]), ("Pause the music, please.", ["media_pause"]), ("Okay, stop the book.", ["media_stop"]),
    ("stop playing", ["media_stop"]), ("Stop, stop!", ["media_stop"]), ("Please stop", ["media_stop"]), ("Please pause the music.", ["media_pause"]), ("All right, stop", ["media_stop"]), ("Alright, pause", ["media_pause"]),
    ("Okay, thank you, stop.", ["media_stop"]), ("play some jazz", []), ("next song", []), ("pause the music and turn on the lights", [])])
def test_in_private_what_we_play_can_be_stopped_and_nothing_else(tmp_path: Path, said: str, sent: list[str]) -> None:
    """"Stop" always works on music it started."""

    async def _run() -> None:
        brain, app_cfg, ha, _ = await _make_brain(tmp_path)
        assert brain._media is not None
        _start_book(brain._media, ha)
        pair = _InMemoryConnPair(app_cfg)
        try:
            await pair.hello_and_identify("dev-1", "living room")
            await pair.send(m.TurnStart("t1", "text", text=said, privacy_hint="off_the_record", speaker=m.TurnSpeaker(ACCT_1)))
            await pair.recv_until(lambda x: x["type"] == "reply.done")
            assert [p.rsplit("/", 1)[-1] for p, _ in ha.posts()] == sent
        finally:
            await pair.disconnect()
            await brain.shutdown()

    asyncio.run(_run())
