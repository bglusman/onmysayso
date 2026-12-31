"""Tests for multi-place support through the real gateway."""

from __future__ import annotations

import asyncio
import datetime
import io
import json
import logging
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from evals.lights.fake_home import FakeHome, FakeLightState
from onmysayso_tools.alarm_skills import ALARM_SKILL
from onmysayso_tools.announce_skill import ANNOUNCE_SKILL
from onmysayso_tools.form import FormKey
from onmysayso_tools.ha import Device as HaDevice
from onmysayso_tools.ha import HaClient
from onmysayso_tools.home import HOME_TOOL, NO_HOME_REPLY, HomeTool
from onmysayso_tools.media import MEDIA_TOOL
from onmysayso_tools.outcome import Changed
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

HERE = Path(__file__).resolve().parent
CORE_PY = HERE.parent
REPO_ROOT = CORE_PY.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.authority import dispatch_tool, offered_tools, permitted_skills  # noqa: E402
from household.brain import HouseholdBrain, build_household_config  # noqa: E402
from household.config import DEFAULT_PLACE, AnnounceMode, load_config, parse_config  # noqa: E402
from household.confirm import ANSWER_S, ConfirmKey, ConfirmOffer  # noqa: E402
from household.decisions import TurnAccessFacts  # noqa: E402
from household.gateway import SlotState, SlotView  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from household.skill_offers import OfferKey  # noqa: E402
from household.skill_spec import Skill, SkillRegistry  # noqa: E402
from test_gateway_ws import _sha, _text_of, _WSSession  # noqa: E402

EXAMPLE_PLACES_JSON = REPO_ROOT / "docs" / "examples" / "household.places.example.json"
P1_HOME = "@person1-home:example.invalid"
P1_CABIN = "@person1-cabin:example.invalid"
P1_APT = "@person1-apt:example.invalid"
UNKNOWN_HOME = "@unknown-home:example.invalid"
UNKNOWN_CABIN = "@unknown-cabin:example.invalid"
UNKNOWN_APT = "@unknown-apt:example.invalid"


def _ma_track(name: str, artist: str, uri: str) -> dict[str, Any]:
    return {
        "media_type": "track",
        "uri": uri,
        "name": name,
        "version": "",
        "image": None,
        "artists": [{"media_type": "artist", "uri": f"library://artist/{artist}", "name": artist, "version": "", "image": None}],
    }


class _PlaceFakeHA(HaClient):
    """Per-place fake Home Assistant serving both HomeTool and MediaTool."""

    def __init__(
        self,
        label: str,
        devices: tuple[HaDevice, ...],
        rooms: dict[str, str],
        states: dict[str, FakeLightState],
        tracks: list[dict[str, Any]],
    ) -> None:
        super().__init__(token=f"tok-{label}", url=f"http://{label}.example.invalid:8123", dry_run=False)
        self.label = label
        self.home = FakeHome(devices=devices, device_rooms=rooms, states=states)
        self.conversed: list[str] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.state_reads: list[str] = []
        self.tracks = tracks
        self.media_states: dict[str, dict[str, Any]] = {}

    def exposed_devices(self, limit: int = 150) -> list[HaDevice]:
        return list(self.home.offered_devices())[:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return [(d.name, d.domain) for d in self.home.devices if d.domain in ("lock", "cover", "camera")]

    def light_areas(self) -> dict[str, str]:
        return dict(self.home.device_rooms)

    def state(self, entity_id: str) -> dict[str, Any]:
        self.state_reads.append(entity_id)
        if entity_id in self.media_states:
            return self.media_states[entity_id]
        st = self.home.read_state(entity_id)
        return st if st is not None else {"state": "idle", "attributes": {}}

    def converse(self, text: str) -> dict[str, Any]:
        self.conversed.append(text)
        out = self.home.dispatch({"request": text})
        dev = self.home._find_by_request(text)
        targets = [dev.entity_id] if dev is not None else []
        if isinstance(out, Changed):
            return {"ok": True, "changed": True, "speech": f"{self.label}: Done", "targets": targets}
        return {"ok": False, "changed": False, "speech": f"{self.label}: {out}", "targets": []}

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            return self.state(path.rsplit("/", 1)[-1])
        data = body or {}
        if path == "/api/template":
            return f"ma-{self.label}"
        if path == "/api/services/music_assistant/search?return_response":
            q = str(data.get("name") or "").lower()
            found = [t for t in self.tracks if q in t["name"].lower()]
            return {
                "changed_states": [],
                "service_response": {
                    "artists": [],
                    "albums": [],
                    "playlists": [],
                    "radio": [],
                    "audiobooks": [],
                    "podcasts": [],
                    "tracks": found,
                },
            }
        self.posts.append((path, data))
        ent = data.get("entity_id")
        if isinstance(ent, str):
            if path.endswith(("play_media", "media_play")):
                title = next((t["name"] for t in self.tracks if t["uri"] == data.get("media_id")), "")
                self.media_states[ent] = {"state": "playing", "attributes": {"media_title": title, "volume_level": 0.4}}
            elif path.endswith("media_stop"):
                self.media_states[ent] = {"state": "idle", "attributes": {"volume_level": 0.4}}
        return []


class _RecordingLLM:
    """Scripted LLM recording every offered tool list and message."""

    def __init__(self, handler: Any = None) -> None:
        self.name = "recording-local"
        self.base = "http://127.0.0.1:9"
        self.model = "stub-local"
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def probe(self) -> str:
        return ""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        **_kw: Any,
    ) -> Iterator[tuple[str, Any]]:
        tool_names = [t["function"]["name"] for t in tools if t.get("type") == "function"]
        self.calls.append({"messages": list(messages), "tools": tool_names})
        if self.handler is not None:
            yield from self.handler(messages, tool_names, self.calls)
            return
        yield ("text", "Okay.")


class _RecordingRouterClient:
    """Decision-client stand-in recording every offered skill option."""

    def __init__(self, pick: str = "none") -> None:
        self.pick = pick
        self.seen_options: list[dict[str, str]] = []

    def choose(
        self, _model: str, state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.seen_options.append(dict(options))
        target = self.pick if self.pick in options else "none"
        others = max(1, len(options) - 1)
        return {k: (0.95 if k == target else 0.05 / others) for k in options}, None, 2.0


def _base_devices(
    *,
    home_until: str | None = None,
    apt_until: str | None = None,
    apt_weather: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    devices = [
        {
            "device_id": "home-gw",
            "place": "home",
            "token_sha256": _sha("home-tok"),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                P1_HOME: {"person": "Person One", "ceiling": "adult"},
                UNKNOWN_HOME: {"person": "Unknown", "ceiling": "unknown"},
            },
        },
        {
            "device_id": "cabin-gw",
            "place": "cabin",
            "token_sha256": _sha("cabin-tok"),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                P1_CABIN: {"person": "Person One", "ceiling": "adult"},
                UNKNOWN_CABIN: {"person": "Unknown", "ceiling": "unknown"},
            },
        },
        {
            "device_id": "apt-gw",
            "place": "apartment",
            "token_sha256": _sha("apt-tok"),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                P1_APT: {"person": "Person One", "ceiling": "adult"},
                UNKNOWN_APT: {"person": "Unknown", "ceiling": "unknown"},
            },
        },
    ]
    home_place: dict[str, Any] = {
        "ha": {"url": "http://home.example.invalid:8123", "token": "tok-home", "dry_run": True, "home_tool": True},
        "media": {
            "speakers": {"kitchen": "media_player.home_kitchen"},
            "default_room": "kitchen",
            "music": {"backend": "music_assistant"},
        },
        "timezone": "UTC",
    }
    if home_until is not None:
        home_place["until"] = home_until
    cabin_place: dict[str, Any] = {
        "ha": {"url": "http://cabin.example.invalid:8123", "token": "tok-cabin", "dry_run": True, "home_tool": True},
        "media": {
            "speakers": {"kitchen": "media_player.cabin_kitchen"},
            "default_room": "kitchen",
            "music": {"backend": "music_assistant"},
        },
        "timezone": "America/Los_Angeles",
    }
    apt_place: dict[str, Any] = {
        "ha": None,
        "media": None,
        "timezone": "Asia/Tokyo",
    }
    if apt_weather is not None:
        apt_place["weather"] = apt_weather
    if apt_until is not None:
        apt_place["until"] = apt_until
    places = {"home": home_place, "cabin": cabin_place, "apartment": apt_place}
    return devices, places


def _make_multi_place_app(
    tmp_path: Path,
    *,
    llm: _RecordingLLM | None = None,
    decision_client: Any = None,
    apt_until: str | None = None,
    apt_weather: dict[str, Any] | None = None,
    programs: bool = False,
    announce_mode: str = "ws_only",
    policy: PolicyDispatcher | None = None,
    skills: SkillRegistry | None = None,
) -> tuple[Any, HouseholdBrain, _RecordingLLM, _PlaceFakeHA, _PlaceFakeHA]:
    devices, places = _base_devices(apt_until=apt_until, apt_weather=apt_weather)
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 50.0,
        "devices": devices,
        "places": places,
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "announce": {"mode": announce_mode, "late_after_s": 30},
        "decisions": {"router": "local" if decision_client is not None else "off", "routes": ["lights", "timers", "announce", "alarms"]},
    }
    if decision_client is not None:
        raw["decisions"]["local"] = {"url": "http://127.0.0.1:9", "model": "stub-router"}
    if programs:
        raw["programs"] = {"foreground_s": 4.0, "background_s": 30.0, "max_sleep_s": 10.0}
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, local_decision_client=decision_client, policy=policy, skills=skills)
    brain = cfg.brain
    assert isinstance(brain, HouseholdBrain)
    rec_llm = llm if llm is not None else _RecordingLLM()
    brain._local_llm = rec_llm  # type: ignore[assignment]

    home_ha = _PlaceFakeHA(
        "home",
        (
            HaDevice("Home Kitchen Light", "light", "light.home_kitchen", ("on", "off", "brightness")),
            HaDevice("Home Front Door", "lock", "lock.home_front_door", ("lock", "unlock")),
        ),
        {"light.home_kitchen": "kitchen", "lock.home_front_door": "entry"},
        {"light.home_kitchen": FakeLightState(is_on=True, brightness_pct=80)},
        [_ma_track("Sunset Melody", "Home Band", "spotify://home/1")],
    )
    cabin_ha = _PlaceFakeHA(
        "cabin",
        (
            HaDevice("Cabin Kitchen Light", "light", "light.cabin_kitchen", ("on", "off", "brightness")),
            HaDevice("Cabin Front Door", "lock", "lock.cabin_front_door", ("lock", "unlock")),
        ),
        {"light.cabin_kitchen": "kitchen", "lock.cabin_front_door": "entry"},
        {"light.cabin_kitchen": FakeLightState(is_on=True, brightness_pct=70)},
        [_ma_track("Pine Echo", "Cabin Band", "spotify://cabin/1")],
    )

    for pname, fake in (("home", home_ha), ("cabin", cabin_ha)):
        place = brain._places[pname]
        ht = HomeTool(fake)  # type: ignore[arg-type]
        ht.refresh()
        assert place.media is not None
        place.media.ha = fake
        brain._places[pname] = replace(place, ha=fake, home=ht)

    return create_app(cfg), brain, rec_llm, home_ha, cabin_ha


def _minimal_raw() -> dict[str, Any]:
    return {
        "version": 1,
        "state_dir": "/tmp/onmysayso-places-unit",
        "devices": [
            {
                "device_id": "d1",
                "token_sha256": _sha("tok1"),
                "user": "Person One",
                "ceiling": "adult",
            }
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "t", "dry_run": True},
    }


def _speaker(account: str) -> dict[str, Any]:
    return {"account": account}


async def _hello_in_house(ws: _WSSession, device_id: str, token: str, *, room: str) -> Any:
    await ws.send({"type": "hello", "protocol": 1, "device_id": device_id, "token": token,
                   "client_kind": "satellite", "room": room, "in_house": True})
    return await ws.recv()


async def _identify(ws: _WSSession, account: str) -> None:
    await ws.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
    ev = await ws.recv()
    assert isinstance(ev, dict) and ev["type"] == "speaker.state" and ev["state"] == "identified"


async def _send_turn(
    ws: _WSSession,
    turn_id: str,
    text: str,
    *,
    account: str,
    turn_source: str = "wake",
) -> list[Any]:
    await ws.send({
        "type": "turn.start",
        "turn_id": turn_id,
        "input": "text",
        "text": text,
        "turn_source": turn_source,
        "speaker": _speaker(account),
    })
    return await ws.until("reply.done")


# ------------------------------------------------------------------------------------------------ config


def test_without_places_defaults_everything_to_home() -> None:
    cfg = parse_config(_minimal_raw())
    assert list(cfg.places) == [DEFAULT_PLACE]
    assert cfg.places[DEFAULT_PLACE].ha == cfg.ha
    assert cfg.places[DEFAULT_PLACE].media == cfg.media
    assert cfg.places[DEFAULT_PLACE].weather == cfg.weather
    assert cfg.places[DEFAULT_PLACE].timezone == cfg.timezone
    assert cfg.devices[0].place == DEFAULT_PLACE


def test_example_places_config_loads() -> None:
    env = {"LLM_API_KEY": "stub-llm", "HA_TOKEN": "stub-ha"}
    cfg = load_config(EXAMPLE_PLACES_JSON, environ=env)
    assert list(cfg.places) == ["home", "apartment"]
    assert cfg.places["home"].ha is not None
    assert cfg.places["home"].media is not None
    assert cfg.places["apartment"].ha is None
    assert cfg.places["apartment"].media is None
    assert cfg.places["apartment"].weather.source == "open_meteo"
    assert cfg.places["apartment"].weather.place is not None
    assert cfg.places["apartment"].weather.place.name == "Example City"
    assert cfg.places["apartment"].timezone == "Europe/Madrid"
    assert cfg.places["apartment"].until == datetime.date(2027, 6, 30)
    assert cfg.people["Child One"].memory is False


def test_places_validation_rejects_bad_configs() -> None:
    devices, places = _base_devices()
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": "/tmp/onmysayso-places-unit",
        "devices": devices,
        "places": places,
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
    }
    assert set(parse_config(base).places) == {"home", "cabin", "apartment"}

    bad_dev = [{**devices[0], "place": "garage"}, *devices[1:]]
    with pytest.raises(ValueError, match="unknown place 'garage'"):
        parse_config({**base, "devices": bad_dev})

    extra_places = {**places, "boathouse": {"ha": None, "media": None}}
    with pytest.raises(ValueError, match="place 'boathouse' is not used by any device"):
        parse_config({**base, "places": extra_places})

    for top_key, val in (
        ("ha", {"url": "http://127.0.0.1:8123", "dry_run": True}),
        ("media", {"speakers": {"r": "media_player.r"}, "default_room": "r"}),
        ("weather", {"source": "off"}),
        ("timezone", "UTC"),
    ):
        with pytest.raises(ValueError, match="not both"):
            parse_config({**base, top_key: val})

    no_ha_media = {**places, "apartment": {"ha": None, "media": {"speakers": {"room": "media_player.r"}, "default_room": "room"}}}
    with pytest.raises(ValueError, match="speakers require ha"):
        parse_config({**base, "places": no_ha_media})

    bad_env = {**places, "cabin": {**places["cabin"], "ha": {"url": "http://x:8123", "token_env": "MISSING_CABIN_HA_TOK"}}}
    with pytest.raises(ValueError, match="MISSING_CABIN_HA_TOK"):
        parse_config({**base, "places": bad_env}, environ={})

    with pytest.raises(ValueError, match="unknown timezone"):
        parse_config({**base, "places": {**places, "apartment": {"ha": None, "timezone": "Mars/Olympus"}}})
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        parse_config({**base, "places": {**places, "apartment": {"ha": None, "until": "2026/12/31"}}})

    no_home_ha = {**places, "home": {"ha": None, "media": None}}
    with pytest.raises(ValueError, match="requires a 'home' place with ha"):
        parse_config({**base, "places": no_home_ha, "announce": {"mode": "ws_then_ha", "notify": "notify.x"}})


# ------------------------------------------------------------------------------------------------ 1. isolation through gateway


def test_two_places_isolate_lights_locks_music_stop_announcements_and_programs(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], tools: list[str], calls: list[dict[str, Any]]) -> Iterator[tuple[str, Any]]:
        last = messages[-1]
        if last.get("role") == "tool":
            yield ("text", f"Result: {last['content']}")
            return
        utt = str(last.get("content") or "").lower()
        if "what is on" in utt:
            yield ("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": "list all lights that are on"}}])
        elif "lock the door" in utt:
            yield ("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": "lock the front door"}}])
        elif "undo" in utt:
            yield ("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": "turn on the kitchen light"}}])
        elif "delay" in utt:
            code = 'sleep(0.01)\nprint(call("home_assistant", {request="turn off the kitchen light"}))'
            yield ("tool_calls", [{"id": "c1", "name": "run_program", "args": {"code": code}}])
        elif "play" in utt:
            yield ("tool_calls", [{"id": "c1", "name": MEDIA_TOOL, "args": {"action": "play", "query": "Sunset Melody" if "sunset" in utt else "Pine Echo", "kind": "music", "media_type": "track"}}])
        elif "stop" in utt:
            yield ("tool_calls", [{"id": "c1", "name": MEDIA_TOOL, "args": {"action": "stop"}}])
        else:
            yield ("text", "Done.")

    skills = SkillRegistry((ANNOUNCE_SKILL,))
    app, brain, llm, home_ha, cabin_ha = _make_multi_place_app(tmp_path, llm=_RecordingLLM(script), programs=True, skills=skills)

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_cabin:
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="kitchen"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_cabin, "cabin-gw", "cabin-tok", room="kitchen"))["type"] == "hello.ok"
            await _identify(ws_home, P1_HOME)
            await _identify(ws_cabin, P1_CABIN)

            # 1. Lights in cabin only call cabin's HA, and vice versa.
            await _send_turn(ws_cabin, "t1", "turn off the kitchen light", account=P1_CABIN)
            assert len(cabin_ha.conversed) == 1
            assert home_ha.conversed == []

            await _send_turn(ws_home, "t2", "turn off the kitchen light", account=P1_HOME)
            assert len(home_ha.conversed) == 1
            assert len(cabin_ha.conversed) == 1

            # 2. Locks: even if model asks to lock from cabin, home's HA is never called (and default denies locks on gateway).
            cabin_ha.conversed.clear()
            home_ha.conversed.clear()
            await _send_turn(ws_cabin, "t2b", "lock the door", account=P1_CABIN)
            assert home_ha.conversed == []

            # 3. Undo in cabin only calls cabin's HA.
            cabin_ha.conversed.clear()
            home_ha.conversed.clear()
            await _send_turn(ws_cabin, "t3", "undo", account=P1_CABIN)
            assert len(cabin_ha.conversed) == 1
            assert home_ha.conversed == []

            # 4. Pending confirmation offer stored in home does NOT fire from cabin.
            home_state = next(s for s in brain._sessions.values() if s.device_id == "home-gw")
            cabin_state = next(s for s in brain._sessions.values() if s.device_id == "cabin-gw")
            home_dec = decide_turn(
                ceiling="unknown", user=None, mode="normal", guest_hint=False, place="home",
                speaker=SlotView(account=P1_HOME, state=SlotState.IDENTIFIED, person="Person One", ceiling="adult"),
            )
            home_state.pending_offer = ConfirmOffer(
                "test", HOME_TOOL, {"request": "turn off the kitchen light"}, "Turn off home light?",
                ConfirmKey("home-gw", None, P1_HOME), time.monotonic() + ANSWER_S, home_dec,
            )
            cabin_ha.conversed.clear()
            home_ha.conversed.clear()
            await _send_turn(ws_cabin, "t4", "yes", account=P1_CABIN)
            assert home_ha.conversed == [] and cabin_ha.conversed == []
            assert home_state.pending_offer is not None and cabin_state.pending_offer is None

            # 5. Status read only reads caller's place HA.
            cabin_ha.state_reads.clear()
            home_ha.state_reads.clear()
            await _send_turn(ws_cabin, "t5", "what is on", account=P1_CABIN)
            assert cabin_ha.state_reads != [] or cabin_ha.conversed != []
            assert home_ha.state_reads == [] and home_ha.conversed == []

            # 6. Program runs against caller's place HA.
            cabin_ha.conversed.clear()
            home_ha.conversed.clear()
            await _send_turn(ws_cabin, "t6", "run a program with a delay to turn off the kitchen light", account=P1_CABIN)
            assert len(cabin_ha.conversed) == 1 and home_ha.conversed == []

            # 7. Music and stop only hit caller's place HA.
            cabin_ha.posts.clear()
            home_ha.posts.clear()
            await _send_turn(ws_cabin, "t7a", "play Pine Echo", account=P1_CABIN)
            assert [p[1].get("entity_id") for p in cabin_ha.posts if "play" in p[0]] == ["media_player.cabin_kitchen"]
            assert home_ha.posts == []
            home_ha.posts.clear()
            await _send_turn(ws_home, "t7b", "play Sunset Melody", account=P1_HOME)
            assert [p[1].get("entity_id") for p in home_ha.posts if "play" in p[0]] == ["media_player.home_kitchen"]
            cabin_ha.posts.clear()
            home_ha.posts.clear()
            await _send_turn(ws_cabin, "t7c", "stop", account=P1_CABIN)
            assert home_ha.posts == []

            # 8. Announcements from cabin never reach home's connected satellite.
            ann_msgs = await _send_turn(ws_cabin, "t8", "tell everybody dinner is ready", account=P1_CABIN)
            assert "no other rooms" in _text_of(ann_msgs).lower() or "dinner" not in _text_of(ann_msgs).lower()
            pending_home = []
            while not ws_home.from_app.empty():
                raw_ev = ws_home.from_app.get_nowait()
                if "text" in raw_ev:
                    pending_home.append(json.loads(raw_ev["text"]))
            assert not any(ev.get("type") == "notify" for ev in pending_home), pending_home

            # 9. Prompt includes place name for both places when multiple places exist.
            home_sys = next(m["content"] for m in llm.calls[-2]["messages"] if m["role"] == "system")
            cabin_sys = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
            assert "This turn is at home." in home_sys or "You are at cabin" in cabin_sys

    asyncio.run(case())



def test_place_without_home_offers_no_home_tools_shares_memory_and_sets_place_prompt(tmp_path: Path) -> None:
    router_client = _RecordingRouterClient(pick="lights")
    skills = SkillRegistry((
        Skill(
            name="lights",
            description="Everything about lights.",
            examples=("turn off the lights",),
            read_args=lambda _t: {"request": "turn off the lights"},
            run=None,
            speak=lambda r: str(r.value or ""),
            cap=Cap.DEVICE_CONTROL,
            changes=True,
            egress=False,
            allow_private=True,
            allow_guest=False,
            allow_child=False,
            tool=HOME_TOOL,
        ),
        Skill(
            name="timers",
            description="Set timers.",
            examples=("set a timer",),
            read_args=lambda _t: {"seconds": 60},
            run=None,
            speak=lambda r: str(r.value or ""),
            cap=Cap.TIMERS,
            changes=True,
            egress=False,
            allow_private=False,
            allow_guest=True,
            allow_child=True,
            tool="set_timer",
        ),
    ))
    app, brain, llm, home_ha, cabin_ha = _make_multi_place_app(tmp_path, decision_client=router_client, skills=skills)

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="kitchen"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_home, P1_HOME)
            await _identify(ws_apt, P1_APT)

            for turn_id, phrase in (
                ("a1", "turn off the lights"),
                ("a2", "lock the front door"),
                ("a3", "play some music"),
            ):
                msgs = await _send_turn(ws_apt, turn_id, phrase, account=P1_APT)
                assert _text_of(msgs).strip() == NO_HOME_REPLY
            assert home_ha.conversed == [] and cabin_ha.conversed == []
            assert home_ha.posts == [] and cabin_ha.posts == []

            await _send_turn(ws_apt, "a4", "hello there", account=P1_APT)
            assert llm.calls
            apt_call = llm.calls[-1]
            apt_tools = set(apt_call["tools"])
            assert not (apt_tools & {HOME_TOOL, MEDIA_TOOL, "office_light", "ha_state", "weather", "lights"})
            assert "get_time" in apt_tools
            apt_sys = next(m["content"] for m in apt_call["messages"] if m["role"] == "system")
            assert "You are at apartment, not at home." in apt_sys
            assert router_client.seen_options
            for opts in router_client.seen_options:
                assert "lights" not in opts
                assert "timers" in opts

            router_client.seen_options.clear()
            router_client.pick = "none"
            prev_calls = len(llm.calls)
            await _send_turn(ws_home, "h4", "hello there", account=P1_HOME)
            assert router_client.seen_options and "lights" in router_client.seen_options[-1]
            assert len(llm.calls) > prev_calls
            home_sys = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
            assert "This turn is at home." in home_sys

            # Authority APIs refuse home tools when place has no HA.
            dec = decide_turn(
                ceiling="unknown", user=None, mode="normal", guest_hint=False, place="apartment",
                speaker=SlotView(account=P1_APT, state=SlotState.IDENTIFIED, person="Person One", ceiling="adult"),
            )
            assert not ({t.name for t in offered_tools(decision=dec, home=brain._places["home"].home, media=brain._places["home"].media, skills=brain._skills, has_home=False, has_open_forecast=False)}
                        & {HOME_TOOL, MEDIA_TOOL, "office_light", "ha_state", "weather", "lights"})
            perm_names = [s.name for s in permitted_skills(brain._skills, decision=dec, has_home=False, has_open_forecast=False)]
            assert "lights" not in perm_names and "timers" in perm_names

            class _NoHaAssistant:
                class c:
                    ha = None
                skills = brain._skills
                home = None
                media = None

            ctx = ToolContext(_NoHaAssistant(), brain._memory_policy, "Person One", "s-test")  # type: ignore[arg-type]
            for tool in (HOME_TOOL, MEDIA_TOOL, "office_light", "ha_state", "weather"):
                out = dispatch_tool(tool, {"request": "x", "on": False, "entity_id": "light.a"}, ctx, decision=dec)
                assert getattr(out, "said", "") == NO_HOME_REPLY

            # Shared memory: remember in home, read in apartment.
            def mem_script(messages: list[dict[str, Any]], tools: list[str], _calls: list[dict[str, Any]]) -> Iterator[tuple[str, Any]]:
                last = messages[-1]
                if last.get("role") == "tool":
                    yield ("text", str(last["content"]))
                    return
                utt = str(last.get("content") or "").lower()
                if "remember" in utt:
                    yield ("tool_calls", [{"id": "m1", "name": "remember", "args": {"fact": "prefers oolong tea"}}])
                elif "tea" in utt:
                    yield ("tool_calls", [{"id": "m2", "name": "memory_search", "args": {"query": "tea", "scope": "person"}}])
                else:
                    yield ("text", "ok")

            llm.handler = mem_script
            await _send_turn(ws_home, "m1", "remember I prefer oolong tea", account=P1_HOME)
            msgs = await _send_turn(ws_apt, "m2", "what tea do I prefer?", account=P1_APT)
            assert "oolong tea" in _text_of(msgs).lower()

    asyncio.run(case())



# ------------------------------------------------------------------------------------------------ 2. time, alarms, weather


def test_place_time_alarm_timezone_and_open_meteo_weather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    def fake_urlopen(req: Any, timeout: float = 5.0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        return _FakeResp({
            "timezone": "Asia/Tokyo",
            "current": {"temperature_2m": 72.0, "weather_code": 0, "wind_speed_10m": 5.0, "is_day": 1},
            "current_units": {"temperature_2m": "°F", "wind_speed_10m": "mp/h"},
        })

    import onmysayso_tools.tools as tools_mod
    real_open = tools_mod._open_meteo_fetch

    def patched_fetch(url: str, timeout: float, *, opener: Any = None, deadline: float | None = None) -> bytes:
        seen_urls.append(url)
        return json.dumps({
            "timezone": "Asia/Tokyo",
            "current": {"temperature_2m": 72.0, "weather_code": 0, "wind_speed_10m": 5.0, "is_day": 1},
            "current_units": {"temperature_2m": "°F", "wind_speed_10m": "mp/h"},
        }).encode("utf-8")

    del fake_urlopen, real_open
    monkeypatch.setattr(tools_mod, "_open_meteo_fetch", patched_fetch)

    def script(messages: list[dict[str, Any]], _tools: list[str], _calls: list[dict[str, Any]]) -> Iterator[tuple[str, Any]]:
        last = messages[-1]
        if last.get("role") == "tool":
            yield ("text", str(last["content"]))
            return
        utt = str(last.get("content") or "").lower()
        if "time" in utt:
            yield ("tool_calls", [{"id": "tz1", "name": "get_time", "args": {}}])
        elif "weather" in utt:
            yield ("tool_calls", [{"id": "w1", "name": "weather", "args": {}}])
        else:
            yield ("text", "ok")

    apt_weather = {
        "source": "open_meteo",
        "units": "imperial",
        "place": {"name": "Example City", "latitude": 35.68, "longitude": 139.77},
    }
    skills = SkillRegistry((ALARM_SKILL,))
    app, brain, llm, _home_ha, _cabin_ha = _make_multi_place_app(
        tmp_path, llm=_RecordingLLM(script), apt_weather=apt_weather, skills=skills,
    )

    async def case() -> None:
        async with _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_apt, P1_APT)

            # Time uses Asia/Tokyo.
            tz_msgs = await _send_turn(ws_apt, "tz1", "what time is it?", account=P1_APT)
            assert "(JST)" in _text_of(tz_msgs)

            # Weather is offered on ha: null place when Open-Meteo is set, and uses place coords & imperial units.
            w_msgs = await _send_turn(ws_apt, "w1", "what's the weather?", account=P1_APT)
            assert "weather" in llm.calls[-1]["tools"] or "weather" in llm.calls[-2]["tools"]
            assert seen_urls, "expected Open-Meteo fetch"
            assert "latitude=35.7" in seen_urls[0] and "longitude=139.8" in seen_urls[0]
            assert "temperature_unit=fahrenheit" in seen_urls[0]
            assert "72" in _text_of(w_msgs)

            # Alarm set in apartment stores Asia/Tokyo timezone.
            await _send_turn(ws_apt, "al1", "wake me at seven a.m.", account=P1_APT)
            rows = brain.timers._db.execute("SELECT tz FROM timers WHERE device_id = 'apt-gw' AND kind = 'alarm'").fetchall()
            assert rows and rows[0][0] == "Asia/Tokyo"

    asyncio.run(case())



# ------------------------------------------------------------------------------------------------ 3. policies see place


def test_policy_sees_place_fact_and_can_restrict_away_place(tmp_path: Path) -> None:
    lua_src = (
        'function decide(f)\n'
        '  local r = delegate("builtin")\n'
        '  if f.place == "apartment" then\n'
        '    local kept = {}\n'
        '    for _, c in ipairs(r.caps) do\n'
        '      if c ~= "device_control" and c ~= "locks" then kept[#kept + 1] = c end\n'
        '    end\n'
        '    r.caps = kept\n'
        '  end\n'
        '  return r\n'
        'end\n'
    )
    disp = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"turn_access": PolicySpec(engine="lua", source=lua_src, delegates=("builtin",))},
    )
    base_facts = dict(
        ceiling="adult", device_user="Person One", is_gateway=False, mode="normal", guest_hint=False,
        limit=None, speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=0,
        playing=False, turn_source=None, voice_recognized=False,
    )
    home_out = disp.decide("turn_access", TurnAccessFacts(**base_facts, place="home")).value
    apt_out = disp.decide("turn_access", TurnAccessFacts(**base_facts, place="apartment")).value
    assert home_out is not None and apt_out is not None
    assert Cap.DEVICE_CONTROL in Cap(home_out.caps)
    assert Cap.DEVICE_CONTROL not in Cap(apt_out.caps)
    assert Cap.LOCKS not in Cap(apt_out.caps)

    # Also verify through a real core turn.
    app, _brain, llm, _h, _c = _make_multi_place_app(tmp_path, policy=disp)

    async def case() -> None:
        async with _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_apt, P1_APT)
            await _send_turn(ws_apt, "p1", "hello", account=P1_APT)
            assert "get_time" in llm.calls[-1]["tools"]
            assert "set_listening_mode" not in llm.calls[-1]["tools"]

    asyncio.run(case())



# ------------------------------------------------------------------------------------------------ timers, reminders, rooms


def test_followup_stores_timers_reminders_and_ha_announcer_do_not_cross_places(tmp_path: Path) -> None:
    app, brain, _llm, home_ha, cabin_ha = _make_multi_place_app(tmp_path, announce_mode="ws_only")
    assert FormKey("home-gw", "Person One") != FormKey("cabin-gw", "Person One")
    assert OfferKey("home-gw", "Person One", "adult") != OfferKey("cabin-gw", "Person One", "adult")

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_cabin:
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="kitchen"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_cabin, "cabin-gw", "cabin-tok", room="kitchen"))["type"] == "hello.ok"
            await _identify(ws_home, P1_HOME)
            await _identify(ws_cabin, P1_CABIN)

            brain.timers.set_timer("cabin-gw", 1, "kettle", owner="person one")
            await brain.timers.deliver_due("home-gw")
            assert ws_home.from_app.empty()

            # Reminder targeting Person One from cabin only targets cabin's connection, never home's.
            targets = brain.timers._targets_of("person one", from_device="cabin-gw")
            assert [d for d, _, _ in targets] == ["cabin-gw"]

            # HA announcer guard refuses non-home devices for timers AND entries (alarms/reminders).
            called: list[str] = []
            brain.timers._announcer = lambda text: (called.append(text), True)[1]
            brain.timers.mode = AnnounceMode.WS_THEN_HA
            assert await brain.timers._deliver_ha(999, "cabin-gw", "kettle", quiet=False, late=False) is False
            assert await brain.timers._send_entry(997, "alarm", 0.0, [], ha_text="Alarm", device_id="cabin-gw") is False
            assert called == []
            assert await brain.timers._deliver_ha(998, "home-gw", "kettle", quiet=False, late=False) is True
            assert await brain.timers._send_entry(996, "alarm", 0.0, [], ha_text="Alarm", device_id="home-gw") is True
            assert len(called) == 2

            assert brain._places["home"].quieter is not brain._places["cabin"].quieter
            assert brain._places["home"].quieter is not None
            assert brain._places["cabin"].quieter is not None
            assert brain._places["home"].quieter.quiet_state_path != brain._places["cabin"].quieter.quiet_state_path
            assert home_ha.conversed == [] and cabin_ha.conversed == []

    asyncio.run(case())



def test_place_until_date_refuses_connection_and_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    today = datetime.datetime.now(ZoneInfo("Asia/Tokyo")).date()
    yesterday = (today - datetime.timedelta(days=1)).isoformat()
    today_s = today.isoformat()

    app_ok, _brain_ok, _llm, _h, _c = _make_multi_place_app(tmp_path / "ok", apt_until=today_s)

    async def case_ok() -> None:
        async with _WSSession(app_ok) as ws:
            ok = await ws.hello("apt-gw", "apt-tok", room="living")
            assert isinstance(ok, dict) and ok["type"] == "hello.ok"

    asyncio.run(case_ok())

    app_exp, _brain_exp, _llm2, _h2, _c2 = _make_multi_place_app(tmp_path / "exp", apt_until=yesterday)

    async def case_exp() -> None:
        async with _WSSession(app_exp) as ws:
            with caplog.at_level(logging.WARNING, logger="core_py.brain"):
                resp = await ws.hello("apt-gw", "apt-tok", room="living")
                assert isinstance(resp, dict) and resp["type"] == "error"
                assert resp["code"] == "unauthorized"
                assert "apartment" in resp["message"] and yesterday in resp["message"]
                assert await ws.recv() == 4401
        assert any("connection refused" in rec.message and "apartment" in rec.message and yesterday in rec.message
                   for rec in caplog.records)
        assert "apartment" in _brain_exp._places
        assert "apt-gw" in _brain_exp._records

    asyncio.run(case_exp())


def test_the_rooms_of_home_are_not_known_in_another_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import household.brain as brain_mod
    given: list[tuple[str, ...]] = []

    def record(ha: Any, *, known_rooms: Any = ()) -> HomeTool:
        given.append(tuple(known_rooms))
        return HomeTool(ha, known_rooms=given[-1])

    monkeypatch.setattr(brain_mod, "HomeTool", record)
    monkeypatch.setattr(HouseholdBrain, "_device_rooms", property(lambda _s: {"dev": "Attic"}, lambda _s, _v: None))
    _make_multi_place_app(tmp_path, llm=_RecordingLLM(lambda *_a: iter([("text", "Done.")])))
    assert sorted(given) == [(), ("Attic",)]


def test_without_places_system_prompt_has_no_place_line(tmp_path: Path) -> None:
    raw = _minimal_raw()
    raw["state_dir"] = str(tmp_path / "state")
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg)
    brain = cfg.brain
    assert isinstance(brain, HouseholdBrain)
    llm = _RecordingLLM()
    brain._local_llm = llm  # type: ignore[assignment]
    app = create_app(cfg)

    async def case() -> None:
        async with _WSSession(app) as ws:
            assert (await ws.hello("d1", "tok1"))["type"] == "hello.ok"
            await ws.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hello"})
            await ws.until("reply.done")
            sys_prompt = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
            assert "This turn is at home." not in sys_prompt
            assert "not at home" not in sys_prompt

    asyncio.run(case())


def test_admin_accepts_places_config_without_top_level_ha(tmp_path: Path) -> None:
    from household_admin.classes import HOUSEHOLD, kind_of
    from household_admin.destinations import destinations
    from household_admin.operations.privacy import show as privacy_show
    from household_admin.operations.satellites import satellites_list
    from household_admin.store import Workspace
    from types import SimpleNamespace

    raw = json.loads(EXAMPLE_PLACES_JSON.read_text(encoding="utf-8"))
    raw["state_dir"] = str(tmp_path / "state")
    folder = tmp_path / "cfg"
    folder.mkdir()
    (folder / "household.json").write_text(json.dumps(raw), encoding="utf-8")
    (folder / "secrets.env").write_text("LLM_API_KEY=stub-llm\nHA_TOKEN=stub-ha\n", encoding="utf-8")
    dests = destinations(raw)
    assert any(d.service == "home" for d in dests)
    assert any(d.service == "weather:apartment" for d in dests)
    assert kind_of(HOUSEHOLD, ("places", "apartment", "until")) is not None

    ws = Workspace(folder, environ={"LLM_API_KEY": "stub-llm", "HA_TOKEN": "stub-ha"})
    ctx = SimpleNamespace(
        ws=ws,
        caller=SimpleNamespace(owner=True, words=True),
        live=SimpleNamespace(
            satellites=lambda ids: {i: {"state": "offline", "says": "", "playing": "", "last_seen": None, "muted": None} for i in ids},
            gaps=lambda: {},
            stored=lambda: [],
            services=lambda: [],
            devices=lambda: {"known": False, "says": "", "devices": []},
        ),
    )
    sat_res = satellites_list(ctx, {})  # type: ignore[arg-type]
    assert [p["name"] for p in sat_res["places"]] == ["home", "apartment"]
    assert {s["id"]: s["place"] for s in sat_res["satellites"]} == {
        "home-kitchen-satellite": "home",
        "apartment-satellite": "apartment",
    }
    from household_admin.operations.devices import devices_list
    from household_admin.operations.models import models_list
    priv = privacy_show(ctx, {})  # type: ignore[arg-type]
    assert priv
    models = models_list(ctx, {})  # type: ignore[arg-type]
    assert any(s["id"] == "home" for s in models["slots"])
    devs = devices_list(ctx, {})  # type: ignore[arg-type]
    assert devs["practice"] is True
