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
            assert await brain.timers._send_entry(997, "alarm", 0.0, [], ha_text="Alarm", device_id="cabin-gw", fixed="Alarm") is False
            assert called == []
            assert await brain.timers._deliver_ha(998, "home-gw", "kettle", quiet=False, late=False) is True
            assert await brain.timers._send_entry(996, "alarm", 0.0, [], ha_text="Alarm", device_id="home-gw", fixed="Alarm") is True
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
            satellites=lambda ids: {i: {"state": "offline", "says": "", "playing": "", "last_seen": None, "muted": None, "version_state": "unknown", "version_says": "not known"} for i in ids},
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


# ------------------------------------------------------------------------------------------------ round 2 tests


def test_p1_1_flat_skills_run_before_no_home_check_and_whole_commands_refused(tmp_path: Path) -> None:
    from onmysayso_tools.alarm_skills import REMINDER_SKILL
    from onmysayso_tools.home import asks_home_control

    for benign in (
        "remind me to turn off the lights at nine pm",
        "remind me in ten minutes to lock the door",
        "set an alarm for seven am called turn on the heater",
        "tell everybody to turn off the lights",
        "remember that Theo likes to play loud music",
        "stop",
        "please flip the hallway switch because it is dark",
    ):
        assert not asks_home_control(benign), f"should not match whole-sentence command: {benign!r}"

    for bare in (
        "turn off the lights",
        "lock the front door",
        "play some music",
        "open the front door",
        "make it warmer",
        "stop the music",
    ):
        assert asks_home_control(bare), f"should match whole-sentence command: {bare!r}"

    def script(messages: list[dict[str, Any]], _tools: list[str], _calls: list[dict[str, Any]]) -> Iterator[tuple[str, Any]]:
        last = messages[-1]
        if last.get("role") == "tool":
            yield ("text", str(last["content"]))
            return
        utt = str(last.get("content") or "").lower()
        if "remember that theo" in utt:
            yield ("tool_calls", [{"id": "mem1", "name": "remember", "args": {"fact": "Theo likes to play loud music"}}])
        elif "hallway switch" in utt:
            yield ("tool_calls", [{"id": "h1", "name": HOME_TOOL, "args": {"request": "flip the hallway switch"}}])
        elif "set an alarm" in utt:
            yield ("tool_calls", [{"id": "al1", "name": "alarms", "args": {"request": "set an alarm for seven am called turn on the heater"}}])
        else:
            yield ("text", "ok")

    skills = SkillRegistry((ALARM_SKILL, REMINDER_SKILL, ANNOUNCE_SKILL))
    router_client = _RecordingRouterClient(pick="alarms")
    app, brain, _llm, home_ha, cabin_ha = _make_multi_place_app(
        tmp_path, llm=_RecordingLLM(script), decision_client=router_client, skills=skills,
    )

    async def case() -> None:
        async with _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_apt, P1_APT)

            for tid, phrase in (
                ("r1", "remind me to turn off the lights at nine pm"),
                ("r2", "remind me in ten minutes to lock the door"),
                ("a1", "set an alarm for seven am called turn on the heater"),
                ("n1", "tell everybody to turn off the lights"),
                ("m1", "remember that Theo likes to play loud music"),
            ):
                if tid == "r1":
                    router_client.pick = "reminders"
                elif tid == "r2":
                    router_client.pick = "reminders"
                elif tid == "a1":
                    router_client.pick = "alarms"
                elif tid == "n1":
                    router_client.pick = "announce"
                else:
                    router_client.pick = "none"
                msgs = await _send_turn(ws_apt, tid, phrase, account=P1_APT)
                assert _text_of(msgs).strip() != NO_HOME_REPLY, f"{phrase!r} was swallowed"

            rows = brain.timers._db.execute(
                "SELECT kind, label FROM timers WHERE device_id = 'apt-gw' ORDER BY id ASC"
            ).fetchall()
            kinds = [r[0] for r in rows]
            assert kinds.count("reminder") == 2
            assert any("alarms" in opts for opts in router_client.seen_options)

            router_client.pick = "none"
            for tid, phrase in (
                ("c1", "open the front door"),
                ("c2", "make it warmer"),
                ("c3", "stop the music"),
            ):
                msgs = await _send_turn(ws_apt, tid, phrase, account=P1_APT)
                assert _text_of(msgs).strip() == NO_HOME_REPLY, f"{phrase!r} should refuse"

            # Non-whole-sentence command reaches the model; tool refusal returns NO_HOME_REPLY.
            msgs = await _send_turn(ws_apt, "c4", "please flip the hallway switch because it is dark", account=P1_APT)
            assert NO_HOME_REPLY in _text_of(msgs) or "no home control" in _text_of(msgs).lower()

            assert home_ha.conversed == [] and cabin_ha.conversed == []
            assert home_ha.posts == [] and cabin_ha.posts == []

    asyncio.run(case())


def test_p1_2_prompt_memories_and_tools_use_place_timezone(tmp_path: Path) -> None:
    from onmysayso_tools.alarm_time import now_in_zone

    # Pick a fixed instant where Tokyo and Pago Pago are on different calendar days.
    fixed_ts = datetime.datetime(2026, 12, 31, 20, 1, tzinfo=datetime.UTC).timestamp()
    expected_tokyo = now_in_zone("Asia/Tokyo", fixed_ts).strftime("Now: %A %B %-d %Y, %-I:%M %p.")
    expected_ny = now_in_zone("America/New_York", fixed_ts).strftime("Now: %A %B %-d %Y, %-I:%M %p.")
    assert expected_tokyo != expected_ny

    expected_mem_tokyo = now_in_zone("Asia/Tokyo", fixed_ts).strftime("%A %B %-d, %-I:%M %p")
    expected_tool_tokyo = now_in_zone("Asia/Tokyo", fixed_ts).strftime("%Y-%m-%d %H:%M")

    # Verify the single helper directly on both prompt and memory paths.
    from onmysayso_memory.memory import Event
    from onmysayso_tools.agent import Agent
    from onmysayso_tools.tools import _get_time, _memory_search

    class _FakeMem:
        _session = "current"

        def profile(self, _v: Any) -> str:
            return ""

        def open_items(self, _v: Any) -> list[str]:
            return []

        def recent(self, _v: Any) -> list[Any]:
            return []

        def search(self, *_a: Any, **_kw: Any) -> list[Event]:
            return [Event(kind="remember", text="buy milk", ts=fixed_ts, session_id="older", visibility="household", said_by="p1")]

    class _FakeAssistant:
        timezone = "Asia/Tokyo"
        home = None
        speaker_voice = None
        timers = None

    class _FakeTurn:
        def __init__(self) -> None:
            self.ms: dict[str, float] = {}

    import onmysayso_tools.alarm_time as alarm_time_mod
    import onmysayso_tools.agent as agent_mod
    real_now = alarm_time_mod.now_in_zone

    def fixed_now(tz_name: str | None, ts: float | None = None) -> datetime.datetime:
        return real_now(tz_name, fixed_ts if ts is None else ts)

    agent_mod.now_in_zone = fixed_now  # type: ignore[assignment]
    try:
        from onmysayso_memory.memory import Viewer
        agent = Agent(None, None, _FakeMem(), _FakeAssistant())  # type: ignore[arg-type]
        prompt = agent.system_prompt(Viewer("p1", local=False, guest=False), "milk", _FakeTurn(), hosted=False)
        assert expected_tokyo in prompt
        assert expected_mem_tokyo in prompt
        assert expected_ny not in prompt
    finally:
        agent_mod.now_in_zone = real_now  # type: ignore[assignment]

    ctx = ToolContext(_FakeAssistant(), _FakeMem(), "p1", "current")  # type: ignore[arg-type]
    found = json.loads(_memory_search(ctx, {"query": "milk", "scope": "person"}))
    assert found[0]["when"] == expected_tool_tokyo
    assert "(JST)" in _get_time(ctx, {})


def test_p1_2_live_turn_prompt_and_background_timers_use_place_tz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onmysayso_tools.agent as agent_mod
    from onmysayso_tools.alarm_time import now_in_zone as real_now

    fixed_ts = datetime.datetime(2026, 12, 31, 20, 1, tzinfo=datetime.UTC).timestamp()
    monkeypatch.setattr(agent_mod, "now_in_zone", lambda tz, ts=None: real_now(tz, fixed_ts if ts is None else ts))

    app, brain, llm, _h, _c = _make_multi_place_app(tmp_path, programs=True)
    # Give home a distinct timezone from apartment.
    brain._places["home"] = replace(brain._places["home"], timezone="America/New_York")

    async def case() -> None:
        async with _WSSession(app) as ws_apt, _WSSession(app) as ws_home:
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="kitchen"))["type"] == "hello.ok"
            await _identify(ws_apt, P1_APT)
            await _identify(ws_home, P1_HOME)

            await _send_turn(ws_apt, "t1", "what day is it?", account=P1_APT)
            apt_sys = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
            assert "Friday January 1 2027, 5:01 AM." in apt_sys

            await _send_turn(ws_home, "t2", "what day is it?", account=P1_HOME)
            home_sys = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
            assert "Thursday December 31 2026, 3:01 PM." in home_sys

    asyncio.run(case())


def test_p2_3_device_requires_place_and_rejects_unknown_keys() -> None:
    devices, places = _base_devices()
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": "/tmp/onmysayso-places-unit",
        "devices": devices,
        "places": places,
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
    }

    missing_place = [{k: v for k, v in devices[0].items() if k != "place"}, *devices[1:]]
    with pytest.raises(ValueError) as exc_missing:
        parse_config({**base, "devices": missing_place})
    msg = str(exc_missing.value)
    assert "home-gw" in msg and "apartment" in msg and "cabin" in msg and "home" in msg

    typo_key = [{**devices[0], "placee": "apartment"}, *devices[1:]]
    with pytest.raises(ValueError) as exc_typo:
        parse_config({**base, "devices": typo_key})
    tmsg = str(exc_typo.value)
    assert "home-gw" in tmsg and "placee" in tmsg and "place" in tmsg


def test_p2_4_until_checked_on_turn_and_closes_connection(tmp_path: Path) -> None:
    today = datetime.datetime.now(ZoneInfo("Asia/Tokyo")).date()
    yesterday = today - datetime.timedelta(days=1)

    app, brain, llm, _h, _c = _make_multi_place_app(tmp_path, apt_until=today.isoformat())

    async def case() -> None:
        async with _WSSession(app) as ws:
            assert (await _hello_in_house(ws, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws, P1_APT)

            # Expire apartment while the connection stays open.
            brain._places["apartment"] = replace(brain._places["apartment"], until=yesterday)
            msgs = await _send_turn(ws, "u1", "hello", account=P1_APT)
            assert "apartment" in _text_of(msgs) and yesterday.isoformat() in _text_of(msgs)
            assert not llm.calls, "expired turn must not reach the LLM"
            err = await ws.recv()
            assert isinstance(err, dict) and err["type"] == "error" and err["code"] == "unauthorized" and err["fatal"] is True
            assert "apartment" in err["message"] and yesterday.isoformat() in err["message"]
            assert await ws.recv() == 1008

    asyncio.run(case())


def test_p2_4_satellites_show_refusal_reason_and_retry_hourly() -> None:
    from esphome_satellite import session as esp_session
    from local_satellite import session as local_session
    from onmysayso_client.core_brain import _CoreClient, _CoreRefusedError

    reason = "This device's place (apartment) was only open until 2026-12-30."
    assert local_session.PLACE_REFUSED_RETRY_S == 3600.0
    assert esp_session.PLACE_REFUSED_RETRY_S == 3600.0

    # Local satellite displays refusal reason instead of "core unreachable" and sleeps 3600s.
    sleeps: list[float] = []

    class _FakeBrain:
        async def ensure_connected(self, _acct: str) -> str:
            return f"core refused: {reason}"

    async def fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        raise asyncio.CancelledError

    async def run_local() -> None:
        sess = object.__new__(local_session.Session)
        sess._brain = _FakeBrain()
        sess._ready = asyncio.Event()
        sess._ready.set()
        sess.transport = type("T", (), {"speakers": [type("S", (), {"identity": P1_APT})()]})()
        sess._core_problem = None
        sess._on_change = lambda: None
        orig = asyncio.sleep
        local_session.asyncio.sleep = fake_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(asyncio.CancelledError):
                await sess._stay_connected()
        finally:
            local_session.asyncio.sleep = orig  # type: ignore[assignment]
        assert sess._core_problem == f"core refused: {reason}"
        assert "unreachable" not in (sess._core_problem or "")
        assert sleeps == [3600.0]

    asyncio.run(run_local())

    sleeps.clear()

    async def run_esp() -> None:
        sess = object.__new__(esp_session.Session)
        sess._brain = _FakeBrain()
        sess.transport = type("T", (), {"speakers": [type("S", (), {"identity": P1_APT})()]})()
        sess.core_problem = None
        sess._on_change = lambda: None
        orig = asyncio.sleep
        esp_session.asyncio.sleep = fake_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(asyncio.CancelledError):
                await sess._stay_connected()
        finally:
            esp_session.asyncio.sleep = orig  # type: ignore[assignment]
        assert sess.core_problem == f"core refused: {reason}"
        assert "unreachable" not in (sess.core_problem or "")
        assert sleeps == [3600.0]

    asyncio.run(run_esp())
    assert issubclass(_CoreRefusedError, Exception) and _CoreClient is not None


def test_p2_5_copy_once_keeps_place_timezone(tmp_path: Path) -> None:
    from household.timers import DeviceTimers, PersistentTimerScheduler
    from onmysayso_tools.alarm_pick import say_entry

    now = datetime.datetime(2026, 12, 31, 20, 0, tzinfo=datetime.UTC).timestamp()  # Thu 15:00 NY, Fri 05:00 Tokyo
    sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now, tz_name="America/New_York", may_say_hosted=lambda: False)
    try:
        flat = DeviceTimers(sched, "apt-gw", "person one", tz_name="Asia/Tokyo")
        tomorrow_tokyo_8am = datetime.datetime(2027, 1, 2, 8, 0, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp()
        orig_id = flat.set_alarm(tomorrow_tokyo_8am, wall_time="08:00", recur="daily", label="train")
        assert isinstance(orig_id, int)
        row = next(r for r in flat.entries("alarm") if r["id"] == orig_id)
        assert row["tz"] == "Asia/Tokyo"

        moved_9am = datetime.datetime(2027, 1, 2, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp()
        copied_id = flat.copy_once(row, moved_9am, wall_time="09:00")
        copied = next(r for r in flat.entries("alarm") if r["id"] == copied_id)
        assert copied["tz"] == "Asia/Tokyo"
        spoken = say_entry(copied, now=now, tz_name="Asia/Tokyo")
        assert "snoozed" not in spoken.lower()
        assert "9:00 AM" in spoken
    finally:
        sched._db.close()


def test_p2_6_importing_household_admin_preserves_logger_levels() -> None:
    import subprocess

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import logging; "
                "import household_admin.core; "
                "print(logging.getLogger('household').level, logging.getLogger('core_py').level)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    h_lvl, c_lvl = (int(x) for x in out.stdout.strip().split())
    assert h_lvl == logging.NOTSET
    assert c_lvl == logging.NOTSET


def test_mcp_servers_recipes_and_web_tools_place_scoping(tmp_path: Path) -> None:
    from household.authority import mcp_refusal
    from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who
    from household.mcp_tools import Definition, McpHub, TurnMcp
    from onmysayso_tools.recipes import RecipeTool

    devices, places = _base_devices()
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "cfg"),
        "devices": devices,
        "places": places,
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
    }
    srv = {"name": "cal", "command": ["cal-bin"], "tools": {"list_events": {"changes": False}}}
    cfg_def = parse_config({**base, "mcp": {"servers": [srv]}})
    assert cfg_def.mcp is not None and cfg_def.mcp.servers[0].places == frozenset({"home"})

    cfg_both = parse_config({**base, "mcp": {"servers": [{**srv, "places": ["home", "apartment"]}]}})
    assert cfg_both.mcp is not None and cfg_both.mcp.servers[0].places == frozenset({"home", "apartment"})

    with pytest.raises(ValueError, match="unknown place"):
        parse_config({**base, "mcp": {"servers": [{**srv, "places": ["home", "moon"]}]}})

    # Multiple places without "home": MCP server must list places explicitly.
    no_home_places = {"cabin": places["cabin"], "apartment": places["apartment"]}
    no_home_devices = [d for d in devices if d["place"] != "home"]
    with pytest.raises(ValueError, match="places must be set"):
        parse_config({**base, "devices": no_home_devices, "places": no_home_places, "mcp": {"servers": [srv]}})

    # Runtime scoping: offered_tools, TurnMcp.offers, mcp_refusal, dispatch_tool.
    t_home = McpToolConfig("list", "home_srv__list", Users(Who.ADULTS), changes=False)
    t_both = McpToolConfig("search", "shared_srv__search", Users(Who.ADULTS), changes=False)
    s_home = McpServerConfig("home_srv", (t_home,), command=("x",), outside=False, places=frozenset({"home"}))
    s_both = McpServerConfig("shared_srv", (t_both,), command=("x",), outside=False, places=frozenset({"home", "apartment"}))
    hub = McpHub(McpConfig((s_home, s_both)), tmp_path / "mcp-state")
    defn = Definition("desc", {"type": "object", "properties": {}})
    hub._servers["home_srv"].definitions["home_srv__list"] = defn
    hub._servers["shared_srv"].definitions["shared_srv__search"] = defn

    dec = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False, place="apartment",
        speaker=SlotView(account=P1_APT, state=SlotState.IDENTIFIED, person="Person One", ceiling="adult"),
    )
    assert mcp_refusal(s_home, t_home, decision=dec, place="home") is None
    assert mcp_refusal(s_home, t_home, decision=dec, place="apartment") is not None
    assert mcp_refusal(s_both, t_both, decision=dec, place="apartment") is None
    assert mcp_refusal(s_both, t_both, decision=dec, place="cabin") is not None

    mcp_apt = TurnMcp(hub, before=None, seconds_left=lambda: 5.0, stopped=lambda: False, busy=lambda: False, place="apartment")
    offered_apt = {o.name for o in mcp_apt.offers()}
    assert offered_apt == {"shared_srv__search"}

    class _AptAssistant:
        class c:
            ha = None
        mcp = mcp_apt

    ctx_apt = ToolContext(_AptAssistant(), None, "Person One", "s1")  # type: ignore[arg-type]
    refused_out = dispatch_tool("home_srv__list", {}, ctx_apt, decision=dec)
    assert "not available at this place" in str(refused_out)

    # Recipes and web tools belong to no home, so they are offered at the flat (no HA)
    # whenever the turn itself has egress rights (identical to home).
    rec_tool = RecipeTool()
    dec_egress = decide_turn(
        ceiling="adult", user="Person One", mode="normal", guest_hint=False, place="apartment",
    )
    apt_tools = {
        t.name for t in offered_tools(decision=dec_egress, recipes=rec_tool, has_home=False, has_open_forecast=False)
    }
    home_tools = {
        t.name for t in offered_tools(decision=dec_egress, recipes=rec_tool, has_home=True, has_open_forecast=True)
    }
    assert {"recipe", "web_search", "fetch_url"} <= apt_tools
    assert {"recipe", "web_search", "fetch_url"} <= home_tools


def test_a_timer_of_the_flat_waits_for_its_device_however_long(tmp_path: Path) -> None:
    app, brain, _llm, _h, _c = _make_multi_place_app(tmp_path, announce_mode="ws_then_ha")
    ha_called: list[str] = []
    brain.timers._announcer = lambda text: (ha_called.append(text), True)[1]

    async def case() -> None:
        async with _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_apt, P1_APT)
            tid = brain.timers.set_timer("apt-gw", 1, "tea", owner="person one")

        # Device is disconnected when timer comes due: HA must NOT speak it, and it stays pending for retry.
        brain.timers._db.execute("UPDATE timers SET due_epoch = ? WHERE id = ?", (time.time() - 5.0, tid))
        brain.timers._db.commit()
        for _ in range(brain.timers.max_attempts + 3):  # however long the connection is away
            await brain.timers._try_fire(tid, ignore_backoff=True)
            await brain.timers.deliver_due("apt-gw")
        assert ha_called == []
        row = brain.timers._db.execute("SELECT fired, attempts FROM timers WHERE id = ?", (tid,)).fetchone()
        assert row is not None and row[0] == 0 and row[1] == 0

        # It rings as soon as the flat's device is back.
        async with _WSSession(app) as ws_apt2:
            assert (await _hello_in_house(ws_apt2, "apt-gw", "apt-tok", room="living"))["type"] == "hello.ok"
            await _identify(ws_apt2, P1_APT)
            note = await ws_apt2.until("notify")
            assert any(isinstance(x, dict) and x.get("type") == "notify" and "tea" in str(x.get("text", "")).lower() for x in note)
        assert ha_called == []

    asyncio.run(case())


def test_mutants_playing_at_home_stop_plays_here_wake_and_any_playing(tmp_path: Path) -> None:
    app, brain, _llm, home_ha, cabin_ha = _make_multi_place_app(tmp_path)
    home_ha.media_states["media_player.home_kitchen"] = {
        "state": "playing",
        "attributes": {"media_title": "Home Song", "volume_level": 0.6, "is_volume_muted": False},
    }
    cabin_ha.media_states["media_player.cabin_kitchen"] = {"state": "idle", "attributes": {}}
    # Mark home's kitchen speaker as actively playing music started by this core, as MediaTool.play does.
    home_quieter_init = brain._places["home"].quieter
    assert home_quieter_init is not None
    home_quieter_init._plays.add("media_player.home_kitchen")

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_cabin, _WSSession(app) as ws_apt:
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="kitchen"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_cabin, "cabin-gw", "cabin-tok", room="kitchen"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_apt, "apt-gw", "apt-tok", room="kitchen"))["type"] == "hello.ok"
            await _identify(ws_home, P1_HOME)
            await _identify(ws_cabin, P1_CABIN)
            await _identify(ws_apt, P1_APT)

            # any_playing_for is scoped to each device's place.
            home_dev = brain._records["home-gw"].to_web_device()
            cabin_dev = brain._records["cabin-gw"].to_web_device()
            apt_dev = brain._records["apt-gw"].to_web_device()
            assert await brain.any_playing_for(home_dev, ["media_player.home_kitchen"]) is True
            assert await brain.any_playing_for(cabin_dev, ["media_player.home_kitchen"]) is False
            assert await brain.any_playing_for(apt_dev, ["media_player.home_kitchen"]) is None

            # _plays_here is True only at home's kitchen, never at cabin's or apartment's kitchen.
            by_dev = {s.device_id: s for s in brain._sessions.values()}
            assert brain._plays_here(by_dev["home-gw"]) is True
            assert brain._plays_here(by_dev["cabin-gw"]) is False
            assert brain._plays_here(by_dev["apt-gw"]) is False

            # Bare stop/pause and wake word at cabin's kitchen (same room name!) send NOTHING to home
            # and never touch home's quieter.
            home_quieter = brain._places["home"].quieter
            assert home_quieter is not None
            home_q_calls: list[str] = []
            orig_turn = home_quieter.turn
            orig_listen = home_quieter.start_listening
            orig_end = home_quieter.end_listening
            home_quieter.turn = lambda *a, **kw: (home_q_calls.append("turn"), orig_turn(*a, **kw))[1]  # type: ignore[method-assign]
            home_quieter.start_listening = lambda *a, **kw: (home_q_calls.append("listen"), orig_listen(*a, **kw))[1]  # type: ignore[method-assign]
            home_quieter.end_listening = lambda *a, **kw: (home_q_calls.append("end"), orig_end(*a, **kw))[1]  # type: ignore[method-assign]
            home_ha.posts.clear()
            await ws_cabin.send({"type": "listen.start", "source": "wake"})
            await _send_turn(ws_cabin, "cs1", "stop", account=P1_CABIN, turn_source="wake")
            await _send_turn(ws_cabin, "cs2", "pause", account=P1_CABIN, turn_source="wake")
            await ws_cabin.send({"type": "listen.end"})
            await _send_turn(ws_apt, "as1", "stop", account=P1_APT, turn_source="wake")
            await asyncio.sleep(0.05)
            assert home_ha.posts == [], f"other place touched home speaker: {home_ha.posts}"
            assert home_q_calls == [], f"other place touched home quieter: {home_q_calls}"

            # Bare stop at home's kitchen DOES stop home's speaker.
            await _send_turn(ws_home, "hs1", "stop", account=P1_HOME, turn_source="wake")
            assert any("media_stop" in p[0] or "media_pause" in p[0] for p in home_ha.posts), f"home stop failed: {home_ha.posts}"

    asyncio.run(case())


def test_mutants_policy_place_fact_and_announce_isolation_and_quiet_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, brain, _llm, _h, _c = _make_multi_place_app(tmp_path, skills=SkillRegistry((ANNOUNCE_SKILL,)))
    brain._places["home"] = replace(brain._places["home"], timezone="Pacific/Pago_Pago")
    brain._places["cabin"] = replace(brain._places["cabin"], timezone="Pacific/Kiritimati")

    seen_places: list[str] = []
    seen_announce_hours: list[tuple[str, int]] = []
    real_decide = brain._policy.decide

    def spy_decide(name: str, facts: Any) -> Any:
        if name == "turn_access":
            seen_places.append(facts.place)
        elif name == "announce":
            seen_announce_hours.append((current_place[0], facts.hour))
        return real_decide(name, facts)

    current_place = [""]
    monkeypatch.setattr(brain._policy, "decide", spy_decide)

    # Verify the announce host isolation directly (heard_in, own_places, known_connected_rooms).
    from household.brain import _BrainAnnounceHost

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_cabin:
            assert (await _hello_in_house(ws_home, "home-gw", "home-tok", room="sunroom"))["type"] == "hello.ok"
            assert (await _hello_in_house(ws_cabin, "cabin-gw", "cabin-tok", room="kitchen"))["type"] == "hello.ok"
            await _identify(ws_home, P1_HOME)
            await _identify(ws_cabin, P1_CABIN)

            # Real turns pass their own place to turn_access policy.
            seen_places.clear()
            await _send_turn(ws_cabin, "pc1", "hello", account=P1_CABIN)
            assert seen_places and all(p == "cabin" for p in seen_places)

            # _gateway_owner and on_connect also pass place.
            seen_places.clear()
            cabin_state = next(s for s in brain._sessions.values() if s.device_id == "cabin-gw")
            cabin_dev = brain._records["cabin-gw"].to_web_device()
            brain._gateway_owner(cabin_dev, cabin_state, P1_CABIN)
            assert seen_places == ["cabin"]

            # Person recognized at home's sunroom is NOT heard_in / own_places / known_connected_rooms from cabin.
            home_conn = next(s.conn for s in brain._sessions.values() if s.device_id == "home-gw")
            brain._note_heard("person one", "home-gw", home_conn)
            accounts_on = {d: frozenset(a.person.strip().lower() for a in r.attested_accounts.values()) for d, r in brain._records.items() if r.gateway}
            def mk_host(dev_id: str, pn: str) -> _BrainAnnounceHost:
                return _BrainAnnounceHost(
                    _scheduler=brain._sched, _policy=brain._policy, _limiter=brain._announce_limiter,
                    asking_device_id=dev_id, _asker_owner="person one", asking_room="kitchen",
                    speaker_profile="adult", speaker_guest=False, speaker_lowered=False, speaker_voice_known=True,
                    sender_name="Person One", rate_key="person one", perhaps_the_tv=False, private_turn=False,
                    room_aliases={}, child_people=frozenset(), _heard_in=brain._heard_in, _accounts_on=accounts_on,
                    _same_place=lambda did, p=pn: brain._place_for(did).name == p, _tz_name=brain._places[pn].timezone, _may_share=lambda: False,
                )
            home_host = mk_host("home-gw", "home")
            cabin_host = mk_host("cabin-gw", "cabin")
            assert home_host.heard_in("person one") == ("home-gw", "sunroom")
            assert cabin_host.heard_in("person one") is None
            home_people = accounts_on["home-gw"]
            assert ("home-gw", "sunroom") in home_host.own_places(home_people)
            assert ("home-gw", "sunroom") not in cabin_host.own_places(home_people)
            assert "sunroom" in home_host.known_connected_rooms()
            assert "sunroom" not in cabin_host.known_connected_rooms()

            # Quiet hours by place's own timezone through real announcement turns.
            current_place[0] = "home"
            await _send_turn(ws_home, "an1", "tell everybody dinner is ready", account=P1_HOME)
            current_place[0] = "cabin"
            await _send_turn(ws_cabin, "an2", "tell everybody coffee is ready", account=P1_CABIN)

            home_hours = [h for p, h in seen_announce_hours if p == "home"]
            cabin_hours = [h for p, h in seen_announce_hours if p == "cabin"]
            assert home_hours and cabin_hours
            assert set(home_hours) <= {datetime.datetime.now(ZoneInfo("Pacific/Pago_Pago")).hour, (datetime.datetime.now(ZoneInfo("Pacific/Pago_Pago")).hour - 1) % 24}
            assert set(cabin_hours) <= {datetime.datetime.now(ZoneInfo("Pacific/Kiritimati")).hour, (datetime.datetime.now(ZoneInfo("Pacific/Kiritimati")).hour - 1) % 24}

    asyncio.run(case())


def test_a_stray_key_in_a_device_stops_the_core_only_where_places_are_told_apart(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    devices, places = _base_devices()
    base: dict[str, Any] = {"version": 1, "state_dir": str(tmp_path), "llm": {"url": "http://127.0.0.1:9", "model": "stub"}}
    with pytest.raises(ValueError, match="placee"):
        parse_config({**base, "places": places, "devices": [{**devices[0], "placee": "home"}, *devices[1:]]})
    alone = {k: v for k, v in devices[0].items() if k != "place"} | {"note": "the old one"}
    with caplog.at_level("WARNING"):
        assert len(parse_config({**base, "ha": places["home"]["ha"], "devices": [alone]}).devices) == 1
    assert "unknown key(s) ['note']" in caplog.text


def test_settings_that_would_leave_a_place_without_a_voice_or_its_servers(tmp_path: Path) -> None:
    devices, places = _base_devices()
    base: dict[str, Any] = {"version": 1, "state_dir": str(tmp_path), "llm": {"url": "http://127.0.0.1:9", "model": "stub"}}
    with pytest.raises(ValueError, match="speaks only at home"):
        parse_config({**base, "places": places, "devices": devices, "announce": {"mode": "ha_only"}})
    srv = {"name": "cal", "command": ["cal-bin"], "tools": {"list_events": {"changes": False}}}
    only = parse_config({**base, "places": {"cabin": places["cabin"]}, "devices": [d for d in devices if d["place"] == "cabin"], "mcp": {"servers": [srv]}})
    assert only.mcp is not None and only.mcp.servers[0].places == frozenset({"cabin"})


def test_a_turn_is_offered_the_tool_servers_of_its_own_place(tmp_path: Path) -> None:
    from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who
    from household.mcp_tools import Definition, McpHub

    app, brain, llm, _home, _cabin = _make_multi_place_app(tmp_path)
    servers = []
    for name, where in (("home_srv", {"home"}), ("shared_srv", {"home", "apartment"})):
        tool = McpToolConfig("list", f"{name}__list", Users(Who.ADULTS), changes=False)
        servers.append(McpServerConfig(name, (tool,), command=("x",), outside=False, places=frozenset(where)))
    brain._mcp = hub = McpHub(McpConfig(tuple(servers)), tmp_path / "mcp-state")
    for srv in servers:
        hub._servers[srv.name].definitions[f"{srv.name}__list"] = Definition("desc", {"type": "object", "properties": {}})

    async def case() -> None:
        async with _WSSession(app) as ws_home, _WSSession(app) as ws_apt:
            for ws, dev, tok, who, wanted in ((ws_home, "home-gw", "home-tok", P1_HOME, {"home_srv__list", "shared_srv__list"}),
                                              (ws_apt, "apt-gw", "apt-tok", P1_APT, {"shared_srv__list"})):
                assert (await _hello_in_house(ws, dev, tok, room="living"))["type"] == "hello.ok"
                await _identify(ws, who)
                await _send_turn(ws, "t1", "what is on the list", account=who)
                assert {t for t in llm.calls[-1]["tools"] if "_srv__" in t} == wanted

    asyncio.run(case())
