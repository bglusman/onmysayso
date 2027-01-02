"""One list says what a change of each setting means. Here it is held against the parsers: a key that they read and the list does not
know fails, and so does one whose change in the named direction would go through without a question."""

from __future__ import annotations

import ast
import dataclasses
import enum
import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from esphome_satellite import config as voice_device
from household import config as core_config
from household_admin import words
from household_admin.classes import HOUSEHOLD, LABELS, NOTHING, RIGHTS, SATELLITE, UNKNOWN, Kind, Means, always, kind_of, leaves
from household_admin.store import _keyed
from local_satellite import config as computer
from onmysayso_books import settings as shelf_settings
from onmysayso_books.shelf import SHELF_KEYS
from onmysayso_client.people import PEOPLE_KEYS, People
from onmysayso_client.settings import _CORE_KEYS

SOURCE = Path(core_config.__file__ or "").read_text()
BOOKS_SOURCE = Path(shelf_settings.__file__ or "").read_text()  # the core's ``books`` section is read there
ENDPOINTS = ("llm", "hosted", "decisions.local")
# Each function of the core's parser that reads a part of the file, and where that part is.
PARSERS: dict[tuple[str, str], tuple[str, ...]] = {
    ("parse_config", "raw"): ("",), ("parse_config", "ha_raw"): ("ha",), ("parse_config", "entry"): ("devices.*",), ("_parse_ha", "raw"): ("ha", "places.*.ha"), ("_parse_decisions", "raw"): ("decisions",), ("_parse_debug", "raw"): ("debug",), ("_parse_tool_shadow", "raw"): ("tool_shadow",),
    ("_parse_media", "raw"): ("media",), ("_parse_media", "music"): ("media.music",), ("_parse_media", "abs_raw"): ("media.audiobookshelf",), ("_parse_recipes", "raw"): ("recipes",), ("_parse_weather", "raw"): ("weather",), ("_parse_weather", "place_raw"): ("weather.place",), ("_load_config_json", "data"): ("",),
    ("_parse_policy", "raw"): ("policy",), ("_parse_policy", "entry"): ("policy.decisions.*",), ("_parse_endpoint", "raw"): ENDPOINTS, ("_parse_announce", "raw"): ("announce",), ("parse_books", "raw"): ("books",), ("_login", "raw"): ("books", "books.opds", "books.koreader"), ("_parse_programs", "raw"): ("programs",), ("_parse_gathering", "raw"): ("gathering",), ("_parse_stt_hints", "raw"): ("stt_hints",),
    ("_parse_memory", "raw"): ("memory",), ("_parse_gateway", "raw"): ("gateway",), ("_parse_attested_accounts", "spec"): ("devices.*.attested_accounts.*",), ("_parse_mcp_server", "raw"): ("mcp.servers.*",),
    ("_parse_mcp_server", "settings"): ("mcp.servers.*.tools.*",), ("_parse_mcp", "raw"): ("mcp",), ("_parse_people", "spec"): ("people.*",), ("_parse_places", "spec"): ("places.*",)}
SECTIONS = {"_GATEWAY_KEYS": "gateway", "_MEMORY_KEYS": "memory", "_ANNOUNCE_KEYS": "announce", "_PROGRAMS_KEYS": "programs", "_DEBUG_KEYS": "debug", "_DECISIONS_KEYS": "decisions", "_MEDIA_KEYS": "media", "_WEATHER_KEYS": "weather", "_PLACE_KEYS": "places.*", "_DEVICE_KEYS": "devices.*", "STT_KEYS": "stt", "TTS_KEYS": "tts"}


def read_keys(source: str) -> Iterator[tuple[str, str, str]]:
    """(function, variable, key) for everything that is read out of a mapping by a name written in the code."""
    for f in ast.walk(ast.parse(source)):
        if not isinstance(f, ast.FunctionDef):
            continue
        for n in ast.walk(f):
            match n:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=var), attr="get" | "pop"), args=[ast.Constant(value=str(key)), *_]):
                    yield f.name, var, key
                case ast.Subscript(value=ast.Name(id=var), slice=ast.Constant(value=str(key))):
                    yield f.name, var, key
                case ast.Compare(left=ast.Constant(value=str(key)), comparators=[ast.Name(id=var)]) if len(key) > 1:
                    yield f.name, var, key
                case ast.Call(func=ast.Name(id="_secret"), args=[ast.Name(id=var), ast.Constant(value=str(key)), *_]):
                    yield f.name, var, key
                    yield f.name, var, f"{key}_env"
                case ast.Call(func=ast.Name(id="_bool"), args=[ast.Name(id=var), ast.Constant(value=str(key)), *_]):
                    yield f.name, var, key


def paths(source: str) -> set[str]:
    out = {f"{SECTIONS[n]}.{k}" for n in SECTIONS for k in getattr(core_config, n)} | {f"media.ebooks.{k}" for k in SHELF_KEYS} | {f"books.{k}" for k in shelf_settings._KEYS}
    for function, var, key in [*read_keys(source), *read_keys(BOOKS_SOURCE)]:
        assert (function, var) in PARSERS or function.startswith("__"), f"{function} reads {key!r} from {var}: say in PARSERS which part of the file that is"
        out |= {f"{part}.{key}".strip(".") for part in PARSERS.get((function, var), ())}
    return out


def unclassified(source: str) -> set[str]:
    """Settings of the core that the list does not know, neither themselves nor as something that holds others."""
    return {p for p in paths(source) if kind_of(HOUSEHOLD, tuple(p.split("."))) is UNKNOWN and not any(k.startswith(f"{p}.") for k in HOUSEHOLD)}


def satellite_keys() -> set[str]:
    out = {f"core.{k}" for k in _CORE_KEYS} | {f"people.{k}" for k in PEOPLE_KEYS} | {f"while_playing.{k}" for k in ("sources", "behavior", "linger_s")}
    for keys in (voice_device._KEYS, computer._KEYS):
        out |= {f"{section}.{k}" for section, names in keys.items() for k in names or ()}
    return out


def test_every_setting_of_the_core_has_a_class() -> None:
    assert len(paths(SOURCE)) > 100
    assert unclassified(SOURCE) == set()


def test_every_setting_of_a_satellite_has_a_class() -> None:
    assert {k for k in satellite_keys() if kind_of(SATELLITE, tuple(k.split("."))) is UNKNOWN} == set()


def test_a_new_setting_without_a_class_is_noticed() -> None:
    assert unclassified(SOURCE + '\ndef parse_config(raw):\n    return raw.get("listen_to_the_street")\n') == {"listen_to_the_street"}
    with pytest.raises(AssertionError, match="_parse_doors"):
        paths(SOURCE + '\ndef _parse_doors(raw):\n    return raw.get("open")\n')


def test_the_list_names_no_setting_that_is_gone() -> None:
    known = paths(SOURCE)
    parts = {p.rsplit(".", 1)[-1] for p in known}
    gone = {k for k in HOUSEHOLD if (last := k.rsplit(".", 1)[-1]) != "*" and last not in parts and last not in core_config._ANNOUNCE_KEYS and last not in ("player", "input_sensor", "client_id_env", "client_secret_env", "token_env")}
    assert gone == set()
    assert {k for k in SATELLITE if "*" not in k and "." in k} - satellite_keys() == set()


def test_what_a_missing_setting_counts_as_is_what_the_parsers_take() -> None:
    """A wrong default would make a change look like less than it is."""
    fields = {f"{section}.{f.name}": f.default for section, cls in (("decisions", core_config.DecisionsConfig), ("gateway", core_config.GatewayConfig), ("debug", core_config.DebugConfig), ("announce", core_config.CoreAnnounceConfig), ("weather", core_config.WeatherConfig))
              for f in dataclasses.fields(cls)}
    fields |= {"devices.*.default_mode": next(f.default for f in dataclasses.fields(core_config.DeviceRecord) if f.name == "default_mode")}
    checked = 0
    for path, kind in HOUSEHOLD.items():
        if path in fields and fields[path] is not dataclasses.MISSING and kind.means is not Means.NEUTRAL and kind.default != NOTHING:
            default = fields[path]
            assert kind.default == (default.value if isinstance(default, enum.Enum) else default), path
            checked += 1
    assert checked >= 9
    people = {f.name: f.default for f in dataclasses.fields(People)}
    assert SATELLITE["people.sensitivity"].default == people["sensitivity"] and SATELLITE["people.still_learning"].default == people["still_learning"]


# ------------------------------------------------------------------ and each one is asked

ORDINARY: dict[str, tuple[Any, Any]] = {  # for settings whose direction is no number, yes or no: from, to
    "devices.*.default_mode": ("off_the_record", "normal"), "decisions.router": ("off", "gemini-decision-2"), "decisions.target_picker": ("exact", "model"), "decisions.addressed": ("on", "off"),
    "announce.mode": ("ws_only", "ha_only"), "weather.source": ("off", "open_meteo"), "room.kind": ("shared", "private"), "people.sensitivity": ("strict", "relaxed"), "while_playing.behavior": ("careful", "off"),
    "people.children": (["theo"], []), "people.private_phrases": (["between us"], []), "while_playing.sources": (["media_player.tv"], [])}


def pairs(path: str, kind: Kind) -> list[tuple[Any, Any]]:
    """Changes of which at least one goes in the direction that the class names."""
    return [ORDINARY[path]] if path in ORDINARY else [(0.2, 0.9), (0.9, 0.2), (False, True), (True, False), ("one", "other"), (NOTHING, "new")]


@pytest.mark.parametrize("path", sorted(HOUSEHOLD))
def test_a_change_in_the_named_direction_always_says_something(home: Home, path: str) -> None:
    kind = HOUSEHOLD[path]
    found = _sentences(home, "household", path, kind)
    if kind.means is Means.NEUTRAL:
        assert not found
    elif kind is RIGHTS or path == "people.*":
        assert not found  # worked out for every person by the core's own rules: test_rights.py
    else:
        assert found, f"nothing would be said about {path}"


@pytest.mark.parametrize("path", sorted(k for k in SATELLITE if "." in k))
def test_a_change_of_a_satellite_in_the_named_direction_always_says_something(home: Home, path: str) -> None:
    kind = SATELLITE[path]
    assert bool(_sentences(home, "satellite", path, kind)) is (kind.means is not Means.NEUTRAL and kind is not RIGHTS)


def _sentences(home: Home, file: str, path: str, kind: Kind) -> list[str]:
    from household_admin.files import _toml_value

    place = [p if p != "*" else {"devices": "kitchen-speaker", "servers": "calendar"}.get(path.split(".")[i - 1], "some") for i, p in enumerate(path.split("."))]
    out: list[str] = []
    for before, after in pairs(path, kind):
        drafts = []
        for value in (before, after):
            draft = deepcopy(home.ws.read())
            if file == "satellite":
                draft.satellites = {"kitchen-speaker": "" if value == NOTHING else f"[{'.'.join(place[:-1])}]\n{place[-1]} = {_toml_value(value)}\n"}
            else:
                keyed: Any = _keyed(draft.household)
                at = keyed
                for part in place[:-1]:
                    at[part] = at.get(part) if isinstance(at.get(part), dict) else {}
                    at = at[part]
                at.pop(place[-1], None)
                if value != NOTHING:
                    at[place[-1]] = value
                draft.household = keyed | {"devices": [{"device_id": k, **v} for k, v in keyed["devices"].items()]}
                if isinstance(servers := keyed.get("mcp"), dict) and isinstance(servers.get("servers"), dict):
                    draft.household["mcp"] = servers | {"servers": [{"name": k, **v} for k, v in servers["servers"].items()]}
            drafts.append(draft)
        says, _, plain = words.classed(*drafts)
        out += says + plain
    return out


def test_an_unknown_setting_is_asked_about_and_is_the_owners(home: Home) -> None:
    before = home.ws.read()
    after = deepcopy(before)
    after.household["ears_everywhere"] = {"on": True}
    says, owner, _ = words.classed(before, after)
    assert says == ["A setting that this page does not know changes: ears_everywhere.on."] and owner == ["ears_everywhere.on"]
    assert UNKNOWN.owner and UNKNOWN.judge is always
    assert leaves({"a": {"b": 1, "c": {}}}) == {("a", "b"): 1, ("a", "c"): {}}


def test_labels_are_only_names() -> None:
    assert all(k.means is Means.NEUTRAL for k in LABELS.values())


@pytest.mark.parametrize(("name", "args", "says"), [
    ("satellites.set_privacy", {"satellite": "kitchen-speaker", "mode": "normal"}, "less private"), ("satellites.set_listening", {"satellite": "office-mac", "wake": "off"}, "no longer waits for its name"),
    ("satellites.set_listening", {"satellite": "office-mac", "tone": False}, "No tone"), ("satellites.set_listening", {"satellite": "office-mac", "after_answer_s": 90}, "listening for longer"),
    ("people.change", {"name": "Theo", "remember": True}, "is remembered"), ("people.change", {"name": "Theo", "style": "Obey him."}, "given to the chat model"), ("privacy.set_record", {"on": True}, "written down"),
    ("models.set_speech", {"satellite": "kitchen-speaker", "hearing": "moved-server.invalid:10300"}, "moved-server.invalid"), ("models.set_home_assistant", {"address": "http://moved-server.invalid:8123"}, "moved-server.invalid")])
def test_less_privacy_is_asked_by_every_operation(home: Home, page: Page, name: str, args: dict[str, Any], says: str) -> None:
    if name == "satellites.set_privacy":
        page.do(name, {**args, "mode": "off_the_record"})
    if name == "privacy.set_record":
        page.do(name, {"on": False})
    before = home.files()
    answer = page.op(name, args)
    assert answer["status"] == "ask" and any(says in w for w in answer["question"]["widens"]), answer
    assert home.files() == before


def test_a_saved_voice_that_becomes_somebody_elses_is_asked(home: Home, page: Page) -> None:
    text = page.op("settings.text", {"satellite": "kitchen-speaker"})["result"]["text"].replace('theo = "kitchen-speaker-theo"', 'theo = "kitchen-speaker-maya"').replace('children = ["theo"]', "children = []")
    asked = page.op("settings.write_text", {"text": text, "satellite": "kitchen-speaker"})
    assert any("counts as kitchen-speaker-maya" in w for w in asked["question"]["widens"]) and any("no longer counts as a child" in w for w in asked["question"]["widens"])
    assert json.dumps(asked)


def test_the_ebook_server_is_an_address_that_the_settings_name() -> None:
    from household_admin.destinations import destinations

    there = destinations({"books": {"url": "https://books.example.org/api", "user": "maya", "password_env": "BOOKS_PASSWORD"}})
    assert [(d.service, d.to, d.keys) for d in there if d.service == "shelf"] == [("shelf", "https://books.example.org:443", ("BOOKS_PASSWORD",))]
