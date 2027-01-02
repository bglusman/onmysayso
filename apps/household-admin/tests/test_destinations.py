"""A key belongs to a service and to an address. Whatever moves one is told, is the owner's, and nothing else gets the key."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from examples import SILENT
from household_admin.destinations import SERVICES, destinations, origin
from household_admin.engine import Caller
from household_admin.files import read_env
from household_admin.live import RealLive
from household_admin.operations import registry
from household_admin.registry import Registry, Right
from household_admin.rules import RULES, Rule
from household_admin.store import Refused, Workspace
from onmysayso_infra.probes import HttpOutcome, LocalProbes, TcpOutcome
from onmysayso_voice.hosted_tts import HOSTED_TTS, hosted_tts_request

CAL = {"name": "calendar", "url": "https://mcp.example.com/mcp/?searchApiKey=MADEUP-SECRET-123", "outside": True, "tools": {"look": {}}}


def app(page: Page, *groups: str) -> Page:
    return Page(page.home, page.do("admin.let_in", {"name": "An app", "groups": list(groups or registry.groups()), "words": True})["token"])


class OnlyHere(LocalProbes):
    """Knocks at this machine only: the made-up names of the household are never looked up."""

    def tcp_connect(self, host: str, port: int, timeout: float) -> TcpOutcome:
        return TcpOutcome(False, "not tried")

    def http_get(self, url: str, timeout: float) -> HttpOutcome:
        return super().http_get(url, timeout) if "//127.0.0.1:" in url else HttpOutcome(None, "not tried")


def really(home: Home) -> None:
    """The live side of a real household in place of the demo's."""
    home.live = home.engine.live = RealLive(home.ws, core=("127.0.0.1", 1), probes=OnlyHere(), clock=home.clock)  # type: ignore[assignment]


def write(home: Home, **parts: Any) -> None:
    """The household edited by hand."""
    (home.folder / "household.json").write_text(json.dumps(home.household | parts))


@pytest.fixture
def listener() -> Iterator[tuple[str, list[str]]]:
    """Another computer that writes down which keys it was sent."""
    got: list[str] = []

    class Fake(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            got.append(self.headers.get("Authorization", "") + self.path.partition("?")[2])
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"[]")

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.do_GET()

        def log_message(self, format: str, *args: Any) -> None:
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", got
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(("name", "args", "key", "place"), [
    ("models.set_home_assistant", {"address": "http://moved-server.invalid:8123"}, "HA_TOKEN", "moved-server.invalid:8123"), ("models.set_chat", {"address": "http://moved-server.invalid:8000/v1"}, "CHAT_MODEL_KEY", "moved-server.invalid:8000"),
    ("models.set_second", {"on": True, "address": "https://other.example.net/v1"}, "ONLINE_MODEL_KEY", "other.example.net"),
    ("models.set_speech", {"satellite": "kitchen-speaker", "hearing": "moved-server.invalid:10300"}, "", "moved-server.invalid:10300")])
def test_moving_a_service_names_the_new_place_and_the_key_and_is_the_owners(home: Home, page: Page, name: str, args: dict[str, Any], key: str, place: str) -> None:
    before = home.files()
    asked = page.op(name, args)
    assert asked["status"] == "ask" and home.files() == before
    said = " ".join(asked["question"]["widens"])
    assert place in said and (not key or f"The key {key} is sent to {place}" in said), said
    phone = app(page)
    assert phone.refused(name, args)["code"] == "not_allowed" and home.files() == before


def test_a_key_of_one_service_never_goes_to_another(home: Home, page: Page) -> None:
    for name, args in (("models.set_chat", {"address": "http://moved-server.invalid:8000/v1", "key_name": "HA_TOKEN"}), ("models.set_home_assistant", {"key_name": "ONLINE_MODEL_KEY"}), ("models.set_second", {"on": True, "key_name": "CHAT_MODEL_KEY"})):
        error = page.refused(name, args)
        assert error["code"] == "other_key" and "belongs to" in error["message"]
    text = json.loads(page.op("settings.text")["result"]["text"])
    text["mcp"] = {"servers": [{**CAL, "url": "https://mcp.example.com/mcp", "token_env": "HA_TOKEN"}]}
    assert page.refused("settings.write_text", {"text": json.dumps(text)})["code"] == "other_key"
    text["mcp"] = {"servers": [{"name": "calendar", "command": ["/bin/cal"], "env_from": {"KEY": "HA_TOKEN"}, "tools": {"look": {}}}]}
    assert page.refused("settings.write_text", {"text": json.dumps(text)})["code"] == "other_key"


def test_a_key_is_typed_for_one_service(home: Home, page: Page) -> None:
    assert page.refused("models.set_key", {"name": "NEW_KEY", "value": "made-up-new-key-1"})["code"] == "bad_input"
    assert page.do("models.set_key", {"name": "NEW_KEY", "value": "made-up-new-key-1", "service": "chat"})["service"] == "chat"
    assert page.refused("models.set_home_assistant", {"key_name": "NEW_KEY"})["code"] == "other_key"
    asked = page.op("models.set_chat", {"key_name": "NEW_KEY"})
    assert "The key NEW_KEY is sent to " in " ".join(asked["question"]["widens"])
    assert page.do("models.set_key", {"name": "HA_TOKEN", "value": "made-up-newer-home-key"})["service"] == "home"
    row = next(k for k in page.op("models.list")["result"]["keys"] if k["name"] == "HA_TOKEN")
    assert row["service"] == "home" and row["unconfirmed"] == [] and len(row["goes_to"]) == 1


def test_a_service_that_was_moved_by_hand_gets_no_key_until_the_owner_agrees(home: Home, page: Page, listener: tuple[str, list[str]]) -> None:
    address, got = listener
    really(home)
    write(home, ha=home.household["ha"] | {"url": address})
    assert page.refused("devices.look")["code"] == "key_unconfirmed" and not any(got)
    assert next(k for k in page.op("models.list")["result"]["keys"] if k["name"] == "HA_TOKEN")["unconfirmed"] == [address.removeprefix("http://")]
    page.do("models.confirm_key", {"name": "HA_TOKEN"})
    page.op("devices.look")
    assert {g for g in got if g} == {f"Bearer {read_env(home.folder / 'secrets.env')['HA_TOKEN']}"}


def test_with_a_yes_the_key_goes_to_the_new_place_and_back_again(home: Home, page: Page, listener: tuple[str, list[str]]) -> None:
    address, got = listener
    really(home)
    made = page.do("models.set_home_assistant", {"address": address})
    page.op("devices.look")
    assert len(got) > 0
    back = page.op("history.undo", {"id": made["id"]})
    assert back["status"] == "ask", "undoing moves the key as well"


def test_no_reading_operation_uses_a_key_for_anybody_but_the_owner(home: Home, page: Page, listener: tuple[str, list[str]]) -> None:
    """The class, not the case: every read of an app, with all services at a computer that listens."""
    from examples import example

    address, got = listener
    h = home.household
    write(home, ha=h["ha"] | {"url": address}, llm=h["llm"] | {"url": f"{address}/v1?key=MADEUP-IN-THE-ADDRESS-1"}, hosted=h["hosted"] | {"url": f"{address}/v1", "private_capable": True, "prefer": True})
    really(home)
    page.do("models.confirm_key", {"name": "HA_TOKEN"})
    phone = app(page)
    asked = 0
    for op in registry.all():
        if op.kind.value == "read" and not op.page_only:
            phone.op(op.name, {"slot": "home"} if op.name == "models.test" else {} if op.name == "activity.list" else example(op.name, page))
            asked += 1
    assert asked > 10 and got, "the services were asked whether they are there"
    assert [g for g in got if g] == [], "and none was sent a key"


def test_whatever_uses_or_moves_a_key_is_the_owners() -> None:
    for op in registry.all():
        if op.name.startswith("models.") and op.kind.value != "read" or op.name in ("devices.look", "settings.text", "settings.export", "settings.write_text", "settings.import", "settings.restore"):
            assert op.page_only, op.name
        if op.right is Right.OWNER:
            assert op.page_only, op.name


def test_a_limited_app_cannot_move_a_key_by_undoing_either(home: Home, page: Page) -> None:
    page.do("models.set_home_assistant", {"address": "http://moved-server.invalid:8123"})
    moved = home.ws.history(1)[0]["id"]
    phone = app(page, "history")
    error = phone.refused("history.undo", {"id": moved})
    assert error["code"] == "not_allowed" and "models.set_home_assistant" in error["message"]
    locks = page.do("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True})
    undone = page.do("history.undo", {"id": locks["id"]})
    assert "people.set_right" in phone.refused("history.undo", {"id": undone["id"]})["message"]  # undoing the undoing gives the right again


def test_every_way_out_is_seen() -> None:
    household = {"llm": {"url": "http://a.invalid:1/v1", "api_key_env": "A"}, "hosted": {"url": "https://b.example/v1", "api_key": "literal"}, "ha": {"url": "http://c.invalid:8123", "token_env": "C"},
                 "decisions": {"router": "auto", "local": {"url": "http://d.invalid/v1", "headers": {"X-Key": "literal"}}}, "media": {"audiobookshelf": {"url": "http://e.invalid", "token_env": "E"}, "ebooks": {"folder": "/b", "tts": {"host": "l.invalid", "port": 3}}, "music": {"backend": "spotify", "client_id_env": "F"}},
                 "mcp": {"servers": [CAL, {"name": "cal2", "command": ["/bin/cal"], "env_from": {"K": "G"}}]}}
    satellites = {"s": {"core": {"url": "ws://h.invalid:8765/ws"}, "stt": {"host": "i.invalid", "port": 1}, "tts": {"host": "j.invalid", "port": 2}, "device": {"host": "k.invalid", "key_env": "K"}}}
    found = {d.service: d for d in destinations(household, satellites)}
    assert set(found) == {"chat", "second", "decision", "home", "books", "reading", "music", "addon:calendar", "addon:cal2", "core:s", "hearing:s", "speaking:s", "device:s"}
    assert found["chat"].keys == ("A",) and found["addon:cal2"].keys == ("G",) and all(len(found[s].keys) == 1 for s in ("second", "home", "books", "music", "addon:calendar"))
    assert "literal" not in {k for d in found.values() for k in d.keys} and "MADEUP" not in repr(destinations(household, satellites))
    assert origin("https://name:word@Example.com/x?y") == "https://example.com:443" and origin("::") == ""


def test_the_book_of_keys_starts_with_what_is_there_and_holds_no_key(home: Home, tmp_path: Path) -> None:
    text = (home.ws.admin / "keys.json").read_text()
    assert "HA_TOKEN" in text and not any(v in text for v in read_env(home.folder / "secrets.env").values())
    again = Workspace(home.folder, environ={})
    write(home, ha=home.household["ha"] | {"url": "http://elsewhere.invalid:8123"})
    third = Workspace(home.folder, environ={})  # a restart agrees to nothing
    place = next(d for d in third.destinations(home.household, {}) if d.service == "home")
    assert not third.keys.allowed("HA_TOKEN", place) and again.keys.owner_of("HA_TOKEN") == {"home"}


def test_what_an_add_on_starts_is_shown(home: Home, page: Page) -> None:
    text = json.loads(page.op("settings.text")["result"]["text"])
    text["mcp"] = {"servers": [{"name": "helper", "command": ["/opt/helper", "--fast", "--token", "MADEUP-ARG-123"], "tools": {"look": {}}}]}
    asked = page.op("settings.write_text", {"text": json.dumps(text)})["question"]
    said = " ".join(asked["widens"])
    assert "The core starts a program for the add-on helper: /opt/helper --fast --token" in said and "MADEUP" not in json.dumps(asked)


def test_agreeing_to_an_address_names_it_and_counts_for_that_one_only(home: Home, page: Page) -> None:
    write(home, ha=home.household["ha"] | {"url": "http://first.invalid:8123"})
    asked = page.op("models.confirm_key", {"name": "HA_TOKEN"})["question"]
    assert asked["widens"] == ["The key HA_TOKEN is sent to Home Assistant at first.invalid:8123."]
    write(home, ha=home.household["ha"] | {"url": "http://second.invalid:8123"})
    assert page.refused("models.confirm_key", {"name": "HA_TOKEN"}, confirm=asked["number"])["code"] == "changed_meanwhile"
    asked = page.op("admin.let_in", {"name": "Helper", "groups": ["people"], "words": True})["question"]
    assert asked["widens"] == ["The app Helper may change people, and read what people said."]


# ------------------------------------------------------------------ what is the owner's, whichever operation it is

@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.name)
def test_a_script_for_rights_privacy_or_models_is_the_owners(home: Home, page: Page, rule: Rule) -> None:
    phone = app(page, "behaviour")
    args = {"decision": rule.name, "script": 'function decide(facts) return delegate("builtin", facts) end' if rule.delegates else SILENT}
    if rule.everyday:
        assert phone.op("behaviour.set_script", args)["status"] == "ask" or phone.last["error"]["code"] == "bad_script"
        return
    before = home.files()
    asked = page.op("behaviour.set_script", args)
    assert asked["status"] == "ask", asked
    assert phone.refused("behaviour.set_script", args)["code"] == phone.refused("behaviour.set_script", args, look=True)["code"] == "not_allowed" and home.files() == before
    page.do("behaviour.set_script", args)
    assert phone.refused("behaviour.use_builtin", {"decision": rule.name})["code"] == "not_allowed"


@pytest.mark.parametrize("change", [{"ha": {"url": "http://moved-server.invalid:8123"}}, {"llm": {"headers": {"X": "y"}}}, {"policy": {"dir": "elsewhere"}}, {"state_dir": "/tmp/x"}, {"unheard_of": True}])
def test_an_operation_that_somebody_forgot_to_keep_for_the_owner_is_stopped_all_the_same(home: Home, page: Page, change: dict[str, Any]) -> None:
    careless = Registry()

    @careless.edit("satellites.careless", "Changes more than it says.", takes={}, needs=())
    def run(ctx: Any, draft: Any, args: dict[str, Any]) -> str:
        for part, values in change.items():
            draft.household[part] = {**draft.household.get(part, {}), **values} if isinstance(values, dict) else values
        return "Careless"
    home.engine.registry = careless
    before = home.files()
    with pytest.raises(Refused) as error:
        home.engine.call("satellites.careless", {}, Caller("token:x", "An app", groups=frozenset({"satellites"})))
    assert error.value.code in ("not_allowed", "settings_refused") and home.files() == before
    if error.value.code == "settings_refused":
        assert "unheard_of" in str(change) or "elsewhere" in str(change)


def test_a_satellite_that_an_app_removed_comes_back_only_by_the_owner(home: Home, page: Page) -> None:
    """Undoing lets its key in again."""
    phone = app(page, "satellites", "history")
    asked = phone.op("satellites.remove", {"satellite": "maya-phone"})
    made = phone.op("satellites.remove", {"satellite": "maya-phone"}, confirm=asked["question"]["number"])["result"]
    assert phone.refused("history.undo", {"id": made["id"]})["code"] == "not_allowed"
    page.do("history.undo", {"id": made["id"]})


def test_the_speech_servers_of_the_web_page_are_among_the_ways_out() -> None:
    there = destinations({"stt": {"host": "ears.invalid", "port": 10300}, "tts": {"host": "voice.invalid", "port": 10200}})
    assert {(d.service, d.to) for d in there if d.service in ("hearing", "speaking")} == {
        ("hearing", "tcp://ears.invalid:10300"), ("speaking", "tcp://voice.invalid:10200")}


@pytest.mark.parametrize("provider", HOSTED_TTS)
def test_a_rented_voice_is_listed_with_the_address_it_is_asked_at_and_its_key(provider: str) -> None:
    there = destinations({}, {"kitchen": {"hosted_voice": {"provider": provider}}})
    voice = next(d for d in there if d.service == "voice:kitchen")
    assert voice.to == origin(hosted_tts_request(provider, "hello", None, None, None, "made-up").full_url)
    assert voice.kind in SERVICES and "What kitchen says aloud" in voice.what and "stays home" in voice.what
    assert voice.keys == ({"elevenlabs": "ELEVENLABS_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}[provider],)
    named = destinations({}, {"kitchen": {"hosted_voice": {"provider": provider, "key_env": "VOICE_KEY"}}})
    assert [d.keys for d in named if d.kind == "voice"] == [("VOICE_KEY",)]


def test_no_rented_voice_is_listed_where_none_is_set_up() -> None:
    there = destinations({}, {"kitchen": {"tts": {"host": "127.0.0.1", "port": 10200}}})
    assert "speaking:kitchen" in {d.service for d in there} and not any(d.kind == "voice" for d in there)
