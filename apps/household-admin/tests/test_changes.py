"""Changing settings: what is shown is what is done, the core has the last word, a file is whole or untouched, and there is a way back."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from examples import EXAMPLES, example
from household_admin import store
from household_admin.core import CORE_PY, load_config
from household_admin.files import HIDDEN, FileError, hide, read_env, secret_values, set_env, set_toml, unhide, write_atomic
from household_admin.operations import registry
from household_admin.registry import Kind

EDITS = [o.name for o in registry.all() if o.kind is Kind.EDIT]
NOT_ACCEPTED: list[tuple[str, dict[str, Any]]] = [
    ("satellites.rename", {"satellite": "nobody", "name": "x"}), ("satellites.rename", {"satellite": "kitchen-speaker", "name": " "}), ("satellites.rename", {"satellite": "../x", "name": "x"}),
    ("satellites.rename", {"satellite": "kitchen-speaker", "name": "x", "extra": 1}), ("satellites.set_room", {"satellite": "kitchen-speaker"}), ("satellites.set_room", {"satellite": "office-mac", "kind": "private", "owner": "Theo"}),
    ("satellites.set_unknown", {"satellite": "office-mac", "may": "adult"}), ("satellites.set_unknown", {"satellite": "kitchen-speaker", "may": "god"}),
    ("satellites.set_listening", {"satellite": "maya-phone", "interrupt": True}), ("satellites.set_listening", {"satellite": "kitchen-speaker", "after_answer_s": 0}), ("satellites.set_listening", {"satellite": "kitchen-speaker", "tone": True}),
    ("satellites.add", {"kind": "voice", "name": "Bedroom", "room": "bedroom"}), ("satellites.add", {"kind": "computer", "name": "Kitchen speaker", "room": "x"}), ("satellites.add", {"kind": "computer", "name": "☃", "room": "x"}),
    ("satellites.add", {"kind": "web", "name": "Phone", "owner": "Nobody"}),
    ("satellites.add", {"kind": "computer", "name": "Loft", "room": "the small room upstairs on left"}),
    ("satellites.set_room", {"satellite": "office-mac", "room": "the small room upstairs on left"}),
    ("people.add", {"name": "Maya", "role": "adult", "satellites": ["kitchen-speaker"]}), ("people.add", {"name": "Robin", "role": "adult", "satellites": []}), ("people.add", {"name": "Robin", "role": "boss", "satellites": ["kitchen-speaker"]}),
    ("people.add", {"name": "Robin", "role": "adult", "satellites": ["maya-phone"]}), ("people.change", {"name": "Nobody", "role": "teen"}), ("people.change", {"name": "Maya", "style": "x" * 1001}),
    ("people.set_right", {"name": "Theo", "right": "WEB_EGRESS", "allowed": True}), ("people.remove", {"name": "Maya"}), ("people.remove", {"name": "Nobody"}),
    ("skills.switch", {"skill": "clock", "on": False}), ("skills.switch", {"skill": "nothing", "on": True}), ("skills.set_word", {"word": "x", "skill": "nothing"}), ("skills.set_word", {"word": "never taught"}),
    ("skills.set_music", {"service": "plex", "speakers": {"kitchen": "light.kitchen"}}), ("skills.set_music", {"service": "plex", "speakers": {}}), ("skills.set_music", {"service": "plex", "loudest": 900}),
    ("privacy.set_record", {"days": 0}), ("privacy.set_record", {"days": 7.5}), ("models.set_chat", {"address": "ftp://x"}), ("models.set_chat", {"address": "http://name:secret@x"}), ("models.set_chat", {"key_name": "NO_SUCH_KEY"}),
    ("models.set_decision", {"where": "home"}), ("models.set_decision", {"where": "home", "address": "https://online.example.net/v1", "model": "m"}), ("models.set_speech", {"satellite": "kitchen-speaker", "hearing": "nowhere"}),
    ("models.set_key", {"name": "lower", "value": "something"}), ("models.set_key", {"name": "GOOD_NAME", "value": "two words", "service": "chat"}), ("models.set_key", {"name": "GOOD_NAME", "value": "line\nbreak", "service": "chat"}),
    ("models.set_key", {"name": "GOOD_NAME", "value": "one-good-word"}), ("models.set_key", {"name": "HA_TOKEN", "value": "one-good-word", "service": "chat"}), ("models.confirm_key", {"name": "KEY_NOBODY_USES"}),
    ("models.set_chat", {"key_name": "HA_TOKEN"}), ("models.set_home_assistant", {"key_name": "CHAT_MODEL_KEY"}), ("models.remove_key", {"name": "HA_TOKEN"}), ("models.remove_key", {"name": "OPENCODE_GO_API_KEY"}),
    ("behaviour.set_script", {"decision": "unsure_wake", "script": "function decide("}), ("behaviour.set_script", {"decision": "unsure_wake", "script": 'function decide(f) return {mode="loud"} end'}),
    ("settings.set_basics", {"language": "123"}), ("settings.write_text", {"text": "{"}), ("settings.write_text", {"text": "[]"}), ("settings.write_text", {"text": '{"version": 1}'}),
    ("settings.write_text", {"text": "[room", "satellite": "kitchen-speaker"}), ("settings.write_text", {"text": "[room]\nname = 'x'", "satellite": "kitchen-speaker"}),
    ("settings.restore", {"id": "20200101-000000"}), ("settings.import", {"document": {"kind": "else"}}), ("history.undo", {"id": "000042"}),
    ("activity.mark_wrong", {"request": "none"}), ("devices.show", {"entity": "camera.doorbell", "shown": True}), ("devices.show", {"entity": "light.nowhere", "shown": True}),
    ("people.forget_voice", {"satellite": "kitchen-speaker", "voice": "nobody"}), ("admin.let_in", {"name": "x", "groups": ["admin"]}),
]


def starts(home: Home, tmp_path: Path) -> None:
    """The real program accepts the folder as it is, started as it would be at home."""
    copy = tmp_path / "at-home"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(home.folder, copy)
    doc = json.loads((copy / "household.json").read_text())
    doc["state_dir"] = str(copy / "state")
    (copy / "household.json").write_text(json.dumps(doc))
    code = ("import sys, asyncio; sys.path.insert(0, sys.argv[1]); from household.config import load_config; from household.brain import build_household_config as b; "
            "c = b(load_config(sys.argv[2])); asyncio.run(c.brain.shutdown())")
    done = subprocess.run([sys.executable, "-c", code, str(CORE_PY), str(copy / "household.json")], env={**os.environ, **read_env(home.folder / "secrets.env")}, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr[-800:]


def _settings(home: Home) -> dict[str, Any]:
    files = home.files()
    household = json.loads(files.pop("household.json"))
    used = str(household.get("policy", {}))
    return {"household.json": household, **{k: v for k, v in files.items() if not k.startswith("policies/") or k.removeprefix("policies/") in used}}


@pytest.mark.parametrize("name", EDITS)
def test_an_edit_is_shown_first_done_kept_in_history_and_undone(home: Home, page: Page, name: str) -> None:
    in_use = _settings(home)
    args = example(name, page)
    before, labels = home.files(), home.ws.read().labels
    looked = page.op(name, args, look=True)
    assert looked["status"] == "ask" and looked["question"]["changes"] and home.files() == before
    made = page.op(name, args, confirm=looked["question"]["number"])["result"]
    assert made["changes"] == looked["question"]["changes"] and made["title"] == looked["question"]["title"] and made["restart"] == looked["question"]["restart"]
    assert (home.files(), home.ws.read().labels) != (before, labels)
    assert page.op("history.list")["result"]["changes"][0] == made
    waiting = page.op("settings.show")["result"]["waiting"]
    if made["restart"]["core"]:  # nothing waits only when the change put back what the core already runs with
        assert bool(waiting["core"]) == (_settings(home) != in_use)
    page.do("history.undo", {"id": made["id"]})
    after = {k: v for k, v in home.files().items() if not k.startswith("policies/")}  # a script that is no longer used stays there
    assert json.loads(after.pop("household.json")) == json.loads(before["household.json"]) and home.ws.read().labels == labels
    assert after == {k: v for k, v in before.items() if k != "household.json" and not k.startswith("policies/")}


@pytest.mark.parametrize("name", [n for n in EDITS if n not in ("satellites.rename", "satellites.set_place")])
def test_the_core_starts_with_what_an_edit_leaves(home: Home, page: Page, tmp_path: Path, name: str) -> None:
    page.do(name, example(name, page))
    starts(home, tmp_path)


@pytest.mark.parametrize(("name", "args"), NOT_ACCEPTED, ids=lambda v: v if isinstance(v, str) else None)
def test_what_is_not_accepted_changes_nothing(home: Home, page: Page, name: str, args: dict[str, Any]) -> None:
    before, history = home.files(), len(home.ws.history())
    answer = page.op(name, args)
    if page.last_status == 200 and answer["status"] == "ask":  # an act finds out when it is done
        answer = page.op(name, args, confirm=answer["question"]["number"])
    assert page.last_status >= 400 and answer["error"]["message"], answer
    assert home.files() == before and len(home.ws.history()) == history


def test_a_check_that_is_left_out_would_let_a_broken_file_through(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The test above means something: without the trial start the same call writes settings the core refuses."""
    doc = json.loads(page.op("settings.text")["result"]["text"])
    broken = {"text": json.dumps(doc | {"version": 9})}
    assert "would not start" in page.refused("settings.write_text", broken)["message"]
    monkeypatch.setattr(store.Workspace, "check", lambda self, draft, **kw: self._seen.cfg if self._seen else load_config(self.household_path, environ=self.environ()))
    page.do("settings.write_text", broken)
    with pytest.raises(AssertionError):
        starts(home, tmp_path)


def test_a_crash_while_writing_leaves_the_old_files(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    before, real = home.files(), store.write_atomic

    def fails(path: Path, text: str, **kw: Any) -> None:
        if path.name == "household.json" and path.parent == home.folder:
            raise OSError("disk full")
        real(path, text, **kw)
    asked = page.op("people.add", {"name": "Robin", "role": "child", "satellites": ["kitchen-speaker"]})
    monkeypatch.setattr(store, "write_atomic", fails)  # after the satellite's file, before the household's
    assert page.refused("people.add", {"name": "Robin", "role": "child", "satellites": ["kitchen-speaker"]}, confirm=asked["question"]["number"])["code"] == "not_written"
    assert home.files() == before


def test_a_write_is_whole_private_and_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "x.json"
    write_atomic(file, "old")
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    file.chmod(0o640)

    def no(*a: Any) -> None:
        raise OSError("no")
    with monkeypatch.context() as m:
        m.setattr(os, "replace", no)
        with pytest.raises(OSError):
            write_atomic(file, "new")
    assert file.read_text() == "old" and [p.name for p in tmp_path.iterdir()] == ["x.json"]
    write_atomic(file, "new")
    assert file.read_text() == "new" and stat.S_IMODE(file.stat().st_mode) == 0o640


def test_somebody_elses_change_in_between_is_noticed(home: Home, page: Page) -> None:
    args = {"name": "Jonas", "right": "LOCKS", "allowed": True}
    number = page.op("people.set_right", args)["question"]["number"]
    doc = home.household
    doc["language"] = "German"
    (home.folder / "household.json").write_text(json.dumps(doc))
    assert page.refused("people.set_right", args, confirm=number)["code"] == "changed_meanwhile"
    assert home.household["language"] == "German" and "caps" not in json.dumps(home.household["devices"])


def test_undo_goes_around_later_changes_but_not_over_them(page: Page, home: Home) -> None:
    first = page.do("settings.set_basics", {"language": "German"})["id"]
    page.do("people.change", {"name": "Ida", "style": "Riddles."})
    page.do("history.undo", {"id": first})
    assert home.household["language"] == "English" and home.household["people"]["Ida"]["style"] == "Riddles."
    second = page.do("settings.set_basics", {"language": "German"})["id"]
    page.do("settings.set_basics", {"language": "French"})
    assert page.refused("history.undo", {"id": second})["code"] == "changed_since"
    assert page.refused("history.undo", {"id": first})["code"] == "cannot_undo"


@pytest.mark.parametrize(("name", "args", "says"), [
    ("people.change", {"name": "Theo", "role": "adult"}, "Theo may now"), ("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True}, "open locks"),
    ("people.add", {"name": "Robin", "role": "adult", "satellites": ["kitchen-speaker"]}, "Robin may now"), ("satellites.set_unknown", {"satellite": "kitchen-speaker", "may": "adult"}, "unknown voice"),
    ("satellites.set_room", {"satellite": "office-mac", "kind": "shared"}, ""), ("satellites.set_listening", {"satellite": "living-room-speaker", "while_playing": "off"}, "television"),
    ("models.set_chat", {"address": "https://chat.example.net/v1"}, "children and guests included"), ("models.set_chat", {"may_hear_private": True}, "Private things"),
    ("privacy.set_record", {"everyone": True}, "guests"), ("privacy.set_record", {"days": 30}, "30 days"), ("privacy.set_record", {"days": 3}, ""), ("settings.set_basics", {"children_games": True}, "Children"),
    ("models.set_decision", {"where": "online", "send_device_names": True}, "names of your devices"), ("models.set_decision", {"where": "off"}, ""),
    ("behaviour.set_script", EXAMPLES["behaviour.set_script"], "Your own script"), ("people.set_right", {"name": "Maya", "right": "WEB_EGRESS", "allowed": False}, "")])
def test_letting_more_happen_is_said_and_asked(home: Home, page: Page, name: str, args: dict[str, Any], says: str) -> None:
    if args == {"everyone": True}:
        page.do(name, {"everyone": False})
    if args == {"may_hear_private": True}:
        page.do(name, {"may_hear_private": False})
    before = home.files()
    answer = page.op(name, args)
    if says:
        assert answer["status"] == "ask" and any(says in w for w in answer["question"]["widens"]), answer
        assert home.files() == before
    else:
        assert answer["status"] == "done" and answer["result"]["widens"] == []


def test_a_change_in_a_hand_written_file_that_widens_is_named_too(home: Home, page: Page) -> None:
    text = page.op("settings.text", {"satellite": "office-mac"})["result"]["text"] + '\n[recording]\nenabled = true\nconsent = true\ndir = "~/recordings"\n'
    asked = page.op("settings.write_text", {"text": text, "satellite": "office-mac"})
    assert asked["status"] == "ask" and "records the sound" in asked["question"]["widens"][0]


def test_changing_a_persons_rights_names_the_rights_that_change(page: Page) -> None:
    asked = page.op("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True})
    assert asked["status"] == "ask"
    assert any("open locks" in w.lower() for w in asked["question"]["widens"])
    assert any(
        c.get("setting", "").endswith(".caps")
        and c.get("before") == "may not open locks, garage doors and blinds, and work the alarm"
        and "open locks" in c.get("after", "").lower()
        and "set timers" not in c.get("after", "").lower()
        for c in asked["question"]["changes"]
    ), asked["question"]["changes"]


# ------------------------------------------------------------------ secrets

def test_no_answer_error_history_or_log_holds_a_secret(home: Home, page: Page, caplog: pytest.LogCaptureFixture) -> None:
    doc = home.household
    doc["llm"] |= {"api_key": "literal-key-in-the-file", "headers": {"X-Extra": "header-value-secret"}}
    del doc["llm"]["api_key_env"]
    doc["hosted"]["url"] = "https://api.example.com/v1"
    doc["mcp"] = {"servers": [{"name": "calendar", "command": ["/bin/cal", "--token", "argument-secret"], "env": {"PLACE": "plain-env-value"}, "outside": False, "tools": {}}]}
    (home.folder / "household.json").write_text(json.dumps(doc))
    secrets = {"literal-key-in-the-file", "header-value-secret", "argument-secret", *read_env(home.folder / "secrets.env").values(), *(d["token_sha256"] for d in doc["devices"])}
    assert len(secrets) == 3 + 4 + 5
    page.do("models.set_key", {"name": "SPARE_KEY", "value": "spare-secret-value", "service": "addon"})
    secrets.add("spare-secret-value")
    seen = [json.dumps(page.do(o.name, example(o.name, page))) for o in registry.all() if o.kind is Kind.READ]
    seen.append(json.dumps(page.op("settings.write_text", {"text": page.op("settings.text")["result"]["text"].replace(HIDDEN, "literal-key-in-the-file", 1)})))
    seen.append(json.dumps(page.op("models.set_chat", {"model": "literal-key-in-the-file"}, look=True)))
    seen += [json.dumps(page.do("history.undo", {"id": page.do("people.remove", {"name": "Theo"})["id"]})), json.dumps(page.op("history.list")), caplog.text]
    for text in seen:
        assert not [s for s in secrets if s in text]


def test_hiding_would_be_missed(home: Home) -> None:
    """The check above sees a secret when hiding is left out."""
    assert any(d["token_sha256"] in json.dumps(home.household) for d in home.household["devices"])
    assert not any(d["token_sha256"] in json.dumps(hide(home.household)) for d in home.household["devices"])


def test_hidden_values_come_back_only_to_where_they_were(home: Home, page: Page) -> None:
    text = page.op("settings.text")["result"]["text"]
    doc = json.loads(text)
    doc["devices"].reverse()
    doc["language"] = "German"
    page.do("settings.write_text", {"text": json.dumps(doc)})
    assert {d["device_id"]: d["token_sha256"] for d in home.household["devices"]} == {d["device_id"]: d["token_sha256"] for d in json.loads(json.dumps(home.ws.read().household))["devices"]}
    assert HIDDEN not in json.dumps(home.household)
    doc["devices"][0]["device_id"] = "renamed-by-hand"
    assert "hidden value" in page.refused("settings.write_text", {"text": json.dumps(doc)})["message"]
    with pytest.raises(FileError):
        unhide({"api_key": HIDDEN}, {})
    assert secret_values({"api_key": "sixsix", "api_key_env": "NAME_OF_KEY", "headers": {"A": "abcdef"}}) == {"sixsix", "abcdef"}


def test_keys_are_replaced_and_taken_away_without_touching_the_others(tmp_path: Path) -> None:
    file = tmp_path / "secrets.env"
    file.write_text("# mine\nONE=first\nTWO='second'\n")
    set_env(file, "ONE", "other")
    set_env(file, "THREE", "third")
    assert file.read_text().startswith("# mine\n") and read_env(file) == {"ONE": "other", "TWO": "second", "THREE": "third"}
    set_env(file, "TWO", None)
    assert read_env(file) == {"ONE": "other", "THREE": "third"} and stat.S_IMODE(file.stat().st_mode) == 0o600
    with pytest.raises(FileError) as error:
        set_env(file, "ONE", "with 'quote'")
    assert "quote'" not in str(error.value)


def test_a_key_that_only_the_core_can_see_is_named_and_stands_in_nobodys_way(home: Home, page: Page) -> None:
    set_env(home.folder / "secrets.env", "HA_TOKEN", None)
    assert page.op("settings.show")["result"]["unseen_keys"] == ["HA_TOKEN"]
    page.do("settings.set_basics", {"language": "German"})
    assert "KEY_NOBODY_HAS" in page.refused("models.set_home_assistant", {"key_name": "KEY_NOBODY_HAS"})["message"]


# ------------------------------------------------------------------ TOML, broken settings, backups

def test_a_satellites_file_keeps_its_comments(home: Home, page: Page) -> None:
    file = home.folder / "satellites" / "living-room-speaker.toml"
    comments = [ln.partition("#")[2] for ln in file.read_text().splitlines() if "#" in ln]
    page.do("satellites.set_listening", {"satellite": "living-room-speaker", "while_playing": "button", "after_answer_s": 9})
    page.do("satellites.set_unknown", {"satellite": "living-room-speaker", "may": "teen"})
    assert [ln.partition("#")[2] for ln in file.read_text().splitlines() if "#" in ln] == comments
    assert tomllib.loads(file.read_text())["while_playing"]["behavior"] == "button"


def test_turn_silence_s_can_be_changed_on_admin_page_and_stays_bounded(home: Home, page: Page) -> None:
    file = home.folder / "satellites" / "living-room-speaker.toml"
    assert "turn_silence_s" not in tomllib.loads(file.read_text()).get("listening", {})
    sats = {s["id"]: s for s in page.op("satellites.list")["result"]["satellites"]}
    assert sats["living-room-speaker"]["listening"]["turn_silence_s"] == 0.6

    # Saving at the default when the key is absent does not write turn_silence_s (protects older satellites).
    page.do("satellites.set_listening", {"satellite": "living-room-speaker", "after_answer_s": 12, "turn_silence_s": 0.6})
    listening = tomllib.loads(file.read_text())["listening"]
    assert listening["listen_s"] == 12
    assert "turn_silence_s" not in listening
    assert page.refused("satellites.set_listening", {"satellite": "living-room-speaker", "turn_silence_s": 0.6})["code"] == "nothing"

    # Non-default value writes the key; setting it back to default updates the existing key.
    page.do("satellites.set_listening", {"satellite": "living-room-speaker", "turn_silence_s": 1.2})
    sats = {s["id"]: s for s in page.op("satellites.list")["result"]["satellites"]}
    assert sats["living-room-speaker"]["listening"]["turn_silence_s"] == 1.2
    assert tomllib.loads(file.read_text())["listening"]["turn_silence_s"] == 1.2
    page.do("satellites.set_listening", {"satellite": "living-room-speaker", "turn_silence_s": 0.6})
    assert tomllib.loads(file.read_text())["listening"]["turn_silence_s"] == 0.6

    assert page.refused("satellites.set_listening", {"satellite": "living-room-speaker", "turn_silence_s": 0.2})["code"] == "bad_input"
    assert page.refused("satellites.set_listening", {"satellite": "living-room-speaker", "turn_silence_s": 3.5})["code"] == "bad_input"

    # The page warns that changing turn_silence_s needs an up-to-date satellite.
    rooms_js = (Path(__file__).resolve().parents[1] / "src" / "household_admin" / "static" / "screens" / "rooms.js").read_text()
    assert "up-to-date satellite" in rooms_js


def test_turn_silence_s_refused_when_below_voxturn_headroom(home: Home, page: Page) -> None:
    file = home.folder / "satellites" / "office-mac.toml"
    raw = file.read_text()
    updated = set_toml(raw, {("listening", "turn_detector"): "voxturn", ("listening", "voxturn_model_dir"): "/tmp/voxturn"})
    file.write_text(updated)
    assert "people" not in tomllib.loads(updated)

    # Default voxturn min_silence_ms is 200 ms, needing turn_silence_s >= 0.35 s (350 - 150 == 200).
    refused = page.refused("satellites.set_listening", {"satellite": "office-mac", "turn_silence_s": 0.3})
    assert refused["code"] == "satellite_refused"
    assert "turn_detector_min_silence_ms" in refused["message"]
    assert "turn_silence_s" not in tomllib.loads(file.read_text()).get("listening", {})

    page.do("satellites.set_listening", {"satellite": "office-mac", "turn_silence_s": 0.35})
    assert tomllib.loads(file.read_text())["listening"]["turn_silence_s"] == 0.35


def test_toml_that_cannot_be_edited_safely_is_refused() -> None:
    text = '[a]\nx = 1 # one\ny = [\n  "p", # inner\n  "q",\n]\nz = "it # is"\n\n[b]\nw = 2\n'
    out = set_toml(text, {("a", "x"): 5, ("a", "y"): ["r"], ("a", "z"): None, ("b", "new"): {"k": "v"}, ("c", "made"): True})
    assert tomllib.loads(out) == {"a": {"x": 5, "y": ["r"]}, "b": {"w": 2, "new": {"k": "v"}}, "c": {"made": True}} and "# one" in out
    for odd in ('a = { x = 1 }\n', '[people.accounts]\nm = "x"\n'):
        with pytest.raises(FileError):
            set_toml(odd, {("a", "x"): 2} if odd.startswith("a") else {("people", "accounts"): {"n": "y"}})


def test_broken_settings_can_still_be_seen_and_repaired(home: Home, page: Page) -> None:
    good = (home.folder / "household.json").read_text()
    (home.folder / "household.json").write_text(json.dumps(home.household | {"turn_deadline_s": -1}))
    assert page.op("overview.show")["result"]["state"] == "bad"
    assert "turn_deadline_s" in page.op("settings.show")["result"]["problem"]
    assert page.refused("people.list")["code"] == "broken_settings"
    page.do("settings.set_basics", {"longest_wait_s": 20})
    assert json.loads((home.folder / "household.json").read_text()) == json.loads(good) and page.op("people.list")["status"] == "done"
    (home.folder / "household.json").write_text("{ not json")
    assert page.refused("settings.show")["code"] == "broken_settings"


def test_a_backup_brings_everything_back_and_a_copy_to_take_away_holds_no_secret(home: Home, page: Page) -> None:
    page.do("behaviour.set_script", EXAMPLES["behaviour.set_script"])  # type: ignore[arg-type]
    before = home.files()
    made = page.do("settings.make_backup", {"name": "before the party"})
    page.do("satellites.remove", {"satellite": "kids-room-speaker"})
    page.do("behaviour.use_builtin", {"decision": "unsure_wake"})
    page.do("settings.restore", {"id": made["id"]})
    assert {k: json.loads(v) if k == "household.json" else v for k, v in home.files().items()} == {k: json.loads(v) if k == "household.json" else v for k, v in before.items()}
    document = page.op("settings.export")["result"]
    assert not any(d["token_sha256"] in json.dumps(document) for d in home.household["devices"])
    page.do("settings.set_basics", {"language": "German"})
    page.do("settings.import", {"document": document})
    assert home.household["language"] == "English" and HIDDEN not in json.dumps(home.household)
    document["policies"]["../outside.lua"] = "x"
    assert "outside" in page.refused("settings.import", {"document": document})["message"]


def test_two_programs_on_one_folder_wait_for_each_other(home: Home, page: Page) -> None:
    other = store.Workspace(home.folder, environ={}, clock=home.clock)
    page.do("settings.set_basics", {"language": "German"})
    assert other.current().draft.household["language"] == "German"
    preview, draft, now = other.preview("settings.set_basics", {}, lambda d: d.household.update(language="Dutch") or "x")
    page.do("settings.set_basics", {"language": "French"})
    with pytest.raises(store.Refused, match="meantime"):
        other.apply(preview, draft, now, by="other")
    assert home.household["language"] == "French"


@pytest.mark.parametrize("several_lines", [False, True])
def test_removing_somebody_takes_them_out_of_who_sounds_alike(home: Home, page: Page, several_lines: bool) -> None:
    """Otherwise the satellite would not start: it knows the name no more."""
    groups = {"kitchen-speaker": [["maya", "theo"]], "living-room-speaker": [["maya", "jonas", "theo"], ["ida", "theo"]], "kids-room-speaker": [["maya", "ida"]]}
    files = {name: home.folder / "satellites" / f"{name}.toml" for name in groups}
    for name, file in files.items():
        written = json.dumps(groups[name], indent=2 if several_lines else None)
        file.write_text(file.read_text().replace("[people]\n", f"[people]\nsounds_alike = {written}\n", 1))
    page.do("people.remove", {"name": "Theo"})
    left = {name: tomllib.loads(file.read_text())["people"].get("sounds_alike") for name, file in files.items()}
    assert left == {"kitchen-speaker": None, "living-room-speaker": [["maya", "jonas"]], "kids-room-speaker": [["maya", "ida"]]}


def test_a_list_over_several_lines_can_be_changed_and_so_can_what_is_beside_it() -> None:
    text = '[people]\nsounds_alike = [\n  ["maya", "theo"],  # sisters\n  ["ida", "jonas"],\n]\nunknown_ceiling = "teen"\n\n[room]\nname = "Den"\n'
    was = tomllib.loads(text)
    for key, value in (("unknown_ceiling", "restricted"), ("children", ["theo"]), ("sounds_alike", [["ida", "jonas"]]), ("sounds_alike", None)):
        people = {k: v for k, v in (was["people"] | {key: value}).items() if v is not None}
        out = set_toml(text, {("people", key): value})
        assert tomllib.loads(out) == was | {"people": people}
        assert ("# sisters" in out) == (key != "sounds_alike")
