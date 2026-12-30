"""Restoring, taking over a document, undoing, and being killed: every file is covered, nothing outside the folder is touched, nothing is
lost, and what is hidden comes back to its own place or not at all."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from examples import SILENT
from household_admin import files, store
from household_admin.files import HIDDEN, FileError, clean, hide, hide_toml, looks_secret, read_env, set_env, unhide, unhide_toml, write_atomic
from household_admin.store import Refused, Workspace

A, B = ("-- version A\n" + SILENT, "-- version B, written by hand\n" + SILENT)


def by_hand(home: Home, name: str, source: str) -> None:
    """A script of the household's own, in use."""
    file = home.folder / "policies" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source)
    doc = home.household
    doc["policy"] = {"dir": "policies", "decisions": {"unsure_wake": {"engine": "lua", "file": name, "delegates": []}}}
    (home.folder / "household.json").write_text(json.dumps(doc))


def in_use(home: Home) -> str:
    return next(iter(home.ws.read().scripts().values()), "")


def everything(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): p.read_text() for p in sorted(folder.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------ restore and undo

def test_a_restore_keeps_what_it_replaces_and_undo_brings_back_exactly_that(home: Home, page: Page) -> None:
    by_hand(home, "mine.lua", A)
    backup = page.do("settings.make_backup", {"name": "A"})
    (home.folder / "policies" / "mine.lua").write_text(B)
    sat = home.folder / "satellites" / "kitchen-speaker.toml"
    sat.write_text(sat.read_text() + "# a note by hand\n")
    before, kept = home.files(), len(home.ws.backups())
    asked = page.op("settings.restore", {"id": backup["id"]})
    named = {c["setting"] for c in asked["question"]["changes"]}
    assert "policies/mine.lua" in named and any(n.startswith("satellites/kitchen-speaker.toml") for n in named), named
    made = page.do("settings.restore", {"id": backup["id"]})
    assert in_use(home) == A and (home.folder / "policies" / "mine.lua").read_text() == B, "the newer script is still there"
    assert "a note by hand" not in sat.read_text() and len(home.ws.backups()) == kept + 1
    page.do("history.undo", {"id": made["id"]})
    assert in_use(home) == B and {k: v for k, v in home.files().items() if k in before and k != "household.json"} == {k: v for k, v in before.items() if k != "household.json"}
    assert json.loads(home.files()["household.json"]) == json.loads(before["household.json"])


def test_undo_brings_back_a_script_that_was_changed_or_deleted_meanwhile(home: Home, page: Page) -> None:
    by_hand(home, "mine.lua", A)
    made = page.do("behaviour.use_builtin", {"decision": "unsure_wake"})
    (home.folder / "policies" / "mine.lua").write_text(B)
    page.do("history.undo", {"id": made["id"]})
    assert in_use(home) == A and (home.folder / "policies" / "mine.lua").read_text() == B


def test_only_a_script_that_differs_is_a_difference(home: Home, page: Page) -> None:
    by_hand(home, "mine.lua", A)
    backup = page.do("settings.make_backup", {})
    assert page.refused("settings.restore", {"id": backup["id"]})["code"] == "nothing"
    (home.folder / "policies" / "mine.lua").write_text(B)
    assert page.op("settings.restore", {"id": backup["id"]})["status"] == "ask"


@pytest.mark.parametrize("name", ["mine.lua", "evening/quiet.lua", "a/b/c/deep.lua"])
def test_every_backup_that_can_be_made_can_be_restored(home: Home, page: Page, name: str) -> None:
    by_hand(home, name, A)
    backup = page.do("settings.make_backup", {})
    page.do("behaviour.use_builtin", {"decision": "unsure_wake"})
    (home.folder / "policies" / name).unlink()
    page.do("settings.restore", {"id": backup["id"]})
    assert in_use(home) == A
    document = page.op("settings.export")["result"]
    page.do("settings.set_basics", {"language": "German"})
    page.do("settings.import", {"document": document})
    assert in_use(home) == A


def test_a_script_edited_by_hand_is_shown_as_it_is_now_and_counts_as_a_change(home: Home, page: Page) -> None:
    by_hand(home, "mine.lua", A)
    page.op("behaviour.list")
    args = {"language": "German", "children_games": True}
    number, pulse = page.op("settings.set_basics", args)["question"]["number"], home.ws.pulse()
    (home.folder / "policies" / "mine.lua").write_text(B)
    assert next(r for r in page.op("behaviour.list")["result"]["rules"] if r["name"] == "unsure_wake")["script"].startswith("-- version B")
    assert home.ws.pulse() != pulse
    assert page.refused("settings.set_basics", args, confirm=number)["code"] == "changed_meanwhile"


def test_backups_made_by_itself_never_stand_in_the_way(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "KEPT_AUTO", 3)
    monkeypatch.setattr(store, "KEPT_BACKUPS", 6)
    mine = page.do("settings.make_backup", {"name": "mine"})
    for language in ("German", "French", "Dutch", "Danish", "Greek", "Irish"):
        page.do("settings.set_basics", {"language": language})
        page.do("settings.restore", {"id": mine["id"]})
    names = [b["name"] for b in home.ws.backups()]
    assert names.count("mine") == 1 and len(names) == 4
    for _ in range(2):
        page.do("settings.make_backup", {})
    assert "already" in page.refused("settings.make_backup", {})["message"]


# ------------------------------------------------------------------ a document from elsewhere

def document_of(page: Page) -> dict[str, Any]:
    return page.op("settings.export")["result"]


@pytest.mark.parametrize("name", ["../outside.lua", "/tmp/outside.lua", "important.conf", "a/../../x.lua", ".hidden.lua", "x.lua/../y.lua", "a//b.lua", "a\\b.lua", "x.lua\n", "CON:x.lua", "", "../../.ssh/authorized_keys"])
def test_a_document_cannot_name_a_file_outside(home: Home, page: Page, tmp_path: Path, name: str) -> None:
    by_hand(home, "mine.lua", A)
    document = document_of(page)
    document["policies"][name] = "x"
    document["household"]["policy"]["decisions"]["unsure_wake"]["file"] = name
    around = everything(tmp_path)
    assert page.refused("settings.import", {"document": document})["code"] == "bad_input"
    assert {k: v for k, v in everything(tmp_path).items() if "/admin/" not in k} == {k: v for k, v in around.items() if "/admin/" not in k}
    if name and name != "important.conf":  # a satellite may have a name with a dot; its file is satellites/important.conf.toml
        document = document_of(page)
        document["satellites"][name] = document["satellites"]["kitchen-speaker"]
        assert page.refused("settings.import", {"document": document})["code"] == "bad_input"


def test_where_scripts_are_kept_is_never_taken_from_a_document(home: Home, page: Page, tmp_path: Path) -> None:
    by_hand(home, "mine.lua", A)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    document = document_of(page)
    document["household"]["policy"]["dir"] = str(elsewhere)
    document["policies"]["mine.lua"] = B
    asked = page.op("settings.import", {"document": document})
    files_named = {c["setting"]: c["after"] for c in asked["question"]["changes"] if c["setting"].startswith("policies/")}
    new = next(k for k, v in files_named.items() if v == "new")
    assert new.startswith("policies/mine-") and files_named["policies/mine.lua"] == "no longer in use"
    page.do("settings.import", {"document": document})
    assert list(elsewhere.iterdir()) == [] and home.household["policy"]["dir"] == "policies" and in_use(home) == B
    assert (home.folder / "policies" / "mine.lua").read_text() == A


def test_a_script_the_document_does_not_use_is_not_written(home: Home, page: Page) -> None:
    document = document_of(page)
    document["policies"]["extra.lua"] = "x"
    document["household"]["language"] = "German"
    page.do("settings.import", {"document": document})
    assert not list((home.folder / "policies").iterdir())


def test_no_link_is_followed_out_of_the_folder(home: Home, page: Page, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (home.folder / "policies").rmdir()
    (home.folder / "policies").symlink_to(outside)
    page.op("behaviour.set_script", {"decision": "unsure_wake", "script": SILENT})
    asked = page.last["question"]["number"]
    assert "outside its folder" in page.refused("behaviour.set_script", {"decision": "unsure_wake", "script": SILENT}, confirm=asked)["message"]
    assert list(outside.iterdir()) == []
    real = outside / "kitchen.toml"
    sat = home.folder / "satellites" / "kitchen-speaker.toml"
    real.write_text(sat.read_text())
    sat.unlink()
    sat.symlink_to(real)
    text = real.read_text()
    answer = page.op("satellites.set_room", {"satellite": "kitchen-speaker", "room": "pantry"})
    assert page.last_status >= 400 and "link" in answer["error"]["message"] and sat.is_symlink() and real.read_text() == text
    page.do("settings.set_basics", {"language": "German"})  # and it stands in the way of nothing else


@pytest.mark.parametrize("labels", [{"satellites": "x"}, {"satellites": {"kitchen-speaker": "x"}}, {"satellites": {"kitchen-speaker": {"name": {"a": 1}}}}, {"other": 5}, []])
def test_odd_names_break_no_screen(home: Home, page: Page, labels: Any) -> None:
    document = document_of(page) | {"labels": labels}
    if labels != []:
        assert page.refused("settings.import", {"document": document})["code"] == "bad_input"
    (home.ws.admin / "labels.json").write_text(json.dumps(labels))  # written by hand
    for name in ("overview.show", "satellites.list", "people.list", "privacy.show", "history.list", "settings.show", "models.list", "activity.list"):
        assert page.op(name)["status"] == "done", name
    page.do("satellites.rename", {"satellite": "kitchen-speaker", "name": "Table"})


@pytest.mark.parametrize("part", [{"satellites": {"kitchen-speaker": 5}}, {"satellites": None}, {"household": []}, {"household": {"policy": 5}}, {"household": {"policy": {"decisions": []}}}, {"policies": "x"}, {"version": 2}, {"kind": "x"}])
def test_an_odd_document_is_refused_in_words(home: Home, page: Page, part: dict[str, Any]) -> None:
    before = home.files()
    page.op("settings.import", {"document": document_of(page) | part})
    assert page.last_status in (400, 409, 422), page.last
    assert home.files() == before


# ------------------------------------------------------------------ killed in the middle

KILL = """
import os, sys
from pathlib import Path
from household_admin import store
ws = store.Workspace(Path(sys.argv[1]), environ={})
real, at = store.write_atomic, int(sys.argv[2])
written = []
def dies(path, text, **kw):
    if path.is_relative_to(ws.root) and not path.is_relative_to(ws.admin):
        written.append(path)
        if len(written) > at:
            os._exit(9)
    real(path, text, **kw)
store.write_atomic = dies
def edit(draft):
    draft.set_satellite("kitchen-speaker", {("room", "name"): "pantry"})
    draft.household["language"] = "German"
    return "Two files"
preview, draft, now = ws.preview("settings.set_basics", {}, edit)
if at == 2:
    ws._finish = lambda entry: os._exit(9)
ws.apply(preview, draft, now, by="x")
"""


@pytest.mark.parametrize("at", [0, 1, 2])
def test_a_program_that_was_killed_leaves_all_or_nothing_and_a_trace(home: Home, at: int) -> None:
    before = home.files()
    done = subprocess.run([sys.executable, "-c", KILL, str(home.folder), str(at)], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 9, done.stderr
    assert (home.ws.admin / "journal.json").exists()
    if at == 1:
        assert home.files() != before, "half of it is there"
    again = Workspace(home.folder, environ={})
    history = again.history()
    if at < 2:
        assert home.files() == before and history[0]["title"] == "Interrupted, and taken back: Two files" and not history[0]["can_undo"]
    else:
        assert home.household["language"] == "German" and "pantry" in home.files()["satellites/kitchen-speaker.toml"] and history[0]["title"] == "Two files" and history[0]["can_undo"]
    assert len(history) == 1 and not (home.ws.admin / "journal.json").exists()


def fill(home: Home, page: Page, kept: int) -> None:
    for n in range(kept):
        page.do("satellites.rename", {"satellite": "office-mac", "name": f"Name {n}"})


def test_the_oldest_change_that_is_kept_can_be_undone(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "KEPT_CHANGES", 4)
    page.do("settings.set_basics", {"language": "German"})
    fill(home, page, 3)
    oldest = home.ws.history()[-1]
    assert len(home.ws.history()) == 4 and oldest["action"] == "settings.set_basics"
    page.do("history.undo", {"id": oldest["id"]})
    assert home.household["language"] == "English" and next(h for h in home.ws.history() if h["id"] == oldest["id"])["undone_by"]
    assert not (home.ws.admin / "journal.json").exists() and page.op("overview.show")["status"] == "done"
    fill(home, page, 6)
    assert len(home.ws.history()) == 4


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_no_place_where_the_history_is_cut_stops_anything(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch, kept: int) -> None:
    monkeypatch.setattr(store, "KEPT_CHANGES", kept)
    backup = page.do("settings.make_backup", {})
    fill(home, page, kept + 1)
    page.do("settings.set_basics", {"language": "German"})
    made = page.do("settings.restore", {"id": backup["id"]})
    undone = page.do("history.undo", {"id": made["id"]})
    page.do("history.undo", {"id": undone["id"]})
    page.do("models.set_key", {"name": "SPARE_KEY", "value": "spare-made-up-value", "service": "chat"})
    assert home.household["language"] == "English" and 1 <= len(home.ws.history()) <= kept + 1 and not (home.ws.admin / "journal.json").exists()
    assert Workspace(home.folder, environ={}).current().problem == ""


def test_undoing_an_undoing_whose_beginning_is_no_longer_kept_is_the_owners(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    made = page.do("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True})
    undone = page.do("history.undo", {"id": made["id"]})
    (home.ws.history_dir / f"{made['id']}.json").unlink()
    phone = Page(home, page.do("admin.let_in", {"name": "Phone", "groups": ["history", "people"]})["token"])
    assert phone.refused("history.undo", {"id": undone["id"]})["code"] == "not_allowed"
    page.do("history.undo", {"id": undone["id"]})


@pytest.mark.parametrize("journal", ["", "{", "[]", "{}", '{"entry": {}, "files": 5}', '{"entry": {"id": "000001"}, "files": [["/nowhere/at/all/x", "a", "b"]]}', '{"entry": null, "files": []}'])
def test_a_journal_that_cannot_be_used_is_put_aside_and_said(home: Home, page: Page, journal: str) -> None:
    before = home.files()
    (home.ws.admin / "journal.json").write_text(journal)
    for name in ("overview.show", "people.list", "history.list", "settings.show"):
        assert page.op(name)["status"] == "done", name
    assert Workspace(home.folder, environ={}).current().problem == "" and home.files() == before
    assert not (home.ws.admin / "journal.json").exists()
    said = [c["says"] for c in page.op("settings.checks")["result"]["checks"] if c["id"].startswith("aside-journal")]
    assert len(said) == 1 and "interrupted" in said[0]
    page.do("settings.set_basics", {"language": "German"})


def test_a_disk_that_fails_while_a_change_is_taken_back_shuts_nothing(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    sat = home.folder / "satellites" / "kitchen-speaker.toml"
    entry = {"id": "000009", "title": "Half", "restart": {"core": False, "satellites": []}, "at": 0, "by": "x", "action": "settings.set_basics"}
    (home.ws.admin / "journal.json").write_text(json.dumps({"entry": entry, "files": [[str(sat), "old text", sat.read_text()], [str(home.folder / "household.json"), "x", "y"]]}))
    real = store.write_atomic

    def fails(path: Path, text: str, **kw: Any) -> None:
        if path == sat:
            raise OSError("disk full")
        real(path, text, **kw)
    monkeypatch.setattr(store, "write_atomic", fails)
    assert page.op("overview.show")["status"] == "done"
    assert any(c["id"].startswith("aside-journal") for c in page.op("settings.checks")["result"]["checks"])


@pytest.mark.parametrize("damage", ["", "{", "[]", "5", "null"])
@pytest.mark.parametrize("name", ["labels.json", "restart.json", "notes.json", "keys.json"])
def test_a_damaged_file_of_this_app_stops_nothing_and_is_said(home: Home, page: Page, name: str, damage: str) -> None:
    (home.ws.admin / name).write_text(damage)
    Workspace(home.folder, environ={})
    for op in ("overview.show", "satellites.list", "models.list", "activity.list", "settings.show"):
        assert page.op(op)["status"] == "done", op
    page.do("satellites.rename", {"satellite": "office-mac", "name": "Desk"})
    assert any(c["id"].startswith(f"aside-{name}") for c in page.op("settings.checks")["result"]["checks"])


def test_after_a_damaged_book_of_keys_nothing_is_agreed(home: Home, page: Page) -> None:
    (home.ws.admin / "keys.json").write_text("{")
    again = Workspace(home.folder, environ={})
    place = next(d for d in again.destinations(home.household, {}) if d.service == "home")
    assert not again.keys.allowed("HA_TOKEN", place)
    asked = page.op("models.confirm_key", {"name": "HA_TOKEN"})["question"]
    assert asked["widens"] == ["The key HA_TOKEN is sent to Home Assistant at homeassistant.invalid:8123."]
    page.do("models.confirm_key", {"name": "HA_TOKEN"})
    assert again.keys.allowed("HA_TOKEN", place)


def test_a_damaged_history_or_backup_hides_only_itself(home: Home, page: Page) -> None:
    fill(home, page, 2)
    page.do("settings.make_backup", {})
    (home.ws.history_dir / "000001.json").write_text("{")
    (home.ws.admin / "backups" / "20200101-000000.json").write_text("")
    assert len(page.op("history.list")["result"]["changes"]) == 1 and len(page.op("settings.backups")["result"]["backups"]) == 1


def test_what_somebody_changed_after_the_kill_is_left_alone(home: Home) -> None:
    subprocess.run([sys.executable, "-c", KILL, str(home.folder), "1"], capture_output=True, timeout=60, check=False)
    sat = home.folder / "satellites" / "kitchen-speaker.toml"
    sat.write_text(sat.read_text() + "# by hand\n")
    text = sat.read_text()
    Workspace(home.folder, environ={})
    assert sat.read_text() == text


def test_settings_behind_a_link_stay_behind_it(home: Home, page: Page, tmp_path: Path) -> None:
    for name in ("household.json", "secrets.env"):
        real = tmp_path / f"real-{name}"
        (home.folder / name).rename(real)
        (home.folder / name).symlink_to(real)
    page.do("settings.set_basics", {"language": "German"})
    page.do("models.set_key", {"name": "SPARE_KEY", "value": "spare-made-up-value", "service": "chat"})
    assert (home.folder / "household.json").is_symlink() and json.loads((tmp_path / "real-household.json").read_text())["language"] == "German"
    assert (home.folder / "secrets.env").is_symlink() and "SPARE_KEY" in read_env(tmp_path / "real-secrets.env")
    with pytest.raises(FileError, match="link"):
        write_atomic(home.folder / "household.json", "x")


# ------------------------------------------------------------------ secrets, by place and by look

SECRETS = {"password": "hunter22", "short": "k7x9", "url": "MADEUP-SECRET-123", "user": "madeup-word-77", "path": "sk-madeup0123456789abcdef", "arg": "MADEUP-ARG-456", "header": "Bearer MADEUP-BEARER-789", "env": "plainword", "chat": "another-made-up-1"}


def with_secrets(home: Home) -> None:
    doc = home.household
    doc["ha"]["url"] = f"http://home:{SECRETS['password']}@homeassistant.invalid:8123"
    doc["llm"]["url"] = f"http://model-server.invalid:8000/v1?k={SECRETS['short']}"
    doc["llm"]["headers"] = {"X-Team": SECRETS["chat"]}
    doc["mcp"] = {"servers": [
        {"name": "query", "url": f"https://mcp.example.com/mcp/?searchApiKey={SECRETS['url']}", "outside": True, "tools": {"look": {}}},
        {"name": "path", "url": f"https://mcp.example.com/{SECRETS['path']}/mcp", "outside": True, "tools": {"look": {}}},
        {"name": "program", "command": ["/opt/helper", "--header", f"Authorization: {SECRETS['header']}", f"--api-key={SECRETS['arg']}"], "env": {"PLACE": SECRETS["env"]}, "tools": {"look": {}}}]}
    (home.folder / "household.json").write_text(json.dumps(doc))


def test_no_secret_in_any_form_is_in_any_answer(home: Home, page: Page) -> None:
    from examples import example
    from household_admin.operations import registry

    with_secrets(home)
    assert home.ws.current().problem == "", "the core takes these settings"
    secrets = {v for k, v in SECRETS.items() if k != "user"} | set(read_env(home.folder / "secrets.env").values()) | {"MADEUP-BEARER-789"}
    seen = [json.dumps(page.do(o.name, example(o.name, page))) for o in registry.all() if o.kind.value == "read"]
    text = json.loads(page.op("settings.text")["result"]["text"])
    for change in ({"language": "German"}, {"mcp": {"servers": text["mcp"]["servers"][:1]}}, {"mcp": {"servers": []}}, {"mcp": 5}):
        seen += [json.dumps(page.op("settings.write_text", {"text": json.dumps(text | change)}))]
    made = page.do("settings.write_text", {"text": json.dumps(text | {"mcp": {"servers": []}})})
    seen += [json.dumps(made), json.dumps(page.op("history.undo", {"id": made["id"]})), json.dumps(page.do("history.undo", {"id": made["id"]})), json.dumps(page.op("history.list")), json.dumps(page.op("settings.backups"))]
    phone = Page(home, page.do("admin.let_in", {"name": "A reader", "words": True})["token"])
    seen += [json.dumps(phone.op(o.name, {})) for o in registry.all()]
    found = [(s, t[:60]) for s in secrets for t in seen if s in t]
    assert found == []
    assert phone.refused("settings.text")["code"] == phone.refused("settings.export")["code"] == "not_allowed"


def test_a_text_is_saved_as_it_was_shown_with_every_secret_in_its_place(home: Home, page: Page) -> None:
    with_secrets(home)
    before = home.household
    text = page.op("settings.text")["result"]["text"]
    page.do("settings.write_text", {"text": text.replace('"English"', '"German"')})
    assert home.household == before | {"language": "German"}
    doc = json.loads(text)
    for spoil in (lambda d: d["mcp"]["servers"][0].update(url=d["mcp"]["servers"][0]["url"].replace("example.com", "example.net")), lambda d: d["mcp"]["servers"][2]["command"].insert(1, "--more"),
                  lambda d: d.update(language=HIDDEN), lambda d: d["llm"].update(model=f"x {HIDDEN}"), lambda d: d["mcp"]["servers"][0].update(name="other")):
        wrong = json.loads(json.dumps(doc))
        spoil(wrong)
        assert "hidden value" in page.refused("settings.write_text", {"text": json.dumps(wrong)})["message"]
    assert HIDDEN not in (home.folder / "household.json").read_text()


@pytest.mark.parametrize("word", ["ollama", "kitchen", "English", "status", "result", "local", "true", "light"])
def test_a_key_that_is_an_ordinary_word_damages_nothing(home: Home, page: Page, word: str) -> None:
    doc = home.household
    doc["llm"]["url"] = "http://ollama.invalid:11434/v1"
    (home.folder / "household.json").write_text(json.dumps(doc))
    set_env(home.folder / "secrets.env", "CHAT_MODEL_KEY", word)
    before = home.household
    page.do("models.confirm_key", {"name": "CHAT_MODEL_KEY"})
    assert page.op("overview.show")["status"] == "done" and page.op("satellites.list")["result"]["satellites"][0]["name"] == "Kitchen"
    text = page.op("settings.text")["result"]["text"]
    page.do("settings.write_text", {"text": text.replace('"turn_deadline_s": ', '"turn_deadline_s": 1')})
    after = home.household
    assert after.pop("turn_deadline_s") != before.pop("turn_deadline_s") and after == before


@pytest.mark.parametrize("address", ["http://home:hunter22@server.invalid:8000/v1", "http://server.invalid:8000/v1?k=hunter22", "http://hunter22@server.invalid/v1"])
def test_a_password_in_a_new_address_is_refused_and_the_right_place_is_named(home: Home, page: Page, address: str) -> None:
    before = home.files()
    for name, args in (("models.set_chat", {}), ("models.set_second", {"on": True}), ("models.set_home_assistant", {}), ("models.set_decision", {"where": "home", "model": "m"})):
        error = page.refused(name, {**args, "address": address})
        assert "Keys" in error["hint"] and "hunter22" not in json.dumps(error)
    if "@" in address:
        doc = json.loads(page.op("settings.text")["result"]["text"])
        doc["llm"]["url"] = address
        error = page.refused("settings.write_text", {"text": json.dumps(doc)})
        assert "Keys" in error["hint"] and "hunter22" not in json.dumps(error)
    assert home.files() == before


def test_an_address_is_hidden_the_same_way_in_every_text() -> None:
    said = {"says": "It is at http://home:pw@server.invalid:8000/v1, or https://x.example/a?key=b.", "plain": "https://x.example/v1 and a@b"}
    assert clean(said, set()) == {"says": f"It is at http://{HIDDEN}@server.invalid:8000/v1, or https://x.example/a?{HIDDEN}", "plain": said["plain"]}


def test_the_hidden_sign_is_never_saved_as_if_it_were_the_value(home: Home, page: Page) -> None:
    before = home.files()
    for name, args in (("people.change", {"name": "Ida", "style": f"see {HIDDEN}"}), ("behaviour.set_script", {"decision": "unsure_wake", "script": f"-- {HIDDEN}\n{SILENT}"}), ("satellites.rename", {"satellite": "office-mac", "name": HIDDEN})):
        assert "hidden" in page.refused(name, args)["message"]
    assert home.files() == before


def test_a_hidden_text_that_is_taken_out_of_a_list_does_not_take_another_with_it() -> None:
    keys = [f"sk-madeup{n}0123456789abcdef" for n in range(3)]
    old = {"list": ["plain", *keys]}
    shown = hide(old)
    assert shown["list"] == ["plain", HIDDEN, HIDDEN, HIDDEN] and unhide(shown, old) == old
    assert unhide({"list": shown["list"][1:]}, old) == {"list": keys} and unhide({"list": ["plain"]}, old) == {"list": ["plain"]}
    for fewer in (["plain", HIDDEN, HIDDEN], [HIDDEN], ["plain", *[HIDDEN] * 4]):
        with pytest.raises(FileError):
            unhide({"list": fewer}, old)
    urls = {"list": ["https://a.example/?x=1", "https://b.example/?x=2"]}
    assert unhide({"list": hide(urls)["list"][1:]}, urls) == {"list": urls["list"][1:]}
    named = {"servers": [{"name": "a", "headers": {"K": "one"}}, {"name": "b", "headers": {"K": "two"}}]}
    assert unhide({"servers": hide(named)["servers"][1:]}, named) == {"servers": named["servers"][1:]}


def test_what_looks_like_a_secret() -> None:
    for text in ("sk-madeup0123456789abcdef", "Bearer abcdef123", "ghp_" + "a1B2" * 9, "0123456789abcdef" * 4, "x=" + "Ab1" * 10):
        assert looks_secret(text), text
    for text in ("qwen3.5-9b", "http://model-server.invalid:8000", "Short answers, please. No jokes before coffee.", "media_player.living_room_tv", "kitchen-speaker-unknown", "~/.config/onmysayso/voices.npz",
                 "large-online-model", "What they say leaves the house as text", ""):
        assert not looks_secret(text), text
    assert hide("https://name:word@host.example/x?key=1#y") == f"https://{HIDDEN}@host.example/x?{HIDDEN}" and hide("https://host.example/v1") == "https://host.example/v1"
    assert clean({"a": ["the key is abc123def456", 5]}, {"abc123def456", "is"}) == {"a": [f"the key is {HIDDEN}", 5]}


def test_the_name_of_a_key_is_shown_and_its_value_never(home: Home) -> None:
    shown = hide({"llm": {"api_key_env": "CHAT_MODEL_KEY", "api_key": "abc"}, "mcp": {"servers": [{"env_from": {"TOKEN": "CAL_KEY"}, "env": {"PLACE": "x"}}]}})
    assert shown == {"llm": {"api_key_env": "CHAT_MODEL_KEY", "api_key": HIDDEN}, "mcp": {"servers": [{"env_from": {"TOKEN": "CAL_KEY"}, "env": {"PLACE": HIDDEN}}]}}
    with pytest.raises(FileError):
        unhide({"command": ["x", HIDDEN, "more"]}, {"command": ["x", "secret"]})


def test_a_key_in_a_satellites_file_is_hidden_and_put_back() -> None:
    text = '[core]\nurl = "ws://core.invalid:8765/ws"  # sk-madeup0123456789abcdef\ntoken = "abcdef"\n\n[room]\nname = "x"\n'
    shown = hide_toml(text)
    assert "abcdef" not in shown and 'name = "x"' in shown
    with pytest.raises(FileError):
        unhide_toml(shown, text)  # the comment cannot be put back
    text = text.replace("  # sk-madeup0123456789abcdef", "  # a note")
    assert unhide_toml(hide_toml(text), text) == text
    assert "abcdef" not in hide_toml('[core\nx = "sk-madeup0123456789abcdef"\n')


def test_an_upper_folder_or_a_link_is_never_inside(tmp_path: Path) -> None:
    for name in ("../x", "/etc/x", "a/../../x"):
        with pytest.raises(FileError):
            files.inside(tmp_path, name)
    assert files.inside(tmp_path, "a/b.lua") == tmp_path / "a" / "b.lua"
    assert os.path.exists(tmp_path) and issubclass(Refused, Exception)
