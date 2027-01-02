"""The page itself, for somebody who does not see it, steers by voice, or needs longer. Its real modules run in node on a small document
(``page_rig.mjs``) against the real app. What needs a browser (focus that can be seen, contrast, zoom, what a screen reader says) is not here."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from admin_rig import PASSWORD, Clock, Home, Page
from household_admin import engine
from household_admin.server import STATIC

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
Served = tuple[Home, str]


def run(served: Served, scenario: str, static: Path = STATIC, **args: Any) -> Any:
    home, address = served
    done = subprocess.run([NODE or "node", str(Path(__file__).with_name("page_rig.mjs")), str(static), address, home.auth.setup_code, scenario, json.dumps({"password": PASSWORD, **args})],
                          capture_output=True, text=True, timeout=100, check=False)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


def broken(folder: Path, file: str, good: str, bad: str) -> Path:
    """A copy of the page with one thing taken out."""
    copy = folder / "broken"
    shutil.copytree(STATIC, copy)
    text = (copy / file).read_text()
    assert text.count(good) == 1, good
    (copy / file).write_text(text.replace(good, bad))
    return copy


def rules(home: Home) -> list[str]:
    return [f"/behaviour/{r['name']}" for r in home.engine.call("behaviour.list", {}, engine.Caller("test", "test", owner=True)).result["rules"]]


# ------------------------------------------------------------------ a person the household setting counts as less


@pytest.mark.parametrize(("most", "offered"), [("child", ["child"]), ("teen", ["teen", "child"]), ("adult", ["adult", "teen", "child"])])
def test_the_page_of_a_voice_introduced_person_shows_the_kind_they_count_as(served: Served, monkeypatch: pytest.MonkeyPatch, most: str, offered: list[str]) -> None:
    home, _ = served
    household = home.household
    household.setdefault("gateway", {})["voice_newcomer_default_kind"] = most
    (home.folder / "household.json").write_text(json.dumps(household))
    monkeypatch.setattr(home.live, "introduced_voices", lambda: {"kitchen-speaker": {"robin": {"role": "adult"}}})
    seen = run(served, "look", path="/people/Robin")
    assert seen["radios"] == [[kind, kind == most] for kind in offered]
    assert ("Limited by the household setting" in seen["text"]) is (most != "adult")
    assert (f"The voice file says Adult; Robin counts as {most.title()}." in seen["text"]) is (most != "adult")


# ------------------------------------------------------------------ a no is a no

def test_after_a_no_every_choice_and_switch_shows_what_is_so(served: Served) -> None:
    paths = ["/people/Theo", "/people/Maya", "/rooms/kitchen-speaker", "/rooms/living-room-speaker", "/rooms/office-mac", "/rooms/maya-phone", "/privacy", "/skills", "/settings", "/devices", *rules(served[0])]
    got = run(served, "no", paths=paths)
    assert got["wrong"] == [] and got["focus"] == [] and got["asked"] > 40
    assert all({"Close", "Leave it"} <= set(s) for s in got["sheets"])


@pytest.mark.parametrize("path", ["/people/Theo", "/behaviour/unsure_wake"])
def test_a_page_that_is_not_drawn_again_would_be_caught(served: Served, tmp_path: Path, path: str) -> None:
    page = broken(tmp_path, "change.js", '''        if (form) form.dataset.took = "no"; // what was typed stays
        void reload(); // nobody waits for the drawing: the button that asked can be pressed again at once''', "")
    assert run(served, "no", page, paths=[path])["wrong"]


def test_a_no_takes_nothing_away_that_somebody_typed(served: Served) -> None:
    got = run(served, "draft", name="Theo")
    assert (got["text"], got["teen"], got["focus"]) == ("half a thought", False, "role child")
    assert got["declined"] == got["saved"] == "half a thought" and got["dirty"] == 0 and got["focus_after"] == "Save"


def test_what_is_saved_stands_in_the_heading(served: Served) -> None:
    assert run(served, "rename", satellite="kitchen-speaker") == {"heading": "Another name"}


# ------------------------------------------------------------------ time

def test_a_question_warns_gives_more_time_as_often_as_needed_and_loses_nothing(served: Served, monkeypatch: pytest.MonkeyPatch) -> None:
    begun = time.time()
    monkeypatch.setattr(Clock, "__call__", lambda self: self.now + time.time() - begun)
    monkeypatch.setattr(engine, "CONFIRM_WITHIN_S", 2)
    got = run(served, "time", name="Theo", times=12, wait=400)  # twelve times 0.4 s: more than twice the time there was
    assert got["waits"] and "Theo may now use lights" in got["tells"] and got["hidden_first"]
    assert got["warned"].startswith("This question runs out in 1 seconds") and not got["over_when_warned"]
    assert got["looks"] == 13 and got["extended"].startswith("You have more time") and got["focus"] == "Give me more time"
    assert got["too_late"].startswith("The time was over, so nothing was changed yet") and got["still_open"] and got["confirmed"] == 0 and got["chosen"]
    assert got["done"].startswith("Done: Theo counts as teen") and got["teen"]


@pytest.mark.parametrize("early", [False, True], ids=["", "the timer is early"])
def test_a_question_the_server_no_longer_knows_is_asked_again_and_says_why(served: Served, early: bool) -> None:
    """And the yes counts as soon as its button looks like it."""
    got = run(served, "forgotten", name="Theo", early=early)
    assert got["says"].startswith("That question was no longer open, so nothing was changed") and got["done"].startswith("Done: Theo counts as teen")


def test_more_time_for_a_question_that_changed_shows_the_new_one_and_does_not_stand_on_yes(served: Served) -> None:
    got = run(served, "moved", name="Theo")
    assert got["says"].startswith("Something changed") and "Pantry" in got["tells"] and got["focus"] == "h2"


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("how", ["finger", "key", "held", "reader"])
def test_a_second_press_never_agrees_to_words_that_nobody_can_have_read(served: Served, monkeypatch: pytest.MonkeyPatch, how: str, late: bool) -> None:
    """The question read: keep the record for 5 days. Meanwhile the owner switched the record off, so the same yes would switch it on again."""
    monkeypatch.setattr(engine, "CONFIRM_WITHIN_S", 5 if late else 300)  # long enough for a second to read and a press, on a slow machine too
    home = served[0]
    begun = time.time()
    monkeypatch.setattr(Clock, "__call__", lambda self: self.now + time.time() - begun)
    got = run(served, "twice", how=how, late=late)
    assert got["waits_at_first"] and got["at_once"] == 0  # the first question as well: a double tap on what opens it is no yes
    assert got["waits"] and not got["disabled"]  # it says that it waits, and keeps the focus
    assert (got["second"]["sent"], got["second"]["asks"], got["second"]["focus"]) == (0, True, True) and got["second"]["says"].startswith("These words are new")
    assert got["begun_early"] == 0 and got["usable"] and got["then"] == 1 and got["done"].startswith("Done")
    assert (got["first"], got["word"]) == ("Do it", "Yes, allow it")
    assert home.household["debug"]["save_requests"] and home.household["debug"]["keep_days"] == 5


def test_the_heading_belongs_to_the_question_that_is_open(served: Served) -> None:
    got = run(served, "renamed")
    assert "Kitchen" in got["before"] and "Pantry" in got["heading"] and "Kitchen" not in got["heading"]


def test_more_time_is_a_new_number_for_the_same_question_and_the_old_one_is_void(home: Home, page: Page) -> None:
    args = {"name": "Theo", "role": "teen"}
    before, numbers = home.files(), []
    for _ in range(11):
        numbers.append(page.op("people.change", args, look=True)["question"]["number"])
        home.clock.now += engine.CONFIRM_WITHIN_S - 1
    assert len(set(numbers)) == 11
    assert page.refused("people.change", args, confirm=numbers[-2])["code"] == "confirm_expired"  # void, and not only too old: see below
    assert page.refused("people.change", {**args, "role": "adult"}, confirm=numbers[-1])["code"] == "changed_meanwhile"  # it stands for one content
    assert page.refused("people.change", args, confirm=numbers[-1])["code"] == "confirm_expired"  # and for one try
    old, new = (page.op("people.change", args, look=True)["question"]["number"] for _ in range(2))
    assert page.refused("people.change", args, confirm=old)["code"] == "confirm_expired"
    assert home.files() == before
    home.clock.now += engine.CONFIRM_WITHIN_S - 1
    assert page.op("people.change", args, confirm=new)["status"] == "done"


def test_asking_again_leaves_the_questions_of_others_alone(home: Home, page: Page) -> None:
    args = {"name": "Theo", "role": "teen"}
    other = home.owner()
    mine = page.op("people.change", args, look=True)["question"]["number"]
    for who, what in ((other, args), (page, {**args, "name": "Ida", "role": "adult"})):
        who.op("people.change", what, look=True)
    assert page.op("people.change", args, confirm=mine)["status"] == "done"


def test_no_caller_can_push_out_the_question_of_another(home: Home, page: Page) -> None:
    args = {"name": "Theo", "role": "teen"}
    mine = page.op("people.change", args, look=True)["question"]["number"]
    app = Page(home, page.do("admin.let_in", {"name": "A busy app", "groups": ["people"]})["token"])
    first = app.op("people.change", {"name": "Ida", "style": "0"}, look=True)["question"]["number"]
    for n in range(1, 210):
        app.op("people.change", {"name": "Ida", "style": str(n)}, look=True)
    assert len(home.engine._waiting) <= engine.MOST_WAITING + 1
    assert app.refused("people.change", {"name": "Ida", "style": "0"}, confirm=first)["code"] == "confirm_expired"
    assert page.op("people.change", args, confirm=mine)["status"] == "done"


# ------------------------------------------------------------------ errors, and a line that is cut

def test_after_an_error_or_no_answer_the_page_shows_what_is_so(served: Served) -> None:
    got = run(served, "failed")
    assert len(got) == 12 and [g for g in got if not g["right"] or not g["focus"]] == []
    for g in got:
        assert g["says"].startswith({"500": "✕Something went wrong", "gone": "" if g["when"] == "look" else "✕The answer did not arrive"}[g["how"]]), g


@pytest.mark.parametrize(("silent", "dialog"), [(False, False), (False, True), (True, False)])
def test_what_was_done_without_an_answer_is_shown_when_the_line_is_back(served: Served, silent: bool, dialog: bool) -> None:
    got = run(served, "lost", silent=silent, dialog=dialog)
    assert got["down"] == {"teen": False, "text": "half a thought", "banner": True} and "nobody knows yet whether it was done" in got["says"]
    assert got["up"] == {"teen": True, "text": "half a thought", "banner": False} and got["focus"] and got["open"] is dialog


def test_a_read_that_never_arrives_is_not_asked_for_without_a_pause(served: Served) -> None:
    got = run(served, "part", ms=7000)
    assert 2 <= got["asked"] <= 2 * (got["ms"] // 2900 + 1)  # it goes on trying, about every three seconds


def test_offline_warning_stays_during_recovery_debounce(served: Served) -> None:
    got = run(served, "debounce", name="Theo")
    assert got["during"] == {"banner": True}
    assert got["after"] == {"banner": False}


def test_a_new_drawing_keeps_what_was_typed_and_opened_and_opens_nothing_else(served: Served) -> None:
    got = run(served, "again")
    assert got["new_drawing"] and got["texts"] == ["Bedroom lamp", "bedroom", "x.local"]
    assert got["entries"] >= 4 and got["open"] == [got["key"]] and got["focus"] == got["key"]


# ------------------------------------------------------------------ sheets, errors, names

OPENERS = [("/activity", "wrong "), *(("/models", k) for k in ("edit chat", "edit second", "edit decision", "edit home", "edit hearing", "edit speaking", "key HA_TOKEN", "new key", "drop HA_TOKEN")),
           ("/settings", "let in"), ("/people/Theo", "voice kitchen"), ("/", "more")]


def test_every_sheet_can_be_closed_and_gives_the_focus_back(served: Served) -> None:
    for s in run(served, "sheets", openers=OPENERS):
        assert (s["close"], s["inside"], s["back"], s["gone"]) == (1, True, True, True) and s["words"], s


def test_what_is_wrong_is_said_at_the_field(served: Served) -> None:
    code, twice, short = run(served, "door")
    assert [s["focus"] for s in (code, twice, short)] == [0, 2, 1]
    for s, words in ((code, "That is not the code"), (twice, "not the same"), (short, "at least 10")):
        at = s["fields"][s["focus"]]
        assert at[0] == "true" and words in at[1] and [f[0] for f in s["fields"]].count("true") == 1, s


def test_a_refusal_stays_in_the_form_with_what_was_typed(served: Served) -> None:
    got = run(served, "refused")
    assert (got["value"], got["invalid"]) == ("9999", "true") and "between 1 and 365" in got["says"]


def unspoken(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Without a name, or with one that does not start with the words that can be seen (an arrow is no word)."""
    return [c for c in controls if not c["name"] or (re.search(r"\w", c["seen"]) and not c["name"].startswith(c["seen"]) and c["name"] != "On My Say-So, home")]


def test_every_control_has_a_name_that_starts_with_its_words(served: Served, tmp_path: Path) -> None:
    paths = ["/", "/rooms", "/rooms/kitchen-speaker", "/rooms/new", "/people", "/people/Theo", "/people/new", "/activity", "/skills", "/behaviour", "/devices", "/privacy", "/models", "/history", "/settings", "/settings/file"]
    controls = run(served, "names", paths=paths)
    assert len(controls) > 400 and unspoken(controls) == []
    switches = [c["name"] for c in controls if c["path"] == "/skills" and c["role"] == "switch"]
    assert len(switches) >= 4 and len(set(switches)) == len(switches) and "Lights and devices" in switches
    for path in paths:  # two switches with one name are none
        here = [c["name"] for c in controls if c["path"] == path and c["role"] == "switch"]
        assert len(set(here)) == len(here), path
    hidden = re.findall(r"[^{}]*\.switch-words[^{}]*\{([^}]*)\}", (STATIC / "style.css").read_text())
    assert hidden and not any("display: none" in rule or "visibility" in rule for rule in hidden)  # that takes the name away as well


def test_a_name_without_the_words_would_be_caught(served: Served, tmp_path: Path) -> None:
    page = broken(tmp_path, "ui.js", "about ? `${words}: ${about}` : label", "about || label")
    assert unspoken(run(served, "names", page, paths=["/models"]))


@pytest.mark.parametrize(("sound", "says"), [("saved", "Last sound written"), ("none", "No sound has been written yet."),
                                             ("missing", "The recording folder was not found on this computer."),
                                             ("unknown", "This page cannot see the recording folder")])
def test_the_page_of_a_satellite_that_records_says_what_was_written(served: Served, monkeypatch: pytest.MonkeyPatch, sound: str, says: str) -> None:
    home, _ = served
    file = home.folder / "satellites" / "kitchen-speaker.toml"
    file.write_text(file.read_text() + '\n[recording]\nenabled = true\nconsent = true\ndir = "/nowhere"\n')
    told = home.live.satellites
    monkeypatch.setattr(home.live, "satellites", lambda ids: {i: {**s, "sound": sound, "last_sound": 1_000_000.0 if sound == "saved" else None, "last_seen": 1_000_000.0}
                                                              for i, s in told(ids).items()})
    text = run(served, "look", path="/rooms/kitchen-speaker")["text"]
    assert "Last turn heard" in text and says in text
