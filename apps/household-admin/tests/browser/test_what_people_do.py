"""From start to end, as somebody at home does it: in a real browser, against the real server, with the settings as files on a disk."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from browser_rig import DESKTOP, PASSWORD, PHONE, House, Visitor, body, broken, closed_port, household, wait_for
from playwright.sync_api import Route, expect
from test_changes import starts

Visit = Callable[..., Visitor]
SCREENS = {"Home": "/", "Rooms": "/rooms", "People": "/people", "Activity": "/activity", "Skills": "/skills", "Behaviour": "/behaviour", "Devices": "/devices", "Privacy": "/privacy", "Models": "/models",
           "History": "/history", "Settings": "/settings"}


@contextmanager
def program(folder: Path, port: int, out: Path, *more: str) -> Iterator[Callable[[str], str]]:
    """The program as somebody starts it in a terminal. Gives what stands there."""
    with out.open("w") as terminal:
        runs = subprocess.Popen([sys.executable, "-m", "household_admin", "--folder", str(folder), "--port", str(port), "--core", "127.0.0.1:1", *more], stdout=terminal, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            wait_for(lambda: socket.socket().connect_ex(("127.0.0.1", port)) == 0, "the program", 40)
            yield lambda pattern: wait_for(lambda: runs.poll() is None and re.findall(pattern, out.read_text()), f"{pattern} in the terminal", 40)[-1]
        finally:
            runs.send_signal(signal.SIGTERM)
            assert runs.wait(20) == 0


def one_time_code(folder: Path, *more: str) -> tuple[str, str]:
    """What somebody gets in a shell on the computer it runs on: the code, and the address to open."""
    said = subprocess.run([sys.executable, "-m", "household_admin", "code", "--folder", str(folder), *more], capture_output=True, text=True, timeout=40, check=False)
    assert said.returncode == 0, said.stderr
    return re.findall(r"One-time code: (\S+)", said.stdout)[0], re.findall(r"Open: (\S+)", said.stdout)[0]


# ------------------------------------------------------------------ getting in

@pytest.mark.everywhere
@pytest.mark.no_trace
def test_the_first_start_and_a_forgotten_password(visit: Visit, tmp_path: Path) -> None:
    folder, port = household(tmp_path), closed_port()
    me = visit(f"http://127.0.0.1:{port}")
    with program(folder, port, tmp_path / "terminal-1") as terminal:
        command = terminal(r"To pair, run in a shell on this computer:\s+(household-admin code .*)")
        first, address = one_time_code(folder)
        assert address == f"{me.address}/#code={first}" and first not in (tmp_path / "terminal-1").read_text()  # whoever reads the log is not let in
        me.come("/")
        expect(me.page.get_by_role("heading", name="Open the one-time code on the computer it runs on")).to_be_visible()
        expect(me.page.locator("main code")).to_have_text(command)
        fields = me.page.locator("input[type=password]")
        expect(fields).to_have_count(0)
        assert first not in me.page.content()
        me.page.goto(address)  # in the same tab, where the entrance is open already
        expect(fields).to_have_count(2)
        assert "code" not in me.page.url and first.lower() not in me.page.url.lower(), "the one-time code stayed in the address"
        fields.nth(0).fill(PASSWORD)
        fields.nth(1).fill("something else")
        me.button("Set the password").click()
        expect(me.page.get_by_text("The two passwords are not the same.")).to_be_visible()
        fields.nth(1).fill(PASSWORD)
        me.button("Set the password").click()
        expect(me.page.locator("nav").first).to_be_visible()
        assert PASSWORD not in "".join(p.read_text() for p in (folder / "admin").glob("*.json"))
    with program(folder, port, tmp_path / "terminal-2", "--reset-password") as terminal:
        terminal("To pair")
        old = one_time_code(folder)[0]
        new, address = one_time_code(folder, "--new")
        assert len({first, old, new}) == 3
        me.page.reload()
        expect(me.page.locator("main code")).to_have_text(command)
        me.page.goto(address)
        me.page.get_by_label("One-time code").fill(old)
        for f in (0, 1):
            fields.nth(f).fill("quite another password")
        me.button("Set the password").click()
        expect(me.page.get_by_label("One-time code")).to_have_attribute("aria-invalid", "true")
        me.page.get_by_label("One-time code").fill(new.lower())
        for f in (0, 1):
            fields.nth(f).fill("quite another password")
        me.button("Set the password").click()
        expect(me.page.locator("main h1")).to_be_visible()
        other = visit(me.address).come("/")
        other.page.get_by_label("Password").fill(PASSWORD)
        other.button("Sign in").click()
        expect(other.page.get_by_text("That password is not right.")).to_be_visible()


@pytest.mark.everywhere
def test_signing_in_and_out(house: House, visit: Visit) -> None:
    house.key()
    me = visit(house.address, size=PHONE).come("/people/Theo")
    field = me.page.get_by_label("Password")
    field.fill("not the right one")
    field.press("Enter")
    expect(me.page.get_by_text("That password is not right.")).to_be_visible()
    expect(field).to_be_focused()
    field.fill(PASSWORD)
    me.button("Sign in").click()
    expect(me.page.get_by_role("heading", name="Theo", level=1)).to_be_visible()  # where they wanted to go
    me.button("More").click()
    me.sheet.get_by_role("button", name="Sign out").click()
    expect(field).to_be_visible()
    expect(me.sheet).to_have_count(0)
    me.page.reload()
    expect(field).to_be_visible()
    assert me.context.request.get(house.address + "/api/v1/people/list").status == 401


@pytest.mark.everywhere
@pytest.mark.parametrize("size", [PHONE, DESKTOP], ids=["phone", "desktop"])
def test_every_screen_is_reached_by_the_menu(house: House, visit: Visit, size: tuple[int, int]) -> None:
    me = visit(house.address, size=size).come("/", house.key())
    for name, path in SCREENS.items():
        if size == PHONE and name not in ("Home", "Rooms", "People", "Activity"):
            me.button("More").click()
            me.sheet.get_by_role("link", name=name, exact=True).click()
        else:
            link = me.page.locator("nav:visible").get_by_role("link", name=name, exact=True)
            link.click()
            if size != PHONE:  # the pointer still rests on it: the chosen entry stays readable then too
                expect(link).to_have_css("background-color", me.page.evaluate("() => getComputedStyle(document.querySelector('main')).color"))
        me.here(path)
        expect(me.page.locator("main h1")).to_be_focused()
        assert "did not work" not in me.page.locator("main").inner_text()
    me.page.go_back()
    me.here("/history")


def test_a_session_that_ends_asks_for_the_password_and_leads_back(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people/Maya", house.key())
    house.clock.later = 3 * 3600
    expect(me.page.get_by_label("Password")).to_be_visible()  # the stream says so, without a click
    me.page.get_by_label("Password").fill(PASSWORD)
    me.button("Sign in").click()
    expect(me.page.get_by_role("heading", name="Maya", level=1)).to_be_visible()


# ------------------------------------------------------------------ people, rooms, rules

@pytest.mark.everywhere
def test_somebody_new_who_may_more_and_then_less(house: House, visit: Visit, tmp_path: Path) -> None:
    before = house.files()
    me = visit(house.address).come("/people", house.key())
    me.page.get_by_role("link", name="Add somebody").click()
    me.page.get_by_label("Name").fill("Robin")
    me.page.get_by_role("radio", name=re.compile("^Teen")).check()
    me.button("Add").click()
    me.agree()
    me.here("/people/Robin")
    assert "robin" in house.files()["satellites/kitchen-speaker.toml"]
    starts_like(house, tmp_path)
    me.page.get_by_role("radio", name=re.compile("^Adult")).check()
    expect(me.sheet).to_contain_text("This lets more happen")
    me.agree()
    expect(me.page.get_by_role("radio", name=re.compile("^Adult"))).to_be_checked()
    assert (house.person("Robin") or {})["role"] == "adult"
    locks = me.page.get_by_role("switch", name=re.compile("^Open locks"))
    for wanted in ("true", "false"):
        was = house.files()
        locks.click()
        me.agree()
        expect(locks).to_have_attribute("aria-checked", wanted)
        assert house.files() != was
        assert any(r["allowed"] for r in (house.person("Robin") or {})["rights"] if r["right"] == "LOCKS") is (wanted == "true")
    starts_like(house, tmp_path)
    me.button("Remove Robin").click()
    me.agree()
    me.here("/people")
    assert house.person("Robin") is None and before.keys() == house.files().keys()


@pytest.mark.no_trace
def test_a_new_satellite_gets_its_key_with_a_code(house: House, visit: Visit, tmp_path: Path) -> None:
    me = visit(house.address).come("/rooms/new", house.key())
    me.button("Go on").click()
    me.button("Go on").click()
    expect(me.page.get_by_label("What should it be called?")).to_have_attribute("aria-invalid", "true")
    me.page.get_by_label("What should it be called?").fill("Bedroom")
    me.page.get_by_label("Which room is it in?").fill("bedroom")
    me.page.get_by_label("Its name on your network").fill("voice-bedroom.local")
    me.button("Go on").click()
    me.page.get_by_role("checkbox", name=re.compile("^Maya")).check()
    me.button("Go on").click()
    me.button("Make the code").click()
    me.agree()
    code = me.page.locator(".the-code").inner_text()
    device = visit(house.address, size=PHONE).come(f"/pair#{code}")
    expect(device.page.get_by_label("One-time code")).to_have_value(code)
    device.button("Let it in").click()
    expect(device.page.get_by_role("heading", name="Bedroom is in.")).to_be_visible()
    key = device.page.locator(".copy code").first.inner_text()
    with device.page.expect_download() as saved:
        device.button("Save the settings file").click()
    assert "bedroom" in Path(saved.value.path()).read_text()
    me.here("/rooms")  # the other page saw it and went on by itself
    expect(me.page.get_by_role("link", name="Bedroom", exact=True)).to_be_visible()
    texts = json.dumps(house.files())
    assert "satellites/bedroom" in texts and "voice-bedroom.local" in texts and key not in texts
    starts_like(house, tmp_path)
    late = visit(house.address).come(f"/pair#{code}")
    late.button("Let it in").click()
    expect(late.page.get_by_label("One-time code")).to_have_attribute("aria-invalid", "true")  # it works once


@pytest.mark.everywhere
def test_a_setting_from_the_question_to_the_file_and_back(house: House, visit: Visit, tmp_path: Path) -> None:
    before = house.files()
    me = visit(house.address).come("/settings", house.key())
    wait = me.page.get_by_label("Longest wait, in seconds")
    form = me.page.locator("form", has=wait)
    wait.fill("33")
    form.get_by_role("button", name="Save").click()
    expect(me.sheet).to_contain_text("20")
    expect(me.sheet).to_contain_text("33")
    me.leave()
    expect(wait).to_have_value("33")  # what was typed stays
    assert house.files() == before
    form.get_by_role("button", name="Save").click()
    me.agree()
    me.told("Done")
    assert house.doc["turn_deadline_s"] == 33
    starts_like(house, tmp_path)
    me.button("Undo").click()
    me.told("Undone")
    expect(wait).to_have_value("20")
    assert house.files() == before
    starts_like(house, tmp_path)


def test_a_button_can_be_pressed_again_right_after_a_no(house: House, visit: Visit) -> None:
    """The screen is drawn again after a no. That may take a while, and a press meanwhile is not lost."""
    me = visit(house.address).come("/settings", house.key())
    wait = me.page.get_by_label("Longest wait, in seconds")
    save = me.page.locator("form", has=wait).get_by_role("button", name="Save")
    wait.fill("33")
    save.click()
    expect(me.sheet).to_be_visible()
    held = list[Route]()
    me.page.route("**/api/v1/settings/checks*", lambda r: held.append(r))
    me.leave()
    me.until(lambda: held, "the screen is loaded again")
    save.click()
    expect(me.sheet).to_be_visible()
    for r in list(held):
        r.continue_()
    me.page.unroute_all(behavior="ignoreErrors")
    me.agree()
    assert house.doc["turn_deadline_s"] == 33


def test_a_change_is_taken_back_under_history(house: House, visit: Visit) -> None:
    before = house.files()
    house.elsewhere("satellites.set_listening", satellite="kitchen-speaker", after_answer_s=11)
    assert house.files() != before
    me = visit(house.address).come("/history", house.key())
    me.page.get_by_text("What exactly").first.click()
    expect(me.page.locator("details[open]")).to_contain_text("11")
    me.button(re.compile("^Undo this change")).first.click()
    me.agree()
    expect(me.page.get_by_text("Undone").first).to_be_visible()
    assert house.files() == before


def test_a_script_is_tried_saved_and_refused_when_it_is_broken(house: House, visit: Visit, tmp_path: Path) -> None:
    before = house.files()
    me = visit(house.address).come("/behaviour/unsure_wake", house.key())
    me.page.get_by_text("Write your own").click()
    text = me.page.get_by_label("The script")
    good = 'function decide(facts)\n    return delegate("builtin", facts)\nend\n-- mine\n'
    for bad, wrong in (("function decide(", "Does not work"), ('function decide(f) return {mode="loud"} end', "This script fails for")):
        text.fill(bad)
        me.button("Use this script").click()
        expect(me.page.locator(".tries, #toasts").filter(has_text=re.compile(wrong)).first).to_be_visible()
        expect(me.button("Use this script")).not_to_have_attribute("aria-busy", "true")
        expect(me.sheet).to_have_count(0)
        expect(text).to_have_value(bad)  # and nothing of it is lost
        assert house.files() == before
    text.fill(good)
    me.button("Try it").click()
    expect(me.page.locator(".tries")).to_contain_text("The same")
    assert house.files() == before
    me.button("Use this script").click()
    me.agree()
    expect(me.page.get_by_role("radio", name=re.compile("^Something of your own"))).to_be_checked()
    assert good in house.files().values()
    starts_like(house, tmp_path)
    me.page.get_by_role("radio", name=re.compile("^The built-in rule")).check()
    me.agree()
    expect(me.page.get_by_role("radio", name=re.compile("^The built-in rule"))).to_be_checked()
    assert house.doc == before["household.json"]


# ------------------------------------------------------------------ privacy, keys, apps

def test_the_switches_of_privacy(house: House, visit: Visit, tmp_path: Path) -> None:
    me = visit(house.address, size=PHONE).come("/privacy", house.key())
    record = me.page.get_by_role("switch", name="Write down what is said and answered")
    guests = me.page.get_by_role("switch", name="Also guests and voices it does not know")
    guests.click()
    me.agree()
    expect(guests).to_have_attribute("aria-checked", "false")
    assert house.doc["debug"]["save_everyone"] is False
    days = me.page.get_by_label("Days it is kept")
    days.fill("9999")
    me.page.locator("form", has=days).get_by_role("button", name="Save").click()
    expect(days).to_have_attribute("aria-invalid", "true")
    assert house.doc["debug"]["keep_days"] == 7
    record.click()
    me.agree()
    expect(guests).to_have_count(0)
    assert house.doc["debug"]["save_requests"] is False
    record.click()
    expect(me.sheet).to_contain_text("This lets more happen")
    me.leave()
    expect(record).to_have_attribute("aria-checked", "false")
    assert house.doc["debug"]["save_requests"] is False
    starts_like(house, tmp_path)


@pytest.mark.no_trace
def test_a_key_is_never_shown_again(house: House, visit: Visit, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    secret = "sk-made-up-4c1f9e77aa02"
    me = visit(house.address).come("/models", house.key())
    said = list[str]()
    me.page.on("response", lambda r: said.append(r.url) if "/api/" in r.url and "events" not in r.url else None)
    me.key("key CHAT_MODEL_KEY").click()
    field = me.sheet.get_by_label("The key", exact=True)
    expect(field).to_have_attribute("type", "password")
    field.fill(secret)
    me.sheet.get_by_role("button", name="Store it").click()
    me.told("The key is saved as a draft")
    assert secret in (house.folder / "secrets.env").read_text()
    texts = list[str]()
    for path in (*SCREENS.values(), "/settings/file", "/rooms/kitchen-speaker"):
        me.go(path)
        texts.append(me.page.content())
        texts += me.page.evaluate("[...document.querySelectorAll('input,textarea')].map((e) => e.value)")
    for url in dict.fromkeys(said):  # every read of every screen, asked once more
        texts.append(me.context.request.get(url).text())
    assert len(texts) > 30 and any("CHAT_MODEL_KEY" in t for t in texts)
    texts += [caplog.text, json.dumps(house.files()["household.json"]), *(p.read_text() for p in (house.folder / "admin").rglob("*.json"))]
    assert not any(secret in t for t in texts)


@pytest.mark.no_trace
def test_an_app_comes_in_and_is_shut_out(house: House, visit: Visit) -> None:
    me = visit(house.address, size=PHONE).come("/settings", house.key())
    me.button("Let an app in").click()
    me.sheet.get_by_label("What is it?").fill("A helper")
    me.sheet.get_by_role("checkbox", name="people", exact=True).check()
    me.sheet.get_by_role("button", name="Go on").click()
    me.agree()
    token = me.sheet.locator(".token code").inner_text()
    me.sheet.get_by_role("button", name="Close").click()
    app = visit(house.address)
    call = {"headers": {"Authorization": f"Bearer {token}"}}
    assert app.context.request.get(house.address + "/api/v1/people/list", **call).status == 200
    asks = body(app.context.request.post(house.address + "/api/v1/people/set_right", data={"name": "Maya", "right": "LOCKS", "allowed": True}, **call))
    assert asks["status"] == "ask"
    assert app.context.request.post(house.address + "/api/v1/privacy/set_record", data={"on": False}, **call).status == 403
    assert token not in me.page.content() and token not in (house.folder / "admin" / "access.json").read_text()
    me.button(re.compile("^Shut it out")).click()
    me.told("It is out.")
    assert app.context.request.get(house.address + "/api/v1/people/list", **call).status == 401


def test_a_backup_brings_everything_back(house: House, visit: Visit) -> None:
    before = house.files()
    me = visit(house.address).come("/settings", house.key())
    me.button("Make a backup now").click()
    me.told("Kept.")
    with me.page.expect_download() as copy:
        me.button("Take a copy with you").click()
    assert "made-up-chat-key" not in Path(copy.value.path()).read_text()
    house.elsewhere("people.change", name="Theo", role="teen")
    me.button(re.compile("^Go back to this")).first.click()
    me.agree()
    me.told("Done")
    assert house.files() == before


# ------------------------------------------------------------------ more than one page, and a line that is cut

@pytest.mark.everywhere
def test_two_pages_see_each_other(house: House, visit: Visit) -> None:
    one, two = (visit(house.address, size=s).come("/people/Theo", house.key()) for s in (DESKTOP, PHONE))
    teen, child = (re.compile("^Teen"), re.compile("^Child"))
    one.page.get_by_role("radio", name=teen).check()
    one.agree()
    expect(two.page.get_by_role("radio", name=teen)).to_be_checked()
    two.page.get_by_role("radio", name=child).check()
    expect(two.sheet).to_be_visible()
    one.page.get_by_role("radio", name=child).check()
    one.agree()
    expect(two.yes).to_be_enabled()
    two.yes.click()
    two.told("That is how it is already.")
    expect(two.page.get_by_role("radio", name=child)).to_be_checked()


@pytest.mark.everywhere
def test_a_line_that_is_cut_and_comes_back(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people/Theo", house.key())
    house.line.cut()
    words = me.page.get_by_label("In your own words")
    words.fill("half a thought")
    me.key("role teen").click()
    expect(me.page.get_by_text("SaySo cannot be reached.")).to_be_visible()
    expect(me.key("role child")).to_be_checked()
    house.elsewhere("people.change", name="Theo", role="teen")
    house.line.up = True
    expect(me.key("role teen")).to_be_checked()
    expect(me.page.locator(".offline")).to_be_hidden()
    expect(words).to_have_value("half a thought")


@pytest.mark.everywhere
@pytest.mark.parametrize(("path", "control"), [("/people/Theo", "role teen"), ("/privacy", "record")])
def test_an_answer_that_is_lost_on_the_way(house: House, visit: Visit, path: str, control: str) -> None:
    """The yes is carried out, and the page never hears of it."""
    house.elsewhere("privacy.set_record", on=False)
    me = visit(house.address).come(path, house.key())
    so = (lambda: me.key(control).is_checked()) if control.startswith("role") else (lambda: me.key(control).get_attribute("aria-checked") == "true")
    me.key(control).click()
    house.line.swallow = '"confirm"'
    expect(me.yes).to_be_enabled()
    me.yes.click()
    me.until(house.line.swallowed.is_set, "the yes arrives")
    me.told("nobody knows yet whether it was done")
    me.until(lambda: not so(), "the page goes back to what it last heard")  # the words come first, and then the drawing
    house.line.up = True
    me.until(so, "the page shows what was done")
    assert (house.person("Theo") or {})["role"] == "teen" or house.doc["debug"]["save_requests"]


def test_a_read_that_always_fails_is_not_asked_for_without_a_pause(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people", house.key())
    with broken(me.page, "**/api/v1/settings/checks*"):
        me.page.evaluate("window.SaySoPage.go('/settings')")
        tries = lambda: sum(p.endswith("settings/checks") for _, p in me.asked)
        me.until(lambda: tries() >= 2, "a second try")
        me.asked.clear()
        begun = time.monotonic()
        me.until(lambda: tries() >= 2, "it goes on trying")
        assert time.monotonic() - begun > 2.5 and len(me.asked) < 25  # about every three seconds, and not hundreds of times in one
    expect(me.page.locator("main h1")).to_have_text(re.compile("Something is not right|In good health"))


def test_a_page_of_somebody_else_reads_and_changes_nothing(house: House, visit: Visit, tmp_path: Path) -> None:
    """Another program on the same computer: to the browser its page is of the same site, so the cookie goes along."""
    me = visit(house.address).come("/", house.key())
    so, folder = house.files(), tmp_path / "strange"
    folder.mkdir()
    (folder / "index.html").write_text("<!doctype html><title>made up</title>")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(folder))) as other:
        threading.Thread(target=other.serve_forever, daemon=True).start()
        strange = f"http://127.0.0.1:{other.server_port}/"
        page = me.context.new_page()
        page.goto(strange)
        for path, how in (("people/list", {}), ("privacy/set_record", {"method": "POST", "body": '{"on": false}'})):
            house.served.clear()
            page.evaluate("([to, how]) => { fetch(to, { mode: 'no-cors', credentials: 'include', ...how }).catch(() => {}); }", [f"{house.address}/api/v1/{path}", how])
            asked = me.until(lambda path=path: [s for s in house.served if s[0].endswith(path)], "the request arrives")
            assert asked == [(f"/api/v1/{path}", True, 403)]  # with the cookie, and refused all the same
        other.shutdown()
    assert house.files() == so
    me.wrong = [w for w in me.wrong if strange not in w]  # the way of this test to the strange page itself


def starts_like(house: House, tmp_path: Path) -> None:
    starts(house, tmp_path)  # type: ignore[arg-type]


# ------------------------------------------------------------------ saved is not yet in use

@pytest.mark.everywhere
@pytest.mark.parametrize("size", [PHONE, DESKTOP], ids=["phone", "desktop"])
def test_every_screen_says_that_a_change_is_not_in_use_until_it_is(house: House, visit: Visit, size: tuple[int, int]) -> None:
    me = visit(house.address, size=size).come("/settings", house.key())
    line = me.page.locator(".draft-banner")
    expect(me.page.get_by_text(re.compile("^In use since"))).to_be_visible()
    expect(line).to_be_hidden()
    me.key("games").click()
    me.agree()
    expect(line).to_be_visible()
    expect(me.page.locator("main h1")).to_have_text("Saved here, not in use yet.")
    for path in (*SCREENS.values(), "/people/Theo", "/rooms/new", "/settings/file"):
        me.go(path)
        expect(line).to_be_visible()
        expect(line).to_contain_text("Saved here, not in use yet. To use it, run this on the machine: sudo onmysayso-admin-apply")
        box, main, wide = line.bounding_box(), me.page.locator("main").bounding_box(), me.page.evaluate("[document.documentElement.scrollWidth, innerWidth]")
        assert box and main and wide[0] <= wide[1]
        assert (box["x"], box["width"]) == (main["x"], main["width"]) and abs(box["y"] + box["height"] - main["y"]) <= 1  # right above the screen, and as wide as it
    expect(line.get_by_role("button")).to_have_count(0)  # a person types it: a page that was taken over could copy another one
    me.go("/settings")
    house.apply(restarted=False)
    expect(line).to_be_hidden(timeout=30000)  # it was applied in a terminal, and the open page finds out by itself
    expect(me.page.locator("main h1")).to_have_text("Applied. Waiting for the assistant to restart.")
    house.core_started = ("made-up", house.applied + 1)
    expect(me.page.get_by_text(re.compile("^In use since"))).to_be_visible(timeout=30000)
    me.go("/people")
    expect(line).to_be_hidden()


def test_the_line_about_a_draft_is_read_out_once(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/", house.key())
    me.page.evaluate("""() => { window.heard = 0; new MutationObserver((all) => { window.heard += all.length; }).observe(document.querySelector('.draft-banner'), { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['hidden'] }); }""")
    house.elsewhere("settings.set_basics", longest_wait_s=21)
    line = me.page.locator(".draft-banner")
    expect(line).to_be_visible()
    heard = me.page.evaluate("window.heard")
    for path in ("/people", "/rooms", "/settings", "/"):
        me.go(path)
        expect(line).to_be_visible()
    assert me.page.evaluate("window.heard") == heard > 0
