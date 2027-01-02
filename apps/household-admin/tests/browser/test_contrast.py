"""Every colour pair of the admin page and of the website (site/) as they are drawn: WCAG 2.2 AA, see contrast.py."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from browser_rig import DESKTOP, PHONE, House, Visitor
from contrast import Contrast
from playwright.sync_api import Page, expect
from test_for_everybody import SCREENS, SHEETS

Visit = Callable[..., Visitor]
SITE = Path(__file__).parents[4] / "site"
HOST = "http://site.invalid/"
TONES = ("yes", "some", "no", "hush")
# Every tone the head of a screen can have: which one it has depends on how the house is doing.
TONE = "(tone) => document.querySelectorAll('.stage:not([data-tone=plain])').forEach((e) => e.setAttribute('data-tone', tone))"
OPEN = "() => document.querySelectorAll('details').forEach((d) => { d.open = true; })"


def report(seen: Contrast) -> None:
    """``CONTRAST_REPORT``: a folder for the whole list, with what WCAG does not bind as well."""
    if where := os.environ.get("CONTRAST_REPORT"):
        test = re.sub(r"\W+", "-", os.environ.get("PYTEST_CURRENT_TEST", "contrast").split("::")[-1].split(" ")[0])
        Path(where, f"{test}.txt").write_text("\n".join([*seen.faint(), "-- inactive, not bound --", *seen.faint(exempt=True)]) + "\n")


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize(("size", "look"), [(DESKTOP, "compact"), (DESKTOP, "roomy"), (PHONE, "roomy")], ids=["desktop-compact", "desktop-roomy", "phone"])
def test_every_screen_and_sheet_of_the_admin_page(houses: Callable[..., House], visit: Visit, size: tuple[int, int], look: str, scheme: str) -> None:
    house, seen = houses(played=True), Contrast()
    me = visit(house.address, size=size, color_scheme=scheme, has_touch=False, is_mobile=False)
    me.context.add_init_script(f"localStorage.setItem('sayso-density', '{look}')")
    me.come("/", house.key())
    house.elsewhere("settings.set_basics", longest_wait_s=21)  # a draft, and a history
    for path in SCREENS:
        me.go(path).page.evaluate(OPEN)
        seen.look(me.page, path)
        if me.page.locator(".stage:not([data-tone=plain])").count():
            for tone in TONES:
                me.page.evaluate(TONE, tone)
                seen.look(me.page, f"{path} in {tone}")
    for path, key in SHEETS:
        me.go(path).page.locator(f'main [data-key^="{key}"]').first.click()
        expect(me.sheet).to_be_visible()
        seen.look(me.page, f"{path}, sheet {key}")  # a question: its yes still waits
        if me.yes.count():
            expect(me.yes).to_be_enabled()
            seen.look(me.page, f"{path}, sheet {key}, yes ready")
        me.page.keyboard.press("Escape")
        expect(me.sheet).to_have_count(0)
    report(seen)
    assert seen.looked > 1000
    assert seen.faint() == []


def _message(page: Page, words: str, bad: bool) -> None:
    page.evaluate("""async ([words, bad]) => { const ui = await import("/static/ui.js"); ui.toast(words, { bad, action: ui.button("Undo", () => {}, { kind: "quiet" }) }); }""", [words, bad])


@pytest.mark.no_trace
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_messages_a_lost_line_and_the_door(houses: Callable[..., House], visit: Visit, scheme: str) -> None:
    house, seen = houses(played=True), Contrast()
    first = visit(houses().address, color_scheme=scheme)
    expect(first.come("/").page.locator("main code")).to_be_visible()
    seen.look(first.page, "before the code")
    me = visit(house.address, color_scheme=scheme)
    me.come(f"/#code={house.auth.setup_code}")
    me.page.get_by_label("New password").fill("short")
    me.page.get_by_role("button", name="Set the password").click()
    expect(me.page.locator(".wrong").first).to_be_visible()
    seen.look(me.page, "the door, refused")
    me.come("/", house.key())
    for bad in (False, True):
        _message(me.page, "A made-up message.", bad)
        seen.look(me.page, f"a message, bad={bad}")
    me.go("/behaviour/turn_access").page.evaluate(OPEN)
    me.key("try").click()
    expect(me.page.locator(".tries table, .tries code").first).to_be_visible()
    seen.look(me.page, "a script, tried")
    me.go("/rooms/new").page.get_by_role("radio", name=re.compile("^A phone")).check()
    seen.look(me.page, "a new satellite, what it is")
    me.button("Go on").click()
    me.page.get_by_label("What should it be called?").fill("Robins phone")
    seen.look(me.page, "a new satellite, its name")
    me.button("Go on").click()
    seen.look(me.page, "a new satellite, who")
    me.button("Go on").click()
    seen.look(me.page, "a new satellite, the code to make")
    me.button("Make the code").click()
    me.agree()
    seen.look(me.page, "a new satellite, the code")
    device = visit(house.address, color_scheme=scheme, trace=False).come(f"/pair#{me.page.locator('.the-code').inner_text()}")
    device.button("Let it in").click()
    expect(device.page.get_by_role("heading", name="Robins phone is in.")).to_be_visible()
    seen.look(device.page, "a new device, let in")
    new = visit(house.address, color_scheme=scheme).come("/pair#ABCD-EFGH-JKMN-PQRS")
    expect(new.page.locator("form")).to_be_visible()
    new.page.get_by_label("One-time code").fill("ABCD-EFGH-JKMN-PQRS")
    new.page.get_by_role("button", name="Let it in").click()
    expect(new.page.locator(".wrong").first).to_be_visible()
    seen.look(new.page, "a new device, refused")
    house.line.cut()
    me.page.evaluate("() => { window.SaySoPage.go('/people'); }")  # the page notices when it next wants something
    expect(me.page.locator(".offline")).to_be_visible()
    seen.look(me.page, "the line is lost")
    report(seen)
    assert seen.faint() == []


def _to_the_end_of_a_moment(page: Page, seen: Contrast, scheme: str) -> None:
    stops = page.locator("#stops button")
    for moment in range(stops.count()):
        stops.nth(moment).click()
        for who in range(3):
            page.locator("#ppl button").nth(who).click()
            seen.look(page, f"index.html, {scheme}, moment {moment}, person {who}")


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("size", [DESKTOP, PHONE], ids=["desktop", "phone"])
def test_every_page_of_the_website(browser: Any, size: tuple[int, int], scheme: str) -> None:
    seen = Contrast()
    context = browser.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme=scheme, reduced_motion="reduce")

    def serve(route: Any) -> None:
        """The folder as it is published, and nothing else: no request leaves this machine."""
        url = route.request.url
        file = SITE / (url.removeprefix(HOST).partition("?")[0].partition("#")[0] or "index.html")
        if url.startswith(HOST) and file.is_file():
            route.fulfill(path=file)
        else:
            route.abort()
    context.route("**/*", serve)
    context.add_init_script("localStorage.setItem('seen-slides', '1')")
    page = context.new_page()
    try:
        pages = sorted(SITE.glob("*.html"))
        assert len(pages) >= 9
        for file in pages:
            page.goto(HOST + file.name)
            assert page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--ink')"), f"{file.name} has no style"
            page.evaluate(OPEN)
            seen.look(page, f"{file.name}, {scheme}")
        page.goto(HOST + "index.html")
        _to_the_end_of_a_moment(page, seen, scheme)
        page.locator("#short").click()
        for n in range(5):
            expect(page.locator("#sn")).to_have_text(f"{n + 1} of 5")
            seen.look(page, f"index.html, {scheme}, slide {n + 1}")
            page.locator("#on").click()
    finally:
        context.close()
    report(seen)
    assert seen.looked > 1000
    assert seen.faint() == []


def test_a_faint_pair_would_be_found(house: House, visit: Visit) -> None:
    """The check itself: each kind of fault, made on purpose, is named."""
    me = visit(house.address).come("/skills", house.key())
    good = Contrast()
    good.look(me.page, "as it is")
    assert good.faint() == []
    me.page.evaluate("""() => { const s = new CSSStyleSheet(); s.replaceSync(`.stage .lead { color: #999 !important } .side a:hover { color: #aaa !important }
      .btn:focus-visible, summary:focus-visible { outline-color: #ddd !important } .track { border-color: #ddd !important; background: #fff !important } .knob { background: #ddd !important }
      .side [aria-current] { background: #eee !important; color: #000 !important }`); document.adoptedStyleSheets = [s]; }""")
    spoiled = Contrast()
    spoiled.look(me.page, "spoiled")
    kinds = {line.split(" ")[0] + " " + line.split(" ")[1] for line in spoiled.faint()}
    assert {"text 2.84:1", "focus ring", "edge of", "knob of", "sign of"} <= kinds
    assert any("[spoiled, hover]" in line for line in spoiled.faint())
