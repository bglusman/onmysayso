"""Every screen and every sheet for somebody who does not see it, uses only the keys, or makes it four times as large. axe-core finds what a program can
find (WCAG 2.2, A and AA); the walk with the Tab key finds what is not reached, not seen or covered. What is heard is not here: that needs people."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest
from axe_playwright_python.sync_playwright import Axe
from browser_rig import DESKTOP, PASSWORD, PHONE, House, Visitor
from playwright.sync_api import expect

Visit = Callable[..., Visitor]
SCREENS = ["/", "/rooms", "/rooms/kitchen-speaker", "/rooms/office-mac", "/rooms/new", "/people", "/people/Theo", "/people/Maya", "/people/new", "/activity", "/skills", "/behaviour", "/behaviour/turn_access",
           "/devices", "/privacy", "/models", "/history", "/settings", "/settings/file"]
SHEETS = [("/activity", "wrong"), *(("/models", k) for k in ("edit chat", "edit second", "edit decision", "edit home", "edit hearing", "key HA_TOKEN", "new key", "drop HA_TOKEN")), ("/settings", "let in"),
          ("/people/Theo", "role teen"), ("/people/Theo", "remove"), ("/behaviour/unsure_wake", "rule quiet")]
LARGE = (320, 256)  # a window of 1280 x 1024 at 400 %
TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]

STEP = """() => {
  const e = document.activeElement;
  if (!e || e === document.body || e === document.documentElement) return null;
  const parse = (c) => { const m = c.match(/[\\d.]+/g).map(Number); return { rgb: m.slice(0, 3), a: m[3] ?? 1 }; };
  const light = ([r, g, b]) => { const f = (v) => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
  const behind = (x) => { for (; x; x = x.parentElement) { const c = parse(getComputedStyle(x).backgroundColor); if (c.a > .5) return c.rgb; } return [255, 255, 255]; };
  const option = e.closest(".option"), ring = option && getComputedStyle(option).outlineStyle !== "none" ? option : e, s = getComputedStyle(ring);
  const over = (fg, bg) => fg.rgb.map((v, i) => v * fg.a + bg[i] * (1 - fg.a));
  const fg = parse(s.outlineColor), bg = behind(parseFloat(s.outlineOffset) < 0 ? ring : ring.parentElement);
  const a = light(over(fg, bg)), b = light(bg), box = ring.getBoundingClientRect();
  const seen = [[.5, .5], [.05, .1], [.95, .1], [.05, .9], [.95, .9]].some(([x, y]) => { const hit = document.elementFromPoint(box.left + box.width * x, box.top + box.height * y); return hit && (ring.contains(hit) || hit.contains(ring)); });
  const again = "walked" in e.dataset; e.dataset.walked = "";
  return { again, name: (e.getAttribute("aria-label") || e.textContent || e.dataset.key || e.tagName).trim().slice(0, 50), ring: s.outlineStyle !== "none" && parseFloat(s.outlineWidth) >= 2 && fg.a > 0 && (Math.max(a, b) + .05) / (Math.min(a, b) + .05) >= 3, seen };
}"""
MISSED = """() => [...document.querySelectorAll("a[href],button,input,select,textarea,summary")].filter((e) => e.checkVisibility() && !e.disabled && !("walked" in e.dataset) && e.tabIndex >= 0
  && !e.closest("dialog:not([open])") && !(document.querySelector("dialog[open]") && !e.closest("dialog")) && !(e.type === "radio" && !e.checked)).map((e) => (e.getAttribute("aria-label") || e.textContent || e.tagName).trim().slice(0, 50))"""
SMALL = """() => [...document.querySelectorAll("a[href],button,select,summary")].filter((e) => e.checkVisibility() && !e.matches(".skip") && !(getComputedStyle(e).display === "inline" && e.closest("p,li,dd,td"))).map((e) => [e.textContent.trim().slice(0, 40), e.getBoundingClientRect()])
  .filter(([, b]) => b.width < 24 || b.height < 24).map(([t]) => t)"""


def found_by_axe(me: Visitor, axe: Any) -> list[str]:
    return [f"{v['id']}: {v['nodes'][0]['target']} ({len(v['nodes'])})" for v in axe.run(me.page, options={"runOnly": TAGS, "resultTypes": ["violations"]}).response["violations"]]


def walk(me: Visitor) -> list[str]:
    """Tab through everything once. What is wrong on the way."""
    wrong, steps, ends = [], 0, 0
    me.page.evaluate("() => { document.querySelectorAll('[data-walked]').forEach((e) => delete e.dataset.walked); if (!document.querySelector('dialog[open]')) { document.activeElement.blur(); scrollTo(0, 0); } }")
    while steps < 200:
        me.page.keyboard.press("Tab")
        at = me.page.evaluate(STEP)
        if at is None and ends < 2:  # past the last control it goes to the browser itself, and then to the first one
            ends += 1
            continue
        if at is None or at["again"]:
            break
        steps += 1
        wrong += [f"{what}: {at['name']}" for what, bad in (("its focus cannot be seen", not at["ring"]), ("it is covered", not at["seen"])) if bad]
    missed = me.page.evaluate(MISSED)
    return [*wrong, *(f"never reached: {m}" for m in missed), *([] if steps > 2 else ["a trap, or nothing to reach"])]


@pytest.mark.parametrize(("size", "look", "scheme"), [(DESKTOP, "compact", "light"), (DESKTOP, "compact", "dark"), (DESKTOP, "roomy", "dark"), (PHONE, "roomy", "light"), (PHONE, "compact", "dark"), (LARGE, "roomy", "light")],
                         ids=lambda v: v if isinstance(v, str) else f"{v[0]}x{v[1]}")
def test_every_screen(houses: Callable[..., House], visit: Visit, size: tuple[int, int], look: str, scheme: str) -> None:
    house, axe, wrong = houses(played=True), Axe(), dict[str, list[str]]()
    me = visit(house.address, size=size, color_scheme=scheme, has_touch=False, is_mobile=False)
    me.context.add_init_script(f"localStorage.setItem('sayso-density', '{look}')")
    me.come("/", house.key())
    house.elsewhere("settings.set_basics", longest_wait_s=21)  # so that there is a history
    for path in SCREENS:
        me.go(path).page.evaluate("document.querySelectorAll('details').forEach((d) => { d.open = true; })")
        expect(me.page.locator(".draft-banner")).to_be_visible()  # it is on every screen, and part of what is looked at here
        sideways = me.page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        wrong[path] = [*found_by_axe(me, axe), *walk(me), *(f"too small: {t}" for t in me.page.evaluate(SMALL)), *(["it scrolls sideways"] if sideways > 0 else [])]
    assert {k: v for k, v in wrong.items() if v} == {}


# Wider than the letters of any computer. Which font there is differs from one to the next, and with it what fits in a line.
WIDE = "const s = new CSSStyleSheet(); s.replaceSync('* { font-family: monospace !important; letter-spacing: .15em !important }'); document.adoptedStyleSheets = [s];"
TOO_WIDE = """() => { const w = document.documentElement.clientWidth; return document.documentElement.scrollWidth <= w ? [] : [...document.querySelectorAll("body *")].filter((e) => e.checkVisibility() && !e.closest(".skip, .sr") && (e.getBoundingClientRect().right > w + 1 || (e.scrollWidth > e.clientWidth + 1 && e.getBoundingClientRect().left + e.scrollWidth > w + 1)))
  .map((e) => `${e.localName}.${e.getAttribute("class")}: ${e.textContent.trim().slice(0, 40)}`).slice(-3).concat("it scrolls sideways"); }"""


@pytest.mark.parametrize("look", ["compact", "roomy"])
@pytest.mark.parametrize("size", [LARGE, PHONE, (700, 900), (960, 900), DESKTOP], ids=lambda s: f"{s[0]}")
def test_long_words_in_wide_letters_push_nothing_sideways(houses: Callable[..., House], visit: Visit, size: tuple[int, int], look: str) -> None:
    house, wrong = houses(played=True), dict[str, list[str]]()
    long = "Donaudampfschifffahrtsgesellschaft"
    house.elsewhere("satellites.rename", satellite="kitchen-speaker", name=long)
    house.elsewhere("people.add", name=long, role="adult", satellites=["kitchen-speaker"])
    me = visit(house.address, size=size, has_touch=False, is_mobile=False)
    me.context.add_init_script(f"{WIDE} localStorage.setItem('sayso-density', '{look}')")
    first = visit(houses().address, size=size, has_touch=False, is_mobile=False)
    first.context.add_init_script(WIDE)
    expect(first.come("/").page.locator("main code")).to_be_visible()
    wrong["before the code"] = first.page.evaluate(TOO_WIDE)
    me.come(f"/#code={house.auth.setup_code}")
    expect(me.page.locator("form")).to_be_visible()
    wrong["the door"] = me.page.evaluate(TOO_WIDE)
    me.come("/", house.key())
    for path in (*SCREENS, f"/people/{long}"):
        me.go(path).page.evaluate("document.querySelectorAll('details').forEach((d) => { d.open = true; })")
        wrong[path] = me.page.evaluate(TOO_WIDE)
    for path, key in SHEETS:
        me.go(path).page.locator(f'main [data-key^="{key}"]').first.click()
        expect(me.sheet).to_be_visible()
        wrong[f"{path} {key}"] = me.sheet.evaluate("(e) => e.scrollWidth > e.clientWidth ? [`the sheet: ${e.scrollWidth} in ${e.clientWidth}`] : []")
        me.page.keyboard.press("Escape")
        expect(me.sheet).to_have_count(0)
    assert {k: v for k, v in wrong.items() if v} == {}


@pytest.mark.parametrize(("size", "scheme"), [(DESKTOP, "light"), (PHONE, "dark")], ids=["desktop", "phone"])
def test_every_sheet(houses: Callable[..., House], visit: Visit, size: tuple[int, int], scheme: str) -> None:
    house, axe, wrong = houses(played=True), Axe(), dict[str, list[str]]()
    me = visit(house.address, size=size, color_scheme=scheme).come("/", house.key())
    for path, key in SHEETS:
        opener = me.go(path).page.locator(f'main [data-key^="{key}"]').first
        opener.click()
        expect(me.sheet).to_be_visible()
        if me.yes.count():
            expect(me.sheet.get_by_role("heading").first).to_be_focused()  # not the yes
            expect(me.yes).to_be_enabled()
        expect(me.sheet.get_by_role("button", name="Close", exact=True)).to_be_visible()
        wrong[f"{path} {key}"] = [*found_by_axe(me, axe), *walk(me)]
        me.page.keyboard.press("Escape")
        expect(me.sheet).to_have_count(0)
        if not me.page.evaluate("document.querySelector('main').contains(document.activeElement)"):
            wrong[f"{path} {key}"].append("the focus is lost when it closes")
    assert {k: v for k, v in wrong.items() if v} == {}


def test_the_door_and_a_new_device(house: House, visit: Visit) -> None:
    axe = Axe()
    me = visit(house.address).come("/")
    expect(me.page.get_by_role("heading", name="Open the one-time code on the computer it runs on")).to_be_visible()
    assert found_by_axe(me, axe) == []  # there is nothing to press yet
    me.come(f"/#code={house.auth.setup_code}")
    expect(me.page.locator("form")).to_be_visible()
    assert found_by_axe(me, axe) == [] and walk(me) == []
    house.key()
    for path in ("/", "/pair"):
        me.come(path)
        expect(me.page.locator("form")).to_be_visible()
        assert found_by_axe(me, axe) == [] and walk(me) == []


def test_what_is_wrong_would_be_found(house: House, visit: Visit) -> None:
    """The checks themselves: a page that is spoiled is not passed."""
    me = visit(house.address).come("/skills", house.key())
    me.page.evaluate("""() => { const s = new CSSStyleSheet(); s.replaceSync('.switch-words { display: none !important } .btn:focus-visible { outline: none !important }'); document.adoptedStyleSheets = [s];
      document.querySelector('main select, main summary').tabIndex = -1; }""")
    assert any(f.startswith("button-name") for f in found_by_axe(me, Axe()))
    assert any(f.startswith("its focus cannot be seen") for f in walk(me))
    me.page.evaluate("() => { const s = new CSSStyleSheet(); s.replaceSync('.btn:focus-visible { outline: 3px solid rgba(0, 0, 0, 0) !important }'); document.adoptedStyleSheets = [s]; }")
    assert any(f.startswith("its focus cannot be seen") for f in walk(me))


# ------------------------------------------------------------------ what axe does not see

LINKS = """() => [...document.querySelectorAll("main a[href]")].map((e) => [(e.getAttribute("aria-label") || e.textContent).trim(), e.getAttribute("href")])"""
LEVELS = """() => [...document.querySelectorAll("main h1, main h2, main h3, main h4, main h5, main h6")].map((e) => +e.tagName[1])"""


def test_links_headings_and_window_titles_say_where_one_is(house: House, visit: Visit) -> None:
    """Links with the same words go to the same place (2.4.4), no heading level is left out, and the window title starts with the word of the menu (2.4.2)."""
    me = visit(house.address).come("/", house.key())
    menu = {"": "Home", **{n.lower(): n for n in ("Rooms", "People", "Activity", "Skills", "Behaviour", "Devices", "Privacy", "Models", "History", "Settings")}}
    wrong = []
    for path in SCREENS:
        me.go(path)
        if not me.page.title().startswith(menu[path.split("/")[1]]):
            wrong.append(f"{path} title: {me.page.title()}")
        places: dict[str, set[str]] = {}
        for name, to in me.page.evaluate(LINKS):
            places.setdefault(name, set()).add(to)
        wrong += [f"{path}: {name!r} goes to {sorted(to)}" for name, to in places.items() if len(to) > 1]
        levels = me.page.evaluate(LEVELS)
        wrong += [f"{path}: h{a} then h{b}" for a, b in zip([0, *levels], levels, strict=False) if b > a + 1]
    assert wrong == []


def test_choosing_in_activity_keeps_the_focus_and_says_how_many(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/activity", house.key())
    heard = me.page.locator("[data-heard]")
    for label, choice in (("Who", "Theo"), ("Where", "kitchen-speaker")):
        box = me.page.get_by_label(label, exact=True)
        box.focus()
        box.select_option(choice)
        me.here("/activity")
        expect(box).to_be_focused()
        expect(box).to_have_value(choice)
        expect(heard).to_have_text(re.compile(r"^(\d+ requests? shown\.|Nothing found\.)$"))
    me.page.get_by_role("button", name="Only what went wrong").click()
    expect(me.page.get_by_role("button", name=re.compile("Only what went wrong"))).to_have_attribute("aria-pressed", "true")
    expect(me.page.get_by_label("Who", exact=True)).to_have_value("Theo")
    expect(heard).not_to_have_text("")


@pytest.mark.no_trace
def test_the_focus_is_somewhere_after_signing_in_and_after_pairing(house: House, visit: Visit) -> None:
    house.key()
    me = visit(house.address).come("/people")
    me.page.get_by_label("Password").fill(PASSWORD)
    me.page.get_by_label("Password").press("Enter")
    expect(me.page.locator("main h1")).to_be_focused()
    me.go("/rooms/new")
    me.page.get_by_role("radio", name=re.compile("^A phone")).check()
    me.button("Go on").click()
    expect(me.page.locator(".steps-bar li").first).to_contain_text("\u2713 done")  # not by colour alone
    me.page.get_by_label("What should it be called?").fill("Robins phone")
    me.button("Go on").click()
    me.button("Go on").click()
    me.button("Make the code").click()
    me.agree()
    device = visit(house.address, size=PHONE, trace=False).come(f"/pair#{me.page.locator('.the-code').inner_text()}")
    device.button("Let it in").click()
    expect(device.page.get_by_role("heading", name="Robins phone is in.")).to_be_focused()


def test_a_code_that_ran_out_is_made_again_without_typing_again(house: House, visit: Visit) -> None:
    """2.2.1: fifteen minutes are over. What was typed is still there, and one press makes a new code."""
    me = visit(house.address).come("/rooms/new", house.key())
    me.button("Go on").click()
    me.page.get_by_label("What should it be called?").fill("Bedroom")
    me.page.get_by_label("Which room is it in?").fill("bedroom")
    me.page.get_by_label("Its name on your network").fill("voice-bedroom.local")
    me.button("Go on").click()
    me.button("Go on").click()
    me.button("Make the code").click()
    me.agree()
    first = me.page.locator(".the-code").inner_text()
    waiting = house._call("satellites.waiting", {}).result["waiting"]
    house.elsewhere("satellites.cancel_code", id=waiting[0]["id"])  # gone, as one whose time is over is
    expect(me.page.locator("#toasts")).to_contain_text("The code was not used in time.")
    expect(me.page.locator(".summary")).to_contain_text("Bedroom")
    me.button("Make the code").click()
    me.agree()
    expect(me.page.locator(".the-code")).not_to_have_text(first)


def test_a_tried_script_is_said_in_one_sentence_and_stays_a_table_on_a_phone(house: House, visit: Visit) -> None:
    me = visit(house.address, size=PHONE).come("/behaviour/unsure_wake", house.key())
    me.page.get_by_text("Write your own").click()
    me.page.get_by_label("The script").fill('function decide(facts)\n    return delegate("builtin", facts)\nend\n')
    me.button("Try it").click()
    said = me.page.locator("main [role=status].sr:not([data-heard])")
    expect(said).to_have_text(re.compile(r"^Tried in \d+ situations\. 0 differ from the built-in rule\.$"))
    assert me.page.locator(".tries[aria-live], .tries [aria-live]").count() == 0
    table = me.page.get_by_role("table", name="What it would do")
    assert table.evaluate("(t) => getComputedStyle(t).display") == "block"  # a phone, where the roles are needed
    for role in ("rowgroup", "row", "columnheader", "rowheader", "cell"):
        assert table.locator(f"[role={role}]").count() > 0, role
