"""The website (site/) for somebody who does not see it, uses only the keys, or makes it larger: every page, every moment of the day and every
slide. As for the admin page (test_for_everybody.py): axe-core and a walk with the Tab key. What is heard is not here: that needs people."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from axe_playwright_python.sync_playwright import Axe
from browser_rig import DESKTOP, PHONE, SITE, SITE_AT, serve_site
from playwright.sync_api import expect
from test_for_everybody import LARGE, SMALL, found_by_axe, walk

PAGES = sorted(f.name for f in SITE.glob("*.html"))
SEEN = "localStorage.setItem('seen-slides', '1')"
SIDEWAYS = "document.documentElement.scrollWidth - document.documentElement.clientWidth"
# WCAG 1.4.12: a reader's own spacing. What is cut off by it is named.
SPACED = """() => { const s = new CSSStyleSheet(); s.replaceSync('* { line-height: 1.5 !important; letter-spacing: .12em !important; word-spacing: .16em !important } p { margin-bottom: 2em !important }');
  document.adoptedStyleSheets = [s]; }"""
CUT = """() => [...document.querySelectorAll("body *")].filter((e) => { const s = getComputedStyle(e); return e.checkVisibility() && !e.closest(".sr, .skip, thead") && s.overflowX !== "visible" && !["auto", "scroll"].includes(s.overflowX)
  && e.scrollWidth > e.clientWidth + 1; }).map((e) => `cut off: ${e.localName} ${e.textContent.trim().slice(0, 40)}`)"""
# Everything a screen reader says by itself, each time it changes.
LISTEN = """() => { window.said = []; for (const e of document.querySelectorAll("[role=status],[role=alert],[aria-live]"))
  new MutationObserver(() => { const words = e.textContent.trim(); if (words) window.said.push(words); }).observe(e, { childList: true, characterData: true, subtree: true }); }"""


@pytest.fixture
def site(browser: Any) -> Iterator[Callable[..., Any]]:
    made, wrong = [], list[str]()

    def come(name: str = "index.html", *, size: tuple[int, int] = DESKTOP, slides: bool = False) -> Any:
        context = browser.new_context(viewport={"width": size[0], "height": size[1]}, reduced_motion="reduce")
        made.append(context)
        serve_site(context)
        if not slides:
            context.add_init_script(SEEN)
        page = context.new_page()
        page.set_default_timeout(15000)
        page.on("pageerror", lambda e: wrong.append(str(e)))
        page.goto(SITE_AT + name)
        return SimpleNamespace(page=page)
    yield come
    for context in made:
        context.close()
    assert wrong == []


def _look(me: Any, axe: Any, keys: bool = True) -> list[str]:
    sideways = me.page.evaluate(SIDEWAYS)
    return [*found_by_axe(me, axe), *(walk(me) if keys else []), *(f"too small: {t}" for t in me.page.evaluate(SMALL)), *(["it scrolls sideways"] if sideways > 0 else [])]


@pytest.mark.parametrize("size", [DESKTOP, PHONE, LARGE], ids=["desktop", "phone", "400-percent"])
def test_every_page(site: Callable[..., Any], size: tuple[int, int]) -> None:
    assert len(PAGES) >= 9
    axe, wrong = Axe(), dict[str, list[str]]()
    for name in PAGES:
        me = site(name, size=size)
        me.page.evaluate("document.querySelectorAll('details').forEach((d) => { d.open = true; })")
        wrong[name] = _look(me, axe)
        me.page.evaluate(SPACED)
        wrong[name] += [*me.page.evaluate(CUT), *(["spaced out, it scrolls sideways"] if me.page.evaluate(SIDEWAYS) > 0 else [])]
    assert {k: v for k, v in wrong.items() if v} == {}


@pytest.mark.parametrize("size", [DESKTOP, PHONE, LARGE], ids=["desktop", "phone", "400-percent"])
def test_every_slide(site: Callable[..., Any], size: tuple[int, int]) -> None:
    me, axe, wrong = site(size=size, slides=True), Axe(), dict[int, list[str]]()
    me.page.evaluate(LISTEN)
    for n in range(1, 6):
        expect(me.page.locator("#sn")).to_have_text(f"{n} of 5")
        # Two buttons are all a slide has, so the walk's "nothing to reach" does not fit here: that both are reached is asked for by name.
        wrong[n] = [w for w in _look(me, axe) if w != "a trap, or nothing to reach"]
        assert me.page.evaluate("['skip', 'on'].every((i) => 'walked' in document.getElementById(i).dataset)")
        me.page.locator("#on").focus()
        me.page.evaluate("window.said = []")
        me.page.keyboard.press("Enter")
        if n < 5:
            expect(me.page.locator("#sn")).to_have_text(f"{n + 1} of 5")
            heard = me.page.evaluate("window.said")
            assert len(heard) == 1 and heard[0].startswith(f"{n + 1} of 5. ") and me.page.locator("#ss").inner_text() in heard[0], heard
    expect(me.page.locator("#slides")).to_be_hidden()
    expect(me.page.locator("#stage")).to_be_focused()
    assert {k: v for k, v in wrong.items() if v} == {}


def test_every_moment_and_person_is_looked_at_and_said_once(site: Callable[..., Any]) -> None:
    me, axe, wrong = site(), Axe(), dict[str, list[str]]()
    page, stops, people = me.page, me.page.locator("#stops button"), me.page.locator("#ppl button")
    page.evaluate(LISTEN)
    assert stops.count() == 9
    for moment in range(stops.count()):
        page.evaluate("window.said = []")
        stops.nth(moment).press("Enter")
        heard = page.evaluate("window.said")
        assert len(heard) == 1 and page.locator("#said").inner_text() in heard[0] and page.locator("#when").inner_text() in heard[0], heard
        wrong[f"moment {moment}"] = found_by_axe(me, axe)
        for who in (1, 2, 0):
            page.evaluate("window.said = []")
            people.nth(who).press("Enter")
            heard = page.evaluate("window.said")
            assert len(heard) == 1 and page.locator("#why").inner_text() in heard[0], heard
            expect(people.nth(who)).to_be_focused()
    # With the arrow keys the focus goes along, and the new moment is said once.
    stops.first.focus()
    page.evaluate("window.said = []")
    page.keyboard.press("ArrowRight")
    expect(stops.nth(0)).to_be_focused()
    assert len(page.evaluate("window.said")) == 1
    assert {k: v for k, v in wrong.items() if v} == {}


def test_what_is_wrong_on_a_page_would_be_found(site: Callable[..., Any]) -> None:
    me = site("rules.html", size=PHONE)
    me.page.evaluate("""() => { document.querySelector('table').removeAttribute('role'); document.documentElement.lang = '';
      const s = new CSSStyleSheet(); s.replaceSync('a:focus-visible { outline: none !important } h1 { width: 900px; overflow: hidden; white-space: nowrap }'); document.adoptedStyleSheets = [s]; }""")
    wrong = _look(me, Axe())
    assert any(w.startswith("html-has-lang") for w in wrong)
    assert any(w.startswith("its focus cannot be seen") for w in wrong)
    assert "it scrolls sideways" in wrong
    me.page.evaluate("() => { const h = document.querySelector('h1'); h.style.cssText = 'width: 40px; white-space: nowrap'; }")
    assert any(w.startswith("cut off") for w in me.page.evaluate(CUT))
