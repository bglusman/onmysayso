"""What went wrong once, or nearly: presses that come too fast for the words under them, and drafts while something else changes."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest
from browser_rig import PHONE, House, Visitor
from household_admin import engine
from playwright.sync_api import Locator, Route, expect

Visit = Callable[..., Visitor]


def settled(me: Visitor) -> bool:
    """After two fast presses: the question is closed, or it could be answered now."""
    return bool(me.until(lambda: me.sheet.count() == 0 or (me.yes.count() and me.yes.is_enabled()), "the question comes to rest"))


def keep_five_days(me: Visitor) -> None:
    """Ask to keep the record for 5 days and not 7, in the settings file."""
    me.go("/settings/file")
    text = me.page.locator("main textarea")
    text.fill(text.input_value().replace('"keep_days": 7', '"keep_days": 5'))
    me.button("Look at the change").click()
    expect(me.yes).to_be_enabled()


@pytest.mark.parametrize("late", [False, True], ids=["open", "time over"])
@pytest.mark.parametrize("size", [PHONE, (360, 740), (412, 915)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_a_double_tap_never_agrees_to_a_question_that_changed(house: House, visit: Visit, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], late: bool) -> None:
    """Somebody read "5 days and not 7". Meanwhile the record was switched off, and the same yes would now switch it on again."""
    monkeypatch.setattr(engine, "CONFIRM_WITHIN_S", 3 if late else 300)
    me = visit(house.address, size=size).come("/", house.key())
    for gap in (250,) if late else (120, 400):
        if not house.doc["debug"]["save_requests"]:
            house.elsewhere("privacy.set_record", on=True)
        keep_five_days(me)
        house.elsewhere("privacy.set_record", on=False)
        if late:
            expect(me.sheet).to_contain_text("The time is over")
        me.twice(me.yes, gap)
        assert settled(me)
        assert house.doc["debug"]["save_requests"] is False and house.doc["debug"]["keep_days"] == 7, gap
        me.leave()


@pytest.mark.parametrize("change", [("privacy.set_record", {"everyone": False}), ("privacy.set_record", {"on": False}), ("models.set_home_assistant", {"practice": True}), ("settings.set_basics", {"longest_wait_s": 25})],
                         ids=lambda c: f"{c[0]} {next(iter(c[1]))}")
def test_a_double_click_never_agrees_to_a_question_that_changed(house: House, visit: Visit, change: tuple[str, dict[str, Any]]) -> None:
    me = visit(house.address).come("/", house.key())
    keep_five_days(me)
    house.elsewhere(change[0], **change[1])
    so = house.files()
    me.twice(me.yes, 150, touch=False)
    assert settled(me) and house.files() == so
    expect(me.sheet).to_contain_text(re.compile("Something changed|These words are new"))
    me.agree()  # and once they are read, a yes is a yes
    assert house.doc["debug"]["keep_days"] == 5


def _chat(me: Visitor) -> Locator:
    me.go("/models").key("edit chat").click()
    me.sheet.get_by_label("Name of the model").fill("another-model")
    return me.sheet.get_by_role("button", name="Look at the change")


def _app(me: Visitor) -> Locator:
    me.go("/settings").key("let in").click()
    me.sheet.get_by_label("What is it?").fill("An app")
    for box in me.sheet.get_by_role("checkbox").all():
        box.check()
    return me.sheet.get_by_role("button", name="Go on")


OPENS: dict[str, Callable[[Visitor], Locator]] = {
    "a model": _chat, "an app": _app, "a right": lambda me: me.go("/people/Maya").page.get_by_role("switch", name=re.compile("^Open locks")),
    "unknown voices": lambda me: me.go("/rooms/kitchen-speaker").page.locator("label", has=me.key("unknown adult")), "goodbye": lambda me: me.go("/people/Theo").key("remove")}
QUESTIONS = {
    "a model": "Chat model: another-model", "an app": "Let this app in?", "a right": "Maya may open locks, garage doors and blinds, and work the alarm",
    "unknown voices": "Unknown voices at Kitchen may do as much as an adult", "goodbye": "Remove Theo"}


@pytest.mark.parametrize("what", OPENS)
def test_a_double_tap_on_what_opens_a_question_does_not_answer_it(house: House, visit: Visit, what: str) -> None:
    """The question appears under the finger. Wherever on the screen the press was, the second one is no yes to words nobody has seen."""
    me = visit(house.address, size=PHONE).come("/", house.key())
    so = house.files()
    for at in ((0.5,) if what in ("a model", "an app") else (0.6, 0.8, 0.9)):
        for gap in ((150, 300) if at == 0.5 else (250,)):
            target = OPENS[what](me)
            target.evaluate("(e, at) => { const b = e.getBoundingClientRect(); scrollBy({ top: b.y + b.height / 2 - innerHeight * at, behavior: 'instant' }); }", at)
            me.page.evaluate("""() => {
              window.__seenQuestions = [];
              const seen = () => document.querySelectorAll('dialog[open] h2').forEach((h) => window.__seenQuestions.push(h.textContent));
              window.__watchQuestion = new MutationObserver(seen);
              window.__watchQuestion.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['open'], characterData: true });
            }""")
            try:
                me.twice(target, gap)
                me.until(lambda: any(QUESTIONS[what] in q for q in me.page.evaluate("() => window.__seenQuestions")), f"the question {QUESTIONS[what]!r} opens")
            finally:
                me.page.evaluate("() => window.__watchQuestion.disconnect()")
            assert settled(me) and me.yeses == 0 and house.files() == so
            if me.sheet.count():
                me.page.keyboard.press("Escape")
            expect(me.sheet).to_have_count(0)


def test_pressing_again_before_the_question_has_come_asks_it_once(house: House, visit: Visit) -> None:
    """On a slow line somebody presses again while nothing has appeared yet. One question opens, and after a no it can be asked again."""
    me = visit(house.address).come("/people/Maya", house.key())
    locks = me.page.get_by_role("switch", name=re.compile("^Open locks"))
    held = list[Route]()
    me.page.route("**/api/v1/people/set_right", lambda r: held.append(r))
    locks.click()
    me.until(lambda: held, "the first press asks")
    locks.click()
    me.page.wait_for_timeout(500)  # long enough for a second request to leave, if there were one
    assert len(held) == 1
    held[0].continue_()
    me.page.unroute_all(behavior="ignoreErrors")
    expect(me.sheet).to_have_count(1)
    me.leave()
    locks.click()
    me.agree()
    expect(locks).to_have_attribute("aria-checked", "true")


def test_enter_held_down_is_one_press(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people/Theo", house.key())
    me.key("remove").focus()
    me.page.keyboard.down("Enter")
    expect(me.sheet).to_be_visible()
    me.yes.focus()
    for _ in range(3):
        me.page.keyboard.down("Enter")  # the same key again, without an up: held
    expect(me.yes).to_be_enabled()
    me.page.keyboard.down("Enter")
    me.page.keyboard.up("Enter")
    expect(me.sheet).to_contain_text("that press did not count")
    assert me.yeses == 0 and house.person("Theo")
    me.page.keyboard.press("Enter")
    me.until(lambda: house.person("Theo") is None, "a new press counts")


# ------------------------------------------------------------------ drafts

@pytest.mark.everywhere
def test_a_draft_belongs_to_one_person_and_outlives_a_no(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people/Theo", house.key())
    words = me.page.get_by_label("In your own words")
    words.fill("slow one for Theo")
    me.key("role teen").click()
    expect(me.sheet).to_be_visible()
    me.leave()
    expect(words).to_have_value("slow one for Theo")
    expect(me.key("role child")).to_be_checked()
    expect(me.key("role child")).to_be_focused()
    me.go("/people/Maya")
    expect(words).to_have_value((house.person("Maya") or {})["style"])


def test_undoing_something_else_keeps_what_is_typed_for_a_new_satellite(house: House, visit: Visit) -> None:
    me = visit(house.address).come("/people/Maya", house.key())
    me.key("ask first").click()
    me.agree()
    me.told("Done")
    me.page.get_by_role("link", name="Rooms", exact=True).first.click()
    me.page.get_by_role("link", name="Add a satellite").click()
    me.button("Go on").click()
    names = me.page.locator("main .wizard input")
    for n, text in enumerate(("Bedroom lamp", "bedroom", "x.local")):
        names.nth(n).fill(text)
    me.button("Undo").click()
    me.told("Undone")
    assert [i.input_value() for i in names.all()] == ["Bedroom lamp", "bedroom", "x.local"]


def test_a_change_elsewhere_opens_and_closes_nothing(house: House, visit: Visit) -> None:
    for n in (21, 22, 23):
        house.elsewhere("settings.set_basics", longest_wait_s=n)
    me = visit(house.address).come("/history", house.key())
    me.page.locator("main summary").nth(1).click()
    house.elsewhere("settings.set_basics", longest_wait_s=24)
    expect(me.page.locator("main summary")).to_have_count(4)
    expect(me.page.locator("main details[open]")).to_have_count(1)
    expect(me.page.locator("main details").nth(2)).to_have_attribute("open", "")
    me.go("/behaviour/turn_access").page.get_by_text("Write your own").click()
    text = me.page.get_by_label("The script")
    text.fill("-- half written")
    me.page.locator('[data-key^="rule "]:not([data-key$="builtin"], [data-key$="own"])').first.click()
    expect(me.sheet).to_be_visible()
    me.leave()
    expect(text).to_have_value("-- half written")
    expect(me.key("rule builtin")).to_be_checked()
