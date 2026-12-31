"""What the page says that somebody may do is what the core does: for every person, room and right, without a script, with one that gives
more, with one that gives less and with one that looks at the moment. The core is asked by its own function, never by this app's."""

from __future__ import annotations

import itertools
import json
import tomllib

import pytest
from admin_rig import Home, Page
from household.gateway import SlotState, SlotView, caps_for
from household.policy import decide_turn
from household_admin.access import SITUATIONS, UNKNOWN, dispatcher
from household_admin.words import CAPS
from onmysayso_voice.speakerid.access import Cap

def script(body: str) -> str:
    return f'function decide(facts)\n local r = delegate("builtin", facts)\n {body}\n return r\nend\n'


SCRIPTS = {
    "none": "",
    "more": script('r.caps = { "local_answer", "timers", "device_control", "locks" }'),
    "less": script('r.caps = { "local_answer", "timers" }'),
    "moment": script('r.caps = { "local_answer", "timers", "device_control" } if facts.playing then r.caps = { "local_answer" } end'),
    "broken": "function decide(facts) return 5 end",
}
EVERYBODY_MAY = {"more": Cap.LOCKS, "less": Cap.TIMERS, "moment": Cap.DEVICE_CONTROL}  # what shows that the script really decided


def use(home: Home, source: str) -> None:
    if source:
        doc = home.household
        (home.folder / "policies" / "turn.lua").write_text(source)
        doc["policy"] = {"dir": "policies", "decisions": {"turn_access": {"engine": "lua", "file": "turn.lua", "delegates": ["builtin"]}}}
        (home.folder / "household.json").write_text(json.dumps(doc))


def core_says(home: Home, person: str, device_id: str, **moment: object) -> Cap:
    """Straight from the core, by the settings files."""
    cfg = home.ws.config()
    device = next(d for d in cfg.devices if d.device_id == device_id)
    facts = {"mode": "normal", **moment}
    if not device.gateway:
        return decide_turn(ceiling=device.ceiling, user=device.user, guest_hint=False, dispatcher=dispatcher(cfg), mode=str(facts["mode"])).access.caps
    spec = next(s for s in device.attested_accounts.values() if s.person == person)
    slot = SlotView("a", SlotState.IDENTIFIED, spec.person, spec.ceiling, caps_for(spec.caps if spec.caps is not None else cfg.gateway.attested_adult_caps, spec.ceiling))
    people = tomllib.loads((home.folder / "satellites" / f"{device_id}.toml").read_text()).get("people", {})
    unknown = person == "Unknown"
    child = person.lower() in people.get("children", [])
    limit = (str(people.get("unknown_ceiling", "restricted")) if unknown else "restricted" if child else None) if people else None
    return decide_turn(ceiling="unknown", user=None, guest_hint=False, speaker=slot, limit=None if limit == "adult" else limit, voice_recognized=not unknown, dispatcher=dispatcher(cfg),
                       mode=str(facts["mode"]), playing=bool(facts.get("playing")), turn_source=str(facts.get("source", "wake"))).access.caps


@pytest.mark.parametrize("which", list(SCRIPTS))
def test_the_page_and_the_core_agree_on_everybody_every_room_and_every_right(home: Home, page: Page, which: str) -> None:
    use(home, SCRIPTS[which])
    if which in EVERYBODY_MAY:
        assert EVERYBODY_MAY[which] in core_says(home, "Theo", "kitchen-speaker") & core_says(home, "Unknown", "kitchen-speaker")
    if which == "less":
        assert core_says(home, "Maya", "kitchen-speaker") == Cap.LOCAL_ANSWER | Cap.TIMERS
    data = page.op("people.list")["result"]
    names = {s["name"]: s["id"] for s in page.op("satellites.list")["result"]["satellites"]}
    rooms = {d["device_id"] for d in home.household["devices"] if d.get("gateway")}
    checked, wrong = 0, []
    for person, right in itertools.product(data["people"], CAPS):
        row = next(r for r in person["rights"] if r["right"] == right)
        places = [w["satellite"] for w in person["where"] if w["satellite"] in rooms] or [w["satellite"] for w in person["where"]]
        for place in places:
            may = Cap[right] in core_says(home, person["name"], place)
            other = {Cap[right] in core_says(home, person["name"], place, playing=p, source=s) for p in (False, True) for s in ("wake", "followup")}
            if (place in {names[n] for n in row["where"]}) != (may or len(other) > 1):
                wrong.append((person["name"], place, right, may, row))
            if which == "moment" and len(other) > 1 and row["answer"] != "depends":
                wrong.append((person["name"], place, right, "depends", row))
            checked += 1
        assert row["allowed"] is (row["answer"] == "yes")
    for unknown, right in itertools.product(data["unknown"], CAPS):
        may = Cap[right] in core_says(home, "Unknown", unknown["satellite"])
        words = CAPS[right][0]
        if (words in unknown["rights"] or (which == "moment" and words in unknown["depends"])) != may:
            wrong.append((UNKNOWN, unknown["satellite"], right, may, unknown))
        checked += 1
    assert checked > 100 and wrong == []
    assert data["own_rule"] is bool(SCRIPTS[which])


def test_a_script_that_looks_at_the_moment_is_told_and_not_guessed(home: Home, page: Page) -> None:
    use(home, SCRIPTS["moment"])
    maya = next(p for p in page.op("people.list")["result"]["people"] if p["name"] == "Maya")
    said = {r["right"]: r["answer"] for r in maya["rights"]}
    assert said["DEVICE_CONTROL"] == said["TIMERS"] == "depends" and said["LOCAL_ANSWER"] == "yes" and said["LOCKS"] == "no"


def test_without_a_script_nothing_depends(page: Page) -> None:
    data = page.op("people.list")["result"]
    assert {r["answer"] for p in data["people"] for r in p["rights"]} == {"yes", "no"} and not any(u["depends"] for u in data["unknown"])
    assert len(SITUATIONS) == 18


def test_what_a_role_never_may_is_never_shown_as_possible(home: Home, page: Page) -> None:
    """Even when somebody writes it into the settings by hand."""
    doc = home.household
    doc["gateway"] = {"attested_adult_caps": "all"}
    (home.folder / "household.json").write_text(json.dumps(doc))
    for person in page.op("people.list")["result"]["people"]:
        for r in person["rights"]:
            if r["answer"] == "yes":
                assert r["possible"] or person["own_devices"], (person["name"], r)
    ida = next(p for p in page.op("people.list")["result"]["people"] if p["name"] == "Ida")
    web = next(r for r in ida["rights"] if r["right"] == "WEB_EGRESS")
    assert web["answer"] == "no" and not web["possible"]
    assert "never may" in page.refused("people.set_right", {"name": "Ida", "right": "WEB_EGRESS", "allowed": True})["message"]


@pytest.mark.parametrize("may", ["restricted", "teen", "adult"])
def test_what_the_page_sets_for_unknown_voices_is_what_they_get(home: Home, page: Page, may: str) -> None:
    if may == "restricted":
        page.do("satellites.set_unknown", {"satellite": "kitchen-speaker", "may": "teen"})
    page.do("satellites.set_unknown", {"satellite": "kitchen-speaker", "may": may})
    assert (Cap.DEVICE_CONTROL in core_says(home, "Unknown", "kitchen-speaker")) is (may != "restricted")
    row = next(u for u in page.op("people.list")["result"]["unknown"] if u["satellite"] == "kitchen-speaker")
    assert row["may"] == may and (CAPS["DEVICE_CONTROL"][0] in row["rights"]) is (may != "restricted")


def test_people_list_reports_close_voices_from_live(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(home.live, "close_voices", lambda: {"kitchen-speaker": {"maya": ["ida"], "ida": ["maya"]}})
    people = {p["name"]: p for p in page.op("people.list")["result"]["people"]}
    assert people["Maya"]["close_to"] == ["Ida"]
    assert people["Ida"]["close_to"] == ["Maya"]
    assert people["Jonas"]["close_to"] == []
    assert people["Theo"]["close_to"] == []
