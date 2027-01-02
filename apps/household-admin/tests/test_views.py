"""What the operations show: rights worked out by the core, skills described by themselves, private things left out, one-time codes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from household_admin import qr as qr_module
from household_admin import server
from household_admin.core import at_home
from household_admin.access import UNKNOWN, dispatcher, speakers, tools_for, turn
from household_admin.core import PolicySpec, decision_shapes, try_policy
from household_admin.store import Refused
from household_admin.live import RealLive
from household_admin.operations.people import ASKS
from household_admin.rules import BY_NAME, RULES
from household_admin.shapes import problems, thing
from household_admin.words import CAPS, SENSITIVE
from onmysayso_infra.probes import FileStat, HttpOutcome, TcpOutcome
from onmysayso_tools.about import ABOUTS, PLANNED, About, Proof, Switch, abouts
from onmysayso_voice.speakerid.access import HIGH_HARM, Cap
from onmysayso_voice.transport.raw_audio import CallAudioLog, RawAudioCapture

# ------------------------------------------------------------------ skills describe themselves


def uncovered(all_abouts: tuple[About, ...]) -> tuple[set[str], list[str]]:
    """Tools of the core that no skill describes, and tools that are named twice or do not exist."""
    from household.authority import TOOL_CAP

    named = [t for a in all_abouts for t in a.tools]
    return set(TOOL_CAP) - set(named), [t for t in named if t not in TOOL_CAP or named.count(t) > 1]


def test_every_tool_of_the_core_belongs_to_one_skill_that_describes_itself() -> None:
    assert uncovered(ABOUTS) == (set(), [])
    missing, wrong = uncovered((*ABOUTS[1:], About("x", "X", "X.", ("x",), "", Proof.TESTED, ("no_such_tool",))))
    assert missing and wrong == ["no_such_tool"]


# A group of decisions.routes and the skill that describes it, where the two are not named alike.
_DESCRIBED_AS = {"timers": "timers", "lights": "home", "devices": "home", "media": "music"}
# Declared and not yet usable: the core gives the books skill no books_host, so it stands under the planned "reading".
_NOT_CONNECTED = {"books": "reading"}


def test_what_is_built_is_not_called_planned_and_what_is_planned_is_not_built() -> None:
    from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES

    there, planned = {a.name for a in ABOUTS}, {a.name for a in PLANNED}
    for group in BUILTIN_ROUTE_NAMES:
        if group in _NOT_CONNECTED:
            assert _NOT_CONNECTED[group] in planned and group not in there
        else:
            assert _DESCRIBED_AS.get(group, group) in there and group not in planned, group
    assert not there & planned


def test_a_description_is_complete_and_honest() -> None:
    names = [a.name for a in abouts(planned=True)]
    assert len(set(names)) == len(names) and all(a.proof is Proof.PLANNED for a in PLANNED) and not any(a.proof is Proof.PLANNED for a in ABOUTS)
    from onmysayso_tools.tools import BY_NAME as TOOLS
    assert [a.name for a in ABOUTS if any(TOOLS[t].network for t in a.tools if t in TOOLS) and not a.leaves_house] == []
    with pytest.raises(ValueError):
        About("x", "X", "", ("x",), "", Proof.TESTED)
    with pytest.raises(ValueError):
        About("x", "X", "X.", ("x",), "", Proof.PLANNED, ("set_timer",))


@pytest.mark.parametrize(("switch", "settings", "on"), [
    (Switch("a.b", default=False), {}, False), (Switch("a.b", default=False, inside=True), {"a": {}}, True), (Switch("a.b", default=False), {"a": {"b": True}}, True), (Switch("a.b.c", default=False), {"a": {"b": {"c": "none"}}}, False),
    (Switch("p", default=False, section=True), {"p": {}}, True), (Switch("p", default=False, section=True), {}, False)])
def test_a_switch_reads_its_setting(switch: Switch, settings: dict[str, Any], on: bool) -> None:
    assert switch.is_on(settings) is on


@pytest.mark.parametrize("skill", [a.name for a in ABOUTS if a.switch])
def test_every_switch_really_switches_the_skill_in_the_core(home: Home, page: Page, skill: str) -> None:
    about = next(a for a in ABOUTS if a.name == skill)

    def offered() -> bool:
        cfg = home.ws.config()
        return {"home": cfg.ha.home_tool, "music": bool(cfg.media and cfg.media.config.music_backend != "none"), "recipes": cfg.recipes is not None, "programs": cfg.programs is not None}[about.name]
    start = offered()
    page.do("skills.switch", {"skill": skill, "on": not start})
    assert offered() is not start
    page.do("skills.switch", {"skill": skill, "on": start})
    assert offered() is start


@pytest.mark.parametrize("skill", ["lists", "alarms", "reminders", "announce"])
def test_lists_alarms_and_reminders_are_there_unless_the_routes_leave_them_out(home: Home, page: Page, skill: str) -> None:
    def row() -> dict[str, Any]:
        return next(s for s in page.op("skills.list")["result"]["skills"] if s["name"] == skill)

    def routes(value: list[str] | None) -> None:
        household = home.household
        if value is None:
            household["decisions"].pop("routes")
        else:
            household["decisions"]["routes"] = value
        (home.folder / "household.json").write_text(json.dumps(household))

    routes(None)  # what a household has unless it says otherwise
    assert row()["on"] is True and row()["proof"] == "tested"
    routes(["timers", "lights"])
    assert row()["on"] is False and "decisions.routes" in row()["why_not"]
    routes(None)
    household = home.household
    household["decisions"]["router"] = "off"
    (home.folder / "household.json").write_text(json.dumps(household))
    assert row()["on"] is False and "decisions.router in" in row()["why_not"] and "decisions.routes" not in row()["why_not"]


def test_a_word_of_your_own_can_be_for_any_skill_a_real_home_loads(home: Home, page: Page) -> None:
    household = home.household
    household["decisions"].pop("routes")
    (home.folder / "household.json").write_text(json.dumps(household))
    home.engine.live = RealLive(home.ws, core=("127.0.0.1", 9))  # type: ignore[arg-type]
    offered = page.op("skills.list")["result"]["word_skills"]
    assert {"timer_set", "lights", "lists", "alarms", "reminders", "weather_query", "announce"} <= set(offered)
    for name in offered:  # what the page offers is what is taken
        page.do("skills.set_word", {"word": f"my {name}", "skill": name})
    assert page.op("skills.list")["result"]["words"]


# ------------------------------------------------------------------ rights

def test_every_right_of_the_core_has_words() -> None:
    assert set(CAPS) == {c.name for c in Cap if c.name and c is not Cap.NONE}
    assert set(SENSITIVE) == {c.name for c in Cap if c.name and c in HIGH_HARM and c is not Cap.NONE}
    assert {right for _, _, right, _ in ASKS} <= set(CAPS)


def test_the_same_words_get_a_different_answer(page: Page) -> None:
    asks = {a["say"]: {x["who"]: x["answer"] for x in a["answers"]} for a in page.op("people.compare")["result"]["asks"]}
    assert asks["Turn off the kitchen lights."] == {"Maya": "yes", "Jonas": "yes", "Ida": "yes", "Theo": "no", UNKNOWN: "no"}
    assert set(asks["Unlock the front door."].values()) == {"no"} and set(asks["Set a timer for the eggs."].values()) == {"yes"}
    page.do("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True})
    page.do("skills.switch", {"skill": "music", "on": False})
    asks = {a["say"]: {x["who"]: x["answer"] for x in a["answers"]} for a in page.op("people.compare")["result"]["asks"]}
    assert asks["Unlock the front door."]["Jonas"] == "yes" and asks["Unlock the front door."]["Maya"] == "no" and set(asks["Play some jazz."].values()) == {"off"}


def test_a_script_of_the_household_counts_in_what_is_shown(home: Home, page: Page) -> None:
    script = 'function decide(facts)\n  local r = delegate("builtin", facts)\n  if facts.speaker_person == "Jonas" then r.caps = {"timers"} end\n  return r\nend\n'
    page.do("behaviour.set_script", {"decision": "turn_access", "script": script})
    cfg = home.ws.config()
    jonas = next(s for s in speakers(cfg) if s.who == "Jonas")
    assert tools_for(turn(cfg, dispatcher(cfg), jonas)) == {"set_timer", "query_timer", "list_timers", "cancel_timer"}
    answers = {a["say"]: {x["who"]: x["answer"] for x in a["answers"]} for a in page.op("people.compare")["result"]["asks"]}
    assert answers["Turn off the kitchen lights."]["Jonas"] == "no"


def test_privacy_says_which_model_hears_whom(page: Page) -> None:
    def models() -> dict[str, bool]:
        return {w["who"]: w["outside"] for w in page.op("privacy.show")["result"]["who"]}
    def second_ways() -> list[dict[str, Any]]:
        return [w for w in page.op("privacy.show")["result"]["ways"] if "second chat model" in w["why"].lower()]
    assert models() == {"Maya": True, "Jonas": True, "Ida": False, "Theo": False, UNKNOWN: False, "Maya, when it is private": True}  # "private" is from the household
    assert len(second_ways()) == 1 and second_ways()[0]["outside"] is True and "large-online-model" in second_ways()[0]["why"]
    page.do("models.set_second", {"on": False})
    assert not any(models().values())
    assert second_ways() == []
    page.do("models.set_chat", {"address": "https://chat.example.net/v1"})
    assert all(models().values())


def test_a_device_set_to_private_is_shown_to_keep_its_words_from_companies(home: Home) -> None:
    cfg = home.ws.config()
    maya = speakers(cfg)[0]
    assert turn(cfg, dispatcher(cfg), maya, mode="private").hosted_allowed  # said: only the household is kept out
    set_so = replace(cfg, devices=tuple(replace(d, default_mode="private") if d.device_id == maya.device else d for d in cfg.devices))
    assert not turn(set_so, dispatcher(set_so), maya, mode="private").hosted_allowed


# ------------------------------------------------------------------ rules

def test_every_decision_of_the_core_is_explained_and_no_other() -> None:
    assert set(BY_NAME) == {s.name for s in decision_shapes()} and len(BY_NAME) == len(RULES)


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.name)
def test_the_examples_fit_and_every_ready_made_rule_works_and_makes_a_difference(rule: Any) -> None:
    builtin = [try_policy(rule.name, facts).answer for _, facts in rule.situations]
    for pick in rule.choices:
        tries = [try_policy(rule.name, facts, PolicySpec("lua", pick.script, rule.delegates)) for _, facts in rule.situations]
        assert [t.error for t in tries] == [""] * len(tries), pick.id
        assert [t.answer for t in tries] != builtin, f"{pick.id} changes nothing in the examples"


def test_a_script_is_tried_without_being_used(home: Home, page: Page) -> None:
    before = home.files()
    got = page.op("behaviour.try", {"decision": "unsure_wake", "script": 'function decide(f) return {mode="answer"} end'})["result"]
    assert [t["same"] for t in got["tries"]] == [False, False] and got["problem"] == ""
    assert page.op("behaviour.try", {"decision": "unsure_wake", "script": "nonsense"})["result"]["problem"]
    failing = page.op("behaviour.try", {"decision": "unsure_wake", "script": "function decide(f) return f.x.y end"})["result"]["tries"]
    assert all(t["error"] and t["yours"] == {"mode": "silent"} for t in failing)
    own = page.op("behaviour.try", {"decision": "unsure_wake", "script": 'function decide(f) return {mode="ask"} end', "facts": {"in_band": False}})["result"]["tries"]
    assert len(own) == 1 and own[0]["builtin"] == {"mode": "silent"}
    assert home.files() == before


# ------------------------------------------------------------------ what was said

class NoProbes:
    def tcp_connect(self, host: str, port: int, timeout: float) -> TcpOutcome:
        return TcpOutcome(port == 8765, "" if port == 8765 else "refused")

    def http_get(self, url: str, timeout: float) -> HttpOutcome:
        return HttpOutcome(401 if "model-server" in url else None, "timeout")

    tcp_connect_on_host, http_get_on_host = tcp_connect, http_get

    def stat(self, path: str) -> FileStat | None:
        return None

    def process_names(self) -> list[str]:
        return []


@pytest.fixture
def real(home: Home, tmp_path: Path) -> Home:
    """The same folder, looked at the way a real home is."""
    doc = home.household
    doc["state_dir"] = str(tmp_path / "state")
    (home.folder / "household.json").write_text(json.dumps(doc))
    log = tmp_path / "state" / "request-log"
    log.mkdir(parents=True)
    base = {"version": 1, "session_id": "s", "device_id": "kitchen-speaker", "person": "Maya", "reply": "Done.", "outcome": "complete", "tools": ["home_assistant"], "via": "model", "calls": [{"total_ms": 700.0}, {"total_ms": 300.0}]}
    turns = [{**base, "turn_id": "1", "ts": "2027-01-15T07:00:00+00:00", "heard": "ordinary words", "mode": "normal", "private": False},
             {**base, "turn_id": "2", "ts": "2027-01-15T07:01:00+00:00", "heard": "hidden words one", "mode": "private", "private": True},
             {**base, "turn_id": "3", "ts": "2027-01-15T07:02:00+00:00", "heard": "hidden words two", "mode": "normal", "private": True},
             {**base, "turn_id": "4", "ts": "2027-01-15T07:03:00+00:00", "heard": "hidden words three"}]  # from before the core marked them
    (log / "requests-2027-01-15.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns) + "{half a line")
    home.live = home.engine.live = RealLive(home.ws, core=("127.0.0.1", 8765), probes=NoProbes(), clock=home.clock)  # type: ignore[assignment]
    return home


def test_a_private_request_is_never_shown_found_or_marked(real: Home) -> None:
    page = real.owner()
    all_of_it = page.op("activity.list")["result"]
    assert [r["heard"] for r in all_of_it["requests"]] == ["", "", "", "ordinary words"] and all_of_it["private_ones"] == 3
    assert "hidden" not in json.dumps(all_of_it) and all(not r["person"] and not r["satellite"] for r in all_of_it["requests"] if r["private"])
    assert page.op("activity.list", {"search": "hidden"})["result"]["requests"] == []
    assert page.op("activity.list", {"person": "Maya"})["result"]["requests"][0]["ms"] == 1000
    assert page.refused("activity.mark_wrong", {"request": all_of_it["requests"][0]["id"], "note": "x"})["code"] == "not_found"


def test_a_note_keeps_what_was_typed_and_not_what_was_heard(real: Home) -> None:
    page = real.owner()
    page.do("activity.mark_wrong", {"request": page.op("activity.list")["result"]["requests"][-1]["id"], "note": "wrong lamp"})
    assert "ordinary words" not in (real.folder / "admin" / "notes.json").read_text()
    assert [r["note"]["text"] for r in page.op("activity.list", {"wrong": True})["result"]["requests"]] == ["wrong lamp"]


def test_the_record_can_be_deleted(real: Home, tmp_path: Path) -> None:
    page = real.owner()
    (tmp_path / "state" / "request-log" / "keep.txt").write_text("not a record")
    assert page.op("privacy.delete_record")["question"]["says"]
    page.do("privacy.delete_record")
    assert [p.name for p in (tmp_path / "state" / "request-log").iterdir()] == ["keep.txt"] and page.op("activity.list")["result"]["requests"] == []


def test_a_real_home_says_what_it_does_not_know(real: Home) -> None:
    page = real.owner()
    found = page.op("satellites.list")["result"]
    kitchen = next(s for s in found["satellites"] if s["id"] == "kitchen-speaker")
    assert kitchen["state"] == "unknown" and kitchen["muted"] is None and kitchen["last_seen"] and found["gaps"]["mute"]
    assert kitchen["version_state"] == "unknown" and kitchen["version_says"] == "not known"
    assert page.refused("satellites.mute", {"satellite": "kitchen-speaker", "muted": True})["code"] == "not_built"
    services = {s["id"]: s for s in page.op("overview.show")["result"]["services"]}
    assert services["core"]["state"] == "ok" and services["chat"]["state"] == "ok" and services["second"]["state"] == "bad" and services["home"]["next"]
    assert page.op("overview.show")["result"]["state"] == "bad"
    page.do("settings.set_basics", {"language": "German"})
    assert page.op("settings.show")["result"]["waiting"]["core"] and page.do("settings.restarted")["done"] is False
    assert page.op("settings.show")["result"]["waiting"]["core"] is None


# ------------------------------------------------------------------ one-time codes

def test_a_code_works_once_gives_the_key_once_and_the_household_keeps_the_digest(home: Home, page: Page) -> None:
    import hashlib
    before = home.files()
    made = page.do("satellites.add", {"kind": "voice", "name": "Guest room", "room": "Guest room", "room_kind": "private", "owner": "Jonas", "device_address": "127.0.0.1"})
    assert home.files() == before and page.op("satellites.waiting")["result"]["waiting"][0]["name"] == "Guest room"
    device = Page(home)
    got = device.op("satellites.redeem", {"code": made["code"].lower()})["result"]
    entry = next(d for d in home.household["devices"] if d["device_id"] == "guest-room")
    assert entry["token_sha256"] == hashlib.sha256(got["key"].encode()).hexdigest() and got["key"] not in json.dumps(home.files())
    assert not any(got["key"] in p.read_text() for p in home.folder.rglob("*.json"))
    assert (home.folder / "satellites" / "guest-room.toml").read_text() == got["settings"] and 'account = "guest-room-jonas"' in got["settings"]
    assert device.refused("satellites.redeem", {"code": made["code"]})["code"] == "wrong_code"
    assert home.ws.history(1)[0]["by"] == "a new device, with your code"


def test_a_code_ends_after_a_while_and_after_five_wrong_ones(home: Home, page: Page) -> None:
    args = {"kind": "web", "name": "Phone", "owner": "Jonas"}
    code = page.do("satellites.add", args)["code"]
    home.clock.now += 15 * 60 + 1
    assert Page(home).refused("satellites.redeem", {"code": code})["code"] == "wrong_code"
    page = home.owner()
    code = page.do("satellites.add", args)["code"]
    for n in range(5):
        Page(home).post("/api/v1/satellites/redeem", {"code": f"BAD{n}"}, address=f"10.0.1.{n}")
    assert Page(home).refused("satellites.redeem", {"code": code})["code"] == "wrong_code"
    assert page.op("satellites.waiting")["result"]["waiting"] == [] and all(d["device_id"] != "phone" for d in home.household["devices"])


def _read_qr(m: list[list[int]]) -> str:
    """Read a code back, apart from the way it was written: format from the matrix, then mask, zigzag, blocks and check bytes."""
    n = len(m)
    version = (n - 17) // 4
    bits = [m[i if i < 6 else i + 1 if i < 8 else n - 15 + i][8] for i in range(15)]
    info = sum(b << i for i, b in enumerate(bits)) ^ 0x5412
    level, mask = info >> 13, info >> 10 & 7
    assert level == 0
    frame = qr_module._frame(version)
    stream, up, col = [], True, n - 1
    while col > 0:
        col -= col == 6
        for r in (range(n - 1, -1, -1) if up else range(n)):
            for c in (col, col - 1):
                if frame[r][c] is None:
                    stream.append(m[r][c] ^ int(qr_module.MASKS[mask](r, c)))
        up, col = not up, col - 2
    words = [int("".join(map(str, stream[i:i + 8])), 2) for i in range(0, len(stream) // 8 * 8, 8)]
    checks, blocks = qr_module._BLOCKS[version]
    parts: list[list[int]] = [[] for _ in blocks]
    at = iter(words)
    for i in range(max(blocks)):
        for p, size in zip(parts, blocks, strict=True):
            if i < size:
                p.append(next(at))
    ends: list[list[int]] = [[] for _ in blocks]
    for _ in range(checks):
        for e in ends:
            e.append(next(at))
    assert [qr_module.correction(p, checks) for p in parts] == ends
    data = "".join(f"{w:08b}" for p in parts for w in p)
    head = 4 + (8 if version < 10 else 16)
    size = int(data[4:head], 2)
    return bytes(int(data[head + 8 * i:head + 8 * i + 8], 2) for i in range(size)).decode()


@pytest.mark.parametrize("text", ["A", "http://127.0.0.1:8790/pair#ABCD-EFGH", "https://a-long-name.example.org:8790/pair#ABCD-EFGH", "x" * 100, "ä" * 90])
def test_the_picture_of_a_code_can_be_read_back(text: str) -> None:
    assert _read_qr(qr_module.qr(text)) == text


# ------------------------------------------------------------------ the page itself

STATIC = server.STATIC


def test_a_fresh_demo_opens_with_all_well_and_nothing_waiting(home: Home, page: Page) -> None:
    shown = page.op("overview.show")["result"]
    assert shown["state"] == "ok" and shown["headline"] == "All is well at home." and [t for t in shown["todo"] if t["weight"] != "info"] == []
    assert home.ws.waiting() == {"core": None, "satellites": {}} and page.op("history.list")["result"]["changes"] == []
    sats = {s["id"]: s for s in page.op("satellites.list")["result"]["satellites"]}
    assert sats["kitchen-speaker"]["version_says"] == "same version as the core"
    assert sats["kids-room-speaker"]["version_says"] == "older: 31 December 2026"
    assert sats["maya-phone"]["version_says"] == "not known"


def test_compact_is_another_set_of_sizes_and_a_finger_keeps_its_44_pixels() -> None:
    css = re.sub(r"/\*.*?\*/", "", (STATIC / "tokens.css").read_text(), flags=re.S)

    def sizes(block: str) -> dict[str, str]:
        return dict(re.findall(r"--([a-z-]+): ([^;]+);", block))
    roomy = {k: v for k, v in sizes(css.split(":root {")[1].split("}")[0]).items() if k.startswith(("size-", "pad-", "gap", "control", "field", "corner", "bar"))}
    dense, touch = css.split(':root[data-density="compact"] {')[1:3]
    compact = sizes(dense.split("}")[0])
    assert set(compact) == set(roomy) and all(compact[k] != roomy[k] for k in roomy)
    assert compact["control"] == "32px" and "(pointer: coarse)" in dense and sizes(touch.split("}")[0]) == {"control": "44px", "field": "44px"}


def test_the_worker_keeps_every_file_of_the_page_and_nothing_of_the_api() -> None:
    source = (STATIC / "sw.js").read_text()
    kept = set(json.loads("[" + source.split("const FILES = [")[1].split("];")[0].strip().rstrip(",") + "]"))
    there = {f"/static/{p.relative_to(STATIC).as_posix()}" for p in STATIC.rglob("*") if p.is_file() and p.name not in ("index.html", "sw.js", "manifest.webmanifest")}
    assert kept == there | {"/", "/manifest.webmanifest"}
    assert 'url.pathname.startsWith("/api/")) return' in source


def test_the_page_loads_nothing_from_elsewhere_and_writes_no_markup() -> None:
    for file in (p for p in STATIC.rglob("*") if p.suffix in (".js", ".css", ".html", ".webmanifest")):
        text = file.read_text().replace("http://www.w3.org/2000/svg", "")
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "url(http", "@import", "<style", "onclick=\""):
            assert bad not in text, (file.name, bad)
        assert "https://" not in text and "//cdn" not in text, file.name
        # A browser keeps one word for this page: how dense it is.
        assert re.findall(r"(?:local|session)Storage\.\w+\([^)]*\)", text) == (["localStorage.getItem(DENSE)", "localStorage.setItem(DENSE, choice)"] if file.name == "ui.js" else []), file.name


def test_every_screen_has_an_address_of_its_own(page: Page) -> None:
    app = (STATIC / "app.js").read_text()
    screens = {line.split('path: "')[1].split('"')[0] for line in app.splitlines() if '{ path: "' in line}
    assert screens | {"pair"} == set(server.SCREENS)
    for path in ("/", "/people/Maya", "/rooms/new", "/settings/file/kitchen-speaker", "/behaviour/unsure_wake"):
        assert b"app.js" in page.get(path) and page.last_status == 200


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_javascript_parses() -> None:
    for file in sorted(STATIC.rglob("*.js")):
        done = subprocess.run(["node", "--check", "--input-type=module"], input=file.read_text(), capture_output=True, text=True, timeout=30, check=False)
        assert done.returncode == 0, (file.name, done.stderr[-300:])


def test_text_on_a_colour_can_be_read() -> None:
    """Dark ink on every colour, and both inks on their papers: at least 4.5 to 1."""
    css = (STATIC / "tokens.css").read_text()
    light, dark = css.split("@media")[0], css.split(':root[data-theme="dark"]')[1]

    def values(part: str) -> dict[str, str]:
        return dict(re.findall(r"--([a-z-]+): (#[0-9a-f]{3,6});", part))

    def shine(colour: str) -> float:
        c = colour[1:] if len(colour) == 7 else "".join(x * 2 for x in colour[1:])
        rgb = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        r, g, b = (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def contrast(a: str, b: str) -> float:
        x, y = sorted((shine(a), shine(b)), reverse=True)
        return (x + 0.05) / (y + 0.05)
    one = values(light)
    two = one | values(dark)
    assert all(contrast(one["on-colour"], one[c]) >= 4.5 for c in ("yes", "no", "some", "hush"))
    assert all(contrast(t[ink], t[paper]) >= 4.5 for t in (one, two) for ink in ("ink", "soft") for paper in ("paper", "sunk"))
    assert contrast("#ffffff", one["yes"]) < 4.5  # white on green would not do, and this check can tell
    assert (one["ink"], one["paper"], one["yes"], one["no"], one["some"], one["hush"], one["soft"]) == ("#17130f", "#fff", "#19c37d", "#ff5436", "#ffc928", "#8fb4ff", "#5d554d")


# ------------------------------------------------------------------ news

def test_a_change_by_another_road_reaches_an_open_page(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "LOOK_EVERY_S", 0.02)
    token = page.do("admin.let_in", {"name": "A helper", "groups": ["satellites"]})["token"]
    heard: list[str] = []

    async def go() -> None:
        gone = asyncio.Event()

        async def receive() -> dict[str, Any]:
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(event: Any) -> None:
            if event["type"] == "http.response.body":
                heard.append(event["body"].decode())
        scope = {"type": "http", "method": "GET", "path": "/api/v1/events", "query_string": b"", "scheme": "http", "client": ("127.0.0.1", 1),
                 "headers": [(b"host", b"127.0.0.1:8790"), (b"cookie", page.cookie.encode())]}
        stream = asyncio.create_task(home.app(scope, receive, send))
        await asyncio.sleep(0.1)
        await asyncio.to_thread(Page(home, token).do, "satellites.rename", {"satellite": "kitchen-speaker", "name": "Table"})
        for _ in range(200):
            if any("event: change" in h for h in heard):
                break
            await asyncio.sleep(0.02)
        home.auth.sign_out(page.cookie.partition("=")[2])
        home.app._tell("beat", {})
        await asyncio.wait_for(stream, 5)
    asyncio.run(go())
    change = next(h for h in heard if "event: change" in h)
    assert '"by": "A helper"' in change and "Table" in change
    assert "event: bye" in heard[-1]


def test_shapes_say_what_is_wrong_without_repeating_it() -> None:
    shape = thing({"a": {"type": "string", "maxLength": 3}, "b": {"type": ["number", "null"], "minimum": 0}}, needs=("a",))
    assert problems(shape, {"a": "x", "b": None}) == [] and problems(shape, {"a": "x", "b": 2}) == []
    for bad in ({}, {"a": 1}, {"a": "secret"}, {"a": "x", "b": -1}, {"a": "x", "b": True}, {"a": "x", "c": 1}):
        found = problems(shape, bad)
        assert found and "secret" not in " ".join(found), bad


# ------------------------------------------------------------------ at home or outside

def test_at_home_follows_from_the_address() -> None:
    for inside in ("https://api.example.com/v1", "tcp://speech.example.org:10300", "", "nonsense"):
        assert not at_home(inside), inside
    for inside in ("http://127.0.0.1:8000", "http://localhost", "tcp://nas:10300", "http://x.invalid"):
        assert at_home(inside), inside


def test_a_speech_server_outside_the_house_is_called_that(home: Home, page: Page) -> None:
    before = page.op("privacy.show")["result"]
    assert before["sound_at_home"] and [w["to"] for w in before["ways"] if w["what"].startswith("The sound")] == ["speech-server.invalid, at home"]
    asked = page.op("models.set_speech", {"satellite": "kitchen-speaker", "hearing": "speech.example.org:10300"})
    assert any("speech.example.org:10300, outside your home" in w for w in asked["question"]["widens"])
    page.do("models.set_speech", {"satellite": "kitchen-speaker", "hearing": "speech.example.org:10300"})
    after = page.op("privacy.show")["result"]
    assert {w["to"]: w["outside"] for w in after["ways"] if w["what"].startswith("The sound")} == {"speech.example.org, online": True, "speech-server.invalid, at home": False}
    assert not after["sound_at_home"] and next(s for s in page.op("models.list")["result"]["slots"] if s["id"] == "hearing")["outside"]


def test_every_row_about_an_address_is_worked_out_from_it(home: Home, page: Page) -> None:
    doc = home.household
    doc["ha"]["url"] = "https://home.example.com"
    doc["llm"]["url"] = "https://chat.example.com/v1"
    doc["decisions"] |= {"router": "local", "local": {"url": "https://decide.example.com/v1", "model": "m", "private_capable": True}}
    doc["mcp"] = {"servers": [{"name": "calendar", "url": "https://mcp.example.com/mcp", "outside": False, "tools": {"look": {}}}]}
    (home.folder / "household.json").write_text(json.dumps(doc))
    assert page.op("settings.show")["result"]["problem"] == ""
    ways = page.op("privacy.show")["result"]["ways"]
    for host in ("home", "chat", "decide", "mcp"):
        assert [(w["outside"], "at home" in w["to"]) for w in ways if f"{host}.example.com" in w["to"]] == [(True, False)], host
    assert {s["id"] for s in page.op("models.list")["result"]["slots"] if s["outside"]} >= {"home", "chat", "decision"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root may look everywhere")
def test_a_core_whose_folder_is_closed_to_this_page_is_no_crash_and_no_empty_record(real: Home, tmp_path: Path) -> None:
    """At home the page runs as a user of its own and may not look into the core's folder: every page still opens and says so."""
    page = real.owner()
    closed_parent = tmp_path / "private"
    real_state = closed_parent / "onmysayso"
    (real_state / "requests").mkdir(parents=True)
    state_link = tmp_path / "state"
    if state_link.exists():
        import shutil
        shutil.rmtree(state_link)
    state_link.symlink_to(real_state)
    profiles = closed_parent / "profiles.json"
    profiles.write_text("{}")
    sat_file = real.folder / "satellites" / "kitchen-speaker.toml"
    from household_admin.files import set_toml
    sat_file.write_text(set_toml(sat_file.read_text(), {("people", "profiles"): str(profiles)}))
    closed_parent.chmod(0)
    try:
        for name in ("overview.show", "satellites.list", "privacy.show", "activity.list"):
            page.op(name)
            assert page.last_status == 200, name
        nothing = page.op("activity.list")["result"]
        assert nothing["requests"] == [] and "may not open" in json.dumps(nothing)
        kept = page.op("privacy.show")["result"]["kept"]
        assert [k["bytes"] for k in kept] == [None, None, None] and all("may not open" in k["says"] and not k["can_delete"] for k in kept)
        sats = page.op("satellites.list")["result"]["satellites"]
        assert sats and all("may not open" in s["says"] and s["last_seen"] is None for s in sats)
        assert real.live.voices() == {}
        with pytest.raises(Refused, match="nothing was deleted"):
            real.live.delete_activity()
    finally:
        closed_parent.chmod(0o700)


def test_satellite_speaking_for_unlisted_account_is_reported(home: Home) -> None:
    from household_admin.store import Workspace

    draft = home.ws.current().draft
    sat_text = draft.satellites["kitchen-speaker"]
    draft.satellites["kitchen-speaker"] = sat_text.replace(
        'unknown = "kitchen-speaker-unknown"',
        'unknown = "@ghost:example.org"',
        1,
    )
    problem = Workspace.satellite_problem(draft, "kitchen-speaker")
    assert "@ghost:example.org" in problem and "does not list" in problem


def test_music_assistant_warning_is_shown_when_configured(home: Home, page: Page) -> None:
    doc = dict(home.household)
    doc["media"] = {
        "speakers": {"kitchen": "media_player.kitchen"},
        "default_room": "kitchen",
        "music": {"backend": "none"},
    }
    page.do("settings.write_text", {"text": json.dumps(doc)})
    doc["media"]["music"]["backend"] = "music_assistant"
    asked = page.op("settings.write_text", {"text": json.dumps(doc)})
    assert asked["status"] == "ask", asked
    assert any("services set up in Music Assistant" in w for w in asked["question"]["widens"]), asked["question"]["widens"]


def test_remote_satellites_explain_missing_speech_settings(home: Home) -> None:
    """When satellites live on other computers (no local .toml files), models and overview tell the truth instead of saying none/off."""
    home.live = home.engine.live = RealLive(home.ws, core=("127.0.0.1", 8765), probes=NoProbes(), clock=home.clock)  # type: ignore[assignment]
    sat_dir = home.folder / "satellites"
    saved = {p.name: p.read_text() for p in sat_dir.glob("*.toml")}
    for p in sat_dir.glob("*.toml"):
        p.unlink()
    page = home.owner()

    models = page.op("models.list")["result"]
    assert models["speech"] == []
    for slot_id, phrase in (("hearing", "speech to text"), ("speaking", "voice")):
        slot = next(s for s in models["slots"] if s["id"] == slot_id)
        assert slot["on"] is False and slot["state"] == "unknown"
        assert phrase in slot["says"].lower() and "does not see those settings" in slot["says"]
        assert "Kitchen" in slot["says"] and "Living room" in slot["says"]
        assert "Maya’s phone" not in slot["says"]
        assert not re.search(r"\b(none|not set|not in use|off)\b", f"{slot['says']} {slot['next']}", re.I)

    overview = page.op("overview.show")["result"]
    assert overview["state"] != "warn" or all(t["go"] != "/models" for t in overview["todo"] if t["what"].startswith(("Speech to text", "Voice")))
    for slot_id in ("hearing", "speaking"):
        svc = next(s for s in overview["services"] if s["id"] == slot_id)
        assert svc["state"] == "unknown" and "Kitchen" in svc["says"] and "does not see those settings" in svc["says"]
        assert not re.search(r"\b(none|not set|not in use|off)\b", svc["says"], re.I)

    checks = page.op("settings.checks")["result"]
    for slot_id in ("hearing", "speaking"):
        chk = next(c for c in checks["checks"] if c["id"] == slot_id)
        assert chk["state"] == "unknown"

    # Mixed: one satellite file present here, others remote; plus a broken file that IS here.
    (sat_dir / "kitchen-speaker.toml").write_text(saved["kitchen-speaker.toml"])
    (sat_dir / "office-mac.toml").write_text('[room]\nname = "office"\n')
    home.live._services = (0.0, "", [])  # type: ignore[attr-defined]
    mixed = page.op("models.list")["result"]
    assert [s["satellite"] for s in mixed["speech"]] == ["kitchen-speaker"]
    hearing = next(s for s in mixed["slots"] if s["id"] == "hearing")
    assert hearing["on"] is True and hearing["address"] == "speech-server.invalid:10300"
    assert "Living room" in hearing["next"] and "Kitchen" not in hearing["next"]
    assert "Office Mac" not in hearing["next"]
    mixed_overview = page.op("overview.show")["result"]
    ov_hearing = next(s for s in mixed_overview["services"] if s["id"] == "hearing")
    assert ov_hearing["state"] == "bad" and "Living room" in ov_hearing["next"]


def test_a_satellite_whose_file_is_here_is_seen_also_with_spaces_around_its_id() -> None:
    from household_admin.live import unseen_satellites

    household = {"devices": [{"device_id": " kitchen-speaker ", "gateway": True}, {"device_id": "phone", "gateway": True}, {"device_id": "tablet"}]}
    assert unseen_satellites(household, {"kitchen-speaker": ""}, {"satellites": {}}) == ["Phone"]


def test_the_skills_page_shows_announcements_off_when_home_assistant_alone_speaks(home: Home, page: Page) -> None:
    def on(announce: dict[str, str]) -> bool:
        household = home.household
        household["decisions"].pop("routes", None)
        household["announce"] = announce
        (home.folder / "household.json").write_text(json.dumps(household))
        return next(s for s in page.op("skills.list")["result"]["skills"] if s["name"] == "announce")["on"]

    assert on({}) is True and on({"mode": "ha_only"}) is False


def test_the_skills_page_lists_conversions_and_sums(page: Page) -> None:
    listed = {s["name"]: s for s in page.op("skills.list")["result"]["skills"]}
    assert listed["calculator"]["title"] == "Conversions and sums" and listed["calculator"]["examples"]


def test_a_satellite_that_records_shows_when_sound_was_last_written(real: Home, tmp_path: Path) -> None:
    folder = tmp_path / "calls"
    file = real.folder / "satellites" / "kitchen-speaker.toml"
    page = real.owner()

    def kitchen() -> dict[str, Any]:
        return next(s for s in page.op("satellites.list")["result"]["satellites"] if s["id"] == "kitchen-speaker")

    assert (kitchen()["sound"], kitchen()["last_sound"]) == ("", None)  # not asked to record
    file.write_text(file.read_text() + f'\n[recording]\nenabled = true\nconsent = true\ndir = "{folder}"\n')
    assert kitchen()["sound"] == "missing" and kitchen()["records"] is True
    call = CallAudioLog(str(folder), 16000)
    mic = RawAudioCapture(str(call.path), "maya")
    assert kitchen()["sound"] == "none"
    mic.write(b"\x01\x02" * 100)
    mic.close()
    call.close()
    os.utime(mic.path, (1_000_000, 1_000_000))
    assert (kitchen()["sound"], kitchen()["last_sound"]) == ("saved", 1_000_000)
    shutil.rmtree(folder)
    assert (kitchen()["sound"], kitchen()["last_sound"]) == ("missing", None)
    assert kitchen()["last_seen"] is not None
