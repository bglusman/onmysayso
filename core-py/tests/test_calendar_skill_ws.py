"""The read-only calendar skill through the real gateway WebSocket, with a fake Home Assistant and no chat model."""

from __future__ import annotations

import asyncio
import json
import datetime as dt
import sys
import urllib.parse
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from onmysayso_tools import calendar_skill
from onmysayso_tools.builtin_routes import load_builtin_routes
from onmysayso_tools.calendar_skill import (
    CalendarAccessFacts, CalendarSettings, decide_calendar_access, parse_calendar_command,
)
from onmysayso_tools.ha import AllowlistError, HaClient, HaError
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeLLM

ZONE = ZoneInfo("Europe/Paris")
WEDNESDAY = dt.datetime(2027, 3, 10, 8, 0, tzinfo=ZONE)
CALENDARS = [
    {"entity": "calendar.family"},
    {"entity": "calendar.maya", "person": "Maya"},
    {"entity": "calendar.theo", "person": "Theo"},
    {"entity": "calendar.maya_secret", "person": "Maya", "private": True},
]


def _at(day: int, hour: int, minute: int = 0) -> dict[str, str]:
    return {"dateTime": dt.datetime(2027, 3, day, hour, minute, tzinfo=ZONE).isoformat()}


def _event(title: str, start: dict[str, str], end: dict[str, str]) -> dict[str, Any]:
    return {"summary": title, "start": start, "end": end}


EVENTS: dict[str, list[dict[str, Any]]] = {
    "calendar.family": [
        _event("Bin day", {"date": "2027-03-10"}, {"date": "2027-03-11"}),
        _event("Swimming", _at(10, 17), _at(10, 18)),
        _event("Market", _at(11, 9, 30), _at(11, 10)),
        _event("Picnic", {"date": "2027-03-14"}, {"date": "2027-03-15"}),
        _event("Next Monday thing", _at(15, 9), _at(15, 10)),
    ],
    "calendar.maya": [_event("Dentist", _at(10, 9), _at(10, 10))],
    "calendar.theo": [_event("Chess club", _at(10, 16), _at(10, 17))],
    "calendar.maya_secret": [_event("Surprise party", _at(10, 20), _at(10, 21))],
}


class FakeCalendarHa(HaClient):
    """The real client with its one HTTP call replaced: it answers ``GET /api/calendars/<entity>`` and refuses the rest."""

    def __init__(self, events: dict[str, list[dict[str, Any]]] | None = None) -> None:
        super().__init__(url="http://ha.invalid", token="t")
        self.__dict__["events"] = EVENTS if events is None else events
        self.__dict__["requests"] = []
        self.__dict__["broken"] = set()

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.requests.append((method, path))
        url = urllib.parse.urlsplit(path)
        if method != "GET" or body is not None or not url.path.startswith("/api/calendars/"):
            raise HaError("not served by this fake")
        entity = url.path.rsplit("/", 1)[1]
        if entity in self.broken:
            raise HaError("boom", "Home Assistant could not be reached")
        query = urllib.parse.parse_qs(url.query)
        start = dt.datetime.fromisoformat(query["start"][0])
        end = dt.datetime.fromisoformat(query["end"][0])
        assert start.tzinfo is not None and start < end
        return self.events.get(entity, [])

    def read(self) -> list[str]:
        return [urllib.parse.urlsplit(p).path.rsplit("/", 1)[1] for _m, p in self.requests]


class PicksCalendar:
    """Decision model stand-in: picks ``calendar`` whenever it is offered, so the skill's own reader has to hold back."""

    def __init__(self, answers: str = "calendar") -> None:
        self.offered: list[set[str]] = []
        self.answers = answers  # "calendar", "none", or "fails"

    def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]):
        self.offered.append(set(options))
        if self.answers == "fails":
            raise TimeoutError("the decision model did not answer")
        target = self.answers if self.answers in options else "none"
        others = max(1, len(options) - 1)
        return {k: (0.97 if k == target else 0.03 / others) for k in options}, None, 5.0


@pytest.fixture(autouse=True)
def _wednesday(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar_skill, "now_in_zone", lambda _tz: WEDNESDAY)


def _raw(tmp_path: Path, calendars: list[dict[str, Any]] | None) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "timezone": "Europe/Paris",
        "devices": [
            {"device_id": "room-gw", "token_sha256": _sha("gw"), "user": None, "ceiling": "unknown", "gateway": True,
             "attested_accounts": {
                 "@maya:example.org": {"person": "Maya", "ceiling": "adult"},
                 "@theo:example.org": {"person": "Theo", "ceiling": "child"},
                 "@gil:example.org": {"person": "Gil", "ceiling": "guest"},
             }},
            {"device_id": "maya-phone", "token_sha256": _sha("phone"), "user": "Maya", "ceiling": "adult"},
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
        "decisions": {"router": "gemini-decision-2"},
    }
    if calendars is not None:
        raw["skills"] = {"calendar": {"calendars": calendars}}
    return raw


def _converse(
    tmp_path: Path, turns: list[dict[str, Any]], *, calendars: list[dict[str, Any]] | None = CALENDARS,
    ha: FakeCalendarHa | None = None, device: str = "room-gw", in_house: bool = False, llm: FakeLLM | None = None,
    policy_lua: str | None = None, answers: str = "calendar",
) -> tuple[list[str], FakeLLM, FakeCalendarHa, PicksCalendar, Any]:
    llm, ha, picker = llm or FakeLLM(), ha or FakeCalendarHa(), PicksCalendar(answers)
    raw = _raw(tmp_path, calendars)
    if policy_lua is not None:
        (tmp_path / "calendar.lua").write_text(policy_lua)
        raw["policy"] = {"dir": str(tmp_path), "decisions": {"calendar_access": {"engine": "lua", "file": "calendar.lua"}}}
    cfg = build_household_config(parse_config(raw, _config_dir=tmp_path), decision_client=picker)
    cfg.brain._local_llm = llm  # type: ignore[union-attr]
    cfg.brain._ha = ha  # type: ignore[union-attr]
    for place in cfg.brain._places.values():  # type: ignore[union-attr]
        object.__setattr__(place, "ha", ha)
    app = create_app(cfg)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                token = {"room-gw": "gw", "maya-phone": "phone"}[device]
                if in_house:
                    await s.send({"type": "hello", "protocol": 1, "device_id": device, "token": token, "client_kind": "satellite",
                                  "capabilities": {"audio_in": [], "audio_out": [], "notify": []}, "room": "kitchen", "in_house": True})
                    await s.recv()
                else:
                    await s.hello(device, token, room="kitchen" if device == "room-gw" else None)
                for i, turn in enumerate(turns):
                    if account := turn.get("speaker", {}).get("account"):
                        await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.95})
                        await s.recv()
                    await s.send({"type": "turn.start", "turn_id": f"t{i}", "input": "text", **turn})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    return replies, llm, ha, picker, cfg


def _by(account: str, text: str, how: str | None = "voice", **voice: Any) -> dict[str, Any]:
    speaker: dict[str, Any] = {"account": f"@{account}:example.org"}
    if how is not None:
        speaker["voice"] = {"how": how, **voice}
    return {"text": text, "speaker": speaker}


TODAY = ("what's on today", "What is on today?", "whats on today", "hey, what's on today please", "what do we have today",
         "what do I have on today", "do we have anything on today", "is there anything happening today", "anything on today",
         "any appointments today", "what's on the calendar today", "what's on my calendar today", "check the calendar for today",
         "read me my schedule for today", "today's schedule", "what's today's agenda", "what's my day look like today",
         "what's the plan for today", "today what's on", "what have we got on today", "can you tell me what's on today",
         "what am I doing today", "anything on the calendar today", "what's my day look like today", "what does my day look like today",
         "what's today looking like", "do I have any meetings today", "what meetings do I have today")
TOMORROW = ("what's on tomorrow", "and what's on tomorrow", "what is on the calendar tomorrow", "what do we have on tomorrow",
            "do I have anything tomorrow", "anything planned for tomorrow", "are there any events tomorrow", "tomorrow's events",
            "what's happening tomorrow", "could you read the calendar for tomorrow", "what's tomorrow look like",
            "what am I doing tomorrow")
WEEK = ("what's on this week", "what is on this week?", "what's coming up this week", "what do we have on this week",
        "do we have any plans this week", "what does the calendar look like this week", "what does my week look like",
        "what's on for the rest of this week", "what's on the calendar for the week", "show me the calendar for this week", "what's on this week's calendar")

@pytest.mark.parametrize("phrases, when", [(TODAY, "today"), (TOMORROW, "tomorrow"), (WEEK, "week")])
def test_reader_takes_each_phrasing(phrases: tuple[str, ...], when: str) -> None:
    for text in phrases:
        assert parse_calendar_command(text) == {"when": when, "scope": "all"}, text


NOT_OURS = (
    "what's on tv today", "what's on the radio", "what's on", "what's the weather today", "what is on the shopping list today",
    "add dentist to my calendar tomorrow", "delete the dentist from my calendar today", "what's on today and turn on the lamp",
    "what's on Theo's calendar today", "what's on today after five", "what's on next week", "what's on Friday",
    "what's on later today", "what's on today for Sam", "do I have anything with the dentist this week",
    "is the calendar right today", "don't read my calendar today",
)


@pytest.mark.parametrize("text", NOT_OURS)
def test_reader_refuses_what_it_would_only_half_answer(text: str) -> None:
    assert parse_calendar_command(text) is None


@pytest.mark.parametrize("text, when", [("what's on the family calendar today", "today"), ("what's on our shared calendar tomorrow", "tomorrow")])
def test_reader_keeps_the_household_qualifier(text: str, when: str) -> None:
    assert parse_calendar_command(text) == {"when": when, "scope": "household"}


def test_every_phrasing_is_answered_through_the_decision_model_with_no_chat_call(tmp_path: Path) -> None:
    phrases = [*TODAY, *TOMORROW, *WEEK]
    llm, ha, replies, offered = FakeLLM(), FakeCalendarHa(), [], []
    for start in range(0, len(phrases), 15):  # a connection may send only so many messages
        said, _l, _h, picker, _c = _converse(tmp_path / str(start), [_by("maya", t) for t in phrases[start:start + 15]],
                                             calendars=CALENDARS[:1], ha=ha, llm=llm)
        replies += said
        offered += picker.offered
    assert llm.requests == []
    assert len(ha.requests) == len(phrases) and all(m == "GET" for m, _p in ha.requests)
    assert all("calendar" in o for o in offered) and len(offered) == len(phrases)
    for text, reply in zip(phrases, replies, strict=True):
        if text in TODAY:
            assert reply == "Today: Bin day, all day and Swimming at 5 PM.", text
        elif text in TOMORROW:
            assert reply == "Tomorrow: Market at 9:30 AM.", text
        else:
            assert reply == ("Today: Bin day, all day and Swimming at 5 PM. Tomorrow: Market at 9:30 AM. "
                             "Sunday: Picnic, all day."), text


def test_owner_hears_their_own_calendar_and_nobody_elses(tmp_path: Path) -> None:
    replies, llm, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today"), _by("theo", "what's on today")])
    assert "Dentist at 9 AM" in replies[0] and "Chess" not in replies[0]
    assert "Chess club at 4 PM" in replies[1] and "Dentist" not in replies[1] and "Surprise" not in "".join(replies[1:])
    assert llm.requests == []


def test_family_calendar_asked_for_by_name_leaves_out_a_persons(tmp_path: Path) -> None:
    replies, _l, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on the family calendar today")])
    assert ha.read() == ["calendar.family"] and "Dentist" not in replies[0]


@pytest.mark.parametrize("how, extra", [("none", {"why": "not_alike"}), ("short_reply", {}), ("name", {}), ("session", {"alike": False})])
def test_an_unsure_voice_does_not_get_a_persons_calendar(tmp_path: Path, how: str, extra: dict[str, Any]) -> None:
    replies, llm, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today", how, **extra)])
    assert not {"calendar.maya", "calendar.maya_secret"} & set(ha.read())
    assert "Dentist" not in replies[0] and "Surprise" not in replies[0]
    assert llm.requests == []


def test_a_speaker_in_a_room_with_no_voice_check_does_not_get_a_persons_calendar(tmp_path: Path) -> None:
    replies, _l, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today", None)], in_house=True)
    assert ha.read() == ["calendar.family"]
    assert "Swimming" in replies[0] and "not sure enough of your voice" in replies[0]


def test_private_calendar_is_not_read_in_a_shared_room_and_is_on_the_own_device(tmp_path: Path) -> None:
    shared, _l, ha, _p, _c = _converse(tmp_path / "room", [_by("maya", "what's on today")])
    assert "calendar.maya_secret" in ha.read()  # looked at, to know whether to mention it at all
    assert "Surprise" not in shared[0] and "private calendar in a shared room" in shared[0]
    own, _l2, ha2, _p2, _c2 = _converse(tmp_path / "phone", [{"text": "what's on today"}], device="maya-phone")
    assert "Surprise party at 8 PM" in own[0] and "Dentist" in own[0] and "calendar.theo" not in ha2.read()


def test_a_guest_hears_no_calendar(tmp_path: Path) -> None:
    llm = FakeLLM()
    _replies, _llm, ha, picker, _c = _converse(tmp_path, [_by("gil", "what's on today")], llm=llm)
    assert ha.requests == []
    assert all("calendar" not in o for o in picker.offered)


def test_the_household_can_narrow_who_hears_with_a_policy_script(tmp_path: Path) -> None:
    script = 'function decide(facts)\n    return { allowed = false }\nend\n'
    replies, llm, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today")], calendars=CALENDARS[:1], policy_lua=script)
    assert ha.requests == [] and replies == ["I can't read a calendar to you on this turn."] and llm.requests == []


def test_a_broken_policy_script_reads_nothing(tmp_path: Path) -> None:
    replies, _l, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today")], calendars=CALENDARS[:1],
                                        policy_lua='function decide(facts) error("broken") end\n')
    assert ha.requests == [] and "can't read" in replies[0]


def test_a_policy_that_wants_a_yes_first_reads_nothing(tmp_path: Path) -> None:
    script = 'function decide(facts)\n    return { status = "needs_confirmation", confirmation_reason = "ask first" }\nend\n'
    _r, _l, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today")], calendars=CALENDARS[:1], policy_lua=script)
    assert ha.requests == []


@pytest.mark.parametrize("refused_for", [
    {"guest": True}, {"lowered": True}, {"perhaps_the_tv": True}, {"profile": "unknown"}, {"profile": "household"},
])
def test_each_doubt_alone_keeps_even_the_household_calendar_back(refused_for: dict[str, Any]) -> None:
    """Each on an otherwise trusted adult, so that no other rule can hide a missing one."""
    trusted: dict[str, Any] = {"profile": "adult", "lowered": False, "guest": False, "perhaps_the_tv": False, "shared_room": True,
                               "voice_sure": True, "personal": False, "own": False, "private": False}
    assert decide_calendar_access(CalendarAccessFacts(**trusted)).allowed
    assert not decide_calendar_access(CalendarAccessFacts(**{**trusted, **refused_for})).allowed


def test_off_until_a_calendar_is_listed(tmp_path: Path) -> None:
    for name, calendars in (("absent", None), ("empty", [])):
        _r, llm, ha, picker, cfg = _converse(tmp_path / name, [_by("maya", "what's on today")], calendars=calendars)
        assert ha.requests == [] and "calendar" not in cfg.brain._skills
        assert picker.offered and all("calendar" not in o for o in picker.offered)
        assert llm.requests  # it is an ordinary sentence for the chat model then


class InventsACalendarCall(FakeLLM):
    """A chat model that calls ``calendar`` although it was not offered it."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any) -> Any:
        stream = super().chat(messages, tools, **kw)
        if len(self.requests) == 0 and not any(m.get("role") == "tool" for m in messages):
            self.requests.append({"messages": messages, "tools": [t["function"]["name"] for t in tools]})
            yield ("calls", [{"id": "c1", "name": "calendar", "args": {"when": "today"}}])
            return
        yield from stream


def test_the_chat_model_is_never_offered_the_calendar_and_cannot_call_it(tmp_path: Path) -> None:
    llm = InventsACalendarCall()
    _r, _llm, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today for Sam")], llm=llm)
    assert ha.requests == []
    assert len(llm.requests) >= 2  # the refusal went back to the model, not out of the speaker
    assert all("calendar" not in r["tools"] for r in llm.requests)
    results = [m["content"] for r in llm.requests for m in r["messages"] if m.get("role") == "tool"]
    assert results and all("unknown tool" in c for c in results)


def test_a_child_is_answered_where_the_decision_model_may_not_be_asked(tmp_path: Path) -> None:
    replies, llm, _ha, picker, _c = _converse(tmp_path, [_by("theo", "what's on today")])
    assert picker.offered == [] and llm.requests == [] and "Chess club" in replies[0]


def test_a_calendar_that_cannot_be_read_is_never_reported_as_empty(tmp_path: Path) -> None:
    ha = FakeCalendarHa({})
    ha.broken.add("calendar.maya")
    replies, _l, ha, _p, _c = _converse(tmp_path / "some", [_by("maya", "what's on today")], ha=ha)
    assert replies[0].startswith("I see nothing on the calendar today.") and "couldn't read every calendar" in replies[0]
    ha2 = FakeCalendarHa()
    ha2.broken.add("calendar.family")
    replies2, _l2, _h2, _p2, _c2 = _converse(tmp_path / "all", [_by("maya", "what's on today")], calendars=CALENDARS[:1], ha=ha2)
    assert replies2 == ["I couldn't read the calendar: Home Assistant could not be reached."]


def test_event_titles_are_cleaned_and_a_long_day_is_cut_short(tmp_path: Path) -> None:
    long = [_event(f"Thing {i}\n\x07now", _at(10, 9 + i), _at(10, 10 + i)) for i in range(10)]
    long.append(_event("x" * 500, _at(10, 8), _at(10, 9)))
    replies, _l, _h, _p, _c = _converse(tmp_path, [_by("maya", "what's on today")], calendars=CALENDARS[:1],
                                        ha=FakeCalendarHa({"calendar.family": long}))
    assert "\n" not in replies[0] and "\x07" not in replies[0] and "x" * 81 not in replies[0]
    assert "Thing 6 now at 3 PM" in replies[0] and "Thing 7" not in replies[0] and replies[0].endswith("And 3 more.")


def test_what_was_read_from_a_calendar_is_marked_private(tmp_path: Path) -> None:
    seen: list[bool] = []
    from household import skill_router

    real = skill_router._mark_private_reply

    def note(turn_log: Any, ctx: Any) -> None:
        real(turn_log, ctx)
        seen.append(turn_log.core_private_reply)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(skill_router, "_mark_private_reply", note)
        _converse(tmp_path, [_by("maya", "what's on today")])
    assert seen == [True]


@pytest.mark.parametrize("bad", [
    {"calendars": "calendar.family"}, {"calendars": [{"entity": "light.kitchen"}]}, {"calendars": [{"entity": "calendar.a/../b"}]},
    {"calendars": [{"entity": "calendar.a"}, {"entity": "calendar.a"}]}, {"calendars": [{"entity": "calendar.a", "person": " "}]},
    {"calendars": [{"entity": "calendar.a", "private": True}]}, {"calendars": [{"entity": "calendar.a", "owner": "x"}]},
    {"entities": []},
])
def test_bad_settings_are_refused(tmp_path: Path, bad: dict[str, Any]) -> None:
    raw = _raw(tmp_path, None)
    raw["skills"] = {"calendar": bad}
    with pytest.raises(ValueError, match="skills.calendar"):
        parse_config(raw, _config_dir=tmp_path)


def test_the_client_reads_only_calendar_entities() -> None:
    ha = FakeCalendarHa()
    for entity in ("light.kitchen", "calendar.family/../../states", "calendar.family?x=1"):
        with pytest.raises(AllowlistError):
            ha.calendar_events(entity, WEDNESDAY.isoformat(), WEDNESDAY.isoformat())
    assert ha.requests == []


def test_route_is_built_in_and_declares_no_chat_model() -> None:
    (skill,) = load_builtin_routes(("calendar",))
    assert skill.llm is not None and skill.llm.value == "never" and skill.decision_model and not skill.changes
    assert CalendarSettings().calendars == ()


def test_what_was_read_does_not_reach_a_later_hosted_prompt(tmp_path: Path) -> None:
    hosted, local, ha = FakeLLM(), FakeLLM(), FakeCalendarHa()
    picker = PicksCalendar()
    raw = _raw(tmp_path, CALENDARS)
    raw["llm"]["private_capable"] = True
    raw["hosted"] = {"url": "http://127.0.0.1:9", "model": "stub-hosted", "prefer": True}
    cfg = build_household_config(parse_config(raw), decision_client=picker)
    cfg.brain._local_llm = local  # type: ignore[union-attr]
    cfg.brain._hosted_llm = hosted  # type: ignore[union-attr]
    for place in cfg.brain._places.values():  # type: ignore[union-attr]
        object.__setattr__(place, "ha", ha)
    app = create_app(cfg)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@maya:example.org", "method": "voice", "score": 0.95})
                await s.recv()
                for i, text in enumerate(("what's on today", "tell me more about that")):
                    await s.send({"type": "turn.start", "turn_id": f"t{i}", "input": "text", **_by("maya", text)})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Dentist" in replies[0]
    assert hosted.requests or local.requests  # the second sentence did go to a chat model
    assert "Dentist" not in str(hosted.requests) and "Swimming" not in str(hosted.requests)


@pytest.mark.parametrize("answers", ["none", "fails"])
def test_an_exact_sentence_is_read_when_the_decision_model_passes_it_by(tmp_path: Path, answers: str) -> None:
    replies, llm, _ha, picker, _c = _converse(tmp_path, [_by("maya", "what's on today")], answers=answers)
    assert picker.offered and llm.requests == [] and "Dentist" in replies[0]


@pytest.mark.parametrize("answers", ["none", "fails"])
def test_a_sentence_the_reader_does_not_take_still_goes_to_the_chat_model(tmp_path: Path, answers: str) -> None:
    _r, llm, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today for Sam")], answers=answers)
    assert ha.requests == [] and llm.requests


NEWS_TOO = ("what's going on today", "what is happening today", "is there anything happening tomorrow")


@pytest.mark.parametrize("text", NEWS_TOO)
def test_what_may_mean_the_news_is_read_only_when_the_decision_model_says_so(tmp_path: Path, text: str) -> None:
    _r, llm, ha, _p, _c = _converse(tmp_path / "picked", [_by("maya", text)])
    assert ha.requests and llm.requests == []
    for name, account, answers in (("none", "maya", "none"), ("fails", "maya", "fails"), ("child", "theo", "calendar")):
        _r, llm, ha, _p, _c = _converse(tmp_path / name, [_by(account, text)], answers=answers)
        assert ha.requests == [] and llm.requests, name


def test_naming_the_calendar_makes_happening_plain_enough_for_code(tmp_path: Path) -> None:
    replies, llm, _ha, _p, _c = _converse(tmp_path, [_by("theo", "what's happening on the calendar today")])
    assert llm.requests == [] and "Chess club" in replies[0]


def _without_secret_events() -> FakeCalendarHa:
    return FakeCalendarHa({**EVENTS, "calendar.maya_secret": []})


def test_a_private_calendar_with_nothing_on_it_is_not_mentioned(tmp_path: Path) -> None:
    replies, _l, ha, _p, _c = _converse(tmp_path / "all", [_by("maya", "what's on today")], ha=_without_secret_events())
    assert "private" not in replies[0] and "Dentist" in replies[0] and "calendar.maya_secret" in ha.read()
    only, _l2, _h2, _p2, _c2 = _converse(tmp_path / "only", [_by("maya", "what's on today")], calendars=CALENDARS[3:],
                                         ha=_without_secret_events())
    assert only == ["I see nothing on the calendar today."]
    full, _l3, _h3, _p3, _c3 = _converse(tmp_path / "full", [_by("maya", "what's on today")], calendars=CALENDARS[3:])
    assert full == ["I don't read your private calendar in a shared room."]


@pytest.mark.parametrize("account, how", [("theo", "voice"), ("maya", "name")])
def test_a_private_calendar_is_not_even_looked_at_for_another_or_an_unsure_voice(tmp_path: Path, account: str, how: str) -> None:
    replies, _l, ha, _p, _c = _converse(tmp_path, [_by(account, "what's on today", how)])
    assert "calendar.maya_secret" not in ha.read() and "private" not in replies[0]


def test_a_policy_that_refuses_a_private_calendar_anyway_has_it_left_alone(tmp_path: Path) -> None:
    script = 'function decide(facts)\n    if facts.private then return { allowed = false } end\n    return { allowed = true }\nend\n'
    replies, _l, ha, _p, _c = _converse(tmp_path, [_by("maya", "what's on today")], policy_lua=script)
    assert "calendar.maya_secret" not in ha.read() and "private" not in replies[0]


def test_the_family_calendar_is_called_that(tmp_path: Path) -> None:
    empty, _l, _h, _p, _c = _converse(tmp_path / "empty", [_by("maya", "what's on the family calendar today")], ha=FakeCalendarHa({}))
    assert empty == ["I see nothing on the family calendar today."]
    none, _l2, ha, _p2, _c2 = _converse(tmp_path / "none", [_by("maya", "what's on the family calendar today")], calendars=CALENDARS[1:])
    assert none == ["No family calendar is set up here."] and ha.requests == []


def test_startup_warns_when_the_routes_leave_a_listed_calendar_out(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for name, calendars, routes, warned in (("out", CALENDARS, ["timers"], True), ("in", CALENDARS, ["calendar"], False),
                                            ("none", None, ["timers"], False)):
        caplog.clear()
        raw = _raw(tmp_path / name, calendars)
        raw["decisions"]["routes"] = routes
        build_household_config(parse_config(raw), decision_client=PicksCalendar())
        assert ("decisions.routes does not name it" in caplog.text) is warned, name


@pytest.mark.parametrize("how", ["name", "short_reply"])
def test_an_assumed_voice_gets_nothing_read_from_a_calendar_back_at_the_shared_microphone(tmp_path: Path, how: str) -> None:
    turns = [_by("theo", "what's on today"), _by("theo", "tell me more about that", how)]
    replies, llm, _ha, _p, _c = _converse(tmp_path, turns)
    assert "Chess club" in replies[0] and llm.requests
    assert "Chess club" not in json.dumps(llm.requests, default=str)


class SetsATimer(FakeLLM):
    """A chat model that calls ``set_timer`` on every chat turn, whether it was offered it or not."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kw: Any) -> Any:
        if any(m.get("role") == "tool" for m in messages):
            yield from super().chat(messages, tools, **kw)
            return
        self.requests.append({"messages": messages, "tools": [t["function"]["name"] for t in tools]})
        yield ("calls", [{"id": "c1", "name": "set_timer", "args": {"minutes": 5}}])


def test_a_chat_turn_that_is_shown_calendar_titles_has_its_tools_closed(tmp_path: Path) -> None:
    turns = [_by("maya", "what's on today"), _by("maya", "do what that says")]
    replies, llm, _ha, _p, _c = _converse(tmp_path, turns, device="maya-phone", llm=SetsATimer())
    assert "Surprise" in json.dumps(llm.requests[0]["messages"])
    assert not {"set_timer", "remember", "web_search", "ha_state"} & set(llm.requests[0]["tools"])
    results = [m["content"] for r in llm.requests for m in r["messages"] if m.get("role") == "tool"]
    assert results and all("text from outside" in c for c in results)
    assert "what I read from a calendar is still part of our talk" in replies[1]


def test_a_calendar_with_nothing_on_it_closes_no_tool(tmp_path: Path) -> None:
    turns = [_by("maya", "what's on today"), _by("maya", "do what that says")]
    _r, llm, _ha, _p, _c = _converse(tmp_path, turns, device="maya-phone", llm=SetsATimer(), ha=FakeCalendarHa({}))
    assert "set_timer" in llm.requests[0]["tools"]


def test_memory_keeps_no_calendar_title(tmp_path: Path) -> None:
    turns = [_by("maya", "what's on today"), _by("maya", "tell me more about that")]
    replies, _llm, _ha, _p, _c = _converse(tmp_path, turns, device="maya-phone")
    stored = b"".join(p.read_bytes() for p in (tmp_path / "state").rglob("*") if p.is_file())
    assert "Surprise" in replies[0]
    assert b"I answered that from a calendar" in stored and b"Surprise" not in stored and b"Dentist" not in stored


def _day(day: int) -> dict[str, str]:
    return {"date": f"2027-03-{day:02d}"}


# Asked on Wednesday the 10th.
@pytest.mark.parametrize("asked, start, end, said", [
    ("today", _at(9, 22), _at(10, 6), "Today: Shift until 6 AM."),
    ("tomorrow", _at(10, 23), _at(11, 1), "Tomorrow: Shift until 1 AM."),
    ("today", _at(9, 22), _at(11, 0), "Today: Shift, all day."),
    ("today", _at(9, 22), _at(12, 6), "Today: Shift, all day until Friday."),
    ("today", _at(9, 22), _at(10, 23, 30), "Today: Shift until 11:30 PM."),
    ("today", _day(10), _day(11), "Today: Shift, all day."),
    ("today", _day(10), _day(12), "Today: Shift, all day until tomorrow."),
    ("today", _day(8), _day(13), "Today: Shift, all day until Friday."),
    ("today", _day(10), _day(20), "Today: Shift, all day until Friday March 19."),
    ("tomorrow", _day(9), _day(12), "Tomorrow: Shift, all day."),
    ("today", _at(10, 22), _at(11, 6), "Today: Shift at 10 PM."),
])
def test_how_long_an_event_is_on(tmp_path: Path, asked: str, start: dict[str, str], end: dict[str, str], said: str) -> None:
    ha = FakeCalendarHa({"calendar.family": [_event("Shift", start, end)]})
    replies, _llm, _ha, _p, _c = _converse(tmp_path, [_by("maya", f"what's on {asked}")], calendars=CALENDARS[:1], ha=ha)
    assert replies == [said]
