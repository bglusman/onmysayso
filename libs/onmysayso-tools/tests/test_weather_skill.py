"""Unit and dispatch tests for the strict whole-sentence weather skill."""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pytest

from onmysayso_memory.memory import MemoryPolicy
from onmysayso_tools import weather_skill
from onmysayso_tools.ha import AllowlistError, HaClient
from onmysayso_tools.tools import ToolContext, dispatch
from onmysayso_tools.weather_skill import NO_PLACE_MESSAGE, format_weather_answer, parse_weather_args

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


HOME = ZoneInfo("America/New_York")
WED_NOON = dt.datetime(2026, 12, 30, 12, 0, tzinfo=HOME)  # a Wednesday


def _state(cond: str = "partlycloudy", temp: float = 18, unit: str = "°C", friendly: str = "Boston Weather", **attrs: Any) -> dict[str, Any]:
    """What GET /api/states/weather.<name> gives: what is measured now. A forecast is no part of it."""
    return {"state": cond, "attributes": {"friendly_name": friendly, "temperature": temp, "temperature_unit": unit, **attrs}}


def _daily(first: str, *days: tuple[str, float, float, int], hour: int = 12, tz: ZoneInfo = HOME) -> list[dict[str, Any]]:
    """Daily entries (condition, high, low, chance) from ``first`` on, stamped in UTC as Home Assistant gives them."""
    start = dt.datetime.fromisoformat(first).replace(hour=hour, tzinfo=tz)
    return [{"datetime": (start + dt.timedelta(days=i)).astimezone(dt.UTC).isoformat(), "condition": c, "temperature": hi, "templow": lo,
             "precipitation_probability": p} for i, (c, hi, lo, p) in enumerate(days)]


def _hourly(first: dt.datetime, *hours: tuple[int, str, float]) -> list[dict[str, Any]]:
    """Hourly entries from ``first`` on: (how many hours, condition, temperature)."""
    out: list[dict[str, Any]] = []
    for n, cond, temp in hours:
        for _ in range(n):
            out.append({"datetime": (first.astimezone(dt.UTC) + dt.timedelta(hours=len(out))).isoformat(), "condition": cond, "temperature": temp,
                        "precipitation_probability": 80 if "rain" in cond or "snow" in cond else 0})
    return out


def _source(daily: list[dict[str, Any]] | None = None, hourly: list[dict[str, Any]] | None = None) -> Any:
    return lambda kind: {"daily": daily, "hourly": hourly}[kind]


def _ask(text: str, now: dt.datetime, *, state: dict[str, Any] | None = None, daily: Any = None, hourly: Any = None) -> str:
    args = parse_weather_args(text)
    assert args is not None, text
    return format_weather_answer(state or _state("cloudy", 4), now=now, forecast=_source(daily, hourly), **args)


def _sentences(text: str) -> int:
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def test_parse_weather_args_positive_cases() -> None:
    assert parse_weather_args("what's the weather like right now") == {"day": "now"}
    assert parse_weather_args("weather today") == {"day": "today"}
    assert parse_weather_args("what is the forecast tomorrow") == {"day": "tomorrow"}
    assert parse_weather_args("how warm will it be on Friday") == {"day": "friday"}
    assert parse_weather_args("what's the weather in Seattle tomorrow") == {"day": "tomorrow", "place": "Seattle"}
    assert parse_weather_args("do I need an umbrella today?") == {"day": "today", "question": "umbrella"}
    assert parse_weather_args("will it freeze tonight?") == {"day": "tonight", "question": "freeze"}
    assert parse_weather_args("weather this week") == {"day": "week"}
    assert parse_weather_args("extended forecast") == {"day": "week"}
    assert parse_weather_args("weather for the next few days") == {"day": "week"}
    assert parse_weather_args("weather later today") == {"day": "today", "part": "later"}
    assert parse_weather_args("weather this afternoon") == {"day": "today", "part": "afternoon"}
    assert parse_weather_args("will it be sunny") == {"day": "coming_hours", "question": "sunny"}
    assert parse_weather_args("do I need a coat") == {"day": "coming_hours", "question": "coat"}
    assert parse_weather_args("do I need a sweater") == {"day": "coming_hours", "question": "sweater"}
    assert parse_weather_args("do I need boots") == {"day": "coming_hours", "question": "boots"}
    assert parse_weather_args("do I need sunscreen") == {"day": "coming_hours", "question": "sunscreen"}
    assert parse_weather_args("is it cold in Seattle") == {"day": "now", "place": "Seattle", "question": "cold"}
    assert parse_weather_args("will it be nice tomorrow") == {"day": "tomorrow", "question": "nice"}
    assert parse_weather_args("what is the weekend weather forecast") == {"day": "weekend"}
    assert parse_weather_args("what will be the highest temperature this week") == {"day": "week"}


def test_parse_weather_args_hands_on_unknown_and_non_weather() -> None:
    for non in (
        "set a timer for 5 minutes",
        "turn on the kitchen light",
        "play jazz radio",
        "what is on my calendar tomorrow",
        "tell me a joke",
        "buy train tickets to Paris",
        "play a song about rain",
        "set a timer for the rain",
        "a week from now",
        "what will the weather be like a week from now",
        "fifteenth march",
        "give me the weather detail of fifteenth march",
        "weather next week",
        "weather after work",
        "what temperature do you bake a potato",
        "hot topic",
        "weather news",
        "i got drenched in the rain",
        "weather today and tomorrow",
        "weather in Boston and Seattle",
    ):
        assert parse_weather_args(non) is None, non


def test_format_weather_answer_all_modes_and_sentence_limits() -> None:
    daily = _daily("2026-12-30", ("rainy", 8, -1, 70), ("sunny", 12, 2, 5), ("cloudy", 6, 0, 20), ("sunny", 11, 3, 10))
    st = _state()

    def answer(**kw: Any) -> str:
        return format_weather_answer(st, now=WED_NOON, forecast=_source(daily), **kw)

    for said, starts in (
        (answer(day="now"), "It's partly cloudy and 18"),
        (answer(day="today", question="umbrella"), "Yes, bring an umbrella today"),
        (answer(day="tomorrow", question="umbrella"), "No, you don't need an umbrella tomorrow"),
        (answer(day="tonight", question="freeze"), "Yes, it may freeze tonight"),
        (answer(day="tomorrow", question="freeze"), "No, it shouldn't freeze tomorrow"),
        (answer(day="friday"), "On Friday it looks cloudy, with a high of 6 and a low of 0"),
        (answer(day="monday"), "I don't have a forecast for Monday."),
        (answer(day="now", place="Seattle", can_web_search=True), "Home Assistant only has weather for Boston Weather, not Seattle. I can search the web"),
        (answer(day="now", place="Seattle"), "Home Assistant only has weather for Boston Weather, not Seattle, and web search isn't available"),
        (format_weather_answer(None, day="now"), NO_PLACE_MESSAGE),
        (answer(day="today", question="coat"), "Yes, bring a coat today"),
        (answer(day="tomorrow", question="sweater"), "Yes, a sweater is a good idea tomorrow"),
        (answer(day="today", question="boots"), "Yes, wear boots today"),
        (answer(day="tomorrow", question="sunscreen"), "Yes, wear sunscreen tomorrow"),
        (answer(day="tomorrow", question="nice"), "Yes, it looks nice tomorrow"),
        (answer(day="week"), "Over the next few days: Wednesday rainy, a high of 8 and a low of -1 degrees Celsius; Thursday sunny"),
    ):
        assert said.startswith(starts), said
        assert 1 <= _sentences(said) <= 2, said


def test_freeze_uses_fahrenheit_threshold() -> None:
    for low, starts in ((31, "Yes, it may freeze"), (34, "No, it shouldn't freeze")):
        daily = _daily("2026-12-30", ("cloudy", 50, low, 0), ("cloudy", 50, 40, 0))
        assert _ask("will it freeze tonight", WED_NOON, state=_state(unit="°F", temp=45), daily=daily).startswith(starts)


@pytest.mark.parametrize("text", [
    "what's the weather tomorrow", "will it freeze tonight", "do I need an umbrella today", "do I need an umbrella", "will it rain", "weather today",
    "is it going to snow this week", "what's the weather this weekend", "will it rain in the morning", "what's the weather on Friday",
    "do I need a coat tonight", "will it be warm tomorrow afternoon", "is there a chance of rain",
])
def test_without_a_forecast_it_says_so_and_never_tells_what_is_measured_now_as_one(text: str) -> None:
    said = _ask(text, WED_NOON)
    assert said.startswith("I don't have a forecast for "), said
    assert "4" not in said or "right now it's cloudy and 4 degrees Celsius" in said
    assert not re.search(r"\b(?:yes|no)\b", said.lower())


NIGHT_HOURS = _hourly(dt.datetime(2026, 12, 30, 21, tzinfo=HOME), (3, "cloudy", 2), (6, "clear-night", -5), (6, "rainy", 3), (12, "sunny", 7))


@pytest.mark.parametrize(("text", "now", "want"), [
    # The night that begins this evening, up to the morning: not the calendar day's low.
    ("will it freeze tonight", dt.datetime(2026, 12, 30, 21, 10, tzinfo=HOME), "Yes, it may freeze tonight (clear, a high of 2 and a low of -5"),
    # The rest of the same night, after midnight.
    ("will it freeze tonight", dt.datetime(2026, 12, 31, 1, 0, tzinfo=HOME), "Yes, it may freeze tonight"),
    ("will it rain tonight", dt.datetime(2026, 12, 31, 1, 0, tzinfo=HOME), "No, no rain is expected tonight"),
    # In the evening "in the morning" is tomorrow's, after midnight it is today's: the same hours.
    ("will it rain in the morning", dt.datetime(2026, 12, 30, 22, 0, tzinfo=HOME), "Yes, rain is likely tomorrow morning"),
    ("will it rain in the morning", dt.datetime(2026, 12, 31, 0, 30, tzinfo=HOME), "Yes, rain is likely this morning"),
    ("will it rain tomorrow morning", dt.datetime(2026, 12, 30, 22, 0, tzinfo=HOME), "Yes, rain is likely tomorrow morning"),
    ("will it rain tomorrow afternoon", dt.datetime(2026, 12, 30, 22, 0, tzinfo=HOME), "No, no rain is expected tomorrow afternoon"),
    ("will it rain today", dt.datetime(2026, 12, 30, 21, 10, tzinfo=HOME), "No, no rain is expected today"),
    ("will it rain this morning", dt.datetime(2026, 12, 30, 21, 10, tzinfo=HOME), "This morning is over already"),
    ("do I need an umbrella", dt.datetime(2026, 12, 30, 21, 10, tzinfo=HOME), "Yes, bring an umbrella over the coming hours"),
])
def test_the_hours_that_were_meant(text: str, now: dt.datetime, want: str) -> None:
    said = _ask(text, now, hourly=NIGHT_HOURS)
    assert said.startswith(want), said


def test_a_part_of_a_day_without_hours_says_that_it_is_about_the_whole_day() -> None:
    daily = _daily("2026-12-30", ("cloudy", 4, 1, 0), ("snowy", 1, -6, 90))
    evening = dt.datetime(2026, 12, 30, 21, 0, tzinfo=HOME)
    assert _ask("will it rain in the morning", evening, daily=daily).startswith("I only have a forecast for the whole day. No, no rain is expected tomorrow")
    assert _ask("weather tomorrow evening", evening, daily=daily).startswith("I only have a forecast for the whole day. Tomorrow it looks snowy")
    assert _ask("will it freeze tonight", evening, daily=daily).startswith("Yes, it may freeze tonight")  # tomorrow's low is this night's as well


def test_hours_that_end_too_early_are_not_told_as_the_whole_night() -> None:
    now = dt.datetime(2026, 12, 30, 18, 0, tzinfo=HOME)
    assert _ask("will it rain tonight", now, hourly=_hourly(now, (4, "cloudy", 3))).startswith("I don't have a forecast for tonight")


def test_a_day_without_a_daily_entry_is_summed_up_from_its_hours() -> None:
    hours = _hourly(dt.datetime(2026, 12, 30, 12, tzinfo=HOME), (12, "cloudy", 4), (8, "clear-night", -2), (8, "snowy", 0), (8, "cloudy", 3))
    assert _ask("weather tomorrow", WED_NOON, hourly=hours) == "Tomorrow it looks snowy, with a high of 3 and a low of -2 degrees Celsius."


def test_entries_are_matched_by_the_date_at_home() -> None:
    berlin = ZoneInfo("Europe/Berlin")  # midnight there is 23:00 UTC of the day before
    daily = _daily("2026-12-30", ("cloudy", 4, 1, 0), ("snowy", -1, -3, 90), ("sunny", 9, 2, 0), hour=0, tz=berlin)
    assert "2026-12-30T23:00" in daily[1]["datetime"]
    now = dt.datetime(2026, 12, 30, 12, tzinfo=berlin)
    assert _ask("weather tomorrow", now, daily=daily).startswith("Tomorrow it looks snowy")
    assert _ask("weather today", now, daily=daily).startswith("Today it looks cloudy")


@pytest.mark.parametrize(("text", "now", "want"), [
    ("weather on Wednesday", WED_NOON, "Today it looks cloudy"), ("weather next Wednesday", WED_NOON, "Next Wednesday it looks snowy"),
    ("weather on Thursday", WED_NOON, "On Thursday it looks sunny"), ("will it rain on Wednesday morning", WED_NOON.replace(hour=15), "I only have a forecast for the whole day. No, no rain is expected on Wednesday (snowy"),
    ("weather on New Year's Day", WED_NOON, "On New Year's Day it looks rainy"), ("will there be snow at Christmas", WED_NOON, "Christmas is too far ahead for the forecast."),
    ("weather for Halloween", WED_NOON, "Halloween is too far ahead for the forecast."), ("will it rain at Easter", WED_NOON, "I don't know which day Easter is this year."),
])
def test_the_day_that_was_named(text: str, now: dt.datetime, want: str) -> None:
    daily = _daily("2026-12-30", ("cloudy", 4, 1, 0), ("sunny", 5, 1, 0), ("rainy", 5, 1, 90), *[("sunny", 5, 1, 0)] * 4, ("snowy", 1, -4, 90))
    said = _ask(text, now, daily=daily)
    assert said.startswith(want), said


def test_a_named_day_is_no_place() -> None:
    for name in weather_skill.NAMED_DAYS:
        for lead in ("at", "for", "on"):
            args = parse_weather_args(f"weather {lead} {name}")
            assert args == {"day": name}, (lead, name, args)


@pytest.mark.parametrize(("date", "want"), [
    ("2027-01-01", "Yes, rain is likely on Sunday."),  # a Friday
    ("2027-01-02", "Yes, rain is likely on Sunday."),  # Saturday
    ("2027-01-03", "Yes, rain is likely this weekend (Sunday)."),  # on Sunday it is today, not the next one
])
def test_this_weekend(date: str, want: str) -> None:
    daily = _daily("2027-01-01", *[("rainy" if i == 2 else "sunny", 9, 2, 0) for i in range(12)])
    assert _ask("will it rain this weekend", dt.datetime.fromisoformat(date).replace(hour=10, tzinfo=HOME), daily=daily) == want


def test_a_question_about_several_days_is_answered_for_them() -> None:
    daily = _daily("2026-12-30", ("sunny", 4, 1, 0), ("snowy", 1, -6, 90), ("sunny", 3, -2, 0), ("sunny", 5, 1, 0))
    assert _ask("will it snow this week", WED_NOON, daily=daily) == "Yes, snow is likely on Thursday."
    assert _ask("will it be dry this week", WED_NOON, daily=daily) == "Partly: it looks dry on Wednesday, Friday and Saturday, but not on Thursday."
    assert _ask("will it hail this week", WED_NOON, daily=daily).startswith("No, no hail is expected over the next few days")


@pytest.mark.parametrize(("text", "tomorrow", "want"), [
    ("will it snow tomorrow", {"condition": "rainy"}, "No, no snow is expected tomorrow (rainy"),
    ("will it snow tomorrow", {"condition": "snowy"}, "Yes, snow is likely tomorrow"),
    ("will it rain tomorrow", {"condition": "snowy", "precipitation_probability": 90}, "No, no rain is expected tomorrow (snowy"),
    ("will it rain tomorrow", {"condition": "cloudy", "precipitation_probability": 40}, "Yes, rain is likely tomorrow (cloudy, 40 percent"),
    ("will it hail tomorrow", {"condition": "rainy"}, "No, no hail"),
    ("will it storm tomorrow", {"condition": "lightning"}, "Yes, a storm is likely tomorrow"),
    ("will it be foggy tomorrow", {"condition": "fog"}, "Yes, fog is likely tomorrow"),
    ("will it be sunny tomorrow", {"condition": "rainy"}, "No, it doesn't look sunny tomorrow"),
    ("will it be cloudy tomorrow", {"condition": "cloudy"}, "Yes, it looks cloudy tomorrow"),
    ("will it be dry tomorrow", {"condition": "rainy"}, "No, it doesn't look dry tomorrow"),
    ("will it be windy tomorrow", {"condition": "cloudy", "wind_speed": 45}, "Yes, it looks windy tomorrow (wind up to 45 km/h)"),
    ("will it be windy tomorrow", {"condition": "cloudy", "wind_speed": 8}, "No, it doesn't look windy tomorrow"),
    ("will it be windy tomorrow", {"condition": "cloudy"}, "I can't tell that for tomorrow"),
    ("will it be warm tomorrow", {"condition": "sunny", "temperature": 24, "templow": 11}, "Yes, it looks warm tomorrow"),
    ("will it be warm tomorrow", {"condition": "sunny", "temperature": 9, "templow": 1}, "No, it doesn't look warm tomorrow"),
    ("will it be hot tomorrow", {"condition": "sunny", "temperature": 24, "templow": 11}, "No, it doesn't look hot tomorrow"),
    ("will it be cold tomorrow", {"condition": "sunny", "temperature": 24, "templow": 9}, "No, it doesn't look cold tomorrow"),
    ("will it be humid tomorrow", {"condition": "sunny", "humidity": 85}, "Yes, it looks humid tomorrow (humidity 85 percent)"),
    ("will it be bad tomorrow", {"condition": "sunny", "temperature": 20}, "No, it doesn't look bad tomorrow"),
    ("how windy will it be tomorrow", {"condition": "sunny", "wind_speed": 12}, "The wind reaches 12 km/h tomorrow."),
])
def test_a_yes_or_no_question_is_answered_about_the_thing_asked(text: str, tomorrow: dict[str, Any], want: str) -> None:
    said = _ask(text, WED_NOON, daily=[{"datetime": "2026-12-31T17:00:00+00:00", **tomorrow}])
    assert said.startswith(want), said


@pytest.mark.parametrize(("text", "state", "want"), [
    ("is it raining", _state("cloudy", 4), "No, it isn't raining right now"),
    ("is it raining", _state("rainy", 4), "Yes, it's raining right now"),
    ("is it snowing", _state("rainy", 4), "No, it isn't snowing right now"),
    ("is it windy", _state("cloudy", 4, wind_speed=50, wind_speed_unit="km/h"), "Yes, it's windy right now"),
    ("is it windy", _state("cloudy", 4, wind_speed=20, wind_speed_unit="mph"), "Yes, it's windy right now"),
    ("is it windy", _state("cloudy", 4), "I can't tell that for now"),
    ("is it cold outside", _state("sunny", 30), "No, it isn't cold right now"),
    ("is it hot outside", _state("sunny", 30), "Yes, it's hot right now"),
    ("is it clear", _state("clear-night", 3), "Yes, it's clear right now"),
    ("how humid is it", _state("cloudy", 4, humidity=81), "The humidity is 81 percent right now."),
])
def test_a_question_about_now_is_answered_from_what_is_measured(text: str, state: dict[str, Any], want: str) -> None:
    assert _ask(text, WED_NOON, state=state).startswith(want)


def test_every_condition_that_can_be_asked_about_has_an_answer_of_its_own() -> None:
    words = re.sub(r"\((?:[^()]*)\)\??", "", weather_skill._COND_ALT)
    for word in [w for w in words.split("|") if w] + ["raining", "snowing", "freezing", "drizzling", "hailing", "freezing cold"]:
        args = parse_weather_args(f"is it {word.replace(chr(92) + 's+', ' ')}")
        assert args is None or args["question"] in weather_skill._TOPICS, word
    src = {"conds": frozenset({"sunny"}), "temperature": 20, "templow": 10, "wind_speed": 5, "humidity": 50}
    assert {type(weather_skill._holds(q, src, fahrenheit=False, wind_unit="km/h")) for q in weather_skill._TOPICS} == {bool}


# ------------------------------------------------------------------ Home Assistant's own answer


class _HomeAssistant(BaseHTTPRequestHandler):
    """Answers as Home Assistant does: the state without a forecast, and ``weather.get_forecasts`` with ``?return_response``."""

    asked: ClassVar[list[tuple[str, str, Any]]] = []
    daily: ClassVar[list[dict[str, Any]] | None] = None
    hourly: ClassVar[list[dict[str, Any]] | None] = None

    def _send(self, code: int, body: Any) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self.asked.append(("GET", self.path, None))
        self._send(200, {"entity_id": "weather.forecast_home", **_state("cloudy", 4, friendly="Home")})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(("POST", self.path, body))
        entries = {"daily": self.daily, "hourly": self.hourly}.get(body.get("type"))
        if self.path != "/api/services/weather/get_forecasts?return_response" or entries is None:
            self._send(400, {"message": "Weather entity does not support this forecast"})
            return
        self._send(200, {"changed_states": [], "service_response": {body["entity_id"]: {"forecast": entries}}})

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def home_assistant() -> Iterator[tuple[HaClient, type[_HomeAssistant]]]:
    handler = type("Handler", (_HomeAssistant,), {"asked": [], "daily": None, "hourly": None})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield HaClient(token="t", url=f"http://127.0.0.1:{server.server_port}"), handler
    finally:
        server.shutdown()
        server.server_close()


def _tool(ha: HaClient, tz_name: str = "America/New_York", **args: str) -> str:
    assistant = SimpleNamespace(c=SimpleNamespace(ha=ha), timers=SimpleNamespace(tz_name=tz_name), _weather=lambda: "fallback")
    return dispatch("weather", args, ToolContext(assistant=assistant, memory=MemoryPolicy(None), user="Tester", session="s1"))


def test_the_forecast_is_read_with_the_get_forecasts_service(home_assistant: tuple[HaClient, type[_HomeAssistant]]) -> None:
    ha, server = home_assistant
    today = dt.datetime.now(HOME).date().isoformat()
    server.daily = _daily(today, ("cloudy", 4, 1, 0), ("snowy", 0, -6, 90))
    assert _tool(ha, day="tomorrow", question="snow").startswith("Yes, snow is likely tomorrow")
    assert ("POST", "/api/services/weather/get_forecasts?return_response", {"entity_id": "weather.forecast_home", "type": "daily"}) in server.asked
    assert _tool(ha, day="now") == "It's cloudy and 4 degrees Celsius outside."
    server.daily = None  # an integration that has none of them answers with an error
    # In the small hours it names the day as well ("tomorrow, Friday"), and this test runs by the real clock.
    assert re.fullmatch(r"I don't have a forecast for tomorrow(, \w+day)?\.", _tool(ha, day="tomorrow"))


def _slow(state_s: float, forecast_s: float, *, left: float | None = None,
          release: Any = None) -> tuple[Any, list[str]]:
    """The tool with a Home Assistant that takes its time, and what it was asked for."""
    asked: list[str] = []

    def _wait(seconds: float) -> None:
        if release is not None:
            release.wait(seconds)
        else:
            time.sleep(seconds)

    def state(_eid: str) -> dict[str, Any]:
        asked.append("state")
        _wait(state_s)
        return _state("cloudy", 4)

    def forecast(_eid: str, kind: str) -> list[dict[str, Any]]:
        asked.append(kind)
        _wait(forecast_s)
        return _daily(dt.datetime.now(HOME).date().isoformat(), ("cloudy", 4, 1, 0), *[("snowy", 0, -6, 90)] * 5) if kind == "daily" else []

    ha = SimpleNamespace(state=state, weather_forecast=forecast)
    assistant = SimpleNamespace(c=SimpleNamespace(ha=ha), timers=SimpleNamespace(tz_name="America/New_York"), _weather=lambda: "fallback",
                                seconds_left=None if left is None else lambda: left)
    return ToolContext(assistant=assistant, memory=MemoryPolicy(None), user="Tester", session="s1"), asked


@pytest.mark.parametrize(("args", "needs"), [
    ({"day": "now"}, ["state"]), ({"day": "tomorrow"}, ["daily", "state"]), ({"day": "week"}, ["daily", "state"]), ({"day": "tonight"}, ["daily", "hourly", "state"]),
    ({"day": "tomorrow", "place": "Lisbon"}, ["state"]),
])
def test_only_what_the_question_needs_is_asked_for_and_all_at_once(args: dict[str, str], needs: list[str]) -> None:
    ctx, asked = _slow(0.3, 0.3)
    began = time.monotonic()
    dispatch("weather", args, ctx)
    assert sorted(asked) == needs and time.monotonic() - began < 0.55


def test_a_slow_home_assistant_is_named_within_the_time_of_the_turn() -> None:
    import threading

    release = threading.Event()
    began = time.monotonic()
    try:
        late = dispatch("weather", {"day": "tomorrow"}, _slow(0, 1.5, left=1.2, release=release)[0])
        assert re.fullmatch(r"Home Assistant took too long to give me the forecast for tomorrow(, \w+day)?\.", late)
        assert dispatch("weather", {"day": "now"}, _slow(1.5, 0, left=1.2, release=release)[0]) == "Home Assistant took too long to tell me the weather."
        assert time.monotonic() - began < 1.4
    finally:
        release.set()
        for t in threading.enumerate():
            if t.name.startswith("weather_"):
                t.join(timeout=2.0)


def test_the_day_is_the_one_at_home_and_not_of_the_host(home_assistant: tuple[HaClient, type[_HomeAssistant]]) -> None:
    ha, server = home_assistant
    for name in ("Pacific/Kiritimati", "Pacific/Pago_Pago"):  # 25 hours apart: never the same date
        tz = ZoneInfo(name)
        server.daily = _daily(dt.datetime.now(tz).date().isoformat(), ("cloudy", 4, 1, 0), ("snowy", 0, -6, 90), ("sunny", 9, 1, 0), tz=tz)
        assert _tool(ha, name, day="tomorrow").removeprefix("Tomorrow").split("it looks ")[1].startswith("snowy"), name


def test_a_forecast_can_be_asked_for_and_nothing_else() -> None:
    ha = HaClient(token="t", url="http://127.0.0.1:9", read_allowlist=frozenset({"weather.forecast_home", "lock.front_door"}))
    for entity, kind in (("weather.other", "daily"), ("lock.front_door", "daily"), ("weather.forecast_home", "twice_daily"), ("", "daily"),
                         ("weather.forecast_home/../../lock/unlock", "daily")):
        with pytest.raises(AllowlistError):
            ha.weather_forecast(entity, kind)


def test_an_unreachable_home_assistant_is_not_told_as_a_missing_place() -> None:
    assert _tool(HaClient(token="t", url="http://127.0.0.1:9"), day="tomorrow") == "I can't look at the weather: Home Assistant could not be reached."


def test_dispatch_weather_with_args_uses_ha_state_and_web_offer_flag() -> None:
    class _Ha:
        def state(self, _eid: str) -> dict[str, Any]:
            return _state(cond="rainy", temp=10)

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            return _daily(dt.datetime.now().astimezone().date().isoformat(), ("rainy", 10, 4, 90))

    assistant = SimpleNamespace(c=SimpleNamespace(ha=_Ha()), _weather=lambda: "fallback")
    ctx = ToolContext(assistant=assistant, memory=MemoryPolicy(None), user="Tester", session="s1")
    out = dispatch("weather", {"day": "today", "question": "umbrella"}, ctx)
    assert out.startswith("Yes, bring an umbrella")
    other = dispatch("weather", {"day": "now", "place": "Seattle"}, ctx)
    assert "search the web" in other
    child_ctx = ToolContext(assistant=assistant, memory=MemoryPolicy(None), user="Kid", session="s2", child=True)
    assert "web search isn't available" in dispatch("weather", {"day": "now", "place": "Seattle"}, child_ctx)
    priv_ctx = ToolContext(assistant=assistant, memory=MemoryPolicy(None), user="Tester", session="s3", private=True)
    assert "web search isn't available" in dispatch("weather", {"day": "now", "place": "Seattle"}, priv_ctx)
    assert dispatch("weather", {}, ctx) == "fallback"


def test_weather_eval_uses_own_gold_table_and_scores_slots() -> None:
    weather_eval = pytest.importorskip("evals.coverage.weather_eval")
    evaluate_rows = weather_eval.evaluate_rows
    gold_day_from_slots = weather_eval.gold_day_from_slots
    assert gold_day_from_slots({"date": "next week"}) == "unsupported"
    assert gold_day_from_slots({"date": "this week's"}) == "week"
    assert gold_day_from_slots({"timeofday": "this afternoon"}) == "today"
    rows = [
        {"intent": "weather_query", "utt": "weather in Boston tomorrow", "annot_utt": "weather in [place_name : boston] [date : tomorrow]"},
        {"intent": "weather_query", "utt": "is it raining in Chicago today", "annot_utt": "is it raining in [place_name : chicago] [date : today]"},
        {"intent": "weather_query", "utt": "weather next week", "annot_utt": "weather [date : next week]"},
        {"intent": "weather_query", "utt": "what is the weather at home", "annot_utt": "what is the weather at [place_name : home]"},
        {"intent": "alarm_set", "utt": "set an alarm for 7am", "annot_utt": "set an alarm for [time : 7am]"},
        {"intent": "play_music", "utt": "play some jazz", "annot_utt": "play some [music_genre : jazz]"},
    ]
    res = evaluate_rows(rows, seed=0, neg_count=10)
    assert res["weather_rows"] == 4 and res["matched"] == 3 and res["abstained"] == 1
    assert res["right_day"] == 2 and res["wrong_day"] == 0 and res["wrong_day_rate"] == 0.0
    assert res["right_place"] == 2 and res["wrong_place"] == 0
    assert res["wrong_claims"] == 0


def test_parse_weather_args_accepts_looking_and_any_rain() -> None:
    assert parse_weather_args("how's the weather looking this weekend") == {"day": "weekend"}
    assert parse_weather_args("any rain tomorrow") == {"day": "tomorrow", "question": "rain"}
    assert parse_weather_args("any snow") == {"day": "coming_hours", "question": "snow"}
    assert parse_weather_args("any rain tomorrow and turn on the light") is None
