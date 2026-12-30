"""Unit and dispatch tests for the strict whole-sentence weather skill."""

from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from onmysayso_memory.memory import MemoryPolicy
from onmysayso_tools.tools import ToolContext, dispatch
from onmysayso_tools.weather_skill import NO_PLACE_MESSAGE, format_weather_answer, parse_weather_args

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _state(
    cond: str = "partlycloudy",
    temp: float = 18,
    unit: str = "°C",
    friendly: str = "Boston Weather",
    forecast: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "state": cond,
        "attributes": {
            "friendly_name": friendly,
            "temperature": temp,
            "temperature_unit": unit,
            **({"forecast": forecast} if forecast is not None else {}),
        },
    }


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
    assert parse_weather_args("will it be sunny") == {"day": "coming_hours"}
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
    today = dt.date(2026, 12, 30)  # Wednesday
    fc = [
        {"datetime": "2026-12-30T12:00:00Z", "condition": "rainy", "temperature": 8, "templow": -1, "precipitation_probability": 70},
        {"datetime": "2026-12-31T12:00:00Z", "condition": "sunny", "temperature": 12, "templow": 2, "precipitation_probability": 5},
        {"datetime": "2027-01-01T12:00:00Z", "condition": "cloudy", "temperature": 6, "templow": 0, "precipitation_probability": 20},
        {"datetime": "2027-01-02T12:00:00Z", "condition": "sunny", "temperature": 11, "templow": 3, "precipitation_probability": 10},
    ]
    st = _state(forecast=fc)
    answers = [
        format_weather_answer(st, day="now", today=today),
        format_weather_answer(st, day="today", question="umbrella", today=today),
        format_weather_answer(st, day="tomorrow", question="umbrella", today=today),
        format_weather_answer(st, day="tonight", question="freeze", today=today),
        format_weather_answer(st, day="tomorrow", question="freeze", today=today),
        format_weather_answer(st, day="friday", today=today),
        format_weather_answer(st, day="monday", today=today),
        format_weather_answer(st, day="now", place="Seattle", today=today, can_web_search=True),
        format_weather_answer(st, day="now", place="Seattle", today=today, can_web_search=False),
        format_weather_answer(None, day="now", today=today),
        format_weather_answer(st, day="today", question="coat", today=today),
        format_weather_answer(st, day="tomorrow", question="sweater", today=today),
        format_weather_answer(st, day="today", question="boots", today=today),
        format_weather_answer(st, day="tomorrow", question="sunscreen", today=today),
        format_weather_answer(st, day="tomorrow", question="nice", today=today),
    ]
    assert "partly cloudy" in answers[0]
    assert answers[1].startswith("Yes, bring an umbrella")
    assert answers[2].startswith("No umbrella needed")
    assert answers[3].startswith("Yes, it may freeze")
    assert answers[4].startswith("No, it shouldn't freeze")
    assert "On Friday" in answers[5] or "On friday" in answers[5]
    assert "don't have forecast data" in answers[6]
    assert "Home Assistant only has weather for Boston Weather, not Seattle" in answers[7]
    assert "search the web" in answers[7] and "partly cloudy" not in answers[7]
    assert "web search isn't available" in answers[8] and "partly cloudy" not in answers[8]
    assert answers[9] == NO_PLACE_MESSAGE
    assert answers[10].startswith("Yes, bring a coat")
    assert answers[11].startswith("Yes, a sweater")
    assert answers[12].startswith("Yes, wear boots")
    assert answers[13].startswith("Yes, wear sunscreen")
    assert answers[14].startswith("Yes, tomorrow looks nice")
    for ans in answers:
        assert 1 <= _sentences(ans) <= 2, ans

    multi = format_weather_answer(st, day="week", today=today)
    assert 2 <= _sentences(multi) <= 3, multi
    assert "Wednesday" in multi and "Thursday" in multi

    no_fc = _state(cond="cloudy", temp=14)
    coming = format_weather_answer(no_fc, day="coming_hours", today=today)
    assert "don't have forecast data for the coming hours" in coming


def test_freeze_uses_fahrenheit_threshold() -> None:
    today = dt.date(2026, 12, 30)
    st = _state(unit="°F", forecast=[{"datetime": "2026-12-30T22:00:00Z", "condition": "clear-night", "temperature": 40, "templow": 31}])
    assert format_weather_answer(st, day="tonight", question="freeze", today=today).startswith("Yes, it may freeze")
    st_warm = _state(unit="°F", forecast=[{"datetime": "2026-12-30T22:00:00Z", "condition": "clear-night", "temperature": 50, "templow": 34}])
    assert format_weather_answer(st_warm, day="tonight", question="freeze", today=today).startswith("No, it shouldn't freeze")


def test_dispatch_weather_with_args_uses_ha_state_and_web_offer_flag() -> None:
    class _Ha:
        def state(self, _eid: str) -> dict[str, Any]:
            return _state(cond="rainy", temp=10)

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
