"""Tests for weather without Home Assistant (Open-Meteo seam, bounds, fallback, config, and admin metadata)."""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import re
import sys
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from onmysayso_memory.memory import MemoryPolicy
from onmysayso_tools.ha import HaClient, HaError, _NoRedirect
from onmysayso_tools.tools import ToolContext, dispatch, fetch_open_meteo
from onmysayso_tools.weather_skill import (
    DEFAULT_OPEN_METEO_CACHE,
    OPEN_METEO_ATTRIBUTION,
    OPEN_METEO_CACHE_TTL_S,
    OPEN_METEO_MAX_BYTES,
    NO_PLACE_MESSAGE,
    PRIVATE_WEATHER_MESSAGE,
    SET_PLACE_MESSAGE,
    WEATHER_OFF_MESSAGE,
    WEATHER_SKILL,
    OpenMeteoCache,
    WeatherPlace,
    WeatherProviderError,
    build_open_meteo_url,
    check_open_meteo_url,
    format_weather_answer,
    parse_open_meteo_response,
    same_place,
    wmo_condition,
)

ROOT = Path(__file__).resolve().parents[1]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

HOME = ZoneInfo("America/New_York")
PLACE = WeatherPlace(name="Boston", latitude=42.3601, longitude=-71.0589)


def _open_meteo_json(
    *,
    temp_unit: str = "°C",
    wind_unit: str = "km/h",
    cur_code: int = 3,
    cur_temp: float = 4.2,
    cur_is_day: int = 1,
    utc_offset_s: int = -18000,
    start_date: dt.date | None = None,
) -> dict[str, Any]:
    """Recorded-looking Open-Meteo /v1/forecast JSON body."""
    base = start_date or dt.datetime.now(HOME).date()
    days = [(base + dt.timedelta(days=i)).isoformat() for i in range(7)]
    hours: list[str] = []
    h_codes: list[int] = []
    h_temps: list[float] = []
    h_probs: list[int] = []
    h_precip: list[float] = []
    h_winds: list[float] = []
    h_hum: list[int] = []
    h_is_day: list[int] = []
    for d_idx, d_str in enumerate(days):
        for hr in range(24):
            hours.append(f"{d_str}T{hr:02d}:00")
            h_is_day.append(1 if 7 <= hr < 17 else 0)
            if d_idx == 0 and hr >= 18:
                h_codes.append(0)
                h_temps.append(-3.0)
                h_probs.append(10)
                h_precip.append(0.0)
            elif d_idx == 1:
                h_codes.append(61)
                h_temps.append(5.5)
                h_probs.append(80)
                h_precip.append(2.4)
            else:
                h_codes.append(0)
                h_temps.append(8.0)
                h_probs.append(5)
                h_precip.append(0.0)
            h_winds.append(12.0)
            h_hum.append(65)
    return {
        "latitude": 42.4,
        "longitude": -71.1,
        "utc_offset_seconds": utc_offset_s,
        "timezone": "America/New_York",
        "timezone_abbreviation": "EST",
        "current_units": {
            "time": "iso8601",
            "temperature_2m": temp_unit,
            "relative_humidity_2m": "%",
            "precipitation": "mm",
            "weather_code": "wmo code",
            "wind_speed_10m": wind_unit,
            "is_day": "",
        },
        "current": {
            "time": f"{days[0]}T12:00",
            "temperature_2m": cur_temp,
            "relative_humidity_2m": 72,
            "precipitation": 0.0,
            "weather_code": cur_code,
            "wind_speed_10m": 15.0,
            "is_day": cur_is_day,
        },
        "hourly_units": {
            "time": "iso8601",
            "temperature_2m": temp_unit,
            "relative_humidity_2m": "%",
            "precipitation_probability": "%",
            "precipitation": "mm",
            "weather_code": "wmo code",
            "wind_speed_10m": wind_unit,
            "is_day": "",
        },
        "hourly": {
            "time": hours,
            "temperature_2m": h_temps,
            "relative_humidity_2m": h_hum,
            "precipitation_probability": h_probs,
            "precipitation": h_precip,
            "weather_code": h_codes,
            "wind_speed_10m": h_winds,
            "is_day": h_is_day,
        },
        "daily_units": {
            "time": "iso8601",
            "weather_code": "wmo code",
            "temperature_2m_max": temp_unit,
            "temperature_2m_min": temp_unit,
            "precipitation_probability_max": "%",
            "precipitation_sum": "mm",
            "wind_speed_10m_max": wind_unit,
            "uv_index_max": "",
        },
        "daily": {
            "time": days,
            "weather_code": [3, 61, 0, 71, 2, 0, 3],
            "temperature_2m_max": [6.0, 7.5, 9.0, 1.0, 8.0, 10.0, 6.0],
            "temperature_2m_min": [-2.0, 2.0, 1.0, -5.0, 0.0, 2.0, 1.0],
            "precipitation_probability_max": [20, 85, 5, 90, 15, 0, 30],
            "precipitation_sum": [0.0, 6.5, 0.0, 4.0, 0.0, 0.0, 0.5],
            "wind_speed_10m_max": [18.0, 24.0, 10.0, 35.0, 14.0, 9.0, 16.0],
            "uv_index_max": [1.5, 1.0, 3.5, 0.8, 2.0, 4.0, 1.2],
        },
    }


class _FakeResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_a: Any) -> None:
        pass


class _Opener:
    def __init__(self, body: bytes | dict[str, Any] | Exception, *, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.urls: list[str] = []

    def __call__(self, req: Any, timeout: float = 0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        self.urls.append(url)
        if isinstance(self.body, Exception):
            raise self.body
        raw = self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode("utf-8")
        return _FakeResp(raw, status=self.status)


def _ctx(
    *,
    ha: Any = None,
    weather_cfg: dict[str, Any] | None = None,
    opener: Any = None,
    child: bool = False,
    private: bool = False,
    guest: bool = False,
    user: str = "Tester",
    seconds_left: Any = None,
) -> ToolContext:
    extra = {} if weather_cfg is None else {"weather": weather_cfg}
    assistant = SimpleNamespace(
        c=SimpleNamespace(ha=ha),
        timers=SimpleNamespace(tz_name="America/New_York"),
        _weather=lambda: "ha-fallback",
        skill_extra=extra,
    )
    if seconds_left is not None:
        assistant.seconds_left = seconds_left
    kw: dict[str, Any] = {} if opener is None else {"opener": opener}
    return ToolContext(assistant=assistant, memory=MemoryPolicy(None), user=user, session="s1",
                       child=child, private=private, guest=guest, **kw)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    DEFAULT_OPEN_METEO_CACHE.clear()


def test_build_url_rounds_coordinates_and_omits_place_name_and_words() -> None:
    url = build_open_meteo_url(PLACE, days=7, temperature_unit="celsius", wind_speed_unit="kmh")
    assert url.startswith("https://api.open-meteo.com/v1/forecast?")
    assert "latitude=42.4" in url
    assert "longitude=-71.1" in url
    assert "42.3601" not in url and "-71.0589" not in url
    assert "Boston" not in url and "boston" not in url.lower()
    assert "forecast_days=7" in url
    assert "temperature_unit=celsius" in url
    assert "wind_speed_unit=kmh" in url
    assert WeatherPlace("Eq", -0.04, 0.04).rounded_latitude == 0.0
    assert str(WeatherPlace("Eq", -0.04, 0.04).rounded_latitude) == "0.0"


def test_parse_open_meteo_json_and_shared_formatter_answers_like_ha() -> None:
    now = dt.datetime(2026, 12, 30, 12, 0, tzinfo=HOME)
    payload = _open_meteo_json(start_date=now.date())
    om = parse_open_meteo_response(payload, place_name="Boston")
    assert om.source_name == "Open-Meteo"
    assert om.state["state"] == "cloudy"
    assert om.state["attributes"]["friendly_name"] == "Boston"
    assert om.state["attributes"]["temperature"] == 4.2
    assert om.state["attributes"]["temperature_unit"] == "°C"
    assert len(om.daily) == 7
    assert len(om.hourly) == 7 * 24

    def ask_om(**kw: Any) -> str:
        return format_weather_answer(
            om.state, now=now, forecast=lambda k: {"daily": om.daily, "hourly": om.hourly}.get(k),
            source_name=om.source_name, **kw,
        )

    assert ask_om(day="now") == "It's cloudy and 4.2 degrees Celsius outside."
    assert ask_om(day="tomorrow", question="rain").startswith("Yes, rain is likely tomorrow")
    assert ask_om(day="tomorrow", question="umbrella").startswith("Yes, bring an umbrella tomorrow")
    assert ask_om(day="tonight", question="freeze").startswith("Yes, it may freeze tonight")
    assert ask_om(day="friday").startswith("On Friday it looks sunny")
    assert ask_om(day="week").startswith("Over the next few days: Wednesday cloudy")
    assert ask_om(day="now", place="Seattle").startswith("Open-Meteo only has weather for Boston, not Seattle")
    assert ask_om(day="now", place="Seattle", can_web_search=True).startswith(
        "Open-Meteo only has weather for Boston, not Seattle. I can search the web"
    )
    # Missing wind in Open-Meteo attributes names Open-Meteo, not Home Assistant.
    bare = {"state": "cloudy", "attributes": {"friendly_name": "Boston", "temperature_unit": "°C"}}
    assert "Open-Meteo doesn't say." in format_weather_answer(bare, day="now", question="windy", source_name="Open-Meteo")


def test_recorded_ha_and_open_meteo_shapes_share_one_formatter() -> None:
    now = dt.datetime(2026, 12, 30, 12, 0, tzinfo=HOME)
    ha_state = {"state": "rainy", "attributes": {"friendly_name": "Boston", "temperature": 6.0, "temperature_unit": "°C", "wind_speed_unit": "km/h"}}
    ha_daily = [{"datetime": "2026-12-31T17:00:00+00:00", "condition": "rainy", "temperature": 7.5, "templow": 2.0, "precipitation_probability": 85}]
    om = parse_open_meteo_response(_open_meteo_json(cur_code=61, cur_temp=6.0, start_date=now.date()), place_name="Boston")
    ha_out = format_weather_answer(ha_state, day="tomorrow", question="umbrella", now=now, forecast=lambda k: ha_daily if k == "daily" else [])
    om_out = format_weather_answer(om.state, day="tomorrow", question="umbrella", now=now, forecast=lambda k: om.daily if k == "daily" else [], source_name=om.source_name)
    assert ha_out == om_out


def test_wmo_codes_and_fahrenheit_units() -> None:
    assert wmo_condition(0, is_day=True) == "sunny"
    assert wmo_condition(0, is_day=False) == "clear-night"
    assert wmo_condition(65) == "pouring"
    assert wmo_condition(75) == "snowy"
    assert wmo_condition(95) == "lightning"
    assert wmo_condition(999) == "unknown"
    assert wmo_condition(True) == "unknown"
    f_data = parse_open_meteo_response(_open_meteo_json(temp_unit="°F", wind_unit="mp/h"), place_name="Boston")
    assert f_data.state["attributes"]["temperature_unit"] == "°F"
    assert f_data.state["attributes"]["wind_speed_unit"] == "mph"


def test_fixed_host_and_redirect_refusal() -> None:
    check_open_meteo_url("https://api.open-meteo.com/v1/forecast?latitude=42.4&longitude=-71.1")
    for bad in (
        "http://api.open-meteo.com/v1/forecast?latitude=42.4&longitude=-71.1",
        "https://evil.example/v1/forecast?latitude=42.4&longitude=-71.1",
        "https://api.open-meteo.com:8443/v1/forecast?latitude=42.4&longitude=-71.1",
        "https://api.open-meteo.com/v2/other?latitude=42.4&longitude=-71.1",
        "https://user:pass@api.open-meteo.com/v1/forecast?latitude=42.4&longitude=-71.1",
        "https://api.open-meteo.com/v1/forecast#frag",
    ):
        with pytest.raises(WeatherProviderError):
            check_open_meteo_url(bad)

    # _NoRedirect returns None so urllib never follows a redirect.
    assert _NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://evil.example/") is None
    # Defense in depth on 3xx status and HTTPError.
    redir_status = _Opener(_open_meteo_json(), status=302)
    with pytest.raises(WeatherProviderError, match="redirect"):
        fetch_open_meteo(PLACE, timeout=1.0, opener=redir_status, cache=OpenMeteoCache())
    redir_err = _Opener(urllib.error.HTTPError("https://api.open-meteo.com/v1/forecast", 301, "Moved", {}, None))
    with pytest.raises(WeatherProviderError, match="redirect"):
        fetch_open_meteo(PLACE, timeout=1.0, opener=redir_err, cache=OpenMeteoCache())


def test_size_limit_under_and_past() -> None:
    base = json.dumps(_open_meteo_json()).encode("utf-8")
    just_under = base + b" " * (OPEN_METEO_MAX_BYTES - len(base))
    assert len(just_under) == OPEN_METEO_MAX_BYTES
    data = fetch_open_meteo(PLACE, timeout=1.0, opener=_Opener(just_under), cache=OpenMeteoCache())
    assert data.source_name == "Open-Meteo"

    past = base + b" " * (OPEN_METEO_MAX_BYTES - len(base) + 1)
    assert len(past) == OPEN_METEO_MAX_BYTES + 1
    with pytest.raises(WeatherProviderError, match="too large"):
        fetch_open_meteo(PLACE, timeout=1.0, opener=_Opener(past), cache=OpenMeteoCache())


def test_cache_hits_under_ttl_and_refetches_past_ttl() -> None:
    now_t = [100.0]
    cache = OpenMeteoCache(ttl_s=OPEN_METEO_CACHE_TTL_S, clock=lambda: now_t[0])
    opener = _Opener(_open_meteo_json())
    fetch_open_meteo(PLACE, timeout=1.0, opener=opener, cache=cache)
    # Different raw coordinates that round to the exact same 1-decimal grid reuse the cache.
    same_grid = WeatherPlace(name="Cambridge", latitude=42.39, longitude=-71.09)
    now_t[0] = 100.0 + OPEN_METEO_CACHE_TTL_S - 0.1
    fetch_open_meteo(same_grid, timeout=1.0, opener=opener, cache=cache)
    assert len(opener.urls) == 1

    now_t[0] = 100.0 + OPEN_METEO_CACHE_TTL_S
    fetch_open_meteo(PLACE, timeout=1.0, opener=opener, cache=cache)
    assert len(opener.urls) == 2

    # Errors are not cached.
    bad_cache = OpenMeteoCache(ttl_s=OPEN_METEO_CACHE_TTL_S, clock=lambda: now_t[0])
    fail = _Opener(TimeoutError("slow"))
    with pytest.raises(WeatherProviderError) as exc:
        fetch_open_meteo(PLACE, timeout=1.0, opener=fail, cache=bad_cache)
    assert exc.value.timed_out is True
    assert bad_cache.get((42.4, -71.1, 7, "celsius", "kmh")) is None


def test_auto_source_selection_fallback_and_privacy_for_children() -> None:
    om_opener = _Opener(_open_meteo_json())

    # 1. auto with no HA token and no place -> says what to set, nothing leaves the house.
    no_ha = HaClient(token=None, url="http://127.0.0.1:9")
    out = dispatch("weather", {"day": "tomorrow"}, _ctx(ha=no_ha, weather_cfg={"source": "auto", "place": None}, opener=om_opener))
    assert out == SET_PLACE_MESSAGE and om_opener.urls == []

    # 2. auto with no HA token and place set -> uses Open-Meteo (even for a child turn).
    child_out = dispatch(
        "weather", {"day": "tomorrow", "question": "rain"},
        _ctx(ha=no_ha, weather_cfg={"source": "auto", "place": {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}},
             opener=om_opener, child=True, user="Child"),
    )
    assert child_out.startswith("Yes, rain is likely tomorrow")
    assert len(om_opener.urls) == 1
    assert "Child" not in om_opener.urls[0] and "Boston" not in om_opener.urls[0] and "rain" not in om_opener.urls[0]

    # 3. Foreign place does NOT call Open-Meteo (even on a cold cache) and offers no web search to a child.
    DEFAULT_OPEN_METEO_CACHE.clear()
    foreign_opener = _Opener(_open_meteo_json())
    foreign = dispatch(
        "weather", {"day": "now", "place": "Seattle"},
        _ctx(ha=no_ha, weather_cfg={"source": "open_meteo", "place": {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}},
             opener=foreign_opener, child=True),
    )
    assert "Open-Meteo only has weather for Boston, not Seattle, and web search isn't available" in foreign
    assert foreign_opener.urls == []

    # 4. auto with working HA -> uses HA and never contacts Open-Meteo.
    DEFAULT_OPEN_METEO_CACHE.clear()
    om_unused = _Opener(_open_meteo_json())

    class _WorkingHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "sunny", "attributes": {"friendly_name": "Home", "temperature": 21, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            return []

    ha_out = dispatch(
        "weather", {"day": "now"},
        _ctx(ha=_WorkingHa(), weather_cfg={"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}}, opener=om_unused),
    )
    assert ha_out == "It's sunny and 21 degrees Celsius outside." and om_unused.urls == []

    # 5. auto with failing HA and place set -> falls back to Open-Meteo.
    class _FailingHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            raise HaError("down", "Home Assistant could not be reached")

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            raise HaError("down", "Home Assistant could not be reached")

    fb_opener = _Opener(_open_meteo_json())
    fb_out = dispatch(
        "weather", {"day": "tomorrow", "question": "rain"},
        _ctx(ha=_FailingHa(), weather_cfg={"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}}, opener=fb_opener),
    )
    assert fb_out.startswith("Yes, rain is likely tomorrow") and len(fb_opener.urls) == 1

    # 5b. auto with genuinely blocking HA and place set -> falls back to Open-Meteo within the overall deadline.
    release = threading.Event()

    class _SlowHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            release.wait(5.0)
            return {"state": "sunny", "attributes": {"friendly_name": "Home", "temperature": 21, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            release.wait(5.0)
            return []

    DEFAULT_OPEN_METEO_CACHE.clear()
    slow_fb_opener = _Opener(_open_meteo_json())
    started = time.monotonic()
    try:
        slow_fb_out = dispatch(
            "weather", {"day": "tomorrow", "question": "rain"},
            _ctx(
                ha=_SlowHa(),
                weather_cfg={"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}},
                opener=slow_fb_opener,
                seconds_left=lambda: 1.5 - (time.monotonic() - started),
            ),
        )
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert slow_fb_out.startswith("Yes, rain is likely tomorrow") and len(slow_fb_opener.urls) == 1
    assert elapsed < 1.5, f"slow HA fallback took {elapsed:.2f}s"

    # 6. auto with both failing -> honest sentence naming both.
    DEFAULT_OPEN_METEO_CACHE.clear()
    both_fail = dispatch(
        "weather", {"day": "tomorrow"},
        _ctx(ha=_FailingHa(), weather_cfg={"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}},
             opener=_Opener(OSError("no net"))),
    )
    assert both_fail == "Neither Home Assistant nor Open-Meteo could give me the weather right now."

    # 7. home_assistant explicit mode does NOT fall back to Open-Meteo.
    ha_only_om = _Opener(_open_meteo_json())
    ha_only_out = dispatch(
        "weather", {"day": "tomorrow"},
        _ctx(ha=_FailingHa(), weather_cfg={"source": "home_assistant", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}}, opener=ha_only_om),
    )
    assert ha_only_out == "I can't look at the weather: Home Assistant could not be reached." and ha_only_om.urls == []

    # 8. off mode calls neither HA nor Open-Meteo.
    off_om = _Opener(_open_meteo_json())
    off_out = dispatch(
        "weather", {"day": "now"},
        _ctx(ha=_WorkingHa(), weather_cfg={"source": "off", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}}, opener=off_om),
    )
    assert off_out == WEATHER_OFF_MESSAGE and off_om.urls == []


def test_skill_description_unchanged_and_rights_preserved() -> None:
    assert WEATHER_SKILL.description == (
        "Check current weather, today, tonight, tomorrow, a named day, or the next few days, "
        "plus rain, freeze, and clothing questions."
    )
    assert WEATHER_SKILL.egress is False
    assert WEATHER_SKILL.allow_child is True
    assert WEATHER_SKILL.allow_guest is True
    assert WEATHER_SKILL.allow_private is True
    assert "rounded to one decimal" in WEATHER_SKILL.egress_note
    assert "private turns" in WEATHER_SKILL.egress_note
    assert "No extra data sent" not in WEATHER_SKILL.leaves_house()
    assert "CC BY 4.0" in OPEN_METEO_ATTRIBUTION


def test_config_validation_for_weather_section() -> None:
    from household.config import _parse_weather

    assert _parse_weather(None).source == "auto"
    assert _parse_weather(None).place is None
    assert _parse_weather({"source": "auto", "place": {"name": "South Pole", "latitude": -90, "longitude": 180}}).place is not None
    assert _parse_weather({"source": "off"}).startup_note(ha_ready=True) is not None
    assert _parse_weather({"source": "open_meteo"}).startup_note(ha_ready=False) is not None
    assert _parse_weather({"source": "auto"}).startup_note(ha_ready=False) is not None
    assert _parse_weather({"source": "auto"}).startup_note(ha_ready=True) is None

    for bad in (
        "auto",
        {"source": "bogus"},
        {"extra": 1},
        {"place": "Boston"},
        {"place": {"name": "Boston", "latitude": 42.0, "longitude": -71.0, "extra": 1}},
        {"place": {"name": "", "latitude": 42.0, "longitude": -71.0}},
        {"place": {"name": "Boston", "latitude": 90.01, "longitude": -71.0}},
        {"place": {"name": "Boston", "latitude": -90.01, "longitude": -71.0}},
        {"place": {"name": "Boston", "latitude": 42.0, "longitude": 180.01}},
        {"place": {"name": "Boston", "latitude": 42.0, "longitude": -180.01}},
        {"place": {"name": "Boston", "latitude": True, "longitude": -71.0}},
        {"place": {"name": "Boston", "latitude": float("nan"), "longitude": -71.0}},
        {"place": {"name": "Boston", "latitude": 42.0}},
    ):
        with pytest.raises(ValueError):
            _parse_weather(bad)


def test_admin_destinations_and_apply_known_keys() -> None:
    import importlib.util

    from household_admin.destinations import destinations
    from household_admin.words import _goes_out
    from household.config import WeatherConfig, WeatherPlace as CfgPlace, parse_config

    assert not [d for d in destinations({}) if d.service == "weather"]
    assert not [d for d in destinations({"weather": {"source": "off", "place": {"name": "Boston", "latitude": 42.3, "longitude": -71.1}}}) if d.service == "weather"]
    assert not [d for d in destinations({"weather": {"source": "home_assistant", "place": {"name": "Boston", "latitude": 42.3, "longitude": -71.1}}}) if d.service == "weather"]
    om_dest = [d for d in destinations({"weather": {"source": "auto", "place": {"name": "Boston", "latitude": 42.3, "longitude": -71.1}}}) if d.service == "weather"]
    assert len(om_dest) == 1 and om_dest[0].to == "https://api.open-meteo.com:443" and om_dest[0].keys == ()

    base = {
        "version": 1, "state_dir": "/tmp/s", "devices": [],
        "llm": {"url": "http://127.0.0.1:8000/v1", "model": "m"},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
        "weather": {"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}},
    }
    cfg = parse_config(base, environ={})
    assert isinstance(cfg.weather, WeatherConfig)
    assert cfg.weather.place == CfgPlace("Boston", 42.36, -71.06)
    assert re.search(r"(^|[\s(])api\.open-meteo\.com($|[\s),.;])", _goes_out(cfg)["weather"])

    spec = importlib.util.spec_from_file_location("apply_mod", ROOT / "deploy/household-admin/onmysayso-admin-apply.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "weather" in mod.KNOWN_KEYS[""]
    assert mod.KNOWN_KEYS["weather"] == frozenset({"source", "place", "units"})
    assert mod.KNOWN_KEYS["weather.place"] == frozenset({"name", "latitude", "longitude"})
    mod._check_keys({"weather": {"source": "open_meteo", "place": {"name": "Boston", "latitude": 42.4, "longitude": -71.1}}})
    with pytest.raises(mod.ApplyError, match="unknown key"):
        mod._check_keys({"weather": {"source": "open_meteo", "bogus": 1}})
    with pytest.raises(mod.ApplyError, match="unknown key"):
        mod._check_keys({"weather": {"place": {"name": "Boston", "latitude": 42.4, "longitude": -71.1, "zip": "02101"}}})


def test_private_turn_blocks_open_meteo_and_uses_ha_when_available() -> None:
    place_cfg = {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}
    no_ha = HaClient(token=None, url="http://127.0.0.1:9")

    # Explicit open_meteo on a private turn sends nothing and says so in one sentence.
    om_opener = _Opener(_open_meteo_json())
    out = dispatch("weather", {"day": "tomorrow"}, _ctx(ha=no_ha, weather_cfg={"source": "open_meteo", "place": place_cfg}, opener=om_opener, private=True))
    assert out == PRIVATE_WEATHER_MESSAGE and om_opener.urls == []

    # auto without HA on a private turn sends nothing.
    out_auto = dispatch("weather", {"day": "now"}, _ctx(ha=no_ha, weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener, private=True))
    assert out_auto == PRIVATE_WEATHER_MESSAGE and om_opener.urls == []

    # auto with working HA on a private turn uses HA and never contacts Open-Meteo.
    class _WorkingHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "sunny", "attributes": {"friendly_name": "Home", "temperature": 19, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            return []

    ha_out = dispatch("weather", {"day": "now"}, _ctx(ha=_WorkingHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener, private=True))
    assert ha_out == "It's sunny and 19 degrees Celsius outside." and om_opener.urls == []

    # auto with unavailable HA on a private turn refuses instead of contacting Open-Meteo.
    class _UnavailableHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "unavailable", "attributes": {}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            return []

    unavail_out = dispatch("weather", {"day": "tomorrow"}, _ctx(ha=_UnavailableHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener, private=True))
    assert unavail_out == PRIVATE_WEATHER_MESSAGE and om_opener.urls == []

    # auto with HA state working but requested forecast failing on a private turn refuses without contacting Open-Meteo.
    class _NoForecastHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "sunny", "attributes": {"friendly_name": "Home", "temperature": 19, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            raise HaError("down", "Home Assistant has no such forecast")

    nf_out = dispatch("weather", {"day": "tomorrow"}, _ctx(ha=_NoForecastHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener, private=True))
    assert nf_out == PRIVATE_WEATHER_MESSAGE and om_opener.urls == []


def test_auto_falls_back_on_unavailable_unknown_and_forecast_failure() -> None:
    place_cfg = {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}

    for bad_state in ("unavailable", "unknown", ""):
        DEFAULT_OPEN_METEO_CACHE.clear()
        om_opener = _Opener(_open_meteo_json())

        class _StateHa:
            has_token = True

            def __init__(self, st: str) -> None:
                self._st = st

            def state(self, _eid: str) -> dict[str, Any]:
                return {"state": self._st, "attributes": {"friendly_name": "Home"}}

            def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
                return []

        out = dispatch("weather", {"day": "tomorrow", "question": "rain"},
                       _ctx(ha=_StateHa(bad_state), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener))
        assert out.startswith("Yes, rain is likely tomorrow") and len(om_opener.urls) == 1, bad_state

    # Forecast HaError falls back to Open-Meteo even when current state succeeded.
    class _ForecastErrorHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "cloudy", "attributes": {"friendly_name": "Home", "temperature": 10, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            raise HaError("no forecast", "Home Assistant has no such forecast")

    DEFAULT_OPEN_METEO_CACHE.clear()
    om_opener2 = _Opener(_open_meteo_json())
    out2 = dispatch("weather", {"day": "tomorrow", "question": "rain"},
                    _ctx(ha=_ForecastErrorHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener2))
    assert out2.startswith("Yes, rain is likely tomorrow") and len(om_opener2.urls) == 1

    # Forecast TimeoutError (real blocking) falls back to Open-Meteo within overall deadline.
    release = threading.Event()

    class _SlowForecastHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            return {"state": "cloudy", "attributes": {"friendly_name": "Home", "temperature": 10, "temperature_unit": "°C"}}

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            release.wait(5.0)
            return []

    DEFAULT_OPEN_METEO_CACHE.clear()
    om_opener3 = _Opener(_open_meteo_json())
    started = time.monotonic()
    try:
        out3 = dispatch(
            "weather", {"day": "tomorrow", "question": "rain"},
            _ctx(ha=_SlowForecastHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=om_opener3,
                 seconds_left=lambda: 1.5 - (time.monotonic() - started)),
        )
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert out3.startswith("Yes, rain is likely tomorrow") and len(om_opener3.urls) == 1
    assert elapsed < 1.5, f"slow forecast fallback took {elapsed:.2f}s"


def test_slow_trickle_body_enforces_overall_deadline() -> None:
    payload = json.dumps(_open_meteo_json()).encode("utf-8")

    class _TrickleResp:
        status = 200

        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0

        def read(self, n: int = -1) -> bytes:
            time.sleep(0.06)
            chunk = self._data[self._pos:self._pos + 16]
            self._pos += len(chunk)
            return chunk

        def __enter__(self) -> _TrickleResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def trickle_opener(_req: Any, timeout: float = 0) -> _TrickleResp:
        return _TrickleResp(payload)

    started = time.monotonic()
    with pytest.raises(WeatherProviderError) as exc:
        fetch_open_meteo(PLACE, timeout=0.2, opener=trickle_opener, cache=OpenMeteoCache())
    elapsed = time.monotonic() - started
    assert exc.value.timed_out is True
    assert elapsed < 0.6, f"trickle read took {elapsed:.2f}s"


def test_night_hourly_clear_sky_is_not_sunny() -> None:
    url = build_open_meteo_url(PLACE)
    assert "is_day" in url.split("hourly=", 1)[1].split("&", 1)[0]

    now = dt.datetime(2026, 12, 30, 12, 0, tzinfo=HOME)
    payload = _open_meteo_json(start_date=now.date())
    # Make tonight (Dec 30 18:00 through Dec 31 06:00) clear at night so sunny->No and clear->Yes.
    for i, stamp in enumerate(payload["hourly"]["time"]):
        if stamp.startswith("2026-12-31T0") and int(stamp[11:13]) < 6:
            payload["hourly"]["weather_code"][i] = 0
            payload["hourly"]["precipitation_probability"][i] = 5
            payload["hourly"]["precipitation"][i] = 0.0
    om = parse_open_meteo_response(payload, place_name="Boston")
    # 20:00 (night) has code 0 and is_day 0 -> clear-night, never sunny.
    evening = [e for e in om.hourly if e["datetime"].startswith("2026-12-30T20:00")]
    assert evening and evening[0]["condition"] == "clear-night"
    # 2026-12-31 morning/afternoon is rainy, 2027-01-01 10:00 (day) has code 0 and is_day 1 -> sunny.
    daytime = [e for e in om.hourly if e["datetime"].startswith("2027-01-01T10:00")]
    assert daytime and daytime[0]["condition"] == "sunny"

    sunny_tonight = format_weather_answer(
        om.state, day="tonight", question="sunny", now=now,
        forecast=lambda k: {"daily": om.daily, "hourly": om.hourly}.get(k), source_name=om.source_name,
    )
    clear_tonight = format_weather_answer(
        om.state, day="tonight", question="clear", now=now,
        forecast=lambda k: {"daily": om.daily, "hourly": om.hourly}.get(k), source_name=om.source_name,
    )
    assert sunny_tonight.startswith("No, it doesn't look sunny tonight")
    assert clear_tonight.startswith("Yes, it looks clear tonight")


def test_dst_transition_hours_use_place_timezone_offsets() -> None:
    # Spring forward in America/New_York: 2026-03-08 02:00 jumps to 03:00 (-05:00 -> -04:00).
    spring_payload = {
        "timezone": "America/New_York",
        "utc_offset_seconds": -18000,
        "hourly_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
        "hourly": {
            "time": ["2026-03-08T01:00", "2026-03-08T03:00", "2026-03-08T04:00"],
            "weather_code": [0, 0, 61],
            "temperature_2m": [1.0, 2.0, 3.0],
            "is_day": [0, 0, 0],
        },
    }
    spring = parse_open_meteo_response(spring_payload, place_name="Boston")
    assert spring.hourly[0]["datetime"] == "2026-03-08T01:00:00-05:00"
    assert spring.hourly[1]["datetime"] == "2026-03-08T03:00:00-04:00"
    assert spring.hourly[2]["datetime"] == "2026-03-08T04:00:00-04:00"

    # Fall back in America/New_York: 2026-11-01 01:00 happens twice (-04:00 then -05:00).
    fall_payload = {
        "timezone": "America/New_York",
        "utc_offset_seconds": -14400,
        "hourly_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
        "hourly": {
            "time": ["2026-11-01T00:00", "2026-11-01T01:00", "2026-11-01T01:00", "2026-11-01T02:00"],
            "weather_code": [0, 0, 61, 3],
            "temperature_2m": [8.0, 7.0, 6.0, 5.0],
            "is_day": [0, 0, 0, 0],
        },
    }
    fall = parse_open_meteo_response(fall_payload, place_name="Boston")
    assert [e["datetime"] for e in fall.hourly] == [
        "2026-11-01T00:00:00-04:00",
        "2026-11-01T01:00:00-04:00",
        "2026-11-01T01:00:00-05:00",
        "2026-11-01T02:00:00-05:00",
    ]


def test_daily_forecast_answered_when_current_missing_and_no_none_degrees() -> None:
    now = dt.datetime(2026, 12, 30, 12, 0, tzinfo=HOME)
    no_cur = _open_meteo_json(start_date=now.date())
    del no_cur["current"]
    om = parse_open_meteo_response(no_cur, place_name="Boston")
    assert om.state["state"] == "unknown"

    tomorrow = format_weather_answer(
        om.state, day="tomorrow", question="rain", now=now,
        forecast=lambda k: {"daily": om.daily, "hourly": om.hourly}.get(k), source_name=om.source_name,
    )
    assert tomorrow.startswith("Yes, rain is likely tomorrow")
    assert format_weather_answer(om.state, day="now", now=now, source_name=om.source_name) == NO_PLACE_MESSAGE
    assert format_weather_answer(om.state, day="tomorrow", now=now, forecast=None, source_name=om.source_name) == NO_PLACE_MESSAGE
    past = format_weather_answer(om.state, day="today", part="morning", now=dt.datetime(2026, 12, 30, 13, 0, tzinfo=HOME),
                                 forecast=lambda _k: [], source_name=om.source_name)
    assert "unknown" not in past.lower()

    # Valid current weather code with missing or non-finite temperature never says "None degrees" or "nan".
    for bad_temp in (None, float("nan"), float("inf")):
        payload = _open_meteo_json(start_date=now.date())
        if bad_temp is None:
            del payload["current"]["temperature_2m"]
        else:
            payload["current"]["temperature_2m"] = bad_temp
        om2 = parse_open_meteo_response(payload, place_name="Boston")
        said = format_weather_answer(om2.state, day="now", now=now, source_name=om2.source_name)
        assert said == "It's cloudy outside."
        assert "None" not in said and "nan" not in said.lower() and "inf" not in said.lower()


def test_place_names_require_normalized_exact_match() -> None:
    assert same_place("Boston", "boston") is True
    assert same_place("  new   york, ", "New York") is True
    assert same_place("York", "New York") is False
    assert same_place("New York", "York") is False
    assert same_place("Los", "Los Angeles") is False

    ny_cfg = {"name": "New York", "latitude": 40.7128, "longitude": -74.0060}
    no_ha = HaClient(token=None, url="http://127.0.0.1:9")
    opener = _Opener(_open_meteo_json())
    out = dispatch("weather", {"day": "now", "place": "York"},
                   _ctx(ha=no_ha, weather_cfg={"source": "open_meteo", "place": ny_cfg}, opener=opener))
    assert "Open-Meteo only has weather for New York, not York" in out
    assert opener.urls == []


def test_fallback_failure_logs_sanitized_reason_without_coordinates(caplog: pytest.LogCaptureFixture) -> None:
    class _FailingHa:
        has_token = True

        def state(self, _eid: str) -> dict[str, Any]:
            raise HaError("down", "Home Assistant could not be reached")

        def weather_forecast(self, _eid: str, _kind: str) -> list[dict[str, Any]]:
            raise HaError("down", "Home Assistant could not be reached")

    place_cfg = {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}
    with caplog.at_level(logging.WARNING, logger="onmysayso_tools.tools"):
        out = dispatch("weather", {"day": "tomorrow"},
                       _ctx(ha=_FailingHa(), weather_cfg={"source": "auto", "place": place_cfg}, opener=_Opener(TimeoutError("slow"))))
    assert out == "Neither Home Assistant nor Open-Meteo could give me the weather right now."
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "Open-Meteo took too long to answer" in joined
    assert "42.3601" not in joined and "-71.0589" not in joined and "42.4" not in joined and "-71.1" not in joined
    assert "api.open-meteo.com" not in joined


def test_units_of_the_household_are_asked_for_and_checked() -> None:
    from household.config import _parse_weather

    boston = {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}
    for units, wanted in (("imperial", ("temperature_unit=fahrenheit", "wind_speed_unit=mph")), ("metric", ("temperature_unit=celsius", "wind_speed_unit=kmh"))):
        opener = _Opener(_open_meteo_json())
        weather = _parse_weather({"source": "open_meteo", "place": boston, "units": units}).as_dict()
        dispatch("weather", {"day": "now"}, _ctx(ha=HaClient(token=None, url="http://127.0.0.1:9"), weather_cfg=weather, opener=opener))
        assert len(opener.urls) == 1 and all(w in opener.urls[0] for w in wanted)
    with pytest.raises(ValueError, match="weather.units"):
        _parse_weather({"units": "kelvin"})
