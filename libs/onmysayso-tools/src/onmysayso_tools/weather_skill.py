"""Strict whole-sentence weather skill built on the existing ``weather`` tool.

Code acts ONLY when every word of the sentence (after stripping fixed politeness words) is
accounted for by a recognized day/time phrase, an optional place or home phrase, and one
anchored weather question shape. Any leftover or unsupported phrase returns ``None`` so the
turn goes on to the form/chat model instead of dropping words and answering for "now".
"""

from __future__ import annotations

import datetime as dt
import math
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from onmysayso_tools.alarm_time import now_in_zone
from onmysayso_tools.form import (
    Candidate,
    Field,
    FieldLimits,
    FieldType,
    Form,
    FormContext,
    FormTurnCall,
    FormTurnOutcome,
    HandOn,
    Ready,
    fill_form,
    unaccounted,
)
from onmysayso_tools.logic import weather_say
from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillMaturity, speak_tool_result
from onmysayso_voice.speakerid.access import Cap

DAYS: tuple[str, ...] = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS: frozenset[str] = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_RAIN_CONDS = frozenset({"rainy", "pouring", "lightning-rainy", "snowy-rainy"})
_SUN_CONDS = frozenset({"sunny", "partlycloudy", "clear"})
_SNOW_CONDS = frozenset({"snowy", "snowy-rainy"})
NO_PLACE_MESSAGE = (
    "No weather place is set yet. Configure the Home Assistant weather entity "
    "(weather.forecast_home) or set weather.place (name, latitude, longitude) in household.json."
)
SET_PLACE_MESSAGE = (
    "No weather place is set yet; set weather.place (name, latitude, longitude) in household.json "
    "or configure Home Assistant's weather entity."
)
WEATHER_OFF_MESSAGE = 'Weather is turned off in household.json (weather.source is "off").'
PRIVATE_WEATHER_MESSAGE = (
    "Getting the weather from Open-Meteo needs the internet, and I don't ask for it on a private turn."
)

OPEN_METEO_HOST = "api.open-meteo.com"
OPEN_METEO_PATH = "/v1/forecast"
OPEN_METEO_URL = f"https://{OPEN_METEO_HOST}{OPEN_METEO_PATH}"
OPEN_METEO_DAYS = 7
OPEN_METEO_MAX_BYTES = 200_000
OPEN_METEO_TIMEOUT_S = 2.5
OPEN_METEO_CACHE_TTL_S = 600.0
OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)."
WEATHER_SOURCES: tuple[str, ...] = ("auto", "home_assistant", "open_meteo", "off")
_OPEN_METEO_CURRENT = "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m,is_day"
_OPEN_METEO_HOURLY = "temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m,is_day"
_OPEN_METEO_DAILY = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max,uv_index_max"

_LEAD_POLITE_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|thanks|thank\s+you|okay|ok|alright|well|so|"
    r"(?:can|could|would|will)\s+you|just)(?:[ ,]+|$))+",
    re.I,
)
_TAIL_POLITE_RE = re.compile(
    r"(?:[ ,]+(?:please|for\s+me|for\s+us|thanks|thank\s+you|right\s+please))+$",
    re.I,
)
_EXTRA_PUNCT_RE = re.compile(r"[^a-z0-9'., -]")

# Days with a name: (month, day), or None where the year decides. They are days and no places, whatever is before them.
NAMED_DAYS: Mapping[str, tuple[int, int] | None] = {
    "christmas eve": (12, 24), "christmas": (12, 25), "boxing day": (12, 26), "new year's eve": (12, 31), "new year's day": (1, 1), "valentine's day": (2, 14),
    "saint patrick's day": (3, 17), "independence day": (7, 4), "halloween": (10, 31), "easter": None, "thanksgiving": None, "mother's day": None, "father's day": None,
    "memorial day": None, "labor day": None, "passover": None, "hanukkah": None, "diwali": None, "ramadan": None,
}
_NAMED_DAY_WORDS: Mapping[str, str] = {
    "christmas eve": r"(?:christmas|xmas)\s+eve", "christmas": r"(?:christmas|xmas)(?:\s+day)?", "new year's eve": r"new\s+year'?s\s+eve", "new year's day": r"(?:the\s+)?new\s+year(?:'?s(?:\s+day)?)?",
    "valentine's day": r"(?:saint\s+|st\.?\s+)?valentine'?s(?:\s+day)?", "saint patrick's day": r"(?:saint|st\.?)\s+patrick'?s(?:\s+day)?", "easter": r"easter(?:\s+(?:sunday|monday))?",
    "thanksgiving": r"thanksgiving(?:\s+day)?", "mother's day": r"mother'?s\s+day", "father's day": r"father'?s\s+day",
}

# Day/time phrases consumed whole before place matching so "for the next few days" never becomes a place.
# Tuple: (regex, canonical_day, optional_part). Longest/most specific first.
_DAY_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"(?<!\w){p}(?!\w)", re.I), day, part)
    for p, day, part in (
        *((rf"(?:(?:on|for|at|over|this|next|by|around)\s+)*{_NAMED_DAY_WORDS.get(name, name)}", name, "") for name in NAMED_DAYS),
        # Multi-day ("week")
        (r"(?:for\s+|over\s+)?the\s+rest\s+of\s+the\s+week", "week", ""),
        (r"(?:for\s+|over\s+)?rest\s+of\s+the\s+week", "week", ""),
        (r"(?:for\s+|over\s+)?(?:the\s+)?next\s+(?:few|couple(?:\s+of)?|several)\s+days", "week", ""),
        (r"(?:for\s+|over\s+)?(?:the\s+)?(?:few|several)\s+days", "week", ""),
        (r"(?:for\s+|over\s+)?this\s+(?:coming\s+)?week(?:'s|s)?", "week", ""),
        (r"(?:for\s+|over\s+)?(?:the\s+)?coming\s+week(?:'s|s)?", "week", ""),
        (r"(?:for\s+|over\s+)?the\s+week(?:'s|s)?", "week", ""),
        (r"all\s+week", "week", ""),
        (r"(?:5|five|7|seven)[\s-]days?", "week", ""),
        (r"(?:this\s+week's\s+)?extended", "week", ""),
        (r"weekly", "week", ""),
        # Weekend
        (r"(?:for\s+|over\s+|on\s+)?(?:this\s+)?(?:coming\s+)?weekend(?:'s|s)?", "weekend", ""),
        (r"(?:for\s+|over\s+)?the\s+weekend(?:'s|s)?", "weekend", ""),
        # Tomorrow + optional part
        (r"(?:for\s+|on\s+)?tomorrow(?:'s|s)?\s+(?:in\s+the\s+)?(?P<part>morning|afternoon|evening|night)", "tomorrow", "match"),
        (r"(?:for\s+|on\s+)?(?:the\s+)?next\s+day(?:'s|s)?", "tomorrow", ""),
        (r"(?:for\s+|on\s+)?tomorrow(?:'s|s)?", "tomorrow", ""),
        # Tonight
        (r"(?:for\s+|on\s+)?tonight(?:'s|s)?", "tonight", ""),
        (r"(?:for\s+)?this\s+night", "tonight", ""),
        (r"overnight", "tonight", ""),
        # Today + optional part
        (r"(?:for\s+)?later\s+this\s+(?P<part>morning|afternoon|evening)", "today", "match"),
        (r"(?:for\s+)?later\s+today", "today", "later"),
        (r"(?:for\s+|in\s+)?this\s+(?P<part>morning|afternoon|evening|am)", "today", "match"),
        (r"(?:for\s+)?today(?:'s|s)?\s+(?P<part>morning|afternoon|evening)", "today", "match"),
        (r"(?:for\s+|on\s+)?today(?:'s|s)?", "today", ""),
        (r"in\s+the\s+(?P<part>morning|afternoon|evening)", "today", "next"),
        (r"at\s+noon", "today", "next noon"),
        # Coming hours
        (r"in\s+the\s+next\s+few\s+hours", "coming_hours", ""),
        (r"(?:the\s+)?next\s+few\s+hours", "coming_hours", ""),
        (r"(?:the\s+)?coming\s+hours", "coming_hours", ""),
        (r"later\s+on", "coming_hours", ""),
        (r"later", "coming_hours", ""),
        (r"soon", "coming_hours", ""),
        # Right now
        (r"right\s+now", "now", ""),
        (r"at\s+the\s+moment", "now", ""),
        (r"at\s+present", "now", ""),
        (r"currently", "now", ""),
        (r"current", "now", ""),
        (r"now", "now", ""),
        # Named weekdays (+ optional "this week" or part)
        *((rf"(?:on\s+|for\s+)?next\s+{d}(?:'s|s)?(?:\s+(?P<part>morning|afternoon|evening|night))?", d, "following") for d in DAYS),
        *(
            (rf"(?:on\s+|for\s+|this\s+)?{d}(?:'s|s)?(?:\s+this\s+week|\s+(?P<part>morning|afternoon|evening|night))?", d, "match")
            for d in DAYS
        ),
    )
)

# Home location phrases (mean the configured HA weather entity, not a foreign place).
_HOME_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"(?<!\w){p}(?!\w)", re.I)
    for p in (
        r"(?:in|at|for|around)\s+(?:my|our|this)\s+(?:location|area|town|city|neighborhood|neighbourhood)",
        r"(?:my|our|this)\s+(?:location|area)",
        r"(?:at\s+)?home",
        r"around\s+here",
        r"out\s+here",
        r"out\s+there",
        r"outdoors",
        r"outside",
        r"locally",
        r"here",
        r"in\s+town",
        r"out",
    )
)

_ALLOWED_THE_PLACES = frozenset({
    "uk", "u.k.", "us", "u.s.", "usa", "u.s.a.", "netherlands", "philippines", "bahamas",
    "uae", "u.a.e.", "united states", "united kingdom", "bay area", "city",
})
_NOT_PLACE: frozenset[str] = frozenset({
    "today", "todays", "today's", "tomorrow", "tomorrows", "tomorrow's", "tonight", "tonights", "tonight's",
    "yesterday", "yesterdays", "yesterday's", "now", "later", "soon", "current", "currently",
    "morning", "afternoon", "evening", "night", "noon", "midnight", "overnight", "am", "pm",
    "weekend", "weekends", "week", "weeks", "weekly", "month", "months", "year", "years", "day", "days", "hour", "hours",
    "extended", "hourly", "daily", "next", "last", "past", "coming", "few", "couple", "several", "rest", "work", "school",
    "the", "a", "an", "my", "our", "your", "their", "his", "her", "its", "this", "that", "these", "those",
    "here", "there", "outside", "out", "outdoors", "home", "area", "location", "town", "me", "us", "you", "it",
    "all", "some", "any", "every", "each", "more", "less", "most", "other", "another", "no", "not", "none",
    "weather", "forecast", "temperature", "temp", "temperatures", "rain", "raining", "rainy", "snow", "snowing", "snowy",
    "freeze", "freezing", "frost", "sunny", "sun", "cloudy", "cloud", "clouds", "wind", "windy", "storm", "storms", "stormy",
    "hot", "cold", "warm", "chilly", "cool", "humid", "humidity", "fog", "foggy", "icy", "hail", "drizzle",
    "degrees", "degree", "celsius", "fahrenheit", "c", "f",
    "umbrella", "coat", "jacket", "sweater", "boots", "sunscreen", "news", "report", "update", "alert",
    "potato", "oven", "bake", "coffee", "topic", "topics", "like", "be", "is", "are", "was", "were", "will", "would",
    "go", "going", "gonna", "get", "look", "looks", "supposed", "please", "thanks", "what", "whats", "what's", "how",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "for", "in", "at", "on", "of", "to", "from", "by", "with", "near", "and", "or", "but", "if", "when", "then",
    *DAYS, *_MONTHS,
})

_PLACE_CLAUSE_RE = re.compile(r"\b(?:in|for|at|near)\s+(?:(?P<the>the)\s+)?(?P<place>[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*){0,2})(?=$|\s)", re.I)

# Anchored whole-sentence weather cores (run AFTER day/time and home/place phrases are extracted).
_GEAR_MAP: Mapping[str, str] = {
    "umbrella": "umbrella", "raincoat": "umbrella", "rain coat": "umbrella", "rain jacket": "umbrella", "poncho": "umbrella",
    "coat": "coat", "jacket": "coat", "winter coat": "coat", "heavy coat": "coat", "light jacket": "coat",
    "parka": "coat", "gloves": "coat", "scarf": "coat",
    "sweater": "sweater", "jumper": "sweater", "cardigan": "sweater", "sweatshirt": "sweater", "hoodie": "sweater",
    "layer": "sweater", "layers": "sweater", "long sleeves": "sweater",
    "boots": "boots", "rain boots": "boots", "snow boots": "boots", "wellies": "boots",
    "sunscreen": "sunscreen", "sun cream": "sunscreen", "suncream": "sunscreen", "sunblock": "sunscreen",
    "sunglasses": "sunscreen", "sun hat": "sunscreen",
}
_GEAR_ALT = "|".join(re.escape(k) for k in sorted(_GEAR_MAP, key=len, reverse=True))
_MOD_OPT = r"(?:(?:very|really|pretty|too|still|mostly|partly|super|a\s+bit|kind\s+of|sort\s+of|supposed\s+to\s+be)\s+)?"

_WEATHER_CORE_RE = re.compile(
    r"^(?:(?:what(?:'s|s|\s+is|\s+will|\s+does)|how(?:'s|s|\s+is|\s+will|\s+does)|tell\s+me|give\s+me|show\s+me|"
    r"check|get|look\s+up|read|what\s+about|how\s+about)\s+)?"
    r"(?:(?:the|my|our)\s+)?(?:(?:local|daily|hourly)\s+)?(?:weather\s+forecast|weather|forecast)"
    r"(?:\s+(?:report|update|outlook|predictions?|conditions?|details?))?"
    r"(?:\s+(?:is|will\s+be|be|looks?|looking|is\s+going\s+to\s+be|is\s+gonna\s+be|going\s+to\s+be|gonna\s+be|"
    r"supposed\s+to\s+be|is\s+supposed\s+to\s+be|likely\s+to\s+be|is\s+likely\s+to\s+be))?"
    r"(?:\s+like)?$",
    re.I,
)
_TEMP_CORE_RE = re.compile(
    r"^(?:(?:what(?:'s|s|\s+is|\s+will(?:\s+be)?|\s+are)|tell\s+me|give\s+me|show\s+me|check|get|how\s+(?:high|low)\s+(?:is|will))\s+)?"
    r"(?:the\s+)?(?:(?:high|low|highest|lowest|max|min|maximum|minimum)\s+)?"
    r"(?:temperature|temp|temperatures|temps)"
    r"(?:\s+(?:is|be|will\s+be|going\s+to\s+be|gonna\s+be|supposed\s+to\s+be))?(?:\s+like)?$",
    re.I,
)
_HOW_ADJ_RE = re.compile(
    r"^how\s+(?P<adj>cold|warm|hot|chilly|cool|windy|humid|sunny|cloudy|bad|nice|wet|dry|rainy|snowy)\s+"
    r"(?:is\s+it|(?P<fut>will\s+it\s+(?:be|get)|is\s+it\s+(?:going\s+to|gonna)\s+(?:be|get)|should\s+it\s+(?:be|get)|does\s+it\s+get))$",
    re.I,
)
_COND_ALT = (
    r"rain(?:ing|y|s)?|snow(?:ing|y|s)?|freez(?:e|ing)|frosty|frost|sunny|cloudy|overcast|windy|"
    r"humid|foggy|icy|stormy|storms?|cold|warm|hot|chilly|cool|nice|pleasant|good|bad|dry|wet|"
    r"clear|clear\s+up|drizzl(?:e|ing)|pouring|hail(?:ing)?|muggy|freezing\s+cold"
)
_YESNO_COND_RE = re.compile(
    rf"^(?:(?:(?P<fut>will\s+it(?:\s+be)?|is\s+it\s+(?:going\s+to|gonna)(?:\s+be)?|is\s+it\s+supposed\s+to(?:\s+be)?|"
    rf"will\s+there\s+be|are\s+we\s+getting)|is\s+it|does\s+it\s+look(?:\s+like)?|any|is\s+there(?:\s+(?:any|a))?(?:\s+(?:chance|chances|possibility)\s+of)?)\s+)"
    rf"{_MOD_OPT}(?P<cond>{_COND_ALT})(?:\s+(?:weather|day))?$",
    re.I,
)
_GEAR_CORE_RE = re.compile(
    rf"^(?:do\s+(?:i|we)|should\s+(?:i|we)|will\s+(?:i|we)|would\s+(?:i|we))\s+"
    rf"(?:need|bring|take|wear|grab|pack|carry|put\s+on|use)\s+(?:(?:an?|my|our|some|the)\s+)?(?P<gear>{_GEAR_ALT})$",
    re.I,
)
_DRESS_CORE_RE = re.compile(r"^(?:do\s+(?:i|we)|should\s+(?:i|we))\s+(?:dress\s+warm(?:ly)?|bundle\s+up|layer\s+up)$", re.I)

_FUTURE_RE = re.compile(r"\b(?:will|going\s+to|gonna|supposed\s+to|likely\s+to|forecast)\b", re.I)


def _strip_polite(text: str) -> str:
    s = " ".join(text.strip().replace("\u2019", "'").rstrip(".!?").split())
    for _ in range(4):
        nxt = _TAIL_POLITE_RE.sub("", _LEAD_POLITE_RE.sub("", s.strip(" ,"))).strip(" ,")
        if nxt == s:
            break
        s = nxt
    return " ".join(s.split())


def _extract_single_day(text: str) -> tuple[str | None, str, str, bool]:
    """Consume at most one day/time phrase; ``ok=False`` if two conflicting phrases appear."""
    found_day: str | None = None
    found_part = ""
    work = text
    for pat, day, part in _DAY_PATTERNS:
        while (m := pat.search(work)) is not None:
            if found_day is not None:
                return None, "", text, False
            found_day = day
            if part == "following":
                found_part = f"following {(m.groupdict().get('part') or '').lower()}".strip()
            elif part in ("match", "next"):
                found_part = " ".join(w for w in (part.removeprefix("match"), (m.groupdict().get("part") or "").lower()) if w)
            else:
                found_part = part
            work = " ".join((work[: m.start()] + " " + work[m.end() :]).split())
    return found_day, found_part, work, True


def _extract_place_or_home(text: str) -> tuple[str, str, bool]:
    """Consume at most one place or home phrase; ``ok=False`` if malformed or duplicated."""
    work = text
    place = ""
    seen_home = False
    for pat in _HOME_PATTERNS:
        while (m := pat.search(work)) is not None:
            if seen_home or place:
                return "", text, False
            seen_home = True
            work = " ".join((work[: m.start()] + " " + work[m.end() :]).split())
    matches = list(_PLACE_CLAUSE_RE.finditer(work))
    if len(matches) > 1:
        return "", text, False
    if matches:
        m = matches[0]
        if seen_home:
            return "", text, False
        raw_place = " ".join(m.group("place").strip(" .,'-").split())
        toks = [t.lower() for t in raw_place.split()]
        if m.group("the") and raw_place.lower() not in _ALLOWED_THE_PLACES:
            return "", text, False
        if not toks or any(t in _NOT_PLACE for t in toks):
            return "", text, False
        place = raw_place
        work = " ".join((work[: m.start()] + " " + work[m.end() :]).split())
    return place, work, True


_COND_TOPICS: tuple[tuple[str, str], ...] = (
    ("freez|frost|icy", "freeze"), ("snow", "snow"), ("hail", "hail"), ("storm", "storm"), ("rain|drizzl|pour|wet", "rain"), ("fog", "fog"),
    ("wind", "windy"), ("humid|muggy", "humid"), ("sunny", "sunny"), ("clear", "clear"), ("cloudy|overcast", "cloudy"), ("dry", "dry"),
    ("nice|pleasant|good", "nice"), ("bad", "bad"), ("cold", "cold"), ("chilly|cool", "cool"), ("warm", "warm"), ("hot", "hot"),
)


def _cond_question(cond: str) -> str:
    """The topic of a yes/no question. Every word that ``_YESNO_COND_RE`` accepts has one (kept so by a test)."""
    return next(topic for words, topic in _COND_TOPICS if re.search(words, cond.lower()))


def parse_weather_args(text: str) -> dict[str, str] | None:
    """Parse a weather request only when EVERY word is accounted for; otherwise return ``None``."""
    raw = text.strip().replace("\u2019", "'")
    if not raw or _EXTRA_PUNCT_RE.search(raw.lower().rstrip(".!?")):
        return None
    cleaned = _strip_polite(raw).replace(",", " ")
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    # Extract day/time first so "for the next few days" is never treated as a place.
    day, part, after_day, ok = _extract_single_day(cleaned)
    if not ok:
        return None
    place, core, ok = _extract_place_or_home(after_day)
    if not ok or not core:
        return None

    question = ""
    future_core = False
    if _WEATHER_CORE_RE.fullmatch(core):
        future_core = bool(_FUTURE_RE.search(cleaned))
    elif _TEMP_CORE_RE.fullmatch(core):
        future_core = bool(_FUTURE_RE.search(cleaned))
    elif (m := _HOW_ADJ_RE.fullmatch(core)) is not None:
        future_core = bool(m.group("fut"))
        question = f"how_{adj}" if (adj := m.group("adj").lower()) in ("windy", "humid") else ""
    elif (m := _YESNO_COND_RE.fullmatch(core)) is not None:
        future_core = bool(m.group("fut")) or re.search(r"\b(?:chances?|possibility|look|any)\b", core, re.I) is not None
        question = _cond_question(m.group("cond"))
    elif (m := _GEAR_CORE_RE.fullmatch(core)) is not None:
        future_core = True
        question = _GEAR_MAP[m.group("gear").lower()]
    elif _DRESS_CORE_RE.fullmatch(core):
        future_core = True
        question = "sweater" if "layer" in core.lower() else "coat"
    else:
        return None

    out: dict[str, str] = {"day": day if day is not None else ("coming_hours" if future_core else "now")}
    if part:
        out["part"] = part
    if place:
        out["place"] = place
    if question:
        out["question"] = question
    return out


# What code does not read whole goes to a form: code reads the day, finds candidate places and the thing asked about,
# and the decision model picks. It acts only when every other word is one of these, so nothing said is dropped.
_FORM_WORDS = frozenset(
    "please hey hi ok okay just thanks what what's how how's is it it's the a an any of about tell me us show give check get "
    "let know i we you do does will would should could can be going gonna to look looks looking like supposed "
    "likely are see seeing getting expect expected expecting chance chances possibility weather wise forecast report outlook "
    "temperature temp temps conditions update need bring take wear grab pack carry put use on some with my our for in at near around".split()
)
_WEATHER_CUE = re.compile(r"\b(?:weather|forecast|temperature|temps?|outlook)\b", re.I)
_PLACE_AFTER = re.compile(r"\b(?:in|at|near|for)\s+", re.I)
_HOW_GENERAL = re.compile(r"\bhow\s+(?:cold|warm|hot|chilly|cool|sunny|cloudy|bad|nice|wet|dry|rainy|snowy)\b", re.I)


# The words of a command are among the known ones ("put on some rain"), so the sentence must open as a question.
_ASKS = re.compile(
    r"^\W*(?:what(?:'s)?|how(?:'s)?|is|are|will|would|should|could|can|do|does|any|tell\s+me|let\s+(?:me|us)\s+know|weather|forecast)\b",
    re.I,
)
_LOOKS_UP = re.compile(r"^\W*(?:check|show|give|get)\b", re.I)  # only with the weather itself: "get my boots" is not


def _place_candidates(text: str, _ctx: FormContext | None = None) -> list[Candidate]:
    """Up to three words after "in", "at", "near" or "for" that could name a place."""
    out: list[Candidate] = []
    for m in _PLACE_AFTER.finditer(text):
        words: list[str] = []
        for word in text[m.end():].split()[:3]:
            low = word.lower()
            if not re.fullmatch(r"[a-z][a-z.'-]*", low) or low in _NOT_PLACE or low in _FORM_WORDS:
                break
            words.append(word)
        if words:
            place = " ".join(words)
            out.append(Candidate(place, place, f"in {place}"))
    return out


def _topic_candidates(text: str, _ctx: FormContext | None = None) -> list[Candidate]:
    """The conditions and clothes named: each is a yes or no question the skill can answer."""
    work = _HOW_GENERAL.sub(" ", text)
    out: list[Candidate] = []
    for phrase in sorted(_GEAR_MAP, key=len, reverse=True):
        if (m := re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", work, re.I)) is not None:
            out.append(Candidate(_GEAR_MAP[phrase], m.group(0), f"whether to take {m.group(0)}"))
            work = work[: m.start()] + " " + work[m.end():]
    for m in re.finditer(rf"(?<!\w)(?:{_COND_ALT})(?!\w)", work, re.I):
        topic = _cond_question(m.group(0))
        if topic in ("windy", "humid") and re.search(rf"\bhow\s+{m.group(0)}\b", text, re.I):
            topic = f"how_{topic}"
        out.append(Candidate(topic, m.group(0), f"about it being {m.group(0)}"))
    return out


_FILL_FORM = Form(
    name="weather",
    fields=(
        Field(
            "place", FieldType.NAME, "Which place?", required=False, limits=FieldLimits(max_length=60, max_words=4),
            description="Which place is the weather question about? None if these words are not a place.",
            candidates=_place_candidates,
        ),
        Field(
            "question", FieldType.NAME, "What about the weather?", required=False,
            description="What does the person want to know about? None if they ask nothing about it.",
            candidates=_topic_candidates,
        ),
    ),
)


def _weather_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    if call.open_only:
        return None
    if (args := parse_weather_args(call.text)) is not None:
        call.store.clear(call.ctx.key)
        return Ready(args)
    text = _strip_polite(call.text).replace(",", " ")
    text = " ".join(text.split())
    day, part, rest, one_day = _extract_single_day(text)
    home = False
    for pattern in _HOME_PATTERNS:
        rest, found = pattern.subn(" ", rest)
        home = home or bool(found)
    # Any other "there" is a place said before, which this cannot know: left in, it stops the answer for home.
    rest = re.sub(r"\bthere's\b", "is", re.sub(r"\b(is|are)\s+there\b", r"\1", rest, flags=re.I), flags=re.I)
    places, topics = _place_candidates(rest), _topic_candidates(rest)
    general = [m.group(0) for m in _HOW_GENERAL.finditer(rest)]
    if (
        not one_day
        or not (_ASKS.search(rest) or (_LOOKS_UP.search(rest) and _WEATHER_CUE.search(rest)))
        or not (topics or general or _WEATHER_CUE.search(rest))
        or len(topics) > 1  # "rain or snow": the answer is about one thing
        or (home and places)
        or unaccounted(rest, [c.said for c in (*places, *topics)] + general, _FORM_WORDS)
    ):
        return HandOn("not_plain_weather", mine=False)
    outcome = fill_form(
        _FILL_FORM, text, ctx=call.ctx, store=call.store, decision_client=call.decision_client,
        handons=call.handons, allow_ask=False,
    )
    if not isinstance(outcome, Ready):
        return HandOn("unclear_weather", mine=False)
    picked = dict(outcome.args)
    if picked.get("place") not in (None, *(c.value for c in places)) or picked.get("question") not in (None, *(c.value for c in topics)):
        return HandOn("unplaced_words", mine=False)  # read from the words that name the day or home
    used = [c.said for c in (*places, *topics) if c.value in (picked.get("place"), picked.get("question"))]
    # A place or a thing asked about that was said and not picked would be answered as if unsaid.
    if unaccounted(rest, used + general, _FORM_WORDS) or (topics and "question" not in picked):
        return HandOn("unplaced_words", mine=False)
    ahead = bool(_FUTURE_RE.search(text) or re.search(r"\b(?:any|chances?|possibility|need|bring|take|wear)\b", text, re.I))
    picked["day"] = day or ("coming_hours" if ahead else "now")
    if part:
        picked["part"] = part
    return Ready(picked)


WEATHER_FORM = Form(name="weather", fields=_FILL_FORM.fields, run_turn=_weather_turn, picked_only=True)


def _cond_label(raw: Any) -> str:
    s = str(raw or "unknown")
    return {"clear-night": "clear", "partlycloudy": "partly cloudy", "lightning-rainy": "stormy with rain", "lightning": "stormy",
            "snowy-rainy": "a mix of snow and rain", "exceptional": "unusual"}.get(s, s).replace("-", " ")


# ------------------------------------------------------------------ which hours are meant


@dataclass(frozen=True)
class _Span:
    """What a question is about: the local hours ``start`` to ``end``, and how to say it. ``whole_day``: one calendar day."""

    start: dt.datetime
    end: dt.datetime
    label: str
    whole_day: bool = False


_PART_HOURS: Mapping[str, tuple[int, int]] = {"morning": (6, 12), "am": (6, 12), "afternoon": (12, 18), "evening": (18, 22), "noon": (12, 14)}
_NIGHT_ENDS = 6  # before this hour it is still the night that began yesterday
COMING_HOURS = 12


def _spoken_day(name: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def _span(day: str, part: str, now: dt.datetime) -> _Span:
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)

    def at(date: dt.date, hour: int) -> dt.datetime:
        base = dt.datetime.combine(date, dt.time(), tzinfo=now.tzinfo)
        return base.replace(hour=hour) if hour < 24 else dt.datetime.combine(date + dt.timedelta(days=1), dt.time(hour - 24), tzinfo=now.tzinfo)

    today = midnight.date()
    if day == "coming_hours":
        return _Span(now, now + dt.timedelta(hours=COMING_HOURS), "over the coming hours")
    if day == "tonight":
        if now.hour < _NIGHT_ENDS:
            return _Span(now, at(today, _NIGHT_ENDS), "tonight")
        return _Span(max(now, at(today, 18)), at(today, 24 + _NIGHT_ENDS), "tonight")
    if day == "today" and part.startswith("next "):  # "in the morning": the one that comes next
        first, last = _PART_HOURS[part.removeprefix("next ")]
        over = now >= at(today, last)
        date = today + dt.timedelta(days=1) if over else today
        word = part.removeprefix("next ")
        named = ("tomorrow at noon" if over else "at noon") if word == "noon" else f"{'tomorrow' if over else 'this'} {word}"
        return _Span(max(now, at(date, first)), at(date, last), named)
    if day == "today":
        if part == "later":
            return _Span(now, at(today, 24), "later today")
        if part in _PART_HOURS:
            first, last = _PART_HOURS[part]
            return _Span(max(now, at(today, first)), at(today, last), f"this {'morning' if part == 'am' else part}")
        return _Span(now, at(today, 24), "today", True)
    if day == "tomorrow":
        date, base = today + dt.timedelta(days=1), "tomorrow"
        if now.hour < _NIGHT_ENDS:  # just after midnight "tomorrow" can be heard two ways: say which day it is about
            base = f"tomorrow, {date.strftime('%A')},"
    elif day in NAMED_DAYS:
        month, dom = NAMED_DAYS[day] or (today.month, today.day)  # one without a date is answered before this
        date = next(d for y in (today.year, today.year + 1) if (d := dt.date(y, month, dom)) >= today)
        base = f"on {_spoken_day(day)}"
        if date == today:
            return _Span(now, at(today, 24), base, True)
    else:
        following, part = part.startswith("following"), part.removeprefix("following").strip()
        ahead = (DAYS.index(day) - today.weekday()) % 7
        over = ahead == 0 and part in _PART_HOURS and now >= at(today, _PART_HOURS[part][1])
        date, base = today + dt.timedelta(days=ahead if ahead or not (following or over) else 7), f"on {day.title()}"
        if ahead == 0 and (following or over):
            base = f"next {day.title()}"
        elif ahead == 0:  # asked on that very day, it is about today
            return _span("tonight" if part == "night" else "today", "" if part == "night" else part, now)
    if part == "night":
        return _Span(at(date, 18), at(date, 24 + _NIGHT_ENDS), f"{base} night")
    if part in _PART_HOURS:
        first, last = _PART_HOURS[part]
        return _Span(at(date, first), at(date, last), f"{base} {part}")
    return _Span(at(date, 0), at(date, 24), base, True)


# ------------------------------------------------------------------ forecast source seam (Home Assistant / Open-Meteo)


@dataclass(frozen=True)
class WeatherPlace:
    """Household place for Open-Meteo; only coordinates rounded to one decimal leave the house."""

    name: str
    latitude: float
    longitude: float

    @property
    def rounded_latitude(self) -> float:
        v = round(float(self.latitude), 1)
        return 0.0 if v == 0.0 else v

    @property
    def rounded_longitude(self) -> float:
        v = round(float(self.longitude), 1)
        return 0.0 if v == 0.0 else v


@dataclass(frozen=True)
class WeatherData:
    """Normalized weather snapshot and daily/hourly forecasts from any provider."""

    state: Mapping[str, Any]
    daily: list[dict[str, Any]]
    hourly: list[dict[str, Any]]
    source_name: str


class WeatherProviderError(RuntimeError):
    """Safe, speakable error from a weather provider (never contains full coordinates or secrets)."""

    def __init__(self, reason: str, *, missing_entity: bool = False, timed_out: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.missing_entity = missing_entity
        self.timed_out = timed_out


_WMO_CONDITIONS: Mapping[int, str] = {
    0: "sunny", 1: "sunny", 2: "partlycloudy", 3: "cloudy",
    45: "fog", 48: "fog",
    51: "rainy", 53: "rainy", 55: "rainy", 56: "snowy-rainy", 57: "snowy-rainy",
    61: "rainy", 63: "rainy", 65: "pouring", 66: "snowy-rainy", 67: "snowy-rainy",
    71: "snowy", 73: "snowy", 75: "snowy", 77: "snowy",
    80: "rainy", 81: "rainy", 82: "pouring",
    85: "snowy", 86: "snowy",
    95: "lightning", 96: "lightning-rainy", 99: "lightning-rainy",
}


def wmo_condition(code: Any, *, is_day: bool = True) -> str:
    """Map an Open-Meteo WMO weather interpretation code to an HA-style condition string."""
    if isinstance(code, bool) or not isinstance(code, (int, float)) or not math.isfinite(code):
        return "unknown"
    cond = _WMO_CONDITIONS.get(int(code), "unknown")
    if cond == "sunny" and not is_day:
        return "clear-night"
    return cond


def check_open_meteo_url(url: str) -> None:
    """Refuse any URL that is not HTTPS to the fixed Open-Meteo forecast endpoint."""
    u = urllib.parse.urlsplit(url)
    if (
        u.scheme != "https"
        or (u.hostname or "").lower() != OPEN_METEO_HOST
        or u.port not in (None, 443)
        or u.path != OPEN_METEO_PATH
        or u.username is not None
        or u.password is not None
        or u.fragment
    ):
        raise WeatherProviderError("Open-Meteo URL is not allowed")


def build_open_meteo_url(
    place: WeatherPlace,
    *,
    days: int = OPEN_METEO_DAYS,
    temperature_unit: str = "celsius",
    wind_speed_unit: str = "kmh",
) -> str:
    """Build the Open-Meteo /v1/forecast URL carrying only rounded coordinates (~10 km), days and units."""
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 16:
        raise WeatherProviderError("forecast days must be between 1 and 16")
    if temperature_unit not in ("celsius", "fahrenheit"):
        raise WeatherProviderError("unsupported temperature unit")
    if wind_speed_unit not in ("kmh", "mph"):
        raise WeatherProviderError("unsupported wind speed unit")
    query = urllib.parse.urlencode({
        "latitude": f"{place.rounded_latitude:.1f}",
        "longitude": f"{place.rounded_longitude:.1f}",
        "forecast_days": days,
        "timezone": "auto",
        "temperature_unit": temperature_unit,
        "wind_speed_unit": wind_speed_unit,
        "current": _OPEN_METEO_CURRENT,
        "hourly": _OPEN_METEO_HOURLY,
        "daily": _OPEN_METEO_DAILY,
    })
    url = f"{OPEN_METEO_URL}?{query}"
    check_open_meteo_url(url)
    return url


def _norm_place(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())


def same_place(requested: str, home: str) -> bool:
    """True only when two place names match after case, punctuation and whitespace normalization."""
    req, cur = _norm_place(requested), _norm_place(home)
    return bool(req and cur and req == cur)


def _iso_with_offset(
    raw: Any,
    offset_s: int | None,
    *,
    tz: ZoneInfo | None = None,
    fold: int = 0,
    default_time: str = "",
) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    stamp = raw.strip()
    if default_time and "T" not in stamp:
        stamp = f"{stamp}T{default_time}"
    if not stamp.endswith("Z") and "+" not in stamp[10:] and "-" not in stamp[10:]:
        if tz is not None:
            try:
                parsed = dt.datetime.fromisoformat(stamp)
                if parsed.tzinfo is None:
                    return parsed.replace(tzinfo=tz, fold=fold).isoformat()
            except ValueError:
                pass
        if offset_s is not None:
            sign = "+" if offset_s >= 0 else "-"
            hh, rem = divmod(abs(offset_s), 3600)
            mm = rem // 60
            stamp = f"{stamp}{sign}{hh:02d}:{mm:02d}"
    return stamp


def _at(seq: Any, idx: int) -> Any:
    return seq[idx] if isinstance(seq, list) and idx < len(seq) else None


def _unit_temp(raw: Any) -> str:
    return "°F" if isinstance(raw, str) and "F" in raw.upper() else "°C"


def _unit_wind(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if s in ("mph", "mp/h"):
        return "mph"
    if s in ("m/s", "ms"):
        return "m/s"
    if s in ("kn", "kt", "knots"):
        return "kn"
    return "km/h"


def parse_open_meteo_response(payload: Any, *, place_name: str) -> WeatherData:
    """Normalize an Open-Meteo /v1/forecast JSON body into the HA-shaped state and forecasts."""
    if not isinstance(payload, Mapping):
        raise WeatherProviderError("Open-Meteo returned an unreadable forecast")
    current = payload.get("current")
    daily_raw = payload.get("daily")
    hourly_raw = payload.get("hourly")
    if not isinstance(current, Mapping) and not isinstance(daily_raw, Mapping) and not isinstance(hourly_raw, Mapping):
        raise WeatherProviderError("Open-Meteo returned an empty forecast")
    raw_offset = payload.get("utc_offset_seconds")
    offset_s = raw_offset if isinstance(raw_offset, int) and not isinstance(raw_offset, bool) and abs(raw_offset) <= 18 * 3600 else None
    place_tz: ZoneInfo | None = None
    raw_tz = payload.get("timezone")
    if isinstance(raw_tz, str) and raw_tz.strip():
        try:
            place_tz = ZoneInfo(raw_tz.strip())
        except (ZoneInfoNotFoundError, ValueError):
            place_tz = None
    raw_cur_units, raw_daily_units, raw_hourly_units = payload.get("current_units"), payload.get("daily_units"), payload.get("hourly_units")
    cur_units: Mapping[str, Any] = raw_cur_units if isinstance(raw_cur_units, Mapping) else {}
    daily_units: Mapping[str, Any] = raw_daily_units if isinstance(raw_daily_units, Mapping) else {}
    hourly_units: Mapping[str, Any] = raw_hourly_units if isinstance(raw_hourly_units, Mapping) else {}
    temp_unit = _unit_temp(cur_units.get("temperature_2m") or daily_units.get("temperature_2m_max") or hourly_units.get("temperature_2m"))
    wind_unit = _unit_wind(cur_units.get("wind_speed_10m") or daily_units.get("wind_speed_10m_max") or hourly_units.get("wind_speed_10m"))

    cur = current if isinstance(current, Mapping) else {}
    is_day = cur.get("is_day")
    cur_cond = wmo_condition(cur.get("weather_code"), is_day=(is_day != 0))
    attrs: dict[str, Any] = {
        "friendly_name": place_name,
        "temperature_unit": temp_unit,
        "wind_speed_unit": wind_unit,
    }
    if (temp := _num(cur, "temperature_2m")) is not None:
        attrs["temperature"] = temp
    if (humidity := _num(cur, "relative_humidity_2m")) is not None:
        attrs["humidity"] = humidity
    if (wind := _num(cur, "wind_speed_10m")) is not None:
        attrs["wind_speed"] = wind
    if (precip := _num(cur, "precipitation")) is not None:
        attrs["precipitation"] = precip
    state: dict[str, Any] = {"state": cur_cond, "attributes": attrs}

    daily: list[dict[str, Any]] = []
    if isinstance(daily_raw, Mapping) and isinstance(daily_raw.get("time"), list):
        for i, raw_day in enumerate(daily_raw["time"]):
            stamp = _iso_with_offset(raw_day, offset_s, tz=place_tz, default_time="12:00:00")
            if stamp is None:
                continue
            entry: dict[str, Any] = {
                "datetime": stamp,
                "condition": wmo_condition(_at(daily_raw.get("weather_code"), i), is_day=True),
            }
            for dst, src in (
                ("temperature", "temperature_2m_max"),
                ("templow", "temperature_2m_min"),
                ("precipitation_probability", "precipitation_probability_max"),
                ("precipitation", "precipitation_sum"),
                ("wind_speed", "wind_speed_10m_max"),
                ("uv_index", "uv_index_max"),
            ):
                val = _at(daily_raw.get(src), i)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                    entry[dst] = val
            daily.append(entry)

    hourly: list[dict[str, Any]] = []
    if isinstance(hourly_raw, Mapping) and isinstance(hourly_raw.get("time"), list):
        seen_local: set[str] = set()
        for i, raw_hour in enumerate(hourly_raw["time"]):
            key = raw_hour.strip() if isinstance(raw_hour, str) else ""
            fold = 1 if key and key in seen_local else 0
            if key:
                seen_local.add(key)
            stamp = _iso_with_offset(raw_hour, offset_s, tz=place_tz, fold=fold)
            if stamp is None:
                continue
            is_day_val = _at(hourly_raw.get("is_day"), i)
            entry = {
                "datetime": stamp,
                "condition": wmo_condition(_at(hourly_raw.get("weather_code"), i), is_day=(is_day_val != 0)),
            }
            for dst, src in (
                ("temperature", "temperature_2m"),
                ("humidity", "relative_humidity_2m"),
                ("precipitation_probability", "precipitation_probability"),
                ("precipitation", "precipitation"),
                ("wind_speed", "wind_speed_10m"),
            ):
                val = _at(hourly_raw.get(src), i)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                    entry[dst] = val
            hourly.append(entry)

    if cur_cond == "unknown" and not daily and not hourly:
        raise WeatherProviderError("Open-Meteo returned an unusable forecast")
    return WeatherData(state=state, daily=daily, hourly=hourly, source_name="Open-Meteo")


OpenMeteoCacheKey = tuple[float, float, int, str, str]


class OpenMeteoCache:
    """Thread-safe TTL cache keyed solely by rounded coordinates, days and units (never user or words)."""

    def __init__(
        self,
        *,
        ttl_s: float = OPEN_METEO_CACHE_TTL_S,
        max_entries: int = 16,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = ttl_s
        self._max_entries = max(1, max_entries)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[OpenMeteoCacheKey, tuple[float, WeatherData]] = OrderedDict()

    def get(self, key: OpenMeteoCacheKey) -> WeatherData | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            stored_at, data = item
            if self._clock() - stored_at >= self._ttl_s:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return data

    def put(self, key: OpenMeteoCacheKey, data: WeatherData) -> None:
        with self._lock:
            self._entries[key] = (self._clock(), data)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


DEFAULT_OPEN_METEO_CACHE = OpenMeteoCache()


# ------------------------------------------------------------------ what the forecast says of them

ForecastSource = Callable[[str], "Sequence[Mapping[str, Any]] | None"]
_Timed = tuple[dt.datetime, Mapping[str, Any]]
_NOTABLE = ("exceptional", "lightning-rainy", "lightning", "hail", "pouring", "snowy-rainy", "snowy", "rainy")
_GAP = dt.timedelta(hours=3)  # some services give an entry for every third hour


def _timed(entries: Any, tz: dt.tzinfo | None) -> list[_Timed]:
    """The entries with their time at home, in order. Home Assistant gives UTC; midnight at home is another date there."""
    out: list[_Timed] = []
    for e in entries if isinstance(entries, list) else []:
        try:
            when = dt.datetime.fromisoformat(str(e.get("datetime"))) if isinstance(e, Mapping) else None
        except ValueError:
            when = None
        if when is not None:
            out.append((when.replace(tzinfo=tz) if when.tzinfo is None else when.astimezone(tz), e))
    return sorted(out, key=lambda x: x[0])


def _num(source: Mapping[str, Any], key: str) -> float | None:
    v = source.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _sum_up(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Several entries as one: the highest and lowest values, and the condition worth knowing about."""
    conds = [str(e.get("condition") or "") for e in entries if e.get("condition")]
    notable = next((c for c in _NOTABLE if c in conds), None)
    out: dict[str, Any] = {"condition": notable or (max(conds, key=conds.count) if conds else ""), "conds": frozenset(conds)}
    temps = [t for e in entries if (t := _num(e, "temperature")) is not None]
    lows = [t for e in entries if (t := _num(e, "templow")) is not None]
    if temps:
        out["temperature"], out["templow"] = max(temps), min(lows or temps)
        if len(entries) == 1 and not lows:
            del out["templow"]
    for key in ("precipitation_probability", "precipitation", "wind_speed", "humidity", "uv_index"):
        if values := [v for e in entries if (v := _num(e, key)) is not None]:
            out[key] = max(values)
    return out


def _from_hours(hours: list[_Timed], start: dt.datetime, end: dt.datetime) -> dict[str, Any] | None:
    """What the hourly forecast says of ``start`` to ``end``; None when it does not reach over all of it."""
    inside = [(t, e) for t, e in hours if start - dt.timedelta(hours=1) < t < end]
    if not inside or inside[0][0] > start + _GAP or inside[-1][0] < end - _GAP:
        return None
    return _sum_up([e for _, e in inside])


class _Forecast:
    """Home Assistant's daily and hourly forecast of the home, each asked for when it is needed first."""

    def __init__(self, source: ForecastSource | None, now: dt.datetime) -> None:
        self._source, self._now = source, now
        self._have: dict[str, list[_Timed]] = {}

    def entries(self, kind: str) -> list[_Timed]:
        if kind not in self._have:
            self._have[kind] = _timed(self._source(kind) if self._source is not None else None, self._now.tzinfo)
        return self._have[kind]

    def daily(self, date: dt.date) -> dict[str, Any] | None:
        mine = [e for t, e in self.entries("daily") if t.date() == date]
        return _sum_up(mine) if mine else None

    def day(self, date: dt.date) -> dict[str, Any] | None:
        """One calendar day, from its daily entry, else from its hours."""
        if (mine := self.daily(date)) is not None:
            return mine
        start = dt.datetime.combine(date, dt.time(), tzinfo=self._now.tzinfo)
        return _from_hours(self.entries("hourly"), max(start, self._now), start + dt.timedelta(days=1))

    def hours(self, start: dt.datetime, end: dt.datetime) -> dict[str, Any] | None:
        return _from_hours(self.entries("hourly"), start, end)


# ------------------------------------------------------------------ what was asked


@dataclass(frozen=True)
class _Topic:
    """How to say that something is so or not: in the forecast, and right now. ``lasting``: it holds for a time, or not at all of it."""

    yes: str
    no: str
    now_yes: str
    now_no: str
    lasting: bool = False
    detail: Literal["chance", "temperature", "wind", "humidity"] = "chance"


def _being(adj: str, detail: Literal["chance", "temperature", "wind", "humidity"] = "chance") -> _Topic:
    return _Topic(f"it looks {adj}", f"it doesn't look {adj}", f"it's {adj}", f"it isn't {adj}", True, detail)


_TOPICS: Mapping[str, _Topic] = {
    "rain": _Topic("rain is likely", "no rain is expected", "it's raining", "it isn't raining"),
    "snow": _Topic("snow is likely", "no snow is expected", "it's snowing", "it isn't snowing"),
    "hail": _Topic("hail is likely", "no hail is expected", "it's hailing", "it isn't hailing"),
    "storm": _Topic("a storm is likely", "no storm is expected", "it's stormy", "it isn't stormy"),
    "fog": _Topic("fog is likely", "no fog is expected", "it's foggy", "it isn't foggy"),
    "sunny": _being("sunny"), "clear": _being("clear"), "cloudy": _being("cloudy"), "dry": _being("dry"), "nice": _being("nice", "temperature"), "bad": _being("bad"),
    "windy": _being("windy", "wind"), "humid": _being("humid", "humidity"),
    "cold": _being("cold", "temperature"), "cool": _being("cool", "temperature"), "warm": _being("warm", "temperature"), "hot": _being("hot", "temperature"),
    "freeze": _Topic("it may freeze", "it shouldn't freeze", "it's freezing", "it isn't freezing", detail="temperature"),
    "umbrella": _Topic("bring an umbrella", "you don't need an umbrella", "bring an umbrella", "you don't need an umbrella"),
    "boots": _Topic("wear boots", "you don't need boots", "wear boots", "you don't need boots"),
    "sunscreen": _Topic("wear sunscreen", "you probably don't need sunscreen", "wear sunscreen", "you probably don't need sunscreen"),
    "coat": _Topic("bring a coat", "you don't need a coat", "bring a coat", "you don't need a coat", detail="temperature"),
    "sweater": _Topic("a sweater is a good idea", "you probably don't need a sweater", "a sweater is a good idea", "you probably don't need a sweater", detail="temperature"),
}
_WINDY_FROM: Mapping[str, float] = {"km/h": 30, "mph": 19, "m/s": 8, "kn": 16, "ft/s": 27}


def _holds(question: str, src: Mapping[str, Any], *, fahrenheit: bool, wind_unit: str) -> bool | None:
    """Whether what was asked about is so; None when the data does not say."""
    conds: frozenset[str] = src["conds"]
    prob, high, low = _num(src, "precipitation_probability"), _num(src, "temperature"), _num(src, "templow")
    low = high if low is None else low
    snow_only = bool(conds & _SNOW_CONDS) and not conds & _RAIN_CONDS
    falls = (prob is not None and prob >= 30) or (_num(src, "precipitation") or 0) > 0
    rain = bool(conds & _RAIN_CONDS) or (falls and not snow_only)
    snow = bool(conds & _SNOW_CONDS)

    def upto(temp: float | None, celsius: float, fahr: float) -> bool | None:
        return None if temp is None else temp <= (fahr if fahrenheit else celsius)

    def over(temp: float | None, celsius: float, fahr: float) -> bool | None:
        return None if temp is None else temp >= (fahr if fahrenheit else celsius)

    freeze = upto(low, 0, 32)
    if question in ("freeze", "cold", "cool", "warm", "hot", "sweater"):
        return {"freeze": freeze, "cold": upto(high, 10, 50), "cool": upto(high, 16, 61), "warm": over(high, 20, 68), "hot": over(high, 27, 80),
                "sweater": upto(low, 16, 61)}[question]
    if question == "windy":
        speed = _num(src, "wind_speed")
        return True if conds & {"windy", "windy-variant"} else None if speed is None else speed >= _WINDY_FROM.get(wind_unit, 30)
    if question == "humid":
        humidity = _num(src, "humidity")
        return None if humidity is None else humidity >= 70
    if question == "sunscreen":
        return bool(conds & _SUN_CONDS) or (_num(src, "uv_index") or 0) >= 3
    if question == "coat":
        return True if rain or snow else upto(low, 10, 50)
    if not conds:
        return None
    storm = bool(conds & {"lightning", "lightning-rainy", "exceptional"})
    rough = rain or snow or storm or "hail" in conds
    if question in ("nice", "bad"):
        nice = not rough and upto(high, 10, 50) is not True and over(high, 35, 95) is not True
        return nice if question == "nice" else not nice
    return {"rain": rain, "umbrella": rain or snow, "snow": snow, "hail": "hail" in conds, "storm": storm, "fog": "fog" in conds,
            "sunny": bool(conds & _SUN_CONDS) and not rough, "clear": bool(conds & (_SUN_CONDS | {"clear-night"})) and not rough, "cloudy": bool(conds & {"cloudy", "partlycloudy"}),
            "dry": not rough, "boots": rain or snow or bool(freeze)}[question]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


@dataclass(frozen=True)
class _Units:
    temperature: str
    fahrenheit: bool
    wind: str


def _temps(src: Mapping[str, Any], units: _Units) -> str:
    high, low = _num(src, "temperature"), _num(src, "templow")
    if high is None:
        return ""
    return f"{high} {units.temperature}" if low is None or low == high else f"a high of {high} and a low of {low} {units.temperature}"


def _details(topic: _Topic, src: Mapping[str, Any], units: _Units) -> str:
    cond, prob = _cond_label(src.get("condition")), _num(src, "precipitation_probability")
    if topic.detail == "temperature" and (temps := _temps(src, units)):
        return f"{cond}, {temps}"
    if topic.detail == "wind" and (speed := _num(src, "wind_speed")) is not None:
        return f"wind up to {speed:g} {units.wind}"
    if topic.detail == "humidity" and (humidity := _num(src, "humidity")) is not None:
        return f"humidity {humidity:g} percent"
    return f"{cond}, {prob:g} percent chance of rain or snow" if prob is not None else cond


def _yes_or_no(question: str, src: Mapping[str, Any], *, when: str, units: _Units, now: bool = False, source_name: str = "Home Assistant") -> str:
    if question in ("how_windy", "how_humid"):
        key, word = ("wind_speed", "wind") if question == "how_windy" else ("humidity", "humidity")
        value = _num(src, key)
        if value is None:
            return f"I don't have the {word} for {'now' if now else when.rstrip(',')}."
        return f"The {word} {'is' if now else 'reaches'} {value:g} {units.wind if key == 'wind_speed' else 'percent'} {when.rstrip(',')}."
    topic = _TOPICS[question]
    is_so = _holds(question, src, fahrenheit=units.fahrenheit, wind_unit=units.wind)
    if is_so is None:
        return f"I can't tell that for {'now' if now else when.rstrip(',')}: {source_name} doesn't say."
    words = (topic.now_yes if is_so else topic.now_no) if now else (topic.yes if is_so else topic.no)
    return f"{'Yes' if is_so else 'No'}, {words} {when.rstrip(',')} ({_details(topic, src, units)})."


def _several_days(days: Sequence[tuple[str, Mapping[str, Any]]], *, question: str, when: str, units: _Units, source_name: str = "Home Assistant") -> str:
    if question in _TOPICS:
        topic = _TOPICS[question]
        found = [(name, _holds(question, src, fahrenheit=units.fahrenheit, wind_unit=units.wind)) for name, src in days]
        if any(so is None for _, so in found):
            return f"I can't tell that for {when}: {source_name} doesn't say."
        yes, no = [n for n, so in found if so], [n for n, so in found if not so]
        if not yes:
            return f"No, {topic.no} {when} ({_join(no)})."
        if not no:
            return f"Yes, {topic.yes} {when} ({_join(yes)})."
        return f"Partly: {topic.yes} on {_join(yes)}, but not on {_join(no)}." if topic.lasting else f"Yes, {topic.yes} on {_join(yes)}."
    bits = []
    for name, src in days:
        temps = _temps(src, units)
        bits.append(f"{name} {_cond_label(src.get('condition'))}" + (f", {temps}" if temps else ""))
    return f"{when[:1].upper()}{when[1:]}: " + "; ".join(bits) + "."


def forecasts_needed(day: str, part: str, question: str) -> tuple[str, ...]:
    """Which forecasts a question is answered from: none for now, days for whole days, hours (and else the day) for a part of one."""
    if day == "now" or NAMED_DAYS.get(day, ()) is None:
        return ()
    whole = day in ("week", "weekend", "tomorrow", *DAYS, *NAMED_DAYS) and part in ("", "following") or (day == "today" and not part and not question)
    return ("daily",) if whole else ("hourly", "daily")


def format_weather_answer(
    state: Mapping[str, Any] | None, *, day: str = "now", part: str = "", place: str = "", question: str = "",
    home_place: str = "", now: dt.datetime | None = None, forecast: ForecastSource | None = None, can_web_search: bool = False,
    missing: str = "I don't have a forecast for", source_name: str = "Home Assistant",
) -> str:
    """One or two sentences about the weather at home. ``state`` is what the weather source measures now and is only told as
    that; anything to come is from ``forecast("daily" or "hourly")``, whose times are read in the time zone of ``now``."""
    if not state:
        return NO_PLACE_MESSAGE
    cur_state = str(state.get("state") or "").strip().lower()
    cur_known = cur_state not in ("", "unknown", "unavailable")
    if not cur_known and (day == "now" or forecast is None):
        return NO_PLACE_MESSAGE
    attrs = state.get("attributes") or {}
    if not home_place:
        friendly = str(attrs.get("friendly_name") or "").strip()
        if not friendly and not place and attrs.get("temperature") is None:
            return NO_PLACE_MESSAGE
        home_place = friendly
    if place and not home_place:
        return NO_PLACE_MESSAGE
    if place and not same_place(place, home_place):
        if can_web_search:
            return f"{source_name} only has weather for {home_place}, not {place}. I can search the web for {place} if you'd like."
        return f"{source_name} only has weather for {home_place}, not {place}, and web search isn't available on this turn."
    fahrenheit = "F" in str(attrs.get("temperature_unit") or "°C").upper()
    units = _Units("degrees Fahrenheit" if fahrenheit else "degrees Celsius", fahrenheit, str(attrs.get("wind_speed_unit") or "km/h"))
    measured = {**attrs, "condition": state.get("state"), "conds": frozenset({str(state.get("state"))}), "templow": None}
    if day not in ("now", "coming_hours", "today", "tonight", "tomorrow", "week", "weekend", *DAYS, *NAMED_DAYS):
        return f"I can't tell the weather for {day}. Ask about today, tonight, tomorrow, a day of the week or the next few days."
    if question and question not in _TOPICS and question not in ("how_windy", "how_humid"):
        question = ""
    if day == "now":
        return _yes_or_no(question, measured, when="right now", units=units, now=True, source_name=source_name) if question else weather_say(dict(state))

    clock = now if now is not None else now_in_zone(None)
    fc = _Forecast(forecast, clock)
    temp_now = _num(measured, "temperature")
    only_now = (
        f"right now it's {_cond_label(state.get('state'))}" + (f" and {temp_now} {units.temperature}." if temp_now is not None else ".")
        if cur_known else ""
    )
    if day in ("week", "weekend"):
        today = clock.date()
        to_saturday = 5 - today.weekday()  # -1 on a Sunday, when this weekend is only today
        first, count = (0, 4) if day == "week" else (max(0, to_saturday), 1 if to_saturday < 0 else 2)
        dates = [today + dt.timedelta(days=first + i) for i in range(count)]
        days = [(d.strftime("%A"), src) for d in dates if (src := fc.day(d)) is not None]
        when = "this weekend" if day == "weekend" else "over the next few days"
        if not days or (day == "weekend" and len(days) < count):
            return f"{missing} {'this weekend' if day == 'weekend' else 'the next few days'}."
        return _several_days(days, question=question, when=when, units=units, source_name=source_name)

    if day in NAMED_DAYS and NAMED_DAYS[day] is None:
        return f"I don't know which day {_spoken_day(day)} is this year. Ask me for the day of the week."
    if day in NAMED_DAYS and fc.day(_span(day, part, clock).start.date()) is None:
        return f"{_spoken_day(day)} is too far ahead for the forecast." if fc.entries("daily") or fc.entries("hourly") else f"{missing} {_spoken_day(day)}."
    span = _span(day, part, clock)
    if span.end <= clock:
        return f"{span.label.capitalize()} is over already; {only_now}" if only_now else f"{span.label.capitalize()} is over already, and I don't have current conditions."
    when, lead = span.label, ""
    source: Mapping[str, Any] | None
    if span.whole_day and not (day == "today" and question):
        source = fc.day(span.start.date())
    else:
        source = fc.hours(span.start, span.end)
        if source is None and day == "tonight" and question == "freeze":  # the night belongs to both days: the lower of the two
            evening = span.start.date() if span.end.date() != span.start.date() else span.start.date() - dt.timedelta(days=1)
            both = [s for d in (evening, evening + dt.timedelta(days=1)) if d >= clock.date() and (s := fc.daily(d)) is not None]
            source = {**_sum_up(both), "conds": frozenset()} if both else None
        elif source is None and (source := fc.daily(span.start.date())) is not None and not span.whole_day:
            date = span.start.date()
            when = "today" if date == clock.date() else "tomorrow" if date == clock.date() + dt.timedelta(days=1) else f"on {date.strftime('%A')}"
            lead = "I only have a forecast for the whole day. "
    if source is None:
        nothing = f"{missing} " + when.removeprefix("over ").removeprefix("on ").rstrip(",")
        return f"{nothing}; {only_now}" if only_now and day in ("coming_hours", "today", "tonight") else f"{nothing}."
    if question:
        return lead + _yes_or_no(question, source, when=when, units=units, source_name=source_name)
    temps = _temps(source, units)
    with_temps = f", with {temps}" if temps.startswith("a high") else f" and {temps}" if temps else ""
    return f"{lead}{when[:1].upper()}{when[1:]} it looks {_cond_label(source.get('condition'))}{with_temps}."


WEATHER_SKILL = Skill(
    name="weather_query",
    tool="weather",
    title="Weather",
    description="Check current weather, today, tonight, tomorrow, a named day, or the next few days, plus rain, freeze, and clothing questions.",
    examples=("what's the weather like tomorrow", "do I need an umbrella today", "will it freeze tonight"),
    read_args=parse_weather_args,
    form=WEATHER_FORM,
    run=None,
    speak=speak_tool_result,
    cap=Cap.LOCAL_ANSWER,
    changes=False,
    egress=False,
    egress_note="Reads Home Assistant state (its integration may contact its provider); when using Open-Meteo, sends only coordinates rounded to one decimal (about 10 km), forecast days and units to api.open-meteo.com (never who asked or the words). Open-Meteo is not called on private turns; ordinary turns of children, guests and unknown voices may still get the weather.",
    allow_private=True,
    allow_guest=True,
    allow_child=True,
    maturity=SkillMaturity.TESTS_ONLY,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)
