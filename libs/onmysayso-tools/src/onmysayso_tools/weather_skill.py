"""Strict whole-sentence weather skill built on the existing ``weather`` tool.

Code acts ONLY when every word of the sentence (after stripping fixed politeness words) is
accounted for by a recognized day/time phrase, an optional place or home phrase, and one
anchored weather question shape. Any leftover or unsupported phrase returns ``None`` so the
turn goes on to the form/chat model instead of dropping words and answering for "now".
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from typing import Any

from onmysayso_tools.logic import weather_say
from onmysayso_tools.skill_spec import Skill, SkillMaturity, speak_tool_result
from onmysayso_voice.speakerid.access import Cap

DAYS: tuple[str, ...] = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS: frozenset[str] = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})
_RAIN_CONDS = frozenset({"rainy", "pouring", "lightning-rainy", "hail", "snowy-rainy"})
_SUN_CONDS = frozenset({"sunny", "partlycloudy", "clear"})
_SNOW_CONDS = frozenset({"snowy", "snowy-rainy", "hail"})
NO_PLACE_MESSAGE = (
    "No weather place is set yet. Configure the Home Assistant weather entity "
    "(weather.forecast_home) or set your home location in Home Assistant."
)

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

# Day/time phrases consumed whole before place matching so "for the next few days" never becomes a place.
# Tuple: (regex, canonical_day, optional_part). Longest/most specific first.
_DAY_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"(?<!\w){p}(?!\w)", re.I), day, part)
    for p, day, part in (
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
        (r"in\s+the\s+(?P<part>morning|afternoon|evening)", "today", "match"),
        (r"at\s+noon", "today", "noon"),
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
        *(
            (rf"(?:on\s+|for\s+|this\s+|next\s+)?{d}(?:'s|s)?(?:\s+this\s+week|\s+(?P<part>morning|afternoon|evening|night))?", d, "match")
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
    r"(?:\s+(?:is|will\s+be|be|looks?|is\s+going\s+to\s+be|is\s+gonna\s+be|going\s+to\s+be|gonna\s+be|"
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
    r"^how\s+(?:cold|warm|hot|chilly|cool|windy|humid|sunny|cloudy|bad|nice|wet|dry|rainy|snowy)\s+"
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
    rf"will\s+there\s+be|are\s+we\s+getting)|is\s+it|does\s+it\s+look(?:\s+like)?|is\s+there(?:\s+(?:any|a))?(?:\s+(?:chance|chances|possibility)\s+of)?)\s+)"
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
            if part == "match":
                found_part = (m.groupdict().get("part") or "").lower()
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


def _cond_question(cond: str) -> str:
    c = cond.lower()
    if any(w in c for w in ("freez", "frost")):
        return "freeze"
    if any(w in c for w in ("rain", "drizzl", "pour", "hail", "storm", "wet")):
        return "umbrella"
    if any(w in c for w in ("nice", "pleasant", "good")):
        return "nice"
    if c == "cold":
        return "cold"
    return ""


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
    elif (m := _YESNO_COND_RE.fullmatch(core)) is not None:
        future_core = bool(m.group("fut"))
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


def _target_date(day: str, today: dt.date) -> dt.date | None:
    if day in ("now", "coming_hours", "today", "tonight"):
        return today
    if day == "tomorrow":
        return today + dt.timedelta(days=1)
    if day == "weekend":
        return today + dt.timedelta(days=(5 - today.weekday()) % 7)
    if day in DAYS:
        return today + dt.timedelta(days=((DAYS.index(day) - today.weekday()) % 7) or 7)
    return None


def _cond_label(raw: Any) -> str:
    s = str(raw or "unknown")
    return {"clear-night": "clear", "partlycloudy": "partly cloudy"}.get(s, s).replace("-", " ")


def _pick_forecast(state: Mapping[str, Any], target: dt.date) -> Mapping[str, Any] | None:
    entries = (state.get("attributes") or {}).get("forecast")
    if not isinstance(entries, list):
        return None
    iso = target.isoformat()
    return next((e for e in entries if isinstance(e, Mapping) and str(e.get("datetime") or "")[:10] == iso), None)


def _format_multi_day(entries: list[Mapping[str, Any]], *, when: str, unit: str, freeze_pt: float) -> str:
    if not entries:
        return f"I don't have forecast data for {when} from the configured weather entity."
    highs = [e["temperature"] for e in entries if isinstance(e.get("temperature"), (int, float))]
    lows = [e["templow"] for e in entries if isinstance(e.get("templow"), (int, float))]
    bits: list[str] = []
    for e in entries:
        raw_dt = str(e.get("datetime") or "")[:10]
        try:
            d = dt.date.fromisoformat(raw_dt)
            label = d.strftime("%A")
        except ValueError:
            label = raw_dt or "next"
        c = _cond_label(e.get("condition"))
        t = e.get("temperature")
        bits.append(f"{label} is {c} around {t}" if isinstance(t, (int, float)) else f"{label} is {c}")
    s1 = f"Over {when}, expect highs from {min(highs)} to {max(highs)} {unit}" if highs else f"Here is the outlook for {when}"
    if highs and lows:
        s1 += f" and lows from {min(lows)} to {max(lows)}."
    else:
        s1 += "."
    s2 = "; ".join(bits[:4]) + "."
    wet = any(str(e.get("condition") or "") in _RAIN_CONDS or (isinstance(e.get("precipitation_probability"), (int, float)) and e["precipitation_probability"] >= 40) for e in entries)
    cold = any(isinstance(e.get("templow"), (int, float)) and e["templow"] <= freeze_pt for e in entries)
    if wet and cold:
        return f"{s1} {s2} Expect wet weather and possible freezing nights."
    if wet:
        return f"{s1} {s2} Bring an umbrella on the wetter days."
    if cold:
        return f"{s1} {s2} It may freeze overnight."
    return f"{s1} {s2}"


def _when_label(day: str, part: str) -> str:
    base = {
        "now": "right now", "coming_hours": "over the coming hours", "today": "today",
        "tonight": "tonight", "tomorrow": "tomorrow", "weekend": "this weekend", "week": "the next few days",
    }.get(day, f"on {day.title()}")
    if part == "later":
        return "later today" if day == "today" else f"later {base}"
    if part in ("morning", "afternoon", "evening", "night", "am"):
        prefix = "this" if day == "today" else base
        return f"{prefix} {part}"
    return base


def _answer_question(question: str, source: Mapping[str, Any], *, when: str, cond: str, unit: str, freeze_pt: float) -> str | None:
    is_f = "Fahrenheit" in unit
    temp, low, prob, precip = source.get("temperature"), source.get("templow"), source.get("precipitation_probability"), source.get("precipitation")
    raw_cond = str(source.get("condition") or "")
    wet = raw_cond in _RAIN_CONDS or (isinstance(prob, (int, float)) and prob >= 30) or (isinstance(precip, (int, float)) and precip > 0)
    snow_or_ice = raw_cond in _SNOW_CONDS or (isinstance(low, (int, float)) and low <= freeze_pt)
    detail = f" ({int(prob)}% chance{' of rain' if not wet else ''})" if isinstance(prob, (int, float)) else ""
    ref_temp = low if isinstance(low, (int, float)) else temp

    if question == "umbrella":
        return f"Yes, bring an umbrella {when}; expect {cond}{detail}." if wet else f"No umbrella needed {when}; it looks {cond}{detail}."
    if question == "boots":
        return f"Yes, wear boots {when}; expect {cond}{detail}." if (wet or snow_or_ice) else f"No boots needed {when}; it looks dry and {cond}."
    if question == "sunscreen":
        sunny = raw_cond in _SUN_CONDS or (isinstance(source.get("uv_index"), (int, float)) and source["uv_index"] >= 3)
        return f"Yes, wear sunscreen {when}; it looks {cond}." if sunny else f"Probably no sunscreen needed {when}; it looks {cond}."
    if not isinstance(ref_temp, (int, float)):
        return f"I don't have a temperature for {when}."
    if question == "freeze":
        return f"Yes, it may freeze {when} with a low of {ref_temp} {unit}." if ref_temp <= freeze_pt else f"No, it shouldn't freeze {when}; the low is {ref_temp} {unit}."
    cold_pt = 50.0 if is_f else 10.0
    if question == "coat":
        if wet or ref_temp <= cold_pt:
            return f"Yes, bring a coat {when}; it looks {cond} with temperatures down to {ref_temp} {unit}."
        return f"No coat needed {when}; it looks {cond} and mild around {ref_temp} {unit}." if ref_temp >= (68.0 if is_f else 20.0) else f"A light jacket should do {when}; it looks {cond} with a low of {ref_temp} {unit}."
    if question == "sweater":
        return f"Yes, a sweater is a good idea {when}; temperatures dip to {ref_temp} {unit}." if ref_temp <= (61.0 if is_f else 16.0) else f"Probably no sweater needed {when}; it stays around {ref_temp} {unit}."
    if question == "cold":
        return f"Yes, it looks cold {when} at {ref_temp} {unit} and {cond}." if ref_temp <= cold_pt else f"No, it shouldn't feel cold {when}; around {ref_temp} {unit} and {cond}."
    if question == "nice":
        bad_temp = isinstance(temp, (int, float)) and (temp < cold_pt or temp > (95.0 if is_f else 35.0))
        return f"Yes, {when} looks nice: {cond} around {temp} {unit}." if not wet and not bad_temp else f"Not especially — {when} looks {cond} and {temp} {unit}."
    return None


def format_weather_answer(
    state: Mapping[str, Any] | None, *, day: str = "now", part: str = "", place: str = "", question: str = "",
    home_place: str = "", today: dt.date | None = None, can_web_search: bool = False,
) -> str:
    """Format a concise answer (1-2 sentences, 2-3 for multi-day) from an HA ``weather.*`` state dict."""
    if not state or str(state.get("state") or "") in ("", "unknown", "unavailable"):
        return NO_PLACE_MESSAGE
    attrs = state.get("attributes") or {}
    if not home_place:
        friendly = str(attrs.get("friendly_name") or "").strip()
        if not friendly and not place and attrs.get("temperature") is None:
            return NO_PLACE_MESSAGE
        home_place = friendly
    if place and not home_place:
        return NO_PLACE_MESSAGE
    if place and place.lower() not in home_place.lower() and home_place.lower() not in place.lower():
        if can_web_search:
            return f"Home Assistant only has weather for {home_place}, not {place}. I can search the web for {place} if you'd like."
        return f"Home Assistant only has weather for {home_place}, not {place}, and web search isn't available on this turn."
    if day == "now" and not question and not part:
        return weather_say(dict(state))

    unit, freeze_pt = ("degrees Fahrenheit", 32.0) if "F" in str(attrs.get("temperature_unit") or "°C").upper() else ("degrees Celsius", 0.0)
    when = _when_label(day, part)
    base_day = today or dt.date.today()

    if day == "week":
        entries = [e for e in (attrs.get("forecast") or []) if isinstance(e, Mapping)][:4]
        return _format_multi_day(entries, when=when, unit=unit, freeze_pt=freeze_pt)
    if day == "weekend":
        sat = _target_date("weekend", base_day)
        assert sat is not None
        sun = sat + dt.timedelta(days=1)
        wk = [e for d in (sat, sun) if (e := _pick_forecast(state, d)) is not None]
        if len(wk) >= 2:
            return _format_multi_day(wk, when=when, unit=unit, freeze_pt=freeze_pt)

    target = _target_date(day, base_day)
    entry = _pick_forecast(state, target) if target is not None else None
    if entry is None and day == "coming_hours":
        cond_now = _cond_label(state.get("state"))
        temp_now = attrs.get("temperature")
        if question:
            source_fb = {"condition": state.get("state"), "temperature": temp_now, "templow": attrs.get("templow"),
                         "precipitation_probability": attrs.get("precipitation_probability"), "uv_index": attrs.get("uv_index")}
            ans = _answer_question(question, source_fb, when="right now (no hourly forecast available)", cond=cond_now, unit=unit, freeze_pt=freeze_pt)
            if ans:
                return ans
        return (f"I don't have forecast data for the coming hours; right now it's {cond_now} and {temp_now} {unit}."
                if isinstance(temp_now, (int, float)) else f"I don't have forecast data for the coming hours; right now it's {cond_now}.")

    source: Mapping[str, Any] = entry if entry is not None else ({} if day not in ("now", "today", "tonight") else {
        "condition": state.get("state"), "temperature": attrs.get("temperature"),
        "templow": attrs.get("templow"), "precipitation_probability": attrs.get("precipitation_probability"),
        "uv_index": attrs.get("uv_index"),
    })
    if not source:
        return f"I don't have forecast data for {when} from the configured weather entity."

    cond = _cond_label(source.get("condition") or state.get("state"))
    if question and (ans := _answer_question(question, source, when=when, cond=cond, unit=unit, freeze_pt=freeze_pt)) is not None:
        return ans
    temp, low = source.get("temperature"), source.get("templow")
    if isinstance(temp, (int, float)) and isinstance(low, (int, float)):
        return f"{when.capitalize()} it looks {cond}, with a high of {temp} and a low of {low} {unit}."
    return f"{when.capitalize()} it looks {cond} and {temp} {unit}." if isinstance(temp, (int, float)) else f"{when.capitalize()} it looks {cond}."


WEATHER_SKILL = Skill(
    name="weather_query",
    tool="weather",
    title="Weather",
    description="Check current weather, today, tonight, tomorrow, a named day, or the next few days, plus rain, freeze, and clothing questions.",
    examples=("what's the weather like tomorrow", "do I need an umbrella today", "will it freeze tonight"),
    read_args=parse_weather_args,
    run=None,
    speak=speak_tool_result,
    cap=Cap.LOCAL_ANSWER,
    changes=False,
    egress=False,
    egress_note="Reads Home Assistant state; your HA weather integration may contact its provider.",
    allow_private=True,
    allow_guest=True,
    allow_child=True,
    maturity=SkillMaturity.TESTS_ONLY,
)
