"""Deterministic Rung-0 code-alone slot filler for the MASSIVE form benchmark."""

from __future__ import annotations

import re

from evals.massive_forms.schema import SkillForm

_COLORS = (
    "warm white",
    "cool white",
    "soft white",
    "light blue",
    "dark blue",
    "light green",
    "dark green",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "white",
    "warm",
    "cool",
)
_PLACES = (
    "living room",
    "dining room",
    "family room",
    "laundry room",
    "bedroom",
    "kitchen",
    "bathroom",
    "hallway",
    "office",
    "garage",
    "porch",
    "patio",
    "attic",
    "basement",
    "house",
    "room",
    "hall",
    "loft",
    "den",
    "upstairs",
    "downstairs",
)
_DEVICES = ("ceiling lights", "floor lamp", "lights", "light", "lamps", "lamp", "bulbs", "bulb")
_TIME_RE = re.compile(
    r"\b(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:am|pm|o'clock|thirty|fifteen|forty five)|noon|midnight)\b",
    re.I,
)
_TIMEOFDAY_RE = re.compile(r"\b(morning|afternoon|evening|night|tonight)\b", re.I)
_DATE_RE = re.compile(
    r"\b(today|tomorrow|yesterday|this week|next week|this weekend|next weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)
_AMOUNT_RE = re.compile(r"\b(\d{1,3}\s*(?:%|percent(?=\b))|half\b|full\b|max\b|minimum\b|a bit\b|a little\b)", re.I)
_SETTING_RE = re.compile(r"\b(shuffle|repeat|loop|next|previous|skip|pause|resume|stop|mute|unmute)\b", re.I)
_WEATHER_RE = re.compile(
    r"\b(rain|raining|rainy|snow|snowing|snowy|sunny|sun|cloudy|clouds|windy|wind|storm|storms|fog|foggy|cold|hot|warm|chilly|humid|temperature|forecast|umbrella|jacket|coat)\b",
    re.I,
)
_GENRES = (
    "classical",
    "country",
    "electronic",
    "hip hop",
    "jazz",
    "metal",
    "pop",
    "rap",
    "reggae",
    "rock",
    "techno",
    "blues",
    "ambient",
    "indie",
    "folk",
)


def _first_phrase(text: str, phrases: tuple[str, ...]) -> str | None:
    low = text.lower()
    for p in phrases:
        if re.search(rf"\b{re.escape(p)}\b", low):
            return p
    return None


def _first_re(text: str, pat: re.Pattern[str]) -> str | None:
    m = pat.search(text)
    return " ".join(m.group(1).lower().split()) if m else None


def fill_code_alone(form: SkillForm, utt: str) -> dict[str, str]:
    """Extract only fields detectable deterministically without any model call."""
    out: dict[str, str] = {}
    if form.skill == "lights":
        if v := _first_phrase(utt, _PLACES):
            out["place"] = v
        if v := _first_phrase(utt, _DEVICES):
            out["device"] = v
        if v := _first_phrase(utt, _COLORS):
            out["color"] = v
        if v := _first_re(utt, _AMOUNT_RE):
            out["amount"] = v
    elif form.skill == "media":
        if v := _first_phrase(utt, _GENRES):
            out["genre"] = v
        if v := _first_re(utt, _SETTING_RE):
            out["setting"] = v
        if v := _first_re(utt, _AMOUNT_RE):
            out["amount"] = v
    elif form.skill == "alarm":
        if v := _first_re(utt, _TIME_RE):
            out["time"] = v
        if v := _first_re(utt, _DATE_RE):
            out["date"] = v
        if v := _first_re(utt, _TIMEOFDAY_RE):
            out["timeofday"] = v
    elif form.skill == "weather":
        if v := _first_re(utt, _WEATHER_RE):
            out["condition"] = v
        if v := _first_re(utt, _DATE_RE):
            out["date"] = v
        if v := _first_re(utt, _TIMEOFDAY_RE):
            out["timeofday"] = v
    elif form.skill == "calendar":
        if v := _first_re(utt, _DATE_RE):
            out["date"] = v
        if v := _first_re(utt, _TIME_RE):
            out["time"] = v
    return out


def score_fields(gold: dict[str, str], pred: dict[str, str]) -> dict[str, int]:
    """Return exact/partial field-level counts comparing ``gold`` vs ``pred``."""
    if not gold and not pred:
        return {"exact": 1, "wrong": 0, "missed": 0, "extra": 0, "gold_fields": 0, "matched_fields": 0}
    matched = 0
    wrong = 0
    missed = 0
    for k, gv in gold.items():
        if k not in pred:
            missed += 1
        elif _norm_match(gv, pred[k]):
            matched += 1
        else:
            wrong += 1
    extra = sum(1 for k in pred if k not in gold)
    exact = 1 if (wrong == 0 and missed == 0 and extra == 0) else 0
    return {
        "exact": exact,
        "wrong": wrong,
        "missed": missed,
        "extra": extra,
        "gold_fields": len(gold),
        "matched_fields": matched,
    }


def _norm_match(gold_val: str, pred_val: str) -> bool:
    g = " ".join(gold_val.strip().lower().split())
    p = " ".join(pred_val.strip().lower().split())
    return bool(g) and g == p
