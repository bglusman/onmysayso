"""Deterministic time, date, recurrence, and DST resolver with span accounting."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo

_WEEKDAYS = {"monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
             "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6}
_WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
           "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
           "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12}
_NUM_WORDS = {"zero": 0, "oh": 0, "o": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
              "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
              "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
              "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
              "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30}
_PERIOD_DEFAULTS = {"morning": (8, 0), "afternoon": (14, 0), "evening": (18, 0), "night": (21, 0), "tonight": (20, 0)}
_REL_UNITS = {"s": 1, "sec": 1, "second": 1, "m": 60, "min": 60, "minute": 60, "h": 3600, "hr": 3600, "hour": 3600}
_MONTH_RE, _DAY_RE = "|".join(sorted(_MONTHS, key=len, reverse=True)), "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_TENS, _ONES = r"(?:twenty|thirty|forty|fifty)", r"(?:one|two|three|four|five|six|seven|eight|nine)"
_TEEN = r"(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_ORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)"
_NW = rf"(?:{_TENS}(?:[\s-]+{_ONES})?|{_TEEN}|zero|{_ONES}|ten|a|an|half|couple|\d+)"
_NT = rf"(?:{_TEEN}|twenty(?:[\s-]+(?:one|two|three|four))?|{_ONES}|ten)"
_MW = rf"(?:oh\s+{_ONES}|{_TENS}(?:[\s-]+{_ONES})?|ten|{_TEEN}|{_ONES})"
_DT = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?|{_TENS}(?:[\s-]+(?:{_ORD}|{_ONES}))?|{_ORD}|{_TEEN}|{_ONES}|ten)"
_YR = rf"(?:(?:19|20)\d{{2}}|two\s+thousand(?:\s+and)?\s+(?:{_TENS}(?:[\s-]+{_ONES})?|{_TEEN}|ten|{_ONES}|\d{{1,2}})|twenty\s+(?:ten|{_TEEN}|(?:twenty|thirty)(?:[\s-]+{_ONES})?))"
_UNSUPP_RE = re.compile(
    rf"\bevery\s+(?:other\b|two\b|three\b|four\b|week\b(?!\s*day|\s*end)|month\b|year\b|(?:{_MONTH_RE})\b|\w+\s+of\s+(?:the\s+)?month\b)"
    rf"|\b(?:each\s+(?:week|month|year)|weekly|monthly|yearly|odd\s+numbered|repeating\b|for\s+the\s+next\b|next\s+(?:two|three|four|\d+)\s+(?:days?|weeks?|months?|sundays|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays))\b"
    rf"|\b(?:this|next)\s+(?:week|month|year|weekend)\b|\b(?:in\s+)?(?:{_MONTH_RE})\s+month\b|\b\w+\s+of\s+every\s+month\b|\bonce\s+in\b.*\band\s+once\s+in\b"
    rf"|\b(?:twelve|two|three|four|\d+)\s+weeks?\s+from\b|\bwhole\s+week\b|\bbetween\s+(?:\d{{1,2}}|[a-z]+)\s+and\s+(?:\d{{1,2}}|[a-z]+)\b"
    rf"|\b(?:{_NT}|\d{{1,2}})\s+and\s+(?:{_NT}|\d{{1,2}})\s*(?:am|pm)\b|\bon\s+(?:the\s+)?(?:{_ORD}|\d{{1,2}}(?:st|nd|rd|th))(?:\s*$|\s+(?!of\b|{_MONTH_RE}\b))|\bafter\s+(?:two|three|four|five|\d+)\s+days?\b|\bafter\s+friday\b", re.I,
)
_REL_EVENT_RE = re.compile(rf"\b(?:before|early|in\s+advance|prior\s+to|daybreak|lunchtime)\b|\bfrom\s+(?:my|the)\b|\bwhen\s+i\b|\bi\s+get\s+home\b|\bafter\s+(?!(?:{_NW}|half|couple|\d+)\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b)[a-z]+", re.I)
_RECUR_RE = (
    (re.compile(r"\b(?:every\s+week\s*day|on\s+week\s*days?|week\s*days?)\b", re.I), "weekdays"),
    (re.compile(r"\b(?:every\s+week\s*end|on\s+week\s*ends?|week\s*ends?)\b", re.I), "weekends"),
    (re.compile(r"\b(?:every\s+single\s+day|every\s*day|daily|each\s+day|seven\s+days\s+a\s+week|(?:every|each)\s+(?:morning|afternoon|evening|night))\b", re.I), "daily"),
)
_RECUR_DAYS_RE = re.compile(rf"\b(?:every|each)\s+((?:{_DAY_RE})(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s+)(?:{_DAY_RE}))*)\b", re.I)
_RECUR_PL_RE = re.compile(r"\b(?:on\s+)?(?P<d>mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays)\b", re.I)
_DATE_DM_RE = re.compile(rf"\b(?:on\s+)?(?:the\s+)?(?P<day>{_DT})\s+(?:of\s+)?(?P<mon>{_MONTH_RE})(?:[\s,]+(?P<yr>{_YR}))?\b", re.I)
_DATE_MD_RE = re.compile(rf"\b(?:on\s+)?(?P<mon>{_MONTH_RE})\s+(?P<day>{_DT})(?!\s+thousand\b)(?:[\s,]+(?P<yr>{_YR}))?\b", re.I)
_DAY_OFF_RE = re.compile(rf"\b(?P<mod>next\s+|this\s+|on\s+)?(?P<day>{_DAY_RE})(?:'?s)?\b", re.I)
_PERIOD_RE = re.compile(r"\b(?:(?:in\s+the|at|this|next)\s+)?(?P<p>morning|afternoon|evening|tonight|night|midday|noon|midnight)\b", re.I)
_AP_WORD_RE = re.compile(r"\b(?P<ap>am|pm)\b", re.I)
_COLON_RE = re.compile(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})(?:\s*(?P<ap>am|pm))?(?!\d)", re.I)
_HUND_RE = re.compile(rf"\b(?:at\s+|for\s+|by\s+|of\s+)?(?:(?P<thous>one\s+thousand\s+(?:one|two)\s+hundred)|(?P<h>\d{{1,2}}|{_NT})\s+hundred(?:\s+(?:and\s+)?(?P<m>{_MW}|\d{{2}}))?)(?:\s*(?P<ap>am|pm|oclock))?\b", re.I)
_PHRASE_RE = re.compile(rf"\b(?:at\s+|for\s+|by\s+)?(?P<kind>half\s+past|quarter\s+past|quarter\s+to)\s+(?P<h>\d{{1,2}}|{_NT})(?:\s*(?P<ap>am|pm))?\b", re.I)
_AP_RE = re.compile(rf"\b(?:at\s+|for\s+|by\s+|of\s+)?(?P<h>\d{{1,2}}|{_NT})(?:\s+(?:and\s+)?(?P<m>{_MW}|\d{{2}}))?\s*(?:(?P<ap>am|pm|oclock)|in\s+the\s+(?P<tod>morning|afternoon|evening)|(?P<nt>at\s+night))\b", re.I)
_WORD_HM_RE = re.compile(rf"\b(?:at|for|by|until)\s+(?P<h>\d{{1,2}}|{_NT})(?:\s+(?P<m>{_MW}))?(?!\s*(?:second|sec|minute|min|hour|hr|day|week|month|year|percent|%)s?\b)", re.I)
_BARE_HM_RE = re.compile(rf"\b(?P<h>{_NT})\s+(?P<m>{_MW})\b", re.I)
_REL_RE = re.compile(rf"\b(?:(?P<lead>in|after)\s+)?(?:(?P<half>half\s+(?:an|a)\s+hour)|(?P<one>an?\s+hour)|(?P<num>{_NW})(?:\s+and\s+a\s+half)?\s*(?:of\s+)?(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?))(?P<tail>\s+from\s+now)?\b", re.I)
_NO_AM_HINT_RE = re.compile(r"\b(?:nap|evening|afternoon|night|tonight|pm)\b", re.I)


@dataclass(frozen=True)
class ParsedWhen:
    kind: str; hour: int | None = None; minute: int | None = None; seconds: int | None = None  # noqa: E702
    target_date: dt.date | None = None; weekday: int | None = None; recur: str = ""; period: str = ""  # noqa: E702
    reason: str = ""; rest: str = ""; extra_time: bool = False  # noqa: E702


def normalize_time_text(text: str) -> str:
    """Normalize ASR punctuation around AM/PM and o'clock without altering content words."""
    s = re.sub(r"(?<![a-zA-Z])a\.\s*m\.?(?![a-zA-Z])|\ba\s+m\b", "am", (text or "").replace("\u2019", "'").strip(), flags=re.I)
    return re.sub(r"\bo'?\s*clock\b", "oclock", re.sub(r"(?<![a-zA-Z])p\.\s*m\.?(?![a-zA-Z])|\bp\s+m\b", "pm", s, flags=re.I), flags=re.I)


def resolve_tz(tz_name: str | None) -> dt.tzinfo:
    return ZoneInfo(tz_name.strip()) if tz_name and tz_name.strip() else (dt.datetime.now().astimezone().tzinfo or dt.UTC)


def _w2i(raw: str) -> int | None:
    s = raw.strip().lower().replace("-", " ")
    if s.isdigit():
        return int(s)
    if m := re.fullmatch(r"(\d+)(?:st|nd|rd|th)", s):
        return int(m.group(1))
    parts = [p for p in s.split() if p != "and"]
    if len(parts) == 1:
        return _NUM_WORDS.get(parts[0])
    if len(parts) == 2 and parts[0] in _NUM_WORDS and parts[1] in _NUM_WORDS:
        a, b = _NUM_WORDS[parts[0]], _NUM_WORDS[parts[1]]
        return b if a == 0 and 0 < b < 10 else (a + b if a >= 20 and 0 < b < 10 else None)
    return None


def _parse_year(raw: str | None) -> int | None:
    s = (raw or "").strip().lower()
    if s.isdigit():
        return int(s)
    n = _w2i(re.sub(r"^(?:two\s+thousand(?:\s+and)?|twenty)\s+", "", s)) if s.startswith(("two thousand", "twenty ")) else None
    return 2000 + n if n is not None and 0 <= n <= 99 else None


def _ap(raw: str | None) -> str:
    low = (raw or "").lower().replace(".", "")
    return "am" if low in ("am", "morning") else ("pm" if low in ("pm", "afternoon", "evening", "night", "tonight") else "")


def _apply_ampm(h: int, m: int, ap: str, *, lz: bool, wake_hint: bool) -> tuple[int, int] | None:
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    if ap == "am":
        return (0 if h == 12 else h, m) if h <= 12 else None
    if ap == "pm":
        return (12 if h == 12 else h + 12, m) if 1 <= h <= 12 else None
    return (h, m) if (h >= 13 or h == 0 or lz) else (((h, m) if (wake_hint and 4 <= h <= 6) else None) if 1 <= h <= 6 else (None if h == 12 else (h, m)))


def _blank(buf: list[str], s: int, e: int) -> None:
    buf[max(0, s):min(len(buf), e)] = [" "] * max(0, min(len(buf), e) - max(0, s))


def _extract_recur(buf: list[str]) -> str:
    text = "".join(buf)
    for pat, val in _RECUR_RE:
        if m := pat.search(text):
            _blank(buf, m.start(), m.end())
            return val
    if (m := _RECUR_DAYS_RE.search(text)) and (days := sorted({_WEEKDAYS[t.lower()] for t in re.findall(rf"\b(?:{_DAY_RE})\b", m.group(1), re.I)})):
        _blank(buf, m.start(), m.end())
        return ",".join(str(d) for d in days)
    if m := _RECUR_PL_RE.search(text):
        _blank(buf, m.start(), m.end())
        return str(_WEEKDAYS[m.group("d").lower()[:-1]])
    return ""


def _extract_date(buf: list[str], today: dt.date) -> tuple[dt.date | None, int | None, bool]:
    text = "".join(buf)
    for pat, days in ((r"\b(?:on\s+)?(?:the\s+)?day\s+after\s+tomorrow\b", 2), (r"\b(?:on\s+)?(?:a\s+)?week\s+from\s+today\b", 7),
                      (r"\b(?:on\s+|for\s+)?tomorrow(?:'?s|s)?\b", 1), (r"\b(?:on\s+|for\s+)?(?:today(?:'?s|s)?|tonight)\b", 0)):
        if m := re.search(pat, text, re.I):
            if "tonight" not in m.group(0).lower():
                _blank(buf, m.start(), m.end())
            return today + dt.timedelta(days=days), None, False
    for pat in (_DATE_DM_RE, _DATE_MD_RE):
        if (m := pat.search(text)) and (day := _w2i(m.group("day"))) is not None and 1 <= day <= 31:
            mon, yr = _MONTHS[m.group("mon").lower()], _parse_year(m.group("yr"))
            _blank(buf, m.start(), m.end())
            for year in ((yr,) if yr is not None else (today.year, today.year + 1)):
                try:
                    cand = dt.date(year, mon, day)
                except ValueError:
                    return None, None, False
                if yr is not None or cand >= today:
                    return cand, None, yr is not None and cand < today
    if m := _DAY_OFF_RE.search(text):
        dow = _WEEKDAYS[m.group("day").lower()]
        delta = (dow - today.weekday()) % 7
        _blank(buf, m.start(), m.end())
        return today + dt.timedelta(days=7 if (m.group("mod") or "").strip().lower() == "next" and delta == 0 else delta), dow, False
    return None, None, False


def _has_extra_time(rest: str) -> bool:
    return bool(_COLON_RE.search(rest) or _AP_RE.search(rest) or _HUND_RE.search(rest) or _DAY_OFF_RE.search(rest))


def parse_when(text: str, *, now_epoch: float, tz_name: str | None = None, wake_hint: bool = False, allow_period_default: bool = False) -> ParsedWhen:
    """Parse date, time, relative duration, or recurrence with exact remaining unconsumed text."""
    norm = normalize_time_text(text)
    if not norm:
        return ParsedWhen("missing", reason="empty")
    tz, low = resolve_tz(tz_name), norm.lower()
    now_dt = dt.datetime.fromtimestamp(now_epoch, tz)
    if _UNSUPP_RE.search(low):
        return ParsedWhen("unsupported", reason="unsupported_when", rest=norm)
    if _REL_EVENT_RE.search(low):
        return ParsedWhen("relative_to_event", reason="relative_to_event", rest=norm)
    buf = list(low)
    recur = _extract_recur(buf)
    tdate, dow, is_past = (None, None, False) if recur else _extract_date(buf, now_dt.date())
    if is_past:
        return ParsedWhen("past_date", target_date=tdate, reason="past_date", rest=" ".join("".join(buf).split()))
    cur = "".join(buf)
    pm = _PERIOD_RE.search(cur)
    praw = pm.group("p").lower() if pm else ""
    ap, period = _ap(praw), praw
    if pm and praw in ("noon", "midday", "midnight"):
        _blank(buf, pm.start(), pm.end())
        rest = " ".join("".join(buf).split())
        return ParsedWhen("clock", 12 if praw != "midnight" else 0, 0, target_date=tdate, weekday=dow, recur=recur, period="afternoon" if praw != "midnight" else "night", rest=rest, extra_time=_has_extra_time(rest))
    if not recur and (m := _REL_RE.search(cur)) and (m.group("lead") or m.group("tail") or (m.start() > 0 and cur[: m.start()].rstrip().endswith("for"))):
        rn = (m.group("num") or "").lower()
        val, unit = ((0.5 if m.group("half") else 1.0), "hour") if (m.group("half") or m.group("one")) else (((0.5 if rn == "half" else (2.0 if rn == "couple" else float(_w2i(rn) or 0))) + (0.5 if "and a half" in m.group(0).lower() else 0.0)), m.group("unit").lower().rstrip("s"))
        if (secs := round(val * _REL_UNITS[unit]) if val > 0 and unit in _REL_UNITS else 0) > 0:
            _blank(buf, m.start(), m.end())
            rest = " ".join("".join(buf).split())
            return ParsedWhen("relative", seconds=secs, rest=rest, extra_time=_has_extra_time(rest))
    hour = minute = span = None
    lz, local_ap = False, ap
    if m := _COLON_RE.search(cur):
        hour, minute, lz, local_ap, span = int(m.group("h")), int(m.group("m")), len(m.group("h")) == 2 and m.group("h").startswith("0"), _ap(m.group("ap")) or ap, (m.start(), m.end())
    elif m := _HUND_RE.search(cur):
        hv, mv = (12 if "two" in m.group("thous") else 11, 0) if m.group("thous") else (_w2i(m.group("h")), _w2i(m.group("m")) if m.group("m") else 0)
        if hv is not None and mv is not None:
            hour, minute, local_ap, span = hv, mv, _ap(m.group("ap")) or ap, (m.start(), m.end())
    elif (m := _PHRASE_RE.search(cur)) and (h := _w2i(m.group("h"))) is not None:
        k = " ".join(m.group("kind").split())
        hour, minute = (h, 30) if k == "half past" else ((h, 15) if k == "quarter past" else ((12 if h == 1 else h - 1), 45))
        local_ap, span = _ap(m.group("ap")) or ap, (m.start(), m.end())
    elif m := _AP_RE.search(cur):
        hv, mv = _w2i(m.group("h")), _w2i(m.group("m")) if m.group("m") else 0
        if hv is not None and mv is not None:
            hour, minute, local_ap, span = hv, mv, _ap(m.group("ap") or m.group("tod") or ("night" if m.group("nt") else "")) or ap, (m.start(), m.end())
    elif (m := (_WORD_HM_RE.search(cur) or _BARE_HM_RE.search(cur))) and (h := _w2i(m.group("h"))) is not None and 0 <= h <= 23:
        hour, minute, span = h, _w2i(m.group("m")) if m.group("m") else 0, (m.start(), m.end())
    if span is not None:
        _blank(buf, span[0], span[1])
    if pm:
        _blank(buf, pm.start(), pm.end())
    if not local_ap and (am_m := _AP_WORD_RE.search("".join(buf))):
        local_ap = _ap(am_m.group("ap"))
        _blank(buf, am_m.start(), am_m.end())
    rest = " ".join("".join(buf).split())
    extra = _has_extra_time(rest)
    if hour is not None and minute is not None:
        resolved = _apply_ampm(hour, minute, local_ap, lz=lz, wake_hint=wake_hint and not _NO_AM_HINT_RE.search(low))
        if resolved is None:
            return ParsedWhen("ambiguous_ampm", hour, minute, target_date=tdate, weekday=dow, recur=recur, period=period, reason="ambiguous_ampm", rest=rest, extra_time=extra) if 1 <= hour <= 12 and 0 <= minute <= 59 and not local_ap else ParsedWhen("missing", reason="invalid_time", rest=rest)
        if tdate is not None and tdate == now_dt.date() and dow is None and not recur and resolve_local_dt(tdate, resolved[0], resolved[1], tz, after_epoch=now_epoch)[0].timestamp() <= now_epoch:
            return ParsedWhen("past_date", target_date=tdate, reason="past_time_today", rest=rest)
        return ParsedWhen("clock", resolved[0], resolved[1], target_date=tdate, weekday=dow, recur=recur, period=period, rest=rest, extra_time=extra)
    if allow_period_default and period in _PERIOD_DEFAULTS:
        return ParsedWhen("clock", *_PERIOD_DEFAULTS[period], target_date=tdate, weekday=dow, recur=recur, period=period, rest=rest, extra_time=extra)
    return ParsedWhen("missing", target_date=tdate, weekday=dow, recur=recur, period=period, reason="missing_time", rest=rest, extra_time=extra)


def resolve_local_dt(d: dt.date, hour: int, minute: int, tz: dt.tzinfo, *, after_epoch: float | None = None) -> tuple[dt.datetime, bool]:
    """Resolve local ``(d, hour, minute)`` in ``tz``, handling DST gaps and folds."""
    fold0 = dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=tz, fold=0)
    rt0 = dt.datetime.fromtimestamp(fold0.timestamp(), tz)
    if (rt0.date(), rt0.hour, rt0.minute) != (d, hour, minute):
        base_ts = (fold0 - dt.timedelta(minutes=90)).timestamp()
        for step in range(1, 241):
            cand = dt.datetime.fromtimestamp(base_ts + step * 60, tz)
            if cand.date() >= d and (cand.hour, cand.minute) > (hour, minute):
                return cand.replace(second=0, microsecond=0), True
        return rt0, True
    fold1 = fold0.replace(fold=1)
    return (fold1, False) if (after_epoch is not None and fold0.timestamp() <= after_epoch < fold1.timestamp()) else (fold0, False)


def _recur_matches(recur: str, weekday: int) -> bool:
    return True if recur == "daily" else (weekday < 5 if recur == "weekdays" else (weekday >= 5 if recur == "weekends" else str(weekday) in recur.split(",")))


def next_occurrence(wall_time: str, recur: str, tz_name: str | None, *, after_epoch: float, allow_today_past_fold: bool = False) -> tuple[float, bool]:
    """Next strictly-future epoch for ``wall_time`` (``HH:MM``) and ``recur`` after ``after_epoch``."""
    h, m = (int(x) for x in wall_time.split(":", 1))
    tz = resolve_tz(tz_name)
    start_date = dt.datetime.fromtimestamp(after_epoch, tz).date()
    for offset in range(0, 8):
        d = start_date + dt.timedelta(days=offset)
        if recur and not _recur_matches(recur, d.weekday()):
            continue
        cand, adj = resolve_local_dt(d, h, m, tz, after_epoch=after_epoch if (offset == 0 and allow_today_past_fold) else None)
        if cand.timestamp() > after_epoch:
            return cand.timestamp(), adj
    cand, adj = resolve_local_dt(start_date + dt.timedelta(days=1), h, m, tz)
    return cand.timestamp(), adj


def format_clock(hour: int, minute: int) -> str:
    return "noon" if (hour, minute) == (12, 0) else ("midnight" if (hour, minute) == (0, 0) else f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}")


def format_recur(recur: str) -> str:
    if recur in ("daily", "weekdays", "weekends"):
        return f"every {'day' if recur == 'daily' else recur[:-1]}"
    days = [int(x) for x in recur.split(",") if x.isdigit() and 0 <= int(x) <= 6]
    return "" if not days else (f"every {_WEEKDAY_NAMES[days[0]]}" if len(days) == 1 else "every " + ", ".join(_WEEKDAY_NAMES[d] for d in days[:-1]) + f" and {_WEEKDAY_NAMES[days[-1]]}")


def resolve_when(parsed: ParsedWhen, *, now_epoch: float, tz_name: str | None = None) -> tuple[float, str, bool]:
    """Turn a resolved ``ParsedWhen`` into ``(due_epoch, spoken_when, dst_adjusted)``."""
    tz = resolve_tz(tz_name)
    now_dt = dt.datetime.fromtimestamp(now_epoch, tz)
    if parsed.kind == "relative" and parsed.seconds is not None:
        due = now_epoch + parsed.seconds
        due_dt = dt.datetime.fromtimestamp(due, tz)
        return due, f"at {format_clock(due_dt.hour, due_dt.minute)}", False
    assert parsed.hour is not None and parsed.minute is not None
    wall = f"{parsed.hour:02d}:{parsed.minute:02d}"
    if parsed.recur:
        due, adj = next_occurrence(wall, parsed.recur, tz_name, after_epoch=now_epoch, allow_today_past_fold=True)
        due_dt = dt.datetime.fromtimestamp(due, tz)
        return due, f"{format_clock(due_dt.hour, due_dt.minute)} {format_recur(parsed.recur)}{' (adjusted for daylight saving time)' if adj else ''}", adj
    if parsed.target_date is not None:
        due_dt, adj = resolve_local_dt(parsed.target_date, parsed.hour, parsed.minute, tz, after_epoch=now_epoch)
        if due_dt.timestamp() <= now_epoch and parsed.target_date == now_dt.date():
            due_dt, adj = resolve_local_dt(parsed.target_date + dt.timedelta(days=7 if parsed.weekday is not None else 1), parsed.hour, parsed.minute, tz)
    else:
        due, adj = next_occurrence(wall, "", tz_name, after_epoch=now_epoch, allow_today_past_fold=True)
        due_dt = dt.datetime.fromtimestamp(due, tz)
    d = due_dt.date()
    day_word = "today" if d == now_dt.date() else ("tomorrow" if d == now_dt.date() + dt.timedelta(days=1) else (_WEEKDAY_NAMES[d.weekday()] if (d - now_dt.date()).days < 7 else d.strftime("%B %-d")))
    tod = " morning" if day_word == "tomorrow" and 1 <= due_dt.hour < 12 else ""
    return due_dt.timestamp(), f"{f'{due_dt.hour % 12 or 12}:{due_dt.minute:02d}' if tod else format_clock(due_dt.hour, due_dt.minute)} {day_word}{tod}{' (adjusted for daylight saving time)' if adj else ''}", adj
