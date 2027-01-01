"""Deterministic time, date, recurrence, and DST resolver with span accounting."""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from onmysayso_tools.spoken_words import STARTED_AGAIN_RE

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
_REL_UNITS = {"s": 1, "sec": 1, "second": 1, "m": 60, "min": 60, "minute": 60, "h": 3600, "hr": 3600, "hour": 3600, "day": 86400, "week": 604800, "fortnight": 1209600}
_MONTH_RE, _DAY_RE = "|".join(sorted(_MONTHS, key=len, reverse=True)), "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_FULL_DAY = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_DAY_SAID = rf"(?:(?:{_FULL_DAY})|(?:(?<=on )|(?<=next )|(?<=this )|(?<=for ))(?:{_DAY_RE}))"  # "sun" and "sat" are also other words
_TENS, _ONES = r"(?:twenty|thirty|forty|fifty)", r"(?:one|two|three|four|five|six|seven|eight|nine)"
_TEEN = r"(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_ORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)"
_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|fortnights?|months?|years?)"
# What may follow a bare hour ("at five ..."). Any other word makes it a number of something: "a table for five people".
_AFTER_TIME = (r"(?:am|pm|oclock|sharp|ish|to|about|that|on|in|at|for|of|by|and|or|no|not|please|today|tonight|tomorrow|this|next|every|each|daily|from|with|so|if|when|because|the|my|named?|called|labeled|instead"
               r"|actually|sorry|wait|monday|tuesday|wednesday|thursday|friday|saturday|sunday|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays|weekdays?|weekends?|morning|afternoon|evening|night|january|february"
               r"|march|april|may|june|july|august|september|october|november|december|alarm|alarms|reminder|i|we|until|till|as|half|quarter)\b")
_NW = rf"(?:{_TENS}(?:[\s-]+{_ONES})?|{_TEEN}|zero|{_ONES}|ten|a|an|half|couple|\d+)"
_NT = rf"(?:{_TEEN}|twenty(?:[\s-]+(?:one|two|three|four))?|{_ONES}|ten)"
_MW2 = rf"(?:oh\s+{_ONES}|{_TENS}(?:[\s-]+{_ONES})?|ten|{_TEEN})"  # said without am or pm, "twenty one" is a number and no time
_MW = rf"(?:oh\s+{_ONES}|{_TENS}(?:[\s-]+{_ONES})?|ten|{_TEEN}|{_ONES})"
_DT = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?|{_TENS}(?:[\s-]+(?:{_ORD}|{_ONES}))?|{_ORD}|{_TEEN}|{_ONES}|ten)"
_YR = rf"(?:(?:19|20)\d{{2}}|two\s+thousand(?:\s+and)?\s+(?:{_TENS}(?:[\s-]+{_ONES})?|{_TEEN}|ten|{_ONES}|\d{{1,2}})|twenty\s+(?:ten|{_TEEN}|(?:twenty|thirty)(?:[\s-]+{_ONES})?))"
_UNSUPP_RE = re.compile(
    rf"\bevery\s+(?:other\b|two\b|three\b|four\b|week\b(?!\s*day|\s*end)|month\b|year\b|(?:{_MONTH_RE})\b|\w+\s+of\s+(?:the\s+)?month\b)"
    rf"|\b(?:each\s+(?:week|month|year)|weekly|monthly|yearly|odd\s+numbered|repeating\b|for\s+the\s+next\b|next\s+(?:two|three|four|\d+)\s+(?:days?|weeks?|months?|sundays|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays))\b"
    rf"|\b(?:this|next)\s+(?:week|month|year|weekend)\b|\b(?:in\s+)?(?:{_MONTH_RE})\s+month\b|\b\w+\s+of\s+every\s+month\b|\bonce\s+in\b.*\band\s+once\s+in\b"
    rf"|\bwhole\s+week\b|\bbetween\s+(?:\d{{1,2}}|[a-z]+)\s+and\s+(?:\d{{1,2}}|[a-z]+)\b"
    rf"|\b(?:{_NT}|\d{{1,2}})\s+and\s+(?:{_NT}|\d{{1,2}})\s*(?:am|pm)\b|\blast\s+(?:day|week|{_FULL_DAY})\s+(?:of|in)\b|\b{_ORD}\s+(?:{_FULL_DAY})\s+(?:of|in)\b|\bafter\s+friday\b", re.I,
)
_REL_EVENT_RE = re.compile(rf"\b(?:before|early|in\s+advance|prior\s+to|daybreak|lunchtime)\b|\bfrom\s+(?:my|the)\b|\bwhen\s+i\b|\bi\s+get\s+home\b|\bafter\s+(?!(?:{_NW}|half|couple|\d+)\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b)[a-z]+", re.I)
_RECUR_RE = (
    (re.compile(r"\b(?:every\s+week\s*day|on\s+week\s*days?|week\s*days?)\b", re.I), "weekdays"),
    (re.compile(r"\b(?:every\s+week\s*end|on\s+week\s*ends?|week\s*ends?)\b", re.I), "weekends"),
    (re.compile(r"\b(?:every\s+single\s+day|every\s*day|daily|each\s+day|seven\s+days\s+a\s+week|(?:every|each)\s+(?=(?:morning|afternoon|evening|night)\b))", re.I), "daily"),
)
_RECUR_DAYS_RE = re.compile(rf"\b(?:every|each)\s+((?:{_DAY_RE})(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s+)(?:{_DAY_RE}))*)\b", re.I)
_RECUR_PL_RE = re.compile(r"\b(?:on\s+)?(?P<d>mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays)\b", re.I)
_DATE_DM_RE = re.compile(rf"\b(?:on\s+)?(?:the\s+)?(?P<day>{_DT})\s+(?:of\s+)?(?P<mon>{_MONTH_RE})(?:[\s,]+(?P<yr>{_YR}))?\b", re.I)
_DATE_MD_RE = re.compile(rf"\b(?:on\s+)?(?P<mon>{_MONTH_RE})\s+(?P<day>{_DT})(?!\s+thousand\b)(?:[\s,]+(?P<yr>{_YR}))?\b", re.I)
_DAY_OFF_RE = re.compile(rf"\b(?P<mod>next\s+|this\s+|on\s+|for\s+)?(?P<day>{_DAY_SAID})(?:'?s)?\b", re.I)
_PERIOD_RE = re.compile(r"\b(?:(?:in\s+the|at|this|next)\s+)?(?P<p>morning|afternoon|evening|tonight|night|midday|noon|midnight)s?\b", re.I)
_TWELVE_RE = re.compile(r"\b(?:at\s+)?(?P<p>midday|noon|midnight)\b", re.I)
_AP_WORD_RE = re.compile(r"\b(?P<ap>am|pm)\b", re.I)
_COLON_RE = re.compile(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})(?:\s*(?P<ap>am|pm))?(?!\d)", re.I)
_HUND_RE = re.compile(rf"\b(?:at\s+|for\s+|by\s+|of\s+)?(?:(?P<thous>one\s+thousand\s+(?:one|two)\s+hundred)|(?P<h>\d{{1,2}}|{_NT})\s+hundred(?:\s+(?:and\s+)?(?P<m>{_MW}|\d{{2}}))?)(?:\s*(?P<ap>am|pm|oclock))?\b", re.I)
_PHRASE_RE = re.compile(
    rf"\b(?:at\s+|for\s+|by\s+)?(?!(?:5\s+(?:to|till?)\s+6|10\s+(?:to|till?)\s+11)\b)(?:(?P<half>half)|(?:a\s+)?(?P<quarter>quarter)|(?P<n>(?:five|ten|twenty|twenty[\s-]+five|5|10|20|25)(?:\s+(?:minutes?|mins?))?|(?:\d{{1,2}}|{_NW})\s+(?:minutes?|mins?)))"
    rf"\s+(?P<dir>past|after|to|of|till|til)\s+(?P<h>\d{{1,2}}|{_NT})(?!:|\s+{_UNIT}\b)(?:\s*(?P<ap>am|pm|oclock))?\b", re.I)
_HALF_RE = re.compile(rf"\bhalf\s+(?P<h>\d{{1,2}}|{_NT})\b(?!\s+(?:{_UNIT}|dozen)\b)", re.I)
_RANGE_RE = re.compile(rf"\b(?:\d{{1,2}}|{_NT})(?:\s*(?:am|pm))?\s+(?:to|or|till|until|through)\s+(?:\d{{1,2}}(?!:)|{_NT})(?:\s*(?:am|pm|oclock)\b|(?=\s*(?:$|to\b|tomorrow\b|on\b|at\b|in\b)))", re.I)
_AP_RE = re.compile(rf"\b(?:at\s+|for\s+|by\s+|of\s+)?(?P<h>\d{{1,2}}|{_NT})(?:\s+(?:and\s+)?(?P<m>{_MW}|\d{{2}}))?\s*(?:(?P<ap>am|pm|oclock)|in\s+the\s+(?P<tod>morning|afternoon|evening)|(?P<nt>at\s+night))\b", re.I)
_WORD_HM_RE = re.compile(rf"\b(?:at|for|by|until|around|about)\s+(?P<h>\d{{1,2}}|{_NT})(?:\s+(?P<m>{_MW2}))?(?!\d|:|\s*(?:%|{_UNIT}\b|percent\b))(?=\s*$|\s*[,.;!?]|\s+{_AFTER_TIME})", re.I)
_BARE_HM_RE = re.compile(rf"\b(?P<h>{_NT})\s+(?P<m>{_MW2})\b(?=\s*$|\s*[,.;!?]|\s+{_AFTER_TIME})", re.I)
_DUR = (rf"(?:(?:three\s+quarters|3\s+quarters)\s+of\s+an\s+hour|(?:a\s+)?quarter\s+of\s+an\s+hour|half\s+(?:an|a)\s+hour"
        rf"|(?:\d+\.\d+|{_NW}|a\s+couple|a\s+few)(?:\s+and\s+a\s+(?:half|quarter))?\s*(?:of\s+)?{_UNIT}(?:\s+and\s+a\s+(?:half|quarter)(?!\s+(?:an?\s+)?hour))?)")
_REL_RE = re.compile(rf"\b(?P<lead>(?:in|after)\s+(?:(?:about|around|exactly)\s+)?)?(?P<dur>{_DUR}(?:\s*(?:,|and)?\s*{_DUR})*)(?P<tail>\s+from\s+(?:now|today))?\b", re.I)
_DUR_RE = re.compile(_DUR, re.I)
_WEEK_ON_RE = re.compile(rf"\b(?:(?P<n>{_NW}|a\s+couple\s+of)\s+(?P<unit>days?|weeks?|fortnights?)\s+(?:from|on|after)\s+(?P<day>today|tomorrow|{_FULL_DAY})|(?:on\s+)?(?P<day2>today|tomorrow|{_FULL_DAY})\s+week)\b", re.I)
_NTH = rf"(?:{_ORD}|{_TENS}[\s-]+{_ORD}|\d{{1,2}}(?:st|nd|rd|th))"
_WD_NTH_RE = re.compile(rf"\b(?:on\s+)?(?P<wd>{_FULL_DAY})\s*,?\s+(?:the\s+)?(?P<day>{_NTH})(?:\s+(?:of\s+)?(?P<mon>{_MONTH_RE}))?\b", re.I)
_NTH_RE = re.compile(rf"\b(?:on|for)\s+the\s+(?P<day>{_NTH})\b(?=\s*$|\s*[,.;!?]|\s+(?:at|to|in|for|about|by|around|that|noon|midnight|\d)\b)", re.I)
_MAX_AHEAD_S = 3660 * 86400  # ten years; further than that overflows the calendar and nobody means it
_NO_AM_HINT_RE = re.compile(r"\b(?:nap|evening|afternoon|night|tonight|pm)\b", re.I)


@dataclass(frozen=True)
class ParsedWhen:
    kind: str; hour: int | None = None; minute: int | None = None; seconds: int | None = None  # noqa: E702
    target_date: dt.date | None = None; weekday: int | None = None; recur: str = ""; period: str = ""  # noqa: E702
    reason: str = ""; rest: str = ""; extra_time: bool = False  # noqa: E702
    marked: str = ""  # the same words with " | " wherever a time was taken out
    pieces: tuple[str, ...] = ()  # the words that say no time, cut where a time was taken out
    say_date: bool = False


def normalize_time_text(text: str) -> str:
    """Normalize ASR punctuation around AM/PM and o'clock without altering content words."""
    s = re.sub(r"(?<![a-zA-Z])a\.\s*m\.?(?![a-zA-Z])|\ba\s+m\b", "am", (text or "").replace("\u2019", "'").strip(), flags=re.I)
    return re.sub(r"\bo'?\s*clock\b", "oclock", re.sub(r"(?<![a-zA-Z])p\.\s*m\.?(?![a-zA-Z])|\bp\s+m\b", "pm", s, flags=re.I), flags=re.I)


_PAUSE = r"(?:[\s,.\u2026-]+(?:(?:um|uh|er|erm)\b[\s,.\u2026-]*)*)"
_TWICE_RE = re.compile(rf"\b(?P<w>[a-z']+|\d+(?::\d\d)?)(?:{_PAUSE}(?P=w)\b(?!['\u2019:]))+", re.I)
_BEGUN_RE = re.compile(r"\b(?P<b>[a-z]{1,6})-+\s*(?:(?P=b)-+\s*)*(?=(?P=b)[a-z])", re.I)  # "s-s-seven", "sev- seven"
_TEEN_HOUR = r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|1\d|2[0-3])"
# "Ten ten" is a stutter or 10:10; "seven seven" is no time that anybody says ("seven oh seven" is).
DOUBLE_HOUR_RE = re.compile(rf"\b(?P<h>{_TEEN_HOUR})(?:{_PAUSE}(?P=h)\b)+(?!:|\s+(?:{_UNIT}|{_ONES}|{_TENS}|{_TEEN}|\d+|past|to\s+(?:{_NT}|\d))\b)", re.I)
_TASK_BEGINS_RE = re.compile(rf"\b(?:not\s+to|to|about|that)\b(?!{_PAUSE}(?:to|about|that)\b)(?=\s+(?!(?:{_NT}|\d+|noon|midnight|half|a\s+quarter|quarter|about|around)\b)\S)", re.I)
_TIME_IN_TASK_RE = re.compile(rf"\b(?:at|by)(?:{_PAUSE}(?:at|by))*{_PAUSE}(?:(?:{_NT}|{_TENS}|\d+(?::\d\d)?|noon|midnight|am|pm|oclock)\b{_PAUSE}?)+", re.I)




def said_once(text: str) -> str:
    """A word that is said twice or more in a row is one word, and so is a beginning before it ("s-s-seven"). What a reminder is for
    stays as it was said ("say bye bye"), but nobody's stutter is ever said back to them; a time in it is read like any other."""
    def clean(part: str) -> str:
        part = _BEGUN_RE.sub("", part)
        held: list[str] = []

        def hold(m: re.Match[str]) -> str:
            held.append(f"{m.group('h')} {m.group('h')}")
            return f"\x00{len(held) - 1}\x00"

        part = _TWICE_RE.sub(lambda m: m.group("w"), DOUBLE_HOUR_RE.sub(hold, part))
        return re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], part)

    before = clean(text)
    if (m := _TASK_BEGINS_RE.search(before)) is None:
        return before
    # The same place in the words as they were said: after that task's first word, whatever was repeated on the way there.
    said = next((x for x in _TASK_BEGINS_RE.finditer(text)), None)
    if said is None:
        return before
    return before[: m.end()] + _TIME_IN_TASK_RE.sub(lambda x: clean(x.group(0)), STARTED_AGAIN_RE.sub("", text[said.end():]))


def local_zone_name(root: str = "/") -> str | None:
    """The NAME of this computer's zone ("America/New_York"). Today's offset is no zone: in summer it is another."""
    found = [os.environ.get("TZ", "").lstrip(":")] if root == "/" else []
    try:
        found.append(Path(root, "etc/localtime").readlink().as_posix().partition("zoneinfo/")[2])
    except OSError:
        pass
    try:
        found.append(Path(root, "etc/timezone").read_text(encoding="utf-8").strip())
    except (OSError, UnicodeDecodeError):
        pass
    for name in found:
        try:
            if name and ZoneInfo(name):
                return name
        except (ZoneInfoNotFoundError, ValueError, OSError):
            continue
    return None


def resolve_tz(tz_name: str | None) -> dt.tzinfo:
    name = (tz_name or "").strip() or local_zone_name()
    return ZoneInfo(name) if name else (dt.datetime.now().astimezone().tzinfo or dt.UTC)


def now_in_zone(tz_name: str | None, ts: float | None = None) -> dt.datetime:
    """Current time (or ``ts``) in ``tz_name``, falling back to the system zone when unset."""
    tz = resolve_tz(tz_name)
    return dt.datetime.now(tz) if ts is None else dt.datetime.fromtimestamp(ts, tz)


def _w2i(raw: str) -> int | None:
    s = raw.strip().lower().replace("-", " ")
    if len(s) > 40:  # no spoken number; int() raises on thousands of digits
        return None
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


class _Text(list[str]):
    """The letters of a sentence. Those of a time that was understood become blanks, and it is known where they were."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.gone = [False] * len(self)

    def pieces(self) -> tuple[str, ...]:
        runs = "".join("\n" if gone else c for c, gone in zip(self, self.gone, strict=True)).split("\n")
        return tuple(p for r in runs if (p := " ".join(r.split()).strip(" ,.;:!?")) and p not in _LINK_WORDS)


    def marked(self) -> str:
        cut = "".join("\n" if gone else c for c, gone in zip(self, self.gone, strict=True))
        return " ".join(re.sub(r"\n+", " | ", cut).split())


_LINK_WORDS = frozenset({"at", "on", "for", "in", "by", "the", "around", "about", "um", "uh", "please", "of", "it's", "is"})


class _BadDate(ValueError):
    """A date that the calendar does not have, or a weekday that is not that day."""


def _blank(buf: _Text, s: int, e: int) -> None:
    s, e = max(0, s), min(len(buf), e)
    if e > s:
        buf[s:e] = [" "] * (e - s)
        buf.gone[s:e] = [True] * (e - s)


def _extract_recur(buf: _Text) -> str:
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


def _count(raw: str) -> float:
    s = re.sub(r"\s+of$", "", raw.strip().lower())
    return {"half": 0.5, "a couple": 2.0, "couple": 2.0, "a few": 3.0}.get(s) or (float(s) if re.fullmatch(r"\d+\.\d+", s) else float(_w2i(s) or 0))


def _seconds(dur: str) -> float:
    """Seconds of "an hour and a half", "1 hour 30 minutes", "three quarters of an hour"; 0: not understood."""
    total = 0.0
    for m in _DUR_RE.finditer(dur.lower()):
        d = " ".join(m.group(0).split())
        if d.endswith("quarters of an hour") or d.endswith("quarter of an hour"):
            total += 2700 if "quarters" in d else 900
            continue
        if d.startswith("half a"):
            total += 1800
            continue
        more = 0.5 if "and a half" in d else (0.25 if "and a quarter" in d else 0.0)
        n, unit = re.fullmatch(rf"(.+?)\s*(?:of\s+)?({_UNIT})", re.sub(r"\s+and\s+a\s+(?:half|quarter)", "", d)).groups()  # type: ignore[union-attr]
        size, count = _REL_UNITS.get(unit.rstrip("s") or "s", 0), _count(n)
        if not size or not count:
            return 0.0
        total += (count + more) * size
    return total


def _on(year: int, month: int, day: int) -> dt.date | None:
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def _nth_day(day: int, today: dt.date, *, month: int | None = None, weekday: int | None = None) -> dt.date:
    """The next day with this number (in this month), which must fall on ``weekday`` when one was said."""
    for i in range(0, 14 if month is None else 12 * 9):
        y, mo = today.year + (today.month - 1 + i) // 12, (today.month - 1 + i) % 12 + 1
        if (month is None or mo == month) and (d := _on(y, mo, day)) is not None and d >= today:
            if weekday is not None and d.weekday() != weekday:
                raise _BadDate(d.strftime("%B %-d is a %A."))
            return d
    raise _BadDate("That date doesn't exist.")


# Days with a name that are the same every year. Others (Easter, a birthday, payday) have to be asked for.
_NAMED_DAYS: tuple[tuple[str, int, int], ...] = (
    (r"christmas\s+eve|xmas\s+eve", 12, 24), (r"christmas(?:\s+day)?|xmas(?:\s+day)?", 12, 25), (r"new\s+year'?s\s+eve", 12, 31), (r"new\s+year'?s(?:\s+day)?", 1, 1),
    (r"(?:saint\s+|st\.?\s+)?valentine'?s(?:\s+day)?", 2, 14), (r"halloween", 10, 31), (r"independence\s+day", 7, 4),
)
# "On Christmas at nine"; not "at Christmas", which is a season, and not "a present for Christmas" or "Christmas lights".
_NAMED_RE = re.compile(r"(?:\bon\s+|^\s*(?:(?:on|for|this|next)\s+)?|\b(?:alarm|up|me)\s+(?:for\s+)?(?:this\s+|next\s+)?)(?:" + "|".join(f"(?P<d{i}>{p})" for i, (p, _, _) in enumerate(_NAMED_DAYS))
                       + r")(?=\s*(?:$|[,.;!?])|\s+(?:at|to|in|by|about|that|around|morning|afternoon|evening|night|noon|\d))", re.I)


def _extract_date(buf: _Text, today: dt.date) -> tuple[dt.date | None, int | None, bool]:
    text = "".join(buf)
    if m := _NAMED_RE.search(text):
        i = next(i for i in range(len(_NAMED_DAYS)) if m.group(f"d{i}"))
        found = _nth_day(_NAMED_DAYS[i][2], today, month=_NAMED_DAYS[i][1])
        lead = re.match(r"\s*(?:alarm|up|me)\b", m.group(0), re.I)
        _blank(buf, m.start() + (lead.end() if lead else 0), m.end())
        return found, None, False
    if m := _WEEK_ON_RE.search(text):
        day = (m.group("day") or m.group("day2")).lower()
        base = today + dt.timedelta(days={"today": 0, "tomorrow": 1}[day] if day in ("today", "tomorrow") else (_WEEKDAYS[day] - today.weekday()) % 7)
        n = int(_count(m.group("n"))) if m.group("n") else 1
        days = n * (1 if (m.group("unit") or "week").startswith("day") else 14 if (m.group("unit") or "").startswith("fort") else 7)
        if days > _MAX_AHEAD_S // 86400 or len(m.group("n") or "") > 40:  # ``_w2i`` reads nothing that long
            raise _BadDate("That is too far off.")
        if n > 0:
            _blank(buf, m.start(), m.end())
            return base + dt.timedelta(days=days), None, False
    if m := _WD_NTH_RE.search(text):
        found = _nth_day(_w2i(m.group("day")) or 0, today, month=_MONTHS[m.group("mon").lower()] if m.group("mon") else None, weekday=_WEEKDAYS[m.group("wd").lower()])
        _blank(buf, m.start(), m.end())
        return found, None, False
    if (m := _NTH_RE.search(text)) and not _DATE_DM_RE.search(text):
        found = _nth_day(_w2i(m.group("day")) or 0, today)
        _blank(buf, m.start(), m.end())
        return found, None, False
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
            if yr is None:
                return _nth_day(day, today, month=mon), None, False
            if (cand := _on(yr, mon, day)) is None:
                raise _BadDate("That date doesn't exist.")
            return cand, None, cand < today
    if m := _DAY_OFF_RE.search(text):
        dow = _WEEKDAYS[m.group("day").lower()]
        delta = (dow - today.weekday()) % 7
        _blank(buf, m.start(), m.end())
        return today + dt.timedelta(days=7 if (m.group("mod") or "").strip().lower() == "next" and delta == 0 else delta), dow, False
    return None, None, False


def _has_extra_time(rest: str) -> bool:
    return bool(_COLON_RE.search(rest) or _AP_RE.search(rest) or _HUND_RE.search(rest) or _DAY_OFF_RE.search(rest) or _DATE_DM_RE.search(rest) or _DATE_MD_RE.search(rest))


def _said_time(cur: str) -> tuple[int, int, str, bool, int, int, bool] | None:
    """``(hour, minute, am/pm words, said with a leading zero, start, end, "half seven")`` of the first clock time."""
    if (m := _PHRASE_RE.search(cur)) and (h := _w2i(m.group("h"))) is not None and 1 <= h <= 12:
        n = 30 if m.group("half") else (15 if m.group("quarter") else _w2i(re.sub(r"\s*(?:minutes?|mins?)$", "", m.group("n"), flags=re.I)))
        after = m.group("dir").lower() in ("past", "after")
        if n is not None and 0 < n < 60 and (after or not m.group("half")):
            return h if after else (h - 1 or 12), n if after else 60 - n, m.group("ap") or "", False, m.start(), m.end(), False
    if m := _COLON_RE.search(cur):
        return int(m.group("h")), int(m.group("m")), m.group("ap") or "", len(m.group("h")) == 2 and m.group("h").startswith("0"), m.start(), m.end(), False
    if m := _HUND_RE.search(cur):
        hv, mv = (12 if "two" in m.group("thous") else 11, 0) if m.group("thous") else (_w2i(m.group("h")), _w2i(m.group("m")) if m.group("m") else 0)
        return None if hv is None or mv is None else (hv, mv, m.group("ap") or "", False, m.start(), m.end(), False)
    if (m := _HALF_RE.search(cur)) and (h := _w2i(m.group("h"))) is not None and 1 <= h <= 12:
        return h, 30, "", False, m.start(), m.end(), True
    if m := _AP_RE.search(cur):
        hv, mv = _w2i(m.group("h")), _w2i(m.group("m")) if m.group("m") else 0
        return None if hv is None or mv is None else (hv, mv, m.group("ap") or m.group("tod") or ("night" if m.group("nt") else ""), False, m.start(), m.end(), False)
    if (m := (_WORD_HM_RE.search(cur) or _BARE_HM_RE.search(cur))) and (h := _w2i(m.group("h"))) is not None and 0 <= h <= 23:
        return h, _w2i(m.group("m")) or 0 if m.group("m") else 0, "", False, m.start(), m.end(), False
    return None


# ---- the hours of a night belong to the day it began on -------------------------------------------------------------------------
#
# "Midnight on Friday" and "Friday night at one" are said of the evening. So such a time keeps the day that was said, with an hour
# past 24: Friday 24:00, Friday 25:00. Only here is it known what moment that is (``resolve_local_dt``) and how it is called
# (``say_when``, ``say_which_day``). "12 AM on Friday" is Friday 0:00, the night before.

MIDNIGHT = 24


def late_hour(hour: int, said: str) -> int | None:
    """The hour past 24 for "midnight", "12 at night" and "two at night"; None: an hour of the day itself."""
    if said == "midnight" or (said in ("night", "tonight") and hour == 12):
        return MIDNIGHT
    return MIDNIGHT + hour if said in ("night", "tonight") and 1 <= hour <= 4 else None


def settle(hour: int, minute: int, day: dt.date | None, recur: str) -> tuple[int, int, dt.date | None]:
    """One way to keep each moment: midnight belongs to the evening before, one at night to the day it is on. What repeats on
    certain days keeps them as they were said."""
    if recur and recur != "daily":
        return hour, minute, day
    if (hour, minute) == (0, 0):
        return MIDNIGHT, 0, None if day is None else day - dt.timedelta(days=1)
    if hour >= MIDNIGHT and (hour, minute) != (MIDNIGHT, 0):
        return hour - 24, minute, None if day is None else day + dt.timedelta(days=1)
    return hour, minute, day


def day_of(due: dt.datetime, hour: int) -> dt.date:
    """The day an entry for ``hour`` belongs to, from the moment it is due."""
    return due.date() - dt.timedelta(days=1 if hour >= MIDNIGHT else 0)


def days_named(day: dt.date, hour: int, minute: int) -> tuple[dt.date, ...]:
    """The days somebody may name for it: its own, and for midnight the other one it lies between."""
    if hour >= MIDNIGHT:
        return day, day + dt.timedelta(days=1)
    return (day, day - dt.timedelta(days=1)) if (hour, minute) == (0, 0) else (day,)


def shift_recur(recur: str, days: int) -> str:
    """The same nights, counted from the day before or after."""
    if not days or recur in ("", "daily"):
        return recur
    on = {"weekdays": range(5), "weekends": range(5, 7)}.get(recur) or [int(x) for x in recur.split(",")]
    return ",".join(str(d) for d in sorted((d + days) % 7 for d in on))


_NIGHT_FROM_RE = re.compile(rf"(?:\bin\s+|\bon\s+)?\bthe\s+night\s+from\s+(?P<d>{_FULL_DAY}|today|tomorrow)\s+(?:to|on)\s+(?:{_FULL_DAY}|tomorrow)\b(?:,?\s+(?P<mon>{_MONTH_RE})\s+(?P<day>\d{{1,2}})\b)?", re.I)
_MIDNIGHT_OF_RE = re.compile(r"\bmidnight\s+at\s+the\s+(?:(?P<start>start|beginning)|end)\s+of\s+", re.I)


def _plain_night(text: str) -> str:
    """Our own names for a night (``say_when``), said back to us, in the words that people use."""
    text = _MIDNIGHT_OF_RE.sub(lambda m: "12 am on " if m.group("start") else "midnight on ", text)
    text = re.sub(r"\bon\s+(?=every\b)", "", text)
    text = re.sub(r"\bin\s+the\s+night\s+after\s+every\s+(\w+)", r"every \1 night", text)

    def evening(m: re.Match[str]) -> str:
        day = m.group("d")
        if m.group("mon") and (morning := _on(2000, _MONTHS[m.group("mon").lower()], int(m.group("day")))) is not None:
            day = f"{morning - dt.timedelta(days=1):%B %d}".lower()
        return f"on {day}" if "midnight" in text else f"on {day} at night" if m.group("mon") else f"{day} night"

    return _NIGHT_FROM_RE.sub(evening, text)


def say_which_day(day: dt.date, today: dt.date, hour: int = 12, minute: int = 0) -> str:
    """ "tomorrow", "Friday", "June 19"; for midnight "tonight" or "the night from Friday to Saturday"."""
    if (hour, minute) == (0, 0):
        day, hour = day - dt.timedelta(days=1), MIDNIGHT
    ahead = (day - today).days
    if hour >= MIDNIGHT:
        after = day + dt.timedelta(days=1)
        return "tonight" if ahead == 0 else f"the night from {_WEEKDAY_NAMES[day.weekday()]} to {_WEEKDAY_NAMES[after.weekday()]}{'' if -7 < ahead < 6 else f', {after:%B} {after.day}'}"
    return "today" if ahead == 0 else "tomorrow" if ahead == 1 else _WEEKDAY_NAMES[day.weekday()] if 0 < ahead < 7 else f"{day:%B} {day.day}"


def say_when(hour: int, minute: int, *, day: dt.date | None = None, today: dt.date | None = None, recur: str = "") -> str:
    """ "6:30 AM tomorrow", "midnight in the night from Friday to Saturday", "midnight at the end of every Friday"."""
    clock = format_clock(hour, minute)
    if recur:
        every = format_recur(recur)
        if recur == "daily" or (hour < MIDNIGHT and (hour, minute) != (0, 0)):
            return f"{clock} {every}"
        return f"{clock} at the {'end' if hour else 'start'} of {every}" if (hour % 24, minute) == (0, 0) else f"{clock} in the night after {every}"
    assert day is not None and today is not None
    which = say_which_day(day, today, hour, minute)
    return f"{clock} {'in ' if which.startswith('the night') else ''}{which}"


NEAR_S = 4 * 3600.0  # "at eight" said at five means this evening; said at noon it may be either


def _halves(hour: int, minute: int, tz: dt.tzinfo, now_epoch: float) -> list[tuple[float, int]]:
    """The next times a clock face shows this, soonest first: ``(epoch, hour of the day)``."""
    today = dt.datetime.fromtimestamp(now_epoch, tz).date()
    return sorted(next((e, h) for i in range(3) if (e := resolve_local_dt(today + dt.timedelta(days=i), h, minute, tz)[0].timestamp()) > now_epoch)
                  for h in (hour % 12, hour % 12 + 12))


def parse_when(text: str, *, now_epoch: float, tz_name: str | None = None, wake_hint: bool = False, allow_period_default: bool = False,
               day: dt.date | None = None, on_other_days: bool = False) -> ParsedWhen:
    """Parse date, time, relative duration, or recurrence with exact remaining unconsumed text.

    ``allow_period_default``: a reminder. "In the evening" is time enough, and "at eight" is asked unless the nearer one is clear.
    ``day``: the day is known from before (an answer to "What time?"). ``on_other_days``: it repeats, or the day is still to be asked;
    either way "at nine" is not the nine o'clock that is near now."""
    norm = normalize_time_text(text)
    if not norm:
        return ParsedWhen("missing", reason="empty")
    tz, low = resolve_tz(tz_name), _plain_night(norm.lower())
    now_dt = dt.datetime.fromtimestamp(now_epoch, tz)
    if _UNSUPP_RE.search(low):
        return ParsedWhen("unsupported", reason="unsupported_when", rest=norm)
    if _REL_EVENT_RE.search(_REL_RE.sub(" ", _WEEK_ON_RE.sub(" ", _PHRASE_RE.sub(" ", re.sub(r"\bday\s+after\s+tomorrow\b", " ", low))))):
        return ParsedWhen("relative_to_event", reason="relative_to_event", rest=norm)
    buf = _Text(low)

    def left() -> dict[str, Any]:
        rest = " ".join("".join(buf).split())
        return {"rest": rest, "extra_time": _has_extra_time(rest), "pieces": buf.pieces(), "marked": buf.marked()}

    recur = _extract_recur(buf)
    rel = None if recur else _REL_RE.search("".join(buf))
    if rel and (minutes_to := _PHRASE_RE.search("".join(buf))) and minutes_to.start() < rel.end() and rel.start() < minutes_to.end():
        rel = None  # "for three minutes to eight" is a time of the day
    if rel and not (rel.group("lead") or rel.group("tail") or (rel.start() > 0 and "".join(buf)[: rel.start()].rstrip().endswith("for"))):
        rel = None
    ahead = _seconds(rel.group("dur")) if rel else 0.0
    if ahead > _MAX_AHEAD_S:
        return ParsedWhen("unsupported", reason="unsupported_when", rest=norm)
    if rel and not _WEEK_ON_RE.search("".join(buf)) and (secs := round(ahead)) > 0:
        _blank(buf, rel.start(), rel.end())
        if not re.search(r"\b(?:day|week|fortnight)s?\b", rel.group("dur")) or secs % 86400:
            return ParsedWhen("relative", seconds=secs, **left())
        tdate, dow, is_past = now_dt.date() + dt.timedelta(days=secs // 86400), None, False
    elif rel and re.search(r"\b(?:month|year)s?\b", rel.group("dur")):
        return ParsedWhen("unsupported", reason="unsupported_when", rest=norm)
    else:
        try:
            tdate, dow, is_past = (None, None, False) if recur else _extract_date(buf, now_dt.date())
        except _BadDate as bad:
            return ParsedWhen("bad_date", reason=str(bad), rest=norm)
    if tdate is None and not recur:
        tdate = day
    if is_past:
        return ParsedWhen("past_date", target_date=tdate, reason="past_date", rest=" ".join("".join(buf).split()))
    say_date = bool(re.search(rf"\bnext\s+(?:{_FULL_DAY})\b", low))
    cur = "".join(buf)
    pm = _TWELVE_RE.search(cur) or _PERIOD_RE.search(cur)
    period = pm.group("p").lower() if pm else ""
    if pm and period in ("noon", "midday", "midnight"):
        twelve = re.search(r"\b(?:at\s+)?(?:12|twelve)\s+$", cur[: pm.start()])
        _blank(buf, twelve.start() if twelve else pm.start(), pm.end())
        if night := re.search(r"\b(?:tonight|(?:at\s+)?night)\b", "".join(buf)) if period == "midnight" else None:  # "Friday night at midnight"
            _blank(buf, night.start(), night.end())
        return ParsedWhen("clock", 12 if period != "midnight" else MIDNIGHT, 0, target_date=tdate, weekday=dow, recur=recur, period="afternoon" if period != "midnight" else "night", say_date=say_date, **left())
    said = None if _RANGE_RE.search(cur) and not _PHRASE_RE.search(cur) else _said_time(cur)
    if said is not None:
        _blank(buf, said[4], said[5])
    if pm:
        _blank(buf, pm.start(), pm.end())
    ap_word = (said[2].lower() if said else "") or period
    if not _ap(ap_word) and (am_m := _AP_WORD_RE.search("".join(buf))):
        ap_word = am_m.group("ap").lower()
        _blank(buf, am_m.start(), am_m.end())
    if ap_word and "tonight" in low:
        ap_word = ap_word if ap_word in ("am", "pm") else "tonight"
    common: dict[str, Any] = {"recur": recur, "period": period, "say_date": say_date, **left()}
    if said is None:
        if allow_period_default and period in _PERIOD_DEFAULTS:
            h, m = _PERIOD_DEFAULTS[period]
            if tdate is not None and tdate == now_dt.date() and resolve_local_dt(tdate, h, m, tz)[0].timestamp() <= now_epoch:
                return ParsedWhen("missing", target_date=tdate, weekday=dow, reason="missing_time", **common)
            return ParsedWhen("clock", h, m, target_date=tdate, weekday=dow, **common)
        return ParsedWhen("missing", target_date=tdate, weekday=dow, reason="missing_time", **common)
    hour, minute, lz, ap = said[0], said[1], said[3], _ap(ap_word)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return ParsedWhen("missing", reason="invalid_time", rest=common["rest"])
    ask = ParsedWhen("ambiguous_ampm", hour, minute, target_date=tdate, weekday=dow, reason="ambiguous_ampm", **common)
    if said[6]:  # "half seven" is 6:30 to some and 7:30 to others
        return replace(ask, kind="unclear_half", reason="unclear_half")
    if (late := late_hour(hour, ap_word)) is not None:
        return ParsedWhen("clock", late, minute, target_date=tdate, weekday=dow, **common)
    resolved = _apply_ampm(hour, minute, ap, lz=lz, wake_hint=wake_hint and not _NO_AM_HINT_RE.search(low))
    if not ap and not lz and 1 <= hour <= 12 and not recur:
        both = _halves(hour, minute, tz, now_epoch)
        if tdate == now_dt.date():  # today: what is over is not meant
            still = [h for e, h in both if dt.datetime.fromtimestamp(e, tz).date() == tdate]
            resolved = (still[0], minute) if len(still) == 1 else resolved
        elif allow_period_default and tdate is None and not on_other_days and 7 <= hour <= 11:
            resolved = (both[0][1], minute) if both[0][0] - now_epoch <= NEAR_S else None
    if resolved is None:
        return ask if 1 <= hour <= 12 and not ap else ParsedWhen("missing", reason="invalid_time", rest=common["rest"])
    if tdate is not None and tdate == now_dt.date() and dow is None and not recur and resolve_local_dt(tdate, resolved[0], resolved[1], tz, after_epoch=now_epoch)[0].timestamp() <= now_epoch:
        return ParsedWhen("past_date", target_date=tdate, reason="past_time_today", rest=common["rest"])
    return ParsedWhen("clock", resolved[0], resolved[1], target_date=tdate, weekday=dow, **common)


def resolve_local_dt(d: dt.date, hour: int, minute: int, tz: dt.tzinfo, *, after_epoch: float | None = None) -> tuple[dt.datetime, bool]:
    """Resolve local ``(d, hour, minute)`` in ``tz``, handling DST gaps and folds. An hour past 24 is in the night after ``d``."""
    if hour >= MIDNIGHT:
        d, hour = d + dt.timedelta(days=1), hour - 24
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


def recur_matches(recur: str, weekday: int) -> bool:
    return True if recur == "daily" else (weekday < 5 if recur == "weekdays" else (weekday >= 5 if recur == "weekends" else str(weekday) in recur.split(",")))


def recur_is_known(recur: str) -> bool:
    return recur in ("daily", "weekdays", "weekends") or all(x.isdigit() and int(x) <= 6 for x in recur.split(","))


def next_occurrence(wall_time: str, recur: str, tz_name: str | None, *, after_epoch: float, allow_today_past_fold: bool = False, skips: str = "") -> tuple[float, bool]:
    """Next strictly-future epoch for ``wall_time`` (``HH:MM``) and ``recur`` after ``after_epoch``, without the days in ``skips``."""
    h, m = (int(x) for x in wall_time.split(":", 1))
    tz = resolve_tz(tz_name)
    start_date = dt.datetime.fromtimestamp(after_epoch, tz).date()
    left_out = {x for x in skips.split(",") if x}
    for offset in range(-1, 8 * (1 + len(left_out))):  # the night of yesterday may still be to come
        d = start_date + dt.timedelta(days=offset)
        if (recur and not recur_matches(recur, d.weekday())) or d.isoformat() in left_out:
            continue
        cand, adj = resolve_local_dt(d, h, m, tz, after_epoch=after_epoch if (offset == 0 and allow_today_past_fold) else None)
        if cand.timestamp() > after_epoch:
            return cand.timestamp(), adj
    cand, adj = resolve_local_dt(start_date + dt.timedelta(days=1), h, m, tz)
    return cand.timestamp(), adj


def format_clock(hour: int, minute: int) -> str:
    hour %= 24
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
        ahead = (due_dt.date() - now_dt.date()).days
        day = "" if ahead == 0 or parsed.seconds < 43200 else " tomorrow" if ahead == 1 else f" {_WEEKDAY_NAMES[due_dt.weekday()]}" if ahead < 7 else due_dt.strftime(" %B %-d")
        return due, f"at {format_clock(due_dt.hour, due_dt.minute)}{day}", False
    assert parsed.hour is not None and parsed.minute is not None
    hour, minute, day = settle(parsed.hour, parsed.minute, parsed.target_date, parsed.recur)
    today, wall = now_dt.date(), f"{hour:02d}:{minute:02d}"
    if parsed.recur or day is None:
        due, adj = next_occurrence(wall, parsed.recur, tz_name, after_epoch=now_epoch, allow_today_past_fold=True)
        due_dt = dt.datetime.fromtimestamp(due, tz)
    else:
        due_dt, adj = resolve_local_dt(day, hour, minute, tz, after_epoch=now_epoch)
        if due_dt.timestamp() <= now_epoch and day == today:
            due_dt, adj = resolve_local_dt(day + dt.timedelta(days=7 if parsed.weekday is not None else 1), hour, minute, tz)
    day = day_of(due_dt, hour)
    if adj:  # what is said is when it really comes
        hour, minute = due_dt.hour, due_dt.minute
    if parsed.recur:
        said = say_when(hour, minute, recur=parsed.recur)
    elif day == today + dt.timedelta(days=1) and 1 <= hour < 12:
        said = f"{hour}:{minute:02d} tomorrow morning"
    elif parsed.say_date and day > today + dt.timedelta(days=1) and 0 < hour < MIDNIGHT:
        said = f"{format_clock(hour, minute)} {day:%A, %B} {day.day}"
    else:
        said = say_when(hour, minute, day=day, today=today)
    return due_dt.timestamp(), f"{said}{' (adjusted for daylight saving time)' if adj else ''}", adj
