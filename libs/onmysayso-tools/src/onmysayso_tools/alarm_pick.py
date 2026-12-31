"""Which alarms and reminders a sentence is about, and how each is called when it is spoken of."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from typing import Any

from onmysayso_tools.alarm_time import MIDNIGHT, day_of, days_named, format_clock, recur_matches, resolve_local_dt, resolve_tz, say_when, say_which_day, shift_recur

Row = Mapping[str, Any]
_PERIODS = {"morning": (5, 11), "afternoon": (12, 17), "evening": (17, 21), "night": (19, 28), "tonight": (18, 28)}
_SMALL_WORDS = frozenset("a an the my our your his her their me us to about for of on in at that and with it is this please reminder reminders".split())


def hour_minute(wall_time: str) -> tuple[int, int] | None:
    """ "06:30"; "24:00" is the midnight at the end of a day, "25:00" one at night (see ``alarm_time``)."""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", wall_time or "")
    return (int(m[1]), int(m[2])) if m and int(m[1]) < MIDNIGHT + 5 and int(m[2]) < 60 else None


def due_of(row: Row, tz_name: str | None) -> dt.datetime:
    return dt.datetime.fromtimestamp(float(row["due_epoch"]), resolve_tz(str(row.get("tz") or "") or tz_name))


def clock_of(row: Row, tz_name: str | None) -> tuple[int, int]:
    """The time it was set for, which a snooze does not change."""
    due = due_of(row, tz_name)
    return hour_minute(str(row.get("wall_time") or "")) or (due.hour, due.minute)


def _content(text: str) -> list[str]:
    return [w.removesuffix("'s").rstrip("s") or w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _SMALL_WORDS]


def words_fit(asked: str, label: str) -> bool:
    """Whole words, and most of those that were said."""
    want, have = _content(asked), set(_content(label))
    return bool(want) and sum(w in have for w in want) * 3 > len(want) * 2


def _day_of(row: Row, cond: Mapping[str, Any], *, now: float, tz_name: str | None) -> dt.date | None:
    """The one day a repeating entry is asked about, if it comes on it."""
    tz = resolve_tz(str(row.get("tz") or "") or tz_name)
    today = dt.datetime.fromtimestamp(now, tz).date()
    h, m = clock_of(row, tz_name)
    days = [dt.date.fromisoformat(cond["date"])] if cond.get("date") else [today + dt.timedelta(days=i) for i in range(8)]
    if cond.get("weekday") is not None:
        days = [d for d in days if d.weekday() == cond["weekday"]]
    if h % 24 == 0 or h > MIDNIGHT:  # said by the other day it lies between
        days += [d + dt.timedelta(days=-1 if h else 1) for d in days]
    for d in days:
        if not recur_matches(str(row["recur"]), d.weekday()) or d in skipped_days(row):
            continue
        if resolve_local_dt(d, h, m, tz)[0].timestamp() > now:
            return d
    return None


def pick(rows: Iterable[Row], cond: Mapping[str, Any], *, now: float, tz_name: str | None) -> list[tuple[Row, dt.date | None]]:
    """What fits EVERY condition, soonest first; with the day when one day of a repeating entry is meant."""
    out: list[tuple[Row, dt.date | None]] = []
    for r in sorted(rows, key=lambda r: float(r["due_epoch"])):
        due, (h, m) = due_of(r, tz_name), clock_of(r, tz_name)
        if cond.get("ids") is not None and r["id"] not in cond["ids"]:
            continue
        if want := hour_minute(str(cond.get("wall_time") or "")):
            half = 12 if cond.get("either_half") else 24
            if (h % half, m) != (want[0] % half, want[1]):
                continue
        if cond.get("recur") and cond["recur"] not in _recurs(r, h, m):
            continue
        if cond.get("label") and not words_fit(str(cond["label"]), str(r.get("label") or "")):
            continue
        if cond.get("period"):
            lo, hi = _PERIODS.get(str(cond["period"]), (0, -1))
            if not lo <= (h if h or m else MIDNIGHT) <= hi:
                continue
        day: dt.date | None = None
        if cond.get("date") or cond.get("weekday") is not None:
            if r.get("recur"):
                if (day := _day_of(r, cond, now=now, tz_name=tz_name)) is None:
                    continue
            elif not any(cond.get("date") in (None, d.isoformat()) and cond.get("weekday") in (None, d.weekday()) for d in days_named(day_of(due, h), h, m)):
                continue
        out.append((r, day))
    return out[:1] if cond.get("order") == "first" else out[-1:] if cond.get("order") == "last" else out


def _recurs(row: Row, h: int, m: int) -> set[str]:
    """How its repetition may be said: for midnight also by the days on its other side."""
    recur = str(row.get("recur") or "")
    return {recur} if not recur or (h, m) not in ((0, 0), (MIDNIGHT, 0)) else {recur, shift_recur(recur, 1 if h else -1)}


def say_entry(row: Row, *, now: float, tz_name: str | None, snooze: bool = True) -> str:
    """ "6:30 AM every weekday, but not tomorrow", "8:00 AM tomorrow", with the end of a snooze."""
    due, (h, m) = due_of(row, tz_name), clock_of(row, tz_name)
    tz = resolve_tz(str(row.get("tz") or "") or tz_name)
    today = dt.datetime.fromtimestamp(now, tz).date()
    said = say_when(h, m, day=day_of(due, h), today=today, recur=str(row.get("recur") or ""))
    snoozed = snooze and row.get("wall_time") and (due.hour, due.minute) != (h % 24, m) and resolve_local_dt(day_of(due, h), h, m, tz)[0] != due
    if snoozed:
        said += f", snoozed until {format_clock(due.hour, due.minute)}"
    out = [d for d in skipped_days(row) if resolve_local_dt(d, h, m, tz)[0].timestamp() > now] if snooze and row.get("recur") else []
    return f"{said}, but not {join_or([say_which_day(d, today, h, m) for d in out])}" if out else said


def skipped_days(row: Row) -> list[dt.date]:
    return [dt.date.fromisoformat(d) for d in str(row.get("skips") or "").split(",") if d]


def join_or(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + (" or " if len(items) == 2 else ", or ") + items[-1]
