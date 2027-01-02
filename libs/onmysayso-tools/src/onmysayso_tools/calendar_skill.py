"""Read-only calendar skill over Home Assistant ``calendar.*`` entities: today, tomorrow, or the rest of this week.

Only the calendars listed under ``skills.calendar.calendars`` are read, and only with a GET. The skill is declared
``llm=never``: it is picked by the decision model, answered in code, and never offered to a chat model as a tool.
Who may hear which calendar is the ``calendar_access`` policy decision. Every answer is marked private, so that event
titles (which other people can write, by sending an invitation) do not go into a later hosted prompt.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from onmysayso_tools.alarm_time import now_in_zone
from onmysayso_tools.form import Field, FieldType, Form, FormTurnCall, FormTurnOutcome, Ready
from onmysayso_tools.ha import HaError
from onmysayso_tools.skill_spec import (
    UNKNOWN_LISTENER, Listener, PolicyLimit, Skill, SkillLlm, SkillResult, SkillStatus, speak_tool_result,
)
from onmysayso_voice.speakerid.access import Cap

CALENDAR_ACCESS_DECISION = "calendar_access"
MAX_SPOKEN_EVENTS = 8
MAX_TITLE_CHARS = 80
MIN_READ_SECONDS = 0.5

When = Literal["today", "tomorrow", "week"]
Scope = Literal["all", "household"]

# --- Reading the sentence: every word must be accounted for, or the turn is not ours. -----------------------------------

_WHEN = r"(?:(?:(?:on|for) )?(?P<day>today|tomorrow)|(?:(?:for|during) )?(?:the rest of )?(?:this|the) (?P<week>week))"
_SHARED = r"(?:family|household|shared|house)"
_NOUN = r"(?:calendar|calendars|schedule|agenda|diary)"
_CAL = rf"(?:(?:the|my|our) )?(?:(?P<shared>{_SHARED}) )?{_NOUN}"
_THINGS = r"(?:events|appointments|plans|meetings)"
_ON = r"(?:on|going on|happening|planned|scheduled|coming up)"
_SHAPES: tuple[str, ...] = (
    rf"what is {_ON}(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"what is (?:on|in) {_CAL} {_WHEN}",
    rf"what is {_CAL}(?: looking like| like)? {_WHEN}",
    rf"what does {_CAL} (?:look like|say) {_WHEN}",
    rf"what does {_WHEN} look like",
    r"what does (?:my|our) (?P<week>week) look like",
    rf"what does (?:my|our|the) day look like {_WHEN}",
    rf"what is (?:my|our|the) day looking like {_WHEN}",
    rf"what is (?:my|our) day like {_WHEN}",
    r"what is (?P<day>today|tomorrow) s? ?looking like",
    r"what is (?P<day>today|tomorrow)(?: s)? look like",
    rf"what is (?:my|our) day look like {_WHEN}",
    rf"anything (?:on|in) {_CAL} {_WHEN}",
    r"what is on this (?P<week>week) s (?:schedule|agenda|calendar)",
    rf"how does {_CAL} look {_WHEN}",
    rf"how is {_CAL} looking {_WHEN}",
    rf"what (?:do (?:i|we) have|have (?:i|we) got|have we)(?: {_ON})?(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"what (?:are we|am i) (?:doing|up to) {_WHEN}",
    rf"(?:do (?:i|we) have|have (?:i|we) got) (?:anything|something)(?: {_ON})?(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"(?:do (?:i|we) have|have (?:i|we) got) (?:any )?{_THINGS}(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"(?:is there|there is) (?:anything|something)(?: {_ON})?(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"(?:are there )?any {_THINGS}(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"(?:is )?anything {_ON}(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"(?:read|check|show|tell)(?: me| us)? {_CAL} {_WHEN}",
    rf"(?:read|tell)(?: me| us)? what is {_ON}(?: (?:on|in) {_CAL})? {_WHEN}",
    rf"what (?:are )?(?:the |my |our )?(?:(?P<shared>{_SHARED}) )?{_THINGS}(?: are there| do (?:i|we) have)? {_WHEN}",
    rf"what is (?:the|my|our) (?P<shared>{_SHARED} )?(?:plan|plans) {_WHEN}",
    rf"{_CAL} {_WHEN}",
    rf"{_WHEN} what is (?:{_ON}|(?:on|in) {_CAL})",
    rf"{_WHEN} what do (?:i|we) have(?: {_ON})?",
    r"(?:what is (?:on )?)?(?P<day>today|tomorrow) s (?:schedule|agenda|calendar|events|plans)",
)
_PATTERNS = tuple(re.compile(shape) for shape in _SHAPES)
_LEAD = re.compile(r"^(?:(?:hey|hi|ok|okay|so|and|please|can you|could you|would you|will you|tell me|let me know) )+")
_TAIL = re.compile(r"(?: (?:please|thanks|thank you))+$")


_NEWS_TOO = re.compile(r"\b(?:going on|happening)\b")
_NOUN_SAID = re.compile(rf"\b(?:{_NOUN}|{_THINGS})\b")


def may_mean_something_else(text: str) -> bool:
    """"What's going on today" asks about the news as often as about the calendar. Without the word for a calendar or
    an event in it, only the decision model may say which it is."""
    said = _plain(text)
    return bool(_NEWS_TOO.search(said)) and not _NOUN_SAID.search(said)


def _plain(text: str) -> str:
    low = text.casefold().replace("’", "'")
    low = re.sub(r"\b(what|how|there)'s\b", r"\1 is", low)
    low = re.sub(r"\bwhats\b", "what is", low)
    low = re.sub(r"\btodays\b", "today s", low)
    low = re.sub(r"\btomorrows\b", "tomorrow s", low)
    return " ".join(re.sub(r"[^\w]+", " ", low).split())


def parse_calendar_command(text: str) -> dict[str, str] | None:
    """``{"when": ..., "scope": ...}`` when the whole sentence asks to hear the calendar, else None."""
    said = _TAIL.sub("", _LEAD.sub("", _plain(text)))
    for pattern in _PATTERNS:
        if (found := pattern.fullmatch(said)) is None:
            continue
        groups = found.groupdict()
        when: When = "week" if groups.get("week") else ("tomorrow" if groups.get("day") == "tomorrow" else "today")
        scope: Scope = "household" if groups.get("shared") else "all"
        return {"when": when, "scope": scope}
    return None


# --- Which calendars, and who may hear them. ----------------------------------------------------------------------------

_ENTITY = re.compile(r"calendar\.[a-z0-9_]{1,80}")


@dataclass(frozen=True)
class CalendarSource:
    entity_id: str
    person: str = ""  # whose it is; "": the household's
    private: bool = False  # a person's calendar that is not read where others may hear


@dataclass(frozen=True)
class CalendarSettings:
    calendars: tuple[CalendarSource, ...] = ()


def parse_calendar_settings(raw: Any) -> CalendarSettings:
    if raw is None:
        return CalendarSettings()
    if not isinstance(raw, Mapping):
        raise ValueError("skills.calendar must be an object")
    if extra := set(raw) - {"calendars"}:
        raise ValueError(f"unknown skills.calendar key(s): {sorted(extra)}")
    entries = raw.get("calendars", [])
    if not isinstance(entries, (list, tuple)):
        raise ValueError("skills.calendar.calendars must be a list")
    found: list[CalendarSource] = []
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) - {"entity", "person", "private"}:
            raise ValueError("skills.calendar.calendars entries take entity, person and private")
        entity, person, private = entry.get("entity"), entry.get("person", ""), entry.get("private", False)
        if not isinstance(entity, str) or not _ENTITY.fullmatch(entity):
            raise ValueError("skills.calendar.calendars.entity must be a calendar.<name> entity")
        if any(c.entity_id == entity for c in found):
            raise ValueError(f"skills.calendar.calendars lists {entity} twice")
        if not isinstance(person, str) or ("person" in entry and not person.strip()):
            raise ValueError("skills.calendar.calendars.person must be a name")
        if not isinstance(private, bool) or (private and not person):
            raise ValueError("skills.calendar.calendars.private is true or false, and only a person's calendar can be private")
        found.append(CalendarSource(entity, person.strip(), private))
    return CalendarSettings(tuple(found))


@dataclass(frozen=True)
class CalendarAccessFacts:
    profile: str
    lowered: bool
    guest: bool
    perhaps_the_tv: bool
    shared_room: bool
    voice_sure: bool  # this turn itself showed who is speaking
    personal: bool  # a person's calendar, not the household's
    own: bool  # that person is the one taken to be asking
    private: bool


@dataclass(frozen=True)
class CalendarAccessOutcome:
    allowed: bool


CALENDAR_ACCESS_FALLBACK = CalendarAccessOutcome(allowed=False)


def decide_calendar_access(facts: CalendarAccessFacts) -> CalendarAccessOutcome:
    """Built-in default: the household's calendars for adults, teens and children; a person's calendar only for that
    person, surely recognized, and a private one not in a shared room. Nothing for guests, unknown or lowered voices,
    or what may be the television."""
    if facts.perhaps_the_tv or facts.guest or facts.lowered or facts.profile not in ("adult", "teen", "child"):
        return CALENDAR_ACCESS_FALLBACK
    if not facts.personal:
        return CalendarAccessOutcome(allowed=True)
    return CalendarAccessOutcome(allowed=facts.own and facts.voice_sure and not (facts.private and facts.shared_room))


def _may_hear(policy: Any, facts: CalendarAccessFacts) -> bool:
    if policy is None:
        return decide_calendar_access(facts).allowed
    res = policy.decide(CALENDAR_ACCESS_DECISION, facts)
    value = getattr(res, "value", None)
    decided = getattr(getattr(res, "status", None), "value", None) == "decided"
    return decided and isinstance(value, CalendarAccessOutcome) and value.allowed


# --- Events. ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class _Event:
    day: dt.date
    timed: bool  # all-day ones come first
    start: dt.time
    title: str
    when: str  # said after the title: " at 9 AM", ", all day", " until 6 AM"


def _title(raw: Any) -> str:
    clean = "".join(ch if ch.isprintable() else " " for ch in str(raw or ""))
    clean = " ".join(clean.split())
    if len(clean) > MAX_TITLE_CHARS:
        clean = clean[:MAX_TITLE_CHARS].rsplit(" ", 1)[0] + " and so on"
    return clean.rstrip(".!?,;:") or "something with no title"


def _moment(node: Any, zone: dt.tzinfo | None) -> tuple[dt.datetime, bool]:
    """A start or end as Home Assistant gives it, in the place's time, and whether it has a time of day."""
    if not isinstance(node, Mapping):
        raise ValueError("event without a start or end")
    if "dateTime" in node:
        when = dt.datetime.fromisoformat(str(node["dateTime"]))
        return (when.astimezone(zone) if when.tzinfo else when.replace(tzinfo=zone)), True
    return dt.datetime.combine(dt.date.fromisoformat(str(node["date"])), dt.time(), zone), False


def _events(raw: Sequence[Mapping[str, Any]], first: dt.datetime, after: dt.datetime, today: dt.date) -> list[_Event]:
    out: list[_Event] = []
    for item in raw:
        start, timed = _moment(item.get("start"), first.tzinfo)
        end, ends_timed = _moment(item.get("end"), first.tzinfo)
        if start >= after or not (end > first or start >= first):
            continue
        shown = max(start, first)
        day = shown.date()
        # The last day it is on: an end at midnight, as every all-day end is, belongs to the day before.
        last = (end - dt.timedelta(days=1)).date() if not ends_timed else end.date() - dt.timedelta(days=end.time() == dt.time())
        under_way = start < first  # began before the days asked for
        if timed and not under_way:
            when = f" at {_clock(shown.time())}"
        elif timed and end < dt.datetime.combine(day + dt.timedelta(days=1), dt.time(), first.tzinfo):
            when = f" until {_clock(end.time())}"
        else:
            when = f", all day until {_day_name(last, today)}" if last > day else ", all day"
        timed = timed and not under_way
        out.append(_Event(day, timed, shown.time() if timed else dt.time(), _title(item.get("summary")), when))
    return out


def _day_name(day: dt.date, today: dt.date) -> str:
    ahead = (day - today).days
    if ahead == 1:
        return "tomorrow"
    return day.strftime("%A") if ahead < 7 else f"{day:%A %B} {day.day}"


def _clock(at: dt.time) -> str:
    half = "AM" if at.hour < 12 else "PM"
    hour = at.hour % 12 or 12
    return f"{hour}:{at.minute:02d} {half}" if at.minute else f"{hour} {half}"


def _joined(parts: Sequence[str]) -> str:
    return " and ".join(parts) if len(parts) <= 2 else f"{', '.join(parts[:-1])}, and {parts[-1]}"


def _span(when: str, today: dt.date) -> tuple[dt.date, dt.date]:
    """First day asked for, and the day after the last. A week ends with Sunday."""
    if when == "tomorrow":
        return today + dt.timedelta(days=1), today + dt.timedelta(days=2)
    return today, today + dt.timedelta(days=7 - today.weekday() if when == "week" else 1)


def _said(events: Sequence[_Event], today: dt.date) -> str:
    shown, left = events[:MAX_SPOKEN_EVENTS], len(events) - MAX_SPOKEN_EVENTS
    days: dict[dt.date, list[str]] = {}
    for e in shown:
        days.setdefault(e.day, []).append(e.title + e.when)
    names = {today: "Today", today + dt.timedelta(days=1): "Tomorrow"}
    text = " ".join(f"{names.get(day) or day.strftime('%A')}: {_joined(items)}." for day, items in days.items())
    return f"{text} And {left} more." if left > 0 else text


_PERIOD = {"today": "today", "tomorrow": "tomorrow", "week": "for the rest of this week"}


def read_calendars(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    """Read the calendars this listener may hear and say what is on them. Nothing is ever written."""
    assistant = ctx.assistant
    ha = getattr(getattr(assistant, "c", None), "ha", None)
    raw = (getattr(assistant, "skill_settings", None) or {}).get("calendar")
    settings = raw if isinstance(raw, CalendarSettings) else parse_calendar_settings(raw)
    if not settings.calendars:
        return SkillResult(SkillStatus.FAILED, reason="No calendar is set up here")
    if ha is None:
        return SkillResult(SkillStatus.FAILED, reason="Home Assistant is not connected")
    when, scope = str(args.get("when") or "today"), str(args.get("scope") or "all")
    if when not in _PERIOD or scope not in ("all", "household"):
        return SkillResult(SkillStatus.FAILED, reason="I can read today, tomorrow or this week")
    listener: Listener = getattr(assistant, "listener", UNKNOWN_LISTENER)
    policy = getattr(assistant, "policy", None)

    family = "family calendar" if scope == "household" else "calendar"
    if scope == "household" and all(source.person for source in settings.calendars):
        return SkillResult(SkillStatus.FAILED, reason="No family calendar is set up here.")

    allowed: list[CalendarSource] = []
    kept_private: list[CalendarSource] = []  # the asker's own, not read out only because the room is shared
    withheld = ""
    for source in settings.calendars:
        if scope == "household" and source.person:
            continue
        own = bool(source.person) and source.person.casefold() == listener.person.casefold()
        facts = CalendarAccessFacts(
            listener.profile, listener.lowered, listener.guest, listener.perhaps_the_tv, listener.shared_room,
            listener.voice_sure, personal=bool(source.person), own=own, private=source.private,
        )
        if _may_hear(policy, facts):
            allowed.append(source)
        elif own and not listener.voice_sure:
            withheld = "I'm not sure enough of your voice to read your own calendar."
        elif own and source.private and listener.shared_room and _may_hear(policy, replace(facts, shared_room=False)):
            kept_private.append(source)
    refusal = SkillResult(SkillStatus.REFUSED, reason=withheld or f"I can't read a {family} to you on this turn.")
    if not allowed and not kept_private:
        return refusal

    now = now_in_zone(getattr(assistant, "timezone", None))
    first_day, after_day = _span(when, now.date())
    first = dt.datetime.combine(first_day, dt.time(), now.tzinfo)
    after = dt.datetime.combine(after_day, dt.time(), now.tzinfo)
    seconds_left = getattr(assistant, "seconds_left", None)
    events: set[_Event] = set()
    read, failed, why = 0, 0, ""
    def events_of(source: CalendarSource) -> tuple[list[_Event] | None, str]:
        if seconds_left is not None and seconds_left() < MIN_READ_SECONDS:
            return None, "Home Assistant took too long to answer"
        try:
            return _events(ha.calendar_events(source.entity_id, first.isoformat(), after.isoformat()), first, after, now.date()), ""
        except HaError as exc:
            return None, exc.reason
        except (KeyError, TypeError, ValueError):
            return None, "Home Assistant gave an answer I couldn't use"

    for source in allowed:
        found, reason = events_of(source)
        if found is None:
            failed, why = failed + 1, why or reason
        else:
            events.update(found)
            read += 1
    # Looked at and never said: it is only mentioned when there may be something on it.
    if any(events_of(source)[0] != [] for source in kept_private):
        withheld = "I don't read your private calendar in a shared room."
    if allowed and not read:
        return SkillResult(SkillStatus.FAILED, reason=f"I couldn't read the calendar: {why}.")
    if not allowed and withheld:
        return SkillResult(SkillStatus.REFUSED, reason=withheld)

    text = _said(sorted(events), now.date()) if events else f"I see nothing on the {family} {_PERIOD[when]}."
    if failed:
        text += " I couldn't read every calendar, so there may be more."
    if withheld:
        text += f" {withheld}"
    return SkillResult(SkillStatus.OK, value=text, private=True, outside="a calendar" if events else "")


def speak_calendar_result(result: SkillResult) -> str:
    return result.value if result.status is SkillStatus.OK and isinstance(result.value, str) else speak_tool_result(result)


def _run_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    """The decision model picks the skill. Where it may not be asked, picks nothing or does not answer, a sentence the
    reader accounts for to the last word is answered all the same, unless it may well mean something else."""
    if call.open_only or call.ctx.extra.get("model_follows"):
        return None
    if not call.ctx.extra.get("picked") and may_mean_something_else(call.text):
        return None
    args = parse_calendar_command(call.text)
    return None if args is None else Ready(args)


# It never asks anything; a form needs a field, and is what lets a sentence be read without the decision model.
CALENDAR_FORM = Form("calendar", (Field("when", FieldType.CHOICE, "Today, tomorrow or this week?", required=False),), False,
                     run_turn=_run_turn, reads_unpicked=True)


CALENDAR_SKILL = Skill(
    name="calendar",
    title="Calendar",
    description="Say what is on the household's and your own calendar today, tomorrow or this week. Reading only: it cannot add, change or delete anything.",
    examples=("what's on today", "what's on the calendar tomorrow", "do we have anything on this week"),
    read_args=parse_calendar_command,
    run=read_calendars,
    speak=speak_calendar_result,
    cap=Cap.LOCAL_ANSWER,
    parameters={
        "type": "object",
        "properties": {"when": {"type": "string", "enum": ["today", "tomorrow", "week"]},
                       "scope": {"type": "string", "enum": ["all", "household"]}},
        "required": ["when"],
        "additionalProperties": False,
    },
    egress=False,
    form=CALENDAR_FORM,
    allow_private=True,
    allow_guest=False,
    allow_child=True,
    may_be_private=True,
    retry_on_miss=False,
    direct_reply=True,
    limits=(PolicyLimit(lambda who: decide_calendar_access(CalendarAccessFacts(
        who.profile, False, who.guest, False, False, True, personal=False, own=False, private=False)).allowed),),
    llm=SkillLlm.NEVER, chat_tool=False,
    decision_model=True,
)

__all__ = [
    "CALENDAR_ACCESS_DECISION", "CALENDAR_ACCESS_FALLBACK", "CALENDAR_SKILL", "CalendarAccessFacts", "CalendarAccessOutcome",
    "CalendarSettings", "CalendarSource", "decide_calendar_access", "parse_calendar_command", "parse_calendar_settings",
    "may_mean_something_else", "read_calendars",
]
