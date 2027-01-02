"""Alarm and reminder skills with whole-sentence accounting and validated form-model fallback."""
from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from onmysayso_tools.alarm_pick import clock_of, due_of, join_or, pick, say_entry, skipped_days
from onmysayso_tools.alarm_time import (
    DOUBLE_HOUR_RE, MIDNIGHT, ParsedWhen, day_of, days_named, late_hour, say_when, say_which_day, said_once, settle, shift_recur, format_clock, next_occurrence, normalize_time_text, parse_when, resolve_local_dt, resolve_tz, resolve_when,
)
from onmysayso_tools.form import (
    Ask, ChoiceQuestion, Executed, Field, FieldType, Form, FormKey,
    FormStore, FormTurnCall, FormTurnOutcome, HandOn, MultiChoiceClient, OpenForm,
)
from onmysayso_tools.skill_spec import Asker, PolicyLimit, Skill, SkillLlm, SkillResult, SkillStatus, speak_tool_result
from onmysayso_tools.spoken_words import ASKED_AFTER_RE, HELD_BACK_RE, TAKEN_BACK_RE, WAIT_ONLY_RE, set_aside_waits
from onmysayso_voice.speakerid.access import Cap

REMIND_OTHERS_DECISION, ALARM_STOP_DECISION, DEFAULT_SNOOZE_MIN = "remind_others", "alarm_stop", 9
QUIET_S, MAX_QUIETED = 300, 2  # what perhaps came from the television only puts an alarm off, and not for ever
VISITOR_S = 86400.0  # what a guest or an unknown voice sets is kept until it has rung, and no longer than this
_POLITE_Q_RE = re.compile(r"^(?:(?:please|hey|hi|ok|okay|olly)[ ,]+)*(?:can|could|would|will)\s+you\b", re.I)
_LEAD_RE = re.compile(r"^(?:(?:please|hey|hi|ok|okay|olly|can\s+you|could\s+you|would\s+you|will\s+you|i\s+(?:want|need)\s+you\s+to|remember\s+to|(?:make|be)\s+sure\s+to|just)[ ,]+)+", re.I)
_TAIL_RE = re.compile(r"(?:[ ,]+(?:please|for\s+me|thanks|thank\s+you|(?<!\bfrom\s)right\s+now|(?<!\bfrom\s)now))*[.!?]?\s*$", re.I)
_SECURITY_RE = re.compile(r"\b(?:arm|disarm|security|house|home|burglar|intruder|smoke|fire|car|panic|co2?|carbon|medical|silent)\s+(?:the\s+|my\s+|our\s+)?alarms?\b|\balarms?\s+(?:system|panel|code|pin|siren|sensor|zone|mode|battery|triggered|went\s+off|status)\b", re.I)
_TIMER_RE, _ALARM_RE = re.compile(r"\b(?:timers?|countdowns?)\b", re.I), re.compile(r"\balarms?\b", re.I)
_WAKE_RE, _REMIND_RE = re.compile(r"\b(?:(?:wake|alert)\s+(?:me|us)(?:\s+up)?|set\s+(?:a\s+)?wake\s+up|wake\s+up\s+(?:call|alert)|set\s+an?\s+alert)\b", re.I), re.compile(r"\bremind(?:er|ers)?\b", re.I)
_WAKE_LEAD_RE = re.compile(r"^(?:i\s+(?:need|want|wanna|would\s+like)\s+(?:to\s+)?|i'?d\s+like\s+to\s+)?(?:wake|get)\s+(?:(?:me|us)\s+)?up\b", re.I)
_LEAD_NEG_RE, _COND_RE = re.compile(r"^(?:don'?t|do\s+not|didn'?t|never|no|not)\b", re.I), re.compile(r"\b(?:if|unless|instead|except|until|but)\b", re.I)
_QUESTION_RE = re.compile(r"^(?:what|what'?s|which|who|where|why|how|at\s+what\s+time|is\s+(?:there|my|the|it|an)|are\s+there|did\s+(?:i|you)|do\s+(?:i\s+(?:currently\s+)?have|we\s+have)|can\s+i\s+see|(?:to\s+)?confirm|verify|check(?:out)?)\b", re.I)
_LIST_START_RE = re.compile(r"^(?:(?:what|what'?s|which|at\s+what\s+time|list|show|read|review|provide\s+me|check(?:out)?|(?:to\s+)?confirm|verify|let\s+me\s+(?:see|know)|i\s+(?:want|need)\s+to\s+see|tell\s+me(?:\s+(?:about|all|what|when|if))?|any\s+alarms?|are\s+my|do\s+i\s+(?:currently\s+)?have|have\s+i(?:\s+(?:got|set))?|are\s+there(?:\s+any)?|is\s+there(?:\s+(?:an|any))?|is\s+(?:my|the)\s+(?:[a-z]+\s+){0,2}alarms?|did\s+(?:i|you)(?:\s+set)?|how\s+many|when\s+(?:is|does|will)|if\s+there)\b|(?:my\s+|the\s+)?next\s+alarm$)", re.I)
_SAFE_LIST_COND_RE, _MUTATE_WORD_RE = re.compile(r"^(?:check|tell\s+me|see|would\s+you\s+(?:please\s+)?check(?:\s+to\s+see)?|if\s+there)\b.*\b(?:alarms?|reminders?)\b", re.I), re.compile(r"\b(?:add|create|make|cancel|delete|remove|clear|change|move)\b", re.I)
_CANCEL_VERB_RE = re.compile(r"^(?:(?:i\s+(?:want|need)\s+to|help\s+me)\s+)?(?:cancel|delete|remove|clear|unset|disable|get\s+rid\s+of|scratch|drop|skip|turn\s+off|forget|dismiss)\b", re.I)
_SET_ALARM_LEAD_RE = re.compile(r"^(?:(?:i\s+(?:want|need)(?:\s+to)?\s+(?:set|add|have|schedule|make)|set(?:\s+up)?|add|create|schedule|make|put|turn\s+on)\s+)(?:me\s+|us\s+)?(?:an?\s+|the\s+|my\s+|our\s+)?(?:new\s+|wake\s+up\s+)*alarms?\b", re.I)
_ALARM_STOP_RE = re.compile(r"^(?:stop|dismiss|silence|turn\s+off)\s+(?:the|my|this|that)\s+alarm$", re.I)
_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|forty[\s-]+five|an?|half\s+an?|a\s+couple\s+of|a\s+few)"
_SNOOZE_RE = re.compile(rf"^(?:snooze(?:\s+(?:it|the\s+alarm|my\s+alarm|alarm))?(?:\s+(?:for\s+)?(?:another\s+)?(?P<n>{_COUNT})(?:\s+(?:more\s+)?(?P<u>min(?:ute)?s?|hours?))?)?|(?:give\s+me\s+|just\s+)?(?:another\s+)?(?P<n2>{_COUNT})\s+(?:more\s+)?(?P<u2>min(?:ute)?s?|hours?)(?P<more>\s+(?:more|longer))?)$", re.I)
# Said while it rings. "Thanks" or "good morning" is none of these.
_ENDS_IT_RE = re.compile(
    r"^(?:(?:hey|ok|okay|all\s+right|alright|please|just|now|no|yes|yeah)[ ,]+)*"
    r"(?:(?:stop[ ,]*)+(?:it|that|this|now|ringing|beeping|the\s+noise|(?:the\s+|my\s+|that\s+)?alarms?)?|(?:be\s+)?quiet|silence|shush|shut\s+up|(?:that'?s\s+)?enough|mute|pause|off"
    r"|(?:dismiss|cancel|end|kill)(?:\s+(?:it|that|(?:the|my|that|this)\s+alarm))?|alarm\s+(?:off|stop)|(?:turn|shut|switch)\s+(?:off|(?:it|that|(?:the|my|that)\s+alarm)\s+off)"
    r"|(?:turn|shut|switch)\s+off\s+(?:it|that|(?:the|my|that)\s+alarm)|i(?:'?m|\s+am)\s+(?:awake|up)(?:\s+(?:already|now))?)(?:[ ,]+(?:now|already|thanks))*$", re.I)
_CHANGE = r"(?:change|move|reschedule|push|postpone|update|shift)"
# "Don't skip tomorrow", "ring tomorrow after all": a day that was left out comes back.
_BACK_RE = re.compile(
    r"^(?:(?:don'?t|do\s+not|never)\s+(?:skip|cancel|leave\s+out)\s+(?P<a>.+)|(?:un-?skip|undo\s+skipping|stop\s+skipping|bring\s+back|put\s+back)\s+(?P<b>.+)"
    r"|(?:(?:do|please)\s+)?(?:ring|wake\s+(?:me|us)(?:\s+up)?|remind\s+(?:me|us))\s+(?P<c>.*?)\s*(?:after\s+all|anyway))$", re.I)
_CHANGE_RE = {
    "alarms": re.compile(rf"^{_CHANGE}\s+(?:(?:my|the)\s+)?(?P<pre>.*?)\balarms?\b(?P<mid>.*)$", re.I),
    "reminders": re.compile(rf"^{_CHANGE}\s+(?:(?:my|the)\s+)?(?P<pre>.*?)\breminders?\b(?P<mid>.*)$", re.I),
}
_REMIND_TARGET_RE = re.compile(r"^remind\s+(?P<who>me|us|[A-Za-z][A-Za-z'-]{0,24})\b\s*(?P<rest>.*)$", re.I)
_REMIND_PREFIX_RE = re.compile(r"^(?P<when>.+?)\s+remind\s+(?P<who>me|us|[A-Za-z][A-Za-z'-]{0,24})\b\s*(?P<rest>.*)$", re.I)
_REMIND_TAIL_RE = re.compile(r"^(?P<rest>.+?)\s+(?:please\s+)?remind\s+(?P<who>me|us)$", re.I)
_SET_REM_NOUN_RE = re.compile(r"^(?:(?:i\s+(?:want|need|would\s+like)(?:\s+to)?(?:\s+(?:set(?:\s+up)?|add(?:\s+to)?|create|schedule|make|put|have))?|i'?d\s+like(?:\s+to)?(?:\s+(?:set(?:\s+up)?|add(?:\s+to)?|create|schedule|make|put|have))?|set(?:\s+up)?|add(?:\s+to)?|create|schedule|make|put|give\s+me)\s+)?(?:me\s+)?(?:an?\s+|the\s+|my\s+|our\s+)?(?P<pre>(?:[a-z'-]+\s+){0,2})reminders?\b\s*(?P<rest>.*)$", re.I)
# "Everybody", "the kids", "my sister", "Kael and Rina": nobody the scheduler can keep a reminder for.
_NOT_ONE_PERSON_RE = re.compile(r"^(?:(?:everybody|everyone|all|both|people|somebody|someone|anyone|them|the|my|our|his|her|their|your)\b|(?:me|us)\s+(?:all|both|and)\b|(?!(?:me|us)\b)[\w'-]+(?:\s*,\s*[\w'-]+)?\s+and\b)", re.I)
_REM_FOR_RE = re.compile(r"^for\s+(?P<who>[A-Za-z][A-Za-z'-]{0,24})\b(?P<rest>.*\bto\s.+)$", re.I)
_REM_FOR_ALL_RE = re.compile(r"^for\s+(?:everybody|everyone|us\s+all|all\s+of\s+us|the\s+(?:kids|children|family|(?:whole\s+)?house))\b", re.I)
_AMPM_RE = re.compile(r"^(?:(?:in\s+the|at)\s+)?(?P<p>morning|afternoon|evening|night|am|pm)|(?P<n>noon|midday|midnight)$", re.I)
_CAL_PHRASE_RE = re.compile(r"\b(?:on|in)\s+(?:my|the)\s+calendar\b", re.I)
_WORDS_MIN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}
_ALARM_FILLER = frozenset("another um uh around about a an the my our me us i i'd would like for at on in of to by up new set add make create schedule put place ring fix turn wake get alert send alarm alarms clock call need want wanna should there is it off go going be am pm oclock all every each and please existing scheduled active current wake-up wakeup".split())
_CANCEL_FILLER = frozenset("s one next first last a an the my our me us i all any every each for at on in of to by from alarm alarms reminder reminders cancel delete remove clear unset disable stop turn off get rid scratch drop forget dismiss set scheduled existing active current pending that which have is are want need wake up".split())
_LEFTOVER_BAD_RE = re.compile(r"\b(?:am|pm|oclock|morning|afternoon|evening|night|tonight|noon|midnight|tomorrow|today|every|each|daily|weekday|weekdays|weekend|weekends|monday|tuesday|wednesday|thursday|friday|saturday|sunday|before|after|until|between|when|if|unless|except|instead|once|twice|calendar|half|quarter)\b|\d{1,2}:\d{2}", re.I)
_N = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|half|an?|couple|few|several|last|next|this|first|every|each)"
# Left in the words of a reminder, any of these means that a part of the time was not understood.
_TIME_LEFT_RE = re.compile(
    rf"\b{_N}\s+(?:of\s+)?(?:an?\s+)?(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|fortnights?|months?|years?)\b|\b\d{{1,2}}(?:st|nd|rd|th)\b|\b\d{{1,2}}:\d{{2}}\b|\b\d{{1,2}}\s*(?:am|pm)\b"
    r"|\b(?:third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)\b"
    r"|\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b|\b(?:january|february|april|june|july|august|september|october|november|december)\b|\b(?:in|of|by|until|since)\s+(?:march|may)\b"
    r"|\b(?:tonight|today|tomorrow|yesterday|morning|afternoon|evening|night|noon|midday|midnight|oclock|am|pm)s?\b|\b(?:daily|weekly|monthly|yearly|every|weekdays?|weekends?|fortnightly|twice)\b"
    r"|\b(?:earlier|later|actually|instead|rather|no\s+wait|i\s+mean|make\s+(?:it|that))\b|\b(?:half|quarter)\s+(?:past|to|of|after)\b", re.I)
_CUT_START_RE = re.compile(r"^(?:or|and|no|nope|not(?!\s+to\b)|wait|sorry|but|except|plus|until|till|from|past|before|after|ish|than|rather)\b", re.I)
_CUT_END_RE = re.compile(r"\b(?:or|and|no|not|wait|sorry|but|from|before|after|until|till|to|past|between|than|the|a|an|last|next|every|each|one|two|three|four|five|six|seven|eight|nine|ten|\d+)$", re.I)
_ANSWER_WORDS = frozenset("a actually just an and at be by do for go i in is it it's its let's like make me no of oh ok okay on please ring say set so sure that that's the then to um uh us wake up yes yeah alarm reminder time i'd i'll".split())
_NO_RE = re.compile(r"^(?:never\s*mind|forget\s+(?:it|about\s+it)|no(?:\s+thanks|\s+thank\s+you)?|nothing|cancel(?:\s+(?:it|that))?|don'?t(?:\s+bother)?|leave\s+it|neither|none(?:\s+of\s+them)?|stop)$", re.I)
_ALARM_FIELDS = (Field("action", FieldType.CHOICE, "Set, list, cancel, snooze, or stop an alarm?", required=True), Field("ampm", FieldType.CHOICE, "AM or PM?", required=False))
_REM_FIELDS = (Field("action", FieldType.CHOICE, "Set, list, cancel, or change a reminder?", required=True), Field("ampm", FieldType.CHOICE, "AM or PM?", required=False))
_QUESTIONS = {
    "alarm": {"action": ChoiceQuestion("Choose the alarm action requested by the speaker.", {"set": "Create a new scheduled clock or wake-up alarm.", "list": "Query, count, confirm, or read existing alarms.", "cancel": "Remove an existing scheduled alarm.", "snooze": "Delay a ringing alarm.", "stop": "Silence a ringing alarm."})},
    "reminder": {"action": ChoiceQuestion("Choose the reminder action requested by the speaker.", {"set": "Create a new reminder.", "list": "Query or read existing reminders.", "cancel": "Remove an existing reminder.", "change": "Reschedule an existing reminder."})},
}


@dataclass(frozen=True)
class RemindOthersFacts:
    profile: str; lowered: bool; guest: bool; child: bool; private_turn: bool; perhaps_the_tv: bool  # noqa: E702


@dataclass(frozen=True)
class RemindOthersOutcome:
    allowed: bool


REMIND_OTHERS_FALLBACK = RemindOthersOutcome(allowed=False)


@dataclass(frozen=True)
class AlarmStopFacts:
    """Somebody in the room says "stop" or "snooze" while an alarm rings."""

    profile: str; own: bool; perhaps_the_tv: bool; woke: bool; snooze: bool; quieted: int  # noqa: E702


@dataclass(frozen=True)
class AlarmStopOutcome:
    action: str  # "end": as asked; "quiet": it rings again in five minutes; "ignore"


ALARM_STOP_FALLBACK = AlarmStopOutcome(action="quiet")


def decide_alarm_stop(f: AlarmStopFacts) -> AlarmStopOutcome:
    """Built-in policy: anybody in the room ends it, as with an alarm clock. What may be the television, without a wake word, only
    puts it off, and at most twice."""
    return AlarmStopOutcome("quiet" if f.perhaps_the_tv and not f.woke and f.quieted < MAX_QUIETED else "end")


def decide_remind_others(f: RemindOthersFacts) -> RemindOthersOutcome:
    """Built-in policy: only unlowered, non-private, non-TV adults may set reminders for others."""
    return RemindOthersOutcome(allowed=f.profile == "adult" and not (f.lowered or f.guest or f.child or f.private_turn or f.perhaps_the_tv))


def _prep(text: str) -> tuple[str, bool]:
    raw = said_once(normalize_time_text(text))
    cleaned = _TAIL_RE.sub("", _LEAD_RE.sub("", raw)).strip(" ,.!?")
    return cleaned, (raw.endswith("?") and not _POLITE_Q_RE.match(raw)) or bool(_QUESTION_RE.match(cleaned))


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


# Left at the end of a task once its time is taken out. Not "on" or "in": "put the heating on", "hand the form in".
_DANGLING = r"\s+(?:at|for|by|of|to|about|that|every|each|this|next|from)$"


def _clean_task(raw: str) -> tuple[str, str]:
    """Return ``(connector, label)`` preserving word order; ``connector`` is ``not to``, ``to``, or ````."""
    s = re.sub(_DANGLING, "", " ".join(raw.split()).strip(" ,.;:"), flags=re.I).strip(" ,.;:")
    conn, body = (("not to" if m.group(1).lower().startswith("not") else ("to" if m.group(1).lower() == "to" else "")), m.group(2).strip(" ,.;:")) if (m := re.match(r"^(not\s+to|to|about|that|of|for|on)\s+(.+)$", s, re.I)) else ("", s)
    body = re.sub(r"^(?:at|on|in|for|by|of|to|about|that)\s+", "", body, flags=re.I).strip(" ,.;:")
    return conn, re.sub(_DANGLING, "", body, flags=re.I).strip(" ,.;:")


_LABEL_LEAD = re.compile(r"^(?:and\s+(?:name|call|title)\s+it|named|called|titled|notification)\s+", re.I)


def _tidy_label(label: str) -> str:
    """What the reminder is for, without the words that only belong to asking for it."""
    out = _LABEL_LEAD.sub("", re.sub(r"\s+please$", "", label.strip(), flags=re.I))
    return "" if out.lower() in {"new", "for", "to", "please", "notification", "it"} else out


def _fmt_rem(label: str, when: str, who: str = "", conn: str = "to") -> str:
    if not label:
        return f"Reminder{who} {when}."
    spoken = re.sub(r"\bmy\b", "your", label, flags=re.I)
    if conn == "not to" or spoken.lower().startswith("not to "):
        return f"Reminder{who} {spoken if spoken.lower().startswith('not to ') else 'not to ' + spoken} {when}."
    return f"Reminder{who} to {spoken} {when}." if conn == "to" else f"Reminder{who}: {spoken} {when}."


def _parse_ampm(text: str) -> str | None:
    if not (m := _AMPM_RE.fullmatch(_prep(text)[0])):
        return None
    return m.group("n").lower() if m.group("n") else ("am" if m.group("p").lower() in ("am", "morning") else "pm")


def _hm_from_reply(h: int, m: int, rep: str) -> tuple[int, int]:
    morning = rep in ("am", "midnight")
    return (0 if h == 12 else h, m) if morning else (12 if h == 12 else h + 12, m)


def _ask(q: str, form_name: str, field: str, values: dict[str, Any], store: FormStore, key: FormKey) -> FormTurnOutcome:
    store.put(key, f := OpenForm(form_name=form_name, values=values, asked_field=field))
    return Ask(question=q, form=f)


def _asked_to_wait(kind: str, call: FormTurnCall) -> FormTurnOutcome | None:
    """ "Hold on" to our question: it stays open, its time starts again, and nothing is done."""
    open_f = call.store.peek(call.ctx.key)
    if open_f is None or open_f.form_name != kind or not WAIT_ONLY_RE.match(call.text):
        return None
    return Ask(question="Okay.", form=call.store.put(call.ctx.key, open_f))


def _day_values(pw: ParsedWhen) -> dict[str, Any]:
    return {"date": pw.target_date.isoformat() if pw.target_date else "", "recur": pw.recur}


def _ask_ampm(kind: str, pw: ParsedWhen, call: FormTurnCall, extra: dict[str, Any]) -> FormTurnOutcome:
    assert pw.hour is not None and pw.minute is not None
    shown = f"{pw.hour}:{pw.minute:02d}" if pw.minute else str(pw.hour)
    q = f"Did you mean {shown} AM or {shown} PM?" if pw.hour != 12 else (f"Did you mean {shown} in the afternoon or at night?" if pw.minute else "Did you mean noon or midnight?")
    return _ask(q, kind, "ampm", {**extra, "hour": pw.hour, "minute": pw.minute, **_day_values(pw)}, call.store, call.ctx.key)


def _ask_half(kind: str, pw: ParsedWhen, call: FormTurnCall, extra: dict[str, Any]) -> FormTurnOutcome:
    assert pw.hour is not None
    return _ask(f"Do you mean {pw.hour - 1 or 12}:30 or {pw.hour}:30?", kind, "time", {**extra, **_day_values(pw)}, call.store, call.ctx.key)


def _guard_pw(pw: ParsedWhen) -> FormTurnOutcome | None:
    if pw.kind == "past_date":
        return Executed(spoken="That time today has already passed." if pw.reason == "past_time_today" else "That date is in the past.", changed=False, failed=True)
    if pw.kind == "bad_date":
        return Executed(spoken=f"{pw.reason} I haven't set anything.", changed=False, failed=True)
    return HandOn(pw.reason) if pw.kind in ("relative_to_event", "unsupported") else (HandOn("extra_constraint") if pw.extra_time else None)


def _model_action(kind: str, text: str, client: MultiChoiceClient | None) -> str | None:
    ans = client.choose_many(_QUESTIONS[kind], {"utterance": text[:300]}) if client is not None else None
    val = ans.get("action") if isinstance(ans, Mapping) else None
    return val if isinstance(val, str) and val in _QUESTIONS[kind]["action"].options else None


def _env(call: FormTurnCall) -> tuple[float, str | None, dict[str, str], bool]:
    ex = call.ctx.extra
    return (float(ex["now_epoch"]) if isinstance(ex.get("now_epoch"), (int, float)) else time.time(),
            str(ex["tz_name"]) if isinstance(ex.get("tz_name"), str) and ex["tz_name"] else None,
            {str(k).lower(): str(v) for k, v in ex["known_people"].items()} if isinstance(ex.get("known_people"), Mapping) else {},
            bool(ex.get("can_remind_others", False)))


NOTHING, WHICH, HALF, NO_ANSWER = "nothing", "which:", "half", "no answer"  # what an action found: nothing to do, more than one (their ids), or either half of the day
_WHICH_WORDS = frozenset("a about alarm alarms an at for from i it it's its mean meant my of on one ones please reminder reminders that the to um uh".split())
_WHICH_LEAD = r"(?:the|my|that|please|i\s+meant?|it'?s|cancel|move|um|uh)\s+"


def _done(res: SkillResult, ok_msg: str | None = None) -> FormTurnOutcome:
    """What was done. ``ok_msg``: said instead of the action's own words, but only when it did something."""
    if res.status is not SkillStatus.OK or res.reason == NOTHING:
        return Executed(spoken=speak_tool_result(res), changed=False, failed=res.status is not SkillStatus.OK)
    return Executed(spoken=speak_tool_result(res) if ok_msg is None else f"{ok_msg}{' ' + res.reason if res.reason else ''}", changed=True)


def _run_list(call: FormTurnCall) -> FormTurnOutcome:
    res = call.dispatch({"action": "list"})
    return Executed(spoken=speak_tool_result(res), changed=False, failed=res.status is not SkillStatus.OK)


def _do_to(kind: str, call: FormTurnCall, args: dict[str, Any]) -> FormTurnOutcome:
    """Cancel or move; when more than one fits, the question which is kept open."""
    res = call.dispatch(args)
    if res.reason == NO_ANSWER:
        return HandOn("no_answer")
    if res.status is SkillStatus.OK and res.reason == HALF:
        h, m = (int(x) for x in str(args["to_wall"]).split(":"))
        return _ask(str(res.value), kind, "half", {"args": args, "hour": h, "minute": m}, call.store, call.ctx.key)
    if res.status is SkillStatus.OK and res.reason.startswith(WHICH):
        return _ask(str(res.value), kind, "which", {"args": args, "said": str(res.value), "ids": [int(x) for x in res.reason.removeprefix(WHICH).split(",")]}, call.store, call.ctx.key)
    return _done(res)


def _finish_set(kind: str, call: FormTurnCall, pw: ParsedWhen, now: float, tz: str | None, *, label: str = "", target: str = "", people: Mapping[str, str] = {}, conn: str = "to") -> FormTurnOutcome:
    if pw.kind == "clock" and pw.hour is not None and pw.minute is not None:
        hour, minute, day = settle(pw.hour, pw.minute, pw.target_date, pw.recur)
        pw = replace(pw, hour=hour, minute=minute, target_date=day)
    due, when, _ = resolve_when(pw, now_epoch=now, tz_name=tz)
    d = dt.datetime.fromtimestamp(due, resolve_tz(tz))
    wt = f"{pw.hour:02d}:{pw.minute:02d}" if pw.kind == "clock" else f"{d.hour:02d}:{d.minute:02d}"
    label = _tidy_label(label)
    if kind == "alarms":
        return _done(call.dispatch({"action": "set", "due_epoch": due, "wall_time": wt, "recur": pw.recur, **({"label": label} if label else {})}), f"Alarm for {when.removeprefix('at ')}.")
    return _done(call.dispatch({"action": "set", "due_epoch": due, "wall_time": wt, "recur": pw.recur, "label": label, "target_owner": target}),
                 _fmt_rem(label, when, f" for {people.get(target, target)}" if target else "", conn))


def _only_a_time(pw: ParsedWhen) -> bool:
    return not pw.extra_time and pw.kind in ("clock", "relative", "ambiguous_ampm", "unclear_half") and all(w in _ANSWER_WORDS for w in _words(pw.rest))


def _resume_open(kind: str, call: FormTurnCall, text: str, now: float, tz: str | None, people: Mapping[str, str]) -> FormTurnOutcome | None:
    """The answer to our question, or None: then the question is over, and the sentence is about something else."""
    open_f = call.store.get(call.ctx.key)
    if open_f is None or open_f.form_name != kind:
        return None
    v = open_f.values
    call.store.clear(call.ctx.key)
    if _NO_RE.match(text):
        return Executed(spoken="Okay, I left it as it was." if open_f.asked_field == "which" else f"Okay, I haven't set {'an alarm' if kind == 'alarms' else 'a reminder'}.", changed=False)
    if open_f.asked_field == "which":
        return _resume_which(kind, call, text, v, now, tz)
    if open_f.asked_field == "day":
        return _resume_day(kind, call, text, v, now, tz, people)
    if open_f.asked_field == "half" and (rep := _parse_ampm(re.sub(r"^(?:the|in\s+the)\s+|\s+one$", "", text, flags=re.I))):
        h, m = _hm_from_reply(int(v["hour"]), int(v["minute"]), rep)
        return _do_to(kind, call, {**v["args"], "to_wall": f"{h:02d}:{m:02d}", "to_either": False})
    if open_f.asked_field not in ("ampm", "time") or _QUESTION_RE.match(text):
        return None
    td, rec = dt.date.fromisoformat(v["date"]) if v.get("date") else None, str(v.get("recur") or "")
    kept = {"label": str(v.get("label") or ""), "target_owner": str(v.get("target_owner") or ""), "conn": str(v.get("conn") or "to")}
    rest: dict[str, Any] = {"label": kept["label"], "target": kept["target_owner"], "people": people, "conn": kept["conn"]}
    rep = _parse_ampm(re.sub(r"^(?:the|in\s+the)\s+|\s+one$", "", text, flags=re.I)) if open_f.asked_field == "ampm" else None
    if rep:
        h, m = _hm_from_reply(int(v["hour"]), int(v["minute"]), rep)
        if (late := late_hour(int(v["hour"]), "night" if "night" in text.lower() else rep)) is not None:
            h = late
        return _finish_set(kind, call, ParsedWhen("clock", h, m, target_date=td, recur=rec), now, tz, **rest)
    known: dict[str, Any] = {"now_epoch": now, "tz_name": tz, "wake_hint": kind == "alarms", "allow_period_default": kind == "reminders", "day": td, "on_other_days": bool(rec)}
    pw = parse_when(text, **known)
    if pw.kind in ("missing", "ambiguous_ampm") and pw.hour is None and re.fullmatch(r"(?:um\s+|uh\s+)?[\w\s]{1,24}", text):  # "seven", without "at"
        pw = parse_when(f"at {text}", **known)
    if pw.kind in ("past_date", "bad_date"):
        return _guard_pw(pw)
    if not _only_a_time(pw):
        return None
    pw = replace(pw, target_date=pw.target_date or td, recur=pw.recur or rec)
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm(kind, pw, call, dict(kept))
    if pw.kind == "unclear_half":
        return _ask_half(kind, pw, call, dict(kept))
    return _finish_set(kind, call, pw, now, tz, **rest)


_TEENS: dict[str, int] = {w: n for n, w in enumerate("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), 10)}


def clock_hour(said: str) -> int:
    return int(said) if said.isdigit() else _TEENS[said.lower()]


def _double_hour(kind: str, call: FormTurnCall, text: str) -> tuple[FormTurnOutcome | None, str]:
    """ "At ten ten" is ten o'clock said twice or ten past ten: asked, and then the sentence is read again with the answer in it.
    Returns what to say, or the sentence to go on with."""
    open_f = call.store.get(call.ctx.key)
    mine = open_f if open_f is not None and open_f.form_name == kind else None
    if mine is not None and mine.asked_field == "double":
        call.store.clear(call.ctx.key)
        said, waiting = str(mine.values["said"]), mine.values.get("open")
        m = DOUBLE_HOUR_RE.search(said)
        numbers = re.findall(r"\d+|\b(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b", text, re.I)
        known = all(w in _ANSWER_WORDS or w in ("first", "second", "one", "past", "oclock", "just", "am", "pm") or w in numbers for w in _words(text))
        if m is None or not known or not (numbers or re.search(r"\b(?:first|second)\b", text, re.I)):
            return None, text
        hour = clock_hour(m.group("h"))
        both = len(numbers) > 1 or "second" in text.lower().split()
        if waiting is not None:
            call.store.put(call.ctx.key, OpenForm(form_name=kind, values=waiting["values"], asked_field=waiting["field"]))
        ap = a.group(0) if (a := re.search(r"\b(?:am|pm)\b", text, re.I)) and not re.search(r"\b(?:am|pm)\b", said, re.I) else ""
        return None, f"{said[: m.start()]}{hour}{f':{hour:02d}' if both else ''} {ap}{said[m.end():]}".replace("  ", " ")
    if (m := DOUBLE_HOUR_RE.search(text)) is None or (call.open_only and mine is None):
        return None, text
    if (begins := re.search(r"\b(?:to|about|that)\s+[a-z]", text[: m.start()], re.I)) and not re.search(r"\b(?:at|by)\s+$", text[begins.start(): m.start()], re.I):
        return None, text  # "to buy ten ten cent stamps"
    hour = clock_hour(m.group("h"))
    waits = {"field": mine.asked_field, "values": dict(mine.values)} if mine is not None else None
    return _ask(f"Do you mean {hour} or {hour}:{hour:02d}?", kind, "double", {"said": text, "open": waits}, call.store, call.ctx.key), text


def _resume_day(kind: str, call: FormTurnCall, text: str, v: Mapping[str, Any], now: float, tz: str | None, people: Mapping[str, str]) -> FormTurnOutcome | None:
    """ "What day is that?" - "the 24th", "today", or the day with another time."""
    if _QUESTION_RE.match(text):
        return None
    pw = parse_when(text, now_epoch=now, tz_name=tz)
    if pw.target_date is None and pw.kind not in ("past_date", "bad_date"):
        pw = parse_when(f"on {text}", now_epoch=now, tz_name=tz)
    if pw.kind in ("past_date", "bad_date"):
        return _guard_pw(pw)
    if pw.target_date is None or pw.recur or pw.extra_time or any(w not in _ANSWER_WORDS for w in _words(pw.rest)):
        return None
    kept = {"label": str(v.get("label") or ""), "target_owner": str(v.get("target_owner") or ""), "conn": str(v.get("conn") or "to")}
    if pw.hour is None:
        if v.get("hour") is None:
            return _ask("What time?", kind, "time", {**kept, **_day_values(pw)}, call.store, call.ctx.key)
        pw = replace(pw, kind="ambiguous_ampm" if v.get("unsure") else "clock", hour=int(v["hour"]), minute=int(v["minute"]), rest="", pieces=())
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm(kind, pw, call, dict(kept))
    if pw.kind != "clock" or pw.target_date is None or pw.hour is None or pw.minute is None:
        return None
    if resolve_local_dt(pw.target_date, pw.hour, pw.minute, resolve_tz(tz))[0].timestamp() <= now:
        return Executed(spoken="That time today has already passed.", changed=False, failed=True)
    return _finish_set(kind, call, replace(pw, weekday=None), now, tz, label=kept["label"], target=kept["target_owner"], people=people, conn=kept["conn"])


def _resume_which(kind: str, call: FormTurnCall, text: str, v: Mapping[str, Any], now: float, tz: str | None) -> FormTurnOutcome | None:
    args, ids = {**v["args"], "ids": list(v["ids"])}, list(v["ids"])
    if _QUESTION_RE.match(text):
        return None
    if re.fullmatch(r"(?:both|all)(?:\s+(?:of\s+)?(?:them|those|it))?", text, re.I):
        return _do_to(kind, call, {**args, "all": True}) if args["action"] == "cancel" else None
    if (nth := re.fullmatch(rf"(?:{_WHICH_LEAD})*(first|second|third|fourth|last)(?:\s+(?:one|alarm|reminder))?", text, re.I)) is not None:
        at = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}[nth.group(1).lower()]
        return _do_to(kind, call, {k: x for k, x in {**args, "ids": [ids[at]]}.items() if k in ("action", "ids") or k.startswith("to_") or k in ("date", "weekday")}) if at < len(ids) else None
    text = re.sub(rf"^(?:{_WHICH_LEAD})+", "", text, flags=re.I)
    text = re.sub(r"^ones?\s+(?:(?:about|to|for|with|that\s+says)\s+)?", "", text, flags=re.I)
    more = _conditions(kind, f"the {re.sub(r'^(?:the|my)\s+', '', text, flags=re.I)}", now, tz) or (_conditions(kind, f"at {text}", now, tz) if len(text.split()) <= 4 else None)
    # Only what was asked can be answered: its time, its day or its words, and nothing beside them.
    asked = set(_words(str(v.get("said") or "")))
    rest = parse_when(text if re.search(r"\b(?:at|on)\b", text, re.I) else f"at {text}", now_epoch=now, tz_name=tz).rest
    if not more or "all" in more or not set(_words(rest)) <= asked | _WHICH_WORDS:
        return None
    keep = {k: x for k, x in args.items() if k != "all" and not (k in ("wall_time", "either_half", "order") and "wall_time" in more)}
    out = _do_to(kind, call, {**keep, **more, "answer": True})
    return None if isinstance(out, HandOn) else out


def _conditions(kind: str, text: str, now: float, tz: str | None) -> dict[str, Any] | None:
    """Which ones are meant, every word accounted for; None: not clear."""
    text = re.sub(r"\b(alarm|reminder)'?s\s+(?=(?:for|of|on|at)\b)", r"\1s ", text, flags=re.I)
    pw = parse_when(text, now_epoch=now, tz_name=tz)
    if pw.kind in ("past_date", "bad_date", "relative", "relative_to_event", "unsupported", "unclear_half") or pw.extra_time:
        return None
    out: dict[str, Any] = {}
    if pw.hour is not None and pw.minute is not None:
        hour, minute = pw.hour, pw.minute
        if pw.hour >= MIDNIGHT and pw.target_date is not None:
            hour, minute, day = settle(hour, minute, pw.target_date, "")
            pw = replace(pw, target_date=day, weekday=pw.weekday if day == pw.target_date or pw.weekday is None else (pw.weekday + 1) % 7)
        out["wall_time"] = f"{hour:02d}:{minute:02d}"
        if pw.kind == "ambiguous_ampm" or (7 <= hour <= 11 and not pw.period and not re.search(r"\bam\b", normalize_time_text(text), re.I)):
            out["either_half"] = True
    if pw.recur:
        out["recur"] = pw.recur
    elif pw.weekday is not None:
        out["weekday"] = pw.weekday
    elif pw.target_date is not None:
        out["date"] = pw.target_date.isoformat()
    if pw.kind == "missing" and pw.period:
        out["period"] = pw.period
    if order := re.search(r"\b(?:the|my)\s+(next|first|last)\b", text, re.I):
        out["order"] = "last" if order.group(1).lower() == "last" else "first"
    if re.search(r"\b(?:all|any|every|both|alarms|reminders)\b", text, re.I) and "order" not in out:
        out["all"] = True
    left = [w for w in _words(pw.rest) if w not in _CANCEL_FILLER]
    if left and kind == "alarms":
        return None
    if left:
        _, label = _clean_task(re.sub(r"\b(?:my|the|all|any|every|reminders?|next|first|last)\b", " ", pw.rest, flags=re.I))
        if not label or _TIME_LEFT_RE.search(label) or _CUT_START_RE.match(label):
            return None
        out["label"] = label
    return out if (out or re.search(r"\b(?:alarms?|reminders?)\b", text, re.I)) else None


def _run_back(kind: str, call: FormTurnCall, text: str, now: float, tz: str | None) -> FormTurnOutcome | None:
    """A skipped day is taken back. None: nobody asked for that, or nothing was skipped then."""
    if not (m := _BACK_RE.match(text)):
        return None
    said = (m.group("a") or m.group("b") or m.group("c") or "").strip()
    which = {} if said.lower() in ("", "it", "that", "that day") else _conditions(kind, f"the {kind.rstrip('s')} {said}", now, tz)
    if which is None or "all" in which:
        return None
    res = call.dispatch({"action": "unskip", **which})
    return _done(res) if res.reason != NOTHING else None


def _run_cancel(kind: str, call: FormTurnCall, text: str, now: float, tz: str | None) -> FormTurnOutcome:
    what = _conditions(kind, _CANCEL_VERB_RE.sub("", text).strip(), now, tz)
    return HandOn("unclear_cancel") if what is None else _do_to(kind, call, {"action": "cancel", **what})


def _run_change(kind: str, call: FormTurnCall, m: re.Match[str], now: float, tz: str | None) -> FormTurnOutcome:
    """ "Move <which> to <when>": the longest end of the sentence that is a time and nothing else is the new time."""
    mid = m.group("mid")
    for at in re.finditer(r"(?:^|\s)(?:to|for)\s+", mid):
        said = mid[at.end():].strip()
        for words in (said, f"at {said}"):
            pw = parse_when(words, now_epoch=now, tz_name=tz)
            if pw.kind in ("past_date", "bad_date") and not pw.pieces:
                return Executed(spoken="That time has already passed." if pw.kind == "past_date" else f"{pw.reason} I haven't changed anything.", changed=False, failed=True)
            if (pw.kind in ("clock", "ambiguous_ampm") or (pw.kind == "missing" and pw.target_date is not None)) and not pw.extra_time and not pw.pieces and not pw.rest.replace("at", "").strip():
                break
        else:
            continue
        which = _conditions(kind, f"the {m.group('pre')} {kind.rstrip('s')} {mid[: at.start()]}", now, tz)
        if which is None:
            return HandOn("unclear_change")
        args: dict[str, Any] = {"action": "change", **{k: x for k, x in which.items() if k != "all"}}
        if pw.hour is not None:
            args.update(to_wall=f"{pw.hour:02d}:{pw.minute:02d}", to_either=pw.kind == "ambiguous_ampm" or not (pw.period or re.search(r"\b(?:am|pm)\b|\b(?:1[3-9]|2\d|0\d):", words, re.I)))
        if pw.recur:
            args["to_recur"] = pw.recur
        elif pw.target_date is not None:
            args["to_date"] = pw.target_date.isoformat()
        return _do_to(kind, call, args)
    return HandOn("missing_time")


def _time_not_understood(pw: ParsedWhen, label: str) -> bool:
    return bool(pw.extra_time or _TIME_LEFT_RE.search(label) or any(_CUT_START_RE.match(p) or _CUT_END_RE.search(p) for p in pw.pieces))


# Between the time and "to ...", "about ..." or "that ..." nothing else may stand: "on my birthday" there is a day we do not know.
_JOIN_WORDS = frozenset("a again also an around at by exactly for from in just me my new now of on please punctually right sharp so the then uh um".split()) - {"from"}
_TASK_RE = re.compile(r"(?:^|[\s|])(?:not\s+to|to|about|that)\s+(?=[^\s|])", re.I)
_TASK_OF_RE = re.compile(r"^(?P<time>[\s|]*)of\s+(?=[^\s|])", re.I)  # "remind me of ..."; "the morning of the wedding" says a day


def _task_start(text: str, *, day_known: bool) -> re.Match[str] | None:
    m, of = _TASK_RE.search(text), _TASK_OF_RE.match(text)
    return of if of and (day_known or not (m and "|" in of.group("time"))) else m


_DAYLIKE_RE = re.compile(r"\b(?:\w*day|days|eve|holidays|anniversary|christmas|xmas|easter|halloween|thanksgiving|lent|advent|ramadan|passover|hanukkah|diwali|new\s+year'?s?|(?:the|this|next)\s+(?:year|month|week|season)|spring|summer|autumn|winter)$", re.I)
# At the end of the task "on", "at" and "in" say where, if one of these follows; a day has other words.
_PLACES = frozenset((
    "attic airport bag balcony bank basement basket bath bathroom bathtub bed bedroom bike bin bins board boiler bottle bowl box bus cabinet calendar car carpet cat cellar chair channel church clinic closet club computer cooker counter "
    "couch cupboard deck den desk dishwasher doctor dog door doorstep drawer driveway dryer email envelope fence field fireplace floor foot form freezer fridge front garage garden gate grass grill ground guitar gym hall hallway hook "
    "hospital house internet iron island jar kitchen lamp landing laptop laundry library light lights line list lock lounge machine mail market microwave neighbour neighbours nursery office online oven pan pantry park patio phone piano pillow "
    "plate playground pocket pool porch post pot radiator radio rack restaurant roof room school shed shelf shelves shop shower sink sofa stable stair stairs station stool store stove street studio study supermarket table tank tap terrace "
    "theatre time toilet top train tray trunk tub tv vase wall wardrobe washer washing water window windowsill work yard zoo zoom it them there here place back front total pieces order touch charge fire hold sale").split())
_PARTICLE_VERBS = frozenset("turn turned switch put try log check work carry keep move pass hang bring take fill hand plug let look call clock get send add sign tune wait bake lock start cash drop step focus agree".split())


def _not_a_place(task: str) -> bool:
    """The task ends in words that may be a day: "call Bea on her birthday", "call Bea, Mother's Day"."""
    end = re.sub(r"(?:[\s|,.]|\b(?:please|at|on|in|by|for|the|around)\b)*$", "", task, flags=re.I)
    if _DAYLIKE_RE.search(end):
        return True
    if (listed := end.rfind(",")) >= 0:
        last = end[listed + 1:].strip()
        return bool(last) and end.count(",") == 1 and len(last.split()) <= 3 and not re.search(r"\b(?:and|or)\b", last, re.I) and last not in _JOIN_WORDS
    m = re.match(r"^(?P<verb>.*)\b(?P<prep>on|at|in|during)\s+(?P<what>[^|]+)$", end, re.I)
    if not m:
        return False
    before, what = _words(m.group("verb")), _words(m.group("what"))
    if not what or len(what) > 6 or m.group("prep").lower() == "during":
        return bool(what)
    return not ((before and before[-1] in _PARTICLE_VERBS) or what[-1].rstrip("s") in _PLACES or what[-1] in _PLACES or what[-1].isdigit() or what[-1].endswith("'s") or any(w in _PLACES for w in what if len(what) > 2))


def _day_not_understood(pw: ParsedWhen) -> str | None:
    """The task, when words beside it may say a day that was not understood; None: there are none."""
    known = pw.target_date is not None or pw.weekday is not None or bool(pw.recur) or pw.kind == "relative"
    text = pw.marked
    bare = text.lstrip(" |")
    m = None if re.match(r"for\s+[^\s|]", bare, re.I) and "|" not in bare.rstrip(" |") else _task_start(text, day_known=known)
    head, task = (text[: m.start()], text[m.start():].strip(" |")) if m else ("", bare.rstrip(" |"))
    when_first = re.match(r"(?:on|at|in|during|over|some|each|starting|the\s+(?:following|other))\b", bare, re.I) is not None
    if m and "|" not in head and not when_first:  # "I need to call Bea" is all task
        m, head, task = None, "", bare.rstrip(" |")
    if pw.kind == "missing":
        return task if m and when_first and _DAYLIKE_RE.search(head.rstrip(" |")) else None
    if m and re.match(r"(?:i|i'm|i'll|we|you|he|she|they|it|there)\b", head.rpartition("|")[2].strip(), re.I):
        task, head = text[head.rindex("|") + 1:].strip(" |"), head[: head.rindex("|")]  # "Sunday I need to pay"
    if m and any(w not in _JOIN_WORDS for w in _words(head)):
        return task
    if not m and when_first:
        return ""
    return task if not known and task and _not_a_place(task) else None


def _ask_day(kind: str, pw: ParsedWhen, call: FormTurnCall, extra: dict[str, Any]) -> FormTurnOutcome:
    clock = {"hour": pw.hour, "minute": pw.minute, "unsure": pw.kind == "ambiguous_ampm"} if pw.hour is not None and pw.kind in ("clock", "ambiguous_ampm") else {}
    return _ask("What day is that?", kind, "day", {**extra, **clock}, call.store, call.ctx.key)


def _ask_when(call: FormTurnCall, rest: str, extra: dict[str, Any], put_back: Callable[[str], str]) -> FormTurnOutcome:
    """What it is for is clear, and when is not. If neither is, somebody else has to understand the sentence."""
    m = re.search(r"\b(?P<c>not\s+to|to)\s+(?P<what>[a-z].*)$", rest, re.I)
    conn, label = _clean_task(m.group(0)) if m else ("", "")
    if not label or _TIME_LEFT_RE.search(label) or _CUT_END_RE.search(label):
        return HandOn("unaccounted_words")
    return _ask("I'm not sure when. Please say just the day and the time.", "reminders", "time", {**extra, "label": put_back(label), "conn": conn}, call.store, call.ctx.key)


def _alarm_on_some_day(pw: ParsedWhen) -> bool:
    """All that is left is "on my birthday" or the like."""
    left = [p for p in pw.pieces if any(w not in _ALARM_FILLER for w in _words(p))]
    m = re.match(r"^(?P<before>.*?)\b(?:on|at|in|for|during|over)\s+(?P<what>[a-z' ]+)$", left[0], re.I) if len(left) == 1 else None
    return m is not None and all(w in _ALARM_FILLER for w in _words(m.group("before"))) and len(_words(m.group("what"))) <= 6 and not re.search(
        r"\b(?:or|and|no|not|if|to|usual|same|work|roast|kids|between|through|than|later|earlier)\b", m.group("what"), re.I)


def _alarm_rest_ok(rest: str, *, has_time: bool, has_alarm_noun: bool) -> tuple[bool, str]:
    if not [w for w in _words(rest) if w not in _ALARM_FILLER]:
        return True, ""
    if (has_time or has_alarm_noun) and not _TIME_LEFT_RE.search(rest) and (m := re.search(r"\b(?:to|labeled)\s+(.+)$", rest.strip(), re.I)) and all(w in _ALARM_FILLER for w in _words(rest[: m.start()])):
        _, lbl = _clean_task(m.group(1))
        if lbl and not _TIME_LEFT_RE.search(lbl) and not re.match(r"(?:\d|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", lbl):
            return True, lbl
    return False, ""


def _snooze_seconds(m: re.Match[str]) -> int:
    raw, unit = " ".join((m.group("n") or m.group("n2") or "").lower().replace("-", " ").split()), (m.group("u") or m.group("u2") or "minute").lower()
    n = float(raw) if raw.isdigit() else {"": DEFAULT_SNOOZE_MIN, "a": 1, "an": 1, "half a": 0.5, "half an": 0.5, "a couple of": 2, "a few": 5, "forty": 40, "forty five": 45}.get(raw, _WORDS_MIN.get(raw, 0))
    return round(n * (3600 if unit.startswith("hour") else 60))


def _say_for(seconds: int) -> str:
    h, m = divmod(max(1, seconds // 60), 60)
    return " and ".join(f"{n} {w}{'s' if n != 1 else ''}" for n, w in ((h, "hour"), (m, "minute")) if n)


def handle_ringing(assistant: Any, text: str) -> str | None:
    """What is said to an alarm that rings here, before any routing: it ends or puts off this ringing, never the alarm of every day.
    Also "what is it?" after "You have a reminder."."""
    sched = getattr(assistant, "timers", None)
    if sched is None or not hasattr(sched, "has_ringing"):
        return None
    low = _prep(text)[0].lower()
    if re.fullmatch(r"what(?:'?s|\s+is|\s+was)\s+(?:it|that|my\s+reminder|the\s+reminder)(?:\s+(?:about|for))?", low) and (told := sched.tell_unsaid()):
        return str(told)
    if not sched.has_ringing():
        return None
    snooze = _SNOOZE_RE.match(low)
    if not snooze and not _ENDS_IT_RE.match(low):
        return None
    secs = _snooze_seconds(snooze) if snooze else 0
    if snooze and not 0 < secs <= 6 * 3600:
        return None
    did = sched.end_ringing(secs)
    return {"ended": "Alarm stopped.", "snoozed": f"Alarm snoozed for {_say_for(secs)}.", "quiet": f"It will ring again in {_say_for(QUIET_S)}."}.get(did or "")


def _run_alarm_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    out = _alarm_turn(call)
    about_alarms = _ALARM_RE.search(call.text) or _WAKE_RE.search(call.text) or _WAKE_LEAD_RE.match(_prep(call.text)[0])
    return replace(out, mine=False) if isinstance(out, HandOn) and not about_alarms else out


def _alarm_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    now, tz, people, _ = _env(call)
    text, is_q = _prep(call.text)
    if not text or _SECURITY_RE.search(text) or (_TIMER_RE.search(text) and not _ALARM_RE.search(text)):
        return None if call.open_only else HandOn("not_alarm")
    if (waiting := _asked_to_wait("alarms", call)) is not None:
        return waiting
    open_f = call.store.peek(call.ctx.key)
    if (open_f is not None and open_f.form_name == "alarms") or _ALARM_RE.search(text) or _WAKE_RE.search(text) or _WAKE_LEAD_RE.match(text):
        asked, again = _double_hour("alarms", call, text)
        if asked is not None:
            return asked
        if again != text:  # the answer: go on with the whole sentence
            return _alarm_turn(replace(call, text=again, open_only=call.store.peek(call.ctx.key) is not None))
    if (resumed := _resume_open("alarms", call, text, now, tz, people)) is not None or call.open_only:
        return resumed
    if (back := _run_back("alarms", call, text, now, tz)) is not None:
        return back
    if _LEAD_NEG_RE.match(text):
        return HandOn("negated")
    has_alarm_noun = bool(_ALARM_RE.search(text))
    if has_alarm_noun and _LIST_START_RE.match(text) and (not _COND_RE.search(text) or (_SAFE_LIST_COND_RE.match(text) and not _MUTATE_WORD_RE.search(text))):
        return _run_list(call)
    if _COND_RE.search(text):
        return HandOn("conditional")
    low_snooze = text.lower().startswith("snooze")
    if not is_q and (m := _SNOOZE_RE.match(text)):
        if not has_alarm_noun and call.ctx.extra.get("just_rang") and not call.ctx.extra.get("alarm_ringing"):
            return HandOn("not_alarm")  # said to a timer that just rang
        if not low_snooze:  # "five more minutes" is only about an alarm while one rings
            return HandOn("not_alarm")
        secs = _snooze_seconds(m)
        return HandOn("invalid_snooze") if secs <= 0 else _done(call.dispatch({"action": "snooze", "seconds": secs}))
    if not is_q and _ALARM_STOP_RE.match(text) and not (call.ctx.extra.get("alarm_ringing") is False and _CANCEL_VERB_RE.match(text)):
        return _done(call.dispatch({"action": "stop"}))
    if not is_q and has_alarm_noun and (_CANCEL_VERB_RE.match(text) or re.match(r"^stop\s+.+\balarms?$", text, re.I)):
        return _run_cancel("alarms", call, re.sub(r"^stop\s+", "cancel ", text, flags=re.I), now, tz)
    if not is_q and (m := _CHANGE_RE["alarms"].match(text)):
        return _run_change("alarms", call, m, now, tz)
    wake_lead = bool(_WAKE_LEAD_RE.match(text))
    wake = bool(_WAKE_RE.search(text) or wake_lead)
    if not (has_alarm_noun or wake):
        picked = _model_action("alarm", text, call.decision_client)
        if picked == "list":
            return _run_list(call)
        if picked in ("stop", "snooze") and not is_q:
            res = call.dispatch({"action": picked, **({"seconds": DEFAULT_SNOOZE_MIN * 60} if picked == "snooze" else {})})
            return Executed(spoken=speak_tool_result(res), changed=res.status is SkillStatus.OK, failed=res.status is not SkillStatus.OK)
        if picked != "set" or is_q:
            return HandOn("not_alarm")
    if is_q:
        return HandOn("question")
    pw = parse_when(text, now_epoch=now, tz_name=tz, wake_hint=wake)
    if (blocked := _guard_pw(pw)) is not None:
        return blocked
    ok_rest, label = _alarm_rest_ok(pw.rest, has_time=pw.kind in ("clock", "relative", "ambiguous_ampm", "unclear_half"), has_alarm_noun=has_alarm_noun)
    if not ok_rest:
        picked = _model_action("alarm", text, call.decision_client)
        if picked == "list":
            return _run_list(call)
        if picked == "cancel":
            return _run_cancel("alarms", call, text, now, tz)
        if pw.target_date is None and not pw.recur and pw.kind in ("clock", "ambiguous_ampm") and _alarm_on_some_day(pw):
            return _ask_day("alarms", pw, call, {})
        return HandOn("unaccounted_words")
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm("alarms", pw, call, {"label": label})
    if pw.kind == "unclear_half":
        return _ask_half("alarms", pw, call, {"label": label})
    if pw.kind == "missing":
        return _ask("What time?", "alarms", "time", {"date": pw.target_date.isoformat() if pw.target_date else "", "recur": pw.recur, "label": label}, call.store, call.ctx.key) if ((has_alarm_noun and _SET_ALARM_LEAD_RE.match(text) or (wake and not wake_lead)) and not pw.period) else HandOn("missing_time")
    return _finish_set("alarms", call, pw, now, tz, label=label)


_WHEN_THEN_WHAT_RE = re.compile(r"^(?P<when>.+?)\s+(?P<conn>that|to|about)\s+(?P<msg>.+)$", re.I)


def _own_day(rest: str, now: float, tz: str | None) -> tuple[ParsedWhen, str, str] | None:
    """"Tonight that tomorrow is trash day": when to remind comes first, and the message has a day of its own, which stays in it."""
    if not (m := _WHEN_THEN_WHAT_RE.match(rest)):
        return None
    head = parse_when(m.group("when"), now_epoch=now, tz_name=tz, allow_period_default=True)
    msg = parse_when(m.group("msg"), now_epoch=now, tz_name=tz, allow_period_default=True)
    msg_day = msg.target_date is not None or msg.weekday is not None or bool(msg.recur)
    understood = head.kind in ("clock", "relative", "ambiguous_ampm") or (head.kind == "missing" and (head.target_date is not None or bool(head.recur)))
    if not understood or head.extra_time or " ".join(head.pieces).strip() or not msg_day:
        return None
    # "At five to call mom tomorrow" means tomorrow at five; "tonight to call mom tomorrow" does not.
    if m.group("conn").lower() == "to" and head.kind != "relative" and head.target_date is None and head.weekday is None and not head.recur:
        return None
    conn = m.group("conn").lower()
    return head, conn if conn == "to" else "about", m.group("msg").strip()


def _run_reminder_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    out = _reminder_turn(call)
    return replace(out, mine=False) if isinstance(out, HandOn) and not _REMIND_RE.search(call.text) else out


def _reminder_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    now, tz, people, can_others = _env(call)
    text, is_q = _prep(call.text)
    if not text or ((_ALARM_RE.search(text) or _TIMER_RE.search(text)) and not _REMIND_RE.search(text)):
        return None if call.open_only else HandOn("not_reminder")
    if (waiting := _asked_to_wait("reminders", call)) is not None:
        return waiting
    open_f = call.store.peek(call.ctx.key)
    if (open_f is not None and open_f.form_name == "reminders") or _REMIND_RE.search(text):
        asked, again = _double_hour("reminders", call, text)
        if asked is not None:
            return asked
        if again != text:  # the answer: go on with the whole sentence
            return _reminder_turn(replace(call, text=again, open_only=call.store.peek(call.ctx.key) is not None))
    if (resumed := _resume_open("reminders", call, text, now, tz, people)) is not None or call.open_only:
        return resumed
    if (asked_to := _REMIND_RE.search(text)) and (HELD_BACK_RE.search(text) or ASKED_AFTER_RE.search(text[asked_to.end():])):
        return HandOn("negated" if HELD_BACK_RE.search(text) else "question")  # neither done, nor kept as the reminder's words
    if _REMIND_RE.search(text) and (back := _run_back("reminders", call, text, now, tz)) is not None:
        return back
    if _LEAD_NEG_RE.match(text) or _COND_RE.search(text):
        return HandOn("negated" if _LEAD_NEG_RE.match(text) else "conditional")
    if TAKEN_BACK_RE.search(text):
        return HandOn("negated")
    if (_ALARM_RE.search(text) and _SET_ALARM_LEAD_RE.match(text) and not re.search(r"\breminders?\b", text, re.I)) or not _REMIND_RE.search(text) or re.search(r"\blists?\s+of\s+reminders?\b", text, re.I):
        return HandOn("not_reminder")
    if _LIST_START_RE.match(text) and not re.match(r"tell\s+me\s+something\b", text, re.I):
        return _run_list(call)
    if not is_q and _CANCEL_VERB_RE.match(text):
        return _run_cancel("reminders", call, text, now, tz)
    if not is_q and (m := _CHANGE_RE["reminders"].match(text)):
        return _run_change("reminders", call, m, now, tz)
    if is_q:
        return HandOn("question")
    target, text = "", re.sub(r"^set\s+(?:my|the)\s+calendar\s+to\s+", "", text, flags=re.I)
    if m_rem := _REMIND_TARGET_RE.match(text):
        who_raw, rest = m_rem.group("who").strip(), m_rem.group("rest")
    elif (m_pre := _REMIND_PREFIX_RE.match(text)) and parse_when(m_pre.group("when"), now_epoch=now, tz_name=tz, allow_period_default=True).kind in ("clock", "relative"):
        who_raw, rest = m_pre.group("who").strip(), f"{m_pre.group('when')} {m_pre.group('rest')}".strip()
    elif m_tail := _REMIND_TAIL_RE.match(text):
        who_raw, rest = m_tail.group("who").strip(), m_tail.group("rest")
    elif m_noun := _SET_REM_NOUN_RE.match(text):
        who_raw, rest, pre = "me", m_noun.group("rest"), m_noun.group("pre").strip()
        if pre and re.search(r"\b(?:to|for|about|of|that)\b", rest, re.I):
            return HandOn("unaccounted_words")
        rest = f"{pre} {rest}".strip() if pre else rest
        if _REM_FOR_ALL_RE.match(rest):
            who_raw, rest = "everybody", ""
        elif (m_for := _REM_FOR_RE.match(rest)) and m_for.group("who").lower() in people:
            who_raw, rest = m_for.group("who"), m_for.group("rest").strip()
    else:
        picked = _model_action("reminder", text, call.decision_client)
        return _run_list(call) if picked == "list" else HandOn("unaccounted_words" if picked == "set" else "not_reminder")
    if can_others and _NOT_ONE_PERSON_RE.match(f"{who_raw} {rest}".strip()):
        return Executed(spoken="I can only set a reminder for one person at a time, by name, so I haven't set one.", changed=False, failed=True)
    if who_raw.lower() not in ("me", "us"):
        if not can_others or (target := who_raw.lower()) not in people:
            return Executed(spoken="I can only set reminders for other people for an adult." if not can_others else f"I don't know who {who_raw} is.", changed=False, failed=True)
    rest = _CAL_PHRASE_RE.sub(" ", rest)
    rest, put_back = set_aside_waits(rest)
    if (own := _own_day(rest, now, tz)) is not None:
        pw, conn, label = own
        words = label
    else:
        pw = parse_when(rest, now_epoch=now, tz_name=tz, allow_period_default=True)
        words = " ".join(pw.pieces)
        conn, label = _clean_task(words)
    unread = label  # the checks of the time read the words with any "hold on" or "wait" of theirs set aside
    label = put_back(label)
    extra = {"label": label, "target_owner": target, "conn": conn}
    if own is None and (pw.extra_time or pw.kind not in ("past_date", "bad_date", "relative_to_event", "unsupported") and _time_not_understood(pw, unread)):  # with a day of its own the words are kept as said
        return _ask_when(call, words, extra, put_back)
    if own is None and pw.kind in ("clock", "ambiguous_ampm", "missing", "unclear_half", "relative") and (task := _day_not_understood(pw)) is not None:
        conn, label = _clean_task(" ".join(task.replace("|", " ").split()))
        if not label or pw.kind in ("unclear_half", "relative"):
            return HandOn("unaccounted_words")
        if pw.kind == "clock":  # "at nine" on a day we do not know yet is not the nine o'clock of this evening
            pw = parse_when(rest, now_epoch=now, tz_name=tz, allow_period_default=True, on_other_days=True)
        return _ask_day("reminders", pw, call, {**extra, "label": put_back(label), "conn": conn})
    if (blocked := _guard_pw(pw)) is not None:
        return blocked
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm("reminders", pw, call, extra)
    if pw.kind == "unclear_half":
        return _ask_half("reminders", pw, call, extra)
    if pw.kind == "missing" and (pw.target_date is not None or pw.recur):
        return _ask("What time?", "reminders", "time", {**extra, **_day_values(pw)}, call.store, call.ctx.key)
    return _finish_set("reminders", call, pw, now, tz, label=label, target=target, people=people, conn=conn) if pw.kind in ("clock", "relative") else HandOn("missing_time")


def _yours(label: object) -> str:
    return re.sub(r"\bmy\b", "your", str(label), flags=re.I)


def _names(r: Mapping[str, Any], kind: str, now: float, tz: str | None) -> str:
    """How one of several is called: by its time, and by its words when its person hears them."""
    when = say_entry(r, now=now, tz_name=tz)
    who = f" for {r['target_name']}" if r.get("target_name") else ""
    return when if kind == "alarm" else (f"{_yours(r['label'])}{who} at {when}" if r.get("label") else f"a reminder{who} at {when}")


def _again(due: float, now: float, tz: str | None, hour: int, minute: int) -> str:
    zone = resolve_tz(tz)
    day = say_which_day(day_of(dt.datetime.fromtimestamp(due, zone), hour), dt.datetime.fromtimestamp(now, zone).date(), hour, minute)
    return day if day in ("today", "tomorrow", "tonight") else f"in {day}" if day.startswith("the night") else f"on {day}"


def _none(kind: str, args: Mapping[str, Any], sched: Any, said: str) -> SkillResult:
    """Nothing to change: there is none, or this voice may not change it."""
    if args.get("answer"):
        return SkillResult(SkillStatus.OK, "", reason=NO_ANSWER)  # none of those that were asked about: it was no answer
    theirs = pick(sched.entries(kind), args if not args.get("label") else {**args, "label": ""}, now=sched.now(), tz_name=sched.tz_name)
    return SkillResult(SkillStatus.OK, "I'm not sure enough that it's you to change that." if sched.unsure() and theirs else said, reason=NOTHING)


def _cancel_action(kind: str, args: Mapping[str, Any], sched: Any) -> SkillResult:
    now, tz = sched.now(), sched.tz_name
    found = pick(sched.entries(kind, to_change=True), args, now=now, tz_name=tz)
    if not found:
        return _none(kind, args, sched, f"No matching {kind}s {'were set' if kind == 'alarm' else 'found'}.")
    if len(found) > 1 and not args.get("all"):
        return SkillResult(SkillStatus.OK, f"Which one: {join_or([_names(r, kind, now, tz) for r, _ in found])}?", reason=WHICH + ",".join(str(r["id"]) for r, _ in found))
    gone, said = [r for r, day in found if day is None], []
    sched.remove([int(r["id"]) for r in gone])
    if len(gone) == 1:
        name = say_entry(gone[0], now=now, tz_name=tz, snooze=False)
        said.append((f"Cancelled the alarm for {name}." if " the " in name else f"Cancelled the {name} alarm.") if kind == "alarm" else f"Cancelled reminder to {_yours(gone[0]['label'])}." if gone[0].get("label") else "Cancelled 1 reminder.")
    elif gone:
        said.append(f"Cancelled {len(gone)} {kind}s.")
    for r, day in found:
        if day is not None:
            due = sched.skip(int(r["id"]), day)
            today = dt.datetime.fromtimestamp(now, resolve_tz(tz)).date()
            h, m = clock_of(r, tz)
            which = "" if len(found) == 1 else f" of the {format_clock(h, m)} {kind}"
            said.append(f"I'll skip {say_which_day(day, today, h, m)}{which}; it {'rings' if kind == 'alarm' else 'comes'} again {_again(due, now, tz, h, m)}.")
    return SkillResult(SkillStatus.OK, " ".join(said))


def _merged(moved: str, kind: str) -> str:
    return f" You already had {'an alarm' if kind == 'alarm' else 'one'} then, so there is only one now." if moved == "merged" else ""


def _unskip_action(kind: str, args: Mapping[str, Any], sched: Any) -> SkillResult:
    now, tz = sched.now(), sched.tz_name
    back: list[str] = []
    for r in sched.entries(kind, to_change=True):
        zone = resolve_tz(str(r.get("tz") or "") or tz)
        today = dt.datetime.fromtimestamp(now, zone).date()
        h, m = clock_of(r, tz)
        ahead = [d for d in skipped_days(r) if resolve_local_dt(d, h, m, zone)[0].timestamp() > now]
        days = [d for by in (1, 2) for d in ahead if any(args.get("date") in (None, x.isoformat()) and args.get("weekday") in (None, x.weekday()) for x in days_named(d, h, m)[:by])]  # its own day first
        if not days or not pick([r], {k: v for k, v in args.items() if k not in ("date", "weekday")}, now=now, tz_name=tz):
            continue
        day = days[0]
        sched.unskip(int(r["id"]), day)
        back.append(say_when(h, m, day=day, today=today))
    return SkillResult(SkillStatus.OK, f"Okay, it {'rings' if kind == 'alarm' else 'comes'} at {' and at '.join(back)} again.") if back else SkillResult(SkillStatus.OK, "Nothing was skipped then.", reason=NOTHING)


def _change_action(kind: str, args: Mapping[str, Any], sched: Any) -> SkillResult:
    now, tz = sched.now(), sched.tz_name
    found = pick(sched.entries(kind, to_change=True), args, now=now, tz_name=tz)
    if not found:
        return _none(kind, args, sched, f"No matching {kind} found.")
    if len(found) > 1:
        return SkillResult(SkillStatus.OK, f"Which one do you want to move: {join_or([_names(r, kind, now, tz) for r, _ in found])}?", reason=WHICH + ",".join(str(r["id"]) for r, _ in found))
    row, day = found[0]
    zone, (old_h, old_m) = resolve_tz(str(row.get("tz") or "") or tz), clock_of(row, tz)
    h, m = (int(x) for x in str(args["to_wall"]).split(":")) if args.get("to_wall") else (old_h, old_m)
    to_date, recur, what = dt.date.fromisoformat(args["to_date"]) if args.get("to_date") else None, str(row.get("recur") or ""), "alarm" if kind == "alarm" else f"reminder to {_yours(row['label'])}" if row.get("label") else "reminder"
    old = day or day_of(due_of(row, tz), old_h)
    today, was = dt.datetime.fromtimestamp(now, zone).date(), old_h * 60 + old_m
    # Without a day it is the nearest such time, also over noon and midnight: (minutes away, day, hour).
    either = bool(args.get("to_either")) and 1 <= h <= 12
    near = sorted((abs(d * 1440 + x * 60 + m - was), -d, x) for d in (-1, 0, 1, 2) for x in ((h % 12, h % 12 + 12) if either else (h,)))
    if either and near[0][0] == near[1][0]:
        shown = f"{h}:{m:02d}" if m else str(h)
        return SkillResult(SkillStatus.OK, f"Do you mean {shown} AM or {shown} PM?" if h != 12 else f"Do you mean {shown + ' in the afternoon or at night' if m else 'noon or midnight'}?", reason=HALF)
    ahead = 0
    if (either or h >= MIDNIGHT) and to_date is None:
        if not recur:  # one that is over is not meant
            near = [n for n in near if resolve_local_dt(old - dt.timedelta(days=n[1]), n[2], m, zone)[0].timestamp() > now][: None if h >= MIDNIGHT else 1] or near
        ahead, h = -near[0][1], near[0][2]
    elif either:
        h = near[0][2]
    if (recur and day is None and to_date is None) or args.get("to_recur"):
        recur = str(args.get("to_recur") or recur)
        if ahead == 1 and h < 5 and (h, m) != (0, 0):
            ahead, h = 0, h + 24  # the night after the same day
        elif ahead == 1 and h == 0:
            ahead, h = 0, MIDNIGHT
        recur = recur if args.get("to_recur") else shift_recur(recur, ahead)
        h, m, _ = settle(h, m, None, recur)
        due, _ = next_occurrence(f"{h:02d}:{m:02d}", recur, tz, after_epoch=now)
        moved = sched.move(int(row["id"]), due, wall_time=f"{h:02d}:{m:02d}", recur=recur)
        return SkillResult(SkillStatus.OK, f"Moved {what} to {say_when(h, m, recur=recur)}.{_merged(moved, kind)}") if moved else SkillResult(SkillStatus.OK, f"Could not move that {kind}.", reason=NOTHING)
    h, m, new_day = settle(h, m, to_date or old + dt.timedelta(days=ahead), "")
    assert new_day is not None
    wall = f"{h:02d}:{m:02d}"
    due = resolve_local_dt(new_day, h, m, zone, after_epoch=now)[0].timestamp()
    if due <= now and to_date is None and day is None and not either:
        due = next_occurrence(wall, "", tz, after_epoch=now)[0]
    if due <= now:
        return SkillResult(SkillStatus.OK, "That time has already passed.", reason=NOTHING)
    when = say_when(h, m, day=day_of(dt.datetime.fromtimestamp(due, zone), h), today=today)
    if recur:  # only this once
        again = sched.skip(int(row["id"]), old)
        sched.copy_once(row, due, wall_time=wall)
        return SkillResult(SkillStatus.OK, f"Moved {what} to {when}, only this once; after that it {'rings' if kind == 'alarm' else 'comes'} as before {_again(again, now, tz, old_h, old_m)}.")
    moved = sched.move(int(row["id"]), due, wall_time=wall, recur="")
    return SkillResult(SkillStatus.OK, f"Moved {what} to {when}.{_merged(moved, kind)}") if moved else SkillResult(SkillStatus.OK, f"Could not move that {kind}.", reason=NOTHING)


def _run_alarm_action(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    sched, act = ctx.assistant.timers, str(args.get("action") or "")
    if act == "set":
        return _set_result(sched.set_alarm(float(args["due_epoch"]), wall_time=str(args.get("wall_time") or ""), recur=str(args.get("recur") or ""), label=str(args.get("label") or "")), "Alarm set.")
    if act == "list":
        rows = sched.list_alarms()
        return SkillResult(SkillStatus.OK, "You have no alarms set." if not rows else f"You have {len(rows)} alarm{'s' if len(rows) != 1 else ''}: " + ", ".join(say_entry(r, now=sched.now(), tz_name=sched.tz_name) for r in rows) + ".")
    if act == "cancel":
        return _cancel_action("alarm", args, sched)
    if act == "change":
        return _change_action("alarm", args, sched)
    if act == "unskip":
        return _unskip_action("alarm", args, sched)
    if act in ("snooze", "stop"):
        secs = int(args.get("seconds") or DEFAULT_SNOOZE_MIN * 60) if act == "snooze" else 0
        did = sched.end_ringing(secs)
        return SkillResult(SkillStatus.OK, {"ended": "Alarm stopped.", "snoozed": f"Alarm snoozed for {_say_for(secs)}.", "quiet": f"It will ring again in {_say_for(QUIET_S)}."}.get(did or "", "No alarm is ringing right now."), reason="" if did else NOTHING)
    return SkillResult(SkillStatus.FAILED, reason="unknown alarm action")


def _set_result(got: Any, said: str) -> SkillResult:
    """``got``: an id, what to say because nothing new was made, or why nothing was set, or what to add about how it is kept."""
    if isinstance(got, str):
        return SkillResult(SkillStatus.OK, got, reason=NOTHING)  # there is one like it
    if isinstance(got, tuple):
        return SkillResult(SkillStatus.OK, said, reason=str(got[1])) if got[0] else SkillResult(SkillStatus.REFUSED, reason=str(got[1]))
    return SkillResult(SkillStatus.OK, said)


def _run_reminder_action(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    sched, act = ctx.assistant.timers, str(args.get("action") or "")
    if act == "set":
        target = str(args.get("target_owner") or "")
        if target and not sched.can_remind_others():
            return SkillResult(SkillStatus.REFUSED, reason="I can only set reminders for other people for an adult.")
        return _set_result(sched.set_reminder(float(args["due_epoch"]), label=str(args.get("label") or ""), wall_time=str(args.get("wall_time") or ""), recur=str(args.get("recur") or ""), target_owner=target), "Reminder set.")
    if act == "list":
        parts, told = [_names(r, "reminder", sched.now(), sched.tz_name) for r in sched.list_reminders()], sched.tell_unsaid()
        said = "You have no reminders." if not parts else f"You have {len(parts)} reminder{'s' if len(parts) != 1 else ''}: " + ", ".join(parts) + "."
        return SkillResult(SkillStatus.OK, f"{told} {said}" if told else said)
    if act == "cancel":
        return _cancel_action("reminder", args, sched)
    if act == "change":
        return _change_action("reminder", args, sched)
    if act == "unskip":
        return _unskip_action("reminder", args, sched)
    return SkillResult(SkillStatus.FAILED, reason="unknown reminder action")


def _may_remind_others(who: Asker) -> bool:
    return decide_remind_others(RemindOthersFacts(
        profile=who.profile, lowered=False, guest=who.guest, child=who.child, private_turn=who.private_turn, perhaps_the_tv=False)).allowed


_FOR_ONCE = PolicyLimit(lambda who: who.stays, "once, within 24 hours")
ALARM_FORM = Form(name="alarms", fields=_ALARM_FIELDS, allow_chat_model=False, run_turn=_run_alarm_turn)
REMINDER_FORM = Form(name="reminders", fields=_REM_FIELDS, allow_chat_model=False, run_turn=_run_reminder_turn)
ALARM_SKILL = Skill(
    name="alarms", description="Set, list, cancel, snooze, or stop wake-up and clock alarms (not security alarms or countdown timers).",
    examples=("wake me at 6:30", "set an alarm for seven tomorrow", "every weekday at 7", "what alarms do I have", "cancel the 6:30 alarm", "snooze"),
    read_args=lambda _t: None, run=_run_alarm_action, speak=speak_tool_result, cap=Cap.TIMERS,
    changes=True, egress=False, allow_private=False, allow_guest=True, allow_child=True, form=ALARM_FORM, retry_on_miss=False,
    limits=(_FOR_ONCE,), llm=SkillLlm.SOMETIMES, decision_model=True,
)
REMINDER_SKILL = Skill(
    name="reminders", description="Set, list, cancel, or reschedule spoken reminders for yourself or another household member.",
    examples=("remind me to call the clinic on Friday at 9", "remind me tomorrow to call the dentist", "remind me in twenty minutes to check the oven", "every Tuesday evening put the bins out"),
    read_args=lambda _t: None, run=_run_reminder_action, speak=speak_tool_result, cap=Cap.TIMERS,
    changes=True, egress=False, allow_private=False, allow_guest=True, allow_child=True, form=REMINDER_FORM, retry_on_miss=False,
    limits=(PolicyLimit(_may_remind_others, "only for themselves"), _FOR_ONCE), llm=SkillLlm.SOMETIMES, decision_model=True,
)
