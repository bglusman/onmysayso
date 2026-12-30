"""Alarm and reminder skills with whole-sentence accounting and validated form-model fallback."""
from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from onmysayso_tools.alarm_time import ParsedWhen, format_clock, format_recur, normalize_time_text, parse_when, resolve_tz, resolve_when
from onmysayso_tools.form import (
    Ask, ChoiceQuestion, Executed, Field, FieldType, Form, FormKey,
    FormStore, FormTurnCall, FormTurnOutcome, HandOn, MultiChoiceClient, OpenForm,
)
from onmysayso_tools.skill_spec import Asker, PolicyLimit, Skill, SkillResult, SkillStatus, speak_tool_result
from onmysayso_voice.speakerid.access import Cap

REMIND_OTHERS_DECISION, DEFAULT_SNOOZE_MIN = "remind_others", 9
_POLITE_Q_RE = re.compile(r"^(?:(?:please|hey|hi|ok|okay|olly)[ ,]+)*(?:can|could|would|will)\s+you\b", re.I)
_LEAD_RE = re.compile(r"^(?:(?:please|hey|hi|ok|okay|olly|can\s+you|could\s+you|would\s+you|will\s+you|i\s+(?:want|need)\s+you\s+to|remember\s+to|(?:make|be)\s+sure\s+to|just)[ ,]+)+", re.I)
_TAIL_RE = re.compile(r"(?:[ ,]+(?:please|for\s+me|thanks|thank\s+you|(?<!\bfrom\s)right\s+now|(?<!\bfrom\s)now))*[.!?]?\s*$", re.I)
_SECURITY_RE = re.compile(r"\b(?:arm|disarm|security|house|home|burglar|intruder|smoke|fire|car|panic|co2?|carbon|medical|silent)\s+(?:the\s+|my\s+|our\s+)?alarms?\b|\balarms?\s+(?:system|panel|code|pin|siren|sensor|zone|mode|battery|triggered|went\s+off|status)\b", re.I)
_TIMER_RE, _ALARM_RE = re.compile(r"\b(?:timers?|countdowns?)\b", re.I), re.compile(r"\balarms?\b", re.I)
_WAKE_RE, _REMIND_RE = re.compile(r"\b(?:(?:wake|alert)\s+(?:me|us)(?:\s+up)?|set\s+(?:a\s+)?wake\s+up|wake\s+up\s+(?:call|alert)|set\s+an?\s+alert)\b", re.I), re.compile(r"\bremind(?:er|ers)?\b", re.I)
_WAKE_LEAD_RE = re.compile(r"^(?:i\s+(?:need|want|wanna|would\s+like)\s+(?:to\s+)?|i'?d\s+like\s+to\s+)?(?:wake|get)\s+(?:(?:me|us)\s+)?up\b", re.I)
_LEAD_NEG_RE, _COND_RE = re.compile(r"^(?:don'?t|do\s+not|didn'?t|never|no|not)\b", re.I), re.compile(r"\b(?:if|unless|instead|except|until)\b", re.I)
_QUESTION_RE = re.compile(r"^(?:what|what'?s|which|who|where|why|how|at\s+what\s+time|is\s+(?:there|my|the|it|an)|are\s+there|did\s+(?:i|you)|do\s+(?:i\s+(?:currently\s+)?have|we\s+have)|can\s+i\s+see|(?:to\s+)?confirm|verify|check(?:out)?)\b", re.I)
_LIST_START_RE = re.compile(r"^(?:(?:what|what'?s|which|at\s+what\s+time|list|show|read|review|provide\s+me|check(?:out)?|(?:to\s+)?confirm|verify|let\s+me\s+(?:see|know)|i\s+(?:want|need)\s+to\s+see|tell\s+me(?:\s+(?:about|all|what|when|if))?|any\s+alarms?|are\s+my|do\s+i\s+(?:currently\s+)?have|have\s+i(?:\s+(?:got|set))?|are\s+there(?:\s+any)?|is\s+there(?:\s+(?:an|any))?|is\s+(?:my|the)\s+(?:[a-z]+\s+){0,2}alarms?|did\s+(?:i|you)(?:\s+set)?|how\s+many|when\s+(?:is|does|will)|if\s+there)\b|(?:my\s+|the\s+)?next\s+alarm$)", re.I)
_SAFE_LIST_COND_RE, _MUTATE_WORD_RE = re.compile(r"^(?:check|tell\s+me|see|would\s+you\s+(?:please\s+)?check(?:\s+to\s+see)?|if\s+there)\b.*\b(?:alarms?|reminders?)\b", re.I), re.compile(r"\b(?:add|create|make|cancel|delete|remove|clear|change|move)\b", re.I)
_CANCEL_VERB_RE = re.compile(r"^(?:(?:i\s+(?:want|need)\s+to|help\s+me)\s+)?(?:cancel|delete|remove|clear|unset|disable|get\s+rid\s+of|scratch|drop|turn\s+off|forget|dismiss)\b", re.I)
_SET_ALARM_LEAD_RE = re.compile(r"^(?:(?:i\s+(?:want|need)(?:\s+to)?\s+(?:set|add|have|schedule|make)|set(?:\s+up)?|add|create|schedule|make|put|turn\s+on)\s+)(?:me\s+|us\s+)?(?:an?\s+|the\s+|my\s+|our\s+)?(?:new\s+|wake\s+up\s+)*alarms?\b", re.I)
_ALARM_STOP_RE = re.compile(r"^(?:stop|dismiss|silence|turn\s+off)\s+(?:the|my|this|that)\s+alarm$", re.I)
_SNOOZE_RE = re.compile(r"^snooze(?:\s+(?:it|the\s+alarm|my\s+alarm|alarm))?(?:\s+(?:for\s+)?(?P<n>\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)(?:\s+min(?:ute)?s?)?)?$", re.I)
_REM_CHANGE_RE = re.compile(r"^(?:change|move|reschedule|push|postpone|update)\s+(?:my|the)\s+(?:(?P<what>.+?)\s+)?reminder(?:\s+(?:to|about|for)\s+(?P<what2>.+?))?\s+(?:to|for)\s+(?P<when>.+)$", re.I)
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
_ALARM_FILLER = frozenset("a an the my our me us i i'd would like for at on in of to by up new set add make create schedule put place ring fix turn wake get alert send alarm alarms clock call need want wanna should there is it off go going be am pm oclock all every each and please existing scheduled active current wake-up wakeup".split())
_CANCEL_FILLER = frozenset("a an the my our me us i all any every each for at on in of to by from alarm alarms reminder reminders cancel delete remove clear unset disable stop turn off get rid scratch drop forget dismiss set scheduled existing active current pending that which have is are want need wake up".split())
_LEFTOVER_BAD_RE = re.compile(r"\b(?:am|pm|oclock|morning|afternoon|evening|night|tonight|noon|midnight|tomorrow|today|every|each|daily|weekday|weekdays|weekend|weekends|monday|tuesday|wednesday|thursday|friday|saturday|sunday|before|after|until|between|when|if|unless|except|instead|once|twice|calendar|half|quarter)\b|\d{1,2}:\d{2}", re.I)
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


def decide_remind_others(f: RemindOthersFacts) -> RemindOthersOutcome:
    """Built-in policy: only unlowered, non-private, non-TV adults may set reminders for others."""
    return RemindOthersOutcome(allowed=f.profile == "adult" and not (f.lowered or f.guest or f.child or f.private_turn or f.perhaps_the_tv))


def _prep(text: str) -> tuple[str, bool]:
    raw = normalize_time_text(text)
    cleaned = _TAIL_RE.sub("", _LEAD_RE.sub("", raw)).strip(" ,.!?")
    return cleaned, (raw.endswith("?") and not _POLITE_Q_RE.match(raw)) or bool(_QUESTION_RE.match(cleaned))


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def _clean_task(raw: str) -> tuple[str, str]:
    """Return ``(connector, label)`` preserving word order; ``connector`` is ``not to``, ``to``, or ````."""
    s = re.sub(r"\s+(?:at|on|in|for|by|of|to|about|that|every|each|this|next|from)$", "", " ".join(raw.split()).strip(" ,.;:"), flags=re.I).strip(" ,.;:")
    conn, body = (("not to" if m.group(1).lower().startswith("not") else ("to" if m.group(1).lower() == "to" else "")), m.group(2).strip(" ,.;:")) if (m := re.match(r"^(not\s+to|to|about|that|of|for|on)\s+(.+)$", s, re.I)) else ("", s)
    body = re.sub(r"^(?:at|on|in|for|by|of|to|about|that)\s+", "", body, flags=re.I).strip(" ,.;:")
    return conn, re.sub(r"\s+(?:at|on|in|for|by|of|to|about|that|every|each|this|next|from)$", "", body, flags=re.I).strip(" ,.;:")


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


def _hm_from_reply(h: int, m: int, rep: str) -> tuple[int, int] | None:
    return (12, 0) if rep == "noon" else ((0, 0) if rep == "midnight" else ((0 if h == 12 else h, m) if rep == "am" else (12 if h == 12 else h + 12, m)))


def _fmt_entry(r: Mapping[str, object], tz_name: str | None) -> str:
    due = dt.datetime.fromtimestamp(float(str(r["due_epoch"])), resolve_tz(str(r.get("tz") or "") or tz_name))
    return f"{format_clock(due.hour, due.minute)} {format_recur(str(r.get('recur') or '')) if r.get('recur') else due.strftime('%A')}"


def _ask(q: str, form_name: str, field: str, values: dict[str, Any], store: FormStore, key: FormKey) -> FormTurnOutcome:
    store.put(key, f := OpenForm(form_name=form_name, values=values, asked_field=field))
    return Ask(question=q, form=f)


def _ask_ampm(kind: str, pw: ParsedWhen, call: FormTurnCall, extra: dict[str, Any]) -> FormTurnOutcome:
    assert pw.hour is not None and pw.minute is not None
    shown = f"{pw.hour}:{pw.minute:02d}" if pw.minute else str(pw.hour)
    return _ask(f"Did you mean {shown} AM or {shown} PM?" if pw.hour != 12 else "Did you mean noon or midnight?", kind, "ampm",
                {**extra, "hour": pw.hour, "minute": pw.minute, "date": pw.target_date.isoformat() if pw.target_date else "", "recur": pw.recur}, call.store, call.ctx.key)


def _guard_pw(pw: ParsedWhen) -> FormTurnOutcome | None:
    if pw.kind == "past_date":
        return Executed(spoken="That time today has already passed." if pw.reason == "past_time_today" else "That date is in the past.", changed=False, failed=True)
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


def _done(res: SkillResult, ok_msg: str, *, changed: bool = True) -> FormTurnOutcome:
    return Executed(spoken=ok_msg if res.status is SkillStatus.OK else speak_tool_result(res), changed=changed and res.status is SkillStatus.OK, failed=res.status is not SkillStatus.OK)


def _run_list(call: FormTurnCall) -> FormTurnOutcome:
    res = call.dispatch({"action": "list"})
    return Executed(spoken=speak_tool_result(res), changed=False, failed=res.status is not SkillStatus.OK)


def _finish_set(kind: str, call: FormTurnCall, pw: ParsedWhen, now: float, tz: str | None, *, label: str = "", target: str = "", people: Mapping[str, str] = {}, conn: str = "to") -> FormTurnOutcome:
    due, when, _ = resolve_when(pw, now_epoch=now, tz_name=tz)
    d = dt.datetime.fromtimestamp(due, resolve_tz(tz))
    wt = f"{d.hour:02d}:{d.minute:02d}"
    label = _tidy_label(label)
    if kind == "alarms":
        return _done(call.dispatch({"action": "set", "due_epoch": due, "wall_time": wt, "recur": pw.recur, **({"label": label} if label else {})}), f"Alarm for {when}.")
    return _done(call.dispatch({"action": "set", "due_epoch": due, "wall_time": wt, "recur": pw.recur, "label": label, "target_owner": target}),
                 _fmt_rem(label, when, f" for {people.get(target, target)}" if target else "", conn))


def _resume_open(kind: str, call: FormTurnCall, text: str, now: float, tz: str | None, people: Mapping[str, str]) -> FormTurnOutcome | None:
    open_f = call.store.get(call.ctx.key)
    if open_f is None or open_f.form_name != kind:
        return None
    td = dt.date.fromisoformat(open_f.values["date"]) if open_f.values.get("date") else None
    rec, label, target, conn = str(open_f.values.get("recur") or ""), str(open_f.values.get("label") or ""), str(open_f.values.get("target_owner") or ""), str(open_f.values.get("conn") or "to")
    if open_f.asked_field == "ampm" and (rep := _parse_ampm(text)):
        call.store.clear(call.ctx.key)
        hm = _hm_from_reply(int(open_f.values["hour"]), int(open_f.values["minute"]), rep)
        return HandOn("invalid_time") if hm is None else _finish_set(kind, call, ParsedWhen("clock", hm[0], hm[1], target_date=td, recur=rec), now, tz, label=label, target=target, people=people, conn=conn)
    if open_f.asked_field == "time":
        pw = parse_when(text, now_epoch=now, tz_name=tz, wake_hint=(kind == "alarms"), allow_period_default=(kind == "reminders"))
        if pw.kind == "ambiguous_ampm":
            return _ask_ampm(kind, pw, call, {"label": label, "target_owner": target, "conn": conn})
        if pw.kind in ("clock", "relative") and not pw.extra_time:
            call.store.clear(call.ctx.key)
            return _finish_set(kind, call, ParsedWhen(pw.kind, pw.hour, pw.minute, pw.seconds, pw.target_date or td, pw.weekday, pw.recur or rec), now, tz, label=label, target=target, people=people, conn=conn)
    return None


def _cancel_filters(pw: ParsedWhen, text: str) -> dict[str, Any] | None:
    if pw.kind in ("past_date", "relative_to_event", "unsupported", "ambiguous_ampm") or pw.extra_time or any(w not in _CANCEL_FILLER for w in _words(pw.rest)):
        return None
    filt: dict[str, Any] = {"wall_time": f"{pw.hour:02d}:{pw.minute:02d}"} if (pw.kind in ("clock", "relative") and pw.hour is not None and pw.minute is not None) else {}
    if pw.recur:
        filt["recur"] = pw.recur
    elif pw.weekday is not None:
        filt["weekday"] = pw.weekday
    elif pw.target_date is not None:
        filt["date"] = pw.target_date.isoformat()
    if pw.kind == "missing" and pw.period:
        filt["period"] = pw.period
    return filt if (filt or re.search(r"\b(?:all|any|every)\b|\b(?:my|the)\s+(?:alarms?|reminders?)$", text, re.I)) else None


def _alarm_rest_ok(rest: str, *, has_time: bool, has_alarm_noun: bool) -> tuple[bool, str]:
    if not [w for w in _words(rest) if w not in _ALARM_FILLER]:
        return True, ""
    if (has_time or has_alarm_noun) and not _LEFTOVER_BAD_RE.search(rest) and (m := re.search(r"\b(?:to|labeled)\s+(.+)$", rest.strip(), re.I)) and all(w in _ALARM_FILLER for w in _words(rest[: m.start()])):
        _, lbl = _clean_task(m.group(1))
        if lbl and not _LEFTOVER_BAD_RE.search(lbl):
            return True, lbl
    return False, ""


def handle_ringing(assistant: Any, text: str) -> str | None:
    """Handle bare stop/snooze for an actively ringing alarm before routing."""
    sched = getattr(assistant, "timers", None)
    if sched is None or not hasattr(sched, "has_ringing") or not sched.has_ringing():
        return None
    low = _prep(text)[0].lower()
    if low in ("stop", "stop it", "stop that", "stop ringing", "dismiss", "silence", "quiet", "be quiet", "turn it off", "turn that off",
               "stop the alarm", "stop my alarm", "turn off the alarm", "turn off my alarm", "turn the alarm off"):
        return "Alarm stopped." if sched.stop_alarm() is not None else None
    if m := _SNOOZE_RE.match(low):
        mins = int(m.group("n")) if m.group("n") and m.group("n").isdigit() else _WORDS_MIN.get((m.group("n") or "").lower(), DEFAULT_SNOOZE_MIN)
        return f"Alarm snoozed for {mins} minute{'s' if mins != 1 else ''}." if (mins > 0 and sched.snooze_alarm(mins * 60) is not None) else None
    return None


def _run_alarm_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    out = _alarm_turn(call)
    about_alarms = _ALARM_RE.search(call.text) or _WAKE_RE.search(call.text) or _WAKE_LEAD_RE.match(_prep(call.text)[0])
    return replace(out, mine=False) if isinstance(out, HandOn) and not about_alarms else out


def _alarm_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    now, tz, people, _ = _env(call)
    text, is_q = _prep(call.text)
    if not text or _SECURITY_RE.search(text) or (_TIMER_RE.search(text) and not _ALARM_RE.search(text)):
        return None if call.open_only else HandOn("not_alarm")
    if (resumed := _resume_open("alarms", call, text, now, tz, people)) is not None or call.open_only:
        return resumed
    if _LEAD_NEG_RE.match(text):
        return HandOn("negated")
    has_alarm_noun = bool(_ALARM_RE.search(text))
    if has_alarm_noun and _LIST_START_RE.match(text) and (not _COND_RE.search(text) or (_SAFE_LIST_COND_RE.match(text) and not _MUTATE_WORD_RE.search(text))):
        return _run_list(call)
    if _COND_RE.search(text):
        return HandOn("conditional")
    if not is_q and (m := _SNOOZE_RE.match(text)):
        if not has_alarm_noun and call.ctx.extra.get("just_rang") and not call.ctx.extra.get("alarm_ringing"):
            return HandOn("not_alarm")  # said to a timer that just rang
        mins = int(m.group("n")) if m.group("n") and m.group("n").isdigit() else _WORDS_MIN.get((m.group("n") or "").lower(), DEFAULT_SNOOZE_MIN)
        return HandOn("invalid_snooze") if mins <= 0 else _done(res := call.dispatch({"action": "snooze", "seconds": mins * 60}), speak_tool_result(res))
    if not is_q and _ALARM_STOP_RE.match(text):
        return _done(res := call.dispatch({"action": "stop"}), speak_tool_result(res))
    if not is_q and has_alarm_noun and (_CANCEL_VERB_RE.match(text) or re.match(r"^stop\s+.+\balarms?$", text, re.I)):
        pw = parse_when(text, now_epoch=now, tz_name=tz)
        return HandOn("ambiguous_cancel") if pw.kind == "ambiguous_ampm" else (HandOn("unclear_cancel") if (filt := _cancel_filters(pw, text)) is None else _done(res := call.dispatch({"action": "cancel", **filt}), speak_tool_result(res)))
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
    ok_rest, label = _alarm_rest_ok(pw.rest, has_time=pw.kind in ("clock", "relative", "ambiguous_ampm"), has_alarm_noun=has_alarm_noun)
    if not ok_rest:
        picked = _model_action("alarm", text, call.decision_client)
        if picked == "list":
            return _run_list(call)
        if picked == "cancel" and (filt := _cancel_filters(pw, text)) is not None:
            return _done(res := call.dispatch({"action": "cancel", **filt}), speak_tool_result(res))
        return HandOn("unaccounted_words")
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm("alarms", pw, call, {"label": label})
    if pw.kind == "missing":
        return _ask("What time?", "alarms", "time", {"date": pw.target_date.isoformat() if pw.target_date else "", "recur": pw.recur, "label": label}, call.store, call.ctx.key) if ((has_alarm_noun and _SET_ALARM_LEAD_RE.match(text) or (wake and not wake_lead)) and not pw.period) else HandOn("missing_time")
    return _finish_set("alarms", call, pw, now, tz, label=label)


def _run_reminder_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    out = _reminder_turn(call)
    return replace(out, mine=False) if isinstance(out, HandOn) and not _REMIND_RE.search(call.text) else out


def _reminder_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    now, tz, people, can_others = _env(call)
    text, is_q = _prep(call.text)
    if not text or ((_ALARM_RE.search(text) or _TIMER_RE.search(text)) and not _REMIND_RE.search(text)):
        return None if call.open_only else HandOn("not_reminder")
    if (resumed := _resume_open("reminders", call, text, now, tz, people)) is not None or call.open_only:
        return resumed
    if _LEAD_NEG_RE.match(text) or _COND_RE.search(text):
        return HandOn("negated" if _LEAD_NEG_RE.match(text) else "conditional")
    if (_ALARM_RE.search(text) and _SET_ALARM_LEAD_RE.match(text) and not re.search(r"\breminders?\b", text, re.I)) or not _REMIND_RE.search(text) or re.search(r"\blists?\s+of\s+reminders?\b", text, re.I):
        return HandOn("not_reminder")
    if _LIST_START_RE.match(text):
        return _run_list(call)
    if not is_q and _CANCEL_VERB_RE.match(text):
        pw = parse_when(text, now_epoch=now, tz_name=tz)
        if re.search(r"\ball\b", text, re.I) and (filt := _cancel_filters(pw, text)) is not None:
            return _done(res := call.dispatch({"action": "cancel", **filt}), speak_tool_result(res))
        _, lbl = _clean_task(re.sub(r"\b(?:my|the|reminder|reminders)\b", " ", pw.rest if pw.kind != "missing" else _CANCEL_VERB_RE.sub("", text).strip(), flags=re.I))
        return HandOn("unclear_cancel") if (not lbl or _LEFTOVER_BAD_RE.search(lbl) or pw.kind in ("past_date", "relative_to_event", "unsupported", "ambiguous_ampm") or pw.extra_time) else _done(res := call.dispatch({"action": "cancel", "label": lbl}), speak_tool_result(res))
    if not is_q and (m := _REM_CHANGE_RE.match(text)):
        _, what = _clean_task(m.group("what") or m.group("what2") or "")
        pw = parse_when(m.group("when"), now_epoch=now, tz_name=tz, allow_period_default=True)
        if (blocked := _guard_pw(pw)) is not None:
            return blocked
        if pw.kind not in ("clock", "relative") or _words(pw.rest):
            return HandOn("missing_time")
        due, when, _ = resolve_when(pw, now_epoch=now, tz_name=tz)
        d = dt.datetime.fromtimestamp(due, resolve_tz(tz))
        return _done(call.dispatch({"action": "change", "label": what, "due_epoch": due, "wall_time": f"{d.hour:02d}:{d.minute:02d}", "recur": pw.recur or None}), f"Moved reminder to {what} to {when}." if what else f"Moved reminder to {when}.")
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
    pw = parse_when(_CAL_PHRASE_RE.sub(" ", rest), now_epoch=now, tz_name=tz, allow_period_default=True)
    if (blocked := _guard_pw(pw)) is not None:
        return blocked
    conn, label = _clean_task(pw.rest)
    if _LEFTOVER_BAD_RE.search(label):
        return HandOn("unaccounted_words")
    extra = {"label": label, "target_owner": target, "conn": conn}
    if pw.kind == "ambiguous_ampm":
        return _ask_ampm("reminders", pw, call, extra)
    if pw.kind == "missing" and (pw.target_date is not None or pw.recur):
        return _ask("What time?", "reminders", "time", {**extra, "date": pw.target_date.isoformat() if pw.target_date else "", "recur": pw.recur}, call.store, call.ctx.key)
    return _finish_set("reminders", call, pw, now, tz, label=label, target=target, people=people, conn=conn) if pw.kind in ("clock", "relative") else HandOn("missing_time")


def _run_alarm_action(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    sched, act = ctx.assistant.timers, str(args.get("action") or "")
    if act == "set":
        sched.set_alarm(float(args["due_epoch"]), wall_time=str(args.get("wall_time") or ""), recur=str(args.get("recur") or ""), label=str(args.get("label") or ""))
        return SkillResult(SkillStatus.OK, "Alarm set.")
    if act == "list":
        rows = sched.list_alarms()
        return SkillResult(SkillStatus.OK, "You have no alarms set." if not rows else f"You have {len(rows)} alarm{'s' if len(rows) != 1 else ''}: " + ", ".join(_fmt_entry(r, sched.tz_name) for r in rows) + ".")
    if act == "cancel":
        removed = sched.cancel_alarms(wall_time=str(args["wall_time"]) if args.get("wall_time") else None, target_date=str(args["date"]) if args.get("date") else None,
                                      weekday=int(args["weekday"]) if args.get("weekday") is not None else None, recur=str(args["recur"]) if args.get("recur") else None, period=str(args["period"]) if args.get("period") else None)
        return SkillResult(SkillStatus.OK, "No matching alarms were set." if not removed else (f"Cancelled the {_fmt_entry(removed[0], sched.tz_name)} alarm." if len(removed) == 1 else f"Cancelled {len(removed)} alarms."))
    if act == "snooze":
        secs = int(args.get("seconds") or DEFAULT_SNOOZE_MIN * 60)
        return SkillResult(SkillStatus.OK, "No alarm is ringing right now." if sched.snooze_alarm(secs) is None else f"Alarm snoozed for {max(1, secs // 60)} minute{'s' if secs // 60 != 1 else ''}.")
    return SkillResult(SkillStatus.OK, "No alarm is ringing right now." if sched.stop_alarm() is None else "Alarm stopped.") if act == "stop" else SkillResult(SkillStatus.FAILED, reason="unknown alarm action")


def _run_reminder_action(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    sched, act = ctx.assistant.timers, str(args.get("action") or "")
    if act == "set":
        target = str(args.get("target_owner") or "")
        if target and not sched.can_remind_others():
            return SkillResult(SkillStatus.REFUSED, reason="I can only set reminders for other people for an adult.")
        sched.set_reminder(float(args["due_epoch"]), label=str(args.get("label") or ""), wall_time=str(args.get("wall_time") or ""), recur=str(args.get("recur") or ""), target_owner=target)
        return SkillResult(SkillStatus.OK, "Reminder set.")
    if act == "list":
        parts = [f"{r['label']} at {_fmt_entry(r, sched.tz_name)}" if (r["label"] and not r["quiet"]) else f"a reminder at {_fmt_entry(r, sched.tz_name)}" for r in sched.list_reminders()]
        return SkillResult(SkillStatus.OK, "You have no reminders." if not parts else f"You have {len(parts)} reminder{'s' if len(parts) != 1 else ''}: " + ", ".join(parts) + ".")
    if act == "cancel":
        removed = sched.cancel_reminders(label=str(args["label"]) if args.get("label") else None)
        return SkillResult(SkillStatus.OK, "No matching reminders found." if not removed else (f"Cancelled reminder to {removed[0]['label']}." if len(removed) == 1 and removed[0]["label"] else f"Cancelled {len(removed)} reminder{'s' if len(removed) != 1 else ''}."))
    if act == "change":
        lbl = str(args.get("label") or "").strip().lower()
        rows = [r for r in sched.list_reminders() if not lbl or lbl in str(r["label"]).lower()]
        if len(rows) != 1:
            return SkillResult(SkillStatus.OK, "No matching reminder found." if not rows else "Which reminder did you want to move?")
        return SkillResult(SkillStatus.OK, "Reminder moved." if sched.update_reminder(int(str(rows[0]["id"])), float(args["due_epoch"]), wall_time=str(args.get("wall_time") or ""), recur=args.get("recur")) else "Could not update that reminder.")
    return SkillResult(SkillStatus.FAILED, reason="unknown reminder action")


def _may_remind_others(who: Asker) -> bool:
    return decide_remind_others(RemindOthersFacts(
        profile=who.profile, lowered=False, guest=who.guest, child=who.child, private_turn=who.private_turn, perhaps_the_tv=False)).allowed


_UNTIL_THEY_GO = PolicyLimit(lambda who: who.stays, "only until this device disconnects")
ALARM_FORM = Form(name="alarms", fields=_ALARM_FIELDS, allow_chat_model=False, run_turn=_run_alarm_turn)
REMINDER_FORM = Form(name="reminders", fields=_REM_FIELDS, allow_chat_model=False, run_turn=_run_reminder_turn)
ALARM_SKILL = Skill(
    name="alarms", description="Set, list, cancel, snooze, or stop wake-up and clock alarms (not security alarms or countdown timers).",
    examples=("wake me at 6:30", "set an alarm for seven tomorrow", "every weekday at 7", "what alarms do I have", "cancel the 6:30 alarm", "snooze"),
    read_args=lambda _t: None, run=_run_alarm_action, speak=speak_tool_result, cap=Cap.TIMERS,
    changes=True, egress=False, allow_private=False, allow_guest=True, allow_child=True, form=ALARM_FORM, retry_on_miss=False,
    limits=(_UNTIL_THEY_GO,),
)
REMINDER_SKILL = Skill(
    name="reminders", description="Set, list, cancel, or reschedule spoken reminders for yourself or another household member.",
    examples=("remind me to call the clinic on Friday at 9", "remind me tomorrow to call the dentist", "remind me in twenty minutes to check the oven", "every Tuesday evening put the bins out"),
    read_args=lambda _t: None, run=_run_reminder_action, speak=speak_tool_result, cap=Cap.TIMERS,
    changes=True, egress=False, allow_private=False, allow_guest=True, allow_child=True, form=REMINDER_FORM, retry_on_miss=False,
    limits=(PolicyLimit(_may_remind_others, "only for themselves"), _UNTIL_THEY_GO),
)
