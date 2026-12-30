"""Honest evaluator for alarms and reminders skills on MASSIVE en-US (CC BY 4.0).

Does NOT import ``onmysayso_tools.alarm_time``; gold action, time, day, and repetition are
decoded independently from MASSIVE's annotated slots.

Usage:
    python -m evals.alarms.run --massive /path/to/en-US.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
from onmysayso_tools.form import Ask, Executed, FormContext, FormKey, FormStore, FormTurnCall, HandOn, HandOnCounter
from onmysayso_tools.skill_spec import SkillResult, SkillStatus

SLOT_RE = re.compile(r"\[(?P<slot>[^:\]]+?)\s*:\s*(?P<val>[^\]]+?)\]")
TARGET_INTENTS = frozenset({"alarm_set", "alarm_query", "alarm_remove"})
TZ_NAME = "America/New_York"
TZ = ZoneInfo(TZ_NAME)
NOW_DT = dt.datetime(2026, 6, 10, 9, 0, tzinfo=TZ)  # Wednesday 09:00 EDT
NOW = NOW_DT.timestamp()
TODAY = NOW_DT.date()

# Independent gold tables (must not reuse alarm_time.py).
_G_NUM = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}
_G_ORD = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}
_G_DOW = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_G_MON = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_G_REL_UNIT = {"second": 1, "minute": 60, "hour": 3600}
_G_PERIOD_H = {"morning": (5, 11), "afternoon": (12, 17), "evening": (17, 21), "tonight": (18, 23), "night": (19, 23)}


class _FakeDispatch:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, args: Any) -> SkillResult:
        self.calls.append(dict(args))
        return SkillResult(SkillStatus.OK, "ok")


def _slots(annot: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for m in SLOT_RE.finditer(annot):
        out.setdefault(m.group("slot").strip(), []).append(m.group("val").strip().lower())
    return out


def _g_int(toks: list[str]) -> int | None:
    if not toks:
        return None
    clean = [t.strip(".,") for t in toks if t.strip(".,") != "and"]
    if len(clean) == 1:
        t = clean[0]
        if t.isdigit():
            return int(t)
        if m := re.fullmatch(r"(\d+)(?:st|nd|rd|th)", t):
            return int(m.group(1))
        if t in _G_ORD:
            return _G_ORD[t]
        return _G_NUM.get(t)
    if len(clean) == 2:
        a = _G_NUM.get(clean[0])
        b = _G_ORD.get(clean[1]) if clean[1] in _G_ORD else _G_NUM.get(clean[1])
        if a is not None and b is not None:
            if a in (20, 30, 40, 50) and 1 <= b <= 9:
                return a + b
            if a == 0 and 1 <= b <= 9:
                return b
    return None


def _g_time(raw: str | None, tod: str | None) -> tuple[str, Any]:
    """Return ('none', None), ('hm', (h, m)), ('hm_ambig', (h, m)), ('rel', secs), ('period', name), or ('complex', raw)."""
    s = (raw or "").strip().lower().replace("o'clock", "oclock")
    t = (tod or "").strip().lower()
    if not s:
        if t == "noon":
            return ("hm", (12, 0))
        if t in ("morning", "next morning", "afternoon", "this afternoon", "evening", "this evening", "tonight", "night"):
            return ("period", t.replace("this ", "").replace("next ", ""))
        return ("none", None)
    if s == "midnight":
        return ("hm", (0, 0))
    if s == "noon":
        return ("hm", (12, 0))
    if s in ("morning", "afternoon", "evening", "tonight", "night"):
        return ("period", s)
    if m := re.fullmatch(r"(?:this\s+|in\s+the\s+)?(?:morning|afternoon|evening|night)\s+at\s+(.+)", s):
        return _g_time(m.group(1), "morning" if "morning" in s else "afternoon")
    if any(w in s for w in ("before", "after", "early", "advance", "between", "get home", "church", "meal", "lunchtime", "daybreak")):
        if m := re.fullmatch(r"after\s+(one|two|three|four|five|ten|fifteen|twenty|thirty|forty|\d+)\s+(minutes?|hours?)", s):
            n = _g_int([m.group(1)])
            u = _G_REL_UNIT[m.group(2).rstrip("s")]
            return ("rel", n * u) if n else ("complex", s)
        return ("complex", s)
    if s in ("half an hour", "in half an hour"):
        return ("rel", 1800)
    if s in ("an hour", "one hour", "in a hour", "hour's time", "one hour from now"):
        return ("rel", 3600)
    if m := re.fullmatch(r"(?:in\s+)?(a|an|one|two|three|four|five|ten|thirteen|fifteen|twenty|thirty|forty|\d+)\s+(seconds?|minutes?|minute|hours?)(?:\s+from\s+now)?", s):
        n = 1 if m.group(1) in ("a", "an") else _g_int([m.group(1)])
        u = _G_REL_UNIT[m.group(2).rstrip("s")]
        return ("rel", n * u) if n else ("complex", s)
    # Explicit clock time
    norm = re.sub(r"\ba\.\s*m\.?(?![a-z])|\ba\s+m\b|\bam\b", " AM ", s)
    norm = re.sub(r"\bp\.\s*m\.?(?![a-z])|\bp\s+m\b|\bpm\b", " PM ", norm)
    ap = "am" if " AM " in norm else ("pm" if " PM " in norm else "")
    if not ap and t:
        t_key = t.replace("this ", "").replace("next ", "")
        if t_key == "morning":
            ap = "am"
        elif t_key in ("afternoon", "evening", "tonight", "night"):
            ap = "pm"
    body = re.sub(r"\band\b", " ", norm.replace(" AM ", " ").replace(" PM ", " ").replace("oclock", "")).strip()
    if m := re.fullmatch(r"(\d{1,2}):(\d{2})", body):
        h, mi = int(m.group(1)), int(m.group(2))
    elif "thousand" in body or "hundred" in body:
        toks = body.split()
        h = mi = -1
        if toks == ["one", "thousand", "two", "hundred"]:
            h, mi = 12, 0
        elif toks == ["one", "thousand", "one", "hundred"]:
            h, mi = 11, 0
        elif "hundred" in toks:
            idx = toks.index("hundred")
            hh = _g_int(toks[:idx])
            mm = _g_int(toks[idx + 1 :]) if toks[idx + 1 :] else 0
            if hh is not None and mm is not None:
                h, mi = hh, mm
        if h < 0:
            return ("complex", s)
    else:
        toks = body.split()
        if len(toks) == 1:
            hh = _g_int(toks)
            if hh is None:
                return ("complex", s)
            h, mi = hh, 0
        elif len(toks) == 2:
            hh = _g_int(toks[:1])
            mm = _g_int(toks[1:])
            if hh is not None and mm is not None and 0 <= mm <= 59:
                h, mi = hh, mm
            else:
                return ("complex", s)
        elif len(toks) == 3:
            hh = _g_int(toks[:1])
            mm = _g_int(toks[1:])
            if hh is not None and mm is not None and 0 <= mm <= 59:
                h, mi = hh, mm
            else:
                return ("complex", s)
        else:
            return ("complex", s)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return ("complex", s)
    if ap == "am":
        return ("hm", (0 if h == 12 else h, mi)) if h <= 12 else ("complex", s)
    if ap == "pm":
        return ("hm", (12 if h == 12 else h + 12, mi)) if 1 <= h <= 12 else ("complex", s)
    if h >= 13 or h == 0:
        return ("hm", (h, mi))
    return ("hm_ambig", (h, mi))


def _g_recur(freq: str | None, date_raw: str | None) -> tuple[str, Any]:
    """Return ('none', None), ('daily', None), ('weekdays', None), ('weekends', None), ('dows', set[int]), or ('other', raw)."""
    f = (freq or "").strip().lower()
    d = (date_raw or "").strip().lower()
    if f in ("every day", "everyday", "daily", "every single day", "seven days a week", "every morning"):
        return ("daily", None)
    if f in ("every weekday", "weekdays"):
        return ("weekdays", None)
    if f in ("every weekend", "weekends"):
        return ("weekends", None)
    if f.startswith("every "):
        rest = f[6:].replace(",", " ").replace(" and ", " ").split()
        if rest and all(w in _G_DOW for w in rest):
            return ("dows", {_G_DOW[w] for w in rest})
        return ("other", f)
    if f:
        return ("other", f)
    if d in ("everyday", "all days"):
        return ("daily", None)
    if d == "weekdays":
        return ("weekdays", None)
    if d.rstrip("s") in _G_DOW and d.endswith("s"):
        return ("dows", {_G_DOW[d.rstrip("s")]})
    if d.startswith("every "):
        rest = d[6:].split()
        if rest and all(w in _G_DOW for w in rest):
            return ("dows", {_G_DOW[w] for w in rest})
        return ("other", d)
    if "every " in d:
        return ("other", d)
    return ("none", None)


def _g_date(date_raw: str | None) -> tuple[str, Any]:
    """Return ('none', None), ('date', dt.date), ('dow', int), ('past', dt.date), ('week_range', None), or ('other', raw)."""
    d = (date_raw or "").strip().lower().replace("'s", "")
    if d.endswith("s") and d[:-1] in ("tomorrow", "today"):
        d = d[:-1]
    if not d or d in ("everyday", "all days", "weekdays") or d.startswith("every ") or (d.endswith("s") and d[:-1] in _G_DOW):
        return ("none", None)
    if d == "today":
        return ("date", TODAY)
    if d == "tomorrow":
        return ("date", TODAY + dt.timedelta(days=1))
    if d == "week from today":
        return ("date", TODAY + dt.timedelta(days=7))
    if d in _G_DOW:
        return ("dow", _G_DOW[d])
    if m := re.fullmatch(r"next\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", d):
        return ("dow", _G_DOW[m.group(1)])
    # Explicit month/day (+ optional year)
    yr: int | None = None
    body = d.replace("the ", "").replace(" of ", " ")
    if m := re.search(r"(?:two thousand(?: and)? seventeen|twenty seventeen|2017)$", body):
        yr = 2017
        body = body[: m.start()].strip()
    toks = body.split()
    mon = day = None
    if len(toks) >= 2 and toks[0] in _G_MON:
        mon, day = _G_MON[toks[0]], _g_int(toks[1:])
    elif len(toks) >= 2 and toks[-1] in _G_MON:
        mon, day = _G_MON[toks[-1]], _g_int(toks[:-1])
    if mon is not None and day is not None and 1 <= day <= 31:
        if yr is not None:
            try:
                cand = dt.date(yr, mon, day)
            except ValueError:
                return ("other", d)
            return ("past", cand) if cand < TODAY else ("date", cand)
        for y in (TODAY.year, TODAY.year + 1):
            try:
                cand = dt.date(y, mon, day)
            except ValueError:
                return ("other", d)
            if cand >= TODAY:
                return ("date", cand)
    if d in ("this week", "next week", "this weekend", "next month", "month"):
        return ("other", d)
    return ("other", d)


def _check_recur(gold: tuple[str, Any], got: str) -> bool:
    gk, gv = gold
    if gk == "none":
        return got == ""
    if gk in ("daily", "weekdays", "weekends"):
        return got == gk
    if gk == "dows":
        got_set = {int(x) for x in got.split(",") if x.isdigit()}
        return got_set == gv
    return False


def _check_day(gold_date: tuple[str, Any], gold_recur: tuple[str, Any], call: dict[str, Any]) -> bool:
    gk, gv = gold_date
    if gk == "past":
        return False
    if gk == "other":
        return False
    if gold_recur[0] != "none":
        return True  # checked by _check_recur
    due = call.get("due_epoch")
    if due is None:
        return gk == "none"
    got_d = dt.datetime.fromtimestamp(float(due), TZ).date()
    if gk == "none":
        return True  # today/tomorrow rollover handled by time check
    if gk == "date":
        return got_d == gv
    if gk == "dow":
        return got_d.weekday() == gv
    return False


def _check_time(gold_t: tuple[str, Any], call: dict[str, Any]) -> bool:
    tk, tv = gold_t
    wt = str(call.get("wall_time") or "")
    due = call.get("due_epoch")
    if tk == "none":
        return True
    if tk == "complex":
        return False
    if ":" not in wt:
        return False
    gh, gm = (int(x) for x in wt.split(":", 1))
    if tk == "hm":
        return (gh, gm) == tv
    if tk == "hm_ambig":
        h, m = tv
        return (gh, gm) in {(h % 12, m), ((h % 12) + 12, m)}
    if tk == "period":
        lo, hi = _G_PERIOD_H[tv]
        return lo <= gh <= hi
    if tk == "rel":
        if due is None:
            return False
        return abs((float(due) - NOW) - float(tv)) <= 90
    return False


def _check_cancel(gold_t: tuple[str, Any], gold_date: tuple[str, Any], gold_recur: tuple[str, Any], call: dict[str, Any], utt: str) -> bool:
    low = utt.lower()
    if gold_t[0] in ("complex",):
        return False
    if gold_recur[0] == "other" or gold_date[0] == "other":
        return False
    if gold_t[0] in ("hm", "hm_ambig"):
        if not call.get("wall_time"):
            return False
        if not _check_time(gold_t, call):
            return False
    if gold_date[0] == "dow":
        # Must carry the day constraint if cancelling a specific weekday.
        got_dow = call.get("weekday")
        if got_dow != gold_date[1]:
            return False
    if gold_date[0] == "date":
        if call.get("date") != gold_date[1].isoformat():
            return False
    if gold_recur[0] != "none":
        if not _check_recur(gold_recur, str(call.get("recur") or "")):
            return False
    if "whole week" in low and not call.get("recur") and call.get("scope") != "week":
        return False
    if "all" in low.split() and gold_date[0] == "none" and gold_recur[0] == "none" and gold_t[0] == "none":
        return True
    return True


def _run(skill: Any, utt: str, *, model: Any = None) -> tuple[Any, list[dict[str, Any]]]:
    disp = _FakeDispatch()
    call = FormTurnCall(
        text=utt,
        ctx=FormContext(key=FormKey("eval", "alice"), extra={"now_epoch": NOW, "tz_name": TZ_NAME, "known_people": {}, "can_remind_others": True}),
        dispatch=disp,
        decision_client=model,
        store=FormStore(),
        handons=HandOnCounter(),
    )
    assert skill.form is not None and skill.form.run_turn is not None
    return skill.form.run_turn(call), disp.calls


def _is_reminder_request(row: dict[str, Any]) -> bool:
    utt = row["utt"].lower()
    if row["intent"] in ("calendar_query", "calendar_remove") and "reminder" in utt:
        return True
    if row["intent"] in ("play_music", "news_query") and utt.startswith("remind me to "):
        return True
    return False


def evaluate(rows: list[dict[str, Any]], *, model: Any = None, show_wrong: bool = True) -> dict[str, Any]:
    matched = [r for r in rows if r["intent"] in TARGET_INTENTS or (r["intent"] == "calendar_set" and "remind" in r["utt"].lower())]
    others = [r for r in rows if r["intent"] not in TARGET_INTENTS and r["intent"] != "calendar_set"]

    right = asked = handed_on = wrong = 0
    wrong_items: list[tuple[str, str, dict[str, Any], str]] = []
    for r in matched:
        skill = REMINDER_SKILL if (r["intent"] == "calendar_set" or "remind" in r["utt"].lower()) else ALARM_SKILL
        out, calls = _run(skill, r["utt"], model=model)
        if isinstance(out, Ask):
            asked += 1
        elif isinstance(out, HandOn) or not (isinstance(out, Executed) and calls):
            handed_on += 1
        else:
            call = calls[0]
            act = call.get("action")
            want = "list" if r["intent"] == "alarm_query" else ("cancel" if r["intent"] == "alarm_remove" else "set")
            slots = _slots(r.get("annot_utt", ""))
            gt = _g_time(slots["time"][0] if "time" in slots else None, slots["timeofday"][0] if "timeofday" in slots else None)
            gd = _g_date(slots["date"][0] if "date" in slots else None)
            gr = _g_recur(slots["general_frequency"][0] if "general_frequency" in slots else None, slots["date"][0] if "date" in slots else None)
            # Some alarm_remove utterances are "snooze" or "stop"
            if r["intent"] == "alarm_remove" and act in ("snooze", "stop"):
                ok = act == "snooze" if "snooze" in r["utt"].lower() else any(w in r["utt"].lower() for w in ("stop", "turn off", "silence", "dismiss"))
                reason = "" if ok else f"action {act}!=cancel"
            elif act != want:
                ok, reason = False, f"action {act}!={want}"
            elif want == "list":
                ok, reason = True, ""
            elif want == "cancel":
                ok = _check_cancel(gt, gd, gr, call, r["utt"])
                reason = "" if ok else f"cancel mismatch gt={gt} gd={gd} gr={gr}"
            else:
                t_ok = _check_time(gt, call)
                d_ok = _check_day(gd, gr, call)
                r_ok = _check_recur(gr, str(call.get("recur") or ""))
                ok = t_ok and d_ok and r_ok
                bad = [k for k, v in (("time", t_ok), ("day", d_ok), ("recur", r_ok)) if not v]
                reason = "" if ok else f"{','.join(bad)} mismatch gt={gt} gd={gd} gr={gr}"
            if ok:
                right += 1
            else:
                wrong += 1
                wrong_items.append((r["intent"], r["utt"], call, reason))

    fp = ours_other = 0
    fp_items: list[tuple[str, str, str]] = []
    for r in others:
        for sk in (ALARM_SKILL, REMINDER_SKILL):
            out, _ = _run(sk, r["utt"], model=model)
            if isinstance(out, (Executed, Ask)):
                if _is_reminder_request(r):
                    ours_other += 1
                else:
                    fp += 1
                    fp_items.append((r["intent"], sk.name, r["utt"]))
                break

    if show_wrong:
        print(f"--- WRONG ({len(wrong_items)}) ---")
        for intent, utt, call, reason in wrong_items:
            print(f"  [{intent}] {utt!r} -> {call} ({reason})")
        print(f"--- FALSE CLAIMS ({len(fp_items)}) ---")
        for intent, sk, utt in fp_items:
            print(f"  [{intent} -> {sk}] {utt!r}")

    n = len(matched) or 1
    return {
        "n_matched": len(matched),
        "right": right,
        "right_pct": round(100.0 * right / n, 2),
        "wrong": wrong,
        "wrong_pct": round(100.0 * wrong / n, 2),
        "asked": asked,
        "handed_on": handed_on,
        "other_total": len(others),
        "other_ours_right": ours_other,
        "false_claims": fp,
        "false_claims_pct": round(100.0 * fp / (len(others) or 1), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--massive", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.massive.read_text(encoding="utf-8").splitlines() if line.strip()]
    print("summary:", json.dumps(evaluate(rows), indent=2))


if __name__ == "__main__":
    main()
