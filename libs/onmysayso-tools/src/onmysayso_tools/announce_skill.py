"""Household room-announcement skill, policy decision, rate limiter, and form parser."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from onmysayso_tools.form import Ask, Executed, Field, FieldLimits, FieldType, Form, FormContext, FormTurnCall, FormTurnOutcome, HandOn, OpenForm
from onmysayso_tools.skill_spec import Asker, PolicyLimit, Skill, SkillResult, SkillStatus
from onmysayso_voice.speakerid.access import Cap

ANNOUNCE_DECISION, DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE, ANNOUNCE_TTL_S, _RATE_WINDOW_S = "announce", 200, 5, 120.0, 60.0
_ALL_WORDS = frozenset({"everybody", "everyone", "all", "every room", "all rooms", "everybody in the house", "everyone in the house", "house", "the house", "whole house", "the whole house", "entire house", "the entire house", "the family", "family"})
_CHILDREN_WORDS = frozenset({"the kids", "kids", "the children", "children"})
_UNCLEAR_TARGETS = frozenset({"them", "someone", "somebody", "the room", "that room", "this room", "over there", "him", "her"})
_NON_TARGETS = frozenset({"me", "us", "you", "yourself", "it", "this", "that", "a", "an", "the", "my", "our", "your", "story", "joke", "fact", "time", "date", "weather", "news", "secret", "truth", "lie", "difference", "about", "how", "what", "when", "where", "why", "who", "which", "whether", "if", "alexa", "siri", "google", "spotify", "assistant", "computer", "phone", "timer", "alarm"})
_LEAD = r"(?:(?:please|hey|hi|ok|okay|can\s+you|could\s+you|would\s+you|will\s+you|just)[ ,]+)*"
_NEGATION = re.compile(r"^\s*(?:don't|do\s+not|didn't|never|stop|cancel|not|no)\b", re.I)
_QUESTION = re.compile(r"^\s*(?:what|when|where|why|who|how|did|do|does|is|are|was|were|have|has)\b", re.I)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029]+")
_DEVICE_HEAD_RE = re.compile(r"^(?:lights?|lamps?|tvs?|television|fan|thermostat|heaters?|locks?|doors?|blinds?|curtains?|music|radio|alarms?|timers?|heating|ac|cameras?|plugs?|switches?)\b", re.I)
_NON_ANNOUNCE_BODY_RE = re.compile(r"^(?:a\s+(?:joke|story|fact|riddle|poem|song|secret|lie)|the\s+(?:time|date|weather|news|forecast|temperature|score)|(?:what|when|where|why|who|how|which|about)\b)", re.I)
_MODIFIER_HEAD_RE = re.compile(r"^(?:in|on|at|near|by|except|but|besides|upstairs|downstairs|outside|inside|here|there|else|and|or|with|from|without|speakers?)\b", re.I)
_TARGET_VERB_RE = re.compile(_LEAD + r"(?P<verb>tell|let|ask|(?:announce|broadcast|say|shout)\s+(?:to|in|on|at)|shout)\s+(?P<rest>.+)$", re.I)
_BARE_VERB_RE = re.compile(_LEAD + r"(?:announce|broadcast|make\s+an\s+announcement)[.!]?\s*$", re.I)
_EXPLICIT_ALL_RE = re.compile(_LEAD + r"(?:make\s+an\s+announcement(?:\s+that|[: ,]+)|announcement\s*[: ,]+|broadcast(?:\s+that|[:,])|announce(?:\s+that|[: ,]+|\s+(?!(?:to|in|on|at)\b)))\s*(?P<body>.+?)\s*$", re.I)
_ALL_IN_RE = re.compile(r"^(?P<all>everybody|everyone|all|all\s+of\s+(?:the\s+)?(?:kids|children|family)|the\s+(?:kids|children|family))\s+(?:in|on|at)\s+(?P<place>.+)$", re.I)
_PERSON_IN_RE = re.compile(r"^(?P<who>.+?)\s+in\s+(?:(?P<poss>(?:his|her|their|[A-Za-z]+'s)\s+room)|(?:the\s+)?(?P<place>.+))$", re.I)
_POSS_HINTS = ("his room", "her room", "their room")
_ASK_IF_RE = re.compile(r"^(?P<c>if|whether)\s+(?P<s>he's|she's|he\s+is|she\s+is|they're|they\s+are|he|she|they)\s+(?P<v>(?:(?:hasn't|has|wasn't|was|doesn't|does|can't|can|couldn't|could|won't|will|wouldn't|would|should|may|might|must|didn't|did|hadn't|had)\s+)?)(?P<t>.*)$", re.I)
_PRON_MAP = {"he": r"\b(?:he|him|his|himself)\b", "she": r"\b(?:she|her|hers|herself)\b", "they": r"\b(?:they|them|their|theirs|themselves)\b"}
_VERB_2P = {"has": "have", "hasn't": "haven't", "was": "were", "wasn't": "weren't", "does": "do", "doesn't": "don't"}
_SPEAKER_MEDIA_RE = re.compile(r"^(?:speakers?\s+)?to\s+(?:turn|mute|unmute|pause|stop|play|skip|lower|raise|set)\b", re.I)
_ANNOUNCE_START_RE = re.compile(_LEAD + r"(?:make\s+an\s+announcement|announcement\s*[: ,]|announce\b|broadcast\b|say\s+(?:in|on|at)\b|shout\b|tell\s+(?:everybody|everyone|all\s+rooms|every\s+room|the\s+whole\s+house|the\s+house|the\s+family|the\s+kids|the\s+children|them)\b|let\s+(?:everybody|everyone|the\s+family|the\s+kids|the\s+children|them)\s+know\b)", re.I)
_HOUR = r"(?:(?:about|around|exactly)\s+)?(?:\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|half|quarter|a\s+quarter|noon|midday|midnight|sunrise|sunset|dawn|bedtime|dinner\s?time|lunch\s?time)\b)"
_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?"
_DAYPART = r"(?:morning|afternoon|evening|night|weekend|week|month|" + _DAY + r")"
# When, said beside whom to tell or before it. "Tomorrow is a holiday" is a message; "tomorrow that ..." and "tomorrow to ..." are not.
_WHEN = (r"(?:(?:at|by|around|before|after|from)\s+" + _HOUR + r"|in\s+(?:about\s+)?(?:an?|half\s+an?|\d+|[a-z]+(?:[ -][a-z]+){0,3}?)\s+(?:second|minute|hour|day|week)s?\b"
         r"|in\s+the\s+" + _DAYPART + r"\b|on\s+(?:the\s+)?" + _DAYPART + r"\b|(?:every|each)\s+(?:day|hour|weekday|" + _DAYPART + r")\b"
         r"|(?:after|before|until|once(?!\s+(?:more|again))|as\s+soon\s+as)\s+\S+)")
_LOOSE_WHEN = r"(?:(?:today|tonight|tomorrow|later|daily|this\s+" + _DAYPART + r"|next\s+" + _DAYPART + r")(?:\s+" + _DAYPART + r")?)"
_LATER_RE = re.compile(rf"^(?:{_WHEN}|{_LOOSE_WHEN}(?:\s+(?:that|to)\b|\s*[,:]|\s+{_WHEN}|\s*[.!]?$))", re.I)
_LATER_FIRST_RE = re.compile(rf"^{_LEAD}(?:{_WHEN}|{_LOOSE_WHEN}).*?[ ,]+(?={_LEAD}(?:tell|let|ask|announce|broadcast|make\s+an\s+announcement|say\s+(?:to|in|on)|shout)\b)", re.I)
_LATER_ALL_RE = re.compile(_LEAD + r"(?:announce|broadcast|make\s+an\s+announcement|shout)\s+(?P<rest>.+)$", re.I)
_ONLY_NOW = "I can only announce right away, not at a set time, so I haven't told anybody. You can put the time in the message: tell everybody that dinner is at six."
_REFUSALS = {
    "private_turn": "I can't make announcements during a private or off-the-record turn.",
    "perhaps_tv": "I didn't announce that because I couldn't be sure it wasn't from the television.",
    "unknown_voice": "I can't make announcements because I don't recognize your voice.",
    "guest_other_room": "Guests can only announce to the room they're in.",
    "quiet_hours": "It's quiet hours there, so nothing was announced.",
    "never_room": "Announcements are turned off in that room.",
}


@dataclass(frozen=True)
class AnnounceFacts:
    """Plain input facts for the ``announce`` policy decision."""

    speaker_profile: str
    speaker_guest: bool
    speaker_lowered: bool
    speaker_voice_known: bool
    perhaps_the_tv: bool
    private_turn: bool
    asking_room: str | None
    target_room: str
    target_is_asking_room: bool
    target_scope: str
    hour: int
    minute: int
    recent_count: int
    text_chars: int


@dataclass(frozen=True)
class AnnounceOutcome:
    """Plain output of the ``announce`` policy decision."""

    allow: bool
    reason: str
    max_chars: int
    max_per_minute: int


ANNOUNCE_FALLBACK = AnnounceOutcome(False, "policy_error", DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE)


def decide_announce(facts: AnnounceFacts) -> AnnounceOutcome:
    """Default policy: residents announce; guests only to their own room; unknown/private/TV denied."""
    checks = (
        (facts.private_turn, "private_turn"),
        (facts.perhaps_the_tv, "perhaps_tv"),
        (facts.speaker_profile == "unknown", "unknown_voice"),
        ((facts.speaker_guest or facts.speaker_profile == "guest") and not facts.target_is_asking_room, "guest_other_room"),
        (facts.text_chars > DEFAULT_MAX_CHARS, "too_long"),
        (facts.recent_count >= DEFAULT_MAX_PER_MINUTE, "rate_limited"),
    )
    for hit, reason in checks:
        if hit:
            return AnnounceOutcome(False, reason, DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE)
    return AnnounceOutcome(True, "", DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE)


class AnnounceRateLimiter:
    """Thread-safe sliding 60-second announcement counter per person."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._lock, self._events = clock, threading.Lock(), dict[str, deque[float]]()

    def _prune(self, person: str, now: float) -> deque[float]:
        q = self._events.setdefault(person.strip().lower(), deque())
        while q and q[0] <= now - _RATE_WINDOW_S:
            q.popleft()
        return q

    def recent_count(self, person: str) -> int:
        with self._lock:
            return len(self._prune(person, self._clock()))

    def record(self, person: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune(person, now).append(now)


def normalize_room(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split()).removeprefix("the ").strip()


def resolve_room(spoken: str, aliases: Mapping[str, str] | None = None) -> str:
    norm = normalize_room(spoken)
    if not norm:
        return ""
    return {normalize_room(k): normalize_room(v) for k, v in (aliases or {}).items()}.get(norm, norm)


def clean_body(text: str) -> str:
    s = " ".join(_CTRL_RE.sub(" ", text).split()).strip()
    return s[5:].strip() if s.lower().startswith("that ") else s


def _decode_targets(scope: str, target: str) -> list[tuple[str, str]]:
    return [(s.strip(), v.strip()) for p in target.split("|") if ":" in p for s, v in (p.split(":", 1),)] if scope == "multi" else [(scope, target)]

def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{items[0]} and {items[1]}" if len(items) == 2 else ", ".join(items[:-1]) + f", and {items[-1]}"

def _target_label(scope: str, target: str) -> str:
    if scope == "multi":
        return _join_words([_target_label(s, v) for s, v in _decode_targets(scope, target)])
    return "everyone" if scope == "all" else "the kids" if scope == "children" else target.strip().capitalize() if scope == "person" else f"the {target}"

def format_announcement(body: str, *, sender_name: str | None, asking_room: str | None, target_scope: str = "", target: str = "") -> str:
    msg = clean_body(body)
    if msg and msg[-1] not in ".!?":
        msg += "."
    low, sender = msg.lower(), (sender_name or "").strip()
    prefix = f"From the {normalize_room(asking_room)}" if asking_room and asking_room.strip() else "Announcement"
    is_to, is_if = low.startswith("to "), low.startswith(("if ", "whether "))
    if is_to or is_if:
        clause = msg
        if is_if and target_scope == "person" and (m := _ASK_IF_RE.match(msg)):
            subj, verb, tail = m.group("s").lower(), m.group("v").strip().lower(), m.group("t")
            if not re.search(_PRON_MAP["he" if subj.startswith("he") else "she" if subj.startswith("she") else "they"], tail, re.I):
                clause = f"{m.group('c')} you {_VERB_2P.get(verb, verb)} {tail}".strip() if verb else (f"{m.group('c')} you are {tail}".strip() if subj in ("he's", "she's", "he is", "she is", "they're", "they are") else msg)
        if sender and target_scope == "person" and target:
            return f"{target.strip().capitalize()}, {sender} asks {'you ' if is_to else ''}{clause}"
        if sender and target_scope:
            return f"{sender} asks {_target_label(target_scope, target)} {clause}"
        return f"{prefix}: please {msg[3:]}" if is_to else f"{prefix}: {target.strip().capitalize() + ', ' if target_scope == 'person' and target else ''}{clause}"
    return f"{sender} says: {msg}" if sender else f"{prefix}: {msg}"

def _join_names(rooms: list[str]) -> str:
    return _join_words([f"the {r}" for r in rooms])


def refusal_text(reason: str, outcome: AnnounceOutcome) -> str:
    if reason == "too_long":
        return f"That announcement is too long. Please keep it under {outcome.max_chars} characters."
    if reason == "rate_limited":
        return f"You've reached the limit of {outcome.max_per_minute} announcements a minute."
    return _REFUSALS.get(reason, "I couldn't check announcement policy, so nothing was sent.")


def format_delivery_summary(*, delivered: list[str], queued: list[str], unreachable: list[str], skipped: list[tuple[str, str]]) -> str:
    parts = [f"{verb} {_join_names(rs)}." for verb, rs in (("Told", delivered), ("Queued for", queued), ("Couldn't reach", unreachable)) if rs]
    for room, reason in skipped:
        why = "quiet hours" if reason == "quiet_hours" else "announcements are off" if reason == "never_room" else reason.replace("_", " ")
        parts.append(f"Skipped the {room} ({why}).")
    return " ".join(parts) if parts else "No other rooms are connected to hear that."


class AnnounceHost(Protocol):
    speaker_profile: str
    speaker_guest: bool
    speaker_lowered: bool
    speaker_voice_known: bool
    sender_name: str | None
    rate_key: str
    perhaps_the_tv: bool
    private_turn: bool
    asking_room: str | None
    room_aliases: Mapping[str, str]
    known_rooms: frozenset[str]
    known_people: frozenset[str]
    child_people: frozenset[str]

    def decide(self, facts: AnnounceFacts) -> AnnounceOutcome: ...
    def recent_count(self, person: str) -> int: ...
    def record(self, person: str) -> None: ...
    def connected_clients(self, *, include_self: bool) -> list[tuple[str, Any, str, tuple[str | None, ...]]]: ...
    def known_connected_rooms(self) -> frozenset[str]: ...
    def queue_to(self, device_id: str, conn: Any, room: str, text: str) -> bool: ...
    def now(self) -> datetime: ...


def _matches_target(scope: str, target: str, room_hint: str, *, client_room: str, owners: tuple[str | None, ...], aliases: Mapping[str, str], child_people: frozenset[str]) -> bool:
    if scope == "all":
        return True
    if scope == "multi":
        return any(_matches_target(s, v, "", client_room=client_room, owners=owners, aliases=aliases, child_people=child_people) for s, v in _decode_targets(scope, target))
    if scope == "children":
        return any((o or "").strip().lower() in child_people for o in owners)
    canon = normalize_room(client_room)
    if scope == "room":
        want = resolve_room(target, aliases)
        return bool(want) and (canon == want or resolve_room(canon, aliases) == want)
    want_person = target.strip().lower()
    if any((o or "").strip().lower() == want_person for o in owners):
        return True
    if room_hint:
        hint = resolve_room(room_hint, aliases)
        return want_person in canon if hint in (*_POSS_HINTS, f"{want_person}'s room", f"{want_person}s room") else canon == hint
    return want_person in canon


def run_announce(args: Mapping[str, Any], host: AnnounceHost) -> SkillResult:
    """Validate policy per room, format sender words as data, and enqueue delivery."""
    body = clean_body(str(args.get("message") or ""))
    if not body:
        return SkillResult(SkillStatus.FAILED, "What would you like me to say?")
    scope, target, room_hint = str(args.get("target_scope") or "all").strip().lower(), str(args.get("target") or "").strip(), str(args.get("room_hint") or "").strip()
    asking_norm = normalize_room(host.asking_room) if host.asking_room else None
    now, recent = host.now(), host.recent_count(host.rate_key)
    spoken = format_announcement(body, sender_name=host.sender_name if host.speaker_voice_known else None, asking_room=asking_norm, target_scope=scope, target=target)

    def _eval(t_room: str, is_self: bool) -> AnnounceOutcome:
        out = host.decide(AnnounceFacts(host.speaker_profile, host.speaker_guest, host.speaker_lowered, host.speaker_voice_known, host.perhaps_the_tv, host.private_turn, asking_norm, t_room, is_self, scope, now.hour, now.minute, recent, len(body)))
        if not out.allow:
            return out
        if len(body) > out.max_chars:
            return AnnounceOutcome(False, "too_long", out.max_chars, out.max_per_minute)
        return AnnounceOutcome(False, "rate_limited", out.max_chars, out.max_per_minute) if recent >= out.max_per_minute else out

    targets = _decode_targets(scope, target)
    ask_res = resolve_room(asking_norm, host.room_aliases) if asking_norm else ""
    self_target = bool((host.speaker_guest or host.speaker_profile == "guest") and ask_res and targets and all(s == "room" and resolve_room(v, host.room_aliases) == ask_res for s, v in targets))
    gate = _eval(asking_norm or "", self_target)
    if not gate.allow:
        return SkillResult(SkillStatus.REFUSED, refusal_text(gate.reason, gate), reason=gate.reason)

    matched = [
        (dev_id, conn, normalize_room(room))
        for dev_id, conn, room, owners in host.connected_clients(include_self=self_target)
        if _matches_target(scope, target, room_hint, client_room=room, owners=owners, aliases=host.room_aliases, child_people=host.child_people)
        and (self_target or normalize_room(room) != asking_norm or dev_id != getattr(host, "asking_device_id", ""))
    ]
    # A satellite has a connection for each account of its people, and speaks what any of them is sent: one is enough, an idle one first.
    matched = list({(dev_id, room): (dev_id, conn, room) for dev_id, conn, room in sorted(matched, key=lambda x: not getattr(x[1], "busy", False))}.values())
    delivered: list[str] = []
    queued: list[str] = []
    unreachable: list[str] = []
    skipped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for dev_id, conn, room in matched:
        out = _eval(room, bool(asking_norm and room == asking_norm))
        if not out.allow:
            if room not in seen:
                skipped.append((room, out.reason))
        else:
            bucket = delivered if host.queue_to(dev_id, conn, room, spoken) else queued
            if room not in bucket:
                bucket.append(room)
        seen.add(room)

    if scope == "children" and not matched:
        return SkillResult(SkillStatus.FAILED, "None of the kids are connected right now.")
    if scope == "all":
        all_known = {resolve_room(r, host.room_aliases) for r in (*host.known_rooms, *host.known_connected_rooms(), *host.room_aliases.values()) if r}
        unreachable = [r for r in sorted(all_known) if r and r != asking_norm and r not in seen]
    else:
        for s, v in targets:
            if s == "room" and (want := resolve_room(v, host.room_aliases)) and want not in seen and want not in unreachable:
                unreachable.append(want)
            elif s == "person" and not any(v.strip().lower() in ((o or "").strip().lower() for o in owners) or v.strip().lower() in normalize_room(rm) for _, _, rm, owners in host.connected_clients(include_self=self_target) if normalize_room(rm) in seen):
                hint = resolve_room(room_hint, host.room_aliases) if room_hint and room_hint not in _POSS_HINTS else f"{v}'s room"
                if hint not in unreachable:
                    unreachable.append(hint)
    if delivered or queued:
        host.record(host.rate_key)
    return SkillResult(SkillStatus.OK if (delivered or queued) else SkillStatus.FAILED, format_delivery_summary(delivered=delivered, queued=queued, unreachable=unreachable, skipped=skipped))


def _known_sets(ctx: FormContext) -> tuple[frozenset[str], frozenset[str], Mapping[str, str]]:
    aliases = ctx.extra.get("room_aliases")
    alias_map: Mapping[str, str] = aliases if isinstance(aliases, Mapping) else {}
    raw_rooms, raw_people = ctx.extra.get("known_rooms"), ctx.extra.get("known_people")
    rooms = frozenset(normalize_room(r) for r in (raw_rooms if isinstance(raw_rooms, (set, frozenset, list, tuple)) else ()) if r) | {normalize_room(x) for pair in alias_map.items() for x in pair}
    people = frozenset(str(p).strip().lower() for p in (raw_people if isinstance(raw_people, (set, frozenset, list, tuple)) else ()) if p)
    return rooms, people, alias_map


def _resolve_one(raw: str, *, known_rooms: frozenset[str], known_people: frozenset[str], aliases: Mapping[str, str], allow_speaker: bool) -> tuple[str, str, str] | None:
    norm = normalize_room(raw.rstrip(":,").strip())
    if allow_speaker and (sp := re.sub(r"\s+speakers?$", "", norm)) != norm and (sp in known_rooms or resolve_room(sp, aliases) in known_rooms) and sp not in known_people:
        return ("room", resolve_room(sp, aliases), "")
    if not norm or (norm.split()[0] in _NON_TARGETS and norm not in _ALL_WORDS and norm not in _CHILDREN_WORDS and norm not in _UNCLEAR_TARGETS):
        return None
    if norm in _ALL_WORDS:
        return ("all", "", "")
    if norm in _CHILDREN_WORDS:
        return ("children", "", "")
    if norm in _UNCLEAR_TARGETS:
        return ("unclear", norm, "")
    in_room, in_person = (norm in known_rooms or resolve_room(norm, aliases) in known_rooms), norm in known_people
    if in_room or in_person:
        return ("unclear", norm, "") if in_room and in_person else ("room", resolve_room(norm, aliases), "") if in_room else ("person", norm, "")
    if (rm := _PERSON_IN_RE.match(norm)) and (who := rm.group("who").strip()) in known_people:
        if rm.group("poss"):
            return ("person", who, normalize_room(rm.group("poss")))
        place = normalize_room(rm.group("place"))
        return ("person", who, resolve_room(place, aliases)) if (place in known_rooms or resolve_room(place, aliases) in known_rooms) else ("unclear", norm, "")
    return None


def _resolve_target_span(raw: str, *, known_rooms: frozenset[str], known_people: frozenset[str], aliases: Mapping[str, str], allow_speaker: bool = True, allow_unknown_place: bool = False) -> tuple[str, str, str] | None:
    span = " ".join(raw.strip().rstrip(":,").split())
    if not span:
        return None
    if m := _ALL_IN_RE.match(span):
        sub = _resolve_target_span(m.group("place"), known_rooms=known_rooms, known_people=known_people, aliases=aliases, allow_speaker=allow_speaker)
        return sub if sub and sub[0] in ("room", "person", "multi") else ("unclear", span, "")
    if re.search(r"\s+and\s+|,\s*", span, re.I):
        parts = [p.strip() for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", span, flags=re.I) if p.strip()]
        if len(parts) > 1:
            resolved = [_resolve_one(p, known_rooms=known_rooms, known_people=known_people, aliases=aliases, allow_speaker=allow_speaker) for p in parts]
            if all(r is not None and r[0] in ("room", "person", "children") for r in resolved):
                return ("multi", "|".join(f"{r[0]}:{r[1]}" for r in resolved if r is not None), "")
            return ("unclear", span, "") if any(r is not None for r in resolved) else None
    one = _resolve_one(span, known_rooms=known_rooms, known_people=known_people, aliases=aliases, allow_speaker=allow_speaker)
    return one if one is not None else ("unclear", normalize_room(span), "") if (allow_unknown_place and len(normalize_room(span).split()) <= 3) else None


def _split_and_resolve(verb: str, rest: str, *, known_rooms: frozenset[str], known_people: frozenset[str], aliases: Mapping[str, str]) -> tuple[str, str, str, str] | None:
    allow_unk = verb.startswith(("shout", "announce ", "broadcast ")) or verb in ("say in", "say on", "say at")
    if verb in ("let", "ask"):
        pat = r"^(?P<t>.+?)\s+know(?:\s+that|[: ,]+|\s+|$)(?P<b>.*)$" if verb == "let" else r"^(?P<t>.+?)\s+(?P<b>(?:if|whether|to)\b.+)$"
        if not (lm := re.match(pat, rest, re.I)):
            return None
        parsed = _resolve_target_span(lm.group("t"), known_rooms=known_rooms, known_people=known_people, aliases=aliases)
        return (parsed[0], parsed[1], parsed[2], clean_body(lm.group("b"))) if parsed and (verb == "let" or parsed[0] != "unclear") else None
    whole = _resolve_target_span(rest.rstrip(".!"), known_rooms=known_rooms, known_people=known_people, aliases=aliases)
    if whole is not None and whole[0] != "unclear":
        return (whole[0], whole[1], whole[2], "")
    fallback: tuple[str, str, str, str] | None = (whole[0], whole[1], whole[2], "") if whole else None
    for sep in (r"\s+that\s+", r"\s*:\s*", r"\s*,\s*", r"\s+(?=to\s+)"):
        if sm := re.match(rf"^(?P<t>[^:,.!?]+?){sep}(?P<b>.+)$", rest, re.I):
            t_raw, b_raw = sm.group("t").strip(), clean_body(sm.group("b"))
            if sep == r"\s*,\s*" and ("," in b_raw or re.match(r"^(?:and|or)\b", b_raw, re.I)):
                continue
            unk_ok = allow_unk and sep != r"\s*,\s*" and not _NON_ANNOUNCE_BODY_RE.match(b_raw)
            if b_raw and (parsed := _resolve_target_span(t_raw, known_rooms=known_rooms, known_people=known_people, aliases=aliases, allow_speaker=not _SPEAKER_MEDIA_RE.match(b_raw), allow_unknown_place=unk_ok)):
                return (parsed[0], parsed[1], parsed[2], b_raw)
    toks = rest.split()
    for cut in range(min(8, len(toks) - 1), 0, -1):
        t_raw, b_raw = " ".join(toks[:cut]).rstrip(":,"), clean_body(" ".join(toks[cut:]).lstrip(":,"))
        if not b_raw or (parsed := _resolve_target_span(t_raw, known_rooms=known_rooms, known_people=known_people, aliases=aliases, allow_speaker=not _SPEAKER_MEDIA_RE.match(b_raw))) is None:
            continue
        if _NON_ANNOUNCE_BODY_RE.match(b_raw) or (parsed[0] == "room" and (_DEVICE_HEAD_RE.match(b_raw) or _SPEAKER_MEDIA_RE.match(b_raw))):
            return None
        if parsed[0] == "unclear":
            if parsed[1] in _UNCLEAR_TARGETS and not _MODIFIER_HEAD_RE.match(b_raw):
                return (parsed[0], parsed[1], parsed[2], b_raw)
            fallback = fallback or (parsed[0], parsed[1], parsed[2], "")
            continue
        if (parsed[0] in ("all", "children") and _MODIFIER_HEAD_RE.match(b_raw)) or (parsed[0] in ("room", "person") and re.match(r"^(?:and|or|,|in\s+|speakers?\b)", b_raw, re.I)):
            return ("unclear", t_raw, "", "")
        return (parsed[0], parsed[1], parsed[2], b_raw)
    if fallback is None and allow_unk and len(normalize_room(rest).split()) <= 3 and not _NON_ANNOUNCE_BODY_RE.match(rest):
        return ("unclear", normalize_room(rest.rstrip(".!")), "", "")
    return fallback


def _extract_target_and_body(text: str, *, known_rooms: frozenset[str], known_people: frozenset[str], aliases: Mapping[str, str]) -> tuple[str, str, str, str] | None:
    s = text.strip()
    if not s or _NEGATION.match(s) or _QUESTION.match(s) or s.endswith("?"):
        return None
    if _BARE_VERB_RE.match(s):
        return ("all", "", "", "")
    if m := _TARGET_VERB_RE.match(s):
        return _split_and_resolve(" ".join(m.group("verb").lower().split()), m.group("rest"), known_rooms=known_rooms, known_people=known_people, aliases=aliases)
    return ("all", "", "", body) if (m := _EXPLICIT_ALL_RE.match(s)) and (body := clean_body(m.group("body"))) else None


def _is_for_later(text: str, *, known_rooms: frozenset[str], known_people: frozenset[str], aliases: Mapping[str, str]) -> bool:
    """An announcement that names when it is to be made. Nothing here keeps it until then, so it must not be made now."""
    s = text.strip()
    if _NEGATION.match(s) or _QUESTION.match(s):
        return False
    if first := _LATER_FIRST_RE.match(s):
        return _extract_target_and_body(s[first.end():], known_rooms=known_rooms, known_people=known_people, aliases=aliases) is not None
    if (m := _LATER_ALL_RE.match(s)) and _LATER_RE.match(m.group("rest")):
        return True
    if not (m := _TARGET_VERB_RE.match(s)):
        return False
    toks = m.group("rest").split()
    for cut in range(1, min(8, len(toks) - 1) + 1):
        if _LATER_RE.match(" ".join(toks[cut:])):
            who = _resolve_target_span(" ".join(toks[:cut]), known_rooms=known_rooms, known_people=known_people, aliases=aliases)
            return who is not None and who[0] != "unclear"
    return False


def _run_announce_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    known_rooms, known_people, aliases = _known_sets(call.ctx)
    existing = call.store.get(call.ctx.key)

    def _ask(field: str, question: str, values: dict[str, Any]) -> Ask:
        form = OpenForm(form_name=ANNOUNCE_FORM.name, values=values, asked_field=field)
        call.store.put(call.ctx.key, form)
        return Ask(question=question, form=form)

    if existing is not None and existing.form_name == ANNOUNCE_FORM.name:
        call.store.clear(call.ctx.key)
        if existing.asked_field == "message":
            if not (msg := clean_body(call.text.strip())):
                return Executed(spoken="Nothing was announced.", changed=False, failed=True)
            args = {**existing.values, "message": msg}
        else:
            p = _resolve_target_span(call.text.strip().rstrip(".!?"), known_rooms=known_rooms, known_people=known_people, aliases=aliases)
            if p is None or p[0] == "unclear":
                return Executed(spoken="I'm not sure who to tell, so nothing was announced.", changed=False, failed=True)
            if not clean_body(str(existing.values.get("message") or "")):
                return _ask("message", "What would you like me to say?", {"target_scope": p[0], "target": p[1], "room_hint": p[2]})
            args = {**existing.values, "target_scope": p[0], "target": p[1], "room_hint": p[2]}
    elif call.open_only:
        return None
    elif _is_for_later(call.text, known_rooms=known_rooms, known_people=known_people, aliases=aliases):
        return Executed(spoken=_ONLY_NOW, changed=False, failed=True, must_hear=True)
    elif (parsed := _extract_target_and_body(call.text, known_rooms=known_rooms, known_people=known_people, aliases=aliases)) is None:
        return HandOn("not_an_announcement", mine=False)
    else:
        scope, target, room_hint, body = parsed
        if scope == "unclear":
            return _ask("target_scope", "Who should I tell?", {"message": body, "room_hint": room_hint})
        if not body:
            return _ask("message", "What would you like me to say?", {"target_scope": scope, "target": target, "room_hint": room_hint})
        args = {"target_scope": scope, "target": target, "room_hint": room_hint, "message": body}
    res = call.dispatch(args)
    failed = isinstance(res, SkillResult) and res.status is not SkillStatus.OK
    return Executed(spoken=str(res.value if isinstance(res, SkillResult) else res), changed=not failed, failed=failed, must_hear=failed)


def _claims_compound(text: str) -> bool:
    s = text.strip()
    if not _ANNOUNCE_START_RE.match(s) or _NEGATION.match(s):
        return False
    m = _TARGET_VERB_RE.match(s)
    return not (m and re.match(r"^(?:everybody|everyone|all\s+rooms|every\s+room|the\s+whole\s+house|the\s+house|the\s+family|the\s+kids|the\s+children|them)\s+(?:a\s+(?:joke|story|fact)|the\s+(?:time|date|weather|news)|what|when|where|why|who|how|which)\b", m.group("rest"), re.I))


ANNOUNCE_FORM = Form(
    name="announce",
    fields=(
        Field("target_scope", FieldType.CHOICE, "Who should I tell?", required=True),
        Field("target", FieldType.NAME, "Which room or person?", required=False, limits=FieldLimits(max_length=64)),
        Field("room_hint", FieldType.NAME, "Which room?", required=False, limits=FieldLimits(max_length=64)),
        Field("message", FieldType.NAME, "What would you like me to announce?", required=True, limits=FieldLimits(max_length=400)),
    ),
    allow_chat_model=False,
    run_turn=_run_announce_turn,
    claims_compound=_claims_compound,
)


def _skill_run(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    host = getattr(ctx.assistant, "announce_host", None)
    return SkillResult(SkillStatus.FAILED, "Announcements aren't available here.") if host is None else run_announce(args, host)


def _may_announce(who: Asker, *, own_room: bool) -> bool:
    return decide_announce(AnnounceFacts(
        speaker_profile=who.profile, speaker_guest=who.guest, speaker_lowered=False, speaker_voice_known=True, perhaps_the_tv=False,
        private_turn=who.private_turn, asking_room="here", target_room="here" if own_room else "there", target_is_asking_room=own_room,
        target_scope="room", hour=12, minute=0, recent_count=0, text_chars=10)).allow


ANNOUNCE_SKILL = Skill(
    name="announce",
    description="Announce a short spoken message to everybody in the house, a specific room, or a person.",
    examples=("tell everybody dinner is ready", "announce that we leave in ten minutes", "tell the kitchen the parcel is here"),
    read_args=lambda _t: None, run=_skill_run,
    speak=lambda r: r.value if isinstance(r.value, str) and r.value.strip() else "Done.",
    cap=Cap.LOCAL_ANSWER, changes=True, egress=False, allow_private=False, allow_guest=True, allow_child=True,
    form=ANNOUNCE_FORM, retry_on_miss=False,
    limits=(PolicyLimit(lambda who: _may_announce(who, own_room=True)),
            PolicyLimit(lambda who: _may_announce(who, own_room=False), "only to the room they are in")),
)
