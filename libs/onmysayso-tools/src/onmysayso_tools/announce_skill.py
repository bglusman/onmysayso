"""Household room-announcement skill, policy decision, rate limiter, and form parser."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, NamedTuple, Protocol

from onmysayso_tools.form import Ask, Executed, Field, FieldLimits, FieldType, Form, FormContext, FormStore, FormTurnCall, FormTurnOutcome, HandOn, OpenForm, parse_duration_text
from onmysayso_tools.spoken_words import without_stutter
from onmysayso_tools.skill_spec import Asker, PolicyLimit, Skill, SkillLlm, SkillResult, SkillStatus
from onmysayso_voice.speakerid.access import Cap

ANNOUNCE_DECISION, DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE, ANNOUNCE_TTL_S, _RATE_WINDOW_S = "announce", 200, 5, 120.0, 60.0
_EVERYBODY = frozenset({"everybody", "everyone", "every room", "each room", "all rooms", "all the rooms", "all of the rooms", "everybody in the house", "everyone in the house",
                        "whole house", "the whole house", "entire house", "the entire house", "whole family", "the whole family"})
_WEAK_ALL = frozenset({"all", "house", "the house", "the family", "family"})  # as often the first word of something else: "the family calendar"
_ALL_WORDS = _EVERYBODY | _WEAK_ALL
_CHILDREN_WORDS = frozenset({"the kids", "kids", "the children", "children", "all the kids", "all kids", "all of the kids", "all the children", "all of the children",
                             "every kid", "every child", "both kids", "both children", "both of the kids", "my kids", "our kids", "my children", "our children"})
_UNCLEAR_TARGETS = frozenset({"them", "someone", "somebody", "anyone", "anybody", "the room", "that room", "this room", "over there", "him", "her"})
# People we know no list of. Whom that means is asked, never guessed.
_GROUP_RE = re.compile(r"^(?:only\s+|just\s+)?(?:all\s+)?(?:the\s+|my\s+|our\s+)?(?:(?:other\s+)?(?:grown[- ]?ups?|adults?|parents|teens|teenagers?|boys?|girls?|guests?|visitors?|men|women|"
                       r"others?|other\s+(?:rooms?|people)|rest(?:\s+of\s+(?:the\s+|us\b).*)?|babies|toddlers?|neighbou?rs))$"
                       r"|^(?:everyone|everybody)\s+(?:else|who|that|but|except|not|upstairs|downstairs|outside|inside|here|there|home|at|in|on|with|from)\b.*$"
                       r"|^(?:whoever|whomever|whichever|anyone|anybody|those|people|all\s+(?:of\s+)?(?:those|them|us|you))\b.*$", re.I)
_PLACE_WORDS = frozenset({"upstairs", "downstairs", "outside", "inside", "garden", "yard", "backyard", "basement", "attic", "garage"})
_NON_TARGETS = frozenset({"me", "us", "you", "yourself", "it", "this", "that", "a", "an", "the", "my", "our", "your", "story", "joke", "fact", "time", "date", "weather", "news", "secret", "truth", "lie", "difference", "about", "how", "what", "when", "where", "why", "who", "which", "whether", "if", "alexa", "siri", "google", "spotify", "assistant", "computer", "phone", "timer", "alarm"})
_LEAD = r"(?:(?:please|hey|hi|ok|okay|and|then|also|now|can\s+you|could\s+you|would\s+you|will\s+you|just|go\s+and)[ ,]+)*"
_NEGATION = re.compile(r"^\s*" + _LEAD + r"(?:don't|do\s+not|didn't|never|stop|cancel|not|no)\b", re.I)
_QUESTION = re.compile(r"^\s*(?:what|when|where|why|who|how|did|do|does|is|are|was|were|have|has)\b", re.I)
_POSS_HINTS = ("his room", "her room", "their room", "his bedroom", "her bedroom", "their bedroom", "his office", "her office", "their office", "his study", "her study", "their study")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029]+")
_DEVICE_HEAD_RE = re.compile(r"^(?:lights?|lamps?|tvs?|television|fan|thermostat|heaters?|locks?|doors?|blinds?|curtains?|music|radio|alarms?|timers?|heating|ac|cameras?|plugs?|switches?)\b", re.I)
_ASK_IF_RE = re.compile(r"^(?P<c>if|whether)\s+(?P<s>he's|she's|he\s+is|she\s+is|they're|they\s+are|he|she|they)\s+(?P<v>(?:(?:hasn't|has|wasn't|was|doesn't|does|can't|can|couldn't|could|won't|will|wouldn't|would|should|may|might|must|didn't|did|hadn't|had)\s+)?)(?P<t>.*)$", re.I)
_PRON_MAP = {"he": r"\b(?:he|him|his|himself)\b", "she": r"\b(?:she|her|hers|herself)\b", "they": r"\b(?:they|them|their|theirs|themselves)\b"}
_VERB_2P = {"has": "have", "hasn't": "haven't", "was": "were", "wasn't": "weren't", "does": "do", "doesn't": "don't"}
_SPEAKER_MEDIA_RE = re.compile(r"^to\s+(?:turn|mute|unmute|pause|stop|play|skip|lower|raise|set)\b", re.I)
_HOW = r"(?:(?:only|just|quietly|softly|silently|loudly|privately|secretly|discreetly)\s+)"
_TARGET_VERB_RE = re.compile(rf"(?P<verb>tell|let|ask|(?:announce|broadcast|say|shout|whisper)\s+(?P<how>{_HOW}*)(?P<prep>to|in|on|at|for|over|through)|shout|whisper)\s+(?P<rest>.+)$", re.I)
_BARE_VERB_RE = re.compile(r"(?:announce(?:\s+something)?|make\s+an\s+announcement|i\s+have\s+an\s+announcement)[.!]?$", re.I)
_EXPLICIT_ALL_RE = re.compile(r"(?:(?P<made>make\s+an\s+announcement|announcement)(?:\s+that\b(?!')|\s*[:,])|(?:announce|broadcast)(?:\s+(?P<how>(?:quietly|softly|silently|loudly|privately|secretly|discreetly|only|just)\b))?(?P<sep>\s+that\b(?!')|\s*[:,]|(?=\s)))\s*(?P<body>.+)$", re.I)
_ANNOUNCE_START_RE = re.compile(_LEAD + r"(?:make\s+an\s+announcement|announcement\s*[:,]|announce\b|broadcast\b|tell\s+(?:everybody|everyone|all\s+rooms|every\s+room|the\s+whole\s+house|the\s+house|the\s+family|the\s+kids|the\s+children|them)\b|let\s+(?:everybody|everyone|the\s+family|the\s+kids|the\s+children|them)\s+know\b)", re.I)
_ALL_IN_RE = re.compile(r"^(?:everybody|everyone|anybody|anyone|all|all\s+of\s+(?:the\s+)?(?:kids|children|family)|(?:all\s+)?the\s+(?:kids|children|family)|people|whoever\s+is|whoever's)\s+(?:in|on|at)\s+(?P<place>.+)$", re.I)
_PERSON_IN_RE = re.compile(r"^(?P<who>.+?)\s+in\s+(?:(?P<poss>(?:his|her|their|[A-Za-z]+'s)\s+(?:room|bedroom|office|study))|(?:the\s+)?(?P<place>.+))$", re.I)
_THEIR_ROOM_RE = re.compile(r"^(?P<who>.+?)'s\s+(?:room|bedroom|office|study)$", re.I)
_KIDS_ROOM_RE = re.compile(r"^(?:kids|kids'|kid's|children's|childrens|children)(?:\s+(?:room|bedroom|playroom))?$", re.I)
_HOUR = r"(?:(?:about|around|exactly)\s+)?(?:\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|half|quarter|a\s+quarter|noon|midday|midnight|sunrise|sunset|dawn|bedtime|dinner\s?time|lunch\s?time)\b)"
_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)days?"
_DAYPART = r"(?:morning|afternoon|evening|night|weekend|week|month|" + _DAY + r")"
# When, said beside whom to tell or before it. "Tomorrow is a holiday" is a message; "tomorrow that ..." and "tomorrow to ..." are not.
_WHEN = (r"(?:(?:at|by|around|before|after|from)\s+" + _HOUR + r"|in\s+(?:about\s+)?(?:an?|half\s+an?|\d+|[a-z]+(?:[ -][a-z]+){0,3}?)\s+(?:second|minute|hour|day|week)s?\b"
         r"|in\s+the\s+" + _DAYPART + r"\b|on\s+(?:the\s+)?" + _DAYPART + r"\b|(?:every|each)\s+(?:day|hour|weekday|" + _DAYPART + r")\b"
         r"|(?:after|before|until|once(?!\s+(?:more|again))|as\s+soon\s+as|unless)\s+\S+"
         r"|(?:when(?:ever)?|if|while)\s+(?!(?:you|you're|we|we're|any(?:one|body)|somebody|someone|did|do|does|is|are|was|were|will|can|should|has|have)\b)\S+)")
_LOOSE_WHEN = r"(?:(?:today|tonight|tomorrow|later|daily|this\s+" + _DAYPART + r"|next\s+" + _DAYPART + r")(?:\s+" + _DAYPART + r")?)"
_LATER_RE = re.compile(rf"^(?:{_WHEN}|{_LOOSE_WHEN}(?:\s+(?:that|to)\b|\s*[,:]|\s+{_WHEN}|\s*[.!]?$))", re.I)
_LATER_FIRST_RE = re.compile(rf"^{_LEAD}(?:{_WHEN}|{_LOOSE_WHEN}).*?[ ,]+(?={_LEAD}(?:tell|let|ask|announce|broadcast|make\s+an\s+announcement|say\s+(?:to|in|on)|shout)\b)", re.I)
_LATER_ALL_RE = re.compile(r"(?:announce|broadcast|make\s+an\s+announcement|shout)\s+(?P<rest>.+)$", re.I)
_ONLY_NOW = "I can only announce right away, not at a set time, so I haven't told anybody. You can put the time in the message: tell everybody that dinner is at six."
_NOT_WHEN = "I can only announce right away, not once something has happened, so I haven't told anybody."
_NOT_HOW = "I can't choose how loudly it is said, so I haven't told anybody."
_NOT_PRIVATE = "Whoever is in the room hears an announcement, so I can't tell one person alone, and I haven't told anybody."
_NOT_BOTH = "I can't announce something and do something else in one go, so I haven't done either. Please say them one after the other."
_ONE_AT_A_TIME = "I can only announce one message at a time, so I haven't told anybody. Please say them one after the other."
_WHOM, _WHAT = "Who should I tell?", "What would you like me to say?"
_LEAVE_OUT = "I can't leave anybody out of an announcement. Which room should I tell?"
_CLOSED = "Okay, nothing was announced."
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


def _tidy(text: str) -> str:
    return " ".join(_CTRL_RE.sub(" ", text).split())


def clean_body(text: str) -> str:
    s = _tidy(text)
    return s[5:].strip() if s.lower().startswith("that ") else s


def _decode_targets(scope: str, target: str) -> list[tuple[str, str]]:
    return [(s.strip(), v.strip()) for p in target.split("|") if ":" in p for s, v in (p.split(":", 1),)] if scope == "multi" else [(scope, target)]


def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{items[0]} and {items[1]}" if len(items) == 2 else ", ".join(items[:-1]) + f", and {items[-1]}"


def _room_label(room: str) -> str:
    """"the office", but "Tarin's room"."""
    return room[:1].upper() + room[1:] if re.match(r"^[^ ]+'s ", room) and not _KIDS_ROOM_RE.match(room) else f"the {room}"


def _target_label(scope: str, target: str) -> str:
    if scope == "multi":
        return _join_words([_target_label(s, v) for s, v in _decode_targets(scope, target)])
    return "everyone" if scope == "all" else "the kids" if scope == "children" else target.strip().capitalize() if scope == "person" else _room_label(target)


def format_announcement(body: str, *, sender_name: str | None, asking_room: str | None, target_scope: str = "", target: str = "", addressee: str = "") -> str:
    """What is said in the room. ``addressee``: one person whom it is for, though a room or everybody was named to reach them."""
    msg = _tidy(body)
    if msg and msg[-1] not in ".!?":
        msg += "."
    low, sender = msg.lower(), (sender_name or "").strip()
    name = (addressee or (target if target_scope == "person" else "")).strip().capitalize()
    prefix = f"From the {normalize_room(asking_room)}" if asking_room and asking_room.strip() else "Announcement"
    is_to, is_not_to, is_if = low.startswith("to "), low.startswith("not to "), low.startswith(("if ", "whether "))
    if is_to or is_not_to or is_if:
        clause = msg
        if is_if and name and (m := _ASK_IF_RE.match(msg)):
            subj, verb, tail = m.group("s").lower(), m.group("v").strip().lower(), m.group("t")
            if not re.search(_PRON_MAP["he" if subj.startswith("he") else "she" if subj.startswith("she") else "they"], tail, re.I):
                clause = f"{m.group('c')} you {_VERB_2P.get(verb, verb)} {tail}".strip() if verb else (f"{m.group('c')} you are {tail}".strip() if subj in ("he's", "she's", "he is", "she is", "they're", "they are") else msg)
        if sender and name:
            return f"{name}, {sender} asks {'' if is_if else 'you '}{clause}"
        if sender and target_scope:
            return f"{sender} asks {_target_label(target_scope, target)} {clause}"
        if is_to or is_not_to:
            return f"{prefix}: please {msg[3:] if is_to else 'do not ' + msg[7:]}"
        return f"{prefix}: {name + ', ' if name else ''}{clause}"
    called = f"{name}, " if addressee else ""
    return f"{called}{sender} says: {msg}" if sender else f"{prefix}: {called}{msg}"


def refusal_text(reason: str, outcome: AnnounceOutcome) -> str:
    if reason == "too_long":
        return f"That announcement is too long. Please keep it under {outcome.max_chars} characters."
    if reason == "rate_limited":
        return f"You've reached the limit of {outcome.max_per_minute} announcements a minute."
    return _REFUSALS.get(reason, "I couldn't check announcement policy, so nothing was sent.")


def format_delivery_summary(*, delivered: list[str], queued: list[str], unreachable: list[str], skipped: list[tuple[str, str]], lost: list[str] | None = None,
                            refused: list[str] | None = None, beside: list[str] | None = None) -> str:
    """What the asker is told: a room was told only when it began to play there."""
    def names(rooms: list[str]) -> str:
        return _join_words([_room_label(r) for r in rooms])

    parts = [f"Told {names(delivered)}."] if delivered else []
    if queued:
        parts.append(f"I'll tell {names(queued)} as soon as {'it is' if len(queued) == 1 else 'they are'} free.".replace("it is", "it's").replace("they are", "they're"))
    if unreachable:
        parts.append(f"Couldn't reach {names(unreachable)}.")
    for room, reason in skipped:
        why = "quiet hours" if reason == "quiet_hours" else "announcements are off" if reason == "never_room" else reason.replace("_", " ")
        parts.append(f"Skipped {_room_label(room)} ({why}).")
    if refused:
        parts.append(f"It couldn't be played in {names(refused)}.")
    if beside:
        parts.append(f"{_join_words(beside)} {'is' if len(beside) == 1 else 'are'} here with you.")
    if lost:
        parts.append(f"I don't know where {_join_words(lost)} {'is' if len(lost) == 1 and lost[0] != 'the kids' else 'are'}.")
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
    asking_device_id: str
    room_aliases: Mapping[str, str]
    child_people: frozenset[str]

    def decide(self, facts: AnnounceFacts) -> AnnounceOutcome: ...
    def recent_count(self, person: str) -> int: ...
    def record(self, person: str) -> None: ...
    def connected_clients(self) -> list[tuple[str, Any, str]]:
        """(device, connection, room) of every satellite there is now, the asker's own too."""
        ...

    def known_connected_rooms(self) -> frozenset[str]:
        """Rooms with a satellite, also while it is away."""
        ...

    def heard_in(self, person: str) -> tuple[str, str] | None:
        """(device, room) where this person's voice was recognized in the last few minutes."""
        ...

    def own_places(self, people: frozenset[str]) -> list[tuple[str, str]]:
        """(device, room) of the satellites that only these people have an account on."""
        ...

    def queue_to(self, device_id: str, conn: Any, room: str, text: str, *, carried: bool) -> Callable[[float], bool | None]:
        """Send it there. What is returned waits up to so many seconds and says whether it has begun to play; None: it was dropped."""
        ...

    def now(self) -> datetime: ...


READ_BACK = "read_back"  # the reason of a result that asks whether to say it
WHERE = "where"  # the reason of a result that asks where somebody is
BEGAN_WAIT_S = 2.0  # so long the answer waits to hear that it is being said; then it is only promised


class ReadBack(str):
    """The question whether to say something, with what a yes is a yes to."""

    agreed: Mapping[str, Any]


def _names_room_of(person: str, room: str) -> bool:
    """"Ed's room" is Ed's; the bedroom and Fred's room are not."""
    m = _THEIR_ROOM_RE.match(normalize_room(room))
    return m is not None and m.group("who") == person


class _KnownSender(str):
    """Whose words they are, as the core knew it. A type of its own: what a chat model writes into a tool call is a plain ``str``."""


class _Agreed(dict[str, Any]):
    """What was read back, and in which rooms. Likewise never what a chat model wrote."""


def run_announce(args: Mapping[str, Any], host: AnnounceHost) -> SkillResult:
    """Find the rooms that were meant, ask the policy about each of them, and say it there."""
    body = _tidy(str(args.get("message") or ""))
    if not body:
        return SkillResult(SkillStatus.FAILED, _WHAT)
    scope, target, room_hint = str(args.get("target_scope") or "").strip().lower(), str(args.get("target") or "").strip(), str(args.get("room_hint") or "").strip()
    addressee = str(args.get("addressee") or "").strip()
    asking = normalize_room(host.asking_room) if host.asking_room else ""
    here = (host.asking_device_id, asking)
    now, recent = host.now(), host.recent_count(host.rate_key)

    def same_room(a: str, b: str) -> bool:
        return bool(a) and resolve_room(a, host.room_aliases) == resolve_room(b, host.room_aliases)

    def judge(room: str) -> AnnounceOutcome:
        out = host.decide(AnnounceFacts(host.speaker_profile, host.speaker_guest, host.speaker_lowered, host.speaker_voice_known, host.perhaps_the_tv, host.private_turn,
                                        asking or None, room, same_room(asking, room), scope, now.hour, now.minute, recent, len(body)))
        if not out.allow:
            return out
        if len(body) > out.max_chars:
            return replace(out, allow=False, reason="too_long")
        return replace(out, allow=False, reason="rate_limited") if recent >= out.max_per_minute else out

    # A satellite has a connection for each account of its people, and speaks what any of them is sent: one is enough, an idle one first.
    clients = {(dev, normalize_room(room)): conn for dev, conn, room in sorted(host.connected_clients(), key=lambda c: getattr(c[1], "busy", False), reverse=True)}
    chosen: dict[tuple[str, str], None] = {}
    unreachable: list[str] = []
    lost: list[str] = []  # people we cannot say the place of
    beside: list[str] = []  # people who were heard where the asker is

    def go_to(room: str) -> None:
        found = [place for place in clients if same_room(place[1], room)]
        chosen.update(dict.fromkeys(found))
        if not found and (canon := resolve_room(room, host.room_aliases)) not in unreachable:
            unreachable.append(canon)

    def their_places(person: str, *, their_room: bool = False) -> list[tuple[str, str]]:
        """Where ``person`` is known to be: where their voice was heard last, else at a satellite that is theirs alone."""
        if not their_room and (heard := host.heard_in(person)) is not None:
            return [heard]
        rooms = {r for _, r in clients} | {normalize_room(r) for r in host.known_connected_rooms()}
        named = [p for p in clients if _names_room_of(person, p[1])] or [("", r) for r in sorted(rooms) if _names_room_of(person, r)]
        return named or host.own_places(frozenset({person}))

    def go_to_person(person: str, hint: str = "") -> bool:
        if hint and _names_room_of(person, hint) is False and hint not in _POSS_HINTS:
            go_to(hint)
            return True
        places = [(d, normalize_room(r)) for d, r in their_places(person, their_room=bool(hint))]
        for place in places:
            if place == here:
                beside.append(person.capitalize())
            elif place in clients:
                chosen[place] = None
            elif place[1] not in unreachable:
                unreachable.append(place[1])
        return bool(places)

    for kind, value in _decode_targets(scope, target):
        if kind == "all":
            chosen.update(dict.fromkeys(place for place in clients if place != here))
            reached = {resolve_room(r, host.room_aliases) for _, r in clients}
            away = {resolve_room(r, host.room_aliases) for r in host.known_connected_rooms() if r} - reached - {resolve_room(asking, host.room_aliases)}
            unreachable.extend(sorted(away))
        elif kind == "room":
            go_to(value)
        elif kind == "person":
            if not go_to_person(value.lower(), room_hint.lower()):
                lost.append(value.capitalize())
        elif kind == "children":
            shared = {(d, normalize_room(r)) for d, r in host.own_places(host.child_people)}
            theirs = [p for p in clients if (_KIDS_ROOM_RE.match(p[1]) or p in shared) and p != here]
            chosen.update(dict.fromkeys(theirs))
            away_kids = [c.capitalize() for c in sorted(host.child_people) if not go_to_person(c)]
            if not theirs:
                lost.extend(["the kids"] if len(away_kids) == len(host.child_people) else away_kids)

    judged = {place: judge(place[1]) for place in chosen}
    refused = [out for out in judged.values() if not out.allow]
    if not judged and not (gate := judge("")).allow:
        return SkillResult(SkillStatus.REFUSED, refusal_text(gate.reason, gate), reason=gate.reason)
    if refused and (len({out.reason for out in refused}) == 1 and len(refused) == len(judged) or any(out.reason == "guest_other_room" for out in refused)):
        first = next((out for out in refused if out.reason == "guest_other_room"), refused[0])
        return SkillResult(SkillStatus.REFUSED, refusal_text(first.reason, first), reason=first.reason)
    if not judged and not unreachable:
        if beside:
            who = _join_words(beside)
            return SkillResult(SkillStatus.FAILED, f"I last heard {who} here in {_room_label(asking)}. Which other room should I tell, or everybody?", reason=WHERE)
        if lost:
            who = _join_words(lost)
            return SkillResult(SkillStatus.FAILED, f"I don't know where {who} {'is' if len(lost) == 1 and lost[0] != 'the kids' else 'are'}. Which room should I tell, or everybody?", reason=WHERE)

    # Whose words they are was known when they were said; a short yes is too short to know a voice by.
    agreed: Mapping[str, Any] = given if isinstance(given := args.get("agreed"), _Agreed) else {}
    sender = (str(known) if isinstance(known := args.get("sender"), _KnownSender) else "") or (host.sender_name if host.speaker_voice_known else None)
    spoken = str(agreed.get("spoken") or "") or format_announcement(body, sender_name=sender, asking_room=asking, target_scope=scope, target=target, addressee=addressee)
    skipped = list(dict.fromkeys((room, out.reason) for (_, room), out in judged.items() if not out.allow))
    if args.get("read_back"):
        rooms = list(dict.fromkeys(_room_label(room) for (_, room), out in judged.items() if out.allow))
        if rooms and sorted(agreed.get("rooms") or ()) != sorted(rooms):  # also when a yes was for other rooms than those there are now
            question = ReadBack(f"I'd say in {_join_words(rooms)}: \"{spoken}\" Shall I?")
            question.agreed = {"agreed": _Agreed(spoken=spoken, rooms=tuple(rooms)), "sender": _KnownSender(sender or "")}
            return SkillResult(SkillStatus.FAILED, question, reason=READ_BACK)
    sent = [(room, host.queue_to(dev, clients[dev, room], room, spoken, carried=bool(agreed.get("spoken")))) for (dev, room), out in judged.items() if out.allow]
    if sent:
        host.record(host.rate_key)
    until = time.monotonic() + BEGAN_WAIT_S
    began: dict[str, bool | None] = {}
    for room, wait in sent:  # of several satellites in a room, the one that has not begun counts
        states = (wait(max(0.0, until - time.monotonic())), began.get(room, True))
        began[room] = None if None in states else all(states)
    summary = format_delivery_summary(delivered=[r for r, now_said in began.items() if now_said], queued=[r for r, now_said in began.items() if now_said is False],
                                      unreachable=unreachable, skipped=skipped, lost=lost,
                                      refused=[r for r, now_said in began.items() if now_said is None], beside=beside)
    return SkillResult(SkillStatus.OK if any(v is not None for v in began.values()) else SkillStatus.FAILED, summary)


@dataclass(frozen=True)
class House:
    """The names a sentence may use for a place or a person."""

    rooms: frozenset[str] = frozenset()
    people: frozenset[str] = frozenset()
    aliases: Mapping[str, str] = field(default_factory=dict)

    def has_room(self, name: str) -> bool:
        return name in self.rooms or resolve_room(name, self.aliases) in self.rooms


class Said(NamedTuple):
    """What a sentence asks for. ``scope``: all, children, room, person, multi; ``unclear`` (whom it is for has to be asked), ``except``
    (somebody is to be left out) or ``refuse`` (``target`` is the sentence that says why not). ``body`` empty: what to say is still open."""

    scope: str
    target: str = ""
    room_hint: str = ""
    body: str = ""


class _Who(NamedTuple):
    scope: str
    target: str = ""
    room_hint: str = ""


def _house_of(ctx: FormContext) -> House:
    aliases = ctx.extra.get("room_aliases")
    alias_map: Mapping[str, str] = aliases if isinstance(aliases, Mapping) else {}
    raw_rooms, raw_people = ctx.extra.get("known_rooms"), ctx.extra.get("known_people")
    rooms = frozenset(normalize_room(r) for r in (raw_rooms if isinstance(raw_rooms, (set, frozenset, list, tuple)) else ()) if r) | {normalize_room(x) for pair in alias_map.items() for x in pair}
    people = frozenset(str(p).strip().lower() for p in (raw_people if isinstance(raw_people, (set, frozenset, list, tuple)) else ()) if p)
    return House(rooms, people, alias_map)


# ------------------------------------------------------------------ whom it is for


def _one_target(raw: str, house: House) -> _Who | None:
    norm = normalize_room(raw.rstrip(":,.!").strip())
    if (sp := re.sub(r"\s+speakers?$", "", norm)) != norm and house.has_room(sp) and sp not in house.people:
        return _Who("room", resolve_room(sp, house.aliases))
    if not norm:
        return None
    if norm in _ALL_WORDS or f"the {norm}" in _ALL_WORDS:
        return _Who("all")
    if norm in _CHILDREN_WORDS:
        return _Who("children")
    if norm in _UNCLEAR_TARGETS or f"the {norm}" in _UNCLEAR_TARGETS:
        return _Who("unclear", norm)
    in_room, in_person = house.has_room(norm), norm in house.people
    if in_room and in_person and not re.match(r"^\s*the\s", raw, re.I):  # "the den" is a room, "den" may be Den
        return _Who("unclear", norm)
    if in_room:
        return _Who("room", resolve_room(norm, house.aliases))
    if in_person:
        return _Who("person", norm)
    if (own := _THEIR_ROOM_RE.match(norm)) and own.group("who") in house.people:
        return _Who("person", own.group("who"), norm)
    if (rm := _PERSON_IN_RE.match(norm)) and (who := rm.group("who").strip()) in house.people:
        if rm.group("poss"):
            hint = normalize_room(rm.group("poss"))
            return _Who("person", who, hint) if hint in _POSS_HINTS or hint.startswith(f"{who}'s ") else _Who("room", resolve_room(hint, house.aliases)) if house.has_room(hint) else _Who("unclear", norm)
        place = normalize_room(rm.group("place"))
        return _Who("person", who, resolve_room(place, house.aliases)) if house.has_room(place) else _Who("unclear", norm)
    if _GROUP_RE.match(norm) or _GROUP_RE.match(raw.strip()):
        return _Who("unclear", norm)
    return None if norm.split()[0] in _NON_TARGETS or norm not in _PLACE_WORDS else _Who("unclear", norm)


def _who(raw: str, house: House) -> _Who | None:
    """Whom a phrase names, to its last word; ``unclear`` when it names somebody we cannot place; None when it names nobody."""
    span = re.sub(r"^(?:to|for)\s+", "", " ".join(raw.strip().rstrip(":,.!").split()), flags=re.I)
    if not span:
        return None
    if (m := re.match(r"^(?:only|just)\s+(.+)$", span, re.I)) is not None:
        inner = _who(m.group(1), house)
        # A room is a room; but one person alone cannot be told anything, others in the room hear it too.
        return inner if inner is None or inner.scope in ("room", "unclear") or (inner.scope == "multi" and "person:" not in inner.target) else _Who("refuse", _NOT_PRIVATE)
    if m := _ALL_IN_RE.match(span):
        sub = _who(m.group("place"), house)
        return sub if sub and (sub.scope in ("room", "all") or sub.scope == "person" and sub.room_hint or sub.scope == "multi" and "person:" not in sub.target) else _Who("unclear", span)
    if (one := _one_target(span, house)) is not None and one.scope != "unclear":
        return one
    parts = [p.strip() for p in re.split(r"\s*,\s*(?:and\s+(?:also\s+)?)?|\s+and\s+(?:also\s+)?", span, flags=re.I) if p.strip()]
    if len(parts) > 1:
        each = [_who(p, house) for p in parts]
        known = [w for w in each if w is not None and w.scope in ("room", "person", "children")]
        if len(known) == len(parts):
            # Somebody "in the office" is told in the office, and nowhere else.
            return _Who("multi", "|".join(f"room:{w.room_hint}" if w.room_hint and w.room_hint not in _POSS_HINTS and house.has_room(w.room_hint) else f"{w.scope}:{w.target}" for w in known))
        return _Who("unclear", span) if known or any(w is not None for w in each) else None
    return one


# ------------------------------------------------------------------ whether the rest is a message

_PERSONAL = frozenset({"i", "we", "you", "he", "she", "it", "they", "there", "this", "that", "these", "those"})
_SUBJECTS = _PERSONAL | frozenset({"everybody", "everyone", "somebody", "someone",
                       "nobody", "nothing", "something", "everything"})
_FINITE = frozenset("""is are was were am be isn't aren't wasn't weren't has have had hasn't haven't hadn't will won't would wouldn't can can't cannot could couldn't
    do don't does doesn't did didn't should shouldn't must mustn't may might shall gonna needs need wants want likes loves hates starts begins ends opens closes leaves
    arrives comes goes gets takes makes says looks smells sounds feels tastes works runs lands rings keeps stays sits stands lies lives knows thinks hopes means misses
    left came went got took made said ran rang began broke fell found lost won sent brought bought told saw heard knew thought felt kept slept woke ate drank drove flew
    grew threw wrote read hit cut put shut let burnt burst forgot gave hid held hurt led met paid quit rode rose sang sank shook shot sold spent spilt stole stuck swam
    tore understood wore leave start come go love hope think miss know""".split())
_COPULA_AFTER = frozenset("""ready here there done on over served back up home late early cold hot burnt burned finished starting arriving leaving coming going getting not almost
    nearly now about in at open closed gone off out asleep awake sick broken full empty down away due just still already ringing burning boiling cooked fixed waiting""".split())
_CONTENT = frozenset("""story stories joke jokes riddle riddles fact facts poem poems song songs news weather forecast score scores result results temperature secret secrets truth lie
    lies fortune rhyme tale tales calendar schedule agenda winner answer definition recipe recipes name names rules something anything headlines trivia""".split())
# They end in "ed" and nothing has happened.
_NOT_PAST = frozenset("bed red shed sled hundred need feed speed seed weed deed greed breed indeed naked wicked sacred crowded".split())
_MEALS = r"(?:dinner|lunch|breakfast|supper|brunch|tea|bed|school|nap|snack|story|bath|play)"
_MEAL_RE = re.compile(rf"^(?:that\s+)?(?:it's\s+)?(?:{_MEALS}\s*time|dinner|lunch|breakfast|supper|brunch|tea|bedtime|time\s+(?:to|for)\s+.+|fire|help)(?:\s+(?:in|at)\s+.+)?$"
                      r"|^(?:\w+[ -]){1,3}(?:seconds?|minutes?|hours?)(?:\s+(?:left|to\s+go|until\s+.+))?$", re.I)
_OPENERS = frozenset("""please sorry hey hi hello ok okay yes no thanks today tonight tomorrow now soon later tea if when after before because in on at by until while once
    unless maybe and but so then guys everyone everybody kids dear welcome congratulations""".split())


def _tokens(text: str) -> list[str]:
    return [t for t in (w.strip(".,!?;:\"").lower() for w in text.split()) if t]


def _contracted(tok: str) -> bool:
    return re.fullmatch(r"(?:i|we|you|he|she|it|they|there|that|who|what)'(?:s|re|m|ll|ve|d)|i'm", tok) is not None


def _is_verb(toks: list[str], i: int) -> bool:
    tok = toks[i]
    if _contracted(tok):  # "we're": its own subject
        return False
    if tok in _FINITE or tok.endswith("n't"):
        return True
    if tok.endswith("'s") or tok.endswith("'ll") or tok.endswith("'re"):  # "dinner's ready", but "Kael's birthday"
        return not tok.endswith("'s") or (i + 1 < len(toks) and (toks[i + 1] in _COPULA_AFTER or toks[i + 1].endswith("ing")))
    return tok.endswith("ed") and tok not in _NOT_PAST and i > 0 and toks[i - 1] not in ("the", "a", "an", "my", "our", "your", "his", "her")


def _is_clause(text: str) -> bool:
    """Somebody or something does or is something: "dinner is ready", "we leave at six". Not "the jokes you know" or "the winner of the match"."""
    toks = _tokens(text)
    if not toks:
        return False
    if _contracted(toks[0]) or toks[0] in _PERSONAL or toks[0] in _OPENERS:
        return len(toks) > 1
    for i in range(1, len(toks)):
        if toks[i] in ("that", "which", "who", "whose", "where", "when", "about") or toks[i] in _SUBJECTS or _contracted(toks[i]):
            return False  # "... you know", "... I'm late": the words before it are no subject of ours
        if _is_verb(toks, i):
            return True
    return len(toks) > 1 and _is_verb(toks, 0) and toks[0].endswith("'s")


def _is_other_noun(rest: str) -> bool:
    """The words after a room or a group go on with its name: "the kitchen staff to stop", "the family doctor I'm late"."""
    toks = _tokens(rest)
    if not toks or toks[0] in _OPENERS or toks[0] in _SUBJECTS or _contracted(toks[0]) or toks[0] in ("to", "not", "time", "ready", "nothing", "the", "a", "an", "my", "our", "your", "no"):
        return False
    for i, tok in enumerate(toks[:5]):
        if i and toks[i - 1] == "and":  # "Kael and I will be back"
            continue
        if i and (tok == "to" or tok in _SUBJECTS or _contracted(tok)):
            return True
        if _is_verb(toks, i):
            return False
    return False


def _asks_for_content(rest: str) -> bool:
    """Something the assistant is to know or make up: "a joke", "today's weather", "about whales". Not a message of somebody's."""
    toks = _tokens(rest)
    if not toks or toks[0] in ("about", "what", "what's", "who", "who's", "whose", "why", "how", "how's", "which", "where", "where's"):
        return bool(toks)
    if toks[0] in ("to", "not") or _is_clause(rest) or _MEAL_RE.match(rest.strip(" .!")):
        return False
    if any(t in _CONTENT for t in toks):
        return True
    named = toks[0] in ("a", "an", "the", "some", "his", "her", "my", "our", "all") or toks[0].endswith("'s") or toks[0].endswith("s'")
    return named and (len(toks) <= 3 or any(t in ("of", "for", "in", "from") for t in toks[2:4]))


# ------------------------------------------------------------------ limits: what is not part of the message

_QUIET_WORDS = r"(?:quietly|softly|silently|loudly)"
_ALONE_WORDS = r"(?:privately|secretly|discreetly|confidentially|personally|alone|in\s+(?:private|secret|confidence))"
_THEY = r"(?:he|she|they|everybody|everyone|someone|somebody|nobody|the\s+(?:kids|children|others|guests))"
_LEFT_OUT_HEAD = re.compile(r"^(?:except(?:ing)?|but|excluding|besides|apart\s+from|aside\s+from|other\s+than|instead\s+of|rather\s+than|and\s+not|not(?!\s+(?:to|a|an|the|much|many|yet|now|today|tonight|tomorrow)\b)|without)\b", re.I)
_WHO_HEAD = re.compile(r"^(?:who|whom|whose|which|whoever|who's|that\s+(?:is|are|isn't|aren't|was|has|have|lives?|wants?|can|does|doesn't|don't|do)\b|and\b|or\b|else\b|"
                       r"(?:only|just)\s+(?:that|to|in|on|at|if|for|the\s+\S+\s+that)\b|(?:in|on|at|near|with|without|upstairs|downstairs|outside|inside)\b(?!\s+(?:case|fact|short|time)\b)|"
                       r"by\b(?!\s+the\s+way\b)|here\b(?!'|\s+(?:is|are|comes?|we)\b)|there\b(?!'|\s+(?:is|are|was|were|will|has|have|isn't|aren't|might|may|could|should)\b))", re.I)
_LEFT_OUT_TAIL = re.compile(r"(?:^|[ ,]+)(?:and\s+|but\s+)?(?P<how>except(?:ing)?(?:\s+for)?|excluding|apart\s+from|aside\s+from|other\s+than|besides)\s+(?P<whom>.+)$", re.I)
_NOT_TAIL = re.compile(r"(?:^|[ ,]+)(?:but\s+not|and\s+not|(?:just\s+|only\s+)?not)\s+(?P<whom>(?!to\s+[a-z]+(?:\s|$)).+)$", re.I)
_BUT_TAIL = re.compile(r"[ ,]+but\s+(?P<whom>.+)$", re.I)
_DONT_TELL = re.compile(r"(?:^|[ ,.]+)(?:and\s+|but\s+|so\s+)?(?:please\s+)?(?:(?:don't|do\s+not|never)\s+(?:tell|say|mention|inform|let\s+(?:\S+\s+){1,4}?(?:know|hear|see|find|notice))|without\s+(?:telling|letting)|keep\s+(?:it|this|that)\s+(?:a\s+)?(?:secret|quiet|from))\b.*$", re.I)
_ONLY_TAIL = re.compile(r"[ ,]+(?:only|just)\s+(?P<whom>(?:to|in|for|at)\s+.+|.+)$", re.I)
_WHEN_TAIL = re.compile(r"[ ,]+(?:when(?:ever)?|once|as\s+soon\s+as|if|after|before|until|unless|while)\s+(?P<who>\S+?)(?:'s|\s+(?:is|are|has|have|gets?|comes?|arrives?|returns?|wakes?|leaves?))(?=\s|$).*$", re.I)
_TO_TAIL = re.compile(r"^(?P<kept>.*\S)[ ,]+(?P<prep>to|in|on|at)\s+(?P<whom>[^ ]+(?:\s+[^ ]+){0,9})$", re.I)
_MOVES = re.compile(r"(?:\b(?:come|comes|coming|came|go|goes|going|gone|went|get|gets|getting|got|head|heading|move|moved|moving|walk|walking|run|running|ran|return|returned|back|over|down|up|way|"
                    r"welcome|close|closer|next|due|thanks|listen|listening|talk|talking|belongs?|according|bring|brought|take|took|taking|sent|send|leads?|drive|driving|fly|flying|trip|"
                    r"invited|added|attached|nice|kind|similar)(?:\s+\S+){0,2}|\bto\b.*)$", re.I)
_AND_DO = re.compile(r"[ ,]+(?:and\s+)(?:then\s+|also\s+|please\s+)*(?:tell|let|ask|turn|switch|dim|set|play|pause|resume|start|remind|lock|unlock|open|close|add|cancel|mute|unmute)\b.*$", re.I)


def _names_somebody(phrase: str, house: House) -> _Who | None:
    """Whom a phrase at the end of a sentence names, also with "in", "to" or "for" before it."""
    name = re.sub(r"^(?:(?:to|in|on|at|for|with|near)\s+)", "", phrase.strip(" .!"), flags=re.I)
    return _who(name, house) or _who(re.sub(r"\s+room$", "", name, flags=re.I), house)


def _split_that(text: str) -> str:
    """The message after "that" or a colon, when somebody was described first ("... the grown-ups that dinner is ready")."""
    m = re.search(r"(?:\s+that\s+(?!(?:is|are|isn't|aren't|was|has|have|lives?|wants?)\b)|\s*:\s*|\s+(?=to\s+[a-z]))(?P<b>.+)$", text, re.I)
    return clean_body(m.group("b")) if m else ""


def _limits(who: _Who, body: str, house: House, *, named: bool) -> Said | None:
    """A limit inside or behind the message. ``named``: it was said first whom the message is for. None: every word belongs to the message."""
    is_to, wide = re.match(r"^(?:not\s+)?to\s", body, re.I) is not None, who.scope in ("all", "children", "multi")
    out = Said("except", "", "", "")
    for m in _TWO_MESSAGES.finditer(body):  # "to be quiet and the office that lunch is ready"; "to come down and tell Maya ..." is for one of them
        if not (is_to and m.group("verb")) and _who(m.group("whom"), house) is not None:
            return Said("refuse", _ONE_AT_A_TIME)
    if m := _DONT_TELL.search(body):
        if m.start() > 0 or who.scope != "person":  # "tell Kael: don't tell anybody" is for Kael
            return out._replace(body=clean_body(body[:m.start()]))
    if (m := _LEFT_OUT_TAIL.search(body)) and (wide or _names_somebody(m.group("whom"), house) is not None):
        return out._replace(body=clean_body(body[:m.start()]))
    if (m := _NOT_TAIL.search(body)) and m.start() > 0 and (_names_somebody(m.group("whom"), house) is not None or (wide and re.match(r"[ ,]*(?:but|and)\b", m.group(0), re.I) and (len(m.group("whom").split()) <= 3 or re.match(r"^(?:in|to|for|at|on|with)\b", m.group("whom"), re.I)))):
        return out._replace(body=clean_body(body[:m.start()]))
    if (m := _BUT_TAIL.search(body)) and _names_somebody(m.group("whom"), house) is not None:
        kept = re.sub(r"[ ,]+(?:to|in)\s+(?:everybody|everyone|all|the\s+(?:house|family))$", "", body[:m.start()], flags=re.I)
        return out._replace(body=clean_body(kept))
    if (m := _ONLY_TAIL.search(body)) and _names_somebody(m.group("whom"), house) is not None:
        return Said("unclear", m.group("whom"), "", clean_body(body[:m.start()]))
    if not is_to:
        if m := re.search(rf"[ ,]+(?P<how>{_QUIET_WORDS}|{_ALONE_WORDS})$", body.rstrip(".!"), re.I):
            return Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, m.group("how"), re.I) else _NOT_PRIVATE)
        if re.search(r"\sonly$", body.rstrip(".!"), re.I):
            return Said("unclear", "", "", clean_body(re.sub(r"\s+only[.!]?$", "", body, flags=re.I)))
        if (m := _WHEN_TAIL.search(body)) and (re.fullmatch(_THEY, m.group("who"), re.I) or m.group("who").lower() in house.people):
            return Said("refuse", _NOT_WHEN)
        if _AND_DO.search(body):
            return Said("refuse", _NOT_BOTH)
        if not wide and (m := re.match(r"^(?P<kept>.+?)\s+and\s+(?:also\s+)?(?P<whom>.+)$", body, re.I)) and _is_clause(m.group("kept")):
            last = _tokens(m.group("kept"))[-1]
            if _names_somebody(m.group("whom"), house) is not None and last not in house.people and not house.has_room(last) and last not in ("with", "for", "from", "of", "and"):
                return Said("unclear", m.group("whom"), "", clean_body(m.group("kept")))
    if not named and (m := _TO_TAIL.match(body)):
        whom, prep, kept = _who(m.group("whom"), house), m.group("prep").lower(), m.group("kept")
        before = _tokens(kept)[-1] if _tokens(kept) else ""
        if prep == "to" and not _MOVES.search(kept):
            if whom is not None and whom.scope not in ("unclear", "refuse"):
                return Said(*whom, clean_body(kept))
            if whom is not None or re.match(r"^(?:the|my|our)\s+", m.group("whom"), re.I):
                return Said("unclear", m.group("whom"), "", clean_body(kept))
        elif prep != "to" and whom is not None and whom.scope in ("room", "multi", "unclear") and before not in ("is", "are", "was", "were", "be", "now", "still", "not", "out") and not before.endswith("'s"):
            if not _plainly_about_them(_marked(body, replace(house, rooms=house.rooms | {whom.target} if whom.target in _PLACE_WORDS else house.rooms))):
                return Said("unclear", m.group("whom"), "", clean_body(body))  # heard there, or being there? The words are kept
    return None


# ------------------------------------------------------------------ whether a message can go out unasked

# Whoever is named in a message to several people may be somebody it is about, or somebody it is not for, and there is no end to the ways
# of saying the second ("minus Maya", "so Maya doesn't hear", "Maya excluded"). So it is turned round: a few shapes are plainly statements
# about them, and with anything else what would be heard, and where, is read back first.
_GROUPS_RE = re.compile(r"\b(?:(?:all\s+)?(?:the|my|our|your)\s+)?(?:kids|kiddos|children|child|adults?|grown[- ]?ups?|parents|teens|teenagers?|boys|girls|guests?|visitors?|little\s+ones?|others)\b(?P<s>'s|')?", re.I)
_PAUSE = re.compile(r"[,;:()—–]|\s-\s|[.!?]\s+\S")
_LINKS = frozenset("""but not no never nobody none nothing without except only just though although however unless if so when whenever where wherever while until than minus
    or because since lest instead nor neither""".split())
_ASIDE = frozenset("up down over back out in by outside inside quickly me us away upstairs downstairs now along".split())
_THERE_PREP, _WITH_PREP = frozenset({"in", "at", "to", "from", "into", "near", "inside", "outside", "of"}), frozenset({"with", "for", "to", "at", "on", "after"})
_NOT_SO = re.compile(r"^(?:@P|@G)(?: and (?:@P|@G))* (?:isn't|aren't|is not|are not|wasn't|hasn't|haven't|didn't|can't|won't be) (?:home|here|there|back|coming|coming home|ready|up|in|well|feeling well|awake|asleep|done|hungry|"
                     r"finished|eating|eaten|eaten yet|here yet|home yet|back yet|ready yet|going|late|sick|joining us)(?: today| tonight| yet| tomorrow)?$")
_WHEN_YOU_SEE = re.compile(r"\b(?:when(?:ever)?|if|once|after|before|as\s+soon\s+as|(?:the\s+)?next\s+time)\s+you\s+(?:see|meet|catch|reach|find|hear|(?:next\s+)?(?:talk|speak)\s+(?:to|with)|run\s+into)\b", re.I)
_TWO_MESSAGES = re.compile(r"(?:\band|,)\s+(?:then\s+|also\s+)?(?:(?P<verb>tell|let|ask)\s+)?(?P<whom>\S+(?:\s+\S+){0,3}?)\s+(?:that|to|know)\b", re.I)


# Names that are words as well. Such a word is somebody only where a name can stand, or by its capital letter.
_ALSO_WORDS = frozenset("""will mark may rose hope grace joy faith dawn bill sue pat art rob jack frank ray ginger summer april june august ivy lily violet daisy olive pearl
    ruby amber chase hunter drew nick bob gene dean earl guy max sunny miles wade skip penny sandy holly heather iris jade crystal melody harmony angel star sky reed cliff glen
    forest river brook clay stone rusty buck chip carol harry pierce grant trip norm gay dick peg don wren robin jay page paige lane""".split())
_BASE_FORMS = frozenset("be have do don't need want leave start come go love hope think miss know read cut put shut let hit hurt burst".split())
_NAME_AFTER = frozenset("""tell ask let with without for from except minus but not about by around near behind keep leave skip bar help call catch see bring get only like than is
    nobody save count""".split())


def _stands_as_a_name(before: list[str], after: list[str]) -> bool:
    """Whether a name can stand between these words: "so will doesn't hear", "minus will", "will is here"; not "dinner will be ready", "the rose"."""
    prev, following = (before[-1].strip(",;:") if before else ""), (after[0].strip(",;:.") if after else "")
    if prev in ("the", "a", "an", "this", "these", "my", "your", "our", "his", "her"):
        return False
    if not following or before and before[-1][-1:] in ",;:" and after and after[0] in (",", "and"):
        return True
    if following.endswith("n't") or (following in _FINITE and following not in _BASE_FORMS) or following in ("aside", "too", "included", "first", "as", "already", "alone", "out", "off", "apart", "only", "though", "knowing", "hearing"):
        return True  # no helping verb stands before these
    if following.endswith("ed") and following not in _NOT_PAST and following != "need":
        return True
    return prev in _NAME_AFTER and following not in _BASE_FORMS


def _marked(body: str, house: House) -> str:
    """``body`` in lower case with @R for each room, @P for each person of the house and @G for a group of people."""
    s = " ".join(body.replace("’", "'").lower().split()).strip(" .!?")
    rooms = sorted({r for r in house.rooms | {normalize_room(a) for a in house.aliases} if r and not _GROUPS_RE.fullmatch(r)}, key=len, reverse=True)
    if rooms:
        s = re.sub(r"(?<![\w'@])(?:the\s+)?(?:" + "|".join(re.escape(r) for r in rooms) + r")(?![\w'])", "@R", s)
    if house.people:
        given = [w.strip(".,!?;:\"") for w in body.split()]
        cased = {w.lower() for i, w in enumerate(given) if i and w[:1].isupper() and not w.isupper()} if any(w.islower() for w in given) else set[str]()

        def person(m: re.Match[str]) -> str:
            if m.group("p") in _ALSO_WORDS and not m.group("s") and m.group("p") not in cased and not _stands_as_a_name(s[:m.start()].split(), s[m.end():].split()):
                return m.group(0)
            return "@P's" if m.group("s") else "@P"

        s = re.sub(r"(?<![\w'@])(?P<p>" + "|".join(re.escape(p) for p in sorted(house.people, key=len, reverse=True)) + r")(?P<s>'s|')?(?!\w)", person, s)
    return _GROUPS_RE.sub(lambda m: "@G's" if m.group("s") else "@G", s)


_HELPERS = frozenset({"to", "will", "can", "must", "should", "would", "may", "might", "could", "do", "does", "did", "gonna"})
_BEFORE_PARTICIPLE = frozenset("is are was were be been being has have had get gets got just already so very too still now really all almost nearly".split())
_JUST_THEN = frozenset({"just", "already", "finally", "now", "still", "also", "both"})


def _finite(toks: list[str], i: int) -> bool:
    if toks[i].startswith("@"):
        return False
    if i and (toks[i - 1] in _HELPERS or toks[i - 1].endswith("'ll")):  # "will be", "to pick"
        return False
    if i and toks[i].endswith("ed") and (toks[i - 1] in _BEFORE_PARTICIPLE or _contracted(toks[i - 1]) or toks[i - 1].endswith("'s")):  # "is tired", "got locked"
        return False
    return _is_verb(toks, i)


def _bare(toks: list[str]) -> bool:
    """Words that add nothing to be careful about: nobody named, no second statement, no turn of the sentence."""
    return not any(t.startswith("@") or t in _LINKS or t.endswith("n't") or _contracted(t) or _finite(toks, i) for i, t in enumerate(toks))


def _about_them(toks: list[str]) -> bool:
    """The sentence begins with them and says one thing about them: "Kael is home", "Maya won the race", "the kitchen light is broken"."""
    i = 0
    while True:
        if i >= len(toks) or not toks[i].startswith("@"):
            return False
        if toks[i].endswith("'s") and i + 1 < len(toks) and (toks[i + 1] in _COPULA_AFTER or toks[i + 1].endswith("ing")):  # "Maya's home"
            rest = toks[i + 1:]
            break
        owns = toks[i].endswith("'s") or toks[i] == "@R"
        i += 1
        if owns:
            while i < len(toks) and i <= 3 and not _finite(toks, i) and not toks[i].startswith("@") and toks[i] not in _LINKS:
                i += 1
        if i < len(toks) and toks[i] == "and":
            i += 1
            if toks[i:i + 1] != ["i"]:
                continue
            i += 1  # "Kael and I will be back"
        if i < len(toks) and toks[i] in _JUST_THEN:  # "Kael just got home"
            i += 1
        if i >= len(toks) or not _finite(toks, i) or toks[i].endswith("n't"):
            return False
        rest = toks[i + 2 if toks[i] in _HELPERS else i + 1:]  # "will be late": the helping verb and its verb are one
        if toks[i] in ("said", "says", "thinks", "hopes"):
            said = rest[1:] if rest[:1] == ["that"] else rest
            return len(said) <= 8 and not any(t.startswith("@") or t in _LINKS or t.endswith("n't") for t in said) and sum(_finite(said, j) for j in range(1, len(said))) <= 1
        break
    if rest and rest[-1] in ("@R", "@P") and len(rest) > 1 and rest[-2] in _THERE_PREP | {"with"}:
        rest = rest[:-2]
    return len(rest) <= 5 and _bare(rest)


def _in_a_place(toks: list[str]) -> bool:
    """"Dinner is in the kitchen", "there are cookies in the den", "we're going to the office", "come to the kitchen"."""
    if len(toks) >= 3 and toks[-2] == "at" and toks[-3] == "@R":  # "... at noon"
        toks = toks[:-2]
    elif toks[-1] in ("now", "today", "tonight", "tomorrow", "please"):
        toks = toks[:-1]
    if len(toks) < 3 or toks[-1] != "@R" or toks[-2] not in _THERE_PREP:
        return False
    toks = [t for t in toks[:-2] if t not in ("all", "still", "already", "now", "just", "please")]
    if toks[:1] == ["there's"] or (toks[:1] == ["there"] and toks[1:2] in (["is"], ["are"])):
        rest = toks[1:] if toks[0] == "there's" else toks[2:]
        return 1 <= len(rest) <= 5 and _bare(rest)
    if toks and _contracted(toks[0]):  # "I'll be in the office"
        return len(toks) <= 3 and _bare([t for t in toks[1:] if t != "be"])
    if toks and toks[0] in ("come", "go", "meet", "gather", "stay", "wait"):
        return len(toks) <= 2 and _bare(toks[1:])
    verb = next((i for i in range(1, len(toks)) if _finite(toks, i)), None)
    return verb is not None and verb <= 4 and not toks[verb].endswith("n't") and _bare(toks[:1] + toks[1:verb]) and len(after := [t for t in toks[verb + 1:] if t != "be"]) <= 1 and _bare(after)


def _to_do(toks: list[str]) -> bool:
    """"To clean up the kitchen", "to help Kael with the dishes", "to say happy birthday to Maya"."""
    at = next((i for i, t in enumerate(toks) if t.startswith("@")), 0)
    if at < 2 or toks[0] != "to" or not _bare(toks[at + 1:]) or len(toks) - at > 5:
        return False
    before, who = toks[2:at], toks[at]
    if who == "@R":
        return all(t in _ASIDE | _THERE_PREP | {"off"} for t in before) and len(before) <= 3
    if who.endswith("'s") or not before:
        return True
    return before[-1] in (("with", "to") if who == "@G" else _WITH_PREP) and len(before) <= 3 and _bare(before[:-1])


def _plainly_about_them(marked: str) -> bool:
    if _PAUSE.search(marked):
        return False
    toks = marked.split()
    if _NOT_SO.match(marked) or _about_them(toks) or _in_a_place(toks) or _to_do(toks):
        return True
    if re.fullmatch(r"(?:it's|it is) @P's \w+(?: time)?(?: today| tomorrow| tonight| now| soon)?|(?:it's|it is) @P's turn(?: to(?: [\w'-]+){1,4})?|(?:happy|merry) \w+(?: to)? @P", marked):
        return True
    if m := re.fullmatch(r"(?:the|a|your|my|our) \w+(?: \w+)? for @P (?P<rest>.+)", marked):  # "the parcel for Kael is here"
        rest = m.group("rest").split()
        return rest[0] in ("is", "are", "has", "came", "arrived") and len(rest) <= 4 and _bare(rest[1:])
    if m := re.fullmatch(r"(?:the|a|an|my|our|your) [\w-]+(?: [\w-]+)? (?:in|of|at|from) @R(?P<rest> .+)", marked):  # "the light in the attic is broken"
        rest = m.group("rest").split()
        return _finite(rest, 0) and not rest[0].endswith("n't") and len(rest) <= 5 and _bare(rest[1:])
    if m := re.fullmatch(r"(?:i'm|we're|i am|we are)(?: going to [\w-]+| gonna [\w-]+| [\w-]+ing)(?P<prep> up| to| with| for| after| over| from)? (?P<whom>@[PG])(?P<rest>(?: [\w'-]+){0,4})", marked):
        return (m.group("whom") == "@P" or m.group("prep") in (None, " up")) and _bare(m.group("rest").split())  # "I'm going to pick up Maya"
    m = re.fullmatch(r"(?:i'm|we're|i|we|i'll|we'll|i am|we are)(?P<do>(?: [\w'-]+){0,3}) (?P<prep>for|with|to|at) (?:@P|@R)(?: now| today| tonight| at \w+)?", marked)
    return m is not None and _bare(m.group("do").split())


def _checked(who: _Who, body: str, house: House) -> Said:
    """The message, or the limit in it. For one person nobody can be left out: then it is read back whole."""
    limited = _limits(who, body, house, named=True)
    return Said(*who, body) if limited is None or (limited.scope == "except" and who.scope == "person") else limited


# Somebody is meant to be left out, though nobody of the house is named.
_KEPT_FROM = re.compile(r"\b(?:he|she|they|nobody|no\s+one|birthday\s+\w+|little\s+ones?)\s+(?:\w+\s+){0,2}?(?:can't|cannot|can\s+not|mustn't|must\s+not|shouldn't|should\s+not|doesn't|does\s+not|don't|won't|isn't|aren't|is\s+not|may\s+not|not)"
                        r"\s+(?:\w+\s+){0,3}?(?:know|hear|notice|find\s+out|see|be\s+told|learn|listen)"
                        r"|\b(?:nobody|no\s+one)\s+(?:\w+\s+){0,3}?(?:know|hear|notice|find\s+out|be\s+told)\b"
                        r"|\bwithout\s+(?:\S+\s+){1,4}?(?:hearing|knowing|noticing|finding\s+out|seeing)\b|\b(?:between|among)\s+(?:us|you\s+and\s+me|ourselves)\b|\blittle\s+ears\b"
                        r"|\bbirthday\s+(?:girl|boy|child|kid)\b|\b(?:not|but|except|only|without|minus)\s+(?:for\s+)?(?:her|him|them|those)\b", re.I)


def _goes_on_describing(body: str) -> bool:
    """"(tell everybody) awake the cake is hidden", "older than ten the film starts": words about whom, before the message begins."""
    toks = _tokens(body)
    at = next((i for i, t in enumerate(toks[1:6], 1) if t in ("the", "a", "an", "my", "our", "your") and _is_clause(" ".join(toks[i:]))), 0)
    return at > 0 and toks[0] not in _OPENERS | _SUBJECTS | {"the", "a", "an", "my", "our", "your", "to", "not"} and not _contracted(toks[0]) and not any(_finite(toks, i) for i in range(at))


def _must_be_read_back(who: _Who, body: str, house: House) -> bool:
    """Whether to say first what would be heard and where, and to wait for a yes."""
    if _WHEN_YOU_SEE.search(body):
        return True
    marked = _marked(body, house)
    if who.scope != "person":
        return _goes_on_describing(body) or _KEPT_FROM.search(body) is not None or ("@" in marked and not _plainly_about_them(marked))
    if _limits(who, body, house, named=True) is not None:
        return True
    if "@" not in marked or _plainly_about_them(marked):
        return False
    # For one person: somebody else may well come up in it, but not beside words that could mean who may hear it.
    toks = re.findall(r"[\w@'-]+|[,;:]", marked)
    named = [i for i, t in enumerate(toks) if t.startswith("@")]
    if toks[0] in ("to", "not"):
        return any(toks[i - 1] in ("without", "minus", "except", "but", "not", "and") for i in named)
    return any(toks[i].endswith("'s") and toks[i + 1:i + 2] and toks[i + 1] in ("hearing", "earshot", "presence", "back", "knowledge", "speaker") or
               toks[i - 1] not in ("about", "for", "with", "to", "in", "at", "from", "of", "by", "on", "near") and i > 0 or
               {"without", "so", "unless", "minus", "except", "though", "out", "when", "where", "while", "if", ","} & set(toks[:i]) for i in named)


def _for(who: _Who, rest: str, house: House, *, verb: str) -> Said | None:
    """``rest``: everything after whom it is for."""
    rest = rest.strip()
    if who.scope == "refuse":
        return Said("refuse", who.target)
    if not rest.strip(" .!:,"):
        return Said(*who, "") if verb != "weak" else None
    marked = re.match(r"^(?:that\b(?!'|\s+(?:is|are|isn't|aren't|was|has|have|lives?|wants?|can|does|doesn't|don't|do)\b)|:|,)\s*", rest, re.I)
    head = rest if marked is None else rest[marked.end():]
    if m := re.match(r"^from\s+me\b\s*(?:that\b(?!')|:|,)?\s*(?=\S)", head, re.I):  # it says so by itself
        marked, head = marked or m, head[m.end():]
    if m := re.match(rf"^(?P<how>{_QUIET_WORDS}|{_ALONE_WORDS})\b[ ,]*", head, re.I):
        return Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, m.group("how"), re.I) else _NOT_PRIVATE)
    if marked is None or marked.group(0).strip() == ",":
        if _LEFT_OUT_HEAD.match(head):
            return Said("except", "", "", _split_that(head))
        if m := re.match(r"^only\s*(?:$|(?:that|to|if|when)\b)", head, re.I):
            return Said("refuse", _NOT_PRIVATE) if who.scope != "room" else _for(who, head[4:], house, verb=verb)
        if re.match(r"^who(?:'s|se|m)?\b", head, re.I) and not _split_that(head) and (who.scope != "all" or not re.match(r"^who(?:'s|\s+(?:is|isn't|are|aren't))\b", head, re.I)):
            return None  # "who called"
        if _WHO_HEAD.match(head):
            return Said("unclear", head, "", _split_that(head))
    if not marked and verb != "ask":
        if who.scope == "room" and _DEVICE_HEAD_RE.match(head):
            return None
        if (who.scope in ("room", "children") or verb == "weak") and _is_other_noun(head):
            return None
        if verb == "weak" and not re.match(r"^(?:not\s+)?to\s", head, re.I) and not _is_clause(head):
            return None
        if verb in ("tell", "let", "weak") and _asks_for_content(head):
            return None
    if marked and verb in ("tell", "let", "weak") and re.match(r"^(?:about|what|who|why|how|which|where)\b", head, re.I) and marked.group(0).strip() == ",":
        return None
    body = clean_body(head) if marked is None else _tidy(head)
    return _checked(who, body, house)


def _find_target(verb: str, rest: str, house: House) -> Said | None:
    """The longest beginning of ``rest`` that names somebody, and what follows it."""
    toks = rest.split()
    unclear: tuple[_Who, str] | None = None
    asked: tuple[_Who, str] | None = None
    for cut in range(min(12, len(toks)), 0, -1):
        span, after = " ".join(toks[:cut]), " ".join(toks[cut:])
        who = _who(span, house)
        if who is None:
            continue
        if who.scope == "unclear":
            if unclear is None or who.target in _UNCLEAR_TARGETS or cut == 1:
                unclear = (who, after if who.target in _UNCLEAR_TARGETS or who.target in _PLACE_WORDS else _split_that(rest))
            continue
        after_toks = _tokens(after)
        if after_toks and span[-1] not in ":," and _is_verb(after_toks, 0) and after_toks[0] not in ("let", "leave", "start", "come", "go", "put", "read", "cut", "shut", "need", "don't", "do", "hit", "love", "can", "have", "want", "be"):
            asked = asked or (who, after)
            continue  # "the kitchen, the office is closed": the last name belongs to the message
        if who.scope == "room" and re.search(r"\bspeakers?$", span, re.I) and _SPEAKER_MEDIA_RE.match(after):
            return None
        colon = ": " if span.endswith(":") else ""
        weak = who.scope == "all" and normalize_room(span.strip(" :,")) in {normalize_room(w) for w in _WEAK_ALL}
        weak = weak and (bool(after_toks) or not span.lower().startswith("the "))  # "tell the family" can only be the beginning of one
        return _for(who, colon + after, house, verb="weak" if weak and verb in ("tell", "let") else verb)
    if unclear is None:  # "tell the office is anybody there"
        return _for(asked[0], asked[1], house, verb="ask") if asked is not None else None
    who, after = unclear
    if who.target in _PLACE_WORDS and (_DEVICE_HEAD_RE.match(after) or _is_other_noun(after)):
        return None
    if who.target in _UNCLEAR_TARGETS:
        if re.match(r"^(?:in|on|at|except|but|who|else)\b", after, re.I) or not after:
            return Said("unclear", who.target)
        return None if _asks_for_content(after) else Said("unclear", who.target, "", clean_body(after))
    return Said("unclear", who.target, "", clean_body(after))


_VERB_AGAIN = re.compile(r"\b(tell|let|ask|announce|broadcast|say|shout)(?:,?\s+\1)+\b", re.I)


def _polite(text: str) -> str:
    """The sentence without "can you please", without the question mark that goes with it, and without what was begun twice."""
    s = _VERB_AGAIN.sub(r"\1", without_stutter(" ".join(text.replace("’", "'").split())))
    m = re.match(_LEAD, s, re.I)
    lead, rest = (s[:m.end()], s[m.end():]) if m else ("", s)
    return rest.rstrip("? ") if re.search(r"\b(?:can|could|would|will)\s+you\b", lead, re.I) else rest


def read_announcement(text: str, house: House) -> Said | None:
    """What the sentence asks to be announced, to whom; None when it asks for something else."""
    s = _polite(text)
    if not s or _NEGATION.match(s) or _QUESTION.match(s):
        return None
    if m := re.match(rf"^(?P<how>{_QUIET_WORDS}|{_ALONE_WORDS}|only)\s+(?=(?:tell|let|ask|announce|broadcast|say|shout)\b)", s, re.I):
        rest = read_announcement(s[m.end():], house)
        if rest is None or rest.scope in ("refuse", "except", "unclear") or (m.group("how").lower() == "only" and (rest.scope == "room" or rest.scope == "multi" and "person:" not in rest.target)):
            return rest
        return Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, m.group("how"), re.I) else _NOT_PRIVATE)
    if _BARE_VERB_RE.match(s):
        return Said("all")
    if m := _TARGET_VERB_RE.match(s):
        verb, rest, how, prep = m.group("verb").lower().split()[0], m.group("rest"), (m.group("how") or "").strip().lower(), (m.group("prep") or "").lower()
        if verb == "let":
            lm = re.match(r"^(?P<t>.+?)\s+know\b(?P<b>.*)$", rest, re.I)
            if not lm:
                return None
            who = _who(lm.group("t"), house)
            return None if who is None else Said("unclear", who.target, "", clean_body(lm.group("b").strip(" ,:"))) if who.scope == "unclear" else _for(who, lm.group("b"), house, verb="let")
        if verb == "ask":
            am = re.match(r"^(?P<t>.+?)\s+(?P<b>(?:if|whether|(?:not\s+)?to)\b.+)$", rest, re.I)
            who = _who(am.group("t"), house) if am else None
            if am is None or who is None or who.scope == "unclear":
                return None
            return Said("refuse", who.target) if who.scope == "refuse" else _checked(who, clean_body(am.group("b")), house)
        if verb == "tell":
            if h := re.match(rf"^(?:{_QUIET_WORDS}|{_ALONE_WORDS})\s+", rest, re.I):
                return _find_target(verb, rest[h.end():], house) and Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, h.group(0).strip(), re.I) else _NOT_PRIVATE)
            return _find_target(verb, rest, house)
        if how and re.search(_QUIET_WORDS + "|" + _ALONE_WORDS, how, re.I):
            return Said("refuse", _NOT_HOW if re.search(_QUIET_WORDS, how, re.I) else _NOT_PRIVATE)
        found = _find_target(verb, f"only {rest}" if re.search(r"\b(?:only|just)\b", how) else rest, house)
        if verb == "whisper":
            return Said("refuse", _NOT_HOW) if found else None
        if verb == "shout" and not prep:  # "shout hooray" is for the assistant; "shout upstairs" is for upstairs
            return found
        if found is None and verb in ("announce", "broadcast") and prep and (body := _split_that(rest)):
            return Said("unclear", rest, "", body)  # a place or a person we do not know
        return Said("unclear", found.target, "", found.body) if found and prep in ("for", "over", "through") else found
    if not (m := _EXPLICIT_ALL_RE.match(s)):
        return None
    how, body, everybody = (m.group("how") or "").lower(), clean_body(m.group("body")), _Who("all")
    if how and how not in ("only", "just"):
        return Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, how) else _NOT_PRIVATE)
    marked = bool(m.group("made")) or bool((m.group("sep") or "").strip())
    if _QUESTION.match(body) and not marked:
        return None
    limited = _limits(everybody, body, house, named=False)
    if limited is not None and limited.scope != "refuse" and not marked and not _is_clause(limited.body) and not _MEAL_RE.match(limited.body.strip(" .!")):
        return None
    if limited is None and not marked and not _is_clause(body) and not _MEAL_RE.match(body.strip(" .!")):
        return None  # "announce the winner of the match": there is nothing yet that could be said
    return limited or Said("all", "", "", body)


def _is_for_later(text: str, house: House) -> bool:
    """An announcement that names when it is to be made. Nothing here keeps it until then, so it must not be made now."""
    s = _polite(text)
    if _NEGATION.match(s):
        return False
    if first := _LATER_FIRST_RE.match(s):
        return read_announcement(s[first.end():], house) is not None
    if _QUESTION.match(s):
        return False
    if (m := _LATER_ALL_RE.match(s)) and _LATER_RE.match(m.group("rest")):
        return True
    if not (m := _TARGET_VERB_RE.match(s)) or m.group("verb").lower() == "ask":
        return False
    toks = m.group("rest").split()
    for cut in range(1, min(10, len(toks) - 1) + 1):
        after = " ".join(toks[cut + 1:] if toks[cut].lower() == "know" and m.group("verb").lower() == "let" else toks[cut:])
        if _LATER_RE.match(after):
            who = _who(" ".join(toks[:cut]), house)
            if who is not None and who.scope != "unclear":
                return True
    return False


# ------------------------------------------------------------------ the answer to a question of ours

_NEVER_MIND = re.compile(r"^(?:(?:oh|ok|okay|um|uh|no|well|sorry|actually|wait|hey|please)[ ,.]*)*(?:never\s*mind(?:\s+(?:that|it|then))?|cancel(?:\s+(?:that|it|this))?|(?:please\s+)?stop(?:\s+(?:it|that))?|"
                         r"no(?:pe|\s+thanks|\s+thank\s+you)?|nothing(?:\s+(?:at\s+all|really))?|nobody|no\s+one|forget(?:\s+(?:it|that|about\s+it|about\s+that))?|leave\s+it|skip\s+it|don't(?:\s+(?:bother|worry))?|"
                         r"hold\s+on|hang\s+on|wait(?:\s+a\s+(?:minute|second|moment))?|u+m+|u+h+|h+m+|i\s+don't\s+know|not\s+now|(?:sorry[ ,]+)?wrong\s+button|sorry|quiet|be\s+quiet|shut\s+up|abort|drop\s+it|scratch\s+(?:that|it)|"
                         r"(?:i(?:'ve)?\s+)?changed\s+my\s+mind|(?:let\s+me\s+think|i'll\s+tell\s+you)(?:\s+(?:about\s+it|later))?|that's\s+all|not\s+you|go\s+away|leave\s+me\s+alone|"
                         r"i\s+(?:wasn't|was\s+not|am\s+not|'m\s+not)\s+(?:talking|speaking)\s+to\s+you|that\s+(?:wasn't|was\s+not|isn't|is\s+not)\s+(?:for|meant\s+for)\s+you|yes|yeah|okay|ok|sure)?"
                         r"(?:[ ,]+(?:please|thanks|thank\s+you|then|sorry))*[ .!]*$", re.I)
_ASKS = re.compile(r"^(?:(?:what|when|where|why|who|how|which)(?:'s|'re)?\b|(?:is|are|was|were|does|did|can|could|would|will|should|shall|may)\s+(?:i|we|you|he|she|it|they|there|the|my|our|this|that|anybody|anyone|somebody)\b|(?:do|have|has)\s+(?:i|we|you|he|she|it|they)\b)", re.I)
_COMMANDS = re.compile(r"^(?:turn|switch|set|play|pause|resume|skip|cancel|dim|brighten|add|remove|delete|remind|wake\s+me|snooze|search|look\s+up|google|text|message|translate|increase|decrease|raise|lower|"
                       r"mute|unmute|remember|forget|repeat|open|close|lock|unlock|volume|louder|quieter|show|give\s+me|read\s+(?:me|the)|find\s+(?:me|a|the)|call\s+(?!me\b|us\b)|"
                       r"start\s+(?:a|an|the|my|learning|listening)|stop\s+(?:the|playing|listening|talking|music)|tell|ask|announce|broadcast|make\s+(?:a|an|the|it)|let's|let\s+(?!me\b|us\b)|order|buy|book|send\s+(?:an?\b|\S+\s+an?\s+(?:text|message|mail|email))|email|go\s+(?:off|on|back|to\s+(?:push|private|sleep\s+mode))|don't\s+listen|listen\s+to\s+(?:me|us)|private\s+mode|off\s+the\s+record)\b", re.I)
_PLAYER = re.compile(r"^(?:(?:the\s+)?(?:next|previous|last)(?:\s+(?:song|track|one|chapter|episode|station))|(?:skip|louder|quieter|softer|volume|mute|pause|resume)(?:\s+(?:please|up|down|this|the|song|track|one|it|a\s+bit))*|"
                     r"i\s+(?:want|would\s+like|need)\s+(?:to\s+(?:hear|listen|watch|play)\b.*|(?:a|an|some)\s+(?:\S+\s+)?(?:timer|alarm|reminder|music|song)\b.*))[ .!]*$", re.I)
_CORRECTS = re.compile(r"^(?:(?:no|oh|sorry|actually|wait|well|rather|i\s+(?:mean|meant|said)|make\s+(?:it|that)|only|just|for|to|in)[ ,.]+)+", re.I)
_YES = re.compile(r"^(?:(?:oh|um|well)[ ,]+)*(?:yes|yeah|yep|yup|sure(?:\s+thing)?|ok|okay|alright|all\s+right|right|correct|exactly|absolutely|certainly|definitely|of\s+course|fine|good|perfect|uh[ -]?huh|mm?-?hmm?|please|send|go\s+ahead|do\s+it|do\s+that|do\s+so|please\s+do|say\s+it|send\s+it|that's\s+(?:right|fine|it)|sounds\s+good|go\s+for\s+it)"
                  r"(?:[ ,]+(?:yes|please|thanks|thank\s+you|go\s+ahead|do\s+it|do\s+that|do\s+so|say\s+it|send\s+it|sure|that's\s+(?:right|fine)))*[ .!]*$", re.I)
_THEY_ARE_IN = re.compile(r"^(?:(?:i\s+think|i\s+guess|probably|maybe|he|she|they|it's|try|tell|in|on|at|should\s+be|might\s+be|must\s+be|is|are|he's|she's|they're|now|still|over)\s+)+(?=\S)"
                          r"|(?:[ ,]+(?:please|thanks|thank\s+you|i\s+think|i\s+guess|probably|now|right\s+now))+$", re.I)
_SAY_LEAD = re.compile(r"^(?:just\s+)?(?:say|tell\s+(?:them|him|her|everybody|everyone))(?:\s+that)?\s+(?=\S)", re.I)


def _is_request(text: str, call: FormTurnCall, house: House) -> bool:
    """Whether another skill reads this sentence as a request: "lights off", "timer five minutes"."""
    from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
    from onmysayso_tools.light_parser import parse_light_turn
    from onmysayso_tools.timer_routes import TIMER_ROUTES
    from onmysayso_tools.weather_skill import parse_weather_args

    if _PLAYER.match(text) or parse_weather_args(text) is not None or any(r.read_args(text) is not None for r in TIMER_ROUTES):
        return True
    if (m := re.match(r"^(?:\S+\s+)?(?:timer|alarm)\s+(?:for\s+|of\s+|at\s+)?(?P<when>.+?)[ .!]*$", text, re.I)) and (parse_duration_text(m.group("when")) is not None or re.match(_HOUR, m.group("when"), re.I)):
        return True
    if not isinstance(parse_light_turn(text, known_names=tuple(house.rooms)), HandOn):
        return True
    for skill in (ALARM_SKILL, REMINDER_SKILL):
        turn = skill.form.run_turn if skill.form is not None else None
        probe = replace(call, text=text, store=FormStore(), dispatch=lambda _args: SkillResult(SkillStatus.FAILED, ""), decision_client=None, open_only=False)
        if turn is not None and not isinstance(turn(probe), HandOn | None):
            return True
    return False


def _asks_of(text: str, house: House) -> bool:
    toks = _tokens(text)
    return _ASKS.match(text) is not None or (len(toks) > 2 and toks[0] in ("is", "are", "was", "has", "did", "does", "can", "will") and toks[1] in house.people)


def _answer(call: FormTurnCall, form: OpenForm, house: House) -> tuple[Mapping[str, Any] | Said | None, str]:
    """What an answer says: the arguments that are now complete, something that is still open or not possible, or (None, why it is over).
    An empty reason: this was no answer but another request, which goes where every request goes."""
    text = _polite(call.text).strip()
    if form.asked_field == "agreed" and _YES.match(text):
        return form.values, ""
    if _NEVER_MIND.match(text):
        return None, _CLOSED
    if form.asked_field == "agreed":
        whom = _who(_CORRECTS.sub("", re.sub(r"^(?:yes|yeah|okay|ok|no|nope|sure)\b[ ,.]*(?:(?:but|tell)\s+)?", "", text.rstrip(" .!?"), flags=re.I)), house)
        if whom is not None and whom.scope not in ("unclear", "refuse"):  # "yes, only the office": the same words, for others
            kept = {k: v for k, v in form.values.items() if k not in ("agreed", "addressee")}
            return {**kept, "target_scope": whom.scope, "target": whom.target, "room_hint": whom.room_hint}, ""
        other = _asks_of(text, house) or _COMMANDS.match(text) or _is_request(text, call, house) or read_announcement(text, house) is not None
        return None, "" if other else _CLOSED
    if form.asked_field == "message":
        said = _SAY_LEAD.sub("", text)
        bare = _CORRECTS.sub("", text.rstrip(" .!?"))
        if (who := _who(bare, house)) is not None:  # "only Kael", "no, I meant the kitchen": not what, but whom
            if who.scope in ("unclear", "refuse"):
                return Said("unclear", who.target), ""
            return {k: v for k, v in form.values.items() if k != "message"} | {"target_scope": who.scope, "target": who.target, "room_hint": who.room_hint}, ""
        if (m := re.match(r"^(?:but\s+)?(?:not|except)\s+(?P<whom>.+)$", bare, re.I)) and _names_somebody(m.group("whom"), house) is not None:
            return Said("except"), ""
        if _is_request(text, call, house) or _asks_of(said, house) or _COMMANDS.match(said) or call.text.strip().endswith("?"):
            return None, ""
        body, scope = clean_body(said), str(form.values.get("target_scope") or "all")
        if (m := re.match(rf"^(?P<how>{_QUIET_WORDS}|{_ALONE_WORDS})\b", body, re.I)) is not None:
            return Said("refuse", _NOT_HOW if re.fullmatch(_QUIET_WORDS, m.group("how"), re.I) else _NOT_PRIVATE), ""
        said_so = _checked(_Who(scope, str(form.values.get("target") or "")), body, house)
        return (said_so, "") if said_so.scope in ("refuse", "unclear", "except") else ({**form.values, "message": body}, "")
    who = _who(_THEY_ARE_IN.sub("", text.rstrip(".!?")), house)
    if who is None or who.scope == "unclear":
        another = read_announcement(text, house)
        if _asks_of(text, house) or _is_request(text, call, house) or (another is not None and another.body) or (_COMMANDS.match(text) and not re.match(r"^tell\s", text, re.I)):
            return None, ""
        return None, "I'm not sure who to tell, so nothing was announced."
    if who.scope == "refuse":
        return Said("refuse", who.target), ""
    if (message := str(form.values.get("message") or "")) and (limited := _checked(who, message, house)).scope in ("refuse", "unclear", "except"):
        return limited, ""
    return {**form.values, "target_scope": who.scope, "target": who.target, "room_hint": who.room_hint}, ""


def _run_announce_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    house = _house_of(call.ctx)
    existing = call.store.get(call.ctx.key)

    def ask(asked: str, question: str, values: Mapping[str, Any]) -> Ask:
        form = OpenForm(form_name=ANNOUNCE_FORM.name, values=dict(values), asked_field=asked)
        call.store.put(call.ctx.key, form)
        return Ask(question=question, form=form)

    def refuse(why: str) -> Executed:
        return Executed(spoken=why, changed=False, failed=True, must_hear=True)

    def go_on(said: Said, more: Mapping[str, Any]) -> FormTurnOutcome:
        if said.scope == "refuse":
            return refuse(said.target)
        if said.scope in ("unclear", "except"):
            return ask("target_scope", _WHOM if said.scope == "unclear" else _LEAVE_OUT, {**more, "message": said.body})
        values = {**more, "target_scope": said.scope, "target": said.target, "room_hint": said.room_hint}
        return send({**values, "message": said.body}) if said.body else ask("message", _WHAT, values)

    def send(args: Mapping[str, Any]) -> FormTurnOutcome:
        who, message = _Who(str(args.get("target_scope") or "all"), str(args.get("target") or "")), str(args.get("message") or "")
        res = call.dispatch({**args, "read_back": True} if _must_be_read_back(who, message, house) else dict(args))
        if isinstance(res, SkillResult) and res.reason == READ_BACK:
            return ask("agreed", str(res.value), {**args, **(res.value.agreed if isinstance(res.value, ReadBack) else {})})
        if isinstance(res, SkillResult) and res.reason == WHERE:  # it is for somebody we cannot place: a room can still be named
            person = str(args.get("target") or "") if args.get("target_scope") == "person" else ""
            return ask("target_scope", str(res.value), {"message": args.get("message"), **({"addressee": person} if person else {})})
        failed = isinstance(res, SkillResult) and res.status is not SkillStatus.OK
        return Executed(spoken=str(res.value if isinstance(res, SkillResult) else res), changed=not failed, failed=failed, must_hear=failed)

    if existing is not None and existing.form_name == ANNOUNCE_FORM.name:
        if call.ctx.extra.get("another_voice"):
            return None  # the question was not put to them
        call.store.clear(call.ctx.key)
        answer, over = _answer(call, existing, house)
        if isinstance(answer, Said):
            return go_on(answer, {k: v for k, v in existing.values.items() if k == "addressee"})
        if answer is not None:
            if answer.get("message"):
                return send(answer)
            return ask("message", _WHAT, answer)
        if over:
            return Executed(spoken=over, changed=False, failed=over != _CLOSED)
        if call.open_only:
            return None
    elif call.open_only:
        return None
    if _is_for_later(call.text, house):
        return refuse(_ONLY_NOW)
    said = read_announcement(call.text, house)
    return HandOn("not_an_announcement", mine=False) if said is None else go_on(said, {})


def _claims_compound(text: str) -> bool:
    s = _polite(text)
    if not _ANNOUNCE_START_RE.match(s) or _NEGATION.match(s):
        return False
    said = read_announcement(s, House())
    return said is not None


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
    is_full_request=lambda _text: False,  # it judges itself what is no answer to its question, also after the wake word
    stop_closes=True,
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
    llm=SkillLlm.SOMETIMES, decision_model=True,
)
