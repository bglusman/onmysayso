"""Getting to know somebody new, by voice: "Meet Alex", a yes from the new person, a few questions, and their voice is known.

``Introductions`` stands between the voice loop and its brain, as both the picker and the brain of a microphone that several
people share. ``still_learning``: for the time the voices are not learned well yet. A name somebody says ("Hi, it's Alex") is believed when
their voice is more like Alex's than like anybody else's, and what is clearly said by one person goes on improving how they are known
here. It makes it easier to pass for somebody else, so it is a choice. What the new person answers is dealt with here and never reaches the core; what somebody else asks meanwhile, and what is said to be private, does. Rules it keeps: only the voice of
an enrolled adult can introduce somebody; the yes must not come in the voice of the introducer or of anybody else known; nothing is saved before there is
enough speech that is clearly told apart from everybody known; before saving a new adult voice introduced by a known adult, that adult confirms once; a voice is deleted only after the adult who asked for it says yes. Introducing somebody who is known already ("Meet Alex"), or their own
"Learn my voice", adds how they sound at this microphone. For a child the introducing adult says yes. Who can be introduced, and what they may do, is configuration.
"""

from __future__ import annotations

import asyncio
import datetime
import inspect
import logging
import re
import threading
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, ROLE_PROFILE
from onmysayso_voice.speakerid.picker import MIN_RMS, PIECE_S, Embed, KnownBy, SavedVoices, VoicePicker, samples_of
from onmysayso_voice.speakerid.policy import (
    ROLE_TIER,
    VOICE_KINDS,
    Policy,
    ProfileStore,
    Role,
    Tier,
    VoiceChannel,
    _best_own_score,
    _unit,
    changing,
    collisions_for,
    compare_for_check,
    cosine,
    counted_as,
    counted_roles,
    format_kind_choices,
    newcomer_cap,
    load_pending_clear,
    parse_role_word,
    pending_clear_path,
    protections_for,
    record_pending_clear,
    remove_pending_clear,
    unclear_pair,
    with_article,
)
from onmysayso_voice.speakerid.windows import MODEL_RATE
from onmysayso_voice.transport.types import KeptHomeLine

log = logging.getLogger("onmysayso_voice.speakerid.introduce")
ENOUGH_S, LEAST_S = 30.0, 14.0  # speech to learn from; with less than the second nothing is saved
MOST_TURNS, MOST_SILENCES = 9, 3
EXPIRES_S = 150.0  # an introduction nobody goes on with is dropped
CONFIRM_S = 30.0  # and the question whether a voice is to be deleted or changed
CHANGE_KIND_S = 30.0  # default window for the introducer to change a newly introduced person's kind by voice
DEFAULT_MAX_NEW_PER_DAY = 3  # default daily limit on brand-new names added by voice
RETRY_CLEAR_S = 60.0  # minimum gap between background retries of pending core clears
OTHER_MAX = 0.35  # a yes that sounds this much like the introducer, or anybody else known, is not the new person's
SAME_VOICE_MIN = 0.25  # an answer less like the earlier ones than this is somebody else's
APART_MIN = 0.1  # how much more a new voice must be like itself than like anybody known

CLAIM_MIN = 0.2  # how much a voice must be like the one it says it is, besides more than like any other
SAME_AS_TRUSTED = 0.3  # and what follows, like what that person said just before
AHEAD_MIN = 0.05
KNOWN_MIN = 0.3  # what is added to a known voice must be this much like it, on average over all that was said
MOST_MISSED = 3  # then the question is dropped
TRUST_S = 600.0  # without a word from them
PRACTICE_S = 20.0  # of speech, before it is learned from
KNOWN_WELL = 0.65  # a voice that is this much like what is saved needs no more practice

QUESTIONS = (
    "What did you do today? Tell me as much as you like.",
    "What is a meal you really love, and how is it made?",
    "Tell me about a place you enjoyed visiting.",
    "What music, books or shows do you like, and why?",
    "What did you love doing when you were a child?",
    "What are you looking forward to in the next few months?",
    "Tell me about somebody who makes you laugh.",
    "If you had a whole free day tomorrow, how would you spend it?",
)
CHILD_QUESTIONS = (
    "What did you play today?",
    "What is your favorite animal, and what does it do?",
    "Can you tell me about your friends?",
    "What do you like to eat?",
    "Can you tell me a little story?",
    "What is your favorite book or show about?",
    "What do you like to do outside?",
    "Can you sing me a song you know?",
)
# A yes, a no and a wish to stop must be all that is said: these words are in too many other sentences ("sure is cold", "you can't").
_OPEN = r"\W*(?:(?:oh|um|uh|well|so|hi|hey|hello|please|actually|librarian|and)\W+)*"
_END = r"(?:\W+(?:please|thanks|thank you|librarian))*\W*"
_LEARN = r"(?:learn|train on|record|save|remember|use) (?:my|his|her|their|the|[\w]+['’]s) voice"
_YES = re.compile(_OPEN + r"(?:(?:(?:yes|yeah|yep|yup|sure)\W+(?:that|it)(?:'s|’s| is) (?:ok|okay|all right|alright|good)|yes|yeah|yep|yup|sure|ok|okay|alright|all right|of course|absolutely|certainly|definitely|go ahead|go for it|no problem|why not|please do|do it"
                  r"|sounds good|(?:that's|that’s|that is|it's|it’s|it is) (?:fine|(?:ok|okay|all right) (?:with|by) me)(?: (?:with|by) me)?|(?:i'm|i’m|i am) (?:fine|ok|okay|good) with (?:that|it|this)|fine(?: (?:with|by) me)?"
                  rf"|i (?:don't|don’t|do not) mind|i (?:do|agree)|(?:yes )?(?:you|it) (?:can|may)(?: (?:{_LEARN}|do (?:that|it|so)|go ahead))?|(?:please )?{_LEARN})(?:\W+|$))+(?:(?:please|thanks|thank you|librarian)\W*)*", re.I)
_NO = re.compile(_OPEN + r"(?:no|nope|nah|not|never|don't|don’t|do not)\b.*", re.I)
_CANCEL = re.compile(_OPEN + r"(?:(?:no|okay|ok)\W+)*(?:(?:i (?:want|would like|need) to|i'd like to|i’d like to|let's|let’s|can we|can you|could you|you can)\s+)?(?:please\s+)?"
                     r"(?:stop|cancel|never ?mind|forget (?:it|about it)|that's enough|that’s enough|enough|quit|no(?: thanks| thank you)|not now|not anymore|not any more"
                     r"|(?:stop|cancel|quit) (?:it|this|that|now|learning|listening|recording|asking)"
                     r"|i(?:'ve|’ve| have)? changed my mind|i (?:don't|don’t|do not) want (?:to|this|that)(?: (?:do (?:this|that|it)|go on|continue))?(?: any ?more)?)" + _END, re.I)
_WITHDRAWN = re.compile(r"(?:n't|n’t|\b(?:not|never|stop|quit|cannot|without))\b[^.!?]*\b(?:(?:learn|record|train|sav|keep|stor|us)(?:e|ing)?\b[^.!?]*\bmy voice|(?:learn|record)(?:ing)? me)\b"
                        r"|\b(?:delete|erase|forget) (?:my voice|me|(?:what|everything) (?:you|i)\b)", re.I)
PRIVATE_WORDS = ("off the record", "private", "privately", "just for me", "keep this at home", "keep that at home",
                 "keep it at home")  # they cover the core's own (``onmysayso_memory.memory.DEFAULT_PHRASES``)
_SKIP = re.compile(r"\W*(skip|next|pass|next question|skip (it|that|this one))\W*", re.I)
_BEFORE = (r"(?:.*[.!?]\s+)?\W*(?:(?:hi|hey|hello|ok|okay|so|now|and|please|librarian)\W+)*"
           r"(?:(?:can|could|will|would) you (?:please )?|(?:i|we)(?:'d|’d| would) like (?:you )?to |(?:i|we) want (?:you )?to |let me )?(?:please )?")
_WHO = r"(?:(?:my|our)\s+(?:[\w'’-]+\s+){0,3}[\w'’-]+,?\s+)?"
_MEET = (r"(?:meet|get to know|say (?:hi|hello) to|this is|here is|here's|here’s|introduc(?:e|ing)(?: (?:you|yourself) to)?|i(?:'m|’m| am) introducing"
         r"|(?:learn|remember|enroll|train on|start training on)"
         r"|(?:create|make|add|set up|start) (?:an? |the )?(?:new )?(?:memory |voice |user )*(?:profile|space|account|memory) for)")
_AFTER = r"(?:\W*|[.,!;]\s*(?:he|she|they)(?:'s|’s| is|'re|’re| are) (?:my|our|a|an|the) [\w'’ -]{1,40}\W*)"
_AGAIN = re.compile(_BEFORE + r"(?:meet|get to know|introduc|learn|train|start training)", re.I)  # "this is Alex" is no request about somebody known
_MY_VOICE = re.compile(_BEFORE + r"(?:re)?(?:learn|train on|practi[sc]e) my voice(?: (?:better|again|here|now|please))*\W*", re.I)
_I_AM = re.compile(r"(?:.*[,.!?]\s*|\W*(?i:hi|hey|hello)\s+)?(?i:i'm|i’m|i am|this is|it's|it’s|my name is)\s+([A-Z][^\W\d_]+)\W*")
_NOT_A_NAME = (
    r"me|us|him|her|them|you|it|this|that|these|those|every(?:one|body|thing)|some(?:one|body|thing)|any(?:one|body|thing)|no(?:one|body|thing)|others?|both|all"
    r"|tomorrow|today|tonight|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|weekend|week|month|year|morning|afternoon|evening|night|noon|midnight"
    r"|breakfast|lunch|dinner|supper|brunch|coffee|tea|drinks"
    r"|friends?|folks?|people|guests?|visitors?|neighbors?|neighbours?|family|parents?|kids?|children|team|staff|clients?|customers?|boss|managers?|doctors?|dentists?|teachers?|colleagues?|coworkers?|classmates?|roommates?|strangers?|relatives?|cousins?|uncles?|aunts?|sisters?|brothers?"
    r"|deadlines?|goals?|targets?|needs?|demands?|requirements?|expectations?|standards?|criteria|quotas?|budgets?|schedules?|plans?|conditions?|terms?|rules?|regulations?|obligations?|commitments?|challenges?|expenses?|costs?|bills?|payments?|specifications?|payroll|traffic|resistance"
    r"|up|down|out|in|over|here|there|again|later|soon|now|early|late|halfway|together|away|back|online|offline|personally"
)
_STRANGER_BEFORE = (
    r"\W*(?:(?:hi|hey|hello|ok|okay|so|now|and|please|librarian)\W+)*"
    r"(?:(?:i|we)(?:'d|’d| would) like (?:you )?to |(?:i|we) want (?:you )?to |let me )?(?:please )?"
)
_STRANGER = re.compile(
    rf"(?i:{_STRANGER_BEFORE}(?:meet|introduce (?:you|yourself) to|(?:create|make|add) (?:an? )?(?:new )?(?:memory |voice )?profile for)\s+{_WHO})"
    rf"(?!(?i:(?:{_NOT_A_NAME})\b))([^\W\d_][^\W\d_]*(?:-[^\W\d_]+)*)[.!]?\s*"
)
_STATUS_ASK = re.compile(
    r"\W*(?:(?:are|have|did) you (?:done|finished|learn(?:ed|ing)?) (?:with |learning )?|"
    r"(?:is|how(?:'s|’s| is)) )(?:my|(?P<name>[A-Za-z]+)(?:['’]s)?) voice(?: (?:done|finished|ready|learned|yet|going|coming along))*\W*", re.I)
_WHO_AM_I = re.compile(r"\W*(?:who am i|what(?:'s|’s| is) my name|do you know who (?:this is|i am))\W*", re.I)
_NAME_MATTERS = re.compile(r"\b(?:who am i|what(?:'s|’s| is) my name|remember|remind me|my (?:memory|memories|reminder|reminders|notes?|lists?|calendar|preferences?))\b", re.I)
_SAID_CHOICE = re.compile(
    r"\W*(?:(?:oh|hi|hey|hello|it's|it’s|it is|this is|i'm|i’m|i am|that's|that’s|that is|me)\W+)*"
    r"([A-Za-z]+)(?:\s+speaking|\s+here)?\W*",
    re.I,
)


def introduced(text: str, names: list[str]) -> list[str]:
    """Those of ``names`` that this sentence introduces, in the order they are said. The introduction must be all that is asked: "remind me
    to meet Alex" is not one. A name counts only as it is written: names carry rights, so nothing that merely sounds like one."""
    if not names:
        return []
    one = rf"(?:{'|'.join(map(re.escape, names))})\b"
    if re.fullmatch(rf"{_BEFORE}{_MEET}\s+{_WHO}{one}(?:(?:\s*,\s*|\s+)(?:and\s+)?{_WHO}{one})*(?:['’]s voice)?(?:\s+again)?{_AFTER}", text, re.I) is None:
        return []
    return list(dict.fromkeys(m.lower() for m in re.findall(rf"\b{one}", text, re.I)))


# "Forget it" is how people say never mind, so ``forget`` needs a yes before it and somebody after it.
_THEM = r"(?:him|her|them|(?:his|her|their|the|{name}(?:'s|’s)) voice|{name})"
_DELETE = (r"(?:yes|yeah|yep|yup)(?:\W+(?:please|go ahead|do it|i'm sure|i’m sure|i am sure))*|(?:(?:yes|yeah|yep|yup|please)\W+)*"
           rf"(?:delete|remove|erase) (?:it|that|{_THEM})|(?:yes|yeah|yep|yup)\W+(?:please\W+)?forget {_THEM}")
_KEEP = re.compile(_OPEN + r"(?:(?:yes|yeah|no|okay|ok|just)\W+)*forget (?:about )?(?:it|that|this)" + _END, re.I)

_KIND_ALT = "|".join(re.escape(r.value) for r in VOICE_KINDS)
_ARTICLE_KIND = rf"(?:(?:an?|the)\s+)?(?P<kind>{_KIND_ALT})"
_TARGET_WORD = rf"(?:that|them|him|her|this|(?P<name>(?!(?:{_NOT_A_NAME})\b)[A-Za-z][^\W\d_]+))"
_CHANGE_OPEN = _OPEN + r"(?:actually\W+|no\W+)*(?:(?:can|could|will|would) you (?:please )?)?(?:please )?"
_CHANGE_KIND_PATTERNS = (
    re.compile(rf"{_CHANGE_OPEN}(?:change|set|switch)\s+{_TARGET_WORD}\s+to\s+{_ARTICLE_KIND}{_END}", re.I),
    re.compile(rf"{_CHANGE_OPEN}make\s+{_TARGET_WORD}\s+{_ARTICLE_KIND}{_END}", re.I),
    re.compile(rf"{_CHANGE_OPEN}treat\s+{_TARGET_WORD}\s+as\s+{_ARTICLE_KIND}{_END}", re.I),
)
_CONFIRM_YES_PREFIX = re.compile(_OPEN + r"(?:yes|yeah|yep|yup|sure|ok|okay|please)\W+", re.I)
_KIND_ANSWER = re.compile(
    _OPEN + rf"(?:(?:he|she|they)(?:'s|’s| is|'re|’re| are)\s+|it(?:'s|’s| is)\s+|(?:[A-Za-z][^\W\d_]+)\s+is\s+)?{_ARTICLE_KIND}" + _END,
    re.I,
)


def _edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein distance (pure Python, used only to reject/re-ask colliding new names)."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, prev2[j - 2] + 1)
            cur[j] = best
        prev2, prev = prev, cur
    return prev[lb]


def _too_similar_name(name: str, known: Collection[str]) -> str | None:
    """Return an existing name if ``name`` is identical or edit distance <= 1 from it (for 3+ letter names)."""
    low = name.lower()
    for other in sorted(known):
        ol = other.lower()
        if not ol:
            continue
        if low == ol:
            return ol
        if len(low) >= 3 and len(ol) >= 3 and _edit_distance(low, ol) <= 1:
            return ol
    return None


def _parse_change_kind(text: str) -> tuple[str | None, Role] | None:
    """Parse a full-sentence kind-change request; leftover words return None."""
    if text.rstrip().endswith("?"):
        return None
    m = next((hit for pat in _CHANGE_KIND_PATTERNS if (hit := pat.fullmatch(text)) is not None), None)
    if m is None:
        return None
    role = parse_role_word(m.group("kind"))
    if role is None:
        return None
    raw_name = m.group("name")
    return (raw_name.lower() if raw_name else None), role


def _parse_kind_answer(text: str) -> Role | None:
    """Parse a full-sentence answer to 'is X an adult, a teen or a child?'; leftover words return None."""
    if text.rstrip().endswith("?"):
        return None
    m = _KIND_ANSWER.fullmatch(text)
    return parse_role_word(m.group("kind")) if m is not None else None


@dataclass
class _LastAdded:
    name: str
    introducer: str
    kind: Role
    at: float
    introducer_mark: np.ndarray | None
    newcomer_marks: tuple[np.ndarray, ...]


class _LearnRejected(Exception):
    """Raised inside ``changing()`` so a rejected enrollment exits without rewriting the profile file."""

    def __init__(self, blocker: str | None) -> None:
        self.blocker = blocker


_CANCELLED = "\x00cancelled"
_CROSS_CHANNEL_MISMATCH = "\x00cross_channel"
_NEEDS_INTRODUCER_CONFIRM = "\x00introducer_confirm"
_NAME_COLLISION = "\x00name_collision"
CONFIRM_FAILS = 2  # two failed tries confirming a new adult voice end politely with nothing saved
_MEETING_ADULT_NOTE = "While I'm learning a new voice, I wasn't sure who said that, so I answered the way I would for a guest."


def _channel_place(channel: VoiceChannel) -> str:
    return "a call" if channel is VoiceChannel.CALL else "home"


@dataclass
class _InFlightLearn:
    task: asyncio.Task[str | None] | None
    cancel: threading.Event
    had_before: bool = False
    before: ProfileStore | None = None
    committed: bool = False
    revert_failed: bool = False
    marked_day: str | None = None


def _snapshot_voice(store: ProfileStore, name: str) -> ProfileStore | None:
    if name not in store.roles:
        return None
    snap = ProfileStore()
    snap.roles[name] = store.roles[name]
    snap._prints[name] = list(store._prints[name])
    if name in store._aside:
        snap._aside[name] = store._aside[name]
    if name in store.made_with:
        snap.made_with[name] = store.made_with[name]
    if name in store._clips:
        snap._clips[name] = list(store._clips[name])
    if name in store.introduced:
        snap.introduced[name] = store.introduced[name]
    snap._next_group = store._next_group
    return snap


def _is_ambiguous_pair(known: KnownBy) -> bool:
    return known.why == "between_two" or len(known.between) >= 2


def answered(text: str) -> bool | None:
    """Whether this is a plain yes, a no, or neither."""
    if text.rstrip().endswith("?") and not re.fullmatch(r"\W*why not\W*", text, re.I):
        return None
    if _YES.fullmatch(text):
        return True
    return False if _NO.fullmatch(text) or _CANCEL.fullmatch(text) or _WITHDRAWN.search(text) else None


@dataclass
class _Meeting:
    name: str
    introducer: str  # an enrolled voice
    then: list[str]  # who is next
    ask: str = ""  # what was asked last, to ask again
    agreed: bool = False
    turns: int = 0
    halfway: bool = False
    silences: int = 0  # in a row
    missed: int = 0  # turns that were no answer to whether the voice may be learned
    clips: list[np.ndarray] = field(default_factory=list[np.ndarray])
    marks: list[np.ndarray] = field(default_factory=list[np.ndarray])  # one embedding per clip
    close_to: str = ""  # another known voice it sounds close to while still listening for more speech
    awaiting_same_person: bool = False  # waiting for the introducing adult to confirm a cross-channel mismatch
    awaiting_introducer: bool = False  # waiting for the introducing adult to confirm who spoke before saving
    confirm_fails: int = 0
    last_clear_voice: str = ""  # last voice clearly recognized on its own during this introduction
    short_asked: bool = False  # already asked once for a longer yes on awaiting_introducer
    other_channel: VoiceChannel | None = None
    is_new_name: bool = False  # True when added aloud without a pre-configured account
    kind: Role | None = None  # resolved Role for this introduction
    awaiting_kind: bool = False  # waiting for the introducer to pick the person's kind (ask_kind=True)
    kind_asked: bool = False  # True when the household policy asked instead of assuming
    introducer_mark: np.ndarray | None = None  # embedding of the introducer's opening sentence

    @property
    def seconds(self) -> float:
        return sum(len(c) for c in self.clips) / MODEL_RATE


@dataclass
class _Practice:
    """What one person said lately. ``until``: a voice that only said who it is counts as theirs up to then."""

    clips: list[np.ndarray] = field(default_factory=list[np.ndarray])
    marks: list[np.ndarray] = field(default_factory=list[np.ndarray])
    until: float = 0.0


class Introductions:
    """``accounts``: enrolled voice -> account. ``newcomers``: who may be introduced here -> the account kept ready for them;
    ``children``: which of them are children.
    ``private_phrases``: what else the core takes for private, besides ``PRIVATE_WORDS``.
    ``picker``: makes the picker for the voices known now. Another process may write ``profiles`` too: a change is picked up."""

    def __init__(self, brain: Any, embed: Embed, profiles: Path, accounts: Mapping[str, str], newcomers: Mapping[str, str],
                 unknown: str, picker: Callable[[ProfileStore, dict[str, str]], VoicePicker],
                 *, children: Collection[str] = (), still_learning: bool = False, private_phrases: Collection[str] = (),
                 channel: VoiceChannel = VoiceChannel.HOUSE,
                 default_kind: Role = Role.ADULT,
                 change_kind_s: float = CHANGE_KIND_S,
                 ask_kind: bool = False,
                 max_new_per_day: int = DEFAULT_MAX_NEW_PER_DAY,
                 allow_new_names: bool = True,
                 reserved_names: Collection[str] = (),
                 voice_newcomers_can_manage: bool | Callable[[], bool] | None = None,
                 today: Callable[[], str] = lambda: datetime.date.today().isoformat(),
                 wall_clock: Callable[[], float] = time.time,
                 clock: Callable[[], float] = time.monotonic) -> None:
        everybody = [*accounts.values(), *newcomers.values(), unknown]
        if len(set(everybody)) < len(everybody):
            raise ValueError("to introduce people or to go on learning, each voice and `unknown` need an account of their own")
        if odd := [n for n in (*accounts, *newcomers) if n != n.lower()]:
            raise ValueError(f"names must be lowercase to be introduced or believed: {', '.join(odd)}")
        if change_kind_s < 0:
            raise ValueError("change_kind_s must be >= 0")
        if max_new_per_day < 0:
            raise ValueError("max_new_per_day must be >= 0")
        phrases = [r"\s+".join(map(re.escape, p.split())) for p in (*PRIVATE_WORDS, *private_phrases) if p.strip()]
        self._private = re.compile(rf"\b(?:{'|'.join(phrases)})\b", re.I)
        self._brain, self._embed, self._profiles = brain, embed, profiles
        self._accounts, self._newcomers, self._unknown, self._clock = dict(accounts), dict(newcomers), unknown, clock
        self._default_kind = default_kind
        self._change_kind_s = float(change_kind_s)
        self._ask_kind = bool(ask_kind)
        self._max_new_per_day = int(max_new_per_day)
        self._allow_new_names = bool(allow_new_names)
        self._reserved_names = frozenset(r.strip().lower() for r in reserved_names if r.strip())
        self._newcomers_manage_override = voice_newcomers_can_manage
        self._today = today
        self._wall_clock = wall_clock
        self._meeting: _Meeting | None = None
        self._forgetting: tuple[str, str] | None = None  # whose voice, and the adult who asked and has yet to confirm
        self._changing_kind: tuple[str, Role, str, float] | None = None  # (target, new_role, asker, asked_at)
        self._last_added: _LastAdded | None = None
        self._touched = 0.0
        self._pcm = b""
        self._only_said = False  # this turn's person was believed, not recognized: no right to change whose voices are known
        self._said_not_sure_from: tuple[str, ...] = ()  # then: ``KnownBy.not_sure_from`` of that person
        self.before_cap: Callable[[], str] = lambda: ""  # the account this turn was picked for, when it was then capped (``sounds_alike``)
        self._pending_pick: tuple[bytes, bool, bool, bool, bool, str | None, bool, str | None] | None = None
        self._own_line = False
        self._saved_during_turn = False
        self._meeting_restricted = False
        self._meeting_lowered_adult = False
        self._meeting_consent_voice: str | None = None
        self._outcome_blocked = False
        self._still_learning, self._children = still_learning, frozenset(children)
        self._channel = channel
        self._practice: dict[str, _Practice] = {}
        self._learning: asyncio.Task[None] | None = None
        self._retry_clear_task: asyncio.Task[None] | None = None
        self._retry_clear_at: float | None = None
        self._in_flight_learn: dict[str, _InFlightLearn] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._saved_names: set[str] = set()
        self._outcomes: dict[str, str] = {}
        self._pending_notice: str | None = None
        self._guest_notice: str | None = None
        self._reask_notice: str | None = None
        self._unheard_notice: str | None = None
        self._outcome_notices: list[tuple[str, str, frozenset[str], float]] = []  # (voice_name, text, allowed accounts, created_at)
        self._unheard_outcomes: dict[str, list[tuple[str, str, frozenset[str], float]]] = {}
        self._newly_close: set[str] = set()
        self._asked_pair: tuple[str, ...] | None = None
        self._asked_at: float = 0.0
        self._asked_request: tuple[str, list[dict[str, str]], Any, dict[str, Any]] | None = None
        self._pair_asked_once: set[frozenset[str]] = set()
        self._pair_last_at: float = 0.0
        self._said_in_pair: tuple[str, frozenset[str]] | None = None
        self._voices = SavedVoices(profiles, self._accounts | self._newcomers, unknown, picker, reads=getattr(embed, "front_end", ""))

    def __getattr__(self, name: str) -> Any:  # what a brain can do besides answering is up to the brain
        if name == "_brain":
            raise AttributeError(name)
        return getattr(self._brain, name)

    accepts_text = True  # pick() takes what was said
    accepts_defer = True  # pick() can skip practice learning until confirmed

    @property
    def meeting_restricted(self) -> bool:
        return self._meeting_restricted

    @property
    def certain(self) -> bool:
        return self._voices.certain and not self._only_said and not self._meeting_restricted

    @property
    def alike(self) -> bool:
        return self._voices.alike and not self._only_said and not self._meeting_restricted

    @property
    def too_short(self) -> bool:
        return bool(getattr(self._voices, "too_short", False)) and not self._only_said and not self._meeting_restricted

    @property
    def known_by(self) -> KnownBy:
        known = self._voices.known_by
        if self._meeting_restricted:
            if known.how == "none":
                return replace(known, nearest="")
            return KnownBy("none", "not_alike", "", known.saved)
        return KnownBy("name", saved=known.saved, not_sure_from=self._said_not_sure_from) if self._only_said else known

    # -- the picker ------------------------------------------------------------------------------------------------------
    @property
    def meeting_open(self) -> bool:
        return self._meeting_open()

    def _meeting_open(self) -> bool:
        return self._meeting is not None and self._clock() - self._touched <= EXPIRES_S

    def commit_pick(self) -> None:
        pending, self._pending_pick = self._pending_pick, None
        if pending is None:
            return
        pcm, had_meeting, _, _, _, _, _, clear_voice = pending
        self._pcm = pcm
        if had_meeting:
            if clear_voice is not None and self._meeting is not None:
                self._meeting.last_clear_voice = clear_voice
            self._voices.end_session()
        else:
            self._voices.commit_pick()

    def discard_pick(self) -> None:
        pending, self._pending_pick = self._pending_pick, None
        if pending is not None:
            self._only_said = pending[2]
            self._meeting_restricted = pending[3]
            self._meeting_lowered_adult = pending[4]
            self._meeting_consent_voice = pending[5]
            self._outcome_blocked = pending[6]
        self._voices.discard_pick()

    async def clearly(self, pcm: bytes) -> str | None:
        return await self._voices.clearly(pcm)

    async def pick(self, pcm: bytes, text: str = "", *, defer: bool = False) -> str:
        self._pending_pick = None
        meeting_open = self._meeting_open()
        had_meeting = self._meeting is not None
        prev_only_said = self._only_said
        prev_restricted = self._meeting_restricted
        prev_lowered = self._meeting_lowered_adult
        prev_consent_voice = self._meeting_consent_voice
        prev_outcome_blocked = self._outcome_blocked
        self._only_said = self._meeting_restricted = self._meeting_lowered_adult = self._outcome_blocked = False
        self._meeting_consent_voice = None
        if not defer:
            self._pcm = pcm
            if had_meeting:  # the next to speak is most likely somebody else
                self._voices.end_session()
        account = await (self._voices.pick(pcm, defer=True, fresh=had_meeting) if defer else self._voices.pick(pcm))
        if meeting_open:
            raw_known = self._voices.known_by
            raw_certain = self._voices.certain
            raw_score = float(getattr(self._voices, "score", -1.0))
            raw_voice = self._voices.voice_of.get(account)
            voice_only = raw_certain and raw_known.how == "voice" and not _is_ambiguous_pair(raw_known)
            clear_voice = raw_voice if (account != self._unknown and voice_only and raw_voice is not None) else None
            if not defer and clear_voice is not None and self._meeting is not None:
                self._meeting.last_clear_voice = clear_voice
            if not (account != self._unknown and voice_only and raw_score >= KNOWN_WELL):
                self._meeting_restricted = True
                self._meeting_lowered_adult = voice_only and self._adult(raw_voice) and raw_score < KNOWN_WELL
                if account != self._unknown and voice_only and self._adult(raw_voice):
                    self._meeting_consent_voice = raw_voice
                account = self._unknown
            self._outcome_blocked = self.known_by.how in ("none", "name") or self._meeting_restricted
            if defer:
                self._pending_pick = (pcm, had_meeting, prev_only_said, prev_restricted, prev_lowered, prev_consent_voice, prev_outcome_blocked, clear_voice)
            return account
        if defer:
            self._outcome_blocked = self.known_by.how in ("none", "name") or self._meeting_restricted
            self._pending_pick = (pcm, had_meeting, prev_only_said, prev_restricted, prev_lowered, prev_consent_voice, prev_outcome_blocked, None)
            return account
        if self._voices.certain and self._voices.known_by.how == "voice":
            self._expire_pair_state()
            voice_now = self._voices.voice_of.get(account)
            if self._asked_pair is None or voice_now not in self._asked_pair:
                self._clear_pair_state()
        if not self._still_learning or had_meeting:
            self._outcome_blocked = self.known_by.how in ("none", "name") or self._meeting_restricted
            return account
        keep = self._private.search(text) is None  # what is private is not learned from, and is still theirs
        voice, x = self._voices.voice_of.get(account), samples_of(pcm)
        session = self._voices.known_by.how == "session"  # not judged by this turn: a name that is said comes first, and nothing is learned
        try:
            not_ambiguous = not _is_ambiguous_pair(self._voices.known_by)
            name = await self._practise(x, None if session else voice, keep=keep and not session)
            if name is None and not_ambiguous and (said := self._claimed(text)) is not None and self._believed(
                    said, x, await asyncio.to_thread(self._embed, x), keep=keep and not (session and said == voice)):
                name = said
        except Exception as e:
            log.exception("practice failed: %s", type(e).__name__)
            self._outcome_blocked = self.known_by.how in ("none", "name") or self._meeting_restricted
            return account
        self._only_said = name is not None and name != voice
        if name is not None and self._only_said:
            self._said_not_sure_from = self._voices.not_sure_from(name)
            self._voices.end_session()
        self._outcome_blocked = self.known_by.how in ("none", "name") or self._meeting_restricted
        return account if name is None else self._account_of(name)

    def _account_of(self, name: str) -> str:
        return next(a for a, n in self._voices.voice_of.items() if n == name)

    async def _practise(self, x: np.ndarray, voice: str | None, *, keep: bool) -> str | None:
        """Whose this is, with what was said lately taken into account; kept to learn from when that is clear."""
        if len(x) < MODEL_RATE:
            return voice
        mark = await asyncio.to_thread(self._embed, x)
        scores = self._voices.store.scores(mark, channel=self._channel)
        close_pairs = self._voices.close_pairs
        margin = self._voice_policy().margin
        if voice is None:
            if _is_ambiguous_pair(self._voices.known_by):
                return None
            now = self._clock()
            alike = {n: cosine(np.mean(p.marks, axis=0), mark) for n, p in self._practice.items() if p.marks and p.until > now}
            name = max(alike, key=lambda n: alike[n], default=None)
            if name is None:
                return None
            if unclear_pair(name, scores, close_pairs, margin):
                return None
            others = max((s for n, s in (scores | alike).items() if n != name), default=-1.0)
            log.info("like the one who said a name just before: %.2f, like others %.2f", alike[name], others)
            if scores.get(name, -1.0) < CLAIM_MIN or alike[name] < SAME_AS_TRUSTED or alike[name] - others < AHEAD_MIN:
                return None
            self._practice[name].until = now + TRUST_S
            if keep:
                self._heard(name, x, mark, scores)
            return name
        if (keep and self._voices.certain and not unclear_pair(voice, scores, close_pairs, margin)
                and scores[voice] - max((s for n, s in scores.items() if n != voice), default=-1.0) >= 2 * APART_MIN):
            self._heard(voice, x, mark, scores)
        return voice

    def _heard(self, name: str, x: np.ndarray, mark: np.ndarray, scores: Mapping[str, float]) -> None:
        p = self._practice.setdefault(name, _Practice())
        p.marks = [*p.marks[-9:], mark]
        if scores.get(name, -1.0) >= KNOWN_WELL:
            return
        p.clips.append(x)
        if sum(len(c) for c in p.clips) < PRACTICE_S * MODEL_RATE or (self._learning is not None and not self._learning.done()):
            return
        clips, p.clips = p.clips, []
        self._learning = asyncio.create_task(self._improve(name, clips))

    async def _improve(self, name: str, clips: list[np.ndarray]) -> None:
        try:
            other = await asyncio.to_thread(self._learn, name, clips, practice=True)
            log.info("practice: %s", "done" if other is None else "not saved, too unlike their voice or too much like another")
        except Exception as e:
            log.exception("practice could not be saved: %s", type(e).__name__)

    def _believed(self, name: str, x: np.ndarray, mark: np.ndarray, *, keep: bool) -> bool:
        scores = self._voices.store.scores(mark, channel=self._channel)
        if name not in scores:
            log.info("somebody says who they are: no voice print on this channel, not believed")
            return False
        if hits := unclear_pair(name, scores, self._voices.close_pairs, self._voice_policy().margin):
            log.info("somebody says who they are: inside close pair %s, not believed", ", ".join(hits))
            return False
        others = max((s for n, s in scores.items() if n != name), default=-1.0)
        good = len(x) >= MODEL_RATE and scores[name] >= CLAIM_MIN and scores[name] - others >= AHEAD_MIN
        log.info("somebody says who they are: like that voice %.2f, like others %.2f, %s", scores[name], others, "believed" if good else "not believed")
        if good:
            self._practice[name] = _Practice(marks=[] if keep else [mark], until=self._clock() + TRUST_S)
            if keep:
                self._heard(name, x, mark, scores)
        return good

    # -- the brain -------------------------------------------------------------------------------------------------------
    def _voice_policy(self) -> Policy:
        picker = self._voices._picker
        return picker._policy if picker is not None else Policy(threshold=0.4)

    def _pair_keep_s(self) -> float:
        picker = self._voices._picker
        return picker._keep_s if picker is not None else 180.0

    def _clear_pair_state(self) -> None:
        self._asked_pair = None
        self._asked_at = 0.0
        self._asked_request = None
        self._pair_asked_once.clear()
        self._pair_last_at = 0.0
        self._said_in_pair = None

    def _expire_pair_state(self) -> None:
        now = self._clock()
        if self._asked_pair is not None and now - self._asked_at > CONFIRM_S:
            self._asked_pair = None
            self._asked_at = 0.0
            self._asked_request = None
        if (self._pair_asked_once or self._said_in_pair is not None) and now - self._pair_last_at >= self._pair_keep_s():
            self._clear_pair_state()

    def _lowest_access(self, access: Any, *, reason: str = "meeting_restricted") -> Any:
        if hasattr(access, "lower_to"):
            return access.lower_to("unknown", "voice_lower", person=self._unknown, reason=reason)
        return replace(access, person=self._unknown)

    def _pair_access(self, access: Any, between: tuple[str, ...]) -> Any:
        """Outside an introduction, keep the household's ``unknown_ceiling`` (never lower a pair of adults below a stranger)."""
        if not between:
            return self._lowest_access(access, reason="between_two")
        roles = self._roles()
        tiers = [Tier.RESTRICTED if self._is_child(n) else (ROLE_TIER[roles[n]] if n in roles else Tier.RESTRICTED) for n in between]
        lowest = min(tiers)
        if lowest is Tier.RESTRICTED:
            return self._lowest_access(access, reason="between_two")
        if lowest is Tier.TEEN and hasattr(access, "lower_to") and getattr(access, "profile", "") == "adult":
            return access.lower_to("teen", "voice_lower", person=self._unknown, reason="between_two")
        return replace(access, person=self._unknown)

    def _account_for_name(self, name: str) -> str | None:
        return self._accounts.get(name) or self._newcomers.get(name) or self._voices.introduced_accounts.get(name)

    def _outcome_audience(self, m: _Meeting) -> frozenset[str]:
        return frozenset(a.lower() for n in (m.name, m.introducer) if (a := self._account_for_name(n)))

    def _prune_outcome_notices(self, now: float | None = None) -> float:
        t = self._clock() if now is None else now
        self._outcome_notices = [item for item in self._outcome_notices if t - item[3] <= EXPIRES_S]
        return t

    def _queue_outcome_notice(self, voice_name: str, text: str, audience: frozenset[str]) -> None:
        if not text or not audience:
            return
        now = self._prune_outcome_notices()
        for ident in audience:
            self._outcome_notices.append((voice_name, text, frozenset({ident}), now))

    def _queue_meeting_outcome(self, m: _Meeting, newcomer_text: str, introducer_text: str | None = None) -> None:
        new_acc = self._account_for_name(m.name)
        intro_acc = self._account_for_name(m.introducer)
        if new_acc:
            self._queue_outcome_notice(m.name, newcomer_text, frozenset({new_acc.lower()}))
        if intro_acc and m.introducer != m.name and intro_acc.lower() != (new_acc.lower() if new_acc else ""):
            self._queue_outcome_notice(m.name, introducer_text or newcomer_text, frozenset({intro_acc.lower()}))

    def _finish_meeting(self, m: _Meeting, outcome: str) -> None:
        self._outcomes[m.name] = outcome
        self._meeting = None
        self._reask_notice = None

    @staticmethod
    def _awaiting_confirm(m: _Meeting) -> bool:
        return m.awaiting_same_person or m.awaiting_introducer

    def _roles(self) -> dict[str, Role]:
        """What each person counts as now (``_meeting_role`` and the saved kind say who they are said to be)."""
        return counted_roles(self._voices.store.roles, self._voices.store.introduced, newcomer_cap(self._brain))

    def _role_of(self, name: str) -> Role:
        if name in self._children:
            return Role.CHILD
        return self._voices.store.roles.get(name, self._default_kind)

    def _meeting_role(self, m: _Meeting) -> Role:
        if m.kind is not None:
            return m.kind
        if m.name in self._children:
            return Role.CHILD
        return self._voices.store.roles.get(m.name, self._default_kind)

    def _needs_introducer_confirm(self, m: _Meeting) -> bool:
        """True when a known adult introduced a voice whose protections require introducer confirmation before saving.

        By the introducer's saved kind: one who stops counting as an adult meanwhile cannot confirm, and that must not drop the question."""
        role = self._voices.store.roles.get(m.introducer)
        return (
            protections_for(self._meeting_role(m)).confirm_by_introducer
            and m.introducer != m.name
            and m.introducer not in self._children
            and role is not None
            and protections_for(role).can_introduce
        )

    def _announcement_for_new(self, name: str, role: Role, *, asked: bool) -> str:
        most = newcomer_cap(self._brain)
        chosen, role = role, counted_as(role, most)
        has_sensitive = bool(PROFILES[ROLE_PROFILE[role]] & HIGH_HARM)
        sensitive_note = ", without sensitive things like locks, purchases or private memory" if has_sensitive else ""
        base = f"I'm treating {name.title()} as {with_article(role.value)}{sensitive_note}."
        if role is not chosen:
            base = f"{base} That's the most the settings here allow for people introduced by voice."
        others = [r for r in VOICE_KINDS if r is not role and counted_as(r, most) is r]
        if asked or self._change_kind_s <= 0 or not others:
            return base
        choices = format_kind_choices(others)
        return f"{base} Say change that to {choices} if that's wrong."

    def _record_last_added(self, m: _Meeting, role: Role) -> None:
        self._last_added = _LastAdded(
            name=m.name,
            introducer=m.introducer,
            kind=role,
            at=self._clock(),
            introducer_mark=m.introducer_mark,
            newcomer_marks=tuple(m.marks),
        )

    def _ask_introducer_confirm(self, m: _Meeting) -> str:
        name = m.name.title()
        m.awaiting_introducer = True
        m.awaiting_same_person = False
        m.missed = 0
        m.confirm_fails = 0
        m.ask = f"I'm about to remember this voice as {name}. {m.introducer.title()}, was that {name} speaking?"
        return m.ask

    def _reask(self, m: _Meeting) -> str:
        if not m.ask:
            return ""
        if m.awaiting_kind or (protections_for(self._meeting_role(m)).consent_by_introducer and not m.agreed) or self._awaiting_confirm(m):
            return m.ask
        return f"{m.name.title()}, {m.ask[0].lower()}{m.ask[1:]}"

    def _expire_notice(self, m: _Meeting) -> str:
        name = m.name.title()
        notice = f"I stopped trying to learn {name}'s voice because we ran out of time, so I saved nothing. Say meet {name} whenever you want to try again."
        self._finish_meeting(m, f"No, learning {name}'s voice timed out before we finished, so I saved nothing.")
        return notice

    def waiting_quietly(self, _identity: str) -> bool:
        """True while an introduction is waiting past its spoken reminders so ``VoiceCore`` keeps checking for expiry."""
        return self._meeting is not None and self._clock() - self._touched <= EXPIRES_S

    def take_notice(self, identity: str) -> str:
        """One-shot notice spoken as its own short utterance after a real reply (never prepended verbatim)."""
        persistent, self._pending_notice = self._pending_notice, None
        guest, self._guest_notice = self._guest_notice, None
        reask, self._reask_notice = self._reask_notice, None
        self._prune_outcome_notices()
        ident = identity.lower()
        if self._outcome_blocked:
            matched: list[tuple[str, str, frozenset[str], float]] = []
        else:
            matched = [item for item in self._outcome_notices if ident in item[2]]
            if matched:
                self._outcome_notices = [item for item in self._outcome_notices if ident not in item[2]]
        self._unheard_notice = persistent
        if matched:
            self._unheard_outcomes[ident] = matched
        return " ".join(p for p in (persistent, *(t for _, t, _, _ in matched), guest, reask) if p)

    def restore_notice(self, identity: str, text: str) -> None:
        """Restore persistent ('I stopped / I saved nothing') and outcome notices whose playback did not complete; drop guest notes."""
        kept, self._unheard_notice = self._unheard_notice, None
        now = self._prune_outcome_notices()
        outcomes = self._unheard_outcomes.pop(identity.lower(), [])
        if kept and kept in text and not self._pending_notice:
            self._pending_notice = kept
        elif kept is None and text and not self._pending_notice and "I stopped" in text and "I saved nothing" in text:
            self._pending_notice = text
        if outcomes:
            back = [item for item in outcomes if item[1] in text and now - item[3] <= EXPIRES_S]
            if back:
                self._outcome_notices = [*back, *self._outcome_notices]

    async def game_timeout(self, identity: str) -> str:
        """Nobody has spoken for a while: a new person may need to be asked again."""
        self._expire_pair_state()
        m = self._meeting
        if m is not None and self._clock() - self._touched > EXPIRES_S:
            log.info("introduction expired during quiet")
            self._pending_notice = None
            return self._expire_notice(m)
        if m is None:
            inner = getattr(self._brain, "game_timeout", None)
            result = inner(identity) if inner is not None else ""
            line: str = await result if inspect.isawaitable(result) else result
            if line:
                self._forgetting = None  # a yes would be an answer to this
            return line
        m.silences += 1
        if m.silences > MOST_SILENCES:
            return ""
        who = m.introducer.title() if (m.awaiting_kind or self._awaiting_confirm(m)) else m.name.title()
        if m.silences == MOST_SILENCES:
            return f"I'll wait. When you're ready, {who}, wake me and we'll go on."
        return f"Are you still there? {m.ask}" if (m.awaiting_kind or (protections_for(self._meeting_role(m)).consent_by_introducer and not m.agreed)) else f"{who}, are you there? {m.ask}"

    def window_closed(self, identity: str) -> None:
        """Somebody said "stop"."""
        if self._meeting is not None:
            name = self._meeting.name
            title = name.title()
            entry = self._in_flight_learn.get(name)
            if entry is not None and entry.task is not None and not entry.task.done():
                entry.cancel.set()
                self._outcomes[name] = f"No, we stopped while saving {title}'s voice; I'm removing anything that was saved."
            elif entry is not None and entry.committed:
                entry.cancel.set()
                self._revert_learn(name, entry)
                if self._in_flight_learn.get(name) is entry:
                    self._in_flight_learn.pop(name, None)
                self._outcomes[name] = (
                    f"No, we stopped while saving {title}'s voice, though I couldn't remove what was just saved."
                    if entry.revert_failed else f"No, we stopped before finishing {title}'s voice, so I saved nothing."
                )
            else:
                self._outcomes[name] = f"No, we stopped before finishing {title}'s voice, so I saved nothing."
        self._meeting = self._forgetting = self._changing_kind = None
        self._meeting_restricted = self._meeting_lowered_adult = False
        self._meeting_consent_voice = None
        self._guest_notice = self._reask_notice = None
        self._clear_pair_state()
        if (inner := getattr(self._brain, "window_closed", None)) is not None:
            inner(identity)

    def turn_flags(self, identity: str) -> tuple[bool, bool] | None:
        inner: Callable[[str], tuple[bool, bool] | None] | None = getattr(self._brain, "turn_flags", None)
        got = inner(identity) if inner is not None else (False, False)
        if got is None:
            return None
        return (self._meeting is not None and self._clock() - self._touched <= EXPIRES_S) or got[0], got[1]

    def take_verbatim(self, identity: str) -> bool:
        own, self._own_line = self._own_line, False
        inner = getattr(self._brain, "take_verbatim", None)
        return own or (inner is not None and bool(inner(identity)))

    async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
        return await self._reply_impl(text, history, access, forward=True, kwargs=kwargs)

    async def meeting_reply(self, text: str, access: Any) -> str:
        """Offer an unaddressed utterance to an open introduction only; never forwards to the core."""
        if not self._meeting_open():
            return ""
        return await self._reply_impl(text, [], access, forward=False, kwargs={})

    async def _reply_impl(
        self, text: str, history: list[dict[str, str]], access: Any, *, forward: bool, kwargs: dict[str, Any],
    ) -> str:
        self._own_line = False
        self._saved_during_turn = False
        self._guest_notice = self._reask_notice = None  # about the turn before: said right after it, or never
        meeting_restricted = self._meeting_restricted
        lowered_adult = self._meeting_lowered_adult
        consent_voice = self._meeting_consent_voice
        consent_certain = self.certain or consent_voice is not None
        raw_too_short = bool(getattr(self._voices, "too_short", False))
        self._meeting_restricted = self._meeting_lowered_adult = False
        self._meeting_consent_voice = None
        self._expire_pair_state()
        try:
            unrecognized = self.known_by.how == "none"
            self._outcome_blocked = meeting_restricted or unrecognized or self._only_said
            unsure = meeting_restricted or unrecognized or (self.known_by.how == "session" and not self.known_by.nearest)
            person = self.before_cap() or access.person or ""  # a cap is for the core alone: here the turn is whose it was picked for
            taken = None if (self._only_said or meeting_restricted or unrecognized) else self._voices.voice_of.get(person)
            if forward:
                self._maybe_retry_pending_clear(None if unsure else taken)
            line = await self._answer(text, None if unsure else taken, None if (meeting_restricted or unrecognized) else taken, samples_of(self._pcm),
                                      history=history, access=access, kwargs=kwargs, lowered_adult=lowered_adult,
                                      consent_voice=consent_voice, consent_certain=consent_certain, too_short=raw_too_short,
                                      meeting_only=not forward)
        except Exception as e:  # said aloud and logged, and the conversation goes on
            log.exception("introduction failed: %s", type(e).__name__)
            if self._saved_during_turn:
                if self._meeting is not None:
                    name = self._meeting.name.title()
                    self._outcomes[self._meeting.name] = f"Yes, I saved {name}'s voice, though something went wrong right after."
                line = "Your voice was saved, though something went wrong right after. Ask me if I know your voice to check."
            else:
                if self._meeting is not None:
                    name = self._meeting.name.title()
                    self._outcomes[self._meeting.name] = f"No, something went wrong while learning {name}'s voice, so I saved nothing."
                line = ("Something went wrong while I was changing the voices I know. Please try again." if self._forgetting is not None else
                        "Something went wrong while I was learning that voice. Nothing was saved. Please try again.")
            self._meeting = self._forgetting = self._changing_kind = None
        if line is None:
            if not forward:
                return ""
            known = self.known_by
            if meeting_restricted:
                access = self._lowest_access(access, reason="meeting_restricted")
            elif _is_ambiguous_pair(known):
                access = self._pair_access(access, known.between)
            inner = await self._brain.reply(text, history, access, **kwargs)
            reask = self._reask(self._meeting) if self._meeting is not None else ""
            if lowered_adult:
                if not inner:
                    self._own_line = True
                    return f"{_MEETING_ADULT_NOTE} {reask}" if reask else _MEETING_ADULT_NOTE
                self._guest_notice = _MEETING_ADULT_NOTE
            if inner and reask:
                self._reask_notice = reask
            return inner
        self._touched, self._own_line = self._clock(), True
        return line

    async def _status_answer(self, text: str, voice: str | None, taken: str | None, x: np.ndarray) -> str | None:
        match = _STATUS_ASK.fullmatch(text)
        if match is None:
            return None
        self._voices.refresh()
        raw = match.group("name")
        if raw:
            name = raw.lower()
            known = {*self._newcomers, *self._accounts, *self._voices.store.roles, *self._outcomes}
            if name not in known:
                return None
            own_meeting = False
            if (self._meeting is not None and self._meeting.name == name and voice is None
                    and taken in (None, name) and bool(self._meeting.marks) and len(x)):
                mark = await asyncio.to_thread(self._embed, x)
                own_meeting = cosine(np.mean(self._meeting.marks, axis=0), mark) >= SAME_VOICE_MIN
            if not (self._adult(voice) or voice == name or own_meeting):
                return "Only an adult I recognize, or that person themselves, can ask about a saved voice."
        elif self._meeting is not None:
            name = self._meeting.name
            if not (self._adult(voice) or voice == name or (voice is None and taken in (None, name))):
                return None
        elif taken is not None and voice == taken:
            name = taken
        else:
            return None
        title = name.title()
        if (entry := self._in_flight_learn.get(name)) is not None and entry.cancel.is_set():
            return f"I stopped learning {title}'s voice and I'm removing anything that was just saved."
        if self._meeting is not None and self._meeting.name == name:
            m = self._meeting
            if m.awaiting_kind:
                return f"Not yet — I'm waiting for {m.introducer.title()} to tell me whether {title} is {format_kind_choices()}."
            if not m.agreed:
                who = "an adult" if protections_for(self._meeting_role(m)).consent_by_introducer else title
                return f"Not yet — I'm still waiting for {who} to say yes so I can learn {title}'s voice."
            if m.awaiting_same_person:
                where = _channel_place(m.other_channel or VoiceChannel.CALL)
                return (f"Not yet — {title} sounds different from the {title} I know from {where}, "
                        f"so I'm waiting for {m.introducer.title()} to confirm it's the same person.")
            if m.awaiting_introducer:
                return f"Not yet — I'm waiting for {m.introducer.title()} to confirm that was {title} speaking before I save the voice."
            need = max(0.0, ENOUGH_S - m.seconds)
            left = max(0, MOST_TURNS - m.turns)
            if m.close_to:
                return (f"Still learning {title}'s voice. It sounds close to {m.close_to.title()}'s, "
                        f"so I'm listening for up to {left} more {'answer' if left == 1 else 'answers'} to tell you apart.")
            if need > 0:
                return f"Still learning {title}'s voice — I need about {round(need)} more seconds of speech (up to {left} more {'answer' if left == 1 else 'answers'})."
            return f"Still learning {title}'s voice — I have enough speech and I'm checking it now."
        if name in self._voices.store.roles:
            if self._voices.store.has_print_on(name, self._channel):
                outcome = self._outcomes.get(name, "")
                if outcome.startswith("Yes,"):
                    return outcome
                return f"Yes, I already know {title}'s voice."
            other = VoiceChannel.CALL if self._channel is VoiceChannel.HOUSE else VoiceChannel.HOUSE
            if self._voices.store.has_print_on(name, other):
                if self._channel is VoiceChannel.HOUSE:
                    return f"I know {title}'s voice from calls, not from this room yet: say meet {title}."
                return f"I know {title}'s voice from home, not from calls yet: say meet {title}."
            return f"I haven't learned {title}'s voice yet."
        if name in self._outcomes:
            if not self._outcomes[name].startswith("Yes,"):
                return self._outcomes[name]
            self._outcomes.pop(name, None)
        return f"I haven't learned {title}'s voice yet."

    @staticmethod
    def _format_choices(names: tuple[str, ...]) -> str:
        titles = [n.title() for n in names]
        return titles[0] if len(titles) == 1 else (f"{titles[0]} or {titles[1]}" if len(titles) == 2 else f"{', '.join(titles[:-1])} or {titles[-1]}")

    async def _pair_answer(self, text: str, history: list[dict[str, str]], access: Any,
                           kwargs: dict[str, Any]) -> str | None:
        self._expire_pair_state()
        if self._asked_pair is not None:
            pair, pending = self._asked_pair, self._asked_request
            match = _SAID_CHOICE.fullmatch(text)
            word = match.group(1).lower() if match else ""
            if word in pair:
                self._asked_pair = None
                self._asked_at = 0.0
                self._asked_request = None
                self._said_in_pair = (word, frozenset(pair))
                self._pair_last_at = self._clock()
                if pending is not None:
                    p_text, p_hist, p_access, p_kw = pending
                    if _WHO_AM_I.fullmatch(p_text):
                        scope = "both" if len(pair) == 2 else "all"
                        return f"Got it, {word.title()}. Since your voices sound alike, I'm only using what you {scope} may do."
                    # Who hears the answer is a matter of now, not of when it was asked.
                    p_kw = {k: v for k, v in p_kw.items() if k not in ("others_listening", "company")}
                    if kwargs.get("others_listening"):
                        p_kw["others_listening"] = True
                    if kwargs.get("company"):
                        p_kw["company"] = kwargs["company"]
                    # Where this reply may be spoken is noted for this turn, not for the one that asked.
                    p_kw.pop("voice_permit", None)
                    if "voice_permit" in kwargs:
                        p_kw["voice_permit"] = kwargs["voice_permit"]
                    raw = await self._brain.reply(p_text, p_hist, p_access, **p_kw)
                    inner = raw.strip()
                    if not inner:
                        return f"Got it, {word.title()}. I couldn't do that with the rights you share."
                    line = f"Got it, {word.title()}. {inner}"
                    return KeptHomeLine(line) if isinstance(raw, KeptHomeLine) else line
                return f"Got it, {word.title()}. I'll keep that in mind for this conversation."
            if _CANCEL.fullmatch(text):
                self._asked_pair = None
                self._asked_at = 0.0
                self._asked_request = None
                self._pair_asked_once.discard(frozenset(pair))
                return "Okay, never mind."
            if self._voices.certain and self._voices.known_by.how == "voice":
                self._clear_pair_state()
            else:
                return None  # keep the pending request until answered, cancelled, or expired
        known = self._voices.known_by
        if _is_ambiguous_pair(known) and len(known.between) >= 2:
            group = tuple(known.between)
            key = frozenset(group)
            self._pair_last_at = self._clock()
            if self._said_in_pair is not None and self._said_in_pair[1] == key and _WHO_AM_I.fullmatch(text):
                scope = "both" if len(group) == 2 else "all"
                return f"You told me you're {self._said_in_pair[0].title()}. Since your voices sound alike, I'm only using what you {scope} may do."
            if key not in self._pair_asked_once and _NAME_MATTERS.search(text):
                self._pair_asked_once.add(key)
                self._asked_pair = group
                self._asked_at = self._clock()
                saved_kw = {k: v for k, v in kwargs.items() if k not in ("on_delta", "on_interim")}
                self._asked_request = (text, list(history), self._pair_access(access, group), saved_kw)
                return f"Is this {self._format_choices(group)}?"
        return None

    async def _answer(self, text: str, voice: str | None, taken: str | None, x: np.ndarray, *,
                      history: list[dict[str, str]], access: Any,
                      kwargs: dict[str, Any], lowered_adult: bool = False,
                      consent_voice: str | None = None, consent_certain: bool = False,
                      too_short: bool = False, meeting_only: bool = False) -> str | None:
        """``voice``: whose the picker says it is. ``taken``: also when it is only their session. None: this turn is not about an introduction."""
        if self._meeting is not None and self._clock() - self._touched > EXPIRES_S:
            log.info("introduction dropped: nobody went on with it")
            self._pending_notice = self._expire_notice(self._meeting)
        if meeting_only:
            if self._meeting is None:
                return None
        else:
            if self._forgetting is not None:
                (name, asker), self._forgetting = self._forgetting, None  # what is no confirmation ends the question, and is answered as usual
                if taken == asker and self._clock() - self._touched <= CONFIRM_S:
                    if not text.rstrip().endswith("?") and re.fullmatch(_OPEN + rf"(?:{_DELETE.format(name=re.escape(name))})" + _END, text, re.I):
                        if self._voices.certain:
                            return await self._forget_with_memory(name, asker_account=self._account_for_name(asker))
                        self._forgetting = name, asker
                        return f"I need to hear a little more to be sure it's you. Please say: yes, delete {name.title()}'s voice."
                    if _KEEP.fullmatch(text) or answered(text) is False:
                        return f"Okay, I kept {name.title()}'s voice."
            if self._changing_kind is not None:
                (target, new_role, asker, asked_at), self._changing_kind = self._changing_kind, None
                if self._clock() - asked_at <= CONFIRM_S:
                    ans = answered(text)
                    confirm_change = _parse_change_kind(text)
                    if confirm_change is None and (pref := _CONFIRM_YES_PREFIX.match(text)) is not None:
                        confirm_change = _parse_change_kind(text[pref.end():])
                    is_yes = ans is True or (confirm_change is not None and confirm_change[1] is new_role and confirm_change[0] in (None, target))
                    if is_yes and not text.rstrip().endswith("?"):
                        if (voice == asker and voice != target and self._adult(voice) and self._voices.certain
                                and self.known_by.how == "voice" and await self._introducer_leads_marks(asker, (), x)):
                            return self._apply_kind_change(target, new_role)
                        self._changing_kind = (target, new_role, asker, asked_at)
                        return (f"I need {asker.title()}, recognized from this sentence, to confirm changing {target.title()} "
                                f"to {with_article(new_role.value)}. Or you can change it on the admin page.")
                    if ans is False or _KEEP.fullmatch(text):
                        current = self._roles().get(target, self._default_kind)
                        return f"Okay, I kept {target.title()} as {with_article(current.value)}."
            if (status := await self._status_answer(text, voice, taken, x)) is not None:
                return status
            if self._meeting is None:
                if (change_reply := await self._change_kind_answer(text, voice, x,
                                                                   consent_voice=consent_voice,
                                                                   consent_certain=consent_certain,
                                                                   too_short=too_short)) is not None:
                    return change_reply
                if (pair_reply := await self._pair_answer(text, history, access, kwargs)) is not None:
                    return pair_reply
                return await self._begin(text, voice, taken, x)
        m = self._meeting
        m.silences = 0
        if _CANCEL.fullmatch(text) or _WITHDRAWN.search(text):
            return await self._stop_meeting(m)
        if self._private.search(text):
            return None  # for the core, and not kept; access was already lowered in reply()
        if not len(x):
            if m.awaiting_introducer or m.awaiting_kind:
                return None
            return self._again(m, m.ask) if not m.agreed or m.awaiting_same_person else f"I didn't hear anything there. {m.name.title()}, {m.ask[0].lower()}{m.ask[1:]}"
        if m.awaiting_kind:
            return await self._answer_kind(m, text, voice, x=x, consent_voice=consent_voice,
                                           consent_certain=consent_certain, too_short=too_short)
        if self._awaiting_confirm(m):
            return await self._confirm_same_person(m, text, voice, x=x, consent_voice=consent_voice,
                                                   consent_certain=consent_certain, lowered_adult=lowered_adult,
                                                   too_short=too_short)
        mark = await asyncio.to_thread(self._embed, x)
        known = self._voices.store.scores(mark, channel=self._channel)
        return self._consent(m, text, voice, x, mark, known, consent_voice=consent_voice, consent_certain=consent_certain) if not m.agreed else await self._gather(
            m, text, voice, x, mark, known, lowered_adult=lowered_adult)

    async def _stop_meeting(self, m: _Meeting) -> str:
        title = m.name.title()
        entry = self._in_flight_learn.get(m.name)
        if entry is None:
            self._finish_meeting(m, f"No, we stopped before finishing {title}'s voice, so I saved nothing.")
            return "Okay, I stopped. I saved nothing."
        entry.cancel.set()
        if entry.task is not None and not entry.task.done():
            try:
                await asyncio.shield(entry.task)
            except Exception:
                log.exception("cancelled background learning failed: %s", m.name)
        if entry.committed:
            await asyncio.to_thread(self._revert_learn, m.name, entry)
        if self._in_flight_learn.get(m.name) is entry:
            self._in_flight_learn.pop(m.name, None)
        if entry.revert_failed:
            self._finish_meeting(m, f"No, we stopped while saving {title}'s voice, though I couldn't remove what was just saved.")
            return f"Okay, I stopped, though I couldn't remove what was just saved. Please ask me to forget {title}'s voice."
        self._finish_meeting(m, f"No, we stopped before finishing {title}'s voice, so I saved nothing.")
        return "Okay, I stopped. I saved nothing."

    async def _begin(self, text: str, voice: str | None, taken: str | None, x: np.ndarray) -> str | None:
        self._voices.refresh()
        forgettable = dict.fromkeys((*self._newcomers, *self._voices.store.introduced))
        for name in forgettable:
            if name in self._voices.store.roles and re.fullmatch(rf"\W*(please\s+)?forget\s+(about\s+)?{re.escape(name)}(['’]s voice)?\W*", text, re.I):
                if voice is None and self._adult(taken):
                    return f"I need to hear a little more to be sure it's you. Please say: please forget about {name.title()}'s voice."
                if self._introduced_adult_blocked(voice):
                    return self._newcomer_manage_refusal()
                if voice is None or not self._adult(voice):
                    return "Only an adult whose voice I know can ask me that."
                self._forgetting = name, voice
                return f"That deletes what I learned of {name.title()}'s voice, and I can't undo it. If you want that, please say: yes, delete {name.title()}'s voice."
        if taken is not None and not self._is_child(taken) and _MY_VOICE.fullmatch(text):
            if not self._voices.certain:  # it would be learned as theirs
                return "I need to hear a little more to be sure it's you. Please say: could you please learn my voice better now."
            self._meeting = m = _Meeting(taken, taken, [], agreed=True)
            if len(x) >= MODEL_RATE:
                self._keep(m, x, await asyncio.to_thread(self._embed, x))  # the answers must be in the voice that asked
            m.ask = self._question(m)
            return f"Gladly, {taken.title()}. I'll ask a few questions so I can hear you talk. {m.ask}"
        if self._only_said and _MY_VOICE.fullmatch(text):
            return "I'm not sure enough of your voice for that yet. An adult I do recognize can introduce you, then I'll learn it."
        if voice is None and self.known_by.how == "none" and (name := self._claimed(text)) is not None:
            return (f"Hi! I don't recognize your voice as {name.title()}'s at this microphone. An adult I do recognize can say: "
                    f"meet {name.title()}. Then I'll learn it.")
        everybody = list(dict.fromkeys((*self._newcomers, *self._voices.store.introduced, *(n for n in self._accounts if n.isalpha()))))
        names = [n for n in introduced(text, everybody) if n != taken and (not self._voices.store.has_print_on(n, self._channel) or _AGAIN.match(text))]
        if not names:
            other = _STRANGER.fullmatch(text)
            if other is None:
                return None
            new_name = other[1].lower()
            if new_name in self._voices.store.roles:
                return None
            if not self._allow_new_names:
                if self._adult(voice):
                    return f"Hello, {new_name.title()}! I can't learn your voice yet. Somebody has to add your name to my settings first."
                return None
            if self._adult(taken) and not self._voices.certain:
                return f"I need to hear a little more to be sure it's you. Please say: I would like you to meet {new_name.title()}."
            if self._introduced_adult_blocked(voice):
                return self._newcomer_manage_refusal()
            if not self._adult(voice):
                return (f"I'd love to meet {new_name.title()}, but I didn't recognize your voice, and an adult I know has to introduce people. "
                        "Tell me who you are first, or say that again.")
            assert voice is not None
            if not (new_name.isascii() and new_name.isalpha()) or len(new_name) < 2 or len(new_name) > 40 or new_name.startswith("voice"):
                if new_name.isalpha() and not new_name.isascii():
                    return (f"I can't use {new_name.title()} yet because names here can only use the letters A to Z without accents. "
                            "Please pick a name without accents, or add them on the admin page.")
                if "-" in new_name:
                    return (f"I can't use {new_name.title()} yet because names here can only use the letters A to Z without hyphens. "
                            "Please pick a single name without hyphens, or add them on the admin page.")
                return f"I can't use {new_name.title()} as a name here. Please pick a different first name."
            if (collision := self._name_collision(new_name)) is not None:
                return collision
            if self._max_new_per_day == 0:
                return f"Adding new names by voice is turned off. Please add {new_name.title()} on the admin page first."
            added_today = self._voices.store.added_on(self._today())
            if added_today >= self._max_new_per_day:
                noun = "person" if self._max_new_per_day == 1 else "people"
                return (f"I've already added the limit of {self._max_new_per_day} new {noun} by voice today. "
                        f"You can add {new_name.title()} on the admin page, or try again tomorrow.")
            if (core_refusal := await self._check_new_name_with_core(new_name)) is not None:
                return core_refusal
            intro_mark = await asyncio.to_thread(self._embed, x) if len(x) >= MODEL_RATE else None
            log.info("introduction started for new name")
            return self._meet([new_name], voice, is_new_name=True, introducer_mark=intro_mark)
        if self._adult(taken) and not self._voices.certain:  # it ends with a voice being saved
            return f"I need to hear a little more to be sure it's you. Please say: I would like you to meet {' and '.join(n.title() for n in names)}."
        if self._introduced_adult_blocked(voice):
            return self._newcomer_manage_refusal()
        if not self._adult(voice):
            return (f"I'd love to meet {names[0].title()}, but I didn't recognize your voice, and an adult I know has to introduce people. "
                    "Tell me who you are first, or say that again.")
        if conflict := next((n for n in names if n in self._newcomers and n in self._voices.store.introduced), None):
            return (f"{conflict.title()} was already introduced by voice elsewhere, so I won't link that voice to the "
                    f"{conflict.title()} in my settings. Forget {conflict.title()} first, or change it on the admin page.")
        assert voice is not None
        log.info("introduction started (%d to meet)", len(names))
        intro_mark = await asyncio.to_thread(self._embed, x) if len(x) >= MODEL_RATE else None
        return self._meet(names, voice, introducer_mark=intro_mark)

    async def _check_new_name_with_core(self, name: str) -> str | None:
        checker = getattr(self._brain, "check_voice_name", None)
        if not callable(checker):
            return None
        res = checker(name)
        status = await res if inspect.isawaitable(res) else res
        if status is None:
            return None
        title = name.title()
        if status == "not_identified":
            return (f"I can't add {title} because the core can't use that name "
                    f"(it may already exist there, or adding new people by voice is off). You can add {title} on the admin page.")
        return f"I can't check with the core right now whether I can add {title}, so I didn't start. Please try again in a moment."

    def _name_collision(self, name: str, *, store: ProfileStore | None = None) -> str | None:
        """Refuse or ask again if ``name`` collides with or is too similar to an existing person, device, or account."""
        active_store = self._voices.store if store is None else store
        existing_accounts = {
            a.lower()
            for a in (
                *self._accounts.values(),
                *self._newcomers.values(),
                self._unknown,
                *(v.account for v in active_store.introduced.values()),
            )
        }
        prefix = f"voice-{name}"
        if (
            name in existing_accounts
            or name in self._reserved_names
            or any(a == prefix or a.startswith(f"{prefix}-") for a in existing_accounts)
        ):
            return f"I already have a person, device or account called {name.title()}. Please pick a different name."
        known_people = {
            *self._accounts,
            *self._newcomers,
            *active_store.roles,
            *(r for r in self._reserved_names if r.isalpha()),
        }
        if (close := _too_similar_name(name, known_people)) is not None:
            if close == name:
                return f"I already know somebody called {close.title()}. Please pick a different name."
            return f"That sounds a lot like {close.title()}. Did you mean {close.title()}, or a different name?"
        return None

    def _claimed(self, text: str) -> str | None:
        """The known person this sentence says it is from."""
        claim = _I_AM.fullmatch(text)
        word = claim[1] if claim else ""
        return next((n for n in self._voices.voice_of.values() if word.lower() == n), None)

    def _is_child(self, name: str) -> bool:
        return name in self._children or self._roles().get(name) is Role.CHILD

    def _question(self, m: _Meeting) -> str:
        questions = CHILD_QUESTIONS if protections_for(self._meeting_role(m)).simple_questions else QUESTIONS
        return questions[m.turns % len(questions)]

    def _voice_newcomers_can_manage(self) -> bool:
        if self._newcomers_manage_override is not None:
            return bool(self._newcomers_manage_override() if callable(self._newcomers_manage_override) else self._newcomers_manage_override)
        return bool(getattr(self._brain, "voice_newcomers_can_manage", False))

    def _introduced_adult_blocked(self, voice: str | None) -> bool:
        if voice is None or voice in self._children or voice not in self._voices.store.introduced:
            return False
        role = self._voices.store.roles.get(voice)  # the saved kind: also one capped now is told why
        if role is None or not protections_for(role).can_introduce:
            return False
        return not self._voice_newcomers_can_manage() or not protections_for(self._roles()[voice]).can_introduce

    def _newcomer_manage_refusal(self) -> str:
        most = newcomer_cap(self._brain)
        if most is not None and not protections_for(most).can_introduce:
            return (f"People introduced by voice count as {with_article(most.value)} at most here, "
                    "so they can't introduce others, change anybody's kind or forget voices.")
        return "People introduced by voice can't introduce others, change anybody's kind or forget voices until that is allowed on the admin page."

    def _adult(self, voice: str | None) -> bool:
        if voice is None or voice in self._children:
            return False
        if voice in self._voices.store.introduced and not self._voice_newcomers_can_manage():
            return False
        role = self._roles().get(voice)
        return role is not None and protections_for(role).can_introduce

    def _meet(self, names: list[str], introducer: str, *, is_new_name: bool = False,
              introducer_mark: np.ndarray | None = None) -> str:
        name = names[0]
        self._meeting = m = _Meeting(
            name, introducer, names[1:], last_clear_voice=introducer,
            is_new_name=is_new_name, introducer_mark=introducer_mark,
        )
        if is_new_name and self._ask_kind:
            m.awaiting_kind = True
            m.kind_asked = True
            m.ask = f"{introducer.title()}, is {name.title()} {format_kind_choices()}?"
            return f"Hi {name.title()}, nice to meet you! {m.ask}"
        m.kind = self._default_kind if is_new_name else (Role.CHILD if name in self._children else self._voices.store.roles.get(name, self._default_kind))
        return self._ask_consent(m)

    def _ask_consent(self, m: _Meeting) -> str:
        m.ask = "If I may learn your voice, please say: yes, you can learn my voice."
        if protections_for(self._meeting_role(m)).consent_by_introducer:
            m.ask = f"{m.introducer.title()}, if I may learn {m.name.title()}'s voice, please say: yes, you can learn {m.name.title()}'s voice."
            return f"Hi {m.name.title()}! {m.ask}"
        return f"Hi {m.name.title()}{', nice to meet you' if m.name not in self._voices.store.roles else ''}! {m.ask}"

    async def _answer_kind(self, m: _Meeting, text: str, voice: str | None, *, x: np.ndarray,
                           consent_voice: str | None = None, consent_certain: bool = False,
                           too_short: bool = False) -> str | None:
        role = _parse_kind_answer(text)
        if role is None:
            return self._again(m, f"Please answer with {format_kind_choices()}. {m.ask}")
        ok = await self._matches_introducer(
            m.name, m.introducer, m.introducer_mark, m.marks,
            voice=voice, consent_voice=consent_voice, consent_certain=consent_certain,
            too_short=too_short, x=x, last_clear_voice=m.last_clear_voice,
        )
        if not ok:
            return self._again(m, f"I need {m.introducer.title()} to answer that. {m.ask}")
        m.kind = role
        m.awaiting_kind = False
        m.missed = 0
        return self._ask_consent(m)

    async def _matches_introducer(self, target: str, introducer: str, introducer_mark: np.ndarray | None,
                                  newcomer_marks: Collection[np.ndarray], *,
                                  voice: str | None, consent_voice: str | None, consent_certain: bool,
                                  too_short: bool, x: np.ndarray, last_clear_voice: str = "") -> bool:
        """True only when ``x`` is clearly the introducer (never the newcomer, another voice, or unclear/TV)."""
        c_voice = consent_voice if consent_voice is not None else voice
        if voice == target or consent_voice == target:
            return False
        if not self._adult(introducer) or not len(x):
            return False
        if c_voice == introducer and c_voice != target and consent_certain:
            return await self._introducer_leads_marks(introducer, newcomer_marks, x)
        if too_short and last_clear_voice == introducer:
            if float(np.sqrt(np.mean(np.square(x)))) < MIN_RMS:
                return False
            mark = await asyncio.to_thread(self._embed, x)
            scores = self._voices.store.scores(mark, channel=self._channel)
            short_threshold = float(getattr(self._voices._picker, "_short_threshold", 0.3))
            if scores.get(introducer, -1.0) >= short_threshold and self._introducer_clear_marks(introducer, newcomer_marks, mark, scores, scores.get(introducer, -1.0)):
                return True
        if introducer_mark is not None and float(np.sqrt(np.mean(np.square(x)))) >= MIN_RMS:
            mark = await asyncio.to_thread(self._embed, x)
            scores = self._voices.store.scores(mark, channel=self._channel)
            intro_score = scores.get(introducer, -1.0)
            short_threshold = float(getattr(self._voices._picker, "_short_threshold", 0.3))
            if (intro_score >= short_threshold
                    and cosine(introducer_mark, mark) >= KNOWN_MIN
                    and self._introducer_clear_marks(introducer, newcomer_marks, mark, scores, intro_score)):
                return True
        return False

    def _above_cap_refusal(self, target: str, new_role: Role) -> str | None:
        most = newcomer_cap(self._brain)
        if most is None or counted_as(new_role, most) is new_role:
            return None
        return (f"People introduced by voice count as {with_article(most.value)} at most here, so I'm still treating "
                f"{target.title()} as {with_article(self._roles()[target].value)}. That limit is set on the admin page.")

    def _apply_kind_change(self, target: str, new_role: Role) -> str:
        with changing(self._profiles, reads=getattr(self._embed, "front_end", "")) as store:
            if target not in store.roles:
                return f"I don't know {target.title()}'s voice yet."
            if target not in store.introduced or target in self._children:
                return f"You can change {target.title()} on the admin page."
            if (refusal := self._above_cap_refusal(target, new_role)) is not None:  # the limit can drop while one confirms
                return refusal
            store.roles[target] = new_role
        self._voices.refresh()
        if self._last_added is not None and self._last_added.name == target:
            self._last_added = replace(self._last_added, kind=new_role)
        return f"Okay, I'm treating {target.title()} as {with_article(new_role.value)} now."

    async def _change_kind_answer(self, text: str, voice: str | None, x: np.ndarray, *,
                                  consent_voice: str | None, consent_certain: bool,
                                  too_short: bool) -> str | None:
        parsed = _parse_change_kind(text)
        if parsed is None:
            return None
        raw_target, new_role = parsed
        self._voices.refresh()
        if raw_target is None:
            if self._last_added is None:
                return None
            target = self._last_added.name
        else:
            target = raw_target
            if target not in self._voices.store.roles:
                return None
        # Only voice-introduced profiles without a configured child restriction can have their kind changed by voice.
        if target not in self._voices.store.introduced or target in self._children:
            return f"You can change {target.title()} on the admin page."
        if (refusal := self._above_cap_refusal(target, new_role)) is not None:
            return refusal
        in_window = (
            self._last_added is not None
            and self._last_added.name == target
            and self._change_kind_s > 0
            and self._clock() - self._last_added.at <= self._change_kind_s
        )
        if in_window:
            assert self._last_added is not None
            la = self._last_added
            is_introducer = await self._matches_introducer(
                target, la.introducer, la.introducer_mark, la.newcomer_marks,
                voice=voice, consent_voice=consent_voice, consent_certain=consent_certain,
                too_short=too_short, x=x, last_clear_voice=la.introducer,
            )
            if is_introducer:
                return self._apply_kind_change(target, new_role)
            if voice == target or consent_voice == target:
                return (f"You can't change your own kind by voice. Ask {la.introducer.title()}, "
                        f"use the admin page, or have another adult I recognize from this sentence confirm once.")
        if voice == target:
            return "You can't change your own kind by voice. Use the admin page, or have another adult I recognize from this sentence confirm once."
        if self._introduced_adult_blocked(voice):
            return self._newcomer_manage_refusal()
        if self._adult(voice) and self._voices.certain and self.known_by.how == "voice":
            assert voice is not None
            self._changing_kind = (target, new_role, voice, self._clock())
            return (f"Changing {target.title()} to {with_article(new_role.value)} needs confirmation. "
                    f"{voice.title()}, please say: yes, change {target.title()} to {with_article(new_role.value)}. "
                    "Or you can change it on the admin page.")
        return (f"Changing {target.title()} needs the admin page, "
                "or an adult I recognize from this sentence who confirms once.")

    def _consent(self, m: _Meeting, text: str, voice: str | None, x: np.ndarray, mark: np.ndarray, known: dict[str, float],
                 *, consent_voice: str | None = None, consent_certain: bool = False) -> str | None:
        name = m.name.title()
        needs_introducer = protections_for(self._meeting_role(m)).consent_by_introducer
        answer = answered(text)
        others = max((s for n, s in known.items() if n != m.name), default=-1.0)
        theirs = voice in (None, m.name) and others < OTHER_MAX  # it can be the person who is asked
        c_voice = (consent_voice if consent_voice is not None else voice) if needs_introducer else voice
        if needs_introducer and answer and c_voice in (None, m.introducer) and not consent_certain:
            return self._again(m, f"I need to hear a little more to be sure it's you. {m.ask}")
        if (c_voice == m.introducer or (answer is False and self._adult(c_voice)) if needs_introducer else theirs) and answer is not None:
            if not answer:
                self._outcomes[m.name] = f"No, I didn't learn {name}'s voice because you said no."
                return self._next(m, f"That's fine. I won't learn {name}'s voice.")
            if not needs_introducer and m.name in known and (len(x) < MODEL_RATE or known[m.name] < CLAIM_MIN):
                return self._again(m, f"I can't tell yet that this is {name}. {m.ask}")
            m.agreed = True
            if not needs_introducer:
                self._keep(m, x, mark)
            m.ask = self._question(m)
            return f"Thank you! I'll ask a few questions so I can hear you talk. {m.ask}"
        if answer is not None:
            return self._again(m, m.ask if needs_introducer else f"I need to hear that from {name}. {name}, {m.ask[0].lower()}{m.ask[1:]}")
        if not theirs or needs_introducer or text.rstrip().endswith("?"):  # other talk goes on meanwhile, and gets its own answer
            return self._again(m, None)
        return self._again(m, f"{name}, {m.ask[0].lower()}{m.ask[1:]}")

    def _again(self, m: _Meeting, line: str | None) -> str | None:
        """Not answered. After a few of these the question is dropped, and what was said goes to the core."""
        m.missed += 1
        if m.missed < MOST_MISSED:
            return line
        log.info("introduction dropped: no answer")
        name = m.name.title()
        self._finish_meeting(m, f"No, I stopped trying to learn {name}'s voice because I didn't get an answer, so I saved nothing.")
        self._pending_notice = f"I stopped trying to learn {name}'s voice because I didn't get an answer, so I saved nothing. Say meet {name} when you're ready."
        return None

    def _keep(self, m: _Meeting, x: np.ndarray, mark: np.ndarray) -> None:
        if len(x) >= MODEL_RATE:
            m.clips.append(x)
            m.marks.append(mark)

    def _meeting_match(self, m: _Meeting, mark: np.ndarray, known: Mapping[str, float]) -> tuple[bool, bool, str]:
        other_scores = {n: s for n, s in known.items() if n != m.name}
        closest_name = max(other_scores, key=lambda n: other_scores[n], default="")
        closest = other_scores.get(closest_name, -1.0)
        own = cosine(np.mean(m.marks, axis=0), mark) if m.marks else known.get(m.name)
        margin = self._voice_policy().margin
        matches_meeting = bool(m.marks) and own is not None and own >= SAME_VOICE_MIN and own > closest
        near_tie = bool(m.marks) and own is not None and own >= SAME_VOICE_MIN and own >= closest - margin and not matches_meeting
        return matches_meeting, near_tie, closest_name

    def _revert_learn(self, name: str, entry: _InFlightLearn) -> None:
        if not entry.committed:
            return
        try:
            with changing(self._profiles, reads=getattr(self._embed, "front_end", "")) as store:
                if entry.had_before and entry.before is not None:
                    store.replace(name, entry.before)
                elif name in store.roles:
                    store.forget(name)
                if entry.marked_day is not None:
                    store.unmark_added(entry.marked_day)
            entry.marked_day = None
            entry.committed = False
            entry.revert_failed = False
            self._saved_names.discard(name)
            self._voices.refresh()
        except Exception as e:
            entry.revert_failed = True
            log.exception("could not remove cancelled voice save for %s: %s", name, type(e).__name__)

    async def _finish_cancelled_learn(self, name: str, entry: _InFlightLearn, audience: frozenset[str] = frozenset()) -> None:
        title = name.title()
        if entry.committed:
            await asyncio.to_thread(self._revert_learn, name, entry)
        if self._in_flight_learn.get(name) is entry:
            self._in_flight_learn.pop(name, None)
        if entry.revert_failed:
            self._outcomes[name] = f"No, we stopped while saving {title}'s voice, though I couldn't remove what was just saved."
            self._queue_outcome_notice(
                name,
                f"I stopped learning {title}'s voice, though I couldn't remove what was just saved. Please ask me to forget {title}'s voice.",
                audience,
            )
        else:
            self._outcomes[name] = f"No, we stopped before finishing {title}'s voice, so I saved nothing."

    def _reconcile_learn(self, m: _Meeting, entry: _InFlightLearn) -> None:
        done = entry.task
        if done is None:
            return
        audience = self._outcome_audience(m)
        if entry.cancel.is_set():
            bg = asyncio.create_task(self._finish_cancelled_learn(m.name, entry, audience))
            self._bg_tasks.add(bg)
            bg.add_done_callback(self._bg_tasks.discard)
            return
        if self._in_flight_learn.get(m.name) is entry:
            self._in_flight_learn.pop(m.name, None)
        if done.cancelled():
            return
        name = m.name.title()
        self._voices.refresh()
        if (exc := done.exception()) is not None:
            log.exception("background learning failed: %s", type(exc).__name__)
            if self._meeting is m:
                if m.name in self._saved_names:
                    self._finish_meeting(m, f"Yes, I saved {name}'s voice, though something went wrong right after.")
                    self._queue_meeting_outcome(
                        m,
                        f"I saved {name}'s voice, though something went wrong right after. Ask me if I know your voice to check.",
                        f"I saved {name}'s voice, though something went wrong right after. Ask me if I know {name}'s voice to check.",
                    )
                else:
                    self._finish_meeting(m, f"No, something went wrong while learning {name}'s voice, so I saved nothing.")
                    self._queue_meeting_outcome(m, f"Something went wrong while learning {name}'s voice, so I saved nothing.")
            return
        other = done.result()
        if self._meeting is not m:
            return
        if other == _CANCELLED:
            self._finish_meeting(m, f"No, we stopped before finishing {name}'s voice, so I saved nothing.")
            self._queue_meeting_outcome(m, f"Okay, I stopped learning {name}'s voice. I saved nothing.")
        elif other == _NAME_COLLISION:
            self._finish_meeting(m, f"No, I already know somebody called {name} or with a similar name, so I saved nothing.")
            self._queue_meeting_outcome(m, f"I already know somebody called {name} or with a similar name, so I saved nothing.")
        elif other == _CROSS_CHANNEL_MISMATCH:
            if m.introducer == m.name:
                self._finish_meeting(m, f"No, that didn't sound enough like the {name} I already know, so I saved nothing.")
                self._queue_meeting_outcome(m, f"That didn't sound enough like the {name} I know, so I saved nothing.")
            else:
                other_ch = VoiceChannel.CALL if self._channel is VoiceChannel.HOUSE else VoiceChannel.HOUSE
                where = _channel_place(other_ch)
                m.awaiting_same_person = True
                m.awaiting_introducer = False
                m.other_channel = other_ch
                m.missed = 0
                m.confirm_fails = 0
                m.ask = f"{name} sounds different from the {name} I know from {where}. Is it the same person?"
        elif other == _NEEDS_INTRODUCER_CONFIRM:
            self._ask_introducer_confirm(m)
        elif other == m.name:
            self._finish_meeting(m, f"No, that didn't sound enough like the {name} I already know, so I saved nothing.")
            self._queue_meeting_outcome(m, f"That didn't sound enough like the {name} I know, so I saved nothing.")
        elif other is None:
            hits = collisions_for(self._voices.store, m.name, self._voice_policy(), channel=self._channel)
            device_names = set(self._voices.voice_of.values())
            others = sorted({(h.b if h.a == m.name else h.a) for h in hits if (h.b if h.a == m.name else h.a) in device_names})
            if others:
                titles = [o.title() for o in others]
                who = titles[0] if len(titles) == 1 else f"{', '.join(titles[:-1])} and {titles[-1]}"
                self._newly_close.add(m.name)
                self._finish_meeting(m, f"Yes, I finished learning {name}'s voice, though you and {who} sound a lot alike.")
                note = ""
                if m.is_new_name:
                    role = self._meeting_role(m)
                    self._record_last_added(m, role)
                    note = f" {self._announcement_for_new(m.name, role, asked=m.kind_asked)}"
                self._queue_meeting_outcome(
                    m,
                    f"Thank you, {name}! I know your voice now. To me you and {who} sound a lot alike. When I'm not sure, I'll ask who it is.",
                    f"I know {name}'s voice now. To me {name} and {who} sound a lot alike. When I'm not sure, I'll ask who it is.{note}",
                )
            else:
                self._finish_meeting(m, f"Yes, I finished learning {name}'s voice.")
                note = ""
                if m.is_new_name:
                    role = self._meeting_role(m)
                    self._record_last_added(m, role)
                    note = f" {self._announcement_for_new(m.name, role, asked=m.kind_asked)}"
                self._queue_meeting_outcome(
                    m,
                    f"Thank you, {name}! I know your voice now. You can ask me anything you like.",
                    f"I know {name}'s voice now.{note}",
                )
        else:
            self._finish_meeting(m, f"No, I could not learn {name}'s voice because it sounded too much like {other.title()}'s, so I saved nothing.")
            self._queue_meeting_outcome(
                m,
                f"{name}, you sound too much like {other.title()} for me to tell you apart, so I could not learn your voice yet and saved nothing.",
                f"I could not learn {name}'s voice because it sounded too much like {other.title()}'s, so I saved nothing.",
            )

    def _confirm_retry(self, m: _Meeting, line: str) -> str | None:
        if m.awaiting_introducer:
            m.confirm_fails += 1
            if m.confirm_fails >= CONFIRM_FAILS:
                name = m.name.title()
                self._outcomes[m.name] = f"No, {m.introducer.title()} didn't confirm {name}'s voice, so I saved nothing."
                return self._next(m, f"I didn't get confirmation from {m.introducer.title()}, so I saved nothing. You can try again whenever you're ready.")
            return line
        return self._again(m, line)

    def _introducer_clear_marks(self, introducer: str, newcomer_marks: Collection[np.ndarray],
                                mark: np.ndarray, scores: Mapping[str, float], intro_score: float) -> bool:
        """True when ``intro_score`` clears any close pair and leads every other saved voice and the newcomer by ``AHEAD_MIN``."""
        if unclear_pair(introducer, scores, self._voices.close_pairs, self._voice_policy().margin):
            return False
        other_saved = max((s for n, s in scores.items() if n != introducer), default=-1.0)
        if intro_score - other_saved <= AHEAD_MIN:
            return False
        return not (newcomer_marks and intro_score - cosine(np.mean(list(newcomer_marks), axis=0), mark) <= AHEAD_MIN)

    def _introducer_clear(self, m: _Meeting, mark: np.ndarray, scores: Mapping[str, float], intro_score: float) -> bool:
        return self._introducer_clear_marks(m.introducer, m.marks, mark, scores, intro_score)

    async def _introducer_leads_marks(self, introducer: str, newcomer_marks: Collection[np.ndarray], x: np.ndarray) -> bool:
        if not len(x):
            return False
        mark = await asyncio.to_thread(self._embed, x)
        scores = self._voices.store.scores(mark, channel=self._channel)
        return self._introducer_clear_marks(introducer, newcomer_marks, mark, scores, scores.get(introducer, -1.0))

    async def _introducer_leads(self, m: _Meeting, x: np.ndarray) -> bool:
        """True when ``x`` leads every other saved voice and the newcomer's sample for ``m.introducer``."""
        return await self._introducer_leads_marks(m.introducer, m.marks, x)

    async def _short_yes_ok(self, m: _Meeting, x: np.ndarray) -> bool:
        """Accept a too-short yes when the last clear turn in this introduction was the introducer's
        and this utterance is alike enough to them and clearly ahead of everybody else and the newcomer."""
        if m.last_clear_voice != m.introducer or not len(x):
            return False
        if float(np.sqrt(np.mean(np.square(x)))) < MIN_RMS:
            return False
        mark = await asyncio.to_thread(self._embed, x)
        scores = self._voices.store.scores(mark, channel=self._channel)
        intro_score = scores.get(m.introducer, -1.0)
        short_threshold = float(getattr(self._voices._picker, "_short_threshold", 0.3))
        if intro_score < short_threshold:
            return False
        return self._introducer_clear(m, mark, scores, intro_score)

    async def _confirm_same_person(self, m: _Meeting, text: str, voice: str | None, *,
                                   x: np.ndarray | None = None,
                                   consent_voice: str | None = None, consent_certain: bool = False,
                                   lowered_adult: bool = False, too_short: bool = False) -> str | None:
        name = m.name.title()
        where = _channel_place(m.other_channel or VoiceChannel.CALL)
        answer = answered(text)
        if answer is None and not text.rstrip().endswith("?") and re.fullmatch(
            _OPEN + rf"(?:yes|yeah|yep|yup)\W+(?:it(?:'s|’s| is| was)|that(?:'s|’s| is| was)|he(?:'s|’s| is| was)|she(?:'s|’s| is| was)|they(?:'re|’re| are| were))\s+(?:the same(?: person| one)?|{re.escape(m.name)}(?:\s+speaking)?)" + _END,
            text, re.I,
        ):
            answer = True
        if answer is True:
            if m.awaiting_introducer:
                c_voice = consent_voice if consent_voice is not None else voice
                if c_voice == m.introducer and c_voice != m.name and self._adult(c_voice) and consent_certain:
                    if x is None or not await self._introducer_leads(m, x):
                        return self._confirm_retry(m, f"I need {m.introducer.title()} to confirm that was {name}. {m.ask}")
                    m.awaiting_same_person = False
                    m.awaiting_introducer = False
                    m.confirm_fails = 0
                    m.short_asked = False
                    return await self._save_meeting(m, confirmed_same_person=False, confirmed_introducer=True)
                if too_short:
                    if x is not None and await self._short_yes_ok(m, x):
                        m.awaiting_same_person = False
                        m.awaiting_introducer = False
                        m.confirm_fails = 0
                        m.short_asked = False
                        return await self._save_meeting(m, confirmed_same_person=False, confirmed_introducer=True)
                    if not m.short_asked:
                        m.short_asked = True
                        return f"{m.introducer.title()}, please say: yes, that was {name}."
                    self._outcomes[m.name] = f"No, I wasn't sure enough that it was {m.introducer.title()}, so I didn't save {name}'s voice."
                    return self._next(
                        m,
                        f"I still couldn't tell that it was you, {m.introducer.title()}, so I didn't save {name}'s voice. You can try again later.",
                    )
                return self._confirm_retry(m, f"I need {m.introducer.title()} to confirm that was {name}. {m.ask}")
            if voice == m.introducer and voice != m.name and self._adult(voice) and self.certain:
                m.awaiting_same_person = False
                m.awaiting_introducer = False
                m.confirm_fails = 0
                return await self._save_meeting(m, confirmed_same_person=True, confirmed_introducer=True)
            if voice is None and lowered_adult and consent_voice == m.introducer:
                self._outcomes[m.name] = f"No, I wasn't sure enough that it was {m.introducer.title()}, so I left {name}'s voice as it was."
                return self._next(
                    m,
                    f"I'm not sure enough that it's you, {m.introducer.title()}, so I left {name}'s voice as it was. You can try again later.",
                )
            if voice is None and consent_voice == m.introducer:
                return self._confirm_retry(m, f"I need to hear a little more to be sure it's you, {m.introducer.title()}. {m.ask}")
            return self._confirm_retry(m, f"I need {m.introducer.title()} to confirm whether that's the same {name}. {m.ask}")
        if answer is False:
            c_voice = consent_voice if consent_voice is not None else voice
            if c_voice == m.introducer or self._adult(c_voice):
                if m.awaiting_introducer:
                    self._outcomes[m.name] = f"No, {m.introducer.title()} didn't confirm {name}'s voice, so I saved nothing."
                    return self._next(m, f"Okay, I didn't save {name}'s voice. I saved nothing.")
                self._outcomes[m.name] = f"No, I didn't save {name}'s voice because it sounded different from the {name} I know from {where}, so I saved nothing."
                return self._next(m, f"Okay, I won't save that as {name}'s voice. I saved nothing.")
            what = f"that was {name}" if m.awaiting_introducer else f"whether that's the same {name}"
            return self._confirm_retry(m, f"I need {m.introducer.title()} to tell me {what}. {m.ask}")
        if m.awaiting_introducer:
            return None
        return self._again(m, None)

    async def _save_meeting(self, m: _Meeting, *, confirmed_same_person: bool = False,
                            confirmed_introducer: bool = False) -> str:
        name = m.name.title()
        if m.is_new_name and (core_refusal := await self._check_new_name_with_core(m.name)) is not None:
            self._outcomes[m.name] = f"No, I couldn't save {name}'s voice because the core can't use that name."
            return self._next(m, f"I didn't save {name}'s voice. {core_refusal}")
        if (pending := self._in_flight_learn.get(m.name)) is not None and pending.task is not None and not pending.task.done():
            return f"I'm still finishing saving {name}'s voice. Ask me in a moment if I know your voice."
        cancel = threading.Event()
        entry = _InFlightLearn(task=None, cancel=cancel)
        self._in_flight_learn[m.name] = entry
        learn_kw: dict[str, Any] = {}
        if confirmed_same_person:
            learn_kw["confirmed_same_person"] = True
        if not confirmed_introducer and self._needs_introducer_confirm(m):
            learn_kw["require_introducer_confirm"] = True
        if m.kind is not None:
            learn_kw["role_override"] = m.kind
        if m.is_new_name:
            learn_kw["introduced_by"] = m.introducer
        task = asyncio.create_task(asyncio.to_thread(self._learn, m.name, m.clips, **learn_kw))
        entry.task = task
        try:
            other = await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(lambda _done, meeting=m, state=entry: self._reconcile_learn(meeting, state))
            raise
        if entry.cancel.is_set() and entry.committed:
            await asyncio.to_thread(self._revert_learn, m.name, entry)
            other = _CANCELLED
        if self._in_flight_learn.get(m.name) is entry:
            self._in_flight_learn.pop(m.name, None)
        if other == _CANCELLED:
            self._outcomes[m.name] = f"No, we stopped before finishing {name}'s voice, so I saved nothing."
            return self._next(m, "Okay, I stopped. I saved nothing.")
        if other == _NAME_COLLISION:
            self._outcomes[m.name] = f"No, I already know somebody called {name} or with a similar name, so I saved nothing."
            return self._next(m, f"I already know somebody called {name} or with a similar name, so I saved nothing.")
        if other == _CROSS_CHANNEL_MISMATCH:
            if m.introducer == m.name:
                self._outcomes[m.name] = f"No, that didn't sound enough like the {name} I already know, so I saved nothing."
                return self._next(m, f"That didn't sound enough like the {name} I know, so I saved nothing.")
            other_ch = VoiceChannel.CALL if self._channel is VoiceChannel.HOUSE else VoiceChannel.HOUSE
            where = _channel_place(other_ch)
            m.awaiting_same_person = True
            m.awaiting_introducer = False
            m.other_channel = other_ch
            m.missed = 0
            m.confirm_fails = 0
            m.ask = f"{name} sounds different from the {name} I know from {where}. Is it the same person?"
            return m.ask
        if other == _NEEDS_INTRODUCER_CONFIRM:
            return self._ask_introducer_confirm(m)
        if other == m.name:
            self._outcomes[m.name] = f"No, that didn't sound enough like the {name} I already know, so I saved nothing."
            return self._next(m, f"That didn't sound enough like the {name} I know, so I saved nothing.")
        if other is None:
            hits = collisions_for(self._voices.store, m.name, self._voice_policy(), channel=self._channel)
            device_names = set(self._voices.voice_of.values())
            others = sorted({(h.b if h.a == m.name else h.a) for h in hits if (h.b if h.a == m.name else h.a) in device_names})
            if others:
                titles = [o.title() for o in others]
                who = titles[0] if len(titles) == 1 else f"{', '.join(titles[:-1])} and {titles[-1]}"
                self._newly_close.add(m.name)
                line = (f"Thank you, {name}! I know your voice now. "
                        f"To me you and {who} sound a lot alike. When I'm not sure, I'll ask who it is.")
                self._outcomes[m.name] = f"Yes, I finished learning {name}'s voice, though you and {who} sound a lot alike."
            else:
                line = f"Thank you, {name}! I know your voice now. You can ask me anything you like."
                self._outcomes[m.name] = f"Yes, I finished learning {name}'s voice."
            if m.is_new_name:
                role = self._meeting_role(m)
                self._record_last_added(m, role)
                line = f"{line} {self._announcement_for_new(m.name, role, asked=m.kind_asked)}"
            return self._next(m, line)
        if m.turns >= MOST_TURNS:
            self._outcomes[m.name] = f"No, I could not learn {name}'s voice because it sounded too much like {other.title()}'s, so I saved nothing."
            return self._next(m, f"{name}, you sound too much like {other.title()} for me to tell you apart, so I could not learn your voice yet and saved nothing. Try again closer to the microphone or in a quieter room.")
        first_time = m.close_to != other
        m.close_to = other
        m.ask = self._question(m)
        if first_time:
            return f"{name}, you sound a lot like {other.title()} to me so far, so I'm going to listen a bit longer to try to tell you apart. {m.ask}"
        return f"Still a bit too close to {other.title()} to tell you apart. {m.ask}"

    async def _gather(self, m: _Meeting, text: str, voice: str | None, x: np.ndarray, mark: np.ndarray, known: dict[str, float],
                      *, lowered_adult: bool = False) -> str | None:
        name = m.name.title()
        closest = max((s for n, s in known.items() if n != m.name), default=-1.0)
        own = cosine(np.mean(m.marks, axis=0), mark) if m.marks else known.get(m.name)
        matches_meeting, near_tie, closest_name = self._meeting_match(m, mark, known)
        child_first = protections_for(self._meeting_role(m)).consent_by_introducer and not m.marks
        if (lowered_adult or voice not in (None, m.name)) and not matches_meeting and not (lowered_adult and child_first):
            if near_tie and m.ask:
                m.turns += 1
                if m.turns >= MOST_TURNS:
                    self._outcomes[m.name] = f"No, I couldn't tell {name} apart from {closest_name.title()}, so I saved nothing."
                    return self._next(m, f"I can't tell {name} apart from {closest_name.title()}, so I saved nothing. We can try again later.")
                return f"I couldn't tell you and {closest_name.title()} apart just then. {name}, please tell me again: {m.ask[0].lower()}{m.ask[1:]}"
            return None  # somebody else (clear adult below KNOWN_WELL gets guest explanation in reply())
        if not _SKIP.fullmatch(text):
            log.info("introduction: %.1f s, like the answers before %s, like a known voice %.2f", len(x) / MODEL_RATE,
                     "-" if own is None else f"{own:.2f}", closest)
            least = SAME_VOICE_MIN if m.marks else CLAIM_MIN
            if (own is None and closest >= OTHER_MAX) or (own is not None and (own < least or own <= closest)):
                m.turns += 1
                if m.turns >= MOST_TURNS:
                    self._outcomes[m.name] = f"No, I couldn't hear {name} clearly enough, so I saved nothing."
                    return self._next(m, f"I can't hear {name} clearly enough, so I saved nothing. We can try again later.")
                return f"I think that was somebody else. {name}, {m.ask[0].lower()}{m.ask[1:]}"
            self._keep(m, x, mark)
        m.turns += 1
        if m.seconds >= ENOUGH_S or m.turns >= MOST_TURNS:
            if m.seconds < LEAST_S:
                self._outcomes[m.name] = f"No, I didn't hear enough of {name}'s voice to learn it, so I saved nothing."
                return self._next(m, f"I didn't hear enough to learn your voice, {name}, so I saved nothing. We can try again later.")
            return await self._save_meeting(m)
        m.ask = self._question(m)
        if m.seconds >= ENOUGH_S / 2 and not m.halfway:
            m.halfway = True
            return f"Thanks, we're more than halfway. {m.ask}"
        return f"Thank you. {m.ask}"

    def _next(self, m: _Meeting, line: str) -> str:
        self._meeting = None
        return f"{line} {self._meet(m.then, m.introducer)}" if m.then else line

    # -- the voices ------------------------------------------------------------------------------------------------------
    def _collision_blocker(self, store: ProfileStore, name: str, marks: list[np.ndarray], normed: list[np.ndarray],
                           own: float, *, practice: bool, confirmed_same_person: bool = False) -> str | None:
        policy = self._voice_policy()
        new_print = _unit(np.mean(normed, axis=0))
        others: dict[str, float] = {}
        reverse_gaps: dict[str, float] = {}
        reverse_cross: dict[str, float] = {}
        for n in store.roles:
            if n == name:
                continue
            rows_n, _ = store.prints_for_check(n, self._channel)
            if not rows_n:
                continue
            prints_n = [c for c, _, _ in rows_n]
            others[n] = float(np.mean([max(cosine(c, e) for c in prints_n) for e in normed]))
            groups = store.clip_groups_for_check(n, self._channel)
            group_means = [_unit(np.mean(g, axis=0)) for g in groups]
            g_list = [
                _best_own_score(e, gclips, j, [m for gj, m in enumerate(group_means) if gj != gi], prints_n) - cosine(new_print, e)
                for gi, gclips in enumerate(groups) for j, e in enumerate(gclips)
            ]
            reverse_gaps[n] = float(np.mean(g_list)) if g_list else float("inf")
            reverse_cross[n] = max((cosine(new_print, e) for gclips in groups for e in gclips), default=-1.0)
        gaps = {n: min(own - others[n], reverse_gaps[n]) for n in others}
        # Only reject on APART_MIN when the pair actually reaches the active recognition threshold.
        close_hits = [n for n in others if gaps[n] < APART_MIN and max(others[n], reverse_cross[n]) >= policy.threshold]
        if close_hits:
            return min(close_hits, key=lambda n: gaps[n])
        nearest = max(others, key=lambda n: others[n]) if others else None
        if name in store.roles:
            own_rows, own_fallback = store.prints_for_check(name, self._channel)
            if own_rows:
                own_prints = [c for c, _, _ in own_rows]
                alike = float(np.mean([max(cosine(c, e) for c in own_prints) for e in normed]))
                log.info("like the voice it is added to %.2f", alike)
                if alike < KNOWN_MIN or (nearest is not None and alike - others[nearest] < AHEAD_MIN):
                    if own_fallback is not None and not practice:
                        if not confirmed_same_person:
                            return _CROSS_CHANNEL_MISMATCH
                    else:
                        return name
        role = Role.CHILD if self._is_child(name) else store.roles.get(name, Role.ADULT)
        candidate = ProfileStore(
            roles=dict(store.roles),
            _prints={k: list(v) for k, v in store._prints.items()},
            _clips={k: list(v) for k, v in store._clips.items()},
            _next_group=store._next_group,
        )
        candidate.enroll(name, role, marks, add=True, practice=practice, channel=self._channel)
        for col in collisions_for(candidate, name, policy, channel=self._channel):
            if col.kind == "indistinguishable":
                return col.b if col.a == name else col.a
        for other in store.roles:
            if other == name or store.prints_for_check(other, self._channel)[1] is None:
                continue
            col = compare_for_check(candidate, name, other, policy, channel=self._channel)
            if col is not None and col.kind == "indistinguishable":
                return other
        return None

    def _learn(self, name: str, clips: list[np.ndarray], *, practice: bool = False, confirmed_same_person: bool = False,
               require_introducer_confirm: bool = False, role_override: Role | None = None,
               introduced_by: str | None = None) -> str | None:
        """Saves the voice. Or nothing, and returns why: the known voice it is too much like, ``name`` when it is too unlike
        that known voice on this channel, ``_CROSS_CHANNEL_MISMATCH`` when it is unlike their print on the other channel and
        needs the introducing adult's yes, ``_NEEDS_INTRODUCER_CONFIRM`` when a known adult must confirm before saving,
        or ``_CANCELLED`` if cancelled before keeping the save."""
        state = None if practice else self._in_flight_learn.get(name)
        cancel = state.cancel if state is not None else None
        size = int(PIECE_S * MODEL_RATE)
        pieces = [c[i:i + size] for c in clips for i in range(0, len(c), size)]
        marks = [self._embed(p) for p in pieces if len(p) >= MODEL_RATE and float(np.sqrt(np.mean(np.square(p)))) >= MIN_RMS]
        if len(marks) < 2:
            raise ValueError("no speech in what was recorded")
        self._saved_names.discard(name)
        self._voices.refresh()
        normed = [_unit(m) for m in marks]
        own = float(np.mean([cosine(np.mean(normed[:i] + normed[i + 1:], axis=0), e) for i, e in enumerate(normed)]))
        if cancel is not None and cancel.is_set():
            return _CANCELLED
        if (blocker := self._collision_blocker(self._voices.store, name, marks, normed, own, practice=practice,
                                               confirmed_same_person=confirmed_same_person)) is not None:
            return blocker
        if require_introducer_confirm:
            return _NEEDS_INTRODUCER_CONFIRM
        local = state or _InFlightLearn(task=None, cancel=cancel or threading.Event())
        role = role_override if role_override is not None else (Role.CHILD if self._is_child(name) else None)
        try:
            with changing(self._profiles, reads=getattr(self._embed, "front_end", "")) as store:
                if cancel is not None and cancel.is_set():
                    raise _LearnRejected(_CANCELLED)
                if practice and name not in store.roles:
                    raise _LearnRejected(None)  # forgotten meanwhile
                if (blocker := self._collision_blocker(store, name, marks, normed, own, practice=practice,
                                                       confirmed_same_person=confirmed_same_person)) is not None:
                    raise _LearnRejected(blocker)
                if introduced_by is not None:
                    if name in store.roles or self._name_collision(name, store=store) is not None:
                        raise _LearnRejected(_NAME_COLLISION)
                    today = self._today()
                    if store.added_on(today) >= self._max_new_per_day:
                        raise _LearnRejected(_CANCELLED)
                local.before = _snapshot_voice(store, name)
                local.had_before = local.before is not None
                if name in store.roles:
                    # Keep the current stored role for an existing person (never let a stale meeting role overwrite it).
                    final_role = Role.CHILD if name in self._children else store.roles[name]
                else:
                    final_role = Role.CHILD if name in self._children else (role if role is not None else Role.ADULT)
                store.enroll(name, final_role, marks, add=True, practice=practice, channel=self._channel)
                if introduced_by is not None and not local.had_before and name not in self._accounts and name not in self._newcomers:
                    day = self._today()
                    store.mark_introduced(name, by=introduced_by, day=day, at=self._wall_clock())
                    local.marked_day = day
        except _LearnRejected as rejected:
            self._voices.refresh()
            return rejected.blocker
        local.committed = True
        self._saved_names.add(name)
        if cancel is not None and cancel.is_set():
            self._revert_learn(name, local)
            return _CANCELLED
        self._saved_during_turn = True
        self._voices.refresh()
        return None

    def _maybe_retry_pending_clear(self, voice: str | None) -> None:
        if voice is None or not self._voices.certain or not self._adult(voice) or self._introduced_adult_blocked(voice):
            return
        if self._retry_clear_task is not None and not self._retry_clear_task.done():
            return
        now = self._clock()
        if self._retry_clear_at is not None and now < self._retry_clear_at:
            return
        if not callable(getattr(self._brain, "forget_voice_account", None)):
            return
        if not pending_clear_path(self._profiles).exists():
            return
        asker_account = self._account_for_name(voice)
        if not asker_account:
            return
        self._retry_clear_at = now + RETRY_CLEAR_S
        self._retry_clear_task = asyncio.create_task(self._retry_pending_clear(asker_account=asker_account))

    async def _retry_pending_clear(self, *, asker_account: str) -> None:
        forgetter: Callable[..., Any] | None = getattr(self._brain, "forget_voice_account", None)
        if not callable(forgetter):
            return
        try:
            pending = load_pending_clear(self._profiles)
        except ValueError:
            return
        for acct in pending:
            if any(meta.account == acct for meta in self._voices.store.introduced.values()):
                continue  # still saved: only somebody forgotten is cleared
            try:
                res: Any = forgetter(acct, by=asker_account)
                removed, reason = await res if inspect.isawaitable(res) else res
            except Exception as e:  # noqa: BLE001
                log.warning("could not retry clearing pending account: %s", type(e).__name__)
                record_pending_clear(self._profiles, acct, "core_down")
                return
            if removed:
                remove_pending_clear(self._profiles, acct)
            elif reason == "unsupported_store":
                record_pending_clear(self._profiles, acct, "unsupported_store")
            elif reason == "refused":
                record_pending_clear(self._profiles, acct, "refused")
            else:
                record_pending_clear(self._profiles, acct, "core_down")
                return

    async def _forget_with_memory(self, name: str, *, asker_account: str | None = None) -> str:
        meta = self._voices.store.introduced.get(name)
        if meta is None:
            return self._forget(name)
        noted = record_pending_clear(self._profiles, meta.account, "pending")
        reply = await self._clear_on_core(name, meta.account, self._forget(name), asker_account=asker_account)
        if not noted and "stay on the core" in reply:
            reply = reply.split(" Only the account name")[0] + " I also couldn't write that down, so it will not be tried again."
        return reply

    async def _clear_on_core(self, name: str, acct: str, base: str, *, asker_account: str | None) -> str:
        title = name.title()
        forgetter: Callable[..., Any] | None = getattr(self._brain, "forget_voice_account", None)
        if not callable(forgetter):
            record_pending_clear(self._profiles, acct, "no_forget_method")
            return (
                f"{base} {title}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core "
                f"because this connection cannot ask the core to clear them. Only the account name is kept to retry later and "
                f"shown on the admin page until cleared."
            )
        try:
            res: Any = forgetter(acct, by=asker_account)
            removed, reason = await res if inspect.isawaitable(res) else res
        except Exception as e:  # noqa: BLE001
            log.warning("could not ask core to forget memories for %s: %s", name, type(e).__name__)
            record_pending_clear(self._profiles, acct, "core_down")
            return (
                f"{base} {title}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core "
                f"because I couldn't reach the core right now. Only the account name is kept to retry when the core is reachable "
                f"again, and it is shown on the admin page until cleared."
            )
        if not removed:
            if reason == "unsupported_store":
                record_pending_clear(self._profiles, acct, "unsupported_store")
                return (
                    f"{base} {title}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core "
                    f"because this memory store cannot clear them. Only the account name is kept in the still-to-clear list shown "
                    f"on the admin page."
                )
            if reason == "refused":
                record_pending_clear(self._profiles, acct, "refused")
                return (
                    f"{base} {title}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core "
                    f"because the core didn't allow clearing them right now. Only the account name is kept to retry later, and it "
                    f"is shown on the admin page until cleared."
                )
            record_pending_clear(self._profiles, acct, "core_down")
            return (
                f"{base} {title}'s memories, marked moments, alarms, reminders, and open-connection histories stay on the core "
                f"because I couldn't reach the core right now. Only the account name is kept to retry when the core is reachable "
                f"again, and it is shown on the admin page until cleared."
            )
        remove_pending_clear(self._profiles, acct)
        if reason == "no_memories":
            return f"{base} The core had no saved memories, marked moments, alarms, or reminders for {title}."
        return (
            f"{base} On the core, I had {title}'s memories hidden from use (they are not erased from the memory file), "
            f"and any marked moments, alarms, reminders, and open-connection histories deleted."
        )

    def _forget(self, name: str) -> str:
        with changing(self._profiles, reads=getattr(self._embed, "front_end", "")) as store:
            if name in store.roles:
                store.forget(name)
        self._practice.pop(name, None)
        self._outcomes.pop(name, None)
        self._outcome_notices = [item for item in self._outcome_notices if item[0] != name]
        self._newly_close.discard(name)
        self._saved_names.discard(name)
        if self._last_added is not None and self._last_added.name == name:
            self._last_added = None
        if self._changing_kind is not None and self._changing_kind[0] == name:
            self._changing_kind = None
        self._voices.refresh()
        return f"Okay, I no longer know {name.title()}'s voice."
