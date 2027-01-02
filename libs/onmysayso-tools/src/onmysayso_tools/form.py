"""Declarative form contract for filling structured skill arguments.

A skill may declare a ``Form`` describing its fields, limits, defaults, and follow-up questions.
``fill_form`` advances through the fixed order:
1. code (deterministic parsing + validation against declared types, limits, and live lists)
2. decision model (all open choice fields, and all fields whose candidate values code read out of the sentence,
   packed as separate questions in one request; it picks among offered ids and can never supply a value)
3. small model (protocol interface only; not wired by default)
4. ask the person (stores an open form for 60s per device and person, accepting changes)
5. chat model (only when the form explicitly declares ``allow_chat_model=True``)

Every hand-on carries a non-empty reason and is counted in logs without the words that were said.
"""

from __future__ import annotations

import enum
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from onmysayso_tools.skill_spec import NONE_OPTION

log = logging.getLogger(__name__)

OPEN_FORM_TTL_S = 60.0
OPEN_FORM_MAX_ENTRIES = 256
_FIELD_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")

NAMED_COLOURS: Mapping[str, str] = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "orange": "orange",
    "amber": "amber",
    "gold": "gold",
    "yellow": "yellow",
    "lime": "lime",
    "green": "green",
    "emerald": "green",
    "mint": "mint",
    "teal": "teal",
    "turquoise": "turquoise",
    "aqua": "aqua",
    "cyan": "cyan",
    "blue": "blue",
    "navy": "navy blue",
    "sky": "sky blue",
    "sky blue": "sky blue",
    "indigo": "indigo",
    "purple": "purple",
    "violet": "violet",
    "lavender": "lavender",
    "magenta": "magenta",
    "pink": "pink",
    "rose": "pink",
    "coral": "coral",
    "peach": "peach",
    "white": "white",
    "warm white": "warm white",
    "soft white": "soft white",
    "cool white": "cool white",
    "daylight": "daylight",
    "candle": "candle",
    "ivory": "ivory",
}

_BOOL_TRUE: frozenset[str] = frozenset({"yes", "yeah", "yep", "yup", "true", "on", "enable", "enabled", "sure", "ok", "okay"})
_BOOL_FALSE: frozenset[str] = frozenset({"no", "nope", "nah", "false", "off", "disable", "disabled", "cancel"})

_WORD_NUMS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "a": 1, "an": 1, "couple": 2,
}
_DURATION_UNITS: dict[str, int] = {
    "second": 1, "seconds": 1, "sec": 1, "secs": 1,
    "minute": 60, "minutes": 60, "min": 60, "mins": 60,
    "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600,
}
MAX_SPOKEN_SECONDS = 366 * 86400  # a longer duration is a mishearing: it is handed on, not acted on
_DURATION_PART = re.compile(
    r"(?:(?P<tens>twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+)?"
    r"(?P<num>\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)?)[\s-]+"
    r"(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?)(?![a-z])",
    re.IGNORECASE,
)


class FieldType(enum.Enum):
    """Closed vocabulary of form field types."""

    CHOICE = "choice"
    NUMBER = "number"
    DURATION = "duration"
    COLOUR = "colour"
    BOOL = "bool"
    NAME = "name"
    TIME = "time"  # a clock time in the person's own words: AM or PM is never assumed


@dataclass(frozen=True)
class FieldLimits:
    """Optional bounds declared by a skill for one field."""

    min_value: float | None = None
    max_value: float | None = None
    max_length: int | None = None
    max_words: int | None = None

    def __post_init__(self) -> None:
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise ValueError("FieldLimits.min_value must be <= max_value")
        if self.max_length is not None and self.max_length < 1:
            raise ValueError("FieldLimits.max_length must be >= 1")
        if self.max_words is not None and self.max_words < 1:
            raise ValueError("FieldLimits.max_words must be >= 1")


@dataclass(frozen=True)
class FormKey:
    """Frozen key for open form state: device and person."""

    device: str
    person: str


@dataclass(frozen=True)
class FormContext:
    """Per-turn context handed to form parsers and live option providers."""

    key: FormKey
    offered: tuple[tuple[str, str], ...] = ()
    room: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    """A value code read out of the sentence. ``said``: the words it was read from; ``label``: shown to the decision model."""

    value: Any
    said: str
    label: str = ""


CandidateFn = Callable[[str, FormContext], Sequence[Candidate]]


@dataclass(frozen=True)
class Field:
    """One declared field of a ``Form``."""

    name: str
    type: FieldType
    question: str
    required: bool = True
    default: Any = None
    limits: FieldLimits | None = None
    description: str = ""
    multiple: bool = False
    options: Callable[[FormContext], Mapping[str, str]] | None = None
    candidates: CandidateFn | None = None  # the decision model picks one of these, or none

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _FIELD_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid field name {self.name!r}")
        if not isinstance(self.type, FieldType):
            raise ValueError(f"field {self.name!r}: type must be a FieldType")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError(f"field {self.name!r}: question must be a non-empty string")
        if not isinstance(self.required, bool) or not isinstance(self.multiple, bool):
            raise ValueError(f"field {self.name!r}: required and multiple must be boolean")
        if self.multiple and self.type is not FieldType.CHOICE:
            raise ValueError(f"field {self.name!r}: multiple is only valid for FieldType.CHOICE")
        if self.options is not None and not callable(self.options):
            raise ValueError(f"field {self.name!r}: options must be callable")
        if self.candidates is not None and (not callable(self.candidates) or self.type is FieldType.CHOICE):
            raise ValueError(f"field {self.name!r}: candidates must be callable, and not for a choice")
        if self.limits is not None and not isinstance(self.limits, FieldLimits):
            raise ValueError(f"field {self.name!r}: limits must be a FieldLimits")
        if self.default is not None and not validate_field_value(self, self.default):
            raise ValueError(f"field {self.name!r}: default {self.default!r} violates type or limits")


@dataclass(frozen=True)
class OpenForm:
    """Unfinished form kept briefly per ``FormKey`` so a follow-up answer can fill or change it."""

    form_name: str
    values: Mapping[str, Any]
    asked_field: str | None = None
    options: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    expires_at: float = 0.0
    private: bool = False

    def with_changes(
        self,
        updates: Mapping[str, Any],
        *,
        asked_field: str | None = None,
        options: Mapping[str, Mapping[str, str]] | None = None,
        expires_at: float | None = None,
        private: bool | None = None,
    ) -> OpenForm:
        """Return a copy with ``updates`` merged into ``values``."""
        merged = dict(self.values)
        merged.update(updates)
        return OpenForm(
            form_name=self.form_name,
            values=merged,
            asked_field=self.asked_field if asked_field is None else asked_field,
            options=self.options if options is None else options,
            expires_at=self.expires_at if expires_at is None else expires_at,
            private=self.private if private is None else private,
        )


@dataclass(frozen=True)
class Ready:
    """All required fields are filled and validated."""

    args: Mapping[str, Any]


@dataclass(frozen=True)
class Ask:
    """One short question to ask the person, plus the open form state to keep."""

    question: str
    form: OpenForm


@dataclass(frozen=True)
class HandOn:
    """Form could not be completed here; always carries a reason code (never spoken words).

    ``mine=False``: the request was never about this skill, so the turn's log and what follows must not go by its reason."""

    reason: str
    mine: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("HandOn.reason must be a non-empty string")


@dataclass(frozen=True)
class Executed:
    """One or more gated actions ran through the host's ``dispatch`` callback."""

    spoken: str
    changed: bool = False
    failed: bool = False
    must_hear: bool = False
    private: bool = False


FormOutcome = Ready | Ask | HandOn
FormTurnOutcome = Ready | Ask | HandOn | Executed


@dataclass(frozen=True)
class FormTurnCall:
    """Inputs supplied by a host when running a form's optional ``run_turn`` hook."""

    text: str
    ctx: FormContext
    dispatch: Callable[[Mapping[str, Any]], Any]
    decision_client: MultiChoiceClient | None
    store: FormStore
    handons: HandOnCounter
    open_only: bool = False


@dataclass(frozen=True)
class ChoiceQuestion:
    """One closed-set question sent inside a batched decision-model request."""

    instructions: str
    options: Mapping[str, str]
    none_description: str = "None of the offered options clearly matches, or you are uncertain."

    def __post_init__(self) -> None:
        if not isinstance(self.options, Mapping) or not self.options or not all(
            isinstance(k, str) and k and isinstance(v, str) and v for k, v in self.options.items()
        ):
            raise ValueError("ChoiceQuestion.options must map non-empty strings to non-empty strings")
        if NONE_OPTION in self.options:
            raise ValueError(f"ChoiceQuestion.options must not contain {NONE_OPTION!r}")
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError("ChoiceQuestion.instructions must be a non-empty string")


class MultiChoiceClient(Protocol):
    """Decision-model client that answers all open choice questions in one request."""

    def choose_many(
        self,
        questions: Mapping[str, ChoiceQuestion],
        state: Mapping[str, Any],
        /,
    ) -> Mapping[str, str | None] | None: ...


class SmallModel(Protocol):
    """Interface only (not wired by default) for a small local extractor between decision and ask."""

    def extract(
        self,
        text: str,
        form: Form,
        open_fields: tuple[Field, ...],
        options: Mapping[str, Mapping[str, str]],
    ) -> Mapping[str, Any] | None: ...


class HandOnCounter:
    """Thread-safe counter for hand-on reasons; logs only form name, reason and count (never utterance text)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str], int] = {}

    def record(self, form_name: str, reason: str) -> int:
        with self._lock:
            key = (form_name, reason)
            new_count = self._counts.get(key, 0) + 1
            self._counts[key] = new_count
        log.info("form_handon form=%s reason=%s count=%d", form_name, reason, new_count)
        return new_count

    def count(self, form_name: str, reason: str) -> int:
        with self._lock:
            return self._counts.get((form_name, reason), 0)

    def total(self, form_name: str | None = None) -> int:
        with self._lock:
            if form_name is None:
                return sum(self._counts.values())
            return sum(v for (name, _), v in self._counts.items() if name == form_name)

    def snapshot(self) -> dict[tuple[str, str], int]:
        with self._lock:
            return dict(self._counts)


class FormStore:
    """Bounded in-memory store for open forms keyed by ``FormKey(device, person)`` with a 60s TTL."""

    def __init__(
        self,
        *,
        ttl_s: float = OPEN_FORM_TTL_S,
        max_entries: int = OPEN_FORM_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[FormKey, OpenForm] = OrderedDict()
        self._turns: OrderedDict[FormKey, tuple[int, int]] = OrderedDict()

    def end_turn(self, key: FormKey, *, changed: bool) -> None:
        """Count one answered turn for ``key``, and whether it may have changed or set something, for "undo that"."""
        with self._lock:
            turns, changes = self._turns.get(key, (0, 0))
            self._turns[key] = (turns + 1, changes + changed)
            self._turns.move_to_end(key)
            while len(self._turns) > self._max_entries:
                self._turns.popitem(last=False)

    def turns(self, key: FormKey) -> int:
        with self._lock:
            return self._turns.get(key, (0, 0))[0]

    def changes(self, key: FormKey) -> int:
        with self._lock:
            return self._turns.get(key, (0, 0))[1]

    def peek(self, key: FormKey) -> OpenForm | None:
        now = self._clock()
        with self._lock:
            open_form = self._entries.get(key)
            if open_form is None:
                return None
            if open_form.expires_at <= now:
                del self._entries[key]
                return None
            return open_form

    def get(self, key: FormKey) -> OpenForm | None:
        now = self._clock()
        with self._lock:
            open_form = self._entries.get(key)
            if open_form is None:
                return None
            if open_form.expires_at <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return open_form

    def put(self, key: FormKey, open_form: OpenForm) -> OpenForm:
        stored = OpenForm(
            form_name=open_form.form_name,
            values=dict(open_form.values),
            asked_field=open_form.asked_field,
            options={k: dict(v) for k, v in open_form.options.items()},
            expires_at=self._clock() + self._ttl_s,
            private=open_form.private,
        )
        with self._lock:
            self._entries[key] = stored
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return stored

    def clear(self, key: FormKey) -> None:
        with self._lock:
            self._entries.pop(key, None)


ParseHook = Callable[[str, FormContext, OpenForm | None], Mapping[str, Any] | FormOutcome | None]
QuestionHook = Callable[[Field, Mapping[str, str], Mapping[str, Any]], str]
ChoiceInstructionsHook = Callable[[Field, Mapping[str, str], Mapping[str, Any]], str]


@dataclass(frozen=True)
class Form:
    """Declarative form attached to a ``Skill``."""

    name: str
    fields: tuple[Field, ...]
    allow_chat_model: bool = False
    parse: ParseHook | None = None
    question_for: QuestionHook | None = None
    choice_instructions: ChoiceInstructionsHook | None = None
    run_turn: Callable[[FormTurnCall], FormTurnOutcome | None] | None = None
    is_full_request: Callable[[str], bool] | None = None
    claims_compound: Callable[[str], bool] | None = None
    stop_closes: bool = False  # a bare "stop" is about this form's question as well: nothing said later is an answer to it
    clear_on_other_turn: bool = False  # expire at the start of any turn that is not its answer, including early returns
    reads_unpicked: bool = False  # the code step runs again when the decision model picks nothing or does not answer
    picked_only: bool = False  # runs only once the decision model picked the skill (or for its open question), never unasked

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _FIELD_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid form name {self.name!r}")
        if not isinstance(self.fields, tuple) or not self.fields or not all(isinstance(f, Field) for f in self.fields):
            raise ValueError(f"form {self.name!r}: fields must be a non-empty tuple of Field")
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError(f"form {self.name!r}: duplicate field names")
        if not isinstance(self.allow_chat_model, bool):
            raise ValueError(f"form {self.name!r}: allow_chat_model must be boolean")

    def field(self, name: str) -> Field | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None


def parse_bool_text(text: str) -> bool | None:
    """Parse a yes/no value from plain words."""
    tokens = re.findall(r"[a-z]+", text.lower().strip())
    if not tokens:
        return None
    if len(tokens) == 1:
        if tokens[0] in _BOOL_TRUE:
            return True
        if tokens[0] in _BOOL_FALSE:
            return False
    return None


def parse_number_text(text: str) -> float | None:
    """Parse a single integer, float, or simple spoken number word."""
    cleaned = text.lower().strip().rstrip("%").strip()
    if not cleaned:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return float(cleaned)
    words = re.findall(r"[a-z]+", cleaned.replace("-", " "))
    if len(words) == 1 and words[0] in _WORD_NUMS:
        return float(_WORD_NUMS[words[0]])
    if len(words) == 2 and words[0] in _WORD_NUMS and words[1] in _WORD_NUMS:
        first, second = _WORD_NUMS[words[0]], _WORD_NUMS[words[1]]
        if first >= 20 and first % 10 == 0 and 0 < second < 10:
            return float(first + second)
    return None


def parse_duration_text(text: str) -> int | None:
    """Parse a duration phrase into whole seconds, or ``None`` if not fully accounted for."""
    cleaned = " ".join(text.lower().split())  # runs of spaces made the split below take seconds
    if not cleaned:
        return None
    cleaned = re.sub(r"\b(?:an|a|one)\s+hour\s+and\s+a\s+half\b", "1.5 hours", cleaned)  # as hours: minutes said after it are no repeated unit
    cleaned = re.sub(r"\b(?:half\s+an|a\s+half|half\s+a|half)\s+hour\b", "0.5 hours", cleaned)
    cleaned = re.sub(r"\b(?:half\s+a|a\s+half)\s+minute\b", "0.5 minutes", cleaned)
    cleaned = re.sub(r"\b(?:a\s+)?couple(?:\s+of)?\b", "2", cleaned)
    segments = re.split(r"\s*(?:,\s*and\s+|,\s*|\s+and\s+)\s*", cleaned)
    total = 0.0
    seen: set[int] = set()  # a unit said twice is not a sum
    for seg in segments:
        if not seg:
            return None
        pos = 0
        while pos < len(seg):
            while pos < len(seg) and seg[pos].isspace():
                pos += 1
            if pos >= len(seg):
                break
            match = _DURATION_PART.match(seg, pos)
            if match is None:
                return None
            tens = match.group("tens")
            num_raw = match.group("num")
            if tens:
                tens_v = parse_number_text(tens)
                ones_v = parse_number_text(num_raw)
                if tens_v is None or ones_v is None or ones_v >= 10:
                    return None
                value = tens_v + ones_v
            else:
                value = parse_number_text(num_raw)
                if value is None:
                    return None
            unit = _DURATION_UNITS[match.group("unit").lower()]
            if unit in seen:
                return None
            seen.add(unit)
            total += value * unit
            pos = match.end()
    if not seen or not 0 < total <= MAX_SPOKEN_SECONDS:
        return None
    secs = round(total)
    return secs if secs > 0 else None


def parse_colour_text(text: str) -> str | None:
    """Return a canonical colour name from ``NAMED_COLOURS`` contained in ``text``."""
    cleaned = " ".join(re.findall(r"[a-z]+", text.lower()))
    if not cleaned:
        return None
    if cleaned in NAMED_COLOURS:
        return NAMED_COLOURS[cleaned]
    for name in sorted(NAMED_COLOURS, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", cleaned):
            return NAMED_COLOURS[name]
    return None


def parse_name_text(text: str, limits: FieldLimits | None = None) -> str | None:
    """Clean a short free-form name in the person's own words, enforcing optional limits."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return None
    if limits is not None:
        if limits.max_length is not None and len(cleaned) > limits.max_length:
            return None
        if limits.max_words is not None and len(cleaned.split()) > limits.max_words:
            return None
    return cleaned


_DURATION_NUM = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+(?:one|two|three|four|five|six|seven|eight|nine)"
    r"|\d+(?:\.\d+)?|(?:a\s+)?couple(?:\s+of)?|" + "|".join(sorted((w for w in _WORD_NUMS if w != "couple"), key=len, reverse=True)) + r")"
)
_DURATION_ONE = (
    r"(?:(?:an|a|one)\s+hour\s+and\s+a\s+half|(?:half\s+an|a\s+half|half\s+a|half)\s+hour|(?:half\s+a|a\s+half)\s+minute"
    rf"|{_DURATION_NUM}[\s-]+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))(?![a-z])"
)
_DURATION_SPAN_RE = re.compile(rf"(?<![\w.]){_DURATION_ONE}(?:(?:\s*,\s*and\s+|\s*,\s*|\s+and\s+|\s+){_DURATION_ONE})*", re.IGNORECASE)
_HOUR_WORD = r"(?:1[0-2]|0?[1-9]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_DAY_HALF = r"(?:a\.?m\.?|p\.?m\.?|o'?clock)"
_TIME_SPAN_RE = re.compile(
    rf"(?<![\w:.])(?:(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*{_DAY_HALF})?|{_HOUR_WORD}\s*{_DAY_HALF}|noon|midday|midnight)(?![a-z0-9:])",
    re.IGNORECASE,
)
_NUMBER_SPAN_RE = re.compile(
    r"(?<![\w.:-])(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+(?:one|two|three|four|five|six|seven|eight|nine)"
    r"|-?\d+(?:\.\d+)?|" + "|".join(sorted((w for w in _WORD_NUMS if w not in ("a", "an", "couple")), key=len, reverse=True))
    + r")(?![\w:]|\.\d)",
    re.IGNORECASE,
)


def number_candidates(text: str, _ctx: FormContext | None = None) -> list[Candidate]:
    """Every number said, as digits or as a word."""
    found = [(m.group(0), parse_number_text(m.group(0))) for m in _NUMBER_SPAN_RE.finditer(text)]
    return [Candidate(value, said, said) for said, value in found if value is not None]


def duration_candidates(text: str, _ctx: FormContext | None = None) -> list[Candidate]:
    """Every length of time said, in seconds. Parts said together ("an hour and 5 minutes") are one."""
    found = [(m.group(0), parse_duration_text(m.group(0))) for m in _DURATION_SPAN_RE.finditer(text)]
    return [Candidate(seconds, said, said) for said, seconds in found if seconds is not None]


def time_candidates(text: str, _ctx: FormContext | None = None) -> list[Candidate]:
    """Every clock time said, kept in the words said."""
    return [Candidate(m.group(0), m.group(0), m.group(0)) for m in _TIME_SPAN_RE.finditer(text)]


def name_candidates(text: str, known: Sequence[str]) -> list[Candidate]:
    """The ``known`` names said as whole words. Near matches are not names."""
    return [Candidate(name, name, name) for name in known if name.strip() and _says(text, name)]


def _says(text: str, words: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text, re.IGNORECASE) is not None


def unaccounted(text: str, used: Sequence[str], vocabulary: frozenset[str]) -> list[str]:
    """The words of ``text`` that are neither in a ``used`` span nor in ``vocabulary``. A skill acts only when none are left."""
    rest = text.replace("\u2019", "'")
    for said in sorted(used, key=len, reverse=True):
        rest = re.sub(rf"(?<!\w){re.escape(said)}(?!\w)", " ", rest, count=1, flags=re.IGNORECASE)
    return [w for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", rest.lower()) if w not in vocabulary]


def validate_field_value(spec: Field, value: Any, *, live_options: Mapping[str, str] | None = None) -> bool:
    """Return True if ``value`` satisfies ``spec``'s type, limits, and live options (when provided)."""
    limits = spec.limits
    match spec.type:
        case FieldType.BOOL:
            return isinstance(value, bool)
        case FieldType.NUMBER:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return False
            if limits is not None:
                if limits.min_value is not None and value < limits.min_value:
                    return False
                if limits.max_value is not None and value > limits.max_value:
                    return False
            return True
        case FieldType.DURATION:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                return False
            if limits is not None:
                if limits.min_value is not None and value < limits.min_value:
                    return False
                if limits.max_value is not None and value > limits.max_value:
                    return False
            return True
        case FieldType.COLOUR:
            return isinstance(value, str) and value in NAMED_COLOURS.values()
        case FieldType.TIME:
            return isinstance(value, str) and bool(value.strip())
        case FieldType.NAME:
            if not isinstance(value, str) or not value.strip():
                return False
            if limits is not None:
                if limits.max_length is not None and len(value) > limits.max_length:
                    return False
                if limits.max_words is not None and len(value.split()) > limits.max_words:
                    return False
            return True
        case FieldType.CHOICE:
            if spec.multiple:
                if not isinstance(value, (list, tuple)) or not value:
                    return False
                if not all(isinstance(v, str) and v and v != NONE_OPTION for v in value):
                    return False
                if live_options is not None and not all(v in live_options for v in value):
                    return False
                return True
            if not isinstance(value, str) or not value or value == NONE_OPTION:
                return False
            if live_options is not None and value not in live_options:
                return False
            return True


def _live_options_for(spec: Field, ctx: FormContext, existing: OpenForm | None) -> dict[str, str]:
    if spec.options is not None:
        raw = spec.options(ctx)
        return {k: v for k, v in raw.items() if isinstance(k, str) and k and k != NONE_OPTION and isinstance(v, str) and v}
    if existing is not None and spec.name in existing.options:
        return dict(existing.options[spec.name])
    return {}


def _is_filled(spec: Field, values: Mapping[str, Any]) -> bool:
    return spec.name in values and values[spec.name] is not None


def _finalize_args(form: Form, values: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(values)
    for spec in form.fields:
        if not _is_filled(spec, out) and spec.default is not None:
            out[spec.name] = spec.default
    return out


def _record_handon(handons: HandOnCounter | None, form_name: str, reason: str) -> HandOn:
    ho = HandOn(reason=reason)
    if handons is not None:
        handons.record(form_name, ho.reason)
    else:
        log.info("form_handon form=%s reason=%s count=1", form_name, ho.reason)
    return ho


def fill_form(
    form: Form,
    text: str,
    *,
    ctx: FormContext,
    store: FormStore | None = None,
    decision_client: MultiChoiceClient | None = None,
    small_model: SmallModel | None = None,
    handons: HandOnCounter | None = None,
    allow_ask: bool = True,
    keep_open_on_handon: bool = False,
    extra_choice_fields: tuple[str, ...] = (),
    clock: Callable[[], float] = time.monotonic,
) -> FormOutcome:
    """Fill ``form`` from ``text`` using code -> decision (batched) -> small model -> ask -> chat model."""
    existing = store.get(ctx.key) if store is not None else None
    if existing is not None and existing.form_name != form.name:
        existing = None

    values: dict[str, Any] = dict(existing.values) if existing is not None else {}
    live_options: dict[str, dict[str, str]] = {
        spec.name: _live_options_for(spec, ctx, existing)
        for spec in form.fields
        if spec.type is FieldType.CHOICE
    }

    def _merge(updates: Mapping[str, Any]) -> None:
        for k, v in updates.items():
            spec = form.field(k)
            if spec is None:
                continue
            opts: Mapping[str, str] | None = None
            if spec.type is FieldType.CHOICE and (
                spec.options is not None or (existing is not None and k in existing.options)
            ):
                opts = live_options.get(k, {})
            if validate_field_value(spec, v, live_options=opts):
                values[k] = v

    def _missing_required() -> list[Field]:
        return [spec for spec in form.fields if spec.required and not _is_filled(spec, values)]

    # Step 1: code
    if form.parse is not None:
        parsed = form.parse(text, ctx, existing)
        if isinstance(parsed, HandOn):
            if store is not None and not keep_open_on_handon:
                store.clear(ctx.key)
            return _record_handon(handons, form.name, parsed.reason)
        if isinstance(parsed, Ask):
            stored = store.put(ctx.key, parsed.form) if store is not None else parsed.form
            return Ask(question=parsed.question, form=stored)
        if isinstance(parsed, Ready):
            if store is not None:
                store.clear(ctx.key)
            return parsed
        if isinstance(parsed, Mapping):
            _merge(parsed)

    offered: dict[str, dict[str, Candidate]] = {}
    for spec in form.fields:
        if decision_client is not None and spec.candidates is not None and not _is_filled(spec, values):
            # Only what the sentence says, whatever the extractor returned.
            real = [c for c in spec.candidates(text, ctx) if c.said and _says(text, c.said) and validate_field_value(spec, c.value)]
            if real:
                offered[spec.name] = {f"c{i}": c for i, c in enumerate(real)}

    if not _missing_required() and not offered:
        if store is not None:
            store.clear(ctx.key)
        return Ready(args=_finalize_args(form, values))

    # Step 2: decision model (ALL open choices as separate questions in ONE request)
    open_choice_fields = [
        spec for spec in _missing_required()
        if spec.type is FieldType.CHOICE and live_options.get(spec.name)
    ]
    if extra_choice_fields:
        seen_names = {s.name for s in open_choice_fields}
        for name in extra_choice_fields:
            spec = form.field(name)
            if (
                spec is not None
                and spec.name not in seen_names
                and spec.type is FieldType.CHOICE
                and not _is_filled(spec, values)
                and live_options.get(spec.name)
            ):
                open_choice_fields.append(spec)
                seen_names.add(spec.name)
    if decision_client is not None and (open_choice_fields or offered):
        questions: dict[str, ChoiceQuestion] = {}
        for spec in open_choice_fields:
            opts = live_options[spec.name]
            instructions = (
                form.choice_instructions(spec, opts, values)
                if form.choice_instructions is not None
                else (spec.description or spec.question)
            )
            questions[spec.name] = ChoiceQuestion(instructions=instructions, options=opts)
        for name, by_id in offered.items():
            spec = next(s for s in form.fields if s.name == name)
            questions[name] = ChoiceQuestion(
                instructions=spec.description or spec.question, options={i: c.label or c.said for i, c in by_id.items()},
            )
        answers = decision_client.choose_many(
            questions,
            {"utterance": text[:500], "form": form.name, "filled": dict(values)},
        )
        if isinstance(answers, Mapping):
            updates: dict[str, Any] = {}
            for spec in open_choice_fields:
                picked = answers.get(spec.name)
                if isinstance(picked, str) and picked in live_options[spec.name]:
                    updates[spec.name] = [picked] if spec.multiple else picked
            for name, by_id in offered.items():
                picked = answers.get(name)
                if isinstance(picked, str) and picked in by_id:
                    updates[name] = by_id[picked].value
            _merge(updates)

    if not _missing_required():
        if store is not None:
            store.clear(ctx.key)
        return Ready(args=_finalize_args(form, values))

    # Step 3: small model (interface only; not wired by default)
    missing = tuple(_missing_required())
    if small_model is not None and missing:
        extracted = small_model.extract(text, form, missing, live_options)
        if isinstance(extracted, Mapping):
            _merge(extracted)

    if not _missing_required():
        if store is not None:
            store.clear(ctx.key)
        return Ready(args=_finalize_args(form, values))

    # Step 4: ask the person
    remaining = _missing_required()
    if allow_ask and remaining:
        target_field = remaining[0]
        opts = live_options.get(target_field.name, {})
        is_private = bool((existing.private if existing is not None else False) or ctx.extra.get("private_offer", False))
        hide_title = is_private and bool(ctx.extra.get("shared_room", False))
        question = (
            form.question_for(target_field, opts, values)
            if form.question_for is not None and not hide_title
            else target_field.question
        )
        open_form = OpenForm(
            form_name=form.name,
            values=dict(values),
            asked_field=target_field.name,
            options={k: dict(v) for k, v in live_options.items() if v},
            expires_at=clock() + OPEN_FORM_TTL_S,
            private=is_private,
        )
        stored = store.put(ctx.key, open_form) if store is not None else open_form
        return Ask(question=question, form=stored)

    # Step 5: chat model (only when the skill declares it)
    if store is not None and not keep_open_on_handon:
        store.clear(ctx.key)
    reason = "needs_chat_model" if form.allow_chat_model else "unfilled"
    return _record_handon(handons, form.name, reason)
