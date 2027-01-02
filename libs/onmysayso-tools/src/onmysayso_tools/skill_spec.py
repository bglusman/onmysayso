"""Declarative skill interface and registry.

A skill declares its name, one-line description, example phrases, a deterministic argument reader (no model), either
an action (``run``) or an existing built-in tool name (``tool``), and how to speak any result (ok, refused, failed).
"""

from __future__ import annotations

import enum
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from onmysayso_tools.outcome import Failed
from onmysayso_voice.speakerid.access import PROFILES, Cap

if TYPE_CHECKING:
    from onmysayso_tools.form import Form
    from onmysayso_tools.tools import ToolContext

log = logging.getLogger(__name__)

_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
NONE_OPTION = "none"


def _empty_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "additionalProperties": False}


def _default_reserved_tool_names() -> frozenset[str]:
    from onmysayso_tools.tools import BY_NAME

    return frozenset(BY_NAME)


class SkillMaturity(enum.Enum):
    """How far a skill or ability has been tested."""

    TESTS_ONLY = "tests only"
    TRIED_AT_HOME = "tried at home"
    IN_DAILY_USE = "in daily use"


class SkillLlm(enum.Enum):
    """Whether answering an ability may call a chat LLM (decision-model use does not count)."""

    NEVER = "never"
    SOMETIMES = "sometimes"
    ALWAYS = "always"


_PROFILE_ORDER: tuple[str, ...] = ("adult", "teen", "household", "guest", "child", "unknown")
_PROFILE_LABELS: Mapping[str, str] = {
    "adult": "grown-up",
    "teen": "teen",
    "household": "household",
    "guest": "guest",
    "child": "child",
    "unknown": "unknown voice",
}
@dataclass(frozen=True)
class Asker:
    """One kind of person as a policy decision sees them. ``stays``: the core knows whose or which device it is, so what they set
    outlives the connection; a visitor's goes with it."""

    profile: str
    guest: bool = False
    child: bool = False
    stays: bool = True
    private_turn: bool = False


ASKERS: Mapping[str, Asker] = {
    "adult": Asker("adult"),
    "teen": Asker("teen"),
    "household": Asker("guest", guest=True),
    "guest": Asker("guest", guest=True, stays=False),
    "child": Asker("child", child=True),
    "unknown": Asker("unknown", guest=True, child=True, stays=False),
}


@dataclass(frozen=True)
class PolicyLimit:
    """Something that a skill's policy decision keeps from some of those whose rights would allow the skill.

    ``allows`` asks the built-in decision itself, so the list of abilities cannot say anything else than what is decided.
    ``otherwise``: what is left for those it refuses ("only to the room they are in"); empty: nothing, the skill is not for them."""

    allows: Callable[[Asker], bool]
    otherwise: str = ""


# Effective default rights matching ``household.decisions.decide("turn_access", ...)``:
# - teens have WEB_EGRESS removed;
# - an unidentified shared-device ("household") turn is lowered to guest caps (no memory, no web egress);
# - an unknown voice is treated as both guest and child.
_EFFECTIVE_PROFILES: Mapping[str, tuple[Cap, bool, bool]] = {
    "adult": (PROFILES["adult"], False, False),
    "teen": (PROFILES["teen"] & ~Cap.WEB_EGRESS, False, False),
    "household": (PROFILES["household"] & PROFILES["guest"], True, False),
    "guest": (PROFILES["guest"], True, False),
    "child": (PROFILES["child"], False, True),
    "unknown": (PROFILES["unknown"], True, True),
}


def who_may_default(
    cap: Cap,
    *,
    egress: bool = False,
    require_egress: bool = True,
    allow_private: bool = True,
    allow_guest: bool = True,
    allow_child: bool = True,
    adult_only: bool = False,
    limits: tuple[PolicyLimit, ...] = (),
) -> str:
    """Derive who may use an ability by default from the effective turn rights, the access flags and what its policy narrows."""
    required = cap | (Cap.WEB_EGRESS if egress and require_egress else Cap.NONE)
    allowed: list[str] = []
    narrowed: dict[str, list[str]] = {}
    for name in _PROFILE_ORDER:
        caps, is_guest, is_child = _EFFECTIVE_PROFILES[name]
        if (caps & required) != required:
            continue
        if adult_only and name != "adult":
            continue
        if not allow_guest and is_guest:
            continue
        if not allow_child and is_child:
            continue
        if egress and is_child:
            continue
        refused = [limit.otherwise for limit in limits if not limit.allows(ASKERS[name])]
        if "" in refused:
            continue
        allowed.append(_PROFILE_LABELS[name])
        for otherwise in refused:
            narrowed.setdefault(otherwise, []).append(_PROFILE_LABELS[name])
    if not allowed:
        return "nobody by default"
    text, less = ", ".join(allowed), "".join(f"; {', '.join(who)}: {otherwise}" for otherwise, who in narrowed.items())
    never_private = any(not limit.otherwise and not limit.allows(replace(ASKERS["adult"], private_turn=True)) for limit in limits)
    return f"{text} (not on private turns){less}" if (not allow_private or egress or never_private) else text + less


def leaves_house_text(egress: bool, note: str = "") -> str:
    """Derive the plain-language egress summary from ``egress`` and an optional sentence."""
    clean = note.strip()
    if clean:
        return clean
    return "Data may leave the house." if egress else "No extra data sent by this ability."


@dataclass(frozen=True)
class Listener:
    """Who is taken to be asking on this turn, and who may hear the answer, for a skill that reads out what is somebody's."""

    person: str  # "": nobody is taken to be asking
    voice_sure: bool  # this turn itself showed that it is them; a name assumed from the device or an earlier turn is not
    profile: str
    lowered: bool
    guest: bool
    perhaps_the_tv: bool
    shared_room: bool


UNKNOWN_LISTENER = Listener("", voice_sure=False, profile="unknown", lowered=True, guest=True, perhaps_the_tv=True, shared_room=True)


class SkillStatus(enum.Enum):
    """Closed vocabulary of outcomes returned by a skill action."""

    OK = "ok"
    REFUSED = "refused"
    FAILED = "failed"


class OfferReason(enum.Enum):
    """Closed strength order for dry-run offers, strongest first (no numeric score)."""
    NAMED = "named"
    IN_PROGRESS = "in_progress"
    OWN = "own"
    CATALOGUE = "catalogue"
    SIMILAR = "similar"

ROUTER_PICK_REASON = "router_pick"
SILENT_REASON = "silent"
OFFER_REASON_ORDER: tuple[OfferReason, ...] = tuple(OfferReason)
DEFAULT_TITLE_WORDS: frozenset[str] = frozenset({"book", "song", "music", "story", "tale"})
OFFER_REASON_RANK: Mapping[str, int] = MappingProxyType({
    OfferReason.NAMED.value: 0,
    OfferReason.IN_PROGRESS.value: 1,
    OfferReason.OWN.value: 2,
    ROUTER_PICK_REASON: 3,
    OfferReason.CATALOGUE.value: 4,
    SILENT_REASON: 4,
    OfferReason.SIMILAR.value: 5,
})

@dataclass(frozen=True)
class Offer:
    """Dry-run offer returned by ``Skill.consider``; carries no numeric score."""
    summary: str
    reason: OfferReason
    args: Mapping[str, Any]
    missing: tuple[str, ...] = ()
    private: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.summary, str) or not self.summary.strip() or "\n" in self.summary or "\r" in self.summary:
            raise ValueError("Offer.summary must be a single non-empty line")
        if not isinstance(self.reason, OfferReason) or not isinstance(self.args, Mapping) or not isinstance(self.private, bool):
            raise ValueError("Offer requires OfferReason, mapping args, and boolean private")
        if not isinstance(self.missing, tuple) or not all(isinstance(m, str) and m.strip() for m in self.missing):
            raise ValueError("Offer.missing must be a tuple of non-empty field names")

class DryRunViolation(PermissionError):
    """Raised when a skill dry run attempts to act, speak, or write memory."""

class _FrozenDryObj:
    __slots__ = ()
    def __setattr__(self, name: str, _v: Any) -> None:
        raise DryRunViolation(f"dry run cannot mutate {name}")
    def __delattr__(self, name: str) -> None:
        raise DryRunViolation(f"dry run cannot delete {name}")

class ReadOnlyMemory(_FrozenDryObj):
    """Memory facade for dry runs: any write or mutation raises ``DryRunViolation``."""
    __slots__ = ("_reader",)
    def __init__(self, reader: Callable[[str], tuple[str, ...]] | None = None) -> None:
        object.__setattr__(self, "_reader", reader)
    def read(self, query: str) -> tuple[str, ...]:
        reader = object.__getattribute__(self, "_reader")
        return () if reader is None else tuple(reader(query))
    def __getattr__(self, name: str) -> Any:
        def _blocked(*_a: Any, **_kw: Any) -> Any:
            raise DryRunViolation(f"dry run cannot call memory.{name}")
        return _blocked

class DryRunCancel(_FrozenDryObj):
    """Read-only cancel view for ``Skill.consider``: exposes ``is_set()`` and ``wait()`` only."""
    __slots__ = ("_event",)
    def __init__(self, event: threading.Event | None = None) -> None:
        object.__setattr__(self, "_event", event if event is not None else threading.Event())
    def is_set(self) -> bool:
        return bool(object.__getattribute__(self, "_event").is_set())
    def wait(self, timeout: float | None = None) -> bool:
        return bool(object.__getattribute__(self, "_event").wait(timeout))
    def __getattr__(self, name: str) -> Any:
        raise DryRunViolation(f"dry run cancel forbids {name}")

class DryRunContext(_FrozenDryObj):
    """Read-only context for ``Skill.consider``: no dispatcher, no writing memory, no speaker."""
    __slots__ = ("user", "room", "shared_room", "private", "guest", "child", "memory", "extra", "deadline", "cancel")
    def __init__(self, *, user: str = "", room: str | None = None, shared_room: bool = False,
                 private: bool = False, guest: bool = False, child: bool = False,
                 memory: ReadOnlyMemory | None = None, extra: Mapping[str, Any] | None = None,
                 deadline: float | None = None, cancel: DryRunCancel | None = None) -> None:
        for k, v in (("user", user), ("room", room), ("shared_room", shared_room), ("private", private),
                     ("guest", guest), ("child", child), ("memory", memory or ReadOnlyMemory()),
                     ("extra", MappingProxyType(dict(extra or {}))),
                     ("deadline", deadline), ("cancel", cancel if cancel is not None else DryRunCancel())):
            object.__setattr__(self, k, v)
    def is_cancelled(self) -> bool:
        return bool(self.cancel.is_set())
    def remaining_s(self) -> float | None:
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())
    def __getattr__(self, name: str) -> Any:
        raise DryRunViolation(f"dry run context forbids {name}")


@dataclass(frozen=True)
class SkillResult:
    """Structured result of running a skill action, passed to ``Skill.speak``."""

    status: SkillStatus
    value: Any = None
    reason: str = ""
    private: bool = False
    # Whose words ``value`` repeats, when strangers can write them ("a calendar": anybody may send an invitation). A later prompt
    # that repeats this reply has its tools closed, as after text from the web, and the memory does not keep the words.
    outside: str = ""


@dataclass(frozen=True)
class ChoiceRequest:
    """Closed-set choice supplied by a skill for the decision model to pick one option (or ``"none"``)."""

    options: Mapping[str, str]
    instructions: str
    none_description: str = "None of the offered options matches the entire request, or you are uncertain."

    def __post_init__(self) -> None:
        if not isinstance(self.options, Mapping) or not self.options or not all(
            isinstance(k, str) and k and isinstance(v, str) and v for k, v in self.options.items()
        ):
            raise ValueError("ChoiceRequest.options must map non-empty strings to non-empty strings")
        if NONE_OPTION in self.options:
            raise ValueError(f"ChoiceRequest.options must not contain {NONE_OPTION!r}")
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError("ChoiceRequest.instructions must be a non-empty string")
        if not isinstance(self.none_description, str) or not self.none_description.strip():
            raise ValueError("ChoiceRequest.none_description must be a non-empty string")


@dataclass(frozen=True)
class SkillChoice:
    """Optional second-stage decision-model pick from options the skill supplies.

    ``prepare`` returns a ``ChoiceRequest`` (or ``None`` to fall through without calling the decision model);
    ``resolve`` turns the winning option key into tool arguments (or ``None`` to fall through).
    """

    prepare: Callable[[str, tuple[tuple[str, str], ...]], ChoiceRequest | None]
    resolve: Callable[[str, tuple[tuple[str, str], ...], str], Mapping[str, Any] | None]

    def __post_init__(self) -> None:
        if not callable(self.prepare) or not callable(self.resolve):
            raise ValueError("SkillChoice.prepare and SkillChoice.resolve must be callable")


@dataclass(frozen=True)
class Skill:
    """One registered skill declaration.

    ``cap``, ``egress``, ``allow_private``, ``allow_guest`` and ``allow_child`` are required with no default so every
    skill explicitly declares the capability it needs, whether it sends data off-house, and which turn audiences may
    use it. ``read_args`` parses the full utterance without a model and returns ``None`` if it cannot account for the
    whole request. ``speak`` turns any ``SkillResult`` (``OK``, ``REFUSED`` or ``FAILED``) into spoken text.

    A skill sets either ``run`` (its own action, offered to the LLM as a tool when permitted) or ``tool`` (the name of
    an existing built-in tool that the router fulfils the request through; never offered to the LLM as a separate tool).
    """

    name: str
    description: str
    examples: tuple[str, ...]
    read_args: Callable[[str], Mapping[str, Any] | None]
    run: Callable[[Mapping[str, Any], ToolContext], SkillResult] | None
    speak: Callable[[SkillResult], str]
    cap: Cap
    parameters: Mapping[str, Any] = field(default_factory=_empty_parameters)
    changes: bool = False
    egress: bool = field(kw_only=True)
    allow_private: bool = field(kw_only=True)
    allow_guest: bool = field(kw_only=True)
    allow_child: bool = field(kw_only=True)
    tool: str | None = field(default=None, kw_only=True)
    read_offered: Callable[[str, tuple[tuple[str, str], ...]], Mapping[str, Any] | None] | None = field(
        default=None, kw_only=True
    )
    choice: SkillChoice | None = field(default=None, kw_only=True)
    form: Form | None = field(default=None, kw_only=True)
    retry_on_miss: bool = field(default=True, kw_only=True)
    consider: Callable[[str, DryRunContext], Offer | None] | None = field(default=None, kw_only=True)
    undo_start: Callable[[Mapping[str, Any], ToolContext, SkillResult], Any] | None = field(default=None, kw_only=True)
    kinds: tuple[str, ...] = field(default=(), kw_only=True)
    title_words: frozenset[str] = field(default=DEFAULT_TITLE_WORDS, kw_only=True)
    clashes_with: tuple[str, ...] = field(default=(), kw_only=True)
    may_be_private: bool = field(default=False, kw_only=True)
    title: str = field(default="", kw_only=True)
    egress_note: str = field(default="", kw_only=True)
    maturity: SkillMaturity = field(default=SkillMaturity.TESTS_ONLY, kw_only=True)
    limits: tuple[PolicyLimit, ...] = field(default=(), kw_only=True)  # what its policy decision narrows, for the list of abilities
    llm: SkillLlm | None = field(default=None, kw_only=True)
    decision_model: bool | None = field(default=None, kw_only=True)
    direct_reply: bool = field(default=False, kw_only=True)
    # True of a result: say nothing and let the turn go on as if the skill had not been picked. Only for a call that changed
    # nothing; it gets the result and the household's settings for this skill.
    hands_back: Callable[[SkillResult, Mapping[str, Any]], bool] | None = field(default=None, kw_only=True)
    # Its target tool answers and asks in plain text: such a result changed nothing and is kept as it is.
    plain_result_looks: bool = field(default=False, kw_only=True)
    # Never offered to a chat model as a tool of its own: only the decision router runs it.
    router_only: bool = field(default=False, kw_only=True)
    # How a skill with a ``tool`` runs it when one plain call is not enough: ``(args, ctx, call)``, where ``call`` is the
    # tool behind the same checks as a chat model's call.
    through: Callable[[Mapping[str, Any], ToolContext, Callable[[dict[str, Any]], str]], SkillResult] | None = field(
        default=None, kw_only=True
    )
    # Its answer is what a person who is to think first was going to work out: not run on a turn that asks them to.
    gives_away: bool = field(default=False, kw_only=True)
    # False: never offered to a chat model as a tool; only the decision model or the skill's own form may run it.
    chat_tool: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name) or self.name == NONE_OPTION:
            raise ValueError(f"invalid skill name {self.name!r}")
        desc = self.description.strip() if isinstance(self.description, str) else ""
        if not desc or "\n" in desc or "\r" in desc:
            raise ValueError(f"skill {self.name!r}: description must be a single non-empty line")
        if not isinstance(self.examples, tuple) or not all(isinstance(e, str) and e.strip() for e in self.examples):
            raise ValueError(f"skill {self.name!r}: examples must be a tuple of non-empty strings")
        if not isinstance(self.cap, Cap):
            raise ValueError(f"skill {self.name!r}: cap must be a Cap")
        if not isinstance(self.parameters, Mapping) or self.parameters.get("type") != "object":
            raise ValueError(f"skill {self.name!r}: parameters must be a JSON Schema object")
        for flag_name in ("changes", "egress", "allow_private", "allow_guest", "allow_child", "retry_on_miss", "may_be_private", "direct_reply", "plain_result_looks", "router_only"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"skill {self.name!r}: {flag_name} must be boolean")
        if self.tool is not None:
            if not isinstance(self.tool, str) or not _NAME_RE.fullmatch(self.tool) or self.tool == NONE_OPTION:
                raise ValueError(f"skill {self.name!r}: invalid tool name {self.tool!r}")
            if self.run is not None:
                raise ValueError(f"skill {self.name!r}: cannot set both run and tool")
        elif self.run is None:
            raise ValueError(f"skill {self.name!r}: must set either run or tool")
        if self.through is not None and not callable(self.through):
            raise ValueError(f"skill {self.name!r}: through must be callable")
        if self.read_offered is not None and not callable(self.read_offered):
            raise ValueError(f"skill {self.name!r}: read_offered must be callable")
        if self.choice is not None and not isinstance(self.choice, SkillChoice):
            raise ValueError(f"skill {self.name!r}: choice must be a SkillChoice")
        if self.form is not None:
            from onmysayso_tools.form import Form

            if not isinstance(self.form, Form):
                raise ValueError(f"skill {self.name!r}: form must be a Form")
        if self.consider is not None and not callable(self.consider):
            raise ValueError(f"skill {self.name!r}: consider must be callable")
        if self.undo_start is not None and not callable(self.undo_start):
            raise ValueError(f"skill {self.name!r}: undo_start must be callable")
        if not isinstance(self.kinds, tuple) or not all(isinstance(k, str) and k.strip() for k in self.kinds):
            raise ValueError(f"skill {self.name!r}: kinds must be a tuple of non-empty strings")
        if not isinstance(self.title_words, frozenset) or not all(isinstance(w, str) and w.strip() for w in self.title_words):
            raise ValueError(f"skill {self.name!r}: title_words must be a frozenset of non-empty strings")
        if not isinstance(self.clashes_with, tuple) or not all(
            isinstance(c, str) and _NAME_RE.fullmatch(c) and c != NONE_OPTION and c != self.name
            for c in self.clashes_with
        ):
            raise ValueError(f"skill {self.name!r}: clashes_with must be a tuple of other valid skill names")
        if not isinstance(self.title, str) or "\n" in self.title or "\r" in self.title:
            raise ValueError(f"skill {self.name!r}: title must be a single line string")
        if not isinstance(self.egress_note, str) or "\n" in self.egress_note or "\r" in self.egress_note:
            raise ValueError(f"skill {self.name!r}: egress_note must be a single line string")
        if not isinstance(self.maturity, SkillMaturity):
            raise ValueError(f"skill {self.name!r}: maturity must be a SkillMaturity")
        if not isinstance(self.limits, tuple) or not all(isinstance(x, PolicyLimit) for x in self.limits):
            raise ValueError(f"skill {self.name!r}: limits must be a tuple of PolicyLimit")
        if self.llm is not None and not isinstance(self.llm, SkillLlm):
            raise ValueError(f"skill {self.name!r}: llm must be a SkillLlm")
        if self.decision_model is not None and not isinstance(self.decision_model, bool):
            raise ValueError(f"skill {self.name!r}: decision_model must be boolean")

    def display_title(self) -> str:
        return self.title.strip() or self.name.replace("_", " ").title()

    def who_may(self) -> str:
        return who_may_default(
            self.cap,
            egress=self.egress,
            allow_private=self.allow_private,
            allow_guest=self.allow_guest,
            allow_child=self.allow_child,
            limits=self.limits,
        )

    def is_for(self, who: Asker) -> bool:
        """Whether the skill's own policy decision leaves anything of it for ``who``."""
        return all(limit.otherwise or limit.allows(who) for limit in self.limits)

    def leaves_house(self) -> str:
        return leaves_house_text(self.egress, self.egress_note)

    def describe(self) -> dict[str, Any]:
        """Human-facing description derived from the skill's own declaration."""
        if self.llm is None:
            raise ValueError(f"skill {self.name!r}: llm must be declared as SkillLlm")
        if self.decision_model is None:
            raise ValueError(f"skill {self.name!r}: decision_model must be declared as bool")
        return {
            "id": self.name,
            "title": self.display_title(),
            "summary": self.description.strip(),
            "examples": list(self.examples[:3]),
            "who_may": self.who_may(),
            "leaves_house": self.leaves_house(),
            "maturity": self.maturity.value,
            "tools": [self.tool] if self.tool is not None else [self.name],
            "llm": self.llm.value,
            "decision_model": self.decision_model,
        }

    def choice_text(self) -> str:
        """One-line description plus example phrases offered to the decision model."""
        desc = self.description.strip()
        if not self.examples:
            return desc
        quoted = ", ".join(repr(example.strip()) for example in self.examples)
        return f"{desc} Examples: {quoted}."

    def schema(self) -> dict[str, Any]:
        """OpenAI function-calling schema built from this skill's declaration."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description.strip(),
                "parameters": deepcopy(dict(self.parameters)),
            },
        }


FALLBACK_SPOKEN: dict[SkillStatus, str] = {
    SkillStatus.OK: "Done.",
    SkillStatus.REFUSED: "I'm not allowed to do that on this turn.",
    SkillStatus.FAILED: "That didn't work.",
}


def _sentence(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    s = f"{s[0].upper()}{s[1:]}"
    return s if s[-1] in ".!?" else f"{s}."


def speak_tool_result(result: SkillResult) -> str:
    """Speak the result returned by a built-in tool called through a skill route."""
    value = result.value
    if result.status is SkillStatus.OK:
        text = str(value).strip() if value is not None else ""
        return text or FALLBACK_SPOKEN[SkillStatus.OK]
    if isinstance(value, Failed):
        said = value.tell(lambda _name: True)
        if said and said != Failed.said:
            return _sentence(said)
        raw = str(value).strip()
        if raw and not raw.startswith(("error:", "refused:", "failed:")):
            return raw
    if result.reason:
        raw = result.reason.strip()
        if raw and not raw.startswith(("error:", "refused:", "failed:")):
            return raw
    return FALLBACK_SPOKEN[result.status]


def safe_read_args(
    skill: Skill,
    text: str,
    *,
    offered: tuple[tuple[str, str], ...] = (),
) -> Mapping[str, Any] | None:
    """Call ``skill.read_offered(text, offered)`` (if set) or ``skill.read_args(text)``, logging only the skill name and exception type on crash."""
    try:
        parsed = skill.read_offered(text, offered) if skill.read_offered is not None else skill.read_args(text)
    except Exception as exc:  # noqa: BLE001 - reader crash falls through instead of failing the turn
        log.warning("skill %s read_args failed: %s", skill.name, type(exc).__name__)
        return None
    if parsed is None:
        return None
    if not isinstance(parsed, Mapping):
        log.warning("skill %s read_args failed: non-mapping result %s", skill.name, type(parsed).__name__)
        return None
    return parsed


def safe_prepare_choice(
    skill: Skill,
    text: str,
    *,
    offered: tuple[tuple[str, str], ...] = (),
) -> ChoiceRequest | None:
    """Call ``skill.choice.prepare(text, offered)``, logging only the skill name and exception type on crash."""
    if skill.choice is None:
        return None
    try:
        req = skill.choice.prepare(text, offered)
    except Exception as exc:  # noqa: BLE001 - choice preparation crash falls through instead of failing the turn
        log.warning("skill %s choice.prepare failed: %s", skill.name, type(exc).__name__)
        return None
    if req is None:
        return None
    if not isinstance(req, ChoiceRequest):
        log.warning("skill %s choice.prepare failed: non-ChoiceRequest result %s", skill.name, type(req).__name__)
        return None
    return req


def safe_resolve_choice(
    skill: Skill,
    text: str,
    *,
    offered: tuple[tuple[str, str], ...] = (),
    picked: str,
) -> Mapping[str, Any] | None:
    """Call ``skill.choice.resolve(text, offered, picked)``, logging only the skill name and exception type on crash."""
    if skill.choice is None:
        return None
    try:
        parsed = skill.choice.resolve(text, offered, picked)
    except Exception as exc:  # noqa: BLE001 - choice resolution crash falls through instead of failing the turn
        log.warning("skill %s choice.resolve failed: %s", skill.name, type(exc).__name__)
        return None
    if parsed is None:
        return None
    if not isinstance(parsed, Mapping):
        log.warning("skill %s choice.resolve failed: non-mapping result %s", skill.name, type(parsed).__name__)
        return None
    return parsed


def safe_consider(skill: Skill, sentence: str, ctx: DryRunContext) -> Offer | None:
    """Call ``skill.consider(sentence, ctx)``, logging only skill name and error type on failure (never words)."""
    if skill.consider is None:
        return None
    try:
        offer = skill.consider(sentence, ctx)
    except Exception as exc:  # noqa: BLE001 - dry-run failure yields no offer
        log.warning("skill %s consider failed: %s", skill.name, type(exc).__name__)
        return None
    if offer is not None and not isinstance(offer, Offer):
        log.warning("skill %s consider failed: non-Offer result %s", skill.name, type(offer).__name__)
        return None
    return offer


def safe_speak(skill: Skill, result: SkillResult) -> str:
    """Call ``skill.speak(result)``, logging only the skill name and exception type on crash."""
    try:
        text = skill.speak(result)
    except Exception as exc:  # noqa: BLE001 - formatting crash must not end the turn with an error
        log.warning("skill %s speak failed: %s", skill.name, type(exc).__name__)
        return FALLBACK_SPOKEN[result.status]
    if not isinstance(text, str) or not text.strip():
        log.warning("skill %s speak failed: empty or non-string result", skill.name)
        return FALLBACK_SPOKEN[result.status]
    return text


class SkillRegistry:
    """In-memory registry of declared skills, keyed by skill name."""

    def __init__(self, skills: Iterable[Skill] = (), *, reserved_names: Iterable[str] | None = None) -> None:
        self._reserved: frozenset[str] = (
            _default_reserved_tool_names() if reserved_names is None else frozenset(reserved_names)
        )
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: Skill) -> None:
        if skill.name in self._reserved:
            raise ValueError(f"skill name {skill.name!r} conflicts with a built-in tool")
        if skill.name in self._skills:
            raise ValueError(f"duplicate skill name {skill.name!r}")
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def all(self) -> tuple[Skill, ...]:
        return tuple(self._skills.values())

    def __bool__(self) -> bool:
        return bool(self._skills)

    def __contains__(self, name: object) -> bool:
        return name in self._skills
