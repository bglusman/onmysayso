"""Declarative skill interface and registry for the household core.

A skill declares its name, one-line description, example phrases, a deterministic argument reader (no model), an action,
and how to speak any result (ok, refused, failed). Core modules depend only on this interface and never name a skill.
"""

from __future__ import annotations

import enum
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from onmysayso_voice.speakerid.access import Cap

if TYPE_CHECKING:
    from onmysayso_tools.tools import ToolContext

log = logging.getLogger(__name__)

_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
NONE_OPTION = "none"


def _empty_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}, "additionalProperties": False}


def _reserved_tool_names() -> frozenset[str]:
    from onmysayso_tools.tools import BY_NAME

    from household.action_facts import NO_ACTION
    from household.authority import TOOL_CAP

    return frozenset(TOOL_CAP) | frozenset(BY_NAME) | {NO_ACTION}


class SkillStatus(enum.Enum):
    """Closed vocabulary of outcomes returned by a skill action."""

    OK = "ok"
    REFUSED = "refused"
    FAILED = "failed"


@dataclass(frozen=True)
class SkillResult:
    """Structured result of running a skill action, passed to ``Skill.speak``."""

    status: SkillStatus
    value: Any = None
    reason: str = ""


@dataclass(frozen=True)
class Skill:
    """One registered skill declaration.

    ``cap``, ``allow_private``, ``allow_guest`` and ``allow_child`` are required with no default so every skill explicitly
    declares the capability it needs and which turn audiences may use it.
    ``read_args`` parses the full utterance without a model and returns ``None`` if it cannot account for the whole
    request. ``speak`` turns any ``SkillResult`` (``OK``, ``REFUSED`` or ``FAILED``) into spoken text.
    """

    name: str
    description: str
    examples: tuple[str, ...]
    read_args: Callable[[str], Mapping[str, Any] | None]
    run: Callable[[Mapping[str, Any], ToolContext], SkillResult]
    speak: Callable[[SkillResult], str]
    cap: Cap
    parameters: Mapping[str, Any] = field(default_factory=_empty_parameters)
    changes: bool = False
    egress: bool = False
    allow_private: bool = field(kw_only=True)
    allow_guest: bool = field(kw_only=True)
    allow_child: bool = field(kw_only=True)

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
        for flag_name in ("changes", "egress", "allow_private", "allow_guest", "allow_child"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"skill {self.name!r}: {flag_name} must be boolean")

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


def safe_read_args(skill: Skill, text: str) -> Mapping[str, Any] | None:
    """Call ``skill.read_args(text)``, logging only the skill name and exception type on crash."""
    try:
        parsed = skill.read_args(text)
    except Exception as exc:  # noqa: BLE001 - reader crash falls through instead of failing the turn
        log.warning("skill %s read_args failed: %s", skill.name, type(exc).__name__)
        return None
    if parsed is None:
        return None
    if not isinstance(parsed, Mapping):
        log.warning("skill %s read_args failed: non-mapping result %s", skill.name, type(parsed).__name__)
        return None
    return parsed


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

    def __init__(self, skills: Iterable[Skill] = ()) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: Skill) -> None:
        if skill.name in _reserved_tool_names():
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
