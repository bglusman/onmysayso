"""Core re-export of the declarative skill interface from ``onmysayso_tools.skill_spec``.

Adds core-owned built-in tool names to ``SkillRegistry``'s default reserved set so skills cannot shadow them.
"""

from __future__ import annotations

from collections.abc import Iterable

from onmysayso_tools.skill_spec import (
    FALLBACK_SPOKEN,
    NONE_OPTION,
    ChoiceRequest,
    Skill,
    SkillChoice,
    SkillResult,
    SkillStatus,
    safe_prepare_choice,
    safe_read_args,
    safe_resolve_choice,
    safe_speak,
    speak_tool_result,
)
from onmysayso_tools.skill_spec import SkillRegistry as _BaseSkillRegistry


def _reserved_tool_names() -> frozenset[str]:
    from onmysayso_tools.tools import BY_NAME

    from household.action_facts import NO_ACTION
    from household.authority import TOOL_CAP

    return frozenset(TOOL_CAP) | frozenset(BY_NAME) | {NO_ACTION}


class SkillRegistry(_BaseSkillRegistry):
    """Skill registry reserving every core built-in tool name and ``no_action``."""

    def __init__(self, skills: Iterable[Skill] = (), *, reserved_names: Iterable[str] | None = None) -> None:
        reserved = _reserved_tool_names() if reserved_names is None else frozenset(reserved_names)
        super().__init__(skills, reserved_names=reserved)


__all__ = [
    "FALLBACK_SPOKEN",
    "NONE_OPTION",
    "ChoiceRequest",
    "Skill",
    "SkillChoice",
    "SkillRegistry",
    "SkillResult",
    "SkillStatus",
    "safe_prepare_choice",
    "safe_read_args",
    "safe_resolve_choice",
    "safe_speak",
    "speak_tool_result",
]
