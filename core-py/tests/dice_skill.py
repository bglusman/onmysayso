"""Example skill outside the household core: rolling dice.

Used by tests only for now. Nothing in ``core-py/household/`` names this skill or its words.
"""

from __future__ import annotations

import random
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.skill_spec import Skill, SkillResult, SkillStatus

_NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
}

_COUNT_TOKEN = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty)"
_LEAD = r"^(?:(?:please|hey|hi|ok|okay|can\s+you|could\s+you|would\s+you|just)[ ,]+)*"
_TAIL = r"(?:[ ,]+(?:please|for\s+me|now|thanks|thank\s+you))*[.!?]?\s*$"

_D_NOTATION = re.compile(
    _LEAD + rf"roll(?:\s+(?P<count>{_COUNT_TOKEN}))?\s*d\s*(?P<sides>\d+)" + _TAIL,
    re.IGNORECASE,
)
_WORD_FORM = re.compile(
    _LEAD
    + rf"roll(?:\s+(?P<count>{_COUNT_TOKEN}))?(?:\s+(?P<sides>{_COUNT_TOKEN})[- ]sided)?\s+(?:die|dice)"
    + _TAIL,
    re.IGNORECASE,
)

MAX_DICE = 20
MIN_SIDES = 2
MAX_SIDES = 1000

DICE_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "count": {"type": "integer", "minimum": 1, "maximum": MAX_DICE, "description": "Number of dice to roll."},
        "sides": {"type": "integer", "minimum": MIN_SIDES, "maximum": MAX_SIDES, "description": "Number of sides per die."},
    },
    "additionalProperties": False,
}


def _parse_int(raw: str | None, *, default: int) -> int | None:
    if raw is None:
        return default
    lower = raw.lower()
    if lower in _NUMBER_WORDS:
        return _NUMBER_WORDS[lower]
    if lower.isdigit():
        return int(lower)
    return None


def parse_dice_args(text: str) -> dict[str, int] | None:
    """Parse a whole-utterance dice roll request without a model; return ``None`` if anything is left over."""
    stripped = text.strip()
    if not stripped:
        return None
    match = _D_NOTATION.fullmatch(stripped) or _WORD_FORM.fullmatch(stripped)
    if match is None:
        return None
    count = _parse_int(match.group("count"), default=1)
    sides = _parse_int(match.group("sides"), default=6)
    if count is None or sides is None:
        return None
    if not (1 <= count <= MAX_DICE) or not (MIN_SIDES <= sides <= MAX_SIDES):
        return None
    return {"count": count, "sides": sides}


def speak_dice_result(result: SkillResult) -> str:
    """Format an ok, refused, or failed dice roll for speech."""
    if result.status is SkillStatus.REFUSED:
        return "I'm not allowed to roll dice on this turn."
    if result.status is SkillStatus.FAILED:
        return "I couldn't roll the dice."
    data = result.value
    rolls = list(data["rolls"])
    sides = int(data["sides"])
    total = int(data["total"])
    if len(rolls) == 1:
        if sides == 6:
            return f"You rolled a {rolls[0]}."
        return f"You rolled a {rolls[0]} on a {sides}-sided die."
    joined = ", ".join(str(r) for r in rolls[:-1]) + f" and {rolls[-1]}"
    return f"You rolled {joined}, for a total of {total}."


def make_dice_skill(
    *,
    roller: Callable[[int], int] | None = None,
    cap: Cap = Cap.LOCAL_ANSWER,
    egress: bool = False,
    allow_private: bool = True,
    allow_guest: bool = True,
    allow_child: bool = True,
    run_override: Callable[[Mapping[str, Any], ToolContext], SkillResult] | None = None,
) -> Skill:
    """Build the dice skill with optional deterministic ``roller`` or custom ``run_override`` for tests."""
    pick = roller if roller is not None else (lambda sides: random.SystemRandom().randint(1, sides))

    def _run(args: Mapping[str, Any], ctx: ToolContext) -> SkillResult:
        if run_override is not None:
            return run_override(args, ctx)
        count = args.get("count", 1)
        sides = args.get("sides", 6)
        if (isinstance(count, bool) or not isinstance(count, int)
                or isinstance(sides, bool) or not isinstance(sides, int)
                or not (1 <= count <= MAX_DICE) or not (MIN_SIDES <= sides <= MAX_SIDES)):
            return SkillResult(SkillStatus.FAILED, reason="invalid dice arguments")
        rolls = [int(pick(sides)) for _ in range(count)]
        return SkillResult(
            SkillStatus.OK,
            value={"count": count, "sides": sides, "rolls": rolls, "total": sum(rolls)},
        )

    return Skill(
        name="dice",
        description="Roll one or more dice (default 6-sided) and report the results.",
        examples=("roll a die", "roll two dice", "roll a d20", "roll 3d6"),
        read_args=parse_dice_args,
        run=_run,
        speak=speak_dice_result,
        cap=cap,
        parameters=DICE_PARAMETERS,
        changes=False,
        egress=egress,
        allow_private=allow_private,
        allow_guest=allow_guest,
        allow_child=allow_child,
    )
