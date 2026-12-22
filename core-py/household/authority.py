"""Turn authority: single builder for ``TurnAccess``, tool capability mapping, and dispatch enforcement.

Follows AGENTS.md authority patterns 1-5:
- ``TurnAccess`` is built in ONE place (``access_for_turn``) and passed as a required keyword-only argument everywhere
  routing, memory, tool offering, or tool dispatch is decided. Never Optional, never defaulted.
- Closed vocabulary ``ProfileName`` is consumed with ``match`` and ``assert_never``; any unknown ceiling string fails
  closed to ``ProfileName.UNKNOWN``.
- ``TOOL_CAP`` covers every tool in ``librarian_tools.tools.BY_NAME``; an unknown tool name maps to ``Cap.LOCKS``
  (most restrictive, denied unless explicitly permitted).
- Tool capability is checked both when building the offered schema list AND again at dispatch time.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, assert_never

from librarian_programs.schema import PROGRAM_TOOL, program_schema
from librarian_programs.types import ProgramLimits
from librarian_tools.home import HOME_TOOL, HomeTool
from librarian_tools.tools import BY_NAME, Tool, ToolContext, dispatch, offered
from librarian_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess

if TYPE_CHECKING:
    from household.policy import TurnDecision
    from household.questions import RoomQuestions


class ProfileName(enum.Enum):
    """Closed vocabulary of ceiling profile names from ``librarian_voice.speakerid.access.PROFILES``."""

    ADULT = "adult"
    TEEN = "teen"
    HOUSEHOLD = "household"
    GUEST = "guest"
    CHILD = "child"
    UNKNOWN = "unknown"


def parse_profile(name: str) -> ProfileName:
    """Resolve a ceiling name; any unknown value fails closed to ``ProfileName.UNKNOWN``."""
    key = (name or "").strip().lower()
    try:
        return ProfileName(key)
    except ValueError:
        return ProfileName.UNKNOWN


def access_for_turn(*, ceiling: str, user: str | None, guest_hint: bool) -> TurnAccess:
    """Single builder for a turn's ``TurnAccess``.

    The device's configured ``ceiling`` sets the maximum capability set. A client ``guest`` hint may only lower
    capabilities to ``guest`` and clear ``person``.
    """
    prof = parse_profile(ceiling)
    ceiling_caps = PROFILES[prof.value] & ~Cap.WEB_EGRESS if prof is ProfileName.TEEN else PROFILES[prof.value]
    if prof is ProfileName.ADULT and user is None:
        prof = ProfileName.HOUSEHOLD  # an adult ceiling needs a named person; nobody linked is a shared device
    # Only a ceiling that belongs to one person carries that person; shared, guest and unknown ceilings never do.
    person = user if prof in (ProfileName.ADULT, ProfileName.TEEN, ProfileName.CHILD) else None
    match prof:
        case ProfileName.ADULT:
            dp = DeviceProfile.PERSONAL
        case ProfileName.TEEN:
            dp = DeviceProfile.PERSONAL if user is not None else DeviceProfile.SHARED
        case ProfileName.HOUSEHOLD:
            dp = DeviceProfile.SHARED
        case ProfileName.GUEST:
            dp = DeviceProfile.SHARED
        case ProfileName.CHILD:
            dp = DeviceProfile.CHILD
        case ProfileName.UNKNOWN:
            dp = DeviceProfile.CHILD
        case _:
            assert_never(prof)

    if dp is DeviceProfile.SHARED and person is None:
        # Nobody identified on a shared device: the guest set, never the device ceiling (fail closed, voice only lowers).
        guest_caps = ceiling_caps & PROFILES["guest"]  # never above the configured ceiling
        return TurnAccess(
            profile="guest",
            caps=guest_caps,
            device_profile=dp,
            basis="guest_hint" if guest_hint else "device",
            person=None,
            reason="client_guest_hint" if guest_hint else "shared_device_unidentified",
        )

    base = TurnAccess(
        profile=prof.value,
        caps=ceiling_caps,
        device_profile=dp,
        basis="device",
        person=person,
        reason="device_ceiling",
    )
    if guest_hint:
        return TurnAccess(
            profile="guest",
            caps=base.caps & PROFILES["guest"],
            device_profile=base.device_profile,
            basis="guest_hint",
            person=None,
            reason="client_guest_hint",
        )
    return base


# Capability required by every tool in librarian_tools.tools.BY_NAME plus HOME_TOOL and PROGRAM_TOOL.
TOOL_CAP: dict[str, Cap] = {
    "set_timer": Cap.TIMERS,
    "query_timer": Cap.TIMERS,
    "list_timers": Cap.TIMERS,
    "cancel_timer": Cap.TIMERS,
    "office_light": Cap.DEVICE_CONTROL,
    "ha_state": Cap.DEVICE_CONTROL,
    HOME_TOOL: Cap.DEVICE_CONTROL,
    PROGRAM_TOOL: Cap.DEVICE_CONTROL,
    "weather": Cap.LOCAL_ANSWER,
    "web_search": Cap.WEB_EGRESS,
    "fetch_url": Cap.WEB_EGRESS,
    "remember": Cap.MEMORY_WRITE,
    "memory_search": Cap.MEMORY_READ,
    "forget": Cap.MEMORY_WRITE,
    "get_time": Cap.LOCAL_ANSWER,
    "questions_game": Cap.LOCAL_ANSWER,
}
TIMER_TOOLS: frozenset[str] = frozenset(name for name, cap in TOOL_CAP.items() if cap == Cap.TIMERS)
REFUSED_PRIVATE_TIMER = "refused: timers are not available on a private or off-the-record turn"
REFUSED_PRIVATE_PROGRAM = "refused: programs are not available on a private or off-the-record turn"
REFUSED_PRIVATE_NETWORK = "refused: this conversation holds private content, so nothing may leave the house"
UNNAMED_TIMER = " It has no name, so refer to it by its length."


def cap_for_tool(name: str) -> Cap:
    """Capability required to offer or run ``name``. Unknown tool names map to the most restrictive cap."""
    return TOOL_CAP.get(name, Cap.LOCKS)


class _HomeToolOffer:
    """Offered tool adapter for ``HomeTool`` matching the ``.name`` / ``.schema()`` surface of ``Tool``."""

    name: str = HOME_TOOL

    def __init__(self, home: HomeTool, *, allow_locks: bool, allow_people: bool) -> None:
        self._home = home
        self._allow_locks = allow_locks
        self._allow_people = allow_people

    def schema(self) -> dict[str, Any]:
        return self._home.schema(allow_locks=self._allow_locks, allow_people=self._allow_people)


class _QuestionsOffer:
    name: str = "questions_game"

    def schema(self) -> dict[str, Any]:
        from household.questions import QUESTION_SCHEMA
        return QUESTION_SCHEMA


class _ProgramToolOffer:
    """Offered tool adapter for ``run_program`` matching the ``.name`` / ``.schema()`` surface of ``Tool``."""

    name: str = PROGRAM_TOOL

    def __init__(self, limits: ProgramLimits) -> None:
        self._limits = limits

    def schema(self) -> dict[str, Any]:
        return program_schema(self._limits.max_runtime_s, self._limits.max_tool_calls)


def offered_tools(
    *,
    decision: TurnDecision,
    home: HomeTool | None = None,
    programs: ProgramLimits | None = None,
    questions: RoomQuestions | None = None,
) -> list[Tool | _HomeToolOffer | _ProgramToolOffer | _QuestionsOffer]:
    """Tools offered to the model for this turn: intersection of privacy/child rules and ``TurnAccess`` caps."""
    out: list[Tool | _HomeToolOffer | _ProgramToolOffer | _QuestionsOffer] = [
        t for t in offered(decision.holds_private, decision.child)
        if decision.allows(cap_for_tool(t.name)) and not (decision.private_turn and t.name in TIMER_TOOLS)
    ]
    if home is not None and decision.allows(cap_for_tool(HOME_TOOL)):
        out.append(_HomeToolOffer(home, allow_locks=decision.allows(Cap.LOCKS),
                                  allow_people=not (decision.guest or decision.child)))
    if programs is not None and not decision.private_turn and decision.allows(cap_for_tool(PROGRAM_TOOL)):
        out.append(_ProgramToolOffer(programs))
    if questions is not None and not decision.private_turn and not decision.guest:
        out.append(_QuestionsOffer())
    return out


def _always_valid() -> bool:
    return True


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    ctx: ToolContext,
    *,
    decision: TurnDecision,
    still_valid: Callable[[], bool] = _always_valid,
) -> str:
    """Check ``TurnAccess`` (and mid-turn revocation) at call time before delegating to ``HomeTool``, programs, or ``dispatch``."""
    if name == "questions_game":
        if decision.private_turn or decision.guest or not still_valid():
            return "refused: game requires a verified player on a normal turn"
        game = getattr(ctx.assistant, "questions", None)
        return game.run(args) if game is not None else "refused: no verified game room"
    if name == HOME_TOOL:
        cap = cap_for_tool(name)
        if not decision.allows(cap):
            return f"refused: {name} is not permitted for this turn"
        if cap != Cap.LOCAL_ANSWER and not still_valid():
            return "refused: speaker identity was withdrawn"
        home: HomeTool | None = getattr(ctx.assistant, "home", None)
        if home is None:
            return f"error: unknown tool {name!r}"
        return home.run(args, allow_locks=decision.allows(Cap.LOCKS), allow_people=not (decision.guest or decision.child))
    if name == PROGRAM_TOOL:
        cap = cap_for_tool(name)
        if not decision.allows(cap):
            return f"refused: {name} is not permitted for this turn"
        if cap != Cap.LOCAL_ANSWER and not still_valid():
            return "refused: speaker identity was withdrawn"
        if decision.private_turn:
            return REFUSED_PRIVATE_PROGRAM
        prog = getattr(ctx.assistant, "programs", None)
        if prog is None:
            return f"error: unknown tool {name!r}"
        code = args.get("code") if isinstance(args, dict) else None
        if not isinstance(code, str) or not code.strip():
            return "error: missing argument(s) ['code']"
        return prog.run(code, ctx=ctx, decision=decision, still_valid=still_valid)
    if name not in BY_NAME:
        return f"error: unknown tool {name!r}"
    cap = cap_for_tool(name)
    if not decision.allows(cap):
        return f"refused: {name} is not permitted for this turn"
    if cap != Cap.LOCAL_ANSWER and not still_valid():
        return "refused: speaker identity was withdrawn"
    if cap == Cap.WEB_EGRESS and decision.holds_private:
        return REFUSED_PRIVATE_NETWORK
    if name in TIMER_TOOLS and decision.private_turn:
        return REFUSED_PRIVATE_TIMER
    if name == "set_timer" and decision.holds_private and args.get("label"):
        # The model may have taken the label from private context, and a timer is announced to the whole room or a phone.
        out = dispatch(name, {**args, "label": ""}, ctx)
        return out if out.startswith("error") else out + UNNAMED_TIMER
    return dispatch(name, args, ctx)


def may_use_hosted(*, decision: TurnDecision, prefer_hosted: bool) -> bool:
    """True only when hosted is preferred and the decision allows a hosted model (nothing private, not guest, cap)."""
    return bool(prefer_hosted and decision.hosted_allowed)
