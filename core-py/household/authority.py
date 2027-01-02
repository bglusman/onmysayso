"""Turn authority: single builder for ``TurnAccess``, tool capability mapping, and dispatch enforcement.

Follows AGENTS.md authority patterns 1-5:
- ``TurnAccess`` is built in ONE place (``access_for_turn``) and passed as a required keyword-only argument everywhere
  routing, memory, tool offering, or tool dispatch is decided. Never Optional, never defaulted.
- Closed vocabulary ``ProfileName`` is consumed with ``match`` and ``assert_never``; any unknown ceiling string fails
  closed to ``ProfileName.UNKNOWN``.
- ``TOOL_CAP`` covers every tool in ``onmysayso_tools.tools.BY_NAME``; an unknown tool name maps to ``Cap.LOCKS``
  (most restrictive, denied unless explicitly permitted).
- Tool capability is checked both when building the offered schema list AND again at dispatch time.
"""

from __future__ import annotations

import enum
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, assert_never

from onmysayso_programs.schema import PROGRAM_TOOL, program_schema
from onmysayso_programs.types import ProgramLimits
from onmysayso_protocol import messages as m
from onmysayso_tools.home import FORECAST_TOOL, HOME_CONTROL_TOOLS, HOME_TOOL, NO_HOME_REPLY, HomeTool
from onmysayso_tools.media import MEDIA_TOOL, BookOffer, MediaTool
from onmysayso_tools.media import changes as media_changes
from onmysayso_tools.outcome import Changed, Closed, Failed, Looked, LookupFailed, Malformed, Outcome, went_wrong
from onmysayso_tools.outside import NOT_AN_ADDRESS, TurnOutside, mark_printed, plain
from onmysayso_tools.recipes import RECIPE_TOOL, RecipeTool, run_in_turn
from onmysayso_tools.tools import BY_NAME, RESULT_MAX_CHARS, Tool, ToolContext, dispatch, offered
from onmysayso_voice.speakerid.access import HIGH_HARM, Cap, TurnAccess

from household.confirm import assumed_refusal

from household.mcp_config import DEFAULT_PLACE, McpServerConfig, McpToolConfig, Who
from household.skill_spec import FALLBACK_SPOKEN, Skill, SkillRegistry, SkillResult, SkillStatus, safe_speak

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from household.forget import ForgetRequest
    from household.listening import ListeningRequest
    from household.mcp_tools import McpOffer, TurnMcp
    from household.policy import TurnDecision
    from household.questions import RoomQuestions


class ProfileName(enum.Enum):
    """Closed vocabulary of ceiling profile names from ``onmysayso_voice.speakerid.access.PROFILES``."""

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
    """Thin wrapper over the ``turn_access`` decision for callers and tests using ``TurnAccess``."""
    from household.decisions import TurnAccessFacts, decide, to_turn_access, unwrap_decision

    result = decide(
        "turn_access",
        TurnAccessFacts(
            ceiling=ceiling,
            device_user=user,
            is_gateway=False,
            mode="normal",
            guest_hint=guest_hint,
            limit=None,
            speaker_state="none",
            speaker_person=None,
            speaker_ceiling="unknown",
            speaker_caps=0,
            playing=False,
            turn_source=None,
            voice_recognized=False,
            place="home",
            others_listening=False,
        ),
    )
    return to_turn_access(unwrap_decision(result))


# Capability required by every tool in onmysayso_tools.tools.BY_NAME plus HOME_TOOL and PROGRAM_TOOL.
TOOL_CAP: dict[str, Cap] = {
    "set_timer": Cap.TIMERS,
    "query_timer": Cap.TIMERS,
    "list_timers": Cap.TIMERS,
    "cancel_timer": Cap.TIMERS,
    "office_light": Cap.DEVICE_CONTROL,
    "ha_state": Cap.DEVICE_CONTROL,
    HOME_TOOL: Cap.DEVICE_CONTROL,
    # Speakers are devices, so only a turn the speaker made private withholds them. A search that would reach a streaming
    # provider is refused inside the tool (``may_send_out``) without WEB_EGRESS or once the conversation holds private content.
    MEDIA_TOOL: Cap.DEVICE_CONTROL,
    # A dish name leaves the house (TheMealDB), so it is web egress: no child, no private turn.
    RECIPE_TOOL: Cap.WEB_EGRESS,
    PROGRAM_TOOL: Cap.DEVICE_CONTROL,
    "weather": Cap.LOCAL_ANSWER,
    "web_search": Cap.WEB_EGRESS,
    "fetch_url": Cap.WEB_EGRESS,
    "remember": Cap.MEMORY_WRITE,
    "memory_search": Cap.MEMORY_READ,
    "forget": Cap.MEMORY_WRITE,
    "get_time": Cap.LOCAL_ANSWER,
    "questions_game": Cap.LOCAL_ANSWER,
    # Session state only (how this call listens). The cap is not what limits it: ``may_set_listening`` (adult only) is.
    "set_listening_mode": Cap.DEVICE_CONTROL,
}
TIMER_TOOLS: frozenset[str] = frozenset(name for name, cap in TOOL_CAP.items() if cap == Cap.TIMERS)
REFUSED_NO_HOME = Failed("refused: this place has no home control", NO_HOME_REPLY)


def has_home_control(assistant: Any) -> bool:
    """False when the turn's place has no Home Assistant. Every turn of the core carries its place's client, or None;
    a caller without one (a skill's own test) has no place to refuse for, and each tool still checks what it has."""
    comp = getattr(assistant, "c", None)
    return getattr(comp, "ha", True) is not None


def has_forecast(assistant: Any) -> bool:
    """True when the turn's place has Home Assistant or an Open-Meteo location configured."""
    if has_home_control(assistant):
        return True
    extra: Any = getattr(assistant, "skill_extra", None)
    if not isinstance(extra, Mapping):
        return False
    raw: Any = extra.get(FORECAST_TOOL)  # type: ignore[reportUnknownMemberType]
    if not isinstance(raw, Mapping):
        return False
    source: Any = raw.get("source")  # type: ignore[reportUnknownMemberType]
    place: Any = raw.get("place")  # type: ignore[reportUnknownMemberType]
    return source in ("auto", "open_meteo") and isinstance(place, Mapping)
REFUSED_PRIVATE_TIMER = Failed("refused: timers are not available on a private or off-the-record turn",
                               "timers are not available on a private or off-the-record turn")
REFUSED_PRIVATE_PROGRAM = Failed("refused: programs are not available on a private or off-the-record turn",
                                 "programs are not available on a private or off-the-record turn")
REFUSED_PRIVATE_NETWORK = "refused: this conversation holds private content, so nothing may leave the house"
UNNAMED_TIMER = " It has no name, so refer to it by its length."


def _private_blocked(name: str, decision: TurnDecision) -> bool:
    return decision.private_turn and name in TIMER_TOOLS


def may_change(name: str, args: dict[str, Any], *, skills: SkillRegistry | None = None) -> bool:
    """Whether this call is there to change something, as the tool itself declares. The home tool counts as one: only
    its answer tells. So does an unknown tool: a model that called it wanted something done."""
    if name in BY_NAME:
        return BY_NAME[name].changes
    if name == "questions_game":
        from household.questions import changes as game_changes
        return game_changes(args)
    if name == MEDIA_TOOL:
        return media_changes(args)
    if skills is not None and name not in TOOL_CAP and (skill := skills.get(name)) is not None and skill.tool is None:
        return skill.changes
    return name != RECIPE_TOOL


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

    def offered_names(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._home.target_screening_names(allow_locks=self._allow_locks, allow_people=self._allow_people))

    def target_context(self) -> dict[str, Any]:
        allow_locks, allow_people = self._allow_locks, self._allow_people
        home = self._home

        def _read_state(entity_id: str) -> dict[str, Any] | None:
            return home.read_state_if_offered(entity_id, allow_locks=allow_locks, allow_people=allow_people)

        def _refresh() -> tuple[tuple[tuple[str, str], ...], dict[str, Any]]:
            """The names and this context again, once the home has listed its devices if it had not yet."""
            if home.screen_names is None:
                home.refresh()
            return self.offered_names(), self.target_context()

        return {
            "refresh": _refresh,
            "devices": tuple(home.offered_devices(allow_locks=allow_locks, allow_people=allow_people)),
            "device_rooms": dict(home.device_rooms),
            "read_state": _read_state,
        }


class _QuestionsOffer:
    name: str = "questions_game"

    def schema(self) -> dict[str, Any]:
        from household.questions import QUESTION_SCHEMA
        return QUESTION_SCHEMA


class _ListeningOffer:
    name: str = "set_listening_mode"

    def schema(self) -> dict[str, Any]:
        from household.listening import LISTENING_SCHEMA
        return LISTENING_SCHEMA


class _MediaOffer:
    name: str = MEDIA_TOOL

    def __init__(self, media: MediaTool) -> None:
        self._media = media

    def schema(self) -> dict[str, Any]:
        return self._media.schema()


class _RecipeOffer:
    name: str = RECIPE_TOOL

    def __init__(self, recipes: RecipeTool) -> None:
        self._recipes = recipes

    def schema(self) -> dict[str, Any]:
        return self._recipes.schema()


def may_set_listening(decision: TurnDecision) -> bool:
    """Only an identified, listed adult changes how a call listens: the adult profile is reached only through a named
    person, and a guest hint, a demotion or an unknown voice lowers it. Checked when offering AND when dispatching."""
    return (decision.profile is ProfileName.ADULT and decision.person is not None and not decision.guest
            and not decision.child and decision.allows(cap_for_tool("set_listening_mode")))


def mcp_refusal(server: McpServerConfig, tool: McpToolConfig, *, decision: TurnDecision, place: str = DEFAULT_PLACE) -> str | None:
    """Why this turn may not use this tool of an MCP server; None: it may. Asked when offering AND when dispatching.

    The core cannot see what a server keeps, so a private turn uses none. The config says who may use a tool and at which
    places, and the turn's own limits still hold: nothing of a child leaves the house, a teen has no egress, and only who
    may control devices changes things."""
    if place not in server.places:
        return "refused: this tool is not available at this place"
    if decision.private_turn:
        return "refused: tools of other programs are not available on a private or off-the-record turn"
    if decision.guest or decision.person is None or decision.lowered:
        return "refused: this tool is only for people who are recognized"
    match tool.users.who:
        case Who.ADULTS:
            may = decision.profile is ProfileName.ADULT
        case Who.FAMILY:
            may = decision.profile in (ProfileName.ADULT, ProfileName.TEEN, ProfileName.CHILD)
        case Who.NAMED:
            may = decision.person in tool.users.people
        case _:
            assert_never(tool.users.who)
    if not may or (server.outside and decision.child):
        return "refused: this person may not use this tool"
    if not decision.allows((Cap.WEB_EGRESS if server.outside else Cap.LOCAL_ANSWER) | (Cap.DEVICE_CONTROL if tool.changes else Cap.NONE)):
        return "refused: this tool is not permitted for this turn"
    if server.outside and decision.holds_private:
        return REFUSED_PRIVATE_NETWORK
    return None


_ONLY_TELLS = frozenset({"get_time", "weather", "calculator"})  # by name: a new tool is closed until somebody has thought about it


def _closed_by_data(name: str, mcp: TurnMcp | None) -> bool:
    """An MCP server's text is before the model: what it asks for now may be that text's idea, so it only gets what is harmless."""
    return mcp is not None and bool(mcp.closed_by) and name not in _ONLY_TELLS


def _closed_by_outside(name: str, outside: TurnOutside, skill: Skill | None = None) -> str | None:
    """Why what this turn has read from the web or from memory closes this tool, whatever its arguments; None: it does not."""
    target = skill.tool if skill is not None and skill.tool is not None else name
    if target in _ONLY_TELLS:
        return None
    cap = TOOL_CAP.get(target, Cap.NONE) | (skill.cap if skill is not None else Cap.NONE)
    return outside.closes(target, leaves_house=bool(cap & Cap.WEB_EGRESS) or skill is not None and skill.egress)


def _outside_refusal(name: str, args: dict[str, Any], outside: TurnOutside, skills: SkillRegistry | None) -> str | None:
    """``_closed_by_outside`` for one call."""
    skill = skills.get(name) if skills is not None and name not in TOOL_CAP else None
    refusal = _closed_by_outside(name, outside, skill) or (
        outside.refuses(name, args, leaves_house=False) if name not in _ONLY_TELLS else None)
    if refusal is None or not may_change(name, args, skills=skills):
        return refusal
    return Closed(refusal, outside.closed_line())


def _note_source(skill: Skill, outside: TurnOutside) -> None:
    """What a skill brings from outside is outside text, whoever called it."""
    if skill.egress or skill.cap & Cap.WEB_EGRESS:
        outside.sources.add("the web")


@dataclass(frozen=True)
class ProgramTerms(ProgramLimits):
    """The limits of a turn's programs, and what else the model is told about them: see ``program_schema``."""

    goes_on: bool = False
    running: bool = False


class _ProgramToolOffer:
    """Offered tool adapter for ``run_program`` matching the ``.name`` / ``.schema()`` surface of ``Tool``."""

    name: str = PROGRAM_TOOL

    def __init__(self, limits: ProgramLimits) -> None:
        self._limits = limits

    def schema(self) -> dict[str, Any]:
        if not isinstance(self._limits, ProgramTerms):
            return program_schema(self._limits.max_runtime_s, self._limits.max_tool_calls)
        return program_schema(self._limits.max_runtime_s, self._limits.max_tool_calls, max_sleep_s=self._limits.max_sleep_s,
                              goes_on=self._limits.goes_on, running=self._limits.running)


class _SkillOffer:
    """Offered tool adapter for a registered ``Skill`` matching the ``.name`` / ``.schema()`` surface of ``Tool``."""

    def __init__(self, skill: Skill) -> None:
        self.name: str = skill.name
        self._skill = skill

    def schema(self) -> dict[str, Any]:
        return self._skill.schema()


def validate_skills(registry: SkillRegistry) -> None:
    """Refuse any registered skill whose name conflicts with a built-in tool or whose target tool is invalid."""
    from household.action_facts import NO_ACTION

    reserved = frozenset(TOOL_CAP) | frozenset(BY_NAME) | {NO_ACTION}
    for skill in registry.all():
        if skill.name in reserved:
            raise ValueError(f"skill name {skill.name!r} conflicts with a built-in tool")
        if skill.name in _ONLY_TELLS and (skill.changes or skill.egress):
            raise ValueError(f"skill {skill.name!r} stays open beside text from outside, so it may not change or send anything")
        if skill.tool is not None:
            if skill.tool not in TOOL_CAP:
                raise ValueError(f"skill {skill.name!r}: unknown target tool {skill.tool!r}")
            if skill.tool in BY_NAME and skill.changes != BY_NAME[skill.tool].changes:
                raise ValueError(f"skill {skill.name!r}: changes={skill.changes} does not match tool {skill.tool!r}")


def offered_tools(
    *,
    decision: TurnDecision,
    home: HomeTool | None = None,
    programs: ProgramLimits | None = None,
    questions: RoomQuestions | None = None,
    listening: ListeningRequest | None = None,
    media: MediaTool | None = None,
    recipes: RecipeTool | None = None,
    mcp: TurnMcp | None = None,
    outside: TurnOutside | None = None,
    skills: SkillRegistry | None = None,
    has_home: bool = True,
    has_open_forecast: bool = True,
) -> list[Tool | _HomeToolOffer | _ProgramToolOffer | _QuestionsOffer | _ListeningOffer | _MediaOffer | _RecipeOffer | McpOffer | _SkillOffer]:
    """Tools offered to the model for this turn: intersection of privacy/child rules and ``TurnAccess`` caps."""
    out: list[Tool | _HomeToolOffer | _ProgramToolOffer | _QuestionsOffer | _ListeningOffer | _MediaOffer | _RecipeOffer | McpOffer | _SkillOffer] = [
        t for t in offered(decision.holds_private, decision.child)
        if decision.allows(cap_for_tool(t.name)) and not _private_blocked(t.name, decision)
        and (has_home or t.name not in HOME_CONTROL_TOOLS)
        and (has_home or has_open_forecast or t.name != FORECAST_TOOL)
    ]
    if has_home and home is not None and decision.allows(cap_for_tool(HOME_TOOL)):
        out.append(_HomeToolOffer(home, allow_locks=decision.allows(Cap.LOCKS),
                                  allow_people=not (decision.guest or decision.child)))
    if programs is not None and not decision.private_turn and decision.allows(cap_for_tool(PROGRAM_TOOL)):
        out.append(_ProgramToolOffer(programs))
    if (questions is not None and not decision.private_turn and not decision.guest
            and decision.allows(cap_for_tool("questions_game"))):
        out.append(_QuestionsOffer())
    if listening is not None and may_set_listening(decision):
        out.append(_ListeningOffer())
    if has_home and media is not None and not decision.private_turn and decision.allows(cap_for_tool(MEDIA_TOOL)):
        out.append(_MediaOffer(media))
    # Tools that belong to no home (cooking, web lookup) are offered at every place.
    if recipes is not None and not decision.holds_private and not decision.child and decision.allows(cap_for_tool(RECIPE_TOOL)):
        out.append(_RecipeOffer(recipes))
    if mcp is not None:
        out = [t for t in out if not _closed_by_data(t.name, mcp)]
        out += [o for o in mcp.offers() if mcp_refusal(o.server, o.tool, decision=decision, place=mcp.place) is None]
    if skills is not None:
        out += [_SkillOffer(s) for s in permitted_skills(skills, decision=decision, mcp=mcp, has_home=has_home, has_open_forecast=has_open_forecast) if is_chat_tool(s)]
    if outside is not None:  # checked again at the call, whoever makes it
        out = [t for t in out if _closed_by_outside(t.name, outside, skills.get(t.name) if skills is not None else None) is None]
    return out


def target_offered_names(
    tool_name: str,
    ctx: ToolContext,
    *,
    decision: TurnDecision,
) -> tuple[tuple[str, str], ...]:
    """Names offered by ``tool_name`` under ``decision`` for this turn; empty when none."""
    mcp: TurnMcp | None = getattr(ctx.assistant, "mcp", None)
    for offer in offered_tools(decision=decision, home=getattr(ctx.assistant, "home", None), mcp=mcp,
                               has_home=has_home_control(ctx.assistant), has_open_forecast=has_forecast(ctx.assistant)):
        if offer.name == tool_name and isinstance(offer, _HomeToolOffer):
            return offer.offered_names()
    return ()


def target_context(
    tool_name: str,
    ctx: ToolContext,
    *,
    decision: TurnDecision,
) -> dict[str, Any]:
    """Gated per-turn target metadata for ``tool_name`` under ``decision``; empty when none."""
    mcp: TurnMcp | None = getattr(ctx.assistant, "mcp", None)
    for offer in offered_tools(decision=decision, home=getattr(ctx.assistant, "home", None), mcp=mcp,
                               has_home=has_home_control(ctx.assistant), has_open_forecast=has_forecast(ctx.assistant)):
        if offer.name == tool_name and isinstance(offer, _HomeToolOffer):
            return offer.target_context()
    return {}


def is_chat_tool(skill: Skill) -> bool:
    """Whether a chat model may be offered ``skill`` and call it."""
    return skill.tool is None and skill.chat_tool and not skill.router_only


def skill_refusal(
    skill: Skill,
    *,
    decision: TurnDecision,
    mcp: TurnMcp | None = None,
    has_home: bool = True,
    has_open_forecast: bool = True,
) -> str | None:
    """Why this turn may not use ``skill``; None: it may. Checked when offering to the router AND when dispatching."""
    if not has_home and skill.tool in HOME_CONTROL_TOOLS:
        return "refused: this place has no home control"
    if not has_home and not has_open_forecast and skill.tool == FORECAST_TOOL:
        return "refused: this place has no home control"
    if _closed_by_data(skill.name, mcp):
        return "refused: this skill is closed while untrusted server output is in context"
    if skill.tool is not None:
        if _closed_by_data(skill.tool, mcp):
            return "refused: this skill is closed while untrusted server output is in context"
        if _private_blocked(skill.tool, decision):
            return "refused: this skill is not available on a private or off-the-record turn"
    if not skill.allow_private and decision.private_turn:
        return "refused: this skill is not available on a private or off-the-record turn"
    if not skill.allow_guest and decision.guest:
        return "refused: this skill is not available to guests"
    if not skill.allow_child and decision.child:
        return "refused: this skill is not available on a child turn"
    if skill.changes and decision.perhaps_the_tv:  # whatever right it names: that voice changes nothing
        return f"refused: {skill.name} is not permitted for this turn"
    required = skill.cap | TOOL_CAP.get(skill.name, Cap.NONE)
    if skill.tool is not None:
        required |= TOOL_CAP.get(skill.tool, Cap.LOCKS)
    if skill.egress:
        required |= Cap.WEB_EGRESS
    has_egress = skill.egress or bool(required & Cap.WEB_EGRESS)
    if skill.tool is not None and skill.tool in BY_NAME and BY_NAME[skill.tool].network:
        has_egress = True
    if has_egress and decision.child:
        return "refused: this skill is not available on a child turn"
    if has_egress and decision.holds_private:
        return REFUSED_PRIVATE_NETWORK
    if not decision.allows(required):
        return f"refused: {skill.name} is not permitted for this turn"
    return None


def permitted_skills(
    registry: SkillRegistry,
    *,
    decision: TurnDecision,
    mcp: TurnMcp | None = None,
    has_home: bool = True,
    has_open_forecast: bool = True,
) -> tuple[Skill, ...]:
    """Registered skills permitted for this turn."""
    return tuple(skill for skill in registry.all() if skill_refusal(skill, decision=decision, mcp=mcp, has_home=has_home, has_open_forecast=has_open_forecast) is None)


def _always_valid() -> bool:
    return True


def dispatch_skill(
    skill: Skill,
    args: Mapping[str, Any],
    ctx: ToolContext,
    *,
    decision: TurnDecision,
    still_valid: Callable[[], bool] = _always_valid,
) -> SkillResult:
    """Run one registered skill through the same authority checks as a tool call."""
    mcp: TurnMcp | None = getattr(ctx.assistant, "mcp", None)
    if (refusal := skill_refusal(skill, decision=decision, mcp=mcp, has_home=has_home_control(ctx.assistant), has_open_forecast=has_forecast(ctx.assistant))) is not None:
        return SkillResult(SkillStatus.REFUSED, reason=refusal)
    if (closed := _closed_by_outside(skill.name, ctx.outside, skill)) is not None:
        return SkillResult(SkillStatus.REFUSED, reason=closed)
    if skill.gives_away and getattr(ctx.assistant, "thinking_first", False):
        return SkillResult(SkillStatus.REFUSED, reason="refused: ask them what they think first, and do not say the answer")
    if not still_valid():
        return SkillResult(SkillStatus.REFUSED, reason="refused: speaker identity was withdrawn")
    if skill.tool is not None:
        if skill.tool not in TOOL_CAP:
            return SkillResult(SkillStatus.FAILED, reason=f"failed: unknown target tool {skill.tool!r}")
        def call(call_args: dict[str, Any]) -> str:  # said as it is, and not read by the model
            return plain(dispatch_tool(skill.tool or "", call_args, ctx, decision=decision, still_valid=still_valid,
                                       retry_on_miss=skill.retry_on_miss))

        if skill.through is not None:
            result = skill.through(args, ctx, call)
            if result.status is SkillStatus.OK:
                _note_source(skill, ctx.outside)
            return result
        out = call(dict(args))
        if went_wrong(out):
            status = SkillStatus.REFUSED if str(out).startswith("refused") else SkillStatus.FAILED
            return SkillResult(status, value=out, reason=str(out))
        _note_source(skill, ctx.outside)
        return SkillResult(SkillStatus.OK, value=out)
    assert skill.run is not None
    try:
        out = skill.run(args, ctx)
    except Exception as exc:  # noqa: BLE001 - skill failures become FAILED results for skill.speak
        log.warning("skill %s run failed: %s", skill.name, type(exc).__name__)
        return SkillResult(SkillStatus.FAILED, reason=type(exc).__name__)
    if not isinstance(out, SkillResult):  # pyright: ignore[reportUnnecessaryIsInstance] - untrusted skill return value
        log.warning("skill %s run failed: invalid result type %s", skill.name, type(out).__name__)
        return SkillResult(SkillStatus.FAILED, reason="invalid_result")
    if out.status is not SkillStatus.REFUSED:
        _note_source(skill, ctx.outside)
    return out


def skill_result_outcome(skill: Skill, result: SkillResult, spoken: str) -> str:
    """Convert a ``SkillResult`` and its spoken text into an ``Outcome`` or ``Looked`` string."""
    match result.status:
        case SkillStatus.OK:
            if skill.changes and not isinstance(result.value, Looked):
                return Changed(spoken, "" if spoken == FALLBACK_SPOKEN[SkillStatus.OK] else spoken)
            return Looked(spoken)
        case SkillStatus.REFUSED:
            raw = result.reason.strip()
            text = raw if raw.startswith("refused:") else (f"refused: {raw}" if raw else f"refused: {skill.name} is not permitted for this turn")
            return Failed(text, spoken)
        case SkillStatus.FAILED:
            raw = result.reason.strip()
            text = raw if raw.startswith(("failed:", "error:")) else (f"failed: {raw}" if raw else f"failed: {skill.name}")
            return Failed(text, spoken)
        case _:
            assert_never(result.status)


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    ctx: ToolContext,
    *,
    decision: TurnDecision,
    still_valid: Callable[[], bool] = _always_valid,
    retry_on_miss: bool = True,
    anybody: bool = False,
) -> str:
    """Run one call through the checks and see that its result says what happened: a refusal or an error of a call that is
    there to change something is a ``Failed``, and one that only looks can fail to change nothing.
    ``anybody``: a "stop" or "pause" for what we play in this room needs no rights, and private talk does not forbid it: a word
    that short rarely tells whose voice it is, and nothing leaves the house."""
    out = _checked_dispatch(name, args, ctx, decision=decision, still_valid=still_valid, retry_on_miss=retry_on_miss, anybody=anybody)
    if (conf := getattr(out, "confirm", None)) is not None:
        ctx.assistant.pending_offer = (conf[0], name, conf[1], str(out))
    if asked := getattr(out, "asked_rooms", ()):
        ctx.assistant.asked_rooms = asked
    if decision.assumed_high_harm:
        no_voice_for: str | None = getattr(ctx.assistant, "no_voice_for", None)
        if isinstance(out, Failed) and str(out).startswith("refused: locks and covers"):
            req = str(args.get("request") or "") if name == HOME_TOOL else str(getattr(ctx.assistant, "said", "") or "")
            return Failed(str(out), assumed_refusal(request=req, no_voice_for=no_voice_for))
        if not isinstance(out, (Outcome, Looked)) and str(out).startswith("refused") and (cap_for_tool(name) & HIGH_HARM):
            req = str(getattr(ctx.assistant, "said", "") or "")
            return Failed(str(out), assumed_refusal(request=req, no_voice_for=no_voice_for))
    skills: SkillRegistry | None = getattr(ctx.assistant, "skills", None)
    if not may_change(name, args, skills=skills):
        if isinstance(out, Failed):
            return LookupFailed(str(out), out.said)
        return out
    if isinstance(out, (Outcome, Looked)) or not went_wrong(out):
        return out
    if out.startswith(("error: unknown tool", "error: missing argument")):
        return Malformed(out)
    if out.startswith("refused"):
        return Failed(out, "I'm not allowed to do that on this turn", among="I'm not allowed to do {n} of those on this turn")
    return Failed(out)


def _checked_dispatch(
    name: str,
    args: dict[str, Any],
    ctx: ToolContext,
    *,
    decision: TurnDecision,
    still_valid: Callable[[], bool],
    retry_on_miss: bool = True,
    anybody: bool = False,
) -> str:
    """Check ``TurnAccess`` (and mid-turn revocation) at call time before delegating to ``HomeTool``, programs, or ``dispatch``."""
    mcp: TurnMcp | None = getattr(ctx.assistant, "mcp", None)
    ctx.outside.said = str(getattr(ctx.assistant, "said", "") or "") or ctx.outside.said  # what goes on after its turn has no words of its own
    if (closed := _outside_refusal(name, args, ctx.outside, getattr(ctx.assistant, "skills", None))) is not None:
        return closed
    if mcp is not None and (spec := mcp.spec(name)) is not None:
        if (refusal := mcp_refusal(*spec, decision=decision, place=mcp.place)) is not None:
            return refusal
        if not still_valid():
            return "refused: speaker identity was withdrawn"
        return mcp.run(name, args, person=decision.person or "")
    if mcp is not None and _closed_by_data(name, mcp):
        return mcp.closed()
    if name == "questions_game":
        if not decision.allows(cap_for_tool(name)):
            return f"refused: {name} is not permitted for this turn"
        if decision.private_turn or decision.guest or not still_valid():
            return "refused: game requires a verified player on a normal turn"
        game = getattr(ctx.assistant, "questions", None)
        return game.run(args) if game is not None else "refused: no verified game room"
    if name == "set_listening_mode":
        listening: ListeningRequest | None = getattr(ctx.assistant, "listening", None)
        if listening is None or not may_set_listening(decision):
            return Failed("refused: only an identified adult can change the listening mode",
                          "only an adult I recognize can change the listening mode")
        if not still_valid():
            return "refused: speaker identity was withdrawn"
        return listening.run(args)
    if (name in HOME_CONTROL_TOOLS and not has_home_control(ctx.assistant)) or (name == FORECAST_TOOL and not has_forecast(ctx.assistant)):
        return REFUSED_NO_HOME
    if name == MEDIA_TOOL:
        at_hand = anybody and args.get("action") in ("stop", "pause")
        if not decision.allows(cap_for_tool(name)) and not at_hand:
            return f"refused: {name} is not permitted for this turn"
        if decision.private_turn and not at_hand:
            return Failed("refused: speaker media is not available on a private or off-the-record turn",
                          "I can't use the speakers on a private or off-the-record turn")
        if not still_valid():
            return "refused: speaker identity was withdrawn"
        media: MediaTool | None = getattr(ctx.assistant, "media", None)
        if media is None:
            return f"error: unknown tool {name!r}"
        out = media.run(args, room_hint=getattr(ctx.assistant, "room", None),
                        may_play_audiobooks=decision.profile == ProfileName.ADULT and not decision.guest,
                        may_send_out=not decision.holds_private and decision.allows(Cap.WEB_EGRESS),
                        said=str(getattr(ctx.assistant, "said", "") or ""),
                        about_books=getattr(ctx.assistant, "about_books", False),
                        followup_rooms=getattr(ctx.assistant, "followup_rooms", ()),
                        last_room=getattr(ctx.assistant, "last_speaker_room", None),
                        on_room=lambda r: setattr(ctx.assistant, "speaker_room", r),
                        room_blocked=getattr(ctx.assistant, "room_blocked", None),
                        caller=getattr(ctx.assistant, "caller", None),
                        may_hear_owner=bool(getattr(ctx.assistant, "may_hear_owner", False)),
                        on_owner=lambda: setattr(ctx.assistant, "core_private_reply", True))
        if isinstance(out, BookOffer):
            ctx.assistant.offered_books = True
        return out
    if name == RECIPE_TOOL:
        if not decision.allows(cap_for_tool(name)):
            return f"refused: {name} is not permitted for this turn"
        if decision.child:
            return "refused: recipes are not available on a child turn (the dish name leaves the house)"
        if decision.holds_private:
            return REFUSED_PRIVATE_NETWORK
        if not still_valid():
            return "refused: speaker identity was withdrawn"
        recipes: RecipeTool | None = getattr(ctx.assistant, "recipes", None)
        if recipes is None:
            return f"error: unknown tool {name!r}"
        return run_in_turn(recipes.run, args, ctx.opener, ctx.outside, limit=RESULT_MAX_CHARS)
    if name == HOME_TOOL:
        cap = cap_for_tool(name)
        if not decision.allows(cap):
            return f"refused: {name} is not permitted for this turn"
        if cap != Cap.LOCAL_ANSWER and not still_valid():
            return "refused: speaker identity was withdrawn"
        home: HomeTool | None = getattr(ctx.assistant, "home", None)
        if home is None:
            return f"error: unknown tool {name!r}"
        # Only rights go to both the description and the run; the retry switch is not one, so pass it only when off.
        retry: dict[str, Any] = {} if retry_on_miss else {"retry_on_miss": False}
        return home.run(
            args,
            allow_locks=decision.allows(Cap.LOCKS),
            allow_people=not (decision.guest or decision.child),
            **retry,
        )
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
        # Model output: the guard stays for a caller that did not parse it into a dict.
        code = args.get("code") if isinstance(args, dict) else None  # pyright: ignore[reportUnnecessaryIsInstance] - untrusted input
        no_code = not isinstance(code, str) or not code.strip()
        if isinstance(args, dict) and args.get("stop") is True:  # pyright: ignore[reportUnnecessaryIsInstance] - untrusted input
            stopped = prog.stop()
            if no_code:
                return stopped
        if no_code:
            return "error: missing argument(s) ['code']"
        own = ctx.outside.copy()
        out = prog.run(code, ctx=replace(ctx, outside=own), decision=decision, still_valid=still_valid)
        if isinstance(out, Changed):  # it goes on, and nothing that it read is here
            return out
        ctx.outside.add(own)
        return mark_printed(out) if own.sources else out
    if name not in BY_NAME:
        skills: SkillRegistry | None = getattr(ctx.assistant, "skills", None)
        if skills is not None and name not in TOOL_CAP and (skill := skills.get(name)) is not None and is_chat_tool(skill):
            result = dispatch_skill(skill, args, ctx, decision=decision, still_valid=still_valid)
            if result.private and result.status is not SkillStatus.REFUSED:  # a refusal holds nothing of the list
                ctx.assistant.core_private_reply = True
            spoken = safe_speak(skill, result)
            if result.private and result.status is SkillStatus.OK and (heard := getattr(ctx.assistant, "private_said", None)) is not None:
                heard.append(spoken)  # the words for a person, whoever asked for them
            return skill_result_outcome(skill, result, spoken)
        return f"error: unknown tool {name!r}"
    cap = cap_for_tool(name)
    if not decision.allows(cap):
        return f"refused: {name} is not permitted for this turn"
    if cap != Cap.LOCAL_ANSWER and not still_valid():
        return "refused: speaker identity was withdrawn"
    if cap == Cap.WEB_EGRESS and decision.holds_private:
        return REFUSED_PRIVATE_NETWORK
    if _private_blocked(name, decision):
        return REFUSED_PRIVATE_TIMER
    if name == "forget":
        forgetting: ForgetRequest | None = getattr(ctx.assistant, "forgetting", None)
        if forgetting is None:  # a program that goes on after its turn: nobody is there to say yes
            return Failed("refused: forgetting needs the person's yes, so it is only possible in a conversation", "I have to ask you before I forget anything")
        if mcp is not None and mcp.has_line:
            return Failed("refused: the person can only be asked about one change at a time", "I can only ask you about one change at a time")
        return forgetting.run(args, ctx)
    if name == "set_timer" and decision.holds_private and args.get("label"):
        # The model may have taken the label from private context, and a timer is announced to the whole room or a phone.
        out = dispatch(name, {**args, "label": ""}, ctx)
        return Changed(out + UNNAMED_TIMER, out.said) if isinstance(out, Changed) else out
    if (checked := ctx.outside.checked(name, args)) is None:
        return NOT_AN_ADDRESS
    out = ctx.outside.noted(name, checked, dispatch(name, checked, ctx))
    if name == "ha_state" and went_wrong(out) and getattr(ctx.assistant, "home", None) is not None:
        # The model knows devices by name and makes the entity id up: ask the home tool, which screens it like any request.
        words = re.sub(r"[._]", " ", str(args.get("entity_id")))
        read = _checked_dispatch(HOME_TOOL, {"request": f"state of {words}"}, ctx, decision=decision, still_valid=still_valid)
        return read if isinstance(read, Looked) else out
    return out


def may_use_hosted(*, decision: TurnDecision, prefer_hosted: bool) -> bool:
    """True only when hosted is preferred and the decision allows a hosted model (nothing private, not guest, cap)."""
    from household.decisions import takes_hosted

    return takes_hosted(prefer_hosted=prefer_hosted, allowed=decision.hosted_allowed)


@dataclass(frozen=True)
class TurnModels:
    """Pure seam decision for which model slot may run and whether private memories may load."""

    use_hosted: bool
    private_model_available: bool
    viewer_local: bool
    prompt_is_hosted: bool
    private_warning: str


PRIVATE_WARNING_KEPT = (
    "Note: this private turn is kept for you locally, but it is not truly private "
    "because it goes to a model that is not marked private, and private memories were withheld. "
)
PRIVATE_WARNING_NOT_KEPT = (
    "Note: nothing is kept locally for this turn, but it is not truly private "
    "because it goes to a model that is not marked private, and private memories were withheld. "
)
PRIVATE_WARNINGS: tuple[str, ...] = (PRIVATE_WARNING_KEPT, PRIVATE_WARNING_NOT_KEPT)


def select_turn_models(
    *,
    decision: TurnDecision,
    prefer_hosted: bool,
    has_local: bool,
    local_is_private: bool,
    unsure_whose: bool = False,
    zone_can_store: bool = True,
) -> TurnModels:
    """Single source of truth for local-vs-hosted routing and private memory visibility."""
    from household.decisions import ModelRouteFacts, PrivateWarningKind, decide, unwrap_decision

    facts = ModelRouteFacts(
        caps=decision.access.caps.value,
        guest=decision.guest,
        private_turn=decision.private_turn,
        holds_private=decision.context_private or decision.set_home,  # only what stays home keeps the hosted model away
        no_store=decision.no_store,
        own_private_reader=decision.own_private_reader,
        prefer_hosted=prefer_hosted,
        has_local=has_local,
        local_is_private=local_is_private,
        unsure_whose=unsure_whose,
        zone_can_store=zone_can_store,
    )
    outcome = unwrap_decision(
        decision.dispatcher.decide("model_route", facts) if decision.dispatcher is not None else decide("model_route", facts)
    )
    warning_kind = PrivateWarningKind(outcome.private_warning_kind)
    match warning_kind:
        case PrivateWarningKind.NONE:
            private_warning = ""
        case PrivateWarningKind.KEPT:
            private_warning = PRIVATE_WARNING_KEPT
        case PrivateWarningKind.NOT_KEPT:
            private_warning = PRIVATE_WARNING_NOT_KEPT
        case _:
            assert_never(warning_kind)
    return TurnModels(
        use_hosted=outcome.use_hosted,
        private_model_available=outcome.private_model_available,
        viewer_local=outcome.viewer_local,
        prompt_is_hosted=outcome.prompt_is_hosted,
        private_warning=private_warning,
    )


def carried_confirm_assumed(decision: TurnDecision, voice: m.SpeakerVoice | None) -> bool:
    """True when a turn's voice must not answer yes to an open confirmation under ``carried_yes`` policy."""
    from household.decisions import CarriedYesFacts, decide, unwrap_decision

    if not m.voice_is_assumed(voice) or voice is None:
        return False
    facts = CarriedYesFacts(how=voice.how, alike=voice.alike is True, kind="confirm")
    res = decision.dispatcher.decide("carried_yes", facts) if decision.dispatcher is not None else decide("carried_yes", facts)
    return not unwrap_decision(res).allow
