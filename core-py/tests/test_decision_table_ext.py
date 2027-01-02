"""Extended decision-table tests pinning branches outside ``test_decision_table.py``.

Calls ONLY the real production functions -- no copied policy logic:
- ``household.policy.decide_turn`` and ``TurnDecision`` properties / ``with_own_memory``
- ``household.authority.select_turn_models``, ``may_use_hosted``, ``dispatch_tool``, ``offered_tools``,
  ``mcp_refusal``, ``skill_refusal``, ``dispatch_skill``, ``skill_result_outcome``, ``TOOL_CAP``
- ``household.mcp_tools.TurnMcp`` (with an in-memory stub hub, no subprocesses or network)
- ``household.timers.timer_scope``

Regenerating the checked-in expected file after an intentional behaviour change::

    uv run python core-py/tests/test_decision_table_ext.py --write

Then inspect ``git diff --no-ext-diff core-py/tests/decision_table_ext.expected.json``.

Sub-tables (6,530 total combinations, kept compact by factoring unrelated dimensions):
- ``turn_access`` (1,152): gateway ``IDENTIFIED`` / ``DEMOTED`` / ``NONE`` and non-gateway ``user="person_a"`` / ``None``,
  ``limit`` (``None``, ``"teen"``, ``"restricted"``, ``"other"``), unknown ceiling strings (``"bogus"``, ``""``),
  ``guest_hint``, ``mode``; records ``lowered``, ``lowered_adult``, ``with_own_memory().own_memory``, ``caps``, etc.
- ``model_route`` (1,536): ``has_local`` False/True, ``local_is_private``, ``prefer_hosted``, ``context_private``
  (via ``dataclasses.replace`` as in ``brain.py``), ``mode``, profile cases, ``zone_can_store``, ``unsure_whose``.
- ``tool_dispatch`` (1,280): ``dispatch_tool`` across all 19 tools in ``TOOL_CAP`` plus an unknown tool, 8 profile cases,
  4 privacy states (including ``context_private``), ``still_valid`` True/False; records exact refusal/outcome strings,
  outcome class, ``Failed.said``, ``set_timer`` label stripping, ``media`` ``may_play_audiobooks`` / ``may_send_out``,
  and ``home_assistant`` ``allow_locks`` / ``allow_people``.
- ``mcp_access`` (810): ``mcp_refusal``, ``offered_tools``, and ``dispatch_tool`` with ``Who.ADULTS`` / ``Who.FAMILY`` /
  ``Who.NAMED``, ``outside`` False/True, ``changes`` False/True, ``TurnMcp.closed_by`` (``none`` / ``same`` / ``other``),
  and ``still_valid`` True/False.
- ``skill_flags`` (1,152): ``skill_refusal`` across ``egress``, ``allow_private``, ``allow_guest``, ``allow_child``,
  ``cap``, profile cases, privacy states, and ``closed_by``.
- ``skill_targets`` (600): ``skill_refusal`` with ``Skill.tool`` set to ``None``, ``weather``, ``set_timer``,
  ``web_search``, and an unknown tool name across ``allow_private``, ``egress``, profile cases, privacy, and ``closed_by``.

Still not reachable through these tables alone (or not wired in production):
- ``HouseholdBrain`` always configures ``self._local_llm`` so ``has_local=False`` is not hit through a live turn.
- ``context_private=True`` is applied dynamically in ``brain.py`` via ``replace(decision, context_private=True)``,
  not by ``decide_turn``.
- ``TurnAccess.only_lower`` (in ``onmysayso_voice.speakerid.access``) and ``restore_via_factor`` (absent in this tree).
- ``Cap.PRIVACY_OVERRIDE``, ``Cap.PURCHASES``, ``Cap.HOSTED_AUDIO`` have no gate in ``core-py/household/``.
- ``smoke``, ``debug.save_everyone``, remote memory backends (``_is_remote``), and ``brain.py``'s inline
  ``storable`` / ``may_log`` / ``turn_visibility`` gates.
- Live ``MediaTool.run`` internals (Plex/Spotify/Audiobookshelf) and ``HomeTool.run`` internals beyond the arguments
  and ``BookOffer`` handling performed by ``authority.py``.
- ``dispatch_tool`` ``ha_state`` fallback to ``home_assistant`` on real HA errors is covered only by a minimal stub
  check rather than a real ``HomeTool``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
EXPECTED_PATH = HERE / "decision_table_ext.expected.json"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from household.authority import (  # noqa: E402
    TOOL_CAP,
    dispatch_skill,
    dispatch_tool,
    may_set_listening,
    may_use_hosted,
    mcp_refusal,
    offered_tools,
    parse_profile,
    select_turn_models,
    skill_refusal,
    skill_result_outcome,
)
from household.gateway import SlotState, SlotView  # noqa: E402
from household.mcp_config import McpServerConfig, McpToolConfig, Users, Who  # noqa: E402
from household.mcp_tools import Definition, TurnMcp  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
from household.skill_spec import Skill, SkillResult, SkillStatus  # noqa: E402
from household.timers import timer_scope  # noqa: E402
from onmysayso_memory.memory import MemoryPolicy  # noqa: E402
from onmysayso_tools.media import BookOffer  # noqa: E402
from onmysayso_tools.outcome import Failed  # noqa: E402
from onmysayso_tools.tools import BY_NAME, ToolContext  # noqa: E402
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap  # noqa: E402

PERSON_A = "person_a"
PERSON_B = "person_b"
ACCOUNT_A = "@a:example.test"
TIMER_LABEL = "secret-label"
UNKNOWN_TOOL = "no_such_tool"


# ---------------------------------------------------------------------------------------------------- stubs


class _NoopMemoryBackend:
    name = "stub"

    def can_store(self, _event: Any) -> bool:
        return True

    def append(self, _event: Any) -> int:
        return 1

    def recent(self, _session_id: str, _n: int, _viewer: Any) -> list[Any]:
        return []

    def search(
        self, _query: str, _viewer: Any, scope: str = "person", _limit: int = 5, _session_id: str | None = None
    ) -> list[Any]:
        return []

    def profile(self, _viewer: Any, _max_chars: int = 1500) -> str:
        return ""

    def forget(self, _selector: dict[str, Any], _viewer: Any) -> int:
        return 0

    def health(self) -> str:
        return "ok"

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": False}


class _FakeServer:
    def __init__(self, cfg: McpServerConfig) -> None:
        self.cfg = cfg
        self.definitions = {t.offered_as: Definition(t.name, {"type": "object", "properties": {}}) for t in cfg.tools}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, tool: McpToolConfig, args: dict[str, Any], _timeout_s: float, _stopped: Any) -> tuple[str, bool]:
        self.calls.append((tool.offered_as, dict(args)))
        return "ok-data", False


class _FakeHub:
    def __init__(self, servers: tuple[McpServerConfig, ...]) -> None:
        self._servers = {s.name: _FakeServer(s) for s in servers}
        self._tools = {t.offered_as: (self._servers[s.name], t) for s in servers for t in s.tools}

    def find(self, name: str) -> tuple[_FakeServer, McpToolConfig] | None:
        return self._tools.get(name)

    def tools(self) -> list[tuple[_FakeServer, McpToolConfig]]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools)


def _make_turn_mcp(servers: tuple[McpServerConfig, ...], *, closed_by: frozenset[str] = frozenset()) -> TurnMcp:
    mcp = TurnMcp(
        _FakeHub(servers),  # type: ignore[arg-type]
        before=None,
        seconds_left=lambda: 5.0,
        stopped=lambda: False,
        busy=lambda: False,
    )
    mcp.closed_by = closed_by
    return mcp


class _StubTimers:
    def __init__(self) -> None:
        self.last_label: str | None = None

    def set(self, _seconds: int, label: str = "") -> None:
        self.last_label = label

    def remaining(self) -> list[Any]:
        return []

    def cancel_label(self, _label: str) -> int:
        return 1

    def cancel_all(self) -> int:
        return 1


class _StubHa:
    read_allowlist = frozenset({"sensor.room_temp"})

    def __init__(self) -> None:
        self.called = False

    def office_light_id(self) -> str:
        return "light.office_lamp"

    def light(self, _entity: str, _on: bool) -> dict[str, Any]:
        self.called = True
        return {"dry_run": True}

    def state(self, _entity: str) -> dict[str, Any]:
        self.called = True
        return {"state": "21", "attributes": {}}


class _StubHome:
    def __init__(self) -> None:
        self.last_rights: tuple[bool, bool] | None = None

    def schema(self, *, allow_locks: bool, allow_people: bool) -> dict[str, Any]:
        self.last_rights = (allow_locks, allow_people)
        return {}

    def target_screening_names(self, *, allow_locks: bool, allow_people: bool) -> list[tuple[str, str]]:
        return []

    def run(self, _args: dict[str, Any], *, allow_locks: bool, allow_people: bool, **_kw: Any) -> str:
        self.last_rights = (allow_locks, allow_people)
        return "ok-home"


class _StubMedia:
    def __init__(self, *, return_book_offer: bool = False) -> None:
        self.last_flags: tuple[bool, bool] | None = None
        self._return_book_offer = return_book_offer

    def schema(self) -> dict[str, Any]:
        return {}

    def run(
        self,
        _args: Mapping[str, Any],
        *,
        room_hint: str | None = None,
        may_play_audiobooks: bool = False,
        may_send_out: bool = False,
        said: str = "",
        about_books: bool = False,
        followup_rooms: tuple[str, ...] = (),
        last_room: str | None = None,
        on_room: Any = None,
        room_blocked: set[str] | None = None,
        caller: Any = None,
        may_hear_owner: bool = False,
        on_owner: Callable[[], None] | None = None,
    ) -> str:
        self.last_flags = (may_play_audiobooks, may_send_out)
        if self._return_book_offer and on_owner is not None:
            on_owner()
        return BookOffer("book-list") if self._return_book_offer else "ok-media"


class _StubRunner:
    def __init__(self, result: str) -> None:
        self._result = result
        self.called = False

    def schema(self) -> dict[str, Any]:
        return {}

    def run(self, *_args: Any, **_kw: Any) -> str:
        self.called = True
        return self._result

    def stop(self) -> str:
        self.called = True
        return "ok-stopped"


class _StubOpener:
    def __init__(self) -> None:
        self.called = False

    def __call__(self, *_args: Any, **_kw: Any) -> Any:
        self.called = True
        raise RuntimeError("stub-opener")


def _stub_dial(_ip: str, _port: int, _timeout: float) -> Any:
    raise RuntimeError("stub-dial")


def _make_stub_ctx(
    memory: MemoryPolicy,
    *,
    mcp: TurnMcp | None = None,
    return_book_offer: bool = False,
    with_forgetting: bool = True,
) -> tuple[ToolContext, dict[str, Any]]:
    timers = _StubTimers()
    ha = _StubHa()
    home = _StubHome()
    media = _StubMedia(return_book_offer=return_book_offer)
    recipes = _StubRunner("ok-recipe")
    programs = _StubRunner("ok-program")
    questions = _StubRunner("ok-game")
    listening = _StubRunner("ok-listening")
    forgetting = _StubRunner("ok-forget") if with_forgetting else None
    opener = _StubOpener()
    assistant_cls = type("StubAssistant", (), {})
    assistant = assistant_cls()
    assistant.timers = timers
    assistant.c = type("StubConfig", (), {"ha": ha})()
    assistant._weather = lambda: "ok-weather"
    assistant.home = home
    assistant.media = media
    assistant.recipes = recipes
    assistant.programs = programs
    assistant.questions = questions
    assistant.listening = listening
    assistant.forgetting = forgetting
    assistant.mcp = mcp
    assistant.skills = None
    assistant.room = "office"
    assistant.said = "https://example.test/page"  # the one address that is opened here
    assistant.about_books = False
    assistant.offered_books = False
    ctx = ToolContext(
        assistant=assistant,
        memory=memory,
        user=PERSON_A,
        session="s1",
        opener=opener,
        resolve=lambda _h, _p: ["93.184.216.34"],
        dial=_stub_dial,
    )
    handles = {
        "timers": timers,
        "ha": ha,
        "home": home,
        "media": media,
        "recipes": recipes,
        "programs": programs,
        "questions": questions,
        "listening": listening,
        "forgetting": forgetting,
        "opener": opener,
        "assistant": assistant,
    }
    return ctx, handles


# ---------------------------------------------------------------------------------------------------- decision builders


def _build_privacy_decision(base: TurnDecision, privacy: str) -> TurnDecision:
    match privacy:
        case "normal":
            return replace(base, mode="normal", context_private=False)
        case "context_private":
            return replace(base, mode="normal", context_private=True)
        case "private":
            return replace(base, mode="private", context_private=False)
        case "off_the_record":
            return replace(base, mode="off_the_record", context_private=False)
        case _:
            raise ValueError(f"unknown privacy case {privacy!r}")


def _build_profile_case(case: str, *, mode: str = "normal") -> TurnDecision:
    match case:
        case "adult":
            return decide_turn(ceiling="adult", user=PERSON_A, mode=mode, guest_hint=False)
        case "adult_person_b":
            return decide_turn(ceiling="adult", user=PERSON_B, mode=mode, guest_hint=False)
        case "adult_gw_no_hh":
            slot = SlotView(
                account=ACCOUNT_A,
                state=SlotState.IDENTIFIED,
                person=PERSON_A,
                ceiling="adult",
                caps=PROFILES["adult"] & ~HIGH_HARM,
            )
            return decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=False, speaker=slot)
        case "teen":
            return decide_turn(ceiling="teen", user=PERSON_A, mode=mode, guest_hint=False)
        case "teen_lowered":
            slot = SlotView(
                account=ACCOUNT_A,
                state=SlotState.IDENTIFIED,
                person=PERSON_A,
                ceiling="adult",
                caps=PROFILES["adult"],
            )
            return decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=False, speaker=slot, limit="teen")
        case "child":
            return decide_turn(ceiling="child", user=PERSON_A, mode=mode, guest_hint=False)
        case "child_own_mem":
            return decide_turn(ceiling="child", user=PERSON_A, mode=mode, guest_hint=False).with_own_memory()
        case "guest":
            return decide_turn(ceiling="guest", user=None, mode=mode, guest_hint=False)
        case "unknown":
            return decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=False)
        case "restricted_gw":
            slot = SlotView(
                account=ACCOUNT_A,
                state=SlotState.IDENTIFIED,
                person=PERSON_A,
                ceiling="adult",
                caps=PROFILES["adult"],
            )
            return decide_turn(
                ceiling="unknown", user=None, mode=mode, guest_hint=False, speaker=slot, limit="restricted"
            )
        case _:
            raise ValueError(f"unknown profile case {case!r}")


def _caps_list(decision: TurnDecision) -> list[str]:
    return [c.name for c in Cap if c in decision.access.caps and c.name is not None]


# ---------------------------------------------------------------------------------------------------- sub-table specs

TURN_ACCESS_AXES: dict[str, tuple[Any, ...]] = {
    "speaker": ("device_named", "device_none", "gw_id_all", "gw_id_no_hh", "gw_demoted", "gw_none"),
    "ceiling": ("adult", "teen", "household", "guest", "child", "unknown", "bogus", ""),
    "limit": (None, "teen", "restricted", "other"),
    "guest_hint": (False, True),
    "mode": ("normal", "private", "off_the_record"),
}

MODEL_ROUTE_AXES: dict[str, tuple[Any, ...]] = {
    "has_local": (False, True),
    "local_is_private": (False, True),
    "prefer_hosted": (False, True),
    "context_private": (False, True),
    "mode": ("normal", "private", "off_the_record"),
    "profile": ("adult", "adult_gw_no_hh", "teen", "teen_lowered", "child", "child_own_mem", "guest", "restricted_gw"),
    "zone_can_store": (False, True),
    "unsure_whose": (False, True),
}

TOOL_NAMES: tuple[str, ...] = (*sorted(TOOL_CAP), UNKNOWN_TOOL)
TOOL_ARGS: dict[str, dict[str, Any]] = {
    "set_timer": {"seconds": 60, "label": TIMER_LABEL},
    "query_timer": {},
    "list_timers": {},
    "cancel_timer": {"label": "x"},
    "office_light": {"on": True},
    "ha_state": {"entity_id": "sensor.room_temp"},
    "home_assistant": {"request": "turn on office light"},
    "media": {"action": "play", "kind": "music", "query": "jazz"},
    "recipe": {"query": "pasta"},
    "run_program": {"code": "x = 1"},
    "weather": {},
    "web_search": {"query": "tea"},
    "fetch_url": {"url": "https://example.test/page"},
    "remember": {"fact": "note"},
    "memory_search": {"query": "note"},
    "forget": {"what": "note"},
    "get_time": {},
    "questions_game": {"action": "status"},
    "set_listening_mode": {"mode": "normal"},
    UNKNOWN_TOOL: {},
}

TOOL_DISPATCH_AXES: dict[str, tuple[Any, ...]] = {
    "profile": ("adult", "adult_gw_no_hh", "teen", "teen_lowered", "guest", "child", "child_own_mem", "unknown"),
    "privacy": ("normal", "context_private", "private", "off_the_record"),
    "still_valid": (True, False),
    "tool": TOOL_NAMES,
}

MCP_SERVERS: tuple[McpServerConfig, ...] = (
    McpServerConfig(
        name="srv_in",
        outside=False,
        tools=(
            McpToolConfig(name="read_a", offered_as="in_adults_r", users=Users(Who.ADULTS), changes=False),
            McpToolConfig(name="act_f", offered_as="in_family_w", users=Users(Who.FAMILY), changes=True),
            McpToolConfig(
                name="read_n", offered_as="in_named_r", users=Users(Who.NAMED, frozenset({PERSON_A})), changes=False
            ),
        ),
    ),
    McpServerConfig(
        name="srv_out",
        outside=True,
        tools=(
            McpToolConfig(
                name="read_n", offered_as="out_named_r", users=Users(Who.NAMED, frozenset({PERSON_A})), changes=False
            ),
            McpToolConfig(
                name="act_n", offered_as="out_named_w", users=Users(Who.NAMED, frozenset({PERSON_A})), changes=True
            ),
        ),
    ),
)
MCP_BY_NAME: dict[str, tuple[McpServerConfig, McpToolConfig]] = {
    t.offered_as: (s, t) for s in MCP_SERVERS for t in s.tools
}

MCP_ACCESS_AXES: dict[str, tuple[Any, ...]] = {
    "profile": (
        "adult",
        "adult_person_b",
        "teen",
        "teen_lowered",
        "child",
        "child_own_mem",
        "guest",
        "unknown",
        "restricted_gw",
    ),
    "privacy": ("normal", "context_private", "private"),
    "closed_by": ("none", "same", "other"),
    "still_valid": (True, False),
    "tool": tuple(MCP_BY_NAME),
}

SKILL_FLAGS_AXES: dict[str, tuple[Any, ...]] = {
    "egress": (False, True),
    "allow_private": (False, True),
    "allow_guest": (False, True),
    "allow_child": (False, True),
    "cap": ("LOCAL_ANSWER", "DEVICE_CONTROL", "LOCKS"),
    "profile": ("adult", "teen", "child", "guest"),
    "privacy": ("normal", "context_private", "private"),
    "closed_by": (False, True),
}

SKILL_TARGETS_AXES: dict[str, tuple[Any, ...]] = {
    "target": ("none", "weather", "set_timer", "web_search", "unknown_tool"),
    "allow_private": (False, True),
    "egress": (False, True),
    "profile": ("adult", "adult_gw_no_hh", "teen", "child", "guest"),
    "privacy": ("normal", "context_private", "private"),
    "closed_by": (False, True),
}


def _make_skill(
    *,
    name: str,
    cap: Cap,
    egress: bool,
    allow_private: bool,
    allow_guest: bool,
    allow_child: bool,
    tool: str | None = None,
) -> Skill:
    return Skill(
        name=name,
        description="test skill",
        examples=("run test skill",),
        read_args=lambda _s: None,
        run=(lambda _a, _c: SkillResult(SkillStatus.OK)) if tool is None else None,
        speak=lambda r: r.reason or r.status.value,
        cap=cap,
        egress=egress,
        allow_private=allow_private,
        allow_guest=allow_guest,
        allow_child=allow_child,
        tool=tool,
    )


# ---------------------------------------------------------------------------------------------------- evaluators


def _eval_turn_access() -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(TURN_ACCESS_AXES)
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for combo in itertools.product(*(TURN_ACCESS_AXES[k] for k in names)):
        speaker_kind, ceiling, limit, guest_hint, mode = combo
        if speaker_kind == "device_named":
            d = decide_turn(ceiling=ceiling, user=PERSON_A, mode=mode, guest_hint=guest_hint, limit=limit)
        elif speaker_kind == "device_none":
            d = decide_turn(ceiling=ceiling, user=None, mode=mode, guest_hint=guest_hint, limit=limit)
        elif speaker_kind == "gw_id_all":
            slot = SlotView(
                account=ACCOUNT_A, state=SlotState.IDENTIFIED, person=PERSON_A, ceiling=ceiling, caps=PROFILES["adult"]
            )
            d = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest_hint, speaker=slot, limit=limit)
        elif speaker_kind == "gw_id_no_hh":
            slot = SlotView(
                account=ACCOUNT_A,
                state=SlotState.IDENTIFIED,
                person=PERSON_A,
                ceiling=ceiling,
                caps=PROFILES["adult"] & ~HIGH_HARM,
            )
            d = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest_hint, speaker=slot, limit=limit)
        elif speaker_kind == "gw_demoted":
            slot = SlotView(
                account=ACCOUNT_A, state=SlotState.DEMOTED, person=PERSON_A, ceiling=ceiling, caps=PROFILES["adult"]
            )
            d = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest_hint, speaker=slot, limit=limit)
        elif speaker_kind == "gw_none":
            slot = SlotView(account=ACCOUNT_A, state=SlotState.NONE, person=None, ceiling=ceiling, caps=Cap.NONE)
            d = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest_hint, speaker=slot, limit=limit)
        else:
            raise AssertionError(speaker_kind)

        owner, quiet = timer_scope(decision=d)
        with_own = d.with_own_memory()
        out[combo] = {
            "profile": d.access.profile,
            "device_profile": d.access.device_profile.value,
            "basis": d.access.basis,
            "reason": d.access.reason,
            "person": d.person,
            "guest": d.guest,
            "child": d.child,
            "lowered": d.lowered,
            "lowered_adult": d.lowered_adult,
            "own_private_reader": d.own_private_reader,
            "keeps_to_self": d.keeps_to_self,
            "private_turn": d.private_turn,
            "holds_private": d.holds_private,
            "no_store": d.no_store,
            "hosted_allowed": d.hosted_allowed,
            "logs_text": d.logs_text,
            "timer_owner": owner,
            "timer_quiet": quiet,
            "with_own_mem": with_own.own_memory,
            "caps": _caps_list(d),
        }
    return out


def _eval_model_route() -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(MODEL_ROUTE_AXES)
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for combo in itertools.product(*(MODEL_ROUTE_AXES[k] for k in names)):
        has_local, local_is_private, prefer_hosted, context_private, mode, profile, zone_can_store, unsure_whose = combo
        d = replace(_build_profile_case(profile, mode=mode), context_private=context_private)
        models = select_turn_models(
            decision=d,
            prefer_hosted=prefer_hosted,
            has_local=has_local,
            local_is_private=local_is_private,
            unsure_whose=unsure_whose,
            zone_can_store=zone_can_store,
        )
        assert models.use_hosted == may_use_hosted(decision=d, prefer_hosted=prefer_hosted)
        out[combo] = {
            "hosted_allowed": d.hosted_allowed,
            "holds_private": d.holds_private,
            "logs_text": d.logs_text,
            "use_hosted": models.use_hosted,
            "private_model_available": models.private_model_available,
            "viewer_local": models.viewer_local,
            "prompt_is_hosted": models.prompt_is_hosted,
            "private_warning": models.private_warning,
        }
    return out


_CLOCK = re.compile(r"It is \w+ \w+ \d{1,2} \d{4}, \d{1,2}:\d\d [AP]M \([A-Z]+\)\.")


def _eval_tool_dispatch() -> dict[tuple[Any, ...], dict[str, Any]]:
    assert set(BY_NAME) <= set(TOOL_CAP), f"BY_NAME missing from TOOL_CAP: {set(BY_NAME) - set(TOOL_CAP)}"
    names = tuple(TOOL_DISPATCH_AXES)
    policy = MemoryPolicy(_NoopMemoryBackend())
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        for combo in itertools.product(*(TOOL_DISPATCH_AXES[k] for k in names)):
            profile, privacy, still_valid, tool = combo
            d = _build_privacy_decision(_build_profile_case(profile), privacy)
            ctx, handles = _make_stub_ctx(policy)
            res = dispatch_tool(tool, dict(TOOL_ARGS[tool]), ctx, decision=d, still_valid=lambda v=still_valid: v)
            row: dict[str, Any] = {
                "type": type(res).__name__,
                "result": _CLOCK.sub("<the time now>", str(res)),  # a table must not hold the clock
                "said": res.said if isinstance(res, Failed) else None,
            }
            if tool == "set_timer":
                row["timer_label"] = handles["timers"].last_label
            elif tool == "media":
                row["media_flags"] = (
                    list(handles["media"].last_flags) if handles["media"].last_flags is not None else None
                )
            elif tool == "home_assistant":
                row["home_rights"] = (
                    list(handles["home"].last_rights) if handles["home"].last_rights is not None else None
                )
            elif tool == "set_listening_mode":
                row["may_listen"] = may_set_listening(d)
            out[combo] = row
    finally:
        policy.flush()
        policy.close()
        policy._worker.join(timeout=2.0)
    return out


def _eval_mcp_access() -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(MCP_ACCESS_AXES)
    policy = MemoryPolicy(_NoopMemoryBackend())
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        for combo in itertools.product(*(MCP_ACCESS_AXES[k] for k in names)):
            profile, privacy, closed_mode, still_valid, tool_name = combo
            d = _build_privacy_decision(_build_profile_case(profile), privacy)
            server, tool = MCP_BY_NAME[tool_name]
            if closed_mode == "none":
                closed_by: frozenset[str] = frozenset()
            elif closed_mode == "same":
                closed_by = frozenset({server.name})
            else:
                closed_by = frozenset({"srv_other"})
            mcp = _make_turn_mcp(MCP_SERVERS, closed_by=closed_by)
            ctx, _ = _make_stub_ctx(policy, mcp=mcp)
            refusal = mcp_refusal(server, tool, decision=d)
            offered = tool_name in {o.name for o in offered_tools(decision=d, mcp=mcp)}
            res = dispatch_tool(tool_name, {}, ctx, decision=d, still_valid=lambda v=still_valid: v)
            out[combo] = {
                "refusal": refusal,
                "offered": offered,
                "dispatch_type": type(res).__name__,
                "dispatch": str(res),
                "dispatch_said": res.said if isinstance(res, Failed) else None,
            }
    finally:
        policy.flush()
        policy.close()
        policy._worker.join(timeout=2.0)
    return out


def _eval_skill_flags() -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(SKILL_FLAGS_AXES)
    mcp_open = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset())
    mcp_closed = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset({"srv_in"}))
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for combo in itertools.product(*(SKILL_FLAGS_AXES[k] for k in names)):
        egress, allow_private, allow_guest, allow_child, cap_name, profile, privacy, is_closed = combo
        skill = _make_skill(
            name="sk_flags",
            cap=Cap[cap_name],
            egress=egress,
            allow_private=allow_private,
            allow_guest=allow_guest,
            allow_child=allow_child,
        )
        d = _build_privacy_decision(_build_profile_case(profile), privacy)
        refusal = skill_refusal(skill, decision=d, mcp=mcp_closed if is_closed else mcp_open)
        out[combo] = {"refusal": refusal}
    return out


def _eval_skill_targets() -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(SKILL_TARGETS_AXES)
    mcp_open = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset())
    mcp_closed = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset({"srv_in"}))
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for combo in itertools.product(*(SKILL_TARGETS_AXES[k] for k in names)):
        target, allow_private, egress, profile, privacy, is_closed = combo
        skill = _make_skill(
            name="sk_target",
            cap=Cap.LOCAL_ANSWER,
            egress=egress,
            allow_private=allow_private,
            allow_guest=True,
            allow_child=True,
            tool=None if target == "none" else target,
        )
        d = _build_privacy_decision(_build_profile_case(profile), privacy)
        refusal = skill_refusal(skill, decision=d, mcp=mcp_closed if is_closed else mcp_open)
        out[combo] = {"refusal": refusal}
    return out


SUBTABLES: dict[str, tuple[dict[str, tuple[Any, ...]], Any]] = {
    "turn_access": (TURN_ACCESS_AXES, _eval_turn_access),
    "model_route": (MODEL_ROUTE_AXES, _eval_model_route),
    "tool_dispatch": (TOOL_DISPATCH_AXES, _eval_tool_dispatch),
    "mcp_access": (MCP_ACCESS_AXES, _eval_mcp_access),
    "skill_flags": (SKILL_FLAGS_AXES, _eval_skill_flags),
    "skill_targets": (SKILL_TARGETS_AXES, _eval_skill_targets),
}


# ---------------------------------------------------------------------------------------------------- compact cube codec


def _format_val(val: Any) -> str:
    if isinstance(val, bool):
        return "T" if val else "F"
    if val is None:
        return "null"
    if val == "":
        return "''"
    return str(val)


def _parse_val(values: tuple[Any, ...], token: str) -> Any:
    for v in values:
        if _format_val(v) == token:
            return v
    raise ValueError(f"invalid token {token!r}; expected one of {[_format_val(v) for v in values]}")


def _sort_key(axes: dict[str, tuple[Any, ...]], names: tuple[str, ...], combo: tuple[Any, ...]) -> tuple[int, ...]:
    return tuple(axes[axis].index(val) for axis, val in zip(names, combo, strict=True))


def _merge_cubes(
    axes: dict[str, tuple[Any, ...]], names: tuple[str, ...], rows: Iterable[tuple[Any, ...]]
) -> list[tuple[frozenset[Any], ...]]:
    cubes: list[tuple[frozenset[Any], ...]] = [
        tuple(frozenset([v]) for v in r) for r in sorted(rows, key=lambda c: _sort_key(axes, names, c))
    ]
    changed = True
    while changed:
        changed = False
        new_cubes: list[tuple[frozenset[Any], ...]] = []
        used = [False] * len(cubes)
        for i, ci in enumerate(cubes):
            if used[i]:
                continue
            cur = ci
            for j in range(i + 1, len(cubes)):
                if used[j]:
                    continue
                cj = cubes[j]
                diffs = [k for k in range(len(cur)) if cur[k] != cj[k]]
                if len(diffs) == 1:
                    k = diffs[0]
                    merged = list(cur)
                    merged[k] = cur[k] | cj[k]
                    cur = tuple(merged)
                    used[j] = True
                    changed = True
            new_cubes.append(cur)
        cubes = new_cubes
    return cubes


def _format_cube(axes: dict[str, tuple[Any, ...]], names: tuple[str, ...], cube: tuple[frozenset[Any], ...]) -> str:
    parts: list[str] = []
    for axis, values in zip(names, cube, strict=True):
        domain = frozenset(axes[axis])
        if values == domain:
            parts.append(f"{axis}=*")
        elif len(values) == 1:
            (only,) = values
            parts.append(f"{axis}={_format_val(only)}")
        else:
            ordered = [v for v in axes[axis] if v in values]
            parts.append(f"{axis}={{{','.join(_format_val(v) for v in ordered)}}}")
    return " ".join(parts)


def _expand_cube(axes: dict[str, tuple[Any, ...]], names: tuple[str, ...], expr: str) -> list[tuple[Any, ...]]:
    tokens = expr.split()
    if len(tokens) != len(names):
        raise ValueError(f"expected {len(names)} tokens in cube {expr!r}, got {len(tokens)}")
    per_axis: dict[str, tuple[Any, ...]] = {}
    for tok in tokens:
        axis, sep, raw = tok.partition("=")
        if not sep or axis not in axes:
            raise ValueError(f"bad cube token {tok!r} in {expr!r}")
        if axis in per_axis:
            raise ValueError(f"duplicate axis {axis!r} in {expr!r}")
        if raw == "*":
            per_axis[axis] = axes[axis]
        elif raw.startswith("{") and raw.endswith("}"):
            per_axis[axis] = tuple(_parse_val(axes[axis], v) for v in raw[1:-1].split(","))
        else:
            per_axis[axis] = (_parse_val(axes[axis], raw),)
    return list(itertools.product(*(per_axis[axis] for axis in names)))


def _build_subtable(
    axes: dict[str, tuple[Any, ...]], actual: Mapping[tuple[Any, ...], dict[str, Any]]
) -> dict[str, Any]:
    names = tuple(axes)
    grouped: dict[str, tuple[dict[str, Any], list[tuple[Any, ...]]]] = {}
    for combo, decision in actual.items():
        key = json.dumps(decision, sort_keys=True, separators=(",", ":"))
        if key not in grouped:
            grouped[key] = (decision, [])
        grouped[key][1].append(combo)
    rows: list[dict[str, Any]] = []
    for idx, (_key, (decision, combos)) in enumerate(sorted(grouped.items()), start=1):
        cubes = [_format_cube(axes, names, c) for c in _merge_cubes(axes, names, combos)]
        rows.append({"id": idx, "decision": decision, "inputs": sorted(cubes)})
    return {
        "axes": {k: list(v) for k, v in axes.items()},
        "combos": len(actual),
        "distinct_outcomes": len(rows),
        "rows": rows,
    }


def _build_all() -> dict[str, Any]:
    tables = {name: _build_subtable(axes, fn()) for name, (axes, fn) in SUBTABLES.items()}
    return {
        "schema": 1,
        "combos": sum(t["combos"] for t in tables.values()),
        "distinct_outcomes": sum(t["distinct_outcomes"] for t in tables.values()),
        "tables": tables,
    }


def _serialize(doc: Mapping[str, Any]) -> str:
    lines = [
        "{",
        f'  "schema": {json.dumps(doc["schema"])},',
        f'  "combos": {json.dumps(doc["combos"])},',
        f'  "distinct_outcomes": {json.dumps(doc["distinct_outcomes"])},',
        '  "tables": {',
    ]
    titems = list(doc["tables"].items())
    for ti, (tname, table) in enumerate(titems):
        tcomma = "," if ti < len(titems) - 1 else ""
        lines.append(f'    {json.dumps(tname)}: {{')
        lines.append(f'      "axes": {json.dumps(table["axes"])},')
        lines.append(f'      "combos": {json.dumps(table["combos"])},')
        lines.append(f'      "distinct_outcomes": {json.dumps(table["distinct_outcomes"])},')
        lines.append('      "rows": [')
        rows = table["rows"]
        for ri, row in enumerate(rows):
            rcomma = "," if ri < len(rows) - 1 else ""
            lines.append(f"        {json.dumps(row, separators=(',', ':'))}{rcomma}")
        lines.append("      ]")
        lines.append(f"    }}{tcomma}")
    lines.extend(["  }", "}"])
    return "\n".join(lines) + "\n"


def _load_subtable(name: str, data: Mapping[str, Any], axes: dict[str, tuple[Any, ...]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    names = tuple(axes)
    if data.get("axes") != {k: list(v) for k, v in axes.items()}:
        raise AssertionError(f"subtable {name!r} axes do not match; regenerate with --write")
    all_combos = list(itertools.product(*(axes[k] for k in names)))
    expected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in data["rows"]:
        decision = row["decision"]
        for expr in row["inputs"]:
            for combo in _expand_cube(axes, names, expr):
                if combo in expected:
                    raise AssertionError(f"duplicate combo {combo} in {name!r} row id={row['id']}")
                expected[combo] = decision
    missing = set(all_combos) - set(expected)
    extra = set(expected) - set(all_combos)
    if missing or extra:
        raise AssertionError(f"subtable {name!r} partition mismatch: {len(missing)} missing, {len(extra)} extra")
    return expected


def _format_diff(
    name: str,
    axes: dict[str, tuple[Any, ...]],
    expected: Mapping[tuple[Any, ...], dict[str, Any]],
    actual: Mapping[tuple[Any, ...], dict[str, Any]],
) -> str:
    names = tuple(axes)
    transitions: dict[str, tuple[dict[str, tuple[Any, Any]], list[tuple[Any, ...]]]] = {}
    changed = 0
    for combo in sorted(expected, key=lambda c: _sort_key(axes, names, c)):
        exp, act = expected[combo], actual[combo]
        if exp == act:
            continue
        changed += 1
        diffs = {k: (exp.get(k), act.get(k)) for k in sorted(set(exp) | set(act)) if exp.get(k) != act.get(k)}
        tkey = json.dumps(diffs, sort_keys=True, separators=(",", ":"))
        if tkey not in transitions:
            transitions[tkey] = (diffs, [])
        transitions[tkey][1].append(combo)
    lines = [f"subtable {name!r} changed for {changed}/{len(expected)} combination(s) across {len(transitions)} diff(s):"]
    for i, (_tkey, (diffs, combos)) in enumerate(sorted(transitions.items()), start=1):
        lines.append(f"  [{i}] {len(combos)} combination(s):")
        for field_name, (old, new) in diffs.items():
            lines.append(f"      {field_name}: {old!r} -> {new!r}")
        for cube in sorted(_format_cube(axes, names, c) for c in _merge_cubes(axes, names, combos)):
            lines.append(f"        {cube}")
    lines.append("If intentional, regenerate with: uv run python core-py/tests/test_decision_table_ext.py --write")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("subtable", tuple(SUBTABLES))
def test_ext_decision_table_matches_expected(subtable: str) -> None:
    doc = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    axes, fn = SUBTABLES[subtable]
    expected = _load_subtable(subtable, doc["tables"][subtable], axes)
    actual = fn()
    if actual != expected:
        raise AssertionError(_format_diff(subtable, axes, expected, actual))


def test_parse_profile_normalizes_whitespace_and_case() -> None:
    assert parse_profile("  ADULT  ").value == "adult"
    assert parse_profile("  Teen\t").value == "teen"
    assert parse_profile("not-a-profile").value == "unknown"
    assert parse_profile("").value == "unknown"


def test_closed_by_builtins_keep_only_tells_open() -> None:
    policy = MemoryPolicy(_NoopMemoryBackend())
    try:
        mcp = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset({"srv_in"}))
        d = _build_profile_case("adult")
        ctx, _ = _make_stub_ctx(policy, mcp=mcp)
        offered_names = {o.name for o in offered_tools(decision=d, mcp=mcp)}
        assert offered_names == {"get_time", "weather", "in_adults_r", "in_family_w", "in_named_r"}
        for tool in TOOL_NAMES:
            if tool == UNKNOWN_TOOL:
                continue
            res = dispatch_tool(tool, dict(TOOL_ARGS[tool]), ctx, decision=d)
            if tool in {"get_time", "weather"}:
                assert not str(res).startswith("refused:"), f"{tool} should stay open under closed_by"
            else:
                assert isinstance(res, Failed) or str(res).startswith("refused:"), f"{tool} should be closed: {res!r}"
                assert str(res).startswith("refused: this turn holds what srv_in answered"), (tool, res)
    finally:
        policy.flush()
        policy.close()
        policy._worker.join(timeout=2.0)


def test_forget_refusals_and_media_book_offer() -> None:
    policy = MemoryPolicy(_NoopMemoryBackend())
    try:
        d = _build_profile_case("adult")
        ctx_no_fg, _ = _make_stub_ctx(policy, with_forgetting=False)
        res = dispatch_tool("forget", {"what": "note"}, ctx_no_fg, decision=d)
        assert isinstance(res, Failed)
        assert str(res) == "refused: forgetting needs the person's yes, so it is only possible in a conversation"

        mcp = _make_turn_mcp(MCP_SERVERS)
        ctx_busy, _ = _make_stub_ctx(policy, mcp=mcp)
        # Simulate an already-pending confirmation line on TurnMcp.
        mcp.asked = object()  # type: ignore[assignment]
        res2 = dispatch_tool("forget", {"what": "note"}, ctx_busy, decision=d)
        assert isinstance(res2, Failed)
        assert str(res2) == "refused: the person can only be asked about one change at a time"

        ctx_book, handles = _make_stub_ctx(policy, return_book_offer=True)
        out = dispatch_tool("media", {"action": "suggest_audiobooks"}, ctx_book, decision=d)
        assert isinstance(out, BookOffer)
        assert handles["assistant"].offered_books is True
        assert handles["assistant"].core_private_reply is True  # what the tool told of the owner's books

        ctx_timer, timer_handles = _make_stub_ctx(policy)
        d_ctx_priv = _build_privacy_decision(d, "context_private")
        empty_label_out = dispatch_tool("set_timer", {"seconds": 60, "label": ""}, ctx_timer, decision=d_ctx_priv)
        assert timer_handles["timers"].last_label == ""
        assert "It has no name" not in str(empty_label_out)
    finally:
        policy.flush()
        policy.close()
        policy._worker.join(timeout=2.0)


def test_dispatch_skill_still_valid_and_weather_skill_under_closed_by() -> None:
    policy = MemoryPolicy(_NoopMemoryBackend())
    try:
        d = _build_profile_case("adult")
        mcp_closed = _make_turn_mcp(MCP_SERVERS, closed_by=frozenset({"srv_in"}))
        ctx, _ = _make_stub_ctx(policy, mcp=mcp_closed)
        weather_skill = _make_skill(
            name="weather",
            cap=Cap.LOCAL_ANSWER,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )
        assert skill_refusal(weather_skill, decision=d, mcp=mcp_closed) is None
        res = dispatch_skill(weather_skill, {}, ctx, decision=d, still_valid=lambda: False)
        assert res == SkillResult(SkillStatus.REFUSED, reason="refused: speaker identity was withdrawn")
        outcome = skill_result_outcome(weather_skill, res, weather_skill.speak(res))
        assert isinstance(outcome, Failed)
        assert str(outcome) == "refused: speaker identity was withdrawn"
    finally:
        policy.flush()
        policy.close()
        policy._worker.join(timeout=2.0)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or regenerate decision_table_ext.expected.json")
    parser.add_argument("--write", action="store_true", help=f"Overwrite {EXPECTED_PATH}")
    args = parser.parse_args()
    doc = _build_all()
    if args.write:
        EXPECTED_PATH.write_text(_serialize(doc), encoding="utf-8")
        print(f"Wrote {EXPECTED_PATH}: {doc['combos']} combinations, {doc['distinct_outcomes']} distinct outcomes.")
        for tname, table in doc["tables"].items():
            print(f"  {tname}: {table['combos']} combinations, {table['distinct_outcomes']} distinct outcomes.")
    else:
        print(f"{doc['combos']} combinations, {doc['distinct_outcomes']} distinct outcomes.")
        for tname, table in doc["tables"].items():
            print(f"  {tname}: {table['combos']} combinations, {table['distinct_outcomes']} distinct outcomes.")
        print("Pass --write to regenerate the checked-in table.")


if __name__ == "__main__":
    _main()
