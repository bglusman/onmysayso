"""What core-py really does with a turn, in the shape of the model's vectors (``spec/vectors``, see ``spec/README.md``).

Everything here is read off the production functions (``decide_turn``, ``offered_tools``, ``dispatch_tool``,
``may_use_hosted``). Only the tool bodies are stubs: nothing executes, an allowed call answers ``OK``, and the stub records what
the policy told the body it may do. Nothing in this file computes an expected value.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "tests" / "spec_vectors"))

from household.authority import TOOL_CAP, dispatch_tool, may_use_hosted, offered_tools  # noqa: E402
from household.config import AttestedAccount, GatewayConfig  # noqa: E402
from household.gateway import GatewayRegistry  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
from onmysayso_programs.types import ProgramLimits  # noqa: E402
from onmysayso_protocol import messages as m  # noqa: E402
from onmysayso_tools.tools import BY_NAME, ToolContext  # noqa: E402
from onmysayso_voice.speakerid.access import Cap  # noqa: E402

ACCT = "@a:example.org"
IN_PROCESS_GAPS = HERE.parents[1] / "spec" / "known-gaps" / "core-py-in-process.txt"


def cap_names(caps: Cap) -> list[str]:
    return [c.name for c in Cap if c in caps and c.name is not None]


def grant(g: Any) -> str | tuple[str, ...]:
    return tuple(g) if isinstance(g, list) else g


class _Body:
    """Stands in for one configured tool: ``run`` answers OK and keeps the keyword arguments the policy passed."""

    def __init__(self) -> None:
        self.told: dict[str, Any] = {}
        self.offered: dict[str, Any] = {}

    def schema(self, **kw: Any) -> dict[str, Any]:
        self.offered = kw
        return {}

    def run(self, *_args: Any, **kw: Any) -> str:
        self.told = kw
        return "OK"


# (what the refusal says, the model's name for it); the first match wins
_REFUSALS = (
    ("error: unknown tool", "unknown_tool"),
    ("refused: only an identified adult", "refused_listening"),
    ("refused: game requires", "refused_game"),
    ("is not available to guests", "refused_caps"),
    ("is not permitted for this turn", "refused_caps"),
    ("not allowed on a private turn", "refused_private"),
    ("not available on a private or off-the-record turn", "refused_private"),
    ("this conversation holds private content", "refused_private"),
    ("not available on a child", "refused_child"),
)


def _dispatch_class(out: str) -> str:
    if out.startswith("OK"):
        return "allowed"
    for text, name in _REFUSALS:
        if text in out:
            return name
    raise AssertionError(f"unclassified dispatch result {out!r}")


def device_decision(i: dict[str, Any]) -> TurnDecision:
    """The decision for a device record, as ``HouseholdAgent.reply`` asks for it."""
    d = decide_turn(ceiling=i["ceiling"], user=i["user"], mode=i["mode"], guest_hint=i["guest_hint"], limit=i["limit"])
    return dataclasses.replace(d, context_private=True) if i["context_private"] else d


def gateway_decision(i: dict[str, Any]) -> TurnDecision:
    """The decision for a gateway turn: a real registry brought into the vector's slot state, then ``decide_turn``."""
    acct = i["account"]
    cfg = GatewayConfig(attested_adult_caps=grant(i["attested_adult_caps"]))
    if acct is None:
        assert i["slot"] == "none"
        view = GatewayRegistry({}, cfg).view_for(None)
    else:
        spec = AttestedAccount(person=acct["person"], ceiling=acct["ceiling"],
                               caps=grant(acct["caps"]) if acct["caps"] is not None else None)
        reg = GatewayRegistry({ACCT: spec}, cfg)
        if i["slot"] in ("identified", "demoted"):
            reg.identify(ACCT, score=None, method="account")
        if i["slot"] == "demoted":
            for n in range(2):
                reg.begin_turn(f"t{n}", m.TurnSpeaker(ACCT, m.InlineSpeakerCheck(score=0.0, mixed=False)))
        view = reg.view_for(ACCT)
        assert view.state.value == i["slot"]
    d = decide_turn(ceiling="unknown", user=None, mode=i["mode"], guest_hint=i["guest_hint"], speaker=view, limit=i["limit"])
    return dataclasses.replace(d, context_private=True) if i["context_private"] else d


def observe(d: TurnDecision, *, prefer_hosted: bool, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every field the model's ``DecisionJson`` has, with every optional tool configured."""
    home, programs, game, listening, media, recipes, forgetting = (_Body() for _ in range(7))
    from household.skill_spec import SkillRegistry
    from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
    from onmysayso_tools.announce_skill import ANNOUNCE_SKILL
    from onmysayso_tools.list_skill import LISTS_SKILL

    skills = SkillRegistry((ANNOUNCE_SKILL, ALARM_SKILL, REMINDER_SKILL, LISTS_SKILL))
    offers = offered_tools(decision=d, home=home, programs=ProgramLimits(), questions=game,  # type: ignore[arg-type]
                           listening=listening, media=media, recipes=recipes, skills=skills)  # type: ignore[arg-type]
    for t in offers:
        if t.name == "home_assistant":
            t.schema()  # tells the stub what the model may be shown

    labels: list[Any] = []

    def body(_ctx: Any, args: dict[str, Any]) -> str:
        labels.append(args.get("label"))
        return "OK"

    for tool in BY_NAME.values():
        monkeypatch.setattr(tool, "fn", body)
    assistant = SimpleNamespace(home=home, programs=programs, questions=game, listening=listening, media=media, recipes=recipes,
                                forgetting=forgetting, skills=skills, said="open example.com")
    turn = ToolContext(assistant, None, "Alice", "s1", private=d.holds_private, no_store=d.no_store,  # type: ignore[arg-type]
                      guest=d.guest, child=d.child)
    from dataclasses import replace

    from household.authority import dispatch_skill
    from onmysayso_tools.outside import TurnOutside, plain
    from onmysayso_tools.skill_spec import SkillResult, SkillStatus

    tool_names = [*BY_NAME, "home_assistant", "run_program", "questions_game", "set_listening_mode", "media", "recipe"]
    assert set(tool_names) == set(TOOL_CAP), "a tool was added: give it a row in spec/dafny/Policy.dfy"
    skill_map = {s.name: replace(s, run=lambda _a, _c: SkillResult(SkillStatus.OK, value="OK")) for s in skills.all()}
    skill_names = ("announce", "alarms", "reminders", "lists")
    names = [*tool_names, *skill_names, "no_such_tool"]

    def call(name: str, *, valid: bool) -> str:
        ctx = replace(turn, outside=TurnOutside())  # each call in a turn that has read nothing: this is about rights
        if name in skill_map:
            res = dispatch_skill(skill_map[name], {}, ctx, decision=d, still_valid=lambda: valid)
            return "OK" if res.status is SkillStatus.OK else (res.reason or "refused")
        args = {k: "x" for k in BY_NAME[name].required} if name in BY_NAME else {"code": "x"}
        if name == "set_timer":
            args["label"] = "pasta"
        if name == "fetch_url":
            args["url"] = "https://example.com"  # the person said it
        return plain(dispatch_tool(name, args, ctx, decision=d, still_valid=lambda: valid))

    groups: dict[str, list[str]] = {k: [] for k in ("allowed", "refused_caps", "refused_private", "refused_child", "refused_game",
                                                   "refused_listening", "unknown_tool")}
    for name in names:
        groups[_dispatch_class(call(name, valid=True))].append(name)
        if name == "set_timer":
            timer_label = labels[-1] == "pasta" if labels else None
    assert home.offered == home.told, "home_assistant is described with other rights than it runs with"
    after = [n for n in names if call(n, valid=False).startswith("OK")]
    return {
        "profile": d.access.profile,
        "device_profile": d.access.device_profile.value,
        "basis": d.access.basis,
        "person": d.person,
        "caps": cap_names(d.access.caps),
        "private_turn": d.private_turn,
        "holds_private": d.holds_private,
        "no_store": d.no_store,
        "child": d.child,
        "guest": d.guest,
        "hosted_allowed": d.hosted_allowed,
        "may_use_hosted": may_use_hosted(decision=d, prefer_hosted=prefer_hosted),
        # what HouseholdAgent.reply does for a device or client set to the mode: it sets set_home
        "may_use_hosted_if_set": may_use_hosted(decision=dataclasses.replace(d, set_home=d.mode != "normal"),
                                                prefer_hosted=prefer_hosted),
        "logs_text": d.logs_text,
        "own_private_reader": d.own_private_reader,
        "offered_tools": [t.name for t in offers],
        "dispatch": groups,
        "dispatch_after_withdrawal": after,
        "permissions": {
            "home_locks": home.told.get("allow_locks"),
            "home_people": home.told.get("allow_people"),
            "audiobooks": media.told.get("may_play_audiobooks"),
            "media_send_out": media.told.get("may_send_out"),
            "timer_label": timer_label,
        },
    }
