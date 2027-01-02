"""Who may do what, worked out by the core's own rules and the household's own scripts, never by a second copy of them."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from onmysayso_memory.memory import MODES
from onmysayso_programs.types import ProgramLimits
from onmysayso_voice.speakerid.access import PROFILES, Cap

from household_admin.core import (
    HouseholdConfig,
    PolicyDispatcher,
    SlotState,
    SlotView,
    TurnDecision,
    caps_for,
    decide_turn,
    default_policy_engines,
    offered_tools,
)

UNKNOWN = "Somebody it does not know"
GUEST = "A guest"


@dataclass(frozen=True)
class Speaker:
    """Somebody at one microphone, as the satellite and the core together treat them."""

    who: str
    device: str
    ceiling: str
    caps: Cap
    person: str = ""  # the name the core knows
    limit: str | None = None  # what the satellite says of this voice: it only lowers
    known: bool = True  # their voice, or their own device, says who they are


@dataclass(frozen=True)
class Situation:
    """What a script may look at besides who it is."""

    mode: str = "normal"
    source: str | None = "wake"
    playing: bool = False


# Known people get the same from the built-in rule in all of these. Where a script does not, the answer depends on the moment.
SITUATIONS = tuple(Situation(m, s, p) for m in MODES for s in ("wake", "followup", None) for p in (False, True))


def dispatcher(cfg: HouseholdConfig) -> PolicyDispatcher:
    return PolicyDispatcher(engines=default_policy_engines(), policies=cfg.policy.decisions)


def has_own_rule(cfg: HouseholdConfig, decision: str = "turn_access") -> bool:
    spec = cfg.policy.decisions.get(decision)
    return spec is not None and spec.engine != "builtin"


def _people_of(text: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        raw = tomllib.loads(text) if text is not None else {}
    except tomllib.TOMLDecodeError:
        raw = {}
    people, room = raw.get("people"), raw.get("room")
    return people if isinstance(people, dict) else {}, room if isinstance(room, dict) else {}


def is_unknown(account: str, spec: Any, text: str | None) -> bool:
    """Whether an account stands for every voice that is nobody's in particular."""
    people, _ = _people_of(text)
    return spec.ceiling == "unknown" or spec.person == "Unknown" or bool(people) and people.get("unknown") == account


def speakers(cfg: HouseholdConfig, satellites: Mapping[str, str] | None = None) -> list[Speaker]:
    """Everybody at every device, with what the satellite's own settings take away from a voice."""
    out = []
    for d in cfg.devices:
        text = (satellites or {}).get(d.device_id)
        people, room = _people_of(text)
        if not d.gateway:
            out.append(Speaker(d.user or GUEST, d.device_id, d.ceiling, PROFILES[d.ceiling], d.user or ""))
            continue
        children = {people.get(t, {}).get(v) for t in ("accounts", "newcomers") for v in people.get("children", []) if isinstance(people.get(t, {}), dict)}
        for account, spec in d.attested_accounts.items():
            caps = caps_for(spec.caps if spec.caps is not None else cfg.gateway.attested_adult_caps, spec.ceiling)
            if is_unknown(account, spec, text):
                lowest = str(people.get("unknown_ceiling", "restricted")) if people else "adult" if room.get("kind") == "private" and room.get("account") == account else "restricted"
                out.append(Speaker(UNKNOWN, d.device_id, spec.ceiling, caps, spec.person, None if lowest == "adult" else lowest, known=False))
            else:
                out.append(Speaker(spec.person, d.device_id, spec.ceiling, caps, spec.person, "restricted" if account in children else None))
    return out


def turn(cfg: HouseholdConfig, rules: PolicyDispatcher | None, who: Speaker | None, *, mode: str = "normal", guest: bool = False, source: str | None = "wake", playing: bool = False) -> TurnDecision:
    """The decision the core would make for a request of ``who``, by its own function and with the household's scripts; None is a voice
    nobody can place."""
    device = next((d for d in cfg.devices if who is not None and d.device_id == who.device), None)
    # A device set to a privacy mode keeps its words from companies, as the core does.
    set_home = device is not None and device.default_mode != "normal"
    if device is not None and not device.gateway:
        return replace(decide_turn(ceiling=device.ceiling, user=device.user, mode=mode, guest_hint=guest or device.ceiling == "guest" or device.user is None,
                                   dispatcher=rules), set_home=set_home)
    slot = SlotView(None, SlotState.NONE) if who is None else SlotView("shown", SlotState.IDENTIFIED, who.person, who.ceiling, who.caps)
    return replace(decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest, speaker=slot, limit=who.limit if who else None, playing=playing,
                               turn_source=source, voice_recognized=who is not None and who.known, dispatcher=rules), set_home=set_home)


def with_memory(cfg: HouseholdConfig, who: Speaker | None, decision: TurnDecision) -> TurnDecision:
    """A child whose household gave them a memory of their own, as the core adds it after the decision."""
    prefs = cfg.people.get(who.person) if who is not None and who.limit is None else None
    return decision.with_own_memory() if prefs is not None and prefs.memory else decision


def allowed(cfg: HouseholdConfig, rules: PolicyDispatcher, who: Speaker | None) -> dict[str, str]:
    """Each right as "yes", "no" or "depends": what the core answers in an ordinary moment, and "depends" when a script of the household
    answers differently in another."""
    usual = turn(cfg, rules, who).access.caps
    out = {c.name: "yes" if c in usual else "no" for c in Cap if c.name and c is not Cap.NONE}
    if has_own_rule(cfg):
        for s in SITUATIONS:
            there = turn(cfg, rules, who, mode=s.mode, source=s.source, playing=s.playing).access.caps
            plain = turn(cfg, None, who, mode=s.mode, source=s.source, playing=s.playing).access.caps
            ordinary = turn(cfg, None, who).access.caps
            for c in Cap:
                if c.name in out and (c in there) != (c in usual) and (c in plain) == (c in ordinary):
                    out[c.name] = "depends"
    return out


def possible(role: str, right: Cap) -> bool:
    """Whether the core lets anybody of this role have a right at all, whatever is set."""
    slot = SlotView("shown", SlotState.IDENTIFIED, "Somebody", role, PROFILES[role])
    return decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot, voice_recognized=True).allows(right)


def tools_for(decision: TurnDecision) -> set[str]:
    """Every tool the core would offer in this turn if all skills were on."""
    there: Any = object()  # what is only wrapped, never used, when nobody asks for its schema
    return {t.name for t in offered_tools(decision=decision, home=there, programs=ProgramLimits(), questions=there, listening=there,
                                          media=there, recipes=there)}


def hears(cfg: HouseholdConfig, decision: TurnDecision) -> str:
    """Which chat model gets the words of this turn: "second" for the one beside the main one."""
    return "second" if cfg.hosted is not None and cfg.hosted.prefer and decision.hosted_allowed else "chat"
