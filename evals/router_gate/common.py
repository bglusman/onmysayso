"""Shared routing helpers, hand-reviewed MASSIVE intent map, and scripted test client."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "core-py"
# Append (never prepend) so PYTHONPATH overrides (e.g. broken-copy tests) resolve first.
if str(CORE_DIR) not in sys.path:
    sys.path.append(str(CORE_DIR))

import household.skill_router as _skill_router  # noqa: E402
from household.authority import permitted_skills  # noqa: E402
from household.config import DEFAULT_DECISION_ROUTES  # noqa: E402
from household.llm import CancelHandle  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
from household.skill_offers import ClashGroup, build_clash_groups, group_option_description  # noqa: E402
from household.skill_spec import NONE_OPTION, Skill, SkillRegistry, SkillResult, SkillStatus  # noqa: E402
from onmysayso_memory.memory import MemoryPolicy, NoMemory  # noqa: E402
from onmysayso_providers.opencode_go import build_choice  # noqa: E402
from onmysayso_tools.builtin_routes import load_builtin_routes  # noqa: E402
from onmysayso_tools.tools import ToolContext  # noqa: E402

LICENCE_NOTE = "MASSIVE en-US v1.1 (Amazon Science), CC BY 4.0; only sampled utterances are copied into this repository."
DEFAULT_RECORDING = Path(__file__).with_name("recording.jsonl")
DEFAULT_BASELINE = Path(__file__).with_name("baseline.json")
DEFAULT_OWN_CASES = Path(__file__).with_name("own_cases.jsonl")
DEFAULT_STALE_SINCE = Path(__file__).with_name("stale_since.json")
RECORD_COMMAND = ".venv/bin/python -m evals.router_gate.record"
MAX_RECORDING_BYTES = 400_000
MAX_STALE_DAYS = 14
MAX_REGRESSION_CASES = 1
SCORECARD_METHOD = "router-gate-replay-v1"

# Hand-reviewed map from all 60 MASSIVE en-US v1.1 intents to DEFAULT_DECISION_ROUTES or "none".
# Doubtful intents (alarm_*, iot_wemo_*, iot_coffee, iot_cleaning, datetime_*, cooking_*, play_*, audio_volume_*)
# map to "none" because no registered routed skill serves them today.
MASSIVE_INTENT_TO_SKILL: dict[str, str] = {
    "iot_hue_lighton": "lights", "iot_hue_lightoff": "lights", "iot_hue_lightdim": "lights",
    "iot_hue_lightup": "lights", "iot_hue_lightchange": "lights",
    "alarm_set": "alarms", "alarm_query": "alarms", "alarm_remove": "alarms",
    "iot_wemo_on": NONE_OPTION, "iot_wemo_off": NONE_OPTION, "iot_coffee": NONE_OPTION, "iot_cleaning": NONE_OPTION,
    "datetime_query": NONE_OPTION, "datetime_convert": NONE_OPTION,
    "cooking_recipe": NONE_OPTION, "cooking_query": NONE_OPTION,
    "play_music": NONE_OPTION, "play_radio": NONE_OPTION, "play_podcasts": NONE_OPTION,
    "play_audiobook": NONE_OPTION, "play_game": NONE_OPTION,
    "audio_volume_up": NONE_OPTION, "audio_volume_down": NONE_OPTION,
    "audio_volume_mute": NONE_OPTION, "audio_volume_other": NONE_OPTION,
    "calendar_query": NONE_OPTION, "calendar_remove": NONE_OPTION, "calendar_set": NONE_OPTION,
    "email_addcontact": NONE_OPTION, "email_query": NONE_OPTION, "email_querycontact": NONE_OPTION, "email_sendemail": NONE_OPTION,
    "general_greet": NONE_OPTION, "general_joke": NONE_OPTION, "general_quirky": NONE_OPTION,
    "lists_createoradd": NONE_OPTION, "lists_query": NONE_OPTION, "lists_remove": NONE_OPTION,
    "music_dislikeness": NONE_OPTION, "music_likeness": NONE_OPTION, "music_query": NONE_OPTION, "music_settings": NONE_OPTION,
    "news_query": NONE_OPTION,
    "qa_currency": NONE_OPTION, "qa_definition": NONE_OPTION, "qa_factoid": NONE_OPTION, "qa_maths": NONE_OPTION, "qa_stock": NONE_OPTION,
    "recommendation_events": NONE_OPTION, "recommendation_locations": NONE_OPTION, "recommendation_movies": NONE_OPTION,
    "social_post": NONE_OPTION, "social_query": NONE_OPTION,
    "takeaway_order": NONE_OPTION, "takeaway_query": NONE_OPTION,
    "transport_query": NONE_OPTION, "transport_taxi": NONE_OPTION, "transport_ticket": NONE_OPTION, "transport_traffic": NONE_OPTION,
    "weather_query": "weather_query",
}


def served_massive_intents() -> tuple[str, ...]:
    return tuple(sorted(k for k, v in MASSIVE_INTENT_TO_SKILL.items() if v != NONE_OPTION))


def gold_skill_for_intent(intent: str, text: str = "") -> str:
    if (intent.startswith("calendar_") or intent.startswith("alarm_")) and "remind" in text.lower():
        return "reminders"  # MASSIVE has no kind of its own for them
    return MASSIVE_INTENT_TO_SKILL.get(intent, NONE_OPTION)


def build_registry(*, target_picker: str = "model") -> SkillRegistry:
    return SkillRegistry(load_builtin_routes(DEFAULT_DECISION_ROUTES, target_picker=target_picker))


def default_decision() -> TurnDecision:
    return decide_turn(ceiling="adult", user="User", mode="normal", guest_hint=False)


def request_hash(model: str, state: str, instructions: str, options: Mapping[str, str]) -> str:
    """SHA-256 prefix over the exact request sent: model, state (text + extras), instructions, ordered options."""
    body = build_choice(model, state, instructions, dict(options))
    payload = json.dumps(body, sort_keys=False, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def expected_router_options(permitted: Sequence[Skill], groups: Sequence[ClashGroup]) -> dict[str, str]:
    options = {skill.name: skill.choice_text() for skill in permitted}
    for i, grp in enumerate(groups):
        gkey = f"group_{i}"
        while gkey in options:
            gkey = f"_{gkey}"
        options[gkey] = group_option_description(grp)
    options[NONE_OPTION] = _skill_router.NONE_DESCRIPTION
    return options


def expected_request_hash(
    text: str, *, model: str | None = None, registry: SkillRegistry | None = None, decision: TurnDecision | None = None,
) -> str:
    reg = registry if registry is not None else build_registry()
    dec = decision if decision is not None else default_decision()
    permitted = permitted_skills(reg, decision=dec, mcp=None)
    state = json.dumps({"utterance": text[:500]}, ensure_ascii=False)
    return request_hash(
        model if model is not None else _skill_router.ROUTER_MODEL,
        state,
        _skill_router.INSTRUCTIONS,
        expected_router_options(permitted, build_clash_groups(permitted)),
    )


def compute_cases_hash(records: Sequence[Mapping[str, Any]]) -> str:
    lines = sorted(f"{r['id']}\t{r['expected']}\t{r['text']}" for r in records)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


@dataclass
class _ReplayTurnLog:
    facts: Any = None
    running: Any = None
    offered_tools: frozenset[str] = frozenset()
    route: dict[str, Any] = field(default_factory=dict)
    acted_on: tuple[str, ...] | None = None
    must_hear: bool = False
    ms: dict[str, float] = field(default_factory=dict)
    timestamps: dict[str, float] = field(default_factory=dict)
    handon_reason: str | None = None

    def mark(self, _name: str) -> None:
        pass


def _probe_registry(registry: SkillRegistry, started: list[str]) -> SkillRegistry:
    """Clone skills so ``run_routed_skill`` runs its real dispatch path with an in-memory recorder."""
    probed: list[Skill] = []
    for skill in registry.all():
        def _run(_args: Mapping[str, Any], _ctx: ToolContext, _name: str = skill.name) -> SkillResult:
            started.append(_name)
            return SkillResult(SkillStatus.OK, value=_name)

        probed.append(replace(
            skill, tool=None, form=None, choice=None, read_offered=None,
            read_args=lambda _t: {}, run=_run, speak=lambda _r: "ok",
        ))
    return SkillRegistry(probed)


def route_turn(
    text: str, *, router: _skill_router.SkillRouter, registry: SkillRegistry, decision: TurnDecision,
    skill_order: Sequence[str] = (), skill_words: Mapping[str, str] = {},
) -> str:
    """Route one utterance through ``household.skill_router.run_routed_skill`` with an in-memory home."""
    started: list[str] = []
    probed = _probe_registry(registry, started)
    ctx = ToolContext(SimpleNamespace(skills=probed, mcp=None, home=None), MemoryPolicy(NoMemory()), decision.person or "User", "router-gate")
    spoken = _skill_router.run_routed_skill(
        text, router=router, registry=probed, ctx=ctx, decision=decision, mcp=None,
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _b: None,
        turn_log=_ReplayTurnLog(), skill_order=skill_order, skill_words=skill_words,
    )
    return started[-1] if (spoken is not None and started) else NONE_OPTION


_LIGHT_RE = re.compile(r"\b(?:light|lights|lamp|lamps|bulb|bulbs|brighter|dim|dimmer|warmer|cooler|spots)\b", re.I)
_TIMER_WORD_RE = re.compile(r"\btimers?\b", re.I)
_TIMER_CANCEL_RE = re.compile(r"\b(?:cancel|stop|clear|delete|remove|end)\b", re.I)
_TIMER_LIST_RE = re.compile(r"\b(?:list|what timers|which timers|any timers|all active timers|running timers)\b", re.I)
_TIMER_QUERY_RE = re.compile(r"\b(?:how long|how much time|left|remaining|check|still running|still going)\b", re.I)
_TIMER_SET_RE = re.compile(r"\b(?:set|start|put on|make|countdown|for \d|for a |for five|for ten|for three|half hour)\b", re.I)
_TEMPTING_NONE_RE = re.compile(r"\b(?:alarm|wake me|coffee|plug|switch|fan|vacuum|wemo|bright outside|sunlight)\b", re.I)
_AMBIGUOUS_LIGHT_RE = re.compile(r"\b(?:a bit dark|too dark|too bright|hard to see|can barely see)\b", re.I)


def _spread_probs(
    options: Mapping[str, str], top_key: str, top_prob: float, second_key: str | None = None, second_prob: float = 0.0,
) -> dict[str, float]:
    keys = list(options)
    top_key = top_key if top_key in options else (NONE_OPTION if NONE_OPTION in options else keys[0])
    assigned: dict[str, float] = {top_key: top_prob}
    if second_key and second_key in options and second_key != top_key and second_prob > 0.0:
        assigned[second_key] = second_prob
    rest = [k for k in keys if k not in assigned]
    share = max(0.0, 1.0 - sum(assigned.values())) / len(rest) if rest else 0.0
    out = {k: round(assigned.get(k, share), 4) for k in keys}
    if (drift := round(1.0 - sum(out.values()), 4)) != 0.0:
        out[top_key] = round(out[top_key] + drift, 4)
    return out


class ScriptedDecisionClient:
    """Offline deterministic decision client for tests and synthetic placeholder recordings."""

    def __init__(self, overrides: Mapping[str, Mapping[str, float]] | None = None) -> None:
        self._overrides = {k.strip().lower(): dict(v) for k, v in (overrides or {}).items()}
        self.calls = 0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, instructions
        self.calls += 1
        low = str(json.loads(state).get("utterance", "")).strip().lower()
        if low in self._overrides:
            ov = self._overrides[low]
            return {k: float(ov.get(k, 0.0)) for k in options}, None, 1.0
        if _AMBIGUOUS_LIGHT_RE.search(low) and "lights" in options:
            return _spread_probs(options, "lights", 0.74, NONE_OPTION, 0.18), None, 1.0
        if _TEMPTING_NONE_RE.search(low) and not _LIGHT_RE.search(low) and not _TIMER_WORD_RE.search(low):
            tempt = "timer_set" if ("alarm" in low or "wake" in low) else "lights"
            return _spread_probs(options, tempt, 0.62, NONE_OPTION, 0.30) if tempt in options else _spread_probs(options, NONE_OPTION, 0.78), None, 1.0
        if _LIGHT_RE.search(low) and "lights" in options:
            conf = 0.76 if any(w in low for w in ("warmer", "cooler", "mood", "cozy")) else 0.92
            return _spread_probs(options, "lights", conf, NONE_OPTION, 0.06 if conf > 0.85 else 0.16), None, 1.0
        if _TIMER_WORD_RE.search(low):
            if _TIMER_CANCEL_RE.search(low) and "timer_cancel" in options:
                return _spread_probs(options, "timer_cancel", 0.91, NONE_OPTION, 0.04), None, 1.0
            if _TIMER_LIST_RE.search(low) and "timer_list" in options:
                conf = 0.75 if "any" in low else 0.90
                return _spread_probs(options, "timer_list", conf, "timer_query" if "timer_query" in options else NONE_OPTION, 0.15 if conf < 0.8 else 0.04), None, 1.0
            if _TIMER_QUERY_RE.search(low) and "timer_query" in options:
                return _spread_probs(options, "timer_query", 0.89, "timer_list" if "timer_list" in options else NONE_OPTION, 0.05), None, 1.0
            if _TIMER_SET_RE.search(low) and "timer_set" in options:
                return _spread_probs(options, "timer_set", 0.93, NONE_OPTION, 0.03), None, 1.0
            if "timer_query" in options:
                return _spread_probs(options, "timer_query", 0.54, NONE_OPTION, 0.36), None, 1.0
        return _spread_probs(options, NONE_OPTION, 0.91), None, 1.0
