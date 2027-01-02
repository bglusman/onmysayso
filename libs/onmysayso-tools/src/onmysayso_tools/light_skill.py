"""Complete lights skill built on ``onmysayso_tools.form``.

Two-stage design:
1. Code acts alone ONLY when every single word of a 1-2 clause plain light command (or 60s
   follow-up) is accounted for by the closed grammar in ``light_parser.py``.
2. Everything else (outside hard safety/question/negation/clear-talk screens) is ONE batched
   ``choose_many`` request to the decision model over the whole sentence (``change_now``,
   ``only_lights``, ``action``, ``amount``, ``colour_choice``, plus per-light yes/no when
   ``send_targets=True``). Anything other than clear ``now`` + ``only_lights`` hands on whole.
   Every picked light is checked by telling-word + exclusion + restricted-device grounding.

Never sends model text to Home Assistant; switches lights in parallel within the turn time limit.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from typing import Any, cast

from onmysayso_tools.form import (
    NAMED_COLOURS, OPEN_FORM_TTL_S, Ask, ChoiceQuestion, Executed, Field, FieldLimits, FieldType,
    Form, FormKey, FormStore, FormTurnCall, FormTurnOutcome, HandOn, HandOnCounter,
    MultiChoiceClient, OpenForm,
)
from onmysayso_tools.ha import Device
from onmysayso_tools.home import HOME_TOOL
from onmysayso_tools.light_parser import (
    LIGHT_ACTIONS, FollowUpRequest, ParsedLightClause, ParsedLightTurn,
    parse_light_turn, parse_target_answer, parse_value_answer,
    screen_utterance, strip_polite,
)
from onmysayso_tools.light_state import (
    EXTRA_LIGHT_NOUNS, MAX_ASK_CANDIDATES, _CORRECTION_WORD_RE, _EXCLUSION_SPLIT_RE,
    _HERE_SCOPE_RE, _NON_LIGHT_NOUNS, _WHOLE_HOUSE_RE, LightHistory, LightHistoryEntry, LightSnapshot, ScreenedLights,
    _is_excluded_pick, _light_match_profile, _norm_name, _singular_set, _tokens, _word_stems, build_ha_request, build_restore_request,
    describe_action_done, device_room, format_name_list, format_question, ground_picked_targets,
    matching_light_candidates, misfit_description, resolve_exact_code_target, safe_lights_for_turn,
    snapshot_device, unsupported_phrase,
)
from onmysayso_tools.outcome import Changed, Partly, Unsure
from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillResult, SkillStatus, speak_tool_result
from onmysayso_voice.speakerid.access import Cap


@dataclass(frozen=True)
class LightTurnEnv:
    key: FormKey
    devices: tuple[Device, ...]
    screening_names: tuple[tuple[str, str], ...]
    dispatch: Callable[[dict[str, Any]], Any]
    room: str | None = None
    allowed_rooms: frozenset[str] | None = None
    device_rooms: Mapping[str, str] = field(default_factory=dict)
    read_state: Callable[[str], Mapping[str, Any] | None] | None = None
    decision_client: MultiChoiceClient | None = None
    just_about: tuple[str, ...] | None = None
    remaining_s: float | None = None
    model_follows: bool = False


@dataclass(frozen=True)
class LightResponse:
    kind: str  # "done" | "ask" | "handon" | "partial" | "failed" | "unsupported"
    spoken: str = ""
    handon_reason: str = ""
    requests_sent: tuple[str, ...] = ()
    asked_candidates: tuple[str, ...] = ()


_CHANGE_NOW_OPTIONS: Mapping[str, str] = {
    "now": "Yes — the speaker asks or wishes to change one or more lights right now (including complaining it is too dark or too bright).",
    "later": "No — asks for a change later, at a time, for a duration, on a schedule, or on a condition (when/if/until/after/before/by/weekend/weekdays).",
    "talk": "No — only talking, reporting state, praising, quoting, asking a question, refusing, or cancelling (no light change wanted).",
}
_ONLY_LIGHTS_OPTIONS: Mapping[str, str] = {
    "only_lights": "The entire request is only about changing lights; no other device or task is asked for.",
    "other": "The request also asks for another non-light device (fan, coffee maker, plug, printer, TV, speaker, tree, etc.) or another task.",
}
_AMOUNT_CHOICES: Mapping[str, str] = {
    "bit": "A small relative step (a bit, slightly, a tad, a notch).",
    "lot": "A large relative step (a lot, much, way).",
    **{str(n): f"{n} percent brightness." for n in (0, 10, 20, 25, 30, 40, 45, 50, 60, 70, 75, 80, 90, 100)},
}
_COLOUR_CHOICES: Mapping[str, str] = {c: f"Set light colour to {c}." for c in dict.fromkeys(NAMED_COLOURS.values())}
_PER_LIGHT_ACTIONS: Mapping[str, str] = {
    "not_meant": "Do not change this light (not meant or excluded).",
    "on": "Switch on.", "off": "Switch off.", "brighter": "Make brighter.", "dimmer": "Make dimmer.",
    "set": "Set to a brightness percentage (in amount).", "colour": "Set to a named colour (in colour_choice).",
    "warmer": "Make warmer white.", "cooler": "Make cooler white.", "unclear": "Meant, but requested change is unclear.",
}
_LIGHT_FIELDS: tuple[Field, ...] = (
    Field("action", FieldType.CHOICE, "What would you like me to do with the lights?", required=True),
    Field("targets", FieldType.CHOICE, "Which light did you mean?", required=True, multiple=True),
    Field("percent", FieldType.NUMBER, "What brightness percentage?", required=False, limits=FieldLimits(0, 100)),
    Field("step", FieldType.NUMBER, "By how much?", required=False, limits=FieldLimits(1, 2000)),
    Field("colour", FieldType.COLOUR, "Which colour?", required=False),
)
_VALUE_WORDS = frozenset({"colour", "color", "shade", "tone", "brightness", "bright", "brighter", "dim", "dimmer", "dimmed", "low", "warm", "warmer", "cool", "cooler", "percent", "%"})
MISSED_VALUE = "I didn't catch the colour or brightness you asked for."
_SKIP_OFF_ACTIONS = frozenset({"dimmer", "warmer", "cooler"})
_HARD_HANDON_REASONS = frozenset({"empty", "restricted", "question", "negated"})
_MAX_PARALLEL_LIGHTS = 24
_STATE_READ_MAX_S = 1.5
_COLOUR_WORD_RE = re.compile(
    r"(?<![a-z'])(?:" + "|".join(re.escape(c) for c in sorted(NAMED_COLOURS, key=len, reverse=True)) + r")(?![a-z'])",
    re.IGNORECASE,
)
_NUM_WORD_RE = (
    r"(?:\d+(?:\.\d+)?|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred)"
)
_PCT_VALUE_RE = re.compile(r"\b(?P<num>" + _NUM_WORD_RE + r")\s*(?:%|percent\b)", re.IGNORECASE)
_TO_PCT_RE = re.compile(r"\b(?:to|at)\s+(?P<num>" + _NUM_WORD_RE + r")\s*(?:%|percent\b)?(?![a-z])", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\b(?:more|less|fewer)\s+than\b|\bat\s+(?:most|least)\b", re.IGNORECASE)
_PCT_NUM = _NUM_WORD_RE + r"\s*(?:%|percent\b)"
# A number is a step only right next to its direction. "Up" in "the wake up light" and "down to about 30" say nothing about steps.
_STEP_RE = re.compile(
    rf"\b(?P<a>up|down|brighter|dimmer|more|less)\s+(?:by\s+)?(?:another\s+)?{_PCT_NUM}"
    rf"|(?:\bby\s+)?(?:another\s+)?{_PCT_NUM}\s+(?P<b>brighter|dimmer|more|less)\b|\bby\s+(?:another\s+)?{_NUM_WORD_RE}(?![a-z])"
    rf"|\b(?P<c>raise|lower)\s+(?:the|my|our)\s+(?:(?!to\b)[a-z0-9']+\s+){{1,5}}?{_PCT_NUM}",
    re.IGNORECASE,
)
# A level is said with "to" or "at", or at the end of "set/make/put X ...": no list of words like "increase" would ever be whole.
_TARGET_RE = re.compile(
    rf"\b(?:to|at)\s+(?:[a-z]+\s+){{0,3}}?(?:{_NUM_WORD_RE}|half|full|max|maximum)(?![a-z])|\bhalf\b|\bfull\b|\b(?:set|make|put)\b.*\b{_NUM_WORD_RE}\s*(?:%|percent)?[\s.!]*$",
    re.IGNORECASE,
)
# Small numbers in words count things ("the other one", "the two lamps"); as an amount they come with "percent".
_AMOUNT_WORD_RE = re.compile(
    rf"\b(?:one|a)\s+hundred\b|\b(?!(?:one|two|three|four)\b(?!\s*(?:%|percent))){_NUM_WORD_RE}\b|\b(?:half|full|max|maximum|quarter)\b", re.IGNORECASE)
_BRIGHTER_WORD_RE = re.compile(r"\b(?:brighter|brighten|raise|up|more)\b", re.IGNORECASE)
_DIMMER_WORD_RE = re.compile(r"\b(?:dimmer|dim|lower|down|less)\b", re.IGNORECASE)
_ANY_ACTION_WORD_RE = re.compile(
    r"\b(?:on|off|kill|cut|douse|extinguish|dim|dimmer|darken|lower|decrease|brighten|brighter|lighten|raise|increase|warmer|warm\s+up|cooler|cool\s+down)\b",
    re.IGNORECASE,
)
_COMPOUND_PART_SPLIT_RE = re.compile(r"\s*(?:[.!?]\s+|;\s*|\band\s+then\b|\bthen\b|\band\s+also\b|\balso\b|\bplus\b)\s*", re.IGNORECASE)


def _missed_value(
    raw_text: str, action: str, target_names: tuple[str, ...], rooms: Mapping[str, str],
    *, percent: int | None, colour: str | None, had_explicit_verb: bool,
) -> bool:
    if not had_explicit_verb or action in ("off", "undo"):
        return False
    of_target = frozenset().union(*(_singular_set(n) for n in target_names))
    words = re.findall(r"[a-z']+|\d+|%", raw_text.lower())
    own = [i for i, w in enumerate(words) if _singular_set(w) & EXTRA_LIGHT_NOUNS] or [i for i, w in enumerate(words) if _singular_set(w) & of_target]
    after = [w for w in (words[own[-1] + 1 :] if own else words) if w not in ("a", "an", "the", "very", "nice")]
    room_words = {w for room in rooms.values() for w in _tokens(room)}
    if colour is None and any(w in NAMED_COLOURS for w in after) and action not in ("warmer", "cooler"):
        return True
    if percent is None and action in ("on", "colour") and any(w.isdigit() or (action == "on" and w in _VALUE_WORDS) for w in after):
        return True
    if action == "on":
        known = of_target | room_words | EXTRA_LIGHT_NOUNS | {"on", "off", "in", "here", "please", "thanks", "now", "back", "up", "down", "all", "to", "at", "for", "the", "my", "our", "and", "both", "room", "house", "home"}
        return any(prev in ("to", "at", "in") and word not in known and not (_singular_set(word) & of_target) for prev, word in zip(after, after[1:], strict=False))
    return False


def _is_restricted_stop(out: Any) -> bool:
    return isinstance(out, str) and out.startswith("failed: a restricted")


def _summarize_dispatch_parts(
    action_label_fn: Callable[[list[str]], str], confirmed: list[str], failed: list[str],
    unsure: list[str], unsupported: list[str], failed_suffix: str, partly: list[str],
) -> tuple[str, str]:
    parts: list[str] = []
    if confirmed:
        parts.append(action_label_fn(confirmed))
    if unsupported:
        parts.extend(unsupported)
    if failed:
        who_f = format_name_list(failed)
        parts.append(f"{who_f[0].upper()}{who_f[1:]} {failed_suffix}.")
    if partly:
        parts.append(f"With {format_name_list(partly)}, part of that didn't change, but the rest did.")
    if unsure:
        parts.append(f"I didn't hear back about {format_name_list(unsure)}.")
    kind = (
        "done" if confirmed and not (failed or unsure or unsupported or partly)
        else "partial" if (confirmed or partly)
        else "unsupported" if (unsupported and not failed and not unsure)
        else "failed"
    )
    return kind, " ".join(parts)


def _read_snapshots(
    devices: list[Device], read_state: Callable[[str], Mapping[str, Any] | None] | None, remaining_s: float | None,
) -> list[LightSnapshot]:
    if read_state is None or len(devices) <= 1:
        return [snapshot_device(dev, read_state) for dev in devices]
    timeout = min(_STATE_READ_MAX_S, max(0.1, remaining_s * 0.25)) if remaining_s is not None else _STATE_READ_MAX_S
    pool = ThreadPoolExecutor(max_workers=min(len(devices), _MAX_PARALLEL_LIGHTS), thread_name_prefix="light-state")
    futs = [pool.submit(snapshot_device, dev, read_state) for dev in devices]
    wait(futs, timeout=timeout)
    snaps = [
        fut.result() if (fut.done() and not fut.cancelled() and fut.exception() is None)
        else (fut.cancel(), LightSnapshot(name=dev.name, entity_id=dev.entity_id, is_on=None))[1]
        for dev, fut in zip(devices, futs, strict=True)
    ]
    pool.shutdown(wait=False, cancel_futures=True)
    return snaps


_BY_AMOUNT_RE = re.compile(r"\bby\s+[a-z0-9 -]+?\s*(?:%|percent\b)", re.IGNORECASE)


def _without_names(text: str, names: Iterable[str]) -> str:
    for name in sorted(names, key=len, reverse=True):
        words = [re.escape(w) for w in _norm_name(name).split()]
        text = re.sub(r"\b" + r"\s+".join(words) + r"\b", "it", text, flags=re.IGNORECASE) if words else text
    return text


def _has_two_values_or_colours(text: str, *, need_amount: bool, need_colour: bool) -> bool:
    eff = text.lower()
    if (ms := list(_CORRECTION_WORD_RE.finditer(eff))) and (tail := eff[ms[-1].end() :].strip(" ,")):
        if (need_colour and _COLOUR_WORD_RE.search(tail)) or (need_amount and re.search(r"\d|\b(?:half|full|max|maximum)\b", tail)):
            eff = tail
    eff = re.sub(r"\b(?:instead\s+of|rather\s+than)\b.*$", "", re.sub(r"\bfrom\s+[^,]+?\s+to\b", "to", eff))
    if need_colour and len({NAMED_COLOURS.get(m.group(0), m.group(0)) for m in _COLOUR_WORD_RE.finditer(eff)}) >= 2:
        return True
    # There is one answer for the amount, so two amounts of any kind ("half" and "30 percent") are not for this step.
    return need_amount and len(_AMOUNT_WORD_RE.findall(eff)) >= 2


def _has_two_actions_for_same_light(
    cleaned: str,
    resolved: Mapping[str, tuple[str, int | None, int | None, str | None]],
) -> bool:
    """True when the sentence asks for two different actions that the model (1 action per light) cannot fulfil."""
    eff = cleaned.lower()
    if (ms := list(_CORRECTION_WORD_RE.finditer(eff))) and (tail := eff[ms[-1].end() :].strip(" ,")):
        if _ANY_ACTION_WORD_RE.search(tail) or _COLOUR_WORD_RE.search(tail) or re.search(r"\d|\b(?:half|full|max|maximum)\b", tail):
            eff = tail
    eff = re.sub(r"\b(?:instead\s+of|rather\s+than|except(?:\s+for)?)\b.*$", "", re.sub(r"\bfrom\s+[^,]+?\s+to\b", "to", eff))
    for name in sorted(resolved, key=len, reverse=True):
        eff = re.sub(rf"\b{re.escape(_norm_name(name))}\b", " ", eff)
    eff = re.sub(r"\b(?:warm|cool|soft)\s+white\b", " ", eff)
    has_joiner = bool(re.search(r"\band\b|,|;|\bthen\b", eff))
    has_pct = bool(_PCT_VALUE_RE.search(eff) or _TO_PCT_RE.search(eff) or re.search(r"\b(?:to|at|on)\s+(?:half|full|max|maximum)\b", eff))
    found: set[str] = set()
    if re.search(r"\b(?:warmer|warm\s+up)\b|\bwarm\b(?:\s+[a-z']+){1,3}\s+up\b", eff):
        found.add("warmer")
    if re.search(r"\b(?:cooler|cool\s+down)\b|\bcool\b(?:\s+[a-z']+){1,3}\s+down\b", eff):
        found.add("cooler")
    if re.search(r"\b(?:brighter|brighten|lighten|raise|increase)\b", eff) and (has_joiner or not has_pct):
        found.add("brighter")
    if re.search(r"\b(?:dimmer|dim|darken|lower|decrease)\b", eff) and (has_joiner or not has_pct):
        found.add("dimmer")
    if re.search(r"\b(?:off|kill|cut|douse|extinguish)\b", eff):
        found.add("off")
    if has_joiner and re.search(r"\b(?:turn|switch|power|flip|flick|put|pop|snap)\s+on\b|\bon\b(?!\s+(?:the|my|our|this|that|a|an|full|super)\b)", eff):
        found.add("on")
    if has_joiner and has_pct:
        found.add("brightness")
    if has_joiner and _COLOUR_WORD_RE.search(eff):
        found.add("colour")
    if "brightness" in found and re.search(
        r"\b(?:dim|brighten|lower|raise|bring)\b(?:(?!\band\b)[^,;])*?\b(?:to|at)\s+(?:" + _NUM_WORD_RE + r"|half|full|max|maximum)\b",
        eff,
    ):
        if not re.search(r"\b(?:dimmer|brighter)\b", eff):
            found.discard("dimmer")
            found.discard("brighter")
    if len(found) < 2:
        return False
    assigned = {act for act, *_ in resolved.values()}
    return len(resolved) == 1 or not (found <= assigned)


def _dispatch_parallel(
    items: list[tuple[str, str]], dispatch: Callable[[dict[str, Any]], Any], remaining_s: float | None,
) -> list[tuple[str, str, Any]]:
    if len(items) == 1 and remaining_s is None:
        return [(items[0][0], items[0][1], dispatch({"request": items[0][1]}))]
    timeout = max(0.05, min(remaining_s - 0.15, remaining_s * 0.85)) if remaining_s is not None else None
    pool = ThreadPoolExecutor(max_workers=min(len(items), _MAX_PARALLEL_LIGHTS), thread_name_prefix="light-exec")
    futs = [pool.submit(dispatch, {"request": req}) for _name, req in items]
    wait(futs, timeout=timeout)
    results: list[tuple[str, str, Any]] = []
    for (name, req), fut in zip(items, futs, strict=True):
        if not fut.done():
            fut.cancel()
            results.append((name, req, Unsure("error: timed out", "I didn't hear back about that")))
        elif (exc := fut.exception()) is not None:
            results.append((
                name, req,
                Unsure("error: timed out", "I didn't hear back about that")
                if isinstance(exc, TimeoutError) or getattr(exc, "unsure", False)
                else f"failed: {type(exc).__name__}",
            ))
        else:
            results.append((name, req, fut.result()))
    pool.shutdown(wait=False, cancel_futures=True)
    return results


def _collect_outcomes(outcomes: list[tuple[str, str, Any]]) -> tuple[list[str], list[str], list[str], list[str], bool]:
    confirmed: list[str] = []
    failed: list[str] = []
    unsure: list[str] = []
    partly: list[str] = []
    for name, _req, out in outcomes:
        if _is_restricted_stop(out):
            return confirmed, failed, unsure, partly, True
        if isinstance(out, Changed):
            confirmed.append(name)
        elif isinstance(out, Unsure):
            unsure.append(name)
        elif isinstance(out, Partly):
            partly.append(name)
        else:
            failed.append(name)
    return confirmed, failed, unsure, partly, False


def _check_direction(check_dir: str | None, pairs: list[tuple[Device, LightSnapshot]], plan: list[tuple[str, str]]) -> bool:
    if check_dir not in ("brighter", "dimmer"):
        return True
    for (_dev, snap), (_name, req) in zip(pairs, plan, strict=True):
        if snap.is_on is False or snap.brightness_pct is None:
            continue
        target_pct = 0 if req.startswith("turn off ") else (int(m.group(1)) if (m := re.search(r"\b(\d+)\s+percent\b", req)) else None)
        if target_pct is None:
            continue
        if (check_dir == "brighter" and target_pct < snap.brightness_pct) or (check_dir == "dimmer" and target_pct > snap.brightness_pct):
            return False
    return True


@dataclass(frozen=True)
class _PlannedClause:
    action: str
    targets: tuple[str, ...]
    percent: int | None = None
    step: int | None = None
    colour: str | None = None
    skip_off: bool = False
    raw_text: str = ""
    had_explicit_verb: bool = False
    direction: str | None = None


class LightSkill:
    """Stateful handler for the lights skill using ``FormStore`` and ``LightHistory``."""

    def __init__(
        self, *, form_store: FormStore | None = None, history: LightHistory | None = None,
        handons: HandOnCounter | None = None, send_targets: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._send_targets = send_targets
        self.form_store = form_store if form_store is not None else FormStore(clock=clock)
        self.history = history if history is not None else LightHistory(clock=clock)
        self.handons = handons if handons is not None else HandOnCounter()

    def _handon(self, reason: str, handons: HandOnCounter) -> LightResponse:
        handons.record(LIGHT_FORM.name, reason)
        return LightResponse(kind="handon", handon_reason=reason)

    def _recall(self, key: FormKey, store: FormStore) -> LightHistoryEntry | None:
        entry = self.history.get(key)
        if entry is not None and entry.undoable and store.changes(key) - entry.changes > 1:
            self.history.amend(key, undoable=False)
        return self.history.get(key)

    def _stamp(self, key: FormKey, store: FormStore, before: LightHistoryEntry | None) -> None:
        if self.history.get(key) is not before:
            self.history.amend(key, changes=store.changes(key))

    def _recent(self, env: LightTurnEnv) -> LightHistoryEntry | None:
        hist = self.history.get(env.key)
        ids = {s.entity_id for s in hist.before} if hist is not None else set()
        return None if env.just_about is not None and not ids & set(env.just_about) else hist

    @staticmethod
    def _last_targets(env: LightTurnEnv, screened: ScreenedLights, hist: LightHistoryEntry | None) -> tuple[str, ...]:
        if hist is not None:
            return hist.targets
        return tuple(n for n, d in screened.by_clean.items() if d.entity_id in (env.just_about or ()))

    def _run_action(
        self, env: LightTurnEnv, by_clean: Mapping[str, Device], handons: HandOnCounter,
        *, action: str, target_names: tuple[str, ...], percent: int | None = None,
        step: int | None = None, colour: str | None = None, skip_off: bool = False,
        record_history: bool = True, direction: str | None = None,
    ) -> LightResponse:
        started = time.perf_counter()
        spec = LIGHT_ACTIONS[action]
        supported: list[Device] = []
        unsupported: list[str] = []
        for name in target_names:
            if (dev := by_clean.get(name)) is None:
                continue
            (unsupported.append(dev.name) if spec.needs_cap is not None and spec.needs_cap not in dev.can else supported.append(dev))
        if not supported and unsupported:
            return LightResponse(kind="unsupported", spoken=unsupported_phrase(action, unsupported))
        if not supported:
            return self._handon("no_safe_targets", handons)

        pairs = list(zip(supported, _read_snapshots(supported, env.read_state, env.remaining_s), strict=True))
        if action in _SKIP_OFF_ACTIONS and (len(pairs) > 1 or skip_off):
            pairs = [(dev, snap) for dev, snap in pairs if snap.is_on is not False]
            if not pairs:
                return LightResponse(kind="unsupported", spoken=unsupported_phrase(action, unsupported)) if unsupported else LightResponse(kind="done", spoken="None of those lights are on.")

        plan = [(dev.name, build_ha_request(action, dev.name, percent=percent, step=step, colour=colour, snap=snap)) for dev, snap in pairs]
        if not _check_direction(direction or (action if action in ("brighter", "dimmer") else None), pairs, plan):
            return self._handon("wrong_direction", handons)
        rem = None if env.remaining_s is None else max(0.05, env.remaining_s - (time.perf_counter() - started))
        outcomes = _dispatch_parallel(plan, env.dispatch, rem)
        sent = tuple(req for _n, req, _o in outcomes)
        confirmed, failed, unsure, partly, stopped = _collect_outcomes(outcomes)
        if stopped:
            return LightResponse(kind="failed", spoken="Something I'm not allowed to change may have been affected, so I stopped there.", requests_sent=sent)
        if record_history:
            if confirmed:
                self.history.put(env.key, LightHistoryEntry(
                    action=action, targets=tuple(confirmed), percent=percent, step=step, colour=colour,
                    before=tuple(snap for _d, snap in pairs if snap.name in confirmed),
                ))
            else:
                self.history.clear(env.key)
        kind, spoken = _summarize_dispatch_parts(
            lambda names: describe_action_done(action, names, percent=percent, colour=colour),
            confirmed, failed, unsure, [unsupported_phrase(action, unsupported)] if unsupported else [], "didn't change", partly,
        )
        return LightResponse(kind=kind, spoken=spoken, requests_sent=sent)

    def _run_undo(self, env: LightTurnEnv, by_clean: Mapping[str, Device], hist: LightHistoryEntry) -> LightResponse:
        if not hist.before:
            return LightResponse(kind="failed", spoken="I don't have a saved state to restore.")
        plan: list[tuple[str, str]] = []
        pre_failed: list[str] = []
        for snap in hist.before:
            if snap.name not in by_clean or (req := build_restore_request(snap)) is None:
                pre_failed.append(snap.name)
            else:
                plan.append((snap.name, req))
        outcomes = _dispatch_parallel(plan, env.dispatch, env.remaining_s) if plan else []
        sent = tuple(req for _n, req, _o in outcomes)
        confirmed, failed, unsure, partly, stopped = _collect_outcomes(outcomes)
        self.history.clear(env.key)
        if stopped:
            return LightResponse(kind="failed", spoken="Something I'm not allowed to change may have been affected, so I stopped there.", requests_sent=sent)
        kind, spoken = _summarize_dispatch_parts(
            lambda names: f"Put {format_name_list(names)} back how it was.",
            confirmed, pre_failed + failed, unsure, [], "could not be restored", partly,
        )
        return LightResponse(kind=kind, spoken=spoken, requests_sent=sent)

    def _ask_candidates(self, env: LightTurnEnv, candidates: tuple[str, ...], values: Mapping[str, Any], store: FormStore) -> LightResponse:
        store.put(env.key, OpenForm(
            form_name=LIGHT_FORM.name, values=dict(values), asked_field="targets",
            options={"targets": {c: c for c in candidates}}, expires_at=self._clock() + OPEN_FORM_TTL_S,
        ))
        shown = candidates if len(candidates) <= MAX_ASK_CANDIDATES else ()
        return LightResponse(
            kind="ask",
            spoken=format_question(candidates) if 2 <= len(candidates) <= MAX_ASK_CANDIDATES else "Which light did you mean?",
            asked_candidates=shown,
        )

    def _handle_open_answer(
        self, text: str, env: LightTurnEnv, open_form: OpenForm, by_clean: Mapping[str, Device],
        store: FormStore, handons: HandOnCounter,
    ) -> LightResponse | None:
        if open_form.asked_field != "targets":
            return self._handle_open_value(text, env, open_form, by_clean, store, handons)
        candidates = tuple(open_form.options.get("targets", {}).keys())
        cand_rooms = {n: r for n in candidates if (d := by_clean.get(n)) and (r := device_room(d, env.device_rooms))}
        if not candidates or (answer := parse_target_answer(text, candidates, candidate_rooms=cand_rooms)) is None:
            return None
        store.clear(env.key)
        if answer == "cancel":
            return LightResponse(kind="done", spoken="Okay, leaving the lights as they are.")
        assert isinstance(answer, tuple)
        chosen = tuple(c for c in answer if c in by_clean)
        if not chosen:
            return self._handon("stale_candidates", handons)
        action = open_form.values.get("action")
        if not isinstance(action, str) or action not in LIGHT_ACTIONS:
            return self._handon("missing_action", handons)
        return self._run_action(
            env, by_clean, handons, action=action, target_names=chosen,
            percent=open_form.values.get("percent"), step=open_form.values.get("step"),
            colour=open_form.values.get("colour"), skip_off=len(chosen) > 1,
        )

    def _handle_open_value(
        self, text: str, env: LightTurnEnv, open_form: OpenForm, by_clean: Mapping[str, Device],
        store: FormStore, handons: HandOnCounter,
    ) -> LightResponse | None:
        parsed_val = parse_value_answer(text, asked_field=open_form.asked_field)
        if parsed_val is None:
            return None
        if isinstance(parsed_val, str):
            store.clear(env.key)
            return LightResponse(kind="done", spoken="Okay, leaving the lights as they are.")
        names = tuple(t for t in open_form.values.get("targets") or () if t in by_clean)
        if not names:
            return None
        action, percent, colour = parsed_val
        store.clear(env.key)
        return self._run_action(env, by_clean, handons, action=action, target_names=names, percent=percent, colour=colour)

    def _resolve_code_targets(
        self, clause: ParsedLightClause, env: LightTurnEnv, screened: ScreenedLights, *, fallback_targets: tuple[str, ...],
    ) -> tuple[str, tuple[str, ...]]:
        by_clean = screened.by_clean
        if clause.scope == "all":
            return ("ok", tuple(by_clean)) if by_clean else ("missing", ())
        if clause.scope == "here":
            if not env.room:
                return ("ask", tuple(by_clean)) if by_clean else ("missing", ())
            in_room = tuple(n for n, d in by_clean.items() if device_room(d, env.device_rooms) == _norm_name(env.room))
            return ("ok", in_room) if in_room else ("missing", ())
        if clause.scope == "unspecified":
            if env.room and (in_room := tuple(n for n, d in by_clean.items() if device_room(d, env.device_rooms) == _norm_name(env.room))):
                return "ok", in_room
            return ("ok", tuple(by_clean)) if len(by_clean) == 1 else (("ask", tuple(by_clean)) if by_clean else ("missing", ()))
        if clause.scope == "last":
            valid = tuple(t for t in fallback_targets if t in by_clean)
            return ("ok", valid) if valid else ("open", ())
        if clause.scope == "named" and clause.target_texts:
            resolved: list[str] = []
            for phrase in clause.target_texts:
                status, names = resolve_exact_code_target(phrase, screened, env.device_rooms)
                if status in ("blocked", "non_light"):
                    return status, ()
                if status == "ambiguous":
                    return ("ask", names) if len(clause.target_texts) == 1 else ("open", ())
                if status == "missing":
                    return "open", ()
                resolved.extend(n for n in names if n not in resolved)
            return ("ok", tuple(resolved)) if resolved else ("missing", ())
        return "open", ()

    def _plan_code_turn(
        self, parsed: ParsedLightTurn, env: LightTurnEnv, screened: ScreenedLights,
        hist: LightHistoryEntry | None, store: FormStore, handons: HandOnCounter, *, allow_ask: bool,
    ) -> list[_PlannedClause] | LightResponse | None:
        fallback = self._last_targets(env, screened, hist)
        plans: list[_PlannedClause] = []
        for clause in parsed.clauses:
            status, names = self._resolve_code_targets(clause, env, screened, fallback_targets=fallback)
            if status == "blocked":
                return self._handon("restricted_target", handons)
            if status == "non_light":
                return self._handon("compound_non_light", handons)
            if status == "missing":
                return self._handon("unknown_target", handons)
            if status == "open":
                return self._handon("no_recent_light_turn", handons) if clause.scope == "last" else None
            if status == "ask":
                if len(parsed.clauses) == 1 and allow_ask:
                    return self._ask_candidates(env, names, {"action": clause.action, "percent": clause.percent, "step": clause.step, "colour": clause.colour}, store)
                return None
            plans.append(_PlannedClause(
                action=clause.action, targets=names, percent=clause.percent, step=clause.step, colour=clause.colour,
                skip_off=clause.scope in ("all", "here") or len(names) > 1, raw_text=clause.raw, had_explicit_verb=clause.has_command_verb,
            ))
            fallback = names
        return plans or None

    def _build_decision_questions(
        self, text: str, screened: ScreenedLights, device_rooms: Mapping[str, str], *, allow_undo: bool,
    ) -> tuple[dict[str, ChoiceQuestion], dict[str, str]]:
        amount_opts = dict(_AMOUNT_CHOICES)
        for m in re.finditer(r"\b(\d{1,3})\b", text):
            if 0 <= (v := int(m.group(1))) <= 100 and str(v) not in amount_opts:
                amount_opts[str(v)] = f"{v} percent brightness."
        questions: dict[str, ChoiceQuestion] = {
            "change_now": ChoiceQuestion("Is the speaker asking to change one or more lights right now?", _CHANGE_NOW_OPTIONS),
            "only_lights": ChoiceQuestion("Is the entire request only about changing lights, or does it also ask for another device or task?", _ONLY_LIGHTS_OPTIONS),
            "amount": ChoiceQuestion("Final target brightness percentage or relative step (if changing from X to Y, pick Y). Choose none if none.", amount_opts),
            "colour_choice": ChoiceQuestion("Final target colour (if changing from X to Y, pick Y). Choose none if no colour change is asked for.", _COLOUR_CHOICES),
        }
        target_map: dict[str, str] = {}
        if self._send_targets:
            light_opts = {**_PER_LIGHT_ACTIONS, **({"undo": "Restore this light to its previous state."} if allow_undo else {})}
            for idx, (name, dev) in enumerate(screened.by_clean.items()):
                room = device_room(dev, device_rooms)
                key = f"target_{idx}"
                target_map[key] = name
                questions[key] = ChoiceQuestion(
                    f"What should happen to '{name}'{f' (in the {room})' if room else ''}? Pick not_meant if excluded (except/but/not/instead of/self-correction) or not meant.",
                    light_opts,
                )
        else:
            action_opts = {n: s.description or s.label for n, s in LIGHT_ACTIONS.items() if n != "undo" or allow_undo}
            questions["action"] = ChoiceQuestion("Which single change to the lights is asked for right now? Choose none if no change is asked for.", action_opts)
        return questions, target_map

    def _plan_decision_turn(
        self, text: str, cleaned: str, env: LightTurnEnv, screened: ScreenedLights,
        hist: LightHistoryEntry | None, store: FormStore, handons: HandOnCounter, *, allow_ask: bool,
    ) -> list[_PlannedClause] | LightResponse:
        if env.decision_client is None or not screened.by_clean:
            return self._handon("not_a_light_request", handons)
        allow_undo = bool(hist is not None and hist.before and hist.undoable)
        questions, target_map = self._build_decision_questions(cleaned, screened, env.device_rooms, allow_undo=allow_undo)
        state: dict[str, Any] = {"utterance": text[:500], "form": LIGHT_FORM.name, **({"room": env.room} if env.room else {})}
        answers = env.decision_client.choose_many(questions, state)
        if not isinstance(answers, Mapping):
            return self._handon("decision_unavailable", handons)
        if answers.get("change_now") == "later":
            return self._handon("timed_or_conditional", handons)
        if answers.get("change_now") != "now":
            return self._handon("not_a_request", handons)
        if answers.get("only_lights") != "only_lights":
            return self._handon("compound_non_light", handons)

        picked_amount = answers.get("amount") if isinstance(answers.get("amount"), str) else None
        picked_colour = answers.get("colour_choice") if isinstance(answers.get("colour_choice"), str) and answers.get("colour_choice") in _COLOUR_CHOICES else None
        excl_m = _EXCLUSION_SPLIT_RE.search(cleaned)
        scope_text = cleaned[: excl_m.start()] if excl_m is not None else cleaned
        if (corr_ms := list(_CORRECTION_WORD_RE.finditer(scope_text))) and (tail := scope_text[corr_ms[-1].end() :].strip(" ,")):
            if any(_light_match_profile(n, d, _singular_set(tail), env.device_rooms)[1] for n, d in screened.by_clean.items()):
                scope_text = tail
        scope_tokens = _singular_set(scope_text)
        per_light: list[tuple[str, str]] = []
        if self._send_targets:
            valid = set(_PER_LIGHT_ACTIONS) - {"not_meant", "unclear"} | ({"undo"} if allow_undo else set())
            for k, n in target_map.items():
                ans = answers.get(k)
                if ans == "unclear":
                    return self._handon("unknown_action", handons)
                if isinstance(ans, str) and ans in valid:
                    per_light.append((n, ans))
                elif ans != "not_meant" and _light_match_profile(n, screened.by_clean[n], scope_tokens, env.device_rooms)[1]:
                    return self._handon("unknown_action", handons)
            if not per_light:
                return self._handon("unknown_target", handons)
        else:
            action = answers.get("action")
            if not isinstance(action, str) or action not in LIGHT_ACTIONS or (action == "undo" and not allow_undo):
                return self._handon("unknown_action", handons)
            if action == "undo":
                return [_PlannedClause(action="undo", targets=(), raw_text=cleaned)]
            picked_exact = self._exact_targets_only(cleaned, env, screened)
            if not picked_exact:
                near = matching_light_candidates(cleaned, screened, env.device_rooms, telling=True)
                ask_vals = {"action": action, "percent": int(picked_amount) if picked_amount and picked_amount.isdigit() else None, "step": None, "colour": picked_colour}
                bare = set(_tokens(cleaned)) - EXTRA_LIGHT_NOUNS - {f"{n}s" for n in EXTRA_LIGHT_NOUNS} - {"the", "my", "our", "all", "turn", "switch", "on", "off", "dim", "brighten"}
                if allow_ask and (2 <= len(near) <= MAX_ASK_CANDIDATES or (not bare and (_singular_set(cleaned) & EXTRA_LIGHT_NOUNS))):
                    return self._ask_candidates(env, near if 2 <= len(near) <= MAX_ASK_CANDIDATES else tuple(screened.by_clean), ask_vals, store)
                return self._handon("unknown_target", handons)
            per_light = [(n, "set" if action == "brightness" else action) for n in picked_exact]

        if any(a == "undo" for _, a in per_light):
            return [_PlannedClause(action="undo", targets=(), raw_text=cleaned)] if all(a == "undo" for _, a in per_light) else self._handon("unknown_action", handons)
        has_set, has_colour = any(a == "set" for _, a in per_light), any(a == "colour" for _, a in per_light)
        amount_text = _without_names(cleaned, screened.by_clean)  # "Half Moon" is a light, not an amount
        if _has_two_values_or_colours(amount_text, need_amount=has_set or bool(picked_amount and picked_amount.isdigit()), need_colour=has_colour or picked_colour is not None):
            return self._handon("multiple_values", handons)

        resolved: dict[str, tuple[str, int | None, int | None, str | None]] = {}
        directions: dict[str, str] = {}
        if not (picked_amount and picked_amount.isdigit()) and (
            _BY_AMOUNT_RE.search(cleaned) or (_PCT_VALUE_RE.search(cleaned) and any(a in ("brighter", "dimmer") for _, a in per_light))
        ):
            return self._handon("amount_not_understood", handons)  # never the usual step in place of the one that was said
        said_number = bool(picked_amount and picked_amount.isdigit())
        if said_number and _LIMIT_RE.search(amount_text):
            return self._handon("amount_not_understood", handons)
        step_m = _STEP_RE.search(amount_text) if said_number else None
        step_dir: str | None = None
        if step_m is not None:
            near_word = step_m.group("a") or step_m.group("b") or step_m.group("c")
            b_hit, d_hit = bool(_BRIGHTER_WORD_RE.search(near_word or amount_text)), bool(_DIMMER_WORD_RE.search(near_word or amount_text))
            step_dir = "brighter" if b_hit and not d_hit else ("dimmer" if d_hit and not b_hit else None)
        elif said_number and _AMOUNT_WORD_RE.search(amount_text) and not _TARGET_RE.search(amount_text):
            return self._handon("amount_not_understood", handons)  # "increase it 10 percent", "dim it 10 percent": by ten, or to ten?
        for name, raw_act in per_light:
            act, pct, stp, col = ("brightness" if raw_act == "set" else raw_act), None, None, None
            if raw_act in ("brighter", "dimmer"):
                directions[name] = raw_act
            if picked_amount in ("bit", "lot") and LIGHT_ACTIONS[act].relative:
                stp = LIGHT_ACTIONS[act].step_bit if picked_amount == "bit" else LIGHT_ACTIONS[act].step_lot
            elif step_m is not None and picked_amount and raw_act in ("brighter", "dimmer", "set") and 1 <= (val := int(picked_amount)) <= 100:
                way = raw_act if raw_act != "set" else step_dir
                if way is None or (step_dir is not None and way != step_dir):
                    return self._handon("wrong_direction", handons)
                act, stp, directions[name] = way, val, way
            elif picked_amount and picked_amount.isdigit() and 0 <= (val := int(picked_amount)) <= 100 and (raw_act == "set" or (not has_set and act in ("on", "brighter", "dimmer"))):
                act, pct = ("off", None) if val == 0 else ("brightness", val)
            if picked_colour is not None and (raw_act == "colour" or (not has_colour and act == "on")):
                act, col = "colour", picked_colour
            resolved[name] = (act, pct, stp, col)

        picked = tuple(resolved)
        if _has_two_actions_for_same_light(cleaned, resolved):
            return self._handon("multiple_actions", handons)
        one_meta = next(iter(set(resolved.values()))) if len(set(resolved.values())) == 1 else None
        ask_vals = {"action": one_meta[0], "percent": one_meta[1], "step": one_meta[2], "colour": one_meta[3]} if one_meta else {}
        inc_text = cleaned[: excl_m.start()].strip() if excl_m is not None else cleaned
        inc_tokens = _singular_set(inc_text)
        exc_tokens = _singular_set(cleaned[excl_m.end() :]) if excl_m is not None else frozenset()
        has_excl_or_corr = bool(excl_m is not None or _CORRECTION_WORD_RE.search(cleaned))
        in_here_all = bool(env.room and _HERE_SCOPE_RE.search(inc_text) and all(device_room(screened.by_clean[n], env.device_rooms) == _norm_name(env.room) for n in picked))
        unpicked = set(screened.by_clean) - set(picked)
        if excl_m is not None and not unpicked and len(screened.by_clean) > 1:
            return self._handon("exception_not_understood", handons)  # something was to be left out, and nothing is
        covers_all_or_except = (
            set(picked) == set(screened.by_clean)
            or (
                excl_m is not None
                and bool(unpicked)
                and all(_is_excluded_pick(n, screened.by_clean[n], inc_tokens, exc_tokens, env.device_rooms) for n in unpicked)
            )
        )
        if len(screened.by_clean) > 1 and covers_all_or_except:
            shape_check = parse_light_turn(inc_text if excl_m is not None else text, has_history=False, known_names=tuple(screened.by_clean))
            is_wh_shape = (
                (isinstance(shape_check, ParsedLightTurn) and len(shape_check.clauses) == 1 and shape_check.clauses[0].scope == "all")
                or (excl_m is not None and bool(_WHOLE_HOUSE_RE.search(inc_text)))
            )
            is_here_shape = in_here_all or (
                isinstance(shape_check, ParsedLightTurn) and len(shape_check.clauses) == 1 and shape_check.clauses[0].scope == "here"
                and bool(env.room) and all(device_room(screened.by_clean[n], env.device_rooms) == _norm_name(env.room) for n in picked)
            )
            all_named = all(bool(_light_match_profile(n, screened.by_clean[n], scope_tokens, env.device_rooms)[1]) for n in picked)
            if not (is_wh_shape or is_here_shape or all_named):
                return self._handon("ungrounded_pick", handons)
        if not has_excl_or_corr and not in_here_all and (misfit := misfit_description((cleaned,), screened, env.device_rooms)):
            near = matching_light_candidates(cleaned, screened, env.device_rooms, telling=True)
            if misfit == "unknown_place" and one_meta and 2 <= len(near) <= MAX_ASK_CANDIDATES and allow_ask:
                return self._ask_candidates(env, near, ask_vals, store)
            if near or misfit != "unknown_place" or set(picked) == set(screened.by_clean):
                return self._handon(misfit, handons)

        g_status, g_names = ground_picked_targets(cleaned, picked, screened, env.device_rooms, room=env.room)
        if g_status == "blocked":
            return self._handon("restricted_target", handons)
        if g_status == "ambiguous":
            return self._ask_candidates(env, g_names, ask_vals, store) if (one_meta and 2 <= len(g_names) <= MAX_ASK_CANDIDATES and allow_ask) else self._handon("ungrounded_pick", handons)
        if g_status == "ungrounded":
            return self._handon("ungrounded_pick", handons)

        low_cleaned = cleaned.lower()

        def _mention_pos(light_name: str) -> int:
            norm = _norm_name(light_name)
            if (pos := low_cleaned.find(norm)) >= 0:
                return pos
            hits = [low_cleaned.find(w) for w in _singular_set(light_name) - EXTRA_LIGHT_NOUNS if w and low_cleaned.find(w) >= 0]
            return max(hits) if hits else len(low_cleaned)

        grouped: dict[tuple[str, int | None, int | None, str | None, str | None], list[str]] = {}
        for name in sorted(g_names, key=_mention_pos):
            grouped.setdefault((*resolved[name], directions.get(name)), []).append(name)
        if len(grouped) > 2:
            return self._handon("too_many_clauses", handons)
        plans: list[_PlannedClause] = []
        had_verb = len(grouped) == 1 and bool(re.match(r"^(?:turn|switch|power|flip|flick|put|pop|snap|dim|brighten|make|set|change|warm|cool|lower|raise)\b", cleaned, re.IGNORECASE))
        for (act, pct, stp, col, c_dir), names in grouped.items():
            spec = LIGHT_ACTIONS[act]
            if (spec.needs_colour and col is None) or (spec.needs_percent and pct is None):
                if len(grouped) > 1:
                    return self._handon("missing_value", handons)
                if not any(spec.needs_cap in screened.by_clean[n].can for n in names):
                    return LightResponse(kind="unsupported", spoken=unsupported_phrase(act, names))
                if not allow_ask:
                    return self._handon("missing_value", handons)
                store.put(env.key, OpenForm(form_name=LIGHT_FORM.name, values={"action": act, "targets": names}, asked_field="colour" if spec.needs_colour else "percent", expires_at=self._clock() + OPEN_FORM_TTL_S))
                who = format_name_list(names)
                return LightResponse(kind="ask", spoken=f"Which colour for {who}?" if spec.needs_colour else f"How bright should I make {who}, in percent?")
            plans.append(_PlannedClause(action=act, targets=tuple(names), percent=pct, step=stp, colour=col, skip_off=len(names) > 1 or bool(_WHOLE_HOUSE_RE.search(cleaned) or _HERE_SCOPE_RE.search(cleaned)), raw_text=cleaned, had_explicit_verb=had_verb, direction=c_dir))
        return plans

    @staticmethod
    def _exact_targets_only(cleaned: str, env: LightTurnEnv, screened: ScreenedLights) -> tuple[str, ...]:
        if _HERE_SCOPE_RE.search(cleaned) and env.room:
            return tuple(n for n, d in screened.by_clean.items() if device_room(d, env.device_rooms) == _norm_name(env.room))
        if _WHOLE_HOUSE_RE.search(cleaned) and not _EXCLUSION_SPLIT_RE.search(cleaned):
            return tuple(screened.by_clean)
        near = matching_light_candidates(cleaned, screened, env.device_rooms, telling=True)
        return near if len(near) == 1 else ()

    def _handle_follow_up(
        self, fu: FollowUpRequest, env: LightTurnEnv, screened: ScreenedLights,
        hist: LightHistoryEntry | None, store: FormStore, handons: HandOnCounter,
    ) -> LightResponse:
        if hist is None:
            return self._handon("no_recent_light_turn", handons)
        if fu.kind == "undo":
            return self._run_undo(env, screened.by_clean, hist) if hist.undoable else self._handon("no_recent_light_turn", handons)
        if fu.kind == "back":
            targets = tuple(t for t in hist.targets if t in screened.by_clean)
            return self._run_action(env, screened.by_clean, handons, action="on" if fu.turn_on else "off", target_names=targets) if targets else self._handon("no_recent_targets", handons)
        if fu.kind == "more":
            spec = LIGHT_ACTIONS.get(hist.action)
            if spec is None or not spec.relative:
                return self._handon("last_action_not_relative", handons)
            step = spec.step_bit if fu.step_kind == "bit" else (spec.step_lot if fu.step_kind == "lot" else spec.default_step)
            targets = tuple(t for t in hist.targets if t in screened.by_clean)
            return self._run_action(env, screened.by_clean, handons, action=hist.action, target_names=targets, step=step) if targets else self._handon("no_recent_targets", handons)
        if fu.kind == "percent" and fu.percent is not None:
            targets = tuple(t for t in hist.targets if t in screened.by_clean)
            return self._run_action(env, screened.by_clean, handons, action="brightness", target_names=targets, percent=fu.percent) if targets else self._handon("no_recent_targets", handons)
        if fu.kind == "also" and fu.target_texts:
            added: list[str] = []
            for phrase in fu.target_texts:
                status, names = resolve_exact_code_target(phrase, screened, env.device_rooms, allow_bare_room=True)
                if status == "blocked":
                    return self._handon("restricted_target", handons)
                if status == "non_light":
                    return self._handon("compound_non_light", handons)
                if status == "ambiguous":
                    return self._ask_candidates(env, names, {"action": hist.action, "percent": hist.percent, "step": hist.step, "colour": hist.colour}, store)
                if status == "missing":
                    return self._handon("unknown_target", handons)
                added.extend(names)
            if not added:
                return self._handon("unknown_target", handons)
            resp = self._run_action(env, screened.by_clean, handons, action=hist.action, target_names=tuple(added), percent=hist.percent, step=hist.step, colour=hist.colour)
            if resp.kind in ("done", "partial") and (latest := self.history.get(env.key)) is not None:
                self.history.put(env.key, LightHistoryEntry(
                    action=hist.action, targets=tuple(dict.fromkeys([*hist.targets, *latest.targets])),
                    percent=hist.percent, step=hist.step, colour=hist.colour,
                    before=tuple({s.entity_id: s for s in (*(hist.before if hist.undoable else ()), *latest.before)}.values()),
                ))
            return resp
        return self._handon("missing_target" if fu.kind == "also" else "unknown_followup", handons)

    def _execute_plans(
        self, plans: list[_PlannedClause], env: LightTurnEnv, screened: ScreenedLights,
        hist: LightHistoryEntry | None, handons: HandOnCounter,
    ) -> LightResponse:
        spoken_parts: list[str] = []
        all_sent: list[str] = []
        kinds: list[str] = []
        combined_before: dict[str, LightSnapshot] = {}
        combined_targets: list[str] = []
        last_meta: tuple[str, int | None, int | None, str | None] = ("", None, None, None)

        started = time.perf_counter()
        for idx, plan in enumerate(plans):
            if plan.action == "undo":
                return self._run_undo(env, screened.by_clean, hist) if hist is not None else self._handon("no_recent_light_turn", handons)
            clause_env = (
                env if env.remaining_s is None
                else replace(env, remaining_s=max(0.05, env.remaining_s - (time.perf_counter() - started) - 0.06 * (len(plans) - 1 - idx)))
            )
            resp = self._run_action(
                clause_env, screened.by_clean, handons, action=plan.action, target_names=plan.targets,
                percent=plan.percent, step=plan.step, colour=plan.colour, skip_off=plan.skip_off, direction=plan.direction,
            )
            if resp.kind == "handon" and len(plans) == 1:
                return resp
            missed = resp.kind == "done" and _missed_value(plan.raw_text, plan.action, plan.targets, env.device_rooms, percent=plan.percent, colour=plan.colour, had_explicit_verb=plan.had_explicit_verb)
            kinds.append("partial" if missed else resp.kind)
            all_sent.extend(resp.requests_sent)
            if resp.spoken:
                spoken_parts.append(resp.spoken)
            if missed:
                spoken_parts.append(MISSED_VALUE)
            if resp.spoken.startswith("Something I'm not allowed to change"):
                return LightResponse(kind="failed", spoken=" ".join(spoken_parts), requests_sent=tuple(all_sent))
            if resp.kind in ("done", "partial") and (latest := self.history.get(env.key)) is not None:
                last_meta = (latest.action, latest.percent, latest.step, latest.colour)
                for snap in latest.before:
                    combined_before.setdefault(snap.entity_id, snap)
                combined_targets.extend(t for t in latest.targets if t not in combined_targets)

        if len(plans) > 1 and combined_targets:
            self.history.put(env.key, LightHistoryEntry(
                action=last_meta[0], targets=tuple(combined_targets), percent=last_meta[1],
                step=last_meta[2], colour=last_meta[3], before=tuple(combined_before.values()),
            ))
        overall = "done" if all(k == "done" for k in kinds) else ("partial" if any(k in ("done", "partial") for k in kinds) else ("unsupported" if all(k == "unsupported" for k in kinds) else "failed"))
        return LightResponse(kind=overall, spoken=" ".join(spoken_parts), requests_sent=tuple(all_sent))

    def handle_open(self, text: str, env: LightTurnEnv, *, store: FormStore | None = None, handons: HandOnCounter | None = None) -> LightResponse | None:
        active_store, active_handons = store or self.form_store, handons or self.handons
        existing = active_store.get(env.key)
        if existing is None or existing.form_name != LIGHT_FORM.name:
            return None
        cands = tuple(existing.options.get("targets", {}).keys())
        if existing.asked_field == "targets" and _is_full_light_request(text, cands):
            return None
        screened = safe_lights_for_turn(env.devices, env.screening_names, allowed_rooms=env.allowed_rooms, device_rooms=env.device_rooms)
        before = self._recall(env.key, active_store)
        reply = self._handle_open_answer(text, env, existing, screened.by_clean, active_store, active_handons)
        self._stamp(env.key, active_store, before)
        return reply

    def handle(self, text: str, env: LightTurnEnv, *, store: FormStore | None = None, handons: HandOnCounter | None = None) -> LightResponse:
        active_store, active_handons = store or self.form_store, handons or self.handons
        before = self._recall(env.key, active_store)
        resp = self._handle(text, env, active_store, active_handons)
        self._stamp(env.key, active_store, before)
        return resp

    def _handle(self, text: str, env: LightTurnEnv, active_store: FormStore, active_handons: HandOnCounter) -> LightResponse:
        screened = safe_lights_for_turn(env.devices, env.screening_names, allowed_rooms=env.allowed_rooms, device_rooms=env.device_rooms)
        existing = active_store.get(env.key)
        cands = tuple(existing.options.get("targets", {}).keys()) if existing is not None else ()
        if existing is not None and existing.form_name == LIGHT_FORM.name and (existing.asked_field != "targets" or not _is_full_light_request(text, cands)):
            if (reply := self._handle_open_answer(text, env, existing, screened.by_clean, active_store, active_handons)) is not None:
                return reply

        cleaned, refusal = screen_utterance(text)
        if refusal is not None:
            return self._handon(refusal.reason, active_handons)
        hist = self._recent(env)
        if hist is None and active_store.turns(env.key) and (last := self.history.get(env.key)) is not None and last.undoable:
            # The host counts turns and none since changed anything: talk moved off the lights, "undo that" still means them.
            asked = parse_light_turn(text, has_history=True, known_names=tuple(screened.by_clean))
            if isinstance(asked, ParsedLightTurn) and asked.follow_up is not None and asked.follow_up.kind == "undo":
                hist = last
        parsed = parse_light_turn(text, has_history=(hist is not None), known_names=tuple(screened.by_clean))
        if isinstance(parsed, ParsedLightTurn):
            if parsed.follow_up is not None:
                return self._handle_follow_up(parsed.follow_up, env, screened, hist, active_store, active_handons)
            code_plan = self._plan_code_turn(parsed, env, screened, hist, active_store, active_handons, allow_ask=True)
            if isinstance(code_plan, LightResponse):
                return code_plan
            if isinstance(code_plan, list):
                return self._execute_plans(code_plan, env, screened, hist, active_handons)
            if env.decision_client is None:
                return self._handon("needs_decision" if env.model_follows else "not_a_light_request", active_handons)
        elif parsed.reason in _HARD_HANDON_REASONS or env.decision_client is None:
            return self._handon(parsed.reason, active_handons)

        dec_plan = self._plan_decision_turn(text, cleaned, env, screened, hist, active_store, active_handons, allow_ask=True)
        return dec_plan if isinstance(dec_plan, LightResponse) else self._execute_plans(dec_plan, env, screened, hist, active_handons)


def _claims_light_compound(text: str) -> bool:
    cleaned, refusal = screen_utterance(text)
    if refusal is not None or (_word_stems(cleaned) & _NON_LIGHT_NOUNS):
        return False
    parts = [p.strip() for p in _COMPOUND_PART_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) != 2:
        return False
    first_has_light = bool(_singular_set(parts[0]) & EXTRA_LIGHT_NOUNS)
    second_has_light = bool(_singular_set(parts[1]) & EXTRA_LIGHT_NOUNS) or bool(re.search(r"\btoo$", parts[1], re.IGNORECASE))
    return first_has_light and second_has_light


def _is_full_light_request(text: str, candidates: tuple[str, ...] = ()) -> bool:
    if not (toks := _tokens(strip_polite(text)[0])) or (candidates and " ".join(toks) in {_norm_name(c) for c in candidates}):
        return False
    if toks[0] in ("on", "off") or toks[-1] in ("on", "off"):
        return True
    parsed = parse_light_turn(text, has_history=False)
    return isinstance(parsed, ParsedLightTurn) and any(c.has_command_verb or c.scope != "unspecified" for c in parsed.clauses)


def _unwrap_dispatch(dispatch: Callable[[Mapping[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
    return lambda args: (res.value if res.value is not None else res.reason) if isinstance(res := dispatch(args), SkillResult) else res


def _response_to_outcome(resp: LightResponse, store: FormStore, key: FormKey) -> FormTurnOutcome:
    if resp.kind == "handon":
        return HandOn(resp.handon_reason or "unfilled")
    if resp.kind == "ask":
        return Ask(question=resp.spoken, form=store.get(key) or OpenForm(form_name="lights", values={}))
    return Executed(spoken=resp.spoken, changed=resp.kind in ("done", "partial") and bool(resp.requests_sent), failed=resp.kind in ("failed", "partial"), must_hear=resp.kind in ("failed", "partial", "unsupported"))


def _env_from_call(call: FormTurnCall, *, dispatch: Callable[[dict[str, Any]], Any]) -> LightTurnEnv:
    offered, extra = call.ctx.offered, call.ctx.extra
    if not extra.get("devices") and callable(refresh := extra.get("refresh")) and isinstance(parse_light_turn(call.text), ParsedLightTurn):
        offered, extra = cast(tuple[tuple[tuple[str, str], ...], Mapping[str, Any]], refresh())
    raw_rooms, raw_allowed, raw_read, raw_about, raw_rem = extra.get("device_rooms"), extra.get("allowed_rooms"), extra.get("read_state"), extra.get("just_about"), extra.get("remaining_s")
    return LightTurnEnv(
        key=call.ctx.key, devices=tuple(d for d in extra.get("devices", ()) if isinstance(d, Device)),
        screening_names=offered, dispatch=dispatch, room=call.ctx.room,
        allowed_rooms=frozenset(raw_allowed) if isinstance(raw_allowed, (set, frozenset)) else None,
        device_rooms=raw_rooms if isinstance(raw_rooms, Mapping) else {},
        read_state=cast(Callable[[str], Mapping[str, Any] | None], raw_read) if callable(raw_read) else None,
        decision_client=call.decision_client, just_about=raw_about if isinstance(raw_about, tuple) else None,
        remaining_s=float(raw_rem) if isinstance(raw_rem, (int, float)) and not isinstance(raw_rem, bool) else None,
        model_follows=bool(extra.get("model_follows", False)),
    )


def make_light_form(handler: LightSkill | None = None, *, send_targets: bool = True) -> Form:
    active = handler if handler is not None else LightSkill(send_targets=send_targets)

    def _run_turn(call: FormTurnCall) -> FormTurnOutcome | None:
        env = _env_from_call(call, dispatch=_unwrap_dispatch(call.dispatch))
        resp = active.handle_open(call.text, env, store=call.store, handons=call.handons) if call.open_only else active.handle(call.text, env, store=call.store, handons=call.handons)
        return None if resp is None else _response_to_outcome(resp, call.store, call.ctx.key)

    return Form(
        name="lights", fields=_LIGHT_FIELDS, allow_chat_model=False, run_turn=_run_turn,
        is_full_request=_is_full_light_request, claims_compound=_claims_light_compound,
    )


def speak_lights_skill_result(result: SkillResult) -> str:
    return result.value.strip() if result.status is SkillStatus.OK and isinstance(result.value, str) and result.value.strip() else speak_tool_result(result)


def make_lights_skill(handler: LightSkill | None = None, *, form: Form | None = None, send_targets: bool = True) -> Skill:
    return Skill(
        name="lights", tool=HOME_TOOL,
        description="Everything about changing the lights of this home: on, off, brightness, colour, warmer, cooler, undo, one light "
                    "or many, too dark or too bright in a room.",
        examples=("turn on the kitchen light", "dim the office lamp to 30 percent", "make the den spots warmer", "set the lights in here to blue"),
        read_args=lambda _t: None, run=None, speak=speak_lights_skill_result, cap=Cap.DEVICE_CONTROL,
        changes=True, egress=False, allow_private=False, allow_guest=False, allow_child=False,
        form=form if form is not None else make_light_form(handler, send_targets=send_targets), retry_on_miss=False,
        llm=SkillLlm.SOMETIMES, decision_model=True,
    )


LIGHT_FORM = make_light_form()
LIGHTS_SKILL = make_lights_skill(form=LIGHT_FORM)
