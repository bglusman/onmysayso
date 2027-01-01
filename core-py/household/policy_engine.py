"""Policy engine interface, strict boundary codecs, fail-closed fallbacks, and per-brain dispatcher."""

from __future__ import annotations

import dataclasses
import logging
import time
import types
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Union, cast, get_args, get_origin, get_type_hints, overload

from onmysayso_tools.skill_spec import OFFER_REASON_RANK
from onmysayso_voice.speakerid.access import Cap, DeviceProfile

from household.authority import ProfileName
from household.decisions import (
    AskFirstFacts, AskFirstResult, CarriedYesFacts, CarriedYesOutcome, DecisionName, DecisionResult, DecisionStatus,
    HostedAllowedFacts, HostedAllowedOutcome, HostedVoiceFacts, HostedVoiceOutcome, MemoryKeepFacts, MemoryKeepOutcome, MemoryReadsFacts, MemoryReadsOutcome,
    MemoryStartFacts, MemoryStartOutcome, MemoryVisibilityFacts, MemoryVisibilityOutcome, MistakeCaptureFacts,
    MistakeCaptureOutcome, ModelRouteFacts,
    ModelRouteOutcome, OpenQuestionFacts, OpenQuestionOutcome, PrivateWarningKind,
    SkillChoiceFacts, SkillChoiceOutcome, SttHintsFacts, SttHintsOutcome, TurnAccessFacts, TurnAccessOutcome,
    UnsureWakeFacts, UnsureWakeResult,
    decide, decide_model_route, unwrap_decision,
)

log = logging.getLogger(__name__)
PlainDict = dict[str, Any]
DelegateFn = Callable[[str, PlainDict | None], PlainDict]
FieldSpec = Literal["bool", "bool?", "int", "str", "str?", "caps", "str_list", "reason_map"] | frozenset[str]
_OFFER_REASONS = frozenset(OFFER_REASON_RANK)

_CAPS_BY_NAME: dict[str, Cap] = {c.name.lower(): c for c in Cap if c.name}
_VOCABS: dict[str, frozenset[str]] = {
    "profile": frozenset(p.value for p in ProfileName),
    "device_profile": frozenset(d.value for d in DeviceProfile),
    "private_warning_kind": frozenset(w.value for w in PrivateWarningKind),
}
_ASK_FIRST_MODES = frozenset(("none", "ask", "explain"))
_UNSURE_WAKE_MODES = frozenset(("ask", "silent", "answer"))
_MAX_DEPTH, _MAX_NODES = 8, 256
_TIMEOUT_WARN_INTERVAL_S = 60.0


class PolicyTimeoutError(TimeoutError):
    """Raised when a policy exceeds its processor-time or elapsed-time limit."""

    def __init__(self, message: str, *, limit: Literal["cpu", "wall"]) -> None:
        super().__init__(message)
        self.limit = limit


@dataclass(frozen=True)
class PolicyLimits:
    """Resource and delegation bounds enforced on non-builtin policy engines."""

    timeout_ms: int = 20
    max_steps: int = 50_000
    max_memory_kb: int = 1024
    max_delegate_depth: int = 4
    wall_ms: int = 500

    def __post_init__(self) -> None:
        if (
            self.timeout_ms <= 0 or self.wall_ms <= 0
            or self.max_steps <= 0 or self.max_memory_kb <= 0 or self.max_delegate_depth < 0
        ):
            raise ValueError("policy limits must be positive (max_delegate_depth >= 0)")


class CompiledPolicy(Protocol):
    def __call__(self, facts: PlainDict, delegate: DelegateFn) -> PlainDict: ...


class PolicyEngine(Protocol):
    name: str
    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> CompiledPolicy: ...


@dataclass(frozen=True)
class PolicySpec:
    """Configured policy entry for one decision."""

    engine: str = "builtin"
    source: str = ""
    delegates: tuple[str, ...] = ()


@dataclass(frozen=True)
class _DecisionSchema:
    facts_type: type[Any]
    in_fields: Mapping[str, FieldSpec]
    out_type: type[Any] | None
    out_fields: Mapping[str, FieldSpec]
    fallback: Callable[[Any], Any]
    builtin: Callable[[Any], Any] | None = None


def _field_spec(name: str, hint: Any) -> FieldSpec:
    origin = get_origin(hint)
    if origin is Literal:
        return frozenset(str(a) for a in get_args(hint))
    if origin in (types.UnionType, Union):
        args = [a for a in get_args(hint) if a is not type(None)]
        if len(args) == 1 and args[0] in (bool, str):
            return "bool?" if args[0] is bool else "str?"
    if origin is tuple and get_args(hint) == (str, ...):
        return "str_list"
    if origin is Mapping and name == "reasons" and get_args(hint) == (str, str):
        return "reason_map"
    if hint is bool:
        return "bool"
    if hint is int and name in ("caps", "speaker_caps"):
        return "caps"
    if hint is int:
        return "int"
    if hint is str:
        return _VOCABS.get(name, "str")
    raise TypeError(f"unsupported schema field {name}: {hint!r}")


def _fields_for(cls: type[Any]) -> dict[str, FieldSpec]:
    hints = get_type_hints(cls)
    return {f.name: _field_spec(f.name, hints[f.name]) for f in dataclasses.fields(cls)}


def _encode_caps(bits: int) -> list[str]:
    return sorted(name for name, cap in _CAPS_BY_NAME.items() if bits & cap.value)


def _decode_caps(val: Any) -> int:
    if not isinstance(val, list):
        raise TypeError("caps must be a list of names")
    bits = 0
    for item in cast(list[Any], val):
        if type(item) is not str or item not in _CAPS_BY_NAME:
            raise ValueError("unknown capability name")
        bits |= _CAPS_BY_NAME[item].value
    return bits


def _copy_plain(val: Any, *, depth: int, seen: set[int], budget: list[int]) -> Any:
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_DEPTH:
        raise ValueError("plain value exceeds bounds")
    if val is None or type(val) in (bool, int, str):
        return val
    obj_id = id(cast(object, val))
    if obj_id in seen:
        raise ValueError("plain value contains cycle")
    seen.add(obj_id)
    try:
        if isinstance(val, list):
            return [_copy_plain(x, depth=depth + 1, seen=seen, budget=budget) for x in cast(list[Any], val)]
        if isinstance(val, Mapping):
            out: PlainDict = {}
            for k, v in cast(Mapping[Any, Any], val).items():
                if type(k) is not str:
                    raise TypeError("mapping keys must be str")
                out[k] = _copy_plain(v, depth=depth + 1, seen=seen, budget=budget)
            return out
    finally:
        seen.remove(obj_id)
    raise TypeError(f"unsupported plain value type {type(val).__name__}")


def _plain_map(raw: Any) -> PlainDict:
    if not isinstance(raw, Mapping):
        raise TypeError("policy boundary requires a mapping")
    return cast(PlainDict, _copy_plain(raw, depth=0, seen=set(), budget=[_MAX_NODES]))


def _encode(obj: Any, schema: Mapping[str, FieldSpec]) -> PlainDict:
    out: PlainDict = {}
    for f in dataclasses.fields(obj):
        v, spec = getattr(obj, f.name), schema[f.name]
        out[f.name] = _encode_caps(v) if spec == "caps" else list(v) if spec == "str_list" else dict(v) if spec == "reason_map" else v
    return out


def _decode(raw: PlainDict, schema: Mapping[str, FieldSpec], *, allow_missing_nullable: bool = False) -> PlainDict:
    if set(raw) - set(schema):
        raise ValueError("policy mapping keys do not match schema")
    out: PlainDict = {}
    for k, spec in schema.items():
        if k not in raw:
            if allow_missing_nullable and spec in ("bool?", "str?"):
                out[k] = None
                continue
            raise ValueError("policy mapping keys do not match schema")
        v = raw[k]
        if spec == "caps":
            v = _decode_caps(v)
        elif spec == "str_list":
            if not isinstance(v, list) or not all(type(x) is str for x in cast(list[Any], v)):
                raise TypeError(f"{k} must be a list of str")
            v = tuple(cast(list[str], v))
        elif spec == "reason_map":
            if v == []:  # empty Lua table at depth > 0 decodes as []
                v = {}
            elif not isinstance(v, dict):
                raise TypeError(f"{k} must be a map of str to offer reason")
            else:
                for rk, rv in cast(dict[Any, Any], v).items():
                    if type(rk) is not str or type(rv) is not str or rv not in _OFFER_REASONS:
                        raise ValueError(f"{k} entries must map str to closed offer reason")
                v = dict(cast(dict[str, str], v))
        elif spec == "int":
            if type(v) is not int:
                raise TypeError(f"{k} must be int")
        elif spec in ("bool", "str"):
            if type(v) is not (bool if spec == "bool" else str):
                raise TypeError(f"{k} must be {spec}")
        elif spec in ("bool?", "str?"):
            if v is not None and type(v) is not (bool if spec == "bool?" else str):
                raise TypeError(f"{k} must be {spec}")
        elif type(v) is not str or v not in spec:
            raise ValueError(f"{k} not in closed vocabulary")
        out[k] = v
    return out


_TURN_ACCESS_FALLBACK = TurnAccessOutcome(
    profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
    device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
)
_MODEL_ROUTE_FALLBACK = ModelRouteOutcome(
    use_hosted=False, private_model_available=False, viewer_local=False,
    prompt_is_hosted=True, private_warning_kind=PrivateWarningKind.NOT_KEPT.value,
)


def _schema(facts: type[Any], out: type[Any] | None, fallback: Callable[[Any], Any],
            out_fields: Mapping[str, FieldSpec] | None = None) -> _DecisionSchema:
    return _DecisionSchema(facts, _fields_for(facts), out,
                           _fields_for(out) if out is not None else (out_fields or {}), fallback)


_SCHEMAS: dict[DecisionName, _DecisionSchema] = {
    "turn_access": _schema(TurnAccessFacts, TurnAccessOutcome, lambda _: _TURN_ACCESS_FALLBACK),
    "hosted_allowed": _schema(HostedAllowedFacts, HostedAllowedOutcome, lambda _: HostedAllowedOutcome(allowed=False)),
    "hosted_voice": _schema(HostedVoiceFacts, HostedVoiceOutcome, lambda _: HostedVoiceOutcome(allowed=False)),
    "model_route": _schema(ModelRouteFacts, ModelRouteOutcome, lambda _: _MODEL_ROUTE_FALLBACK),
    "memory_reads": _schema(MemoryReadsFacts, MemoryReadsOutcome,
                            lambda _: MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True)),
    "memory_visibility": _schema(MemoryVisibilityFacts, MemoryVisibilityOutcome,
                                 lambda _: MemoryVisibilityOutcome(visibility="person")),
    "memory_start": _schema(MemoryStartFacts, MemoryStartOutcome,
                            lambda _: MemoryStartOutcome(storable=False, keeps_all=False, start_trace=False)),
    "memory_keep": _schema(MemoryKeepFacts, MemoryKeepOutcome,
                           lambda _: MemoryKeepOutcome(may_log=False, zone_refuses=True,
                                                       write_request_log=False, append_memory=False)),
    "ask_first": _schema(AskFirstFacts, None, lambda _: "none", {"mode": _ASK_FIRST_MODES}),
    "open_question": _schema(OpenQuestionFacts, OpenQuestionOutcome, lambda _: OpenQuestionOutcome(allow=False)),
    "unsure_wake": _schema(UnsureWakeFacts, None, lambda _: "silent", {"mode": _UNSURE_WAKE_MODES}),
    "skill_choice": _schema(SkillChoiceFacts, SkillChoiceOutcome, lambda _: SkillChoiceOutcome(choice="ask")),
    "carried_yes": _schema(CarriedYesFacts, CarriedYesOutcome, lambda _: CarriedYesOutcome(allow=False)),
    "stt_hints": _schema(
        SttHintsFacts,
        SttHintsOutcome,
        lambda _: SttHintsOutcome(send_household=False, send_names=False, send_private=False, send_unknown_names=False),
    ),
    "mistake_capture": _schema(MistakeCaptureFacts, MistakeCaptureOutcome,
                               lambda _: MistakeCaptureOutcome(mode="none", daily_limit=0)),
}


def _register_extra_decisions() -> dict[str, _DecisionSchema]:
    """Load tool-owned policy decisions generically so the core policy engine names no skill."""
    from onmysayso_tools.tools import tool_decisions

    out: dict[str, _DecisionSchema] = {}
    for td in tool_decisions():
        out[td.name] = _DecisionSchema(
            td.facts_type, _fields_for(td.facts_type), td.out_type, _fields_for(td.out_type), td.fallback, builtin=td.builtin,
        )
    return out


_ALL_SCHEMAS: dict[str, _DecisionSchema] = {**_SCHEMAS, **_register_extra_decisions()}


def _encode_outcome(spec: _DecisionSchema, outcome: Any) -> PlainDict:
    return {"mode": outcome} if spec.out_type is None else _encode(outcome, spec.out_fields)


def _validate_result(name: str, raw: Any, *, facts: Any = None) -> DecisionResult[Any]:
    """Shape, types and vocabularies only: which answers are allowed is the household's policy, not a ceiling set here."""
    spec, plain = _ALL_SCHEMAS[name], _plain_map(raw)
    status = plain.get("status", DecisionStatus.DECIDED.value)
    if type(status) is not str or status not in (DecisionStatus.DECIDED.value, DecisionStatus.NEEDS_CONFIRMATION.value):
        raise ValueError("invalid decision status")
    if status == DecisionStatus.NEEDS_CONFIRMATION.value:
        if set(plain) - {"status", "confirmation_reason"}:
            raise ValueError("unexpected keys on needs_confirmation result")
        reason = plain.get("confirmation_reason")
        if reason is not None and type(reason) is not str:
            raise ValueError("confirmation_reason must be str")
        return DecisionResult(status=DecisionStatus.NEEDS_CONFIRMATION, value=None, confirmation_reason=reason)
    decoded = _decode({k: v for k, v in plain.items() if k != "status"}, spec.out_fields)
    value = decoded["mode"] if spec.out_type is None else spec.out_type(**decoded)
    if name == "skill_choice" and isinstance(value, SkillChoiceOutcome):
        if not value.choice or (
            isinstance(facts, SkillChoiceFacts)
            and value.choice != "ask"
            and (value.choice not in facts.reasons or facts.reasons[value.choice] == "similar")
        ):
            raise ValueError("skill_choice may only pick an offered non-similar skill or 'ask'")
    if name == "mistake_capture" and isinstance(value, MistakeCaptureOutcome) and value.daily_limit < 0:
        raise ValueError("mistake_capture daily_limit must be >= 0")
    return DecisionResult(status=DecisionStatus.DECIDED, value=value)


def _check_cycles(edges: Mapping[str, tuple[str, ...]]) -> None:
    state: dict[str, int] = {}

    def visit(node: str) -> None:
        if (mark := state.get(node, 0)) == 1:
            raise ValueError(f"delegation cycle involving {node!r}")
        if mark == 2:
            return
        state[node] = 1
        for nxt in edges.get(node, ()):
            visit(nxt)
        state[node] = 2

    for start in edges:
        visit(start)


class BuiltinPolicyEngine:
    """Engine wrapping the built-in Python rules in ``household.decisions``."""

    name: str = "builtin"

    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> CompiledPolicy:
        del source, limits
        decision_name = cast(DecisionName, name)
        spec = _ALL_SCHEMAS.get(decision_name)
        if spec is None:
            raise ValueError(f"unknown decision {name!r}")

        def _run(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
            typed = spec.facts_type(**_decode(_plain_map(facts), spec.in_fields, allow_missing_nullable=True))
            if spec.builtin is not None:
                res: DecisionResult[Any] = DecisionResult(status=DecisionStatus.DECIDED, value=spec.builtin(typed))
            elif decision_name == "model_route":
                assert isinstance(typed, ModelRouteFacts)
                res = decide_model_route(
                    typed,
                    hosted_fn=lambda hf: _validate_result(
                        "hosted_allowed", delegate("hosted_allowed", _encode(hf, _SCHEMAS["hosted_allowed"].in_fields))
                    ),
                )
            else:
                res = cast(DecisionResult[Any], decide(decision_name, typed))
            return _encode_outcome(spec, unwrap_decision(res))

        return _run


class _BuiltinError(BaseException):
    """Sentinel wrapper so built-in rule errors propagate past script error fallbacks."""

    def __init__(self, cause: Exception) -> None:
        super().__init__(cause)
        self.cause = cause


DECISION_NAMES: frozenset[str] = frozenset(_ALL_SCHEMAS)


def validate_policies(
    policies: Mapping[str, PolicySpec] | None,
    *,
    available_engines: Collection[str] = ("builtin",),
) -> dict[str, PolicySpec]:
    """Validate decision names, engine availability, delegate targets, and delegation cycles."""
    raw = policies or {}
    if unknown := set(raw) - DECISION_NAMES:
        raise ValueError(f"unknown decision(s): {sorted(unknown)}")
    engines = set(available_engines) | {"builtin"}
    resolved: dict[str, PolicySpec] = {name: raw.get(name, PolicySpec()) for name in _ALL_SCHEMAS}
    edges: dict[str, tuple[str, ...]] = {}
    for name, spec in resolved.items():
        if spec.engine not in engines:
            raise ValueError(f"unknown engine {spec.engine!r} for {name!r} (not available)")
        for target in spec.delegates:
            if target != "builtin" and target not in _ALL_SCHEMAS:
                raise ValueError(f"unknown delegate target {target!r} in {name!r}")
        if spec.engine == "builtin":
            edges[name] = ("hosted_allowed",) if name == "model_route" else ()
        else:
            edges[name] = tuple([d for d in spec.delegates if d != "builtin"]
                                + (["hosted_allowed"] if name == "model_route" and "builtin" in spec.delegates else []))
    _check_cycles(edges)
    return resolved


class PolicyDispatcher:
    """Per-brain policy registry and fail-closed decision dispatcher."""

    def __init__(
        self,
        *,
        engines: Mapping[str, PolicyEngine] | None = None,
        policies: Mapping[str, PolicySpec] | None = None,
        limits: PolicyLimits = PolicyLimits(),
    ) -> None:
        self._limits = limits
        self._last_timeout_warn: dict[str, float] = {}
        self._engines: dict[str, PolicyEngine] = {**(engines or {}), "builtin": BuiltinPolicyEngine()}
        self._policies = validate_policies(policies, available_engines=self._engines)
        self._compiled: dict[str, CompiledPolicy] = {
            name: self._engines[spec.engine].compile(spec.source, name=name, limits=self._limits)
            for name, spec in self._policies.items() if spec.engine != "builtin"
        }

    def _run_builtin(self, name: str, facts: Any, *, depth: int, active: frozenset[str]) -> DecisionResult[Any]:
        spec = _ALL_SCHEMAS[name]
        if spec.builtin is not None:
            return DecisionResult(status=DecisionStatus.DECIDED, value=spec.builtin(facts))
        if name == "model_route":
            assert isinstance(facts, ModelRouteFacts)
            return decide_model_route(
                facts, hosted_fn=lambda hf: self._decide_checked("hosted_allowed", hf, depth=depth + 1, active=active | {name})
            )
        return decide(cast(DecisionName, name), facts)

    def _run_builtin_propagating(self, name: str, facts: Any, *, depth: int, active: frozenset[str]) -> DecisionResult[Any]:
        try:
            return self._run_builtin(name, facts, depth=depth, active=active)
        except Exception as exc:
            raise _BuiltinError(exc) from exc

    def _make_delegate(self, *, current: str, current_facts: Any, current_plain: PlainDict,
                       allowed: frozenset[str], depth: int, active: frozenset[str],
                       guard_tripped: list[str]) -> DelegateFn:
        def trip(reason: str) -> None:
            guard_tripped.append(reason)

        def overridden(override: PlainDict, schema: Mapping[str, FieldSpec]) -> PlainDict:
            # Lua cannot hold nil in a table: a left-out nullable fact keeps its current value; `null` clears it.
            kept = {k: current_plain[k] for k, spec in schema.items() if spec in ("bool?", "str?") and k in current_plain}
            return _decode({**kept, **_plain_map(override)}, schema)

        def delegate(target: str, override: PlainDict | None = None) -> PlainDict:
            if type(target) is not str:
                trip("bad_target_type")
                raise TypeError("delegate target must be str")
            if depth >= self._limits.max_delegate_depth:
                trip("depth_exceeded")
                raise ValueError("delegate depth exceeded")
            if target not in allowed:
                trip("undeclared_target")
                raise ValueError(f"undeclared delegate target {target!r}")
            try:
                if target == "builtin":
                    typed = current_facts if override is None else _ALL_SCHEMAS[current].facts_type(
                        **overridden(override, _ALL_SCHEMAS[current].in_fields))
                    run = self._run_builtin_propagating if override is None else self._run_builtin
                    return _encode_outcome(_ALL_SCHEMAS[current], unwrap_decision(run(current, typed, depth=depth, active=active)))
                if target in active:
                    trip("runtime_cycle")
                    raise ValueError(f"delegation cycle involving {target!r}")
                schema = _ALL_SCHEMAS[target]
                sub_typed = schema.facts_type(**(_decode(current_plain, schema.in_fields) if override is None
                                                 else overridden(override, schema.in_fields)))
                res = self._decide_checked(target, sub_typed, depth=depth + 1, active=active | {target})
            except _BuiltinError as exc:
                trip("builtin_error")
                if override is not None and isinstance(exc.cause, (ValueError, TypeError)):
                    raise exc.cause from exc
                raise
            except Exception as exc:
                if not guard_tripped:
                    trip(f"delegate_error:{type(exc).__name__}")
                raise
            if res.status is DecisionStatus.NEEDS_CONFIRMATION:
                return {"status": res.status.value, **({"confirmation_reason": res.confirmation_reason}
                                                       if res.confirmation_reason is not None else {})}
            return _encode_outcome(schema, res.value)

        return delegate

    def _decide_checked(self, name: str, facts: Any, *, depth: int, active: frozenset[str]) -> DecisionResult[Any]:
        spec, policy_spec = _ALL_SCHEMAS[name], self._policies[name]
        if policy_spec.engine == "builtin":
            if depth > 0:
                return self._run_builtin_propagating(name, facts, depth=depth, active=active)
            return self._run_builtin(name, facts, depth=depth, active=active)
        guard_tripped: list[str] = []
        try:
            plain_facts = _encode(facts, spec.in_fields)
            delegate = self._make_delegate(current=name, current_facts=facts, current_plain=plain_facts,
                                           allowed=frozenset(policy_spec.delegates), depth=depth, active=active,
                                           guard_tripped=guard_tripped)
            result = _validate_result(name, self._compiled[name](plain_facts, delegate), facts=facts)
            if guard_tripped:
                log.warning("policy decision=%s error=DelegateGuardTripped reason=%s", name, guard_tripped[0])
                return DecisionResult(status=DecisionStatus.DECIDED, value=spec.fallback(facts))
            return result
        except TimeoutError as exc:
            now = time.monotonic()
            last = self._last_timeout_warn.get(name)
            if last is None or now - last >= _TIMEOUT_WARN_INTERVAL_S:
                self._last_timeout_warn[name] = now
                limit = exc.limit if isinstance(exc, PolicyTimeoutError) else "timeout"
                log.warning("policy decision=%s error=%s limit=%s", name, type(exc).__name__, limit)
            return DecisionResult(status=DecisionStatus.DECIDED, value=spec.fallback(facts))
        except Exception as exc:  # noqa: BLE001 - fail closed on any policy engine error or bad result
            log.warning("policy decision=%s error=%s", name, type(exc).__name__)
            return DecisionResult(status=DecisionStatus.DECIDED, value=spec.fallback(facts))

    @overload
    def decide(self, name: Literal["turn_access"], facts: TurnAccessFacts) -> DecisionResult[TurnAccessOutcome]: ...
    @overload
    def decide(self, name: Literal["hosted_allowed"], facts: HostedAllowedFacts) -> DecisionResult[HostedAllowedOutcome]: ...
    @overload
    def decide(self, name: Literal["hosted_voice"], facts: HostedVoiceFacts) -> DecisionResult[HostedVoiceOutcome]: ...
    @overload
    def decide(self, name: Literal["model_route"], facts: ModelRouteFacts) -> DecisionResult[ModelRouteOutcome]: ...
    @overload
    def decide(self, name: Literal["memory_reads"], facts: MemoryReadsFacts) -> DecisionResult[MemoryReadsOutcome]: ...
    @overload
    def decide(self, name: Literal["memory_visibility"], facts: MemoryVisibilityFacts) -> DecisionResult[MemoryVisibilityOutcome]: ...
    @overload
    def decide(self, name: Literal["memory_start"], facts: MemoryStartFacts) -> DecisionResult[MemoryStartOutcome]: ...
    @overload
    def decide(self, name: Literal["memory_keep"], facts: MemoryKeepFacts) -> DecisionResult[MemoryKeepOutcome]: ...
    @overload
    def decide(self, name: Literal["ask_first"], facts: AskFirstFacts) -> DecisionResult[AskFirstResult]: ...
    @overload
    def decide(self, name: Literal["open_question"], facts: OpenQuestionFacts) -> DecisionResult[OpenQuestionOutcome]: ...
    @overload
    def decide(self, name: Literal["unsure_wake"], facts: UnsureWakeFacts) -> DecisionResult[UnsureWakeResult]: ...
    @overload
    def decide(self, name: Literal["skill_choice"], facts: SkillChoiceFacts) -> DecisionResult[SkillChoiceOutcome]: ...
    @overload
    def decide(self, name: Literal["carried_yes"], facts: CarriedYesFacts) -> DecisionResult[CarriedYesOutcome]: ...
    @overload
    def decide(self, name: Literal["mistake_capture"], facts: MistakeCaptureFacts) -> DecisionResult[MistakeCaptureOutcome]: ...
    @overload
    def decide(self, name: str, facts: Any) -> DecisionResult[Any]: ...

    def decide(self, name: str, facts: Any) -> DecisionResult[Any]:
        """Dispatch one named policy decision, failing closed on error or invalid non-builtin output."""
        spec = _ALL_SCHEMAS.get(name)
        if spec is None:
            raise ValueError(f"unknown decision {name!r}")
        if not isinstance(facts, spec.facts_type):
            raise TypeError(f"{name} requires {spec.facts_type.__name__}, got {type(facts).__name__}")
        try:
            return self._decide_checked(name, facts, depth=0, active=frozenset({name}))
        except _BuiltinError as exc:
            raise exc.cause from exc.cause.__cause__
