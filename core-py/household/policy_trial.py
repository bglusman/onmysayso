"""Try a policy script on made-up situations, without a running core.

An editor needs three things the dispatcher does not give: what a decision may be asked and may answer, whether a script is
sound, and what it would say next to the built-in rule. A script that fails is reported with its reason here; in the running
core the same failure only shows as the cautious answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from household.decisions import DecisionResult, DecisionStatus
from household.policy_engine import (
    _ALL_SCHEMAS,
    DECISION_NAMES,
    CompiledPolicy,
    DelegateFn,
    FieldSpec,
    PlainDict,
    PolicyDispatcher,
    PolicySpec,
    _BuiltinError,
    _decode,
    _encode_outcome,
    _plain_map,
    _validate_result,
)
from household.policy_lua import default_policy_engines


@dataclass(frozen=True)
class DecisionShape:
    """The words a decision uses: each fact it is given and each part of the answer, with what may stand there."""

    name: str
    facts: Mapping[str, str | tuple[str, ...]]
    answer: Mapping[str, str | tuple[str, ...]]


@dataclass(frozen=True)
class Trial:
    """What one situation leads to. ``error``: the script failed and the core would give ``answer``, its cautious one."""

    answer: PlainDict
    error: str = ""


def _plain_spec(spec: FieldSpec) -> str | tuple[str, ...]:
    return spec if isinstance(spec, str) else tuple(sorted(spec))


def decision_shapes() -> tuple[DecisionShape, ...]:
    return tuple(
        DecisionShape(name, {k: _plain_spec(v) for k, v in s.in_fields.items()}, {k: _plain_spec(v) for k, v in s.out_fields.items()})
        for name, s in sorted(_ALL_SCHEMAS.items())
    )


def _answer(name: str, result: DecisionResult[Any]) -> PlainDict:
    if result.status is DecisionStatus.NEEDS_CONFIRMATION:
        return {"status": result.status.value, "confirmation_reason": result.confirmation_reason}
    return _encode_outcome(_ALL_SCHEMAS[name], result.value)


def check_script(name: str, source: str, delegates: tuple[str, ...] = ("builtin",)) -> str:
    """Why the core would refuse to start with this script; "" when it would not."""
    try:
        PolicyDispatcher(engines=default_policy_engines(), policies={name: PolicySpec("lua", source, delegates)})
    except (ValueError, TypeError, SyntaxError) as exc:
        cause = f" ({type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ is not None else ""
        return f"{exc}{cause}"
    return ""


def try_policy(name: str, facts: Mapping[str, Any], spec: PolicySpec | None = None,
               others: Mapping[str, PolicySpec] | None = None) -> Trial:
    """The answer to ``facts`` from ``spec`` (None: the built-in rule), with the household's ``others`` in place."""
    if name not in DECISION_NAMES:
        raise ValueError(f"unknown decision {name!r}")
    schema = _ALL_SCHEMAS[name]
    typed = schema.facts_type(**_decode(_plain_map(facts), schema.in_fields, allow_missing_nullable=True))
    policies = {k: v for k, v in (others or {}).items() if k != name}
    if spec is not None:
        policies[name] = spec
    dispatcher = _Telling(policies)
    return Trial(_answer(name, dispatcher.decide(name, typed)), dispatcher.error)


class _Telling(PolicyDispatcher):
    """A dispatcher that keeps the reason of a failure instead of only logging its kind."""

    def __init__(self, policies: Mapping[str, PolicySpec]) -> None:
        super().__init__(engines=default_policy_engines(), policies=policies)
        self.error = ""
        self._compiled = {name: self._telling(name, run) for name, run in self._compiled.items()}

    def _telling(self, name: str, run: CompiledPolicy) -> CompiledPolicy:
        schema = _ALL_SCHEMAS[name]

        def told(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
            try:
                out = run(facts, delegate)
                _validate_result(name, out, facts=schema.facts_type(**_decode(facts, schema.in_fields)))
            except _BuiltinError:
                raise
            except Exception as exc:
                self.error = self.error or f"{type(exc).__name__}: {exc}"
                raise
            return out

        return told
