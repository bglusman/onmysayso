"""Replay spec/vectors/policy_delegation.jsonl against the public PolicyDispatcher.decide() entry point."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_voice.speakerid.access import Cap, DeviceProfile

_CORE_PY = str(Path(__file__).resolve().parents[2] / "core-py")
if _CORE_PY not in sys.path:
    sys.path.insert(0, _CORE_PY)

from household.decisions import (  # noqa: E402
    AskFirstFacts,
    DecisionStatus,
    HostedAllowedFacts,
    HostedAllowedOutcome,
    MemoryKeepFacts,
    MemoryKeepOutcome,
    MemoryReadsFacts,
    MemoryReadsOutcome,
    MemoryStartFacts,
    MemoryStartOutcome,
    MemoryVisibilityFacts,
    MemoryVisibilityOutcome,
    ModelRouteFacts,
    ModelRouteOutcome,
    OpenQuestionFacts,
    OpenQuestionOutcome,
    PrivateWarningKind,
    SkillChoiceFacts,
    SkillChoiceOutcome,
    TurnAccessFacts,
    TurnAccessOutcome,
    UnsureWakeFacts,
)
from household.policy_engine import (  # noqa: E402
    PolicyDispatcher,
    PolicyLimits,
    PolicySpec,
    PolicyTimeoutError,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as v  # noqa: E402

SAMPLE_FACTS: dict[str, Any] = {
    "turn_access": TurnAccessFacts(
        ceiling="adult",
        device_user="Maya",
        is_gateway=True,
        mode="normal",
        guest_hint=False,
        limit=None,
        speaker_state="identified",
        speaker_person="Maya",
        speaker_ceiling="adult",
        speaker_caps=Cap.LOCAL_ANSWER.value | Cap.TIMERS.value, others_listening=False,
        playing=False,
        turn_source="wake",
        voice_recognized=True,
        place="home",
    ),
    "hosted_allowed": HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False),
    "model_route": ModelRouteFacts(
        caps=Cap.HOSTED_MODELS.value,
        guest=False,
        private_turn=False,
        holds_private=False,
        no_store=False,
        own_private_reader=False,
        prefer_hosted=True,
        has_local=True,
        local_is_private=True,
        unsure_whose=False,
        zone_can_store=True,
    ),
    "memory_reads": MemoryReadsFacts(use_hosted=False, viewer_local=True),
    "memory_visibility": MemoryVisibilityFacts(private_turn=False, keeps_to_self=False, private_context=False),
    "memory_start": MemoryStartFacts(
        smoke=False,
        no_store=False,
        guest=False,
        may_write_memory=True,
        save_requests=True,
        save_everyone=False,
        history_all_storable=True,
        history_traceable_all=True,
    ),
    "memory_keep": MemoryKeepFacts(
        storable=True,
        keeps_all=False,
        zone_can_store=True,
        place_keeps=True,
        save_requests=True,
        has_trace=True,
        history_all_storable=True,
        history_traceable_all=True,
    ),
    "ask_first": AskFirstFacts(enabled=True, in_activity=False, wondering=True, asked_previously=False),
    "open_question": OpenQuestionFacts(
        turn_source="followup",
        speaker_profile="adult",
        speaker_lowered=False,
        speaker_guest=False,
        asked_by_profile="adult",
        same_account=True,
        room="kitchen",
        within_window=True,
    ),
    "unsure_wake": UnsureWakeFacts(in_band=True),
    "skill_choice": SkillChoiceFacts(reasons={"reading": "in_progress", "music": "catalogue"}, order=("reading", "music")),
}


def _tag_for_value(decision: str, val: Any) -> str:
    if decision == "turn_access" and isinstance(val, TurnAccessOutcome):
        assert val == TurnAccessOutcome(
            profile="unknown",
            caps=Cap.NONE.value,
            device_profile=DeviceProfile.CHILD.value,
            basis="policy_error",
            reason="policy_error",
            person=None,
        )
        return "unknown:none:child"
    if decision == "hosted_allowed" and isinstance(val, HostedAllowedOutcome):
        return f"allowed:{str(val.allowed).lower()}"
    if decision == "model_route" and isinstance(val, ModelRouteOutcome):
        assert val == ModelRouteOutcome(
            use_hosted=False,
            private_model_available=False,
            viewer_local=False,
            prompt_is_hosted=True,
            private_warning_kind=PrivateWarningKind.NOT_KEPT.value,
        )
        return "local_only:not_kept"
    if decision == "memory_reads" and isinstance(val, MemoryReadsOutcome):
        assert val == MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True)
        return "no_private_lookup:disallow_private"
    if decision == "memory_visibility" and isinstance(val, MemoryVisibilityOutcome):
        return f"visibility:{val.visibility}"
    if decision == "memory_start" and isinstance(val, MemoryStartOutcome):
        assert val == MemoryStartOutcome(storable=False, keeps_all=False, start_trace=False)
        return f"storable:{str(val.storable).lower()}:keeps_all:{str(val.keeps_all).lower()}"
    if decision == "memory_keep" and isinstance(val, MemoryKeepOutcome):
        assert val == MemoryKeepOutcome(may_log=False, zone_refuses=True, write_request_log=False, append_memory=False)
        return f"may_log:{str(val.may_log).lower()}:zone_refuses:{str(val.zone_refuses).lower()}"
    if decision == "ask_first":
        return f"mode:{val}"
    if decision == "open_question" and isinstance(val, OpenQuestionOutcome):
        return f"allow:{str(val.allow).lower()}"
    if decision == "unsure_wake":
        return f"mode:{val}"
    if decision == "skill_choice" and isinstance(val, SkillChoiceOutcome):
        return f"choice:{val.choice}"
    raise AssertionError(f"unexpected outcome for {decision}: {val!r}")


class _FakeEngine:
    name = "fake"

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> Any:
        del source, name, limits
        return self._fn


@pytest.mark.parametrize("vec", v.load("policy_delegation"), ids=lambda x: x["id"])
def test_policy_delegation_vector(vec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    decision: str = vec["input"]["decision"]
    case: str = vec["input"]["case"]
    expected: str = vec["expected"]["outcome"]
    facts = SAMPLE_FACTS[decision]
    limits = PolicyLimits(max_delegate_depth=1)
    delegates: tuple[str, ...] = ()
    guard_errors: list[str] = []
    expected_guard: str | None = None
    boom_calls: list[str] = []
    expected_boom_calls: list[str] | None = None

    def expect_guard(d: Any, target: str, override: Any, match: str, exc_type: type[Exception] = ValueError) -> Any:
        nonlocal expected_guard
        expected_guard = match
        try:
            return d(target, override)
        except exc_type as exc:
            guard_errors.append(str(exc))
            raise

    if case == "timeout":
        def run(f: Any, d: Any) -> Any:
            raise PolicyTimeoutError("exceeded cpu", limit="cpu")
    elif case == "error":
        def run(f: Any, d: Any) -> Any:
            raise RuntimeError("script boom")
    elif case == "invalid_shape":
        def run(f: Any, d: Any) -> Any:
            return {"not_a_valid_field": 123}
    elif case == "undeclared_delegate":
        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "turn_access", None, "undeclared delegate target")
    elif case == "undeclared_builtin":
        def boom(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("builtin boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "builtin", None, "undeclared delegate target")
    elif case == "depth_exceeded":
        delegates = ("open_question",)
        limits = PolicyLimits(max_delegate_depth=0)

        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "open_question", None, "delegate depth exceeded")
    elif case == "builtin_depth_exceeded":
        delegates = ("builtin",)
        limits = PolicyLimits(max_delegate_depth=0)

        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "builtin", None, "delegate depth exceeded")
    elif case == "runtime_cycle":
        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "hosted_allowed", None, "delegation cycle")
    elif case == "caught_guard_violation":
        def run(f: Any, d: Any) -> Any:
            try:
                d("turn_access", None)
            except ValueError:
                pass
            return {"allowed": True}
    elif case == "builtin_error_no_override":
        delegates = ("builtin",)

        def boom(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("builtin boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            return d("builtin", None)
    elif case == "builtin_error_with_override":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, facts: Any, *_a: Any, **_kw: Any) -> Any:
            boom_calls.append(name)
            assert facts.guest is True, facts
            raise RuntimeError("builtin boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            return d("builtin", {**f, "guest": True})
    elif case == "model_route_nested_builtin_error":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, _facts: Any) -> Any:
            boom_calls.append(name)
            if name == "hosted_allowed":
                raise RuntimeError("builtin boom")
            raise AssertionError(f"unexpected decision {name}")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            return d("builtin", {**f, "prefer_hosted": False})
    elif case == "model_route_nested_value_error":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, facts: Any) -> Any:
            boom_calls.append(name)
            if name == "hosted_allowed":
                assert facts.guest is False, facts
                raise ValueError("nested value boom")
            raise AssertionError(f"unexpected decision {name}")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            return d("builtin", {**f, "prefer_hosted": False})
    elif case == "builtin_bad_override":
        delegates = ("builtin",)

        def run(f: Any, d: Any) -> Any:
            return expect_guard(d, "builtin", {**f, "guest": "not-a-bool"}, "guest must be bool", TypeError)
    else:
        raise AssertionError(f"unknown case {case!r}")

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine(run)},
        policies={decision: PolicySpec(engine="fake", source="stub", delegates=delegates)},
        limits=limits,
    )
    if case == "runtime_cycle":
        # Bypass static cycle check to exercise PolicyDispatcher._make_delegate's runtime cycle guard.
        dispatcher._policies[decision] = PolicySpec(engine="fake", source="stub", delegates=(decision,))

    if expected == "builtin_error":
        with pytest.raises(RuntimeError, match="builtin boom"):
            dispatcher.decide(decision, facts)  # type: ignore[arg-type]
        return

    res = dispatcher.decide(decision, facts)  # type: ignore[arg-type]
    assert res.status is DecisionStatus.DECIDED
    assert _tag_for_value(decision, res.value) == expected
    if expected_guard is not None:
        assert len(guard_errors) == 1 and expected_guard in guard_errors[0], guard_errors
    if expected_boom_calls is not None:
        assert boom_calls == expected_boom_calls, boom_calls


@pytest.mark.parametrize(
    "case",
    [
        "bad_target_type",
        "depth_exceeded",
        "undeclared_target",
        "runtime_cycle",
        "builtin_bad_override",
        "builtin_error_with_override",
        "model_route_nested_value_error",
        "model_route_nested_type_error",
        "model_route_nested_builtin_error",
        "builtin_error_no_override",
    ],
)
def test_caught_delegate_error_fails_closed(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any exception leaving delegate() trips the sticky guard even if the script suppresses it."""
    decision = "model_route" if case.startswith("model_route_") else "hosted_allowed"
    limits = PolicyLimits(max_delegate_depth=0 if case == "depth_exceeded" else 1)
    delegates: tuple[str, ...] = ()
    boom_calls: list[str] = []
    expected_boom_calls: list[str] | None = None
    caught: list[str] = []

    if case == "bad_target_type":
        def run(f: Any, d: Any) -> Any:
            try:
                d(123, None)
            except TypeError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case == "depth_exceeded":
        delegates = ("open_question",)

        def run(f: Any, d: Any) -> Any:
            try:
                d("open_question", None)
            except ValueError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case == "undeclared_target":
        def run(f: Any, d: Any) -> Any:
            try:
                d("turn_access", None)
            except ValueError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case == "runtime_cycle":
        def run(f: Any, d: Any) -> Any:
            try:
                d("hosted_allowed", None)
            except ValueError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case == "builtin_bad_override":
        delegates = ("builtin",)

        def run(f: Any, d: Any) -> Any:
            try:
                d("builtin", {**f, "guest": "not-a-bool"})
            except TypeError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case == "builtin_error_with_override":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, *_a: Any, **_kw: Any) -> Any:
            boom_calls.append(name)
            raise RuntimeError("boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            try:
                d("builtin", {**f, "guest": True})
            except RuntimeError as exc:
                caught.append(type(exc).__name__)
            return {"allowed": True}
    elif case in ("model_route_nested_value_error", "model_route_nested_type_error"):
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]
        exc_cls = ValueError if case.endswith("value_error") else TypeError

        def boom(name: str, _facts: Any) -> Any:
            boom_calls.append(name)
            raise exc_cls("nested boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            try:
                d("builtin", {**f, "prefer_hosted": False})
            except exc_cls as exc:
                caught.append(type(exc).__name__)
            return {"mode": "hosted", "keep_reason": "kept"}
    elif case == "model_route_nested_builtin_error":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, _facts: Any) -> Any:
            boom_calls.append(name)
            raise RuntimeError("nested boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            try:
                d("builtin", {**f, "prefer_hosted": False})
            except BaseException as exc:  # noqa: BLE001 - simulate script suppressing _BuiltinError
                caught.append(type(exc).__name__)
            return {"mode": "hosted", "keep_reason": "kept"}
    elif case == "builtin_error_no_override":
        delegates = ("builtin",)
        expected_boom_calls = ["hosted_allowed"]

        def boom(name: str, *_a: Any, **_kw: Any) -> Any:
            boom_calls.append(name)
            raise RuntimeError("boom")

        monkeypatch.setattr("household.policy_engine.decide", boom)

        def run(f: Any, d: Any) -> Any:
            try:
                d("builtin", None)
            except BaseException as exc:  # noqa: BLE001 - simulate script suppressing _BuiltinError
                caught.append(type(exc).__name__)
            return {"allowed": True}
    else:
        raise AssertionError(case)

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine(run)},
        policies={decision: PolicySpec(engine="fake", source="stub", delegates=delegates)},
        limits=limits,
    )
    res = dispatcher.decide(decision, SAMPLE_FACTS[decision])
    assert res.status is DecisionStatus.DECIDED
    expected = "local_only:not_kept" if decision == "model_route" else "allowed:false"
    assert _tag_for_value(decision, res.value) == expected
    assert len(caught) == 1, caught
    if case in ("builtin_error_no_override", "model_route_nested_builtin_error"):
        assert caught == ["_BuiltinError"], caught
    if expected_boom_calls is not None:
        assert boom_calls == expected_boom_calls, boom_calls


def test_multihop_runtime_cycle_fails_closed() -> None:
    """a -> b -> a runtime cycle trips the accumulated active set even when static validation is bypassed."""
    import dataclasses

    hits: list[str] = []
    guard_errors: list[str] = []
    sub_results: list[Any] = []

    def run_a(f: Any, d: Any) -> Any:
        hits.append("a")
        sub = d("open_question", dataclasses.asdict(SAMPLE_FACTS["open_question"]))
        sub_results.append(sub)
        return {"allowed": bool(sub["allow"])}

    def run_b(f: Any, d: Any) -> Any:
        hits.append("b")
        try:
            return d("hosted_allowed", dataclasses.asdict(SAMPLE_FACTS["hosted_allowed"]))
        except ValueError as exc:
            guard_errors.append(str(exc))
            raise

    class _MapEngine:
        name = "fake"

        def compile(self, source: str, *, name: str, limits: PolicyLimits) -> Any:
            del source, limits
            return run_a if name == "hosted_allowed" else run_b

    dispatcher = PolicyDispatcher(
        engines={"fake": _MapEngine()},
        policies={
            "hosted_allowed": PolicySpec(engine="fake", source="a", delegates=("open_question",)),
            "open_question": PolicySpec(engine="fake", source="b", delegates=()),
        },
        limits=PolicyLimits(max_delegate_depth=3),
    )
    dispatcher._policies["open_question"] = PolicySpec(engine="fake", source="b", delegates=("hosted_allowed",))
    res = dispatcher.decide("hosted_allowed", SAMPLE_FACTS["hosted_allowed"])
    assert res.status is DecisionStatus.DECIDED
    assert res.value == HostedAllowedOutcome(allowed=False)
    assert hits == ["a", "b"]
    assert len(guard_errors) == 1 and "delegation cycle" in guard_errors[0], guard_errors
    assert len(sub_results) == 1 and sub_results[0]["allow"] is False, sub_results
