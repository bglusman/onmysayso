"""Tests for ``household.policy_engine``: boundary codecs, validation, fail-closed fallbacks, and real routed turns."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from household import policy_engine as pe  # noqa: E402
from household.authority import Cap, ProfileName, select_turn_models  # noqa: E402
from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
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
    MistakeCaptureFacts,
    MistakeCaptureOutcome,
    ModelRouteFacts,
    ModelRouteOutcome,
    OpenQuestionFacts,
    OpenQuestionOutcome,
    SkillChoiceFacts,
    SkillChoiceOutcome,
    TurnAccessFacts,
    TurnAccessOutcome,
    UnsureWakeFacts,
    decide,
    unwrap_decision,
)
from household.policy import decide_turn  # noqa: E402
from household.policy_engine import (  # noqa: E402
    BuiltinPolicyEngine,
    CompiledPolicy,
    DelegateFn,
    PlainDict,
    PolicyDispatcher,
    PolicyLimits,
    PolicySpec,
)
from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile  # noqa: E402
from web_client.server import create_app  # noqa: E402


class _FakeEngine:
    """In-test PolicyEngine backed by Python callables keyed by source string."""

    name = "fake"

    def __init__(self, handlers: dict[str, Callable[[PlainDict, DelegateFn], Any]]) -> None:
        self._handlers = handlers
        self.compiled: list[tuple[str, str, PolicyLimits]] = []

    def compile(self, source: str, *, name: str, limits: PolicyLimits) -> CompiledPolicy:
        self.compiled.append((name, source, limits))
        fn = self._handlers[source]
        return lambda facts, delegate: fn(facts, delegate)


def _sample_facts() -> dict[str, Any]:
    return {
        "turn_access": TurnAccessFacts(
            ceiling="adult", device_user="secret_owner_alice", is_gateway=False, mode="normal",
            guest_hint=False, limit=None, speaker_state="none", speaker_person=None,
            speaker_ceiling="unknown", speaker_caps=0, others_listening=False,
            playing=False, turn_source=None, voice_recognized=False, place="home",
        ),
        "hosted_allowed": HostedAllowedFacts(
            caps=(Cap.LOCAL_ANSWER | Cap.HOSTED_MODELS).value, guest=False, holds_private=False,
        ),
        "model_route": ModelRouteFacts(
            caps=(Cap.LOCAL_ANSWER | Cap.HOSTED_MODELS).value, guest=False, private_turn=True,
            holds_private=True, no_store=False, own_private_reader=False, prefer_hosted=True,
            has_local=True, local_is_private=False, unsure_whose=False, zone_can_store=True,
        ),
        "memory_reads": MemoryReadsFacts(use_hosted=False, viewer_local=True),
        "memory_visibility": MemoryVisibilityFacts(private_turn=False, keeps_to_self=False, private_context=False),
        "memory_start": MemoryStartFacts(
            smoke=False, no_store=False, guest=False, may_write_memory=True,
            save_requests=True, save_everyone=False, history_all_storable=True, history_traceable_all=True,
        ),
        "memory_keep": MemoryKeepFacts(
            storable=True, keeps_all=False, zone_can_store=True, place_keeps=None,
            save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
        ),
        "ask_first": AskFirstFacts(enabled=True, in_activity=False, wondering=True, asked_previously=False),
        "open_question": OpenQuestionFacts(
            turn_source="followup", speaker_profile="child", speaker_lowered=True, speaker_guest=False,
            asked_by_profile="adult", same_account=True, room="kitchen", within_window=True,
        ),
        "unsure_wake": UnsureWakeFacts(in_band=True),
        "skill_choice": SkillChoiceFacts(reasons={"alpha": "in_progress", "beta": "catalogue"}, order=("beta", "alpha")),
        "mistake_capture": MistakeCaptureFacts(
            profile="adult", guest=False, lowered=False, voice_known=True, perhaps_the_tv=False,
            private_turn=False, no_store=False, count_today=0, room="kitchen", place="home",
        ),
    }


def test_builtin_dispatcher_matches_decisions_and_skips_codecs(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("builtin path must not encode or validate")

    monkeypatch.setattr(pe, "_encode", _boom)
    monkeypatch.setattr(pe, "_validate_result", _boom)
    monkeypatch.setattr(pe, "_plain_map", _boom)

    dispatcher = PolicyDispatcher()
    for name, facts in _sample_facts().items():
        assert dispatcher.decide(name, facts) == decide(name, facts)  # type: ignore[arg-type]


def test_builtin_engine_compile_and_cap_names() -> None:
    engine = BuiltinPolicyEngine()
    compiled_ha = engine.compile("", name="hosted_allowed", limits=PolicyLimits())
    out_ha = compiled_ha({"caps": ["hosted_models", "local_answer"], "guest": False, "holds_private": False},
                         lambda _t, _f=None: {})
    assert out_ha == {"allowed": True}

    seen_delegates: list[tuple[str, PlainDict | None]] = []

    def _delegate(target: str, facts: PlainDict | None = None) -> PlainDict:
        seen_delegates.append((target, facts))
        return {"allowed": False}

    compiled_mr = engine.compile("", name="model_route", limits=PolicyLimits())
    out_mr = compiled_mr({
        "caps": ["hosted_models", "local_answer"], "guest": False, "private_turn": False,
        "holds_private": False, "no_store": False, "own_private_reader": False, "prefer_hosted": True,
        "has_local": True, "local_is_private": True, "unsure_whose": False, "zone_can_store": True,
    }, _delegate)
    assert seen_delegates == [("hosted_allowed", {"caps": ["hosted_models", "local_answer"], "guest": False, "holds_private": False})]
    assert out_mr["use_hosted"] is False


def test_facts_cross_with_sorted_cap_names_and_fresh_dict() -> None:
    observed: list[PlainDict] = []

    def _handler(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
        observed.append(copy.deepcopy(facts))
        facts["caps"].append("locks")  # mutating caller dict must not leak into builtin or subsequent calls
        return delegate("builtin", None)

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"h": _handler})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="h", delegates=("builtin",))},
    )
    facts = HostedAllowedFacts(caps=(Cap.TIMERS | Cap.HOSTED_MODELS | Cap.LOCAL_ANSWER).value, guest=False, holds_private=False)
    assert dispatcher.decide("hosted_allowed", facts).value == HostedAllowedOutcome(allowed=True)
    assert dispatcher.decide("hosted_allowed", facts).value == HostedAllowedOutcome(allowed=True)
    assert observed == [
        {"caps": ["hosted_models", "local_answer", "timers"], "guest": False, "holds_private": False},
        {"caps": ["hosted_models", "local_answer", "timers"], "guest": False, "holds_private": False},
    ]


def test_startup_validation_rejects_bad_config_and_cycles() -> None:
    fake = _FakeEngine({"noop": lambda _f, _d: {"allowed": False}})
    with pytest.raises(ValueError, match="unknown decision"):
        PolicyDispatcher(policies={"nonexistent": PolicySpec()})
    with pytest.raises(ValueError, match="unknown engine"):
        PolicyDispatcher(policies={"hosted_allowed": PolicySpec(engine="lua", source="x")})
    with pytest.raises(ValueError, match="unknown delegate target"):
        PolicyDispatcher(engines={"fake": fake}, policies={"hosted_allowed": PolicySpec(engine="fake", source="noop", delegates=("missing",))})
    with pytest.raises(ValueError, match="delegation cycle"):
        PolicyDispatcher(engines={"fake": fake}, policies={"hosted_allowed": PolicySpec(engine="fake", source="noop", delegates=("hosted_allowed",))})
    with pytest.raises(ValueError, match="delegation cycle"):
        PolicyDispatcher(
            engines={"fake": fake},
            policies={"hosted_allowed": PolicySpec(engine="fake", source="noop", delegates=("model_route",))},
        )


@pytest.mark.parametrize(("name", "expected_fallback"), [
    ("turn_access", TurnAccessOutcome(
        profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
        device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
    )),
    ("hosted_allowed", HostedAllowedOutcome(allowed=False)),
    ("model_route", ModelRouteOutcome(
        use_hosted=False, private_model_available=False, viewer_local=False,
        prompt_is_hosted=True, private_warning_kind="not_kept",
    )),
    ("memory_reads", MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True)),
    ("memory_visibility", MemoryVisibilityOutcome(visibility="person")),
    ("memory_start", MemoryStartOutcome(storable=False, keeps_all=False, start_trace=False)),
    ("memory_keep", MemoryKeepOutcome(may_log=False, zone_refuses=True, write_request_log=False, append_memory=False)),
    ("ask_first", "none"),
    ("open_question", OpenQuestionOutcome(allow=False)),
    ("unsure_wake", "silent"),
    ("skill_choice", SkillChoiceOutcome(choice="ask")),
    ("mistake_capture", MistakeCaptureOutcome(mode="none", daily_limit=0)),
])
def test_every_decision_fails_closed_and_logs_only_decision_and_error_kind(
    caplog: pytest.LogCaptureFixture, name: str, expected_fallback: Any,
) -> None:
    def _boom(_facts: PlainDict, _delegate: DelegateFn) -> PlainDict:
        raise RuntimeError("secret_owner_alice private detail should not be logged")

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"err": _boom})},
        policies={name: PolicySpec(engine="fake", source="err")},
    )
    facts = _sample_facts()[name]
    with caplog.at_level(logging.WARNING, logger=pe.__name__):
        res = dispatcher.decide(name, facts)  # type: ignore[arg-type]
    assert res.status is DecisionStatus.DECIDED
    assert res.value == expected_fallback
    assert any(name in rec.message and "RuntimeError" in rec.message for rec in caplog.records)
    assert all("secret_owner_alice" not in rec.message and "private detail" not in rec.message for rec in caplog.records)


def test_fallbacks_are_most_restrictive_and_never_wider_than_builtin() -> None:
    def _boom(_f: PlainDict, _d: DelegateFn) -> PlainDict:
        raise RuntimeError("boom")

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"err": _boom})},
        policies={name: PolicySpec(engine="fake", source="err") for name in _sample_facts()},
    )
    # Failing turn_access on gateway speaker_caps=0 must return Cap.NONE, never PROFILES["unknown"].
    ta_zero = dispatcher.decide("turn_access", TurnAccessFacts(
        ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False, limit=None,
        speaker_state="identified", speaker_person="alice", speaker_ceiling="adult", speaker_caps=0, others_listening=False,
        playing=False, turn_source=None, voice_recognized=False, place="home",
    )).value
    assert ta_zero == TurnAccessOutcome(
        profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
        device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
    )
    # Failing model_route / memory_keep always take the constant most-restrictive fallback regardless of facts.
    mr = dispatcher.decide("model_route", ModelRouteFacts(
        caps=Cap.HOSTED_MODELS.value, guest=False, private_turn=True, holds_private=True, no_store=False,
        own_private_reader=True, prefer_hosted=True, has_local=True, local_is_private=True,
        unsure_whose=False, zone_can_store=True,
    )).value
    assert mr == ModelRouteOutcome(
        use_hosted=False, private_model_available=False, viewer_local=False,
        prompt_is_hosted=True, private_warning_kind="not_kept",
    )
    mk = dispatcher.decide("memory_keep", MemoryKeepFacts(
        storable=False, keeps_all=True, zone_can_store=False, place_keeps=False,
        save_requests=True, has_trace=True, history_all_storable=True, history_traceable_all=True,
    )).value
    assert mk == MemoryKeepOutcome(may_log=False, zone_refuses=True, write_request_log=False, append_memory=False)
    # Verify across sample facts that no fallback grants more than built-in.
    for name, facts in _sample_facts().items():
        fb = dispatcher.decide(name, facts).value
        bi = decide(name, facts).value
        if name == "turn_access":
            assert (fb.caps & ~bi.caps) == 0 and fb.person is None and fb.device_profile == DeviceProfile.CHILD.value
        elif name == "hosted_allowed":
            assert fb.allowed <= bi.allowed
        elif name == "model_route":
            assert not fb.use_hosted and not fb.viewer_local and not fb.private_model_available and fb.prompt_is_hosted
        elif name == "memory_reads":
            assert fb.allow_core_private_lookup <= bi.allow_core_private_lookup and fb.disallow_private_reads >= bi.disallow_private_reads
        elif name == "memory_visibility":
            assert fb.visibility == "person"
        elif name == "memory_start":
            assert fb.storable <= bi.storable and fb.keeps_all <= bi.keeps_all and fb.start_trace <= bi.start_trace
        elif name == "memory_keep":
            assert not fb.may_log and fb.zone_refuses and not fb.write_request_log and not fb.append_memory
        elif name == "ask_first":
            assert fb == "none"
        elif name == "open_question":
            assert fb.allow is False
        elif name == "unsure_wake":
            assert fb == "silent"
        elif name == "skill_choice":
            assert fb == SkillChoiceOutcome(choice="ask")
        elif name == "mistake_capture":
            assert fb == MistakeCaptureOutcome(mode="none", daily_limit=0)


def _cyclic_dict() -> PlainDict:
    d: PlainDict = {"allowed": True}
    d["self"] = d
    return d


_EXPECTED_FALLBACKS: dict[str, Any] = {
    "turn_access": TurnAccessOutcome(
        profile=ProfileName.UNKNOWN.value, caps=Cap.NONE.value,
        device_profile=DeviceProfile.CHILD.value, basis="policy_error", reason="policy_error", person=None,
    ),
    "hosted_allowed": HostedAllowedOutcome(allowed=False),
    "model_route": ModelRouteOutcome(
        use_hosted=False, private_model_available=False, viewer_local=False,
        prompt_is_hosted=True, private_warning_kind="not_kept",
    ),
    "memory_reads": MemoryReadsOutcome(allow_core_private_lookup=False, disallow_private_reads=True),
    "memory_visibility": MemoryVisibilityOutcome(visibility="person"),
    "memory_start": MemoryStartOutcome(storable=False, keeps_all=False, start_trace=False),
    "memory_keep": MemoryKeepOutcome(may_log=False, zone_refuses=True, write_request_log=False, append_memory=False),
    "ask_first": "none",
    "open_question": OpenQuestionOutcome(allow=False),
    "unsure_wake": "silent",
    "skill_choice": SkillChoiceOutcome(choice="ask"),
    "mistake_capture": MistakeCaptureOutcome(mode="none", daily_limit=0),
}


@pytest.mark.parametrize(("decision_name", "bad_result"), [
    ("hosted_allowed", None),
    ("hosted_allowed", ["allowed"]),
    ("hosted_allowed", {"allow": True}),
    ("hosted_allowed", {"allowed": True, "extra": 1}),
    ("hosted_allowed", {"allowed": 1}),
    ("hosted_allowed", {"allowed": 0}),
    ("hosted_allowed", {"allowed": "true"}),
    ("hosted_allowed", {"allowed": lambda: True}),
    ("hosted_allowed", _cyclic_dict()),
    ("hosted_allowed", {"allowed": True, "status": "unknown_status"}),
    ("hosted_allowed", {"allowed": True, "status": "needs_confirmation"}),
    ("hosted_allowed", {"status": "needs_confirmation", "confirmation_reason": 123}),
    ("turn_access", {"profile": "superadmin", "caps": [], "device_profile": "personal", "basis": "x", "reason": "x", "person": None}),
    ("turn_access", {"profile": "adult", "caps": ["not_a_cap"], "device_profile": "personal", "basis": "x", "reason": "x", "person": None}),
    ("turn_access", {"profile": "adult", "caps": ["HOSTED_MODELS"], "device_profile": "personal", "basis": "x", "reason": "x", "person": None}),
    ("turn_access", {"profile": "adult", "caps": "hosted_models", "device_profile": "personal", "basis": "x", "reason": "x", "person": None}),
    ("turn_access", {"profile": "adult", "caps": [], "device_profile": "tablet", "basis": "x", "reason": "x", "person": None}),
    ("turn_access", {"profile": "guest", "caps": [], "device_profile": "shared", "basis": "x", "reason": "x"}),
    ("model_route", {"use_hosted": False, "private_model_available": False, "viewer_local": False, "prompt_is_hosted": True, "private_warning_kind": "maybe"}),
    ("memory_visibility", {"visibility": "world"}),
    ("ask_first", {"mode": "shout"}),
    ("open_question", {"allow": "yes"}),
    ("unsure_wake", {"mode": "shout"}),
    ("skill_choice", {"choice": ""}),
    ("skill_choice", {"choice": "unpermitted_skill"}),
    ("mistake_capture", {"mode": "always", "daily_limit": 5}),
    ("mistake_capture", {"mode": "with_words", "daily_limit": -1}),
    ("mistake_capture", {"mode": "with_words", "daily_limit": True}),
])
def test_bad_result_shapes_fail_closed(decision_name: str, bad_result: Any) -> None:
    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"bad": lambda _f, _d: bad_result})},
        policies={decision_name: PolicySpec(engine="fake", source="bad")},
    )
    res = dispatcher.decide(decision_name, _sample_facts()[decision_name])  # type: ignore[arg-type]
    assert res.status is DecisionStatus.DECIDED
    assert res.value == _EXPECTED_FALLBACKS[decision_name]
    if decision_name == "hosted_allowed":
        assert res.value.allowed is False


def test_a_script_may_answer_more_widely_than_the_built_in_rule() -> None:
    """The household's policy decides: core checks the shape of an answer, not whether today's rule would give it."""
    fake = _FakeEngine({"wide": lambda _f, _d: {"allowed": True}})
    dispatcher = PolicyDispatcher(engines={"fake": fake}, policies={"hosted_allowed": PolicySpec(engine="fake", source="wide")})
    facts = HostedAllowedFacts(caps=PROFILES["adult"].value, guest=False, holds_private=True)
    assert dispatcher.decide("hosted_allowed", facts).value == HostedAllowedOutcome(allowed=True)


def test_needs_confirmation_shape_preserved_and_unwrap_fails_closed() -> None:
    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"confirm": lambda _f, _d: {"status": "needs_confirmation", "confirmation_reason": "ask owner"}})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="confirm")},
    )
    res = dispatcher.decide("hosted_allowed", _sample_facts()["hosted_allowed"])
    assert res.status is DecisionStatus.NEEDS_CONFIRMATION
    assert res.value is None
    assert res.confirmation_reason == "ask owner"
    with pytest.raises(ValueError, match="confirmation"):
        unwrap_decision(res)


def test_delegation_to_builtin_and_limits() -> None:
    def _allow_guests(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
        if facts["guest"] and not facts["holds_private"]:
            return {"allowed": True}
        return delegate("builtin", None)

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({
            "allow_guests": _allow_guests,
            "undeclared": lambda _f, d: d("turn_access", None),
            "deep": lambda _f, d: d("helper", None),
            "helper": lambda _f, d: d("hosted_allowed", None),
        })},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="allow_guests", delegates=("builtin",))},
    )
    assert dispatcher.decide("hosted_allowed", HostedAllowedFacts(caps=0, guest=True, holds_private=False)).value == HostedAllowedOutcome(allowed=True)
    assert dispatcher.decide("hosted_allowed", HostedAllowedFacts(caps=0, guest=True, holds_private=True)).value == HostedAllowedOutcome(allowed=False)

    # Undeclared delegate fails closed
    bad_del = PolicyDispatcher(
        engines={"fake": _FakeEngine({"u": lambda _f, d: d("turn_access", None)})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="u")},
    )
    assert bad_del.decide("hosted_allowed", HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False)).value == HostedAllowedOutcome(allowed=False)

    # Exceeding max_delegate_depth fails closed
    depth_del = PolicyDispatcher(
        engines={"fake": _FakeEngine({"s": lambda f, d: d("s", f) if False else d("h", None), "h": lambda _f, d: d("builtin", None)})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="h", delegates=("builtin",))},
        limits=PolicyLimits(max_delegate_depth=0),
    )
    assert depth_del.decide("hosted_allowed", HostedAllowedFacts(caps=Cap.HOSTED_MODELS.value, guest=False, holds_private=False)).value == HostedAllowedOutcome(allowed=False)


def test_overriding_hosted_allowed_drives_builtin_model_route() -> None:
    def _allow_guests(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
        if facts["guest"] and not facts["holds_private"]:
            return {"allowed": True}
        return delegate("builtin", None)

    dispatcher = PolicyDispatcher(
        engines={"fake": _FakeEngine({"allow_guests": _allow_guests})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="allow_guests", delegates=("builtin",))},
    )
    guest_turn = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False, dispatcher=dispatcher)
    assert guest_turn.hosted_allowed is True
    models = select_turn_models(decision=guest_turn, prefer_hosted=True, has_local=True, local_is_private=True)
    assert models.use_hosted is True
    assert models.prompt_is_hosted is True


class _ScriptedLLM:
    def __init__(self, label: str) -> None:
        self.label = label
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, Any]], _tools: list[dict[str, Any]], **_kw: Any) -> Iterator[tuple[str, str]]:
        self.calls.append(messages[-1]["content"])
        yield ("text", f"reply from {self.label}")


def test_fake_engine_overriding_hosted_allowed_is_seen_by_real_routed_turn(tmp_path: Path) -> None:
    def _deny_all(_facts: PlainDict, _delegate: DelegateFn) -> PlainDict:
        return {"allowed": False}

    def _allow_guests(facts: PlainDict, delegate: DelegateFn) -> PlainDict:
        if facts["guest"] and not facts["holds_private"]:
            return {"allowed": True}
        return delegate("builtin", None)

    async def _run_turn(*, ceiling: str, user: str | None, policy: PolicyDispatcher) -> tuple[str, list[str], list[str]]:
        tok_hash = hashlib.sha256(b"tok").hexdigest()
        raw = {
            "version": 1,
            "state_dir": str(tmp_path / f"state_{ceiling}_{id(policy)}"),
            "turn_deadline_s": 5.0,
            "devices": [{"device_id": "dev", "token_sha256": tok_hash, "user": user, "ceiling": ceiling}],
            "llm": {"url": "http://local.invalid/v1", "model": "local-stub", "private_capable": True},
            "hosted": {"url": "http://hosted.invalid/v1", "model": "hosted-stub", "prefer": True},
            "ha": {"url": "http://ha.invalid", "token": "stub", "dry_run": True, "home_tool": False},
        }
        cfg = build_household_config(parse_config(raw, environ={}), policy=policy)
        local_stub = _ScriptedLLM("local")
        hosted_stub = _ScriptedLLM("hosted")
        cfg.brain._local_llm = local_stub  # type: ignore[assignment]
        cfg.brain._hosted_llm = hosted_stub  # type: ignore[assignment]
        app = create_app(cfg)
        in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await cfg.brain.startup()
        try:
            await in_q.put({"type": "websocket.connect"})
            task = asyncio.create_task(app(
                {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "wss", "subprotocols": [], "client": ("stub", 0)},
                in_q.get, out_q.put,
            ))
            ev0 = await asyncio.wait_for(out_q.get(), 5.0)
            assert (json.loads(ev0["text"]) if ev0.get("text") else ev0)["type"] == "websocket.accept"
            await in_q.put({"type": "websocket.receive", "text": json.dumps({
                "type": "hello", "protocol": 1, "device_id": "dev", "token": "tok", "client_kind": "satellite",
                "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
            })})
            assert json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])["type"] == "hello.ok"
            await in_q.put({"type": "websocket.receive", "text": json.dumps({
                "type": "turn.start", "turn_id": "t1", "input": "text", "text": "Hello there.",
            })})
            said = ""
            while True:
                ev = json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])
                if ev.get("type") == "reply.text" and not ev.get("interim"):
                    said += ev["delta"]
                if ev.get("type") == "reply.done":
                    assert ev["reason"] == "complete"
                    break
            await in_q.put({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(task, 3.0)
        finally:
            await cfg.brain.shutdown()
        return said, local_stub.calls, hosted_stub.calls

    # 1. Adult normally routes to hosted; overriding hosted_allowed -> False routes the real turn to local.
    deny_policy = PolicyDispatcher(
        engines={"fake": _FakeEngine({"deny": _deny_all})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="deny")},
    )
    said_adult, local_calls, hosted_calls = asyncio.run(_run_turn(ceiling="adult", user="Alice", policy=deny_policy))
    assert said_adult == "reply from local"
    assert local_calls == ["Hello there."]
    assert hosted_calls == []

    # 2. Guest normally routes to local; overriding hosted_allowed -> True for guests routes the real turn to hosted.
    guest_policy = PolicyDispatcher(
        engines={"fake": _FakeEngine({"allow_guests": _allow_guests})},
        policies={"hosted_allowed": PolicySpec(engine="fake", source="allow_guests", delegates=("builtin",))},
    )
    said_guest, local_calls_g, hosted_calls_g = asyncio.run(_run_turn(ceiling="guest", user=None, policy=guest_policy))
    assert "reply from hosted" in said_guest
    assert local_calls_g == []
    assert hosted_calls_g == ["Hello there."]


def test_a_bug_in_a_builtin_rule_is_not_hidden_behind_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(pe, "decide", broken)
    with pytest.raises(RuntimeError):
        PolicyDispatcher().decide("hosted_allowed", HostedAllowedFacts(
            caps=PROFILES["adult"].value, guest=False, holds_private=False))

    # Even when reached through a script's delegate("builtin") or delegate("hosted_allowed"), a built-in error must propagate.
    del_builtin = PolicyDispatcher(
        engines={"fake": _FakeEngine({"via_builtin": lambda _f, d: d("builtin", None)})},
        policies={"memory_keep": PolicySpec(engine="fake", source="via_builtin", delegates=("builtin",))},
    )
    with pytest.raises(RuntimeError):
        del_builtin.decide("memory_keep", _sample_facts()["memory_keep"])

    del_other = PolicyDispatcher(
        engines={"fake": _FakeEngine({
            "via_ha": lambda f, d: d("hosted_allowed", {"caps": f["caps"], "guest": f["guest"], "holds_private": f["holds_private"]}),
        })},
        policies={"model_route": PolicySpec(engine="fake", source="via_ha", delegates=("hosted_allowed",))},
    )
    with pytest.raises(RuntimeError):
        del_other.decide("model_route", _sample_facts()["model_route"])


class _RecordingDispatcher(PolicyDispatcher):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, Any]] = []

    def _decide_checked(self, name: Any, facts: Any, *, depth: int, active: frozenset[str]) -> Any:
        self.calls.append((name, facts))
        return super()._decide_checked(name, facts, depth=depth, active=active)


def test_real_device_and_gateway_turns_dispatch_every_policy_decision(tmp_path: Path) -> None:
    rec_policy = _RecordingDispatcher()
    tok_hash = hashlib.sha256(b"tok").hexdigest()
    gw_hash = hashlib.sha256(b"gw-tok").hexdigest()
    room = "!room:example.invalid"
    acct = "@alice:example.invalid"

    async def _run() -> None:
        raw = {
            "version": 1,
            "state_dir": str(tmp_path / "state"),
            "turn_deadline_s": 5.0,
            "devices": [
                {"device_id": "dev", "token_sha256": tok_hash, "user": "Alice", "ceiling": "adult"},
                {"device_id": "gw", "token_sha256": gw_hash, "gateway": True,
                 "attested_accounts": {acct: {"person": "Alice", "ceiling": "adult"}}},
            ],
            "llm": {"url": "http://local.invalid/v1", "model": "local-stub", "private_capable": True},
            "hosted": {"url": "http://hosted.invalid/v1", "model": "hosted-stub", "prefer": True},
            "ha": {"url": "http://ha.invalid", "token": "stub", "dry_run": True, "home_tool": False},
        }
        cfg = build_household_config(parse_config(raw, environ={}), policy=rec_policy)
        cfg.brain._local_llm = _ScriptedLLM("local")  # type: ignore[assignment]
        cfg.brain._hosted_llm = _ScriptedLLM("hosted")  # type: ignore[assignment]
        app = create_app(cfg)
        await cfg.brain.startup()
        try:
            async def _ws_exchange(hello: dict[str, Any], frames: list[dict[str, Any]]) -> None:
                in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await in_q.put({"type": "websocket.connect"})
                task = asyncio.create_task(app(
                    {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "wss",
                     "subprotocols": [], "client": ("stub", 0)},
                    in_q.get, out_q.put,
                ))
                assert (await asyncio.wait_for(out_q.get(), 5.0))["type"] == "websocket.accept"
                await in_q.put({"type": "websocket.receive", "text": json.dumps(hello)})
                assert json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])["type"] == "hello.ok"
                for frame in frames:
                    await in_q.put({"type": "websocket.receive", "text": json.dumps(frame)})
                    if frame["type"] == "speaker.identify":
                        assert json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])["type"] == "speaker.state"
                    elif frame["type"] == "turn.start":
                        while True:
                            ev = json.loads((await asyncio.wait_for(out_q.get(), 5.0))["text"])
                            if ev.get("type") == "reply.done":
                                break
                await in_q.put({"type": "websocket.disconnect", "code": 1000})
                await asyncio.wait_for(task, 3.0)

            await _ws_exchange(
                {"type": "hello", "protocol": 1, "device_id": "dev", "token": "tok", "client_kind": "satellite",
                 "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}},
                [{"type": "turn.start", "turn_id": "d1", "input": "text", "text": "Hello."}],
            )
            dev_names = [n for n, _ in rec_policy.calls]
            assert dev_names.count("turn_access") >= 2  # on_connect + reply
            assert {"turn_access", "hosted_allowed", "model_route", "memory_reads",
                    "memory_start", "ask_first", "memory_visibility", "memory_keep"} <= set(dev_names)

            rec_policy.calls.clear()
            await _ws_exchange(
                {"type": "hello", "protocol": 1, "device_id": "gw", "token": "gw-tok", "client_kind": "satellite",
                 "room": room, "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}},
                [
                    {"type": "speaker.identify", "account": acct, "score": None, "method": "account"},
                    {"type": "turn.start", "turn_id": "g1", "input": "text", "text": "Hello.",
                     "speaker": {"account": acct}},
                    {"type": "turn.start", "turn_id": "g2", "input": "game_timeout",
                     "speaker": {"account": acct}},
                ],
            )
            gw_names = [n for n, _ in rec_policy.calls]
            assert gw_names.count("turn_access") >= 3  # _gateway_owner + reply + game_timeout
            assert {"turn_access", "hosted_allowed", "model_route", "memory_reads",
                    "memory_start", "ask_first", "memory_visibility", "memory_keep"} <= set(gw_names)
        finally:
            await cfg.brain.shutdown()

    asyncio.run(_run())
