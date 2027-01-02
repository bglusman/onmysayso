"""End-to-end tests for timer routes through the decision router, review fixes, and rollback/privacy rules."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_providers.opencode_go import OpenCodeGoError
from onmysayso_tools.outcome import Changed, Failed, went_wrong
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.action_facts import TurnFacts
from household.authority import dispatch_skill, dispatch_tool, offered_tools, skill_refusal, validate_skills
from household.brain import build_household_config
from household.config import parse_config
from household.gateway import SlotState, SlotView
from household.llm import CancelHandle
from household.policy import decide_turn
from household.skill_router import SkillRouter, run_routed_skill
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from household.timers import DeviceTimers, PersistentTimerScheduler
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeDecisionClient, FakeLLM


def _timer_rows(tmp_path: Path) -> list[tuple[str, str, int, int]]:
    rows: list[tuple[str, str, int, int]] = []
    for file in (tmp_path / "state").rglob("*"):
        if not file.is_file() or file.read_bytes()[:15] != b"SQLite format 3":
            continue
        db = sqlite3.connect(file)
        try:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'timers'").fetchone():
                rows += [
                    (str(r[0]), str(r[1]), int(r[2]), int(r[3]))
                    for r in db.execute("SELECT owner, label, duration_s, quiet FROM timers")
                ]
        finally:
            db.close()
    return rows


def _make_routed_app(
    tmp_path: Path,
    local: FakeLLM,
    decision_client: FakeDecisionClient,
    *,
    decisions_cfg: dict[str, Any] | None = None,
    skills: SkillRegistry | None = None,
    turn_deadline_s: float = 5.0,
    people: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "time_scale": 1.0,
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-secret-token"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                    "@gus:example.org": {"person": "Gus", "ceiling": "guest"},
                    "@sam:example.org": {"person": "Sam", "ceiling": "child"},
                },
            },
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
            {
                "device_id": "hh-kid",
                "token_sha256": _sha("kid-secret-token"),
                "user": "Sam",
                "ceiling": "child",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
    }
    if decisions_cfg is not None:
        raw["decisions"] = decisions_cfg
    if people is not None:
        raw["people"] = people
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, skills=skills, decision_client=decision_client)
    cfg.brain._local_llm = local  # type: ignore[union-attr]
    return create_app(cfg), cfg


def _score_for(chosen: str) -> dict[str, float]:
    names = ("timer_set", "timer_query", "timer_list", "timer_cancel", "none")
    return {name: (0.97 if name == chosen else 0.005) for name in names}


def _routes(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        json.loads(r.getMessage().removeprefix("core_turn "))["route"]
        for r in caplog.records
        if r.getMessage().startswith("core_turn ")
    ]


def test_decisions_routes_config_validation() -> None:
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": "/tmp/hh-test-routes",
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    }
    assert parse_config(base).decisions.routes == ("announce", "books", "timers", "lights", "lists", "calendar", "weather", "alarms", "reminders", "calculator", "media",
                                  "clock", "memory", "web", "devices", "recipes", "listening", "learning", "game")
    assert parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["timers", "timers"]}}).decisions.routes == ("timers",)
    with pytest.raises(ValueError, match="unknown group"):
        parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["bogus"]}})
    with pytest.raises(ValueError, match="list of route group names"):
        parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": "timers"}})


def test_all_four_timer_routes_run_without_llm_and_record_builtin_tool(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("timer_set"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["timers"]},
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                steps = (
                    ("timer_set", "set a 5 minute pasta timer"),
                    ("timer_query", "how long is left on my pasta timer?"),
                    ("timer_list", "what timers are running?"),
                    ("timer_cancel", "cancel the pasta timer"),
                    ("timer_cancel", "cancel the pasta timer"),
                )
                for n, (chosen, text) in enumerate(steps):
                    client.scores = _score_for(chosen)
                    await s.send({"type": "turn.start", "turn_id": f"tr-{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "5 minutes" in _text_of(replies[0]).lower()
    assert "pasta" in _text_of(replies[1]).lower()
    assert "pasta" in _text_of(replies[2]).lower()
    assert "cancelled 1 timer" in _text_of(replies[3]).lower()
    assert "no timer called pasta was running" in _text_of(replies[4]).lower()
    assert _timer_rows(tmp_path) == []
    assert _routes(caplog) == [
        {"via": "decision", "skill": "timer_set", "tools": ["set_timer"]},
        {"via": "decision", "skill": "timer_query", "tools": ["query_timer"]},
        {"via": "decision", "skill": "timer_list", "tools": ["list_timers"]},
        {"via": "decision", "skill": "timer_cancel", "tools": ["cancel_timer"]},
        {"via": "decision", "skill": "timer_cancel", "tools": ["cancel_timer"]},
    ]


def test_out_of_range_timer_duration_speaks_tool_reason_without_llm(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("timer_set"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["timers"]},
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "big", "input": "text", "text": "set a timer for 48 hours"})
                replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "can't set a timer of that length" in _text_of(replies[0]).lower()
    assert _timer_rows(tmp_path) == []


def test_timer_routes_not_offered_to_llm_and_cannot_be_dispatched_by_route_name(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("none"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["timers"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "u1", "input": "text", "text": "set a timer for pasta"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(local.requests) >= 1
    offered = set(local.requests[0]["tools"])
    assert {"set_timer", "query_timer", "list_timers", "cancel_timer"} <= offered
    assert offered.isdisjoint({"timer_set", "timer_query", "timer_list", "timer_cancel"})

    # Calling a route by its skill name through dispatch_tool fails closed as unknown tool.
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=cfg.brain._skills, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    assert dispatch_tool("timer_set", {"seconds": 300}, ctx, decision=dec).startswith("error: unknown tool")


@pytest.mark.parametrize(
    "utterance",
    [
        "set a timer for 5 minutes and turn on the light",
        "set a timer for 5 minutes to turn off the light",
        "set a timer for pasta",
        "set two timers for 5 minutes and 10 minutes",
        "set a timer for 5 minutes every day",
    ],
)
def test_compound_or_unparseable_timer_request_falls_through_to_llm(tmp_path: Path, utterance: str) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("timer_set"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["timers"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "fb", "input": "text", "text": utterance})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(local.requests) >= 1
    assert _timer_rows(tmp_path) == []


def test_router_off_leaves_timer_behaviour_unchanged(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("timer_set"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "off", "routes": ["timers"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "off", "input": "text", "text": "set a timer for 5 minutes"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert len(local.requests) >= 1
    assert set(local.requests[0]["tools"]).isdisjoint({"timer_set", "timer_query", "timer_list", "timer_cancel"})


def test_private_guest_and_child_rules_unchanged_for_timer_routes(tmp_path: Path) -> None:
    from onmysayso_tools.timer_routes import CANCEL_TIMER_ROUTE, SET_TIMER_ROUTE, TIMER_ROUTES

    registry = SkillRegistry(TIMER_ROUTES)
    scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", may_say_hosted=lambda: False)
    try:
        # Private & off-the-record turns: refused by skill_refusal and dispatch_skill, and never reach hosted router.
        for mode in ("private", "off_the_record"):
            priv = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
            assert skill_refusal(SET_TIMER_ROUTE, decision=priv) is not None
            dev_timers = DeviceTimers(scheduler, "hh-alice", owner="alice", quiet=False)
            ctx = ToolContext(SimpleNamespace(skills=registry, timers=dev_timers, mcp=None), None, "Alice", "s", private=True)  # type: ignore[arg-type]
            res = dispatch_skill(SET_TIMER_ROUTE, {"seconds": 300, "label": "secret"}, ctx, decision=priv)
            assert res.status is SkillStatus.REFUSED
            assert scheduler.remaining("hh-alice", owner="alice") == []

        # Conversation holding private content: set_timer strips label and appends unnamed-timer note.
        adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
        holds_priv = replace(adult, context_private=True)
        owner_timers = DeviceTimers(scheduler, "hh-alice", owner="alice", quiet=False)
        ctx_priv_ctx = ToolContext(SimpleNamespace(skills=registry, timers=owner_timers, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
        res_priv_ctx = dispatch_skill(SET_TIMER_ROUTE, {"seconds": 300, "label": "clinic"}, ctx_priv_ctx, decision=holds_priv)
        assert res_priv_ctx.status is SkillStatus.OK
        assert "no name" in str(res_priv_ctx.value).lower()
        assert scheduler.remaining("hh-alice", owner="alice") == [("5 minutes", 300)]

        # Guest and child turns never hit hosted router, store quiet (unlabeled) timers, and cannot cancel non-quiet owner timers.
        guest_slot = SlotView(account="@gus:example.org", state=SlotState.IDENTIFIED, person="Gus", ceiling="guest", caps=Cap.LOCAL_ANSWER | Cap.TIMERS)
        guest_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=guest_slot)
        guest_timers = DeviceTimers(scheduler, "matrix-gw", owner="~unknown", quiet=True)
        guest_ctx = ToolContext(SimpleNamespace(skills=registry, timers=guest_timers, mcp=None), None, "Gus", "s", guest=True)  # type: ignore[arg-type]
        guest_set = dispatch_skill(SET_TIMER_ROUTE, {"seconds": 180, "label": "secret"}, guest_ctx, decision=guest_dec)
        assert guest_set.status is SkillStatus.OK
        assert scheduler.remaining("matrix-gw", owner="~unknown") == [("3 minutes", 180)]

        # Seed a non-quiet timer for Sam; a quiet child view may not cancel it.
        scheduler.set_timer("hh-kid", 600, "homework", owner="sam", quiet=False)
        child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
        child_timers = DeviceTimers(scheduler, "hh-kid", owner="sam", quiet=True)
        child_ctx = ToolContext(SimpleNamespace(skills=registry, timers=child_timers, mcp=None), None, "Sam", "s", child=True)  # type: ignore[arg-type]
        child_cancel = dispatch_skill(CANCEL_TIMER_ROUTE, {}, child_ctx, decision=child_dec)
        assert child_cancel.status is SkillStatus.FAILED
        assert scheduler.remaining("hh-kid", owner="sam") == [("homework", 600)]
    finally:
        asyncio.run(scheduler.shutdown())


def test_private_guest_and_child_gateway_turns_never_call_hosted_router(tmp_path: Path) -> None:
    local = FakeLLM()
    client = FakeDecisionClient(scores=_score_for("timer_set"))
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["timers"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "p1", "input": "text", "text": "keep this private, set a timer for 5 minutes"})
                await s.until("reply.done")
            async with _WSSession(app) as s:
                await s.hello("hh-kid", "kid-secret-token")
                await s.send({"type": "turn.start", "turn_id": "c1", "input": "text", "text": "set a timer for 5 minutes"})
                await s.until("reply.done")
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@gus:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({"type": "turn.start", "turn_id": "g1", "input": "text", "speaker": {"account": "@gus:example.org"}, "text": "set a timer for 5 minutes"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert len(local.requests) >= 3
    for req in local.requests:
        assert set(req["tools"]).isdisjoint({"timer_set", "timer_query", "timer_list", "timer_cancel"})


def test_routed_timer_set_and_cancel_roll_back_on_cancel(tmp_path: Path) -> None:
    from onmysayso_tools.timer_routes import CANCEL_TIMER_ROUTE, SET_TIMER_ROUTE, TIMER_ROUTES

    registry = SkillRegistry(TIMER_ROUTES)
    scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", may_say_hosted=lambda: False)
    try:
        dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
        existing_id = scheduler.set_timer("hh-alice", 600, "existing", owner="alice", quiet=False)

        # Stage a timer_set through run_routed_skill, then cancel before completion -> rolled back.
        cancel = CancelHandle()
        dev_timers = DeviceTimers(scheduler, "hh-alice", owner="alice", quiet=False, cancel=cancel)
        ctx = ToolContext(SimpleNamespace(skills=registry, timers=dev_timers, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]

        class _Log:
            def __init__(self) -> None:
                self.ms: dict[str, float] = {}
                self.route: dict[str, Any] = {}
                self.offered_tools: frozenset[str] = frozenset()
                self.facts: TurnFacts | None = None
                self.running: tuple[str, dict[str, Any]] | None = None
                self.acted_on: Any = None
                self.must_hear = False

            def mark(self, _name: str) -> None:
                pass

        log_set = _Log()

        class CancellingClient:
            def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> Any:
                return {k: (0.97 if k == "timer_set" else 0.01) for k in options}, None, 1.0

        # Cancel right after dispatch via a subclassed router won't fire until after run; trigger cancel inside speak.
        orig_speak = SET_TIMER_ROUTE.speak
        cancellable_set = replace(SET_TIMER_ROUTE, speak=lambda r: (cancel.abort(), orig_speak(r))[1])
        reg_set = SkillRegistry((cancellable_set,))
        out = run_routed_skill(
            "set a 5 minute pasta timer",
            router=SkillRouter(CancellingClient()),
            registry=reg_set,
            ctx=ctx,
            decision=dec,
            mcp=None,
            still_valid=lambda: not cancel.is_set(),
            cancel=cancel,
            on_tool=lambda _running: None,
            turn_log=log_set,
        )
        assert out is None
        assert log_set.route["tools"] == ["set_timer"]
        dev_timers.rollback()
        assert log_set.facts is not None
        assert len(log_set.facts.changed) == 1
        assert isinstance(log_set.facts.changed[0], Changed)
        log_set.facts.rolled_back()
        assert log_set.facts.changed == []
        assert scheduler.remaining("hh-alice", owner="alice") == [("existing", 600)]

        # Stage a timer_cancel through run_routed_skill, then cancel before completion -> existing timer survives.
        cancel2 = CancelHandle()
        dev_timers2 = DeviceTimers(scheduler, "hh-alice", owner="alice", quiet=False, cancel=cancel2)
        ctx2 = ToolContext(SimpleNamespace(skills=registry, timers=dev_timers2, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
        orig_cancel_speak = CANCEL_TIMER_ROUTE.speak
        cancellable_cancel = replace(CANCEL_TIMER_ROUTE, speak=lambda r: (cancel2.abort(), orig_cancel_speak(r))[1])
        reg_cancel = SkillRegistry((cancellable_cancel,))
        log_cancel = _Log()

        class CancelRouteClient:
            def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> Any:
                return {k: (0.97 if k == "timer_cancel" else 0.01) for k in options}, None, 1.0

        out2 = run_routed_skill(
            "cancel the existing timer",
            router=SkillRouter(CancelRouteClient()),
            registry=reg_cancel,
            ctx=ctx2,
            decision=dec,
            mcp=None,
            still_valid=lambda: not cancel2.is_set(),
            cancel=cancel2,
            on_tool=lambda _running: None,
            turn_log=log_cancel,
        )
        assert out2 is None
        assert log_cancel.route["tools"] == ["cancel_timer"]
        dev_timers2.rollback()
        assert log_cancel.facts is not None
        assert len(log_cancel.facts.changed) == 1
        assert isinstance(log_cancel.facts.changed[0], Changed)
        log_cancel.facts.rolled_back()
        assert log_cancel.facts.changed == []
        assert scheduler.pending_ids("hh-alice", owner="alice") == [existing_id]
    finally:
        asyncio.run(scheduler.shutdown())


def test_routed_timer_calls_record_turn_facts_when_not_cancelled(tmp_path: Path) -> None:
    from onmysayso_tools.timer_routes import CANCEL_TIMER_ROUTE, SET_TIMER_ROUTE

    scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", may_say_hosted=lambda: False)
    try:
        dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)

        class _Log:
            def __init__(self) -> None:
                self.ms: dict[str, float] = {}
                self.route: dict[str, Any] = {}
                self.offered_tools: frozenset[str] = frozenset()
                self.facts: TurnFacts | None = None
                self.running: tuple[str, dict[str, Any]] | None = None
                self.acted_on: Any = None
                self.must_hear = False

            def mark(self, _name: str) -> None:
                pass

        for route, text in (
            (SET_TIMER_ROUTE, "set a 5 minute pasta timer"),
            (CANCEL_TIMER_ROUTE, "cancel the pasta timer"),
        ):
            cancel = CancelHandle()
            dev_timers = DeviceTimers(scheduler, "hh-alice", owner="alice", quiet=False, cancel=cancel)
            reg = SkillRegistry((route,))
            ctx = ToolContext(SimpleNamespace(skills=reg, timers=dev_timers, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
            turn_log = _Log()
            out = run_routed_skill(
                text,
                router=SkillRouter(FakeDecisionClient(scores={route.name: 0.97, "none": 0.03})),
                registry=reg,
                ctx=ctx,
                decision=dec,
                mcp=None,
                still_valid=lambda: True,
                cancel=cancel,
                on_tool=lambda _running: None,
                turn_log=turn_log,
            )
            assert out is not None
            assert turn_log.facts is not None
            assert len(turn_log.facts.changed) == 1
            assert isinstance(turn_log.facts.changed[0], Changed)
            assert turn_log.facts.called is True
            # Recording under the built-in tool name (set_timer/cancel_timer) marks it staged for rollback.
            turn_log.facts.rolled_back()
            assert turn_log.facts.changed == []
            dev_timers.commit()
    finally:
        asyncio.run(scheduler.shutdown())


def test_readonly_skill_failure_and_refusal_do_not_read_as_successful_lookup(tmp_path: Path) -> None:
    def _fail_plain(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        return SkillResult(SkillStatus.FAILED, reason="upstream unavailable")

    def _fail_crash(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        raise RuntimeError("boom")

    def _refuse_plain(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        return SkillResult(SkillStatus.REFUSED, reason="policy said no")

    ro_plain = Skill(
        name="ro_plain",
        description="Read-only skill returning arbitrary failure reason.",
        examples=("check plain",),
        read_args=lambda _t: {},
        run=_fail_plain,
        speak=lambda _r: "Couldn't check.",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    ro_crash = replace(ro_plain, name="ro_crash", run=_fail_crash)
    ro_refuse = replace(ro_plain, name="ro_refuse", run=_refuse_plain)
    registry = SkillRegistry((ro_plain, ro_crash, ro_refuse))
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, mcp=None, home=None), None, "Alice", "s")  # type: ignore[arg-type]

    for name in ("ro_plain", "ro_crash", "ro_refuse"):
        out = dispatch_tool(name, {}, ctx, decision=dec)
        assert went_wrong(out), (name, out)
        facts = TurnFacts.of("check something", (), skills=registry)
        facts.add("set_timer", {"seconds": 60}, Changed("Timer set.", "the timer is set"))
        facts.add("office_light", {"on": True}, Failed("refused: nope"))
        facts.looked = False
        facts.add(name, {}, out)
        assert facts.looked is False, (name, out)
        assert len(facts.failed) == 1, (name, out)

    # Background Lua program stops when a read-only skill fails with a non-prefixed reason.
    pytest.importorskip("lupa")
    from household.programs import CoreHostTools, _Job

    job = _Job(owner="alice", session="s", device="hh-alice", asked="check", zone=None)
    job.later = ctx
    host = CoreHostTools(ctx, decision=dec, job=job, decide=lambda: dec)
    res = host.call("ro_plain", {})
    assert went_wrong(res)
    assert job.cancel.is_set()


def test_router_non_timeout_errors_and_malformed_scores_back_off_without_sleeping() -> None:
    now = [100.0]
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    skill = Skill(
        name="sample",
        description="Sample skill.",
        examples=("sample",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK),
        speak=lambda _r: "Ok.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )

    for err in (OpenCodeGoError("HTTP 500"), OSError("refused"), ValueError("bad json")):
        now[0] = 100.0
        client = FakeDecisionClient(error=err)
        router = SkillRouter(client, backoff_after=2, backoff_s=60.0, clock=lambda: now[0])
        started = time.perf_counter()
        assert router.choose("sample", (skill,), decision=dec) is None
        assert router.choose("sample", (skill,), decision=dec) is None
        assert router.choose("sample", (skill,), decision=dec) is None
        elapsed = time.perf_counter() - started
        assert len(client.calls) == 2, err
        assert elapsed < 0.5, (err, elapsed)
        now[0] += 61.0
        router.client = FakeDecisionClient(scores={"sample": 0.99, "none": 0.01})
        chosen = router.choose("sample", (skill,), decision=dec)
        assert chosen is not None and chosen.name == "sample"
        assert router._consecutive_failures == 0

    # Malformed scores (missing key / NaN / bool) also back off instead of resetting backoff.
    for bad_scores in ({"sample": 0.99}, {"sample": float("nan"), "none": 0.0}, {"sample": True, "none": 0.0}):
        now[0] = 200.0
        client = FakeDecisionClient(scores=bad_scores)  # type: ignore[arg-type]
        router = SkillRouter(client, backoff_after=2, backoff_s=60.0, clock=lambda: now[0])
        assert router.choose("sample", (skill,), decision=dec) is None
        assert router.choose("sample", (skill,), decision=dec) is None
        assert router.choose("sample", (skill,), decision=dec) is None
        assert len(client.calls) == 2, bad_scores


def test_validate_skills_and_skill_refusal_enforce_target_tool_rules() -> None:
    bad_target = Skill(
        name="bad_route",
        tool="no_such_tool",
        description="Points at nonexistent tool.",
        examples=("bad",),
        read_args=lambda _t: {},
        run=None,
        speak=lambda _r: "Ok.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    with pytest.raises(ValueError, match="unknown target tool"):
        validate_skills(SkillRegistry((bad_target,)))

    wrong_changes = replace(bad_target, name="wrong_changes", tool="set_timer", changes=False)
    with pytest.raises(ValueError, match="does not match tool"):
        validate_skills(SkillRegistry((wrong_changes,)))

    # Target tool cap (DEVICE_CONTROL) is enforced even when the route declares LOCAL_ANSWER.
    home_route = replace(bad_target, name="home_route", tool="home_assistant", changes=False)
    child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    assert skill_refusal(home_route, decision=child_dec) is not None

    # Target tool network flag is enforced even when the route declares egress=False.
    web_route = replace(bad_target, name="web_route", tool="web_search", changes=False, egress=False)
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert skill_refusal(web_route, decision=child_dec) is not None
    assert skill_refusal(web_route, decision=replace(adult, context_private=True)) is not None
    assert skill_refusal(web_route, decision=adult) is None

    # Route skill is never returned in offered_tools.
    reg = SkillRegistry((web_route,))
    names = {t.name for t in offered_tools(decision=adult, skills=reg)}
    assert "web_route" not in names
    assert "web_search" in names
    assert threading.active_count() >= 1


def test_skill_refusal_blocks_private_target_tool_even_when_route_allows_private() -> None:
    from onmysayso_tools.timer_routes import SET_TIMER_ROUTE

    allow_priv_route = replace(SET_TIMER_ROUTE, allow_private=True)
    for mode in ("private", "off_the_record"):
        dec = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
        assert skill_refusal(allow_priv_route, decision=dec) is not None
    normal = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert skill_refusal(allow_priv_route, decision=normal) is None
