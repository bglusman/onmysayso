"""End-to-end tests for light routes (model and exact target pickers) through the decision router and WebSocket gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_providers.opencode_go import BillingSourceError, OpenCodeGoError
from onmysayso_tools.ha import Device
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.light_routes import LIGHT_OFF_ROUTE, LIGHT_ON_ROUTE, LIGHT_ROUTES, prepare_light_off_choice
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.authority import dispatch_skill, dispatch_tool, offered_tools, skill_refusal, target_offered_names
from household.brain import build_household_config
from household.config import parse_config
from household.gateway import SlotState, SlotView
from household.home_route import switch_directive
from household.policy import decide_turn
from household.skill_spec import SkillRegistry, SkillStatus
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeLLM


class _FakeHA:
    """In-memory Home Assistant stand-in matching ``HomeTool``'s contract."""

    def __init__(
        self,
        *,
        exposed: list[Device] | None = None,
        screen: list[tuple[str, str]] | None = None,
        targets: list[str] | None = None,
        ok: bool = True,
        changed: bool = True,
        speech: str = "Turned off the light",
        code: str | None = None,
    ) -> None:
        self.exposed = exposed if exposed is not None else [
            Device("Kitchen Lights", "light", "light.kitchen"),
            Device("Office Lamp", "light", "light.office_lamp"),
            Device("Den Spots", "light", "light.den_spots"),
            Device("Bedroom Fan", "fan", "fan.bedroom"),
            Device("Porch Plug", "switch", "switch.porch_plug"),
            Device("Front Door", "lock", "lock.front"),
            Device("Garage Door", "cover", "cover.garage"),
            Device("Entry Camera", "camera", "camera.entry"),
        ]
        self.screen = screen if screen is not None else [
            ("Front Door", "lock"),
            ("Garage Door", "cover"),
            ("Entry Camera", "camera"),
        ]
        self.targets = targets
        self.ok = ok
        self.changed = changed
        self.speech = speech
        self.code = code
        self.asked: list[str] = []

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        return list(self.exposed)[:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return list(self.screen)

    def state(self, _entity_id: str) -> dict[str, Any]:
        return {}

    def converse(self, text: str) -> dict[str, Any]:
        self.asked.append(text)
        out: dict[str, Any] = {
            "ok": self.ok,
            "changed": self.changed if self.ok else False,
            "speech": self.speech,
            "targets": list(self.targets) if self.targets is not None else [],
        }
        if self.code is not None:
            out["code"] = self.code
        return out


class _ScriptedDecisionClient:
    """In-memory decision client returning route scores on route calls and target scores on option-pick calls."""

    def __init__(
        self,
        *,
        route: str = "light_off",
        target: str | None = "Den Spots",
        target_scores: dict[str, float] | None = None,
        target_error: Exception | None = None,
        target_delay_s: float = 0.0,
    ) -> None:
        self.route = route
        self.target = target
        self.target_scores = target_scores
        self.target_error = target_error
        self.target_delay_s = target_delay_s
        self.calls: list[tuple[str, str, str, dict[str, str]]] = []
        self.route_calls: list[dict[str, str]] = []
        self.target_calls: list[dict[str, str]] = []

    def choose(
        self, model: str, state: str, instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        opts = dict(options)
        self.calls.append((model, state, instructions, opts))
        if "light_on" in opts or "light_off" in opts:
            self.route_calls.append(opts)
            return {k: (0.97 if k == self.route else 0.015) for k in opts}, None, 8.0
        self.target_calls.append(opts)
        if self.target_delay_s > 0:
            time.sleep(self.target_delay_s)
        if self.target_error is not None:
            raise self.target_error
        if self.target_scores is not None:
            return dict(self.target_scores), None, 8.0
        chosen = self.target if self.target is not None else "none"
        others = max(1, len(opts) - 1)
        return {k: (0.94 if k == chosen else 0.06 / others) for k in opts}, None, 8.0


def _routes(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        json.loads(r.getMessage().removeprefix("core_turn "))["route"]
        for r in caplog.records
        if r.getMessage().startswith("core_turn ")
    ]


def _make_routed_app(
    tmp_path: Path,
    local: FakeLLM,
    decision_client: _ScriptedDecisionClient,
    ha: _FakeHA,
    *,
    decisions_cfg: dict[str, Any] | None = None,
    skills: SkillRegistry | None = None,
    turn_deadline_s: float = 5.0,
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
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, skills=skills, decision_client=decision_client)
    cfg.brain._local_llm = local  # type: ignore[union-attr]
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    cfg.brain._home = home  # type: ignore[union-attr]
    return create_app(cfg), cfg


def test_decisions_routes_and_target_picker_config_validation() -> None:
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": "/tmp/hh-test-light-routes",
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    }
    default_cfg = parse_config(base).decisions
    assert default_cfg.router == "auto"
    assert default_cfg.routes == ("timers", "lights")
    assert default_cfg.target_picker == "model"
    assert parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["lights", "lights"]}}).decisions.routes == ("lights",)
    assert parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["timers", "lights"], "target_picker": "exact"}}).decisions.target_picker == "exact"
    with pytest.raises(ValueError, match="decisions.target_picker"):
        parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["lights"], "target_picker": "fuzzy"}})


def test_model_picker_switches_using_only_offered_light_names_and_keeps_word_light(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    local = FakeLLM()
    ha = _FakeHA(speech="Done")
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )
    replies: list[list[Any]] = []

    offered_pairs = [(d.name, d.domain) for d in ha.exposed]
    assert switch_directive("lights off in the den", offered_pairs) is None
    assert switch_directive("kill the office lamp", offered_pairs) is None
    assert switch_directive("lights on in the den", offered_pairs) is None

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                steps = (
                    ("light_off", "Den Spots", "lights off in the den"),
                    ("light_off", "Office Lamp", "kill the office lamp"),
                    ("light_on", "Den Spots", "lights on in the den"),
                )
                for n, (route, target, text) in enumerate(steps):
                    client.route = route
                    client.target = target
                    await s.send({"type": "turn.start", "turn_id": f"lt-{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert ha.asked == [
        "turn off the Den Spots",
        "turn off the Office Lamp",
        "turn on the Den Spots",
    ]
    assert [_text_of(r) for r in replies] == ["Done.", "Done.", "Done."]
    assert len(client.route_calls) == 3
    assert len(client.target_calls) == 3
    target_instructions = [inst for _, _, inst, opts in client.calls if "light_on" not in opts and "light_off" not in opts]
    assert all("offered light" in inst for inst in target_instructions)
    for target_opts in client.target_calls:
        assert set(target_opts) == {"Kitchen Lights", "Office Lamp", "Den Spots", "none"}
        assert "Bedroom Fan" not in target_opts
        assert "Porch Plug" not in target_opts
        assert "Front Door" not in target_opts
        assert "Garage Door" not in target_opts
        assert "Entry Camera" not in target_opts
    assert _routes(caplog) == [
        {"via": "decision", "skill": "light_off", "tools": [HOME_TOOL]},
        {"via": "decision", "skill": "light_off", "tools": [HOME_TOOL]},
        {"via": "decision", "skill": "light_on", "tools": [HOME_TOOL]},
    ]


def test_model_picker_low_confidence_wrong_pick_and_none_fall_through(tmp_path: Path) -> None:
    cases = [
        ("none", {"Kitchen Lights": 0.05, "Office Lamp": 0.05, "Den Spots": 0.05, "none": 0.85}),
        ("low_conf", {"Kitchen Lights": 0.05, "Office Lamp": 0.25, "Den Spots": 0.65, "none": 0.05}),
        ("small_margin", {"Kitchen Lights": 0.01, "Office Lamp": 0.60, "Den Spots": 0.75, "none": 0.01}),
        ("wrong_key", {"Kitchen Lights": 0.01, "Office Lamp": 0.01, "Front Door": 0.97, "none": 0.01}),
    ]

    for label, scores in cases:
        local = FakeLLM()
        ha = _FakeHA()
        client = _ScriptedDecisionClient(route="light_off", target_scores=scores)
        app, cfg = _make_routed_app(
            tmp_path / label,
            local,
            client,
            ha,
            decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"], "target_picker": "model"},
        )

        async def case(a: Any = app, c: Any = cfg, lbl: str = label) -> None:
            await c.brain.startup()
            try:
                async with _WSSession(a) as s:
                    await s.hello("hh-alice", "alice-secret-token")
                    await s.send({"type": "turn.start", "turn_id": f"wc-{lbl}", "input": "text", "text": "lights off in the den"})
                    await s.until("reply.done")
            finally:
                await c.brain.shutdown()

        asyncio.run(case())
        assert len(client.route_calls) == 1, label
        assert len(client.target_calls) == 1, label
        assert ha.asked == [], label
        assert len(local.requests) >= 1, label


def test_model_picker_error_timeout_and_billing_fall_through(tmp_path: Path) -> None:
    for label, err, delay in (
        ("error", OpenCodeGoError("boom"), 0.0),
        ("timeout", None, 1.5),
        ("billing", BillingSourceError("no credit"), 0.0),
    ):
        local = FakeLLM()
        ha = _FakeHA()
        client = _ScriptedDecisionClient(route="light_off", target_error=err, target_delay_s=delay)
        app, cfg = _make_routed_app(
            tmp_path / label,
            local,
            client,
            ha,
            decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
            turn_deadline_s=1.0 if delay else 5.0,
        )

        async def case(a: Any = app, c: Any = cfg, lbl: str = label) -> None:
            await c.brain.startup()
            try:
                async with _WSSession(a) as s:
                    await s.hello("hh-alice", "alice-secret-token")
                    await s.send({"type": "turn.start", "turn_id": f"er-{lbl}", "input": "text", "text": "lights off in the den"})
                    await s.until("reply.done")
            finally:
                await c.brain.shutdown()

        asyncio.run(case())
        assert len(client.route_calls) == 1, label
        assert len(client.target_calls) == 1, label
        assert ha.asked == [], label
        assert len(local.requests) >= 1, label
        if label == "billing":
            assert cfg.brain._skill_router.disabled is True  # type: ignore[union-attr]


def test_exact_picker_never_sends_light_names_to_decision_model(tmp_path: Path) -> None:
    from household.llm import CancelHandle
    from household.skill_router import run_routed_skill

    local = FakeLLM()
    ha = _FakeHA(speech="Done")
    client = _ScriptedDecisionClient(route="light_off")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"], "target_picker": "exact"},
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                # Partial wording missed by home_route falls through to LLM with zero target-picker call
                await s.send({"type": "turn.start", "turn_id": "ex-1", "input": "text", "text": "lights off in the den"})
                replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.target_calls == []
    assert ha.asked == []
    assert len(local.requests) >= 1

    # Calling run_routed_skill directly verifies exact mode switches full offered name with word "light"
    # and still makes zero target-picker calls.
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=cfg.brain._skills, mcp=None, home=cfg.brain._home), None, "Alice", "s")  # type: ignore[arg-type]
    turn_log = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, mark=lambda _n: None)
    spoken = run_routed_skill(
        "switch off the den spots",
        router=cfg.brain._skill_router,  # type: ignore[union-attr]
        registry=cfg.brain._skills,
        ctx=ctx,
        decision=dec,
        mcp=None,
        still_valid=lambda: True,
        cancel=CancelHandle(),
        on_tool=lambda _r: None,
        turn_log=turn_log,
    )
    assert spoken == "Done."
    assert client.target_calls == []
    assert ha.asked == ["turn off the Den Spots"]


def test_home_route_still_runs_first_and_is_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    local = FakeLLM()
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="light_off")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "hr", "input": "text", "text": "kitchen lights off please"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert local.requests == []
    assert ha.asked == ["turn off the kitchen lights"]


def test_light_routes_not_offered_to_llm_and_cannot_be_dispatched_by_route_name(tmp_path: Path) -> None:
    local = FakeLLM()
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="none")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "nl", "input": "text", "text": "lights off in the attic"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(local.requests) >= 1
    offered = set(local.requests[0]["tools"])
    assert HOME_TOOL in offered
    assert offered.isdisjoint({"light_on", "light_off"})

    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=cfg.brain._skills, mcp=None, home=cfg.brain._home), None, "Alice", "s")  # type: ignore[arg-type]
    assert dispatch_tool("light_off", {"request": "turn off the Den Spots"}, ctx, decision=dec).startswith("error: unknown tool")
    assert HOME_TOOL in {t.name for t in offered_tools(decision=dec, home=cfg.brain._home, skills=cfg.brain._skills)}
    assert {"light_on", "light_off"}.isdisjoint({t.name for t in offered_tools(decision=dec, home=cfg.brain._home, skills=cfg.brain._skills)})


def test_router_off_leaves_lights_behaviour_unchanged(tmp_path: Path) -> None:
    local = FakeLLM()
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="light_off")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "off", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "off", "input": "text", "text": "lights off in the den"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert ha.asked == []
    assert len(local.requests) >= 1


@pytest.mark.parametrize(
    "utterance",
    [
        "lights off in the den and lock the front door",
        "lights off in 5 minutes",
        "don't turn off the lights in the den",
        "lights off in the den if I leave",
        "could you get the office lamp?",
        "get the office lamp off",
        "put out the kitchen lights",
        "turn off the front door",
        "turn off the garage door",
        "turn it off",
    ],
)
def test_doubtful_or_restricted_requests_fall_through_without_target_call_or_ha(
    tmp_path: Path, utterance: str
) -> None:
    local = FakeLLM()
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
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
    assert len(client.route_calls) == 1
    assert client.target_calls == []
    assert ha.asked == []
    assert len(local.requests) >= 1


@pytest.mark.parametrize("mode", ["failed", "timeout", "unchanged"])
def test_failed_or_timed_out_home_route_does_not_retry_via_light_route(
    tmp_path: Path, mode: str
) -> None:
    class _FailingHA(_FakeHA):
        def converse(self, text: str) -> dict[str, Any]:
            self.asked.append(text)
            if mode == "timeout":
                raise TimeoutError("ha timed out")
            if mode == "failed":
                return {"ok": False, "changed": False, "speech": "error", "targets": []}
            return {"ok": True, "changed": False, "speech": "already off", "targets": []}

    local = FakeLLM()
    ha = _FailingHA()
    client = _ScriptedDecisionClient(route="light_off")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "ft", "input": "text", "text": "kitchen lights off please"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.asked == ["turn off the kitchen lights"]
    assert client.calls == []
    assert len(local.requests) >= 1


def test_routed_light_switch_preserves_follow_up_it(tmp_path: Path) -> None:
    local = FakeLLM()
    ha = _FakeHA(speech="Done")
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "it-1", "input": "text", "text": "kitchen lights off please"})
                replies.append(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "it-2", "input": "text", "text": "lights off in the den"})
                replies.append(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "it-3", "input": "text", "text": "turn it on"})
                replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert ha.asked == [
        "turn off the kitchen lights",
        "turn off the Den Spots",
        "turn on the den spots",
    ]
    assert _text_of(replies[1]) == "Done."


def test_private_guest_and_child_gateway_turns_denied_for_light_routes(tmp_path: Path) -> None:
    local = FakeLLM()
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            # Private turn and off-the-record turn on adult device
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "p1", "input": "text", "privacy_hint": "private", "text": "lights off in the den"})
                await s.until("reply.done")
                await s.send({"type": "turn.start", "turn_id": "p2", "input": "text", "privacy_hint": "off_the_record", "text": "lights off in the den"})
                await s.until("reply.done")
                # Follow-up turn whose context holds private content
                await s.send({"type": "turn.start", "turn_id": "p3", "input": "text", "text": "lights off in the den"})
                await s.until("reply.done")
            # Child device
            async with _WSSession(app) as s:
                await s.hello("hh-kid", "kid-secret-token")
                await s.send({"type": "turn.start", "turn_id": "c1", "input": "text", "text": "lights off in the den"})
                await s.until("reply.done")
            # Guest via gateway
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@gus:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({"type": "turn.start", "turn_id": "g1", "input": "text", "speaker": {"account": "@gus:example.org"}, "text": "lights off in the den"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert client.target_calls == []
    assert ha.asked == []
    assert len(local.requests) >= 5

    # Direct authority checks also refuse private, off_the_record, guest, and child turns.
    registry = SkillRegistry(LIGHT_ROUTES)
    home = cfg.brain._home
    for mode in ("private", "off_the_record"):
        priv = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
        assert skill_refusal(LIGHT_OFF_ROUTE, decision=priv) is not None
        assert skill_refusal(LIGHT_ON_ROUTE, decision=priv) is not None
        ctx = ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Alice", "s", private=True)  # type: ignore[arg-type]
        assert dispatch_skill(LIGHT_OFF_ROUTE, {"request": "turn off the Den Spots"}, ctx, decision=priv).status is SkillStatus.REFUSED

    guest_slot = SlotView(account="@gus:example.org", state=SlotState.IDENTIFIED, person="Gus", ceiling="guest", caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL)
    guest_dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=guest_slot)
    assert skill_refusal(LIGHT_OFF_ROUTE, decision=guest_dec) is not None
    assert dispatch_skill(LIGHT_OFF_ROUTE, {"request": "turn off the Den Spots"}, ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Gus", "s", guest=True), decision=guest_dec).status is SkillStatus.REFUSED  # type: ignore[arg-type]

    child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    assert skill_refusal(LIGHT_OFF_ROUTE, decision=child_dec) is not None
    assert dispatch_skill(LIGHT_OFF_ROUTE, {"request": "turn off the Den Spots"}, ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Sam", "s", child=True), decision=child_dec).status is SkillStatus.REFUSED  # type: ignore[arg-type]


def test_gateway_adult_without_locks_cannot_see_locks_or_bypass_lock_screening(tmp_path: Path) -> None:
    ha = _FakeHA(targets=["lock.front"], speech="Done")
    local = FakeLLM()
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({"type": "turn.start", "turn_id": "bp", "input": "text", "speaker": {"account": "@alice:example.org"}, "text": "lights off in the den"})
                replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    # Post-check in HomeTool.run detects lock.front in reply and refuses to let the LLM retry.
    assert local.requests == []
    assert ha.asked == ["turn off the Den Spots"]
    assert "not allowed to change" in _text_of(replies[0]).lower()
    assert len(client.target_calls) == 1
    assert "Front Door" not in client.target_calls[0]
    assert "Garage Door" not in client.target_calls[0]

    # target_offered_names omits locks/covers when Cap.LOCKS is absent.
    slot = SlotView(account="@alice:example.org", state=SlotState.IDENTIFIED, person="Alice", ceiling="adult", caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL | Cap.HOSTED_MODELS)
    dec_no_locks = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    ctx = ToolContext(SimpleNamespace(home=cfg.brain._home, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    offered = target_offered_names(HOME_TOOL, ctx, decision=dec_no_locks)
    assert ("Den Spots", "light") in offered
    assert ("Front Door", "lock") not in offered
    assert ("Garage Door", "cover") not in offered

    # Direct dispatch_skill for a lock request without Cap.LOCKS is refused before calling HA.
    ha.asked.clear()
    res = dispatch_skill(LIGHT_OFF_ROUTE, {"request": "unlock the Front Door"}, ctx, decision=dec_no_locks)
    assert res.status is SkillStatus.REFUSED
    assert ha.asked == []


def test_unscreened_device_list_fails_closed_for_no_locks_turn(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.names = [("Den Spots", "light")]
    # Simulate restricted_names failing so screen_names remains None.
    ha.restricted_names = lambda: (_ for _ in ()).throw(RuntimeError("ha down"))  # type: ignore[method-assign]
    slot = SlotView(account="@alice:example.org", state=SlotState.IDENTIFIED, person="Alice", ceiling="adult", caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL | Cap.HOSTED_MODELS)
    dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    ctx = ToolContext(SimpleNamespace(home=home, mcp=None, skills=SkillRegistry(LIGHT_ROUTES)), None, "Alice", "s")  # type: ignore[arg-type]
    res = dispatch_skill(LIGHT_OFF_ROUTE, {"request": "turn off the Den Spots"}, ctx, decision=dec)
    assert res.status is SkillStatus.REFUSED
    assert "not available yet" in res.reason.lower()
    assert ha.asked == []


def test_target_offered_names_returns_empty_without_device_control_or_on_mcp_close(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(home=home, mcp=None), None, "Sam", "s")  # type: ignore[arg-type]
    assert target_offered_names(HOME_TOOL, ctx, decision=child_dec) == ()

    adult_dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    closed_mcp = SimpleNamespace(closed_by="ext", offers=lambda: [])
    ctx_closed = ToolContext(SimpleNamespace(home=home, mcp=closed_mcp), None, "Alice", "s")  # type: ignore[arg-type]
    assert target_offered_names(HOME_TOOL, ctx_closed, decision=adult_dec) == ()
    assert skill_refusal(LIGHT_OFF_ROUTE, decision=adult_dec, mcp=closed_mcp) is not None  # type: ignore[arg-type]


def test_gateway_excludes_duplicate_and_non_light_colliding_names_from_picker(tmp_path: Path) -> None:
    ha = _FakeHA(
        exposed=[
            Device("Den", "light", "light.den"),
            Device("Den", "media_player", "media_player.den"),
            Device("Hall Light", "light", "light.hall_1"),
            Device("hall light", "light", "light.hall_2"),
            Device("Office Lamp", "light", "light.office_lamp"),
        ],
        screen=[],
    )
    local = FakeLLM()
    client = _ScriptedDecisionClient(route="light_off", target="Office Lamp")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "dup-1", "input": "text", "text": "lights off in the den"})
                await s.until("reply.done")
                await s.send({"type": "turn.start", "turn_id": "dup-2", "input": "text", "text": "lights off in the hall"})
                await s.until("reply.done")
                await s.send({"type": "turn.start", "turn_id": "ok-1", "input": "text", "text": "kill the office lamp"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.asked == ["turn off the Office Lamp"]
    assert len(client.target_calls) == 1
    assert set(client.target_calls[0]) == {"Office Lamp", "none"}


def test_light_route_miss_does_not_rewrite_to_similar_switch(tmp_path: Path) -> None:
    class _MissThenSwitchHA(_FakeHA):
        def converse(self, text: str) -> dict[str, Any]:
            self.asked.append(text)
            if "Socket" in text:
                return {"ok": True, "changed": True, "speech": "Turned off socket", "targets": ["switch.porch_socket"]}
            return {"ok": False, "changed": False, "speech": "No valid targets", "code": "no_valid_targets", "targets": []}

    ha = _MissThenSwitchHA(
        exposed=[
            Device("Porch", "light", "light.porch"),
            Device("Porch Light Socket", "switch", "switch.porch_socket"),
            Device("Office Lamp", "light", "light.office_lamp"),
            Device("Office Lamp Light Plug", "switch", "switch.office_plug"),
        ],
        screen=[],
    )
    local = FakeLLM()
    client = _ScriptedDecisionClient(route="light_off", target="Office Lamp")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                # Even if a light route somehow runs with a missing entity, HomeTool must not rewrite to a switch.
                await s.send({"type": "turn.start", "turn_id": "mr-1", "input": "text", "text": "kill the office lamp"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    # Office Lamp is blocked because "Office Lamp light" is a subset of "Office Lamp Light Plug" (switch).
    assert ha.asked == []

    # Direct dispatch_skill test on a safe light whose HA converse returns no_valid_targets while a similarly
    # named switch strictly outscores it in closest_name (overlap 2 vs 1) proves retry_on_miss=False plumbing.
    ha2 = _MissThenSwitchHA(
        exposed=[
            Device("Studio", "light", "light.studio"),
            Device("Studio Light Socket", "switch", "switch.studio_socket"),
        ],
        screen=[],
    )
    home2 = HomeTool(ha2)  # type: ignore[arg-type]
    home2.refresh()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=SkillRegistry(LIGHT_ROUTES), home=home2, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    res = dispatch_skill(LIGHT_OFF_ROUTE, {"request": "turn off the Studio light"}, ctx, decision=dec)
    assert res.status is SkillStatus.FAILED
    assert ha2.asked == ["turn off the Studio light"]
    # Positive control: regular dispatch_tool (retry_on_miss=True default) DOES rewrite to the switch.
    ha2.asked.clear()
    out = dispatch_tool(HOME_TOOL, {"request": "turn off the Studio light"}, ctx, decision=dec)
    assert out.startswith("done:")
    assert ha2.asked == ["turn off the Studio light", "turn off the Studio Light Socket"]


def test_no_locks_turn_keeps_cover_collision_screening_without_offering_covers(tmp_path: Path) -> None:
    ha = _FakeHA(
        exposed=[
            Device("Patio Lamp", "light", "light.patio_lamp"),
            Device("Patio Light", "cover", "cover.patio_light"),
            Device("Sunroom Light", "light", "light.sunroom"),
            Device("Sunroom Light Shade", "cover", "cover.sunroom_shade"),
            Device("Office Lamp", "light", "light.office_lamp"),
        ],
        screen=[("Patio Light", "cover"), ("Sunroom Light Shade", "cover")],
    )
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    slot = SlotView(
        account="@alice:example.org",
        state=SlotState.IDENTIFIED,
        person="Alice",
        ceiling="adult",
        caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL | Cap.HOSTED_MODELS,
    )
    dec_no_locks = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    ctx = ToolContext(SimpleNamespace(home=home, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    offered = target_offered_names(HOME_TOOL, ctx, decision=dec_no_locks)
    assert ("Patio Light", "cover") not in offered
    assert ("Sunroom Light Shade", "cover") not in offered
    # Cover collisions still block Patio Lamp / Sunroom Light on allow_locks=False turns.
    assert prepare_light_off_choice("turn off the patio light", offered) is None
    assert prepare_light_off_choice("lights off in the sunroom", offered) is None
    # Safe non-colliding lights remain offered, and cover names never enter ChoiceRequest.options.
    req = prepare_light_off_choice("kill the office lamp", offered)
    assert req is not None
    assert "Office Lamp" in req.options
    assert "Patio Light" not in req.options
    assert "Sunroom Light Shade" not in req.options


def test_confident_wrong_pick_does_not_switch_unrelated_light(tmp_path: Path) -> None:
    ha = _FakeHA(speech="Done")
    local = FakeLLM()
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, text in enumerate(("flick off the heater", "snap off the tv", "kill the office lamp")):
                    await s.send({"type": "turn.start", "turn_id": f"wp-{n}", "input": "text", "text": text})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.asked == []
    # "heater" and "tv" are refused before the picker call; "kill the office lamp" reaches the picker and is
    # refused by the grounding check when the model confidently picks "Den Spots".
    assert len(client.target_calls) == 1
    assert len(local.requests) >= 3


def test_timed_later_wordings_make_no_target_call(tmp_path: Path) -> None:
    ha = _FakeHA()
    local = FakeLLM()
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, text in enumerate((
                    "turn off the den spots next week",
                    "turn off the den spots shortly",
                    "turn off the den spots momentarily",
                    "turn off the den spots next weekend",
                )):
                    await s.send({"type": "turn.start", "turn_id": f"tm-{n}", "input": "text", "text": text})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.target_calls == []
    assert ha.asked == []
    assert len(local.requests) >= 4


def test_cancel_during_target_pick_returns_promptly_without_ha() -> None:
    import threading

    from household.llm import CancelHandle
    from household.skill_router import SkillRouter, run_routed_skill

    entered = threading.Event()
    release = threading.Event()

    class _BlockingTargetClient:
        def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> Any:
            if "light_off" in options:
                return {k: (0.97 if k == "light_off" else 0.015) for k in options}, None, 1.0
            entered.set()
            release.wait(timeout=5.0)
            return {k: (0.95 if k == "Den Spots" else 0.01) for k in options}, None, 1.0

    ha = _FakeHA()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    registry = SkillRegistry(LIGHT_ROUTES)
    router = SkillRouter(_BlockingTargetClient(), timeout_s=5.0)
    cancel = CancelHandle()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    turn_log = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, mark=lambda _n: None)
    out: list[str | None] = []

    def _work() -> None:
        out.append(run_routed_skill(
            "lights off in the den",
            router=router,
            registry=registry,
            ctx=ctx,
            decision=dec,
            mcp=None,
            still_valid=lambda: True,
            cancel=cancel,
            on_tool=lambda _r: None,
            turn_log=turn_log,
            remaining_s=5.0,
        ))

    th = threading.Thread(target=_work, daemon=True)
    th.start()
    try:
        assert entered.wait(timeout=2.0)
        t0 = time.perf_counter()
        cancel.abort()
        th.join(timeout=1.0)
        elapsed = time.perf_counter() - t0
    finally:
        release.set()
    assert not th.is_alive()
    assert elapsed < 0.5
    assert out == [None]
    assert ha.asked == []


def test_target_pick_uses_remaining_budget_after_route_call() -> None:
    from household.llm import CancelHandle
    from household.skill_router import SkillRouter, run_routed_skill

    seen_remaining: list[float | None] = []

    class _SlowRouteClient:
        def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> Any:
            if "light_off" in options:
                time.sleep(0.3)
                return {k: (0.97 if k == "light_off" else 0.015) for k in options}, None, 1.0
            return {k: (0.95 if k == "Den Spots" else 0.01) for k in options}, None, 1.0

    class _RecordingRouter(SkillRouter):
        def choose_option(self, text: str, options: Any, **kwargs: Any) -> str | None:
            if kwargs.get("stage") == "pick":
                seen_remaining.append(kwargs.get("remaining_s"))
            return super().choose_option(text, options, **kwargs)

    ha = _FakeHA()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    registry = SkillRegistry(LIGHT_ROUTES)
    router = _RecordingRouter(_SlowRouteClient(), timeout_s=2.0, deadline_fraction=1.0)
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    turn_log = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, mark=lambda _n: None)

    run_routed_skill(
        "lights off in the den",
        router=router,
        registry=registry,
        ctx=ctx,
        decision=dec,
        mcp=None,
        still_valid=lambda: True,
        cancel=CancelHandle(),
        on_tool=lambda _r: None,
        turn_log=turn_log,
        remaining_s=1.0,
    )
    assert len(seen_remaining) == 1
    assert seen_remaining[0] is not None
    assert seen_remaining[0] < 0.8


def test_picker_only_failures_trip_picker_backoff(tmp_path: Path) -> None:
    from household.skill_router import SkillRouter

    now = [100.0]
    ha = _FakeHA()
    client = _ScriptedDecisionClient(route="light_off", target_error=OpenCodeGoError("pick failed"))
    local = FakeLLM()
    app, cfg = _make_routed_app(
        tmp_path,
        local,
        client,
        ha,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"]},
    )
    cfg.brain._skill_router = SkillRouter(  # type: ignore[union-attr]
        client,
        backoff_after=2,
        backoff_s=60.0,
        clock=lambda: now[0],
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n in range(3):
                    await s.send({"type": "turn.start", "turn_id": f"pb-{n}", "input": "text", "text": "lights off in the den"})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(client.route_calls) == 3
    # Picker failed on turns 1 and 2; turn 3 skipped picker via backoff.
    assert len(client.target_calls) == 2
    assert ha.asked == []

    # After backoff elapses, picker succeeds and resets its failure counter.
    now[0] += 61.0
    client.target_error = None
    router = cfg.brain._skill_router  # type: ignore[union-attr]
    assert router is not None
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    picked = router.choose_option(
        "lights off in the den",
        {"Den Spots": "Den Spots"},
        instructions="Pick one.",
        decision=dec,
        stage="pick",
    )
    assert picked == "Den Spots"
    assert router._picker_failures == 0


def test_failed_tool_backed_route_does_not_clear_acted_on() -> None:
    from household.llm import CancelHandle
    from household.skill_router import SkillRouter, run_routed_skill

    ha = _FakeHA(ok=False, changed=False, speech="No valid targets", code="no_valid_targets")
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    registry = SkillRegistry(LIGHT_ROUTES)
    client = _ScriptedDecisionClient(route="light_off", target="Den Spots")
    router = SkillRouter(client)
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, home=home, mcp=None), None, "Alice", "s")  # type: ignore[arg-type]
    turn_log = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=("light.kitchen",), must_hear=False, mark=lambda _n: None)
    called: list[tuple[str, dict[str, Any], str]] = []

    run_routed_skill(
        "lights off in the den",
        router=router,
        registry=registry,
        ctx=ctx,
        decision=dec,
        mcp=None,
        still_valid=lambda: True,
        cancel=CancelHandle(),
        on_tool=lambda _r: None,
        turn_log=turn_log,
        on_result=lambda n, a, o: called.append((n, a, o)),
    )
    assert called == []
    assert turn_log.acted_on == ("light.kitchen",)
