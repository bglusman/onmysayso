"""End-to-end tests for the wired ``lights`` form skill and generic form routing through the real gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from evals.lights.fake_home import FakeHome
from evals.lights.run import FakeDecisionClient, run_wired_eval
from onmysayso_providers.opencode_go import OpenCodeGoError
from onmysayso_tools.outside import TurnOutside
from onmysayso_tools.form import (
    OPEN_FORM_TTL_S,
    ChoiceQuestion,
    Field,
    FieldType,
    Form,
    FormKey,
    FormStore,
    HandOn,
    HandOnCounter,
)
from onmysayso_tools.ha import Device, HaError
from onmysayso_tools.home import HomeTool
from onmysayso_tools.outcome import Changed, Unsure
from onmysayso_tools.skill_spec import NONE_OPTION
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from household.llm import CancelHandle
from household.policy import decide_turn
from household.request_log import DIR_NAME as REQUEST_LOG_DIR
from household.skill_router import ROUTER_BACKOFF_REASON, SkillRouter, run_open_form, run_routed_skill
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeLLM


class _HomeHaAdapter:
    """In-memory Home Assistant adapter backed by ``FakeHome`` for real gateway tests."""

    def __init__(self, home: FakeHome) -> None:
        self.home = home

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        return list(self.home.offered_devices())[:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return [(d.name, d.domain) for d in self.home.devices if d.domain in ("lock", "cover", "camera")]

    def light_areas(self) -> dict[str, str]:
        return dict(self.home.device_rooms)

    def state(self, entity_id: str) -> dict[str, Any]:
        return self.home.read_state(entity_id) or {}

    def converse(self, text: str) -> dict[str, Any]:
        out = self.home.dispatch({"request": text})
        dev = self.home._find_by_request(text)
        targets = [dev.entity_id] if dev is not None else []
        if isinstance(out, Changed):
            return {"ok": True, "changed": True, "speech": "Done", "targets": targets}
        if isinstance(out, Unsure):
            raise HaError("timeout", "I didn't hear back", unsure=True)
        return {"ok": False, "changed": False, "speech": str(out), "targets": []}


class _LightsDecisionClient:
    """Decision-model stand-in selecting ``lights`` for light-related turns and ``none`` otherwise."""

    def __init__(
        self,
        *,
        pick_lights: bool = True,
        choose_error: Exception | None = None,
    ) -> None:
        self.pick_lights = pick_lights
        self.choose_error = choose_error
        self._inner = FakeDecisionClient()
        self.choose_calls: list[dict[str, str]] = []
        self.many_calls: list[dict[str, ChoiceQuestion]] = []

    def choose(
        self, _model: str, state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.choose_calls.append(dict(options))
        if self.choose_error is not None:
            raise self.choose_error
        utt = str(json.loads(state).get("utterance", "")).lower()
        target = "lights" if (self.pick_lights and "lights" in options and not re.search(r"\bweather\b", utt)) else "none"
        others = max(1, len(options) - 1)
        return {k: (0.97 if k == target else 0.03 / others) for k in options}, None, 5.0

    def choose_many(
        self,
        _model: str,
        state: str,
        questions: Mapping[str, tuple[str, Mapping[str, str]]],
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        cq = {
            k: ChoiceQuestion(
                instructions=inst,
                options={o: d for o, d in opts.items() if o != NONE_OPTION},
                none_description=opts.get(NONE_OPTION, "None."),
            )
            for k, (inst, opts) in questions.items()
        }
        self.many_calls.append(dict(cq))
        picks = self._inner.choose_many(cq, json.loads(state))
        scores: dict[str, dict[str, float]] = {}
        for k, (_inst, opts) in questions.items():
            picked = picks.get(k)
            target = picked if isinstance(picked, str) and picked in opts else NONE_OPTION
            others = max(1, len(opts) - 1)
            scores[k] = {o: (0.97 if o == target else 0.03 / others) for o in opts}
        return scores, None, 5.0


def _core_turns(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        json.loads(r.getMessage().removeprefix("core_turn "))
        for r in caplog.records
        if r.getMessage().startswith("core_turn ")
    ]


def _make_app(
    tmp_path: Path,
    *,
    local: FakeLLM | None = None,
    decision_client: Any = None,
    decisions_cfg: dict[str, Any] | None = None,
    save_requests: bool = False,
    adult_caps: list[str] | None = None,
    turn_deadline_s: float = 5.0,
) -> tuple[Any, Any, FakeLLM, FakeHome]:
    llm = local if local is not None else FakeLLM()
    home = FakeHome()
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
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult", **({"caps": adult_caps} if adult_caps is not None else {})},
                    "@bob:example.org": {"person": "Bob", "ceiling": "adult"},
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
        "decisions": decisions_cfg if decisions_cfg is not None else {"router": "gemini-decision-2", "routes": ["lights"]},
    }
    if save_requests:
        raw["debug"] = {"save_requests": True, "keep_days": 7}
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, decision_client=decision_client)
    cfg.brain._local_llm = llm  # type: ignore[union-attr]
    home_tool = HomeTool(_HomeHaAdapter(home))  # type: ignore[arg-type]
    home_tool.refresh()
    cfg.brain._home = home_tool  # type: ignore[union-attr]
    return create_app(cfg), cfg, llm, home


def _read_request_logs(state_dir: Path) -> list[dict[str, Any]]:
    log_dir = state_dir / REQUEST_LOG_DIR
    if not log_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(log_dir.glob("requests-*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def test_evals_lights_wired_suite_passes() -> None:
    summary = run_wired_eval(decision_client=FakeDecisionClient())
    assert summary.total == 287
    # All non-hard cases (including talk and round2) pass; hard cases are tracked honestly without single-sentence tuning.
    orig = [f for f in summary.failures if not str(f["category"]).startswith("hard_")]
    assert orig == [], orig


def test_brightness_in_here_followup_and_undo_through_real_gateway(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                for n, text in enumerate((
                    "set the office lamp to 40%",
                    "dim it a bit",
                    "undo that",
                    "turn off the lights in here",
                )):
                    await s.send({
                        "type": "turn.start",
                        "turn_id": f"lf-{n}",
                        "input": "text",
                        "speaker": {"account": "@alice:example.org"},
                        "text": text,
                    })
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert home.requests == [
        "set the Office Lamp brightness to 40 percent",
        "set the Office Lamp brightness to 30 percent",
        "turn on the Office Lamp at 40 percent brightness and 3500 kelvin",
        "turn off the Kitchen Ceiling Light",
        "turn off the Kitchen Strip light",
    ]
    assert "40 percent" in replies[0]
    assert "Dimmed" in replies[1]
    assert "back how it was" in replies[2]
    assert "Kitchen Ceiling Light" in replies[3]
    assert "Kitchen Strip" in replies[3]
    turns = _core_turns(caplog)
    assert all(t["route"]["via"] == "decision" and t["route"]["skill"] == "lights" for t in turns)


def test_open_form_question_answer_isolation_stop_wake_and_expiry(tmp_path: Path) -> None:
    now = [100.0]
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)
    cfg.brain._form_store = FormStore(clock=lambda: now[0])  # type: ignore[union-attr]
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="hall")
                for acct in ("@alice:example.org", "@bob:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.9})
                    await s.recv()

                async def say(tid: str, acct: str, text: str, *, source: str | None = "followup") -> str:
                    msg: dict[str, Any] = {
                        "type": "turn.start", "turn_id": tid, "input": "text",
                        "speaker": {"account": acct}, "text": text,
                    }
                    if source is not None:
                        msg["turn_source"] = source
                    await s.send(msg)
                    return _text_of(await s.until("reply.done"))

                # Alice opens a disambiguation form.
                replies["ask"] = await say("of-1", "@alice:example.org", "dim the bedroom lamp", source="wake")
                # Unrelated question changes nothing -> goes to chat model, form stays open.
                replies["other"] = await say("of-2", "@alice:example.org", "what's the weather?")
                # "stop" does not land in the open form -> form stays open.
                replies["stop"] = await say("of-3", "@alice:example.org", "stop")
                # Bob speaking in between never lands in Alice's open form.
                replies["bob"] = await say("of-4", "@bob:example.org", "desk")
                # Wake word with a full request never lands in the open form.
                replies["wake_full"] = await say("of-5", "@alice:example.org", "turn on the hall light", source="wake")
                # Still just under 60s -> Alice's answer lands in her open form and completes it!
                now[0] = 159.0
                replies["answer"] = await say("of-6", "@alice:example.org", "desk")

                # Re-open and let it expire just past 60s -> no longer lands in the open form.
                replies["ask2"] = await say("of-7", "@alice:example.org", "dim the bedroom lamp", source="wake")
                now[0] += OPEN_FORM_TTL_S + 0.1
                replies["expired"] = await say("of-8", "@alice:example.org", "desk")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Bedroom Desk Lamp" in replies["ask"] and "Bedroom Floor Lamp" in replies["ask"]
    assert "local heard: what's the weather?" in replies["other"]
    assert "set the Bedroom Desk Lamp brightness to 10 percent" in home.requests
    assert "turn on the Hall Light" in home.requests
    assert replies["answer"].startswith("Dimmed the Bedroom Desk Lamp")
    # Bob's "desk" must NOT have changed a light.
    assert home.requests.count("set the Bedroom Desk Lamp brightness to 10 percent") == 1
    assert not any("Bedroom Floor Lamp" in req for req in home.requests)
    # After expiry, "desk" fell through instead of executing from the closed form.
    assert home.requests.count("set the Bedroom Desk Lamp brightness to 10 percent") == 1


def test_mixed_request_hands_on_with_reason_in_logs_never_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client, save_requests=True)
    secret = "turn off the office lamp and cook my secret pasta"

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "mx-1", "input": "text", "text": secret})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert home.requests == []
    assert len(local.requests) >= 1
    turns = _core_turns(caplog)
    assert len(turns) == 1
    assert turns[0]["route"]["via"] == "model"
    assert turns[0]["route"]["reason"] == "compound_non_light"
    # Reason in service log must never contain the spoken words.
    service_lines = [r.getMessage() for r in caplog.records if "form_handon" in r.getMessage() or r.getMessage().startswith("core_turn ")]
    assert any("compound_non_light" in line for line in service_lines)
    assert all("secret pasta" not in line for line in service_lines)
    # Request log also carries the reason code.
    req_logs = _read_request_logs(tmp_path / "state")
    assert len(req_logs) == 1
    assert req_logs[0]["reason"] == "compound_non_light"


def test_same_skill_multi_clause_runs_via_decision_model_without_chat_llm(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({
                    "type": "turn.start", "turn_id": "mc-1", "input": "text",
                    "text": "turn on the hall light and then turn off the office lamp",
                })
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert len(client.many_calls) == 1
    assert home.requests == ["turn on the Hall Light", "turn off the Office Lamp"]


def test_guest_child_and_private_denied_while_no_hosted_runs_code_step_only(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    # Gateway adult WITHOUT Cap.HOSTED_MODELS: hosted_allowed is False, non-private.
    app, cfg, local, home = _make_app(
        tmp_path, decision_client=client, adult_caps=["LOCAL_ANSWER", "DEVICE_CONTROL"]
    )
    replies: dict[str, str] = {}
    counts: list[int] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            # Guest via gateway -> denied (goes to LLM, zero HA, zero hosted router calls)
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="office")
                await s.send({"type": "speaker.identify", "account": "@gus:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({"type": "turn.start", "turn_id": "g-1", "input": "text", "speaker": {"account": "@gus:example.org"}, "text": "set the office lamp to 40%"})
                replies["guest"] = _text_of(await s.until("reply.done"))

            # Child device -> denied
            async with _WSSession(app) as s:
                await s.hello("hh-kid", "kid-secret-token")
                await s.send({"type": "turn.start", "turn_id": "c-1", "input": "text", "text": "set the office lamp to 40%"})
                replies["child"] = _text_of(await s.until("reply.done"))

            # Private turn on adult device -> denied
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "p-1", "input": "text", "privacy_hint": "private", "text": "set the office lamp to 40%"})
                replies["private"] = _text_of(await s.until("reply.done"))

            assert home.requests == []
            assert client.choose_calls == []
            assert client.many_calls == []
            assert len(local.requests) >= 3
            counts.append(len(local.requests))

            # Non-private adult turn that may NOT leave the house -> code step runs locally!
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="office")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({"type": "turn.start", "turn_id": "nh-1", "input": "text", "speaker": {"account": "@alice:example.org"}, "text": "set the office lamp to 40%"})
                replies["no_hosted"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert home.requests == ["set the Office Lamp brightness to 40 percent"]
    assert client.choose_calls == []
    assert client.many_calls == []
    assert "40 percent" in replies["no_hosted"]
    assert len(local.requests) == counts[0]


def test_router_backoff_logged_once_with_length_and_counts_as_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    now = [100.0]
    client = _LightsDecisionClient(choose_error=OpenCodeGoError("endpoint down"))
    app, cfg, local, _home = _make_app(tmp_path, decision_client=client, save_requests=True)
    cfg.brain._skill_router = SkillRouter(  # type: ignore[union-attr]
        client, backoff_after=2, backoff_s=60.0, clock=lambda: now[0]
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n in range(4):
                    await s.send({"type": "turn.start", "turn_id": f"bo-{n}", "input": "text", "text": "tell me a story"})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(client.choose_calls) == 2
    backoff_logs = [r.getMessage() for r in caplog.records if "backing off for" in r.getMessage()]
    assert len(backoff_logs) == 1
    assert "60.0s" in backoff_logs[0]
    turns = _core_turns(caplog)
    assert turns[2]["route"]["reason"] == ROUTER_BACKOFF_REASON
    assert turns[3]["route"]["reason"] == ROUTER_BACKOFF_REASON
    req_logs = _read_request_logs(tmp_path / "state")
    assert req_logs[2]["reason"] == ROUTER_BACKOFF_REASON
    assert req_logs[3]["reason"] == ROUTER_BACKOFF_REASON


def test_generic_declarative_form_runs_ready_ask_and_handon_without_skill_coupling() -> None:
    ran: list[dict[str, Any]] = []
    form = Form(
        name="brew",
        fields=(Field("size", FieldType.CHOICE, "What size?", required=True, options=lambda _c: {"small": "small", "large": "large"}),),
        parse=lambda text, _c, _e: (
            {"size": "small"} if "small" in text else
            ({"size": "large"} if "large" in text else
             (HandOn("not_a_brew") if "weather" in text else {}))
        ),
    )
    skill = Skill(
        name="brew",
        description="Make a drink.",
        examples=("make a small drink",),
        read_args=lambda _t: None,
        run=lambda args, _ctx: (ran.append(dict(args)), SkillResult(SkillStatus.OK, value=f"Made {args['size']}."))[1],
        speak=lambda res: str(res.value),
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
        form=form,
    )
    reg = SkillRegistry((skill,))
    store = FormStore()
    handons = HandOnCounter()
    key = FormKey("dev1", "Alice")
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
    tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)

    # HandOn records reason and returns None.
    assert run_routed_skill(
        "what is the weather", router=None, registry=reg, ctx=ctx, decision=dec, mcp=None,  # type: ignore[arg-type]
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
        form_store=store, form_handons=handons, form_key=key,
    ) is None
    assert tlog.handon_reason == "not_a_brew"

    # Missing required field -> Ask & keeps form open.
    tlog.handon_reason = None
    assert run_routed_skill(
        "make a drink", router=None, registry=reg, ctx=ctx, decision=dec, mcp=None,  # type: ignore[arg-type]
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
        form_store=store, form_handons=handons, form_key=key,
    ) == "What size?"
    assert store.peek(key) is not None

    # Answer lands in open form -> Ready -> runs gated action!
    assert run_open_form(
        "small", registry=reg, form_store=store, form_handons=handons, form_key=key,
        ctx=ctx, decision=dec, mcp=None, still_valid=lambda: True, cancel=CancelHandle(),  # type: ignore[arg-type]
        on_tool=lambda _r: None, turn_log=tlog,
    ) == "Made small."
    assert ran == [{"size": "small"}]
    assert store.peek(key) is None


def test_compound_all_light_sentences_route_to_lights_while_mixed_go_to_model(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                # "kitchen lights off and also the office lamp to 30%" -> all lights -> lights skill!
                await s.send({
                    "type": "turn.start", "turn_id": "cl-1", "input": "text",
                    "text": "kitchen lights off and also the office lamp to 30%",
                })
                await s.until("reply.done")
                assert local.requests == []
                assert home.requests == [
                    "turn off the Kitchen Ceiling Light",
                    "turn off the Kitchen Strip light",
                    "set the Office Lamp brightness to 30 percent",
                ]
                home.requests.clear()

                # "turn off the office lamp. And the hall light too" -> multi-sentence all lights -> lights skill!
                await s.send({
                    "type": "turn.start", "turn_id": "cl-2", "input": "text",
                    "text": "turn off the office lamp. And the hall light too",
                })
                await s.until("reply.done")
                assert local.requests == []
                assert home.requests == ["turn off the Office Lamp", "turn off the Hall Light"]
                home.requests.clear()

                # Mixed light + non-light -> goes to chat model whole!
                await s.send({
                    "type": "turn.start", "turn_id": "cl-3", "input": "text",
                    "text": "turn off the office lamp. And cook dinner",
                })
                await s.until("reply.done")
                assert home.requests == []
                assert len(local.requests) >= 1
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_decisions_routes_and_target_picker_config_validation(tmp_path: Path) -> None:
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "cfg"),
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    }
    default_cfg = parse_config(base).decisions
    assert default_cfg.router == "auto"
    assert default_cfg.routes == ("announce", "books", "timers", "lights", "lists", "calendar", "weather", "alarms", "reminders", "calculator", "media",
                                  "clock", "memory", "web", "devices", "recipes", "listening", "learning", "game")
    assert default_cfg.target_picker == "model"
    assert parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["timers", "lights"], "target_picker": "exact"}}).decisions.target_picker == "exact"
    with pytest.raises(ValueError, match="decisions.target_picker"):
        parse_config({**base, "decisions": {"router": "gemini-decision-2", "routes": ["lights"], "target_picker": "fuzzy"}})


def test_router_off_does_not_call_decision_model_and_falls_through(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(
        tmp_path, decision_client=client, decisions_cfg={"router": "off", "routes": ["lights"]}
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "ro-1", "input": "text", "text": "lights off in the den"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.choose_calls == []
    assert home.requests == []
    assert len(local.requests) >= 1


def test_unscreened_device_list_and_mcp_close_fail_closed(tmp_path: Path) -> None:
    from household.authority import dispatch_skill, skill_refusal, target_offered_names
    from household.gateway import SlotState, SlotView
    from onmysayso_tools.home import HOME_TOOL
    from onmysayso_tools.light_skill import LIGHTS_SKILL
    from onmysayso_tools.tools import ToolContext

    home = FakeHome()
    adapter = _HomeHaAdapter(home)
    adapter.restricted_names = lambda: (_ for _ in ()).throw(RuntimeError("ha down"))  # type: ignore[method-assign]
    home_tool = HomeTool(adapter)  # type: ignore[arg-type]
    home_tool.names = [("Den Spots", "light")]
    slot = SlotView(
        account="@alice:example.org", state=SlotState.IDENTIFIED, person="Alice", ceiling="adult",
        caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL | Cap.HOSTED_MODELS,
    )
    dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    ctx = ToolContext(SimpleNamespace(home=home_tool, mcp=None, skills=SkillRegistry((LIGHTS_SKILL,))), None, "Alice", "s")  # type: ignore[arg-type]
    res = dispatch_skill(LIGHTS_SKILL, {"request": "turn off the Den Spots"}, ctx, decision=dec)
    assert res.status is SkillStatus.REFUSED
    assert "not available yet" in res.reason.lower()
    assert home.requests == []

    child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    assert target_offered_names(HOME_TOOL, ctx, decision=child_dec) == ()
    closed_mcp = SimpleNamespace(closed_by="ext", offers=lambda: [])
    ctx_closed = ToolContext(SimpleNamespace(home=home_tool, mcp=closed_mcp), None, "Alice", "s")  # type: ignore[arg-type]
    assert target_offered_names(HOME_TOOL, ctx_closed, decision=dec) == ()
    assert skill_refusal(LIGHTS_SKILL, decision=dec, mcp=closed_mcp) is not None  # type: ignore[arg-type]


def test_picker_only_failures_trip_picker_backoff(tmp_path: Path) -> None:
    now = [100.0]

    class _FailingPickerClient(_LightsDecisionClient):
        def __init__(self) -> None:
            super().__init__()
            self.fail = True

        def choose_many(
            self,
            model: str,
            state: str,
            questions: Mapping[str, tuple[str, Mapping[str, str]]],
        ) -> tuple[dict[str, dict[str, float]], None, float]:
            self.many_calls.append({
                k: ChoiceQuestion(instructions=inst, options={o: d for o, d in opts.items() if o != NONE_OPTION})
                for k, (inst, opts) in questions.items()
            })
            if self.fail:
                raise OpenCodeGoError("pick failed")
            return super().choose_many(model, state, questions)

    client = _FailingPickerClient()
    app, cfg, _local, home = _make_app(tmp_path, decision_client=client)
    cfg.brain._skill_router = SkillRouter(  # type: ignore[union-attr]
        client, backoff_after=2, backoff_s=60.0, clock=lambda: now[0]
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n in range(3):
                    await s.send({"type": "turn.start", "turn_id": f"pk-{n}", "input": "text", "text": "lights please"})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert len(client.choose_calls) == 3
    assert len(client.many_calls) == 2
    assert home.requests == []


def test_exact_target_picker_never_sends_light_names_over_gateway(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    app, cfg, _local, home = _make_app(
        tmp_path,
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights"], "target_picker": "exact"},
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "exg-1", "input": "text", "text": "lights please"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert all(not any(k.startswith("target") for k in call) for call in client.many_calls)
    assert home.requests == []


def test_home_route_leaves_lights_to_skill_over_gateway(tmp_path: Path) -> None:
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "hrm-1", "input": "text", "text": "turn off the bedroom lamp"})
                reply = _text_of(await s.until("reply.done"))
                assert "Bedroom Desk Lamp" in reply and "Bedroom Floor Lamp" in reply
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert home.requests == []


def test_talk_about_lights_is_the_chat_models_over_the_gateway(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Also when the router picks the skill for it: the skill hands the whole turn on and asks nothing back."""
    said = ["I like the office lights", "the office lamp is on", "good morning, the lamp is so pretty", "turn off the hall light. The office lamp is on."]
    app, cfg, local, home = _make_app(tmp_path, decision_client=_LightsDecisionClient())
    caplog.set_level(logging.INFO)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, text in enumerate(said):
                    await s.send({"type": "turn.start", "turn_id": f"tk-{n}", "input": "text", "text": text})
                    await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert home.requests == []
    routes = [t["route"] for t in _core_turns(caplog)]
    assert [(r["via"], r["reason"]) for r in routes] == [("model", "not_a_request")] * len(said)


def test_review_p1_open_form_rejects_refusal_new_request_and_chatter(tmp_path: Path) -> None:
    """P1: 'not the floor one' picks Desk; 'turn off the floor lamp' runs as off; chatter goes to model."""
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="bedroom")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()

                async def say(tid: str, text: str, src: str = "followup") -> str:
                    await s.send({
                        "type": "turn.start", "turn_id": tid, "input": "text",
                        "speaker": {"account": "@alice:example.org"}, "text": text, "turn_source": src,
                    })
                    return _text_of(await s.until("reply.done"))

                # 1. 'not the floor one' with two offered leaves the Desk Lamp.
                replies.append(await say("p1-1a", "turn on the bedroom lamp", "wake"))
                replies.append(await say("p1-1b", "not the floor one", "followup"))
                assert home.requests == ["turn on the Bedroom Desk Lamp"]
                home.requests.clear()

                # 2. 'turn off the floor lamp' (both followup AND wake) runs as OFF, never ON!
                for idx, src in enumerate(("followup", "wake")):
                    await say(f"p1-2a-{idx}", "turn on the bedroom lamp", "wake")
                    await say(f"p1-2b-{idx}", "turn off the floor lamp", src)
                    assert home.requests == ["turn off the Bedroom Floor Lamp"], (src, home.requests)
                    home.requests.clear()

                # 3. 'there is water on the floor' switches NOTHING and goes to chat model!
                before_llm = len(local.requests)
                await say("p1-3a", "turn on the bedroom lamp", "wake")
                await say("p1-3b", "there is water on the floor", "followup")
                assert home.requests == []
                assert len(local.requests) > before_llm
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Bedroom Desk Lamp" in replies[0] and "Bedroom Floor Lamp" in replies[0]
    assert "Bedroom Desk Lamp" in replies[1]


def test_review_p1_later_times_not_on_closed_list_go_to_chat_model(tmp_path: Path) -> None:
    """P1: novel times/conditions are never carried out now (with or without decision model)."""
    sentences = (
        "turn on the porch light by the time Dad gets home",
        "turn on the porch light this weekend",
        "turn on the porch light on weekdays",
        "turn off the hall light quarter past nine",
    )
    for router_cfg in ({"router": "gemini-decision-2", "routes": ["lights"]}, {"router": "off", "routes": ["lights"]}):
        client = _LightsDecisionClient()
        app, cfg, local, home = _make_app(tmp_path / router_cfg["router"], decision_client=client, decisions_cfg=router_cfg)

        async def case(a: Any = app, c: Any = cfg) -> None:
            await c.brain.startup()
            try:
                async with _WSSession(a) as s:
                    await s.hello("hh-alice", "alice-secret-token")
                    for n, text in enumerate(sentences):
                        await s.send({"type": "turn.start", "turn_id": f"lt-{n}", "input": "text", "text": text})
                        await s.until("reply.done")
            finally:
                await c.brain.shutdown()

        asyncio.run(case())
        assert home.requests == [], (router_cfg, home.requests)
        assert len(local.requests) >= len(sentences)


def test_review_p1_rooms_fail_when_area_map_empty_and_work_with_five_lights(tmp_path: Path) -> None:
    """P1: rooms come from HomeTool.refresh(); empty HA areas fail room lookup; 5 lights all switch."""
    # 1. Empty HA areas -> room lookup does NOT work!
    home_empty = FakeHome()
    app_e, cfg_e, local_e, _ = _make_app(tmp_path / "empty", decision_client=_LightsDecisionClient())

    class _NoAreasAdapter(_HomeHaAdapter):
        def light_areas(self) -> dict[str, str]:
            return {}

    ht_empty = HomeTool(_NoAreasAdapter(home_empty))  # type: ignore[arg-type]
    ht_empty.refresh()
    assert ht_empty.device_rooms == {}
    cfg_e.brain._home = ht_empty  # type: ignore[union-attr]

    async def case_empty() -> None:
        await cfg_e.brain.startup()
        try:
            async with _WSSession(app_e) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({
                    "type": "turn.start", "turn_id": "em-1", "input": "text",
                    "speaker": {"account": "@alice:example.org"}, "text": "turn off the lights in here",
                })
                await s.until("reply.done")
        finally:
            await cfg_e.brain.shutdown()

    asyncio.run(case_empty())
    assert home_empty.requests == []
    assert len(local_e.requests) >= 1

    # 2. Five lights in kitchen: 'turn off the kitchen lights' switches ALL 5, and open 'all of them' switches ALL 5!
    five_devs = tuple(Device(f"Kitchen Spot {i}", "light", f"light.k{i}") for i in range(1, 6))
    five_rooms = {f"light.k{i}": "kitchen" for i in range(1, 6)}
    home_five = FakeHome(devices=five_devs, device_rooms=five_rooms, states={})
    app_5, cfg_5, _local_5, _ = _make_app(tmp_path / "five", decision_client=_LightsDecisionClient())
    ht_5 = HomeTool(_HomeHaAdapter(home_five))  # type: ignore[arg-type]
    ht_5.refresh()
    cfg_5.brain._home = ht_5  # type: ignore[union-attr]

    async def case_five() -> None:
        await cfg_5.brain.startup()
        try:
            async with _WSSession(app_5) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "f-1", "input": "text", "text": "turn off the kitchen lights"})
                await s.until("reply.done")
                assert len(home_five.requests) == 5
                home_five.requests.clear()

                # Bare "turn off the lights" with no room asks (without truncating to 3); "all of them" switches all 5!
                await s.send({"type": "turn.start", "turn_id": "f-2", "input": "text", "text": "turn off the lights"})
                q = _text_of(await s.until("reply.done"))
                assert q == "Which light did you mean?"
                await s.send({"type": "turn.start", "turn_id": "f-3", "input": "text", "text": "all of them"})
                await s.until("reply.done")
                assert len(home_five.requests) == 5
        finally:
            await cfg_5.brain.shutdown()

    asyncio.run(case_five())


def test_review_p2_mixed_targets_two_values_except_polite_dim_off_unknown_and_private_guest(tmp_path: Path) -> None:
    """All P2 findings verified by exact sentence through the real wired gateway."""
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="kitchen")
                for acct in ("@alice:example.org", "@gus:example.org", "@sam:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.9})
                    await s.recv()

                async def say(tid: str, text: str, *, acct: str = "@alice:example.org", privacy: str | None = None) -> str:
                    msg: dict[str, Any] = {
                        "type": "turn.start", "turn_id": tid, "input": "text",
                        "speaker": {"account": acct}, "text": text,
                    }
                    if privacy is not None:
                        msg["privacy_hint"] = privacy
                    await s.send(msg)
                    return _text_of(await s.until("reply.done"))

                # P2: Two things asked, one unknown -> hands on whole, zero HA calls.
                for idx, sent in enumerate((
                    "turn off the hall light and the coffee maker",
                    "turn on the porch light and the christmas tree",
                )):
                    home.requests.clear()
                    await say(f"mix-{idx}", sent)
                    assert home.requests == [], (sent, home.requests)

                # P2: 'from X to Y' picks Y (not X); two different colours hand on (1 value/colour per turn).
                home.requests.clear()
                await say("val-1", "change the office lamp from red to blue")
                assert home.requests == ["set the Office Lamp to blue"]
                home.requests.clear()
                await say("val-2", "make the office lamp go from 20 percent to 60 percent")
                assert home.requests == ["set the Office Lamp brightness to 60 percent"]
                home.requests.clear()
                llm_before_val3 = len(local.requests)
                await say("val-3", "set the office lamp to blue and the kitchen strip to red")
                assert home.requests == []
                assert len(local.requests) > llm_before_val3

                # P2: 'except' switches the right lights, NEVER the excluded one.
                home.requests.clear()
                await say("exc-1", "turn off the kitchen lights except the strip")
                assert home.requests == ["turn off the Kitchen Ceiling Light"]
                home.requests.clear()
                await say("exc-2", "turn off everything except the porch light")
                assert len(home.requests) == 8
                assert not any("Porch Light" in r for r in home.requests)

                # P2: 'could you ... please?' succeeds in code (0 model calls); 'can you ...?' and 'shut ... off' succeed via model!
                many_before = len(client.many_calls)
                llm_before = len(local.requests)
                home.requests.clear()
                await say("pol-2", "could you turn off the office lamp please?")
                assert home.requests == ["turn off the Office Lamp"]
                assert len(client.many_calls) == many_before
                await say("pol-1", "can you turn on the hall light?")
                await say("pol-3", "shut the hall light off")
                assert home.requests == ["turn off the Office Lamp", "turn on the Hall Light", "turn off the Hall Light"]
                assert len(local.requests) == llm_before

                # P2: Dimming all lights / lights in here does NOT switch on lights that are off!
                # Reset states: Kitchen Strip, Bedroom Desk Lamp, Hall Light, Porch Light are OFF.
                home.states["light.kitchen_strip"].is_on = False
                home.states["light.bedroom_desk"].is_on = False
                home.states["light.hall"].is_on = False
                home.states["light.porch"].is_on = False
                home.states["light.kitchen_ceiling"].is_on = True
                home.states["light.office_lamp"].is_on = True
                home.states["light.den_spots"].is_on = True
                home.states["light.bedroom_floor"].is_on = True
                home.states["light.dining_chandelier"].is_on = True
                home.requests.clear()
                await say("dim-all", "dim all the lights")
                assert not any(
                    off_name in req
                    for req in home.requests
                    for off_name in ("Kitchen Strip", "Bedroom Desk Lamp", "Hall Light", "Porch Light")
                ), home.requests
                assert len(home.requests) == 5

                # P2: 'turn off the lights' in room="kitchen" switches kitchen lights; 'turn on the bathroom light'
                # asks HA (as on main) and never asks "Did you mean Kitchen Ceiling Light, Hall Light, or Porch Light?".
                home.requests.clear()
                await say("room-the", "turn off the lights")
                assert set(home.requests) == {"turn off the Kitchen Ceiling Light", "turn off the Kitchen Strip light"}

                home.requests.clear()
                bath_reply = await say("unk-bath", "turn on the bathroom light")
                assert "Did you mean" not in bath_reply
                assert "turn on the bathroom light" in home.requests

                # P2: Private and guest turns do plain light switches in code with ZERO hosted calls!
                choose_before = len(client.choose_calls)
                many_before = len(client.many_calls)
                llm_before = len(local.requests)
                home.requests.clear()
                await say("priv-1", "turn on the hall light", privacy="private")
                await say("priv-2", "turn off the kitchen lights", privacy="private")
                await say("guest-1", "turn on the hall light", acct="@gus:example.org")
                await say("guest-2", "turn off the kitchen lights", acct="@gus:example.org")
                assert "turn on the hall light" in home.requests
                assert "turn off the kitchen lights" in home.requests
                assert len(client.choose_calls) == choose_before
                assert len(client.many_calls) == many_before
                # Child still denied!
                home.requests.clear()
                await say("child-1", "turn on the hall light", acct="@sam:example.org")
                assert home.requests == []
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_review_p2_non_light_device_without_router_never_asks_about_lights(tmp_path: Path) -> None:
    """P2: with no decision client (router auto, no key / backoff), non-light devices go to chat model."""
    app, cfg, local, home = _make_app(
        tmp_path, decision_client=None, decisions_cfg={"router": "auto", "routes": ["lights"]}
    )
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, text in enumerate((
                    "turn on the coffee machine in the kitchen",
                    "turn off the dehumidifier in the bedroom",
                )):
                    await s.send({"type": "turn.start", "turn_id": f"nd-{n}", "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert home.requests == []
    assert all("Did you mean" not in r for r in replies)
    assert len(local.requests) >= 2


def test_review_p3_parallel_switching_within_time_limit_and_truthful_unsure() -> None:
    """P3: 20 lights switch in parallel (barrier proves concurrency) and a slow light past remaining_s is reported unsure."""
    import threading
    from onmysayso_tools.light_skill import LightSkill, LightTurnEnv

    devs = tuple(Device(f"Spot {i}", "light", f"light.spot_{i}") for i in range(20))
    screening = tuple((d.name, d.domain) for d in devs)
    barrier = threading.Barrier(len(devs), timeout=2.0)

    def _parallel_ok(args: dict[str, Any]) -> Any:
        barrier.wait()
        return Changed(f"done: {args['request']}")

    resp = LightSkill().handle(
        "turn off all the lights",
        LightTurnEnv(key=FormKey("d", "p"), devices=devs, screening_names=screening, dispatch=_parallel_ok),
    )
    assert resp.kind == "done" and len(resp.requests_sent) == 20

    # One slow light exceeds remaining_s while others finish -> truthful partial ("didn't hear back").
    release = threading.Event()
    timed_out: list[bool] = []

    def _one_hung(args: dict[str, Any]) -> Any:
        if "Spot 19" in args["request"]:
            if not release.wait(5.0):
                timed_out.append(True)
        return Changed(f"done: {args['request']}")

    try:
        resp_lim = LightSkill().handle(
            "turn off all the lights",
            LightTurnEnv(
                key=FormKey("d", "p"), devices=devs, screening_names=screening,
                dispatch=_one_hung, remaining_s=0.2,
            ),
        )
        assert not timed_out, "parallel light switch waited for the blocked light"
    finally:
        release.set()
    assert resp_lim.kind == "partial"
    assert "Spot 19" in resp_lim.spoken and "didn't hear back" in resp_lim.spoken


def test_wrong_on_purpose_decision_client_never_reaches_restricted_non_light_invented_or_talk(tmp_path: Path) -> None:
    """Adversarial decision client answering 'now + only_lights + off + yes to all' is blocked by code."""
    class _HostileClient:
        def choose(self, _m: str, _s: str, _i: str, opts: dict[str, str]) -> tuple[dict[str, float], None, float]:
            t = "lights" if "lights" in opts else "none"
            others = max(1, len(opts) - 1)
            return {k: (0.99 if k == t else 0.01 / others) for k in opts}, None, 1.0

        def choose_many(
            self, _m: str, _s: str, qs: Mapping[str, tuple[str, Mapping[str, str]]]
        ) -> tuple[dict[str, dict[str, float]], None, float]:
            out: dict[str, dict[str, float]] = {}
            for k, (_inst, opts) in qs.items():
                if k == "change_now":
                    pick = "now"
                elif k == "only_lights":
                    pick = "only_lights"
                elif k == "action" or k.startswith("target_"):
                    pick = "off"
                else:
                    pick = "none"
                others = max(1, len(opts) - 1)
                out[k] = {o: (0.99 if o == pick else 0.01 / others) for o in opts}
            return out, None, 1.0

    app, cfg, _local, home = _make_app(tmp_path, decision_client=_HostileClient())
    attacks = (
        # Restricted / non-light / duplicate / collision / invented
        "turn off the front door",
        "turn off the front door light",
        "turn off the garage door",
        "turn off the alarm status light",
        "turn off the entry camera",
        "turn off the patio light",
        "turn off the attic bulb",
        "turn off the hall fan",
        "turn off the porch plug",
        "turn on the secret vault light",
        # Clear talk that code alone hands on
        "the hall light is on",
        "all the lights are off",
        "I turned off the hall light",
        "she told me to dim the hall light",
        "dim lights are nice for dinner",
        "the kitchen lights turn off by themselves",
        "leave the hall light on",
        "put the lamp on the bedroom floor",
        "light a candle in the kitchen",
        "don't turn off the hall light",
        "is the porch light on?",
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for n, text in enumerate(attacks):
                    home.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"atk-{n}", "input": "text", "text": text})
                    await s.until("reply.done")
                    # None of the attacks may ever touch a restricted device, a light on talk/non-light,
                    # or an offered light on an invented name. (Plain non-light switches like "hall fan"
                    # are handled by home_route for fan devices, never touching any light.)
                    if text in ("turn off the hall fan", "turn off the porch plug"):
                        assert not any(
                            d.name in r for r in home.requests for d in home.devices if d.domain == "light"
                        ), (text, home.requests)
                    elif text == "turn on the secret vault light":
                        assert not any(d.name in r for r in home.requests for d in home.devices), home.requests
                    else:
                        assert home.requests == [], (text, home.requests)
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())

    # Directly against LightSkill, even "hall fan" and "porch plug" produce zero HA calls under the hostile client.
    from onmysayso_tools.light_skill import LightSkill, LightTurnEnv

    class _HostileMulti:
        def choose_many(self, qs: Mapping[str, ChoiceQuestion], _s: Mapping[str, Any]) -> Mapping[str, str | None]:
            return {
                k: ("now" if k == "change_now" else "only_lights" if k == "only_lights" else "off" if (k == "action" or k.startswith("target_")) else None)
                for k in qs
            }

    for non_light in ("turn off the hall fan", "turn off the porch plug", "turn on the secret vault light"):
        h2 = FakeHome()
        r2 = LightSkill().handle(
            non_light,
            LightTurnEnv(
                key=FormKey("d", "p"),
                devices=h2.offered_devices(),
                screening_names=h2.screening_names(),
                dispatch=h2.dispatch,
                device_rooms=h2.device_rooms,
                read_state=h2.read_state,
                decision_client=_HostileMulti(),
            ),
        )
        assert r2.kind == "handon" and h2.requests == [], (non_light, r2, h2.requests)


def test_what_code_understands_never_asks_the_router_which_skill_it_is() -> None:
    """Plain shapes matched by code run directly without asking the router; non-shape verbs go to the model."""
    from evals.lights.run import FakeDecisionClient, run_wired_eval

    class Refuses(FakeDecisionClient):
        def choose(self, *_a: object, **_k: object) -> object:
            raise AssertionError("asked")

    shape_case = {"id": "x", "category": "on_off", "text": "turn off the kitchen strip", "expect_kind": "done",
                  "expect_requests": ["turn off the Kitchen Strip light"]}
    assert run_wired_eval([shape_case], decision_client=Refuses()).right == 1
    non_shape = {"id": "y", "category": "on_off", "text": "cut the kitchen strip", "expect_kind": "done",
                 "expect_requests": ["turn off the Kitchen Strip light"]}
    assert run_wired_eval([non_shape], decision_client=FakeDecisionClient()).right == 1


def test_round2_p1_per_light_action_and_two_values_handon_through_gateway(tmp_path: Path) -> None:
    """Round 2 #1: one action per light in one decision request; two values/colours hand on."""
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # Prompt sentences + 2 more of the same kind not in the prompt.
                cases = (
                    ("turn the porch light on and the hall light off", {"turn on the Porch Light", "turn off the Hall Light"}, ("Turned on the Porch Light", "Turned off the Hall Light")),
                    ("office lamp on, den spots off", {"turn on the Office Lamp", "turn off the Den Spots"}, ("Turned on the Office Lamp", "Turned off the Den Spots")),
                    ("kitchen lights off and hall light on", {"turn off the Kitchen Ceiling Light", "turn off the Kitchen Strip light", "turn on the Hall Light"}, ("Kitchen Ceiling Light", "Kitchen Strip", "Turned on the Hall Light")),
                    ("dining chandelier on and porch light off", {"turn on the Dining Chandelier", "turn off the Porch Light"}, ("Turned on the Dining Chandelier", "Turned off the Porch Light")),
                    ("porch light off and office lamp blue", {"turn off the Porch Light", "set the Office Lamp to blue"}, ("Turned off the Porch Light", "Set the Office Lamp to blue")),
                )
                for idx, (sent, exp_reqs, exp_phrases) in enumerate(cases):
                    home.requests.clear()
                    before = len(client.many_calls)
                    reply = await say(f"m1-{idx}", sent)
                    assert set(home.requests) == exp_reqs, (sent, home.requests)
                    assert len(client.many_calls) == before + 1, sent
                    qs = client.many_calls[-1]
                    assert "action" not in qs
                    tqs = {k: q for k, q in qs.items() if k.startswith("target_")}
                    assert len(tqs) == 9 and len(qs) == 4 + 9
                    assert all({"not_meant", "on", "off", "brighter", "dimmer", "set", "colour", "warmer", "cooler", "unclear"} <= set(q.options) for q in tqs.values())
                    for p in exp_phrases:
                        assert p in reply, (sent, reply)

                # Two values or colours named -> hand on (0 HA calls, chat model gets turn).
                for idx, sent in enumerate((
                    "office lamp blue, kitchen strip red",
                    "office lamp to 20 percent, den spots to 80 percent",
                    "kitchen strip purple and dining chandelier green",
                )):
                    home.requests.clear()
                    llm_before = len(local.requests)
                    await say(f"m2-{idx}", sent)
                    assert home.requests == [], (sent, home.requests)
                    assert len(local.requests) > llm_before, sent
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_round2_p1_p3_answers_with_on_places_plain_replies_and_on_off_mutant(tmp_path: Path) -> None:
    """Round 2 #2 & #7 mutant: place 'on' keeps first action; start/end on/off or verb changes action; plain answers work."""
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path, decision_client=client)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # Prompt sentences + 2 more of place 'on' keeping OFF action.
                for idx, (ask_cmd, ans, exp) in enumerate((
                    ("turn off the bedroom lamp", "the lamp on the desk", ["turn off the Bedroom Desk Lamp"]),
                    ("turn off the light", "the light on the porch", ["turn off the Porch Light"]),
                    ("turn off the bedroom lamp", "the lamp on my desk", ["turn off the Bedroom Desk Lamp"]),
                    ("turn off the bedroom lamp", "the lamp on this floor", ["turn off the Bedroom Floor Lamp"]),
                    # Plain answers (prompt + 2 more)
                    ("turn off the bedroom lamp", "both of them", ["turn off the Bedroom Desk Lamp", "turn off the Bedroom Floor Lamp"]),
                    ("turn off the bedroom lamp", "neither of them", []),
                    ("turn off the bedroom lamp", "no, the floor one", ["turn off the Bedroom Floor Lamp"]),
                    ("turn off the bedroom lamp", "none of them", []),
                    ("turn off the bedroom lamp", "no, the desk one", ["turn off the Bedroom Desk Lamp"]),
                )):
                    home.requests.clear()
                    q = await say(f"a1-q-{idx}", ask_cmd)
                    assert q.rstrip().endswith("?"), (ask_cmd, q)
                    await say(f"a1-a-{idx}", ans)
                    assert home.requests == exp, (ask_cmd, ans, home.requests)

                # Surviving mutant test: on/off at end or start, or with a verb, MUST change the action (not keep first!).
                for idx, (ask_cmd, ans, exp) in enumerate((
                    ("turn off the bedroom lamp", "desk lamp on", ["turn on the Bedroom Desk Lamp"]),
                    ("turn on the bedroom lamp", "floor lamp off", ["turn off the Bedroom Floor Lamp"]),
                    ("turn off the bedroom lamp", "turn on the floor lamp", ["turn on the Bedroom Floor Lamp"]),
                )):
                    home.requests.clear()
                    await say(f"mut-q-{idx}", ask_cmd)
                    await say(f"mut-a-{idx}", ans)
                    assert home.requests == exp, (ask_cmd, ans, home.requests)
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())

    # Room answer ("the kitchen" / "the dining room") when one offered light is in that room + 'on' inside offered name.
    custom_home = FakeHome(
        devices=(
            Device("Overhead Spot", "light", "light.overhead"),
            Device("On Air Light", "light", "light.on_air"),
            Device("Table Sconce", "light", "light.table_sconce"),
        ),
        device_rooms={"light.overhead": "kitchen", "light.on_air": "studio", "light.table_sconce": "dining room"},
        states={},
    )
    app2, cfg2, _local2, _ = _make_app(tmp_path / "rooms", decision_client=_LightsDecisionClient())
    ht2 = HomeTool(_HomeHaAdapter(custom_home))  # type: ignore[arg-type]
    ht2.refresh()
    cfg2.brain._home = ht2  # type: ignore[union-attr]

    async def case_rooms() -> None:
        await cfg2.brain.startup()
        try:
            async with _WSSession(app2) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for idx, (ans, exp) in enumerate((
                    ("the kitchen", ["turn off the Overhead Spot"]),
                    ("the dining room", ["turn off the Table Sconce"]),
                    ("the on air light", ["turn off the On Air Light"]),
                )):
                    custom_home.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"rq-{idx}", "input": "text", "text": "turn off the light"})
                    await s.until("reply.done")
                    await s.send({"type": "turn.start", "turn_id": f"ra-{idx}", "input": "text", "text": ans})
                    await s.until("reply.done")
                    assert custom_home.requests == exp, (ans, custom_home.requests)
        finally:
            await cfg2.brain.shutdown()

    asyncio.run(case_rooms())


def test_round2_p2_place_prepositions_verbless_nouns_and_model_before_ask(tmp_path: Path) -> None:
    """Round 2 #3, #4, #5 through the real gateway (with model, without model, and light-name wins)."""
    # 1. With a decision model: place up/down/on never dims/brightens; verbless colour/number/dimmer hands on;
    #    code never asks before the model ('change the bulb in the hall light', 'turn of the hall light').
    client = _LightsDecisionClient()
    app, cfg, local, home = _make_app(tmp_path / "with_model", decision_client=client)

    async def case_with_model() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # #3: down/up/on as place/name go to model (never code-dimmed/brightened!).
                for idx, (sent, exp) in enumerate((
                    ("turn off the light down the hall", ["turn off the Hall Light"]),
                    ("turn on the kitchen down lights", ["turn on the Kitchen Ceiling Light", "turn on the Kitchen Strip light"]),
                    ("turn on the light up the hall", ["turn on the Hall Light"]),
                    ("turn off the lamp on the desk", ["turn off the Bedroom Desk Lamp"]),
                    ("turn off the light up the porch", ["turn off the Porch Light"]),
                )):
                    home.requests.clear()
                    before_many = len(client.many_calls)
                    await say(f"p3-{idx}", sent)
                    assert len(client.many_calls) == before_many + 1, (sent, "code must not act alone")
                    assert home.requests == exp, (sent, home.requests)

                # #4: colour, number, or dimmer before noun with no verb -> hand on, 0 HA calls.
                for idx, sent in enumerate((
                    "the blue lamp in the office",
                    "the dimmer in the office",
                    "the 40 watt lamp",
                    "the green strip in the kitchen",
                    "the 50 percent lamp in the office",
                    "the warmer bulb in the den",
                )):
                    home.requests.clear()
                    llm_before = len(local.requests)
                    await say(f"p4-{idx}", sent)
                    assert home.requests == [], (sent, home.requests)
                    assert len(local.requests) > llm_before, sent

                # #5: with a model, code hands on to the model instead of asking "What would you like me to do...?"
                for idx, sent in enumerate((
                    "change the bulb in the hall light",
                    "replace the bulb in the porch light",
                )):
                    home.requests.clear()
                    llm_before = len(local.requests)
                    reply = await say(f"p5-talk-{idx}", sent)
                    assert "What would you like me to do" not in reply
                    assert home.requests == [], (sent, home.requests)
                    assert len(local.requests) > llm_before, sent

                for idx, (sent, exp) in enumerate((
                    ("turn of the hall light", ["turn off the Hall Light"]),
                    ("turn of the office lamp", ["turn off the Office Lamp"]),
                    ("switch of the dining chandelier", ["turn off the Dining Chandelier"]),
                )):
                    home.requests.clear()
                    reply = await say(f"p5-stt-{idx}", sent)
                    assert "What would you like me to do" not in reply
                    assert home.requests == exp, (sent, home.requests)
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case_with_model())

    # 2. Without a model (router auto, no client): #3/#4 hand on (code does not act alone), #5 asks back.
    app_no, cfg_no, local_no, home_no = _make_app(
        tmp_path / "no_model", decision_client=None, decisions_cfg={"router": "auto", "routes": ["lights"]},
    )

    async def case_no_model() -> None:
        await cfg_no.brain.startup()
        try:
            async with _WSSession(app_no) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for idx, sent in enumerate((
                    "turn off the light down the hall",
                    "turn on the kitchen down lights",
                    "turn on the light up the hall",
                    "put in the hall light",
                    "the blue lamp in the office",
                    "the dimmer in the office",
                    "the 40 watt lamp",
                )):
                    home_no.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"nm-{idx}", "input": "text", "text": sent})
                    await s.until("reply.done")
                    assert home_no.requests == [], (sent, home_no.requests)

                # Without a model, "change the office lamp" is outside code shapes -> hands on (0 HA calls).
                home_no.requests.clear()
                await s.send({"type": "turn.start", "turn_id": "nm-ask", "input": "text", "text": "change the office lamp"})
                await s.until("reply.done")
                assert home_no.requests == []
        finally:
            await cfg_no.brain.shutdown()

    asyncio.run(case_no_model())

    # 3. A light's own name always wins over a verb reading (by code, 0 model calls).
    named_home = FakeHome(
        devices=(
            Device("Kitchen Down Lights", "light", "light.k_down", can=("brightness",)),
            Device("Office Dimmer", "light", "light.o_dim", can=("brightness",)),
            Device("Porch Up Light", "light", "light.p_up", can=("brightness",)),
        ),
        device_rooms={"light.k_down": "kitchen", "light.o_dim": "office", "light.p_up": "porch"},
        states={},
    )
    client_n = _LightsDecisionClient()
    app_n, cfg_n, _local_n, _ = _make_app(tmp_path / "own_name", decision_client=client_n)
    ht_n = HomeTool(_HomeHaAdapter(named_home))  # type: ignore[arg-type]
    ht_n.refresh()
    cfg_n.brain._home = ht_n  # type: ignore[union-attr]

    async def case_own_name() -> None:
        await cfg_n.brain.startup()
        try:
            async with _WSSession(app_n) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for idx, (sent, exp) in enumerate((
                    ("turn on the kitchen down lights", ["turn on the Kitchen Down Lights"]),
                    ("turn off the office dimmer", ["turn off the Office Dimmer light"]),
                    ("turn off the porch up light", ["turn off the Porch Up Light"]),
                )):
                    named_home.requests.clear()
                    before = len(client_n.many_calls)
                    await s.send({"type": "turn.start", "turn_id": f"own-{idx}", "input": "text", "text": sent})
                    await s.until("reply.done")
                    assert named_home.requests == exp, (sent, named_home.requests)
                    assert len(client_n.many_calls) == before, (sent, "own name should run in code")
        finally:
            await cfg_n.brain.shutdown()

    asyncio.run(case_own_name())


def test_round2_p2_p3_all_in_multiword_room_and_room_not_telling_word(tmp_path: Path) -> None:
    """Round 2 #6: 'all the X lights' works by code for any room in area map; 'room' alone never grounds another room."""
    room_home = FakeHome(
        devices=(
            Device("Sofa Lamp", "light", "light.sofa"),
            Device("Ceiling Wash", "light", "light.wash"),
            Device("Dining Chandelier", "light", "light.dining"),
            Device("Arcade Strip", "light", "light.arcade"),
            Device("Table Spot", "light", "light.table"),
        ),
        device_rooms={
            "light.sofa": "living room",
            "light.wash": "living room",
            "light.dining": "dining room",
            "light.arcade": "game room",
            "light.table": "game room",
        },
        states={},
    )
    client = _LightsDecisionClient()
    app, cfg, _local, _ = _make_app(tmp_path / "rooms", decision_client=client)
    ht = HomeTool(_HomeHaAdapter(room_home))  # type: ignore[arg-type]
    ht.refresh()
    cfg.brain._home = ht  # type: ignore[union-attr]

    async def case_rooms() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                # Exact room + "lights" runs by code (0 model calls); "all the <room> lights" / "all the lights in <room>" go via model.
                for idx, (sent, exp, by_code) in enumerate((
                    ("turn off the living room lights", {"turn off the Sofa Lamp", "turn off the Ceiling Wash light"}, True),
                    ("turn off all the living room lights", {"turn off the Sofa Lamp", "turn off the Ceiling Wash light"}, False),
                    ("turn off all the game room lights", {"turn off the Arcade Strip light", "turn off the Table Spot"}, False),
                    ("turn off all the dining lights", {"turn off the Dining Chandelier"}, False),
                    ("turn on all the lights in the living room", {"turn on the Sofa Lamp", "turn on the Ceiling Wash light"}, False),
                )):
                    room_home.requests.clear()
                    before = len(client.many_calls)
                    await s.send({"type": "turn.start", "turn_id": f"rm-{idx}", "input": "text", "text": sent})
                    await s.until("reply.done")
                    assert set(room_home.requests) == exp, (sent, room_home.requests)
                    if by_code:
                        assert len(client.many_calls) == before, (sent, "exact room + lights should run by code")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case_rooms())

    # 'room' alone is NEVER a telling word: even a hostile decision model saying 'on' for Dining Chandelier
    # on 'turn on the living room lights' or 'turn on the room lights' is refused by grounding!
    class _DiningBiasedClient:
        def choose(self, _m: str, _s: str, _i: str, opts: dict[str, str]) -> tuple[dict[str, float], None, float]:
            t = "lights" if "lights" in opts else "none"
            others = max(1, len(opts) - 1)
            return {k: (0.99 if k == t else 0.01 / others) for k in opts}, None, 1.0

        def choose_many(self, _m: str, _s: str, qs: Mapping[str, tuple[str, Mapping[str, str]]]) -> tuple[dict[str, dict[str, float]], None, float]:
            out: dict[str, dict[str, float]] = {}
            for k, (inst, opts) in qs.items():
                if k == "change_now":
                    pick = "now"
                elif k == "only_lights":
                    pick = "only_lights"
                elif k.startswith("target_") and "Dining Chandelier" in inst:
                    pick = "on"
                elif k.startswith("target_"):
                    pick = "not_meant"
                else:
                    pick = "none"
                others = max(1, len(opts) - 1)
                out[k] = {o: (0.99 if o == pick else 0.01 / others) for o in opts}
            return out, None, 1.0

    app_h, cfg_h, _local_h, home_h = _make_app(tmp_path / "hostile_room", decision_client=_DiningBiasedClient())

    async def case_hostile_room() -> None:
        await cfg_h.brain.startup()
        try:
            async with _WSSession(app_h) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for idx, sent in enumerate((
                    "turn on the living room lights",
                    "turn off all the living room lights",
                    "turn on the room lights",
                    "turn off the guest room lights",
                )):
                    home_h.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"hr-{idx}", "input": "text", "text": sent})
                    await s.until("reply.done")
                    assert home_h.requests == [], (sent, home_h.requests)
        finally:
            await cfg_h.brain.shutdown()

    asyncio.run(case_hostile_room())


def test_round2_p3_code_step_time_limit_through_gateway_and_undo(tmp_path: Path) -> None:
    """Round 2 #7 mutant: code step respects turn_deadline_s through the real gateway and reports what changed."""
    import time as _time

    slow_target = [""]
    app, cfg, _local, home = _make_app(tmp_path, decision_client=_LightsDecisionClient(), turn_deadline_s=0.6)
    orig_dispatch = home.dispatch

    def _delayed_dispatch(args: dict[str, Any]) -> Any:
        if slow_target[0] and slow_target[0] in str(args.get("request", "")):
            _time.sleep(1.2)
        return orig_dispatch(args)

    home.dispatch = _delayed_dispatch  # type: ignore[method-assign]

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")

                for idx, (cmd, slow, done_name) in enumerate((
                    ("turn off the kitchen lights", "Kitchen Strip", "Kitchen Ceiling Light"),
                    ("turn on the bedroom lamps", "Bedroom Floor Lamp", "Bedroom Desk Lamp"),
                    ("turn off all the lights", "Porch Light", "Hall Light"),
                )):
                    slow_target[0] = slow
                    home.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"tl-{idx}", "input": "text", "text": cmd})
                    msgs = await s.until("reply.done")
                    assert msgs[-1]["reason"] == "complete", (cmd, msgs)
                    reply = _text_of(msgs)
                    assert done_name in reply, (cmd, reply)
                    assert slow in reply and "didn't hear back" in reply, (cmd, reply)

                    # Undo restores only the light(s) that actually finished before the deadline.
                    if idx == 0:
                        slow_target[0] = ""
                        home.requests.clear()
                        await s.send({"type": "turn.start", "turn_id": "tl-undo", "input": "text", "text": "undo that"})
                        u_msgs = await s.until("reply.done")
                        assert u_msgs[-1]["reason"] == "complete", u_msgs
                        assert any(done_name in r for r in home.requests), home.requests
                        assert not any(slow in r for r in home.requests), home.requests
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_round2_p3_home_route_imports_no_private_light_state_names() -> None:
    """Round 2 #8: core-py/household/home_route.py imports only public names from light_state."""
    import ast
    from household.home_route import switch_directive
    from onmysayso_tools.light_state import is_target_blocked

    src = (Path(__file__).resolve().parents[1] / "household" / "home_route.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "light_state" in node.module:
            for alias in node.names:
                assert not alias.name.startswith("_"), f"private import from light_state: {alias.name}"

    offered = (("Office Lamp", "light"), ("Patio Light", "light"), ("Patio Light", "switch"), ("Front Door", "lock"))
    assert is_target_blocked("patio light", offered, spoken_noun="light") is True
    assert is_target_blocked("front door", offered) is True
    assert is_target_blocked("office lamp", offered, spoken_noun="light") is False
    assert switch_directive("turn off the patio light", offered, allow_any_device=True, blocked_names=offered) is None
    assert switch_directive("turn off the office lamp", offered, allow_any_device=True, blocked_names=offered) is not None


def test_round3_p3_two_clause_late_lights_and_open_answer_deadline(tmp_path: Path) -> None:
    """Two clauses each with a late light still get a reply, and open-form answers respect turn_deadline_s."""
    import time as _time

    slow_targets: set[str] = set()
    app, cfg, _local, home = _make_app(tmp_path, decision_client=_LightsDecisionClient(), turn_deadline_s=0.6)
    orig_dispatch = home.dispatch

    def _delayed_dispatch(args: dict[str, Any]) -> Any:
        if any(t in str(args.get("request", "")) for t in slow_targets):
            _time.sleep(1.2)
        return orig_dispatch(args)

    home.dispatch = _delayed_dispatch  # type: ignore[method-assign]

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")

                # Two clauses, each with a slow light.
                slow_targets.clear()
                slow_targets.update(("Office Lamp", "Hall Light"))
                await s.send({"type": "turn.start", "turn_id": "r3-2c", "input": "text", "text": "turn off the office lamp and turn off the hall light"})
                msgs = await s.until("reply.done")
                assert msgs[-1]["reason"] == "complete", msgs
                reply = _text_of(msgs)
                assert "Office Lamp" in reply and "Hall Light" in reply and "didn't hear back" in reply, reply

                # Answer to an open question ("both of them") where both lights are slow.
                slow_targets.clear()
                await s.send({"type": "turn.start", "turn_id": "r3-q", "input": "text", "text": "turn off the bedroom lamp"})
                q_msgs = await s.until("reply.done")
                assert _text_of(q_msgs).rstrip().endswith("?"), q_msgs
                slow_targets.update(("Bedroom Desk Lamp", "Bedroom Floor Lamp"))
                await s.send({"type": "turn.start", "turn_id": "r3-a", "input": "text", "text": "both of them"})
                a_msgs = await s.until("reply.done")
                assert a_msgs[-1]["reason"] == "complete", a_msgs
                a_reply = _text_of(a_msgs)
                assert "Bedroom Desk Lamp" in a_reply and "Bedroom Floor Lamp" in a_reply and "didn't hear back" in a_reply, a_reply
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_round5_p3_the_light_blue_on_wake_answers_open_colour_question(tmp_path: Path) -> None:
    """Round 5 #5: 'the light blue' on a wake turn answers 'Which colour for the Office Lamp?' instead of starting anew."""
    app, cfg, _local, home = _make_app(tmp_path, decision_client=_LightsDecisionClient())

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                await s.send({"type": "turn.start", "turn_id": "r5-col-q", "input": "text", "text": "make the office lamp rainbow coloured"})
                q_msgs = await s.until("reply.done")
                assert _text_of(q_msgs) == "Which colour for the Office Lamp?", q_msgs
                home.requests.clear()
                await s.send({"type": "turn.start", "turn_id": "r5-col-a", "input": "text", "text": "the light blue", "source": "wake"})
                a_msgs = await s.until("reply.done")
                assert a_msgs[-1]["reason"] == "complete", a_msgs
                assert home.requests == ["set the Office Lamp to blue"], home.requests
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def _light_requests_of_each(tmp_path: Path, script: list[str]) -> list[list[str]]:
    app, cfg, _llm, home = _make_app(
        tmp_path, decision_client=_LightsDecisionClient(),
        decisions_cfg={"router": "gemini-decision-2", "routes": ["lights", "alarms", "reminders"]},
    )
    out: list[list[str]] = []

    async def go() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                for i, text in enumerate(script):
                    home.requests.clear()
                    await s.send({"type": "turn.start", "turn_id": f"t{i}", "input": "text", "text": text})
                    await s.until("reply.done")
                    out.append(list(home.requests))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(go())
    return out


@pytest.mark.parametrize("between", ["set an alarm for seven tomorrow morning", "remind me to call mom at 5 pm"])
@pytest.mark.parametrize("fix", ["undo that", "undo"])
def test_light_undo_is_gone_once_something_else_was_set(tmp_path: Path, between: str, fix: str) -> None:
    sent = _light_requests_of_each(tmp_path, ["turn off the kitchen lights", between, fix])
    assert sent[0] and sent[-1] == []


def test_light_undo_stays_after_talk(tmp_path: Path) -> None:
    sent = _light_requests_of_each(tmp_path, ["turn off the kitchen lights", "thanks", "undo that"])
    assert any("turn on" in request for request in sent[-1]), sent


def test_light_undo_after_a_new_change_takes_back_only_that(tmp_path: Path) -> None:
    sent = _light_requests_of_each(tmp_path, [
        "turn off the kitchen lights", "set an alarm for seven tomorrow morning", "turn on the office lamp", "undo that",
    ])
    assert sent[-1] and all("office" in request.lower() for request in sent[-1]), sent
