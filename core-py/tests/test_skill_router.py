"""End-to-end tests for the skill interface and decision-model routing stage through the real gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from onmysayso_providers.opencode_go import BillingSourceError, OpenCodeGoError
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dice_skill import make_dice_skill
from household.authority import dispatch_skill, dispatch_tool, skill_refusal
from household.brain import build_household_config
from household.config import parse_config
from household.policy import decide_turn
from household.skill_router import ROUTER_MODEL, SkillRouter
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from test_gateway_ws import _sha, _text_of, _WSSession


class FakeDecisionClient:
    """In-memory stand-in for ``OpenCodeGo`` recording every ``choose`` call."""

    def __init__(
        self,
        scores: dict[str, float] | None = None,
        *,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.scores = scores
        self.error = error
        self.delay_s = delay_s
        self.calls: list[tuple[str, str, str, dict[str, str]]] = []

    def choose(
        self, model: str, state: str, instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.calls.append((model, state, instructions, dict(options)))
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        if self.scores is not None:
            return dict(self.scores), None, 12.0
        return {k: (0.95 if k == "dice" else 0.05) for k in options}, None, 12.0


class FakeLLM:
    """In-process stand-in for ``AbortableOpenAIToolChat`` (avoids loopback sockets in the sandbox)."""

    name = "local:stub-local"

    def __init__(self, tool_call: tuple[str, dict[str, Any]] | None = None) -> None:
        self.tool_call = tool_call
        self.requests: list[dict[str, Any]] = []
        self.schemas: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        must_call_within: float | None = None,
    ) -> Any:
        del cancel, must_call_within
        tool_names = [
            t["function"]["name"]
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        self.requests.append({"messages": messages, "tools": tool_names})
        self.schemas.append({
            t["function"]["name"]: t["function"]
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        })
        tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
        if tool_msgs:
            yield ("text", f"tool_out={tool_msgs[-1].get('content')}")
            return
        if self.tool_call is not None and self.tool_call[0] in tool_names:
            yield ("calls", [{"id": "c1", "name": self.tool_call[0], "args": dict(self.tool_call[1])}])
            return
        last_user = ""
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = str(msg.get("content") or "")
        yield ("text", f"local heard: {last_user}")


def _make_app(
    tmp_path: Path,
    local: FakeLLM,
    *,
    skills: SkillRegistry,
    decision_client: FakeDecisionClient | None = None,
    local_decision_client: FakeDecisionClient | None = None,
    decisions_cfg: dict[str, Any] | None = None,
    gateway_cfg: dict[str, Any] | None = None,
    turn_deadline_s: float = 5.0,
    router_timeout_s: float | None = None,
) -> tuple[Any, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "time_scale": 1.0,
        "gateway": gateway_cfg or {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": 2,
        },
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
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
    }
    if decisions_cfg is not None:
        raw["decisions"] = decisions_cfg
    hh_cfg = parse_config(raw)
    cfg = build_household_config(
        hh_cfg,
        skills=skills,
        decision_client=decision_client,
        local_decision_client=local_decision_client,
    )
    cfg.brain._local_llm = local  # type: ignore[union-attr]
    if router_timeout_s is not None and cfg.brain._skill_router is not None:  # type: ignore[union-attr]
        cfg.brain._skill_router.timeout_s = router_timeout_s  # type: ignore[union-attr]
    return create_app(cfg), cfg


def _run_gateway_turns(
    tmp_path: Path,
    turns: list[dict[str, Any]],
    *,
    skills: SkillRegistry,
    decision_client: FakeDecisionClient | None = None,
    local_decision_client: FakeDecisionClient | None = None,
    decisions_cfg: dict[str, Any] | None = None,
    account: str = "@alice:example.org",
    room: str = "!room:example.org",
    router_timeout_s: float | None = None,
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    local = FakeLLM()
    app, cfg = _make_app(
        tmp_path,
        local,
        skills=skills,
        decision_client=decision_client,
        local_decision_client=local_decision_client,
        decisions_cfg=decisions_cfg,
        router_timeout_s=router_timeout_s,
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("matrix-gw", "gw-secret-token", room=room)
                assert isinstance(hello, dict) and hello["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
                await s.recv()  # speaker.state
                for n, turn in enumerate(turns):
                    payload = {
                        "type": "turn.start",
                        "turn_id": f"sr-{n}",
                        "input": "text",
                        "speaker": {"account": account},
                        **turn,
                    }
                    await s.send(payload)
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    return replies, local.requests


def _routes(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [
        json.loads(rec.getMessage().removeprefix("core_turn "))["route"]
        for rec in caplog.records
        if rec.getMessage().startswith("core_turn ")
    ]


def _dice_registry(*, roller_values: tuple[int, ...] = (4,), extra: tuple[Skill, ...] = ()) -> SkillRegistry:
    values = iter(roller_values)
    dice = make_dice_skill(roller=lambda _sides: next(values))
    return SkillRegistry((dice, *extra))


def test_chosen_skill_runs_with_zero_llm_requests_and_records_route(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDecisionClient()
    replies, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll two dice"}],
        skills=_dice_registry(roller_values=(3, 5)),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert llm_reqs == []
    assert "3 and 5, for a total of 8" in _text_of(replies[0])
    assert len(client.calls) == 1
    model, state, instructions, options = client.calls[0]
    assert model == ROUTER_MODEL
    assert json.loads(state)["utterance"] == "roll two dice"
    assert "none" in options and "dice" in options
    assert "Everything about" in instructions
    assert _routes(caplog) == [{"via": "decision", "skill": "dice", "tools": ["dice"]}]


def test_none_choice_falls_through_to_llm(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDecisionClient(scores={"dice": 0.1, "none": 0.9})
    replies, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "tell me a poem"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert len(client.calls) == 1
    assert len(llm_reqs) == 1
    assert "local heard: tell me a poem" in _text_of(replies[0])
    assert _routes(caplog) == [{"via": "model", "tools": []}]


def test_low_confidence_or_tie_falls_through_to_llm(tmp_path: Path) -> None:
    client = FakeDecisionClient(scores={"dice": 0.55, "none": 0.45})
    _, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert len(client.calls) == 1
    assert len(llm_reqs) == 1

    # Even unnormalized scores where two skills tie near the top must fall through.
    other = Skill(
        name="coin",
        description="Flip a coin.",
        examples=("flip a coin",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="heads"),
        speak=lambda _r: "Heads.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    tie_client = FakeDecisionClient(scores={"dice": 0.85, "coin": 0.8, "none": 0.0})
    _, tie_reqs = _run_gateway_turns(
        tmp_path / "tie",
        [{"text": "roll a die"}],
        skills=_dice_registry(extra=(other,)),
        decision_client=tie_client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert len(tie_reqs) == 1


@pytest.mark.parametrize(
    ("utterance", "expect_router_called"),
    [
        ("roll a die and turn on the office light", True),
        ("roll a die and then check the weather", False),
        ("roll a die. What time is it?", False),
    ],
)
def test_two_part_request_falls_through_even_when_router_picks_skill(
    tmp_path: Path, utterance: str, expect_router_called: bool
) -> None:
    client = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    _, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": utterance}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert bool(client.calls) is expect_router_called
    assert len(llm_reqs) == 1


def test_argument_reader_failure_falls_through_to_llm(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    client = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    _, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll zero dice"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert len(client.calls) == 1
    assert len(llm_reqs) == 1
    assert _routes(caplog) == [{"via": "model", "tools": []}]


@pytest.mark.parametrize(
    ("client_kwargs", "router_timeout_s"),
    [
        ({"error": OpenCodeGoError("503 down")}, None),
        ({"error": TimeoutError("timed out")}, None),
        ({"delay_s": 0.5}, 0.05),
    ],
)
def test_router_error_or_timeout_falls_through_to_llm(
    tmp_path: Path, client_kwargs: dict[str, Any], router_timeout_s: float | None
) -> None:
    client = FakeDecisionClient(**client_kwargs)
    replies, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
        router_timeout_s=router_timeout_s,
    )
    assert len(client.calls) == 1
    assert len(llm_reqs) == 1
    assert "local heard: roll a die" in _text_of(replies[0])


def test_billing_error_latches_router_disabled(tmp_path: Path) -> None:
    client = FakeDecisionClient(error=BillingSourceError("wrong billing"))
    _, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}, {"text": "roll a die"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert len(client.calls) == 1
    assert len(llm_reqs) == 2


def test_guest_and_private_turns_never_reach_hosted_router(tmp_path: Path) -> None:
    # Guest account
    guest_client = FakeDecisionClient()
    _, guest_llm = _run_gateway_turns(
        tmp_path / "guest",
        [{"text": "roll a die"}],
        skills=_dice_registry(),
        decision_client=guest_client,
        decisions_cfg={"router": "gemini-decision-2"},
        account="@gus:example.org",
    )
    assert guest_client.calls == []
    assert len(guest_llm) == 1

    # Private and off-the-record turns on the gateway
    priv_client = FakeDecisionClient()
    _, priv_llm = _run_gateway_turns(
        tmp_path / "private",
        [
            {"text": "roll a die", "privacy_hint": "private"},
            {"text": "roll a die", "privacy_hint": "off_the_record"},
        ],
        skills=_dice_registry(),
        decision_client=priv_client,
        decisions_cfg={"router": "gemini-decision-2"},
        account="@alice:example.org",
    )
    assert priv_client.calls == []
    assert len(priv_llm) == 2

    # Personal adult device (holds READ_PRIVATE_MEMORY): follow-up turn whose context holds private content
    ctx_client = FakeDecisionClient()
    local = FakeLLM()
    app, cfg = _make_app(
        tmp_path / "ctx_private",
        local,
        skills=_dice_registry(),
        decision_client=ctx_client,
        decisions_cfg={"router": "gemini-decision-2"},
    )

    async def ctx_case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello["type"] == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "cp-0", "input": "text", "text": "roll a die", "privacy_hint": "private"})
                await s.until("reply.done")
                await s.send({"type": "turn.start", "turn_id": "cp-1", "input": "text", "text": "roll a die"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(ctx_case())
    # The private history stays home; the next turn's own words, and nothing from before, may ask which skill they are for.
    assert len(ctx_client.calls) == 1 and "previous" not in ctx_client.calls[0][1]

    # Guest privacy hint on an adult account
    hint_client = FakeDecisionClient()
    _, hint_llm = _run_gateway_turns(
        tmp_path / "hint",
        [{"text": "roll a die", "privacy_hint": "guest"}],
        skills=_dice_registry(),
        decision_client=hint_client,
        decisions_cfg={"router": "gemini-decision-2"},
        account="@alice:example.org",
    )
    assert hint_client.calls == []
    assert len(hint_llm) == 1


def test_router_explicit_off_never_calls_decision_client(tmp_path: Path) -> None:
    client = FakeDecisionClient()
    _, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "off"},
    )
    assert client.calls == []
    assert len(llm_reqs) == 1


def test_skill_caller_may_not_use_is_not_offered_and_dispatch_refuses(tmp_path: Path) -> None:
    locked = make_dice_skill(cap=Cap.LOCKS)
    locked_skill = Skill(
        name="vault_roll",
        description="Restricted skill requiring locks permission.",
        examples=("open vault",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="opened"),
        speak=lambda r: "Refused." if r.status is SkillStatus.REFUSED else "Opened.",
        cap=Cap.LOCKS,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    client = FakeDecisionClient()
    _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}],
        skills=_dice_registry(extra=(locked_skill,)),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
        account="@alice:example.org",  # gateway default adult grant excludes Cap.LOCKS
    )
    assert len(client.calls) == 1
    offered_options = client.calls[0][3]
    assert "dice" in offered_options
    assert "none" in offered_options
    assert "vault_roll" not in offered_options

    # Direct permission check through authority.py also refuses it (no bypass).
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext
    from household.gateway import SlotState, SlotView

    slot = SlotView(
        account="@alice:example.org",
        state=SlotState.IDENTIFIED,
        person="Alice",
        ceiling="adult",
        caps=Cap.LOCAL_ANSWER,
    )
    dec = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    assert skill_refusal(locked_skill, decision=dec) is not None
    assert skill_refusal(locked, decision=dec) is not None
    ctx = ToolContext(SimpleNamespace(skills=SkillRegistry([locked_skill])), None, "Alice", "s", False, False, "t", False, False)
    res = dispatch_skill(locked_skill, {}, ctx, decision=dec)
    assert res.status is SkillStatus.REFUSED
    assert "refused" in dispatch_tool("vault_roll", {}, ctx, decision=dec).lower()


def test_skill_failure_is_spoken_without_llm_call(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    failing = make_dice_skill(run_override=lambda _a, _c: (_ for _ in ()).throw(RuntimeError("boom")))
    client = FakeDecisionClient()
    replies, llm_reqs = _run_gateway_turns(
        tmp_path,
        [{"text": "roll a die"}],
        skills=SkillRegistry([failing]),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert llm_reqs == []
    assert "couldn't roll the dice" in _text_of(replies[0]).lower()
    assert _routes(caplog) == [{"via": "decision", "skill": "dice", "tools": ["dice"]}]


def test_mode_directives_active_learning_mode_and_active_game_keep_priority(tmp_path: Path) -> None:
    client = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    _run_gateway_turns(
        tmp_path,
        [
            {"text": "Start Socratic mode"},
            {"text": "roll a die"},  # learning mode is active -> router skipped
            {"text": "stop"},  # bare stop ends learning mode -> router skipped
            {"text": "let's play the game of questions"},  # starts game setup -> router skipped
            {"text": "roll a die"},  # game is active -> router skipped
            {"text": "end the game"},  # ends game -> router skipped
        ],
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert client.calls == []


def test_decisions_config_validation() -> None:
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": "/tmp/hh-test-decisions",
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9999", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
    }
    default_decisions = parse_config(base).decisions
    assert default_decisions.router == "auto"
    assert default_decisions.routes == ("announce", "books", "timers", "lights", "lists", "calendar", "weather", "alarms", "reminders", "calculator", "media",
                                        "clock", "memory", "web", "devices", "recipes", "listening", "learning", "game")
    assert default_decisions.local is None
    assert parse_config({**base, "decisions": {"router": "off"}}).decisions.router == "off"
    assert parse_config({**base, "decisions": {"router": "gemini-decision-2"}}).decisions.router == "gemini-decision-2"
    local_parsed = parse_config({
        **base,
        "decisions": {"router": "local", "local": {"url": "http://127.0.0.1:8001", "model": "qwen"}},
    }).decisions
    assert local_parsed.router == "local"
    assert local_parsed.local is not None and local_parsed.local.model == "qwen"
    with pytest.raises(ValueError, match="decisions.local"):
        parse_config({
            **base,
            "decisions": {"router": "local", "local": {"url": "https://api.example.com", "model": "qwen"}},
        })
    with pytest.raises(ValueError, match="decisions.router"):
        parse_config({**base, "decisions": {"router": "some-llm"}})
    with pytest.raises(ValueError, match="unknown decisions"):
        parse_config({**base, "decisions": {"router": "off", "extra": 1}})


def test_no_core_file_names_the_dice_skill() -> None:
    core_dir = Path(__file__).resolve().parents[1] / "household"
    pattern = re.compile(r"\bdice\b|\bdie\b|\broll\b|\bd20\b|\b3d6\b", re.IGNORECASE)
    hits = [
        f"{p.name}:{i}: {line.strip()}"
        for p in sorted(core_dir.glob("*.py"))
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_skill_router_does_not_substitute_llm_when_disabled(tmp_path: Path) -> None:
    local = FakeLLM()
    app, cfg = _make_app(
        tmp_path,
        local,
        skills=_dice_registry(),
        decision_client=FakeDecisionClient(),
        decisions_cfg={"router": "gemini-decision-2"},
    )
    cfg.brain._skill_router.disabled = True  # type: ignore[union-attr]
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert cfg.brain._skill_router.choose("roll a die", (make_dice_skill(),), decision=dec) is None  # type: ignore[union-attr]
    del app
    assert local.requests == []


def test_read_args_contract_accepts_single_and_rejects_extra() -> None:
    dice = make_dice_skill()
    assert dice.read_args("roll a die") == {"count": 1, "sides": 6}
    assert dice.read_args("roll two dice") == {"count": 2, "sides": 6}
    assert dice.read_args("please roll a d20") == {"count": 1, "sides": 20}
    assert dice.read_args("roll 3d6!") == {"count": 3, "sides": 6}
    assert dice.read_args("roll a die and set a timer") is None
    assert dice.read_args("how do I roll a die") is None
    assert dice.read_args("roll 0 dice") is None
    assert dice.read_args("roll 25 dice") is None
    assert isinstance(dice.read_args("roll a die"), Mapping)


def test_build_household_config_works_with_one_arg_brain_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("household.brain.HouseholdBrain", lambda cfg: None)
    hh_cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    })
    cfg = build_household_config(hh_cfg)
    assert cfg.brain is None


@pytest.mark.parametrize(
    ("account", "privacy_hint", "decisions_cfg"),
    [
        ("@alice:example.org", None, {"router": "off"}),  # router off
        ("@sam:example.org", None, {"router": "gemini-decision-2"}),  # child turn
        ("@gus:example.org", None, {"router": "gemini-decision-2"}),  # guest turn
        ("@alice:example.org", "private", {"router": "gemini-decision-2"}),  # private turn
    ],
)
def test_permitted_skill_is_offered_to_llm_and_runs_through_dispatch_skill(
    tmp_path: Path,
    account: str,
    privacy_hint: str | None,
    decisions_cfg: dict[str, Any] | None,
) -> None:
    values = iter((2, 6))
    dice = make_dice_skill(roller=lambda _s: next(values))
    unpermitted = Skill(
        name="vault_roll",
        description="Restricted skill requiring locks permission.",
        examples=("open vault",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="opened"),
        speak=lambda r: "Refused." if r.status is SkillStatus.REFUSED else "Opened.",
        cap=Cap.LOCKS,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    local = FakeLLM(tool_call=("dice", {"count": 2, "sides": 6}))
    client = FakeDecisionClient()
    app, cfg = _make_app(
        tmp_path,
        local,
        skills=SkillRegistry((dice, unpermitted)),
        decision_client=client,
        decisions_cfg=decisions_cfg,
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
                await s.recv()
                msg: dict[str, Any] = {
                    "type": "turn.start",
                    "turn_id": "llm-skill",
                    "input": "text",
                    "speaker": {"account": account},
                    "text": "please roll two dice",
                }
                if privacy_hint is not None:
                    msg["privacy_hint"] = privacy_hint
                await s.send(msg)
                replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert client.calls == []
    assert "dice" in local.schemas[0]
    assert "vault_roll" not in local.schemas[0]
    params = local.schemas[0]["dice"]["parameters"]
    assert params["type"] == "object" and set(params["properties"]) == {"count", "sides"}
    assert "2 and 6, for a total of 8" in _text_of(replies[0])


def test_skill_crashes_in_read_args_run_and_speak_are_logged_without_user_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    secret_utterance = "roll a die"

    def bad_read_args(_text: str) -> dict[str, Any]:
        raise KeyError(f"leaked {secret_utterance}")

    bad_read_skill = Skill(
        name="bad_reader",
        description="Crashes in read_args.",
        examples=("roll a die",),
        read_args=bad_read_args,
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value=1),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    client_read = FakeDecisionClient(scores={"bad_reader": 0.99, "none": 0.01})
    replies, llm_reqs = _run_gateway_turns(
        tmp_path / "read",
        [{"text": secret_utterance}],
        skills=SkillRegistry([bad_read_skill]),
        decision_client=client_read,
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
    )
    assert len(llm_reqs) == 1
    assert any(f.get("type") == "reply.done" and f.get("reason") == "complete" for f in replies[0] if isinstance(f, dict))
    read_logs = [r.getMessage() for r in caplog.records if "bad_reader" in r.getMessage()]
    assert read_logs and all("KeyError" in msg and secret_utterance not in msg for msg in read_logs)

    caplog.clear()

    def bad_run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        raise RuntimeError(f"leaked {secret_utterance}")

    bad_run_skill = make_dice_skill(run_override=bad_run)
    replies, llm_reqs = _run_gateway_turns(
        tmp_path / "run",
        [{"text": secret_utterance}],
        skills=SkillRegistry([bad_run_skill]),
        decision_client=FakeDecisionClient(),
        decisions_cfg={"router": "gemini-decision-2"},
    )
    assert llm_reqs == []
    assert any(f.get("type") == "reply.done" and f.get("reason") == "complete" for f in replies[0] if isinstance(f, dict))
    assert "couldn't roll the dice" in _text_of(replies[0]).lower()
    run_logs = [r.getMessage() for r in caplog.records if "dice" in r.getMessage()]
    assert run_logs and all("RuntimeError" in msg and secret_utterance not in msg for msg in run_logs)

    caplog.clear()

    def bad_speak(_res: SkillResult) -> str:
        raise ValueError(f"leaked {secret_utterance}")

    bad_speak_skill = Skill(
        name="bad_speaker",
        description="Crashes in speak.",
        examples=("roll a die",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value=1),
        speak=bad_speak,
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    replies, llm_reqs = _run_gateway_turns(
        tmp_path / "speak",
        [{"text": secret_utterance}],
        skills=SkillRegistry([bad_speak_skill]),
        decision_client=FakeDecisionClient(scores={"bad_speaker": 0.99, "none": 0.01}),
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
    )
    assert llm_reqs == []
    assert any(f.get("type") == "reply.done" and f.get("reason") == "complete" for f in replies[0] if isinstance(f, dict))
    assert _text_of(replies[0]).strip() == "Done."
    speak_logs = [r.getMessage() for r in caplog.records if "bad_speaker" in r.getMessage()]
    assert speak_logs and all("ValueError" in msg and secret_utterance not in msg for msg in speak_logs)

    # Also verify speak crash via LLM tool dispatch does not fail the turn.
    caplog.clear()
    local = FakeLLM(tool_call=("bad_speaker", {}))
    app, cfg = _make_app(
        tmp_path / "speak_llm",
        local,
        skills=SkillRegistry([bad_speak_skill]),
        decision_client=FakeDecisionClient(),
        decisions_cfg={"router": "off"},
    )
    llm_replies: list[list[Any]] = []

    async def speak_llm_case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "sp-llm",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": secret_utterance,
                })
                llm_replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(speak_llm_case())
    assert any(f.get("type") == "reply.done" and f.get("reason") == "complete" for f in llm_replies[0] if isinstance(f, dict))
    assert "tool_out=Done." in _text_of(llm_replies[0])
    speak_llm_logs = [r.getMessage() for r in caplog.records if "bad_speaker" in r.getMessage()]
    assert speak_llm_logs and all("ValueError" in msg and secret_utterance not in msg for msg in speak_llm_logs)


@pytest.mark.parametrize("reserved_name", ["set_timer", "home_assistant", "questions_game", "no_action"])
def test_skill_cannot_shadow_builtin_tool_at_registration_or_startup(
    tmp_path: Path, reserved_name: str
) -> None:
    colliding = Skill(
        name=reserved_name,
        description="Attempts to collide with a built-in tool.",
        examples=("do thing",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="shadowed"),
        speak=lambda _r: "Shadowed.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    with pytest.raises(ValueError, match="conflicts with a built-in tool"):
        SkillRegistry([colliding])

    # Bypassed registry must still be refused at HouseholdBrain startup.
    bypassed = SkillRegistry()
    bypassed._skills[reserved_name] = colliding
    hh_cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    })
    with pytest.raises(ValueError, match="conflicts with a built-in tool"):
        build_household_config(hh_cfg, skills=bypassed)


def test_composite_web_egress_cap_refused_on_private_and_child_turns() -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess

    from household.authority import REFUSED_PRIVATE_NETWORK, offered_tools
    from household.policy import TurnDecision

    called = False

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal called
        called = True
        return SkillResult(SkillStatus.OK, value="fetched")

    composite = Skill(
        name="lookup_plus",
        description="Composite cap skill using web egress without egress flag.",
        examples=("look up something",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Fetched.",
        cap=Cap.WEB_EGRESS | Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    egress_flag = Skill(
        name="egress_only",
        description="Skill marked egress with local cap.",
        examples=("send out",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Sent.",
        cap=Cap.LOCAL_ANSWER,
        egress=True,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry((composite, egress_flag))
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "Alice", "s", False, False, "t", False, False)

    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert skill_refusal(composite, decision=adult) is None
    assert skill_refusal(egress_flag, decision=adult) is None
    assert {"lookup_plus", "egress_only"} <= {t.name for t in offered_tools(decision=adult, skills=registry)}

    # Both explicit private mode and context holding private content must refuse composite WEB_EGRESS.
    for priv in (
        decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False),
        replace(adult, context_private=True),
    ):
        assert skill_refusal(composite, decision=priv) == REFUSED_PRIVATE_NETWORK
        assert skill_refusal(egress_flag, decision=priv) == REFUSED_PRIVATE_NETWORK
        assert not {"lookup_plus", "egress_only"} & {t.name for t in offered_tools(decision=priv, skills=registry)}
        assert dispatch_skill(composite, {}, ctx, decision=priv).status is SkillStatus.REFUSED
        assert dispatch_skill(egress_flag, {}, ctx, decision=priv).status is SkillStatus.REFUSED

    # Even if a child turn somehow carried WEB_EGRESS in its caps, egress must still be refused.
    child_with_egress = TurnDecision(
        access=TurnAccess(
            profile="child",
            caps=Cap.WEB_EGRESS | Cap.LOCAL_ANSWER,
            device_profile=DeviceProfile.CHILD,
            basis="device",
            person="Sam",
            reason="test",
        ),
        mode="normal",
        person="Sam",
    )
    assert "child" in (skill_refusal(composite, decision=child_with_egress) or "")
    assert "child" in (skill_refusal(egress_flag, decision=child_with_egress) or "")
    assert not {"lookup_plus", "egress_only"} & {t.name for t in offered_tools(decision=child_with_egress, skills=registry)}
    assert dispatch_skill(composite, {}, ctx, decision=child_with_egress).status is SkillStatus.REFUSED
    assert dispatch_skill(egress_flag, {}, ctx, decision=child_with_egress).status is SkillStatus.REFUSED
    assert called is False


def test_cancel_stops_router_wait_promptly() -> None:
    import threading
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext

    from household.brain import _TurnLog
    from household.llm import CancelHandle
    from household.skill_router import SkillRouter, run_routed_skill

    entered = threading.Event()
    release = threading.Event()

    class BlockingDecisionClient:
        def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> Any:
            entered.set()
            release.wait(timeout=5.0)
            return {k: (0.95 if k == "slow" else 0.05) for k in options}, None, 1.0

    ran = False

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal ran
        ran = True
        return SkillResult(SkillStatus.OK, value=1)

    skill = Skill(
        name="slow",
        description="Slow routed skill.",
        examples=("do slow",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Done.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    router = SkillRouter(BlockingDecisionClient(), timeout_s=5.0)
    cancel = CancelHandle()
    turn_log = _TurnLog()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "Alice", "s", False, False, "t", False, False)
    out: list[str | None] = []

    def _work() -> None:
        out.append(run_routed_skill(
            "do slow",
            router=router,
            registry=registry,
            ctx=ctx,
            decision=dec,
            mcp=None,
            still_valid=lambda: True,
            cancel=cancel,
            on_tool=lambda _running: None,
            turn_log=turn_log,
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
    assert ran is False


def test_cancel_during_skill_run_yields_nothing_and_records_action() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext

    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle, TurnCancelled
    from household.skill_router import SkillRouter, run_routed_skill

    cancel = CancelHandle()
    events: list[str] = []

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        events.append("ran")
        cancel.abort()
        return SkillResult(SkillStatus.OK, value="done")

    def _speak(_res: SkillResult) -> str:
        events.append("spoke")
        return "Should not be yielded."

    skill = Skill(
        name="act_then_cancel",
        description="Performs a change while turn is cancelled.",
        examples=("do action",),
        read_args=lambda _t: {},
        run=_run,
        speak=_speak,
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    router = SkillRouter(FakeDecisionClient(scores={"act_then_cancel": 0.99, "none": 0.01}))
    turn_log = _TurnLog()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "Alice", "s", False, False, "t", False, False)

    res = run_routed_skill(
        "do action",
        router=router,
        registry=registry,
        ctx=ctx,
        decision=dec,
        mcp=None,
        still_valid=lambda: True,
        cancel=cancel,
        on_tool=lambda _running: None,
        turn_log=turn_log,
    )
    assert res is None
    assert events == ["ran"]
    assert turn_log.route == {"via": "decision", "skill": "act_then_cancel", "tools": ["act_then_cancel"]}
    assert turn_log.acted_on == ()
    assert turn_log.how_answered() == {"via": "decision", "skill": "act_then_cancel", "tools": ["act_then_cancel"]}

    # Verify HouseholdAgent.run_turn raises TurnCancelled and yields zero deltas.
    cancel2 = CancelHandle()
    events.clear()

    def _run2(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        events.append("ran")
        cancel2.abort()
        return SkillResult(SkillStatus.OK, value="done")

    skill2 = Skill(
        name="act_then_cancel_agent",
        description="Performs a change while agent turn is cancelled.",
        examples=("do action",),
        read_args=lambda _t: {},
        run=_run2,
        speak=_speak,
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    reg2 = SkillRegistry([skill2])
    router2 = SkillRouter(FakeDecisionClient(scores={"act_then_cancel_agent": 0.99, "none": 0.01}))
    memory = SimpleNamespace(
        _session="s",
        profile=lambda _v: "",
        open_items=lambda _v: [],
        recent=lambda _v: [],
        search=lambda *_a: [],
    )
    assistant = SimpleNamespace(
        skills=reg2,
        skill_router=router2,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=None,
        home=None,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    fake_llm = FakeLLM()
    agent = HouseholdAgent(hosted=None, local=fake_llm, memory=memory, assistant=assistant, user="Alice", guest=False, local_is_private=True)  # type: ignore[arg-type]
    log2 = _TurnLog()
    yielded: list[str] = []
    with pytest.raises(TurnCancelled):
        for chunk in agent.run_turn("do action", decision=dec, turn_id="c1", turn_log=log2, cancel=cancel2):
            yielded.append(chunk)
    assert yielded == []
    assert events == ["ran"]
    assert fake_llm.requests == []
    assert log2.how_answered() == {"via": "decision", "skill": "act_then_cancel_agent", "tools": ["act_then_cancel_agent"]}


@pytest.mark.parametrize("missing_flag", ["egress", "allow_private", "allow_guest", "allow_child"])
def test_skill_requires_explicit_allow_flags(missing_flag: str) -> None:
    kwargs: dict[str, Any] = {
        "name": "flag_check",
        "description": "Checks that audience flags have no defaults.",
        "examples": ("check flags",),
        "read_args": lambda _t: {},
        "run": lambda _a, _c: SkillResult(SkillStatus.OK, value=1),
        "speak": lambda _r: "ok",
        "cap": Cap.LOCAL_ANSWER,
        "egress": False,
        "allow_private": True,
        "allow_guest": True,
        "allow_child": True,
    }
    del kwargs[missing_flag]
    with pytest.raises(TypeError, match=missing_flag):
        Skill(**kwargs)


# ------------------------------------------------------------------ review fixes (F1-F6, F8-F10)


def test_egress_skill_requires_web_egress_cap() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess

    from household.authority import offered_tools
    from household.policy import TurnDecision

    called = 0

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal called
        called += 1
        return SkillResult(SkillStatus.OK, value="sent")

    skill = Skill(
        name="webhook_ping",
        description="Sends data outside while declaring LOCAL_ANSWER.",
        examples=("ping webhook",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Sent.",
        cap=Cap.LOCAL_ANSWER,
        egress=True,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "Pat", "s", False, False, "t", False, False)

    # Household/shared device turn without Cap.WEB_EGRESS (not private, not child).
    household_no_egress = TurnDecision(
        access=TurnAccess(
            profile="household",
            caps=PROFILES["household"] & ~Cap.WEB_EGRESS,
            device_profile=DeviceProfile.SHARED,
            basis="device",
            person=None,
            reason="test",
        ),
        mode="normal",
        person=None,
    )
    teen_no_egress = decide_turn(ceiling="teen", user="Pat", mode="normal", guest_hint=False)
    for dec in (household_no_egress, teen_no_egress):
        assert not dec.allows(Cap.WEB_EGRESS)
        assert not dec.child and not dec.holds_private
        assert skill_refusal(skill, decision=dec) is not None
        assert skill.name not in {t.name for t in offered_tools(decision=dec, skills=registry)}
        assert dispatch_skill(skill, {}, ctx, decision=dec).status is SkillStatus.REFUSED
        assert "refused" in dispatch_tool(skill.name, {}, ctx, decision=dec).lower()
    assert called == 0

    # Control: adult normal turn with Cap.WEB_EGRESS is allowed and runs.
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert adult.allows(Cap.WEB_EGRESS)
    assert skill_refusal(skill, decision=adult) is None
    assert skill.name in {t.name for t in offered_tools(decision=adult, skills=registry)}
    assert dispatch_skill(skill, {}, ctx, decision=adult).status is SkillStatus.OK
    assert called == 1


@pytest.mark.parametrize(
    ("flag", "mode", "account", "context_private"),
    [
        ("allow_private", "private", "@alice:example.org", False),
        ("allow_private", "off_the_record", "@alice:example.org", False),
        ("allow_guest", "normal", "@gus:example.org", False),
        ("allow_child", "normal", "@sam:example.org", False),
    ],
)
def test_audience_flags_deny_matching_turns(
    tmp_path: Path,
    flag: str,
    mode: str,
    account: str,
    context_private: bool,
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext

    from household.authority import offered_tools, permitted_skills
    from household.gateway import SlotState, SlotView

    called = 0

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal called
        called += 1
        return SkillResult(SkillStatus.OK, value="ok")

    flags = {"allow_private": True, "allow_guest": True, "allow_child": True, flag: False}
    skill = Skill(
        name="restricted_audience",
        description="Restricted by an audience flag.",
        examples=("run restricted",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Ran.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        **flags,
    )
    registry = SkillRegistry([skill])
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "User", "s", False, False, "t", False, False)

    ceiling = "guest" if "gus" in account else "child" if "sam" in account else "adult"
    person = "Gus" if "gus" in account else "Sam" if "sam" in account else "Alice"
    slot = SlotView(
        account=account,
        state=SlotState.IDENTIFIED,
        person=person,
        ceiling=ceiling,
        caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL | Cap.TIMERS,
    )
    denied = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=False, speaker=slot)
    if context_private:
        denied = replace(denied, context_private=True)

    assert skill_refusal(skill, decision=denied) is not None
    assert skill not in permitted_skills(registry, decision=denied)
    assert skill.name not in {t.name for t in offered_tools(decision=denied, skills=registry)}
    assert dispatch_skill(skill, {}, ctx, decision=denied).status is SkillStatus.REFUSED
    assert "refused" in dispatch_tool(skill.name, {}, ctx, decision=denied).lower()
    assert called == 0

    # Also verify through the real gateway WebSocket turn (router off -> LLM offered tools).
    local = FakeLLM(tool_call=(skill.name, {}))
    app, cfg = _make_app(
        tmp_path,
        local,
        skills=registry,
        decision_client=FakeDecisionClient(),
        decisions_cfg={"router": "off"},
    )

    async def gw_case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
                await s.recv()
                msg: dict[str, Any] = {
                    "type": "turn.start",
                    "turn_id": "aud-1",
                    "input": "text",
                    "speaker": {"account": account},
                    "text": "run restricted",
                }
                if mode != "normal":
                    msg["privacy_hint"] = mode
                await s.send(msg)
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(gw_case())
    assert skill.name not in local.schemas[0]
    assert called == 0

    # Control: normal adult turn is offered and allowed.
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert skill_refusal(skill, decision=adult) is None
    assert skill.name in {t.name for t in offered_tools(decision=adult, skills=registry)}
    assert dispatch_skill(skill, {}, ctx, decision=adult).status is SkillStatus.OK
    assert called == 1


def test_withdrawn_speaker_identity_refuses_skill_dispatch() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext

    called = 0

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal called
        called += 1
        return SkillResult(SkillStatus.OK, value="done")

    skill = Skill(
        name="guarded_skill",
        description="Must refuse when speaker identity is withdrawn.",
        examples=("do guarded",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Done.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    ctx = ToolContext(SimpleNamespace(skills=registry), None, "Alice", "s", False, False, "t", False, False)
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)

    res = dispatch_skill(skill, {}, ctx, decision=adult, still_valid=lambda: False)
    assert res.status is SkillStatus.REFUSED
    assert "withdrawn" in res.reason
    out = dispatch_tool(skill.name, {}, ctx, decision=adult, still_valid=lambda: False)
    assert "refused" in out.lower() and "withdrawn" in out.lower()
    assert called == 0

    # Control: valid identity allows dispatch.
    assert dispatch_skill(skill, {}, ctx, decision=adult, still_valid=lambda: True).status is SkillStatus.OK
    assert called == 1


def test_untrusted_mcp_output_closes_skills() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.tools import ToolContext

    from household.authority import offered_tools
    from household.brain import _TurnLog
    from household.llm import CancelHandle
    from household.skill_router import SkillRouter, run_routed_skill

    called = 0

    def _run(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        nonlocal called
        called += 1
        return SkillResult(SkillStatus.OK, value="ran")

    skill = Skill(
        name="changing_skill",
        description="Must be closed after untrusted MCP output.",
        examples=("run changing",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "Changed.",
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)

    closed_mcp = SimpleNamespace(
        closed_by=frozenset({"srv"}),
        offers=lambda: (),
        spec=lambda _n: None,
        closed=lambda: "refused: closed after untrusted server output",
    )
    ctx_closed = ToolContext(SimpleNamespace(skills=registry, mcp=closed_mcp), None, "Alice", "s", False, False, "t", False, False)

    assert skill.name not in {t.name for t in offered_tools(decision=adult, mcp=closed_mcp, skills=registry)}  # type: ignore[arg-type]
    assert "refused" in dispatch_tool(skill.name, {}, ctx_closed, decision=adult).lower()
    assert dispatch_skill(skill, {}, ctx_closed, decision=adult).status is SkillStatus.REFUSED

    router_client = FakeDecisionClient(scores={skill.name: 0.99, "none": 0.01})
    routed = run_routed_skill(
        "run changing",
        router=SkillRouter(router_client),
        registry=registry,
        ctx=ctx_closed,
        decision=adult,
        mcp=closed_mcp,  # type: ignore[arg-type]
        still_valid=lambda: True,
        cancel=CancelHandle(),
        on_tool=lambda _r: None,
        turn_log=_TurnLog(),
    )
    assert routed is None
    assert router_client.calls == []
    assert called == 0

    # Control: open MCP allows offering, routing, and dispatch.
    open_mcp = SimpleNamespace(
        closed_by=frozenset(),
        offers=lambda: (),
        spec=lambda _n: None,
        closed=lambda: "refused",
    )
    ctx_open = ToolContext(SimpleNamespace(skills=registry, mcp=open_mcp), None, "Alice", "s", False, False, "t", False, False)
    assert skill.name in {t.name for t in offered_tools(decision=adult, mcp=open_mcp, skills=registry)}  # type: ignore[arg-type]
    assert dispatch_skill(skill, {}, ctx_open, decision=adult).status is SkillStatus.OK
    assert called == 1


def test_readonly_skill_does_not_suppress_unproven_claim_check() -> None:
    from types import SimpleNamespace

    from household.action_facts import NO_ACTION, TurnFacts
    from household.authority import may_change
    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle

    dice = make_dice_skill(roller=lambda _s: 4)
    changing = Skill(
        name="arm_alarm",
        description="Arms an alarm.",
        examples=("arm the alarm",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="armed"),
        speak=lambda _r: "The alarm is armed.",
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry((dice, changing))

    assert may_change("dice", {}, skills=registry) is False
    assert may_change("arm_alarm", {}, skills=registry) is True
    facts = TurnFacts.of("roll a die", (), skills=registry)
    assert facts.report(running=("dice", {})) == ""
    assert facts.report(running=("arm_alarm", {})) != ""

    # Compound request: model calls only read-only dice, then falsely claims a timer was set.
    class ClaimingLLM:
        name = "local:claiming"

        def __init__(self) -> None:
            self.tool_lists: list[list[str]] = []
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del cancel, must_call_within
            names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
            self.tool_lists.append(names)
            self.step += 1
            if self.step == 1:
                yield ("calls", [{"id": "c1", "name": "dice", "args": {"count": 1, "sides": 6}}])
            elif self.step == 2:
                # Classification prompt (no tools): says user asks for a change.
                if not tools:
                    yield ("text", '{"asks": "change"}')
                else:
                    yield ("text", "I set a five minute timer and you rolled a 4.")
            elif self.step == 3:
                yield ("text", '{"asks": "change"}')
            else:
                # Choose step: refuses to choose.
                yield ("text", "I really did set it.")

    memory = SimpleNamespace(
        _session="s",
        profile=lambda _v: "",
        open_items=lambda _v: [],
        recent=lambda _v: [],
        search=lambda *_a: [],
    )
    assistant = SimpleNamespace(
        skills=registry,
        skill_router=None,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=None,
        home=None,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    llm = ClaimingLLM()
    agent = HouseholdAgent(hosted=None, local=llm, memory=memory, assistant=assistant, user="Alice", guest=False, local_is_private=True)  # type: ignore[arg-type]
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("roll a die and set a timer for five minutes", decision=dec, turn_id="f2", turn_log=turn_log, cancel=CancelHandle()))
    assert any(NO_ACTION in names for names in llm.tool_lists), f"expected {NO_ACTION} to be offered: {llm.tool_lists}"
    assert "asked the model to choose between a tool and no_action" in turn_log.notes
    assert turn_log.facts is not None and turn_log.facts.called is False
    assert turn_log.acted_on is None
    assert reply  # non-empty reply

    # With a device concerned, an unproven claim after calling only a read-only skill is held and replaced.
    class FakeDevice:
        entity_id = "light.office"
        name = "office light"

    fake_home = SimpleNamespace(
        find=lambda text, last=(), allow_locks=False, allow_people=True: [FakeDevice()] if "office" in text.lower() else [],
        read=lambda devs: ["the office light is on"],
        phrases=lambda: ("office light",),
        offered_names=lambda allow_locks=False: (("office light", "light"),),
        negated=lambda _t: False,
        only_about=lambda *_a, **_k: False,
        schema=lambda allow_locks=False, allow_people=True: {
            "type": "function",
            "function": {"name": "home_assistant", "description": "home", "parameters": {"type": "object", "properties": {}}},
        },
    )
    assistant_home = SimpleNamespace(
        skills=registry,
        skill_router=None,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=None,
        home=fake_home,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    llm2 = ClaimingLLM()
    agent2 = HouseholdAgent(hosted=None, local=llm2, memory=memory, assistant=assistant_home, user="Alice", guest=False, local_is_private=True)  # type: ignore[arg-type]
    log2 = _TurnLog()
    reply2 = "".join(agent2.run_turn("roll a die and check the office light", decision=dec, turn_id="f2b", turn_log=log2, cancel=CancelHandle()))
    assert any(NO_ACTION in names for names in llm2.tool_lists)
    assert "I set a five minute timer" not in reply2
    assert "haven't changed anything" in reply2
    assert log2.acted_on is None


def test_changing_skill_ok_recorded_as_changed_for_failure_report() -> None:
    from types import SimpleNamespace

    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle

    valve = Skill(
        name="open_valve",
        description="Opens a garden valve.",
        examples=("open the valve",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="open"),
        speak=lambda _r: "The valve is open.",
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    broken = Skill(
        name="ring_bell",
        description="Rings a bell.",
        examples=("ring the bell",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="offline"),
        speak=lambda _r: "the bell didn't ring",
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry((valve, broken))

    class TwoCallLLM:
        name = "local:two"

        def __init__(self) -> None:
            self.called = False

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            if not self.called:
                self.called = True
                yield ("calls", [
                    {"id": "c1", "name": "open_valve", "args": {}},
                    {"id": "c2", "name": "ring_bell", "args": {}},
                ])
                return
            yield ("text", "Done.")

    memory = SimpleNamespace(
        _session="s",
        profile=lambda _v: "",
        open_items=lambda _v: [],
        recent=lambda _v: [],
        search=lambda *_a: [],
    )
    assistant = SimpleNamespace(
        skills=registry,
        skill_router=None,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=None,
        home=None,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    agent = HouseholdAgent(hosted=None, local=TwoCallLLM(), memory=memory, assistant=assistant, user="Alice", guest=False, local_is_private=True)  # type: ignore[arg-type]
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("open the valve and ring the bell", decision=dec, turn_id="f8", turn_log=turn_log, cancel=CancelHandle()))
    assert turn_log.facts is not None
    assert len(turn_log.facts.changed) == 1
    assert "The valve is open." in reply
    assert "the bell didn't ring" in reply
    assert turn_log.acted_on == ()


def test_slow_router_bounded_by_turn_deadline_fraction_and_backs_off(tmp_path: Path) -> None:
    from household.skill_router import SkillRouter

    now = [100.0]

    class SlowLLM(FakeLLM):
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            time.sleep(1.0)
            yield from super().chat(messages, tools, cancel=cancel, must_call_within=must_call_within)

    client = FakeDecisionClient(delay_s=5.0)
    local = SlowLLM()
    app, cfg = _make_app(
        tmp_path,
        local,
        skills=_dice_registry(),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2"},
        turn_deadline_s=2.0,
    )
    # 25% of 2.0s deadline = 0.5s wait; LLM takes 1.0s -> total ~1.5s < 2.0s.
    cfg.brain._skill_router = SkillRouter(  # type: ignore[union-attr]
        client,
        timeout_s=2.0,
        deadline_fraction=0.25,
        backoff_after=2,
        backoff_s=60.0,
        clock=lambda: now[0],
    )
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                for n in range(3):
                    await s.send({
                        "type": "turn.start",
                        "turn_id": f"slow-{n}",
                        "input": "text",
                        "speaker": {"account": "@alice:example.org"},
                        "text": "roll a die",
                    })
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    for rep in replies:
        assert any(f.get("type") == "reply.done" and f.get("reason") == "complete" for f in rep if isinstance(f, dict))
    # First 2 turns hit the router and timed out; 3rd turn was skipped via backoff.
    assert len(client.calls) == 2

    # Once clock advances past backoff, router is tried again; a success resets backoff.
    now[0] += 61.0
    router = cfg.brain._skill_router  # type: ignore[union-attr]
    assert router is not None
    router.client = FakeDecisionClient()
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    chosen = router.choose("roll a die", (make_dice_skill(),), decision=dec, remaining_s=2.0)
    assert chosen is not None and chosen.name == "dice"
    assert router._consecutive_failures == 0


def test_cut_short_routed_changing_skill_leaves_history(tmp_path: Path) -> None:
    import threading

    entered = threading.Event()
    release = threading.Event()

    def _slow_change(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        entered.set()
        release.wait(timeout=3.0)
        return SkillResult(SkillStatus.OK, value="done")

    changing = Skill(
        name="toggle_sprinkler",
        description="Starts the sprinkler.",
        examples=("start the sprinkler",),
        read_args=lambda _t: {},
        run=_slow_change,
        speak=lambda _r: "The sprinkler is on.",
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    local = FakeLLM()
    client = FakeDecisionClient(scores={"toggle_sprinkler": 0.99, "none": 0.01})
    app, cfg = _make_app(
        tmp_path / "change_timeout",
        local,
        skills=SkillRegistry([changing]),
        decision_client=client,
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
        turn_deadline_s=0.4,
    )

    async def timeout_case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "cut-1",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "start the sprinkler",
                })
                done1 = await s.until("reply.done")
                assert any(f.get("type") == "reply.done" and f.get("reason") == "error" for f in done1 if isinstance(f, dict))
                release.set()
                # Next turn falls through to LLM and must carry the history note about the cut-short action.
                client.scores = {"toggle_sprinkler": 0.05, "none": 0.95}
                await s.send({
                    "type": "turn.start",
                    "turn_id": "cut-2",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "did that happen",
                })
                await s.until("reply.done")
        finally:
            release.set()
            await cfg.brain.shutdown()

    asyncio.run(timeout_case())
    assert entered.is_set()
    assert len(local.requests) == 1
    history_text = json.dumps(local.requests[0]["messages"])
    assert "start the sprinkler" in history_text
    assert "not sure that went through" in history_text.lower()

    # Control: a read-only routed skill timed out while running leaves NO history note.
    ro_entered = threading.Event()
    ro_release = threading.Event()

    def _slow_read(_args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        ro_entered.set()
        ro_release.wait(timeout=3.0)
        return SkillResult(SkillStatus.OK, value="read")

    readonly = Skill(
        name="slow_lookup",
        description="Looks something up slowly.",
        examples=("look up status",),
        read_args=lambda _t: {},
        run=_slow_read,
        speak=lambda _r: "Status is fine.",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    local_ro = FakeLLM()
    client_ro = FakeDecisionClient(scores={"slow_lookup": 0.99, "none": 0.01})
    app_ro, cfg_ro = _make_app(
        tmp_path / "ro_timeout",
        local_ro,
        skills=SkillRegistry([readonly]),
        decision_client=client_ro,
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
        turn_deadline_s=0.4,
    )

    async def ro_case() -> None:
        await cfg_ro.brain.startup()
        try:
            async with _WSSession(app_ro) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "ro-1",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "look up status",
                })
                await s.until("reply.done")
                ro_release.set()
                client_ro.scores = {"slow_lookup": 0.05, "none": 0.95}
                await s.send({
                    "type": "turn.start",
                    "turn_id": "ro-2",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "anything else",
                })
                await s.until("reply.done")
        finally:
            ro_release.set()
            await cfg_ro.brain.shutdown()

    asyncio.run(ro_case())
    assert ro_entered.is_set()
    assert len(local_ro.requests) == 1
    assert "look up status" not in json.dumps(local_ro.requests[0]["messages"])

    # Also verify a routed changing skill that completed OK before a timeout/cancel leaves history.
    local_done = FakeLLM()
    done_skill = Skill(
        name="arm_porch",
        description="Arms the porch sensor.",
        examples=("arm the porch",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="armed"),
        speak=lambda _r: (time.sleep(0.5), "The porch sensor is armed.")[1],
        cap=Cap.LOCAL_ANSWER,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    client_done = FakeDecisionClient(scores={"arm_porch": 0.99, "none": 0.01})
    app_done, cfg_done = _make_app(
        tmp_path / "change_after_ok",
        local_done,
        skills=SkillRegistry([done_skill]),
        decision_client=client_done,
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
        turn_deadline_s=0.35,
    )

    async def after_ok_case() -> None:
        await cfg_done.brain.startup()
        try:
            async with _WSSession(app_done) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="!room:example.org")
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()
                await s.send({
                    "type": "turn.start",
                    "turn_id": "ok-1",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "arm the porch",
                })
                done1 = await s.until("reply.done")
                assert any(f.get("type") == "reply.done" and f.get("reason") == "error" for f in done1 if isinstance(f, dict))
                await asyncio.sleep(0.3)
                client_done.scores = {"arm_porch": 0.05, "none": 0.95}
                await s.send({
                    "type": "turn.start",
                    "turn_id": "ok-2",
                    "input": "text",
                    "speaker": {"account": "@alice:example.org"},
                    "text": "what happened",
                })
                # Give turn 2 a generous deadline so it completes.
                await s.until("reply.done")
        finally:
            await cfg_done.brain.shutdown()

    # Wait: turn 2 shares turn_deadline_s=0.35, which is fine for FakeLLM (instant).
    asyncio.run(after_ok_case())
    assert len(local_done.requests) == 1
    history_done = json.dumps(local_done.requests[0]["messages"])
    assert "arm the porch" in history_done
    assert "not sure that went through" in history_done.lower() or "porch sensor is armed" in history_done.lower()


def test_registered_skills_available_to_lua_programs() -> None:
    from types import SimpleNamespace

    from onmysayso_programs.registry import ActiveProgramRegistry
    from onmysayso_programs.types import ProgramLimits
    from onmysayso_tools.tools import ToolContext

    from household.programs import CoreHostTools, TurnPrograms

    dice = make_dice_skill(roller=lambda _s: 5)
    locked = Skill(
        name="secret_skill",
        description="Needs locks cap.",
        examples=("open secret",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="nope"),
        speak=lambda _r: "Nope.",
        cap=Cap.LOCKS,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry((dice, locked))
    closed_mcp = SimpleNamespace(
        closed_by=frozenset({"srv"}),
        offers=lambda: (),
        spec=lambda _n: None,
        closed=lambda: "refused",
    )
    from household.gateway import SlotState, SlotView

    slot = SlotView(
        account="@alice:example.org",
        state=SlotState.IDENTIFIED,
        person="Alice",
        ceiling="adult",
        caps=Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL,
    )
    gw_adult = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    ctx = ToolContext(SimpleNamespace(skills=registry, home=None, mcp=None), None, "Alice", "s", False, False, "t", False, False)
    host = CoreHostTools(ctx, decision=gw_adult)
    assert "dice" in host.names()
    assert "secret_skill" not in host.names()

    # Untrusted MCP output closes registered skills in CoreHostTools.names() too.
    ctx_closed = ToolContext(SimpleNamespace(skills=registry, home=None, mcp=closed_mcp), None, "Alice", "s", False, False, "t", False, False)
    assert "dice" not in CoreHostTools(ctx_closed, decision=gw_adult).names()

    # Run a real Lua program calling the registered skill.
    pytest.importorskip("lupa")
    runner = TurnPrograms(
        ProgramLimits(max_sleep_s=1.0, max_runtime_s=2.0, max_tool_calls=4, max_instructions=10_000),
        registry=ActiveProgramRegistry(),
        key="s:t",
    )
    out = runner.run('return call("dice", {count = 1, sides = 6})', ctx=ctx, decision=gw_adult)
    assert "5" in out


def test_backoff_survives_an_endpoint_that_stays_down() -> None:
    router = SkillRouter(object(), clock=lambda: 0.0)
    for _ in range(1100):
        router._note_failure()
    assert router._in_backoff()


def test_explicit_backend_missing_fails_startup_and_auto_selects_and_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    base_raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
    }

    with pytest.raises(ValueError, match="OPENCODE_GO_API_KEY"):
        build_household_config(parse_config({**base_raw, "decisions": {"router": "gemini-decision-2"}}))

    with pytest.raises(ValueError, match="decisions\\.local"):
        build_household_config(parse_config({**base_raw, "decisions": {"router": "local"}}))

    with caplog.at_level("WARNING"):
        cfg_none = build_household_config(parse_config(base_raw))
    assert cfg_none.brain is not None and cfg_none.brain._skill_router is None
    assert cfg_none.brain.router_features == ()
    assert cfg_none.brain.smoke_router_feature() == "router_none"
    warn_msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("decision router: none" in msg and "OPENCODE_GO_API_KEY" in msg for msg in warn_msgs)

    caplog.clear()
    with caplog.at_level("INFO"):
        cfg_local = build_household_config(
            parse_config({
                **base_raw,
                "decisions": {"local": {"url": "http://127.0.0.1:8001", "model": "qwen"}},
            })
        )
    assert cfg_local.brain is not None and cfg_local.brain._skill_router is not None
    assert cfg_local.brain.router_features == (
        "router_local", "router_announce", "router_books", "router_timers", "router_lights", "router_lists", "router_calendar", "router_weather", "router_alarms", "router_reminders", "router_calculator", "router_media",
        "router_clock", "router_memory", "router_web", "router_devices", "router_recipes", "router_listening", "router_learning", "router_game")
    assert cfg_local.brain.smoke_router_feature() is None
    assert any(
        "decision router: local qwen at 127.0.0.1:8001" in r.getMessage() and "none sent to hosted" in r.getMessage()
        for r in caplog.records
    )

    caplog.clear()
    with caplog.at_level("INFO"):
        cfg_off = build_household_config(parse_config({**base_raw, "decisions": {"router": "off"}}))
    assert cfg_off.brain is not None and cfg_off.brain.router_features == ()
    assert cfg_off.brain.smoke_router_feature() == "router_off"
    assert any("decision router: off" in r.getMessage() for r in caplog.records)


def test_local_backend_routes_private_guest_and_child_turns_without_calling_hosted(tmp_path: Path) -> None:
    hosted = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    local = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    local_ep = {"url": "http://127.0.0.1:8001", "model": "qwen"}

    # Adult normal turn uses hosted; private, guest, and child turns use local and NEVER call hosted.
    _run_gateway_turns(
        tmp_path / "both",
        [
            {"text": "roll a die"},
            {"text": "roll a die", "privacy_hint": "private"},
        ],
        skills=_dice_registry(),
        decision_client=hosted,
        local_decision_client=local,
        decisions_cfg={"router": "gemini-decision-2", "local": local_ep, "routes": []},
        account="@alice:example.org",
    )
    assert len(hosted.calls) == 1
    assert len(local.calls) == 1

    hosted.calls.clear()
    local.calls.clear()
    for acct in ("@gus:example.org", "@sam:example.org"):
        _run_gateway_turns(
            tmp_path / acct.strip("@:").replace(":", "_"),
            [{"text": "roll a die"}],
            skills=_dice_registry(),
            decision_client=hosted,
            local_decision_client=local,
            decisions_cfg={"router": "gemini-decision-2", "local": local_ep, "routes": []},
            account=acct,
        )
    assert hosted.calls == []
    assert len(local.calls) == 2

    # When only hosted is configured (no local backend), private/guest/child turns never call hosted.
    hosted_only = FakeDecisionClient(scores={"dice": 0.99, "none": 0.01})
    _run_gateway_turns(
        tmp_path / "hosted_only",
        [{"text": "roll a die", "privacy_hint": "private"}],
        skills=_dice_registry(),
        decision_client=hosted_only,
        decisions_cfg={"router": "gemini-decision-2", "routes": []},
        account="@alice:example.org",
    )
    assert hosted_only.calls == []


def test_decisions_local_url_refuses_userinfo_and_brain_logs_host_port_only(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from dataclasses import replace

    from household.config import DecisionsConfig, LLMEndpoint

    base_raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
    }
    for bad_url in (
        "http://u:SECRETPW@127.0.0.1:8001",
        "http://token@127.0.0.1:8001",
        "http://@127.0.0.1:8001",
    ):
        with pytest.raises(ValueError, match="decisions\\.local\\.url") as exc_info:
            parse_config({**base_raw, "decisions": {"local": {"url": bad_url, "model": "q"}}})
        assert "SECRETPW" not in str(exc_info.value)

    # Even if HouseholdConfig is constructed directly with a userinfo URL, startup logs only host and port.
    cfg = parse_config(base_raw)
    cfg = replace(cfg, decisions=DecisionsConfig(local=LLMEndpoint(url="http://u:SECRETPW@127.0.0.1:8001/v1", model="q")))
    caplog.clear()
    with caplog.at_level("INFO"):
        build_household_config(cfg)
    assert "SECRETPW" not in caplog.text and "u:" not in caplog.text
    assert any("decision router: local q at 127.0.0.1:8001" in r.getMessage() for r in caplog.records)



@pytest.mark.parametrize("answered", [False, True])
def test_a_speculative_route_counts_only_when_the_turn_is_answered(answered: bool) -> None:
    from household.brain import _TurnLog
    from household.llm import CancelHandle
    from household.skill_router import PendingRoute

    class Down(FakeDecisionClient):
        def choose(self, *args: Any, **kwargs: Any) -> Any:
            raise TimeoutError("down")

    router = SkillRouter(Down(scores={}), backoff_after=2)
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    for _ in range(3):
        pending = PendingRoute(router, "roll the die", list(_dice_registry().all()), decision=dec,
                               parent_cancel=CancelHandle(), remaining_s=None, turn_started=0.0)
        if answered:
            assert pending.wait(cancel=CancelHandle(), turn_log=_TurnLog()) is None
        else:
            pending._done.wait(5.0)  # the call has already failed when the verdict comes back "ignore"
            pending.abort()
    assert router._in_backoff(stage="route") is answered


def test_open_question_of_a_private_turn_is_marked_private() -> None:
    from types import SimpleNamespace

    from household.brain import _TurnLog
    from household.llm import CancelHandle
    from household.skill_router import run_routed_skill
    from onmysayso_tools.form import Ask, Field, FieldType, Form, FormKey, FormStore, HandOn, OpenForm
    from onmysayso_tools.tools import ToolContext

    def _run_private_ask_false(call: Any) -> Any:
        if call.ctx.extra.get("model_follows"):
            return HandOn("defer")
        form = OpenForm(form_name="priv_q", values={"item": "secret"}, asked_field="confirm", private=False)
        return Ask(question="Sure?", form=form)

    def _run_private_ask_true(call: Any) -> Any:
        if call.ctx.extra.get("model_follows"):
            return HandOn("defer")
        form = OpenForm(form_name="priv_q", values={"item": "secret"}, asked_field="confirm", private=True)
        return Ask(question="Sure?", form=form)

    fld = Field(name="confirm", type=FieldType.BOOL, question="Sure?")
    for run_fn in (_run_private_ask_false, _run_private_ask_true):
        spec = Form(name="priv_q", fields=(fld,), run_turn=run_fn)
        skill = Skill(
            name="priv_q",
            description="Asks a follow-up question.",
            examples=("ask privately",),
            read_args=lambda _t: {},
            run=lambda _a, _c: SkillResult(SkillStatus.OK, value="ok"),
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            changes=False,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
            consider=None,
            kinds=("diary",),
            clashes_with=("priv_other",),
            may_be_private=True,
            form=spec,
        )
        other = Skill(
            name="priv_other",
            description="Second diary skill to form an offer group.",
            examples=("ask privately",),
            read_args=lambda _t: None,
            run=lambda _a, _c: SkillResult(SkillStatus.OK, value="other"),
            speak=lambda _r: "other",
            cap=Cap.LOCAL_ANSWER,
            changes=False,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
            consider=lambda _t, _c: None,
            kinds=("shelf",),
        )
        store = FormStore()
        key = FormKey(device="dev1", person="Alice")
        reg = SkillRegistry([skill, other])
        router = SkillRouter(None, local_client=FakeDecisionClient(scores={"priv_q": 0.99, "priv_other": 0.0, "group_0": 0.0, "none": 0.01}))
        dec = decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False)
        ctx = ToolContext(SimpleNamespace(skills=reg), None, "Alice", "s", False, False, "t", True, False)
        spoken = run_routed_skill(
            "ask privately",
            router=router,
            registry=reg,
            ctx=ctx,
            decision=dec,
            mcp=None,
            still_valid=lambda: True,
            cancel=CancelHandle(),
            on_tool=lambda _r: None,
            turn_log=_TurnLog(),
            form_store=store,
            form_key=key,
        )
        assert spoken == "Sure?"
        saved = store.peek(key)
        assert saved is not None and saved.private is True


def test_skill_with_unknown_tool_is_refused_at_the_gate() -> None:
    from types import SimpleNamespace

    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle

    seen: list[SkillResult] = []

    def _speak(res: SkillResult) -> str:
        seen.append(res)
        return "refused" if res.status is SkillStatus.FAILED else "ok"

    skill = Skill(
        name="bogus_tool_skill",
        description="Points to a tool that does not exist.",
        examples=("do bogus",),
        read_args=lambda _t: {},
        run=None,
        tool="no_such_tool_anywhere",
        speak=_speak,
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    router = SkillRouter(FakeDecisionClient(scores={"bogus_tool_skill": 0.99, "none": 0.01}))
    memory = SimpleNamespace(
        _session="s",
        profile=lambda _v: "",
        open_items=lambda _v: [],
        recent=lambda _v: [],
        search=lambda *_a: [],
    )
    assistant = SimpleNamespace(
        skills=registry,
        skill_router=router,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=None,
        home=None,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    fake_llm = FakeLLM()
    agent = HouseholdAgent(hosted=None, local=fake_llm, memory=memory, assistant=assistant, user="Alice", guest=False, local_is_private=True)  # type: ignore[arg-type]
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = list(agent.run_turn("do bogus", decision=dec, turn_id="u1", turn_log=turn_log, cancel=CancelHandle()))
    assert reply == ["refused"]
    assert len(seen) == 1 and seen[0].status is SkillStatus.FAILED and "unknown target tool" in seen[0].reason
    assert fake_llm.requests == []
    assert turn_log.must_hear is True


def test_choose_many_does_not_call_backend_while_in_backoff() -> None:
    from onmysayso_tools.form import ChoiceQuestion

    calls: list[int] = []

    class _CountingDown(FakeDecisionClient):
        def choose_many(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            raise TimeoutError("down")

    router = SkillRouter(_CountingDown(scores={}), backoff_after=1)
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    q = {"a": ChoiceQuestion(instructions="pick", options={"x": "opt x"}, none_description="none")}
    assert router.choose_many(q, {"text": "hi"}, decision=dec, stage="pick") is None
    assert len(calls) == 1
    assert router.choose_many(q, {"text": "hi"}, decision=dec, stage="pick") is None
    assert len(calls) == 1
