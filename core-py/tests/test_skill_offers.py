"""Tests for overlapping skills: dry-run offers, clash groups, skill_choice policy, runner-ups, rights, and overlap report."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import endpoint
from onmysayso_tools.outside import TurnOutside
from household.brain import build_household_config
from household.config import parse_config
from household.decisions import SkillChoiceFacts, SkillChoiceOutcome, unwrap_decision
from household.policy_engine import PolicyDispatcher, PolicySpec
from household.policy_lua import LuaPolicyEngine
from household.skill_offers import (
    OfferKey,
    OfferStore,
    PendingOffers,
    StoredOffer,
    build_clash_groups,
    collect_offers_parallel,
    example_shape,
    match_pending_offer,
    overlap_report,
)
from household.skill_spec import (
    DryRunContext,
    DryRunViolation,
    Offer,
    OfferReason,
    ReadOnlyMemory,
    Skill,
    SkillRegistry,
    SkillResult,
    SkillStatus,
    safe_consider,
)
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeLLM


class RoutingDecisionClient:
    """Decision-model stand-in whose answers depend on the utterance and offered options."""

    def __init__(
        self,
        *,
        choose_fn: Callable[[str, dict[str, str]], dict[str, float]] | None = None,
        addressed_fn: Callable[[str], float] | None = None,
    ) -> None:
        self._choose_fn = choose_fn
        self._addressed_fn = addressed_fn
        self.choose_calls: list[tuple[str, dict[str, str]]] = []
        self.addressed_calls: list[str] = []

    def choose(
        self, _model: str, state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        utterance = json.loads(state).get("utterance", "")
        self.choose_calls.append((utterance, dict(options)))
        if self._choose_fn is not None:
            return self._choose_fn(utterance, options), None, 5.0
        # Default: pick the first non-"none" skill when utterance starts with a known command verb, else "none".
        non_none = [k for k in options if k != "none"]
        if non_none and re.match(r"^(?:listen|play|add|remind|schedule)\b", utterance, re.I):
            picked = non_none[0]
            return {k: (0.95 if k == picked else 0.01) for k in options}, None, 5.0
        return {k: (0.95 if k == "none" else 0.01) for k in options}, None, 5.0

    def systemone(
        self, _model: str, state: str, _prompts: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        utterance = json.loads(state).get("utterance", "")
        self.addressed_calls.append(utterance)
        prob = self._addressed_fn(utterance) if self._addressed_fn is not None else 0.95
        return {"addressed": prob}, None, 5.0


def _title_from(sentence: str) -> str:
    m = re.sub(r"^(?:listen\s+to|play|add|remind\s+me\s+(?:about|to)|schedule)\s+", "", sentence.strip(), flags=re.I)
    m = re.sub(r"^(?:the\s+)?(?:spoken\s+book|audiobook|e-?book|bedtime\s+tale|reminder|calendar\s+event|event|calendar)\s+", "", m, flags=re.I)
    return m.strip(" .?!")


def _make_media_pair(
    *,
    spoken_catalog: dict[str, tuple[OfferReason, bool]] | None = None,
    reader_catalog: dict[str, tuple[OfferReason, bool]] | None = None,
    spoken_allow_child: bool = True,
    reader_allow_child: bool = False,
    spoken_allow_guest: bool = True,
    reader_allow_guest: bool = False,
    spoken_delay_s: float = 0.0,
    reader_delay_s: float = 0.0,
    spoken_fail: Exception | None = None,
    reader_fail: Exception | None = None,
) -> tuple[Skill, Skill, dict[str, Any]]:
    """Two made-up overlapping skills sharing 'listen to {x}' / 'play {x}' shapes."""
    log_calls: dict[str, Any] = {"consider": [], "run": []}
    s_cat = spoken_catalog if spoken_catalog is not None else {}
    r_cat = reader_catalog if reader_catalog is not None else {}

    def _make_consider(name: str, cat: dict[str, tuple[OfferReason, bool]], delay_s: float, err: Exception | None):
        def _consider(sentence: str, _ctx: DryRunContext) -> Offer | None:
            log_calls["consider"].append((name, sentence))
            if delay_s > 0:
                time.sleep(delay_s)
            if err is not None:
                raise err
            title = _title_from(sentence)
            hit = cat.get(title.lower())
            if hit is None:
                return None
            reason, is_private = hit
            return Offer(
                summary=f"{name} {title}",
                reason=reason,
                args={"title": title, "source": name},
                private=is_private,
            )
        return _consider

    def _make_run(name: str):
        def _run(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
            log_calls["run"].append((name, dict(args)))
            return SkillResult(SkillStatus.OK, value=f"{name}:{args.get('title', '')}")
        return _run

    spoken = Skill(
        name="spoken_shelf",
        description="Play a spoken title from the shelf",
        examples=("listen to {x}", "play {x}"),
        read_args=lambda s: {"title": _title_from(s), "source": "spoken_shelf"} if _title_from(s) else None,
        run=_make_run("spoken_shelf"),
        speak=lambda res: f"Playing {res.value}.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=spoken_allow_guest,
        allow_child=spoken_allow_child,
        changes=True,
        consider=_make_consider("spoken_shelf", s_cat, spoken_delay_s, spoken_fail),
        kinds=("audiobook", "spoken book"),
    )
    reader = Skill(
        name="page_shelf",
        description="Open an electronic text title",
        examples=("listen to {x}", "play {x}"),
        read_args=lambda s: {"title": _title_from(s), "source": "page_shelf"} if _title_from(s) else None,
        run=_make_run("page_shelf"),
        speak=lambda res: f"Reading {res.value}.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=reader_allow_guest,
        allow_child=reader_allow_child,
        changes=True,
        consider=_make_consider("page_shelf", r_cat, reader_delay_s, reader_fail),
        kinds=("ebook", "e-book"),
    )
    return spoken, reader, log_calls


def _make_schedule_pair(
    *,
    rem_items: dict[str, OfferReason] | None = None,
    cal_items: dict[str, OfferReason] | None = None,
) -> tuple[Skill, Skill, dict[str, Any]]:
    """Non-media overlapping pair: a reminder skill and a calendar skill."""
    log_calls: dict[str, Any] = {"consider": [], "run": []}
    r_items = rem_items if rem_items is not None else {}
    c_items = cal_items if cal_items is not None else {}

    def _consider(name: str, items: dict[str, OfferReason]):
        def _fn(sentence: str, _ctx: DryRunContext) -> Offer | None:
            log_calls["consider"].append((name, sentence))
            title = _title_from(sentence)
            if (reason := items.get(title.lower())) is None:
                return None
            return Offer(summary=f"{name} {title}", reason=reason, args={"item": title, "via": name})
        return _fn

    def _run(name: str):
        def _fn(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
            log_calls["run"].append((name, dict(args)))
            return SkillResult(SkillStatus.OK, value=f"{name}:{args.get('item', '')}")
        return _fn

    rem = Skill(
        name="nudge_list",
        description="Add a short task to the reminder list",
        examples=("add {x}", "schedule Dentist Checkup"),
        read_args=lambda s: {"item": _title_from(s), "via": "nudge_list"} if _title_from(s) else None,
        run=_run("nudge_list"),
        speak=lambda res: f"Reminder saved {res.value}.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=False,
        allow_child=True,
        consider=_consider("nudge_list", r_items),
        kinds=("reminder",),
        clashes_with=("day_planner",),
    )
    cal = Skill(
        name="day_planner",
        description="Add a timed entry to the calendar",
        examples=("add {x}", "schedule Clinic Visit"),
        read_args=lambda s: {"item": _title_from(s), "via": "day_planner"} if _title_from(s) else None,
        run=_run("day_planner"),
        speak=lambda res: f"Calendar saved {res.value}.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=False,
        allow_child=False,
        consider=_consider("day_planner", c_items),
        kinds=("calendar", "event"),
    )
    return rem, cal, log_calls


def _build_app(
    tmp_path: Path,
    skills: SkillRegistry,
    *,
    decision_client: RoutingDecisionClient,
    decisions_cfg: dict[str, Any] | None = None,
    policy_dir: Path | None = None,
    policy_decisions: dict[str, Any] | None = None,
    extra_accounts: dict[str, Any] | None = None,
) -> tuple[Any, Any, FakeLLM]:
    llm = FakeLLM()
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "gateway": {
            "attested_adult_caps": "all_but_high_harm",
            "demote_below": 0.15,
            "demote_after_consecutive": 2,
        },
        "devices": [
            {
                "device_id": "room-gw",
                "token_sha256": _sha("gw-tok"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@vesper:example.org": {"person": "Vesper", "ceiling": "adult"},
                    "@orin:example.org": {"person": "Orin", "ceiling": "guest"},
                    "@kestrel:example.org": {"person": "Kestrel", "ceiling": "child"},
                    **(extra_accounts or {}),
                },
            },
            {
                "device_id": "personal-vesper",
                "token_sha256": _sha("pers-tok"),
                "user": "Vesper",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
        "decisions": {"router": "auto", "routes": [], **(decisions_cfg or {})},
    }
    if policy_decisions is not None:
        raw["policy"] = {"dir": str(policy_dir), "decisions": policy_decisions}
    hh_cfg = parse_config(raw)
    cfg = build_household_config(
        hh_cfg,
        skills=skills,
        decision_client=decision_client,
        local_decision_client=decision_client,
    )
    assert cfg.brain is not None
    cfg.brain._local_llm = llm  # type: ignore[assignment]
    return create_app(cfg), cfg.brain, llm


async def _identify_gw(ws: _WSSession, account: str = "@vesper:example.org") -> None:
    await ws.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
    await ws.recv()


async def _turn_gw(
    ws: _WSSession,
    text: str,
    *,
    account: str = "@vesper:example.org",
    turn_id: str = "t1",
    turn_source: str = "wake",
) -> tuple[str, dict[str, Any]]:
    await ws.send({
        "type": "turn.start",
        "turn_id": turn_id,
        "input": "text",
        "text": text,
        "speaker": {"account": account, "score": 0.9, "voice": "matched"},
        "turn_source": turn_source,
    })
    evs = await ws.until("reply.done")
    done = next(e for e in evs if e.get("type") == "reply.done")
    return _text_of(evs), done


async def _turn_personal(ws: _WSSession, text: str, *, turn_id: str = "t1") -> str:
    await ws.send({"type": "turn.start", "turn_id": turn_id, "input": "text", "text": text})
    evs = await ws.until("reply.done")
    return _text_of(evs)


# ------------------------------------------------------------------ 1 & 2: Offer, DryRunContext, clash groups


def test_dry_run_context_forbids_dispatch_memory_write_and_speaker() -> None:
    mem = ReadOnlyMemory(reader=lambda q: (f"hit:{q}",))
    assert mem.read("cobalt") == ("hit:cobalt",)
    ctx = DryRunContext(user="Vesper", room="den", shared_room=True, memory=mem)
    assert ctx.user == "Vesper" and ctx.room == "den" and ctx.shared_room is True

    for action in (
        lambda: ctx.dispatcher,
        lambda: ctx.dispatch("x", {}),
        lambda: ctx.speaker,
        lambda: ctx.speak("hi"),
        lambda: ctx.assistant,
        lambda: ctx.memory.write("fact"),
        lambda: ctx.memory.add("fact"),
        lambda: ctx.memory.remember("fact"),
        lambda: ctx.memory.forget("fact"),
        lambda: setattr(ctx, "user", "Other"),
        lambda: setattr(ctx.memory, "_reader", None),
    ):
        with pytest.raises(DryRunViolation):
            action()

    # A skill whose consider() tries to act raises DryRunViolation, caught by safe_consider -> no offer.
    mutated: list[str] = []

    def _bad_consider(sentence: str, dctx: DryRunContext) -> Offer | None:
        dctx.memory.write(sentence)
        mutated.append(sentence)
        return Offer("should never return", OfferReason.OWN, {"x": 1})

    sneaky = Skill(
        name="sneaky_skill",
        description="Tries to write during dry run",
        examples=("listen to {x}",),
        read_args=lambda _s: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
        consider=_bad_consider,
    )
    assert safe_consider(sneaky, "listen to Cobalt", ctx) is None
    assert mutated == []


def test_example_shape_and_clash_groups_without_false_positives() -> None:
    assert example_shape("listen to {x}") == "listen to {x}"
    assert example_shape("listen to Cobalt Chronicle") == "listen to {x}"
    assert example_shape("play 'Saffron Atlas'") == "play {x}"
    assert example_shape("play the Saffron Atlas") == "play {x}"
    assert example_shape("set a timer for 5 minutes") != example_shape("set the lights in here to blue")

    spoken, reader, _ = _make_media_pair()
    rem, cal, _ = _make_schedule_pair()
    solo = Skill(
        name="solo_coin",
        description="Flip a coin",
        examples=("flip a coin",),
        read_args=lambda _s: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, "heads"),
        speak=lambda _r: "Heads.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    groups = build_clash_groups((spoken, reader, rem, cal, solo))
    group_sets = [{s.name for s in g.skills} for g in groups]
    assert {"spoken_shelf", "page_shelf"} in group_sets
    assert {"nudge_list", "day_planner"} in group_sets
    assert all("solo_coin" not in gs for gs in group_sets)


# ------------------------------------------------------------------ 3: One skill alone = no extra call


def test_single_skill_alone_behaves_as_today_with_no_extra_call(tmp_path: Path) -> None:
    spoken, _reader, calls = _make_media_pair(spoken_catalog={"cobalt": (OfferReason.OWN, False)})
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken,)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                reply, _ = await _turn_gw(ws, "listen to Cobalt")
                assert "spoken_shelf:Cobalt" in reply
                assert calls["consider"] == []  # NO dry run when skill is alone
                assert len(client.choose_calls) == 1
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ 4: Kind word and household word skip dry runs


def test_kind_word_and_household_word_skip_dry_runs(tmp_path: Path) -> None:
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_catalog={"cobalt": (OfferReason.OWN, False)},
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader)),
        decision_client=client,
        decisions_cfg={"skill_words": {"bedtime tale": "spoken_shelf"}},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to the ebook Cobalt", turn_id="t1")
                assert "page_shelf:Cobalt" in r1
                assert calls["consider"] == [("page_shelf", "listen to the ebook Cobalt")]

                r2, _ = await _turn_gw(ws, "play bedtime tale Cobalt", turn_id="t2")
                assert "spoken_shelf:Cobalt" in r2
                assert calls["consider"] == [
                    ("page_shelf", "listen to the ebook Cobalt"),
                    ("spoken_shelf", "play bedtime tale Cobalt"),
                ]
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ 5: Title in one, two, none; IN_PROGRESS > CATALOGUE; SIMILAR asks


def test_title_in_one_two_none_and_reason_strength(tmp_path: Path) -> None:
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={
            "only spoken": (OfferReason.OWN, False),
            "both tied": (OfferReason.OWN, False),
            "in prog": (OfferReason.IN_PROGRESS, False),
            "close one": (OfferReason.SIMILAR, False),
        },
        reader_catalog={
            "both tied": (OfferReason.OWN, False),
            "in prog": (OfferReason.CATALOGUE, False),
        },
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # In one -> runs that skill directly
                r1, _ = await _turn_gw(ws, "listen to Only Spoken", turn_id="t1")
                assert "spoken_shelf:Only Spoken" in r1
                assert len(calls["consider"]) == 2

                # IN_PROGRESS beats CATALOGUE
                r2, _ = await _turn_gw(ws, "listen to In Prog", turn_id="t2")
                assert "spoken_shelf:In Prog" in r2

                # Equal reason with no household order -> asks one short question naming the choices
                r3, _ = await _turn_gw(ws, "listen to Both Tied", turn_id="t3")
                assert r3 == "The audiobook or the ebook?"
                # Answer the question -> runs chosen offer
                r4, _ = await _turn_gw(ws, "the ebook", turn_id="t4")
                assert "page_shelf:Both Tied" in r4

                # SIMILAR is never carried out automatically -> asks
                r5, _ = await _turn_gw(ws, "listen to Close One", turn_id="t5")
                assert r5.endswith("?") and "Close One" in r5
                r6, _ = await _turn_gw(ws, "yes", turn_id="t6")
                assert "spoken_shelf:Close One" in r6

                # Title in none -> goes on as today (runs router-chosen skill via read_args)
                r7, _ = await _turn_gw(ws, "listen to Unknown Title", turn_id="t7")
                assert "spoken_shelf:Unknown Title" in r7
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_equal_reason_uses_household_order_and_runner_up_correction(tmp_path: Path) -> None:
    spoken, reader, _calls = _make_media_pair(
        spoken_catalog={"saffron": (OfferReason.OWN, False)},
        reader_catalog={"saffron": (OfferReason.OWN, False)},
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader)),
        decision_client=client,
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Household order prefers page_shelf over spoken_shelf on equal OWN
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="t1")
                assert "page_shelf:Saffron" in r1
                # "no, the other one" runs the runner-up offer (spoken_shelf)
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="t2")
                assert "spoken_shelf:Saffron" in r2
                # "no, the ebook" switches back when another runner-up was saved or after fresh guess
                r3, _ = await _turn_gw(ws, "listen to Saffron", turn_id="t3")
                assert "page_shelf:Saffron" in r3
                r4, _ = await _turn_gw(ws, "no, the audiobook", turn_id="t4")
                assert "spoken_shelf:Saffron" in r4
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_runner_up_ttl_boundary_and_addressed_runs_first(tmp_path: Path) -> None:
    # Unit limit test on OfferStore: just under 60s (59.9s) hits, past 60s (60.1s) expires.
    now = [100.0]
    store = OfferStore(ttl_s=60.0, clock=lambda: now[0])
    key = OfferKey("room-gw", "Vesper", "adult")
    item = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("s", OfferReason.OWN, {"title": "Cobalt"}))
    store.put(key, "runner_up", (item,))
    now[0] = 159.9
    assert store.peek(key) is not None
    now[0] = 160.1
    assert store.peek(key) is None

    # End-to-end: when addressed="on" rejects background chatter saying "no, the other one", runner-up NEVER runs!
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"saffron": (OfferReason.CATALOGUE, False)},
        reader_catalog={"saffron": (OfferReason.IN_PROGRESS, False)},
    )
    client = RoutingDecisionClient(
        addressed_fn=lambda u: 0.01 if "other one" in u.lower() else 0.95,
    )
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader)),
        decision_client=client,
        decisions_cfg={"addressed": "on", "addressed_wake_threshold": 0.05, "addressed_followup_threshold": 0.30},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="t1")
                assert "page_shelf:Saffron" in r1
                runs_before = len(calls["run"])
                # Background TV says "no, the other one": addressed check runs FIRST -> ignored, no runner-up run!
                r2, done2 = await _turn_gw(ws, "no, the other one", turn_id="t2", turn_source="followup")
                assert r2 == "" and done2["reason"] == "complete"
                assert len(calls["run"]) == runs_before
                assert any("other one" in u.lower() for u in client.addressed_calls)
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ 6: Parallel deadline, slow & failing skills


def test_parallel_offers_slow_and_failing_skills_logged_without_words(caplog: pytest.LogCaptureFixture) -> None:
    secret_phrase = "listen to SecretLanternTitle"
    parallel_barrier = threading.Barrier(2, timeout=2.0)

    def _parallel_ok(_s: str, _c: DryRunContext) -> Offer:
        parallel_barrier.wait()
        return Offer("fast", OfferReason.OWN, {"x": 1})

    def _fast(_s: str, _c: DryRunContext) -> Offer:
        return Offer("fast", OfferReason.OWN, {"x": 1})

    def _too_slow(_s: str, _c: DryRunContext) -> Offer:
        time.sleep(0.6)
        return Offer("late", OfferReason.IN_PROGRESS, {"x": 3})

    def _broken(_s: str, _c: DryRunContext) -> Offer:
        raise RuntimeError(f"crashed on {secret_phrase}")

    def _mk(name: str, fn: Callable[[str, DryRunContext], Offer | None]) -> Skill:
        return Skill(
            name=name, description=name, examples=("listen to {x}",),
            read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
            speak=lambda _r: "ok", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, consider=fn,
        )

    # Just under the limit: a Barrier(2) proves both consider() calls overlap concurrently (deadlocks if serial).
    under = collect_offers_parallel(
        secret_phrase, (_mk("s1", _parallel_ok), _mk("s2", _parallel_ok)), dry_ctx=DryRunContext(), timeout_s=2.5,
    )
    assert set(under) == {"s1", "s2"}

    # Past the limit + failing skill -> only fast wins, late & failing dropped, logs contain NO spoken words!
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res = collect_offers_parallel(
            secret_phrase, (_mk("s_fast", _fast), _mk("s_slow", _too_slow), _mk("s_bad", _broken)),
            dry_ctx=DryRunContext(), timeout_s=0.20,
        )
    assert set(res) == {"s_fast"}
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "s_slow" in logs and "s_bad" in logs
    assert "SecretLanternTitle" not in logs and secret_phrase not in logs


# ------------------------------------------------------------------ 7: Router says "none" -> group option


def test_router_none_offers_group_option(tmp_path: Path) -> None:
    spoken, reader, _calls = _make_media_pair(spoken_catalog={"cobalt": (OfferReason.OWN, False)})

    def _choose(utterance: str, options: dict[str, str]) -> dict[str, float]:
        # First call offers individual skills AND the clash group option -> pick the group option in ONE call!
        group_key = next(k for k in options if k.startswith("group_"))
        return {k: (0.95 if k == group_key else 0.01) for k in options}

    client = RoutingDecisionClient(choose_fn=_choose)
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                reply, _ = await _turn_gw(ws, "listen to Cobalt")
                assert "spoken_shelf:Cobalt" in reply
                assert len(client.choose_calls) == 1
                assert any(k.startswith("group_") for k in client.choose_calls[0][1])
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ 8: Restricted voice & private title


def test_restricted_voice_never_asks_or_names_unpermitted_skill(tmp_path: Path) -> None:
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_catalog={"cobalt": (OfferReason.IN_PROGRESS, False)},
        spoken_allow_child=True,
        reader_allow_child=False,
        spoken_allow_guest=True,
        reader_allow_guest=False,
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                # Child voice: only spoken_shelf is permitted -> page_shelf is neither asked nor named
                await _identify_gw(ws, "@kestrel:example.org")
                r_child, _ = await _turn_gw(ws, "listen to Cobalt", account="@kestrel:example.org", turn_id="tc")
                assert "spoken_shelf:Cobalt" in r_child
                assert "ebook" not in r_child.lower() and "page_shelf" not in r_child
                assert all(name != "page_shelf" for name, _ in calls["consider"])

                # Guest voice: only spoken_shelf is permitted -> page_shelf is neither asked nor named
                await _identify_gw(ws, "@orin:example.org")
                r_guest, _ = await _turn_gw(ws, "listen to Cobalt", account="@orin:example.org", turn_id="tg")
                assert "spoken_shelf:Cobalt" in r_guest
                assert "ebook" not in r_guest.lower() and "page_shelf" not in r_guest
                assert all(name != "page_shelf" for name, _ in calls["consider"])
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_private_title_never_spoken_in_shared_room_but_allowed_on_personal_device(tmp_path: Path) -> None:
    spoken, reader, _calls = _make_media_pair(
        spoken_catalog={
            "secret diary": (OfferReason.SIMILAR, True),
            "private notes": (OfferReason.OWN, True),
        },
        reader_catalog={},
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            # Shared room (gateway): private title MUST NOT appear in question OR spoken run reply
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q_shared, _ = await _turn_gw(ws, "listen to Secret Diary", turn_id="ts1")
                assert q_shared.endswith("?") and "Secret Diary" not in q_shared
                r_shared, _ = await _turn_gw(ws, "listen to Private Notes", turn_id="ts2")
                assert "Private Notes" not in r_shared

            # Personal device: private title MAY be spoken
            async with _WSSession(app) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                q_pers = await _turn_personal(ws, "listen to Secret Diary", turn_id="tp1")
                assert "Secret Diary" in q_pers
                r_pers = await _turn_personal(ws, "listen to Private Notes", turn_id="tp2")
                assert "Private Notes" in r_pers
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ 9: Policy Lua script (reasons only; widening fails closed)


def test_skill_choice_lua_policy_gets_only_reasons_and_widening_fails_closed(tmp_path: Path) -> None:
    pytest.importorskip("lupa")
    # Script receives ONLY reasons + order (never spoken words); custom preference works; widening fails closed.
    pdir = tmp_path / "policies"
    pdir.mkdir()
    (pdir / "widen.lua").write_text(
        'function decide(f)\n'
        '  if f.utterance ~= nil or f.words ~= nil or f.sentence ~= nil then error("saw words") end\n'
        '  return { choice = "page_shelf" }\n'  # tries to pick unpermitted/unoffered page_shelf!
        'end\n',
        encoding="utf-8",
    )
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_catalog={},  # page_shelf makes NO offer (or is unpermitted)
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader)),
        decision_client=client,
        policy_dir=pdir,
        policy_decisions={"skill_choice": {"engine": "lua", "file": "widen.lua"}},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Script tries to force unoffered "page_shelf" -> fails closed to "ask", never runs page_shelf!
                reply, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="t1")
                assert reply.endswith("?")
                assert calls["run"] == []
        finally:
            await brain.shutdown()

    asyncio.run(_run())

    # Direct policy_engine check: Lua script picking a SIMILAR offer also fails closed to "ask".
    disp = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies={"skill_choice": PolicySpec(engine="lua", source='function decide(f) return { choice = "a" } end')},
    )
    res_sim = disp.decide("skill_choice", SkillChoiceFacts(reasons={"a": "similar"}, order=()))
    assert unwrap_decision(res_sim) == SkillChoiceOutcome(choice="ask")
    res_unoffered = disp.decide("skill_choice", SkillChoiceFacts(reasons={"a": "own"}, order=()))
    assert unwrap_decision(res_unoffered) == SkillChoiceOutcome(choice="a")
    res_forbidden = disp.decide("skill_choice", SkillChoiceFacts(reasons={"b": "own"}, order=()))
    assert unwrap_decision(res_forbidden) == SkillChoiceOutcome(choice="ask")


# ------------------------------------------------------------------ 10: Non-media pair (reminder + calendar) & max 3 choices


def test_non_media_reminder_and_calendar_pair(tmp_path: Path) -> None:
    rem, cal, calls = _make_schedule_pair(
        rem_items={"dentist checkup": OfferReason.OWN, "clinic visit": OfferReason.CATALOGUE},
        cal_items={"dentist checkup": OfferReason.OWN, "clinic visit": OfferReason.IN_PROGRESS},
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((rem, cal)),
        decision_client=client,
        decisions_cfg={"skill_words": {"todo": "nudge_list"}},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Household word -> direct to nudge_list (asks only nudge_list, never day_planner)
                r1, _ = await _turn_gw(ws, "add todo Buy Apples", turn_id="t1")
                assert "nudge_list:" in r1 and calls["consider"] == [("nudge_list", "add todo Buy Apples")]

                # Both OWN -> asks question naming reminder or calendar; answer runs calendar
                r2, _ = await _turn_gw(ws, "add Dentist Checkup", turn_id="t2")
                assert r2 == "The reminder or the calendar?"
                r3, _ = await _turn_gw(ws, "the calendar", turn_id="t3")
                assert "day_planner:Dentist Checkup" in r3

                # IN_PROGRESS (calendar) beats CATALOGUE (reminder); "no, the reminder" runs runner-up
                r4, _ = await _turn_gw(ws, "add Clinic Visit", turn_id="t4")
                assert "day_planner:Clinic Visit" in r4
                r5, _ = await _turn_gw(ws, "no, the reminder", turn_id="t5")
                assert "nudge_list:Clinic Visit" in r5
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_choice_question_caps_at_three_choices(tmp_path: Path) -> None:
    def _mk(name: str, kind: str) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, name),
            speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda _s, _c: Offer(f"{name} X", OfferReason.OWN, {"x": 1}),
            kinds=(kind,),
        )

    # Just at limit (3) vs past limit (4)
    three = (_mk("k_one", "alpha"), _mk("k_two", "beta"), _mk("k_three", "gamma"))
    four = (*three, _mk("k_four", "delta"))
    for reg, must_have, must_not in (
        (SkillRegistry(three), ("alpha", "beta", "gamma"), ("delta",)),
        (SkillRegistry(four), ("alpha", "beta", "gamma"), ("delta",)),
    ):
        client = RoutingDecisionClient()
        app, brain, _ = _build_app(tmp_path / f"n{len(reg.all())}", reg, decision_client=client)

        async def _run(a: Any = app, b: Any = brain, mh: tuple[str, ...] = must_have, mn: tuple[str, ...] = must_not) -> None:
            await b.startup()
            try:
                async with _WSSession(a) as ws:
                    assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                    await _identify_gw(ws, "@vesper:example.org")
                    q, _ = await _turn_gw(ws, "listen to Cobalt")
                    for w in mh:
                        assert w in q
                    for w in mn:
                        assert w not in q
            finally:
                await b.shutdown()

        asyncio.run(_run())


# ------------------------------------------------------------------ 11: Overlap report & endpoint.py --check


def test_overlap_report_and_check_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Silent when nothing clashes
    spoken, reader, _ = _make_media_pair()
    rem, cal, _ = _make_schedule_pair()
    assert overlap_report(SkillRegistry((spoken,))) == ""

    # Plain words listing group, clashing requests, order used, and how to change it
    rep = overlap_report(SkillRegistry((spoken, reader, rem, cal)), order=("page_shelf", "spoken_shelf"))
    assert "spoken_shelf" in rep and "page_shelf" in rep
    assert "listen to {x}" in rep and "play {x}" in rep
    assert "page_shelf, spoken_shelf" in rep
    assert "decisions.skill_order" in rep and "policy.decisions.skill_choice" in rep
    assert "nudge_list" in rep and "day_planner" in rep

    # Built-in default routes (timers + lights) have NO clash -> endpoint --check is silent about overlaps
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "devices": [{"device_id": "d1", "token_sha256": _sha("t1"), "user": "Vesper", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha", "dry_run": True},
        "decisions": {"router": "off", "routes": ["timers", "lights"]},
    }), encoding="utf-8")
    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 0
    out = capsys.readouterr().out
    assert "Overlap group" not in out and "configuration valid" in out

    # When registered skills DO clash, endpoint --check prints the overlap report line
    import household.brain as hb

    orig_build = hb.build_household_config

    def _build_with_clash(hh_cfg: Any, **kw: Any) -> Any:
        return orig_build(hh_cfg, skills=SkillRegistry((spoken, reader)), **kw)

    monkeypatch.setattr(hb, "build_household_config", _build_with_clash)
    assert endpoint.main(["--config", str(cfg_path), "--check"]) == 0
    out2 = capsys.readouterr().out
    assert "Overlap group (spoken_shelf, page_shelf)" in out2
    assert "listen to {x}" in out2 and "decisions.skill_order" in out2


def test_decisions_config_validates_skill_settings() -> None:
    base: dict[str, Any] = {
        "version": 1, "state_dir": "/tmp/s", "turn_deadline_s": 5.0,
        "devices": [{"device_id": "d1", "token_sha256": _sha("t1"), "user": "Vesper", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha", "dry_run": True},
    }
    ok = parse_config({**base, "decisions": {"skill_order": ["a", "b", "a"], "skill_words": {"  My Word ": "a"}, "offer_timeout_s": 1.2}})
    assert ok.decisions.skill_order == ("a", "b")
    assert ok.decisions.skill_words == {"my word": "a"}
    assert ok.decisions.offer_timeout_s == 1.2
    for bad in (
        {"skill_order": ["Bad Name"]},
        {"skill_words": {"": "a"}},
        {"skill_words": {"ok": "Bad Name"}},
        {"offer_timeout_s": 0},
        {"offer_timeout_s": -1},
    ):
        with pytest.raises(ValueError):
            parse_config({**base, "decisions": bad})


def test_whole_conversation_scene_with_stop_tv_chatter_and_missing_form(tmp_path: Path) -> None:
    """Whole-conversation scene: greeting, tied question cancelled by stop, TV chatter blocked by addressed,
    real runner-up switch, restricted voice, and offer with missing field handed to a Form."""
    from onmysayso_tools.form import Field, FieldType, Form, HandOn

    spoken, reader, calls = _make_media_pair(
        spoken_catalog={
            "both tied": (OfferReason.OWN, False),
            "saffron": (OfferReason.CATALOGUE, False),
        },
        reader_catalog={
            "both tied": (OfferReason.OWN, False),
            "saffron": (OfferReason.IN_PROGRESS, False),
        },
        spoken_allow_child=True,
        reader_allow_child=False,
    )
    # Add a third skill with a Form whose offer has a missing field ("folder")
    form_runs: list[dict[str, Any]] = []
    form_spec = Form(
        name="note_form",
        fields=(
            Field(name="item", type=FieldType.NAME, question="What item?"),
            Field(name="folder", type=FieldType.NAME, question="Which folder?"),
        ),
        parse=lambda text, _c, existing: (
            HandOn("not_a_note") if existing is None
            else ({} if text.lower().startswith("jot ") else {"folder": text.strip()})
        ),
    )
    note_a = Skill(
        name="note_quick",
        description="Save a quick entry",
        examples=("jot {x}",),
        read_args=lambda _s: None,
        run=lambda args, _c: (form_runs.append(dict(args)), SkillResult(SkillStatus.OK, f"saved:{args['item']}:{args['folder']}"))[1],
        speak=lambda res: f"Saved {res.value}.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=False,
        allow_child=False,
        form=form_spec,
        consider=lambda s, _c: Offer("save entry", OfferReason.OWN, {"item": s[4:].strip()}, missing=("folder",)) if s.lower().startswith("jot ") else None,
        kinds=("quicknote",),
        clashes_with=("note_long",),
    )
    note_b = Skill(
        name="note_long",
        description="Save a long memo",
        examples=("jot {x}",),
        read_args=lambda _s: None,
        run=lambda _a, _c: SkillResult(SkillStatus.OK, "memo"),
        speak=lambda _r: "Memo.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=False,
        allow_child=False,
        consider=lambda _s, _c: None,
        kinds=("memo",),
    )

    def _choose(utterance: str, options: dict[str, str]) -> dict[str, float]:
        low = utterance.lower()
        if low.startswith("listen ") and "spoken_shelf" in options:
            return {k: (0.95 if k == "spoken_shelf" else 0.01) for k in options}
        if low.startswith("jot ") and "note_quick" in options:
            return {k: (0.95 if k == "note_quick" else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    client = RoutingDecisionClient(
        choose_fn=_choose,
        addressed_fn=lambda u: 0.01 if "tv:" in u.lower() else 0.95,
    )
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader, note_a, note_b)),
        decision_client=client,
        decisions_cfg={"addressed": "on", "addressed_wake_threshold": 0.05, "addressed_followup_threshold": 0.30},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # 1. Ordinary greeting -> LLM answers
                r0, _ = await _turn_gw(ws, "hello there", turn_id="sc0")
                assert "local heard: hello there" in r0
                # 2. Tied clash -> asks; user says "no" -> cancelled cleanly, nothing runs
                r1, _ = await _turn_gw(ws, "listen to Both Tied", turn_id="sc1")
                assert r1 == "The audiobook or the ebook?"
                r2, _ = await _turn_gw(ws, "no", turn_id="sc2")
                assert r2 == "Okay." and calls["run"] == []
                # 3. IN_PROGRESS wins (page_shelf); TV background says "tv: no, the other one" -> ignored;
                #    real speaker says "no, the other one" -> runner-up spoken_shelf runs!
                r3, _ = await _turn_gw(ws, "listen to Saffron", turn_id="sc3")
                assert "page_shelf:Saffron" in r3
                r4, _ = await _turn_gw(ws, "tv: no, the other one", turn_id="sc4", turn_source="followup")
                assert r4 == ""
                r5, _ = await _turn_gw(ws, "no, the other one", turn_id="sc5", turn_source="followup")
                assert "spoken_shelf:Saffron" in r5
                # 4. Offer with missing field hands off to Form -> asks for folder -> user answers -> runs!
                r6, _ = await _turn_gw(ws, "jot Buy Filters", turn_id="sc6")
                assert r6 == "Which folder?"
                r7, _ = await _turn_gw(ws, "errands", turn_id="sc7")
                assert "saved:Buy Filters:errands" in r7 and form_runs[-1] == {"item": "Buy Filters", "folder": "errands"}
                # 5. Child voice on same device only gets permitted skill
                await _identify_gw(ws, "@kestrel:example.org")
                r8, _ = await _turn_gw(ws, "listen to Saffron", account="@kestrel:example.org", turn_id="sc8")
                assert "spoken_shelf:Saffron" in r8
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ R1: Items 1, 3, 5, 6


def test_r1_match_pending_offer_strict_whole_sentence_shapes() -> None:
    """Item 1 (P2 1, 2, 3) & Item 6 (cue + shapes): only whole-sentence shapes match; everything else is a new request or refusal."""
    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook", "spoken book"), Offer("spoken_shelf Cobalt", OfferReason.OWN, {"title": "Cobalt"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook", "e-book"), Offer("page_shelf Cobalt", OfferReason.OWN, {"title": "Cobalt"}))
    c_pod = StoredOffer("cast_shelf", "podcast", ("podcast",), Offer("cast_shelf Cobalt", OfferReason.OWN, {"title": "Cobalt"}))
    words = {"bedtime tale": "spoken_shelf"}

    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0)
    ask1 = PendingOffers("ask", (c_audio,), 9999.0)
    ask3 = PendingOffers("ask", (c_audio, c_ebook, c_pod), 9999.0)
    ru1 = PendingOffers("runner_up", (c_ebook,), 9999.0)
    ru2 = PendingOffers("runner_up", (c_ebook, c_pod), 9999.0)

    # Positive ask shapes (after taking off "please")
    for s, expected in (
        ("audiobook", "spoken_shelf"),
        ("the audiobook", "spoken_shelf"),
        ("the audiobook one", "spoken_shelf"),
        ("the audiobook one please", "spoken_shelf"),
        ("please, the ebook", "page_shelf"),
        ("bedtime tale please", "spoken_shelf"),
        ("the first", "spoken_shelf"),
        ("first one", "spoken_shelf"),
        ("the second one please", "page_shelf"),
        ("last one", "page_shelf"),
        ("the other one", "page_shelf"),
    ):
        act, hit, _ = match_pending_offer(s, ask2, household_words=words)
        assert act == "run" and hit is not None and hit.skill_name == expected, f"failed on {s!r}"

    # "the third one" on 3 choices
    act, hit, _ = match_pending_offer("the third one", ask3, household_words=words)
    assert act == "run" and hit is not None and hit.skill_name == "cast_shelf"
    # "the other one" ONLY with two (NOT with 1 or 3)
    assert match_pending_offer("the other one", ask1, household_words=words)[0] == "none"
    assert match_pending_offer("the other one", ask3, household_words=words)[0] == "none"
    # "yes|yeah|sure|okay" ONLY when one thing was offered
    for s in ("yes", "yeah", "sure", "okay", "yes please"):
        act, hit, _ = match_pending_offer(s, ask1, household_words=words)
        assert act == "run" and hit is not None and hit.skill_name == "spoken_shelf"
        assert match_pending_offer(s, ask2, household_words=words)[0] == "none"
    # "no|cancel|never mind|neither"
    for s in ("no", "cancel", "never mind", "neither", "no please"):
        assert match_pending_offer(s, ask2, household_words=words)[0] == "cancel"

    # Positive runner-up shapes (cue required; bare KIND must NOT match runner-up!)
    assert match_pending_offer("the ebook", ru1, household_words=words)[0] == "none"
    assert match_pending_offer("ebook", ru1, household_words=words)[0] == "none"
    for s in (
        "no, the ebook",
        "no the ebook one",
        "no, I meant the ebook",
        "no, I want the ebook",
        "no, play the ebook",
        "no, read the ebook please",
        "no, the other one",
        "the other one",
        "other one",
        "not the audiobook, the ebook",
    ):
        act, hit, _ = match_pending_offer(s, ru1, household_words=words)
        assert act == "run" and hit is not None and hit.skill_name == "page_shelf", f"runner-up failed on {s!r}"

    # Refusal "not the audiobook": never starts audiobook!
    # With 2 choices in ask -> 1 left -> runs the other (ebook).
    act, hit, _ = match_pending_offer("not the audiobook", ask2, household_words=words)
    assert act == "run" and hit is not None and hit.skill_name == "page_shelf"
    # With 3 choices in ask -> 2 left -> asks again from the remaining offers without the refused kind.
    act, hit, rest = match_pending_offer("not the audiobook", ask3, household_words=words)
    assert act == "ask" and hit is None and rest == (c_ebook, c_pod)
    # With 1 choice in ask -> 0 left -> ask nothing and forget (cancel).
    act, hit, rest = match_pending_offer("not the audiobook", ask1, household_words=words)
    assert act == "cancel" and hit is None and rest == ()
    # Runner-up without started audiobook -> "not the audiobook" is not a kind of this entry -> none.
    act, hit, rest = match_pending_offer("not the audiobook", ru2, household_words=words)
    assert act == "none" and hit is None and rest == ()
    # "don't play the audiobook" on open entries: re-asks without audiobook (never starts it), cancels when none left, "none" if not in entry.
    assert match_pending_offer("don't play the audiobook", ask2, household_words=words) == ("ask", None, (c_ebook,))
    assert match_pending_offer("don't play the audiobook", ask3, household_words=words) == ("ask", None, (c_ebook, c_pod))
    assert match_pending_offer("don't play the audiobook", ask1, household_words=words) == ("cancel", None, ())
    assert match_pending_offer("don't play the audiobook", ru1, household_words=words) == ("none", None, ())
    assert match_pending_offer("don't play the audiobook", ru2, household_words=words) == ("none", None, ())

    # Sentences that MUST NEVER start the stored title (new requests or non-refusal commands)
    for bad in (
        "listen to the audiobook Cobalt",
        "what was the first moon landing?",
        "set a timer for one second",
        "actually, play the audiobook Cobalt",
        "no, play The Last Waltz",
        "cancel the audiobook",
        "stop the audiobook",
    ):
        for pending in (ask1, ask2, ask3, ru1, ru2):
            act, hit, _ = match_pending_offer(bad, pending, household_words=words)
            assert act == "none" and hit is None, f"unexpected match for {bad!r} in {pending.mode}: {act}, {hit}"


def test_r1_pending_offer_clears_on_next_turn_whatever_it_is(tmp_path: Path) -> None:
    """Item 1: A stored question or runner-up lives until the NEXT turn of that person on that device; any non-answer clears it."""
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"saffron": (OfferReason.CATALOGUE, False), "tied": (OfferReason.OWN, False)},
        reader_catalog={"saffron": (OfferReason.IN_PROGRESS, False), "tied": (OfferReason.OWN, False)},
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Runner-up is created after page_shelf wins Saffron
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="c1")
                assert "page_shelf:Saffron" in r1
                # Next turn is an unrelated question -> must CLEAR the runner-up!
                r2, _ = await _turn_gw(ws, "what was the first moon landing?", turn_id="c2")
                assert "local heard: what was the first moon landing?" in r2
                runs_after_q = len(calls["run"])
                # Following turn says "no, the other one" -> runner-up was ALREADY cleared on turn c2!
                r3, _ = await _turn_gw(ws, "no, the other one", turn_id="c3")
                assert "local heard: no, the other one" in r3
                assert len(calls["run"]) == runs_after_q

                # Ask question cleared by a new request like "cancel the audiobook" (must never start stored title)
                r4, _ = await _turn_gw(ws, "listen to Tied", turn_id="c4")
                assert r4 == "The audiobook or the ebook?"
                r5, _ = await _turn_gw(ws, "cancel the audiobook", turn_id="c5")
                assert "spoken_shelf" not in r5 and "page_shelf" not in r5
                r6, _ = await _turn_gw(ws, "the ebook", turn_id="c6")
                assert "page_shelf:Tied" not in r6
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r1_router_pick_never_loses_by_silence_and_late_library_announces_winner(tmp_path: Path) -> None:
    """Item 3 (P2 5): router's pick without consider / late / failing ranks between OWN and CATALOGUE; late library announces what started."""
    # Case A: router picks spoken_shelf (no consider). page_shelf offers CATALOGUE -> spoken_shelf wins, page_shelf is runner-up!
    spoken_no_consider = Skill(
        name="spoken_shelf",
        description="Play a spoken title",
        examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)},
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"spoken_shelf:{a['title']}"),
        speak=lambda r: f"Playing {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=None,
        kinds=("audiobook",),
    )
    _, reader_cat, _ = _make_media_pair(
        reader_catalog={"cobalt": (OfferReason.CATALOGUE, False), "owned": (OfferReason.OWN, False)},
    )
    client_a = RoutingDecisionClient(
        choose_fn=lambda u, opts: {k: (0.95 if k == "spoken_shelf" else 0.01) for k in opts}
        if u.lower().startswith("listen ") else {k: (0.95 if k == "none" else 0.01) for k in opts},
    )
    app_a, brain_a, _ = _build_app(tmp_path / "a", SkillRegistry((spoken_no_consider, reader_cat)), decision_client=client_a)

    async def _run_a() -> None:
        await brain_a.startup()
        try:
            async with _WSSession(app_a) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Against CATALOGUE: router's pick (no consider) WINS, page_shelf is runner-up!
                r1, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="a1")
                assert "spoken_shelf:Cobalt" in r1
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="a2")
                assert "page_shelf:Cobalt" in r2
                # Against OWN: OWN beats router's pick; router's pick becomes runner-up!
                r3, _ = await _turn_gw(ws, "listen to Owned", turn_id="a3")
                assert "page_shelf:Owned" in r3
                r4, _ = await _turn_gw(ws, "no, the other one", turn_id="a4")
                assert "spoken_shelf:Owned" in r4
        finally:
            await brain_a.shutdown()

    asyncio.run(_run_a())

    # Case B: router picks spoken_shelf whose consider FAILS; page_shelf offers CATALOGUE -> spoken_shelf wins!
    spoken_fail, reader_b, _ = _make_media_pair(
        spoken_fail=RuntimeError("boom"),
        reader_catalog={"cobalt": (OfferReason.CATALOGUE, False)},
    )
    app_b, brain_b, _ = _build_app(tmp_path / "b", SkillRegistry((spoken_fail, reader_b)), decision_client=client_a)

    async def _run_b() -> None:
        await brain_b.startup()
        try:
            async with _WSSession(app_b) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="b1")
                assert "spoken_shelf:Cobalt" in r1
        finally:
            await brain_b.shutdown()

    asyncio.run(_run_b())

    # Case C: late library (page_shelf times out), spoken_shelf offers CATALOGUE:
    # without order -> asks (late is silent == CATALOGUE); with order -> starts winner, announces kind, late stays runner-up!
    spoken_c, reader_slow, _ = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.CATALOGUE, False)},
        reader_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_delay_s=0.45,
    )
    app_c_ask, brain_c_ask, _ = _build_app(
        tmp_path / "c_ask",
        SkillRegistry((spoken_c, reader_slow)),
        decision_client=client_a,
        decisions_cfg={"offer_timeout_s": 0.10},
    )
    app_c, brain_c, _ = _build_app(
        tmp_path / "c",
        SkillRegistry((spoken_c, reader_slow)),
        decision_client=client_a,
        decisions_cfg={"offer_timeout_s": 0.10, "skill_order": ["spoken_shelf", "page_shelf"]},
    )

    async def _run_c() -> None:
        await brain_c_ask.startup()
        try:
            async with _WSSession(app_c_ask) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="c0")
                assert q == "The audiobook or the ebook?"
        finally:
            await brain_c_ask.shutdown()
        await brain_c.startup()
        try:
            async with _WSSession(app_c) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="c1")
                assert "spoken_shelf:Cobalt" in r1
                assert "audiobook" in r1.lower()
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="c2")
                assert "page_shelf:Cobalt" in r2
        finally:
            await brain_c.shutdown()

    asyncio.run(_run_c())


def test_r1_addressed_runs_before_pending_offer_without_exception(tmp_path: Path) -> None:
    """R2 Item 1: stop/stop it/cancel all timers/stop the timer/ringing keep their addressed exemption and clear any stored offer without starting it; yes/okay stay under addressed."""
    from onmysayso_tools.builtin_routes import load_builtin_routes

    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"close one": (OfferReason.SIMILAR, False)},
        reader_catalog={},
    )
    timers_skills = load_builtin_routes(("timers",))
    allow_addressed = {"ok": True}

    def _choose(utterance: str, options: dict[str, str]) -> dict[str, float]:
        low = utterance.lower()
        if low.startswith("listen ") and "spoken_shelf" in options:
            return {k: (0.95 if k == "spoken_shelf" else 0.01) for k in options}
        if low.startswith("set ") and "timer_set" in options:
            return {k: (0.95 if k == "timer_set" else 0.01) for k in options}
        if "timer" in low and "timer_cancel" in options:
            return {k: (0.95 if k == "timer_cancel" else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    client = RoutingDecisionClient(
        choose_fn=_choose,
        addressed_fn=lambda _u: 0.95 if allow_addressed["ok"] else 0.01,
    )
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((*timers_skills, spoken, reader)),
        decision_client=client,
        decisions_cfg={"addressed": "on", "addressed_wake_threshold": 0.05, "addressed_followup_threshold": 0.30},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # 1. "yes" and "okay" stay under addressed: below cutoff -> ignored, starts nothing!
                allow_addressed["ok"] = True
                q, _ = await _turn_gw(ws, "listen to Close One", turn_id="ad1")
                assert q.endswith("?")
                allow_addressed["ok"] = False
                for word, tid in (("yes", "ad2"), ("okay", "ad3")):
                    r, _ = await _turn_gw(ws, word, turn_id=tid, turn_source="followup")
                    assert r == "" and calls["run"] == [], f"below-cutoff {word!r} started stored offer: {r!r}"

                # 2. "stop" and "stop it" bypass addressed even when addressed says 0.01, clear offer, never start it!
                for phrase, idx in (("stop", 1), ("stop it", 2)):
                    allow_addressed["ok"] = True
                    q_i, _ = await _turn_gw(ws, "listen to Close One", turn_id=f"stq{idx}")
                    assert q_i.endswith("?")
                    client.addressed_calls.clear()
                    allow_addressed["ok"] = False
                    r_stop, _ = await _turn_gw(ws, phrase, turn_id=f"st{idx}", turn_source="followup")
                    assert r_stop != "", f"{phrase!r} was suppressed by addressed!"
                    assert calls["run"] == [] and client.addressed_calls == []
                    # Offer was cleared -> follow-up "yes" must NOT start the old stored offer
                    allow_addressed["ok"] = True
                    r_after, _ = await _turn_gw(ws, "yes", turn_id=f"sta{idx}", turn_source="followup")
                    assert "spoken_shelf:Close One" not in r_after and calls["run"] == []

                # 3. "cancel all timers" and "stop the timer" work exactly as without a stored offer, even below addressed cutoff!
                for cmd, idx in (("cancel all timers", 1), ("stop the timer", 2)):
                    allow_addressed["ok"] = True
                    r_set, _ = await _turn_gw(ws, "set a timer for 10 minutes", turn_id=f"tset0_{idx}")
                    assert "10" in r_set and brain.timers.remaining("room-gw", owner="vesper")
                    allow_addressed["ok"] = False
                    r_without, _ = await _turn_gw(ws, cmd, turn_id=f"tref{idx}", turn_source="followup")
                    allow_addressed["ok"] = True
                    if not brain.timers.remaining("room-gw", owner="vesper"):
                        await _turn_gw(ws, "set a timer for 10 minutes", turn_id=f"tset{idx}")
                    q_t, _ = await _turn_gw(ws, "listen to Close One", turn_id=f"tq{idx}")
                    assert q_t.endswith("?")
                    client.addressed_calls.clear()
                    allow_addressed["ok"] = False
                    r_cmd, _ = await _turn_gw(ws, cmd, turn_id=f"tcmd{idx}", turn_source="followup")
                    assert r_cmd == r_without and r_cmd != "", f"{cmd!r}: {r_cmd!r} != {r_without!r}"
                    if cmd == "cancel all timers":
                        assert not brain.timers.remaining("room-gw", owner="vesper")
                    assert calls["run"] == [] and client.addressed_calls == []
                    allow_addressed["ok"] = True
                    r_yes, _ = await _turn_gw(ws, "yes", turn_id=f"tyes{idx}", turn_source="followup")
                    assert "spoken_shelf:Close One" not in r_yes and calls["run"] == []

                # 4. "stop" while a timer rings works exactly as without a stored offer (never dropped, clears offer, never starts it)
                allow_addressed["ok"] = True
                q_ring, _ = await _turn_gw(ws, "listen to Close One", turn_id="rq1")
                assert q_ring.endswith("?")
                brain._alerts["room-gw"] = time.monotonic()
                client.addressed_calls.clear()
                allow_addressed["ok"] = False
                r_ring, _ = await _turn_gw(ws, "stop", turn_id="rq2", turn_source="followup")
                brain._alerts.pop("room-gw", None)
                assert r_ring != "" and calls["run"] == [] and client.addressed_calls == []
                allow_addressed["ok"] = True
                r_after_ring, _ = await _turn_gw(ws, "yes", turn_id="rq3", turn_source="followup")
                assert "spoken_shelf:Close One" not in r_after_ring and calls["run"] == []
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r1_mutation_killing_guards(tmp_path: Path) -> None:
    """Item 6 (P2 8): tests that fail when person/tier in key, rights filter, dry-run ctx flags, clashes_with, or IN_PROGRESS > OWN are removed."""
    from household.policy import decide_turn
    from household.skill_router import run_pending_offers

    # 1. IN_PROGRESS beats OWN even when skill_order prefers the OWN skill!
    spoken_ip, reader_own, _ = _make_media_pair(
        spoken_catalog={"saffron": (OfferReason.IN_PROGRESS, False)},
        reader_catalog={"saffron": (OfferReason.OWN, False)},
    )
    client = RoutingDecisionClient()
    app_ip, brain_ip, _ = _build_app(
        tmp_path / "ip",
        SkillRegistry((spoken_ip, reader_own)),
        decision_client=client,
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run_ip() -> None:
        await brain_ip.startup()
        try:
            async with _WSSession(app_ip) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r, _ = await _turn_gw(ws, "listen to Saffron", turn_id="ip1")
                assert "spoken_shelf:Saffron" in r
        finally:
            await brain_ip.shutdown()

    asyncio.run(_run_ip())

    # 2. clashes_with links two skills with completely disjoint example shapes
    s_alpha = Skill(
        name="journal_alpha", description="Open a journal", examples=("open my journal",),
        read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "alpha"),
        speak=lambda _r: "Alpha.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, clashes_with=("notebook_beta",),
    )
    s_beta = Skill(
        name="notebook_beta", description="Start a notebook", examples=("create a scratchpad",),
        read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "beta"),
        speak=lambda _r: "Beta.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True,
    )
    groups = build_clash_groups((s_alpha, s_beta))
    assert len(groups) == 1 and {s.name for s in groups[0].skills} == {"journal_alpha", "notebook_beta"}

    # 3. guest, child, and shared_room are faithfully passed in DryRunContext
    seen_ctx: list[tuple[bool, bool, bool]] = []

    def _rec_consider(sentence: str, dctx: DryRunContext) -> Offer | None:
        seen_ctx.append((dctx.guest, dctx.child, dctx.shared_room))
        return Offer("rec", OfferReason.OWN, {"title": _title_from(sentence)})

    s1 = Skill(
        name="ctx_one", description="One", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "one"),
        speak=lambda _r: "One.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, consider=_rec_consider, kinds=("one",),
    )
    s2 = Skill(
        name="ctx_two", description="Two", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "two"),
        speak=lambda _r: "Two.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, consider=lambda _s, _c: None, kinds=("two",),
    )
    app_ctx, brain_ctx, _ = _build_app(tmp_path / "ctx", SkillRegistry((s1, s2)), decision_client=RoutingDecisionClient())

    async def _run_ctx() -> None:
        await brain_ctx.startup()
        try:
            async with _WSSession(app_ctx) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                await _turn_personal(ws, "listen to Cobalt", turn_id="p1")
            async with _WSSession(app_ctx) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                await _turn_gw(ws, "listen to Cobalt", account="@vesper:example.org", turn_id="g1")
                await _identify_gw(ws, "@orin:example.org")
                await _turn_gw(ws, "listen to Cobalt", account="@orin:example.org", turn_id="g2")
                await _identify_gw(ws, "@kestrel:example.org")
                await _turn_gw(ws, "listen to Cobalt", account="@kestrel:example.org", turn_id="g3")
        finally:
            await brain_ctx.shutdown()

    asyncio.run(_run_ctx())
    assert seen_ctx == [
        (False, False, False),  # adult personal
        (False, False, True),   # adult shared room
        (True, False, True),    # guest shared room
        (False, True, True),    # child shared room
    ]

    # 4. person and tier in OfferKey isolate pending offers on the SAME device
    spoken_k, reader_k, calls_k = _make_media_pair(
        spoken_catalog={"tied": (OfferReason.OWN, False)},
        reader_catalog={"tied": (OfferReason.OWN, False)},
        reader_allow_guest=True,
    )
    app_k, brain_k, _ = _build_app(tmp_path / "key", SkillRegistry((spoken_k, reader_k)), decision_client=RoutingDecisionClient())

    async def _run_k() -> None:
        await brain_k.startup()
        try:
            async with _WSSession(app_k) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Tied", account="@vesper:example.org", turn_id="k1")
                assert q == "The audiobook or the ebook?"
                # Different person (@orin) on SAME device cannot answer Vesper's question
                await _identify_gw(ws, "@orin:example.org")
                r_other, _ = await _turn_gw(ws, "the ebook", account="@orin:example.org", turn_id="k2")
                assert "page_shelf:Tied" not in r_other and calls_k["run"] == []
                # Same person (@vesper) on SAME device but different tier (privacy_hint="teen") cannot answer adult-tier question
                await ws.send({
                    "type": "turn.start", "turn_id": "k3", "input": "text", "text": "the ebook", "privacy_hint": "teen",
                    "speaker": {"account": "@vesper:example.org", "score": 0.9, "voice": "matched"},
                })
                evs = await ws.until("reply.done")
                assert "page_shelf:Tied" not in _text_of(evs) and calls_k["run"] == []
                # Vesper on the original adult tier CAN still answer her own pending question!
                r_same, _ = await _turn_gw(ws, "the ebook", account="@vesper:example.org", turn_id="k4")
                assert "page_shelf:Tied" in r_same
        finally:
            await brain_k.shutdown()

    asyncio.run(_run_k())

    # 5. Rights filter on stored choices at the moment of the answer
    ran_restricted: list[str] = []
    egress_skill = Skill(
        name="cloud_stream", description="Cloud stream", examples=("listen to {x}",),
        read_args=lambda _s: {},
        run=lambda _a, _c: (ran_restricted.append("cloud"), SkillResult(SkillStatus.OK, "cloud"))[1],
        speak=lambda _r: "Cloud.", cap=Cap.LOCAL_ANSWER, egress=True,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("stream",),
    )
    local_skill = Skill(
        name="local_shelf", description="Local shelf", examples=("listen to {x}",),
        read_args=lambda _s: {},
        run=lambda _a, _c: (ran_restricted.append("local"), SkillResult(SkillStatus.OK, "local"))[1],
        speak=lambda _r: "Local.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("shelf",),
    )
    reg = SkillRegistry((egress_skill, local_skill))
    store = OfferStore()
    okey = OfferKey("room-gw", "Vesper", "adult")
    store.put(okey, "runner_up", (
        StoredOffer("cloud_stream", "stream", ("stream",), Offer("stream X", OfferReason.OWN, {"x": 1})),
        StoredOffer("local_shelf", "shelf", ("shelf",), Offer("shelf X", OfferReason.OWN, {"x": 2})),
    ))
    # At answer time, context_private=True -> egress_skill must be filtered out BEFORE matching/asking!
    from dataclasses import replace as _dc_replace
    from types import SimpleNamespace
    from household.llm import CancelHandle
    dec_priv = _dc_replace(decide_turn(ceiling="adult", user="Vesper", mode="normal", guest_hint=False), context_private=True)
    fake_ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
    tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)
    # Saying "no, the other one" must skip filtered cloud_stream and run local_shelf directly (never naming "stream")!
    reply = run_pending_offers(
        "no, the other one", registry=reg, offer_store=store, offer_key=okey,
        ctx=fake_ctx, decision=dec_priv, mcp=None,  # type: ignore[arg-type]
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
    )
    assert reply == "Local." and ran_restricted == ["local"]
    # And if only the filtered skill was stored, answering "the stream" returns None and runs nothing.
    store.put(okey, "ask", (StoredOffer("cloud_stream", "stream", ("stream",), Offer("stream X", OfferReason.OWN, {"x": 1})),))
    reply2 = run_pending_offers(
        "the stream", registry=reg, offer_store=store, offer_key=okey,
        ctx=fake_ctx, decision=dec_priv, mcp=None,  # type: ignore[arg-type]
        still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
    )
    assert reply2 is None and ran_restricted == ["local"]


# ------------------------------------------------------------------ R1: Items 2, 4, 7


def test_r1_answer_never_used_as_form_value_and_private_flows_through_form(tmp_path: Path) -> None:
    """Item 2 (P2 4) & Item 4 (P2 6): answer to choice question never becomes a form value; private mark flows into form question and final reply."""
    from onmysayso_tools.form import Field, FieldType, Form, HandOn

    form_runs: list[dict[str, Any]] = []
    form_spec = Form(
        name="priv_note_form",
        fields=(
            Field(name="item", type=FieldType.NAME, question="What item?"),
            Field(name="folder", type=FieldType.NAME, question="Which folder?"),
        ),
        parse=lambda text, _c, existing: (
            HandOn("not_a_note") if existing is None
            else ({} if text.lower().startswith("jot ") else {"folder": text.strip()})
        ),
        question_for=lambda f, _opts, vals: f"Which {f.name} for {vals.get('item', 'that')}?",
    )
    note_a = Skill(
        name="note_quick",
        description="Save a quick entry",
        examples=("jot {x}",),
        read_args=lambda _s: None,
        run=lambda args, _c: (form_runs.append(dict(args)), SkillResult(SkillStatus.OK, f"saved:{args['item']}:{args['folder']}"))[1],
        speak=lambda res: f"Saved {res.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=False, allow_child=False,
        form=form_spec,
        consider=lambda s, _c: Offer(
            f"save {s[4:].strip()}", OfferReason.OWN, {"item": s[4:].strip()},
            missing=("folder",), private="secret" in s.lower(),
        ) if s.lower().startswith("jot ") else None,
        kinds=("quicknote",),
    )
    note_b = Skill(
        name="note_long",
        description="Save a long memo",
        examples=("jot {x}",),
        read_args=lambda _s: None,
        run=lambda _a, _c: SkillResult(SkillStatus.OK, "memo"),
        speak=lambda _r: "Memo.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=False, allow_child=False,
        consider=lambda s, _c: Offer(f"memo {s[4:].strip()}", OfferReason.OWN, {"item": s[4:].strip()}) if s.lower().startswith("jot ") else None,
        kinds=("memo",),
    )
    client = RoutingDecisionClient(
        choose_fn=lambda u, opts: {k: (0.95 if k == "note_quick" else 0.01) for k in opts}
        if u.lower().startswith("jot ") else {k: (0.95 if k == "none" else 0.01) for k in opts},
    )
    app, brain, _ = _build_app(tmp_path, SkillRegistry((note_a, note_b)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            # Shared room: tied -> answer "the quicknote" must NOT be used as folder -> form asks WITHOUT private title -> final reply WITHOUT private title!
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q1, _ = await _turn_gw(ws, "jot Secret Plan", turn_id="f1")
                assert q1 == "The quicknote or the memo?"
                q2, _ = await _turn_gw(ws, "the quicknote", turn_id="f2")
                assert q2 == "Which folder?" and "Secret Plan" not in q2
                assert form_runs == []  # "the quicknote" was NEVER used as the folder value!
                r3, _ = await _turn_gw(ws, "errands", turn_id="f3")
                assert "Secret Plan" not in r3 and "quicknote" in r3.lower()
                assert form_runs[-1] == {"item": "Secret Plan", "folder": "errands"}

            # Personal device: form question AND final reply MAY contain the private title
            async with _WSSession(app) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                q_p1 = await _turn_personal(ws, "jot Secret Plan", turn_id="fp1")
                assert q_p1 == "The quicknote or the memo?"
                q_p2 = await _turn_personal(ws, "the quicknote", turn_id="fp2")
                assert "Secret Plan" in q_p2
                r_p3 = await _turn_personal(ws, "errands", turn_id="fp3")
                assert "Secret Plan" in r_p3
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r1_kind_word_checks_private_and_may_be_private_fallback(tmp_path: Path) -> None:
    """Item 4 (P2 6): skill named by kind word is asked alone for its offer (private mark known); may_be_private hides title on timeout in shared room."""
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"secret notes": (OfferReason.OWN, True)},
        reader_catalog={"secret notes": (OfferReason.OWN, False)},
    )
    slow_private = Skill(
        name="slow_journal",
        description="Read a private journal",
        examples=("listen to {x}", "play {x}"),
        read_args=lambda s: {"title": _title_from(s)} if _title_from(s) else None,
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"journal:{a['title']}"),
        speak=lambda r: f"Reading {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda _s, _c: (time.sleep(0.45), Offer("late", OfferReason.OWN, {}))[1],
        kinds=("diary",),
        may_be_private=True,
    )
    client = RoutingDecisionClient()
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader, slow_private)),
        decision_client=client,
        decisions_cfg={"offer_timeout_s": 0.08},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            # Shared room: kind word "audiobook" asks ONLY spoken_shelf -> learns private=True -> hides title!
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to the audiobook Secret Notes", turn_id="p1")
                assert "Secret Notes" not in r1 and "audiobook" in r1.lower()
                assert calls["consider"] == [("spoken_shelf", "listen to the audiobook Secret Notes")]

                # Kind word "diary" with may_be_private=True times out in shared room -> names ONLY the kind!
                r2, _ = await _turn_gw(ws, "listen to the diary Hidden Vault", turn_id="p2")
                assert "Hidden Vault" not in r2 and "diary" in r2.lower()

            # Personal device: may_be_private timeout still speaks title
            async with _WSSession(app) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                r3 = await _turn_personal(ws, "listen to the diary Hidden Vault", turn_id="p3")
                assert "Hidden Vault" in r3
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r1_p3_single_router_call_group_option_and_real_skills_unchanged(tmp_path: Path) -> None:
    """Item 7 (P3): group option in FIRST router call (ordinary chat makes 1 call, not 2); real skills (timers+lights) have no group and no extra option."""
    from onmysayso_tools.builtin_routes import load_builtin_routes

    # Built-in real skills (timers + lights) must form NO clash group!
    real_skills = SkillRegistry(load_builtin_routes(("timers", "lights")))
    assert build_clash_groups(real_skills.all()) == ()

    spoken, reader, _ = _make_media_pair(spoken_catalog={"cobalt": (OfferReason.OWN, False)})

    def _choose(utterance: str, options: dict[str, str]) -> dict[str, float]:
        if utterance.lower().startswith("listen "):
            group_key = next((k for k in options if k.startswith("group_")), "none")
            return {k: (0.95 if k == group_key else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    client = RoutingDecisionClient(choose_fn=_choose)
    app, brain, _ = _build_app(tmp_path / "clash", SkillRegistry((spoken, reader)), decision_client=client)

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Ordinary chat: ONLY ONE router call, NEVER two!
                r_chat, _ = await _turn_gw(ws, "what is the capital of France?", turn_id="g0")
                assert "local heard:" in r_chat
                assert len(client.choose_calls) == 1
                assert any(k.startswith("group_") for k in client.choose_calls[0][1])

                # Group option picked in the FIRST call -> dry runs run in 1 router call total!
                r_play, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="g1")
                assert "spoken_shelf:Cobalt" in r_play
                assert len(client.choose_calls) == 2  # 1 for chat + 1 for listen
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r1_p3_worker_pool_skips_busy_skill_and_passes_deadline_cancel() -> None:
    """Item 7 (P3): fixed worker pool skips a skill that is still busy; consider gets deadline and cancel signal."""
    from household.skill_offers import collect_offers_detailed

    gate = threading.Event()
    started = threading.Event()
    seen: list[tuple[float | None, bool, bool]] = []
    calls_count = [0]

    def _stuck_consider(_s: str, dctx: DryRunContext) -> Offer | None:
        calls_count[0] += 1
        started.set()
        before_cancel = dctx.is_cancelled()
        # Mutating cancel must be forbidden
        with pytest.raises(DryRunViolation):
            dctx.cancel.set()  # type: ignore[attr-defined]
        dctx.cancel.wait(2.0)
        after_cancel = dctx.is_cancelled()
        seen.append((dctx.deadline, before_cancel, after_cancel))
        gate.wait(2.0)
        return Offer("late", OfferReason.OWN, {})

    stuck = Skill(
        name="stuck_lib", description="Stuck", examples=("listen to {x}",),
        read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
        speak=lambda _r: "Ok.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, consider=_stuck_consider,
    )
    try:
        # First call starts stuck_lib and times out -> sets cancel signal!
        b1 = collect_offers_detailed("listen to Cobalt", (stuck,), dry_ctx=DryRunContext(), timeout_s=0.06)
        assert "stuck_lib" in b1.late and started.wait(1.0)
        # Subsequent calls while still busy MUST NOT invoke consider again!
        for _ in range(4):
            b_next = collect_offers_detailed("listen to Cobalt", (stuck,), dry_ctx=DryRunContext(), timeout_s=0.03)
            assert "stuck_lib" in b_next.late
        assert calls_count[0] == 1
    finally:
        gate.set()
    # Wait briefly for worker to finish and release busy mark
    deadline_wait = time.monotonic() + 1.0
    while not seen and time.monotonic() < deadline_wait:
        time.sleep(0.01)
    assert len(seen) == 1
    dl, before, after = seen[0]
    assert dl is not None and before is False and after is True


def test_r1_p3_whole_example_shapes_and_check_unknown_skill_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Item 7 (P3): whole-example shapes separate 'add {x} to the shopping list' vs 'calendar', match lowercase 'play some jazz' vs 'play the hobbit'; --check flags unknown skill_order."""
    assert example_shape("add {x} to the shopping list") != example_shape("add {x} to the calendar")
    assert example_shape("play some jazz") == example_shape("play the hobbit") == "play {x}"
    assert example_shape("play {x}") == "play {x}"
    assert example_shape("set a timer for 5 minutes") != example_shape("set the lights in here to blue")

    # --check names unknown skill in decisions.skill_order as a problem and exits 1
    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "devices": [{"device_id": "d1", "token_sha256": _sha("t1"), "user": "Vesper", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha", "dry_run": True},
        "decisions": {"router": "off", "routes": ["timers", "lights"], "skill_order": ["ghost_skill"]},
    }), encoding="utf-8")
    rc = endpoint.main(["--config", str(cfg_path), "--check"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "ghost_skill" in captured.err and "PROBLEM" in captured.err
    assert "configuration has problems" in captured.out


# ------------------------------------------------------------------ R2: Review round 2 tests


def test_r2_group_pick_silent_skills_order_question_and_nothing_out(tmp_path: Path) -> None:
    """R2 Item 2: router picks group (or member); nothing->out, silent->CATALOGUE (or >CATALOGUE if picked by name), OWN+ wins, 1 left runs, else order, else ask <=3, 0 left->as today."""
    def _choose_group(utterance: str, options: dict[str, str]) -> dict[str, float]:
        if utterance.lower().startswith("play "):
            gkey = next((k for k in options if k.startswith("group_")), "none")
            return {k: (0.95 if k == gkey else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    def _mk_silent(name: str, kind: str) -> Skill:
        return Skill(
            name=name, description=f"Play {kind}", examples=("play {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: SkillResult(SkillStatus.OK, f"{name}:{a['title']}"),
            speak=lambda r: f"Playing {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=None, kinds=(kind,),
        )

    # 1. Two skills without consider on "play Thriller": no order -> asks; with order -> follows order + runner-up!
    m_silent = _mk_silent("tune_box", "music")
    a_silent = _mk_silent("audio_box", "audiobook")
    app1, brain1, _ = _build_app(
        tmp_path / "two_silent_ask", SkillRegistry((m_silent, a_silent)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )
    app1_ord, brain1_ord, _ = _build_app(
        tmp_path / "two_silent_ord", SkillRegistry((m_silent, a_silent)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
        decisions_cfg={"skill_order": ["tune_box", "audio_box"]},
    )

    async def _run_1() -> None:
        await brain1.startup()
        try:
            async with _WSSession(app1) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "play Thriller", turn_id="s1")
                assert q == "The music or the audiobook?"
                r, _ = await _turn_gw(ws, "the music", turn_id="s2")
                assert "tune_box:Thriller" in r
        finally:
            await brain1.shutdown()
        await brain1_ord.startup()
        try:
            async with _WSSession(app1_ord) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "play Thriller", turn_id="so1")
                assert "tune_box:Thriller" in r1
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="so2")
                assert "audio_box:Thriller" in r2
        finally:
            await brain1_ord.shutdown()

    asyncio.run(_run_1())

    # 2. Music silent + audiobooks with CATALOGUE / OWN / nothing:
    #    - CATALOGUE vs silent: no order -> asks; order -> picks ordered, other stays runner-up!
    #    - OWN vs silent: OWN wins, music stays runner-up!
    #    - "play some jazz" with audiobooks returning None -> runs music!
    audio_cat = Skill(
        name="audio_box", description="Play audiobooks", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)},
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"audio_box:{a['title']}"),
        speak=lambda r: f"Playing {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda s, _c: (
            Offer("audio Thriller", OfferReason.CATALOGUE, {"title": "Thriller"}) if "thriller" in s.lower()
            else Offer("audio Cobalt", OfferReason.OWN, {"title": "Cobalt"}) if "cobalt" in s.lower()
            else None
        ),
        kinds=("audiobook",),
    )
    app2, brain2, _ = _build_app(
        tmp_path / "mix_ask", SkillRegistry((m_silent, audio_cat)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )
    app2_ord, brain2_ord, _ = _build_app(
        tmp_path / "mix_ord", SkillRegistry((m_silent, audio_cat)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
        decisions_cfg={"skill_order": ["audio_box", "tune_box"]},
    )

    async def _run_2() -> None:
        await brain2.startup()
        try:
            async with _WSSession(app2) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Silent music vs CATALOGUE audiobooks with no order -> asks!
                q, _ = await _turn_gw(ws, "play Thriller", turn_id="m1")
                assert q == "The music or the audiobook?" or q == "The audiobook or the music?"
                # Silent music + audiobooks returning None ("play some jazz") -> runs music!
                r_jazz, _ = await _turn_gw(ws, "play some jazz", turn_id="m2")
                assert "tune_box:some jazz" in r_jazz
                # OWN audiobooks beats silent music, and music stays runner-up!
                r_own, _ = await _turn_gw(ws, "play Cobalt", turn_id="m3")
                assert "audio_box:Cobalt" in r_own
                r_ru, _ = await _turn_gw(ws, "no, the other one", turn_id="m4")
                assert "tune_box:Cobalt" in r_ru
        finally:
            await brain2.shutdown()
        await brain2_ord.startup()
        try:
            async with _WSSession(app2_ord) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # With order favoring audio_box: CATALOGUE wins, silent music stays runner-up!
                r1, _ = await _turn_gw(ws, "play Thriller", turn_id="mo1")
                assert "audio_box:Thriller" in r1
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="mo2")
                assert "tune_box:Thriller" in r2
        finally:
            await brain2_ord.shutdown()

    asyncio.run(_run_2())

    # 3. 4 silent skills tied with no order -> asks at most 3 kinds; nobody left (all return None) -> goes on as today
    four_silent = tuple(_mk_silent(f"sil_{i}", k) for i, k in enumerate(("alpha", "beta", "gamma", "delta")))
    app3, brain3, _ = _build_app(
        tmp_path / "four_sil", SkillRegistry(four_silent),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )
    none_a, none_b, _ = _make_media_pair(spoken_catalog={}, reader_catalog={})
    app_none, brain_none, _ = _build_app(
        tmp_path / "none_left", SkillRegistry((none_a, none_b)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )

    async def _run_3() -> None:
        await brain3.startup()
        try:
            async with _WSSession(app3) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "play Thriller", turn_id="f1")
                assert "alpha" in q and "beta" in q and "gamma" in q and "delta" not in q
        finally:
            await brain3.shutdown()
        await brain_none.startup()
        try:
            async with _WSSession(app_none) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r, _ = await _turn_gw(ws, "play NothingHere", turn_id="n1")
                assert "local heard: play NothingHere" in r
        finally:
            await brain_none.shutdown()

    asyncio.run(_run_3())


def test_r2_implicit_groups_exclude_control_and_question_verbs() -> None:
    """R2 Item 2: implicit groups never form over stop, cancel, pause, resume, next, undo, what, when, how."""
    def _mk(name: str, ex: str, *, clashes: tuple[str, ...] = ()) -> Skill:
        return Skill(
            name=name, description=name, examples=(ex,),
            read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, name),
            speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, clashes_with=clashes,
        )

    for pair in (
        ("stop the music", "stop the timer"),
        ("stop {x}", "stop {x}"),
        ("cancel the delivery", "cancel the timer"),
        ("pause the music", "pause the video"),
        ("resume the audiobook", "resume the podcast"),
        ("next track", "next chapter"),
        ("undo the edit", "undo the move"),
        ("what is {x}", "what is {x}"),
        ("what's the forecast", "what's the score"),
        ("when is {x}", "when is {x}"),
        ("how is {x}", "how is {x}"),
    ):
        g = build_clash_groups((_mk("sk_one", pair[0]), _mk("sk_two", pair[1])))
        assert g == (), f"unexpected implicit group for {pair!r}: {g}"

    # Explicit clashes_with still works, and normal verbs like "play" still group
    assert len(build_clash_groups((_mk("sk_one", "stop the music", clashes=("sk_two",)), _mk("sk_two", "stop the timer")))) == 1
    assert len(build_clash_groups((_mk("sk_one", "play some jazz"), _mk("sk_two", "play the hobbit")))) == 1


def test_r2_ask_answer_prefixes_thanks_and_negations() -> None:
    """R2 Item 3: choice answers allow yes[,], I want, I meant, I'd like, play, read, give me, put on, and trailing thanks/please; still whole sentence; no/not audiobook never starts it."""
    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook", "spoken book"), Offer("s", OfferReason.OWN, {"title": "Cobalt"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook", "e-book"), Offer("e", OfferReason.OWN, {"title": "Cobalt"}))
    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0)
    ask1 = PendingOffers("ask", (c_audio,), 9999.0)
    ru_audio = PendingOffers("runner_up", (c_audio,), 9999.0, started=c_ebook)

    for text, expected in (
        ("play the audiobook", "spoken_shelf"),
        ("read the ebook", "page_shelf"),
        ("give me the audiobook", "spoken_shelf"),
        ("put on the audiobook", "spoken_shelf"),
        ("yes, the audiobook", "spoken_shelf"),
        ("yes the audiobook", "spoken_shelf"),
        ("yes, play the audiobook", "spoken_shelf"),
        ("I want the audiobook", "spoken_shelf"),
        ("I meant the audiobook", "spoken_shelf"),
        ("I'd like the audiobook", "spoken_shelf"),
        ("audiobook, thanks", "spoken_shelf"),
        ("the audiobook thanks", "spoken_shelf"),
        ("the audiobook, please", "spoken_shelf"),
        ("play the audiobook, thanks", "spoken_shelf"),
        ("I'd like the ebook, please", "page_shelf"),
    ):
        act, hit, _ = match_pending_offer(text, ask2)
        assert act == "run" and hit is not None and hit.skill_name == expected, f"failed on {text!r}"

    # Still a whole sentence: extra title is a new request
    for new_req in (
        "play the audiobook Cobalt",
        "yes, the audiobook Cobalt",
        "I want the audiobook Cobalt",
        "audiobook Cobalt, thanks",
    ):
        assert match_pending_offer(new_req, ask2) == ("none", None, ()), f"matched new request {new_req!r}"

    # "no audiobook" and "not the audiobook" NEVER start audiobook in ask or runner_up!
    for neg in ("no audiobook", "not the audiobook"):
        for pending in (ask1, ask2, ru_audio):
            act, hit, _ = match_pending_offer(neg, pending)
            assert hit is None or hit.skill_name != "spoken_shelf", f"{neg!r} started audiobook in {pending.mode}: {act}, {hit}"


def test_r2_p3_person_in_key_for_two_adults_same_tier(tmp_path: Path) -> None:
    """R2 Item 4(a): two adults of the SAME tier on the same device do not share pending offers."""
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"tied": (OfferReason.OWN, False)},
        reader_catalog={"tied": (OfferReason.OWN, False)},
    )
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((spoken, reader)),
        decision_client=RoutingDecisionClient(),
        extra_accounts={"@quill:example.org": {"person": "Quill", "ceiling": "adult"}},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Tied", account="@vesper:example.org", turn_id="a1")
                assert q == "The audiobook or the ebook?"
                # Second adult (@quill, SAME tier "adult") on the same device cannot answer Vesper's question
                await _identify_gw(ws, "@quill:example.org")
                r_other, _ = await _turn_gw(ws, "the ebook", account="@quill:example.org", turn_id="a2")
                assert "page_shelf:Tied" not in r_other and calls["run"] == []
                # Vesper can still answer her own question
                r_own, _ = await _turn_gw(ws, "the ebook", account="@vesper:example.org", turn_id="a3")
                assert "page_shelf:Tied" in r_own
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r2_p3_two_kind_words_decide_nothing(tmp_path: Path) -> None:
    """R2 Item 4(b): two kind words in one sentence decide nothing (falls through to parallel dry runs)."""
    from household.skill_offers import match_direct_skill

    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_catalog={"cobalt": (OfferReason.OWN, False)},
    )
    assert match_direct_skill("play the audiobook or the ebook Cobalt", (spoken, reader)) is None
    assert match_direct_skill("play the audiobook Cobalt ebook", (spoken, reader)) is None
    assert match_direct_skill("listen to the audiobook or the ebook", (spoken, reader)) is None

    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=RoutingDecisionClient())

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                await _turn_gw(ws, "listen to the audiobook or the ebook", turn_id="tk1")
                assert {name for name, _ in calls["consider"]} == {"spoken_shelf", "page_shelf"}
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r2_p3_turn_remaining_time_limits_dry_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 Item 4(c): remaining_s in the turn caps dry-run timeout even when offer_timeout_s is larger."""
    from types import SimpleNamespace
    from household import skill_offers
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import PendingRoute, SkillRouter, run_routed_skill

    seen_rem: list[float | None] = []
    # How long the core asks to wait, and whether the slow skill was given up on. No wall clock: a stalled machine
    # makes any elapsed time late. The turn's time is far above such a stall and below the offer timeout.
    waits: list[float] = []
    given_up: list[bool] = []
    slow_done = threading.Event()
    real_wait = skill_offers._BUSY_COND.wait

    def _noting_wait(timeout: float | None = None) -> bool:
        waits.append(math.inf if timeout is None else timeout)
        return real_wait(timeout)

    monkeypatch.setattr(skill_offers._BUSY_COND, "wait", _noting_wait)

    def _slow_consider(_s: str, dctx: DryRunContext) -> Offer | None:
        seen_rem.append(dctx.remaining_s())
        given_up.append(dctx.cancel.wait(5.0))
        slow_done.set()
        return Offer("late", OfferReason.OWN, {"title": "Cobalt"})

    s1 = Skill(
        name="slow_a", description="Slow A", examples=("listen to {x}",),
        read_args=lambda _s: {"title": "Cobalt"}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "a"),
        speak=lambda _r: "A.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, consider=_slow_consider, kinds=("alpha",),
    )
    s2 = Skill(
        name="fast_b", description="Fast B", examples=("listen to {x}",),
        read_args=lambda _s: {"title": "Cobalt"}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "b"),
        speak=lambda _r: "B.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda _s, _c: Offer("fast", OfferReason.OWN, {"title": "Cobalt"}), kinds=("beta",),
    )
    reg = SkillRegistry((s1, s2))
    dec = decide_turn(ceiling="adult", user="Vesper", mode="normal", guest_hint=False)
    router = SkillRouter(RoutingDecisionClient())
    tlog = SimpleNamespace(ms={}, timestamps={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)
    fake_ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())

    reply = run_routed_skill(
        "listen to Cobalt", router=router, registry=reg, ctx=fake_ctx,  # type: ignore[arg-type]
        decision=dec, mcp=None, still_valid=lambda: True, cancel=CancelHandle(),
        on_tool=lambda _r: None, turn_log=tlog, remaining_s=1.0, offer_timeout_s=2.0,
    )
    assert reply == "B."
    assert waits and max(waits) <= 1.0, f"dry run ignored turn remaining_s: waited {waits}"
    assert slow_done.wait(5.0) and given_up == [True]
    assert seen_rem and seen_rem[0] is not None and seen_rem[0] <= 1.0

    # Also verify prefetched PendingRoute wait time is subtracted from remaining_s
    seen_rem.clear()
    waits.clear()
    given_up.clear()
    slow_done.clear()

    class _SlowRouterClient(RoutingDecisionClient):
        def choose(self, m: str, st: str, ins: str, opts: dict[str, str]) -> tuple[dict[str, float], None, float]:
            time.sleep(0.08)
            return super().choose(m, st, ins, opts)

    slow_router = SkillRouter(_SlowRouterClient())
    cancel = CancelHandle()
    pref = PendingRoute(slow_router, "listen to Cobalt", (s1, s2), decision=dec, parent_cancel=cancel, remaining_s=1.0, turn_started=time.perf_counter())
    reply2 = run_routed_skill(
        "listen to Cobalt", router=slow_router, registry=reg, ctx=fake_ctx,  # type: ignore[arg-type]
        decision=dec, mcp=None, still_valid=lambda: True, cancel=cancel,
        on_tool=lambda _r: None, turn_log=tlog, remaining_s=1.0, offer_timeout_s=2.0, prefetched=pref,
    )
    assert reply2 == "B."
    assert slow_done.wait(5.0) and given_up == [True]
    # the 0.08 s spent waiting for the route is gone from what the dry runs get
    assert waits and max(waits) <= 0.93, f"dry run ignored the time the route took: waited {waits}"
    assert seen_rem and seen_rem[0] is not None and seen_rem[0] <= 0.93


def test_r2_p3_late_skill_stays_as_runner_up(tmp_path: Path) -> None:
    """R2 Item 4(d): a skill that times out stays as the runner-up so 'no, the other one' runs it."""
    spoken, reader_slow, _ = _make_media_pair(
        spoken_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_catalog={"cobalt": (OfferReason.OWN, False)},
        reader_delay_s=0.40,
    )
    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((spoken, reader_slow)),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"offer_timeout_s": 0.08},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="lr1")
                assert "spoken_shelf:Cobalt" in r1
                r2, _ = await _turn_gw(ws, "no, the other one", turn_id="lr2")
                assert "page_shelf:Cobalt" in r2
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r2_p3_may_be_private_when_silent_skill_wins(tmp_path: Path) -> None:
    """R2 Item 4(e): when a silent skill with may_be_private=True wins in a shared room, the title is hidden; personal device may speak it."""
    silent_priv = Skill(
        name="private_diary", description="Open personal diary", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)} if _title_from(s) else None,
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"diary:{a['title']}"),
        speak=lambda r: f"Reading {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=None, kinds=("diary",), may_be_private=True,
    )
    other_none = Skill(
        name="other_shelf", description="Other shelf", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)},
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"other:{a['title']}"),
        speak=lambda r: f"Other {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda _s, _c: None, kinds=("shelf",),
    )

    def _choose_group(utterance: str, options: dict[str, str]) -> dict[str, float]:
        if utterance.lower().startswith("listen "):
            gkey = next((k for k in options if k.startswith("group_")), "none")
            return {k: (0.95 if k == gkey else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((silent_priv, other_none)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            # Shared room: NO kind word in utterance, silent private_diary wins alone -> hides title!
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r_shared, _ = await _turn_gw(ws, "listen to Hidden Vault", turn_id="sp1")
                assert "Hidden Vault" not in r_shared and "diary" in r_shared.lower()
            # Personal device: title MAY be spoken
            async with _WSSession(app) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                r_pers = await _turn_personal(ws, "listen to Hidden Vault", turn_id="sp2")
                assert "Hidden Vault" in r_pers
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r2_p3_offer_pool_size_bounded() -> None:
    """R2 Item 4(f): offer worker pool has fixed size OFFER_POOL_WORKERS; runs up to limit in parallel and caps peak concurrency past it."""
    from household.skill_offers import OFFER_POOL_WORKERS, _offer_pool, collect_offers_detailed

    assert _offer_pool()._max_workers == OFFER_POOL_WORKERS == 8

    # At limit (OFFER_POOL_WORKERS = 8): all 8 run in parallel at once
    barrier = threading.Barrier(OFFER_POOL_WORKERS, timeout=2.0)

    def _mk_barrier(i: int) -> Skill:
        return Skill(
            name=f"par_{i}", description=f"Par {i}", examples=("listen to {x}",),
            read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
            speak=lambda _r: "Ok.", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda _s, _c: (barrier.wait(), Offer(f"ok {i}", OfferReason.OWN, {}))[1],
        )

    b_at = collect_offers_detailed("listen to X", tuple(_mk_barrier(i) for i in range(OFFER_POOL_WORKERS)), dry_ctx=DryRunContext(), timeout_s=2.0)
    assert len(b_at.offers) == OFFER_POOL_WORKERS

    # Past limit (OFFER_POOL_WORKERS + 4 = 12): peak concurrency never exceeds OFFER_POOL_WORKERS
    lock = threading.Lock()
    active = [0]
    peak = [0]

    def _track(_s: str, _c: DryRunContext) -> Offer:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.03)
        with lock:
            active[0] -= 1
        return Offer("ok", OfferReason.OWN, {})

    many = tuple(
        Skill(
            name=f"cap_{i}", description=f"Cap {i}", examples=("listen to {x}",),
            read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
            speak=lambda _r: "Ok.", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, consider=_track,
        )
        for i in range(OFFER_POOL_WORKERS + 4)
    )
    b_past = collect_offers_detailed("listen to X", many, dry_ctx=DryRunContext(), timeout_s=2.0)
    assert len(b_past.offers) == OFFER_POOL_WORKERS + 4
    assert 1 < peak[0] <= OFFER_POOL_WORKERS


def test_r2_p3_the_other_one_only_as_whole_answer() -> None:
    """R2 Item 4(g): 'the other one' matches only as the whole answer, never embedded in a longer sentence."""
    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("s", OfferReason.OWN, {"title": "Cobalt"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Cobalt"}))
    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0)
    ru1 = PendingOffers("runner_up", (c_ebook,), 9999.0, started=c_audio)

    assert match_pending_offer("the other one", ask2)[0] == "run"
    assert match_pending_offer("the other one", ru1)[0] == "run"
    assert match_pending_offer("no, the other one", ru1)[0] == "run"

    for embedded in (
        "play the other one",
        "yes, the other one",
        "the other one Cobalt",
        "play the other one by Lantern",
        "I prefer the other one",
        "no, the other one please wait",
    ):
        for pending in (ask2, ru1):
            assert match_pending_offer(embedded, pending) == ("none", None, ()), f"embedded matched {embedded!r} in {pending.mode}"


def test_r2_p3_busy_skill_waits_within_second_request_limit() -> None:
    """R2 Item 4(h): a second request while a skill is busy waits for it within its own limit instead of skipping it."""
    from household.skill_offers import collect_offers_detailed

    lock = threading.Lock()
    active = [0]
    peak = [0]
    calls = [0]
    first_started = threading.Event()
    release_first = threading.Event()

    def _consider(sentence: str, _dctx: DryRunContext) -> Offer:
        with lock:
            calls[0] += 1
            n = calls[0]
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            if n == 1:
                first_started.set()
                release_first.wait(1.0)
            return Offer(f"hit {n}:{sentence}", OfferReason.OWN, {"n": n})
        finally:
            with lock:
                active[0] -= 1

    sk = Skill(
        name="busy_wait_skill", description="Busy wait", examples=("listen to {x}",),
        read_args=lambda _s: {}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
        speak=lambda _r: "Ok.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, consider=_consider,
    )

    # Start call 1 and let it time out after 0.03s while still running
    b1 = collect_offers_detailed("listen to One", (sk,), dry_ctx=DryRunContext(), timeout_s=0.03)
    assert "busy_wait_skill" in b1.late and first_started.wait(1.0)

    # Call 2 with a tight limit (0.03s) while call 1 is still stuck -> gives up at its own limit, never double-invokes
    t0 = time.monotonic()
    b_short = collect_offers_detailed("listen to Short", (sk,), dry_ctx=DryRunContext(), timeout_s=0.03)
    assert "busy_wait_skill" in b_short.late and calls[0] == 1 and (time.monotonic() - t0) < 0.25

    # Call 3 with enough limit (0.40s): release call 1 after 0.05s -> call 3 WAITS and gets its real offer!
    threading.Timer(0.05, release_first.set).start()
    b_waited = collect_offers_detailed("listen to Waited", (sk,), dry_ctx=DryRunContext(), timeout_s=0.40)
    assert "busy_wait_skill" in b_waited.offers
    assert b_waited.offers["busy_wait_skill"].args == {"n": 2}
    assert calls[0] == 2 and peak[0] == 1


def test_r2_p3_kind_word_inside_title_vs_object_edges(tmp_path: Path) -> None:
    """R2 Item 4(i): kind word inside a title decides nothing ('play Music for Airports'); counts at start with name ('the song X', 'the audiobook X') or at end ('X ebook', 'the X podcast')."""
    from household.skill_offers import match_direct_skill

    music = Skill(
        name="tune_box", description="Play music", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"music:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("music", "song"),
    )
    spoken, reader, calls = _make_media_pair(
        spoken_catalog={"music for airports": (OfferReason.OWN, False)},
        reader_catalog={"music for airports": (OfferReason.OWN, False)},
    )
    podcast = Skill(
        name="cast_box", description="Play podcast", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"pod:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("podcast",),
    )
    skills = (music, spoken, reader, podcast)

    # Kind word INSIDE a title after the verb decides nothing
    for title_req in (
        "play Music for Airports",
        "put on Music for Airports",
        "listen to Song of Ice and Fire",
        "play A Song of Ice and Fire",
        "play Love Song for No One",
        "play Music Man",
    ):
        assert match_direct_skill(title_req, skills) is None, f"title falsely matched direct skill: {title_req!r}"

    # Start of object with a name after it, or end of object, counts
    for direct_req, expected in (
        ("play the song Thriller", "tune_box"),
        ("play the audiobook Cobalt", "spoken_shelf"),
        ("listen to the ebook Cobalt", "page_shelf"),
        ("play Cobalt ebook", "page_shelf"),
        ("play the Cobalt podcast", "cast_box"),
    ):
        hit = match_direct_skill(direct_req, skills)
        assert hit is not None and hit.name == expected, f"direct kind failed for {direct_req!r}: {hit}"

    # End-to-end: "play Music for Airports" runs dry runs on BOTH skills (does not skip to music directly)
    music_with_consider = Skill(
        name="tune_box", description="Play music", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"music:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda s, _c: (calls["consider"].append(("tune_box", s)), Offer("music", OfferReason.OWN, {"title": _title_from(s)}))[1],
        kinds=("music", "song"),
    )
    def _choose_group(_u: str, options: dict[str, str]) -> dict[str, float]:
        gkey = next(k for k in options if k.startswith("group_"))
        return {k: (0.95 if k == gkey else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((music_with_consider, spoken)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "play Music for Airports", turn_id="ma1")
                assert q == "The music or the audiobook?"
                assert {n for n, _ in calls["consider"]} == {"tune_box", "spoken_shelf"}
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r2_p3_correction_calls_undo_start_and_switches_back_once_within_60s(tmp_path: Path) -> None:
    """R2 Item 4(j): correction calls undo_start on first skill before starting replacement, and can switch back once more within 60s."""
    events: list[tuple[str, str, str]] = []

    def _mk(name: str, kind: str, *, with_undo: bool = True) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (events.append(("run", name, str(a.get("title", "")))), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: Offer(f"{name} {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            undo_start=(lambda a, _c, _r: events.append(("undo", name, str(a.get("title", ""))))) if with_undo else None,
            kinds=(kind,),
        )

    ebook = _mk("page_shelf", "ebook")
    audio = _mk("spoken_shelf", "audiobook")
    app, brain, _ = _build_app(
        tmp_path / "undo",
        SkillRegistry((ebook, audio)),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                # Turn 1: ebook starts via household order
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="u1")
                assert "page_shelf:Saffron" in r1
                assert events == [("run", "page_shelf", "Saffron")]
                # Turn 2: "no, the audiobook" FIRST calls page_shelf.undo_start, THEN runs spoken_shelf!
                r2, _ = await _turn_gw(ws, "no, the audiobook", turn_id="u2")
                assert "spoken_shelf:Saffron" in r2
                assert events == [
                    ("run", "page_shelf", "Saffron"),
                    ("undo", "page_shelf", "Saffron"),
                    ("run", "spoken_shelf", "Saffron"),
                ]
                # Turn 3: "no, the ebook" switches back ONCE MORE (calling spoken_shelf.undo_start first!)
                r3, _ = await _turn_gw(ws, "no, the ebook", turn_id="u3")
                assert "page_shelf:Saffron" in r3
                assert events == [
                    ("run", "page_shelf", "Saffron"),
                    ("undo", "page_shelf", "Saffron"),
                    ("run", "spoken_shelf", "Saffron"),
                    ("undo", "spoken_shelf", "Saffron"),
                    ("run", "page_shelf", "Saffron"),
                ]
                # Turn 4: cannot ping-pong a second time (store is now cleared)
                r4, _ = await _turn_gw(ws, "no, the audiobook", turn_id="u4")
                assert "spoken_shelf:Saffron" not in r4
                assert len(events) == 5
        finally:
            await brain.shutdown()

    asyncio.run(_run())

    # Original 60s window is NOT reset by the first correction: just under 60s works, past 60s expires
    from types import SimpleNamespace
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import run_pending_offers

    now = [100.0]
    store = OfferStore(ttl_s=60.0, clock=lambda: now[0])
    okey = OfferKey("room-gw", "Vesper", "adult")
    eb_item = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Saffron"}))
    au_item = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("a", OfferReason.OWN, {"title": "Saffron"}))
    store.put(okey, "runner_up", (au_item,), sentence="listen to Saffron", started=eb_item)
    dec = decide_turn(ceiling="adult", user="Vesper", mode="normal", guest_hint=False)
    fake_ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
    tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)

    now[0] = 150.0  # 50s in -> first correction works, preserves original 160.0 deadline
    rep = run_pending_offers(
        "no, the audiobook", registry=SkillRegistry((ebook, audio)), offer_store=store, offer_key=okey,
        ctx=fake_ctx, decision=dec, mcp=None, still_valid=lambda: True,  # type: ignore[arg-type]
        cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
    )
    assert rep is not None and "spoken_shelf:Saffron" in rep
    now[0] = 159.9  # just under 60s from Turn 1 -> switch-back still available
    assert store.peek(okey) is not None
    now[0] = 160.1  # past 60s from Turn 1 (only 10.1s after Turn 2) -> expired!
    assert store.peek(okey) is None


# ------------------------------------------------------------------ Round 3


def test_r3_p2_kind_word_matching_leads_verbs_tails_and_titles(tmp_path: Path) -> None:
    """R3 P2: leads/verbs/tails stripped; of/from/by/called + name; title_words & syllable rule for 'of'/'for'; router pick with own kind word stands."""
    from household.skill_offers import match_direct_skill

    spoken, reader, _ = _make_media_pair(
        spoken_catalog={"dune": (OfferReason.OWN, False)},
        reader_catalog={"dune": (OfferReason.IN_PROGRESS, False)},
    )
    book = Skill(
        name="book_shelf", description="Read a book", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"book:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("book",),
    )
    music = Skill(
        name="tune_box", description="Play music", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"music:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("music", "song"),
    )
    tale = Skill(
        name="tale_box", description="Tell a tale", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"tale:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("tale",),
    )
    skills = (spoken, reader, book, music, tale)

    for req, expected in (
        ("play the audiobook of Dune", "spoken_shelf"),
        ("I want to listen to the audiobook Dune", "spoken_shelf"),
        ("play audiobook Dune", "spoken_shelf"),
        ("play the Dune audiobook in the kitchen", "spoken_shelf"),
        ("I'd like to hear the audiobook Dune", "spoken_shelf"),
        ("let's listen to the audiobook Dune", "spoken_shelf"),
        ("hey, play the audiobook Dune", "spoken_shelf"),
        ("start playing the audiobook Dune", "spoken_shelf"),
        ("play the audiobook from the library", "spoken_shelf"),
        ("play the audiobook by Frank Herbert", "spoken_shelf"),
        ("play the audiobook called Dune", "spoken_shelf"),
        ("put on the Dune audiobook please", "spoken_shelf"),
        ("read me the ebook Dune for me", "page_shelf"),
        ("continue the audiobook Dune", "spoken_shelf"),
        ("start the audiobook Dune", "spoken_shelf"),
    ):
        hit = match_direct_skill(req, skills)
        assert hit is not None and hit.name == expected, f"expected {expected} for {req!r}, got {hit}"

    for title_req in (
        "Music for Airports",
        "play Music for Airports",
        "play music for airports",
        "The Book Thief",
        "play The Book Thief",
        "The Sound of Music",
        "play The Sound of Music",
        "play the sound of music",
        "A Song of Ice and Fire",
        "play A Song of Ice and Fire",
        "play a song of ice and fire",
        "The Song of Achilles",
        "play The Song of Achilles",
        "play the song of achilles",
        "play the book of spells",
        "play the tale of Two Cities",
        "play jazz music",  # "music" is common in titles: not decided by the kind, the offers are compared
    ):
        assert match_direct_skill(title_req, skills) is None, f"title falsely matched: {title_req!r}"

    # Default title_words blocks "music of ..." even though "music" has 2 syllables; clearing it allows it.
    assert match_direct_skill("play the music of Bach", (music, spoken)) is None
    open_music = Skill(
        name="tune_open", description="Play music", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, "m"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("music",), title_words=frozenset(),
    )
    assert match_direct_skill("play the music of Bach", (open_music, spoken)) is open_music

    # End-to-end: (1) router picks WRONG skill (page_shelf), "play the audiobook of Dune" still runs spoken_shelf;
    # (2) router picks spoken_shelf, non-edge own kind word in sentence ("I really want Dune as an audiobook today") stands despite page_shelf IN_PROGRESS.
    calls: list[tuple[str, str]] = []

    def _mk_e2e(name: str, kind: str, reason: OfferReason) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("play {x}", "listen to {x}"),
            read_args=lambda _s: {"title": "Dune"},
            run=lambda a, _c: SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"),
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: (calls.append((name, s)), Offer(f"{name} Dune", reason, {"title": "Dune"}))[1],
            kinds=(kind,),
        )

    sp_e2e = _mk_e2e("spoken_shelf", "audiobook", OfferReason.OWN)
    pg_e2e = _mk_e2e("page_shelf", "ebook", OfferReason.IN_PROGRESS)

    def _choose_pick(utterance: str, options: dict[str, str]) -> dict[str, float]:
        target = "spoken_shelf" if "today" in utterance else "page_shelf"
        return {k: (0.95 if k == target else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((sp_e2e, pg_e2e)), decision_client=RoutingDecisionClient(choose_fn=_choose_pick),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "play the audiobook of Dune", turn_id="r3p2a")
                assert "spoken_shelf:Dune" in r1
                assert [n for n, _ in calls] == ["spoken_shelf"]

                calls.clear()
                r2, _ = await _turn_gw(ws, "I really want Dune as an audiobook today", turn_id="r3p2b")
                assert "spoken_shelf:Dune" in r2
                assert [n for n, _ in calls] == ["spoken_shelf"]
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r3_p3_undo_start_error_is_caught_and_logged_without_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """R3 P3: an exception in undo_start is caught, logged without spoken/error text, and does not block replacement."""
    undo_calls: list[str] = []

    def _bad_undo(args: Mapping[str, Any], _c: Any, _res: Any) -> None:
        undo_calls.append(str(args.get("title", "")))
        raise RuntimeError("boom SecretUndoText")

    def _mk(name: str, kind: str, *, undo: Callable[..., Any] | None = None) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"),
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: Offer(f"{name} {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            undo_start=undo,
            kinds=(kind,),
        )

    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((_mk("page_shelf", "ebook", undo=_bad_undo), _mk("spoken_shelf", "audiobook"))),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="ue1")
                assert "page_shelf:Saffron" in r1
                caplog.clear()
                with caplog.at_level(logging.WARNING):
                    r2, _ = await _turn_gw(ws, "no, the audiobook", turn_id="ue2")
                assert "spoken_shelf:Saffron" in r2
                assert undo_calls == ["Saffron"]
                logs = "\n".join(rec.getMessage() for rec in caplog.records)
                assert "page_shelf" in logs and "RuntimeError" in logs
                assert "SecretUndoText" not in logs
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r3_p3_stop_turn_never_uses_stored_offer(tmp_path: Path) -> None:
    """R3 P3: a 'stop' turn clears any pending ask or runner-up offer without running a skill or undo_start."""
    events: list[tuple[str, str]] = []

    def _mk(name: str, kind: str) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (events.append(("run", name)), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: Offer(f"{name} {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            undo_start=lambda _a, _c, _r: events.append(("undo", name)),
            kinds=(kind,),
        )

    # Case 1: pending "ask"
    app_ask, brain_ask, _ = _build_app(
        tmp_path / "ask",
        SkillRegistry((_mk("page_shelf", "ebook"), _mk("spoken_shelf", "audiobook"))),
        decision_client=RoutingDecisionClient(),
    )

    async def _run_ask() -> None:
        await brain_ask.startup()
        try:
            async with _WSSession(app_ask) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Cobalt", turn_id="sa1")
                assert q.endswith("?")
                await _turn_gw(ws, "stop", turn_id="sa2")
                assert events == []
                r3, _ = await _turn_gw(ws, "the ebook", turn_id="sa3")
                assert "page_shelf:Cobalt" not in r3 and events == []
        finally:
            await brain_ask.shutdown()

    asyncio.run(_run_ask())

    # Case 2: pending "runner_up"
    app_ru, brain_ru, _ = _build_app(
        tmp_path / "ru",
        SkillRegistry((_mk("page_shelf", "ebook"), _mk("spoken_shelf", "audiobook"))),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run_ru() -> None:
        await brain_ru.startup()
        try:
            async with _WSSession(app_ru) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="sr1")
                assert "page_shelf:Saffron" in r1
                assert events == [("run", "page_shelf")]
                await _turn_gw(ws, "stop", turn_id="sr2")
                assert events == [("run", "page_shelf")]
                r3, _ = await _turn_gw(ws, "no, the other one", turn_id="sr3")
                assert "spoken_shelf:Saffron" not in r3 and events == [("run", "page_shelf")]
        finally:
            await brain_ru.shutdown()

    asyncio.run(_run_ru())

    # Direct check: a cancel/stop turn with is_stop_command=True MUST return None (not intercept with "Okay.") and clear the store.
    from types import SimpleNamespace
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import run_pending_offers

    st = OfferStore(ttl_s=60.0)
    ok = OfferKey("room-gw", "Vesper", "adult")
    c_eb = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Cobalt"}))
    st.put(ok, "ask", (c_eb,), sentence="listen to Cobalt")
    dec = decide_turn(ceiling="adult", user="Vesper", mode="normal", guest_hint=False)
    fctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
    tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)
    assert run_pending_offers(
        "cancel", registry=SkillRegistry((_mk("page_shelf", "ebook"),)), offer_store=st, offer_key=ok,
        is_stop_command=True, ctx=fctx, decision=dec, mcp=None, still_valid=lambda: True,  # type: ignore[arg-type]
        cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog,
    ) is None
    assert st.peek(ok) is None


def test_r3_p3_may_be_private_when_silent_skill_chosen_in_question(tmp_path: Path) -> None:
    """R3 P3: when a silent skill with may_be_private=True is chosen in the follow-up question, a shared room hides the title."""
    silent_priv = Skill(
        name="private_diary", description="Open personal diary", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)} if _title_from(s) else None,
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"diary:{a['title']}"),
        speak=lambda r: f"Reading {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=None, kinds=("diary",), may_be_private=True,
    )
    public_cat = Skill(
        name="public_shelf", description="Public shelf", examples=("listen to {x}",),
        read_args=lambda s: {"title": _title_from(s)} if _title_from(s) else None,
        run=lambda a, _c: SkillResult(SkillStatus.OK, f"shelf:{a['title']}"),
        speak=lambda r: f"Shelf {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda s, _c: Offer(f"shelf {_title_from(s)}", OfferReason.CATALOGUE, {"title": _title_from(s)}),
        kinds=("shelf",),
    )

    def _choose_group(utterance: str, options: dict[str, str]) -> dict[str, float]:
        if utterance.lower().startswith("listen "):
            gkey = next((k for k in options if k.startswith("group_")), "none")
            return {k: (0.95 if k == gkey else 0.01) for k in options}
        return {k: (0.95 if k == "none" else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry((silent_priv, public_cat)),
        decision_client=RoutingDecisionClient(choose_fn=_choose_group),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Hidden Vault", turn_id="sq1")
                assert q.endswith("?") and "diary" in q.lower() and "shelf" in q.lower()
                r_shared, _ = await _turn_gw(ws, "the diary", turn_id="sq2")
                assert "Hidden Vault" not in r_shared and "diary" in r_shared.lower()

            async with _WSSession(app) as ws:
                assert (await ws.hello("personal-vesper", "pers-tok"))["type"] == "hello.ok"
                qp = await _turn_personal(ws, "listen to Hidden Vault", turn_id="sqp1")
                assert qp.endswith("?")
                r_pers = await _turn_personal(ws, "the diary", turn_id="sqp2")
                assert "Hidden Vault" in r_pers
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r3_p3_undo_start_only_on_success_gets_result_and_respects_time_left(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """R3 P3: undo_start runs only when first start returned OK, receives SkillResult, and is limited to turn remaining_s."""
    from types import SimpleNamespace
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import run_pending_offers

    # 1. Failed and refused first starts MUST NOT trigger undo_start
    async def _run_fail(app: Any, brain: Any, st: SkillStatus, undo_ev: list[Any]) -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                await _turn_gw(ws, "listen to Saffron", turn_id=f"f1-{st.value}")
                r2, _ = await _turn_gw(ws, "no, the audiobook", turn_id=f"f2-{st.value}")
                assert "spoken:Saffron" in r2
                assert undo_ev == [], f"undo_start called after {st}: {undo_ev}"
        finally:
            await brain.shutdown()

    for status in (SkillStatus.FAILED, SkillStatus.REFUSED):
        undo_events: list[Any] = []
        first = Skill(
            name="page_shelf", description="Ebook", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda _a, _c, st=status: SkillResult(st, value="bad", reason="failed"),
            speak=lambda _r: "Nope.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: Offer(f"page {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            undo_start=lambda a, _c, res, ev=undo_events: ev.append((dict(a), res)),
            kinds=("ebook",),
        )
        second = Skill(
            name="spoken_shelf", description="Audiobook", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda _a, _c: SkillResult(SkillStatus.OK, value="spoken:Saffron"),
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            consider=lambda s, _c: Offer(f"spoken {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            kinds=("audiobook",),
        )
        app, brain, _ = _build_app(
            tmp_path / status.value,
            SkillRegistry((first, second)),
            decision_client=RoutingDecisionClient(),
            decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
        )
        asyncio.run(_run_fail(app, brain, status, undo_events))

    # 2. Successful first start passes SkillResult returned by run to undo_start
    seen_undo: list[tuple[dict[str, Any], SkillResult]] = []
    ok_res = SkillResult(SkillStatus.OK, value={"stream_id": "st-42"})
    s_ok = Skill(
        name="page_shelf", description="Ebook", examples=("listen to {x}",),
        read_args=lambda _s: {"title": "Saffron"},
        run=lambda _a, _c: ok_res,
        speak=lambda _r: "Reading Saffron.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda _s, _c: Offer("page Saffron", OfferReason.OWN, {"title": "Saffron"}),
        undo_start=lambda a, _c, res: seen_undo.append((dict(a), res)),
        kinds=("ebook",),
    )
    s_alt = Skill(
        name="spoken_shelf", description="Audiobook", examples=("listen to {x}",),
        read_args=lambda _s: {"title": "Saffron"},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value="spoken:Saffron"),
        speak=lambda r: f"Started {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        consider=lambda _s, _c: Offer("spoken Saffron", OfferReason.OWN, {"title": "Saffron"}),
        kinds=("audiobook",),
    )
    app_ok, brain_ok, _ = _build_app(
        tmp_path / "ok",
        SkillRegistry((s_ok, s_alt)),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"skill_order": ["page_shelf", "spoken_shelf"]},
    )

    async def _run_ok() -> None:
        await brain_ok.startup()
        try:
            async with _WSSession(app_ok) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                await _turn_gw(ws, "listen to Saffron", turn_id="ok1")
                r2, _ = await _turn_gw(ws, "no, the audiobook", turn_id="ok2")
                assert "spoken:Saffron" in r2
                assert seen_undo == [({"title": "Saffron"}, ok_res)]
        finally:
            await brain_ok.shutdown()

    asyncio.run(_run_ok())

    # 3. undo_start is limited to time left in turn (just under succeeds, past limit times out, <= 0 skips)
    finished = threading.Event()
    slow_undo_calls: list[str] = []

    def _slow_undo(_a: Mapping[str, Any], _c: Any, _r: SkillResult) -> None:
        slow_undo_calls.append("called")
        time.sleep(0.04)
        finished.set()

    def _hang_undo(_a: Mapping[str, Any], _c: Any, _r: SkillResult) -> None:
        slow_undo_calls.append("hung")
        time.sleep(1.0)

    def _make_store(undo_fn: Callable[..., Any]) -> tuple[SkillRegistry, OfferStore, OfferKey, Any, Any, Any]:
        p = Skill(
            name="page_shelf", description="Ebook", examples=("listen to {x}",),
            read_args=lambda _s: {"title": "Saffron"}, run=lambda _a, _c: ok_res,
            speak=lambda _r: "Reading.", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, undo_start=undo_fn, kinds=("ebook",),
        )
        a = Skill(
            name="spoken_shelf", description="Audiobook", examples=("listen to {x}",),
            read_args=lambda _s: {"title": "Saffron"}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "au"),
            speak=lambda _r: "Playing.", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, kinds=("audiobook",),
        )
        store = OfferStore(ttl_s=60.0)
        okey = OfferKey("room-gw", "Vesper", "adult")
        eb_item = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Saffron"}),
                              started_args={"title": "Saffron"}, started_result=ok_res)
        au_item = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("a", OfferReason.OWN, {"title": "Saffron"}))
        store.put(okey, "runner_up", (au_item,), sentence="listen to Saffron", started=eb_item)
        dec = decide_turn(ceiling="adult", user="Vesper", mode="normal", guest_hint=False)
        fake_ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
        tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)
        return SkillRegistry((p, a)), store, okey, dec, fake_ctx, tlog

    # Just under limit (0.04s undo with 0.25s left) completes
    reg, st, ok, dec, fctx, tlog = _make_store(_slow_undo)
    run_pending_offers(
        "no, the audiobook", registry=reg, offer_store=st, offer_key=ok, ctx=fctx, decision=dec,
        mcp=None, still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog, remaining_s=0.25,
    )
    assert finished.is_set()

    # Past limit (1.0s undo with 0.08s left) returns promptly and logs timeout
    caplog.clear()
    reg, st, ok, dec, fctx, tlog = _make_store(_hang_undo)
    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING):
        rep = run_pending_offers(
            "no, the audiobook", registry=reg, offer_store=st, offer_key=ok, ctx=fctx, decision=dec,
            mcp=None, still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog, remaining_s=0.08,
        )
    elapsed = time.monotonic() - t0
    assert rep == "Playing." and elapsed < 0.35
    assert "timed out" in "\n".join(r.getMessage() for r in caplog.records)

    # No time left (remaining_s=0.0) skips undo_start altogether
    skipped: list[str] = []
    reg, st, ok, dec, fctx, tlog = _make_store(lambda _a, _c, _r: skipped.append("ran"))
    run_pending_offers(
        "no, the audiobook", registry=reg, offer_store=st, offer_key=ok, ctx=fctx, decision=dec,
        mcp=None, still_valid=lambda: True, cancel=CancelHandle(), on_tool=lambda _r: None, turn_log=tlog, remaining_s=0.0,
    )
    assert skipped == []


# ------------------------------------------------------------------ Round 4


def test_r4_p2_kind_word_whole_sentence_and_title_words(tmp_path: Path) -> None:
    """R4 P2: whole-word kind matching (case-insensitive for non-title_words), lowercase title_words left alone, one unified rule."""
    from household.skill_offers import match_direct_skill

    spoken, reader, _ = _make_media_pair(
        spoken_catalog={"dune": (OfferReason.OWN, False)},
        reader_catalog={"dune": (OfferReason.IN_PROGRESS, False)},
    )
    book = Skill(
        name="book_shelf", description="Read a book", examples=("play {x}", "listen to {x}"),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"book:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("book",),
    )
    story = Skill(
        name="story_shelf", description="Tell a story", examples=("play {x}",),
        read_args=lambda s: {"title": _title_from(s)}, run=lambda a, _c: SkillResult(SkillStatus.OK, f"story:{a['title']}"),
        speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("story",),
    )
    skills = (spoken, reader, book, story)

    audiobook_reqs = (
        "play me the audiobook Dune",
        "can I listen to the audiobook Dune",
        "I want the audiobook Dune",
        "okay, play the audiobook Dune",
        "play the new audiobook Dune",
        "play the Dune audiobook from the beginning",
        "play me the audiobook Dune again",
        "play the Dune audiobook now",
        "play the audiobook Dune upstairs",
        "Play the Dune Audiobook.",
        "Audiobook Dune",
    )
    for req in audiobook_reqs:
        hit = match_direct_skill(req, skills)
        assert hit is not None and hit.name == "spoken_shelf", f"expected spoken_shelf for {req!r}, got {hit}"

    for title_req in (
        "play the jungle book",
        "listen to The Book Thief",  # R5: lowercase "the book thief" matches "<det> <title_word> <word>" just like "the song dune"
        "play toy story",
    ):
        assert match_direct_skill(title_req, skills) is None, f"lowercase title falsely matched: {title_req!r}"

    # End-to-end: every phrasing picks spoken_shelf whether the router picks group, spoken_shelf, or page_shelf.
    calls: list[tuple[str, str]] = []

    def _mk(name: str, kind: str, reason: OfferReason) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("play {x}", "listen to {x}"),
            read_args=lambda _s: {"title": "Dune"},
            run=lambda a, _c: SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"),
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            changes=True,
            consider=lambda s, _c: (calls.append((name, s)), Offer(f"{name} Dune", reason, {"title": "Dune"}))[1],
            kinds=(kind,),
        )

    sp_e2e = _mk("spoken_shelf", "audiobook", OfferReason.OWN)
    pg_e2e = _mk("page_shelf", "ebook", OfferReason.IN_PROGRESS)
    route_target = {"mode": "group"}

    def _choose(_u: str, options: dict[str, str]) -> dict[str, float]:
        t = next((k for k in options if k.startswith("group_")), "none") if route_target["mode"] == "group" else route_target["mode"]
        return {k: (0.95 if k == t else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((sp_e2e, pg_e2e)), decision_client=RoutingDecisionClient(choose_fn=_choose),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                for mode in ("group", "spoken_shelf", "page_shelf"):
                    route_target["mode"] = mode
                    for i, req in enumerate(audiobook_reqs):
                        calls.clear()
                        rep, _ = await _turn_gw(ws, req, turn_id=f"r4k-{mode}-{i}")
                        assert "spoken_shelf:Dune" in rep, f"{mode} / {req!r} -> {rep!r}"
                        assert [n for n, _ in calls] == ["spoken_shelf"], f"{mode} / {req!r} considered {calls}"
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r4_p2_negation_in_first_request_and_follow_up(tmp_path: Path) -> None:
    """R4 P2: negated kind words do not count and exclude that skill from candidates; comma after 'no' ends negation."""
    from household.skill_offers import match_direct_skill

    spoken, reader, _ = _make_media_pair()
    for neg_req in (
        "play dune, not the audiobook",
        "play dune, no audiobook",
        "I don't want the audiobook, play Dune",
        "I do not want an audiobook, play Dune",
        "play dune instead of the audiobook",
        "play dune rather than the audiobook",
        "play dune without the audiobook",
    ):
        assert match_direct_skill(neg_req, (spoken, reader)) is None, f"negated matched: {neg_req!r}"

    # R5: "no" anywhere in the sentence is a refusal word; match_direct_skill names NO skill (comma no longer ends refusal).
    assert match_direct_skill("No, the audiobook", (spoken, reader)) is None

    # End-to-end: (1) follow-ups after audiobook started; (2) first request "play dune, not the audiobook" even when router names audiobook;
    # (3) "No, the audiobook" after ebook started DOES switch to audiobook.
    events: list[tuple[str, str]] = []

    def _mk(name: str, kind: str, reason: OfferReason) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}", "play {x}"),
            read_args=lambda _s: {"title": "Dune"},
            run=lambda a, _c: (events.append(("run", name)), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            changes=True,
            consider=lambda _s, _c: (events.append(("consider", name)), Offer(f"{name} Dune", reason, {"title": "Dune"}))[1],
            undo_start=lambda _a, _c, _r: events.append(("undo", name)),
            kinds=(kind,),
        )

    sp = _mk("spoken_shelf", "audiobook", OfferReason.IN_PROGRESS)
    pg = _mk("page_shelf", "ebook", OfferReason.OWN)
    route_target = {"mode": "group"}

    def _choose(_u: str, options: dict[str, str]) -> dict[str, float]:
        t = next((k for k in options if k.startswith("group_")), "none") if route_target["mode"] == "group" else route_target["mode"]
        return {k: (0.95 if k == t else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path / "neg", SkillRegistry((sp, pg)), decision_client=RoutingDecisionClient(choose_fn=_choose),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")

                # R5: only the whole short sentence "no, not the audiobook" answers the runner-up and switches.
                route_target["mode"] = "group"
                events.clear()
                r1, _ = await _turn_gw(ws, "listen to Dune", turn_id="n1-0")
                assert "spoken_shelf:Dune" in r1
                r2, _ = await _turn_gw(ws, "no, not the audiobook", turn_id="n2-0")
                assert "page_shelf:Dune" in r2
                assert ("undo", "spoken_shelf") in events

                # R6: longer sentences with refusal are NEW requests -> clear runner-up, run nothing, store nothing, hand to chat model.
                key = OfferKey("room-gw", "Vesper", "adult")
                for idx, followup in enumerate((
                    "no, play Dune, not the audiobook",
                    "I don't want the audiobook, play Dune",
                ), start=1):
                    route_target["mode"] = "group"
                    events.clear()
                    r1, _ = await _turn_gw(ws, "listen to Dune", turn_id=f"n1-{idx}")
                    assert "spoken_shelf:Dune" in r1
                    events.clear()
                    r2, _ = await _turn_gw(ws, followup, turn_id=f"n2-{idx}")
                    assert f"local heard: {followup}" in r2, f"{followup!r} -> {r2!r}"
                    assert events == [] and brain._offer_store.peek(key) is None, f"{followup!r} ran {events}"

                # R6: first request "play dune, not the audiobook" with group OR member pick runs nothing, stores nothing, hands to chat model.
                for mode in ("group", "spoken_shelf"):
                    route_target["mode"] = mode
                    events.clear()
                    rep, _ = await _turn_gw(ws, "play dune, not the audiobook", turn_id=f"nf-{mode}")
                    assert "local heard: play dune, not the audiobook" in rep, f"{mode} -> {rep!r}"
                    assert events == [] and brain._offer_store.peek(key) is None, f"unexpected events under {mode}: {events}"

                # "No, the audiobook" after ebook started (with audiobook as runner-up) DOES say audiobook.
                route_target["mode"] = "group"
                events.clear()
                r_au0, _ = await _turn_gw(ws, "listen to Dune", turn_id="nc0")
                assert "spoken_shelf:Dune" in r_au0
                r_eb, _ = await _turn_gw(ws, "no, not the audiobook", turn_id="nc1")
                assert "page_shelf:Dune" in r_eb
                r_au, _ = await _turn_gw(ws, "No, the audiobook", turn_id="nc2")
                assert "spoken_shelf:Dune" in r_au
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r4_p2_perhaps_the_tv_refuses_offers_and_does_not_store(tmp_path: Path) -> None:
    """R4 P2: on a perhaps_the_tv turn, nothing starts via any answer shape (changes=False AND True), nothing is stored, and a known voice's offer stays open."""
    from types import SimpleNamespace
    from onmysayso_protocol import messages as proto
    from household.brain import HouseholdBrain
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import run_pending_offers

    from onmysayso_voice.speakerid.access import PROFILES
    from household.gateway import SlotState, SlotView
    # Direct unit test: run_pending_offers refuses when decision.perhaps_the_tv is True even for changes=False.
    dec_tv = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False,
        speaker=SlotView("@vesper:example.org", SlotState.IDENTIFIED, "Vesper", "adult", PROFILES["adult"]),
        playing=True, turn_source="wake", voice_recognized=False,
    )
    assert dec_tv.perhaps_the_tv is True
    for changes_flag in (False, True):
        ran: list[str] = []
        sk = Skill(
            name="spoken_shelf", description="Audio", examples=("listen to {x}",),
            read_args=lambda _s: {"title": "Cobalt"},
            run=lambda _a, _c, r=ran: (r.append("ran"), SkillResult(SkillStatus.OK, "ok"))[1],
            speak=lambda _r: "Started.", cap=Cap.LOCAL_ANSWER, egress=False,
            allow_private=True, allow_guest=True, allow_child=True, changes=changes_flag, kinds=("audiobook",),
        )
        st = OfferStore(ttl_s=60.0)
        ok = OfferKey("room-gw", "Vesper", "adult")
        item = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("s", OfferReason.OWN, {"title": "Cobalt"}))
        st.put(ok, "ask", (item,), sentence="listen to Cobalt")
        tlog = SimpleNamespace(ms={}, route={}, offered_tools=frozenset(), facts=None, running=None, acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None)
        fake_ctx = SimpleNamespace(assistant=SimpleNamespace(mcp=None), outside=TurnOutside())
        rep = run_pending_offers(
            "yes", registry=SkillRegistry((sk,)), offer_store=st, offer_key=ok, ctx=fake_ctx,
            decision=dec_tv, mcp=None, still_valid=lambda: True, cancel=CancelHandle(),  # type: ignore[arg-type]
            on_tool=lambda _r: None, turn_log=tlog,
        )
        assert rep is None and ran == [] and st.peek(ok) is not None

    # End-to-end via HouseholdBrain.reply for BOTH changes=False and changes=True
    for changes_flag in (False, True):
        runs: list[str] = []

        def _mk_pair(name: str, kind: str, *, cf: bool = changes_flag, log_runs: list[str] = runs) -> Skill:
            return Skill(
                name=name, description=f"Handle {kind}", examples=("listen to {x}", "play {x}"),
                read_args=lambda _s: {"title": "Tied"},
                run=lambda a, _c, n=name, lr=log_runs: (lr.append(n), SkillResult(SkillStatus.OK, f"{n}:{a.get('title', '')}"))[1],
                speak=lambda r: f"Started {r.value}.",
                cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
                changes=cf,
                consider=lambda _s, _c, n=name: Offer(f"{n} Tied", OfferReason.OWN, {"title": "Tied"}),
                kinds=(kind,),
            )

        raw = {
            "version": 1,
            "state_dir": str(tmp_path / f"tv-{changes_flag}"),
            "turn_deadline_s": 5.0,
            "time_scale": 1.0,
            "gateway": {"attested_adult_caps": "all_but_high_harm", "demote_below": 0.15, "demote_after_consecutive": 2},
            "devices": [{
                "device_id": "room-gw",
                "token_sha256": _sha("gw-tok"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {"@vesper:example.org": {"person": "Vesper", "ceiling": "adult"}},
            }],
            "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
            "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
            "decisions": {"router": "auto", "routes": []},
        }
        hh = parse_config(raw)
        dev = hh.web_devices()["room-gw"]
        dc = RoutingDecisionClient()
        brain = HouseholdBrain(
            hh, skills=SkillRegistry((_mk_pair("spoken_shelf", "audiobook"), _mk_pair("page_shelf", "ebook"))),
            decision_client=dc, local_decision_client=dc,
        )
        brain._local_llm = FakeLLM()  # type: ignore[assignment]

        class _Conn:
            room = "den"
            def __init__(self) -> None:
                self.sent: list[Any] = []
            async def send_msg(self, _m: Any) -> None:
                pass

        conn = _Conn()

        async def _send(
            turn_id: str, text: str, *, turn_source: str | None, playing: bool, recognized: bool,
            b: HouseholdBrain = brain, c: _Conn = conn, d: Any = dev,
        ) -> str:
            voice = (
                proto.SpeakerVoice("voice") if recognized else proto.SpeakerVoice("none", why="not_alike")
            ) if turn_source is not None else None
            out: list[str] = []
            async for piece in b.reply(
                conn=c, device=d, turn_id=turn_id, text=text, mode="normal", guest=False, child=False,  # type: ignore[arg-type]
                speaker=proto.TurnSpeaker(account="@vesper:example.org", voice=voice),
                turn_source=turn_source, playing=playing,
            ):
                out.append(str(piece))
            return "".join(out)

        async def _run_tv(
            cf: bool = changes_flag, log_runs: list[str] = runs,
            b: HouseholdBrain = brain, c: _Conn = conn, d: Any = dev, send_fn: Callable[..., Any] = _send,
        ) -> None:
            await b.startup()
            try:
                await b.on_speaker_message(d, c, proto.SpeakerIdentify(account="@vesper:example.org", score=0.9, method="voice"))  # type: ignore[arg-type]
                # 1. TV turn asks (tied) -> must NOT store any question; TV follow-ups start NOTHING.
                await send_fn("tv-ask", "listen to Tied", turn_source="wake", playing=True, recognized=False)
                assert not b._offer_store._entries, f"TV turn stored offer: {b._offer_store._entries}"
                for i, ans in enumerate(("yes", "okay", "the ebook", "the first one", "the other one", "no, the audiobook")):
                    rep = await send_fn(f"tv-ans-{i}", ans, turn_source="followup", playing=True, recognized=False)
                    assert "spoken_shelf:" not in rep and "page_shelf:" not in rep and log_runs == [], f"changes={cf} {ans!r} -> {rep!r}"

                # 2. Known voice stores a question; intervening TV turn starts nothing AND leaves known voice's offer open.
                q = await send_fn("v-ask", "listen to Tied", turn_source="wake", playing=True, recognized=True)
                assert q == "The audiobook or the ebook?", repr(q)
                tv_mid = await send_fn("tv-mid", "the ebook", turn_source="followup", playing=True, recognized=False)
                assert "page_shelf:" not in tv_mid and log_runs == []
                assert b._offer_store.peek(OfferKey("room-gw", "Vesper", "adult")) is not None

                # 3. Recognized voice CAN answer it; button press (turn_source=None) CAN answer a fresh one!
                r_rec = await send_fn("v-ans", "the ebook", turn_source="followup", playing=True, recognized=True)
                assert "page_shelf:Tied" in r_rec and log_runs == ["page_shelf"]
                log_runs.clear()
                q_btn = await send_fn("b-ask", "listen to Tied", turn_source=None, playing=True, recognized=False)
                assert q_btn == "The audiobook or the ebook?", repr(q_btn)
                r_btn = await send_fn("b-ans", "the audiobook", turn_source=None, playing=True, recognized=False)
                assert "spoken_shelf:Tied" in r_btn and log_runs == ["spoken_shelf"]
            finally:
                await b.shutdown()

        asyncio.run(_run_tv())


def test_r4_exempt_ringing_turn_does_not_use_or_start_offer(tmp_path: Path) -> None:
    """R4 Item 4: while a timer is ringing (exempt turn), even 'yes' or 'no, the other one' must not start or use the stored offer."""
    events: list[tuple[str, str]] = []

    def _mk(name: str, kind: str, reason: OfferReason) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda _s: {"title": "Close"},
            run=lambda a, _c: (events.append(("run", name)), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
            changes=True,
            consider=lambda _s, _c: Offer(f"{name} Close", reason, {"title": "Close"}),
            undo_start=lambda _a, _c, _r: events.append(("undo", name)),
            kinds=(kind,),
        )

    # Case 1: pending ask + ringing + "yes" (is_stop("yes") is False, _addr_exempt is True!)
    app_ask, brain_ask, _ = _build_app(
        tmp_path / "ring-ask",
        SkillRegistry((_mk("spoken_shelf", "audiobook", OfferReason.SIMILAR), _mk("page_shelf", "ebook", OfferReason.SIMILAR))),
        decision_client=RoutingDecisionClient(),
    )

    async def _run_ask() -> None:
        await brain_ask.startup()
        try:
            async with _WSSession(app_ask) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q, _ = await _turn_gw(ws, "listen to Close", turn_id="ra1")
                assert q.endswith("?")
                brain_ask._alerts["room-gw"] = time.monotonic()
                events.clear()
                r_ring, _ = await _turn_gw(ws, "yes", turn_id="ra2", turn_source="followup")
                brain_ask._alerts.pop("room-gw", None)
                assert "spoken_shelf:" not in r_ring and "page_shelf:" not in r_ring and events == []
                r_after, _ = await _turn_gw(ws, "yes", turn_id="ra3", turn_source="followup")
                assert "spoken_shelf:" not in r_after and "page_shelf:" not in r_after and events == []
        finally:
            await brain_ask.shutdown()

    asyncio.run(_run_ask())

    # Case 2: pending runner_up + ringing + "no, the other one"
    app_ru, brain_ru, _ = _build_app(
        tmp_path / "ring-ru",
        SkillRegistry((_mk("spoken_shelf", "audiobook", OfferReason.OWN), _mk("page_shelf", "ebook", OfferReason.OWN))),
        decision_client=RoutingDecisionClient(),
        decisions_cfg={"skill_order": ["spoken_shelf", "page_shelf"]},
    )

    async def _run_ru() -> None:
        await brain_ru.startup()
        try:
            async with _WSSession(app_ru) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Close", turn_id="rr1")
                assert "spoken_shelf:Close" in r1
                brain_ru._alerts["room-gw"] = time.monotonic()
                events.clear()
                r_ring, _ = await _turn_gw(ws, "no, the other one", turn_id="rr2", turn_source="followup")
                brain_ru._alerts.pop("room-gw", None)
                assert "page_shelf:" not in r_ring and events == []
        finally:
            await brain_ru.shutdown()

    asyncio.run(_run_ru())


# ------------------------------------------------------------------ Round 5


def test_r5_p2_refusal_words_ask_in_group_and_skip_when_no_kind_or_no_group(tmp_path: Path) -> None:
    """R5 P2(1): refusal anywhere + group kind word asks group kinds (never starts, no consider); no kind word or ungrouped skill is unchanged."""
    from household.skill_offers import has_refusal, match_kind_words

    def _mk_music_pair(events: list[tuple[str, str]]) -> tuple[Skill, Skill]:
        music = Skill(
            name="tune_box", description="Play music", examples=("play {x}", "listen to {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (events.append(("run", "tune_box")), SkillResult(SkillStatus.OK, f"tune_box:{a.get('title', '')}"))[1],
            speak=lambda r: f"Playing {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            consider=lambda s, _c: (events.append(("consider", "tune_box")), Offer(f"music {_title_from(s)}", OfferReason.IN_PROGRESS, {"title": _title_from(s)}))[1],
            kinds=("music", "song"),
        )
        spoken = Skill(
            name="spoken_shelf", description="Play audiobook", examples=("play {x}", "listen to {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (events.append(("run", "spoken_shelf")), SkillResult(SkillStatus.OK, f"spoken_shelf:{a.get('title', '')}"))[1],
            speak=lambda r: f"Playing {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            consider=lambda s, _c: (events.append(("consider", "spoken_shelf")), Offer(f"audio {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}))[1],
            kinds=("audiobook",),
        )
        return music, spoken

    pair_events: list[tuple[str, str]] = []
    music, spoken = _mk_music_pair(pair_events)
    refusals = (
        "play dune, not the audiobook",
        "play no audiobook",
        "I don't want the audiobook",
        "I do not want the audiobook",
        "I didn't ask for the audiobook",
        "I did not ask for the audiobook",
        "play dune without the music",
        "never play the audiobook",
        "nothing like the audiobook",
        "play anything but the audiobook",
        "play dune, but not the music",
        "play dune instead of the audiobook",
        "play dune rather than the music",
        "no more music",
        "dont play the audiobook",
        "didnt want the audiobook",
        "No, the audiobook",
    )
    for text in refusals:
        assert has_refusal(text), f"missing refusal in {text!r}"
        assert match_kind_words(text, (music, spoken)) is None, f"refusal named skill for {text!r}"
        assert match_kind_words(text, (music, spoken), router_pick=music) is None, f"refusal trusted pick for {text!r}"

    for plain in ("play notice", "play note", "play another song", "play know", "play now"):
        assert not has_refusal(plain), f"false refusal in {plain!r}"

    # End-to-end: refused kind inside a group asks "The music or the audiobook?" for group OR member pick.
    solo_events: list[str] = []
    solo = Skill(
        name="trivia_box", description="Answer trivia", examples=("quiz me on {x}",),
        read_args=lambda s: {"topic": s},
        run=lambda a, _c: (solo_events.append(a["topic"]), SkillResult(SkillStatus.OK, "quiz_started"))[1],
        speak=lambda _r: "Quiz started.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        kinds=("trivia",),
    )
    route_target = {"mode": "group"}

    def _choose(u: str, options: dict[str, str]) -> dict[str, float]:
        if "trivia" in u.lower():
            t = "trivia_box"
        elif route_target["mode"] == "group":
            t = next((k for k in options if k.startswith("group_")), "none")
        else:
            t = route_target["mode"]
        return {k: (0.95 if k == t else 0.01) for k in options}

    app, brain, _ = _build_app(
        tmp_path, SkillRegistry((music, spoken, solo)), decision_client=RoutingDecisionClient(choose_fn=_choose),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                key = OfferKey("room-gw", "Vesper", "adult")
                for mode in ("group", "tune_box", "spoken_shelf"):
                    route_target["mode"] = mode
                    for i, req in enumerate(("play dune, not the audiobook", "I don't want the music, play dune", "play dune instead of the audiobook")):
                        pair_events.clear()
                        rep, _ = await _turn_gw(ws, req, turn_id=f"r5r-{mode}-{i}")
                        assert f"local heard: {req}" in rep, f"{mode} / {req!r} -> {rep!r}"
                        assert pair_events == [] and brain._offer_store.peek(key) is None, f"{mode} / {req!r} ran {pair_events}"

                # Refusal word with NO kind word in sentence: proceeds as without a refusal (runs consider & picks strongest offer).
                route_target["mode"] = "group"
                for i, song in enumerate(("play no surprises", "don't stop believin")):
                    pair_events.clear()
                    rep, _ = await _turn_gw(ws, song, turn_id=f"r5nk-{i}")
                    assert rep != "The music or the audiobook?"
                    assert "tune_box:" in rep
                    assert ("consider", "tune_box") in pair_events and ("consider", "spoken_shelf") in pair_events

                # Ungrouped skill: refusal check removed -> unchanged from main.
                solo_events.clear()
                rep_solo, _ = await _turn_gw(ws, "don't play trivia", turn_id="r5solo")
                assert rep_solo == "Quiz started." and solo_events == ["don't play trivia"]
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r5_p2_pending_offer_strict_whole_short_sentence_only(tmp_path: Path) -> None:
    """R5 P2(2): match_pending_offer accepts only whole short sentences; anything more clears the stored offer and routes as a new request."""
    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("s", OfferReason.OWN, {"title": "Saffron"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Saffron"}))
    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0)
    ru1 = PendingOffers("runner_up", (c_ebook,), 9999.0, started=c_audio)

    # Accepted whole short sentences
    assert match_pending_offer("the audiobook", ask2)[0] == "run"
    assert match_pending_offer("audiobook please", ask2)[0] == "run"
    assert match_pending_offer("no, the ebook", ru1)[0] == "run"
    assert match_pending_offer("no the ebook", ru1)[0] == "run"
    assert match_pending_offer("not the audiobook", ask2)[1] == c_ebook
    assert match_pending_offer("no, not the audiobook", ask2)[1] == c_ebook
    assert match_pending_offer("not the audiobook", ru1)[1] == c_ebook
    assert match_pending_offer("no, not the audiobook", ru1)[1] == c_ebook
    assert match_pending_offer("the other one", ask2)[1] == c_ebook
    assert match_pending_offer("the other one", ru1)[1] == c_ebook

    # Entry-only refusal re-asks without the refused kind
    assert match_pending_offer("don't play the audiobook", ask2) == ("ask", None, (c_ebook,))
    assert match_pending_offer("don't play the audiobook", ru1) == ("ask", None, (c_ebook,))

    # Anything more is a NEW request
    for new_req in (
        "play cobalt, not the audiobook",
        "play the song cobalt not the audiobook",
        "is there no audiobook of cobalt",
        "no, play Dune, not the audiobook",
        "I don't want the audiobook, play Dune",
    ):
        for pending in (ask2, ru1):
            assert match_pending_offer(new_req, pending) == ("none", None, ()), f"{new_req!r} matched in {pending.mode}"

    # End-to-end: after runner-up, saying "play cobalt, not the audiobook" clears runner-up, starts nothing, stores nothing, and hands off to chat model.
    events: list[tuple[str, str]] = []
    spoken = Skill(
        name="spoken_shelf", description="Audiobook", examples=("listen to {x}", "play {x}"),
        read_args=lambda s: {"title": _title_from(s)},
        run=lambda a, _c: (events.append(("run", str(a.get("title", "")))), SkillResult(SkillStatus.OK, f"spoken:{a.get('title', '')}"))[1],
        speak=lambda r: f"Playing {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
        consider=lambda s, _c: Offer(f"audio {_title_from(s)}", OfferReason.IN_PROGRESS, {"title": _title_from(s)}),
        undo_start=lambda _a, _c, _r: events.append(("undo", "spoken_shelf")),
        kinds=("audiobook",),
    )
    ebook = Skill(
        name="page_shelf", description="Ebook", examples=("listen to {x}", "play {x}"),
        read_args=lambda s: {"title": _title_from(s)},
        run=lambda a, _c: (events.append(("run", str(a.get("title", "")))), SkillResult(SkillStatus.OK, f"ebook:{a.get('title', '')}"))[1],
        speak=lambda r: f"Reading {r.value}.",
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
        consider=lambda s, _c: Offer(f"ebook {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
        kinds=("ebook",),
    )
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, ebook)), decision_client=RoutingDecisionClient())

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to Saffron", turn_id="p1")
                assert "spoken:Saffron" in r1
                events.clear()
                r2, _ = await _turn_gw(ws, "play cobalt, not the audiobook", turn_id="p2")
                assert "local heard: play cobalt, not the audiobook" in r2
                assert events == [] and brain._offer_store.peek(OfferKey("room-gw", "Vesper", "adult")) is None
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r5_p2_router_pick_with_own_kind_and_group_title_word_rule(tmp_path: Path) -> None:
    """R5 P2(3): router pick stands with own kind (any case, title word or not) if no other kind and no refusal; group uses lowercase det+title_word unless of/for."""
    from household.skill_offers import match_kind_words

    calls: list[str] = []

    def _mk(name: str, kinds: tuple[str, ...], reason: OfferReason) -> Skill:
        return Skill(
            name=name, description=f"Handle {name}", examples=("play {x}", "listen to {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"),
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            consider=lambda s, _c: (calls.append(name), Offer(f"{name} {_title_from(s)}", reason, {"title": _title_from(s)}))[1],
            kinds=kinds,
        )

    music = _mk("tune_box", ("music", "song"), OfferReason.OWN)
    spoken = _mk("spoken_shelf", ("audiobook",), OfferReason.IN_PROGRESS)
    book = _mk("book_shelf", ("book",), OfferReason.OWN)
    story = _mk("story_shelf", ("story",), OfferReason.OWN)
    skills = (music, spoken, book, story)

    # Router named music: own kind (title word or not, any case) stands if no other kind and no refusal.
    for req in ("play the song dune", "i want the song dune", "play the dune song", "play dune music", "play the Song Dune"):
        assert match_kind_words(req, skills, router_pick=music) is music, f"router pick failed for {req!r}"
    # Another skill's kind present -> undecided
    assert match_kind_words("play the dune song audiobook", skills, router_pick=music) is None
    # Group named: lowercase title_word directly after the/a/an/my counts unless "of" or "for" follows.
    assert match_kind_words("play the song dune", skills) is music
    for undecided in (
        "play a song of ice and fire",
        "play the music for airports",
        "play the jungle book",
        "play toy story",
        "play the Song dune",
    ):
        assert match_kind_words(undecided, skills) is None, f"group falsely decided {undecided!r}"

    route_target = {"mode": "tune_box"}

    def _choose(_u: str, options: dict[str, str]) -> dict[str, float]:
        t = next((k for k in options if k.startswith("group_")), "none") if route_target["mode"] == "group" else route_target["mode"]
        return {k: (0.95 if k == t else 0.01) for k in options}

    app, brain, _ = _build_app(tmp_path, SkillRegistry((music, spoken)), decision_client=RoutingDecisionClient(choose_fn=_choose))

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                route_target["mode"] = "tune_box"
                for i, req in enumerate(("play the song dune", "i want the song dune", "play the dune song", "play dune music")):
                    calls.clear()
                    rep, _ = await _turn_gw(ws, req, turn_id=f"r5m-{i}")
                    assert "tune_box:" in rep and calls == ["tune_box"], f"{req!r} -> {rep!r}, calls={calls}"

                route_target["mode"] = "group"
                calls.clear()
                rep_grp, _ = await _turn_gw(ws, "play the song dune", turn_id="r5g-ok")
                assert "tune_box:" in rep_grp and calls == ["tune_box"]
                for i, req in enumerate(("play a song of ice and fire", "play the music for airports")):
                    calls.clear()
                    rep_u, _ = await _turn_gw(ws, req, turn_id=f"r5g-no-{i}")
                    assert "spoken_shelf:" in rep_u and set(calls) == {"tune_box", "spoken_shelf"}
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r5_tv_turn_keeps_offer_open_even_on_unrelated_turn(tmp_path: Path) -> None:
    """R5(4): an intervening perhaps_the_tv turn (unrelated or kind word) never clears a recognized voice's kept offer."""
    from onmysayso_protocol import messages as proto
    from household.brain import HouseholdBrain

    runs: list[str] = []

    def _mk(name: str, kind: str) -> Skill:
        return Skill(
            name=name, description=f"Handle {kind}", examples=("listen to {x}",),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (runs.append(name), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            consider=lambda s, _c: Offer(f"{name} {_title_from(s)}", OfferReason.OWN, {"title": _title_from(s)}),
            kinds=(kind,),
        )

    raw = {
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 5.0, "time_scale": 1.0,
        "gateway": {"attested_adult_caps": "all_but_high_harm", "demote_below": 0.15, "demote_after_consecutive": 2},
        "devices": [{"device_id": "room-gw", "token_sha256": _sha("gw-tok"), "user": None, "ceiling": "unknown",
                     "gateway": True, "attested_accounts": {"@vesper:example.org": {"person": "Vesper", "ceiling": "adult"}}}],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
        "decisions": {"router": "auto", "routes": []},
    }
    hh = parse_config(raw)
    dev = hh.web_devices()["room-gw"]
    dc = RoutingDecisionClient()
    brain = HouseholdBrain(hh, skills=SkillRegistry((_mk("spoken_shelf", "audiobook"), _mk("page_shelf", "ebook"))),
                           decision_client=dc, local_decision_client=dc)
    brain._local_llm = FakeLLM()  # type: ignore[assignment]

    class _Conn:
        room = "den"
        async def send_msg(self, _m: Any) -> None:
            pass

    conn = _Conn()

    async def _send(turn_id: str, text: str, *, recognized: bool, turn_source: str = "followup") -> str:
        voice = proto.SpeakerVoice("voice") if recognized else proto.SpeakerVoice("none", why="not_alike")
        out: list[str] = []
        async for piece in brain.reply(
            conn=conn, device=dev, turn_id=turn_id, text=text, mode="normal", guest=False, child=False,  # type: ignore[arg-type]
            speaker=proto.TurnSpeaker(account="@vesper:example.org", voice=voice),
            turn_source=turn_source, playing=True,
        ):
            out.append(str(piece))
        return "".join(out)

    async def _run() -> None:
        await brain.startup()
        try:
            # 1. Unknown button press stores offer; intervening TV turn (SAME OfferKey!) leaves it open; non-TV turn clears it.
            q_btn = "".join([str(p) async for p in brain.reply(
                conn=conn, device=dev, turn_id="b1", text="listen to Tied", mode="normal", guest=False, child=False,  # type: ignore[arg-type]
                speaker=None, turn_source=None, playing=True,
            )])
            assert "The audiobook or the ebook?" in q_btn
            assert len(brain._offer_store._entries) == 1
            btn_key = next(iter(brain._offer_store._entries))
            # TV turn with the exact same speaker=None/unknown+guest OfferKey hits brain.py's finally guard.
            out_tv: list[str] = []
            async for piece in brain.reply(
                conn=conn, device=dev, turn_id="b2", text="tell me a joke about clouds", mode="normal", guest=False, child=False,  # type: ignore[arg-type]
                speaker=None, turn_source="followup", playing=True,
            ):
                out_tv.append(str(piece))
            assert brain._offer_store.peek(btn_key) is not None and runs == []
            # Non-TV button press on the same key DOES clear the kept offer.
            async for _piece in brain.reply(
                conn=conn, device=dev, turn_id="b3", text="tell me a joke about clouds", mode="normal", guest=False, child=False,  # type: ignore[arg-type]
                speaker=None, turn_source=None, playing=True,
            ):
                pass
            assert brain._offer_store.peek(btn_key) is None and runs == []

            # 2. Recognized voice stores offer; intervening TV turn starts nothing and keeps it open.
            await brain.on_speaker_message(dev, conn, proto.SpeakerIdentify(account="@vesper:example.org", score=0.9, method="voice"))  # type: ignore[arg-type]
            q = await _send("t1", "listen to Tied", recognized=True, turn_source="wake")
            assert q == "The audiobook or the ebook?"
            key = OfferKey("room-gw", "Vesper", "adult")
            await _send("t2", "tell me a joke about clouds", recognized=False)
            assert brain._offer_store.peek(key) is not None and runs == []
            ans = await _send("t3", "the ebook", recognized=True)
            assert "page_shelf:Tied" in ans and runs == ["page_shelf"]
        finally:
            await brain.shutdown()

    asyncio.run(_run())


# ------------------------------------------------------------------ Round 6


def test_r6_p2_refusal_keeps_open_entry_and_hands_new_request_to_chat(tmp_path: Path) -> None:
    """R6 P2(1): open-entry refusal keeps original sentence/offers and re-asks without refused kind; new refusal+kind returns None to chat model."""
    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook", "spoken book"), Offer("spoken_shelf Dune", OfferReason.OWN, {"title": "Dune"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook", "e-book"), Offer("page_shelf Dune", OfferReason.OWN, {"title": "Dune"}))
    c_music = StoredOffer("tune_box", "music", ("music", "song"), Offer("tune_box Dune", OfferReason.OWN, {"title": "Dune"}))

    ask1 = PendingOffers("ask", (c_audio,), 9999.0, sentence="listen to dune")
    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0, sentence="listen to dune")
    ask3 = PendingOffers("ask", (c_audio, c_ebook, c_music), 9999.0, sentence="listen to dune")
    ru1 = PendingOffers("runner_up", (c_music,), 9999.0, sentence="listen to dune", started=c_audio)
    ru2 = PendingOffers("runner_up", (c_ebook, c_music), 9999.0, sentence="listen to dune", started=c_audio)

    # 1(a) unit: "not the X" on 2-choice question keeps running the other; other entry-only refusals re-ask without the refused kind.
    assert match_pending_offer("not the audiobook", ask2) == ("run", c_ebook, ())
    assert match_pending_offer("no, not the audiobook", ask2) == ("run", c_ebook, ())
    assert match_pending_offer("not the audiobook", ru1) == ("run", c_music, ())
    assert match_pending_offer("not the audiobook", ask3) == ("ask", None, (c_ebook, c_music))
    assert match_pending_offer("not the audiobook", ru2) == ("ask", None, (c_ebook, c_music))
    for phrase in (
        "i don't want the audiobook",
        "I do not want the audiobook",
        "don't play the audiobook",
        "don't put on the audiobook",
        "I didn't mean the audiobook",
        "no, I don't want the audiobook",
    ):
        assert match_pending_offer(phrase, ask2) == ("ask", None, (c_ebook,)), phrase
        assert match_pending_offer(phrase, ask3) == ("ask", None, (c_ebook, c_music)), phrase
        assert match_pending_offer(phrase, ru1) == ("ask", None, (c_music,)), phrase
        assert match_pending_offer(phrase, ru2) == ("ask", None, (c_ebook, c_music)), phrase
        assert match_pending_offer(phrase, ask1) == ("cancel", None, ()), phrase

    # Extra title word, unknown kind, or conflicting positive+negative kinds -> "none" (new request).
    for non_match in (
        "play dune, not the audiobook",
        "play cobalt, not the audiobook",
        "i don't want the audiobook, play dune",
        "i don't want the podcast",
        "I want the ebook, not the audiobook",
        "turn on the hall light not the fan",
    ):
        for pending in (ask2, ask3, ru1, ru2):
            assert match_pending_offer(non_match, pending) == ("none", None, ()), f"{non_match!r} in {pending.mode}"

    # 1(a) end-to-end: (i) silent skills so orig sentence is parsed by read_args ("listen to dune" -> question -> "i don't want the audiobook" -> "the ebook" -> dune)
    events: list[tuple[str, str, str]] = []

    def _mk_silent(name: str, kinds: tuple[str, ...]) -> Skill:
        return Skill(
            name=name, description=f"Handle {kinds[0]}", examples=("listen to {x}", "play {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (events.append(("run", name, str(a.get("title", "")))), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            kinds=kinds,
        )

    app_s, brain_s, _ = _build_app(
        tmp_path / "silent",
        SkillRegistry((_mk_silent("spoken_shelf", ("audiobook",)), _mk_silent("page_shelf", ("ebook",)))),
        decision_client=RoutingDecisionClient(
            choose_fn=lambda _u, opts: {k: (0.95 if k.startswith("group_") else 0.01) for k in opts},
        ),
    )

    async def _run_silent() -> None:
        await brain_s.startup()
        try:
            async with _WSSession(app_s) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q1, _ = await _turn_gw(ws, "listen to dune", turn_id="s1")
                assert q1 == "The audiobook or the ebook?"
                q2, _ = await _turn_gw(ws, "i don't want the audiobook", turn_id="s2")
                assert q2.endswith("?") and "ebook" in q2.lower() and events == []
                ans, _ = await _turn_gw(ws, "the ebook", turn_id="s3")
                assert "page_shelf:dune" in ans
                assert events == [("run", "page_shelf", "dune")]
        finally:
            await brain_s.shutdown()

    asyncio.run(_run_silent())

    # 1(a) end-to-end: (ii) runner-up ("listen to dune" starts audiobook, "don't play the audiobook", then "the song" -> music starts with dune, undoing audiobook)
    # and 1(b) end-to-end: new refusal+kind clears open entry, starts nothing, stores nothing, and lets chat model handle the turn.
    ev3: list[tuple[str, str, str]] = []

    def _mk3(name: str, kinds: tuple[str, ...], reason: OfferReason, *, undo: bool = False) -> Skill:
        return Skill(
            name=name, description=f"Handle {kinds[0]}", examples=("listen to {x}", "play {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (ev3.append(("run", name, str(a.get("title", "")))), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            consider=lambda s, _c: (ev3.append(("consider", name, s)), Offer(f"{name} {_title_from(s)}", reason, {"title": _title_from(s)}))[1],
            undo_start=(lambda _a, _c, _r: ev3.append(("undo", name, ""))) if undo else None,
            kinds=kinds,
        )

    sp3 = _mk3("spoken_shelf", ("audiobook",), OfferReason.IN_PROGRESS, undo=True)
    eb3 = _mk3("page_shelf", ("ebook",), OfferReason.OWN)
    mu3 = _mk3("tune_box", ("music", "song"), OfferReason.OWN)
    light_sk = Skill(
        name="lamp_ctrl", description="Switch a lamp", examples=("turn on {x}",),
        read_args=lambda s: {"target": s},
        run=lambda a, _c: (ev3.append(("run", "lamp_ctrl", str(a))), SkillResult(SkillStatus.OK, "lamp"))[1],
        speak=lambda _r: "Lamp on.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, changes=True, kinds=("light",),
    )
    fan_sk = Skill(
        name="breeze_ctrl", description="Switch a fan", examples=("turn on {x}",),
        read_args=lambda s: {"target": s},
        run=lambda a, _c: (ev3.append(("run", "breeze_ctrl", str(a))), SkillResult(SkillStatus.OK, "fan"))[1],
        speak=lambda _r: "Fan on.", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, changes=True, kinds=("fan",),
    )

    def _choose3(u: str, opts: dict[str, str]) -> dict[str, float]:
        if "light" in u.lower() or "fan" in u.lower():
            t = next((k for k, v in opts.items() if k.startswith("group_") and "light" in v.lower()), "none")
        else:
            t = next((k for k, v in opts.items() if k.startswith("group_") and "audiobook" in v.lower()), "none")
        return {k: (0.95 if k == t else 0.01) for k in opts}

    app3, brain3, _ = _build_app(
        tmp_path / "ru3",
        SkillRegistry((sp3, eb3, mu3, light_sk, fan_sk)),
        decision_client=RoutingDecisionClient(choose_fn=_choose3),
    )

    async def _run_ru3() -> None:
        await brain3.startup()
        try:
            async with _WSSession(app3) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                r1, _ = await _turn_gw(ws, "listen to dune", turn_id="ru-1")
                assert "spoken_shelf:dune" in r1
                ev3.clear()
                r2, _ = await _turn_gw(ws, "don't play the audiobook", turn_id="ru-2")
                assert r2 == "The ebook or the music?" and ev3 == []
                r3, _ = await _turn_gw(ws, "the song", turn_id="ru-3")
                assert "tune_box:dune" in r3
                assert ("undo", "spoken_shelf", "") in ev3
                assert ("run", "tune_box", "dune") in ev3

                # 1(b): new requests with refusal + kind word hand off to chat model, run nothing, store nothing, and clear any open entry.
                key = OfferKey("room-gw", "Vesper", "adult")
                assert brain3._offer_store.peek(key) is not None  # open runner-up from turn ru-3
                for idx, req in enumerate((
                    "play cobalt, not the audiobook",
                    "play dune, not the audiobook",
                    "turn on the hall light not the fan",
                )):
                    ev3.clear()
                    rep, _ = await _turn_gw(ws, req, turn_id=f"newref-{idx}")
                    assert f"local heard: {req}" in rep, f"{req!r} -> {rep!r}"
                    assert ev3 == [], f"{req!r} ran {ev3}"
                    assert brain3._offer_store.peek(key) is None, f"{req!r} left stored offer"
        finally:
            await brain3.shutdown()

    asyncio.run(_run_ru3())


def test_r6_p2_curly_apostrophe_normalized_before_checks(tmp_path: Path) -> None:
    """R6 P2(2): U+2019 curly apostrophe is replaced by ASCII ' once before refusal, kind, and answer checks."""
    from household.skill_offers import has_refusal, match_kind_words, mentions_any_kind

    spoken, reader, _ = _make_media_pair(
        spoken_catalog={"dune": (OfferReason.OWN, False)},
        reader_catalog={"dune": (OfferReason.OWN, False)},
    )
    apost_skill = Skill(
        name="bedtime_box", description="Play a children's tale", examples=("play {x}",),
        read_args=lambda s: {"title": s}, run=lambda _a, _c: SkillResult(SkillStatus.OK, "ok"),
        speak=lambda _r: "ok", cap=Cap.LOCAL_ANSWER, egress=False,
        allow_private=True, allow_guest=True, allow_child=True, kinds=("children's tale",),
    )

    assert has_refusal("I don\u2019t want the audiobook")
    assert has_refusal("I didn\u2019t ask for the audiobook")
    assert match_kind_words("I don\u2019t want the audiobook", (spoken, reader)) is None
    assert match_kind_words("I don\u2019t want the audiobook", (spoken, reader), router_pick=spoken) is None
    assert match_kind_words("I\u2019d like the audiobook", (spoken, reader)) is spoken
    assert mentions_any_kind("play a children\u2019s tale", (apost_skill,))

    c_audio = StoredOffer("spoken_shelf", "audiobook", ("audiobook",), Offer("s", OfferReason.OWN, {"title": "Dune"}))
    c_ebook = StoredOffer("page_shelf", "ebook", ("ebook",), Offer("e", OfferReason.OWN, {"title": "Dune"}))
    ask2 = PendingOffers("ask", (c_audio, c_ebook), 9999.0, sentence="listen to dune")
    ru1 = PendingOffers("runner_up", (c_ebook,), 9999.0, sentence="listen to dune", started=c_audio)

    assert match_pending_offer("I\u2019d like the ebook", ask2) == ("run", c_ebook, (c_audio,))
    assert match_pending_offer("no, I\u2019d like the ebook", ru1) == ("run", c_ebook, ())
    assert match_pending_offer("I don\u2019t want the audiobook", ask2) == ("ask", None, (c_ebook,))
    assert match_pending_offer("don\u2019t play the audiobook", ru1) == ("ask", None, (c_ebook,))

    # End-to-end with curly apostrophe in both open-entry refusal and new-request refusal.
    app, brain, _ = _build_app(tmp_path, SkillRegistry((spoken, reader)), decision_client=RoutingDecisionClient())

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                q1, _ = await _turn_gw(ws, "listen to Dune", turn_id="ca1")
                assert q1 == "The audiobook or the ebook?"
                q2, _ = await _turn_gw(ws, "I don\u2019t want the audiobook", turn_id="ca2")
                assert q2.endswith("?")
                r3, _ = await _turn_gw(ws, "I\u2019d like the ebook", turn_id="ca3")
                assert "page_shelf:Dune" in r3
                r4, _ = await _turn_gw(ws, "I don\u2019t want the audiobook, play Dune", turn_id="ca4")
                assert "local heard: I don\u2019t want the audiobook, play Dune" in r4
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_r6_p3_router_pick_not_overruled_by_other_title_word(tmp_path: Path) -> None:
    """R6 P3(3): when router named ONE skill, another skill's kind overrules it only if that kind is no title word."""
    from household.skill_offers import match_kind_words

    runs: list[str] = []

    def _mk(name: str, kinds: tuple[str, ...]) -> Skill:
        return Skill(
            name=name, description=f"Handle {kinds[0]}", examples=("listen to {x}", "play {x}"),
            read_args=lambda s: {"title": _title_from(s)},
            run=lambda a, _c: (runs.append(name), SkillResult(SkillStatus.OK, f"{name}:{a.get('title', '')}"))[1],
            speak=lambda r: f"Started {r.value}.",
            cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, changes=True,
            kinds=kinds,
        )

    audiobooks = _mk("spoken_shelf", ("audiobook",))
    books = _mk("book_shelf", ("book",))
    music = _mk("tune_box", ("music", "song"))
    podcasts = _mk("cast_shelf", ("podcast",))
    skills = (audiobooks, books, music, podcasts)

    # Unit: other skill's title word ("book", "music") must NOT overrule router_pick=audiobooks; non-title word ("podcast") DOES.
    assert match_kind_words("listen to the book thief", skills, router_pick=audiobooks) is None
    assert match_kind_words("listen to the music man", skills, router_pick=audiobooks) is None
    assert match_kind_words("play the podcast dune", skills, router_pick=audiobooks) is podcasts
    assert match_kind_words("listen to the audiobook the book thief", skills, router_pick=audiobooks) is audiobooks
    assert match_kind_words("play the song the book thief", skills, router_pick=music) is music
    assert match_kind_words("play the dune song audiobook", skills, router_pick=music) is None
    # Group named (router_pick=None): strict rule still applies.
    assert match_kind_words("play the song dune", skills) is music

    # End-to-end: router names spoken_shelf (audiobooks); all skills silent so router_pick wins unless overruled by non-title kind.
    app, brain, _ = _build_app(
        tmp_path,
        SkillRegistry(skills),
        decision_client=RoutingDecisionClient(
            choose_fn=lambda _u, opts: {k: (0.95 if k == "spoken_shelf" else 0.01) for k in opts},
        ),
    )

    async def _run() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as ws:
                assert (await ws.hello("room-gw", "gw-tok", room="den"))["type"] == "hello.ok"
                await _identify_gw(ws, "@vesper:example.org")
                for idx, (req, expected) in enumerate((
                    ("listen to the book thief", "spoken_shelf"),
                    ("listen to the music man", "spoken_shelf"),
                    ("play the podcast dune", "cast_shelf"),
                )):
                    runs.clear()
                    rep, _ = await _turn_gw(ws, req, turn_id=f"r6k-{idx}")
                    assert f"{expected}:" in rep and runs == [expected], f"{req!r} -> {rep!r}, runs={runs}"
        finally:
            await brain.shutdown()

    asyncio.run(_run())









