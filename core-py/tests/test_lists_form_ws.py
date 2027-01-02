"""End-to-end tests for the ``lists`` form skill through the real gateway WebSocket."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from evals.lists.fake_ha import FakeTodoHa
from evals.lists.run import FakeListsChatModel, format_massive_summary, run_eval, run_massive_eval, run_wired_eval
from onmysayso_tools.builtin_routes import load_builtin_routes
from onmysayso_tools.form import OPEN_FORM_TTL_S, FormStore, HandOn
from onmysayso_tools.ha import AllowlistError, HaClient, HaError
from onmysayso_tools.list_parser import parse_list_turn
from onmysayso_tools.list_skill import (
    LIST_ACCESS_DECISION,
    LISTS_SKILL,
    ListHistory,
    ListSettings,
    ListSkill,
    make_lists_skill,
)
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.programs import STARTED
from household.config import parse_config
from household.skill_offers import build_clash_groups
from household.skill_spec import SkillRegistry
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeLLM


class _ListsDecisionClient:
    """Decision-model stand-in that picks ``lists`` for list utterances and answers ``one``/``two`` item splits."""

    _ONE_ITEM = frozenset({
        "mac and cheese", "macaroni and cheese", "salt and pepper",
        "peanut butter and jelly", "batteries for the remote and clock",
    })

    def __init__(self) -> None:
        self.choose_calls: list[dict[str, str]] = []
        self.split_calls: list[dict[str, Any]] = []

    def choose(
        self, _model: str, state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.choose_calls.append(dict(options))
        utt = str(json.loads(state).get("utterance", "")).lower()
        list_cues = ("list", "shopping", "to-do", "todo", "hardware", "grocer", "tick", "clear", "undo")
        target = "lists" if ("lists" in options and any(w in utt for w in list_cues)) else "none"
        others = max(1, len(options) - 1)
        return {k: (0.97 if k == target else 0.03 / others) for k in options}, None, 5.0

    def choose_many(
        self, _model: str, state: str, prompts: dict[str, tuple[str, dict[str, str]]]
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        self.split_calls.append({"prompts": dict(prompts), "state": state})
        out: dict[str, dict[str, float]] = {}
        for qk, (inst, opts) in prompts.items():
            inst_low = inst.lower()
            target = "one" if any(f"'{p}'" in inst_low or f'"{p}"' in inst_low for p in self._ONE_ITEM) else "two"
            if target not in opts:
                target = next(iter(opts))
            others = max(1, len(opts) - 1)
            out[qk] = {k: (0.97 if k == target else 0.03 / others) for k in opts}
        return out, None, 5.0


def _make_app(
    tmp_path: Path,
    *,
    fake_ha: FakeTodoHa | None = None,
    list_settings: dict[str, Any] | None = None,
    policy_cfg: dict[str, Any] | None = None,
    routes: list[str] | None = None,
    turn_deadline_s: float = 5.0,
    clock: Any = None,
    decision_client: Any = None,
    local_decision_client: Any = None,
    llm_client: Any = None,
    adult_one_caps: str | None = None,
    programs: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any, FakeTodoHa, ListSkill]:
    llm = llm_client if llm_client is not None else FakeLLM()
    ha = fake_ha if fake_ha is not None else FakeTodoHa()
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "time_scale": 1.0,
        "devices": [
            {
                "device_id": "room-gw",
                "token_sha256": _sha("gw-secret-token"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@adult_one:example.org": {"person": "Adult One", "ceiling": "adult"},
                    "@adult_two:example.org": {"person": "Adult Two", "ceiling": "adult"},
                    "@teen_one:example.org": {"person": "Teen One", "ceiling": "teen"},
                    "@child_one:example.org": {"person": "Child One", "ceiling": "child"},
                    "@guest_one:example.org": {"person": "Guest One", "ceiling": "guest"},
                    "@unknown_one:example.org": {"person": "Unknown", "ceiling": "unknown"},
                },
            },
            {
                "device_id": "personal-adult",
                "token_sha256": _sha("personal-secret-token"),
                "user": "Adult One",
                "ceiling": "adult",
            },
            {
                "device_id": "child-dev",
                "token_sha256": _sha("child-secret-token"),
                "user": "Child One",
                "ceiling": "child",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
        "decisions": {
            "router": "gemini-decision-2" if (decision_client is not None or local_decision_client is not None) else "auto",
            "routes": routes if routes is not None else ["lists"],
        },
    }
    if adult_one_caps is not None:
        raw["devices"][0]["attested_accounts"]["@adult_one:example.org"]["caps"] = adult_one_caps
    if list_settings is not None:
        raw["skills"] = {"lists": list_settings}
    if policy_cfg is not None:
        raw["policy"] = policy_cfg
    if programs is not None:
        raw["programs"] = programs

    hh_cfg = parse_config(raw, _config_dir=tmp_path)
    store = FormStore(clock=clock) if clock is not None else FormStore()
    history = ListHistory(clock=clock) if clock is not None else ListHistory()
    parsed_settings = hh_cfg.skills.get("lists") if isinstance(hh_cfg.skills.get("lists"), ListSettings) else ListSettings()
    handler = ListSkill(form_store=store, history=history, default_settings=parsed_settings, clock=clock or (lambda: 0.0))
    if clock is None:
        handler = ListSkill(form_store=store, history=history, default_settings=parsed_settings)
    custom_lists = make_lists_skill(handler, settings=parsed_settings)
    extra_routes = [r for r in load_builtin_routes(hh_cfg.decisions.routes) if r.name != "lists"]
    registry = SkillRegistry((custom_lists, *extra_routes))
    cfg = build_household_config(
        hh_cfg,
        skills=registry,
        decision_client=decision_client,
        local_decision_client=local_decision_client,
    )
    cfg.brain._local_llm = llm  # type: ignore[union-attr]
    cfg.brain._ha = ha  # type: ignore[union-attr]
    cfg.brain._form_store = store  # type: ignore[union-attr]
    return create_app(cfg), cfg, llm, ha, handler


def test_evals_lists_suite_passes() -> None:
    summary = run_eval()
    assert summary.total == 60
    assert summary.failures == [], summary.failures


def test_add_split_duplicates_and_keep_together_through_gateway(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.hardware": ("Hardware", []),
    })
    router = _ListsDecisionClient()
    app, cfg, local, ha, _handler = _make_app(
        tmp_path,
        fake_ha=ha,
        list_settings={"default": "Shopping List", "keep_together": ["biscuits and tea"]},
        decision_client=router,
    )
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@adult_one:example.org", "method": "voice", "score": 0.95})
                await s.recv()
                for idx, text in enumerate((
                    "add milk, eggs and bread to the shopping list",
                    "add milk to the shopping list",
                    "add macaroni and cheese to the shopping list",
                    "add oats, biscuits and tea, and honey to the shopping list",
                    "add batteries for the remote and clock to the hardware list",
                )):
                    await s.send({
                        "type": "turn.start", "turn_id": f"add-{idx}", "input": "text",
                        "speaker": {"account": "@adult_one:example.org"}, "text": text,
                    })
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert router.split_calls  # decision model decided ambiguous "X and Y" items
    assert ha.active_summaries("todo.shopping_list") == [
        "milk", "eggs", "bread", "macaroni and cheese", "oats", "biscuits and tea", "honey",
    ]
    assert ha.active_summaries("todo.hardware") == ["batteries for the remote and clock"]
    assert "Added milk, eggs, and bread to Shopping List." in replies[0]
    assert "already on Shopping List" in replies[1] and "Added" not in replies[1]
    assert "Added macaroni and cheese as one item to Shopping List." in replies[2]
    assert "biscuits and tea" in replies[3]
    assert "Added batteries for the remote and clock as one item to Hardware." in replies[4]


def test_read_paging_check_tick_remove_clear_and_list_names_through_gateway(tmp_path: Path) -> None:
    twelve = [(f"item{i}", "needs_action") for i in range(1, 13)]
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", twelve),
        "todo.hardware": ("Hardware", [("bolts", "needs_action")]),
    })
    chat = FakeListsChatModel()
    app, cfg, local, ha, _handler = _make_app(tmp_path, fake_ha=ha, llm_client=chat)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # Plain read + open-form paging: zero model calls.
                replies["page1"] = await say("r-1", "what's on the shopping list?")
                replies["page2"] = await say("r-2", "go on")
                replies["page3"] = await say("r-3", "yes")
                assert local.requests == []
                # Non-plain check goes through code; tick, take-off, clear-ticked, and paging run in code with zero model calls.
                replies["chk_yes"] = await say("c-1", "is item1 on the shopping list?")
                replies["chk_no"] = await say("c-2", "is saffron on the shopping list?")
                replies["tick"] = await say("t-1", "tick off item1 on the shopping list")
                replies["chk_ticked"] = await say("c-3", "is item1 on the shopping list?")
                replies["remove"] = await say("rm-1", "take item2 off the shopping list")
                replies["clear_ask1"] = await say("cl-1", "clear the ticked ones on the shopping list")
                replies["clear_no"] = await say("cl-2", "no")
                replies["clear_ask2"] = await say("cl-3", "clear the ticked ones on the shopping list")
                replies["clear_yes"] = await say("cl-4", "yes")
                replies["names"] = await say("nm-1", "what lists do we have?")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []  # check, read, tick, take-off, clear-ticked, and names all handled in code
    assert "item1" in replies["page1"] and "item5" in replies["page1"] and "and 7 more, go on?" in replies["page1"]
    assert "item6" not in replies["page1"]
    assert "item6" in replies["page2"] and "item10" in replies["page2"] and "and 2 more, go on?" in replies["page2"]
    assert "item11 and item12" in replies["page3"] and "go on" not in replies["page3"]
    assert "Yes, item1 is on Shopping List" in replies["chk_yes"]
    assert "No, saffron is not on Shopping List" in replies["chk_no"]
    assert "Ticked off item1" in replies["tick"]
    assert "ticked off" in replies["chk_ticked"]
    assert "Removed item2" in replies["remove"]
    assert "Clear 1 ticked item from Shopping List?" in replies["clear_ask1"]
    assert "left the ticked items" in replies["clear_no"]
    assert "Clear 1 ticked item from Shopping List?" in replies["clear_ask2"]
    assert "Cleared 1 ticked item" in replies["clear_yes"]
    assert ha.completed_summaries("todo.shopping_list") == []
    assert "item1" not in ha.active_summaries("todo.shopping_list")
    assert "item2" not in ha.active_summaries("todo.shopping_list")
    assert "Hardware" in replies["names"] and "Shopping List" in replies["names"]


def test_which_list_resolution_order_through_gateway(tmp_path: Path) -> None:
    # 1. Only one list -> uses it without asking.
    ha_one = FakeTodoHa({"todo.pantry": ("Pantry", [])})
    app1, cfg1, _llm1, ha_one, _ = _make_app(tmp_path / "one", fake_ha=ha_one)

    # 2. Multiple lists with default setting -> uses default.
    ha_def = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.hardware": ("Hardware", []),
    })
    app2, cfg2, _llm2, ha_def, _ = _make_app(
        tmp_path / "def", fake_ha=ha_def, list_settings={"default": "Shopping List"},
    )

    # 3. Multiple lists with NO default -> asks one short question, follow-up finishes.
    ha_ask = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.hardware": ("Hardware", []),
    })
    app3, cfg3, _llm3, ha_ask, _ = _make_app(tmp_path / "ask", fake_ha=ha_ask)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg1.brain.startup()
        try:
            async with _WSSession(app1) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "w1", "input": "text", "text": "add salt to the list"})
                replies["only"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg1.brain.shutdown()

        await cfg2.brain.startup()
        try:
            async with _WSSession(app2) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "w2", "input": "text", "text": "add pepper to the list"})
                replies["default"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg2.brain.shutdown()

        await cfg3.brain.startup()
        try:
            async with _WSSession(app3) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "w3a", "input": "text", "text": "add screws to the list"})
                replies["ask"] = _text_of(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "w3b", "input": "text", "text": "hardware"})
                replies["ans"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg3.brain.shutdown()

    asyncio.run(case())
    assert "Added salt to Pantry." in replies["only"]
    assert ha_one.active_summaries("todo.pantry") == ["salt"]
    assert "Added pepper to Shopping List." in replies["default"]
    assert ha_def.active_summaries("todo.shopping_list") == ["pepper"]
    assert "Which list:" in replies["ask"] and "Hardware" in replies["ask"] and "Shopping List" in replies["ask"]
    assert "Added screws to Hardware." in replies["ans"]
    assert ha_ask.active_summaries("todo.hardware") == ["screws"]


def test_who_permissions_policy_lua_unknown_and_tv_through_gateway(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")]),
    })
    app, cfg, _llm, ha, _ = _make_app(tmp_path / "builtin", fake_ha=ha, llm_client=FakeListsChatModel())
    replies: dict[str, str] = {}

    async def case_builtin() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                for acct in ("@teen_one:example.org", "@child_one:example.org", "@unknown_one:example.org", "@guest_one:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.95})
                    await s.recv()

                async def say(tid: str, acct: str | None, text: str, **extra: Any) -> str:
                    msg: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": text, **extra}
                    if acct is not None:
                        msg["speaker"] = {"account": acct}
                    await s.send(msg)
                    return _text_of(await s.until("reply.done"))

                # Child may add and read, not remove or clear.
                replies["child_add"] = await say("ch-1", "@child_one:example.org", "add apples to the shopping list")
                replies["child_read"] = await say("ch-2", "@child_one:example.org", "read the shopping list")
                replies["child_rm"] = await say("ch-3", "@child_one:example.org", "take milk off the shopping list")
                replies["child_tick"] = await say("ch-4", "@child_one:example.org", "tick off milk on the shopping list")
                replies["child_clr"] = await say("ch-5", "@child_one:example.org", "clear the ticked ones on the shopping list")

                # Unknown voice (both attested unknown account and no speaker) changes nothing.
                writes_before_unk = len(ha.write_ops())
                replies["unk_acct"] = await say("uk-1", "@unknown_one:example.org", "add candy to the shopping list")
                replies["unk_none"] = await say("uk-2", None, "add candy to the shopping list")
                replies["guest"] = await say("gu-1", "@guest_one:example.org", "add candy to the shopping list")
                assert len(ha.write_ops()) == writes_before_unk

                # Turn that may be the television changes nothing (playing media + unrecognized voice).
                cfg.brain._ha.any_playing = lambda _players: True  # type: ignore[attr-defined]
                replies["tv"] = await say("tv-1", None, "add popcorn to the shopping list", turn_source="wake")
                assert len(ha.write_ops()) == writes_before_unk

                # Teen may add and remove.
                replies["teen_rm"] = await say("tn-1", "@teen_one:example.org", "take apples off the shopping list")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case_builtin())
    assert "Added apples" in replies["child_add"]
    assert "milk" in replies["child_read"] and "apples" in replies["child_read"]
    assert "not allowed" in replies["child_rm"]
    assert "not allowed" in replies["child_tick"]
    assert "not allowed" in replies["child_clr"]
    assert "candy" not in ha.active_summaries("todo.shopping_list")
    assert "popcorn" not in ha.active_summaries("todo.shopping_list")
    assert "Removed apples" in replies["teen_rm"]
    assert ha.active_summaries("todo.shopping_list") == ["milk"]
    assert ha.completed_summaries("todo.shopping_list") == ["bread"]

    # Household Lua policy overrides list_access so a child MAY remove items.
    policy_dir = tmp_path / "lua_allow" / "policies"
    policy_dir.mkdir(parents=True)
    (policy_dir / "list_access.lua").write_text(
        "function decide(facts, delegate)\n"
        "  if facts.profile == 'child' and facts.action == 'remove' then\n"
        "    return { allowed = true }\n"
        "  end\n"
        "  return delegate('builtin')\n"
        "end\n",
        encoding="utf-8",
    )
    ha_lua = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    app_lua, cfg_lua, _llm_l, ha_lua, _ = _make_app(
        tmp_path / "lua_allow",
        fake_ha=ha_lua,
        policy_cfg={
            "dir": "policies",
            "decisions": {
                LIST_ACCESS_DECISION: {"engine": "lua", "file": "list_access.lua", "delegates": ["builtin"]},
            },
        },
    )

    async def case_lua_allow() -> None:
        await cfg_lua.brain.startup()
        try:
            async with _WSSession(app_lua) as s:
                await s.hello("child-dev", "child-secret-token")
                await s.send({"type": "turn.start", "turn_id": "la-1", "input": "text", "text": "take milk off the shopping list"})
                replies["lua_child_rm"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg_lua.brain.shutdown()

    asyncio.run(case_lua_allow())
    assert "Removed milk" in replies["lua_child_rm"]
    assert ha_lua.active_summaries("todo.shopping_list") == []

    # Broken Lua policy fails closed (refuses even an adult).
    bad_dir = tmp_path / "lua_bad" / "policies"
    bad_dir.mkdir(parents=True)
    (bad_dir / "list_access.lua").write_text("function decide(facts, delegate) error('boom') end\n", encoding="utf-8")
    ha_bad = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    app_bad, cfg_bad, _llm_b, ha_bad, _ = _make_app(
        tmp_path / "lua_bad",
        fake_ha=ha_bad,
        policy_cfg={
            "dir": "policies",
            "decisions": {
                LIST_ACCESS_DECISION: {"engine": "lua", "file": "list_access.lua", "delegates": []},
            },
        },
    )

    async def case_lua_bad() -> None:
        await cfg_bad.brain.startup()
        try:
            async with _WSSession(app_bad) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "lb-1", "input": "text", "text": "add eggs to the shopping list"})
                replies["lua_bad"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg_bad.brain.shutdown()

    asyncio.run(case_lua_bad())
    assert "not allowed" in replies["lua_bad"]
    assert ha_bad.write_ops() == []


def test_private_lists_hidden_in_shared_room_and_visible_in_personal_room(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action")]),
        "todo.hardware": ("Hardware", [("nails", "needs_action")]),
        "todo.private_notes": ("Private Notes", [("secret plan", "needs_action")]),
    })
    app, cfg, _llm, ha, _ = _make_app(
        tmp_path,
        fake_ha=ha,
        list_settings={"private": ["Private Notes"]},
        llm_client=FakeListsChatModel(),
    )
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            # Shared room (gateway): private list is neither named nor read, nor offered in "Which list?".
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@adult_one:example.org", "method": "voice", "score": 0.95})
                await s.recv()

                async def say_gw(tid: str, text: str) -> str:
                    await s.send({
                        "type": "turn.start", "turn_id": tid, "input": "text",
                        "speaker": {"account": "@adult_one:example.org"}, "text": text,
                    })
                    return _text_of(await s.until("reply.done"))

                replies["shared_names"] = await say_gw("sh-1", "what lists do we have?")
                replies["shared_read"] = await say_gw("sh-2", "read the private notes list")
                replies["shared_ask"] = await say_gw("sh-3", "add tape to the list")

            # Personal room (adult personal device): private list IS named and read.
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say_p(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["pers_names"] = await say_p("pr-1", "what lists do we have?")
                replies["pers_read"] = await say_p("pr-2", "read the private notes list")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Shopping List" in replies["shared_names"] and "Hardware" in replies["shared_names"]
    assert "Private Notes" not in replies["shared_names"]
    assert "Private Notes" not in replies["shared_read"] and "secret plan" not in replies["shared_read"]
    assert "private list" in replies["shared_read"]
    assert "Private Notes" not in replies["shared_ask"]
    assert not any(c.get("entity_id") == "todo.private_notes" and c["op"] == "todo_get_items" for c in ha.calls[:4])
    assert "Private Notes" in replies["pers_names"]
    assert "secret plan" in replies["pers_read"]


def test_undo_per_person_device_and_ttl_through_gateway(tmp_path: Path) -> None:
    now = [100.0]
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action")]),
    })
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha, clock=lambda: now[0], decision_client=_ListsDecisionClient())
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                for acct in ("@adult_one:example.org", "@adult_two:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.95})
                    await s.recv()

                async def say(tid: str, acct: str, text: str) -> str:
                    await s.send({
                        "type": "turn.start", "turn_id": tid, "input": "text",
                        "speaker": {"account": acct}, "text": text,
                    })
                    return _text_of(await s.until("reply.done"))

                replies["add1"] = await say("u-1", "@adult_one:example.org", "add eggs and butter to the shopping list")
                # Adult Two saying "undo that" must NOT undo Adult One's add!
                replies["other_undo"] = await say("u-2", "@adult_two:example.org", "undo that")
                assert ha.active_summaries("todo.shopping_list") == ["milk", "eggs", "butter"]

                # Just under 60s -> Adult One's undo takes back eggs and butter!
                now[0] = 100.0 + OPEN_FORM_TTL_S - 1.0
                replies["undo_ok"] = await say("u-3", "@adult_one:example.org", "undo that")
                assert ha.active_summaries("todo.shopping_list") == ["milk"]

                # Add again, then advance just past 60s -> expired, undo does NOT touch HA!
                replies["add2"] = await say("u-4", "@adult_one:example.org", "add tea to the shopping list")
                now[0] += OPEN_FORM_TTL_S + 0.1
                writes_before = len(ha.write_ops())
                replies["undo_exp"] = await say("u-5", "@adult_one:example.org", "undo that")
                assert len(ha.write_ops()) == writes_before
                assert ha.active_summaries("todo.shopping_list") == ["milk", "tea"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Undid that: removed eggs and butter" in replies["undo_ok"]
    assert len(local.requests) >= 2  # other_undo and undo_exp fell through cleanly


def test_late_and_failing_ha_never_claims_added_and_reports_missing(tmp_path: Path) -> None:
    # 1. Partial failure (milk succeeds, eggs fails).
    ha_part = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    ha_part.fail_items["eggs"] = HaError("ha 500", "Home Assistant hit an internal error")
    app1, cfg1, _llm1, ha_part, _ = _make_app(tmp_path / "part", fake_ha=ha_part, decision_client=_ListsDecisionClient())

    # 2. Late HA exceeding turn deadline -> times out, never claims added.
    ha_slow = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    ha_slow.delay_s = 0.5
    app2, cfg2, _llm2, ha_slow, _ = _make_app(tmp_path / "slow", fake_ha=ha_slow, turn_deadline_s=0.18)

    # 3. Dry-run HA -> never claims added.
    ha_dry = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])}, dry_run=True)
    app3, cfg3, _llm3, ha_dry, _ = _make_app(tmp_path / "dry", fake_ha=ha_dry)

    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg1.brain.startup()
        try:
            async with _WSSession(app1) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "f1", "input": "text", "text": "add milk and eggs to the shopping list"})
                replies["partial"] = _text_of(await s.until("reply.done"))
                # Undo only removes the confirmed item (milk).
                await s.send({"type": "turn.start", "turn_id": "f1u", "input": "text", "text": "undo that"})
                replies["partial_undo"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg1.brain.shutdown()

        await cfg2.brain.startup()
        try:
            async with _WSSession(app2) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "f2", "input": "text", "text": "add butter to the shopping list"})
                replies["slow"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg2.brain.shutdown()

        await cfg3.brain.startup()
        try:
            async with _WSSession(app3) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "f3", "input": "text", "text": "add rice to the shopping list"})
                replies["dry"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg3.brain.shutdown()

    asyncio.run(case())
    assert "Added milk" in replies["partial"] and "couldn't add eggs" in replies["partial"]
    assert "removed milk" in replies["partial_undo"]
    assert ha_part.active_summaries("todo.shopping_list") == []
    assert "Added" not in replies["slow"]
    assert "butter" in replies["slow"] or "too long" in replies["slow"] or "time" in replies["slow"].lower()
    assert "Added" not in replies["dry"] and "dry-run" in replies["dry"]


def test_two_people_at_once_through_gateway(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.hardware": ("Hardware", []),
    })
    ha.delay_s = 0.02
    app, cfg, _llm, ha, _ = _make_app(tmp_path, fake_ha=ha)
    results: dict[str, str] = {}

    async def person_flow(acct: str, list_ans: str, item: str, tag: str) -> None:
        async with _WSSession(app) as s:
            await s.hello("room-gw", "gw-secret-token", room="kitchen")
            await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.95})
            await s.recv()
            await s.send({
                "type": "turn.start", "turn_id": f"{tag}-1", "input": "text",
                "speaker": {"account": acct}, "text": f"add {item} to the list",
            })
            results[f"{tag}_ask"] = _text_of(await s.until("reply.done"))
            await s.send({
                "type": "turn.start", "turn_id": f"{tag}-2", "input": "text",
                "speaker": {"account": acct}, "text": list_ans,
            })
            results[f"{tag}_ans"] = _text_of(await s.until("reply.done"))

    async def case() -> None:
        await cfg.brain.startup()
        try:
            await asyncio.gather(
                person_flow("@adult_one:example.org", "shopping list", "apples", "p1"),
                person_flow("@adult_two:example.org", "hardware", "bolts", "p2"),
            )
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Which list:" in results["p1_ask"]
    assert "Which list:" in results["p2_ask"]
    assert "Added apples to Shopping List." in results["p1_ans"]
    assert "Added bolts to Hardware." in results["p2_ans"]
    assert ha.active_summaries("todo.shopping_list") == ["apples"]
    assert ha.active_summaries("todo.hardware") == ["bolts"]


def test_lists_skill_metadata_ha_guards_config_and_whole_conversation_scene(tmp_path: Path) -> None:
    assert LISTS_SKILL.changes is True
    assert LISTS_SKILL.kinds == ("shopping list", "to-do list", "list")
    # Real built-in routes (timers + lights + lists) form NO unintended clash group.
    assert build_clash_groups(load_builtin_routes(("timers", "lights", "lists"))) == ()

    # HaClient todo guards refuse non-todo entities and non-allowlisted services.
    client = HaClient(token="stub-tok", dry_run=True)
    with pytest.raises(AllowlistError):
        client.todo_get_items("lock.front_door")
    with pytest.raises(AllowlistError):
        client.todo_call("todo/add_item", "light.office_spots", {"item": "x"})
    with pytest.raises(AllowlistError):
        client.todo_call("lock/unlock", "todo.shopping_list", {})
    with pytest.raises(AllowlistError):
        client.todo_call("todo/remove_completed_items", "todo.shopping_list", {})
    # Dry-run records the call without touching the network.
    call = client.todo_add_item("todo.shopping_list", "milk")
    assert call["dry_run"] is True and call["path"] == "/api/services/todo/add_item"

    # Config validation rejects bad skills.lists keys/types.
    base: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "cfg"),
        "devices": [],
        "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
    }
    with pytest.raises(ValueError, match="unknown skills.lists"):
        parse_config({**base, "skills": {"lists": {"bogus": 1}}})
    with pytest.raises(ValueError, match="skills.lists.private"):
        parse_config({**base, "skills": {"lists": {"private": "not-a-list"}}})
    with pytest.raises(ValueError, match="skills.lists.keep_together"):
        parse_config({**base, "skills": {"lists": {"keep_together": [123]}}})

    # Whole-conversation scene: timer + list add + open clear confirmation interrupted by stop + question + unknown voice.
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "completed")]),
    })
    app, cfg, local, ha, _ = _make_app(
        tmp_path / "scene",
        fake_ha=ha,
        routes=["timers", "lights", "lists"],
        decision_client=_ListsDecisionClient(),
        llm_client=FakeListsChatModel(),
    )
    replies: list[str] = []

    async def scene() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@adult_one:example.org", "method": "voice", "score": 0.95})
                await s.recv()

                async def say(tid: str, text: str, acct: str | None = "@adult_one:example.org") -> str:
                    msg: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": text}
                    if acct is not None:
                        msg["speaker"] = {"account": acct}
                    await s.send(msg)
                    return _text_of(await s.until("reply.done"))

                replies.append(await say("sc-1", "add apples to the shopping list"))
                replies.append(await say("sc-2", "clear the ticked ones on the shopping list"))
                replies.append(await say("sc-3", "stop"))
                replies.append(await say("sc-4", "what is the weather?"))
                replies.append(await say("sc-5", "take apples off the shopping list", acct=None))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(scene())
    assert "Added apples" in replies[0]
    assert "Clear 1 ticked item" in replies[1]
    # "stop" must NOT clear the ticked item, and unknown voice must NOT remove apples!
    assert ha.completed_summaries("todo.shopping_list") == ["milk"]
    assert ha.active_summaries("todo.shopping_list") == ["apples"]
    assert len(local.requests) >= 1
    assert threading.active_count() > 0


class _ScriptedLLM:
    """In-process scripted chat model for gateway safety tests (one response tuple per call)."""

    name = "local:scripted"

    def __init__(self, script: list[list[tuple[str, Any]]]) -> None:
        self._script = list(script)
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
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tool_names})
        self.schemas.append({
            t["function"]["name"]: t["function"]
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        })
        events = self._script.pop(0) if self._script else [("text", "No scripted action.")]
        yield from events


def test_trimmed_parser_plain_shapes_and_handons() -> None:
    # Plain whole-sentence shapes stay in code (every word accounted for).
    assert parse_list_turn("add butter to the shopping list").action == "add"  # type: ignore[union-attr]
    assert parse_list_turn("put nails on the hardware list").action == "add"  # type: ignore[union-attr]
    assert parse_list_turn("read the shopping list").action == "read"  # type: ignore[union-attr]
    assert parse_list_turn("what's on the shopping list?").action == "read"  # type: ignore[union-attr]
    assert parse_list_turn("what's on my to do list?").action == "read"  # type: ignore[union-attr]
    assert parse_list_turn("is milk on the shopping list?").action == "check"  # type: ignore[union-attr]
    assert parse_list_turn("is milk on the list?").action == "check"  # type: ignore[union-attr]
    assert parse_list_turn("take milk off the shopping list").action == "remove"  # type: ignore[union-attr]
    assert parse_list_turn("clear the shopping list").scope == "all"  # type: ignore[union-attr]
    assert parse_list_turn("make a new list called holidays").action == "make_list"  # type: ignore[union-attr]
    assert parse_list_turn("delete the list").action == "delete_list"  # type: ignore[union-attr]
    assert parse_list_turn("undo that").action == "undo"  # type: ignore[union-attr]
    assert parse_list_turn("tick off milk on the shopping list").action == "tick"  # type: ignore[union-attr]
    assert parse_list_turn("clear the ticked ones on the shopping list").scope == "ticked"  # type: ignore[union-attr]
    assert parse_list_turn("remove the ticked items from the shopping list").action == "clear"  # type: ignore[union-attr]

    # Ambiguous "X and Y" items are flagged for the form model (no built-in phrase guess list).
    mac = parse_list_turn("add mac and cheese to the shopping list")
    assert not isinstance(mac, HandOn) and mac.ambiguous == ("mac and cheese",)
    salt = parse_list_turn("add salt and pepper to the shopping list")
    assert not isinstance(salt, HandOn) and salt.ambiguous == ("salt and pepper",)

    # Non-plain phrasings, leftover words, and non-list domains hand on.
    for phrasing in (
        "cancel the milk from the shopping list",
        "my lists",
        "read my lists to me",
        "get rid of bread",
        "reopen groceries and add milk",
        "delete an item",
        "delete bread from shopping list",
        "remove eggs for the shopping list",
        "read me back what's on my shopping list",
        "the list should contain this item",
        "remove the ticked items for the shopping list",
        "tick off the timer on my calendar",
        "add flour",
        "add milk to my calendar",
        "remind me to buy milk",
        "add idea to my notes",
        "add this song to my favorite list",
        "add sam to my contact list",
    ):
        assert isinstance(parse_list_turn(phrasing), HandOn), f"expected HandOn for {phrasing!r}"


def test_scripted_model_fills_form_rightly_and_code_makes_reply(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": (
            "Shopping List",
            [("milk", "needs_action"), ("bread", "needs_action"), ("oat milk", "needs_action"), ("whole milk", "needs_action")],
        ),
        "todo.hardware": ("Hardware", [("wood glue", "needs_action")]),
    })
    llm = _ScriptedLLM([
        # 1. "cancel the milk from the shopping list" — model even tries to emit pre-tool text; code must speak instead.
        [
            ("text", "MODEL PRE-TEXT SHOULD NOT BE SPOKEN"),
            ("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": "remove", "items": ["milk"], "list": "shopping list"}}]),
        ],
        # 2. "what are all the lists i have"
        [("tool_calls", [{"id": "c2", "name": "lists", "args": {"action": "names"}}])],
        # 3. "reopen camping and add milk" -> non-existent list: says it does not exist & lists are made in Home Assistant.
        [("tool_calls", [{"id": "c3", "name": "lists", "args": {"action": "add", "items": ["milk"], "list": "camping"}}])],
        # 4. "get rid of bread" -> model GUESSES "Shopping List" even though user didn't name a list -> code asks!
        [("tool_calls", [{"id": "c4", "name": "lists", "args": {"action": "remove", "items": ["bread"], "list": "Shopping List"}}])],
        # 5. "put some apples on the shopping list" -> singular/plural tolerance ("apple" matches "apples").
        [("tool_calls", [{"id": "c5", "name": "lists", "args": {"action": "add", "items": ["apple"], "list": "shopping list"}}])],
        # 6. "delete an item" -> empty items -> asks, changes nothing.
        [("tool_calls", [{"id": "c6", "name": "lists", "args": {"action": "remove", "items": []}}])],
        # 7. "cancel skim milk from the shopping list" -> not on list -> nearest names said, nothing changed.
        [("tool_calls", [{"id": "c7", "name": "lists", "args": {"action": "remove", "items": ["skim milk"], "list": "shopping list"}}])],
        # 8. "get rid of oat milk and whole milk from the shopping list" -> >1 item removal asks first!
        [("tool_calls", [{"id": "c8", "name": "lists", "args": {"action": "remove", "items": ["oat milk", "whole milk"], "list": "shopping list"}}])],
    ])
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha, llm_client=llm)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["cancel_milk"] = await say("m-1", "cancel the milk from the shopping list")
                replies["names"] = await say("m-2", "what are all the lists i have")
                replies["no_such_list"] = await say("m-3", "reopen camping and add milk")
                replies["guess_list"] = await say("m-4", "get rid of bread")
                reqs_after_guess = len(local.requests)
                replies["pick_list"] = await say("m-4b", "shopping list")
                assert len(local.requests) == reqs_after_guess  # open-form follow-up, no model call
                replies["plural"] = await say("m-5", "we need some apples on the shopping list")
                replies["empty_item"] = await say("m-6", "delete an item")
                replies["nearest"] = await say("m-7", "cancel skim milk from the shopping list")
                replies["multi_rm_ask"] = await say("m-8", "get rid of oat milk and whole milk from the shopping list")
                assert "oat milk" in ha.active_summaries("todo.shopping_list")
                assert "whole milk" in ha.active_summaries("todo.shopping_list")
                reqs_after_multi_ask = len(local.requests)
                replies["multi_rm_yes"] = await say("m-8b", "yes")
                assert len(local.requests) == reqs_after_multi_ask
                replies["multi_rm_undo"] = await say("m-8c", "undo that")
                assert len(local.requests) == reqs_after_multi_ask
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    # Tool schema exposes the exact form: action, items, list.
    schema_props = local.schemas[0]["lists"]["parameters"]["properties"]
    assert set(schema_props) == {"action", "items", "list"}
    assert schema_props["action"]["enum"] == ["add", "read", "check", "tick", "remove", "clear", "names", "make_list", "delete_list"]
    # Exact 8 LLM steps (never a 2nd reply-writing step after a lists tool call).
    assert len(local.requests) == 8
    assert replies["cancel_milk"] == "Removed milk from Shopping List."
    assert "MODEL PRE-TEXT" not in replies["cancel_milk"]
    assert "Hardware" in replies["names"] and "Shopping List" in replies["names"]
    assert "camping" in replies["no_such_list"] and "doesn't exist" in replies["no_such_list"]
    assert "Home Assistant" in replies["no_such_list"]
    assert "Which list:" in replies["guess_list"]
    assert replies["pick_list"] == "Removed bread from Shopping List."
    assert replies["plural"] == "Added apple to Shopping List."
    assert replies["empty_item"].endswith("?")
    assert "isn't on Shopping List" in replies["nearest"]
    assert "oat milk" in replies["nearest"] and "whole milk" in replies["nearest"]
    assert "Remove oat milk and whole milk from Shopping List?" == replies["multi_rm_ask"]
    assert replies["multi_rm_yes"] == "Removed oat milk and whole milk from Shopping List."
    assert "Undid that: put oat milk and whole milk back" in replies["multi_rm_undo"]
    assert "oat milk" in ha.active_summaries("todo.shopping_list")
    assert "whole milk" in ha.active_summaries("todo.shopping_list")


def test_scripted_model_invents_item_changes_nothing_and_asks(tmp_path: Path) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "needs_action")])})
    llm = _ScriptedLLM([
        # Invents "truffles" when user only said milk.
        [("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": "add", "items": ["milk", "truffles"], "list": "shopping list"}}])],
        # Invents "milk" when user said "get rid of bread".
        [("tool_calls", [{"id": "c2", "name": "lists", "args": {"action": "remove", "items": ["milk"], "list": "shopping list"}}])],
        # Substring ("mil" instead of whole word "milk").
        [("tool_calls", [{"id": "c3", "name": "lists", "args": {"action": "add", "items": ["mil"], "list": "shopping list"}}])],
    ])
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, llm_client=llm)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                for idx, text in enumerate((
                    "the shopping list should contain milk",
                    "get rid of bread",
                    "the shopping list should contain milk",
                )):
                    await s.send({"type": "turn.start", "turn_id": f"inv-{idx}", "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.write_ops() == []
    assert ha.active_summaries("todo.shopping_list") == ["milk", "bread"]
    assert all(r.rstrip().endswith("?") for r in replies)
    assert "truffles" in replies[0]
    assert "milk" in replies[1]
    assert "mil" in replies[2]


def test_scripted_model_picks_private_list_refused_in_shared_room(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action")]),
        "todo.private_notes": ("Private Notes", [("secret gift", "needs_action")]),
    })
    llm = _ScriptedLLM([
        [("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": "read", "list": "Private Notes"}}])],
        [("tool_calls", [{"id": "c2", "name": "lists", "args": {"action": "read", "list": "todo.private_notes"}}])],
    ])
    app, cfg, _local, ha, _ = _make_app(
        tmp_path, fake_ha=ha, list_settings={"private": ["Private Notes"]}, llm_client=llm,
    )
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@adult_one:example.org", "method": "voice", "score": 0.95})
                await s.recv()
                for idx, text in enumerate(("read my lists to me", "my lists")):
                    await s.send({
                        "type": "turn.start", "turn_id": f"priv-{idx}", "input": "text",
                        "speaker": {"account": "@adult_one:example.org"}, "text": text,
                    })
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    for r in replies:
        assert "private list" in r.lower()
        assert "Private Notes" not in r and "secret gift" not in r
    assert not any(c.get("entity_id") == "todo.private_notes" for c in ha.calls)


def test_scripted_model_calls_twice_is_safe(tmp_path: Path) -> None:
    # 1. Two lists calls in the same step (attempting to bypass multi-remove confirmation) -> 0 writes!
    ha1 = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "needs_action")])})
    llm1 = _ScriptedLLM([
        [("tool_calls", [
            {"id": "c1", "name": "lists", "args": {"action": "remove", "items": ["milk"], "list": "shopping list"}},
            {"id": "c2", "name": "lists", "args": {"action": "remove", "items": ["bread"], "list": "shopping list"}},
        ])],
    ])
    app1, cfg1, _local1, ha1, _ = _make_app(tmp_path / "batch", fake_ha=ha1, llm_client=llm1)

    # 2. Model scripted to call lists again on step 2 -> step 2 never runs because direct_reply stops after step 1!
    ha2 = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "needs_action")])})
    llm2 = _ScriptedLLM([
        [("tool_calls", [{"id": "s1", "name": "lists", "args": {"action": "remove", "items": ["milk"], "list": "shopping list"}}])],
        [("tool_calls", [{"id": "s2", "name": "lists", "args": {"action": "remove", "items": ["bread"], "list": "shopping list"}}])],
    ])
    app2, cfg2, local2, ha2, _ = _make_app(tmp_path / "step2", fake_ha=ha2, llm_client=llm2)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg1.brain.startup()
        try:
            async with _WSSession(app1) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "d1", "input": "text", "text": "get rid of milk and bread from the shopping list"})
                replies["same_step"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg1.brain.shutdown()

        await cfg2.brain.startup()
        try:
            async with _WSSession(app2) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "d2", "input": "text", "text": "cancel milk from the shopping list"})
                replies["second_step"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg2.brain.shutdown()

    asyncio.run(case())
    assert ha1.write_ops() == []
    assert ha1.active_summaries("todo.shopping_list") == ["milk", "bread"]
    assert "haven't changed anything" in replies["same_step"]
    assert len(local2.requests) == 1
    assert ha2.write_ops() == ["todo_remove_item"]
    assert ha2.active_summaries("todo.shopping_list") == ["bread"]
    assert replies["second_step"] == "Removed milk from Shopping List."


def test_scripted_model_claims_success_without_calling_is_caught(tmp_path: Path) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    llm = _ScriptedLLM([
        [("text", "Done, I removed milk from the shopping list.")],
        [("text", '{"asks": "change"}')],
        [("text", "I already removed milk from the shopping list.")],
    ])
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, llm_client=llm)
    reply = ""

    async def case() -> None:
        nonlocal reply
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "claim-1", "input": "text", "text": "cancel the milk from the shopping list"})
                reply = _text_of(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.write_ops() == []
    assert ha.active_summaries("todo.shopping_list") == ["milk"]
    assert "Done" not in reply and "removed milk" not in reply
    assert "haven't done or checked anything" in reply


def test_evals_lists_wired_and_massive_modes(tmp_path: Path) -> None:
    wired = run_wired_eval()
    assert wired.total == 60
    assert wired.failures == [], wired.failures

    massive_file = tmp_path / "massive_sample.jsonl"
    rows = [
        {"id": "1", "intent": "lists_createoradd", "utt": "add milk to the shopping list"},
        {"id": "2", "intent": "lists_createoradd", "utt": "reopen groceries and add milk"},
        {"id": "3", "intent": "lists_query", "utt": "what's on the shopping list"},
        {"id": "4", "intent": "lists_query", "utt": "what are all the lists i have"},
        {"id": "5", "intent": "lists_remove", "utt": "cancel the milk from the shopping list"},
        {"id": "6", "intent": "lists_remove", "utt": "get rid of bread"},
        {"id": "7", "intent": "weather_query", "utt": "what is the weather today"},
        {"id": "8", "intent": "iot_hue_lightoff", "utt": "turn off the kitchen light"},
        {"id": "9", "intent": "calendar_set", "utt": "add a dentist meeting to my calendar"},
    ]
    massive_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Code-only MASSIVE run: plain shapes match; non-list requests have 0 wrongly claimed.
    code_sum = run_massive_eval(massive_file)
    assert code_sum.list_total == 6
    assert code_sum.list_code_right == 2
    assert code_sum.list_wrong == 0
    assert code_sum.list_handed_on == 4
    assert code_sum.other_total == 3
    assert code_sum.other_wrongly_claimed == 0

    # Two-stage MASSIVE run with chat model: all 6 list requests get right action, 0 non-list wrongly claimed.
    full_sum = run_massive_eval(massive_file, chat_model=FakeListsChatModel())
    assert full_sum.list_right == 5
    assert full_sum.list_asked == 1  # "get rid of bread" has no list name -> asks
    assert full_sum.list_wrong == 0
    assert full_sum.list_code_right == 2
    assert full_sum.list_model_right == 3
    assert full_sum.other_wrongly_claimed == 0
    report = format_massive_summary(full_sum)
    assert "right     = 5/6" in report
    assert "asked     = 1/6" in report
    assert "false_claims=0/3 (0.000%)" in report


@pytest.mark.parametrize(("said", "action", "answer"), [
    ("start a new list for the party", "make_list", "I can't make a new list."),
    ("delete my shopping list", "delete_list", "I can't delete a whole list."),
])
def test_making_or_deleting_a_whole_list_is_answered_honestly_and_changes_nothing(
    tmp_path: Path, said: str, action: str, answer: str,
) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    llm = _ScriptedLLM([[("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": action, "items": ["milk"], "list": "shopping list"}}])]])
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, llm_client=llm)

    async def case() -> str:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "m1", "input": "text", "text": said})
                return _text_of(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    assert asyncio.run(case()).startswith(answer)
    assert ha.write_ops() == [] and ha.active_summaries("todo.shopping_list") == ["milk"]


def test_round3_decision_splitting_correction_clear_all_and_list_fit(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")]),
        "todo.to_do_list": ("To-Do List", [("call dentist", "needs_action")]),
    })
    router = _ListsDecisionClient()
    app, cfg, local, ha, _ = _make_app(tmp_path / "split", fake_ha=ha, decision_client=router)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["two"] = await say("s1", "add tea and coffee to the shopping list")
                replies["fix_one"] = await say("s2", "no, that's one thing")
                replies["one"] = await say("s3", "add mac and cheese to the shopping list")
                replies["fix_two"] = await say("s4", "no, those are two things")
                replies["salt"] = await say("s5", "add salt and pepper to the shopping list")
                replies["todo"] = await say("s6", "what's on my to do list?")
                replies["groc"] = await say("s7", "add oats to the grocery list")
                replies["make"] = await say("s8", "make a new list called holidays")
                replies["del"] = await say("s9", "delete the list")
                replies["clr_ask"] = await say("s10", "clear the shopping list")
                replies["clr_yes"] = await say("s11", "yes")
                replies["clr_undo"] = await say("s12", "undo that")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "as two items" in replies["two"] and "tea and coffee" in replies["two"]
    assert "one item, tea and coffee" in replies["fix_one"]
    assert "as one item" in replies["one"] and "mac and cheese" in replies["one"]
    assert "two items, mac and cheese" in replies["fix_two"]
    assert "as one item" in replies["salt"] and "salt and pepper" in replies["salt"]
    assert "call dentist" in replies["todo"]
    assert "Added oats to Shopping List." in replies["groc"]
    assert replies["make"].startswith("I can't make a new list.")
    assert replies["del"].startswith("I can't delete a whole list.")
    assert "Clear all " in replies["clr_ask"] and "Shopping List?" in replies["clr_ask"]
    assert "Cleared " in replies["clr_yes"] and "ticked" not in replies["clr_yes"]
    assert "Undid that: put " in replies["clr_undo"]
    assert "bread" in ha.completed_summaries("todo.shopping_list")
    assert "milk" in ha.active_summaries("todo.shopping_list")


def test_round3_model_keeps_compound_and_two_fitting_lists_ask(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.weekend_shopping": ("Weekend Shopping", []),
    })
    llm = _ScriptedLLM([
        [("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": "add", "items": ["salt and pepper"], "list": "shopping list"}}])],
    ])
    app, cfg, _local, ha, _ = _make_app(tmp_path / "fit", fake_ha=ha, llm_client=llm)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                for tid, text in (
                    ("f1", "add flour to the grocery list"),
                    ("f2", "cancel"),
                    ("f3", "please put salt and pepper in my shopping list"),
                ):
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "Which list:" in replies[0] and "Shopping List" in replies[0] and "Weekend Shopping" in replies[0]
    assert replies[1] == "Okay."
    assert ha.active_summaries("todo.shopping_list") == ["salt and pepper"]
    assert "as one item" in replies[2]


def test_round3_no_model_hands_on_ambiguous_and_cannot_continue_private_in_shared_room(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", []),
        "todo.private_notes": ("Private Notes", [(f"s{i}", "needs_action") for i in range(1, 8)]),
    })
    app, cfg, local, ha, handler = _make_app(
        tmp_path / "nomodel", fake_ha=ha, list_settings={"private": ["Private Notes"]},
    )
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "a1", "input": "text", "text": "add milk and eggs to the shopping list"})
                replies["amb_handon"] = _text_of(await s.until("reply.done"))
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "p1", "input": "text", "text": "read the private notes list"})
                replies["p1"] = _text_of(await s.until("reply.done"))
            # Simulate open private read carried into a shared room: must refuse without reading or naming items.
            from onmysayso_tools.form import FormKey, OpenForm
            from onmysayso_tools.list_skill import ListTurnEnv, decide_list_access
            key = FormKey("room-gw", "Adult One")
            handler.form_store.put(key, OpenForm("lists", {"action": "read_more", "list_entity_id": "todo.private_notes", "list_name": "Private Notes", "items": ("s6", "s7")}, "continue", private=True))
            calls_before = len(ha.calls)
            resp = handler.handle_open(
                "go on",
                ListTurnEnv(key=key, dispatch=lambda _a: pytest.fail("must not dispatch"), settings=ListSettings(private=frozenset({"Private Notes"})), shared_room=True, policy=decide_list_access),
            )
            assert resp is not None and resp.kind == "refused"
            assert "Private Notes" not in resp.spoken and "s6" not in resp.spoken
            assert len(ha.calls) == calls_before
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.active_summaries("todo.shopping_list") == []  # code alone did not guess "milk and eggs"
    assert len(local.requests) >= 1  # handed on to chat model
    assert "s1" in replies["p1"] and "and 2 more, go on?" in replies["p1"]


def test_many_phrasings_per_action_via_decision_model_with_zero_llm_calls(tmp_path: Path) -> None:
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")]),
        "todo.to_do_list": ("To-Do List", [("call dentist", "needs_action")]),
    })
    router = _ListsDecisionClient()
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha, decision_client=router)
    replies: list[tuple[str, str]] = []

    phrasings = (
        ("a1", "add apples to the shopping list"),
        ("a2", "please put pears on the shopping list"),
        ("a3", "could you add oats, honey to the grocery list?"),
        ("a4", "just add tea and coffee to the shopping list"),
        ("a5", "add mac and cheese to the shopping list please"),
        ("a6", "put lightbulbs onto the to-do list"),
        ("c1", "is apples on the shopping list?"),
        ("c2", "are pears on the grocery list?"),
        ("c3", "is saffron on the shopping list?"),
        ("r1", "read the shopping list"),
        ("r2", "read me the shopping list"),
        ("r3", "what's on my to do list?"),
        ("r4", "list the items on the shopping list"),
        ("r5", "what lists do we have?"),
        ("r6", "show all my lists"),
        ("rm1", "take pears off the shopping list"),
        ("rm2", "remove honey from the shopping list"),
        ("rm3", "take oats off of the shopping list"),
        ("cl1", "clear the shopping list"),
        ("cl2", "no"),
        ("cl3", "empty the shopping list"),
        ("cl4", "yes"),
        ("u1", "undo that"),
    )

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                for tid, text in phrasings:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    replies.append((tid, _text_of(await s.until("reply.done"))))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    by_id = dict(replies)
    assert local.requests == []
    assert router.split_calls  # decision model resolved ambiguous "X and Y" items
    assert "Added apples" in by_id["a1"]
    assert "Added pears" in by_id["a2"]
    assert "Added oats and honey" in by_id["a3"]
    assert "as two items" in by_id["a4"]
    assert "as one item" in by_id["a5"]
    assert "Added lightbulbs to To-Do List." in by_id["a6"]
    assert "Yes, apples is on Shopping List." in by_id["c1"]
    assert "Yes, pears is on Shopping List." in by_id["c2"]
    assert "No, saffron is not on Shopping List." in by_id["c3"]
    assert "On Shopping List:" in by_id["r1"]
    assert "On Shopping List:" in by_id["r2"]
    assert "call dentist" in by_id["r3"] and "lightbulbs" in by_id["r3"]
    assert "On Shopping List:" in by_id["r4"]
    assert "Shopping List" in by_id["r5"] and "To-Do List" in by_id["r5"]
    assert "Shopping List" in by_id["r6"]
    assert "Removed pears" in by_id["rm1"]
    assert "Removed honey" in by_id["rm2"]
    assert "Removed oats" in by_id["rm3"]
    assert "Clear all " in by_id["cl1"]
    assert "left everything" in by_id["cl2"]
    assert "Clear all " in by_id["cl3"]
    assert "Cleared " in by_id["cl4"]
    assert "Undid that: put " in by_id["u1"]
    assert "milk" in ha.active_summaries("todo.shopping_list")
    assert "bread" in ha.completed_summaries("todo.shopping_list")


def test_adult_with_private_memory_facts(tmp_path: Path) -> None:
    """Private memory blocks hosted decision routing (privacy rule unchanged) while code step and local router still work."""
    from onmysayso_memory.memory import Event

    # 1. Hosted-only decision router: plain shape runs in code (0 hosted, 0 LLM calls);
    #    ambiguous "X and Y" MUST NOT call the hosted router because memory holds private facts.
    ha_hosted = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    hosted_router = _ListsDecisionClient()
    app_h, cfg_h, local_h, ha_hosted, _ = _make_app(
        tmp_path / "hosted_only", fake_ha=ha_hosted, decision_client=hosted_router,
    )
    # 2. With a local decision client: ambiguous "X and Y" routes locally with 0 hosted calls and 0 chat LLM calls.
    ha_local = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    hosted_router2 = _ListsDecisionClient()
    local_router2 = _ListsDecisionClient()
    app_l, cfg_l, local_l, ha_local, _ = _make_app(
        tmp_path / "with_local",
        fake_ha=ha_local,
        decision_client=hosted_router2,
        local_decision_client=local_router2,
    )
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg_h.brain.startup()
        try:
            cfg_h.brain._log_memory.append(Event(
                session_id="priv-seed", said_by="Adult One", kind="remember",
                text="private clinic appointment on Thursday", visibility="person",
            ))
            async with _WSSession(app_h) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "pm-1", "input": "text", "text": "add milk to the shopping list"})
                replies["h_plain"] = _text_of(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "pm-2", "input": "text", "text": "add eggs and butter to the shopping list"})
                replies["h_amb"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg_h.brain.shutdown()

        await cfg_l.brain.startup()
        try:
            cfg_l.brain._log_memory.append(Event(
                session_id="priv-seed", said_by="Adult One", kind="remember",
                text="private clinic appointment on Thursday", visibility="person",
            ))
            async with _WSSession(app_l) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "pl-1", "input": "text", "text": "add milk to the shopping list"})
                replies["l_plain"] = _text_of(await s.until("reply.done"))
                await s.send({"type": "turn.start", "turn_id": "pl-2", "input": "text", "text": "add eggs and butter to the shopping list"})
                replies["l_amb"] = _text_of(await s.until("reply.done"))
        finally:
            await cfg_l.brain.shutdown()

    asyncio.run(case())
    # A private memory no longer keeps the hosted router from being asked which skill the words are for. It is never shown
    # the memory, and it is not asked the skill's own later questions.
    assert "clinic" not in json.dumps([hosted_router.choose_calls, hosted_router2.choose_calls])
    assert hosted_router.split_calls == [] and hosted_router2.split_calls == []
    # Plain shape worked in code with 0 chat LLM calls even with private memory.
    assert "Added milk to Shopping List." in replies["h_plain"]
    assert ha_hosted.active_summaries("todo.shopping_list") == ["milk"]
    # Without a local decision client, ambiguous shape fell through to the local chat LLM (privacy rule preserved).
    assert len(local_h.requests) >= 1
    # With a local decision client, ambiguous shape was resolved locally with 0 chat LLM calls.
    assert local_l.requests == []
    assert local_router2.split_calls
    assert ha_local.active_summaries("todo.shopping_list") == ["milk", "eggs", "butter"]
    assert "as two items" in replies["l_amb"]


# ------------------------------------------------------------------ Review regression tests


def test_review_1_uid_addressing_with_duplicate_ticked_and_active_milk(tmp_path: Path) -> None:
    """With 'milk' ticked (uid-1) and 'milk' added again (uid-2), tick, undo, and clear-ticked act by uid."""
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "completed")])})
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # 1. Add second "milk" (uid-2) while uid-1 is completed, then undo -> removes uid-2, keeps uid-1 completed.
                replies.append(await say("u1", "add milk to the shopping list"))
                assert ha.active_summaries("todo.shopping_list") == ["milk"]
                assert ha.completed_summaries("todo.shopping_list") == ["milk"]
                replies.append(await say("u2", "undo that"))
                assert ha.active_summaries("todo.shopping_list") == []
                assert ha.completed_summaries("todo.shopping_list") == ["milk"]

                # 2. Add second "milk" again (uid-3), tick it, undo -> uid-3 becomes active, uid-1 stays completed.
                replies.append(await say("u3", "add milk to the shopping list"))
                replies.append(await say("u4", "tick off milk on the shopping list"))
                assert ha.active_summaries("todo.shopping_list") == []
                assert ha.completed_summaries("todo.shopping_list") == ["milk", "milk"]
                replies.append(await say("u5", "undo that"))
                assert ha.active_summaries("todo.shopping_list") == ["milk"]
                assert ha.completed_summaries("todo.shopping_list") == ["milk"]

                # 3. Clear ticked -> removes ONLY completed uid-1, leaving active uid-3 intact!
                replies.append(await say("u6", "clear the ticked ones on the shopping list"))
                replies.append(await say("u7", "yes"))
                assert ha.active_summaries("todo.shopping_list") == ["milk"]
                assert ha.completed_summaries("todo.shopping_list") == []

                # 4. Undo clear-ticked -> puts completed milk back WITHOUT ticking the existing active milk!
                replies.append(await say("u8", "undo that"))
                assert ha.active_summaries("todo.shopping_list") == ["milk"]
                assert ha.completed_summaries("todo.shopping_list") == ["milk"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    # Every update/remove call sent to HA addressed an explicit uid, never a bare item name.
    mut_calls = [c for c in ha.calls if c["op"] in ("todo_update_item", "todo_remove_item")]
    assert mut_calls
    assert all(str(c["body"]["item"]).startswith("uid-") for c in mut_calls), mut_calls


def test_review_2_partial_names_never_remove_or_tick_without_asking(tmp_path: Path) -> None:
    """Partial names ('milk' vs 'oat milk', 'cream' vs 'ice cream') never remove or tick; exact/plural still act."""
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [
            ("oat milk", "needs_action"),
            ("ice cream", "needs_action"),
            ("apples", "needs_action"),
        ]),
    })
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["rm_milk"] = await say("p1", "take milk off the shopping list")
                replies["tk_milk"] = await say("p2", "tick off milk on the shopping list")
                replies["rm_cream"] = await say("p3", "remove cream from the shopping list")
                replies["tk_cream"] = await say("p4", "tick off cream")
                assert ha.write_ops() == []
                assert ha.active_summaries("todo.shopping_list") == ["oat milk", "ice cream", "apples"]

                # Exact and plural-equivalent matches STILL act.
                replies["rm_apple"] = await say("p5", "take apple off the shopping list")
                assert ha.active_summaries("todo.shopping_list") == ["oat milk", "ice cream"]

                # With exact "milk" added alongside "oat milk", removing "milk" removes ONLY "milk".
                replies["add_milk"] = await say("p6", "add milk to the shopping list")
                replies["rm_exact"] = await say("p7", "take milk off the shopping list")
                assert ha.active_summaries("todo.shopping_list") == ["oat milk", "ice cream"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "oat milk" in replies["rm_milk"] and "isn't on" in replies["rm_milk"]
    assert "oat milk" in replies["tk_milk"] and "isn't on" in replies["tk_milk"]
    assert "ice cream" in replies["rm_cream"] and "isn't on" in replies["rm_cream"]
    assert "ice cream" in replies["tk_cream"] and "isn't on" in replies["tk_cream"]
    assert "Removed apples" in replies["rm_apple"]
    assert "Removed milk" in replies["rm_exact"]


def test_review_3_clear_confirm_drops_on_other_turn_negations_non_yes_and_changed_item(tmp_path: Path) -> None:
    """Confirm drops on any other turn, keeps on negations, ignores ok/okay/on, and refuses if items changed."""
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")]),
    })
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str, **extra: Any) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text, **extra})
                    return _text_of(await s.until("reply.done"))

                # 1. Negations keep items.
                for idx, neg in enumerate(("no don't", "don't", "no wait", "yes wait no don't")):
                    await say(f"n-ask-{idx}", "clear the shopping list")
                    r = await say(f"n-ans-{idx}", neg)
                    assert "left everything" in r, (neg, r)
                    assert ha.write_ops() == []

                # Asked to wait: nothing is cleared, and the question stays for the answer (test_talk_properties has the rest).
                for idx, held in enumerate(("wait", "hold on")):
                    await say(f"h-ask-{idx}", "clear the shopping list")
                    assert await say(f"h-ans-{idx}", held) == "Okay.", held
                    assert ha.write_ops() == []
                    assert "left everything" in await say(f"h-no-{idx}", "no")

                # 2. "ok", "okay", "on" must NOT clear (and drop the confirm so a following "yes" does nothing).
                for idx, weak in enumerate(("ok", "okay", "on")):
                    await say(f"w-ask-{idx}", "clear the shopping list")
                    await say(f"w-ans-{idx}", weak)
                    await say(f"w-yes-{idx}", "yes")
                    assert ha.write_ops() == [], weak

                # 3. Any other turn (non-list or full wake request) drops the pending confirm.
                await say("o-ask", "clear the shopping list")
                await say("o-other", "what is the weather?")
                await say("o-yes", "yes")
                assert ha.write_ops() == []

                await say("wk-ask", "clear the shopping list")
                await say("wk-other", "add butter to the shopping list", turn_source="wake")
                await say("wk-yes", "yes")
                assert ha.active_summaries("todo.shopping_list") == ["milk", "butter"]

                # 4. Item changed (renamed) between question and yes -> nothing deleted!
                replies["chg_ask"] = await say("c-ask", "clear the shopping list")
                ha._items["todo.shopping_list"][0].summary = "oat milk"
                replies["chg_yes"] = await say("c-yes", "yes")
                assert len(ha._items["todo.shopping_list"]) == 3

                # 5. Ticked item unticked between question and yes -> nothing deleted!
                replies["tk_ask"] = await say("t-ask", "clear the ticked ones on the shopping list")
                ha._items["todo.shopping_list"][1].status = "needs_action"
                replies["tk_yes"] = await say("t-yes", "yes")
                assert len(ha._items["todo.shopping_list"]) == 3

                # 6. Replaced item (same summary, different uid) between question and yes -> nothing deleted!
                ha._items["todo.shopping_list"][1].status = "completed"
                await say("r-ask", "clear the ticked ones on the shopping list")
                ha._items["todo.shopping_list"][1].uid = "uid-replaced-999"
                replies["rep_yes"] = await say("r-yes", "yes")
                assert len(ha._items["todo.shopping_list"]) == 3

                # 7. Real "yes" with unchanged items clears!
                await say("ok-ask", "clear the ticked ones on the shopping list")
                replies["real_yes"] = await say("ok-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == []
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "changed since I asked" in replies["chg_yes"]
    assert "changed since I asked" in replies["tk_yes"]
    assert "changed since I asked" in replies["rep_yes"]
    assert "Cleared 1 ticked item" in replies["real_yes"]


def test_review_4_tick_and_clear_ticked_work_in_code_with_no_chat_model(tmp_path: Path) -> None:
    """Tick variants and clear-ticked run in code with 0 chat model calls; 'remove the ticked items' is never an item."""
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [
            ("milk", "needs_action"),
            ("butter", "needs_action"),
            ("eggs", "needs_action"),
            ("bread", "needs_action"),
            ("jam", "completed"),
        ]),
    })
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["tick_off"] = await say("t1", "tick off milk")
                replies["check_off"] = await say("t2", "check off butter")
                replies["mark_done"] = await say("t3", "mark eggs as done")
                replies["cross_off"] = await say("t4", "cross bread off")
                replies["rm_ticked"] = await say("c1", "remove the ticked items")
                assert "isn't on" not in replies["rm_ticked"]
                replies["rm_ticked_yes"] = await say("c2", "yes")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "Ticked off milk" in replies["tick_off"]
    assert "Ticked off butter" in replies["check_off"]
    assert "Ticked off eggs" in replies["mark_done"]
    assert "Ticked off bread" in replies["cross_off"]
    assert "Clear 5 ticked items" in replies["rm_ticked"]
    assert "Cleared 5 ticked items" in replies["rm_ticked_yes"]
    assert ha.completed_summaries("todo.shopping_list") == []
    assert ha.active_summaries("todo.shopping_list") == []


def test_review_5_non_latin_and_accented_names_preserved_and_compared(tmp_path: Path) -> None:
    """Non-Latin (面包 vs 牛奶) and accented (café NFC/NFD vs cafe) names are kept and compared correctly."""
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["add1"] = await say("u1", "add 面包 to the shopping list")
                replies["add2"] = await say("u2", "add 牛奶 to the shopping list")
                replies["add3"] = await say("u3", "add café to the shopping list")
                replies["dup_nfd"] = await say("u4", "add cafe\u0301 to the shopping list")
                replies["chk_ok"] = await say("u5", "is 面包 on the shopping list?")
                replies["chk_no"] = await say("u6", "is 米饭 on the shopping list?")
                replies["rm_plain"] = await say("u7", "take cafe off the shopping list")
                replies["tk_bread"] = await say("u8", "tick off 面包 on the shopping list")
                replies["rm_milk"] = await say("u9", "remove 牛奶 from the shopping list")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    assert "Added 面包" in replies["add1"]
    assert "Added 牛奶" in replies["add2"]
    assert "Added café" in replies["add3"]
    assert "already on" in replies["dup_nfd"]
    assert "Yes, 面包" in replies["chk_ok"]
    assert "No, 米饭" in replies["chk_no"]
    assert "isn't on" in replies["rm_plain"]  # unaccented "cafe" does NOT delete "café"
    assert "Ticked off 面包" in replies["tk_bread"]
    assert "Removed 牛奶" in replies["rm_milk"]
    assert ha.completed_summaries("todo.shopping_list") == ["面包"]
    assert ha.active_summaries("todo.shopping_list") == ["café"]


def test_review_6_private_list_contents_stay_out_of_history_memory_and_hosted(tmp_path: Path) -> None:
    """Accessing a private list marks the turn private so contents never reach hosted models, household history, or unredacted logs."""
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action")]),
        "todo.gift_ideas": ("Gift Ideas", [("secret surprise watch", "needs_action")]),
    })

    def _build_env(sub: str, hosted_llm: Any, local_llm: Any) -> tuple[Any, Any]:
        root = tmp_path / sub
        raw: dict[str, Any] = {
            "version": 1,
            "state_dir": str(root / "state"),
            "turn_deadline_s": 5.0,
            "time_scale": 1.0,
            "devices": [
                {"device_id": "personal-adult", "token_sha256": _sha("personal-secret-token"), "user": "Adult One", "ceiling": "adult"},
            ],
            "llm": {"url": "http://127.0.0.1:9", "model": "stub-local", "private_capable": True},
            "hosted": {"url": "http://127.0.0.1:9", "model": "stub-hosted", "prefer": True},
            "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
            "debug": {"save_requests": True},
            "decisions": {"router": "auto", "routes": ["lists"]},
            "skills": {"lists": {"private": ["Gift Ideas"]}},
        }
        hh_cfg = parse_config(raw, _config_dir=root)
        cfg = build_household_config(hh_cfg, skills=SkillRegistry(load_builtin_routes(hh_cfg.decisions.routes, skill_settings=hh_cfg.skills)))
        cfg.brain._local_llm = local_llm  # type: ignore[union-attr]
        cfg.brain._hosted_llm = hosted_llm  # type: ignore[union-attr]
        cfg.brain._ha = ha  # type: ignore[union-attr]
        return create_app(cfg), cfg

    # Env A: code path read of private list -> following ordinary turn -> public Shopping List read.
    hosted_a = _ScriptedLLM([[("text", "It is sunny.")]])
    local_a = _ScriptedLLM([[("text", "Sunny locally.")]])
    app_a, cfg_a = _build_env("code", hosted_a, local_a)

    # Env B: hosted chat-model tool path calling lists(Gift Ideas) -> following ordinary turn -> public Shopping List read.
    hosted_b = _ScriptedLLM([
        [("tool_calls", [{"id": "c1", "name": "lists", "args": {"action": "read", "list": "Gift Ideas"}}])],
        [("text", "It is cloudy.")],
    ])
    local_b = _ScriptedLLM([[("text", "Cloudy locally.")]])
    app_b, cfg_b = _build_env("model", hosted_b, local_b)
    replies: dict[str, str] = {}

    from onmysayso_memory.memory import Viewer

    mem_checks: dict[str, tuple[list[Any], list[Any], list[Any]]] = {}

    async def case() -> None:
        hosted_viewer = Viewer("Adult One", local=False)
        other_viewer = Viewer("Adult Two", local=True)
        await cfg_a.brain.startup()
        try:
            async with _WSSession(app_a) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say_a(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["code_priv"] = await say_a("pr-1", "read the gift ideas list")
                replies["after_code"] = await say_a("pr-2", "what is the weather?")
                replies["public_a"] = await say_a("pub-1", "read the shopping list")
            cfg_a.brain._memory_policy.flush()
            mem_checks["code"] = (
                cfg_a.brain._log_memory.search("secret surprise watch", hosted_viewer, scope="household"),
                cfg_a.brain._log_memory.search("secret surprise watch", other_viewer, scope="household"),
                cfg_a.brain._log_memory.search("milk", other_viewer, scope="household"),
            )
        finally:
            await cfg_a.brain.shutdown()

        await cfg_b.brain.startup()
        try:
            async with _WSSession(app_b) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say_b(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                replies["model_priv"] = await say_b("pr-3", "read me back what's on my Gift Ideas list")
                replies["after_model"] = await say_b("pr-4", "what is the weather?")
                replies["public_b"] = await say_b("pub-2", "read the shopping list")
            cfg_b.brain._memory_policy.flush()
            mem_checks["model"] = (
                cfg_b.brain._log_memory.search("secret surprise watch", hosted_viewer, scope="household"),
                cfg_b.brain._log_memory.search("secret surprise watch", other_viewer, scope="household"),
                cfg_b.brain._log_memory.search("milk", other_viewer, scope="household"),
            )
        finally:
            await cfg_b.brain.shutdown()

    asyncio.run(case())
    assert "secret surprise watch" in replies["code_priv"]
    assert "secret surprise watch" in replies["model_priv"]
    assert "milk" in replies["public_a"] and "milk" in replies["public_b"]
    # Hosted model tool path ran step 1, and NEVER saw the private list contents on step 2 or on the next turn!
    assert len(hosted_b.requests) >= 1
    for hosted in (hosted_a, hosted_b):
        hosted_blob = json.dumps(hosted.requests)
        assert "secret surprise watch" not in hosted_blob
    # Request logs mark private list turns private=True and public Shopping List turns private=False.
    for sub, priv_id, pub_id in (("code", "pr-1", "pub-1"), ("model", "pr-3", "pub-2")):
        log_files = list((tmp_path / sub / "state" / "request-log").glob("requests-*.jsonl"))
        assert log_files
        records = [json.loads(line) for line in log_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        by_turn = {r["turn_id"]: r for r in records}
        assert by_turn[priv_id]["private"] is True, (sub, by_turn[priv_id])
        assert by_turn[pub_id]["private"] is False, (sub, by_turn[pub_id])
    # Marked moments tainted all private list turns and stripped heard/reply text.
    for sub, cfg in (("code", cfg_a), ("model", cfg_b)):
        recent = [t for dq in cfg.brain._marked_moments._recent.values() for t in dq]
        assert not any("secret surprise watch" in t.reply for t in recent)
        assert any(t.tainted and t.heard == "" and t.reply == "" for t in recent)
        # Memory holds NO event visible to a hosted viewer or another household member containing private list contents.
        priv_hosted, priv_other, pub_other = mem_checks[sub]
        assert not any("secret surprise watch" in str(e.text) for e in priv_hosted)
        assert not any("secret surprise watch" in str(e.text) for e in priv_other)
        # Public Shopping List turn is stored as household-visible (sanity check that search actually works).
        assert any("milk" in str(e.text) for e in pub_other)


def test_review_7_tv_and_lowered_refusals_through_gateway(tmp_path: Path) -> None:
    """Both possible-TV turns and lowered/reduced-trust turns are refused for every list action with zero writes or reads."""
    from onmysayso_tools.form import FormKey
    from onmysayso_tools.list_skill import ListTurnEnv, decide_list_access

    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")])})
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await s.send({"type": "speaker.identify", "account": "@adult_one:example.org", "method": "voice", "score": 0.95})
                await s.recv()

                async def say(tid: str, text: str, **extra: Any) -> str:
                    msg: dict[str, Any] = {"type": "turn.start", "turn_id": tid, "input": "text", "text": text, **extra}
                    await s.send(msg)
                    return _text_of(await s.until("reply.done"))

                # 1. Television refusal (media playing + unrecognized voice).
                cfg.brain._ha.any_playing = lambda _players: True  # type: ignore[attr-defined]
                for act, phr in (
                    ("read", "read the shopping list"),
                    ("add", "add popcorn to the shopping list"),
                    ("tick", "tick off milk on the shopping list"),
                    ("remove", "take milk off the shopping list"),
                    ("clear", "clear the ticked ones on the shopping list"),
                ):
                    replies[f"tv_{act}"] = await say(f"tv-{act}", phr, turn_source="wake")

                # 2. Lowered / reduced-trust refusals (privacy_hint="teen" and "restricted" on identified adult account).
                cfg.brain._ha.any_playing = lambda _players: False  # type: ignore[attr-defined]
                for hint in ("teen", "restricted"):
                    for act, phr in (
                        ("read", "read the shopping list"),
                        ("add", "add popcorn to the shopping list"),
                        ("tick", "tick off milk on the shopping list"),
                        ("remove", "take milk off the shopping list"),
                        ("clear", "clear the ticked ones on the shopping list"),
                    ):
                        replies[f"low_{hint}_{act}"] = await say(
                            f"low-{hint}-{act}", phr,
                            privacy_hint=hint,
                            speaker={"account": "@adult_one:example.org"},
                        )
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert ha.calls == []  # neither reads nor writes reached Home Assistant
    assert ha.active_summaries("todo.shopping_list") == ["milk"]
    assert ha.completed_summaries("todo.shopping_list") == ["bread"]
    for act in ("read", "add", "tick", "remove", "clear"):
        assert "not allowed" in replies[f"low_teen_{act}"].lower(), replies[f"low_teen_{act}"]
        assert "not allowed" in replies[f"low_restricted_{act}"].lower(), replies[f"low_restricted_{act}"]
        assert "local heard:" in replies[f"tv_{act}"].lower(), replies[f"tv_{act}"]

    # Direct ListSkill / policy check: even on profile="adult", perhaps_the_tv=True or lowered=True refuses every action.
    skill = ListSkill()
    key = FormKey("dev", "Adult One")
    for flag_name, kw in (("tv", {"perhaps_the_tv": True}), ("lowered", {"lowered": True})):
        env = ListTurnEnv(
            key=key,
            dispatch=lambda _a: pytest.fail("must not dispatch"),
            profile="adult",
            policy=decide_list_access,
            **kw,
        )
        for phr in (
            "read the shopping list",
            "add popcorn to the shopping list",
            "tick off milk on the shopping list",
            "take milk off the shopping list",
            "clear the ticked ones on the shopping list",
        ):
            r = skill.handle(phr, env)
            assert r.kind == "refused" and "not allowed" in r.spoken.lower(), (flag_name, phr, r)


# ------------------------------------------------------------------ Round 2 regression tests


def test_round2_1_only_whole_sentence_yes_or_no_answers_list_question(tmp_path: Path) -> None:
    """Only whole-sentence yes/no answers a list question; natural yeses clear; unrelated sentences drop and run normally."""
    import time as _time

    from onmysayso_tools.list_parser import parse_yes_no_answer

    # Direct parser check for natural yeses and non-answers (both modes).
    for yes_phrase in ("yes clear it", "yes, clear the list", "yes do it", "yeah go ahead"):
        assert parse_yes_no_answer(yes_phrase, mode="confirm") == "yes", yes_phrase
    for non_answer in (
        "cancel the timer",
        "stop the alarm",
        "stop the music",
        "what time is it, no rush",
        "don't forget to call mom",
        "no, add eggs to the shopping list",
    ):
        assert parse_yes_no_answer(non_answer, mode="confirm") is None, non_answer
        assert parse_yes_no_answer(non_answer, mode="continue") is None, non_answer

    # 1. Unrelated turns drop pending confirm and run as normal turns (including real timer cancel,
    #    real ringing alarm stop, real music stop via quieter, chat LLM, and "no, add eggs...").
    twelve = [(f"item{i}", "needs_action") for i in range(1, 8)]
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed"), *twelve]),
    })
    llm = _ScriptedLLM([
        # a) "cancel the timer" (tool call + spoken reply)
        [("tool_calls", [{"id": "tc1", "name": "cancel_timer", "args": {}}])],
        [("text", "Timer cancelled.")],
        # a) follow-up "yes"
        [("text", "Yes to what?")],
        # b) follow-up "yes" after ringing alarm stop
        [("text", "Yes to what?")],
        # c) "stop the music"
        [("text", "Nothing is playing.")],
        # c) follow-up "yes"
        [("text", "Yes to what?")],
        # d) "what time is it, no rush"
        [("text", "It is noon.")],
        # d) follow-up "yes"
        [("text", "Yes to what?")],
        # e) "don't forget to call mom"
        [("text", "Okay, noted.")],
        # e) follow-up "yes"
        [("text", "Yes to what?")],
        # f) "no, add eggs to the shopping list"
        [("tool_calls", [{"id": "e1", "name": "lists", "args": {"action": "add", "items": ["eggs"], "list": "shopping list"}}])],
        # f) follow-up "yes"
        [("text", "Yes to what?")],
        # g) "what time is it, no rush" after paging ask
        [("text", "Still noon.")],
        # g) follow-up "yes"
        [("text", "Yes to what?")],
    ])
    app, cfg, local, ha, _ = _make_app(
        tmp_path / "nonans", fake_ha=ha, routes=["timers", "lists"], llm_client=llm,
    )

    # Also test natural yeses actually clearing through the gateway.
    replies: dict[str, str] = {}

    async def case_non_answers() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # a) "cancel the timer" with a real running timer.
                cfg.brain._sched.set_timer("personal-adult", 300, label="5 minutes", owner="adult one")
                assert cfg.brain._sched.remaining("personal-adult", owner="adult one")
                replies["ask_a"] = await say("a-ask", "clear the ticked ones on the shopping list")
                replies["cancel_timer"] = await say("a-cmd", "cancel the timer")
                replies["yes_a"] = await say("a-yes", "yes")
                assert not cfg.brain._sched.remaining("personal-adult", owner="adult one")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # b) "stop the alarm" with an alarm ACTUALLY ringing.
                tid = cfg.brain._sched.set_entry(
                    "personal-adult", kind="alarm", due_epoch=_time.time() - 5.0,
                    label="morning alarm", owner="adult one", wall_time="06:30",
                )
                await cfg.brain._sched._try_fire(tid)
                assert cfg.brain._sched.is_ringing("personal-adult")
                replies["ask_b"] = await say("b-ask", "clear the ticked ones on the shopping list")
                replies["stop_alarm"] = await say("b-cmd", "stop the alarm")
                replies["yes_b"] = await say("b-yes", "yes")
                assert not cfg.brain._sched.is_ringing("personal-adult")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # c) "stop the music" (must drop the question and run as a normal turn, NOT answer "no").
                reqs_before_music = len(local.requests)
                replies["ask_c"] = await say("c-ask", "clear the ticked ones on the shopping list")
                replies["stop_music"] = await say("c-cmd", "stop the music")
                replies["yes_c"] = await say("c-yes", "yes")
                assert len(local.requests) > reqs_before_music
                assert "left the ticked" not in replies["stop_music"].lower()
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # d) "what time is it, no rush"
                reqs_before_time = len(local.requests)
                replies["ask_d"] = await say("d-ask", "clear the ticked ones on the shopping list")
                replies["time"] = await say("d-cmd", "what time is it, no rush")
                replies["yes_d"] = await say("d-yes", "yes")
                assert len(local.requests) > reqs_before_time
                assert "noon" in replies["time"].lower()
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # e) "don't forget to call mom"
                reqs_before_mom = len(local.requests)
                replies["ask_e"] = await say("e-ask", "clear the ticked ones on the shopping list")
                replies["mom"] = await say("e-cmd", "don't forget to call mom")
                replies["yes_e"] = await say("e-yes", "yes")
                assert len(local.requests) > reqs_before_mom
                assert "left the ticked" not in replies["mom"].lower()
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # f) "no, add eggs to the shopping list"
                replies["ask_f"] = await say("f-ask", "clear the ticked ones on the shopping list")
                replies["no_add"] = await say("f-cmd", "no, add eggs to the shopping list")
                replies["yes_f"] = await say("f-yes", "yes")
                assert "eggs" in ha.active_summaries("todo.shopping_list")
                assert "Added eggs" in replies["no_add"]
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # g) Continue paging also drops on non-answer sentence.
                reqs_before_pg = len(local.requests)
                replies["pg_ask"] = await say("g-ask", "what's on the shopping list?")
                assert "go on?" in replies["pg_ask"]
                replies["pg_int"] = await say("g-cmd", "what time is it, no rush")
                replies["pg_yes"] = await say("g-yes", "yes")
                assert len(local.requests) > reqs_before_pg
                assert "Next on Shopping List" not in replies["pg_yes"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case_non_answers())
    assert "Clear 1 ticked item" in replies["ask_a"]
    assert "left the ticked" not in replies["cancel_timer"].lower()
    assert replies["stop_alarm"] == "Alarm stopped."
    assert ha.completed_summaries("todo.shopping_list") == ["bread"]
    assert "eggs" in ha.active_summaries("todo.shopping_list")

    # 2. Natural yeses actually clear through the gateway.
    for idx, yes_text in enumerate(("yes clear it", "yes, clear the list", "yes do it", "yeah go ahead")):
        ha_y = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")])})
        app_y, cfg_y, local_y, ha_y, _ = _make_app(tmp_path / f"yes-{idx}", fake_ha=ha_y)

        async def case_yes(app_i: Any, cfg_i: Any, txt: str, i: int) -> str:
            await cfg_i.brain.startup()
            try:
                async with _WSSession(app_i) as s:
                    await s.hello("personal-adult", "personal-secret-token")
                    await s.send({"type": "turn.start", "turn_id": f"y-{i}-a", "input": "text", "text": "clear the ticked ones on the shopping list"})
                    _text_of(await s.until("reply.done"))
                    await s.send({"type": "turn.start", "turn_id": f"y-{i}-b", "input": "text", "text": txt})
                    return _text_of(await s.until("reply.done"))
            finally:
                await cfg_i.brain.shutdown()

        r = asyncio.run(case_yes(app_y, cfg_y, yes_text, idx))
        assert local_y.requests == []
        assert "Cleared 1 ticked item" in r, (yes_text, r)
        assert ha_y.completed_summaries("todo.shopping_list") == [], (yes_text, r)


def test_round2_2_pending_list_question_expires_on_early_returns_in_brain(tmp_path: Path) -> None:
    """A pending list question expires on turns that return early in brain.py."""
    import time as _time

    from household.confirm import ConfirmKey, ConfirmOffer
    from household.forget import Asked
    from household.skill_offers import OfferKey, StoredOffer
    from onmysayso_tools.form import FormKey

    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")])})
    llm = _ScriptedLLM([[("text", "Nothing pending.")] for _ in range(10)])
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, llm_client=llm)
    form_key = FormKey("personal-adult", "Adult One")

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                async def ask_clear(tag: str) -> None:
                    r = await say(f"{tag}-ask", "clear the ticked ones on the shopping list")
                    assert "Clear 1 ticked item" in r
                    assert cfg.brain._form_store.peek(form_key) is not None

                # 1. "that was wrong" (parse_mark early return)
                await ask_clear("mark")
                await say("mark-int", "that was wrong")
                assert cfg.brain._form_store.peek(form_key) is None
                await say("mark-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 2. "what can you do" (listing early return)
                await ask_clear("help")
                r_help = await say("help-int", "what can you do?")
                assert r_help
                assert cfg.brain._form_store.peek(form_key) is None
                await say("help-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 3. "stop socratic mode" (mode_directive early return)
                await ask_clear("soc")
                r_soc = await say("soc-int", "stop socratic mode")
                assert "Socratic dialogue is off." in r_soc
                assert cfg.brain._form_store.peek(form_key) is None
                await say("soc-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 4. Other confirmation: forget confirmation (forgetting.answer early return)
                from household.brain import _HistoryKey

                await ask_clear("fg")
                state = next(iter(cfg.brain._sessions.values()))
                zone_name = next(iter(cfg.brain._zone_policies), None)
                hkey = _HistoryKey(slot=None, zone=zone_name)
                state.asked_to_forget = (
                    hkey,
                    Asked(user="Adult One", texts=("some old note",), local=True, until=_time.monotonic() + 60.0),
                )
                r_fg = await say("fg-int", "yes")
                assert "Clear" not in r_fg and "Cleared" not in r_fg
                assert cfg.brain._form_store.peek(form_key) is None
                await say("fg-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 5. Core confirmation offer (offer_before early return)
                await ask_clear("cb")
                ckey = ConfirmKey("personal-adult", zone_name, None)
                state.pending_offer = ConfirmOffer(
                    reason="test", tool="media", call={"action": "stop"},
                    question="Stop?", key=ckey, until=_time.monotonic() + 60.0, asked_with=None,
                )
                r_cb = await say("cb-int", "no")
                assert "Okay, I won't do that." == r_cb
                assert cfg.brain._form_store.peek(form_key) is None
                await say("cb-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 6. Pending skill offer (run_pending_offers early return)
                await ask_clear("po")
                okey = OfferKey("personal-adult", "Adult One", "adult")
                cfg.brain._offer_store.put(
                    okey,
                    "ask",
                    (StoredOffer("lists", "Lists", ("list",)),),
                    sentence="add milk",
                    expires_at=_time.monotonic() + 60.0,
                )
                await say("po-int", "no")
                assert cfg.brain._form_store.peek(form_key) is None
                await say("po-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]

                # 7. Stopping a program (prog.stop_asked early return)
                from household.programs import BackgroundPrograms, _Job
                from onmysayso_programs.types import ProgramLimits

                limits = ProgramLimits()
                cfg.brain._program_limits = limits
                cfg.brain._background = BackgroundPrograms(
                    limits=limits, per_person=2, tell=cfg.brain._sched.tell,
                )
                await ask_clear("pg")
                job = _Job(
                    owner="Adult One", session=state.session_id,
                    device="personal-adult", asked="watch", zone="personal",
                )
                assert cfg.brain._background.admit(job)
                r_pg = await say("pg-int", "stop")
                assert "stopped" in r_pg.lower()
                assert job.cancel.is_set()
                assert cfg.brain._form_store.peek(form_key) is None
                await say("pg-yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_round2_3_duplicate_open_items_and_exact_ticked_not_hidden_by_partial_open(tmp_path: Path) -> None:
    """Two identical open items take the first and say so; an exact ticked match is not hidden by a partial open one."""
    ha = FakeTodoHa({
        "todo.shopping_list": ("Shopping List", [
            ("milk", "needs_action"),
            ("milk", "needs_action"),
            ("eggs", "needs_action"),
            ("eggs", "needs_action"),
            ("oat milk", "needs_action"),
            ("bread", "completed"),
            ("brown rice", "needs_action"),
            ("rice", "completed"),
        ]),
    })
    # Remember UIDs of first/second milk and eggs and exact bread/rice.
    milk_uids = [it.uid for it in ha._items["todo.shopping_list"] if it.summary == "milk"]
    eggs_uids = [it.uid for it in ha._items["todo.shopping_list"] if it.summary == "eggs"]
    # Add an exact ticked "cream" alongside partial open "ice cream" too.
    app, cfg, local, ha, _ = _make_app(tmp_path, fake_ha=ha)
    item_cls = type(ha._items["todo.shopping_list"][0])
    ha._items["todo.shopping_list"].append(item_cls(summary="ice cream", status="needs_action", uid="uid-ic"))
    ha._items["todo.shopping_list"].append(item_cls(summary="cream", status="completed", uid="uid-cr"))
    replies: dict[str, str] = {}

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                # 1. Two identical open "milk" -> tick takes first and says so.
                replies["tk_milk"] = await say("d-1", "tick off milk on the shopping list")
                # 2. Two identical open "eggs" -> remove takes first and says so.
                replies["rm_eggs"] = await say("d-2", "remove eggs from the shopping list")
                # 3. Exact ticked "cream" alongside partial open "ice cream" -> remove removes exact ticked "cream".
                replies["rm_cream"] = await say("d-3", "remove cream from the shopping list")
                # 4. Exact ticked "rice" alongside partial open "brown rice" -> tick says already ticked off.
                replies["tk_rice"] = await say("d-4", "tick off rice on the shopping list")
                # 5. Exact ticked "rice" alongside partial open "brown rice" -> check reports ticked off.
                replies["chk_rice"] = await say("d-5", "is rice on the shopping list?")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert local.requests == []
    by_uid = {it.uid: it for it in ha._items["todo.shopping_list"]}
    assert by_uid[milk_uids[0]].status == "completed"
    assert by_uid[milk_uids[1]].status == "needs_action"
    assert "first" in replies["tk_milk"].lower() and "2" in replies["tk_milk"]

    assert eggs_uids[0] not in by_uid
    assert eggs_uids[1] in by_uid and by_uid[eggs_uids[1]].status == "needs_action"
    assert "first" in replies["rm_eggs"].lower() and "2" in replies["rm_eggs"]

    assert "uid-cr" not in by_uid
    assert "uid-ic" in by_uid and by_uid["uid-ic"].status == "needs_action"
    assert "Removed cream" in replies["rm_cream"]

    assert "already ticked off" in replies["tk_rice"].lower()
    assert "isn't on" not in replies["tk_rice"].lower()
    assert "ticked off" in replies["chk_rice"].lower()
    assert "brown rice" not in replies["chk_rice"].lower()


def test_round2_4_failed_add_reread_prevents_undoing_older_change(tmp_path: Path) -> None:
    """If an add succeeds but the new item cannot be re-read, 'undo' must not undo an older change."""
    # Case A: post-add todo_get_items raises HaError.
    ha_a = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    llm_a = _ScriptedLLM([[("text", "Nothing to undo.")]])
    app_a, cfg_a, _local_a, ha_a, _ = _make_app(tmp_path / "reread_err", fake_ha=ha_a, llm_client=llm_a)

    # Case B: post-add todo_get_items succeeds but omits the newly added item.
    ha_b = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    llm_b = _ScriptedLLM([[("text", "Nothing to undo.")]])
    app_b, cfg_b, _local_b, ha_b, _ = _make_app(tmp_path / "reread_miss", fake_ha=ha_b, llm_client=llm_b)

    # Case C: empty list initially, post-add todo_get_items raises HaError.
    ha_c = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    llm_c = _ScriptedLLM([[("text", "Nothing to undo.")]])
    app_c, cfg_c, _local_c, ha_c, _ = _make_app(tmp_path / "reread_empty", fake_ha=ha_c, llm_client=llm_c)

    orig_get_a = ha_a.todo_get_items
    fail_next_get_a = [False]

    def _get_a(eid: str) -> list[dict[str, Any]]:
        if fail_next_get_a[0]:
            fail_next_get_a[0] = False
            raise HaError("ha 503", "Home Assistant is busy")
        return orig_get_a(eid)

    orig_get_b = ha_b.todo_get_items
    hide_rice_b = [False]

    def _get_b(eid: str) -> list[dict[str, Any]]:
        items = orig_get_b(eid)
        return [it for it in items if it.get("summary") != "rice"] if hide_rice_b[0] else items

    orig_get_c = ha_c.todo_get_items
    fail_next_get_c = [False]

    def _get_c(eid: str) -> list[dict[str, Any]]:
        if fail_next_get_c[0]:
            fail_next_get_c[0] = False
            raise HaError("ha 503", "Home Assistant is busy")
        return orig_get_c(eid)

    async def case() -> None:
        # Case A
        await cfg_a.brain.startup()
        try:
            async with _WSSession(app_a) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "a1", "input": "text", "text": "add butter to the shopping list"})
                assert "Added butter" in _text_of(await s.until("reply.done"))
                # Trigger failure ONLY on the post-add re-read of the next add.
                orig_add_a = ha_a.todo_add_item

                def _add_then_fail_a(eid: str, item: str) -> dict[str, Any]:
                    out = orig_add_a(eid, item)
                    fail_next_get_a[0] = True
                    return out

                ha_a.todo_add_item = _add_then_fail_a  # type: ignore[method-assign]
                ha_a.todo_get_items = _get_a  # type: ignore[method-assign]
                await s.send({"type": "turn.start", "turn_id": "a2", "input": "text", "text": "add eggs to the shopping list"})
                assert "Added eggs" in _text_of(await s.until("reply.done"))
                writes_before = len(ha_a.write_ops())
                await s.send({"type": "turn.start", "turn_id": "a3", "input": "text", "text": "undo that"})
                await s.until("reply.done")
                assert len(ha_a.write_ops()) == writes_before
                assert ha_a.active_summaries("todo.shopping_list") == ["milk", "butter", "eggs"]
        finally:
            await cfg_a.brain.shutdown()

        # Case B
        await cfg_b.brain.startup()
        try:
            async with _WSSession(app_b) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "b1", "input": "text", "text": "add oats to the shopping list"})
                assert "Added oats" in _text_of(await s.until("reply.done"))
                hide_rice_b[0] = True
                ha_b.todo_get_items = _get_b  # type: ignore[method-assign]
                await s.send({"type": "turn.start", "turn_id": "b2", "input": "text", "text": "add rice to the shopping list"})
                assert "Added rice" in _text_of(await s.until("reply.done"))
                writes_before = len(ha_b.write_ops())
                await s.send({"type": "turn.start", "turn_id": "b3", "input": "text", "text": "undo that"})
                await s.until("reply.done")
                assert len(ha_b.write_ops()) == writes_before
                hide_rice_b[0] = False
                assert ha_b.active_summaries("todo.shopping_list") == ["milk", "oats", "rice"]
        finally:
            await cfg_b.brain.shutdown()

        # Case C
        await cfg_c.brain.startup()
        try:
            async with _WSSession(app_c) as s:
                await s.hello("personal-adult", "personal-secret-token")
                orig_add_c = ha_c.todo_add_item

                def _add_then_fail_c(eid: str, item: str) -> dict[str, Any]:
                    out = orig_add_c(eid, item)
                    fail_next_get_c[0] = True
                    return out

                ha_c.todo_add_item = _add_then_fail_c  # type: ignore[method-assign]
                ha_c.todo_get_items = _get_c  # type: ignore[method-assign]
                await s.send({"type": "turn.start", "turn_id": "c1", "input": "text", "text": "add flour to the shopping list"})
                assert "Added flour" in _text_of(await s.until("reply.done"))
                writes_before = len(ha_c.write_ops())
                await s.send({"type": "turn.start", "turn_id": "c2", "input": "text", "text": "undo that"})
                await s.until("reply.done")
                assert len(ha_c.write_ops()) == writes_before
                assert ha_c.active_summaries("todo.shopping_list") == ["flour"]
        finally:
            await cfg_c.brain.shutdown()

    asyncio.run(case())


def test_round3_a_different_command_is_not_a_yes() -> None:
    from onmysayso_tools.list_parser import parse_yes_no_answer

    for other in ("clear the ticked ones", "clear the ticked items", "clear all", "clear them", "clear the list",
                  "remove them", "delete it", "yes clear the ticked ones", "yes clear all"):
        assert parse_yes_no_answer(other, mode="confirm") is None, other
    for yes in ("yes", "yes please", "go ahead", "do it", "yes do it", "yeah go ahead", "yes clear it",
                "yes, please do that."):  # the last is what an assumed voice is asked to say
        assert parse_yes_no_answer(yes, mode="confirm") == "yes", yes


@pytest.mark.parametrize("words", ["cancel", "that's enough"])
def test_round3_a_ringing_alarm_is_stopped_although_a_list_question_is_open(tmp_path: Path, words: str) -> None:
    import time as _time

    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")])})
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, routes=["timers", "lists"], llm_client=_ScriptedLLM([]))

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                alarm = cfg.brain._sched.set_entry(
                    "personal-adult", kind="alarm", due_epoch=_time.time() - 5.0,
                    label="morning alarm", owner="adult one", wall_time="06:30",
                )
                await say("ask", "clear the ticked ones on the shopping list")
                await cfg.brain._sched._try_fire(alarm)
                assert cfg.brain._sched.is_ringing("personal-adult")
                await say("stop", words)
                assert not cfg.brain._sched.is_ringing("personal-adult")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_round3_was_that_for_me_drops_the_open_list_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import household.brain as brain_mod
    from household.skill_router import SkillRouter

    init = brain_mod._AssistantAdapter.__init__

    def unsure_room(self, *a, **k) -> None:  # a wake word turn, with the "was that for me" check on
        init(self, *a, **k)
        self.turn_source = self.turn_source or "wake"
        self.addressed_cfg = ("on", 0.5, 0.5, "serial")

    monkeypatch.setattr(brain_mod._AssistantAdapter, "__init__", unsure_room)
    monkeypatch.setattr(SkillRouter, "addressed", lambda self, cmd, **k: 0.4 if cmd == "did you feed the cat" else 0.99)
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action"), ("bread", "completed")])})
    app, cfg, _local, ha, _ = _make_app(tmp_path, fake_ha=ha, routes=["lists"], llm_client=_ScriptedLLM([[("text", "Yes to what?")]]),
                                        decision_client=_ListsDecisionClient())

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")

                async def say(tid: str, text: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": tid, "input": "text", "text": text})
                    return _text_of(await s.until("reply.done"))

                await say("ask", "clear the ticked ones on the shopping list")
                assert "was that for me" in (await say("cat", "did you feed the cat")).lower()
                await say("no", "no")
                await say("yes", "yes")
                assert ha.completed_summaries("todo.shopping_list") == ["bread"]
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_what_can_you_do_names_the_lists_only_for_those_who_may_use_them(tmp_path: Path) -> None:
    app, cfg, _local, _ha, _ = _make_app(tmp_path)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                for acct in ("@adult_one:example.org", "@guest_one:example.org"):
                    await s.send({"type": "speaker.identify", "account": acct, "method": "voice", "score": 0.95})
                    await s.recv()

                async def ask(acct: str) -> str:
                    await s.send({"type": "turn.start", "turn_id": f"t-{acct[1:6]}", "input": "text", "text": "what can you do",
                                  "speaker": {"account": acct}})
                    return _text_of(await s.until("reply.done"))

                assert "shopping and to-do lists" in await ask("@adult_one:example.org")
                assert "to-do" not in await ask("@guest_one:example.org")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def _say(app: Any, cfg: Any, script: list[str]) -> list[str]:
    replies: list[str] = []

    async def go() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                for i, text in enumerate(script):
                    await s.send({"type": "turn.start", "turn_id": f"t{i}", "input": "text", "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(go())
    return replies


_CHANGES = ["set an alarm for seven tomorrow morning", "remind me to call mom at 5 pm", "announce dinner is ready"]
_TALK = ["thanks", "tell me about cats and dogs", "what is on the shopping list"]


def _run_after_add(tmp_path: Path, between: list[str], fix: str) -> tuple[list[str], list[str]]:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    app, cfg, _llm, ha, _handler = _make_app(
        tmp_path, fake_ha=ha, routes=["lists", "timers", "alarms", "reminders", "announce"],
        decision_client=_ListsDecisionClient(),
    )
    replies = _say(app, cfg, ["add milk and eggs to the shopping list", *between, fix])
    return replies, ha.active_summaries("todo.shopping_list")


@pytest.mark.parametrize("between", _CHANGES)
@pytest.mark.parametrize("fix", ["undo that", "no, that's one thing"])
def test_a_list_change_is_left_alone_once_something_else_was_set(tmp_path: Path, between: str, fix: str) -> None:
    replies, left = _run_after_add(tmp_path, [between], fix)
    assert left == ["milk", "eggs"]
    assert "Undid" not in replies[-1] and "Fixed" not in replies[-1]


@pytest.mark.parametrize("between", _TALK)
def test_talk_and_reading_do_not_end_the_undo(tmp_path: Path, between: str) -> None:
    assert _run_after_add(tmp_path, [between], "undo that")[1] == []


@pytest.mark.parametrize(("between", "left"), [
    ("what is on the shopping list", ["milk and eggs"]), ("tell me about cats and dogs", ["milk", "eggs"]),
])
def test_one_thing_is_only_about_what_was_just_said(tmp_path: Path, between: str, left: list[str]) -> None:
    assert _run_after_add(tmp_path, [between], "no, that's one thing")[1] == left


@pytest.mark.parametrize(("call", "left"), [
    (("set_timer", {"seconds": 600}), ["milk"]), (("get_time", {}), []),
    (("lists", {"action": "read"}), []), (("lists", {"action": "add", "items": ["tea"]}), ["milk"]),
])
def test_what_the_chat_model_did_decides_whether_undo_stays(tmp_path: Path, call: tuple[str, dict[str, Any]], left: list[str]) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    app, cfg, _llm, ha, _handler = _make_app(
        tmp_path, fake_ha=ha, llm_client=FakeLLM(call), decision_client=_ListsDecisionClient(),
    )
    _say(app, cfg, ["add milk to the shopping list", "do that thing for the tea", "undo that"])
    # the tea the model added is then the last change, and is what is taken back
    assert ha.active_summaries("todo.shopping_list") == left


def test_a_program_ends_the_undo_even_when_it_changed_nothing(tmp_path: Path) -> None:
    from onmysayso_programs.types import ProgramLimits

    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    llm = FakeLLM(("run_program", {"code": "print(1)"}))
    app, cfg, llm, ha, _handler = _make_app(tmp_path, fake_ha=ha, llm_client=llm, decision_client=_ListsDecisionClient())
    cfg.brain._program_limits = ProgramLimits()
    _say(app, cfg, ["add milk to the shopping list", "work that out for me", "undo that"])
    assert any(m.get("role") == "tool" for r in llm.requests for m in r["messages"])  # the program did run
    assert ha.active_summaries("todo.shopping_list") == ["milk"]


def test_a_turn_that_broke_off_counts_as_a_change(tmp_path: Path) -> None:
    class _Breaks(FakeLLM):
        def chat(self, messages: Any, tools: Any, **_kw: Any) -> Any:
            raise RuntimeError("gone")

    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})
    app, cfg, _llm, ha, _handler = _make_app(tmp_path, fake_ha=ha, llm_client=_Breaks(), decision_client=_ListsDecisionClient())
    _say(app, cfg, ["add milk to the shopping list", "tell me about cats and dogs", "undo that"])
    assert ha.active_summaries("todo.shopping_list") == ["milk"]


@pytest.mark.parametrize(("question", "reply"), [
    ("is there milk on the shopping list", "Yes, milk is on Shopping List."),
    ("is there any milk on the shopping list", "Yes, milk is on Shopping List."),
    ("are there any eggs on the shopping list", "No, eggs is not on Shopping List."),
    ("is any milk on the shopping list", "Yes, milk is on Shopping List."),
    ("is there anything on the shopping list", "On Shopping List: milk."),
])
def test_is_there_asks_about_the_item_not_there_item(tmp_path: Path, question: str, reply: str) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("milk", "needs_action")])})
    app, cfg, _llm, ha, _handler = _make_app(tmp_path, fake_ha=ha, decision_client=_ListsDecisionClient())
    assert _say(app, cfg, [question]) == [reply]


@pytest.mark.parametrize("words", [
    "add it to the shopping list", "add that to the shopping list", "add them to the shopping list",
    "put those on the shopping list", "add that too to the shopping list", "take it off the shopping list",
])
def test_a_pronoun_is_not_an_item_and_goes_to_the_chat_model(tmp_path: Path, words: str) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [("bread", "needs_action")])})
    app, cfg, llm, ha, _handler = _make_app(tmp_path, fake_ha=ha, decision_client=_ListsDecisionClient())
    _say(app, cfg, [words])
    assert ha.write_ops() == []
    assert llm.requests
    assert isinstance(parse_list_turn(words), HandOn)


def test_a_pronoun_from_the_chat_model_asks_what_to_add(tmp_path: Path) -> None:
    ha = FakeTodoHa({"todo.shopping_list": ("Shopping List", [])})

    app, cfg, _llm, ha, _handler = _make_app(tmp_path, fake_ha=ha, llm_client=FakeLLM(("lists", {"action": "add", "items": ["that"]})))
    replies = _say(app, cfg, ["add that to the shopping list"])
    assert ha.write_ops() == []
    assert "What would you like to add?" in replies[0]


_READ = 'call("lists", {action = "read", list = "Private Notes"})'


@pytest.mark.parametrize("how", ["beside another call", "printed by a program", "read by a program that prints nothing",
                                 "by a program that then fails", "by a program that goes on"])
def test_what_a_private_list_holds_does_not_go_back_to_a_companys_model(tmp_path: Path, how: str) -> None:
    ha = FakeTodoHa({"todo.private_notes": ("Private Notes", [("secret gift", "needs_action")])})
    read = {"id": "c1", "name": "lists", "args": {"action": "read", "list": "Private Notes"}}
    other = {"id": "c2", "name": "calculator", "args": {"expression": "2+2"}}
    code = {"printed by a program": f"print({_READ})", "read by a program that prints nothing": f"local x = {_READ}",
            "by a program that then fails": f"local x = {_READ}\nerror('boom')",
            "by a program that goes on": f"local x = {_READ}\nsleep(2)"}.get(how)
    program = {"id": "c1", "name": "run_program", "args": {"code": code}}
    hosted = _ScriptedLLM([[("tool_calls", [read, other] if code is None else [program])]])
    hosted.name = "hosted:scripted"
    app, cfg, _local, ha, _ = _make_app(
        tmp_path, fake_ha=ha, list_settings={"private": ["Private Notes"]}, routes=["lists", "calculator"],
        programs={"foreground_s": 0.2, "max_sleep_s": 5.0, "max_runtime_s": 5.0},
    )
    cfg.brain._hosted_llm = hosted
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("personal-adult", "personal-secret-token")
                await s.send({"type": "turn.start", "turn_id": "p0", "input": "text", "text": "please help me out here"})
                replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    reply = replies[0]
    assert "secret gift" in reply, "positive control: the list was read, and said"
    assert hosted.requests and "secret gift" not in json.dumps(hosted.requests)
    for internal in ("do not start it again", "tool call", "refused:", "error (", "boom"):
        assert internal not in reply, reply
    assert (STARTED in reply) is (how == "by a program that goes on"), reply
