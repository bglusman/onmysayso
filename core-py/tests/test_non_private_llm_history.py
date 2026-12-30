"""With a non-private chat model (hosted-looking ``llm``), withheld private records must not taint
ordinary turns or hide conversation history from the next turn, while core-made replies from private records stay
private and private content never reaches the model or household memory.

All turns go through ``HouseholdBrain`` + ``web_client.server.create_app`` with an in-process scripted model
(no loopback sockets, no network) and generic synthetic identities only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from onmysayso_memory.memory import Event, LogMemory, Viewer
from onmysayso_tools.ha import Device as HomeDevice
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from household.brain import _holds_private, build_household_config
from household.private_match import BESIDE_PRIVATE
from household.config import parse_config
from household.memory_view import ConnectionHistory, HistoryTurn

ACCT_ADULT = "@acct_a:example.invalid"
ACCT_ADULT_B = "@acct_b:example.invalid"
ACCT_TEEN = "@acct_t:example.invalid"
ACCT_CHILD = "@acct_c:example.invalid"
ROOM = "!room_a:example.invalid"
TOKEN = "gw-tok"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()

SECRET_PROFILE = "cobalt-vault-passcode"
SECRET_TURN = "amber-harbor-diary"
SECRET_FORGET = "My clinic passcode is cobalt-9."
SECRET_TIMER = "private clinic timer"


class _ScriptedModel:
    """In-process LLM recording every prompt and offered tool list; answers depend on the input."""

    def __init__(
        self,
        name: str,
        script: Callable[[list[dict[str, Any]], set[str]], list[tuple[str, Any]]] | None = None,
    ) -> None:
        self.name = name
        self._script = script
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        **_kw: Any,
    ) -> Iterator[tuple[str, Any]]:
        del cancel
        tool_names = {t["function"]["name"] for t in tools}
        snapshot = json.loads(json.dumps(messages))
        self.calls.append({"messages": snapshot, "tools": tool_names})
        if self._script is not None:
            steps = self._script(snapshot, tool_names)
        else:
            steps = [("text", f"Echo: {snapshot[-1]['content']}")]
        yield from steps


class _Conn:
    """Minimal ASGI WebSocket driver for ``web_client.server.create_app``."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._n = 0
        self.task: asyncio.Task[None] | None = None

    async def _send(self, obj: dict[str, Any]) -> None:
        await self._in.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def _recv(self) -> dict[str, Any]:
        ev = await asyncio.wait_for(self._out.get(), 5.0)
        return json.loads(ev["text"]) if ev.get("text") else ev

    async def open(self, *, identify: tuple[str, str, float] | None = None) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(
            self._app(
                {
                    "type": "websocket",
                    "path": "/ws",
                    "query_string": b"",
                    "headers": [],
                    "scheme": "wss",
                    "subprotocols": [],
                    "client": ("stub", 0),
                },
                self._in.get,
                self._out.put,
            )
        )
        assert (await self._recv())["type"] == "websocket.accept"
        await self._send({
            "type": "hello",
            "protocol": 1,
            "device_id": "gw",
            "token": TOKEN,
            "client_kind": "satellite",
            "room": ROOM,
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        })
        assert (await self._recv())["type"] == "hello.ok"
        if identify is not None:
            account, method, score = identify
            await self._send({"type": "speaker.identify", "account": account, "method": method, "score": score})
            assert (await self._recv())["state"] == "identified"

    async def say(
        self,
        text: str,
        *,
        account: str | None = None,
        hint: str | None = None,
        turn_source: str | None = None,
    ) -> str:
        self._n += 1
        msg: dict[str, Any] = {
            "type": "turn.start",
            "turn_id": f"t{self._n}",
            "input": "text",
            "text": text,
        }
        if account is not None:
            msg["speaker"] = {"account": account}
        if hint is not None:
            msg["privacy_hint"] = hint
        if turn_source is not None:
            msg["turn_source"] = turn_source
        await self._send(msg)
        chunks: list[str] = []
        while True:
            ev = await self._recv()
            if ev.get("type") == "reply.text" and not ev.get("interim"):
                chunks.append(ev["delta"])
            elif ev["type"] == "reply.done":
                assert ev.get("reason") == "complete", ev
                return "".join(chunks)

    async def close(self) -> None:
        await self._in.put({"type": "websocket.disconnect", "code": 1000})
        if self.task is not None:
            await asyncio.wait_for(self.task, 5.0)


def _build_house(
    tmp_path: Path,
    *,
    local_is_private: bool = False,
    child_memory: bool = False,
    home_tool: bool = True,
    addressed: str = "off",
    local_decision_client: Any = None,
    script: Callable[[list[dict[str, Any]], set[str]], list[tuple[str, Any]]] | None = None,
) -> tuple[Any, Any, _ScriptedModel, list[str]]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "llm": {
            "url": "http://hosted-llm.example.invalid/v1",
            "model": "hosted-chat",
            "private_capable": local_is_private,
        },
        "ha": {"url": "http://ha.invalid", "token": "stub", "dry_run": True, "home_tool": home_tool},
        "decisions": {"router": "local" if local_decision_client is not None else "off", "addressed": addressed},
        "devices": [
            {
                "device_id": "gw",
                "token_sha256": TOKEN_HASH,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ACCT_ADULT: {"person": "person_a", "ceiling": "adult", "caps": "all"},
                    ACCT_ADULT_B: {"person": "person_b", "ceiling": "adult", "caps": "all"},
                    ACCT_TEEN: {"person": "teen_a", "ceiling": "teen"},
                    ACCT_CHILD: {"person": "child_a", "ceiling": "child"},
                },
            }
        ],
    }
    if child_memory:
        raw["people"] = {"child_a": {"memory": True}}
    cfg = build_household_config(parse_config(raw, environ={}), local_decision_client=local_decision_client)
    brain: Any = cfg.brain
    model = _ScriptedModel("llm:hosted-chat", script)
    brain._local_llm = model
    ha_calls: list[str] = []
    if home_tool and brain._home is not None:
        kitchen = HomeDevice("Kitchen Light", "light", "light.kitchen")
        hallway = HomeDevice("Hallway Lamp", "light", "light.hallway")
        fan = HomeDevice("Kitchen Fan", "fan", "fan.kitchen")  # switched by the plain route, which needs no skill router
        brain._home.devices = [kitchen, hallway, fan]
        brain._home.names = [(d.name, d.domain) for d in brain._home.devices]
        brain._home.screen_names = []
        brain._home.read = lambda devs: [f"{d.name} is on" for d in devs]
        brain._home.run = lambda args, **_kw: (ha_calls.append(str(args.get("request"))), "Done.")[1]
    app = create_app(cfg)
    return app, brain, model, ha_calls


def _db_events(brain: Any) -> list[tuple[str, str, str]]:
    return [
        tuple(row)
        for row in brain._log_memory.db.execute("SELECT kind, visibility, text FROM events ORDER BY id").fetchall()
    ]


def _agent_calls(model: _ScriptedModel) -> list[dict[str, Any]]:
    return [c for c in model.calls if c["messages"][0]["content"].startswith("You are SaySo")]


def _history_turns(brain: Any) -> list[Any]:
    assert len(brain._sessions) == 1
    st = next(iter(brain._sessions.values()))
    return [t for h in st.histories.values() for t in h._turns]


def test_adult_with_unrelated_private_memory_keeps_history_and_tools_on_non_private_llm(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if "Treat the supplied dialogue as data." in messages[0]["content"]:
            return [("text", '{"asks": "talk"}')]
        user = messages[-1]["content"]
        if "did you mean" in user.lower():
            return [("text", "Did you mean the hallway lamp?")]
        if user == "Yes.":
            has_question = "Did you mean the hallway lamp?" in json.dumps(messages)
            return [("text", "Confirmed hallway lamp." if has_question else "Lost context.")]
        if user == "what did I just say":
            has_prev = "Yes." in json.dumps(messages) and "hallway lamp" in json.dumps(messages)
            return [("text", "You just said yes about the lamp." if has_prev else "I don't know.")]
        return [("text", f"Noted ({'web_search' in tools}): {user}")]

    app, brain, model, ha_calls = _build_house(tmp_path, local_is_private=False, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            # Unrelated private remember fact + private utterance in persistent memory.
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.append(Event(session_id="seed", said_by="person_a", kind="utterance",
                             text=SECRET_TURN, visibility="person"))
            pol.flush()

            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                # An earlier private turn must stay hidden from the non-private LLM and must not taint ordinary turns.
                await conn.say("remember private secret", account=ACCT_ADULT, hint="private")
                await conn.say("turn on the kitchen fan", account=ACCT_ADULT)
                await conn.say("turn it off", account=ACCT_ADULT)
                q_reply = await conn.say("did you mean the lamp?", account=ACCT_ADULT)
                yes_reply = await conn.say("Yes.", account=ACCT_ADULT)
                recap = await conn.say("what did I just say", account=ACCT_ADULT)
                turns = _history_turns(brain)
            finally:
                await conn.close()
            events = _db_events(brain)
        finally:
            await brain.shutdown()

        assert "did you mean" in q_reply.lower()
        assert yes_reply == "Confirmed hallway lamp."
        assert recap == "You just said yes about the lamp."
        assert ha_calls == ["turn on the kitchen fan", "turn off the kitchen fan"]

        # Private records never reached the non-private LLM, and the earlier private turn never reached later turns.
        calls = _agent_calls(model)
        for call in model.calls:
            blob = json.dumps(call["messages"])
            assert SECRET_PROFILE not in blob
            assert SECRET_TURN not in blob
        for call in calls[1:]:
            assert "remember private secret" not in json.dumps(call["messages"])

        # Ordinary turns keep web tools; the earlier private turn did not.
        assert "web_search" not in calls[0]["tools"]
        assert "web_search" in calls[1]["tools"]
        assert "fetch_url" in calls[1]["tools"]

        # Earlier private turn was stored as person; ordinary turns were stored as household.
        by_user = {t.user_text: t.visibility for t in turns}
        assert by_user["remember private secret"] == "person"
        assert by_user["did you mean the lamp?"] == "household"
        assert by_user["Yes."] == "household"
        assert by_user["what did I just say"] == "household"

        # DB events match: private turn is person, ordinary turns are household.
        assert ("utterance", "person", "remember private secret") in events
        assert ("utterance", "household", "Yes.") in events
        assert ("assistant", "household", "Did you mean the hallway lamp?") in events

    asyncio.run(case())


def test_adult_private_forget_readout_under_allow_core_private_stays_private(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", "Checked.")]
        if "forget" in tools and "forget" in messages[-1]["content"].lower():
            return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "clinic passcode"}}])]
        return [("text", f"Plain: {messages[-1]['content']}")]

    app, brain, model, ha_calls = _build_house(tmp_path, local_is_private=False, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="utterance",
                             text=SECRET_FORGET, visibility="person"))
            pol.flush()

            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                r1 = await conn.say("please forget my clinic passcode", account=ACCT_ADULT)
                r2 = await conn.say("no", account=ACCT_ADULT)
                await conn.say("turn on the kitchen fan", account=ACCT_ADULT)
                await conn.say("turn it off", account=ACCT_ADULT)
                turns = _history_turns(brain)
            finally:
                await conn.close()
            pol.flush()
            bob_hits = pol.search("cobalt-9", Viewer("person_b", local=False, guest=False), scope="household", limit=10)
            bob_kept = pol.search("kept", Viewer("person_b", local=False, guest=False), scope="household", limit=10)
        finally:
            await brain.shutdown()

        assert "shall i forget" in r1.lower() and "cobalt-9" in r1.lower()
        assert "kept" in r2.lower()
        assert ha_calls == ["turn on the kitchen fan", "turn off the kitchen fan"]
        assert bob_hits == []
        assert bob_kept == []

        for call in model.calls:
            assert "cobalt-9" not in json.dumps(call["messages"]).lower()

        by_user = {t.user_text: t.visibility for t in turns}
        assert by_user["please forget my clinic passcode"] == "person"
        assert by_user["no"] == "person"

    asyncio.run(case())


def test_adult_private_timer_label_gated_by_viewer_is_withheld_and_quiet_timer_has_no_label(tmp_path: Path) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False)

    async def case() -> None:
        await brain.startup()
        try:
            # A quiet timer never stores or exposes its label in open_items or remaining().
            brain.timers.set_timer("gw", 300, SECRET_TIMER, owner="person_a", quiet=True)
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                await conn.say("did you set anything?", account=ACCT_ADULT)
                await conn.say("Yes.", account=ACCT_ADULT)
                turns = _history_turns(brain)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        for call in model.calls:
            assert SECRET_TIMER not in json.dumps(call["messages"])
        assert "web_search" in calls[0]["tools"]
        assert "did you set anything?" in json.dumps(calls[1]["messages"])
        assert all(t.visibility == "household" for t in turns)

    asyncio.run(case())


def test_private_previous_reply_is_not_sent_to_addressed_router_on_non_private_llm(tmp_path: Path) -> None:
    seen_prev: list[str | None] = []

    class _FakeDecisionClient:
        binary_noul = False

        def systemone(self, _model: str, state: str, _questions: Any) -> tuple[dict[str, float], dict[str, Any]]:
            seen_prev.append(json.loads(state).get("previous_reply"))
            return {"addressed": 0.99}, {}

        def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> tuple[str, dict[str, Any]]:
            del options
            return "none", {}

    private_reply = "private-reply-canary"

    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        if "secret turn" in messages[-1]["content"]:
            return [("text", private_reply)]
        return [("text", f"Follow-up: {messages[-1]['content']}")]

    app, brain, model, _ = _build_house(
        tmp_path,
        local_is_private=False,
        addressed="on",
        local_decision_client=_FakeDecisionClient(),
        script=script,
    )

    async def case() -> None:
        await brain.startup()
        try:
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                await conn.say("secret turn", account=ACCT_ADULT, hint="private")
                await conn.say("ordinary follow up question", account=ACCT_ADULT, turn_source="followup")
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        assert seen_prev and all(private_reply not in (p or "") for p in seen_prev)
        assert private_reply not in json.dumps(_agent_calls(model)[1]["messages"])

    asyncio.run(case())


def test_teen_on_non_private_llm_withholds_private_memory_and_keeps_turns_person_visible(tmp_path: Path) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="teen_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_TEEN, "both", 0.9))
            try:
                await conn.say("first teen message", account=ACCT_TEEN)
                await conn.say("second teen message", account=ACCT_TEEN)
                turns = _history_turns(brain)
            finally:
                await conn.close()
            events = _db_events(brain)
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        for call in model.calls:
            assert SECRET_PROFILE not in json.dumps(call["messages"])
            assert "web_search" not in call["tools"]
        # Teen turns stay person-visible (keeps_to_self); the same endpoint already saw turn 1 so it may replay it.
        assert "first teen message" in json.dumps(calls[1]["messages"])
        assert [t.visibility for t in turns] == ["person", "person"]
        assert all(vis == "person" for _k, vis, txt in events if "teen message" in txt)

    asyncio.run(case())


@pytest.mark.parametrize("own_memory", [False, True])
def test_child_on_non_private_llm_withholds_private_memory_and_web_tools(tmp_path: Path, own_memory: bool) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False, child_memory=own_memory)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="child_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=SECRET_TURN, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_CHILD, "both", 0.9))
            try:
                await conn.say("first child message", account=ACCT_CHILD)
                await conn.say("second child message", account=ACCT_CHILD)
                turns = _history_turns(brain)
            finally:
                await conn.close()
            events = _db_events(brain)
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        for call in model.calls:
            blob = json.dumps(call["messages"])
            assert SECRET_PROFILE not in blob
            assert SECRET_TURN not in blob
            assert "web_search" not in call["tools"]
        if own_memory:
            # With own memory enabled, keeps_to_self stores person-visible turns; same endpoint may replay what it saw.
            assert [t.visibility for t in turns] == ["person", "person"]
            assert "first child message" in json.dumps(calls[1]["messages"])
        else:
            # Without own memory, turns stay in connection history as household-visible (not persisted to DB).
            assert "first child message" in json.dumps(calls[1]["messages"])
            assert not any("child message" in txt for _k, _v, txt in events)

    asyncio.run(case())


def test_guest_on_non_private_llm_sees_no_private_memory_and_persists_nothing(tmp_path: Path) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.flush()
            before_db = _db_events(brain)
            conn = _Conn(app)
            await conn.open()
            try:
                await conn.say("hello from visitor", hint="guest")
                await conn.say("follow up from visitor", hint="guest")
                turns = _history_turns(brain)
            finally:
                await conn.close()
            after_db = _db_events(brain)
        finally:
            await brain.shutdown()

        assert after_db == before_db
        assert turns == []
        calls = _agent_calls(model)
        for call in model.calls:
            assert SECRET_PROFILE not in json.dumps(call["messages"])
        assert "hello from visitor" not in json.dumps(calls[1]["messages"])

    asyncio.run(case())


def test_private_capable_model_still_sends_private_memory_and_marks_turn_private(tmp_path: Path) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=True)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                await conn.say("ordinary question", account=ACCT_ADULT)
                await conn.say("follow up question", account=ACCT_ADULT)
                turns = _history_turns(brain)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        assert SECRET_PROFILE in json.dumps(calls[0]["messages"])
        assert "web_search" not in calls[0]["tools"]
        assert "ordinary question" in json.dumps(calls[1]["messages"])
        assert [t.visibility for t in turns] == ["person", "person"]

    asyncio.run(case())


@pytest.mark.parametrize("mode", ["private", "off_the_record"])
def test_explicit_private_and_otr_turns_behave_as_before_on_non_private_llm(tmp_path: Path, mode: str) -> None:
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=SECRET_PROFILE, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                reply = await conn.say("my sensitive note", account=ACCT_ADULT, hint=mode)
                await conn.say("ordinary question", account=ACCT_ADULT)
            finally:
                await conn.close()
            events = _db_events(brain)
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        assert "not truly private" in reply.lower()
        assert "web_search" not in calls[0]["tools"]
        assert "set_timer" not in calls[0]["tools"]
        assert "web_search" in calls[1]["tools"]
        for call in model.calls:
            assert SECRET_PROFILE not in json.dumps(call["messages"])
        assert "my sensitive note" not in json.dumps(calls[1]["messages"])
        if mode == "private":
            assert ("utterance", "person", "my sensitive note") in events
        else:
            assert not any("my sensitive note" in txt for _k, _v, txt in events)

    asyncio.run(case())


def test_private_matter_turn_is_person_visible_withdraws_network_tools_and_replays_only_to_same_person_and_endpoint(
    tmp_path: Path,
) -> None:
    secret = "My dentist is Dr Zed."

    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        user = messages[-1]["content"]
        if "dentist" in user.lower():
            return [("text", "I don't see anything about dentist Zed.")]
        if user == "what else?":
            saw_q = "what did I say about dentist Zed?" in json.dumps(messages)
            return [("text", "Nothing else about that." if saw_q else "What are you referring to?")]
        return [("text", f"Reply ({'web_search' in tools}): {user}")]

    app, brain, model, _ = _build_house(tmp_path, local_is_private=False, script=script)
    other_model = _ScriptedModel("llm:other-endpoint", script)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=secret, visibility="person"))
            pol.flush()

            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                # Turn 1 touches private record -> stored person-visible, network tools withdrawn, secret withheld.
                await conn.say("what did I say about dentist Zed?", account=ACCT_ADULT)
                # Turn 2 matches nothing private, but its prompt repeats Turn 1: the same person and endpoint get the history,
                # and it may restate the matter, so it stays theirs and network tools stay away.
                r2 = await conn.say("what else?", account=ACCT_ADULT)
                # Different endpoint must NOT receive Turn 1.
                brain._local_llm = other_model
                await conn.say("still here?", account=ACCT_ADULT)
                # Another person on the same endpoint must NOT see Turn 1.
                brain._local_llm = model
                await conn._send({"type": "speaker.identify", "account": ACCT_ADULT_B, "method": "both", "score": 0.9})
                assert (await conn._recv())["state"] == "identified"
                await conn.say("what did we just talk about?", account=ACCT_ADULT_B)
                turns = _history_turns(brain)
            finally:
                await conn.close()
            pol.flush()
            b_hits = pol.search("dentist Zed", Viewer("person_b", local=False, guest=False), scope="household", limit=10)
            b_local_hits = pol.search("dentist Zed", Viewer("person_b", local=True, guest=False), scope="person", limit=10)
            a_hits = pol.search("dentist Zed", Viewer("person_a", local=True, guest=False), scope="person", limit=10)
        finally:
            await brain.shutdown()

        assert r2 == "Nothing else about that."
        assert b_hits == []
        assert b_local_hits == []
        assert any(e.kind == "utterance" and "dentist Zed" in e.text and e.visibility == "person" for e in a_hits)

        calls = _agent_calls(model)
        for call in calls + _agent_calls(other_model):
            assert secret not in json.dumps(call["messages"])

        # Turn 1 is repeated to Turn 2 on the same endpoint for the same person, so neither has network tools.
        assert "web_search" not in calls[0]["tools"]
        assert "fetch_url" not in calls[0]["tools"]
        assert "web_search" not in calls[1]["tools"]
        assert "fetch_url" not in calls[1]["tools"]
        assert "what did I say about dentist Zed?" in json.dumps(calls[1]["messages"])
        assert "I don't see anything about dentist Zed." in json.dumps(calls[1]["messages"])

        # Different endpoint did NOT receive Turn 1.
        other_calls = _agent_calls(other_model)
        assert "dentist Zed" not in json.dumps(other_calls[0]["messages"])

        # Another person did NOT receive Turn 1.
        assert "dentist Zed" not in json.dumps(calls[2]["messages"])

        by_user = {t.user_text: t.visibility for t in turns}
        assert by_user["what did I say about dentist Zed?"] == "person"
        assert by_user["what else?"] == "person"  # its answer may restate the matter

    asyncio.run(case())


def test_a_memory_search_question_and_yes_keeps_history_on_non_private_llm(tmp_path: Path) -> None:
    secret = "cobalt-vault-passcode"

    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if "The user has not heard that yet" in messages[-1]["content"]:
            return [("tool_calls", [{"id": "na1", "name": "no_action", "args": {}}])]
        if messages[-1]["role"] == "tool":
            return [("text", "Did you mean the hallway lamp?")]
        user = messages[-1]["content"]
        if "memory_search" in tools and "lamp" in user.lower():
            return [("tool_calls", [{"id": "m1", "name": "memory_search", "args": {"query": "lamp", "scope": "person"}}])]
        if user == "Yes.":
            has_q = "Did you mean the hallway lamp?" in json.dumps(messages)
            return [("text", "Confirmed hallway lamp." if has_q else "Lost context.")]
        return [("text", f"Echo: {user}")]

    app, brain, model, _ = _build_house(tmp_path, local_is_private=False, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text=secret, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                q_reply = await conn.say("did I mention the lamp?", account=ACCT_ADULT)
                yes_reply = await conn.say("Yes.", account=ACCT_ADULT)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        assert "Did you mean the hallway lamp?" in q_reply
        assert yes_reply == "Confirmed hallway lamp."
        calls = _agent_calls(model)
        assert len(calls) == 4
        for call in calls:
            assert secret not in json.dumps(call["messages"])
        assert "Did you mean the hallway lamp?" in json.dumps(calls[-1]["messages"])
        assert "web_search" in calls[0]["tools"]
        assert "web_search" in calls[-1]["tools"]

    asyncio.run(case())


def test_private_matter_reply_is_not_sent_to_addressed_router(tmp_path: Path) -> None:
    seen_prev: list[str | None] = []

    class _FakeDecisionClient:
        binary_noul = False

        def systemone(self, _model: str, state: str, _questions: Any) -> tuple[dict[str, float], dict[str, Any]]:
            seen_prev.append(json.loads(state).get("previous_reply"))
            return {"addressed": 0.99}, {}

        def choose(self, _model: str, _state: str, _instructions: str, options: dict[str, str]) -> tuple[str, dict[str, Any]]:
            del options
            return "none", {}

    private_matter_reply = "private-matter-reply-canary"

    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        if "dentist" in messages[-1]["content"].lower():
            return [("text", private_matter_reply)]
        return [("text", f"Follow-up: {messages[-1]['content']}")]

    app, brain, model, _ = _build_house(
        tmp_path,
        local_is_private=False,
        addressed="on",
        local_decision_client=_FakeDecisionClient(),
        script=script,
    )

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="remember",
                             text="My dentist is Dr Zed.", visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                await conn.say("what did I say about dentist Zed?", account=ACCT_ADULT)
                await conn.say("what else?", account=ACCT_ADULT, turn_source="followup")
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        # Addressed router must NOT see the private-matter reply, while the same LLM endpoint DOES receive it.
        assert seen_prev and all(private_matter_reply not in (p or "") for p in seen_prev)
        assert private_matter_reply in json.dumps(_agent_calls(model)[1]["messages"])

    asyncio.run(case())


def test_history_replay_rejects_different_base_url_with_same_name() -> None:
    from household.memory_view import ConnectionHistory, HistoryTurn

    ep_a = ("http://llm-a.example.invalid", "chat", "local:chat")
    ep_b = ("http://llm-b.example.invalid", "chat", "local:chat")
    h = ConnectionHistory()
    h.add(HistoryTurn(
        user_text="about dentist Zed",
        reply_text="no record",
        said_by="person_a",
        visibility="person",
        no_store=False,
        guest=False,
        private_turn=False,
        core_private_reply=False,
        seen_by=ep_a,
    ))
    viewer = Viewer("person_a", local=False, guest=False)
    assert [e.text for e in h.events("s1", viewer, endpoint=ep_a)] == ["about dentist Zed", "no record"]
    assert h.events("s1", viewer, endpoint=ep_b) == []
    assert h.events("s1", viewer, endpoint=None) == []
    assert h.events("s1", Viewer("person_b", local=False, guest=False), endpoint=ep_a) == []


def test_private_forget_readout_is_not_replayed_to_same_non_private_endpoint(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", "Checking forget.")]
        if "forget" in tools and "forget" in messages[-1]["content"].lower():
            return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "clinic passcode"}}])]
        return [("text", f"Plain: {messages[-1]['content']}")]

    app, brain, model, _ = _build_house(tmp_path, local_is_private=False, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            pol = brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="person_a", kind="utterance",
                             text=SECRET_FORGET, visibility="person"))
            pol.flush()
            conn = _Conn(app)
            await conn.open(identify=(ACCT_ADULT, "both", 0.9))
            try:
                await conn.say("please forget my clinic passcode", account=ACCT_ADULT)
                await conn.say("no", account=ACCT_ADULT)
                await conn.say("what else?", account=ACCT_ADULT)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

        calls = _agent_calls(model)
        last_blob = json.dumps(calls[-1]["messages"]).lower()
        assert "cobalt-9" not in last_blob
        assert "please forget my clinic passcode" not in last_blob
        assert "okay, i kept it" not in last_blob

    asyncio.run(case())


def _talk(tmp_path: Path, seed: list[Event], said: list[tuple[Any, ...]], script: Any, *, between: Callable[[Any], None] | None = None,
          **house: Any) -> tuple[list[str | None], list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Say these lines on one connection, one account after another: the replies, what the model was sent, and what was stored."""
    app, brain, model, _ = _build_house(tmp_path, local_is_private=False, script=script, **house)
    replies: list[str | None] = []

    async def case() -> list[tuple[str, str, str]]:
        await brain.startup()
        try:
            for e in seed:
                brain._memory_policy.append(e)
            brain._memory_policy.flush()
            conn, who = _Conn(app), ""
            await conn.open(identify=(said[0][0], "both", 0.9))
            who = said[0][0]
            try:
                for account, text, *hint in said:
                    if account != who:
                        await conn._send({"type": "speaker.identify", "account": account, "method": "both", "score": 0.9})
                        await conn._recv()
                        who = account
                    if between is not None and replies:
                        between(brain)
                    try:
                        replies.append(await conn.say(text, account=account, hint=hint[0] if hint else None))
                    except AssertionError:  # the turn ended without a reply: it was ignored
                        replies.append(None)
            finally:
                await conn.close()
            brain._memory_policy.flush()
            return _db_events(brain)
        finally:
            await brain.shutdown()

    rows = asyncio.run(case())
    return replies, _agent_calls(model), rows


def _mine(text: str, visibility: str = "person", kind: str = "remember") -> Event:
    return Event(session_id="seed", said_by="person_a", kind=kind, text=text, visibility=visibility)


def _restates(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
    user = messages[-1]["content"]
    if user == "Yes.":
        return [("text", "Okay, your biopsy with Dr Zed." if "biopsy" in json.dumps(messages) else "Yes to what?")]
    return [("text", "Did you mean the biopsy with Dr Zed?" if "biopsy" in user else "Fine.")]


def test_yes_to_a_private_question_is_understood_and_stays_that_persons(tmp_path: Path) -> None:
    replies, _, rows = _talk(tmp_path, [_mine("My biopsy is on Tuesday.")],
                             [(ACCT_ADULT, "is the biopsy with Dr Zed serious?"), (ACCT_ADULT, "Yes.")], _restates)
    assert replies[1] == "Okay, your biopsy with Dr Zed."
    assert [(k, v) for k, v, t in rows if "biopsy" in t or t == "Yes."] and not [t for _, v, t in rows if v != "person" and "biopsy" in t]
    assert ("utterance", "person", "Yes.") in rows


def test_a_private_matter_is_over_after_five_minutes(tmp_path: Path) -> None:
    def later(brain: Any) -> None:
        for turn in _history_turns(brain):
            if turn.private_since is not None:
                object.__setattr__(turn, "private_since", turn.private_since - 301.0)

    _, calls, rows = _talk(tmp_path, [_mine("My biopsy is on Tuesday.")],
                           [(ACCT_ADULT, "is the biopsy with Dr Zed serious?"), (ACCT_ADULT, "what's new?")], _restates, between=later)
    assert "biopsy" not in json.dumps(calls[1]["messages"]) and "web_search" in calls[1]["tools"]
    assert ("utterance", "household", "what's new?") in rows


@pytest.mark.parametrize("others", [0, 9, 40])
def test_household_mentions_do_not_hide_the_private_record(tmp_path: Path, others: int) -> None:
    seed = [_mine(f"dentist note {i}", "household", "utterance") for i in range(others)]
    seed.append(_mine("My dentist Dr Zed found something that worries me and nobody else should hear about it"))
    _, calls, rows = _talk(tmp_path, seed, [(ACCT_ADULT, "what did my dentist find")], _restates)
    assert ("utterance", "person", "what did my dentist find") in rows and "web_search" not in calls[0]["tools"]


def test_a_failed_search_of_private_records_is_treated_as_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = LogMemory.search

    def broken(self: Any, query: str, viewer: Viewer, *a: Any, **kw: Any) -> list[Event]:
        if viewer.local:
            raise OSError("disk I/O error")
        return real(self, query, viewer, *a, **kw)

    monkeypatch.setattr(LogMemory, "search", broken)
    _, calls, rows = _talk(tmp_path, [_mine("My dentist is Dr Zed.")], [(ACCT_ADULT, "what did my dentist say")], _restates)
    assert ("utterance", "person", "what did my dentist say") in rows and "web_search" not in calls[0]["tools"]


class _SureItIsTheTelevision:
    """A decision model that takes everything for stray speech, and remembers what it was shown."""

    binary_noul = False

    def __init__(self) -> None:
        self.shown: list[Any] = []

    def systemone(self, _model: str, state: str, _questions: Any) -> tuple[dict[str, float], dict[str, Any]]:
        self.shown.append(json.loads(state).get("previous_reply"))
        return {"addressed": 0.0}, {}

    def choose(self, *_a: Any) -> tuple[str, dict[str, Any]]:
        return "none", {}


@pytest.mark.parametrize(("account", "seed"), [(ACCT_ADULT, [_mine("My biopsy is on Tuesday.")]), (ACCT_TEEN, [])])
def test_yes_is_never_taken_for_stray_speech_after_our_own_question(tmp_path: Path, account: str, seed: list[Event]) -> None:
    router = _SureItIsTheTelevision()
    app, brain, _, _ = _build_house(tmp_path, script=_restates, addressed="on", local_decision_client=router)

    async def case() -> str | None:
        await brain.startup()
        try:
            for e in seed:
                brain._memory_policy.append(e)
            brain._memory_policy.flush()
            conn = _Conn(app)
            await conn.open(identify=(account, "both", 0.9))
            try:
                await conn.say("is the biopsy with Dr Zed serious?", account=account)  # no turn source: it is not judged
                return await conn.say("Yes.", account=account, turn_source="followup")
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

    assert asyncio.run(case()) == "Okay, your biopsy with Dr Zed."
    assert "biopsy" not in json.dumps(router.shown)  # and the router was not shown the private question


@pytest.mark.parametrize("change", [{"guest": True}, {"no_store": True}, {"private_turn": True}, {"core_private_reply": True},
                                    {"said_by": "person_b"}, {"seen_by": ("elsewhere", "m", "llm")}, {"private_since": -1e9}])
def test_each_reason_not_to_repeat_a_turn_is_enough_alone(change: dict[str, Any]) -> None:
    here = ("http://x", "m", "llm")
    turn = HistoryTurn(user_text="q", reply_text="a", said_by="person_a", visibility="person", no_store=False, guest=False,
                       seen_by=here, private_since=time.monotonic())
    asks = Viewer("person_a", local=False, guest=False)
    history = ConnectionHistory()
    history.add(turn)
    assert len(history.events("s", asks, endpoint=here)) == 2 and history.repeats_private(asks, here) is not None
    changed = ConnectionHistory()
    changed.add(replace(turn, **change))
    assert changed.events("s", asks, endpoint=here) == [] and changed.repeats_private(asks, here) is None
    assert history.events("s", Viewer("person_a", local=False, guest=True), endpoint=here) == []


def test_a_running_timer_with_a_private_label_does_not_make_other_talk_private(tmp_path: Path) -> None:
    """Its label is an open item the model never gets here; before, it marked every turn of that person."""
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", "Set.")]
        if "timer" in messages[-1]["content"]:
            return [("tool_calls", [{"id": "t", "name": "set_timer", "args": {"duration_s": 3000, "label": "surprise party"}}])]
        return [("text", "Fine.")]

    _, calls, rows = _talk(tmp_path, [], [(ACCT_ADULT, "set a surprise party timer for fifty minutes"), (ACCT_ADULT, "what's new?")], script)
    last = [c for c in calls if c["messages"][-1]["content"] == "what's new?"]
    assert last and "web_search" in last[0]["tools"] and ("utterance", "household", "what's new?") in rows


def test_a_turn_no_known_endpoint_has_seen_is_never_repeated() -> None:
    asks, history = Viewer("person_a", local=False, guest=False), ConnectionHistory()
    history.add(HistoryTurn(user_text="q", reply_text="a", said_by="person_a", visibility="person", no_store=False, guest=False,
                            seen_by=None, private_since=time.monotonic()))
    assert history.events("s", asks, endpoint=None) == [] and history.repeats_private(asks, None) is None


def test_a_hosted_turn_never_searches_private_records() -> None:
    """Without the core's leave to look, the words are not compared with anything private, and nothing is claimed about them."""
    searched: list[str] = []

    class Memory:
        allow_core_private_lookup = False

        def search(self, query: str, *_a: Any, **_kw: Any) -> list[Event]:
            searched.append(query)
            return [_mine("My dentist is Dr Zed.")]

    asks = Viewer("person_a", local=False, guest=False)
    assert _holds_private(Memory(), asks, "what did my dentist say") is False and searched == []
    allowed = Memory()
    allowed.allow_core_private_lookup = True
    assert _holds_private(allowed, asks, "what did my dentist say") is True


def test_talking_on_does_not_prolong_a_private_matter(tmp_path: Path) -> None:
    """Four minutes between turns, so never a pause of five: the matter still ends five minutes after it was last named."""
    def four_minutes(brain: Any) -> None:
        for turn in _history_turns(brain):
            if turn.private_since is not None:
                object.__setattr__(turn, "private_since", turn.private_since - 240.0)

    said = [(ACCT_ADULT, "is the biopsy with Dr Zed serious?"), (ACCT_ADULT, "will it rain?"), (ACCT_ADULT, "who won the match?"),
            (ACCT_ADULT, "how far is Lisbon?")]
    _, calls, rows = _talk(tmp_path, [_mine("My biopsy is on Tuesday.")], said, _restates, between=four_minutes)
    kept = {t: v for k, v, t in rows if k == "utterance"}
    assert [kept[t] for _, t in said] == ["person", "person", "household", "household"]
    assert "web_search" not in calls[1]["tools"] and "web_search" in calls[2]["tools"] and "biopsy" not in json.dumps(calls[2]["messages"])


@pytest.mark.parametrize(("record", "said", "private"), [
    ("we have to go to the clinic", "shall we go out", False),
    ("remind me tomorrow about the tests", "what's the weather tomorrow", False),
    ("Müller knows about the money", "call muller", True),
    ("My dentist is Dr Zed.", "is Zed in today", True),
    ("Will is losing his job", "what about Will", True),
    ("Will is losing his job", "Will it rain?", False),
    ("my appointment is at the Little House", "where is the Little House", True),
    ("I changed my will to leave Tom out", "who is in my will", True),
    ("I changed my will to leave Tom out", "will it rain", False),
    ("I changed my will to leave Tom out", "how do I write a new will", True),
    ("I hurt my back", "what can I do about my back", True),
    ("We are selling the house because of the divorce", "what is the house worth", True),
    ("I was fired from work", "should I tell them about work", True),
    ("I am getting my name changed", "how do I get a new name", True),
])
def test_only_a_word_that_names_something_makes_a_turn_private(tmp_path: Path, record: str, said: str, private: bool) -> None:
    _, calls, rows = _talk(tmp_path, [_mine(record)], [(ACCT_ADULT, said)], _restates)
    assert ("utterance", "person" if private else "household", said) in rows
    assert ("web_search" in calls[0]["tools"]) is not private


def test_what_was_said_beside_a_private_matter_does_not_make_later_talk_private(tmp_path: Path) -> None:
    def later(brain: Any) -> None:
        if any(t.user_text.startswith("will it rain in Lisbon") for t in _history_turns(brain)):
            for turn in _history_turns(brain):
                object.__setattr__(turn, "private_since", None if turn.private_since is None else turn.private_since - 301.0)

    said = [(ACCT_ADULT, "is the biopsy with Dr Zed serious?"), (ACCT_ADULT, "will it rain in Lisbon?"), (ACCT_ADULT, "and is Lisbon far?")]
    _, _, rows = _talk(tmp_path, [_mine("My biopsy is on Tuesday.")], said, _restates, between=later)
    kept = {t: v for k, v, t in rows if k == "utterance"}
    assert kept["will it rain in Lisbon?"] == "person" and kept["and is Lisbon far?"] == "household"


@pytest.mark.parametrize(("account", "person", "hint"), [(ACCT_ADULT, "person_a", "private"), (ACCT_TEEN, "teen_a", None)])
def test_words_kept_private_for_their_own_sake_stay_private_beside_a_private_matter(
        tmp_path: Path, account: str, person: str, hint: str | None) -> None:
    """The mark for "only beside a private matter" is not for private mode, nor for a person whose turns are always their own."""
    marks: dict[str, str] = {}

    def matter_over(brain: Any) -> None:
        marks.update(brain._log_memory.db.execute("SELECT text, meta FROM events WHERE kind = 'utterance'").fetchall())
        if any("Zed" in t.user_text for t in _history_turns(brain)) and len(_history_turns(brain)) >= 2:
            for turn in _history_turns(brain):
                object.__setattr__(turn, "private_since", None if turn.private_since is None else turn.private_since - 301.0)

    said = [(account, "is the biopsy with Dr Zed serious?"), (account, "my lupus test came back", hint),
            (account, "where can I read about lupus")]
    _, calls, rows = _talk(tmp_path, [Event(session_id="seed", said_by=person, kind="remember", text="My biopsy is on Tuesday.", visibility="person")], said, _restates, between=matter_over)
    assert ("utterance", "person", "where can I read about lupus") in rows
    assert "web_search" not in calls[-1]["tools"]
    assert BESIDE_PRIVATE not in marks["my lupus test came back"]
