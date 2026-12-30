"""Promises checked through the same gateway a live device uses. ``promises.toml`` lists them all.

A promise that is not kept is ``xfail(strict=True)``: the day it starts working this file fails, so the list gets updated.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web_client.server import create_app

from household.brain import build_household_config
from household.config import parse_config
from test_gateway_ws import _identified, _make_endpoint, _say_as, _sha, _StubHA, _StubLLM, _WSSession
from test_home_tool_ws import _make_endpoint as _make_home_endpoint
from test_home_tool_ws import _StubHomeHA, _StubHomeLLM


def _turns(tmp_path: Path, *texts: str, model_down: bool = False) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Say each text on an adult's own device: the frames of each turn, and what the model was asked."""
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    if model_down:
        local.stop()
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                if not isinstance(hello, dict) or hello["type"] != "hello.ok":
                    raise RuntimeError(f"setup: the device was refused: {hello}")
                for n, text in enumerate(texts):
                    await s.send({"type": "turn.start", "turn_id": f"p{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        if not model_down:
            local.stop()
        ha.stop()
    return replies, local.requests


def _completed(frames: list[Any]) -> bool:
    return any(isinstance(f, dict) and f.get("type") == "reply.done" and f.get("reason") == "complete" for f in frames)


def _timers(tmp_path: Path) -> list[int]:
    """The durations of the timers the core has stored, read from its own database."""
    found: list[int] = []
    for file in (tmp_path / "state").rglob("*"):
        if not file.is_file() or file.read_bytes()[:15] != b"SQLite format 3":
            continue
        db = sqlite3.connect(file)
        try:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'timers'").fetchone():
                found += [int(row[0]) for row in db.execute("SELECT duration_s FROM timers")]
        finally:
            db.close()
    return found


class _FakeDecisionClient:
    def __init__(self, chosen: str) -> None:
        self.chosen = chosen
        self.calls: list[tuple[str, str, str, dict[str, str]]] = []

    def choose(
        self, model: str, state: str, instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.calls.append((model, state, instructions, dict(options)))
        return {k: (0.98 if k == self.chosen else 0.01) for k in options}, None, 10.0


def _routed_turns(
    tmp_path: Path, *texts: str, chosen: str, model_down: bool = False
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Say each text on an adult's own device with the decision router and timer routes configured."""
    local, ha = _StubLLM(), _StubHA()
    hh_cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "decisions": {"router": "gemini-decision-2", "routes": ["timers"]},
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": local.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "fake-ha-tok", "dry_run": False},
    })
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765, decision_client=_FakeDecisionClient(chosen))
    app = create_app(cfg)
    if model_down:
        local.stop()
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                if not isinstance(hello, dict) or hello["type"] != "hello.ok":
                    raise RuntimeError(f"setup: the device was refused: {hello}")
                for n, text in enumerate(texts):
                    await s.send({"type": "turn.start", "turn_id": f"p{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        if not model_down:
            local.stop()
        ha.stop()
    return replies, local.requests


def test_a_request_for_one_skill_does_not_ask_the_model(tmp_path: Path) -> None:
    replies, asked = _routed_turns(tmp_path, "set a timer for 5 minutes", chosen="timer_set")
    assert _completed(replies[0])
    assert _timers(tmp_path) == [300]
    assert asked == []


def test_a_timer_can_be_set_while_the_model_is_down(tmp_path: Path) -> None:
    replies, asked = _routed_turns(tmp_path, "set a timer for 5 minutes", chosen="timer_set", model_down=True)
    assert _completed(replies[0])
    assert _timers(tmp_path) == [300]
    assert asked == []


def test_every_turn_records_whether_a_model_was_asked(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    _turns(tmp_path / "main", "Start Socratic mode", "hello there", "set a timer for 5 minutes")

    game_local, game_ha = _StubLLM(), _StubHA()
    game_app, game_cfg = _make_endpoint(tmp_path / "game", game_local, game_ha)

    async def game_turns() -> None:
        await game_cfg.brain.startup()
        try:
            async with _WSSession(game_app) as s:
                await _identified(s, "@alice:example.org", room="!solo:example.org")
                await _say_as(s, "@alice:example.org", "g1", "Start solo game of questions now")
                await _say_as(s, "@alice:example.org", "g2", "Why is the sky blue?")
        finally:
            await game_cfg.brain.shutdown()

    try:
        asyncio.run(game_turns())
    finally:
        game_local.stop()
        game_ha.stop()

    llm, ha = _StubHomeLLM(), _StubHomeHA()
    app, cfg = _make_home_endpoint(tmp_path / "home", llm, ha, home_tool=True)
    llm.stop()

    async def light_turn() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-tok")
                await s.send({"type": "turn.start", "turn_id": "l1", "input": "text", "text": "turn on the kitchen light"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(light_turn())
    finally:
        ha.stop()
    routes = [json.loads(r.getMessage().removeprefix("core_turn "))["route"] for r in caplog.records
              if r.getMessage().startswith("core_turn ")]
    assert routes == [
        {"via": "direct", "tools": []},
        {"via": "model", "tools": []},
        {"via": "model", "tools": ["set_timer"]},
        {"via": "model", "tools": ["questions_game"]},
        {"via": "model", "tools": ["questions_game"]},
        {"via": "decision", "tools": ["home_assistant"], "skill": "lights"},
    ]


def test_the_timer_check_sees_a_timer_that_was_set(tmp_path: Path) -> None:
    replies, _ = _turns(tmp_path, "set a timer for 5 minutes")
    assert _completed(replies[0]) and _timers(tmp_path) == [300]


def test_a_device_with_the_wrong_token_is_refused(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                answer = await s.hello("hh-alice", "not-the-token")
                assert not (isinstance(answer, dict) and answer.get("type") == "hello.ok")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
    assert local.requests == []


def test_a_light_can_be_switched_while_the_model_is_down(tmp_path: Path) -> None:
    llm, ha = _StubHomeLLM(), _StubHomeHA()
    app, cfg = _make_home_endpoint(tmp_path, llm, ha, home_tool=True)
    llm.stop()

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-tok")
                await s.send({"type": "turn.start", "turn_id": "l1", "input": "text", "text": "turn on the kitchen light"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        ha.stop()
    assert llm.requests == []
    assert [r["body"]["text"] for r in ha.conversation_requests] == ["turn on the Kitchen Light"]


def test_private_turn_without_private_model_warns_and_withholds_private_memories() -> None:
    from household.brain import HouseholdAgent, _TurnLog
    from household.config import LLMEndpoint, _parse_endpoint, endpoint_is_private_capable
    from household.llm import CancelHandle
    from household.memory_view import TurnMemoryView
    from household.policy import decide_turn
    from onmysayso_memory.memory import MemoryPolicy, Viewer

    # Private-capable inference reuses on_house_network (accepts .local and CGNAT; rejects trailing-dot/6to4/public).
    assert endpoint_is_private_capable(LLMEndpoint(url="http://127.0.0.1:8000/v1", model="local"))
    assert endpoint_is_private_capable(LLMEndpoint(url="http://localhost:11434/v1", model="local"))
    assert endpoint_is_private_capable(LLMEndpoint(url="http://server-a:8000/v1", model="local"))
    assert endpoint_is_private_capable(LLMEndpoint(url="http://server-a.local:8000/v1", model="local"))
    assert endpoint_is_private_capable(LLMEndpoint(url="http://100.101.102.103:8000/v1", model="local"))
    assert endpoint_is_private_capable(LLMEndpoint(url="http://[::1]:8000/v1", model="local"))
    # Public domains, public IPv6, IPv4-mapped IPv6 public, decimal/hex IPv4, trailing-dot TLD must fail closed.
    assert not endpoint_is_private_capable(LLMEndpoint(url="https://opencode.ai/zen/v1", model="hosted"))
    assert not endpoint_is_private_capable(LLMEndpoint(url="https://[2606:4700:4700::1111]/v1", model="hosted"))
    assert not endpoint_is_private_capable(LLMEndpoint(url="https://[::ffff:8.8.8.8]/v1", model="hosted"))
    assert not endpoint_is_private_capable(LLMEndpoint(url="http://134744072/v1", model="hosted"))
    assert not endpoint_is_private_capable(LLMEndpoint(url="http://0x08080808/v1", model="hosted"))
    assert not endpoint_is_private_capable(LLMEndpoint(url="http://ai./v1", model="hosted"))
    # Explicit override always wins, is omitted from repr, and rejects non-booleans.
    ep_true = LLMEndpoint(url="https://opencode.ai/zen/v1", model="hosted", private_capable=True)
    assert endpoint_is_private_capable(ep_true)
    assert "private_capable" not in repr(ep_true)
    assert not endpoint_is_private_capable(LLMEndpoint(url="http://127.0.0.1:8000/v1", model="local", private_capable=False))
    assert _parse_endpoint({"url": "https://example.com/v1", "model": "m", "private_capable": True},
                           name="llm", environ={}).private_capable is True
    with pytest.raises(ValueError, match="boolean"):
        _parse_endpoint({"url": "https://example.com/v1", "model": "m", "private_capable": "yes"},
                        name="llm", environ={})

    class _FakeLLM:
        def __init__(self) -> None:
            self.seen: list[list[dict[str, Any]]] = []

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **_: Any):
            self.seen.append(messages)
            yield ("text", "Okay.")

    class _ToolCallingLLM:
        def __init__(self) -> None:
            self.seen: list[list[dict[str, Any]]] = []

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **_: Any):
            self.seen.append(messages)
            if len(self.seen) == 1:
                yield ("tool_calls", [{"id": "c1", "name": "memory_search", "args": {"query": "secret", "scope": "person"}}])
            else:
                yield ("text", "Done.")

    class _FakeTimers:
        def remaining(self) -> list[Any]:
            return []

    class _FakeAssistant:
        timers = _FakeTimers()
        c = type("C", (), {"ha": None})()
        _weather = None
        home = None
        programs = None
        questions = None
        socratic = None
        listening = None
        media = None
        recipes = None
        mcp = None

    class _FakeMemory(MemoryPolicy):
        backend = type("B", (), {"zone": type("Z", (), {"config": type("C", (), {"is_remote": False})()})()})()

        def __init__(self) -> None:
            self._session = "s1"

        def flush(self) -> None:
            return None

        def profile(self, viewer: Any) -> str:
            return "SECRET_PROFILE" if viewer.local else ""

        def open_items(self, viewer: Any) -> str:
            return ""

        def recent(self, viewer: Any, limit: int = 8) -> list[Any]:
            return []

        def search(self, query: str, viewer: Any, scope: str = "person", limit: int = 5, strict: bool = False) -> list[Any]:
            if viewer.local and not viewer.guest:
                return [type("E", (), {"kind": "remember", "text": "SECRET_MEMORY", "session_id": "other", "ts": 0})()]
            return []

    class _FakeHistory:
        def events(self, session_id: str, viewer: Viewer) -> list[Any]:
            return []

    # F1: TurnMemoryView.disallow_private_reads() blocks even a tool requesting Viewer(..., local=True).
    decision = decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False)
    view = TurnMemoryView(
        _FakeMemory(), _FakeHistory(), session_id="s1", access=decision.access,  # type: ignore[arg-type]
        private=True, no_store=False, guest=False, unsure_whose=False,
        open_items_fn=None, private_reader="Alice",
    )
    llm_tool = _ToolCallingLLM()
    agent = HouseholdAgent(hosted=None, local=llm_tool, memory=view, assistant=_FakeAssistant(),
                           user="Alice", local_is_private=False)
    spoken = "".join(agent.run_turn("what is my secret?", decision=decision, turn_id="t1",
                                    turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "kept for you locally" in spoken.lower()
    assert "not truly private" in spoken.lower()
    assert "private memories were withheld" in spoken.lower()
    assert len(llm_tool.seen) >= 2, "expected stub model to call memory_search"
    for req in llm_tool.seen:
        body = json.dumps(req)
        assert "SECRET_PROFILE" not in body
        assert "SECRET_MEMORY" not in body
        assert "Current user identity" not in body  # F7: prompt_is_hosted hides speaker name too

    # Off-the-record: says nothing is kept locally and withholds secrets.
    llm = _FakeLLM()
    otr_agent = HouseholdAgent(hosted=None, local=llm, memory=_FakeMemory(), assistant=_FakeAssistant(),
                               user="Alice", local_is_private=False)
    otr_decision = decide_turn(ceiling="adult", user="Alice", mode="off_the_record", guest_hint=False)
    otr_spoken = "".join(otr_agent.run_turn("just between us", decision=otr_decision, turn_id="t2",
                                            turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "nothing is kept locally" in otr_spoken.lower()
    assert "not truly private" in otr_spoken.lower()
    assert "SECRET_PROFILE" not in json.dumps(llm.seen[-1])
    assert "SECRET_MEMORY" not in json.dumps(llm.seen[-1])

    # F2: Guest and child private turns must NOT claim the turn is kept locally.
    for role_ceiling, role_user, role_guest in [("adult", "Alice", True), ("child", "Kid", False)]:
        role_decision = decide_turn(ceiling=role_ceiling, user=role_user, mode="private", guest_hint=role_guest)
        role_spoken = "".join(otr_agent.run_turn("secret", decision=role_decision, turn_id=f"r-{role_user}",
                                                 turn_log=_TurnLog(), cancel=CancelHandle()))
        assert "nothing is kept locally" in role_spoken.lower()
        assert "kept for you locally" not in role_spoken.lower()

    # F11: Normal-mode turn on a non-private model emits no private-turn warning.
    normal_decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    normal_spoken = "".join(otr_agent.run_turn("hello there", decision=normal_decision, turn_id="n1",
                                               turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "not truly private" not in normal_spoken.lower()
    assert "SECRET_PROFILE" not in json.dumps(llm.seen[-1])

    # Control: when local IS private-capable, no warning is emitted and identity + private memories reach the prompt.
    local_llm = _FakeLLM()
    local_agent = HouseholdAgent(hosted=None, local=local_llm, memory=_FakeMemory(), assistant=_FakeAssistant(),
                                 user="Alice", local_is_private=True)
    local_spoken = "".join(local_agent.run_turn("what is my secret?", decision=decision, turn_id="t3",
                                                turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "not truly private" not in local_spoken.lower()
    local_sent = json.dumps(local_llm.seen[-1])
    assert "SECRET_PROFILE" in local_sent
    assert "SECRET_MEMORY" in local_sent
    assert "Current user identity" in local_sent

    # F4: when zone reports can_store=False, warning must NOT claim the turn is kept locally.
    class _NoStoreView(TurnMemoryView):
        def can_store(self, event: Any) -> bool:
            return False

    ns_view = _NoStoreView(
        _FakeMemory(), _FakeHistory(), session_id="s1", access=decision.access,  # type: ignore[arg-type]
        private=True, no_store=False, guest=False, unsure_whose=False,
        open_items_fn=None, private_reader="Alice",
    )
    ns_agent = HouseholdAgent(hosted=None, local=_FakeLLM(), memory=ns_view, assistant=_FakeAssistant(),
                              user="Alice", local_is_private=False)
    ns_spoken = "".join(ns_agent.run_turn("secret", decision=decision, turn_id="ns1",
                                          turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "nothing is kept locally" in ns_spoken.lower()
    assert "kept for you locally" not in ns_spoken.lower()

    # F5: unsure_whose=True must NOT claim the turn is kept locally.
    uw_view = TurnMemoryView(
        _FakeMemory(), _FakeHistory(), session_id="s1", access=decision.access,  # type: ignore[arg-type]
        private=True, no_store=False, guest=False, unsure_whose=True,
        open_items_fn=None, private_reader="Alice",
    )
    uw_agent = HouseholdAgent(hosted=None, local=_FakeLLM(), memory=uw_view, assistant=_FakeAssistant(),
                              user="Alice", local_is_private=False)
    uw_spoken = "".join(uw_agent.run_turn("secret", decision=decision, turn_id="uw1",
                                          turn_log=_TurnLog(), cancel=CancelHandle()))
    assert "nothing is kept locally" in uw_spoken.lower()
    assert "kept for you locally" not in uw_spoken.lower()


def test_gateway_withholds_private_memory_when_llm_marked_not_private(tmp_path: Path) -> None:
    """F3: end-to-end through HouseholdBrain + WebSocket gateway with llm.private_capable=False."""
    from household.config import LLMEndpoint, parse_config
    from onmysayso_memory.memory import Event
    from web_client.server import create_app

    local, ha = _StubLLM(), _StubHA()
    # Build an endpoint whose config explicitly sets llm.private_capable=False.
    import hashlib

    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": local.url, "model": "stub-local", "private_capable": False},
        "ha": {"url": ha.url, "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    hh_cfg = parse_config(raw)
    assert hh_cfg.llm == LLMEndpoint(url=local.url, model="stub-local", private_capable=False)
    from household.brain import build_household_config

    ws_cfg = build_household_config(hh_cfg)
    app = create_app(ws_cfg)
    secret = "the blue heron nests here"
    replies: list[list[Any]] = []

    async def case() -> None:
        await ws_cfg.brain.startup()
        try:
            assert ws_cfg.brain._memory_policy is not None
            ws_cfg.brain._memory_policy.append(Event(
                session_id="seed-sess", said_by="Alice", kind="remember", text=secret, visibility="person",
            ))
            ws_cfg.brain._memory_policy.flush()
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello.get("type") == "hello.ok"
                # Private turn: warns and withholds secret.
                await s.send({"type": "turn.start", "turn_id": "g-priv", "input": "text",
                              "text": "private mode, what is my passphrase?"})
                replies.append(await s.until("reply.done"))
                # Normal turn: no private warning, still withholds secret.
                await s.send({"type": "turn.start", "turn_id": "g-norm", "input": "text",
                              "text": "what is my passphrase?"})
                replies.append(await s.until("reply.done"))
        finally:
            await ws_cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()

    assert local.requests, "expected stub LLM to be called"
    for req in local.requests:
        assert secret not in json.dumps(req), "private memory leaked to non-private llm"

    def _spoken(frames: list[Any]) -> str:
        return "".join(f.get("delta", "") for f in frames if isinstance(f, dict) and "delta" in f).lower()

    assert "not truly private" in _spoken(replies[0])
    assert "not truly private" not in _spoken(replies[1])


def test_normal_turn_about_private_matter_stays_person_visible_on_non_private_llm(tmp_path: Path) -> None:
    """F1 (round 3): normal turn matching private records stays 'person' visible, never 'household'."""
    import hashlib

    from household.brain import build_household_config
    from household.config import parse_config
    from onmysayso_memory.memory import Event, Viewer
    from web_client.server import create_app

    local, ha = _StubLLM(), _StubHA()
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": local.url, "model": "stub-local", "private_capable": False},
        "ha": {"url": ha.url, "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    ws_cfg = build_household_config(parse_config(raw))
    app = create_app(ws_cfg)
    secret = "My dentist is Dr Zed."

    async def case() -> None:
        await ws_cfg.brain.startup()
        try:
            pol = ws_cfg.brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="Alice", kind="remember", text=secret, visibility="person"))
            pol.flush()
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello.get("type") == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "f1-n", "input": "text",
                              "text": "what did I say about dentist Zed?"})
                await s.until("reply.done")
            pol.flush()
            bob_hits = pol.search("dentist Zed", Viewer("Bob", local=False, guest=False), scope="household", limit=10)
            assert bob_hits == [], f"normal turn about private record leaked to Bob: {bob_hits}"
            alice_hits = pol.search("dentist Zed", Viewer("Alice", local=True, guest=False), scope="person", limit=10)
            assert any(e.kind == "utterance" and "what did I say about dentist Zed?" in e.text and e.visibility == "person" for e in alice_hits)
            for req in local.requests:
                assert secret not in json.dumps(req), "private record leaked to non-private llm"
        finally:
            await ws_cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_forget_works_on_non_private_llm_without_leaking_to_model(tmp_path: Path) -> None:
    """F3/F4 (round 3): forget finds and deletes private records under the non-private read cap."""
    from types import SimpleNamespace

    from household.brain import HouseholdAgent, _TurnLog
    from household.forget import ForgetRequest
    from household.llm import CancelHandle
    from household.memory_view import ConnectionHistory, TurnMemoryView
    from household.policy import decide_turn
    from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer

    secret = "My dentist is Dr Zed."

    for mode in ("private", "normal"):
        db_path = tmp_path / f"mem-{mode}.sqlite"
        log_mem = LogMemory(db_path)
        policy = MemoryPolicy(log_mem)
        policy.append(Event(session_id="seed", said_by="Alice", kind="utterance", text=secret, visibility="person"))
        policy.flush()
        decision = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
        forgetting = ForgetRequest()
        view = TurnMemoryView(
            policy, ConnectionHistory(), session_id="s1", access=decision.access,
            private=decision.holds_private, no_store=False, guest=False, unsure_whose=False,
            open_items_fn=None, private_reader="Alice",
        )

        class _ForgetLLM:
            def __init__(self) -> None:
                self.seen: list[Any] = []

            def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **_: Any):
                self.seen.append(messages)
                if len(self.seen) == 1:
                    yield ("tool_calls", [{"id": "c1", "name": "forget", "args": {"what": "dentist"}}])
                else:
                    yield ("text", "Checking.")

        llm = _ForgetLLM()
        assistant = SimpleNamespace(
            timers=SimpleNamespace(remaining=lambda: []),
            c=SimpleNamespace(ha=None), _weather=None, home=None, programs=None,
            questions=None, socratic=None, listening=None, media=None, recipes=None, mcp=None,
            forgetting=forgetting,
        )
        agent = HouseholdAgent(hosted=None, local=llm, memory=view, assistant=assistant,
                               user="Alice", local_is_private=False)
        ask_reply = "".join(agent.run_turn("get rid of that thing about the teeth doctor", decision=decision, turn_id="f1",
                                           turn_log=_TurnLog(), cancel=CancelHandle()))
        assert "shall i forget" in ask_reply.lower(), f"{mode}: unexpected reply {ask_reply!r}"
        for req in llm.seen:
            assert secret not in json.dumps(req), f"{mode}: private secret leaked to non-private llm"

        assistant.forgetting = ForgetRequest(before=forgetting.asked)
        yes_reply = "".join(agent.run_turn("yes", decision=decision, turn_id="f2",
                                           turn_log=_TurnLog(), cancel=CancelHandle()))
        assert "forgotten" in yes_reply.lower(), f"{mode}: unexpected yes reply {yes_reply!r}"
        policy.flush()
        assert policy.search("dentist", Viewer("Alice", local=True), scope="person", limit=10) == []
        policy.close()
        log_mem.db.close()


def test_startup_warning_logs_hostname_only(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """F6 (round 3): startup warning logs hostname only, never credentials or query string."""
    import hashlib

    from household.brain import HouseholdBrain
    from household.config import parse_config

    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://" + "user:" + "SUPERSECRET" + "@llm.example.com/v1?key=TOK123", "model": "m"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    caplog.set_level(logging.WARNING)
    HouseholdBrain(parse_config(raw))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "llm.example.com" in text
    assert "SUPERSECRET" not in text
    assert "TOK123" not in text


def test_forget_readout_on_hosted_turn_never_reaches_hosted_model(tmp_path: Path) -> None:
    """Round-4 early notice: forget read-out of a private record stays person-private and off hosted prompts."""
    import hashlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    from household.brain import build_household_config
    from household.config import parse_config
    from onmysayso_memory.memory import Event, Viewer
    from web_client.server import create_app

    hosted_requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            hosted_requests.append(body)
            msgs = body.get("messages") or []
            tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
            user_msgs = [str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if not tool_msgs and user_msgs and "forget my dentist" in user_msgs[-1].lower():
                tc = [{"index": 0, "id": "c1", "type": "function",
                       "function": {"name": "forget", "arguments": json.dumps({"what": "dentist"})}}]
                chunk = {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": tc}}]}
            else:
                chunk = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Okay."}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    hosted_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    local, ha = _StubLLM(), _StubHA()
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": local.url, "model": "stub-local"},
        "hosted": {"url": hosted_url, "model": "stub-hosted", "prefer": True},
        "ha": {"url": ha.url, "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    ws_cfg = build_household_config(parse_config(raw))
    app = create_app(ws_cfg)
    secret = "My dentist is Dr Zed."

    async def case() -> None:
        await ws_cfg.brain.startup()
        try:
            pol = ws_cfg.brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="Alice", kind="remember", text=secret, visibility="person"))
            pol.flush()
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello.get("type") == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "fh1", "input": "text", "text": "forget my dentist"})
                frames = await s.until("reply.done")
                spoken = "".join(f.get("delta", "") for f in frames if isinstance(f, dict) and "delta" in f).lower()
                # Hosted turns must neither find nor disclose private records.
                assert "shall i forget" not in spoken
                assert "dr zed" not in spoken
                before_t2 = len(hosted_requests)
                await s.send({"type": "turn.start", "turn_id": "fh2", "input": "text", "text": "what did we just talk about?"})
                await s.until("reply.done")
                assert len(hosted_requests) > before_t2, "expected turn 2 to reach hosted stub"
            pol.flush()
            assert pol.search("Dr Zed", Viewer("Bob", local=False, guest=False), scope="household", limit=10) == []
        finally:
            await ws_cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        server.shutdown()
        server.server_close()
        ha.stop()

    assert hosted_requests, "expected hosted stub to receive turns"
    tool_results = [
        str(m.get("content", ""))
        for req in hosted_requests
        for m in (req.get("messages") or [])
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    assert any("Nothing matched" in res for res in tool_results), f"expected forget tool result, got {tool_results}"
    for req in hosted_requests:
        assert "Dr Zed" not in json.dumps(req), "private forget read-out leaked to hosted model"


class _FakeForgetLLM:
    """In-process chat stub that calls ``forget(what=forget_what)`` when ``match_phrase`` is the latest user turn."""

    def __init__(self, match_phrase: str, forget_what: str) -> None:
        self._match_phrase = match_phrase.lower()
        self._forget_what = forget_what
        self.requests: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **_: Any):
        self.requests.append(json.loads(json.dumps(messages)))
        last_user = next(
            (str(m.get("content", "")) for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"),
            "",
        )
        last_is_tool = bool(messages) and isinstance(messages[-1], dict) and messages[-1].get("role") == "tool"
        if not last_is_tool and self._match_phrase in last_user.lower():
            yield ("tool_calls", [{"id": "c1", "name": "forget", "args": {"what": self._forget_what}}])
        else:
            yield ("text", "Okay.")


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_household_only_forget_leaves_later_turns_household_visible(tmp_path: Path, answer: str) -> None:
    """F4: a forget that touches only household records leaves later turns household-visible."""
    import hashlib

    from household.brain import build_household_config
    from household.config import parse_config
    from onmysayso_memory.memory import Event, Viewer
    from web_client.server import create_app

    local_llm = _FakeForgetLLM("forget that the gate is blue", "the gate is blue")
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "stub-local", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    ws_cfg = build_household_config(parse_config(raw))
    ws_cfg.brain._local_llm = local_llm
    app = create_app(ws_cfg)

    def _spoken(frames: list[Any]) -> str:
        return "".join(f.get("delta", "") for f in frames if isinstance(f, dict) and "delta" in f).lower()

    async def case() -> None:
        await ws_cfg.brain.startup()
        try:
            pol = ws_cfg.brain._memory_policy
            assert pol is not None
            pol.append(Event(session_id="seed", said_by="Alice", kind="remember",
                             text="The gate is blue.", visibility="household"))
            pol.flush()
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello.get("type") == "hello.ok"
                await s.send({"type": "turn.start", "turn_id": "f4-1", "input": "text",
                              "text": "forget that the gate is blue"})
                r1 = _spoken(await s.until("reply.done"))
                assert "shall i forget" in r1 and "the gate is blue" in r1

                await s.send({"type": "turn.start", "turn_id": "f4-2", "input": "text", "text": answer})
                r2 = _spoken(await s.until("reply.done"))
                expected = "forgotten" if answer == "yes" else "kept"
                assert expected in r2

                await s.send({"type": "turn.start", "turn_id": "f4-3", "input": "text",
                              "text": "the bins go out Tuesday"})
                await s.until("reply.done")
            pol.flush()
            bob_bins = pol.search("bins Tuesday", Viewer("Bob", local=False, guest=False), scope="household", limit=10)
            assert any(e.kind == "utterance" and "bins go out Tuesday" in e.text and e.visibility == "household"
                       for e in bob_bins), f"household-only forget hid later turn from Bob: {bob_bins}"
            if answer == "yes":
                assert pol.search("gate blue", Viewer("Alice", local=True, guest=False), scope="person", limit=10) == []
            else:
                bob_kept = pol.search("kept", Viewer("Bob", local=False, guest=False), scope="household", limit=10)
                assert any(e.kind == "assistant" and "kept" in e.text.lower() for e in bob_kept)
        finally:
            await ws_cfg.brain.shutdown()

    asyncio.run(case())
    assert local_llm.requests


@pytest.mark.parametrize("mode", ["non_private_llm", "hosted_configured"])
@pytest.mark.parametrize("answer", ["no", "yes", "yes, Dr Zed"])
def test_private_forget_readout_and_answer_stay_private_across_turns(
    tmp_path: Path, mode: str, answer: str
) -> None:
    """F5: forget read-out and answer turn stay person-private through HouseholdBrain even with no shared words."""
    import hashlib

    from household.brain import build_household_config
    from household.config import parse_config
    from onmysayso_memory.memory import Event, Viewer
    from web_client.server import create_app

    secret = "My dentist is Dr Zed."
    phrase = "get rid of that thing about the teeth doctor"
    local_llm = _FakeForgetLLM(phrase, "dentist")
    hosted_llm = _FakeForgetLLM(phrase, "dentist")
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "stub-local", "private_capable": mode == "hosted_configured"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok"},
        "devices": [
            {"device_id": "hh-alice", "token_sha256": hashlib.sha256(b"alice-secret-token").hexdigest(),
             "ceiling": "adult", "user": "Alice"},
        ],
    }
    if mode == "hosted_configured":
        raw["hosted"] = {"url": "http://127.0.0.1:9/v1", "model": "stub-hosted", "prefer": True}
    ws_cfg = build_household_config(parse_config(raw))
    ws_cfg.brain._local_llm = local_llm
    if mode == "hosted_configured":
        ws_cfg.brain._hosted_llm = hosted_llm
    app = create_app(ws_cfg)

    def _spoken(frames: list[Any]) -> str:
        return "".join(f.get("delta", "") for f in frames if isinstance(f, dict) and "delta" in f).lower()

    async def case() -> None:
        await ws_cfg.brain.startup()
        try:
            pol = ws_cfg.brain._memory_policy
            assert pol is not None
            # Seed as utterance (not remember) so _holds_private does not mask the forget read-out marking.
            pol.append(Event(session_id="seed", said_by="Alice", kind="utterance",
                             text=secret, visibility="person"))
            pol.flush()
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                assert isinstance(hello, dict) and hello.get("type") == "hello.ok"
                t1_text = f"private mode, {phrase}" if mode == "hosted_configured" else phrase
                await s.send({"type": "turn.start", "turn_id": "f5-1", "input": "text", "text": t1_text})
                r1 = _spoken(await s.until("reply.done"))
                assert "shall i forget" in r1 and "dr zed" in r1, f"{mode}/{answer}: expected read-out, got {r1!r}"

                await s.send({"type": "turn.start", "turn_id": "f5-2", "input": "text", "text": answer})
                r2 = _spoken(await s.until("reply.done"))
                if answer == "no":
                    assert "kept" in r2
                elif answer == "yes":
                    assert "forgotten" in r2
                else:
                    assert "haven't done anything yet" in r2

                before_local = len(local_llm.requests)
                before_hosted = len(hosted_llm.requests)
                await s.send({"type": "turn.start", "turn_id": "f5-3", "input": "text",
                              "text": "what did we just talk about?"})
                await s.until("reply.done")
                if mode == "hosted_configured":
                    assert len(hosted_llm.requests) > before_hosted, "expected follow-up to reach hosted stub"
                else:
                    assert len(local_llm.requests) > before_local, "expected follow-up to reach non-private llm"
            pol.flush()
            bob_zed = pol.search("Dr Zed", Viewer("Bob", local=False, guest=False), scope="household", limit=10)
            assert bob_zed == [], f"{mode}/{answer}: Dr Zed leaked to household search: {bob_zed}"
            if answer == "no":
                bob_kept = pol.search("kept", Viewer("Bob", local=False, guest=False), scope="household", limit=10)
                assert bob_kept == [], f"{mode}/{answer}: private forget answer leaked to Bob: {bob_kept}"
                alice_kept = pol.search("kept", Viewer("Alice", local=True, guest=False), scope="person", limit=10)
                assert any(e.kind == "assistant" and e.visibility == "person" for e in alice_kept)
            elif answer == "yes":
                assert pol.search("dentist", Viewer("Alice", local=True, guest=False), scope="person", limit=10) == []
        finally:
            await ws_cfg.brain.shutdown()

    asyncio.run(case())

    if mode == "non_private_llm":
        for req in local_llm.requests:
            assert "dr zed" not in json.dumps(req).lower(), f"{mode}/{answer}: Dr Zed leaked to non-private llm"
    else:
        for req in hosted_llm.requests:
            assert "dr zed" not in json.dumps(req).lower(), f"{mode}/{answer}: Dr Zed leaked to hosted model"
