"""The open question rule — only the last spoken question at this microphone, narrow and policy-controlled.

Tests go through ``HouseholdBrain`` + ``web_client.server.create_app`` in-process (no loopback sockets)
with prompt-sensitive scripted LLMs and synthetic identities only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_memory.memory import Event
from onmysayso_tools.mcp import McpAnswer
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from household import brain as brain_mod
from household.brain import build_household_config
from household.config import parse_config
from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who
from household.mcp_tools import Definition, McpHub
from household.memory_view import TurnMemoryView
from household.request_log import DIR_NAME

ACCT_ADULT = "@acct_a:example.invalid"
ACCT_ADULT_B = "@acct_b:example.invalid"
ACCT_NO_HOSTED = "@acct_nh:example.invalid"
ACCT_TEEN = "@acct_t:example.invalid"
ACCT_CHILD = "@acct_c:example.invalid"
ACCT_UNKNOWN = "@acct_u:example.invalid"
ROOM_A = "kitchen"
ROOM_B = "bedroom"
TOKEN = "gw-tok"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()

SECRET_CODE = "COBALT-99"
HAMMETT_ASK = "Play a book by Hammett"
HAMMETT_Q = "Did you mean Dashiell Hammett?"
CHAPTER_ASK = "Play The Maltese Falcon"
CHAPTER_Q = "Should I start at chapter one?"


class _ScriptedModel:
    """Inspects the received prompt so answers genuinely depend on what reached the model."""

    def __init__(
        self,
        script: Callable[[list[dict[str, Any]], set[str]], list[tuple[str, Any]]] | None = None,
        *,
        name: str = "local:local-m",
        base: str = "http://127.0.0.1:9/v1",
        model: str = "local-m",
    ) -> None:
        self._script = script
        self.name = name
        self.base = base
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any,
    ) -> Iterator[tuple[str, Any]]:
        del cancel
        tool_names = {t["function"]["name"] for t in tools}
        snap = json.loads(json.dumps(messages))
        self.calls.append({"messages": snap, "tools": tool_names})
        if self._script is not None:
            yield from self._script(snap, tool_names)
            return
        sys_prompt = snap[0]["content"]
        user = snap[-1]["content"]
        if snap[-1]["role"] == "tool":
            yield ("text", f"TOOL-OUT:{snap[-1]['content']}")
            return
        if "hammett" in user.lower():
            yield ("text", HAMMETT_Q)
        elif "maltese falcon" in user.lower():
            yield ("text", CHAPTER_Q)
        elif "secret code" in user.lower():
            yield ("text", f"Okay, I noted {SECRET_CODE}.")
        elif user.strip().lower().startswith("yes"):
            if CHAPTER_Q in sys_prompt:
                yield ("text", "Starting chapter one.")
            elif HAMMETT_Q in sys_prompt:
                yield ("text", "Playing Dashiell Hammett.")
            else:
                yield ("text", "MISSING-QUESTION")
        else:
            yield ("text", f"Echo: {user}")


class _Conn:
    """In-process ASGI WebSocket session."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._n = 0
        self.task: asyncio.Task[None] | None = None

    async def send(self, obj: dict[str, Any]) -> None:
        await self._in.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def recv(self) -> dict[str, Any]:
        ev = await asyncio.wait_for(self._out.get(), 5.0)
        return json.loads(ev["text"]) if ev.get("text") else ev

    async def open(self, *, device_id: str = "gw", room: str = ROOM_A, identify: str | None = None) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self._app(
            {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "wss",
             "subprotocols": [], "client": ("stub", 0)},
            self._in.get, self._out.put,
        ))
        assert (await self.recv())["type"] == "websocket.accept"
        await self.send({
            "type": "hello", "protocol": 1, "device_id": device_id, "token": TOKEN, "client_kind": "satellite",
            "room": room, "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        })
        assert (await self.recv())["type"] == "hello.ok"
        if identify is not None:
            await self.send({"type": "speaker.identify", "account": identify, "method": "both", "score": 0.9})
            assert (await self.recv())["state"] == "identified"

    async def say(
        self,
        text: str,
        *,
        account: str | None = None,
        hint: str | None = None,
        turn_source: str | None = None,
        spoken_question: str | None = None,
        playing: bool | None = None,
    ) -> str:
        self._n += 1
        msg: dict[str, Any] = {"type": "turn.start", "turn_id": f"t{self._n}", "input": "text", "text": text}
        if account is not None:
            msg["speaker"] = {"account": account}
        if hint is not None:
            msg["privacy_hint"] = hint
        if turn_source is not None:
            msg["turn_source"] = turn_source
        if spoken_question is not None:
            msg["spoken_question"] = spoken_question
        if playing is not None:
            msg["playing"] = playing
        await self.send(msg)
        chunks: list[str] = []
        while True:
            ev = await self.recv()
            if ev.get("type") == "reply.text" and not ev.get("interim"):
                chunks.append(ev["delta"])
            elif ev["type"] == "reply.done":
                assert ev.get("reason") == "complete", ev
                return "".join(chunks)

    async def listen_start(self, source: str) -> None:
        await self.send({"type": "listen.start", "source": source})
        await asyncio.sleep(0.02)

    async def listen_end(self) -> None:
        await self.send({"type": "listen.end"})
        await asyncio.sleep(0.02)

    async def close(self) -> None:
        await self._in.put({"type": "websocket.disconnect", "code": 1000})
        if self.task is not None:
            await asyncio.wait_for(self.task, 5.0)


def _house(
    tmp_path: Path,
    *,
    local_is_private: bool = True,
    with_hosted: bool = False,
    child_memory: bool = False,
    save_requests: bool = False,
    lua_policy: str | None = None,
    lua_delegates: tuple[str, ...] = (),
    script: Callable[[list[dict[str, Any]], set[str]], list[tuple[str, Any]]] | None = None,
    hosted_script: Callable[[list[dict[str, Any]], set[str]], list[tuple[str, Any]]] | None = None,
) -> tuple[Any, Any, _ScriptedModel, _ScriptedModel | None]:
    accounts = {
        ACCT_ADULT: {"person": "person_a", "ceiling": "adult", "caps": "all"},
        ACCT_ADULT_B: {"person": "person_b", "ceiling": "adult", "caps": "all"},
        ACCT_NO_HOSTED: {
            "person": "person_nh", "ceiling": "adult",
            "caps": ["LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "MEMORY_READ", "MEMORY_WRITE", "WEB_EGRESS", "READ_PRIVATE_MEMORY"],
        },
        ACCT_TEEN: {"person": "teen_a", "ceiling": "teen"},
        ACCT_CHILD: {"person": "child_a", "ceiling": "child"},
        ACCT_UNKNOWN: {"person": "unknown_a", "ceiling": "unknown"},
    }
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "local-m", "private_capable": local_is_private},
        "ha": {"url": "http://127.0.0.1:9", "token": "stub", "dry_run": True, "home_tool": False},
        "devices": [
            {"device_id": "gw", "token_sha256": TOKEN_HASH, "user": None, "ceiling": "unknown",
             "gateway": True, "attested_accounts": accounts},
            {"device_id": "gw2", "token_sha256": TOKEN_HASH, "user": None, "ceiling": "unknown",
             "gateway": True, "attested_accounts": accounts},
        ],
    }
    if with_hosted:
        raw["hosted"] = {"url": "https://hosted.example.invalid/v1", "model": "cloud-m", "prefer": True, "api_key": "k"}
    if save_requests:
        raw["debug"] = {"save_requests": True}
    if child_memory:
        raw["people"] = {"child_a": {"memory": True}}
    if lua_policy is not None:
        pdir = tmp_path / "policies"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "oq.lua").write_text(lua_policy, encoding="utf-8")
        raw["policy"] = {
            "dir": str(pdir),
            "decisions": {"open_question": {"engine": "lua", "file": "oq.lua", "delegates": list(lua_delegates)}},
        }
    cfg = build_household_config(parse_config(raw, environ={}))
    local_model = _ScriptedModel(script, name="local:local-m", base="http://127.0.0.1:9/v1", model="local-m")
    hosted_model = (
        _ScriptedModel(hosted_script if hosted_script is not None else script,
                       name="hosted:cloud-m", base="https://hosted.example.invalid/v1", model="cloud-m")
        if with_hosted else None
    )
    assert cfg.brain is not None
    cfg.brain._local_llm = local_model  # type: ignore[assignment]
    cfg.brain._hosted_llm = hosted_model  # type: ignore[assignment]
    return create_app(cfg), cfg.brain, local_model, hosted_model


# ------------------------------------------------------------------ Point 1: ONLY the last spoken question

@pytest.mark.parametrize(("answer_acct", "answer_hint"), [
    (ACCT_ADULT, "restricted"),   # lowered adult on same account
    (ACCT_ADULT, "teen"),         # adult lowered to teen
    (ACCT_ADULT_B, None),         # another recognized adult
    (ACCT_TEEN, None),            # teen
    (ACCT_CHILD, None),           # child
    (ACCT_UNKNOWN, None),         # unknown voice
    (ACCT_ADULT, "guest"),        # guest hint
])
def test_only_last_question_visible_on_followup_without_user_text_or_name(
    tmp_path: Path, answer_acct: str, answer_hint: str | None,
) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult = _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            c_other = c_adult if answer_acct == ACCT_ADULT else _Conn(app)
            if c_other is not c_adult:
                await c_other.open(identify=answer_acct)
            try:
                await c_adult.say(f"Remember my secret code is {SECRET_CODE}", account=ACCT_ADULT, turn_source="wake")
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                reply = await c_other.say(
                    "Yes.", account=answer_acct, hint=answer_hint, turn_source="followup", spoken_question=HAMMETT_Q,
                )
                assert "Playing Dashiell Hammett." in reply
                answer_sys = model.calls[-1]["messages"][0]["content"]
                assert f"You: {HAMMETT_Q}" in answer_sys
                assert HAMMETT_ASK not in answer_sys
                assert SECRET_CODE not in answer_sys
                if answer_acct != ACCT_ADULT:
                    assert "person_a" not in answer_sys
            finally:
                if c_other is not c_adult:
                    await c_other.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_review_f3_shoe_size_fact_cannot_be_stored_for_second_person(tmp_path: Path) -> None:
    """F3: A says 'My shoe size is 4207', we ask 'Shall I remember that?', B says 'Yes please': nothing saved for B."""
    # Four digits: the prompt ends with the time of day, which holds any two-digit number once an hour.
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", f"SAVED:{messages[-1]['content']}")]
        user = messages[-1]["content"]
        sys_prompt = messages[0]["content"]
        if "shoe size" in user.lower():
            return [("text", "Got it, your shoe size is 4207. Shall I remember that?")]
        if "yes" in user.lower() and "4207" in sys_prompt and "remember" in tools:
            return [("tool_calls", [{"id": "r1", "name": "remember", "args": {"fact": "Shoe size is 4207"}}])]
        if "yes" in user.lower() and "Shall I remember that?" in sys_prompt:
            return [("text", "What would you like me to remember?")]
        return [("text", "MISSING-QUESTION")]

    app, brain, model, _ = _house(tmp_path, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            c_a, c_b = _Conn(app), _Conn(app)
            await c_a.open(identify=ACCT_ADULT)
            await c_b.open(identify=ACCT_ADULT_B)
            try:
                r1 = await c_a.say("My shoe size is 4207", account=ACCT_ADULT, turn_source="wake")
                assert r1 == "Got it, your shoe size is 4207. Shall I remember that?"
                r2 = await c_b.say(
                    "Yes please", account=ACCT_ADULT_B, turn_source="followup",
                    spoken_question="Shall I remember that?",
                )
                assert r2 == "What would you like me to remember?"
                b_sys = model.calls[-1]["messages"][0]["content"]
                assert "You: Shall I remember that?" in b_sys
                assert "shoe size" not in b_sys.lower()
                assert "4207" not in b_sys
                assert "Got it" not in b_sys
                assert "person_a" not in b_sys
                assert brain._memory_policy.profile(brain_mod.Viewer("person_b", local=True)) == ""
            finally:
                await c_b.close()
                await c_a.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_review_f4_child_sentence_never_reaches_adult_prompt_or_request_log(tmp_path: Path) -> None:
    """F4: child's utterance must never reach the prompt or the request-log row of an adult answering."""
    child_secret = "ACORN-TREEHOUSE-7"

    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        user = messages[-1]["content"]
        if "acorn" in user.lower():
            return [("text", f"You mentioned {child_secret}. Should I set a timer?")]
        if user.strip().lower().startswith("yes") and "Should I set a timer?" in messages[0]["content"]:
            return [("text", "Sure, for how long?")]
        return [("text", "MISSING-QUESTION")]

    app, brain, model, _ = _house(tmp_path, save_requests=True, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            c_child, c_adult = _Conn(app), _Conn(app)
            await c_child.open(identify=ACCT_CHILD)
            await c_adult.open(identify=ACCT_ADULT)
            try:
                await c_child.say(f"My club code is {child_secret}", account=ACCT_CHILD, turn_source="wake")
                r = await c_adult.say(
                    "Yes.", account=ACCT_ADULT, turn_source="followup",
                    spoken_question="Should I set a timer?",
                )
                assert r == "Sure, for how long?"
                adult_sys = model.calls[-1]["messages"][0]["content"]
                assert "You: Should I set a timer?" in adult_sys
                assert child_secret not in adult_sys
                assert "My club code" not in adult_sys
                assert "child_a" not in adult_sys
                log_dir = tmp_path / "state" / DIR_NAME
                rows = [p.read_text(encoding="utf-8") for p in sorted(log_dir.glob("*.jsonl"))]
                assert rows, "expected adult turn to write a request-log row"
                assert all(child_secret not in row and "My club code" not in row for row in rows)
            finally:
                await c_adult.close()
                await c_child.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_answering_turn_keeps_its_own_lowered_rights(tmp_path: Path) -> None:
    def tool_script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", f"RESULT:{messages[-1]['content']}")]
        user = messages[-1]["content"]
        if "office light" in user.lower():
            return [("text", "Should I turn the office light on?")]
        if user.strip().lower() == "yes." and "Should I turn the office light on?" in messages[0]["content"]:
            return [("tool_calls", [{"id": "c1", "name": "office_light", "args": {"on": True}}])]
        return [("text", "MISSING-QUESTION")]

    app, brain, model, _ = _house(tmp_path, script=tool_script)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult = _Conn(app)
            c_unk = _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                q = "Should I turn the office light on?"
                assert await c_adult.say("Turn on the office light", account=ACCT_ADULT, turn_source="wake") == q
                reply_low = await c_adult.say("Yes.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=q)
                assert "not allowed" in reply_low.lower()
                assert "office_light" not in model.calls[-2]["tools"]
                assert brain._ha.calls == []

                assert await c_adult.say("Turn on the office light", account=ACCT_ADULT, turn_source="wake") == q
                reply_unk = await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=q)
                assert "not allowed" in reply_unk.lower()
                assert "office_light" not in model.calls[-2]["tools"]
                assert brain._ha.calls == []

                assert await c_adult.say("Turn on the office light", account=ACCT_ADULT, turn_source="wake") == q
                reply_ok = await c_adult.say("Yes.", account=ACCT_ADULT, turn_source="followup", spoken_question=q)
                assert "not allowed" not in reply_ok.lower()
                assert len(brain._ha.calls) == 1
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_recognized_voice_sees_own_history_without_duplication_and_lowered_words_stay_out(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            conn = _Conn(app)
            await conn.open(identify=ACCT_ADULT)
            try:
                await conn.say("The soup is tomato.", account=ACCT_ADULT, turn_source="wake")
                assert await conn.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q

                assert await conn.say("Yes.", account=ACCT_ADULT, turn_source="followup", spoken_question=HAMMETT_Q) == "Playing Dashiell Hammett."
                adult_sys = model.calls[-1]["messages"][0]["content"]
                assert "The soup is tomato." in adult_sys
                assert adult_sys.count(HAMMETT_Q) == 1

                assert await conn.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                await conn.say("Yes, also queue jazz-marker-77.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q)
                await conn.say("What did I just say?", account=ACCT_ADULT, turn_source="wake")
                later_adult_sys = model.calls[-1]["messages"][0]["content"]
                assert "jazz-marker-77" not in later_adult_sys
                assert "The soup is tomato." in later_adult_sys
            finally:
                await conn.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ Point 2: ONLY if SPOKEN (F2, P1)

def test_spoken_question_field_required_and_must_match_ignoring_case_and_punctuation(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                # 1. Missing spoken_question -> nothing handed over.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup") == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]

                # 2. Mismatched spoken_question -> nothing handed over.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say(
                    "Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question="Did you mean Raymond Chandler?",
                ) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]

                # 3. "Want me to go on?" never matches.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say(
                    "Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question="Want me to go on?",
                ) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]

                # 4. Different case and punctuation matches.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say(
                    "Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question="did you mean, dashiell hammett",
                ) == "Playing Dashiell Hammett."
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_want_me_to_go_on_never_matches_even_if_reply_ends_with_it(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        user = messages[-1]["content"]
        if "tell me a story" in user.lower():
            return [("text", "Once upon a time. Want me to go on?")]
        if user.strip().lower().startswith("yes"):
            return [("text", "LEAKED" if "Want me to go on?" in messages[0]["content"] else "MISSING-QUESTION")]
        return [("text", "ok")]

    app, brain, model, _ = _house(tmp_path, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say("Tell me a story", account=ACCT_ADULT, turn_source="wake") == "Once upon a time. Want me to go on?"
                assert await c_unk.say(
                    "Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question="Want me to go on?",
                ) == "MISSING-QUESTION"
                assert "Want me to go on?" not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ Point 3: Models (F1, P1)

@pytest.mark.parametrize(("asker_acct", "asker_hint"), [
    (ACCT_CHILD, None),
    (ACCT_UNKNOWN, None),
    (ACCT_ADULT, "restricted"),
    (ACCT_NO_HOSTED, None),
])
def test_hosted_model_withholds_question_written_by_local_only_speaker_while_local_private_model_gets_it(
    tmp_path: Path, asker_acct: str, asker_hint: str | None,
) -> None:
    app, brain, local_model, hosted_model = _house(tmp_path, local_is_private=True, with_hosted=True)
    assert hosted_model is not None

    async def case() -> None:
        await brain.startup()
        try:
            c_ask, c_adult, c_nh = _Conn(app), _Conn(app), _Conn(app)
            await c_ask.open(identify=asker_acct)
            await c_adult.open(identify=ACCT_ADULT_B)
            await c_nh.open(identify=ACCT_NO_HOSTED)
            try:
                # Asker runs on local model -> adult with HOSTED_MODELS answers on hosted model: question is LEFT OUT.
                assert await c_ask.say(HAMMETT_ASK, account=asker_acct, hint=asker_hint, turn_source="wake") == HAMMETT_Q
                assert len(local_model.calls) == 1 and len(hosted_model.calls) == 0

                ans_hosted = await c_adult.say(
                    "Yes.", account=ACCT_ADULT_B, turn_source="followup", spoken_question=HAMMETT_Q,
                )
                assert ans_hosted == "MISSING-QUESTION"
                assert len(hosted_model.calls) == 1
                assert HAMMETT_Q not in hosted_model.calls[-1]["messages"][0]["content"]

                # Ask again -> answered by a speaker on the local private-capable model: local model GETS the question.
                if asker_acct != ACCT_NO_HOSTED:
                    assert await c_ask.say(HAMMETT_ASK, account=asker_acct, hint=asker_hint, turn_source="wake") == HAMMETT_Q
                    ans_local = await c_nh.say(
                        "Yes.", account=ACCT_NO_HOSTED, turn_source="followup", spoken_question=HAMMETT_Q,
                    )
                    assert ans_local == "Playing Dashiell Hammett."
                    assert f"You: {HAMMETT_Q}" in local_model.calls[-1]["messages"][0]["content"]
                else:
                    # ACCT_NO_HOSTED asked -> lowered adult answers on local private-capable model -> gets it.
                    assert await c_ask.say(HAMMETT_ASK, account=asker_acct, hint=asker_hint, turn_source="wake") == HAMMETT_Q
                    ans_local = await c_adult.say(
                        "Yes.", account=ACCT_ADULT_B, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q,
                    )
                    assert ans_local == "Playing Dashiell Hammett."
                    assert f"You: {HAMMETT_Q}" in local_model.calls[-1]["messages"][0]["content"]
            finally:
                await c_nh.close()
                await c_adult.close()
                await c_ask.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_hosted_model_gets_question_it_wrote_and_local_private_model_also_gets_it(tmp_path: Path) -> None:
    app, brain, local_model, hosted_model = _house(tmp_path, local_is_private=True, with_hosted=True)
    assert hosted_model is not None

    async def case() -> None:
        await brain.startup()
        try:
            c_a, c_b, c_child = _Conn(app), _Conn(app), _Conn(app)
            await c_a.open(identify=ACCT_ADULT)
            await c_b.open(identify=ACCT_ADULT_B)
            await c_child.open(identify=ACCT_CHILD)
            try:
                # Adult A asks on hosted -> Adult B answers on same hosted endpoint -> gets the question.
                assert await c_a.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert len(hosted_model.calls) == 1
                assert await c_b.say(
                    "Yes.", account=ACCT_ADULT_B, turn_source="followup", spoken_question=HAMMETT_Q,
                ) == "Playing Dashiell Hammett."
                assert len(hosted_model.calls) == 2
                assert f"You: {HAMMETT_Q}" in hosted_model.calls[-1]["messages"][0]["content"]

                # Adult A asks on hosted -> Child answers on local private-capable model -> gets the question.
                assert await c_a.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_child.say(
                    "Yes.", account=ACCT_CHILD, turn_source="followup", spoken_question=HAMMETT_Q,
                ) == "Playing Dashiell Hammett."
                assert len(local_model.calls) == 1
                assert f"You: {HAMMETT_Q}" in local_model.calls[-1]["messages"][0]["content"]
            finally:
                await c_child.close()
                await c_b.close()
                await c_a.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_non_private_local_model_gets_question_only_if_same_endpoint_wrote_it_or_hosted_ok(tmp_path: Path) -> None:
    app, brain, local_model, _ = _house(tmp_path, local_is_private=False, with_hosted=False)

    async def case() -> None:
        await brain.startup()
        try:
            c_child, c_adult = _Conn(app), _Conn(app)
            await c_child.open(identify=ACCT_CHILD)
            await c_adult.open(identify=ACCT_ADULT)
            try:
                assert await c_child.say(HAMMETT_ASK, account=ACCT_CHILD, turn_source="wake") == HAMMETT_Q
                # Same non-private endpoint wrote the question (seen_by matches) -> allowed on that same endpoint.
                assert await c_adult.say(
                    "Yes.", account=ACCT_ADULT, turn_source="followup", spoken_question=HAMMETT_Q,
                ) == "Playing Dashiell Hammett."
                assert f"You: {HAMMETT_Q}" in local_model.calls[-1]["messages"][0]["content"]
            finally:
                await c_adult.close()
                await c_child.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ Point 4: E1 memory condition removed; blockers remain

def test_ordinary_matching_memory_no_longer_blocks_open_question_and_marks_are_removed(tmp_path: Path) -> None:
    assert not hasattr(TurnMemoryView, "read_phase")
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            assert brain._memory_policy is not None
            brain._memory_policy.append(Event(
                session_id="old-sess", said_by="person_a", kind="remember", text="I like tea",
                visibility="household",
            ))
            brain._memory_policy.append(Event(
                session_id="old-sess", said_by="person_a", kind="utterance", text="I like tea and Hammett novels",
                visibility="household",
            ))
            brain._memory_policy.flush()

            c_adult = _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert "I like tea" in model.calls[-1]["messages"][0]["content"]
                reply = await c_adult.say(
                    "Yes.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q,
                )
                assert reply == "Playing Dashiell Hammett."
                ans_sys = model.calls[-1]["messages"][0]["content"]
                assert f"You: {HAMMETT_Q}" in ans_sys
                assert "I like tea" not in ans_sys
                assert HAMMETT_ASK not in ans_sys
            finally:
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


@pytest.mark.parametrize("case_kind", [
    "private_turn",
    "off_the_record",
    "private_context",
    "private_record_local",
    "non_private_llm_private_record",
    "core_private_reply",
    "guest_asker",
    "teen_asker",
    "child_own_memory_asker",
    "forget_confirm",
    "mcp_change_confirm",
    "mcp_answer",
    "active_game",
])
def test_private_guest_and_pending_confirmations_still_block_open_question(tmp_path: Path, case_kind: str) -> None:
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", "Did you mean your private note?")]
        user = messages[-1]["content"]
        if case_kind == "forget_confirm" and "hammett" in user.lower() and "forget" in tools:
            return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "Hammett"}}])]
        if case_kind == "core_private_reply" and "hammett" in user.lower() and "forget" in tools:
            return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "Hammett"}}])]
        if case_kind == "mcp_change_confirm" and "hammett" in user.lower() and "cal__calendar_add" in tools:
            return [("tool_calls", [{"id": "m1", "name": "cal__calendar_add", "args": {"title": "Hammett"}}])]
        if case_kind == "mcp_answer" and "hammett" in user.lower() and "cal__calendar_read" in tools:
            return [("tool_calls", [{"id": "m1", "name": "cal__calendar_read", "args": {}}])]
        if case_kind == "active_game" and "hammett" in user.lower() and "questions_game" in tools:
            return [("tool_calls", [{"id": "g1", "name": "questions_game", "args": {"action": "start", "solo": True}}])]
        if user.strip().lower() == "yes.":
            if "?" in messages[0]["content"]:
                return [("text", "LEAKED-QUESTION")]
            return [("text", "MISSING-QUESTION")]
        return [("text", HAMMETT_Q)]

    app, brain, model, _ = _house(
        tmp_path,
        local_is_private=case_kind != "non_private_llm_private_record",
        child_memory=case_kind == "child_own_memory_asker",
        script=script,
    )
    if case_kind == "mcp_answer":  # what an outside server said shapes the question, so the question is not repeated either
        hub = McpHub(McpConfig(servers=(McpServerConfig(name="cal", command=("stub",), outside=False, tools=(
            McpToolConfig(name="calendar_read", offered_as="cal__calendar_read", users=Users(Who.ADULTS), changes=False),),),)), tmp_path / "state")
        srv = hub._servers["cal"]
        srv._client = SimpleNamespace(call_tool=lambda *_a, **_k: McpAnswer("Did you mean your private note?", False))  # type: ignore[assignment]
        srv.problems = []
        srv.definitions = {"cal__calendar_read": Definition(description="Read events", schema={"type": "object", "properties": {}})}
    if case_kind == "mcp_change_confirm":
        mcp_cfg = McpConfig(servers=(McpServerConfig(
            name="cal", command=("stub",), outside=False,
            tools=(McpToolConfig(
                name="calendar_add", offered_as="cal__calendar_add",
                users=Users(Who.ADULTS), changes=True, ask_first=True,
            ),),
        ),))
        hub = McpHub(mcp_cfg, tmp_path / "state")
        srv = hub._servers["cal"]
        srv._client = object()  # type: ignore[assignment]
        srv.problems = []
        srv.definitions = {
            "cal__calendar_add": Definition(
                description="Add event",
                schema={"type": "object", "properties": {"title": {"type": "string"}}},
            )
        }
        brain._mcp = hub

    async def case() -> None:
        await brain.startup()
        if case_kind == "mcp_answer":  # after the start, which would try to connect it
            brain._mcp = hub
        try:
            if case_kind == "forget_confirm":
                brain._memory_policy.append(Event(
                    session_id="old-sess", said_by="person_a", kind="utterance", text="Talked about Hammett yesterday",
                    visibility="household",
                ))
                brain._memory_policy.flush()
            elif case_kind in ("private_record_local", "non_private_llm_private_record", "core_private_reply"):
                brain._memory_policy.append(Event(
                    session_id="old-sess", said_by="person_a", kind="remember", text="My clinic passcode is Hammett-9",
                    visibility="person",
                ))
                brain._memory_policy.flush()

            asker_acct = (
                ACCT_TEEN if case_kind == "teen_asker"
                else ACCT_CHILD if case_kind == "child_own_memory_asker"
                else ACCT_ADULT
            )
            c_ask = _Conn(app)
            c_unk = _Conn(app)
            await c_ask.open(identify=asker_acct)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                if case_kind == "private_context":
                    await c_ask.say("keep this private, my clinic code is 1234", account=asker_acct, hint="private", turn_source="wake")
                hint = (
                    "private" if case_kind == "private_turn"
                    else "off_the_record" if case_kind == "off_the_record"
                    else "guest" if case_kind == "guest_asker"
                    else None
                )
                reply_q = await c_ask.say(HAMMETT_ASK, account=asker_acct, hint=hint, turn_source="wake")
                assert reply_q.rstrip().endswith("?")
                spoken_q = brain_mod.last_question(reply_q) or HAMMETT_Q

                ans = await c_unk.say(
                    "Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=spoken_q,
                )
                assert ans == "MISSING-QUESTION"
                ans_sys = model.calls[-1]["messages"][0]["content"]
                assert HAMMETT_Q not in ans_sys and "private note" not in ans_sys and "Shall I forget" not in ans_sys
            finally:
                await c_unk.close()
                await c_ask.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ Point 5: Clearing rules (one test each)

@pytest.mark.parametrize("source", ["wake", "button"])
def test_clearing_rule_listen_start_wake_or_button(tmp_path: Path, source: str) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                # Positive control: followup/speech/speaking listen.start does NOT clear it.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                for keep_src in ("speaking", "followup", "speech"):
                    await c_adult.listen_start(keep_src)
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "Playing Dashiell Hammett."

                # Wake or button listen.start DOES clear it.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                await c_adult.listen_start(source)
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_listen_end(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                await c_adult.listen_end()
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_disconnect(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                await c_adult.close()
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_cancelled_turn(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        user = messages[-1]["content"]
        if "slow" in user.lower():
            started.set()
            release.wait(2.0)
            return [("text", "Slow reply.")]
        if "hammett" in user.lower():
            return [("text", HAMMETT_Q)]
        if user.strip().lower().startswith("yes"):
            return [("text", "Playing Dashiell Hammett." if HAMMETT_Q in messages[0]["content"] else "MISSING-QUESTION")]
        return [("text", f"Echo: {user}")]

    app, brain, model, _ = _house(tmp_path, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                # Start another turn and cancel it mid-flight.
                await c_adult.send({
                    "type": "turn.start", "turn_id": "t-slow", "input": "text", "text": "do something slow",
                    "speaker": {"account": ACCT_ADULT}, "turn_source": "followup", "spoken_question": HAMMETT_Q,
                })
                await asyncio.to_thread(started.wait, 2.0)
                await c_adult.send({"type": "turn.cancel", "turn_id": "t-slow"})
                while True:
                    ev = await c_adult.recv()
                    if ev.get("type") == "reply.done":
                        assert ev.get("reason") == "cancelled"
                        break
                release.set()
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                release.set()
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_forget_that(tmp_path: Path) -> None:
    def script(messages: list[dict[str, Any]], tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["role"] == "tool":
            return [("text", "Okay.")]
        user = messages[-1]["content"]
        if "hammett" in user.lower():
            return [("text", HAMMETT_Q)]
        if "forget that" in user.lower() and "forget" in tools:
            return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "Hammett"}}])]
        if user.strip().lower().startswith("yes"):
            if "Shall I forget" in messages[0]["content"]:
                return [("text", "LEAKED-FORGET-QUESTION")]
            return [("text", "Playing Dashiell Hammett." if HAMMETT_Q in messages[0]["content"] else "MISSING-QUESTION")]
        return [("text", f"Echo: {user}")]

    app, brain, model, _ = _house(tmp_path, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                forget_reply = await c_adult.say("Forget that", account=ACCT_ADULT, turn_source="followup")
                assert "Shall I forget" in forget_reply
                # Neither the earlier question nor the core's forget confirmation question is handed over.
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
                forget_q = brain_mod.last_question(forget_reply)
                assert forget_q is not None
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=forget_q) == "MISSING-QUESTION"
                assert "Shall I forget" not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_another_answer_in_between(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                # Two questions in a row: only the latest survives.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_adult.say(CHAPTER_ASK, account=ACCT_ADULT, turn_source="followup", spoken_question=HAMMETT_Q) == CHAPTER_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=CHAPTER_Q) == "MISSING-QUESTION"

                # Fresh two questions -> unknown immediately answers the latest.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_adult.say(CHAPTER_ASK, account=ACCT_ADULT, turn_source="followup", spoken_question=HAMMETT_Q) == CHAPTER_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=CHAPTER_Q) == "Starting chapter one."
                sys_prompt = model.calls[-1]["messages"][0]["content"]
                assert CHAPTER_Q in sys_prompt and HAMMETT_Q not in sys_prompt

                # Non-question answer in between clears the open question.
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                await c_adult.say("Hello there", account=ACCT_ADULT, turn_source="wake")
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_clearing_rule_60s_limit_just_under_passes_and_just_past_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr(brain_mod.time, "monotonic", lambda: now[0])
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_adult, c_unk = _Conn(app), _Conn(app)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                now[0] += brain_mod.OPEN_QUESTION_S - 1.0  # 59 s: just under 60 s
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "Playing Dashiell Hammett."

                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                now[0] += brain_mod.OPEN_QUESTION_S + 1.0  # 61 s: just past 60 s
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_another_microphone_or_room_and_non_followup_see_nothing(tmp_path: Path) -> None:
    app, brain, model, _ = _house(tmp_path)

    async def case() -> None:
        await brain.startup()
        try:
            c_kitchen, c_other_dev, c_other_room = _Conn(app), _Conn(app), _Conn(app)
            await c_kitchen.open(device_id="gw", room=ROOM_A, identify=ACCT_ADULT)
            await c_other_dev.open(device_id="gw2", room=ROOM_A, identify=ACCT_UNKNOWN)
            await c_other_room.open(device_id="gw", room=ROOM_B, identify=ACCT_UNKNOWN)
            try:
                assert await c_kitchen.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_other_dev.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
                assert await c_other_room.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
                assert await c_kitchen.say("Yes.", account=ACCT_ADULT, hint="restricted", turn_source="wake") == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c_other_room.close()
                await c_other_dev.close()
                await c_kitchen.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


def test_matrix_and_web_chat_send_no_spoken_question_and_non_gateway_has_no_handover(tmp_path: Path) -> None:
    from onmysayso_protocol import messages as proto_m

    # Matrix/text clients call CoreBrain without turn_source/spoken_question -> TurnStart omits both.
    plain_start = proto_m.TurnStart(turn_id="t1", input="text", text="Yes.")
    assert "spoken_question" not in proto_m.to_dict(plain_start)
    assert "turn_source" not in proto_m.to_dict(plain_start)

    # Non-gateway (web chat) device ignores spoken_question and never stores an open question.
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9", "token": "stub", "dry_run": True, "home_tool": False},
        "devices": [
            {"device_id": "web-a", "token_sha256": TOKEN_HASH, "user": "person_a", "ceiling": "adult", "gateway": False},
        ],
    }
    cfg = build_household_config(parse_config(raw, environ={}))
    model = _ScriptedModel()
    assert cfg.brain is not None
    cfg.brain._local_llm = model  # type: ignore[assignment]
    cfg.brain._hosted_llm = None
    app = create_app(cfg)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            c1, c2 = _Conn(app), _Conn(app)
            await c1.open(device_id="web-a", room=ROOM_A)
            await c2.open(device_id="web-a", room=ROOM_A)
            try:
                assert await c1.say(HAMMETT_ASK) == HAMMETT_Q
                assert await c2.say("Yes.", turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert HAMMETT_Q not in model.calls[-1]["messages"][0]["content"]
            finally:
                await c2.close()
                await c1.close()
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())


def test_lua_policy_can_narrow_or_disable_or_fail_closed_but_never_widen(tmp_path: Path) -> None:
    # 1. Lua disables open_question completely.
    app, brain, _, _ = _house(tmp_path / "off", lua_policy="function decide(f) return { allow = false } end")

    async def case_off() -> None:
        await brain.startup()
        try:
            c = _Conn(app)
            await c.open(identify=ACCT_ADULT)
            try:
                assert await c.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c.say("Yes.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
            finally:
                await c.close()
        finally:
            await brain.shutdown()

    asyncio.run(case_off())

    # 2. Lua narrows to same_account only.
    app2, brain2, _, _ = _house(
        tmp_path / "narrow",
        lua_policy='function decide(f) if not f.same_account then return { allow = false } end return delegate("builtin") end',
        lua_delegates=("builtin",),
    )

    async def case_narrow() -> None:
        await brain2.startup()
        try:
            c_adult, c_unk = _Conn(app2), _Conn(app2)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_adult.say("Yes.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q) == "Playing Dashiell Hammett."
            finally:
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain2.shutdown()

    asyncio.run(case_narrow())

    # 3. Lua returning { allow = true } CANNOT widen past missing spoken_question, private turn, listen_end, or another mic.
    app3, brain3, _, _ = _house(tmp_path / "widen", lua_policy="function decide(f) return { allow = true } end")

    async def case_cannot_widen() -> None:
        await brain3.startup()
        try:
            c_adult, c_unk, c_other = _Conn(app3), _Conn(app3), _Conn(app3)
            await c_adult.open(identify=ACCT_ADULT)
            await c_unk.open(identify=ACCT_UNKNOWN)
            await c_other.open(device_id="gw2", room=ROOM_A, identify=ACCT_UNKNOWN)
            try:
                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup") == "MISSING-QUESTION"
                assert await c_other.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
                await c_adult.listen_end()
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"

                assert await c_adult.say(HAMMETT_ASK, account=ACCT_ADULT, hint="private", turn_source="wake") == HAMMETT_Q
                assert await c_unk.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
            finally:
                await c_other.close()
                await c_unk.close()
                await c_adult.close()
        finally:
            await brain3.shutdown()

    asyncio.run(case_cannot_widen())

    # 4. Failing Lua script fails closed to allow=False.
    app4, brain4, _, _ = _house(tmp_path / "err", lua_policy='function decide(f) error("boom") end')

    async def case_err() -> None:
        await brain4.startup()
        try:
            c = _Conn(app4)
            await c.open(identify=ACCT_ADULT)
            try:
                assert await c.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                assert await c.say("Yes.", account=ACCT_ADULT, hint="restricted", turn_source="followup", spoken_question=HAMMETT_Q) == "MISSING-QUESTION"
            finally:
                await c.close()
        finally:
            await brain4.shutdown()

    asyncio.run(case_err())


@pytest.mark.parametrize(("playing", "sees"), [(True, False), (False, True)])
def test_a_television_that_says_yes_is_not_told_the_question(tmp_path: Path, playing: bool, sees: bool) -> None:
    def script(messages: list[dict[str, Any]], _tools: set[str]) -> list[tuple[str, Any]]:
        if messages[-1]["content"].strip().lower() == "yes.":
            return [("text", "It saw the question." if HAMMETT_Q in messages[0]["content"] else "It saw nothing.")]
        return [("text", HAMMETT_Q)]

    app, brain, _, _ = _house(tmp_path, script=script)

    async def case() -> None:
        await brain.startup()
        try:
            asker, other = _Conn(app), _Conn(app)
            await asker.open(identify=ACCT_ADULT)
            await other.open(identify=ACCT_UNKNOWN)
            try:
                assert await asker.say(HAMMETT_ASK, account=ACCT_ADULT, turn_source="wake") == HAMMETT_Q
                said = await other.say("Yes.", account=ACCT_UNKNOWN, turn_source="followup", spoken_question=HAMMETT_Q, playing=playing)
                assert said.endswith("It saw the question." if sees else "It saw nothing.")
            finally:
                await other.close()
                await asker.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())
