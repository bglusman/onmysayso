"""A child may be given a memory: what they said themselves, for them alone. By default a child has none."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_rig as rig
from household.authority import Cap
from household.config import parse_config
from household.gateway import SlotState, SlotView
from household.policy import decide_turn
from onmysayso_memory.memory import Event

KID = {rig.ALICE: {"person": "Kid", "ceiling": "child"}}
OWN = {"people": {"Kid": {"memory": True}}}
FACT, LIKES = "The present is hidden under the oak tree.", "I like purple dinosaurs best."


def say(tmp_path: Path, text: str, search: str | None = None, hint: str | None = None, *, scope: str = "household", remember: str | None = None, **extra: Any) -> tuple[str, list[str]]:
    """One call to the real core, whose model first looks for ``search`` in all of the memory. Returns what it was given, and the tools."""
    given, tools = "", []

    def model(body: Any) -> rig.Step:
        nonlocal given
        tools.extend(t["function"]["name"] for t in body.get("tools") or [])
        if body["messages"][-1]["role"] == "tool":
            given = body["messages"][-1]["content"]
        elif search is not None:
            return [("call", "memory_search", {"query": search, "scope": scope})]
        elif remember is not None:
            return [("call", "remember", {"fact": remember})]
        return [("text", "I see.")]

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, **extra) as (call, _, _):
            await call.say(text, hint, voice=True)

    asyncio.run(go())
    return given, tools


def test_a_child_finds_what_they_said_and_nothing_that_others_said(tmp_path: Path) -> None:
    say(tmp_path, FACT)
    say(tmp_path, LIKES, accounts=KID, **OWN)
    assert "dinosaurs" in say(tmp_path, "What do I like?", "dinosaurs", accounts=KID, **OWN)[0]
    assert "oak tree" not in say(tmp_path, "What did you hear?", "present hidden oak tree", accounts=KID, **OWN)[0]
    assert "purple" not in say(tmp_path, "What does the kid like?", "dinosaurs")[0]
    assert "oak tree" in say(tmp_path, "What did I say?", "present hidden oak tree")[0]


@pytest.mark.parametrize("who, settings", [({"person": "Tess", "ceiling": "teen"}, {}), (KID[rig.ALICE], OWN)], ids=["teen", "child"])
@pytest.mark.parametrize("how, alike, read", [("voice", None, True), ("session", True, True), ("session", None, False), ("name", None, False),
                                              ("short_reply", None, False)])
def test_an_assumed_voice_does_not_get_private_notes_read_back(tmp_path: Path, who: dict[str, Any], settings: dict[str, Any], how: str,
                                                                alike: bool | None, read: bool) -> None:
    """A name or a short reply may be anybody: the account is right, the voice is not known."""
    seen: list[str] = []

    def model(body: Any) -> rig.Step:
        seen.append(json.dumps(body))
        return [("text", "I see.")] if body["messages"][-1]["role"] == "tool" else [("call", "memory_search", {"query": "marmalade", "scope": "person"})]

    async def call(text: str, hint: str | None = None, **voice: Any) -> None:
        async with rig.voice_call(tmp_path, model, accounts={rig.ALICE: who}, **settings) as (c, _, _):
            await c.say(text, hint, voice=True, **voice)

    asyncio.run(call("My diary word is marmalade toast.", "private", how="voice"))
    seen.clear()
    asyncio.run(call("What did I tell you?", how=how, alike=alike))
    assert seen and ("marmalade toast" in " ".join(seen)) is read


@pytest.mark.parametrize("who, settings", [({"person": "Tess", "ceiling": "teen"}, {}), (KID[rig.ALICE], OWN),
                                           ({"person": "Alice", "ceiling": "adult", "caps": "all"}, {})], ids=["teen", "child", "adult"])
@pytest.mark.parametrize("how, alike, read", [("voice", None, True), ("session", True, True), ("session", None, False), ("name", None, False),
                                              ("short_reply", None, False)])
def test_an_assumed_voice_does_not_get_a_note_back_from_the_same_conversation(tmp_path: Path, who: dict[str, Any], settings: dict[str, Any],
                                                                               how: str, alike: bool | None, read: bool) -> None:
    """The turn before was in a known voice, and its reply repeated the note."""
    seen: list[str] = []

    def model(body: Any) -> rig.Step:
        seen.append(json.dumps(body))
        if body["messages"][-1]["role"] == "tool":
            return [("text", "You told me: marmalade toast.")]
        if "my diary word" in body["messages"][-1]["content"]:
            return [("call", "memory_search", {"query": "marmalade", "scope": "person"})]
        return [("text", "I see.")]

    def seed(brain: Any) -> None:
        brain._memory_policy.append(Event(session_id="old", said_by=who["person"], kind="remember", text="The diary word is marmalade toast.",
                                          visibility="person"))
        brain._memory_policy.flush()

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, accounts={rig.ALICE: who}, before=seed, **settings) as (c, _, _):
            assert "marmalade toast" in await c.say("What is my diary word?", voice=True, how="voice")
            seen.clear()
            await c.say("Say that again.", voice=True, how=how, alike=alike)

    asyncio.run(go())
    assert seen and ("marmalade toast" in " ".join(seen)) is read


@pytest.mark.parametrize("who, settings", [({"person": "Tess", "ceiling": "teen"}, {}), (KID[rig.ALICE], OWN)], ids=["teen", "child"])
@pytest.mark.parametrize("how, read", [("voice", True), ("name", False), ("short_reply", False)])
def test_a_forget_in_an_assumed_voice_does_not_read_out_what_was_just_said(tmp_path: Path, who: dict[str, Any], settings: dict[str, Any], how: str,
                                                                             read: bool) -> None:
    """The copies kept for "that was wrong" hold it too."""
    def model(body: Any) -> rig.Step:
        last = body["messages"][-1]
        return [("call", "forget", {"what": "marmalade"})] if last["role"] == "user" and "Forget" in last["content"] else [("text", "Okay.")]

    async def go() -> str:
        async with rig.voice_call(tmp_path, model, accounts={rig.ALICE: who}, **settings) as (c, _, _):
            await c.say("My diary word is marmalade toast.", voice=True, how="voice")
            return await c.say("Forget what I said about marmalade.", voice=True, how=how)

    assert ("marmalade toast" in asyncio.run(go())) is read


@pytest.mark.parametrize("noted", [True, False])
def test_an_assumed_voice_is_told_why_nothing_private_is_forgotten(tmp_path: Path, noted: bool) -> None:
    """The same words whether or not there is such a note."""
    def model(body: Any) -> rig.Step:
        return [("text", "Okay.")] if body["messages"][-1]["role"] == "tool" else [("call", "forget", {"what": "marmalade"})]

    def seed(brain: Any) -> None:
        if noted:
            brain._memory_policy.append(Event(session_id="old", said_by="Tess", kind="remember", text="marmalade toast", visibility="person"))
            brain._memory_policy.flush()

    async def go() -> tuple[str, str]:
        async with rig.voice_call(tmp_path, model, accounts={rig.ALICE: {"person": "Tess", "ceiling": "teen"}}, before=seed) as (c, _, _):
            return (await c.say("Forget what I said about marmalade.", voice=True, how="name"),
                    await c.say("Forget what I said about marmalade.", voice=True, how="voice"))

    assumed, known = asyncio.run(go())
    assert "I couldn't tell whose voice that was" in assumed and "toast" not in assumed
    assert ("marmalade toast. Shall I forget it?" in known) is noted and "whose voice" not in known


@pytest.mark.parametrize("scope", ["household", "session", "person", "everything"])
def test_no_scope_shows_a_child_what_others_said(tmp_path: Path, scope: str) -> None:
    say(tmp_path, FACT)
    assert "oak tree" not in say(tmp_path, "What did you hear?", "present hidden oak tree", scope=scope, accounts=KID, **OWN)[0]


def test_what_a_child_asks_to_remember_is_for_them_alone(tmp_path: Path) -> None:
    assert "just for you" in say(tmp_path, "Remember my secret.", remember="The secret word is marmalade.", accounts=KID, **OWN)[0]
    assert "marmalade" in say(tmp_path, "What is my secret?", "marmalade", accounts=KID, **OWN)[0]
    assert "marmalade" not in say(tmp_path, "What is the secret?", "marmalade")[0]


def test_a_child_has_no_memory_unless_given_one(tmp_path: Path) -> None:
    debug = {"debug": {"save_requests": True}}
    _, tools = say(tmp_path, LIKES, accounts=KID, **debug)
    assert "memory_search" not in tools and not list((tmp_path / "state" / "request-log").glob("*.jsonl"))
    _, tools = say(tmp_path, LIKES, accounts=KID, **debug, **OWN)
    assert "memory_search" in tools
    [file] = (tmp_path / "state" / "request-log").glob("*.jsonl")
    assert [json.loads(line)["heard"] for line in file.read_text().splitlines()] == [LIKES]


@pytest.mark.parametrize("settings", [{"style": "Use simple words."}, {"ask_first": True}, {"memory": False}])
def test_other_settings_for_a_child_give_no_memory(tmp_path: Path, settings: dict[str, Any]) -> None:
    _, tools = say(tmp_path, LIKES, accounts=KID, people={"Kid": settings})
    assert tools and not {"memory_search", "remember", "forget"} & set(tools)


@pytest.mark.parametrize("hint", ["off_the_record", "restricted", "teen"])
def test_nothing_is_kept_off_the_record_or_from_a_doubtful_voice(tmp_path: Path, hint: str) -> None:
    say(tmp_path, LIKES, hint=hint, accounts=KID, **OWN)
    assert "purple" not in say(tmp_path, "What do I like?", "dinosaurs", accounts=KID, **OWN)[0]


@pytest.mark.parametrize("ceiling, limit", [("adult", None), ("adult", "restricted"), ("teen", None), ("unknown", None), ("household", None)])
def test_it_is_for_children_only(ceiling: str, limit: str | None) -> None:
    slot = SlotView(account="a", state=SlotState.IDENTIFIED, person="Kid", ceiling=ceiling, caps=~Cap.NONE)
    decision = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot, limit=limit)
    assert decision.with_own_memory() is decision


def test_a_child_gets_nothing_but_the_memory() -> None:
    slot = SlotView(account="a", state=SlotState.IDENTIFIED, person="Kid", ceiling="child", caps=~Cap.NONE)
    before = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
    after = before.with_own_memory()
    assert after.access.caps == before.access.caps | Cap.MEMORY_READ | Cap.MEMORY_WRITE and after.child


def test_the_setting_is_yes_or_no(tmp_path: Path) -> None:
    raw = {"version": 1, "state_dir": str(tmp_path), "devices": [{"device_id": "d", "token_sha256": "0" * 64, "user": "Kid", "ceiling": "child"}],
           "llm": {"url": "http://127.0.0.1:1/v1", "model": "m"}, "ha": {"url": "http://127.0.0.1:2", "token": "t"}}
    assert parse_config({**raw, **OWN}).people["Kid"].memory
    with pytest.raises(ValueError, match="memory must be boolean"):
        parse_config({**raw, "people": {"Kid": {"memory": "yes"}}})


class Room(rig.Call):
    """The child's own room device."""

    async def open(self) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self._app({"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws",
                                                   "subprotocols": [], "client": ("127.0.0.1", 55000)}, self._in.get, self._out.put))
        assert (await self._recv())["type"] == "websocket.accept"
        await self._send({"type": "hello", "protocol": 1, "device_id": "puck", "token": "puck-tok", "client_kind": "satellite",
                          "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}})
        assert (await self._recv())["type"] == "hello.ok"

    async def ask(self, text: str) -> None:
        self._n += 1
        await self._send({"type": "turn.start", "turn_id": f"t{self._n}", "input": "text", "text": text})
        while (await self._recv()).get("type") != "reply.done":
            pass


@pytest.mark.parametrize("listed_under, memory", [("kid", True), ("alice", False)])
def test_a_device_the_people_file_gives_to_somebody_else_gives_no_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listed_under: str,
                                                                         memory: bool) -> None:
    devices = {"kid": "", "alice": ""} | {listed_under: 'devices = ["puck"]'}
    (tmp_path / "people.toml").write_text(f'[people.alice]\n{devices["alice"]}\n[people.kid]\nprofile = "child"\n{devices["kid"]}\n')
    (tmp_path / "zones.toml").write_text('default_zone = "home"\n[zones.home]\nengine = "log"\nreaders = ["kid", "alice"]\nallow_person_private = true\n'
                                         f'[zones.home.location]\nkind = "local"\npath = "{tmp_path / "home.sqlite"}"\n')
    given: list[str] = []
    tools: set[str] = set()

    def model(body: Any) -> rig.Step:
        tools.update(t["function"]["name"] for t in body.get("tools") or [])
        last = body["messages"][-1]
        if last["role"] == "tool":
            given.append(last["content"])
        elif "memory_search" in tools and last["content"].endswith("?"):
            return [("call", "memory_search", {"query": "present dinosaurs", "scope": "household"})]
        return [("text", "I see.")]

    def seed(brain: Any) -> None:
        brain._zone_policies["home"].append(Event(session_id="old", said_by="alice", kind="remember", text=FACT, visibility="person"))

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, before=seed, **OWN, memory={"zones_path": str(tmp_path / "zones.toml"), "people_path": str(tmp_path / "people.toml")},
                                  devices=[{"device_id": "puck", "token_sha256": hashlib.sha256(b"puck-tok").hexdigest(), "user": "Kid", "ceiling": "child"}]) as (call, _, _):
            await call.ask(LIKES)  # type: ignore[attr-defined]
            await call.ask("What do I like?")  # type: ignore[attr-defined]

    monkeypatch.setattr(rig, "Call", Room)
    asyncio.run(go())
    assert ("memory_search" in tools) is memory
    assert ("dinosaurs" in "".join(given)) is memory and "oak tree" not in "".join(given)
