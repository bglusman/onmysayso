"""Skills that answer in code, in a call where others hear the reply: the shared-audience rule holds for them, too."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from evals.lists.fake_ha import FakeTodoHa

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.forget import ForgetRequest
from household.memory_view import ConnectionHistory, HistoryTurn, memory_for_turn
from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess
from test_gateway_ws import _text_of, _WSSession
from test_lists_form_ws import _ListsDecisionClient, _make_app

ADULT = "@adult_one:example.org"  # given the right to hear their private notes; unlike a teen, their words are for the household
NOTE = "the surprise is a paper kite"


class _Picks(_ListsDecisionClient):
    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        if "percent" not in json.loads(state).get("utterance", ""):
            return super().choose(model, state, instructions, options)
        return {k: (0.97 if k == "calculator" else 0.03 / (len(options) - 1)) for k in options}, None, 5.0


async def _heard(s: _WSSession, account: str) -> None:
    await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.95})
    await s.recv()


@pytest.mark.parametrize(("said", "reply_has", "note"), [
    ("what is 18 percent of 64", "11.52", "my savings percent is 18 of 64"),
    ("add paper kite to the shopping list", "paper kite", NOTE),
])
def test_a_code_answer_about_a_private_matter_is_kept_for_the_speaker_in_a_call(
        tmp_path: Path, said: str, reply_has: str, note: str) -> None:
    app, cfg, llm, _ha, _ = _make_app(tmp_path, fake_ha=FakeTodoHa({"todo.shopping_list": ("Shopping List", [])}),
                                      routes=["lists", "calculator"], decision_client=_Picks(), local_decision_client=_Picks(),
                                      adult_one_caps="all")
    replies: list[str] = []
    stored: list[Event] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            cfg.brain._log_memory.append(Event(session_id="earlier", said_by="Adult One", kind="remember", text=note, visibility="person"))
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await _heard(s, ADULT)
                await s.send({"type": "turn.start", "turn_id": "g-1", "input": "text", "text": said,
                              "speaker": {"account": ADULT, "others_listening": True}})
                replies.append(_text_of(await s.until("reply.done")))
            cfg.brain._memory_policy.flush()
            stored.extend(e for e in cfg.brain._log_memory.search(said, Viewer("Adult One", local=True), scope="person", limit=20)
                          if e.session_id != "earlier")
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert reply_has in replies[0] and note not in replies[0]
    assert llm.requests == []
    assert stored and {e.visibility for e in stored} == {"person"}


def test_a_private_list_is_not_read_to_a_call(tmp_path: Path) -> None:
    ha = FakeTodoHa({"todo.private_notes": ("Private Notes", [("secret plan", "needs_action")])})
    app, cfg, _llm, ha, _ = _make_app(tmp_path, fake_ha=ha, list_settings={"private": ["Private Notes"]},
                                      decision_client=_Picks())
    replies: list[str] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("room-gw", "gw-secret-token", room="kitchen")
                await _heard(s, ADULT)
                await s.send({"type": "turn.start", "turn_id": "g-1", "input": "text", "text": "read the private notes list",
                              "speaker": {"account": ADULT, "others_listening": True}})
                replies.append(_text_of(await s.until("reply.done")))
        finally:
            await cfg.brain.shutdown()

    asyncio.run(case())
    assert "private list" in replies[0] and "secret plan" not in replies[0]
    assert not any(c["op"] == "todo_get_items" for c in ha.calls)


@pytest.mark.parametrize("unsure", [False, True])
def test_an_assumed_voice_in_a_call_reads_nothing_private_and_gets_the_call_answer(tmp_path: Path, unsure: bool) -> None:
    """Both rules at once: others hear the reply, and it may not be this person's voice."""
    log = LogMemory(tmp_path / "memory.sqlite")
    log.append(Event(session_id="earlier", said_by="Robin", kind="remember", text=NOTE, visibility="person"))
    access = TurnAccess(profile="teen", caps=PROFILES["teen"] & ~Cap.READ_PRIVATE_MEMORY, device_profile=DeviceProfile.SHARED,
                        basis="gateway_attestation", person="Robin", reason="others_listening_to_reader")
    history = ConnectionHistory()
    endpoint = ("url", "model", "name")
    history.add(HistoryTurn("my surprise", NOTE, "Robin", "person", False, False, seen_by=endpoint))
    view = memory_for_turn(MemoryPolicy(log), history, unsure_whose=unsure, session_id="s", access=access,
                           no_store=False, guest=False)
    view.prompt_endpoint = endpoint
    me = Viewer("Robin", local=True)
    assert view.search("kite", me) == []
    assert view.recent(me) == []
    forgetting = ForgetRequest(find_extra=lambda _who, _what: [NOTE])
    said = forgetting.run({"what": "kite"}, ToolContext(assistant=None, memory=view, user="Robin", session="s", private=True))
    assert NOTE not in str(said) and forgetting.asked is None
    assert "others here may hear" in said.said
