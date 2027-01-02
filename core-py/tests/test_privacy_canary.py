"""A made-up word is followed to every way out of the core: hosted models, the logs and records on disk, memory kept
elsewhere, and the network tools. Each way has a control where the word does arrive.

A hosted voice is a way out too: it is given the words of every reply piece the core did not mark as staying home.

Not covered here, and why: the speech servers are the devices' (they have heard a request before the core does), a
device's own recording is tested with the voice transport, and chat networks keep their own copy of a message."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_hosted_voice_marks import _WSSession, lines
from test_privacy_split import NEW, House
from test_skill_router import FakeLLM

from household.authority import offered_tools
from household.brain import OFF_RECORD_STILL_LEAVES, SPEECH_ALREADY_SENT
from household.policy import decide_turn
from household.request_log import RequestLog
from onmysayso_tools.tools import TOOLS

WORDS = st.text(alphabet="bcdfghjklmnpqrstvwxz", min_size=8, max_size=10).map(lambda s: "zq" + s)
SAID = {"ordinary": "", "just for me": "just for me, ", "off the record": "off the record, ", "kept": "keep this at home: "}
NETWORK = {tool.name for tool in TOOLS if tool.network}


@pytest.mark.parametrize("how", SAID)
@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(word=WORDS, later=WORDS)
def test_where_a_made_up_word_goes(how: str, word: str, later: str, caplog: pytest.LogCaptureFixture) -> None:
    assume(word != later)
    caplog.clear()
    with tempfile.TemporaryDirectory() as tmp, caplog.at_level(logging.DEBUG):
        house = House(Path(tmp), room=True, hosted_chat=True, decisions={"addressed": "on"})
        saved = Path(tmp) / "requests"
        house.brain._request_log = RequestLog(saved, keep_days=1)
        house.say(f"{SAID[how]}{word} is the word", f"and {later} too", "that was wrong")
        logged = "".join(p.read_text() for p in saved.glob("*.jsonl")) if saved.is_dir() else ""
        marked = "".join(p.read_text() for p in Path(house.cfg.brain._cfg.state_dir).rglob("marked-moments/*.json"))

    kept, off = how == "kept", how == "off the record"
    hosted_llm, hosted_decider = json.dumps(house.hosted_llm.requests), house.hosted_decider.sent()
    assert (word in hosted_llm) is not kept, "the hosted chat model"
    assert (word in hosted_decider) is not kept, "the hosted decision model"
    assert (later in hosted_llm + hosted_decider) is not kept, "what follows in the same conversation"
    assert (word in json.dumps(house.local.requests)) or not kept, "the model at home"
    assert any(word in text for text in house.rows) is not off, "memory"
    assert (word in logged) is not off, "the request log"
    assert (word in marked) is (how == "ordinary"), "what was marked as wrong"
    assert word not in caplog.text or how == "ordinary", "the program's own log"
    offered = {name for request in house.local.requests for name in request["tools"]}
    if kept:
        assert house.hosted_llm.requests == [] and not offered & NETWORK


@pytest.mark.parametrize("after_kept_home", [False, True])
def test_no_network_tool_after_a_kept_turn(after_kept_home: bool) -> None:
    from dataclasses import replace

    turn = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    names = {tool.name for tool in offered_tools(decision=replace(turn, after_kept_home=after_kept_home))}
    assert bool(names & NETWORK) is not after_kept_home


@pytest.mark.parametrize("keep", [False, True])
def test_a_memory_kept_by_a_company_gets_nothing_of_a_conversation_kept_at_home(tmp_path: Path, keep: bool) -> None:
    house = House(tmp_path, room=True, decisions={"addressed": "off"})
    backend = house.brain._log_memory
    backend.capabilities = lambda: {"remote": True}  # as a hosted memory service says of itself
    first = f"{SAID['kept'] if keep else ''}zqmarigold is the word"
    house.say(first, "and zqcowslip too")
    assert any("zqcowslip" in text for text in house.rows) is not keep


@pytest.mark.parametrize(("host", "away"), [(None, False), ("192.168.5.5", False), ("speech.example.com", True)])
def test_whether_speech_left_the_house(tmp_path: Path, host: str | None, away: bool) -> None:
    house = House(tmp_path)

    class Conn:
        stt_host = host

    assert house.brain._speech_left_house("hh-alice", Conn()) is away


@pytest.mark.parametrize("away", [False, True])
@pytest.mark.parametrize("how", ["kept", "off the record"])
def test_what_could_not_be_held_back_is_said_once(tmp_path: Path, how: str, away: bool) -> None:
    house = House(tmp_path, hosted_chat=how == "off the record", decisions={"addressed": "off"})
    house.brain._speech_left_house = lambda device_id, conn: away
    replies = house.say(f"{SAID[how]}hello there", f"{SAID[how]}hello again", NEW, f"{SAID[how]}once more")
    notice = SPEECH_ALREADY_SENT if how == "kept" else OFF_RECORD_STILL_LEAVES
    first_expected = away or how == "off the record"
    assert [notice in reply for reply in replies] == [first_expected, False, first_expected]


class _RepeatsAll(FakeLLM):
    """A model whose reply is everything it was given, so that whatever it read is also what would be said aloud."""

    def chat(self, messages: list[dict[str, object]], tools: list[dict[str, object]], **_: object) -> object:
        yield "text", " ".join(str(message.get("content") or "") for message in messages if message["role"] != "system")


@pytest.mark.parametrize("how,hint", [*((how, None) for how in SAID), ("ordinary", "private"), ("ordinary", "off_the_record")])
def test_what_a_hosted_voice_is_given_of_a_made_up_word(tmp_path: Path, how: str, hint: str | None) -> None:
    word, later = "zqmarigold", "zqcowslip"
    house = House(tmp_path, hosted_chat=True, decisions={"addressed": "off"})
    house.brain._local_llm, house.brain._hosted_llm = _RepeatsAll(), _RepeatsAll()
    said: list[list[tuple[str, bool]]] = []

    async def main() -> None:
        await house.brain.startup()
        try:
            async with _WSSession(house.app) as s:
                await s.hello("hh-alice", "alice-secret-token")
                said.append(await lines(s, f"{SAID[how]}{word} is the word", hint))
                said.append(await lines(s, f"and {later} too"))
        finally:
            await house.brain.shutdown()

    asyncio.run(main())
    everything = "".join(piece for turn in said for piece, _ in turn)
    assert word in everything and later in everything, "positive control: both words are said by some voice"
    hosted = ["".join(piece for piece, marked in turn if not marked) for turn in said]
    # "Just for me" and "off the record" keep nothing from a company; a kept turn, or a device set so, does.
    home = how == "kept" or hint is not None
    assert (word in hosted[0]) is not home, "the hosted voice"
    if how == "kept":  # and all that follows it in the same conversation
        assert word not in hosted[1] and later not in hosted[1], "the hosted voice, afterwards"
