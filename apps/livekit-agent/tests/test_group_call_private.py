"""What a group call says aloud when a caller asks for something private to them: fake callers in a fake LiveKit room,
the real transport, voice core and ``core-py``. Alone with the assistant the caller is told; with anybody else there
(even one who never opened a microphone) the call is treated as a shared speaker."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from core_fixture import GW_DEVICE_ID, GW_TOKEN, CoreProcess, FakeLLM, sha256_hex, utterance_pcm, wait_until
from lkhelpers import FakeRoom, FakeSource, FakeStream, audio, participant
from onmysayso_client.core_brain import CoreBrain
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role
from onmysayso_voice.transport import VoiceCore
from onmysayso_voice.transport.fake import StubSynthesizer, StubTranscriber

from livekit_agent.config import CoreConfig
from livekit_agent.lk_transport import LiveKitTransport, directory_resolver

ALICE, BOB, TEEN = "@alice:example.org", "@bob:example.org", "@robin:example.org"
TEEN_2, STRANGER = "@kim:example.org", "@visitor:example.net"
SECRET = "the clinic visit is on Friday"
SHARED = "the spare key hangs by the door"
DIRECTORY = ParticipantDirectory({ALICE: ("alice", Role.ADULT), BOB: ("bob", Role.ADULT), TEEN: ("robin", Role.TEEN),
                                  TEEN_2: ("kim", Role.TEEN)})


def _remembered(core: CoreProcess, person: str, text: str, visibility: str, kind: str = "remember") -> None:
    with sqlite3.connect(core.tmp_path / "core_state" / "memory.sqlite") as db:
        db.execute("INSERT INTO events (ts, session_id, turn_id, said_by, kind, text, raw_transcript, visibility, refs, meta) "
                   "VALUES (?, 'earlier', 't', ?, ?, ?, '', ?, '[]', '{}')", (time.time(), person, kind, text, visibility))


@pytest.fixture
def core(tmp_path: Path):
    """Alice was given the right to hear her private notes; a teen may always hear their own."""
    proc = CoreProcess(tmp_path, devices=[{
        "device_id": GW_DEVICE_ID, "token_sha256": sha256_hex(GW_TOKEN), "user": None, "ceiling": "unknown", "gateway": True,
        "attested_accounts": {ALICE: {"person": "Alice", "ceiling": "adult", "caps": "all"},
                              BOB: {"person": "Bob", "ceiling": "adult"}, TEEN: {"person": "Robin", "ceiling": "teen"},
                              TEEN_2: {"person": "Kim", "ceiling": "teen"}}}])
    proc.llm.calls.append(("forget about the clinic", "forget", {"what": "clinic"}))
    proc.start()
    for person in ("Alice", "Robin"):
        _remembered(proc, person, SECRET, "person")
        _remembered(proc, person, SHARED, "household")
    try:
        yield proc
    finally:
        proc.stop()


class Call:
    def __init__(self, room: FakeRoom, streams: dict[str, FakeStream], stt: StubTranscriber, tts: StubSynthesizer) -> None:
        self.room, self._streams, self._stt, self._tts = room, streams, stt, tts

    def joins(self, who: str, *, microphone: bool = True) -> None:
        p = participant(who)
        self.room.remote_participants[who] = p
        if microphone:
            track, pub = audio()
            track.who = who
            self.room.emit("track_subscribed", track, pub, p)

    def leaves(self, who: str) -> None:
        self.room.emit("participant_disconnected", self.room.remote_participants.pop(who))

    async def says(self, who: str, words: str) -> str:
        """What the whole call hears in answer."""
        await wait_until(lambda: who in self._streams)
        before = len(self._tts.said)
        self._stt.texts.append(words)
        pcm = utterance_pcm()
        for i in range(0, len(pcm), 640):
            self._streams[who].feed(pcm[i:i + 640])
        await wait_until(lambda: len(self._tts.said) > before)
        await asyncio.sleep(0.2)
        return " ".join(self._tts.said[before:])


@asynccontextmanager
async def group_call(core: CoreProcess) -> AsyncIterator[Call]:
    room, streams = FakeRoom(), {}

    def stream(track: Any, **kw: Any) -> FakeStream:
        streams[track.who] = FakeStream(track, **kw)
        return streams[track.who]

    stt, tts = StubTranscriber(), StubSynthesizer()
    brain = CoreBrain(CoreConfig(url=core.ws_url, device_id=GW_DEVICE_ID, token_env="CORE_GW_TOKEN", connect_timeout_s=5.0,
                                 turn_timeout_s=10.0, reidentify_min_score=0.6, voice_check="off"),
                      GW_TOKEN, room="!family:example.org", satellite_kind="matrix_call")
    voice = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, guard_s=0.0, keep_history=False)
    transport = LiveKitTransport(room, directory_resolver(DIRECTORY), agent_identity="onmysayso-agent", audio_stream=stream,
                                 audio_source=FakeSource, make_track=lambda n, s: ("track", n, s))
    task = asyncio.create_task(voice.run(transport))
    try:
        await wait_until(lambda: bool(room.handlers.get("track_subscribed")))
        yield Call(room, streams, stt, tts)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("asker", [ALICE, TEEN])
async def test_a_private_memory_is_told_to_one_caller_alone_and_not_to_a_group(core: CoreProcess, asker: str) -> None:
    async with group_call(core) as call:
        call.joins(asker)
        assert SECRET in await call.says(asker, "search memory for clinic")
        call.joins(BOB, microphone=False)  # he only listens
        assert SECRET not in await call.says(asker, "search memory for clinic Friday")
        assert SHARED in await call.says(asker, "search memory for spare key")  # what the household may hear is still told
        call.leaves(BOB)
        assert SECRET in await call.says(asker, "search memory for clinic")


@pytest.mark.parametrize("asker", [ALICE, TEEN])
async def test_forget_does_not_read_a_private_memory_out_to_a_group(core: CoreProcess, asker: str) -> None:
    async with group_call(core) as call:
        call.joins(asker)
        call.joins(STRANGER, microphone=False)
        assert SECRET not in await call.says(asker, "forget about the clinic")
        call.leaves(STRANGER)
        assert f"I have this: {SECRET}. Shall I forget it?" in await call.says(asker, "forget about the clinic")


@pytest.mark.parametrize("asker", [ALICE, TEEN])
async def test_what_was_said_alone_is_not_repeated_once_somebody_joins(core: CoreProcess, asker: str) -> None:
    """Neither the model's prompt nor the recent turns that ``forget`` reads out hold it any more."""
    async with group_call(core) as call:
        call.joins(asker)
        assert SECRET in await call.says(asker, "search memory for clinic")
        call.joins(BOB)
        core.llm.clear()
        await call.says(asker, "what did you just say")
        assert core.llm.requests and SECRET not in json.dumps(core.llm.requests)
        assert SECRET not in await call.says(asker, "forget about the clinic")


async def test_what_was_said_aloud_to_this_company_stays_in_the_conversation_and_no_other(core: CoreProcess) -> None:
    """A teen's words are kept for them alone, but those who heard them are no reason to forget them."""
    async with group_call(core) as call:
        call.joins(TEEN)
        call.joins(BOB, microphone=False)
        await call.says(TEEN, "my favourite fruit is mango")
        core.llm.clear()
        await call.says(TEEN, "what did I just tell you")
        assert "mango" in json.dumps(core.llm.requests)
        call.joins(TEEN_2, microphone=False)  # Kim did not hear it
        core.llm.clear()
        await call.says(TEEN, "what did I tell you before")
        assert core.llm.requests and "mango" not in json.dumps(core.llm.requests)


async def test_an_answer_is_not_read_out_to_somebody_who_joined_while_it_was_worked_on(
        core: CoreProcess, monkeypatch: pytest.MonkeyPatch) -> None:
    real = CoreBrain.reply
    async with group_call(core) as call:
        async def joins_meanwhile(brain: CoreBrain, *args: Any, **kwargs: Any) -> str:
            answer = await real(brain, *args, **kwargs)
            call.joins(STRANGER, microphone=False)
            return answer

        monkeypatch.setattr(CoreBrain, "reply", joins_meanwhile)
        call.joins(ALICE)
        said = await call.says(ALICE, "search memory for clinic")
        assert SECRET not in said and "my answer is waiting" in said


async def test_a_yes_after_somebody_joined_keeps_the_private_memory_and_says_so(core: CoreProcess) -> None:
    async with group_call(core) as call:
        call.joins(ALICE)
        assert "Shall I forget it?" in await call.says(ALICE, "forget about the clinic")
        call.joins(BOB)
        assert await call.says(ALICE, "yes") == "Others are listening now, so I kept it. Ask me again when we are alone."
        call.leaves(BOB)
        assert SECRET in await call.says(ALICE, "search memory for clinic")


async def test_forget_does_not_read_out_an_answer_given_while_alone(core: CoreProcess) -> None:
    """The recent turns kept for "that was wrong" hold a teen's own answers, and ``forget`` looks through them, too."""
    diary = "the surprise is a paper kite"
    _remembered(core, "Kim", diary, "person", kind="utterance")
    core.llm.calls += [("what was i planning", "memory_search", {"query": "surprise", "scope": "person"}),
                       ("forget about the kite", "forget", {"what": "kite"})]
    async with group_call(core) as call:
        call.joins(TEEN_2)
        assert diary in await call.says(TEEN_2, "what was I planning")
        call.joins(BOB)
        assert diary not in await call.says(TEEN_2, "forget about the kite")


async def _stored(core: CoreProcess, words: str) -> set[str]:
    """For whom a sentence and the answer that repeats it are kept."""
    def rows() -> set[str]:
        with sqlite3.connect(core.tmp_path / "core_state" / "memory.sqlite") as db:
            return {v for v, in db.execute("SELECT visibility FROM events WHERE session_id != 'earlier' AND text LIKE ?", (f"%{words}%",))}

    await wait_until(lambda: bool(rows()))
    return rows()


@pytest.mark.parametrize("asker", [ALICE, TEEN])
async def test_words_about_a_private_matter_stay_private_in_a_group_call(core: CoreProcess, asker: str) -> None:
    """The private record is not read out or shown to the model, but it still tells that these words are about it."""
    moved = "the clinic moved my visit to Tuesday"
    core.llm.calls.append(("what moved", "memory_search", {"query": "Tuesday", "scope": "household"}))
    async with group_call(core) as call:
        call.joins(asker)
        call.joins(BOB, microphone=False)
        assert SECRET not in await call.says(asker, moved)
        assert core.llm.requests and SECRET not in json.dumps(core.llm.requests)
        assert "web_search" not in core.llm.requests[-1]["tools"]  # nor do they leave the house
        assert await _stored(core, moved) == {"person"}
    async with group_call(core) as call:
        call.joins(BOB)
        assert "Tuesday" not in await call.says(BOB, "what moved")


async def test_other_words_in_a_group_call_are_for_the_household_as_before(core: CoreProcess) -> None:
    async with group_call(core) as call:
        call.joins(ALICE)
        call.joins(BOB, microphone=False)
        await call.says(ALICE, "the bananas are ripe")
        assert "web_search" in core.llm.requests[-1]["tools"]
        assert await _stored(core, "the bananas are ripe") == {"household"}


async def test_what_goes_on_about_a_private_matter_once_somebody_joined_stays_private(core: CoreProcess) -> None:
    async with group_call(core) as call:
        call.joins(ALICE)
        assert SECRET in await call.says(ALICE, "search memory for clinic")
        call.joins(BOB)
        await call.says(ALICE, "it was moved to Tuesday")  # no word of it names the matter
        assert await _stored(core, "it was moved to Tuesday") == {"person"}


@pytest.mark.parametrize("company", [False, True])
async def test_a_hosted_model_gets_no_private_record_alone_or_in_company(tmp_path: Path, company: bool) -> None:
    """A hosted model is given no private record. The core itself compares the words with them, and what names a private matter
    is kept for the speaker alone."""
    hosted = FakeLLM()
    proc = CoreProcess(tmp_path, hosted={"url": hosted.url, "model": "stub-hosted", "prefer": True}, devices=[{
        "device_id": GW_DEVICE_ID, "token_sha256": sha256_hex(GW_TOKEN), "user": None, "ceiling": "unknown", "gateway": True,
        "attested_accounts": {ALICE: {"person": "Alice", "ceiling": "adult", "caps": "all"}}}])
    proc.start()
    try:
        _remembered(proc, "Alice", SECRET, "person")
        async with group_call(proc) as call:
            call.joins(ALICE)
            if company:
                call.joins(BOB, microphone=False)
            await call.says(ALICE, "the clinic moved my visit to Tuesday")
            assert hosted.requests and not proc.llm.requests and SECRET not in json.dumps(hosted.requests)
            assert await _stored(proc, "the clinic moved my visit to Tuesday") == {"person"}
    finally:
        proc.stop()
        hosted.stop()
