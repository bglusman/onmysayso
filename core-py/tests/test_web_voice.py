"""The web page's microphone against the real core: fake Wyoming servers on this machine, a fake chat model, no made-up words."""

from __future__ import annotations

import asyncio
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from web_client.server import create_app
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from test_gateway_ws import _text_of, _WSSession
from test_skill_router import FakeLLM

SOUND = (b"\x00\x20" * 1600) * 8  # 0.8 s, loud enough that a phrase heard in it is believed
SAID = b"\x11\x22" * 480


class Speech:
    """Both speech servers, over real loopback TCP."""

    def __init__(self, heard: str = "what is on the shelf") -> None:
        self.heard, self.audio, self.said = heard, bytearray(), list[str]()
        self.hold: asyncio.Event | None = None
        self.asked: dict[str, Any] = {}
        self.stt_port = self.tts_port = 0
        self._servers: list[asyncio.Server] = []

    async def _hear(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while (event := await async_read_event(reader)) is not None:
            if event.type == "transcribe":
                self.asked = event.data
            if AudioChunk.is_type(event.type):
                self.audio += AudioChunk.from_event(event).audio
            elif AudioStop.is_type(event.type):
                if self.hold is not None:
                    await self.hold.wait()
                await async_write_event(Transcript(text=self.heard).event(), writer)
                break
        writer.close()

    async def _speak(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        event = await async_read_event(reader)
        assert event is not None
        self.said.append(event.data["text"])
        for out in (AudioStart(rate=16000, width=2, channels=1), AudioChunk(rate=16000, width=2, channels=1, audio=SAID),
                    AudioStop()):
            await async_write_event(out.event(), writer)
        writer.close()

    async def __aenter__(self) -> Speech:
        for handler in (self._hear, self._speak):
            self._servers.append(await asyncio.start_server(handler, "127.0.0.1", 0))
        self.stt_port, self.tts_port = (s.sockets[0].getsockname()[1] for s in self._servers)
        return self

    async def __aexit__(self, *exc: object) -> None:
        for server in self._servers:
            server.close()


def _core(tmp_path: Path, **sections: Any) -> tuple[Any, Any, FakeLLM]:
    devices = [{"device_id": name, "token_sha256": hashlib.sha256(f"{name}-token".encode()).hexdigest(), "user": user,
                "ceiling": ceiling}
               for name, user, ceiling in (("web-rina", "Rina", "adult"), ("web-hall", None, "unknown"))]
    cfg = build_household_config(parse_config({
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 5, "devices": devices,
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local"}, "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
        "decisions": {"router": "off"}, **sections,
    }))
    llm = FakeLLM()
    cfg.brain._local_llm = llm
    return create_app(cfg), cfg, llm


def _sections(speech: Speech, *, voice: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"stt": {"host": "127.0.0.1", "port": speech.stt_port}}
    if voice:
        out["tts"] = {"host": "127.0.0.1", "port": speech.tts_port, "sample_rate": 16000}
    return out


async def _hello(s: _WSSession, device: str, audio_out: bool = True) -> None:
    await s.send({"type": "hello", "protocol": 1, "device_id": device, "token": f"{device}-token", "client_kind": "web",
                  "capabilities": {"audio_in": ["pcm16le_16k"], "audio_out": ["pcm16le"] if audio_out else []}})
    assert (await s.recv())["type"] == "hello.ok"


async def _talk(s: _WSSession, turn_id: str = "a-1") -> list[Any]:
    await s.send({"type": "turn.start", "turn_id": turn_id, "input": "audio"})
    for i in range(0, len(SOUND), 3200):
        await s.to_app.put({"type": "websocket.receive", "bytes": SOUND[i:i + 3200]})
    await s.send({"type": "turn.end", "turn_id": turn_id})
    return await s.until("reply.done")


async def _type(s: _WSSession, text: str, turn_id: str = "t-1") -> list[Any]:
    await s.send({"type": "turn.start", "turn_id": turn_id, "input": "text", "text": text})
    return await s.until("reply.done")


def _of(msgs: list[Any], type_: str) -> list[dict[str, Any]]:
    return [x for x in msgs if isinstance(x, dict) and x["type"] == type_]


def _run(tmp_path: Path, case: Any, *, speech: Speech | None = None, device: str = "web-rina", voice: bool = True,
         audio_out: bool = True, sections: dict[str, Any] | None = None) -> None:
    async def go() -> None:
        async with speech or Speech() as servers:
            app, cfg, llm = _core(tmp_path, **(_sections(servers, voice=voice) if sections is None else sections))
            await cfg.brain.startup()
            try:
                async with _WSSession(app) as s:
                    await _hello(s, device, audio_out)
                    await case(s, servers, llm)
            finally:
                await cfg.brain.shutdown()

    asyncio.run(go())


def test_speech_is_heard_by_the_configured_server_and_answered_aloud(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _talk(s)
        assert bytes(speech.audio) == SOUND
        assert [x["text"] for x in _of(msgs, "transcript.final")] == ["what is on the shelf"]
        assert not _of(msgs, "transcript.partial") and "canned" not in str(msgs)
        assert _text_of(msgs) == "local heard: what is on the shelf"
        assert " ".join(speech.said) == "local heard: what is on the shelf"
        assert [x["sample_rate"] for x in _of(msgs, "reply.audio")] == [16000]
        assert b"".join(x for x in msgs if isinstance(x, bytes)) == SAID * len(speech.said)
        assert msgs[-1]["reason"] == "complete" and not _of(msgs, "error")

    _run(tmp_path, case)


def test_the_household_words_go_along_as_hints_as_they_do_from_a_satellite(tmp_path: Path) -> None:
    async def go() -> None:
        async with Speech() as servers:
            app, cfg, _llm = _core(tmp_path, words=["Quillfen"], **_sections(servers))
            await cfg.brain.startup()
            try:
                async with _WSSession(app) as s:
                    await _hello(s, "web-rina")
                    await _talk(s)
                    assert "Quillfen" in str(servers.asked) and servers.asked["language"] == "en"
            finally:
                await cfg.brain.shutdown()

    asyncio.run(go())


def test_a_typed_turn_is_not_read_aloud(tmp_path: Path) -> None:
    """Satellites send text and speak for themselves: nothing is said twice."""
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _type(s, "hello there")
        assert speech.said == [] and not _of(msgs, "reply.audio")

    _run(tmp_path, case)


def test_a_page_that_cannot_play_gets_the_words_only(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _talk(s)
        assert speech.said == [] and not _of(msgs, "reply.audio") and _text_of(msgs)

    _run(tmp_path, case, audio_out=False)


def test_without_speech_to_text_the_core_says_so_and_makes_nothing_up(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _talk(s)
        assert "no speech-to-text set up" in _of(msgs, "error")[0]["message"]
        assert not _of(msgs, "transcript.final") and not _of(msgs, "transcript.partial")
        assert msgs[-1]["reason"] == "error" and llm.requests == []
        assert _text_of(await _type(s, "still here")) == "local heard: still here"

    _run(tmp_path, case, sections={})


def test_without_a_voice_the_answer_is_written_and_says_why(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _talk(s)
        assert _text_of(msgs) == "local heard: what is on the shelf"
        assert "no voice is set up" in _of(msgs, "error")[0]["message"]
        assert not _of(msgs, "reply.audio") and msgs[-1]["reason"] == "complete"

    _run(tmp_path, case, voice=False)


@pytest.mark.parametrize("broken", ["stt", "tts"])
def test_a_speech_server_that_is_not_there_is_named_and_the_connection_stays(tmp_path: Path, broken: str) -> None:
    async def go() -> None:
        async with Speech() as servers:
            sections = _sections(servers)
            sections[broken]["port"] = 1  # nothing listens there
            app, cfg, llm = _core(tmp_path, **sections)
            await cfg.brain.startup()
            try:
                async with _WSSession(app) as s:
                    await _hello(s, "web-rina")
                    msgs = await _talk(s)
                    said = _of(msgs, "error")[0]["message"]
                    if broken == "stt":
                        assert "speech-to-text server did not answer" in said and llm.requests == []
                        assert msgs[-1]["reason"] == "error"
                    else:
                        assert "voice server did not answer" in said and _text_of(msgs)
                        assert msgs[-1]["reason"] == "complete"
                    assert _text_of(await _type(s, "and typing")) == "local heard: and typing"
            finally:
                await cfg.brain.shutdown()

    asyncio.run(go())


@pytest.mark.parametrize("heard", ["", "Thank you."])
def test_silence_is_not_a_request(tmp_path: Path, heard: str) -> None:
    """A recognizer invents "Thank you." from a click: the same filter as a satellite's drops it."""
    async def go() -> None:
        async with Speech(heard) as servers:
            app, cfg, llm = _core(tmp_path, **_sections(servers))
            await cfg.brain.startup()
            try:
                async with _WSSession(app) as s:
                    await _hello(s, "web-rina")
                    await s.send({"type": "turn.start", "turn_id": "q", "input": "audio"})
                    await s.to_app.put({"type": "websocket.receive", "bytes": b"\0" * 3200})
                    await s.send({"type": "turn.end", "turn_id": "q"})
                    msgs = await s.until("reply.done")
                    assert _of(msgs, "error")[0]["code"] == "no_audio" and llm.requests == []
            finally:
                await cfg.brain.shutdown()

    asyncio.run(go())


@pytest.mark.parametrize("device", ["web-hall", "web-rina"])
def test_a_spoken_request_gets_exactly_what_the_same_typed_one_does(tmp_path: Path, device: str) -> None:
    """No voice is told apart on a web page: speaking is no way to more than the device's entry gives typing."""
    got: list[tuple[Any, ...]] = []

    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await (_talk(s) if got else _type(s, speech.heard))
        mode = _of(msgs, "mode")[-1]
        system = re.sub(r"\d{1,2}:\d\d", "", llm.requests[0]["messages"][0]["content"])  # the clock may move between the two
        got.append((llm.requests[0]["tools"], system, llm.requests[0]["messages"][1:], mode["mode"], mode["guest"], mode["child"]))

    _run(tmp_path / "typed", case, device=device)  # a core of its own each, or the second remembers the first
    _run(tmp_path / "spoken", case, device=device)
    assert got[0] == got[1]
    assert got[1][4] is (device == "web-hall")


def test_off_the_record_spoken_tightens_the_turn(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        msgs = await _talk(s)
        assert _of(msgs, "mode")[-1]["mode"] == "off_the_record"

    _run(tmp_path, case, speech=Speech("off the record, what is on the shelf"))


def test_cancel_while_it_is_being_heard(tmp_path: Path) -> None:
    async def case(s: _WSSession, speech: Speech, llm: FakeLLM) -> None:
        speech.hold = asyncio.Event()
        await s.send({"type": "turn.start", "turn_id": "c", "input": "audio"})
        await s.to_app.put({"type": "websocket.receive", "bytes": SOUND[:3200]})
        await s.send({"type": "turn.end", "turn_id": "c"})
        await s.send({"type": "turn.start", "turn_id": "d", "input": "text", "text": "too soon"})
        assert (await s.until("error"))[-1]["code"] == "busy"
        await s.send({"type": "turn.cancel", "turn_id": "c"})
        assert (await s.until("reply.done"))[-1]["reason"] == "cancelled"
        speech.hold.set()
        assert llm.requests == []
        assert _text_of(await _type(s, "after")) == "local heard: after"

    _run(tmp_path, case)


@pytest.mark.parametrize("section", [{"stt": {"host": "127.0.0.1"}}, {"tts": {"port": 10200}},
                                     {"stt": {"host": "127.0.0.1", "port": 10300, "voice": "x"}}])
def test_a_wrong_speech_setting_stops_the_start(tmp_path: Path, section: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="stt|tts"):
        _core(tmp_path, **section)
