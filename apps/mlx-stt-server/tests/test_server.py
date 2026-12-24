"""The speech-to-text server over a real connection, with a pretend model."""

from __future__ import annotations

import asyncio
import logging
import socket
import threading
from collections.abc import Awaitable, Callable

import numpy as np
import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info

from mlx_stt_server import server as srv


class Model:
    def __init__(self, answer: str = "turn on the lamp") -> None:
        self.answer, self.heard, self.asked_for, self.threads = answer, [], [], set()
        self.fail = False

    def load(self, model: str, language: str) -> srv.Transcribe:
        self.asked_for.append((model, language))
        return self.run

    def run(self, audio: np.ndarray) -> str:
        self.threads.add(threading.current_thread().name)
        self.heard.append(audio)
        if self.fail:
            raise RuntimeError(self.answer)
        return self.answer


def with_server(model: Model, use: Callable[[int], Awaitable[None]], *args: str) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def go() -> None:
        task = asyncio.create_task(srv.serve(srv.parse(["--uri", f"tcp://127.0.0.1:{port}", *args]), model.load))
        try:
            for _ in range(200):
                try:
                    _, w = await asyncio.open_connection("127.0.0.1", port)
                    w.close()
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            await asyncio.wait_for(use(port), 10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


async def say(client: AsyncTcpClient, pcm: bytes, rate: int = 16000, language: str = "en") -> str | None:
    """The words, or "error: <code>" once the server has said so and hung up."""
    failed = None
    await client.write_event(Transcribe(language=language).event())
    await client.write_event(AudioStart(rate=rate, width=2, channels=1).event())
    for i in range(0, len(pcm), 3200):
        await client.write_event(AudioChunk(rate=rate, width=2, channels=1, audio=pcm[i:i + 3200]).event())
    await client.write_event(AudioStop().event())
    while (event := await client.read_event()) is not None:
        if Transcript.is_type(event.type):
            return Transcript.from_event(event).text
        assert Error.is_type(event.type) and "lamp" not in Error.from_event(event).text
        failed = f"error: {Error.from_event(event).code}"
    return failed


def tone(seconds: float, rate: int = 16000) -> bytes:
    return np.full(int(seconds * rate), 8192, "<i2").tobytes()


def test_it_says_what_the_model_heard_and_keeps_the_connection() -> None:
    model = Model()

    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            assert await say(c, tone(1.0)) == await say(c, tone(0.5)) == "turn on the lamp"

    with_server(model, use)
    assert [len(a) for a in model.heard] == [16000, 16000, 8000]  # the first is the start's own: nobody waits for the load
    assert model.heard[1][0] == pytest.approx(0.25) and len(model.threads) == 1


def test_a_client_cannot_change_the_language() -> None:
    model = Model()

    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            await say(c, tone(0.5), language="de")

    with_server(model, use, "--model", "some/model", "--language", "English")
    assert model.asked_for == [("some/model", "English")]


def test_other_sample_rates_are_converted_and_nothing_said_is_an_empty_answer() -> None:
    model = Model("")

    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            assert await say(c, tone(1.0, 48000), 48000) == ""
            assert await say(c, b"") == ""

    with_server(model, use)
    assert len(model.heard) == 2 and len(model.heard[1]) == pytest.approx(16000, abs=50)


def test_a_failure_is_told_at_once_and_the_next_person_is_served(caplog: pytest.LogCaptureFixture) -> None:
    model = Model()

    async def use(port: int) -> None:
        model.fail = True
        async with AsyncTcpClient("127.0.0.1", port) as c:
            assert await say(c, tone(0.5)) == "error: transcription-failed"
        model.fail = False
        async with AsyncTcpClient("127.0.0.1", port) as c:
            assert await say(c, tone(0.5)) == "turn on the lamp"

    with_server(model, use)
    assert "transcription failed: RuntimeError" in caplog.text and "lamp" not in caplog.text


def test_the_log_never_has_the_words(caplog: pytest.LogCaptureFixture) -> None:
    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            await say(c, tone(0.5))

    with caplog.at_level(logging.DEBUG):
        with_server(Model(), use)
    assert "0.5 s of audio" in caplog.text and "lamp" not in caplog.text


def test_audio_without_an_end_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(srv, "MAX_SECONDS", 1)

    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            assert await say(c, tone(3.0)) == "error: too-long"

    model = Model()
    with_server(model, use)
    assert len(model.heard) == 1


def test_a_model_that_does_not_load_ends_the_start() -> None:
    def load(model: str, language: str) -> srv.Transcribe:
        raise ValueError("no such model")

    with pytest.raises(ValueError, match="no such model"):
        asyncio.run(srv.serve(srv.parse(["--uri", "tcp://127.0.0.1:1"]), load))


def test_it_describes_itself() -> None:
    async def use(port: int) -> None:
        async with AsyncTcpClient("127.0.0.1", port) as c:
            await c.write_event(Describe().event())
            event = await c.read_event()
            assert event is not None and Info.from_event(event).asr[0].models[0].languages == ["en"]

    with_server(Model(), use)
    assert srv.parse([]).uri.startswith("tcp://127.0.0.1:")  # no password, so not on every address by itself
