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
        self.hints_seen: list[tuple[str, ...]] = []
        self.fail = False

    def load(self, model: str, language: str) -> srv.Transcribe:
        self.asked_for.append((model, language))
        return self.run

    def run(self, audio: np.ndarray, hints: tuple[str, ...] = ()) -> str:
        self.threads.add(threading.current_thread().name)
        self.heard.append(audio)
        self.hints_seen.append(hints)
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


def test_extract_hints_prefers_names_and_terms_and_falls_back_to_initial_prompt() -> None:
    both = Transcribe(
        language="en",
        transcript_names=["Conservatory", "conservatory"],
        transcript_terms=["Pumpernickel\n", "  ", "quokka"],
        context={"initial_prompt": "IgnoredPrompt."},
    )
    assert srv.extract_hints(both) == ("Conservatory", "Pumpernickel", "quokka")
    prompt_only = Transcribe(language="en", context={"initial_prompt": "Pumpernickel, Nocturnes in Fjord."})
    assert srv.extract_hints(prompt_only) == ("Pumpernickel", "Nocturnes in Fjord")
    empty = Transcribe(language="en")
    assert srv.extract_hints(empty) == ()


def test_handler_applies_hints_for_one_utterance_only_and_never_logs_them(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[tuple[str, ...]] = []

    async def fake_transcribe(pcm: bytes, hints: tuple[str, ...] = ()) -> str:
        seen.append(hints)
        return "ok"

    class StubRecognizer:
        transcribe = staticmethod(fake_transcribe)

    async def go() -> None:
        handler = object.__new__(srv.SttHandler)
        handler.recognizer = StubRecognizer()  # type: ignore[assignment]
        handler.info = srv.build_info("m", "en")
        handler._reset()
        written: list[object] = []

        async def write_event(ev: object) -> None:
            written.append(ev)

        handler.write_event = write_event  # type: ignore[method-assign]
        await handler.handle_event(Transcribe(language="de", transcript_names=["SecretPet"]).event())
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=tone(0.1)).event())
        await handler.handle_event(AudioStop().event())
        # Second utterance without hints must not inherit the first.
        await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=tone(0.1)).event())
        await handler.handle_event(AudioStop().event())

    with caplog.at_level(logging.DEBUG):
        asyncio.run(go())
    assert seen == [("SecretPet",), ()]
    assert "SecretPet" not in caplog.text and "1 hints" in caplog.text


def test_load_mlx_passes_hints_only_when_model_supports_them(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    import sys
    import types

    calls: list[dict[str, object]] = []

    def make_model(mode: str) -> object:
        class Result:
            text = "hello"

        if mode == "hotwords":
            class M:
                def generate(self, audio: object, *, language: str = "en", hotwords: list[str] | None = None) -> Result:
                    calls.append({"mode": mode, "language": language, "hotwords": hotwords})
                    return Result()
        elif mode == "initial_prompt":
            class M:
                def generate(self, audio: object, *, language: str = "en", initial_prompt: str | None = None) -> Result:
                    calls.append({"mode": mode, "language": language, "initial_prompt": initial_prompt})
                    return Result()
        else:
            class M:
                def generate(self, audio: object, *, language: str = "en") -> Result:
                    calls.append({"mode": mode, "language": language})
                    return Result()
        return M()

    mx_mod = types.ModuleType("mlx.core")
    mx_mod.array = lambda x: x  # type: ignore[attr-defined]
    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx_mod  # type: ignore[attr-defined]
    utils_mod = types.ModuleType("mlx_audio.stt.utils")
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mx_mod)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", utils_mod)

    audio = np.zeros(160, dtype=np.float32)
    hint_flags: list[bool] = []
    with caplog.at_level(logging.INFO):
        for mode in ("hotwords", "initial_prompt", "none"):
            utils_mod.load_model = lambda _name, m=mode: make_model(m)  # type: ignore[attr-defined]
            fn = srv.load_mlx(f"fake/{mode}", "en")
            hint_flags.append(bool(getattr(fn, "uses_hints", False)))
            fn(audio, ("Pumpernickel", "quokka"))
    assert hint_flags == [True, True, False]
    assert calls[0] == {"mode": "hotwords", "language": "en", "hotwords": ["Pumpernickel", "quokka"]}
    assert calls[1] == {"mode": "initial_prompt", "language": "en", "initial_prompt": "Pumpernickel, quokka."}
    assert calls[2] == {"mode": "none", "language": "en"}
    assert "does not accept word hints" in caplog.text


def test_handler_reports_hints_used_only_when_model_takes_hints() -> None:
    async def go(uses_hints: bool, hints: tuple[str, ...]) -> dict[str, object] | None:
        class StubRecognizer:
            def __init__(self) -> None:
                self.uses_hints = uses_hints

            async def transcribe(self, pcm: bytes, hints: tuple[str, ...] = ()) -> str:
                return "ok"

        handler = object.__new__(srv.SttHandler)
        handler.recognizer = StubRecognizer()  # type: ignore[assignment]
        handler.info = srv.build_info("m", "en")
        handler._reset()
        written: list[object] = []

        async def write_event(ev: object) -> None:
            written.append(ev)

        handler.write_event = write_event  # type: ignore[method-assign]
        await handler.answer(tone(0.1), hints)
        assert len(written) == 1
        return Transcript.from_event(written[0]).context  # type: ignore[arg-type]

    assert asyncio.run(go(True, ("Pumpernickel",))) == {"hints_used": True}
    assert asyncio.run(go(True, ())) is None
    assert asyncio.run(go(False, ("Pumpernickel",))) is None


def test_extract_hints_bounds_count_and_aggregate_bytes() -> None:
    many = [f"word{i:03d}" for i in range(300)]
    ev_many = Transcribe(language="en", transcript_names=many)
    got_many = srv.extract_hints(ev_many, max_hints=5, max_hint_bytes=200)
    assert got_many == ("word000", "word001", "word002", "word003", "word004")

    # Just under vs at vs over aggregate UTF-8 byte limit; oversized single word is skipped.
    ev_bytes = Transcribe(language="en", transcript_terms=["x" * 50, "Alpha", "Beta", "Gamma"])
    assert srv.extract_hints(ev_bytes, max_hints=10, max_hint_bytes=9) == ("Alpha", "Beta")
    assert srv.extract_hints(ev_bytes, max_hints=10, max_hint_bytes=14) == ("Alpha", "Beta", "Gamma")

    # Huge initial_prompt is bounded without retaining all items.
    huge_prompt = ", ".join(f"item{i:04d}" for i in range(2000)) + "."
    got_prompt = srv.extract_hints(Transcribe(language="en", context={"initial_prompt": huge_prompt}),
                                   max_hints=4, max_hint_bytes=200)
    assert got_prompt == ("item0000", "item0001", "item0002", "item0003")

    # Zero disables hints; negative CLI flags rejected.
    assert srv.extract_hints(ev_many, max_hints=0, max_hint_bytes=100) == ()
    assert srv.extract_hints(ev_many, max_hints=10, max_hint_bytes=0) == ()
    with pytest.raises(SystemExit):
        srv.parse(["--max-hints", "-1"])
    with pytest.raises(SystemExit):
        srv.parse(["--max-hint-bytes", "-1"])

    # SttHandler honours configured limits.
    async def run_handler() -> tuple[str, ...]:
        handler = object.__new__(srv.SttHandler)
        handler.recognizer = type("R", (), {"uses_hints": True})()  # type: ignore[assignment]
        handler.info = srv.build_info("m", "en")
        handler.max_hints = 2
        handler.max_hint_bytes = 20
        handler._reset()
        await handler.handle_event(ev_many.event())
        return handler.hints

    assert asyncio.run(run_handler()) == ("word000", "word001")
