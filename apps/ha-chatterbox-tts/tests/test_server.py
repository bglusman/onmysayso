import asyncio
import threading
import time
from pathlib import Path

import pytest

import numpy as np
from wyoming.audio import AudioChunk, AudioStart
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeVoice

from ha_chatterbox_tts import server as srv
from ha_chatterbox_tts.server import (
    CHUNK_SAMPLES,
    ChatterboxHandler,
    Voices,
    build_info,
    parse,
    pcm16,
    servable,
)
from onmysayso_voice.voices import VoiceBook, VoiceProfile, load_book

SR = 24000


def fake_maker(calls: list[str], fail: bool = False, empty: bool = False):
    def maker(profile: VoiceProfile):
        calls.append(profile.backend)

        def synth(text: str):
            if fail:
                raise RuntimeError("boom")
            if empty:
                return
            yield np.full(SR // 2, 0.5, dtype=np.float32)  # 500 ms
            yield np.full(SR // 10, -0.5, dtype=np.float32)  # 100 ms
        return SR, synth
    return maker


def book() -> VoiceBook:
    return VoiceBook(VoiceProfile(), {"robin": VoiceProfile(backend="qwen3-tts-1.7b", voice="aiden"),
                                      "visitor": VoiceProfile(backend="chatterbox-turbo")})


class Handler(ChatterboxHandler):
    """The handler without a socket: events written land in ``sent``."""

    def __init__(self, voices: Voices) -> None:
        self.sent: list[Event] = []
        self.voices, self.info = voices, build_info(voices.voices)

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


def handler(maker=None) -> Handler:
    return Handler(Voices(servable(book()), maker or fake_maker([])))


def synth_event(text: str, voice: str | None = None) -> Event:
    return Synthesize(text=text, voice=SynthesizeVoice(name=voice) if voice else None).event()


def test_servable_offers_household_voice_and_chatterbox_profiles_only() -> None:
    assert sorted(servable(book())) == ["librarian", "visitor"]


def test_servable_skips_a_non_chatterbox_default() -> None:
    assert servable(VoiceBook(VoiceProfile(backend="qwen3-tts"), {})) == {}


def test_demo_voices_toml_serves_librarian() -> None:
    assert "librarian" in servable(load_book(parse([]).voices))


def test_pcm16_scales_and_clips() -> None:
    out = np.frombuffer(pcm16(np.array([0.0, 0.5, 2.0, -2.0], np.float32)), dtype="<i2")
    assert out.tolist() == [0, 16383, 32767, -32767]


def test_describe_returns_info_with_voices() -> None:
    h = handler()
    assert asyncio.run(h.handle_event(Describe().event())) is True
    tts = Info.from_event(h.sent[0]).tts[0]
    assert [v.name for v in tts.voices] == ["librarian", "visitor"]
    assert tts.supports_synthesize_streaming is False
    assert all(v.installed and v.languages == ["en", "en_US"] for v in tts.voices)


def test_synthesize_streams_start_chunks_stop() -> None:
    h = handler()
    asyncio.run(h.handle_event(synth_event("Hello there.")))
    kinds = [e.type for e in h.sent]
    assert kinds[0] == "audio-start" and kinds[-1] == "audio-stop"
    assert set(kinds[1:-1]) == {"audio-chunk"}
    start = AudioStart.from_event(h.sent[0])
    assert (start.rate, start.width, start.channels) == (SR, 2, 1)
    chunks = [AudioChunk.from_event(e) for e in h.sent[1:-1]]
    assert all(len(c.audio) <= CHUNK_SAMPLES * 2 for c in chunks)
    assert sum(len(c.audio) for c in chunks) == (SR // 2 + SR // 10) * 2  # nothing dropped


def test_first_audio_is_sent_before_generation_finishes() -> None:
    first_sent = threading.Event()

    def maker(_p: VoiceProfile):
        def synth(_t: str):
            yield np.zeros(100, np.float32)
            assert first_sent.wait(5), "first chunk was not forwarded while the model was still generating"
            yield np.zeros(100, np.float32)
        return SR, synth

    h = handler(maker)
    write = h.write_event

    async def watching(e: Event) -> None:
        await write(e)
        if e.type == "audio-chunk":
            first_sent.set()
    h.write_event = watching  # type: ignore[method-assign]
    asyncio.run(h.handle_event(synth_event("Hi.")))
    assert h.sent[-1].type == "audio-stop"


def test_voice_selection_and_unknown_voice_falls_back_to_household() -> None:
    h = handler()
    asyncio.run(h.handle_event(synth_event("Hi.", "visitor")))
    asyncio.run(h.handle_event(synth_event("Hi.", "nobody")))
    assert list(h.voices._loaded) == ["visitor", "librarian"]
    assert h.sent[-1].type == "audio-stop"


def test_model_is_loaded_once_per_voice() -> None:
    calls: list[str] = []
    h = handler(fake_maker(calls))
    for _ in range(3):
        asyncio.run(h.handle_event(synth_event("Again.")))
    assert len(calls) == 1


def test_keep_limit_unloads_least_recently_used() -> None:
    v = Voices({"librarian": VoiceProfile(), "a": VoiceProfile(), "b": VoiceProfile()}, fake_maker([]), keep=2)
    for n in ("librarian", "a", "b"):
        with v.lock:
            v.get(n)
    assert list(v._loaded) == ["a", "b"]


def test_empty_text_is_an_error_event() -> None:
    h = handler()
    asyncio.run(h.handle_event(synth_event("   ")))
    assert Error.from_event(h.sent[0]).code == "empty-text"


def test_backend_failure_is_reported_not_raised() -> None:
    h = handler(fake_maker([], fail=True))
    asyncio.run(h.handle_event(synth_event("Hi.")))
    assert [e.type for e in h.sent] == ["error"]
    assert Error.from_event(h.sent[0]).code == "synthesis-failed"


def test_failure_after_audio_start_closes_the_stream_before_the_error() -> None:
    def maker(_p: VoiceProfile):
        def synth(_t: str):
            yield np.zeros(100, np.float32)
            raise RuntimeError("boom")
        return SR, synth

    h = handler(maker)
    asyncio.run(h.handle_event(synth_event("Hi.")))
    assert [e.type for e in h.sent] == ["audio-start", "audio-chunk", "audio-stop", "error"]


def test_client_disconnect_stops_generation_and_frees_the_lock() -> None:
    produced: list[int] = []

    def maker(_p: VoiceProfile):
        def synth(_t: str):
            for i in range(200):
                produced.append(i)
                time.sleep(0.01)
                yield np.zeros(100, np.float32)
        return SR, synth

    h = handler(maker)
    write = h.write_event

    async def dropping(e: Event) -> None:
        if e.type == "audio-chunk" and len([x for x in h.sent if x.type == "audio-chunk"]) >= 2:
            raise ConnectionResetError("peer gone")
        await write(e)
    h.write_event = dropping  # type: ignore[method-assign]
    asyncio.run(h.handle_event(synth_event("Long reply.")))
    assert len(produced) < 50, "generation kept running after the client dropped"
    assert h.voices.lock.acquire(timeout=1), "the generation lock is still held after the client dropped"
    h.voices.lock.release()


def test_no_audio_is_an_error() -> None:
    h = handler(fake_maker([], empty=True))
    asyncio.run(h.handle_event(synth_event("Hi.")))
    assert [e.type for e in h.sent] == ["error"]


def test_unrelated_events_are_ignored() -> None:
    h = handler()
    assert asyncio.run(h.handle_event(Event(type="ping"))) is True
    assert h.sent == []


def test_parse_defaults() -> None:
    a = parse([])
    assert a.uri == "tcp://127.0.0.1:10210" and isinstance(a.voices, Path) and a.voices.name == "voices.toml"


def test_make_synth_maps_every_profile_field_to_make_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    import ptt_demo.backends as backends

    seen: list[tuple] = []
    sentinel = (SR, lambda text: iter(()))

    def fake_make_tts(*a, **kw):
        seen.append((a, kw))
        return sentinel
    monkeypatch.setattr(backends, "make_tts", fake_make_tts)
    prof = VoiceProfile(backend="chatterbox-turbo", voice="v", style="s", exaggeration=0.7, model="m",
                        reference=Path("/ref.wav"), reference_text="rt", fx="fx")
    assert srv.make_synth(prof) is sentinel
    # make_tts(name, voice, style, exaggeration, model, reference, reference_text, fx): positional order matters
    assert seen == [(("chatterbox-turbo", "v", "s", 0.7, "m", Path("/ref.wav"), "rt", "fx"), {})]


class FakeServer:
    ran: list[object] = []  # noqa: RUF012 - class-level state of a test double, read by the test

    def __init__(self, uri: str) -> None:
        self.uri = uri

    async def run(self, factory) -> None:
        FakeServer.ran.append((self.uri, factory))


def serve_args(*extra: str):
    return parse(["--uri", "tcp://127.0.0.1:1", *extra])


def test_serve_wires_voices_info_and_handler_and_warms_up(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeServer.ran = []
    monkeypatch.setattr(srv, "load_book", lambda _p: book())
    monkeypatch.setattr(srv.AsyncServer, "from_uri", lambda uri: FakeServer(uri))
    calls: list[str] = []
    asyncio.run(srv.serve(serve_args(), fake_maker(calls)))
    assert calls == ["chatterbox-turbo"], "the household voice is loaded before serving"
    (uri, factory), = FakeServer.ran
    assert uri == "tcp://127.0.0.1:1"
    h = factory(reader=None, writer=None)
    assert isinstance(h, ChatterboxHandler) and sorted(h.voices.voices) == ["librarian", "visitor"]
    assert [v.name for v in h.info.tts[0].voices] == ["librarian", "visitor"]


def test_serve_no_warmup_loads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeServer.ran = []
    monkeypatch.setattr(srv, "load_book", lambda _p: book())
    monkeypatch.setattr(srv.AsyncServer, "from_uri", lambda uri: FakeServer(uri))
    calls: list[str] = []
    asyncio.run(srv.serve(serve_args("--no-warmup"), fake_maker(calls)))
    assert calls == [] and len(FakeServer.ran) == 1


def test_serve_without_a_chatterbox_voice_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(srv, "load_book", lambda _p: VoiceBook(VoiceProfile(backend="qwen3-tts-1.7b"), {}))
    with pytest.raises(SystemExit, match="no chatterbox voice"):
        asyncio.run(srv.serve(serve_args(), fake_maker([])))


def test_main_parses_argv_and_runs_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[object] = []

    async def fake_serve(a, *rest) -> None:
        got.append(a)
    monkeypatch.setattr(srv, "serve", fake_serve)
    srv.main(["--uri", "tcp://127.0.0.1:2", "--keep", "3", "--no-warmup"])
    (a,) = got
    assert (a.uri, a.keep, a.no_warmup) == ("tcp://127.0.0.1:2", 3, True)


def test_the_example_configs_voice_name_is_not_reported_as_unknown(caplog: pytest.LogCaptureFixture) -> None:
    h = handler()
    asyncio.run(h.handle_event(synth_event("Hi.", "sayso")))
    assert list(h.voices._loaded) == ["librarian"]
    assert "unknown voice" not in caplog.text
    asyncio.run(h.handle_event(synth_event("Hi.", "nobody")))
    assert "unknown voice" in caplog.text
