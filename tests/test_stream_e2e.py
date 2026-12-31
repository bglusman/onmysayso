"""End-to-end sample checks for satellite audio streaming across all four satellites (no loopback sockets)."""

from __future__ import annotations

import asyncio
import functools
import io
import json
import math
import time
import wave
from types import SimpleNamespace
from typing import Any

import numpy as np
from esphome_satellite.device import Device
from livekit_agent.lk_transport import CallStream, LiveKitTransport
from local_satellite.audio_io import DeviceInfo, DuplexAudio
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.settings import CoreConfig
from onmysayso_client.stream_player import StreamPlayer
from onmysayso_tools.stream_proxy import IterableStreamSource, StreamRegistry
from web_client.server import Config as WebConfig
from web_client.server import create_app


def in_a_loop(test: Any) -> Any:
    @functools.wraps(test)
    def run() -> None:
        asyncio.run(asyncio.wait_for(test(), 20))
    return run


def _sine_wav(freq_hz: float, duration_s: float = 0.25, rate: int = 48000, amp: float = 0.5) -> bytes:
    t = np.arange(int(rate * duration_s)) / rate
    samples = (np.sin(2.0 * math.pi * freq_hz * t) * amp * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _dominant_freq(pcm: bytes, rate: int) -> float:
    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    assert arr.size > 0
    spec = np.abs(np.fft.rfft(arr))
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / rate)
    return float(freqs[int(np.argmax(spec))])


def _rms(pcm: bytes) -> float:
    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


class CollectingSink:
    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.chunks: list[bytes] = []
        self.stops = 0

    def write(self, pcm: bytes, sample_rate: int) -> None:
        assert sample_rate == self.sample_rate
        self.chunks.append(pcm)

    def stop(self) -> None:
        self.stops += 1

    @property
    def pcm(self) -> bytes:
        return b"".join(self.chunks)


def _wait_until(pred: Any, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


# ------------------------------------------------------------------ Shared decoder & StreamPlayer


def test_stream_player_decodes_tone_resamples_and_applies_volume_and_duck() -> None:
    events: list[tuple[str, str, float | None, int | None]] = []
    sink = CollectingSink(sample_rate=48000)
    player = StreamPlayer(sink, on_state=lambda sid, st, pos, vol, _d: events.append((sid, st, pos, vol)),
                          duck_factor=0.25)
    try:
        # Source is 24 kHz 440 Hz WAV; output must be 48 kHz 440 Hz PCM.
        wav_data = _sine_wav(440.0, duration_s=0.3, rate=24000, amp=0.5)
        q = player.start("st-1", content_type="audio/wav", volume=100)
        q.push(wav_data)
        q.finish()
        _wait_until(lambda: any(e[1] == "ended" for e in events))
        assert abs(_dominant_freq(sink.pcm, 48000) - 440.0) < 15.0
        full_rms = _rms(sink.pcm)
        assert full_rms > 5000.0

        # Duck reduces RMS to ~25%.
        sink.chunks.clear()
        events.clear()
        player.set_duck(True)
        q2 = player.start("st-2", content_type="audio/wav", volume=100)
        q2.push(wav_data)
        q2.finish()
        _wait_until(lambda: any(e[1] == "ended" for e in events))
        ducked_rms = _rms(sink.pcm)
        assert 0.18 * full_rms < ducked_rms < 0.32 * full_rms

        # Volume 50% (unducked) reduces RMS to ~50%.
        sink.chunks.clear()
        events.clear()
        player.set_duck(False)
        q3 = player.start("st-3", content_type="audio/wav", volume=50)
        q3.push(wav_data)
        q3.finish()
        _wait_until(lambda: any(e[1] == "ended" for e in events))
        half_rms = _rms(sink.pcm)
        assert 0.42 * full_rms < half_rms < 0.58 * full_rms
    finally:
        player.close()


def test_stream_player_reports_error_on_corrupt_audio() -> None:
    events: list[tuple[str, str, str | None]] = []
    sink = CollectingSink(sample_rate=48000)
    player = StreamPlayer(sink, on_state=lambda sid, st, _pos, _vol, d: events.append((sid, st, d)))
    try:
        q = player.start("st-bad", content_type="audio/wav")
        q.push(b"not a wav file at all")
        q.finish()
        _wait_until(lambda: any(e[1] == "error" for e in events))
        assert sink.pcm == b""
    finally:
        player.close()


# ------------------------------------------------------------------ Computer satellite (local-satellite)


@in_a_loop
async def test_local_satellite_duplex_mixes_stream_and_ducks_under_voice_or_timer() -> None:
    fill_cb: list[Any] = []
    refs: list[bytes] = []

    class FakeStream:
        latency_s = 0.01
        active = True

        def close(self) -> None:
            self.active = False

    class FakeBackend:
        def devices(self) -> list[DeviceInfo]:
            return [DeviceInfo(0, "Test Mic", 1, 0, 48000, True, False),
                    DeviceInfo(1, "Test Spk", 0, 1, 48000, False, True)]

        def open_input(self, dev: DeviceInfo, on_audio: Any) -> FakeStream:
            return FakeStream()

        def open_output(self, dev: DeviceInfo, fill: Any) -> FakeStream:
            fill_cb.append(fill)
            return FakeStream()

    audio = DuplexAudio(FakeBackend(), "Test Mic", "Test Spk", on_mic=lambda _p: None, on_reference=refs.append)
    await audio.start()
    try:
        assert audio.output_rate == 48000
        t = np.arange(4800) / 48000
        music = (np.sin(2.0 * math.pi * 440.0 * t) * 0.4 * 32767.0).astype("<i2").tobytes()
        voice = (np.sin(2.0 * math.pi * 880.0 * t) * 0.5 * 32767.0).astype("<i2").tobytes()

        # Music alone: 440 Hz comes out cleanly at 48 kHz.
        audio.play_stream(music, 48000)
        out_music = fill_cb[0](4800)
        assert abs(_dominant_freq(out_music, 48000) - 440.0) < 15.0

        # Music + timer/voice reply: 880 Hz dominates while music is ducked underneath.
        audio.play_stream(music, 48000)
        audio.play(voice, 48000)
        out_mixed = fill_cb[0](4800)
        assert abs(_dominant_freq(out_mixed, 48000) - 880.0) < 15.0
        # Energy of 440 Hz component is present (not dropped) and ducked (~0.25x).
        spec = np.abs(np.fft.rfft(np.frombuffer(out_mixed, "<i2").astype(np.float64)))
        freqs = np.fft.rfftfreq(4800, d=1.0 / 48000)
        spec_music_only = np.abs(np.fft.rfft(np.frombuffer(out_music, "<i2").astype(np.float64)))
        idx_440 = int(np.argmin(np.abs(freqs - 440.0)))
        assert 0.15 * spec_music_only[idx_440] < spec[idx_440] < 0.35 * spec_music_only[idx_440]
        await asyncio.sleep(0.05)
        assert len(refs) > 0, "echo reference must receive mixed output for wake word and barge-in"
    finally:
        await audio.close()


# ------------------------------------------------------------------ Matrix call (LiveKitTransport)


@in_a_loop
async def test_livekit_transport_streams_tone_and_mixes_voice_over_it() -> None:
    captured: list[bytes] = []

    class FakeSource:
        def __init__(self, rate: int, ch: int) -> None:
            self.rate = rate

        async def capture_frame(self, frame: Any) -> None:
            captured.append(bytes(frame.data))

        async def wait_for_playout(self) -> None:
            return

        def clear_queue(self) -> None:
            return

        async def aclose(self) -> None:
            return

        queued_duration = 0.0

    class FakeRoom:
        def __init__(self) -> None:
            self.remote_participants: dict[str, Any] = {}
            self.local_participant = SimpleNamespace(publish_track=lambda *_a, **_kw: asyncio.sleep(0))

        def on(self, *_a: Any) -> None:
            return

        def off(self, *_a: Any) -> None:
            return

    lk = LiveKitTransport(FakeRoom(), lambda _i: asyncio.sleep(0), agent_identity="agent",
                          playback_rate=48000, audio_source=FakeSource,
                          make_track=lambda _n, _s: object())
    await lk.join()
    try:
        t = np.arange(4800) / 48000
        music = (np.sin(2.0 * math.pi * 440.0 * t) * 0.4 * 32767.0).astype("<i2").tobytes()
        CallStream(lk, 48000).write(music, 48000)
        await asyncio.sleep(0.18)
        out_music = b"".join(captured)
        assert len(out_music) >= 4800
        assert abs(_dominant_freq(out_music[:9600], 48000) - 440.0) < 20.0

        # Mixing a 880 Hz reply/timer over queued music keeps 880 Hz dominant and ducks 440 Hz.
        captured.clear()
        lk.stop_stream()
        voice = (np.sin(2.0 * math.pi * 880.0 * t) * 0.5 * 32767.0).astype("<i2").tobytes()
        lk._bg_buf.extend(music)  # queue directly before voice frame
        await lk.play(voice, 48000)
        out_mixed = b"".join(captured)
        assert abs(_dominant_freq(out_mixed[:9600], 48000) - 880.0) < 20.0
    finally:
        await lk.leave()


# ------------------------------------------------------------------ ESPHome satellite


def test_esphome_device_plays_core_stream_url_and_controls() -> None:
    calls: list[tuple[int, dict[str, Any]]] = []

    class FakeClient:
        def media_player_command(self, key: int, **kw: Any) -> None:
            calls.append((key, kw))

    dev = Device("esp.local", on_address=lambda *_a: asyncio.sleep(0))
    dev._client = FakeClient()
    dev._player = 42
    url = "http://core.local:8765/stream/" + "b" * 32

    dev.play_media_url(url)
    dev.control_media("pause")
    dev.control_media("resume")
    dev.control_media("volume", 50)
    dev.control_media("stop")

    assert calls[0] == (42, {"media_url": url, "announcement": False})
    assert calls[1][1]["announcement"] is False and "command" in calls[1][1]
    assert calls[2][1]["announcement"] is False and "command" in calls[2][1]
    assert calls[3] == (42, {"volume": 0.5, "announcement": False})
    assert calls[4][1]["announcement"] is False and "command" in calls[4][1]


# ------------------------------------------------------------------ Web client HTTP /stream/<token>


@in_a_loop
async def test_web_client_asgi_streams_tone_and_blocks_bad_or_revoked_tokens() -> None:
    tone = _sine_wav(440.0, duration_s=0.1, rate=48000)
    reg = StreamRegistry()
    grant = reg.register(
        session_id="s-web",
        device_id="web-alice",
        kind="music",
        title="Tone",
        open_stream=lambda: IterableStreamSource([tone], content_type="audio/wav"),
    )

    class Brain:
        def open_stream(self, token: str) -> Any:
            return reg.open(token)

    app = create_app(WebConfig(brain=Brain()))

    async def get(path: str, query: bytes = b"") -> tuple[int, dict[bytes, bytes], bytes]:
        sent: list[dict[str, Any]] = []
        scope = {"type": "http", "method": "GET", "path": path, "query_string": query, "headers": []}

        asked = 0

        async def receive() -> dict[str, Any]:
            nonlocal asked
            asked += 1
            if asked > 1:  # as a real server: after the request it answers again only when the listener has gone
                await asyncio.Event().wait()
            return {"type": "http.request", "body": b""}

        async def send(ev: dict[str, Any]) -> None:
            sent.append(ev)

        await app(scope, receive, send)
        start = next(e for e in sent if e["type"] == "http.response.start")
        body = b"".join(e.get("body", b"") for e in sent if e["type"] == "http.response.body")
        return start["status"], dict(start["headers"]), body

    status, headers, body = await get(grant.path)
    assert status == 200
    assert headers[b"content-type"] == b"audio/wav"
    assert headers[b"cache-control"] == b"no-store"
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert body == tone

    # Wrong token -> 404.
    s_bad, _, b_bad = await get("/stream/" + "z" * 32)
    assert s_bad == 404 and b_bad == b"not found"

    # Query string -> 400.
    s_qs, _, _ = await get(grant.path, query=b"token=leak")
    assert s_qs == 400

    # Revoked token -> 404.
    reg.revoke_session("s-web")
    s_rev, _, _ = await get(grant.path)
    assert s_rev == 404
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}


# ------------------------------------------------------------------ What a listener would notice


def test_a_long_stream_is_not_decoded_ahead_and_a_pause_keeps_the_place() -> None:
    events: list[tuple[str, float]] = []
    sink = CollectingSink(sample_rate=48000)
    player = StreamPlayer(sink, on_state=lambda _i, st, pos, _v, _d: events.append((st, pos or 0.0)))
    try:
        queue = player.start("st-1", content_type="audio/wav")
        assert events == []  # it does not play before there is sound
        queue.push(_sine_wav(440.0, duration_s=20.0))
        _wait_until(lambda: bool(events))
        time.sleep(0.3)
        assert events[0][0] == "playing" and len(sink.pcm) < 2 * 48000 * 1.2  # about a second of twenty
        player.pause()
        held = len(sink.pcm)
        assert events[-1][0] == "paused" and events[-1][1] <= held / (2 * 48000) - 0.2  # heard, not handed over
        time.sleep(0.2)
        assert len(sink.pcm) == held
        player.resume()
        _wait_until(lambda: len(sink.pcm) > held)
    finally:
        player.close()


@in_a_loop
async def test_a_device_that_fetches_the_sound_itself_reports_how_long_it_has_played() -> None:
    brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "kitchen-voice", "T", stream_url="http://192.0.2.10:8765"), "tok")  # an address the device can reach
    told: list[str] = []
    brain.set_stream_url_handlers(lambda _i, url, *_a: told.append(url), lambda _i, action, _v: told.append(action))
    client = brain._client_for("rina")
    said: list[tuple[str, float | None]] = []
    client.report_stream_state = lambda _i, state, pos=None, _v=None, _d=None: said.append((state, pos))  # type: ignore[method-assign]
    assert client._dispatch_server_msg({"type": "stream.play", "stream_id": "st-1", "url": "/stream/" + "a" * 32, "kind": "audiobook", "title": "B"})
    assert told == ["http://192.0.2.10:8765/stream/" + "a" * 32] and said == []  # not before the device says so
    brain.stream_url_state("ended")  # it was idle before
    brain.stream_url_state("playing")
    await asyncio.sleep(0.2)
    brain.stream_url_state("paused")
    await asyncio.sleep(0.2)
    brain.stream_url_state("playing")
    brain.stream_url_state("ended")
    assert [s for s, _ in said] == ["playing", "paused", "playing", "ended"]
    assert said[1][1] is not None and 0.15 < said[1][1] < 0.35 and said[3][1] is not None and said[3][1] < 0.35
    await brain.close()
