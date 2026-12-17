import numpy as np
import pytest
from lkhelpers import FakeClient
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk

from livekit_agent.wyoming_stt import WyomingSTT, to_wire_pcm


def frame(rate=16000, ch=1, n=1600, value=1000):
    pcm = np.full(n * ch, value, dtype="<i2")
    return rtc.AudioFrame(pcm.tobytes(), rate, ch, n)


def make(client):
    return WyomingSTT("192.0.2.20", 10300, language="en", client_factory=lambda h, p: client)


async def test_sends_transcribe_audio_then_returns_the_transcript():
    client = FakeClient([Transcript(text=" hello there ").event()])
    ev = await make(client)._recognize_impl([frame(n=4000)], conn_options=APIConnectOptions())
    kinds = [e.type for e in client.sent]
    assert kinds[0] == "transcribe" and kinds[1] == "audio-start" and kinds[-1] == "audio-stop"
    chunks = [AudioChunk.from_event(e) for e in client.sent if AudioChunk.is_type(e.type)]
    assert len(chunks) == 3 and sum(len(c.audio) for c in chunks) == 8000  # 4000 samples, 100 ms chunks
    assert ev.alternatives[0].text == "hello there"


async def test_uses_the_requested_language():
    client = FakeClient([Transcript(text="x").event()])
    await make(client)._recognize_impl([frame()], language="fr", conn_options=APIConnectOptions())
    assert Transcribe.from_event(client.sent[0]).language == "fr"


async def test_connection_failure_is_an_api_connection_error():
    client = FakeClient([], fail=ConnectionRefusedError())
    with pytest.raises(APIConnectionError, match="ConnectionRefusedError"):
        await make(client)._recognize_impl([frame()], conn_options=APIConnectOptions())


async def test_server_closing_without_a_transcript_is_an_error():
    with pytest.raises(APIConnectionError):
        await make(FakeClient([]))._recognize_impl([frame()], conn_options=APIConnectOptions())


def test_stereo_48k_becomes_mono_16k():
    out = to_wire_pcm(frame(rate=48000, ch=2, n=4800))
    assert abs(len(out) // 2 - 1600) <= 160


def test_16k_mono_passes_through_unchanged():
    f = frame()
    assert to_wire_pcm(f) == bytes(f.data)
