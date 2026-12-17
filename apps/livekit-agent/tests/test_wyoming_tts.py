import pytest
from lkhelpers import FakeClient
from livekit.agents import APIConnectionError, APIConnectOptions
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.tts import Synthesize

from livekit_agent.wyoming_tts import WyomingTTS

RATE = 24000
ONCE = APIConnectOptions(max_retry=0)


def start(rate=RATE):
    return AudioStart(rate=rate, width=2, channels=1).event()


def chunk(n=2400):
    return AudioChunk(rate=RATE, width=2, channels=1, audio=b"\x01\x00" * n).event()


def make(replies, fail=None):
    client = FakeClient(replies, fail)
    return WyomingTTS("192.0.2.20", 10210, voice="librarian", client_factory=lambda h, p: client), client


async def test_synthesize_requests_the_voice_and_yields_all_audio():
    tts, client = make([start(), chunk(), chunk(), AudioStop().event()])
    frames = [a async for a in tts.synthesize("hello", conn_options=ONCE)]
    s = Synthesize.from_event(client.sent[0])
    assert s.text == "hello" and s.voice.name == "librarian"
    assert sum(f.frame.samples_per_channel for f in frames) >= 4800  # the emitter may pad the last frame
    assert tts.sample_rate == RATE


async def test_sample_rate_mismatch_is_a_clear_error():
    tts, _ = make([start(rate=22050), chunk(), AudioStop().event()])
    with pytest.raises(APIConnectionError, match=r"22050 Hz.*sample_rate"):
        [a async for a in tts.synthesize("hello", conn_options=ONCE)]


async def test_server_error_event_is_surfaced():
    tts, _ = make([Error(text="no such voice").event()])
    with pytest.raises(APIConnectionError, match="no such voice"):
        [a async for a in tts.synthesize("hello", conn_options=ONCE)]


async def test_truncated_stream_is_an_error():
    tts, _ = make([start(), chunk()])
    with pytest.raises(APIConnectionError, match="AudioStop"):
        [a async for a in tts.synthesize("hello", conn_options=ONCE)]


async def test_connection_refused_is_an_api_connection_error():
    tts, _ = make([], fail=ConnectionRefusedError())
    with pytest.raises(APIConnectionError, match="ConnectionRefusedError"):
        [a async for a in tts.synthesize("hello", conn_options=ONCE)]


class _Stalled:
    """A TTS host that accepts the connection and never answers."""
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def write_event(self, event):
        pass

    async def read_event(self):
        import asyncio
        await asyncio.sleep(3600)


class _NeverConnects(_Stalled):
    async def __aenter__(self):
        import asyncio
        await asyncio.sleep(3600)


@pytest.mark.parametrize("client", [_Stalled, _NeverConnects])
async def test_given_a_stalled_tts_host_when_synthesizing_then_it_fails_with_a_connection_error_not_a_hang(client):
    tts = WyomingTTS("192.0.2.20", 10210, timeout=0.05, client_factory=lambda h, p: client())
    with pytest.raises(APIConnectionError, match="timed out"):
        [a async for a in tts.synthesize("hello", conn_options=ONCE)]
