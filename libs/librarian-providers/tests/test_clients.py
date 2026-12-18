import asyncio
import json
import socket

import numpy as np
import soundfile as sf

from librarian_providers import duplexjev, gemini_live, local


def test_studio_key_reads_env_and_treats_empty_as_missing(monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "")
    assert local.studio_key() is None
    monkeypatch.setenv("OMLX_API_KEY", "k")
    assert local.studio_key() == "k"


def test_tcp_reachable_true_for_a_listener_false_for_a_closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert local.tcp_reachable(f"http://127.0.0.1:{s.getsockname()[1]}", timeout=0.5)
    assert local.tcp_reachable("http://127.0.0.1:9", timeout=0.2) is False


def test_gemini_session_sends_realtime_audio_and_end():
    class WS:
        sent: list[str] = []  # noqa: RUF012 - class-level state of a test double, read by the test

        async def send(self, m):
            self.sent.append(m)

    ws = WS()
    s = gemini_live.Session(ws)
    asyncio.run(s.audio(b"\x00\x01"))
    asyncio.run(s.end())
    a, e = (json.loads(m)["realtimeInput"] for m in ws.sent)
    assert a["audio"]["mimeType"] == "audio/pcm;rate=16000" and a["audio"]["data"] == "AAE="
    assert e == {"audioStreamEnd": True}


def test_duplexjev_wav_bytes_round_trips(tmp_path):
    x = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    p = tmp_path / "x.wav"
    p.write_bytes(duplexjev.wav_bytes(x))
    y, sr = sf.read(p, dtype="float32")
    assert sr == 16000 and len(y) == 1600 and np.allclose(x, y, atol=1e-3)
