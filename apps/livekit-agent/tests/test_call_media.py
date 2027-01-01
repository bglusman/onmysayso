"""A book in a call, the whole way: the real core, a made-up book server and speech server, and the samples the call is sent."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
from core_fixture import GW_DEVICE_ID, GW_TOKEN, CoreProcess, _QuietHTTPServer, wait_until
from onmysayso_client.core_brain import CoreBrain
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import access_for
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event

from livekit_agent.config import CoreConfig
from livekit_agent import room_agent  # noqa: F401 - loaded with the file: the libraries behind it set loggers and warning filters
from livekit_agent.lk_transport import CallStream, LiveKitTransport

RINA = "@alice:example.org"  # the adult of the made-up core
RATE = 24000
FIRST, SECOND = 440.0, 880.0  # what the made-up book sounds like before and after its middle
SPOKEN = 660.0  # and the voice that reads an ebook


def tone(hz: float, seconds: float, rate: int = RATE) -> np.ndarray:
    return (np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate) * 12000).astype("<i2")


def pitch(pcm: bytes) -> float:
    x = np.frombuffer(pcm, "<i2").astype(float)
    return float(np.fft.rfftfreq(len(x), 1 / RATE)[int(np.argmax(np.abs(np.fft.rfft(x))))])


def m4b(seconds: float) -> bytes:
    """Half in one tone and half in another, with the index at the end as recorders write it."""
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as file:
        stream = file.add_stream("aac", rate=RATE, layout="mono")
        x = np.concatenate([tone(FIRST, seconds / 2), tone(SECOND, seconds / 2)])
        for i in range(0, len(x), 1024):
            frame = av.AudioFrame.from_ndarray(x[i:i + 1024].reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = RATE
            file.mux(stream.encode(frame))
        file.mux(stream.encode(None))
    data = out.getvalue()
    assert data.index(b"moov") > data.index(b"mdat")
    return data


class BookServer:
    """As much of Audiobookshelf as a listener needs."""

    def __init__(self, seconds: float, at: float) -> None:
        self.audio, self.seconds, self.at = m4b(seconds), seconds, at
        self.saved: list[float] = []
        self.ranges: list[str] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None: ...

            def _json(self, body: Any) -> None:
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                assert self.headers["Authorization"] == "Bearer SECRET_BOOK_TOKEN"
                if self.path.startswith("/public/session/"):
                    owner.ranges.append(self.headers["Range"])
                    a, b = map(int, re.findall(r"\d+", self.headers["Range"]))
                    part = owner.audio[a:b + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{a + len(part) - 1}/{len(owner.audio)}")
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                    return
                book = {"id": "book1", "mediaType": "book", "media": {"metadata": {"title": "The Quiet Harbour", "authorName": "I. Sund"},
                                                                    "duration": owner.seconds}}
                wanted = "harbour" in self.path.lower()
                self._json({"book": [{"libraryItem": book}] if wanted else [], "results": [book], "total": 1, "libraryItems": []})

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._json({"id": "sess1", "currentTime": owner.saved[-1] if owner.saved else owner.at, "duration": owner.seconds,
                            "displayTitle": "The Quiet Harbour",
                            "audioTracks": [{"index": 1, "startOffset": 0, "duration": owner.seconds, "contentUrl": "/api/items/book1/file/9"}]})

            def do_PATCH(self) -> None:
                owner.saved.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["currentTime"])
                self._json({})

        self._srv = _QuietHTTPServer(Handler, self)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class Line:
    """The call's end of LiveKit: keeps what it is sent, and takes it no faster than it can be heard."""

    def __init__(self, _rate: int, _channels: int) -> None:
        self.sent, self._until = bytearray(), 0.0

    @property
    def queued_duration(self) -> float:
        return max(0.0, self._until - asyncio.get_running_loop().time())

    async def capture_frame(self, frame: Any) -> None:
        self.sent += bytes(frame.data)
        self._until = max(self._until, asyncio.get_running_loop().time()) + frame.samples_per_channel / frame.sample_rate

    async def wait_for_playout(self) -> None:
        while self.queued_duration > 0:  # noqa: ASYNC110 - as LiveKit: until nothing is waiting, whoever sent it
            await asyncio.sleep(0.005)

    def clear_queue(self) -> None:
        self._until = 0.0

    async def aclose(self) -> None: ...


async def in_call(core: CoreProcess) -> tuple[CoreBrain, LiveKitTransport, Any]:
    room = SimpleNamespace(remote_participants={}, on=lambda *_a: None, off=lambda *_a: None,
                           local_participant=SimpleNamespace(publish_track=lambda *_a: asyncio.sleep(0)))
    transport = LiveKitTransport(room, lambda _i: asyncio.sleep(0), agent_identity="agent", playback_rate=RATE,
                                 audio_source=Line, make_track=lambda _n, _s: None)
    await transport.join()
    brain = CoreBrain(CoreConfig(url=core.ws_url, device_id=GW_DEVICE_ID, token_env="T", voice_check="off", turn_timeout_s=15.0), GW_TOKEN,
                      room="!call:example.org")
    brain.set_stream_sink(CallStream(transport, RATE))
    return brain, transport, transport._source


ACCESS = dataclasses.replace(access_for(Tier.ADULT, None), person=RINA)
MEDIA = {"speakers": {"living room": "media_player.living"}, "default_room": "living room"}


async def test_an_audiobook_plays_in_the_call_from_its_place_and_the_place_is_kept(tmp_path: Path) -> None:
    server = BookServer(seconds=40.0, at=25.0)
    core = CoreProcess(tmp_path, env={"BOOK_TOKEN": "SECRET_BOOK_TOKEN"}, media={
        **MEDIA, "audiobookshelf": {"enabled": True, "url": server.url, "token_env": "BOOK_TOKEN", "library_id": "lib"}})
    core.llm.calls = [("harbour", "media", {"action": "play", "kind": "audiobook", "query": "The Quiet Harbour"}),
                      ("pause", "media", {"action": "pause"}), ("carry on", "media", {"action": "resume"}),
                      ("enough", "media", {"action": "stop"})]
    core.start()
    brain, transport, line = await in_call(core)
    try:
        await brain.reply("play The Quiet Harbour on the device I'm talking to you on", [], ACCESS)
        await wait_until(lambda: len(line.sent) > RATE * 2, 10)  # a second of it
        sound = bytes(line.sent)
        assert abs(pitch(sound[RATE // 2:]) - SECOND) < 5  # from its place, which is in the second half
        assert core.ha.requests == []  # and not in the living room
        # A reply is heard over it, to its end, and the book goes on.
        before = len(line.sent)
        await transport.play(tone(SPOKEN, 0.5).tobytes(), RATE)
        await asyncio.wait_for(transport.drain(), 3)
        assert abs(pitch(bytes(line.sent[before:before + RATE])) - SPOKEN) < 5
        await wait_until(lambda: len(line.sent) > before + 2 * RATE, 5)
        await brain.reply("pause that", [], ACCESS)
        await asyncio.sleep(0.3)
        quiet = len(line.sent)
        await asyncio.sleep(0.4)
        assert len(line.sent) == quiet
        await wait_until(lambda: bool(server.saved), 5)
        assert 26.0 < server.saved[-1] < 32.0  # what was heard, not what was decoded in advance
        await brain.reply("carry on", [], ACCESS)
        await wait_until(lambda: len(line.sent) > quiet, 5)
        await brain.reply("that is enough", [], ACCESS)
        await asyncio.sleep(0.3)
        quiet = len(line.sent)
        await asyncio.sleep(0.3)
        assert len(line.sent) == quiet
        assert all("SECRET" not in json.dumps(r) and server.url not in json.dumps(r) for r in core.llm.requests)
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        server.stop()


async def test_a_book_that_cannot_be_fetched_is_not_said_to_play(tmp_path: Path) -> None:
    server = BookServer(seconds=4.0, at=0.0)
    server.audio = b"this is no sound at all" * 100
    core = CoreProcess(tmp_path, env={"BOOK_TOKEN": "SECRET_BOOK_TOKEN"}, media={
        **MEDIA, "audiobookshelf": {"enabled": True, "url": server.url, "token_env": "BOOK_TOKEN", "library_id": "lib"}})
    core.llm.calls = [("harbour", "media", {"action": "play", "kind": "audiobook", "query": "The Quiet Harbour"})]
    core.start()
    brain, transport, line = await in_call(core)
    try:
        said = await brain.reply("play the audiobook The Quiet Harbour", [], ACCESS)
        assert "couldn't get it to play on this call" in said and not line.sent
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        server.stop()


def epub(path: Path, title: str, author: str) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="b.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("b.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                   f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:creator>{author}</dc:creator></metadata>'
                   '<manifest><item id="c" href="c.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>')
        z.writestr("c.xhtml", '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><h1>One</h1>'
                   '<p>The tide turned. Bells rang far away. Nobody came. The lamp went out.</p></body></html>')


async def test_an_ebook_without_an_audiobook_is_offered_and_read_aloud_in_the_call(tmp_path: Path) -> None:
    read: list[str] = []

    async def speak(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        event = await async_read_event(reader)
        assert event is not None
        read.append(event.data["text"])
        await async_write_event(AudioStart(rate=RATE, width=2, channels=1).event(), writer)
        await async_write_event(AudioChunk(rate=RATE, width=2, channels=1, audio=tone(SPOKEN, 0.8).tobytes()).event(), writer)
        await async_write_event(AudioStop().event(), writer)
        writer.close()

    voice = await asyncio.start_server(speak, "127.0.0.1", 0)
    (tmp_path / "books").mkdir()
    epub(tmp_path / "books" / "a.epub", "Harbour Lights", "Ida Sund")
    core = CoreProcess(tmp_path, media={
        **MEDIA, "ebooks": {"folder": str(tmp_path / "books"), "tts": {"host": "127.0.0.1", "port": voice.sockets[0].getsockname()[1]}}})
    core.llm.calls = [("harbour lights", "media", {"action": "play", "kind": "music", "query": "Harbour Lights by Ida Sund"})]
    core.start()
    brain, transport, line = await in_call(core)
    try:
        said = await brain.reply("Can you play Harbour Lights by Ida Sund?", [], ACCESS)
        assert "Harbour Lights as an ebook. Shall I read it to you?" in said and read == []
        await brain.reply("yes", [], ACCESS)
        await wait_until(lambda: len(line.sent) > 3 * RATE * 2, 15)
        assert abs(pitch(bytes(line.sent[RATE:3 * RATE])) - SPOKEN) < 5
        assert read[:2] == ["One", "The tide turned."] and core.ha.requests == []
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        voice.close()


@pytest.mark.parametrize("ebooks", [{"folder": "/x"}, {"tts": {"host": "h", "port": 1}}, {"folder": "/x", "tts": {"host": "h", "port": 0}},
                                    {"folder": "/x", "tts": {"host": "h", "port": 1}, "voice": ""}, {"folder": "/x", "tts": {"host": "h", "port": 1}, "speed": 2}])
def test_a_half_written_ebooks_section_is_refused(tmp_path: Path, ebooks: dict[str, Any]) -> None:
    core = CoreProcess(tmp_path, media={**MEDIA, "ebooks": ebooks})
    try:
        with pytest.raises(RuntimeError, match="exited early"):
            core.start()
    finally:
        core.stop()


async def test_a_reply_ends_while_a_book_goes_on_under_it() -> None:
    """The book must not fill the queue again and again while the end of the reply waits for it to be empty."""

    class Slow(Line):
        async def wait_for_playout(self) -> None:  # as on a busy machine: notices an empty queue only if it stays empty for a moment
            while asyncio.get_running_loop().time() < self._until + 0.05:  # noqa: ASYNC110
                await asyncio.sleep(0.005)

    room = SimpleNamespace(remote_participants={}, on=lambda *_a: None, off=lambda *_a: None,
                           local_participant=SimpleNamespace(publish_track=lambda *_a: asyncio.sleep(0)))
    transport = LiveKitTransport(room, lambda _i: asyncio.sleep(0), agent_identity="agent", playback_rate=RATE,
                                 audio_source=Slow, make_track=lambda _n, _s: None)
    await transport.join()
    try:
        transport.queue_stream(tone(SECOND, 20.0).tobytes())
        await transport.play(tone(SPOKEN, 0.3).tobytes(), RATE)
        await asyncio.wait_for(transport.drain(), 5)
        before = len(transport._source.sent)
        await wait_until(lambda: len(transport._source.sent) > before + RATE, 5)  # and the book goes on
    finally:
        await transport.leave()


async def test_a_matrix_call_can_be_played_into_before_its_core_starts():
    from test_matrix import FakeHomeserver, StubCore, serve, session_for

    seen = []

    class PlayingCore(StubCore):
        def __init__(self):
            super().__init__()
            self._brain = SimpleNamespace(set_stream_sink=seen.append)

        async def run(self, transport):
            seen.append("run")
            await transport.join()

    hs = FakeHomeserver()
    async with serve(hs) as url:
        session, _, _, _, client = session_for(url, hs, allow_unencrypted_rooms=True)
        session._build_core = lambda _cfg, **_: PlayingCore()
        await asyncio.wait_for(session.run(), 5)
        await client.close()
    assert [type(x).__name__ for x in seen] == ["CallStream", "str"]  # the sink first: a core connected without one cannot play
