"""A fake ESPHome voice device: the state machine of the real firmware (voice_assistant.cpp, ESPHome 2025.6), in place of ``APIClient``.

It fetches replies over real HTTP and "plays" them faster than real time (``speed``)."""

from __future__ import annotations

import asyncio
import bisect
import io
import time
from collections.abc import Callable
from types import SimpleNamespace as NS

import numpy as np
import soundfile
from aioesphomeapi import (
    MediaPlayerEntityState,
    MediaPlayerFormatPurpose as For,
    MediaPlayerInfo,
    MediaPlayerState,
    MediaPlayerSupportedFormat as Format,
    SwitchInfo,
    SwitchState,
    VoiceAssistantEventType as Ev,
)

from esphome_satellite.config import Config, parse_config

ACCOUNT = "kitchen-voice"


def noise(seconds: float, level: float = 0.2, rate: int = 16000) -> bytes:
    return (np.random.default_rng(1).uniform(-1, 1, int(seconds * rate)) * level * 32767).astype("<i2").tobytes()


def config(**sections) -> Config:
    raw = {
        "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
        "room": {"name": "kitchen", "kind": "private", "account": ACCOUNT},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "kitchen-voice", "token_env": "ESP_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 1}, "tts": {"host": "127.0.0.1", "port": 2},
        "listening": {"listen_s": 0.6},
    }
    if "wake_words" in sections:
        del raw["device"]["wake_word"]
    for name, values in sections.items():
        raw[name] = {**raw.get(name, {}), **values}
    return parse_config(raw)


class FakeDevice:
    """One device; ``client`` is what the code under test gets each time it connects."""

    def __init__(self, *, speed: float = 4.0, busy: bool = False, fetches: bool = True, satellite1: bool = False,
                 project: str = "") -> None:
        """``satellite1``: that firmware's names, and its player, which has no WAV decoder. ``project``: what its firmware is called."""
        self.satellite1, self.project = satellite1, project
        self.speed, self.busy, self.fetches = speed, busy, fetches
        self.state, self.go_on = "IDLE", False
        self.events: list[Ev] = []
        self.heard: list[bytes] = []  # the sound of each reply
        self.urls: list[str] = []
        self.words = ["hey_jarvis"]
        self.connects = self.runs = 0
        self._play: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()

    def client(self, host, port, password, *, noise_psk=None, client_info="") -> FakeDevice:
        self.asked_for = host
        return self

    async def connect(self, *, on_stop, login) -> None:
        self.connects += 1
        self._gone = on_stop

    async def disconnect(self, force: bool = False) -> None:
        self.state = "IDLE"

    async def device_info(self):
        return NS(name="fake-voice", project_name=self.project)

    async def list_entities_services(self):
        if self.satellite1:
            formats = [Format("flac", 48000, 1, For.ANNOUNCEMENT), Format("flac", 48000, 2, For.DEFAULT)]
            return [SwitchInfo(key=3, object_id="wake_sound", name="Wake sound"),
                    MediaPlayerInfo(key=1, object_id="media_player", name="Media Player", supported_formats=formats),
                    SwitchInfo(key=2, object_id="mute_microphones", name="Mute Microphones")], []
        return [MediaPlayerInfo(key=1, object_id="media_player", name="Media Player"),
                SwitchInfo(key=2, object_id="mute", name="Mute")], []

    def subscribe_states(self, cb) -> None:
        self._tell_state = cb
        cb(SwitchState(key=2, state=False))

    def subscribe_logs(self, cb, log_level) -> None:
        self._log = cb

    def subscribe_voice_assistant(self, *, handle_start, handle_stop, handle_audio, handle_announcement_finished):
        if self.busy:
            self._log(NS(message=b"[E][voice_assistant]: Multiple API Clients attempting to connect to Voice Assistant"))
            return
        self._start, self._stop, self._audio, self._finished = handle_start, handle_stop, handle_audio, handle_announcement_finished

    async def get_voice_assistant_configuration(self, timeout):  # noqa: ASYNC109 - the real client's signature
        if self.busy:
            return NS(available_wake_words=[], active_wake_words=[])  # it tells only the client that holds the voice channel
        return NS(available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu"), NS(id="hey_jarvis", wake_word="Hey Jarvis")], active_wake_words=self.words)

    async def set_voice_assistant_configuration(self, words) -> None:
        self.words = words

    # -- the person ------------------------------------------------------------------------------------------------------
    async def wake(self, phrase: str | None = "Okay Nabu") -> None:
        assert self.state == "IDLE", self.state
        self.state = "STARTING_PIPELINE"
        self.runs += 1
        port = await self._start("", 0, None, phrase)
        assert port in (0, None)
        self.state = "IDLE" if port is None else "STREAMING_MICROPHONE"  # None: the server refused the run

    async def say(self, pcm: bytes) -> None:
        """Speech, then silence for as long as the microphone stays open (1.5 s at most), 32 ms at a time."""
        await self.hear(pcm + bytes(48000))

    async def hear(self, pcm: bytes, pace_s: float = 0.001) -> None:
        for i in range(0, len(pcm), 1024):
            if self.state != "STREAMING_MICROPHONE":
                return
            await self._audio(pcm[i:i + 1024].ljust(1024, b"\0"))
            await asyncio.sleep(pace_s)

    async def button(self) -> None:
        """``request_stop``."""
        self.go_on = False
        if self.state == "STREAMING_MICROPHONE":
            self.state = "IDLE"
            await self._stop(True)
        elif self.state == "AWAITING_RESPONSE":
            await self._stop(True)
        elif self.state == "STREAMING_RESPONSE":
            self._stopping.set()

    async def drop(self) -> None:
        self.state = "IDLE"
        await self._gone(False)

    # -- the server ------------------------------------------------------------------------------------------------------
    def send_voice_assistant_event(self, kind: Ev, data: dict[str, str] | None) -> None:
        self.events.append(kind)
        data = data or {}
        if kind is Ev.VOICE_ASSISTANT_STT_VAD_END:
            self.state = "AWAITING_RESPONSE"
        elif kind is Ev.VOICE_ASSISTANT_INTENT_END:
            self.go_on = data.get("continue_conversation") == "1"
        elif kind is Ev.VOICE_ASSISTANT_TTS_END:
            self._respond(data["url"])
        elif kind is Ev.VOICE_ASSISTANT_RUN_END and self.state in ("STARTING_PIPELINE", "STREAMING_MICROPHONE", "AWAITING_RESPONSE"):
            self.state = "IDLE"

    async def send_voice_assistant_announcement_await_response(self, url, timeout, text, *, start_conversation) -> None:  # noqa: ASYNC109 - the real client's signature
        self.go_on = start_conversation
        self._respond(url)

    def media_player_command(self, key, *, command=None, media_url=None, announcement) -> None:
        assert (key, announcement) == (1, True)
        if media_url is None:
            self._stopping.set()
            return
        self.urls.append(media_url)  # its voice assistant knows nothing of this one: its state stays, and so does its microphone
        self._stopping.clear()
        self._play = asyncio.create_task(self._sound(media_url))

    def _respond(self, url: str) -> None:
        self.state = "STREAMING_RESPONSE"
        self.urls.append(url)
        self._stopping.clear()
        self._play = asyncio.create_task(self._playback(url))

    def _player(self, state: MediaPlayerState) -> None:
        self._tell_state(MediaPlayerEntityState(key=1, state=state))

    async def _sound(self, url: str) -> None:
        if self.fetches:
            self._player(MediaPlayerState.ANNOUNCING)
            stop = asyncio.create_task(self._stopping.wait())
            body = asyncio.create_task(self._fetch(url))
            await asyncio.wait({stop, body}, return_when=asyncio.FIRST_COMPLETED)
            for t in (stop, body):
                t.cancel()
            await asyncio.gather(stop, body, return_exceptions=True)
            self._player(MediaPlayerState.IDLE)
        else:
            await asyncio.sleep(0.05)  # the firmware's own time-out, which it also reports as "finished"

    async def _playback(self, url: str) -> None:
        await self._sound(url)
        self.state = "IDLE"
        await self._finished(NS(success=True))
        if self.go_on and self.state == "IDLE":
            self.go_on = False
            await self.wake(None)

    async def _fetch(self, url: str) -> None:
        status, got, kind = await fetch(url, lambda n: asyncio.sleep(n / 48000 / self.speed))
        assert self.satellite1 == (kind == "audio/flac")
        if self.satellite1:
            assert url.endswith(".flac"), "this device cannot play a WAV"
            self.heard.append(from_flac(got)[0])
            return
        assert status == 200 and got[:4] == b"RIFF" and got[40:44] == bytes(4)  # length unknown: it plays to the end
        self.heard.append(got[44:])


def from_flac(data: bytes) -> tuple[bytes, int]:
    """Its sound and rate. It must not state its length (36 bits in its header). This reader fails on one that is too long, so the
    right one is searched for."""
    assert data[:4] == b"fLaC" and not data[21] & 15 and data[22:26] == bytes(4)
    rate = int.from_bytes(data[18:21]) >> 4

    def first(n: int) -> bytes | None:
        try:
            with soundfile.SoundFile(io.BytesIO(data[:22] + n.to_bytes(4) + data[26:])) as f:
                got = f.read(n, dtype="int16")
        except soundfile.LibsndfileError:
            return None
        return got.astype("<i2").tobytes() if len(got) == n else None

    n = bisect.bisect_left(range(1, 60 * rate), True, key=lambda n: first(n) is None)
    return first(n) or b"", rate


async def fetch(url: str, pace: Callable = lambda n: asyncio.sleep(0)) -> tuple[int, bytes, str]:
    where, path = url.removeprefix("http://").split("/", 1)
    host, port = where.rsplit(":", 1)
    r, w = await asyncio.open_connection(host, int(port))
    try:
        w.write(f"GET /{path} HTTP/1.1\r\nHost: {where}\r\n\r\n".encode())
        head = (await r.readuntil(b"\r\n\r\n")).decode()
        status = int(head.split()[1])
        kind = head.partition("Content-Type: ")[2].partition("\r\n")[0]
        got = b""
        while status == 200 and (n := int(await r.readline(), 16)):
            got += await r.readexactly(n)
            await r.readexactly(2)
            await pace(n)
        return status, got, kind
    finally:
        w.close()


class Stt:
    def __init__(self, *texts: str) -> None:
        self.texts, self.heard = list(texts), []

    async def transcribe(self, pcm: bytes) -> str:
        self.heard.append(pcm)
        return self.texts.pop(0) if self.texts else ""


class Tts:
    sample_rate = 24000

    def __init__(self, seconds: float = 0.5) -> None:
        self.said: list[str] = []
        self.pcm = noise(seconds, rate=self.sample_rate)

    async def synthesize_pcm(self, text: str):
        self.said.append(text)
        for i in range(0, len(self.pcm), 4800):
            yield self.pcm[i:i + 4800]


class Brain:
    def __init__(self, reply: str = "Here is the answer.", wait_s: float = 0.0) -> None:
        self.answer, self.wait_s, self.asked, self.access = reply, wait_s, [], []
        self.sink = None

    def set_notify_sink(self, sink) -> None:
        self.sink = sink or self.sink

    async def reply(self, text, history, access):
        self.asked.append(text)
        self.access.append(access)
        await asyncio.sleep(self.wait_s)
        return self.answer


async def until(pred: Callable[[], bool], within_s: float = 30.0) -> None:  # long only where it fails: a busy CI machine took more than eight
    end = time.monotonic() + within_s
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("timed out waiting for a condition")
        await asyncio.sleep(0.005)
