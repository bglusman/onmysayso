"""A fake room: each device of it plays the part of the hardware, and the microphone can hear the speaker.

Under ``SimulatedTime`` (a test module sets ``SIMULATED_TIME = True``) the room and everything that listens to it share one
made-up clock, so a busy machine makes a test slower but never changes what it hears. Otherwise, one thread per device plays
in real time."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

import numpy as np

from onmysayso_voice.transport import EnergyVad
from onmysayso_voice.transport.fake import SimulatedTime
from local_satellite.audio_io import BLOCK_MS, DeviceInfo
from local_satellite.config import Config, parse_config

ACCOUNT = "office-owner"
WAKE_LEVEL, SPEECH_LEVEL = 0.8, 0.2  # the fake wake detector fires on loud audio, so a test can "say" the wake phrase


def noise(seconds: float, level: float, rate: int = 16000, seed: int = 1) -> np.ndarray:
    return (np.random.default_rng(seed).uniform(-1, 1, int(seconds * rate)) * level * 32767).astype("<i2")


def config(**sections) -> Config:
    raw = {
        "device": {"input": "Desk Mic", "output": "Desk Speaker"},
        "room": {"name": "office", "kind": "private", "account": ACCOUNT},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "office-satellite", "token_env": "SAT_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 1}, "tts": {"host": "127.0.0.1", "port": 2},
    }
    for name, values in sections.items():
        raw[name] = {**raw.get(name, {}), **values}
    return parse_config(raw)


class _SimStream:
    """A device on the loop's own timers."""

    latency_s = 0.01

    def __init__(self, room: FakeRoom, name: str, tick: Callable[[], None]) -> None:
        self._room, self._name, self._tick = room, name, tick
        self._loop = asyncio.get_running_loop()
        self._due = self._loop.time()
        self._next: asyncio.TimerHandle | None = self._loop.call_soon(self._run)

    def _run(self) -> None:
        if self._name not in self._room.plugged:
            self._next = None
            return
        self._tick()
        self._due += BLOCK_MS / 1000
        self._next = self._loop.call_at(self._due, self._run)

    @property
    def active(self) -> bool:
        return self._next is not None

    def close(self) -> None:
        if self._next is not None:
            self._next.cancel()
            self._next = None


def _stream(room: FakeRoom, name: str, tick: Callable[[], None]) -> _SimStream | _Stream:
    try:
        simulated = isinstance(asyncio.get_running_loop(), SimulatedTime)
    except RuntimeError:  # opened from a device worker's thread
        simulated = False
    return (_SimStream if simulated else _Stream)(room, name, tick)


class _Stream:
    latency_s = 0.01

    def __init__(self, room: FakeRoom, name: str, tick: Callable[[], None]) -> None:
        self._room, self._name, self._tick = room, name, tick
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set() and self._name in self._room.plugged:
            self._tick()
            due += BLOCK_MS / 1000
            time.sleep(max(0.0, due - time.monotonic()))

    @property
    def active(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1)


class FakeRoom:
    """The ``Backend``. ``speak`` puts samples in front of the microphone; ``played`` is what came out of the speaker."""

    def __init__(self, *, mic_rate: int = 48000, speaker_rate: int = 48000, echo: float = 0.0) -> None:
        self.rates = {"Desk Mic": mic_rate, "Desk Speaker": speaker_rate}
        self.plugged = {"Desk Mic", "Desk Speaker"}
        self.order = ["Desk Mic", "Desk Speaker"]
        self.echo, self.open_mics, self.mic_opens = echo, 0, 0
        self._lock = threading.Lock()
        self._said = np.zeros(0, np.float32)
        self._in_air = np.zeros(0, np.float32)  # speaker sound on its way to the microphone, at the mic's rate
        self.played = np.zeros(0, np.float32)
        self.play_log: list[tuple[float, bool]] = []  # (time, was it sound)

    def devices(self) -> list[DeviceInfo]:
        return [DeviceInfo(i, n, int("Mic" in n), 2 * int("Speaker" in n), self.rates[n]) for i, n in enumerate(self.order)
                if n in self.plugged]

    def speak(self, pcm16k: np.ndarray) -> None:
        import soxr
        x = soxr.resample(pcm16k.astype(np.float32) / 32768, 16000, self.rates["Desk Mic"])
        with self._lock:
            self._said = np.concatenate([self._said, x])

    @property
    def said_all(self) -> bool:
        return not len(self._said)

    def open_input(self, dev, on_audio):
        n = dev.rate * BLOCK_MS // 1000
        self.mic_opens += 1

        def tick() -> None:
            with self._lock:
                x = np.zeros(n, np.float32)
                for src in ("_said", "_in_air"):
                    buf = getattr(self, src)
                    x[:min(n, len(buf))] += buf[:n]
                    setattr(self, src, buf[n:])
            on_audio((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        return _stream(self, dev.name, tick)

    def open_output(self, dev, fill):
        n = dev.rate * BLOCK_MS // 1000

        def tick() -> None:
            x = np.frombuffer(fill(n), "<i2").astype(np.float32) / 32768
            loud = bool(np.abs(x).max(initial=0) > 0.01)
            self.play_log.append((time.monotonic(), loud))
            with self._lock:
                self.played = np.concatenate([self.played, x])
                if self.echo:
                    m = self.rates["Desk Mic"] * BLOCK_MS // 1000
                    back = np.interp(np.linspace(0, n, m, False), np.arange(n), x) * self.echo
                    self._in_air = np.concatenate([self._in_air, back])
        return _stream(self, dev.name, tick)

    def sounding(self, within_s: float = 0.05) -> bool:
        now = time.monotonic()
        return any(loud for t, loud in self.play_log[-20:] if now - t < within_s)


class LoudWake:
    """Fires once on loud audio, like a detector on its phrase."""

    def __init__(self) -> None:
        self.heard, self.resets = "LIBRARIAN", 0
        self._armed = True

    def feed(self, x: np.ndarray) -> bool:
        loud = float(np.sqrt((x ** 2).mean())) > 0.3
        fired, self._armed = loud and self._armed, not loud
        return fired

    def reset(self) -> None:
        self.resets += 1
        self._armed = True


class Stt:
    """Scripted text per utterance; ``heard`` holds the audio it was given."""

    def __init__(self, *texts: str) -> None:
        self.texts, self.heard = list(texts), []

    async def transcribe(self, pcm: bytes) -> str:
        self.heard.append(pcm)
        return self.texts.pop(0) if self.texts else ""


class Tts:
    """Noise of ``seconds`` per text, loud enough to count as speech at the microphone."""

    sample_rate = 24000

    def __init__(self, seconds: float = 0.6, level: float = SPEECH_LEVEL) -> None:
        self.said: list[str] = []
        self._pcm = noise(seconds, level, self.sample_rate, seed=7).tobytes()

    async def synthesize_pcm(self, text: str):
        self.said.append(text)
        for i in range(0, len(self._pcm), 4800):
            yield self._pcm[i:i + 4800]


class Brain:
    def __init__(self, reply: str = "Here is the answer.") -> None:
        self.answer, self.asked, self.access = reply, [], []

    async def reply(self, text, history, access):
        self.asked.append(text)
        self.access.append(access)
        return self.answer


def parts(**kw):
    return {"spotter": LoudWake(), "vad_factory": EnergyVad, "environ": {}, "retry_s": 0.05, **kw}


def wake_and(seconds: float = 0.7) -> np.ndarray:
    """The wake phrase running straight into a command, then silence."""
    return np.concatenate([noise(0.5, WAKE_LEVEL), noise(seconds, SPEECH_LEVEL), np.zeros(16000, "<i2")])


async def until(pred: Callable[[], bool], within_s: float = 8.0) -> None:
    end = time.monotonic() + within_s
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("timed out waiting for a condition")
        await asyncio.sleep(0.01)
