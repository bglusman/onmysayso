"""The computer's own audio devices: find them by name, keep them open, notice when one is unplugged, and come back.

``DuplexAudio`` is what the transport uses; it works on 16 kHz mono 16-bit PCM in and any rate out, and a ``Backend`` does the
device work (``SoundDeviceBackend`` for real devices, a fake one in the tests). Names, never index numbers: USB numbering
changes with every plug. A device that is not there is waited for; another device is never used in its place, because
the wrong microphone or speaker is a privacy failure, not a fallback.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import soxr

from onmysayso_voice.transport import mix_under
from onmysayso_voice.transport.types import SAMPLE_RATE

log = logging.getLogger("local_satellite.audio")
BLOCK_MS = 10
STALL_S = 2.0  # a stream whose callback has been silent this long is gone (CoreAudio does not always say so)
DEFAULT = "default"


class DeviceNotFound(RuntimeError):
    """The named device is not connected, or the name fits several."""


class AudioLost(RuntimeError):
    """The output device went away while something was playing."""


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    inputs: int
    outputs: int
    rate: int
    default_input: bool = False
    default_output: bool = False


class Stream(Protocol):
    latency_s: float

    @property
    def active(self) -> bool: ...

    def close(self) -> None: ...


class Backend(Protocol):
    """Called from one worker thread only. Callbacks arrive on the device's own thread."""

    def devices(self) -> list[DeviceInfo]:
        """The devices connected NOW (no stream is open while this runs)."""
        ...

    def open_input(self, dev: DeviceInfo, on_audio: Callable[[bytes], None]) -> Stream:
        """Mono 16-bit PCM at ``dev.rate``, about ``BLOCK_MS`` at a time."""
        ...

    def open_output(self, dev: DeviceInfo, fill: Callable[[int], bytes]) -> Stream:
        """``fill(n)`` returns exactly ``n`` mono 16-bit samples at ``dev.rate``."""
        ...


def find_device(devices: list[DeviceInfo], name: str, *, output: bool) -> DeviceInfo:
    """The device called exactly ``name`` (whatever its case). ``default`` is the system's. A name that is merely similar is
    another device: "Phone" must not become "Phone Pro" when it is unplugged."""
    kind = "output" if output else "input"
    usable = [d for d in devices if (d.outputs if output else d.inputs) > 0]
    want = name.strip().lower()
    if want == DEFAULT:
        found = [d for d in usable if (d.default_output if output else d.default_input)]
    else:
        found = [d for d in usable if d.name.strip().lower() == want]
    if len(found) == 1:
        return found[0]
    names = ", ".join(repr(d.name) for d in (found or usable)) or "none"
    if found:
        raise DeviceNotFound(f"{len(found)} {kind} devices are called {name!r}: unplug one")
    raise DeviceNotFound(f"no {kind} device called {name!r}. Connected: {names}")


class Resampler:
    """Streaming mono 16-bit resampler (soxr), so chunk borders do not click. ``flush`` ends one stream and starts the next."""

    def __init__(self, src: int, dst: int) -> None:
        self._src, self._dst = src, dst
        self._carry = b""
        self._new()

    def _new(self) -> None:
        self._s = None if self._src == self._dst else soxr.ResampleStream(self._src, self._dst, 1, dtype="int16")

    def push(self, pcm: bytes, *, last: bool = False) -> bytes:
        data = self._carry + pcm
        n = len(data) - len(data) % 2
        self._carry = b"" if last else data[n:]
        if self._s is None:
            return data[:n]
        out = self._s.resample_chunk(np.frombuffer(data[:n], "<i2"), last=last).astype("<i2").tobytes()
        if last:
            self._new()
        return out

    def flush(self) -> bytes:
        return self.push(b"", last=True)


class Playout:
    """What is waiting to be heard. Filled on the event loop, emptied by the device's thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._q: deque[np.ndarray] = deque()
        self._n = 0
        self._last_audio = 0.0  # when the device last took real samples
        self.held = False  # silent, and nothing is lost

    def put(self, pcm: bytes) -> None:
        if pcm:
            with self._lock:
                self._q.append(np.frombuffer(pcm, "<i2"))
                self._n += len(pcm) // 2

    def take(self, n: int) -> bytes:
        out, i = np.zeros(n, "<i2"), 0
        with self._lock:
            while i < n and self._q and not self.held:
                head = self._q[0]
                k = min(len(head), n - i)
                out[i:i + k] = head[:k]
                i += k
                if k == len(head):
                    self._q.popleft()
                else:
                    self._q[0] = head[k:]
            self._n -= i
            if i:
                self._last_audio = time.monotonic()
        return out.tobytes()

    def clear(self) -> None:
        with self._lock:
            self._q.clear()
            self._n = 0
            self.held = False

    def heard(self, latency_s: float) -> bool:
        """Nothing is queued and the last samples have left the device."""
        with self._lock:
            return self._n == 0 and time.monotonic() - self._last_audio >= latency_s


class DuplexAudio:
    """One microphone and one speaker, possibly two different devices with different rates.

    ``on_mic(pcm16k)`` and ``on_reference(pcm16k)`` run on the event loop, in the order the devices produced them; the reference
    is what the speaker really played (silence included), for echo cancellation. ``on_state(problem | None)`` reports a missing
    device and its return."""

    def __init__(self, backend: Backend, input_name: str, output_name: str, *, on_mic: Callable[[bytes], None],
                 on_reference: Callable[[bytes], None] | None = None,
                 on_state: Callable[[str | None], None] = lambda _p: None, retry_s: float = 2.0,
                 stall_s: float | None = None) -> None:
        self._backend, self._in_name, self._out_name = backend, input_name, output_name
        self._on_mic, self._on_ref, self._on_state = on_mic, on_reference, on_state
        self._retry_s, self._stall_s = retry_s, STALL_S if stall_s is None else stall_s
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="audio-devices")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._playout = Playout()
        self._stream_playout = Playout()
        self._stream_to_out: tuple[int, Resampler] | None = None
        self._in: Stream | None = None
        self._out: Stream | None = None
        self._in_dev: DeviceInfo | None = None
        self._out_dev: DeviceInfo | None = None
        self._to_16k: Resampler | None = None
        self._ref_16k: Resampler | None = None
        self._to_out: tuple[int, Resampler] | None = None
        self._beat = {"in": 0.0, "out": 0.0}
        self._gen = 0  # device callbacks of an earlier opening are ignored
        self._mic_gen = 0  # the same for the microphone alone, which mute closes and reopens
        self._closing = asyncio.Event()
        self._up = False
        self._reopen = False  # the microphone failed to open after a mute
        self._mic_on = True
        self._task: asyncio.Task[None] | None = None
        self._change = asyncio.Lock()

    @property
    def up(self) -> bool:
        return self._up

    @property
    def delay_s(self) -> float:
        """From handing a sound to the speaker to getting it back from the microphone, without the room's part."""
        return sum(s.latency_s for s in (self._in, self._out) if s is not None)

    @property
    def device_names(self) -> tuple[str | None, str | None]:
        return (self._in_dev.name if self._in_dev else None, self._out_dev.name if self._out_dev else None)

    async def start(self) -> None:
        """Open the devices. Raises ``DeviceNotFound`` when one is not there at the start (a typo should not wait forever)."""
        self._loop = asyncio.get_running_loop()
        await self._open()
        self._task = asyncio.create_task(self._watch())

    async def close(self) -> None:
        # Never cancelled: a stream that is just being opened by the worker thread would be left open with no owner.
        self._closing.set()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        async with self._change:
            await self._teardown()
        self._worker.shutdown(wait=False)

    async def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        assert self._loop is not None
        return await self._loop.run_in_executor(self._worker, fn, *args)

    async def _open(self) -> None:
        async with self._change:
            devices = await self._call(self._backend.devices)
            in_dev = find_device(devices, self._in_name, output=False)
            out_dev = find_device(devices, self._out_name, output=True)
            self._gen += 1
            gen, now = self._gen, time.monotonic()
            self._beat = {"in": now, "out": now}
            self._in_dev, self._out_dev = in_dev, out_dev
            try:
                self._to_out = None
                self._stream_to_out = None
                self._ref_16k = Resampler(out_dev.rate, SAMPLE_RATE) if self._on_ref is not None else None
                self._out = await self._call(self._backend.open_output, out_dev, lambda n: self._fill(gen, n))
                if self._mic_on:
                    await self._open_mic()
            except Exception:
                await self._teardown()
                raise
            self._up = True
        log.info("audio devices open: input=%s output=%s", *self.device_names)
        self._on_state(None)

    async def _open_mic(self) -> None:
        assert self._in_dev is not None
        self._mic_gen += 1
        gen = self._mic_gen
        self._to_16k = Resampler(self._in_dev.rate, SAMPLE_RATE)
        self._beat["in"] = time.monotonic()
        self._in = await self._call(self._backend.open_input, self._in_dev, lambda pcm: self._from_mic(gen, pcm))

    async def set_mic(self, on: bool) -> None:
        """Muting CLOSES the microphone, so the system's own microphone indicator goes out: nothing is captured at all. One that
        will not open again is treated like one that was unplugged: it is waited for."""
        async with self._change:
            self._mic_on = on
            if not self._up:
                return
            if on and self._in is None:
                try:
                    await self._open_mic()
                except Exception as e:  # noqa: BLE001 - the watcher opens everything again; logged
                    log.warning("cannot open the microphone again: %s", type(e).__name__)
                    self._beat["in"] = float("-inf")
                    self._reopen = True
            elif not on and self._in is not None:
                stream, self._in = self._in, None
                self._mic_gen += 1
                await self._close_stream(stream)

    async def _close_stream(self, stream: Stream) -> None:
        with contextlib.suppress(Exception):  # an unplugged device may fail to close; it is gone either way
            await self._call(stream.close)

    async def _teardown(self) -> None:
        self._up = self._reopen = False
        self._gen += 1
        self._mic_gen += 1
        streams, self._in, self._out = [s for s in (self._in, self._out) if s is not None], None, None
        for s in streams:
            await self._close_stream(s)
        self._playout.clear()
        self._stream_playout.clear()

    async def _watch(self) -> None:
        while not self._closing.is_set():
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(min(0.25, self._retry_s) if self._up else self._retry_s):
                    await self._closing.wait()
                return
            if self._up:
                if (gone := self._gone()) is None:
                    continue
                log.warning("audio %s device stopped: waiting for it to come back", gone)
                async with self._change:
                    await self._teardown()
                self._on_state(f"{gone} device disconnected")
            try:
                await self._open()
            except DeviceNotFound as e:
                self._on_state(str(e).split(". Connected", 1)[0])
            except Exception as e:  # noqa: BLE001 - a device that is there but will not open yet is tried again; logged
                log.warning("cannot open the audio devices: %s", type(e).__name__)
                self._on_state("audio device will not open")

    def _gone(self) -> str | None:
        if self._reopen:
            return "input"
        now = time.monotonic()
        for kind, stream in (("input", self._in), ("output", self._out)):
            if stream is not None and (not stream.active or now - self._beat[kind.removesuffix("put")] > self._stall_s):
                return kind
        return None

    # -- device threads ------------------------------------------------------------------------------------------
    def _post(self, fn: Callable[..., None], *args: Any) -> None:
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):  # the loop is closing
                self._loop.call_soon_threadsafe(fn, *args)

    def _from_mic(self, gen: int, pcm: bytes) -> None:
        if gen == self._mic_gen:
            self._beat["in"] = time.monotonic()
            self._post(self._mic_in, gen, pcm)

    def _fill(self, gen: int, n: int) -> bytes:
        if gen != self._gen:
            return bytes(2 * n)
        self._beat["out"] = time.monotonic()
        voice = self._playout.take(n)
        music = self._stream_playout.take(n)
        pcm = voice if not any(music) else mix_under(voice, music) if any(voice) else music
        if self._on_ref is not None:
            self._post(self._ref_in, gen, pcm)
        return pcm

    # -- event loop ----------------------------------------------------------------------------------------------
    def _mic_in(self, gen: int, pcm: bytes) -> None:
        if gen == self._mic_gen and self._to_16k is not None and (out := self._to_16k.push(pcm)):
            self._on_mic(out)

    def _ref_in(self, gen: int, pcm: bytes) -> None:
        if gen == self._gen and self._on_ref is not None and self._ref_16k is not None and (out := self._ref_16k.push(pcm)):
            self._on_ref(out)

    def play(self, pcm: bytes, rate: int) -> None:
        if not self._up or self._out_dev is None:
            raise AudioLost("no output device is open")
        if self._to_out is None or self._to_out[0] != rate:
            if self._to_out is not None:
                self._playout.put(self._to_out[1].flush())
            self._to_out = (rate, Resampler(rate, self._out_dev.rate))
        self._playout.put(self._to_out[1].push(pcm))

    async def drain(self) -> None:
        gen = self._gen
        if self._to_out is not None:
            self._playout.put(self._to_out[1].flush())
        while self._up and gen == self._gen:
            if self._playout.heard(self._out.latency_s if self._out is not None else 0.0):
                return
            await asyncio.sleep(0.01)
        raise AudioLost("the output device went away while playing")

    def hold(self, on: bool) -> None:
        self._playout.held = on

    @property
    def output_rate(self) -> int:
        return self._out_dev.rate if self._out_dev is not None else 48000

    def play_stream(self, pcm: bytes, rate: int) -> None:
        if not self._up or self._out_dev is None:
            return
        if self._stream_to_out is None or self._stream_to_out[0] != rate:
            if self._stream_to_out is not None:
                self._stream_playout.put(self._stream_to_out[1].flush())
            self._stream_to_out = (rate, Resampler(rate, self._out_dev.rate))
        self._stream_playout.put(self._stream_to_out[1].push(pcm))

    def stop_stream(self) -> None:
        self._stream_playout.clear()
        self._stream_to_out = None

    def stop(self) -> None:
        self._playout.clear()
        self._stream_playout.clear()
        self._to_out = None


class _SdStream:
    def __init__(self, stream: Any) -> None:
        self._s = stream
        self.latency_s = float(stream.latency)

    @property
    def active(self) -> bool:
        return bool(self._s.active)

    def close(self) -> None:
        self._s.abort(ignore_errors=True)
        self._s.close(ignore_errors=True)


class SoundDeviceBackend:
    """PortAudio through ``sounddevice``. Opening the first input stream makes macOS ask for microphone permission."""

    LATENCY_S = 0.08  # enough for a busy machine, short enough that "stop" feels immediate

    def __init__(self) -> None:
        try:
            import sounddevice  # lazy: importing it loads PortAudio, which a test machine may not have
        except OSError as e:
            raise DeviceNotFound(f"no sound on this computer: {e}. On Debian or Ubuntu: sudo apt install libportaudio2") from e
        self._sd = sounddevice

    def devices(self) -> list[DeviceInfo]:
        # PortAudio reads the device list once, at start: without this a replugged device is never seen.
        self._sd._terminate()
        self._sd._initialize()
        default_in, default_out = self._sd.default.device
        return [DeviceInfo(i, str(d["name"]), int(d["max_input_channels"]), int(d["max_output_channels"]),
                           int(d["default_samplerate"]), i == default_in, i == default_out)
                for i, d in enumerate(self._sd.query_devices())]

    def open_input(self, dev: DeviceInfo, on_audio: Callable[[bytes], None]) -> Stream:
        def cb(indata: Any, _frames: int, _time: Any, _status: Any) -> None:
            on_audio(bytes(indata))
        s = self._sd.RawInputStream(device=dev.index, samplerate=dev.rate, channels=1, dtype="int16",
                                    blocksize=dev.rate * BLOCK_MS // 1000, latency=self.LATENCY_S, callback=cb)
        s.start()
        return _SdStream(s)

    def open_output(self, dev: DeviceInfo, fill: Callable[[int], bytes]) -> Stream:
        channels = min(2, dev.outputs)

        def cb(outdata: Any, frames: int, _time: Any, _status: Any) -> None:
            mono = np.frombuffer(fill(frames), "<i2")
            outdata[:] = (np.repeat(mono, channels) if channels > 1 else mono).tobytes()
        s = self._sd.RawOutputStream(device=dev.index, samplerate=dev.rate, channels=channels, dtype="int16",
                                     blocksize=dev.rate * BLOCK_MS // 1000, latency=self.LATENCY_S, callback=cb)
        s.start()
        return _SdStream(s)
