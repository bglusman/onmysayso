"""Shared streaming audio decoder and player for voice satellites.

Contains NO network code: ``CoreBrain`` fetches chunks from the core's short-lived ``/stream/<token>`` endpoint and
feeds them into ``StreamPlayer``. Each satellite only supplies a ``SampleSink`` ("put these mono PCM16 samples out").
Decoding uses PyAV (``av``), bundled in the workspace, so WAV, FLAC, MP3, OGG, AAC and M4A/M4B all work without
requiring an external ``ffmpeg`` binary.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any, Protocol

import numpy as np

log = logging.getLogger("onmysayso_client.stream_player")

DEFAULT_OUTPUT_RATE = 48000
DEFAULT_DUCK_FACTOR = 0.25
DEFAULT_REPORT_INTERVAL_S = 10.0
LEAD_S = 0.5  # how much sound is handed over in advance: a pause, a volume or a duck counts this soon, and a book is not decoded into memory


class SampleSink(Protocol):
    """What each satellite implements: write mono PCM16 LE samples at ``sample_rate`` to a background buffer."""

    @property
    def sample_rate(self) -> int: ...

    def write(self, pcm: bytes, sample_rate: int) -> None: ...

    def stop(self) -> None: ...


class StreamDecodeError(RuntimeError):
    """Raised when an audio stream cannot be decoded."""


def scale_pcm16(pcm: bytes, gain: float) -> bytes:
    """Scale mono PCM16 LE bytes by ``gain`` (0.0..1.0+) with int16 clipping."""
    if not pcm or len(pcm) < 2:
        return b""
    usable = len(pcm) - (len(pcm) % 2)
    if gain <= 0.0:
        return bytes(usable)
    if abs(gain - 1.0) < 1e-3:
        return pcm[:usable]
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    samples *= gain
    np.clip(samples, -32768.0, 32767.0, out=samples)
    return samples.astype("<i2").tobytes()


class _ReadableQueue:
    """File-like adapter feeding PyAV from pushed byte chunks (no sockets, no temp files)."""

    def __init__(self, max_buffered_bytes: int = 2 * 1024 * 1024) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._buf: deque[bytes] = deque()
        self._buffered = 0
        self._max = max_buffered_bytes
        self._eof = False
        self._closed = False
        self._offset = 0

    def push(self, data: bytes) -> None:
        if not data:
            return
        with self._cond:
            while self._buffered >= self._max and not self._closed:
                self._cond.wait(timeout=0.1)
            if self._closed:
                return
            self._buf.append(data)
            self._buffered += len(data)
            self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._eof = True
            self._buf.clear()
            self._buffered = 0
            self._cond.notify_all()

    def read(self, size: int = -1) -> bytes:
        with self._cond:
            while not self._buf and not self._eof and not self._closed:
                self._cond.wait(timeout=0.1)
            if self._closed or not self._buf:
                return b""
            want = size if size and size > 0 else self._buffered
            out = bytearray()
            while self._buf and len(out) < want:
                head = self._buf[0]
                take = want - len(out)
                if len(head) <= take:
                    out.extend(head)
                    self._buf.popleft()
                else:
                    out.extend(head[:take])
                    self._buf[0] = head[take:]
            self._buffered -= len(out)
            self._offset += len(out)
            self._cond.notify_all()
            return bytes(out)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False


def decode_pcm_chunks(
    source: Any,
    target_rate: int,
    *,
    content_type: str | None = None,
    seek_s: float = 0.0,
    should_stop: Callable[[], bool] = lambda: False,
) -> Iterator[bytes]:
    """Decode any audio stream readable via ``.read(n)`` into mono PCM16 LE chunks at ``target_rate``."""
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    if ctype == "audio/pcm":
        skip = int(max(0.0, seek_s) * target_rate) * 2
        while not should_stop():
            data = source.read(16384)
            if not data:
                return
            if skip > 0:
                drop = min(skip, len(data))
                skip -= drop
                data = data[drop:]
            if data:
                yield data[: len(data) - (len(data) % 2)]
        return

    try:
        import av
    except ImportError as exc:
        raise StreamDecodeError("audio decoder (PyAV) is not installed") from exc

    fmt_hint = {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/wave": "wav",
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/flac": "flac",
        "audio/ogg": "ogg",
        "audio/aac": "aac",
        "audio/mp4": "mov",
        "audio/x-m4a": "mov",
        "audio/x-m4b": "mov",
    }.get(ctype)

    try:
        container: Any = av.open(source, mode="r", format=fmt_hint)
    except Exception as exc:
        # Retry without format hint if server sent an imprecise Content-Type.
        if fmt_hint is None:
            raise StreamDecodeError(f"could not open audio stream ({type(exc).__name__})") from exc
        raise StreamDecodeError(f"could not open {fmt_hint} audio stream ({type(exc).__name__})") from exc

    skip_samples = int(max(0.0, seek_s) * target_rate)
    try:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise StreamDecodeError("stream contains no audio track")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
        for frame in container.decode(audio_stream):
            if should_stop():
                return
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                pcm = np.asarray(arr, dtype="<i2").reshape(-1).tobytes()
                if not pcm:
                    continue
                if skip_samples > 0:
                    n_samp = len(pcm) // 2
                    if n_samp <= skip_samples:
                        skip_samples -= n_samp
                        continue
                    pcm = pcm[skip_samples * 2 :]
                    skip_samples = 0
                yield pcm
        if not should_stop():
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                pcm = np.asarray(arr, dtype="<i2").reshape(-1).tobytes()
                if not pcm:
                    continue
                if skip_samples > 0:
                    n_samp = len(pcm) // 2
                    if n_samp <= skip_samples:
                        skip_samples -= n_samp
                        continue
                    pcm = pcm[skip_samples * 2 :]
                    skip_samples = 0
                yield pcm
    except StreamDecodeError:
        raise
    except Exception as exc:
        raise StreamDecodeError(f"audio decode failed ({type(exc).__name__})") from exc
    finally:
        container.close()


StateReporter = Callable[[str, str, float | None, int | None, str | None], None]


class StreamPlayer:
    """Thread-safe controller for one satellite's background audio stream.

    Supports play, pause, resume, stop, volume (0..100), ducking during speech/replies,
    and position reporting back to the core.
    """

    def __init__(
        self,
        sink: SampleSink,
        *,
        on_state: StateReporter | None = None,
        duck_factor: float = DEFAULT_DUCK_FACTOR,
        report_interval_s: float = DEFAULT_REPORT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sink = sink
        self._on_state = on_state
        self._duck_factor = max(0.0, min(1.0, duck_factor))
        self._report_interval_s = report_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._stream_id: str | None = None
        self._state = "stopped"
        self._volume = 100
        self._ducked = False
        self._position_s = 0.0
        self._stop_ev = threading.Event()
        self._pause_ev = threading.Event()
        self._pause_ev.set()
        self._queue: _ReadableQueue | None = None
        self._thread: threading.Thread | None = None

    @property
    def stream_id(self) -> str | None:
        with self._lock:
            return self._stream_id

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def position_s(self) -> float:
        with self._lock:
            return self._position_s

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def ducked(self) -> bool:
        with self._lock:
            return self._ducked

    def _effective_gain(self) -> float:
        with self._lock:
            vol = self._volume / 100.0
            return vol * (self._duck_factor if self._ducked else 1.0)

    def _report(self, stream_id: str, state: str, position_s: float, volume: int, detail: str | None = None) -> None:
        if self._on_state is not None:
            try:
                self._on_state(stream_id, state, round(position_s, 2), volume, detail)
            except Exception as exc:  # noqa: BLE001 - reporter failure must not crash playback
                log.warning("stream state reporter failed: %s", type(exc).__name__)

    def start(
        self,
        stream_id: str,
        *,
        content_type: str | None = None,
        seek_s: float = 0.0,
        volume: int | None = None,
        sample_rate: int | None = None,
    ) -> _ReadableQueue:
        """Begin decoding a new stream; caller pushes bytes into the returned ``_ReadableQueue`` and calls ``finish()``."""
        self.stop(report=False)
        target_rate = int(sample_rate or getattr(self._sink, "sample_rate", DEFAULT_OUTPUT_RATE) or DEFAULT_OUTPUT_RATE)
        queue = _ReadableQueue()
        stop_ev = threading.Event()
        pause_ev = threading.Event()
        pause_ev.set()
        with self._lock:
            self._stream_id = stream_id
            self._state = "playing"
            if volume is not None:
                self._volume = max(0, min(100, int(volume)))
            self._position_s = max(0.0, float(seek_s))
            self._stop_ev = stop_ev
            self._pause_ev = pause_ev
            self._queue = queue

        def run() -> None:
            last_report: float | None = None  # none yet: "playing" is said when there is sound
            emitted_bytes = 0
            runs_out = 0.0  # when what was handed over has been heard
            try:
                for pcm in decode_pcm_chunks(
                    queue,
                    target_rate,
                    content_type=content_type,
                    seek_s=seek_s,
                    should_stop=stop_ev.is_set,
                ):
                    if runs_out - self._clock() > LEAD_S:
                        stop_ev.wait(runs_out - self._clock() - LEAD_S)
                    while True:
                        while not pause_ev.is_set() and not stop_ev.is_set():
                            pause_ev.wait(timeout=0.05)
                        scaled = scale_pcm16(pcm, self._effective_gain())
                        with self._lock:  # nothing is written after a pause or a stop has silenced the sink
                            if stop_ev.is_set() or self._stream_id != stream_id:
                                return
                            if self._state != "playing":
                                continue
                            now = self._clock()
                            if scaled:
                                self._sink.write(scaled, target_rate)
                                emitted_bytes += len(scaled)
                                runs_out = max(now, runs_out) + len(scaled) / (2.0 * target_rate)
                                self._position_s = max(0.0, float(seek_s)) + emitted_bytes / (2.0 * target_rate) - (runs_out - now)
                            pos, vol = self._position_s, self._volume
                        break
                    if scaled:
                        if last_report is None or now - last_report >= self._report_interval_s:
                            last_report = now
                            self._report(stream_id, "playing", pos, vol)
            except StreamDecodeError as exc:
                log.warning("stream %s decode error: %s", stream_id, exc)
                with self._lock:
                    if self._stream_id != stream_id:
                        return
                    self._state = "error"
                    pos, vol = self._position_s, self._volume
                self._report(stream_id, "error", pos, vol, str(exc)[:180])
                return
            except Exception as exc:  # noqa: BLE001 - sink/playback error reported cleanly
                log.warning("stream %s playback failed: %s", stream_id, type(exc).__name__)
                with self._lock:
                    if self._stream_id != stream_id:
                        return
                    self._state = "error"
                    pos, vol = self._position_s, self._volume
                self._report(stream_id, "error", pos, vol, f"playback error ({type(exc).__name__})")
                return

            if emitted_bytes and stop_ev.wait(max(0.0, runs_out - self._clock())):
                return  # stopped in its last half second
            if stop_ev.is_set():
                return
            with self._lock:
                if self._stream_id != stream_id:
                    return
                self._state = "ended" if emitted_bytes else "error"
                self._position_s = max(0.0, float(seek_s)) + emitted_bytes / (2.0 * target_rate)
                pos, vol = self._position_s, self._volume
            self._report(stream_id, "ended" if emitted_bytes else "error", pos, vol, None if emitted_bytes else "there was no sound in it")

        thread = threading.Thread(target=run, name=f"stream-{stream_id}", daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()
        return queue

    def control(self, stream_id: str, action: str, *, volume: int | None = None) -> None:
        with self._lock:
            if self._stream_id is not None and stream_id != self._stream_id:
                return
        if action == "pause":
            self.pause()
        elif action == "resume":
            self.resume()
        elif action == "stop":
            self.stop()
        elif action == "volume" and volume is not None:
            self.set_volume(volume)

    def pause(self) -> None:
        with self._lock:
            if self._stream_id is None or self._state != "playing":
                return
            self._state = "paused"
            self._pause_ev.clear()
            sid, pos, vol = self._stream_id, self._position_s, self._volume
        self._sink.stop()
        self._report(sid, "paused", pos, vol)

    def resume(self) -> None:
        with self._lock:
            if self._stream_id is None or self._state != "paused":
                return
            self._state = "playing"
            self._pause_ev.set()
            sid, pos, vol = self._stream_id, self._position_s, self._volume
        self._report(sid, "playing", pos, vol)

    def stop(self, *, report: bool = True) -> None:
        with self._lock:
            sid = self._stream_id
            pos, vol = self._position_s, self._volume
            was_active = sid is not None and self._state in ("playing", "paused")
            self._state = "stopped"
            self._stream_id = None
            stop_ev, pause_ev, queue, thread = self._stop_ev, self._pause_ev, self._queue, self._thread
            self._queue = None
            self._thread = None
        stop_ev.set()
        pause_ev.set()
        if queue is not None:
            queue.close()
        self._sink.stop()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        if report and was_active and sid is not None:
            self._report(sid, "stopped", pos, vol)

    def set_volume(self, volume: int) -> None:
        clamped = max(0, min(100, int(volume)))
        with self._lock:
            self._volume = clamped
            sid, st, pos = self._stream_id, self._state, self._position_s
        if sid is not None and st in ("playing", "paused"):
            self._report(sid, st, pos, clamped)

    def set_duck(self, active: bool) -> None:
        with self._lock:
            self._ducked = bool(active)

    def close(self) -> None:
        self.stop(report=False)
