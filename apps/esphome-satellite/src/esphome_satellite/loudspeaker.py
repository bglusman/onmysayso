"""Replies on a loudspeaker of this computer, for a device whose own is too quiet. The device gets silence (or noise too faint to hear) of the same length, so
it still knows when a reply ends, listens again after it, and can stop it."""

from __future__ import annotations

import logging
import threading
from typing import Any, Protocol

log = logging.getLogger("esphome_satellite.loudspeaker")


class Loudspeaker(Protocol):
    def begin(self, rate: int) -> bool: ...  # False: it cannot play now, let the device speak
    def add(self, pcm: bytes) -> None: ...
    def end(self) -> None: ...  # what was added is still played
    def cut(self) -> None: ...  # silent at once


class ComputerSpeaker:
    """``name``: "default", or (part of) an output's name. Looked up for each reply, because outputs come and go."""

    def __init__(self, name: str) -> None:
        import sounddevice  # lazy: importing it loads PortAudio, which only this option needs
        self._sd: Any = sounddevice
        self._device = None if name == "default" else name
        self._stream: Any = None

    def check(self) -> str:
        """The output's full name; ``ValueError`` when there is none or more than one."""
        return str(self._sd.query_devices(self._device, "output")["name"])

    def begin(self, rate: int) -> bool:
        self.cut()
        buffer, lock, ended = bytearray(), threading.Lock(), threading.Event()

        def fill(out: Any, _frames: int, _time: Any, _status: Any) -> None:
            with lock:
                n = min(len(out), len(buffer))
                out[:n] = bytes(buffer[:n])
                del buffer[:n]
                last = ended.is_set() and not buffer
            out[n:] = bytes(len(out) - n)
            if last:
                raise self._sd.CallbackStop

        try:
            self._stream = self._sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", device=self._device, callback=fill)
            self._stream.start()
        except (self._sd.PortAudioError, ValueError) as e:
            log.warning("cannot play on this computer, the device speaks instead: %s", e)
            self.cut()
            return False
        self._buffer, self._lock, self._ended = buffer, lock, ended
        return True

    def add(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer += pcm

    def end(self) -> None:
        self._ended.set()

    def cut(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close(ignore_errors=True)
