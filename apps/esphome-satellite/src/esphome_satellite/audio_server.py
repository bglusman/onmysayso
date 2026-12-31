"""Serves what is being said to the device, which only plays sound it fetches itself: one file per reply, sent while it is still being
synthesized. It is a WAV, or a FLAC for a device that asks for that: newer firmware can leave the WAV decoder out. Neither states its
length; the device's decoder plays it until the stream ends."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import struct
import time
from typing import BinaryIO, cast

import numpy as np
import soundfile

from esphome_satellite.loudspeaker import Loudspeaker

log = logging.getLogger("esphome_satellite.audio")
REQUEST_S = 5.0
TAIL_S = 0.3  # the device's microphone opens at its end: not before the other loudspeaker is quiet


def wav_header(rate: int) -> bytes:
    """Mono 16-bit, with the data length left at 0: unknown."""
    return (b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", 0))


class Wav:
    kind = "wav"

    def __init__(self, rate: int) -> None:
        self.rate, self._head = rate, wav_header(rate)

    def add(self, pcm: bytes) -> bytes:
        head, self._head = self._head, b""
        return head + pcm

    def silence(self, seconds: float) -> bytes:
        return self.add(bytes(2 * int(self.rate * seconds)))

    def end(self) -> bytes:
        return self.add(b"")


class Flac:
    """``add`` returns what is ready to send; up to 1152 samples wait for the next call. This object is the file the encoder writes to."""

    kind = "flac"

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self._ready, self._at, self._size, self._odd = bytearray(), 0, 0, b""
        self._encoder = soundfile.SoundFile(cast(BinaryIO, self), "w", rate, 1, "PCM_16", format="FLAC", compression_level=0.0)

    def add(self, pcm: bytes) -> bytes:
        pcm = self._odd + pcm
        whole = len(pcm) // 2 * 2
        self._odd = pcm[whole:]
        self._encoder.write(np.frombuffer(pcm[:whole], "<i2"))
        return self._take()

    def silence(self, seconds: float) -> bytes:
        """Too faint to hear, but not zeros: those shrink to nothing, and the device, which reads 2 KB at a time, would start late."""
        return self.add(np.random.default_rng().integers(-2, 3, int(self.rate * seconds)).astype("<i2").tobytes())

    def end(self) -> bytes:
        self._encoder.close()
        return self._take()

    def _take(self) -> bytes:
        ready = bytes(self._ready)
        self._ready.clear()
        return ready

    # -- for the encoder -------------------------------------------------------------------------------------------------
    def write(self, data: bytes) -> int:
        n = len(data)
        if self._at == self._size:  # at its end it goes back to fill in the length, which has been sent by then
            self._ready += data
            self._size += n
        self._at += n
        return n

    def seek(self, offset: int, whence: int = 0) -> int:
        self._at = (0, self._at, self._size)[whence] + offset
        return self._at

    def tell(self) -> int:
        return self._at


class Clip:
    """One reply. ``fetched_at`` is when the device asked for it, None until then."""

    def __init__(self, rate: int, *, flac: bool = False) -> None:
        self.rate, self.encoder = rate, Flac(rate) if flac else Wav(rate)
        self.path = f"/{secrets.token_urlsafe(18)}.{self.encoder.kind}"
        self.bytes, self.closed = 0, False
        self.fetched_at: float | None = None
        self.fetched = asyncio.Event()
        self._chunks: asyncio.Queue[bytes | None] = asyncio.Queue()

    def fetch(self) -> None:
        self.fetched_at = time.monotonic()
        self.fetched.set()

    def add(self, pcm: bytes) -> None:
        if not self.closed and pcm:
            self.bytes += len(pcm)
            self._chunks.put_nowait(pcm)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._chunks.put_nowait(None)

    @property
    def seconds(self) -> float:
        return self.bytes / (2 * self.rate)

    def seconds_left(self) -> float:
        return self.seconds - (time.monotonic() - self.fetched_at if self.fetched_at is not None else 0.0)

    async def chunks(self):
        while (c := await self._chunks.get()) is not None:
            yield c


class AudioServer:
    """Only the device may fetch, only the clip being said, and only once: what is said can be private."""

    def __init__(self, loudspeaker: Loudspeaker | None = None) -> None:
        self._loudspeaker = loudspeaker  # speaks in place of the device, which then gets silence
        self._server: asyncio.Server | None = None
        self._clip: Clip | None = None
        self._device = self._host = ""

    async def start(self, host: str, port: int, device: str) -> None:
        self._device = device
        if self._server is not None and host == self._host:
            return
        await self.close()
        self._host = host
        self._server = await asyncio.start_server(self._serve, host, port)

    @property
    def where(self) -> str:
        return f"{self._host}:{self._server.sockets[0].getsockname()[1]}" if self._server is not None else "(not running)"

    def offer(self, clip: Clip) -> str:
        assert self._server is not None
        self._clip = clip
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host}:{self._server.sockets[0].getsockname()[1]}{clip.path}"

    def cut(self) -> None:
        if self._loudspeaker is not None:
            self._loudspeaker.cut()

    async def close(self) -> None:
        self.cut()
        if self._server is not None:
            self._server.close()
            self._server = None

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), REQUEST_S)
            words, clip = head.split(b"\r\n", 1)[0].decode("latin-1").split(" "), self._clip
            allowed = (writer.get_extra_info("peername")[0] == self._device and len(words) == 3 and words[0] == "GET"
                       and clip is not None and secrets.compare_digest(words[1].encode("latin-1"), clip.path.encode())
                       and clip.fetched_at is None)
            if not allowed or clip is None:
                log.warning("refused a request for audio")
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            clip.fetch()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: audio/%b\r\nCache-Control: no-store\r\n"
                         b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n" % clip.encoder.kind.encode())

            def chunk(data: bytes) -> None:
                if data:  # an empty one would end the reply
                    writer.write(b"%x\r\n%b\r\n" % (len(data), data))

            other = self._loudspeaker if self._loudspeaker is not None and self._loudspeaker.begin(clip.rate) else None
            chunk(clip.encoder.add(b""))
            async for pcm in clip.chunks():
                if other is not None:
                    other.add(pcm)
                chunk(clip.encoder.add(pcm) if other is None else clip.encoder.silence(len(pcm) / (2 * clip.rate)))
                await writer.drain()
            if other is not None:
                other.end()
                chunk(clip.encoder.silence(TAIL_S))
            chunk(clip.encoder.end())
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (OSError, TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as e:
            log.info("the device stopped fetching audio: %s", type(e).__name__)  # normal when a reply is cut
            self.cut()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
