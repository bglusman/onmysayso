"""Serves what is being said to the device, which only plays sound it fetches itself: one WAV per reply, sent while it is still being
synthesized. The device's decoder plays a WAV with no stated length until the stream ends."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import struct
import time

from esphome_satellite.loudspeaker import Loudspeaker

log = logging.getLogger("esphome_satellite.audio")
REQUEST_S = 5.0
TAIL_S = 0.3  # the device's microphone opens at its end: not before the other loudspeaker is quiet


def wav_header(rate: int) -> bytes:
    """Mono 16-bit, with the data length left at 0: unknown."""
    return (b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", 0))


class Clip:
    """One reply. ``fetched_at`` is when the device asked for it, None until then."""

    def __init__(self, rate: int) -> None:
        self.rate, self.path = rate, f"/{secrets.token_urlsafe(18)}.wav"
        self.bytes, self.closed = 0, False
        self.fetched_at: float | None = None
        self._chunks: asyncio.Queue[bytes | None] = asyncio.Queue()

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
            clip.fetched_at = time.monotonic()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nCache-Control: no-store\r\n"
                         b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")

            def chunk(data: bytes) -> None:
                writer.write(b"%x\r\n%b\r\n" % (len(data), data))

            other = self._loudspeaker if self._loudspeaker is not None and self._loudspeaker.begin(clip.rate) else None
            chunk(wav_header(clip.rate))
            async for pcm in clip.chunks():
                if other is not None:
                    other.add(pcm)
                chunk(pcm if other is None else bytes(len(pcm)))
                await writer.drain()
            if other is not None:
                other.end()
                chunk(bytes(2 * int(clip.rate * TAIL_S)))
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (OSError, TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as e:
            log.info("the device stopped fetching audio: %s", type(e).__name__)  # normal when a reply is cut
            self.cut()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
