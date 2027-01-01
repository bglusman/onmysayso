"""Out-of-process fakes for the audio-loop benchmark: a core gateway (WebSocket), a Wyoming STT and a Wyoming TTS.

They run in their OWN process, as the real core, Whisper and the TTS do, so their work is not charged to the voice
process under test; only the client side (JSON frames, Wyoming events, PCM buffers) lands in it. Timings are the ones
measured over 18 live turns: STT 0.28 s, TTS first audio 0.38 s, model first token about 0.3 s.

``python -m evals.audio_loop.fakes`` prints one JSON line ``{"core": port, "stt": port, "tts": port}`` and serves until
stdin closes.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from typing import cast

from aiohttp import WSMsgType, web
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.server import AsyncEventHandler, AsyncTcpServer

TTS_RATE = 24000
REPLY = ("It is cloudy this afternoon with a light breeze from the west. The temperature is about eighteen degrees. "
         "You may want a jacket if you head out later. ")


@dataclass(frozen=True)
class Timing:
    stt_s: float = 0.28  # end of audio to transcript
    tts_first_s: float = 0.38  # request to first audio chunk
    tts_chunk_ms: int = 200  # audio per chunk
    tts_pace_s: float = 0.04  # a chunk every 40 ms: five times faster than real time
    tts_audio_s: float = 4.0  # audio length of any reply
    token_first_s: float = 0.3  # model first token
    tokens_per_s: float = 30.0
    reply_tokens: int = 55


class CoreGateway:
    """Speaks the client protocol the voice agent uses (hello, speaker.identify, turn.start -> reply.text..., reply.done)."""

    def __init__(self, timing: Timing) -> None:
        self.timing = timing

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            kind = data.get("type")
            if kind == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif kind == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif kind == "turn.start":
                await self._reply(ws, data["turn_id"])
        return ws

    async def _reply(self, ws: web.WebSocketResponse, turn_id: str) -> None:
        t = self.timing
        await asyncio.sleep(t.token_first_s)
        words = (REPLY * 4).split(" ")
        per = max(1, len(words) // t.reply_tokens)
        pieces = [" ".join(words[i:i + per]) + " " for i in range(0, per * t.reply_tokens, per)]
        for seq, piece in enumerate(pieces):
            await ws.send_json({"type": "reply.text", "turn_id": turn_id, "seq": seq, "delta": piece})
            await asyncio.sleep(1 / t.tokens_per_s)
        await ws.send_json({"type": "reply.done", "turn_id": turn_id, "reason": "complete"})


class SttHandler(AsyncEventHandler):
    def __init__(self, timing: Timing, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.timing, self.n = timing, 0

    async def handle_event(self, event: Event) -> bool:
        if AudioStop.is_type(event.type):
            await asyncio.sleep(self.timing.stt_s)
            self.n += 1
            await self.write_event(Transcript(text=f"what is the weather like number {self.n}").event())
            return False
        return True


class TtsHandler(AsyncEventHandler):
    def __init__(self, timing: Timing, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.timing = timing

    async def handle_event(self, event: Event) -> bool:
        if event.type != "synthesize":
            return True
        t = self.timing
        await asyncio.sleep(t.tts_first_s)
        chunk = b"\x10\x00" * (TTS_RATE * t.tts_chunk_ms // 1000)
        try:
            await self.write_event(AudioStart(rate=TTS_RATE, width=2, channels=1).event())
            for _ in range(int(t.tts_audio_s * 1000 / t.tts_chunk_ms)):
                await self.write_event(AudioChunk(rate=TTS_RATE, width=2, channels=1, audio=chunk).event())
                await asyncio.sleep(t.tts_pace_s)
            await self.write_event(AudioStop().event())
        except (OSError, AttributeError):  # the caller hung up (a barge-in cut its reply): nothing more to send
            pass
        return False


async def serve(timing: Timing) -> None:
    app = web.Application()
    app.router.add_get("/ws", CoreGateway(timing).handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    core_server = cast(asyncio.Server, site._server)
    core_port = core_server.sockets[0].getsockname()[1]
    stt, tts = AsyncTcpServer("127.0.0.1", 0), AsyncTcpServer("127.0.0.1", 0)
    await stt.start(lambda r, w: SttHandler(timing, r, w))
    await tts.start(lambda r, w: TtsHandler(timing, r, w))
    stt_server = cast(asyncio.Server, stt._server)
    tts_server = cast(asyncio.Server, tts._server)
    ports = {"core": core_port, "stt": stt_server.sockets[0].getsockname()[1],
             "tts": tts_server.sockets[0].getsockname()[1]}
    print(json.dumps(ports), flush=True)
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, sys.stdin.read)  # the parent closing stdin ends the fakes
    await stt.stop()
    await tts.stop()
    await runner.cleanup()


if __name__ == "__main__":
    # BENCH_TIMING='{"token_first_s": 1.7, "tokens_per_s": 75}' overrides the defaults above (the parent passes it).
    asyncio.run(serve(Timing(**json.loads(os.environ.get("BENCH_TIMING") or "{}"))))
