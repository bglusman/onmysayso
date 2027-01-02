"""Wyoming TTS server: Home Assistant speaks in the household Chatterbox Turbo voice.

It wraps ``ptt_demo.backends.make_tts`` (the same loader, reference cache and conditioning the push-to-talk demo uses)
and the demo's ``voices.toml``. The voice ``librarian`` is the household default; every other chatterbox profile in the
book is offered under its user name. Audio is sent as it is generated, so first audio follows the first model chunk.
Only the local Chatterbox backends are served; a profile on another backend (or hosted TTS) is not advertised.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

from onmysayso_voice.voices import VoiceBook, VoiceProfile, load_book

log = logging.getLogger("ha_chatterbox_tts")

HOUSEHOLD_VOICE = "librarian"
SERVED_BACKENDS = ("chatterbox-turbo", "chatterbox")
DEFAULT_VOICES = Path(__file__).resolve().parents[3] / "ptt-demo" / "src" / "ptt_demo" / "voices.toml"
WIDTH, CHANNELS = 2, 1
CHUNK_SAMPLES = 2400  # 100 ms at 24 kHz: a model chunk is split to this so HA can start playback promptly
LANGUAGES = ["en", "en_US"]  # HA pipelines carry either tag; the voices speak English only
ATTRIBUTION = Attribution(name="Resemble AI Chatterbox Turbo (mlx-audio)", url="https://github.com/resemble-ai/chatterbox")

Synth = tuple[int, Callable[[str], Iterator[Any]]]
Maker = Callable[[VoiceProfile], Synth]


def make_synth(profile: VoiceProfile) -> Synth:
    """Load the profile through the demo's backend code (lazy: mlx only loads on first use)."""
    from ptt_demo.backends import make_tts
    return make_tts(profile.backend, profile.voice, profile.style, profile.exaggeration, profile.model,
                    profile.reference, profile.reference_text, profile.fx)


def servable(book: VoiceBook) -> dict[str, VoiceProfile]:
    """Voice name -> profile for everything this server can speak."""
    voices = {HOUSEHOLD_VOICE: book.default} if book.default.backend in SERVED_BACKENDS else {}
    for name, prof in book.users.items():
        if prof.backend in SERVED_BACKENDS:
            voices[name] = prof
    return voices


def pcm16(audio: Any) -> bytes:
    x = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (x * 32767.0).astype("<i2").tobytes()


class Voices:
    """Lazy per-voice model cache. Each model stays resident, so at most ``keep`` are loaded."""

    def __init__(self, voices: dict[str, VoiceProfile], maker: Maker = make_synth, keep: int = 2) -> None:
        self.voices, self.maker, self.keep = voices, maker, keep
        self._loaded: OrderedDict[str, Synth] = OrderedDict()
        self.lock = threading.Lock()  # one generation at a time: the model is not reentrant

    def resolve(self, name: str | None) -> str:
        if name and name.lower() in self.voices:
            return name.lower()
        if name and name.lower() != "sayso":  # the example configs' name for the household voice
            log.warning("unknown voice %r; using %s", name, HOUSEHOLD_VOICE)
        return HOUSEHOLD_VOICE if HOUSEHOLD_VOICE in self.voices else next(iter(self.voices))

    def get(self, name: str) -> Synth:
        """Caller holds ``self.lock``."""
        if name in self._loaded:
            self._loaded.move_to_end(name)
            return self._loaded[name]
        log.info("loading voice %s", name)
        synth = self.maker(self.voices[name])
        self._loaded[name] = synth
        while len(self._loaded) > self.keep:
            evicted, _ = self._loaded.popitem(last=False)
            log.info("unloaded voice %s", evicted)
        return synth

    def stream(self, name: str, text: str, stop: threading.Event | None = None) -> Iterator[tuple[int, bytes]]:
        """Blocking: (sample rate, pcm16 bytes) pieces, in generation order. Setting ``stop`` ends it after the
        model chunk in flight, which releases the lock for the next request."""
        with self.lock:
            sr, synth = self.get(name)
            for audio in synth(text):
                if stop is not None and stop.is_set():
                    return
                pcm = pcm16(audio)
                step = CHUNK_SAMPLES * WIDTH
                for i in range(0, len(pcm), step):
                    yield sr, pcm[i:i + step]


def build_info(voices: dict[str, VoiceProfile]) -> Info:
    tts_voices = [
        TtsVoice(name=name, description=f"{name} ({p.backend}{', cloned' if p.is_clone else ''})",
                 attribution=ATTRIBUTION, installed=True, version=None, languages=LANGUAGES)
        for name, p in voices.items()
    ]
    return Info(tts=[TtsProgram(name="chatterbox-turbo", description="On My Say-So household voice",
                                attribution=ATTRIBUTION, installed=True, version=None, voices=tts_voices,
                                supports_synthesize_streaming=False)])


class ChatterboxHandler(AsyncEventHandler):
    def __init__(self, voices: Voices, info: Info, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.voices, self.info = voices, info

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True
        if not Synthesize.is_type(event.type):
            return True
        req = Synthesize.from_event(event)
        text = req.text.strip()
        name = self.voices.resolve(req.voice.name if req.voice else None)
        if not text:
            await self.write_event(Error(text="empty text", code="empty-text").event())
            return True
        try:
            await self.speak(name, text)
        except Exception as e:  # report to HA instead of dropping the connection
            log.exception("synthesis failed for voice %s", name)
            await self.write_event(Error(text=f"synthesis failed: {type(e).__name__}", code="synthesis-failed").event())
        return True

    async def speak(self, name: str, text: str) -> None:
        """Run the blocking generator on a thread and forward each piece as it appears."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[int, bytes] | BaseException | None] = asyncio.Queue()

        stop = threading.Event()  # set when the reply is abandoned (client gone, cancelled, failed)

        def produce() -> None:
            try:
                for piece in self.voices.stream(name, text, stop):
                    loop.call_soon_threadsafe(queue.put_nowait, piece)
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except BaseException as e:  # noqa: BLE001 - handed to the loop thread, which re-raises it
                loop.call_soon_threadsafe(queue.put_nowait, e)

        task = loop.run_in_executor(None, produce)
        started = False
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                rate, pcm = item
                if not started:
                    await self.write_event(AudioStart(rate=rate, width=WIDTH, channels=CHANNELS).event())
                    started = True
                await self.write_event(AudioChunk(rate=rate, width=WIDTH, channels=CHANNELS, audio=pcm).event())
            if not started:
                raise RuntimeError("the model produced no audio")
            await self.write_event(AudioStop().event())
        except BaseException:
            if started:  # close the stream HA already opened before the error event follows
                try:
                    await self.write_event(AudioStop().event())
                except Exception:  # the peer is gone: nothing to close
                    log.debug("audio-stop not delivered after a failed reply", exc_info=True)
            raise
        finally:
            stop.set()
            await task


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--uri", default="tcp://127.0.0.1:10210", help="where to listen; there is no password, so name one address")
    ap.add_argument("--voices", type=Path, default=DEFAULT_VOICES, help="voices.toml (default: the PTT demo's)")
    ap.add_argument("--keep", type=int, default=2, help="voice models kept loaded")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args(argv)


async def serve(a: argparse.Namespace, maker: Maker = make_synth) -> None:
    voices = servable(load_book(a.voices))
    if not voices:
        raise SystemExit(f"{a.voices}: no chatterbox voice to serve")
    cache = Voices(voices, maker, a.keep)
    if not a.no_warmup:  # load the household voice and compile its kernels before HA's first request
        name = cache.resolve(None)
        log.info("warming up %s", name)
        for _ in cache.stream(name, "Ready."):
            pass
    info = build_info(voices)
    server = AsyncServer.from_uri(a.uri)
    log.info("serving %s on %s", sorted(voices), a.uri)
    await server.run(partial(ChatterboxHandler, cache, info))


def main(argv: list[str] | None = None) -> None:
    a = parse(argv)
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(serve(a))


if __name__ == "__main__":
    main()
