"""Wyoming speech-to-text server for the MLX transcription models of mlx-audio.

Any client that speaks Wyoming (the voice agents here, Home Assistant) switches to another model by host and port only.
The language is the server's setting: a client cannot change it, so a misheard word does not switch it either.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import re
import time
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray
from wyoming.asr import Transcribe as TranscribeEvent
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler, AsyncServer

log = logging.getLogger("mlx_stt_server")

DEFAULT_MODEL = "mlx-community/cohere-transcribe-2.0-8bit"
RATE = 16000
MAX_SECONDS = 120  # a client that never stops sending must not fill the memory

Transcribe = Callable[[NDArray[np.float32], tuple[str, ...]], str]

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_SPACE = re.compile(r"\s+")


def _clean_hints(words: Iterable[Any]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in words:
        if not isinstance(raw, str):
            continue
        word = _SPACE.sub(" ", _CONTROL.sub(" ", raw)).strip()
        if not word or (key := word.casefold()) in seen:
            continue
        seen.add(key)
        out.append(word)
    return tuple(out)


def extract_hints(event: TranscribeEvent) -> tuple[str, ...]:
    """Pull hint words from a Wyoming ``Transcribe`` event (names first, then terms, else ``context.initial_prompt``)."""
    direct = _clean_hints([*(event.transcript_names or ()), *(event.transcript_terms or ())])
    if direct:
        return direct
    raw_prompt = (event.context or {}).get("initial_prompt")
    if isinstance(raw_prompt, str):
        return _clean_hints(part.rstrip(".") for part in raw_prompt.split(","))
    return ()


def load_mlx(model: str, language: str) -> Transcribe:
    """``model``: a Hugging Face name or a local folder. ``language``: as that model wants it ("en" or "English")."""
    import mlx.core as mx  # pyright: ignore[reportMissingImports] - installed only on the speech host
    from mlx_audio.stt.utils import load_model  # pyright: ignore[reportMissingImports]

    loaded = load_model(model)
    params = inspect.signature(loaded.generate).parameters
    if "hotwords" in params:
        log.info("model %s accepts word hints via hotwords", model)
        fn: Transcribe = lambda audio, hints=(): str(
            loaded.generate(mx.array(audio), language=language, hotwords=list(hints) or None).text
        ).strip()
        fn.uses_hints = True  # type: ignore[attr-defined]
        return fn
    if "initial_prompt" in params:
        log.info("model %s accepts word hints via initial_prompt", model)
        fn = lambda audio, hints=(): str(
            loaded.generate(
                mx.array(audio),
                language=language,
                initial_prompt=(", ".join(hints) + ".") if hints else None,
            ).text
        ).strip()
        fn.uses_hints = True  # type: ignore[attr-defined]
        return fn
    log.info("model %s does not accept word hints; ignoring them", model)
    fn = lambda audio, _hints=(): str(loaded.generate(mx.array(audio), language=language).text).strip()
    fn.uses_hints = False  # type: ignore[attr-defined]
    return fn


class Recognizer:
    """The model on its one thread: MLX keeps its state per thread, and the model takes one request at a time."""

    def __init__(self, load: Callable[[], Transcribe]) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="stt")
        self._load = load
        self._model: Transcribe | None = None

    @property
    def uses_hints(self) -> bool:
        return bool(getattr(self._model, "uses_hints", False))

    def _run(self, audio: NDArray[np.float32], hints: tuple[str, ...]) -> str:
        if self._model is None:
            self._model = self._load()
        return self._model(audio, hints)

    async def transcribe(self, pcm: bytes, hints: tuple[str, ...] = ()) -> str:
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0
        return await asyncio.get_running_loop().run_in_executor(self._thread, self._run, audio, hints)


def build_info(model: str, language: str) -> Info:
    by = Attribution(name="mlx-audio", url="https://github.com/Blaizzy/mlx-audio")
    code = "en" if language.lower() == "english" else language
    return Info(asr=[AsrProgram(name="mlx-stt", description="MLX speech-to-text", attribution=by, installed=True, version=None,
                                models=[AsrModel(name=model, description=model, attribution=by, installed=True, version=None,
                                                 languages=[code])])])


class SttHandler(AsyncEventHandler):
    def __init__(self, recognizer: Recognizer, info: Info, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recognizer, self.info = recognizer, info
        self._reset()

    def _reset(self) -> None:
        self.audio = bytearray()
        self.too_long = False
        self.hints: tuple[str, ...] = ()
        self.converter = AudioChunkConverter(rate=RATE, width=2, channels=1)

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
        elif TranscribeEvent.is_type(event.type):
            # Hints are taken for this utterance only; the client still cannot change the server's language.
            self.hints = extract_hints(TranscribeEvent.from_event(event))
        elif AudioStart.is_type(event.type):
            hints = self.hints
            self._reset()
            self.hints = hints
        elif AudioChunk.is_type(event.type):
            self.audio += self.converter.convert(AudioChunk.from_event(event)).audio
            if self.too_long or len(self.audio) > MAX_SECONDS * RATE * 2:
                self.too_long = True  # the rest is read and dropped: to hang up now could lose the error on its way
                self.audio.clear()
        elif AudioStop.is_type(event.type):
            pcm, too_long, hints = bytes(self.audio), self.too_long, self.hints
            self._reset()
            if too_long:
                await self.write_event(Error(text=f"more than {MAX_SECONDS} seconds of audio", code="too-long").event())
                return False
            return await self.answer(pcm, hints)
        return True  # everything else, also a language the client asks for, is not for this server to act on

    async def answer(self, pcm: bytes, hints: tuple[str, ...] = ()) -> bool:
        """Send the words. False ends the connection: after an error, a client would otherwise wait for words until its time is up."""
        began = time.perf_counter()
        try:
            text = await self.recognizer.transcribe(pcm, hints) if pcm else ""
        except Exception as e:  # noqa: BLE001 - any failure of the model: tell the client instead of dropping the connection
            # Where it failed, not the message: that one is the model's, and could hold what was said.
            log.error("transcription failed: %s\n%s", type(e).__name__, "".join(traceback.format_tb(e.__traceback__)))
            await self.write_event(Error(text=f"transcription failed: {type(e).__name__}", code="transcription-failed").event())
            return False
        # Never the words or hints: they are what people said or listed at home.
        hints_used = bool(hints and getattr(self.recognizer, "uses_hints", False))
        log.info("%.1f s of audio in %.0f ms, %d characters, %d hints", len(pcm) / 2 / RATE, (time.perf_counter() - began) * 1000, len(text), len(hints))
        await self.write_event(Transcript(text=text, context={"hints_used": True} if hints_used else None).event())
        return True


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--uri", default="tcp://127.0.0.1:10300", help="where to listen; there is no password, so name one address")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face name or local folder (default: %(default)s)")
    ap.add_argument("--language", default="en", help='as the model wants it: "en" for Cohere, "English" for Qwen3-ASR')
    return ap.parse_args(argv)


async def serve(a: argparse.Namespace, load: Callable[[str, str], Transcribe] = load_mlx) -> None:
    recognizer = Recognizer(partial(load, a.model, a.language))
    await recognizer.transcribe(bytes(RATE * 2))  # load and compile before the first person speaks; a wrong model ends the start
    log.info("serving %s (%s) on %s", a.model, a.language, a.uri)
    await AsyncServer.from_uri(a.uri).run(partial(SttHandler, recognizer, build_info(a.model, a.language)))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(serve(parse(argv)))


if __name__ == "__main__":
    main()
