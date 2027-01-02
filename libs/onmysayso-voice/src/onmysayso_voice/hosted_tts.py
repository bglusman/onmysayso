"""Hosted voices (ElevenLabs, OpenAI, Gemini), and the voice a room satellite or a call speaks with when one is chosen.

What goes to the provider is the text of a reply, never the microphone's audio. ``SpokenVoice`` is a ``Synthesizer``
whose ``synthesize_pcm`` is the hosted voice, with the local one (if the household has one) taking over when the service
fails or is slow. ``synthesize_at_home`` is the local voice, or None without one: the voice core uses it for what the
household core says stays home. Nothing said and no key is ever logged.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import numpy as np
import soxr

from onmysayso_voice.transport.types import closing_stream

log = logging.getLogger("onmysayso_voice.hosted_tts")

HOSTED_TTS = ("elevenlabs", "openai", "gemini")
WARM_STYLE = "Speak in a warm, friendly, relaxed conversational tone, like chatting with a friend at home."
NARRATION_STYLE = "Read this like a calm host who knows the subject: kind, sure of the facts, never in a hurry."
STYLES: dict[str, str | None] = {"none": None, "warm": WARM_STYLE, "narration": NARRATION_STYLE}
# Public ElevenLabs stock voices (IDs are not secrets).
ELEVEN_VOICES = {"rachel": "21m00Tcm4TlvDq8ikWAM", "sarah": "EXAVITQu4vr4xnSDxMaL", "adam": "pNInz6obpgDQGcFmaJgB"}
HOSTED_DEFAULTS = {  # name -> (key env var, default model, default voice)
    "elevenlabs": ("ELEVENLABS_API_KEY", "eleven_flash_v2_5", "rachel"),
    "openai": ("OPENAI_API_KEY", "gpt-4o-mini-tts-2025-12-15", "cedar"),
    "gemini": ("GEMINI_API_KEY", "gemini-3.8-flash-tts", "Kore"),
}


def pcm16_chunks(chunks: Iterator[bytes]) -> Iterator[np.ndarray]:
    """Little-endian 16-bit PCM byte stream -> float32 arrays, carrying a split sample across chunks."""
    carry = b""
    for c in chunks:
        c = carry + c
        n = len(c) - len(c) % 2
        carry = c[n:]
        if n:
            yield np.frombuffer(c[:n], dtype="<i2").astype(np.float32) / 32768.0


def hosted_tts_request(name: str, text: str, voice: str | None, style: str | None, model: str | None,
                       key: str) -> urllib.request.Request:
    """Build the streaming request for a hosted TTS. All three return 24 kHz mono s16le PCM."""
    _, default_model, default_voice = HOSTED_DEFAULTS[name]
    model, voice = model or default_model, voice or default_voice
    instruct = NARRATION_STYLE if style is None else STYLES.get(style, style)
    if name == "elevenlabs":
        vid = ELEVEN_VOICES.get(voice.lower(), voice)
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/stream?output_format=pcm_24000"
        body: dict[str, Any] = {"text": text, "model_id": model}
        return urllib.request.Request(url, json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "xi-api-key": key})
    if name == "openai":
        body = {"model": model, "input": text, "voice": voice, "response_format": "pcm"}
        if instruct:
            body["instructions"] = instruct
        return urllib.request.Request("https://api.openai.com/v1/audio/speech", json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    if name == "gemini":
        prompt = f"Say this {instruct.rstrip('.').lower()}: {text}" if instruct else text
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        return urllib.request.Request(url, json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "x-goog-api-key": key})
    raise ValueError(name)


def make_hosted_tts(name: str, voice: str | None = None, style: str | None = None, model: str | None = None,
                    opener=urllib.request.urlopen, key: str | None = None, timeout: float = 30):
    """(24000, synth) for elevenlabs / openai / gemini. ElevenLabs and OpenAI stream PCM; Gemini is unary."""
    env = HOSTED_DEFAULTS[name][0]
    key = key or os.environ.get(env)
    if not key:
        raise RuntimeError(f"{env} not set")

    def synth(text: str) -> Iterator:
        req = hosted_tts_request(name, text, voice, style, model, key)
        with opener(req, timeout=timeout) as r:
            if name == "gemini":
                d = json.load(r)
                part = d["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
                yield from pcm16_chunks(iter([base64.b64decode(part)]))
            else:
                yield from pcm16_chunks(iter(lambda: r.read(4800), b""))
    return 24000, synth


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key and the words to wherever it points: it is a failure instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def no_redirect_opener(req: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)


RETRY_AFTER_S = 60.0  # after a failure the local voice is used for this long, so that not every reply waits for the service
_END = object()


class SpokenVoice:
    """A hosted voice, with a local ``Synthesizer`` beside it where there is one. Mono 16-bit PCM at the local voice's
    rate, or at ``sample_rate`` without one."""

    def __init__(self, local: Any | None, provider: str, key: str, *, voice: str | None = None, style: str | None = None,
                 model: str | None = None, timeout_s: float = 5.0, sample_rate: int = 24000,
                 opener: Callable[..., Any] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        if provider not in HOSTED_TTS:
            raise ValueError(f"unknown hosted voice {provider!r}; choose from {list(HOSTED_TTS)}")
        self._local, self.provider, self._timeout_s, self._clock = local, provider, timeout_s, clock
        self._out_rate = sample_rate
        self._rate, self._synth = make_hosted_tts(provider, voice, style, model, opener=opener or no_redirect_opener, key=key,
                                                  timeout=timeout_s)
        self._down_until = 0.0
        # None: there is no voice at home, and the voice core says so once when a reply was to stay there.
        self.synthesize_at_home: Callable[[str], AsyncIterator[bytes]] | None = None if local is None else local.synthesize_pcm

    def __repr__(self) -> str:
        return f"SpokenVoice({self.provider})"

    @property
    def sample_rate(self) -> int:
        return self._out_rate if self._local is None else self._local.sample_rate

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        """``text`` in the hosted voice; in the local voice when that fails or is too slow. If it fails after part was
        played, the local voice says ``text`` from its start: a repeat, not a loss. With no local voice the failure is
        raised, and the next reply tries again."""
        if self._local is None or self._clock() >= self._down_until:
            try:
                async with closing_stream(self._hosted(text)) as chunks:
                    async for chunk in chunks:
                        yield chunk
                return
            except Exception as e:
                self._down_until = self._clock() + RETRY_AFTER_S
                status = f" {e.code}" if isinstance(e, urllib.error.HTTPError) else ""  # never the message: it may quote the words
                log.warning("hosted voice %s failed (%s%s)%s", self.provider, type(e).__name__, status,
                            "" if self._local is None else ": using the local voice")
                if self._local is None:
                    raise
        async with closing_stream(self._local.synthesize_pcm(text)) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _hosted(self, text: str) -> AsyncIterator[bytes]:
        """The request runs on its own thread; no wait for its next piece of audio is longer than ``timeout_s``. Closing
        this (a barge-in, a cancelled turn) stops the download at its next piece."""
        loop = asyncio.get_running_loop()
        got: asyncio.Queue[Any] = asyncio.Queue()
        stop = threading.Event()

        def put(item: Any) -> None:
            with contextlib.suppress(RuntimeError):  # the loop is gone: nobody is listening
                loop.call_soon_threadsafe(got.put_nowait, item)

        def fetch() -> None:
            try:
                pieces = self._synth(text)
                try:
                    for piece in pieces:
                        if stop.is_set():
                            return
                        put(piece)
                finally:  # closes the connection
                    getattr(pieces, "close", lambda: None)()
                put(_END)
            except Exception as e:  # noqa: BLE001 - handed to the waiting coroutine
                put(e)

        threading.Thread(target=fetch, daemon=True, name="hosted-voice").start()
        resample = soxr.ResampleStream(self._rate, self.sample_rate, 1, dtype="float32") if self._rate != self.sample_rate else None
        heard = False
        try:
            while True:
                item = await asyncio.wait_for(got.get(), self._timeout_s)
                if isinstance(item, Exception):
                    raise item
                last = item is _END
                audio = np.zeros(0, np.float32) if last else np.asarray(item, dtype=np.float32).reshape(-1)
                if resample is not None:
                    audio = resample.resample_chunk(audio, last=last)
                if len(audio):
                    heard = True
                    yield (np.clip(audio, -1.0, 32767 / 32768) * 32768.0).astype("<i2").tobytes()
                if last:
                    if not heard:
                        raise ValueError("no audio")
                    return
        finally:
            stop.set()
