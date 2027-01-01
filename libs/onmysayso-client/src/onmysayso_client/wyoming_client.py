"""Wyoming speech servers as the voice core's ``Transcriber`` and ``Synthesizer`` (Whisper, Chatterbox and compatible).

Wyoming ASR is one request per utterance: Transcribe, AudioStart, AudioChunk..., AudioStop, then a Transcript. TTS is one
Synthesize request per text; the server streams AudioStart, AudioChunk... and AudioStop, and each chunk is passed on as it
arrives. Every failure is a ``WyomingError``; nothing said is ever in it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any

from onmysayso_voice.stt_hints import bound_words, clean_words, hint_prompt
from onmysayso_voice.transport.careful_stt import TranscriptResult
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.tts import Synthesize, SynthesizeVoice

WIRE_RATE, WIRE_WIDTH, WIRE_CHANNELS = 16000, 2, 1  # what Wyoming Whisper expects
CHUNK_SAMPLES = 1600  # 100 ms
DEFAULT_MAX_HINTS = 128
DEFAULT_MAX_HINT_BYTES = 2048


class WyomingError(ConnectionError):
    """A speech server could not be reached or broke the protocol. ``retryable`` is False for a wrong setting."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class WyomingTranscriber:
    def __init__(self, host: str, port: int, *, language: str = "en", timeout: float = 30.0,
                 names: Sequence[str] = (), terms: Sequence[str] = (),
                 max_hints: int = DEFAULT_MAX_HINTS, max_hint_bytes: int = DEFAULT_MAX_HINT_BYTES,
                 client_factory: Callable[[str, int], Any] = AsyncTcpClient) -> None:
        if max_hints < 0 or max_hint_bytes < 0:
            raise ValueError("max_hints and max_hint_bytes must be non-negative")
        self._host, self._port, self._language, self._timeout = host, port, language, timeout
        self._max_hints, self._max_hint_bytes = max_hints, max_hint_bytes
        self._client_factory = client_factory
        self._names: tuple[str, ...] = clean_words(names)
        self._terms: tuple[str, ...] = clean_words(terms)

    def set_hints(self, names: Sequence[str] = (), terms: Sequence[str] = ()) -> None:
        """Replace recognition bias hints (names take priority over terms). Never logged."""
        self._names = clean_words(names)
        self._terms = clean_words(terms)

    def _bound_pair(self, names: tuple[str, ...], terms: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        kept_names = bound_words(names, max_count=self._max_hints, max_bytes=self._max_hint_bytes)
        used_bytes = sum(len(w.encode("utf-8")) for w in kept_names)
        seen = {w.casefold() for w in kept_names}
        kept_terms = bound_words(
            (t for t in terms if t.casefold() not in seen),
            max_count=max(0, self._max_hints - len(kept_names)),
            max_bytes=max(0, self._max_hint_bytes - used_bytes),
        )
        return kept_names, kept_terms

    @property
    def hints(self) -> tuple[str, ...]:
        """Current bounded recognition bias hints (names then terms). Never logged."""
        names, terms = self._bound_pair(self._names, self._terms)
        return (*names, *terms)

    async def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        """16 kHz mono 16-bit PCM -> text, bounded by the timeout."""
        return (await self.transcribe_with_hints(pcm, language)).text

    async def transcribe_with_hints(self, pcm: bytes, language: str | None = None) -> TranscriptResult:
        """16 kHz mono 16-bit PCM -> ``TranscriptResult`` carrying this request's own hint state."""
        try:
            return await asyncio.wait_for(self._transcribe(pcm, language or self._language), timeout=self._timeout)
        except (OSError, asyncio.TimeoutError, EOFError) as e:
            raise WyomingError(f"Wyoming STT {self._host}:{self._port} failed: {type(e).__name__}") from e

    async def _transcribe(self, pcm: bytes, language: str) -> TranscriptResult:
        names, terms = self._bound_pair(self._names, self._terms)
        sent = (*names, *terms)
        sent_hints = bool(sent)
        if sent_hints:
            prompt = hint_prompt(sent)
            event = Transcribe(
                language=language,
                transcript_names=list(names) or None,
                transcript_terms=list(terms) or None,
                context={"initial_prompt": prompt} if prompt else None,
            ).event()
        else:
            event = Transcribe(language=language).event()
        client = self._client_factory(self._host, self._port)
        async with client:
            await client.write_event(event)
            await client.write_event(AudioStart(rate=WIRE_RATE, width=WIRE_WIDTH, channels=WIRE_CHANNELS).event())
            step = CHUNK_SAMPLES * WIRE_WIDTH
            for i in range(0, len(pcm), step):
                await client.write_event(AudioChunk(rate=WIRE_RATE, width=WIRE_WIDTH, channels=WIRE_CHANNELS,
                                                    audio=pcm[i:i + step]).event())
            await client.write_event(AudioStop().event())
            while (event := await client.read_event()) is not None:
                if Transcript.is_type(event.type):
                    tr = Transcript.from_event(event)
                    used = bool(
                        sent_hints and isinstance(tr.context, dict) and tr.context.get("hints_used") is True
                    )
                    return TranscriptResult(text=tr.text.strip(), hints_used=used, hints=sent if used else ())
        raise EOFError("server closed before sending a transcript")


class WyomingSynthesizer:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        context: dict[str, Any] | None = None,
        sample_rate: int = 24000,
        accept_server_format: bool = False,
        timeout: float = 30.0,
        client_factory: Callable[[str, int], Any] = AsyncTcpClient,
    ) -> None:
        self._host, self._port, self._voice, self._speaker = host, port, voice, speaker
        self._context, self.sample_rate = context, sample_rate
        self._accept_server_format = accept_server_format
        self._client_factory, self._timeout = client_factory, timeout
        self.audio_format: tuple[int, int, int] | None = None

    async def synthesize_pcm(self, text: str, on_start: Callable[[], None] | None = None) -> AsyncGenerator[bytes]:
        """The text as raw 16-bit PCM chunks as the server streams them (mono at ``sample_rate`` unless
        ``accept_server_format=True``). ``on_start`` runs once the server's AudioStart has been checked."""
        self.audio_format = None
        voice = (
            SynthesizeVoice(name=self._voice, speaker=self._speaker)
            if self._voice is not None or self._speaker is not None
            else None
        )
        try:
            async with contextlib.AsyncExitStack() as stack:  # connect and every read are bounded: a stalled host fails
                client = await asyncio.wait_for(stack.enter_async_context(self._client_factory(self._host, self._port)),
                                                self._timeout)
                await client.write_event(Synthesize(text=text, voice=voice, context=self._context).event())
                started = False
                while (event := await asyncio.wait_for(client.read_event(), self._timeout)) is not None:
                    if AudioStart.is_type(event.type):
                        start = AudioStart.from_event(event)
                        if self._accept_server_format:
                            if start.width != 2 or start.channels < 1 or start.rate <= 0:
                                raise WyomingError(
                                    f"Wyoming TTS sent unsupported {start.rate} Hz/{start.channels} ch/{start.width * 8}-bit",
                                    retryable=False,
                                )
                        elif (start.rate, start.channels, start.width) != (self.sample_rate, 1, 2):
                            raise WyomingError(
                                f"Wyoming TTS sent {start.rate} Hz/{start.channels} ch/{start.width * 8}-bit; "
                                f"configured {self.sample_rate} Hz mono 16-bit (set [tts] sample_rate)", retryable=False)
                        self.audio_format = (start.rate, start.channels, start.width)
                        if on_start is not None:
                            on_start()
                        started = True
                    elif AudioChunk.is_type(event.type) and started:
                        yield AudioChunk.from_event(event).audio
                    elif Error.is_type(event.type):
                        raise WyomingError(f"Wyoming TTS error: {Error.from_event(event).text}")
                    elif AudioStop.is_type(event.type):
                        if not started:
                            raise WyomingError("Wyoming TTS sent AudioStop before AudioStart")
                        return
        except WyomingError:
            raise
        except TimeoutError as e:
            raise WyomingError(f"Wyoming TTS {self._host}:{self._port} timed out after {self._timeout:g}s") from e
        except (OSError, EOFError) as e:
            raise WyomingError(f"Wyoming TTS {self._host}:{self._port} failed: {type(e).__name__}") from e
        raise WyomingError("Wyoming TTS closed before AudioStop")
