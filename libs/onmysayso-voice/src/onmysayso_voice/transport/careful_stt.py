"""Around any speech recognizer: drops the words it is known to invent from a click, a breath or a hum."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from onmysayso_voice.stt_filter import DEFAULT_KNOWN_PHRASES, FilterConfig, SttFilter, Utterance
from onmysayso_voice.transport.types import SAMPLE_RATE

if TYPE_CHECKING:
    from onmysayso_voice.transport.core import Transcriber

log = logging.getLogger("onmysayso_voice.transport")
# What a model invents when a microphone has just opened and nobody speaks, besides what the filter knows.
MORE_PHRASES = ["bye bye"]


class CarefulTranscriber:
    """Whisper writes "Thank you." for a click. Such a phrase counts only when there was clear speech. A plain yes, no or okay
    always counts: to lose a quiet answer is worse than to hear one too many."""

    def __init__(self, inner: Transcriber) -> None:
        known = {k: list(v) for k, v in DEFAULT_KNOWN_PHRASES.items()}
        known["whisper"] += MORE_PHRASES
        self._inner, self._filter = inner, SttFilter(FilterConfig(known_phrases=known))

    async def transcribe(self, pcm: bytes) -> str:
        text = await self._inner.transcribe(pcm)
        uses_hints = getattr(self._inner, "hints_used", False) is True
        raw_hints = getattr(self._inner, "hints", ()) if uses_hints else ()
        hints = tuple(h for h in raw_hints if isinstance(h, str)) if isinstance(raw_hints, (tuple, list)) else ()
        audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2")
        d = self._filter.decide(Utterance(text, "whisper", audio=audio, expecting_yes_no=True, hint_words=hints))
        rms = 20 * np.log10(max(1e-5, float(np.sqrt(np.mean((audio / 32768.0) ** 2))))) if len(audio) else -100.0
        log.info("utterance %.2f s at %.0f dBFS, evidence %s: %s", len(audio) / SAMPLE_RATE, rms, d.evidence, d.reason)  # never the words
        return text if d.keep else ""
