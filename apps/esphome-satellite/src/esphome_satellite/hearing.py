"""Around the speech recognizer: drops words it is known to invent from a noise, and records the microphone when that is asked for."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np

from librarian_client.recording import check_recording_env
from librarian_client.settings import ConfigError
from librarian_voice.stt_filter import DEFAULT_KNOWN_PHRASES, FilterConfig, SttFilter, Utterance
from librarian_voice.transport import SAMPLE_RATE, Transcriber
from librarian_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, CallAudioLog, RawAudioCapture

log = logging.getLogger("esphome_satellite.hearing")
# What a model invents when a microphone has just opened and nobody speaks, besides what the filter knows.
MORE_PHRASES = ["bye bye", "bye-bye"]


class CarefulTranscriber:
    """Whisper writes "Thank you." for a click or a breath. Such a phrase counts only when there was clear speech."""

    def __init__(self, inner: Transcriber) -> None:
        known = {k: list(v) for k, v in DEFAULT_KNOWN_PHRASES.items()}
        known["whisper"] += MORE_PHRASES
        self._inner, self._filter = inner, SttFilter(FilterConfig(known_phrases=known))

    async def transcribe(self, pcm: bytes) -> str:
        text = await self._inner.transcribe(pcm)
        audio = np.frombuffer(pcm, "<i2")
        d = self._filter.decide(Utterance(text, "whisper", audio=audio))
        rms = 20 * np.log10(max(1e-5, float(np.sqrt(np.mean((audio / 32768.0) ** 2))))) if len(audio) else -100.0
        log.info("utterance %.2f s at %.0f dBFS, evidence %s: %s", len(audio) / SAMPLE_RATE, rms, d.evidence, d.reason)  # never the words
        return text if d.keep else ""


class Recorder:
    """The microphone of ONE consenting account, as the device sent it, in the layout of the call recorder. Other people's runs are
    left out: their wake word is not a consent."""

    def __init__(self, directory: str, account: str) -> None:
        self.account = account
        self._log = CallAudioLog(directory, SAMPLE_RATE)
        self._mic = RawAudioCapture(str(self._log.path), account)
        self._log.event("microphone_start", identity=account, file=self._mic.path.name, rate=SAMPLE_RATE)

    def run_started(self, account: str) -> None:
        if account == self.account:
            self._log.event("run_start", offset_bytes=self._mic.bytes_written)

    def write(self, account: str, pcm: bytes) -> None:
        if account == self.account:
            self._mic.write(pcm)

    def close(self) -> None:
        self._mic.close()
        self._log.close()


def make_recorder(environ: Mapping[str, str], accounts: list[str], *, private: bool) -> Recorder | None:
    if not check_recording_env(environ, log=log).enabled:
        return None
    account = environ[ACCOUNT_ENV].strip()
    if not private:
        raise ConfigError(f"recording is on but [room] kind is \"shared\": nobody there has agreed to it. Unset {DIR_ENV}")
    if account not in accounts:
        raise ConfigError(f"{ACCOUNT_ENV} is not an account of this device: nothing would be recorded")
    return Recorder(environ[DIR_ENV].strip(), account)
