"""Records the microphone when that is asked for."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from librarian_client.recording import check_recording_env
from librarian_client.settings import ConfigError
from librarian_voice.transport import SAMPLE_RATE
from librarian_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, CallAudioLog, RawAudioCapture

log = logging.getLogger("esphome_satellite.hearing")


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
