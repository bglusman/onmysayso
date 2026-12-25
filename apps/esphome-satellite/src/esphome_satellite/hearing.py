"""Records the microphone when that is asked for."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

from esphome_satellite.config import People
from librarian_client.recording import check_recording_env
from librarian_client.settings import ConfigError
from librarian_voice.speakerid.picker import KnownBy
from librarian_voice.transport import SAMPLE_RATE
from librarian_voice.transport.core import RECORDING_MAX_S, PersonPicker
from librarian_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, CallAudioLog, RawAudioCapture

log = logging.getLogger("esphome_satellite.hearing")


class Recorder:
    """The microphone of ONE consenting account, as the device sent it, in the layout of the call recorder. Other people's runs are
    left out: their wake word is not a consent. ``by_voice``: what is kept is the very sound that was recognized as that account's
    (``recognized``), and nothing else the microphone heard. ``EVERYONE`` as the account: all runs are kept, with whose they were."""

    def __init__(self, directory: str, account: str, *, by_voice: bool = False, reply_rate: int = SAMPLE_RATE) -> None:
        self.account, self._by_voice, self._open, self._all = account, by_voice, True, account == EVERYONE
        self._directory, self._reply_rate = directory, reply_rate
        self._log, self._mic = self._start()

    def _start(self) -> tuple[CallAudioLog, RawAudioCapture]:
        log_ = CallAudioLog(self._directory, self._reply_rate)  # which also deletes what is too old
        try:
            mic = RawAudioCapture(str(log_.path), self.account)
        except BaseException:
            log_.close()
            raise
        log_.event("microphone_start", identity=self.account, file=mic.path.name, rate=SAMPLE_RATE)
        return log_, mic

    @property
    def failed(self) -> bool:
        return self._mic.failed

    def _roll(self) -> None:
        """This program runs for months. Retention deletes whole recordings, so one covers a day at most."""
        if time.monotonic() - self._log.opened < RECORDING_MAX_S:
            return
        old = self._log, self._mic
        try:
            self._log, self._mic = self._start()
        except OSError as e:
            log.error("a new recording could not be started, the old one goes on: %s", e)
            return
        old[1].close()
        old[0].close()

    def _begin(self, account: str) -> None:
        self._roll()
        self._log.event("run_start", identity=account, offset_bytes=self._mic.bytes_written)

    def run_started(self, account: str) -> None:
        if self._all or (not self._by_voice and account == self.account):
            self._begin(account)

    def write(self, account: str, pcm: bytes) -> None:
        if self._all or (not self._by_voice and account == self.account):
            self._mic.write(pcm)

    # A reply that can be talked over: what it was, and where in the microphone's sound it began and ended.
    def reply_started(self, whose: tuple[str, ...], *, announcement: bool) -> None:
        self.note(whose, "reply_start", announcement=announcement, reply_offset_bytes=self._log.reply.bytes_written)

    def reply(self, whose: tuple[str, ...], pcm: bytes) -> None:
        if self.keeps(*whose):
            self._log.reply.write(pcm)

    def reply_ended(self, whose: tuple[str, ...]) -> None:
        self.note(whose, "reply_end", reply_offset_bytes=self._log.reply.bytes_written)

    def note(self, whose: tuple[str, ...], event: str, **details: object) -> None:
        if self.keeps(*whose):
            self._log.event(event, offset_bytes=self._mic.bytes_written, **details)

    def keeps(self, *accounts: str) -> bool:
        return self._open and (self._all or (not self._by_voice and all(a == self.account for a in accounts)))

    def recognized(self, account: str, pcm: bytes, known: KnownBy | None = None, *, certain: bool = False) -> None:
        """``certain``: by this turn alone. What is only taken for theirs may be somebody else's voice."""
        if not self._open:
            return
        if self._all:
            self._log.event("recognized", identity=account, **({} if known is None else {"how": known.how, "why": known.why, "nearest": known.nearest}))
        elif self._by_voice and certain and account.lower() == self.account:
            self._begin(self.account)
            self._mic.write(pcm)

    def close(self) -> None:
        self._open = False
        self._mic.close()
        self._log.close()


class RecordingPicker:
    """A ``PersonPicker`` that hands each request to the recorder together with whose it is, so that the two cannot be mixed up."""

    def __init__(self, picker: PersonPicker, recorder: Recorder) -> None:
        self._picker: Any = picker
        self._recorder = recorder
        self.accepts_text = getattr(picker, "accepts_text", False)

    async def pick(self, pcm: bytes, **words: str) -> str:
        account = await self._picker.pick(pcm, **words)
        self._recorder.recognized(account, pcm, self.known_by, certain=getattr(self._picker, "certain", False))
        return account

    @property
    def known_by(self) -> KnownBy | None:
        return getattr(self._picker, "known_by", None)


def make_recorder(environ: Mapping[str, str], accounts: list[str], *, private: bool, people: People | None = None, reply_rate: int = SAMPLE_RATE) -> Recorder | None:
    if not check_recording_env(environ, log=log).enabled:
        return None
    account = environ[ACCOUNT_ENV].strip()
    if not private:
        raise ConfigError(f"recording is on but [room] kind is \"shared\": nobody there has agreed to it. Unset {DIR_ENV}")
    if account == EVERYONE:
        return Recorder(environ[DIR_ENV].strip(), account, reply_rate=reply_rate)
    if account not in accounts:
        raise ConfigError(f"{ACCOUNT_ENV} is not an account of this device: nothing would be recorded")
    if people is not None and (account == people.unknown or account not in people.accounts.values()):
        raise ConfigError(f"{ACCOUNT_ENV} must be the account of one of the voices in [people] accounts, and not `unknown`: only a "
                          "recognized voice is recorded")
    return Recorder(environ[DIR_ENV].strip(), account, by_voice=people is not None, reply_rate=reply_rate)
