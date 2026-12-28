"""Records the microphone when that is asked for."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from esphome_satellite.config import Config, People
from onmysayso_client.recording import check_recording_env
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier
from onmysayso_voice.transport import SAMPLE_RATE
from onmysayso_voice.transport.core import RECORDING_MAX_S, PersonPicker
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, CallAudioLog, RawAudioCapture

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

    @property
    def certain(self) -> bool:
        return bool(getattr(self._picker, "certain", False))

    @property
    def alike(self) -> bool:
        return bool(getattr(self._picker, "alike", False))


class CeilingPicker:
    """A ``PersonPicker`` that also says what each turn may do: by whether its voice was recognized, and by the role the voice
    profiles give that person now (they change while this runs)."""

    def __init__(self, picker: PersonPicker, cfg: Config, *, playback_mode: Callable[[], str] = lambda: "off") -> None:
        assert cfg.people is not None
        self._playback_mode = playback_mode
        self.drop = False  # this turn gets no answer
        self._inner: Any = picker
        self._cfg, self._profiles, self._unknown = cfg, cfg.people.profiles, cfg.people.unknown
        self._roles: dict[str, Role] = {}
        self.ceiling: Tier | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def roles(self) -> dict[str, Role]:
        try:
            self._roles = ProfileStore.load(self._profiles).roles
        except FileNotFoundError:
            self._roles = {}
        except (OSError, ValueError, KeyError) as e:
            log.error("the voice profiles cannot be read, the roles read last stay: %s", type(e).__name__)
        return self._roles

    def _carried_rights(self, known: KnownBy | None, account: str) -> bool:
        """Whether this turn may have the rights of who it is taken for. In a shared room a turn that only goes on from
        somebody's last one must also sound like them, or a child's "yes" right after an adult would run as the adult. In a
        private room it goes on as theirs. The one place that says so, for a household's policy to decide later."""
        if known is None or known.how != "session" or self._cfg.private:
            return True
        # ``nearest`` alone only says it is not clearly somebody else: a child nobody enrolled passes that. ``alike`` asks for more.
        assert self._cfg.people is not None
        everyone = {**self._cfg.people.accounts, **self._cfg.people.newcomers}  # somebody introduced by voice counts too
        return everyone.get(known.nearest) == account and bool(getattr(self._inner, "alike", False))

    async def pick(self, pcm: bytes, **words: str) -> str:
        self.ceiling = Tier.RESTRICTED  # while this turn is not judged
        account = await self._inner.pick(pcm, **words)
        known = getattr(self._inner, "known_by", None)
        recognized = known.how != "none" if known is not None else account != self._unknown
        roles = await asyncio.to_thread(self.roles)
        self.ceiling = self._cfg.ceiling(account, roles, recognized=recognized)
        self.drop = False
        if not self._carried_rights(known, account):
            self.ceiling = min(self.ceiling, self._cfg.ceiling(account, roles, recognized=False))  # never more than before
        if self._playback_mode() != "off":
            # Only a voice judged from this very request counts: not a session's, not several short ones joined, not a name.
            judged = known is None or (known.how == "voice" and bool(getattr(self._inner, "certain", False)))
            if not (recognized and judged):  # never more than before: somebody known to be a child stays one
                self.ceiling = min(self.ceiling, self._cfg.ceiling(account, roles, recognized=False))
                # Only a voice nobody is: somebody recognized a moment ago who says "pause" is still answered, with less.
                self.drop = self._cfg.playback.ignore_unknown and not recognized
                if self.drop:
                    log.info("playback mode: a voice that was not recognized is not answered")
        return account


def make_recorder(environ: Mapping[str, str], accounts: list[str], *, consent: bool, people: People | None = None, reply_rate: int = SAMPLE_RATE) -> Recorder | None:
    if not check_recording_env(environ, log=log).enabled:
        return None
    account = environ[ACCOUNT_ENV].strip()
    if not consent:
        raise ConfigError("recording is on but [recording] consent is not true: set it once the people who can be heard have "
                          f"agreed, or unset {DIR_ENV}")
    if account == EVERYONE:
        return Recorder(environ[DIR_ENV].strip(), account, reply_rate=reply_rate)
    if account not in accounts:
        raise ConfigError(f"{ACCOUNT_ENV} is not an account of this device: nothing would be recorded")
    if people is not None and (account == people.unknown or account not in people.accounts.values()):
        raise ConfigError(f"{ACCOUNT_ENV} must be the account of one of the voices in [people] accounts, and not `unknown`: only a "
                          "recognized voice is recorded")
    return Recorder(environ[DIR_ENV].strip(), account, by_voice=people is not None, reply_rate=reply_rate)
