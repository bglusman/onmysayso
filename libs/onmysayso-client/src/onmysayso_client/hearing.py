"""Per-turn ceiling enforcement and voice-scoped microphone recording, shared by voice satellites."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from onmysayso_client.people import People, voice_ceiling
from onmysayso_client.recording import check_recording_env
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.picker import KnownBy, judged_from_turn
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier
from onmysayso_voice.transport import SAMPLE_RATE, Speaker
from onmysayso_voice.transport.core import RECORDING_MAX_S, PersonPicker
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, CallAudioLog, RawAudioCapture

log = logging.getLogger("onmysayso_client.hearing")


class Ear:
    """Whose conversation a shared microphone is in (``speaker``) and whose stream receives its audio (``identity``)."""

    def __init__(self, speakers: Sequence[Speaker], reset: Callable[[str], None]) -> None:
        self.speakers, self.speaker, self.identity, self._reset = list(speakers), speakers[0], speakers[0].identity, reset

    def point_to(self, account: str, *, default_if_missing: bool = False) -> None:
        self.speaker = next((s for s in self.speakers if s.identity == account.lower()), self.speakers[0] if default_if_missing else self.speaker)

    def follow(self, *, idle: bool = True) -> bool:
        if self.identity == self.speaker.identity or not idle:
            return False
        self._reset(self.identity)
        self.identity = self.speaker.identity
        return True

    def reset(self, to: str | None = None) -> None:
        self.point_to(self.speakers[0].identity if to is None else to, default_if_missing=True)
        self.follow()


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

    accepts_defer = True

    def __init__(self, picker: PersonPicker, recorder: Recorder) -> None:
        self._picker: Any = picker
        self._recorder = recorder
        self.accepts_text = getattr(picker, "accepts_text", False)
        self._pending: tuple[str, bytes, KnownBy | None, bool] | None = None

    async def pick(self, pcm: bytes, *, defer: bool = False, **words: str) -> str:
        self._pending = None
        inner = self._picker
        account = await (inner.pick(pcm, defer=defer, **words) if getattr(inner, "accepts_defer", False) else inner.pick(pcm, **words))
        if defer:
            self._pending = (account, pcm, self.known_by, getattr(inner, "certain", False))
        else:
            self._recorder.recognized(account, pcm, self.known_by, certain=getattr(inner, "certain", False))
        return account

    def commit_pick(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            account, pcm, known, certain = pending
            self._recorder.recognized(account, pcm, known, certain=certain)
        if callable(commit := getattr(self._picker, "commit_pick", None)):
            commit()

    def discard_pick(self) -> None:
        self._pending = None
        if callable(discard := getattr(self._picker, "discard_pick", None)):
            discard()

    @property
    def known_by(self) -> KnownBy | None:
        return getattr(self._picker, "known_by", None)

    @property
    def certain(self) -> bool:
        return bool(getattr(self._picker, "certain", False))

    @property
    def alike(self) -> bool:
        return bool(getattr(self._picker, "alike", False))

    @property
    def too_short(self) -> bool:
        return bool(getattr(self._picker, "too_short", False))


class CeilingPicker:
    """A ``PersonPicker`` that also says what each turn may do: by whether its voice was recognized, and by the role the voice
    profiles give that person now (they change while this runs)."""

    accepts_defer = True

    def __init__(self, picker: PersonPicker, people: People, *, private: bool, unknown_ceiling: Tier,
                 ignore_unknown: bool = False, playback_mode: Callable[[], str] = lambda: "off") -> None:
        self._playback_mode = playback_mode
        self.drop = False  # this turn gets no answer
        self._inner: Any = picker
        self._people = people
        self._private = private
        self._unknown_ceiling = unknown_ceiling
        self._ignore_unknown = ignore_unknown
        self._roles: dict[str, Role] = {}
        self.ceiling: Tier | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def roles(self) -> dict[str, Role]:
        try:
            self._roles = ProfileStore.load(self._people.profiles).roles
        except FileNotFoundError:
            self._roles = {}
        except (OSError, ValueError, KeyError) as e:
            log.error("the voice profiles cannot be read, the roles read last stay: %s", type(e).__name__)
        return self._roles

    def _carried_rights(self, known: KnownBy | None, account: str) -> bool:
        """Whether this turn may have the rights of who it is taken for. In a shared room a turn that only goes on from
        somebody's last one must also sound like them, or a child's "yes" right after an adult would run as the adult. In a
        private room it goes on as theirs. The one place that says so, for a household's policy to decide later."""
        if known is None or known.how != "session" or self._private:
            return True
        # ``nearest`` alone only says it is not clearly somebody else: a child nobody enrolled passes that. ``alike`` asks for more.
        everyone = {**self._people.accounts, **self._people.newcomers}  # somebody introduced by voice counts too
        return everyone.get(known.nearest) == account and bool(getattr(self._inner, "alike", False))

    async def pick(self, pcm: bytes, *, defer: bool = False, **words: str) -> str:
        self.ceiling = Tier.RESTRICTED  # while this turn is not judged
        inner = self._inner
        account = await (inner.pick(pcm, defer=defer, **words) if getattr(inner, "accepts_defer", False) else inner.pick(pcm, **words))
        known = getattr(self._inner, "known_by", None)
        recognized = known.how != "none" if known is not None else account != self._people.unknown
        roles = await asyncio.to_thread(self.roles)
        self.ceiling = voice_ceiling(self._people, self._unknown_ceiling, account, roles, recognized=recognized)
        self.drop = False
        if not self._carried_rights(known, account):
            self.ceiling = min(self.ceiling, voice_ceiling(self._people, self._unknown_ceiling, account, roles, recognized=False))  # never more than before
        if self._playback_mode() != "off":
            # Only a voice judged from this very request counts: not a session's, not several short ones joined, not a name.
            judged = judged_from_turn(self._inner, known)
            if not (recognized and judged):  # never more than before: somebody known to be a child stays one
                self.ceiling = min(self.ceiling, voice_ceiling(self._people, self._unknown_ceiling, account, roles, recognized=False))
                # Only a voice nobody is: somebody recognized a moment ago who says "pause" is still answered, with less.
                self.drop = self._ignore_unknown and not recognized
                if self.drop:
                    log.info("playback mode: a voice that was not recognized is not answered")
        return account

    def commit_pick(self) -> None:
        if callable(commit := getattr(self._inner, "commit_pick", None)):
            commit()

    def discard_pick(self) -> None:
        if callable(discard := getattr(self._inner, "discard_pick", None)):
            discard()


def check_recorder_account(account: str, accounts: list[str], *, consent: bool, people: People | None = None) -> None:
    """Validate whether ``account`` may be recorded under the current device and ``[people]`` rules."""
    if not consent:
        raise ConfigError("recording is on but [recording] consent is not true: set it once the people who can be heard have "
                          f"agreed, or unset {DIR_ENV}")
    if account == EVERYONE:
        return
    if account not in accounts:
        raise ConfigError(f"{ACCOUNT_ENV} is not an account of this device: nothing would be recorded")
    if people is not None and (account == people.unknown or account not in people.accounts.values()):
        raise ConfigError(f"{ACCOUNT_ENV} must be the account of one of the voices in [people] accounts, and not `unknown`: only a "
                          "recognized voice is recorded")


def make_recorder(environ: Mapping[str, str], accounts: list[str], *, consent: bool, people: People | None = None, reply_rate: int = SAMPLE_RATE) -> Recorder | None:
    if not check_recording_env(environ, log=log).enabled:
        return None
    account = environ[ACCOUNT_ENV].strip()
    check_recorder_account(account, accounts, consent=consent, people=people)
    if account == EVERYONE:
        return Recorder(environ[DIR_ENV].strip(), account, reply_rate=reply_rate)
    return Recorder(environ[DIR_ENV].strip(), account, by_voice=people is not None, reply_rate=reply_rate)
