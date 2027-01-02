"""Per-turn ceiling enforcement and voice-scoped microphone recording, shared by voice satellites."""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from onmysayso_client.people import People, voice_ceiling
from onmysayso_client.recording import check_recording_env, ready_recording_dir
from onmysayso_client.settings import ConfigError
from onmysayso_protocol.messages import SpeakerVoice, voice_is_assumed
from onmysayso_voice.speakerid.picker import KnownBy, judged_from_turn
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, VoiceChannel, counted_roles
from onmysayso_voice.transport import SAMPLE_RATE, Speaker
from onmysayso_voice.transport.core import RECORDING_MAX_S, PersonPicker
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, CallAudioLog, RawAudioCapture

log = logging.getLogger("onmysayso_client.hearing")


class TurnSource(enum.StrEnum):
    """What started a turn on a satellite. ``BUTTON`` is distinct from ``WakeGate``'s ``"engaged"`` game-wait state."""

    BUTTON = "button"
    WAKE = "wake"
    FOLLOWUP = "followup"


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
        self.silent: Callable[[], bool] = lambda: False  # true while the device is set off the record: nothing is written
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

    @property
    def needs_voices(self) -> bool:
        """Records one account, known only by voice: without voice recognition nothing is written."""
        return self._by_voice and not self._all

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
        if self.silent():
            return
        self._roll()
        self._log.event("run_start", identity=account, offset_bytes=self._mic.bytes_written)

    def run_started(self, account: str) -> None:
        if self._all or (not self._by_voice and account == self.account):
            self._begin(account)

    def write(self, account: str, pcm: bytes) -> None:
        if not self.silent() and (self._all or (not self._by_voice and account == self.account)):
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
        return self._open and not self.silent() and (self._all or (not self._by_voice and all(a == self.account for a in accounts)))

    def recognized(self, account: str, pcm: bytes, known: KnownBy | None = None, *, certain: bool = False) -> None:
        """``certain``: by this turn alone. What is only taken for theirs may be somebody else's voice."""
        if not self._open or self.silent():
            return
        if self._all:
            self._log.event("recognized", identity=account, **({} if known is None else {"how": known.how, "why": known.why, "nearest": known.nearest}))
        elif self._by_voice and certain and account.lower() == self.account:
            self._begin(self.account)
            self._mic.write(pcm)

    @property
    def mark(self) -> int:
        return self._log.reply.bytes_written

    def forget(self, heard: bytes, reply_mark: int) -> None:
        """Take a request said off the record, and what was played since, out again."""
        self._mic.forget(heard)
        self._log.reply.erase(reply_mark)
        self._log.event("forgotten")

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

    async def clearly(self, pcm: bytes) -> str | None:
        return await self._picker.clearly(pcm) if hasattr(self._picker, "clearly") else None  # not recorded: it is no turn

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

    @property
    def meeting_restricted(self) -> bool:
        return bool(getattr(self._picker, "meeting_restricted", False))


def _apply_voice_guards(
    inner: Any,
    people: People,
    unknown_ceiling: Tier,
    account: str,
    known: KnownBy | None,
    roles: Mapping[str, Role],
    introduced: Mapping[str, str] | None = None,
) -> tuple[str, bool, Tier, bool]:
    """Apply the ``meeting_restricted`` and ``between`` rules shared by ``CeilingPicker`` and ``CallAccountPicker``.

    Returns ``(account, recognized, ceiling, guarded)`` where ``guarded`` is True when either rule fired
    (so a call must not fall back to the caller's authenticated account or ceiling)."""
    recognized = known.how != "none" if known is not None else account != people.unknown
    between = known.between if known is not None else ()
    if getattr(inner, "meeting_restricted", False):
        return people.unknown, False, Tier.RESTRICTED, True
    is_between = known is not None and (known.why == "between_two" or len(between) >= 2)
    if is_between:
        account = people.unknown
        recognized = False
    if known is not None and known.why == "between_two" and not between:
        return account, False, Tier.RESTRICTED, True  # fail closed when between_two omits the colliding voices
    ceiling = voice_ceiling(people, unknown_ceiling, account, roles, recognized=recognized, between=between, introduced=introduced)
    return account, recognized, ceiling, is_between


class _CapsSoundsAlike:
    """The last word on a turn of somebody named in ``sounds_alike`` who was not clearly ahead of the other: it is an unknown voice's, with no
    more rights than the turn has anyway and than the lowest of them. Everything before this, sessions, introductions and learning
    included, goes as if nobody had been named."""

    _people: People
    _known_by: KnownBy | None
    ceiling: Tier | None
    before_cap = ""  # the account it would have been

    def _capped(self, account: str, known: KnownBy | None, roles: Mapping[str, Role], introduced: Mapping[str, str]) -> str:
        if known is None or not known.not_sure_from or self.ceiling is None:
            return account
        between = known.not_sure_from
        self.ceiling = voice_ceiling(self._people, self.ceiling, self._people.unknown, roles, recognized=False, between=between, introduced=introduced)
        self._known_by = KnownBy("none", "between_two", "", known.saved, between=between)
        self.before_cap = account
        return self._people.unknown


def _session_sounds_alike(people: People, inner: Any, known: KnownBy | None, account: str,
                          introduced: Mapping[str, str] | None = None) -> bool:
    """Whether a turn carried on from somebody's session still sounds like ``account``.

    ``nearest`` alone only says it is not clearly somebody else: a child nobody enrolled passes that. ``alike`` asks for more.
    """
    if known is None or known.how != "session":
        return True
    everyone = {**people.accounts, **people.newcomers, **(introduced or {})}  # somebody introduced by voice counts too
    is_alike = everyone.get(known.nearest) == account and bool(getattr(inner, "alike", False))
    return not voice_is_assumed(SpeakerVoice(how=known.how, why=known.why or None, nearest=known.nearest or None,
                                             saved=known.saved, alike=is_alike))


def _introduced_role_for(
    introduced: Mapping[str, str],
    roles: Mapping[str, Role],
    account: str,
    children: Collection[str] = (),
) -> str | None:
    """Role string from the voice file for a voice-introduced ``account`` (never a configured account), else ``None``."""
    acct = account.strip().lower()
    for name, intro_acct in introduced.items():
        if intro_acct.strip().lower() == acct:
            role = roles.get(name)
            if role is None:
                return None
            return Role.CHILD.value if name in children else role.value
    return None


class CeilingPicker(_CapsSoundsAlike):
    """A ``PersonPicker`` that also says what each turn may do: by whether its voice was recognized, and by the role the voice
    profiles give that person now (they change while this runs)."""

    accepts_defer = True

    def __init__(self, picker: PersonPicker, people: People, *, private: bool, unknown_ceiling: Tier,
                 playback_mode: Callable[[], str] = lambda: "off",
                 turn_source: Callable[[], TurnSource],
                 newcomer_most: Callable[[], Role | None] = lambda: None) -> None:
        self._playback_mode = playback_mode
        self._turn_source, self._newcomer_most = turn_source, newcomer_most
        self.drop = False  # this turn gets no answer
        self._inner: Any = picker
        self._people = people
        self._private = private
        self._unknown_ceiling = unknown_ceiling
        self._roles: dict[str, Role] = {}
        self._introduced: dict[str, str] = {}
        self._had_store, self._read_store = people.profiles.exists(), False  # it was there; it was read at least once
        self._known_by: KnownBy | None = None
        self.ceiling: Tier | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def known_by(self) -> KnownBy | None:
        return self._known_by if self._known_by is not None else getattr(self._inner, "known_by", None)

    def _load_store(self) -> tuple[dict[str, Role], bool]:
        """The roles, and whether they can be relied on. No file yet is a household that has introduced nobody; a file that was there
        and is gone, or one that could never be read, is not."""
        try:
            store = ProfileStore.load(self._people.profiles)
            self._roles = store.roles
            used = {*self._people.accounts.values(), *self._people.newcomers.values(), self._people.unknown}
            self._introduced = {n: v.account for n, v in store.introduced.items() if v.account not in used}
            self._had_store = self._read_store = True
            return self._roles, True
        except FileNotFoundError:
            self._roles = {}
            self._introduced = {}
            return self._roles, not self._had_store
        except (OSError, ValueError, KeyError) as e:
            log.error("the voice profiles cannot be read, the roles read last stay: %s", type(e).__name__)
            self._had_store = True
            return self._roles, self._read_store

    def roles(self) -> dict[str, Role]:
        roles, _ = self._load_store()
        return roles

    def is_introduced_account(self, account: str) -> bool:
        """True when ``account`` belongs to a persisted voice-introduced person (never a configured account)."""
        acct = account.strip().lower()
        return any(a.strip().lower() == acct for a in self._introduced.values())

    def introduced_role_for(self, account: str) -> str | None:
        """Role attested by the local voice file for a voice-introduced ``account``, or ``None``."""
        if not self._read_store and self._had_store:
            self._load_store()
        return _introduced_role_for(self._introduced, self._roles, account, self._people.children)

    def _carried_rights(self, known: KnownBy | None, account: str) -> bool:
        """Whether this turn may have the full rights of who it is taken for. A turn that only goes on from somebody's
        last one must also sound like them (``nearest`` and ``alike``), in both shared and private rooms: in a shared
        room the whole ceiling drops, and in a private room ordinary rights stay while high-harm actions and open
        confirmations are held back by the core. The one place that says so."""
        return _session_sounds_alike(self._people, self._inner, known, account, self._introduced)

    async def pick(self, pcm: bytes, *, defer: bool = False, **words: str) -> str:
        self.ceiling = Tier.RESTRICTED  # while this turn is not judged
        self._known_by, self.before_cap = None, ""
        inner = self._inner
        account = await (inner.pick(pcm, defer=defer, **words) if getattr(inner, "accepts_defer", False) else inner.pick(pcm, **words))
        known = getattr(self._inner, "known_by", None)
        roles, store_ok = await asyncio.to_thread(self._load_store)
        roles = counted_roles(roles, self._introduced, self._newcomer_most())
        account, recognized, self.ceiling, _ = _apply_voice_guards(
            self._inner, self._people, self._unknown_ceiling, account, known, roles, self._introduced,
        )
        self.drop = False
        if not store_ok:
            # Gone or never readable: fails closed like in a call (never counts as "nobody_saved").
            self._known_by = KnownBy("none", "failed", saved=known.saved if known is not None else ())
            self.ceiling = min(self.ceiling, self._unknown_ceiling)
            account = self._people.unknown
            recognized = False
        elif not self._carried_rights(known, account):
            if known is not None and known.how == "session":
                self._known_by = replace(known, nearest="", alike=False)
            if not self._private:
                self.ceiling = min(self.ceiling, voice_ceiling(self._people, self._unknown_ceiling, account, roles, recognized=False, introduced=self._introduced))  # never more than before
        elif known is not None and known.how == "session":
            self._known_by = replace(known, alike=True)
        if self._playback_mode() != "off":
            # Only a voice judged from this very request counts: not a session's, not several short ones joined, not a name.
            judged = judged_from_turn(self._inner, known)
            if not (recognized and judged):  # never more than before: somebody known to be a child stays one
                self.ceiling = min(self.ceiling, voice_ceiling(self._people, self._unknown_ceiling, account, roles, recognized=False, introduced=self._introduced))
                # Only an explicit TurnSource.BUTTON is exempt (never WakeGate's "engaged" or a bare string/typo).
                self.drop = self._turn_source() is not TurnSource.BUTTON
                if self.drop:
                    log.info("playback mode: a voice that was not recognized is not answered")
        return self._capped(account, known, roles, self._introduced)

    def commit_pick(self) -> None:
        if callable(commit := getattr(self._inner, "commit_pick", None)):
            commit()

    def discard_pick(self) -> None:
        self.before_cap = ""
        if callable(discard := getattr(self._inner, "discard_pick", None)):
            discard()


class CallAccountPicker(_CapsSoundsAlike):
    """A ``PersonPicker`` for a call where each participant has an authenticated account, and one account may carry
    several voices (a phone handed around).

    In a call, somebody who says the wake phrase and is not recognised counts as the person whose account it is; what
    follows without the wake phrase and does not sound like that person gets the lowest rights of the account and the
    household's rule for unknown voices, and no private memory. Between two people who sound alike, during an
    introduction and for status questions the rules of ``tests/test_joined_seams.py`` hold unchanged. With the wake
    word "off" the account counts as before, behind the addressed check. When nobody's voice is saved for calls a
    caller uses their own account as-is; missing or unreadable profiles fail closed. A child recognized on a parent's
    account always drops to their own account and ``RESTRICTED``.
    """

    accepts_defer = True
    accepts_default_speaker = True

    def __init__(self, picker: PersonPicker, people: People, *, unknown_ceiling: Tier,
                 newcomer_most: Callable[[], Role | None] = lambda: None,
                 learn_limit: Callable[[str], Awaitable[None]] | None = None) -> None:
        self._newcomer_most, self._learn_limit = newcomer_most, learn_limit
        self._inner: Any = picker
        self._people = people
        self._unknown_ceiling = unknown_ceiling
        self._roles: dict[str, Role] = {}
        self._introduced: dict[str, str] = {}
        self._has_call_voices = True  # fail closed until a profile store load shows none
        self._store_ok = False
        self._known_by: KnownBy | None = None
        self.ceiling: Tier | None = None
        self.drop = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def known_by(self) -> KnownBy | None:
        return self._known_by if self._known_by is not None else getattr(self._inner, "known_by", None)

    def _load_store(self) -> tuple[dict[str, Role], bool, bool]:
        try:
            store = ProfileStore.load(self._people.profiles)
        except FileNotFoundError:
            self._roles = {}
            self._introduced = {}
            self._has_call_voices = True  # missing file after startup fails closed
            self._store_ok = False
            return self._roles, self._has_call_voices, self._store_ok
        except (OSError, ValueError, KeyError) as e:
            log.error("the voice profiles cannot be read, the roles read last stay: %s", type(e).__name__)
            self._has_call_voices = True
            self._store_ok = False
            return self._roles, self._has_call_voices, self._store_ok
        self._roles = store.roles
        used = {*self._people.accounts.values(), *self._people.newcomers.values(), self._people.unknown}
        self._introduced = {n: v.account for n, v in store.introduced.items() if v.account not in used}
        names = (*self._people.accounts, *self._people.newcomers, *self._introduced)
        self._has_call_voices = any(store.prints_for(n, VoiceChannel.CALL) for n in names)
        self._store_ok = True
        return self._roles, self._has_call_voices, self._store_ok

    def roles(self) -> dict[str, Role]:
        roles, _, _ = self._load_store()
        return roles

    def introduced_role_for(self, account: str) -> str | None:
        """Role attested by the local voice file for a voice-introduced ``account``, or ``None``."""
        return _introduced_role_for(self._introduced, self._roles, account, self._people.children)

    def _sounds_like_account(self, inner: Any, known: KnownBy | None, account: str) -> bool:
        """Whether this utterance sounds like ``account`` (this turn's voice, or a session still sounding alike)."""
        if known is None:
            return False
        is_alike = _session_sounds_alike(self._people, inner, known, account, self._introduced) if known.how == "session" else known.alike
        return not voice_is_assumed(SpeakerVoice(how=known.how, why=known.why or None, nearest=known.nearest or None,
                                                 saved=known.saved, alike=is_alike))

    def _mark_session_known_by(self, inner: Any, known: KnownBy | None, account: str) -> None:
        if known is None or known.how != "session":
            return
        if _session_sounds_alike(self._people, inner, known, account, self._introduced):
            self._known_by = replace(known, alike=True)
        else:
            self._known_by = replace(known, nearest="", alike=False)

    async def pick(self, pcm: bytes, *, defer: bool = False, default_speaker: Speaker | None = None, followup: bool = False, **words: str) -> str:
        self.before_cap = ""
        account = await self._pick(pcm, defer=defer, default_speaker=default_speaker, followup=followup, **words)
        return self._capped(account, getattr(self._inner, "known_by", None), self._roles, self._introduced)

    async def _pick(
        self,
        pcm: bytes,
        *,
        defer: bool = False,
        default_speaker: Speaker | None = None,
        followup: bool = False,
        **words: str,
    ) -> str:
        if self._learn_limit is not None and default_speaker is not None:
            await self._learn_limit(default_speaker.identity)  # before any voice is judged by it
        self.ceiling = default_speaker.ceiling if default_speaker is not None else Tier.RESTRICTED
        self.drop = False
        self._known_by = None
        inner = self._inner
        account = await (inner.pick(pcm, defer=defer, **words) if getattr(inner, "accepts_defer", False) else inner.pick(pcm, **words))
        known = getattr(inner, "known_by", None)
        roles, has_call_voices, store_ok = await asyncio.to_thread(self._load_store)
        roles = counted_roles(roles, self._introduced, self._newcomer_most())
        is_between_nonempty = (
            not getattr(inner, "meeting_restricted", False)
            and known is not None
            and (known.why == "between_two" or len(known.between) >= 2)
            and bool(known.between)
            # without the wake phrase nothing but the sound speaks for the caller, so it must be enough like one of the two
            and (known.resembles or not followup)
        )
        unk_ceiling = (
            default_speaker.ceiling
            if is_between_nonempty and default_speaker is not None
            else self._unknown_ceiling
        )
        account, recognized, picked_ceiling, guarded = _apply_voice_guards(
            inner, self._people, unk_ceiling, account, known, roles, self._introduced,
        )
        if guarded:
            # Never fall back to the caller's authenticated account/ceiling while guarded.
            self.ceiling = min(picked_ceiling, default_speaker.ceiling) if default_speaker is not None else picked_ceiling
            return account
        if not store_ok:
            self._known_by = KnownBy("none", "failed", saved=known.saved if known is not None else ())
            self.ceiling = min(default_speaker.ceiling, self._unknown_ceiling) if default_speaker is not None else picked_ceiling
            return self._people.unknown
        if not recognized or account == self._people.unknown:
            no_voices_for_calls = (known is not None and known.why == "nobody_saved") or not has_call_voices
            if no_voices_for_calls:
                self._known_by = (replace(known, how="none", why="nobody_saved", nearest="")
                                  if known is not None else KnownBy("none", "nobody_saved"))
            if default_speaker is not None and (no_voices_for_calls or not followup):
                self.ceiling = default_speaker.ceiling
                return default_speaker.identity
            self.ceiling = min(default_speaker.ceiling, self._unknown_ceiling) if default_speaker is not None else picked_ceiling
            return self._people.unknown
        if default_speaker is not None:
            # Never widen rights beyond the authenticated account's ceiling.
            if picked_ceiling > default_speaker.ceiling:
                self._mark_session_known_by(inner, known, default_speaker.identity)
                self.ceiling = default_speaker.ceiling
                return default_speaker.identity
            # Lowering (e.g. child speaking on a parent's phone) always switches once recognized.
            if picked_ceiling < default_speaker.ceiling:
                self._mark_session_known_by(inner, known, account)
                self.ceiling = picked_ceiling
                return account
            # A follow-up without the wake phrase that does not sound like the account gets unknown rights and no private memory.
            if followup and not self._sounds_like_account(inner, known, account):
                self._mark_session_known_by(inner, known, account)
                self.ceiling = min(default_speaker.ceiling, self._unknown_ceiling)
                return self._people.unknown
            # Same tier (another adult on a parent's phone): switch only when judged from this utterance's voice.
            if judged_from_turn(inner, known):
                self.ceiling = min(default_speaker.ceiling, picked_ceiling)
                return account
            self._mark_session_known_by(inner, known, default_speaker.identity)
            self.ceiling = default_speaker.ceiling
            return default_speaker.identity
        self._mark_session_known_by(inner, known, account)
        self.ceiling = picked_ceiling
        return account

    def commit_pick(self) -> None:
        if callable(commit := getattr(self._inner, "commit_pick", None)):
            commit()

    def discard_pick(self) -> None:
        self.before_cap = ""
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
    ready_recording_dir(environ[DIR_ENV].strip())
    if account == EVERYONE:
        return Recorder(environ[DIR_ENV].strip(), account, reply_rate=reply_rate)
    return Recorder(environ[DIR_ENV].strip(), account, by_voice=people is not None, reply_rate=reply_rate)


class MicLevelLog:
    """Logs the microphone's input level at INFO about once a minute (shown with ``-v``) as a number only (no audio, no words),
    and logs a WARNING when it stays flat."""

    def __init__(self, *, interval_s: float = 60.0, sample_rate: int = SAMPLE_RATE, clock: Callable[[], float] = time.monotonic,
                 logger: logging.Logger | None = None) -> None:
        self._interval_s = interval_s
        self._sample_rate = sample_rate
        self._clock = clock
        self._log = logger or log
        self._window_start: float | None = None
        self._sum_sq = 0
        self._count = 0
        self._min: int | None = None
        self._max: int | None = None
        self.zero_samples = 0  # consecutive exact-zero samples observed
        self.last_dbfs: float | None = None
        self.last_flat = False

    def feed(self, pcm: bytes) -> float | None:
        n = len(pcm) - (len(pcm) % 2)
        if n == 0:
            return None
        samples = np.frombuffer(pcm, dtype="<i2", count=n // 2)
        lo, hi = int(samples.min()), int(samples.max())
        if lo == 0 and hi == 0:
            self.zero_samples += len(samples)
        else:
            self.zero_samples = 0
        wide = samples.astype(np.int64)  # int16 squares overflow anything narrower
        self._sum_sq += int(wide @ wide)
        self._count += len(samples)
        self._min = lo if self._min is None else min(self._min, lo)
        self._max = hi if self._max is None else max(self._max, hi)
        now = self._clock()
        if self._window_start is None:
            self._window_start = now
            return None
        elapsed = now - self._window_start
        if elapsed < self._interval_s:
            return None
        rms = math.sqrt(self._sum_sq / self._count) / 32768.0
        dbfs = max(-96.0, 20.0 * math.log10(rms)) if rms > 0.0 else -96.0
        flat = self._min == self._max
        audio_s = self._count / self._sample_rate
        self.last_dbfs, self.last_flat = dbfs, flat
        if flat:
            self._log.warning("microphone input level stayed flat at %.1f dBFS across %.1f s of audio", dbfs, audio_s)
        else:
            self._log.info("microphone input level: %.1f dBFS", dbfs)
        self._window_start = now
        self._sum_sq = 0
        self._count = 0
        self._min = self._max = None
        return dbfs
