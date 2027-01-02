"""Which person of a room is speaking, by voice, turn by turn.

For one microphone that several people share. An unclear voice is nobody's: it gets the room's ``unknown`` account, never the
person a wake word or a button stands for. Pure numpy; the embedder is injected.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from onmysayso_voice.speakerid.policy import ROLE_TIER, Decision, Policy, ProfileStore, Role, VoiceChannel, close_map, counted_roles, decide, unclear_pair
from onmysayso_voice.speakerid.windows import MODEL_RATE

log = logging.getLogger("onmysayso_voice.speakerid.picker")
PIECE_S = 3.0  # what is learned from a longer recording is cut into pieces of about this length
MIN_RMS = 0.005  # quieter than this is not speech
MOST_UNCLEAR = 2  # turns before this one that it is added to
JOIN_S = 60.0  # and how long they are kept

Embed = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Limits:
    """How easily a voice is taken for a saved one. Cosine scores of the default model ("campplus")."""

    threshold: float = 0.4
    margin: float = 0.05
    short_threshold: float = 0.3
    joined_threshold: float = 0.5
    joined_margin: float = 0.05
    keep_s: float = 180.0
    stay_threshold: float = 0.15
    judge_s: float = 2.5  # about two seconds of voice and the half second before it
    close_call_ends: bool = False


SENSITIVITY = {"relaxed": Limits(0.3, 0.05, 0.2, 0.4, 0.05, 300.0, 0.1, 2.5, False), "balanced": Limits(),
               "strict": Limits(0.5, 0.1, 0.4, 0.55, 0.1, 60.0, 0.25, 0.0, True)}


@dataclass(frozen=True)
class KnownBy:
    """How a picker knows whose turn this is, or why it does not: the assistant is told, so that it does not make something up when
    it is asked. It says nothing about what the turn may do."""

    how: str  # voice | session (recognized a moment ago, and nothing since says that it is somebody else) | name (said, and the voice fits it) | none
    why: str = ""  # of none: too_short | not_alike | between_two | nobody_saved | failed
    nearest: str = ""  # of none: the one it sounds most like, when that is more than chance. Of session: that person, when it sounds clearly most like them
    saved: tuple[str, ...] = ()  # the people of this device who have a saved voice
    between: tuple[str, ...] = ()  # when why == "between_two": the close pair it could be
    resembles: bool = False  # when between: the sound itself was enough like one of them to count
    not_sure_from: tuple[str, ...] = ()  # people named in ``sounds_alike``, this one included, that this turn is not clearly apart from
    alike: bool | None = None  # when how == "session": whether the utterance itself cleared short_threshold for that person


def judged_from_turn(picker: object, known: KnownBy | None) -> bool:
    """Whether ``picker`` judged this turn from this utterance's voice alone (never session, joined, or name).
    Fails closed when ``known`` is None."""
    return known is not None and known.how == "voice" and bool(getattr(picker, "certain", False))


_WHY = {"ambiguous_lower_tier": "between_two", "ambiguous_same_tier": "between_two",
        "ambiguous_adult_unlabelled": "between_two", "below_threshold": "not_alike", "too_short": "too_short",
        "no_profiles": "nobody_saved", "ok": "not_alike"}  # ok: recognized, but nobody of this device


def samples_of(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768


class VoicePicker:
    """``accounts``: enrolled voice -> account. ``unknown``: the account of a voice that is not clearly one of them.

    Who was recognized stays recognized: after a match the next turns are that person's, however short or weak, until a turn is at least as much
    like another saved voice, and enough for ``policy``, or a turn of at least ``judge_s`` is less than ``stay_threshold`` like them, or for ``keep_s`` (0: every
    turn is judged alone, and unclear ones are not added up either) no turn sounded clearly most like them. So a short remark of somebody else right after theirs counts as theirs.
    A close call, with another saved voice within the margin of ``policy``, is still theirs, but not sure enough for ``nearest``, however high or low the scores.
    ``close_call_ends``: when the other one has fewer rights (a child after an adult) it ends the session.
    ``sessions``: whether anything but the turn itself may count now; the core must know what that means.
    ``sounds_alike``: groups of people known to sound alike. They change nothing here: when one is not ahead of another by twice the margin,
    ``known_by.not_sure_from`` says so, and whoever decides what the turn may do takes it from there.

    A turn that is unclear by itself is added to the one or two unclear turns before it, for ``JOIN_S``. Together they must pass ``joined``, which is
    never looser than ``policy``, and the turn alone must be at least ``short_threshold`` like that same person and ahead of everybody else by the margin of ``policy``: or a stranger would
    pass on what somebody else said just before. The sound is kept in memory only."""

    def __init__(self, embed: Embed, store: ProfileStore, accounts: Mapping[str, str], unknown: str, *,
                 policy: Policy | None = None, keep_s: float = 180.0, stay_threshold: float = 0.15, judge_s: float = 2.5, close_call_ends: bool = False,
                 short_threshold: float = 0.3, joined: Policy | None = None, sessions: Callable[[], bool] = lambda: True,
                 channel: VoiceChannel = VoiceChannel.HOUSE, sounds_alike: Collection[Collection[str]] = (),
                 newcomer_most: Callable[[], Role | None] = lambda: None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not accounts:
            raise ValueError("nobody to tell apart")
        if missing := sorted(set(accounts) - set(store.roles)):
            raise ValueError(f"no enrolled voice for: {', '.join(missing)}")
        self._embed, self._store, self._accounts, self._unknown = embed, store, dict(accounts), unknown
        self._channel, self._newcomer_most = channel, newcomer_most
        self._policy, self._keep_s, self._clock = policy or Policy(), keep_s, clock
        self._sessions, self._close_call_ends = sessions, close_call_ends
        self._stay_threshold, self._judge_s, self._short_threshold = stay_threshold, judge_s, short_threshold
        joined = joined or replace(self._policy, threshold=0.5, margin=0.05)
        # never easier than a turn by itself: two turns together let strangers in more often
        self._joined = replace(joined, threshold=max(joined.threshold, self._policy.threshold), margin=max(joined.margin, self._policy.margin))
        self._unclear: list[tuple[np.ndarray, float]] = []  # (sound, when), oldest first
        self._last: tuple[str, float] | None = None  # whose session this is, and when they were last heard
        self._pending: tuple[tuple[str, float] | None, list[tuple[np.ndarray, float]]] | None = None
        self.certain = False  # the last turn was recognized by itself, not with the help of what was said before
        self.alike = False  # the last turn was at least `short_threshold` like who it is taken for
        self.too_short = False  # the last turn was shorter than policy.min_seconds
        self.score = -1.0  # the last turn's best raw cosine score when accepted by voice alone
        self._saved = tuple(sorted(accounts))
        self._close_pairs: dict[str, tuple[str, ...]] = {n: tuple(o) for n, o in close_map(store, self._policy, names=accounts, channel=self._channel).items()}
        self._sounds_alike = tuple(frozenset(g) & set(accounts) for g in sounds_alike)
        self._judged_by: list[tuple[Mapping[str, float], float]] = []  # the scores the last turn was judged by, each with its margin
        self.known_by = KnownBy("none", "failed", saved=self._saved)  # about the last turn

    @property
    def close_pairs(self) -> dict[str, tuple[str, ...]]:
        return self._close_pairs

    def not_sure_from(self, name: str) -> tuple[str, ...]:
        """Of the people named as sounding like ``name``: ``name`` and those it was not ahead of by twice the margin in the last turn."""
        named = {n: tuple({o for g in self._sounds_alike if n in g for o in g} - {n}) for n in self._accounts}
        hits = {h for scores, margin in self._judged_by for h in unclear_pair(name, scores, named, margin)}
        return tuple(sorted(hits))

    accepts_defer = True

    def goes_on_from(self, before: VoicePicker) -> None:
        """Takes the place of ``before``, whose voices changed: the session of who spoke last goes on. What was unclear to the
        voices of before is not added to what is said from now on."""
        if before._last is not None and before._last[0] in self._accounts:
            self._last = before._last

    def end_session(self) -> None:
        """The next turn is judged by itself."""
        self._last, self._unclear, self._pending = None, [], None

    def commit_pick(self) -> None:
        """Apply the session and unclear-audio updates deferred by ``pick(..., defer=True)``."""
        pending, self._pending = self._pending, None
        if pending is not None:
            self._last, self._unclear = pending

    def discard_pick(self) -> None:
        """Drop the session and unclear-audio updates deferred by ``pick(..., defer=True)``."""
        self._pending = None

    async def pick(self, pcm: bytes, *, defer: bool = False, fresh: bool = False) -> str:
        """The account this utterance belongs to."""
        self._pending = None
        self.certain, self.alike, self.too_short, self.score = False, False, False, -1.0
        self.known_by, self._judged_by = KnownBy("none", "failed", saved=self._saved), []
        try:
            return await asyncio.to_thread(self._pick, samples_of(pcm), defer=defer, fresh=fresh)
        except Exception as e:  # noqa: BLE001 - a voice that cannot be checked is an unknown voice, not a lost turn
            log.error("voice check failed: %s", type(e).__name__)
            if defer:
                self._pending = (None, [])
            else:
                self._last, self._unclear = None, []
            return self._unknown

    def _roles(self) -> dict[str, Role]:
        return counted_roles(self._store.roles, self._store.introduced, self._newcomer_most())

    async def clearly(self, pcm: bytes) -> str | None:
        """The account this sound alone is recognized as, None when it cannot be told. Leaves everything as it was: not the turn's
        answer, only a question between turns ("is that still the one who asked?")."""
        def judge() -> str | None:
            x = samples_of(pcm)
            if not len(x):
                return None
            scores = self._store.scores(self._embed(x), channel=self._channel)
            d = decide(scores, self._roles(), len(x) / MODEL_RATE, self._policy)
            if d.label is None or unclear_pair(d.label, scores, self._close_pairs, self._policy.margin):
                return None
            return self._accounts.get(d.label)

        try:
            return await asyncio.to_thread(judge)
        except Exception as e:  # noqa: BLE001 - as in ``pick``: a voice that cannot be checked is an unknown voice
            log.error("voice check failed: %s", type(e).__name__)
            return None

    def _pick(self, x: np.ndarray, *, defer: bool = False, fresh: bool = False) -> str:
        seconds, now = len(x) / MODEL_RATE, self._clock()
        scores = self._store.scores(self._embed(x), channel=self._channel) if len(x) else {}
        self._judged_by = [(scores, self._policy.margin)]
        d = decide(scores, self._roles(), seconds, self._policy) if len(x) else Decision.fail_closed("no_audio")
        best = max(scores, key=lambda n: scores[n], default="")
        voice, why, how = d.label, d.reason, "voice"
        unclear = d.reason in ("too_short", "below_threshold") and self._keep_s > 0 and self._sessions()
        last_before = None if fresh else self._last
        if last_before is not None and now - last_before[1] >= self._keep_s:
            last_before = None
        between: tuple[str, ...] = ()
        resembles = d.label is not None or len(d.plausible) >= 2  # somebody's voice reached ``threshold`` in this turn
        if voice is not None:
            # A voice in a close pair must be clearly ahead (2 * margin), never a narrow win over its twin.
            close_hits = unclear_pair(voice, scores, self._close_pairs, self._policy.margin)
            if close_hits:
                between = close_hits
                voice, why, how = None, "between_two", "none"
        elif len(d.plausible) >= 2:
            # Ambiguous between voices in a close pair: never fall back to a previous session of either one.
            plausible_here = sorted(n for n in d.plausible if n in self._accounts)
            if len(plausible_here) >= 2 and any(
                n in self._close_pairs and (set(self._close_pairs[n]) & set(plausible_here))
                for n in plausible_here
            ):
                between = tuple(plausible_here)
                why, how = "between_two", "none"
        same_open_session = (
            last_before is not None
            and now - last_before[1] < self._keep_s
            and self._sessions()
            and voice == last_before[0]
        )
        loose_first = (
            voice is not None
            and not same_open_session
            and self._policy.threshold < SENSITIVITY["balanced"].threshold
            and d.confidence < self._joined.threshold
            and self._keep_s > 0
            and self._sessions()
        )
        if loose_first:
            # Under a looser threshold (e.g. relaxed 0.3), wait for more speech to agree before accepting a stranger.
            voice, why, how = None, "below_threshold", "none"
        unclear = (not between and (loose_first or d.reason in ("too_short", "below_threshold")) and self._keep_s > 0 and self._sessions())
        prior_unclear = [] if fresh else ([(c, t) for c, t in self._unclear if now - t < JOIN_S] if unclear else [])
        joined_between: tuple[str, ...] = ()
        if voice is not None:
            self.certain = True
        elif not between and not loose_first and (last := self._stays_with(scores, d, seconds, now, last=last_before)) is not None:
            voice, why, how = last, "session", "session"
        elif unclear:
            name, joined_between, resembles = self._with_what_was_said_before(x, scores, d, unclear=prior_unclear)
            if joined_between:
                between = joined_between
                why, how = "between_two", "none"
            elif name is not None:
                voice, why = name, "joined"
        session_between = (
            unclear_pair(voice, scores, self._close_pairs, self._policy.margin)
            if how == "session" and voice is not None else ()
        )
        if session_between:
            # Never continue a session under one person's identity when a close twin is within 2 * margin.
            between = session_between
            voice, why, how = None, "between_two", "none"
        sounds_like = how == "session" and voice is not None and d.confidence >= self._stay_threshold and not self._could_be(voice, scores)
        since = last_before[1] if last_before is not None and how == "session" and not sounds_like else now  # others do not make it last longer
        next_last = (voice, since) if voice in self._accounts else None
        if voice is not None:
            next_unclear: list[tuple[np.ndarray, float]] = []
        elif unclear and not joined_between:
            next_unclear = [*prior_unclear, (x, now)][-MOST_UNCLEAR:]
        else:
            next_unclear = []
        if defer:
            self._pending = (next_last, next_unclear)
        else:
            self._last, self._unclear = next_last, next_unclear
        is_alike = voice is not None and scores.get(voice, -1.0) >= self._short_threshold
        if voice in self._accounts:
            self.known_by = KnownBy(how, nearest=voice if sounds_like else "", saved=self._saved,
                                    alike=is_alike if how == "session" else None, not_sure_from=self.not_sure_from(voice))
        elif between:
            self.known_by = KnownBy("none", "between_two", "", self._saved, between=between, resembles=resembles)
        else:
            why_none = _WHY.get(why if loose_first else d.reason, "failed")
            plausible_between = tuple(sorted(n for n in d.plausible if n in self._accounts)) if why_none == "between_two" else ()
            near = best in self._accounts and d.confidence >= self._short_threshold and d.margin_to_next >= self._policy.margin
            self.known_by = KnownBy("none", why_none, best if near else "", self._saved, between=plausible_between,
                                    resembles=bool(plausible_between))
        self.alike = is_alike
        self.too_short = d.reason == "too_short"
        self.score = d.confidence if (voice is not None and how == "voice") else -1.0
        account = self._accounts.get(voice, self._unknown) if voice is not None else self._unknown
        log.info("voice of %s (%s): best %.2f, ahead by %.2f, %.1f s", account, why, d.confidence, d.margin_to_next, seconds)
        return account

    def _with_what_was_said_before(self, x: np.ndarray, scores: Mapping[str, float], d: Decision,
                                    *, unclear: list[tuple[np.ndarray, float]]) -> tuple[str | None, tuple[str, ...], bool]:
        """Who it is, or else the close pair it is between, and whether it all together was enough like one of them."""
        best = max(scores, key=lambda n: scores[n], default="")
        if not unclear or not len(x) or d.confidence < self._short_threshold or d.margin_to_next < self._policy.margin:
            return None, (), False
        if hits := unclear_pair(best, scores, self._close_pairs, self._policy.margin):
            return None, hits, False
        both = np.concatenate([*(c for c, _ in unclear), x])
        joined_scores = self._store.scores(self._embed(both), channel=self._channel)
        jd = decide(joined_scores, self._roles(), len(both) / MODEL_RATE, self._joined)
        log.info("with %d unclear turns before (%s): best %.2f, ahead by %.2f, %.1f s", len(unclear), jd.reason, jd.confidence, jd.margin_to_next,
                 len(both) / MODEL_RATE)
        if jd.label == best:
            if jhits := unclear_pair(best, joined_scores, self._close_pairs, self._joined.margin):
                return None, jhits, True
            self._judged_by.append((joined_scores, self._joined.margin))
            return best, (), True
        return None, (), False

    def _stays_with(self, scores: Mapping[str, float], d: Decision, seconds: float, now: float,
                    *, last: tuple[str, float] | None) -> str | None:
        """The person whose session goes on with this turn. Less like them than before is no reason to end it, only clearly not them
        is, or like somebody else at least as much."""
        if last is None or not scores or d.reason == "bad_scores" or now - last[1] >= self._keep_s or not self._sessions():
            return None
        name, own = last[0], scores.get(last[0], -1.0)
        other = max((s for n, s in scores.items() if n != name), default=-1.0)
        if other >= self._policy.threshold and other >= own:
            return None  # another voice, but too short to be recognized or too close to a third: this turn is nobody's
        tiers = {n: ROLE_TIER[role] for n, role in self._roles().items()}
        if self._close_call_ends and any(tiers[n] < tiers[name] for n in self._could_be(name, scores)):
            return None
        return None if seconds >= self._judge_s and own < self._stay_threshold else name

    def _could_be(self, voice: str, scores: Mapping[str, float]) -> list[str]:
        """Who else than ``voice`` a turn could be by, however weak it is: whoever fits better, or worse by no more than the margin
        (or less than twice the margin for a close pair)."""
        own = scores.get(voice, -1.0)
        normal = {n for n, s in scores.items() if n != voice and own - s <= self._policy.margin}
        close = set(unclear_pair(voice, scores, self._close_pairs, self._policy.margin)) - {voice}
        return sorted(normal | close)


class SavedVoices:
    """The picker for the voices in a file that other programs and devices change, too: a change counts from the next turn on.

    ``make``: a picker for the voices known now. Whose voice is not in the file is not recognized; without a file that is everybody. While
    the file is damaged, what was read last stays."""

    def __init__(self, path: Path, accounts: Mapping[str, str], unknown: str, make: Callable[[ProfileStore, dict[str, str]], VoicePicker],
                 *, reads: str = "") -> None:
        self._path, self._accounts, self._unknown, self._make = path, dict(accounts), unknown, make
        self._reads = reads  # ``front_end`` of the embedder that ``make`` uses
        self._picker: VoicePicker | None = None
        self._pending_picker: VoicePicker | None = None
        self.certain, self.alike, self.too_short, self.score, self.known_by = False, False, False, -1.0, KnownBy("none", "nobody_saved")  # about the last turn, also when the voices change during it
        self.read()

    accepts_defer = True

    def read(self) -> None:
        """All or nothing."""
        stamp = self._stamp_now()
        store = ProfileStore(reads=self._reads) if stamp is None else ProfileStore.load(self._path, reads=self._reads)
        known = {n: a for n, a in self._accounts.items() if n in store.roles and n not in store.introduced}
        used_accounts = {*self._accounts.values(), self._unknown}
        introduced_accounts: dict[str, str] = {}
        for name, meta in store.introduced.items():
            if name in store.roles and name not in self._accounts and meta.account not in used_accounts:
                known[name] = meta.account
                introduced_accounts[name] = meta.account
                used_accounts.add(meta.account)
        picker = self._make(store, known) if known else None
        if picker is not None and self._picker is not None:
            picker.goes_on_from(self._picker)
        self.store, self._picker, self._stamp, self.voice_of = store, picker, stamp, {a: n for n, a in known.items()}
        self.introduced_accounts = introduced_accounts
        log.info("%d of the %d people of this device have a saved voice", len(known), len(self._accounts) + len(introduced_accounts))

    def _stamp_now(self) -> bytes | None:
        """What the file holds, not when it was written: two changes within one tick of the file system's clock have the same time."""
        try:
            return hashlib.sha256(self._path.read_bytes()).digest()
        except FileNotFoundError:
            return None

    def refresh(self) -> None:
        try:
            if self._stamp_now() != self._stamp:
                self.read()
        except (OSError, ValueError, KeyError) as e:
            log.error("the changed voice profiles cannot be read, the old ones stay: %s", type(e).__name__)

    def end_session(self) -> None:
        self._pending_picker = None
        if self._picker is not None:
            self._picker.end_session()

    @property
    def close_pairs(self) -> dict[str, tuple[str, ...]]:
        return self._picker.close_pairs if self._picker is not None else {}

    def not_sure_from(self, name: str) -> tuple[str, ...]:
        return self._picker.not_sure_from(name) if self._picker is not None else ()

    def commit_pick(self) -> None:
        picker, self._pending_picker = self._pending_picker, None
        if picker is not None:
            picker.commit_pick()

    def discard_pick(self) -> None:
        picker, self._pending_picker = self._pending_picker, None
        if picker is not None:
            picker.discard_pick()

    async def clearly(self, pcm: bytes) -> str | None:
        return await self._picker.clearly(pcm) if self._picker is not None else None

    async def pick(self, pcm: bytes, *, defer: bool = False, fresh: bool = False) -> str:
        self._pending_picker = None
        await asyncio.to_thread(self.refresh)
        picker = self._picker
        account = self._unknown if picker is None else await picker.pick(pcm, defer=defer, fresh=fresh)
        if defer and picker is not None:
            self._pending_picker = picker
        self.certain = picker is not None and picker.certain
        self.alike = picker is not None and picker.alike
        self.too_short = picker is not None and picker.too_short
        self.score = -1.0 if picker is None else picker.score
        self.known_by = KnownBy("none", "nobody_saved") if picker is None else picker.known_by
        return account


def learn(store: ProfileStore, name: str, role: Role, clips: list[np.ndarray], embed: Embed, *,
          channel: VoiceChannel = VoiceChannel.HOUSE) -> float:
    """Enrols ``name`` from its recordings (16 kHz), replacing what was known. Returns the seconds of speech used."""
    size, pieces = int(PIECE_S * MODEL_RATE), []
    for clip in clips:
        for i in range(0, len(clip), size):
            piece = clip[i:i + size]
            if len(piece) >= MODEL_RATE and float(np.sqrt(np.mean(np.square(piece)))) >= MIN_RMS:
                pieces.append(piece)
    if not pieces:
        raise ValueError("no speech of at least a second in these recordings")
    store.enroll(name, role, [embed(p) for p in pieces], channel=channel)
    return sum(len(p) for p in pieces) / MODEL_RATE
