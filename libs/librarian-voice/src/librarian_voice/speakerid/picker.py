"""Which person of a room is speaking, by voice, turn by turn.

For one microphone that several people share. An unclear voice is nobody's: it gets the room's ``unknown`` account, never the
person a wake word or a button stands for. Pure numpy; the embedder is injected.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping

import numpy as np

from librarian_voice.speakerid.policy import Policy, ProfileStore, Role, decide
from librarian_voice.speakerid.windows import MODEL_RATE

log = logging.getLogger("librarian_voice.speakerid.picker")
PIECE_S = 3.0  # what is learned from a longer recording is cut into pieces of about this length
MIN_RMS = 0.005  # quieter than this is not speech

Embed = Callable[[np.ndarray], np.ndarray]


def samples_of(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768


class VoicePicker:
    """``accounts``: enrolled voice -> account. ``unknown``: the account of a voice that is not clearly one of them.
    A short reply such as "yes" is hard to tell: one of under ``short_s`` (with the half second of lead-in that an utterance has)
    stays for ``keep_s`` with the person last recognized for certain, if it is at least ``short_threshold`` like them and ahead
    of everybody else by the margin."""

    def __init__(self, embed: Embed, store: ProfileStore, accounts: Mapping[str, str], unknown: str, *,
                 policy: Policy | None = None, keep_s: float = 60.0, short_s: float = 1.5,
                 short_threshold: float = 0.3, clock: Callable[[], float] = time.monotonic) -> None:
        if not accounts:
            raise ValueError("nobody to tell apart")
        if missing := sorted(set(accounts) - set(store.roles)):
            raise ValueError(f"no enrolled voice for: {', '.join(missing)}")
        self._embed, self._store, self._accounts, self._unknown = embed, store, dict(accounts), unknown
        self._policy, self._keep_s, self._clock = policy or Policy(), keep_s, clock
        self._short_s, self._short_threshold = short_s, short_threshold
        self._last: tuple[str, float] | None = None  # (voice, when) of the last one recognized for certain

    async def pick(self, pcm: bytes) -> str:
        """The account this utterance belongs to."""
        try:
            return await asyncio.to_thread(self._pick, samples_of(pcm))
        except Exception as e:  # noqa: BLE001 - a voice that cannot be checked is an unknown voice, not a lost turn
            log.error("voice check failed: %s", type(e).__name__)
            self._last = None
            return self._unknown

    def _pick(self, x: np.ndarray) -> str:
        seconds, now = len(x) / MODEL_RATE, self._clock()
        scores = self._store.scores(self._embed(x)) if len(x) else {}
        d = decide(scores, self._store.roles, seconds, self._policy)
        voice, why = d.label, d.reason
        if voice is not None:
            self._last = (voice, now)
        elif d.reason in ("too_short", "below_threshold") and seconds < self._short_s and self._sounds_like_last(scores, now):
            voice, why = max(scores, key=lambda n: scores[n]), "short_same_voice"
        else:
            self._last = None
        account = self._accounts.get(voice, self._unknown) if voice is not None else self._unknown
        log.info("voice of %s (%s): best %.2f, ahead by %.2f, %.1f s", account, why, d.confidence, d.margin_to_next, seconds)
        return account

    def _sounds_like_last(self, scores: Mapping[str, float], now: float) -> bool:
        if self._last is None or now - self._last[1] >= self._keep_s:
            return False
        last = scores.get(self._last[0], -1.0)
        others = max((s for n, s in scores.items() if n != self._last[0]), default=-1.0)
        return last >= self._short_threshold and last > others and last - others >= self._policy.margin


def learn(store: ProfileStore, name: str, role: Role, clips: list[np.ndarray], embed: Embed) -> float:
    """Enrols ``name`` from its recordings (16 kHz), replacing what was known. Returns the seconds of speech used."""
    size, pieces = int(PIECE_S * MODEL_RATE), []
    for clip in clips:
        for i in range(0, len(clip), size):
            piece = clip[i:i + size]
            if len(piece) >= MODEL_RATE and float(np.sqrt(np.mean(np.square(piece)))) >= MIN_RMS:
                pieces.append(piece)
    if not pieces:
        raise ValueError("no speech of at least a second in these recordings")
    store.enroll(name, role, [embed(p) for p in pieces])
    return sum(len(p) for p in pieces) / MODEL_RATE
