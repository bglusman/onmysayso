"""Side channel from the STT host to the conversation shim: identity evidence matched by transcript and time.

Home Assistant's conversation agent only receives text, so the speaker-ID step beside STT records
(transcript, decision, time) here and the shim claims the entry that fits the text it was handed. Any miss,
conflict or doubt resolves to the most restrictive decision. Pure and clock-injected; transport (same-process,
unix socket, localhost HTTP) is the caller's choice and out of this module.
"""

from __future__ import annotations

import difflib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from librarian_voice.speakerid.policy import Decision, Tier

_WORDS = re.compile(r"[\w']+")


def norm(text: str) -> str:
    return " ".join(_WORDS.findall(text.lower()))


@dataclass
class _Entry:
    text: str
    decision: Decision
    t: float
    claimed: bool = False


@dataclass(frozen=True)
class Match:
    decision: Decision
    reason: str  # matched | no_evidence | concurrent_ambiguous | stale
    age_s: float | None = None
    text_ratio: float | None = None


@dataclass
class IdentityLedger:
    """``ttl_s``: entries older than this are dropped (HA turns finish in seconds). ``min_ratio``: transcript
    similarity needed to match (Whisper text seen by HA may differ in case/punctuation, rarely in words).
    ``skew_s``: tolerated future-dating when STT and shim clocks differ; ``offset_s`` is added to the shim clock
    before comparing (set from a measured offset). On one host both are 0."""

    ttl_s: float = 8.0
    min_ratio: float = 0.85
    skew_s: float = 2.0
    offset_s: float = 0.0
    clock: Callable[[], float] = time.monotonic
    max_entries: int = 256
    _entries: list[_Entry] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, text: str, decision: Decision, t: float | None = None) -> None:
        with self._lock:
            self._entries.append(_Entry(norm(text), decision, self.clock() if t is None else t))
            del self._entries[: -self.max_entries]

    def claim(self, text: str, now: float | None = None) -> Match:
        with self._lock:
            return self._claim(text, (self.clock() if now is None else now) + self.offset_s)

    def _claim(self, text: str, now: float) -> Match:
        self._entries[:] = [e for e in self._entries if now - e.t <= self.ttl_s]
        want = norm(text)
        if not want:
            return Match(Decision.fail_closed("no_evidence"), "no_evidence")
        cands: list[tuple[float, _Entry]] = []
        for e in self._entries:
            if e.claimed or e.t > now + self.skew_s:
                continue
            r = difflib.SequenceMatcher(None, want, e.text).ratio() if e.text else 0.0
            if r >= self.min_ratio:
                cands.append((r, e))
        if not cands:
            return Match(Decision.fail_closed("no_evidence"), "no_evidence")
        top = max(r for r, _ in cands)
        close = [(r, e) for r, e in cands if top - r <= 0.05]
        if len({(e.decision.label, e.decision.tier) for _, e in close}) > 1:  # same words, different outcomes: fail closed
            for _, e in close:
                e.claimed = True
            tier = min(e.decision.tier for _, e in close)
            return Match(Decision(None, Tier(tier), 0.0, 0.0, "concurrent_ambiguous"), "concurrent_ambiguous")
        r, e = min(close, key=lambda re_: abs(now - re_[1].t))
        e.claimed = True
        return Match(e.decision, "matched", age_s=round(now - e.t, 3), text_ratio=round(r, 3))
