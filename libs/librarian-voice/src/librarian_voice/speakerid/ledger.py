"""Side channel from the STT host to the conversation shim: identity evidence matched by transcript and time.

Home Assistant's conversation agent only receives text, so the speaker-ID step beside STT records
(transcript, decision, time) here and the shim claims the entry that fits the text it was handed. Any miss,
conflict or doubt resolves to the most restrictive decision. Pure and clock-injected; transport (same-process,
unix socket, localhost HTTP) is the caller's choice and out of this module.

Matching is exact on the normalised words (case and punctuation ignored): a fuzzy match would give "lock the front
door" the identity recorded for "unlock the front door". Entries are per device and each device is serialised under
its own lock. An entry is never handed to a turn it was not recorded for: it is claimed once, dies after a short
claim window, is dropped when a later entry on the same device is claimed (the older turn was handled elsewhere, for
example by Home Assistant itself), and never crosses devices.
"""

from __future__ import annotations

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
    reason: str  # matched | no_evidence | concurrent_ambiguous
    age_s: float | None = None
    text_ratio: float | None = None  # 1.0 on an exact match; kept for the route log schema


@dataclass
class _Device:
    lock: threading.Lock = field(default_factory=threading.Lock)
    entries: list[_Entry] = field(default_factory=list)


@dataclass
class IdentityLedger:
    """``ttl_s``: entries older than this are dropped. ``claim_window_s``: an entry older than this at claim time is
    not used (the STT step records within a second of the shim being asked; a longer gap means the entry belongs
    to an earlier turn). ``skew_s``: tolerated future-dating when STT and shim clocks differ; ``offset_s`` is added
    to the shim clock before comparing (set from a measured offset). On one host both are 0."""

    ttl_s: float = 8.0
    claim_window_s: float = 3.0
    skew_s: float = 2.0
    offset_s: float = 0.0
    clock: Callable[[], float] = time.monotonic
    max_entries: int = 256
    _devices: dict[str, _Device] = field(default_factory=dict)
    _guard: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _device(self, device: str) -> _Device:
        with self._guard:
            return self._devices.setdefault(device, _Device())

    def record(self, text: str, decision: Decision, t: float | None = None, device: str = "") -> None:
        """Record BEFORE the transcript is released downstream, or the shim can claim a turn that has no entry yet."""
        d = self._device(device)
        with d.lock:
            d.entries.append(_Entry(norm(text), decision, self.clock() if t is None else t))
            del d.entries[: -self.max_entries]

    def discard_unclaimed(self, device: str = "") -> int:
        """Drop every unclaimed entry of a device (the caller knows its turn was handled without the shim)."""
        d = self._device(device)
        with d.lock:
            n = sum(1 for e in d.entries if not e.claimed)
            d.entries[:] = [e for e in d.entries if e.claimed]
            return n

    def claim(self, text: str, now: float | None = None, device: str = "") -> Match:
        d = self._device(device)
        with d.lock:
            return self._claim(d, text, (self.clock() if now is None else now) + self.offset_s)

    def _claim(self, d: _Device, text: str, now: float) -> Match:
        d.entries[:] = [e for e in d.entries if now - e.t <= self.ttl_s]
        want = norm(text)
        if not want:
            return Match(Decision.fail_closed("no_evidence"), "no_evidence")
        cands = [e for e in d.entries if not e.claimed and e.text == want and e.t <= now + self.skew_s
                 and now - e.t <= self.claim_window_s]
        if not cands:
            return Match(Decision.fail_closed("no_evidence"), "no_evidence")
        newest = max(e.t for e in cands)
        d.entries[:] = [e for e in d.entries if e.claimed or e.t >= newest or e in cands]  # older turns: never claimed
        if len({(e.decision.label, e.decision.tier) for e in cands}) > 1:  # same words, different outcomes: fail closed
            for e in cands:
                e.claimed = True
            tier = min(e.decision.tier for e in cands)
            return Match(Decision(None, Tier(tier), 0.0, 0.0, "concurrent_ambiguous"), "concurrent_ambiguous")
        e = min(cands, key=lambda c: abs(now - c.t))
        for c in cands:
            c.claimed = True
        return Match(e.decision, "matched", age_s=round(now - e.t, 3), text_ratio=1.0)
