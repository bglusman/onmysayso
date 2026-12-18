"""Windowed purity: one embedding per ~1 s window, and an adult result needs every speech window to agree.

Embedding a whole clip averages the voices in it: an adult followed by a child, or a child talking over the end of
an adult's command, can land close to the adult. Here the clip is cut into overlapping windows and each is scored on
its own. ``adult_pure`` (the only road to an adult result and to a raise) needs EVERY speech window, and the whole
clip, to

* resolve to the same adult profile,
* score at or above the adult threshold, and
* beat the best other profile by ``purity_margin`` (a window that is half adult and half child sits between the two
  and fails).

Anything else is restricted (or the lowest tier any window reached). Pure numpy; the embedder is injected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from librarian_voice.speakerid.policy import (
    Decision, Evidence, Policy, ProfileStore, Role, Tier, WindowEvidence, decide,
)

MODEL_RATE = 16000


@dataclass(frozen=True)
class WindowPolicy:
    window_s: float = 1.0
    hop_s: float = 0.5
    purity_margin: float = 0.1  # the adult must beat the best OTHER profile by this much in every window
    min_rms: float = 0.005  # a window quieter than this is not speech (it is skipped, never trusted)


def window_slices(n: int, rate: int, wp: WindowPolicy) -> list[tuple[int, int]]:
    """Start/stop sample indices. A clip no longer than one window is one window. The last window is aligned to the
    END of the clip, so the final second (where a second speaker often cuts in at the endpoint) is always covered."""
    size, hop = int(wp.window_s * rate), int(wp.hop_s * rate)
    if size <= 0 or hop <= 0:
        raise ValueError("window_s and hop_s must be positive")
    if n <= size:
        return [(0, n)] if n > 0 else []
    spans = [(a, a + size) for a in range(0, n - size + 1, hop)]
    if spans[-1][1] < n:
        spans.append((n - size, n))
    return spans


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64))))) if len(x) else 0.0


def _noise_floor(x: np.ndarray, rate: int) -> float:
    """RMS of the quietest 10% of 20 ms frames. A clip with no pause in it has no floor to read: it comes out near
    the speech level, so its windows read as noisy and are never trusted as a confident mismatch."""
    n = max(1, int(0.02 * rate))
    frames = [_rms(x[i:i + n]) for i in range(0, len(x) - n + 1, n)] or [_rms(x)]
    return float(np.quantile(frames, 0.1))


def _snr_db(level: float, floor: float) -> float:
    return float(min(60.0, 20.0 * np.log10(max(level, 1e-9) / max(floor, 1e-6))))


@dataclass(frozen=True)
class WindowedResult:
    decision: Decision
    embedding: np.ndarray | None  # whole-clip embedding (voice-derived: never logged, stored only with consent)


def assess(samples: np.ndarray, embed: Callable[[np.ndarray], np.ndarray], store: ProfileStore, policy: Policy,
           wp: WindowPolicy | None = None, rate: int = MODEL_RATE) -> WindowedResult:
    """Decide a clip from its windows and the whole clip. The tier is the LOWEST any of them reaches; an adult tier
    additionally needs ``adult_pure``. Raises whatever the embedder raises (the caller fails closed)."""
    wp = wp or WindowPolicy()
    seconds = len(samples) / rate if rate else 0.0
    if len(samples) == 0 or not store.roles:
        return WindowedResult(decide({}, store.roles, seconds, policy), None)
    whole_emb = embed(samples)
    whole = decide(store.scores(whole_emb), store.roles, seconds, policy)
    floor = _noise_floor(samples, rate)
    wins: list[WindowEvidence] = []
    decisions: list[Decision] = []
    for a, b in window_slices(len(samples), rate, wp):
        w = samples[a:b]
        if _rms(w) < wp.min_rms:
            continue
        scores = store.scores(embed(w))
        wins.append(WindowEvidence(tuple(sorted(scores.items())), _rms(w), (b - a) / rate, _snr_db(_rms(w), floor)))
        decisions.append(decide(scores, store.roles, (b - a) / rate, policy))
    if not wins:
        return WindowedResult(Decision(None, Tier.RESTRICTED, 0.0, 0.0, "no_speech", evidence=Evidence()), whole_emb)
    pure = _adult_pure(wins, decisions, whole, store.roles, policy, wp)
    ev = Evidence(tuple(wins), pure)
    # The lowest tier wins; among equal tiers the verdict that carries plausible-speaker evidence is the one reported,
    # so a whole-clip "below_threshold" never masks a window that matches an enrolled (child) profile.
    lowest = min([whole, *decisions], key=lambda d: (d.tier, not d.plausible))
    if lowest.tier == Tier.ADULT:
        if not pure:
            return WindowedResult(Decision(None, Tier.RESTRICTED, whole.confidence, whole.margin_to_next,
                                           "impure_windows", whole.plausible, ev), whole_emb)
        return WindowedResult(Decision(whole.label, Tier.ADULT, whole.confidence, whole.margin_to_next, "ok",
                                       whole.plausible, ev), whole_emb)
    # Not adult: report the lowest-tier verdict, with the label only if every verdict names the same person.
    labels = {d.label for d in [whole, *decisions]}
    label = labels.pop() if len(labels) == 1 else None
    return WindowedResult(Decision(label, lowest.tier, lowest.confidence, lowest.margin_to_next, lowest.reason,
                                   lowest.plausible, ev), whole_emb)


def _adult_pure(wins: list[WindowEvidence], decisions: list[Decision], whole: Decision, roles: dict[str, Role],
                policy: Policy, wp: WindowPolicy) -> bool:
    labels = {d.label for d in decisions} | {whole.label}
    if len(labels) != 1 or None in labels:
        return False
    who = next(iter(labels))
    if roles.get(who) != Role.ADULT:
        return False
    for w in wins:
        sc = dict(w.scores)
        others = [s for n, s in sc.items() if n != who]
        if sc[who] < policy.threshold_for(w.seconds):
            return False
        if others and sc[who] - max(others) < wp.purity_margin:
            return False
    return True
