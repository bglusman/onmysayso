"""Per-turn windowed voice check for gateway clients.

Pure numpy; the embedder is injected (same pattern as ``windows.assess``). Scores each speech window against the
account's expected enrolled profile:

* ``score``: max over speech windows of the expected label's cosine score clamped to ``0..1``, or ``None`` when
  there is no store, the label is not enrolled, or there are no speech windows (no evidence never counts against
  the identity).
* ``mixed``: at least one window matches the expected label AND at least one window clearly scores another enrolled
  label above the expected one; ``pcm`` is then the concatenation of the matching windows only (overlapping matching
  windows are merged so audio is never duplicated).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping

import numpy as np

from librarian_voice.speakerid.policy import ProfileStore
from librarian_voice.speakerid.windows import MODEL_RATE, WindowPolicy, _rms, window_slices
from librarian_voice.transport.types import Speaker, TurnCheck


def label_for(account: str, voice_labels: Mapping[str, str] | None = None) -> str:
    """Resolve an authenticated account to its enrolled voice label (override table, else Matrix localpart)."""
    raw = account.strip()
    key = raw.lower()
    if voice_labels:
        if raw in voice_labels:
            return voice_labels[raw]
        if key in voice_labels:
            return voice_labels[key]
    if key.startswith("@") and ":" in key:
        return key[1:].split(":", 1)[0]
    return key


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


class WindowTurnChecker:
    """Windowed per-turn voice checker plus optional slower whole-clip ``second_look``."""

    def __init__(
        self,
        embed: Callable[[np.ndarray], np.ndarray],
        store: ProfileStore | None,
        *,
        voice_labels: Mapping[str, str] | None = None,
        whole_embed: Callable[[np.ndarray], np.ndarray] | None = None,
        wp: WindowPolicy | None = None,
        match_threshold: float = 0.5,
        other_margin: float | None = None,
        rate: int = MODEL_RATE,
    ) -> None:
        self._embed = embed
        self._store = store
        self._voice_labels: dict[str, str] = {k.strip().lower(): v.strip() for k, v in (voice_labels or {}).items()}
        self._whole_embed = whole_embed
        self._wp = wp or WindowPolicy()
        self._match_threshold = match_threshold
        self._other_margin = self._wp.purity_margin if other_margin is None else other_margin
        self._rate = rate

    def _check_sync(self, who: Speaker, pcm: bytes) -> TurnCheck:
        n_bytes = len(pcm) - (len(pcm) % 2)
        if self._store is None or n_bytes == 0:
            return TurnCheck(score=None, mixed=False, pcm=pcm)
        expected = label_for(who.identity, self._voice_labels)
        if expected not in self._store.roles:
            return TurnCheck(score=None, mixed=False, pcm=pcm)

        samples = np.frombuffer(pcm[:n_bytes], dtype="<i2").astype(np.float64) / 32768.0
        exp_scores: list[float] = []
        matched_spans: list[tuple[int, int]] = []
        has_other = False
        for a, b in window_slices(len(samples), self._rate, self._wp):
            w = samples[a:b]
            if _rms(w) < self._wp.min_rms:
                continue
            scores = self._store.scores(self._embed(w))
            exp = scores.get(expected)
            if exp is None or not math.isfinite(exp):
                continue
            exp_scores.append(exp)
            others = [s for name, s in scores.items() if name != expected and math.isfinite(s)]
            best_other = max(others) if others else -1.0
            if exp >= self._match_threshold and (not others or exp >= best_other):
                matched_spans.append((a, b))
            elif others and best_other >= self._match_threshold and best_other - exp >= self._other_margin:
                has_other = True

        if not exp_scores:
            return TurnCheck(score=None, mixed=False, pcm=pcm)

        score = max(0.0, min(1.0, float(max(exp_scores))))
        if matched_spans and has_other:
            filtered = b"".join(pcm[a * 2 : b * 2] for a, b in _merge_spans(matched_spans))
            return TurnCheck(score=score, mixed=True, pcm=filtered)
        return TurnCheck(score=score, mixed=False, pcm=pcm)

    def _second_look_sync(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        n_bytes = len(pcm) - (len(pcm) % 2)
        if self._store is None or n_bytes == 0:
            return None
        expected = label_for(who.identity, self._voice_labels)
        if expected not in self._store.roles:
            return None
        samples = np.frombuffer(pcm[:n_bytes], dtype="<i2").astype(np.float64) / 32768.0
        if _rms(samples) < self._wp.min_rms:
            return None
        embed_fn = self._whole_embed if self._whole_embed is not None else self._embed
        scores = self._store.scores(embed_fn(samples))
        exp = scores.get(expected)
        if exp is None or not math.isfinite(exp):
            return None
        return TurnCheck(score=max(0.0, min(1.0, float(exp))), mixed=False, pcm=pcm)

    async def check(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        return await asyncio.to_thread(self._check_sync, who, pcm)

    async def second_look(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
        return await asyncio.to_thread(self._second_look_sync, who, pcm)
