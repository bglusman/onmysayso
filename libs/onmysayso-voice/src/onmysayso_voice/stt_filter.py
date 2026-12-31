"""STT hallucination and noise filter: a small rule pipeline that runs after any STT backend's final transcript.

Rules, in order (the first that fires decides):
  a. no speech in the clip (energy gate, or a VAD result the caller passes in)  -> drop "no_speech_energy"
  b. backend says no speech / low confidence, when the backend reports it       -> drop "backend_*"
  c. the whole utterance is a known hallucination phrase for this backend AND
     the speech evidence from (a)/(b) is weak                                   -> drop "known_phrase_weak_speech"
  d. ... unless the assistant just asked a yes/no question and the phrase is a
     short affirmative/negative                                                 -> keep "yes_no_context_exempt"

Every decision carries a reason and every drop is logged; nothing is silently swallowed. Pure logic: no model
calls, so it fits behind the STT interface for any backend.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

log = logging.getLogger(__name__)

Evidence = Literal["none", "weak", "strong", "unknown"]

# Seeded from what the models invented when they were given noise.
DEFAULT_KNOWN_PHRASES: dict[str, list[str]] = {
    "whisper": ["thank you", "thanks for watching", "thank you for watching", "you", "bye"],
    "qwen3": ["the", "i'm", "i"],
    "*": ["mmhmm", "mm hmm", "hmm", "yeah", "uh", "um", "oh", "okay"],
}
DEFAULT_YES_NO = ["yeah", "yes", "yep", "no", "nope", "okay", "ok", "sure", "mmhmm", "mm hmm", "uh huh"]


@dataclass
class FilterConfig:
    known_phrases: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_KNOWN_PHRASES.items()})
    yes_no_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_YES_NO))
    frame_s: float = 0.03
    strong_dbfs: float = -35.0  # frame RMS above this counts as strong speech energy
    weak_dbfs: float = -55.0  # frame RMS above this counts as some signal
    strong_min_s: float = 0.15  # seconds of strong frames needed for "strong"
    weak_min_s: float = 0.06
    no_speech_prob_drop: float = 0.6
    no_speech_prob_weak: float = 0.2
    logprob_drop: float = -1.0
    logprob_weak: float = -0.5
    # Let backend low-confidence signals mark a known phrase weak even under strong energy. Off by default: on the
    # a replay it cut Whisper energy-only noise hallucinations 4 -> 1 but falsely dropped correct "Yeah."
    # and "Okay." outside yes/no context (0 -> 2), which breaks the zero-false-drop result (see voice-models.md).
    backend_weak_overrides_strong: bool = False


@dataclass
class Utterance:
    text: str
    backend: str
    audio: np.ndarray | None = None
    sr: int = 16000
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    vad_speech_s: float | None = None  # seconds of speech from a real VAD, if the caller ran one
    expecting_yes_no: bool = False
    hint_words: tuple[str, ...] = ()


def _match_hints(tokens: list[str], hint_tokens: tuple[tuple[str, ...], ...]) -> tuple[list[tuple[str, ...]], bool]:
    """Partition ``tokens`` into hint phrases (fewest chunks first). Returns ``(matched, all_listed)``."""
    if not tokens or not hint_tokens:
        return [], False
    by_first: dict[str, list[tuple[str, ...]]] = {}
    for ht in hint_tokens:
        by_first.setdefault(ht[0], []).append(ht)
    n = len(tokens)
    best: list[tuple[int, int, tuple[str, ...]] | None] = [None] * (n + 1)
    best[n] = (0, n, ())
    for i in range(n - 1, -1, -1):
        choice: tuple[int, int, tuple[str, ...]] | None = None
        for ht in by_first.get(tokens[i], ()):
            end = i + len(ht)
            if end <= n and tuple(tokens[i:end]) == ht and (tail := best[end]) is not None:
                cand = (1 + tail[0], end, ht)
                if choice is None or cand[0] < choice[0]:
                    choice = cand
        best[i] = choice
    if best[0] is None:
        return [], False
    matched: list[tuple[str, ...]] = []
    pos = 0
    while pos < n:
        step = best[pos]
        assert step is not None
        matched.append(step[2])
        pos = step[1]
    return matched, True


def _hint_span_runs(tokens: list[str], hint_tokens: tuple[tuple[str, ...], ...]) -> list[list[tuple[str, ...]]]:
    """Contiguous runs of matched hint phrases (greedy longest-match), used to spot repeated lists inside longer text."""
    by_first: dict[str, list[tuple[str, ...]]] = {}
    for ht in hint_tokens:
        by_first.setdefault(ht[0], []).append(ht)
    for bucket in by_first.values():
        bucket.sort(key=len, reverse=True)
    runs: list[list[tuple[str, ...]]] = []
    cur: list[tuple[str, ...]] = []
    i, n = 0, len(tokens)
    while i < n:
        hit = next((ht for ht in by_first.get(tokens[i], ()) if tuple(tokens[i : i + len(ht)]) == ht), None)
        if hit is not None:
            cur.append(hit)
            i += len(hit)
        else:
            if cur:
                runs.append(cur)
                cur = []
            i += 1
    if cur:
        runs.append(cur)
    return runs


def _is_repeated_hint_run(matched: list[tuple[str, ...]]) -> bool:
    """True when a contiguous run of listed hints repeats itself (e.g. ``a, b, a, b`` or ``a, a, a``)."""
    distinct = len(set(matched))
    return (distinct >= 2 and len(matched) > distinct) or (len(matched) >= 3 and distinct == 1)


def _is_whole_hint_list(matched: list[tuple[str, ...]], total_hints: int) -> bool:
    """True when a transcript dumps the hint list with no other words."""
    distinct = len(set(matched))
    return distinct >= 3 or (total_hints >= 2 and distinct == total_hints)


@dataclass(frozen=True)
class Decision:
    keep: bool
    reason: str
    evidence: Evidence


def _norm(text: str) -> str:
    # Curly apostrophes (ASR/LLM output) must match the straight ones in the phrase lists: "I’m." is "i'm".
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    # Hyphens and other punctuation become spaces: "mm-hmm" -> "mm hmm". Letters of any script stay.
    return " ".join(re.sub(r"[^\w' ]+|_", " ", text).split())


def speech_evidence(audio: np.ndarray, sr: int, cfg: FilterConfig | None = None) -> Evidence:
    """Energy-based speech evidence. Crude by design: it cannot tell loud noise from speech, only quiet from loud."""
    cfg = cfg or FilterConfig()
    if audio.ndim > 2:
        raise ValueError(f"audio must be 1-D or 2-D (frames, channels), got shape {audio.shape}")
    if audio.size == 0:
        return "none"
    if np.issubdtype(audio.dtype, np.unsignedinteger):
        # Unsigned PCM (8-bit WAV) is centred on the midpoint: 128 is silence, not -6 dBFS.
        mid = (int(np.iinfo(audio.dtype).max) + 1) / 2
        audio = (audio.astype(np.float64) - mid) / mid
    elif np.issubdtype(audio.dtype, np.integer):
        # Integer PCM (WAV, Wyoming) is full-scale at the dtype max, not at 1.0.
        audio = audio.astype(np.float64) / np.iinfo(audio.dtype).max
    if audio.ndim == 2:
        # (frames, channels): downmix, so stereo does not count every frame twice.
        audio = audio.astype(np.float64).mean(axis=1)
    n = max(1, int(cfg.frame_s * sr))
    frames = audio[: len(audio) // n * n].reshape(-1, n) if len(audio) >= n else audio.reshape(1, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    dbfs = 20 * np.log10(np.maximum(rms, 1e-10))
    if (dbfs > cfg.strong_dbfs).sum() * cfg.frame_s >= cfg.strong_min_s:
        return "strong"
    if (dbfs > cfg.weak_dbfs).sum() * cfg.frame_s >= cfg.weak_min_s:
        return "weak"
    return "none"


class SttFilter:
    def __init__(self, cfg: FilterConfig | None = None) -> None:
        self.cfg = cfg or FilterConfig()

    def _phrases(self, backend: str) -> set[str]:
        out = set(self.cfg.known_phrases.get("*", []))
        for key, phrases in self.cfg.known_phrases.items():
            if key != "*" and key.lower() in backend.lower():
                out.update(phrases)
        return {_norm(p) for p in out}

    def _evidence(self, u: Utterance) -> Evidence:
        if u.vad_speech_s is not None:
            c = self.cfg
            return "strong" if u.vad_speech_s >= c.strong_min_s else "weak" if u.vad_speech_s >= c.weak_min_s else "none"
        if u.audio is None:
            return "unknown"
        return speech_evidence(u.audio, u.sr, self.cfg)

    def _decide(self, u: Utterance) -> Decision:
        c = self.cfg
        text = _norm(u.text)
        if not text:
            return Decision(False, "empty", "unknown")
        ev = self._evidence(u)
        if ev == "none":
            return Decision(False, "no_speech_energy", ev)
        if u.no_speech_prob is not None and u.no_speech_prob >= c.no_speech_prob_drop:
            return Decision(False, "backend_no_speech_prob", ev)
        if u.avg_logprob is not None and u.avg_logprob < c.logprob_drop:
            return Decision(False, "backend_low_confidence", ev)
        known = self._phrases(u.backend)
        hint_tokens = tuple(dict.fromkeys(t for w in u.hint_words if (t := tuple(_norm(w).split()))))
        if hint_tokens:
            tokens = text.split()
            matched, all_listed = _match_hints(tokens, hint_tokens)
            # Also ignore a trailing/leading known hallucination phrase when checking for a dumped hint list.
            core_matched: list[tuple[str, ...]] = []
            if not all_listed:
                for p in known:
                    pt = p.split()
                    if pt and len(tokens) > len(pt) and tokens[-len(pt) :] == pt:
                        cm, ok = _match_hints(tokens[: -len(pt)], hint_tokens)
                        if ok:
                            core_matched = cm
                            break
                    if pt and len(tokens) > len(pt) and tokens[: len(pt)] == pt:
                        cm, ok = _match_hints(tokens[len(pt) :], hint_tokens)
                        if ok:
                            core_matched = cm
                            break
            echo_check = matched if all_listed else core_matched
            if echo_check and _is_repeated_hint_run(echo_check):
                return Decision(False, "hint_list_repeat", ev)
            if echo_check and _is_whole_hint_list(echo_check, len(hint_tokens)):
                return Decision(False, "hint_list_echo", ev)
            if not all_listed and any(_is_repeated_hint_run(run) for run in _hint_span_runs(tokens, hint_tokens)):
                return Decision(False, "hint_list_repeat", ev)
            if all_listed:
                weak_hint = ev == "weak" or (
                    ev == "unknown"
                    and (
                        (u.no_speech_prob is not None and u.no_speech_prob >= c.no_speech_prob_weak)
                        or (u.avg_logprob is not None and u.avg_logprob < c.logprob_weak)
                    )
                )
                if weak_hint:
                    if u.expecting_yes_no and text in {_norm(p) for p in c.yes_no_phrases}:
                        return Decision(True, "yes_no_context_exempt", ev)
                    return Decision(False, "hint_only_weak_speech", ev)
        if text in known:
            weak = (ev in ("weak", "unknown") or c.backend_weak_overrides_strong) and (
                ev == "weak"
                or (u.no_speech_prob is not None and u.no_speech_prob >= c.no_speech_prob_weak)
                or (u.avg_logprob is not None and u.avg_logprob < c.logprob_weak))
            if weak:
                if u.expecting_yes_no and text in {_norm(p) for p in c.yes_no_phrases}:
                    return Decision(True, "yes_no_context_exempt", ev)
                return Decision(False, "known_phrase_weak_speech", ev)
        return Decision(True, "ok", ev)

    def decide(self, u: Utterance) -> Decision:
        d = self._decide(u)
        if not d.keep:
            log.info("stt_filter drop backend=%s reason=%s evidence=%s chars=%d", u.backend, d.reason, d.evidence,
                     len(u.text))  # never the words: it may have been someone speaking softly
        return d
