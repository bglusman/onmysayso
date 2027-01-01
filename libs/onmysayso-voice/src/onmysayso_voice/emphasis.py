"""Emphasis shadow scoring and per-(user, skill keyword) calibration. Pure logic; audio code is in EmphasisScorer.

Each (speaker, keyword)
is untrained, warming or trained. This demo runs it in SHADOW mode only: the score is printed and logged and
never reaches the router or the action (``pipeline.Assistant`` computes it after the reply has been spoken).

Features, per word, speaker-normalised by z-scoring within the utterance:
rms (peak loudness), rf (rise-fall), dur (per letter, with the function-word hesitation discount), f0 (pitch).
Only these numbers are stored, never audio, in ~/onmysayso-data/emphasis/<user>.json (outside the repo).

Scoring:
  untrained  a fixed speaker-normalised default: weighted cue z (loudness and rise-fall first),
             mapped to 0..1 with a logistic.
  trained    a per-keyword two-class model on that user's stored cue vectors (diagonal Gaussian, pooled
             variance): P(stressed | cues).
  warming    a blend of the two, weighted by how many examples exist.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CUES = ("rms", "rf", "dur", "f0")
DEFAULT_WEIGHTS = {"rms": 2.0, "rf": 2.0, "dur": 1.0, "f0": 0.5}
# Logistic for the untrained default: a weighted z of ~0.8 (owner's stressed-word loudness z) -> ~0.7.
DEFAULT_MID, DEFAULT_SLOPE = 0.3, 2.0
SKILL_KEYWORDS: dict[str, str | None] = {"timer": "timer", "light": "ha_device", "lights": "ha_device",
                                          "weather": "fact_lookup", "recipe": None}
STORE_DIR = Path.home() / "onmysayso-data" / "emphasis"
MIN_EACH_WARMING, MIN_EACH_TRAINED = 1, 3
_WORD = re.compile(r"[a-z']+")


def canonical(word: str) -> str:
    w = word.lower()
    return "light" if w == "lights" else w


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def default_score(z: dict[str, float], weights: dict[str, float] = DEFAULT_WEIGHTS) -> float:
    """Untrained confidence 0..1 that the word carries stress, from its within-utterance cue z-scores."""
    tot = sum(weights.values())
    s = sum(w * _finite(z.get(c, 0.0)) for c, w in weights.items()) / tot
    return sigmoid(DEFAULT_SLOPE * (s - DEFAULT_MID) * 2)


def _finite(v: float) -> float:
    return v if isinstance(v, (int, float)) and math.isfinite(v) else 0.0


# ------------------------------------------------------------------------------------------ store

@dataclass
class KeywordStats:
    stressed: list[dict[str, float]] = field(default_factory=list)
    unstressed: list[dict[str, float]] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=dict)

    @property
    def state(self) -> str:
        a, b = len(self.stressed), len(self.unstressed)
        if a >= MIN_EACH_TRAINED and b >= MIN_EACH_TRAINED:
            return "trained"
        if a >= MIN_EACH_WARMING and b >= MIN_EACH_WARMING:
            return "warming"
        return "untrained"

    @property
    def weight(self) -> float:
        """How much the per-user model counts (0 untrained .. 1 trained)."""
        s = self.state
        if s == "trained":
            return 1.0
        if s == "untrained":
            return 0.0
        n = min(len(self.stressed), len(self.unstressed))
        return n / MIN_EACH_TRAINED

    def trained_score(self, z: dict[str, float]) -> float | None:
        """P(stressed | cues) from a diagonal two-class Gaussian with pooled per-cue variance."""
        if not self.stressed or not self.unstressed:
            return None
        llr = 0.0
        for c in CUES:
            a = [_finite(f.get(c, 0.0)) for f in self.stressed]
            b = [_finite(f.get(c, 0.0)) for f in self.unstressed]
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            var = (sum((x - ma) ** 2 for x in a) + sum((x - mb) ** 2 for x in b)) / max(1, len(a) + len(b) - 2)
            var = max(var, 0.25)  # floor: few examples must not give a razor-thin class
            x = _finite(z.get(c, 0.0))
            llr += ((x - mb) ** 2 - (x - ma) ** 2) / (2 * var)
        return sigmoid(llr)


@dataclass
class UserCalibration:
    user: str
    keywords: dict[str, KeywordStats] = field(default_factory=dict)
    path: Path | None = None

    def stats(self, keyword: str) -> KeywordStats:
        return self.keywords.setdefault(canonical(keyword), KeywordStats())

    def state(self, keyword: str) -> str:
        k = self.keywords.get(canonical(keyword))
        return k.state if k else "untrained"

    def add(self, keyword: str, cues: dict[str, float], stressed: bool, source: str) -> None:
        """Store one example: cue z-scores only (numbers), never audio or the transcript."""
        k = self.stats(keyword)
        row = {c: round(_finite(cues.get(c, 0.0)), 4) for c in CUES}
        (k.stressed if stressed else k.unstressed).append(row)
        k.sources[source] = k.sources.get(source, 0) + 1

    def to_json(self) -> dict[str, Any]:
        return {"user": self.user, "version": 1, "features": list(CUES), "updated": time.strftime("%Y-%m-%d"),
                "keywords": {kw: {"state": s.state, "stressed": s.stressed, "unstressed": s.unstressed,
                                  "sources": s.sources} for kw, s in sorted(self.keywords.items())}}

    def save(self, path: Path | None = None) -> Path:
        p = path or self.path or STORE_DIR / f"{self.user}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=1))
        tmp.replace(p)
        self.path = p
        return p

    @classmethod
    def load(cls, user: str, store: Path = STORE_DIR) -> UserCalibration:
        p = store / f"{user}.json"
        if not p.exists():
            return cls(user, path=p)
        d = json.loads(p.read_text())
        kws = {kw: KeywordStats(v.get("stressed", []), v.get("unstressed", []), v.get("sources", {}))
               for kw, v in d.get("keywords", {}).items()}
        return cls(user, kws, p)


# ------------------------------------------------------------------------------------------ scoring

@dataclass
class EmphResult:
    top_word: str | None  # most stressed word overall (any word)
    keyword: str | None  # skill keyword in the utterance, if any
    conf: float | None  # P(keyword stressed)
    state: str  # calibration state for (user, keyword)
    source: str = "prosody"
    cues: dict[str, float] = field(default_factory=dict)

    def brief(self) -> str:
        if self.keyword is None:
            return f"emph: - (top {self.top_word or '-'})"
        c = "-" if self.conf is None else f"{self.conf:.2f}"
        return f"emph: {self.keyword} {c} ({self.state})"

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def find_keyword(words: list[str]) -> int | None:
    for i, w in enumerate(words):
        if w in SKILL_KEYWORDS:
            return i
    return None


def score_words(words: list[str], z: list[dict[str, float]], cal: UserCalibration | None) -> EmphResult:
    """words: normalised ASR words; z: per-word cue z-scores (same length)."""
    if not words:
        return EmphResult(None, None, None, "untrained")
    defaults = [default_score(zi) for zi in z]
    top = words[max(range(len(words)), key=lambda i: defaults[i])]
    i = find_keyword(words)
    if i is None:
        return EmphResult(top, None, None, "untrained")
    kw = canonical(words[i])
    base = defaults[i]
    stats = cal.keywords.get(kw) if cal else None
    state = stats.state if stats else "untrained"
    conf = base
    if stats and state != "untrained":
        tr = stats.trained_score(z[i])
        if tr is not None:
            conf = stats.weight * tr + (1 - stats.weight) * base
    return EmphResult(top, kw, round(conf, 3), state, cues={c: round(_finite(z[i].get(c, 0.0)), 3) for c in CUES})


_REPAIR = re.compile(r"^\s*no[,.!]?\s+(i said\s+)?(a|an|the)?\s*(?P<kw>[a-z]+)\b", re.IGNORECASE)


def organic_label(text: str, keyword: str, routed_skill: str | None) -> tuple[bool, str] | None:
    """Label a turn for organic training, or None to learn nothing.

    Repair turns ("no, a timer") are stressed examples. An ordinary mention (keyword present, but the router
    sent the turn elsewhere) is an unstressed example. Confirmations are not implemented in this demo.
    """
    m = _REPAIR.match(text or "")
    if m and canonical(m.group("kw").lower()) == keyword:
        return True, "repair"
    skill = SKILL_KEYWORDS.get(keyword)
    if skill is not None and routed_skill != skill:
        return False, "mention"
    return None


def words_of(text: str) -> list[str]:
    return _WORD.findall((text or "").lower().replace("’", "'"))


# ------------------------------------------------------------------------------------------ audio side

class EmphasisScorer:
    """Audio -> EmphResult. Word timings from mlx-whisper turbo; cues from onmysayso_voice.emphasis_cues.

    ``detector="duplexjev"`` asks DuplexJev-4B-Para on a GPU machine (through ``ssh -L 8771:127.0.0.1:8771``) which word
    is stressed; the confidence is then 1 - P(none) for the keyword when it is the chosen word.
    """

    def __init__(self, detector: str = "prosody") -> None:
        self.detector = detector

    def features(self, x) -> tuple[list[str], list[dict[str, float]]]:
        try:
            import mlx_whisper  # pyright: ignore[reportMissingImports] - not installed on Linux
        except ImportError as exc:
            raise ImportError("mlx-whisper is required for EmphasisScorer.features; install onmysayso-voice[mlx]") from exc
        import numpy as np

        from onmysayso_voice.emphasis_cues import cue_z, norm, word_feats
        r = mlx_whisper.transcribe(np.asarray(x, np.float32), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                   language="en", word_timestamps=True, initial_prompt="Librarian")
        segments = r["segments"]
        assert not isinstance(segments, str), "whisper segments are a list"
        spans = [(norm(w["word"]), float(w["start"]), float(w["end"]))
                 for s in segments for w in s.get("words", []) if norm(w["word"])]
        words = [w for w, _, _ in spans]
        if not words:
            return [], []
        z = cue_z(word_feats(np.asarray(x, np.float32), spans), words, fw=True)
        return words, [{c: z[c][i] for c in CUES} for i in range(len(words))]

    def score(self, x, cal: UserCalibration | None) -> EmphResult:
        words, z = self.features(x)
        r = score_words(words, z, cal)
        if self.detector == "duplexjev" and words:
            r = self._duplexjev(x, words, r)
        return r

    def _duplexjev(self, x, words: list[str], r: EmphResult) -> EmphResult:
        from onmysayso_providers.duplexjev import decide
        from onmysayso_voice.emphasis_cues import NONE_OPT
        q = {"id": "stress", "text": "Does the speaker stress one of these words, or none of them?",
             "options": list(dict.fromkeys(words)) + [NONE_OPT]}
        ans, _, _ = decide(x, [q])
        a = ans["stress"]
        pick = None if a["answer"] == NONE_OPT else a["answer"]
        conf = None
        if r.keyword is not None:
            conf = round(float(a["probs"].get(r.keyword, 0.0)), 3)
        return EmphResult(pick, r.keyword, conf, r.state, source="duplexjev", cues=r.cues)
