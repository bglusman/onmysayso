"""Per-word prosodic emphasis cues (pitch rise, energy, duration, pause, rise-fall) and their z-scores.

Pure maths except ``word_feats`` (Praat via parselmouth, imported lazily). Used by librarian_voice.emphasis and
by the Phase 0 emphasis spikes.
"""

from __future__ import annotations

import numpy as np

SR = 16000
CUES = ("f0", "rms", "dur", "pause", "rf")
NONE_OPT = "None of these words is emphasized"
FUNCTION_WORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "from", "by", "as", "is", "am", "are", "was", "were", "be", "been", "it", "its", "i", "you", "he", "she", "we", "they", "me", "my", "your", "our", "their", "this", "that", "these", "those", "so", "do", "did", "does", "not", "no", "uh", "um", "let's", "lets", "can", "will", "would", "should", "could", "have", "has", "had", "there", "here", "just"])


def norm(w: str) -> str:
    return "".join(ch for ch in w.lower() if ch.isalnum() or ch == "'").strip("'")


def zscores(v: list[float]) -> list[float]:
    a = np.asarray(v, dtype=float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return [0.0] * len(v)
    mu, sd = a[ok].mean(), a[ok].std()
    if sd == 0:
        return [0.0] * len(v)
    return [float((x - mu) / sd) if np.isfinite(x) else 0.0 for x in a]


def cue_z(feats: list[dict[str, float]], words: list[str], fw: bool) -> dict[str, list[float]]:
    z = {c: zscores([f[c] for f in feats]) for c in CUES}
    if fw:
        for c in ("dur", "pause"):
            z[c] = [min(v, 0.0) if w in FUNCTION_WORDS else v for v, w in zip(z[c], words, strict=False)]
    return z


def word_feats(x: np.ndarray, spans: list[tuple[str, float, float]]) -> list[dict[str, float]]:
    import parselmouth

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=SR)
    p = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    f0, t = p.selected_array["frequency"], p.xs()
    voiced = f0[f0 > 0]
    ref = float(np.median(voiced)) if len(voiced) else 100.0
    out, prev_end = [], None
    for w, s, e in spans:
        seg = f0[(t >= s) & (t <= e) & (f0 > 0)]
        st = 12 * np.log2(seg / ref) if len(seg) else np.array([])
        if len(st) >= 3:
            k = max(1, len(st) // 5)
            rf = float(st.max() - (st[:k].mean() + st[-k:].mean()) / 2)
        else:
            rf = float("nan")
        a = x[int(s * SR): max(int(e * SR), int(s * SR) + 160)]
        fr = a[: len(a) // 160 * 160].reshape(-1, 160) if len(a) >= 160 else a.reshape(1, -1)
        rms = float(np.sqrt(np.mean(fr ** 2, axis=1)).max()) if fr.size else 0.0
        out.append({"f0": float(np.percentile(st, 90)) if len(st) else float("nan"),
                    "rms": 20 * float(np.log10(rms + 1e-6)), "dur": (e - s) / max(1, len(w)),
                    "pause": max(0.0, s - prev_end) if prev_end is not None else 0.0, "rf": rf})
        prev_end = e
    return out
