"""Pure scoring for the fuller Gemini Live evaluation: tool-call grading, stress-answer parsing, percentiles,
speech-end detection. No network, no audio libraries beyond numpy."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

NONE = "none"


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    k = max(1, math.ceil(q / 100 * len(s)))
    return s[k - 1]


def median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def speech_end_s(x: np.ndarray, sr: int, frame_ms: int = 20, rel_db: float = -35.0) -> float:
    """Time (s) at the end of the last frame whose RMS is within rel_db of the loudest frame."""
    n = sr * frame_ms // 1000
    frames = len(x) // n
    if frames == 0:
        return 0.0
    rms = np.sqrt(np.mean(x[: frames * n].astype(np.float64).reshape(frames, n) ** 2, axis=1)) + 1e-12
    db = 20 * np.log10(rms / rms.max())
    loud = np.nonzero(db >= rel_db)[0]
    return float((loud[-1] + 1) * n / sr) if len(loud) else 0.0


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"[^a-z0-9 ]+", "", v.lower()).strip()
    if isinstance(v, list):
        return sorted(_norm(i) for i in v)
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def arg_matches(actual: Any, want: Any) -> bool:
    """want: a literal, a tuple of acceptable literals, or a callable predicate. Strings compare normalised;
    a wanted string also matches when it is contained in the actual string ("living room" in "the living room")."""
    if callable(want):
        try:
            return bool(want(actual))
        except (TypeError, ValueError):
            return False
    if isinstance(want, tuple):
        return any(arg_matches(actual, w) for w in want)
    a, w = _norm(actual), _norm(want)
    if isinstance(a, str) and isinstance(w, str):
        return a == w or (bool(w) and w in a)
    return a == w


def _call_score(call: dict, exp: dict) -> float:
    """Fraction of expected args matched (1.0 when no args are specified)."""
    want = exp.get("args", {})
    if not want:
        return 1.0
    args = call.get("args", {})
    return sum(arg_matches(args.get(k), w) for k, w in want.items()) / len(want)


def grade_turn(calls: list[dict], expected: list[dict | None]) -> dict[str, Any]:
    """Grade one user turn. ``expected`` lists acceptable outcomes; None = no tool call is acceptable,
    a dict = {"name": ..., "args": {k: want}}. The turn's calls are compared as a set to each outcome
    (single-call outcomes; extra calls make the turn wrong). Returns the best-matching outcome's grade:
      correct   - right tool (or correctly no tool) with all args matched
      wrong_call - a call was made where none was acceptable, or a call to a tool no outcome names
      missed    - no call, but every acceptable outcome needed one
      arg_acc   - argument accuracy of the best right-name call (None when not applicable)"""
    names = [c["name"] for c in calls]
    best: dict[str, Any] = {"correct": False, "wrong_call": False, "missed": False, "arg_acc": None}
    if not calls:
        if None in expected:
            return {**best, "correct": True}
        return {**best, "missed": True}
    expected_names = {e["name"] for e in expected if e}
    if not expected_names or any(n not in expected_names for n in names) or len(calls) > 1:
        # Allow repeated calls to one acceptable tool only when all of them are right (e.g. two list items).
        if expected_names and len(set(names)) == 1 and names[0] in expected_names:
            exp = next(e for e in expected if e and e["name"] == names[0])
            acc = min(_call_score(c, exp) for c in calls)
            return {**best, "correct": acc == 1.0, "arg_acc": round(acc, 3)}
        return {**best, "wrong_call": True}
    scores = [_call_score(calls[0], e) for e in expected if e and e["name"] == names[0]]
    acc = max(scores)
    return {**best, "correct": acc == 1.0, "arg_acc": round(acc, 3)}


def summarize_turns(grades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(grades)
    accs = [g["arg_acc"] for g in grades if g["arg_acc"] is not None]
    return {"turns": n, "correct_rate": round(sum(g["correct"] for g in grades) / n, 3) if n else None,
            "wrong_calls": sum(g["wrong_call"] for g in grades), "missed": sum(g["missed"] for g in grades),
            "arg_acc_mean": round(sum(accs) / len(accs), 3) if accs else None}


def parse_stress_answer(text: str, sentence_words: list[str]) -> str | None:
    """Map the model's spoken answer to a sentence word, or None for 'none'/unparseable.
    Prefers an exact sentence word in the answer; 'none'/'no word' -> None."""
    t = re.sub(r"[^a-z' ]+", " ", text.lower()).split()
    if not t:
        return None
    if t[0] in (NONE, "no", "nothing") or "none" in t[:3]:
        return None
    words = [re.sub(r"[^a-z']+", "", w.lower()) for w in sentence_words]
    for w in t:
        if w in words and w not in ("the", "a", "word", "is", "stressed"):
            return w
    return None


def stress_pr(items: list[dict[str, Any]]) -> dict[str, Any]:
    """items: {stressed: bool, pred: str|None, targets: set of stressed words}. Same definitions as the
    DuplexJev real-emphasis eval: precision = hits / emitted (over all clips), recall = hits / stressed clips,
    plain_not_flagged = share of unstressed clips answered 'none'."""
    emitted = sum(it["pred"] is not None for it in items)
    tp = sum(it["pred"] is not None and it["pred"] in it["targets"] for it in items)
    pos = sum(it["stressed"] for it in items)
    neg = [it for it in items if not it["stressed"]]
    return {"n_stressed": pos, "n_plain": len(neg), "precision": round(tp / emitted, 3) if emitted else 0.0,
            "recall": round(tp / pos, 3) if pos else 0.0,
            "plain_not_flagged": round(sum(it["pred"] is None for it in neg) / len(neg), 3) if neg else None}


def cost_per_hour(in_min_rate: float, out_min_rate: float, mic_open_share: float, model_talk_share: float) -> float:
    """USD per hour of session: audio-in billed for the share of the hour the mic streams, audio-out for the
    share the model speaks."""
    return round(60 * (in_min_rate * mic_open_share + out_min_rate * model_talk_share), 4)
