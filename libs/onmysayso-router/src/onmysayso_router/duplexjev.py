"""DuplexJev-4B-Para as a fast-path router: the Jev skill questions asked about TTS audio.

Audio: Qwen3-TTS 1.7B CustomVoice (voice ryan) renders of every intents.jsonl utterance
(rendered beforehand), sent to a DuplexJev server on a GPU machine.
Same 8 yes/no questions as JevRouter, one decide() call per clip (shared audio prefix).
Early routing (60% of words) crops the audio at the same word fraction of the speech span;
this is an approximation (TTS words are not equal length). Params come from the shared text
extractor on the transcript (the model only answers the questions).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from onmysayso_providers.duplexjev import decide as dj_decide
from onmysayso_router.route import (
    EXTRA_QUESTIONS,
    SKILL_QUESTIONS,
    SKILLS,
    RouteResult,
    SoftmaxHead,
    _logit,
    decide,
    extract_params,
    underspecified_hint,
)

AUDIO_DIR = Path.home() / "onmysayso-data/runs/duplexjev/router"
INTENTS = Path(__file__).resolve().parent / "intents.jsonl"
PAD_HEAD, PAD_TAIL = 3200, 4800  # render_tts.py padding (samples at 16 kHz)


def crop_for_prefix(n_samples: int, n_words: int, n_prefix_words: int) -> int:
    """Sample count keeping the first n_prefix_words of n_words, assuming equal-length words."""
    span = n_samples - PAD_HEAD - PAD_TAIL
    return PAD_HEAD + math.ceil(span * n_prefix_words / n_words)


# mode "mc": one closed-set question (the model's trained format: short options + a none option)
MC_OPTIONS = {
    "ha_device": "control a smart-home device", "timer": "a timer or alarm",
    "recipe": "the recipe being cooked", "fact_lookup": "a quick factual question",
    "calendar": "the family calendar", "send_message": "send a message to someone",
    None: "something else, or open conversation",
}
MC_Q = {"id": "skill", "text": "What does the user want?", "options": list(MC_OPTIONS.values())}


class DuplexJevRouter:
    def __init__(self, mode: str = "head") -> None:
        self.mode = mode
        self.name = f"duplexjev:4b-para:{mode}"
        rows = [json.loads(x) for x in INTENTS.read_text().splitlines() if x.strip()]
        self.by_text = {r["text"]: r["id"] for r in rows}
        self.questions = [{"id": k, "text": v, "options": ["yes", "no"]}
                          for k, v in {**SKILL_QUESTIONS, **EXTRA_QUESTIONS}.items()]
        self.cache: dict[str, tuple[dict[str, float], float]] = {}

    def audio(self, text: str) -> np.ndarray:
        if text in self.by_text:
            x, _ = sf.read(AUDIO_DIR / f"r{self.by_text[text]}.wav", dtype="float32")
            return x
        full = next(t for t in self.by_text if t.startswith(text))  # early-routing prefix
        x, _ = sf.read(AUDIO_DIR / f"r{self.by_text[full]}.wav", dtype="float32")
        return x[: crop_for_prefix(len(x), len(full.split()), len(text.split()))]

    def answers(self, text: str) -> tuple[dict[str, float], float]:
        if text not in self.cache:
            if self.mode == "mc":
                ans, _model_ms, rtt = dj_decide(self.audio(text), [MC_Q])
                probs = ans["skill"]["probs"]
                self.cache[text] = ({str(k): float(probs[v]) for k, v in MC_OPTIONS.items()}, rtt)
            else:
                ans, _model_ms, rtt = dj_decide(self.audio(text), self.questions)
                self.cache[text] = ({k: float(v["probs"]["yes"]) for k, v in ans.items()}, rtt)
        return self.cache[text]

    def _vec(self, ans: dict[str, float]) -> np.ndarray:
        return np.array([_logit(ans[k]) for k in [*SKILL_QUESTIONS, *EXTRA_QUESTIONS]])

    def fit(self, texts: list[str], labels: list[str | None]) -> None:
        if self.mode == "mc":
            return
        self.head = SoftmaxHead().fit(np.stack([self._vec(self.answers(t)[0]) for t in texts]), labels)

    def route(self, text: str) -> RouteResult:
        ans, ms = self.answers(text)
        t0 = time.perf_counter()
        if self.mode == "mc":
            scores = {s: ans[s] for s in SKILLS}
        elif self.mode == "head":
            scores = self.head.predict(self._vec(ans))
        else:
            damp = 1.0 - max(ans["open_ended"], ans["underspecified"])
            scores = {s: ans[s] * (0.5 + 0.5 * damp) for s in SKILLS}
        skill, amb = decide(scores)
        hint = underspecified_hint(ans)
        if skill is None and hint:
            amb = True
        ms += (time.perf_counter() - t0) * 1000
        extra: dict[str, Any] = {"answers": ans, "amb_hint": hint}
        return RouteResult(skill, scores, extract_params(skill, text), amb, ms, 0.0, extra=extra)
