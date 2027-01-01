"""Laya typed-decisions (convaiinnovations/laya-typed-decisions, Apache-2.0) behind the Router protocol.

ModernBERT-large encoder + decision head, non-autoregressive. Runs only in the vendor venv
(~/onmysayso-data/vendor/laya-venv with `pip install laya`); the checkpoint is a dereferenced copy of
the HF-cache snapshot at ~/onmysayso-data/vendor/laya-typed-decisions.

    USE_TF=0 HF_HUB_OFFLINE=1 PYTHONPATH=. ~/onmysayso-data/vendor/laya-venv/bin/python \
        -m onmysayso_bench.router_eval --backends laya_raw,laya_head
"""

from __future__ import annotations

import os
import time

import numpy as np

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

DEFAULT_PATH = os.path.expanduser(
    os.environ.get("LAYA_MODEL", "~/onmysayso-data/vendor/laya-typed-decisions"))


class LayaRouter:
    def __init__(self, mode: str = "head", path: str = DEFAULT_PATH) -> None:
        try:
            import laya  # pyright: ignore[reportMissingImports] - eval-only, not a workspace dependency
        except ImportError as exc:
            raise ImportError("laya is required for LayaRouter; run in the eval vendor venv") from exc

        self.mode = mode
        self.agent = laya.load(path)
        qs = {**SKILL_QUESTIONS, **EXTRA_QUESTIONS}
        self.keys = list(qs)
        self.questions = {k: {"type": "noul", "instructions": v} for k, v in qs.items()}
        self.name = f"laya:typed-decisions:{mode}"

    def answers(self, text: str) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        r = self.agent.predict(f'Utterance spoken to a household voice assistant: "{text}"',
                               self.questions)
        ms = (time.perf_counter() - t0) * 1000
        return {k: float(r["answers"][k]["noul"]) for k in self.keys}, ms

    def fit(self, texts: list[str], labels: list[str | None]) -> None:
        x = [np.array([_logit(self.answers(t)[0][k]) for k in self.keys]) for t in texts]
        self.head = SoftmaxHead().fit(np.stack(x), labels)

    def route(self, text: str) -> RouteResult:
        ans, ms = self.answers(text)
        if self.mode == "head":
            scores = self.head.predict(np.array([_logit(ans[k]) for k in self.keys]))
        else:
            damp = 1.0 - max(ans["open_ended"], ans["underspecified"])
            scores = {s: ans[s] * (0.5 + 0.5 * damp) for s in SKILLS}
        skill, amb = decide(scores)
        hint = underspecified_hint(ans)
        if skill is None and hint:
            amb = True
        return RouteResult(skill, scores, extract_params(skill, text), amb, ms,
                           extra={"answers": ans, "amb_hint": hint})
