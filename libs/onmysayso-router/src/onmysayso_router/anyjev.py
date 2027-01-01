"""AnyJev (Nokia, Apache-2.0) Decider over a local MLX model, behind the Router protocol.

Runs only in the vendor venv (~/onmysayso-data/vendor/anyjev-venv, which has `anyjev` and `mlx-lm`);
the project venv does not depend on either. AnyJev's Backend protocol needs only a tokenizer and
full-vocabulary next-token logprobs for given ids, so this file provides an MLX backend for it.

    PYTHONPATH=. ~/onmysayso-data/vendor/anyjev-venv/bin/python -m onmysayso_bench.router_eval --backends anyjev
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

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

DEFAULT_MODEL = os.path.expanduser(
    os.environ.get("ANYJEV_MLX_MODEL", "~/onmysayso-data/vendor/qwen3-1.7b-4bit-mlx"))


def p_yes(dist: dict[Any, float]) -> float:
    """P(yes) from an AnyJev noul distribution (options "Yes"/"No"); never guesses."""
    norm = {str(o).strip().lower(): float(v) for o, v in dist.items()}
    if "yes" in norm:
        return norm["yes"]
    if "no" in norm:
        return 1.0 - norm["no"]
    raise ValueError(f"noul distribution has no Yes/No outcome: {dist!r}")


class MLXBackend:
    """AnyJev Backend: next-token log-softmax at the last prompt position via mlx-lm."""

    def __init__(self, path: str = DEFAULT_MODEL) -> None:
        try:
            import mlx_lm  # pyright: ignore[reportMissingImports] - eval-only, not a workspace dependency
        except ImportError as exc:
            raise ImportError("mlx-lm is required for MLXBackend; run in the eval vendor venv") from exc

        self.model, wrapper = mlx_lm.load(path)
        self.tokenizer = wrapper._tokenizer  # the HF tokenizer (encode / chat_template)
        self.name = f"mlx:{os.path.basename(path)}"

    def next_token_logprobs(self, prompts: Sequence[str],
                            token_ids: Sequence[Sequence[int]]) -> list[np.ndarray]:
        try:
            import mlx.core as mx  # pyright: ignore[reportMissingImports] - not installed on Linux
        except ImportError as exc:
            raise ImportError("mlx is required for MLXBackend; run in the Apple-silicon eval vendor venv") from exc

        out = []
        for p, ids in zip(prompts, token_ids, strict=True):
            toks = self.tokenizer.encode(p, add_special_tokens=False)
            logits = self.model(mx.array([toks]))[0, -1].astype(mx.float32)
            lp = logits - mx.logsumexp(logits)
            out.append(np.array(lp[mx.array(list(ids))]).astype(np.float64))
        return out


class AnyJevRouter:
    """Eight AnyJev yes/no (noul) questions per utterance at L0; raw or dev-trained head."""

    def __init__(self, mode: str = "head", path: str = DEFAULT_MODEL) -> None:
        try:
            from anyjev import Decider, Question  # pyright: ignore[reportMissingImports] - eval-only, not a workspace dependency
        except ImportError as exc:
            raise ImportError("anyjev is required for AnyJevRouter; run in the eval vendor venv") from exc

        self.mode = mode
        self.backend = MLXBackend(path)
        self.decider = Decider(self.backend)
        qs = {**SKILL_QUESTIONS, **EXTRA_QUESTIONS}
        self.keys = list(qs)
        self.questions = [Question.noul(v, name=k) for k, v in qs.items()]
        self.name = f"anyjev:{self.backend.name}:{mode}"

    def answers(self, text: str) -> tuple[dict[str, float], float]:
        state = f'Utterance spoken to a household voice assistant: "{text}"'
        t0 = time.perf_counter()
        ds = self.decider.decide(state, self.questions)
        ms = (time.perf_counter() - t0) * 1000
        out: dict[str, float] = {}
        for k in self.keys:
            out[k] = p_yes(ds[k].distribution)
        return out, ms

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
