"""Hosted router arms for the provider comparison (hosted side).

Two shapes, both behind the Router protocol so eval.py scores them like every other backend:

* Decisions APIs (calibrated per-question probabilities, no generation): OpenAI ``/v1/decisions``
  (gpt-6-luna, "predicate" questions) and Gemini ``/v1beta/decisions`` (gemini-decision-1, "noul"
  questions). Same 8 questions as hosted Jev; ``raw`` and ``head`` modes as in JevRouter. These
  are the "probability features + trained head" recipe for providers whose API exposes them.
* Structured-output LLM routers (OpenAI, Anthropic, Gemini chat models): the SmallLLMRouter
  prompt and JSON schema, sent to a hosted model.

Only synthetic utterances from intents.jsonl are sent. Spend is computed from returned token
usage and the price table below and is capped across all hosted arms in one process.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, ClassVar

import numpy as np

from librarian_router.route import (
    _PARAM_HINTS,
    EXTRA_QUESTIONS,
    SKILL_QUESTIONS,
    SKILLS,
    MissingKey,
    RouteResult,
    SoftmaxHead,
    SpendCapExceeded,
    _logit,
    _post,
    decide,
    extract_params,
    underspecified_hint,
)

# USD per 1M tokens (input, output), standard tier, read 2026-12-06 from
# developers.openai.com/api/docs/pricing, aistudio.google.com/docs/pricing,
# platform.claude.com/docs/en/about-claude/pricing.
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00),
    "gemini-decision-1": (0.10, 0.0),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-4-neon": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    pin, pout = PRICES[model]
    return (tokens_in * pin + tokens_out * pout) / 1e6


class Budget:
    """Process-wide hosted spend ledger; every arm checks it before each call."""

    cap_usd: ClassVar[float] = float(os.environ.get("HOSTED_CAP_USD", "4.0"))
    spent: ClassVar[float] = 0.0

    @classmethod
    def check(cls) -> None:
        if cls.spent >= cls.cap_usd:
            raise SpendCapExceeded(f"hosted spend ${cls.spent:.4f} >= cap ${cls.cap_usd}")

    @classmethod
    def add(cls, usd: float) -> None:
        cls.spent += usd


def _key(var: str) -> str:
    k = os.environ.get(var)
    if not k:
        raise MissingKey(f"{var} not set in environment")
    return k


QUESTIONS = {**SKILL_QUESTIONS, **EXTRA_QUESTIONS}
STATE = 'Utterance spoken to a household voice assistant: "{text}"'


def parse_openai_decision(d: dict[str, Any]) -> dict[str, float]:
    """OpenAI predicate answers come back as an ordered list with ``name`` and ``probability``."""
    out = {}
    for a in d.get("answers", []):
        if a.get("type") == "predicate" and a.get("name") in QUESTIONS:
            out[a["name"]] = float(a["probability"])
    missing = set(QUESTIONS) - set(out)
    if missing:
        raise RuntimeError(f"openai decisions: missing/refused answers {sorted(missing)}")
    return out


def parse_gemini_decision(d: dict[str, Any]) -> dict[str, float]:
    """Gemini noul answers come back keyed by question name, like OpenRouter Jev."""
    ans = d.get("answers", {})
    out = {}
    for k in QUESTIONS:
        a = ans.get(k, {})
        if a.get("type") != "noul":
            raise RuntimeError(f"gemini decisions: missing noul answer {k}: {str(a)[:100]}")
        out[k] = float(a["noul"])
    return out


class DecisionsRouter:
    """Hosted Decisions API (openai | gemini) with JevRouter's raw/head scoring."""

    machine: ClassVar[dict[str, Any]]
    cache: ClassVar[dict[tuple[str, str], tuple[dict[str, float], float, float]]] = {}

    def __init__(self, provider: str, mode: str = "head") -> None:
        self.provider, self.mode = provider, mode
        if provider == "openai":
            self.model, self.key = "gpt-6-luna", _key("OPENAI_API_KEY")
        elif provider == "gemini":
            self.model, self.key = "gemini-decision-1", _key("GEMINI_API_KEY")
        else:
            raise ValueError(provider)
        self.name = f"decisions:{provider}:{self.model}:{mode}"
        self.machine = {"host": f"{provider} hosted API", "chip": self.model, "ram_gb": 0.0,
                        "os": "hosted"}
        self.spent = 0.0
        self.min_interval_s = float(os.environ.get("DECISIONS_MIN_INTERVAL_S", "0"))

    last_call: ClassVar[float] = 0.0

    def _call(self, text: str) -> tuple[dict[str, float], float]:
        if self.provider == "openai":
            body = {"model": self.model, "input": STATE.format(text=text),
                    "questions": [{"type": "predicate", "name": k, "instructions": v}
                                  for k, v in QUESTIONS.items()]}
            d = _post("https://api.openai.com/v1/decisions", body,
                      {"Authorization": f"Bearer {self.key}"})
            u = d.get("usage", {})
            return parse_openai_decision(d), cost(self.model, u.get("input_tokens", 0),
                                                  u.get("output_tokens", 0))
        body = {"model": self.model, "input": STATE.format(text=text),
                "questions": {k: {"type": "noul", "instructions": v} for k, v in QUESTIONS.items()}}
        d = _post("https://generativelanguage.googleapis.com/v1beta/decisions", body,
                  {"x-goog-api-key": self.key})
        u = d.get("usage", {})
        return parse_gemini_decision(d), cost(self.model, u.get("total_input_tokens", 0), 0)

    def answers(self, text: str) -> tuple[dict[str, float], float, float]:
        hit = DecisionsRouter.cache.get((self.model, text))
        if hit is not None:
            return hit
        Budget.check()
        # Free-tier Gemini keys are rate limited per minute; space calls (latency excludes the wait).
        wait = self.min_interval_s - (time.monotonic() - DecisionsRouter.last_call)
        if wait > 0:
            time.sleep(wait)
        DecisionsRouter.last_call = time.monotonic()
        t0 = time.perf_counter()
        ans, usd = self._call(text)
        ms = (time.perf_counter() - t0) * 1000
        Budget.add(usd)
        self.spent += usd
        DecisionsRouter.cache[(self.model, text)] = (ans, ms, usd)
        return ans, ms, usd

    def _vec(self, ans: dict[str, float]) -> np.ndarray:
        return np.array([_logit(ans[k]) for k in QUESTIONS])

    def fit(self, texts: list[str], labels: list[str | None]) -> None:
        self.head = SoftmaxHead().fit(np.stack([self._vec(self.answers(t)[0]) for t in texts]),
                                      labels)

    def route(self, text: str) -> RouteResult:
        ans, ms, usd = self.answers(text)
        if self.mode == "head":
            scores = self.head.predict(self._vec(ans))
        else:
            damp = 1.0 - max(ans["open_ended"], ans["underspecified"])
            scores = {s: ans[s] * (0.5 + 0.5 * damp) for s in SKILLS}
        skill, amb = decide(scores)
        hint = underspecified_hint(ans)
        if skill is None and hint:
            amb = True
        return RouteResult(skill, scores, extract_params(skill, text), amb, ms, usd,
                           extra={"answers": ans, "amb_hint": hint})


class GoDecisionsRouter(DecisionsRouter):
    """Decisions models over OpenCode Go ``/systemone`` (jev-1.14, gemini-decision-1,
    gpt-6-luna-decision): same 8 noul questions, raw/head scoring as DecisionsRouter.

    Unmetered on the Go subscription; ``cost_usd`` stays 0 and list price is tracked separately.
    The client raises BillingSourceError (fatal) if a response is not billed to "go".
    """

    def __init__(self, model: str, mode: str = "head") -> None:
        from librarian_providers.opencode_go import GO_BASE, OpenCodeGo

        self.provider, self.model, self.mode = "opencodego", model, mode
        self.client = OpenCodeGo()
        prefix = "jev_api" if model.startswith("jev-") else "decisions"
        self.name = f"{prefix}:opencodego:{model}:{mode}"
        self.machine = {"host": "opencode.ai Go hosted API", "chip": model, "ram_gb": 0.0,
                        "os": "hosted", "base_url": GO_BASE}
        self.spent = 0.0
        self.min_interval_s = 0.0

    @property
    def list_cost_usd(self) -> float:
        return self.client.list_cost_usd

    def _call(self, text: str) -> tuple[dict[str, float], float]:
        ans, u, _ = self.client.systemone(self.model, STATE.format(text=text), QUESTIONS)
        return ans, u.cost_usd


# ---------------------------------------------------------------- structured-output LLM arms

SYSTEM = (
    "You route utterances for a household voice assistant. For each skill answer true "
    "only if the utterance is clearly a request for that skill: "
    + "; ".join(f"{s}: {q}" for s, q in SKILL_QUESTIONS.items())
    + ". open_ended: " + EXTRA_QUESTIONS["open_ended"]
    + " underspecified: " + EXTRA_QUESTIONS["underspecified"]
    + " Set skill to the single matching skill, or none if open-ended, unclear or "
    "matching several. Fill params for that skill using these keys: " + _PARAM_HINTS
    + " Reply with JSON only."
)
# params is a JSON string so the schema stays strict-mode compatible across providers.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{s: {"type": "boolean"} for s in SKILLS},
        "open_ended": {"type": "boolean"},
        "underspecified": {"type": "boolean"},
        "skill": {"type": "string", "enum": SKILLS + ["none"]},
        "params_json": {"type": "string", "description": "JSON object of params, {} if none"},
    },
    "required": SKILLS + ["open_ended", "underspecified", "skill", "params_json"],
    "additionalProperties": False,
}


def scores_from_struct(out: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any], bool]:
    """Same mapping as SmallLLMRouter: booleans -> {0,1}, halved if open/underspecified."""
    scores = {s: 1.0 if out.get(s) else 0.0 for s in SKILLS}
    if out.get("open_ended") or out.get("underspecified"):
        scores = {s: v * 0.5 for s, v in scores.items()}
    try:
        params = json.loads(out.get("params_json") or "{}")
    except json.JSONDecodeError:
        params = {}
    return scores, params if isinstance(params, dict) else {}, bool(out.get("underspecified"))


def _json_obj(txt: str) -> dict[str, Any]:
    """First JSON object in a reply (tolerates code fences or leading prose)."""
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j < i:
        raise json.JSONDecodeError("no JSON object", txt, 0)
    return json.loads(txt[i:j + 1])


REASONING_MANDATORY = {"google/gemini-3.5-flash-lite", "google/gemini-4-neon",
                       "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.5"}


class StructLLMRouter:
    def __init__(self, provider: str, model: str) -> None:
        self.provider, self.model = provider, model
        if provider == "opencodego":
            from librarian_providers.opencode_go import OpenCodeGo

            self.key, self.client = "", OpenCodeGo(timeout=60.0)
            host = "opencode.ai Go hosted API"
        else:
            self.key = _key({"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
                             "gemini": "GEMINI_API_KEY",
                             "openrouter": "OPENROUTER_API_KEY"}[provider])
            host = f"{provider} hosted API"
        self.name = f"struct_llm:{provider}:{model}"
        self.machine = {"host": host, "chip": model, "ram_gb": 0.0, "os": "hosted"}
        self.spent = 0.0

    def _call_openrouter(self, text: str) -> tuple[dict[str, Any], float]:
        # Reasoning off where the endpoint allows it (latency); some endpoints make it mandatory,
        # so those get the lowest effort instead.
        reasoning = ({"effort": "minimal"} if self.model in REASONING_MANDATORY
                     else {"enabled": False})
        d = _post("https://openrouter.ai/api/v1/chat/completions", {
            "model": self.model, "reasoning": reasoning, "temperature": 0, "max_tokens": 600,
            "usage": {"include": True},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": text}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "route", "strict": True, "schema": SCHEMA}},
        }, {"Authorization": f"Bearer {self.key}"})
        return json.loads(d["choices"][0]["message"]["content"]), float(d["usage"]["cost"])

    def _call(self, text: str) -> tuple[dict[str, Any], int, int]:
        if self.provider == "openai":
            d = _post("https://api.openai.com/v1/chat/completions", {
                "model": self.model, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": text}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "route", "strict": True, "schema": SCHEMA}},
            }, {"Authorization": f"Bearer {self.key}"})
            u = d["usage"]
            return (json.loads(d["choices"][0]["message"]["content"]), u["prompt_tokens"],
                    u["completion_tokens"])
        if self.provider == "anthropic":
            d = _post("https://api.anthropic.com/v1/messages", {
                "model": self.model, "max_tokens": 400, "system": SYSTEM,
                "messages": [{"role": "user", "content": text}],
                "tools": [{"name": "route", "description": "Report the routing decision.",
                           "input_schema": SCHEMA}],
                "tool_choice": {"type": "tool", "name": "route"},
            }, {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
            block = next(b for b in d["content"] if b.get("type") == "tool_use")
            u = d["usage"]
            return block["input"], u["input_tokens"], u["output_tokens"]
        gschema = {k: v for k, v in SCHEMA.items() if k != "additionalProperties"}
        d = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}"
                  ":generateContent", {
                      "systemInstruction": {"parts": [{"text": SYSTEM}]},
                      "contents": [{"role": "user", "parts": [{"text": text}]}],
                      "generationConfig": {"responseMimeType": "application/json",
                                           "responseSchema": gschema, "temperature": 0,
                                           "thinkingConfig": {"thinkingBudget": 0}},
                  }, {"x-goog-api-key": self.key})
        u = d.get("usageMetadata", {})
        txt = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
        return (json.loads(txt), u.get("promptTokenCount", 0),
                u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0))

    def route(self, text: str) -> RouteResult:
        Budget.check()
        t0 = time.perf_counter()
        try:
            if self.provider == "openrouter":
                out, usd = self._call_openrouter(text)
            elif self.provider == "opencodego":
                txt, u, _ = self.client.chat(self.model, SYSTEM, text, max_tokens=600,
                                             json_schema=SCHEMA)
                out, usd = _json_obj(txt), u.cost_usd
            else:
                out, tin, tout = self._call(text)
                usd = cost(self.model, tin, tout)
        except (KeyError, IndexError, StopIteration, TypeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"{self.name}: unparseable response for {text!r}: {e}") from e
        ms = (time.perf_counter() - t0) * 1000
        Budget.add(usd)
        self.spent += usd
        scores, params, hint = scores_from_struct(out)
        skill, amb = decide(scores)
        if skill is None and hint:
            amb = True
        return RouteResult(skill, scores, params if skill else {}, amb, ms, usd,
                           extra={"llm_skill": out.get("skill"), "amb_hint": hint})
