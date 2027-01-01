"""Fast-path skill router.

A Router answers "which household skill is this, if any?" quickly, without a full LLM.
Every backend returns per-skill scores in [0, 1]; ``decide`` turns them into a skill, a
fall-through (None -> LLM), or an ambiguity flag. Parameters come either from the backend
itself (small_llm) or from the shared rule extractor ``extract_params``.

The OpenRouter decisions call and the "Jev as feature extractor + small trained head" recipe are
adapted from the author's own earlier decision bench.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

SKILLS = ["ha_device", "timer", "recipe", "fact_lookup", "calendar", "send_message"]

# One yes/no question per skill, answered in parallel and in isolation (Jev style).
SKILL_QUESTIONS = {
    "ha_device": "Is this a request to control or check a smart-home device (lights, thermostat, "
    "locks, fans, blinds, doors)?",
    "timer": "Is this a request to set, check, stop or cancel a timer or alarm?",
    "recipe": "Is this a request to navigate the recipe currently being cooked (next step, "
    "previous step, repeat, ingredients or amounts in the recipe)?",
    "fact_lookup": "Is this a simple factual question with one short answer (weather, time, "
    "date, unit conversion, spelling, definition, a single fact)?",
    "calendar": "Is this a request to check, add or remove an event on the family calendar?",
    "send_message": "Is this a request to send a message or announcement to a specific person?",
}
EXTRA_QUESTIONS = {
    "open_ended": "Is this an open-ended request that needs conversation, creativity, advice or "
    "multi-step reasoning rather than a single quick action?",
    "underspecified": "Is the request missing information needed to act on it (unclear what "
    "'it' refers to, or it could mean several different things)?",
}


@dataclass
class RouteResult:
    skill: str | None
    scores: dict[str, float]
    params: dict[str, Any]
    ambiguous: bool
    latency_ms: float
    cost_usd: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class Router(Protocol):
    name: str

    def route(self, text: str) -> RouteResult: ...


def decide(
    scores: dict[str, float], threshold: float = 0.7, ambiguity_gap: float = 0.15
) -> tuple[str | None, bool]:
    """Top below threshold -> (None, False); runner-up within ambiguity_gap of the top -> (None, True).

    Any non-finite score (NaN/inf from a bad feature or overflow) means the scores cannot be
    trusted, so the utterance falls through to the LLM rather than taking the fast path.
    """
    if not scores or not all(math.isfinite(v) for v in scores.values()):
        return None, False
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, p = ranked[0]
    if p < threshold:
        return None, False
    if len(ranked) > 1:
        p2 = ranked[1][1]
        # No threshold gate on the runner-up: gating it made {0.70, 0.699} confident but {0.70, 0.70} ambiguous.
        if p - p2 <= ambiguity_gap:
            return None, True
    return top, False


# ---------------------------------------------------------------- rule-based parameter extraction

_NUM = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "couple": 2,
}
_UNIT = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}
# Tuned on the dev split only (see test_extractor_is_exact_on_dev_split); test-split param_exact
# is held out. Vocabularies are either generic household lists or the _PARAM_HINTS schema enums;
# no rule exists only because a test utterance needed it.
_ROOMS = ["living room", "dining room", "kitchen", "bedroom", "basement", "porch", "garage",
          "bathroom", "office", "hallway"]
_DEVICES = [("thermostat", "thermostat"), ("garage door", "garage door"), ("blind", "blinds"),
            ("fan", "fan"), ("lock", "lock"), ("light", "light")]
_WHEN = ["this weekend", "today", "tomorrow", "monday", "tuesday", "wednesday", "thursday",
         "friday", "saturday", "sunday"]
# The action is the earliest action verb in the utterance, so "lock" the device noun at the end of
# "turn off the smart lock" or "open the front door lock" does not override the real verb.
_ACTIONS = [("dim", r"\bdim\b|\bdimmer\b(?! switch)"), ("unlock", r"\bunlock\b"), ("lock", r"\block\b"),
            ("open", r"\bopen\b"), ("close", r"\bclose\b"), ("off", r"\boff\b"),
            # Bare "on" only when it is not a preposition ("on the porch", "on my desk").
            ("on", r"\bon\b(?!\s+(?:the|a|an|my|our|your|this|that)\b)"), ("set", r"\bset\b")]
# A verb-particle phrase ("turn off", "switch the fan on") names the action outright and beats any
# bare on/off elsewhere: "On the porch, turn off the light" is "off".
_SWITCH = re.compile(r"\b(?:turn|switch|flip|shut)\b(?:\s+[\w'-]+){0,3}?\s+(on|off)\b")
# Spoken fractions rewritten before the <number> <unit> scan.
_FRACTIONS = [(r"\b(?:an|a|one) hour and a half\b", "90 minutes"),
              (r"\b(?:half an|a half|half a|half) hour\b", "30 minutes"),
              (r"\b(?:half a|a half) minute\b", "30 seconds")]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}


def _num(tok: str) -> float | None:
    if len(tok) > 9:  # no spoken number; int() and float arithmetic raise on very long ones
        return None
    if tok.isdigit():
        return int(tok)
    if re.fullmatch(r"\d+\.\d+", tok):
        return float(tok)
    return _NUM.get(tok)


def _count(words: list[str]) -> float | None:
    """Number spoken just before a unit: "5", "five", "twenty five", "twenty-five"."""
    if not words:
        return None
    last = words[-1]
    if "-" in last and not last.isdigit():
        tens, _, unit = last.partition("-")
        ones = _num(unit)
        if tens in _TENS and ones is not None and ones < 10:
            return _TENS[tens] + ones
    n = _num(last)
    if n is not None and n < 10 and len(words) > 1 and words[-2] in _TENS:
        return _TENS[words[-2]] + n
    return n


def _duration(t: str) -> int | None:
    """Sum every <number> <unit> in the utterance: "1 hour and 30 minutes" -> 5400."""
    for pat, rep in _FRACTIONS:
        t = re.sub(pat, rep, t)
    total, found = 0.0, False
    for m in re.finditer(r"\b(second|sec|minute|min|hour|hr)s?\b", t):
        n = _count(t[:m.start()].split()[-2:])
        if n is not None:
            total += n * _UNIT[m.group(1)]
            found = True
    return round(total) if found else None


# Timer questions must never create a timer ("how long is left on the timer?" once set a 1-hour timer).
_TIMER_CANCEL = re.compile(r"\b(cancel|stop|clear|delete)\b")
_TIMER_LIST = re.compile(r"\b(list|what|which|any|how many)\b(?:\s+\w+){0,3}?\s+timers\b|\btimers\b.*\b(running|set|going)\b")
_TIMER_QUERY = re.compile(
    r"\bhow (?:long|much time)\b|\b(?:time )?(?:left|remaining)\b|\bstill (?:running|going|on)\b"
    r"|^(?:is|are|check|when)\b|\bwhen (?:will|does|is)\b")


def timer_intent(text: str) -> str:
    """'cancel' | 'list' | 'query' | 'set' from the words alone; a question is never 'set'."""
    t = text.lower().strip().rstrip("?.!")
    if _TIMER_CANCEL.search(t):
        return "cancel"
    if _TIMER_LIST.search(t):
        return "list"
    if _TIMER_QUERY.search(t) or text.strip().endswith("?") and _duration(t) is None:
        return "query"
    return "set"


def extract_params(skill: str | None, text: str) -> dict[str, Any]:
    t = text.lower().strip().rstrip("?.!")
    p: dict[str, Any] = {}
    if skill == "ha_device":
        for k, v in _DEVICES:
            if k in t:
                p["device"] = v
                break
        for r in _ROOMS:
            if r in t and not (r == "garage" and p.get("device") == "garage door"):
                p["room"] = r
                break
        if t.startswith(("is ", "are ", "check ")):
            p["action"] = "query"
        elif sw := _SWITCH.search(t):
            p["action"] = sw.group(1)
        else:
            # No action word at all (e.g. only a prepositional "on") -> leave it missing; the
            # skill asks rather than guessing.
            hits = [(m.start(), action) for action, pat in _ACTIONS if (m := re.search(pat, t))]
            if hits:
                p["action"] = min(hits)[1]
        m = re.search(r"\bto (\d+)\b", t)
        if m:
            p["value"] = int(m.group(1))
    elif skill == "timer":
        intent = timer_intent(text)
        if intent != "set":
            p["action"] = intent
        else:
            d = _duration(t)
            if d is not None:
                p["duration_s"] = d
            m = re.search(r"\bremind me\b.*?\bto (.+)$", t)
            if m:
                p["label"] = m.group(1).strip()
    elif skill == "recipe":
        if re.search(r"\b(last|previous)\b", t):
            p["step"] = "previous"
        elif re.search(r"\b(again|repeat)\b", t):
            p["step"] = "repeat"
        elif "ingredients" in t:
            p["step"] = "ingredients"
        else:
            p["step"] = "next"
    elif skill == "fact_lookup":
        if re.search(r"weather|rain", t):
            p["type"] = "weather"
            for w in ("today", "tomorrow"):
                if w in t:
                    p["when"] = w
        elif re.search(r"\bhow many \w+ in\b", t):
            p["type"] = "conversion"
        elif re.search(r"what time is it", t):
            p["type"] = "time"
        else:
            p["type"] = "fact"
    elif skill == "calendar":
        p["action"] = "add" if re.search(r"\b(add|put)\b", t) else "query"
        for w in _WHEN:
            if re.search(rf"\b{w}\b", t):
                p["when"] = w
                break
        m = re.search(r"\b(?:add|put) (?:a |an |the )?(.+?)(?: on| at| this|$)", t)
        m = m or re.search(r"\btime is my (.+?)(?: this| tomorrow| today|$)", t)
        if m:
            p["title"] = m.group(1).strip()
    elif skill == "send_message":
        m = re.search(r"\b(?:text|tell|send)\s+(?:a (?:message|text) to )?(?:my |the )?([a-z]+)", t)
        if m:
            p["recipient"] = m.group(1)
            rest = text.strip().rstrip("?.!")[m.end():].lstrip(" ,:;-").strip()
            rest = re.sub(r"^a (?:text|message)\b\s*", "", rest, flags=re.IGNORECASE)
            c = re.match(r"(?:saying|that|to)\s+(\S.*)", rest, flags=re.IGNORECASE | re.DOTALL)
            body = c.group(1) if c else rest
            if body:
                p["body"] = body
    return p


# ---------------------------------------------------------------- small numpy softmax head

class SoftmaxHead:
    """Multinomial logistic regression (numpy, L2) over feature vectors; classes = SKILLS+none."""

    def __init__(self, l2: float = 0.3, lr: float = 0.5, epochs: int = 3000) -> None:
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.classes = SKILLS + ["none"]

    def fit(self, x: np.ndarray, labels: Sequence[str | None]) -> SoftmaxHead:
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        z = (x - self.mu) / self.sd
        y = np.zeros((len(labels), len(self.classes)))
        for i, lab in enumerate(labels):
            y[i, self.classes.index(lab or "none")] = 1
        self.w = np.zeros((z.shape[1], len(self.classes)))
        self.b = np.zeros(len(self.classes))
        for _ in range(self.epochs):
            p = self._softmax(z @ self.w + self.b)
            g = p - y
            self.w -= self.lr * (z.T @ g / len(z) + self.l2 * self.w / len(z))
            self.b -= self.lr * g.mean(0)
        return self

    @staticmethod
    def _softmax(a: np.ndarray) -> np.ndarray:
        a = a - a.max(-1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(-1, keepdims=True)

    def predict(self, x: np.ndarray) -> dict[str, float]:
        p = self._softmax(((x - self.mu) / self.sd) @ self.w + self.b)
        return {c: float(v) for c, v in zip(self.classes, p, strict=True) if c != "none"}


def _logit(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def underspecified_hint(answers: dict[str, float] | None, threshold: float = 0.7) -> bool:
    """Backend says the request is underspecified: a fall-through becomes a clarify.

    Applies in head mode too. A softmax head can never flag ambiguity through ``decide``: when the
    top class reaches 0.7 the runner-up is at most 0.3, so the gap is always > 0.15.
    """
    v = (answers or {}).get("underspecified")
    return v is not None and math.isfinite(v) and v >= threshold


def _post(url: str, body: dict[str, Any], headers: dict[str, str] | None = None,
          timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"POST {url} failed: {last}")


OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


# ---------------------------------------------------------------- backend: embed

class EmbedRouter:
    """Sentence-embedding similarity to dev-split example phrases + softmax head."""

    def __init__(self, model: str = "nomic-embed-text") -> None:
        self.model = model
        self.name = f"embed:{model}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        d = _post(f"{OLLAMA}/api/embed", {"model": self.model, "input": texts})
        v = np.array(d["embeddings"], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def _feats(self, v: np.ndarray) -> np.ndarray:
        sims = v @ self.ex.T
        cols = [sims[:, self.ex_lab == c].max(1) for c in SKILLS + ["none"]]
        return np.stack(cols, 1)

    def fit(self, texts: list[str], labels: list[str | None]) -> None:
        self.ex = self._embed(texts)
        self.ex_lab = np.array([lab or "none" for lab in labels])
        # Leave-one-out similarities so the head does not learn "self-similarity = 1".
        sims = self.ex @ self.ex.T
        np.fill_diagonal(sims, -1.0)
        x = np.stack([sims[:, self.ex_lab == c].max(1) for c in SKILLS + ["none"]], 1)
        self.head = SoftmaxHead().fit(x, labels)

    def route(self, text: str) -> RouteResult:
        t0 = time.perf_counter()
        scores = self.head.predict(self._feats(self._embed([text]))[0])
        skill, amb = decide(scores)
        return RouteResult(skill, scores, extract_params(skill, text), amb,
                           (time.perf_counter() - t0) * 1000)


# ---------------------------------------------------------------- backend: small_llm

_PARAM_HINTS = (
    "ha_device: action(on|off|set|dim|up|down|lock|unlock|open|close|color|query), device(light|"
    "thermostat|fan|lock|blinds|garage door), room, value; timer: duration_s(int seconds), label, "
    "action(query|list|cancel); recipe: step(next|previous|repeat|ingredients|ingredient), ingredient; "
    "fact_lookup: type(weather|time|date|conversion|spelling|definition|fact), when, word; "
    "calendar: action(query|add|delete), when, title; send_message: recipient, body."
)


class SmallLLMRouter:
    """Local small instruct model (Ollama, 127.0.0.1) with JSON-schema-constrained output."""

    def __init__(self, model: str = "llama3.2:3b", think: bool | None = None) -> None:
        self.model = model
        self.think = think
        self.name = f"small_llm:{model}" + ("" if think is None else f":think={str(think).lower()}")
        self.schema = {
            "type": "object",
            "properties": {
                **{s: {"type": "boolean"} for s in SKILLS},
                "open_ended": {"type": "boolean"},
                "underspecified": {"type": "boolean"},
                "skill": {"type": "string", "enum": SKILLS + ["none"]},
                "params": {"type": "object"},
            },
            "required": SKILLS + ["open_ended", "underspecified", "skill", "params"],
        }

    def _complete(self, messages: list[dict[str, str]]) -> str:
        body: dict[str, Any] = {
            "model": self.model, "stream": False, "format": self.schema,
            "options": {"temperature": 0, "num_predict": 200}, "messages": messages,
        }
        if self.think is not None:  # thinking models (qwen3.5, gemma4) need think=false for a router
            body["think"] = self.think
        try:
            return _post(f"{OLLAMA}/api/chat", body)["message"]["content"]
        except KeyError as e:
            raise RuntimeError(f"{self.name}: no message content: {e}") from e

    def route(self, text: str) -> RouteResult:
        sys_prompt = (
            "You route utterances for a household voice assistant. For each skill answer true "
            "only if the utterance is clearly a request for that skill: "
            + "; ".join(f"{s}: {q}" for s, q in SKILL_QUESTIONS.items())
            + ". open_ended: " + EXTRA_QUESTIONS["open_ended"]
            + " underspecified: " + EXTRA_QUESTIONS["underspecified"]
            + " Set skill to the single matching skill, or none if open-ended, unclear or "
            "matching several. Fill params for that skill using these keys: " + _PARAM_HINTS
            + " Reply with JSON only."
        )
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}]
        t0 = time.perf_counter()
        content = self._complete(messages)
        ms = (time.perf_counter() - t0) * 1000
        try:
            out = json.loads(content)
        except (TypeError, json.JSONDecodeError) as e:
            raise RuntimeError(f"{self.name}: unparseable output for {text!r}: {e}") from e
        scores = {s: 1.0 if out.get(s) else 0.0 for s in SKILLS}
        if out.get("open_ended") or out.get("underspecified"):
            scores = {s: v * 0.5 for s, v in scores.items()}
        skill, amb = decide(scores)
        # Same rule as JevRouter raw: a fall-through flagged underspecified counts as ambiguous.
        hint = bool(out.get("underspecified"))
        if skill is None and hint:
            amb = True
        params = out.get("params") if isinstance(out.get("params"), dict) else {}
        return RouteResult(skill, scores, params if skill else {}, amb, ms,
                           extra={"llm_skill": out.get("skill"), "amb_hint": hint})


class OpenAISmallLLMRouter(SmallLLMRouter):
    """Same prompt and schema as SmallLLMRouter, over an OpenAI-compatible server (llama-server).

    Base URL from ROUTER_OPENAI_BASE (e.g. an SSH tunnel to a loopback llama-server). Reasoning is
    turned off in the request as well as on the server (Qwen4: reasoning_effort=off).
    """

    def __init__(self, model: str, base: str | None = None, api_key: str | None = None) -> None:
        super().__init__(model)
        self.base = (base or os.environ.get("ROUTER_OPENAI_BASE", "http://127.0.0.1:18190/v1")).rstrip("/")
        self.name = f"small_llm_oai:{model}"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def _complete(self, messages: list[dict[str, str]]) -> str:
        d = _post(f"{self.base}/chat/completions", {
            "model": self.model, "stream": False, "temperature": 0, "max_tokens": 200,
            "messages": messages,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "route", "schema": self.schema}},
            "reasoning_effort": "off",
            "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
        }, headers=self._headers)
        try:
            return d["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"{self.name}: no message content: {e}") from e


class OpenAIChoiceClient:
    """OpenAI-compatible multiple-choice client matching ``SkillRouter``'s ``choose`` interface."""

    binary_noul = True  # systemone answers booleans mapped to 0.0/1.0, not real probabilities

    def __init__(self, url: str, model: str, api_key: str | None = None, *, timeout: float = 2.0,
                 headers: Mapping[str, str] | None = None, body: Mapping[str, Any] | None = None) -> None:
        base = url.strip().rstrip("/")
        base = base[:-3].rstrip("/") if base.endswith("/v1") else base
        if not base.startswith(("http://", "https://")):
            raise ValueError("decisions.local.url must be an http(s) URL")
        self.base, self.model, self.timeout = base, model, timeout
        self._headers = {"Content-Type": "application/json", **(dict(headers) if headers else {})}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._body = dict(body or {})

    def _post_json(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        req = urllib.request.Request(f"{self.base}/v1/chat/completions", headers=self._headers, method="POST",
            data=json.dumps({k: v for k, v in {**body, **self._body}.items() if v is not None}).encode("utf-8"))
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.load(resp)
        except http.client.HTTPException as exc:
            raise OSError(f"choice HTTP error: {type(exc).__name__}") from exc
        content = str(raw["choices"][0]["message"]["content"] or "").strip()
        if content.startswith("```"):
            content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("expected JSON object from local decision endpoint")
        return parsed, (time.perf_counter() - t0) * 1000

    def _ask_schema(
        self, system: str, state: str, name: str, props: dict[str, Any], *, max_tokens: int = 100
    ) -> tuple[dict[str, Any], float]:
        return self._post_json({
            "model": self.model, "stream": False, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": state}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": {
                "type": "object", "properties": props, "required": list(props)}}},
            "reasoning_effort": "off", "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
        })

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model
        opts = "\n".join(f"- {k}: {v}" for k, v in options.items())
        parsed, ms = self._ask_schema(f'{instructions}\nOptions:\n{opts}\nReply with JSON only: {{"choice": "<option>"}}',
                                      state, "choice", {"choice": {"type": "string", "enum": list(options)}})
        picked = parsed.get("choice")
        if not isinstance(picked, str) or picked not in options:
            raise ValueError(f"invalid choice {picked!r}")
        return {k: (1.0 if k == picked else 0.0) for k in options}, None, ms

    def choose_many(
        self,
        model: str,
        state: str,
        questions: Mapping[str, tuple[str, Mapping[str, str]]],
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        """Answer multiple choice questions in one OpenAI-compatible JSON-schema call."""
        del model
        blocks = [
            f"Question {k}: {inst}\n" + "\n".join(f"  - {o}: {desc}" for o, desc in opts.items())
            for k, (inst, opts) in questions.items()
        ]
        system = "Answer every question as JSON mapping each question key to one of its option keys.\n" + "\n".join(blocks)
        props = {k: {"type": "string", "enum": list(opts)} for k, (_, opts) in questions.items()}
        parsed, ms = self._ask_schema(system, state, "choices", props, max_tokens=max(100, 24 * len(questions)))
        out: dict[str, dict[str, float]] = {}
        for k, (_, opts) in questions.items():
            picked = parsed.get(k)
            if not isinstance(picked, str) or picked not in opts:
                raise ValueError(f"invalid choice for {k!r}: {picked!r}")
            out[k] = {o: (1.0 if o == picked else 0.0) for o in opts}
        return out, None, ms

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        """OpenAI-compatible yes/no ``noul`` adapter matching ``OpenCodeGo.systemone``."""
        del model
        qs = "\n".join(f"- {k}: {v}" for k, v in questions.items())
        parsed, ms = self._ask_schema(f"Answer each yes/no question as JSON booleans.\n{qs}", state, "noul",
                                      {k: {"type": "boolean"} for k in questions})
        if bad := [k for k in questions if not isinstance(parsed.get(k), bool)]:
            raise ValueError(f"invalid noul answer for {bad[0]!r}: {parsed.get(bad[0])!r}")
        return {k: (1.0 if parsed[k] else 0.0) for k in questions}, None, ms


# ---------------------------------------------------------------- backend: jev_api

OR_URL = "https://openrouter.ai/api/alpha/decisions"


class SpendCapExceeded(RuntimeError):
    pass


class MissingKey(RuntimeError):
    pass


class JevRouter:
    """Hosted Jev (typesafe/jev-1.14) via OpenRouter decisions: one request, 8 noul questions.

    mode="raw": scores = per-skill noul probabilities, down-weighted by open_ended/underspecified.
    mode="head": logit(noul) features -> softmax head trained on the dev split.
    """

    def __init__(self, mode: str = "raw", model: str = "typesafe/jev-1.14",
                 cap_usd: float = 1.0) -> None:
        self.mode, self.model, self.cap_usd = mode, model, cap_usd
        self.name = f"jev_api:{model}:{mode}"
        self.machine = {"host": "openrouter.ai hosted API", "chip": model, "ram_gb": 0.0,
                        "os": "hosted"}
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise MissingKey("OPENROUTER_API_KEY not set in environment")
        self.key = key
        self.spent = 0.0  # real (uncached) spend by this instance

    # Shared across instances so jev_raw and jev_head (same model, same questions) pay once per
    # utterance. Value: (answers, latency_ms, usd) of the original call.
    cache: ClassVar[dict[tuple[str, str], tuple[dict[str, float], float, float]]] = {}

    def answers(self, text: str) -> tuple[dict[str, float], float, float]:
        hit = JevRouter.cache.get((self.model, text))
        if hit is not None:
            return hit
        if self.spent >= self.cap_usd:
            raise SpendCapExceeded(f"spent ${self.spent:.4f} >= cap ${self.cap_usd}")
        qs = {**SKILL_QUESTIONS, **EXTRA_QUESTIONS}
        body = {
            "model": self.model,
            "state": f'Utterance spoken to a household voice assistant: "{text}"',
            "questions": {k: {"type": "noul", "instructions": v} for k, v in qs.items()},
        }
        t0 = time.perf_counter()
        d = _post(OR_URL, body, {"Authorization": f"Bearer {self.key}"})
        ms = (time.perf_counter() - t0) * 1000
        usd = float(d.get("usage", {}).get("cost", 0.0))
        self.spent += usd
        ans = {}
        for k in qs:
            a = d.get("answers", {}).get(k, {})
            if a.get("type") != "noul":
                raise RuntimeError(f"jev: missing noul answer {k}: {str(a)[:100]}")
            ans[k] = float(a["noul"])
        JevRouter.cache[(self.model, text)] = (ans, ms, usd)
        return ans, ms, usd

    def _vec(self, ans: dict[str, float]) -> np.ndarray:
        return np.array([_logit(ans[k]) for k in [*SKILL_QUESTIONS, *EXTRA_QUESTIONS]])

    def fit(self, texts: list[str], labels: list[str | None]) -> None:
        x = []
        for t in texts:
            ans, _, _ = self.answers(t)
            x.append(self._vec(ans))
        self.head = SoftmaxHead().fit(np.stack(x), labels)

    def route(self, text: str) -> RouteResult:
        ans, ms, usd = self.answers(text)
        t0 = time.perf_counter()
        if self.mode == "head":
            scores = self.head.predict(self._vec(ans))
        else:
            damp = 1.0 - max(ans["open_ended"], ans["underspecified"])
            scores = {s: ans[s] * (0.5 + 0.5 * damp) for s in SKILLS}
        skill, amb = decide(scores)
        hint = underspecified_hint(ans)
        if skill is None and hint:
            amb = True
        ms += (time.perf_counter() - t0) * 1000
        return RouteResult(skill, scores, extract_params(skill, text), amb, ms, usd,
                           extra={"answers": ans, "amb_hint": hint})
