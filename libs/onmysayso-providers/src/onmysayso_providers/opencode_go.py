"""Provider-generic OpenCode Go client: decisions (``/systemone``) and chat in the per-model API mode.

OpenCode Go is a flat-rate subscription relay. Verified 2026-12-06:

* Base URL ``https://opencode.ai/zen/go/v1`` (NOT ``/inference/go/*``, which 401s).
* Key from ``OPENCODE_GO_API_KEY`` or ``OPENCODE_API_KEY`` (never logged).
* ``GET /models`` lists chat models plus the decisions models jev-1.14, gemini-decision-1 and
  gpt-6-luna-decision. All three answer ``POST /systemone`` with the OpenRouter decisions body
  ``{model, state, questions: {k: {type: "noul", instructions}}}``. ``/v1/decisions`` 404s.
* Cloudflare rejects urllib's default User-Agent (HTTP 403 "error code: 1010"), so one is set.
* Chat endpoints 400 ``MissingSessionID`` without an ``x-opencode-session`` header (an opaque,
  per-conversation affinity key; Hermes agent/opencode_affinity.py). One id per client instance.

BILLING GUARD: the same key also works on the Zen base ``https://opencode.ai/zen/v1``. That base
does not error; it silently bills the metered Zen balance (``usage.opencode.billing_source ==
"balance"``). Only ``/zen/go/v1`` bills the subscription (``billing_source == "go"``, cost 0).
Every response is checked by ``check_billing`` and anything other than ``"go"`` raises
``BillingSourceError``, which callers must treat as fatal (stop the run, do not retry).

Chat API mode per model follows the routing of the open-source Hermes agent (hermes_cli/models.py
``_OPENCODE_API_MODE_PREFIXES``, adapted; the list is taken over, see THIRD_PARTY.md): ``gpt-``/``grok-``/
``muse-spark`` -> OpenAI Responses (``/responses``); ``minimax-``/``qwen`` -> Anthropic Messages
(``/messages``); everything else -> OpenAI chat completions (``/chat/completions``).
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

GO_BASE = "https://opencode.ai/zen/go/v1"
USER_AGENT = "onmysayso/0.1 (+opencode-go)"
RETRY_HTTP = (429, 500, 502, 503, 504)
# Transient transport failures worth a retry; the last Gemini run died on an unretried reset.
RETRY_EXC = (ConnectionResetError, ConnectionAbortedError, http.client.RemoteDisconnected,
             http.client.IncompleteRead, urllib.error.URLError, TimeoutError)

_MODE_PREFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("gpt-", "grok-", "muse-spark"), "responses"),
    (("minimax-", "qwen"), "anthropic_messages"),
)


class OpenCodeGoError(RuntimeError):
    pass


class BillingSourceError(OpenCodeGoError):
    """A response was billed to something other than the Go subscription. Fatal: stop the run."""


class MissingKey(OpenCodeGoError):
    pass


def api_mode(model: str) -> str:
    m = model.lower()
    for prefixes, mode in _MODE_PREFIXES:
        if m.startswith(prefixes):
            return mode
    return "chat_completions"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # metered cost actually charged
    list_cost_usd: float = 0.0  # what the call would cost at list price (unmetered on Go)
    billing_source: str | None = None
    allowance: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def parse_usage(d: dict[str, Any]) -> Usage:
    u = d.get("usage") or {}
    oc = u.get("opencode") or {}
    tin = u.get("input_tokens", u.get("prompt_tokens", 0)) or 0
    tout = u.get("output_tokens", u.get("completion_tokens", 0)) or 0
    return Usage(int(tin), int(tout), float(u.get("cost", 0) or 0),
                 float(oc.get("list_cost", 0) or 0), oc.get("billing_source"),
                 oc.get("allowance"), u)


def check_billing(usage: Usage, *, allow_missing: bool = False) -> None:
    """Raise unless the call was billed to the Go subscription with zero metered cost."""
    if usage.billing_source is None and allow_missing:
        return
    if usage.billing_source != "go":
        raise BillingSourceError(
            f"billing_source={usage.billing_source!r} (expected 'go'); wrong base URL bills the "
            f"metered Zen balance. Stopping.")
    if usage.cost_usd != 0:
        raise BillingSourceError(f"unexpected metered cost {usage.cost_usd} on Go subscription")


def parse_noul_answers(d: dict[str, Any], questions: list[str]) -> dict[str, float]:
    ans = d.get("answers") or {}
    out = {}
    for k in questions:
        a = ans.get(k) or {}
        if a.get("type") != "noul" or "noul" not in a:
            raise OpenCodeGoError(f"systemone: missing noul answer {k}: {str(a)[:100]}")
        out[k] = float(a["noul"])
    return out


def build_systemone(model: str, state: str, questions: dict[str, str]) -> dict[str, Any]:
    return {"model": model, "state": state,
            "questions": {k: {"type": "noul", "instructions": v} for k, v in questions.items()}}


def build_choice(model: str, state: str, instructions: str,
                 options: dict[str, str]) -> dict[str, Any]:
    """One multiple-choice question (``type: "choice"``; ``criteria`` maps option -> description).

    Verified 2026-12-16 on gemini-decision-2: ``multiple_choice``, ``rubric`` and ``categorical``
    are rejected as unknown question types.
    """
    return build_choose_many(model, state, {"choice": (instructions, options)})


def build_choose_many(
    model: str,
    state: str,
    questions: Mapping[str, tuple[str, Mapping[str, str]]],
) -> dict[str, Any]:
    """Multiple choice questions packed into one ``/systemone`` request."""
    return {
        "model": model,
        "state": state,
        "questions": {
            k: {"type": "choice", "instructions": inst, "criteria": dict(opts)}
            for k, (inst, opts) in questions.items()
        },
    }


def parse_choice_answer(d: dict[str, Any], options: list[str]) -> dict[str, float]:
    """Per-option probabilities of the ``choice`` answer; every option must be present."""
    return parse_choose_many_answers(d, {"choice": ("", {o: "" for o in options})})["choice"]


def parse_choose_many_answers(
    d: dict[str, Any],
    questions: Mapping[str, tuple[str, Mapping[str, str]]],
) -> dict[str, dict[str, float]]:
    """Per-option probabilities for each choice question; every question and option must be present."""
    ans = d.get("answers") or {}
    out: dict[str, dict[str, float]] = {}
    for k, (_, opts) in questions.items():
        a = ans.get(k) or {}
        probs = a.get("probabilities")
        if a.get("type") != "choice" or not isinstance(probs, dict):
            raise OpenCodeGoError(f"systemone: missing choice answer {k}: {str(a)[:100]}")
        missing = [o for o in opts if o not in probs]
        if missing:
            raise OpenCodeGoError(f"systemone: choice answer {k} lacks options {missing}")
        out[k] = {o: float(probs[o]) for o in opts}
    return out


def build_chat(model: str, system: str, user: str, *, max_tokens: int = 600,
               json_schema: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """(path, body) for one system+user turn in the model's API mode."""
    mode = api_mode(model)
    if mode == "responses":
        body: dict[str, Any] = {"model": model, "instructions": system, "input": user,
                                "max_output_tokens": max_tokens, "store": False}
        if json_schema is not None:
            body["text"] = {"format": {"type": "json_schema", "name": "out", "strict": True,
                                       "schema": json_schema}}
        return "/responses", body
    if mode == "anthropic_messages":
        sys_txt = system
        if json_schema is not None:
            sys_txt += "\nReply with a single JSON object matching this schema:\n" + json.dumps(
                json_schema)
        return "/messages", {"model": model, "max_tokens": max_tokens, "system": sys_txt,
                             "messages": [{"role": "user", "content": user}]}
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if json_schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "out", "strict": True, "schema": json_schema}}
    return "/chat/completions", body


def parse_chat_text(mode: str, d: dict[str, Any]) -> str:
    if mode == "responses":
        if isinstance(d.get("output_text"), str):
            return d["output_text"]
        return "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []) if c.get("type") == "output_text")
    if mode == "anthropic_messages":
        return "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
    return d["choices"][0]["message"]["content"] or ""


def _key_from_env() -> str:
    k = os.environ.get("OPENCODE_GO_API_KEY") or os.environ.get("OPENCODE_API_KEY")
    if not k:
        raise MissingKey("OPENCODE_GO_API_KEY / OPENCODE_API_KEY not set in environment")
    return k


class OpenCodeGo:
    def __init__(self, key: str | None = None, base: str = GO_BASE, timeout: float = 30.0,
                 retries: int = 3, session_id: str | None = None) -> None:
        self.key = key or _key_from_env()
        self.base, self.timeout, self.retries = base.rstrip("/"), timeout, retries
        self.list_cost_usd = 0.0
        self.metered_usd = 0.0
        self.calls = 0
        self.session_id = session_id or f"onmysayso-{uuid.uuid4().hex}"

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None,
                 ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.key}", "User-Agent": USER_AGENT,
                   "Content-Type": "application/json", "x-opencode-session": self.session_id}
        if path == "/messages":
            # Anthropic-shaped endpoint authenticates with x-api-key, not the bearer token.
            headers["anthropic-version"] = "2023-06-01"
            headers["x-api-key"] = self.key
        data = json.dumps(body).encode() if body is not None else None
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base + path, data=data, headers=headers,
                                         method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:300]
                last = OpenCodeGoError(f"{method} {path} HTTP {e.code}: {msg}")
                if e.code not in RETRY_HTTP:
                    break
            except RETRY_EXC as e:
                last = e
            time.sleep(1.0 * (attempt + 1))
        raise OpenCodeGoError(f"{method} {path} failed after retries: {last}") from last

    def _account(self, d: dict[str, Any]) -> Usage:
        u = parse_usage(d)
        self.calls += 1
        self.metered_usd += u.cost_usd
        self.list_cost_usd += u.list_cost_usd
        check_billing(u)
        return u

    def models(self) -> list[str]:
        return [m["id"] for m in self._request("GET", "/models").get("data", [])]

    def systemone(self, model: str, state: str, questions: dict[str, str],
                  ) -> tuple[dict[str, float], Usage, float]:
        """(noul probabilities, usage, latency_ms) for one decisions call."""
        t0 = time.perf_counter()
        d = self._request("POST", "/systemone", build_systemone(model, state, questions))
        ms = (time.perf_counter() - t0) * 1000
        u = self._account(d)
        return parse_noul_answers(d, list(questions)), u, ms

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str],
               ) -> tuple[dict[str, float], Usage, float]:
        """(per-option probabilities, usage, latency_ms) for one multiple-choice question."""
        t0 = time.perf_counter()
        d = self._request("POST", "/systemone", build_choice(model, state, instructions, options))
        ms = (time.perf_counter() - t0) * 1000
        u = self._account(d)
        return parse_choice_answer(d, list(options)), u, ms

    def choose_many(
        self,
        model: str,
        state: str,
        questions: Mapping[str, tuple[str, Mapping[str, str]]],
    ) -> tuple[dict[str, dict[str, float]], Usage, float]:
        """(per-question option probabilities, usage, latency_ms) in one ``/systemone`` call."""
        t0 = time.perf_counter()
        d = self._request("POST", "/systemone", build_choose_many(model, state, questions))
        ms = (time.perf_counter() - t0) * 1000
        u = self._account(d)
        return parse_choose_many_answers(d, questions), u, ms

    def chat(self, model: str, system: str, user: str, *, max_tokens: int = 600,
             json_schema: dict[str, Any] | None = None) -> tuple[str, Usage, float]:
        path, body = build_chat(model, system, user, max_tokens=max_tokens,
                                json_schema=json_schema)
        t0 = time.perf_counter()
        d = self._request("POST", path, body)
        ms = (time.perf_counter() - t0) * 1000
        u = self._account(d)
        return parse_chat_text(api_mode(model), d), u, ms
