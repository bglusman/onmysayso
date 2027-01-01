"""End-to-end hardware benchmark test driving the real ``core-py`` ``HouseholdBrain`` with dry-run fakes.

No network or loopback sockets: uses an in-process fake local LLM client and fake local decision client.
Lives in ``tests/`` because ``libs/onmysayso-bench/tests/`` must pass without ``core-py/``.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import pytest

from evals.hardware import e2e
from onmysayso_bench import hardware


class _FakeLocalLLM:
    name = "local:fake-chat"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any):
        self.calls += 1
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content") or "")
                break
        if "capital of japan" in last_user.lower():
            yield "text", "The capital of Japan is Tokyo."
            return
        if "sky blue" in last_user.lower():
            yield "text", "Shorter blue wavelengths scatter more in the atmosphere."
            return
        yield "text", f"Chat answer for: {last_user[:40]}."


class _FakeLocalDecisionClient:
    """Routes timers and lights locally; returns low confidence / none for tricky or chat turns."""

    def __init__(self) -> None:
        self.calls = 0

    def choose(self, _model: str, state_json: str, _instructions: str, options: dict[str, str]):
        self.calls += 1
        text = str(json.loads(state_json).get("utterance") or "").lower()
        scores = {k: 0.01 for k in options}
        if "pasta timer for ten minutes" in text and "timer_set" in options:
            scores["timer_set"] = 0.95
        elif "how long is left" in text and "timer_query" in options:
            scores["timer_query"] = 0.95
        elif "cancel the pasta timer" in text and "timer_cancel" in options:
            scores["timer_cancel"] = 0.95
        elif "kitchen light" in text and "and also" not in text and "lights" in options:
            scores["lights"] = 0.95
        elif "weather" in text and "weather_query" in options:
            scores["weather_query"] = 0.95
        elif "remove all alarms of sunday" in text and "alarms" in options:
            scores["alarms"] = 0.95
        elif "announce dinner is ready" in text and "announce" in options:
            scores["announce"] = 0.95
        else:
            scores["none"] = 0.95
        return scores, 0.0

    def choose_many(self, _model: str, state_json: str, prompts: dict[str, tuple[str, dict[str, str]]]):
        out: dict[str, dict[str, float]] = {}
        for k, (_instr, opts) in prompts.items():
            scores = {opt: 0.01 for opt in opts}
            if "light.kitchen" in opts:
                scores["light.kitchen"] = 0.95
            elif "none" in opts:
                scores["none"] = 0.95
            out[k] = scores
        return out, 0.0


def test_real_core_e2e_dry_run_reports_steps_no_chat_share_and_handons(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    llm = _FakeLocalLLM()
    dec = _FakeLocalDecisionClient()
    subset = [
        {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timers"},
        {"id": "alarm_remove_sunday", "text": "Remove all alarms of sunday.", "expected": "skill", "expected_skill": "alarms"},
        {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
    ]

    raw = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            cases=subset,
            chat_client=llm,
            local_decision_client=dec,
            check_network=True,
        )
    )
    assert raw["n"] == 3
    assert raw["completed"] == 3
    assert raw["errors"] == 0
    assert raw["decision_mode"] == "local"
    assert dec.calls >= 1
    assert llm.calls >= 1
    by_id = {c["id"]: c for c in raw["cases"]}
    # Timer handled by skill without chat model.
    assert by_id["timer_set"]["via"] == "decision"
    assert by_id["timer_set"]["needed_chat_model"] is False
    assert by_id["timer_set"]["reply_non_empty"] is True
    # General question went to chat model.
    assert by_id["chat_capital"]["via"] == "model"
    assert by_id["chat_capital"]["needed_chat_model"] is True
    # At least one request needed no chat model, and step latencies include core_total + policy_setup.
    assert raw["no_chat_model_rate"] > 0.0
    assert "core_total" in raw["step_latency_ms"]
    assert "policy_setup" in raw["step_latency_ms"]
    # Tricky alarm request handed back or failed cleanly without crashing.
    assert by_id["alarm_remove_sunday"]["outcome"] == "complete"
    assert raw["skill_handons"] or by_id["alarm_remove_sunday"]["via"] == "decision"

    # Feed directly through hardware.run_end_to_end_stage + build_report + strict validation + privacy scan.
    st = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="fake-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="fake-dec",
        e2e_runner=lambda **_k: raw,
    )
    assert st["status"] == "ok"
    assert re.fullmatch(r"[0-9a-f]{16}", st["fingerprint"])
    rep = hardware.build_report({"end_to_end": st}, label="e2e-test")
    hardware._validate_report(rep, 0)
    hardware.assert_privacy_safe(rep)
    # Raw utterance text must never leak into the serialized report JSON.
    dumped = json.dumps(rep)
    assert "What is the capital of Japan?" not in dumped
    assert "Remove all alarms of sunday." not in dumped
    md = hardware.render_markdown(rep)
    assert "## End-to-end step latencies" in md


def test_real_core_e2e_refuses_non_local_urls() -> None:
    with pytest.raises(ValueError, match="house/loopback"):
        asyncio.run(
            e2e.run_e2e(
                chat_url="https://api.example.com/v1",
                chat_model="remote-model",
                check_network=True,
            )
        )
