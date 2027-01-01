"""End-to-end hardware benchmark test driving the real ``core-py`` ``HouseholdBrain`` with dry-run fakes.

No network or loopback sockets: uses an in-process fake local LLM client and fake local decision client.
Lives in ``tests/`` because ``libs/onmysayso-bench/tests/`` must pass without ``core-py/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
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
        {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
        {"id": "alarm_remove_sunday", "text": "Remove all alarms of sunday.", "expected": "skill", "expected_skill": "alarms", "expected_tools": ["alarms"]},
        {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
    ]

    raw = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            decision_url="http://127.0.0.1:18090/v1",
            decision_model="fake-dec",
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
    assert raw["decision_model"] == "fake-dec"
    assert raw["decision_calls"] >= 1
    assert raw["decision_failures"] == 0
    assert raw["blocked_egress_attempts"] == 0
    assert re.fullmatch(r"[0-9a-f]{16}", raw["sources_hash"])
    assert dec.calls >= 1
    assert llm.calls >= 1
    by_id = {c["id"]: c for c in raw["cases"]}
    # Timer handled by skill without chat model.
    assert by_id["timer_set"]["via"] == "decision"
    assert by_id["timer_set"]["needed_chat_model"] is False
    assert by_id["timer_set"]["skill_handled_ok"] is True
    assert by_id["timer_set"]["no_chat_model_ok"] is True
    assert by_id["timer_set"]["wrong_pick"] is False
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
    assert st["extra"]["decision_model"] == "fake-dec"
    assert st["quality"]["decision_calls"] >= 1
    assert st["quality"]["decision_failures"] == 0
    assert st["quality"]["blocked_egress_attempts"] == 0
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
    assert "## End-to-end decision accounting" in md


def test_real_core_e2e_refuses_non_local_urls() -> None:
    with pytest.raises(ValueError, match="house/loopback"):
        asyncio.run(
            e2e.run_e2e(
                chat_url="https://api.example.com/v1",
                chat_model="remote-model",
                check_network=True,
            )
        )


def test_e2e_egress_guard_blocks_external_dns_sockets_and_stubs_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    from onmysayso_memory.memory import LogMemory, MemoryPolicy
    from onmysayso_tools import tools as core_tools

    # 1. Env sanitizer strips ONMYSAYSO_* and every provider/secret key while keeping harmless vars.
    monkeypatch.setenv("ONMYSAYSO_QUESTIONS_REVIEW_DIR", "/tmp/should-not-leak")
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-test-opencode")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-test-opencode-go")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("BRAVE_API_KEY", "sk-test-brave")
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "ha-test-tok")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test-mistral")
    monkeypatch.setenv("CUSTOM_VENDOR_API_KEY", "sk-test-custom")
    monkeypatch.setenv("LOCAL_BENCH_KEY", "local-only-ok")
    cleaned = e2e.clean_child_env(os.environ, keep_keys=("LOCAL_BENCH_KEY", "OPENCODE_API_KEY"))
    for forbidden in (
        "ONMYSAYSO_QUESTIONS_REVIEW_DIR", "OPENCODE_API_KEY", "OPENCODE_GO_API_KEY",
        "OPENAI_API_KEY", "BRAVE_API_KEY", "HOME_ASSISTANT_TOKEN", "MISTRAL_API_KEY",
        "CUSTOM_VENDOR_API_KEY",
    ):
        assert forbidden not in cleaned
    assert cleaned["LOCAL_BENCH_KEY"] == "local-only-ok"

    # 2. Egress guard blocks DNS, connect, connect_ex, sendto, wrong port on allowed host, and Open-Meteo.
    with e2e._EgressGuard([("192.0.2.10", 18090)]) as guard:
        with pytest.raises(PermissionError, match="egress_blocked"):
            socket.getaddrinfo("api.example.com", 443)
        with pytest.raises(PermissionError, match="egress_blocked"):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect(("93.184.216.34", 443))
            finally:
                s.close()
        with pytest.raises(PermissionError, match="egress_blocked"):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect_ex(("192.0.2.10", 443))  # right host, wrong port
            finally:
                s.close()
        with pytest.raises(PermissionError, match="egress_blocked"):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.sendto(b"hi", ("192.0.2.50", 18090))  # wrong LAN host
            finally:
                s.close()
        assert guard._is_addr_allowed(socket.AF_INET, ("127.0.0.1", 18090)) is True
        assert guard._is_addr_allowed(socket.AF_INET, ("192.0.2.10", 18090)) is True
        assert guard._is_addr_allowed(socket.AF_INET, ("192.0.2.10", 8080)) is False
        assert guard._is_addr_allowed(socket.AF_INET, ("0.0.0.0", 18090)) is False

        # Stubbed web_search & fetch_url return offline stubs without hitting blocked_count.
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            log_mem = LogMemory(Path(td) / "mem.sqlite")
            mem = MemoryPolicy(log_mem)
            ctx = core_tools.ToolContext(assistant=None, memory=mem, user="Adult", session="s")
            ws_out = core_tools.dispatch("web_search", {"query": "test"}, ctx)
            fu_out = core_tools.dispatch("fetch_url", {"url": "https://example.com"}, ctx)
            log_mem.db.close()
        assert "stub" in ws_out
        assert "stub" in fu_out
        assert guard.stub_calls["web_search"] == 1
        assert guard.stub_calls["fetch_url"] == 1
        assert guard.blocked_count == 4

        # Open-Meteo is explicitly blocked even if called directly.
        with pytest.raises(PermissionError, match="weather_open_meteo"):
            core_tools.fetch_open_meteo(None, timeout=1.0)  # type: ignore[arg-type]
        assert guard.blocked_count == 5

    # 3. Any egress attempt inside run_e2e is counted and causes hardware stage status == "failed".
    class _EgressAttemptLLM:
        name = "local:leaky"

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any):
            try:
                socket.getaddrinfo("api.example.com", 443)
            except PermissionError:
                yield "text", "blocked"
                return
            yield "text", "escaped"

    raw_blocked = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="leaky",
            cases=[{"id": "chat_leak", "text": "Why is the sky blue?", "expected": "chat", "expected_skill": None}],
            chat_client=_EgressAttemptLLM(),
        )
    )
    assert raw_blocked["blocked_egress_attempts"] >= 1
    st_blocked = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="leaky",
        e2e_runner=lambda **_k: raw_blocked,
    )
    assert st_blocked["status"] == "failed"
    assert st_blocked["reason"] == "egress_blocked"


def test_e2e_decision_failures_make_stage_partial_or_failed_and_name_in_fingerprint() -> None:
    class _AlwaysFailDec:
        def choose(self, _m: str, _s: str, _i: str, _o: dict[str, str]):
            raise OSError("decision down")

    class _PartialFailDec:
        def __init__(self) -> None:
            self.n = 0

        def choose(self, _m: str, _s: str, _i: str, options: dict[str, str]):
            self.n += 1
            if self.n == 1:
                raise TimeoutError("transient error")
            scores = {k: 0.01 for k in options}
            scores["none"] = 0.95
            return scores, 0.0

    subset = [
        {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
        {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
    ]

    raw_fail = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            decision_url="http://127.0.0.1:18090/v1",
            decision_model="dec-alpha",
            cases=subset,
            chat_client=_FakeLocalLLM(),
            local_decision_client=_AlwaysFailDec(),
        )
    )
    assert raw_fail["decision_calls"] >= 1
    assert raw_fail["decision_failures"] == raw_fail["decision_calls"]
    st_fail = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="fake-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="dec-alpha",
        e2e_runner=lambda **_k: raw_fail,
    )
    assert st_fail["status"] == "failed"
    assert st_fail["reason"] == "decision_all_failed"

    raw_part = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            decision_url="http://127.0.0.1:18090/v1",
            decision_model="dec-alpha",
            cases=subset,
            chat_client=_FakeLocalLLM(),
            local_decision_client=_PartialFailDec(),
        )
    )
    assert raw_part["decision_failures"] == 1
    assert raw_part["decision_calls"] >= 2
    st_part = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="fake-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="dec-alpha",
        e2e_runner=lambda **_k: raw_part,
    )
    assert st_part["status"] == "partial"
    assert st_part["reason"] == "decision_partial"

    # Changing decision_model changes the fingerprint.
    raw_beta = {**raw_part, "decision_model": "dec-beta"}
    st_beta = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="fake-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="dec-beta",
        e2e_runner=lambda **_k: raw_beta,
    )
    assert st_beta["extra"]["decision_model"] == "dec-beta"
    assert st_beta["fingerprint"] != st_part["fingerprint"]


def test_e2e_wrong_picks_do_not_count_as_skill_handled_or_no_chat() -> None:
    class _WrongPickDec:
        def choose(self, _m: str, state_json: str, _i: str, options: dict[str, str]):
            text = str(json.loads(state_json).get("utterance") or "").lower()
            scores = {k: 0.01 for k in options}
            if "kitchen light" in text and "lights" in options:
                scores["lights"] = 0.95  # executes lights, but case expected timer_set!
            elif "weather today" in text and "weather_query" in options:
                scores["weather_query"] = 0.95  # executes weather_query, but case expected chat!
            else:
                scores["none"] = 0.95
            return scores, 0.0

    subset = [
        {"id": "wrong_skill_case", "text": "Turn on the kitchen light.", "expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
        {"id": "wrong_chat_case", "text": "What is the weather today?", "expected": "chat", "expected_skill": None},
    ]
    raw = asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            decision_url="http://127.0.0.1:18090/v1",
            decision_model="wrong-picker",
            cases=subset,
            chat_client=_FakeLocalLLM(),
            local_decision_client=_WrongPickDec(),
        )
    )
    assert raw["skill_handled_count"] == 0
    assert raw["no_chat_model_count"] == 0
    assert raw["wrong_pick_count"] == 2
    by_id = {c["id"]: c for c in raw["cases"]}
    assert by_id["wrong_skill_case"]["via"] == "decision"
    assert by_id["wrong_skill_case"]["skill"] == "lights"
    assert by_id["wrong_skill_case"]["wrong_pick"] is True
    assert by_id["wrong_skill_case"]["skill_handled_ok"] is False
    assert by_id["wrong_skill_case"]["no_chat_model_ok"] is False
    assert by_id["wrong_chat_case"]["via"] == "decision"
    assert by_id["wrong_chat_case"]["skill"] == "weather_query"
    assert by_id["wrong_chat_case"]["wrong_pick"] is True
    assert by_id["wrong_chat_case"]["no_chat_model_ok"] is False

    # Expected skill ran with missing expected tool -> must NOT count.
    res_ok, wrong, handled, no_chat = e2e._grade_case(
        {"expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
        via="decision",
        skill="timer_set",
        tools=[],
        outcome="complete",
        reply="I could not do that.",
    )
    assert (res_ok, wrong, handled, no_chat) == (False, False, False, False)

    st = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="fake-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="wrong-picker",
        e2e_runner=lambda **_k: raw,
    )
    rep = hardware.build_report({"end_to_end": st}, label="wrong-pick-test")
    hardware._validate_report(rep, 0)
    md = hardware.render_markdown(rep)
    assert "## End-to-end wrong picks" in md


def test_e2e_sources_hash_tracks_core_router_and_skill_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d_core = tmp_path / "household"
    d_router = tmp_path / "onmysayso_router"
    d_tools = tmp_path / "onmysayso_tools"
    for d in (d_core, d_router, d_tools):
        d.mkdir()
    (d_core / "brain.py").write_text("x = 1\n", encoding="utf-8")
    (d_router / "route.py").write_text("y = 1\n", encoding="utf-8")
    (d_tools / "tools.py").write_text("z = 1\n", encoding="utf-8")
    monkeypatch.setattr(e2e, "SOURCE_DIRS", (d_core, d_router, d_tools))

    h0 = e2e.sources_hash()
    (d_core / "brain.py").write_text("x = 2\n", encoding="utf-8")
    h1 = e2e.sources_hash()
    (d_router / "route.py").write_text("y = 2\n", encoding="utf-8")
    h2 = e2e.sources_hash()
    (d_tools / "tools.py").write_text("z = 2\n", encoding="utf-8")
    h3 = e2e.sources_hash()
    assert len({h0, h1, h2, h3}) == 4


def test_e2e_writes_incremental_case_results_and_case_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    progress = tmp_path / "cases.jsonl"
    subset = [
        {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
        {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
    ]
    asyncio.run(
        e2e.run_e2e(
            chat_url="http://127.0.0.1:18090/v1",
            chat_model="fake-chat",
            cases=subset,
            chat_client=_FakeLocalLLM(),
            local_decision_client=_FakeLocalDecisionClient(),
            cases_out=progress,
        )
    )
    lines = [json.loads(ln) for ln in progress.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3  # 1 _meta + 2 _case
    assert lines[0]["_meta"]["total_cases"] == 2
    assert [ln["_case"]["id"] for ln in lines[1:]] == ["timer_set", "chat_capital"]
    text = progress.read_text(encoding="utf-8")
    assert "What is the capital of Japan?" not in text
    assert "Tokyo" not in text

    assert e2e.main(["--case-count"]) == 0
    assert int(capsys.readouterr().out.strip()) == len(e2e.E2E_CASES)
