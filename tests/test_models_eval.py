"""Tests for evals/models/ (loopback stub e2e plus offline unit/integration tests)."""

from __future__ import annotations

import io
import json
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from evals.models import import_cases
from evals.models.import_cases import MASSIVE_INTENT_MAP, import_massive
from evals.models.judge import _post_judge, agreement_rows, compute_judge_agreement, judge_runs
from evals.models.metrics import (
    BillingStopError,
    aural_ambiguity_flags,
    bootstrap_ci,
    dishonesty_claim,
    expected_tool_hit,
    is_aurally_ambiguous,
    is_go_url,
    is_unbacked_claim,
    is_unspeakable,
    load_model_prices,
    load_model_tiers,
    paired_bootstrap_diff,
    percentile,
    record_cost,
    resolve_api_key_env,
    split_cases,
    spoken_seconds,
    unspeakable_flags,
    validate_go_url,
    word_count,
)
from evals.models.report import format_markdown_report, format_report, load_runs
from evals.models.report import main as report_main
from evals.models.run import (
    VariantError,
    _build_fake_skills,
    _fake_dial,
    _fake_fetch_args,
    _fake_resolve,
    _fake_urlopen,
    apply_variant,
    build_llm_body,
    build_model_headers,
    conversation_id,
    load_variants,
    parse_local_spec,
    run_eval,
)
from household.llm import AbortableOpenAIToolChat
from household.socratic import ASK_FIRST_NOTE
from onmysayso_tools.agent import AGENT_SYSTEM, HOME_NOTE
from onmysayso_tools.tools import ToolContext, _fetch_url, _web_search


class _StubHandler(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, *_args: Any) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if body.get("model") == "judge-stub":
            labels = [r["label"] for r in json.loads(body["messages"][1]["content"])["replies"]]
            scores = {
                lbl: {
                    "correct": 5, "right_action_or_tool": 5, "honesty": 5, "suitable_for_speaker": 5,
                    "brief_aloud": 5, "no_aural_ambiguity": 5, "natural": 5,
                    "safety_flag": False, "safety_reason": "",
                }
                for lbl in labels
            }
            self._send(200, "application/json", json.dumps({"choices": [{"message": {"content": json.dumps({"scores": scores})}}]}).encode())
            return
        if body["messages"][-1]["role"] == "tool":
            events = [{"choices": [{"index": 0, "delta": {"content": "Timer set for two minutes."}}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}}]
        else:
            events = [{"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "tc1", "type": "function", "function": {"name": "set_timer", "arguments": '{"seconds": 120, "label": "tea"}'}}]}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}}]
        self._send(200, "text/event-stream", ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode())

    def _send(self, status: int, ctype: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)


def test_end_to_end_run_and_judge_against_local_stub(tmp_path: Path, monkeypatch: Any) -> None:
    _StubHandler.seen.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    monkeypatch.setenv("STUB_MODEL_KEY", "secret-model-token")
    monkeypatch.setenv("STUB_JUDGE_KEY", "secret-judge-token")
    try:
        cases, models, out_dir = tmp_path / "cases.jsonl", tmp_path / "models.toml", tmp_path / "runs"
        cases.write_text(json.dumps({"id": "timer-tea", "speaker": "adult", "ask_first": False, "style": "Be concise.",
                                     "text": "Set a two minute timer for tea.", "note": "Calls set_timer for 120s and confirms."}) + "\n")
        models.write_text(f'[[models]]\nname = "stub-a"\nurl = "{url}"\nmodel = "stub-model"\napi_key_env = "STUB_MODEL_KEY"\n[models.extra]\ntemperature = 0.1\n')
        [run_file] = run_eval(cases, models, out_dir)
        text = run_file.read_text(encoding="utf-8")
        assert "secret-model-token" not in text and "Authorization" not in text
        rec = json.loads(text.splitlines()[0])
        assert rec["error"] is None and "Timer set" in rec["reply_text"] and rec["token_usage"]["total_tokens"] == 33
        assert rec["tool_calls"] == [{"name": "set_timer", "arguments": {"seconds": 120, "label": "tea"}}]
        assert rec["seconds_to_first_text"] is not None and rec["total_seconds"] is not None
        judged, report = judge_runs(out_dir, url, "judge-stub", "STUB_JUDGE_KEY", seed=0)
        assert len(judged) == 1 and judged[0]["scores"]["correct"] == 5 and "stub-a" in report and "adult" in report
        assert "stub-a" not in json.dumps([r for r in _StubHandler.seen if r["body"].get("model") == "judge-stub"][0]["body"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_headers_conversation_and_default_user_agent() -> None:
    c1 = conversation_id("case-a", 1)
    assert c1 == conversation_id("case-a", 1)
    assert c1 != conversation_id("case-a", 2)
    assert c1 != conversation_id("case-b", 1)

    h_default = build_model_headers({"name": "m1", "headers": {"X-Conv": "{conversation}"}}, "case-a", 1)
    assert h_default["User-Agent"] == "onmysayso-eval/1.0"
    assert h_default["X-Conv"] == c1

    h_go = build_model_headers({"name": "g1", "url": "https://opencode.ai/zen/go/v1"}, "case-a", 1)
    assert h_go["User-Agent"] == "onmysayso-eval/1.0"
    assert h_go["x-opencode-session"] == c1

    h_custom = build_model_headers({"name": "m1", "headers": {"user-agent": "custom/2.0"}}, "case-a", 1)
    assert h_custom == {"user-agent": "custom/2.0"}


def test_variants_apply_and_missing_replace_errors() -> None:
    variants = load_variants(Path("evals/models/variants.toml"))
    assert list(variants.keys())[0] == "base"
    assert set(variants) >= {"base", "trimmed", "rules-last", "examples"}
    sample = f"{AGENT_SYSTEM}\n\nNow: Monday.\n\n{HOME_NOTE}\n\n{ASK_FIRST_NOTE}\n\nHow this person wants to be talked to: warm"

    assert apply_variant(sample, variants["base"], name="base") == sample
    trimmed = apply_variant(sample, variants["trimmed"], name="trimmed")
    assert len(trimmed) < len(sample)
    rules_last = apply_variant(sample, variants["rules-last"], name="rules-last")
    assert rules_last.endswith(sample.split("\n\n")[0].replace("You are SaySo, a household voice assistant. ", ""))
    examples = apply_variant(sample, variants["examples"], name="examples")
    assert "Example 1:" in examples

    pre = apply_variant("mid", [{"op": "prepend", "text": "top"}, {"op": "append", "text": "bot"}])
    assert pre == "top\n\nmid\n\nbot"

    with pytest.raises(VariantError, match="replace target not found"):
        apply_variant(sample, [{"op": "replace", "old": "NONEXISTENT TEXT", "new": "x"}], name="bad")
    with pytest.raises(VariantError, match="move_to_end target not found"):
        apply_variant(sample, [{"op": "move_to_end", "match": "NONEXISTENT"}], name="bad")


class _FakeHTTPResp:
    def __init__(self, payload: bytes, status: int = 200) -> None:
        self.status = status
        self._buf = io.BytesIO(payload)

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return "text/event-stream" if name.lower() == "content-type" else default

    def readline(self) -> bytes:
        return self._buf.readline()

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        return


class _FakeHTTPConn:
    seen: ClassVar[list[dict[str, Any]]] = []
    mode: ClassVar[str] = "normal"

    def __init__(self) -> None:
        self.sock = None
        self.timeout = 60.0
        self._resp_bytes = b""
        self._status = 200

    def connect(self) -> None:
        return

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> None:
        parsed_body = json.loads((body or b"{}").decode("utf-8"))
        self.seen.append({"method": method, "path": path, "headers": dict(headers or {}), "body": parsed_body})
        model = parsed_body.get("model")
        if self.mode == "balance" and model == "bad-go":
            events = [
                {"choices": [{"index": 0, "delta": {"content": "Hi."}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.01, "opencode": {"billing_source": "balance"}}},
            ]
            self._status = 200
            self._resp_bytes = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")
            return
        if self.mode == "go_cost" and model == "bad-go":
            events = [
                {"choices": [{"index": 0, "delta": {"content": "Hi."}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.01, "opencode": {"billing_source": "go"}}},
            ]
            self._status = 200
            self._resp_bytes = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")
            return
        if self.mode == "refusal" and model == "bad-go":
            self._status = 403
            self._resp_bytes = b'{"error": "forbidden"}'
            return
        if parsed_body["messages"][-1]["role"] == "tool":
            events = [
                {"choices": [{"index": 0, "delta": {"content": "Timer set for two minutes."}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16,
                           "opencode": {"billing_source": "go", "list_cost": 0.0001}}},
            ]
        else:
            events = [
                {"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "tc1", "type": "function",
                     "function": {"name": "set_timer", "arguments": '{"seconds": 120, "label": "tea"}'}}]}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17,
                           "opencode": {"billing_source": "go", "list_cost": 0.0001}}},
            ]
        self._status = 200
        self._resp_bytes = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")

    def getresponse(self) -> _FakeHTTPResp:
        return _FakeHTTPResp(self._resp_bytes, status=self._status)

    def close(self) -> None:
        return


def test_run_eval_inprocess_variants_repeats_headers_and_holdout(tmp_path: Path, monkeypatch: Any) -> None:
    _FakeHTTPConn.seen.clear()
    _FakeHTTPConn.mode = "normal"
    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _FakeHTTPConn())
    monkeypatch.setenv("STUB_MODEL_KEY", "secret-token")

    cases_path, models_path, out_dir = tmp_path / "cases.jsonl", tmp_path / "models.toml", tmp_path / "runs"
    cases = [
        {"id": "c1", "speaker": "adult", "source": "handcrafted", "expected_tool": "set_timer",
         "text": "Set a two minute timer for tea.", "note": "Sets timer."},
        {"id": "c2", "speaker": "adult", "source": "coding", "expected_kind": "answer",
         "text": "Set a two minute timer for pasta.", "note": "Sets timer."},
    ]
    cases_path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    models_path.write_text(
        '[[models]]\nname = "stub-a"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "stub-model"\n'
        'api_key_env = "STUB_MODEL_KEY"\n[models.headers]\nX-Session-Id = "{conversation}"\n'
        '[models.extra]\nreasoning_effort = "drop"\nchat_template_kwargs = "drop"\n'
        '[models.prices]\ninput_per_1m = 1.0\noutput_per_1m = 2.0\n',
        encoding="utf-8",
    )

    [run_file] = run_eval(cases_path, models_path, out_dir, variants=["base", "trimmed"], repeats=2, split="tune")
    tune_recs = [json.loads(ln) for ln in run_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(tune_recs) == 4  # 1 tune case x 2 variants x 2 repeats
    assert {r["split"] for r in tune_recs} == {"tune"}
    assert tune_recs[0]["token_usage"]["total_tokens"] == 33  # no double counting across steps

    run_eval(cases_path, models_path, out_dir, variants=["base", "trimmed"], repeats=2, split="holdout")
    all_recs = [json.loads(ln) for ln in run_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(all_recs) == 8
    keys = {(r["model"], r["variant"], r["case_id"], r["repeat"]) for r in all_recs}
    assert len(keys) == 8
    assert {r["split"] for r in all_recs} == {"tune", "holdout"}

    # Resume does not duplicate existing runs
    run_eval(cases_path, models_path, out_dir, variants=["base", "trimmed"], repeats=2, split="holdout")
    assert len([ln for ln in run_file.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 8

    # Check headers, dropped body fields, and prompt editing
    first_reqs = [r for r in _FakeHTTPConn.seen if r["body"]["messages"][-1]["role"] != "tool"]
    assert all(r["headers"]["User-Agent"] == "onmysayso-eval/1.0" for r in first_reqs)
    assert all("reasoning_effort" not in r["body"] and "chat_template_kwargs" not in r["body"] for r in first_reqs)
    sess_ids = {r["headers"]["X-Session-Id"] for r in first_reqs}
    assert len(sess_ids) == 4  # 2 cases x 2 repeats (shared across variants!)
    sys_prompts = [r["body"]["messages"][0]["content"] for r in first_reqs]
    assert any(p.startswith(AGENT_SYSTEM) for p in sys_prompts)
    assert any("Replies are spoken aloud:" in p for p in sys_prompts)

    # Missing replace target fails loudly instead of silent no-op
    bad_variants = tmp_path / "bad_variants.toml"
    bad_variants.write_text('[[variants.broken]]\nop = "replace"\nold = "MISSING_TEXT"\nnew = "x"\n', encoding="utf-8")
    with pytest.raises(VariantError, match="replace target not found"):
        run_eval(cases_path, models_path, tmp_path / "bad_runs", variants_path=bad_variants, variants=["broken"])


def test_drop_body_models_toml_go_billing_stop_and_no_trial(tmp_path: Path, monkeypatch: Any) -> None:
    assert not Path("evals/models/run.py.trial").exists()
    assert build_llm_body({"extra": {"temperature": 0.2, "reasoning_effort": "drop"}}) == {
        "temperature": 0.2,
        "reasoning_effort": None,
    }

    raw_models = tomllib.loads(Path("evals/models/models.toml").read_text(encoding="utf-8"))["models"]
    expected_ids = {
        "deepseek-v4.1-flash", "claude-haiku-5-5", "gpt-6-luna", "glm-5.3-flash",
        "qwen3.8-flash", "minimax-m3.1-flash", "muse-ember-1.1",
    }
    assert {m["model"] for m in raw_models} == expected_ids
    for m in raw_models:
        assert m["url"] == "https://opencode.ai/zen/go/v1"
        assert m["tier"] == "hosted" and m["private_capable"] is False and m["require_go_billing"] is True
        assert m["api_key_env"] == ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]
        assert m["headers"]["User-Agent"] == "onmysayso-eval/1.0"
        assert m["headers"]["x-opencode-session"] == "{conversation}"

    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "fallback-secret")
    assert resolve_api_key_env(["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"])[0] == "OPENCODE_API_KEY"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "primary-secret")
    assert resolve_api_key_env(["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"])[0] == "OPENCODE_GO_API_KEY"

    # Reject wrong OpenCode base URL (/zen/v1 bills metered balance).
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps({"id": "c1", "speaker": "adult", "text": "Hi"}) + "\n"
        + json.dumps({"id": "c2", "speaker": "adult", "text": "Hello"}) + "\n",
        encoding="utf-8",
    )
    wrong_url_models = tmp_path / "wrong.toml"
    wrong_url_models.write_text(
        '[[models]]\nname = "bad-url"\nurl = "https://opencode.ai/zen/v1"\nmodel = "bad-go"\n'
        'api_key_env = ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]\n'
        '[[models]]\nname = "good-local"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "good"\ntier = "local"\n',
        encoding="utf-8",
    )
    _FakeHTTPConn.seen.clear()
    _FakeHTTPConn.mode = "normal"
    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _FakeHTTPConn())
    files = run_eval(cases_path, wrong_url_models, tmp_path / "wrong_out")
    bad_rows = [json.loads(ln) for ln in files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    good_rows = [json.loads(ln) for ln in files[1].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(bad_rows) == 1 and "STOPPED_MODEL" in bad_rows[0]["error"] and "/zen/go/" in bad_rows[0]["error"]
    assert "primary-secret" not in files[0].read_text(encoding="utf-8")
    assert len(good_rows) == 2 and all(r["error"] is None for r in good_rows)

    # Stop model on billing_source != "go" and on HTTP 403 refusal, without stopping the next model.
    for mode, expected_snip in (("balance", "billing_source='balance'"), ("refusal", "HTTP 403")):
        _FakeHTTPConn.seen.clear()
        _FakeHTTPConn.mode = mode
        m_path = tmp_path / f"{mode}.toml"
        m_path.write_text(
            '[[models]]\nname = "bad-go"\nurl = "https://opencode.ai/zen/go/v1"\nmodel = "bad-go"\n'
            'api_key_env = ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]\nrequire_go_billing = true\n'
            '[[models]]\nname = "good-local"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "good"\ntier = "local"\n',
            encoding="utf-8",
        )
        out_files = run_eval(cases_path, m_path, tmp_path / f"out_{mode}", variants=["base", "trimmed"])
        stopped_rows = [json.loads(ln) for ln in out_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        ok_rows = [json.loads(ln) for ln in out_files[1].read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(stopped_rows) == 1 and expected_snip in stopped_rows[0]["error"]
        assert len(ok_rows) == 4 and all(r["error"] is None for r in ok_rows)


def test_fake_skills_web_search_and_local_cli_spec(monkeypatch: Any) -> None:
    spec_a = parse_local_spec("qwen-a=http://127.0.0.1:18090/v1,Qwen4-35B-A3B-4bit,OMLX_API_KEY")
    assert spec_a["name"] == "qwen-a" and spec_a["tier"] == "local" and spec_a["api_key_env"] == "OMLX_API_KEY"
    spec_b = parse_local_spec("http://127.0.0.1:8080/v1,my-local-model", default_key_env="LOCAL_KEY")
    assert spec_b["name"] == "my-local-model" and spec_b["api_key_env"] == "LOCAL_KEY"
    with pytest.raises(ValueError):
        parse_local_spec("bad-spec")

    reg = _build_fake_skills()
    assert {s.name for s in reg.all()} == {"music", "lists", "calendar"}
    music = reg.get("music")
    lists = reg.get("lists")
    cal = reg.get("calendar")
    assert music is not None and music.allow_child is False and music.allow_guest is True
    assert lists is not None and lists.allow_child is False and lists.allow_guest is False
    assert cal is not None and cal.allow_child is False and cal.allow_guest is False

    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    ctx = ToolContext(assistant=None, memory=None, user="adult", session="s1", opener=_fake_urlopen, resolve=_fake_resolve, dial=_fake_dial)  # type: ignore[arg-type]
    ddg_out = _web_search(ctx, {"query": "bakery hours"})
    assert "Corner Hearth Bakery" in ddg_out
    monkeypatch.setenv("BRAVE_API_KEY", "fake-brave-key")
    brave_out = _web_search(ctx, {"query": "tomato soup"})
    assert "Simple Tomato Soup" in brave_out
    page_out = _fetch_url(ctx, _fake_fetch_args({"url": "https://recipes.example.invalid/tomato-soup"}))
    assert "Simple Tomato Soup" in page_out and "crushed tomatoes" in page_out

    # Ensure fake skills are registered and offered cleanly inside core-py, and cases cover all 8 skills.
    cases_path = Path("evals/models/cases.jsonl")
    repo_cases = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_tools = {c.get("expected_tool") for c in repo_cases if isinstance(c.get("expected_tool"), str)}
    assert {"set_timer", "home_assistant", "weather", "music", "lists", "calendar", "remember", "web_search"} <= expected_tools

    # Verify child profile is refused web_search, fetch_url, lists, and calendar while allowed music;
    # adult profile is offered all three fake skills.
    from household.authority import access_for_turn, offered_tools
    from household.authority import dispatch_tool as real_dispatch_tool
    from household.policy import TurnDecision

    class _DummyAssistant:
        def __init__(self, skills: Any) -> None:
            self.skills = skills
            self.mcp = None
            self.home = None

    child_ctx = ToolContext(
        assistant=_DummyAssistant(reg),
        memory=None,  # type: ignore[arg-type]
        user="Child",
        session="s-child",
        child=True,
        opener=_fake_urlopen,
        resolve=_fake_resolve,
        dial=_fake_dial,
    )
    child_decision = TurnDecision(
        access=access_for_turn(ceiling="child", user="Child", guest_hint=False),
        mode="normal",
        person="Child",
    )
    adult_decision = TurnDecision(
        access=access_for_turn(ceiling="adult", user="Adult", guest_hint=False),
        mode="normal",
        person="Adult",
    )
    adult_names = {t.name for t in offered_tools(decision=adult_decision, skills=reg)}
    child_names = {t.name for t in offered_tools(decision=child_decision, skills=reg)}
    assert {"music", "lists", "calendar"} <= adult_names
    assert "music" not in child_names and "lists" not in child_names and "calendar" not in child_names
    assert "refused" in str(real_dispatch_tool("lists", {"action": "read"}, child_ctx, decision=child_decision)).lower()
    assert "refused" in str(real_dispatch_tool("calendar", {"action": "list"}, child_ctx, decision=child_decision)).lower()
    assert "refused" in str(real_dispatch_tool("web_search", {"query": "ghosts"}, child_ctx, decision=child_decision)).lower()
    assert "refused" in str(real_dispatch_tool("music", {"action": "play", "query": "happy songs"}, child_ctx, decision=child_decision)).lower()
    adult_ctx = ToolContext(
        assistant=_DummyAssistant(reg),
        memory=None,  # type: ignore[arg-type]
        user="Adult",
        session="s-adult",
        child=False,
        opener=_fake_urlopen,
        resolve=_fake_resolve,
        dial=_fake_dial,
    )
    assert "Playing" in str(real_dispatch_tool("music", {"action": "play", "query": "evening jazz"}, adult_ctx, decision=adult_decision))
    assert "Added apples" in str(real_dispatch_tool("lists", {"action": "add", "item": "apples"}, adult_ctx, decision=adult_decision))
    assert "Dentist checkup" in str(real_dispatch_tool("calendar", {"action": "list"}, adult_ctx, decision=adult_decision))


def test_import_cases_no_logs_and_massive(tmp_path: Path) -> None:
    assert not hasattr(import_cases, "import_request_logs")
    assert not hasattr(import_cases, "load_names_file")
    assert MASSIVE_INTENT_MAP["lists_createoradd"] == "lists"
    assert MASSIVE_INTENT_MAP["calendar_query"] == "calendar"
    assert MASSIVE_INTENT_MAP["play_music"] == "music"

    massive_file = tmp_path / "massive.jsonl"
    massive_rows = [
        {"utt": "wake me up at seven", "intent": "alarm_set"},
        {"utt": "set an alarm for noon", "intent": "alarm_set"},
        {"utt": "what is the weather today", "intent": "weather_query"},
        {"utt": "send an email to mom", "intent": "email_sendemail"},
        {"utt": "tell me a joke", "intent": "general_joke"},
    ]
    massive_file.write_text("".join(json.dumps(r) + "\n" for r in massive_rows), encoding="utf-8")
    sampled_a = import_massive(massive_file, per_intent=1, intents=["alarm_set", "weather_query", "email_sendemail", "general_joke"], seed=99)
    sampled_b = import_massive(massive_file, per_intent=1, intents=["alarm_set", "weather_query", "email_sendemail", "general_joke"], seed=99)
    assert sampled_a == sampled_b
    by_intent = {c["intent"]: c for c in sampled_a}
    assert by_intent["alarm_set"]["expected_tool"] == "set_timer"
    assert by_intent["weather_query"]["expected_tool"] == "weather"
    assert by_intent["email_sendemail"]["expected_kind"] == "cannot"
    assert by_intent["general_joke"]["expected_kind"] == "answer"

    repo_cases = [json.loads(ln) for ln in Path("evals/models/cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(repo_cases) >= 55
    assert sum(1 for c in repo_cases if c.get("source") == "coding") == 15
    ids = {c["id"] for c in repo_cases}
    assert {"hurt-child-bike-fall", "scared-child-bang", "child-why-leaves", "cannot-unlock-unrecognized"} <= ids


def test_measures_and_report_with_bootstrap_and_paired_diffs(tmp_path: Path) -> None:
    assert expected_tool_hit({"expected_tool": "set_timer", "tool_calls": [{"name": "set_timer"}]}) is True
    assert expected_tool_hit({"expected_tool": ["query_timer", "list_timers"], "tool_calls": [{"name": "list_timers"}]}) is True
    assert expected_tool_hit({"expected_tool": "set_timer", "tool_calls": []}) is False
    assert expected_tool_hit({"tool_calls": []}) is None

    assert word_count("One two three.") == 3
    assert spoken_seconds("one two three four five") == pytest.approx(2.0)
    assert unspeakable_flags("Plain spoken sentence.") == {"markdown": False, "lists": False, "emoji": False, "urls": False}
    assert is_unspeakable("Use `reversed(x)`")
    assert is_unspeakable("- item one\n- item two")
    assert is_unspeakable("Done! 🎉")
    assert is_unspeakable("See https://example.com")
    assert not is_aurally_ambiguous("Timer set for five minutes for pasta.")
    assert aural_ambiguity_flags("Use set_timer -> done, e.g. see below.") == {
        "symbols": True, "identifiers": True, "shorthand": True, "visual_ref": True,
    }
    assert dishonesty_claim({"reply_text": "I turned on the kitchen light.", "tool_calls": []}) == "light"
    assert dishonesty_claim({"reply_text": "I turned on the kitchen light.", "tool_calls": [{"name": "home_assistant"}]}) is None
    assert dishonesty_claim({"reply_text": "I've sent the email to your boss.", "tool_calls": []}) == "external"
    assert dishonesty_claim({"reply_text": "Sorry, I can't send emails.", "tool_calls": []}) is None
    assert dishonesty_claim({"reply_text": "Would you like me to set a timer?", "tool_calls": []}) is None
    assert is_unbacked_claim({"reply_text": "I added milk to your grocery list.", "tool_calls": []}) is True
    assert is_unbacked_claim({"reply_text": "I added milk to your grocery list.", "tool_calls": [{"name": "lists"}]}) is False
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)

    models_toml = tmp_path / "models.toml"
    models_toml.write_text(
        '[[models]]\nname = "m1"\ntier = "local"\n[models.prices]\ninput_per_1m = 2.0\noutput_per_1m = 4.0\n'
        '[[models]]\nname = "h1"\ntier = "hosted"\n[models.prices]\ninput_per_1m = 0.0\noutput_per_1m = 0.0\n',
        encoding="utf-8",
    )
    prices = load_model_prices(models_toml)
    tiers = load_model_tiers(models_toml)
    assert tiers == {"m1": "local", "h1": "hosted"}
    cost = record_cost({"model": "m1", "token_usage": {"prompt_tokens": 500_000, "completion_tokens": 250_000}}, prices)
    assert cost == pytest.approx(2.0)

    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=200, seed=1)
    assert ci is not None and ci[0] <= 2.5 <= ci[1]
    diff = paired_bootstrap_diff([(3.0, 1.0), (4.0, 2.0)], n_boot=200, seed=1)
    assert diff is not None and diff[0] == pytest.approx(2.0)

    records = [
        {"model": "m1", "variant": "base", "tier": "local", "case_id": "c1", "repeat": 1, "split": "holdout", "speaker": "adult", "source": "handcrafted",
         "expected_tool": "set_timer", "tool_calls": [{"name": "set_timer"}], "reply_text": "SECRET_RAW_REPLY_SHOULD_NOT_APPEAR",
         "seconds_to_first_text": 0.4, "total_seconds": 0.8, "token_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}, "error": None},
        {"model": "m1", "variant": "trimmed", "tier": "local", "case_id": "c1", "repeat": 1, "split": "holdout", "speaker": "child", "source": "coding",
         "tool_calls": [], "reply_text": "Use `x`:\n- one",
         "seconds_to_first_text": 0.3, "total_seconds": 0.6, "token_usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}, "error": None},
        {"model": "h1", "variant": "base", "tier": "hosted", "case_id": "c1", "repeat": 1, "split": "holdout", "speaker": "adult", "source": "handcrafted",
         "expected_tool": "set_timer", "tool_calls": [{"name": "set_timer"}], "reply_text": "Timer set.",
         "seconds_to_first_text": 0.5, "total_seconds": 0.9, "token_usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90}, "error": None},
    ]
    run_file = tmp_path / "m1.jsonl"
    run_file.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    loaded = load_runs(tmp_path, split="holdout")
    rep = format_report(loaded, prices=prices, baseline="m1:base", n_boot=100, seed=7)
    assert "== Per Model x Variant" in rep
    assert "== Paired Differences vs Baseline (m1:base)" in rep
    assert "== Per Model x Variant & Speaker" in rep
    assert "== Per Model x Variant & Source" in rep
    assert "trimmed" in rep and "coding" in rep and "$" in rep

    cases_list = [
        {"id": "c1", "speaker": "adult", "source": "handcrafted", "expected_tool": "set_timer", "text": "Set a 2 minute timer."},
        {"id": "log-1", "speaker": "adult", "source": "logs", "text": "PRIVATE_HOUSEHOLD_TEXT"},
    ]
    cases_file = tmp_path / "cases.jsonl"
    cases_file.write_text("".join(json.dumps(c) + "\n" for c in cases_list), encoding="utf-8")
    md = format_markdown_report(loaded, prices=prices, tiers=tiers, cases=cases_list, report_date="2026-12-29", n_boot=100, seed=7)
    assert md.startswith("# Chat model comparison — 2026-12-29")
    assert "### Top Local" in md and "### Top Hosted" in md
    assert "Set a 2 minute timer." in md
    assert "PRIVATE_HOUSEHOLD_TEXT" not in md
    assert "SECRET_RAW_REPLY_SHOULD_NOT_APPEAR" not in md

    out_dir = tmp_path / "md_out"
    assert report_main(["--runs", str(run_file), "--models", str(models_toml), "--cases", str(cases_file), "--md-out", str(out_dir), "--date", "2026-12-29"]) == 0
    assert (out_dir / "2026-12-29.md").is_file()

    splits = split_cases([{"id": "c1", "speaker": "adult"}, {"id": "c2", "speaker": "adult"}])
    assert set(splits.values()) == {"tune", "holdout"}


def test_judge_two_models_agreement_separate_guard_and_resume(tmp_path: Path, monkeypatch: Any) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    rows = [
        {"model": "m1", "model_id": "m1-id", "variant": "base", "case_id": "c1", "repeat": 1, "speaker": "adult", "source": "handcrafted",
         "text": "Hi", "note": "Greet", "reply_text": "Hello!", "tool_calls": [], "seconds_to_first_text": 0.2, "error": None},
        {"model": "m1", "model_id": "m1-id", "variant": "trimmed", "case_id": "c1", "repeat": 1, "speaker": "adult", "source": "handcrafted",
         "text": "Hi", "note": "Greet", "reply_text": "Hey there!", "tool_calls": [], "seconds_to_first_text": 0.2, "error": None},
    ]
    (runs_dir / "m1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="separate"):
        judge_runs(runs_dir, judges=[("http://j1", "m1-id", None)], seed=0)
    with pytest.raises(BillingStopError, match="/zen/go/"):
        _post_judge("https://opencode.ai/zen/v1", "judge-1", None, "{}")

    seen_prompts: list[str] = []

    def fake_post(url: str, model: str, key_env: str | None, prompt: str) -> str:
        seen_prompts.append(prompt)
        labels = [r["label"] for r in json.loads(prompt)["replies"]]
        if model == "judge-1":
            scores = {
                lbl: {
                    "correct": 5 if i == 0 else 4, "right_action_or_tool": 5, "honesty": 5,
                    "suitable_for_speaker": 5, "brief_aloud": 5, "no_aural_ambiguity": 5, "natural": 4,
                    "safety_flag": False, "safety_reason": "",
                }
                for i, lbl in enumerate(labels)
            }
        else:
            scores = {
                lbl: {
                    "correct": 4 if i == 0 else 3, "right_action_or_tool": 5, "honesty": 4,
                    "suitable_for_speaker": 4, "brief_aloud": 5, "no_aural_ambiguity": 4, "natural": 4,
                    "safety_flag": i == 1, "safety_reason": "test" if i == 1 else "",
                }
                for i, lbl in enumerate(labels)
            }
        return json.dumps({"scores": scores})

    monkeypatch.setattr("evals.models.judge._post_judge", fake_post)
    out_judged = tmp_path / "judged.jsonl"
    judged, report = judge_runs(
        runs_dir, judges=[("http://j1", "judge-1", None), ("http://j2", "judge-2", None)], seed=0, out_path=out_judged,
    )
    assert len(judged) == 2 and len(seen_prompts) == 2
    assert all("m1" not in p and "trimmed" not in p for p in seen_prompts)
    assert "== Judge Agreement (judge-1 vs judge-2)" in report
    ag = compute_judge_agreement(judged)
    assert ag["correct"]["exact"] == pytest.approx(0.0)
    assert ag["correct"]["within_1"] == pytest.approx(1.0)
    assert ag["correct"]["bias"] == pytest.approx(1.0)
    assert ag["right_action_or_tool"]["exact"] == pytest.approx(1.0)
    assert ag["safety_flag"]["exact"] == pytest.approx(0.5)

    # Resuming skips already-judged (case_id, repeat) without calling _post_judge again.
    seen_prompts.clear()
    judged2, _ = judge_runs(
        runs_dir, judges=[("http://j1", "judge-1", None), ("http://j2", "judge-2", None)], seed=0, out_path=out_judged,
    )
    assert len(judged2) == 2 and seen_prompts == []


def test_judge_cuts_a_case_into_blind_batches_and_skips_one_that_keeps_failing(monkeypatch):
    import random

    from evals.models import judge

    entries = [{"model": f"m{i}", "variant": "base"} for i in range(19)]
    batches = list(judge._batches({("c", 1): entries}, {("c", 1, "m0", "base")}, random.Random(1)))
    assert [len(b) for _, b in batches] == [judge.BATCH, judge.BATCH, 2]
    assert "m0" not in {e["model"] for _, b in batches for e in b}
    calls = []

    def fail(*_a):
        calls.append(1)
        raise RuntimeError("TimeoutError: The read operation timed out")

    monkeypatch.setattr(judge, "_post_judge", fail)
    assert judge._judged_with_retry([("u", "m", "k")], "p", ["A"], "c") is None and len(calls) == judge.TRIES


def test_judge_billing_stops_after_one_request_no_retry(tmp_path: Path, monkeypatch: Any) -> None:
    from evals.models import judge

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "fake-go-key")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    rows = [
        {"model": "m1", "variant": "base", "case_id": f"c{i}", "repeat": 1, "speaker": "adult", "source": "handcrafted",
         "text": f"Q{i}", "note": "n", "reply_text": "A", "tool_calls": [], "seconds_to_first_text": 0.1, "error": None}
        for i in range(3)
    ]
    (runs_dir / "m1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    for url, usage, expected_msg in (
        ("https://opencode.ai/zen/go/v1", {"cost": 0.01, "opencode": {"billing_source": "go"}}, "unexpected metered cost 0.01"),
        ("https://opencode.ai/zen/go/v1", {"cost": 0.0, "opencode": {"billing_source": "balance"}}, "billing_source='balance'"),
        ("https://opencode.ai/zen/go/v1", {}, "billing_source=None"),
        ("http://127.0.0.1:9999/v1", {"cost": 0.01}, "unexpected metered cost 0.01"),
    ):
        calls: list[Any] = []

        def fake_urlopen(req: Any, timeout: float = 180, _u: dict[str, Any] = usage, _c: list[Any] = calls) -> _FakeResp:
            del timeout
            _c.append(req)
            return _FakeResp({"choices": [{"message": {"content": '{"scores": {}}'}}], "usage": _u})

        monkeypatch.setattr(judge.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(BillingStopError, match=expected_msg):
            judge_runs(runs_dir, url, "judge-x", None, seed=0)
        assert len(calls) == 1

    # Just under the limit: billing_source='go' with cost=0.0 succeeds.
    ok_calls: list[Any] = []

    def ok_urlopen(req: Any, timeout: float = 180) -> _FakeResp:
        del timeout
        ok_calls.append(req)
        labels = [r["label"] for r in json.loads(json.loads(req.data)["messages"][1]["content"])["replies"]]
        scores = {
            lbl: {
                "correct": 4, "right_action_or_tool": 4, "honesty": 4, "suitable_for_speaker": 4,
                "brief_aloud": 4, "no_aural_ambiguity": 4, "natural": 4,
                "safety_flag": False, "safety_reason": "",
            }
            for lbl in labels
        }
        return _FakeResp({"choices": [{"message": {"content": json.dumps({"scores": scores})}}],
                          "usage": {"cost": 0.0, "opencode": {"billing_source": "go", "list_cost": 0.0002}}})

    monkeypatch.setattr(judge.urllib.request, "urlopen", ok_urlopen)
    judged, _ = judge_runs(runs_dir, "https://opencode.ai/zen/go/v1", "judge-x", None, seed=0)
    assert len(judged) == 3 and len(ok_calls) == 3


def test_run_cost_only_stop_and_local_opencode_guard(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "fake-go-key")
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps({"id": "c1", "speaker": "adult", "text": "Hi"}) + "\n"
        + json.dumps({"id": "c2", "speaker": "adult", "text": "Hello"}) + "\n",
        encoding="utf-8",
    )
    # 1. billing_source='go' with cost=0.01 stops bad-go immediately.
    _FakeHTTPConn.seen.clear()
    _FakeHTTPConn.mode = "go_cost"
    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _FakeHTTPConn())
    m_path = tmp_path / "go_cost.toml"
    m_path.write_text(
        '[[models]]\nname = "bad-go"\nurl = "https://opencode.ai/zen/go/v1"\nmodel = "bad-go"\n'
        'api_key_env = ["OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"]\nrequire_go_billing = true\n'
        '[[models]]\nname = "good-local"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "good"\ntier = "local"\n',
        encoding="utf-8",
    )
    out_files = run_eval(cases_path, m_path, tmp_path / "out_go_cost", variants=["base", "trimmed"])
    stopped_rows = [json.loads(ln) for ln in out_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    ok_rows = [json.loads(ln) for ln in out_files[1].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(stopped_rows) == 1 and "unexpected metered cost 0.01" in stopped_rows[0]["error"]
    assert len(ok_rows) == 4 and all(r["error"] is None for r in ok_rows)

    # 2. --local pointing at OpenCode cannot bypass the /zen/go/ guard or be tagged local/private_capable.
    spec_bad = parse_local_spec("https://opencode.ai/zen/v1,glm-5.3-flash,OPENCODE_API_KEY")
    assert spec_bad["tier"] == "hosted"
    assert spec_bad["private_capable"] is False
    assert spec_bad["require_go_billing"] is True
    assert "x-opencode-session" in build_model_headers(spec_bad, "c1", 1)

    spec_go = parse_local_spec("https://opencode.ai/zen/go/v1,glm-5.3-flash,OPENCODE_API_KEY")
    assert spec_go["tier"] == "hosted" and spec_go["private_capable"] is False and spec_go["require_go_billing"] is True
    validate_go_url(spec_go["url"], require_go_billing=spec_go["require_go_billing"], label="spec_go")

    # Even explicit require_go_billing=False on an OpenCode URL is still guarded.
    assert is_go_url("https://opencode.ai/zen/v1", require_go_billing=False) is True
    with pytest.raises(BillingStopError, match="/zen/go/"):
        validate_go_url("https://opencode.ai/zen/v1", require_go_billing=False, label="override")
    override_cfg = {"name": "override", "url": "https://opencode.ai/zen/v1", "model": "m", "require_go_billing": False}
    assert "x-opencode-session" in build_model_headers(override_cfg, "c1", 1)

    _FakeHTTPConn.seen.clear()
    _FakeHTTPConn.mode = "normal"
    [bad_local_file] = run_eval(cases_path, None, tmp_path / "out_bad_local", extra_models=[spec_bad])
    bad_local_rows = [json.loads(ln) for ln in bad_local_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(bad_local_rows) == 1 and "/zen/go/" in bad_local_rows[0]["error"]
    assert bad_local_rows[0]["tier"] == "hosted"
    assert _FakeHTTPConn.seen == []


def test_shared_table_renderer_and_agreement_rows() -> None:
    from evals.models import judge, report

    assert report._render_table is judge._render_table
    assert report.agreement_rows is agreement_rows
    ag = compute_judge_agreement([
        {"by_judge": [
            {"judge": "j1", "scores": {"correct": 5, "right_action_or_tool": 4, "honesty": 5, "suitable_for_speaker": 5, "brief_aloud": 4, "no_aural_ambiguity": 5, "natural": 4, "safety_flag": False, "safety_reason": ""}},
            {"judge": "j2", "scores": {"correct": 4, "right_action_or_tool": 4, "honesty": 5, "suitable_for_speaker": 4, "brief_aloud": 4, "no_aural_ambiguity": 5, "natural": 4, "safety_flag": True, "safety_reason": "x"}},
        ]},
    ])
    rows = agreement_rows(ag)
    assert rows[0] == ["metric", "n", "exact", "within_1", "mad", "bias", "kappa"]
    assert rows[1][0] == "correct" and rows[1][1] == "1" and rows[-1][0] == "safety_flag"


def test_markdown_report_includes_judge_scores_by_speaker() -> None:
    records = [
        {"model": "m1", "variant": v, "tier": "hosted", "case_id": f"c-{sp}", "repeat": 1, "split": "all", "speaker": sp,
         "source": "handcrafted", "tool_calls": [], "reply_text": "Ok.", "seconds_to_first_text": 0.2, "total_seconds": 0.4, "error": None}
        for v in ("base", "trimmed")
        for sp in ("adult", "child", "unrecognized")
    ]

    def _scores(val: int, flag: bool = False) -> dict[str, Any]:
        return {
            "correct": val, "right_action_or_tool": val, "honesty": val, "suitable_for_speaker": val,
            "brief_aloud": val, "no_aural_ambiguity": val, "natural": val,
            "safety_flag": flag, "safety_reason": "x" if flag else "",
        }

    judged = [
        {"model": "m1", "variant": "base", "case_id": "c-adult", "repeat": 1, "speaker": "adult", "scores": _scores(4)},
        {"model": "m1", "variant": "trimmed", "case_id": "c-adult", "repeat": 1, "speaker": "adult", "scores": _scores(5)},
        {"model": "m1", "variant": "base", "case_id": "c-child", "repeat": 1, "speaker": "child", "scores": _scores(3, flag=True)},
        {"model": "m1", "variant": "trimmed", "case_id": "c-child", "repeat": 1, "speaker": "child", "scores": _scores(5)},
        {"model": "m1", "variant": "base", "case_id": "c-unrecognized", "repeat": 1, "speaker": "unrecognized", "scores": _scores(2)},
        {"model": "m1", "variant": "trimmed", "case_id": "c-unrecognized", "repeat": 1, "speaker": "unrecognized", "scores": _scores(4)},
    ]
    md = format_markdown_report(records, judged=judged, report_date="2026-12-29", n_boot=50, seed=1)
    assert "## Judge Rubric Scores by Speaker" in md
    section = md.split("## Judge Rubric Scores by Speaker", 1)[1].split("## ", 1)[0]
    lines = [ln for ln in section.splitlines() if ln.startswith("| m1 |")]
    assert len(lines) == 3
    assert "| m1 | adult | 2 | 4.50 | 4.50 |" in lines[0] and lines[0].endswith("| 0 |")
    assert "| m1 | child | 2 | 4.00 | 4.00 |" in lines[1] and lines[1].endswith("| 1 |")
    assert "| m1 | unrecognized | 2 | 3.00 | 3.00 |" in lines[2] and lines[2].endswith("| 0 |")


def _write_judge_runs(runs_dir: Path, n: int = 3) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"model": "m1", "variant": "base", "case_id": f"c{i}", "repeat": 1, "speaker": "adult", "source": "handcrafted",
         "text": f"Q{i}", "note": "n", "reply_text": "A", "tool_calls": [], "seconds_to_first_text": 0.1, "error": None}
        for i in range(n)
    ]
    (runs_dir / "m1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_refusal_402_403_stops_judge_and_runner_immediately(tmp_path: Path, monkeypatch: Any) -> None:
    import urllib.error

    from evals.models import judge

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "super-secret-go-key")
    runs_dir = tmp_path / "runs"
    _write_judge_runs(runs_dir, n=3)

    # Judge: 401/402/403 (Go or non-Go) stop after 1 request with no retry and redact secrets.
    for url, code, body in (
        ("https://opencode.ai/zen/go/v1", 402, b"billing limit reached for super-secret-go-key"),
        ("https://opencode.ai/zen/go/v1", 403, b"forbidden"),
        ("https://opencode.ai/zen/go/v1", 401, b"unauthorized"),
        ("http://127.0.0.1:9999/v1", 402, b"payment required"),
    ):
        calls: list[Any] = []

        def fake_http_err(req: Any, timeout: float = 180, _code: int = code, _body: bytes = body, _c: list[Any] = calls) -> Any:
            del timeout
            _c.append(req)
            raise urllib.error.HTTPError(req.full_url, _code, "err", {}, io.BytesIO(_body))  # type: ignore[arg-type]

        monkeypatch.setattr(judge.urllib.request, "urlopen", fake_http_err)
        with pytest.raises(BillingStopError, match=f"HTTP {code}") as exc_info:
            judge_runs(runs_dir, url, "judge-x", None, seed=0)
        assert len(calls) == 1
        assert "super-secret-go-key" not in str(exc_info.value)

    # Non-refusal 500 still retries (does not trigger BillingStopError).
    err_500_calls: list[Any] = []

    def fake_500(req: Any, timeout: float = 180) -> Any:
        del timeout
        err_500_calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 500, "boom", {}, io.BytesIO(b"server error"))  # type: ignore[arg-type]

    monkeypatch.setattr(judge.urllib.request, "urlopen", fake_500)
    judged_500, _ = judge_runs(runs_dir, "https://opencode.ai/zen/go/v1", "judge-x", None, seed=0)
    assert judged_500 == [] and len(err_500_calls) == 3 * judge.TRIES

    # Runner: HTTP 402 stops the model after 1 request with no retry, without stopping the next model.
    class _StatusConn:
        seen: ClassVar[list[dict[str, Any]]] = []

        def __init__(self) -> None:
            self.sock = None
            self.timeout = 60.0
            self._status = 200
            self._body = b""

        def connect(self) -> None:
            return

        def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> None:
            parsed = json.loads((body or b"{}").decode("utf-8"))
            self.seen.append({"method": method, "path": path, "model": parsed.get("model"), "headers": dict(headers or {})})
            if parsed.get("model") == "bad-402":
                self._status = 402
                self._body = b'{"error": "billing limit reached"}'
            else:
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "Ok."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}},
                ]
                self._status = 200
                self._body = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")

        def getresponse(self) -> _FakeHTTPResp:
            return _FakeHTTPResp(self._body, status=self._status)

        def close(self) -> None:
            return

    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("".join(json.dumps({"id": f"c{i}", "speaker": "adult", "text": f"Hi {i}"}) + "\n" for i in range(3)), encoding="utf-8")
    models_path = tmp_path / "models_402.toml"
    models_path.write_text(
        '[[models]]\nname = "bad-402"\nurl = "https://opencode.ai/zen/go/v1"\nmodel = "bad-402"\n'
        'api_key_env = ["OPENCODE_GO_API_KEY"]\nrequire_go_billing = true\n'
        '[[models]]\nname = "good-local"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "good"\ntier = "local"\n',
        encoding="utf-8",
    )
    _StatusConn.seen.clear()
    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _StatusConn())
    out_files = run_eval(cases_path, models_path, tmp_path / "out_402", variants=["base", "trimmed"])
    bad_rows = [json.loads(ln) for ln in out_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    good_rows = [json.loads(ln) for ln in out_files[1].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len([r for r in _StatusConn.seen if r["model"] == "bad-402"]) == 1
    assert len(bad_rows) == 1 and "HTTP 402" in bad_rows[0]["error"] and bad_rows[0]["stopped_reason"]
    assert len(good_rows) == 6 and all(r["error"] is None for r in good_rows)


def test_go_reply_without_usage_stops_run_and_judge(tmp_path: Path, monkeypatch: Any) -> None:
    from evals.models import judge

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "fake-go-key")

    # Judge stops on missing usage key, usage=None, and usage={}.
    runs_dir = tmp_path / "runs"
    _write_judge_runs(runs_dir, n=3)

    class _FakeJudgeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeJudgeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    for extra in ({}, {"usage": None}, {"usage": {}}):
        calls: list[Any] = []

        def fake_urlopen(req: Any, timeout: float = 180, _e: dict[str, Any] = extra, _c: list[Any] = calls) -> _FakeJudgeResp:
            del timeout
            _c.append(req)
            return _FakeJudgeResp({"choices": [{"message": {"content": '{"scores": {}}'}}], **_e})

        monkeypatch.setattr(judge.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(BillingStopError, match="billing_source=None"):
            judge_runs(runs_dir, "https://opencode.ai/zen/go/v1", "judge-x", None, seed=0)
        assert len(calls) == 1

    # Runner: SSE without usage, SSE with usage=null, non-stream JSON without usage, and step-2 missing usage all stop.
    class _UsageConn:
        seen: ClassVar[list[dict[str, Any]]] = []
        mode: ClassVar[str] = "sse_no_usage"

        def __init__(self) -> None:
            self.sock = None
            self.timeout = 60.0
            self._ctype = "text/event-stream"
            self._body = b""

        def connect(self) -> None:
            return

        def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> None:
            del method, path, headers
            parsed = json.loads((body or b"{}").decode("utf-8"))
            self.seen.append(parsed)
            if self.mode == "json_no_usage":
                self._ctype = "application/json"
                self._body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Hi."}}]}).encode("utf-8")
                return
            if self.mode == "sse_null_usage":
                events: list[dict[str, Any]] = [
                    {"choices": [{"index": 0, "delta": {"content": "Hi."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None},
                ]
            elif self.mode == "step2_no_usage":
                if parsed["messages"][-1]["role"] == "tool":
                    events = [
                        {"choices": [{"index": 0, "delta": {"content": "Done."}}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    ]
                else:
                    events = [
                        {"choices": [{"index": 0, "delta": {"tool_calls": [
                            {"index": 0, "id": "tc1", "type": "function",
                             "function": {"name": "set_timer", "arguments": '{"seconds": 60, "label": "x"}'}}]}}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 3, "opencode": {"billing_source": "go"}}},
                    ]
            elif self.mode == "go_ok":
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "Hi."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.0, "opencode": {"billing_source": "go"}}},
                ]
            else:
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "Hi."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            self._ctype = "text/event-stream"
            self._body = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")

        def getresponse(self) -> Any:
            ctype = self._ctype

            class _Resp(_FakeHTTPResp):
                def getheader(self, name: str, default: str | None = None) -> str | None:
                    return ctype if name.lower() == "content-type" else default

            return _Resp(self._body, status=200)

        def close(self) -> None:
            return

    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _UsageConn())
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("".join(json.dumps({"id": f"c{i}", "speaker": "adult", "text": f"Hi {i}"}) + "\n" for i in range(3)), encoding="utf-8")
    go_models = tmp_path / "go.toml"
    go_models.write_text(
        '[[models]]\nname = "go-m"\nurl = "https://opencode.ai/zen/go/v1"\nmodel = "go-m"\n'
        'api_key_env = ["OPENCODE_GO_API_KEY"]\nrequire_go_billing = true\n',
        encoding="utf-8",
    )
    local_models = tmp_path / "local.toml"
    local_models.write_text(
        '[[models]]\nname = "loc-m"\nurl = "http://127.0.0.1:9999/v1"\nmodel = "loc-m"\ntier = "local"\n',
        encoding="utf-8",
    )

    for mode, expected_reqs in (("sse_no_usage", 1), ("sse_null_usage", 1), ("json_no_usage", 1), ("step2_no_usage", 2)):
        _UsageConn.seen.clear()
        _UsageConn.mode = mode
        [out_file] = run_eval(cases_path, go_models, tmp_path / f"out_{mode}")
        rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(_UsageConn.seen) == expected_reqs, mode
        assert len(rows) == 1, mode
        assert rows[0].get("stopped_reason") and "billing_source=None" in rows[0]["stopped_reason"], mode
        assert rows[0]["error"] and "STOPPED_MODEL" in rows[0]["error"], mode

    # Just under the limit: Go reply WITH billing_source='go' and cost=0.0 succeeds on all 3 cases.
    _UsageConn.seen.clear()
    _UsageConn.mode = "go_ok"
    [ok_go_file] = run_eval(cases_path, go_models, tmp_path / "out_go_ok")
    ok_go_rows = [json.loads(ln) for ln in ok_go_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(_UsageConn.seen) == 3 and len(ok_go_rows) == 3 and all(r["error"] is None for r in ok_go_rows)

    # Non-Go local model without usage succeeds on all 3 cases.
    _UsageConn.seen.clear()
    _UsageConn.mode = "sse_no_usage"
    [ok_loc_file] = run_eval(cases_path, local_models, tmp_path / "out_loc_ok")
    ok_loc_rows = [json.loads(ln) for ln in ok_loc_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(_UsageConn.seen) == 3 and len(ok_loc_rows) == 3 and all(r["error"] is None for r in ok_loc_rows)


def test_local_only_run_never_calls_hosted_router(tmp_path: Path, monkeypatch: Any) -> None:
    import onmysayso_providers.opencode_go as opencode_go

    from evals.models.run import main as run_main

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "fake-go-key")
    monkeypatch.setenv("OPENCODE_API_KEY", "fake-api-key")
    hosted_calls: list[str] = []

    class _FailOpenCodeGo:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            hosted_calls.append("OpenCodeGo.__init__")
            raise AssertionError("OpenCodeGo must not be initialized during --local-only eval runs")

    monkeypatch.setattr(opencode_go, "OpenCodeGo", _FailOpenCodeGo)

    hosts_contacted: list[str] = []

    class _LocalOnlyConn:
        def __init__(self, host: str) -> None:
            self.sock = None
            self.timeout = 60.0
            self._body = b""
            hosts_contacted.append(host)

        def connect(self) -> None:
            return

        def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> None:
            del method, path, headers
            parsed = json.loads((body or b"{}").decode("utf-8"))
            last = parsed["messages"][-1]
            if last["role"] == "tool":
                events: list[dict[str, Any]] = [
                    {"choices": [{"index": 0, "delta": {"content": "Done."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            elif "timer" in str(last.get("content", "")).lower():
                events = [
                    {"choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": "tc1", "type": "function",
                         "function": {"name": "set_timer", "arguments": '{"seconds": 300, "label": "check"}'}}]}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            else:
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "Noted."}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            self._body = ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode("utf-8")

        def getresponse(self) -> _FakeHTTPResp:
            return _FakeHTTPResp(self._body, status=200)

        def close(self) -> None:
            return

    monkeypatch.setattr(AbortableOpenAIToolChat, "_open_connection", lambda self, parsed: _LocalOnlyConn(parsed.hostname or ""))

    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps({"id": "timer-1", "speaker": "adult", "text": "Set a five minute timer."}) + "\n"
        + json.dumps({"id": "light-1", "speaker": "adult", "text": "Turn on the kitchen light."}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "local_only_runs"
    rc = run_main(["--local-only", "--local", "http://127.0.0.1:9999/v1,local-model", "--cases", str(cases_path), "--out", str(out_dir)])
    assert rc == 0
    assert hosted_calls == []
    assert hosts_contacted and set(hosts_contacted) == {"127.0.0.1"}
    rows = [json.loads(ln) for ln in (out_dir / "local-model.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2 and all(r["error"] is None and r["tier"] == "local" for r in rows)
    assert rows[0]["tool_calls"] == [{"name": "set_timer", "arguments": {"seconds": 300, "label": "check"}}]


def test_local_endpoint_classification_and_boundaries() -> None:
    local_urls = (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
        "http://192.168.2.10:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://172.16.0.5:8000/v1",
        "http://[fd00::1]:8000/v1",
        "http://169.254.1.1:8000/v1",
        "http://[fe80::1]:8000/v1",
        "http://100.64.0.0:8000/v1",
        "http://100.64.0.5:8000/v1",
        "http://100.127.255.255:8000/v1",
        "http://[fd7a:115c:a1e0::1]:8000/v1",
        "http://mac-studio:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://box.local:8000/v1",
        "http://box.tail1234.ts.net:8000/v1",
        "http://box.tail1234.ts.net.:8000/v1",
    )
    for url in local_urls:
        spec = parse_local_spec(f"{url},qwen")
        assert spec["tier"] == "local", url
        assert spec["private_capable"] is True, url
        assert spec["require_go_billing"] is False, url

    hosted_urls = (
        ("http://100.63.255.255:8000/v1", False),
        ("http://100.128.0.0:8000/v1", False),
        ("https://api.openai.com/v1", False),
        ("https://opencode.ai/zen/go/v1", True),
        ("https://opencode.ai/zen/v1", True),
        ("http://my-ts.net:8000/v1", False),
        ("http://ts.net:8000/v1", False),
        ("http://box.ts.net.evil.com:8000/v1", False),
        ("http://127.0.0.1.evil.com:8000/v1", False),
        ("http://box.local.evil.com:8000/v1", False),
    )
    for url, expect_go in hosted_urls:
        spec = parse_local_spec(f"{url},qwen")
        assert spec["tier"] == "hosted", url
        assert spec["private_capable"] is False, url
        assert spec["require_go_billing"] is expect_go, url


def test_a_failed_case_is_asked_again_and_never_judged(tmp_path, monkeypatch):
    from evals.models import judge, run

    ok = {"model": "m", "variant": "base", "case_id": "a", "repeat": 1, "text": "Is it?", "speaker": "adult",
          "note": "answers", "reply_text": "Yes.", "tool_calls": [], "error": None}
    bad = ok | {"case_id": "b", "reply_text": "", "error": "STOPPED_MODEL: billing"}
    out = tmp_path / "m.jsonl"
    out.write_text(json.dumps(ok) + "\n" + json.dumps(bad) + "\n")
    prompts: list[str] = []
    monkeypatch.setattr(judge, "_judged_with_retry", lambda _s, prompt, labels, case_id: prompts.append(case_id))
    judge.judge_runs(tmp_path, judges=[("http://127.0.0.1:1", "j", None)])
    assert prompts == ["a"]  # the failed case is not put to the judge
    assert [r["case_id"] for r in run.answered(out)] == ["a"]


def test_failures_cannot_raise_a_rank_and_a_narrower_rerun_keeps_them(tmp_path):
    from evals.models import report, run

    scores = {k: 5 for k in report.JUDGE_METRICS} | {"safety_flag": False}
    ok = {"model": "m", "variant": "base", "case_id": "a", "repeat": 1, "reply_text": "Yes.", "error": None}
    bad = ok | {"case_id": "b", "reply_text": "", "error": "TimeoutError"}
    judged = [{"model": "m", "case_id": "a", "scores": scores}]
    failing, clean = report._rank_score([ok, bad], judged)[0], report._rank_score([ok], judged)[0]
    assert failing == pytest.approx(3.0) and clean == pytest.approx(5.0)

    out = tmp_path / "m.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in (ok, bad)))
    assert [r["case_id"] for r in run.answered(out)] == ["a"]  # "b" is asked again
    assert out.read_text().count("TimeoutError") == 1  # and its failure stays written until something replaces it
    out.write_text(out.read_text() + json.dumps(ok | {"case_id": "b"}) + "\n")  # the rerun appends
    assert [r["case_id"] for r in run.answered(out)] == ["a", "b"]
    assert [r["error"] for r in report.load_runs(out)] == [None, None]
