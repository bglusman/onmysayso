"""Tests for OpenAI-compatible thinking-off request fields and 400/422 retry."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import HouseholdBrain
from household.config import parse_config
from household.llm import AbortableOpenAIToolChat, BrainError, CancelHandle
from household.request_log import TurnTrace

_SSE_OK = b'data: {"choices": [{"delta": {"content": "Hello."}}]}\n\ndata: [DONE]\n\n'


class _FakeResp:
    def __init__(self, status: int, body: bytes, content_type: str = "text/event-stream") -> None:
        self.status = status
        self._body = body
        self._pos = 0
        self._content_type = content_type
        self.closed = False

    def getheader(self, name: str) -> str | None:
        return self._content_type if name.lower() == "content-type" else None

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            chunk = self._body[self._pos :]
        else:
            chunk = self._body[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def readline(self) -> bytes:
        if self._pos >= len(self._body):
            return b""
        nl = self._body.find(b"\n", self._pos)
        end = len(self._body) if nl == -1 else nl + 1
        chunk = self._body[self._pos : end]
        self._pos = end
        return chunk

    def close(self) -> None:
        self.closed = True


class _FakeConn:
    def __init__(self, respond: Callable[[dict[str, Any]], _FakeResp], sent: list[dict[str, Any]]) -> None:
        self._respond = respond
        self._sent = sent
        self.sock = None
        self.timeout: float | None = None
        self._last_body: dict[str, Any] = {}
        self.closed = False

    def connect(self) -> None:
        return None

    def request(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> None:
        del method, path, headers
        parsed = json.loads(body.decode("utf-8"))
        self._last_body = parsed
        self._sent.append(parsed)

    def getresponse(self) -> _FakeResp:
        return self._respond(self._last_body)

    def close(self) -> None:
        self.closed = True


def _wire(
    client: AbortableOpenAIToolChat,
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[dict[str, Any]], _FakeResp],
) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(client, "_open_connection", lambda _parsed: _FakeConn(respond, sent))
    return sent


def _say(client: AbortableOpenAIToolChat, *, cancel: CancelHandle | None = None) -> str:
    return "".join(v for k, v in client.chat([{"role": "user", "content": "hi"}], [], cancel=cancel) if k == "text")


def test_hosted_endpoint_sends_none_and_omits_chat_template_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("gpt-5-mini", "https://api.example.com/v1", label_prefix="hosted")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(client) == "Hello."
    assert len(sent) == 1
    assert sent[0]["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in sent[0]
    assert "thinking" not in sent[0]


@pytest.mark.parametrize("url", ["http://127.0.0.1:18090/v1", "http://studio-box.local:18090/v1"])
def test_local_endpoint_keeps_chat_template_kwargs_and_uses_none(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    client = AbortableOpenAIToolChat("qwen-local", url, label_prefix="local")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(client) == "Hello."
    assert sent[0]["reasoning_effort"] == "none"
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_deepseek_on_opencode_sends_thinking_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("deepseek-chat", "https://opencode.ai/zen/go/v1", label_prefix="hosted")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(client) == "Hello."
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in sent[0]
    assert "chat_template_kwargs" not in sent[0]


def test_body_overrides_and_removals_win_through_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path),
        "devices": [{"device_id": "d1", "token_sha256": "a" * 64, "user": "Tester", "ceiling": "adult"}],
        "llm": {
            "url": "http://127.0.0.1:18090/v1",
            "model": "local-m",
            "body": {"reasoning_effort": "low", "chat_template_kwargs": None},
        },
        "hosted": {
            "url": "https://opencode.ai/zen/go/v1",
            "model": "deepseek-chat",
            "prefer": True,
            "body": {"thinking": None, "reasoning_effort": "minimal"},
        },
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
    }
    brain = HouseholdBrain(parse_config(raw))
    assert brain._hosted_llm is not None

    local_sent = _wire(brain._local_llm, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    hosted_sent = _wire(brain._hosted_llm, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(brain._local_llm) == "Hello."
    assert _say(brain._hosted_llm) == "Hello."
    assert local_sent[0]["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in local_sent[0]
    assert hosted_sent[0]["reasoning_effort"] == "minimal"
    assert "thinking" not in hosted_sent[0]


def test_rejecting_reasoning_effort_retries_once_and_remembers(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("gpt-5-mini", "https://api.example.com/v1", label_prefix="hosted")

    def respond(body: dict[str, Any]) -> _FakeResp:
        if "reasoning_effort" in body:
            err = {"error": {"message": "Invalid value", "param": "reasoning_effort"}}
            return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    handle, trace = CancelHandle(), TurnTrace()
    handle.trace = trace
    assert _say(client, cancel=handle) == "Hello."
    assert len(sent) == 2
    assert sent[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in sent[1]
    assert len(trace.calls) == 2
    assert trace.calls[0].status == 400 and trace.calls[1].status == 200

    # Second call omits reasoning_effort immediately without a failing probe.
    assert _say(client) == "Hello."
    assert len(sent) == 3
    assert "reasoning_effort" not in sent[2]


def test_rejecting_chat_template_kwargs_422_keeps_reasoning_effort_and_remembers(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("model-x", "http://127.0.0.1:18090/v1", label_prefix="local")

    def respond(body: dict[str, Any]) -> _FakeResp:
        if "chat_template_kwargs" in body:
            err = {"detail": [{"loc": ["body", "chat_template_kwargs"], "msg": "Extra inputs are not permitted"}]}
            return _FakeResp(422, json.dumps(err).encode("utf-8"), content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    assert _say(client) == "Hello."
    assert len(sent) == 2
    assert "chat_template_kwargs" in sent[0]
    assert "chat_template_kwargs" not in sent[1]
    assert sent[1]["reasoning_effort"] == "none"

    assert _say(client) == "Hello."
    assert len(sent) == 3
    assert "chat_template_kwargs" not in sent[2]
    assert sent[2]["reasoning_effort"] == "none"


def test_plain_text_rejection_of_thinking_retries_once_and_remembers(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("deepseek-chat", "https://opencode.ai/zen/go/v1", label_prefix="hosted")

    def respond(body: dict[str, Any]) -> _FakeResp:
        if "thinking" in body:
            err = {"error": {"message": "Unsupported parameter: thinking"}}
            return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    assert _say(client) == "Hello."
    assert len(sent) == 2
    assert "thinking" in sent[0] and "thinking" not in sent[1]
    assert _say(client) == "Hello."
    assert len(sent) == 3 and "thinking" not in sent[2]


def test_explicit_body_override_is_not_silently_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat(
        "gpt-5-mini",
        "https://api.example.com/v1",
        label_prefix="hosted",
        body={"reasoning_effort": "bogus"},
    )
    err = json.dumps({"error": {"message": "Invalid value", "param": "reasoning_effort"}}).encode("utf-8")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(400, err, content_type="application/json"))
    with pytest.raises(BrainError, match="HTTP 400"):
        _say(client)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "status,payload",
    [
        (400, {"error": {"message": "Invalid model name"}}),
        (400, {"error": {"message": "Invalid value", "param": "max_tokens"}}),
        (422, {"detail": [{"loc": ["body", "chat_template_kwargs"], "msg": "extra"}, {"loc": ["body", "max_tokens"], "msg": "bad"}]}),
        (401, {"error": {"message": "Invalid reasoning_effort", "param": "reasoning_effort"}}),
        (500, {"error": {"message": "reasoning_effort"}}),
        (400, {"error": {"message": "Something went wrong while thinking"}}),
        (400, {"error": {"message": "tool_choice required is not supported when reasoning_effort is set", "param": "reasoning_effort"}}),
        (422, {"detail": [{"loc": ["body", "nested", "chat_template_kwargs"], "msg": "Extra inputs are not permitted"}]}),
        (422, {"detail": [{"loc": ["body", "chat_template_kwargs"], "msg": "Input should be a valid dictionary"}]}),
    ],
)
def test_real_errors_fail_without_retry(monkeypatch: pytest.MonkeyPatch, status: int, payload: dict[str, Any]) -> None:
    client = AbortableOpenAIToolChat("model-x", "http://127.0.0.1:18090/v1", label_prefix="local")
    raw = json.dumps(payload).encode("utf-8")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(status, raw, content_type="application/json"))
    with pytest.raises(BrainError, match=f"HTTP {status}"):
        _say(client)
    assert len(sent) == 1


def test_stops_after_dropping_defaults_and_remembers_nothing_when_all_attempts_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("model-x", "http://127.0.0.1:18090/v1", label_prefix="local")

    def respond(body: dict[str, Any]) -> _FakeResp:
        field = "chat_template_kwargs" if "chat_template_kwargs" in body else "reasoning_effort"
        err = {"error": {"message": f"Unknown parameter: {field}", "param": field}}
        return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")

    sent = _wire(client, monkeypatch, respond)
    with pytest.raises(BrainError, match="HTTP 400"):
        _say(client)
    # Two default fields -> initial attempt + two retries (3 attempts total), then stop.
    assert len(sent) == 3
    assert "chat_template_kwargs" in sent[0] and "reasoning_effort" in sent[0]
    assert "chat_template_kwargs" not in sent[1] and "reasoning_effort" in sent[1]
    assert "chat_template_kwargs" not in sent[2] and "reasoning_effort" not in sent[2]

    # Because the final attempt failed, neither field is remembered as dropped.
    with pytest.raises(BrainError, match="HTTP 400"):
        _say(client)
    assert len(sent) == 6
    assert "chat_template_kwargs" in sent[3] and "reasoning_effort" in sent[3]


def test_private_server_rejecting_one_field_per_answer_retries_both_and_remembers(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("model-x", "http://127.0.0.1:18090/v1", label_prefix="local")

    def respond(body: dict[str, Any]) -> _FakeResp:
        if "chat_template_kwargs" in body:
            err = {"error": {"message": "Unknown parameter: 'chat_template_kwargs'", "param": "chat_template_kwargs"}}
            return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")
        if "reasoning_effort" in body:
            err = {"error": {"message": "Unsupported parameter: 'reasoning_effort' is not supported with this model.", "param": "reasoning_effort"}}
            return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    assert _say(client) == "Hello."
    assert len(sent) == 3
    assert "chat_template_kwargs" in sent[0] and "reasoning_effort" in sent[0]
    assert "chat_template_kwargs" not in sent[1] and "reasoning_effort" in sent[1]
    assert "chat_template_kwargs" not in sent[2] and "reasoning_effort" not in sent[2]

    # Both fields are remembered, so the next turn succeeds on the first attempt.
    assert _say(client) == "Hello."
    assert len(sent) == 4
    assert "chat_template_kwargs" not in sent[3] and "reasoning_effort" not in sent[3]


@pytest.mark.parametrize(
    "provider,url,model,field_name,status,payload",
    [
        # OpenAI (with and without param)
        (
            "openai_param_unsupported",
            "https://api.example.com/v1",
            "gpt-4o",
            "reasoning_effort",
            400,
            {"error": {"message": "Unsupported parameter: 'reasoning_effort' is not supported with this model.", "type": "invalid_request_error", "param": "reasoning_effort", "code": "unsupported_parameter"}},
        ),
        (
            "openai_value_not_supported",
            "https://api.example.com/v1",
            "gpt-5-mini",
            "reasoning_effort",
            400,
            {"error": {"message": "Unsupported value: 'reasoning_effort' does not support 'none' with this model. Supported values are: 'low', 'medium', 'high'.", "type": "invalid_request_error", "param": "reasoning_effort", "code": "unsupported_value"}},
        ),
        (
            "openai_text_only_invalid_value",
            "https://api.example.com/v1",
            "gpt-5-mini",
            "reasoning_effort",
            400,
            {"error": {"message": "Invalid value for 'reasoning_effort': 'none' is not supported with this model."}},
        ),
        # Groq
        (
            "groq_backtick_model",
            "https://api.groq.example/v1",
            "llama-3",
            "reasoning_effort",
            400,
            {"error": {"message": "`reasoning_effort` is not supported with this model", "type": "invalid_request_error"}},
        ),
        (
            "groq_property_unsupported",
            "https://api.groq.example/v1",
            "llama-3",
            "reasoning_effort",
            400,
            {"error": {"message": "property 'reasoning_effort' is unsupported", "type": "invalid_request_error"}},
        ),
        (
            "groq_does_not_support_none",
            "https://api.groq.example/v1",
            "llama-3",
            "reasoning_effort",
            400,
            {"error": {"message": "'reasoning_effort' does not support 'none' with this model", "type": "invalid_request_error"}},
        ),
        # LiteLLM
        (
            "litellm_list",
            "https://gateway.example/v1",
            "gpt-4o",
            "reasoning_effort",
            400,
            {"error": {"message": "litellm.UnsupportedParamsError: openai does not support parameters: ['reasoning_effort'], for model=gpt-4o. To drop these, set `litellm.drop_params=True`."}},
        ),
        # Mistral
        (
            "mistral_unrecognized_fields",
            "https://api.mistral.example/v1",
            "mistral-small",
            "reasoning_effort",
            400,
            {"error": {"message": "Invalid request: Unrecognized field(s): reasoning_effort"}},
        ),
        (
            "mistral_extra_fields",
            "https://api.mistral.example/v1",
            "mistral-small",
            "reasoning_effort",
            400,
            {"error": {"message": "Invalid request: extra fields not permitted: 'reasoning_effort'"}},
        ),
        (
            "mistral_top_level_message",
            "https://api.mistral.example/v1",
            "mistral-small",
            "reasoning_effort",
            400,
            {"object": "error", "message": "Unknown field 'reasoning_effort' in request", "param": None},
        ),
        # vLLM
        (
            "vllm_pydantic_multiline",
            "http://127.0.0.1:18090/v1",
            "model-x",
            "chat_template_kwargs",
            400,
            {"error": {"message": "1 validation error for ChatCompletionRequest\nchat_template_kwargs\n  Extra inputs are not permitted", "type": "BadRequestError"}},
        ),
        (
            "vllm_top_level_unknown",
            "http://127.0.0.1:18090/v1",
            "model-x",
            "chat_template_kwargs",
            400,
            {"object": "error", "message": "Unknown parameter: 'chat_template_kwargs'", "type": "BadRequestError", "param": None, "code": 400},
        ),
        (
            "vllm_unsupported_for_model",
            "http://127.0.0.1:18090/v1",
            "model-x",
            "reasoning_effort",
            400,
            {"error": {"message": "Unsupported parameter 'reasoning_effort' for this model", "param": "reasoning_effort"}},
        ),
        # FastAPI
        (
            "fastapi_extra_forbidden",
            "http://127.0.0.1:18090/v1",
            "model-x",
            "chat_template_kwargs",
            422,
            {"detail": [{"type": "extra_forbidden", "loc": ["body", "chat_template_kwargs"], "msg": "Extra inputs are not permitted"}]},
        ),
        (
            "fastapi_value_error_model",
            "https://api.example.com/v1",
            "gpt-5-mini",
            "reasoning_effort",
            422,
            {"detail": [{"type": "value_error", "loc": ["body", "reasoning_effort"], "msg": "Value error, 'reasoning_effort' is not supported with this model"}]},
        ),
    ],
)
def test_real_provider_wordings_retry_and_remember(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    url: str,
    model: str,
    field_name: str,
    status: int,
    payload: dict[str, Any],
) -> None:
    del provider
    prefix = "local" if "127.0.0.1" in url else "hosted"
    client = AbortableOpenAIToolChat(model, url, label_prefix=prefix)
    raw = json.dumps(payload).encode("utf-8")

    def respond(body: dict[str, Any]) -> _FakeResp:
        if field_name in body:
            return _FakeResp(status, raw, content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    assert _say(client) == "Hello."
    assert len(sent) == 2
    assert field_name in sent[0]
    assert field_name not in sent[1]

    # Remembered on the next call.
    assert _say(client) == "Hello."
    assert len(sent) == 3
    assert field_name not in sent[2]


@pytest.mark.parametrize(
    "payload",
    [
        {"error": {"message": "model 'foo' is not supported when reasoning_effort is set"}},
        {"error": {"message": "Unsupported parameter: 'model' is not supported with reasoning_effort"}},
        {"error": {"message": "does not support parameters: ['reasoning_effort', 'max_tokens'], for model=gpt-4o"}},
    ],
)
def test_model_wording_rejecting_something_else_does_not_retry(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    client = AbortableOpenAIToolChat("gpt-4o", "https://api.example.com/v1", label_prefix="hosted")
    raw = json.dumps(payload).encode("utf-8")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(400, raw, content_type="application/json"))
    with pytest.raises(BrainError, match="HTTP 400"):
        _say(client)
    assert len(sent) == 1


def test_brain_check_reports_rejected_llm_and_ignores_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path),
        "devices": [{"device_id": "d1", "token_sha256": "a" * 64, "user": "Tester", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:18090/v1", "model": "local-m"},
        "hosted": {"url": "https://api.example.com/v1", "model": "hosted-m", "prefer": True},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
    }
    brain = HouseholdBrain(parse_config(raw))
    assert brain._hosted_llm is not None

    # Rejected local model (400) and unauthorized hosted model (401) are both reported.
    _wire(
        brain._local_llm,
        monkeypatch,
        lambda _body: _FakeResp(400, json.dumps({"error": {"message": "model not found"}}).encode(), content_type="application/json"),
    )
    _wire(
        brain._hosted_llm,
        monkeypatch,
        lambda _body: _FakeResp(401, json.dumps({"error": {"message": "bad key"}}).encode(), content_type="application/json"),
    )
    problems = brain.check()
    assert problems == ["llm: local:local-m: HTTP 400", "hosted: hosted:hosted-m: HTTP 401"]

    # Compatible after dropping a default thinking field -> no problem.
    _wire(
        brain._local_llm,
        monkeypatch,
        lambda body: _FakeResp(
            400,
            json.dumps({"error": {"message": "Unsupported parameter: 'chat_template_kwargs' is not supported with this model.", "param": "chat_template_kwargs"}}).encode(),
            content_type="application/json",
        ) if "chat_template_kwargs" in body else _FakeResp(200, _SSE_OK),
    )
    _wire(brain._hosted_llm, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert brain.check() == []

    # Unreachable endpoints (network error / timeout) do not fail --check.
    def raise_net(_parsed: Any) -> Any:
        raise OSError("network unreachable")

    def raise_timeout(_parsed: Any) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(brain._local_llm, "_open_connection", raise_net)
    monkeypatch.setattr(brain._hosted_llm, "_open_connection", raise_timeout)
    assert brain.check() == []


@pytest.mark.parametrize(
    "url,model,field_name,message",
    [
        ("https://opencode.ai/zen/go/v1", "deepseek-chat", "thinking", "Invalid request: tool_choice 'required' is not supported when thinking is set"),
        ("https://opencode.ai/zen/go/v1", "deepseek-chat", "thinking", "tool_choice required is not supported in thinking mode"),
        ("https://api.example.com/v1", "gpt-5-mini", "reasoning_effort", "tool_choice required is not supported with reasoning_effort"),
    ],
)
def test_unrelated_400_mentioning_sent_field_does_not_drop_it(
    monkeypatch: pytest.MonkeyPatch, url: str, model: str, field_name: str, message: str
) -> None:
    client = AbortableOpenAIToolChat(model, url, label_prefix="hosted")
    raw = json.dumps({"error": {"message": message}}).encode("utf-8")
    calls = 0

    def respond(_body: dict[str, Any]) -> _FakeResp:
        nonlocal calls
        calls += 1
        return _FakeResp(400, raw, content_type="application/json") if calls == 1 else _FakeResp(200, _SSE_OK)

    sent = _wire(client, monkeypatch, respond)
    with pytest.raises(BrainError, match="HTTP 400"):
        _say(client)
    assert len(sent) == 1
    assert _say(client) == "Hello."
    assert field_name in sent[1]


def test_private_capable_fqdn_gets_chat_template_kwargs_and_explicit_false_omits_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path),
        "devices": [{"device_id": "d1", "token_sha256": "a" * 64, "user": "Tester", "ceiling": "adult"}],
        "llm": {"url": "https://studio.example.ts.net/v1", "model": "qwen-local", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
    }
    brain = HouseholdBrain(parse_config(raw))
    sent = _wire(brain._local_llm, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(brain._local_llm) == "Hello."
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}

    non_private = AbortableOpenAIToolChat("m", "http://127.0.0.1:18090/v1", label_prefix="local", private_capable=False)
    sent_np = _wire(non_private, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(non_private) == "Hello."
    assert "chat_template_kwargs" not in sent_np[0]


def test_retry_keeps_remaining_must_call_within_budget_and_honors_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    from household.llm import ErrorCategory, TurnCancelled

    client = AbortableOpenAIToolChat("gpt-5-mini", "https://api.example.com/v1", label_prefix="hosted")
    timeouts: list[float | None] = []
    now = 100.0
    monkeypatch.setattr("household.llm.time.monotonic", lambda: now)

    def make_conn(respond: Callable[[dict[str, Any]], _FakeResp], sent: list[dict[str, Any]]) -> _FakeConn:
        class _TimedConn(_FakeConn):
            def request(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> None:
                timeouts.append(self.timeout)
                super().request(method, path, body, headers)

        return _TimedConn(respond, sent)

    # Case 1: retry receives only the remaining budget (2.0s -> 0.5s after 1.5s elapsed).
    sent: list[dict[str, Any]] = []

    def respond_slow(body: dict[str, Any]) -> _FakeResp:
        nonlocal now
        if "reasoning_effort" in body:
            now += 1.5
            err = {"error": {"message": "Unknown parameter: reasoning_effort", "param": "reasoning_effort"}}
            return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")
        return _FakeResp(200, _SSE_OK)

    monkeypatch.setattr(client, "_open_connection", lambda _parsed: make_conn(respond_slow, sent))
    out = "".join(v for k, v in client.chat([{"role": "user", "content": "hi"}], [], must_call_within=2.0) if k == "text")
    assert out == "Hello."
    assert len(timeouts) == 2
    assert timeouts[0] == pytest.approx(2.0)
    assert timeouts[1] == pytest.approx(0.5)

    # Case 2: budget exhausted on attempt 0 -> raises TIMEOUT without sending attempt 1 or remembering drop.
    client2 = AbortableOpenAIToolChat("gpt-5-mini", "https://api.example.com/v1", label_prefix="hosted")
    sent2: list[dict[str, Any]] = []

    def respond_exhausted(_body: dict[str, Any]) -> _FakeResp:
        nonlocal now
        now += 3.0
        err = {"error": {"message": "Unknown parameter: reasoning_effort", "param": "reasoning_effort"}}
        return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")

    monkeypatch.setattr(client2, "_open_connection", lambda _parsed: make_conn(respond_exhausted, sent2))
    with pytest.raises(BrainError, match="too slow to choose") as exc_info:
        list(client2.chat([{"role": "user", "content": "hi"}], [], must_call_within=2.0))
    assert exc_info.value.category == ErrorCategory.TIMEOUT
    assert len(sent2) == 1
    assert not client2._dropped_fields

    # Case 3: cancel during attempt 0 prevents retry and does not remember drop.
    client3 = AbortableOpenAIToolChat("gpt-5-mini", "https://api.example.com/v1", label_prefix="hosted")
    handle = CancelHandle()
    sent3: list[dict[str, Any]] = []

    def respond_cancel(_body: dict[str, Any]) -> _FakeResp:
        handle.abort()
        err = {"error": {"message": "Unknown parameter: reasoning_effort", "param": "reasoning_effort"}}
        return _FakeResp(400, json.dumps(err).encode("utf-8"), content_type="application/json")

    monkeypatch.setattr(client3, "_open_connection", lambda _parsed: _FakeConn(respond_cancel, sent3))
    with pytest.raises(TurnCancelled):
        _say(client3, cancel=handle)
    assert len(sent3) == 1
    assert not client3._dropped_fields


def test_trailing_dot_model_address_is_not_treated_as_private(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AbortableOpenAIToolChat("model-x", "http://ai./v1", label_prefix="hosted")
    sent = _wire(client, monkeypatch, lambda _body: _FakeResp(200, _SSE_OK))
    assert _say(client) == "Hello."
    assert len(sent) == 1
    assert sent[0]["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in sent[0]
