import io
import json
import urllib.error
from pathlib import Path

import pytest

from onmysayso_providers import opencode_go as og

FIX = Path(__file__).parent / "fixtures" / "opencode_go"


def fx(name: str) -> dict:
    return json.loads((FIX / name).read_text())


def test_api_mode_per_model_family():
    assert og.api_mode("gpt-6-luna") == "responses"
    assert og.api_mode("grok-4.7") == "responses"
    assert og.api_mode("qwen3.8-max") == "anthropic_messages"
    assert og.api_mode("minimax-m4") == "anthropic_messages"
    assert og.api_mode("claude-haiku-5-5") == "chat_completions"
    assert og.api_mode("kimi-k3") == "chat_completions"


def test_build_systemone_body_matches_openrouter_shape():
    b = og.build_systemone("jev-1.14", "s", {"timer": "Is it a timer?"})
    assert b == {"model": "jev-1.14", "state": "s",
                 "questions": {"timer": {"type": "noul", "instructions": "Is it a timer?"}}}


@pytest.mark.parametrize("model,path", [("gpt-6-luna", "/responses"),
                                        ("qwen3.8-max", "/messages"),
                                        ("claude-haiku-5-5", "/chat/completions")])
def test_build_chat_path_per_mode(model, path):
    p, body = og.build_chat(model, "sys", "hi", json_schema={"type": "object"})
    assert p == path and body["model"] == model


def test_build_chat_schema_placement():
    _, r = og.build_chat("gpt-6-luna", "sys", "hi", json_schema={"type": "object"})
    assert r["text"]["format"]["type"] == "json_schema" and r["instructions"] == "sys"
    _, c = og.build_chat("claude-haiku-5-5", "sys", "hi", json_schema={"type": "object"})
    assert c["response_format"]["type"] == "json_schema"
    _, m = og.build_chat("qwen3.8-max", "sys", "hi", json_schema={"type": "object"})
    assert "schema" in m["system"] and "response_format" not in m


@pytest.mark.parametrize("name", ["systemone_jev.json", "systemone_gemini_decision.json",
                                  "systemone_luna_decision.json"])
def test_parse_systemone_fixtures(name):
    d = fx(name)
    ans = og.parse_noul_answers(d, ["timer", "open_ended"])
    assert ans["timer"] > 0.9 and ans["open_ended"] < 0.1
    u = og.parse_usage(d)
    assert u.billing_source == "go" and u.cost_usd == 0 and u.list_cost_usd > 0
    og.check_billing(u)


def test_parse_systemone_missing_answer_raises():
    with pytest.raises(og.OpenCodeGoError):
        og.parse_noul_answers({"answers": {"timer": {"type": "noul", "noul": 0.9}}},
                              ["timer", "calendar"])


@pytest.mark.parametrize("name,mode", [("chat_completions_haiku.json", "chat_completions"),
                                       ("responses_luna.json", "responses"),
                                       ("messages_qwen.json", "anthropic_messages")])
def test_parse_chat_fixtures(name, mode):
    d = fx(name)
    assert json.loads(og.parse_chat_text(mode, d)) == {"ok": True}
    u = og.parse_usage(d)
    assert u.billing_source == "go" and u.input_tokens > 0
    og.check_billing(u)


def test_billing_guard_rejects_zen_balance():
    # The Zen base (/zen/v1) accepts the same key but bills the metered balance.
    d = fx("systemone_jev.json")
    d["usage"]["opencode"]["billing_source"] = "balance"
    d["usage"]["cost"] = 0.0000118
    with pytest.raises(og.BillingSourceError):
        og.check_billing(og.parse_usage(d))


def test_billing_guard_rejects_missing_source_and_metered_cost():
    with pytest.raises(og.BillingSourceError):
        og.check_billing(og.parse_usage({"usage": {"cost": 0}}))
    d = fx("systemone_jev.json")
    d["usage"]["cost"] = 0.01
    with pytest.raises(og.BillingSourceError):
        og.check_billing(og.parse_usage(d))


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_retries_connection_reset_then_checks_billing(monkeypatch):
    calls = []
    seen = {}

    def fake(req, timeout):
        calls.append(req.full_url)
        seen.update(dict(req.header_items()))
        if len(calls) == 1:
            raise ConnectionResetError("reset by peer")
        return _Resp(json.dumps(fx("systemone_jev.json")).encode())

    monkeypatch.setattr(og.urllib.request, "urlopen", fake)
    monkeypatch.setattr(og.time, "sleep", lambda s: None)
    c = og.OpenCodeGo(key="test-key")
    ans, u, _ = c.systemone("jev-1.14", "s", {"timer": "q", "open_ended": "q"})
    assert len(calls) == 2 and calls[0] == og.GO_BASE + "/systemone"
    assert ans["timer"] == 0.99 and c.list_cost_usd == u.list_cost_usd
    assert "X-opencode-session" in seen and "User-agent" in seen


def test_client_stops_on_wrong_billing(monkeypatch):
    d = fx("systemone_jev.json")
    d["usage"]["opencode"]["billing_source"] = "balance"
    monkeypatch.setattr(og.urllib.request, "urlopen",
                        lambda req, timeout: _Resp(json.dumps(d).encode()))
    with pytest.raises(og.BillingSourceError):
        og.OpenCodeGo(key="k").systemone("jev-1.14", "s", {"timer": "q", "open_ended": "q"})


def test_client_does_not_retry_4xx(monkeypatch):
    n = []

    def fake(req, timeout):
        n.append(1)
        raise urllib.error.HTTPError(req.full_url, 401, "no", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr(og.urllib.request, "urlopen", fake)
    monkeypatch.setattr(og.time, "sleep", lambda s: None)
    with pytest.raises(og.OpenCodeGoError):
        og.OpenCodeGo(key="k").models()
    assert len(n) == 1


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    with pytest.raises(og.MissingKey):
        og.OpenCodeGo()


def test_build_choice_body_uses_choice_type_and_criteria():
    b = og.build_choice("gemini-decision-2", "s", "Which?", {"timer": "set a timer", "none": "else"})
    assert b["questions"]["choice"] == {"type": "choice", "instructions": "Which?",
                                        "criteria": {"timer": "set a timer", "none": "else"}}


def test_parse_choice_fixture_and_billing():
    d = fx("systemone_choice_gemini_decision_2.json")
    probs = og.parse_choice_answer(d, ["timer", "music", "none"])
    assert probs["timer"] > 0.9 and abs(sum(probs.values()) - 1) < 0.01
    og.check_billing(og.parse_usage(d))


def test_parse_choice_missing_option_raises():
    d = fx("systemone_choice_gemini_decision_2.json")
    with pytest.raises(og.OpenCodeGoError):
        og.parse_choice_answer(d, ["timer", "calendar"])
    with pytest.raises(og.OpenCodeGoError):
        og.parse_choice_answer({"answers": {}}, ["timer"])


def test_choose_posts_choice_body_and_parses_probabilities(monkeypatch):
    seen = {}

    def fake(req, timeout):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return _Resp(json.dumps(fx("systemone_choice_gemini_decision_2.json")).encode())

    monkeypatch.setattr(og.urllib.request, "urlopen", fake)
    c = og.OpenCodeGo(key="test-key")
    opts = {"timer": "set a timer", "music": "play music", "none": "else"}
    probs, u, ms = c.choose("gemini-decision-2", "s", "Which?", opts)
    assert seen["url"] == og.GO_BASE + "/systemone"
    assert seen["body"] == og.build_choice("gemini-decision-2", "s", "Which?", opts)
    assert probs["timer"] > 0.9 and u.billing_source == "go" and ms >= 0
    assert c.calls == 1 and c.list_cost_usd == u.list_cost_usd


def test_choose_stops_on_wrong_billing(monkeypatch):
    d = fx("systemone_choice_gemini_decision_2.json")
    d["usage"]["opencode"]["billing_source"] = "balance"
    monkeypatch.setattr(og.urllib.request, "urlopen",
                        lambda req, timeout: _Resp(json.dumps(d).encode()))
    with pytest.raises(og.BillingSourceError):
        og.OpenCodeGo(key="k").choose("gemini-decision-2", "s", "Which?", {"timer": "t"})


def test_choose_raises_on_response_without_choice(monkeypatch):
    d = fx("systemone_jev.json")
    monkeypatch.setattr(og.urllib.request, "urlopen",
                        lambda req, timeout: _Resp(json.dumps(d).encode()))
    with pytest.raises(og.OpenCodeGoError):
        og.OpenCodeGo(key="k").choose("gemini-decision-2", "s", "Which?", {"timer": "t"})


def test_choose_many_packs_all_questions_in_one_request_and_checks_billing(monkeypatch):
    seen = {}
    calls = 0
    reply = {
        "answers": {
            "change_now": {"type": "choice", "probabilities": {"now": 0.95, "later": 0.03, "none": 0.02}},
            "action": {"type": "choice", "probabilities": {"on": 0.91, "off": 0.06, "none": 0.03}},
        },
        "usage": {"input_tokens": 50, "output_tokens": 0, "cost": 0, "opencode": {"billing_source": "go", "list_cost": 0.0001}},
    }

    def fake(req, timeout):
        nonlocal calls
        calls += 1
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return _Resp(json.dumps(reply).encode())

    monkeypatch.setattr(og.urllib.request, "urlopen", fake)
    c = og.OpenCodeGo(key="test-key")
    qs = {
        "change_now": ("Now?", {"now": "Yes", "later": "Later", "none": "Unsure"}),
        "action": ("Do?", {"on": "On", "off": "Off", "none": "Unsure"}),
    }
    probs, u, ms = c.choose_many("gemini-decision-2", '{"utterance":"hi"}', qs)
    assert calls == 1
    assert seen["url"] == og.GO_BASE + "/systemone"
    assert set(seen["body"]["questions"]) == {"change_now", "action"}
    assert probs["change_now"]["now"] == 0.95 and probs["action"]["on"] == 0.91
    assert u.billing_source == "go" and ms >= 0

    # Wrong billing stops immediately.
    bad_bill = {**reply, "usage": {"cost": 0.01, "opencode": {"billing_source": "balance"}}}
    monkeypatch.setattr(og.urllib.request, "urlopen", lambda req, timeout: _Resp(json.dumps(bad_bill).encode()))
    with pytest.raises(og.BillingSourceError):
        og.OpenCodeGo(key="k").choose_many("gemini-decision-2", "s", qs)

    # Missing question or option raises OpenCodeGoError.
    missing_q = {**reply, "answers": {"change_now": reply["answers"]["change_now"]}}
    monkeypatch.setattr(og.urllib.request, "urlopen", lambda req, timeout: _Resp(json.dumps(missing_q).encode()))
    with pytest.raises(og.OpenCodeGoError):
        og.OpenCodeGo(key="k").choose_many("gemini-decision-2", "s", qs)
