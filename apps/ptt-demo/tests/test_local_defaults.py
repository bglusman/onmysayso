"""Local defaults: Qwen 4 on the main model server, then the second model server,
then Ollama on this computer (dev-only) as automatic fallbacks."""

import pytest

from ptt_demo import backends as b
from ptt_demo.__main__ import parse
from onmysayso_router.route import RouteResult


def test_defaults_point_at_studio_a_omlx_then_b_then_ollama(monkeypatch):
    monkeypatch.delenv("STUDIO_LLM_URL", raising=False)
    monkeypatch.delenv("STUDIO_B_LLM_URL", raising=False)
    a = parse([])
    assert (a.local_llm_base, a.local_llm_model) == ("http://127.0.0.1:18090", "Qwen4-35B-A3B-4bit")
    assert (a.studio_b_base, a.studio_b_model) == ("", "Qwen4-35B-A3B-oQ4e-mtp")
    assert a.local_llm_fallback_model == "qwen3.8:27b-q4_K_M"
    assert (a.local_router_base, a.local_router_model) == ("http://127.0.0.1:18090", "Qwen4-35B-A3B-4bit")
    assert a.local_router_fallback_model == "llama3.2:3b"
    assert a.stt_size == "1.7b"
    assert parse(["--stt-size", "0.6b"]).stt_size == "0.6b"


class Tokens:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, 0

    def stream(self, text):
        self.calls += 1
        if self.fail:
            raise ConnectionError("studio down")
        yield from ["hi ", "there"]


def test_llm_falls_back_to_ollama_when_studio_unreachable():
    studio, ollama = Tokens("local:qwen4"), Tokens("local:qwen3.8")
    f = b.FallbackLLM(studio, ollama, reachable=lambda: False)
    assert list(f.stream("x")) == ["hi ", "there"]
    assert (studio.calls, ollama.calls) == (0, 1) and f.name == "local:qwen3.8"


def test_llm_falls_back_when_studio_errors_before_first_token():
    studio, ollama = Tokens("local:qwen4", fail=True), Tokens("local:qwen3.8")
    f = b.FallbackLLM(studio, ollama, reachable=lambda: True)
    assert list(f.stream("x")) == ["hi ", "there"] and ollama.calls == 1


def test_llm_uses_studio_when_up():
    studio, ollama = Tokens("local:qwen4"), Tokens("local:qwen3.8")
    f = b.FallbackLLM(studio, ollama, reachable=lambda: True)
    assert list(f.stream("x")) == ["hi ", "there"]
    assert (studio.calls, ollama.calls) == (1, 0) and f.name == "local:qwen4"


class R:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, 0

    def route(self, text):
        self.calls += 1
        if self.fail:
            raise RuntimeError("POST failed")
        return RouteResult("timer", {"timer": 1.0}, {}, False, 1)


@pytest.mark.parametrize("up,fail,want", [(False, False, (0, 1)), (True, True, (1, 1)), (True, False, (1, 0))])
def test_router_falls_back_to_llama32(up, fail, want):
    q4, l3 = R("qwen4", fail), R("llama3.2")
    f = b.FallbackRouter(q4, l3, reachable=lambda: up)
    assert f.route("set a timer").skill == "timer"
    assert (q4.calls, l3.calls) == want


def test_studio_requests_carry_the_key_from_env_only(monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "k-test")
    llm = b.LocalLLM("Qwen4-35B-A3B-4bit", "http://192.0.2.10:18090", api_key=b.studio_key())
    assert llm.headers()["Authorization"] == "Bearer k-test" and not llm.ollama
    monkeypatch.delenv("OMLX_API_KEY")
    assert "Authorization" not in b.LocalLLM("m", "http://x:1", api_key=b.studio_key()).headers()


def test_reachable_is_false_for_a_closed_port():
    assert b.tcp_reachable("http://127.0.0.1:9", timeout=0.2) is False


def test_llm_chain_is_studio_a_then_studio_b_then_ollama(monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "k-test")
    up = {"192.0.2.10": False, "192.0.2.11": True}
    monkeypatch.setattr(b, "tcp_reachable", lambda u, timeout=1.0: next(v for h, v in up.items() if h in u))
    c = b.make_local_llm("Qwen4-35B-A3B-4bit", "http://192.0.2.10:18090", "qwen3.8:27b-q4_K_M",
                         backup=("http://192.0.2.11:18090", "Qwen4-35B-A3B-oQ4e-mtp"))
    a_, rest = c.primary, c.fallback
    assert (a_.base, a_.model, a_.headers()["Authorization"]) == ("http://192.0.2.10:18090", "Qwen4-35B-A3B-4bit",
                                                                   "Bearer k-test")
    assert (rest.primary.base, rest.primary.model) == ("http://192.0.2.11:18090", "Qwen4-35B-A3B-oQ4e-mtp")
    assert rest.fallback.ollama and rest.fallback.model == "qwen3.8:27b-q4_K_M"
    assert c.reachable() is False and rest.reachable() is True


def test_no_studio_b_backup_goes_straight_to_ollama():
    c = b.make_local_llm("Qwen4-35B-A3B-4bit", "http://192.0.2.10:18090", "qwen3.8:27b-q4_K_M", backup=("", "m"))
    assert c.fallback.ollama


def test_router_and_tool_chat_chains_include_studio_b():
    from onmysayso_tools.agent import make_local_tool_chat
    bk = ("http://192.0.2.11:18090", "Qwen4-35B-A3B-oQ4e-mtp")
    r = b.make_local_router("Qwen4-35B-A3B-4bit", "http://192.0.2.10:18090", "llama3.2:3b", backup=bk)
    assert r.primary.base == "http://192.0.2.10:18090/v1" and r.fallback.primary.base == bk[0] + "/v1"
    assert r.fallback.fallback.model == "llama3.2:3b"
    t = make_local_tool_chat("Qwen4-35B-A3B-4bit", "http://192.0.2.10:18090", "qwen3.8:27b-q4_K_M", backup=bk)
    assert (t.primary.base, t.fallback.primary.base, t.fallback.fallback.model) == (
        "http://192.0.2.10:18090", bk[0], "qwen3.8:27b-q4_K_M")
