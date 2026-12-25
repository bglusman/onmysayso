"""Router eval harness and replay (onmysayso_bench.router_eval, .replay) against the router lib."""

import json

import pytest

from onmysayso_bench import router_eval as ev
from onmysayso_router import intents
from onmysayso_router.intents import INTENTS
from onmysayso_router.route import RouteResult, decide, extract_params


class _Boom:
    name = "boom"

    def route(self, text):
        raise ConnectionRefusedError("ollama down")

def _rows(split: str) -> list[dict]:
    return [json.loads(line) for line in INTENTS.read_text().splitlines()
            if json.loads(line)["split"] == split]


def _res(skill, amb=False, params=None):
    return RouteResult(skill, {}, params or {}, amb, 10.0, 0.001)


def test_run_records_blocked_on_backend_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(ev, "make", lambda name: _Boom())
    rows = [{"text": "x", "skill": None, "kind": "open", "params": {}, "split": "test"}]
    assert ev.run("boom", rows, do_record=True) is None
    rec = [json.loads(line) for line in (tmp_path / "router.jsonl").read_text().splitlines()]
    assert rec[-1]["status"] == "blocked" and "ollama down" in rec[-1]["notes"]


def test_run_records_blocked_when_key_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert ev.run("jev_head", [], do_record=True) is None
    rec = json.loads((tmp_path / "router.jsonl").read_text().splitlines()[-1])
    assert rec["status"] == "blocked" and "OPENROUTER_API_KEY" in rec["notes"]


def test_deferred_backends_come_from_code(monkeypatch, tmp_path):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.ollaya -> blocked
    for name in ("ollaya", "openjev"):
        assert ev.run(name, [], do_record=True) is None
    rec = {json.loads(x)["backend"]: json.loads(x)["status"]
           for x in (tmp_path / "router.jsonl").read_text().splitlines()}
    assert rec == {"laya:ollaya-server": "blocked", "openjev": "blocked"}


def test_duplexjev_run_replaces_pending_row_and_blocks_when_server_down(monkeypatch, tmp_path):
    import onmysayso_providers.duplexjev as djc
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(djc, "URL", "http://127.0.0.1:9/decide")
    (tmp_path / "router.jsonl").write_text(json.dumps({"backend": "duplexjev", "status": "pending"}) + "\n")
    row = {"id": 0, "text": "turn off the kitchen lights", "skill": "ha_device", "kind": "skill",
           "params": {}, "split": "dev"}
    assert ev.run("duplexjev_head", [row], do_record=True) is None
    recs = [json.loads(x) for x in (tmp_path / "router.jsonl").read_text().splitlines()]
    assert [(r["backend"], r["status"]) for r in recs] == [("duplexjev_head", "blocked")]


def test_recording_replaces_prior_rows_for_backend(monkeypatch, tmp_path):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    ev.run("openjev", [], do_record=True)
    ev.run("openjev", [], do_record=True)
    assert len((tmp_path / "router.jsonl").read_text().splitlines()) == 1


def test_replay_reproduces_live_decisions_and_honours_new_threshold(monkeypatch, tmp_path):
    from onmysayso_bench import replay as rp

    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    rows = [
        {"id": 1, "text": "set a timer for 5 minutes", "kind": "skill", "skill": "timer",
         "params": {"duration_s": 300}},
        {"id": 2, "text": "tell me a story", "kind": "open", "skill": None, "params": {}},
        {"id": 3, "text": "turn it off", "kind": "ambiguous", "skill": None, "params": {}},
    ]
    sc = [{"timer": 0.75, "recipe": 0.1}, {"timer": 0.65, "recipe": 0.1},
          {"timer": 0.3, "recipe": 0.2}]
    live = []
    for r, s in zip(rows, sc, strict=True):
        skill, amb = decide(s)
        hint = r["kind"] == "ambiguous"
        live.append(RouteResult(skill, s, extract_params(skill, r["text"]), amb or hint, 5.0, 0.0,
                                extra={"amb_hint": hint}))
    p = rp.dump_scores("jev_api:x/y:raw", rows, {"full": live, "early60": live})
    assert p.name == "jev_api_x_y_raw.jsonl" and len(p.read_text().splitlines()) == 6
    stored = rp.load_scores(p)
    assert intents.score(*rp.replay(stored)) == intents.score(rows, live)
    _, res = rp.replay(stored, threshold=0.6)
    assert [o.skill for o in res] == ["timer", "timer", None]
    assert res[2].ambiguous  # backend hint still applies to a fall-through
    assert res[1].params == {}  # timer re-extracted for "tell me a story": no duration


def test_replay_keeps_stored_params_when_skill_unchanged():
    from onmysayso_bench import replay as rp

    d = {"text": "x", "kind": "skill", "gold_skill": "timer", "gold_params": {}, "variant": "full",
         "scores": {"timer": 0.9}, "skill": "timer", "params": {"label": "llm"},
         "amb_hint": False, "latency_ms": 1.0, "cost_usd": 0.0}
    _, res = rp.replay([d])
    assert res[0].params == {"label": "llm"}


def test_replay_recomputes_hint_from_stored_answers_for_head_arms():
    from onmysayso_bench import replay as rp

    d = {"text": "turn it off", "kind": "ambiguous", "gold_skill": None, "gold_params": {},
         "variant": "full", "scores": {"timer": 0.4, "recipe": 0.1}, "skill": None,
         "params": {}, "amb_hint": False, "latency_ms": 1.0, "cost_usd": 0.0,
         "answers": {"underspecified": 0.8}}
    _, res = rp.replay([d])
    assert res[0].ambiguous
    _, res = rp.replay([d], head_hint=False)
    assert not res[0].ambiguous


def _fake_post(captured: dict, reply: dict):
    def fake(url, body, headers=None, timeout=120.0):
        captured["url"], captured["body"] = url, body
        return reply
    return fake


def test_small_llm_nothink_sends_think_false(monkeypatch):
    from onmysayso_router import route
    from onmysayso_bench.router_eval import make

    cap: dict = {}
    out = {s: s == "timer" for s in route.SKILLS} | {
        "open_ended": False, "underspecified": False, "skill": "timer", "params": {"duration_s": 300}}
    monkeypatch.setattr(route, "_post", _fake_post(cap, {"message": {"content": json.dumps(out)}}))
    r = make("small_llm=qwen3.5:4b@nothink")
    assert r.name == "small_llm:qwen3.5:4b:think=false"
    res = r.route("set a five minute timer")
    assert cap["body"]["think"] is False and cap["body"]["model"] == "qwen3.5:4b"
    assert res.skill == "timer"


def test_small_llm_default_omits_think(monkeypatch):
    from onmysayso_router import route
    from onmysayso_bench.router_eval import make

    cap: dict = {}
    out = {s: False for s in route.SKILLS} | {
        "open_ended": True, "underspecified": False, "skill": "none", "params": {}}
    monkeypatch.setattr(route, "_post", _fake_post(cap, {"message": {"content": json.dumps(out)}}))
    r = make("small_llm=llama3.2:3b")
    assert r.name == "small_llm:llama3.2:3b"
    assert r.route("tell me a story").skill is None
    assert "think" not in cap["body"]


def test_openai_small_llm_turns_reasoning_off(monkeypatch):
    from onmysayso_router import route
    from onmysayso_bench.router_eval import make

    cap: dict = {}
    out = {s: s == "ha_device" for s in route.SKILLS} | {
        "open_ended": False, "underspecified": False, "skill": "ha_device", "params": {"action": "on"}}
    reply = {"choices": [{"message": {"content": json.dumps(out)}}]}
    monkeypatch.setattr(route, "_post", _fake_post(cap, reply))
    monkeypatch.setenv("ROUTER_OPENAI_BASE", "http://127.0.0.1:9/v1/")
    r = make("small_llm_oai=qwen4")
    res = r.route("turn on the office lights")
    assert cap["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert cap["body"]["chat_template_kwargs"]["reasoning_effort"] == "off"
    assert cap["body"]["response_format"]["json_schema"]["schema"] == r.schema
    assert res.skill == "ha_device" and r.name == "small_llm_oai:qwen4"


def test_openai_small_llm_missing_content_is_runtime_error(monkeypatch):
    from onmysayso_router import route
    from onmysayso_bench.router_eval import make

    monkeypatch.setattr(route, "_post", _fake_post({}, {"choices": []}))
    with pytest.raises(RuntimeError):
        make("small_llm_oai=qwen4").route("hi")


def test_on_machine_tags_name_and_host():
    from onmysayso_bench.local_bench import MAC_B
    from onmysayso_bench.router_eval import make, on_machine

    r = on_machine(make("small_llm=llama3.2:3b"), "mac-b")
    assert r.name == "small_llm:llama3.2:3b@mac-b" and r.machine == MAC_B
    assert on_machine(make("small_llm"), None).name == "small_llm:llama3.2:3b"


def test_make_embed_any_model():
    from onmysayso_bench.router_eval import make

    assert make("embed=embeddinggemma-2").name == "embed:embeddinggemma-2"
