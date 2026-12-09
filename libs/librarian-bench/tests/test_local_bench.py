from librarian_bench.local_bench import (
    MACHINES,
    auth_headers,
    openai_tools,
    over_cap,
    parse_calls,
    reasoning_body,
    stream_metrics,
)


def _d(**delta):
    return {"choices": [{"delta": delta}]}


def test_openai_tools_wraps_every_declaration():
    tools = openai_tools()
    assert [t["function"]["name"] for t in tools] == ["set_timer", "set_light", "get_weather", "add_to_list"]
    assert all(t["type"] == "function" for t in tools)


def test_stream_metrics_ttft_and_decode_rate_use_usage_tokens():
    ev = [(1.0, _d(role="assistant")), (1.2, _d(content="Hi")), (2.2, _d(content=" there")),
          (2.3, {"choices": [], "usage": {"completion_tokens": 11}})]
    m = stream_metrics(ev, t0=1.0)
    assert m["ttft_ms"] == 200.0
    assert m["decode_tps"] == 10.0
    assert m["text"] == "Hi there"


def test_stream_metrics_counts_reasoning_and_joins_tool_call_fragments():
    ev = [(0.1, _d(reasoning_content="hmm")),
          (0.2, _d(tool_calls=[{"index": 0, "function": {"name": "set_timer", "arguments": '{"duration_'}}])),
          (0.3, _d(tool_calls=[{"index": 0, "function": {"arguments": 'seconds": 600}'}}]))]
    m = stream_metrics(ev, t0=0.0)
    assert m["reasoning_chars"] == 3
    assert m["tool_calls"] == [{"name": "set_timer", "arguments": '{"duration_seconds": 600}'}]


def test_stream_metrics_empty_stream_has_no_ttft():
    assert stream_metrics([], t0=0.0)["ttft_ms"] is None


def test_parse_calls_counts_invalid_json():
    calls, bad = parse_calls([{"name": "a", "arguments": "{bad"}, {"name": "b", "arguments": "[]"},
                              {"name": "c", "arguments": ""}])
    assert calls == [{"name": "c", "args": {}}]
    assert bad == 2


def test_over_cap_counts_turns_at_or_above_cap():
    assert over_cap([10, 1024, 2000, 1023], 1024) == 2


def test_reasoning_body_off_disables_thinking():
    b = reasoning_body("off")
    assert b["reasoning_effort"] == "off"
    assert b["chat_template_kwargs"]["enable_thinking"] is False
    assert b["think"] is False and b["thinking"] == {"type": "disabled"}


def test_machines_describe_the_examples_and_local_records_this_host():
    assert MACHINES["mac-a"]["chip"] == "a Mac with 96 GB"
    assert MACHINES["mac-b"]["ram_gb"] == 64.0
    assert MACHINES["local"] is None


def test_auth_headers_reads_key_from_named_env_var(monkeypatch):
    monkeypatch.setenv("BENCH_KEY", "k")
    assert auth_headers("BENCH_KEY") == {"Content-Type": "application/json", "Authorization": "Bearer k"}
    assert auth_headers(None) == {"Content-Type": "application/json"}


def test_reasoning_body_on_leaves_ds4_switch_unset():
    assert "think" not in reasoning_body("low")


def test_reasoning_body_ds4_style_sends_only_fields_ds4_accepts():
    assert reasoning_body("off", "ds4") == {"think": False, "thinking": {"type": "disabled"}}


def test_reply_body_has_no_tools_and_asks_for_two_sentences():
    from librarian_bench.local_bench import reply_body

    b = reply_body("m", "off", 256)
    assert "tools" not in b
    assert b["stream"] is True and b["max_tokens"] == 256
    assert "two sentences" in b["messages"][-1]["content"]
    assert b["chat_template_kwargs"]["enable_thinking"] is False


def test_extended_cases_keep_the_original_15_and_reach_60_turns():
    from librarian_bench.household_cases import CASE_SETS, turn_count
    from librarian_bench.eval_cases import CONVERSATIONS

    ext = CASE_SETS["extended"]
    assert turn_count(CASE_SETS["base"]) == 15
    assert turn_count(ext) >= 60
    assert all(ext[k] == v for k, v in CONVERSATIONS.items())


def test_extended_cases_have_unique_ids_known_tools_and_no_tool_turns():
    from librarian_bench.household_cases import EXTENDED_CONVERSATIONS

    turns = [t for c in EXTENDED_CONVERSATIONS.values() for t in c]
    names = {t["function"]["name"] for t in openai_tools()}
    assert len({cid for cid, _, _ in turns}) == len(turns)
    assert all(e is None or e["name"] in names for _, _, exp in turns for e in exp)
    assert sum(exp == [None] for _, _, exp in turns) >= 15
    assert sum(None in exp and len(exp) > 1 for _, _, exp in turns) >= 4


def test_extended_cases_grade_ideal_answers_correct():
    from librarian_bench.household_cases import NEW_CONVERSATIONS
    from librarian_bench.eval_score import grade_turn

    ideal = {"x1t2": {"duration_seconds": 2100}, "x4t2": {"list_name": "to-do", "items": ["call the plumber"]},
             "x5t2": {"location": "Denver", "day": "tomorrow"}, "x2t2": {"day": "today"},
             "x9t1": {"duration_seconds": 1800, "label": "screen time"}}
    turns = {cid: exp for c in NEW_CONVERSATIONS.values() for cid, _, exp in c}
    for cid, args in ideal.items():
        name = next(e["name"] for e in turns[cid] if e)
        assert grade_turn([{"name": name, "args": args}], turns[cid])["correct"], cid
    assert grade_turn([], turns["x6t1"])["correct"]
    assert grade_turn([{"name": "set_timer", "args": {"duration_seconds": 60}}], turns["x7t1"])["wrong_call"]


def test_wilson_ci_brackets_the_rate():
    from librarian_bench.local_bench import wilson_ci

    lo, hi = wilson_ci(54, 60)
    assert lo < 0.9 < hi and 0.79 < lo < 0.81
    assert wilson_ci(0, 0) is None
    assert wilson_ci(10, 10)[1] == 1.0


def test_run_counts_server_errors_and_grades_them_wrong(monkeypatch):
    import urllib.error

    from librarian_bench import local_bench

    def boom(*_a, **_k):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(local_bench, "chat", boom)
    out = local_bench.run("http://x", "m", "off", 64, {}, convos={"c": [("t1", "hi", [None])]})
    assert out["errors"] == 1 and out["correct_rate"] == 0.0


def test_reply_probe_repeats_and_reports_p95(monkeypatch):
    from librarian_bench import local_bench

    monkeypatch.setattr(local_bench, "chat", lambda *_a, **_k: {"ttft_ms": 5.0, "completion_tokens": 20})
    out = local_bench.reply_probe("http://x", "m", "off", {}, runs=4)
    assert out["reply_runs"] == 4 and out["reply_total_ms_p95"] is not None
