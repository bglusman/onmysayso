from onmysayso_bench.local_bench import (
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
    from onmysayso_bench.local_bench import reply_body

    b = reply_body("m", "off", 256)
    assert "tools" not in b
    assert b["stream"] is True and b["max_tokens"] == 256
    assert "two sentences" in b["messages"][-1]["content"]
    assert b["chat_template_kwargs"]["enable_thinking"] is False


def test_extended_cases_keep_the_original_15_and_reach_60_turns():
    from onmysayso_bench.household_cases import CASE_SETS, turn_count
    from onmysayso_bench.eval_cases import CONVERSATIONS

    ext = CASE_SETS["extended"]
    assert turn_count(CASE_SETS["base"]) == 15
    assert turn_count(ext) >= 60
    assert all(ext[k] == v for k, v in CONVERSATIONS.items())


def test_extended_cases_have_unique_ids_known_tools_and_no_tool_turns():
    from onmysayso_bench.household_cases import EXTENDED_CONVERSATIONS

    turns = [t for c in EXTENDED_CONVERSATIONS.values() for t in c]
    names = {t["function"]["name"] for t in openai_tools()}
    assert len({cid for cid, _, _ in turns}) == len(turns)
    assert all(e is None or e["name"] in names for _, _, exp in turns for e in exp)
    assert sum(exp == [None] for _, _, exp in turns) >= 15
    assert sum(None in exp and len(exp) > 1 for _, _, exp in turns) >= 4


def test_extended_cases_grade_ideal_answers_correct():
    from onmysayso_bench.household_cases import NEW_CONVERSATIONS
    from onmysayso_bench.eval_score import grade_turn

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
    from onmysayso_bench.local_bench import wilson_ci

    lo, hi = wilson_ci(54, 60)
    assert lo < 0.9 < hi and 0.79 < lo < 0.81
    assert wilson_ci(0, 0) is None
    assert wilson_ci(10, 10)[1] == 1.0


def test_run_counts_server_errors_and_grades_them_wrong(monkeypatch):
    import urllib.error

    from onmysayso_bench import local_bench

    def boom(*_a, **_k):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(local_bench, "chat", boom)
    out = local_bench.run("http://x", "m", "off", 64, {}, convos={"c": [("t1", "hi", [None])]})
    assert out["errors"] == 1 and out["correct_rate"] == 0.0


def test_reply_probe_repeats_and_reports_p95(monkeypatch):
    from onmysayso_bench import local_bench

    monkeypatch.setattr(local_bench, "chat", lambda *_a, **_k: {"ttft_ms": 5.0, "completion_tokens": 20})
    out = local_bench.reply_probe("http://x", "m", "off", {}, runs=4)
    assert out["reply_runs"] == 4 and out["reply_total_ms_p95"] is not None


def test_stream_metrics_decode_tps_credibility_boundaries():
    # Just below token limit (7 < 8) -> None; at limit (8) -> value.
    ev_7 = [(0.0, _d(content="a")), (0.2, _d(content="b")), (0.2, {"choices": [], "usage": {"completion_tokens": 7}})]
    ev_8 = [(0.0, _d(content="a")), (0.2, _d(content="b")), (0.2, {"choices": [], "usage": {"completion_tokens": 8}})]
    assert stream_metrics(ev_7, t0=0.0)["decode_tps"] is None
    assert stream_metrics(ev_8, t0=0.0)["decode_tps"] == 35.0

    # Just below span limit (0.049 < 0.05) -> None; at limit (0.05) -> value.
    ev_fast = [(0.0, _d(content="a")), (0.049, _d(content="b")), (0.049, {"choices": [], "usage": {"completion_tokens": 11}})]
    ev_ok = [(0.0, _d(content="a")), (0.05, _d(content="b")), (0.05, {"choices": [], "usage": {"completion_tokens": 11}})]
    assert stream_metrics(ev_fast, t0=0.0)["decode_tps"] is None
    assert stream_metrics(ev_ok, t0=0.0)["decode_tps"] == 200.0


def test_stream_metrics_treats_error_object_in_200_stream_as_error():
    import pytest

    from onmysayso_bench import local_bench

    ev = [(0.1, _d(content="hi")), (0.2, {"error": {"message": "secret server error", "code": 500}})]
    with pytest.raises(ValueError, match="stream_error"):
        stream_metrics(ev, t0=0.0)

    # Through local_bench.run, an error object in a 200 stream counts in errors (not correct/missed).
    def bad_chat(*_a, **_k):
        return stream_metrics(ev, t0=0.0)

    orig_chat = local_bench.chat
    local_bench.chat = bad_chat  # type: ignore[assignment]
    try:
        out = local_bench.run("http://x", "m", "off", 64, {}, convos={"c": [("t1", "hi", [None])]})
    finally:
        local_bench.chat = orig_chat
    assert out["errors"] == 1
    assert out["correct_rate"] == 0.0
    assert "secret server error" not in str(out["error_samples"])


class _FakeHTTPResp:
    def __init__(self, lines: list[bytes], raise_after: BaseException | None = None):
        self._lines = lines
        self._raise_after = raise_after

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def __iter__(self):
        yield from self._lines
        if self._raise_after is not None:
            raise self._raise_after


def test_chat_rejects_html_plain_json_non_streaming_empty_and_cut_streams(monkeypatch):
    import json

    import pytest

    from onmysayso_bench import local_bench

    bad_payloads = [
        ("html_200", [b"<html><body><h1>502 Bad Gateway</h1></body></html>\n"]),
        ("plain_json_error", [b'{"error": {"message": "overloaded"}}\n']),
        ("non_streaming_reply", [b'{"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}\n']),
        ("empty_sse_done", [b"data: [DONE]\n"]),
        ("role_only_sse", [
            b'data: {"choices": [{"delta": {"role": "assistant"}, "finish_reason": "stop"}]}\n',
            b"data: [DONE]\n",
        ]),
        ("reasoning_only_sse", [
            b'data: {"choices": [{"delta": {"reasoning_content": "thinking"}, "finish_reason": "stop"}]}\n',
            b"data: [DONE]\n",
        ]),
        ("cut_stream", [
            b'data: {"choices": [{"delta": {"content": "hello"}}]}\n',
        ]),
        ("malformed_json_sse", [
            b"data: {not json\n",
            b"data: [DONE]\n",
        ]),
        ("bad_choices_type", [
            b'data: {"choices": "oops"}\n',
            b"data: [DONE]\n",
        ]),
        ("hollow_tool_call", [
            b'data: {"choices": [{"delta": {"tool_calls": [{}]}, "finish_reason": "stop"}]}\n',
            b"data: [DONE]\n",
        ]),
    ]
    for label, lines in bad_payloads:
        monkeypatch.setattr(local_bench.urllib.request, "urlopen", lambda *_a, _l=lines, **_k: _FakeHTTPResp(_l))
        with pytest.raises(ValueError, match="stream_error"):
            local_bench.chat("http://fake", {"model": "m"}, {})
        # Through run(), even a no-tool turn must count as an error and wrong (never correct=True).
        out = local_bench.run("http://fake", "m", "off", 64, {}, convos={"c": [("t1", "hi", [None])]})
        assert out["errors"] == 1 and out["correct_rate"] == 0.0, label

    # Valid content stream with finish_reason + [DONE] passes.
    good = [
        b'data: {"choices": [{"delta": {"content": "Done."}}]}\n',
        b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n',
        b"data: [DONE]\n",
    ]
    monkeypatch.setattr(local_bench.urllib.request, "urlopen", lambda *_a, **_k: _FakeHTTPResp(good))
    res = local_bench.chat("http://fake", {"model": "m"}, {})
    assert res["text"] == "Done."
    assert res["finish_reason"] == "stop"

    # Valid tool-call stream with finish_reason only passes.
    tool_only = [
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "set_timer", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}\n',
    ]
    monkeypatch.setattr(local_bench.urllib.request, "urlopen", lambda *_a, **_k: _FakeHTTPResp(tool_only))
    res_tc = local_bench.chat("http://fake", {"model": "m"}, {})
    assert json.loads(res_tc["tool_calls"][0]["arguments"]) == {}


def test_dropped_or_malformed_stream_is_one_error_not_end_of_stage(monkeypatch):
    import http.client

    from onmysayso_bench import local_bench

    good = [
        b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n',
        b"data: [DONE]\n",
    ]
    seq = [
        _FakeHTTPResp([b'data: {"choices": [{"delta": {"content": "half"}}]}\n'], http.client.IncompleteRead(b"x")),
        _FakeHTTPResp(good),
        _FakeHTTPResp([b"data: {broken\n"]),
        _FakeHTTPResp(good),
    ]
    idx = 0

    def fake_open(*_a, **_k):
        nonlocal idx
        r = seq[idx]
        idx += 1
        return r

    monkeypatch.setattr(local_bench.urllib.request, "urlopen", fake_open)
    out = local_bench.run(
        "http://fake", "m", "off", 64, {},
        convos={"c": [("t1", "a", [None]), ("t2", "b", [None]), ("t3", "c", [None]), ("t4", "d", [None])]},
    )
    assert out["turns"] == 4
    assert out["errors"] == 2
    assert out["correct_rate"] == 0.5

    # reply_probe also isolates dropped/malformed streams per run.
    idx = 0
    rep = local_bench.reply_probe("http://fake", "m", "off", {}, runs=4)
    assert rep["reply_runs"] == 4
    assert rep["reply_ok_runs"] == 2
    assert rep["reply_errors"] == 2
    assert rep["reply_total_ms"] is not None


def test_invalid_json_tool_call_on_no_tool_turn_grades_wrong(monkeypatch):
    from onmysayso_bench import local_bench

    monkeypatch.setattr(
        local_bench, "chat",
        lambda *_a, **_k: {
            "ttft_ms": 10.0, "decode_tps": None, "completion_tokens": 5, "text": "",
            "tool_calls": [{"name": "set_timer", "arguments": "{bad"}],
        },
    )
    out = local_bench.run("http://fake", "m", "off", 64, {}, convos={"c": [("t1", "hi", [None])]})
    assert out["invalid_json_calls"] == 1
    assert out["correct_rate"] == 0.0
    assert out["wrong_calls"] == 1


def test_wyoming_synthesize_client_rejects_empty_audio():
    import pytest
    from wyoming.audio import AudioStart, AudioStop

    from onmysayso_bench import hardware

    class _FakeClient:
        def __init__(self, _host: str, _port: int) -> None:
            self._events = [
                AudioStart(rate=16000, width=2, channels=1).event(),
                AudioStop().event(),
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def write_event(self, _ev):
            pass

        async def read_event(self):
            return self._events.pop(0) if self._events else None

    with pytest.raises(ValueError, match="empty_tts_audio"):
        hardware._wyoming_synthesize_client("127.0.0.1", 10200, "hello", client_factory=_FakeClient)
