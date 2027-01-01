import json
import threading
import urllib.error
import urllib.request

from ha_voice_shim.allowlist import ALLOWED_TOOLS
from ha_voice_shim.server import EMPTY, UNAVAILABLE, serve


def start(upstream):
    srv = serve("127.0.0.1", 0, upstream, "Qwen")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line]


def test_tags_lists_the_sayso_model():
    srv, base = start(lambda b: {})
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
            assert json.load(r)["models"][0]["name"] == "sayso"
    finally:
        srv.shutdown()


def test_chat_streams_one_final_ndjson_chunk_with_text():
    seen = {}

    def up(b):
        seen.update(b)
        return {"choices": [{"message": {"content": "Done."}}]}
    srv, base = start(up)
    try:
        out = post(f"{base}/api/chat", {"model": "sayso", "stream": True,
                                         "messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    assert len(out) == 1 and out[0]["done"] and out[0]["message"]["content"] == "Done."
    assert seen["model"] == "Qwen"


def test_upstream_failure_becomes_a_spoken_apology():
    def up(b):
        raise TimeoutError
    srv, base = start(up)
    try:
        out = post(f"{base}/api/chat", {"stream": False, "messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    assert out[0]["message"]["content"] == UNAVAILABLE


def test_off_list_tool_call_never_leaves_the_shim():
    up = lambda b: {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "cover__HassOpenCover", "arguments": "{}"}}]}}]}
    srv, base = start(up)
    try:
        out = post(f"{base}/api/chat", {"messages": [{"role": "user", "content": "open the garage"}]})
    finally:
        srv.shutdown()
    assert "tool_calls" not in out[0]["message"]


def test_malformed_upstream_shape_becomes_the_apology():
    srv, base = start(lambda b: {"choices": "nope"})
    try:
        out = post(f"{base}/api/chat", {"messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    assert out[0]["message"]["content"] == UNAVAILABLE


def test_empty_upstream_reply_is_not_spoken_as_silence():
    srv, base = start(lambda b: {"choices": [{"message": {"content": "  "}}]})
    try:
        out = post(f"{base}/api/chat", {"messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    assert out[0]["message"]["content"] == EMPTY


def raw_post(base, body: bytes, length):
    req = urllib.request.Request(base + "/api/chat", body, {"Content-Type": "application/json", "Content-Length": length})
    try:
        urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as e:
        return e.code
    return 200


def test_bad_content_length_is_rejected_not_hung():
    srv, base = start(lambda b: {})
    try:
        assert raw_post(base, b"{}", "abc") == 400
        assert raw_post(base, b"{}", "-1") == 400
        assert raw_post(base, b"{}", "4000001") == 400
    finally:
        srv.shutdown()


def post_raw(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.headers["Content-Type"], r.read().decode()


def test_openai_endpoint_returns_a_chat_completion_and_offers_no_tools():
    seen = {}

    def up(b):
        seen.update(b)
        return {"choices": [{"message": {"content": "Hello there."}}]}
    srv, base = start(up)
    try:
        ctype, raw = post_raw(f"{base}/v1/chat/completions", {
            "model": "sayso", "tools": [{"type": "function", "function": {"name": n}} for n in ALLOWED_TOOLS],
            "messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
    finally:
        srv.shutdown()
    out = json.loads(raw)
    assert ctype == "application/json" and out["choices"][0]["message"]["content"] == "Hello there."
    assert "tools" not in seen and "no tools to change devices" in seen["messages"][0]["content"]  # none of the client's
    assert seen["messages"][-1] == {"role": "user", "content": "hi"}


def test_openai_endpoint_streams_sse_ending_in_done():
    srv, base = start(lambda b: {"choices": [{"message": {"content": "Hi."}}]})
    try:
        ctype, raw = post_raw(f"{base}/v1/chat/completions", {"stream": True,
                                                              "messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    events = [e[len("data: "):] for e in raw.strip().split("\n\n")]
    assert ctype == "text/event-stream" and events[-1] == "[DONE]"
    assert json.loads(events[0])["choices"][0]["delta"]["content"] == "Hi."


def test_openai_endpoint_upstream_failure_is_a_spoken_apology():
    def up(b):
        raise TimeoutError
    srv, base = start(up)
    try:
        _, raw = post_raw(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    assert json.loads(raw)["choices"][0]["message"]["content"] == UNAVAILABLE


def test_openai_models_lists_sayso():
    srv, base = start(lambda b: {})
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            assert json.load(r)["data"][0]["id"] == "sayso"
    finally:
        srv.shutdown()


def test_openai_endpoint_forwards_none_of_the_clients_tools_and_only_room_shim_tools(make_fast, kit):
    seen = {}

    def up(b):
        seen.update(b)
        return {"choices": [{"message": {"content": "Hello."}}]}
    fp = make_fast(kit.FakeRouter(None), memory=kit.FakeMemory())
    srv = serve("127.0.0.1", 0, up, "Qwen", fp)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        post_raw(f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions", {
            "tools": [{"type": "function", "function": {"name": n}} for n in sorted(ALLOWED_TOOLS)],
            "messages": [{"role": "user", "content": "hi"}]})
    finally:
        srv.shutdown()
    offered = {t["function"]["name"] for t in seen.get("tools", [])}
    assert offered == {"get_time", "weather"}  # no HA device tool from the request, no memory tool


def test_handler_log_message_accepts_format_keyword():
    from ha_voice_shim.server import make_handler

    cls = make_handler(lambda b: {}, "Qwen")
    handler = cls.__new__(cls)
    handler.command = "GET"
    handler.path = "/api/tags"
    handler.log_message(format="GET /api/tags")
