import json
import threading
import urllib.error
import urllib.request

from ha_voice_shim.server import EMPTY, UNAVAILABLE, serve


def start(upstream):
    srv = serve("127.0.0.1", 0, upstream, "Qwen")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line]


def test_tags_lists_the_librarian_model():
    srv, base = start(lambda b: {})
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
            assert json.load(r)["models"][0]["name"] == "librarian"
    finally:
        srv.shutdown()


def test_chat_streams_one_final_ndjson_chunk_with_text():
    seen = {}

    def up(b):
        seen.update(b)
        return {"choices": [{"message": {"content": "Done."}}]}
    srv, base = start(up)
    try:
        out = post(f"{base}/api/chat", {"model": "librarian", "stream": True,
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
    up = lambda b: {"choices": [{"message": {"tool_calls": [  # noqa: E731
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
