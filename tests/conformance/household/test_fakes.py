"""Self-tests for the in-process HTTP fakes (FakeLLM, FakeHA). Needs no core server; runs in the repo gate."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from household_fakes import FAKE_HA_TOKEN, FakeHA, FakeLLM

ALL_TOOLS = [
    {"type": "function", "function": {"name": "office_light", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "set_timer", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "remember", "parameters": {"type": "object"}}},
]


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None,
               timeout: float = 5.0) -> tuple[int, str, bytes]:
    hdrs = {"Content-Type": "application/json"} | (headers or {})
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def _get(url: str, headers: dict[str, str] | None = None, timeout: float = 5.0) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def _parse_sse(raw: bytes) -> tuple[list[dict[str, Any]], bool]:
    events: list[dict[str, Any]] = []
    saw_done = False
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            saw_done = True
            break
        events.append(json.loads(data))
    return events, saw_done


def test_fake_llm_plain_non_streaming_and_recording() -> None:
    with FakeLLM("STUB-BRAIN") as local, FakeLLM("HOSTED-STUB") as hosted:
        t0 = time.monotonic()
        status, _, raw = _post_json(
            f"{local.url}/v1/chat/completions",
            {
                "model": "stub-local",
                "stream": False,
                "messages": [{"role": "user", "content": "good morning"}],
                "tools": ALL_TOOLS,
            },
        )
        assert status == 200
        data = json.loads(raw)
        assert data["choices"][0]["message"]["content"] == "STUB-BRAIN heard: good morning"
        assert data["choices"][0]["finish_reason"] == "stop"

        assert len(local.requests) == 1
        rec = local.requests[0]
        assert rec["method"] == "POST"
        assert rec["path"] == "/v1/chat/completions"
        assert rec["time"] >= t0
        assert rec["messages"] == [{"role": "user", "content": "good morning"}]
        assert rec["tools"] == ["office_light", "set_timer", "remember"]

        local.clear()
        assert local.requests == []

        status2, _, raw2 = _post_json(
            f"{hosted.url}/v1/chat/completions",
            {"model": "stub-hosted", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert status2 == 200
        assert json.loads(raw2)["choices"][0]["message"]["content"] == "HOSTED-STUB heard: hello"


def test_fake_llm_streaming_plain() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        status, ctype, raw = _post_json(
            f"{llm.url}/v1/chat/completions",
            {"model": "stub-local", "stream": True, "messages": [{"role": "user", "content": "hello stream"}]},
        )
        assert status == 200
        assert "text/event-stream" in ctype
        events, saw_done = _parse_sse(raw)
        assert saw_done is True
        text = "".join(ev["choices"][0]["delta"].get("content") or "" for ev in events)
        assert text == "STUB-BRAIN heard: hello stream"
        assert events[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prompt,expected_tool,expected_args", [
    ("turn on the office light", "office_light", {"on": True}),
    ("Please TURN OFF the office light now", "office_light", {"on": False}),
    ("set a 2 second timer for tea", "set_timer", {"seconds": 2, "label": "tea"}),
    ("set a timer for 15 seconds", "set_timer", {"seconds": 15, "label": "tea"}),
    ("remember that the cat is named Mittens", "remember", {"fact": "the cat is named Mittens"}),
])
def test_fake_llm_tool_calls_and_second_step(
    stream: bool, prompt: str, expected_tool: str, expected_args: dict[str, Any]
) -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        # Step 1: tool advertised, no tool result yet -> tool call
        status, _, raw = _post_json(
            f"{llm.url}/v1/chat/completions",
            {
                "model": "stub-local",
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
                "tools": ALL_TOOLS,
            },
        )
        assert status == 200
        if not stream:
            ch = json.loads(raw)["choices"][0]
            assert ch["finish_reason"] == "tool_calls"
            tc = ch["message"]["tool_calls"][0]
        else:
            events, saw_done = _parse_sse(raw)
            assert saw_done is True
            assert len(events) == 1
            ch = events[0]["choices"][0]
            assert ch["finish_reason"] == "tool_calls"
            tc = ch["delta"]["tool_calls"][0]

        assert tc["type"] == "function"
        assert tc["id"]
        assert tc["function"]["name"] == expected_tool
        assert json.loads(tc["function"]["arguments"]) == expected_args

        # Step 2: tool result follows last user message -> plain text "Done." with prefix
        messages_step2 = [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": expected_tool, "arguments": tc["function"]["arguments"]},
                }],
            },
            {"role": "tool", "tool_call_id": tc["id"], "content": "ok"},
        ]
        status2, _, raw2 = _post_json(
            f"{llm.url}/v1/chat/completions",
            {"model": "stub-local", "stream": stream, "messages": messages_step2, "tools": ALL_TOOLS},
        )
        assert status2 == 200
        if not stream:
            ch2 = json.loads(raw2)["choices"][0]
            assert ch2["finish_reason"] == "stop"
            reply = ch2["message"]["content"]
        else:
            events2, saw_done2 = _parse_sse(raw2)
            assert saw_done2 is True
            reply = "".join(ev["choices"][0]["delta"].get("content") or "" for ev in events2)
        assert reply.startswith(f"STUB-BRAIN heard: {prompt}")
        assert "Done." in reply


def test_fake_llm_does_not_call_unadvertised_tool() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        status, _, raw = _post_json(
            f"{llm.url}/v1/chat/completions",
            {
                "model": "stub-local",
                "stream": False,
                "messages": [{"role": "user", "content": "turn on the office light"}],
                "tools": [],
            },
        )
        assert status == 200
        ch = json.loads(raw)["choices"][0]
        assert ch["finish_reason"] == "stop"
        assert ch["message"]["content"] == "STUB-BRAIN heard: turn on the office light"


def test_fake_llm_call_marker_calls_a_tool_that_was_not_offered() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        status, _, raw = _post_json(
            f"{llm.url}/v1/chat/completions",
            {
                "model": "stub-local",
                "stream": False,
                "messages": [{"role": "user", "content": "[call:web_search] hello"}],
                "tools": [],
            },
        )
        assert status == 200
        ch = json.loads(raw)["choices"][0]
        assert ch["finish_reason"] == "tool_calls"
        call = ch["message"]["tool_calls"][0]["function"]
        assert call["name"] == "web_search" and json.loads(call["arguments"]) == {}


def test_fake_llm_fail_returns_500() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        status, _, raw = _post_json(
            f"{llm.url}/v1/chat/completions",
            {"model": "stub-local", "messages": [{"role": "user", "content": "hello [FAIL]"}]},
        )
        assert status == 500
        assert "error" in json.loads(raw)
        assert len(llm.requests) == 1


def test_fake_llm_hang_stops_cleanly_on_shutdown() -> None:
    llm = FakeLLM("STUB-BRAIN")
    llm.start()
    try:
        req = urllib.request.Request(
            f"{llm.url}/v1/chat/completions",
            data=json.dumps({"model": "stub-local", "messages": [{"role": "user", "content": "hello [hang]"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises((TimeoutError, socket.timeout, urllib.error.URLError)):
            urllib.request.urlopen(req, timeout=0.25)
        assert len(llm.requests) == 1
    finally:
        t0 = time.monotonic()
        llm.stop()
        assert time.monotonic() - t0 < 2.0


def test_fake_llm_long_story_abort_counted() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        u = urlsplit(llm.url)
        conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port, timeout=5.0)
        payload = json.dumps({
            "model": "stub-local",
            "stream": True,
            "messages": [{"role": "user", "content": "tell me a long story"}],
        })
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        first_line = resp.readline().decode("utf-8")
        assert first_line.startswith("data:") and "word0 " in first_line
        resp.close()  # the response holds the socket's file object: close it too, or the peer never sees a disconnect
        conn.close()

        deadline = time.monotonic() + 2.0
        while llm.aborted < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert llm.aborted == 1


def test_fake_llm_unknown_path_returns_404() -> None:
    with FakeLLM("STUB-BRAIN") as llm:
        status, _, _ = _get(f"{llm.url}/v1/nope")
        assert status == 404
        status2, _, _ = _post_json(f"{llm.url}/nope", {"x": 1})
        assert status2 == 404


def test_fake_ha_auth_routes_and_recording() -> None:
    auth = {"Authorization": f"Bearer {FAKE_HA_TOKEN}"}
    with FakeHA() as ha:
        # Missing or wrong token -> 401, recorded with authorized=False
        s1, _, _ = _get(f"{ha.url}/api/states")
        s2, _, _ = _post_json(f"{ha.url}/api/services/light/turn_on", {"entity_id": "light.office_lamp"},
                              headers={"Authorization": "Bearer wrong"})
        assert s1 == 401 and s2 == 401
        assert [r["authorized"] for r in ha.requests] == [False, False]

        # Authorized routes
        ha.clear()
        assert ha.requests == []

        s_svc, _, raw_svc = _post_json(
            f"{ha.url}/api/services/light/turn_on",
            {"entity_id": "light.office_lamp"},
            headers=auth,
        )
        assert s_svc == 200 and json.loads(raw_svc) == []

        s_one, _, raw_one = _get(f"{ha.url}/api/states/light.office_lamp", headers=auth)
        assert s_one == 200
        assert json.loads(raw_one) == {"entity_id": "light.office_lamp", "state": "off", "attributes": {}}

        s_all, _, raw_all = _get(f"{ha.url}/api/states", headers=auth)
        assert s_all == 200 and json.loads(raw_all) == []

        s_tpl, ctype_tpl, raw_tpl = _post_json(f"{ha.url}/api/template", {"template": "{{ 1 }}"}, headers=auth)
        assert s_tpl == 200 and "text/plain" in ctype_tpl and raw_tpl == b"[]"

        s_404, _, _ = _get(f"{ha.url}/api/unknown", headers=auth)
        assert s_404 == 404

        assert len(ha.requests) == 5
        assert all(r["authorized"] is True for r in ha.requests)
        assert ha.requests[0]["body"] == {"entity_id": "light.office_lamp"}
