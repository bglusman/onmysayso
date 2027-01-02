"""What one model server wants besides the usual request is a setting, not code."""

from __future__ import annotations

import http.server
import json
import ssl
import sys
import threading
import urllib.parse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import HouseholdBrain
from household.config import HouseholdConfig, parse_config
from household.llm import AbortableOpenAIToolChat, CancelHandle
from household.request_log import TurnTrace

WANTS: dict[str, Any] = {"headers": {"x-session": "one"}, "body": {"reasoning_effort": None, "thinking": {"type": "disabled"}}}


def config(tmp_path: Path, part: str, **more: Any) -> HouseholdConfig:
    raw: dict[str, Any] = {
        "version": 1, "state_dir": str(tmp_path), "devices": [{"device_id": "a", "token_sha256": "a" * 64, "user": "Alex", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:1/v1", "model": "l"}, "hosted": {"url": "http://127.0.0.1:2/v1", "model": "h", "prefer": True},
        "ha": {"url": "http://127.0.0.1:3", "dry_run": True}}
    raw[part].update(more)
    return parse_config(raw)


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, Any]]]:
    seen: dict[str, Any] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            seen["headers"], seen["body"] = dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "Hello there."}}]}\n\ndata: [DONE]\n\n')

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1", seen
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("part", ["llm", "hosted"])
def test_a_server_gets_what_it_wants_and_not_what_it_refuses(tmp_path: Path, server: tuple[str, dict[str, Any]], part: str) -> None:
    url, seen = server
    cfg = config(tmp_path, part, url=url, api_key="k", **WANTS)
    brain = HouseholdBrain(cfg)
    client = brain._local_llm if part == "llm" else brain._hosted_llm
    assert client is not None
    assert "".join(v for k, v in client.chat([{"role": "user", "content": "hi"}], []) if k == "text") == "Hello there."
    assert seen["headers"]["x-session"] == "one" and seen["headers"]["Authorization"] == "Bearer k"
    assert seen["body"]["thinking"] == {"type": "disabled"} and "reasoning_effort" not in seen["body"] and seen["body"]["temperature"] == 0.3


@pytest.mark.parametrize("part", ["llm", "hosted"])
@pytest.mark.parametrize("bad, why", [
    ({"headers": {"Authorization": "x"}}, "api_key_env"), ({"headers": {"X-A": "a\nb"}}, "plain text"),
    ({"headers": []}, "object"), ({"body": {"messages": []}}, "messages"), ({"body": []}, "object")])
def test_a_mistake_in_them_is_refused(tmp_path: Path, part: str, bad: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        config(tmp_path, part, **bad)


def test_what_a_server_wants_is_not_printed_with_the_settings(tmp_path: Path) -> None:
    assert "one" not in repr(config(tmp_path, "llm", **WANTS).llm)


def test_a_saved_request_is_the_one_that_was_sent(tmp_path: Path, server: tuple[str, dict[str, Any]]) -> None:
    url, seen = server
    client = HouseholdBrain(config(tmp_path, "llm", url=url, **WANTS))._local_llm
    handle, trace = CancelHandle(), TurnTrace()
    handle.trace = trace
    list(client.chat([{"role": "user", "content": "hi"}], [], cancel=handle))
    assert json.loads(trace.calls[0].body) == seen["body"]


def test_https_model_calls_share_one_context_that_verifies_like_a_fresh_default():
    def open_to(base: str):
        client = AbortableOpenAIToolChat("m", base)
        return client._open_connection(urllib.parse.urlsplit(client.base))._context

    first, second = open_to("https://one.example.com"), open_to("https://two.example.com:8443")
    assert first is second

    fresh = ssl.create_default_context()
    assert first.check_hostname and first.verify_mode == ssl.CERT_REQUIRED
    for setting in ("check_hostname", "verify_mode", "verify_flags", "options", "protocol", "minimum_version", "maximum_version"):
        assert getattr(first, setting) == getattr(fresh, setting), setting
    assert first.cert_store_stats() == fresh.cert_store_stats()
    assert first.get_ca_certs() == fresh.get_ca_certs()
