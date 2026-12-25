"""The MCP client against a fake server, over both transports and both generations of the protocol."""

from __future__ import annotations

import os
import shlex
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import librarian_tools.mcp as mcp
from fake_mcp import MODERN, OLD, TOOLS, Fake, Http, command
from librarian_tools.mcp import HttpClient, McpClient, McpError, McpTimeout, RpcError, StdioClient


@pytest.fixture(params=["stdio", "stdio old", "stdio old mute", "stdio noise", "http", "http old", "http events", "http old events"])
def client(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[McpClient]:
    monkeypatch.setattr(mcp, "PROBE_S", 1.5)
    kind, *how = request.param.split()
    server = Http(Fake(modern="old" not in how), events="events" in how) if kind == "http" else None
    out: McpClient = HttpClient(server.url) if server is not None else StdioClient(command(*how), {})
    out.connect(10)
    assert out.version == (OLD if "old" in how else MODERN)
    yield out
    out.close()
    if server is not None:
        server.stop()


def test_it_lists_every_page_and_calls(client: McpClient) -> None:
    tools = client.list_tools(5)
    assert [t.name for t in tools] == [t["name"] for t in TOOLS] and tools[0].schema == TOOLS[0]["inputSchema"]
    assert client.call_tool("list_events", {"day": "today"}, 5) == mcp.McpAnswer("Dentist at 3 PM", failed=False)
    assert client.call_tool("create_event", {"title": "bad", "start": "x"}, 5) == mcp.McpAnswer("no such calendar", failed=True)
    with pytest.raises(McpError, match="more input"):
        client.call_tool("list_events", {"day": "ask"}, 5)


def test_a_slow_answer_is_given_up_in_time_and_the_next_call_works_over_http() -> None:
    server = Http(Fake())
    client = HttpClient(server.url)
    client.connect(5)
    began = time.monotonic()
    with pytest.raises(McpTimeout) as e:
        client.call_tool("slow", {}, 0.3)
    assert e.value.unsure and time.monotonic() - began < 1
    assert not client.call_tool("list_events", {"day": "x"}, 5).failed
    server.stop()


def test_a_call_ends_at_once_when_the_turn_is_over() -> None:
    client, over = StdioClient(command(), {}), threading.Event()
    client.connect(10)
    threading.Timer(0.2, over.set).start()
    began = time.monotonic()
    with pytest.raises(McpTimeout, match="given up"):
        client.call_tool("slow", {}, 30, over.is_set)
    assert time.monotonic() - began < 2
    client.close()


def test_a_server_that_dies_is_noticed_and_its_call_may_have_been_done() -> None:
    client, lost = StdioClient(command(), {}), threading.Event()
    client.on_lost = lost.set
    client.connect(10)
    with pytest.raises(McpError) as e:
        client.call_tool("crash", {}, 10)
    assert e.value.unsure and lost.wait(5)
    with pytest.raises(McpError):
        client.call_tool("list_events", {"day": "x"}, 1)
    client.close()


def test_a_server_that_reads_nothing_does_not_hold_the_caller() -> None:
    client = StdioClient([sys.executable, "-I", "-c", "import time; time.sleep(60)"], {})
    began = time.monotonic()
    with pytest.raises(McpError):
        client.connect(0.5)
    with pytest.raises(McpError):
        client.call_tool("x", {"text": "a" * 500_000}, 0.5)
    client.close()
    assert time.monotonic() - began < 6
    assert client._proc is not None and client._proc.returncode is not None  # stopped, although it ignored its closed input


def test_a_command_that_is_not_there_and_an_address_nobody_listens_on() -> None:
    with pytest.raises(McpError, match="could not be started"):
        StdioClient(["/no/such/program"], {}).connect(1)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(McpError, match="cannot be reached") as e:
        HttpClient(f"http://127.0.0.1:{port}/mcp").connect(3)
    assert not e.value.unsure


def test_a_server_that_drips_is_cut_at_the_deadline() -> None:
    """The socket's own timeout starts again with every byte."""
    with socket.create_server(("127.0.0.1", 0)) as srv:
        def drip() -> None:
            conn, _ = srv.accept()
            try:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                for _ in range(100):
                    conn.sendall(b":\n")
                    time.sleep(0.05)
            except OSError:
                return

        threading.Thread(target=drip, daemon=True).start()
        began = time.monotonic()
        with pytest.raises(McpTimeout):
            HttpClient(f"http://127.0.0.1:{srv.getsockname()[1]}/").connect(0.5)
        assert time.monotonic() - began < 2


def test_a_stream_without_a_length_is_ended_when_nobody_waits_any_more() -> None:
    ended = threading.Event()

    def drip(srv: socket.socket) -> None:
        conn, _ = srv.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        try:
            while True:
                conn.sendall(b":\n")
                time.sleep(0.02)
        except OSError:
            ended.set()
        conn.close()

    with socket.create_server(("127.0.0.1", 0)) as srv:
        threading.Thread(target=drip, args=(srv,), daemon=True).start()
        with pytest.raises(McpTimeout):
            HttpClient(f"http://127.0.0.1:{srv.getsockname()[1]}/mcp").call_tool("x", {}, 0.3)
        assert ended.wait(3)


def test_an_ended_session_is_told_whatever_its_body_says() -> None:
    fake = Fake(modern=False)
    server = Http(fake)
    client = HttpClient(server.url)
    client.connect(5)
    server.lost_session = True
    with pytest.raises(McpError, match="ended the session") as e:
        client.call_tool("list_events", {"day": "x"}, 5)
    assert not isinstance(e.value, RpcError) and not e.value.unsure
    server.stop()


def test_what_a_server_started_ends_with_it(tmp_path: Path) -> None:
    pid = tmp_path / "pid"
    script = f"sleep 60 >/dev/null 2>&1 </dev/null & echo $! > {shlex.quote(str(pid))}; exec {shlex.join(command())}"
    client = StdioClient(["/bin/sh", "-c", script], {"PATH": os.environ["PATH"]})
    client.connect(10)
    client.close()
    child, ends = int(pid.read_text()), time.monotonic() + 3
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < ends:
            os.kill(child, 0)
            time.sleep(0.02)


def test_the_token_is_sent_and_a_wrong_one_is_no_older_protocol() -> None:
    server = Http(Fake(), token="good")
    HttpClient(server.url, "good").connect(5)
    with pytest.raises(McpError, match="refused the token") as e:
        HttpClient(server.url, "bad").connect(5)
    assert "bad" not in str(e.value)
    with pytest.raises(McpError, match="wants a token"):
        HttpClient(server.url).connect(5)
    server.stop()


def test_redirects_are_not_followed() -> None:
    """The token would go along."""
    with socket.create_server(("127.0.0.1", 0)) as srv:
        def answer() -> None:
            conn, _ = srv.accept()
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:1/\r\nContent-Length: 0\r\n\r\n")
            conn.close()

        threading.Thread(target=answer, daemon=True).start()
        with pytest.raises(McpError, match="HTTP 307"):
            HttpClient(f"http://127.0.0.1:{srv.getsockname()[1]}/", "secret").connect(3)


def test_a_child_gets_only_the_environment_it_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_KEY", "secret")
    client = StdioClient(command("env"), {"CALENDAR": "x"})
    client.connect(10)
    seen = client.call_tool("list_events", {"day": "x"}, 5).text
    assert "CALENDAR" in seen and "LLM_KEY" not in seen
    client.close()


@pytest.mark.parametrize("result,text", [
    ({"content": [{"type": "resource", "resource": {"uri": "x:", "text": "inside"}}]}, "inside"),
    ({"structuredContent": {"a": 1}}, '{"a": 1}'),
    ({"content": [{"type": "text", "text": "a"}, 5, {"type": "text", "text": 6}], "structuredContent": {}}, "a"),
    ({}, ""),
    ({"content": True}, ""), ({"content": {"type": "text"}}, ""),
])
def test_the_text_of_a_result(result: dict[str, Any], text: str) -> None:
    assert mcp._text(result) == text


def test_an_error_of_the_server_keeps_its_code(client: McpClient) -> None:
    with pytest.raises(RpcError) as e:
        client._request("no/such", {}, 5)
    assert e.value.code == -32601
