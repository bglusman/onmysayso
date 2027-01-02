"""The log-only trial of a small tool-picking model: what it is shown, what it may not do, and what is written about it."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_rig as rig
from household.config import parse_config

SAID = "Would the lamp by the ficus be glowing?"
CHAT_TOOL = ("call", "home_assistant", {"request": "is the lamp on"})
SECRET_ARG = "turn off the aquarium"


def chat(body: Any) -> rig.Step:
    if body["messages"][-1]["role"] == "tool":
        return [("text", "It is on.")]
    return [CHAT_TOOL]


def lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [json.loads(r.getMessage().removeprefix("core_tool_shadow ")) for r in caplog.records
            if r.getMessage().startswith("core_tool_shadow ")]


async def until(done: Callable[[], object], seconds: float = 5.0) -> None:
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "not reached in time"
        await asyncio.sleep(0.01)


class Small:
    """The small model's server. ``hold``: it answers only once that is set."""

    def __init__(self, steps: rig.Step | tuple[int, str], *, hold: threading.Event | None = None) -> None:
        def answer(method: str, path: str, body: Any) -> Any:
            if hold is not None:
                hold.wait(10)
            return steps

        self.server = rig.Server(answer)

    @property
    def asked(self) -> list[Any]:
        return self.server.posts("/chat/completions")

    def config(self, **more: Any) -> dict[str, Any]:
        return {"url": f"{self.server.url}/v1", "model": "small", **more}


def run(tmp_path: Path, caplog: pytest.LogCaptureFixture, small: Small, *turns: tuple[str, str | None], written: int = 1,
        model: Callable[[Any], rig.Step] = chat, shadow: dict[str, Any] | None = None) -> tuple[list[str], rig.HomeAssistant]:
    caplog.set_level(logging.INFO, logger="core_py.tool_shadow")
    replies: list[str] = []
    ha = rig.HomeAssistant()

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, ha=ha, tool_shadow=shadow or small.config()) as (call, _, _):
            for text, hint in turns:
                replies.append(await call.say(text, hint, voice=True))
            await until(lambda: len(lines(caplog)) >= written)

    try:
        asyncio.run(go())
    finally:
        small.server.stop()
    return replies, ha


def test_it_is_asked_with_the_command_and_the_chat_models_tools_and_only_names_are_written(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    small = Small([CHAT_TOOL])
    chat_bodies: list[Any] = []

    def model(body: Any) -> rig.Step:
        chat_bodies.append(body)
        return chat(body)

    replies, ha = run(tmp_path, caplog, small, (SAID, None), model=model)
    [asked] = small.asked
    assert [m["role"] for m in asked["messages"]] == ["system", "user"] and asked["messages"][1]["content"] == SAID
    assert asked["tools"] == chat_bodies[0]["tools"] and asked["model"] == "small" and asked["temperature"] == 0
    assert replies == ["It is on."]
    [line] = lines(caplog)
    assert line.pop("ms") >= 0
    assert line == {"version": 1, "tools": ["home_assistant"], "abstain": False, "chat_tools": ["home_assistant"], "agree": True}
    written = " ".join(r.getMessage() for r in caplog.records if r.name == "core_py.tool_shadow")
    assert "ficus" not in written and "is the lamp on" not in written


def test_what_it_calls_is_never_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    small = Small([("call", "home_assistant", {"request": SECRET_ARG}), ("call", "self_destruct", {})])
    replies, ha = run(tmp_path, caplog, small, (SAID, None), model=lambda body: [("text", "I am not sure.")])
    assert ha.asked == [] and replies == ["I am not sure."]
    [line] = lines(caplog)
    assert line["tools"] == ["home_assistant", "unknown"] and line["chat_tools"] == [] and line["agree"] is False


def test_a_turn_it_would_leave_to_the_chat_model(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    run(tmp_path, caplog, Small([("text", "NO")]), (SAID, None), model=lambda body: [("text", "Perhaps.")])
    [line] = lines(caplog)
    assert (line["abstain"], line["tools"], line["agree"]) == (True, [], True)


def test_the_reply_does_not_wait_and_a_busy_model_is_not_asked_again(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    hold = threading.Event()
    small = Small([("text", "NO")], hold=hold)
    caplog.set_level(logging.INFO, logger="core_py.tool_shadow")
    seen: list[Any] = []

    async def go() -> None:
        async with rig.voice_call(tmp_path, chat, tool_shadow=small.config(timeout_s=30)) as (call, _, _):
            try:
                asked_at = time.monotonic()
                seen.append(await call.say(SAID, voice=True))
                assert time.monotonic() - asked_at < 2.5, "the reply waited for the small model"
                await until(lambda: small.asked)
                seen.append(lines(caplog))  # the reply is out, and the small model has not answered
                seen.append(await call.say(SAID, voice=True))
                await until(lambda: lines(caplog))
                seen.append(lines(caplog))
            finally:
                hold.set()
            await until(lambda: len(lines(caplog)) == 2)

    try:
        asyncio.run(go())
    finally:
        hold.set()
        small.server.stop()
    assert seen == ["It is on.", [], "It is on.", [{"version": 1, "busy": True}]]
    assert len(small.asked) == 1 and lines(caplog)[1]["abstain"] is True


def test_it_is_asked_only_once_the_chat_model_has_finished(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    small = Small([("text", "NO")])
    asked_meanwhile: list[int] = []

    def model(body: Any) -> rig.Step:
        time.sleep(0.2)
        asked_meanwhile.append(len(small.asked))
        return chat(body)

    run(tmp_path, caplog, small, (SAID, None), model=model)
    assert asked_meanwhile == [0, 0] and len(small.asked) == 1


def test_a_long_answer_without_a_call_is_not_waited_for(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    long = ("text", "Well, that is a lovely thing to wonder about on a quiet evening, is it not. ")
    run(tmp_path, caplog, Small([long, CHAT_TOOL]), (SAID, None))
    [line] = lines(caplog)
    assert line["abstain"] is True and line["tools"] == []


def test_a_model_that_does_not_answer_is_given_up(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    hold = threading.Event()
    small = Small([("text", "NO")], hold=hold)
    try:
        run(tmp_path, caplog, small, (SAID, None), shadow=small.config(timeout_s=0.2))
    finally:
        hold.set()
    [line] = lines(caplog)
    assert line["error"] == "timeout" and line["tools"] is None and line["abstain"] is None and line["agree"] is None


def test_a_model_that_goes_on_and_on_is_given_up_too(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    stop = threading.Event()

    class Trickle(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for _ in range(200):  # never silent for as long as the timeout
                    self.wfile.write(b": working\n\n")
                    if stop.wait(0.05):
                        break
            except OSError:
                return  # given up, which is what is wanted

    server = ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    small = Small([("text", "NO")])
    try:
        run(tmp_path, caplog, small, (SAID, None),
            shadow={"url": f"http://127.0.0.1:{server.server_address[1]}/v1", "model": "small", "timeout_s": 0.3})
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
    [line] = lines(caplog)
    assert line["error"] == "timeout" and line["ms"] < 3000


def test_a_broken_model_changes_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    replies, _ = run(tmp_path, caplog, Small((500, "broken")), (SAID, None))
    assert replies == ["It is on."] and lines(caplog)[0]["error"] == "server"


def test_an_answer_of_the_wrong_shape_ends_in_a_line_too(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    run(tmp_path, caplog, Small((200, '{"choices": ["odd"]}')), (SAID, None))
    assert lines(caplog)[0]["error"] == "AttributeError"


def test_closing_does_not_wait_for_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    hold = threading.Event()
    small = Small([("text", "NO")], hold=hold)
    caplog.set_level(logging.INFO, logger="core_py.tool_shadow")

    async def go() -> None:
        async with rig.voice_call(tmp_path, chat, tool_shadow=small.config(timeout_s=30)) as (call, _, _):
            await call.say(SAID, voice=True)
            await until(lambda: small.asked)

    try:
        asyncio.run(go())
        assert not [t for t in threading.enumerate() if t.name == "tool-shadow"]
    finally:
        hold.set()
        small.server.stop()


def test_it_sees_nothing_off_the_record_and_nothing_that_code_answered(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    small = Small([("text", "NO")])
    run(tmp_path, caplog, small, ("Is the secret lamp glowing?", "off_the_record"), ("Turn off the office lights.", None),
        (SAID, None))
    assert [b["messages"][-1]["content"] for b in small.asked] == [SAID]
    assert len(lines(caplog)) == 1


BASE = {"version": 1, "state_dir": "state", "devices": [], "llm": {"url": "http://127.0.0.1:1/v1", "model": "m"},
        "ha": {"url": "http://127.0.0.1:1", "token": "t"}}


def test_it_is_off_unless_set() -> None:
    assert parse_config(BASE, environ={}).tool_shadow is None


@pytest.mark.parametrize("more", [
    {"url": "https://api.example.com/v1"}, {"url": "http://8.8.8.8:8080/v1"}, {"url": "http://user:pw@192.168.0.2/v1"},
    {"url": "http://192.168.0.2/v1", "private_capable": True}, {"url": "https://api.example.com/v1", "private_capable": True},
    {"url": ""}, {"url": "http://192.168.0.2/v1", "timeout_s": 0},
])
def test_only_a_server_on_the_house_network_is_taken(more: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="tool_shadow"):
        parse_config({**BASE, "tool_shadow": {"model": "small", **more}}, environ={})


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/v1", "http://192.168.0.2:8080/v1", "http://box.local:8080/v1"])
def test_a_server_at_home_is_taken(url: str) -> None:
    cfg = parse_config({**BASE, "tool_shadow": {"url": url, "model": "small"}}, environ={})
    assert cfg.tool_shadow is not None and cfg.tool_shadow.url == url and cfg.tool_shadow.timeout_s == 10.0
