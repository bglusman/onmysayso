"""The core tells voice clients when it names an answer language other than English, and warns that private words are English only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from web_client.server import _fit_hello_ok, create_app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from household.brain import build_household_config
from household.config import parse_config


def _app(tmp_path: Path, language: str | None) -> Any:
    raw: dict[str, Any] = {
        "version": 1, "state_dir": str(tmp_path / "state"), "language": language,
        "devices": [{"device_id": "sat", "token_sha256": hashlib.sha256(b"tok").hexdigest(), "user": "Alice", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:9/v1", "model": "stub"},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
    }
    return create_app(build_household_config(parse_config(raw), host="127.0.0.1", port=8765))


async def _hello(app: Any) -> dict[str, Any]:
    """The core's answer to a device's ``hello``, over an in-process WebSocket."""
    hello = {"type": "hello", "protocol": 1, "device_id": "sat", "token": "tok", "client_kind": "satellite"}
    to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    to_app.put_nowait({"type": "websocket.connect"})
    to_app.put_nowait({"type": "websocket.receive", "text": json.dumps(hello)})
    scope = {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws", "subprotocols": [],
             "client": ("127.0.0.1", 55000)}
    task = asyncio.create_task(app(scope, to_app.get, from_app.put))
    assert (await asyncio.wait_for(from_app.get(), 5.0))["type"] == "websocket.accept"
    reply = json.loads((await asyncio.wait_for(from_app.get(), 5.0))["text"])
    to_app.put_nowait({"type": "websocket.disconnect", "code": 1000})
    await asyncio.wait_for(task, 5.0)
    return reply


@pytest.mark.parametrize(("language", "english", "warns"), [
    ("English", True, False), ("British English", True, False), ("German", False, True), (None, True, True)])
def test_hello_ok_and_the_log_follow_the_answer_language(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, language: str | None, english: bool, warns: bool
) -> None:
    caplog.set_level(logging.WARNING)
    app = _app(tmp_path, language)

    reply = asyncio.run(_hello(app))
    assert reply["type"] == "hello.ok"
    assert reply.get("english_replies") is (None if english else False)
    assert ("recognised only in English" in caplog.text) is warns


def test_trimming_hints_to_fit_keeps_the_answer_language() -> None:
    msg = m.HelloOk(1, "s1", "normal", False, False, stt_terms=["word"] * 20, english_replies=False)
    trimmed = _fit_hello_ok(msg, len(m.encode(msg).encode()) - 10)
    assert trimmed.english_replies is False and len(trimmed.stt_terms or ()) < 20
