"""Handshake version exchange, in-memory tracking, and mismatch logging without loopback sockets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_protocol.version import BuildVersion
from web_client.server import create_app

from household.brain import build_household_config
from household.config import parse_config


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _make_app(tmp_path: Path, version: BuildVersion):
    hh_cfg = parse_config(
        {
            "version": 1,
            "state_dir": str(tmp_path / "state"),
            "turn_deadline_s": 5,
            "devices": [
                {
                    "device_id": "sat-kitchen",
                    "token_sha256": _sha("sat-tok"),
                    "gateway": True,
                    "default_mode": "normal",
                    "attested_accounts": {"acct-a": {"person": "Alice", "ceiling": "adult"}},
                }
            ],
            "llm": {"url": "http://127.0.0.1:9", "model": "m"},
            "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
        }
    )
    cfg = build_household_config(hh_cfg, version=version)
    return create_app(cfg), cfg.brain


async def _handshake(app: Any, version: BuildVersion | None = None, *, cancel_turn: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    sent: list[dict[str, Any]] = []
    await inbox.put({"type": "websocket.connect"})
    payload: dict[str, Any] = {
        "type": "hello",
        "protocol": 1,
        "device_id": "sat-kitchen",
        "token": "sat-tok",
        "client_kind": "satellite",
    }
    if version is not None:
        payload["version"] = {"commit": version.commit, **({"date": version.date} if version.date else {})}
    await inbox.put({"type": "websocket.send", "text": json.dumps(payload)})
    if not cancel_turn:
        await inbox.put({"type": "websocket.disconnect"})

    async def recv() -> dict[str, Any]:
        return await inbox.get()

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "websocket.send" and "text" in msg:
            parsed = json.loads(msg["text"])
            sent.append(parsed)
            if cancel_turn and parsed["type"] == "hello.ok":
                await inbox.put({"type": "websocket.send", "text": json.dumps({"type": "turn.start", "turn_id": "t-0", "input": "audio"})})
                await inbox.put({"type": "websocket.send", "text": json.dumps({"type": "turn.cancel", "turn_id": "t-0"})})
            elif cancel_turn and parsed["type"] == "reply.done":
                await inbox.put({"type": "websocket.disconnect"})

    scope = {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "client": ("127.0.0.1", 1234), "scheme": "ws"}
    await app(scope, recv, send)
    return sent[0], sent


def test_core_reports_version_tracks_last_heard_and_logs_only_on_mismatch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    core_ver = BuildVersion("bbbbbbb222", "2027-01-10")
    older_ver = BuildVersion("aaaaaaa111", "2026-12-31")
    app, brain = _make_app(tmp_path, core_ver)
    caplog.set_level(logging.INFO, logger="household.brain")

    async def run() -> None:
        try:
            # Matching version: remembered, no warning logged.
            hello_ok, _ = await _handshake(app, core_ver)
            assert m.parse_server(json.dumps(hello_ok)) == m.HelloOk(
                1, hello_ok["session"], "normal", True, False, limits=hello_ok["limits"], features=hello_ok["features"], version=core_ver
            )
            assert brain.device_versions() == {"sat-kitchen": core_ver}
            assert [r for r in caplog.records if "satellite version differs" in r.message] == []

            # Older version: remembered in memory (even after disconnect), logs exactly one line, does not block or speak.
            caplog.clear()
            hello_ok2, frames = await _handshake(app, older_ver, cancel_turn=True)
            assert hello_ok2["type"] == "hello.ok"
            assert brain.device_versions() == {"sat-kitchen": older_ver}
            diff_logs = [r for r in caplog.records if "satellite version differs" in r.message]
            assert len(diff_logs) == 1
            assert "sat-kitchen" in diff_logs[0].message and "aaaaaaa111" in diff_logs[0].message and "bbbbbbb222" in diff_logs[0].message
            assert not any(f["type"] == "reply.text" for f in frames)  # nothing spoken about version
            assert any(f["type"] == "reply.done" for f in frames)  # connection not blocked

            # Old satellite without version: works as before, clears stale stored version, logs no mismatch.
            caplog.clear()
            hello_ok3, _ = await _handshake(app, None)
            assert hello_ok3["type"] == "hello.ok"
            assert brain.device_versions() == {}
            assert [r for r in caplog.records if "satellite version differs" in r.message] == []
        finally:
            await brain.shutdown()

    asyncio.run(run())
