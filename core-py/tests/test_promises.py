"""Promises checked through the same gateway a live device uses. ``promises.toml`` lists them all.

A promise that is not kept is ``xfail(strict=True)``: the day it starts working this file fails, so the list gets updated.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web_client.server import create_app

from household.brain import build_household_config
from household.config import parse_config
from test_gateway_ws import _identified, _make_endpoint, _say_as, _sha, _StubHA, _StubLLM, _WSSession
from test_home_tool_ws import _make_endpoint as _make_home_endpoint
from test_home_tool_ws import _StubHomeHA, _StubHomeLLM


def _turns(tmp_path: Path, *texts: str, model_down: bool = False) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Say each text on an adult's own device: the frames of each turn, and what the model was asked."""
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)
    if model_down:
        local.stop()
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                if not isinstance(hello, dict) or hello["type"] != "hello.ok":
                    raise RuntimeError(f"setup: the device was refused: {hello}")
                for n, text in enumerate(texts):
                    await s.send({"type": "turn.start", "turn_id": f"p{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        if not model_down:
            local.stop()
        ha.stop()
    return replies, local.requests


def _completed(frames: list[Any]) -> bool:
    return any(isinstance(f, dict) and f.get("type") == "reply.done" and f.get("reason") == "complete" for f in frames)


def _timers(tmp_path: Path) -> list[int]:
    """The durations of the timers the core has stored, read from its own database."""
    found: list[int] = []
    for file in (tmp_path / "state").rglob("*"):
        if not file.is_file() or file.read_bytes()[:15] != b"SQLite format 3":
            continue
        db = sqlite3.connect(file)
        try:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'timers'").fetchone():
                found += [int(row[0]) for row in db.execute("SELECT duration_s FROM timers")]
        finally:
            db.close()
    return found


class _FakeDecisionClient:
    def __init__(self, chosen: str) -> None:
        self.chosen = chosen
        self.calls: list[tuple[str, str, str, dict[str, str]]] = []

    def choose(
        self, model: str, state: str, instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        self.calls.append((model, state, instructions, dict(options)))
        return {k: (0.98 if k == self.chosen else 0.01) for k in options}, None, 10.0


def _routed_turns(
    tmp_path: Path, *texts: str, chosen: str, model_down: bool = False
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Say each text on an adult's own device with the decision router and timer routes configured."""
    local, ha = _StubLLM(), _StubHA()
    hh_cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "decisions": {"router": "gemini-decision-2", "routes": ["timers"]},
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-secret-token"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": local.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "fake-ha-tok", "dry_run": False},
    })
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765, decision_client=_FakeDecisionClient(chosen))
    app = create_app(cfg)
    if model_down:
        local.stop()
    replies: list[list[Any]] = []

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("hh-alice", "alice-secret-token")
                if not isinstance(hello, dict) or hello["type"] != "hello.ok":
                    raise RuntimeError(f"setup: the device was refused: {hello}")
                for n, text in enumerate(texts):
                    await s.send({"type": "turn.start", "turn_id": f"p{n}", "input": "text", "text": text})
                    replies.append(await s.until("reply.done"))
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        if not model_down:
            local.stop()
        ha.stop()
    return replies, local.requests


def test_a_request_for_one_skill_does_not_ask_the_model(tmp_path: Path) -> None:
    replies, asked = _routed_turns(tmp_path, "set a timer for 5 minutes", chosen="timer_set")
    assert _completed(replies[0])
    assert _timers(tmp_path) == [300]
    assert asked == []


def test_a_timer_can_be_set_while_the_model_is_down(tmp_path: Path) -> None:
    replies, asked = _routed_turns(tmp_path, "set a timer for 5 minutes", chosen="timer_set", model_down=True)
    assert _completed(replies[0])
    assert _timers(tmp_path) == [300]
    assert asked == []


def test_every_turn_records_whether_a_model_was_asked(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    _turns(tmp_path / "main", "Start Socratic mode", "hello there", "set a timer for 5 minutes")

    game_local, game_ha = _StubLLM(), _StubHA()
    game_app, game_cfg = _make_endpoint(tmp_path / "game", game_local, game_ha)

    async def game_turns() -> None:
        await game_cfg.brain.startup()
        try:
            async with _WSSession(game_app) as s:
                await _identified(s, "@alice:example.org", room="!solo:example.org")
                await _say_as(s, "@alice:example.org", "g1", "Start solo game of questions now")
                await _say_as(s, "@alice:example.org", "g2", "Why is the sky blue?")
        finally:
            await game_cfg.brain.shutdown()

    try:
        asyncio.run(game_turns())
    finally:
        game_local.stop()
        game_ha.stop()

    llm, ha = _StubHomeLLM(), _StubHomeHA()
    app, cfg = _make_home_endpoint(tmp_path / "home", llm, ha, home_tool=True)
    llm.stop()

    async def light_turn() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-tok")
                await s.send({"type": "turn.start", "turn_id": "l1", "input": "text", "text": "turn on the kitchen light"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(light_turn())
    finally:
        ha.stop()
    routes = [json.loads(r.getMessage().removeprefix("core_turn "))["route"] for r in caplog.records
              if r.getMessage().startswith("core_turn ")]
    assert routes == [
        {"via": "direct", "tools": []},
        {"via": "model", "tools": []},
        {"via": "model", "tools": ["set_timer"]},
        {"via": "model", "tools": ["questions_game"]},
        {"via": "model", "tools": ["questions_game"]},
        {"via": "direct", "tools": ["home_assistant"]},
    ]


def test_the_timer_check_sees_a_timer_that_was_set(tmp_path: Path) -> None:
    replies, _ = _turns(tmp_path, "set a timer for 5 minutes")
    assert _completed(replies[0]) and _timers(tmp_path) == [300]


def test_a_device_with_the_wrong_token_is_refused(tmp_path: Path) -> None:
    local, ha = _StubLLM(), _StubHA()
    app, cfg = _make_endpoint(tmp_path, local, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                answer = await s.hello("hh-alice", "not-the-token")
                assert not (isinstance(answer, dict) and answer.get("type") == "hello.ok")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
    assert local.requests == []


def test_a_light_can_be_switched_while_the_model_is_down(tmp_path: Path) -> None:
    llm, ha = _StubHomeLLM(), _StubHomeHA()
    app, cfg = _make_home_endpoint(tmp_path, llm, ha, home_tool=True)
    llm.stop()

    async def case() -> None:
        await cfg.brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("hh-alice", "alice-tok")
                await s.send({"type": "turn.start", "turn_id": "l1", "input": "text", "text": "turn on the kitchen light"})
                await s.until("reply.done")
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        ha.stop()
    assert llm.requests == []
    assert [r["body"]["text"] for r in ha.conversation_requests] == ["turn on the kitchen light"]
