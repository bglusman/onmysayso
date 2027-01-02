"""Tests that CoreBrain sends its version in hello and tolerates missing/bad core versions."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import aiohttp
import pytest
from onmysayso_protocol import messages as m
from onmysayso_protocol.version import BuildVersion

from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.settings import CoreConfig

TOKEN = "not-a-token"


class _FakeMsg:
    def __init__(self, data: str) -> None:
        self.type = aiohttp.WSMsgType.TEXT
        self.data = data


class _FakeWS:
    def __init__(self, hello_ok: dict[str, Any]) -> None:
        self.closed = False
        self.sent: list[dict[str, Any]] = []
        self._inbox: asyncio.Queue[_FakeMsg] = asyncio.Queue()
        self._hello_ok = hello_ok
        conn = type("C", (), {"transport": type("T", (), {"get_extra_info": lambda _s, _k: ("127.0.0.1", 8765)})()})()
        self._response = type("R", (), {"history": (), "connection": conn})()

    async def send_str(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg["type"] == "hello":
            self._inbox.put_nowait(_FakeMsg(json.dumps(self._hello_ok)))
        elif msg["type"] == "speaker.identify":
            self._inbox.put_nowait(
                _FakeMsg(json.dumps({"type": "speaker.state", "account": msg["account"], "state": "identified", "reason": "identified"}))
            )

    async def receive(self) -> _FakeMsg:
        return await self._inbox.get()

    async def close(self) -> None:
        self.closed = True


class _FakeSession:
    trust_env = False
    _default_proxy = None
    closed = False

    def __init__(self, hello_ok: dict[str, Any]) -> None:
        self.ws = _FakeWS(hello_ok)

    async def ws_connect(self, _url: str, **_kw: Any) -> _FakeWS:
        return self.ws


def _cfg() -> CoreConfig:
    return CoreConfig(url="ws://127.0.0.1:8765/ws", device_id="sat-one", token_env="TOK", voice_check="off")


def test_core_brain_sends_version_and_reads_core_version() -> None:
    sat_ver = BuildVersion("aaaaaaa111", "2026-12-30")
    core_ver = BuildVersion("bbbbbbb222", "2026-12-31")
    sess = _FakeSession(
        {
            "type": "hello.ok",
            "protocol": 1,
            "session": "s-1",
            "mode": "normal",
            "guest": True,
            "child": False,
            "features": ["speaker_attestation", "voice_session", "smoke_check"],
            "version": {"commit": core_ver.commit, "date": core_ver.date},
        }
    )
    brain = CoreBrain(_cfg(), TOKEN, room="kitchen", session=sess, version=sat_ver)  # type: ignore[arg-type]

    async def run() -> None:
        await brain.ensure_connected("acct-one")
        await brain.close()

    asyncio.run(run())
    hello = m.parse_client(json.dumps(sess.ws.sent[0]))
    assert isinstance(hello, m.Hello) and hello.version == sat_ver
    assert brain.core_version == core_ver


def test_core_brain_works_with_old_core_without_version_or_bad_version() -> None:
    for extra in ({}, {"version": "not-an-object"}, {"version": {"commit": "bad"}}):
        sess = _FakeSession(
            {
                "type": "hello.ok",
                "protocol": 1,
                "session": "s-1",
                "mode": "normal",
                "guest": True,
                "child": False,
                "features": ["speaker_attestation", "voice_session", "smoke_check"],
                **extra,
            }
        )
        brain = CoreBrain(_cfg(), TOKEN, room="kitchen", session=sess, version=BuildVersion("aaaaaaa111", "2026-12-30"))  # type: ignore[arg-type]

        async def run(b: CoreBrain = brain) -> None:
            await b.ensure_connected("acct-one")
            await b.close()

        asyncio.run(run())
        assert brain.core_version is None


@pytest.mark.parametrize("mode", ["off_the_record", "private", "normal"])
def test_core_brain_hears_that_this_device_is_set_off_the_record(mode: str) -> None:
    sess = _FakeSession({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": mode, "guest": True, "child": False,
                         "features": ["speaker_attestation", "voice_session", "smoke_check"]})
    brain = CoreBrain(_cfg(), TOKEN, room="kitchen", session=sess)  # type: ignore[arg-type]

    async def run() -> None:
        await brain.ensure_connected("acct-one")
        await brain.close()

    asyncio.run(run())
    assert brain.keeps_no_sound is (mode == "off_the_record")


def _hello_ok(mode: str) -> dict[str, Any]:
    return {"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": mode, "guest": True, "child": False,
            "features": ["speaker_attestation", "voice_session", "smoke_check"]}


@pytest.mark.parametrize("mode", ["off_the_record", "normal"])
def test_no_sound_is_kept_until_the_core_has_said_how_this_device_is_set(mode: str) -> None:
    sess = _FakeSession(_hello_ok(mode))
    brain = CoreBrain(_cfg(), TOKEN, room="kitchen", session=sess)  # type: ignore[arg-type]
    assert brain.keeps_no_sound, "before hello nothing is known, so nothing is recorded"

    async def run() -> None:
        await brain.learn_device_mode()  # no account and no turn: only hello
        await brain.close()

    asyncio.run(run())
    assert brain.keeps_no_sound is (mode == "off_the_record")
    [hello] = sess.ws.sent
    assert hello["type"] == "hello" and hello["smoke"] is True, "nothing meant for the room is delivered to this look"
