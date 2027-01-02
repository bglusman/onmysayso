"""Capability declaration, shared wiring, disable_capabilities setting, and core capability-only checks."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from onmysayso_client.core_brain import CoreBrain, apply_capabilities
from onmysayso_client.settings import CoreConfig, core_section
from onmysayso_voice.transport import StreamSinkAdapter, StreamUrlAdapter, TransportCapabilities


class _FakeSink:
    def __init__(self, rate: int = 24000) -> None:
        self.sample_rate = rate
        self.chunks: list[bytes] = []
        self.stops = 0

    def write(self, pcm: bytes, _rate: int) -> None:
        self.chunks.append(pcm)

    def stop(self) -> None:
        self.stops += 1


class _FakeWS:
    def __init__(self, hellos: list[dict[str, Any]]) -> None:
        self._hellos = hellos
        self._q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.closed = False
        self._response = SimpleNamespace(
            history=(),
            connection=SimpleNamespace(
                transport=SimpleNamespace(get_extra_info=lambda name: ("127.0.0.1", 1234) if name == "peername" else None)
            ),
        )

    async def send_str(self, raw: str) -> None:
        msg = json.loads(raw)
        if msg.get("type") == "hello":
            self._hellos.append(msg)
            self._q.put_nowait({
                "type": "hello.ok", "protocol": 1, "session": "s-1",
                "mode": "normal", "guest": False, "child": False, "limits": {},
                "features": ["speaker_attestation"],
            })
        elif msg.get("type") == "speaker.identify":
            self._q.put_nowait({
                "type": "speaker.state", "account": msg["account"],
                "state": "identified", "reason": "identified",
            })

    async def receive(self) -> Any:
        item = await self._q.get()
        if item is None:
            return SimpleNamespace(type=aiohttp.WSMsgType.CLOSE, data=None)
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(item))

    async def close(self) -> None:
        self.closed = True
        self._q.put_nowait(None)


class _FakeSession:
    def __init__(self) -> None:
        self.hellos: list[dict[str, Any]] = []
        self.trust_env = False
        self._default_proxy = None
        self.closed = False

    async def ws_connect(self, *_a: Any, **_kw: Any) -> _FakeWS:
        return _FakeWS(self.hellos)

    async def close(self) -> None:
        self.closed = True


class _DeclaringTransport:
    def __init__(self, caps: TransportCapabilities) -> None:
        self._caps = caps

    def capabilities(self) -> TransportCapabilities:
        return self._caps


def _base_core(**extra: Any) -> dict[str, Any]:
    return {"core": {"url": "ws://127.0.0.1:1/ws", "device_id": "d1", "token_env": "T", **extra}}


def test_disable_capabilities_config_validation() -> None:
    errors: list[str] = []
    cfg = core_section(_base_core(), errors)
    assert errors == [] and cfg is not None and cfg.disable_capabilities == ()

    errors = []
    cfg = core_section(_base_core(disable_capabilities=[]), errors)
    assert errors == [] and cfg is not None and cfg.disable_capabilities == ()

    errors = []
    cfg = core_section(_base_core(disable_capabilities=["Stream", "stream"]), errors)
    assert errors == [] and cfg is not None and cfg.disable_capabilities == ("stream",)

    errors = []
    core_section(_base_core(disable_capabilities="stream"), errors)
    assert any("must be a list" in e for e in errors)

    errors = []
    core_section(_base_core(disable_capabilities=[123]), errors)
    assert any("must be a list" in e for e in errors)

    errors = []
    core_section(_base_core(disable_capabilities=["teleport"]), errors)
    assert any("unknown capability" in e and "teleport" in e for e in errors)


def test_apply_capabilities_wires_and_clears_stream_adapters() -> None:
    async def run() -> None:
        sess = _FakeSession()
        brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok", session=sess)  # type: ignore[arg-type]
        bound: list[Any] = []
        play = lambda *_a: None
        ctrl = lambda *_a: None
        try:
            url_caps = TransportCapabilities(stream=StreamUrlAdapter(play=play, control=ctrl, bind_state=bound.append))
            assert apply_capabilities(brain, url_caps) == {"audio_out": ["stream"]}
            assert brain._stream_url_play is play and brain._stream_url_control is ctrl
            assert brain._stream_player is None and bound == [brain.stream_url_state]

            sink = _FakeSink()
            assert apply_capabilities(brain, TransportCapabilities(stream=StreamSinkAdapter(sink))) == {"audio_out": ["stream"]}
            assert brain._stream_player is not None and brain._stream_url_play is None

            assert apply_capabilities(brain, TransportCapabilities()) == {}
            assert brain._stream_player is None and brain._stream_url_play is None
        finally:
            await brain.close()

    asyncio.run(run())


def test_wire_transport_declares_hello_caps_and_device_setting_removes_stream(caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        sink = _FakeSink()
        transport = _DeclaringTransport(TransportCapabilities(stream=StreamSinkAdapter(sink)))

        # Enabled by default: hello advertises stream and client is wired.
        s_on = _FakeSession()
        b_on = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok", session=s_on)  # type: ignore[arg-type]
        try:
            b_on.wire_transport(transport)  # type: ignore[arg-type]
            assert await b_on.ensure_connected("rina") is None
            assert s_on.hellos[-1]["capabilities"] == {"audio_out": ["stream"]}
            assert b_on._client_for("rina")._stream_player is not None
            b_on.unwire_transport()
            assert b_on._client_for("rina")._stream_player is None
        finally:
            await b_on.close()

        # Disabled by device setting: warning logged, hello omits stream, and handler is not wired.
        s_off = _FakeSession()
        b_off = CoreBrain(
            CoreConfig("ws://127.0.0.1:1/ws", "d1", "T", disable_capabilities=("stream",)),
            "tok",
            session=s_off,  # type: ignore[arg-type]
        )
        try:
            with caplog.at_level(logging.WARNING, logger="onmysayso_client.core_brain"):
                b_off.wire_transport(transport)  # type: ignore[arg-type]
                b_off.set_stream_sink(sink)  # direct call also cannot re-enable what the setting took away
            assert any("disable_capabilities" in r.message for r in caplog.records)
            assert await b_off.ensure_connected("rina") is None
            assert s_off.hellos[-1]["capabilities"] == {}
            assert b_off._client_for("rina")._stream_player is None
        finally:
            await b_off.close()

    asyncio.run(run())


def test_url_state_binding_is_cleared_when_stream_capability_is_disabled() -> None:
    async def run() -> None:
        bound: list[Any] = []
        transport = _DeclaringTransport(
            TransportCapabilities(
                stream=StreamUrlAdapter(play=lambda *_a: None, control=lambda *_a: None, bind_state=bound.append)
            )
        )
        brain = CoreBrain(
            CoreConfig("ws://127.0.0.1:1/ws", "d1", "T", disable_capabilities=("stream",)),
            "tok",
        )
        try:
            brain.wire_transport(transport)  # type: ignore[arg-type]
            assert bound == [None]
            assert brain._stream_url_play is None
        finally:
            await brain.close()

    asyncio.run(run())


def test_matrix_chat_and_fake_transport_declare_no_stream_capability() -> None:
    async def run() -> None:
        s_chat = _FakeSession()
        b_chat = CoreBrain(
            CoreConfig("ws://127.0.0.1:1/ws", "matrix-gw", "T"),
            "tok",
            room="!chat:example.test",
            satellite_kind="matrix_chat",
            session=s_chat,  # type: ignore[arg-type]
        )
        try:
            assert await b_chat.ensure_connected("@rina:example.test") is None
            assert s_chat.hellos[-1]["capabilities"] == {}
        finally:
            await b_chat.close()

    asyncio.run(run())


def test_wire_transport_updates_already_created_client_before_connect() -> None:
    async def run() -> None:
        sess = _FakeSession()
        brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok", session=sess)  # type: ignore[arg-type]
        try:
            client = brain._client_for("rina")
            assert client._hello_caps == {}
            brain.wire_transport(_DeclaringTransport(TransportCapabilities(stream=StreamSinkAdapter(_FakeSink()))))  # type: ignore[arg-type]
            assert client._hello_caps == {"audio_out": ["stream"]}
            assert await brain.ensure_connected("rina") is None
            assert sess.hellos[-1]["capabilities"] == {"audio_out": ["stream"]}
        finally:
            await brain.close()

    asyncio.run(run())


@pytest.mark.parametrize("marks", [True, False])
def test_a_hosted_voice_is_told_whether_the_core_marks(marks: bool) -> None:
    class Core(_FakeWS):
        async def send_str(self, raw: str) -> None:
            await super().send_str(raw)
            if marks and json.loads(raw).get("type") == "hello":
                ok = self._q.get_nowait()
                assert ok is not None
                self._q.put_nowait(ok | {"features": ["speaker_attestation", "stays_home"]})

    class Session(_FakeSession):
        async def ws_connect(self, *_a: Any, **_kw: Any) -> _FakeWS:
            return Core(self.hellos)

    async def run() -> None:
        brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok", session=Session())  # type: ignore[arg-type]
        brain.declare_hosted_voice()
        try:
            assert brain.core_marks_pieces is False  # before any hello.ok
            await brain._client_for("alice").read_mode()
            assert brain.core_marks_pieces is marks
        finally:
            await brain.close()

    asyncio.run(run())
