"""Tests for Wyoming STT hint transmission and CoreBrain hint handoff."""

from __future__ import annotations

import json
from typing import Any

from wyoming.asr import Transcribe, Transcript

from onmysayso_client.core_brain import _CoreClient
from onmysayso_client.settings import CoreConfig
from onmysayso_client.wyoming_client import WyomingTranscriber


class _FakeWyomingClient:
    def __init__(self, text: str = "feed Pumpernickel", *, context: dict[str, Any] | None = None) -> None:
        self.events: list[Any] = []
        self._sent = False
        self._text = text
        self._context = context

    async def __aenter__(self) -> _FakeWyomingClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def write_event(self, event: Any) -> None:
        self.events.append(event)

    async def read_event(self) -> Any:
        if not self._sent:
            self._sent = True
            return Transcript(text=self._text, context=self._context).event()
        return None


async def test_wyoming_transcriber_omits_hints_when_empty() -> None:
    client = _FakeWyomingClient()
    stt = WyomingTranscriber("127.0.0.1", 10300, language="en", client_factory=lambda _h, _p: client)
    assert await stt.transcribe(b"\x00\x00" * 10) == "feed Pumpernickel"
    assert stt.hints_used is False
    req = Transcribe.from_event(client.events[0])
    assert req.language == "en"
    assert req.transcript_names is None
    assert req.transcript_terms is None
    assert req.context is None


async def test_wyoming_transcriber_tracks_hints_used_from_server_context() -> None:
    used = _FakeWyomingClient(context={"hints_used": True})
    stt = WyomingTranscriber("127.0.0.1", 10300, language="en", terms=["Pumpernickel"], client_factory=lambda _h, _p: used)
    await stt.transcribe(b"\x00\x00" * 10)
    assert stt.hints_used is True

    # set_hints clears stale hints_used.
    stt.set_hints((), ["Pumpernickel"])
    assert stt.hints_used is False

    # Server that ignores hints (no context / no hints_used) sets hints_used=False.
    ignored = _FakeWyomingClient(context=None)
    stt._client_factory = lambda _h, _p: ignored
    await stt.transcribe(b"\x00\x00" * 10)
    assert stt.hints_used is False

    # Server claiming hints_used=True when client sent NO hints still yields False.
    stt.set_hints((), ())
    bogus = _FakeWyomingClient(context={"hints_used": True})
    stt._client_factory = lambda _h, _p: bogus
    await stt.transcribe(b"\x00\x00" * 10)
    assert stt.hints_used is False


async def test_wyoming_transcriber_sends_names_terms_and_initial_prompt() -> None:
    client = _FakeWyomingClient()
    stt = WyomingTranscriber(
        "127.0.0.1",
        10300,
        language="en",
        names=["Conservatory", "conservatory"],
        terms=["Pumpernickel\n", "quokka"],
        client_factory=lambda _h, _p: client,
    )
    await stt.transcribe(b"\x00\x00" * 10)
    req = Transcribe.from_event(client.events[0])
    assert req.transcript_names == ["Conservatory"]
    assert req.transcript_terms == ["Pumpernickel", "quokka"]
    assert req.context == {"initial_prompt": "Conservatory, Pumpernickel, quokka."}
    assert stt.hints == ("Conservatory", "Pumpernickel", "quokka")

    # Replacing with empty clears hints for the next utterance.
    client2 = _FakeWyomingClient()
    stt._client_factory = lambda _h, _p: client2
    stt.set_hints((), ())
    assert stt.hints == ()
    await stt.transcribe(b"\x00\x00" * 10)
    req2 = Transcribe.from_event(client2.events[0])
    assert req2.transcript_names is None and req2.transcript_terms is None and req2.context is None


class _FakeWSMsg:
    def __init__(self, data: str) -> None:
        import aiohttp

        self.type = aiohttp.WSMsgType.TEXT
        self.data = data


class _FakeWS:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.sent: list[dict[str, Any]] = []
        self._reply = reply
        self._response = type("R", (), {"history": ()})()
        self.closed = False

    async def send_str(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def receive(self) -> _FakeWSMsg:
        return _FakeWSMsg(json.dumps(self._reply))

    async def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, ws: _FakeWS) -> None:
        self._ws = ws
        self.trust_env = False
        self._default_proxy = None

    async def ws_connect(self, *_args: Any, **_kwargs: Any) -> _FakeWS:
        return self._ws


async def test_core_client_sends_stt_host_and_applies_returned_hints() -> None:
    received: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    ws = _FakeWS({
        "type": "hello.ok",
        "protocol": 1,
        "session": "s-1",
        "mode": "normal",
        "guest": True,
        "child": False,
        "features": ["speaker_attestation"],
        "stt_names": ["conservatory"],
        "stt_terms": ["Pumpernickel"],
    })
    cfg = CoreConfig(url="wss://core.example.invalid/ws", device_id="gw", token_env="TOK")
    client = _CoreClient(
        cfg,
        "tok",
        "conservatory",
        "acct",
        lambda: _FakeSession(ws),
        stt_host="speech.local",
        on_stt_hints=lambda n, t: received.append((n, t)),
    )
    async def _ok_identify(**_kwargs: Any) -> bool:
        return True

    client._identify = _ok_identify  # type: ignore[method-assign]
    await client._connect_and_identify()
    try:
        assert ws.sent[0]["stt_host"] == "speech.local"
        assert received == [(("conservatory",), ("Pumpernickel",))]
        assert client.stt_names == ("conservatory",)
        assert client.stt_terms == ("Pumpernickel",)
    finally:
        await client.close()


async def test_core_client_reconnect_without_hints_clears_old_hints_and_wyoming_request() -> None:
    replies = [
        {
            "type": "hello.ok",
            "protocol": 1,
            "session": "s-1",
            "mode": "normal",
            "guest": False,
            "child": False,
            "features": ["speaker_attestation"],
            "stt_names": ["conservatory"],
            "stt_terms": ["PrivateWord"],
        },
        {
            "type": "hello.ok",
            "protocol": 1,
            "session": "s-2",
            "mode": "normal",
            "guest": False,
            "child": False,
            "features": ["speaker_attestation"],
        },
        {
            "type": "hello.ok",
            "protocol": 1,
            "session": "s-3",
            "mode": "normal",
            "guest": False,
            "child": False,
            "features": ["speaker_attestation"],
            "stt_names": None,
            "stt_terms": None,
        },
    ]
    w_clients: list[_FakeWyomingClient] = []

    def make_w(_h: str, _p: int) -> _FakeWyomingClient:
        c = _FakeWyomingClient()
        w_clients.append(c)
        return c

    stt = WyomingTranscriber("speech.local", 10300, language="en", client_factory=make_w)
    cfg = CoreConfig(url="wss://core.example.invalid/ws", device_id="gw", token_env="TOK")
    idx = 0

    def next_session() -> _FakeSession:
        nonlocal idx
        ws = _FakeWS(replies[idx])
        idx += 1
        return _FakeSession(ws)

    received: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def on_hints(n: tuple[str, ...], t: tuple[str, ...]) -> None:
        received.append((n, t))
        stt.set_hints(n, t)

    client = _CoreClient(cfg, "tok", "conservatory", "acct", next_session, stt_host="speech.local", on_stt_hints=on_hints)

    async def _ok_identify(**_kwargs: Any) -> bool:
        return True

    client._identify = _ok_identify  # type: ignore[method-assign]

    # First connection installs hints.
    await client._connect_and_identify()
    try:
        assert client.stt_names == ("conservatory",)
        assert client.stt_terms == ("PrivateWord",)
        assert stt.hints == ("conservatory", "PrivateWord")
        await stt.transcribe(b"\x00\x00" * 10)
        assert Transcribe.from_event(w_clients[-1].events[0]).transcript_terms == ["PrivateWord"]
    finally:
        await client.close()

    # Second connection omits hints entirely: old private words MUST be cleared.
    await client._connect_and_identify()
    try:
        assert client.stt_names == ()
        assert client.stt_terms == ()
        assert stt.hints == ()
        await stt.transcribe(b"\x00\x00" * 10)
        req = Transcribe.from_event(w_clients[-1].events[0])
        assert req.transcript_names is None and req.transcript_terms is None and req.context is None
    finally:
        await client.close()

    # Third connection sends explicit nulls after temporarily re-populating hints.
    stt.set_hints(("conservatory",), ("PrivateWord",))
    await client._connect_and_identify()
    try:
        assert client.stt_names == () and client.stt_terms == () and stt.hints == ()
        assert received == [(("conservatory",), ("PrivateWord",)), ((), ()), ((), ())]
    finally:
        await client.close()


def test_protocol_stt_host_and_hint_lists_roundtrip_and_reject_bad_hosts() -> None:
    import pytest

    from onmysayso_protocol import messages as m

    ok = m.parse_client(m.encode(m.Hello(1, "gw", "made-up-token", "satellite", stt_host="speech.local")))
    assert isinstance(ok, m.Hello) and ok.stt_host == "speech.local"
    assert "stt_host" not in m.to_dict(m.Hello(1, "gw", "made-up-token", "satellite"))

    for bad in ("user@speech.local", "speech.local/path", "speech.local?a=1", "speech local", "café.local"):
        with pytest.raises(m.ProtocolError):
            m.parse_client(json.dumps({
                "type": "hello", "protocol": 1, "device_id": "gw", "token": "made-up-token",
                "client_kind": "satellite", "capabilities": {}, "stt_host": bad,
            }))

    hok = m.HelloOk(1, "s1", "normal", True, False, stt_names=["conservatory"], stt_terms=["Pumpernickel"])
    parsed = m.parse_server(m.encode(hok))
    assert isinstance(parsed, m.HelloOk) and parsed.stt_names == ["conservatory"] and parsed.stt_terms == ["Pumpernickel"]
    bare = m.to_dict(m.HelloOk(1, "s1", "normal", True, False))
    assert "stt_names" not in bare and "stt_terms" not in bare
