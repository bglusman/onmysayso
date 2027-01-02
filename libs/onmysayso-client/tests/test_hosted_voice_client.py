"""The client side of hosted voices: the ``[hosted_voice]`` section, and the permit told what the core marked."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_client.core_brain import CoreBrain, _CoreClient
from onmysayso_client.settings import ConfigError, CoreConfig, hosted_voice_section, local_voice, spoken_voice
from onmysayso_protocol import messages as m
from onmysayso_voice.hosted_tts import SpokenVoice
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.transport.fake import StubSynthesizer
from onmysayso_voice.transport.types import KeptHomeLine, VoicePermit
sys.path.append(str(Path(__file__).resolve().parent))
from test_client_capabilities import _FakeSession, _FakeWS

CORE = {"url": "ws://127.0.0.1:1/ws", "device_id": "d1", "token_env": "T"}


@pytest.mark.parametrize("raw,hosted,wanted", [
    ({}, True, None), ({"tts": {"voice": "x"}}, True, None), ({}, False, "[tts] host is required"),
    ({"tts": {"port": 1}}, True, "[tts] host is required"),
])
def test_the_local_voice_may_be_left_out_only_beside_a_hosted_one(raw: dict[str, Any], hosted: bool, wanted: str | None) -> None:
    errors: list[str] = []
    cfg = hosted_voice_section({"core": CORE, "hosted_voice": {"provider": "openai"}}, errors) if hosted else None
    got = local_voice(raw, cfg, errors)
    if wanted is None:
        assert got[0] is None and not errors, errors
    else:
        assert wanted in errors, errors


def test_no_section_leaves_the_local_voice_alone() -> None:
    errors: list[str] = []
    local = StubSynthesizer()
    assert hosted_voice_section({"core": CORE}, errors) is None and errors == []
    assert spoken_voice(local, None, {"ELEVENLABS_API_KEY": "k", "OPENAI_API_KEY": "k"}) is local


def test_a_chosen_provider_takes_its_key_from_the_environment_only() -> None:
    errors: list[str] = []
    cfg = hosted_voice_section({"core": CORE, "hosted_voice": {"provider": "openai", "voice": "marin"}}, errors)
    assert errors == [] and cfg is not None and (cfg.key_env, cfg.voice, cfg.timeout_s) == ("OPENAI_API_KEY", "marin", 5.0)
    assert isinstance(spoken_voice(StubSynthesizer(), cfg, {"OPENAI_API_KEY": "k"}), SpokenVoice)
    with pytest.raises(ConfigError, match="set OPENAI_API_KEY"):
        spoken_voice(StubSynthesizer(), cfg, {})


@pytest.mark.parametrize("raw,complaint", [
    ({"core": CORE, "hosted_voice": {}}, "provider must be one of"),
    ({"core": CORE, "hosted_voice": {"provider": "acme"}}, "provider must be one of"),
    ({"core": CORE, "hosted_voice": {"provider": "openai", "api_key": "sk-x"}}, "must not appear in config"),
    ({"core": CORE, "hosted_voice": {"provider": "openai", "speed": 2}}, "unknown key"),
    ({"core": CORE, "hosted_voice": {"provider": "openai", "timeout_s": 0}}, "timeout_s"),
    ({"hosted_voice": {"provider": "openai"}}, "needs [core]"),
])
def test_a_wrong_section_is_refused(raw: dict[str, Any], complaint: str) -> None:
    errors: list[str] = []
    hosted_voice_section(raw, errors)
    assert any(complaint in e for e in errors), errors
    assert not any("sk-x" in e for e in errors)


class _Answering(_FakeWS):
    def __init__(self, marks: list[bool | None]) -> None:
        super().__init__([])
        self.marks = marks

    async def send_str(self, raw: str) -> None:
        msg = m.parse_client(raw)
        if msg.type != "turn.start":
            await super().send_str(raw)
            return
        for i, mark in enumerate(self.marks):
            frame = m.to_dict(m.ReplyText(msg.turn_id, i, "Word. ", stays_home=mark))
            assert m.parse_server(m.encode(m.ReplyText(msg.turn_id, i, "Word. ", stays_home=mark))).stays_home is mark
            self._q.put_nowait(frame)
        self._q.put_nowait(m.to_dict(m.ReplyDone(msg.turn_id)))


@pytest.mark.parametrize("marks,kept", [
    ([True, True], True), ([None, True], True), ([None], False), ([True, None], True), ([], False),
])
def test_the_permit_and_the_reply_are_what_the_frames_said(marks: list[bool | None], kept: bool) -> None:
    class Session(_FakeSession):
        async def ws_connect(self, *_a: Any, **_kw: Any) -> _FakeWS:
            return _Answering(marks)

    async def turn() -> tuple[VoicePermit, list[bool], str]:
        brain = CoreBrain(CoreConfig(url=CORE["url"], device_id="d1", token_env="T"), "tok", room="kitchen")
        brain._session = Session()  # type: ignore[assignment]
        permit, at_delta = VoicePermit(), []
        out = await brain.reply("hi", [], _access(), voice_permit=permit,
                          on_delta=lambda _d: at_delta.append(permit.stays_home))
        await brain.close()
        return permit, at_delta, out

    permit, at_delta, out = asyncio.run(turn())
    assert permit.stays_home is kept and isinstance(out, KeptHomeLine) is kept
    assert len(at_delta) == len(marks) and (not at_delta or at_delta[-1] is kept)  # noted before on_delta hears it


@pytest.mark.parametrize("household", [None, True])
@pytest.mark.parametrize("mark", [True, False, None])
def test_the_sink_gets_a_line_that_says_whether_the_core_marked_it(mark: bool | None, household: bool | None) -> None:
    client = _CoreClient(CoreConfig(url=CORE["url"], device_id="d1", token_env="T"), "tok", "kitchen", "alice", None)
    got: list[str] = []
    client.notify_sink = lambda account, kind, text, label, duration: got.append(text)
    client.household_notify_sink = lambda account, nid, text, keep: got.append(text)
    frame = m.to_dict(m.Notify("announcement", "n1", "Dinner.", household=household, stays_home=mark))
    assert m.parse_server(m.encode(m.Notify("announcement", "n1", "Dinner.", stays_home=mark))).stays_home is mark
    assert client._dispatch_notify(frame)
    assert got == ["Dinner."] and isinstance(got[0], KeptHomeLine) is (mark is True)


def _access() -> TurnAccess:
    from dataclasses import replace

    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport.access import access_for

    return replace(access_for(Tier.ADULT, None), person="alice")


def test_a_key_put_where_its_variables_name_goes_is_not_echoed() -> None:
    errors: list[str] = []
    pasted = "not-a-real-key-123"
    cfg = hosted_voice_section({"core": {"url": "x"}, "hosted_voice": {"provider": "openai", "key_env": pasted}}, errors)
    assert cfg is not None and not errors
    with pytest.raises(ConfigError) as failed:
        spoken_voice(object(), cfg, {})
    assert "key_env" in str(failed.value) and pasted not in str(failed.value)


async def _hello_of(declared: bool) -> dict[str, list[str]]:
    sess = _FakeSession()
    brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok", session=sess)  # type: ignore[arg-type]
    try:
        if declared:
            brain.declare_hosted_voice()
        assert await brain.ensure_connected("rina") is None
        return sess.hellos[-1]["capabilities"]
    finally:
        await brain.close()


@pytest.mark.parametrize("declared", [True, False])
def test_the_core_is_told_of_a_hosted_voice_only_by_a_client_that_has_one(declared: bool) -> None:
    caps = asyncio.run(_hello_of(declared))
    assert caps.get("speech") == (["hosted"] if declared else None)
