import pytest
from lkhelpers import ENV
from livekit import rtc

from livekit_agent.config import ConfigError
from livekit_agent.encryption import encryption_for
from livekit_agent.room_agent import build_session, serves
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS


def test_encrypted_room_gets_the_shared_key(cfg):
    enc = encryption_for(cfg, "house", ENV)
    assert isinstance(enc, rtc.E2EEOptions) and enc.key_provider_options.shared_key == b"test-shared-key"


def test_plaintext_room_gets_no_encryption(cfg):
    assert encryption_for(cfg, "house-plain", ENV) is None


def test_missing_key_never_downgrades_to_plaintext(cfg):
    with pytest.raises(ConfigError, match="LIVEKIT_E2EE_KEY"):
        encryption_for(cfg, "house", {})


def test_only_configured_rooms_are_served(cfg):
    assert serves(cfg, "house") and not serves(cfg, "someone-elses-room")


async def test_session_uses_the_wyoming_plugins_and_barge_in(cfg):
    session = build_session(cfg, vad=_vad(), environ=ENV)
    assert isinstance(session.tts, WyomingTTS) and session.tts.sample_rate == cfg.tts_sample_rate
    assert session.stt.__class__.__name__ == "StreamAdapter" and isinstance(session.stt._stt, WyomingSTT)
    assert session.llm.model == "librarian"
    h = session.options.turn_handling
    assert h["turn_detection"] == "vad" and h["interruption"]["enabled"] and h["interruption"]["min_duration"] == 0.5


def _vad():
    from livekit.agents import vad
    from unittest.mock import MagicMock
    return MagicMock(spec=vad.VAD)


def test_probe_rms_separates_speech_from_silence():
    import numpy as np

    from livekit_agent.room_probe import SILENCE_RMS, rms
    loud = rtc.AudioFrame(np.full(480, 3000, dtype="<i2").tobytes(), 24000, 1, 480)
    quiet = rtc.AudioFrame(bytes(960), 24000, 1, 480)
    assert rms(loud) > SILENCE_RMS > rms(quiet)


# ------------------------------------------------------------------ the wire: entrypoint and probe really use E2EE

class _Stop(Exception):
    """Raised by a fake right after it records the connect call, so nothing after it needs a real room."""


class _FakeCtx:
    def __init__(self, room_name):
        self.room = type("R", (), {"name": room_name})()
        self.connects, self.shutdowns = [], []

    async def connect(self, **kw):
        self.connects.append(kw)
        raise _Stop

    def shutdown(self, reason=""):
        self.shutdowns.append(reason)


async def _join(monkeypatch, cfg, room_name, env):
    from livekit_agent import room_agent
    monkeypatch.setattr(room_agent, "load_config", lambda *a, **k: cfg)
    for k in ("LIVEKIT_E2EE_KEY",):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    ctx = _FakeCtx(room_name)
    try:
        await room_agent.entrypoint(ctx)
    except _Stop:
        pass
    return ctx


async def test_given_an_encrypted_room_when_the_agent_joins_then_connect_carries_the_shared_key(cfg, monkeypatch):
    ctx = await _join(monkeypatch, cfg, "house", ENV)
    (kw,) = ctx.connects
    assert isinstance(kw["encryption"], rtc.E2EEOptions)
    assert kw["encryption"].key_provider_options.shared_key == b"test-shared-key"


async def test_given_a_plaintext_room_when_the_agent_joins_then_connect_gets_no_encryption(cfg, monkeypatch):
    ctx = await _join(monkeypatch, cfg, "house-plain", ENV)
    assert ctx.connects == [{"encryption": None}]


async def test_given_a_room_not_in_the_config_when_the_agent_is_offered_it_then_it_never_connects(cfg, monkeypatch):
    ctx = await _join(monkeypatch, cfg, "someone-elses-room", ENV)
    assert ctx.connects == [] and ctx.shutdowns


async def test_given_a_missing_key_when_the_agent_joins_an_encrypted_room_then_it_fails_before_connecting(cfg, monkeypatch):
    from livekit_agent import room_agent
    monkeypatch.setattr(room_agent, "load_config", lambda *a, **k: cfg)
    monkeypatch.delenv("LIVEKIT_E2EE_KEY", raising=False)
    ctx = _FakeCtx("house")
    with pytest.raises(ConfigError, match="LIVEKIT_E2EE_KEY"):
        await room_agent.entrypoint(ctx)
    assert ctx.connects == []


class _FakeRoom:
    instances: list = []  # noqa: RUF012 - class-level state of a test double, read by the test

    def __init__(self):
        self.connected = []
        _FakeRoom.instances.append(self)

    def on(self, name):
        return lambda fn: fn

    async def connect(self, url, token, options):
        self.connected.append(options)
        raise _Stop

    async def disconnect(self):
        pass


async def _probe(monkeypatch, cfg, room_name, env):
    from livekit_agent import room_probe

    async def no_speech(cfg_, text):
        return []
    monkeypatch.setattr(room_probe, "synth", no_speech)
    monkeypatch.setattr(room_probe.rtc, "Room", _FakeRoom)
    _FakeRoom.instances = []
    try:
        await room_probe.run(cfg, "owner", room_name, "hello", environ=env)
    except _Stop:
        pass
    return [o for r in _FakeRoom.instances for o in r.connected]


async def test_given_an_encrypted_room_when_the_probe_joins_then_room_options_carry_the_shared_key(cfg, monkeypatch):
    (opts,) = await _probe(monkeypatch, cfg, "house", ENV)
    assert opts.encryption.key_provider_options.shared_key == b"test-shared-key"


async def test_given_a_plaintext_room_when_the_probe_joins_then_room_options_have_no_encryption(cfg, monkeypatch):
    (opts,) = await _probe(monkeypatch, cfg, "house-plain", ENV)
    assert opts.encryption is None


async def test_given_a_missing_key_when_the_probe_joins_an_encrypted_room_then_it_never_connects(cfg, monkeypatch):
    env = {k: v for k, v in ENV.items() if k != "LIVEKIT_E2EE_KEY"}
    with pytest.raises(ConfigError, match="LIVEKIT_E2EE_KEY"):
        await _probe(monkeypatch, cfg, "house", env)
    assert _FakeRoom.instances == [] or all(not r.connected for r in _FakeRoom.instances)


# ------------------------------------------------------------------ transcripts are not covered by the media key

def test_given_an_encrypted_room_when_room_options_are_built_then_text_streams_are_off(cfg):
    from livekit.agents import room_io

    from livekit_agent.room_agent import room_options_for
    opts = room_options_for(encryption_for(cfg, "house", ENV))
    assert isinstance(opts, room_io.RoomOptions)
    assert opts.text_output is False and opts.text_input is False


def test_given_a_plaintext_room_when_room_options_are_built_then_the_defaults_are_kept(cfg):
    from livekit_agent.room_agent import room_options_for
    from livekit.agents.types import NOT_GIVEN
    assert room_options_for(encryption_for(cfg, "house-plain", ENV)) is NOT_GIVEN


class _FakeSession:
    instances: list = []  # noqa: RUF012 - class-level state of a test double, read by the test

    def __init__(self):
        self.started = []
        _FakeSession.instances.append(self)

    def on(self, name):
        return lambda fn: fn

    async def start(self, **kw):
        self.started.append(kw)


class _OkCtx(_FakeCtx):
    async def connect(self, **kw):
        self.connects.append(kw)


async def _started(monkeypatch, cfg, room_name):
    from livekit_agent import room_agent
    monkeypatch.setattr(room_agent, "load_config", lambda *a, **k: cfg)
    monkeypatch.setenv("LIVEKIT_E2EE_KEY", "test-shared-key")
    monkeypatch.setattr(room_agent.silero.VAD, "load", staticmethod(lambda: object()))
    monkeypatch.setattr(room_agent, "build_session", lambda c, vad, environ=None: _FakeSession())
    _FakeSession.instances = []
    await room_agent.entrypoint(_OkCtx(room_name))
    (s,) = _FakeSession.instances
    (kw,) = s.started
    return kw


async def test_given_an_encrypted_room_when_the_session_starts_then_it_is_given_room_options_without_text_streams(
        cfg, monkeypatch):
    kw = await _started(monkeypatch, cfg, "house")
    assert kw["room_options"].text_output is False and kw["room_options"].text_input is False


async def test_given_a_plaintext_room_when_the_session_starts_then_text_streams_keep_their_defaults(cfg, monkeypatch):
    kw = await _started(monkeypatch, cfg, "house-plain")
    from livekit.agents.types import NOT_GIVEN
    assert kw["room_options"] is NOT_GIVEN


# ------------------------------------------------------------------ the LLM endpoint is the configured one

def test_given_a_config_when_the_session_is_built_then_the_llm_client_targets_the_configured_base_url(cfg, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.invalid/v1")
    import asyncio
    session = asyncio.run(_build(cfg))
    client = session.llm._client
    assert str(client.base_url).rstrip("/") == cfg.llm_base_url.rstrip("/")
    assert client.api_key == "none"  # never the OPENAI_API_KEY of the environment


async def _build(cfg):
    return build_session(cfg, vad=_vad(), environ=ENV)


# ------------------------------------------------------------------ the worker environment follows the config

def test_given_stale_standard_variables_when_exported_then_the_configured_credentials_win(raw, monkeypatch):
    import os

    from livekit_agent.config import parse_config
    from livekit_agent.room_agent import export_worker_env
    raw["livekit"].update(api_key_env="SITE_LK_KEY", api_secret_env="SITE_LK_SECRET")
    env = {**ENV, "SITE_LK_KEY": "config-key", "SITE_LK_SECRET": "config-secret"}
    cfg = parse_config(raw, env)
    for k, v in {"LIVEKIT_URL": "wss://elsewhere.example.org", "LIVEKIT_API_KEY": "stale-key",
                 "LIVEKIT_API_SECRET": "stale-secret", **env}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("LIVEKIT_API_KEY", "stale-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "stale-secret")
    export_worker_env(cfg)
    assert os.environ["LIVEKIT_URL"] == cfg.livekit_url
    assert os.environ["LIVEKIT_API_KEY"] == "config-key" and os.environ["LIVEKIT_API_SECRET"] == "config-secret"


def test_given_unset_credentials_and_stale_standard_variables_when_exported_then_it_refuses(raw, monkeypatch):
    from livekit_agent.config import parse_config
    from livekit_agent.room_agent import export_worker_env
    raw["livekit"].update(api_key_env="SITE_LK_KEY", api_secret_env="SITE_LK_SECRET")
    cfg = parse_config(raw, ENV)
    monkeypatch.delenv("SITE_LK_KEY", raising=False)
    monkeypatch.delenv("SITE_LK_SECRET", raising=False)
    monkeypatch.setenv("LIVEKIT_API_KEY", "stale-key")
    with pytest.raises(ConfigError, match="SITE_LK_KEY"):
        export_worker_env(cfg)
