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


async def test_session_uses_the_wyoming_plugins_and_barge_in(cfg, caplog):
    with caplog.at_level("INFO", logger="livekit_agent"):
        session = build_session(cfg, vad=_vad(), environ=ENV)
    assert isinstance(session.tts, WyomingTTS) and session.tts.sample_rate == cfg.tts_sample_rate
    assert session.stt.__class__.__name__ == "StreamAdapter" and isinstance(session.stt._stt, WyomingSTT)
    assert session.llm.model == "librarian"
    h = session.options.turn_handling
    assert h["turn_detection"] == "vad" and h["interruption"]["enabled"] and h["interruption"]["min_duration"] == 0.5
    assert "core stt_hints off" in caplog.text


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


# ---------------------------------------------------------------------------------- call recording preflight

ACCOUNT = "@robin:example.test"


def test_a_recording_directory_without_an_account_refuses_to_start(caplog):
    """With only the directory set, every call would go unrecorded, silently."""
    from livekit_agent.room_agent import check_recording

    with caplog.at_level("ERROR", logger="livekit_agent"), pytest.raises(ConfigError, match="ONMYSAYSO_RAW_AUDIO_ACCOUNT"):
        check_recording({"ONMYSAYSO_RAW_AUDIO_DIR": "/var/calls"})
    assert "call recording OFF (misconfigured)" in caplog.text


def test_startup_says_whether_recording_is_on_and_never_prints_the_account(caplog):
    import hashlib

    from livekit_agent.room_agent import check_recording

    env = {"ONMYSAYSO_RAW_AUDIO_DIR": "/var/calls", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}
    with caplog.at_level("INFO", logger="livekit_agent"):
        status = check_recording(env)
        off = check_recording({})
    assert status.enabled and not off.enabled
    assert f"call recording ON for 1 account (acct={hashlib.sha256(ACCOUNT.encode()).hexdigest()[:12]})" in caplog.text
    assert "call recording OFF (not configured)" in caplog.text
    assert ACCOUNT not in caplog.text and "robin" not in caplog.text


def test_a_trial_that_must_be_recorded_refuses_when_recording_is_off():
    from livekit_agent.room_agent import check_recording

    assert check_recording({}).enabled is False  # fine when recording is optional
    with pytest.raises(ConfigError, match="recording is required"):
        check_recording({}, require=True)
    assert check_recording({"ONMYSAYSO_RAW_AUDIO_DIR": "/c", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}, require=True).enabled


def test_the_matrix_preflight_reports_recording_as_ok_or_fail(monkeypatch, tmp_path):
    from livekit_agent.matrix_main import recording_line

    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_DIR", raising=False)
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", raising=False)
    assert recording_line().startswith("ok   call recording OFF")
    assert recording_line(require=True).startswith("FAIL recording is required")
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", "/var/calls")
    assert recording_line().startswith("FAIL ONMYSAYSO_RAW_AUDIO_DIR is set but ONMYSAYSO_RAW_AUDIO_ACCOUNT is not")
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", ACCOUNT)
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "calls"))
    assert recording_line(require=True).startswith("ok   call recording ON for 1 account")
    assert not (tmp_path / "calls").exists()  # the preflight makes nothing
    (tmp_path / "locked").mkdir(mode=0o500)
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "locked" / "calls"))
    assert recording_line().startswith("FAIL call recording OFF (misconfigured): cannot create raw audio directory")


def test_recording_is_reported_off_when_the_selected_engine_or_brain_cannot_record(cfg):
    """The shim brain and the session engine never get a recording VoiceCore: a preflight that said ON would be a lie."""
    import dataclasses

    from livekit_agent.room_agent import check_recording

    env = {"ONMYSAYSO_RAW_AUDIO_DIR": "/c", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}
    assert check_recording(env, cfg=dataclasses.replace(cfg, engine="core", brain="core")).enabled
    for changed in ({"brain": "shim"}, {"engine": "session"}):
        other = dataclasses.replace(cfg, **changed)
        status = check_recording(env, cfg=other)
        assert not status.enabled and "does not record" in status.line
        with pytest.raises(ConfigError, match="recording is required"):
            check_recording(env, require=True, cfg=other)


def test_the_worker_entry_point_refuses_to_start_when_recording_is_misconfigured(monkeypatch, cfg, tmp_path):
    """Through the real ``main``: the preflight sits before the LiveKit CLI starts, so removing it fails here."""
    import dataclasses

    from livekit_agent import __main__ as entry

    cfg = dataclasses.replace(cfg, engine="core", brain="core")
    started = []
    monkeypatch.setattr(entry, "main_config", lambda: cfg)
    monkeypatch.setattr(entry, "build_core", lambda _cfg: None)
    monkeypatch.setattr(entry, "export_worker_env", lambda _cfg: None)
    monkeypatch.setattr(entry.cli, "run_app", lambda _server: started.append(True))
    monkeypatch.setattr(entry, "expire_at_startup", lambda _d: None)
    rec_dir = tmp_path / "calls"
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", raising=False)
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(rec_dir))
    with pytest.raises(SystemExit) as stop:
        entry.main()
    assert "ONMYSAYSO_RAW_AUDIO_ACCOUNT" in str(stop.value) and started == []
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", ACCOUNT)
    entry.main()  # positive control: a consistent setting starts and creates the dir with mode 0700
    assert started == [True] and (rec_dir.stat().st_mode & 0o777) == 0o700


async def test_the_matrix_entry_point_checks_recording_before_it_watches_and_when_asked_to_require_it(monkeypatch, cfg, capsys, tmp_path):
    import dataclasses

    from livekit_agent import matrix_main

    cfg = dataclasses.replace(cfg, engine="core", brain="core")

    class _Client:
        def __init__(self, *_a, **_k): ...
        async def close(self): ...

    watched = []

    async def watch(*_a):
        watched.append(True)
        return 0

    async def check(*_a):
        return ["room: ok"]

    monkeypatch.setattr(matrix_main, "build_core", lambda _cfg: None)
    monkeypatch.setattr(matrix_main, "MatrixClient", _Client)
    monkeypatch.setattr(matrix_main, "secret", lambda _name: "x")
    monkeypatch.setattr(matrix_main, "export_worker_env", lambda _cfg: None)
    monkeypatch.setattr(matrix_main, "_watch", watch)
    monkeypatch.setattr(matrix_main, "check", check)
    monkeypatch.setattr(matrix_main, "run_until_signal", lambda work: work)
    monkeypatch.setattr(matrix_main, "load_matrix", lambda _path: (cfg, type("M", (), {
        "homeserver_url": "http://x", "access_token_env": "T", "jwt_service_url": None})()))
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_DIR", raising=False)
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", raising=False)

    with pytest.raises(ConfigError, match="recording is required"):
        await matrix_main._run("run", None, True)
    assert watched == []  # refused before watching any room
    assert await matrix_main._run("check", None, True) == 1
    assert "FAIL recording is required" in capsys.readouterr().out
    rec_dir = tmp_path / "calls"
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(rec_dir))
    with pytest.raises(ConfigError, match="ONMYSAYSO_RAW_AUDIO_ACCOUNT"):
        await matrix_main._run("run", None, False)
    assert watched == []
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", ACCOUNT)
    assert await matrix_main._run("run", None, True) == 0 and watched == [True]
    assert (rec_dir.stat().st_mode & 0o777) == 0o700


def test_the_entry_points_hand_the_selected_config_to_the_recording_preflight(monkeypatch, cfg, caplog, capsys):
    """Reverting ``cfg=cfg`` in either entry point would let a shim brain report ON again; these fail then."""
    import asyncio
    import dataclasses

    from livekit_agent import __main__ as entry
    from livekit_agent import matrix_main

    shim = dataclasses.replace(cfg, engine="core", brain="shim")
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", "/var/calls")
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", ACCOUNT)
    started = []
    monkeypatch.setattr(entry, "main_config", lambda: shim)
    monkeypatch.setattr(entry, "export_worker_env", lambda _cfg: None)
    monkeypatch.setattr(entry, "expire_at_startup", lambda _d: None)
    monkeypatch.setattr(entry.cli, "run_app", lambda _server: started.append(True))
    with caplog.at_level("INFO", logger="livekit_agent"):
        entry.main()
    assert "does not record" in caplog.text and "call recording ON" not in caplog.text and started == [True]

    async def check(*_a):
        return ["room: ok"]

    monkeypatch.setattr(matrix_main, "load_matrix", lambda _p: (shim, object()))
    monkeypatch.setattr(matrix_main, "build_core", lambda _cfg: None)
    monkeypatch.setattr(matrix_main, "secret", lambda _n: "x")
    monkeypatch.setattr(matrix_main, "check", check)
    monkeypatch.setattr(matrix_main, "MatrixClient", type("C", (), {"__init__": lambda *a, **k: None, "close": check}))
    monkeypatch.setattr(matrix_main, "export_worker_env", lambda _cfg: None)
    mcfg = type("M", (), {"homeserver_url": "http://x", "access_token_env": "T", "jwt_service_url": None})()
    monkeypatch.setattr(matrix_main, "load_matrix", lambda _p: (shim, mcfg))
    assert asyncio.run(matrix_main._run("check", None, True)) == 1
    assert "FAIL recording is required but call recording OFF: engine='core' with brain='shim' does not record" in capsys.readouterr().out
    with pytest.raises(ConfigError, match="does not record"):
        asyncio.run(matrix_main._run("run", None, True))


def test_a_call_recording_folder_that_cannot_be_written_to_refuses_to_start(tmp_path):
    from livekit_agent.room_agent import check_recording

    folder = tmp_path / "raw"
    folder.mkdir(mode=0o500)
    with pytest.raises(ConfigError, match=f"raw audio directory {folder} cannot be written to"):
        check_recording({"ONMYSAYSO_RAW_AUDIO_DIR": str(folder), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT})
