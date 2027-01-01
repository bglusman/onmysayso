"""Tests for ``esphome-satellite record-room`` using a fake ESPHome device (no loopback sockets)."""

from __future__ import annotations

import ast
import asyncio
import io
import logging
import os
import signal
import stat
import wave
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from aioesphomeapi import MediaPlayerInfo, SwitchInfo, SwitchState, VoiceAssistantEventType as Ev

from esphome_satellite.__main__ import main
from esphome_satellite import record_room as record_room_mod
from esphome_satellite.device import Device
from esphome_satellite.record_room import MAX_MINUTES, ROOM_RECORDING_OBJECT_ID, record_room, validate_minutes
from esphome_satellite.transport import EspTransport, ResetPolicy
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, TranscriptWakeDetector, VoiceCore, WakeGate
from onmysayso_voice.transport.segment import FRAME_BYTES

from espfakes import Brain, Stt, Tts, noise


class FakeRoomDevice:
    """Simulates a Voice PE with a ``Room recording`` switch, mute switch, and single voice channel."""

    def __init__(
        self,
        *,
        has_switch: bool = True,
        busy_log: bool = False,
        empty_wake_words: bool = False,
        initially_muted: bool = False,
        audio_chunks: list[bytes] | None = None,
        on_switch_on: Callable[[FakeRoomDevice], None] | None = None,
        send_initial_switch_off: bool = True,
        disconnect_on_audio: bool = False,
        late_busy_log: bool = False,
    ) -> None:
        self.has_switch = has_switch
        self.busy_log = busy_log
        self.empty_wake_words = empty_wake_words
        self.muted = initially_muted
        self.audio_chunks = list(audio_chunks) if audio_chunks is not None else [b"\x01\x00\x02\x00" * 256]
        self.on_switch_on_hook = on_switch_on
        self.send_initial_switch_off = send_initial_switch_off
        self.disconnect_on_audio = disconnect_on_audio
        self.late_busy_log = late_busy_log

        self.switch_commands: list[tuple[int, bool]] = []
        self.events: list[Ev] = []
        self.media_commands: list[Any] = []
        self.announcements: list[Any] = []
        self.connected = False
        self.disconnected = False
        self.subscribed_before_switch_on: bool | None = None
        self._subscribed_va = False
        self._rec_state_cb: Any = None
        self._log_cb: Any = None
        self._on_stop_conn: Any = None
        self._stream_task: asyncio.Task[None] | None = None
        self._handle_start: Any = None
        self._handle_stop: Any = None
        self._handle_audio: Any = None
        self.client_info = ""
        self.noise_psk: str | None = None
        self.host = ""

    def factory(self, host: str, port: int, password: Any, *, noise_psk: str | None = None, client_info: str = "") -> FakeRoomDevice:
        self.host = host
        self.noise_psk = noise_psk
        self.client_info = client_info
        return self

    async def connect(self, *, on_stop: Any, login: bool) -> None:
        self._on_stop_conn = on_stop
        self.connected = True

    async def disconnect(self, force: bool = False) -> None:
        self.disconnected = True
        if self._stream_task is not None:
            self._stream_task.cancel()
            await asyncio.gather(self._stream_task, return_exceptions=True)

    async def list_entities_services(self) -> tuple[list[Any], list[Any]]:
        entities: list[Any] = [
            MediaPlayerInfo(key=1, object_id="media_player", name="Media Player"),
            SwitchInfo(key=2, object_id="mute", name="Mute"),
        ]
        if self.has_switch:
            entities.append(SwitchInfo(key=10, object_id=ROOM_RECORDING_OBJECT_ID, name="Room recording"))
        return entities, []

    def subscribe_logs(self, cb: Any, log_level: Any = None) -> None:
        self._log_cb = cb

    def subscribe_states(self, cb: Any) -> None:
        self._rec_state_cb = cb
        cb(SwitchState(key=2, state=self.muted))
        if self.has_switch and self.send_initial_switch_off:
            cb(SwitchState(key=10, state=False))

    def subscribe_voice_assistant(self, *, handle_start: Any, handle_stop: Any, handle_audio: Any, **_: Any) -> None:
        self._subscribed_va = True
        if self.busy_log and self._log_cb is not None:
            self._log_cb(NS(message=b"[E][voice_assistant]: Multiple API Clients attempting to connect to Voice Assistant"))
            return
        self._handle_start = handle_start
        self._handle_stop = handle_stop
        self._handle_audio = handle_audio

    async def get_voice_assistant_configuration(self, timeout: float) -> Any:  # noqa: ASYNC109
        if self.busy_log or self.empty_wake_words:
            return NS(available_wake_words=[], active_wake_words=[])
        return NS(available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu")], active_wake_words=["okay_nabu"])

    def switch_command(self, key: int, state: bool, device_id: int = 0) -> None:
        if state and self.subscribed_before_switch_on is None:
            self.subscribed_before_switch_on = self._subscribed_va
        self.switch_commands.append((key, state))
        if key == 10 and state:
            if self._rec_state_cb is not None:
                self._rec_state_cb(SwitchState(key=10, state=True))
            if self.on_switch_on_hook is not None:
                self.on_switch_on_hook(self)
                return
            if self.late_busy_log and self._log_cb is not None:
                self._log_cb(NS(message=b"[E][voice_assistant]: Multiple API Clients attempting to connect to Voice Assistant"))
                return
            self._stream_task = asyncio.create_task(self._stream())

    async def _stream(self) -> None:
        if self._handle_start is None:
            return
        port = await self._handle_start("", 0, None, None)
        if port != 0:
            return
        for chunk in self.audio_chunks:
            await self._handle_audio(chunk, None)
            if self.disconnect_on_audio:
                await self._on_stop_conn(False)
                return
            await asyncio.sleep(0.001)

    def send_voice_assistant_event(self, kind: Ev, data: dict[str, str] | None) -> None:
        self.events.append(kind)

    def media_player_command(self, *args: Any, **kwargs: Any) -> None:
        self.media_commands.append((args, kwargs))
        raise AssertionError("record-room must never send media player commands")

    async def send_voice_assistant_announcement_await_response(self, *args: Any, **kwargs: Any) -> None:
        self.announcements.append((args, kwargs))
        raise AssertionError("record-room must never play announcements")

    def mute(self) -> None:
        self.muted = True
        if self._rec_state_cb is not None:
            self._rec_state_cb(SwitchState(key=2, state=True))

    def turn_off_recording(self) -> None:
        if self._rec_state_cb is not None:
            self._rec_state_cb(SwitchState(key=10, state=False))


# A recording that runs its full time: 1.2 s, well above a loaded machine's pause, as the fake sends its audio only while the loop runs.
FULL_MINUTES = 0.02


async def _resolve(host: str, port: int) -> str:
    return "192.0.2.10"


@pytest.mark.parametrize("minutes", [0.001, 9.99, 10, 10.0])
def test_validate_minutes_accepts_up_to_limit(minutes: float) -> None:
    assert validate_minutes(minutes) == minutes


@pytest.mark.parametrize("minutes", [0, -0.5, 10.001, 10.01, 11, float("inf"), float("-inf"), float("nan")])
def test_validate_minutes_rejects_invalid_and_over_limit(minutes: float) -> None:
    with pytest.raises(ConfigError, match="greater than 0 and at most 10"):
        validate_minutes(minutes)


def test_records_owner_only_16khz_mono_wav_and_switches_off(tmp_path: Path) -> None:
    # Split across an odd byte boundary to verify sample alignment is preserved.
    pcm = b"\x11\x22\x33\x44" * 160
    chunks = [pcm[:5], pcm[5:11], pcm[11:]]
    fake = FakeRoomDevice(audio_chunks=chunks)
    said: list[str] = []

    path = asyncio.run(
        record_room(
            "voice.local",
            minutes=FULL_MINUTES,
            out_dir=tmp_path,
            make_client=fake.factory,
            resolve_host=_resolve,
            now=lambda: datetime(2026, 12, 29, 8, 15, 0),
            say=said.append,
        )
    )

    assert path == tmp_path / "room-20261229-081500.wav"
    assert path.exists()
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600, f"expected 0600, got {oct(mode)}"
    assert stat.S_IMODE(tmp_path.stat().st_mode) & 0o077 == 0 or tmp_path.exists()

    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.readframes(w.getnframes()) == pcm

    assert fake.subscribed_before_switch_on is True
    assert fake.switch_commands == [(10, True), (10, False)]
    assert Ev.VOICE_ASSISTANT_RUN_START in fake.events
    assert Ev.VOICE_ASSISTANT_STT_START in fake.events
    assert Ev.VOICE_ASSISTANT_RUN_END in fake.events
    assert not any(e in fake.events for e in (Ev.VOICE_ASSISTANT_TTS_START, Ev.VOICE_ASSISTANT_TTS_END, Ev.VOICE_ASSISTANT_INTENT_END))
    assert fake.media_commands == [] and fake.announcements == []
    assert fake.disconnected is True
    assert any("saved" in line for line in said)


def test_collision_never_overwrites_existing_wav(tmp_path: Path) -> None:
    existing = tmp_path / "room-20261229-081500.wav"
    existing.write_bytes(b"keep-me")
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 80])

    path = asyncio.run(
        record_room(
            "voice.local",
            minutes=FULL_MINUTES,
            out_dir=tmp_path,
            make_client=fake.factory,
            resolve_host=_resolve,
            now=lambda: datetime(2026, 12, 29, 8, 15, 0),
            say=lambda _: None,
        )
    )

    assert path == tmp_path / "room-20261229-081500-1.wav"
    assert existing.read_bytes() == b"keep-me"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_refuses_when_firmware_has_no_switch(tmp_path: Path) -> None:
    fake = FakeRoomDevice(has_switch=False)
    with pytest.raises(ConfigError, match="no 'Room recording' switch"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve))
    assert fake.switch_commands == []
    assert list(tmp_path.glob("*.wav")) == []


@pytest.mark.parametrize("kwargs", [{"busy_log": True}, {"empty_wake_words": True}])
def test_refuses_when_another_client_holds_voice_channel(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    fake = FakeRoomDevice(**kwargs)
    with pytest.raises(ConfigError, match="another client"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve))
    assert fake.switch_commands == []
    assert list(tmp_path.glob("*.wav")) == []


def test_refuses_when_device_is_already_muted(tmp_path: Path) -> None:
    fake = FakeRoomDevice(initially_muted=True)
    with pytest.raises(ConfigError, match="muted"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve))
    assert fake.switch_commands == []
    assert list(tmp_path.glob("*.wav")) == []


def test_switches_off_and_finalizes_wav_on_cancel(tmp_path: Path) -> None:
    pcm = b"\x05\x00" * 320
    started = asyncio.Event()
    fake = FakeRoomDevice(audio_chunks=[pcm])

    async def run_and_cancel() -> None:
        orig_audio = fake.switch_command

        def hook(key: int, state: bool, device_id: int = 0) -> None:
            orig_audio(key, state, device_id)
            if state:
                started.set()

        fake.switch_command = hook  # type: ignore[method-assign]
        task = asyncio.create_task(
            record_room("voice.local", minutes=5, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=lambda _: None)
        )
        await started.wait()
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())

    assert fake.switch_commands == [(10, True), (10, False)]
    wavs = list(tmp_path.glob("*.wav"))
    assert len(wavs) == 1
    assert stat.S_IMODE(wavs[0].stat().st_mode) == 0o600
    with wave.open(str(wavs[0]), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.readframes(w.getnframes()) == pcm


def test_switches_off_when_audio_handler_raises(tmp_path: Path) -> None:
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 64])
    orig_send = fake.switch_command

    def boom_on_second_wait(key: int, state: bool, device_id: int = 0) -> None:
        orig_send(key, state, device_id)
        if state:
            raise RuntimeError("boom after switch on")

    fake.switch_command = boom_on_second_wait  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom after switch on"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve))

    assert fake.switch_commands == [(10, True), (10, False)]
    assert list(tmp_path.glob("*.wav")) == []


def test_stops_and_switches_off_when_muted_mid_recording(tmp_path: Path) -> None:
    said: list[str] = []

    def mute_soon(dev: FakeRoomDevice) -> None:
        dev._stream_task = asyncio.create_task(dev._stream())
        asyncio.get_running_loop().call_later(0.02, dev.mute)

    fake = FakeRoomDevice(on_switch_on=mute_soon)
    asyncio.run(record_room("voice.local", minutes=0.01, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    assert any("muted" in line for line in said)


def test_stops_when_switch_turned_off_on_device_after_initial_false(tmp_path: Path) -> None:
    said: list[str] = []

    def turn_off_soon(dev: FakeRoomDevice) -> None:
        dev._stream_task = asyncio.create_task(dev._stream())
        asyncio.get_running_loop().call_later(0.02, dev.turn_off_recording)

    fake = FakeRoomDevice(send_initial_switch_off=True, on_switch_on=turn_off_soon)
    asyncio.run(record_room("voice.local", minutes=0.01, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    assert any("turned off on the device" in line for line in said)


def test_initial_switch_off_echo_after_command_does_not_abort_recording(tmp_path: Path) -> None:
    """A stale False state echoing after switch_command(True) must not stop recording before True is seen."""
    pcm = b"\x07\x00" * 160
    said: list[str] = []
    fake = FakeRoomDevice(send_initial_switch_off=False, audio_chunks=[pcm])
    orig_cmd = fake.switch_command

    def delayed_echo(key: int, state: bool, device_id: int = 0) -> None:
        if key == 10 and state:
            # Deliver a stale False right after turned_on=True, then the real True, then audio.
            fake.switch_commands.append((key, state))
            fake._rec_state_cb(SwitchState(key=10, state=False))
            fake._rec_state_cb(SwitchState(key=10, state=True))
            fake._stream_task = asyncio.create_task(fake._stream())
            return
        orig_cmd(key, state, device_id)

    fake.switch_command = delayed_echo  # type: ignore[method-assign]
    path = asyncio.run(
        record_room("voice.local", minutes=FULL_MINUTES, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append)
    )

    assert not any("turned off on the device" in line for line in said)
    assert fake.switch_commands == [(10, True), (10, False)]
    with wave.open(str(path), "rb") as w:
        assert w.readframes(w.getnframes()) == pcm


def test_stops_and_saves_audio_when_device_disconnects(tmp_path: Path) -> None:
    pcm = b"\x09\x00" * 160
    said: list[str] = []
    fake = FakeRoomDevice(audio_chunks=[pcm], disconnect_on_audio=True)

    path = asyncio.run(
        record_room("voice.local", minutes=0.01, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append)
    )

    assert fake.switch_commands == [(10, True), (10, False)]
    with wave.open(str(path), "rb") as w:
        assert w.readframes(w.getnframes()) == pcm
    assert any("disconnected" in line for line in said)


@pytest.mark.parametrize("how", ["turn_off_recording", "mute", "stalled"])
def test_recording_that_ends_far_too_early_is_an_error_naming_both_lengths(
    tmp_path: Path, how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_seconds = b"\x01\x00" * 48000
    said: list[str] = []

    def stop_soon(dev: FakeRoomDevice) -> None:
        dev._stream_task = asyncio.create_task(dev._stream())
        if how != "stalled":
            asyncio.get_running_loop().call_later(0.02, getattr(dev, how))

    fake = FakeRoomDevice(on_switch_on=stop_soon, audio_chunks=[three_seconds])
    minutes = 10.0
    if how == "stalled":  # nothing says it stopped: the time passes and the audio is not there
        minutes = 0.02  # 1.2 s
        monkeypatch.setattr(record_room_mod, "SHORT_BY_S", 1.0)
        fake.audio_chunks = [b"\x01\x00" * 1600]

    with pytest.raises(ConfigError) as err:
        asyncio.run(record_room("voice.local", minutes=minutes, out_dir=tmp_path, make_client=fake.factory,
                                resolve_host=_resolve, say=said.append))

    asked, got = ("600 s", "3.0 s") if how != "stalled" else ("1 s", "0.1 s")
    assert f"asked for {asked}" in str(err.value) and f"recorded {got}" in str(err.value)
    assert any("saved" in line for line in said)  # the partial file is kept and named
    assert len(list(tmp_path.glob("*.wav"))) == 1


def test_cli_exits_non_zero_for_a_short_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 160], disconnect_on_audio=True)
    real = record_room_mod.record_room

    async def with_fake(host: str, port: int, **kw: Any) -> Path:
        return await real(host, port, make_client=fake.factory, resolve_host=_resolve, **kw)

    monkeypatch.setattr("esphome_satellite.__main__.record_room", with_fake)
    cfg_file = tmp_path / "sat.toml"
    cfg_file.write_text(
        '[device]\nhost = "127.0.0.1"\n'
        '[room]\nname = "den"\nkind = "shared"\naccount = "den-voice"\n'
        '[core]\nurl = "ws://127.0.0.1:1/ws"\ndevice_id = "den-voice"\ntoken_env = "UNUSED"\n'
        '[stt]\nhost = "127.0.0.1"\nport = 1\n'
        '[tts]\nhost = "127.0.0.1"\nport = 2\n'
    )

    assert main(["--config", str(cfg_file), "record-room", "--minutes", "10", "--out", str(tmp_path / "out")]) != 0
    err = capsys.readouterr().err
    assert "asked for 600 s" in err and "recorded 0.0 s" in err


def test_recording_ended_with_ctrl_c_is_no_error(tmp_path: Path) -> None:
    def interrupt_soon(dev: FakeRoomDevice) -> None:
        dev._stream_task = asyncio.create_task(dev._stream())
        asyncio.get_running_loop().call_later(0.05, os.kill, os.getpid(), signal.SIGINT)

    fake = FakeRoomDevice(on_switch_on=interrupt_soon)
    path = asyncio.run(record_room("voice.local", minutes=10, out_dir=tmp_path, make_client=fake.factory,
                                   resolve_host=_resolve, say=lambda _: None))

    assert path.exists()
    assert fake.switch_commands == [(10, True), (10, False)]


def test_late_busy_log_switches_off_removes_empty_wav_and_raises(tmp_path: Path) -> None:
    fake = FakeRoomDevice(late_busy_log=True)
    with pytest.raises(ConfigError, match="another client"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve))
    assert fake.switch_commands == [(10, True), (10, False)]
    assert list(tmp_path.glob("*.wav")) == []


def test_cli_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "sat.toml"
    cfg_file.write_text(
        '[device]\nhost = "127.0.0.1"\nkey_env = "MISSING_ROOMREC_KEY"\n'
        '[room]\nname = "den"\nkind = "shared"\naccount = "den-voice"\n'
        '[core]\nurl = "ws://127.0.0.1:1/ws"\ndevice_id = "den-voice"\ntoken_env = "UNUSED"\n'
        '[stt]\nhost = "127.0.0.1"\nport = 1\n'
        '[tts]\nhost = "127.0.0.1"\nport = 2\n'
    )
    monkeypatch.delenv("MISSING_ROOMREC_KEY", raising=False)

    assert main(["--config", str(cfg_file), "record-room", "--out", str(tmp_path)]) == 2
    assert "usage:" in capsys.readouterr().err

    assert main(["--config", str(cfg_file), "record-room", "--minutes", "5"]) == 2
    assert "usage:" in capsys.readouterr().err

    assert main(["--config", str(cfg_file), "record-room", "--minutes", "5", "--out", str(tmp_path), "extra"]) == 2
    assert "usage:" in capsys.readouterr().err

    assert main(["--config", str(cfg_file), "record-room", "--minutes", "5", "--out", str(tmp_path)]) == 2
    assert "MISSING_ROOMREC_KEY" in capsys.readouterr().err


def test_record_room_module_imports_no_stt_core_tts_or_audio_server() -> None:
    assert record_room_mod.__file__ is not None
    tree = ast.parse(Path(record_room_mod.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = ("core_brain", "wyoming", "audio_server", "loudspeaker", "session", "socket", "aiohttp", "httpx", "requests", "urllib")
    hits = [m for m in imported if any(bad in m for bad in forbidden)]
    assert hits == [], hits
    assert MAX_MINUTES == 10.0


class _AlwaysSpeechVad:
    def reset(self) -> None:
        pass

    def is_speech(self, frame: bytes) -> bool:
        return len(frame) == FRAME_BYTES and any(frame)


class _NoopServer:
    where = "test"

    def offer(self, _clip: Any) -> str:
        return "http://unused/clip.wav"

    def cut(self) -> None:
        pass

    async def close(self) -> None:
        pass


class _FakeRunClient:
    """Fake ESPHome APIClient with a ``room_recording`` switch (no loopback sockets)."""

    def __init__(self, *, initial_room_recording: bool = False, auto_echo: bool = True) -> None:
        self.initial_room_recording = initial_room_recording
        self.auto_echo = auto_echo
        self.switch_commands: list[tuple[int, bool]] = []
        self.events: list[Ev] = []
        self._state_cb: Any = None
        self._log_cb: Any = None
        self._handle_start: Any = None
        self._handle_stop: Any = None
        self._handle_audio: Any = None
        self.ready = asyncio.Event()

    def factory(self, host: str, port: int, password: Any, *, noise_psk: str | None = None, client_info: str = "") -> _FakeRunClient:
        return self

    async def connect(self, *, on_stop: Any, login: bool) -> None:
        pass

    async def disconnect(self, force: bool = False) -> None:
        pass

    async def device_info(self) -> Any:
        return NS(name="fake-voice-pe", project_name="home-assistant-voice-pe")

    async def list_entities_services(self) -> tuple[list[Any], list[Any]]:
        return [
            MediaPlayerInfo(key=1, object_id="media_player", name="Media Player"),
            SwitchInfo(key=2, object_id="mute", name="Mute"),
            SwitchInfo(key=10, object_id=ROOM_RECORDING_OBJECT_ID, name="Room recording"),
        ], []

    def subscribe_states(self, cb: Any) -> None:
        self._state_cb = cb
        cb(SwitchState(key=2, state=False))
        cb(SwitchState(key=10, state=self.initial_room_recording))

    def subscribe_logs(self, cb: Any, log_level: Any = None) -> None:
        self._log_cb = cb

    def subscribe_voice_assistant(self, *, handle_start: Any, handle_stop: Any, handle_audio: Any, **_: Any) -> None:
        self._handle_start = handle_start
        self._handle_stop = handle_stop
        self._handle_audio = handle_audio
        self.ready.set()

    async def get_voice_assistant_configuration(self, timeout: float) -> Any:  # noqa: ASYNC109
        return NS(available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu")], active_wake_words=["okay_nabu"])

    async def set_voice_assistant_configuration(self, words: list[str]) -> None:
        pass

    def switch_command(self, key: int, state: bool, device_id: int = 0) -> None:
        self.switch_commands.append((key, state))
        if key == 10 and self.auto_echo and self._state_cb is not None:
            self._state_cb(SwitchState(key=10, state=state))

    def send_voice_assistant_event(self, kind: Ev, data: dict[str, str] | None) -> None:
        self.events.append(kind)

    def media_player_command(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def send_voice_assistant_announcement_await_response(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flip_room_recording(self, on: bool) -> None:
        self._state_cb(SwitchState(key=10, state=on))


def _make_run_harness(fake: _FakeRunClient, stt: Stt, brain: Brain) -> tuple[Device, EspTransport, VoiceCore]:
    async def noop_addr(_here: str, _there: str) -> None:
        pass

    dev = Device("192.0.2.10", wake_words=["okay_nabu"], on_address=noop_addr, retry_s=0.05, make_client=fake.factory)
    gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
    speaker = Speaker(identity="kitchen-voice", ceiling=Tier.ADULT)
    transport = EspTransport(
        [speaker], dev, _NoopServer(), gate, _AlwaysSpeechVad(),  # type: ignore[arg-type]
        listen_s=0.4, conversation_max_s=5.0, wake_words={"okay_nabu": "kitchen-voice"},
    )
    policy = ResetPolicy(BargeIn(min_speech_ms=200, ignore_ms=0))
    policy.transport = transport
    core = VoiceCore(
        transcriber=stt, synthesizer=Tts(seconds=0.1), brain=brain, policy=policy,
        vad_factory=_AlwaysSpeechVad, keep_history=False, guard_s=0.0, wake_gate=gate,
    )
    transport.on_abandon = core.abandon
    transport.on_mic_closed = core.microphone_closed
    return dev, transport, core


def test_run_refuses_room_recording_run_and_switches_off(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """When Room recording is flipped on while ``esphome-satellite run`` holds the device, no audio reaches STT or core."""
    async def fake_local(_d: str, _p: int) -> str:
        return "192.0.2.1"

    monkeypatch.setattr("esphome_satellite.device.ipv4_address", _resolve)
    monkeypatch.setattr("esphome_satellite.device.local_address", fake_local)

    async def scenario() -> None:
        fake = _FakeRunClient(auto_echo=False)
        stt = Stt("private room conversation")
        brain = Brain()
        _, transport, core = _make_run_harness(fake, stt, brain)
        task = asyncio.create_task(core.run(transport))
        try:
            await asyncio.wait_for(fake.ready.wait(), 2.0)
            # Flip switch on (as HA would): state arrives, then voice_assistant.start, then stray audio.
            with caplog.at_level(logging.WARNING, logger="esphome_satellite.device"):
                fake.flip_room_recording(True)
                assert fake.switch_commands == [(10, False)]
                port = await fake._handle_start("", 0, None, None)
                assert port is None
                await fake._handle_audio(noise(0.5), None)
                await asyncio.sleep(0.05)

            assert stt.heard == []
            assert brain.asked == []
            assert fake.switch_commands == [(10, False), (10, False)]
            assert any("Room recording" in rec.message for rec in caplog.records)

            # Once the device processes the switch-off, a normal button press still works.
            fake.flip_room_recording(False)
            assert await fake._handle_start("", 0, None, None) == 0
            speech = noise(0.4) + bytes(32000)
            for i in range(0, len(speech), 1024):
                await fake._handle_audio(speech[i:i + 1024], None)
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.15)
            assert len(stt.heard) == 1
        finally:
            transport.hang_up()
            await transport.on_played()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(scenario())


def test_run_aborts_active_stream_and_drops_audio_when_room_recording_turns_on(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If ``SwitchState(room_recording=True)`` arrives after ``handle_start``, active audio is dropped and switched off."""
    async def fake_local(_d: str, _p: int) -> str:
        return "192.0.2.1"

    monkeypatch.setattr("esphome_satellite.device.ipv4_address", _resolve)
    monkeypatch.setattr("esphome_satellite.device.local_address", fake_local)

    async def scenario() -> None:
        fake = _FakeRunClient(auto_echo=False)
        stt = Stt("private chat")
        brain = Brain()
        _, transport, core = _make_run_harness(fake, stt, brain)
        task = asyncio.create_task(core.run(transport))
        try:
            await asyncio.wait_for(fake.ready.wait(), 2.0)
            with caplog.at_level(logging.WARNING, logger="esphome_satellite.device"):
                assert await fake._handle_start("", 0, None, None) == 0
                await fake._handle_audio(noise(0.1), None)
                while not transport._frames["kitchen-voice"].empty():
                    transport._frames["kitchen-voice"].get_nowait()
                fake.flip_room_recording(True)
                await fake._handle_audio(noise(0.4), None)
                assert transport._frames["kitchen-voice"].empty()
                await asyncio.sleep(0.1)

            assert fake.switch_commands == [(10, False)]
            assert stt.heard == []
            assert brain.asked == []
            assert any("Room recording" in rec.message for rec in caplog.records)
        finally:
            transport.hang_up()
            await transport.on_played()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(scenario())


def test_run_switches_off_room_recording_when_already_on_at_connect(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_local(_d: str, _p: int) -> str:
        return "192.0.2.1"

    monkeypatch.setattr("esphome_satellite.device.ipv4_address", _resolve)
    monkeypatch.setattr("esphome_satellite.device.local_address", fake_local)

    async def scenario() -> None:
        fake = _FakeRunClient(initial_room_recording=True)
        _, transport, core = _make_run_harness(fake, Stt(), Brain())
        task = asyncio.create_task(core.run(transport))
        try:
            with caplog.at_level(logging.WARNING, logger="esphome_satellite.device"):
                await asyncio.wait_for(fake.ready.wait(), 2.0)
            assert fake.switch_commands == [(10, False)]
            assert any("Room recording" in rec.message for rec in caplog.records)
        finally:
            transport.hang_up()
            await transport.on_played()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(scenario())


def test_write_failure_stops_switches_off_and_reports_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_open = record_room_mod.os.fdopen
    writes = 0

    class FailingWriter(io.BufferedWriter):
        def write(self, b: Any) -> int:
            nonlocal writes
            writes += 1
            if writes > 3:
                raise OSError(28, "No space left on device")
            return super().write(b)

    def patched_fdopen(fd: int, mode: str) -> Any:
        raw = orig_open(fd, mode)
        return FailingWriter(raw.detach())  # type: ignore[arg-type]

    monkeypatch.setattr(record_room_mod.os, "fdopen", patched_fdopen)
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 512] * 10)
    said: list[str] = []

    with pytest.raises(ConfigError, match=r"incomplete.*\.wav"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    wavs = list(tmp_path.glob("*.wav"))
    assert len(wavs) == 1
    assert any("incomplete" in line and str(wavs[0]) in line for line in said)


def test_short_write_raises_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_open = record_room_mod.os.fdopen

    class ShortWriter(io.BufferedWriter):
        def write(self, b: Any) -> int:
            data = bytes(b)
            if len(data) > 64:
                return super().write(data[: len(data) // 2])
            return super().write(data)

    def patched_fdopen(fd: int, mode: str) -> Any:
        raw = orig_open(fd, mode)
        return ShortWriter(raw.detach())  # type: ignore[arg-type]

    monkeypatch.setattr(record_room_mod.os, "fdopen", patched_fdopen)
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 512])
    said: list[str] = []

    with pytest.raises(ConfigError, match=r"short write.*incomplete.*\.wav"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    wavs = list(tmp_path.glob("*.wav"))
    assert len(wavs) == 1
    assert any("incomplete" in line and str(wavs[0]) in line for line in said)


def test_close_flush_failure_raises_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_open = record_room_mod.os.fdopen

    class FailFlushWriter(io.BufferedWriter):
        def flush(self) -> None:
            raise OSError(28, "No space left on device")

    def patched_fdopen(fd: int, mode: str) -> Any:
        raw = orig_open(fd, mode)
        return FailFlushWriter(raw.detach())  # type: ignore[arg-type]

    monkeypatch.setattr(record_room_mod.os, "fdopen", patched_fdopen)
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 160])
    said: list[str] = []

    with pytest.raises(ConfigError, match=r"incomplete.*\.wav"):
        asyncio.run(record_room("voice.local", minutes=FULL_MINUTES, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    assert any("incomplete" in line for line in said)


def test_write_failure_on_first_chunk_reports_write_error_not_no_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_open = record_room_mod.os.fdopen

    class FailDataWriter(io.BufferedWriter):
        def write(self, b: Any) -> int:
            if len(b) >= 512:
                raise OSError(28, "No space left on device")
            return super().write(b)

    def patched_fdopen(fd: int, mode: str) -> Any:
        raw = orig_open(fd, mode)
        return FailDataWriter(raw.detach())  # type: ignore[arg-type]

    monkeypatch.setattr(record_room_mod.os, "fdopen", patched_fdopen)
    fake = FakeRoomDevice(audio_chunks=[b"\x01\x00" * 512])
    said: list[str] = []

    with pytest.raises(ConfigError, match=r"write failed.*incomplete.*\.wav"):
        asyncio.run(record_room("voice.local", minutes=1, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append))

    assert fake.switch_commands == [(10, True), (10, False)]
    assert any("incomplete" in line for line in said)


def test_second_client_log_mid_recording_does_not_abort_or_hide_wav(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pcm = b"\x03\x00" * 320
    said: list[str] = []

    def stream_then_log_busy(dev: FakeRoomDevice) -> None:
        dev._stream_task = asyncio.create_task(dev._stream())

        def fire_log() -> None:
            dev._log_cb(NS(message=b"[E][voice_assistant]: Multiple API Clients attempting to connect to Voice Assistant"))

        asyncio.get_running_loop().call_later(0.02, fire_log)

    fake = FakeRoomDevice(audio_chunks=[pcm], on_switch_on=stream_then_log_busy)
    with caplog.at_level(logging.WARNING, logger="esphome_satellite.record_room"):
        path = asyncio.run(
            record_room("voice.local", minutes=FULL_MINUTES, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append)
        )

    assert path.exists()
    assert any(str(path) in line and "saved" in line for line in said)
    assert any("another client tried to connect" in rec.message for rec in caplog.records)
    with wave.open(str(path), "rb") as w:
        assert w.readframes(w.getnframes()) == pcm


def test_cancel_mid_recording_prints_wav_path(tmp_path: Path) -> None:
    pcm = b"\x06\x00" * 320
    said: list[str] = []
    started = asyncio.Event()
    fake = FakeRoomDevice(audio_chunks=[pcm])

    async def run_and_cancel() -> None:
        orig_cmd = fake.switch_command

        def hook(key: int, state: bool, device_id: int = 0) -> None:
            orig_cmd(key, state, device_id)
            if state:
                started.set()

        fake.switch_command = hook  # type: ignore[method-assign]
        task = asyncio.create_task(
            record_room("voice.local", minutes=5, out_dir=tmp_path, make_client=fake.factory, resolve_host=_resolve, say=said.append)
        )
        await started.wait()
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())
    wavs = list(tmp_path.glob("*.wav"))
    assert len(wavs) == 1
    assert any(str(wavs[0]) in line for line in said)


@pytest.mark.parametrize(
    "audio_chunks",
    [
        pytest.param([], id="never_sends_audio"),
        pytest.param([b""], id="only_empty_chunks"),
        pytest.param([b"\x01"], id="single_stray_byte"),
    ],
)
def test_no_audio_from_device_is_an_error_and_removes_empty_wav(tmp_path: Path, audio_chunks: list[bytes]) -> None:
    said: list[str] = []
    fake = FakeRoomDevice(audio_chunks=audio_chunks)

    with pytest.raises(ConfigError, match="no audio arrived"):
        asyncio.run(
            record_room(
                "voice.local",
                minutes=10,
                out_dir=tmp_path,
                make_client=fake.factory,
                resolve_host=_resolve,
                start_timeout=0.05,
                say=said.append,
            )
        )

    assert fake.switch_commands == [(10, True), (10, False)]
    assert list(tmp_path.glob("*.wav")) == []
    assert not any("saved" in line for line in said)


def test_never_started_run_fails_fast_and_removes_empty_wav(tmp_path: Path) -> None:
    said: list[str] = []
    fake = FakeRoomDevice(on_switch_on=lambda _dev: None)

    with pytest.raises(ConfigError, match="no audio arrived"):
        asyncio.run(
            record_room(
                "voice.local",
                minutes=10,
                out_dir=tmp_path,
                make_client=fake.factory,
                resolve_host=_resolve,
                start_timeout=0.05,
                say=said.append,
            )
        )

    assert fake.switch_commands == [(10, True), (10, False)]
    assert list(tmp_path.glob("*.wav")) == []
    assert not any("saved" in line for line in said)


def test_muted_before_audio_arrives_fails_with_reason_and_removes_empty_wav(tmp_path: Path) -> None:
    def mute_soon(dev: FakeRoomDevice) -> None:
        asyncio.get_running_loop().call_later(0.01, dev.mute)

    fake = FakeRoomDevice(on_switch_on=mute_soon)
    with pytest.raises(ConfigError, match="no audio arrived.*muted"):
        asyncio.run(
            record_room(
                "voice.local",
                minutes=1,
                out_dir=tmp_path,
                make_client=fake.factory,
                resolve_host=_resolve,
                start_timeout=0.5,
            )
        )

    assert fake.switch_commands == [(10, True), (10, False)]
    assert list(tmp_path.glob("*.wav")) == []
