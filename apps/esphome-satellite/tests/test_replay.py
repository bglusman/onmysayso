from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from esphome_satellite.hearing import Recorder
from esphome_satellite.replay import Run, load_requests, load_runs, replay
from espfakes import FakeDevice, Stt, Tts, config, noise, until
from librarian_client.settings import ConfigError
from librarian_voice.transport import EnergyVad
from test_session import SPEECH, TWO, running

PARTS = {"tts": Tts(), "vad_factory": EnergyVad}


async def recorded(tmp_path, *texts):
    dev = FakeDevice()
    env = {"LIBRARIAN_RAW_AUDIO_DIR": str(tmp_path), "LIBRARIAN_RAW_AUDIO_ACCOUNT": "*"}
    async with running(dev, Stt(*texts), environ=env, wake_words=TWO):
        for word in ("Hey Jarvis", "Okay Nabu"):
            await dev.wake(word)
            await dev.say(SPEECH)
            await until(lambda: dev.state == "IDLE")
    (call,) = tmp_path.iterdir()
    return call


async def test_a_recording_is_heard_again_by_the_same_people_and_compared(tmp_path):
    runs = [r for r in load_runs(await recorded(tmp_path, "lamp on", "", "and off")) if len(r.pcm) >= len(SPEECH)]
    assert [r.identity for r in runs] == [TWO["hey_jarvis"], TWO["okay_nabu"]]
    then = [{"device_id": "kitchen-voice", "heard": "lamp on", "ts": datetime.fromtimestamp(runs[0].at + 0.001, UTC).isoformat()}]
    lines: list[str] = []
    differ = await replay(config(wake_words=TWO), runs, before=then, stt=Stt("lamp on", "and off"), say=lines.append, **PARTS)
    out = "\n".join(lines)
    assert "asked  lamp on\n    before the same" in out and "asked  and off\n    before (not in the request log)" in out
    assert differ == 0
    then[0]["heard"] = "lamp off"
    assert await replay(config(wake_words=TWO), runs[:1], before=then, stt=Stt("lamp on"), say=lines.append, **PARTS) == 1


async def test_a_replay_is_not_recorded_again(tmp_path, monkeypatch):
    runs = load_runs(await recorded(tmp_path, "lamp on", "", "and off"))
    monkeypatch.setenv("LIBRARIAN_RAW_AUDIO_DIR", str(tmp_path))
    monkeypatch.setenv("LIBRARIAN_RAW_AUDIO_ACCOUNT", "*")
    await replay(config(wake_words=TWO), runs[:1], stt=Stt("lamp on"), say=lambda _: None, **PARTS)
    assert len(list(tmp_path.iterdir())) == 1


async def test_a_dead_speech_server_is_not_silence():
    class Dead:
        async def transcribe(self, pcm):
            raise OSError("no server")
    lines: list[str] = []
    assert await replay(config(wake_words=TWO), [Run(TWO["okay_nabu"], 0.0, SPEECH)], before=[], stt=Dead(), say=lines.append, **PARTS) == 1
    assert "SPEECH TO TEXT FAILED  OSError: no server" in "\n".join(lines) and "the same" not in "\n".join(lines)


async def test_a_recording_of_nobody_ends(tmp_path):
    lines: list[str] = []
    assert await replay(config(wake_words=TWO), [Run(TWO["okay_nabu"], 0.0, bytes(3200))], stt=Stt(), say=lines.append, **PARTS) == 0
    assert "asked  (nothing)" in "\n".join(lines)


def test_other_files_and_people_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="not a recording"):
        load_runs(tmp_path)
    (tmp_path / "events.jsonl").write_text(json.dumps({"event": "call_start"}))
    with pytest.raises(ConfigError, match="not a recording"):
        load_runs(tmp_path)
    with pytest.raises(ConfigError, match="no request log"):
        load_requests(tmp_path)


def test_a_recording_in_which_nobody_spoke_is_refused(tmp_path):
    recorder = Recorder(str(tmp_path / "raw"), "*")
    recorder.close()
    (call,) = (tmp_path / "raw").iterdir()
    with pytest.raises(ConfigError, match="nobody spoke"):
        load_runs(call)


async def test_an_account_the_configuration_does_not_know_is_refused():
    with pytest.raises(ConfigError, match="does not know"):
        await replay(config(), [Run("someone", 0.0, noise(0.1))], stt=Stt(), **PARTS)
