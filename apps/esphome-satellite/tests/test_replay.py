from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from esphome_satellite import people
from esphome_satellite.hearing import Recorder
from esphome_satellite.replay import Run, load_requests, load_runs, replay
from espfakes import FakeDevice, Stt, Tts, config, noise, until
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.policy import ProfileStore, Role
from onmysayso_voice.transport import EnergyVad
from test_session import SPEECH, TWO, running

PARTS = {"tts": Tts(), "vad_factory": EnergyVad}


async def recorded(tmp_path, *texts):
    dev = FakeDevice()
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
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


@pytest.mark.parametrize("later_s, whose", [(5, "k-alex"), (3600, "k-someone")])  # the pause between them counts as it did live
async def test_a_replay_gives_a_weak_turn_to_the_person_before_as_the_live_run_does(tmp_path, monkeypatch, later_s, whose):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    marks = [np.array([1.0, 0.0]), np.array([0.35, 0.94])]  # Alex, and then hardly
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: marks.pop(0) if len(marks) > 1 else marks[0])
    runs = [replace(r, identity="k-someone", pcm=noise(2.0) + bytes(32000 * 2)) for r in load_runs(await recorded(tmp_path / "raw", "one", "", "two")) if len(r.pcm) >= len(SPEECH)]
    runs[1] = replace(runs[1], at=runs[0].at + later_s)
    cfg = config(people={"profiles": str(tmp_path / "v.npz"), "unknown": "k-someone", "accounts": {"alex": "k-alex"}})
    lines: list[str] = []
    await replay(cfg, runs, stt=Stt("one", "two"), say=lines.append, **PARTS)
    assert [line.split()[-1] for line in lines if " s  " in line] == ["k-alex", whose]


async def test_a_replay_is_not_recorded_again(tmp_path, monkeypatch):
    runs = load_runs(await recorded(tmp_path, "lamp on", "", "and off"))
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path))
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", "*")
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


async def test_a_replay_is_not_recorded_again_when_the_file_turns_recording_on(tmp_path):
    runs = load_runs(await recorded(tmp_path / "call", "lamp on", "", "and off"))
    table = {"enabled": True, "consent": True, "dir": str(tmp_path / "again")}
    await replay(config(wake_words=TWO, recording=table), runs[:1], stt=Stt("lamp on"), say=lambda _: None, **PARTS)
    assert not (tmp_path / "again").exists()
