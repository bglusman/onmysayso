"""Voice recognition ([people]) in local-satellite, reusing the shared picker/config code from onmysayso_client."""

from __future__ import annotations

import asyncio
import json
import wave

import numpy as np
import pytest
import soundfile as sf
from satfakes import ACCOUNT, SPEECH_LEVEL, WAKE_LEVEL, Brain, FakeRoom, LoudWake, Stt, Tts, config, noise, parts, until, wake_and

from local_satellite.__main__ import check, main
from local_satellite.session import Session, recording_check
from onmysayso_client import people
from onmysayso_client.hearing import CeilingPicker, RecordingPicker, TurnSource
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, changing

ALEX, KID, SOMEONE, ROBIN = "office-alex", "office-kid", "office-someone", "office-robin"
PEOPLE = {"people": {"profiles": "/nowhere/voices.npz", "unknown": SOMEONE, "accounts": {"alex": ALEX, "kid": KID}}}

SIMULATED_TIME = True  # the room and the satellite share a made-up clock: see satfakes


class Picker:
    certain = True
    alike = True

    def __init__(self, *accounts: str) -> None:
        self.accounts = list(accounts)

    async def pick(self, pcm: bytes) -> str:
        return self.accounts.pop(0)


def _write_profiles(path, entries: dict[str, tuple[Role, np.ndarray]]) -> None:
    store = ProfileStore()
    for name, (role, vec) in entries.items():
        store.enroll(name, role, [vec])
    store.save(path)


def test_people_config_rules_and_who_line():
    cfg = config(**PEOPLE)
    assert cfg.account == SOMEONE
    assert {s.identity: s.ceiling for s in cfg.speakers()} == {SOMEONE: Tier.RESTRICTED, ALEX: Tier.ADULT, KID: Tier.ADULT}
    assert SOMEONE in cfg.who_line() and "not a lock" in cfg.who_line() and "restricted" in cfg.who_line()
    assert "ONE OF THEM" not in cfg.who_line()
    # [room] account is optional when [people] is set
    raw = {
        "device": {"input": "Desk Mic", "output": "Desk Speaker"},
        "room": {"name": "office", "kind": "private"},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "office-satellite", "token_env": "SAT_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 1}, "tts": {"host": "127.0.0.1", "port": 2},
        **PEOPLE,
    }
    from local_satellite.config import parse_config
    assert parse_config(raw).account == SOMEONE
    # Children always stay restricted and need an account of their own
    with_child = config(people=PEOPLE["people"] | {"children": ["kid"]})
    assert {s.identity: s.ceiling for s in with_child.speakers()}[KID] is Tier.RESTRICTED
    with pytest.raises(ConfigError, match="of their own"):
        config(people={"profiles": "/nowhere/v.npz", "accounts": {"kid": ALEX, "alex": ALEX}, "unknown": SOMEONE, "children": ["kid"]})
    # Explicit unknown_ceiling is shown in who_line
    open_cfg = config(people=PEOPLE["people"] | {"unknown_ceiling": "adult"})
    assert {s.identity: s.ceiling for s in open_cfg.speakers()}[SOMEONE] is Tier.ADULT
    assert "is adult" in open_cfg.who_line()


@pytest.mark.parametrize("change, problem", [
    ({"unknown": ""}, "lowercase account"),
    ({"accounts": {}}, "accounts is required"),
    ({"model": "bad"}, "model must be"),
    ({"profiles": ""}, "profiles is required"),
    ({"unknown_ceiling": "admin"}, "unknown_ceiling must be"),
    ({"sensitivity": "loose"}, "sensitivity must be"),
])
def test_bad_people_settings_are_reported(change, problem):
    with pytest.raises(ConfigError, match=problem):
        config(people=PEOPLE["people"] | change)


def test_without_people_config_and_speakers_are_unchanged():
    priv = config()
    assert priv.people is None and priv.account == ACCOUNT
    assert priv.speakers() == [priv.speaker()] and priv.speaker().ceiling is Tier.ADULT
    shared = config(room={"kind": "shared"})
    assert shared.speakers() == [shared.speaker()] and shared.speaker().ceiling is Tier.RESTRICTED


async def test_private_room_with_people_recognises_each_voice_and_caps_unknown_and_child(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(room={"kind": "private"}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, one", "two", "three"), Tts(0.3)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(ALEX, KID, SOMEONE), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.access) == 1 and not s.busy)
        for n in (2, 3):
            room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL, seed=n), np.zeros(16000, "<i2")]))
            await until(lambda n=n: len(brain.access) == n and not s.busy)
        assert [(a.person, a.profile) for a in brain.access] == [
            (ALEX, "adult"),
            (KID, "unknown"),
            (SOMEONE, "unknown"),
        ]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_shared_room_vs_private_room_session_carried_rights(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})

    class SessionSays:
        known_by = KnownBy("session", nearest="")
        certain = False
        alike = False

        async def pick(self, pcm: bytes) -> str:
            return ALEX

    for kind, expected in (("private", Tier.ADULT), ("shared", Tier.RESTRICTED)):
        cfg = config(room={"kind": kind}, people=PEOPLE["people"] | {"profiles": str(profiles)})
        assert cfg.people is not None
        picker = CeilingPicker(SessionSays(), cfg.people, private=kind == "private", unknown_ceiling=cfg.unknown_ceiling,
                               turn_source=lambda: TurnSource.FOLLOWUP)
        await picker.pick(b"")
        assert picker.ceiling is expected


async def test_stop_and_tv_timeout_close_all_people_windows(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(listening={"idle_s": 6.0}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, hello", "stop", "should not be heard"), Tts(0.2)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: brain.asked == ["hello"] and not s.busy)
        assert s.wake_gate.window_open(ALEX)
        room.speak(np.concatenate([noise(0.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: s.state_line().startswith("ASLEEP"), within_s=2.5)  # well under idle_s=6.0
        assert not s.wake_gate.window_open(ALEX) and not s.wake_gate.window_open(SOMEONE)
        room.speak(np.concatenate([noise(0.5, SPEECH_LEVEL, seed=3), np.zeros(16000, "<i2")]))
        await until(lambda: room.said_all)
        await asyncio.sleep(0.2)
        assert brain.asked == ["hello"]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_tv_cannot_keep_a_people_conversation_open(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(listening={"idle_s": 6.0, "conversation_max_s": 2.5}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, one", *["and now the news"] * 12), Tts(0.2)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(*[ALEX] * 15), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: brain.asked == ["one"])
        tv = np.concatenate([noise(0.7, SPEECH_LEVEL), np.zeros(12000, "<i2")])
        room.speak(np.concatenate([tv] * 7))
        await until(lambda: room.said_all, 20)
        assert 1 <= len(brain.asked) <= 4 and s.state_line().startswith("ASLEEP")
        assert not s.wake_gate.window_open(ALEX)
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_timer_for_an_enrolled_person_accepts_stop_without_wake_word(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(listening={"idle_s": 4.0}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("stop"), Tts(0.3)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        s.core._on_notify(ALEX, "timer", "Pick up Alex's private parcel.", None, None)
        await until(lambda: tts.said == ["A timer is done."] and not s._playing)
        assert s.transport._ear == ALEX and s.wake_gate.window_open(ALEX)
        room.speak(np.concatenate([noise(0.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: tts.said[-1] == "Okay." and not s._playing)
        assert not s.wake_gate.window_open(ALEX) and s.transport._ear == SOMEONE
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


def test_dynamic_role_change_and_missing_voice_at_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.eye(4)[0])
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0])})
    cfg = config(people=PEOPLE["people"] | {"profiles": str(profiles)})
    with pytest.raises(ConfigError, match="no enrolled voice for: kid"):
        Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **parts())
    with changing(profiles) as store:
        store.enroll("kid", Role.CHILD, [np.eye(4)[1]])
    s = Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **parts())
    assert s.core._person_picker is not None
    # Demote alex to child while running: next pick must return RESTRICTED.
    with changing(profiles) as store:
        store.enroll("alex", Role.CHILD, [np.eye(4)[0]])
    assert asyncio.run(s.core._person_picker.pick(bytes(48000))) == ALEX
    assert s.core._person_picker.ceiling is Tier.RESTRICTED


async def test_introductions_in_local_satellite(tmp_path, monkeypatch):
    def by_loudness(x):
        rms = float(np.sqrt(np.mean(np.square(x[len(x) // 4:len(x) // 2]))))
        return np.eye(8)[round(rms * 20)]

    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(8)[2])})
    monkeypatch.setattr(people, "load_embedder", lambda model: by_loudness)
    cfg = config(people={"profiles": str(profiles), "unknown": SOMEONE, "accounts": {"alex": ALEX}, "newcomers": {"robin": ROBIN}})

    def voice(k: int, seconds: float = 6.0) -> np.ndarray:
        return noise(seconds, k / 20 * 3 ** 0.5)

    said = ["Librarian, meet Robin.", "Yes.", *["A story."] * 4, "Yes.", "What time is it?"]
    speakers = [2, 6, 6, 6, 6, 6, 2, 6]
    room, brain, stt, tts = FakeRoom(), Brain(), Stt(*said), Tts(0.2)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        for i, (who, _text) in enumerate(zip(speakers, said, strict=True), 1):
            if i == 1:
                room.speak(np.concatenate([noise(0.5, WAKE_LEVEL), voice(who), np.zeros(16000, "<i2")]))
            else:
                room.speak(np.concatenate([voice(who), np.zeros(16000, "<i2")]))
            await until(lambda i=i: len(tts.said) >= i and not s.busy, 15)
        assert tts.said[0].startswith("Hi Robin") and brain.asked == ["What time is it?"]
        assert brain.access[-1].person == ROBIN and "robin" in ProfileStore.load(profiles).roles
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


@pytest.mark.parametrize("account", [ACCOUNT, SOMEONE])
def test_recording_with_people_refuses_unknown_or_unlisted_account(tmp_path, account):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": account, "SAT_TOKEN": "x"}
    cfg = config(recording={"consent": True}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    with pytest.raises(ConfigError, match="one of the voices|not an account of this device"):
        Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), picker=Picker(), **{**parts(), "environ": env})


async def test_recording_with_people_records_only_certain_turns_of_consenting_voice(tmp_path, monkeypatch):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    cfg = config(recording={"consent": True}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.eye(4)[0] if np.abs(x).max() > 0.35 else np.eye(4)[1])
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, one", "two"), Tts(0.2)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, **{**parts(), "environ": env})
    assert s.core._raw_audio_dir is None  # VoiceCore's single-speaker recorder is NOT used with [people]
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        # Turn 1: loud wake + loud speech -> alex (certain)
        room.speak(np.concatenate([noise(0.5, WAKE_LEVEL), noise(1.2, 0.5), np.zeros(16000, "<i2")]))
        await until(lambda: len(brain.access) == 1 and not s.busy)
        # Turn 2: quiet speech -> kid (certain), must NOT be recorded
        room.speak(np.concatenate([noise(1.2, 0.2), np.zeros(16000, "<i2")]))
        await until(lambda: len(brain.access) == 2 and not s.busy)
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
    assert [a.person for a in brain.access] == [ALEX, KID]
    (call,) = (tmp_path / "raw").iterdir()
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert [e["identity"] for e in events if e["event"] == "run_start"] == [ALEX]
    mic_name = next(e["file"] for e in events if e["event"] == "microphone_start")
    with wave.open(str(call / mic_name)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int)
    assert len(pcm) > 16000 and np.abs(pcm).max() > 0.35 * 32767


@pytest.mark.parametrize("off", [False, True])
async def test_recording_everyone_with_people_logs_recognized_events(tmp_path, off):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    cfg = config(room={"kind": "shared"}, recording={"consent": True}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, one", "two"), Tts(0.2)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(ALEX, SOMEONE), **{**parts(), "environ": env})
    brain.keeps_no_sound = off  # the device is set off the record
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.access) == 1 and not s.busy)
        room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL, seed=2), np.zeros(16000, "<i2")]))
        await until(lambda: len(brain.access) == 2 and not s.busy)
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
    (call,) = (tmp_path / "raw").iterdir()
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert [e["identity"] for e in events if e["event"] == "recognized"] == ([] if off else [ALEX, SOMEONE])


async def test_check_reports_known_voices_and_fails_when_missing(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace as NS

    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "robin": (Role.CHILD, np.eye(4)[1])})
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    monkeypatch.setattr("local_satellite.__main__.SoundDeviceBackend", lambda: NS(devices=lambda: [
        NS(name="Desk Mic", inputs=1, outputs=0, rate=16000, default_input=False, default_output=False),
        NS(name="Desk Speaker", inputs=0, outputs=2, rate=16000, default_input=False, default_output=False),
    ]))
    monkeypatch.setattr("local_satellite.__main__.build_spotter", lambda cfg: LoudWake())
    monkeypatch.setattr("local_satellite.__main__.silero_model", lambda cfg: tmp_path)
    monkeypatch.delenv("SAT_TOKEN", raising=False)
    monkeypatch.setattr("local_satellite.__main__.WyomingSynthesizer", lambda *a, **k: Tts())
    monkeypatch.setattr("local_satellite.__main__.WyomingTranscriber", lambda *a, **k: Stt("Librarian is ready."))

    cfg = config(people={"profiles": str(profiles), "unknown": SOMEONE, "accounts": {"alex": ALEX, "kid": KID}, "newcomers": {"robin": ROBIN}})
    assert await check(cfg) == 1
    assert "PROBLEM  [people] no enrolled voice for: kid" in capsys.readouterr().out

    with changing(profiles) as store:
        store.enroll("kid", Role.CHILD, [np.eye(4)[2]])
    assert await check(cfg) == 1  # only SAT_TOKEN is missing
    assert "ok       voices of alex, kid, robin" in capsys.readouterr().out


def test_learn_and_who_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    monkeypatch.setattr("local_satellite.__main__.load_config", lambda path: config(
        people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices")}))
    wav = str(tmp_path / "a.wav")
    sf.write(wav, np.full(32000, 0.1), 16000)
    assert main(["learn", "alex", "--role", "adult", wav]) == 0
    assert main(["who", wav]) == 0
    out = capsys.readouterr().out
    assert "learned 'alex' (adult)" in out and "a.wav: alex 1.00" in out


def test_no_app_imports_another_app():
    from pathlib import Path
    import ast
    for app, forbidden in (("local-satellite", "esphome_satellite"), ("esphome-satellite", "local_satellite")):
        for path in (Path(__file__).parents[2] / app / "src").rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(forbidden), path
                elif isinstance(node, ast.Import):
                    assert all(not a.name.startswith(forbidden) for a in node.names), path


async def test_a_trusted_wake_still_recognises_who_spoke(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0])})
    cfg = config(room={"kind": "private"}, people=PEOPLE["people"] | {"profiles": str(profiles)},
                 listening={"trust_wake_model": True, "phrases": ["okay say so"]})
    room, brain = FakeRoom(), Brain()
    s = Session(cfg, room, stt=Stt("what time is it"), tts=Tts(0.3), brain=brain, picker=Picker(ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))  # the model heard the phrase; the words written down do not hold it
        await until(lambda: len(brain.access) == 1 and not s.busy)
        assert [(a.person, a.profile) for a in brain.access] == [(ALEX, "adult")]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_followup_after_reply_longer_than_idle_s_is_answered(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(room={"kind": "private"}, listening={"idle_s": 1.5}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain, stt, tts = FakeRoom(), Brain(), Stt("Librarian, one", "two"), Tts(2.5)
    s = Session(cfg, room, stt=stt, tts=tts, brain=brain, picker=Picker(ALEX, ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.asked) == 1 and not s.busy)
        assert "no wake word needed" in s.state_line()
        room.speak(np.concatenate([noise(0.5, SPEECH_LEVEL, seed=2), np.zeros(16000, "<i2")]))
        await until(lambda: room.said_all)
        await until(lambda: len(brain.asked) == 2 and not s.busy, within_s=4.0)
        assert brain.asked == ["one", "two"] and s.transport._ear == ALEX
        assert [(a.person, a.profile) for a in brain.access] == [(ALEX, "adult"), (ALEX, "adult")]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_trusted_wake_after_unanswered_timer_is_answered(tmp_path, monkeypatch):
    monkeypatch.setattr("onmysayso_voice.transport.core.NOTIFY_FOLLOWUP_S", 0.5)
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(room={"kind": "private"}, people=PEOPLE["people"] | {"profiles": str(profiles)},
                 listening={"trust_wake_model": True, "phrases": ["okay say so"]})
    room, brain, tts = FakeRoom(), Brain(), Tts(0.2)
    s = Session(cfg, room, stt=Stt("what time is it"), tts=tts, brain=brain, picker=Picker(ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        s.core._on_notify(ALEX, "timer", "Pick up Alex's private parcel.", None, None)
        await until(lambda: tts.said == ["A timer is done."] and not s._playing)
        assert s.transport._ear == ALEX and s.wake_gate.window_open(ALEX)
        await until(lambda: not s.wake_gate.window_open(ALEX) and s.state_line().startswith("ASLEEP"))
        ear_before_wake = s.transport._ear
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.asked) == 1 and not s.busy, within_s=4.0)
        assert brain.asked == ["what time is it"] and ear_before_wake == SOMEONE
        assert [(a.person, a.profile) for a in brain.access] == [(ALEX, "adult")]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_late_person_event_does_not_switch_stream_during_next_turn(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(room={"kind": "private"}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    s = Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(0.2), brain=Brain(), picker=Picker(), **parts())
    s._event("turn", "start")
    s._event("turn", "start")
    s._event("person", KID)
    assert s.transport._ear == SOMEONE and s.transport.speaker.identity == SOMEONE
    s._event("turn", "heard")
    s._event("person", KID)
    assert s.transport._ear == KID and s.transport.speaker.identity == KID
    s._event("turn", "heard")
    # Also: _woke resets ear if a wake ever fires before in_conversation ran.
    s._woke()
    assert s.transport._ear == SOMEONE


async def test_trusted_wake_resets_ear_even_without_prior_in_conversation(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(room={"kind": "private"}, people=PEOPLE["people"] | {"profiles": str(profiles)},
                 listening={"trust_wake_model": True, "phrases": ["okay say so"]})
    s = Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(0.2), brain=Brain(), picker=Picker(), **parts())
    s.transport.announcing_for(ALEX)
    assert s.transport._ear == ALEX
    s._woke()
    assert s.transport._ear == SOMEONE and s.wake_gate.window_open(SOMEONE)


@pytest.mark.parametrize(("kind", "profile"), [("private", "adult"), ("shared", "unknown")])
async def test_a_follow_up_only_carried_on_from_somebody_keeps_their_rights_only_in_a_private_room(tmp_path, kind, profile):
    """A child's "yes" right after an adult, in a shared room, must not run as the adult. Through the whole program."""
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0])})

    class CarriedOn(Picker):
        known_by = KnownBy("session", nearest="")
        certain = alike = False

    cfg = config(room={"kind": kind}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain = FakeRoom(), Brain()
    s = Session(cfg, room, stt=Stt("Librarian, yes"), tts=Tts(0.3), brain=brain, picker=CarriedOn(ALEX), **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.access) == 1 and not s.busy)
        assert (brain.access[0].person, brain.access[0].profile) == (ALEX, profile)
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_closing_stop_through_ceiling_and_recording_picker_does_not_record(tmp_path):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})

    class SpyRecorder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, KnownBy | None, bool]] = []

        def recognized(self, account: str, pcm: bytes, known: KnownBy | None = None, *, certain: bool = False) -> None:
            self.calls.append((account, known, certain))

    class CertainPicker(Picker):
        def __init__(self, *accounts: str) -> None:
            super().__init__(*accounts)
            self.known_by = KnownBy("voice")

    class FlagBrain(Brain):
        def __init__(self) -> None:
            super().__init__()
            self.flags = {KID: (False, True)}

        def turn_flags(self, identity: str) -> tuple[bool, bool]:
            return self.flags.get(identity, (False, False))

    cfg = config(room={"kind": "shared"}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    recorder = SpyRecorder()
    recording = RecordingPicker(CertainPicker(ALEX, KID), recorder)
    room, brain = FakeRoom(), FlagBrain()
    s = Session(cfg, room, stt=Stt("stop", "stop"), tts=Tts(0.1), brain=brain, picker=recording, **parts())
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        # First turn: ALEX (not flagged) says "stop" while KID is flagged -> closes window, nothing recorded.
        s.wake_gate.open_window(SOMEONE, 30.0)
        room.speak(wake_and(0.5))
        await until(lambda: not s.wake_gate.window_open(SOMEONE) and not s.busy)
        assert recorder.calls == []
        assert recording._pending is None
        # Second turn: KID (flagged) says "stop" -> forwarded to core, recorded once.
        s.wake_gate.open_window(SOMEONE, 30.0)
        room.speak(wake_and(0.5))
        await until(lambda: len(brain.access) == 1 and not s.busy)
        assert [c[0] for c in recorder.calls] == [KID]
        assert brain.access[0].person == KID
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_recording_picker_forwards_commit_pick_to_inner():
    class Inner:
        accepts_defer = True
        known_by = KnownBy("voice")
        certain = True
        alike = True

        def __init__(self) -> None:
            self.commits = 0
            self.discards = 0
            self.saw_defer: list[bool] = []

        async def pick(self, pcm: bytes, *, defer: bool = False) -> str:
            self.saw_defer.append(defer)
            return ALEX

        def commit_pick(self) -> None:
            self.commits += 1

        def discard_pick(self) -> None:
            self.discards += 1

    class SpyRec:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def recognized(self, account: str, pcm: bytes, known: KnownBy | None = None, *, certain: bool = False) -> None:
            self.calls.append(account)

    inner, rec = Inner(), SpyRec()
    rp = RecordingPicker(inner, rec)
    assert await rp.pick(b"\x00\x00", defer=True) == ALEX
    assert inner.saw_defer == [True] and inner.commits == 0 and rec.calls == []
    rp.commit_pick()
    assert inner.commits == 1 and rec.calls == [ALEX]
    assert await rp.pick(b"\x00\x00", defer=True) == ALEX
    rp.discard_pick()
    assert inner.discards == 1 and inner.commits == 1 and rec.calls == [ALEX]


async def test_closing_stop_through_real_recorder_and_introductions_skips_recording_practice_and_unclear(tmp_path, monkeypatch):
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    cfg = config(
        room={"kind": "shared"},
        recording={"consent": True},
        people=PEOPLE["people"] | {"profiles": str(profiles), "still_learning": True},
    )
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.eye(4)[0] if np.abs(x).max() > 0.35 else np.eye(4)[1])

    class FlagBrain(Brain):
        def __init__(self) -> None:
            super().__init__()
            self.flags = {KID: (False, True)}

        def turn_flags(self, identity: str) -> tuple[bool, bool]:
            return self.flags.get(identity, (False, False))

    room, brain = FakeRoom(), FlagBrain()
    s = Session(cfg, room, stt=Stt("stop"), tts=Tts(0.1), brain=brain, **{**parts(), "environ": env})
    intro = s._brain
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        s.wake_gate.open_window(SOMEONE, 30.0)
        room.speak(np.concatenate([noise(0.5, WAKE_LEVEL), noise(1.2, 0.5), np.zeros(16000, "<i2")]))
        await until(lambda: not s.wake_gate.window_open(SOMEONE) and not s.busy)
        assert not intro._practice
        assert intro._voices._picker._last is None
        assert intro._voices._picker._unclear == []
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
    (call,) = (tmp_path / "raw").iterdir()
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert [e for e in events if e["event"] == "run_start"] == []


def test_session_includes_persisted_voice_introduced_speakers_with_stored_roles(tmp_path):
    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(4)[0]])
    store.enroll("robin", Role.TEEN, [np.eye(4)[2]])
    store.mark_introduced("robin", by="alex", day="2026-12-01", at=1.0, account="voice-robin-aabbccdd")
    store.save(profiles)
    cfg = config(room={"kind": "shared"}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    s = Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(0.1), brain=Brain(), picker=Picker(ALEX, SOMEONE), **parts())
    ceilings = {sp.identity: sp.ceiling for sp in s.transport.speakers}
    assert ceilings["voice-robin-aabbccdd"] is Tier.TEEN


async def test_without_the_voice_model_the_satellite_starts_and_everybody_is_unknown(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    cfg = config(people=PEOPLE["people"] | {"profiles": str(profiles)})
    room, brain = FakeRoom(), Brain()
    s = Session(cfg, room, stt=Stt("Librarian, what time is it?"), tts=Tts(0.2), brain=brain, **parts())
    assert "NO VOICE RECOGNITION" in s.state_line()
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        room.speak(wake_and(1.0))
        await until(lambda: brain.asked)
        assert brain.access[-1].person == SOMEONE and brain.access[-1].profile == "unknown"
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


@pytest.mark.parametrize("people_too", [False, True])
@pytest.mark.parametrize("folder", ["others can read it", "not writable", "cannot be made"])
def test_recording_that_cannot_be_written_refuses_to_start(tmp_path, monkeypatch, folder, people_too):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.array([1.0, 0.0])), "kid": (Role.CHILD, np.array([0.0, 1.0]))})
    raw = tmp_path / "raw"
    if folder == "cannot be made":
        (tmp_path / "locked").mkdir(mode=0o500)
        raw = tmp_path / "locked" / "raw"
    else:
        raw.mkdir()
        raw.chmod(0o755 if folder == "others can read it" else 0o500)
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(raw), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*", "SAT_TOKEN": "x"}
    sections = {"people": PEOPLE["people"] | {"profiles": str(profiles)}} if people_too else {}
    cfg = config(recording={"consent": True}, room={"kind": "private", "name": "office", "account": ACCOUNT}, **sections)
    with pytest.raises(ConfigError, match=f"raw audio directory {raw}"):
        Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **{**parts(), "environ": env})


def test_one_persons_recording_says_it_writes_nothing_without_the_voice_model(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, {"alex": (Role.ADULT, np.eye(4)[0]), "kid": (Role.CHILD, np.eye(4)[1])})
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX, "SAT_TOKEN": "x"}
    cfg = config(recording={"consent": True}, people=PEOPLE["people"] | {"profiles": str(profiles)})
    s = Session(cfg, FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **{**parts(), "environ": env})
    assert "NOT RECORDING" in s.state_line() and "[RECORDING]" not in s.state_line() and "NOT RECORDING" in caplog.text


def test_check_says_when_the_recording_folder_cannot_be_made(tmp_path, monkeypatch, capsys):
    (tmp_path / "locked").mkdir(mode=0o500)
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "locked" / "raw"))
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", "*")
    cfg = config(recording={"consent": True}, room={"kind": "private", "name": "office", "account": ACCOUNT})
    with pytest.raises(ConfigError, match="cannot create raw audio directory"):
        recording_check(cfg)
