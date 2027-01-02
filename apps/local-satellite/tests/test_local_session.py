"""The whole satellite on a fake room, with the real ``VoiceCore``, wake gate, echo policy and echo canceller."""

import asyncio
import os
import glob
import shutil

import numpy as np
import pytest
from satfakes import (
    ACCOUNT, SPEECH_LEVEL, WAKE_LEVEL, Brain, FakeRoom, Stt, Tts, config, noise, parts, until, wake_and,
)

from onmysayso_client.settings import ConfigError
from onmysayso_voice.transport.raw_audio import CallAudioLog, RawAudioCapture, recording_env
from onmysayso_voice.speakerid.access import PROFILES
from local_satellite.session import Session

SIMULATED_TIME = True  # the room and the satellite share a made-up clock: see satfakes


class Running:
    def __init__(self, room, cfg=None, **kw):
        self.room = room
        self.stt, self.tts, self.brain = kw.pop("stt"), kw.pop("tts", None) or Tts(), kw.pop("brain", None) or Brain()
        if cfg is None:  # a setup that records has the household's consent
            recording = "ONMYSAYSO_RAW_AUDIO_DIR" in (kw.get("environ") or {})
            cfg = config(recording={"consent": True}) if recording else config()
        self.s = Session(cfg, room, stt=self.stt, tts=self.tts, brain=self.brain, **parts(**kw))

    async def __aenter__(self):
        self.task = asyncio.create_task(self.s.run())
        await until(lambda: self.s.transport.audio.up or self.task.done())
        await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *exc):
        self.s.quit()
        await asyncio.wait_for(self.task, 5)


async def test_talk_without_the_wake_phrase_is_never_transcribed_and_a_wake_gets_a_tone_and_an_answer():
    async with Running(FakeRoom(), stt=Stt("Librarian, what time is it?")) as r:
        r.room.speak(np.concatenate([noise(1.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.2)
        assert r.stt.heard == [] and r.s.state_line().startswith("ASLEEP")
        assert not np.abs(r.room.played).max() > 0.001
        r.room.speak(wake_and())
        await until(lambda: r.s.gate.wakes == 1)
        await until(lambda: np.abs(r.room.played).max() > 0.01)  # the tone, before anything was transcribed
        assert r.stt.heard == []
        await until(lambda: r.tts.said == ["Here is the answer."] and not r.s._playing)
        assert r.brain.asked == ["what time is it?"]
        assert r.s.state_line().startswith("LISTENING")


async def test_a_follow_up_needs_no_phrase_until_the_window_closes():
    async with Running(FakeRoom(), config(listening={"idle_s": 4.0}), stt=Stt("Librarian, one", "two", "three")) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.tts.said) == 1 and not r.s._playing)
        await asyncio.sleep(0.5)
        r.room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.brain.asked == ["one", "two"] and len(r.tts.said) == 2 and not r.s._playing)
        await until(lambda: r.s.state_line().startswith("ASLEEP"))
        r.room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.3)
        assert r.brain.asked == ["one", "two"]


async def test_a_television_cannot_keep_a_conversation_going_for_ever():
    cfg = config(listening={"idle_s": 6.0, "conversation_max_s": 3.0})
    async with Running(FakeRoom(), cfg, stt=Stt("Librarian, one", *["and now the news"] * 20), tts=Tts(0.3)) as r:
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"])
        tv = np.concatenate([noise(0.8, SPEECH_LEVEL), np.zeros(12000, "<i2")])
        r.room.speak(np.concatenate([tv] * 8))
        await until(lambda: r.room.said_all, 20)
        assert 2 <= len(r.brain.asked) <= 5 and r.s.state_line().startswith("ASLEEP")


async def test_nor_where_the_transcript_alone_finds_the_phrase():
    cfg = config(listening={"idle_s": 6.0, "conversation_max_s": 3.0, "wake": "transcript", "allow_pre_wake_transcription": True})
    async with Running(FakeRoom(), cfg, stt=Stt("Librarian, one", *["and now the news"] * 20), tts=Tts(0.3), spotter=None) as r:
        tv = np.concatenate([noise(0.8, SPEECH_LEVEL), np.zeros(12000, "<i2")])
        r.room.speak(np.concatenate([tv] * 9))
        await until(lambda: r.room.said_all, 20)
        assert 2 <= len(r.brain.asked) <= 5 < len(r.stt.heard)


async def test_the_core_is_not_connected_before_an_overdue_timer_can_be_spoken():
    class Connected(Brain):
        sink = None
        def __init__(self):
            super().__init__()
            self.had_sink = []

        def set_notify_sink(self, sink):
            self.sink = sink

        async def ensure_connected(self, account):
            self.had_sink.append(self.sink is not None)

    async with Running(FakeRoom(), stt=Stt(), brain=Connected()) as r:
        await until(lambda: r.brain.had_sink)
    assert r.brain.had_sink == [True]


async def test_a_false_acoustic_wake_is_dropped_by_the_transcript_check_and_goes_back_to_sleep():
    async with Running(FakeRoom(), stt=Stt("the library and the barbarian")) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.stt.heard) == 1)
        await until(lambda: r.s.state_line().startswith("ASLEEP"))
        assert r.brain.asked == [] and r.tts.said == []


async def test_mute_mode_never_answers_its_own_loud_echo():
    room = FakeRoom(echo=1.0)
    async with Running(room, stt=Stt("Librarian, go", "I heard myself"), tts=Tts(2.0)) as r:
        room.speak(wake_and())
        await until(lambda: r.tts.said and not r.s._playing, 12)
        await asyncio.sleep(1.2)
        assert len(r.stt.heard) == 1 and r.brain.asked == ["go"]


async def test_mute_mode_hears_the_whole_of_an_answer_that_starts_right_after_the_reply():
    room = FakeRoom(echo=1.0)
    async with Running(room, stt=Stt("Librarian, one", "two")) as r:
        room.speak(wake_and())
        await until(lambda: r.tts.said and not r.s._playing, 12)
        await asyncio.sleep(0.2)
        room.speak(np.concatenate([noise(0.9, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: len(r.stt.heard) == 2)
        heard = np.abs(np.frombuffer(r.stt.heard[1], "<i2").astype(np.float32)) / 32768
        assert (heard > 0.02).sum() > 0.8 * (np.abs(noise(0.9, SPEECH_LEVEL).astype(np.float32)) / 32768 > 0.02).sum()


async def test_mute_drops_a_sentence_that_waits_for_its_rest():
    async with Running(FakeRoom(), config(listening={"unfinished_wait_s": 1.0}), stt=Stt("Librarian, turn off all the")) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.stt.heard) == 1, 10)
        await asyncio.sleep(0.1)
        await r.s.set_mute(True)
        await asyncio.sleep(1.3)
        assert r.brain.asked == []


async def test_with_an_echo_cancelling_device_a_spoken_stop_cuts_the_reply():
    async with Running(FakeRoom(), config(echo={"mode": "device"}), stt=Stt("Librarian, talk", "stop"), tts=Tts(6.0)) as r:
        r.room.speak(wake_and())
        cuts = _count_cuts(r)
        await until(lambda: r.s._playing and r.room.sounding())
        await asyncio.sleep(0.6)
        assert r.s._playing and r.room.sounding()
        r.room.speak(np.concatenate([noise(0.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: cuts, 3.0)
        await until(lambda: r.tts.said[-1] == "Okay.", 2.0)  # "stop" was heard as the end of the conversation
        assert r.brain.asked == ["talk"]


async def test_a_murmur_silences_a_reply_until_it_is_known_to_be_one():
    async with Running(FakeRoom(), config(echo={"mode": "device"}), stt=Stt("Librarian, talk", "um"), tts=Tts(4.0)) as r:
        r.room.speak(wake_and())
        await until(lambda: r.s._playing and r.room.sounding())
        await asyncio.sleep(0.6)
        r.room.speak(np.concatenate([noise(0.8, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: not r.room.sounding(), 2)
        assert r.s._playing
        await until(r.room.sounding, 3)


async def test_words_cut_a_reply_and_a_murmur_does_not():
    for said, answers in (("um", ["talk"]), ("what about tomorrow", ["talk", "what about tomorrow"])):  # the recogniser reads a long one twice
        async with Running(FakeRoom(), config(echo={"mode": "device"}), stt=Stt("Librarian, talk", said, said), tts=Tts(4.0)) as r:
            cuts = _count_cuts(r)
            r.room.speak(wake_and())
            await until(lambda r=r: r.s._playing and r.room.sounding())
            await asyncio.sleep(0.6)
            r.room.speak(np.concatenate([noise(2.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))  # goes on after it was understood
            await until(lambda r=r: len(r.stt.heard) == 2)
            # A sentence that goes on after it has cut the reply leaves nothing running for a while: wait for what it leads to.
            await until(lambda r=r, a=answers: len(r.brain.asked) == len(a) and not r.s.busy, 12)
            assert r.brain.asked == answers and len(cuts) == len(answers) - 1


def test_interruption_uses_the_call_agents_settings_and_asks_the_speech_model_only_where_it_listens():
    def core(**echo):
        return Session(config(echo=echo), FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **parts()).core

    device = core(mode="device")
    assert (device._barge_words, device._barge_verify_ms, device._barge_voice_ms) == (2, 700, 240)
    assert device._policy._inner._min == 250 and device._voice_gate is not None
    assert core(mode="mute")._voice_gate is None
    assert core(mode="device", barge_in_voice_ms=0)._voice_gate is None
    assert core(mode="device")._barge_pause and not core(mode="device", barge_in_pause=False)._barge_pause
    assert core(mode="device", barge_in_min_words=0)._voice_gate is None


async def test_software_echo_cancelling_lets_a_reply_finish_over_its_own_echo():
    assert await _cuts("device") >= 1  # the same room without cancelling: the reply cuts itself off
    assert await _cuts("software") == 0


def _count_cuts(r):
    cuts, event = [], r.s.core._on_event
    r.s.core._on_event = lambda e, d: (cuts.append(e) if e == "cut" else None, event(e, d))
    return cuts


async def _cuts(mode):
    room = FakeRoom(echo=0.4)
    async with Running(room, config(echo={"mode": mode, "barge_in_min_words": 0}), stt=Stt("Librarian, talk", "echo"), tts=Tts(3.0)) as r:
        cuts = _count_cuts(r)
        room.speak(wake_and())
        await until(lambda: r.tts.said and not r.s._playing, 12)
        assert r.brain.asked == ["talk"]
    return len(cuts)


async def test_a_microphone_without_permission_is_said_not_left_a_mystery():
    async with Running(FakeRoom(), stt=Stt()) as r:
        assert "only silence" not in r.s.state_line()
        r.s.transport._heard(bytes(2 * 16000 * 6))
        assert "only silence" in r.s.state_line()
        r.s.transport._heard(noise(0.01, 0.01).tobytes())
        assert "only silence" not in r.s.state_line()


async def test_local_transport_logs_mic_level_and_warns_when_flat(caplog):
    import logging
    from onmysayso_client.hearing import MicLevelLog

    now = [0.0]
    async with Running(FakeRoom(), stt=Stt()) as r:
        r.s.transport.mic_level = MicLevelLog(clock=lambda: now[0], logger=logging.getLogger("local_satellite.transport"))
        with caplog.at_level(logging.INFO, logger="local_satellite.transport"):
            r.s.transport._heard(bytes(3200))
            now[0] = 60.0
            r.s.transport._heard(bytes(3200))
            assert any("flat" in rec.message and "-96.0 dBFS" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records)
            caplog.clear()
            now[0] = 120.0
            r.s.transport._heard(noise(0.05, 0.1).tobytes())
            assert any("microphone input level:" in rec.message and "dBFS" in rec.message and rec.levelno == logging.INFO for rec in caplog.records)


async def test_the_stop_key_ends_a_reply_when_the_microphone_cannot():
    async with Running(FakeRoom(), stt=Stt("Librarian, talk"), tts=Tts(6.0)) as r:
        r.room.speak(wake_and())
        await until(lambda: r.s._playing and r.room.sounding())
        await r.s.interrupt()
        await until(lambda: not r.s._playing, 1)
        await until(lambda: not r.room.sounding(), 1)


async def test_mute_closes_the_microphone_and_drops_the_sentence_it_interrupts():
    async with Running(FakeRoom(), stt=Stt("Librarian, one")) as r:
        r.room.speak(np.concatenate([noise(0.5, WAKE_LEVEL), noise(3, SPEECH_LEVEL)]))
        await until(lambda: r.s.gate.is_open)
        await r.s.set_mute(True)
        assert r.s.state_line().startswith("MUTED") and r.s.transport.audio._in is None
        r.room._said = np.zeros(0, np.float32)
        await r.s.set_mute(False)
        r.room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.2)
        assert r.stt.heard == []  # neither the half sentence nor what was said after it: the phrase is needed again
        assert r.s.state_line().startswith("ASLEEP")
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"])


async def test_a_mute_while_the_sentence_is_being_transcribed_still_needs_the_phrase_afterwards():
    class Slow(Stt):
        async def transcribe(self, pcm):
            text = await super().transcribe(pcm)
            await asyncio.sleep(0.5)
            return text

    async with Running(FakeRoom(), stt=Slow("Librarian, one", "no phrase here")) as r:
        r.room.speak(wake_and())
        await until(lambda: r.stt.heard)
        await r.s.set_mute(True)
        await until(lambda: r.brain.asked == ["one"] and r.tts.said and not r.s.busy)
        await r.s.set_mute(False)
        r.room.speak(np.concatenate([noise(0.6, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.2)
        assert len(r.stt.heard) == 1 and r.s.state_line().startswith("ASLEEP")


async def test_unplugging_mid_sentence_loses_only_that_sentence_and_the_session_goes_on():
    async with Running(FakeRoom(), stt=Stt("Librarian, after")) as r:
        r.room.speak(np.concatenate([noise(0.5, WAKE_LEVEL), noise(3, SPEECH_LEVEL)]))
        await until(lambda: r.s.gate.is_open)
        r.room.plugged.discard("Desk Mic")
        await until(lambda: r.s.state_line().startswith("NO AUDIO"))
        r.room._said = np.zeros(0, np.float32)
        r.room.plugged.add("Desk Mic")
        await until(lambda: not r.s.state_line().startswith("NO AUDIO"))
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["after"])
        assert len(r.stt.heard) == 1


async def test_a_private_room_is_its_owner_and_a_shared_room_is_nobody():
    for kind, profile in (("private", "adult"), ("shared", "unknown")):
        async with Running(FakeRoom(), config(room={"kind": kind}), stt=Stt("Librarian, hi")) as r:
            r.room.speak(wake_and())
            await until(lambda r=r: r.brain.asked)
            assert r.brain.access[0].profile == profile and r.brain.access[0].person == ACCOUNT
            assert not r.brain.access[0].caps & ~PROFILES[profile]


# ---------------------------------------------------------------------------------------------------- the recorder


def recorder_env(tmp_path, account=ACCOUNT):
    return {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": account}


async def test_the_recorder_is_off_by_default_and_when_on_holds_nothing_from_before_the_wake(tmp_path):
    async with Running(FakeRoom(), stt=Stt()) as r:
        assert not r.s.recording and r.s.core._raw_audio_dir is None
    async with Running(FakeRoom(), stt=Stt("Librarian, hi"), environ=recorder_env(tmp_path)) as r:
        assert "RECORDING" in r.s.state_line()
        r.room.speak(np.concatenate([noise(2.0, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.1)
        (mic,) = [f for f in glob.glob(f"{tmp_path}/raw/*/*.wav") if _is_mic(f, tmp_path)]
        assert _seconds(mic) < 0.1
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked)
    assert 1.0 < _seconds(mic) < 10


async def test_a_device_set_off_the_record_writes_no_sound_at_all(tmp_path):
    async with Running(FakeRoom(), stt=Stt("Librarian, hi"), environ=recorder_env(tmp_path)) as r:
        r.brain.keeps_no_sound = True
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked and not r.s.busy)
        (mic,) = [f for f in glob.glob(f"{tmp_path}/raw/*/*.wav") if _is_mic(f, tmp_path)]
        assert _seconds(mic) < 0.01


async def test_everyone_may_be_recorded_and_the_state_line_says_when_nothing_is_while_the_core_debugs(tmp_path):
    async with Running(FakeRoom(), stt=Stt(), environ=recorder_env(tmp_path, "*")) as r:
        assert "[RECORDING]" in r.s.state_line()
    async with Running(FakeRoom(), stt=Stt()) as r:
        r.brain.sound_not_saved = True
        assert "NOT RECORDED" in r.s.state_line()


async def test_a_recorder_that_could_not_start_is_not_shown_as_recording(tmp_path, monkeypatch):
    def full(*a, **k):  # a folder that is wrong at the start refuses it (test_people.py); this one fails after that
        raise OSError("disk full")

    monkeypatch.setattr("onmysayso_voice.transport.core.CallAudioLog", full)
    async with Running(FakeRoom(), stt=Stt(), environ=recorder_env(tmp_path)) as r:
        await until(lambda: "NOT RECORDING" in r.s.state_line())


def _disk_full(*a, **k):
    raise OSError(28, "No space left on device")


async def test_a_disk_that_fills_up_during_a_call_is_no_longer_shown_as_recording(tmp_path, monkeypatch):
    async with Running(FakeRoom(), stt=Stt("Librarian, hi"), environ=recorder_env(tmp_path)) as r:
        assert "[RECORDING]" in r.s.state_line()
        monkeypatch.setattr("wave.Wave_write.writeframesraw", _disk_full)
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked)  # the call goes on
        assert "NOT RECORDING" in r.s.state_line() and "[RECORDING]" not in r.s.state_line()


async def test_a_track_that_cannot_be_opened_is_not_shown_as_recording(tmp_path, monkeypatch):
    monkeypatch.setattr("onmysayso_voice.transport.core.RawAudioCapture", _disk_full)  # the recording itself opens
    async with Running(FakeRoom(), stt=Stt(), environ=recorder_env(tmp_path)) as r:
        await until(lambda: "NOT RECORDING" in r.s.state_line())


@pytest.mark.parametrize("gone", ["deleted", "moved away"])
async def test_a_recording_folder_that_is_gone_is_noticed_with_the_next_turn(tmp_path, gone):
    async with Running(FakeRoom(), stt=Stt("Librarian, hi"), environ=recorder_env(tmp_path)) as r:
        assert "[RECORDING]" in r.s.state_line()
        if gone == "deleted":
            shutil.rmtree(tmp_path / "raw")
        else:
            (tmp_path / "raw").rename(tmp_path / "bin")  # as a desktop's trash does: the open file is still there
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked)
        assert "NOT RECORDING" in r.s.state_line() and "[RECORDING]" not in r.s.state_line()


async def test_a_recording_covers_a_day_at_most_so_that_old_ones_can_expire(tmp_path):
    async with Running(FakeRoom(), config(listening={"idle_s": 1.0}, recording={"consent": True}), stt=Stt("Librarian, one", "Librarian, two"),
                       environ=recorder_env(tmp_path)) as r:
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"] and not r.s.busy and r.s.state_line().startswith("ASLEEP"))
        first = r.s.core._audio_log
        first.opened -= 90_000
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one", "two"] and not r.s.busy)
        assert r.s.core._audio_log.path != first.path
    days = sorted((tmp_path / "raw").iterdir())
    assert len(days) == 2
    for day in days:  # each has its own microphone and reply
        assert sum(_seconds(f) > 0.4 for f in day.glob("*.wav")) == 2


def _is_mic(path, tmp_path):
    import json
    from pathlib import Path
    events = [json.loads(line) for line in next(Path(tmp_path, "raw").glob("*/events.jsonl")).read_text().splitlines()]
    return any(e["event"] == "microphone_start" and path.endswith(e["file"]) for e in events)


def _seconds(path):
    import os
    return (os.path.getsize(path) - 44) / 32000


def test_a_recorder_never_runs_where_everything_said_would_reach_it(tmp_path):
    for wake in ({"wake": "off"}, {"wake": "transcript", "allow_pre_wake_transcription": True}):
        with pytest.raises(ConfigError, match="all day"):
            Session(config(listening=wake, recording={"consent": True}), FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **parts(environ=recorder_env(tmp_path)))


@pytest.mark.parametrize(("env", "kind", "why"), [
    ({"ONMYSAYSO_RAW_AUDIO_DIR": "/x"}, "private", "ONMYSAYSO_RAW_AUDIO_ACCOUNT"),
    ({"ONMYSAYSO_RAW_AUDIO_DIR": "/x", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "someone-else"}, "private", "another account"),
    ({"ONMYSAYSO_RAW_AUDIO_DIR": "/x", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}, "shared", "shared room"),
    ({"ONMYSAYSO_RAW_AUDIO_DIR": "/x", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}, "shared", "consent"),
    ({"ONMYSAYSO_RAW_AUDIO_DIR": "/x", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}, "private", "consent"),
])
def test_a_recorder_that_is_set_up_wrong_stops_the_start(env, kind, why):
    with pytest.raises(ConfigError, match=why):
        Session(config(room={"kind": kind}, recording={"consent": why != "consent"}), FakeRoom(), stt=Stt(), tts=Tts(), brain=Brain(), **parts(environ=env))


def test_a_missing_token_stops_the_start():
    with pytest.raises(ConfigError, match="SAT_TOKEN"):
        Session(config(), FakeRoom(), stt=Stt(), tts=Tts(), **parts())


async def test_a_call_in_another_app_closes_the_microphone_and_it_comes_back_afterwards():
    call: list[str | None] = [None]
    async with Running(FakeRoom(), stt=Stt("Librarian, one"), mic_in_use=lambda: call[0], call_poll_s=0.02, call_tail_s=0.1) as r:
        call[0] = "Zoom"
        await until(lambda: r.s.in_call and r.s.transport.audio._in is None)
        assert r.s.state_line().startswith("ON A CALL    Zoom is using")
        call[0] = "Slack"
        await until(lambda: "Slack is using" in r.s.state_line())
        call[0] = None
        await until(lambda: r.s.transport.audio._in is not None)
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"])


async def test_a_call_stops_a_reply_that_is_being_spoken():
    call: list[str | None] = [None]
    async with Running(FakeRoom(), stt=Stt("Librarian, talk"), tts=Tts(6.0), mic_in_use=lambda: call[0], call_poll_s=0.02) as r:
        r.room.speak(wake_and())
        await until(lambda: r.s._playing and r.room.sounding())
        call[0] = "Zoom"
        await until(lambda: not r.s._playing, 2)


async def test_a_timer_that_rings_as_a_call_begins_rings_on():
    call: list[str | None] = [None]
    async with Running(FakeRoom(), stt=Stt(), tts=Tts(1.5), mic_in_use=lambda: call[0], call_poll_s=0.02) as r:
        r.s.core._on_notify(ACCOUNT, "timer", "Your timer is done.", None, None)
        await until(r.room.sounding)
        call[0] = "Zoom"
        await until(lambda: r.s.in_call)
        await asyncio.sleep(0.5)
        assert r.room.sounding(0.2)


async def test_a_game_does_not_count_down_into_a_call():
    call: list[str | None] = [None]

    class Game(Brain):
        rulings = 0

        async def game_timeout(self, identity: str) -> str:
            self.rulings += 1
            return "Time is up."

    async with Running(FakeRoom(), stt=Stt("Librarian, play"), brain=Game(), mic_in_use=lambda: call[0], call_poll_s=0.02) as r:
        r.s.core._game_timeout_s = 0.6
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked and r.s.core._game_timer is not None)
        call[0] = "Zoom"
        await until(lambda: r.s.in_call)
        await asyncio.sleep(0.9)
        assert r.brain.rulings == 0


async def test_an_answer_that_comes_after_a_call_began_is_not_spoken_but_a_timer_is():
    call: list[str | None] = [None]
    go = asyncio.Event()

    class Slow(Brain):
        async def reply(self, text: str, history: object, access: object) -> str:
            self.asked.append(text)
            await go.wait()
            return self.answer

    async with Running(FakeRoom(), stt=Stt("Librarian, one"), brain=Slow(), mic_in_use=lambda: call[0], call_poll_s=0.02) as r:
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"])
        call[0] = "Zoom"
        await until(lambda: r.s.in_call and r.s.transport.audio._in is None)
        r.s.core._on_notify(ACCOUNT, "timer", "Your timer is done.", None, None)  # while the answer is still to come
        await until(lambda: r.tts.said == ["Your timer is done."] and not r.s._playing)
        go.set()
        await until(lambda: r.s._turns == 0)
        await asyncio.sleep(0.3)
        assert r.tts.said == ["Your timer is done."]


async def test_the_end_of_a_call_does_not_undo_the_owners_mute():
    call: list[str | None] = ["Zoom"]
    async with Running(FakeRoom(), stt=Stt(), mic_in_use=lambda: call[0], call_poll_s=0.02, call_tail_s=0.05) as r:
        await until(lambda: r.s.in_call)
        assert "Zoom is using" in r.s.state_line()  # on a call already when it starts
        await r.s.set_mute(True)
        call[0] = None
        await until(lambda: not r.s.in_call)
        assert r.s.transport.audio._in is None and r.s.state_line().startswith("MUTED")


async def test_when_calls_cannot_be_noticed_it_says_so_and_still_works():
    def broken() -> str | None:
        raise OSError("no")

    async with Running(FakeRoom(), stt=Stt("Librarian, one"), mic_in_use=broken, call_poll_s=0.02) as r:
        await until(lambda: "cannot tell when a call is on" in r.s.state_line())
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["one"])


@pytest.mark.parametrize(("table", "why"), [
    ({"enabled": "true", "consent": True, "dir": "/x"}, "true or false"),
    ({"enabled": True, "consent": "false", "dir": "/x"}, "true or false"),
    ({"enabled": True, "dir": "/x"}, "consent = true"),
    ({"enabled": True, "consent": True}, "dir is required"),
    ({"enable": True}, "unknown setting"),
])
def test_a_wrong_recording_table_stops_the_start_and_says_why(table, why):
    with pytest.raises(ConfigError, match=why):
        config(recording=table)


def test_the_file_turns_recording_on_and_the_environment_wins(tmp_path):
    cfg = config(recording={"enabled": True, "consent": True, "dir": str(tmp_path / "file")})
    assert recording_env(cfg.recording, {})["ONMYSAYSO_RAW_AUDIO_DIR"] == str(tmp_path / "file")
    assert recording_env(cfg.recording, {"ONMYSAYSO_RAW_AUDIO_DIR": "/env"})["ONMYSAYSO_RAW_AUDIO_DIR"] == "/env"


def test_a_recording_directory_under_home_is_expanded_also_while_recording_is_off():
    cfg = config(recording={"dir": "~/recordings"})
    assert cfg.recording.dir == os.path.expanduser("~/recordings")


def test_a_directory_under_an_unknown_user_is_not_a_crash():
    assert config(recording={"dir": "~no-such-user/x"}).recording.dir == "~no-such-user/x"


def test_recording_into_an_unknown_users_directory_is_refused_at_start():
    with pytest.raises(ConfigError, match="nobody has"):
        config(recording={"enabled": True, "consent": True, "dir": "~no-such-user/x"})


def test_the_installers_debug_audio_setting_records_everyone_but_consent_stays_in_the_file():
    cfg = config()
    env = recording_env(cfg.recording, {"ONMYSAYSO_DEBUG_AUDIO": "everyone", "ONMYSAYSO_DEBUG_AUDIO_DIR": "/var/x"})
    assert (env["ONMYSAYSO_RAW_AUDIO_DIR"], env["ONMYSAYSO_RAW_AUDIO_ACCOUNT"]) == ("/var/x", "*")
    assert "ONMYSAYSO_RAW_AUDIO_DIR" not in recording_env(cfg.recording, {"ONMYSAYSO_DEBUG_AUDIO": "off"})


@pytest.mark.parametrize(("heard", "trust", "asked"), [
    ("One might say so, what time is it", True, ["One might say so, what time is it"]),
    ("what time is it", True, ["what time is it"]),
    ("what time is it", False, []),
])
async def test_a_trusted_wake_takes_what_follows_however_the_phrase_was_written(heard, trust, asked):
    cfg = config(listening={"trust_wake_model": trust, "phrases": ["okay say so"]})
    async with Running(FakeRoom(), cfg, stt=Stt(heard)) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.stt.heard) == 1)
        await until(lambda: r.brain.asked == asked, 8)


async def test_a_trusted_wake_treats_a_garbled_phrase_alone_as_the_phrase():
    cfg = config(listening={"trust_wake_model": True, "phrases": ["okay say so"]})
    async with Running(FakeRoom(), cfg, stt=Stt("One might say so.", "what time is it")) as r:
        r.room.speak(wake_and())
        await until(lambda: r.tts.said and not r.s._playing, 12)
        await asyncio.sleep(0.5)
        r.room.speak(wake_and())
        await until(lambda: r.brain.asked == ["what time is it"], 8)


@pytest.mark.parametrize("said", ["Okay, stop.", "Okay, that's all.", "Hey, play radio.", "Call the librarian."])
async def test_a_trusted_wake_never_takes_a_request_for_the_phrase(said):
    cfg = config(listening={"trust_wake_model": True, "phrases": ["okay say so", "hey say so", "hey librarian"]})
    async with Running(FakeRoom(), cfg, stt=Stt(said)) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.stt.heard) == 1)
        await until(lambda: r.brain.asked == [said] or r.s.state_line().startswith("ASLEEP"), 8)
        assert "Yes?" not in r.tts.said


async def test_local_satellite_sends_spoken_question_only_for_spoken_followup():
    seen: list[tuple[str, str | None, str | None]] = []

    class TrackingBrain:
        accepts_turn_source = True
        accepts_spoken_question = True

        def __init__(self, replies: list[str]) -> None:
            self._replies = iter(replies)

        async def reply(self, text, history, access, *, turn_source=None, spoken_question=None):
            del history, access
            seen.append((text, turn_source, spoken_question))
            return next(self._replies, "Done.")

    long_reply = " ".join(f"word{i}" for i in range(1, 55)) + ". Should I buy the red jacket?"
    brain = TrackingBrain(["Got it. Did you mean Dashiell Hammett?", long_reply, "Done."])
    cfg = config(listening={"idle_s": 5.0}, reply={"target_max_words": 20, "stream_first_sentence": False})
    async with Running(FakeRoom(), cfg, brain=brain, stt=Stt("Librarian, play Hammett", "Yes.", "Sure, buy it.")) as r:
        r.room.speak(wake_and())
        await until(lambda: len(r.tts.said) == 1 and not r.s._playing, 8)
        assert r.tts.said[0] == "Got it. Did you mean Dashiell Hammett?"
        await asyncio.sleep(0.3)
        r.room.speak(np.concatenate([noise(0.8, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: len(r.tts.said) == 2 and not r.s._playing, 8)
        assert "Want me to go on?" in r.tts.said[1]
        await asyncio.sleep(0.3)
        r.room.speak(np.concatenate([noise(0.8, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: len(seen) == 3, 8)
    assert seen[0] == ("play Hammett", "wake", None)
    assert seen[1] == ("Yes.", "followup", "Did you mean Dashiell Hammett?")
    assert seen[2] == ("Sure, buy it.", "followup", None)


def test_check_says_when_sound_was_last_written_to_the_recording_folder(tmp_path, monkeypatch):
    from local_satellite.__main__ import _recording_words

    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", "*")
    cfg = config(recording={"consent": True})
    assert "recording is ON; the folder" in _recording_words(cfg) and "is not there" in _recording_words(cfg)
    call = CallAudioLog(str(tmp_path / "raw"), 16000)
    mic = RawAudioCapture(str(call.path), ACCOUNT)
    assert _recording_words(cfg).endswith("no sound written there yet")
    mic.write(b"\x01\x02" * 100)
    mic.close()
    call.close()
    assert "sound last written 20" in _recording_words(cfg)
