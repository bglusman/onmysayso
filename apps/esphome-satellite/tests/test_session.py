"""A whole satellite against a fake device: what a person would notice."""

import asyncio
import contextlib
import json
import os
import shutil
import time
import wave
from dataclasses import replace

import numpy as np
import pytest
from aioesphomeapi import VoiceAssistantEventType as Ev
from espfakes import ACCOUNT, Brain, FakeDevice, Stt, Tts, config, fetch, from_flac, noise, until
from aioesphomeapi import MediaPlayerFormatPurpose, MediaPlayerInfo, MediaPlayerSupportedFormat, SwitchState

from esphome_satellite import session
from esphome_satellite.audio_server import TAIL_S, Flac
from esphome_satellite.device import wants_flac
from onmysayso_client.hearing import Recorder, TurnSource
from esphome_satellite.replay import load_runs
from esphome_satellite.session import Session, SileroFrames
from esphome_satellite.transport import Phase
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.transport import EnergyVad
from onmysayso_voice.transport.core import RECORDING_MAX_S
from onmysayso_voice.transport.raw_audio import RETENTION_S

SPEECH = noise(0.6)


@contextlib.asynccontextmanager
async def running(dev: FakeDevice, stt: Stt, tts: Tts | None = None, brain: Brain | None = None, environ=None, loudspeaker=None, picker=None, **sections):
    if environ and "ONMYSAYSO_RAW_AUDIO_DIR" in environ:  # these setups have the household's consent
        sections.setdefault("recording", {"consent": True})
    if picker is None and isinstance(sections.get("people"), dict) and sections["people"].get("profiles") == "/tmp/unused.npz":
        picker = _Recognized()
    s = Session(config(**sections), environ=environ or {}, stt=stt, tts=tts or Tts(), brain=brain or Brain(), vad_factory=EnergyVad,
                make_client=dev.client, retry_s=0.02, loudspeaker=loudspeaker, picker=picker)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.problem != "connecting")
        yield s
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)


async def test_a_question_is_answered_and_a_follow_up_needs_no_wake_word():
    dev, brain, tts = FakeDevice(), Brain(), Tts()
    async with running(dev, Stt("what time is it", "and tomorrow"), tts, brain) as s:
        assert dev.words == ["okay_nabu"]
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2)  # its microphone opened again by itself, after the answer
        assert dev.heard == [tts.pcm]
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 2)
        assert brain.asked == ["what time is it", "and tomorrow"]
        await until(lambda: dev.runs == 3)
        await until(lambda: dev.state == "IDLE")  # nobody spoke: it goes back to sleep
        assert s.transport.phase is Phase.IDLE


async def test_a_satellite1_gets_flac_because_its_firmware_cannot_play_a_wav():
    dev, tts = FakeDevice(satellite1=True), Tts()
    async with running(dev, Stt("what time is it", "and tomorrow"), tts):
        for answers in (1, 2):
            await (dev.wake() if answers == 1 else until(lambda: dev.runs == 2))
            await dev.say(SPEECH)
            await until(lambda n=answers: len(dev.heard) == n)
        assert dev.heard == [tts.pcm, tts.pcm]


async def test_the_light_shows_listening_then_thinking_in_the_order_the_firmware_needs():
    dev = FakeDevice()
    async with running(dev, Stt("hello")):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard)
    assert [e.name.removeprefix("VOICE_ASSISTANT_") for e in dev.events[:9]] == [
        "RUN_START", "STT_START", "STT_VAD_START", "STT_VAD_END", "INTENT_START", "INTENT_END", "TTS_START", "TTS_END", "RUN_END"]


async def test_a_goodbye_does_not_open_the_microphone_again():
    dev, tts = FakeDevice(), Tts()
    async with running(dev, Stt("that's all"), tts):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard and dev.state == "IDLE")
        await asyncio.sleep(0.05)
        assert tts.said == ["Okay."] and dev.runs == 1


async def test_a_wake_with_nothing_said_ends_by_itself():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt(), brain=brain):
        await dev.wake()
        await until(lambda: dev.state == "IDLE", 3)
        assert brain.asked == [] and dev.urls == []


async def test_speech_that_is_not_understood_puts_it_back_to_sleep():
    dev = FakeDevice()
    async with running(dev, Stt("")) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
        assert dev.urls == []


async def test_half_a_sentence_cut_off_by_the_button_is_not_joined_to_the_next_one():
    dev, stt = FakeDevice(), Stt("one", "two")
    async with running(dev, stt):
        await dev.wake()
        for i in range(0, 9600, 1024):
            await dev._audio(SPEECH[i:i + 1024])
        await dev.button()
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard)
        assert len(stt.heard) == 1 and len(stt.heard[0]) < len(SPEECH) + 8000


async def test_stopping_an_answer_on_the_device_drops_the_rest_and_the_next_question_works():
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("tell me a story", "what time is it"), Tts(seconds=6), brain) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "STREAMING_RESPONSE")
        await asyncio.sleep(0.2)
        await dev.button()
        await until(lambda: s.transport.phase is Phase.IDLE, 2)
        assert dev.runs == 1 and dev.heard == []
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "STREAMING_RESPONSE")
        assert len(brain.asked) == 2


async def test_the_button_while_it_thinks_means_no_answer_is_spoken():
    dev, brain = FakeDevice(), Brain(wait_s=0.3)
    async with running(dev, Stt("what time is it"), brain=brain) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(brain.asked))
        await dev.button()
        await until(lambda: not s.transport._turns)
        assert dev.urls == [] and s.transport.phase is Phase.IDLE and dev.state == "IDLE"


async def test_a_timer_rings_while_the_device_sleeps_and_stop_needs_no_wake_word():
    dev, brain, tts = FakeDevice(), Brain(), Tts()
    async with running(dev, Stt("stop"), tts, brain) as s:
        s.core._on_notify(ACCOUNT, "timer", "Your tea timer is done.", "tea", 60)
        await until(lambda: dev.runs == 1)
        assert tts.said == ["Your tea timer is done."] and dev.heard == [tts.pcm]


async def test_a_conversation_ends_after_its_limit_so_a_television_cannot_keep_it_going():
    dev = FakeDevice()
    async with running(dev, Stt("one", "two"), listening={"conversation_max_s": 0.01}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard and dev.state == "IDLE")
        await asyncio.sleep(0.05)
        assert dev.runs == 1


async def test_a_shared_room_is_a_guest():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("hello"), brain=brain, room={"kind": "shared"}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(brain.access))
        assert brain.access[0].profile != "adult"


async def test_it_says_so_when_home_assistant_holds_the_device_and_takes_it_when_it_is_free(caplog):
    dev = FakeDevice(busy=True)
    async with running(dev, Stt("hello")) as s:
        await until(lambda: "Home Assistant" in s.state_line())
        assert "no wake word" not in caplog.text
        dev.busy = False
        await until(lambda: "ASLEEP" in s.state_line() and dev.words == ["okay_nabu"])
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(dev.heard))


@pytest.mark.parametrize("satellite1", [False, True])
async def test_it_says_so_when_the_device_is_muted(satellite1):
    dev = FakeDevice(satellite1=satellite1)
    async with running(dev, Stt()) as s:
        dev._tell_state(SwitchState(key=2, state=True))
        assert s.state_line().startswith("MUTED")


async def test_it_comes_back_after_the_device_drops_out_in_the_middle_of_an_answer():
    dev = FakeDevice(speed=0.5)
    async with running(dev, Stt("one", "two"), Tts(seconds=3)) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "STREAMING_RESPONSE")
        await dev.drop()
        await until(lambda: dev.connects == 2 and s.device.up and s.transport._clip is None)
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: len(dev.urls) == 2)


async def test_a_reply_the_device_never_fetched_is_an_error_not_an_answer(caplog):
    dev = FakeDevice(fetches=False)
    async with running(dev, Stt("one")):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(dev.urls) and "turn from kitchen-voice failed" in caplog.text)  # logged after the turn leaves the list
        assert "turn from kitchen-voice failed" in caplog.text


async def test_a_reply_can_be_fetched_once_and_only_by_its_exact_address():
    dev = FakeDevice()
    async with running(dev, Stt("one")):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(dev.heard))
        assert (await fetch(dev.urls[0]))[0] == 404
        assert (await fetch(dev.urls[0].rsplit("/", 1)[0] + "/x.wav"))[0] == 404


TWO = {"okay_nabu": ACCOUNT, "hey_jarvis": "kitchen-second"}


async def test_each_wake_word_is_its_own_person_also_in_the_follow_up():
    dev, seen = FakeDevice(), []

    class Who(Brain):
        async def reply(self, text, history, access):
            seen.append((text, s.transport.speaker.identity))
            return "Yes."

    async with running(dev, Stt("one", "two", "three"), brain=Who(), wake_words=TWO) as s:
        assert sorted(dev.words) == ["hey_jarvis", "okay_nabu"]
        await dev.wake("Hey Jarvis")
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2)
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 3)
        await until(lambda: dev.state == "IDLE")
        await dev.wake("Okay Nabu")
        await dev.say(SPEECH)
        await until(lambda: len(seen) == 3)
    assert seen == [("one", "kitchen-second"), ("two", "kitchen-second"), ("three", ACCOUNT)]


async def test_what_is_said_back_to_a_timer_is_from_the_person_whose_timer_it_was():
    dev = FakeDevice()
    async with running(dev, Stt("stop"), wake_words=TWO) as s:
        s.core._on_notify("kitchen-second", "timer", "The tea timer is done.", "tea", 60)
        await until(lambda: dev.runs == 1)
        assert s.transport.speaker.identity == "kitchen-second"


async def test_in_a_shared_room_neither_wake_word_gives_more_than_a_guest_gets():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("one", "two"), brain=brain, wake_words=TWO, room={"kind": "shared"},
                       listening={"conversation_max_s": 0.01}):
        for n, word in enumerate(("Okay Nabu", "Hey Jarvis"), 1):
            await dev.wake(word)
            await dev.say(SPEECH)
            await until(lambda n=n: len(dev.heard) == n and dev.state == "IDLE")
    assert [a.profile for a in brain.access] == ["unknown", "unknown"]  # the core gives it what a guest gets, and no person


async def test_the_device_is_reached_by_ipv4_because_it_must_fetch_replies_from_a_plain_address():
    dev = FakeDevice()
    async with running(dev, Stt(), device={"host": "localhost"}):  # resolves to ::1 as well
        assert dev.asked_for == "127.0.0.1"


async def test_thank_you_heard_in_a_faint_noise_is_not_answered_but_said_aloud_it_is():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("Thank you.", "Thank you."), brain=brain):
        await dev.wake()
        await dev.say(noise(0.5, level=0.027))  # over the test's speech threshold, under -35 dBFS
        await until(lambda: dev.state == "IDLE")
        assert brain.asked == []
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["Thank you."])


async def test_only_the_consenting_accounts_microphone_is_recorded(tmp_path):
    dev, where = FakeDevice(), tmp_path / "raw"
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(where), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}
    async with running(dev, Stt(), environ=env, wake_words=TWO) as s:
        assert "[RECORDING]" in s.state_line()
        await dev.wake("Hey Jarvis")
        await dev.say(noise(0.6, level=0.5))
        await until(lambda: dev.state == "IDLE")
        await dev.wake("Okay Nabu")
        await dev.say(SPEECH)
        await until(lambda: dev.state == "IDLE")
    (call,) = where.iterdir()
    sounds = []
    for f in call.glob("*.wav"):
        with wave.open(str(f)) as w:
            sounds.append(np.frombuffer(w.readframes(w.getnframes()), "<i2"))
    mic = max(sounds, key=len)
    assert SPEECH in mic.tobytes() and abs(mic.astype(int)).max() < 0.3 * 32767


async def test_everyone_is_recorded_when_that_is_asked_for(tmp_path):
    dev, where = FakeDevice(), tmp_path / "raw"
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(where), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    other = noise(0.6, level=0.5)
    async with running(dev, Stt(), environ=env, wake_words=TWO):
        for word, said in (("Hey Jarvis", other), ("Okay Nabu", SPEECH)):
            await dev.wake(word)
            await dev.say(said)
            await until(lambda: dev.state == "IDLE")
    (call,) = where.iterdir()
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    mic = next(e["file"] for e in events if e["event"] == "microphone_start")
    with wave.open(str(call / mic)) as w:
        heard = w.readframes(w.getnframes())
    assert bytes(other) in heard and bytes(SPEECH) in heard
    assert len({e["identity"] for e in events if e["event"] == "run_start"}) == 2


async def test_a_recording_covers_a_day_and_what_is_a_week_old_is_deleted(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    dev = FakeDevice()
    async with running(dev, Stt(), environ=env) as s:
        async def speak():
            await dev.wake()
            await dev.say(SPEECH)
            await until(lambda: dev.state == "IDLE")
        await speak()
        (first,) = tmp_path.iterdir()
        s.transport.recorder._log.opened -= RECORDING_MAX_S + 1
        os.utime(first, (time.time() - RETENTION_S - 60,) * 2)
        await speak()
        (second,) = tmp_path.iterdir()
        assert second != first and "[RECORDING]" in s.state_line()
        s.transport.recorder._mic._failed = True
        assert "NOT RECORDING" in s.state_line()
    assert [r.pcm.startswith(SPEECH[:1000]) for r in load_runs(second)][:1] == [True]


async def test_a_deleted_recording_folder_is_noticed_with_the_next_turn(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    dev = FakeDevice()
    async with running(dev, Stt(), environ=env) as s:
        assert "[RECORDING]" in s.state_line()
        shutil.rmtree(tmp_path / "raw")
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "IDLE")
        assert "NOT RECORDING" in s.state_line() and "[RECORDING]" not in s.state_line()


async def test_a_device_that_nobody_talks_to_deletes_old_recordings_too(tmp_path):
    Recorder(str(tmp_path), "*").close()
    (old,) = tmp_path.iterdir()
    async with running(FakeDevice(), Stt(), environ={"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}) as s:
        old.mkdir(exist_ok=True)
        os.utime(old, (time.time() - RETENTION_S - 60,) * 2)
        keeper = asyncio.create_task(s._expire_recordings())
        await until(lambda: not old.exists())
        keeper.cancel()


async def test_the_state_line_says_when_the_core_debugs_and_not_everyone_is_recorded():
    async with running(FakeDevice(), Stt()) as s:
        assert "NOT EVERYONE" not in s.state_line()
        s._brain.sound_not_saved = True
        assert "NOT EVERYONE" in s.state_line()


@pytest.mark.parametrize("kind", ["private", "shared"])
async def test_recording_needs_consent_in_any_kind_of_room(tmp_path, kind):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}
    with pytest.raises(ConfigError, match="consent"):
        async with running(FakeDevice(), Stt(), environ=env, room={"kind": kind}, recording={"consent": False}):
            pass


async def test_a_shared_room_with_consent_records(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    async with running(FakeDevice(), Stt(), environ=env, room={"kind": "shared"}) as s:
        assert s.transport.recorder is not None


async def test_the_file_turns_recording_on(tmp_path):
    table = {"enabled": True, "consent": True, "dir": str(tmp_path / "raw")}
    async with running(FakeDevice(), Stt(), recording=table) as s:
        assert s.transport.recorder is not None


class OtherSpeaker:
    def __init__(self, works: bool = True) -> None:
        self.works, self.did, self.pcm = works, [], b""

    def begin(self, rate: int) -> bool:
        self.did.append(f"begin {rate}")
        return self.works

    def add(self, pcm: bytes) -> None:
        self.pcm += pcm

    def end(self) -> None:
        self.did.append("end")

    def cut(self) -> None:
        self.did.append("cut")


@pytest.mark.parametrize("satellite1, loudest", [(False, 0), (True, 2)])
async def test_another_loudspeaker_says_the_reply_while_the_device_plays_silence_and_then_listens_again(satellite1, loudest):
    dev, tts, other = FakeDevice(satellite1=satellite1), Tts(), OtherSpeaker()
    async with running(dev, Stt("what time is it"), tts, loudspeaker=other):
        other.did.clear()
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2)
        assert other.pcm == tts.pcm and other.did == ["begin 24000", "end"]
        assert np.abs(np.frombuffer(dev.heard[0], "<i2")).max() == loudest
        assert len(dev.heard[0]) == len(tts.pcm) + 2 * int(24000 * TAIL_S)


async def test_the_button_silences_the_other_loudspeaker():
    dev, other = FakeDevice(speed=1.0), OtherSpeaker()
    async with running(dev, Stt("tell me a story"), Tts(seconds=6), loudspeaker=other) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: other.pcm)
        other.did.clear()
        await dev.button()
        await until(lambda: s.transport.phase is Phase.IDLE, 2)
        assert "cut" in other.did


async def test_the_device_speaks_when_the_other_loudspeaker_cannot():
    dev, tts = FakeDevice(), Tts()
    async with running(dev, Stt("what time is it"), tts, loudspeaker=OtherSpeaker(works=False)):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard)
        assert dev.heard == [tts.pcm]


@pytest.mark.parametrize("gain, heard", [({}, 0.1 * 10 ** (15 / 20)), ({"vad_gain_db": 0}, 0.1), ({"vad_gain_db": 25}, 1.0)])
def test_the_speech_detector_hears_the_quiet_microphone_louder(monkeypatch, gain, heard):
    got = []
    monkeypatch.setattr(session, "StreamVad", lambda model: type("Vad", (), {"feed": lambda _, x: got.append(x) or True})())
    frame = np.full(480, round(0.1 * 32768), "<i2").tobytes()
    assert SileroFrames(config(listening=gain)).is_speech(frame)
    assert np.allclose(got[0], heard, atol=1e-3)


async def test_silence_after_a_run_with_speech_is_not_taken_for_speech():
    class Sticky:
        """Like the real detector: once it hears speech it says so until it has heard silence, or is reset."""

        def __init__(self) -> None:
            self.on, self.quiet = False, 0

        def reset(self) -> None:
            self.on, self.quiet = False, 0

        def is_speech(self, frame: bytes) -> bool:
            loud = np.abs(np.frombuffer(frame, "<i2")).mean() > 500
            self.quiet = 0 if loud else self.quiet + 1
            self.on = loud or (self.on and self.quiet < 6)
            return self.on

    dev = FakeDevice()
    async with running(dev, Stt("what time is it")) as s:
        s.transport._vad = Sticky()
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2)  # it listens on after the answer
        await dev.say(b"")
        await until(lambda: dev.state == "IDLE", 3)  # after listen_s, not after the limit for someone who is talking
    assert [e.name for e in dev.events].count("VOICE_ASSISTANT_STT_VAD_START") == 1


async def test_the_button_calls_off_a_request_whose_rest_is_awaited():
    dev, brain, stt = FakeDevice(), Brain(), Stt("turn on the", "what time is it")
    async with running(dev, stt, brain=brain, listening={"listen_s": 3, "unfinished_wait_s": 1.5}):
        await dev.wake()
        talk = asyncio.create_task(dev.say(SPEECH))
        await until(lambda: len(stt.heard) == 1)
        await asyncio.sleep(0.05)
        await dev.button()
        await talk
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 1)
    assert brain.asked == ["what time is it"]


async def test_the_mute_switch_drops_a_request_whose_rest_is_awaited():
    dev, brain, stt = FakeDevice(), Brain(), Stt("turn off all the")
    async with running(dev, stt, brain=brain, listening={"listen_s": 3, "unfinished_wait_s": 0.5}):
        await dev.wake()
        talk = asyncio.create_task(dev.say(SPEECH))
        await until(lambda: len(stt.heard) == 1)
        await asyncio.sleep(0.05)
        dev._tell_state(SwitchState(key=2, state=True))
        await until(lambda: dev.state == "IDLE", 1)  # and it does not listen on
        await talk
        await asyncio.sleep(0.8)
    assert brain.asked == []


async def test_a_lost_connection_drops_a_request_whose_rest_is_awaited():
    dev, brain, stt = FakeDevice(), Brain(), Stt("turn off all the")
    async with running(dev, stt, brain=brain, listening={"listen_s": 3, "unfinished_wait_s": 0.5}):
        await dev.wake()
        talk = asyncio.create_task(dev.say(SPEECH))
        await until(lambda: len(stt.heard) == 1)
        await asyncio.sleep(0.05)
        await dev.drop()
        talk.cancel()
        await asyncio.sleep(0.8)
    assert brain.asked == []


async def test_where_the_voice_tells_who_speaks_two_utterances_are_never_joined():
    class Picker:
        async def pick(self, pcm):
            return ACCOUNT
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("turn off all the", "office lights"), brain=brain, picker=Picker(), listening={"unfinished_wait_s": 5}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: brain.asked, 3)
    assert brain.asked == ["turn off all the"]


async def test_where_the_voice_tells_who_speaks_same_clear_voice_joins_and_other_does_not():
    class ClearPicker:
        def __init__(self, clear):
            self._clear = list(clear)

        async def clearly(self, pcm):
            return self._clear.pop(0) if self._clear else None

        async def pick(self, pcm):
            return ACCOUNT

    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("turn off all the", "office lights"), brain=brain,
                       picker=ClearPicker([ACCOUNT, ACCOUNT]), listening={"unfinished_wait_s": 1.0}):
        await dev.wake()
        await dev.say(SPEECH)
        await dev.say(SPEECH)
        await until(lambda: brain.asked, 3)
    assert brain.asked == ["turn off all the office lights"]

    dev2, brain2 = FakeDevice(), Brain()
    async with running(dev2, Stt("turn off all the", "office lights"), brain=brain2,
                       picker=ClearPicker([ACCOUNT, "other-acct"]), listening={"unfinished_wait_s": 1.0}):
        await dev2.wake()
        await dev2.say(SPEECH)
        await dev2.say(SPEECH)
        await until(lambda: len(brain2.asked) == 2, 3)
    assert brain2.asked == ["turn off all the", "office lights"]


def test_flac_is_sent_as_it_is_made_and_is_the_same_sound():
    pcm, sent = noise(1.0, rate=24000), []
    flac = Flac(24000)
    for i in range(0, len(pcm), 4801):  # an odd number of bytes: half a sample waits for the next call
        sent.append(flac.add(pcm[i:i + 4801]))
    assert all(sent) and sent[0][:4] == b"fLaC"
    assert from_flac(b"".join([*sent, flac.end()])) == (pcm, 24000)


def test_silence_in_flac_is_big_enough_for_the_device_to_start_playing_it():
    assert len(Flac(24000).silence(0.5)) > 2048


@pytest.mark.parametrize("announcements, media, flac", [
    ([], [], False), (["wav"], [], False), (["flac"], [], True), (["flac", "wav"], [], False), ([], ["flac"], False), (["flac"], ["wav"], True)])
def test_flac_is_for_a_device_that_lists_it_and_no_wav_for_what_it_says(announcements, media, flac):
    formats = [MediaPlayerSupportedFormat(f, 48000, 1, use) for use, names in
               ((MediaPlayerFormatPurpose.ANNOUNCEMENT, announcements), (MediaPlayerFormatPurpose.DEFAULT, media)) for f in names]
    assert wants_flac(MediaPlayerInfo(supported_formats=formats)) == flac


async def test_a_noise_does_not_close_the_microphone_on_somebody_who_is_about_to_speak():
    dev, brain = FakeDevice(speed=20), Brain()
    async with running(dev, Stt("", "What time is it?"), brain=brain, listening={"listen_s": 8.0}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2 and dev.state == "STREAMING_MICROPHONE")  # without a wake word
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["What time is it?"])


async def test_after_a_failed_turn_the_microphone_stays_closed():
    dev = FakeDevice(speed=20)

    class Broken(Stt):
        async def transcribe(self, pcm):
            raise RuntimeError("no server")

    async with running(dev, Broken(), brain=Brain(), listening={"listen_s": 8.0}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "IDLE")
        await asyncio.sleep(0.3)
        assert dev.runs == 1 and dev.state == "IDLE"


async def test_noises_do_not_keep_the_microphone_open_for_ever():
    dev, brain = FakeDevice(speed=20), Brain()
    async with running(dev, Stt(), brain=brain, listening={"listen_s": 3.0}):
        await dev.wake()
        began = time.monotonic()
        while dev.state != "IDLE" or time.monotonic() - began < 3.5:
            assert time.monotonic() - began < 9
            await dev.say(SPEECH)
            await asyncio.sleep(0.02)
        assert brain.asked == [] and dev.runs > 1


async def test_a_reply_that_was_stopped_ends_only_when_the_device_says_so_and_not_when_its_player_falls_silent():
    class Late(FakeDevice):
        async def _playback(self, url):
            await self._sound(url)
            await asyncio.sleep(0.3)
            self.state = "IDLE"
            await self._finished(None)

    dev = Late(speed=1.0)
    async with running(dev, Stt(), listening={"listen_s": 3}) as s:
        t, pcm = s.transport, noise(2, rate=24000)
        await t.play(pcm, 24000)
        await until(lambda: t._clip.fetched_at is not None)
        await asyncio.sleep(0.2)
        await t.stop()
        await t.play(pcm, 24000)
        await t.drain()
        assert dev.heard == [pcm]  # the late report of the first did not end the second


async def test_debug_audio_turned_off_still_expires_what_it_recorded(tmp_path):
    Recorder(str(tmp_path / "debug"), "*").close()
    (call,) = (tmp_path / "debug").iterdir()
    os.utime(call, (time.time() - RETENTION_S - 60,) * 2)
    env = {"ONMYSAYSO_DEBUG_AUDIO": "off", "ONMYSAYSO_DEBUG_AUDIO_DIR": str(tmp_path / "debug"), "ESP_TOKEN": "x"}
    s = Session(config(), environ=env, brain=Brain(), vad_factory=EnergyVad)
    keeper = asyncio.create_task(s._expire_recordings())
    await until(lambda: not call.exists())
    keeper.cancel()


class _Recognized:
    known_by = KnownBy("voice")
    certain = True

    async def pick(self, pcm: bytes) -> str:
        return ACCOUNT


PLAYING = {
    "people": {"profiles": "/tmp/unused.npz", "unknown": "den-someone", "accounts": {"pat": ACCOUNT}},
    "while_playing": {"sources": ["media_player.den"]},
}


async def test_while_something_plays_it_does_not_listen_again_after_an_answer():
    dev, brain, tts = FakeDevice(), Brain(), Tts()
    async with running(dev, Stt("what time is it"), tts, brain, **PLAYING) as s:
        s._playback_heard(True)
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard == [tts.pcm] and dev.state == "IDLE")
        await asyncio.sleep(0.2)
        assert dev.runs == 1 and "PLAYBACK MODE: careful" in s.state_line()


async def test_button_mode_ignores_the_wake_word_and_answers_the_button():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("what time is it"), brain=brain, while_playing={"sources": ["media_player.den"], "behavior": "button"}) as s:
        s._playback_heard(True)
        await dev.wake()
        assert dev.state == "IDLE" and s.transport.phase is Phase.IDLE and Ev.VOICE_ASSISTANT_RUN_START not in dev.events
        await until(lambda: Ev.VOICE_ASSISTANT_RUN_END in dev.events)  # or it goes on showing an error
        await dev.wake(None)
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["what time is it"])


async def test_while_something_plays_a_noise_does_not_reopen_the_microphone():
    dev = FakeDevice()
    # A listen window long enough that a noise would reopen the microphone if nothing played.
    async with running(dev, Stt(""), listening={"listen_s": 4.0}, **PLAYING) as s:
        s._playback_heard(True)
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
        await asyncio.sleep(0.3)
        assert dev.runs == 1 and dev.urls == []


async def test_while_something_plays_barge_in_does_not_leave_the_microphone_open_over_the_reply():
    dev, brain, tts = FakeDevice(), Brain(), Tts()
    async with running(dev, Stt("what time is it"), tts, brain, listening={"barge_in": True}, **PLAYING) as s:
        s._playback_heard(True)
        await dev.wake()
        assert s.transport._live is False
        await dev.say(SPEECH)
        await until(lambda: dev.heard == [tts.pcm] and dev.state == "IDLE")
        await asyncio.sleep(0.2)
        assert dev.runs == 1


async def test_something_starting_to_play_during_a_run_closes_the_barge_in_microphone():
    dev, brain, stt = FakeDevice(), Brain(wait_s=0.4), Stt("play the film", "and what the film says")
    async with running(dev, stt, brain=brain, listening={"barge_in": True}, **PLAYING) as s:
        await dev.wake()
        assert s.transport._live is True
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["play the film"])
        s._playback_heard(True)
        await dev.hear(SPEECH + bytes(48000))
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
        await asyncio.sleep(0.5)
        assert brain.asked == ["play the film"] and dev.runs == 1


async def test_a_follow_up_listen_granted_before_something_played_is_refused():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("turn on the film"), brain=brain, **PLAYING) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.go_on)
        s._playback_heard(True)
        await until(lambda: dev.runs == 2)
        await asyncio.sleep(0.2)
        assert dev.state == "IDLE" and s.transport.phase is Phase.IDLE and brain.asked == ["turn on the film"]


@pytest.mark.parametrize("barge_in", [False, True])
async def test_a_follow_up_listen_already_open_closes_when_something_starts_playing(barge_in):
    dev, brain = FakeDevice(), Brain()
    listening = {"barge_in": barge_in, "listen_s": 4.0}
    async with running(dev, Stt("turn on the film"), brain=brain, listening=listening, **PLAYING) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: brain.asked and s.transport.phase is Phase.LISTENING)  # listening again, unasked
        s._playback_heard(True)
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE, 2)


async def test_a_listen_that_was_asked_for_goes_on_when_something_starts_playing():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("pause it"), brain=brain, **PLAYING) as s:
        await dev.wake()
        s._playback_heard(True)
        assert s.transport.phase is Phase.LISTENING
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["pause it"])


async def test_button_mode_switches_the_wake_words_off_while_something_plays_and_on_again_after():
    dev = FakeDevice()
    async with running(dev, Stt(), wake_words={"okay_nabu": ACCOUNT},
                       while_playing={"sources": ["media_player.den"], "behavior": "button", "linger_s": 0.2}) as s:
        await until(lambda: dev.words == ["okay_nabu"])
        s._playback_heard(True)
        await until(lambda: dev.words == [])
        s._playback_heard(False)
        await asyncio.sleep(0.05)
        assert dev.words == []  # a short stop between scenes
        await until(lambda: dev.words == ["okay_nabu"], 2)


async def test_careful_mode_leaves_the_wake_words_on_and_leaving_puts_them_back():
    dev = FakeDevice()
    async with running(dev, Stt(), wake_words={"okay_nabu": ACCOUNT}, **PLAYING) as s:
        await until(lambda: dev.words == ["okay_nabu"])
        s._playback_heard(True)
        await asyncio.sleep(0.05)
        assert dev.words == ["okay_nabu"]
    async with running(dev, Stt(), wake_words={"okay_nabu": ACCOUNT},
                       while_playing={"sources": ["media_player.den"], "behavior": "button"}) as s:
        s._playback_heard(True)
        await until(lambda: dev.words == [])
    assert dev.words == ["okay_nabu"]


@pytest.mark.parametrize("words, behavior", [({}, "careful"), ({}, "button"), ({"okay_nab": ACCOUNT}, "button")])
async def test_wake_words_somebody_switched_off_are_not_switched_on_and_a_wrong_name_switches_nothing_off(words, behavior):
    dev = FakeDevice()
    dev.words = [] if not words else ["hey_jarvis"]
    before = list(dev.words)
    extra = {"people": PLAYING["people"]} if behavior == "careful" else {}
    async with running(dev, Stt(), wake_words=words, while_playing={"sources": ["media_player.den"], "behavior": behavior}, **extra) as s:
        await asyncio.sleep(0.2)
        s._playback_heard(True)
        await asyncio.sleep(0.1)
        assert dev.words == before


async def test_wake_words_switched_off_by_somebody_while_it_runs_stay_off():
    dev = FakeDevice()
    dev.words = ["okay_nabu"]
    async with running(dev, Stt(), wake_words={}, while_playing={"sources": ["media_player.den"], "behavior": "button",
                                                             "linger_s": 0.1}) as s:
        await asyncio.sleep(0.2)
        dev.words = []  # in Home Assistant
        s._playback_heard(True)
        await asyncio.sleep(0.1)
        s._playback_heard(False)
        await asyncio.sleep(0.4)
        assert dev.words == []
    assert dev.words == []


def _sources(seen: list) -> Brain:
    """A brain that notes what the voice loop tells it each turn followed; "" when it is told nothing, and so judges nothing."""

    class Who(Brain):
        accepts_turn_source = True

        async def reply(self, text, history, access, turn_source: str = ""):
            seen.append((text, turn_source))
            return "Yes."

    return Who()


@pytest.mark.parametrize("barge_in", [False, True])
async def test_only_what_the_button_was_pressed_for_skips_the_check(barge_in):
    """The core judges "wake" and "followup" turns and no other: a press is deliberate, what follows the reply is not."""
    dev, seen = FakeDevice(), []
    stt = Stt("one", "two", "three")
    async with running(dev, stt, brain=_sources(seen), listening={"barge_in": barge_in}) as s:
        await dev.wake(None)  # the button
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2 or (barge_in and s.transport.phase is Phase.LISTENING and len(seen) == 1))
        await dev.say(SPEECH)
        await until(lambda: len(seen) == 2)
        await until(lambda: dev.state == "IDLE")
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: len(seen) == 3)
        assert [source for _, source in seen] == ["", "followup", "wake"]


@pytest.mark.parametrize("barge_in", [False, True])
@pytest.mark.parametrize(("woken_by", "source"), [(None, ""), ("okay_nabu", "wake")])
async def test_a_noise_after_a_press_or_a_wake_word_leaves_it_still_waiting(barge_in, woken_by, source):
    """The start of a request can come out empty: its end is then no follow-up talk."""
    dev, seen = FakeDevice(speed=20), []
    async with running(dev, Stt("", "what time is it"), brain=_sources(seen),
                       listening={"barge_in": barge_in, "listen_s": 8.0}) as s:
        await dev.wake(woken_by)
        await dev.say(SPEECH)  # heard as nothing
        await until(lambda: dev.state == "STREAMING_MICROPHONE" and s.transport.phase is Phase.LISTENING)
        await dev.say(SPEECH)
        await until(lambda: len(seen) == 1)
        assert seen == [("what time is it", source)]


async def test_playback_mode_logs_once_per_transition_with_source_and_explains_wake_words_off(caplog, monkeypatch):
    import logging
    from contextlib import asynccontextmanager
    from esphome_satellite import session as sat_session
    from onmysayso_voice.transport import EnergyVad
    from test_scenes import InMemoryAudioServer, SceneDevice

    servers: list[InMemoryAudioServer] = []

    def make_server(loudspeaker=None):
        srv = InMemoryAudioServer()
        servers.append(srv)
        return srv

    monkeypatch.setattr(sat_session, "AudioServer", make_server)

    dev_holder: list[SceneDevice] = []
    brain, tts = Brain(reply="It is noon."), Tts()
    cfg = config(
        wake_words={"okay_nabu": ACCOUNT},
        while_playing={
            "sources": ["media_player.den", "sensor.bar_audio_input_format"],
            "behavior": "button",
            "linger_s": 0.15,
        },
    )

    class StandIn:
        muted = False
        up = True
        wants_flac = False
        can_listen_while_playing = False

        def __init__(self):
            self._inner: SceneDevice | None = None
            self.wake_words_active: list[str] | None = ["okay_nabu"]
            self.wake_words_switched_off = False

        async def run(self, handler):
            self._inner = SceneDevice(servers[0], speed=40.0, wake_words=["okay_nabu"])
            dev_holder.append(self._inner)
            await self._inner.run(handler)

        def event(self, kind, **data):
            assert self._inner is not None
            self._inner.event(kind, **data)

        def announce(self, url, *, then_listen):
            assert self._inner is not None
            self._inner.announce(url, then_listen=then_listen)

        def play(self, url):
            assert self._inner is not None
            self._inner.play(url)

        def stop_playing(self):
            assert self._inner is not None
            self._inner.stop_playing()

        async def wake_words_on(self, on: bool):
            assert self._inner is not None
            await self._inner.wake_words_on(on)
            self.wake_words_active = list(self._inner.words)
            self.wake_words_switched_off = self._inner.wake_words_switched_off

    @asynccontextmanager
    async def run_standin():
        stand_in = StandIn()
        s = sat_session.Session(cfg, stt=Stt("what time is it", ""), tts=tts, brain=brain,
                                vad_factory=EnergyVad, stand_in=stand_in)
        task = asyncio.create_task(s.run())
        await until(lambda: s.transport.problem is None and bool(dev_holder))
        try:
            yield s, dev_holder[0]
        finally:
            s.quit()
            await asyncio.wait_for(task, 5)

    with caplog.at_level(logging.INFO, logger="esphome_satellite.session"):
        async with run_standin() as (s, dev):
            assert dev.words == ["okay_nabu"]
            caplog.clear()
            for _ in range(7):
                s._playback_heard(True)
            await asyncio.gather(*list(s._following))
            on_logs = [r.message for r in caplog.records if "playback mode on" in r.message]
            assert len(on_logs) == 1
            assert "wake words are off" in on_logs[0] and "media_player.den" in on_logs[0]
            assert "sensor.bar_audio_input_format" in on_logs[0]
            line = s.state_line()
            assert "PLAYBACK MODE: button" in line
            assert "wake words are off because of media_player.den" in line
            assert "sensor.bar_audio_input_format" in line

            # Button press answered: reply unchanged, log states wake words are off and the source.
            caplog.clear()
            await dev.wake(None)
            await dev.say(SPEECH)
            await until(lambda: tts.said == ["It is noon."] and dev.state == "IDLE")
            press_logs = [r.message for r in caplog.records if "button press answered" in r.message]
            assert len(press_logs) == 1
            assert "wake words are off because of media_player.den" in press_logs[0]

            # Empty button press is not logged as answered.
            caplog.clear()
            await dev.wake(None)
            await dev.say(SPEECH)
            await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
            assert not any("button press answered" in r.message for r in caplog.records)

            # Turning off across 7 connections logs once after linger expires.
            caplog.clear()
            for _ in range(7):
                s._playback_heard(False)
            assert not any("playback mode off" in r.message for r in caplog.records)
            await until(lambda: any("playback mode off" in r.message for r in caplog.records), 2.0)
            await asyncio.sleep(0.1)
            off_logs = [r.message for r in caplog.records if "playback mode off" in r.message]
            assert len(off_logs) == 1 and "media_player.den" in off_logs[0]
            assert "wake words are off" not in s.state_line()


async def test_state_line_reports_wake_words_off_on_the_device():
    from types import SimpleNamespace as NS

    stand_in = NS(muted=False, up=True, wants_flac=False, can_listen_while_playing=False, wake_words_active=[])
    s = Session(config(wake_words={}), stt=Stt(), tts=Tts(), brain=Brain(), stand_in=stand_in,
                vad_factory=lambda: __import__("onmysayso_voice.transport", fromlist=["EnergyVad"]).EnergyVad())
    s.transport.problem = None
    assert "wake words are off on the device" in s.state_line()
    stand_in.wake_words_active = ["okay_nabu"]
    assert "wake words are off" not in s.state_line()


async def test_check_reports_wake_words_off_and_audio_input_format_notes(monkeypatch, capsys):
    from esphome_satellite import __main__ as cli
    from types import SimpleNamespace as NS

    class FakeCheckClient:
        def __init__(self, *a, **kw):
            pass

        async def connect(self, login=True):
            pass

        async def device_info(self):
            return NS(voice_assistant_feature_flags=4, name="den-voice", project_version="1.0", esphome_version="2025.6")

        async def get_voice_assistant_configuration(self, timeout):  # noqa: ASYNC109 - the real client's signature
            return NS(available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu")], active_wake_words=[])

        async def disconnect(self, force=True):
            pass

    class FakeBrain:
        def __init__(self, cfg, token, room="", watch=(), on_playback=None):
            self._on_playback = on_playback
            self._watch = watch

        async def ensure_connected(self, account):
            if self._on_playback is not None and self._watch:
                self._on_playback(True)
            return None

        async def close(self):
            pass

    class FakeTts:
        def __init__(self, *a, **kw):
            pass

        async def synthesize_pcm(self, text):
            yield bytes(16)

    class FakeStt:
        def __init__(self, *a, **kw):
            pass

        async def transcribe(self, pcm):
            return "ready"

    monkeypatch.setattr(cli, "APIClient", FakeCheckClient)
    monkeypatch.setattr(cli, "CoreBrain", FakeBrain)
    monkeypatch.setattr(cli, "WyomingSynthesizer", FakeTts)
    monkeypatch.setattr(cli, "WyomingTranscriber", FakeStt)
    monkeypatch.setattr(cli, "SileroFrames", lambda cfg: None)

    async def fake_ip(host, port):
        return "127.0.0.1"

    async def fake_local(addr, port):
        return "127.0.0.1"

    monkeypatch.setattr(cli, "ipv4_address", fake_ip)
    monkeypatch.setattr(cli, "local_address", fake_local)
    monkeypatch.setenv("ESP_TOKEN", "fake-token")

    cfg_both = config(while_playing={"sources": ["media_player.den", "sensor.bar_audio_input_format"], "behavior": "button"})
    await cli.check(cfg_both)
    out_both = capsys.readouterr().out
    assert "wake words are off on the device" in out_both
    assert "paused, idle, standby or off" in out_both
    assert "PCM alone does not turn playback mode on" in out_both
    assert "wake words are off because of media_player.den, sensor.bar_audio_input_format" in out_both

    cfg_only = config(while_playing={"sources": ["sensor.bar_audio_input_format"], "behavior": "button"})
    await cli.check(cfg_only)
    out_only = capsys.readouterr().out
    assert "constant PCM value" in out_only and "weak evidence" in out_only


async def test_esphome_transport_feeds_mic_level_log(caplog):
    import logging

    dev = FakeDevice()
    now = [0.0]
    async with running(dev, Stt()) as s:
        s.transport.mic_level._clock = lambda: now[0]
        with caplog.at_level(logging.INFO, logger="esphome_satellite.transport"):
            await s.transport.on_audio(bytes(3200))
            now[0] = 60.0
            await s.transport.on_audio(bytes(3200))
        assert any("flat" in r.message and "-96.0 dBFS" in r.message and r.levelno == logging.WARNING for r in caplog.records)


async def test_real_device_tracks_wake_words_active_and_notifies_on_change(caplog, monkeypatch):
    import logging
    from types import SimpleNamespace as NS
    from esphome_satellite import device as sat_device
    from esphome_satellite.device import Device

    async def fake_local_addr(_d, _p):
        return "127.0.0.1"

    monkeypatch.setattr(sat_device, "local_address", fake_local_addr)

    class TrackingFakeClient:
        def __init__(self, initial_words: list[str]) -> None:
            self.active = list(initial_words)
            self.fail_set: Exception | None = None

        async def device_info(self):
            return NS(name="den-voice", project_name="")

        async def list_entities_services(self):
            return [], []

        def subscribe_states(self, cb):
            pass

        def subscribe_logs(self, cb, log_level):
            pass

        def subscribe_voice_assistant(self, **kw):
            pass

        async def get_voice_assistant_configuration(self, timeout):  # noqa: ASYNC109
            return NS(available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu"), NS(id="hey_jarvis", wake_word="Hey Jarvis")],
                      active_wake_words=list(self.active))

        async def set_voice_assistant_configuration(self, words):
            if self.fail_set is not None:
                raise self.fail_set
            self.active = list(words)

    changes: list[list[str] | None] = []
    dev_holder: list[Device] = []

    async def no_addr(_h, _p):
        pass

    # 1) Startup with no active wake words: sets wake_words_active=[], fires on_change, and logs warning.
    dev_empty = Device("127.0.0.1", on_address=no_addr, on_change=lambda: changes.append(dev_holder[0].wake_words_active))
    dev_holder.append(dev_empty)
    handler = NS(on_state=lambda _p: None, on_mute=lambda: None, on_stop=lambda _a: None, on_played=lambda: None, on_player_quiet=lambda: None)
    with caplog.at_level(logging.WARNING, logger="esphome_satellite.device"):
        await dev_empty._set_up(TrackingFakeClient([]), "127.0.0.1", handler, asyncio.Event())
    assert dev_empty.wake_words_active == []
    assert changes == [[]]
    assert any("wake words are off on the device" in r.message for r in caplog.records)

    # 2) Startup with configured wake words updates active list, 3) switch off sets [], 4) switch on restores.
    client = TrackingFakeClient(["hey_jarvis"])
    changes.clear()
    dev_holder.clear()
    dev = Device("127.0.0.1", wake_words=["okay_nabu"], on_address=no_addr, on_change=lambda: changes.append(dev_holder[0].wake_words_active))
    dev_holder.append(dev)
    await dev._set_up(client, "127.0.0.1", handler, asyncio.Event())
    assert dev.wake_words_active == ["okay_nabu"]
    assert client.active == ["okay_nabu"]

    # Failed switch-off leaves wake_words_active unchanged and switched_off False.
    client.fail_set = TimeoutError("boom")
    await dev.wake_words_on(False)
    assert dev.wake_words_active == ["okay_nabu"]
    assert dev.wake_words_switched_off is False

    # Reset flag to simulate a later retry that succeeds.
    client.fail_set = None
    dev._wake_off = False
    await dev.wake_words_on(False)
    assert dev.wake_words_active == []
    assert dev.wake_words_switched_off is True

    # Failed switch-on leaves wake_words_active as [] and switched_off True.
    client.fail_set = TimeoutError("boom")
    await dev.wake_words_on(True)
    assert dev.wake_words_active == []
    assert dev.wake_words_switched_off is True

    # Succeeding switch-on restores wake_words_active and clears switched_off.
    client.fail_set = None
    dev._wake_off = True
    await dev.wake_words_on(True)
    assert dev.wake_words_active == ["okay_nabu"]
    assert dev.wake_words_switched_off is False


async def test_session_logs_and_state_line_follow_confirmed_wake_word_state(caplog):
    import logging
    from onmysayso_voice.transport import EnergyVad

    class FakeControlDevice:
        muted = False
        up = True
        wants_flac = False
        can_listen_while_playing = False

        def __init__(self, active: list[str], *, fail_switch: bool = False) -> None:
            self.wake_words_active: list[str] | None = list(active)
            self.wake_words_switched_off = False
            self.fail_switch = fail_switch
            self._usual = list(active)

        async def wake_words_on(self, on: bool) -> None:
            if self.fail_switch:
                return  # simulates APIConnectionError/TimeoutError leaving state unchanged
            if not on and self.wake_words_active:
                self.wake_words_active = []
                self.wake_words_switched_off = True
            elif on and self.wake_words_switched_off:
                self.wake_words_active = list(self._usual)
                self.wake_words_switched_off = False

    cfg = config(wake_words={"okay_nabu": ACCOUNT},
                 while_playing={"sources": ["media_player.den"], "behavior": "button", "linger_s": 0.05})

    # (a) Switch-off fails: state line and log must NOT claim wake words are off.
    dev_fail_off = FakeControlDevice(["okay_nabu"], fail_switch=True)
    s_off = Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), stand_in=dev_fail_off, vad_factory=EnergyVad)
    s_off.transport.problem = None
    with caplog.at_level(logging.INFO, logger="esphome_satellite.session"):
        s_off._playback_heard(True)
        await asyncio.gather(*list(s_off._following))
    assert "wake words are off" not in s_off.state_line()
    assert any("were not switched off" in r.message for r in caplog.records)
    assert not any("wake words are off because of" in r.message for r in caplog.records)

    # (b) Switch-on fails when playback ends: log must NOT say "wake words are back on".
    caplog.clear()
    dev_fail_on = FakeControlDevice(["okay_nabu"], fail_switch=False)
    s_on = Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), stand_in=dev_fail_on, vad_factory=EnergyVad)
    s_on.transport.problem = None
    with caplog.at_level(logging.INFO, logger="esphome_satellite.session"):
        s_on._playback_heard(True)
        await asyncio.gather(*list(s_on._following))
        assert "wake words are off because of media_player.den" in s_on.state_line()
        dev_fail_on.fail_switch = True
        s_on._playback_heard(False)
        await asyncio.sleep(0.2)
        await asyncio.gather(*list(s_on._following))
    assert not any("wake words are back on" in r.message for r in caplog.records)
    assert any("still off on the device" in r.message for r in caplog.records)
    assert "wake words are off on the device" in s_on.state_line()

    # (c) Wake words already off in Home Assistant: log must NOT say "wake words are back on" or blame playback.
    caplog.clear()
    dev_ha_off = FakeControlDevice([])
    s_ha = Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), stand_in=dev_ha_off, vad_factory=EnergyVad)
    s_ha.transport.problem = None
    with caplog.at_level(logging.INFO, logger="esphome_satellite.session"):
        s_ha._playback_heard(True)
        await asyncio.gather(*list(s_ha._following))
        assert "wake words are off on the device" in s_ha.state_line()
        assert "because of" not in s_ha.state_line()
        s_ha._playback_heard(False)
        await asyncio.sleep(0.2)
        await asyncio.gather(*list(s_ha._following))
    assert not any("wake words are back on" in r.message for r in caplog.records)

    # (d) Normal button cycle: on_change fires AFTER wake words come back on so the state line is not stale.
    lines: list[str] = []
    dev_ok = FakeControlDevice(["okay_nabu"])
    s_ok = Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), stand_in=dev_ok, vad_factory=EnergyVad,
                   on_change=lambda: lines.append(s_ok.state_line()))
    s_ok.transport.problem = None
    s_ok._playback_heard(True)
    await asyncio.gather(*list(s_ok._following))
    assert "wake words are off because of media_player.den" in lines[-1]
    s_ok._playback_heard(False)
    await asyncio.sleep(0.2)
    await asyncio.gather(*list(s_ok._following))
    assert "wake words are off" not in lines[-1]


async def test_barge_in_follow_up_after_button_press_does_not_log_button_wake_off(caplog, monkeypatch):
    import logging
    from esphome_satellite import session as sat_session
    from onmysayso_voice.transport import EnergyVad
    from test_scenes import InMemoryAudioServer, SceneDevice

    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = SceneDevice(srv, speed=40.0, wake_words=[])
    dev.words = []
    dev.wake_words_active = []
    brain, tts = Brain(reply="One."), Tts()
    cfg = config(wake_words={}, listening={"barge_in": True, "listen_s": 2.0})
    with caplog.at_level(logging.WARNING, logger="esphome_satellite.session"):
        s = sat_session.Session(cfg, stt=Stt("first", "second"), tts=tts, brain=brain,
                                vad_factory=EnergyVad, stand_in=dev)
        task = asyncio.create_task(s.run())
        await until(lambda: s.transport.problem is None)
        try:
            await dev.wake(None)  # button press
            await dev.say(SPEECH)
            await until(lambda: brain.asked == ["first"] and s.transport.phase is Phase.LISTENING)
            button_logs = [r.message for r in caplog.records if "button press answered" in r.message]
            assert len(button_logs) == 1
            caplog.clear()
            await dev.say(SPEECH)  # follow-up turn in barge_in mode
            await until(lambda: brain.asked == ["first", "second"])
            await until(lambda: dev.state == "STREAMING_MICROPHONE" and s.transport.phase is Phase.LISTENING)
            assert not any("button press answered" in r.message for r in caplog.records)
        finally:
            s.quit()
            await asyncio.wait_for(task, 5)


@pytest.mark.parametrize("initial_active, expected_log", [
    (["okay_nabu"], "wake words are off because of media_player.den"),
    ([], "wake words are off on the device (none active)"),
])
async def test_startup_playback_before_device_connects_logs_once_wake_words_are_off(
    caplog, monkeypatch, initial_active, expected_log
):
    import logging
    from types import SimpleNamespace as NS
    from esphome_satellite import device as sat_device
    from esphome_satellite import session as sat_session
    from onmysayso_voice.transport import EnergyVad
    from test_scenes import InMemoryAudioServer

    class FakeServer(InMemoryAudioServer):
        async def start(self, *_a):
            pass

    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: FakeServer())

    async def fake_local_addr(_d, _p):
        return "127.0.0.1"

    monkeypatch.setattr(sat_device, "local_address", fake_local_addr)

    class ConnectingFakeClient:
        def __init__(self, active: list[str]) -> None:
            self.active = list(active)

        async def device_info(self):
            return NS(name="den-voice", project_name="")

        async def list_entities_services(self):
            return [], []

        def subscribe_states(self, cb):
            pass

        def subscribe_logs(self, cb, log_level):
            pass

        def subscribe_voice_assistant(self, **kw):
            pass

        async def get_voice_assistant_configuration(self, timeout):  # noqa: ASYNC109
            return NS(
                available_wake_words=[NS(id="okay_nabu", wake_word="Okay Nabu")],
                active_wake_words=list(self.active),
            )

        async def set_voice_assistant_configuration(self, words):
            self.active = list(words)

    cfg = config(
        wake_words={"okay_nabu": ACCOUNT},
        while_playing={"sources": ["media_player.den"], "behavior": "button", "linger_s": 0.05},
    )
    s = sat_session.Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), vad_factory=EnergyVad)
    assert s.device.up is False

    with caplog.at_level(logging.INFO, logger="esphome_satellite.session"):
        # Core reports playback is on before the device has connected.
        s._playback_heard(True)
        await asyncio.gather(*list(s._following))
        assert not any("were not switched off" in r.message for r in caplog.records)
        assert any("waiting for device" in r.message for r in caplog.records)

        # Now the device connects and applies the pending switch-off.
        client = ConnectingFakeClient(initial_active)
        await s.device._set_up(client, "127.0.0.1", s.transport, asyncio.Event())

    assert client.active == []
    off_logs = [r.message for r in caplog.records if expected_log in r.message]
    assert len(off_logs) == 1
    assert not any("were not switched off" in r.message for r in caplog.records)
    if initial_active:
        assert "wake words are off because of media_player.den" in s.state_line()
    else:
        assert "wake words are off on the device (none active)" in s.state_line()


async def test_press_after_muted_reply_and_tv_start_is_not_refused_as_stale_follow_up(monkeypatch):
    from types import SimpleNamespace as NS
    from esphome_satellite import session as sat_session
    from onmysayso_voice.transport import EnergyVad
    from test_scenes import InMemoryAudioServer, SceneDevice

    class MuteAwareDevice(SceneDevice):
        async def wake_words_on(self, on: bool) -> None:
            pass  # the session turns them off while a follow-up plays

        async def _playback(self, url: str) -> None:
            await self._sound(url)
            self.state = "IDLE"
            await self._finished(NS(success=True))
            # Real firmware does not open follow-up listening while the hardware mute switch is on.
            if self.go_on and self.state == "IDLE" and not self.muted:
                self.go_on = False
                await self.wake(None)

    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = MuteAwareDevice(srv, speed=40.0, wake_words=["okay_nabu"])
    cfg = config(wake_words={"okay_nabu": ACCOUNT},
                 people=PLAYING["people"],
                 while_playing={"sources": ["media_player.den"], "behavior": "careful", "linger_s": 5.0})
    s = sat_session.Session(cfg, stt=Stt("what time is it"), tts=Tts(seconds=0.5), brain=Brain(reply="Noon."),
                            picker=_Recognized(), vad_factory=EnergyVad, stand_in=dev)
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        # 1. Playback off: a reply starts and grants follow-up listening (_going_on=True).
        await dev.wake(None)
        await dev.say(SPEECH)
        await until(lambda: s.transport.phase is Phase.SPEAKING)
        assert s.transport._going_on is True
        # 2. Device is muted during the reply, so it will not start the follow-up.
        dev._tell_state(SwitchState(key=2, state=True))
        await until(lambda: s.transport.phase is Phase.IDLE)
        assert dev.runs == 1
        assert s.transport._going_on is False
        # 3. TV starts, person unmutes, and presses the button: must NOT be refused as a stale follow-up.
        s._playback_heard(True)
        dev._tell_state(SwitchState(key=2, state=False))
        assert await s.transport.on_start(None) is None
        assert s.transport.turn_source is TurnSource.BUTTON
        assert s.transport.phase is Phase.LISTENING
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)

    # Control: when NOT muted, a follow-up granted before playback began IS still refused once playback starts.
    s2 = Session(cfg, stt=Stt(), tts=Tts(), brain=Brain(), picker=_Recognized(), vad_factory=EnergyVad,
                 stand_in=type("D", (), {"muted": False, "up": True, "wants_flac": False, "can_listen_while_playing": False,
                                         "event": lambda *a, **kw: None, "wake_words_active": ["okay_nabu"],
                                         "wake_words_on": lambda self, on: asyncio.sleep(0)})())
    s2.transport._going_on = True
    s2._playback_heard(True)
    assert await s2.transport.on_start(None) is False
    assert s2.transport._going_on is False
    # While already muted, _go_on() does not grant a follow-up even when playback is off.
    s2._playback_heard(False)
    s2.device.muted = True
    assert s2.transport._go_on() is False


@pytest.mark.parametrize(("name", "said"), [("the small room upstairs on left", True), ("the small room upstairs left", False)])
async def test_check_says_when_the_assistant_will_not_be_told_the_room_name(monkeypatch, capsys, name, said):
    from esphome_satellite import __main__ as cli

    async def no_device(host, port):
        raise OSError

    monkeypatch.setattr(cli, "ipv4_address", no_device)
    cfg = replace(config(), room=name)
    await cli.check(cfg)
    assert (f"[room] name of {cfg.core.device_id}: the assistant is not told the room name" in capsys.readouterr().out) is said
