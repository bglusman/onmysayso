"""Talking over a reply on a device that cancels its own echo (``[listening] barge_in``)."""

import asyncio
import json

import pytest
from espfakes import ACCOUNT, Brain, FakeDevice, Stt, Tts, config, noise, until
from aioesphomeapi import MediaPlayerState, SwitchState
from test_session import SPEECH, TWO, running

from esphome_satellite.replay import Reply, Run, load_runs, replay
from esphome_satellite.transport import Phase
from onmysayso_client.settings import ConfigError
from onmysayso_voice.transport import EnergyVad

OPEN = {"barge_in": True}
LONG = Tts(seconds=6)
QUIET = bytes(48000)


def names(dev: FakeDevice) -> list[str]:
    return [e.name.removeprefix("VOICE_ASSISTANT_") for e in dev.events]


async def ask_and_wait_for_the_reply(dev: FakeDevice, s) -> None:
    await dev.wake()
    await dev.say(SPEECH)
    await until(lambda: s.transport.phase is Phase.SPEAKING and s.transport._clip.fetched_at is not None)
    await asyncio.sleep(0.6)  # past its first half second, which the echo canceller needs


async def test_talking_over_a_reply_stops_it_and_what_was_said_is_answered_without_a_wake_word(caplog):
    caplog.set_level("INFO")
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("tell me a story", "no wait a second"), LONG, brain, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        assert dev.state == "STREAMING_MICROPHONE"
        await dev.say(SPEECH)
        await until(lambda: len(dev.urls) == 2)
        assert dev.heard == [] and dev.runs == 1  # the first one was not heard out, and nobody had to wake it
        assert brain.asked == ["tell me a story", "no wait a second"]
    assert not {"STT_VAD_END", "STT_END", "TTS_END", "RUN_END"} & set(names(dev)[:names(dev).index("TTS_START") + 1])
    assert "it stops: 4 words" in caplog.text and "did not confirm a stop" not in caplog.text


@pytest.mark.parametrize("over, why", [("", "0 of 2 words"), ("Here is the", "its own echo"), ("hmm", "0 of 2 words"), ("lamp", "1 of 2 words")])
async def test_a_cough_the_echo_and_a_single_word_do_not_stop_a_reply(over, why, caplog):
    caplog.set_level("INFO")
    dev, brain, tts = FakeDevice(speed=2.0), Brain("Here is the answer to that."), Tts(seconds=4)
    async with running(dev, Stt("tell me a story", over), tts, brain, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 1)
        assert dev.heard == [tts.pcm] and brain.asked == ["tell me a story"]
    assert f"it goes on: {why}" in caplog.text


@pytest.mark.parametrize("person", [ACCOUNT, "kitchen-second"])
async def test_the_word_stop_alone_stops_it_and_ends_the_conversation(person):
    class Picker:
        async def pick(self, pcm):
            return person
    dev, tts = FakeDevice(speed=4.0), Tts(seconds=6)
    async with running(dev, Stt("tell me a story", "stop"), tts, picker=Picker(), wake_words=TWO, listening={**OPEN, "listen_s": 30}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.say(SPEECH)
        await until(lambda: tts.said[-1] == "Okay.")
        await until(lambda: dev.state == "IDLE" or s.transport.phase is Phase.IDLE, 5)
        assert dev.heard and dev.runs == 1 and names(dev)[-1] == "RUN_END"


async def test_a_follow_up_needs_no_wake_word_and_silence_closes_the_microphone():
    dev, brain, tts = FakeDevice(), Brain(), Tts()
    async with running(dev, Stt("what time is it", "and tomorrow"), tts, brain, listening=OPEN) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: s.transport.phase is Phase.LISTENING and dev.heard)
        assert names(dev)[-1] == "STT_START"  # its light shows that it listens
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 2)
        await until(lambda: s.transport.phase is Phase.IDLE)
        assert dev.state == "IDLE" and dev.runs == 1
        assert brain.asked == ["what time is it", "and tomorrow"] and dev.heard == [tts.pcm, tts.pcm]


async def test_a_noise_leaves_the_microphone_open_for_the_rest_of_its_time_without_a_silent_reply():
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("", "what time is it"), brain=brain, listening={**OPEN, "listen_s": 3}) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: s.transport.phase is Phase.LISTENING)
        assert dev.urls == [] and dev.runs == 1
        await dev.say(SPEECH)
        await until(lambda: brain.asked == ["what time is it"])


async def test_what_began_over_the_end_of_a_reply_is_awaited_although_nobody_else_speaks():
    class Slow(Stt):
        async def transcribe(self, pcm):
            await asyncio.sleep(0.9 if self.heard else 0)  # longer than it listens
            return await super().transcribe(pcm)
    dev, brain = FakeDevice(speed=2.0), Brain()
    async with running(dev, Slow("tell me a story", "and then what happened"), Tts(seconds=1.4), brain, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.say(SPEECH)
        await until(lambda: len(brain.asked) == 2)
        assert "RUN_END" not in names(dev)


async def test_a_conversation_still_has_its_limit():
    dev = FakeDevice()
    async with running(dev, Stt("one"), listening={**OPEN, "conversation_max_s": 0.01}):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.heard and dev.state == "IDLE")
        assert dev.runs == 1


async def test_a_sentence_begun_before_the_limit_is_heard_to_its_end_and_answered():
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("tell me a story", "no wait", "no wait a second"), LONG, brain, listening={**OPEN, "conversation_max_s": 1.0}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.hear(noise(3) + QUIET, 0.03)
        await until(lambda: len(brain.asked) == 2)


async def test_a_sentence_begun_while_a_noise_was_looked_at_is_heard_to_its_end():
    class Slow(Stt):
        async def transcribe(self, pcm):
            text = await super().transcribe(pcm)
            await asyncio.sleep(1.2 if len(self.heard) == 1 else 0)
            return text
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Slow("", "what time is it"), brain=brain, listening={**OPEN, "listen_s": 1}):
        await dev.wake()
        await dev.say(SPEECH)
        await dev.hear(noise(3) + QUIET, 0.03)
        await until(lambda: brain.asked == ["what time is it"])


async def test_a_television_that_never_stops_does_not_hold_the_microphone_past_the_limit(monkeypatch):
    monkeypatch.setattr("esphome_satellite.transport.UTTERANCE_S", 1.0)
    dev = FakeDevice(speed=1.0)
    async with running(dev, Stt("tell me a story", *["and now the news"] * 50), Tts(seconds=1.5), listening={**OPEN, "conversation_max_s": 0.5}):
        await dev.wake()
        await dev.say(SPEECH)
        began = asyncio.get_running_loop().time()
        await dev.hear(noise(12), 0.03)
        assert dev.state == "IDLE" and asyncio.get_running_loop().time() - began < 8


async def test_the_button_drops_what_was_said_while_it_was_thinking():
    dev, brain = FakeDevice(), Brain(wait_s=2.5)
    async with running(dev, Stt("first", "second"), brain=brain, listening={**OPEN, "listen_s": 5}) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: s.transport.phase is Phase.THINKING)
        await dev.hear(SPEECH + QUIET, 0.03)
        await dev.button()
        await until(lambda: not s.transport._turns)
        await asyncio.sleep(0.2)
        assert brain.asked == ["first"] and dev.urls == []


async def test_a_run_that_begins_while_the_player_is_still_being_stopped_is_not_ended_by_that():
    dev = FakeDevice(speed=1.0)
    async with running(dev, Stt("tell me a story"), LONG, listening={**OPEN, "listen_s": 30}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        s.device.stop_playing = lambda: None  # it takes its time
        await dev.button()
        assert names(dev)[-1] == "RUN_END"
        await dev.wake()
        await asyncio.sleep(2.3)  # past the wait for the player
        assert dev.state == "STREAMING_MICROPHONE" and s.transport.phase is Phase.LISTENING


async def test_the_button_or_a_wake_word_silences_the_player_which_the_device_itself_leaves_playing():
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("tell me a story", "what time is it"), LONG, brain, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await asyncio.wait_for(dev.button(), 2)
        await until(lambda: s.transport.phase is Phase.IDLE and dev._play.done(), 2)
        assert dev.heard == [] and names(dev)[-1] == "RUN_END"
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: len(dev.urls) == 2)
        assert brain.asked == ["tell me a story", "what time is it"]


async def test_a_timer_that_rings_while_it_listens_is_said_and_it_listens_on():
    dev, tts = FakeDevice(), Tts()
    async with running(dev, Stt(), tts, listening={**OPEN, "listen_s": 3}) as s:
        await dev.wake()
        s.core._on_notify(ACCOUNT, "timer", "Your tea timer is done.", "tea", 60)
        await until(lambda: dev.heard and s.transport.phase is Phase.LISTENING)
        assert dev.heard == [tts.pcm] and dev.state == "STREAMING_MICROPHONE" and dev.runs == 1


async def test_a_reply_that_was_never_fetched_does_not_leave_it_hanging(caplog, monkeypatch):
    monkeypatch.setattr("esphome_satellite.transport.FETCH_S", 0.3)
    dev = FakeDevice(fetches=False)
    async with running(dev, Stt("one"), listening=OPEN) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(dev.urls) and s.transport.phase is Phase.IDLE)
        assert "turn from kitchen-voice failed" in caplog.text


async def test_the_end_of_another_sound_is_not_the_end_of_a_reply_that_has_not_begun():
    dev = FakeDevice(fetches=False)
    async with running(dev, Stt("one"), listening=OPEN) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: bool(dev.urls))
        dev._player(MediaPlayerState.ANNOUNCING)  # its wake tone, say
        dev._player(MediaPlayerState.IDLE)
        await asyncio.sleep(0.05)
        assert not s.transport._played.is_set() and s.transport.phase is Phase.SPEAKING


async def test_the_mute_switch_during_a_reply_ends_the_listening_with_the_reply():
    dev = FakeDevice(speed=2.0)
    async with running(dev, Stt("tell me a story"), Tts(seconds=3), listening={**OPEN, "listen_s": 30}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        dev._tell_state(SwitchState(key=2, state=True))
        await until(lambda: dev.heard and s.transport.phase is Phase.IDLE, 4)
        assert dev.state == "IDLE"


async def test_muted_during_a_timer_it_does_not_go_on_listening():
    dev = FakeDevice()
    async with running(dev, Stt(), Tts(seconds=2), listening={**OPEN, "listen_s": 30}) as s:
        await dev.wake()
        s.core._on_notify(ACCOUNT, "timer", "Your tea timer is done.", "tea", 60)
        await until(lambda: s.transport.phase is Phase.SPEAKING)
        dev._tell_state(SwitchState(key=2, state=True))
        await until(lambda: s.transport.phase is Phase.IDLE)
        assert dev.state == "IDLE" and dev.heard


async def test_it_comes_back_after_the_device_drops_out_in_the_middle_of_a_reply():
    dev = FakeDevice(speed=1.0)
    async with running(dev, Stt("one", "two"), LONG, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        dev._play.cancel()
        await dev.drop()
        await until(lambda: dev.connects == 2 and s.device.up and s.transport._clip is None)
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: len(dev.urls) == 2)


async def test_who_was_recognized_is_who_speaks_next_also_over_the_first_reply():
    class Picker:
        async def pick(self, pcm):
            return "kitchen-second"
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("one", "wait a second", "three"), Tts(seconds=2), brain, picker=Picker(), wake_words=TWO, listening={**OPEN, "listen_s": 3}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 1 and s.transport.phase is Phase.LISTENING)
        await dev.say(SPEECH)
        await until(lambda: len(brain.asked) == 3)
        assert s.transport._ear == "kitchen-second"
    assert {a.person for a in brain.access} == {"kitchen-second"}


async def test_an_atom_cannot_listen_while_it_plays_so_the_setting_is_refused_there(caplog):
    dev = FakeDevice(project="m5stack.atom-echo-wake-word-voice-assistant")
    async with running(dev, Stt("hello"), listening=OPEN):
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: dev.runs == 2)
    assert "cannot listen while it plays" in caplog.text
    assert "STT_VAD_END" in names(dev) and "TTS_END" in names(dev)


def test_it_is_off_unless_asked_for():
    assert not config().barge_in and config(listening=OPEN).barge_in
    with pytest.raises(ConfigError, match="barge_in_min_words"):
        config(listening={"barge_in_min_words": -1})


def test_it_is_refused_where_another_loudspeaker_speaks():
    with pytest.raises(ConfigError, match="cancels only the echo of its own loudspeaker"):
        config(listening=OPEN, reply={"speaker": "default"})


def events_of(where) -> list[dict]:
    (call,) = where.iterdir()
    return [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("recorded, kept", [(ACCOUNT, False), ("*", True)])
async def test_a_recording_of_one_person_holds_nothing_said_for_another(tmp_path, recorded, kept):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": recorded}
    dev, over = FakeDevice(speed=2.0), noise(0.6, level=0.4)
    async with running(dev, Stt("lamp"), Tts(seconds=3), environ=env, wake_words=TWO, listening={**OPEN, "listen_s": 5}) as s:
        await dev.wake()
        await dev.hear(bytes(3200))
        s.core._on_notify("kitchen-second", "timer", "Their timer is done.", "a secret", 60)
        await until(lambda: s.transport.phase is Phase.SPEAKING)
        await asyncio.sleep(0.6)
        await dev.hear(over + QUIET)  # with what is left of the echo in it
        await until(lambda: dev.heard and s.transport.phase is Phase.LISTENING)
        s.core._on_notify(ACCOUNT, "timer", "Your timer is done.", "tea", 60)
        await until(lambda: len(dev.heard) == 2 and s.transport.phase is Phase.LISTENING)
    events = events_of(tmp_path)
    assert [e["event"] for e in events].count("reply_start") == 1 + kept
    assert ("over_reply" in [e["event"] for e in events]) == kept
    (call,) = tmp_path.iterdir()
    sizes = {e["event"]: (call / e.get("reply_file", e.get("file"))).read_bytes() for e in events if e["event"] in ("call_start", "microphone_start")}
    assert (over[:2000] in sizes["microphone_start"]) == kept
    assert len(sizes["call_start"]) == 44 + (1 + kept) * 3 * 48000


async def test_what_is_decided_after_the_reply_has_ended_is_recorded_too(tmp_path):
    class Slow(Stt):
        async def transcribe(self, pcm):
            await asyncio.sleep(0.9 if self.heard else 0)
            return await super().transcribe(pcm)
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    dev, judged = FakeDevice(speed=2.0), []
    async with running(dev, Slow("tell me a story", "hmm"), Tts(seconds=1.6), environ=env, listening={**OPEN, "listen_s": 3}) as s:
        s.transport.on_judged = judged.append
        await ask_and_wait_for_the_reply(dev, s)
        await dev.say(SPEECH)
        await until(lambda: bool(judged))
    kinds = [e["event"] for e in events_of(tmp_path)]
    assert kinds.index("over_reply") > kinds.index("reply_end")
    (run,) = load_runs(next(tmp_path.iterdir()))
    assert run.judged == ("it goes on: 0 of 2 words",)


async def test_a_replay_goes_on_after_a_reply_that_could_not_be_transcribed_and_counts_what_is_judged_differently():
    class Fails(Stt):
        async def transcribe(self, pcm):
            if not self.heard:
                self.heard.append(pcm)
                raise ConnectionError("no server")
            return await super().transcribe(pcm)
    run = Run(ACCOUNT, 1.0, SPEECH + bytes(64000), (Reply(60000, noise(1, rate=24000), 24000),), ("it stops: 9 words",))
    lines: list[str] = []
    assert await replay(config(listening=OPEN), [run, run], stt=Fails("Here.", "tell me"), say=lines.append, vad_factory=EnergyVad) == 2
    assert "SPEECH TO TEXT FAILED  ConnectionError" in lines[0] and "    asked  tell me" in lines


async def test_a_timer_is_not_taken_for_the_answer_in_a_replay():
    pcm = noise(1, rate=24000)
    run = Run(ACCOUNT, 1.0, SPEECH + bytes(64000), (Reply(1000, pcm, 24000, announcement=True), Reply(50000, pcm, 24000)))
    stt = Stt("Here.", "tell me")
    await replay(config(listening=OPEN), [run], stt=stt, say=lambda _: None, vad_factory=EnergyVad)
    assert len(stt.heard) == 2  # the answer's words and the request: the timer's were not needed


async def recorded_interruption(tmp_path, *texts):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    dev = FakeDevice(speed=1.0)
    async with running(dev, Stt("tell me a story", *texts), Tts(seconds=5), environ=env, listening=OPEN) as s:
        await dev.wake()
        await dev.hear(SPEECH + QUIET, 0.03)
        await until(lambda: s.transport.phase is Phase.SPEAKING)
        await dev.hear(bytes(32000) + SPEECH + QUIET, 0.03)
        await dev.hear(bytes(32000 * 5), 0.03)
        await until(lambda: s.transport.phase is Phase.IDLE)
    (call,) = tmp_path.iterdir()
    return call


@pytest.mark.parametrize("over, why", [("wait a second", "it stops: 3 words"), ("hmm", "it goes on: 0 of 2 words")])
async def test_what_is_said_over_a_reply_is_recorded_and_can_be_replayed(tmp_path, over, why):
    call = await recorded_interruption(tmp_path, over)
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert why in [e["why"] for e in events if e["event"] == "over_reply"]
    (run,) = load_runs(call)
    reply = run.replies[0]
    assert SPEECH[:2000] in run.pcm[reply.start:] and reply.pcm.startswith(LONG.pcm[:1000])
    lines: list[str] = []
    stt = Stt("Here is the answer.", *(["Yes."] if len(run.replies) > 1 else []), "tell me a story", over)
    await replay(config(listening=OPEN), [run], stt=stt, say=lines.append, vad_factory=EnergyVad)
    assert any(why in line for line in lines) and any("before        the same" in line for line in lines), lines


class LateToFallSilent(FakeDevice):
    """Its player reports the end of a stopped sound only after a while."""

    def media_player_command(self, key, *, command=None, media_url=None, announcement):
        if media_url is not None:
            super().media_player_command(key, media_url=media_url, announcement=announcement)
            return
        self._play = None
        asyncio.get_running_loop().call_later(0.3, self._stopping.set)


async def test_a_timer_that_waited_behind_a_stopped_reply_is_heard_out():
    dev, tts = LateToFallSilent(speed=1.0), Tts(seconds=2)
    async with running(dev, Stt("tell me a story", "no wait a second"), tts, Brain(wait_s=0), listening={**OPEN, "listen_s": 6}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        s.core._on_notify(ACCOUNT, "timer", "Your tea timer is done.", "tea", 60)
        await asyncio.sleep(0.2)
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 2)  # the timer and the answer
    assert len(tts.said) == 3


@pytest.mark.parametrize("listening", [OPEN, {}])
async def test_the_button_drops_a_second_request_with_and_without_the_setting(listening):
    class Slow(Stt):
        async def transcribe(self, pcm):
            text, first = await super().transcribe(pcm), len(self.heard) == 1
            await asyncio.sleep(0.6 if first else 0)
            return text
    dev, brain = FakeDevice(speed=4.0), Brain(wait_s=0.6)
    async with running(dev, Slow("first request", "second request"), brain=brain, listening={**listening, "listen_s": 5}) as s:
        await dev.wake()
        await dev.say(SPEECH)
        await dev.hear(SPEECH + QUIET, 0.01)
        await until(lambda: s.transport.phase is Phase.THINKING)
        await dev.button()
        await asyncio.sleep(1.8)
    assert "second request" not in brain.asked and not dev.urls


async def test_a_reply_stopped_on_the_device_is_no_changed_judgement_in_a_replay(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    dev = FakeDevice(speed=1.0)
    async with running(dev, Stt("tell me a story"), Tts(seconds=5), environ=env, listening=OPEN) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await dev.button()
        await until(lambda: s.transport.phase is Phase.IDLE)
    (run,) = load_runs(next(tmp_path.iterdir()))
    assert run.stopped and not run.judged
    lines: list[str] = []
    assert await replay(config(listening=OPEN), [run], stt=Stt("Here.", "tell me a story"), say=lines.append, vad_factory=EnergyVad) == 0
    assert any("stopped on the device" in line for line in lines)


class NeverDone(Tts):
    """The first reply is still being made when it is cut."""

    async def synthesize_pcm(self, text):
        first, made = not self.said, 0
        async for part in super().synthesize_pcm(text):
            yield part
            made += len(part)
            if first and made >= 72000:
                await asyncio.sleep(30)


@pytest.mark.parametrize("player", [FakeDevice, LateToFallSilent])
async def test_a_timer_behind_a_reply_cut_while_it_was_being_made_is_heard_and_recorded_for_nobody_else(player, tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ACCOUNT}
    dev, tts = player(speed=1.0), NeverDone(seconds=2)
    async with running(dev, Stt("tell me a story", "no wait a second"), tts, environ=env, wake_words=TWO, listening={**OPEN, "listen_s": 4}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        s.core._on_notify("kitchen-second", "timer", "Their timer is done.", "a secret", 60)
        await asyncio.sleep(0.2)
        await dev.say(SPEECH)
        await until(lambda: len(dev.heard) == 2)
    assert len(dev.urls) == len(tts.said) == 3
    starts = [e for e in events_of(tmp_path) if e["event"] == "reply_start"]
    assert len(starts) == 2 and not any(e["announcement"] for e in starts)


async def test_a_conversation_past_its_time_ends_after_a_reply_cut_while_it_was_being_made():
    dev, brain = FakeDevice(speed=1.0), Brain()
    async with running(dev, Stt("tell me a story"), NeverDone(seconds=4), brain, listening={**OPEN, "listen_s": 20, "conversation_max_s": 1}) as s:
        await ask_and_wait_for_the_reply(dev, s)
        await asyncio.sleep(0.6)
        await s.core.interrupt()
        await until(lambda: s.transport.phase is Phase.IDLE, 3)


async def test_a_replay_with_the_setting_off_says_that_it_judged_nothing():
    run, lines = Run(ACCOUNT, 1.0, SPEECH + bytes(64000), (), ("it stops: 3 words",)), []
    assert await replay(config(), [run], stt=Stt("tell me"), tts=Tts(), say=lines.append, vad_factory=EnergyVad) == 0
    assert any("not judged" in line for line in lines)


async def test_an_announcement_after_the_wake_word_waits_for_what_is_then_said():
    dev, tts, stt = FakeDevice(), Tts(), Stt("what time is it")
    async with running(dev, stt, tts, listening={**OPEN, "listen_s": 3}) as s:
        await dev.wake()
        s.core._on_notify(ACCOUNT, "announcement", "Dinner is ready.", None, None)
        await asyncio.sleep(0.4)
        assert dev.heard == [] and stt.heard == []
        await dev.say(SPEECH)
        await until(lambda: len(dev.urls) == 2)
        assert len(stt.heard) == 1
