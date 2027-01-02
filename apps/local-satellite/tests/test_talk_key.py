"""The talk key: what the button on a room speaker does, on the computer satellite. A fake room and the real ``VoiceCore``."""

import asyncio

import numpy as np
import pytest
from satfakes import ACCOUNT, SPEECH_LEVEL, Brain, FakeRoom, Stt, Tts, config, noise, parts, until, wake_and

from onmysayso_client.settings import ConfigError
from local_satellite.__main__ import key_handler
from local_satellite.session import Session


class KeyBrain(Brain):
    """A core that is told where each turn came from and when the satellite listens; ``hold`` keeps it thinking."""

    accepts_turn_source = True

    def __init__(self, reply: str = "Here is the answer.") -> None:
        super().__init__(reply)
        self.sources, self.listens = [], []
        self.hold: asyncio.Event | None = None

    async def reply(self, text, history, access, turn_source=None):
        self.sources.append(turn_source)
        answer = await super().reply(text, history, access)
        if self.hold is not None:
            await self.hold.wait()
        return answer

    def listen_start(self, account, source):
        self.listens.append(source)

    def listen_end(self):
        self.listens.append("end")


class Running:
    def __init__(self, *texts: str, cfg=None, tts: Tts | None = None, **kw) -> None:
        self.room, self.stt, self.tts, self.brain = FakeRoom(), Stt(*texts), tts or Tts(), KeyBrain()
        self.s = Session(cfg or config(), self.room, stt=self.stt, tts=self.tts, brain=self.brain, **parts(**kw))

    async def __aenter__(self):
        self.task = asyncio.create_task(self.s.run())
        await until(lambda: self.s.transport.audio.up or self.task.done())
        await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *exc):
        self.s.quit()
        await asyncio.wait_for(self.task, 5)

    async def say(self, seconds: float = 0.6) -> None:
        self.room.speak(np.concatenate([noise(seconds, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await until(lambda: self.room.said_all)
        await asyncio.sleep(0.4)

    def asleep(self) -> bool:
        return self.s.state_line().startswith("ASLEEP")

    def toned(self) -> bool:
        return bool(np.abs(self.room.played).max(initial=0) > 0.01)


async def test_the_key_listens_without_the_wake_phrase_and_grants_what_a_wake_does():
    cfg = config(room={"kind": "shared"})
    async with Running("what time is it?", "and tomorrow?", "Librarian, hello", cfg=cfg) as r:
        await r.say()  # before the press: never leaves memory
        assert r.stt.heard == [] and r.asleep()
        await r.s.press()
        assert r.s.state_line().startswith("LISTENING") and r.brain.listens == ["button"]
        await until(r.toned)
        await r.say()
        await until(lambda: r.tts.said == ["Here is the answer."] and not r.s.busy)
        await r.say()
        await until(lambda: len(r.tts.said) == 2 and not r.s.busy)
        # the key's request is not asked whether it was meant for the assistant; what follows the answer is a follow-up
        assert r.brain.asked == ["what time is it?", "and tomorrow?"] and r.brain.sources == [None, "followup"]
        pressed_access = r.brain.access[0]
        await r.s.press()  # ends the follow-up window
        r.room.speak(wake_and())
        await until(lambda: len(r.brain.asked) == 3)
        assert pressed_access == r.brain.access[2] and pressed_access.profile == "unknown" and pressed_access.person == ACCOUNT


async def test_silence_after_the_key_ends_the_listening():
    async with Running("too late", cfg=config(listening={"idle_s": 1.0})) as r:
        await r.s.press()
        await until(lambda: r.asleep() and r.brain.listens[-1] == "end")
        await r.say()
        assert r.stt.heard == [] and r.brain.asked == []


async def test_pressing_again_while_it_listens_drops_what_was_being_said():
    async with Running("what was dropped", "what was kept") as r:
        await r.s.press()
        r.room.speak(np.concatenate([noise(1.5, SPEECH_LEVEL), np.zeros(16000, "<i2")]))
        await asyncio.sleep(0.8)
        await r.s.press()
        assert r.asleep() and r.brain.listens[-1] == "end"
        await until(lambda: r.room.said_all)
        await asyncio.sleep(0.5)
        assert r.stt.heard == [] and r.brain.asked == []
        await r.s.press()
        await r.say()
        await until(lambda: r.brain.asked == ["what was dropped"])  # the script's first line: this is the first audio heard


async def test_pressing_while_it_thinks_means_no_answer_is_spoken_and_the_next_one_is():
    async with Running("one", "two") as r:
        r.brain.hold = asyncio.Event()
        await r.s.press()
        await r.say()
        await until(lambda: r.brain.asked == ["one"])
        await r.s.press()
        assert r.asleep()
        r.brain.hold.set()
        await until(lambda: not r.s.busy)
        await asyncio.sleep(0.3)
        assert r.tts.said == [] and r.asleep()
        r.brain.hold = None
        await r.s.press()
        await r.say()
        await until(lambda: r.brain.asked == ["one", "two"] and r.tts.said == ["Here is the answer."])


async def test_a_call_that_comes_and_goes_does_not_bring_back_an_answer_the_key_ended():
    other: list[str | None] = [None]
    async with Running("one", mic_in_use=lambda: other[0], call_poll_s=0.02, call_tail_s=0.05) as r:
        r.brain.hold = asyncio.Event()
        await r.s.press()
        await r.say()
        await until(lambda: r.brain.asked == ["one"])
        await r.s.press()
        other[0] = "Some Call App"
        await until(lambda: r.s.in_call)
        other[0] = None
        await until(lambda: not r.s.in_call)
        r.brain.hold.set()
        await until(lambda: not r.s.busy)
        await asyncio.sleep(0.3)
        assert r.tts.said == []


async def test_pressing_while_it_talks_stops_the_reply_and_ends_the_conversation():
    async with Running("one", "two", tts=Tts(5.0)) as r:
        await r.s.press()
        await r.say()
        await until(lambda: r.s.state_line().startswith("SPEAKING"))
        await r.s.press()
        await until(lambda: r.asleep() and not r.s.busy, 3)
        await asyncio.sleep(1.0)  # past the tail that is kept out after its own voice
        await r.say()
        assert r.brain.asked == ["one"] and len(r.stt.heard) == 1


async def test_a_noise_does_not_use_up_the_press():
    async with Running("", "turn it up") as r:
        await r.s.press()
        await r.say()
        await until(lambda: len(r.stt.heard) == 1 and not r.s.busy)
        await r.say()
        await until(lambda: r.brain.asked == ["turn it up"])
        assert r.brain.sources == [None]


async def test_the_key_never_opens_a_muted_microphone_or_one_closed_for_a_call():
    async with Running("nothing") as r:
        await r.s.set_mute(True)
        await r.s.press()
        assert r.s.transport.audio._in is None and r.brain.listens == ["end"]
        await r.s.set_mute(False)
        r.s.in_call = True  # as ``_yield_to_calls`` sets it
        await r.s._apply_mic()
        r.brain.listens.clear()
        await r.s.press()
        assert r.s.transport.audio._in is None and r.brain.listens == [] and not r.toned()


async def test_where_the_microphone_gate_never_closes_the_core_is_still_told_when_listening_ends():
    cfg = config(listening={"wake": "off", "idle_s": 0.5})
    async with Running(cfg=cfg) as r:
        await r.s.press()
        assert r.brain.listens == ["button"]
        await until(lambda: r.brain.listens == ["button", "end"], 3)


def test_one_key_press_is_one_however_long_it_is_held():
    pressed, now = [], [0.0]

    class S:
        muted = False

        def press(self):
            return "press"

    key = key_handler(S(), pressed.append, "t", clock=lambda: now[0])
    for at in (0.0, 0.5, 0.55, 0.6, 1.1):  # held: the repeats follow closely
        now[0] = at
        key("t")
    assert pressed == ["press"]
    now[0] = 2.0
    key("t")
    key(" ")  # not the talk key here
    assert pressed == ["press", "press"]


def test_the_talk_key_is_configurable_and_cannot_take_another_keys_place():
    assert config().talk_key == " "
    assert config(keys={"talk": "T"}).talk_key == "t"
    assert config(keys={"talk": "space"}).talk_key == " "
    for bad in ("m", "S", "q", "", "ab", "\n"):
        with pytest.raises(ConfigError, match=r"\[keys\] talk"):
            config(keys={"talk": bad})


async def test_pressing_while_a_timer_rings_silences_it():
    async with Running(tts=Tts(5.0)) as r:
        r.s.core._on_notify(ACCOUNT, "timer", "Your tea timer is done.", "tea", 60)
        await until(lambda: r.s.state_line().startswith("SPEAKING"))
        await until(r.toned)
        await r.s.press()
        await until(lambda: not r.s.state_line().startswith("SPEAKING"), 2)


async def test_an_announcement_after_the_key_waits_for_what_the_key_was_pressed_for():
    async with Running("what time is it?", cfg=config(room={"kind": "shared"})) as r:
        await r.s.press()
        r.s.core._on_notify(ACCOUNT, "announcement", "Dinner is ready.", None, None)
        await asyncio.sleep(0.5)
        assert r.tts.said == []
        await r.say()
        await until(lambda: len(r.tts.said) == 2 and not r.s.busy)
        assert sorted(r.tts.said) == ["Dinner is ready.", "Here is the answer."] and len(r.brain.asked) == 1


async def test_the_key_pressed_again_ends_the_wait_of_an_announcement():
    async with Running(cfg=config(room={"kind": "shared"})) as r:
        await r.s.press()
        r.s.core._on_notify(ACCOUNT, "announcement", "Dinner is ready.", None, None)
        await asyncio.sleep(0.3)
        assert r.tts.said == []
        await r.s.press()
        await until(lambda: r.tts.said == ["Dinner is ready."])


def test_how_long_an_announcement_waits_reaches_the_core():
    assert Running(cfg=config()).s.core._announce_wait_s == 30.0
    assert Running(cfg=config(listening={"announce_wait_s": 0})).s.core._announce_wait_s == 0
