"""An announcement waits while something is being said to the assistant, and only then (issue #186). Silent: the speaker is a list."""

import array
import asyncio
import random

import pytest

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, VoiceCore, WakeGate
from onmysayso_voice.transport.core import ANSWER_WAIT_S
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, run_simulated

ADULT = Speaker("acct-adult", Tier.ADULT)
NEWS = "Dinner is ready."


def sound(ms: int, amp: int) -> bytes:
    rnd = random.Random(20270102)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


class Words:
    """What speech-to-text reads, whatever the sound; a test sets it before the sound is read."""

    def __init__(self, text: str) -> None:
        self.text = text

    async def transcribe(self, pcm: bytes) -> str:
        return self.text


class Room:
    def __init__(self, *, words: str = "turn on the light", mode: str = "always", reply: str = "Done.", transport: FakeTransport | None = None,
                 **kw: object) -> None:
        self.words, self.tts, self.brain = Words(words), StubSynthesizer(), StubBrain(reply)
        self.transport = transport or FakeTransport(play_seconds=0.5)
        self.core = VoiceCore(transcriber=self.words, synthesizer=self.tts, brain=self.brain, wake_gate=WakeGate(mode=mode), **kw)

    async def __aenter__(self) -> "Room":
        self.call = asyncio.create_task(self.core.run(self.transport))
        self.transport.add_speaker(ADULT)
        await asyncio.sleep(0.1)
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.transport.close()
        self.call.cancel()
        await asyncio.gather(self.call, return_exceptions=True)

    async def hear(self, ms: int, amp: int = 8000) -> None:
        for _ in range(ms // 100):
            self.transport.feed(ADULT.identity, sound(100, amp))
            await asyncio.sleep(0.1)

    async def quiet(self, ms: int = 1000) -> None:
        await self.hear(ms, 20)

    def announce(self, kind: str = "announcement", text: str = NEWS) -> None:
        self.core._on_notify(ADULT.identity, kind, text, None, None)

    @property
    def said(self) -> bool:
        assert self.tts.said.count(NEWS) <= 1
        return NEWS in self.tts.said


def run(coro):
    return run_simulated(asyncio.wait_for(coro, 300))


@pytest.mark.parametrize("kind", ["announcement", "reminder"])
def test_it_waits_while_a_command_is_said_and_the_command_is_not_lost(kind):
    async def go():
        async with Room() as room:
            await room.hear(500)
            room.announce(kind)
            await room.hear(1500)
            assert not room.said
            await room.quiet(1500)
            assert room.said
            assert [a[0] for a in room.brain.asked] == ["turn on the light"]
    run(go())


@pytest.mark.parametrize("kind", ["timer", "alarm"])
def test_a_ring_does_not_wait(kind):
    async def go():
        async with Room() as room:
            await room.hear(500)
            room.announce(kind)
            await room.hear(200)
            assert room.said
    run(go())


def test_it_waits_after_a_bare_wake_word_for_the_command():
    async def go():
        async with Room(words="librarian", mode="wake_word") as room:
            await room.hear(800)
            await room.quiet(1500)
            room.announce()
            await room.quiet(int(ANSWER_WAIT_S * 1000) + 2000)  # longer than a question is waited on: the wake word still holds
            assert not room.said
            room.words.text = "turn on the light"
            await room.hear(1000)
            await room.quiet(2000)
            assert room.said and [a[0] for a in room.brain.asked] == ["turn on the light"]
    run(go())


@pytest.mark.parametrize(("words", "waits"), [("librarian turn on the light", True), ("did you see the game last night", False)])
def test_speech_with_no_wake_word_yet_is_waited_for_only_if_it_opens_with_one(words, waits):
    async def go():
        async with Room(words=words, mode="wake_word") as room:
            await room.hear(600)
            room.announce()
            await room.hear(2000)  # still talking
            assert room.said is not waits
    run(go())


def test_it_waits_for_the_answer_to_a_question_and_not_for_ever():
    async def go():
        async with Room(words="set a timer", reply="How long for?") as room:
            await room.hear(800)
            await room.quiet(2000)
            assert "How long for?" in room.tts.said
            room.announce()
            await room.quiet(3000)
            assert not room.said
            await room.quiet(int(ANSWER_WAIT_S * 1000))
            assert room.said
    run(go())


def test_the_answer_ends_the_wait():
    async def go():
        async with Room(words="set a timer", reply="How long for?") as room:
            await room.hear(800)
            await room.quiet(2000)
            room.announce()
            room.words.text, room.brain.reply_text = "ten minutes", "Done."
            await room.hear(800)
            assert not room.said
            await room.quiet(1500)
            assert room.said
    run(go())


def test_it_waits_while_the_device_listens_for_a_command():
    class Button(FakeTransport):
        pressed = True

        def awaiting_command(self) -> bool:
            return self.pressed

    async def go():
        async with Room(transport=Button()) as room:
            room.announce()
            await room.quiet(3000)
            assert not room.said
            room.transport.pressed = False
            await room.quiet(200)
            assert room.said
    run(go())


def test_speech_that_never_ends_delays_it_only_so_long():
    async def go():
        async with Room(announce_wait_s=4.0) as room:
            await room.hear(500)
            room.announce()
            await room.hear(3000)
            assert not room.said
            await room.hear(2000)
            assert room.said
    run(go())


def test_a_room_announcement_that_would_expire_is_said_and_not_dropped():
    async def go():
        async with Room() as room:  # the default wait is longer than this announcement is kept
            states: list[str] = []
            room.core._brain.notify_state = lambda account, notify_id, state: states.append(state)
            await room.hear(500)
            room.core._on_household_notify(ADULT.identity, "n1", NEWS, 5.0)
            await room.hear(3000)
            assert not room.said
            await room.hear(2000)
            assert room.said and states == ["playing"]
    run(go())


def test_the_wait_can_be_turned_off():
    async def go():
        async with Room(announce_wait_s=0) as room:
            await room.hear(500)
            room.announce()
            await room.hear(200)
            assert room.said
    run(go())


def test_it_waits_for_the_rest_of_a_sentence_that_trails_off():
    async def go():
        async with Room(words="turn on the ...", unfinished_wait_s=4.0) as room:
            await room.hear(800)
            await room.quiet(1000)  # the utterance has ended; its rest is waited for
            room.announce()
            await room.quiet(1000)
            assert not room.said
            await room.quiet(5000)
            assert room.said
    run(go())
