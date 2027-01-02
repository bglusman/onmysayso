"""Tests for keeping conversations current (never running behind in a queue).

All names and utterances are synthetic; sockets and real audio devices are never used.
"""

from __future__ import annotations

import array
import asyncio
import heapq
import itertools
import json
import logging
import random
import time
import unittest.mock as mock

import pytest

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, VoiceCore
from onmysayso_voice.transport.core import QUEUE_WARN_S, STALE_TURN_S, WAIT_SIGN_TEXT
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber, run_simulated
from onmysayso_voice.transport.types import SpeakerStream, Transport

SEED = 20261230
ADULT = Speaker("acct-one", Tier.ADULT)
CHILD = Speaker("acct-two", Tier.RESTRICTED)


def pcm(ms: int, amp: int, seed: int = SEED) -> bytes:
    rnd = random.Random(seed)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


_LOUD: dict[int, bytes] = {}
_QUIET: dict[int, bytes] = {}


def loud(ms: int) -> bytes:
    return _LOUD.setdefault(ms, pcm(ms, 8000))


def quiet(ms: int) -> bytes:
    return _QUIET.setdefault(ms, pcm(ms, 20))


def run(coro):
    return run_simulated(asyncio.wait_for(coro, 15))  # the pauses below are made-up time: all work is done first


async def drive(core: VoiceCore, t: FakeTransport, script) -> None:
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


class SimClock:
    """Deterministic simulated clock for multi-minute replay tests without wall-clock sleeps."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start
        self._seq = itertools.count()
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._real_sleep = asyncio.sleep

    def now(self) -> float:
        return self.t

    async def sleep(self, delay: float) -> None:
        if delay <= 0:
            await self._real_sleep(0)
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (self.t + delay, next(self._seq), fut))
        try:
            await fut
        except asyncio.CancelledError:
            fut.cancel()
            raise

    async def pump_until(self, done: asyncio.Future[object] | asyncio.Task[object], max_t: float = 2000.0) -> None:
        # No asyncio.wait_for around this: it would set its alarm by the real clock and be judged by this one, so that a machine that was
        # started less than a quarter of an hour ago (every CI runner) runs into the time limit at once.
        give_up = time.monotonic() + 60
        while not done.done():
            if time.monotonic() > give_up:
                raise RuntimeError(f"SimClock got nowhere at t={self.t:.3f}")
            for _ in range(25):
                await self._real_sleep(0)
                if done.done():
                    return
            while self._heap and self._heap[0][2].done():
                heapq.heappop(self._heap)
            if not self._heap:
                raise RuntimeError(f"SimClock stalled at t={self.t:.3f} with task still running")
            wake, _, fut = heapq.heappop(self._heap)
            if wake > max_t:
                raise RuntimeError(f"SimClock exceeded max_t={max_t} at wake={wake:.3f}")
            self.t = max(self.t, wake)
            if not fut.done():
                fut.set_result(None)


class SimTransport(Transport):
    def __init__(self, clock: SimClock, play_duration_fn) -> None:
        self.clock = clock
        self._play_duration_fn = play_duration_fn
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._mics: dict[str, asyncio.Queue[bytes | None]] = {}
        self._current_play_s = 0.0
        self.stops = 0
        self.drains = 0

    async def join(self) -> None:
        pass

    async def leave(self) -> None:
        pass

    async def streams(self):
        while (s := await self._new.get()) is not None:
            yield s

    async def play(self, pcm_: bytes, sample_rate: int) -> None:
        dur = self._play_duration_fn(pcm_)
        if dur > 0:
            self._current_play_s += dur

    async def drain(self) -> None:
        self.drains += 1
        dur, self._current_play_s = self._current_play_s, 0.0
        if dur > 0:
            await self.clock.sleep(dur)

    async def stop(self) -> None:
        self.stops += 1

    async def hold(self, on: bool) -> bool:
        return False

    def add_speaker(self, speaker: Speaker) -> None:
        mic: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._mics[speaker.identity] = mic

        async def frames():
            while (f := await mic.get()) is not None:
                yield f

        self._new.put_nowait(SpeakerStream(speaker, frames()))

    def feed(self, identity: str, data: bytes) -> None:
        self._mics[identity].put_nowait(data)

    def end_speaker(self, identity: str) -> None:
        self._mics[identity].put_nowait(None)

    def close(self) -> None:
        self._new.put_nowait(None)


class SimSynth(StubSynthesizer):
    def __init__(self, reply_durations: dict[str, float]) -> None:
        super().__init__(chunks=1)
        self.reply_durations = reply_durations

    async def synthesize_pcm(self, text: str):
        self.said.append(text)
        dur = self.reply_durations.get(text, 0.9 if text == WAIT_SIGN_TEXT else 4.0)
        ms = max(100, int(dur * 1000))
        yield ms.to_bytes(4, "big") + b"\x00" * 4


# ---------------------------------------------------------------------------- 1. immediate STT & 1a preemption

def test_new_speech_while_thinking_is_transcribed_at_once_and_cancels_slow_query():
    """While turn 1 is still thinking (read-only), turn 2 is transcribed immediately and preempts turn 1."""
    stt_times: list[tuple[str, float]] = []
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class TrackingStt(StubTranscriber):
        async def transcribe(self, data: bytes) -> str:
            text = await super().transcribe(data)
            stt_times.append((text, asyncio.get_running_loop().time()))
            return text

    class SlowBrain(StubBrain):
        async def reply(self, text, history, access):
            self.asked.append((text, history, access))
            if text == "search the web for penguins":
                started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise
            return "Music stopped."

    t = FakeTransport()
    stt = TrackingStt("search the web for penguins", "stop the music")
    brain = SlowBrain()
    core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=brain, guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.wait_for(started.wait(), 2.0)
        t0 = asyncio.get_running_loop().time()
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.wait_for(cancelled.wait(), 1.0)
        await asyncio.sleep(0.15)
        elapsed = asyncio.get_running_loop().time() - t0
        assert elapsed < 0.8  # never waited for the 5 s brain call

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["search the web for penguins", "stop the music"]
    assert cancelled.is_set()
    # The superseded question stays in history as heard, without an answer of its own.
    assert brain.asked[1][1] == [{"role": "user", "content": "search the web for penguins"}]


@pytest.mark.parametrize("phrase", ["stop", "wait", "never mind", "hold on", "cancel"])
def test_preempt_commands_cut_playing_reply_even_under_two_word_threshold(phrase):
    t = FakeTransport(play_seconds=5.0)
    brain = StubBrain("Long explanation playing.")
    core = VoiceCore(transcriber=StubTranscriber("explain space", phrase), synthesizer=StubSynthesizer(2),
                     brain=brain, policy=BargeIn(min_speech_ms=250, ignore_ms=100), barge_words=2,
                     barge_verify_ms=700, barge_pause=False, guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        assert core.playing
        stops = t.stops
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        assert t.stops > stops

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["explain space", phrase]


# ---------------------------------------------------------------------------- 1c backchannels

@pytest.mark.parametrize("backchannel", ["okay", "mm-hm", "thanks", "sounds good", "got it"])
def test_backchannel_over_playing_reply_leaves_reply_alone_and_is_not_answered(backchannel):
    t = FakeTransport(play_seconds=2.0)
    brain = StubBrain("Here is your answer.")
    core = VoiceCore(transcriber=StubTranscriber("explain tides", backchannel), synthesizer=StubSynthesizer(2),
                     brain=brain, policy=BargeIn(min_speech_ms=250, ignore_ms=100), barge_words=2,
                     barge_verify_ms=700, barge_pause=False, guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        assert core.playing
        stops = t.stops
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        assert core.playing and t.stops == stops
        await asyncio.sleep(2.1)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["explain tides"]


def test_yes_over_a_question_is_its_answer():
    t = FakeTransport(play_seconds=0.4)
    brain = StubBrain("Shall I read it to you?")
    core = VoiceCore(transcriber=StubTranscriber("the harbour book", "yes"), synthesizer=StubSynthesizer(2), brain=brain,
                     policy=BargeIn(min_speech_ms=250, ignore_ms=0), guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        assert core.playing
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.6)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["the harbour book", "yes"]


# ---------------------------------------------------------------------------- 1b merging short pieces

def test_short_unfinished_pieces_waiting_behind_acting_turn_merge_into_one():
    act_done = asyncio.Event()

    class ActingBrain(StubBrain):
        def action_in_progress(self, identity: str) -> bool:
            return not act_done.is_set()

        async def reply(self, text, history, access):
            self.asked.append((text, history, access))
            if text == "dim the hallway":
                await act_done.wait()
                return "Hallway dimmed."
            return "Kitchen light is on."

    t = FakeTransport()
    brain = ActingBrain()
    # Keep acting turn running while two pieces arrive; test pending coalescing directly.
    core = VoiceCore(transcriber=StubTranscriber("dim the hallway", "turn on the", "kitchen light."),
                     synthesizer=StubSynthesizer(), brain=brain, guard_s=0, wait_sign_s=0, unfinished_wait_s=0.5)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.05)
        act_done.set()
        await asyncio.sleep(0.7)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["dim the hallway", "turn on the kitchen light."]


# ---------------------------------------------------------------------------- 1d staleness

def test_stale_utterance_is_not_answered_and_enters_history_as_heard(caplog):
    clock = [100.0]

    class FakeBrain(StubBrain):
        pass

    t = FakeTransport()
    brain = FakeBrain("Should not happen.")
    core = VoiceCore(transcriber=StubTranscriber("old question", "fresh question"), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, wait_sign_s=0, stale_turn_s=STALE_TURN_S, clock=lambda: clock[0])

    async def script():
        t.add_speaker(ADULT)
        from onmysayso_voice.transport.core import _Heard, _SpeakerState
        state = _SpeakerState()
        old = _Heard(loud(400), 99.0, 99.5, (), text="old question", read=(99.5, 99.8))
        state.pending.append(old)
        # Advance clock just past STALE_TURN_S (6.0 s).
        clock[0] = 99.5 + STALE_TURN_S + 0.1
        state.closed = True
        with caplog.at_level(logging.INFO, logger="onmysayso_voice.transport"):
            await core._work(t, ADULT, state, set())
        assert brain.asked == []
        assert core._history[ADULT.identity][0].user == "old question"
        assert core._history[ADULT.identity][0].reply is None
        recs = [json.loads(r.getMessage().removeprefix("voice_turn "))
                for r in caplog.records if r.getMessage().startswith("voice_turn ")]
        assert recs[-1]["outcome"] == "stale" and recs[-1]["heard"] is False
        assert recs[-1]["queue_ms"] > QUEUE_WARN_S * 1000
        assert any("queue wait too long" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)

    run(script())


def test_just_under_stale_limit_is_still_answered():
    clock = [100.0]
    t = FakeTransport()
    brain = StubBrain("Right on time.")
    core = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, wait_sign_s=0, stale_turn_s=STALE_TURN_S, clock=lambda: clock[0])

    async def script():
        from onmysayso_voice.transport.core import _Heard, _SpeakerState
        state = _SpeakerState()
        item = _Heard(loud(400), 99.0, 99.5, (), text="still fresh", read=(99.5, 99.8))
        state.pending.append(item)
        clock[0] = 99.5 + STALE_TURN_S - 0.1
        state.closed = True
        await core._work(t, ADULT, state, set())
        assert [a[0] for a in brain.asked] == ["still fresh"]

    run(script())


# ---------------------------------------------------------------------------- 2. house actions not cut or repeated

def test_acting_turn_is_not_cancelled_not_repeated_and_result_reaches_next_turn():
    calls: list[str] = []
    cancelled: list[str] = []
    action_started = asyncio.Event()
    finish_action = asyncio.Event()

    class HouseBrain(StubBrain):
        def __init__(self):
            super().__init__()
            self.acting = False

        def action_in_progress(self, identity: str) -> bool:
            return self.acting

        async def reply(self, text, history, access):
            calls.append(text)
            self.asked.append((text, history, access))
            if text == "turn on the porch light":
                self.acting = True
                action_started.set()
                try:
                    await finish_action.wait()
                    return "The porch light is now on."
                except asyncio.CancelledError:
                    cancelled.append(text)
                    raise
                finally:
                    self.acting = False
            return "It is seven o'clock."

    t = FakeTransport()
    brain = HouseBrain()
    tts = StubSynthesizer()
    core = VoiceCore(transcriber=StubTranscriber("turn on the porch light", "what time is it", "anything else"),
                     synthesizer=tts, brain=brain, guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.wait_for(action_started.wait(), 2.0)
        # Interrupt while the house action is in flight.
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.1)
        finish_action.set()
        await asyncio.sleep(0.15)
        # What came of it is told with the next answer, not before it and not never.
        assert tts.said == ["The porch light is now on. It is seven o'clock."]
        # The turn after that has it in its history, and does not hear it again.
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert cancelled == []
    assert calls.count("turn on the porch light") == 1
    assert any(m.get("content") == "The porch light is now on." for m in brain.asked[-1][1])
    assert tts.said[1:] == ["It is seven o'clock."]


def say(t, who=ADULT, ms=600):
    t.feed(who.identity, quiet(300) + loud(ms) + quiet(900))


class Thinking(StubBrain):
    """Works on the first request until ``go_on``; the others are answered at once."""

    def __init__(self, *, acting=False):
        super().__init__()
        self.go_on, self.given_up, self._acting = asyncio.Event(), [], acting

    def action_in_progress(self, identity):
        return self._acting and not self.go_on.is_set()

    async def reply(self, text, history, access, **kw):
        self.asked.append((text, access.person, kw))
        if len(self.asked) == 1:
            try:
                await self.go_on.wait()
            except asyncio.CancelledError:
                self.given_up.append(text)
                raise
        return f"About {text}"


def talk(*texts, brain=None, **settings):
    """The first is being worked on while the others are said."""
    brain, t, tts = brain or Thinking(), FakeTransport(), StubSynthesizer()
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=tts, brain=brain, guard_s=0, **{"wait_sign_s": 0, **settings})

    async def script():
        t.add_speaker(ADULT)
        say(t)
        await asyncio.sleep(0.1)
        for _ in texts[1:]:
            say(t)
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.1)
        brain.given_up_meanwhile = list(brain.given_up)
        brain.go_on.set()
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    return brain, tts


def test_no_request_is_lost_when_two_are_made_while_the_light_is_still_being_switched():
    brain, tts = talk("dim the hallway", "turn off the kitchen light.", "And play some jazz.", brain=Thinking(acting=True))
    assert [a[0] for a in brain.asked] == ["dim the hallway", "turn off the kitchen light. And play some jazz."]
    assert brain.given_up == [] and tts.said[-1].startswith("About dim the hallway About turn off")


def test_a_change_of_listening_that_was_talked_over_still_counts():
    from onmysayso_voice.transport import WakeGate

    class Switches(Thinking):
        modes = ["wake_word"]  # noqa: RUF012

        def take_listening_mode(self, identity):
            return self.modes.pop() if self.modes else None

    gate = WakeGate()
    talk("only listen for your name", "what time is it", brain=Switches(acting=True), wake_gate=gate)
    assert gate.mode == "wake_word"


def test_never_mind_takes_back_what_was_waiting():
    brain, _ = talk("dim the hallway", "turn off the kitchen light.", "Never mind.", brain=Thinking(acting=True))
    assert [a[0] for a in brain.asked] == ["dim the hallway", "Never mind."]


def test_what_came_of_an_adults_request_is_not_told_to_a_lower_voice():
    core = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=(tts := StubSynthesizer()), brain=StubBrain("Hi."), guard_s=0)
    from onmysayso_voice.speakerid.access import Cap
    core._untold[CHILD.identity] = [("The front door is unlocked.", Cap.WEB_EGRESS | Cap.LOCKS, core._clock() + 60, True, False)]
    t = FakeTransport()

    async def script():
        t.add_speaker(CHILD)
        say(t, CHILD)
        while not tts.said:  # noqa: ASYNC110 - closing the call gives up a turn that has not answered yet; run() bounds the wait
            await asyncio.sleep(0.01)
        # still held for a voice that may hear it (looked at before the call ends, which drops it)
        assert [entry[0] for entry in core._untold[CHILD.identity]] == ["The front door is unlocked."]

    run(drive(core, t, script))
    assert tts.said == ["Hi."]


# ---------------------------------------------------------------------------- whose words end an answer

class Voices:
    """A shared microphone: who speaks is told by the voice, one after the other."""

    accepts_defer = True

    def __init__(self, picked, clear):
        self.picked, self.clear, self.picks = list(picked), list(clear), 0

    async def pick(self, pcm, *, defer=False):
        self.picks += 1
        return self.picked.pop(0)

    async def clearly(self, pcm):
        return self.clear.pop(0)


@pytest.mark.parametrize(("clear", "ends"), [(ADULT.identity, True), (CHILD.identity, False), (None, False)])
def test_in_a_room_only_the_askers_own_voice_ends_an_answer_that_is_worked_on(clear, ends):
    voices = Voices([ADULT.identity, clear or ADULT.identity], [clear])
    brain, t = Thinking(), FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("how far is the moon", "and the sun"), synthesizer=StubSynthesizer(), brain=brain,
                     guard_s=0, wait_sign_s=0, person_picker=voices, open_room=True)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        say(t)
        await asyncio.sleep(0.1)
        say(t)
        await asyncio.sleep(0.15)
        assert brain.given_up == (["how far is the moon"] if ends else [])
        brain.go_on.set()
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["how far is the moon", "and the sun"] and voices.picks == 2  # each a turn of its own


@pytest.mark.parametrize(("said", "ends"), [("It is raining again.", False), ("Librarian, stop.", True), ("Stop.", True)])
def test_in_a_room_without_known_voices_talk_does_not_end_an_answer_but_stop_and_the_wake_phrase_do(said, ends):
    assert bool(talk("how far is the moon", said, open_room=True)[0].given_up_meanwhile) is ends


def test_talk_that_is_not_for_the_assistant_ends_nothing():
    from onmysayso_voice.transport import WakeGate
    gate = WakeGate(mode="wake_word", idle_s=0.01)
    brain, _ = talk("Librarian, how far is the moon", "so I told him to wait outside", wake_gate=gate)
    assert brain.given_up_meanwhile == []


@pytest.mark.parametrize(("score", "mixed", "ends"), [(0.95, False, True), (0.05, False, False), (0.95, True, False)])
def test_another_voice_on_the_account_does_not_end_the_answer_and_each_sound_is_read_once(score, mixed, ends):
    from onmysayso_voice.transport.types import TurnCheck
    left = loud(450)

    class Checker:
        checks = [TurnCheck(0.95, False, left), TurnCheck(score, mixed, left)]  # noqa: RUF012

        async def check(self, who, sound):
            return Checker.checks.pop(0)

    stt = StubTranscriber("how far is the moon", "and the sun")
    brain, t = Thinking(), FakeTransport()
    core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=brain, guard_s=0, wait_sign_s=0, turn_checker=Checker())

    async def script():
        t.add_speaker(ADULT)
        say(t)
        await asyncio.sleep(0.1)
        say(t)
        await asyncio.sleep(0.15)
        assert bool(brain.given_up) is ends
        brain.go_on.set()
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert stt.heard == [left, left]  # only what the check left of each, and no sound twice


# ---------------------------------------------------------------------------- 3. wait sign after ~2 s

@pytest.mark.parametrize(("first", "signs"), [("Librarian, how far is the moon", 1), ("and the sun", 0)])
def test_no_sign_for_a_remark_that_may_not_have_been_meant_for_the_assistant(first, signs):
    from onmysayso_voice.transport import WakeGate
    gate = WakeGate(mode="wake_word")
    if not signs:
        gate.open_window(ADULT.identity, 30)

    class Follows(Thinking):
        accepts_turn_source = True

    _, tts = talk(first, brain=Follows(), wake_gate=gate, wait_sign_s=0.1)
    assert tts.said.count(WAIT_SIGN_TEXT) == signs


def test_wait_sign_fires_once_after_two_seconds_and_not_when_brain_sent_interim():
    clock = SimClock(1000.0)

    class SlowSearchBrain(StubBrain):
        async def reply(self, text, history, access):
            await clock.sleep(5.0)
            return "Found three recipes."

    class InterimBrain(StubBrain):
        accepts_interim = True

        async def reply(self, text, history, access, on_interim=None):
            await clock.sleep(0.5)
            on_interim("Okay, working on that.")
            await clock.sleep(4.5)
            return "Done."

    for brain, expect_wait in ((SlowSearchBrain(), [WAIT_SIGN_TEXT, "Found three recipes."]),
                               (InterimBrain(), ["Okay, working on that.", "Done."])):
        async def go(brain=brain):
            tts = StubSynthesizer()
            t = SimTransport(clock, lambda _b: 0.4)
            core = VoiceCore(transcriber=StubTranscriber("search recipes"), synthesizer=tts, brain=brain,
                             guard_s=0, wait_sign_s=2.0, clock=clock.now, sleep=clock.sleep)
            loop = asyncio.get_running_loop()
            with mock.patch.object(asyncio, "sleep", side_effect=clock.sleep), mock.patch.object(loop, "time", side_effect=clock.now):
                t.add_speaker(ADULT)
                task = asyncio.create_task(core.run(t))
                t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
                await clock.sleep(8.0)
                t.end_speaker(ADULT.identity)
                t.close()
                await task
            return tts.said

        async def run_one(brain=brain):
            fut = asyncio.create_task(go(brain))
            await clock.pump_until(fut)
            return await fut

        assert asyncio.run(run_one()) == expect_wait


# ---------------------------------------------------------------------------- 4. speakers never cross-merge or cancel

def test_different_speakers_keep_separate_turns_and_do_not_cancel_each_other():
    adult_started = asyncio.Event()
    adult_cancelled = asyncio.Event()
    adult_release = asyncio.Event()

    class SeparateBrain(StubBrain):
        async def reply(self, text, history, access):
            self.asked.append((access.person, text, history))
            if access.person == ADULT.identity:
                adult_started.set()
                try:
                    await adult_release.wait()
                except asyncio.CancelledError:
                    adult_cancelled.set()
                    raise
                return "Adult answer."
            return "Child answer."

    t = FakeTransport()
    brain = SeparateBrain()
    core = VoiceCore(transcriber=StubTranscriber("adult question", "child question"),
                     synthesizer=StubSynthesizer(), brain=brain, guard_s=0, wait_sign_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        t.feed(ADULT.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.wait_for(adult_started.wait(), 2.0)
        t.feed(CHILD.identity, quiet(300) + loud(600) + quiet(900))
        await asyncio.sleep(0.15)
        adult_release.set()
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert not adult_cancelled.is_set()
    assert sorted((p, txt) for p, txt, _ in brain.asked) == [
        (ADULT.identity, "adult question"),
        (CHILD.identity, "child question"),
    ]


# ---------------------------------------------------------------------------- 7. queue_ms limit boundary

@pytest.mark.parametrize(("wait_s", "expect_warn"), [(QUEUE_WARN_S - 0.05, False), (QUEUE_WARN_S + 0.05, True)])
def test_voice_turn_logs_queue_ms_and_warns_only_above_limit(caplog, wait_s, expect_warn):
    clock = [500.0]
    core = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=StubSynthesizer(), brain=StubBrain("hi"),
                     guard_s=0, wait_sign_s=0, clock=lambda: clock[0])

    async def go():
        endpoint = 500.0
        clock[0] = endpoint + wait_s
        with caplog.at_level(logging.INFO, logger="onmysayso_voice.transport"):
            await core._turn(FakeTransport(), ADULT, loud(400), speech_end=499.1, endpoint=endpoint,
                             text="hello", read=(clock[0], clock[0] + 0.1))

    run(go())
    recs = [json.loads(r.getMessage().removeprefix("voice_turn "))
            for r in caplog.records if r.getMessage().startswith("voice_turn ")]
    assert recs[-1]["queue_ms"] == pytest.approx(wait_s * 1000, abs=1.0)
    warned = any("queue wait too long" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
    assert warned is expect_warn


# ---------------------------------------------------------------------------- 6. 6-minute replay (1 person and 2 people)

def _build_replay_schedule(two_people: bool) -> list[dict]:
    rnd = random.Random(20261230)
    speakers = [ADULT.identity, CHILD.identity] if two_people else [ADULT.identity]
    last_end: dict[str, float] = {s: -2.0 for s in speakers}
    items = []
    t = 0.0
    for i in range(30):
        who = speakers[i % len(speakers)]
        dur_ms = rnd.randint(1000, 4800)
        # Keep each speaker's utterances separated by > 1.2 s so one person never talks over their own previous sentence,
        # while still freely overlapping assistant thinking (1.5-10 s) and reply playback (3-10 s).
        if i in (1, 16):
            text, core_s, reply_s, dur_ms = "stop the music", 1.5, 3.0, 1200
            gap = 1.6  # arrives right while the previous long turn is thinking or speaking
        elif i == 4:
            text, core_s, reply_s, dur_ms = "okay", 1.5, 3.0, 1000
            gap = 2.0
        elif i == 9:
            text, core_s, reply_s, dur_ms = "mm-hm", 1.5, 3.0, 1000
            gap = 2.0
        elif i == 13:
            text, core_s, reply_s, dur_ms = "thanks", 1.5, 3.0, 1000
            gap = 2.0
        elif i == 23:
            text, core_s, reply_s, dur_ms = "never mind", 1.5, 3.0, 1200
            gap = 1.8
        else:
            core_s = round(rnd.uniform(1.5, 10.0), 2)
            reply_s = round(rnd.uniform(3.0, 10.0), 2)
            text = f"question number {i} please answer"
            gap = rnd.uniform(1.5, 14.0) if i % 3 else rnd.uniform(12.0, 22.0)
        start = max(t + gap if i else 0.0, last_end[who] + 1.3)
        t = start
        last_end[who] = start + dur_ms / 1000.0
        items.append({"idx": i, "who": who, "start": round(start, 2), "dur_ms": dur_ms,
                      "text": text, "core_s": core_s, "reply_s": reply_s})
    return items


@pytest.mark.parametrize("two_people", [False, True])
def test_six_minute_replay_never_runs_behind(two_people):
    async def run_scenario() -> dict:
        clock = SimClock(1000.0)
        sched = _build_replay_schedule(two_people)
        specs = {it["text"]: (it["core_s"], it["reply_s"]) for it in sched}
        reply_durs = {f"Reply to {it['text']}": it["reply_s"] for it in sched}
        # Encode each utterance's index as a unique amplitude marker so overlapped/barge-in snippets decode cleanly.
        marker_map: dict[int, str] = {}
        for it in sched:
            marker_amp = 3000 + it["idx"] * 250
            marker_map[marker_amp] = it["text"]
            it["amp"] = marker_amp

        class TaggedStt:
            async def transcribe(self, data: bytes) -> str:
                samples = array.array("h")
                samples.frombytes(data)
                peak = max((abs(x) for x in samples), default=0)
                best = min(marker_map, key=lambda amp: abs(peak - amp))
                await clock.sleep(0.3)
                return marker_map[best]

        stt = TaggedStt()
        synth = SimSynth(reply_durs)
        transport = SimTransport(clock, lambda b: int.from_bytes(b[:4], "big") / 1000.0 if len(b) >= 4 else 0.0)
        asked: list[dict] = []

        class ReplayBrain:
            async def reply(self, text, history, access):
                core_s, reply_s = specs.get(text, (2.5, 4.0))
                rec = {"who": access.person, "text": text, "started": clock.now(), "core_s": core_s, "finished": None}
                asked.append(rec)
                await clock.sleep(core_s)
                rec["finished"] = clock.now()
                return f"Reply to {text}"

        records: list[dict] = []

        class Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.getMessage()
                if msg.startswith("voice_turn "):
                    records.append(json.loads(msg.removeprefix("voice_turn ")))

        tlog = logging.getLogger("onmysayso_voice.transport")
        old_level = tlog.level
        tlog.setLevel(logging.INFO)
        handler = Handler()
        tlog.addHandler(handler)
        loop = asyncio.get_running_loop()

        try:
            with (
                mock.patch.object(asyncio, "sleep", side_effect=clock.sleep),
                mock.patch.object(loop, "time", side_effect=clock.now),
            ):
                core = VoiceCore(
                    transcriber=stt, synthesizer=synth, brain=ReplayBrain(),
                    policy=BargeIn(min_speech_ms=250, ignore_ms=200),
                    barge_words=2, barge_verify_ms=700, barge_pause=False,
                    guard_s=0.3, game_timeout_s=0.0,
                    clock=clock.now, sleep=clock.sleep,
                )
                transport.add_speaker(ADULT)
                if two_people:
                    transport.add_speaker(CHILD)

                async def feed_utterance(it: dict) -> None:
                    # Feed audio incrementally in 100 ms steps on the simulated clock so overlaps happen authentically.
                    await clock.sleep(it["start"] - (clock.now() - 1000.0))
                    transport.feed(it["who"], quiet(300))
                    left = it["dur_ms"]
                    amp = it["amp"]
                    while left > 0:
                        step = min(100, left)
                        transport.feed(it["who"], pcm(step, amp, seed=20261230 + it["idx"]))
                        left -= step
                        await clock.sleep(step / 1000.0)
                    it["speech_end"] = clock.now()
                    transport.feed(it["who"], quiet(500))
                    await clock.sleep(0.5)
                    transport.feed(it["who"], quiet(400))
                    it["vad_end"] = clock.now()

                async def scenario() -> None:
                    run_task = asyncio.create_task(core.run(transport))
                    await asyncio.gather(*(feed_utterance(it) for it in sched))
                    await clock.sleep(25.0)
                    transport.end_speaker(ADULT.identity)
                    if two_people:
                        transport.end_speaker(CHILD.identity)
                    transport.close()
                    await run_task

                task = asyncio.create_task(scenario())
                await clock.pump_until(task)
                await task
        finally:
            tlog.removeHandler(handler)
            tlog.setLevel(old_level)

        answered = [r for r in records if r["outcome"] in ("heard", "cut") and "brain_start" in r["timestamps_ms"]]
        for r in answered:
            ts = r["timestamps_ms"]
            age_s = (ts["brain_start"] - ts["vad_end"]) / 1000.0
            assert age_s <= STALE_TURN_S, f"answered stale turn age={age_s:.2f}s"
            if "tts_first_audio" in ts and "brain_end" in ts:
                core_s = (ts["brain_end"] - ts["brain_start"]) / 1000.0
                wait_s = (ts["tts_first_audio"] - ts["vad_end"]) / 1000.0
                assert wait_s <= core_s + 1.5, f"wait={wait_s:.2f}s > core+1.5 ({core_s + 1.5:.2f}s)"
        stops = [a for a in asked if a["text"] == "stop the music" and a["finished"] is not None]
        assert stops, "expected stop the music to be carried out"
        for s in stops:
            match = min((it for it in sched if it["text"] == "stop the music"),
                        key=lambda it: abs((1000.0 + it["start"]) - s["started"]))
            if "vad_end" in match:
                stop_wait_s = s["finished"] - match["vad_end"]
                assert stop_wait_s <= s["core_s"] + 1.0, f"stop wait={stop_wait_s:.2f}s > core+1.0"
        return {"answered": len(answered), "stops": len(stops)}

    result = asyncio.run(run_scenario())
    assert result["answered"] >= 5
