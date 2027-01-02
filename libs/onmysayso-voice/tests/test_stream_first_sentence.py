"""``stream_first_sentence``: the first sentence of a reply is spoken while the brain is still writing the rest, and
everything the word budget and the game-ruling exemption say still holds. Default off."""

import array
import asyncio
import random

import pytest

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber, run_simulated
from onmysayso_voice.transport.policy import BargeIn
from onmysayso_voice.transport.reply_budget import OFFER, absolute_for, budget, early_prefix, early_sentence, words

ADULT = Speaker("acct-adult", Tier.ADULT)


def sentence(n: int, tag: str) -> str:
    return " ".join([f"{tag}{i}" for i in range(n - 1)] + [f"end{tag}."])


def deltas(text: str, size: int = 7) -> list[str]:
    """The reply as a model streams it: arbitrary slices, not words."""
    return [text[i:i + size] for i in range(0, len(text), size)]


# ---------------------------------------------------------------------------------------------- the pure rule

def test_no_sentence_until_its_whitespace_has_arrived():
    assert early_sentence("One two three.", 40) is None  # "3." could still become "3.5"
    assert early_sentence("One two three. ", 40) == "One two three."
    assert early_sentence("It costs 3.", 40) is None and early_sentence("It costs 3.5 euros today. Next", 40) == "It costs 3.5 euros today."


def test_an_abbreviation_or_an_interjection_is_not_a_sentence():
    assert early_sentence("Okay. Sure thing, here it is. More", 40) == "Okay. Sure thing, here it is."
    assert early_sentence("Dr. Smith will see you now. More", 40) == "Dr. Smith will see you now."


def test_a_title_is_not_a_sentence_end_however_many_words_come_before_it():
    assert early_sentence("I met Dr. Smith yesterday. Next one", 40) == "I met Dr. Smith yesterday."
    assert early_sentence("Please ask Mrs. Jones about it. Then go", 40) == "Please ask Mrs. Jones about it."


def test_a_first_sentence_over_the_target_is_never_streamed():
    assert early_sentence(sentence(30, "a") + " tail", 20) is None
    assert early_sentence(sentence(30, "a") + " tail", None) == sentence(30, "a")


def test_a_streamed_first_sentence_is_always_the_start_of_what_the_budget_keeps():
    rnd = random.Random(20261221)
    checked = 0
    for _ in range(3000):
        text = " ".join(sentence(rnd.randint(1, 30), chr(97 + i)) for i in range(rnd.randint(1, 8)))
        if rnd.random() < 0.3:
            text = text.replace(". ", rnd.choice([", ", "! ", "? ", ".\" "]), rnd.randint(0, 2))
        if rnd.random() < 0.3:
            text = text.replace(" ", rnd.choice(["  ", "\n", " \n"]), rnd.randint(1, 5))
        target = rnd.randint(5, 60)
        absolute = absolute_for(target, rnd.choice([None, target + rnd.randint(0, 20)]))
        sofar = ""
        for piece in deltas(text, rnd.randint(1, 12)):
            sofar += piece
            if (first := early_sentence(sofar, target)) is not None:
                kept = budget(text, target, absolute).say
                assert kept.startswith(first), (first, kept)
                checked += 1
                break
    assert checked > 500  # the property was exercised, not vacuous


# ---------------------------------------------------------------------------------------------- in a call

def pcm(ms: int, amp: int) -> bytes:
    rnd = random.Random(20261221)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


async def say(t: FakeTransport, who: Speaker, wait: float = 0.15) -> None:
    t.feed(who.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
    await asyncio.sleep(wait)


class StreamBrain:
    """Streams ``deltas`` through ``on_delta`` like the core's reply.text frames. ``hold`` waits before delta ``hold_at``."""

    accepts_voice_context = True
    accepts_stream = True

    def __init__(self, text: str, tts: StubSynthesizer, *, verbatim: bool = False, hold_at: int | None = None,
                 fail_at: int | None = None, final: str | None = None, size: int = 7) -> None:
        self.text, self.tts, self.verbatim, self.hold_at, self.fail_at = text, tts, verbatim, hold_at, fail_at
        self.final, self.size = final, size
        self.hold = asyncio.Event()
        self.said_while_held: list[str] | None = None
        self.calls = 0
        self.got_on_delta = False

    async def reply(self, text, history, access, *, listening_mode=None, reply_max_words=None, on_delta=None):
        self.calls += 1
        self.got_on_delta = on_delta is not None
        for i, piece in enumerate(deltas(self.text, self.size)):
            if i == self.hold_at:
                await asyncio.sleep(0.05)  # lets the early sentence reach the synthesizer
                self.said_while_held = list(self.tts.said)
                await self.hold.wait()
            if i == self.fail_at:
                raise RuntimeError("model failed")
            if on_delta is not None:
                on_delta(piece)
            await asyncio.sleep(0)
        return self.final if self.final is not None else self.text

    def take_verbatim(self, identity):
        return self.verbatim


class Audible(StubSynthesizer):
    """Every piece lasts ``seconds``: while it plays, what follows joins the same playback."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self._seconds = seconds

    async def synthesize_pcm(self, text):
        self.said.append(text)
        yield bytes(2 * int(self._seconds * self.sample_rate))


def build(texts, brain_factory, *, stream=True, target=40, absolute=None, policy=None, who=ADULT, audio_s=1.5):
    t, tts = FakeTransport(), Audible(audio_s)
    brain = brain_factory(tts)
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=tts, brain=brain, guard_s=0, game_timeout_s=0,
                     reply_target_words=target, reply_absolute_words=absolute, stream_first_sentence=stream,
                     policy=policy)
    t.add_speaker(who)
    return t, tts, core, brain


async def drive(core, t, script):
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


def run(core, t, script):
    run_simulated(asyncio.wait_for(drive(core, t, script), 20))


LONG = " ".join(sentence(18, c) for c in "abcd")  # 72 words: over the cap at the default target


def test_the_first_sentence_is_spoken_before_the_brain_has_finished():
    t, tts, core, brain = build(["tell me"], lambda tts: StreamBrain(LONG, tts, hold_at=15))

    async def script():
        await say(t, ADULT, 0.2)
        brain.hold.set()
        await asyncio.sleep(0.2)

    run(core, t, script)
    assert brain.said_while_held == [sentence(18, "a")]
    assert brain.got_on_delta


def test_what_is_spoken_in_pieces_equals_what_the_budget_keeps_when_not_streaming():
    t, tts, core, _ = build(["tell me"], lambda tts: StreamBrain(LONG, tts))
    t2, tts2, core2, _ = build(["tell me"], lambda tts: StreamBrain(LONG, tts), stream=False)

    async def script(tr):
        await say(tr, ADULT, 0.2)

    run(core, t, lambda: script(t))
    run(core2, t2, lambda: script(t2))
    assert len(tts.said) == 2 and len(tts2.said) == 1
    assert " ".join(tts.said) == tts2.said[0] == " ".join(sentence(18, c) for c in "ab") + " " + OFFER


def test_the_rest_of_a_cut_reply_is_still_held_for_go_on():
    t, tts, core, brain = build(["tell me", "go on"], lambda tts: StreamBrain(LONG, tts))

    async def script():
        await say(t, ADULT, 0.2)
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert brain.calls == 1  # "go on" never reached the brain
    assert " ".join(tts.said[:2]).endswith(OFFER) and tts.said[-1] == " ".join(sentence(18, c) for c in "cd")


def test_a_game_ruling_is_spoken_whole_while_streaming():
    t, tts, core, _ = build(["is that a fault"], lambda tts: StreamBrain(LONG, tts, verbatim=True))

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert " ".join(tts.said) == LONG and OFFER not in " ".join(tts.said)


def test_a_first_sentence_over_the_target_waits_for_the_whole_reply():
    t, tts, core, _ = build(["tell me"], lambda tts: StreamBrain(sentence(30, "a") + " " + sentence(5, "b"), tts, hold_at=None),
                            target=20)

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert len(tts.said) == 1 and OFFER in tts.said[0]  # budget decided on the whole reply; nothing spoke early


def test_a_short_reply_with_one_sentence_is_one_utterance():
    t, tts, core, _ = build(["hi"], lambda tts: StreamBrain("It is three o'clock.", tts))

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert tts.said == ["It is three o'clock."]


def test_off_by_default_nothing_is_streamed():
    t, tts = FakeTransport(), StubSynthesizer()
    brain = StreamBrain(LONG, tts)
    core = VoiceCore(transcriber=StubTranscriber("tell me"), synthesizer=tts, brain=brain, guard_s=0, game_timeout_s=0,
                     reply_target_words=40)
    t.add_speaker(ADULT)

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert not brain.got_on_delta and len(tts.said) == 1


def test_a_brain_without_streaming_is_called_as_before():
    class Plain:
        accepts_voice_context = True

        async def reply(self, text, history, access, *, listening_mode=None, reply_max_words=None):
            return "Short and plain reply here."

    t, tts = FakeTransport(), StubSynthesizer()
    core = VoiceCore(transcriber=StubTranscriber("hi"), synthesizer=tts, brain=Plain(), guard_s=0, game_timeout_s=0,
                     reply_target_words=40, stream_first_sentence=True)
    t.add_speaker(ADULT)

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert tts.said == ["Short and plain reply here."]


def test_an_error_text_that_replaces_the_stream_is_spoken_after_the_first_sentence():
    err = "Sorry, I could not reach the core."
    t, tts, core, _ = build(["tell me"], lambda tts: StreamBrain(LONG, tts, final=err))

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    assert tts.said == [sentence(18, "a"), err]


def test_a_brain_failure_after_the_first_sentence_does_not_end_the_call():
    t, tts, core, _ = build(["tell me", "again"], lambda tts: StreamBrain(LONG, tts, fail_at=15))

    async def script():
        await say(t, ADULT, 0.2)
        await say(t, ADULT, 0.2)  # the speaker is still served: a second turn is attempted

    run(core, t, script)
    assert tts.said[0] == sentence(18, "a")
    assert not core.playing


def test_a_barge_in_while_the_brain_is_still_writing_drops_the_rest():
    policy = BargeIn(min_speech_ms=100, ignore_ms=0)
    t, tts, core, brain = build(["tell me"], lambda tts: StreamBrain(LONG, tts, hold_at=15), policy=policy, audio_s=5)

    async def script():
        await say(t, ADULT, 0.2)
        assert core.playing  # the first sentence holds the floor while the model writes
        await say(t, ADULT, 0.3)  # talks over it
        brain.hold.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said[0] == sentence(18, "a")
    assert tts.said == [sentence(18, "a")]  # the cut reply's rest was never spoken
    assert not core.playing


def test_a_failure_after_the_brain_has_answered_does_not_leave_the_floor_held():
    class Flaky(StreamBrain):
        def take_verbatim(self, identity):
            if self.calls == 1:
                raise RuntimeError("step after the brain failed")
            return False

    t, tts, core, _ = build(["tell me", "again"], lambda tts: Flaky(LONG, tts))

    async def script():
        await say(t, ADULT, 0.2)
        assert not core._floor.locked()  # the playback of the early sentence was ended, not leaked
        await say(t, ADULT, 0.3)  # a later turn can speak

    run(core, t, script)
    assert tts.said[0] == sentence(18, "a") and len(tts.said) >= 3 and not core.playing


def test_a_call_that_ends_while_the_brain_writes_releases_the_floor():
    t, tts, core, brain = build(["tell me"], lambda tts: StreamBrain(LONG, tts, hold_at=15), audio_s=5)
    seen = {}

    async def go():
        task = asyncio.create_task(core.run(t))
        await say(t, ADULT, 0.2)
        assert core._floor.locked()  # the early sentence holds it while the brain writes
        task.cancel()  # the call is torn down with the brain still holding the rest
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.1)
        seen["locked"], seen["playing"] = core._floor.locked(), core.playing
        seen["leftover"] = [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]

    run_simulated(asyncio.wait_for(go(), 20))
    assert seen["locked"] is False and seen["playing"] is False and seen["leftover"] == []


@pytest.mark.parametrize("target", [8, 18, 40])
def test_the_streamed_words_never_exceed_the_cap(target):
    t, tts, core, _ = build(["tell me"], lambda tts: StreamBrain(LONG, tts), target=target)

    async def script():
        await say(t, ADULT, 0.2)

    run(core, t, script)
    spoken = " ".join(tts.said).removesuffix(OFFER).strip()
    assert words(spoken) <= absolute_for(target)


# ---------------------------------------------------------------------------------------------- a slow tool in the middle

class ToolBrain:
    """Writes ``before``, runs a tool until ``tool`` is set, then writes ``after`` (as the core streams it)."""

    accepts_voice_context = True
    accepts_stream = True

    def __init__(self, before: str, after: str) -> None:
        self.before, self.after = before, after
        self.tool = asyncio.Event()

    async def reply(self, text, history, access, *, listening_mode=None, reply_max_words=None, on_delta=None):
        on_delta(self.before)
        await self.tool.wait()
        on_delta(self.after)
        return (self.before + self.after).strip()


BEFORE = "Turning on the office lights. "
AFTER = "All done, they are off again."


def tool_call(before=BEFORE, after=AFTER, **kw):
    return build(["turn on the office lights, then wait five seconds, then turn them off again"],
                 lambda tts: ToolBrain(before, after), **{"audio_s": 0.1, **kw})


def test_what_is_written_before_a_tool_is_spoken_while_the_tool_runs_and_the_result_after():
    t, tts, core, brain = tool_call()

    async def script():
        await say(t, ADULT, 0.3)
        assert tts.said == [BEFORE.strip()] and not core.playing  # heard, with the tool still running
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [BEFORE.strip(), AFTER]


def test_a_timer_due_while_a_tool_runs_is_announced_in_the_gap_not_after_the_tool():
    t, tts, core, brain = tool_call()

    async def script():
        await say(t, ADULT, 0.3)
        core._on_notify(ADULT.identity, "timer", "Your pasta timer is done.", "pasta", 120)
        await asyncio.sleep(0.2)
        assert tts.said == [BEFORE.strip(), "Your pasta timer is done."]  # the tool has not finished
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [BEFORE.strip(), "Your pasta timer is done.", AFTER]


def test_every_sentence_written_before_the_tool_is_spoken_before_it_ends():
    t, tts, core, brain = tool_call(before="Sure, I can do that. Turning on the office lights. ")

    async def script():
        await say(t, ADULT, 0.4)
        assert tts.said == ["Sure, I can do that.", "Turning on the office lights."]
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said[2:] == [AFTER]


def test_a_barge_in_before_the_tool_ends_drops_its_result():
    t, tts, core, brain = tool_call(audio_s=5, policy=BargeIn(min_speech_ms=100, ignore_ms=0))

    async def script():
        await say(t, ADULT, 0.2)
        await say(t, ADULT, 0.3)
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [BEFORE.strip()] and not core._floor.locked()


@pytest.mark.parametrize("heard,said", [("wait a second", [BEFORE.strip(), BEFORE.strip(), AFTER]), ("um", [BEFORE.strip(), AFTER])])
def test_words_said_over_the_first_sentence_drop_the_rest_even_when_their_check_ends_in_the_gap(heard, said):
    """The word check takes a moment, and the sentence it was about can end meanwhile: the interruption still counts for the
    rest of that reply, and is answered itself. What is not words leaves the reply whole."""
    class Slow(StubTranscriber):
        async def transcribe(self, pcm_):
            text = await super().transcribe(pcm_)
            await asyncio.sleep(0.4 if text == heard else 0)
            return text

    t, tts, core, brain = tool_call(audio_s=0.3, policy=BargeIn(min_speech_ms=100, ignore_ms=0))
    core._stt, core._barge_words = Slow("turn on the lights", heard), 2

    async def script():
        await say(t, ADULT, 0.15)
        assert core.playing
        await say(t, ADULT, 0.3)
        assert not core.playing  # in the gap: the first sentence is over, the check still runs
        await asyncio.sleep(0.2)
        brain.tool.set()
        await asyncio.sleep(0.2)

    run(core, t, script)
    assert tts.said == said


@pytest.mark.parametrize("in_the_gap", [False, True])
def test_a_stop_key_ends_a_reply_that_is_still_being_written(in_the_gap):
    t, tts, core, brain = tool_call(audio_s=0.1 if in_the_gap else 5)

    async def script():
        await say(t, ADULT, 0.3)
        assert core.playing is not in_the_gap
        await core.interrupt()
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [BEFORE.strip()] and not core._floor.locked()


def test_words_still_being_checked_are_a_turn_when_they_end_as_the_rest_of_the_reply_begins():
    class Slow(StubTranscriber):
        async def transcribe(self, pcm_):
            text = await super().transcribe(pcm_)
            await asyncio.sleep(1.0 if text == "wait a second" else 0)
            return text

    t, tts, core, brain = tool_call(audio_s=0.6, policy=BargeIn(min_speech_ms=100, ignore_ms=400))
    core._stt, core._barge_words, core._barge_verify_ms = Slow("turn on the lights", "wait a second", "wait a second"), 2, 100

    async def script():
        await say(t, ADULT, 0.45)
        assert core.playing
        t.feed(ADULT.identity, pcm(200, 20))
        await asyncio.sleep(0.02)
        t.feed(ADULT.identity, pcm(400, 8000))  # over the first sentence: its check starts
        await asyncio.sleep(0.4)
        assert not core.playing
        t._play_seconds = 1.0
        brain.tool.set()
        await asyncio.sleep(0.05)
        assert core.playing  # the rest has just begun
        t.feed(ADULT.identity, pcm(900, 20))
        await asyncio.sleep(3.0)

    run(core, t, script)
    assert tts.said == [BEFORE.strip(), AFTER, BEFORE.strip(), AFTER]  # the second pair answers "wait a second"


def test_a_call_torn_down_in_the_gap_leaves_nothing_running():
    t, tts, core, brain = tool_call()

    async def go():
        task = asyncio.create_task(core.run(t))
        await say(t, ADULT, 0.3)
        assert not core._floor.locked()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.05)
        return [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]

    assert run_simulated(asyncio.wait_for(go(), 20)) == []


@pytest.mark.parametrize("text", ["Dinner is at 7 p.m. tonight. ", 'He met "Dr. Smith" yesterday. ', "Use a warm light (e.g. the lamp). "])
def test_an_abbreviation_the_budget_knows_is_never_an_early_end(text):
    assert early_sentence(text, 40) == text.strip() and early_prefix(text, 40, 0) == text.strip()


@pytest.mark.parametrize("text", ["1. Boil the water first.\n2. Add the pasta next.\n",
                                  "[Read Episode 1. The Start](https://example.com/1) is up. Enjoy. "])
def test_a_list_or_an_open_link_waits_for_the_whole_reply(text):
    for cut in range(len(text)):
        head = early_sentence(text[:cut], 40) or early_prefix(text[:cut], 40, 0)
        assert head is None or head.endswith("is up."), head


def test_a_reply_cut_near_an_abbreviation_is_not_said_twice():
    text = "one " * 38 + "two, p.m. " + "three " * 15 + "end."
    first = early_sentence(text + " ", 40)
    assert first is None or budget(text, 40, 48).say.startswith(first)


def test_every_early_prefix_is_the_start_of_what_the_budget_keeps():
    rnd = random.Random(20261222)
    checked = 0
    for _ in range(3000):
        text = " ".join(sentence(rnd.randint(1, 20), chr(97 + i)) for i in range(rnd.randint(1, 8)))
        target = rnd.randint(5, 60)
        absolute = absolute_for(target, rnd.choice([None, target + rnd.randint(0, 20)]))
        cut = rnd.randint(1, len(text))
        if (head := early_prefix(text[:cut], target, 0)) is not None:
            assert budget(text, target, absolute).say.startswith(head)
            assert early_prefix(text[:cut], target, len(head)) is None
            checked += 1
    assert checked > 500


# ---------------------------------------------------------------------------------------------- the line said while a tool runs

WAIT = "Just a moment. "


class WaitBrain:
    """The core says ``line`` (no part of the reply) when ``due`` is set, then the reply once ``tool`` is set."""

    accepts_voice_context = True
    accepts_stream = True
    accepts_interim = True

    def __init__(self, after: str, line: str = WAIT) -> None:
        self.after, self.line = after, line
        self.due, self.tool = asyncio.Event(), asyncio.Event()
        self.due.set()

    async def reply(self, text, history, access, *, listening_mode=None, reply_max_words=None, on_delta=None, on_interim=None):
        await self.due.wait()
        if on_interim is not None:
            on_interim(self.line)
        await self.tool.wait()
        if on_delta is not None:
            for piece in deltas(self.after):
                on_delta(piece)
                await asyncio.sleep(0)
        return self.after


def waiting(after=AFTER, **kw):
    return build(["turn them on and off again"], lambda tts: WaitBrain(after), **{"audio_s": 0.1, **kw})


def test_an_interim_line_is_spoken_at_once_and_costs_the_reply_none_of_its_words():
    t, tts, core, brain = waiting(after=LONG)
    t2, tts2, core2, brain2 = waiting(after=LONG, stream=False)

    async def script():
        await say(t, ADULT, 0.3)
        assert tts.said == [WAIT.strip()] and not core.playing and not core._floor.locked()
        brain.tool.set()
        await asyncio.sleep(0.6)

    async def whole():
        brain2.tool.set()
        await say(t2, ADULT, 0.3)

    run(core, t, script)
    run(core2, t2, whole)
    assert len(tts2.said) == 1  # the reply came with the line, so the line was out of date
    assert tts.said[0] == WAIT.strip() and " ".join(tts.said[1:]) == tts2.said[0]


def test_a_short_reply_after_an_interim_line_is_spoken_once_and_a_silent_one_ends_cleanly():
    for after in (AFTER, "Done.", ""):
        t, tts, core, brain = waiting(after=after)

        async def script(t=t, brain=brain):
            await say(t, ADULT, 0.3)
            brain.tool.set()
            await asyncio.sleep(0.3)

        run(core, t, script)
        assert tts.said == [WAIT.strip(), *([after] if after else [])] and not core._floor.locked()


def test_a_timer_is_announced_between_an_interim_line_and_the_result():
    t, tts, core, brain = waiting()

    async def script():
        await say(t, ADULT, 0.3)
        core._on_notify(ADULT.identity, "timer", "Your pasta timer is done.", "pasta", 120)
        await asyncio.sleep(0.2)
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [WAIT.strip(), "Your pasta timer is done.", AFTER]


def test_an_interim_line_that_waited_for_the_floor_until_the_reply_came_is_dropped():
    t, tts, core, brain = waiting()

    async def script():
        async with core._floor:  # an announcement, or another speaker's reply
            await say(t, ADULT, 0.2)
            brain.tool.set()
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [AFTER]


def test_a_barge_in_cuts_an_interim_line_and_it_is_not_said_later():
    t, tts, core, brain = waiting(audio_s=5, policy=BargeIn(min_speech_ms=100, ignore_ms=0))

    async def script():
        await say(t, ADULT, 0.2)
        assert core.playing
        await say(t, ADULT, 0.3)
        assert not core.playing
        brain.tool.set()
        await asyncio.sleep(0.2)

    run(core, t, script)
    assert tts.said == [WAIT.strip()] and not core._floor.locked()


@pytest.mark.parametrize("finished", [False, True])
def test_no_interim_line_over_someone_who_has_gone_on_talking(finished):
    t, tts, core, brain = waiting()
    brain.due.clear()
    read = core._stt.transcribe

    async def slowly(sound):  # what they said is not known yet when the line comes; noise, once known, does not hold it back
        text = await read(sound)
        await asyncio.sleep(0 if text else 0.35)
        return text

    core._stt.transcribe = slowly

    async def script():
        await say(t, ADULT, 0.2)
        t.feed(ADULT.identity, pcm(600, 8000) + (pcm(900, 20) if finished else b""))  # still talking, or just finished
        await asyncio.sleep(0.1)
        brain.due.set()
        await asyncio.sleep(0.2)
        assert tts.said == []
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said[0] == AFTER


def test_with_early_speech_off_the_interim_line_is_still_spoken_and_then_the_reply():
    """The core counts on the line being heard: it leaves its own filler out and tells the model the line was said."""
    t, tts, core, brain = waiting(stream=False)

    async def script():
        await say(t, ADULT, 0.3)
        assert tts.said == [WAIT.strip()] and not core._floor.locked()  # at once, not with the tool's result
        brain.tool.set()
        await asyncio.sleep(0.3)

    run(core, t, script)
    assert tts.said == [WAIT.strip(), AFTER]
