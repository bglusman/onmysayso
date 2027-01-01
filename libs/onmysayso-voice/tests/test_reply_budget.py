"""The spoken-reply limit (words, a ceiling never a goal), the "go on" continuation, and what a call does with the
core's announcements (a due timer is spoken into the call)."""

import array
import asyncio
import random

import pytest

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, VoiceCore, WakeGate
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber, run_simulated
from onmysayso_voice.transport.reply_budget import (
    OFFER, absolute_for, budget, is_continue, wants_detail, words,
)

ADULT, GUEST = Speaker("acct-adult", Tier.ADULT), Speaker("acct-guest", Tier.RESTRICTED)


def sentence(n: int, tag: str) -> str:
    """One sentence of exactly ``n`` words."""
    return " ".join([f"{tag}{i}" for i in range(n - 1)] + [f"end{tag}."])


# ---------------------------------------------------------------------------------------------- the pure rule

def test_a_short_reply_is_unchanged_and_never_padded():
    text = "It is ten past three."
    out = budget(text, 40)
    assert out.say == text and out.rest == "" and not out.cut
    assert OFFER not in out.say


def test_a_reply_within_the_absolute_max_is_spoken_whole():
    text = sentence(30, "a") + " " + sentence(15, "b")  # 45 words: over the target 40, under the cap 48
    out = budget(text, 40)
    assert out.say == text and not out.cut


def test_a_long_reply_is_cut_at_a_sentence_boundary_under_the_target_with_an_offer():
    text = " ".join(sentence(18, c) for c in "abcd")  # 72 words
    out = budget(text, 40)
    assert out.say == " ".join(sentence(18, c) for c in "ab") + " " + OFFER
    assert words(out.say.removesuffix(OFFER)) <= 40
    assert out.rest == " ".join(sentence(18, c) for c in "cd")


def test_the_offer_does_not_count_toward_the_cap():
    text = " ".join(sentence(20, c) for c in "abcd")
    out = budget(text, 40, 40)
    assert words(out.say.removesuffix(OFFER).strip()) == 40


def test_a_boundary_between_the_target_and_the_absolute_max_wins_over_a_tiny_one():
    text = sentence(4, "a") + " " + sentence(43, "b") + " " + sentence(20, "c")  # boundaries at 4 and 47; cap 48
    out = budget(text, 40)
    assert words(out.say.removesuffix(OFFER).strip()) == 47
    assert out.rest == sentence(20, "c")


def test_with_no_sentence_boundary_it_cuts_at_a_clause_under_the_absolute_max():
    text = " ".join(f"w{i}," if i % 10 == 9 else f"w{i}" for i in range(80))  # commas, no full stop
    out = budget(text, 30)
    spoken = out.say.removesuffix(OFFER).strip()
    assert spoken.endswith(".") and words(spoken) <= absolute_for(30)
    assert out.rest.startswith("w") and out.cut


def test_with_nothing_to_cut_at_it_cuts_at_a_word_never_over_the_cap():
    text = " ".join(f"w{i}" for i in range(100))
    out = budget(text, 20)
    assert words(out.say.removesuffix(OFFER).strip()) <= absolute_for(20)
    assert out.rest.split()[0] == "w28"  # the cap is 28 words; nothing is lost between the two parts


@pytest.mark.parametrize("target,absolute", [(10, None), (25, 27), (40, None), (75, 90)])
def test_the_absolute_max_is_never_exceeded(target, absolute):
    rnd = random.Random(target)
    cap = absolute_for(target, absolute)
    for _ in range(200):
        text = " ".join(
            " ".join(f"w{rnd.randint(0, 99)}" for _ in range(rnd.randint(1, 40))) + rnd.choice([".", "!", "?", ",", ""])
            for _ in range(rnd.randint(1, 8)))
        out = budget(text, target, absolute)
        assert words(out.say.removesuffix(OFFER).strip()) <= cap
        assert words(text) <= cap or out.rest, "text longer than the cap must leave a rest"


def test_nothing_is_lost_between_the_spoken_part_and_the_rest():
    text = " ".join(sentence(n, c) for n, c in ((15, "a"), (12, "b"), (20, "c"), (9, "d")))
    out = budget(text, 40)
    spoken = out.say.removesuffix(OFFER).strip()
    assert (spoken + " " + out.rest).split() == text.split()


def test_the_absolute_max_follows_the_target_unless_set():
    assert absolute_for(40) == 48 and absolute_for(40, 45) == 45 and absolute_for(40, 10) == 40


@pytest.mark.parametrize("said", [
    "explain how a heat pump works in detail", "tell me everything about the moon landing", "tell me a story",
    "read me a bedtime story", "walk me through it step by step", "give me the long version",
])
def test_a_request_for_detail_is_recognised(said):
    assert wants_detail(said)


@pytest.mark.parametrize("said", ["what time is it", "how do I boil an egg", "set a timer for ten minutes", "what is a story arc"])
def test_an_ordinary_request_is_not_a_request_for_detail(said):
    assert not wants_detail(said)


@pytest.mark.parametrize("said", ["yes", "Yeah.", "go on", "Go on, please", "continue", "keep going", "yes please", "OK"])
def test_go_on_phrases(said):
    assert is_continue(said)


@pytest.mark.parametrize("said", ["no", "what about the weather", "yes I think the light is on", "stop", ""])
def test_anything_else_is_not_go_on(said):
    assert not is_continue(said)


# ---------------------------------------------------------------------------------------------- in a call

def pcm(ms: int, amp: int) -> bytes:
    rnd = random.Random(20261221)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


async def say(t: FakeTransport, who: Speaker) -> None:
    t.feed(who.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
    await asyncio.sleep(0.15)


class VoiceBrain:
    """A brain with the core's voice surface: it records what the call told it, answers from a script, and can mark a
    reply verbatim (a game ruling)."""

    accepts_voice_context = True

    def __init__(self, *replies: str, verbatim: bool = False) -> None:
        self.replies, self.asked, self.verbatim = list(replies), [], verbatim
        self.sink = None

    async def reply(self, text, history, access, *, listening_mode=None, reply_max_words=None):
        self.asked.append((text, listening_mode, reply_max_words))
        return self.replies.pop(0)

    def take_verbatim(self, identity):
        return self.verbatim

    def set_notify_sink(self, sink):
        self.sink = sink


def build(texts, brain, *, target=40, absolute=None, gate=None, who=ADULT):
    t, tts = FakeTransport(), StubSynthesizer()
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=tts, brain=brain, guard_s=0, game_timeout_s=0,
                     wake_gate=gate, reply_target_words=target, reply_absolute_words=absolute)
    t.add_speaker(who)
    return t, tts, core


async def drive(core, t, script):
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


LONG = " ".join(sentence(18, c) for c in "abcd")  # 72 words


def test_a_long_reply_is_cut_with_an_offer_and_the_brain_was_told_the_limit():
    brain = VoiceBrain(LONG)
    t, tts, core = build(["tell me about it"], brain)

    async def script():
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == [" ".join(sentence(18, c) for c in "ab") + " " + OFFER]
    assert brain.asked == [("tell me about it", "always", 40)]


def test_go_on_speaks_the_rest_without_asking_the_brain_again():
    brain = VoiceBrain(LONG)
    t, tts, core = build(["tell me about it", "go on"], brain)

    async def script():
        await say(t, ADULT)
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert len(brain.asked) == 1
    assert tts.said[1] == " ".join(sentence(18, c) for c in "cd")  # the rest fits: spoken whole, no second offer


def test_a_long_rest_is_cut_again_and_can_be_continued_again():
    long = " ".join(sentence(18, c) for c in "abcdefghij")  # 180 words
    brain = VoiceBrain(long)
    t, tts, core = build(["tell me", "yes", "continue"], brain)

    async def script():
        for _ in range(3):
            await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert len(brain.asked) == 1 and len(tts.said) == 3
    assert all(s.endswith(OFFER) for s in tts.said[:2])
    for s in tts.said:
        assert words(s.removesuffix(OFFER).strip()) <= 48


def test_a_new_topic_drops_the_rest_and_a_later_go_on_means_nothing():
    brain = VoiceBrain(LONG, "It is cloudy.", "Sorry, what was that?")
    t, tts, core = build(["tell me about it", "what is the weather", "go on"], brain)

    async def script():
        for _ in range(3):
            await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert [a[0] for a in brain.asked] == ["tell me about it", "what is the weather", "go on"]  # "go on" went to the model
    assert tts.said[1] == "It is cloudy."


def test_a_game_ruling_is_spoken_whole_and_nothing_is_held_back():
    brain = VoiceBrain(LONG, verbatim=True)
    t, tts, core = build(["is that a fault", "go on"], brain)
    brain.replies.append("Nothing more.")

    async def script():
        await say(t, ADULT)
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said[0] == LONG and OFFER not in tts.said[0]
    assert len(brain.asked) == 2  # nothing was held, so "go on" went to the brain


def test_a_request_for_detail_raises_the_budget():
    long = " ".join(sentence(18, c) for c in "abcdef")  # 108 words
    brain = VoiceBrain(long)
    t, tts, core = build(["explain it in detail"], brain)

    async def script():
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert brain.asked[0][2] == 75
    spoken = tts.said[0].removesuffix(OFFER).strip()
    assert 40 < words(spoken) <= absolute_for(75)


def test_without_a_limit_the_full_reply_is_spoken_and_no_limit_is_sent():
    brain = VoiceBrain(LONG)
    t, tts, core = build(["tell me about it"], brain, target=None)

    async def script():
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == [LONG] and brain.asked[0][2] is None


def test_the_call_reports_its_listening_mode_to_the_brain():
    brain = VoiceBrain("ok")
    t, tts, core = build(["Librarian, what time is it"], brain, gate=WakeGate(mode="wake_word"))

    async def script():
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert brain.asked[0][1] == "wake_word"


# ---------------------------------------------------------------------------------------------- announcements

def test_a_due_timer_is_spoken_into_the_call_and_opens_a_short_window():
    brain = VoiceBrain("ok")
    gate = WakeGate(mode="wake_word")
    t, tts, core = build([], brain, gate=gate)

    async def script():
        await asyncio.sleep(0.05)
        assert brain.sink is not None
        brain.sink("acct-adult", "timer", "Your pasta timer is done.", "pasta", 60)
        await asyncio.sleep(0.15)
        assert gate.window_open("acct-adult")

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["Your pasta timer is done."]
    assert brain.sink is None  # the call is over: nothing is routed to it any more


def test_a_label_is_not_read_out_when_someone_who_is_not_an_adult_is_in_the_call():
    brain = VoiceBrain("ok")
    t, tts, core = build([], brain)
    t.add_speaker(GUEST)

    async def script():
        await asyncio.sleep(0.05)
        brain.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["A timer is done."]


def test_an_announcement_waits_for_the_reply_that_is_playing():
    brain = VoiceBrain("The answer is long enough.")
    t, tts, core = build(["what is it"], brain)
    t._play_seconds = 0.3

    async def script():
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
        await asyncio.sleep(0.1)  # the reply is playing now
        brain.sink("acct-adult", "timer", "Your timer is done.", None, 5)
        await asyncio.sleep(0.12)
        assert tts.said == ["The answer is long enough."]  # not yet: one voice at a time
        await asyncio.sleep(0.6)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["The answer is long enough.", "Your timer is done."]


def test_the_window_opens_only_in_wake_word_mode_and_never_shortens_one():
    now = [100.0]
    gate = WakeGate(mode="wake_word", idle_s=20, clock=lambda: now[0])
    gate.open_window("a", 10)
    assert gate.window_open("a")
    now[0] += 11
    assert not gate.window_open("a")
    gate.set_mode("wake_word", identity="a")  # a 20 s window
    gate.open_window("a", 5)
    now[0] += 15
    assert gate.window_open("a")
    always = WakeGate(mode="always", clock=lambda: now[0])
    always.open_window("a", 10)
    assert not always.window_open("a")


# ---------------------------------------------------------------------------------------------- review fixes

def test_an_announcement_is_scrubbed_against_who_is_in_the_call_when_it_is_spoken_not_when_it_was_queued():
    brain = VoiceBrain("The answer is long enough.")
    t, tts, core = build(["what is it"], brain)
    t._play_seconds = 0.3

    async def script():
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
        await asyncio.sleep(0.1)  # the reply is playing; only the adult is in the call
        brain.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        t.add_speaker(GUEST)  # a guest joins while the announcement waits for the floor
        await asyncio.sleep(0.8)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["The answer is long enough.", "A timer is done."]


def test_go_on_in_a_lower_voice_is_not_read_the_rest_of_a_higher_turn():
    from onmysayso_voice.speakerid.policy import Decision

    class Voice:
        calls = 0

        async def identify(self, pcm_):
            Voice.calls += 1
            return Decision(None, Tier.RESTRICTED, 0.9, 0.5, "ok") if Voice.calls == 2 else None

    brain = VoiceBrain(LONG, "I will not read that.")
    t, tts, core = build(["tell me about it", "go on"], brain)
    core._voice_id = Voice()

    async def script():
        await say(t, ADULT)
        await say(t, ADULT)  # a child's voice on the adult's account

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert len(brain.asked) == 2  # "go on" went to the brain at the child's access, not to the held rest
    assert not any(c in " ".join(tts.said) for c in ("endc", "endd"))


def test_a_speaker_who_rejoins_is_not_evicted_by_the_old_stream_finishing():
    brain = VoiceBrain("The answer is long enough.")
    t, tts, core = build(["what is it"], brain)
    t._play_seconds = 0.4

    async def script():
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
        await asyncio.sleep(0.1)  # the old stream's worker is busy playing the reply
        t.end_speaker(ADULT.identity)
        t.add_speaker(ADULT)  # the microphone is republished
        await asyncio.sleep(0.8)  # the old stream has now finished its cleanup
        assert "acct-adult" in core._speakers

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))


def test_noise_under_the_minimum_during_a_reply_does_not_make_the_next_turn_an_echo():
    reply = "The weather today is mild and sunny with light wind"
    class Listening:  # keeps the microphone open while a reply plays and never cuts it
        def listen(self, speaker, *, playing):
            return True

        def barge_in(self, speaker, **_):
            return False

    brain = VoiceBrain(reply, "Fine.")
    t, tts, core = build(["tell me the weather", reply], brain)
    core._policy = Listening()
    t._play_seconds = 0.5

    async def script():
        await say(t, ADULT)
        t.feed(ADULT.identity, pcm(60, 8000))  # a click while the reply plays: below the minimum
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, pcm(900, 20))
        await asyncio.sleep(1.5)  # the reply is over
        await say(t, ADULT)  # the speaker repeats the words of the reply on purpose

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert len(brain.asked) == 2


def test_a_number_or_time_is_never_cut_in_the_middle():
    text = "The fee is 3,500 dollars at 12:30 for e.g. " + " ".join(f"w{i}" for i in range(60))
    spoken = budget(text, 8, 8)
    assert "3,500" in spoken.say or "3" not in spoken.say.split()[-6:]
    assert not spoken.say.removesuffix(OFFER).strip().rstrip(".").endswith(("3", "12", "e.g"))


def test_e_g_is_not_a_sentence_end():
    text = "Try fruit e.g. apples and pears " + " ".join(f"w{i}" for i in range(30)) + ". Done."
    spoken = budget(text, 20, 20)
    assert not spoken.say.removesuffix(OFFER).strip().endswith("e.g.")


def test_cutting_at_an_unspaced_dash_keeps_the_word_after_it_in_the_rest():
    text = "w1 w2 w3\u2014w4 w5 w6 w7 w8 w9"
    out = budget(text, 3, 3)
    assert out.say.startswith("w1 w2 w3")
    assert out.rest.split()[0] == "w4" and (out.say.removesuffix(OFFER) + out.rest).replace("\u2014", " ").replace(".", " ").split() == text.replace("\u2014", " ").split()


def test_the_reply_cutter_and_the_chunker_share_one_abbreviation_rule():
    from onmysayso_voice import chunking
    from onmysayso_voice.transport import reply_budget

    assert reply_budget.ABBREV_END is chunking.ABBREV_END


def test_a_reply_that_starts_with_a_number_keeps_it_when_spoken():
    from onmysayso_voice.transport.core import plain_speech

    assert plain_speech("1969. That was the year of the first moon landing.") == "1969. That was the year of the first moon landing."
    assert plain_speech("42. That is six times seven.") == "42. That is six times seven."
    assert plain_speech("Steps:\n1. Boil water\n2. Add pasta") == "Steps: Boil water. Add pasta."  # a real list loses its numbers
    assert plain_speech("# Apollo 11\n1969. That was the year.") == "Apollo 11. 1969. That was the year."  # a heading is no list
    assert plain_speech("- 1969. First landing\n- 1972. Last landing") == "1969. First landing. 1972. Last landing."


def test_stop_discards_the_rest_so_a_later_yes_does_not_speak_it():
    brain = VoiceBrain(LONG, "Sorry, what was that?")
    gate = WakeGate(mode="wake_word")
    t, tts, core = build(["librarian tell me about it", "stop", "librarian ok"], brain, gate=gate)

    async def script():
        for _ in range(3):
            await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert not any(" ".join(sentence(18, c) for c in "cd") in said for said in tts.said)  # the dismissed rest was never spoken
    assert [a[0] for a in brain.asked][-1] == "ok"  # it went to the model as a fresh turn


def test_go_on_is_not_spoken_when_the_speaker_check_fails_and_the_core_sees_the_check():
    from onmysayso_voice.transport.types import TurnCheck

    class Checker:
        def __init__(self):
            self.queue = [TurnCheck(0.9, False, b""), TurnCheck(0.05, True, b"")]

        async def check(self, who, pcm):
            c = self.queue.pop(0)
            return TurnCheck(c.score, c.mixed, pcm)

    class CheckedBrain(VoiceBrain):
        accepts_check = True

        async def reply(self, text, history, access, *, check=None, listening_mode=None, reply_max_words=None):
            self.checks = [*getattr(self, "checks", []), check]
            return await super().reply(text, history, access, listening_mode=listening_mode, reply_max_words=reply_max_words)

    brain = CheckedBrain(LONG, "Sorry, which one?")
    t, tts, core = build(["tell me about it", "yes"], brain)
    core._turn_checker = Checker()

    async def script():
        await say(t, ADULT)
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    rest = " ".join(sentence(18, c) for c in "cd")
    assert rest not in tts.said and tts.said[-1] == "Sorry, which one?"
    assert [a[0] for a in brain.asked] == ["tell me about it", "yes"] and brain.checks[1].mixed is True


def test_a_timer_label_is_not_read_to_a_listener_who_has_published_no_microphone():
    brain = VoiceBrain("ok")
    t, tts, core = build([], brain)
    t.roster_of = [ADULT, Speaker("acct-child-listening", Tier.RESTRICTED)]  # in the call, no microphone, so no speaker stream

    async def script():
        await asyncio.sleep(0.05)
        brain.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["A timer is done."]

    brain2 = VoiceBrain("ok")
    t2, tts2, core2 = build([], brain2)
    t2.roster_of = [ADULT, None]  # a participant nothing explains counts as not an adult

    async def script2():
        await asyncio.sleep(0.05)
        brain2.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core2, t2, script2), 20))
    assert tts2.said == ["A timer is done."]
    brain3 = VoiceBrain("ok")
    t3, tts3, core3 = build([], brain3)
    t3.roster_of = [ADULT]  # positive control: only the owner is there

    async def script3():
        await asyncio.sleep(0.05)
        brain3.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core3, t3, script3), 20))
    assert tts3.said == ["Your surprise party timer is done."]


@pytest.mark.parametrize(("roster", "said"), [
    ([ADULT], "The surprise party is at eight."), ([ADULT, None], "Something you asked me for earlier has ended.")])
def test_what_came_of_an_earlier_request_is_told_only_among_adults(roster, said):
    brain = VoiceBrain("ok")
    t, tts, core = build([], brain)
    t.roster_of = roster

    async def script():
        await asyncio.sleep(0.05)
        brain.sink("acct-adult", "announcement", "The surprise party is at eight.", None, None)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == [said]


def test_a_timer_label_is_scrubbed_for_a_listener_who_joined_after_the_roster_was_taken():
    brain = VoiceBrain("ok")
    t, tts, core = build([], brain)
    t.add_speaker(GUEST)  # heard from, though the transport's roster does not list them
    t.roster_of = [ADULT]

    async def script():
        await asyncio.sleep(0.05)
        brain.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["A timer is done."]


@pytest.mark.parametrize(("kind", "text", "least"), [
    ("alarm", "Your 6:30 AM alarm is ringing.", "An alarm is ringing."),
    ("reminder", "Reminder: buy the birthday present.", "You have a reminder."),
])
def test_beside_a_child_an_alarm_or_reminder_says_what_it_is_and_no_more(kind: str, text: str, least: str):
    for roster, expected in (([ADULT], text), ([ADULT, None], least)):
        brain = VoiceBrain("ok")
        t, tts, core = build([], brain)
        t.roster_of = roster

        async def script(brain: VoiceBrain = brain):
            await asyncio.sleep(0.05)
            brain.sink("acct-adult", kind, text, None, None)
            await asyncio.sleep(0.15)

        run_simulated(asyncio.wait_for(drive(core, t, script), 20))
        assert [s.replace("six thirty", "6:30") for s in tts.said] == [expected]


def test_the_offer_to_go_on_does_not_make_the_reply_a_question_for_the_echo_filter():
    """'Want me to go on?' is added to every cut reply; only a question the reply itself asks lets short speech through."""
    brain = VoiceBrain(LONG)
    t, tts, core = build(["tell me about it"], brain)

    async def script():
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said[0].endswith(OFFER) and core._spoken.asked is False
    assert core._is_echo("a0 a1 a2 a3", [core._spoken])  # a short repeat of its words is still its echo


@pytest.mark.parametrize("check", [(0.05, True), (0.3, False), (None, False)])
def test_go_on_is_not_spoken_for_any_failing_check(check):
    from onmysayso_voice.transport.types import TurnCheck

    class Checker:
        def __init__(self):
            self.queue = [TurnCheck(0.9, False, b""), TurnCheck(check[0], check[1], b"")]

        async def check(self, who, pcm):
            c = self.queue.pop(0)
            return TurnCheck(c.score, c.mixed, pcm)

    brain = VoiceBrain(LONG, "Sorry, which one?")
    t, tts, core = build(["tell me about it", "yes"], brain)
    core._turn_checker = Checker()

    async def script():
        await say(t, ADULT)
        await say(t, ADULT)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert " ".join(sentence(18, c) for c in "cd") not in tts.said and [a[0] for a in brain.asked] == ["tell me about it", "yes"]


def test_a_roster_that_cannot_be_read_says_the_least_and_still_announces():
    brain = VoiceBrain("ok")
    t, tts, core = build([], brain)

    async def broken():
        raise RuntimeError("the room cannot be read")

    t.roster = broken

    async def script():
        await asyncio.sleep(0.05)
        brain.sink("acct-adult", "timer", "Your surprise party timer is done.", "surprise party", 60)
        await asyncio.sleep(0.15)

    run_simulated(asyncio.wait_for(drive(core, t, script), 20))
    assert tts.said == ["A timer is done."]
