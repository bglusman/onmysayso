"""Wake-phrase gating in the shared voice loop and the per-call listening mode. Audio is synthetic and seeded."""

import array
import asyncio
import logging
import random

import pytest

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, TranscriptWakeDetector, VoiceCore, WakeGate
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.wake_gate import WakeMatch, is_closer

ADULT = Speaker("acct-adult", Tier.ADULT)
TEEN = Speaker("acct-teen", Tier.TEEN)
GUEST = Speaker("acct-guest", Tier.RESTRICTED)  # a guest or unlisted account is RESTRICTED
CANARY = "purple walrus canary"  # household content that must never reach a log


def pcm(ms: int, amp: int) -> bytes:
    rnd = random.Random(20261221)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


async def speak(t: FakeTransport, who: Speaker, ms: int = 600) -> None:
    t.feed(who.identity, pcm(300, 20) + pcm(ms, 8000) + pcm(900, 20))
    await asyncio.sleep(0.15)  # the turn is transcribed, answered and played


async def drive(core, t, script):
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


class ToggleBrain(StubBrain):
    """A brain whose core asked for a listening mode on its next turn (what ``CoreBrain`` hands over after a reply)."""

    def __init__(self, *requests):
        super().__init__("ok")
        self.requests = list(requests)

    def take_listening_mode(self, identity):
        return self.requests.pop(0) if self.requests else None


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def build(*texts, brain=None, mode="wake_word", idle_s=20.0, policy=None, play_seconds=0.0, gate=None):
    t, tts = FakeTransport(play_seconds), StubSynthesizer()
    brain = brain or StubBrain("ok")
    gate = gate or WakeGate(mode=mode, idle_s=idle_s)
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=tts, brain=brain, guard_s=0, policy=policy,
                     wake_gate=gate)
    return t, brain, tts, core


# ------------------------------------------------------------------------------------------ the detector

@pytest.mark.parametrize("heard,command", [
    ("Librarian, what time is it?", "what time is it?"),
    ("librarian what time is it", "what time is it"),
    ("Hey Librarian, turn on the light.", "turn on the light."),
    ("hey, librarian: set a timer", "set a timer"),
    ("Um, librarian, set a timer for five minutes", "set a timer for five minutes"),
    ("Uh... so, hey librarian - lights off", "lights off"),
    ("Librarians, what's the weather", "what's the weather"),       # STT plural
    ("Librarian's what's the weather", "what's the weather"),       # STT possessive
    ("Librarien, what time is it", "what time is it"),               # one slipped letter
    ("Library an, what time is it", "what time is it"),             # the STT split the word in two
    ("Libra rian lights", "lights"),
    ("Hey lie brarian, lights", "lights"),
    ("Library.", ""),                                                # a muffled bare "librarian" (STT: "library")
    ("Hey, library", ""),
    ("LIBRARIAN!!! stop that", "stop that"),
    ("Librarian’s lights", "lights"),                           # curly apostrophe
    ("Librarian.", ""),                                              # bare wake
    ("hey librarian", ""),
    ("um librarian?", ""),
    ('"Librarian", what time is it?', "what time is it?"),           # quoted
    ("‘Hey’ ‘librarian’ lights", "lights"),                          # curly single quotes
    ('"Librarian"', ""),                                            # only punctuation left
])
def test_wake_phrase_variants_fillers_and_punctuation_match_and_are_stripped(heard, command):
    assert TranscriptWakeDetector().detect(heard, b"") == WakeMatch(command)


@pytest.mark.parametrize("heard", [
    "what time is it", "I asked the librarian yesterday", "Library, start the timer", "the librarian is here",
    "", "   ", "um uh er so well librarian", "hello librarian", "Libra", "heys librarian",
    "a librarian said hello", "I librarian", "Library hours", "the library",
])
def test_speech_without_a_leading_wake_phrase_does_not_match(heard):
    assert TranscriptWakeDetector().detect(heard, b"") is None


def test_configured_phrases_replace_the_defaults():
    d = TranscriptWakeDetector(("computer", "hey jarvis"))
    assert d.detect("Computer, lights", b"") == WakeMatch("lights")
    assert d.detect("hey jarvis lights", b"") == WakeMatch("lights")
    assert d.detect("librarian lights", b"") is None
    with pytest.raises(ValueError):
        TranscriptWakeDetector(("  ",))


@pytest.mark.parametrize("text", ["stop", "Stop.", "that's all", "That is all.", "okay, that's all", "ok stop", "that's all, thanks",
                                  "stop please"])
def test_stop_phrases_close(text):
    assert is_closer(text)


@pytest.mark.parametrize("text", ["stop the timer", "what's all that noise", "all", "", "do not stop"])
def test_other_speech_is_not_a_closer(text):
    assert not is_closer(text)


class AcousticStub:
    """A detector plugged in through the interface alone: it decides from the audio and ignores the words."""

    def __init__(self):
        self.seen = []

    def detect(self, text, pcm_bytes):
        self.seen.append(len(pcm_bytes))
        return WakeMatch(text) if pcm_bytes[:1] == b"W" else None


def test_any_object_with_detect_can_replace_the_transcript_detector():
    det = AcousticStub()
    gate = WakeGate(det, mode="wake_word")
    assert gate.admit("a", "librarian lights", b"x").action == "drop"  # the words do not matter to this detector
    d = gate.admit("a", "lights", b"Wavecontent")
    assert (d.action, d.text) == ("pass", "lights") and det.seen == [1, 11]


# ------------------------------------------------------------------------------------------ the gate (fake clock)

def gate_at(idle_s=20.0):
    clock = Clock()
    return WakeGate(mode="wake_word", idle_s=idle_s, clock=clock), clock


def test_no_turn_without_the_phrase_and_the_phrase_is_stripped():
    g, _ = gate_at()
    assert g.admit("a", "what time is it", b"").action == "drop"
    d = g.admit("a", "Librarian, what time is it", b"")
    assert (d.action, d.text) == ("pass", "what time is it")


def test_a_bare_wake_opens_the_window_with_a_short_acknowledgement():
    g, _ = gate_at()
    d = g.admit("a", "Librarian.", b"")
    assert (d.action, d.text) == ("ack", "Yes?") and g.window_open("a")
    d = g.admit("a", "what time is it", b"")  # no phrase needed now
    assert (d.action, d.text) == ("pass", "what time is it")


def test_follow_ups_pass_until_the_idle_timeout_then_the_phrase_is_needed_again():
    g, clock = gate_at(idle_s=20)
    g.admit("a", "librarian lights", b"")
    clock.now += 19
    assert g.admit("a", "and the fan", b"").action == "pass"  # each turn restarts the idle timer
    clock.now += 19
    assert g.admit("a", "and the radio", b"").action == "pass"
    clock.now += 21
    assert g.admit("a", "and the oven", b"").action == "drop"
    assert not g.window_open("a")
    assert g.counts["closed_by_timeout"] == 1
    assert g.admit("a", "librarian oven off", b"").action == "pass"


def test_stop_and_thats_all_close_the_window():
    for closer in ("stop", "That's all."):
        g, _ = gate_at()
        g.admit("a", "librarian lights", b"")
        d = g.admit("a", closer, b"")
        assert (d.action, d.text) == ("closed", "Okay.") and not g.window_open("a")
        assert g.admit("a", "and the fan", b"").action == "drop"
        assert g.counts["closed_by_request"] == 1


def test_stop_without_an_open_window_is_just_ignored_speech():
    g, _ = gate_at()
    assert g.admit("a", "stop", b"").action == "drop"


def test_wake_phrase_plus_stop_is_a_command_for_the_core_not_a_close():
    g, _ = gate_at()
    d = g.admit("a", "Librarian, stop", b"")
    assert (d.action, d.text) == ("pass", "stop") and g.window_open("a")


def test_each_speaker_has_their_own_window():
    g, _ = gate_at()
    g.admit("a", "librarian lights", b"")
    assert g.admit("b", "and the fan", b"").action == "drop"  # b was not talking to the assistant
    assert g.admit("a", "and the fan", b"").action == "pass"


def test_always_mode_is_passthrough_and_does_not_strip():
    g = WakeGate(mode="always")
    for text in ("what time is it", "Librarian, what time is it", "stop"):
        d = g.admit("a", text, b"")
        assert (d.action, d.text) == ("pass", text)
    assert g.counts["wakes"] == g.counts["ignored"] == 0


def test_reply_activity_restarts_the_idle_timer_so_a_long_answer_cannot_eat_the_window():
    g, clock = gate_at(idle_s=20)
    g.admit("a", "librarian tell me a story", b"")
    clock.now += 18
    g.touch("a")  # the reply finished playing
    clock.now += 18
    assert g.admit("a", "go on", b"").action == "pass"


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        WakeGate(mode="sometimes")
    with pytest.raises(ValueError):
        WakeGate(idle_s=0)
    with pytest.raises(ValueError):
        WakeGate().set_mode("sometimes")


# ------------------------------------------------------------------------------------------ the voice core

def test_in_wake_word_mode_only_phrased_and_follow_up_turns_reach_the_brain_stripped():
    t, brain, tts, core = build("we should get milk later", "Librarian, what time is it", "and the date",
                                "stop", "back to talking")

    async def script():
        t.add_speaker(ADULT)
        for _ in range(5):
            await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what time is it", "and the date"]
    assert tts.said == ["ok", "ok", "Okay."]  # the close is acknowledged; the ignored talk is not answered


def test_a_bare_wake_is_acknowledged_without_calling_the_brain_and_opens_the_conversation():
    t, brain, tts, core = build("Hey librarian", "what time is it")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert tts.said == ["Yes?", "ok"] and [a[0] for a in brain.asked] == ["what time is it"]


def test_yes_is_not_said_over_someone_who_goes_straight_on_after_the_phrase():
    t, brain, tts, core = build("Hey librarian", "what time is it")

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20) + pcm(600, 8000))  # and still talking
        await asyncio.sleep(0.15)
        assert tts.said == []
        t.feed(ADULT.identity, pcm(900, 20))
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert tts.said == ["ok"] and [a[0] for a in brain.asked] == ["what time is it"]


@pytest.mark.parametrize("after", [pcm(90, 8000), pcm(600, 8000) + pcm(900, 20)], ids=["a click", "a noise without words"])
def test_yes_is_still_said_when_only_noise_followed_the_phrase(after):
    t, brain, tts, core = build("Hey librarian", "")
    heard, hold = core._stt.transcribe, asyncio.Event()

    async def slow(audio):
        text = await heard(audio)
        if text:
            await hold.wait()
        return text

    core._stt.transcribe = slow

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, after)  # while the phrase is still being transcribed
        await asyncio.sleep(0.05)
        hold.set()
        await asyncio.sleep(0.1)
        t.feed(ADULT.identity, pcm(900, 20))
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert tts.said == ["Yes?"] and brain.asked == []


def test_off_mode_is_today_s_behaviour_nothing_is_gated_or_stripped():
    t, brain, tts, core = build("chatting about milk", "Librarian, what time is it", mode="always")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["chatting about milk", "Librarian, what time is it"]
    assert core.listening_mode == "always"
    assert VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(), brain=StubBrain()).listening_mode == "always"


def test_barge_in_still_cuts_playback_in_wake_word_mode():
    t, brain, tts, core = build("Librarian, tell me a story", "wait", policy=BargeIn(min_speech_ms=250, ignore_ms=100),
                                play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))
        await asyncio.sleep(0.2)
        assert core.playing
        stops = t.stops
        t.feed(ADULT.identity, pcm(600, 8000) + pcm(900, 20))  # talking over the reply, no wake phrase
        await asyncio.sleep(0.3)
        assert t.stops > stops

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["tell me a story", "wait"]  # the interruption rode the open window


def test_nothing_said_is_logged_only_counts(caplog):
    t, brain, tts, core = build(f"{CANARY} one", f"Librarian, {CANARY} two", f"{CANARY} three")
    with caplog.at_level(logging.INFO):
        async def script():
            t.add_speaker(ADULT)
            for _ in range(3):
                await speak(t, ADULT)

        run(drive(core, t, script))
    assert CANARY not in caplog.text
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("wake_gate event=")]
    assert [x.split()[1] for x in lines] == ["event=ignored", "event=wake"]  # the follow-up is counted, not logged
    assert "wake_gate event=wake wakes=1 ignored=1" in lines[1]


# ------------------------------------------------------------------------------------------ toggling by voice

def test_an_adult_can_switch_from_wake_word_to_always_by_voice_and_back():
    brain = ToggleBrain("always", None, "wake_word")
    t, _, tts, core = build("Librarian, switch to always listening", "just chatting", "use wake word mode",
                            "more chatting", "Librarian, hello", brain=brain)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.listening_mode == "always"
        await speak(t, ADULT)  # no phrase needed in always mode
        await speak(t, ADULT)
        assert core.listening_mode == "wake_word"
        await speak(t, ADULT)  # the request turn counted as a wake, so this follow-up is heard
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["switch to always listening", "just chatting", "use wake word mode",
                                           "more chatting", "hello"]


def test_after_switching_to_wake_word_an_unaddressed_remark_is_ignored_once_the_window_has_lapsed():
    clock = Clock()
    gate = WakeGate(mode="always", idle_s=20, clock=clock)
    brain = ToggleBrain("wake_word")
    t, _, tts, core = build("use wake word mode", "talking to someone else", "Librarian, hi", brain=brain, gate=gate)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.listening_mode == "wake_word"
        clock.now += 60
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["use wake word mode", "hi"]


@pytest.mark.parametrize("who", [GUEST, TEEN, Speaker("acct-unknown", Tier.RESTRICTED)])
def test_a_guest_teen_or_unknown_speaker_cannot_switch_the_mode_even_if_the_brain_asks(who, caplog):
    brain = ToggleBrain("always")
    t, _, tts, core = build("Librarian, switch to always listening", brain=brain)

    async def script():
        t.add_speaker(who)
        with caplog.at_level(logging.WARNING):
            await speak(t, who)

    run(drive(core, t, script))
    assert core.listening_mode == "wake_word"
    assert "listening mode request refused" in caplog.text


def test_a_device_with_a_fixed_mode_does_not_report_it_and_ignores_a_change():
    brain = ToggleBrain("always")
    t, _, _, core = build("Librarian, switch to always listening", brain=brain)
    core._gate.switchable = False

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert core.listening_mode == "wake_word"


def test_a_voice_that_lowers_an_adult_account_also_cannot_switch_the_mode():
    from onmysayso_voice.speakerid.policy import Decision

    class ChildVoice:
        async def identify(self, pcm_bytes):
            return Decision(None, Tier.RESTRICTED, 0.9, 0.5, "ok")

    brain = ToggleBrain("always")
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("Librarian, switch to always listening"), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, voice_id=ChildVoice(), wake_gate=WakeGate(mode="wake_word"))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert core.listening_mode == "wake_word"


def test_the_switch_belongs_to_one_call_and_is_gone_on_the_next():
    brain = ToggleBrain("always")
    t, _, _, core = build("Librarian, switch to always listening", brain=brain)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert core.listening_mode == "always"
    t2, _, _, core2 = build()  # a new call builds a new core and a new gate from the site configuration
    assert core2.listening_mode == "wake_word"


def test_a_brain_without_the_hook_changes_nothing():
    t, brain, _, core = build("Librarian, switch to always listening")  # StubBrain has no take_listening_mode

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert core.listening_mode == "wake_word"


# ------------------------------------------------------------------------------------------ review fixes

def test_asking_for_the_mode_the_call_is_already_in_keeps_other_speakers_conversations_open():
    g, _ = gate_at()
    g.admit("b", "librarian lights", b"")
    g.set_mode("wake_word", identity="a")  # "use wake word mode" while already in it
    assert g.window_open("b") and g.window_open("a") and g.counts["mode_changes"] == 0


def test_a_reply_longer_than_the_idle_time_does_not_cost_the_speaker_the_window():
    g, clock = gate_at(idle_s=20)
    g.admit("a", "librarian explain photosynthesis", b"")
    clock.now += 22  # thinking and speaking took longer than the idle time
    g.touch("a")
    clock.now += 3
    assert g.admit("a", "and the moon", b"").action == "pass"


@pytest.mark.parametrize("heard", ["Librarian, that's all", "Hey librarian, stop listening", "librarian, okay that's all"])
def test_the_phrase_plus_a_goodbye_closes_the_conversation(heard):
    g, _ = gate_at()
    g.admit("a", "librarian lights", b"")
    d = g.admit("a", heard, b"")
    assert (d.action, d.text) == ("closed", "Okay.") and not g.window_open("a")


def test_politeness_words_stack_in_a_closer():
    assert is_closer("um, okay, that's all, thanks, now")
    assert is_closer("stop now please")


def test_chatter_with_no_game_arms_no_countdown():
    t, brain, tts, core = build("we should get milk")
    armed = []
    core._brain.game_timeout = lambda identity: ""  # a brain that has a game timer
    core._arm_game_timer = lambda transport, identity: armed.append(identity)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert brain.asked == [] and armed == []  # dropped talk must not start a game clock that was not running


class GameBrain(StubBrain):
    def __init__(self, reply="Your serve."):
        super().__init__(reply)
        self.timeouts = []

    async def game_timeout(self, identity):
        self.timeouts.append(identity)
        return ""


def test_a_players_answer_without_the_wake_phrase_reaches_the_game_in_the_real_flow():
    """Speech onset stops the countdown and forgets who it waited on; the gate must still hear an answer as engaged."""
    brain = GameBrain()
    t, _, tts, core = build("blue", brain=brain, idle_s=0.05)  # the conversation window is long closed
    core._game_timeout_s = 5

    async def script():
        t.add_speaker(ADULT)
        core._arm_game_timer(t, ADULT.identity)  # the umpire just asked: the game waits on this player
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["blue"]


def test_chatter_after_the_game_went_quiet_still_needs_the_wake_phrase():
    brain = GameBrain()
    t, _, tts, core = build("we should get milk", brain=brain, idle_s=0.05)
    core._game_timeout_s = 0.02

    async def script():
        t.add_speaker(ADULT)
        core._arm_game_timer(t, ADULT.identity)
        await asyncio.sleep(0.1)  # the countdown fired and the core said no game is running
        assert core._game_timer_identity is None
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert brain.asked == []


def test_another_speakers_talk_does_not_stop_or_take_over_the_players_countdown():
    brain = GameBrain()
    t, _, tts, core = build("we should get milk", brain=brain)
    core._game_timeout_s = 5

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        core._arm_game_timer(t, ADULT.identity)
        await speak(t, TEEN)
        assert core._game_timer_identity == ADULT.identity
        core._cancel_game_timer(force=True)

    run(drive(core, t, script))
    assert brain.asked == []


def test_a_murmur_under_a_playing_reply_is_not_queued_and_answered_after_it():
    """An 'oh' under a long reply must not be transcribed after it and answered out of context."""
    t, brain, tts, core = build("what time is it", "oh", mode="always", policy=BargeIn(min_speech_ms=600, ignore_ms=0), play_seconds=0.6)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)  # reply starts playing for 0.6 s
        t.feed(ADULT.identity, pcm(300, 20) + pcm(300, 8000) + pcm(900, 20))  # too short to cut
        await asyncio.sleep(0.2)
        await asyncio.sleep(1.0)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what time is it"]


def test_the_reply_coming_back_through_the_room_is_not_a_turn(caplog):
    """The reply's own echo must neither cut it nor be answered."""
    caplog.set_level(logging.INFO, logger="onmysayso_voice.transport")
    brain = StubBrain("Here's what I can do: weather, timers and the lights.")
    t, _, tts, core = build("what can you do", "here's what i could do", brain=brain, mode="always",
                            policy=BargeIn(min_speech_ms=600, ignore_ms=0), play_seconds=0.6)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)  # the reply starts playing
        t.feed(ADULT.identity, pcm(300, 20) + pcm(800, 8000) + pcm(900, 20))  # its echo: long enough to cut it
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what can you do"]
    assert '"outcome":"echo"' in caplog.text


def test_someone_repeating_a_request_the_reply_quoted_is_heard():
    """An answer after the reply ended may reuse its words ('Did you say turn on the light?' 'turn on the light')."""
    brain = StubBrain("Did you say turn on the office light?")
    t, _, tts, core = build("turn on the office lights", "turn on the office light", brain=brain, mode="always")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert len(brain.asked) == 2


def test_an_engaged_speaker_needs_no_wake_phrase_even_after_the_window_closed():
    gate = WakeGate(mode="wake_word")
    assert gate.admit("@a:x", "blue", b"").action == "drop"
    assert gate.admit("@a:x", "blue", b"", engaged=True).action == "pass"
    assert gate.admit("@a:x", "blue", b"", engaged=True).text == "blue"


def test_an_engaged_speaker_saying_stop_reaches_the_core():
    gate = WakeGate(mode="wake_word")
    d = gate.admit("@a:x", "stop", b"", engaged=True)
    assert (d.action, d.text) == ("pass", "stop")


def test_markdown_in_a_reply_is_spoken_as_plain_sentences():
    from onmysayso_voice.transport.core import plain_speech

    out = plain_speech("Here's what I can do:\n\n- **Home Assistant** \u2013 check sensors\n- Timers: set and cancel\n1. [Weather](http://x.test) now")
    assert out == "Here's what I can do: Home Assistant \u2013 check sensors. Timers: set and cancel. Weather now."
    assert plain_speech("It is 5 o'clock.") == "It is 5 o'clock."


def test_an_answer_that_picks_one_of_the_offered_options_is_not_taken_for_echo():
    """The reply asked 'office light or kitchen light?': 'the kitchen light' uses only its words but is the answer."""
    brain = StubBrain("Should I turn on the office light or the kitchen light?")
    t, _, tts, core = build("what can you turn on", "the kitchen light", brain=brain, mode="always",
                            policy=BargeIn(min_speech_ms=600, ignore_ms=0), play_seconds=0.6)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)  # the question starts playing
        t.feed(ADULT.identity, pcm(300, 20) + pcm(800, 8000) + pcm(900, 20))  # the answer, over the end of it
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what can you turn on", "the kitchen light"]


def test_the_room_repeating_a_whole_question_back_is_still_echo_but_picking_an_option_is_not():
    from onmysayso_voice.transport import VoiceCore
    from onmysayso_voice.transport.core import _Spoken, _Talk

    question = list("should i turn on the office light or the kitchen light".split())
    asked = [_Spoken(_Talk(), question, True)]
    assert VoiceCore._is_echo("should i turn on the office light", asked)  # most of the question, repeated
    assert not VoiceCore._is_echo("the kitchen light", asked)  # an answer: a few of its words
    assert not VoiceCore._is_echo("turn on the kitchen light", asked)
    assert VoiceCore._is_echo("the kitchen light", [_Spoken(_Talk(), question)])  # no question asked: a 3-word repeat is echo as before


def test_a_closed_window_needs_the_phrase_again():
    gate = WakeGate(TranscriptWakeDetector(("librarian",)), mode="wake_word", idle_s=60)
    gate.open_window(ADULT.identity, 60)
    gate.open_window(TEEN.identity, 60)
    gate.close_window(ADULT.identity)
    gate.close_window(ADULT.identity)  # already closed: nothing happens
    assert not gate.window_open(ADULT.identity) and gate.window_open(TEEN.identity)


@pytest.mark.parametrize("said", ["stop, stop", "Stop! Stop! Stop!", "that's all, that's all", "okay, stop stop"])
def test_a_closer_said_more_than_once_closes_the_window_like_one(said):
    g = WakeGate(mode="wake_word")
    g.open_window("a", 30)
    assert g.admit("a", said, b"").action == "closed"
    assert g.admit("a", "what time is it", b"").action == "drop"


def test_turn_flags_gate_countdown_and_stop_forwarding():
    class FlagBrain(GameBrain):
        def __init__(self):
            super().__init__("ok")
            self.flags = (False, False)

        def turn_flags(self, identity):
            return self.flags

    brain = FlagBrain()
    t, _, tts, core = build("Librarian, hi", "stop", "stop", "stop", brain=brain, idle_s=30.0)
    core._game_timeout_s = 5.0

    async def script():
        t.add_speaker(ADULT)
        # No game: countdown does not arm, and follow-up "stop" closes the window.
        await speak(t, ADULT)
        assert core._game_timer_identity is None
        await speak(t, ADULT)
        assert [a[0] for a in brain.asked] == ["hi"] and not core._gate.window_open(ADULT.identity)
        # Background program running, window CLOSED: stray "stop" is still dropped.
        brain.flags = (False, True)
        await speak(t, ADULT)
        assert len(brain.asked) == 1
        # Background program running, window OPEN: "stop" reaches the core without arming a game countdown.
        core._gate.open_window(ADULT.identity, 30.0)
        core._arm_game_timer(t, ADULT.identity)
        assert core._game_timer_identity is None
        await speak(t, ADULT)
        assert [a[0] for a in brain.asked] == ["hi", "stop"]

    run(drive(core, t, script))


@pytest.mark.parametrize("ruling", ["Fault, hesitation. Match over.", "Paused."])
def test_countdown_ruling_that_ends_or_pauses_game_clears_timer_identity(ruling):
    class EndingGameBrain(GameBrain):
        def __init__(self):
            super().__init__("Your serve.")
            self.flags = (True, False)

        def turn_flags(self, identity):
            return self.flags

        async def game_timeout(self, identity):
            self.timeouts.append(identity)
            self.flags = (False, False)
            return ruling

    brain = EndingGameBrain()
    t, _, tts, core = build("Librarian, start", "pass the salt please", brain=brain, idle_s=0.05)
    core._game_timeout_s = 0.02

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)  # countdown fires, ruling spoken, follow-up window expires
        assert ruling in tts.said
        assert core._game_timer_identity is None and core._game_due is None
        await speak(t, ADULT)  # un-waked room chatter after the game ended/paused
        assert [a[0] for a in brain.asked] == ["start"]

    run(drive(core, t, script))


def test_declined_countdown_arm_keeps_other_players_timer():
    class PerPlayerFlagBrain(GameBrain):
        def __init__(self):
            super().__init__("ok")
            self.flags = {ADULT.identity: (True, False), TEEN.identity: (False, False)}

        def turn_flags(self, identity):
            return self.flags[identity]

    brain = PerPlayerFlagBrain()
    t, _, _, core = build(brain=brain, idle_s=30.0)
    core._game_timeout_s = 5.0

    async def script():
        core._arm_game_timer(t, ADULT.identity)
        assert core._game_timer_identity == ADULT.identity
        core._arm_game_timer(t, TEEN.identity)
        assert core._game_timer_identity == ADULT.identity and core._game_due == ADULT.identity
        core._cancel_game_timer(force=True)

    run(script())


def test_older_core_unknown_flags_arms_countdown_but_closes_stop_after_it():
    class OlderCoreBrain(GameBrain):
        def turn_flags(self, identity):
            return None

    brain = OlderCoreBrain("hi back")
    t, _, tts, core = build("Librarian, hi", "stop", brain=brain, idle_s=30.0)
    core._game_timeout_s = 0.3

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core._game_timer_identity == ADULT.identity
        await asyncio.sleep(0.45)  # countdown expired with empty timeout; window still open
        assert brain.timeouts == [ADULT.identity]
        assert core._game_timer_identity is None and core._gate.window_open(ADULT.identity)
        await speak(t, ADULT)
        assert [a[0] for a in brain.asked] == ["hi"]
        assert tts.said[-1] == "Okay."
        assert not core._gate.window_open(ADULT.identity)

    run(drive(core, t, script))


def test_older_core_stop_before_countdown_expires_still_reaches_core():
    class OlderCoreBrain(GameBrain):
        def turn_flags(self, identity):
            return None

    brain = OlderCoreBrain("hi back")
    t, _, _, core = build("Librarian, hi", "stop", brain=brain, idle_s=30.0)
    core._game_timeout_s = 5.0

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core._game_timer_identity == ADULT.identity
        await speak(t, ADULT)
        assert [a[0] for a in brain.asked] == ["hi", "stop"]

    run(drive(core, t, script))


@pytest.mark.parametrize("ruling", ["Fault, hesitation. Match over.", "Paused."])
def test_cut_countdown_ruling_that_ends_or_pauses_game_clears_timer_identity(ruling):
    class EndingGameBrain(GameBrain):
        def __init__(self):
            super().__init__("Your serve.")
            self.flags = (True, False)

        def turn_flags(self, identity):
            return self.flags

        async def game_timeout(self, identity):
            self.timeouts.append(identity)
            self.flags = (False, False)
            return ruling

    brain = EndingGameBrain()
    t, _, tts, core = build("Librarian, start", "pass the salt please", brain=brain, idle_s=0.05, play_seconds=0.3)
    core._game_timeout_s = 0.02

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        for _ in range(100):
            if ruling in tts.said:
                break
            await asyncio.sleep(0.01)
        assert ruling in tts.said
        await core.interrupt()  # cut the game-ending ruling (stop key)
        await asyncio.sleep(0.25)  # window closes
        assert core._game_timer_identity is None and core._game_due is None and core._engaged is None
        await speak(t, ADULT)  # un-waked room chatter after the game ended/paused
        assert [a[0] for a in brain.asked] == ["start"]

    run(drive(core, t, script))


def test_failed_countdown_ruling_playback_that_ends_game_clears_timer_identity():
    ruling = "Paused."

    class EndingGameBrain(GameBrain):
        def __init__(self):
            super().__init__("Your serve.")
            self.flags = (True, False)

        def turn_flags(self, identity):
            return self.flags

        async def game_timeout(self, identity):
            self.timeouts.append(identity)
            self.flags = (False, False)
            return ruling

    class FailingRulingTTS(StubSynthesizer):
        async def synthesize_pcm(self, text):
            self.said.append(text)
            if text == ruling:
                raise RuntimeError("tts down")
            yield bytes([1]) * 8

    brain = EndingGameBrain()
    tts = FailingRulingTTS()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("Librarian, start", "pass the salt please"), synthesizer=tts,
                     brain=brain, guard_s=0, wake_gate=WakeGate(mode="wake_word", idle_s=0.05))
    core._game_timeout_s = 0.02

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.25)  # timeout fires, playback fails, window closes
        assert ruling in tts.said
        assert core._game_timer_identity is None and core._game_due is None and core._engaged is None
        await speak(t, ADULT)
        assert [a[0] for a in brain.asked] == ["start"]

    run(drive(core, t, script))


def test_cut_game_ending_ruling_keeps_stop_reaching_running_program():
    ruling = "Paused."

    class ProgramStillRunningBrain(GameBrain):
        def __init__(self):
            super().__init__("Your serve.")
            self.flags = (True, True)

        def turn_flags(self, identity):
            return self.flags

        async def game_timeout(self, identity):
            self.timeouts.append(identity)
            self.flags = (False, True)
            return ruling

    brain = ProgramStillRunningBrain()
    t, _, tts, core = build("Librarian, start", "stop", brain=brain, idle_s=30.0, play_seconds=0.3)
    core._game_timeout_s = 0.02

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        for _ in range(100):
            if ruling in tts.said:
                break
            await asyncio.sleep(0.01)
        assert ruling in tts.said
        await core.interrupt()
        await asyncio.sleep(0.1)
        assert core._game_timer_identity is None and core._game_due is None
        await speak(t, ADULT)  # "stop" inside the open window still reaches the running program
        assert [a[0] for a in brain.asked] == ["start", "stop"]

    run(drive(core, t, script))


def test_a_window_opened_by_the_wake_model_counts_as_said_after_a_wake_word() -> None:
    from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector, WakeGate

    heard = WakeGate(TranscriptWakeDetector(("okay say so",)), mode="wake_word")
    heard.open_window("a", 10.0, woke=True)
    assert heard.admit("a", "what time is it", b"").kind == "wake"
    assert heard.admit("a", "and tomorrow", b"").kind == "followup"  # once only
    timer = WakeGate(TranscriptWakeDetector(("okay say so",)), mode="wake_word")
    timer.open_window("a", 10.0)  # the assistant spoke first
    assert timer.admit("a", "snooze it", b"").kind == "followup"
