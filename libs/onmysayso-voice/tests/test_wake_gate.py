"""Wake-phrase gating in the shared voice loop and the per-call listening mode. Audio is synthetic and seeded."""

import array
import asyncio
import logging
import random

import pytest

from onmysayso_voice.speakerid.access import Cap
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, TranscriptWakeDetector, VoiceCore, WakeGate
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber, run_simulated
from onmysayso_voice.transport.wake_gate import PLAIN_STOP_PAUSE, WakeMatch, asks_stop_or_pause, is_closer

ADULT = Speaker("acct-adult", Tier.ADULT)
TEEN = Speaker("acct-teen", Tier.TEEN)
GUEST = Speaker("acct-guest", Tier.RESTRICTED)  # a guest or unlisted account is RESTRICTED
CANARY = "purple walrus canary"  # household content that must never reach a log


def pcm(ms: int, amp: int) -> bytes:
    rnd = random.Random(20261221)
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(16 * ms))).tobytes()


def run(coro):
    return run_simulated(asyncio.wait_for(coro, 20))  # the pauses below are made-up time: all work is done first


async def speak(t: FakeTransport, who: Speaker, ms: int = 600) -> None:
    t.feed(who.identity, pcm(300, 20) + pcm(ms, 8000) + pcm(900, 20))
    await asyncio.sleep(0.15)  # the turn is transcribed, answered and played


async def all_joined(core: VoiceCore, speakers: int) -> None:
    while len(core._speakers) < speakers:  # noqa: ASYNC110 - run() bounds the wait
        await asyncio.sleep(0.01)


async def speak_to_end(core: VoiceCore, t: FakeTransport, who: Speaker, ms: int = 600) -> None:
    """``speak``, and on a slow or stalled loop go on waiting until the turn has ended."""
    ended: list[str] = []
    told = core._on_event

    def on_event(event: str, detail: str) -> None:
        if event == "turn" and detail != "start":
            ended.append(detail)
        if told is not None:
            told(event, detail)

    core._on_event = on_event
    await speak(t, who, ms)
    while not ended:  # noqa: ASYNC110 - run() bounds the wait
        await asyncio.sleep(0.01)
    core._on_event = told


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


def test_always_mode_passes_through_and_strips_leading_wake_phrase():
    g = WakeGate(mode="always")
    for text, expected in (
        ("what time is it", "what time is it"),
        ("Librarian, what time is it", "what time is it"),
        ("Librarian", "Librarian"),
        ("stop", "stop"),
    ):
        d = g.admit("a", text, b"")
        assert (d.action, d.text) == ("pass", expected)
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


def test_off_mode_passes_everything_and_strips_leading_wake_phrase():
    t, brain, tts, core = build("chatting about milk", "Librarian, what time is it", mode="always")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["chatting about milk", "what time is it"]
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


class _PerPersonFlagBrain(StubBrain):
    def __init__(self, flags: dict[str, tuple[bool, bool]]):
        super().__init__("ok")
        self.flags = dict(flags)
        self.calls: list[tuple[str, str]] = []
        self.closed: list[str] = []

    def turn_flags(self, identity: str) -> tuple[bool, bool]:
        return self.flags.get(identity, (False, False))

    def window_closed(self, identity: str) -> None:
        self.closed.append(identity)

    async def reply(self, text: str, history, access, **kwargs) -> str:
        self.calls.append((access.person or "", text))
        return await super().reply(text, history, access)


_VOICE_KNOWN = KnownBy("voice")


class _ScriptPicker:
    def __init__(self, *accounts: str, drops: bool = False, started: asyncio.Event | None = None,
                 release: asyncio.Event | None = None, known_by: KnownBy | None = _VOICE_KNOWN,
                 certain: bool = True):
        self._accounts = list(accounts)
        self.drop = drops
        self.calls = 0
        self._started = started
        self._release = release
        self.known_by = known_by
        self.certain = certain

    async def pick(self, pcm: bytes) -> str:
        self.calls += 1
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            await self._release.wait()
        return self._accounts.pop(0)


@pytest.mark.parametrize("flags,picked,forwards,closed_by,expected_said", [
    # Room account (ADULT) has nothing running; TEEN has a running program.
    ({TEEN.identity: (False, True)}, TEEN, True, None, "ok"),
    ({TEEN.identity: (False, True)}, ADULT, False, ADULT, "I stopped listening, but a program is still running."),
    ({TEEN.identity: (False, True)}, GUEST, False, GUEST, "I stopped listening, but a program is still running."),
    # Room account (ADULT) has nothing running; TEEN has an active game (no program).
    ({TEEN.identity: (True, False)}, TEEN, True, None, "ok"),
    ({TEEN.identity: (True, False)}, ADULT, False, ADULT, "Okay."),
    # Room account (ADULT) has a running program; TEEN and unrecognised voice have nothing running.
    ({ADULT.identity: (False, True)}, ADULT, True, None, "ok"),
    ({ADULT.identity: (False, True)}, TEEN, False, TEEN, "I stopped listening, but a program is still running."),
    ({ADULT.identity: (False, True)}, GUEST, False, GUEST, "I stopped listening, but a program is still running."),
])
def test_stop_uses_picked_speakers_flags_not_room_account(flags, picked, forwards, closed_by, expected_said):
    brain = _PerPersonFlagBrain(flags)
    picker = _ScriptPicker(picked.identity)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("rest of long reply", float("inf"), False, Cap.NONE, True, False)
        if picked.identity != ADULT.identity:
            gate.open_window(picked.identity, 30.0)
            core._rest[picked.identity] = ("picked rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.calls == 1
        if forwards:
            assert brain.calls == [(picked.identity, "stop")]
            assert tts.said == [expected_said]
            assert not gate.window_open(picked.identity)
            assert not gate.window_open(ADULT.identity)
            assert ADULT.identity not in core._rest
            assert not any(ev == "turn" and d == "window_closed" for ev, d in events)
        else:
            assert brain.calls == []
            assert tts.said == [expected_said]
            assert not gate.window_open(ADULT.identity)
            assert not gate.window_open(picked.identity)
            assert ADULT.identity not in core._rest
            assert picked.identity not in core._rest
            assert brain.closed == [closed_by.identity]
            assert ("turn", "window_closed") in events

    run(drive(core, t, script))


@pytest.mark.parametrize("flags", [
    {ADULT.identity: (False, True)},
    {TEEN.identity: (False, True)},
])
def test_stop_drops_unrecognised_voice_when_picker_drops(flags):
    brain = _PerPersonFlagBrain(flags)
    picker = _ScriptPicker(GUEST.identity, drops=True)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop", "go on"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("rest of long reply", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.calls == 1
        assert brain.calls == []
        assert tts.said == []
        assert not gate.window_open(ADULT.identity)
        assert ADULT.identity not in core._rest
        assert ("turn", "no_wake") in events
        # A subsequent "go on" must not speak the dropped held rest.
        await speak_to_end(core, t, ADULT)
        assert "rest of long reply" not in tts.said

    run(drive(core, t, script))


def test_stop_with_nothing_running_does_not_call_picker():
    brain = _PerPersonFlagBrain({})
    picker = _ScriptPicker(ADULT.identity)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0)
        await speak(t, ADULT)
        assert picker.calls == 0
        assert brain.calls == []
        assert tts.said == ["Okay."]
        assert not gate.window_open(ADULT.identity)

    run(drive(core, t, script))


@pytest.mark.parametrize("flags,picked,forwards", [
    ({TEEN.identity: (False, True)}, TEEN, True),
    ({ADULT.identity: (False, True)}, TEEN, False),
    ({ADULT.identity: (False, True)}, GUEST, False),
])
def test_stop_while_speaking_cuts_before_picking_then_decides_on_picked_flags(flags, picked, forwards):
    class SpeechGate:
        def is_speech(self, frame: bytes) -> bool:
            s = array.array("h")
            s.frombytes(frame)
            return max(abs(x) for x in s) > 1000

    started, release = asyncio.Event(), asyncio.Event()
    brain = _PerPersonFlagBrain(flags)
    picker = _ScriptPicker(ADULT.identity, picked.identity, started=started, release=release)
    t = FakeTransport(play_seconds=2.0)
    tts = StubSynthesizer(3)
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("librarian first", "stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker, barge_words=2, barge_verify_ms=700,
                     voice_gate=SpeechGate, barge_voice_ms=240,
                     policy=BargeIn(min_speech_ms=250, ignore_ms=100))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        # First turn: release picker immediately so the reply starts playing.
        release.set()
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        assert core.playing and picker.calls == 1
        # Block the picker for the "stop" utterance to verify playback is cut before pick() finishes.
        started.clear()
        release.clear()
        stops_before = t.stops
        await speak(t, ADULT, ms=600)
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert t.stops > stops_before  # reply stopped at once, even while picker is still running
        assert not core.playing
        release.set()
        await asyncio.sleep(0.2)
        assert picker.calls == 2
        if forwards:
            assert brain.calls == [(ADULT.identity, "first"), (picked.identity, "stop")]
            assert tts.said[-1] == "ok"
        else:
            assert brain.calls == [(ADULT.identity, "first")]
            assert tts.said[-1] == "I stopped listening, but a program is still running."
            assert not gate.window_open(ADULT.identity)
            assert not gate.window_open(picked.identity)

    run(drive(core, t, script))


class _DetailedPicker:
    accepts_defer = True

    def __init__(self, account: str, *, known_by: KnownBy, certain: bool, ceiling: Tier | None = None,
                 drops: bool = False, on_pick=None, too_short: bool = False):
        self._account = account
        self.known_by = known_by
        self.certain = certain
        self.ceiling = ceiling
        self.drop = drops
        self.too_short = too_short
        self._on_pick = on_pick
        self.calls = 0
        self.saw_defer: list[bool] = []
        self.commits = 0
        self.discards = 0

    async def pick(self, pcm: bytes, *, defer: bool = False) -> str:
        self.calls += 1
        self.saw_defer.append(defer)
        if self._on_pick is not None:
            self._on_pick()
        return self._account

    def commit_pick(self) -> None:
        self.commits += 1

    def discard_pick(self) -> None:
        self.discards += 1


class _RecordingFlagBrain(_PerPersonFlagBrain):
    accepts_known_by = True

    def __init__(self, flags: dict[str, tuple[bool, bool]]):
        super().__init__(flags)
        self.seen: list[tuple[str | None, str, KnownBy | None]] = []

    async def reply(self, text: str, history, access, **kwargs) -> str:
        self.seen.append((access.person, access.profile, kwargs.get("known_by")))
        return await super().reply(text, history, access)


@pytest.mark.parametrize("flags,picked,known_by,certain,ceiling,expected_person,expected_profile", [
    # Owner of running program says a short "stop" after keep_s: counts as single running program's owner, restricted.
    ({ADULT.identity: (False, True)}, GUEST, KnownBy("none", "too_short"), False, Tier.RESTRICTED, ADULT.identity, "unknown"),
    # Session carry-over on flagged room account: reaches core with known_by and downgraded picker ceiling.
    ({ADULT.identity: (False, True)}, ADULT, KnownBy("session", nearest=""), False, Tier.RESTRICTED, ADULT.identity, "unknown"),
    # Certain voice on flagged non-room account: reaches core with known_by and picker ceiling.
    ({TEEN.identity: (False, True)}, TEEN, KnownBy("voice"), True, Tier.RESTRICTED, TEEN.identity, "unknown"),
])
def test_stop_forwards_known_by_and_picker_ceiling_when_early_pick_passes(
    flags, picked, known_by, certain, ceiling, expected_person, expected_profile,
):
    brain = _RecordingFlagBrain(flags)
    picker = _DetailedPicker(picked.identity, known_by=known_by, certain=certain, ceiling=ceiling)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("room held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.calls == 1
        assert picker.saw_defer == [True]
        assert picker.commits == 1 and picker.discards == 0
        assert brain.calls == [(expected_person, "stop")]
        assert brain.seen == [(expected_person, expected_profile, known_by)]
        assert "Okay." not in tts.said
        assert ADULT.identity not in core._rest
        assert not gate.window_open(expected_person)
        assert not gate.window_open(ADULT.identity)

    run(drive(core, t, script))


@pytest.mark.parametrize("picked,known_by,certain,ceiling", [
    (TEEN, KnownBy("session", nearest=""), False, Tier.RESTRICTED),
    (TEEN, KnownBy("voice"), False, Tier.TEEN),
    (TEEN, KnownBy("name"), False, Tier.TEEN),
])
def test_unsure_stop_for_unflagged_room_speaker_closes_window_and_reports_still_running(picked, known_by, certain, ceiling):
    brain = _RecordingFlagBrain({TEEN.identity: (False, True)})
    picker = _DetailedPicker(picked.identity, known_by=known_by, certain=certain, ceiling=ceiling)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("room held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.calls == 1
        assert picker.saw_defer == [True]
        assert picker.commits == 0 and picker.discards == 1
        assert brain.calls == []
        assert tts.said == ["I stopped listening, but a program is still running."]
        assert not gate.window_open(ADULT.identity)
        assert ADULT.identity not in core._rest
        assert brain.closed == [ADULT.identity]
        assert not any(ev == "person" for ev, _ in events)
        assert ("turn", "window_closed") in events

    run(drive(core, t, script))


def test_short_stop_with_real_voice_picker_counts_as_single_program_owner_only():
    import numpy as np
    from onmysayso_voice.speakerid.picker import VoicePicker
    from onmysayso_voice.speakerid.policy import ProfileStore, Role

    store = ProfileStore()
    store.enroll("teen", Role.TEEN, [np.array([1.0, 0.0])])
    store.enroll("adult", Role.ADULT, [np.array([0.0, 1.0])])

    def make_picker():
        return VoicePicker(
            lambda x: np.array([1.0, 0.0]),
            store,
            {"teen": TEEN.identity, "adult": ADULT.identity},
            GUEST.identity,
        )

    # One program running (TEEN): a clip under 1 s (too_short) routes to TEEN with restricted rights.
    brain_one = _RecordingFlagBrain({TEEN.identity: (False, True)})
    tts_one = StubSynthesizer()
    t_one = FakeTransport()
    gate_one = WakeGate(mode="wake_word", idle_s=30.0)
    core_one = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts_one, brain=brain_one, guard_s=0,
                         wake_gate=gate_one, person_picker=make_picker())

    async def script_one():
        t_one.add_speaker(ADULT)
        t_one.add_speaker(TEEN)
        t_one.add_speaker(GUEST)
        await all_joined(core_one, 3)
        gate_one.open_window(GUEST.identity, 30.0)
        await speak_to_end(core_one, t_one, GUEST, ms=500)
        assert brain_one.calls == [(TEEN.identity, "stop")]
        assert brain_one.seen[0][1] == "unknown"
        assert brain_one.seen[0][2].how == "none" and brain_one.seen[0][2].why == "too_short"
        assert "Okay." not in tts_one.said

    run(drive(core_one, t_one, script_one))

    # Two programs running (ADULT and TEEN): a clip under 1 s does not guess who it is and says programs still run.
    brain_two = _RecordingFlagBrain({ADULT.identity: (False, True), TEEN.identity: (False, True)})
    tts_two = StubSynthesizer()
    t_two = FakeTransport()
    gate_two = WakeGate(mode="wake_word", idle_s=30.0)
    core_two = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts_two, brain=brain_two, guard_s=0,
                         wake_gate=gate_two, person_picker=make_picker())

    async def script_two():
        t_two.add_speaker(ADULT)
        t_two.add_speaker(TEEN)
        t_two.add_speaker(GUEST)
        await all_joined(core_two, 3)
        gate_two.open_window(GUEST.identity, 30.0)
        core_two._rest[GUEST.identity] = ("guest rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core_two, t_two, GUEST, ms=500)
        assert brain_two.calls == []
        assert tts_two.said == ["I stopped listening, but programs are still running."]
        assert not gate_two.window_open(GUEST.identity)
        assert GUEST.identity not in core_two._rest

    run(drive(core_two, t_two, script_two))


def test_short_stop_in_live_session_with_real_voice_picker():
    import numpy as np
    from onmysayso_voice.speakerid.picker import VoicePicker
    from onmysayso_voice.speakerid.policy import ProfileStore, Role

    store = ProfileStore()
    store.enroll("teen", Role.TEEN, [np.array([1.0, 0.0, 0.0])])
    store.enroll("adult", Role.ADULT, [np.array([0.0, 1.0, 0.0])])
    now = [100.0]
    vec = [np.array([1.0, 0.0, 0.0])]

    def make_picker():
        return VoicePicker(
            lambda x: vec[0],
            store,
            {"teen": TEEN.identity, "adult": ADULT.identity},
            GUEST.identity,
            clock=lambda: now[0],
        )

    async def establish_session(picker, who_vec, text_gate, transport):
        vec[0] = who_vec
        await speak(transport, GUEST, ms=1500)
        assert picker.known_by.how == "voice"
        now[0] += 30.0  # well within default keep_s=180

    # 1) Single program owned by TEEN, live TEEN session, 0.5 s "stop" -> forwards restricted and closes windows.
    brain_one = _RecordingFlagBrain({TEEN.identity: (False, True)})
    tts_one, t_one, gate_one, picker_one = StubSynthesizer(), FakeTransport(), WakeGate(mode="wake_word", idle_s=30.0), make_picker()
    core_one = VoiceCore(transcriber=StubTranscriber("librarian hello", "stop"), synthesizer=tts_one, brain=brain_one,
                         guard_s=0, wake_gate=gate_one, person_picker=picker_one)

    async def script_one():
        t_one.add_speaker(ADULT)
        t_one.add_speaker(TEEN)
        t_one.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        await establish_session(picker_one, np.array([1.0, 0.0, 0.0]), gate_one, t_one)
        gate_one.open_window(GUEST.identity, 30.0)
        brain_one.calls.clear()
        brain_one.seen.clear()
        await speak(t_one, GUEST, ms=500)
        assert picker_one.known_by.how == "session" and picker_one.too_short is True
        assert brain_one.calls == [(TEEN.identity, "stop")]
        assert brain_one.seen[0][1] == "unknown"
        assert not gate_one.window_open(GUEST.identity)
        assert not gate_one.window_open(TEEN.identity)
        assert "Okay." not in tts_one.said

    run(drive(core_one, t_one, script_one))

    # 2) Two programs running (ADULT and TEEN), live TEEN session, 0.5 s "stop" -> does not guess.
    brain_two = _RecordingFlagBrain({ADULT.identity: (False, True), TEEN.identity: (False, True)})
    tts_two, t_two, gate_two, picker_two = StubSynthesizer(), FakeTransport(), WakeGate(mode="wake_word", idle_s=30.0), make_picker()
    core_two = VoiceCore(transcriber=StubTranscriber("librarian hello", "stop"), synthesizer=tts_two, brain=brain_two,
                         guard_s=0, wake_gate=gate_two, person_picker=picker_two)

    async def script_two():
        t_two.add_speaker(ADULT)
        t_two.add_speaker(TEEN)
        t_two.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        await establish_session(picker_two, np.array([1.0, 0.0, 0.0]), gate_two, t_two)
        gate_two.open_window(GUEST.identity, 30.0)
        brain_two.calls.clear()
        await speak(t_two, GUEST, ms=500)
        assert picker_two.known_by.how == "session" and picker_two.too_short is True
        assert brain_two.calls == []
        assert tts_two.said[-1] == "I stopped listening, but programs are still running."
        assert not gate_two.window_open(GUEST.identity)

    run(drive(core_two, t_two, script_two))

    # 3) Single program owned by TEEN, live TEEN session, 1.5 s unclear stop (not too_short) -> stays closed.
    brain_long = _RecordingFlagBrain({TEEN.identity: (False, True)})
    tts_long, t_long, gate_long, picker_long = StubSynthesizer(), FakeTransport(), WakeGate(mode="wake_word", idle_s=30.0), make_picker()
    core_long = VoiceCore(transcriber=StubTranscriber("librarian hello", "stop"), synthesizer=tts_long, brain=brain_long,
                          guard_s=0, wake_gate=gate_long, person_picker=picker_long)

    async def script_long():
        t_long.add_speaker(ADULT)
        t_long.add_speaker(TEEN)
        t_long.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        await establish_session(picker_long, np.array([1.0, 0.0, 0.0]), gate_long, t_long)
        gate_long.open_window(GUEST.identity, 30.0)
        brain_long.calls.clear()
        vec[0] = np.array([0.2, 0.0, 0.98])  # cosine ~0.2 with TEEN -> below_threshold, stays in TEEN's session
        await speak(t_long, GUEST, ms=1500)
        assert picker_long.known_by.how == "session" and picker_long.too_short is False
        assert brain_long.calls == []
        assert tts_long.said[-1] == "I stopped listening, but a program is still running."
        assert not gate_long.window_open(GUEST.identity)

    run(drive(core_long, t_long, script_long))

    # 4) Single program owned by TEEN, live ADULT session, 0.5 s "stop" -> not TEEN's session, does not forward.
    brain_other = _RecordingFlagBrain({TEEN.identity: (False, True)})
    tts_other, t_other, gate_other, picker_other = StubSynthesizer(), FakeTransport(), WakeGate(mode="wake_word", idle_s=30.0), make_picker()
    core_other = VoiceCore(transcriber=StubTranscriber("librarian hello", "stop"), synthesizer=tts_other, brain=brain_other,
                           guard_s=0, wake_gate=gate_other, person_picker=picker_other)

    async def script_other():
        t_other.add_speaker(ADULT)
        t_other.add_speaker(TEEN)
        t_other.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        await establish_session(picker_other, np.array([0.0, 1.0, 0.0]), gate_other, t_other)
        gate_other.open_window(GUEST.identity, 30.0)
        brain_other.calls.clear()
        await speak(t_other, GUEST, ms=500)
        assert picker_other.known_by.how == "session" and picker_other.too_short is True
        assert brain_other.calls == []
        assert tts_other.said[-1] == "I stopped listening, but a program is still running."
        assert not gate_other.window_open(GUEST.identity)

    run(drive(core_other, t_other, script_other))


def test_detailed_picker_short_session_stop_only_matches_program_owner():
    for owner, picked, expect_forward in ((TEEN, TEEN, True), (TEEN, ADULT, False)):
        brain = _RecordingFlagBrain({owner.identity: (False, True)})
        picker = _DetailedPicker(picked.identity, known_by=KnownBy("session", nearest=""), certain=False,
                                 ceiling=Tier.RESTRICTED, too_short=True)
        t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
        core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                         wake_gate=gate, person_picker=picker)

        async def script(brain=brain, picker=picker, t=t, tts=tts, gate=gate, owner=owner, expect_forward=expect_forward):
            t.add_speaker(ADULT)
            t.add_speaker(TEEN)
            t.add_speaker(GUEST)
            await asyncio.sleep(0.05)
            gate.open_window(GUEST.identity, 30.0)
            await speak(t, GUEST)
            if expect_forward:
                assert brain.calls == [(owner.identity, "stop")]
                assert brain.seen[0][1] == "unknown"
            else:
                assert brain.calls == []
                assert tts.said == ["I stopped listening, but a program is still running."]
            assert not gate.window_open(GUEST.identity)
            assert not gate.window_open(owner.identity)

        run(drive(core, t, script))


@pytest.mark.parametrize("flags,picked", [
    ({ADULT.identity: (False, True)}, TEEN),
    ({TEEN.identity: (False, True)}, TEEN),
])
def test_picker_without_known_by_fails_closed_on_stop(flags, picked):
    brain = _RecordingFlagBrain(flags)
    picker = _ScriptPicker(picked.identity, known_by=None, certain=False)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("room held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert brain.calls == []
        assert tts.said == ["I stopped listening, but a program is still running."]
        assert not gate.window_open(ADULT.identity)
        assert ADULT.identity not in core._rest

    run(drive(core, t, script))


def test_unsure_pick_for_unflagged_speaker_while_room_flagged_reports_still_running():
    brain = _RecordingFlagBrain({ADULT.identity: (False, True)})
    picker = _DetailedPicker(TEEN.identity, known_by=KnownBy("session", nearest=""), certain=False, ceiling=Tier.RESTRICTED)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("room held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.saw_defer == [True]
        assert picker.commits == 0 and picker.discards == 1
        assert brain.calls == []
        assert tts.said == ["I stopped listening, but a program is still running."]
        assert not gate.window_open(ADULT.identity)
        assert ADULT.identity not in core._rest

    run(drive(core, t, script))


def test_closing_stop_defers_and_discards_picker_without_handover_or_person_event():
    brain = _PerPersonFlagBrain({TEEN.identity: (False, True)})
    picker = _DetailedPicker(ADULT.identity, known_by=KnownBy("voice"), certain=True)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0)
        await speak(t, ADULT)
        assert picker.saw_defer == [True]
        assert picker.commits == 0 and picker.discards == 1
        assert not any(ev == "person" for ev, _ in events)
        assert brain.calls == []
        assert tts.said == ["I stopped listening, but a program is still running."]
        assert ("turn", "window_closed") in events

    run(drive(core, t, script))


@pytest.mark.parametrize("utterance,flags,expect_defer", [
    ("stop", {TEEN.identity: (False, True)}, True),
    ("hello", {TEEN.identity: (False, True)}, False),
])
def test_drop_on_stop_or_normal_turn_does_not_hand_over_or_steal_bare_wake(utterance, flags, expect_defer):
    brain = _PerPersonFlagBrain(flags)
    picker = _DetailedPicker(GUEST.identity, known_by=KnownBy("none", "not_alike"), certain=False, drops=True)
    t = FakeTransport()
    tts = StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber(utterance), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0, woke=True)
        core._rest[ADULT.identity] = ("held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert picker.calls == 1
        assert picker.saw_defer == [expect_defer]
        assert picker.commits == 0 and picker.discards == (1 if expect_defer else 0)
        assert brain.calls == []
        assert tts.said == []
        assert ("turn", "no_wake") in events
        assert ADULT.identity not in gate._after_bare_wake
        assert GUEST.identity not in gate._after_bare_wake
        if expect_defer:
            assert not gate.window_open(ADULT.identity)
            assert ADULT.identity not in core._rest
        else:
            assert gate.window_open(ADULT.identity)
            assert ADULT.identity in core._rest
        assert not gate.window_open(GUEST.identity)
        assert not any(ev == "person" for ev, _ in events)

    run(drive(core, t, script))


def test_engaged_stop_runs_admit_before_picker():
    import time

    seen_followups: list[int] = []
    brain = _PerPersonFlagBrain({ADULT.identity: (True, False)})
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    picker = _DetailedPicker(
        GUEST.identity,
        known_by=KnownBy("none", "not_alike"),
        certain=False,
        drops=True,
        on_pick=lambda: seen_followups.append(gate.counts["followups"]),
    )
    t = FakeTransport()
    tts = StubSynthesizer()
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(TEEN)
        t.add_speaker(GUEST)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0, woke=True)
        core._engaged = (ADULT.identity, time.monotonic() + 30.0)
        await speak(t, ADULT)
        assert picker.calls == 1
        assert picker.saw_defer == [False]
        assert seen_followups == [1]
        assert ADULT.identity not in gate._after_bare_wake
        assert ("turn", "no_wake") in events

    run(drive(core, t, script))



@pytest.mark.parametrize("flags,picked,forwards", [
    ({}, TEEN, True),  # nothing runs for anybody: it is about what plays here
    ({TEEN.identity: (False, True)}, GUEST, True),
    ({TEEN.identity: (False, True), ADULT.identity: (False, True)}, GUEST, True),
    ({TEEN.identity: (False, True), ADULT.identity: (False, True)}, TEEN, False),  # it would end a program of somebody we only guess
])
def test_a_stop_too_short_to_know_whose_it_is_still_stops_what_plays_in_the_room(flags, picked, forwards):
    brain = _PerPersonFlagBrain(flags)
    brain.plays_here = lambda: True
    picker = _DetailedPicker(picked.identity, known_by=KnownBy("none", why="too_short"), certain=False, ceiling=Tier.RESTRICTED)
    t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("okay stop"), synthesizer=tts, brain=brain, guard_s=0, wake_gate=gate, person_picker=picker)

    async def script():
        for s in (ADULT, TEEN, GUEST):
            t.add_speaker(s)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0)
        await speak(t, ADULT)
        assert [text for _, text in brain.calls] == (["okay stop"] if forwards else [])
        assert not gate.window_open(ADULT.identity)

    run(drive(core, t, script))


def test_it_says_when_somebody_speaks_and_when_they_have_finished():
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=StubSynthesizer(), brain=StubBrain("ok"), guard_s=0)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.05)
        for piece in (*[pcm(20, 20)] * 10, *[pcm(20, 8000)] * 30, *[pcm(20, 20)] * 45):  # as a microphone gives it
            t.feed(ADULT.identity, piece)
        await asyncio.sleep(0.05)

    run(drive(core, t, script))
    assert [d for ev, d in events if ev == "hearing"] == ["start", "end"]
    assert events.index(("hearing", "end")) < events.index(("turn", "start"))
    assert not core.hears(ADULT.identity)


@pytest.mark.parametrize("text,expected", [
    ("stop", True),
    ("pause", True),
    ("stop the music", True),
    ("pause the music", True),
    ("stop it", True),
    ("stop playing", True),
    ("please pause my audiobook!", True),
    ("okay, stop the song, thanks", True),
    ("stop the music and turn off the lights", False),
    ("stop listening", False),
    ("play music", False),
])
def test_asks_stop_or_pause_uses_shared_plain_pattern(text, expected):
    assert asks_stop_or_pause(text) is expected
    assert (PLAIN_STOP_PAUSE.pattern.startswith("(stop|pause)"))


@pytest.mark.parametrize("phrase,forwards", [
    ("stop the music", True),
    ("pause the music", True),
    ("stop it", True),
    ("stop playing", True),
    ("stop the music and turn off the lights", False),
    ("turn off the lights", False),
])
def test_while_playing_plain_stop_or_pause_phrases_pass_for_anybody(phrase, forwards):
    brain = _RecordingFlagBrain({})
    brain.plays_here = lambda: True
    picker = _DetailedPicker(GUEST.identity, known_by=KnownBy("none", why="not_alike"), certain=False,
                             ceiling=Tier.RESTRICTED, drops=True)
    t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber(phrase), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        for s in (ADULT, TEEN, GUEST):
            t.add_speaker(s)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0)
        await speak(t, ADULT)
        assert [text for _, text in brain.calls] == ([phrase] if forwards else [])
        if forwards:
            assert brain.seen[0][1] == "unknown"
        else:
            assert ("turn", "no_wake") in events

    run(drive(core, t, script))


@pytest.mark.parametrize("here", [False, True])
@pytest.mark.parametrize("known_by,picked,picker_too_short", [
    (KnownBy("session", ""), ADULT, True),
])
def test_short_stop_while_playing_still_ends_single_running_program(here, known_by, picked, picker_too_short):
    brain = _RecordingFlagBrain({ADULT.identity: (False, True)})
    if here:
        brain.plays_here = lambda: True
    picker = _DetailedPicker(picked.identity, known_by=known_by, certain=False,
                             ceiling=Tier.RESTRICTED, drops=True, too_short=picker_too_short)
    t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        for s in (ADULT, TEEN, GUEST):
            t.add_speaker(s)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert brain.calls == [(ADULT.identity, "stop")]
        assert brain.seen[0][1] == "unknown"
        assert picker.discards == 1 and picker.commits == 0
        assert ADULT.identity not in core._rest
        assert not gate.window_open(ADULT.identity)

    run(drive(core, t, script))


def test_short_stop_while_playing_with_two_programs_does_not_guess():
    brain = _RecordingFlagBrain({ADULT.identity: (False, True), TEEN.identity: (False, True)})
    picker = _DetailedPicker(GUEST.identity, known_by=KnownBy("none", "too_short"), certain=False,
                             ceiling=Tier.RESTRICTED, drops=True)
    t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)
    events: list[tuple[str, str]] = []
    core._on_event = lambda ev, detail: events.append((ev, detail))

    async def script():
        for s in (ADULT, TEEN, GUEST):
            t.add_speaker(s)
        await all_joined(core, 3)
        gate.open_window(ADULT.identity, 30.0)
        core._rest[ADULT.identity] = ("held rest", float("inf"), False, Cap.NONE, True, False)
        await speak_to_end(core, t, ADULT)
        assert brain.calls == []
        assert ADULT.identity not in core._rest
        assert not gate.window_open(ADULT.identity)
        assert ("turn", "no_wake") in events

    run(drive(core, t, script))


@pytest.mark.parametrize("here", [False, True])
def test_somebody_elses_short_stop_while_playing_does_not_end_the_program(here):
    brain = _RecordingFlagBrain({ADULT.identity: (False, True)})
    if here:
        brain.plays_here = lambda: True
    picker = _DetailedPicker(GUEST.identity, known_by=KnownBy("none", "too_short"), certain=False,
                             ceiling=Tier.RESTRICTED, drops=True)
    t, tts, gate = FakeTransport(), StubSynthesizer(), WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0,
                     wake_gate=gate, person_picker=picker)

    async def script():
        for s in (ADULT, TEEN, GUEST):
            t.add_speaker(s)
        await asyncio.sleep(0.05)
        gate.open_window(ADULT.identity, 30.0)
        await speak(t, ADULT)
        # With our own music on, the word goes on to stop the music, as an unknown voice; without it, nothing hears it.
        assert len(brain.calls) == (1 if here else 0)
        assert all(voice == "unknown" for _, voice, *_ in brain.seen)

    run(drive(core, t, script))


@pytest.mark.parametrize("phrases,text,expected_text,expected_kind", [
    (("librarian", "hey librarian"), "Librarians are nice people", "Librarians are nice people", "followup"),
    (("librarian", "hey librarian"), "Librarian's book is on the table", "Librarian's book is on the table", "followup"),
    (("librarian", "hey librarian"), "Librarians' books are heavy", "Librarians' books are heavy", "followup"),
    (("librarian", "hey librarian"), "Librarien, what time is it", "Librarien, what time is it", "followup"),
    (("librarian", "hey librarian"), "Hey, librarian, what time is it", "Hey, librarian, what time is it", "followup"),
    (("librarian", "hey librarian"), "um librarian what time is it", "um librarian what time is it", "followup"),
    (("say so",), "SaySo, what time is it", "what time is it", "wake"),
    (("say so",), "SaySo's, what time is it", "SaySo's, what time is it", "followup"),
    (("say so",), "SaySos, what time is it", "SaySos, what time is it", "followup"),
    (("say so",), "Say, so, what time is it", "Say, so, what time is it", "followup"),
    (("hey say so",), "Hey sayso, what time is it", "what time is it", "wake"),
    (("hey say so",), "Heysay so, what time is it", "what time is it", "wake"),
    (("hey say so",), "Heysayso, what time is it", "Heysayso, what time is it", "followup"),
    (("librarian", "hey librarian"), "Librarian, what time is it", "what time is it", "wake"),
    (("librarian", "hey librarian"), "Hey librarian, what time is it", "what time is it", "wake"),
    (("librarian", "hey librarian"), "Librarian", "Librarian", "wake"),
    (("librarian", "hey librarian"), "turn on the office light", "turn on the office light", "followup"),
])
def test_always_mode_strips_only_exact_leading_phrase_and_sets_turn_source(phrases, text, expected_text, expected_kind):
    gate = WakeGate(TranscriptWakeDetector(phrases), mode="always")
    decision = gate.admit("a", text, b"")
    assert (decision.action, decision.text, decision.kind) == ("pass", expected_text, expected_kind)


def test_always_mode_forwards_turn_source_through_voice_core():
    seen: list[tuple[str, str | None]] = []

    class SourceBrain(StubBrain):
        accepts_turn_source = True

        async def reply(self, text, history, access, *, turn_source=None):
            seen.append((text, turn_source))
            return "ok"

    t, _, _, core = build("Librarians are nice people", "Librarian, what time is it", "turn on the office light",
                          brain=SourceBrain("ok"), mode="always")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)

    run(drive(core, t, script))
    assert seen == [
        ("Librarians are nice people", "followup"),
        ("what time is it", "wake"),
        ("turn on the office light", "followup"),
    ]
