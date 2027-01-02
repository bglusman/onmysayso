"""The transport boundary, the segmenter, the access rule and the core, driven through the in-memory FakeTransport.
Audio is synthetic and seeded; nothing here opens a socket or a device."""

import array
import asyncio
import logging
import os
import json
import random
import time
import wave

import pytest

from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Decision, Role, Tier
from onmysayso_voice.transport import (
    BargeIn, EnergyVad, MuteWhilePlaying, Segmenter, Speaker, TranscriptWakeDetector, VoiceCore, WakeGate, access_for,
    ceiling_for, count_real_words,
)
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber, run_simulated
from onmysayso_voice.transport import core as transport_core
from onmysayso_voice.transport.child_training import ChildTraining
from onmysayso_voice.transport.core import UNTOLD_FAILED, UNTOLD_RESULT, WAITING_TEXT, _company, _SpeakerState, spoken_times
from onmysayso_voice.transport.raw_audio import CallAudioLog, RawAudioCapture, last_sound
from onmysayso_voice.transport.segment import LEAD_MS
from onmysayso_voice.transport.types import TransportCapabilities, TurnCheck

SEED = 20261217
ADULT, CHILD = Speaker("acct-adult", Tier.ADULT), Speaker("acct-child", Tier.RESTRICTED)


def test_turn_telemetry_records_success_and_failure(caplog):
    caplog.set_level(logging.INFO, logger="onmysayso_voice.transport")
    voice = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=StubSynthesizer(), brain=StubBrain())
    run(voice._turn(FakeTransport(), ADULT, LOUD(600)))
    records = [json.loads(r.getMessage().split("voice_turn ", 1)[1])
               for r in caplog.records if r.getMessage().startswith("voice_turn ")]
    assert records[-1]["outcome"] == "heard"
    stamps = records[-1]["timestamps_ms"]
    assert stamps["stt_start"] <= stamps["stt_end"] <= stamps["brain_start"]
    assert stamps["tts_start"] <= stamps["tts_first_audio"] <= stamps["tts_first_queued"]

    class Broken:
        async def transcribe(self, pcm):
            raise RuntimeError("synthetic failure")

    voice._stt = Broken()
    with pytest.raises(RuntimeError):
        run(voice._turn(FakeTransport(), ADULT, LOUD(600)))
    record = json.loads([r.getMessage() for r in caplog.records if r.getMessage().startswith("voice_turn ")][-1]
                        .split("voice_turn ", 1)[1])
    assert record["outcome"] == "error" and record["heard"] is False


def pcm(ms: int, amp: int, seed: int = SEED) -> bytes:
    rnd = random.Random(seed)
    n = 16 * ms
    return array.array("h", (rnd.randint(-amp, amp) for _ in range(n))).tobytes()


LOUD, QUIET = lambda ms: pcm(ms, 8000), lambda ms: pcm(ms, 20)


def run(coro):
    return run_simulated(asyncio.wait_for(coro, 10))


# ---------------------------------------------------------------------------------------------- Speaker

def test_a_speaker_needs_an_identity_and_a_tier():
    with pytest.raises(ValueError):
        Speaker("  ", Tier.ADULT)
    with pytest.raises(TypeError):
        Speaker("a", None)  # type: ignore[arg-type]  # no defaulted ceiling
    with pytest.raises(TypeError):
        Speaker("a", 2)  # type: ignore[arg-type]  # a bare int is not a Tier


# ---------------------------------------------------------------------------------------------- access

def test_ceiling_is_the_directory_role_and_unknown_is_restricted():
    d = ParticipantDirectory({"@a:x": ("a", Role.ADULT), "@t:x": ("t", Role.TEEN), "@kiosk:x": ("k", Role.ADULT)},
                             shared=frozenset({"@kiosk:x"}))
    assert ceiling_for("@a:x", d) == Tier.ADULT
    assert ceiling_for("@t:x", d) == Tier.TEEN
    assert ceiling_for("@guest:x", d) == Tier.RESTRICTED
    assert ceiling_for("@kiosk:x", d) == Tier.RESTRICTED  # a shared device needs a voice to rise, which it cannot


def test_a_voice_can_lower_the_ceiling_and_never_raise_it():
    child_voice = Decision(None, Tier.RESTRICTED, 0.9, 0.5, "ok")
    adult_voice = Decision("mum", Tier.ADULT, 0.9, 0.5, "ok")
    assert access_for(Tier.ADULT, child_voice).profile == "unknown"
    assert access_for(Tier.ADULT, child_voice).basis == "voice_lower"
    assert access_for(Tier.RESTRICTED, adult_voice).profile == "unknown"  # a guest account stays unknown
    assert access_for(Tier.TEEN, adult_voice).profile == "teen"
    assert access_for(Tier.ADULT, None).profile == "adult"


def test_a_room_turn_never_holds_a_high_harm_capability():
    a = access_for(Tier.ADULT, None)
    assert a.device_profile == DeviceProfile.SHARED
    assert a.caps == PROFILES["adult"] & DeviceProfile.SHARED.ceiling
    assert not a.caps & (PROFILES["adult"] & ~DeviceProfile.SHARED.ceiling)


# ---------------------------------------------------------------------------------------------- segmenter

def segs(*chunks: bytes) -> list[bytes]:
    s, out = Segmenter(EnergyVad()), []
    for c in chunks:
        out += s.push(c)
    return out


def test_speech_then_silence_makes_one_utterance_trimmed_of_the_hang():
    out = segs(QUIET(300), LOUD(600), QUIET(900))
    assert len(out) == 1
    assert 600 * 32 <= len(out[0]) <= (600 + LEAD_MS) * 32  # speech plus at most the lead-in, no trailing silence


def test_two_phrases_are_two_utterances_and_a_click_is_none():
    assert len(segs(LOUD(500), QUIET(900), LOUD(500), QUIET(900))) == 2
    assert segs(QUIET(100), LOUD(60), QUIET(900)) == []  # shorter than min_ms


def test_chunk_size_does_not_change_the_result():
    audio = QUIET(300) + LOUD(600) + QUIET(900)
    whole = segs(audio)
    odd = segs(*[audio[i:i + 777] for i in range(0, len(audio), 777)])  # not frame aligned
    assert whole == odd


def test_a_first_word_the_detector_notices_late_is_kept():
    class Late:
        """Notices speech 390 ms after it began, as Silero does with a quiet voice."""
        def __init__(self):
            self.loud = 0

        def is_speech(self, frame):
            self.loud = self.loud + 1 if EnergyVad().is_speech(frame) else 0
            return self.loud > 13

    out = Segmenter(Late()).push(QUIET(900) + LOUD(900) + QUIET(900))
    assert len(out) == 1 and len(out[0]) >= len(LOUD(900))


def test_max_length_cuts_a_never_ending_utterance():
    s = Segmenter(EnergyVad(), max_s=1.0)
    assert len(s.push(LOUD(2500))) >= 2


def test_flush_returns_the_utterance_in_progress():
    s = Segmenter(EnergyVad())
    assert s.push(LOUD(500)) == [] and s.speaking
    assert s.flush() is not None and not s.speaking


# ---------------------------------------------------------------------------------------------- core

def make(brain=None, stt=None, policy=None, voice_id=None, play_seconds=0.0, chunks=1, **voice_options):
    t = FakeTransport(play_seconds)
    brain = brain or StubBrain("hello there")
    stt = stt or StubTranscriber("what time is it")
    tts = StubSynthesizer(chunks)
    return t, brain, stt, tts, VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, policy=policy, voice_id=voice_id,
                                         guard_s=0, **voice_options)


async def speak(t: FakeTransport, who: Speaker, ms: int = 600) -> None:
    t.feed(who.identity, QUIET(300) + LOUD(ms) + QUIET(900))
    await asyncio.sleep(0.05)


async def drive(core, t, script):
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


FAINT = lambda ms: pcm(ms, 900)  # noise that passes the test's speech detector, below the level of clear speech


@pytest.mark.parametrize("text, sound, answered", [
    ("Thank you.", FAINT, False), ("Bye-bye.", FAINT, False), ("Thank you.", LOUD, True),
    ("Yes.", FAINT, True), ("Turn it off.", FAINT, True), ("\u0421\u043f\u0430\u0441\u0438\u0431\u043e", FAINT, True)])
def test_a_phrase_invented_from_noise_is_not_answered_and_one_really_said_is(text, sound, answered):
    t, brain, stt, _, core = make(stt=StubTranscriber(text))

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + sound(600) + QUIET(900))
        await asyncio.sleep(0.05)

    run(drive(core, t, script))
    assert len(stt.heard) == 1 and [a[0] for a in brain.asked] == ([text] if answered else [])


@pytest.mark.parametrize("text, sound, hints_used, answered", [
    ("Nori, Bramble, Kitchen, Bramblewood, Quokka Club, Pumpernickel.", LOUD, True, False),
    ("Nori, Bramble, Nori, Bramble, Nori, Bramble.", LOUD, True, False),
    ("Nori, Bramble, Nori, Bramble.", LOUD, True, True),
    ("Nori, Bramble, Kitchen, Bramblewood, Quokka Club, Pumpernickel.", LOUD, False, True),
    ("Pumpernickel.", FAINT, True, True),
    ("Pumpernickel.", LOUD, True, True),
])
def test_hallucinated_hint_list_never_reaches_brain_log_or_child_training(text, sound, hints_used, answered, caplog):
    from onmysayso_voice.transport.careful_stt import TranscriptResult

    class HintStub(StubTranscriber):
        hints = ("Nori", "Bramble", "Kitchen", "Bramblewood", "Quokka Club", "Pumpernickel")

        async def transcribe_with_hints(self, pcm: bytes) -> TranscriptResult:
            heard = await self.transcribe(pcm)
            return TranscriptResult(heard, hints_used=hints_used, hints=self.hints if hints_used else ())

    stub = HintStub(text)
    seen_training: list[str] = []
    t, brain, stt, _, core = make(stt=stub)
    core._child_training = type(  # type: ignore[assignment]
        "FakeTraining",
        (),
        {
            "handle": lambda _self, _who, _ceil, heard, _utt: (seen_training.append(heard), None)[1],
            "reset_if_owner": lambda _self, _who: None,
        },
    )()

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + sound(600) + QUIET(900))
        await asyncio.sleep(0.05)

    with caplog.at_level("INFO"):
        run(drive(core, t, script))
    expected = [text] if answered else []
    assert len(stt.heard) == 1
    assert [a[0] for a in brain.asked] == expected
    assert seen_training == ([text] if answered else [""])
    for word in HintStub.hints:
        assert word not in caplog.text


def test_one_turn_goes_through_every_stage_and_is_played():
    t, brain, stt, tts, core = make(chunks=2)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert len(stt.heard) == 1
    assert brain.asked[0][0] == "what time is it" and brain.asked[0][2].profile == "adult"
    assert tts.said == ["hello there"]
    assert t.played == [(bytes([1]) * 8, 24_000), (bytes([2]) * 8, 24_000)]
    assert t.joined and t.left and t.stops >= 1  # lifecycle: join first, then stop and leave at the end


def test_game_silence_starts_after_reply_playout_and_cancels_on_speech():
    class GameBrain(StubBrain):
        def __init__(self):
            super().__init__("Your serve.")
            self.timeouts = []

        async def game_timeout(self, identity):
            self.timeouts.append(identity)
            return "Fault, hesitation."

    async def scenario():
        brain = GameBrain()
        transport = FakeTransport(play_seconds=0.08)
        tts = StubSynthesizer()
        core = VoiceCore(transcriber=StubTranscriber("start", "next"), synthesizer=tts,
                         brain=brain, guard_s=0, game_timeout_s=0.04)
        turn = asyncio.create_task(core._turn(transport, ADULT, LOUD(600)))
        await asyncio.sleep(0.055)
        assert brain.timeouts == []  # countdown must wait for drain
        await turn
        await asyncio.sleep(0.055)
        assert brain.timeouts == [ADULT.identity]
        assert "Fault, hesitation." in tts.said
        core._cancel_game_timer()  # the VAD speech-onset path calls this before the next turn
        await asyncio.sleep(0.06)
        assert brain.timeouts == [ADULT.identity]

    run(scenario())


def test_speech_does_not_cancel_an_umpire_announcement_already_playing():
    class GameBrain(StubBrain):
        async def game_timeout(self, identity):
            return "Fault, hesitation."

    async def scenario():
        transport = FakeTransport(play_seconds=0.15)
        tts = StubSynthesizer()
        core = VoiceCore(transcriber=StubTranscriber("start"), synthesizer=tts, brain=GameBrain("Go."),
                         guard_s=0, game_timeout_s=0.02)
        core._arm_game_timer(transport, ADULT.identity)
        await asyncio.sleep(0.06)  # the countdown has fired and the announcement is playing
        core._cancel_game_timer()  # speech onset: playback is the barge-in policy's business
        await asyncio.sleep(0.2)
        assert "Fault, hesitation." in tts.said
        core._cancel_game_timer(force=True)

    run(scenario())


def test_empty_noise_from_another_speaker_keeps_the_players_countdown():
    async def scenario():
        core = VoiceCore(transcriber=StubTranscriber(""), synthesizer=StubSynthesizer(), brain=StubBrain("x"),
                         guard_s=0, game_timeout_s=5)
        core._brain.game_timeout = lambda identity: ""
        transport = FakeTransport()
        core._arm_game_timer(transport, ADULT.identity)
        await core._turn(transport, CHILD, LOUD(300))  # transcribes to nothing
        assert core._game_timer_identity == ADULT.identity
        core._cancel_game_timer(force=True)

    run(scenario())


def test_raw_call_log_contains_incoming_and_assistant_audio(tmp_path):
    t, brain, stt, tts, core = make(chunks=2, raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    incoming = QUIET(300) + LOUD(600) + QUIET(900)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, incoming)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert {event["event"] for event in events} >= {"microphone_start", "microphone_end", "reply_start", "reply_drained"}
    incoming_path = call / next(event["file"] for event in events if event["event"] == "microphone_start")
    with wave.open(str(incoming_path)) as recorded:
        assert recorded.getframerate() == 16000
        assert recorded.readframes(recorded.getnframes()) == incoming
    with wave.open(str(call / events[0]["reply_file"])) as recorded:
        assert recorded.getframerate() == 24000
        assert recorded.readframes(recorded.getnframes()) == b"".join(chunk for chunk, _ in t.played)


def test_call_recording_requires_one_consented_adult_account(tmp_path):
    t, _, _, _, core = make(raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)

    async def script():
        t.add_speaker(CHILD)
        t.feed(CHILD.identity, QUIET(300) + LOUD(600) + QUIET(900))
        t.end_speaker(CHILD.identity)
        await asyncio.sleep(0.1)
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert list(tmp_path.iterdir()) == []


def test_everyone_in_the_call_is_recorded_when_that_is_asked_for(tmp_path):
    t, _, _, _, core = make(raw_audio_dir=str(tmp_path), raw_audio_account="*")

    async def script():
        for who in (ADULT, CHILD):
            t.add_speaker(who)
            await speak(t, who)
        for who in (ADULT, CHILD):
            t.end_speaker(who.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert not core.recording_stopped
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    mics = {e["identity"]: call / e["file"] for e in events if e["event"] == "microphone_start"}
    assert set(mics) == {ADULT.identity, CHILD.identity}
    for path in mics.values():
        with wave.open(str(path)) as recorded:
            assert any(recorded.readframes(recorded.getnframes()))


def test_recording_stops_when_another_account_joins(tmp_path):
    t, _, _, _, core = make(raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    other = Speaker("other-adult", Tier.ADULT)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        t.add_speaker(other)
        await asyncio.sleep(0.1)
        assert core._recording_stopped
        await speak(t, ADULT)
        await speak(t, other)
        t.end_speaker(ADULT.identity)
        t.end_speaker(other.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert [e["identity"] for e in events if e["event"] == "microphone_start"] == [ADULT.identity]
    assert len([e for e in events if e["event"] == "reply_start"]) <= 1


def test_blank_recording_account_never_creates_files(tmp_path):
    t, _, _, _, core = make(raw_audio_dir=str(tmp_path), raw_audio_account="   ")

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert list(tmp_path.iterdir()) == []


def test_parent_guided_child_training_records_attempt_and_correction(tmp_path):
    call = CallAudioLog(str(tmp_path), 24000)
    training = ChildTraining(call)
    assert "Which child" in training.handle("parent", Tier.ADULT, "start child training", b"")
    assert "Did I hear alex" in training.handle("parent", Tier.ADULT, "Alex", b"")
    assert "Can you say your name" in training.handle("parent", Tier.ADULT, "yes", b"")
    assert "I heard seven" in training.handle("parent", Tier.ADULT, "seven", LOUD(500))
    assert "what you think" in training.handle("parent", Tier.ADULT, "no", b"")
    assert "Can you say, stop" in training.handle("parent", Tier.ADULT, "Alex", b"")
    assert training.handle("parent", Tier.ADULT, "stop child training", b"") == "Child training stopped."
    call.close()
    events = [json.loads(line) for line in (call.path / "events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events].count("training_attempt") == 1
    attempt = next(event for event in events if event["event"] == "training_attempt")
    with wave.open(str(call.path / attempt["file"])) as recorded:
        assert recorded.readframes(recorded.getnframes()) == LOUD(500)
    assert next(event for event in events if event["event"] == "training_correction")["parent_words"] == "Alex"


def test_child_training_voice_turns_do_not_reach_normal_brain(tmp_path):
    stt = StubTranscriber("start child training", "Alex", "yes", "seven")
    t, brain, _, _, core = make(stt=stt, raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)

    async def script():
        t.add_speaker(ADULT)
        for _ in range(4):
            await speak(t, ADULT)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert len(stt.heard) == 4
    assert brain.asked == []
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "training_attempt" and event["transcript"] == "seven" for event in events)


def test_the_ceiling_not_the_words_sets_the_access():
    t, brain, _, _, core = make(stt=StubTranscriber("unlock the front door", "hi"))

    async def script():
        t.add_speaker(CHILD)
        await speak(t, CHILD)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked[0][2].profile == "unknown"


def test_a_voice_result_lowers_the_turn_before_the_brain():
    class Voice:
        async def identify(self, pcm_):
            return Decision(None, Tier.RESTRICTED, 0.9, 0.5, "ok")

    t, brain, _, _, core = make(voice_id=Voice())

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked[0][2].profile == "unknown" and brain.asked[0][2].basis == "voice_lower"


def test_two_speakers_are_served_separately_with_their_own_access_and_history():
    t, brain, _, tts, core = make(stt=StubTranscriber("adult question", "child question"))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        await speak(t, CHILD)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    by_text = {a[0]: a for a in brain.asked}
    assert by_text["adult question"][2].profile == "adult"
    assert by_text["child question"][2].profile == "unknown"
    assert by_text["child question"][1] == []  # the adult's turn is not in the child's history


def test_history_is_kept_per_speaker_and_bounded():
    t, brain, _, _, core = make(stt=StubTranscriber(*[f"q{i}" for i in range(6)]))

    async def script():
        t.add_speaker(ADULT)
        for _ in range(6):
            await speak(t, ADULT)
            await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert len(brain.asked) == 6
    assert brain.asked[1][1] == [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "hello there"}]
    assert max(len(a[1]) for a in brain.asked) == 6


def test_silence_and_an_empty_transcript_make_no_turn():
    t, brain, _, tts, core = make(stt=StubTranscriber(""))

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(2000))
        await speak(t, ADULT)  # transcribed as nothing
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked == [] and tts.said == [] and t.played == []


def test_mute_while_playing_drops_audio_heard_during_the_reply():
    t, brain, stt, _, core = make(stt=StubTranscriber("first", "echo of the reply"), play_seconds=0.4)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)  # reply starts playing (0.4 s)
        assert core.playing
        await speak(t, ADULT)  # the echo arrives while it plays
        await asyncio.sleep(0.6)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]
    assert len(stt.heard) == 1


def test_a_barge_in_policy_cuts_playback_and_hears_the_interruption():
    class Barge(MuteWhilePlaying):
        def listen(self, speaker, *, playing):
            return True

        def barge_in(self, speaker, *, playing, speaking, **_):
            return speaking

    t, brain, _, _, core = make(stt=StubTranscriber("first", "stop"), policy=Barge(), play_seconds=5.0, chunks=3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        stops = t.stops
        await speak(t, ADULT)
        await asyncio.sleep(0.2)
        assert t.stops > stops

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "stop"]
    assert len(t.played) == 6 and t.drains == 2  # each reply queued its 3 chunks, then was cut while it was being heard


def test_a_failing_service_ends_that_turn_only_and_is_logged_without_content(caplog):
    class Boom:
        async def reply(self, text, history, access):
            if text == "secret words":
                raise RuntimeError("secret words leaked")
            return "fine"

    t, _, _, _, core = make(brain=Boom(), stt=StubTranscriber("secret words", "next"))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)

    with caplog.at_level(logging.INFO, logger="onmysayso_voice.transport"):
        run(drive(core, t, script))
    assert len(t.played) == 1  # the second turn still worked
    assert "RuntimeError" in caplog.text and "secret words" not in caplog.text


def test_leaving_stops_playback_and_cancels_running_speakers():
    t, _, _, _, core = make(play_seconds=30.0)

    async def go():
        task = asyncio.create_task(core.run(t))
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        t.close()  # the call ends mid-reply
        await task

    run(go())
    assert t.stops >= 1 and t.left


def test_the_reply_is_queued_chunk_by_chunk_and_drained_once_at_the_end():
    order = []

    class Spy(FakeTransport):
        async def play(self, pcm_, sample_rate):
            order.append("play")
            await super().play(pcm_, sample_rate)

        async def drain(self):
            order.append("drain")
            await super().drain()

    t = Spy()
    core = VoiceCore(transcriber=StubTranscriber("hi"), synthesizer=StubSynthesizer(3), brain=StubBrain("yo"), guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert order == ["play", "play", "play", "drain"]  # never drained between chunks


def test_one_reply_voice_two_replies_never_interleave():
    order = []

    class Spy(FakeTransport):
        async def play(self, pcm_, sample_rate):
            order.append("play")
            await asyncio.sleep(0)  # a real transport yields here
            await super().play(pcm_, sample_rate)

        async def drain(self):
            order.append("drain")
            await asyncio.sleep(0.05)

    t = Spy()
    core = VoiceCore(transcriber=StubTranscriber("one", "two"), synthesizer=StubSynthesizer(2), brain=StubBrain("yo"), guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        t.feed(CHILD.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await asyncio.sleep(0.5)

    run(drive(core, t, script))
    assert order == ["play", "play", "drain"] * 2  # the second reply waited for the first to be heard


def test_speech_still_going_when_the_stream_ends_is_a_turn():
    t, brain, _, _, core = make()

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600))  # no trailing silence: the speaker left mid-word
        await asyncio.sleep(0.05)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what time is it"]


def test_utterances_beyond_the_queue_are_dropped_and_said_so(caplog):
    from onmysayso_voice.transport import core as core_mod

    class Slow(StubTranscriber):
        async def transcribe(self, pcm_):
            await asyncio.sleep(0.3)
            return await super().transcribe(pcm_)

    t, brain, _, _, core = make(stt=Slow(*[f"q{i}" for i in range(20)]))

    async def script():
        t.add_speaker(ADULT)
        for _ in range(core_mod.QUEUE + 4):
            t.feed(ADULT.identity, QUIET(300) + LOUD(400) + QUIET(900))
        await asyncio.sleep(0.2)

    with caplog.at_level(logging.WARNING, logger="onmysayso_voice.transport"):
        run(drive(core, t, script))
    assert "dropped an utterance" in caplog.text
    assert len(brain.asked) <= core_mod.QUEUE + 1


def test_a_reply_that_was_cut_before_it_was_heard_is_not_in_the_history():
    class Barge(MuteWhilePlaying):
        def listen(self, speaker, *, playing):
            return True

        def barge_in(self, speaker, *, playing, speaking, **_):
            return speaking

    t, brain, _, _, core = make(stt=StubTranscriber("first", "second"), policy=Barge(), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        await speak(t, ADULT)  # interrupts the first reply
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert brain.asked[1][1] == [{"role": "user", "content": "first"}]  # what was asked stays, the unsaid answer does not


def test_a_speakers_history_survives_their_stream_being_replaced():
    t, brain, _, _, core = make(stt=StubTranscriber("q0", "q1"))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        t.end_speaker(ADULT.identity)  # the microphone is republished: the old stream ends, a new one opens
        await asyncio.sleep(0.05)
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked[1][1] == [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "hello there"}]


def test_a_turn_at_a_lower_tier_never_sees_earlier_turns_held_at_a_higher_one():
    class Voice:
        calls = 0

        async def identify(self, pcm_):
            Voice.calls += 1
            if Voice.calls == 2:  # the second turn is a child on the parent's account
                return Decision(None, Tier.RESTRICTED, 0.9, 0.5, "ok")
            return None

    t, brain, _, _, core = make(stt=StubTranscriber("adult secret", "child asks", "adult again"), voice_id=Voice())

    async def script():
        t.add_speaker(ADULT)
        for _ in range(3):
            await speak(t, ADULT)
            await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked[1][2].profile == "unknown" and brain.asked[1][1] == []  # the adult's turn is cut for the child
    assert [m["content"] for m in brain.asked[2][1]] == ["adult secret", "hello there", "child asks", "hello there"]  # an adult sees all


def test_the_mic_stays_muted_for_a_guard_after_the_reply_was_heard_then_listens_again():
    t = FakeTransport(0.1)
    brain = StubBrain("yo")
    core = VoiceCore(transcriber=StubTranscriber("first", "echo", "later"), synthesizer=StubSynthesizer(1), brain=brain, guard_s=0.4)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.2)  # the reply (0.1 s) has just been drained: inside the guard
        assert not core.playing
        await speak(t, ADULT)  # the room's echo of the reply: dropped
        await asyncio.sleep(0.6)  # past the guard
        await speak(t, ADULT)
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    # the second utterance (inside the guard) was never transcribed, so the transcriber's script served "first" and then "echo"
    # for the third one: exactly two turns happened, the second after the guard
    assert len(brain.asked) == 2 and brain.asked[1][0] == "echo"


def test_two_adults_at_the_same_tier_never_see_each_others_turns():
    other = Speaker("acct-adult-2", Tier.ADULT)
    t, brain, _, _, core = make(stt=StubTranscriber("first adult secret", "second adult asks"))

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(other)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        await speak(t, other)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert brain.asked[1][0] == "second adult asks" and brain.asked[1][1] == []  # another account's turn is not theirs to see


def test_a_playout_that_never_finishes_is_cut_after_the_timeout_and_does_not_hold_the_reply_lock():
    class Stuck(FakeTransport):
        stalled = True

        async def drain(self):
            if Stuck.stalled:
                Stuck.stalled = False  # only the first reply stalls
                await asyncio.sleep(3600)
            await super().drain()

    Stuck.stalled = True
    t = Stuck()
    brain = StubBrain("yo")
    core = VoiceCore(transcriber=StubTranscriber("one", "two"), synthesizer=StubSynthesizer(1), brain=brain, guard_s=0, drain_timeout_s=0.3)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        await asyncio.sleep(0.6)  # the first reply stalls, and is cut at 0.3 s
        assert not core.playing
        await speak(t, CHILD)
        await asyncio.sleep(0.4)

    run(drive(core, t, script))
    assert t.stops >= 2 and len(t.played) == 2  # the stalled reply was cut, and the second speaker still got their answer
    assert brain.asked[0][1] == [] and len(brain.asked) == 2


def test_a_tts_failure_in_the_middle_of_a_reply_cuts_the_audio_already_queued():
    class Breaks(StubSynthesizer):
        async def synthesize_pcm(self, text):
            yield b"\x01" * 8
            raise ConnectionError("tts gone")

    t = FakeTransport(5.0)
    core = VoiceCore(transcriber=StubTranscriber("hi"), synthesizer=Breaks(), brain=StubBrain("yo"), guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.2)
        assert not core.playing
        assert t.stops >= 1  # cut while the call is still running (not merely by the final stop on leaving)

    run(drive(core, t, script))
    assert len(t.played) == 1


def test_audio_dropped_while_muted_does_not_glue_a_half_spoken_utterance_to_what_follows():
    class Gate(MuteWhilePlaying):
        open = True

        def listen(self, speaker, *, playing):
            return Gate.open

    Gate.open = True
    t, brain, stt, _, core = make(policy=Gate(), stt=StubTranscriber("whole"))

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(400))  # half an utterance, then the mic is muted
        await asyncio.sleep(0.05)
        Gate.open = False
        t.feed(ADULT.identity, LOUD(2000))              # dropped
        await asyncio.sleep(0.05)
        Gate.open = True
        t.feed(ADULT.identity, LOUD(400) + QUIET(900))  # the speaker starts again
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert len(stt.heard) == 1 and len(stt.heard[0]) <= (400 + 150) * 32  # only the second part: nothing carried over the mute


def test_the_brain_is_told_the_authenticated_account_of_the_speaker():
    t, brain, stt, tts, core = make()

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
    run(drive(core, t, script))
    assert brain.asked[0][2].person == ADULT.identity


def test_old_call_directories_are_pruned_and_new_ones_kept(tmp_path):
    import os
    import time

    old = tmp_path / f"20200101T000000Z-{'d' * 32}"
    old.mkdir(mode=0o700)
    (old / "events.jsonl").write_text("{}")
    stamp = time.time() - 8 * 86400
    os.utime(old, (stamp, stamp))
    recent = tmp_path / "recent-call"
    recent.mkdir(mode=0o700)
    call = CallAudioLog(str(tmp_path), 24000)
    call.close()
    assert not old.exists()
    assert recent.exists() and call.path.exists()


def test_a_failed_audio_write_stops_the_capture_but_not_the_call(tmp_path, monkeypatch):
    call = CallAudioLog(str(tmp_path), 24000)

    def full_disk(_data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(call.reply._stream, "writeframesraw", full_disk)
    call.reply.write(LOUD(100))  # does not raise
    assert call.reply.failed
    call.close()


def test_child_training_ends_when_its_owner_leaves_and_ignores_silence_from_others(tmp_path):
    call = CallAudioLog(str(tmp_path), 24000)
    training = ChildTraining(call)
    training.handle("parent", Tier.ADULT, "start child training", b"")
    assert training.handle("someone-else", Tier.ADULT, "", b"") is None
    assert "same microphone" in training.handle("someone-else", Tier.ADULT, "hello", b"")
    training.reset_if_owner("someone-else")
    assert training.phase == "name"
    training.reset_if_owner("parent")
    assert training.phase == "idle" and training.owner is None
    assert training.handle("someone-else", Tier.ADULT, "hello", b"") is None
    call.close()


def test_the_barge_in_policy_needs_sustained_speech_after_the_self_trigger_window():
    p = BargeIn(min_speech_ms=250, ignore_ms=200)
    assert p.listen(ADULT, playing=True) and p.listen(ADULT, playing=False)  # it hears while the reply plays
    assert not p.barge_in(ADULT, playing=True, speaking=True, speech_ms=600, played_ms=150)  # maybe our own echo
    assert not p.barge_in(ADULT, playing=True, speaking=True, speech_ms=120, played_ms=900)  # a cough or a click
    assert p.barge_in(ADULT, playing=True, speaking=True, speech_ms=270, played_ms=900)
    assert not p.barge_in(ADULT, playing=False, speaking=True, speech_ms=900, played_ms=900)


def test_speech_during_playback_cuts_it_and_becomes_the_next_turn():
    t, brain, _, _, core = make(stt=StubTranscriber("first", "wait"), policy=BargeIn(min_speech_ms=250, ignore_ms=100),
                                play_seconds=5.0, chunks=3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        await asyncio.sleep(0.15)  # past the self-trigger window
        stops = t.stops
        await speak(t, ADULT, ms=600)
        await asyncio.sleep(0.2)
        assert t.stops > stops

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait"]
    assert brain.asked[1][1] == [{"role": "user", "content": "first"}]  # the unsaid reply is not remembered


def test_short_noise_during_playback_does_not_cut_it():
    t, brain, _, _, core = make(stt=StubTranscriber("first", "noise"), policy=BargeIn(min_speech_ms=250, ignore_ms=100),
                                play_seconds=0.6, chunks=3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(ADULT.identity, QUIET(300) + LOUD(90) + QUIET(900))  # a click: too short to be speech
        await asyncio.sleep(0.1)
        assert t.stops == stops and core.playing

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


class DelayedSynthesizer(StubSynthesizer):
    """Takes ``delay`` seconds to produce its first chunk, as a real TTS does."""

    def __init__(self, delay: float) -> None:
        super().__init__(1)
        self._delay = delay

    async def synthesize_pcm(self, text):
        await asyncio.sleep(self._delay)
        async for c in super().synthesize_pcm(text):
            yield c


class RecordingPolicy:
    """Hears while playing, never cuts, and records exactly what the core hands to ``barge_in``."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def listen(self, speaker, *, playing):
        return True

    def barge_in(self, speaker, *, playing, speaking, speech_ms=0, played_ms=0):
        self.calls.append((speech_ms, played_ms))
        return False


def test_the_core_hands_the_policy_speech_in_whole_frames_and_the_time_played():
    from onmysayso_voice.transport.segment import FRAME_MS
    rec = RecordingPolicy()
    t, _, _, _, core = make(stt=StubTranscriber("first", "x"), policy=rec, play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing
        rec.calls.clear()
        await asyncio.sleep(0.2)
        t.feed(ADULT.identity, QUIET(300) + LOUD(300) + QUIET(900))  # 300 ms of speech with a lead-in and a pause around it
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    speeches = [s for s, _ in rec.calls]
    assert max(speeches) == 300 and all(s % FRAME_MS == 0 for s in speeches)  # speech frames, not bytes or lead-in
    assert all(190 <= p <= 1500 for _, p in rec.calls)  # milliseconds since the reply became audible


def _barge(ms=250, ignore=100, **kw):
    return BargeIn(min_speech_ms=ms, ignore_ms=ignore, **kw)


@pytest.mark.parametrize("burst,threshold,cuts", [(240, 250, False), (270, 250, True), (260, 400, False),
                                                  (390, 400, False), (420, 400, True)])
def test_a_finished_utterance_counts_its_speech_not_its_lead_in_and_pauses(burst, threshold, cuts):
    t, _, _, _, core = make(stt=StubTranscriber("first", "x"), policy=_barge(threshold), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(ADULT.identity, QUIET(300) + LOUD(burst) + QUIET(900))  # the whole utterance ends inside one feed
        await asyncio.sleep(0.1)
        assert (t.stops > stops) is cuts

    run(drive(core, t, script))


def test_speech_during_the_self_trigger_window_never_counts_toward_a_cut():
    t, _, _, _, core = make(stt=StubTranscriber("first"), policy=_barge(250, ignore=500), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(600))  # the reply's own echo (or the user already talking) at its start
        await asyncio.sleep(0.1)
        assert t.stops == stops
        await asyncio.sleep(0.5)  # now past ignore_ms
        t.feed(ADULT.identity, LOUD(60))  # the same continuous speech goes on, but only 60 ms of it is new
        await asyncio.sleep(0.1)
        assert t.stops == stops
        t.feed(ADULT.identity, LOUD(300))  # 360 ms heard since the window closed
        await asyncio.sleep(0.1)
        assert t.stops > stops

    run(drive(core, t, script))


def test_the_same_speech_after_the_window_cuts_it():
    t, _, _, _, core = make(stt=StubTranscriber("first", "x"), policy=_barge(250, ignore=500), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.6)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(600))
        await asyncio.sleep(0.1)
        assert t.stops > stops

    run(drive(core, t, script))


@pytest.mark.parametrize("ignore", [0, 200])
def test_the_self_trigger_clock_starts_at_the_first_audible_chunk_not_at_synthesis(ignore):
    t, _, _, _, core = make(stt=StubTranscriber("first", "x"), policy=_barge(250, ignore=ignore), play_seconds=5.0)
    core._tts = DelayedSynthesizer(0.6)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        assert core.playing and not t.played  # the reply is being synthesized: nothing is audible yet
        stops = t.stops
        t.feed(ADULT.identity, LOUD(600))
        await asyncio.sleep(0.1)
        assert t.stops == stops  # speech before anything was heard cannot cut it
        await asyncio.sleep(0.6 + ignore / 1000)  # first chunk handed over, then the window passes
        assert t.played
        t.feed(ADULT.identity, LOUD(400))
        await asyncio.sleep(0.1)
        assert t.stops > stops

    run(drive(core, t, script))


def test_a_segmenter_reports_the_speech_of_each_utterance_it_finished_and_can_mark_a_baseline():
    s = Segmenter(EnergyVad())
    assert s.push(LOUD(300) + QUIET(900) + LOUD(450) + QUIET(900)) and s.finished_speech_ms == [300, 450]
    assert s.push(QUIET(60)) == [] and s.finished_speech_ms == []
    s.push(LOUD(300))
    s.mark()
    assert s.speech_ms == 0
    s.push(LOUD(150))
    assert s.speech_ms == 150
    assert len(s.push(QUIET(900))) == 1 and s.finished_speech_ms == [150]
    s.push(LOUD(300))
    assert s.speech_ms == 300  # a new utterance starts unmarked


def test_a_core_given_a_recording_directory_but_no_account_says_so_loudly(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="onmysayso_voice.transport")
    make(raw_audio_dir=str(tmp_path))
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors and "ONMYSAYSO_RAW_AUDIO_ACCOUNT" in errors[0].getMessage()
    assert list(tmp_path.iterdir()) == []


def test_a_recording_core_logs_that_it_is_on_without_the_account(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="onmysayso_voice.transport")
    make(raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    assert "call recording ON for 1 account" in caplog.text and ADULT.identity not in caplog.text


def test_old_recordings_expire_without_a_new_recording(tmp_path):
    from onmysayso_voice.transport.raw_audio import RETENTION_S, prune_old_calls

    old, new = tmp_path / f"20200101T000000Z-{'a' * 32}", tmp_path / f"20200101T000000Z-{'b' * 32}"
    held = tmp_path / f"20200101T000000Z-{'c' * 32}"
    other = tmp_path / "profiles"  # not a recording: retention must leave it alone
    other.mkdir()
    os.utime(other, (time.time() - RETENTION_S - 60,) * 2)
    old.mkdir()
    new.mkdir()
    held.mkdir()
    (held / "keep").touch()
    stale = time.time() - RETENTION_S - 60
    os.utime(old, (stale, stale))
    os.utime(held, (stale, stale))
    prune_old_calls(tmp_path)
    prune_old_calls(tmp_path / "never-created")
    assert not old.exists() and new.exists() and held.exists() and other.exists()


def test_noise_after_speech_onset_returns_the_countdown_to_the_player_who_is_due():
    async def scenario():
        core = VoiceCore(transcriber=StubTranscriber(""), synthesizer=StubSynthesizer(), brain=StubBrain("x"),
                         guard_s=0, game_timeout_s=5)
        core._brain.game_timeout = lambda identity: ""
        transport = FakeTransport()
        core._arm_game_timer(transport, ADULT.identity)
        core._cancel_game_timer()  # another microphone's voice detector fires
        await core._turn(transport, CHILD, LOUD(300))  # and it was only noise
        assert core._game_timer_identity == ADULT.identity
        core._cancel_game_timer(force=True)

    run(scenario())


def test_a_ruling_the_core_already_scored_is_spoken_even_if_someone_talks_meanwhile():
    async def scenario():
        release = asyncio.Event()

        class GameBrain(StubBrain):
            async def game_timeout(self, identity):
                await release.wait()
                return "Fault, hesitation."

        tts = StubSynthesizer()
        core = VoiceCore(transcriber=StubTranscriber("x"), synthesizer=tts, brain=GameBrain("x"), guard_s=0,
                         game_timeout_s=0.01)
        core._arm_game_timer(FakeTransport(), ADULT.identity)
        await asyncio.sleep(0.04)  # the request is in flight
        core._cancel_game_timer()
        release.set()
        await asyncio.sleep(0.05)
        assert "Fault, hesitation." in tts.said
        core._cancel_game_timer(force=True)

    run(scenario())


def test_an_utterance_that_began_before_the_reply_is_still_answered_when_it_ends_under_playback():
    """A second speaker's sentence that started before the first reply and ends just after it began playing is a real turn."""
    t, brain, _, _, core = make(stt=StubTranscriber("first", "second"), policy=_barge(250, ignore=100), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        t.feed(CHILD.identity, LOUD(150))  # begun, not finished
        await asyncio.sleep(0.05)
        await speak(t, ADULT)  # its reply starts playing
        assert core.playing
        await asyncio.sleep(0.2)
        t.feed(CHILD.identity, LOUD(120) + QUIET(900))  # ends under playback with less speech than a barge-in needs
        await asyncio.sleep(0.4)

    run(drive(core, t, script))
    assert sorted(a[0] for a in brain.asked) == ["first", "second"]


def test_a_murmur_that_began_and_ended_under_the_reply_is_still_dropped():
    t, brain, _, _, core = make(stt=StubTranscriber("first", "x"), policy=_barge(250, ignore=100), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        assert core.playing
        await asyncio.sleep(0.2)
        t.feed(CHILD.identity, LOUD(120) + QUIET(900))  # begins and ends over the reply, too short to cut it
        await asyncio.sleep(0.4)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


@pytest.mark.parametrize("mixed", [True, False])
def test_a_mixed_turn_gets_no_whole_clip_second_look(mixed):
    looked, late = [], []

    class Checker:
        async def second_look(self, who, pcm):
            looked.append(who.identity)
            return TurnCheck(score=0.1, mixed=False, pcm=pcm)

    class Brain(StubBrain):
        async def late_check(self, ref, check):
            late.append(ref)

    async def scenario():
        core = VoiceCore(transcriber=StubTranscriber(""), synthesizer=StubSynthesizer(), brain=Brain("x"),
                         turn_checker=Checker(), guard_s=0)
        await core._run_second_look(ADULT, LOUD(300), TurnCheck(score=0.9, mixed=mixed, pcm=b""), "ref")

    run(scenario())
    assert (looked, late) == (([], []) if mixed else ([ADULT.identity], ["ref"]))


# ---------------------------------------------------------------------------------------------- barge-in needs words

@pytest.mark.parametrize("text,n", [
    ("wait a second", 3), ("Stop, please.", 2), ("", 0), (".", 0), ("uh", 0), ("Um... uh,", 0), ("Thank you.", 0),
    ("you", 0), ("[BLANK_AUDIO]", 0), ("(music)", 0), ("you you you", 1), ("stop", 1), ("uh wait what", 2),
    ("no, no", 2), ("Wait, wait, wait!", 3), ("no no no no no", 1), ("Thank you. Thank you.", 0), ("Thank you. Bye.", 0),
    ("You. You.", 0), ("um. Thank you! Bye.", 0), ("Thank you. Next one.", 4), ("okay, thanks", 2), ("Stop. Stop.", 2),
])
def test_only_real_words_count_towards_an_interruption(text, n):
    assert count_real_words(text) == n


@pytest.mark.parametrize("text,n", [
    ("今日は天気がいいですね", 6), ("отключи свет на кухне", 4), ("déjà vu café", 3), ("um thank you", 0),
    ("uh, you", 0), ("[music] thank you", 0), ("  THANK   YOU!  ", 0), ("Um, Thanks for watching.", 0),
    ("um, thank you for the coffee", 5), ("I said thank you to her", 6), ("эм спасибо за просмотр", 0),
    ("эээ отключи свет", 2), ("えっと、今日は", 2), ("ご視聴ありがとうございました", 0),
    ("hello 世界", 2), ("it's fine", 2), ("दरवाज़ा बंद करो", 3),
])
def test_given_a_transcript_in_any_script_when_counted_then_real_words_are_counted(text, n):
    assert count_real_words(text) == n


class _GatedTransport(FakeTransport):
    """FakeTransport whose playout stays active until ``release()`` or ``stop()``/``close()`` is called."""

    def __init__(self) -> None:
        super().__init__(play_seconds=0.0)
        self._release = asyncio.Event()

    async def drain(self) -> None:
        self.drains += 1
        await self._release.wait()

    def release(self) -> None:
        self._release.set()

    def close(self) -> None:
        self._release.set()
        super().close()


def _advance_past_ignore(core: VoiceCore, seconds: float = 0.15) -> None:
    """Shift ``_play_start`` backward so ``played_ms`` exceeds ``ignore_ms`` without sleeping."""
    assert core._play_start is not None
    core._play_start -= seconds


def barge_make(stt, **kw):
    gated = kw.pop("gated", False)
    t = _GatedTransport() if gated else FakeTransport(kw.pop("play_seconds", 1.0))
    brain, tts = StubBrain("hello there"), StubSynthesizer(3)
    core = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, guard_s=0, barge_words=2, barge_verify_ms=700,
                     policy=BargeIn(min_speech_ms=250, ignore_ms=100), **kw)
    return t, brain, core


def test_noise_over_the_reply_is_checked_and_does_not_cut_it():
    stt = StubTranscriber("first", "")  # the overlap transcribes to nothing
    judged: list[str] = []
    t, brain, core = barge_make(stt, gated=True, on_event=lambda ev, d: judged.append(d) if ev == "overlap" else None)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(500))
        t.feed(ADULT.identity, LOUD(500))  # now past the verification length, still talking
        await until(lambda: bool(judged) or t.stops > stops)
        assert len(stt.heard) == 2  # the overlap was sent to the STT ...
        assert judged and judged[0].startswith("it goes on:")  # ... judged not to stop it ...
        assert t.stops == stops and core.playing  # ... and the reply played on
        t.feed(ADULT.identity, QUIET(900))
        await until(lambda: not core.has_more_to_hear(ADULT.identity))
        assert t.stops == stops and core.playing
        t.release()
        await until(lambda: not core.playing)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]  # the noise never became a turn


@pytest.mark.parametrize("heard", ["uh", "Thank you.", "yes", "seven"])
def test_filler_one_word_or_a_hallucination_does_not_cut(heard):
    stt = StubTranscriber("first", heard)
    t, brain, core = barge_make(stt, gated=True)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, QUIET(300) + LOUD(900) + QUIET(900))  # the whole overlap arrives at once and ends: checked as a finished utterance
        await until(lambda: len(stt.heard) == 2 and not core.has_more_to_hear(ADULT.identity))
        for _ in range(6):
            await asyncio.sleep(0)
        assert t.stops == stops and core.playing
        t.release()

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


def test_two_real_words_cut_the_reply_early_and_the_overlap_is_the_next_turn():
    stt = StubTranscriber("first", "wait a second", "wait a second please")
    t, brain, core = barge_make(stt, gated=True)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(500))
        t.feed(ADULT.identity, LOUD(500))
        await until(lambda: t.stops > stops)  # cut while the person is still talking
        t.feed(ADULT.identity, LOUD(300) + QUIET(900))
        await until(lambda: len(brain.asked) == 2)
        t.release()

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second please"]
    assert len(stt.heard[2]) >= 1300 * 32 and len(stt.heard[1]) < len(stt.heard[2])  # no word of the overlap was lost
    assert brain.asked[1][1] == [{"role": "user", "content": "first"}]


def test_words_found_in_a_finished_overlap_cut_and_are_not_transcribed_twice():
    stt = StubTranscriber("first", "wait a second")
    t, brain, core = barge_make(stt, gated=True)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, QUIET(300) + LOUD(900) + QUIET(900))
        await until(lambda: t.stops > stops and len(brain.asked) == 2)
        t.release()

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second"] and len(stt.heard) == 2


def test_speech_that_starts_over_a_reply_is_still_checked_after_the_reply_ends():
    stt = StubTranscriber("first", "")
    t, brain, core = barge_make(stt, play_seconds=0.3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, LOUD(400))  # starts over the reply, which then ends
        await asyncio.sleep(0.4)
        assert not core.playing
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]  # it was noise, so it is not a turn even though the reply was over


# ---------------------------------------------------------------------------------------------- barge-in stage 1: is it a voice

class FakeVoiceGate:
    """Stands in for a speech model: a very loud burst (a tap, a chair) and silence are not a voice, ordinary loud audio is."""

    def is_speech(self, frame: bytes) -> bool:
        s = array.array("h")
        s.frombytes(frame)
        return 1_000 < max(abs(x) for x in s) < 12_000


TAP = lambda ms: pcm(ms, 30_000)


def gated_make(stt, **kw):
    gated = kw.pop("gated", False)
    t = _GatedTransport() if gated else FakeTransport(kw.pop("play_seconds", 1.0))
    brain = kw.pop("brain", None) or StubBrain("hello there")
    core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(3), brain=brain, guard_s=0, barge_words=2, barge_verify_ms=700,
                     voice_gate=FakeVoiceGate, barge_voice_ms=240, policy=BargeIn(min_speech_ms=250, ignore_ms=100), **kw)
    return t, brain, core


class PausableTransport(FakeTransport):
    """Its playout stands still while it is held."""

    def __init__(self, play_seconds: float = 1.0) -> None:
        super().__init__()
        self.left_s, self.held, self.holds = play_seconds, False, []

    async def hold(self, on):
        if on != self.held:
            self.held = on
            self.holds.append(on)
        return True

    async def stop(self):
        self.held = False
        await super().stop()

    async def drain(self):
        self.drains += 1
        left = self.left_s
        while left > 0:
            await asyncio.sleep(0.02)
            left -= 0 if self.held else 0.02


def paused_over(*texts, sound=None, then=None, **kw):
    """A reply with ``sound`` over it. Returns the transport, the brain, and then: was the reply still being said, how often was it stopped."""
    _, brain, core = gated_make(StubTranscriber("first", *texts), **kw)
    t, playing = PausableTransport(), []

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, sound or LOUD(400))
        await asyncio.sleep(0.05)
        if then is not None:
            await then(t, core)
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.2)
        playing.append((core.playing, t.stops))
        await asyncio.sleep(1.0)

    run(drive(core, t, script))
    return t, brain, playing[0]


def test_a_reply_falls_silent_for_a_voice_and_goes_on_when_it_was_no_words():
    silent = []

    async def then(t, core):
        def now():
            return t.held, core._played_ms(asyncio.get_running_loop().time()), core.audio_left_s()
        core._play_s = 5.0  # as if that much were queued
        silent.append(now())
        await asyncio.sleep(0.3)
        silent.append(now())
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.1)
        silent.append(now())

    t, brain, playing = paused_over("hmm", then=then)
    assert silent[0] == silent[1] and silent[0][0]  # held, and its clock stands still
    assert not silent[2][0] and silent[2][1] < silent[0][1] + 200  # and leaves the pause out afterwards
    assert t.holds == [True, False] and playing == (True, 0)
    assert [a[0] for a in brain.asked] == ["first"]


def test_a_reply_that_fell_silent_is_cut_by_words():
    t, brain, playing = paused_over("wait a second")
    assert t.holds == [True] and playing[1] == 1 and not t.held
    assert [a[0] for a in brain.asked] == ["first", "wait a second"]


def test_a_pause_does_not_use_up_the_time_a_reply_may_take():
    async def then(t, core):
        await asyncio.sleep(0.5)

    t, _, playing = paused_over("hmm", then=then, drain_timeout_s=1.2)
    assert playing == (True, 0) and t.holds == [True, False] and t.stops == 1  # the end of the call, and no cut before


def test_a_reply_falls_silent_only_once():
    async def then(t, core):
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, LOUD(400))
        await asyncio.sleep(0.05)

    t, _, _ = paused_over("hmm", "hmm", then=then)
    assert t.holds == [True, False]


def test_a_reply_does_not_stay_silent_for_ever(monkeypatch):
    monkeypatch.setattr("onmysayso_voice.transport.core.BARGE_PAUSE_MAX_S", 0.1)

    async def then(t, core):
        assert t.held
        await asyncio.sleep(0.2)  # still talking, and nothing is known of it
        assert not t.held and core.playing

    t, _, _ = paused_over("hmm", then=then)
    assert t.holds == [True, False]


def test_a_tap_does_not_silence_a_reply_and_the_pause_can_be_turned_off():
    assert paused_over("hmm", sound=TAP(400))[0].holds == []
    assert paused_over("hmm", barge_pause=False)[0].holds == []


@pytest.mark.parametrize("over, why", [("wait a second", "it stops: 3 words"), ("stop", "it stops: a stop or wake phrase"),
                                       ("lamp", "it goes on: 1 of 2 words"), ("hello there", "it goes on: its own echo")])
def test_it_is_told_why_speech_over_a_reply_stops_it_or_not(over, why):
    told = []
    paused_over(over, on_event=lambda event, detail: told.append(detail) if event == "overlap" else None)
    assert told == [why]


def test_a_phrase_invented_from_noise_does_not_cut_the_reply():
    t, brain, core = barge_make(StubTranscriber("first", "Thank you for watching.", "Thank you for watching."))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(ADULT.identity, FAINT(1000) + QUIET(900))
        await asyncio.sleep(0.2)
        assert t.stops == stops and core.playing

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


def test_a_tap_over_the_reply_is_not_a_candidate_and_is_never_sent_to_the_stt():
    stt = StubTranscriber("first", "wait a second", "wait a second")
    t, brain, core = gated_make(stt)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(ADULT.identity, TAP(500))
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, TAP(500))  # long enough in energy terms: the model says it is not a voice
        await asyncio.sleep(0.15)
        assert t.stops == stops and core.playing and len(stt.heard) == 1
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.2)
        assert len(stt.heard) == 1  # the finished tap was not transcribed either

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


def test_a_voice_passes_stage_one_and_the_words_decide_the_cut():
    stt = StubTranscriber("first", "wait a second", "wait a second please")
    t, brain, core = gated_make(stt, gated=True)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(500))
        t.feed(ADULT.identity, LOUD(500))
        await until(lambda: t.stops > stops and len(stt.heard) == 2)
        assert t.stops > stops and len(stt.heard) == 2
        t.feed(ADULT.identity, QUIET(900))
        await until(lambda: len(brain.asked) == 2)
        t.release()

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second please"]


def test_a_tap_then_speech_in_one_utterance_still_counts_the_voiced_part():
    stt = StubTranscriber("first", "stop that now", "stop that now")
    t, brain, core = gated_make(stt)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, TAP(200) + LOUD(600) + QUIET(900))
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "stop that now"]


# ---------------------------------------------------------------------------------------------- the word check beside the rest of the voice loop

async def talk_over(t: FakeTransport, who: Speaker = ADULT) -> None:
    """One second of loud audio over the reply, in two parts, so the check runs while the person is still talking."""
    t.feed(who.identity, LOUD(500))
    await asyncio.sleep(0.05)
    t.feed(who.identity, LOUD(500))
    await asyncio.sleep(0.15)


def test_the_replys_own_echo_is_real_words_in_a_voice_and_still_does_not_cut_it():
    echo = "the kitchen light is on now"
    stt = StubTranscriber("first", echo, echo)
    t, brain, core = gated_make(stt, brain=StubBrain("The kitchen light is on now."), gated=True)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, QUIET(300) + LOUD(600) + QUIET(900))
        await until(lambda: core._play_start is not None)
        _advance_past_ignore(core)
        stops = t.stops
        t.feed(ADULT.identity, LOUD(500))
        t.feed(ADULT.identity, LOUD(500))
        await until(lambda: len(stt.heard) == 2)
        assert len(stt.heard) == 2 and t.stops == stops and core.playing
        t.feed(ADULT.identity, QUIET(900))
        await until(lambda: len(stt.heard) == 3 and not core.has_more_to_hear(ADULT.identity))
        for _ in range(6):
            await asyncio.sleep(0)
        assert len(stt.heard) == 3 and t.stops == stops and core.playing
        t.release()

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


@pytest.mark.parametrize("heard,turns", [("Yes.", ["first", "Yes."]), ("Okay.", ["first", "Okay."]),
                                         ("Thank you.", ["first"]), ("um", ["first"])])
def test_an_answer_begun_just_before_the_reply_ends_is_a_turn_but_an_invention_is_not(heard, turns):
    """The word minimum is for cutting a reply. Once the reply is over by itself there is nothing to cut, and a short answer
    that began on its last word is an answer."""
    t, brain, core = gated_make(StubTranscriber("first", heard), play_seconds=0.3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, LOUD(150))
        await asyncio.sleep(0.4)
        assert not core.playing
        t.feed(ADULT.identity, LOUD(150) + QUIET(900))
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == turns


@pytest.mark.parametrize("heard", ["seven", "Thank you."])
def test_a_sentence_begun_before_the_reply_is_a_turn_even_when_its_words_do_not_cut(heard):
    t, brain, core = barge_make(StubTranscriber("first", heard), play_seconds=0.6)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        t.feed(CHILD.identity, LOUD(150))  # begun, not finished
        await asyncio.sleep(0.05)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(CHILD.identity, LOUD(60))  # the self-trigger window closes inside this utterance
        await asyncio.sleep(0.02)
        t.feed(CHILD.identity, LOUD(400) + QUIET(900))
        await asyncio.sleep(0.2)
        assert t.stops == stops and core.playing

    run(drive(core, t, script))
    assert sorted(a[0] for a in brain.asked) == sorted(["first", heard])


class SlowCheck(StubTranscriber):
    """The check of an overlap takes ``delay`` s; every other transcription is immediate."""

    def __init__(self, delay: float, slow: str, *texts: str) -> None:
        super().__init__(*texts)
        self._delay, self._slow = delay, slow

    async def transcribe(self, pcm_):
        text = await super().transcribe(pcm_)
        if text == self._slow:
            await asyncio.sleep(self._delay)
        return text


def test_what_is_said_after_an_overlap_waits_for_its_check_so_turns_stay_in_order():
    t, brain, core = barge_make(SlowCheck(0.4, "wait a second", "first", "wait a second", "what about tomorrow"), play_seconds=0.3)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await speak(t, ADULT, ms=500)  # over the reply; the check is still running when the reply ends
        await asyncio.sleep(0.2)
        assert not core.playing
        await speak(t, ADULT)
        await asyncio.sleep(1.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second", "what about tomorrow"]


def test_a_check_that_answers_late_does_not_cut_the_next_reply():
    """The words were said over a reply that has ended since: what plays now is another one."""
    t, brain, core = barge_make(SlowCheck(0.5, "wait a second", "first", "wait a second", "second"), play_seconds=0.4)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await speak(t, ADULT, ms=500)
        await asyncio.sleep(0.25)
        assert not core.playing
        await speak(t, CHILD)  # another account's turn: its reply plays when the check answers
        assert core.playing
        stops = t.stops
        await asyncio.sleep(0.2)
        assert t.stops == stops and core.playing

    run(drive(core, t, script))
    assert sorted(a[0] for a in brain.asked) == ["first", "second", "wait a second"]


def test_an_interruption_that_ends_while_its_check_runs_is_a_turn_once_the_check_finds_words():
    """The check of the first part cuts the reply, so what was said is kept even if the whole of it transcribes badly."""
    class TurnText(SlowCheck):
        async def transcribe(self, pcm_):
            text = await super().transcribe(pcm_)
            return "hm" if len(self.heard) == 3 and text == "whole" else text

    stt = TurnText(0.3, "wait a second", "first", "wait a second", "whole")
    t, brain, core = barge_make(stt)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        await talk_over(t)
        t.feed(ADULT.identity, QUIET(900))  # ended; the first check has not answered
        await asyncio.sleep(0.05)
        assert t.stops == stops and core.playing
        await asyncio.sleep(0.3)
        assert t.stops > stops

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "hm"]


def test_a_voice_heard_in_the_self_trigger_window_does_not_vouch_for_noise_after_it():
    stt = StubTranscriber("first", "wait a second", "wait a second")
    t, brain, core = gated_make(stt)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        t.feed(ADULT.identity, LOUD(300))  # the start of the reply, echoed before the echo canceller settles
        await asyncio.sleep(0.15)
        stops = t.stops
        t.feed(ADULT.identity, TAP(500))
        await asyncio.sleep(0.05)
        t.feed(ADULT.identity, TAP(500))
        await asyncio.sleep(0.15)
        assert len(stt.heard) == 1 and t.stops == stops and core.playing

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


async def one_word_over_a_reply(t, core, sound=None) -> bool:
    """An ordinary turn, then ``sound`` (a short voice by default) over its reply. True if that cut the reply."""
    t.add_speaker(ADULT)
    await speak(t, ADULT)
    await asyncio.sleep(0.15)
    stops = t.stops
    t.feed(ADULT.identity, QUIET(300) + (sound or LOUD(400)) + QUIET(900))
    await asyncio.sleep(0.2)
    return t.stops > stops


@pytest.mark.parametrize("heard", ["Stop.", "Okay, stop.", "Librarian.", "um, librarian", "Stop! Stop!", "stop stop stop",
                                   "Stop, stop, stop, stop, stop.", "no, no", "wait wait"])
def test_stop_or_the_wake_phrase_alone_cuts_the_reply_below_the_word_minimum(heard):
    t, brain, core = gated_make(StubTranscriber("first", heard))  # the gate is in ``always`` mode
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core))

    run(drive(core, t, script))
    assert cut == [True] and [a[0] for a in brain.asked] == ["first", heard]


def test_a_configured_wake_phrase_with_a_command_cuts_whatever_the_minimum_is():
    gate = WakeGate(TranscriptWakeDetector(("computer",)))
    for heard, expected in (("computer louder", True), ("librarian louder", False)):
        t, _, core = gated_make(StubTranscriber("first", heard), wake_gate=gate)
        core._barge_words = 5
        cut = []

        async def script(t=t, core=core, cut=cut):
            cut.append(await one_word_over_a_reply(t, core))

        run(drive(core, t, script))
        assert cut == [expected], heard


@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("reply,heard", [("Say stop when it is enough.", "stop"), ("Then that's all for today.", "That's all."),
                                         ("I am your librarian, hello.", "librarian")])
def test_the_echo_of_a_reply_that_says_stop_or_the_wake_phrase_does_not_cut_it(reply, heard, words):
    # The reply is still playing at the end however long the machine freezes: it only stops if something cuts it.
    t, brain, core = gated_make(StubTranscriber("first", heard), brain=StubBrain(reply), play_seconds=60)
    core._barge_words = words
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core))
        assert core.playing

    run(drive(core, t, script))
    assert cut == [False] and [a[0] for a in brain.asked] == ["first"]


def test_a_tap_the_stt_would_call_stop_does_not_cut():
    stt = StubTranscriber("first", "stop")
    t, _, core = gated_make(stt)
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core, TAP(400)))

    run(drive(core, t, script))
    assert cut == [False] and len(stt.heard) == 1


def test_a_late_stop_does_not_cut_the_next_reply():
    t, brain, core = barge_make(SlowCheck(0.5, "stop", "first", "stop", "second"), play_seconds=0.4)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await speak(t, ADULT, ms=500)
        await asyncio.sleep(0.25)
        await speak(t, CHILD)
        assert core.playing
        stops = t.stops
        await asyncio.sleep(0.2)
        assert t.stops == stops and core.playing

    run(drive(core, t, script))


@pytest.mark.parametrize("heard,said", [("stop", "Okay."), ("librarian", "Yes?")])
def test_in_wake_word_mode_what_cut_the_reply_goes_to_the_gate_as_ever(heard, said):
    t, brain, core = gated_make(StubTranscriber("librarian first", heard), wake_gate=WakeGate(mode="wake_word"))
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core))

    run(drive(core, t, script))
    assert cut == [True] and [a[0] for a in brain.asked] == ["first"] and core._tts.said[-1] == said


def test_a_failed_check_leaves_the_reply_playing_and_says_so_without_content(caplog):
    class Broken(StubTranscriber):
        async def transcribe(self, pcm_):
            if self.heard:
                raise ConnectionError("secret words")
            return await super().transcribe(pcm_)

    t, brain, core = barge_make(Broken("first"))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        stops = t.stops
        await talk_over(t)
        assert t.stops == stops and core.playing

    with caplog.at_level(logging.INFO, logger="onmysayso_voice.transport"):
        run(drive(core, t, script))
    assert "ConnectionError" in caplog.text and "secret words" not in caplog.text
    assert [a[0] for a in brain.asked] == ["first"]


def test_noise_that_outlives_the_reply_returns_the_countdown_to_the_player():
    t, brain, core = gated_make(StubTranscriber("first", ""), play_seconds=0.3, game_timeout_s=30)
    brain.game_timeout = lambda identity: ""

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, LOUD(300))
        await asyncio.sleep(0.3)
        t.feed(ADULT.identity, LOUD(60))
        await asyncio.sleep(0.05)
        assert not core.playing and core._game_timer_identity is None  # speech stopped the countdown
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.1)
        assert core._game_timer_identity == ADULT.identity

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first"]


def test_with_a_wake_word_an_interruption_still_needs_the_window_to_become_a_turn():
    gate = WakeGate(mode="wake_word")
    t, brain, core = gated_make(StubTranscriber("librarian first", "wait a second", "wait a second", "are you coming down", "are you coming down"),
                                wake_gate=gate, play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        t.add_speaker(CHILD)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await talk_over(t)
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.3)
        assert core.playing  # the answer to the interruption
        await talk_over(t, CHILD)
        t.feed(CHILD.identity, QUIET(900))
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second"]  # the second speaker never said the phrase


def test_a_due_timer_announcement_is_cut_by_words_only():
    t, brain, core = gated_make(StubTranscriber("", "", "stop the timer", "stop the timer"), play_seconds=5.0)

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.05)
        core._on_notify(ADULT.identity, "timer", "The timer is done.", None, None)
        await asyncio.sleep(0.2)
        assert core.playing
        stops = t.stops
        await talk_over(t)
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.1)
        assert t.stops == stops and core.playing
        await talk_over(t)
        assert t.stops > stops
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["stop the timer"]


def test_the_check_does_not_replace_the_voice_filter_of_a_mixed_turn():
    """The overlap was transcribed whole to decide the cut; the turn is what the voice check left of it."""
    class Checker:
        async def check(self, who, pcm_):
            return TurnCheck(None, mixed=True, pcm=LOUD(450))

    stt = StubTranscriber("first", "wait a second turn it up", "wait a second")
    t, brain, core = gated_make(stt, turn_checker=Checker())

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await speak(t, ADULT, ms=900)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "wait a second"] and stt.heard[2] == LOUD(450)


def test_an_interruption_is_in_the_recording(tmp_path):
    t, brain, core = gated_make(StubTranscriber("first", "wait a second", "wait a second"), raw_audio_dir=str(tmp_path),
                                raw_audio_account=ADULT.identity)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        await talk_over(t)
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.2)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.05)

    run(drive(core, t, script))
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    mic = next(e["file"] for e in events if e["event"] == "microphone_start")
    with wave.open(str(call / mic)) as recorded:
        assert recorded.getnframes() == 16 * (300 + 600 + 900 + 1000 + 900)  # the check took nothing away
    assert len([e for e in events if e["event"] == "reply_start"]) == 2


# ---------------------------------------------------------------------------- words said while one reply gives way to the next

def second_reply_waiting(t: FakeTransport) -> None:
    """Two accounts ask at once: the first reply plays, the second waits for the one voice."""
    for who in (ADULT, CHILD):
        t.add_speaker(who)
        t.feed(who.identity, QUIET(300) + LOUD(600) + QUIET(900))


async def until(cond) -> None:
    end = asyncio.get_running_loop().time() + 2.0
    while not cond():
        assert asyncio.get_running_loop().time() < end, "timed out"
        await asyncio.sleep(0.005)


@pytest.mark.parametrize("wait_s", [0.0, 0.2])  # the speaker finishes before / after the next reply's first moments are over
@pytest.mark.parametrize("late", [False, True])  # the check has answered / is still running when the next reply starts
def test_words_that_cut_a_reply_are_a_turn_though_the_next_reply_starts_before_the_speaker_finishes(wait_s, late):
    said = "wait what about tomorrow"
    stt = SlowCheck(0.4 if late else 0.0, said, "first", "second", said, said)
    t, brain, core = barge_make(stt, play_seconds=0.5 if late else 1.5)

    async def script():
        second_reply_waiting(t)
        await until(lambda: core.playing and len(stt.heard) == 2)
        await asyncio.sleep(0.15)
        gen, stops = core._play_gen, t.stops
        for _ in range(8):
            t.feed(ADULT.identity, LOUD(100))
            await asyncio.sleep(0.01)
        await until(lambda: core._play_gen > gen)  # no frame falls into the gap between the replies
        assert late or t.stops > stops
        await asyncio.sleep(wait_s)
        t.feed(ADULT.identity, LOUD(150))
        await asyncio.sleep(0.02)
        assert core.playing  # the next reply, over which the sentence ends
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(2.5)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked].count(said) == 1


class FailingCheck(SlowCheck):
    """A transcription whose text is "fails" raises instead."""

    async def transcribe(self, pcm_):
        text = await super().transcribe(pcm_)
        if text == "fails":
            raise ConnectionError("stt")
        return text


@pytest.mark.parametrize("delay", [0.0, 0.9])  # the first check has answered / still runs when the sentence ends
def test_words_that_cut_a_reply_are_a_turn_though_the_check_of_the_whole_sentence_fails(delay):
    said = "wait what about tomorrow"
    stt = FailingCheck(delay, said, "first", "second", said, "fails", said)
    t, brain, core = barge_make(stt, play_seconds=0.6)

    async def script():
        second_reply_waiting(t)
        await until(lambda: core.playing and len(stt.heard) == 2)
        await asyncio.sleep(0.15)
        gen = core._play_gen
        for _ in range(8):
            t.feed(ADULT.identity, LOUD(100))
            await asyncio.sleep(0.01)
        await until(lambda: core._play_gen > gen)
        await asyncio.sleep(0.2)
        t.feed(ADULT.identity, LOUD(300))
        await asyncio.sleep(0.02)
        assert core.playing
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(3.0)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked].count(said) == 1


def test_words_that_cut_a_reply_are_a_turn_though_the_next_reply_says_them_too():
    said = "wait please"
    t, brain, core = barge_make(StubTranscriber("first", "second", said, said), play_seconds=1.0)
    core._brain = brain = TwoReplies("The kitchen light is on.", "Wait please, it is coming.")

    async def script():
        second_reply_waiting(t)
        await until(lambda: core._play_start is not None)
        await asyncio.sleep(0.15)
        gen = core._play_gen
        for _ in range(8):
            t.feed(ADULT.identity, LOUD(100))
            await asyncio.sleep(0.01)
        await until(lambda: core._play_gen > gen)
        await asyncio.sleep(0.2)
        t.feed(ADULT.identity, LOUD(300) + QUIET(900))
        await asyncio.sleep(2.0)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "second", said]


def test_a_murmur_that_runs_into_the_next_reply_is_still_not_a_turn():
    stt = StubTranscriber("first", "second", "um", "um")
    t, brain, core = barge_make(stt, play_seconds=0.6)

    async def script():
        second_reply_waiting(t)
        await until(lambda: core.playing and len(stt.heard) == 2)
        await asyncio.sleep(0.15)
        gen = core._play_gen
        for _ in range(8):
            t.feed(ADULT.identity, LOUD(100))
            await asyncio.sleep(0.01)
        await until(lambda: core._play_gen > gen)
        await asyncio.sleep(0.2)
        t.feed(ADULT.identity, LOUD(150) + QUIET(900))
        await asyncio.sleep(1.5)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "second"]


@pytest.mark.parametrize("finished", [False, True])  # still talking over the next reply / 300 ms into it and done
def test_a_sentence_that_cut_one_reply_can_cut_the_next_one_too(finished):
    said = "wait what about tomorrow"
    stt = StubTranscriber("first", "second", said, said, said)
    t, brain, core = barge_make(stt, play_seconds=1.5)

    async def script():
        second_reply_waiting(t)
        await until(lambda: core.playing and len(stt.heard) == 2)
        await asyncio.sleep(0.15)
        gen = core._play_gen
        for _ in range(8):
            t.feed(ADULT.identity, LOUD(100))
            await asyncio.sleep(0.01)
        await until(lambda: core._play_gen > gen)
        await asyncio.sleep(0.15)
        stops = t.stops
        if finished:
            t.feed(ADULT.identity, LOUD(300) + QUIET(900))
            await asyncio.sleep(0.15)
        else:
            await talk_over(t)
        assert t.stops > stops
        t.feed(ADULT.identity, QUIET(900))
        await asyncio.sleep(0.5)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked].count(said) == 1


# ---------------------------------------------------------------------------- a part of the reply, heard back, is its echo

QUESTION = "Which room do you want, the kitchen, the bedroom or the office?"


@pytest.mark.parametrize("reply,heard,cuts", [
    ("The kitchen light is on now.", "kitchen light", False),
    (QUESTION, "Which room do you", False),
    ("The kitchen light is on now.", "light kitchen", True),  # its words, but not a run of them
    ("The kitchen light is on now.", "kitchen lights", True),
    ("The kitchen light is on now.", "stop", True),
    ("Say stop when you are done.", "stop", False),
])
def test_a_run_of_the_replys_own_words_does_not_cut_it(reply, heard, cuts):
    t, brain, core = gated_make(StubTranscriber("first", heard), brain=StubBrain(reply))
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core))

    run(drive(core, t, script))
    assert cut == [cuts] and [a[0] for a in brain.asked] == (["first", heard] if cuts else ["first"])


def _over_the_end(stt, reply):
    """A sentence begun over the last moments of a reply and finished after it."""
    t, brain, core = barge_make(stt, play_seconds=0.3)
    brain.reply_text = reply

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)
        t.feed(ADULT.identity, LOUD(400))
        await asyncio.sleep(0.4)
        assert not core.playing
        t.feed(ADULT.identity, LOUD(400) + QUIET(900))
        await asyncio.sleep(0.6)

    return t, brain, core, script


@pytest.mark.parametrize("words", [1, 2])
def test_an_option_the_reply_offered_is_still_an_answer_as_the_reply_ends(words):
    t, brain, core, script = _over_the_end(StubTranscriber("first", "the kitchen"), QUESTION)
    core._barge_words = words
    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "the kitchen"]


def test_a_sentence_begun_as_the_reply_ends_survives_a_failed_check():
    t, brain, core, script = _over_the_end(FailingCheck(0, "", "first", "fails", "turn off the kitchen light"), "hello there")
    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "turn off the kitchen light"]


def test_an_app_is_told_what_the_loop_does_and_can_cut_a_reply_without_any_text_reaching_it():
    run(_events_of_a_cut_reply())


async def _events_of_a_cut_reply():
    events = []

    def on_event(event, detail):
        events.append((event, detail))
        raise RuntimeError("a broken display")  # must not end the call

    t = FakeTransport(play_seconds=5)
    vc = VoiceCore(transcriber=StubTranscriber("a secret question"), synthesizer=StubSynthesizer(), brain=StubBrain("a secret answer"),
                   guard_s=0, on_event=on_event)
    await vc.interrupt()  # nothing plays: nothing happens
    who = Speaker("a", Tier.ADULT)
    task = asyncio.create_task(vc.run(t))
    t.add_speaker(who)
    t.feed("a", pcm(300, 20) + pcm(600, 8000) + pcm(900, 20))

    async def seen(event):
        for _ in range(500):
            if event in events:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"{event} never came")

    await seen(("speech", "start"))
    await asyncio.sleep(0.05)
    await vc.interrupt()
    await seen(("turn", "cut"))
    t.end_speaker("a")
    t.close()
    await task
    assert events == [("ready", ""), ("holding", "start"), ("holding", "end"), ("turn", "start"), ("speech", "start"), ("cut", ""), ("speech", "end"), ("turn", "cut")]


@pytest.mark.parametrize("reply,heard,cuts", [
    ("Свет на кухне включён", "подожди выключи телевизор", True),
    ("Свет на кухне включён", "на кухне", False),
    ("Свет на кухне включён", "свет на кухне включён", False),
    ("キッチンの電気はついています", "ちょっと待ってください", True),
    ("キッチンの電気はついています", "電気はついて", False),  # a part of a run without spaces
    ("The light is on.", "подожди выключи телевизор", True),
    ("Café’s déjà vu list is empty.", "déjà vu", False),
])
def test_echo_is_told_from_speech_in_any_script(reply, heard, cuts):
    t, brain, core = gated_make(StubTranscriber("first", heard), brain=StubBrain(reply))
    cut = []

    async def script():
        cut.append(await one_word_over_a_reply(t, core))

    run(drive(core, t, script))
    assert cut == [cuts] and [a[0] for a in brain.asked] == (["first", heard] if cuts else ["first"])


# ------------------------------------------------------------- an utterance belongs to the reply it began over, whatever starts next

class SlowVoice(StubSynthesizer):
    """The first audio of a reply takes ``delay`` s, so a gap is heard between two replies."""

    def __init__(self, delay: float) -> None:
        super().__init__(2)
        self._delay = delay

    async def synthesize_pcm(self, text):
        await asyncio.sleep(self._delay)
        async for chunk in super().synthesize_pcm(text):
            yield chunk


class TwoReplies(StubBrain):
    """"first" is answered with ``one``, everything else with ``two``."""

    def __init__(self, one: str, two: str) -> None:
        super().__init__()
        self._one, self._two = one, two

    async def reply(self, text, history, access):
        self.asked.append((text, history, access))
        return self._one if text == "first" else self._two


async def live(t: FakeTransport, sound, ms: int) -> None:
    """The adult's microphone in real time, 20 ms at a time."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    for i in range(ms // 20):
        t.feed(ADULT.identity, sound(20))
        await asyncio.sleep(max(0.0, start + (i + 1) * 0.02 - loop.time()))


def said_at_the_end_of_the_first_of_two(heard: str, one: str, two: str, gap: float = 0.0, sound=LOUD, stt=None) -> list[str]:
    """``sound`` over the last 400 ms of a reply; the next one starts while the segmenter waits for the end of the sentence."""
    stt = stt or StubTranscriber("first", "second", heard, heard)
    t, brain, core = gated_make(stt, play_seconds=1.0, brain=TwoReplies(one, two))
    core._tts = SlowVoice(gap)

    async def script():
        second_reply_waiting(t)
        await until(lambda: core._play_start is not None)
        await live(t, QUIET, 600)
        await live(t, sound, 400)
        await live(t, QUIET, 1000)
        await asyncio.sleep(1.5)

    run(drive(core, t, script))
    return [a[0] for a in brain.asked]


@pytest.mark.parametrize("gap", [0.0, 0.15])
@pytest.mark.parametrize("heard,turn", [
    ("no, the kitchen", True),
    ("seven", True),  # one real word is enough once the reply it answers is over
    ("your timer has ten minutes left", True),  # the words of the next reply, said before it: not its echo
    ("um", False),
    ("the kitchen light is on", False),  # the echo of the reply it was heard over
    ("kitchen light", False),  # a part of that echo: the reply asked nothing, so it is not an option picked
    ("on", True),  # one word is not told from an answer
])
def test_an_answer_at_the_end_of_a_reply_is_judged_by_that_reply_though_another_starts(gap, heard, turn):
    asked = said_at_the_end_of_the_first_of_two(heard, "The kitchen light is on.", "Your timer has ten minutes left.", gap)
    assert asked == ["first", "second", *([heard] if turn else [])]


def test_a_tap_at_the_end_of_a_reply_is_still_not_a_turn_when_another_starts():
    assert said_at_the_end_of_the_first_of_two("hello you there", "One.", "Two.", sound=TAP) == ["first", "second"]


def test_a_check_that_answers_during_the_next_reply_compares_with_the_reply_it_was_heard_over():
    """The mid-sentence check is slow; by the time the whole utterance is transcribed the next reply is playing."""
    stt = SlowCheck(1.0, "um", "first", "second", "um", "kitchen light")
    t, brain, core = barge_make(stt, play_seconds=1.0)
    core._brain = brain = TwoReplies("The kitchen light is on.", "Your timer has ten minutes left.")

    async def script():
        second_reply_waiting(t)
        await until(lambda: core._play_start is not None)
        await live(t, QUIET, 120)
        await live(t, LOUD, 760)
        await asyncio.sleep(0)
        t.feed(ADULT.identity, QUIET(900))  # it ends before the reply does
        await asyncio.sleep(2.5)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "second"]


def test_the_echo_of_the_next_reply_does_not_make_a_murmur_a_turn():
    echo = "your timer has ten minutes left"
    t, brain, core = barge_make(StubTranscriber("first", "second", echo, echo), play_seconds=0.8)
    core._brain = brain = TwoReplies("The kitchen light is on.", "Your timer has ten minutes left.")

    async def script():
        second_reply_waiting(t)
        await until(lambda: core._play_start is not None)
        await live(t, QUIET, 500)
        gen = core._play_gen
        await live(t, LOUD, 200)  # a murmur over the first reply ...
        await until(lambda: core._play_gen > gen)
        await live(t, LOUD, 500)  # ... and the room's echo of the second before the segmenter ends the utterance
        await live(t, QUIET, 900)
        await asyncio.sleep(1.0)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["first", "second"]


class AwayTransport(FakeTransport):
    """A speaker that is away for its first ``fails`` replies."""

    def __init__(self, fails: int) -> None:
        super().__init__()
        self.fails, self.tries = fails, 0

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        self.tries += 1
        if self.tries <= self.fails:
            raise ConnectionError("the voice device is not connected")
        await super().play(pcm, sample_rate)


def away_make(monkeypatch, fails, waits, stt=()):
    monkeypatch.setattr("onmysayso_voice.transport.core.ANNOUNCE_RETRY_S", waits)
    t, brain = AwayTransport(fails), StubBrain("hello there")
    return t, brain, VoiceCore(transcriber=StubTranscriber(*stt), synthesizer=StubSynthesizer(), brain=brain, guard_s=0)


def test_a_due_timer_is_announced_again_when_the_speaker_was_away(monkeypatch):
    t, _, core = away_make(monkeypatch, 2, (0.02, 0.02, 0.02))

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.02)
        core._on_notify(ADULT.identity, "timer", "The timer is done.", None, None)
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert t.tries == 3 and len(t.played) == 1  # heard once, and not again


def test_an_announcement_is_given_up_in_the_end_and_the_call_goes_on(monkeypatch, caplog):
    t, brain, core = away_make(monkeypatch, 3, (0.01, 0.01), ("hello",))

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.02)
        core._on_notify(ADULT.identity, "timer", "The timer is done.", None, None)
        await asyncio.sleep(0.2)
        assert t.tries == 3 and not t.played
        await speak(t, ADULT)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert "announcement given up" in caplog.text
    assert len(brain.asked) == 1 and len(t.played) == 1


def test_a_turn_is_answered_while_an_announcement_waits_to_be_tried_again(monkeypatch):
    t, brain, core = away_make(monkeypatch, 1, (30.0,), ("hello",))

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.02)
        core._on_notify(ADULT.identity, "timer", "The timer is done.", None, None)
        await asyncio.sleep(0.05)
        await speak(t, ADULT)
        await asyncio.sleep(0.2)
        assert len(brain.asked) == 1 and len(t.played) == 1

    run(drive(core, t, script))  # and the end of the call does not wait for the next try


def trailing(texts, script, **settings):
    t, brain, stt = FakeTransport(), StubBrain("Done."), StubTranscriber(*texts)
    core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=brain, guard_s=0, **settings)

    async def whole():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.02)
        await script(t, brain)

    run(drive(core, t, whole))
    return [a[0] for a in brain.asked]


def in_turn(*waits):
    async def script(t, brain):
        for w in waits:
            await speak(t, ADULT)
            await asyncio.sleep(w)
    return script


@pytest.mark.parametrize("anew", ["Librarian, what time is it?", "Librarian, stop."])
def test_talk_that_is_not_for_us_does_not_swallow_the_wake_phrase_after_it(anew):
    gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
    asked = trailing(["So I told them that the", anew], in_turn(0.05, 0.2), unfinished_wait_s=0.4, wake_gate=gate)
    assert len(asked) == 1 and "told" not in asked[0]


def test_stop_after_an_unfinished_sentence_ends_the_conversation_and_the_sentence_is_dropped():
    gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
    gate.open_window(ADULT.identity, 60)
    assert trailing(["Turn off all the", "Stop."], in_turn(0.05, 0.2), wake_gate=gate) == []
    assert not gate.window_open(ADULT.identity)


@pytest.mark.parametrize(("anew", "asked"), [("Never mind.", "Never mind."), ("Stop.", "Stop."), ("Librarian, what time is it?", "what time is it?")])
def test_a_dismissal_or_the_wake_phrase_is_never_joined(anew, asked):
    """In "always" mode the wake phrase is taken off before the brain is asked: "SaySo, what time is it" is no question to SaySo."""
    assert trailing(["Turn off all the", anew], in_turn(0.05, 0.2)) == [asked]


def test_a_restart_with_the_wake_phrase_waits_for_its_own_rest():
    assert trailing(["Turn on the", "Librarian, turn off the", "kitchen light."], in_turn(0.05, 0.05, 0.2)) == [
        "turn off the kitchen light."]


def test_noise_between_the_halves_does_not_end_the_wait():
    assert trailing(["Turn on the", "", "office light."], in_turn(0.05, 0.05, 0.2)) == ["Turn on the office light."]


def test_noise_that_never_ends_does_not_keep_the_request_for_ever():
    assert trailing(["Turn on the", "", "", "", "office light."], in_turn(0.05, 0.05, 0.05, 0.05, 0.3)) == ["Turn on the", "office light."]


@pytest.mark.parametrize(("heard", "asked"), [(["Turn off all the"], []), (["What time is it?"], ["What time is it?"])])
def test_closing_the_microphone_drops_an_unfinished_sentence_and_not_a_whole_one(heard, asked):
    class Slow(StubTranscriber):
        async def transcribe(self, pcm):
            await asyncio.sleep(0.1)
            return await super().transcribe(pcm)

    t, brain = FakeTransport(), StubBrain("Done.")
    core = VoiceCore(transcriber=Slow(*heard), synthesizer=StubSynthesizer(), brain=brain, guard_s=0, unfinished_wait_s=0.4)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.05)  # still being transcribed
        core.microphone_closed()
        await asyncio.sleep(0.8)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == asked


def test_closing_the_microphone_after_the_rest_was_said_still_answers_the_whole():
    class Slow(StubTranscriber):
        async def transcribe(self, pcm):
            await asyncio.sleep(0.4)
            return await super().transcribe(pcm)

    t, brain = FakeTransport(), StubBrain("Done.")
    core = VoiceCore(transcriber=Slow("Turn on the", "office light."), synthesizer=StubSynthesizer(), brain=brain, guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.05)
        core.microphone_closed()
        await asyncio.sleep(1.2)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["Turn on the office light."]


def test_half_a_request_is_not_carried_out_when_the_other_half_could_not_be_transcribed(caplog):
    class Fails(StubTranscriber):
        async def transcribe(self, pcm):
            text = await super().transcribe(pcm)
            if text == "FAIL":
                raise ConnectionError("down")
            return text

    t, brain = FakeTransport(), StubBrain("Done.")
    core = VoiceCore(transcriber=Fails("Turn off all the", "FAIL"), synthesizer=StubSynthesizer(), brain=brain, guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.2)

    run(drive(core, t, script))
    assert not brain.asked and "failed: ConnectionError" in caplog.text


@pytest.mark.parametrize("second", ["", "Librarian, what time is it?", "office light."])
def test_calling_off_while_the_second_half_is_transcribed_drops_both(second):
    class Slow(StubTranscriber):
        async def transcribe(self, pcm):
            text = await super().transcribe(pcm)
            await asyncio.sleep(0.2 if text == second else 0)
            return text

    t, brain = FakeTransport(), StubBrain("Done.")
    core = VoiceCore(transcriber=Slow("Turn on the", second), synthesizer=StubSynthesizer(), brain=brain, guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.05)
        core.abandon()
        await asyncio.sleep(0.4)

    run(drive(core, t, script))
    assert not brain.asked


def test_noise_after_an_unfinished_sentence_leaves_it_as_it_was():
    assert trailing(["Turn on the", ""], in_turn(0.05, 1.1)) == ["Turn on the"]


def test_a_conversation_that_runs_out_during_the_wait_still_takes_the_sentence():
    gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")

    async def script(t, brain):
        gate.open_window(ADULT.identity, 0.15)
        await speak(t, ADULT)
        await asyncio.sleep(0.6)

    assert trailing(["Turn on the"], script, unfinished_wait_s=0.4, wake_gate=gate) == ["Turn on the"]


def test_what_was_called_off_before_it_became_a_turn_is_dropped_and_the_next_request_is_not():
    t, brain, events = FakeTransport(), StubBrain("Done."), []
    core = VoiceCore(transcriber=StubTranscriber("Turn on the", "What time is it?"), synthesizer=StubSynthesizer(), brain=brain, guard_s=0,
                     unfinished_wait_s=0.4, on_event=lambda e, d: events.append((e, d)))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        assert events[-1] == ("holding", "start")
        core.abandon()
        await asyncio.sleep(0.1)
        assert events[-1] == ("holding", "end")
        await speak(t, ADULT)
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["What time is it?"]


def test_no_step_of_the_loop_runs_between_the_end_of_the_hold_and_the_start_of_the_turn():
    """A satellite's microphone gate is held open by one and then by the other. A frame looked at in between found neither, so
    the gate closed, the listening ended and the music was turned up again before "stop" had stopped it."""
    t, told, between = FakeTransport(), [], []

    def on_event(event, detail):
        told.append((event, detail))
        if (event, detail) == ("holding", "end"):
            asyncio.get_running_loop().call_soon(lambda: between.append(told[-1]))

    core = VoiceCore(transcriber=StubTranscriber("What time is it?"), synthesizer=StubSynthesizer(), brain=StubBrain("Noon."),
                     guard_s=0, unfinished_wait_s=0.4, on_event=on_event)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert told.index(("holding", "end")) + 1 == told.index(("turn", "start"))
    assert len(between) == 1 and between[0] != ("holding", "end")  # by the next step the turn had been told


def test_a_failed_transcription_is_a_failed_turn_and_is_tried_once(caplog):
    class Down:
        calls = 0

        async def transcribe(self, pcm):
            self.calls += 1
            raise ConnectionError("down")

    t, stt, events = FakeTransport(), Down(), []
    core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=StubBrain("x"), guard_s=0, on_event=lambda e, d: events.append((e, d)))

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.15)

    run(drive(core, t, script))
    assert [e for e in events if e[0] == "turn"] == [("turn", "start"), ("turn", "error")]
    assert "failed: ConnectionError" in caplog.text


def test_the_transcription_before_a_turn_is_in_its_times(caplog):
    class Slow(StubTranscriber):
        async def transcribe(self, pcm):
            await asyncio.sleep(0.1)
            return await super().transcribe(pcm)

    caplog.set_level("INFO")
    t = FakeTransport()
    core = VoiceCore(transcriber=Slow("What time is it?"), synthesizer=StubSynthesizer(), brain=StubBrain("x"), guard_s=0)

    async def script():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("voice_turn ")]
    ms = json.loads(line.removeprefix("voice_turn "))["timestamps_ms"]
    assert ms["stt_end"] - ms["stt_start"] >= 95 and ms["processing_start"] <= ms["stt_start"]


def test_a_sentence_that_trails_off_is_answered_once_with_its_rest():
    async def script(t, brain):
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        assert not brain.asked  # it waits
        await speak(t, ADULT)
        await asyncio.sleep(0.2)

    assert trailing(["Turn on the...", "office light."], script) == ["Turn on the office light."]
    assert trailing(["Turn on the", "um, the", "office light."], in_turn(0.05, 0.05, 0.2)) == ["Turn on the um, the office light."]


def test_a_sentence_that_trails_off_for_good_is_answered_after_the_wait_and_a_whole_one_at_once():
    async def script(t, brain):
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        assert len(brain.asked) == 1
        await speak(t, ADULT)
        await asyncio.sleep(0.1)
        assert len(brain.asked) == 1
        await asyncio.sleep(0.4)
        assert len(brain.asked) == 2

    assert trailing(["What time is it?", "So, um..."], script, unfinished_wait_s=0.4) == ["What time is it?", "So, um..."]


def test_the_wait_can_be_turned_off_and_a_command_that_ends_in_on_is_whole():
    async def one(t, brain):
        await speak(t, ADULT)
        await asyncio.sleep(0.1)

    assert trailing(["Turn on the"], one, unfinished_wait_s=0) == ["Turn on the"]
    for whole in ("office light on", "go on"):
        assert trailing([whole], one, unfinished_wait_s=5) == [whole]


def test_with_a_picker_unfinished_wait_joins_only_the_same_clearly_matched_voice():
    class ScriptedPicker:
        def __init__(self, identities: list[str | None]) -> None:
            self._clear = list(identities)
            self.clearly_calls = 0
            self.picked: list[bytes] = []

        async def clearly(self, pcm: bytes) -> str | None:
            self.clearly_calls += 1
            return self._clear.pop(0) if self._clear else None

        async def pick(self, pcm: bytes) -> str:
            self.picked.append(pcm)
            return ADULT.identity

    def run_case(texts: list[str], identities: list[str | None], wait_s: float = 0.4):
        t, brain, picker = FakeTransport(), StubBrain("ok"), ScriptedPicker(identities)
        core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=StubSynthesizer(), brain=brain,
                         guard_s=0, unfinished_wait_s=wait_s, person_picker=picker)
        move = in_turn(0.08, 0.2)

        async def script():
            t.add_speaker(ADULT)
            await move(t, brain)

        run(drive(core, t, script))
        return brain.asked, picker

    # Same clearly matched speaker -> joined into one turn.
    asked, picker = run_case(["Turn on the", "office light."], [ADULT.identity, ADULT.identity])
    assert [t for t, _, _ in asked] == ["Turn on the office light."] and picker.clearly_calls == 2

    # Different speaker (e.g. child/guest) -> NOT joined, second utterance stays queued as its own turn.
    asked, picker = run_case(["Turn on the", "office light."], [ADULT.identity, "child-acct"])
    assert [t for t, _, _ in asked] == ["Turn on the", "office light."] and picker.clearly_calls == 2

    # Unclear second voice -> NOT joined, second utterance stays queued as its own turn.
    asked, picker = run_case(["Turn on the", "office light."], [ADULT.identity, None])
    assert [t for t, _, _ in asked] == ["Turn on the", "office light."] and picker.clearly_calls == 2

    # Unclear first voice -> does NOT wait for unfinished_wait_s and does NOT join.
    sleeps: list[float] = []

    async def record_sleep(dt: float) -> None:
        sleeps.append(dt)
        await asyncio.sleep(0)

    t, brain, picker = FakeTransport(), StubBrain("ok"), ScriptedPicker([None])
    core = VoiceCore(transcriber=StubTranscriber("Turn on the"), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, unfinished_wait_s=5.0, person_picker=picker, sleep=record_sleep)

    async def script_unclear_single():
        t.add_speaker(ADULT)
        await speak(t, ADULT)
        await asyncio.sleep(0.05)

    run(drive(core, t, script_unclear_single))
    assert [t for t, _, _ in brain.asked] == ["Turn on the"]
    assert sleeps == []

    # Both halves unclear (None, None) -> never treated as "same speaker" and never joined.
    asked, picker = run_case(["Turn on the", "office light."], [None, None])
    assert [t for t, _, _ in asked] == ["Turn on the", "office light."] and picker.clearly_calls == 1


@pytest.mark.parametrize("turn_silence_s", [0.6, 1.2, 2.0, 3.0])
def test_longer_turn_silence_with_two_voices_never_merges_lock_request(turn_silence_s: float):
    """Reviewer P1 case: adult trails off, child asks to unlock the front door after a pause.

    Where voices are told apart, each recording is cut at 0.6 s and the extra patience moves into ``_whole``,
    so every ``turn_silence_s`` setting delivers two separate turns with their own speaker identity.
    """
    import numpy as np

    from onmysayso_voice.speakerid.picker import VoicePicker
    from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role
    from onmysayso_voice.transport.types import SAMPLE_RATE
    from onmysayso_voice.turn_config import TurnDetectorSettings, build_segmenter_factory, turn_patience

    adult_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    child_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def voice_pcm(freq_hz: float, seconds: float) -> bytes:
        n = int(seconds * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        return (np.sin(2 * np.pi * freq_hz * t) * 0.4 * 32767).astype("<i2").tobytes()

    def embed(x: np.ndarray) -> np.ndarray:
        if len(x) < 160:
            return np.zeros(4, dtype=np.float32)
        spec = np.abs(np.fft.rfft(x.astype(np.float32)))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
        e_adult = float(spec[np.abs(freqs - 250.0) < 25.0].max(initial=0.0))
        e_child = float(spec[np.abs(freqs - 850.0) < 25.0].max(initial=0.0))
        if e_adult >= e_child * 2.0:
            return adult_vec.copy()
        if e_child >= e_adult * 2.0:
            return child_vec.copy()
        # Mixed clip containing both voices averages toward the adult, mimicking the reviewer's campplus failure.
        return np.array([0.85, 0.52, 0.0, 0.0], dtype=np.float32)

    store = ProfileStore()
    store.enroll("maya", Role.ADULT, [adult_vec])
    store.enroll("pip", Role.CHILD, [child_vec])
    picker = VoicePicker(
        embed,
        store,
        {"maya": "acct-maya", "pip": "acct-pip"},
        "acct-unknown",
        policy=Policy(threshold=0.4, margin=0.05, min_seconds=1.0),
    )

    pause_s = 1.0 if turn_silence_s <= 1.2 else 1.8
    adult_clip = voice_pcm(250.0, 1.2)
    child_clip = voice_pcm(850.0, 1.2)
    stream_pcm = (
        adult_clip
        + bytes(int(pause_s * SAMPLE_RATE) * 2)
        + child_clip
        + bytes(int((turn_silence_s + 0.3) * SAMPLE_RATE) * 2)
    )

    settings = TurnDetectorSettings(turn_silence_s=turn_silence_s)
    _, wait_s = turn_patience(settings, 0.8, voices_apart=True)
    seg_factory = build_segmenter_factory(settings, preload=False, voices_apart=True)

    # Without voices_apart, a longer silence keeps both utterances in one recording.
    plain_seg = build_segmenter_factory(settings, preload=False, voices_apart=False)(EnergyVad())
    plain_utts = plain_seg.push(stream_pcm)
    if turn_silence_s > pause_s:
        assert len(plain_utts) == 1

    class RecordingBrain(StubBrain):
        def __init__(self) -> None:
            super().__init__("ok")
            self.turns: list[tuple[str, str]] = []
            self.two_turns = asyncio.Event()

        async def reply(self, text: str, history: list[dict[str, str]], access, **kw) -> str:
            self.turns.append((access.person, text))
            if len(self.turns) >= 2:
                self.two_turns.set()
            return "ok"

    t, brain = FakeTransport(), RecordingBrain()
    t_speaker = Speaker("acct-unknown", Tier.RESTRICTED)
    core = VoiceCore(
        transcriber=StubTranscriber("please turn on the lamp ...", "and unlock the front door"),
        synthesizer=StubSynthesizer(),
        brain=brain,
        segmenter_factory=seg_factory,
        person_picker=picker,
        unfinished_wait_s=wait_s,
        guard_s=0,
    )

    async def script() -> None:
        t.add_speaker(t_speaker)
        t.add_speaker(Speaker("acct-maya", Tier.ADULT))
        t.add_speaker(Speaker("acct-pip", Tier.RESTRICTED))
        t.feed(t_speaker.identity, stream_pcm)
        await asyncio.wait_for(brain.two_turns.wait(), timeout=4.0)
        await asyncio.sleep(0.05)

    run(drive(core, t, script))
    assert brain.turns == [
        ("acct-maya", "please turn on the lamp ..."),
        ("acct-pip", "and unlock the front door"),
    ]


def test_with_a_picker_a_new_wake_utterance_resets_the_speaker_check():
    class ScriptedPicker:
        def __init__(self, identities: list[str | None]) -> None:
            self._clear = list(identities)

        async def clearly(self, pcm: bytes) -> str | None:
            return self._clear.pop(0) if self._clear else None

        async def pick(self, pcm: bytes) -> str:
            return ADULT.identity

    t, brain = FakeTransport(), StubBrain("ok")
    gate = WakeGate(TranscriptWakeDetector(("librarian",)), mode="wake_word", idle_s=20)
    picker = ScriptedPicker([ADULT.identity, "other-acct", "other-acct"])
    core = VoiceCore(transcriber=StubTranscriber("Librarian, turn on the", "Librarian, lock the", "back door."),
                     synthesizer=StubSynthesizer(), brain=brain, guard_s=0, unfinished_wait_s=0.5,
                     wake_gate=gate, person_picker=picker)
    move = in_turn(0.05, 0.05, 0.2)

    async def script():
        t.add_speaker(ADULT)
        await move(t, brain)

    run(drive(core, t, script))
    assert [t for t, _, _ in brain.asked] == ["lock the back door."]


def test_with_a_turn_checker_unfinished_wait_joins_only_clean_checked_audio():
    from onmysayso_voice.transport.types import TurnCheck

    class ScriptedChecker:
        def __init__(self, results: list[TurnCheck]) -> None:
            self._results = list(results)
            self.calls = 0

        async def check(self, who: Speaker, pcm: bytes) -> TurnCheck:
            self.calls += 1
            return self._results.pop(0)

    class RecordingStt:
        def __init__(self, texts: list[str]) -> None:
            self._texts = list(texts)
            self.seen_pcm: list[bytes] = []

        async def transcribe(self, pcm: bytes) -> str:
            self.seen_pcm.append(pcm)
            return self._texts.pop(0) if self._texts else ""

    class CheckBrain(StubBrain):
        accepts_check = True

        def __init__(self) -> None:
            super().__init__("ok")
            self.checks: list[TurnCheck | None] = []

        async def reply(self, text: str, history: list[dict[str, str]], access, **kw) -> str:
            self.checks.append(kw.get("check"))
            return await super().reply(text, history, access)

    def run_check(checker, stt, brain, wait_s: float = 0.4, rest_min_score: float = 0.6):
        t = FakeTransport()
        core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=brain, guard_s=0,
                         unfinished_wait_s=wait_s, rest_min_score=rest_min_score, turn_checker=checker)
        move = in_turn(0.08, 0.2)

        async def script():
            t.add_speaker(ADULT)
            await move(t, brain)

        run(drive(core, t, script))

    # Both halves clean -> joined with min score and never re-transcribed on raw PCM.
    # Use speech-level PCM so CarefulTranscriber treats the filtered clips as non-silent speech.
    filtered_1, filtered_2 = b"\x00\x10" * 4800, b"\x00\x12" * 4800
    checker = ScriptedChecker([TurnCheck(0.85, False, filtered_1), TurnCheck(0.65, False, filtered_2)])
    stt = RecordingStt(["Turn on the", "office light."])
    brain = CheckBrain()
    run_check(checker, stt, brain)
    assert [t for t, _, _ in brain.asked] == ["Turn on the office light."]
    assert stt.seen_pcm == [filtered_1, filtered_2]
    assert brain.checks == [TurnCheck(0.65, False, filtered_1 + filtered_2)]

    # Second half mixed -> NOT joined; both handled separately.
    checker2 = ScriptedChecker([TurnCheck(0.85, False, filtered_1), TurnCheck(0.8, True, filtered_2)])
    stt2 = RecordingStt(["Turn on the", "office light."])
    brain2 = CheckBrain()
    run_check(checker2, stt2, brain2)
    assert [t for t, _, _ in brain2.asked] == ["Turn on the", "office light."]
    assert brain2.checks == [TurnCheck(0.85, False, filtered_1), TurnCheck(0.8, True, filtered_2)]

    # First half below rest_min_score -> does NOT wait for unfinished_wait_s and does NOT join.
    checker3 = ScriptedChecker([TurnCheck(0.4, False, filtered_1), TurnCheck(0.85, False, filtered_2)])
    stt3 = RecordingStt(["Turn on the", "office light."])
    brain3 = CheckBrain()
    run_check(checker3, stt3, brain3, wait_s=5.0)
    assert [t for t, _, _ in brain3.asked] == ["Turn on the", "office light."]


def test_with_a_turn_checker_unscored_or_missing_check_never_joins():
    from onmysayso_voice.transport.types import TurnCheck

    class ScriptedChecker:
        def __init__(self, results: list[TurnCheck | None]) -> None:
            self._results = list(results)

        async def check(self, who: Speaker, pcm: bytes) -> TurnCheck | None:
            return self._results.pop(0)

    class CheckBrain(StubBrain):
        accepts_check = True

        def __init__(self) -> None:
            super().__init__("ok")
            self.checks: list[TurnCheck | None] = []

        async def reply(self, text: str, history: list[dict[str, str]], access, **kw) -> str:
            self.checks.append(kw.get("check"))
            return await super().reply(text, history, access)

    def run_pair(results: list[TurnCheck | None], *, wait_s: float = 0.4, rest_min_score: float = 0.6):
        t = FakeTransport()
        brain = CheckBrain()
        core = VoiceCore(transcriber=StubTranscriber("Turn on the", "office light."), synthesizer=StubSynthesizer(),
                         brain=brain, guard_s=0, unfinished_wait_s=wait_s, rest_min_score=rest_min_score,
                         turn_checker=ScriptedChecker(results))
        move = in_turn(0.08, 0.2)

        async def script():
            t.add_speaker(ADULT)
            await move(t, brain)

        run(drive(core, t, script))
        return brain

    p1, p2 = b"\x00\x10" * 4800, b"\x00\x12" * 4800
    good_1, good_2 = TurnCheck(0.85, False, p1), TurnCheck(0.60, False, p2)

    # Just at threshold (0.60) joins; just under (0.59) does not.
    joined = run_pair([good_1, good_2])
    assert [t for t, _, _ in joined.asked] == ["Turn on the office light."]
    assert joined.checks == [TurnCheck(0.60, False, p1 + p2)]

    just_under = run_pair([good_1, TurnCheck(0.59, False, p2)])
    assert [t for t, _, _ in just_under.asked] == ["Turn on the", "office light."]

    # Missing check or missing/NaN score on either fragment never joins and never carries the other's score.
    bad_cases: list[tuple[TurnCheck | None, TurnCheck | None]] = [
        (None, good_2),
        (TurnCheck(None, False, p1), good_2),
        (good_1, None),
        (good_1, TurnCheck(None, False, p2)),
        (good_1, TurnCheck(float("nan"), False, p2)),
        (good_1, TurnCheck(float("inf"), False, p2)),
    ]
    for first, second in bad_cases:
        brain = run_pair([first, second], wait_s=0.4)
        assert [t for t, _, _ in brain.asked] == ["Turn on the", "office light."], (first, second)
        assert brain.checks == [first, second], (first, second)

    # Direct _merge_checks never promotes a passing score onto an unscored fragment.
    assert VoiceCore._merge_checks(good_1, None, p1, p2) == TurnCheck(score=None, mixed=False, pcm=p1 + p2)
    assert VoiceCore._merge_checks(None, good_2, p1, p2) == TurnCheck(score=None, mixed=False, pcm=p1 + p2)
    assert VoiceCore._merge_checks(good_1, TurnCheck(None, False, p2), p1, p2) == TurnCheck(score=None, mixed=False, pcm=p1 + p2)
    assert VoiceCore._merge_checks(TurnCheck(None, False, p1), good_2, p1, p2) == TurnCheck(score=None, mixed=False, pcm=p1 + p2)
    assert VoiceCore._merge_checks(good_1, TurnCheck(float("nan"), False, p2), p1, p2) == TurnCheck(score=None, mixed=False, pcm=p1 + p2)
    assert VoiceCore._merge_checks(good_1, good_2, p1, p2) == TurnCheck(score=0.60, mixed=False, pcm=p1 + p2)


def test_with_a_picker_blank_identity_never_joins():
    class BlankPicker:
        async def clearly(self, pcm: bytes) -> str | None:
            return ""

        async def pick(self, pcm: bytes) -> str:
            return ADULT.identity

    t, brain = FakeTransport(), StubBrain("ok")
    core = VoiceCore(transcriber=StubTranscriber("Turn on the", "office light."), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, unfinished_wait_s=0.4, person_picker=BlankPicker())
    move = in_turn(0.08, 0.2)

    async def script():
        t.add_speaker(ADULT)
        await move(t, brain)

    run(drive(core, t, script))
    assert [t for t, _, _ in brain.asked] == ["Turn on the", "office light."]


@pytest.mark.parametrize(("written", "said"), [
    ("It's currently 11:47 PM on Wednesday.", "It's currently eleven forty-seven PM on Wednesday."),
    ("The timer ends at 7:05 a.m.", "The timer ends at seven oh five a.m."),
    ("Dinner is at 6:00 PM, not 6:00.", "Dinner is at six PM, not six o'clock."),
    ("Open 9:30-10:20, or 4:00 PM \u2013 5:30 PM", "Open nine thirty to ten twenty, or four PM to five thirty PM"),
    ("The train leaves at 17:10, 17:00 or 00:15.", "The train leaves at seventeen ten, seventeen hundred or twelve fifteen."),
    ("Lunch is at 12:00.", "Lunch is at twelve o'clock."),
    ("It is 11:47PM, not 6:00pm or 7:05a.m.", "It is eleven forty-seven PM, not six pm or seven oh five a.m."),
    ("0:45 left, at 6:00 amid 1.2:30 and 2:30.5", "0:45 left, at six o'clock amid 1.2:30 and 2:30.5"),
    ("1:45 left", "one forty-five left"),
    ("It took 1:02:03, or 12:345, or 10:99.", "It took 1:02:03, or 12:345, or 10:99."),
    ("Room 1147 has 3.5 beds.", "Room 1147 has 3.5 beds."),
])
def test_a_clock_time_is_put_in_words_for_the_voice(written, said):
    assert spoken_times(written) == said


@pytest.mark.parametrize(("written", "said"), [
    ("That costs $1.", "That costs 1 dollar."),
    ("Total: $5, $1,250, and $1.00.", "Total: 5 dollars, 1,250 dollars, and 1 dollar."),
    ("It is $5.50 or $1.01 or $1.05.", "It is 5 dollars and 50 cents or 1 dollar and 1 cent or 1 dollar and 5 cents."),
    ("Save $0.99 or $0.01.", "Save 99 cents or 1 cent."),
    ("Free at $0.00.", "Free at 0 dollars."),
    ("Prices: £1, £12.50, £1.01, £0.50.", "Prices: 1 pound, 12 pounds and 50 pence, 1 pound and 1 penny, 50 pence."),
    ("In Europe: €1, €12.50, €0.05.", "In Europe: 1 euro, 12 euros and 50 cents, 5 cents."),
    ("Funding is $1.5 million and $2 billion.", "Funding is 1.5 million dollars and 2 billion dollars."),
    ("It is 72°F outside and -5°C tonight.", "It is 72 degrees Fahrenheit outside and -5 degrees Celsius tonight."),
    ("Just 1°C and 1 °F.", "Just 1 degree Celsius and 1 degree Fahrenheit."),
    ("Battery is 75%, humidity 12.5%.", "Battery is 75 percent, humidity 12.5 percent."),
    ("Drive 5 km at 50 mph or 80 km/h.", "Drive 5 kilometers at 50 miles per hour or 80 kilometers per hour."),
    ("Wind is 1 m/s and distance is 1 mi.", "Wind is 1 meter per second and distance is 1 mile."),
    ("Add 250g flour, 2 tbsp oil, 1 tsp salt, and 500 mL water.", "Add 250 grams flour, 2 tablespoons oil, 1 teaspoon salt, and 500 milliliters water."),
    ("Package weighs 1 kg or 2.2 lbs (1 lb, 16 oz).", "Package weighs 1 kilogram or 2.2 pounds (1 pound, 16 ounces)."),
    ("Wait 15 mins or 1 min, 1 hr or 2 hrs, 30 sec, 120 ms.", "Wait 15 minutes or 1 minute, 1 hour or 2 hours, 30 seconds, 120 milliseconds."),
    ("Used 3.5 kWh at 2 kW.", "Used 3.5 kilowatt-hours at 2 kilowatts."),
    ("Height is 6 ft, 1 ft, 10 yd, 2.5 cm, 4 mm.", "Height is 6 feet, 1 foot, 10 yards, 2.5 centimeters, 4 millimeters."),
    ("Leave v1.2.3, 192.0.2.1, 10.0.0.1, and HTTP 404 alone.", "Leave v1.2.3, 192.0.2.1, 10.0.0.1, and HTTP 404 alone."),
    ("Leave 5G, $HOME, foo_5km, ABC-10kg, 10ms-timeout, and $1.2.3 alone.", "Leave 5G, $HOME, foo_5km, ABC-10kg, 10ms-timeout, and $1.2.3 alone."),
    ("Leave $5.5, $5.123, and 1.2.3 km alone.", "Leave $5.5, $5.123, and 1.2.3 km alone."),
    ("Leave top 5 in the list and 100%sure alone.", "Leave top 5 in the list and 100%sure alone."),
    ("At 11:47 PM it is 68°F and costs $4.50.", "At eleven forty-seven PM it is 68 degrees Fahrenheit and costs 4 dollars and 50 cents."),
])
def test_money_and_common_units_are_put_in_words_for_the_voice(written, said):
    assert spoken_times(written) == said


@pytest.mark.parametrize("streamed", [False, True])
def test_the_voice_gets_the_time_in_words_and_the_history_keeps_the_digits(streamed):
    class Streaming(StubBrain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta):
            for word in "It is 11:47 PM. Bedtime is 9:05.".split(" "):
                on_delta(word + " ")
                await asyncio.sleep(0.01)
            return await super().reply(text, history, access)

    t, brain = FakeTransport(), (Streaming if streamed else StubBrain)("It is 11:47 PM. Bedtime is 9:05.")
    said: list[str] = []

    class Voice(StubSynthesizer):
        async def synthesize_pcm(self, text):
            said.append(text)
            async for chunk in super().synthesize_pcm(text):
                yield chunk

    core = VoiceCore(transcriber=StubTranscriber("what time is it"), synthesizer=Voice(), brain=brain, guard_s=0,
                     stream_first_sentence=streamed)

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.02)
        await speak(t, ADULT)
        await asyncio.sleep(0.3)

    run(drive(core, t, script))
    assert " ".join(said) == "It is eleven forty-seven PM. Bedtime is nine oh five."
    assert core._history[ADULT.identity][-1].reply == "It is 11:47 PM. Bedtime is 9:05."
    assert (len(said) > 1) == streamed


@pytest.mark.parametrize("written", ["$3-5 million", "$5-10", "$3 to $5 million", "$5 Million", "$5 bn", "$2 hundred", "$5 million dollars",
                                     "\u20ac12,50", "5g network", "2 g network", "$5k"])
def test_money_and_units_that_cannot_be_read_whole_are_left_as_written(written):
    said = spoken_times(f"About {written} here.")
    assert said == f"About {written} here."


# ------------------------------------------------------------------ household announcements: in time, or not at all


class AnnouncingBrain(StubBrain):
    """Keeps what the core is told of each announcement."""

    def __init__(self):
        super().__init__("hello there")
        self.states: list[tuple[str, str]] = []

    def notify_state(self, _account, notify_id, state):
        self.states.append((notify_id, state))


def announcing(**kw):
    brain = AnnouncingBrain()
    t, _, core = gated_make(StubTranscriber(), brain=brain, **kw)
    return t, brain, core


def test_the_core_hears_that_an_announcement_plays_only_once_it_does():
    t, brain, core = announcing()

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.05)
        async with core._floor:  # a reply is being spoken
            core._on_household_notify(ADULT.identity, "ann-1", "Alice says: dinner is ready.", 120)
            await asyncio.sleep(0.1)
            assert brain.states == []
        await asyncio.sleep(0.1)
        assert brain.states == [("ann-1", "playing")]

    run(drive(core, t, script))
    assert core._tts.said == ["Alice says: dinner is ready."]


def test_an_announcement_that_waited_too_long_for_the_floor_is_dropped():
    t, brain, core = announcing()

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.05)
        async with core._floor:
            core._on_household_notify(ADULT.identity, "ann-1", "Alice says: dinner is ready.", 0.1)
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert core._tts.said == [] and brain.states == [("ann-1", "dropped")]


def test_an_announcement_whose_speech_took_too_long_to_make_is_not_played():
    t, brain, core = announcing()
    make_speech = core._tts.synthesize_pcm

    async def slow(text):
        await asyncio.sleep(0.2)
        async for chunk in make_speech(text):
            yield chunk

    core._tts.synthesize_pcm = slow

    async def script():
        t.add_speaker(ADULT)
        await asyncio.sleep(0.05)
        core._on_household_notify(ADULT.identity, "ann-1", "Alice says: dinner is ready.", 0.1)
        await asyncio.sleep(0.4)

    run(drive(core, t, script))
    assert t.played == [] and brain.states == [("ann-1", "dropped")]


def test_an_announcement_is_tried_again_only_within_its_time_and_a_timer_for_longer(monkeypatch):
    waits: list[float] = []
    clock = [1000.0]

    async def later(s):
        waits.append(s)
        clock[0] += s

    async def scenario():
        _, brain, core = announcing()
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "time", lambda: clock[0])
        monkeypatch.setattr(transport_core.asyncio, "sleep", later)

        async def broken(*_a, **_kw):
            raise ConnectionError("no speech")

        core._announce_once = broken
        states: list[str] = []
        await core._announce(None, "x", "announcement", "Alice says: dinner is ready.", household=True, became=states.append)
        assert states == ["dropped"] and sum(waits) < 120
        waits.clear()
        await core._announce(None, "x", "timer", "The timer is done.")
        assert sum(waits) > 600
        monkeypatch.undo()

    run(scenario())


def test_an_announcement_that_comes_when_nobody_is_listening_is_dropped_at_once():
    async def scenario():
        _, brain, core = announcing()
        core._on_household_notify(ADULT.identity, "ann-1", "Alice says: dinner is ready.", 120)
        assert brain.states == [("ann-1", "dropped")]

    run(scenario())


@pytest.mark.parametrize("words", ["marigold is the word", "off the record, marigold is the word", "Off-the-record: marigold"])
def test_the_sound_of_a_request_off_the_record_and_of_its_reply_is_not_kept(tmp_path, words, caplog):
    caplog.set_level(logging.DEBUG)
    t, _, _, _, core = make(stt=StubTranscriber(words), chunks=2, raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    off = "off" in words.lower()
    incoming = QUIET(300) + LOUD(600) + QUIET(900)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, incoming)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    assert "marigold" not in caplog.text.lower() or not off, "nor is it in the device's log"
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    with wave.open(str(call / next(e["file"] for e in events if e["event"] == "microphone_start"))) as recorded:
        mic = recorded.readframes(recorded.getnframes())
    with wave.open(str(call / events[0]["reply_file"])) as recorded:
        reply = recorded.readframes(recorded.getnframes())
    played = b"".join(chunk for chunk, _ in t.played)
    assert played.strip(b"\0") and len(reply) == len(played) and len(mic) == len(incoming)
    assert (reply == bytes(len(played))) is off
    speech = incoming[300 * 32:900 * 32]
    assert mic[300 * 32:900 * 32] == (bytes(len(speech)) if off else speech)


def _reply_sound(log: CallAudioLog) -> bytes:
    log.close()
    events = [json.loads(line) for line in (log.path / "events.jsonl").read_text().splitlines()]
    with wave.open(str(log.path / events[0]["reply_file"])) as recorded:
        return recorded.readframes(recorded.getnframes())


@pytest.mark.parametrize("off", [True, False])
@pytest.mark.parametrize("held", ["rest", "untold"])
def test_what_is_said_later_of_a_reply_off_the_record_is_not_kept(tmp_path, off, held):
    words = "off the record, tell me" if off else "tell me"
    brain = StubBrain("One two three four five. Six seven eight nine ten. " * 3 if held == "rest" else "The cellar is locked.")
    t = FakeTransport()
    voice = VoiceCore(transcriber=StubTranscriber(words, "go on"), synthesizer=StubSynthesizer(), brain=brain, reply_target_words=8,
                      reply_absolute_words=12)
    voice._audio_log = log_ = CallAudioLog(str(tmp_path), 24_000)

    async def go():
        if held == "rest":
            await voice._turn(t, ADULT, LOUD(600))
        else:  # talked over: what came of it is told with the next answer
            state = _SpeakerState()
            state.active_gen = 1
            state.superseded.add(1)
            await voice._turn(t, ADULT, LOUD(600), state=state, gen=1)
        before = len(t.played)
        await voice._turn(t, ADULT, LOUD(600))
        assert len(t.played) > before, "positive control: more of it was said"

    run(go())
    reply = _reply_sound(log_)
    assert b"".join(chunk for chunk, _ in t.played).strip(b"\0") and len(reply)
    assert (not reply.strip(b"\0")) is off


@pytest.mark.parametrize("off", [True, False])
def test_a_device_set_off_the_record_keeps_no_sound(tmp_path, off):
    brain = StubBrain("hello there")
    brain.keeps_no_sound = off
    t, _, _, _, core = make(brain=brain, raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    incoming = QUIET(300) + LOUD(600) + QUIET(900)

    async def script():
        t.add_speaker(ADULT)
        t.feed(ADULT.identity, incoming)
        t.end_speaker(ADULT.identity)
        await asyncio.sleep(0.1)

    run(drive(core, t, script))
    [call] = list(tmp_path.iterdir())
    events = [json.loads(line) for line in (call / "events.jsonl").read_text().splitlines()]
    with wave.open(str(call / next(e["file"] for e in events if e["event"] == "microphone_start"))) as recorded:
        mic = recorded.readframes(recorded.getnframes())
    with wave.open(str(call / events[0]["reply_file"])) as recorded:
        reply = recorded.readframes(recorded.getnframes())
    assert t.played, "positive control: it answered"
    assert bool(mic.strip(b"\0")) is not off and bool(reply.strip(b"\0")) is not off


def test_the_core_is_asked_how_the_device_is_set_as_soon_as_a_call_starts():
    class Asking(StubBrain):
        looked = 0

        async def learn_device_mode(self):
            self.looked += 1

    brain = Asking("hello there")
    t, _, _, _, core = make(brain=brain)

    async def script():
        await asyncio.sleep(0.05)

    run(drive(core, t, script))
    assert brain.looked == 1, "with nobody having said anything"


# ---------------------------------------------------------------------------------------------- who hears a reply

class _CallTransport(FakeTransport):
    """A call: it knows who is in it."""

    def capabilities(self):
        return TransportCapabilities(knows_listeners=True)


class _ListenerBrain(StubBrain):
    accepts_others_listening = True

    def __init__(self, reply="ok"):
        super().__init__(reply)
        self.others = []

    async def reply(self, text, history, access, *, others_listening=False):
        self.others.append(others_listening)
        return await super().reply(text, history, access)


def _others_told(transport) -> bool:
    brain = _ListenerBrain()
    voice = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=StubSynthesizer(), brain=brain)
    run(voice._turn(transport, ADULT, LOUD(600)))
    return brain.others == [True]


@pytest.mark.parametrize(("roster", "others"), [
    ([ADULT], False), ([ADULT, Speaker("ACCT-adult", Tier.ADULT)], False),  # a second device of the same account
    ([ADULT, CHILD], True), ([ADULT, Speaker("acct-other", Tier.ADULT)], True), ([ADULT, None], True), (None, True)])
def test_the_brain_is_told_when_others_in_the_call_hear_the_reply(roster, others):
    call = _CallTransport()
    call.roster_of = roster
    assert _others_told(call) is others


def test_a_room_at_home_is_never_taken_for_a_call_with_others_in_it():
    room = FakeTransport()
    room.roster_of = [ADULT, CHILD]
    assert _others_told(room) is False


def test_a_call_that_cannot_say_who_is_there_counts_as_others_and_does_not_hold_up_the_turn():
    class Slow(_CallTransport):
        async def roster(self):
            await asyncio.sleep(60)

    class Broken(_CallTransport):
        async def roster(self):
            raise RuntimeError("synthetic")

    began = time.monotonic()
    assert _others_told(Slow()) and _others_told(Broken())
    assert time.monotonic() - began < 8


def test_the_rest_of_a_long_reply_is_not_read_out_to_somebody_who_joined():
    async def go(joins: bool) -> tuple[list[str], list[bool]]:
        call, brain, tts = _CallTransport(), _ListenerBrain("One two three four five. Six seven eight nine ten. " * 3), StubSynthesizer()
        call.roster_of = [ADULT]
        voice = VoiceCore(transcriber=StubTranscriber("tell me", "go on"), synthesizer=tts, brain=brain, reply_target_words=8,
                          reply_absolute_words=12)
        await voice._turn(call, ADULT, LOUD(600))
        assert voice._rest
        if joins:
            call.roster_of = [ADULT, CHILD]
        await voice._turn(call, ADULT, LOUD(600))
        return tts.said, brain.others

    assert run(go(False))[1] == [False]  # alone, "go on" reads the rest without asking again
    assert run(go(True))[1] == [False, True]  # with somebody else there the core is asked, and told so


def test_a_long_reply_that_somebody_joined_before_is_held_whole():
    """The long reply was asked for alone and came when a turn had already found somebody else there: none of it is read out,
    and no rest of it is kept for "go on"."""
    class LongFirst(_ListenerBrain):
        def __init__(self):
            super().__init__()
            self.begun, self.go_on = asyncio.Event(), asyncio.Event()

        async def reply(self, text, history, access, *, others_listening=False):
            self.others.append(others_listening)
            if text == "tell me":
                self.begun.set()
                await self.go_on.wait()
                return "One two three four five. Six seven eight nine ten. " * 3
            return "ok"

    async def go() -> None:
        call, brain, tts = _CallTransport(), LongFirst(), StubSynthesizer()
        call.roster_of = [ADULT]
        voice = VoiceCore(transcriber=StubTranscriber("tell me", "hello", "go on"), synthesizer=tts, brain=brain,
                          reply_target_words=8, reply_absolute_words=12)
        first = asyncio.create_task(voice._turn(call, ADULT, LOUD(600)))
        await brain.begun.wait()
        call.roster_of = [ADULT, CHILD]
        await voice._turn(call, CHILD, LOUD(600))
        brain.go_on.set()
        await first
        assert tts.said[-1] == WAITING_TEXT and not any("One two" in said for said in tts.said)
        assert ADULT.identity not in voice._rest
        await voice._turn(call, ADULT, LOUD(600))
        assert brain.others == [False, True, True]  # asked anew, not read on

    run(go())


@pytest.mark.parametrize(("came_of_it", "hint"), [("I couldn't lock the cellar door.", UNTOLD_FAILED), ("The cellar is locked.", UNTOLD_RESULT)])
@pytest.mark.parametrize("cut", [False, True])
def test_what_came_of_a_request_made_alone_is_hinted_at_when_others_listen(came_of_it, hint, cut):
    """Never silent, a failure least of all, and nothing of what it was. In the hearing of others it was asked for anyway, it is told."""
    async def go(asked_alone: bool) -> list[str]:
        call, tts = _CallTransport(), StubSynthesizer()
        voice = VoiceCore(transcriber=StubTranscriber("lock the cellar", "hello", "hello"), synthesizer=tts, brain=_ListenerBrain(came_of_it))
        state = _SpeakerState()
        state.active_gen = 1
        state.superseded.add(1)  # talked over while it was being done
        call.roster_of = [ADULT] if asked_alone else [ADULT, CHILD]
        await voice._turn(call, ADULT, LOUD(600), state=state, gen=1)
        assert tts.said == []
        voice._brain = _ListenerBrain("Hi.")
        call.roster_of = [ADULT, CHILD]
        speak = voice._speak
        if cut:  # nobody heard it: it is told with the next answer
            async def not_heard(transport, text, **kw):
                await speak(transport, text, **kw)
                return False
            voice._speak = not_heard
        await voice._turn(call, ADULT, LOUD(600))
        voice._speak = speak
        await voice._turn(call, ADULT, LOUD(600))
        return tts.said

    for asked_alone, line in ((True, hint), (False, came_of_it)):
        assert run(go(asked_alone)) == [f"{line} Hi.", f"{line} Hi." if cut else "Hi."]
    assert "cellar" not in hint and "lock" not in hint


# ---------------------------------------------------------------------------------------------- somebody joins before it is said

class _Voiced:
    """Audio that says what it is, so that what was played can be told from what was only synthesized."""

    sample_rate = 16000

    def __init__(self, meanwhile=lambda: None):
        self.said: list[str] = []
        self._meanwhile = meanwhile

    async def synthesize_pcm(self, text):
        self.said.append(text)
        self._meanwhile()
        yield text.encode()


def _played(call) -> list[str]:
    return [pcm.decode() for pcm, _rate in call.played]


@pytest.mark.parametrize("before", [[ADULT], [ADULT, CHILD]])
def test_an_answer_is_held_for_somebody_who_joined_while_it_was_worked_on(before):
    async def go() -> None:
        call, tts = _CallTransport(), _Voiced()
        call.roster_of = before

        class Joined(_ListenerBrain):
            async def reply(self, text, history, access, *, others_listening=False):
                call.roster_of = [*before, Speaker("acct-late", Tier.ADULT)]
                return await super().reply(text, history, access, others_listening=others_listening)

        voice = VoiceCore(transcriber=StubTranscriber("the plan", "and now", "and alone"), synthesizer=tts,
                          brain=Joined("It is on Friday."), wait_sign_s=0)
        await voice._turn(call, ADULT, LOUD(600))
        assert tts.said == _played(call) == [WAITING_TEXT]
        voice._brain = _ListenerBrain("Fine.")
        await voice._turn(call, ADULT, LOUD(600))  # the newcomer is still there
        assert _played(call)[-1] == f"{UNTOLD_RESULT} Fine."
        voice._hold(ADULT.identity, "It is on Friday.", Cap.NONE)
        call.roster_of = [ADULT]
        await voice._turn(call, ADULT, LOUD(600))
        assert _played(call)[-1] == "It is on Friday. Fine."

    run(go())


def test_somebody_who_joins_during_synthesis_does_not_hear_the_answer():
    call = _CallTransport()
    call.roster_of = [ADULT]
    tts = _Voiced(meanwhile=lambda: setattr(call, "roster_of", [ADULT, CHILD]))
    voice = VoiceCore(transcriber=StubTranscriber("the plan"), synthesizer=tts, brain=_ListenerBrain("It is on Friday."),
                      wait_sign_s=0)
    run(voice._turn(call, ADULT, LOUD(600)))
    assert _played(call) == [WAITING_TEXT]


@pytest.mark.parametrize("after", [[ADULT, CHILD], [ADULT]])
def test_somebody_leaving_or_staying_holds_nothing(after):
    async def go() -> None:
        call = _CallTransport()
        call.roster_of = [ADULT, CHILD]

        class Left(_ListenerBrain):
            async def reply(self, text, history, access, *, others_listening=False):
                call.roster_of = after
                return await super().reply(text, history, access, others_listening=others_listening)

        voice = VoiceCore(transcriber=StubTranscriber("the plan"), synthesizer=_Voiced(), brain=Left("It is on Friday."), wait_sign_s=0)
        await voice._turn(call, ADULT, LOUD(600))
        assert _played(call) == ["It is on Friday."]

    run(go())


def test_the_early_first_sentence_is_held_for_somebody_who_just_joined():
    async def go() -> None:
        call, tts = _CallTransport(), _Voiced()
        call.roster_of = [ADULT]

        class Streams(StubBrain):
            accepts_stream = True

            async def reply(self, text, history, access, *, on_delta):
                call.roster_of = [ADULT, CHILD]
                on_delta("It is on Friday. ")
                await asyncio.sleep(0)
                on_delta("At noon.")
                return "It is on Friday. At noon."

        voice = VoiceCore(transcriber=StubTranscriber("the plan"), synthesizer=tts, brain=Streams(), wait_sign_s=0,
                          stream_first_sentence=True)
        await voice._turn(call, ADULT, LOUD(600))
        assert tts.said == _played(call) == [WAITING_TEXT]
        assert [e[0] for e in voice._untold[ADULT.identity]] == ["It is on Friday. At noon."]

    run(go())


def test_go_on_is_held_for_somebody_who_joins_as_it_is_about_to_be_read():
    async def go() -> None:
        call, tts = _CallTransport(), _Voiced()
        call.roster_of = [ADULT]
        voice = VoiceCore(transcriber=StubTranscriber("tell me", "go on"), synthesizer=tts,
                          brain=_ListenerBrain("One two three four five. Six seven eight nine ten. " * 3), reply_target_words=8,
                          reply_absolute_words=12, wait_sign_s=0)
        await voice._turn(call, ADULT, LOUD(600))
        rest = voice._rest[ADULT.identity][0]
        rosters = iter([[ADULT]])  # alone when the turn is taken up, not when it is about to be spoken

        async def roster():
            return next(rosters, [ADULT, CHILD])

        call.roster = roster
        await voice._turn(call, ADULT, LOUD(600))
        assert _played(call)[-1] == WAITING_TEXT and ADULT.identity not in voice._rest
        assert [e[0] for e in voice._untold[ADULT.identity]] == [rest]

    run(go())


def test_listeners_have_a_name_only_while_everybody_there_is_known():
    assert _company(("a", "b")) == _company(("a", "b")) != _company(("a",))
    assert _company(()) is None and _company(None) is None and _company(("?", "a")) is None


def test_only_a_microphones_sound_counts_as_sound_written(tmp_path):
    root = tmp_path / "raw"
    assert last_sound(str(root)) == ("missing", None)
    call = CallAudioLog(str(root), 16000)
    call.reply.write(b"\x01\x02" * 100)  # what the assistant said proves nothing about the microphone
    mic = RawAudioCapture(str(call.path), "alex")
    mic.write(bytes(200))  # a microphone that may not be used gives only silence
    call.reply.close()
    mic.close()
    assert last_sound(str(root)) == ("none", None)
    later = RawAudioCapture(str(call.path), "alex")
    later.write(b"\x01\x02" * 100)
    later.close()
    os.utime(later.path, (1_000_000, 1_000_000))
    os.utime(mic.path, (2_000_000, 2_000_000))  # newer, but silent
    assert last_sound(str(root)) == ("saved", 1_000_000)
    call.close()
    root.chmod(0)
    try:
        assert last_sound(str(root)) == ("unknown", None)
    finally:
        root.chmod(0o700)
