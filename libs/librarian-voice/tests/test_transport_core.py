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

from librarian_voice.speakerid.access import PROFILES, DeviceProfile
from librarian_voice.speakerid.livekit import ParticipantDirectory
from librarian_voice.speakerid.policy import Decision, Role, Tier
from librarian_voice.transport import (
    BargeIn, EnergyVad, MuteWhilePlaying, Segmenter, Speaker, VoiceCore, access_for, ceiling_for,
)
from librarian_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber
from librarian_voice.transport.child_training import ChildTraining
from librarian_voice.transport.raw_audio import CallAudioLog
from librarian_voice.transport.types import TurnCheck

SEED = 20261217
ADULT, CHILD = Speaker("acct-adult", Tier.ADULT), Speaker("acct-child", Tier.RESTRICTED)


def test_turn_telemetry_records_success_and_failure(caplog):
    caplog.set_level(logging.INFO, logger="librarian_voice.transport")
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
    return asyncio.run(asyncio.wait_for(coro, 10))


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
    assert 600 * 32 <= len(out[0]) <= (600 + 150) * 32  # speech plus at most the lead-in, no trailing silence


def test_two_phrases_are_two_utterances_and_a_click_is_none():
    assert len(segs(LOUD(500), QUIET(900), LOUD(500), QUIET(900))) == 2
    assert segs(QUIET(100), LOUD(60), QUIET(900)) == []  # shorter than min_ms


def test_chunk_size_does_not_change_the_result():
    audio = QUIET(300) + LOUD(600) + QUIET(900)
    whole = segs(audio)
    odd = segs(*[audio[i:i + 777] for i in range(0, len(audio), 777)])  # not frame aligned
    assert whole == odd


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

    with caplog.at_level(logging.INFO, logger="librarian_voice.transport"):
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
    from librarian_voice.transport import core as core_mod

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

    with caplog.at_level(logging.WARNING, logger="librarian_voice.transport"):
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
    from librarian_voice.transport.segment import FRAME_MS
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
    caplog.set_level(logging.INFO, logger="librarian_voice.transport")
    make(raw_audio_dir=str(tmp_path))
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors and "LIBRARIAN_RAW_AUDIO_ACCOUNT" in errors[0].getMessage()
    assert list(tmp_path.iterdir()) == []


def test_a_recording_core_logs_that_it_is_on_without_the_account(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="librarian_voice.transport")
    make(raw_audio_dir=str(tmp_path), raw_audio_account=ADULT.identity)
    assert "call recording ON for 1 account" in caplog.text and ADULT.identity not in caplog.text


def test_old_recordings_expire_without_a_new_recording(tmp_path):
    from librarian_voice.transport.raw_audio import RETENTION_S, prune_old_calls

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
