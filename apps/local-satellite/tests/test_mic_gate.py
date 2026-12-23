"""What may leave memory, and when (the pure gate, with a clock the test moves)."""

import numpy as np
import pytest
from satfakes import SPEECH_LEVEL, WAKE_LEVEL, LoudWake, noise

from librarian_voice.transport import EnergyVad
from local_satellite.mic_gate import Block, MicGate


class Rig:
    def __init__(self, spotter=...):
        self.now, self.engaged, self.woken = 0.0, False, 0
        self.spotter = LoudWake() if spotter is ... else spotter
        self.gate = MicGate(self.spotter, EnergyVad().is_speech, engaged=lambda: self.engaged, on_wake=self._woke,
                            clock=lambda: self.now)

    def _woke(self):
        self.woken += 1

    def hear(self, pcm: np.ndarray) -> bytes:
        out = b""
        for i in range(0, len(pcm), 480):
            self.now += 0.03
            out += b"".join(self.gate.push(pcm[i:i + 480].tobytes()))
        return out


def quiet(s):
    return np.zeros(int(s * 16000), "<i2")


def test_nothing_gets_out_before_the_wake_phrase_however_long_people_talk():
    r = Rig()
    assert r.hear(noise(30, SPEECH_LEVEL)) == b""
    assert len(r.gate._ring) * 0.03 < 2


def test_a_wake_hands_over_the_phrase_but_not_what_was_said_before_it():
    r = Rig()
    before = noise(4, SPEECH_LEVEL, seed=2)
    assert r.hear(np.concatenate([before, quiet(0.6)])) == b""
    phrase, command = noise(0.5, WAKE_LEVEL), noise(1, SPEECH_LEVEL)
    out = r.hear(np.concatenate([phrase, command]))
    assert r.woken == 1
    assert phrase.tobytes()[:2000] in out and command.tobytes()[-4000:-2000] in out  # (a last part frame is still held)
    assert before.tobytes()[-960:] not in out  # talk before a pause stays here


def test_a_short_pause_before_the_phrase_is_enough_to_leave_the_rest_behind():
    r = Rig()
    secret = noise(3, SPEECH_LEVEL, seed=2)
    r.hear(np.concatenate([secret, quiet(0.15)]))
    assert secret.tobytes()[-960:] not in r.hear(noise(0.5, WAKE_LEVEL))


def test_without_a_pause_at_most_the_reach_of_the_phrase_is_handed_over():
    r = Rig()
    r.hear(noise(10, SPEECH_LEVEL))
    out = r.hear(noise(0.03, WAKE_LEVEL))
    assert len(out) / 32000 <= 1.4


def test_it_closes_by_itself_after_a_wake_with_nothing_said():
    r = Rig()
    r.hear(noise(0.5, WAKE_LEVEL))
    r.hear(quiet(6))
    assert not r.gate.is_open and r.hear(noise(1, SPEECH_LEVEL)) == b""


def test_endless_talk_after_a_false_wake_cannot_hold_it_open():
    r = Rig()
    r.hear(noise(0.5, WAKE_LEVEL))
    r.hear(noise(25, SPEECH_LEVEL))
    assert not r.gate.is_open


def test_it_stays_open_through_a_turn_and_the_conversation_window_then_closes():
    r = Rig()
    r.hear(noise(0.5, WAKE_LEVEL))
    r.gate.turn_started()
    assert r.hear(quiet(30)) != b""  # a slow answer
    r.engaged = True
    r.gate.turn_ended()
    assert r.hear(noise(1, SPEECH_LEVEL)) != b""
    r.engaged = False
    r.hear(noise(0.06, SPEECH_LEVEL))
    assert not r.gate.is_open  # at once, also in the middle of a word: the core would drop it without the phrase


def test_a_turn_that_opens_no_conversation_closes_it_however_much_is_being_said():
    """Not for us, nothing understood, an error, or "that's all": a television talks straight on after each of them."""
    r = Rig()
    r.hear(noise(0.5, WAKE_LEVEL))
    r.gate.turn_started()
    r.hear(noise(1, SPEECH_LEVEL))
    r.gate.turn_ended()
    assert r.hear(noise(20, SPEECH_LEVEL)) == b"" and r.gate.take_dirty()


def test_something_said_by_us_opens_it_for_an_interruption_and_no_longer():
    r = Rig()
    r.gate.speech(True)
    assert r.hear(noise(1, SPEECH_LEVEL)) != b""
    r.gate.speech(False)
    assert r.hear(noise(5, SPEECH_LEVEL)) == b""


def test_after_a_mute_the_phrase_is_needed_again():
    r = Rig()
    r.hear(noise(0.5, WAKE_LEVEL))
    r.gate.block(Block.MUTED)
    r.gate.unblock(Block.MUTED)
    assert r.hear(noise(1, SPEECH_LEVEL)) == b""


def test_a_timer_announcement_opens_a_conversation_without_the_phrase():
    r = Rig()
    r.engaged = True
    assert r.hear(noise(1, SPEECH_LEVEL)) != b""


@pytest.mark.parametrize("why", list(Block))
def test_a_block_hears_nothing_not_even_the_wake_phrase_and_forgets_the_ring(why):
    r = Rig()
    r.hear(noise(1, SPEECH_LEVEL))
    r.gate.block(why)
    assert r.hear(noise(3, WAKE_LEVEL)) == b"" and r.woken == 0 and not r.gate._ring
    r.gate.unblock(why, 0.3)
    assert r.hear(noise(0.25, WAKE_LEVEL)) == b""  # the tail
    assert r.hear(noise(0.5, WAKE_LEVEL)) != b""


def test_a_block_with_a_limit_lifts_itself_when_nobody_does():
    r = Rig()
    r.gate.block(Block.OWN_VOICE, 10)
    r.hear(quiet(9))
    assert r.gate.blocked() is Block.OWN_VOICE
    r.hear(quiet(1.1))
    assert r.gate.blocked() is None


def test_without_an_acoustic_detector_everything_passes_to_the_transcript_gate():
    r = Rig(spotter=None)
    said = noise(1, SPEECH_LEVEL)[:15840]
    assert r.hear(said) == said.tobytes()
    r.gate.block(Block.MUTED)
    assert r.hear(said) == b""


def after_a_reply(r: Rig, tail_s: float = 0.4, echo_s: float = 0.0) -> None:
    r.engaged = True  # its conversation window is open
    r.gate.block(Block.OWN_VOICE)
    r.hear(noise(1, SPEECH_LEVEL, seed=5))  # the reply itself
    r.gate.unblock(Block.OWN_VOICE, tail_s, echo_s=echo_s)


def test_an_answer_that_starts_right_after_our_reply_keeps_its_first_word():
    r = Rig()
    after_a_reply(r)
    said = noise(1, SPEECH_LEVEL, seed=3)
    out = r.hear(np.concatenate([quiet(0.18), said]))
    assert said.tobytes()[:12000] in out


def test_the_echo_of_our_reply_is_not_handed_over():
    r = Rig()
    after_a_reply(r, 0.6, echo_s=0.2)
    echo, said = noise(0.27, SPEECH_LEVEL, seed=5), noise(1, SPEECH_LEVEL, seed=3)
    out = r.hear(np.concatenate([echo, said]))  # talk runs straight on from the echo: only what came after it
    assert echo.tobytes()[-960:] not in out and said.tobytes()[2000:12000] in out


def test_an_echo_before_a_pause_is_not_joined_to_the_words_after_it():
    r = Rig()
    after_a_reply(r)
    echo, said = noise(0.09, SPEECH_LEVEL, seed=5), noise(1, SPEECH_LEVEL, seed=3)
    out = r.hear(np.concatenate([quiet(0.12), echo, quiet(0.06), said]))
    assert echo.tobytes()[-960:] not in out and said.tobytes()[2000:12000] in out


def test_a_sound_that_dies_away_within_the_tail_is_dropped():
    r = Rig()
    after_a_reply(r)
    ring = noise(0.21, SPEECH_LEVEL, seed=5)
    assert ring.tobytes()[-960:] not in r.hear(np.concatenate([ring, quiet(1)]))


def test_a_wake_phrase_said_in_the_tail_is_heard_and_other_talk_there_stays_here():
    r = Rig()
    after_a_reply(r)
    r.engaged = False
    assert r.hear(np.concatenate([quiet(0.18), noise(1, SPEECH_LEVEL)])) == b"" and r.woken == 0
    after_a_reply(r)
    r.engaged = False
    assert r.hear(np.concatenate([quiet(0.18), noise(0.5, WAKE_LEVEL)])) != b"" and r.woken == 1


def test_a_mute_in_the_tail_keeps_nothing():
    r = Rig()
    after_a_reply(r)
    r.hear(np.concatenate([quiet(0.12), noise(0.15, SPEECH_LEVEL)]))
    assert r.gate._tail
    r.gate.block(Block.MUTED)
    assert not r.gate._tail
    r.hear(noise(0.5, SPEECH_LEVEL))
    r.engaged = False
    r.gate.unblock(Block.MUTED)
    assert r.hear(noise(0.5, SPEECH_LEVEL)) == b"" and not r.gate._tail
