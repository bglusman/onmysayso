"""Hands-free pure logic: ring buffer, end-of-turn timer, wake state machine, echo mute."""

import numpy as np
import pytest

from librarian_voice.handsfree import EndOfTurn, HandsFree, RingBuffer, looks_unfinished

F = 512  # 32 ms frames
FS = F / 16000


def fr(v=0.0):
    return np.full(F, v, np.float32)


# ------------------------------------------------------------------ ring buffer

def test_ring_keeps_only_the_last_seconds():
    r = RingBuffer(0.1)  # 1600 samples
    for i in range(10):
        r.push(np.full(512, i, np.float32))
    out = r.take()
    assert len(out) == 1600
    assert out[-1] == 9 and out[0] == 6  # oldest audio dropped


def test_ring_take_drains_and_clear_empties():
    r = RingBuffer(1.0)
    r.push(fr(1))
    assert len(r.take()) == F
    assert len(r) == 0 and len(r.take()) == 0
    r.push(fr(1))
    r.clear()
    assert len(r) == 0


def test_ring_oversized_push_keeps_tail():
    r = RingBuffer(0.01)
    r.push(np.arange(1000, dtype=np.float32))
    out = r.take()
    assert len(out) == 160 and out[-1] == 999


def test_ring_rejects_nonpositive_length():
    with pytest.raises(ValueError):
        RingBuffer(0)


# ------------------------------------------------------------------ end of turn

def run_eot(e, pattern):
    """pattern: list of (n_frames, speech) -> first non-None event and the frame index."""
    i = 0
    for n, sp in pattern:
        for _ in range(n):
            i += 1
            ev = e.feed(FS, sp)
            if ev:
                return ev, i
    return None, i


def test_eot_ends_after_trailing_silence():
    e = EndOfTurn(silence_ms=500)
    ev, i = run_eot(e, [(20, True), (40, False)])
    assert ev == "candidate"
    assert i == 20 + 16  # 16 x 32 ms = 512 ms >= 500


def test_eot_short_pause_does_not_end():
    e = EndOfTurn(silence_ms=500)
    ev, _ = run_eot(e, [(10, True), (10, False), (10, True)])
    assert ev is None


def test_eot_extension_moves_deadline_once():
    e = EndOfTurn(silence_ms=500, extra_ms=320)
    assert run_eot(e, [(5, True), (16, False)])[0] == "candidate"
    e.extend()
    ev, i = run_eot(e, [(20, False)])
    assert ev == "end" and i == 10  # 26 x 32 = 832 ms >= 820


def test_eot_times_out_without_speech_and_caps_long_turns():
    assert run_eot(EndOfTurn(no_speech_s=1.0), [(100, False)])[0] == "timeout"
    assert run_eot(EndOfTurn(max_s=1.0), [(100, True)])[0] == "end"


def test_looks_unfinished():
    assert looks_unfinished("set a timer for")
    assert looks_unfinished("Turn off the.") and looks_unfinished("So I was...") and looks_unfinished("Well, um\u2026")
    assert not looks_unfinished("Turn it on.") and not looks_unfinished("What is it for?") and not looks_unfinished("Turn off the?")
    assert looks_unfinished("turn on the light and")
    assert looks_unfinished("well,")
    assert not looks_unfinished("set a timer for five minutes")
    for whole in ("Set a timer for 10", "Set the volume to 5.", "log me in", "I don't think so", "yes I can"):
        assert not looks_unfinished(whole)
    assert not looks_unfinished("")
    assert not looks_unfinished("is it on?")


# ------------------------------------------------------------------ state machine

def test_idle_audio_only_reaches_ring_not_turns():
    h = HandsFree(ring_s=0.2)
    for _ in range(50):
        assert h.frame(fr(0.1), True, woke=False) is None
    assert h.state == "idle" and h.audio is None
    assert len(h.ring) <= int(0.2 * 16000)


def test_wake_then_end_of_turn_yields_audio_with_preroll():
    h = HandsFree(ring_s=0.1, eot=EndOfTurn(silence_ms=200))
    for _ in range(5):
        h.frame(fr(1), True, woke=False)
    assert h.frame(fr(1), True, woke=True) == "wake"
    assert h.state == "recording"
    ev = None
    for _ in range(5):
        ev = h.frame(fr(2), True, woke=False)
    for _ in range(10):
        ev = h.frame(fr(0), False, woke=False) or ev
        if ev == "turn":
            break
    assert ev == "turn" and h.state == "busy"
    assert h.audio[0] == 1  # pre-roll (wake word) first
    assert len(h.audio) >= 1600 + 5 * F


def test_mic_ignored_while_busy_and_during_tail():
    h = HandsFree(ring_s=0.1, tail_ms=100, eot=EndOfTurn(silence_ms=64))
    h.frame(fr(1), True, woke=True)
    h.frame(fr(1), True, woke=False)
    h.frame(fr(0), False, woke=False)
    assert h.frame(fr(0), False, woke=False) == "turn"
    # assistant speaking: even a wake trigger is ignored and nothing is buffered
    assert h.frame(fr(5), True, woke=True) is None
    assert len(h.ring) == 0
    h.done_speaking()
    assert h.state == "tail"
    assert h.frame(fr(5), True, woke=True) is None  # echo tail
    for _ in range(5):
        h.frame(fr(0), False, woke=False)
    assert h.state == "idle"
    assert h.frame(fr(1), True, woke=True) == "wake"


def test_unfinished_extends_once():
    h = HandsFree(eot=EndOfTurn(silence_ms=64, extra_ms=160))
    h.frame(fr(1), True, woke=True)
    h.frame(fr(1), True, woke=False)
    asked = []
    unf = lambda a: (asked.append(len(a)), True)[1]
    evs = [h.frame(fr(0), False, woke=False, unfinished=unf) for _ in range(3)]
    assert "turn" not in evs
    evs += [h.frame(fr(0), False, woke=False, unfinished=unf) for _ in range(5)]
    assert "turn" in evs
    assert len(asked) == 1 and asked[0] > 0  # asked once, with the audio so far


def test_finished_sentence_is_not_extended():
    h = HandsFree(eot=EndOfTurn(silence_ms=64, extra_ms=10_000))
    h.frame(fr(1), True, woke=True)
    h.frame(fr(1), True, woke=False)
    evs = [h.frame(fr(0), False, woke=False, unfinished=lambda a: False) for _ in range(3)]
    assert "turn" in evs


def test_mute_restarts_tail_only_when_not_recording():
    h = HandsFree(ring_s=0.1, tail_ms=64)
    h.frame(fr(1), True, woke=False)
    h.mute()
    assert h.state == "tail" and len(h.ring) == 0
    h2 = HandsFree()
    h2.frame(fr(1), True, woke=True)
    h2.mute()
    assert h2.state == "recording"


def test_trigger_without_speech_is_dropped_back_to_idle():
    h = HandsFree(eot=EndOfTurn(no_speech_s=0.3))
    h.frame(fr(), False, woke=True)
    evs = [h.frame(fr(), False, woke=False) for _ in range(12)]
    assert "dropped" in evs and h.state == "idle" and h.audio is None
