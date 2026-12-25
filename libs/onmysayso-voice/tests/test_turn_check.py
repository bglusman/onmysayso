"""Unit tests for ``WindowTurnChecker`` and ``VoiceCore`` TurnChecker / keep_history / speaker_left hooks."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier
from onmysayso_voice.speakerid.turn_check import WindowTurnChecker, label_for
from onmysayso_voice.speakerid.windows import WindowPolicy
from onmysayso_voice.transport import SAMPLE_RATE, Speaker, TurnCheck, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber

ALICE_VEC = np.array([1.0, 0.0], dtype=np.float64)
BOB_VEC = np.array([0.0, 1.0], dtype=np.float64)
MIX_VEC = np.array([0.6, 0.8], dtype=np.float64)  # a window that is part Alice, part Bob: leans Bob, matches neither cleanly


def _tone_pcm(freq_hz: float, seconds: float, amp: int = 12000) -> bytes:
    n = int(SAMPLE_RATE * seconds)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    wave = np.round(amp * np.sin(2.0 * math.pi * freq_hz * t)).astype("<i2")
    return wave.tobytes()


def _silence_pcm(seconds: float) -> bytes:
    return bytes(int(SAMPLE_RATE * seconds) * 2)


def _synthetic_embed(samples: np.ndarray) -> np.ndarray:
    """Classify synthetic sine tones by dominant frequency: 400 Hz -> Alice, 1200 Hz -> Bob, anything between -> mix."""
    if len(samples) < 2:
        return MIX_VEC
    spectrum = np.abs(np.fft.rfft(samples))
    alice, bob = (float(spectrum[int(round(f * len(samples) / SAMPLE_RATE))]) for f in (400.0, 1200.0))
    if alice > 3.0 * bob:
        return ALICE_VEC
    if bob > 3.0 * alice:
        return BOB_VEC
    return MIX_VEC


def _store() -> ProfileStore:
    s = ProfileStore()
    s.enroll("alice", Role.ADULT, [ALICE_VEC])
    s.enroll("bob", Role.ADULT, [BOB_VEC])
    return s


ALICE = Speaker("@alice:example.org", Tier.ADULT)
CHARLIE = Speaker("@charlie:example.org", Tier.ADULT)


def test_label_for_uses_override_or_matrix_localpart() -> None:
    assert label_for("@alice:example.org") == "alice"
    assert label_for("@Alice:Example.Org") == "alice"
    assert label_for("alice") == "alice"
    assert label_for("@owner:example.org", {"@owner:example.org": "alice"}) == "alice"
    assert label_for("@Owner:Example.Org", {"@owner:example.org": "alice"}) == "alice"


def test_window_turn_checker_pure_turn() -> None:
    checker = WindowTurnChecker(_synthetic_embed, _store(), wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    pcm = _tone_pcm(400.0, 2.0)
    res = asyncio.run(checker.check(ALICE, pcm))
    assert res is not None
    assert res.mixed is False
    assert res.score == pytest.approx(1.0, abs=1e-6)
    assert res.pcm == pcm


def test_window_turn_checker_mixed_turn_filters_to_matching_windows_only() -> None:
    checker = WindowTurnChecker(_synthetic_embed, _store(), wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    alice_part = _tone_pcm(400.0, 1.0)
    bob_part = _tone_pcm(1200.0, 1.0)
    res = asyncio.run(checker.check(ALICE, alice_part + bob_part))
    assert res is not None
    assert res.mixed is True
    assert res.score == pytest.approx(1.0, abs=1e-6)
    assert res.pcm == alice_part


def test_window_turn_checker_mixed_overlapping_windows_merges_without_duplicating() -> None:
    checker = WindowTurnChecker(_synthetic_embed, _store(), wp=WindowPolicy(window_s=1.0, hop_s=0.5))
    alice_part = _tone_pcm(400.0, 1.5)
    bob_part = _tone_pcm(1200.0, 1.5)
    res = asyncio.run(checker.check(ALICE, alice_part + bob_part))
    assert res is not None
    assert res.mixed is True
    # Windows (0..1.0s) and (0.5..1.5s) are pure Alice and merge to exactly (0..1.5s); Bob (1.5..3.0s) is excluded.
    assert res.pcm == alice_part


def test_window_turn_checker_other_speaker_only_gives_low_score() -> None:
    checker = WindowTurnChecker(_synthetic_embed, _store(), wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    bob_pcm = _tone_pcm(1200.0, 2.0)
    res = asyncio.run(checker.check(ALICE, bob_pcm))
    assert res is not None
    assert res.mixed is False
    assert res.score is not None and res.score <= 0.05
    assert res.pcm == bob_pcm


def test_window_turn_checker_no_evidence_returns_null_score() -> None:
    store = _store()
    checker = WindowTurnChecker(_synthetic_embed, store, wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    # Silent audio (no speech windows).
    quiet = _silence_pcm(1.5)
    res_quiet = asyncio.run(checker.check(ALICE, quiet))
    assert res_quiet == TurnCheck(score=None, mixed=False, pcm=quiet)
    # Empty PCM.
    res_empty = asyncio.run(checker.check(ALICE, b""))
    assert res_empty == TurnCheck(score=None, mixed=False, pcm=b"")
    # Unenrolled label.
    tone = _tone_pcm(400.0, 1.0)
    res_unenrolled = asyncio.run(checker.check(CHARLIE, tone))
    assert res_unenrolled == TurnCheck(score=None, mixed=False, pcm=tone)
    # No store at all.
    checker_no_store = WindowTurnChecker(_synthetic_embed, None, wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    res_no_store = asyncio.run(checker_no_store.check(ALICE, tone))
    assert res_no_store == TurnCheck(score=None, mixed=False, pcm=tone)


def test_window_turn_checker_voice_labels_mapping() -> None:
    owner = Speaker("@owner:example.org", Tier.ADULT)
    checker = WindowTurnChecker(
        _synthetic_embed,
        _store(),
        voice_labels={"@owner:example.org": "alice"},
        wp=WindowPolicy(window_s=1.0, hop_s=1.0),
    )
    res = asyncio.run(checker.check(owner, _tone_pcm(400.0, 1.0)))
    assert res is not None and res.score == pytest.approx(1.0, abs=1e-6) and res.mixed is False


def test_voice_core_second_look_disagreement_calls_late_check_with_same_turn_ref() -> None:
    class CheckAwareBrain:
        accepts_check = True

        def __init__(self) -> None:
            self.replies: list[tuple[str, str, TurnCheck | None]] = []
            self.late: list[tuple[object, TurnCheck]] = []
            self.left: list[str] = []
            self._seq = 0
            self._refs: dict[str, tuple[str, str]] = {}

        def last_turn_ref(self, identity: str) -> tuple[str, str] | None:
            return self._refs.get(identity)

        async def reply(
            self, text: str, history: list[dict[str, str]], access: TurnAccess, *, check: TurnCheck | None = None
        ) -> str:
            self._seq += 1
            tid = f"t-{self._seq}"
            self._refs[access.person or ""] = (access.person or "", tid)
            self.replies.append((tid, text, check))
            return "ok"

        async def late_check(self, turn_ref: object, check: TurnCheck) -> None:
            self.late.append((turn_ref, check))

        async def speaker_left(self, identity: str) -> None:
            self.left.append(identity)

    # Window embed says Alice (score 1.0), whole-clip embed disagrees and says Bob (score 0.0).
    checker = WindowTurnChecker(
        _synthetic_embed,
        _store(),
        whole_embed=lambda _samples: BOB_VEC,
        wp=WindowPolicy(window_s=1.0, hop_s=1.0),
    )
    brain = CheckAwareBrain()
    t = FakeTransport()
    stt = StubTranscriber("turn on the light")
    tts = StubSynthesizer()
    core = VoiceCore(
        transcriber=stt,
        synthesizer=tts,
        brain=brain,
        turn_checker=checker,
        keep_history=False,
        guard_s=0,
    )

    async def go() -> None:
        task = asyncio.create_task(core.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, _silence_pcm(0.3) + _tone_pcm(400.0, 1.2) + _silence_pcm(0.9))
        await asyncio.sleep(0.2)
        t.end_speaker(ALICE.identity)
        await asyncio.sleep(0.1)
        t.close()
        await task

    asyncio.run(asyncio.wait_for(go(), 10))
    assert len(brain.replies) == 1
    tid, text, initial_check = brain.replies[0]
    assert tid == "t-1" and text == "turn on the light"
    assert initial_check is not None and initial_check.score == pytest.approx(1.0, abs=1e-6)
    assert len(brain.late) == 1
    late_ref, late_check = brain.late[0]
    assert late_ref == (ALICE.identity, "t-1")
    assert late_check.score == pytest.approx(0.0, abs=1e-6)
    assert brain.left == [ALICE.identity]
    assert core._history == {}


def test_voice_core_second_look_agreement_does_not_call_late_check() -> None:
    class CheckAwareBrain:
        accepts_check = True

        def __init__(self) -> None:
            self.late: list[tuple[object, TurnCheck]] = []

        async def reply(
            self, text: str, history: list[dict[str, str]], access: TurnAccess, *, check: TurnCheck | None = None
        ) -> str:
            return "ok"

        async def late_check(self, turn_ref: object, check: TurnCheck) -> None:
            self.late.append((turn_ref, check))

    checker = WindowTurnChecker(
        _synthetic_embed,
        _store(),
        whole_embed=lambda _samples: ALICE_VEC,
        wp=WindowPolicy(window_s=1.0, hop_s=1.0),
    )
    brain = CheckAwareBrain()
    t = FakeTransport()
    core = VoiceCore(
        transcriber=StubTranscriber("hello"),
        synthesizer=StubSynthesizer(),
        brain=brain,
        turn_checker=checker,
        keep_history=False,
        guard_s=0,
    )

    async def go() -> None:
        task = asyncio.create_task(core.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, _silence_pcm(0.3) + _tone_pcm(400.0, 1.2) + _silence_pcm(0.9))
        await asyncio.sleep(0.2)
        t.end_speaker(ALICE.identity)
        await asyncio.sleep(0.1)
        t.close()
        await task

    asyncio.run(asyncio.wait_for(go(), 10))
    assert brain.late == []


def test_voice_core_untouched_brain_without_accepts_check_and_keep_history_false() -> None:
    # StubBrain has no accepts_check; VoiceCore must call it with 3 args only (no check=),
    # while still passing filtered pcm to STT and honoring keep_history=False.
    checker = WindowTurnChecker(_synthetic_embed, _store(), wp=WindowPolicy(window_s=1.0, hop_s=1.0))
    brain = StubBrain("answer")
    stt = StubTranscriber("first", "second")
    t = FakeTransport()
    core = VoiceCore(
        transcriber=stt,
        synthesizer=StubSynthesizer(),
        brain=brain,
        turn_checker=checker,
        keep_history=False,
        guard_s=0,
    )

    async def go() -> None:
        task = asyncio.create_task(core.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, _silence_pcm(0.3) + _tone_pcm(400.0, 1.0) + _silence_pcm(0.9))
        await asyncio.sleep(0.15)
        t.feed(ALICE.identity, _silence_pcm(0.3) + _tone_pcm(400.0, 1.0) + _silence_pcm(0.9))
        await asyncio.sleep(0.15)
        t.close()
        await task

    asyncio.run(asyncio.wait_for(go(), 10))
    assert [a[0] for a in brain.asked] == ["first", "second"]
    assert all(a[1] == [] for a in brain.asked)
    assert core._history == {}
