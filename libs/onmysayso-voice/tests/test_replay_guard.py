"""Unit tests for irreversible sensitive-command replay fingerprinting."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from onmysayso_voice.speakerid.replay_guard import ReplayGuard, fingerprint_samples
from onmysayso_voice.speakerid.windows import MODEL_RATE


def _synth_command(seed: int, duration_s: float = 1.6, *, pitch_scale: float = 1.0, rate_scale: float = 1.0) -> np.ndarray:
    """Deterministic speech-like harmonic + formant-modulated waveform for repeatable tests."""
    rng = np.random.default_rng(seed)
    n = int(MODEL_RATE * duration_s)
    t = np.arange(n, dtype=np.float32) / MODEL_RATE
    # Several syllable bursts with distinct frequencies and timing.
    sig = np.zeros(n, dtype=np.float32)
    n_syllables = 6
    for k in range(n_syllables):
        center = (0.15 + k * 0.22) * rate_scale
        width = 0.065 + rng.uniform(-0.015, 0.02)
        env = np.exp(-0.5 * ((t - center) / width) ** 2).astype(np.float32)
        f0 = rng.uniform(140.0, 260.0) * pitch_scale
        formant1 = rng.uniform(450.0, 950.0) * pitch_scale
        formant2 = rng.uniform(1200.0, 2600.0) * pitch_scale
        tone = (
            0.5 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
            + 0.35 * np.sin(2 * np.pi * formant1 * t + rng.uniform(0, 2 * np.pi))
            + 0.25 * np.sin(2 * np.pi * formant2 * t + rng.uniform(0, 2 * np.pi))
        )
        sig += env * tone.astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    return (sig / peak * 0.6).astype(np.float32)


def _to_pcm16(x: np.ndarray) -> bytes:
    return np.clip(x * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_exact_replay_is_blocked_and_does_not_duplicate_entry() -> None:
    now = [1000.0]
    guard = ReplayGuard(clock=lambda: now[0])
    cmd = _synth_command(1)

    first = guard.check_and_record(_to_pcm16(cmd), device_id="door", speaker_id="alice")
    assert not first.replayed
    assert first.total_hashes >= 20
    assert guard.entry_count() == 1

    now[0] += 120.0
    second = guard.check_and_record(_to_pcm16(cmd), device_id="door", speaker_id="alice")
    assert second.replayed
    assert second.match_score > 0.8
    assert second.matched_age_s == pytest.approx(120.0)
    assert guard.entry_count() == 1


def test_gain_noise_and_trim_perturbed_replay_is_blocked() -> None:
    guard = ReplayGuard(clock=lambda: 100.0)
    orig = _synth_command(2)
    assert not guard.check_and_record(orig, device_id="door", speaker_id="alice").replayed

    rng = np.random.default_rng(99)
    # Simulate phone-speaker replay: leading silence, 0.45x gain, mild additive noise.
    lead = np.zeros(int(0.18 * MODEL_RATE), dtype=np.float32)
    replayed = np.concatenate([lead, orig * 0.45 + rng.normal(0, 0.015, size=orig.shape).astype(np.float32)])
    res = guard.check_and_record(replayed, device_id="door", speaker_id="alice")
    assert res.replayed, res
    assert res.match_score >= 0.15


def test_different_command_and_natural_respeak_are_allowed() -> None:
    guard = ReplayGuard(clock=lambda: 100.0)
    orig = _synth_command(3)
    assert not guard.check_and_record(orig, device_id="door", speaker_id="alice").replayed

    other = _synth_command(4)
    assert not guard.check_and_record(other, device_id="door", speaker_id="alice").replayed

    # Same seed shifted in pitch and tempo approximates a live person saying the same words again.
    respeak = _synth_command(3, pitch_scale=1.08, rate_scale=1.12)
    res = guard.check_and_record(respeak, device_id="door", speaker_id="alice")
    assert not res.replayed, res
    assert guard.entry_count() == 3


def test_scope_isolation_and_ttl_and_max_entries() -> None:
    now = [1000.0]
    guard = ReplayGuard(ttl_s=300.0, max_entries=2, clock=lambda: now[0])
    cmd1 = _synth_command(5)
    cmd2 = _synth_command(6)
    cmd3 = _synth_command(8)

    assert not guard.check_and_record(cmd1, device_id="door", speaker_id="alice").replayed
    # High activity in another scope must NOT evict (door, alice).
    assert not guard.check_and_record(cmd1, device_id="door", speaker_id="bob").replayed
    assert not guard.check_and_record(cmd2, device_id="door", speaker_id="bob").replayed
    assert not guard.check_and_record(cmd3, device_id="door", speaker_id="bob").replayed
    assert guard.entry_count() == 3  # 1 for alice + 2 for bob
    # Alice's entry is still protected; bob's oldest (cmd1) was evicted inside bob's scope.
    assert guard.check_and_record(cmd1, device_id="door", speaker_id="alice").replayed
    assert not guard.check_and_record(cmd1, device_id="door", speaker_id="bob", record=False).replayed
    assert guard.check_and_record(cmd3, device_id="door", speaker_id="bob").replayed

    # Advance past TTL: all entries expire.
    now[0] += 400.0
    assert not guard.check_and_record(cmd1, device_id="door", speaker_id="alice").replayed
    assert guard.entry_count() == 1


def test_validation_edges_and_record_false(tmp_path: Path) -> None:
    db_path = tmp_path / "salt.sqlite"
    salt1 = b"a" * 32
    salt2 = b"b" * 32
    g = ReplayGuard(db_path=db_path, salt=salt1)
    g.close()
    with pytest.raises(ValueError, match="does not match"):
        ReplayGuard(db_path=db_path, salt=salt2)
    with pytest.raises(ValueError, match="between 16 and 64"):
        ReplayGuard(salt=b"short")
    with pytest.raises(ValueError, match="between 16 and 64"):
        ReplayGuard(salt=b"x" * 65)
    with pytest.raises(ValueError, match="1D"):
        fingerprint_samples(np.zeros((2, 5000), dtype=np.float32), salt=salt1)
    with pytest.raises(ValueError, match="max duration"):
        fingerprint_samples(np.zeros(16000 * 31, dtype=np.float32), salt=salt1)

    guard = ReplayGuard()
    cmd = _synth_command(10)
    # NaN/Inf/too-short/odd-length PCM all fail safely without crashing or recording.
    assert not guard.check_and_record(np.array([np.nan] * 8000, dtype=np.float32), device_id="d", speaker_id="a").replayed
    assert not guard.check_and_record(b"\x00\x01\x02", device_id="d", speaker_id="a").replayed
    assert guard.entry_count() == 0
    # record=False does not store the fingerprint.
    assert not guard.check_and_record(memoryview(_to_pcm16(cmd)), device_id="d", speaker_id="a", record=False).replayed
    assert guard.entry_count() == 0


def test_persists_only_compact_hashes_no_raw_audio(tmp_path: Path) -> None:
    db_path = tmp_path / "replay.sqlite"
    cmd = _synth_command(7, duration_s=2.0)
    raw_bytes = _to_pcm16(cmd)

    guard = ReplayGuard(db_path=db_path, clock=lambda: 50.0)
    res = guard.check_and_record(raw_bytes, device_id="door", speaker_id="alice")
    assert not res.replayed
    guard.close()

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT hashes FROM fingerprints").fetchone()
    conn.close()
    assert row is not None
    blob = bytes(row[0])
    # Compact hash blob is a tiny fraction of raw 16 kHz int16 PCM (64,000 bytes).
    assert len(blob) < len(raw_bytes) // 8
    assert raw_bytes[:64] not in blob

    # Reopening preserves salt and still detects the replay.
    reopened = ReplayGuard(db_path=db_path, clock=lambda: 60.0)
    assert reopened.check_and_record(raw_bytes, device_id="door", speaker_id="alice").replayed
    reopened.close()


def test_fingerprint_rejects_bad_sample_rate_and_handles_silence() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        fingerprint_samples(np.zeros(8000, dtype=np.float32), salt=b"x" * 16, sample_rate=8000)
    assert fingerprint_samples(np.zeros(8000, dtype=np.float32), salt=b"x" * 16) == {}
