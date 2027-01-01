"""Tests for evals/voice_id using generated sound and a deterministic fake embedder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from evals.voice_id import __main__ as cli
from evals.voice_id import audio, bench
from onmysayso_voice.speakerid.picker import SENSITIVITY

SR = audio.SR
REPO_ROOT = Path(__file__).resolve().parents[2]


def _tone_clip(freq_hz: float, seconds: float, rng: np.random.Generator, *, pad_s: float = 0.0, gap_s: float = 0.0) -> np.ndarray:
    """Generate a deterministic harmonic tone representing one speaker, with optional silence padding/gap."""
    active_s = max(0.0, seconds - 2 * pad_s - gap_s)
    n_active = int(round(active_s * SR))
    if gap_s > 0:
        n1 = n_active // 2
        n2 = n_active - n1
        t1 = np.arange(n1, dtype=np.float32) / SR
        t2 = np.arange(n2, dtype=np.float32) / SR
        s1 = 0.25 * np.sin(2.0 * np.pi * freq_hz * t1) + 0.05 * np.sin(2.0 * np.pi * 2 * freq_hz * t1)
        s2 = 0.25 * np.sin(2.0 * np.pi * freq_hz * t2) + 0.05 * np.sin(2.0 * np.pi * 2 * freq_hz * t2)
        body = np.concatenate([s1, np.zeros(int(round(gap_s * SR)), dtype=np.float32), s2])
    else:
        t = np.arange(n_active, dtype=np.float32) / SR
        body = 0.25 * np.sin(2.0 * np.pi * freq_hz * t) + 0.05 * np.sin(2.0 * np.pi * 2 * freq_hz * t)
    noise = (0.002 * rng.standard_normal(body.size)).astype(np.float32)
    body = body + noise
    pad = np.zeros(int(round(pad_s * SR)), dtype=np.float32)
    return np.concatenate([pad, body, pad]).astype(np.float32)


def _freq_embedder(freqs: list[float], *, dim: int = 8) -> bench.EmbedFn:
    """Content-dependent fake embedder: maps spectral peak frequency to a reproducible unit vector."""
    # Give each speaker frequency a fixed direction; close frequencies map close together.
    basis = np.array(
        [[np.cos(k * f / 120.0), np.sin(k * f / 120.0)] for f in freqs for k in range(1, dim // 2 + 1)],
        dtype=np.float64,
    ).reshape(len(freqs), dim)
    basis = basis / (np.linalg.norm(basis, axis=1, keepdims=True) + 1e-12)

    def embed(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size == 0:
            return np.zeros(dim, dtype=np.float64)
        spec = np.abs(np.fft.rfft(arr))
        bins = np.fft.rfftfreq(arr.size, d=1.0 / SR)
        # Focus on fundamental range used by generated voices.
        mask = (bins >= 120.0) & (bins <= 1200.0)
        if not np.any(mask) or float(spec[mask].max()) <= 1e-9:
            return np.zeros(dim, dtype=np.float64)
        peak_f = float(bins[mask][int(np.argmax(spec[mask]))])
        # Soft interpolation by proximity to known speaker fundamentals so noise/degradation shifts scores realistically.
        dists = np.abs(np.asarray(freqs) - peak_f)
        weights = np.exp(-0.5 * (dists / 18.0) ** 2)
        if float(weights.sum()) <= 1e-12:
            # Out-of-range frequency gets its own deterministic vector.
            return np.array([np.cos(peak_f), np.sin(peak_f), *[0.0] * (dim - 2)], dtype=np.float64)
        vec = (weights[:, None] * basis).sum(axis=0)
        # Tiny deterministic energy cue from clip RMS so degraded clips differ slightly.
        rms = float(np.sqrt(np.mean(arr * arr)))
        vec[0] += 0.02 * (rms - 0.18)
        return vec / (np.linalg.norm(vec) + 1e-12)

    return embed


def _make_corpus(tmp_path: Path, freqs: dict[str, float], *, clips_per_spk: int = 4, clip_s: float = 3.0) -> Path:
    root = tmp_path / "corpus"
    rng = np.random.default_rng(42)
    for spk, f in freqs.items():
        sdir = root / spk / "sess1"
        sdir.mkdir(parents=True)
        for i in range(clips_per_spk):
            wav = _tone_clip(f + float(rng.uniform(-1.5, 1.5)), clip_s, rng)
            path = sdir / f"utt_{i:02d}.flac" if i % 2 else sdir / f"utt_{i:02d}.wav"
            sf.write(path, wav, SR)
    return root


# Base synthetic speakers: spk_00 and spk_01 are intentionally very close (340 vs 344 Hz).
FREQS = {
    "spk_00": 340.0,
    "spk_01": 344.0,
    "spk_02": 450.0,
    "spk_03": 560.0,
    "spk_04": 680.0,
    "spk_05": 800.0,
    "spk_06": 930.0,
    "spk_07": 1060.0,
}


def test_discover_corpus_recursive_wav_and_flac(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, {"spk_a": 300.0, "spk_b": 500.0}, clips_per_spk=3, clip_s=1.0)
    (root / "spk_a" / ".hidden.wav").write_bytes(b"not audio")
    (root / "README.txt").write_text("ignore", encoding="utf-8")
    found = audio.discover_corpus(root)
    assert list(found) == ["spk_a", "spk_b"]
    assert len(found["spk_a"]) == 3
    assert {p.suffix for p in found["spk_a"]} == {".wav", ".flac"}


def test_trim_silence_and_crop_never_longer_than_asked() -> None:
    rng = np.random.default_rng(7)
    # 0.8 s leading silence, 0.7 s interior silence, 0.8 s trailing silence, ~1.7 s active speech.
    clip = _tone_clip(400.0, 4.0, rng, pad_s=0.8, gap_s=0.7)
    trimmed = audio.trim_silence(clip)
    assert trimmed.size > int(1.5 * SR)
    assert trimmed.size < int(2.0 * SR)

    for sec in (0.5, 1.0, 1.5, 2.5):
        cropped = audio.speech_only_crop(clip, sec)
        max_samples = int(round(sec * SR))
        assert cropped.size <= max_samples, f"crop for {sec}s returned {cropped.size} > {max_samples}"
        if sec <= 1.5:
            assert cropped.size == max_samples

    # Short clip yields None via degrade_clip rather than silently pretending it reached target duration.
    short_clip = _tone_clip(400.0, 0.8, rng)
    assert audio.degrade_clip("crop_1.5s", short_clip, noise_pool=[], rng=rng) is None
    assert audio.degrade_clip("crop_0.5s", short_clip, noise_pool=[], rng=rng) is not None


def test_partition_enrol_and_test_disjoint_and_cohort_disjoint(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=5, clip_s=2.0)
    corpus = audio.discover_corpus(root)
    part = bench.partition_speakers(
        corpus,
        enroll_seconds=6.0,
        seed=123,
        norm="asnorm",
        cohort_size=2,
        unenrolled_fraction=0.25,
    )
    assert len(part.cohort) == 2
    assert len(part.enrolled) >= 3
    assert len(part.unenrolled) >= 1
    assert set(part.cohort).isdisjoint(set(part.enrolled) | set(part.unenrolled))
    assert set(part.enrolled).isdisjoint(set(part.unenrolled))
    for spk in part.enrolled:
        enrol_paths = {c.path for c in part.enrol_clips[spk]}
        test_paths = {c.path for c in part.test_clips[spk]}
        assert enrol_paths.isdisjoint(test_paths)
        assert sum(c.duration_s for c in part.enrol_clips[spk]) >= 6.0
        assert len(test_paths) >= 1


def test_partition_rejects_overlapping_cohort_root(tmp_path: Path) -> None:
    eval_root = _make_corpus(tmp_path / "eval", {"spk_00": 340.0, "spk_01": 450.0, "spk_02": 560.0}, clips_per_spk=3, clip_s=2.0)
    cohort_root = _make_corpus(tmp_path / "cohort", {"spk_01": 450.0, "spk_99": 900.0}, clips_per_spk=2, clip_s=2.0)
    corpus = audio.discover_corpus(eval_root)
    with pytest.raises(ValueError, match="overlap"):
        bench.partition_speakers(corpus, enroll_seconds=4.0, norm="asnorm", cohort_root=cohort_root)


def test_phone_band_and_opus_absent_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    # 5 kHz tone should be heavily attenuated by 300-3400 Hz phone band limit + 8 kHz round trip.
    t = np.arange(SR, dtype=np.float32) / SR
    high = (0.3 * np.sin(2.0 * np.pi * 5000.0 * t)).astype(np.float32)
    voice = (0.3 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    high_out = audio.phone_band_8k(high)
    voice_out = audio.phone_band_8k(voice)
    assert float(np.sqrt(np.mean(high_out**2))) < 0.05 * float(np.sqrt(np.mean(high**2)))
    assert float(np.sqrt(np.mean(voice_out**2))) > 0.7 * float(np.sqrt(np.mean(voice**2)))
    assert high_out.size == high.size

    # When ffmpeg is absent, opus_status reports False and benchmark leaves phone_opus out with reason.
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    ok, reason, binary = audio.opus_status()
    assert not ok and "ffmpeg" in reason and binary is None

    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=3.0)
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(enroll_seconds=6.0, seed=0, norm="none", household_size=3, n_households=2, models=("fake",)),
        embed_loader=lambda _: _freq_embedder(list(FREQS.values())),
    )
    assert report["opus"]["included"] is False
    assert "ffmpeg" in report["opus"]["reason"]
    assert "phone_opus" not in report["models"]["fake"]["slices"]
    md = bench.format_markdown(report)
    assert "left out" in md and "ffmpeg" in md
    del rng


def test_benchmark_all_slices_deterministic_and_no_score_norm_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "onmysayso_voice.speakerid.score_norm", raising=False)  # other tests import it
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=5, clip_s=3.0)
    cfg = bench.BenchConfig(
        enroll_seconds=6.0,
        seed=5,
        norm="none",
        household_size=3,
        n_households=2,
        include_opus=False,
        models=("fake",),
    )
    loader = lambda _: _freq_embedder(list(FREQS.values()))
    r1 = bench.run_benchmark(root, cfg, embed_loader=loader)
    r2 = bench.run_benchmark(root, cfg, embed_loader=loader)
    assert "onmysayso_voice.speakerid.score_norm" not in sys.modules

    # Determinism check (ignoring CPU timing jitter).
    def strip_cpu(obj: dict) -> dict:
        out = {}
        for k, v in obj.items():
            if k in ("cpu_ms", "enroll_cpu_ms"):
                continue
            out[k] = strip_cpu(v) if isinstance(v, dict) else v
        return out

    assert strip_cpu(r1) == strip_cpu(r2)

    slices = r1["models"]["fake"]["slices"]
    expected = {
        "whole",
        "crop_0.5s",
        "crop_1.0s",
        "crop_1.5s",
        "crop_2.5s",
        "phone_band_8k",
        "reverb_mild",
        "reverb_heavy",
        "tv_10db",
        "living_room",
        "household_closest",
        "household_random",
    }
    assert expected <= set(slices)

    # 0.5 s crop is shorter than Policy.min_seconds (1.0 s), so every enrolled speaker must be refused.
    for lvl in SENSITIVITY:
        entry = slices["crop_0.5s"]["by_strictness"][lvl]
        assert entry["right_person_refused"]["rate"] == 1.0
        assert entry["wrong_person_accepted"]["rate"] == 0.0
        assert entry["n_trials"] > 0
        assert entry["right_person_refused"]["ci95"] is not None

    # CPU timings present for whole slice.
    assert slices["whole"]["cpu_ms"]["n"] > 0
    assert slices["whole"]["cpu_ms"]["p50_ms"] is not None
    assert slices["whole"]["cpu_ms"]["p95_ms"] is not None

    # Closest household should be strictly more similar than random households when there is a close pair.
    c_sim = np.mean([h["mean_pair_sim"] for h in slices["household_closest"]["households"]])
    r_sim = np.mean([h["mean_pair_sim"] for h in slices["household_random"]["households"]])
    assert c_sim >= r_sim

    # Total whole-slice trials must match the disjoint held-out test clip count (never enrolment clips).
    expected_part = bench.partition_speakers(
        audio.discover_corpus(root),
        enroll_seconds=cfg.enroll_seconds,
        seed=cfg.seed,
        norm=cfg.norm,
        unenrolled_fraction=cfg.unenrolled_fraction,
    )
    expected_trials = sum(len(v) for v in expected_part.test_clips.values())
    assert slices["whole"]["by_strictness"]["balanced"]["n_trials"] == expected_trials


def test_asnorm_lazy_import_and_interface(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, int] = {"init": 0, "score": 0}
    seen_shapes: list[tuple[int, ...]] = []

    class FakeAsNorm:
        def __init__(self, cohort: np.ndarray, top: int) -> None:
            calls["init"] += 1
            seen_shapes.append(cohort.shape)
            assert top >= 1 and top <= cohort.shape[0]
            self._cohort = cohort

        def score(self, enrolled: np.ndarray, test: np.ndarray) -> float:
            calls["score"] += 1
            e = np.asarray(enrolled, dtype=np.float64)
            t = np.asarray(test, dtype=np.float64)
            return float(e @ t / (np.linalg.norm(e) * np.linalg.norm(t) + 1e-12))

    fake_mod = types.ModuleType("onmysayso_voice.speakerid.score_norm")
    fake_mod.AsNorm = FakeAsNorm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onmysayso_voice.speakerid.score_norm", fake_mod)

    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=3.0)
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(
            enroll_seconds=6.0,
            seed=2,
            norm="asnorm",
            cohort_size=2,
            asnorm_top=50,
            household_size=3,
            n_households=1,
            include_opus=False,
            models=("fake",),
        ),
        embed_loader=lambda _: _freq_embedder(list(FREQS.values())),
    )
    assert calls["init"] == 1
    assert calls["score"] > 0
    assert seen_shapes[0][0] == 2  # 2 cohort speakers
    assert report["speakers"]["cohort"] == 2
    assert report["models"]["fake"]["norm"]["top"] == 2


def test_asked_xy_reported_on_close_pair(tmp_path: Path) -> None:
    # Three speakers with identical frequency guarantee at least two identical enrolled speakers regardless of split.
    close = {"spk_00": 400.0, "spk_01": 400.0, "spk_02": 400.0, "spk_03": 950.0}
    root = _make_corpus(tmp_path, close, clips_per_spk=4, clip_s=3.0)
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(
            enroll_seconds=6.0,
            seed=1,
            norm="none",
            unenrolled_fraction=0.25,
            household_size=3,
            n_households=1,
            include_opus=False,
            models=("fake",),
        ),
        embed_loader=lambda _: _freq_embedder([400.0, 700.0, 950.0]),
    )
    whole = report["models"]["fake"]["slices"]["whole"]["by_strictness"]["balanced"]
    assert whole["asked_xy"]["count"] > 0


def test_cli_run_writes_json_and_md(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=3.0)
    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"

    orig_run = cli.run_benchmark
    monkeypatch.setattr(
        cli,
        "run_benchmark",
        lambda r, cfg: orig_run(r, cfg, embed_loader=lambda _: _freq_embedder(list(FREQS.values()))),
    )
    rc = cli.main([
        "run",
        "--root",
        str(root),
        "--model",
        "campplus",
        "--enroll-seconds",
        "6",
        "--no-opus",
        "--seed",
        "0",
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "# Voice ID benchmark" in captured
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "campplus" in data["models"]
    assert out_md.read_text(encoding="utf-8") == captured


def test_env_smoke_runs_in_subprocess(tmp_path: Path) -> None:
    # Verify running against an alternate PYTHONPATH works cleanly for broken-copy checks.
    assert (REPO_ROOT / "evals" / "voice_id" / "bench.py").is_file()
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-c", "import evals.voice_id.bench as b; assert callable(b.partition_speakers)"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
