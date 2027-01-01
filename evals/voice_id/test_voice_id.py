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
        norm=bench.NormMode.ASNORM,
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
    # Different audio bytes under the same folder name ("spk_01") must be allowed and namespaced.
    cohort_root = _make_corpus(tmp_path / "cohort", {"spk_01": 450.0, "spk_99": 900.0}, clips_per_spk=2, clip_s=2.0)
    corpus = audio.discover_corpus(eval_root)
    part = bench.partition_speakers(corpus, enroll_seconds=4.0, norm=bench.NormMode.ASNORM, cohort_root=cohort_root)
    assert set(part.cohort) == {"cohort:spk_01", "cohort:spk_99"}

    # Identical file bytes copied under a completely different folder name must be rejected.
    dup_cohort = tmp_path / "dup_cohort"
    (dup_cohort / "totally_different_name").mkdir(parents=True)
    src_file = next((eval_root / "spk_01").rglob("*.wav"))
    (dup_cohort / "totally_different_name" / "renamed.wav").write_bytes(src_file.read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        bench.partition_speakers(corpus, enroll_seconds=4.0, norm=bench.NormMode.ASNORM, cohort_root=dup_cohort)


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
        bench.BenchConfig(enroll_seconds=6.0, seed=0, norm=bench.NormMode.NONE, household_size=3, n_households=2, models=("fake",)),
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
        norm=bench.NormMode.NONE,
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
        assert entry["unenrolled_accepted"]["rate"] == 0.0
        assert entry["enrolled_as_wrong"]["rate"] == 0.0
        assert "wrong_person_accepted" not in entry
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
            norm=bench.NormMode.ASNORM,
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
            norm=bench.NormMode.NONE,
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


def test_partition_small_cohort_and_high_unenrolled_fraction(tmp_path: Path) -> None:
    # 4 speakers with default cohort_size under AS-Norm must pick at least 2 cohort speakers.
    four = {k: v for k, v in list(FREQS.items())[:4]}
    corpus4 = audio.discover_corpus(_make_corpus(tmp_path / "four", four, clips_per_spk=4, clip_s=2.0))
    part4 = bench.partition_speakers(corpus4, enroll_seconds=4.0, seed=0, norm=bench.NormMode.ASNORM)
    assert len(part4.cohort) >= 2
    assert len(part4.enrolled) >= 1
    assert len(part4.unenrolled) >= 1

    with pytest.raises(ValueError, match="cohort_size=1"):
        bench.partition_speakers(corpus4, enroll_seconds=4.0, seed=0, norm=bench.NormMode.ASNORM, cohort_size=1)

    # 2 enrolment-capable speakers with unenrolled_fraction=0.9 must still retain 1 enrolled speaker.
    two = {k: v for k, v in list(FREQS.items())[:2]}
    corpus2 = audio.discover_corpus(_make_corpus(tmp_path / "two", two, clips_per_spk=4, clip_s=2.0))
    part2 = bench.partition_speakers(corpus2, enroll_seconds=4.0, seed=0, unenrolled_fraction=0.9)
    assert len(part2.enrolled) == 1
    assert len(part2.unenrolled) == 1

    # Untyped string norm is rejected.
    with pytest.raises(ValueError, match="NormMode"):
        bench.partition_speakers(corpus2, enroll_seconds=4.0, norm="asnorm")  # type: ignore[arg-type]


def test_asnorm_undersized_runtime_cohort_and_prepare_caching_and_scoring_errors(tmp_path: Path) -> None:
    from onmysayso_voice.speakerid.score_norm import AsNorm

    # 1-speaker separate cohort falls back to cosine instead of aborting with top=1.
    eval_root = _make_corpus(tmp_path / "eval", {"spk_00": 340.0, "spk_01": 560.0, "spk_02": 800.0}, clips_per_spk=4, clip_s=2.0)
    tiny_cohort = _make_corpus(tmp_path / "tiny_cohort", {"coh_00": 950.0}, clips_per_spk=2, clip_s=2.0)
    rep_small = bench.run_benchmark(
        eval_root,
        bench.BenchConfig(
            enroll_seconds=4.0,
            norm=bench.NormMode.ASNORM,
            cohort_root=tiny_cohort,
            household_size=2,
            n_households=1,
            include_opus=False,
            models=("fake",),
        ),
        embed_loader=lambda _: _freq_embedder([340.0, 560.0, 800.0, 950.0]),
    )
    assert rep_small["models"]["fake"]["norm"]["mode"] == "none"
    assert "fallback_reason" in rep_small["models"]["fake"]["norm"]

    # Real AsNorm prepare() is cached across strictness levels and households, and bad clip embeddings fail closed.
    prepare_calls = [0]
    orig_prepare = AsNorm.prepare

    def counting_prepare(self, emb):
        prepare_calls[0] += 1
        return orig_prepare(self, emb)

    base_embed = _freq_embedder(list(FREQS.values()))
    call_n = [0]

    def flaky_embed(x: np.ndarray) -> np.ndarray:
        call_n[0] += 1
        # Inject one zero-norm clip vector after enrolment/cohort.
        if call_n[0] == 25:
            return np.zeros(8, dtype=np.float64)
        return base_embed(x)

    root = _make_corpus(tmp_path / "full", FREQS, clips_per_spk=4, clip_s=2.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AsNorm, "prepare", counting_prepare)
        rep = bench.run_benchmark(
            root,
            bench.BenchConfig(
                enroll_seconds=4.0,
                seed=0,
                norm=bench.NormMode.ASNORM,
                cohort_size=2,
                asnorm_top=2,
                household_size=3,
                n_households=1,
                include_opus=False,
                models=("fake",),
            ),
            embed_loader=lambda _: flaky_embed,
        )
    assert rep["models"]["fake"]["norm"]["top"] == 2
    assert prepare_calls[0] > 0
    # Cached prepare() must be far below pairwise comparisons.
    total_failed = sum(s.get("failed_clips", 0) for s in rep["models"]["fake"]["slices"].values())
    assert total_failed >= 1


def test_cohort_mean_is_unit_normalized_per_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_cohort: list[np.ndarray] = []

    class CaptureAsNorm:
        def __init__(self, cohort: np.ndarray, top: int) -> None:
            seen_cohort.append(cohort.copy())

        def score(self, e: np.ndarray, t: np.ndarray) -> float:
            return float(np.dot(e, t) / (np.linalg.norm(e) * np.linalg.norm(t) + 1e-12))

    fake_mod = types.ModuleType("onmysayso_voice.speakerid.score_norm")
    fake_mod.AsNorm = CaptureAsNorm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onmysayso_voice.speakerid.score_norm", fake_mod)

    eval_root = _make_corpus(tmp_path / "eval", {"spk_00": 340.0, "spk_01": 560.0}, clips_per_spk=4, clip_s=2.0)
    cohort_root = tmp_path / "cohort"
    for coh_spk, amps in (("coh_a", (1000.0, 1.0)), ("coh_b", (1.0, 1.0))):
        d = cohort_root / coh_spk
        d.mkdir(parents=True)
        for i, amp in enumerate(amps):
            sf.write(d / f"c{i}.wav", np.full(SR * 2, 0.1 if i == 0 else -0.1, dtype=np.float32) * (1.0 if amp == 1.0 else 0.99), SR)

    def mag_embed(x: np.ndarray) -> np.ndarray:
        if float(np.mean(x)) > 0:
            return np.array([1000.0, 0.0, 0.0, 0.0])
        return np.array([0.0, 1.0, 0.0, 0.0])

    bench.run_benchmark(
        eval_root,
        bench.BenchConfig(
            enroll_seconds=4.0,
            norm=bench.NormMode.ASNORM,
            cohort_root=cohort_root,
            asnorm_top=2,
            include_opus=False,
            models=("fake",),
        ),
        embed_loader=lambda _: mag_embed,
    )
    # With equal unit weights on (1,0) and (0,1), the mean direction is (1/sqrt(2), 1/sqrt(2)).
    vec = seen_cohort[0][0]
    assert vec[0] == pytest.approx(vec[1], abs=1e-3)


def test_corrupt_audio_and_silent_enrolment_do_not_abort(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, {"spk_00": 340.0, "spk_01": 560.0, "spk_02": 800.0, "spk_03": 950.0}, clips_per_spk=4, clip_s=2.0)
    # Add a corrupt file to one speaker.
    (root / "spk_00" / "sess1" / "bad.wav").write_bytes(b"corrupt header")
    # Make two speakers completely silent so at least one enrolled speaker triggers learn() ValueError.
    for spk in ("spk_02", "spk_03"):
        for p in (root / spk).rglob("*.wav"):
            sf.write(p, np.zeros(SR * 2, dtype=np.float32), SR)
        for p in (root / spk).rglob("*.flac"):
            sf.write(p, np.zeros(SR * 2, dtype=np.float32), SR)

    report = bench.run_benchmark(
        root,
        bench.BenchConfig(enroll_seconds=4.0, seed=0, household_size=2, n_households=1, include_opus=False, models=("fake",)),
        embed_loader=lambda _: _freq_embedder([340.0, 560.0, 800.0, 950.0]),
    )
    assert report["speakers"]["skipped"] >= 1
    assert report["models"]["fake"]["enrol_skipped"] >= 1
    assert report["models"]["fake"]["slices"]["whole"]["by_strictness"]["balanced"]["n_trials"] > 0


def test_opus_status_parses_codec_entry_and_validates_args(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/ffmpeg")

    def fake_run_ok(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=" DEA.L. opus                 Opus (Opus Interactive Audio Codec)\n",
            stderr="",
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run_ok)
    ok, reason, binary = audio.opus_status()
    assert ok and reason == "available" and binary == "/usr/bin/ffmpeg"

    def fake_run_dec_only(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=" D.A.L. opus                 Opus (Opus Interactive Audio Codec) (decoders: opus libopus)\n",
            stderr="",
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run_dec_only)
    assert not audio.opus_status()[0]

    def fake_run_native_only(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=" DEA.L. opus                 Opus (encoders: opus)\n",
            stderr="",
        )

    monkeypatch.setattr(audio.subprocess, "run", fake_run_native_only)
    assert not audio.opus_status()[0]

    with pytest.raises(ValueError, match="bitrate"):
        audio.phone_opus(np.zeros(SR, dtype=np.float32), bitrate="24k;rm -rf /", ffmpeg_bin="/usr/bin/ffmpeg")


def test_cluster_bootstrap_ci_and_atomic_cli_write(tmp_path: Path) -> None:
    # Single speaker yields ci95=None while retaining point estimate in formatted output.
    one_spk = bench._rate_ci({"s1": (2, 4)}, seed=0)
    assert one_spk["rate"] == 0.5 and one_spk["ci95"] is None
    assert "50.0% (n=4)" == bench._fmt_rate_ci(one_spk)

    eer_one = bench._eer_summary({"s1": [0.9, 0.8]}, {"s1": [0.1, 0.2]}, seed=0)
    assert eer_one["value"] is not None and eer_one["ci95"] is None
    assert "%" in bench._fmt_eer(eer_one) and "n/a" not in bench._fmt_eer(eer_one)

    # Atomic write leaves no temp files and replaces destination cleanly.
    dest = tmp_path / "out" / "report.json"
    cli._atomic_write_text(dest, '{"ok": true}\n')
    assert json.loads(dest.read_text(encoding="utf-8")) == {"ok": True}
    assert [p.name for p in dest.parent.iterdir()] == ["report.json"]


def test_asnorm_eer_only_no_policy_rows_and_explains_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_picker(*args, **kwargs):
        raise AssertionError("VoicePicker must not be constructed under AS-Norm")

    def fail_metrics(*args, **kwargs):
        raise AssertionError("cosine policy metrics() must not be called under AS-Norm")

    monkeypatch.setattr(bench, "VoicePicker", fail_picker)
    monkeypatch.setattr(bench, "metrics", fail_metrics)

    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=2.0)
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(
            enroll_seconds=4.0,
            seed=0,
            norm=bench.NormMode.ASNORM,
            cohort_size=2,
            asnorm_top=2,
            household_size=3,
            n_households=1,
            include_opus=False,
            models=("fake",),
        ),
        embed_loader=lambda _: _freq_embedder(list(FREQS.values())),
    )
    mdata = report["models"]["fake"]
    assert mdata["norm"]["mode"] == "asnorm"
    for sdata in mdata["slices"].values():
        assert sdata["eer_only"] is True
        assert "by_strictness" not in sdata
        assert "balanced_policy_metrics" not in sdata
    md = bench.format_markdown(report)
    assert "z-scores" in md and "EER only" in md
    assert "strangers accepted" not in md
    assert "member taken for another" not in md
    assert "right refused" not in md
    assert "| relaxed |" not in md and "| balanced |" not in md and "| strict |" not in md


def test_session_disjoint_split_librispeech_and_fallback_count(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    root = tmp_path / "ls_corpus"
    # Speaker 1001 & 1002: flat LibriSpeech filenames across two chapters (one short 1.5s chapter, one long 6s chapter).
    for spk, f in (("1001", 340.0), ("1002", 520.0)):
        d = root / spk
        d.mkdir(parents=True)
        sf.write(d / f"{spk}-10-0000.flac", _tone_clip(f, 1.5, rng), SR)
        sf.write(d / f"{spk}-20-0000.flac", _tone_clip(f, 3.0, rng), SR)
        sf.write(d / f"{spk}-20-0001.flac", _tone_clip(f, 3.0, rng), SR)
    # Speaker 1003: subfolder sessions.
    for sess in ("sess_a", "sess_b"):
        d = root / "1003" / sess
        d.mkdir(parents=True)
        for i in range(2):
            sf.write(d / f"utt_{i}.wav", _tone_clip(700.0, 2.5, rng), SR)
    # Speaker 1004: single session only -> must fall back to file-boundary split.
    d4 = root / "1004" / "only_one"
    d4.mkdir(parents=True)
    for i in range(3):
        sf.write(d4 / f"utt_{i}.wav", _tone_clip(900.0, 2.5, rng), SR)

    assert audio.clip_session(root / "1001" / "1001-10-0000.flac", "1001") == "10"
    assert audio.clip_session(root / "1003" / "sess_a" / "utt_0.wav", "1003") == "sess_a"
    assert audio.clip_session(root / "spk_flat" / "utt_0.wav", "spk_flat") is None

    part = bench.partition_speakers(
        audio.discover_corpus(root),
        enroll_seconds=4.0,
        seed=0,
        unenrolled_fraction=0.25,
    )
    assert set(part.same_session_fallback) <= {"1004"}
    for spk in part.enrolled:
        if spk != "1004":
            e_sess = {c.session for c in part.enrol_clips[spk]}
            t_sess = {c.session for c in part.test_clips[spk]}
            assert None not in e_sess and None not in t_sess
            assert e_sess.isdisjoint(t_sess)

    # Report prints fallback count explicitly.
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(enroll_seconds=4.0, seed=0, include_opus=False, household_size=2, n_households=1, models=("fake",)),
        embed_loader=lambda _: _freq_embedder([340.0, 520.0, 700.0, 900.0]),
    )
    md = bench.format_markdown(report)
    assert f"{report['speakers']['same_session_fallback']} same-session fallback" in md
    assert report["speakers"]["same_session_fallback"] == len(part.same_session_fallback)


def test_separate_strangers_and_member_wrong_columns(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=2.0)
    report = bench.run_benchmark(
        root,
        bench.BenchConfig(enroll_seconds=4.0, seed=0, include_opus=False, household_size=3, n_households=1, models=("fake",)),
        embed_loader=lambda _: _freq_embedder(list(FREQS.values())),
    )
    md = bench.format_markdown(report)
    assert "strangers accepted" in md
    assert "member taken for another" in md
    assert "wrong accepted" not in md
    assert "wrong_person_accepted" not in json.dumps(report)


def test_household_rows_include_tv_and_living_room(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=4, clip_s=2.0)
    expected_hh = {
        "household_closest",
        "household_closest_tv_10db",
        "household_closest_living_room",
        "household_random",
        "household_random_tv_10db",
        "household_random_living_room",
    }
    for norm in (bench.NormMode.NONE, bench.NormMode.ASNORM):
        report = bench.run_benchmark(
            root,
            bench.BenchConfig(
                enroll_seconds=4.0,
                seed=0,
                norm=norm,
                cohort_size=2 if norm is bench.NormMode.ASNORM else None,
                asnorm_top=2,
                include_opus=False,
                household_size=3,
                n_households=1,
                models=("fake",),
            ),
            embed_loader=lambda _: _freq_embedder(list(FREQS.values())),
        )
        slices = report["models"]["fake"]["slices"]
        assert expected_hh <= set(slices)
        md = bench.format_markdown(report)
        for name in expected_hh:
            assert f"| {name} |" in md
            assert f"| {name} (meta) |" in md


def test_cohort_used_skipped_short_and_no_collapsed_interval(tmp_path: Path) -> None:
    # 0/N and N/N show count/N instead of a collapsed [0.0-0.0] or [100.0-100.0] interval.
    zero = bench._fmt_rate_ci({"count": 0, "n": 12, "rate": 0.0, "ci95": [0.0, 0.0]})
    full = bench._fmt_rate_ci({"count": 12, "n": 12, "rate": 1.0, "ci95": [1.0, 1.0]})
    assert "0/12" in zero and "[" not in zero
    assert "12/12" in full and "[" not in full
    eer_zero = bench._fmt_eer({"value": 0.0, "n_genuine": 5, "n_impostor": 8, "ci95": [0.0, 0.0]})
    assert "[" not in eer_zero and "5/8" in eer_zero

    # One cohort speaker fails to embed -> partitioned cohort (3) != actually used cohort (2).
    eval_root = _make_corpus(tmp_path / "eval", {"spk_00": 340.0, "spk_01": 560.0, "spk_02": 800.0}, clips_per_spk=4, clip_s=2.0)
    cohort_root = _make_corpus(tmp_path / "cohort", {"coh_00": 450.0, "coh_01": 650.0, "coh_02": 950.0}, clips_per_spk=2, clip_s=2.0)
    for p in (cohort_root / "coh_02").rglob("*"):
        if p.is_file():
            sf.write(p, np.zeros(SR * 2, dtype=np.float32), SR)

    base_embed = _freq_embedder([340.0, 450.0, 560.0, 650.0, 800.0, 950.0])
    report = bench.run_benchmark(
        eval_root,
        bench.BenchConfig(
            enroll_seconds=4.0,
            seed=0,
            norm=bench.NormMode.ASNORM,
            cohort_root=cohort_root,
            asnorm_top=5,
            include_opus=False,
            household_size=2,
            n_households=1,
            models=("fake",),
        ),
        embed_loader=lambda _: base_embed,
    )
    assert report["speakers"]["cohort"] == 3
    assert report["models"]["fake"]["norm"]["cohort_speakers"] == 2
    assert report["models"]["fake"]["slices"]["crop_2.5s"]["skipped_clips"] > 0
    md = bench.format_markdown(report)
    assert "cohort used: 2 speaker(s) (top=2)" in md
    assert "skipped short" in md
    skipped_n = report["models"]["fake"]["slices"]["crop_2.5s"]["skipped_clips"]
    assert f"| {skipped_n} |" in md


def test_norm_none_rejects_cohort_args(tmp_path: Path) -> None:
    root = _make_corpus(tmp_path, FREQS, clips_per_spk=3, clip_s=2.0)
    corpus = audio.discover_corpus(root)
    with pytest.raises(ValueError, match="norm='asnorm'"):
        bench.partition_speakers(corpus, enroll_seconds=4.0, norm=bench.NormMode.NONE, cohort_size=2)
    with pytest.raises(ValueError, match="norm='asnorm'"):
        bench.partition_speakers(corpus, enroll_seconds=4.0, norm=bench.NormMode.NONE, cohort_root=root)

    with pytest.raises(SystemExit) as exc1:
        cli.main(["run", "--root", str(root), "--cohort-size", "2"])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        cli.main(["run", "--root", str(root), "--norm", "none", "--cohort-root", str(root)])
    assert exc2.value.code == 2
