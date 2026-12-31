"""Offline tests for evals/wake/ using a fake detector (no pymicro_wakeword required)."""

from __future__ import annotations

import builtins
import json
import math
import wave
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.wake import run as wake_run
from onmysayso_voice.transport.types import SAMPLE_RATE


def _write_pcm16_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def _frames_to_pcm16(probs: list[float]) -> bytes:
    """Encode one desired probability [0, 1] per 320-byte (10 ms) frame into int16 PCM."""
    out = bytearray()
    for p in probs:
        val = int(round(max(0.0, min(1.0, p)) * 32767.0))
        out.extend(np.full(160, val, dtype="<i2").tobytes())
    return bytes(out)


class _FakeFeatures:
    """Returns one feature vector per 320-byte chunk and counts calls."""

    def __init__(self, counter: dict[str, int] | None = None) -> None:
        self._counter = counter

    def process_streaming(self, chunk: bytes) -> list[float]:
        if self._counter is not None:
            self._counter["calls"] += 1
        arr = np.frombuffer(chunk, dtype="<i2")
        p = float(np.mean(np.abs(arr))) / 32767.0
        return [p]


class _FakeMicroWakeWord:
    """Matches pymicro_wakeword.MicroWakeWord's streaming contract used by evals/wake/run.py."""

    def __init__(self, spec: wake_run.ModelSpec, *, stride: int = 1, scale: float = 1.0) -> None:
        self.spec = spec
        self.probability_cutoff = spec.cutoff
        self._stride = stride
        self._scale = scale
        self._features: list[float] = []
        self._probabilities: deque[float] = deque(maxlen=wake_run.WINDOW_LEN)
        self.seen_cutoffs: list[float] = []

    def process_streaming(self, feature: float) -> None:
        self.seen_cutoffs.append(self.probability_cutoff)
        self._features.append(feature)
        if len(self._features) >= self._stride:
            p = min(1.0, max(0.0, self._features[-1] * self._scale))
            self._probabilities.append(p)
            self._features.clear()


def _spec(name: str = "on_my_say_so", cutoff: float = 0.9) -> wake_run.ModelSpec:
    return wake_run.ModelSpec(name=name, config_path=Path(f"{name}.json"), cutoff=cutoff)


def _write_model_json(folder: Path, name: str, cutoff: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.json"
    p.write_text(json.dumps({"micro": {"probability_cutoff": cutoff}}), encoding="utf-8")
    return p


# -- 1. Counting rule & single feature pass ------------------------------------------------------------------------


def test_counting_rule_five_step_mean_and_single_feature_pass() -> None:
    feat_calls = {"calls": 0}
    created: list[_FakeMicroWakeWord] = []

    def feat_factory() -> _FakeFeatures:
        return _FakeFeatures(feat_calls)

    def model_factory(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        m = _FakeMicroWakeWord(spec, stride=1)
        created.append(m)
        return m

    specs = [_spec("m1", 0.9), _spec("m2", 0.77), _spec("m3", 0.85)]

    # 4 high frames: window never reaches length 5 -> 0 wakes even at cutoff 0.5.
    four_high = _frames_to_pcm16([0.99] * 4)
    out4 = wake_run.score_pcm_segments(
        [("four.wav", four_high)], specs, set_name="s", feat_factory=feat_factory, model_factory=model_factory
    )
    assert out4.counts[0] == [0, 0, 0, 0, 0, 0]
    # Single feature pass across all 3 models (4 chunks, NOT 12).
    assert feat_calls["calls"] == 4
    assert all(all(c == 2.0 for c in m.seen_cutoffs) for m in created)

    # Mean = 0.88 -> fires at 0.5, 0.7; NOT at device 0.9, 0.9, 0.95, 0.98.
    pcm_88 = _frames_to_pcm16([0.88] * 5)
    out88 = wake_run.score_pcm_segments(
        [("p88.wav", pcm_88)], [_spec("on_my_say_so", 0.9)], set_name="s", feat_factory=_FakeFeatures, model_factory=model_factory
    )
    # index order: [device(0.9), 0.5, 0.7, 0.9, 0.95, 0.98]
    assert out88.counts[0] == [0, 1, 1, 0, 0, 0]

    # Mean = 0.91 -> fires at device 0.9, 0.5, 0.7, 0.9; NOT at 0.95, 0.98.
    pcm_91 = _frames_to_pcm16([0.91] * 5)
    out91 = wake_run.score_pcm_segments(
        [("p91.wav", pcm_91)], [_spec("on_my_say_so", 0.9)], set_name="s", feat_factory=_FakeFeatures, model_factory=model_factory
    )
    assert out91.counts[0] == [1, 1, 1, 1, 0, 0]

    # With stride=2, non-step calls (where _features is still non-empty) must not double-count.
    def stride2_factory(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        return _FakeMicroWakeWord(spec, stride=2)

    out_s2 = wake_run.score_pcm_segments(
        [("s2.wav", _frames_to_pcm16([0.95] * 8))],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=stride2_factory,
    )
    # 8 chunks at stride=2 -> only 4 model steps -> len(_probabilities) == 4 -> 0 wakes.
    assert out_s2.counts[0][0] == 0
    out_s2_ten = wake_run.score_pcm_segments(
        [("s2.wav", _frames_to_pcm16([0.95] * 10))],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=stride2_factory,
    )
    # 10 chunks at stride=2 -> 5 model steps -> 1 wake.
    assert out_s2_ten.counts[0][0] == 1


# -- 2. Two-second cooldown rule -----------------------------------------------------------------------------------


def test_two_second_cooldown_suppresses_inside_window_and_allows_at_boundary() -> None:
    # Each frame is 10 ms. Put 5 high frames (0.99) ending at t=0.50 s (indices 45..49).
    probs = [0.0] * 300
    for i in range(45, 50):
        probs[i] = 0.99  # fires at t = 0.50 s
    # Put a second burst ending at t = 2.49 s (1.99 s later -> just under 2 s -> suppressed).
    for i in range(244, 249):
        probs[i] = 0.99
    pcm_suppressed = _frames_to_pcm16(probs)
    out_sup = wake_run.score_pcm_segments(
        [("cool1.wav", pcm_suppressed)],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=_FakeMicroWakeWord,
    )
    assert out_sup.counts[0][0] == 1

    # Put a burst ending at t = 2.50 s (exactly 2.00 s later -> allowed -> 2 wakes).
    probs2 = [0.0] * 300
    for i in range(45, 50):
        probs2[i] = 0.99
    for i in range(245, 250):
        probs2[i] = 0.99
    out_allow = wake_run.score_pcm_segments(
        [("cool2.wav", _frames_to_pcm16(probs2))],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=_FakeMicroWakeWord,
    )
    assert out_allow.counts[0][0] == 2


# -- 3. No wake across a join & short files joined -----------------------------------------------------------------


def test_no_wake_across_join_and_fresh_state_per_file() -> None:
    # Two 1.0 s files (short, < 2 s): A ends with 2 high frames (mean 0.396 < 0.5),
    # B starts with 2 high frames (len < 5). If state leaked across the join, the
    # combined 4 high frames would give mean 0.792 and fire at 0.5 and 0.7.
    pcm_a = _frames_to_pcm16([0.0] * 98 + [0.99] * 2)
    pcm_b = _frames_to_pcm16([0.99] * 2 + [0.0] * 98)
    out = wake_run.score_pcm_segments(
        [("a.wav", pcm_a), ("b.wav", pcm_b)],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=_FakeMicroWakeWord,
        dump_device_wakes=True,
    )
    assert out.files == 2
    assert out.duration_s == pytest.approx(2.0, abs=1e-6)
    assert out.counts[0] == [0, 0, 0, 0, 0, 0]

    # Cooldown must also reset at the file boundary: wake at end of A AND wake at start of B -> 2 wakes.
    wake_end = _frames_to_pcm16([0.0] * 95 + [0.99] * 5)
    wake_start = _frames_to_pcm16([0.99] * 5 + [0.0] * 95)
    out_two = wake_run.score_pcm_segments(
        [("a.wav", wake_end), ("b.wav", wake_start)],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        feat_factory=_FakeFeatures,
        model_factory=_FakeMicroWakeWord,
        dump_device_wakes=True,
    )
    assert out_two.counts[0][0] == 2
    assert [(ev.file, ev.second) for ev in out_two.dumped] == [("a.wav", 1.0), ("b.wav", 0.05)]


def test_plan_batches_joins_short_files_and_respects_limit_hours(tmp_path: Path) -> None:
    short1 = tmp_path / "s1.wav"
    short2 = tmp_path / "s2.wav"
    short3 = tmp_path / "s3.wav"
    long1 = tmp_path / "l1.wav"
    _write_pcm16_wav(short1, _frames_to_pcm16([0.0] * 80))   # 0.8 s
    _write_pcm16_wav(short2, _frames_to_pcm16([0.0] * 130))  # 1.3 s (0.8 + 1.3 = 2.1 >= 2.0)
    _write_pcm16_wav(short3, _frames_to_pcm16([0.0] * 50))   # 0.5 s remainder
    _write_pcm16_wav(long1, _frames_to_pcm16([0.0] * 250))   # 2.5 s

    batches, bad = wake_run._plan_batches([short1, short2, short3, long1], limit_hours=None, seed=0)
    assert bad == 0
    # Long file stays solo; short files are joined into fewer batches than files (not dropped).
    assert any(b == [long1] for b in batches)
    short_batches = [b for b in batches if b != [long1]]
    assert 1 <= len(short_batches) <= 2
    assert {p for b in short_batches for p in b} == {short1, short2, short3}

    # limit_hours stops early once selected duration reaches the limit.
    limited, _ = wake_run._plan_batches([long1, short1, short2, short3], limit_hours=1.0 / 3600.0, seed=0)
    flat = [p for b in limited for p in b]
    assert len(flat) < 4


# -- 4. Exact 95% Poisson confidence interval ----------------------------------------------------------------------


def test_poisson_interval_exact_and_zero_wakes_gives_upper_bound() -> None:
    # 0 wakes in 1 hour: (0, -ln(0.025)) = (0.0, 3.688879...)
    lo0, hi0 = wake_run.poisson_rate_ci_95(0, 1.0)  # type: ignore[misc]
    assert lo0 == 0.0
    assert hi0 == pytest.approx(-math.log(0.025), rel=1e-9)
    assert hi0 > 3.68

    # 0 wakes in 10 hours: upper bound scales as 1/H.
    lo10, hi10 = wake_run.poisson_rate_ci_95(0, 10.0)  # type: ignore[misc]
    assert lo10 == 0.0
    assert hi10 == pytest.approx(-math.log(0.025) / 10.0, rel=1e-9)

    # Known Garwood values: k=1 -> [0.0253178, 5.5716434]; k=10 -> [4.7953887, 18.390356].
    lo1, hi1 = wake_run.poisson_rate_ci_95(1, 1.0)  # type: ignore[misc]
    assert lo1 == pytest.approx(0.0253178, rel=1e-5)
    assert hi1 == pytest.approx(5.5716434, rel=1e-5)

    lok, hik = wake_run.poisson_rate_ci_95(10, 2.0)  # type: ignore[misc]
    assert lok == pytest.approx(4.7953887 / 2.0, rel=1e-5)
    assert hik == pytest.approx(18.390356 / 2.0, rel=1e-5)

    assert wake_run.poisson_rate_ci_95(0, 0.0) is None
    with pytest.raises(ValueError):
        wake_run.poisson_rate_ci_95(-1, 1.0)

    # Markdown report never prints plain "0" rate for zero wakes.
    st0 = wake_run._make_cutoff_stats(0.9, 0, 2.0)
    txt = wake_run._fmt_rate_ci(st0)
    assert "<=" in txt and "upper bound" in txt


# -- 5. Control clip enforcement -----------------------------------------------------------------------------------


def test_control_that_does_not_fire_stops_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech"
    _write_pcm16_wav(speech_dir / "bg.wav", _frames_to_pcm16([0.1] * 250))
    control_wav = tmp_path / "control.wav"
    _write_pcm16_wav(control_wav, _frames_to_pcm16([0.05] * 100))

    feat_calls = {"calls": 0}

    def low_model(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        # Always below 0.9 even after normalization.
        return _FakeMicroWakeWord(spec, scale=0.2)

    rc = wake_run.main(
        [
            "--set", f"speech={speech_dir}",
            "--models-dir", str(models_dir),
            "--control", f"on_my_say_so={control_wav}",
        ],
        feat_factory=lambda: _FakeFeatures(feat_calls),
        model_factory=low_model,
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "did not fire" in err.lower()
    # Speech set (250 chunks) must not have been scanned after the failed control (100 chunks).
    assert feat_calls["calls"] == 100


def test_without_control_report_says_none_run(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech" / "nested"
    _write_pcm16_wav(speech_dir / "secret_clip_name.wav", _frames_to_pcm16([0.01] * 50))
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    rc = wake_run.main(
        [
            "--set", f"speech={tmp_path / 'speech'}",
            "--models-dir", str(models_dir),
            "--output-json", str(out_json),
            "--output-md", str(out_md),
        ],
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _FakeMicroWakeWord(spec, scale=0.1),
    )
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "Control: none run." in md
    assert data["control"]["status"] == "none_run"
    assert "secret_clip_name" not in md
    assert "secret_clip_name" not in json.dumps(data)


# -- 6. Dump path refusal & allowed external dump ------------------------------------------------------------------


def test_dump_wakes_refuses_paths_inside_repo_and_allows_external(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = wake_run._repo_root()
    inside = repo / "evals" / "wake" / "should_not_exist.jsonl"
    symlink_in = tmp_path / "link_to_repo"
    symlink_in.symlink_to(repo / "evals" / "wake")

    with pytest.raises(ValueError, match="outside the repository"):
        wake_run.check_dump_path(inside)
    with pytest.raises(ValueError, match="outside the repository"):
        wake_run.check_dump_path(symlink_in / "via_link.jsonl")

    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech"
    _write_pcm16_wav(speech_dir / "tone.wav", _frames_to_pcm16([0.5] * 20))

    rc_bad = wake_run.main(
        ["--set", f"speech={speech_dir}", "--models-dir", str(models_dir), "--dump-wakes", str(inside)],
        feat_factory=_FakeFeatures,
        model_factory=_FakeMicroWakeWord,
    )
    assert rc_bad == 1
    assert "outside the repository" in capsys.readouterr().err
    assert not inside.exists()

    # External path is allowed and writes file name, second, and score.
    dump_file = tmp_path / "wakes.jsonl"
    rc_ok = wake_run.main(
        [
            "--set", f"speech={speech_dir}",
            "--models-dir", str(models_dir),
            "--dump-wakes", str(dump_file),
            "--level-dbfs", "-1",
        ],
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _FakeMicroWakeWord(spec, scale=1.5),
    )
    assert rc_ok == 0
    rows = [json.loads(line) for line in dump_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 1
    assert rows[0]["file"] == "tone.wav"
    assert isinstance(rows[0]["second"], float)
    assert rows[0]["score"] > 0.9


# -- 7. Optional dependency, unreadable files, normalization, model loading ---------------------------------------


def test_missing_pymicro_wakeword_exits_2_with_plain_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech"
    _write_pcm16_wav(speech_dir / "a.wav", _frames_to_pcm16([0.0] * 50))

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pymicro_wakeword" or name.startswith("pymicro_wakeword."):
            raise ImportError("No module named 'pymicro_wakeword'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rc = wake_run.main(["--set", f"speech={speech_dir}", "--models-dir", str(models_dir)])
    assert rc == 2
    err = capsys.readouterr().err.strip()
    assert "pymicro_wakeword" in err
    assert "\n" not in err


def test_unreadable_file_counted_and_rms_normalization_does_not_clip(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech"
    _write_pcm16_wav(speech_dir / "good.wav", _frames_to_pcm16([0.1] * 250))
    corrupt = speech_dir / "sub" / "bad.wav"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"not a wav file at all")

    res = wake_run.evaluate_sets(
        [("speech", speech_dir)],
        wake_run.load_model_specs(models_dir),
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _FakeMicroWakeWord(spec, scale=0.1),
        progress_stream=None,
    )
    assert res.sets[0].files == 1
    assert res.sets[0].unreadable_files == 1

    # Quiet sine reaches -26 dBFS RMS.
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    quiet = (0.001 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    leveled, limited_quiet = wake_run.normalize_to_dbfs(quiet, -26.0)
    assert limited_quiet is False
    assert wake_run.rms(leveled) == pytest.approx(10.0 ** (-26.0 / 20.0), rel=1e-3)

    # High-crest-factor impulse is limited to HEADROOM instead of clipping.
    impulse = np.zeros(1000, dtype=np.float32)
    impulse[0] = 0.5
    safe, limited_imp = wake_run.normalize_to_dbfs(impulse, -1.0)
    assert limited_imp is True
    assert float(np.max(np.abs(safe))) <= wake_run.HEADROOM + 1e-6


def test_loads_a_models_folder_and_extra_model(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for name, cutoff in (("on_my_say_so", 0.9), ("hey_say_so", 0.77), ("okay_say_so", 0.85)):
        _write_model_json(models_dir, name, cutoff)
    extra = _write_model_json(tmp_path, "stop", 0.82)
    specs = wake_run.load_model_specs(models_dir, [("stop", extra)])
    names = {s.name: s.cutoff for s in specs}
    assert names["on_my_say_so"] == pytest.approx(0.9)
    assert names["hey_say_so"] == pytest.approx(0.77)
    assert names["okay_say_so"] == pytest.approx(0.85)
    assert names["stop"] == pytest.approx(0.82)


# -- 8. Device rule, VAD model, peak limit, dump checks, and regression tests --------------------------------------


def _step_probs_to_u8(vals: list[int]) -> list[tuple[int | None, int]]:
    hist: deque[int] = deque(maxlen=wake_run.WINDOW_LEN)
    out: list[tuple[int | None, int]] = []
    for p in vals:
        hist.append(p)
        s = sum(hist) if len(hist) == wake_run.WINDOW_LEN else None
        out.append((s, p))
    return out


def test_device_rule_no_voice_no_wake() -> None:
    sums = _step_probs_to_u8([250] * 10)
    assert wake_run.device_wake_steps(sums, [False] * 10, 0.9) == []
    assert wake_run.device_wake_steps(sums, [False] * 7 + [True] * 3, 0.9) == [7]


def test_device_rule_waits_for_100_low_steps_before_next_wake() -> None:
    # Cutoff 0.9 -> p_lim = int(0.9 * 255) = 229, s_lim = 1145.
    # Wake at step 4. Then 99 low steps (228 < 229), then high burst -> must NOT fire again.
    vals_99 = [250] * 5 + [228] * 99 + [250] * 10
    fired_99 = wake_run.device_wake_steps(_step_probs_to_u8(vals_99), [True] * len(vals_99), 0.9)
    assert fired_99 == [4]

    # With 100 low steps (228 < 229), then high burst -> fires again once 5-step sum > 1145.
    # At step 105 (index 5 + 100 = 105): last 5 values are [228, 228, 228, 228, 250] = 1162 > 1145!
    vals_100 = [250] * 5 + [228] * 100 + [250] * 10
    fired_100 = wake_run.device_wake_steps(_step_probs_to_u8(vals_100), [True] * len(vals_100), 0.9)
    assert fired_100 == [4, 105]

    # Exact p_lim (229) is NOT below cutoff, so 100 steps at 229 do NOT clear cooldown.
    vals_eq = [250] * 5 + [229] * 100 + [250] * 10
    fired_eq = wake_run.device_wake_steps(_step_probs_to_u8(vals_eq), [True] * len(vals_eq), 0.9)
    assert fired_eq == [4]


def test_device_rule_uses_integer_cutoff() -> None:
    # Cutoff 0.9: int(0.9 * 255) = 229, lim = 229 * 5 = 1145.
    # Sum = 229 * 5 = 1145 (strictly greater required) -> 0 wakes.
    vals_at = [229, 229, 229, 229, 229]
    assert wake_run.device_wake_steps(_step_probs_to_u8(vals_at), [True] * 5, 0.9) == []

    # Sum = 230 + 230 + 230 + 230 + 226 = 1146 > 1145 -> 1 wake, even though float mean is 1146/1275 = 0.8988 < 0.9.
    vals_over = [230, 230, 230, 230, 226]
    assert sum(vals_over) == 1146
    assert sum(vals_over) / (5 * 255) < 0.9
    assert wake_run.device_wake_steps(_step_probs_to_u8(vals_over), [True] * 5, 0.9) == [4]


def test_vad_model_report_shows_both_counts_and_without_it_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    vad_json = _write_model_json(tmp_path / "vad", "vad", 0.5)
    speech_dir = tmp_path / "speech"
    # 20 frames at 0.95 (enough for wake-word-alone to fire).
    _write_pcm16_wav(speech_dir / "wake_no_voice.wav", _frames_to_pcm16([0.95] * 20))

    # Without --vad-model: warns in one line that numbers are higher than on a device.
    rc_no_vad = wake_run.main(
        ["--set", f"speech={speech_dir}", "--models-dir", str(models_dir), "--level-dbfs", "-1"],
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _FakeMicroWakeWord(spec, scale=2.0),
    )
    assert rc_no_vad == 0
    md_no_vad = capsys.readouterr().out
    assert "higher than on a device" in md_no_vad.lower()

    # With --vad-model where VAD always hears silence (scale=0.1) and dump enabled:
    dump_file = tmp_path / "wakes.jsonl"
    out_json = tmp_path / "report.json"

    def model_with_quiet_vad(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        if spec.name == "vad":
            return _FakeMicroWakeWord(spec, scale=0.1)
        return _FakeMicroWakeWord(spec, scale=2.0)

    rc_vad = wake_run.main(
        [
            "--set", f"speech={speech_dir}",
            "--models-dir", str(models_dir),
            "--vad-model", str(vad_json),
            "--dump-wakes", str(dump_file),
            "--output-json", str(out_json),
            "--level-dbfs", "-1",
        ],
        feat_factory=_FakeFeatures,
        model_factory=model_with_quiet_vad,
    )
    assert rc_vad == 0
    md_vad = capsys.readouterr().out
    assert "wake word alone" in md_vad.lower()
    assert "as the device counts" in md_vad.lower()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    mr = data["sets"][0]["models"]["on_my_say_so"]
    assert mr["device"]["wakes"] == 1
    assert mr["device_rule"]["wakes"] == 0
    assert mr["device_cutoffs"][0]["cutoff"] == 0.5
    assert mr["device_cutoffs"][0]["wakes"] == 0

    rows = [json.loads(line) for line in dump_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["device_counted"] is False


def test_device_column_rate_worker_pool_and_control_not_at_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    vad_json = _write_model_json(tmp_path / "vad", "vad", 0.5)
    speech_dir = tmp_path / "speech"
    # 360 frames = 3.6 s = 0.001 h; put 1 burst at 0.7 (above 0.5, below 0.9).
    probs = [0.0] * 100 + [0.7] * 10 + [0.0] * 250
    _write_pcm16_wav(speech_dir / "mid.wav", _frames_to_pcm16(probs))

    # Peak = 0.7; use scale=1.0 via pcm16 normalized to -1 dBFS? Wait: set raw amplitude directly by using model scale.
    def mid_factory(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        if spec.name == "vad":
            return _FakeMicroWakeWord(spec, scale=1.0)
        return _FakeMicroWakeWord(spec, scale=0.72)

    res = wake_run.evaluate_sets(
        [("speech", speech_dir)],
        wake_run.load_model_specs(models_dir),
        vad_spec=wake_run.load_vad_spec(vad_json),
        level_dbfs=-1.0,
        feat_factory=_FakeFeatures,
        model_factory=mid_factory,
        progress_stream=None,
    )
    mr = res.sets[0].models["on_my_say_so"]
    # Device cutoff is 0.9: score ~0.72 must NOT count as device wake, while cutoff 0.5 MUST count 1.
    assert mr.device.wakes == 0
    assert mr.device_rule is not None and mr.device_rule.wakes == 0
    c05 = next(c for c in mr.cutoffs if c.cutoff == 0.5)
    assert c05.wakes == 1
    # Exact hourly rate (catches halved rate).
    expected_rate = 1.0 / res.sets[0].hours
    assert c05.wakes_per_hour == pytest.approx(expected_rate, rel=1e-6)
    md = wake_run.format_markdown(res)
    assert f"{expected_rate:.2f}/hr" in md
    device_row = next(line for line in md.splitlines() if "0.9 (device)" in line)
    cells = [c.strip() for c in device_row.strip("|").split("|")]
    assert cells[5] == "0"
    assert cells[7] == "0"

    # Control clip scoring 0.72 (above 0.5, below 0.9) must FAIL control (both with and without --vad-model).
    control_wav = tmp_path / "control_mid.wav"
    _write_pcm16_wav(control_wav, _frames_to_pcm16([0.99] * 20))
    for extra in (["--vad-model", str(vad_json)], []):
        rc_mid = wake_run.main(
            [
                "--set", f"speech={speech_dir}",
                "--models-dir", str(models_dir),
                *extra,
                "--control", f"on_my_say_so={control_wav}",
                "--level-dbfs", "-1",
            ],
            feat_factory=_FakeFeatures,
            model_factory=mid_factory,
        )
        assert rc_mid == 1
        assert "did not fire" in capsys.readouterr().err.lower()

    # Control clip scoring 0.95 with quiet VAD must also FAIL control.
    def quiet_vad_factory(spec: wake_run.ModelSpec) -> _FakeMicroWakeWord:
        if spec.name == "vad":
            return _FakeMicroWakeWord(spec, scale=0.1)
        return _FakeMicroWakeWord(spec, scale=1.0)

    rc_no_vad_fire = wake_run.main(
        [
            "--set", f"speech={speech_dir}",
            "--models-dir", str(models_dir),
            "--vad-model", str(vad_json),
            "--control", f"on_my_say_so={control_wav}",
            "--level-dbfs", "-1",
        ],
        feat_factory=_FakeFeatures,
        model_factory=quiet_vad_factory,
    )
    assert rc_no_vad_fire == 1
    assert "did not fire" in capsys.readouterr().err.lower()

    # Worker task must preserve counts, device counts, and picklable args.
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    class _FakeLoaderModel(_FakeMicroWakeWord):
        @classmethod
        def from_config(cls, path: str) -> _FakeMicroWakeWord:
            p = Path(path)
            scale = 1.0 if p.stem == "vad" else 0.72
            return cls(wake_run.ModelSpec(name=p.stem, config_path=p, cutoff=0.9), scale=scale)

    monkeypatch.setattr(wake_run, "_load_pymicro_wakeword", lambda: (_FakeLoaderModel, _FakeFeatures))
    monkeypatch.setattr(wake_run.concurrent.futures, "ProcessPoolExecutor", ThreadPoolExecutor)

    task = ([str(speech_dir / "mid.wav")], wake_run.load_model_specs(models_dir), "speech", -1.0, True, wake_run.load_vad_spec(vad_json))
    pickle.dumps(task)
    worker_out = wake_run._process_batch_task(task)
    assert worker_out.counts[0][1] == 1
    assert worker_out.device_counts is not None and worker_out.device_counts[0][1] == 1

    res_pool = wake_run.evaluate_sets(
        [("speech", speech_dir)],
        wake_run.load_model_specs(models_dir),
        workers=2,
        vad_spec=wake_run.load_vad_spec(vad_json),
        level_dbfs=-1.0,
        progress_stream=None,
    )
    pool_mr = res_pool.sets[0].models["on_my_say_so"]
    assert pool_mr.device.wakes == 0
    assert pool_mr.cutoffs[0].wakes == 1
    assert pool_mr.device_cutoffs is not None and pool_mr.device_cutoffs[0].wakes == 1


def test_dump_wakes_refuses_other_case_and_git_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "MyRepo"
    repo.mkdir()
    # Different letter case (on case-insensitive filesystems, samefile catches it).
    other_case = tmp_path / "myrepo" / "nested" / "wakes.jsonl"
    if other_case.parent.parent.exists():
        with pytest.raises(ValueError, match="outside the repository"):
            wake_run.check_dump_path(other_case, repo_root=repo)

    # Another worktree of the same repository (has a .git file in its root).
    worktree = tmp_path / "other-worktree"
    (worktree / "sub").mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: /some/repo/.git/worktrees/other\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        wake_run.check_dump_path(worktree / "sub" / "wakes.jsonl", repo_root=repo)

    # Another git clone (has a .git folder in its root).
    other_clone = tmp_path / "other-clone"
    (other_clone / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        wake_run.check_dump_path(other_clone / "wakes.jsonl", repo_root=repo)


def test_report_counts_peak_limited_files(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _write_model_json(models_dir, "on_my_say_so", 0.9)
    speech_dir = tmp_path / "speech"
    # One high-crest impulse (hits peak limit at -6 dBFS) and one quiet sine (peak -3 dBFS, not limited).
    impulse = np.zeros(SAMPLE_RATE, dtype=np.float32)
    impulse[100] = 0.5
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sine = (0.01 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_pcm16_wav(speech_dir / "impulse.wav", np.rint(impulse * 32767.0).astype("<i2").tobytes())
    _write_pcm16_wav(speech_dir / "sine.wav", np.rint(sine * 32767.0).astype("<i2").tobytes())

    res = wake_run.evaluate_sets(
        [("speech", speech_dir)],
        wake_run.load_model_specs(models_dir),
        level_dbfs=-6.0,
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _FakeMicroWakeWord(spec, scale=0.1),
        progress_stream=None,
    )
    assert res.sets[0].peak_limited_files == 1
    md = wake_run.format_markdown(res)
    assert "peak limit" in md.lower()
    assert "1" in md


class _SequenceMicroWakeWord:
    """Fake microWakeWord model that emits an explicit probability per step."""

    def __init__(self, spec: wake_run.ModelSpec, probs: list[float]) -> None:
        self.spec = spec
        self.probability_cutoff = spec.cutoff
        self._probs = probs
        self._idx = 0
        self._features: list[float] = []
        self._probabilities: deque[float] = deque(maxlen=wake_run.WINDOW_LEN)

    def process_streaming(self, feature: float) -> None:
        p = self._probs[self._idx] if self._idx < len(self._probs) else 0.0
        self._idx += 1
        self._probabilities.append(p)


def test_prob_to_u8_caps_high_scores_at_255() -> None:
    # Just under the cap stays exact; scores rounding to 256+ are capped at 255.
    assert wake_run._prob_to_u8(254.0 / 256.0) == 254
    assert wake_run._prob_to_u8(255.0 / 256.0) == 255
    assert wake_run._prob_to_u8(255.6 / 256.0) == 255
    assert wake_run._prob_to_u8(1.0) == 255
    assert wake_run._prob_to_u8(1.5) == 255

    # End-to-end: at cutoff 1.0, five scores of 1.0 stay capped at 255 * 5 = 1275 (not > 1275).
    out = wake_run.score_pcm_segments(
        [("cap.wav", _frames_to_pcm16([0.0] * 5))],
        [_spec("on_my_say_so", 1.0)],
        set_name="s",
        include_device_counts=True,
        feat_factory=_FakeFeatures,
        model_factory=lambda spec: _SequenceMicroWakeWord(spec, [1.0] * 5),
    )
    assert out.device_counts is not None
    assert out.device_counts[0][0] == 0


@pytest.mark.parametrize(("gap", "expected_counted"), [(33, True), (34, False)])
def test_same_wake_matching_boundary_33_vs_34_steps(gap: int, expected_counted: bool) -> None:
    # Wake-word-alone fires at step 4. VAD reaches 3 * 230 = 690 > 635 for the first time at step 4 + gap,
    # so the device rule fires exactly `gap` steps after the wake-word-alone rule.
    n = 4 + gap + 5
    wake_probs = [0.95] * n
    vad_probs = [0.0] * (4 + gap - 2) + [0.9] * 3 + [0.0] * 4
    assert len(vad_probs) == n
    vad_spec = _spec("vad", 0.5)

    def model_factory(spec: wake_run.ModelSpec) -> _SequenceMicroWakeWord:
        return _SequenceMicroWakeWord(spec, vad_probs if spec.name == "vad" else wake_probs)

    out_alone_first = wake_run.score_pcm_segments(
        [("gap.wav", _frames_to_pcm16([0.0] * n))],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        vad_spec=vad_spec,
        feat_factory=_FakeFeatures,
        model_factory=model_factory,
        dump_device_wakes=True,
    )
    assert len(out_alone_first.dumped) == 1
    assert out_alone_first.dumped[0].device_counted is expected_counted

    # Reverse direction: device fires at step 4 (five 230/256 bytes: sum 1150 > 1145, float mean < 0.9);
    # wake-word-alone fires at step 4 + gap when a single 0.95 pushes the 5-step mean above 0.9.
    low_high = 230.0 / 256.0
    wake_rev = [low_high] * (4 + gap) + [0.95] + [0.0] * 4
    vad_rev = [0.9] * len(wake_rev)

    def model_factory_rev(spec: wake_run.ModelSpec) -> _SequenceMicroWakeWord:
        return _SequenceMicroWakeWord(spec, vad_rev if spec.name == "vad" else wake_rev)

    out_device_first = wake_run.score_pcm_segments(
        [("rev.wav", _frames_to_pcm16([0.0] * len(wake_rev)))],
        [_spec("on_my_say_so", 0.9)],
        set_name="s",
        vad_spec=vad_spec,
        feat_factory=_FakeFeatures,
        model_factory=model_factory_rev,
        dump_device_wakes=True,
    )
    assert len(out_device_first.dumped) == 1
    assert out_device_first.dumped[0].device_counted is expected_counted


def test_vad_model_cutoff_and_same_step_alignment() -> None:
    # VAD cutoff 0.5 -> int(0.5 * 255) = 127, vad_sum_lim = 127 * 5 = 635.
    # Wake sum exceeds s_lim (1145) ONLY at step 5 (sum 251 * 5 = 1255).
    wake_probs = [0.0] + [0.98] * 5 + [0.0] * 5
    vad_spec = _spec("vad", 0.5)

    def run_with_vad(vad_probs: list[float]) -> int:
        out = wake_run.score_pcm_segments(
            [("vad.wav", _frames_to_pcm16([0.0] * len(wake_probs)))],
            [_spec("on_my_say_so", 0.9)],
            set_name="s",
            vad_spec=vad_spec,
            feat_factory=_FakeFeatures,
            model_factory=lambda spec: _SequenceMicroWakeWord(spec, vad_probs if spec.name == "vad" else wake_probs),
        )
        assert out.device_counts is not None
        return out.device_counts[0][0]

    # Sum equal to 127 * 5 = 635 at step 5 -> NOT strictly above cutoff -> 0.
    assert run_with_vad([0.0] + [127.0 / 256.0] * 5 + [0.0] * 5) == 0
    # Sum 127 * 4 + 128 = 636 at step 5 (strictly above 635, below float 0.5) -> 1.
    assert run_with_vad([0.0] + [127.0 / 256.0] * 4 + [128.0 / 256.0] + [0.0] * 5) == 1
    # VAD active ONLY at step 4 (one step early) -> 0.
    assert run_with_vad([128.0 / 256.0] * 5 + [0.0] * 6) == 0
    # VAD active ONLY at step 5 (same step) -> 1.
    assert run_with_vad([0.0] + [128.0 / 256.0] * 5 + [0.0] * 5) == 1
    # VAD active ONLY at step 6 (one step late) -> 0.
    assert run_with_vad([0.0, 0.0] + [128.0 / 256.0] * 5 + [0.0] * 4) == 0
