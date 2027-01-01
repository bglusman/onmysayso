"""Offline false-wake evaluation using microWakeWord models on WAV folders.

No audio is played or recorded; only WAV files go in and only counts come out
(unless ``--dump-wakes`` is explicitly pointed at a file outside the repository).

Example:
    python -m evals.wake.run --set speech=/path/speech --set music=/path/music --set noise=/path/noise
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import signal
import sys
import wave
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evals.audio.mix import HEADROOM, read_wav_16k, rms
from onmysayso_voice.transport.types import SAMPLE_RATE

DEFAULT_MODELS_DIR = Path("deploy/voice-pe-firmware/models")
FIXED_CUTOFFS: tuple[float, ...] = (0.5, 0.7, 0.9, 0.95, 0.98)
COOLDOWN_S = 2.0
DEVICE_COOLDOWN_STEPS = 100
SHORT_FILE_S = 2.0
WINDOW_LEN = 5
SAME_WAKE_STEPS = 33  # one second of model steps
CHUNK_BYTES = 320  # 160 int16 samples = 10 ms at 16 kHz mono
BYTES_PER_S = SAMPLE_RATE * 2
DEFAULT_LEVEL_DBFS = -26.0
ALPHA = 0.05  # two-sided 95% Poisson confidence interval


class OptionalDependencyError(RuntimeError):
    """Raised when the optional ``pymicro_wakeword`` package is not installed."""


@dataclass(frozen=True)
class ModelSpec:
    """One microWakeWord model configuration."""

    name: str
    config_path: Path
    cutoff: float


@dataclass(frozen=True)
class WakeEvent:
    """One dumped wake event (written only when ``--dump-wakes`` points outside the repo)."""

    set_name: str
    model: str
    file: str
    second: float
    score: float
    cutoff: float
    device_counted: bool | None = None


@dataclass(frozen=True)
class CutoffStats:
    """Wake count, hourly rate, and 95% Poisson confidence interval for one cutoff."""

    cutoff: float
    wakes: int
    wakes_per_hour: float | None
    ci95_low: float | None
    ci95_high: float | None


@dataclass(frozen=True)
class ModelSetReport:
    """Results for one wake word on one audio set."""

    device_cutoff: float
    device: CutoffStats
    cutoffs: list[CutoffStats]
    device_rule: CutoffStats | None = None
    device_cutoffs: list[CutoffStats] | None = None


@dataclass(frozen=True)
class SetReport:
    """Aggregate results for one named audio set."""

    name: str
    files: int
    unreadable_files: int
    hours: float
    models: dict[str, ModelSetReport]
    peak_limited_files: int = 0


@dataclass(frozen=True)
class ControlReport:
    """Status of the optional positive control check run before evaluation."""

    status: str  # "none_run" or "passed"
    checked: list[dict[str, Any]]


@dataclass(frozen=True)
class WakeEvalResult:
    """Full aggregate report (safe to serialize to JSON/Markdown)."""

    level_dbfs: float
    limit_hours: float | None
    seed: int
    interrupted: bool
    control: ControlReport
    sets: list[SetReport]
    vad_model: str | None = None
    vad_cutoff: float | None = None


@dataclass(frozen=True)
class ChunkOutcome:
    """Result returned by a worker for one file or joined batch of short files."""

    duration_s: float
    files: int
    unreadable_files: int
    counts: list[list[int]]
    max_scores: list[float]
    dumped: list[WakeEvent]
    device_counts: list[list[int]] | None = None
    peak_limited_files: int = 0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _gammainc_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function P(a, x) for a > 0, x >= 0."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        # Series representation for P(a, x).
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-13:
                break
        return min(1.0, max(0.0, total * math.exp(-x + a * math.log(x) - gln)))
    # Lentz continued fraction for Q(a, x) = 1 - P(a, x).
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-13:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return min(1.0, max(0.0, 1.0 - q))


def _solve_gamma_p(a: float, target: float) -> float:
    """Invert P(a, x) = target for x >= 0 via bisection."""
    if target <= 0.0:
        return 0.0
    lo = 0.0
    hi = max(1.0, a + 10.0 * math.sqrt(a + 1.0) + 50.0)
    while _gammainc_p(a, hi) < target:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _gammainc_p(a, mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-11 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def poisson_rate_ci_95(count: int, hours: float) -> tuple[float, float] | None:
    """Exact two-sided 95% Garwood Poisson confidence interval for ``count / hours``.

    For zero wakes in ``hours`` hours, returns ``(0.0, -ln(0.025) / hours)`` (never ``(0, 0)``).
    Returns ``None`` when ``hours <= 0``.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    if hours < 0.0:
        raise ValueError("hours must be non-negative")
    if hours == 0.0:
        return None
    half_alpha = ALPHA / 2.0
    lam_lo = 0.0 if count == 0 else _solve_gamma_p(float(count), half_alpha)
    lam_hi = -math.log(half_alpha) if count == 0 else _solve_gamma_p(float(count + 1), 1.0 - half_alpha)
    return (lam_lo / hours, lam_hi / hours)


def check_dump_path(dump_path: Path, *, repo_root: Path | None = None) -> Path:
    """Ensure ``--dump-wakes`` resolves strictly outside the repository and any git worktree."""
    root = (repo_root or _repo_root()).resolve()
    resolved = dump_path.expanduser().resolve()
    if resolved.is_relative_to(root):
        raise ValueError(f"--dump-wakes path must lie outside the repository ({root})")
    for candidate in (resolved, *resolved.parents):
        try:
            if root.exists() and candidate.exists() and os.path.samefile(candidate, root):
                raise ValueError(f"--dump-wakes path must lie outside the repository ({root})")
        except OSError:
            pass
        if os.path.lexists(candidate / ".git"):
            raise ValueError(f"--dump-wakes path must lie outside any git repository or worktree ({candidate})")
    return resolved


def parse_named_path(raw: str, flag: str) -> tuple[str, Path]:
    """Parse ``NAME=PATH`` into ``(name, Path)``."""
    name, sep, path_s = raw.partition("=")
    name = name.strip()
    path_s = path_s.strip()
    if not sep or not name or not path_s:
        raise ValueError(f"{flag} must be NAME=PATH, got {raw!r}")
    return name, Path(path_s)


def _read_model_cutoff(config_path: Path) -> float:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"model config {config_path} must be a JSON object")
    micro = data.get("micro")
    if not isinstance(micro, dict) or "probability_cutoff" not in micro:
        raise ValueError(f"model config {config_path} is missing micro.probability_cutoff")
    cutoff = float(micro["probability_cutoff"])
    if not (0.0 < cutoff <= 1.0) or not math.isfinite(cutoff):
        raise ValueError(f"model config {config_path} has invalid cutoff {cutoff!r}")
    return cutoff


def load_model_specs(
    models_dir: Path | None,
    extra_models: Sequence[tuple[str, Path]] = (),
) -> list[ModelSpec]:
    """Load model configs from ``models_dir`` and any ``--extra-model NAME=PATH`` entries."""
    specs: list[ModelSpec] = []
    seen: set[str] = set()

    def _add(name: str, path: Path) -> None:
        if name in seen:
            raise ValueError(f"duplicate model name {name!r}")
        resolved = path.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"model config not found: {resolved}")
        specs.append(ModelSpec(name=name, config_path=resolved, cutoff=_read_model_cutoff(resolved)))
        seen.add(name)

    if models_dir is not None:
        root = models_dir.expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"models directory not found: {root}")
        for json_path in sorted(root.glob("*.json")):
            _add(json_path.stem, json_path)

    for name, path in extra_models:
        _add(name, path)

    if not specs:
        raise ValueError("no wake-word models found")
    return specs


def load_vad_spec(config_path: Path) -> ModelSpec:
    """Load a microWakeWord VAD model config JSON."""
    resolved = config_path.expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"VAD model config not found: {resolved}")
    return ModelSpec(name=resolved.stem, config_path=resolved, cutoff=_read_model_cutoff(resolved))


def normalize_to_dbfs(samples: np.ndarray, level_dbfs: float) -> tuple[np.ndarray, bool]:
    """Scale mono float samples to ``level_dbfs`` RMS without clipping.

    Returns ``(leveled_samples, peak_limited)`` where ``peak_limited`` is True
    when the peak limit kept the file quieter than ``level_dbfs``.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr, False
    cur_rms = rms(arr)
    peak = float(np.max(np.abs(arr)))
    if cur_rms <= 0.0 or peak <= 0.0:
        return arr.copy(), False
    target_rms = 10.0 ** (level_dbfs / 20.0)
    scale = target_rms / cur_rms
    peak_limited = False
    if peak * scale > HEADROOM:
        scale = HEADROOM / peak
        peak_limited = True
    return (arr * np.float32(scale)).astype(np.float32), peak_limited


def _float_to_pcm16_clipped_guard(samples: np.ndarray) -> bytes:
    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.rint(arr * np.float32(32767.0)).astype("<i2").tobytes()


def read_and_prepare_pcm16(path: Path, level_dbfs: float) -> tuple[bytes, float, bool]:
    """Read a WAV file as 16 kHz mono, normalize to ``level_dbfs`` without clipping, and return ``(pcm16, duration_s, peak_limited)``."""
    samples = read_wav_16k(path)
    if samples.size == 0:
        return b"", 0.0, False
    leveled, peak_limited = normalize_to_dbfs(samples, level_dbfs)
    pcm = _float_to_pcm16_clipped_guard(leveled)
    return pcm, len(pcm) / BYTES_PER_S, peak_limited


def _probe_wav_duration_s(path: Path) -> float | None:
    """Best-effort WAV header duration in seconds without decoding samples."""
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            if sr > 0:
                return w.getnframes() / sr
    except (wave.Error, EOFError, OSError):
        pass
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except (ImportError, OSError, ValueError, RuntimeError):
        return None


def collect_wav_files(folder: Path, *, label: str) -> list[Path]:
    """Recursively collect ``.wav`` files inside ``folder`` (rejecting symlink escapes)."""
    root = folder.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"set {label!r} folder does not exist or is not a directory: {root}")
    resolved_root = root.resolve()
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".wav":
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_root):
            continue
        if resolved.is_file():
            files.append(resolved)
    return files


def _build_cutoffs_by_model(model_specs: Sequence[ModelSpec]) -> list[tuple[float, ...]]:
    # Index 0 is always the model's device cutoff; indices 1..len(FIXED_CUTOFFS) are the fixed grid.
    return [(spec.cutoff, *FIXED_CUTOFFS) for spec in model_specs]


def _load_pymicro_wakeword() -> tuple[Any, Any]:
    try:
        from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures  # pyright: ignore[reportMissingImports] - optional eval-only dependency
    except ImportError as exc:
        raise OptionalDependencyError(
            "pymicro_wakeword is not installed; install it separately to run evals.wake.run."
        ) from exc
    return MicroWakeWord, MicroWakeWordFeatures


def _default_feat_factory() -> Any:
    _, features_cls = _load_pymicro_wakeword()
    return features_cls()


def _default_model_factory(spec: ModelSpec) -> Any:
    model_cls, _ = _load_pymicro_wakeword()
    k = model_cls.from_config(str(spec.config_path))
    k.probability_cutoff = 2.0  # never fires itself
    return k


def _new_model(model_factory: Callable[[ModelSpec], Any], spec: ModelSpec) -> Any:
    k = model_factory(spec)
    k.probability_cutoff = 2.0  # never fires itself
    return k


def _prob_to_u8(prob: float) -> int:
    """The byte the device compares: the package gives it as a fraction of 256."""
    return min(255, round(max(0.0, prob) * 256.0))


def device_wake_steps(
    sums: Sequence[tuple[int | None, int]],
    vad: Sequence[bool],
    cutoff: float,
) -> list[int]:
    """Return step indices where the Voice PE firmware wake rule fires.

    Uses the firmware's integer cutoff (``int(cutoff * 255)``), 5-step sum
    strictly above ``int(cutoff * 255) * 5``, VAD active at the same step,
    and 100 model steps below the cutoff before the next wake (starting ready):
    the tool waits 3 s, longer than the firmware's pause of about 1 s, so two wakes within 3 s count as one here.
    """
    if len(sums) != len(vad):
        raise ValueError("sums and vad must have the same length")
    p_lim = int(cutoff * 255)
    s_lim = p_lim * WINDOW_LEN
    ign = 0
    fired: list[int] = []
    for i, (s, p) in enumerate(sums):
        if p < p_lim:
            ign = min(ign + 1, 0)
        if ign < 0:
            continue
        if s is not None and s > s_lim and vad[i]:
            fired.append(i)
            ign = -DEVICE_COOLDOWN_STEPS
    return fired


def score_pcm_segments(
    segments: Sequence[tuple[str, bytes]],
    model_specs: Sequence[ModelSpec],
    *,
    set_name: str,
    vad_spec: ModelSpec | None = None,
    include_device_counts: bool = False,
    feat_factory: Callable[[], Any] = _default_feat_factory,
    model_factory: Callable[[ModelSpec], Any] = _default_model_factory,
    dump_device_wakes: bool = False,
) -> ChunkOutcome:
    """Run one feature pass over joined PCM segments with fresh model state per file boundary."""
    cutoffs_by_model = _build_cutoffs_by_model(model_specs)
    n_models = len(model_specs)
    counts = [[0] * len(cs) for cs in cutoffs_by_model]
    track_device = vad_spec is not None or include_device_counts
    device_counts = [[0] * len(cs) for cs in cutoffs_by_model] if track_device else None
    max_scores = [0.0] * n_models
    dumped: list[WakeEvent] = []

    non_empty = [(label, pcm) for label, pcm in segments if pcm]
    if not non_empty:
        return ChunkOutcome(
            duration_s=0.0,
            files=0,
            unreadable_files=0,
            counts=counts,
            max_scores=max_scores,
            dumped=dumped,
            device_counts=device_counts,
        )

    joined = b"".join(pcm for _, pcm in non_empty)
    boundaries: list[int] = []
    acc = 0
    for _, pcm in non_empty:
        acc += len(pcm)
        boundaries.append(acc)

    vad_sum_lim = int(vad_spec.cutoff * 255) * WINDOW_LEN if vad_spec is not None else 0
    feat = feat_factory()
    models = [_new_model(model_factory, spec) for spec in model_specs]
    vad_model = _new_model(model_factory, vad_spec) if vad_spec is not None else None
    last_wake_s: list[list[float | None]] = [[None] * len(cs) for cs in cutoffs_by_model]
    wake_q_hist: list[deque[int]] = [deque(maxlen=WINDOW_LEN) for _ in model_specs]
    wake_sums: list[list[tuple[int | None, int]]] = [[] for _ in model_specs]
    wake_vad_flags: list[list[bool]] = [[] for _ in model_specs]
    vad_q_hist: deque[int] = deque(maxlen=WINDOW_LEN)
    vad_active = vad_spec is None
    pending_dumped: list[tuple[int, int, WakeEvent]] = []
    seg_idx = 0
    seg_start_byte = 0

    def _flush_segment() -> None:
        dev_fired_by_model: list[set[int]] = [set() for _ in model_specs]
        if device_counts is not None:
            for m_idx in range(n_models):
                for c_idx, cutoff in enumerate(cutoffs_by_model[m_idx]):
                    fired = device_wake_steps(wake_sums[m_idx], wake_vad_flags[m_idx], cutoff)
                    device_counts[m_idx][c_idx] += len(fired)
                    if c_idx == 0 and dump_device_wakes and vad_spec is not None:
                        dev_fired_by_model[m_idx] = set(fired)
        if dump_device_wakes:
            for m_idx, step_idx, ev in pending_dumped:
                counted: bool | None = (
                    # The two rules may see the same wake a step or two apart.
                    any(abs(step_idx - f) <= SAME_WAKE_STEPS for f in dev_fired_by_model[m_idx]) if vad_spec is not None else None
                )
                dumped.append(
                    WakeEvent(
                        set_name=ev.set_name,
                        model=ev.model,
                        file=ev.file,
                        second=ev.second,
                        score=ev.score,
                        cutoff=ev.cutoff,
                        device_counted=counted,
                    )
                )

    for i in range(0, len(joined) - (CHUNK_BYTES - 1), CHUNK_BYTES):
        byte_end = i + CHUNK_BYTES
        # Fresh model state and cooldown per file boundary so no wake crosses a join.
        while seg_idx < len(boundaries) - 1 and byte_end > boundaries[seg_idx]:
            _flush_segment()
            seg_start_byte = boundaries[seg_idx]
            seg_idx += 1
            models = [_new_model(model_factory, spec) for spec in model_specs]
            vad_model = _new_model(model_factory, vad_spec) if vad_spec is not None else None
            last_wake_s = [[None] * len(cs) for cs in cutoffs_by_model]
            wake_q_hist = [deque(maxlen=WINDOW_LEN) for _ in model_specs]
            wake_sums = [[] for _ in model_specs]
            wake_vad_flags = [[] for _ in model_specs]
            vad_q_hist = deque(maxlen=WINDOW_LEN)
            vad_active = vad_spec is None
            pending_dumped = []
        t_s = (byte_end - seg_start_byte) / BYTES_PER_S
        for f in feat.process_streaming(joined[i:byte_end]):
            if vad_model is not None:
                vad_model.process_streaming(f)
                if not vad_model._features and vad_model._probabilities:
                    vad_q_hist.append(_prob_to_u8(float(vad_model._probabilities[-1])))
                    vad_active = len(vad_q_hist) == WINDOW_LEN and sum(vad_q_hist) > vad_sum_lim
            for m_idx, k in enumerate(models):
                k.process_streaming(f)
                if not k._features and k._probabilities:  # a step of the model was made just now
                    mean = float(np.mean(k._probabilities)) if len(k._probabilities) == WINDOW_LEN else 0.0
                    if mean > max_scores[m_idx]:
                        max_scores[m_idx] = mean
                    step_idx = len(wake_sums[m_idx])
                    if track_device:
                        pq = _prob_to_u8(float(k._probabilities[-1]))
                        wake_q_hist[m_idx].append(pq)
                        q_sum = sum(wake_q_hist[m_idx]) if len(wake_q_hist[m_idx]) == WINDOW_LEN else None
                        wake_sums[m_idx].append((q_sum, pq))
                        wake_vad_flags[m_idx].append(vad_active)
                    for c_idx, cutoff in enumerate(cutoffs_by_model[m_idx]):
                        if mean > cutoff:
                            prev = last_wake_s[m_idx][c_idx]
                            if prev is None or (t_s - prev) >= COOLDOWN_S:
                                last_wake_s[m_idx][c_idx] = t_s
                                counts[m_idx][c_idx] += 1
                                if dump_device_wakes and c_idx == 0:
                                    pending_dumped.append(
                                        (
                                            m_idx,
                                            step_idx,
                                            WakeEvent(
                                                set_name=set_name,
                                                model=model_specs[m_idx].name,
                                                file=non_empty[seg_idx][0],
                                                second=round(t_s, 3),
                                                score=round(mean, 4),
                                                cutoff=cutoff,
                                            ),
                                        )
                                    )

    _flush_segment()
    return ChunkOutcome(
        duration_s=len(joined) / BYTES_PER_S,
        files=len(non_empty),
        unreadable_files=0,
        counts=counts,
        max_scores=max_scores,
        dumped=dumped,
        device_counts=device_counts,
    )


def _process_batch_task(
    task: tuple[list[str], list[ModelSpec], str, float, bool, ModelSpec | None],
) -> ChunkOutcome:
    """Top-level worker function for ``ProcessPoolExecutor``."""
    paths, model_specs, set_name, level_dbfs, dump_device_wakes, vad_spec = task
    cutoffs_by_model = _build_cutoffs_by_model(model_specs)
    segments: list[tuple[str, bytes]] = []
    unreadable = 0
    peak_limited = 0
    for p_str in paths:
        p = Path(p_str)
        try:
            pcm, _, was_limited = read_and_prepare_pcm16(p, level_dbfs)
        except (ValueError, OSError):
            unreadable += 1
            continue
        if pcm:
            segments.append((p.name, pcm))
            if was_limited:
                peak_limited += 1
        else:
            unreadable += 1
    if not segments:
        return ChunkOutcome(
            duration_s=0.0,
            files=0,
            unreadable_files=unreadable,
            counts=[[0] * len(cs) for cs in cutoffs_by_model],
            max_scores=[0.0] * len(model_specs),
            dumped=[],
            device_counts=[[0] * len(cs) for cs in cutoffs_by_model] if vad_spec is not None else None,
            peak_limited_files=0,
        )
    outcome = score_pcm_segments(
        segments,
        model_specs,
        set_name=set_name,
        vad_spec=vad_spec,
        include_device_counts=(vad_spec is not None),
        dump_device_wakes=dump_device_wakes,
    )
    return ChunkOutcome(
        duration_s=outcome.duration_s,
        files=outcome.files,
        unreadable_files=outcome.unreadable_files + unreadable,
        counts=outcome.counts,
        max_scores=outcome.max_scores,
        dumped=outcome.dumped,
        device_counts=outcome.device_counts,
        peak_limited_files=peak_limited,
    )


def _plan_batches(
    files: Sequence[Path],
    *,
    limit_hours: float | None,
    seed: int,
) -> tuple[list[list[Path]], int]:
    """Shuffle files deterministically, apply ``limit_hours``, and join files shorter than 2 s."""
    ordered = list(files)
    random.Random(seed).shuffle(ordered)
    limit_s = limit_hours * 3600.0 if limit_hours is not None else None
    total_s = 0.0
    unreadable = 0
    batches: list[list[Path]] = []
    short_group: list[Path] = []
    short_dur = 0.0

    for path in ordered:
        if limit_s is not None and total_s >= limit_s:
            break
        dur = _probe_wav_duration_s(path)
        if dur is None or dur <= 0.0:
            unreadable += 1
            continue
        if dur < SHORT_FILE_S:
            short_group.append(path)
            short_dur += dur
            total_s += dur
            if short_dur >= SHORT_FILE_S:
                batches.append(short_group)
                short_group = []
                short_dur = 0.0
        else:
            batches.append([path])
            total_s += dur

    if short_group:
        batches.append(short_group)
    return batches, unreadable


def _make_cutoff_stats(cutoff: float, wakes: int, hours: float) -> CutoffStats:
    ci = poisson_rate_ci_95(wakes, hours)
    if ci is None:
        return CutoffStats(cutoff=cutoff, wakes=wakes, wakes_per_hour=None, ci95_low=None, ci95_high=None)
    return CutoffStats(cutoff=cutoff, wakes=wakes, wakes_per_hour=wakes / hours, ci95_low=ci[0], ci95_high=ci[1])


def run_controls(
    controls: Sequence[tuple[str, Path]],
    model_specs: Sequence[ModelSpec],
    *,
    level_dbfs: float,
    vad_spec: ModelSpec | None = None,
    feat_factory: Callable[[], Any] = _default_feat_factory,
    model_factory: Callable[[ModelSpec], Any] = _default_model_factory,
) -> ControlReport:
    """Verify every supplied control clip fires by the device's rule at its device cutoff."""
    if not controls:
        return ControlReport(status="none_run", checked=[])
    by_name = {s.name: s for s in model_specs}
    checked: list[dict[str, Any]] = []
    for name, wav_path in controls:
        if name not in by_name:
            raise ValueError(f"--control references unknown model {name!r}; known: {', '.join(by_name)}")
        spec = by_name[name]
        path = wav_path.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"control clip not found for {name!r}: {path}")
        pcm, dur_s, _ = read_and_prepare_pcm16(path, level_dbfs)
        if not pcm:
            raise RuntimeError(f"Control clip for {name!r} is empty or silent; stopping.")
        outcome = score_pcm_segments(
            [(path.name, pcm)],
            [spec],
            set_name="control",
            vad_spec=vad_spec,
            include_device_counts=True,
            feat_factory=feat_factory,
            model_factory=model_factory,
            dump_device_wakes=False,
        )
        assert outcome.device_counts is not None
        wakes = outcome.device_counts[0][0]
        peak = outcome.max_scores[0]
        if wakes < 1:
            raise RuntimeError(
                f"Control clip for {name!r} did not fire by the device rule at cutoff {spec.cutoff:g} (peak mean score {peak:.3f}). Stopping."
            )
        checked.append({"model": name, "cutoff": spec.cutoff, "wakes": wakes, "peak_score": round(peak, 4), "duration_s": round(dur_s, 3)})
    return ControlReport(status="passed", checked=checked)


def evaluate_sets(
    sets: Sequence[tuple[str, Path]],
    model_specs: Sequence[ModelSpec],
    *,
    workers: int = 1,
    level_dbfs: float = DEFAULT_LEVEL_DBFS,
    limit_hours: float | None = None,
    seed: int = 0,
    controls: Sequence[tuple[str, Path]] = (),
    vad_spec: ModelSpec | None = None,
    dump_wakes_path: Path | None = None,
    feat_factory: Callable[[], Any] | None = None,
    model_factory: Callable[[ModelSpec], Any] | None = None,
    progress_stream: Any = sys.stderr,
) -> WakeEvalResult:
    """Run optional controls and evaluate false wakes across all named WAV sets."""
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    if limit_hours is not None and (not math.isfinite(limit_hours) or limit_hours <= 0.0):
        raise ValueError("--limit-hours must be a positive finite number")
    if not sets:
        raise ValueError("at least one --set NAME=DIR is required")
    if not model_specs:
        raise ValueError("at least one wake-word model is required")

    validated_dump = check_dump_path(dump_wakes_path) if dump_wakes_path is not None else None
    use_feat = feat_factory or _default_feat_factory
    use_model = model_factory or _default_model_factory

    if feat_factory is None and model_factory is None:
        _load_pymicro_wakeword()

    control_report = run_controls(
        controls,
        model_specs,
        level_dbfs=level_dbfs,
        vad_spec=vad_spec,
        feat_factory=use_feat,
        model_factory=use_model,
    )

    cutoffs_by_model = _build_cutoffs_by_model(model_specs)
    set_reports: list[SetReport] = []
    dumped_events: list[WakeEvent] = []
    interrupted = False
    stop_requested = False
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    use_pool = workers > 1 and feat_factory is None and model_factory is None
    if prev_sigint is not None:
        try:
            signal.signal(signal.SIGINT, _on_sigint)
        except ValueError:
            pass  # not in main thread

    try:
        for set_name, folder in sets:
            if stop_requested:
                interrupted = True
                break
            files = collect_wav_files(folder, label=set_name)
            batches, pre_unreadable = _plan_batches(files, limit_hours=limit_hours, seed=seed)
            total_files = 0
            total_unreadable = pre_unreadable
            total_peak_limited = 0
            total_duration_s = 0.0
            counts = [[0] * len(cs) for cs in cutoffs_by_model]
            device_counts = [[0] * len(cs) for cs in cutoffs_by_model] if vad_spec is not None else None

            def _accumulate(
                outcome: ChunkOutcome,
                target_counts: list[list[int]] = counts,
                target_device_counts: list[list[int]] | None = device_counts,
            ) -> None:
                nonlocal total_files, total_unreadable, total_peak_limited, total_duration_s
                total_files += outcome.files
                total_unreadable += outcome.unreadable_files
                total_peak_limited += outcome.peak_limited_files
                total_duration_s += outcome.duration_s
                for m_idx in range(len(model_specs)):
                    for c_idx in range(len(cutoffs_by_model[m_idx])):
                        target_counts[m_idx][c_idx] += outcome.counts[m_idx][c_idx]
                        if target_device_counts is not None and outcome.device_counts is not None:
                            target_device_counts[m_idx][c_idx] += outcome.device_counts[m_idx][c_idx]
                if validated_dump is not None and outcome.dumped:
                    dumped_events.extend(outcome.dumped)

            total_batches = len(batches)
            if use_pool and batches:
                tasks = [
                    ([str(p) for p in batch], list(model_specs), set_name, level_dbfs, validated_dump is not None, vad_spec)
                    for batch in batches
                ]
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                    pending = [pool.submit(_process_batch_task, task) for task in tasks]
                    done_count = 0
                    try:
                        for fut in concurrent.futures.as_completed(pending):
                            if stop_requested:
                                interrupted = True
                                for p_fut in pending:
                                    p_fut.cancel()
                                break
                            _accumulate(fut.result())
                            done_count += 1
                            if progress_stream is not None:
                                print(
                                    f"[{set_name}] {done_count}/{total_batches} batches, "
                                    f"{total_duration_s / 3600.0:.3f} h heard",
                                    file=progress_stream,
                                    flush=True,
                                )
                    except KeyboardInterrupt:
                        interrupted = True
                        for p_fut in pending:
                            p_fut.cancel()
            else:
                for done_count, batch in enumerate(batches, start=1):
                    if stop_requested:
                        interrupted = True
                        break
                    segments: list[tuple[str, bytes]] = []
                    bad = 0
                    limited = 0
                    for p in batch:
                        try:
                            pcm, _, was_limited = read_and_prepare_pcm16(p, level_dbfs)
                        except (ValueError, OSError):
                            bad += 1
                            continue
                        if pcm:
                            segments.append((p.name, pcm))
                            if was_limited:
                                limited += 1
                        else:
                            bad += 1
                    total_unreadable += bad
                    total_peak_limited += limited
                    if segments:
                        outcome = score_pcm_segments(
                            segments,
                            model_specs,
                            set_name=set_name,
                            vad_spec=vad_spec,
                            include_device_counts=(vad_spec is not None),
                            feat_factory=use_feat,
                            model_factory=use_model,
                            dump_device_wakes=validated_dump is not None,
                        )
                        _accumulate(outcome)
                    if progress_stream is not None:
                        print(
                            f"[{set_name}] {done_count}/{total_batches} batches, "
                            f"{total_duration_s / 3600.0:.3f} h heard",
                            file=progress_stream,
                            flush=True,
                        )

            hours = total_duration_s / 3600.0
            models_report: dict[str, ModelSetReport] = {}
            for m_idx, spec in enumerate(model_specs):
                device_stats = _make_cutoff_stats(spec.cutoff, counts[m_idx][0], hours)
                grid_stats = [
                    _make_cutoff_stats(cutoff, counts[m_idx][1 + g_idx], hours)
                    for g_idx, cutoff in enumerate(FIXED_CUTOFFS)
                ]
                dev_rule_stats: CutoffStats | None = None
                dev_grid_stats: list[CutoffStats] | None = None
                if device_counts is not None:
                    dev_rule_stats = _make_cutoff_stats(spec.cutoff, device_counts[m_idx][0], hours)
                    dev_grid_stats = [
                        _make_cutoff_stats(cutoff, device_counts[m_idx][1 + g_idx], hours)
                        for g_idx, cutoff in enumerate(FIXED_CUTOFFS)
                    ]
                models_report[spec.name] = ModelSetReport(
                    device_cutoff=spec.cutoff,
                    device=device_stats,
                    cutoffs=grid_stats,
                    device_rule=dev_rule_stats,
                    device_cutoffs=dev_grid_stats,
                )
            set_reports.append(
                SetReport(
                    name=set_name,
                    files=total_files,
                    unreadable_files=total_unreadable,
                    hours=hours,
                    models=models_report,
                    peak_limited_files=total_peak_limited,
                )
            )
    finally:
        try:
            signal.signal(signal.SIGINT, prev_sigint)
        except ValueError:
            pass

    if validated_dump is not None:
        validated_dump.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(ev)) for ev in dumped_events]
        validated_dump.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

    return WakeEvalResult(
        level_dbfs=level_dbfs,
        limit_hours=limit_hours,
        seed=seed,
        interrupted=interrupted,
        control=control_report,
        sets=set_reports,
        vad_model=vad_spec.name if vad_spec is not None else None,
        vad_cutoff=vad_spec.cutoff if vad_spec is not None else None,
    )


def _fmt_rate_ci(st: CutoffStats) -> str:
    if st.wakes_per_hour is None or st.ci95_low is None or st.ci95_high is None:
        return "-"
    if st.wakes == 0:
        return f"<= {st.ci95_high:.2f}/hr (95% upper bound)"
    return f"{st.wakes_per_hour:.2f}/hr [{st.ci95_low:.2f}, {st.ci95_high:.2f}]"


def format_markdown(result: WakeEvalResult) -> str:
    """Format an aggregate Markdown report (no file names)."""
    lines: list[str] = []
    if result.control.status == "none_run":
        lines.append("Control: none run.")
    else:
        names = ", ".join(c["model"] for c in result.control.checked)
        lines.append(f"Control: passed ({names}).")
    if result.vad_model is None:
        lines.append("VAD model: none given; counts are for the wake word alone and are higher than on a device.")
    else:
        lines.append(f"VAD model: {result.vad_model} (cutoff {result.vad_cutoff:g}).")
    total_pl = sum(s.peak_limited_files for s in result.sets)
    per_set = ", ".join(f"{s.name}={s.peak_limited_files}" for s in result.sets)
    lines.append(f"Peak limit at {result.level_dbfs:g} dBFS: {total_pl} file(s) stayed quieter ({per_set}).")
    if result.interrupted:
        lines.append("Status: interrupted (partial results).")
    lines.append("")
    if result.vad_model is None:
        lines.append("| Set | Hours | Unreadable | Model | Cutoff | The wake word alone | Rate (95% Poisson CI) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    else:
        lines.append(
            "| Set | Hours | Unreadable | Model | Cutoff | The wake word alone | Rate (alone, 95% CI) "
            "| As the device counts | Rate (device, 95% CI) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in result.sets:
        for model_name, mr in s.models.items():
            if result.vad_model is None or mr.device_rule is None or mr.device_cutoffs is None:
                lines.append(
                    f"| {s.name} | {s.hours:.3f} | {s.unreadable_files} | {model_name} "
                    f"| {mr.device_cutoff:g} (device) | {mr.device.wakes} | {_fmt_rate_ci(mr.device)} |"
                )
                for st in mr.cutoffs:
                    lines.append(
                        f"| {s.name} | {s.hours:.3f} | {s.unreadable_files} | {model_name} "
                        f"| {st.cutoff:g} | {st.wakes} | {_fmt_rate_ci(st)} |"
                    )
            else:
                lines.append(
                    f"| {s.name} | {s.hours:.3f} | {s.unreadable_files} | {model_name} "
                    f"| {mr.device_cutoff:g} (device) | {mr.device.wakes} | {_fmt_rate_ci(mr.device)} "
                    f"| {mr.device_rule.wakes} | {_fmt_rate_ci(mr.device_rule)} |"
                )
                for st, dev_st in zip(mr.cutoffs, mr.device_cutoffs, strict=True):
                    lines.append(
                        f"| {s.name} | {s.hours:.3f} | {s.unreadable_files} | {model_name} "
                        f"| {st.cutoff:g} | {st.wakes} | {_fmt_rate_ci(st)} "
                        f"| {dev_st.wakes} | {_fmt_rate_ci(dev_st)} |"
                    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m evals.wake.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--set", dest="sets", action="append", required=True, metavar="NAME=DIR", help="named folder searched recursively for .wav files")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help=f"folder of microWakeWord JSON configs (default: {DEFAULT_MODELS_DIR})")
    ap.add_argument("--extra-model", action="append", default=[], metavar="NAME=PATH.json", help="additional wake-word model JSON config")
    ap.add_argument("--vad-model", type=Path, default=None, metavar="PATH.json", help="microWakeWord VAD model JSON config for the Voice PE device rule")
    ap.add_argument("--control", action="append", default=[], metavar="NAME=FILE", help="control WAV that must fire for the named wake word")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)), help="worker processes (default: up to 4)")
    ap.add_argument("--level-dbfs", type=float, default=DEFAULT_LEVEL_DBFS, help=f"target RMS level in dBFS without clipping (default: {DEFAULT_LEVEL_DBFS:g})")
    ap.add_argument("--limit-hours", type=float, default=None, help="stop after selecting this many hours per set")
    ap.add_argument("--seed", type=int, default=0, help="random seed for deterministic file order (default: 0)")
    ap.add_argument("--dump-wakes", type=Path, default=None, help="optional JSONL output of wake file/second/score (must lie outside repo)")
    ap.add_argument("--output-json", type=Path, default=None, help="path to write aggregate JSON report")
    ap.add_argument("--output-md", type=Path, default=None, help="path to write aggregate Markdown report")
    return ap


def main(
    argv: list[str] | None = None,
    *,
    feat_factory: Callable[[], Any] | None = None,
    model_factory: Callable[[ModelSpec], Any] | None = None,
) -> int:
    args = _build_parser().parse_args(argv)
    try:
        sets = [parse_named_path(raw, "--set") for raw in args.sets]
        extra_models = [parse_named_path(raw, "--extra-model") for raw in args.extra_model]
        controls = [parse_named_path(raw, "--control") for raw in args.control]
        if args.dump_wakes is not None:
            check_dump_path(args.dump_wakes)
        model_specs = load_model_specs(args.models_dir, extra_models)
        vad_spec = load_vad_spec(args.vad_model) if args.vad_model is not None else None
        result = evaluate_sets(
            sets,
            model_specs,
            workers=args.workers,
            level_dbfs=args.level_dbfs,
            limit_hours=args.limit_hours,
            seed=args.seed,
            controls=controls,
            vad_spec=vad_spec,
            dump_wakes_path=args.dump_wakes,
            feat_factory=feat_factory,
            model_factory=model_factory,
        )
    except OptionalDependencyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    md = format_markdown(result)
    print(md)
    if args.output_md is not None:
        try:
            args.output_md.expanduser().write_text(md + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.output_json is not None:
        try:
            args.output_json.expanduser().write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 130 if result.interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
