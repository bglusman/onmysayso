"""Offline background-noise evaluation harness using local-satellite's real wake, VAD, and turn-end paths.

No audio is ever played or recorded; everything runs on WAV files given by flags.
Outputs aggregates only: no file names and no transcripts of room recordings appear in either output.

Example:
    uv run python -m evals.audio.harness \\
        --clean-dir /path/to/clean --noise-dir /path/to/noise \\
        --room-dir /path/to/room --output-json /tmp/noise-report.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from evals.audio.generate import MANIFEST_NAME, parse_host_port
from evals.audio.mix import (
    HEADROOM,
    ClipMode,
    ClippingError,
    active_end_ms,
    float_to_pcm16,
    mix_at_snr,
    read_wav_16k,
    rms,
    slice_noise,
    speech_active_mask,
)
from local_satellite.config import Config, DEFAULT_MODELS, parse_config
from local_satellite.mic_gate import MicGate, WakeSpotter
from local_satellite.session import SileroFrames, build_spotter, silero_model
from onmysayso_client.settings import ConfigError
from onmysayso_client.wyoming_client import WyomingError, WyomingTranscriber
from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, SLOW_CALL_TIMEOUT_S, Segmenter, VoiceActivity
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector
from onmysayso_voice.turn_config import TurnDetectorError, TurnDetectorSettings, build_segmenter_factory
from onmysayso_voice.turn_detector import TurnSignal
from onmysayso_voice.voxturn import VOXTURN_LICENSE

DEFAULT_SNRS: tuple[float | None, ...] = (None, 20.0, 10.0, 5.0, 0.0)
DEFAULT_PHRASES: tuple[str, ...] = ("librarian", "hey librarian")
LEAD_PAD_MS = 300
TAIL_PAD_MS = 2000
DEFAULT_TAIL_S = 10.0
EARLY_TOL_MS = 150.0
LATE_TOL_MS = 300.0
TV_SPEECH_OVER_MUSIC_DB = 6.0
USUAL_WAIT_MS = 600.0  # what people wait for after their last word when nothing else is audible
SMART_TURN_LICENSE = "BSD-2-Clause"
SMART_TURN_DEFAULT_STOP_SECS = 0.2
SMART_TURN_DEFAULT_MIN_VOLUME = 0.0
SMART_TURN_DEFAULT_REQUERY_MS = 250
SMART_TURN_MAX_SILENCE_S = 3.0
SMART_TURN_SWEEP_STOP_SECS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
SMART_TURN_SWEEP_MIN_VOLUMES: tuple[float, ...] = (0.0, 0.01, 0.03)
_WORD_RE = re.compile(r"[a-z0-9']+")

TurnCut = Literal["early", "on_time", "late", "never"]
NoiseMixMode = Literal["single", "tv"]


class DetectorFailedError(RuntimeError):
    """The chosen turn detector stopped answering part-way through."""


class ModelMissingError(RuntimeError):
    """Raised when a required local wake, VAD, or turn-detector model is absent."""


@dataclass(frozen=True)
class CleanUtterance:
    """One clean wake+command utterance loaded from ``--clean-dir`` (id is pseudonymous)."""

    id: str
    samples: np.ndarray
    expected_text: str
    expected_command: str | None = None


@dataclass(frozen=True)
class Models:
    """Model-boundary factories matching ``local_satellite.session.Session``."""

    spotter_factory: Callable[[], WakeSpotter]
    vad_factory: Callable[[], VoiceActivity]
    segmenter_factory: Callable[[VoiceActivity], Segmenter]


@dataclass(frozen=True)
class FalseWakeStats:
    """Aggregate false-wake statistics over noise-only or real room recordings."""

    files: int
    duration_s: float
    wakes: int
    wakes_per_hour: float | None


@dataclass(frozen=True)
class ConditionReport:
    """Aggregate results for one SNR / level-drop condition (no file names, no transcripts)."""

    condition: str
    snr_db: float | None
    level_drop_db: float
    clips: int
    wake_detected: int
    wake_rate: float
    no_wake: int
    early_cuts: int
    on_time_cuts: int
    late_cuts: int
    never_cuts: int
    scaled_mixes: int
    mean_measured_snr_db: float | None
    words_checked: int | None
    words_matched: int | None
    word_match_rate: float | None
    late_median_delay_s: float | None = None


@dataclass(frozen=True)
class EvalResult:
    """Full aggregate evaluation report (safe to serialize directly to JSON/Markdown)."""

    seed: int
    on_clip: str
    hang_ms: int
    early_tol_ms: float
    late_tol_ms: float
    stt_enabled: bool
    turn_detector: str
    conditions: list[ConditionReport]
    false_wakes_noise: FalseWakeStats
    false_wakes_room: FalseWakeStats | None
    noise_kind: str = "single"
    tail_s: float = DEFAULT_TAIL_S
    min_volume: float | None = None  # with stop_secs: without them two result files cannot be told apart
    stop_secs: float | None = None


class _SmartTurnAnalyzer(Protocol):
    def set_sample_rate(self, sample_rate: int) -> None: ...
    def append_audio(self, buffer: bytes, is_speech: bool) -> Any: ...
    def analyze_end_of_turn(self) -> Any: ...
    def clear(self) -> None: ...


@dataclass(frozen=True)
class SweepRow:
    """Aggregate metrics for one ``(stop_secs, min_volume)`` setting on one split."""

    stop_secs: float
    min_volume: float
    split: Literal["choose", "report"]
    chosen: bool
    clips: int
    wake_detected: int
    wake_rate: float
    early_cuts: int
    on_time_cuts: int
    late_cuts: int
    late_median_delay_s: float | None
    never_cuts: int
    comparable: bool


@dataclass(frozen=True)
class SweepResult:
    """Aggregate output of a held-out ``smart_turn`` parameter sweep."""

    seed: int
    split_seed: int
    tail_s: float
    early_tol_ms: float
    late_tol_ms: float
    noise_kind: str
    snrs: list[float | None]
    choose_clips: int
    report_clips: int
    chosen_stop_secs: float
    chosen_min_volume: float
    common_woken_choose: int
    rows: list[SweepRow]


def _validate_smart_turn_options(stop_secs: float, min_volume: float) -> None:
    if isinstance(stop_secs, bool) or not math.isfinite(stop_secs) or stop_secs < 0.0:
        raise ValueError(f"--stop-secs must be a finite number >= 0, got {stop_secs!r}")
    if isinstance(min_volume, bool) or not math.isfinite(min_volume) or not (0.0 <= min_volume <= 1.0):
        raise ValueError(f"--min-volume must be a finite number in [0, 1], got {min_volume!r}")


class _MinVolumeVad:
    """Apply a normalized float RMS floor to ``Segmenter``'s VAD (leaves ``MicGate`` untouched)."""

    def __init__(self, inner: VoiceActivity, min_volume: float) -> None:
        self._inner = inner
        self._min_volume = min_volume

    def is_speech(self, frame: bytes) -> bool:
        if not self._inner.is_speech(frame):
            return False
        samples = np.frombuffer(frame[: len(frame) // 2 * 2], dtype="<i2").astype(np.float32) / np.float32(32768.0)
        return samples.size > 0 and rms(samples) >= self._min_volume


def load_smart_turn_analyzer(*, stop_secs: float, model_path: Path | None = None) -> tuple[_SmartTurnAnalyzer, Any]:
    """Lazily import Pipecat's CPU-ONNX ``LocalSmartTurnAnalyzerV3`` (BSD-2-Clause; no downloads)."""
    _validate_smart_turn_options(stop_secs, 0.0)
    try:
        from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState  # type: ignore[import-not-found]
        from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams  # type: ignore[import-not-found]
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelMissingError(
            f"smart_turn requires the optional pipecat-ai package ({SMART_TURN_LICENSE}, CPU ONNX, no torch): {exc}"
        ) from exc
    kwargs: dict[str, Any] = {"params": SmartTurnParams(stop_secs=max(SMART_TURN_MAX_SILENCE_S, stop_secs))}
    if model_path is not None:
        resolved = model_path.expanduser()
        if not resolved.is_file():
            raise ModelMissingError(f"smart_turn model file not found at {resolved}")
        kwargs["smart_turn_model_path"] = str(resolved)
    try:
        analyzer = LocalSmartTurnAnalyzerV3(**kwargs)
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ModelMissingError(f"smart_turn analyzer failed to load: {exc}") from exc
    analyzer.set_sample_rate(SAMPLE_RATE)
    return analyzer, EndOfTurnState.COMPLETE


async def _finish(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


class SmartTurnDetector:
    """``StreamingTurnDetector`` adapter around Pipecat's ``LocalSmartTurnAnalyzerV3`` (``is_slow = True``)."""

    name = "smart_turn"
    capabilities = frozenset({"end_of_turn"})
    needs_utterance = False
    is_slow = True

    def __init__(
        self,
        analyzer: _SmartTurnAnalyzer,
        *,
        complete_state: Any,
        stop_secs: float = SMART_TURN_DEFAULT_STOP_SECS,
        requery_ms: int = SMART_TURN_DEFAULT_REQUERY_MS,
        model_lock: threading.Lock | None = None,
    ) -> None:
        _validate_smart_turn_options(stop_secs, 0.0)
        if isinstance(requery_ms, bool) or requery_ms < 0:
            raise ValueError(f"requery_ms must be a non-negative int, got {requery_ms!r}")
        self._analyzer, self._complete_state = analyzer, complete_state
        self._stop_ms, self._requery_ms = round(stop_secs * 1000.0), requery_ms
        self._lock: contextlib.AbstractContextManager[Any] = model_lock if model_lock is not None else contextlib.nullcontext()
        self._last_query_silence_ms: int | None = None
        self._cached = TurnSignal(end_of_turn=0.0)
        self._runner = ThreadPoolExecutor(1, thread_name_prefix="smart-turn")

    def reset(self) -> None:
        with self._lock:
            self._analyzer.clear()
        self._last_query_silence_ms, self._cached = None, TurnSignal(end_of_turn=0.0)

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        del utterance
        if isinstance(silence_ms, bool) or silence_ms < 0:
            raise ValueError(f"silence_ms must be a non-negative int, got {silence_ms!r}")
        with self._lock:
            state = self._analyzer.append_audio(frame, is_speech=is_speech)
        if is_speech or silence_ms == 0:
            self._last_query_silence_ms, self._cached = None, TurnSignal(end_of_turn=0.0)
            return self._cached
        if state == self._complete_state:
            self._cached = TurnSignal(end_of_turn=1.0)
            return self._cached
        if silence_ms < self._stop_ms:
            self._last_query_silence_ms, self._cached = None, TurnSignal(end_of_turn=0.0)
            return self._cached
        if (
            self._last_query_silence_ms is not None
            and silence_ms >= self._last_query_silence_ms
            and silence_ms - self._last_query_silence_ms < self._requery_ms
        ):
            return TurnSignal(end_of_turn=self._cached.end_of_turn, will_continue=self._cached.will_continue)
        started = time.perf_counter()
        with self._lock:
            raw = self._analyzer.analyze_end_of_turn()
            if inspect.isawaitable(raw):  # Pipecat 1.19 answers with a coroutine; the caller may be inside a running loop
                raw = self._runner.submit(asyncio.run, _finish(raw)).result()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        complete = (raw[0] if isinstance(raw, tuple) else raw) == self._complete_state
        self._last_query_silence_ms = silence_ms
        self._cached = TurnSignal(end_of_turn=1.0 if complete else 0.0, will_continue=0.0 if complete else 1.0, elapsed_ms=elapsed_ms)
        return self._cached


def _satellite_config(
    *,
    models_dir: Path,
    phrases: tuple[str, ...],
    wake_score: float,
    wake_threshold: float,
    turn_detector: str,
    voxturn_model_dir: Path | None,
) -> Config:
    listening: dict[str, Any] = {
        "wake": "acoustic",
        "phrases": list(phrases),
        "score": wake_score,
        "threshold": wake_threshold,
        "models_dir": str(models_dir),
        "turn_detector": turn_detector,
    }
    if voxturn_model_dir is not None:
        listening["voxturn_model_dir"] = str(voxturn_model_dir)
    return parse_config(
        {
            "device": {"input": "default", "output": "default"},
            "room": {"name": "eval", "kind": "shared", "account": "eval-guest"},
            "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "eval", "token_env": "EVAL_TOKEN"},
            "stt": {"host": "127.0.0.1", "port": 1},
            "tts": {"host": "127.0.0.1", "port": 2},
            "listening": listening,
        }
    )


def load_models(
    *,
    models_dir: Path = Path(DEFAULT_MODELS),
    phrases: tuple[str, ...] = DEFAULT_PHRASES,
    wake_score: float = 2.0,
    wake_threshold: float = 0.15,
    turn_detector: str = "silence",
    voxturn_model_dir: Path | None = None,
    hang_ms: int = 600,
    min_ms: int = 240,
    max_s: float = 30.0,
    stop_secs: float = SMART_TURN_DEFAULT_STOP_SECS,
    min_volume: float = SMART_TURN_DEFAULT_MIN_VOLUME,
    smart_turn_model_path: Path | None = None,
    smart_turn_factory: Callable[[], tuple[_SmartTurnAnalyzer, Any]] | None = None,
) -> Models:
    """Load local-satellite's real wake spotter, Silero VAD, and segmenter factory without downloading."""
    _validate_smart_turn_options(stop_secs, min_volume)
    try:
        cfg = _satellite_config(
            models_dir=models_dir.expanduser(),
            phrases=phrases,
            wake_score=wake_score,
            wake_threshold=wake_threshold,
            turn_detector="silence" if turn_detector == "smart_turn" else turn_detector,
            voxturn_model_dir=voxturn_model_dir.expanduser() if voxturn_model_dir is not None else None,
        )
        vad_path = silero_model(cfg)
        probe_spotter = build_spotter(cfg)
        if probe_spotter is None:
            raise ModelMissingError("acoustic wake detector is disabled")
        if turn_detector == "smart_turn":
            analyzer, complete_state = (
                smart_turn_factory()
                if smart_turn_factory is not None
                else load_smart_turn_analyzer(stop_secs=stop_secs, model_path=smart_turn_model_path)
            )
            st_lock, eff_hang_ms = threading.Lock(), max(hang_ms, round(stop_secs * 1000.0))

            def _smart_seg(vad: VoiceActivity) -> Segmenter:
                return Segmenter(
                    vad, hang_ms=eff_hang_ms, min_ms=min_ms, max_s=max_s,
                    turn_detector_factory=lambda: SmartTurnDetector(
                        analyzer, complete_state=complete_state, stop_secs=stop_secs, model_lock=st_lock,
                    ),
                )

            seg_inner: Callable[[VoiceActivity], Segmenter] = _smart_seg
        else:
            seg_base = build_segmenter_factory(
                TurnDetectorSettings(
                    detector=cfg.turn_detector.detector,
                    voxturn_model_dir=cfg.turn_detector.voxturn_model_dir,
                    eot_threshold=cfg.turn_detector.eot_threshold,
                    min_silence_ms=cfg.turn_detector.min_silence_ms,
                ),
                preload=True,
            )
            seg_inner = lambda vad: seg_base(vad, hang_ms=hang_ms, min_ms=min_ms, max_s=max_s)
    except (ConfigError, TurnDetectorError, FileNotFoundError, ImportError) as exc:
        raise ModelMissingError(str(exc)) from exc

    def _spotter_factory() -> WakeSpotter:
        spotter = build_spotter(cfg)
        if spotter is None:
            raise ModelMissingError("acoustic wake detector is disabled")
        return spotter

    def _vad_factory() -> VoiceActivity:
        return SileroFrames(vad_path)

    def _segmenter_factory(vad: VoiceActivity) -> Segmenter:
        """The same loudness floor for every detector, or the comparison would be about the floor."""
        return seg_inner(_MinVolumeVad(vad, min_volume) if min_volume > 0.0 else vad)

    return Models(spotter_factory=_spotter_factory, vad_factory=_vad_factory, segmenter_factory=_segmenter_factory)


def _safe_child_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("manifest entry 'file' must be a non-empty relative path")
    candidate = Path(rel)
    if candidate.is_absolute():
        raise ValueError("manifest entry 'file' must be relative to clean_dir")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError("manifest entry 'file' escapes clean_dir")
    if not resolved.is_file():
        raise FileNotFoundError("manifest entry references a missing audio file")
    return resolved


def load_clean_utterances(clean_dir: Path) -> list[CleanUtterance]:
    """Load clean utterances and expected words from ``clean_dir/manifest.jsonl`` using pseudonymous IDs."""
    root = clean_dir.expanduser()
    if not root.is_dir():
        raise FileNotFoundError("clean_dir does not exist or is not a directory")
    manifest = root / MANIFEST_NAME
    if not manifest.is_file() or not manifest.resolve().is_relative_to(root.resolve()):
        raise FileNotFoundError(f"clean_dir must contain {MANIFEST_NAME}")
    items: list[CleanUtterance] = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{MANIFEST_NAME} line {line_no}: invalid JSON") from exc
        if not isinstance(entry, dict):
            raise ValueError(f"{MANIFEST_NAME} line {line_no}: entry must be a JSON object")
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{MANIFEST_NAME} line {line_no}: requires non-empty string 'text'")
        cmd = entry.get("command")
        if cmd is not None and (not isinstance(cmd, str) or not cmd.strip()):
            raise ValueError(f"{MANIFEST_NAME} line {line_no}: 'command' must be a non-empty string when present")
        wav_path = _safe_child_path(root, entry.get("file", ""))
        items.append(
            CleanUtterance(
                id=f"utt_{len(items) + 1:05d}",
                samples=read_wav_16k(wav_path),
                expected_text=text.strip(),
                expected_command=cmd.strip() if cmd is not None else None,
            )
        )
    if not items:
        raise ValueError(f"no utterances found in {MANIFEST_NAME}")
    return items


def parse_noise_dir(raw: str) -> tuple[str | None, Path]:
    """Parse ``PATH`` or ``LABEL=PATH`` for ``--noise-dir``."""
    label, sep, path_s = raw.partition("=")
    if sep and label and "/" not in label and "\\" not in label:
        p = path_s.strip()
        if not p:
            raise ValueError(f"--noise-dir {raw!r} has an empty path")
        return label.strip().lower(), Path(p)
    return None, Path(raw)


def mix_tv_clip(
    speech_clip: np.ndarray,
    music_clip: np.ndarray,
    *,
    speech_over_music_db: float = TV_SPEECH_OVER_MUSIC_DB,
    seed: int = 0,
    length: int | None = None,
) -> np.ndarray:
    """Overlay speech and music with speech ``speech_over_music_db`` dB above music (TV stand-in)."""
    target_len = speech_clip.size if length is None else length
    if target_len <= 0:
        raise ValueError("TV noise clip length must be positive")
    rng_s = np.random.default_rng(seed * 2 + 1)
    rng_m = np.random.default_rng(seed * 2 + 2)
    sp = slice_noise(speech_clip, target_len, rng_s).astype(np.float64)
    mu = slice_noise(music_clip, target_len, rng_m).astype(np.float64)
    s_rms = rms(sp)
    m_rms = rms(mu)
    if s_rms <= 0.0:
        raise ValueError("TV speech background clip is silent")
    if m_rms <= 0.0:
        raise ValueError("TV music background clip is silent")
    mu_gain = (s_rms / m_rms) * (10.0 ** (-speech_over_music_db / 20.0))
    combined = sp + mu * mu_gain
    peak = float(np.max(np.abs(combined)))
    if peak > HEADROOM:
        combined = combined * (HEADROOM / peak)
    return combined.astype(np.float32)


def build_tv_noise_clips(
    speech_clips: Sequence[np.ndarray],
    music_clips: Sequence[np.ndarray],
    *,
    speech_over_music_db: float = TV_SPEECH_OVER_MUSIC_DB,
    seed: int = 0,
) -> list[np.ndarray]:
    """Pair speech and music clips deterministically into TV-like background clips."""
    if not speech_clips:
        raise ValueError("TV speech background clips must not be empty")
    if not music_clips:
        raise ValueError("TV music background clips must not be empty")
    n = max(len(speech_clips), len(music_clips))
    out: list[np.ndarray] = []
    for i in range(n):
        sp = speech_clips[i % len(speech_clips)]
        mu = music_clips[i % len(music_clips)]
        out.append(mix_tv_clip(sp, mu, speech_over_music_db=speech_over_music_db, seed=seed * 1_000_003 + i))
    return out


def _resolve_noise_clips(
    raw_noise_dirs: Sequence[str],
    *,
    mix_mode: NoiseMixMode,
    seed: int,
) -> tuple[list[np.ndarray], str]:
    parsed = [parse_noise_dir(raw) for raw in raw_noise_dirs]
    if mix_mode == "single":
        if len(parsed) != 1:
            raise ValueError("pass exactly one --noise-dir (or use --mix tv with speech=DIR and music=DIR)")
        label, path = parsed[0]
        return load_wav_dir(path, "noise_dir"), (label or "single")
    if len(parsed) != 2:
        raise ValueError("--mix tv requires exactly two labeled --noise-dir flags: speech=DIR and music=DIR")
    by_label: dict[str, Path] = {}
    for label, path in parsed:
        if label not in ("speech", "music") or label in by_label:
            raise ValueError("--mix tv requires --noise-dir speech=DIR and --noise-dir music=DIR")
        by_label[label] = path
    speech_clips = load_wav_dir(by_label["speech"], "noise_dir(speech)")
    music_clips = load_wav_dir(by_label["music"], "noise_dir(music)")
    tv_clips = build_tv_noise_clips(speech_clips, music_clips, seed=seed)
    return tv_clips, f"tv (speech +{TV_SPEECH_OVER_MUSIC_DB:g} dB over music)"


def load_wav_dir(folder: Path, label: str) -> list[np.ndarray]:
    """Load all ``*.wav`` files directly under ``folder`` without exposing file names."""
    root = folder.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{label} does not exist or is not a directory")
    resolved_root = root.resolve()
    clips: list[np.ndarray] = []
    for wav_path in sorted(root.glob("*.wav")):
        resolved = wav_path.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"audio file escapes {label}")
        if resolved.is_file():
            clips.append(read_wav_16k(resolved))
    if not clips:
        raise ValueError(f"no WAV files found in {label}")
    return clips


def classify_turn_cut(
    cut_speech_end_ms: float | None,
    true_end_ms: float,
    *,
    waited_ms: float | None = None,
    early_tol_ms: float = EARLY_TOL_MS,
    late_tol_ms: float = LATE_TOL_MS,
) -> TurnCut:
    """Early by the last speech that was kept; late by the clock, from the last word to the moment the turn ended.

    ``waited_ms`` is that whole wait. A detector that decides after 0.2 s of silence must not look as slow as one that waits 0.6 s.
    """
    if cut_speech_end_ms is None:
        return "never"
    if cut_speech_end_ms - true_end_ms < -early_tol_ms:
        return "early"
    waited = waited_ms if waited_ms is not None else cut_speech_end_ms - true_end_ms + USUAL_WAIT_MS
    return "late" if waited > USUAL_WAIT_MS + late_tol_ms else "on_time"


def false_wakes_per_hour(wakes: int, duration_s: float) -> float | None:
    """Compute false wakes per hour from wake count and total audio duration in seconds."""
    if wakes < 0:
        raise ValueError("wakes must be non-negative")
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    if duration_s == 0:
        return None
    return (wakes / duration_s) * 3600.0


def normalize_words(text: str) -> tuple[str, ...]:
    """Lowercase and split text into alphanumeric/apostrophe word tokens."""
    return tuple(_WORD_RE.findall(text.lower()))


def words_match(
    transcript: str,
    expected_text: str,
    *,
    expected_command: str | None = None,
    wake_detector: TranscriptWakeDetector | None = None,
    pcm: bytes = b"",
) -> bool:
    """Return True if STT words match the expected command (if provided) or full text."""
    if expected_command is not None:
        detector = wake_detector or TranscriptWakeDetector(DEFAULT_PHRASES)
        match = detector.detect(transcript, pcm)
        heard = match.command if match is not None else transcript
        return normalize_words(heard) == normalize_words(expected_command)
    return normalize_words(transcript) == normalize_words(expected_text)


def _count_clip_wakes(clip: np.ndarray, models: Models) -> tuple[int, int]:
    if clip.size == 0:
        return 0, 0
    now = 0.0
    step_s = FRAME_MS / 1000.0
    gate = MicGate(
        models.spotter_factory(),
        models.vad_factory().is_speech,
        engaged=lambda: False,
        clock=lambda: now,
    )
    pcm = float_to_pcm16(clip)
    n_bytes = len(pcm) // FRAME_BYTES * FRAME_BYTES
    for offset in range(0, n_bytes, FRAME_BYTES):
        now += step_s
        gate.push(pcm[offset : offset + FRAME_BYTES])
    return gate.wakes, n_bytes // 2


def count_false_wakes(clips: Sequence[np.ndarray], models: Models) -> FalseWakeStats:
    """Stream noise-only or room recordings through ``MicGate`` and count wake triggers."""
    total_wakes = 0
    total_samples = 0
    for clip in clips:
        wakes, samples = _count_clip_wakes(clip, models)
        total_wakes += wakes
        total_samples += samples
    duration_s = total_samples / SAMPLE_RATE
    return FalseWakeStats(
        files=len(clips),
        duration_s=duration_s,
        wakes=total_wakes,
        wakes_per_hour=false_wakes_per_hour(total_wakes, duration_s),
    )


def _run_one_utterance(
    mixed_pcm: bytes,
    true_end_ms: float,
    models: Models,
    *,
    early_tol_ms: float,
    late_tol_ms: float,
) -> tuple[bool, TurnCut, float | None, bytes | None]:
    now = 0.0
    step_s = FRAME_MS / 1000.0
    gate = MicGate(
        models.spotter_factory(),
        models.vad_factory().is_speech,
        engaged=lambda: False,
        clock=lambda: now,
    )
    seg = models.segmenter_factory(models.vad_factory())
    worker = getattr(seg, "_slow", None)
    worker_thread = getattr(worker, "_thread", None)
    try:
        n_frames = len(mixed_pcm) // FRAME_BYTES
        emitted_utt: bytes | None = None
        cut_speech_end_ms: float | None = None
        waited_ms: float | None = None
        for frame_idx in range(n_frames):
            now = (frame_idx + 1) * step_s
            chunk = mixed_pcm[frame_idx * FRAME_BYTES : (frame_idx + 1) * FRAME_BYTES]
            out = gate.push(chunk)
            if not out:
                continue
            start_idx = frame_idx - len(out) + 1
            for offset_i, gated_frame in enumerate(out):
                src_idx = start_idx + offset_i
                utts = seg.push(gated_frame)
                if utts and emitted_utt is None:
                    emitted_utt = utts[0]
                    end_sil_ms = seg.end_silence_ms[0] if seg.end_silence_ms else 0
                    cut_speech_end_ms = (src_idx + 1) * FRAME_MS - end_sil_ms
                    waited_ms = (frame_idx + 1) * FRAME_MS - true_end_ms
                    break
                if worker is not None:
                    # Drive slow turn detectors deterministically so each frame's inference finishes
                    # before the next frame is polled (no sleep overhead or scheduling jitter).
                    if not worker.wait_idle(SLOW_CALL_TIMEOUT_S):  # live would have given up on it here
                        raise DetectorFailedError("the turn detector was slower than the live limit, so no report is written")
            if emitted_utt is not None:
                break
        if getattr(seg, "_detector_failed", False):
            # The segmenter goes on with the plain silence rule; a report naming the detector would then be wrong.
            raise DetectorFailedError("the turn detector failed or was too slow during the run, so no report is written")
        wake_detected = gate.wakes > 0
        if not wake_detected:
            return False, "never", None, None
        delay_s = waited_ms / 1000.0 if waited_ms is not None else None
        return (
            True,
            classify_turn_cut(cut_speech_end_ms, true_end_ms, waited_ms=waited_ms, early_tol_ms=early_tol_ms, late_tol_ms=late_tol_ms),
            delay_s,
            emitted_utt,
        )
    finally:
        seg.close()
        if worker_thread is not None:
            worker_thread.join(timeout=SLOW_CALL_TIMEOUT_S + 1.0)


def _condition_label(snr_db: float | None, level_drop_db: float) -> str:
    base = "clean" if snr_db is None else f"{snr_db:g} dB"
    if level_drop_db > 0:
        return f"{base} (-{level_drop_db:g} dB)"
    return base


async def evaluate_conditions(
    utterances: Sequence[CleanUtterance],
    noise_clips: Sequence[np.ndarray],
    models: Models,
    *,
    snrs: Sequence[float | None] = DEFAULT_SNRS,
    level_drop_db: float = 0.0,
    seed: int = 0,
    on_clip: ClipMode = "error",
    room_clips: Sequence[np.ndarray] | None = None,
    hang_ms: int = 600,
    early_tol_ms: float = EARLY_TOL_MS,
    late_tol_ms: float = LATE_TOL_MS,
    transcriber: Any | None = None,
    phrases: tuple[str, ...] = DEFAULT_PHRASES,
    turn_detector: str = "silence",
    noise_kind: str = "single",
    tail_s: float = DEFAULT_TAIL_S,
) -> EvalResult:
    """Evaluate all SNR conditions plus false wakes on noise alone and optional room recordings."""
    if not utterances:
        raise ValueError("utterances must not be empty")
    if not noise_clips:
        raise ValueError("noise_clips must not be empty")
    if not snrs:
        raise ValueError("snrs must not be empty")
    if not math.isfinite(tail_s) or tail_s <= 0.0:
        raise ValueError("--tail-s must be a positive finite number")

    lead_pad = np.zeros(SAMPLE_RATE * LEAD_PAD_MS // 1000, dtype=np.float32)
    tail_pad = np.zeros(int(round(SAMPLE_RATE * tail_s)), dtype=np.float32)
    wake_det = TranscriptWakeDetector(phrases)

    false_noise = count_false_wakes(noise_clips, models)
    false_room = count_false_wakes(room_clips, models) if room_clips is not None else None

    conditions: list[ConditionReport] = []
    for snr_db in snrs:
        woken = 0
        no_wake = 0
        cuts: dict[TurnCut, int] = {"early": 0, "on_time": 0, "late": 0, "never": 0}
        late_delays_s: list[float] = []
        scaled_mixes = 0
        measured_snrs: list[float] = []
        words_checked = 0
        words_matched = 0

        for utt_idx, utt in enumerate(utterances):
            padded = np.concatenate([lead_pad, utt.samples, tail_pad])
            mask = speech_active_mask(padded)
            true_end_ms = active_end_ms(mask)
            # Deterministic per (seed, utterance) so every SNR row uses the exact same noise clip and segment.
            item_seed = seed * 1_000_003 + utt_idx
            noise_clip = noise_clips[item_seed % len(noise_clips)]
            mix = mix_at_snr(
                padded,
                noise_clip if snr_db is not None else None,
                snr_db=snr_db,
                seed=item_seed,
                level_drop_db=level_drop_db,
                on_clip=on_clip,
                active_mask=mask,
            )
            if mix.scaled:
                scaled_mixes += 1
            if mix.measured_snr_db is not None:
                measured_snrs.append(mix.measured_snr_db)

            mixed_pcm = float_to_pcm16(mix.mixed)
            wake_ok, cut, delay_s, emitted_utt = _run_one_utterance(
                mixed_pcm,
                true_end_ms,
                models,
                early_tol_ms=early_tol_ms,
                late_tol_ms=late_tol_ms,
            )
            if wake_ok:
                woken += 1
                cuts[cut] += 1
                if cut == "late" and delay_s is not None:
                    late_delays_s.append(delay_s)
                if transcriber is not None and emitted_utt is not None:
                    transcript = await transcriber.transcribe(emitted_utt)
                    words_checked += 1
                    if words_match(
                        transcript,
                        utt.expected_text,
                        expected_command=utt.expected_command,
                        wake_detector=wake_det,
                        pcm=emitted_utt,
                    ):
                        words_matched += 1
            else:
                no_wake += 1

        n = len(utterances)
        conditions.append(
            ConditionReport(
                condition=_condition_label(snr_db, level_drop_db),
                snr_db=snr_db,
                level_drop_db=level_drop_db,
                clips=n,
                wake_detected=woken,
                wake_rate=woken / n,
                no_wake=no_wake,
                early_cuts=cuts["early"],
                on_time_cuts=cuts["on_time"],
                late_cuts=cuts["late"],
                never_cuts=cuts["never"],
                scaled_mixes=scaled_mixes,
                mean_measured_snr_db=(sum(measured_snrs) / len(measured_snrs)) if measured_snrs else None,
                words_checked=words_checked if transcriber is not None else None,
                words_matched=words_matched if transcriber is not None else None,
                word_match_rate=(words_matched / words_checked) if (transcriber is not None and words_checked > 0) else None,
                late_median_delay_s=float(statistics.median(late_delays_s)) if late_delays_s else None,
            )
        )

    return EvalResult(
        seed=seed,
        on_clip=on_clip,
        hang_ms=hang_ms,
        early_tol_ms=early_tol_ms,
        late_tol_ms=late_tol_ms,
        stt_enabled=transcriber is not None,
        turn_detector=turn_detector,
        conditions=conditions,
        false_wakes_noise=false_noise,
        false_wakes_room=false_room,
        noise_kind=noise_kind,
        tail_s=tail_s,
    )


def _fmt_opt_rate(val: float | None) -> str:
    return "-" if val is None else f"{val:.1f}"


def format_markdown(result: EvalResult) -> str:
    """Format an aggregate Markdown table (no file names, no transcripts)."""
    headers = [
        "Condition",
        "Clips",
        "Wake",
        "Early",
        "On time",
        "Late (median wait after the last word)",
        f"Not within {result.tail_s:g} s",
        "No-wake",
        "Scaled",
    ]
    if result.stt_enabled:
        headers.append("Words")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for c in result.conditions:
        late_cell = (
            f"{c.late_cuts} ({c.late_median_delay_s:.2f} s)"
            if c.late_cuts > 0 and c.late_median_delay_s is not None
            else str(c.late_cuts)
        )
        row = [
            c.condition,
            str(c.clips),
            f"{c.wake_detected}/{c.clips} ({c.wake_rate * 100:.0f}%)",
            str(c.early_cuts),
            str(c.on_time_cuts),
            late_cell,
            str(c.never_cuts),
            str(c.no_wake),
            str(c.scaled_mixes),
        ]
        if result.stt_enabled:
            if c.word_match_rate is None or c.words_checked is None or c.words_matched is None:
                row.append("-")
            else:
                row.append(f"{c.words_matched}/{c.words_checked} ({c.word_match_rate * 100:.0f}%)")
        lines.append("| " + " | ".join(row) + " |")
    noise = result.false_wakes_noise
    lines.append("")
    lines.append(f"Noise: {result.noise_kind}")
    lines.append(
        f"False wakes (noise alone): {noise.wakes} in {noise.duration_s:.1f}s "
        f"({_fmt_opt_rate(noise.wakes_per_hour)}/hr)"
    )
    if result.false_wakes_room is not None:
        room = result.false_wakes_room
        lines.append(
            f"False wakes (room recordings): {room.wakes} in {room.duration_s:.1f}s "
            f"({_fmt_opt_rate(room.wakes_per_hour)}/hr)"
        )
    return "\n".join(lines)


def split_utterances(
    utterances: Sequence[CleanUtterance],
    *,
    seed: int = 0,
) -> tuple[list[CleanUtterance], list[CleanUtterance]]:
    """Deterministically split ``utterances`` into disjoint ``(choose_half, report_half)``."""
    if len(utterances) < 2:
        raise ValueError("--sweep requires at least 2 clean utterances to split into choose and report halves")
    order = list(range(len(utterances)))
    random.Random(seed).shuffle(order)
    mid = len(order) // 2
    choose = [utterances[i] for i in sorted(order[:mid])]
    report = [utterances[i] for i in sorted(order[mid:])]
    return choose, report


def _tally_outcomes(
    outcomes: dict[tuple[float | None, str], tuple[TurnCut, float | None]],
    keys: set[tuple[float | None, str]] | None = None,
) -> tuple[dict[TurnCut, int], list[float]]:
    cuts: dict[TurnCut, int] = {"early": 0, "on_time": 0, "late": 0, "never": 0}
    delays: list[float] = []
    for key, (cut, delay_s) in outcomes.items():
        if keys is not None and key not in keys:
            continue
        cuts[cut] += 1
        if cut == "late" and delay_s is not None:
            delays.append(delay_s)
    return cuts, delays


def _build_sweep_row(
    stop_secs: float,
    min_volume: float,
    split: Literal["choose", "report"],
    outcomes: dict[tuple[float | None, str], tuple[TurnCut, float | None]],
    total: int,
    *,
    chosen: bool,
    comparable: bool,
) -> SweepRow:
    cuts, delays = _tally_outcomes(outcomes)
    return SweepRow(
        stop_secs=stop_secs, min_volume=min_volume, split=split, chosen=chosen,
        clips=total, wake_detected=len(outcomes), wake_rate=len(outcomes) / total,
        early_cuts=cuts["early"], on_time_cuts=cuts["on_time"], late_cuts=cuts["late"],
        late_median_delay_s=float(statistics.median(delays)) if delays else None,
        never_cuts=cuts["never"], comparable=comparable,
    )


def _sweep_rank(
    stop_secs: float,
    min_volume: float,
    outcomes: dict[tuple[float | None, str], tuple[TurnCut, float | None]],
    common_keys: set[tuple[float | None, str]],
) -> tuple[int, int, int, int, float, float, float]:
    cuts, delays = _tally_outcomes(outcomes, common_keys if common_keys else None)
    med = float(statistics.median(delays)) if delays else 0.0
    return (-cuts["on_time"], cuts["early"], cuts["never"], cuts["late"], med, stop_secs, min_volume)


def _eval_sweep_point(
    utterances: Sequence[CleanUtterance],
    noise_clips: Sequence[np.ndarray],
    models: Models,
    *,
    snrs: Sequence[float | None],
    level_drop_db: float,
    seed: int,
    on_clip: ClipMode,
    early_tol_ms: float,
    late_tol_ms: float,
    tail_s: float,
) -> tuple[dict[tuple[float | None, str], tuple[TurnCut, float | None]], int]:
    lead_pad = np.zeros(SAMPLE_RATE * LEAD_PAD_MS // 1000, dtype=np.float32)
    tail_pad = np.zeros(int(round(SAMPLE_RATE * tail_s)), dtype=np.float32)
    outcomes: dict[tuple[float | None, str], tuple[TurnCut, float | None]] = {}
    total = 0
    for snr_db in snrs:
        for utt_idx, utt in enumerate(utterances):
            total += 1
            padded = np.concatenate([lead_pad, utt.samples, tail_pad])
            mask = speech_active_mask(padded)
            item_seed = seed * 1_000_003 + utt_idx
            mix = mix_at_snr(
                padded, noise_clips[item_seed % len(noise_clips)] if snr_db is not None else None,
                snr_db=snr_db, seed=item_seed, level_drop_db=level_drop_db, on_clip=on_clip, active_mask=mask,
            )
            wake_ok, cut, delay_s, _ = _run_one_utterance(
                float_to_pcm16(mix.mixed), active_end_ms(mask), models, early_tol_ms=early_tol_ms, late_tol_ms=late_tol_ms,
            )
            if wake_ok:
                outcomes[(snr_db, utt.id)] = (cut, delay_s)
    return outcomes, total


def run_smart_turn_sweep(
    utterances: Sequence[CleanUtterance],
    noise_clips: Sequence[np.ndarray],
    models_factory: Callable[[float, float], Models],
    *,
    stop_secs_values: Sequence[float] = SMART_TURN_SWEEP_STOP_SECS,
    min_volume_values: Sequence[float] = SMART_TURN_SWEEP_MIN_VOLUMES,
    snrs: Sequence[float | None] = DEFAULT_SNRS,
    level_drop_db: float = 0.0,
    seed: int = 0,
    split_seed: int = 0,
    on_clip: ClipMode = "error",
    early_tol_ms: float = EARLY_TOL_MS,
    late_tol_ms: float = LATE_TOL_MS,
    noise_kind: str = "single",
    tail_s: float = DEFAULT_TAIL_S,
) -> SweepResult:
    """Sweep ``smart_turn`` on one half of clips (``split_seed``) and report the winner on the other half."""
    if not noise_clips or not snrs or not stop_secs_values or not min_volume_values:
        raise ValueError("noise_clips, snrs, and sweep parameter lists must not be empty")
    if not math.isfinite(tail_s) or tail_s <= 0.0:
        raise ValueError("--tail-s must be a positive finite number")
    for s_val in stop_secs_values:
        _validate_smart_turn_options(s_val, 0.0)
    for v_val in min_volume_values:
        _validate_smart_turn_options(0.0, v_val)

    choose_half, report_half = split_utterances(utterances, seed=split_seed)
    raw = [
        (s_val, v_val, *_eval_sweep_point(
            choose_half, noise_clips, models_factory(s_val, v_val),
            snrs=snrs, level_drop_db=level_drop_db, seed=seed, on_clip=on_clip,
            early_tol_ms=early_tol_ms, late_tol_ms=late_tol_ms, tail_s=tail_s,
        ))
        for s_val in stop_secs_values for v_val in min_volume_values
    ]
    common_woken = set.intersection(*(set(outcomes) for _, _, outcomes, _ in raw))
    win_s, win_v, _, _ = min(raw, key=lambda e: _sweep_rank(e[0], e[1], e[2], common_woken))
    choose_rows = [
        _build_sweep_row(
            s_val, v_val, "choose", outcomes, total,
            chosen=(s_val == win_s and v_val == win_v),
            comparable=bool(common_woken) and set(outcomes) == common_woken,
        )
        for s_val, v_val, outcomes, total in raw
    ]
    rep_outcomes, rep_total = _eval_sweep_point(
        report_half, noise_clips, models_factory(win_s, win_v),
        snrs=snrs, level_drop_db=level_drop_db, seed=seed, on_clip=on_clip,
        early_tol_ms=early_tol_ms, late_tol_ms=late_tol_ms, tail_s=tail_s,
    )
    report_row = _build_sweep_row(win_s, win_v, "report", rep_outcomes, rep_total, chosen=True, comparable=bool(rep_outcomes))
    return SweepResult(
        seed=seed, split_seed=split_seed, tail_s=tail_s, early_tol_ms=early_tol_ms, late_tol_ms=late_tol_ms,
        noise_kind=noise_kind, snrs=list(snrs), choose_clips=len(choose_half), report_clips=len(report_half),
        chosen_stop_secs=win_s, chosen_min_volume=win_v, common_woken_choose=len(common_woken),
        rows=[*choose_rows, report_row],
    )


def format_sweep_markdown(result: SweepResult) -> str:
    """Format a ``smart_turn`` sweep as one Markdown table with comparability notes."""
    headers = ["Setting", "Split", "Early", "On time", "Late (median wait after the last word)", f"Not within {result.tail_s:g} s", "Wakes heard", "Comparable"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in result.rows:
        setting = f"stop_secs={r.stop_secs:g}, min_volume={r.min_volume:g}" + (" (chosen)" if r.chosen else "")
        late_cell = f"{r.late_cuts} ({r.late_median_delay_s:.2f} s)" if r.late_cuts > 0 and r.late_median_delay_s is not None else str(r.late_cuts)
        cmp_cell = "held-out" if r.split == "report" else ("yes" if r.comparable else "no")
        lines.append("| " + " | ".join([
            setting, r.split, str(r.early_cuts), str(r.on_time_cuts), late_cell, str(r.never_cuts),
            f"{r.wake_detected}/{r.clips} ({r.wake_rate * 100:.0f}%)", cmp_cell,
        ]) + " |")
    choose_rows = [r for r in result.rows if r.split == "choose"]
    same_count = sum(1 for r in choose_rows if r.comparable)
    lines.extend([
        "",
        f"Noise: {result.noise_kind}; split_seed={result.split_seed}; choose={result.choose_clips} clips, report={result.report_clips} clips",
        f"Comparable rows: only woken clips count, and rows are directly comparable only when they share the exact "
        f"same woken clips ({same_count}/{len(choose_rows)} choose rows share all {result.common_woken_choose} common "
        f"woken clip-condition pairs; winner ranked on those common pairs; report row uses the held-out half with "
        f"stop_secs={result.chosen_stop_secs:g}, min_volume={result.chosen_min_volume:g}).",
    ])
    return "\n".join(lines)


def _parse_snr_arg(raw: Sequence[str]) -> tuple[float | None, ...]:
    out: list[float | None] = []
    for token in raw:
        t = token.strip().lower()
        if t == "clean":
            out.append(None)
        else:
            val = float(t)
            if not math.isfinite(val):
                raise ValueError(f"--snr values must be finite numbers or 'clean', got {token!r}")
            out.append(val)
    return tuple(out)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m evals.audio.harness",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--clean-dir", required=True, type=Path, help=f"folder of clean utterances + {MANIFEST_NAME}")
    ap.add_argument("--noise-dir", action="append", required=True, help="noise WAV folder (PATH, or LABEL=PATH twice with --mix tv)")
    ap.add_argument("--mix", choices=("single", "tv"), default="single", help="noise mixing mode: single folder or tv (speech +6 dB over music)")
    ap.add_argument("--room-dir", type=Path, default=None, help="optional folder of real room recordings (no assistant requests)")
    ap.add_argument("--models-dir", type=Path, default=Path(DEFAULT_MODELS), help=f"local models directory (default: {DEFAULT_MODELS})")
    ap.add_argument("--snr", nargs="+", default=["clean", "20", "10", "5", "0"], help="SNR values in dB or 'clean' (default: clean 20 10 5 0)")
    ap.add_argument("--level-drop-db", type=float, default=0.0, help="speech attenuation in dB to imitate distance (default: 0)")
    ap.add_argument("--seed", type=int, default=0, help="random seed for deterministic mixing (default: 0)")
    ap.add_argument("--on-clip", choices=("error", "scale"), default="error", help="when a mix exceeds full scale (default: error)")
    ap.add_argument("--stt", default=None, help="optional Wyoming STT server as host:port to check word match")
    ap.add_argument("--stt-language", default="en", help="language passed to Wyoming STT (default: en)")
    ap.add_argument("--phrases", nargs="+", default=list(DEFAULT_PHRASES), help="wake phrases (default: librarian 'hey librarian')")
    ap.add_argument("--wake-score", type=float, default=2.0, help="KWS score (default: 2.0)")
    ap.add_argument("--wake-threshold", type=float, default=0.15, help="KWS threshold (default: 0.15)")
    ap.add_argument("--hang-ms", type=int, default=600, help="Segmenter silence hang_ms (default: 600)")
    ap.add_argument("--min-ms", type=int, default=240, help="Segmenter min_ms (default: 240)")
    ap.add_argument("--max-s", type=float, default=30.0, help="Segmenter max_s (default: 30.0)")
    ap.add_argument("--early-tol-ms", type=float, default=EARLY_TOL_MS, help=f"early-cut tolerance in ms (default: {EARLY_TOL_MS:g})")
    ap.add_argument("--late-tol-ms", type=float, default=LATE_TOL_MS, help=f"late-cut tolerance in ms (default: {LATE_TOL_MS:g})")
    ap.add_argument("--tail-s", type=float, default=DEFAULT_TAIL_S, help=f"seconds of background after the request (default: {DEFAULT_TAIL_S:g})")
    ap.add_argument("--turn-detector", choices=("silence", "voxturn", "smart_turn"), default="silence", help=f"turn detector (voxturn is {VOXTURN_LICENSE}; smart_turn is {SMART_TURN_LICENSE} CPU ONNX)")
    ap.add_argument("--voxturn-model-dir", type=Path, default=None, help=f"local VoxTurn weights dir ({VOXTURN_LICENSE}; never downloaded)")
    ap.add_argument("--stop-secs", type=float, default=SMART_TURN_DEFAULT_STOP_SECS, help=f"smart_turn silence wait in seconds before querying (default: {SMART_TURN_DEFAULT_STOP_SECS:g})")
    ap.add_argument("--min-volume", type=float, default=SMART_TURN_DEFAULT_MIN_VOLUME, help="VAD loudness floor of the segmenter, for every turn detector, in [0, 1] (default: 0; leaves MicGate unchanged)")
    ap.add_argument("--smart-turn-model-path", type=Path, default=None, help="optional local ONNX file for smart_turn (defaults to pipecat-ai's bundled weights)")
    ap.add_argument("--sweep", action="store_true", help="sweep smart_turn over stop_secs and min_volume (choose on one half, report on the other)")
    ap.add_argument("--sweep-stop-secs", nargs="+", type=float, default=list(SMART_TURN_SWEEP_STOP_SECS), help="stop_secs values for --sweep (default: 0.2 0.4 0.6 0.8)")
    ap.add_argument("--sweep-min-volume", nargs="+", type=float, default=list(SMART_TURN_SWEEP_MIN_VOLUMES), help="min_volume RMS values for --sweep (default: 0 0.01 0.03)")
    ap.add_argument("--split-seed", type=int, default=0, help="fixed seed for the choose/report half split in --sweep (default: 0)")
    ap.add_argument("--output-json", type=Path, default=None, help="path to write aggregate JSON report")
    ap.add_argument("--output-md", type=Path, default=None, help="path to write aggregate Markdown table")
    return ap


def _make_smart_turn_models_factory(
    *,
    models_dir: Path,
    phrases: tuple[str, ...],
    wake_score: float,
    wake_threshold: float,
    smart_turn_model_path: Path | None,
    hang_ms: int,
    min_ms: int,
    max_s: float,
) -> Callable[[float, float], Models]:
    analyzer_cache: dict[float, tuple[_SmartTurnAnalyzer, Any]] = {}

    def _get_analyzer(stop_secs: float) -> tuple[_SmartTurnAnalyzer, Any]:
        key = max(SMART_TURN_MAX_SILENCE_S, stop_secs)
        if key not in analyzer_cache:
            analyzer_cache[key] = load_smart_turn_analyzer(stop_secs=stop_secs, model_path=smart_turn_model_path)
        return analyzer_cache[key]

    return lambda stop_secs, min_volume: load_models(
        models_dir=models_dir,
        phrases=phrases,
        wake_score=wake_score,
        wake_threshold=wake_threshold,
        turn_detector="smart_turn",
        hang_ms=hang_ms,
        min_ms=min_ms,
        max_s=max_s,
        stop_secs=stop_secs,
        min_volume=min_volume,
        smart_turn_model_path=smart_turn_model_path,
        smart_turn_factory=lambda s=stop_secs: _get_analyzer(s),
    )


def main(
    argv: list[str] | None = None,
    *,
    models: Models | None = None,
    transcriber: Any | None = None,
    sweep_models_factory: Callable[[float, float], Models] | None = None,
) -> int:
    args = _build_parser().parse_args(argv)
    try:
        snrs = _parse_snr_arg(args.snr)
        phrases = tuple(p.strip().lower() for p in args.phrases if p.strip())
        if not phrases:
            raise ValueError("--phrases must contain at least one non-empty phrase")
        if args.sweep:
            if args.turn_detector != "smart_turn":
                raise ValueError("--sweep is only supported with --turn-detector smart_turn")
            if args.min_volume != SMART_TURN_DEFAULT_MIN_VOLUME or args.stop_secs != SMART_TURN_DEFAULT_STOP_SECS:
                raise ValueError("--sweep chooses these itself: use --sweep-min-volume and --sweep-stop-secs")
            utterances = load_clean_utterances(args.clean_dir)
            noise_clips, noise_kind = _resolve_noise_clips(args.noise_dir, mix_mode=args.mix, seed=args.seed)
            factory = sweep_models_factory or _make_smart_turn_models_factory(
                models_dir=args.models_dir,
                phrases=phrases,
                wake_score=args.wake_score,
                wake_threshold=args.wake_threshold,
                smart_turn_model_path=args.smart_turn_model_path,
                hang_ms=args.hang_ms,
                min_ms=args.min_ms,
                max_s=args.max_s,
            )
            payload: Any = run_smart_turn_sweep(
                utterances,
                noise_clips,
                factory,
                stop_secs_values=args.sweep_stop_secs,
                min_volume_values=args.sweep_min_volume,
                snrs=snrs,
                level_drop_db=args.level_drop_db,
                seed=args.seed,
                split_seed=args.split_seed,
                on_clip=args.on_clip,
                early_tol_ms=args.early_tol_ms,
                late_tol_ms=args.late_tol_ms,
                noise_kind=noise_kind,
                tail_s=args.tail_s,
            )
            md = format_sweep_markdown(payload)
        else:
            if args.stt is not None and transcriber is None:
                host, port = parse_host_port(args.stt, "--stt")
                transcriber = WyomingTranscriber(host, port, language=args.stt_language)
            if models is None:
                models = load_models(
                    models_dir=args.models_dir,
                    phrases=phrases,
                    wake_score=args.wake_score,
                    wake_threshold=args.wake_threshold,
                    turn_detector=args.turn_detector,
                    voxturn_model_dir=args.voxturn_model_dir,
                    hang_ms=args.hang_ms,
                    min_ms=args.min_ms,
                    max_s=args.max_s,
                    stop_secs=args.stop_secs,
                    min_volume=args.min_volume,
                    smart_turn_model_path=args.smart_turn_model_path,
                )
            utterances = load_clean_utterances(args.clean_dir)
            noise_clips, noise_kind = _resolve_noise_clips(args.noise_dir, mix_mode=args.mix, seed=args.seed)
            room_clips = load_wav_dir(args.room_dir, "room_dir") if args.room_dir is not None else None
            payload = asyncio.run(
                evaluate_conditions(
                    utterances,
                    noise_clips,
                    models,
                    snrs=snrs,
                    level_drop_db=args.level_drop_db,
                    seed=args.seed,
                    on_clip=args.on_clip,
                    room_clips=room_clips,
                    hang_ms=args.hang_ms,
                    early_tol_ms=args.early_tol_ms,
                    late_tol_ms=args.late_tol_ms,
                    transcriber=transcriber,
                    phrases=phrases,
                    turn_detector=args.turn_detector,
                    noise_kind=noise_kind,
                    tail_s=args.tail_s,
                )
            )
            payload = replace(payload, min_volume=args.min_volume, stop_secs=args.stop_secs if args.turn_detector == "smart_turn" else None)
            md = format_markdown(payload)
    except (ModelMissingError, DetectorFailedError) as exc:
        print(f"error: required local model missing: {exc} (no downloads are performed)", file=sys.stderr)
        return 2
    except (ClippingError, FileNotFoundError, OSError, ValueError, WyomingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(md)
    if args.output_md is not None:
        try:
            args.output_md.expanduser().write_text(md + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.output_json is not None:
        try:
            args.output_json.expanduser().write_text(json.dumps(asdict(payload), indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
