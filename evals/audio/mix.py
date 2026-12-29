"""WAV I/O, speech-active RMS measurement, and deterministic SNR mixing without silent clipping."""

from __future__ import annotations

import array
import math
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from onmysayso_voice.transport.segment import FRAME_MS
from onmysayso_voice.transport.types import SAMPLE_RATE

FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
ClipMode = Literal["error", "scale"]
HEADROOM = 0.999


class ClippingError(ValueError):
    """Raised when mixed or written audio would exceed full scale [-1, 1]."""


@dataclass(frozen=True)
class MixResult:
    """Result of mixing one clean speech clip with background noise."""

    mixed: np.ndarray
    speech: np.ndarray
    noise: np.ndarray
    active_mask: np.ndarray
    snr_db: float | None
    measured_snr_db: float | None
    level_drop_db: float
    scaled: bool
    scale_factor: float
    peak: float


def _check_finite_1d(samples: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1D mono audio")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite samples")
    return arr


def read_wav_16k(path: Path) -> np.ndarray:
    """Read a WAV file as mono float32 samples at 16 kHz (raises ValueError on unreadable audio)."""
    if not path.is_file():
        raise ValueError("could not read audio file")
    try:
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                raw = w.readframes(w.getnframes())
                pcm = array.array("h")
                pcm.frombytes(raw[: len(raw) // 2 * 2])
                if sys.byteorder != "little":
                    pcm.byteswap()
                return np.asarray(pcm, dtype=np.float32) / np.float32(32768.0)
    except (wave.Error, EOFError):
        pass
    except OSError:
        raise ValueError("could not read audio file") from None

    import soundfile as sf

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError):
        raise ValueError("could not decode audio file") from None
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        import soxr

        mono = soxr.resample(mono, sr, SAMPLE_RATE).astype(np.float32)
    return _check_finite_1d(mono, "audio")


def float_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert mono float samples in [-1, 1] to little-endian signed 16-bit PCM; never clips silently."""
    arr = _check_finite_1d(samples, "audio")
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        raise ClippingError(f"audio peak {peak:.4f} exceeds full scale 1.0")
    return np.rint(arr * np.float32(32767.0)).astype("<i2").tobytes()


def write_wav_16k(path: Path, samples: np.ndarray) -> None:
    """Write mono float samples in [-1, 1] as a 16 kHz signed 16-bit PCM WAV file."""
    pcm = float_to_pcm16(samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def rms(samples: np.ndarray) -> float:
    """Root-mean-square amplitude of a 1D float array (0.0 for empty input)."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def speech_active_mask(
    speech: np.ndarray,
    *,
    frame_samples: int = FRAME_SAMPLES,
    rel_db: float = -35.0,
    min_rms: float = 1e-4,
) -> np.ndarray:
    """Boolean sample mask selecting frames within ``rel_db`` of peak frame RMS and at least ``min_rms``."""
    arr = _check_finite_1d(speech, "speech")
    if arr.size == 0:
        raise ValueError("speech signal is empty")
    if frame_samples <= 0:
        raise ValueError("frame_samples must be positive")
    n_frames = math.ceil(arr.size / frame_samples)
    frame_rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        chunk = arr[i * frame_samples : (i + 1) * frame_samples]
        frame_rms[i] = rms(chunk)
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 0.0:
        raise ValueError("speech signal has no active frames")
    threshold = max(peak_rms * (10.0 ** (rel_db / 20.0)), min_rms)
    active_frames = frame_rms >= threshold
    if not np.any(active_frames):
        raise ValueError("speech signal has no active frames above threshold")
    mask = np.repeat(active_frames, frame_samples)[: arr.size]
    return mask


def active_end_ms(active_mask: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> float:
    """Timestamp in milliseconds immediately after the last speech-active sample."""
    idx = np.flatnonzero(active_mask)
    if idx.size == 0:
        raise ValueError("speech signal has no active frames")
    return float((int(idx[-1]) + 1) * 1000.0 / sample_rate)


def measure_snr_db(speech: np.ndarray, noise: np.ndarray, active_mask: np.ndarray) -> float:
    """Signal-to-noise ratio in dB measured only over ``active_mask`` samples."""
    s = _check_finite_1d(speech, "speech")
    n = _check_finite_1d(noise, "noise")
    if s.shape != n.shape or s.shape != active_mask.shape:
        raise ValueError("speech, noise, and active_mask must have the same length")
    if not np.any(active_mask):
        raise ValueError("active_mask selects no samples")
    s_rms = rms(s[active_mask])
    n_rms = rms(n[active_mask])
    if s_rms <= 0.0:
        raise ValueError("speech RMS on active frames is zero")
    if n_rms <= 0.0:
        raise ValueError("noise RMS on active frames is zero")
    return 20.0 * math.log10(s_rms / n_rms)


def slice_noise(noise: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministically extract ``length`` samples from ``noise``, looping if shorter."""
    arr = _check_finite_1d(noise, "noise")
    if arr.size == 0:
        raise ValueError("noise signal is empty")
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    start = int(rng.integers(0, arr.size))
    if arr.size >= length and start + length <= arr.size:
        return arr[start : start + length].copy()
    rolled = np.roll(arr, -start)
    repeats = math.ceil(length / arr.size)
    return np.tile(rolled, repeats)[:length].copy()


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray | None,
    *,
    snr_db: float | None,
    seed: int,
    level_drop_db: float = 0.0,
    on_clip: ClipMode = "error",
    active_mask: np.ndarray | None = None,
) -> MixResult:
    """Mix ``speech`` (optionally attenuated by ``level_drop_db``) with ``noise`` at ``snr_db``.

    SNR is measured over the speech-active mask computed on the clean speech (before ``level_drop_db``).
    Mixing is deterministic for a given ``seed``. When peak exceeds 1.0, ``on_clip='error'`` raises
    ``ClippingError`` and ``on_clip='scale'`` uniformly attenuates the whole mix to ``HEADROOM``
    (preserving SNR) and records ``scaled=True`` and ``scale_factor``.
    """
    if on_clip not in ("error", "scale"):
        raise ValueError(f"on_clip must be 'error' or 'scale', got {on_clip!r}")
    if not math.isfinite(level_drop_db) or level_drop_db < 0.0:
        raise ValueError("level_drop_db must be a finite non-negative number")
    clean = _check_finite_1d(speech, "speech")
    mask = speech_active_mask(clean) if active_mask is None else np.asarray(active_mask, dtype=bool)
    if mask.shape != clean.shape or not np.any(mask):
        raise ValueError("active_mask must match speech length and select at least one sample")

    gain = float(10.0 ** (-level_drop_db / 20.0))
    attenuated = (clean * np.float32(gain)).astype(np.float32)

    if snr_db is None:
        noise_scaled = np.zeros_like(attenuated)
        mixed = attenuated
        measured: float | None = None
    else:
        if not math.isfinite(snr_db):
            raise ValueError("snr_db must be finite or None")
        if noise is None:
            raise ValueError("noise is required when snr_db is not None")
        rng = np.random.default_rng(seed)
        raw_noise = slice_noise(noise, clean.size, rng)
        s_rms = rms(attenuated[mask])
        n_rms = rms(raw_noise[mask])
        if s_rms <= 0.0:
            raise ValueError("speech RMS on active frames is zero")
        if n_rms <= 0.0:
            raise ValueError("noise slice is silent over speech-active frames")
        noise_scale = (s_rms / n_rms) * (10.0 ** (-snr_db / 20.0))
        noise_scaled = (raw_noise.astype(np.float64) * noise_scale).astype(np.float32)
        mixed = (attenuated.astype(np.float64) + noise_scaled.astype(np.float64)).astype(np.float32)
        measured = measure_snr_db(attenuated, noise_scaled, mask)

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    scaled = False
    scale_factor = 1.0
    if peak > 1.0:
        if on_clip == "error":
            raise ClippingError(f"mix peak {peak:.4f} exceeds full scale 1.0 (use on_clip='scale' to attenuate)")
        scale_factor = HEADROOM / peak
        sf32 = np.float32(scale_factor)
        mixed = mixed * sf32
        attenuated = attenuated * sf32
        noise_scaled = noise_scaled * sf32
        peak = float(np.max(np.abs(mixed)))
        scaled = True

    return MixResult(
        mixed=mixed,
        speech=attenuated,
        noise=noise_scaled,
        active_mask=mask,
        snr_db=snr_db,
        measured_snr_db=measured,
        level_drop_db=level_drop_db,
        scaled=scaled,
        scale_factor=scale_factor,
        peak=peak,
    )
