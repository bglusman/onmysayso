"""Deterministic degradations for synthetic clips: simulated room reverb, TV/babble noise at an SNR, far-field
attenuation, speed/pitch jitter. All numpy/scipy, 16 kHz mono float32 in and out."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16000


def rir(rt60: float, rng: np.random.Generator, direct_ratio: float = 1.0) -> np.ndarray:
    """Simulated impulse response: exponentially decaying noise (RT60 = time to -60 dB) plus a direct path."""
    n = int(SR * max(rt60, 0.05) * 1.2)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[: int(0.004 * SR)] = 0  # early gap before reflections
    h = tail / (np.linalg.norm(tail) + 1e-9) * (1.0 / max(direct_ratio, 1e-3))
    h[0] += 1.0
    return h.astype(np.float32)


def reverb(x: np.ndarray, rt60: float, rng: np.random.Generator, direct_ratio: float = 1.0) -> np.ndarray:
    y = fftconvolve(x, rir(rt60, rng, direct_ratio))[: len(x)]
    return _match_peak(y, x)


def _match_peak(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (y * (np.abs(x).max() / (np.abs(y).max() + 1e-9))).astype(np.float32)


def babble(pool: list[np.ndarray], n: int, rng: np.random.Generator, voices: int = 3) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    for _ in range(voices):
        seg = np.concatenate([pool[rng.integers(len(pool))] for _ in range(max(2, n // SR // 2 + 1))])
        off = rng.integers(0, max(1, len(seg) - n)) if len(seg) > n else 0
        seg = np.resize(seg[off:], n)
        out += seg
    return out


def mix_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    px = float(np.mean(x**2)) + 1e-12
    pn = float(np.mean(noise**2)) + 1e-12
    y = x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))
    return np.clip(y, -1, 1).astype(np.float32)


def far_field(x: np.ndarray, rng: np.random.Generator, gain_db: float = -18.0, rt60: float = 0.5) -> np.ndarray:
    """Speaker across the room: low direct-to-reverb ratio, high-frequency loss, quieter, mic floor noise."""
    y = fftconvolve(x, rir(rt60, rng, direct_ratio=0.35))[: len(x)]
    y = np.asarray(sosfilt(butter(2, 4500, fs=SR, output="sos"), y))
    y = _match_peak(y, x) * 10 ** (gain_db / 20)
    floor = rng.standard_normal(len(y)).astype(np.float32) * 10 ** (-52 / 20)  # fixed mic floor, ~-52 dBFS
    return np.clip(y + floor, -1, 1).astype(np.float32)


def jitter(x: np.ndarray, factor: float) -> np.ndarray:
    """Coupled speed and pitch change by ``factor`` (resample)."""
    import soxr

    return soxr.resample(x, SR, int(round(SR / factor))).astype(np.float32)


NATURAL = ["clean", "reverb_mild", "reverb_heavy", "far_field", "tv_20db", "tv_10db", "tv_5db", "jitter",
           "living_room"]
# Crops model wake-word-only and very short commands (the TTS clips never come out under ~1 s): the first N seconds
# of speech after leading silence. crop_*_tv10 is short AND noisy, the case that must fall back to restricted.
CROPS = ["crop_0.7", "crop_0.9", "crop_1.5", "crop_0.8_tv10"]
CONDITIONS = NATURAL + CROPS


def crop(x: np.ndarray, seconds: float) -> np.ndarray:
    on = np.flatnonzero(np.abs(x) > 0.02 * max(float(np.abs(x).max()), 1e-6))
    start = int(on[0]) if len(on) else 0
    return x[start : start + int(seconds * SR)]


def apply(cond: str, x: np.ndarray, pool: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    if cond == "clean":
        return x
    if cond == "reverb_mild":
        return reverb(x, 0.3, rng)
    if cond == "reverb_heavy":
        return reverb(x, 0.8, rng)
    if cond == "far_field":
        return far_field(x, rng)
    if cond.startswith("tv_"):
        return mix_snr(x, babble(pool, len(x), rng), float(cond[3:-2]))
    if cond == "jitter":
        return jitter(x, float(rng.uniform(0.92, 1.08)))
    if cond.startswith("crop_"):
        y = crop(x, float(cond[5:8]))
        return mix_snr(y, babble(pool, len(y), rng), 10.0) if cond.endswith("tv10") else y
    if cond == "living_room":  # reverb + TV at 10 dB + across the room, the realistic bad case
        y = mix_snr(reverb(x, 0.5, rng), babble(pool, len(x), rng), 10.0)
        return far_field(y, rng, gain_db=-12.0, rt60=0.4)
    raise ValueError(cond)
