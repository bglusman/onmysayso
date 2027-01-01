"""Audio loading, silence trimming, speech-only cropping, and phone/room degradations."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfilt

from scripts.voice_id import augment

SR = augment.SR
AUDIO_SUFFIXES = (".wav", ".flac")
AUDIO_READ_ERRORS = (sf.LibsndfileError, OSError, RuntimeError, ValueError)
_BITRATE_RE = re.compile(r"^[1-9]\d*[kKmM]?$")
_LIBRISPEECH_RE = re.compile(r"^(?P<spk>\d+)-(?P<chapter>\d+)-(?P<utt>\d+)$")


def clip_session(path: Path, speaker: str) -> str | None:
    """Return a clip's recording session (LibriSpeech chapter from filename, else subfolder under speaker)."""
    m = _LIBRISPEECH_RE.fullmatch(path.stem)
    if m is not None and (m.group("spk") == speaker or len(m.group("utt")) >= 4):
        return m.group("chapter")
    parts = path.parts[:-1]
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == speaker:
            sub = parts[i + 1 :]
            return "/".join(sub) if sub else None
    return None


def discover_corpus(root: Path) -> dict[str, list[Path]]:
    """Return ``{speaker: sorted_audio_paths}`` for ``root/<speaker>/**/*.{wav,flac}``."""
    base = root.expanduser()
    if not base.is_dir():
        raise ValueError(f"corpus root is not a directory: {base}")
    speakers: dict[str, list[Path]] = {}
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        files = sorted(
            p
            for p in entry.rglob("*")
            if p.is_file()
            and p.suffix.lower() in AUDIO_SUFFIXES
            and not any(part.startswith(".") for part in p.relative_to(entry).parts)
        )
        if files:
            speakers[entry.name] = files
    if not speakers:
        raise ValueError(f"no audio files ({', '.join(AUDIO_SUFFIXES)}) found under {base}/<speaker>/")
    return speakers


def read_16k(path: Path) -> np.ndarray:
    """Read an audio file as 16 kHz mono float32."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    if sr != SR:
        mono = soxr.resample(mono, sr, SR)
    return np.asarray(mono, dtype=np.float32)


def clip_duration_s(path: Path) -> float:
    return float(sf.info(path).duration)


def trim_silence(
    x: np.ndarray,
    sr: int = SR,
    *,
    frame_ms: float = 20.0,
    rel_threshold: float = 0.02,
    abs_floor: float = 1e-4,
) -> np.ndarray:
    """Keep only active speech frames (removes leading, trailing, and interior silence)."""
    arr = np.asarray(x, dtype=np.float32).ravel()
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    frame = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = (arr.size + frame - 1) // frame
    chunks = [arr[i * frame : (i + 1) * frame] for i in range(n_frames)]
    rms = np.array([float(np.sqrt(np.mean(np.square(c, dtype=np.float64)))) for c in chunks])
    peak = float(rms.max())
    if peak <= 0.0:
        return np.zeros(0, dtype=np.float32)
    gate = max(abs_floor, rel_threshold * peak)
    keep = [c for c, r in zip(chunks, rms, strict=True) if r >= gate]
    if not keep:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(keep).astype(np.float32, copy=False)


def speech_only_crop(x: np.ndarray, seconds: float, sr: int = SR) -> np.ndarray:
    """Trim silence and return at most ``seconds`` of active speech."""
    if seconds <= 0:
        raise ValueError(f"crop duration must be positive, got {seconds}")
    limit = int(round(seconds * sr))
    active = trim_silence(x, sr=sr)
    return active[:limit]


def to_pcm16(x: np.ndarray) -> bytes:
    """Quantize float32 audio in [-1, 1] to little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(x, dtype=np.float32).ravel(), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def opus_status() -> tuple[bool, str, str | None]:
    """Check whether ``ffmpeg`` with the Opus encoder capability (``libopus``) is available."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False, "ffmpeg not found", None
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-codecs"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"ffmpeg check failed: {type(e).__name__}", None
    if proc.returncode != 0:
        return False, f"ffmpeg exited {proc.returncode}", None
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] != "opus":
            continue
        if "E" not in parts[0]:
            continue
        if "(encoders:" in line:
            enc_part = line.split("(encoders:", 1)[1].split(")", 1)[0].split()
            if "libopus" not in enc_part:
                return False, "ffmpeg lacks libopus encoder", None
        return True, "available", ffmpeg
    return False, "ffmpeg lacks opus encoder", None


def phone_band_8k(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Band-limit to 300-3400 Hz and round-trip through 8 kHz."""
    arr = np.asarray(x, dtype=np.float32).ravel()
    if arr.size == 0:
        return arr
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    band = np.asarray(sosfilt(sos, arr), dtype=np.float32)
    narrow = soxr.resample(band, sr, 8000)
    back = np.asarray(soxr.resample(narrow, 8000, sr), dtype=np.float32)
    if back.size >= arr.size:
        back = back[: arr.size]
    else:
        back = np.pad(back, (0, arr.size - back.size))
    return np.clip(back, -1.0, 1.0).astype(np.float32, copy=False)


def phone_opus(
    x: np.ndarray,
    sr: int = SR,
    *,
    bitrate: str = "24k",
    ffmpeg_bin: str | None = None,
) -> np.ndarray:
    """Band-limit, 8 kHz round-trip, then encode/decode Opus via ffmpeg."""
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError(f"sample rate must be a positive integer, got {sr!r}")
    if not _BITRATE_RE.fullmatch(bitrate):
        raise ValueError(f"invalid Opus bitrate: {bitrate!r}")
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found")
    base = phone_band_8k(x, sr=sr)
    if base.size == 0:
        return base
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        wav_in = tdir / "in.wav"
        ogg = tdir / "mid.ogg"
        wav_out = tdir / "out.wav"
        sf.write(wav_in, base, sr, subtype="PCM_16")
        enc = subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_in), "-c:a", "libopus", "-b:a", bitrate, str(ogg)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if enc.returncode != 0:
            raise RuntimeError(f"ffmpeg opus encode failed (exit {enc.returncode}): {enc.stderr.strip()}")
        dec = subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(ogg), "-ar", str(sr), "-ac", "1", str(wav_out)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if dec.returncode != 0:
            raise RuntimeError(f"ffmpeg opus decode failed (exit {dec.returncode}): {dec.stderr.strip()}")
        out = read_16k(wav_out)
    if out.size >= base.size:
        out = out[: base.size]
    else:
        out = np.pad(out, (0, base.size - out.size))
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def degrade_clip(
    slice_name: str,
    x: np.ndarray,
    *,
    noise_pool: list[np.ndarray],
    rng: np.random.Generator,
    ffmpeg_bin: str | None = None,
) -> np.ndarray | None:
    """Apply the degradation for ``slice_name``. Returns None when a crop cannot reach its full length."""
    if slice_name == "whole":
        return np.asarray(x, dtype=np.float32)
    if slice_name.startswith("crop_") and slice_name.endswith("s"):
        seconds = float(slice_name[5:-1])
        cropped = speech_only_crop(x, seconds, sr=SR)
        if cropped.size < int(round(seconds * SR)):
            return None
        return cropped
    if slice_name == "phone_band_8k":
        return phone_band_8k(x, sr=SR)
    if slice_name == "phone_opus":
        return phone_opus(x, sr=SR, ffmpeg_bin=ffmpeg_bin)
    return augment.apply(slice_name, np.asarray(x, dtype=np.float32), noise_pool, rng)
