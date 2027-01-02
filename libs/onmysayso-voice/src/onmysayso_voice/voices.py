"""Per-user response voices, voice packs and clone-reference preparation (pure: numpy + soxr, no models).

A voice book is a TOML file (the app passes its own, e.g. the demo's ``voices.toml``)::

    [default]                    # the household voice; unknown or uncertain speakers get this
    backend = "chatterbox-turbo"

    [users.robin]
    backend = "qwen3-tts-1.7b"
    voice = "aiden"
    style = "warm"

    [users.guest]
    pack = "butler"     # voices/<pack>/profile.toml (+ reference.wav), see README "Voice packs"

Profile keys: backend, voice, reference (wav path, relative to the file that names it), reference_text,
style, exaggeration, fx, model, personal_use.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_voice.hosted_tts import HOSTED_TTS

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_PACKS = HERE / "voices"  # built-in voice packs ship with this lib (profile.toml only)

# These are the user-facing local voices; ElevenLabs/OpenAI/Gemini are supported
# but never the default. Kokoro is NOT user-facing (hidden emergency fallback only, see backends.py).
LOCAL_CHOICES = ("chatterbox-turbo", "chatterbox", "qwen3-tts-1.7b", "qwen3-tts", "ming", "breeze-tts-2")
HOSTED_CHOICES = HOSTED_TTS
USER_CHOICES = LOCAL_CHOICES + HOSTED_CHOICES
PERSONAL_USE_ONLY = frozenset({"breeze-tts-2"})  # BreezeBlue research / non-commercial licence

# Reference-audio cloning (verified 2026-12-08 against mlx-audio 0.6.9 sources and model cards). Qwen3-TTS clones only with its Base checkpoint;
# backends.py switches repos when a reference is given. Ming and Breeze need the exact transcript.
CLONE_CAPABLE = frozenset({"chatterbox-turbo", "chatterbox", "qwen3-tts-1.7b", "qwen3-tts", "ming", "breeze-tts-2"})
NEEDS_REF_TEXT = frozenset({"ming", "breeze-tts-2"})
REF_MIN_S, REF_WARN_S = 3.0, 5.0
REF_MAX_S = {"ming": 10.0}  # Ming card: 4-10 s works, much longer does not
REF_MAX_DEFAULT_S = 15.0    # Chatterbox conditions on at most 15 s (encoder) / 10 s (decoder)


@dataclass(frozen=True)
class VoiceProfile:
    backend: str = "chatterbox-turbo"
    voice: str | None = None
    reference: Path | None = None
    reference_text: str | None = None
    style: str | None = None
    exaggeration: float | None = None
    fx: str | None = None
    model: str | None = None
    personal_use: bool = False

    def validate(self) -> VoiceProfile:
        if self.backend not in USER_CHOICES:
            raise ValueError(f"voice backend {self.backend!r} is not offered; choose from {list(USER_CHOICES)}")
        if self.backend in PERSONAL_USE_ONLY and not self.personal_use:
            raise ValueError(f"{self.backend} is licensed for personal, non-commercial use only: "
                             "opt in with personal_use = true (or --personal-use)")
        if self.reference is not None:
            if self.backend in HOSTED_CHOICES:
                raise ValueError(f"refusing to send a reference voice to hosted {self.backend}; "
                                 "cloning is local only")
            if self.backend not in CLONE_CAPABLE:
                raise ValueError(f"{self.backend} cannot clone from reference audio")
        return self

    @property
    def is_clone(self) -> bool:
        return self.reference is not None


_KEYS = {f.name for f in fields(VoiceProfile)}


def profile_from_dict(d: dict[str, Any], base_dir: Path) -> VoiceProfile:
    unknown = set(d) - _KEYS - {"pack"}
    if unknown:
        raise ValueError(f"unknown voice profile keys: {sorted(unknown)}")
    kw = {k: v for k, v in d.items() if k in _KEYS}
    if kw.get("reference"):
        ref = Path(kw["reference"]).expanduser()
        kw["reference"] = ref if ref.is_absolute() else (base_dir / ref)
    return VoiceProfile(**kw)


def load_pack(name: str, packs_dir: Path = DEFAULT_PACKS) -> VoiceProfile:
    """voices/<name>/profile.toml (+ reference.wav, picked up when the profile names no reference)."""
    d = packs_dir / name
    spec = d / "profile.toml"
    if not spec.exists():
        raise FileNotFoundError(f"voice pack {name!r}: {spec} not found")
    data = tomllib.loads(spec.read_text())
    if "reference" not in data and (d / "reference.wav").exists():
        data["reference"] = "reference.wav"  # a dropped-in clip replaces the pack's preset voice
        data.pop("voice", None)
        if data.get("backend", "").startswith("qwen3-tts"):
            data.pop("style", None)  # Qwen3 clones with its Base checkpoint, which has no instruct
    if "reference_text" not in data and (d / "reference.txt").exists():
        data["reference_text"] = (d / "reference.txt").read_text().strip()
    return profile_from_dict(data, d)


@dataclass
class VoiceBook:
    default: VoiceProfile
    users: dict[str, VoiceProfile]

    def select(self, user: str | None, confidence: float | None = None, threshold: float = 0.7) -> VoiceProfile:
        """The profile for a speaker. Unknown users, or a speaker-ID match under ``threshold``, get the default."""
        if not user or (confidence is not None and confidence < threshold):
            return self.default
        key = user.strip().lower()
        if key not in self.users:
            log.info("no voice profile for %r; using the household default", user)
            return self.default
        return self.users[key]


def _resolve(d: dict[str, Any], base_dir: Path, packs_dir: Path) -> VoiceProfile:
    if "pack" in d:
        p = load_pack(d["pack"], packs_dir)
        over = profile_from_dict({k: v for k, v in d.items() if k != "pack"}, base_dir)
        return replace(p, **{k: getattr(over, k) for k in d if k != "pack"})
    return profile_from_dict(d, base_dir)


def load_book(path: Path | None = None, packs_dir: Path = DEFAULT_PACKS) -> VoiceBook:
    """Parse a voice book. A missing file gives the household default (Chatterbox Turbo) for everyone."""
    if path is None or not Path(path).exists():
        return VoiceBook(VoiceProfile(), {})
    path = Path(path)
    data = tomllib.loads(path.read_text())
    base = path.parent
    default = _resolve(data.get("default", {}), base, packs_dir).validate()
    users = {k.lower(): _resolve(v, base, packs_dir) for k, v in data.get("users", {}).items()}
    return VoiceBook(default, users)


# --------------------------------------------------------------------------------------- references

def trim_silence(x: np.ndarray, sr: int, thresh_db: float = -40.0, pad_s: float = 0.1) -> np.ndarray:
    """Drop leading and trailing frames quieter than ``thresh_db`` relative to the clip peak."""
    if not len(x):
        return x
    frame = max(1, int(0.02 * sr))
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms / (np.max(np.abs(x)) + 1e-12)) > thresh_db)[0]
    if not len(loud):
        return x[:0]
    pad = int(pad_s * sr)
    return x[max(0, loud[0] * frame - pad): min(len(x), (loud[-1] + 1) * frame + pad)]


def prepare_reference(x: np.ndarray, sr: int, target_sr: int, backend: str = "") -> tuple[np.ndarray, list[str]]:
    """Mono, resample, trim silence, peak-normalise to -1 dBFS and length-check a clone reference.

    Returns (audio at target_sr, warnings). Raises ValueError when under REF_MIN_S of speech remains.
    """
    import soxr
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != target_sr:
        x = soxr.resample(x, sr, target_sr).astype(np.float32)
    x = trim_silence(x, target_sr)
    dur = len(x) / target_sr
    warnings: list[str] = []
    if dur < REF_MIN_S:
        raise ValueError(f"reference is {dur:.1f} s after trimming silence; need at least {REF_MIN_S:.0f} s "
                         f"(about 10 s of clean speech is best)")
    if dur < REF_WARN_S:
        warnings.append(f"reference is only {dur:.1f} s; clones are noticeably weaker under ~5 s (aim for ~10 s)")
    cap = REF_MAX_S.get(backend, REF_MAX_DEFAULT_S)
    if dur > cap:
        warnings.append(f"reference is {dur:.1f} s; using the first {cap:.0f} s for {backend or 'this model'}")
        x = x[: int(cap * target_sr)]
    peak = float(np.max(np.abs(x)))
    if peak > 0:
        x = x * (10 ** (-1 / 20) / peak)
    return x.astype(np.float32), warnings
