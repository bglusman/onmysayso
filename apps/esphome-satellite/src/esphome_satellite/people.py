"""Enrolling the voices of a room and telling them apart. The recordings and the profiles stay on this computer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from esphome_satellite.config import People
from librarian_client.settings import ConfigError
from librarian_voice.speakerid.embedders import load_embedder
from librarian_voice.speakerid.picker import Embed, VoicePicker, learn
from librarian_voice.speakerid.policy import Policy, ProfileStore, Role
from librarian_voice.speakerid.windows import MODEL_RATE


def _embedder(model: str) -> Embed:
    try:
        return load_embedder(model)
    except Exception as e:
        raise ConfigError(f"cannot load the voice model {model!r} ({type(e).__name__})") from e


def _store(path: Path) -> ProfileStore:
    try:
        return ProfileStore.load(path)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"cannot read the voice profiles at {path} ({type(e).__name__})") from e


def load_picker(people: People) -> VoicePicker:
    try:
        return VoicePicker(_embedder(people.model), _store(people.profiles), people.accounts, people.unknown,
                           policy=Policy(threshold=people.threshold, margin=people.margin), keep_s=people.keep_s,
                           short_s=people.short_s, short_threshold=people.short_threshold)
    except ValueError as e:
        raise ConfigError(f"[people] {e}") from e


def read(path: Path) -> np.ndarray:
    try:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as e:
        raise ConfigError(f"cannot read the recording {path}: {e}") from e
    mono = x.mean(axis=1)
    return mono if rate == MODEL_RATE else np.asarray(soxr.resample(mono, rate, MODEL_RATE), dtype=np.float32)


def learn_voice(people: People, name: str, role: str, files: list[Path]) -> str:
    store = _store(people.profiles) if people.profiles.exists() else ProfileStore()
    try:
        seconds = learn(store, name, Role(role), [read(f) for f in files], _embedder(people.model))
        store.save(people.profiles)
    except ValueError as e:
        raise ConfigError(str(e)) from e
    people.profiles.chmod(0o600)
    return f"learned {name!r} ({role}) from {seconds:.0f} s of speech" + ("" if seconds >= 30 else ": 30 s or more works much better")


def who(people: People, files: list[Path]) -> list[str]:
    embed, store = _embedder(people.model), _store(people.profiles)
    out = []
    for f in files:
        scores = sorted(store.scores(embed(read(f))).items(), key=lambda kv: -kv[1])
        out.append(f"{f.name}: " + ", ".join(f"{n} {s:.2f}" for n, s in scores))
    return out
