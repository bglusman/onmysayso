"""Enrolling the voices of a room and telling them apart. The recordings and the profiles stay on this computer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from esphome_satellite.config import People
from librarian_client.settings import ConfigError
from librarian_voice.speakerid.embedders import load_embedder
from librarian_voice.speakerid.introduce import Introductions
from librarian_voice.speakerid.picker import Embed, SavedVoices, VoicePicker, learn
from librarian_voice.speakerid.policy import Policy, ProfileStore, Role, changing
from librarian_voice.speakerid.windows import MODEL_RATE
from librarian_voice.transport import Brain


def _embedder(model: str) -> Embed:
    try:
        return load_embedder(model)
    except Exception as e:
        raise ConfigError(f"cannot load the voice model {model!r} ({type(e).__name__})") from e


def _store(path: Path) -> ProfileStore:
    try:
        return ProfileStore.load(path)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"[people] cannot read the voice profiles at {path} ({type(e).__name__})") from e


def _maker(people: People, embed: Embed) -> Callable[[ProfileStore, dict[str, str]], VoicePicker]:
    def picker(store: ProfileStore, accounts: dict[str, str]) -> VoicePicker:
        return VoicePicker(embed, store, accounts, people.unknown, policy=Policy(threshold=people.threshold, margin=people.margin),
                           keep_s=people.keep_s, short_s=people.short_s, short_threshold=people.short_threshold)
    return picker


def _all_enrolled(people: People) -> None:
    """Somebody in ``accounts`` without a voice is a mistake at the start. While a device runs, they are only not recognized."""
    missing = sorted(set(people.accounts) - set(_store(people.profiles).roles))
    if missing:
        raise ConfigError(f"[people] no enrolled voice for: {', '.join(missing)}")


def load_picker(people: People) -> SavedVoices:
    _all_enrolled(people)
    embed = _embedder(people.model)
    return SavedVoices(people.profiles, people.accounts, people.unknown, _maker(people, embed))


def introductions(people: People, brain: Brain | None) -> Introductions:
    """The picker and the brain of a device where somebody new can be introduced."""
    _all_enrolled(people)
    embed = _embedder(people.model)
    try:
        return Introductions(brain, embed, people.profiles, people.accounts, people.newcomers, people.unknown, _maker(people, embed),
                             children=people.children, still_learning=people.still_learning, private_phrases=people.private_phrases)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"[people] {e}") from e


def read(path: Path) -> np.ndarray:
    try:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as e:
        raise ConfigError(f"cannot read the recording {path}: {e}") from e
    mono = x.mean(axis=1)
    return mono if rate == MODEL_RATE else np.asarray(soxr.resample(mono, rate, MODEL_RATE), dtype=np.float32)


def learn_voice(people: People, name: str, role: str, files: list[Path]) -> str:
    new = ProfileStore()
    try:
        seconds = learn(new, name, Role(role), [read(f) for f in files], _embedder(people.model))
        with changing(people.profiles) as store:  # a satellite may be running and learning voices, too
            store.replace(name, new)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"cannot learn this voice: {e}") from e
    return f"learned {name!r} ({role}) from {seconds:.0f} s of speech" + ("" if seconds >= 30 else ": 30 s or more works much better")


def who(people: People, files: list[Path]) -> list[str]:
    embed, store = _embedder(people.model), _store(people.profiles)
    out = []
    for f in files:
        scores = sorted(store.scores(embed(read(f))).items(), key=lambda kv: -kv[1])
        out.append(f"{f.name}: " + ", ".join(f"{n} {s:.2f}" for n, s in scores))
    return out
