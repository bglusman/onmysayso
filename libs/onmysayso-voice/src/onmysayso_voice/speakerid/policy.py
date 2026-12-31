"""Profiles and the fail-closed identity decision (pure numpy)."""

from __future__ import annotations

import enum
import fcntl
import os
import tempfile
import zipfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np


class Role(enum.Enum):
    CHILD = "child"
    TEEN = "teen"
    ADULT = "adult"


class VoiceChannel(enum.StrEnum):
    """Where a voice print was learned and compared: house microphones stay separate from phone/call audio."""

    HOUSE = "house"
    CALL = "call"


class Tier(enum.IntEnum):
    """What the resolved speaker may see. RESTRICTED is also what uncertain identity gets."""

    RESTRICTED = 0
    TEEN = 1
    ADULT = 2


ROLE_TIER = {Role.CHILD: Tier.RESTRICTED, Role.TEEN: Tier.TEEN, Role.ADULT: Tier.ADULT}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / (np.linalg.norm(v) + 1e-12)


class _EnvThresholds(TypedDict, total=False):
    """The ``Policy`` fields the environment may set."""

    threshold: float
    margin: float
    min_seconds: float
    short_seconds: float
    short_bonus: float


@dataclass(frozen=True)
class Policy:
    """Per-embedder thresholds (cosine scales differ per model; never share them).

    ``threshold``: best score must reach it. ``margin``: every profile within ``margin`` of the best is a plausible
    speaker, and the lowest tier among them wins. Clips shorter than ``min_seconds`` (default 1 s) never resolve above
    RESTRICTED; clips shorter than ``short_seconds`` need ``short_bonus`` more score.
    """

    threshold: float = 0.5
    margin: float = 0.05
    min_seconds: float = 1.0  # a clip shorter than this never resolves above RESTRICTED (so is never adult_pure)
    short_seconds: float = 2.0
    short_bonus: float = 0.0
    # Two same-tier adults inside the margin are "an adult, name unknown". That is a confident-sounding result for a
    # guest or an unenrolled child who merely sounds like both, so it resolves to RESTRICTED unless this is set.
    allow_unlabelled_adult: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Policy":
        """The ONE place the thresholds are read, for the STT-side step and the shim alike: SHIM_IDENTITY_THRESHOLD,
        SHIM_IDENTITY_MARGIN, SHIM_IDENTITY_MIN_SECONDS, SHIM_IDENTITY_SHORT_SECONDS, SHIM_IDENTITY_SHORT_BONUS. A value that
        is not a finite number is an error (a NaN threshold would make every comparison false)."""
        import math
        import os
        e = os.environ if env is None else env
        kw: _EnvThresholds = {}
        for key, name in (("threshold", "SHIM_IDENTITY_THRESHOLD"), ("margin", "SHIM_IDENTITY_MARGIN"),
                          ("min_seconds", "SHIM_IDENTITY_MIN_SECONDS"), ("short_seconds", "SHIM_IDENTITY_SHORT_SECONDS"),
                          ("short_bonus", "SHIM_IDENTITY_SHORT_BONUS")):
            if e.get(name):
                try:
                    v = float(e[name])
                except ValueError:
                    raise ValueError(f"{name} must be a number, got {e[name]!r}") from None
                if not math.isfinite(v) or v < 0:
                    raise ValueError(f"{name} must be a finite number >= 0, got {e[name]!r}")
                kw[key] = v
        return cls(**kw)

    def threshold_for(self, seconds: float) -> float:
        return self.threshold + (self.short_bonus if seconds < self.short_seconds else 0.0)


@dataclass(frozen=True)
class WindowEvidence:
    """One analysed window of the clip: its score against every profile, loudness, and length (never the audio)."""

    scores: tuple[tuple[str, float], ...]
    rms: float
    seconds: float
    snr_db: float = 0.0  # window level over the clip's quietest frames; 0 when unknown (counts as noisy)

    def score(self, name: str) -> float | None:
        return dict(self.scores).get(name)


@dataclass(frozen=True)
class Evidence:
    """What the windowed analysis saw. ``adult_pure``: every speech window cleared the adult threshold with a margin
    over the best other profile, all for the same adult."""

    windows: tuple[WindowEvidence, ...] = ()
    adult_pure: bool = False


@dataclass(frozen=True)
class Decision:
    label: str | None  # best-matching profile when accepted, else None ("unknown")
    tier: Tier
    confidence: float  # best raw score (0 with no profiles)
    margin_to_next: float
    reason: str  # ok | no_profiles | too_short | below_threshold | ambiguous_lower_tier | ambiguous_same_tier | no_audio | no_evidence | bad_scores
    plausible: tuple[str, ...] = ()
    evidence: Evidence | None = None

    @property
    def restricted(self) -> bool:
        return self.tier == Tier.RESTRICTED

    @classmethod
    def fail_closed(cls, reason: str) -> "Decision":
        return cls(None, Tier.RESTRICTED, 0.0, 0.0, reason)


def assert_outside_git(path: Path) -> Path:
    """Voice-derived files must never land in a git checkout. Returns the resolved path."""
    p = Path(path).expanduser().resolve()
    for anc in (p, *p.parents):
        if (anc / ".git").exists():
            raise ValueError(f"refusing to write voice-derived data inside a git checkout: {p}")
    return p


MAX_PRINTS, MAX_PRACTICE_PRINTS = 8, 3  # per voice: learned on purpose, and from what somebody happened to say


@dataclass
class ProfileStore:
    """A few mean embeddings per voice: one for each time it was learned. ``roles`` maps profile name -> Role."""

    roles: dict[str, Role] = field(default_factory=dict[str, Role])
    _prints: dict[str, list[tuple[np.ndarray, bool, VoiceChannel]]] = field(default_factory=dict[str, list[tuple[np.ndarray, bool, VoiceChannel]]])  # (mean, from practice, channel), newest last

    def enroll(self, name: str, role: Role, embeddings: list[np.ndarray], *, add: bool = False, practice: bool = False,
               channel: VoiceChannel = VoiceChannel.HOUSE) -> None:
        """``add``: beside what is known of this voice (another microphone makes it sound different), not in its place.
        ``practice``: learned from what they happened to say. Such a print never pushes out one that was learned on purpose.
        ``channel``: where the voice was heard (``HOUSE`` or ``CALL``). Limits apply per channel so call prints never push out house prints."""
        if not embeddings:
            raise ValueError("enrolment needs at least one embedding")
        self.roles[name] = role
        existing = self._prints.get(name, [])
        others = [p for p in existing if p[2] is not channel]
        same = [p for p in existing if p[2] is channel] if add else []
        same.append((_unit(np.mean([_unit(e) for e in embeddings], axis=0)), practice, channel))
        kept = [*[p for p in same if not p[1]][-MAX_PRINTS:], *[p for p in same if p[1]][-MAX_PRACTICE_PRINTS:]]
        self._prints[name] = [*others, *kept]

    def forget(self, name: str) -> None:
        del self.roles[name], self._prints[name]

    def replace(self, name: str, other: ProfileStore) -> None:
        """What ``other`` knows of this voice, in place of what is known here."""
        self.roles[name], self._prints[name] = other.roles[name], list(other._prints[name])

    def prints_for(self, name: str, channel: VoiceChannel = VoiceChannel.HOUSE) -> list[tuple[np.ndarray, bool, VoiceChannel]]:
        """Prints compared for ``name`` on ``channel``.
        On ``HOUSE``, only ``HOUSE`` prints are ever used.
        On ``CALL``, ``CALL`` prints are used once any exist for ``name``; otherwise ``HOUSE`` prints are reused."""
        prints = self._prints.get(name, [])
        ch_prints = [p for p in prints if p[2] is channel]
        if ch_prints or channel is VoiceChannel.HOUSE:
            return ch_prints
        return [p for p in prints if p[2] is VoiceChannel.HOUSE]

    def scores(self, emb: np.ndarray, *, channel: VoiceChannel = VoiceChannel.HOUSE) -> dict[str, float]:
        out: dict[str, float] = {}
        for n in self._prints:
            prints = self.prints_for(n, channel)
            if prints:
                out[n] = max(cosine(c, emb) for c, _, _ in prints)
        return out

    def save(self, path: Path) -> None:
        """In one step: whoever reads it meanwhile gets the old file or the new one. Readable by this user only."""
        p = assert_outside_git(path)
        if p.suffix != ".npz":  # np.savez would append it silently and load() would then miss the file
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [(n, c, practice, channel) for n in sorted(self._prints) for c, practice, channel in self._prints[n]]
        fd, name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}-", suffix=".npz")  # made with mode 0600
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, names=np.array([n for n, _, _, _ in rows]), roles=np.array([self.roles[n].value for n, _, _, _ in rows]),
                         vecs=np.stack([c for _, c, _, _ in rows]) if rows else np.zeros((0, 1)),
                         practice=np.array([x for _, _, x, _ in rows], dtype=bool),
                         channels=np.array([ch.value for _, _, _, ch in rows]))
            os.replace(name, p)
        finally:
            Path(name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "ProfileStore":
        """ValueError or KeyError: not a voice file, or a damaged one."""
        s = cls()
        try:
            with np.load(Path(path).expanduser(), allow_pickle=False) as z:
                practice = z["practice"] if "practice" in z.files else np.zeros(len(z["names"]), dtype=bool)
                channels = z["channels"] if "channels" in z.files else np.full(len(z["names"]), VoiceChannel.HOUSE.value)
                for n, r, v, x, ch in zip(z["names"], z["roles"], z["vecs"], practice, channels, strict=True):
                    s.roles[str(n)] = Role(str(r))
                    s._prints.setdefault(str(n), []).append((v, bool(x), VoiceChannel(str(ch))))
        except (zipfile.BadZipFile, EOFError) as e:
            raise ValueError("the voice file is damaged") from e
        return s


@contextmanager
def changing(path: Path) -> Generator[ProfileStore]:
    """The voices as they are saved now, saved again at the end: no other program, device or thread changes them meanwhile. Compute the
    embeddings before. A missing file is an empty one."""
    p = assert_outside_git(path)
    if p.suffix != ".npz":  # as ``save`` names it
        p = p.with_name(p.name + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_name(p.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = ProfileStore.load(p) if p.exists() else ProfileStore()
        yield store
        store.save(p)


def decide(scores: dict[str, float], roles: dict[str, Role], seconds: float, policy: Policy) -> Decision:
    """Resolve scores to a viewer tier. Any doubt yields RESTRICTED (most restrictive plausible viewer)."""
    if not scores:
        return Decision.fail_closed("no_profiles")
    if not all(np.isfinite(s) for s in scores.values()) or not np.isfinite(seconds):
        return Decision.fail_closed("bad_scores")
    if any(n not in roles for n in scores):
        return Decision.fail_closed("unknown_profile_role")
    if seconds <= 0:
        return Decision.fail_closed("no_audio")
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best, top = ranked[0]
    nxt = ranked[1][1] if len(ranked) > 1 else -1.0
    gap = top - nxt if len(ranked) > 1 else 1.0
    if seconds < policy.min_seconds:
        return Decision(None, Tier.RESTRICTED, top, gap, "too_short")
    if top < policy.threshold_for(seconds):
        return Decision(None, Tier.RESTRICTED, top, gap, "below_threshold")
    plausible = tuple(n for n, s in ranked if top - s <= policy.margin)
    tier = min(ROLE_TIER[roles[n]] for n in plausible)
    if tier < ROLE_TIER[roles[best]]:
        return Decision(None, tier, top, gap, "ambiguous_lower_tier", plausible)
    if len(plausible) > 1 and tier == Tier.ADULT and not policy.allow_unlabelled_adult:
        # "an adult, I don't know which" is how a guest or a visiting child scoring near two adults would pass
        return Decision(None, Tier.RESTRICTED, top, gap, "ambiguous_adult_unlabelled", plausible)
    if len(plausible) > 1:  # several same-tier profiles are plausible: the tier is safe, the person is not known
        return Decision(None, tier, top, gap, "ambiguous_same_tier", plausible)
    return Decision(best, tier, top, gap, "ok", plausible)
