"""Profiles and the fail-closed identity decision (pure numpy)."""

from __future__ import annotations

import enum
import fcntl
import os
import tempfile
import zipfile
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np


class Role(enum.Enum):
    CHILD = "child"
    TEEN = "teen"
    ADULT = "adult"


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
MAX_CLIPS, MAX_PRACTICE_CLIPS = 32, 8  # individual clip embeddings kept per voice for collision checks
COLLISION_APART_MIN = 0.1  # matches introduce.APART_MIN: how much more a voice must match itself than another
COLLISION_CLOSE_RATE = 0.10  # >=10% of clips confused in either direction (1 stray clip in 32 is 3.1%)


def unclear_pair(
    voice: str,
    scores: Mapping[str, float],
    close_pairs: Mapping[str, Collection[str]],
    margin: float,
) -> tuple[str, ...]:
    """Return sorted names (including ``voice``) when ``voice`` is not clearly ahead of a close look-alike
    (requires at least ``2 * margin`` lead). Returns ``()`` when ``voice`` is clear of every close pair."""
    others = close_pairs.get(voice)
    if not others:
        return ()
    own = scores.get(voice, -1.0)
    hits = [o for o in others if own - scores.get(o, -1.0) < 2 * margin]
    if not hits:
        return ()
    return tuple(sorted((voice, *hits)))


@dataclass(frozen=True)
class VoiceCollision:
    """How closely two saved voices overlap across their stored clips at the active policy limits."""

    a: str
    b: str
    kind: str  # "close" | "indistinguishable"
    a_as_b: float  # fraction of a's clips taken for or within margin of b
    b_as_a: float  # fraction of b's clips taken for or within margin of a
    min_gap: float  # min(own - cross) across both voices


@dataclass
class ProfileStore:
    """A few mean embeddings per voice: one for each time it was learned. ``roles`` maps profile name -> Role."""

    roles: dict[str, Role] = field(default_factory=dict[str, Role])
    _prints: dict[str, list[tuple[np.ndarray, bool]]] = field(default_factory=dict[str, list[tuple[np.ndarray, bool]]])  # (mean, from practice), the newest last
    _clips: dict[str, list[tuple[np.ndarray, bool, int]]] = field(default_factory=dict[str, list[tuple[np.ndarray, bool, int]]])  # (vec, practice, group_id)
    _next_group: int = 0

    def enroll(self, name: str, role: Role, embeddings: list[np.ndarray], *, add: bool = False, practice: bool = False) -> None:
        """``add``: beside what is known of this voice (another microphone makes it sound different), not in its place.
        ``practice``: learned from what they happened to say. Such a print never pushes out one that was learned on purpose."""
        if not embeddings:
            raise ValueError("enrolment needs at least one embedding")
        self.roles[name] = role
        normed = [_unit(e) for e in embeddings]
        group_id = self._next_group
        self._next_group += 1
        prints = [*(self._prints.get(name, []) if add else []), (_unit(np.mean(normed, axis=0)), practice)]
        self._prints[name] = [*[p for p in prints if not p[1]][-MAX_PRINTS:], *[p for p in prints if p[1]][-MAX_PRACTICE_PRINTS:]]
        clips = [*(self._clips.get(name, []) if add else []), *((e, practice, group_id) for e in normed)]
        self._clips[name] = [*[c for c in clips if not c[1]][-MAX_CLIPS:], *[c for c in clips if c[1]][-MAX_PRACTICE_CLIPS:]]

    def forget(self, name: str) -> None:
        del self.roles[name], self._prints[name]
        self._clips.pop(name, None)

    def replace(self, name: str, other: ProfileStore) -> None:
        """What ``other`` knows of this voice, in place of what is known here."""
        self.roles[name], self._prints[name] = other.roles[name], list(other._prints[name])
        if name in other._clips:
            remap: dict[int, int] = {}
            new_clips: list[tuple[np.ndarray, bool, int]] = []
            for e, practice, gid in other._clips[name]:
                if gid not in remap:
                    remap[gid] = self._next_group
                    self._next_group += 1
                new_clips.append((e, practice, remap[gid]))
            self._clips[name] = new_clips
        else:
            self._clips.pop(name, None)

    def clips_of(self, name: str) -> list[np.ndarray]:
        """Individual stored clip embeddings for ``name``, falling back to its mean prints for older files."""
        stored = [c for c, _, _ in self._clips.get(name, ())]
        return stored or [c for c, _ in self._prints.get(name, ())]

    def clip_groups_of(self, name: str) -> list[list[np.ndarray]]:
        """Stored clip embeddings for ``name`` grouped by enrolment/microphone print."""
        groups: dict[int, list[np.ndarray]] = {}
        for c, _, gid in self._clips.get(name, ()):
            groups.setdefault(gid, []).append(c)
        if groups:
            return list(groups.values())
        return [[c] for c, _ in self._prints.get(name, ())]

    def prints_of(self, name: str) -> list[np.ndarray]:
        """Stored mean embeddings for ``name``."""
        return [c for c, _ in self._prints.get(name, ())]

    def scores(self, emb: np.ndarray) -> dict[str, float]:
        return {n: max(cosine(c, emb) for c, _ in prints) for n, prints in self._prints.items()}

    def save(self, path: Path) -> None:
        """In one step: whoever reads it meanwhile gets the old file or the new one. Readable by this user only."""
        p = assert_outside_git(path)
        if p.suffix != ".npz":  # np.savez would append it silently and load() would then miss the file
            p = p.with_name(p.name + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [(n, c, practice) for n in sorted(self._prints) for c, practice in self._prints[n]]
        clip_rows = [(n, c, practice, gid) for n in sorted(self._clips) for c, practice, gid in self._clips[n]]
        fd, name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}-", suffix=".npz")  # made with mode 0600
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, names=np.array([n for n, _, _ in rows]), roles=np.array([self.roles[n].value for n, _, _ in rows]),
                         vecs=np.stack([c for _, c, _ in rows]) if rows else np.zeros((0, 1)), practice=np.array([x for _, _, x in rows], dtype=bool),
                         clip_names=np.array([n for n, _, _, _ in clip_rows]),
                         clip_vecs=np.stack([c for _, c, _, _ in clip_rows]) if clip_rows else np.zeros((0, 1)),
                         clip_practice=np.array([x for _, _, x, _ in clip_rows], dtype=bool),
                         clip_groups=np.array([g for _, _, _, g in clip_rows], dtype=np.int64))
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
                for n, r, v, x in zip(z["names"], z["roles"], z["vecs"], practice, strict=True):
                    s.roles[str(n)] = Role(str(r))
                    s._prints.setdefault(str(n), []).append((v, bool(x)))
                if "clip_names" in z.files and "clip_vecs" in z.files:
                    clip_practice = z["clip_practice"] if "clip_practice" in z.files else np.zeros(len(z["clip_names"]), dtype=bool)
                    clip_groups = z["clip_groups"] if "clip_groups" in z.files else np.zeros(len(z["clip_names"]), dtype=np.int64)
                    for n, v, x, g in zip(z["clip_names"], z["clip_vecs"], clip_practice, clip_groups, strict=True):
                        if str(n) in s._prints:
                            gid = int(g)
                            s._clips.setdefault(str(n), []).append((v, bool(x), gid))
                            s._next_group = max(s._next_group, gid + 1)
        except (zipfile.BadZipFile, EOFError) as e:
            raise ValueError("the voice file is damaged") from e
        return s


def _best_own_score(e: np.ndarray, group_clips: list[np.ndarray], idx_in_group: int, other_group_means: list[np.ndarray],
                    fallback_prints: list[np.ndarray]) -> float:
    """Own score for clip ``e`` matching how ``ProfileStore.scores`` scores: best over per-print means
    (leave-one-out within ``e``'s own print/microphone group, plus the means of other prints)."""
    candidates = list(other_group_means)
    if len(group_clips) >= 2:
        candidates.append(_unit(np.mean(group_clips[:idx_in_group] + group_clips[idx_in_group + 1:], axis=0)))
    elif not candidates:
        candidates = list(fallback_prints)
    return max(cosine(c, e) for c in candidates)


def _clip_confusion(store: ProfileStore, src: str, dst: str, policy: Policy) -> tuple[float, float]:
    """Fraction of ``src``'s clips confused with ``dst`` (comparing own as best per-print, matching scoring),
    and mean ``own - cross`` gap."""
    groups = store.clip_groups_of(src)
    dst_prints = store.prints_of(dst)
    src_prints = store.prints_of(src)
    group_means = [_unit(np.mean(g, axis=0)) for g in groups]
    confused = 0
    total = 0
    gaps: list[float] = []
    for gi, gclips in enumerate(groups):
        other_means = [m for gj, m in enumerate(group_means) if gj != gi]
        for j, e in enumerate(gclips):
            cross = max(cosine(c, e) for c in dst_prints)
            own = _best_own_score(e, gclips, j, other_means, src_prints)
            gaps.append(own - cross)
            total += 1
            if cross >= policy.threshold and own - cross <= policy.margin:
                confused += 1
    return confused / max(1, total), float(np.mean(gaps))


def _compare_voices(store: ProfileStore, a: str, b: str, policy: Policy, *, apart_min: float = COLLISION_APART_MIN,
                    close_rate: float = COLLISION_CLOSE_RATE) -> VoiceCollision | None:
    """Compare two voices across their stored clips per print/microphone. Returns None when apart."""
    if a == b or not store.prints_of(a) or not store.prints_of(b):
        return None
    a_as_b, gap_a = _clip_confusion(store, a, b, policy)
    b_as_a, gap_b = _clip_confusion(store, b, a, policy)
    min_gap = min(gap_a, gap_b)
    confusion = max(a_as_b, b_as_a)
    if confusion >= 0.5 or (confusion >= close_rate and min_gap < apart_min):
        kind = "indistinguishable"
    elif confusion >= close_rate:
        kind = "close"
    else:
        return None
    first, second = (a, b) if a < b else (b, a)
    first_rate, second_rate = (a_as_b, b_as_a) if a < b else (b_as_a, a_as_b)
    return VoiceCollision(first, second, kind, first_rate, second_rate, min_gap)


def find_collisions(store: ProfileStore, policy: Policy, *, names: Collection[str] | None = None,
                    apart_min: float = COLLISION_APART_MIN) -> list[VoiceCollision]:
    """All close or indistinguishable pairs in ``store`` (restricted to ``names`` when given)."""
    chosen = sorted(n for n in store.roles if (names is None or n in names) and store.prints_of(n))
    out: list[VoiceCollision] = []
    for i, a in enumerate(chosen):
        for b in chosen[i + 1:]:
            if (col := _compare_voices(store, a, b, policy, apart_min=apart_min)) is not None:
                out.append(col)
    out.sort(key=lambda c: (c.kind != "indistinguishable", -max(c.a_as_b, c.b_as_a), c.min_gap, c.a, c.b))
    return out


def collisions_for(store: ProfileStore, name: str, policy: Policy, *, apart_min: float = COLLISION_APART_MIN) -> list[VoiceCollision]:
    """All close or indistinguishable pairs involving ``name``."""
    return [c for c in find_collisions(store, policy, apart_min=apart_min) if name in (c.a, c.b)]


def close_map(store: ProfileStore, policy: Policy, *, names: Collection[str] | None = None,
              apart_min: float = COLLISION_APART_MIN) -> dict[str, list[str]]:
    """Voice name -> sorted names of voices it is close to or indistinguishable from."""
    found: dict[str, set[str]] = {}
    for c in find_collisions(store, policy, names=names, apart_min=apart_min):
        found.setdefault(c.a, set()).add(c.b)
        found.setdefault(c.b, set()).add(c.a)
    return {n: sorted(others) for n, others in sorted(found.items())}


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
