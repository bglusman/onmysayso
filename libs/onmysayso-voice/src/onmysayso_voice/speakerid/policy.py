"""Profiles and the fail-closed identity decision (pure numpy)."""

from __future__ import annotations

import enum
import fcntl
import json
import logging
import os
import secrets
import tempfile
import zipfile
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

log = logging.getLogger(__name__)


class Role(enum.Enum):
    CHILD = "child"
    TEEN = "teen"
    ADULT = "adult"


VOICE_KINDS: tuple[Role, ...] = (Role.ADULT, Role.TEEN, Role.CHILD)
_VOICE_ACCOUNT_PREFIX = "voice-"


def voice_account(name: str, *, suffix: str | None = None) -> str:
    """Unique account name for a person introduced by voice without a pre-configured account."""
    tag = secrets.token_hex(4) if suffix is None else suffix
    return f"{_VOICE_ACCOUNT_PREFIX}{name.lower()}-{tag}"


@dataclass(frozen=True)
class _IntroducedVoice:
    """Metadata stored alongside a voice that was added aloud without a pre-configured account."""

    account: str
    day: str  # ISO date YYYY-MM-DD when added
    by: str  # lowercase voice name of the introducing adult
    at: float  # unix timestamp when saved


@dataclass(frozen=True)
class _RoleProtections:
    """What an introduction must do for a person of a given role (derived from ``ROLE_TIER``, no name branches)."""

    consent_by_introducer: bool  # introducer must consent instead of the newcomer
    confirm_by_introducer: bool  # introducer must confirm once before saving
    can_introduce: bool  # may introduce, change, or forget voices
    simple_questions: bool  # uses the shorter/simpler question set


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
_ROLE_PROTECTIONS: dict[Role, _RoleProtections] = {
    role: _RoleProtections(
        consent_by_introducer=ROLE_TIER[role] is Tier.RESTRICTED,
        confirm_by_introducer=ROLE_TIER[role] is not Tier.RESTRICTED,
        can_introduce=ROLE_TIER[role] is Tier.ADULT,
        simple_questions=ROLE_TIER[role] is Tier.RESTRICTED,
    )
    for role in VOICE_KINDS
}


def protections_for(role: Role) -> _RoleProtections:
    """Return the introduction protections for ``role`` (defaults to most restrictive if unexpected)."""
    return _ROLE_PROTECTIONS.get(
        role,
        _RoleProtections(consent_by_introducer=True, confirm_by_introducer=False, can_introduce=False, simple_questions=True),
    )


def parse_role_word(word: str) -> Role | None:
    """Exact lookup of a spoken role name (no fuzzy matching)."""
    low = word.strip().lower()
    return next((r for r in VOICE_KINDS if r.value == low), None)


def newcomer_cap(brain: object) -> Role | None:
    """The most a voice-introduced person counts as in this household, as the core said it; None when it did not."""
    word = getattr(brain, "voice_newcomer_most", None)
    return parse_role_word(word) if isinstance(word, str) else None


def counted_as(role: Role, most: Role | None) -> Role:
    """``role``, lowered to ``most``: the more protective of the two."""
    return role if most is None else min(role, most, key=ROLE_TIER.__getitem__)


def counted_roles(roles: Mapping[str, Role], introduced: Collection[str], most: Role | None) -> dict[str, Role]:
    """The kind each person counts as now: ``most`` limits those introduced by voice, and nobody else. The saved kind stays saved."""
    return {n: counted_as(r, most) if n in introduced else r for n, r in roles.items()}


def with_article(word: str) -> str:
    return f"an {word}" if word[:1].lower() in "aeiou" else f"a {word}"


def format_kind_choices(roles: Collection[Role] = VOICE_KINDS, *, joiner: str = "or") -> str:
    """Human-readable list of roles with articles, e.g. 'an adult, a teen or a child'."""
    items = [with_article(r.value) for r in roles]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {joiner} {items[-1]}"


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


def _made_for(mark: str, reads: str) -> bool:
    """Whether prints marked ``mark`` can be compared by the model ``reads``. Files from before marks were made by campplus."""
    return not reads or mark == reads or (not mark and reads.startswith("campplus/"))


def _padded(vecs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of different models in one table, and the length of each."""
    dims = np.array([len(v) for v in vecs], dtype=np.int64)
    table = np.zeros((len(vecs), int(dims.max()) if len(vecs) else 1))
    for i, v in enumerate(vecs):
        table[i, : len(v)] = v
    return table, dims


@dataclass
class ProfileStore:
    """A few mean embeddings per voice: one for each time it was learned. ``roles`` maps profile name -> Role."""

    roles: dict[str, Role] = field(default_factory=dict[str, Role])
    _prints: dict[str, list[tuple[np.ndarray, bool, VoiceChannel]]] = field(default_factory=dict[str, list[tuple[np.ndarray, bool, VoiceChannel]]])  # (mean, from practice, channel), newest last
    _clips: dict[str, list[tuple[np.ndarray, bool, int, VoiceChannel]]] = field(default_factory=dict[str, list[tuple[np.ndarray, bool, int, VoiceChannel]]])  # (vec, practice, group_id, channel)
    _next_group: int = 0
    introduced: dict[str, _IntroducedVoice] = field(default_factory=dict[str, _IntroducedVoice])
    added_counts: dict[str, int] = field(default_factory=dict[str, int])  # ISO date -> count of voice-introduced additions (kept after forget)
    reads: str = ""  # ``front_end`` of the model whose embeddings are compared here; "": not said, everything is taken
    made_with: dict[str, str] = field(default_factory=dict[str, str])  # name -> ``front_end`` their prints were made by
    # Prints and clips made for another model: never compared, kept in the file, gone when that person is learned again or forgotten.
    _aside: dict[str, tuple[list[tuple[np.ndarray, bool, VoiceChannel]], list[tuple[np.ndarray, bool, int, VoiceChannel]]]] = field(
        default_factory=dict[str, tuple[list[tuple[np.ndarray, bool, VoiceChannel]], list[tuple[np.ndarray, bool, int, VoiceChannel]]]])

    @property
    def ignored(self) -> tuple[str, ...]:
        """Whose saved voice was made for another model, so that they have to be learned again."""
        return tuple(sorted(self._aside))

    def enroll(self, name: str, role: Role, embeddings: list[np.ndarray], *, add: bool = False, practice: bool = False,
               channel: VoiceChannel = VoiceChannel.HOUSE) -> None:
        """``add``: beside what is known of this voice (another microphone makes it sound different), not in its place.
        ``practice``: learned from what they happened to say. Such a print never pushes out one that was learned on purpose.
        ``channel``: where the voice was heard (``HOUSE`` or ``CALL``). Limits apply per channel so call prints never push out house prints."""
        if not embeddings:
            raise ValueError("enrolment needs at least one embedding")
        self.roles[name] = role
        self._aside.pop(name, None)
        if self.reads:
            self.made_with[name] = self.reads
        elif not add:
            self.made_with.pop(name, None)
        normed = [_unit(e) for e in embeddings]
        group_id = self._next_group
        self._next_group += 1
        existing_prints = self._prints.get(name, [])
        other_prints = [p for p in existing_prints if p[2] is not channel]
        same_prints = [p for p in existing_prints if p[2] is channel] if add else []
        same_prints.append((_unit(np.mean(normed, axis=0)), practice, channel))
        kept_prints = [*[p for p in same_prints if not p[1]][-MAX_PRINTS:], *[p for p in same_prints if p[1]][-MAX_PRACTICE_PRINTS:]]
        self._prints[name] = [*other_prints, *kept_prints]
        existing_clips = self._clips.get(name, [])
        other_clips = [c for c in existing_clips if c[3] is not channel]
        same_clips = [c for c in existing_clips if c[3] is channel] if add else []
        same_clips.extend((e, practice, group_id, channel) for e in normed)
        kept_clips = [*[c for c in same_clips if not c[1]][-MAX_CLIPS:], *[c for c in same_clips if c[1]][-MAX_PRACTICE_CLIPS:]]
        self._clips[name] = [*other_clips, *kept_clips]

    def mark_introduced(self, name: str, *, by: str, day: str, at: float, account: str | None = None) -> None:
        """Record that ``name`` was added by voice without a pre-configured account, and count it toward ``day``."""
        if account is None:
            existing = {v.account for v in self.introduced.values()}
            acct = voice_account(name)
            while acct in existing:
                acct = voice_account(name)
        else:
            acct = account
        self.introduced[name] = _IntroducedVoice(account=acct, day=day, by=by, at=float(at))
        self.added_counts[day] = self.added_counts.get(day, 0) + 1
        # Keep only the latest 7 distinct days with exact per-day counts (never truncated at 64 entries).
        for old_day in sorted(self.added_counts)[:-7]:
            self.added_counts.pop(old_day, None)

    def unmark_added(self, day: str) -> None:
        """Roll back one voice-introduced addition counted on ``day`` (for canceled saves)."""
        count = self.added_counts.get(day, 0)
        if count <= 1:
            self.added_counts.pop(day, None)
        else:
            self.added_counts[day] = count - 1

    def added_on(self, day: str) -> int:
        """How many brand-new names were added by voice on ``day`` (survives restarts and forgetting)."""
        by_log = self.added_counts.get(day, 0)
        by_meta = sum(1 for v in self.introduced.values() if v.day == day)
        return max(by_log, by_meta)

    def forget(self, name: str) -> None:
        del self.roles[name], self._prints[name]
        self._clips.pop(name, None)
        self._aside.pop(name, None)
        self.made_with.pop(name, None)
        self.introduced.pop(name, None)

    def replace(self, name: str, other: ProfileStore) -> None:
        """What ``other`` knows of this voice, in place of what is known here."""
        self.roles[name], self._prints[name] = other.roles[name], list(other._prints[name])
        self._aside.pop(name, None)
        self.made_with.pop(name, None)
        if name in other._aside:
            self._aside[name] = other._aside[name]
        if name in other.made_with:
            self.made_with[name] = other.made_with[name]
        if name in other.introduced:
            self.introduced[name] = other.introduced[name]
        else:
            self.introduced.pop(name, None)
        if name in other._clips:
            remap: dict[int, int] = {}
            new_clips: list[tuple[np.ndarray, bool, int, VoiceChannel]] = []
            for e, practice, gid, ch in other._clips[name]:
                if gid not in remap:
                    remap[gid] = self._next_group
                    self._next_group += 1
                new_clips.append((e, practice, remap[gid], ch))
            self._clips[name] = new_clips
        else:
            self._clips.pop(name, None)

    def has_print_on(self, name: str, channel: VoiceChannel) -> bool:
        """Whether ``name`` has any stored print on ``channel`` (no cross-channel fallback)."""
        return any(p[2] is channel for p in self._prints.get(name, ()))

    def has_deliberate_on(self, name: str, channel: VoiceChannel) -> bool:
        """Whether ``name`` has a deliberate (non-practice) print on ``channel``."""
        return any(not p[1] and p[2] is channel for p in self._prints.get(name, ()))

    def prints_on(self, name: str, channel: VoiceChannel) -> list[tuple[np.ndarray, bool, VoiceChannel]]:
        """Prints actually stored for ``name`` on ``channel`` (no cross-channel fallback)."""
        return [p for p in self._prints.get(name, ()) if p[2] is channel]

    def prints_for_check(self, name: str, channel: VoiceChannel) -> tuple[list[tuple[np.ndarray, bool, VoiceChannel]], VoiceChannel | None]:
        """Prints of ``name`` for enrollment collision and identity checks ONLY (never recognition or rights).

        Uses ``channel`` when ``name`` has a deliberate print there; otherwise includes the other channel's prints
        alongside any practice prints on ``channel``, returning the other channel when it contributed prints."""
        prints = self._prints.get(name, ())
        ch_prints = [p for p in prints if p[2] is channel]
        if any(not p[1] for p in ch_prints):
            return ch_prints, None
        other = VoiceChannel.CALL if channel is VoiceChannel.HOUSE else VoiceChannel.HOUSE
        other_prints = [p for p in prints if p[2] is other]
        if other_prints:
            return [*other_prints, *ch_prints], other
        return ch_prints, None

    def clip_groups_for_check(self, name: str, channel: VoiceChannel) -> list[list[np.ndarray]]:
        """Clip groups for enrollment collision checks ONLY (mirrors ``prints_for_check``)."""
        raw = self._clips.get(name, ())
        ch_prints = self.prints_on(name, channel)
        if any(not p[1] for p in ch_prints):
            selected_channels: tuple[VoiceChannel, ...] = (channel,)
        else:
            other = VoiceChannel.CALL if channel is VoiceChannel.HOUSE else VoiceChannel.HOUSE
            selected_channels = (other, channel)
        groups: list[list[np.ndarray]] = []
        for ch in selected_channels:
            ch_groups: dict[int, list[np.ndarray]] = {}
            for c, _, gid, item_ch in raw:
                if item_ch is ch:
                    ch_groups.setdefault(gid, []).append(c)
            if ch_groups:
                groups.extend(ch_groups.values())
            else:
                groups.extend([c] for c, _, _ in self.prints_on(name, ch))
        return groups

    def clips_of(self, name: str, channel: VoiceChannel | None = None) -> list[np.ndarray]:
        """Individual stored clip embeddings for ``name``, falling back to its mean prints for older files."""
        if channel is None:
            stored = [c for c, _, _, _ in self._clips.get(name, ())]
            return stored or [c for c, _, _ in self._prints.get(name, ())]
        if channel is VoiceChannel.CALL and not self.has_deliberate_on(name, VoiceChannel.CALL):
            out: list[np.ndarray] = []
            for ch in (VoiceChannel.HOUSE, VoiceChannel.CALL):
                ch_stored = [c for c, _, _, item_ch in self._clips.get(name, ()) if item_ch is ch]
                out.extend(ch_stored if ch_stored else [c for c, _, _ in self.prints_on(name, ch)])
            return out
        ch_stored = [c for c, _, _, ch in self._clips.get(name, ()) if ch is channel]
        return ch_stored or [c for c, _, _ in self.prints_for(name, channel)]

    def clip_groups_of(self, name: str, channel: VoiceChannel | None = None) -> list[list[np.ndarray]]:
        """Stored clip embeddings for ``name`` grouped by enrolment/microphone print."""
        raw = self._clips.get(name, ())
        if channel is None:
            groups: dict[int, list[np.ndarray]] = {}
            for c, _, gid, _ in raw:
                groups.setdefault(gid, []).append(c)
            return list(groups.values()) or [[c] for c, _, _ in self._prints.get(name, ())]
        if channel is VoiceChannel.CALL and not self.has_deliberate_on(name, VoiceChannel.CALL):
            out: list[list[np.ndarray]] = []
            for ch in (VoiceChannel.HOUSE, VoiceChannel.CALL):
                ch_groups: dict[int, list[np.ndarray]] = {}
                for c, _, gid, item_ch in raw:
                    if item_ch is ch:
                        ch_groups.setdefault(gid, []).append(c)
                if ch_groups:
                    out.extend(ch_groups.values())
                else:
                    out.extend([c] for c, _, _ in self.prints_on(name, ch))
            return out
        ch_groups = {}
        for c, _, gid, item_ch in raw:
            if item_ch is channel:
                ch_groups.setdefault(gid, []).append(c)
        return list(ch_groups.values()) or [[c] for c, _, _ in self.prints_for(name, channel)]

    def prints_of(self, name: str, channel: VoiceChannel | None = None) -> list[np.ndarray]:
        """Stored mean embeddings for ``name`` (or the prints compared on ``channel`` when given)."""
        prints = self._prints.get(name, ()) if channel is None else self.prints_for(name, channel)
        return [c for c, _, _ in prints]

    def prints_for(self, name: str, channel: VoiceChannel = VoiceChannel.HOUSE) -> list[tuple[np.ndarray, bool, VoiceChannel]]:
        """Prints compared for ``name`` on ``channel``.
        On ``HOUSE``, only ``HOUSE`` prints are ever used.
        On ``CALL``, ``CALL`` prints replace ``HOUSE`` prints only once a deliberate (non-practice) ``CALL`` print exists;
        practice prints picked up in passing on a call never push out deliberate ``HOUSE`` prints."""
        prints = self._prints.get(name, ())
        ch_prints = [p for p in prints if p[2] is channel]
        if channel is VoiceChannel.HOUSE or any(not p[1] for p in ch_prints):
            return ch_prints
        house_prints = [p for p in prints if p[2] is VoiceChannel.HOUSE]
        return [*house_prints, *ch_prints]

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
        prints = {**self._prints, **{n: rows for n, (rows, _) in self._aside.items()}}
        clips = {**self._clips, **{n: rows for n, (_, rows) in self._aside.items()}}
        rows = [(n, c, practice, ch) for n in sorted(prints) for c, practice, ch in prints[n]]
        clip_rows = [(n, c, practice, gid, ch) for n in sorted(clips) for c, practice, gid, ch in clips[n]]
        vecs, dims = _padded([c for _, c, _, _ in rows])
        clip_vecs, clip_dims = _padded([c for _, c, _, _, _ in clip_rows])
        intro_rows = [(n, self.introduced[n]) for n in sorted(self.introduced) if n in self.roles]
        fd, name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}-", suffix=".npz")  # made with mode 0600
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, names=np.array([n for n, _, _, _ in rows]), roles=np.array([self.roles[n].value for n, _, _, _ in rows]),
                         vecs=vecs, dims=dims,
                         made_with_names=np.array(sorted(self.made_with), dtype=str),
                         made_with=np.array([self.made_with[n] for n in sorted(self.made_with)], dtype=str),
                         practice=np.array([x for _, _, x, _ in rows], dtype=bool),
                         channels=np.array([ch.value for _, _, _, ch in rows]),
                         clip_names=np.array([n for n, _, _, _, _ in clip_rows]),
                         clip_vecs=clip_vecs, clip_dims=clip_dims,
                         clip_practice=np.array([x for _, _, x, _, _ in clip_rows], dtype=bool),
                         clip_groups=np.array([g for _, _, _, g, _ in clip_rows], dtype=np.int64),
                         clip_channels=np.array([ch.value for _, _, _, _, ch in clip_rows]),
                         intro_names=np.array([n for n, _ in intro_rows], dtype=str),
                         intro_accounts=np.array([v.account for _, v in intro_rows], dtype=str),
                         intro_days=np.array([v.day for _, v in intro_rows], dtype=str),
                         intro_by=np.array([v.by for _, v in intro_rows], dtype=str),
                         intro_at=np.array([v.at for _, v in intro_rows], dtype=np.float64),
                         added_count_days=np.array(sorted(self.added_counts), dtype=str),
                         added_count_vals=np.array([self.added_counts[d] for d in sorted(self.added_counts)], dtype=np.int64))
            os.replace(name, p)
        finally:
            Path(name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, *, reads: str = "") -> "ProfileStore":
        """ValueError or KeyError: not a voice file, or a damaged one. ``reads``: the ``front_end`` of the model in use; a voice
        made for another one keeps its role and has no prints to compare."""
        s = cls(reads=reads)
        try:
            with np.load(Path(path).expanduser(), allow_pickle=False) as z:
                practice = z["practice"] if "practice" in z.files else np.zeros(len(z["names"]), dtype=bool)
                channels = z["channels"] if "channels" in z.files else np.full(len(z["names"]), VoiceChannel.HOUSE.value)
                dims = z["dims"] if "dims" in z.files else [None] * len(z["names"])
                if "made_with" in z.files:
                    s.made_with = {str(n): str(m) for n, m in zip(z["made_with_names"], z["made_with"], strict=True)}
                for n, r, v, d, x, ch in zip(z["names"], z["roles"], z["vecs"], dims, practice, channels, strict=True):
                    s.roles[str(n)] = Role(str(r))
                    s._prints.setdefault(str(n), []).append((v[:d], bool(x), VoiceChannel(str(ch))))
                if "clip_names" in z.files and "clip_vecs" in z.files:
                    clip_practice = z["clip_practice"] if "clip_practice" in z.files else np.zeros(len(z["clip_names"]), dtype=bool)
                    clip_groups = z["clip_groups"] if "clip_groups" in z.files else np.zeros(len(z["clip_names"]), dtype=np.int64)
                    clip_channels = z["clip_channels"] if "clip_channels" in z.files else np.full(len(z["clip_names"]), VoiceChannel.HOUSE.value)
                    clip_dims = z["clip_dims"] if "clip_dims" in z.files else [None] * len(z["clip_names"])
                    for n, v, d, x, g, ch in zip(z["clip_names"], z["clip_vecs"], clip_dims, clip_practice, clip_groups,
                                                 clip_channels, strict=True):
                        if str(n) in s._prints:
                            gid = int(g)
                            s._clips.setdefault(str(n), []).append((v[:d], bool(x), gid, VoiceChannel(str(ch))))
                            s._next_group = max(s._next_group, gid + 1)
                if "intro_names" in z.files:
                    for n, acct, day, by, at in zip(
                        z["intro_names"], z["intro_accounts"], z["intro_days"], z["intro_by"], z["intro_at"], strict=True
                    ):
                        ns = str(n)
                        if ns in s.roles:
                            s.introduced[ns] = _IntroducedVoice(account=str(acct), day=str(day), by=str(by), at=float(at))
                if "added_count_days" in z.files and "added_count_vals" in z.files:
                    for d, c in zip(z["added_count_days"], z["added_count_vals"], strict=True):
                        val = int(c)
                        if val > 0:
                            s.added_counts[str(d)] = val
        except (zipfile.BadZipFile, EOFError) as e:
            raise ValueError("the voice file is damaged") from e
        for n in [n for n in s._prints if not _made_for(s.made_with.get(n, ""), reads)]:
            s._aside[n] = (s._prints[n], s._clips.pop(n, []))
            s._prints[n] = []
        if s._aside:
            log.error("%s", relearn_notice(len(s._aside)))
        return s


def relearn_notice(count: int) -> str:
    """What to tell whoever runs the device about voices that are not compared."""
    return (f"{count} saved voice(s) were made for another voice model, or for an earlier version of this one, and are ignored. "
            "Learn each of those people again: with `learn`, or by 'Meet NAME' or their own 'Learn my voice' for those added by "
            "'Meet'. Children too: a child who has not been learned again is not compared with anybody")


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


def _clip_confusion_groups(
    src_groups: list[list[np.ndarray]],
    src_prints: list[np.ndarray],
    dst_prints: list[np.ndarray],
    policy: Policy,
) -> tuple[float, float]:
    """Fraction of ``src_groups`` clips confused with ``dst_prints`` (comparing own as best per-print, matching scoring),
    and mean ``own - cross`` gap."""
    group_means = [_unit(np.mean(g, axis=0)) for g in src_groups]
    confused = 0
    total = 0
    gaps: list[float] = []
    for gi, gclips in enumerate(src_groups):
        other_means = [m for gj, m in enumerate(group_means) if gj != gi]
        for j, e in enumerate(gclips):
            cross = max(cosine(c, e) for c in dst_prints)
            own = _best_own_score(e, gclips, j, other_means, src_prints)
            gaps.append(own - cross)
            total += 1
            if cross >= policy.threshold and own - cross <= policy.margin:
                confused += 1
    return confused / max(1, total), float(np.mean(gaps))


def _clip_confusion(store: ProfileStore, src: str, dst: str, policy: Policy, *,
                    channel: VoiceChannel = VoiceChannel.HOUSE) -> tuple[float, float]:
    """Fraction of ``src``'s clips confused with ``dst`` (comparing own as best per-print, matching scoring),
    and mean ``own - cross`` gap."""
    return _clip_confusion_groups(
        store.clip_groups_of(src, channel=channel),
        store.prints_of(src, channel=channel),
        store.prints_of(dst, channel=channel),
        policy,
    )


def _collision_from_confusion(
    a: str,
    b: str,
    a_as_b: float,
    gap_a: float,
    b_as_a: float,
    gap_b: float,
    *,
    apart_min: float = COLLISION_APART_MIN,
    close_rate: float = COLLISION_CLOSE_RATE,
) -> VoiceCollision | None:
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


def _compare_voices(store: ProfileStore, a: str, b: str, policy: Policy, *, apart_min: float = COLLISION_APART_MIN,
                    close_rate: float = COLLISION_CLOSE_RATE, channel: VoiceChannel = VoiceChannel.HOUSE) -> VoiceCollision | None:
    """Compare two voices across their stored clips per print/microphone on ``channel``. Returns None when apart."""
    if a == b or not store.prints_of(a, channel=channel) or not store.prints_of(b, channel=channel):
        return None
    a_as_b, gap_a = _clip_confusion(store, a, b, policy, channel=channel)
    b_as_a, gap_b = _clip_confusion(store, b, a, policy, channel=channel)
    return _collision_from_confusion(a, b, a_as_b, gap_a, b_as_a, gap_b, apart_min=apart_min, close_rate=close_rate)


def compare_for_check(
    store: ProfileStore,
    name: str,
    other: str,
    policy: Policy,
    *,
    apart_min: float = COLLISION_APART_MIN,
    close_rate: float = COLLISION_CLOSE_RATE,
    channel: VoiceChannel = VoiceChannel.HOUSE,
) -> VoiceCollision | None:
    """Compare newly enrolled ``name`` on ``channel`` against ``other`` (falling back to ``other``'s prints from the
    other channel ONLY for enrollment collision checks, never recognition or rights)."""
    if name == other:
        return None
    name_prints = store.prints_of(name, channel=channel)
    other_rows, _ = store.prints_for_check(other, channel)
    if not name_prints or not other_rows:
        return None
    other_prints = [c for c, _, _ in other_rows]
    a_as_b, gap_a = _clip_confusion_groups(store.clip_groups_of(name, channel=channel), name_prints, other_prints, policy)
    b_as_a, gap_b = _clip_confusion_groups(store.clip_groups_for_check(other, channel), other_prints, name_prints, policy)
    return _collision_from_confusion(name, other, a_as_b, gap_a, b_as_a, gap_b, apart_min=apart_min, close_rate=close_rate)


def find_collisions(store: ProfileStore, policy: Policy, *, names: Collection[str] | None = None,
                    apart_min: float = COLLISION_APART_MIN, channel: VoiceChannel = VoiceChannel.HOUSE) -> list[VoiceCollision]:
    """All close or indistinguishable pairs in ``store`` on ``channel`` (restricted to ``names`` when given)."""
    chosen = sorted(n for n in store.roles if (names is None or n in names) and store.prints_of(n, channel=channel))
    out: list[VoiceCollision] = []
    for i, a in enumerate(chosen):
        for b in chosen[i + 1:]:
            if (col := _compare_voices(store, a, b, policy, apart_min=apart_min, channel=channel)) is not None:
                out.append(col)
    out.sort(key=lambda c: (c.kind != "indistinguishable", -max(c.a_as_b, c.b_as_a), c.min_gap, c.a, c.b))
    return out


def collisions_for(store: ProfileStore, name: str, policy: Policy, *, apart_min: float = COLLISION_APART_MIN,
                   channel: VoiceChannel = VoiceChannel.HOUSE) -> list[VoiceCollision]:
    """All close or indistinguishable pairs involving ``name`` on ``channel``."""
    return [c for c in find_collisions(store, policy, apart_min=apart_min, channel=channel) if name in (c.a, c.b)]


def close_map(store: ProfileStore, policy: Policy, *, names: Collection[str] | None = None,
              apart_min: float = COLLISION_APART_MIN, channel: VoiceChannel = VoiceChannel.HOUSE) -> dict[str, list[str]]:
    """Voice name -> sorted names of voices it is close to or indistinguishable from on ``channel``."""
    found: dict[str, set[str]] = {}
    for c in find_collisions(store, policy, names=names, apart_min=apart_min, channel=channel):
        found.setdefault(c.a, set()).add(c.b)
        found.setdefault(c.b, set()).add(c.a)
    return {n: sorted(others) for n, others in sorted(found.items())}


@contextmanager
def changing(path: Path, *, reads: str = "") -> Generator[ProfileStore]:
    """The voices as they are saved now, saved again at the end: no other program, device or thread changes them meanwhile. Compute the
    embeddings before. A missing file is an empty one."""
    p = assert_outside_git(path)
    if p.suffix != ".npz":  # as ``save`` names it
        p = p.with_name(p.name + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_name(p.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = ProfileStore.load(p, reads=reads) if p.exists() else ProfileStore(reads=reads)
        yield store
        store.save(p)


PENDING_CLEAR_REASONS = frozenset({"pending", "unsupported_store", "core_down", "refused", "no_forget_method"})


def pending_clear_path(path: Path) -> Path:
    """Sidecar file beside ``path`` listing only voice-introduced account names still to clear on the core."""
    p = assert_outside_git(path)
    if p.suffix != ".npz":
        p = p.with_name(p.name + ".npz")
    return p.with_name(p.name + ".to-clear.json")


def _write_pending_clear_locked(sidecar: Path, entries: dict[str, str]) -> None:
    if not entries:
        sidecar.unlink(missing_ok=True)
        return
    cleaned = {k.strip().lower(): (v if v in PENDING_CLEAR_REASONS else "pending") for k, v in sorted(entries.items()) if k.strip()}
    if not cleaned:
        sidecar.unlink(missing_ok=True)
        return
    fd, tmp = tempfile.mkstemp(dir=sidecar.parent, prefix=f".{sidecar.stem}-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, sidecar)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _read_pending_clear(sidecar: Path) -> dict[str, str]:
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.error("the still-to-clear list cannot be read: %s", type(e).__name__)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        k.strip().lower(): (v if isinstance(v, str) and v in PENDING_CLEAR_REASONS else "pending")
        for k, v in cast("dict[object, object]", raw).items()
        if isinstance(k, str) and k.strip()
    }


def load_pending_clear(path: Path) -> dict[str, str]:
    """Return ``{account: reason}`` entries waiting to be cleared on the core (empty when none or missing)."""
    return _read_pending_clear(pending_clear_path(path))


def record_pending_clear(path: Path, account: str, reason: str = "pending") -> bool:
    """Add or update ``account`` in the still-to-clear sidecar beside ``path`` (account name and status only).

    False when it could not be written down. It never raises for that: deleting a voice print must not depend on this file."""
    acct = account.strip().lower()
    if not acct:
        return False
    sidecar = pending_clear_path(path)
    status = reason if reason in PENDING_CLEAR_REASONS else "pending"
    try:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.with_name(sidecar.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = _read_pending_clear(sidecar)
            if not entries and sidecar.is_file() and sidecar.stat().st_size:
                os.replace(sidecar, sidecar.with_name(sidecar.name + ".unreadable"))  # kept for a person, not overwritten
            entries[acct] = status
            _write_pending_clear_locked(sidecar, entries)
    except OSError as e:
        log.error("an account to clear could not be written down: %s", type(e).__name__)
        return False
    return True


def remove_pending_clear(path: Path, account: str) -> None:
    """Remove ``account`` from the still-to-clear sidecar beside ``path`` (unlinks the file when empty)."""
    acct = account.strip().lower()
    sidecar = pending_clear_path(path)
    if not acct or not sidecar.exists():
        return
    with sidecar.with_name(sidecar.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = _read_pending_clear(sidecar)
        if entries.pop(acct, None) is not None:
            _write_pending_clear_locked(sidecar, entries)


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
