"""Core benchmark runner reusing speakerid policy, picker, evaluation, embedders, and augment."""

from __future__ import annotations

import asyncio
import enum
import hashlib
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never

import numpy as np

from evals.voice_id.audio import (
    AUDIO_READ_ERRORS,
    SR,
    clip_duration_s,
    clip_session,
    degrade_clip,
    discover_corpus,
    opus_status,
    read_16k,
    to_pcm16,
)
from onmysayso_voice.speakerid.embedders import load_embedder
from onmysayso_voice.speakerid.evaluation import Trial, eer, metrics
from onmysayso_voice.speakerid.picker import SENSITIVITY, VoicePicker, learn, samples_of
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, VoiceChannel, cosine

CROP_SECONDS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.5)
AUGMENT_SLICES: tuple[str, ...] = ("reverb_mild", "reverb_heavy", "tv_10db", "living_room")
DEFAULT_ENROLL_SECONDS = 30.0
DEFAULT_UNENROLLED_FRACTION = 0.25
DEFAULT_HOUSEHOLD_SIZE = 4
DEFAULT_HOUSEHOLDS = 3
DEFAULT_ASNORM_TOP = 200
MIN_ASNORM_COHORT = 2
_NOISE_POOL_SAMPLE = 64
_BOOTSTRAP_RESAMPLES = 200
_BOOTSTRAP_MIN_VALID = 20
UNKNOWN_ACCOUNT = "unknown"

EmbedFn = Callable[[np.ndarray], np.ndarray]
EmbedLoader = Callable[[str], EmbedFn]


class NormMode(enum.StrEnum):
    NONE = "none"
    ASNORM = "asnorm"


@dataclass(frozen=True)
class BenchConfig:
    enroll_seconds: float = DEFAULT_ENROLL_SECONDS
    seed: int = 0
    norm: NormMode = NormMode.NONE
    cohort_size: int | None = None
    cohort_root: Path | None = None
    asnorm_top: int = DEFAULT_ASNORM_TOP
    unenrolled_fraction: float = DEFAULT_UNENROLLED_FRACTION
    household_size: int = DEFAULT_HOUSEHOLD_SIZE
    n_households: int = DEFAULT_HOUSEHOLDS
    max_clips_per_speaker: int | None = None
    include_opus: bool = True
    models: tuple[str, ...] = ("campplus",)


@dataclass(frozen=True)
class Clip:
    speaker: str
    path: Path
    duration_s: float
    session: str | None = None


@dataclass(frozen=True)
class SpeakerPartition:
    cohort: tuple[str, ...]
    enrolled: tuple[str, ...]
    unenrolled: tuple[str, ...]
    enrol_clips: dict[str, tuple[Clip, ...]]
    test_clips: dict[str, tuple[Clip, ...]]
    cohort_clips: dict[str, tuple[Clip, ...]]
    skipped: dict[str, str]
    same_session_fallback: tuple[str, ...] = ()


@dataclass(frozen=True)
class TestItem:
    speaker: str | None  # None for unenrolled speakers (outsiders)
    source_speaker: str
    pcm: bytes
    seconds: float


def _emb_key(vec: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float64).ravel())
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def _unit_or_none(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return None
    return arr / norm


class _NormProfileStore(ProfileStore):
    """ProfileStore whose ``scores()`` delegates to a score normalizer, caching ``prepare()`` results."""

    def __init__(
        self,
        base: ProfileStore,
        scorer: Callable[[Any, Any], float],
        *,
        prepare_fn: Callable[[np.ndarray], Any] | None = None,
        stats_cache: dict[bytes, Any] | None = None,
    ) -> None:
        super().__init__(
            roles=dict(base.roles),
            _prints={k: list(v) for k, v in base._prints.items()},
            _clips={k: list(v) for k, v in base._clips.items()},
            _next_group=base._next_group,
        )
        self._scorer = scorer
        self._prepare_fn = prepare_fn
        self._stats_cache = stats_cache if stats_cache is not None else {}
        self._prepared_prints: dict[tuple[str, VoiceChannel], list[Any]] = {}
        if prepare_fn is not None:
            for name in self._prints:
                for channel in VoiceChannel:
                    raw_prints = self.prints_for(name, channel)
                    if not raw_prints:
                        continue
                    prepared: list[Any] = []
                    for c, _, _ in raw_prints:
                        try:
                            prepared.append(self._prepare_cached(c))
                        except (ValueError, FloatingPointError):
                            continue
                    if prepared:
                        self._prepared_prints[(name, channel)] = prepared

    def _prepare_cached(self, emb: np.ndarray) -> Any:
        assert self._prepare_fn is not None
        key = _emb_key(emb)
        if key in self._stats_cache:
            return self._stats_cache[key]
        stats = self._prepare_fn(emb)
        self._stats_cache[key] = stats
        return stats

    def scores(self, emb: np.ndarray, *, channel: VoiceChannel = VoiceChannel.HOUSE) -> dict[str, float]:
        out: dict[str, float] = {}
        if self._prepare_fn is not None:
            emb_stats = self._prepare_cached(emb)
            for name in self._prints:
                prepared = self._prepared_prints.get((name, channel))
                if prepared:
                    out[name] = max(float(self._scorer(c_stats, emb_stats)) for c_stats in prepared)
            return out
        for name in self._prints:
            prints = self.prints_for(name, channel)
            if prints:
                out[name] = max(float(self._scorer(c, emb)) for c, _, _ in prints)
        return out


class _TimedEmbedder:
    """Caches embeddings by exact sample bytes and records CPU time (ms) per uncached call."""

    def __init__(self, embed: EmbedFn) -> None:
        self._embed = embed
        self._cache: dict[bytes, np.ndarray] = {}
        self._times_ms: dict[str, list[float]] = {}
        self._bucket = "default"

    def set_bucket(self, name: str) -> None:
        self._bucket = name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).ravel()
        key = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        t0 = time.process_time()
        vec = np.asarray(self._embed(arr), dtype=np.float64).ravel()
        dt_ms = (time.process_time() - t0) * 1000.0
        self._cache[key] = vec
        self._times_ms.setdefault(self._bucket, []).append(dt_ms)
        return vec

    def cpu_stats(self, bucket: str) -> dict[str, float | int | None]:
        vals = self._times_ms.get(bucket, [])
        if not vals:
            return {"n": 0, "p50_ms": None, "p95_ms": None}
        return {
            "n": len(vals),
            "p50_ms": round(float(np.percentile(vals, 50)), 3),
            "p95_ms": round(float(np.percentile(vals, 95)), 3),
        }


def _seed_for(*parts: object) -> int:
    digest = hashlib.blake2b("|".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _file_digest(path: Path) -> bytes | None:
    h = hashlib.blake2b(digest_size=16)
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                h.update(chunk)
    except OSError:
        return None
    return h.digest()


def _split_enrol_test(clips: list[Clip], enroll_seconds: float) -> tuple[list[Clip], list[Clip], bool] | None:
    """Split clips across distinct sessions when possible; returns ``(enrol, test, session_fallback)``."""
    sessions: dict[str, list[Clip]] = {}
    for c in clips:
        if c.session is not None:
            sessions.setdefault(c.session, []).append(c)

    if len(sessions) >= 2:
        order = list(sessions)
        enrol: list[Clip] = []
        test: list[Clip] = []
        total = 0.0
        for s in order:
            if total < enroll_seconds:
                enrol.extend(sessions[s])
                total += sum(c.duration_s for c in sessions[s])
            else:
                test.extend(sessions[s])
        if enrol and total >= enroll_seconds and test:
            return enrol, test, False
        for hold in reversed(order):
            other_total = sum(c.duration_s for s in order if s != hold for c in sessions[s])
            if other_total >= enroll_seconds:
                enrol_h: list[Clip] = []
                enrol_d = 0.0
                enrol_s: set[str] = set()
                for s in order:
                    if s == hold:
                        continue
                    if enrol_d < enroll_seconds:
                        enrol_h.extend(sessions[s])
                        enrol_d += sum(c.duration_s for c in sessions[s])
                        enrol_s.add(s)
                test_h = [c for s in order if s not in enrol_s for c in sessions[s]]
                if enrol_h and enrol_d >= enroll_seconds and test_h:
                    return enrol_h, test_h, False

    enrol = []
    total = 0.0
    i = 0
    while i < len(clips) and total < enroll_seconds:
        enrol.append(clips[i])
        total += clips[i].duration_s
        i += 1
    rest = clips[i:]
    if not enrol or total < enroll_seconds or not rest:
        return None
    return enrol, rest, True


def _safe_clips(
    spk: str,
    paths: Sequence[Path],
    skipped: dict[str, str],
    *,
    session_spk: str | None = None,
) -> list[Clip]:
    clips: list[Clip] = []
    lookup_spk = session_spk if session_spk is not None else spk
    for p in paths:
        try:
            dur = clip_duration_s(p)
        except AUDIO_READ_ERRORS as exc:
            skipped[f"{spk}:{p.name}"] = f"unreadable audio ({type(exc).__name__})"
            continue
        clips.append(Clip(spk, p, dur, clip_session(p, lookup_spk)))
    return clips


def _read_clip(path: Path, unreadable: list[int]) -> np.ndarray | None:
    try:
        return read_16k(path)
    except AUDIO_READ_ERRORS:
        unreadable[0] += 1
        return None


def partition_speakers(
    corpus: Mapping[str, Sequence[Path]],
    *,
    enroll_seconds: float = DEFAULT_ENROLL_SECONDS,
    seed: int = 0,
    norm: NormMode = NormMode.NONE,
    cohort_size: int | None = None,
    cohort_root: Path | None = None,
    unenrolled_fraction: float = DEFAULT_UNENROLLED_FRACTION,
    max_clips_per_speaker: int | None = None,
) -> SpeakerPartition:
    """Deterministically partition speakers into disjoint cohort, enrolled, and unenrolled sets."""
    if not isinstance(norm, NormMode):
        raise ValueError(f"norm must be a NormMode, got {norm!r}")
    if enroll_seconds <= 0:
        raise ValueError(f"enroll_seconds must be positive, got {enroll_seconds}")
    if not 0.0 < unenrolled_fraction < 1.0:
        raise ValueError(f"unenrolled_fraction must be in (0, 1), got {unenrolled_fraction}")
    if max_clips_per_speaker is not None and max_clips_per_speaker < 2:
        raise ValueError("max_clips_per_speaker must be at least 2 when set")

    rng = np.random.default_rng(seed)
    all_speakers = sorted(corpus)
    rng.shuffle(all_speakers)

    skipped: dict[str, str] = {}
    cohort_clips: dict[str, tuple[Clip, ...]] = {}
    cohort: list[str] = []

    match norm:
        case NormMode.ASNORM:
            if cohort_root is not None:
                cohort_corpus = discover_corpus(cohort_root)
                eval_digests: dict[bytes, set[str]] = {}
                for spk in all_speakers:
                    for p in corpus[spk]:
                        digest = _file_digest(p)
                        if digest is not None:
                            eval_digests.setdefault(digest, set()).add(spk)
                overlap_speakers: set[str] = set()
                overlap_files = 0
                for raw_spk in sorted(cohort_corpus):
                    for p in cohort_corpus[raw_spk]:
                        digest = _file_digest(p)
                        if digest is not None and digest in eval_digests:
                            overlap_files += 1
                            overlap_speakers.update(eval_digests[digest])
                if overlap_files:
                    raise ValueError(
                        f"cohort audio content overlaps evaluated speakers "
                        f"({overlap_files} identical file(s): {', '.join(sorted(overlap_speakers))})"
                    )
                reserved = set(all_speakers)
                for raw_spk in sorted(cohort_corpus):
                    canon = f"cohort:{raw_spk}"
                    suffix = 1
                    while canon in reserved or canon in cohort_clips:
                        canon = f"cohort:{raw_spk}#{suffix}"
                        suffix += 1
                    paths = list(cohort_corpus[raw_spk])
                    np.random.default_rng(_seed_for(seed, "cohort", raw_spk)).shuffle(paths)
                    if max_clips_per_speaker is not None:
                        paths = paths[:max_clips_per_speaker]
                    clips = _safe_clips(canon, paths, skipped, session_spk=raw_spk)
                    if clips:
                        cohort_clips[canon] = tuple(clips)
                cohort = sorted(cohort_clips)
                eval_pool = list(all_speakers)
            else:
                want = cohort_size if cohort_size is not None else max(MIN_ASNORM_COHORT, len(all_speakers) // 3)
                if want < MIN_ASNORM_COHORT or want >= len(all_speakers) - 1:
                    raise ValueError(
                        f"cohort_size={want} must be >= {MIN_ASNORM_COHORT} and leave at least 2 speakers for evaluation "
                        f"(total={len(all_speakers)})"
                    )
                cohort = sorted(all_speakers[:want])
                eval_pool = list(all_speakers[want:])
                for spk in cohort:
                    paths = list(corpus[spk])
                    np.random.default_rng(_seed_for(seed, "cohort", spk)).shuffle(paths)
                    if max_clips_per_speaker is not None:
                        paths = paths[:max_clips_per_speaker]
                    clips = _safe_clips(spk, paths, skipped)
                    if clips:
                        cohort_clips[spk] = tuple(clips)
                cohort = sorted(cohort_clips)
        case NormMode.NONE:
            if cohort_root is not None or cohort_size is not None:
                raise ValueError("cohort_root and cohort_size require norm='asnorm'")
            eval_pool = list(all_speakers)
        case _ as unreachable:
            assert_never(unreachable)

    speaker_clips: dict[str, list[Clip]] = {}
    usable_eval_pool: list[str] = []
    for spk in eval_pool:
        paths = list(corpus[spk])
        np.random.default_rng(_seed_for(seed, "clips", spk)).shuffle(paths)
        if max_clips_per_speaker is not None:
            paths = paths[:max_clips_per_speaker]
        clips = _safe_clips(spk, paths, skipped)
        if not clips:
            skipped[spk] = "no readable audio files"
            continue
        speaker_clips[spk] = clips
        usable_eval_pool.append(spk)

    can_enrol: list[str] = []
    cannot_enrol: list[str] = []
    splits: dict[str, tuple[list[Clip], list[Clip], bool]] = {}
    for spk in usable_eval_pool:
        sp = _split_enrol_test(speaker_clips[spk], enroll_seconds)
        if sp is None:
            cannot_enrol.append(spk)
        else:
            can_enrol.append(spk)
            splits[spk] = sp

    total_eval = len(usable_eval_pool)
    if total_eval < 2 or not can_enrol:
        raise ValueError("need at least 2 evaluated speakers with at least 1 having enough audio for enrolment + test")

    target_unenrolled = max(1, int(round(total_eval * unenrolled_fraction)))
    unenrolled: list[str] = []
    enrolled: list[str] = []
    for spk in cannot_enrol:
        if len(unenrolled) < target_unenrolled:
            unenrolled.append(spk)
        else:
            skipped[spk] = "insufficient audio for enrolment and held-out test"
    for idx, spk in enumerate(can_enrol):
        remaining = len(can_enrol) - idx
        if len(unenrolled) < target_unenrolled and (enrolled or remaining > 1):
            unenrolled.append(spk)
        else:
            enrolled.append(spk)

    if not enrolled or not unenrolled:
        raise ValueError(
            f"partition failed to produce both enrolled ({len(enrolled)}) and unenrolled ({len(unenrolled)}) speakers"
        )

    enrolled.sort()
    unenrolled.sort()
    enrol_clips = {spk: tuple(splits[spk][0]) for spk in enrolled}
    test_clips: dict[str, tuple[Clip, ...]] = {
        **{spk: tuple(splits[spk][1]) for spk in enrolled},
        **{spk: tuple(speaker_clips[spk]) for spk in unenrolled},
    }
    same_session_fallback = tuple(spk for spk in enrolled if splits[spk][2])

    _assert_disjoint(cohort, enrolled, unenrolled, enrol_clips, test_clips, set(same_session_fallback))
    return SpeakerPartition(
        cohort=tuple(cohort),
        enrolled=tuple(enrolled),
        unenrolled=tuple(unenrolled),
        enrol_clips=enrol_clips,
        test_clips=test_clips,
        cohort_clips=cohort_clips,
        skipped=skipped,
        same_session_fallback=same_session_fallback,
    )


def _assert_disjoint(
    cohort: Sequence[str],
    enrolled: Sequence[str],
    unenrolled: Sequence[str],
    enrol_clips: Mapping[str, Sequence[Clip]],
    test_clips: Mapping[str, Sequence[Clip]],
    same_session_fallback: set[str],
) -> None:
    cohort_set = set(cohort)
    eval_set = set(enrolled) | set(unenrolled)
    if cohort_set & eval_set:
        raise AssertionError("cohort speakers overlap evaluated speakers")
    if set(enrolled) & set(unenrolled):
        raise AssertionError("enrolled and unenrolled speakers overlap")
    for spk in enrolled:
        e_paths = {c.path for c in enrol_clips[spk]}
        t_paths = {c.path for c in test_clips[spk]}
        if e_paths & t_paths:
            raise AssertionError(f"enrolment clips leaked into test for speaker {spk}")
        if spk not in same_session_fallback:
            e_sess = {c.session for c in enrol_clips[spk]}
            t_sess = {c.session for c in test_clips[spk]}
            if None in e_sess or None in t_sess or (e_sess & t_sess):
                raise AssertionError(f"enrolment sessions leaked into test for speaker {spk}")


def load_asnorm(cohort: np.ndarray, top: int) -> Any:
    """Lazily import and construct ``onmysayso_voice.speakerid.score_norm.AsNorm``."""
    from onmysayso_voice.speakerid.score_norm import AsNorm  # pyright: ignore[reportMissingImports]

    return AsNorm(cohort, top=top)


def _rate_ci(
    per_speaker: Mapping[str, tuple[int, int]],
    *,
    seed: int = 0,
    n_resamples: int = _BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Rate with a deterministic speaker-cluster bootstrap 95% CI (omitted when < 2 speakers)."""
    num = sum(h for h, _ in per_speaker.values())
    den = sum(n for _, n in per_speaker.values())
    if den <= 0:
        return {"count": 0, "n": 0, "rate": None, "ci95": None}
    rate = num / den
    spks = sorted(s for s, (_, n) in per_speaker.items() if n > 0)
    ci95: list[float] | None = None
    if len(spks) >= 2:
        hits_arr = np.array([per_speaker[s][0] for s in spks], dtype=np.float64)
        dens_arr = np.array([per_speaker[s][1] for s in spks], dtype=np.float64)
        rng = np.random.default_rng(seed)
        boots: list[float] = []
        for _ in range(n_resamples):
            idx = rng.integers(0, len(spks), size=len(spks))
            total_d = float(dens_arr[idx].sum())
            if total_d > 0.0:
                boots.append(float(hits_arr[idx].sum()) / total_d)
        if len(boots) >= _BOOTSTRAP_MIN_VALID:
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ci95 = [round(float(lo), 4), round(float(hi), 4)]
    return {"count": num, "n": den, "rate": round(rate, 4), "ci95": ci95}


def _eer_summary(
    genuine_by_spk: Mapping[str, Sequence[float]],
    impostor_by_spk: Mapping[str, Sequence[float]],
    *,
    seed: int = 0,
    n_resamples: int = _BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """EER point estimate with a speaker-cluster bootstrap 95% CI (omitted when < 2 speakers)."""
    g_lists = [np.asarray(v, dtype=np.float64) for v in genuine_by_spk.values() if v]
    i_lists = [np.asarray(v, dtype=np.float64) for v in impostor_by_spk.values() if v]
    n_gen = sum(a.size for a in g_lists)
    n_imp = sum(a.size for a in i_lists)
    if n_gen == 0 or n_imp == 0:
        return {"value": None, "n_genuine": n_gen, "n_impostor": n_imp, "ci95": None}
    val = eer(np.concatenate(g_lists), np.concatenate(i_lists))
    spks = sorted(set(genuine_by_spk) | set(impostor_by_spk))
    ci95: list[float] | None = None
    if len(spks) >= 2:
        g_map = {s: np.asarray(genuine_by_spk.get(s, ()), dtype=np.float64) for s in spks}
        i_map = {s: np.asarray(impostor_by_spk.get(s, ()), dtype=np.float64) for s in spks}
        rng = np.random.default_rng(seed)
        boots: list[float] = []
        for _ in range(n_resamples):
            picks = rng.integers(0, len(spks), size=len(spks))
            gs = [g_map[spks[j]] for j in picks if g_map[spks[j]].size]
            ims = [i_map[spks[j]] for j in picks if i_map[spks[j]].size]
            if gs and ims:
                boots.append(eer(np.concatenate(gs), np.concatenate(ims)))
        if len(boots) >= _BOOTSTRAP_MIN_VALID:
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ci95 = [round(float(lo), 4), round(float(hi), 4)]
    return {
        "value": round(val, 4),
        "n_genuine": n_gen,
        "n_impostor": n_imp,
        "ci95": ci95,
    }


def _household_similarity(members: Sequence[str], enrol_means: Mapping[str, np.ndarray]) -> tuple[float, float]:
    sims = [
        cosine(enrol_means[a], enrol_means[b])
        for i, a in enumerate(members)
        for b in members[i + 1 :]
    ]
    if not sims:
        return 0.0, 0.0
    return float(np.mean(sims)), float(np.max(sims))


def build_households(
    enrol_means: Mapping[str, np.ndarray],
    *,
    household_size: int = DEFAULT_HOUSEHOLD_SIZE,
    n_households: int = DEFAULT_HOUSEHOLDS,
    seed: int = 0,
) -> list[tuple[str, tuple[str, ...], float, float]]:
    """Build closest-pair households alongside random households from enrolment embeddings only."""
    speakers = sorted(enrol_means)
    if len(speakers) < 2:
        return []
    size = max(2, min(household_size, len(speakers)))
    pairs: list[tuple[float, str, str]] = []
    for i, a in enumerate(speakers):
        for b in speakers[i + 1 :]:
            pairs.append((cosine(enrol_means[a], enrol_means[b]), a, b))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    out: list[tuple[str, tuple[str, ...], float, float]] = []
    seen_closest: set[tuple[str, ...]] = set()
    for _, a, b in pairs:
        if len(seen_closest) >= n_households:
            break
        chosen = [a, b]
        while len(chosen) < size:
            remaining = [s for s in speakers if s not in chosen]
            nxt = max(
                remaining,
                key=lambda s: (max(cosine(enrol_means[s], enrol_means[m]) for m in chosen), s),
            )
            chosen.append(nxt)
        members = tuple(sorted(chosen))
        if members not in seen_closest:
            seen_closest.add(members)
            mean_s, max_s = _household_similarity(members, enrol_means)
            out.append(("closest", members, mean_s, max_s))

    rng = np.random.default_rng(_seed_for(seed, "random_households"))
    seen_random: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = max(20, n_households * 20)
    while len(seen_random) < n_households and attempts < max_attempts:
        attempts += 1
        pick = rng.choice(speakers, size=size, replace=False)
        members = tuple(sorted(str(s) for s in pick))
        if members not in seen_random:
            seen_random.add(members)
            mean_s, max_s = _household_similarity(members, enrol_means)
            out.append(("random", members, mean_s, max_s))
    return out


def _make_store(
    speakers: Sequence[str],
    enrol_embs: Mapping[str, Sequence[np.ndarray]],
    normalizer: Any | None,
    *,
    stats_cache: dict[bytes, Any] | None = None,
) -> ProfileStore:
    base = ProfileStore()
    for spk in speakers:
        base.enroll(spk, Role.ADULT, list(enrol_embs[spk]), channel=VoiceChannel.HOUSE)
    if normalizer is None:
        return base
    raw_prepare = getattr(normalizer, "prepare", None)
    prepare_fn = raw_prepare if callable(raw_prepare) else None
    return _NormProfileStore(
        base,
        lambda enrolled, test: float(normalizer.score(enrolled, test)),
        prepare_fn=prepare_fn,
        stats_cache=stats_cache,
    )


def _bump(bucket: dict[str, list[int]], spk: str, hit: bool) -> None:
    pair = bucket.get(spk)
    if pair is None:
        bucket[spk] = [1 if hit else 0, 1]
    else:
        pair[0] += 1 if hit else 0
        pair[1] += 1


def _to_tuples(bucket: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, int]]:
    return {k: (int(v[0]), int(v[1])) for k, v in bucket.items()}


_METRIC_KEYS = (
    "unenrolled_accepted",
    "enrolled_as_wrong",
    "right_person_refused",
    "asked_xy",
    "asked_xy_enrolled",
    "asked_xy_unenrolled",
)


def _merge_buckets(dst: dict[str, list[int]], src: Mapping[str, Sequence[int]]) -> None:
    for spk, (h, n) in src.items():
        pair = dst.get(spk)
        if pair is None:
            dst[spk] = [int(h), int(n)]
        else:
            pair[0] += int(h)
            pair[1] += int(n)


async def _eval_items(
    store: ProfileStore,
    accounts: Mapping[str, str],
    items: Iterable[TestItem],
    embed: EmbedFn,
    *,
    eer_only: bool,
    seed: int = 0,
    label: str = "slice",
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, list[int]]]], dict[str, list[float]], dict[str, list[float]]]:
    gen_by_spk: dict[str, list[float]] = {}
    imp_by_spk: dict[str, list[float]] = {}
    failed_clips = 0

    if eer_only:
        n_enr = 0
        n_unenr = 0
        for item in items:
            emb = embed(samples_of(item.pcm))
            try:
                scores = store.scores(emb, channel=VoiceChannel.HOUSE)
            except (ValueError, FloatingPointError):
                scores = {}
                failed_clips += 1
            if item.speaker is not None:
                n_enr += 1
            else:
                n_unenr += 1
            for name, sc in scores.items():
                if item.speaker is not None and name == item.speaker:
                    gen_by_spk.setdefault(item.source_speaker, []).append(sc)
                else:
                    imp_by_spk.setdefault(item.source_speaker, []).append(sc)
        res: dict[str, Any] = {
            "eer": _eer_summary(gen_by_spk, imp_by_spk, seed=_seed_for(seed, label, "eer")),
            "eer_only": True,
            "n_trials": n_enr + n_unenr,
            "n_enrolled": n_enr,
            "n_unenrolled": n_unenr,
            "failed_clips": failed_clips,
        }
        return res, {}, gen_by_spk, imp_by_spk

    trials: list[Trial] = []
    pickers = {
        level_name: VoicePicker(
            embed,
            store,
            accounts,
            UNKNOWN_ACCOUNT,
            policy=Policy(threshold=limits.threshold, margin=limits.margin),
            keep_s=0.0,
            stay_threshold=limits.stay_threshold,
            judge_s=limits.judge_s,
            close_call_ends=limits.close_call_ends,
            short_threshold=limits.short_threshold,
            joined=Policy(threshold=limits.joined_threshold, margin=limits.joined_margin),
            sessions=lambda: False,
            channel=VoiceChannel.HOUSE,
        )
        for level_name, limits in SENSITIVITY.items()
    }
    counts: dict[str, dict[str, dict[str, list[int]]]] = {
        level_name: {k: {} for k in _METRIC_KEYS} for level_name in SENSITIVITY
    }
    n_enr_by_level = dict.fromkeys(SENSITIVITY, 0)
    n_unenr_by_level = dict.fromkeys(SENSITIVITY, 0)

    for item in items:
        emb = embed(samples_of(item.pcm))
        try:
            scores = store.scores(emb, channel=VoiceChannel.HOUSE)
        except (ValueError, FloatingPointError):
            scores = {}
            failed_clips += 1
        trials.append(Trial(item.speaker, Role.ADULT if item.speaker is not None else None, scores, item.seconds))
        for name, sc in scores.items():
            if item.speaker is not None and name == item.speaker:
                gen_by_spk.setdefault(item.source_speaker, []).append(sc)
            else:
                imp_by_spk.setdefault(item.source_speaker, []).append(sc)

        for level_name, picker in pickers.items():
            account = await picker.pick(item.pcm, fresh=True)
            is_xy = picker.known_by.why == "between_two"
            lvl = counts[level_name]
            src = item.source_speaker
            if item.speaker is not None:
                n_enr_by_level[level_name] += 1
                refused = account != accounts[item.speaker]
                wrong_enr = refused and account != UNKNOWN_ACCOUNT
                _bump(lvl["enrolled_as_wrong"], src, wrong_enr)
                _bump(lvl["right_person_refused"], src, refused)
                _bump(lvl["asked_xy"], src, is_xy)
                _bump(lvl["asked_xy_enrolled"], src, is_xy)
            else:
                n_unenr_by_level[level_name] += 1
                wrong_un = account != UNKNOWN_ACCOUNT
                _bump(lvl["unenrolled_accepted"], src, wrong_un)
                _bump(lvl["asked_xy"], src, is_xy)
                _bump(lvl["asked_xy_unenrolled"], src, is_xy)

    by_level: dict[str, dict[str, Any]] = {}
    for level_name in SENSITIVITY:
        lvl = counts[level_name]
        n_enr = n_enr_by_level[level_name]
        n_unenr = n_unenr_by_level[level_name]
        by_level[level_name] = {
            "n_trials": n_enr + n_unenr,
            "n_enrolled": n_enr,
            "n_unenrolled": n_unenr,
            **{
                k: _rate_ci(_to_tuples(lvl[k]), seed=_seed_for(seed, label, level_name, k))
                for k in _METRIC_KEYS
            },
        }

    balanced = SENSITIVITY["balanced"]
    policy_metrics = metrics(trials, store.roles, Policy(threshold=balanced.threshold, margin=balanced.margin))
    res = {
        "eer": _eer_summary(gen_by_spk, imp_by_spk, seed=_seed_for(seed, label, "eer")),
        "eer_only": False,
        "by_strictness": by_level,
        "balanced_policy_metrics": policy_metrics,
        "failed_clips": failed_clips,
    }
    return res, counts, gen_by_spk, imp_by_spk


def _merge_level_counts(
    all_counts: Sequence[Mapping[str, Mapping[str, Mapping[str, Sequence[int]]]]],
    n_enr_by_level: Mapping[str, int],
    n_unenr_by_level: Mapping[str, int],
    *,
    seed: int = 0,
    label: str = "merged",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level_name in SENSITIVITY:
        merged: dict[str, dict[str, list[int]]] = {k: {} for k in _METRIC_KEYS}
        for row in all_counts:
            for k in _METRIC_KEYS:
                _merge_buckets(merged[k], row[level_name][k])
        n_enr = n_enr_by_level[level_name]
        n_unenr = n_unenr_by_level[level_name]
        out[level_name] = {
            "n_trials": n_enr + n_unenr,
            "n_enrolled": n_enr,
            "n_unenrolled": n_unenr,
            **{
                k: _rate_ci(_to_tuples(merged[k]), seed=_seed_for(seed, label, level_name, k))
                for k in _METRIC_KEYS
            },
        }
    return out


def _sample_noise_pool(
    partition: SpeakerPartition,
    eval_speakers: Sequence[str],
    seed: int,
    unreadable: list[int],
) -> tuple[list[np.ndarray], list[tuple[str, np.ndarray]]]:
    """Load a bounded noise pool for babble slices (caller drops it after those slices)."""
    cohort_paths = [c.path for spk in partition.cohort for c in partition.cohort_clips.get(spk, ())]
    if cohort_paths:
        rng = np.random.default_rng(_seed_for(seed, "noise_cohort"))
        chosen = list(cohort_paths)
        if len(chosen) > _NOISE_POOL_SAMPLE:
            idx = sorted(rng.choice(len(chosen), size=_NOISE_POOL_SAMPLE, replace=False).tolist())
            chosen = [chosen[i] for i in idx]
        pool: list[np.ndarray] = []
        for p in chosen:
            arr = _read_clip(p, unreadable)
            if arr is not None and arr.size > 0:
                pool.append(arr)
        return pool, []
    all_pairs = [(spk, c.path) for spk in eval_speakers for c in partition.test_clips.get(spk, ())]
    if len(all_pairs) > _NOISE_POOL_SAMPLE:
        rng = np.random.default_rng(_seed_for(seed, "noise_eval"))
        idx = sorted(rng.choice(len(all_pairs), size=_NOISE_POOL_SAMPLE, replace=False).tolist())
        all_pairs = [all_pairs[i] for i in idx]
    eval_pool: list[tuple[str, np.ndarray]] = []
    for spk, p in all_pairs:
        arr = _read_clip(p, unreadable)
        if arr is not None and arr.size > 0:
            eval_pool.append((spk, arr))
    return [], eval_pool


def _evaluate_model(
    model: str,
    embed: EmbedFn,
    partition: SpeakerPartition,
    config: BenchConfig,
    slice_names: Sequence[str],
    ffmpeg_bin: str | None,
) -> dict[str, Any]:
    timed = _TimedEmbedder(embed)
    unreadable = [0]

    # Enrol using picker.learn (real piece slicing and MIN_RMS rule), reading one speaker at a time.
    timed.set_bucket("enroll")
    enrol_embs: dict[str, list[np.ndarray]] = {}
    enrol_seconds_used: dict[str, float] = {}
    enrol_skipped: dict[str, str] = {}
    enrol_store = ProfileStore()
    for spk in partition.enrolled:
        spk_audio = [arr for c in partition.enrol_clips[spk] if (arr := _read_clip(c.path, unreadable)) is not None]
        if not spk_audio:
            enrol_skipped[spk] = "no readable enrolment audio"
            continue
        collected: list[np.ndarray] = []

        def _collect(piece: np.ndarray, _c: list[np.ndarray] = collected) -> np.ndarray:
            vec = timed(piece)
            _c.append(vec)
            return vec

        try:
            used = learn(enrol_store, spk, Role.ADULT, spk_audio, _collect, channel=VoiceChannel.HOUSE)
        except ValueError as exc:
            enrol_skipped[spk] = str(exc)
            continue
        enrol_embs[spk] = collected
        enrol_seconds_used[spk] = round(used, 2)

    enrolled_ok = tuple(enrol_embs)
    if not enrolled_ok:
        raise ValueError("no enrolled speakers had qualifying speech for enrolment")

    normalizer: Any | None = None
    norm_info: dict[str, Any] = {"mode": config.norm.value}
    match config.norm:
        case NormMode.ASNORM:
            if config.asnorm_top < MIN_ASNORM_COHORT:
                raise ValueError(f"asnorm_top must be at least {MIN_ASNORM_COHORT}, got {config.asnorm_top}")
            timed.set_bucket("cohort")
            cohort_vecs: list[np.ndarray] = []
            for spk in partition.cohort:
                spk_vecs: list[np.ndarray] = []
                for c in partition.cohort_clips.get(spk, ()):
                    arr = _read_clip(c.path, unreadable)
                    if arr is None or arr.size == 0:
                        continue
                    unit = _unit_or_none(timed(arr))
                    if unit is not None:
                        spk_vecs.append(unit)
                if spk_vecs:
                    mean_vec = _unit_or_none(np.mean(spk_vecs, axis=0))
                    if mean_vec is not None:
                        cohort_vecs.append(mean_vec)
            if len(cohort_vecs) < MIN_ASNORM_COHORT:
                norm_info = {
                    "mode": NormMode.NONE.value,
                    "requested": NormMode.ASNORM.value,
                    "cohort_speakers": len(cohort_vecs),
                    "fallback_reason": f"fewer than {MIN_ASNORM_COHORT} usable cohort embeddings",
                }
            else:
                cohort_mat = np.stack(cohort_vecs, axis=0)
                eff_top = min(config.asnorm_top, len(cohort_vecs))
                normalizer = load_asnorm(cohort_mat, top=eff_top)
                norm_info["cohort_speakers"] = len(cohort_vecs)
                norm_info["top"] = eff_top
        case NormMode.NONE:
            norm_info["cohort_speakers"] = 0
        case _ as unreachable:
            assert_never(unreachable)

    eer_only = normalizer is not None
    stats_cache: dict[bytes, Any] = {}
    store = _make_store(enrolled_ok, enrol_embs, normalizer, stats_cache=stats_cache)
    accounts = {spk: f"acct-{spk}" for spk in enrolled_ok}
    enrolled_set = set(enrolled_ok)
    eval_speakers = list(enrolled_ok) + list(partition.unenrolled)

    cohort_noise, eval_noise = _sample_noise_pool(partition, eval_speakers, config.seed, unreadable)

    slices_out: dict[str, Any] = {}
    for slice_name in slice_names:
        timed.set_bucket(slice_name)
        skipped_short = [0]

        def _iter_slice(
            _slice: str = slice_name,
            _skipped: list[int] = skipped_short,
        ) -> Iterable[TestItem]:
            for spk in eval_speakers:
                is_enrolled = spk in enrolled_set
                noise_pool = (
                    cohort_noise or [arr for other, arr in eval_noise if other != spk]
                    if _slice in ("tv_10db", "living_room")
                    else []
                )
                for idx, c in enumerate(partition.test_clips.get(spk, ())):
                    if _slice in ("tv_10db", "living_room") and not noise_pool:
                        _skipped[0] += 1
                        continue
                    clip = _read_clip(c.path, unreadable)
                    if clip is None:
                        continue
                    rng = np.random.default_rng(_seed_for(config.seed, _slice, spk, idx))
                    y = degrade_clip(_slice, clip, noise_pool=noise_pool, rng=rng, ffmpeg_bin=ffmpeg_bin)
                    if y is None or y.size == 0:
                        _skipped[0] += 1
                        continue
                    yield TestItem(
                        speaker=spk if is_enrolled else None,
                        source_speaker=spk,
                        pcm=to_pcm16(y),
                        seconds=y.size / SR,
                    )

        res, _, _, _ = asyncio.run(
            _eval_items(store, accounts, _iter_slice(), timed, eer_only=eer_only, seed=config.seed, label=slice_name)
        )
        res["skipped_clips"] = skipped_short[0]
        res["cpu_ms"] = timed.cpu_stats(slice_name)
        slices_out[slice_name] = res

    # Slice 5: closest-pair households alongside random households (built from enrolment embeddings only),
    # evaluated on whole clips as well as TV and living-room degradations.
    enrol_means = {spk: enrol_store.prints_of(spk, VoiceChannel.HOUSE)[0] for spk in enrolled_ok}
    households = build_households(
        enrol_means,
        household_size=config.household_size,
        n_households=config.n_households,
        seed=config.seed,
    )
    hh_conditions = ("whole", "tv_10db", "living_room")
    for kind in ("closest", "random"):
        kind_households = [h for h in households if h[0] == kind]
        if not kind_households:
            continue
        for hh_cond in hh_conditions:
            out_name = f"household_{kind}" if hh_cond == "whole" else f"household_{kind}_{hh_cond}"
            timed.set_bucket(out_name)
            hh_counts: list[dict[str, dict[str, dict[str, list[int]]]]] = []
            hh_meta: list[dict[str, Any]] = []
            gen_all: dict[str, list[float]] = {}
            imp_all: dict[str, list[float]] = {}
            n_enr_tot = dict.fromkeys(SENSITIVITY, 0)
            n_unenr_tot = dict.fromkeys(SENSITIVITY, 0)
            n_enr_eer = 0
            n_unenr_eer = 0
            failed_tot = 0
            skipped_hh = [0]
            for h_idx, (_, members, mean_sim, max_sim) in enumerate(kind_households):
                hh_store = _make_store(members, enrol_embs, normalizer, stats_cache=stats_cache)
                hh_accounts = {m: f"acct-{m}" for m in members}
                member_set = set(members)

                def _iter_hh(
                    _members: set[str] = member_set,
                    _cond: str = hh_cond,
                    _skipped: list[int] = skipped_hh,
                ) -> Iterable[TestItem]:
                    for spk in eval_speakers:
                        noise_pool = (
                            cohort_noise or [arr for other, arr in eval_noise if other != spk]
                            if _cond in ("tv_10db", "living_room")
                            else []
                        )
                        for idx, c in enumerate(partition.test_clips.get(spk, ())):
                            if _cond in ("tv_10db", "living_room") and not noise_pool:
                                _skipped[0] += 1
                                continue
                            clip = _read_clip(c.path, unreadable)
                            if clip is None or clip.size == 0:
                                continue
                            rng = np.random.default_rng(_seed_for(config.seed, _cond, spk, idx))
                            y = degrade_clip(_cond, clip, noise_pool=noise_pool, rng=rng, ffmpeg_bin=ffmpeg_bin)
                            if y is None or y.size == 0:
                                _skipped[0] += 1
                                continue
                            yield TestItem(
                                speaker=spk if spk in _members else None,
                                source_speaker=spk,
                                pcm=to_pcm16(y),
                                seconds=y.size / SR,
                            )

                row, row_counts, g_map, i_map = asyncio.run(
                    _eval_items(
                        hh_store,
                        hh_accounts,
                        _iter_hh(),
                        timed,
                        eer_only=eer_only,
                        seed=config.seed,
                        label=f"{out_name}_{h_idx}",
                    )
                )
                failed_tot += row["failed_clips"]
                if eer_only:
                    n_enr_eer += row["n_enrolled"]
                    n_unenr_eer += row["n_unenrolled"]
                else:
                    hh_counts.append(row_counts)
                    for lvl in SENSITIVITY:
                        n_enr_tot[lvl] += row["by_strictness"][lvl]["n_enrolled"]
                        n_unenr_tot[lvl] += row["by_strictness"][lvl]["n_unenrolled"]
                for spk, vals in g_map.items():
                    gen_all.setdefault(spk, []).extend(vals)
                for spk, vals in i_map.items():
                    imp_all.setdefault(spk, []).extend(vals)
                hh_meta.append(
                    {
                        "n_members": len(members),
                        "mean_pair_sim": round(mean_sim, 4),
                        "max_pair_sim": round(max_sim, 4),
                    }
                )
            if eer_only:
                slices_out[out_name] = {
                    "eer": _eer_summary(gen_all, imp_all, seed=_seed_for(config.seed, out_name, "eer")),
                    "eer_only": True,
                    "n_trials": n_enr_eer + n_unenr_eer,
                    "n_enrolled": n_enr_eer,
                    "n_unenrolled": n_unenr_eer,
                    "households": hh_meta,
                    "skipped_clips": skipped_hh[0],
                    "failed_clips": failed_tot,
                    "cpu_ms": timed.cpu_stats(out_name),
                }
            else:
                slices_out[out_name] = {
                    "eer": _eer_summary(gen_all, imp_all, seed=_seed_for(config.seed, out_name, "eer")),
                    "eer_only": False,
                    "by_strictness": _merge_level_counts(
                        hh_counts, n_enr_tot, n_unenr_tot, seed=config.seed, label=out_name
                    ),
                    "households": hh_meta,
                    "skipped_clips": skipped_hh[0],
                    "failed_clips": failed_tot,
                    "cpu_ms": timed.cpu_stats(out_name),
                }

    cohort_noise.clear()
    eval_noise.clear()

    return {
        "model": model,
        "norm": norm_info,
        "enroll_seconds_used": {
            "min": min(enrol_seconds_used.values()),
            "max": max(enrol_seconds_used.values()),
            "mean": round(float(np.mean(list(enrol_seconds_used.values()))), 2),
        },
        "enrol_skipped": len(enrol_skipped),
        "unreadable_clips": unreadable[0],
        "enroll_cpu_ms": timed.cpu_stats("enroll"),
        "slices": slices_out,
    }


def run_benchmark(
    root: Path,
    config: BenchConfig,
    *,
    embed_loader: EmbedLoader = load_embedder,
) -> dict[str, Any]:
    """Run the voice-id benchmark over ``root`` for all requested models."""
    corpus = discover_corpus(root)
    partition = partition_speakers(
        corpus,
        enroll_seconds=config.enroll_seconds,
        seed=config.seed,
        norm=config.norm,
        cohort_size=config.cohort_size,
        cohort_root=config.cohort_root,
        unenrolled_fraction=config.unenrolled_fraction,
        max_clips_per_speaker=config.max_clips_per_speaker,
    )

    has_opus, opus_reason, ffmpeg_bin = opus_status() if config.include_opus else (False, "disabled by --no-opus", None)
    slice_names: list[str] = [
        "whole",
        *(f"crop_{s}s" for s in CROP_SECONDS),
        "phone_band_8k",
        *(["phone_opus"] if has_opus else []),
        *AUGMENT_SLICES,
    ]

    model_results: dict[str, Any] = {}
    for model in config.models:
        embed = embed_loader(model)
        model_results[model] = _evaluate_model(
            model,
            embed,
            partition,
            config,
            slice_names,
            ffmpeg_bin,
        )

    notes = [
        "All evaluated speakers use Role.ADULT (public corpora carry no age metadata).",
        "95% confidence intervals use speaker-cluster bootstrap over probe speakers (omitted when < 2 speakers).",
        "Rates of 0/N or N/N show the count and N instead of a collapsed [0.0-0.0] or [100.0-100.0] interval.",
    ]
    if any(mdata["norm"]["mode"] == NormMode.NONE.value for mdata in model_results.values()):
        notes.append("Cosine mode judges each utterance alone (keep_s=0.0, sessions disabled) using VoicePicker and SENSITIVITY.")
    if any(mdata["norm"]["mode"] == NormMode.ASNORM.value for mdata in model_results.values()):
        notes.append(
            "AS-Norm produces z-scores, not cosine similarities: cosine thresholds and margins (SENSITIVITY) "
            "are not applied, so accept/refuse and policy rows are omitted (EER only)."
        )
    for model, mdata in model_results.items():
        if mdata["norm"].get("fallback_reason"):
            notes.append(f"{model}: AS-Norm disabled ({mdata['norm']['fallback_reason']}); used raw cosine.")
        if mdata.get("enrol_skipped"):
            notes.append(f"{model}: {mdata['enrol_skipped']} speaker(s) skipped during enrolment (no qualifying speech).")
        if mdata.get("unreadable_clips"):
            notes.append(f"{model}: {mdata['unreadable_clips']} unreadable clip read(s) skipped.")
    if not has_opus:
        notes.append(f"phone_opus slice left out: {opus_reason}.")

    return {
        "seed": config.seed,
        "enroll_seconds_target": config.enroll_seconds,
        "norm": config.norm.value,
        "opus": {"included": has_opus, "reason": opus_reason},
        "speakers": {
            "cohort": len(partition.cohort),
            "enrolled": len(partition.enrolled),
            "unenrolled": len(partition.unenrolled),
            "skipped": len(partition.skipped),
            "same_session_fallback": len(partition.same_session_fallback),
        },
        "notes": notes,
        "models": model_results,
    }


def _fmt_rate_ci(entry: Mapping[str, Any]) -> str:
    rate = entry.get("rate")
    ci = entry.get("ci95")
    n = entry.get("n", 0)
    count = entry.get("count")
    if rate is None:
        return f"n/a (n={n})"
    if n > 0 and count is not None and (count == 0 or count == n):
        return f"{100 * rate:.1f}% ({count}/{n})"
    if ci is None:
        return f"{100 * rate:.1f}% (n={n})"
    return f"{100 * rate:.1f}% [{100 * ci[0]:.1f}-{100 * ci[1]:.1f}] (n={n})"


def _fmt_eer(entry: Mapping[str, Any]) -> str:
    val = entry.get("value")
    ci = entry.get("ci95")
    if val is None:
        return "n/a"
    if ci is not None and len(ci) == 2 and ci[0] == ci[1] and (val == 0.0 or val == 1.0):
        return f"{100 * val:.1f}% (n={entry.get('n_genuine', 0)}/{entry.get('n_impostor', 0)})"
    if ci is None:
        return f"{100 * val:.1f}%"
    return f"{100 * val:.1f}% [{100 * ci[0]:.1f}-{100 * ci[1]:.1f}]"


def _fmt_ms(entry: Mapping[str, Any]) -> str:
    p50 = entry.get("p50_ms")
    p95 = entry.get("p95_ms")
    if p50 is None or p95 is None:
        return "n/a"
    return f"{p50:.2f}/{p95:.2f}"


def _fmt_cohort_used(norm_info: Mapping[str, Any]) -> str:
    if norm_info.get("mode") == NormMode.ASNORM.value:
        return f"{norm_info.get('cohort_speakers', 0)} speaker(s) (top={norm_info.get('top')})"
    if norm_info.get("fallback_reason"):
        return f"{norm_info.get('cohort_speakers', 0)} usable (AS-Norm disabled: {norm_info['fallback_reason']})"
    return "0 (norm=none)"


def format_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report with per-model, per-slice, per-strictness metrics."""
    spk = report["speakers"]
    fallback = spk.get("same_session_fallback", 0)
    lines = [
        "# Voice ID benchmark",
        "",
        f"- Seed: `{report['seed']}` | Enrolment target: `{report['enroll_seconds_target']}s` | Norm: `{report['norm']}`",
        f"- Speakers: {spk['enrolled']} enrolled ({fallback} same-session fallback), "
        f"{spk['unenrolled']} unenrolled, {spk['cohort']} cohort, {spk['skipped']} skipped",
        f"- Opus slice: {'included' if report['opus']['included'] else 'left out (' + report['opus']['reason'] + ')'}",
    ]
    for note in report.get("notes", ()):
        lines.append(f"- Note: {note}")
    for model, mdata in report["models"].items():
        norm_info = mdata.get("norm", {})
        is_eer_only = norm_info.get("mode") == NormMode.ASNORM.value
        lines.extend([
            "",
            f"## {model}",
            "",
            f"Enrolment used: {mdata['enroll_seconds_used']['mean']}s mean "
            f"({mdata['enroll_seconds_used']['min']}-{mdata['enroll_seconds_used']['max']}s); "
            f"cohort used: {_fmt_cohort_used(norm_info)}; "
            f"embed CPU p50/p95: {_fmt_ms(mdata['enroll_cpu_ms'])} ms.",
        ])
        if is_eer_only:
            lines.extend([
                "",
                "AS-Norm produces z-scores, not cosine similarities: cosine thresholds and margins are not applied, "
                "so accept/refuse and policy rows are omitted (EER only).",
                "",
                "| slice | EER [95% CI] | trials (enrolled/unenrolled) | skipped short | CPU p50/p95 ms |",
                "|---|---|---|---|---|",
            ])
            for slice_name, sdata in mdata["slices"].items():
                eer_s = _fmt_eer(sdata["eer"])
                ms_s = _fmt_ms(sdata["cpu_ms"])
                skipped_s = sdata.get("skipped_clips", 0)
                trials_s = f"{sdata.get('n_trials', 0)} ({sdata.get('n_enrolled', 0)}/{sdata.get('n_unenrolled', 0)})"
                lines.append(f"| {slice_name} | {eer_s} | {trials_s} | {skipped_s} | {ms_s} |")
                if "households" in sdata:
                    sims = [h["mean_pair_sim"] for h in sdata["households"]]
                    lines.append(
                        f"| {slice_name} (meta) | mean pair sim {float(np.mean(sims)):.3f} | "
                        f"{len(sims)} households | - | - |"
                    )
        else:
            lines.extend([
                "",
                "| slice | EER [95% CI] | level | strangers accepted | member taken for another | "
                "right refused | asked X or Y | skipped short | CPU p50/p95 ms |",
                "|---|---|---|---|---|---|---|---|---|",
            ])
            for slice_name, sdata in mdata["slices"].items():
                eer_s = _fmt_eer(sdata["eer"])
                ms_s = _fmt_ms(sdata["cpu_ms"])
                skipped_s = sdata.get("skipped_clips", 0)
                for level_name, ldata in sdata["by_strictness"].items():
                    lines.append(
                        f"| {slice_name} | {eer_s} | {level_name} | "
                        f"{_fmt_rate_ci(ldata['unenrolled_accepted'])} | "
                        f"{_fmt_rate_ci(ldata['enrolled_as_wrong'])} | "
                        f"{_fmt_rate_ci(ldata['right_person_refused'])} | "
                        f"{_fmt_rate_ci(ldata['asked_xy'])} | {skipped_s} | {ms_s} |"
                    )
                if "households" in sdata:
                    sims = [h["mean_pair_sim"] for h in sdata["households"]]
                    lines.append(
                        f"| {slice_name} (meta) | mean pair sim {float(np.mean(sims)):.3f} | "
                        f"{len(sims)} households | - | - | - | - | - | - |"
                    )
    return "\n".join(lines) + "\n"
