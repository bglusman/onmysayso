"""Core benchmark runner reusing speakerid policy, picker, evaluation, embedders, and augment."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evals.scorecard.compare import wilson_interval
from evals.voice_id.audio import SR, clip_duration_s, degrade_clip, discover_corpus, opus_status, read_16k, to_pcm16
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
UNKNOWN_ACCOUNT = "unknown"

EmbedFn = Callable[[np.ndarray], np.ndarray]
EmbedLoader = Callable[[str], EmbedFn]


@dataclass(frozen=True)
class BenchConfig:
    enroll_seconds: float = DEFAULT_ENROLL_SECONDS
    seed: int = 0
    norm: str = "none"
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


@dataclass(frozen=True)
class SpeakerPartition:
    cohort: tuple[str, ...]
    enrolled: tuple[str, ...]
    unenrolled: tuple[str, ...]
    enrol_clips: dict[str, tuple[Clip, ...]]
    test_clips: dict[str, tuple[Clip, ...]]
    cohort_clips: dict[str, tuple[Clip, ...]]
    skipped: dict[str, str]


@dataclass(frozen=True)
class TestItem:
    speaker: str | None  # None for unenrolled speakers (outsiders)
    source_speaker: str
    audio: np.ndarray
    pcm: bytes
    seconds: float


class _NormProfileStore(ProfileStore):
    """ProfileStore whose ``scores()`` delegates to an optional score normalizer."""

    def __init__(self, base: ProfileStore, scorer: Callable[[np.ndarray, np.ndarray], float]) -> None:
        super().__init__(
            roles=dict(base.roles),
            _prints={k: list(v) for k, v in base._prints.items()},
            _clips={k: list(v) for k, v in base._clips.items()},
            _next_group=base._next_group,
        )
        self._scorer = scorer

    def scores(self, emb: np.ndarray, *, channel: VoiceChannel = VoiceChannel.HOUSE) -> dict[str, float]:
        out: dict[str, float] = {}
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


def _split_enrol_test(clips: list[Clip], enroll_seconds: float) -> tuple[list[Clip], list[Clip]] | None:
    """Split a speaker's clips at file boundaries so enrol and test share zero files."""
    enrol: list[Clip] = []
    total = 0.0
    i = 0
    while i < len(clips) and total < enroll_seconds:
        enrol.append(clips[i])
        total += clips[i].duration_s
        i += 1
    rest = clips[i:]
    if not enrol or total < enroll_seconds or not rest:
        return None
    return enrol, rest


def partition_speakers(
    corpus: Mapping[str, Sequence[Path]],
    *,
    enroll_seconds: float = DEFAULT_ENROLL_SECONDS,
    seed: int = 0,
    norm: str = "none",
    cohort_size: int | None = None,
    cohort_root: Path | None = None,
    unenrolled_fraction: float = DEFAULT_UNENROLLED_FRACTION,
    max_clips_per_speaker: int | None = None,
) -> SpeakerPartition:
    """Deterministically partition speakers into disjoint cohort, enrolled, and unenrolled sets."""
    if norm not in ("none", "asnorm"):
        raise ValueError(f"norm must be 'none' or 'asnorm', got {norm!r}")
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

    if norm == "asnorm":
        if cohort_root is not None:
            cohort_corpus = discover_corpus(cohort_root)
            overlap = sorted(set(cohort_corpus) & set(all_speakers))
            if overlap:
                raise ValueError(f"cohort speakers overlap evaluated speakers: {', '.join(overlap)}")
            for spk in sorted(cohort_corpus):
                paths = list(cohort_corpus[spk])
                np.random.default_rng(_seed_for(seed, "cohort", spk)).shuffle(paths)
                if max_clips_per_speaker is not None:
                    paths = paths[:max_clips_per_speaker]
                cohort_clips[spk] = tuple(Clip(spk, p, clip_duration_s(p)) for p in paths)
            cohort = sorted(cohort_corpus)
            eval_pool = list(all_speakers)
        else:
            want = cohort_size if cohort_size is not None else max(1, len(all_speakers) // 3)
            if want <= 0 or want >= len(all_speakers) - 1:
                raise ValueError(
                    f"cohort_size={want} leaves too few speakers for evaluation (total={len(all_speakers)})"
                )
            cohort = sorted(all_speakers[:want])
            eval_pool = list(all_speakers[want:])
            for spk in cohort:
                paths = list(corpus[spk])
                np.random.default_rng(_seed_for(seed, "cohort", spk)).shuffle(paths)
                if max_clips_per_speaker is not None:
                    paths = paths[:max_clips_per_speaker]
                cohort_clips[spk] = tuple(Clip(spk, p, clip_duration_s(p)) for p in paths)
    else:
        eval_pool = list(all_speakers)

    speaker_clips: dict[str, list[Clip]] = {}
    for spk in eval_pool:
        paths = list(corpus[spk])
        np.random.default_rng(_seed_for(seed, "clips", spk)).shuffle(paths)
        if max_clips_per_speaker is not None:
            paths = paths[:max_clips_per_speaker]
        clips = [Clip(spk, p, clip_duration_s(p)) for p in paths]
        speaker_clips[spk] = clips

    can_enrol: list[str] = []
    cannot_enrol: list[str] = []
    splits: dict[str, tuple[list[Clip], list[Clip]]] = {}
    for spk in eval_pool:
        sp = _split_enrol_test(speaker_clips[spk], enroll_seconds)
        if sp is None:
            cannot_enrol.append(spk)
        else:
            can_enrol.append(spk)
            splits[spk] = sp

    total_eval = len(eval_pool)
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
    for spk in can_enrol:
        if len(unenrolled) < target_unenrolled and len(can_enrol) - (len(enrolled)) > 1:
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

    _assert_disjoint(cohort, enrolled, unenrolled, enrol_clips, test_clips)
    return SpeakerPartition(
        cohort=tuple(cohort),
        enrolled=tuple(enrolled),
        unenrolled=tuple(unenrolled),
        enrol_clips=enrol_clips,
        test_clips=test_clips,
        cohort_clips=cohort_clips,
        skipped=skipped,
    )


def _assert_disjoint(
    cohort: Sequence[str],
    enrolled: Sequence[str],
    unenrolled: Sequence[str],
    enrol_clips: Mapping[str, Sequence[Clip]],
    test_clips: Mapping[str, Sequence[Clip]],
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


def load_asnorm(cohort: np.ndarray, top: int) -> Any:
    """Lazily import and construct ``onmysayso_voice.speakerid.score_norm.AsNorm``."""
    from onmysayso_voice.speakerid.score_norm import AsNorm  # pyright: ignore[reportMissingImports]

    return AsNorm(cohort, top=top)


def _rate_ci(num: int, den: int) -> dict[str, Any]:
    if den <= 0:
        return {"count": 0, "n": 0, "rate": None, "ci95": None}
    rate = num / den
    lo, hi = wilson_interval(rate, den)
    return {"count": num, "n": den, "rate": round(rate, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def _eer_summary(genuine: list[float], impostor: list[float]) -> dict[str, Any]:
    if not genuine or not impostor:
        return {"value": None, "n_genuine": len(genuine), "n_impostor": len(impostor), "ci95": None}
    val = eer(np.asarray(genuine, dtype=np.float64), np.asarray(impostor, dtype=np.float64))
    n_eff = min(len(genuine), len(impostor))
    lo, hi = wilson_interval(val, n_eff)
    return {
        "value": round(val, 4),
        "n_genuine": len(genuine),
        "n_impostor": len(impostor),
        "ci95": [round(lo, 4), round(hi, 4)],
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
) -> ProfileStore:
    base = ProfileStore()
    for spk in speakers:
        base.enroll(spk, Role.ADULT, list(enrol_embs[spk]), channel=VoiceChannel.HOUSE)
    if normalizer is None:
        return base
    return _NormProfileStore(base, lambda enrolled, test: float(normalizer.score(enrolled, test)))


async def _eval_items(
    store: ProfileStore,
    accounts: Mapping[str, str],
    items: Sequence[TestItem],
    embed: EmbedFn,
) -> dict[str, Any]:
    genuine: list[float] = []
    impostor: list[float] = []
    trials: list[Trial] = []
    for item in items:
        emb = embed(samples_of(item.pcm))
        scores = store.scores(emb, channel=VoiceChannel.HOUSE)
        trials.append(Trial(item.speaker, Role.ADULT if item.speaker is not None else None, scores, item.seconds))
        for name, sc in scores.items():
            if item.speaker is not None and name == item.speaker:
                genuine.append(sc)
            else:
                impostor.append(sc)

    by_level: dict[str, dict[str, Any]] = {}
    for level_name, limits in SENSITIVITY.items():
        picker = VoicePicker(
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
        n_enr = 0
        n_unenr = 0
        right_refused = 0
        enrolled_wrong = 0
        unenrolled_acc = 0
        asked_enr = 0
        asked_unenr = 0
        for item in items:
            account = await picker.pick(item.pcm, fresh=True)
            is_xy = picker.known_by.why == "between_two"
            if item.speaker is not None:
                n_enr += 1
                if account != accounts[item.speaker]:
                    right_refused += 1
                    if account != UNKNOWN_ACCOUNT:
                        enrolled_wrong += 1
                if is_xy:
                    asked_enr += 1
            else:
                n_unenr += 1
                if account != UNKNOWN_ACCOUNT:
                    unenrolled_acc += 1
                if is_xy:
                    asked_unenr += 1
        by_level[level_name] = {
            "n_trials": n_enr + n_unenr,
            "n_enrolled": n_enr,
            "n_unenrolled": n_unenr,
            "wrong_person_accepted": _rate_ci(unenrolled_acc + enrolled_wrong, n_enr + n_unenr),
            "unenrolled_accepted": _rate_ci(unenrolled_acc, n_unenr),
            "enrolled_as_wrong": _rate_ci(enrolled_wrong, n_enr),
            "right_person_refused": _rate_ci(right_refused, n_enr),
            "asked_xy": _rate_ci(asked_enr + asked_unenr, n_enr + n_unenr),
            "asked_xy_enrolled": _rate_ci(asked_enr, n_enr),
            "asked_xy_unenrolled": _rate_ci(asked_unenr, n_unenr),
        }

    balanced = SENSITIVITY["balanced"]
    policy_metrics = metrics(trials, store.roles, Policy(threshold=balanced.threshold, margin=balanced.margin))
    return {
        "eer": _eer_summary(genuine, impostor),
        "by_strictness": by_level,
        "balanced_policy_metrics": policy_metrics,
    }


def _merge_level_counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level_name in SENSITIVITY:
        n_enr = sum(r["by_strictness"][level_name]["n_enrolled"] for r in rows)
        n_unenr = sum(r["by_strictness"][level_name]["n_unenrolled"] for r in rows)
        wrong_total = sum(r["by_strictness"][level_name]["wrong_person_accepted"]["count"] for r in rows)
        unenr_acc = sum(r["by_strictness"][level_name]["unenrolled_accepted"]["count"] for r in rows)
        enr_wrong = sum(r["by_strictness"][level_name]["enrolled_as_wrong"]["count"] for r in rows)
        refused = sum(r["by_strictness"][level_name]["right_person_refused"]["count"] for r in rows)
        xy_total = sum(r["by_strictness"][level_name]["asked_xy"]["count"] for r in rows)
        xy_enr = sum(r["by_strictness"][level_name]["asked_xy_enrolled"]["count"] for r in rows)
        xy_unenr = sum(r["by_strictness"][level_name]["asked_xy_unenrolled"]["count"] for r in rows)
        out[level_name] = {
            "n_trials": n_enr + n_unenr,
            "n_enrolled": n_enr,
            "n_unenrolled": n_unenr,
            "wrong_person_accepted": _rate_ci(wrong_total, n_enr + n_unenr),
            "unenrolled_accepted": _rate_ci(unenr_acc, n_unenr),
            "enrolled_as_wrong": _rate_ci(enr_wrong, n_enr),
            "right_person_refused": _rate_ci(refused, n_enr),
            "asked_xy": _rate_ci(xy_total, n_enr + n_unenr),
            "asked_xy_enrolled": _rate_ci(xy_enr, n_enr),
            "asked_xy_unenrolled": _rate_ci(xy_unenr, n_unenr),
        }
    return out


def _evaluate_model(
    model: str,
    embed: EmbedFn,
    partition: SpeakerPartition,
    raw_test: Mapping[str, Sequence[np.ndarray]],
    raw_enrol: Mapping[str, Sequence[np.ndarray]],
    raw_cohort: Mapping[str, Sequence[np.ndarray]],
    config: BenchConfig,
    slice_names: Sequence[str],
    ffmpeg_bin: str | None,
) -> dict[str, Any]:
    timed = _TimedEmbedder(embed)

    # Enrol using picker.learn (real piece slicing and MIN_RMS rule), capturing piece embeddings.
    timed.set_bucket("enroll")
    enrol_embs: dict[str, list[np.ndarray]] = {}
    enrol_seconds_used: dict[str, float] = {}
    enrol_store = ProfileStore()
    for spk in partition.enrolled:
        collected: list[np.ndarray] = []

        def _collect(piece: np.ndarray, _c: list[np.ndarray] = collected) -> np.ndarray:
            vec = timed(piece)
            _c.append(vec)
            return vec

        used = learn(enrol_store, spk, Role.ADULT, list(raw_enrol[spk]), _collect, channel=VoiceChannel.HOUSE)
        enrol_embs[spk] = collected
        enrol_seconds_used[spk] = round(used, 2)

    normalizer: Any | None = None
    norm_info: dict[str, Any] = {"mode": config.norm}
    if config.norm == "asnorm":
        timed.set_bucket("cohort")
        cohort_vecs: list[np.ndarray] = []
        for spk in partition.cohort:
            spk_vecs = [timed(clip) for clip in raw_cohort[spk] if clip.size > 0]
            if spk_vecs:
                mean_vec = np.mean(spk_vecs, axis=0)
                mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-12)
                cohort_vecs.append(mean_vec)
        if not cohort_vecs:
            raise ValueError("asnorm requested but no cohort embeddings could be computed")
        cohort_mat = np.stack(cohort_vecs, axis=0)
        eff_top = min(config.asnorm_top, len(cohort_vecs))
        normalizer = load_asnorm(cohort_mat, top=eff_top)
        norm_info["cohort_speakers"] = len(cohort_vecs)
        norm_info["top"] = eff_top

    store = _make_store(partition.enrolled, enrol_embs, normalizer)
    accounts = {spk: f"acct-{spk}" for spk in partition.enrolled}

    # Build babble noise pool from cohort clips when available, else other speakers' clips (never the target speaker).
    cohort_pool = [clip for spk in partition.cohort for clip in raw_cohort[spk] if clip.size > 0]

    slices_out: dict[str, Any] = {}
    whole_items: list[TestItem] = []

    for slice_name in slice_names:
        timed.set_bucket(slice_name)
        items: list[TestItem] = []
        skipped_short = 0
        eval_speakers = list(partition.enrolled) + list(partition.unenrolled)
        for spk in eval_speakers:
            is_enrolled = spk in partition.enrolled
            noise_pool = cohort_pool or [
                c for other in eval_speakers if other != spk for c in raw_test[other] if c.size > 0
            ]
            for idx, clip in enumerate(raw_test[spk]):
                if slice_name in ("tv_10db", "living_room") and not noise_pool:
                    skipped_short += 1
                    continue
                rng = np.random.default_rng(_seed_for(config.seed, slice_name, spk, idx))
                y = degrade_clip(slice_name, clip, noise_pool=noise_pool, rng=rng, ffmpeg_bin=ffmpeg_bin)
                if y is None or y.size == 0:
                    skipped_short += 1
                    continue
                items.append(
                    TestItem(
                        speaker=spk if is_enrolled else None,
                        source_speaker=spk,
                        audio=y,
                        pcm=to_pcm16(y),
                        seconds=y.size / SR,
                    )
                )
        if slice_name == "whole":
            whole_items = items
        res = asyncio.run(_eval_items(store, accounts, items, timed))
        res["skipped_clips"] = skipped_short
        res["cpu_ms"] = timed.cpu_stats(slice_name)
        slices_out[slice_name] = res

    # Slice 5: closest-pair households alongside random households (built from enrolment embeddings only).
    enrol_means = {spk: enrol_store.prints_of(spk, VoiceChannel.HOUSE)[0] for spk in partition.enrolled}
    households = build_households(
        enrol_means,
        household_size=config.household_size,
        n_households=config.n_households,
        seed=config.seed,
    )
    for kind in ("closest", "random"):
        hh_rows: list[dict[str, Any]] = []
        hh_meta: list[dict[str, Any]] = []
        gen_all: list[float] = []
        imp_all: list[float] = []
        for _, members, mean_sim, max_sim in (h for h in households if h[0] == kind):
            hh_store = _make_store(members, enrol_embs, normalizer)
            hh_accounts = {m: f"acct-{m}" for m in members}
            member_set = set(members)
            hh_items = [
                TestItem(
                    speaker=it.source_speaker if it.source_speaker in member_set else None,
                    source_speaker=it.source_speaker,
                    audio=it.audio,
                    pcm=it.pcm,
                    seconds=it.seconds,
                )
                for it in whole_items
            ]
            row = asyncio.run(_eval_items(hh_store, hh_accounts, hh_items, timed))
            hh_rows.append(row)
            hh_meta.append(
                {
                    "n_members": len(members),
                    "mean_pair_sim": round(mean_sim, 4),
                    "max_pair_sim": round(max_sim, 4),
                }
            )
            for it in hh_items:
                sc = hh_store.scores(timed(samples_of(it.pcm)), channel=VoiceChannel.HOUSE)
                for name, val in sc.items():
                    if it.speaker is not None and name == it.speaker:
                        gen_all.append(val)
                    else:
                        imp_all.append(val)
        if hh_rows:
            slices_out[f"household_{kind}"] = {
                "eer": _eer_summary(gen_all, imp_all),
                "by_strictness": _merge_level_counts(hh_rows),
                "households": hh_meta,
                "cpu_ms": timed.cpu_stats("whole"),
            }

    return {
        "model": model,
        "norm": norm_info,
        "enroll_seconds_used": {
            "min": min(enrol_seconds_used.values()),
            "max": max(enrol_seconds_used.values()),
            "mean": round(float(np.mean(list(enrol_seconds_used.values()))), 2),
        },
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

    raw_enrol = {spk: [read_16k(c.path) for c in partition.enrol_clips[spk]] for spk in partition.enrolled}
    raw_test = {spk: [read_16k(c.path) for c in clips] for spk, clips in partition.test_clips.items()}
    raw_cohort = {spk: [read_16k(c.path) for c in clips] for spk, clips in partition.cohort_clips.items()}

    model_results: dict[str, Any] = {}
    for model in config.models:
        embed = embed_loader(model)
        model_results[model] = _evaluate_model(
            model,
            embed,
            partition,
            raw_test,
            raw_enrol,
            raw_cohort,
            config,
            slice_names,
            ffmpeg_bin,
        )

    notes = [
        "All evaluated speakers use Role.ADULT (public corpora carry no age metadata).",
        "Each utterance is judged alone (keep_s=0.0, sessions disabled) using VoicePicker and SENSITIVITY.",
    ]
    if config.norm == "asnorm":
        notes.append("SENSITIVITY thresholds are cosine-scale defaults; compare AS-Norm results primarily via EER.")
    if not has_opus:
        notes.append(f"phone_opus slice left out: {opus_reason}.")

    return {
        "seed": config.seed,
        "enroll_seconds_target": config.enroll_seconds,
        "norm": config.norm,
        "opus": {"included": has_opus, "reason": opus_reason},
        "speakers": {
            "cohort": len(partition.cohort),
            "enrolled": len(partition.enrolled),
            "unenrolled": len(partition.unenrolled),
            "skipped": len(partition.skipped),
        },
        "notes": notes,
        "models": model_results,
    }


def _fmt_rate_ci(entry: Mapping[str, Any]) -> str:
    rate = entry.get("rate")
    ci = entry.get("ci95")
    n = entry.get("n", 0)
    if rate is None or ci is None:
        return f"n/a (n={n})"
    return f"{100 * rate:.1f}% [{100 * ci[0]:.1f}-{100 * ci[1]:.1f}] (n={n})"


def _fmt_eer(entry: Mapping[str, Any]) -> str:
    val = entry.get("value")
    ci = entry.get("ci95")
    if val is None or ci is None:
        return "n/a"
    return f"{100 * val:.1f}% [{100 * ci[0]:.1f}-{100 * ci[1]:.1f}]"


def _fmt_ms(entry: Mapping[str, Any]) -> str:
    p50 = entry.get("p50_ms")
    p95 = entry.get("p95_ms")
    if p50 is None or p95 is None:
        return "n/a"
    return f"{p50:.2f}/{p95:.2f}"


def format_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report with per-model, per-slice, per-strictness metrics."""
    spk = report["speakers"]
    lines = [
        "# Voice ID benchmark",
        "",
        f"- Seed: `{report['seed']}` | Enrolment target: `{report['enroll_seconds_target']}s` | Norm: `{report['norm']}`",
        f"- Speakers: {spk['enrolled']} enrolled, {spk['unenrolled']} unenrolled, {spk['cohort']} cohort, {spk['skipped']} skipped",
        f"- Opus slice: {'included' if report['opus']['included'] else 'left out (' + report['opus']['reason'] + ')'}",
    ]
    for note in report.get("notes", ()):
        lines.append(f"- Note: {note}")
    for model, mdata in report["models"].items():
        lines.extend([
            "",
            f"## {model}",
            "",
            f"Enrolment used: {mdata['enroll_seconds_used']['mean']}s mean "
            f"({mdata['enroll_seconds_used']['min']}-{mdata['enroll_seconds_used']['max']}s); "
            f"embed CPU p50/p95: {_fmt_ms(mdata['enroll_cpu_ms'])} ms.",
            "",
            "| slice | EER [95% CI] | level | wrong accepted | right refused | asked X or Y | CPU p50/p95 ms |",
            "|---|---|---|---|---|---|---|",
        ])
        for slice_name, sdata in mdata["slices"].items():
            eer_s = _fmt_eer(sdata["eer"])
            ms_s = _fmt_ms(sdata["cpu_ms"])
            for level_name, ldata in sdata["by_strictness"].items():
                lines.append(
                    f"| {slice_name} | {eer_s} | {level_name} | "
                    f"{_fmt_rate_ci(ldata['wrong_person_accepted'])} | "
                    f"{_fmt_rate_ci(ldata['right_person_refused'])} | "
                    f"{_fmt_rate_ci(ldata['asked_xy'])} | {ms_s} |"
                )
            if "households" in sdata:
                sims = [h["mean_pair_sim"] for h in sdata["households"]]
                lines.append(
                    f"| {slice_name} (meta) | mean pair sim {float(np.mean(sims)):.3f} | "
                    f"{len(sims)} households | - | - | - | - |"
                )
    return "\n".join(lines) + "\n"
