"""Error rates and threshold calibration for the identity policy (pure numpy)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from onmysayso_voice.speakerid.policy import Decision, Policy, Role, Tier, decide


@dataclass(frozen=True)
class Trial:
    """One test utterance. ``speaker`` None is a speaker outside the household: ``role`` None is a guest, ``role``
    CHILD is an unenrolled (visiting) child."""

    speaker: str | None
    role: Role | None
    scores: dict[str, float]
    seconds: float
    tags: tuple[str, ...] = ()  # e.g. ("clean", "1-2s")


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def metrics(trials: list[Trial], roles: dict[str, Role], policy: Policy) -> dict[str, float | int | None]:
    """The rates that matter for privacy. ``child_as_adult`` is the critical one (false accept).

    ``child_unknown`` is the share of child clips with no accepted identity (safe fallback, tier RESTRICTED).
    Denominators: child_*: trials from child speakers; adult_*: adult speakers; guest_*: unknown speakers.
    ``raw_child_as_adult`` is plain argmax (no threshold, no margin) for comparison with the policy.
    """
    c = defaultdict(int)
    for t in trials:
        d: Decision = decide(t.scores, roles, t.seconds, policy)
        if t.speaker is None and t.role == Role.CHILD:
            c["unenrolled_child"] += 1
            c["unenrolled_child_as_adult"] += d.tier == Tier.ADULT
            c["unenrolled_child_as_member"] += d.label is not None
            continue
        if t.speaker is None:
            c["guest"] += 1
            c["guest_as_member"] += d.label is not None
            c["guest_as_adult"] += d.tier == Tier.ADULT
            continue
        key = t.role.value if t.role else "x"
        c[key] += 1
        best = max(t.scores, key=t.scores.__getitem__) if t.scores else None
        if t.role == Role.CHILD:
            c["child_as_adult"] += d.tier == Tier.ADULT
            c["child_as_teen"] += d.tier == Tier.TEEN
            c["child_as_other_child"] += d.label is not None and d.label != t.speaker and roles[d.label] == Role.CHILD
            c["child_unknown"] += d.label is None
            c["child_correct"] += d.label == t.speaker
            c["raw_child_as_adult"] += best is not None and roles[best] == Role.ADULT
        elif t.role == Role.TEEN:
            c["teen_as_adult"] += d.tier == Tier.ADULT
            c["teen_restricted"] += d.tier == Tier.RESTRICTED
            c["teen_correct"] += d.label == t.speaker
        elif t.role == Role.ADULT:
            c["adult_as_child_or_restricted"] += d.tier == Tier.RESTRICTED
            c["adult_correct"] += d.label == t.speaker
            c["adult_as_other_adult"] += d.label is not None and d.label != t.speaker and roles[d.label] == Role.ADULT
    n = {k: c[k] for k in ("child", "teen", "adult", "guest", "unenrolled_child")}
    return {
        **{f"n_{k}": v for k, v in n.items()},
        "child_as_adult": _rate(c["child_as_adult"], n["child"]),
        "child_as_teen": _rate(c["child_as_teen"], n["child"]),
        "child_as_other_child": _rate(c["child_as_other_child"], n["child"]),
        "child_unknown": _rate(c["child_unknown"], n["child"]),
        "child_correct": _rate(c["child_correct"], n["child"]),
        "raw_child_as_adult": _rate(c["raw_child_as_adult"], n["child"]),
        "teen_as_adult": _rate(c["teen_as_adult"], n["teen"]),
        "adult_restricted": _rate(c["adult_as_child_or_restricted"], n["adult"]),
        "adult_correct": _rate(c["adult_correct"], n["adult"]),
        "guest_as_member": _rate(c["guest_as_member"], n["guest"]),
        "guest_as_adult": _rate(c["guest_as_adult"], n["guest"]),
        "unenrolled_child_as_adult": _rate(c["unenrolled_child_as_adult"], n["unenrolled_child"]),
        "unenrolled_child_as_member": _rate(c["unenrolled_child_as_member"], n["unenrolled_child"]),
    }


def by_tag(trials: list[Trial], roles: dict[str, Role], policy: Policy) -> dict[str, dict]:
    groups: dict[str, list[Trial]] = defaultdict(list)
    for t in trials:
        for tag in t.tags:
            groups[tag].append(t)
    return {k: metrics(v, roles, policy) for k, v in sorted(groups.items())}


def calibrate(trials: list[Trial], roles: dict[str, Role], *, max_child_as_adult: float = 0.0,
              max_child_as_teen: float = 0.0, max_guest_as_member: float = 0.05, max_teen_as_adult: float = 0.05,
              max_guest_as_adult: float | None = 0.0, max_unenrolled_child_as_adult: float | None = 0.0,
              min_seconds: float = 0.0, short_bonus: float = 0.0, allow_unmet_caps: bool = False) -> Policy:
    """Grid search: among policies meeting the safety caps on ``trials``, pick the one with the fewest adults
    sent to RESTRICTED. If none meets them this RAISES: a policy that misses a cap is not a calibration. With
    ``allow_unmet_caps=True`` (tooling that only wants a best effort, and says so in its output) it returns the policy
    with the lowest (child_as_adult, unenrolled_child_as_adult, guest_as_adult, child_as_teen, guest_as_member).
    No scores at all always raises.
    A capped group with no trials would pass its cap for free, so that raises instead of fitting without evidence.
    ``max_guest_as_adult`` and ``max_unenrolled_child_as_adult`` (default 0, ``None`` turns a cap off) cap an outsider
    who gets the ADULT tier with or without a name, which ``max_guest_as_member`` alone does not (two adults close
    together give an adult tier with no name)."""
    have = {"child": any(t.role == Role.CHILD and t.speaker is not None for t in trials),
            "guest": any(t.speaker is None and t.role is None for t in trials),
            "teen": any(t.role == Role.TEEN for t in trials) or Role.TEEN not in roles.values()}
    if max_unenrolled_child_as_adult is not None:
        have["unenrolled child"] = any(t.speaker is None and t.role == Role.CHILD for t in trials)
    if missing := [g for g, ok in have.items() if not ok]:
        raise ValueError(f"calibration needs trials from every capped group; none for: {', '.join(missing)}")
    scores = np.array([s for t in trials for s in t.scores.values()])
    if scores.size == 0:
        raise ValueError("calibration has no scores: nothing to fit a threshold to")
    best: tuple | None = None
    fallback: tuple | None = None
    for thr in np.quantile(scores, np.linspace(0.3, 0.995, 40)):
        for mar in (0.02, 0.05, 0.08, 0.12, 0.2):  # never 0: the near-best rule is the child-safety backstop
            p = Policy(float(thr), mar, min_seconds, 2.0, short_bonus)
            m = metrics(trials, roles, p)
            ca, ct, gm = (m["child_as_adult"] or 0.0), (m["child_as_teen"] or 0.0), (m["guest_as_member"] or 0.0)
            ta, ar = (m["teen_as_adult"] or 0.0), (m["adult_restricted"] or 0.0)
            ga, ua = (m["guest_as_adult"] or 0.0), (m["unenrolled_child_as_adult"] or 0.0)
            fallback = min(fallback or (9, 9, 9, 9, 9, 9, p), (ca, ua, ga, ct, gm, ar, p), key=lambda x: x[:6])
            if ca <= max_child_as_adult and ct <= max_child_as_teen and gm <= max_guest_as_member \
                    and ta <= max_teen_as_adult and (max_guest_as_adult is None or ga <= max_guest_as_adult) \
                    and (max_unenrolled_child_as_adult is None or ua <= max_unenrolled_child_as_adult):
                if best is None or ar < best[0]:
                    best = (ar, p)
    if best:
        return best[1]
    if not allow_unmet_caps:
        raise ValueError("no policy meets the caps on these trials (child_as_adult, unenrolled_child_as_adult, guest_as_adult, "
                         "child_as_teen, guest_as_member, teen_as_adult); pass allow_unmet_caps=True for a best effort")
    assert fallback is not None, "the threshold grid is never empty"
    return fallback[6]


def eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    g = np.sort(np.asarray(genuine, dtype=np.float64).ravel())
    im = np.sort(np.asarray(impostor, dtype=np.float64).ravel())
    if g.size == 0 or im.size == 0:
        raise ValueError("eer needs at least one genuine and one impostor score")
    ths = np.sort(np.concatenate([g, im]))
    fa = (im.size - np.searchsorted(im, ths, side="left")) / im.size
    fr = np.searchsorted(g, ths, side="left") / g.size
    i = int(np.argmin(np.abs(fa - fr)))
    return float((fa[i] + fr[i]) / 2)
