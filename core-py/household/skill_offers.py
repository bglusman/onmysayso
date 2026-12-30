"""Overlapping-skill clash groups, parallel dry-run offers, pending choice store, and overlap report."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from onmysayso_voice.speakerid.access import DeviceProfile

from household.decisions import SkillChoiceFacts, decide, unwrap_decision
from household.llm import CancelHandle
from household.policy import TurnDecision
from household.skill_spec import (
    OFFER_REASON_RANK, ROUTER_PICK_REASON, SILENT_REASON, DryRunCancel, DryRunContext, Offer,
    OfferReason, Skill, SkillRegistry, SkillResult,
)

log = logging.getLogger(__name__)
DEFAULT_OFFER_TIMEOUT_S, PENDING_OFFER_TTL_S, PENDING_OFFER_MAX_ENTRIES, MAX_ASK_CHOICES = 0.8, 60.0, 256, 3
OFFER_POOL_WORKERS = 8

_POOL_LOCK = threading.Lock()
_OFFER_POOL: ThreadPoolExecutor | None = None
_BUSY_LOCK = threading.Lock()
_BUSY_COND = threading.Condition(_BUSY_LOCK)
_BUSY_SKILLS: set[tuple[str, int]] = set()


class _CondEvent(threading.Event):
    def set(self) -> None:
        super().set()
        with _BUSY_COND:
            _BUSY_COND.notify_all()


_SLOT_RE = re.compile(r"""\{[^{}]+\}|<[^<>]+>|["'][^"']+["']""")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_SLOT_TOKEN_RE = re.compile(r"\{x\}|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_LEAD_Q_WORDS = frozenset({"what", "how", "is", "are", "do", "does", "can", "could", "would", "where", "when", "who", "why"})
_NO_GROUP_LEADS = frozenset({"stop", "cancel", "pause", "resume", "next", "undo", "what", "when", "how"})
_VERB_PARTICLES = frozenset({"to", "on", "off", "up", "down", "out", "in", "for", "at", "about", "into", "over", "back"})
_VERB_OBJ_PARTICLES = _VERB_PARTICLES | {"me"}
_DETS = frozenset({"a", "an", "the", "some", "my", "all", "this", "that"})
_TAIL_PREPS = frozenset({"to", "for", "in", "on", "at", "from", "into", "with"})
_DET_BEFORE_SLOT_RE = re.compile(r"\b(?:a|an|the|some)\s+\{x\}")
_YES = frozenset({"yes", "yeah", "yep", "yup", "sure", "ok", "okay"})
_NO = frozenset({"no", "nope", "nah", "cancel", "neither", "never mind", "nevermind"})
_ORD_RE = re.compile(r"^(?:the\s+)?(first|second|third|last)(?:\s+one)?$")
_ORD_IDX = {"first": 0, "second": 1, "third": 2, "last": -1}
_OTHER_RU_RE = re.compile(r"^(?:(?:no|nope|nah)(?:,\s*|\s+))?(?:the\s+)?other\s+one$")
_ASK_LEAD_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|yup)(?:,\s*|\s+))?(?:(?:i\s+want|i\s+meant|i'd\s+like|play|read|give\s+me|put\s+on)\s+)?(.+)$"
)
_NO_KIND_RE = re.compile(
    r"^(?:no|nope|nah)(?:,\s*(?:(?:i\s+meant|i\s+want|i'd\s+like|play|read|give\s+me|put\s+on)\s+)?|"
    r"\s+(?:(?:i\s+meant|i\s+want|i'd\s+like|play|read|give\s+me|put\s+on)\s+|(?=the\s+)))(.+)$"
)
_NOT_PAIR_RE = re.compile(r"^not\s+([^,]+?)\s*,\s*([^,]+)$")
_NOT_KIND_RE = re.compile(r"^(?:(?:no|nope|nah)(?:,\s*|\s+))?not\s+([^,]+)$")
_PLEASE_LEAD = re.compile(r"^please(?:,\s*|\s+)")
_POLITE_TAIL = re.compile(r"(?:(?:,\s*|\s+)(?:please|thanks))+$", re.I)
_REFUSAL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:do|did)\s+not|not|no|don'?t|didn'?t|without|never|nothing|anything\s+but|instead\s+of|rather\s+than)(?![A-Za-z0-9])",
    re.I,
)
_REFUSAL_FILLER = frozenset("a an the i i'd me my it that this one want meant mean like play read give nope nah".split())
_KIND_DET_RE = re.compile(r"(?<![A-Za-z0-9])(?:the|an?|my)\s+$", re.I)
_TITLE_STOP_AFTER = frozenset({"of", "for"})


def _offer_pool() -> ThreadPoolExecutor:
    global _OFFER_POOL
    with _POOL_LOCK:
        if _OFFER_POOL is None:
            _OFFER_POOL = ThreadPoolExecutor(max_workers=OFFER_POOL_WORKERS, thread_name_prefix="skill-offer")
        return _OFFER_POOL


def example_shape(example: str) -> str:
    """Whole-example shape without any model; explicit slots keep trailing words, unbraced uses leading verb phrase."""
    raw = example.strip()
    if not raw:
        return ""
    if _SLOT_RE.search(raw):
        replaced = _SLOT_RE.sub(" {x} ", raw)
        toks = [t if t == "{x}" else t.lower() for t in _SLOT_TOKEN_RE.findall(replaced)]
        return _DET_BEFORE_SLOT_RE.sub("{x}", " ".join(toks)).strip()
    tokens = _WORD_RE.findall(raw)
    if len(tokens) < 2 or tokens[0].lower() in _LEAD_Q_WORDS:
        return " ".join(t.lower() for t in tokens)
    v_end = 2 if len(tokens) > 2 and tokens[1].lower() in _VERB_PARTICLES else 1
    obj_start = v_end + 1 if v_end + 1 < len(tokens) and tokens[v_end].lower() in _DETS else v_end
    tail_idx = next((k for k in range(obj_start + 1, len(tokens)) if tokens[k].lower() in _TAIL_PREPS), None)
    verb = " ".join(t.lower() for t in tokens[:v_end])
    tail = " ".join(t.lower() for t in tokens[tail_idx:]) if tail_idx is not None else ""
    return f"{verb} {{x}} {tail}" if tail else f"{verb} {{x}}"


@dataclass(frozen=True)
class ClashGroup:
    skills: tuple[Skill, ...]
    shapes: tuple[str, ...]
@dataclass(frozen=True)
class OfferKey:
    device: str
    person: str
    tier: str
@dataclass(frozen=True)
class StoredOffer:
    skill_name: str
    label: str
    kinds: tuple[str, ...]
    offer: Offer | None = None
    started_args: Mapping[str, Any] | None = None
    started_result: SkillResult | None = None
@dataclass(frozen=True)
class PendingOffers:
    mode: Literal["ask", "runner_up"]
    choices: tuple[StoredOffer, ...]
    expires_at: float
    sentence: str = ""
    started: StoredOffer | None = None
    can_switch_back: bool = True
@dataclass(frozen=True)
class OfferBatch:
    offers: dict[str, Offer]
    late: frozenset[str]
    failed: frozenset[str]

def build_clash_groups(skills: Iterable[Skill]) -> tuple[ClashGroup, ...]:
    """Group skills sharing a normalized example shape or linked via ``clashes_with``."""
    items = tuple(skills)
    if len(items) < 2:
        return ()
    idx_by_name, parent = {s.name: i for i, s in enumerate(items)}, list(range(len(items)))
    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    by_shape: dict[str, list[int]] = {}
    for i, s in enumerate(items):
        for ex in s.examples:
            if (sh := example_shape(ex)) and sh.split()[0].split("'")[0] not in _NO_GROUP_LEADS:
                by_shape.setdefault(sh, []).append(i)
        for other in s.clashes_with:
            if (j := idx_by_name.get(other)) is not None:
                union(i, j)
    for idxs in by_shape.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    comps: dict[int, list[int]] = {}
    for i in range(len(items)):
        comps.setdefault(find(i), []).append(i)
    return tuple(
        ClashGroup(tuple(items[i] for i in m), tuple(sorted(sh for sh, ix in by_shape.items() if len(set(m) & set(ix)) >= 2)))
        for m in comps.values() if len(m) >= 2
    )

def overlap_report(registry: SkillRegistry, *, order: Sequence[str] = ()) -> str:
    """Plain-word overlap report for check/verify; empty string when nothing clashes."""
    lines: list[str] = []
    for g in build_clash_groups(registry.all()):
        names = [s.name for s in g.skills]
        clashing = ", ".join(f'"{sh}"' for sh in g.shapes) if g.shapes else "declared via clashes_with"
        ranked, rest = [n for n in order if n in names], [n for n in names if n not in order]
        used = (", ".join(ranked) + (f" (then ask among: {', '.join(rest)})" if rest else "")
                if ranked else "none (will ask when tied)")
        lines.append(f"Overlap group ({', '.join(names)}): clashing requests: {clashing}; order used: {used}; "
                     "change via decisions.skill_order, decisions.skill_words, or policy.decisions.skill_choice.")
    return "\n".join(lines)

def skill_label(skill: Skill) -> str:
    return skill.kinds[0].strip() if skill.kinds else skill.name.replace("_", " ")

def group_option_description(group: ClashGroup) -> str:
    kinds = ", ".join(skill_label(s) for s in group.skills)
    descs = "; ".join(s.description.strip().rstrip(".") for s in group.skills)
    base = f"Request fitting any of ({kinds}): {descs}."
    samples = group.shapes or tuple(ex for s in group.skills for ex in s.examples[:1])
    return f"{base} Examples: {', '.join(repr(s) for s in samples[:4])}." if samples else base

def _kind_pattern(phrase: str) -> str:
    parts = [re.escape(p) for p in re.split(r"[- ]+", phrase.strip().lower()) if p]
    return rf"{r'[- ]?'.join(parts)}s?" if parts else ""

def _apos(text: str) -> str:
    return text.replace("\u2019", "'")

def has_refusal(text: str) -> bool:
    """True when ``text`` contains a whole-word refusal."""
    return bool(_REFUSAL_RE.search(_apos(text)))

def _phrase_in_text(text: str, phrase: str, *, strict_title_word: bool) -> bool:
    """Return whether ``phrase`` occurs as a whole word in ``text``."""
    if not (pat := _kind_pattern(phrase)):
        return False
    for m in re.finditer(rf"(?<![A-Za-z0-9])({pat})(?![A-Za-z0-9])", text, re.I):
        if strict_title_word:
            if not m.group(1).islower() or not _KIND_DET_RE.search(text[:m.start()]):
                continue
            after = text[m.end():].lstrip(" ,:;.!?")
            if after and after.split()[0].rstrip(",:;.!?").lower() in _TITLE_STOP_AFTER:
                continue
        return True
    return False

def _matched_skills(
    text: str, skills: Sequence[Skill], household_words: Mapping[str, str], *, title_mode: Literal["loose", "strict", "skip"],
) -> set[str]:
    text, by_name, matched = _apos(text), {s.name for s in skills}, set[str]()
    for s in skills:
        tw = {w.strip().lower() for w in s.title_words}
        ks = [k for k in s.kinds if title_mode != "skip" or k.strip().lower() not in tw]
        if any(_phrase_in_text(text, k, strict_title_word=title_mode == "strict" and k.strip().lower() in tw) for k in ks):
            matched.add(s.name)
    for phrase, target in household_words.items():
        if target in by_name and _phrase_in_text(text, phrase, strict_title_word=False):
            matched.add(target)
    return matched

def mentions_any_kind(
    text: str, skills: Sequence[Skill], *, household_words: Mapping[str, str] | None = None,
) -> bool:
    """True when any whole-word kind or household word of ``skills`` appears in ``text`` (any case)."""
    return bool(_matched_skills(text, skills, household_words or {}, title_mode="loose"))

def match_kind_words(
    text: str, skills: Sequence[Skill], *,
    household_words: Mapping[str, str] | None = None, router_pick: Skill | None = None,
) -> Skill | None:
    """Return the uniquely named skill, or ``None`` when refused or ambiguous."""
    if has_refusal(text):
        return None
    words, by_name = household_words or {}, {s.name: s for s in skills}
    if router_pick is not None and router_pick.name in by_name:
        others = _matched_skills(text, [s for s in skills if s.name != router_pick.name], words, title_mode="skip")
        if _matched_skills(text, (router_pick,), words, title_mode="loose"):
            return router_pick if not others else None
        return by_name[next(iter(others))] if len(others) == 1 else None
    strict = _matched_skills(text, skills, words, title_mode="strict")
    return by_name[next(iter(strict))] if len(strict) == 1 else None

def match_direct_skill(
    text: str, skills: Sequence[Skill], *, household_words: Mapping[str, str] | None = None,
) -> Skill | None:
    """Return the unique permitted skill named by a kind or household word (no refusal), else ``None``."""
    return match_kind_words(text, skills, household_words=household_words)

def _collect_one(skill: Skill, text: str, dry_ctx: DryRunContext) -> tuple[Offer | None, bool]:
    """Run ``skill.consider`` returning ``(offer, failed)``; logs only skill name and error type."""
    if skill.consider is None:
        return None, False
    try:
        offer = skill.consider(text, dry_ctx)
    except Exception as exc:  # noqa: BLE001 - dry-run failure yields no offer
        log.warning("skill %s consider failed: %s", skill.name, type(exc).__name__)
        return None, True
    if offer is not None and not isinstance(offer, Offer):
        log.warning("skill %s consider failed: non-Offer result %s", skill.name, type(offer).__name__)
        return None, True
    return offer, False

def collect_offers_detailed(
    text: str, skills: Sequence[Skill], *, dry_ctx: DryRunContext,
    timeout_s: float = DEFAULT_OFFER_TIMEOUT_S, cancel: CancelHandle | None = None,
) -> OfferBatch:
    """Ask every skill with ``consider`` via one fixed-size pool under one shared deadline, waiting on busy skills within it."""
    askable = [s for s in skills if s.consider is not None]
    if not askable or timeout_s <= 0.0 or not math.isfinite(timeout_s) or (cancel is not None and cancel.is_set()):
        return OfferBatch({}, frozenset(), frozenset())
    deadline, stop_ev = time.monotonic() + timeout_s, _CondEvent()
    call_ctx = DryRunContext(
        user=dry_ctx.user, room=dry_ctx.room, shared_room=dry_ctx.shared_room, private=dry_ctx.private,
        guest=dry_ctx.guest, child=dry_ctx.child, memory=dry_ctx.memory, extra=dry_ctx.extra,
        deadline=deadline, cancel=DryRunCancel(stop_ev),
    )
    results: dict[str, tuple[Offer | None, bool]] = {}
    waiting: list[tuple[Skill, tuple[str, int]]] = [(s, (s.name, id(s))) for s in askable]
    started: list[tuple[Skill, tuple[str, int]]] = []
    submitted: list[tuple[tuple[str, int], Future[None]]] = []
    pool = _offer_pool()
    def _run_one(skill: Skill, bkey: tuple[str, int]) -> None:
        res: tuple[Offer | None, bool] = (None, False)
        try:
            res = _collect_one(skill, text, call_ctx)
        finally:
            with _BUSY_COND:
                _BUSY_SKILLS.discard(bkey)
                results[skill.name] = res
                _BUSY_COND.notify_all()
    if cancel is not None:
        cancel.add_listener(stop_ev)
    try:
        with _BUSY_COND:
            while True:
                if waiting and not stop_ev.is_set() and time.monotonic() < deadline:
                    still_busy: list[tuple[Skill, tuple[str, int]]] = []
                    for skill, bkey in waiting:
                        if bkey in _BUSY_SKILLS:
                            still_busy.append((skill, bkey))
                        else:
                            _BUSY_SKILLS.add(bkey)
                            started.append((skill, bkey))
                            submitted.append((bkey, pool.submit(_run_one, skill, bkey)))
                    waiting = still_busy
                if stop_ev.is_set() or (not waiting and len(results) == len(askable)):
                    break
                if (rem := deadline - time.monotonic()) <= 0.0:
                    break
                _BUSY_COND.wait(rem)
    finally:
        stop_ev.set()
        with _BUSY_COND:
            freed = False
            for bkey, fut in submitted:
                if fut.cancel():
                    _BUSY_SKILLS.discard(bkey)
                    freed = True
            if freed:
                _BUSY_COND.notify_all()
        if cancel is not None:
            cancel.remove_listener(stop_ev)
    if cancel is not None and cancel.is_set():
        return OfferBatch({}, frozenset(), frozenset())
    with _BUSY_COND:
        snap = dict(results)
    out, late, failed = dict[str, Offer](), set[str](), set[str]()
    for skill, _bkey in waiting:
        log.warning("skill_offer busy skill=%s", skill.name)
        late.add(skill.name)
    for skill, _bkey in started:
        if skill.name not in snap:
            log.warning("skill_offer timeout skill=%s limit_s=%.2f", skill.name, timeout_s)
            late.add(skill.name)
        else:
            offer, is_err = snap[skill.name]
            if is_err:
                failed.add(skill.name)
            elif offer is not None:
                out[skill.name] = offer
    return OfferBatch(out, frozenset(late), frozenset(failed))

def collect_offers_parallel(
    text: str, skills: Sequence[Skill], *, dry_ctx: DryRunContext,
    timeout_s: float = DEFAULT_OFFER_TIMEOUT_S, cancel: CancelHandle | None = None,
) -> dict[str, Offer]:
    """Ask every skill with ``consider`` for its offer in parallel under one shared deadline."""
    return collect_offers_detailed(text, skills, dry_ctx=dry_ctx, timeout_s=timeout_s, cancel=cancel).offers

class OfferStore:
    """Bounded in-memory store for pending/runner-up offers keyed by ``OfferKey`` with a 60s TTL."""
    def __init__(self, *, ttl_s: float = PENDING_OFFER_TTL_S, max_entries: int = PENDING_OFFER_MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if ttl_s <= 0 or max_entries < 1:
            raise ValueError("ttl_s must be > 0 and max_entries >= 1")
        self._ttl_s, self._max_entries, self._clock = ttl_s, max_entries, clock
        self._lock, self._entries = threading.Lock(), OrderedDict[OfferKey, PendingOffers]()
    def peek(self, key: OfferKey) -> PendingOffers | None:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.expires_at <= now:
                self._entries.pop(key, None)
                return None
            return entry
    def put(
        self, key: OfferKey, mode: Literal["ask", "runner_up"], choices: Sequence[StoredOffer],
        *, sentence: str = "", started: StoredOffer | None = None,
        expires_at: float | None = None, can_switch_back: bool = True,
    ) -> PendingOffers:
        exp = self._clock() + self._ttl_s if expires_at is None else expires_at
        stored = PendingOffers(mode, tuple(choices), exp, sentence=sentence, started=started, can_switch_back=can_switch_back)
        with self._lock:
            self._entries[key] = stored
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return stored
    def clear(self, key: OfferKey) -> None:
        with self._lock:
            self._entries.pop(key, None)

def is_shared_room(decision: TurnDecision) -> bool:
    return decision.access.device_profile is not DeviceProfile.PERSONAL

def offer_tier(decision: TurnDecision) -> str:
    return "+".join([decision.access.profile, *(["guest"] if decision.guest else []), *(["private"] if decision.private_turn else [])])

def format_choice_prompt(choices: Sequence[StoredOffer], *, shared_room: bool) -> str:
    c = tuple(choices[:MAX_ASK_CHOICES])
    if len(c) == 1:
        if c[0].offer is None or (c[0].offer.private and shared_room):
            return f"I found a close match in {c[0].label}. Want that one?"
        return f"Did you mean {c[0].offer.summary}?"
    return f"The {c[0].label} or the {c[1].label}?" if len(c) == 2 else f"The {c[0].label}, the {c[1].label}, or the {c[2].label}?"

def choose_offer(
    offers: Mapping[str, Offer], skills: Sequence[Skill], *, order: Sequence[str], decision: TurnDecision,
    router_pick: Skill | None = None, silent_skills: frozenset[str] = frozenset(),
    late_skills: frozenset[str] = frozenset(),
) -> tuple[Skill | None, tuple[StoredOffer, ...]]:
    """Run ``skill_choice`` policy over offer reasons only; returns ``(winner_or_none, remaining_or_choices)``."""
    by_name, opos, rpos = {s.name: s for s in skills}, {n: i for i, n in enumerate(order)}, {s.name: i for i, s in enumerate(skills)}
    reasons: dict[str, str] = {n: offers[n].reason.value for n in offers if n in by_name}
    for n in silent_skills | late_skills:
        if n in by_name and n not in reasons:
            reasons[n] = ROUTER_PICK_REASON if router_pick is not None and n == router_pick.name else SILENT_REASON
    ranked = sorted(reasons, key=lambda n: (OFFER_REASON_RANK[reasons[n]], opos.get(n, len(opos)), rpos[n]))
    stored = [StoredOffer(n, skill_label(by_name[n]), by_name[n].kinds, offers.get(n)) for n in ranked]
    facts = SkillChoiceFacts(reasons={n: reasons[n] for n in ranked}, order=tuple(order))
    picked = unwrap_decision(
        decision.dispatcher.decide("skill_choice", facts) if decision.dispatcher is not None else decide("skill_choice", facts)
    ).choice
    if picked != "ask" and picked in reasons and picked in by_name and reasons[picked] != OfferReason.SIMILAR.value:
        return by_name[picked], tuple(item for item in stored if item.skill_name != picked)
    return None, tuple(stored[:MAX_ASK_CHOICES])

def _phrase_fullmatch(chunk: str, phrase: str) -> bool:
    parts = [re.escape(p) for p in re.split(r"[- ]+", phrase.strip().lower()) if p]
    return bool(parts and re.fullmatch(rf"{r'[- ]?'.join(parts)}s?", chunk.strip().lower()))

def _match_kind(chunk: str, candidates: Sequence[StoredOffer], words: Mapping[str, str]) -> StoredOffer | None:
    raw = chunk.strip()
    if not raw:
        return None
    forms = {raw}
    if raw.startswith("the ") and len(raw) > 4:
        forms.add(raw[4:].strip())
    for f in tuple(forms):
        if f.endswith(" one") and len(f) > 4:
            forms.add(f[:-4].strip())
    matched = [
        it for it in candidates
        if any(_phrase_fullmatch(f, w) for f in forms for w in (*it.kinds, it.label))
        or any(t == it.skill_name and any(_phrase_fullmatch(f, p) for f in forms) for p, t in words.items())
    ]
    return matched[0] if len(matched) == 1 else None

def _clean_short(text: str) -> str:
    s = re.sub(r"\s*,\s*", ", ", " ".join(_apos(text).strip().lower().split())).rstrip(".!?, ")
    s = _POLITE_TAIL.sub("", _PLEASE_LEAD.sub("", s)).strip(" ,")
    return s

def _refused_entry_kinds(s: str, pool: Sequence[StoredOffer], words: Mapping[str, str]) -> set[str] | None:
    if not has_refusal(s) or ((m := _NO_KIND_RE.fullmatch(s)) and _match_kind(m.group(1).strip(), pool, words) is not None):
        return None
    by_p: dict[str, set[str]] = {}
    for it in pool:
        for p in (*it.kinds, it.label, *(k for k, t in words.items() if t == it.skill_name)):
            if p.strip():
                by_p.setdefault(p.strip().lower(), set()).add(it.skill_name)
    rem, refused = s, set[str]()
    for p in sorted(by_p, key=len, reverse=True):
        if (pat := _kind_pattern(p)) and (res := re.subn(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])", " ", rem, flags=re.I))[1]:
            rem, _ = res[0], refused.update(by_p[p])
    rem = _REFUSAL_RE.sub(" ", re.sub(r"\bput\s+on\b", " ", rem))
    return refused if len(refused) == 1 and all(t in _REFUSAL_FILLER for t in _WORD_RE.findall(rem)) else None

def match_pending_offer(
    text: str, pending: PendingOffers, *, household_words: Mapping[str, str] | None = None,
) -> tuple[Literal["run", "ask", "cancel", "none"], StoredOffer | None, tuple[StoredOffer, ...]]:
    """Match a follow-up turn only when the whole sentence fits a known short-answer shape."""
    words, s = household_words or {}, _clean_short(text)
    if not s or not pending.choices:
        return "none", None, ()
    pool = (*pending.choices, *([pending.started] if pending.started is not None else []))
    if m := _NOT_PAIR_RE.fullmatch(s):
        left, right = m.group(1).strip(), m.group(2).strip()
        hit = _match_kind(right, pending.choices, words)
        if hit is not None and _match_kind(left, (hit,), words) is None and (
            _match_kind(left, pool, words) is not None or (pending.started is None and 1 <= len(left.split()) <= 4)
        ):
            return "run", hit, tuple(c for c in pending.choices if c.skill_name != hit.skill_name)
        return "none", None, ()
    if pending.mode == "runner_up" and (m := _NO_KIND_RE.fullmatch(s)) and (hit := _match_kind(m.group(1).strip(), pending.choices, words)) is not None:
        return "run", hit, tuple(c for c in pending.choices if c.skill_name != hit.skill_name)
    if (m := _NOT_KIND_RE.fullmatch(s)) and (target := _match_kind(m.group(1), pool, words)) is not None:
        rest = tuple(c for c in pending.choices if c.skill_name != target.skill_name)
        if len(rest) == 1 and (pending.mode == "ask" or (pending.started is not None and target.skill_name == pending.started.skill_name)):
            return "run", rest[0], ()
        return ("ask", None, rest[:MAX_ASK_CHOICES]) if rest else ("cancel", None, ())
    if pending.mode == "ask":
        if s in _NO:
            return "cancel", None, ()
        if len(pending.choices) == 1 and s in _YES:
            return "run", pending.choices[0], ()
        if s == "the other one" and len(pending.choices) == 2:
            return "run", pending.choices[1], (pending.choices[0],)
        if m := _ORD_RE.fullmatch(s):
            idx = _ORD_IDX[m.group(1)]
            if idx == -1 or idx < len(pending.choices):
                hit = pending.choices[idx]
                return "run", hit, tuple(c for c in pending.choices if c.skill_name != hit.skill_name)
        if (m := _ASK_LEAD_RE.fullmatch(s)) and (hit := _match_kind(m.group(1).strip(), pending.choices, words)) is not None:
            return "run", hit, tuple(c for c in pending.choices if c.skill_name != hit.skill_name)
    elif _OTHER_RU_RE.fullmatch(s):
        return ("run", pending.choices[0], ()) if len(pending.choices) == 1 else ("ask", None, pending.choices[:MAX_ASK_CHOICES])
    if (refused := _refused_entry_kinds(s, pool, words)) is not None:
        rest = tuple(c for c in pending.choices if c.skill_name not in refused)
        return ("ask", None, rest[:MAX_ASK_CHOICES]) if rest else ("cancel", None, ())
    return "none", None, ()
