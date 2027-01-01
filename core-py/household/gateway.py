"""Per-connection gateway speaker attestation state machine and capability grant resolution.

Each configured gateway connection has an independent ``SpeakerSlot`` with a bounded turn window (``MAX_TURN_WINDOW = 32``) and thread-safe snapshot/revocation
checks for worker-thread tool dispatch. A separate persisted generation ledger prevents reconnects from erasing
demotion. Logs contain hashed account prefixes, scores, and outcomes, never utterance
text or clear account strings.
"""

from __future__ import annotations

import enum
import hashlib
import logging
import math
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeGuard

from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap

from household.authority import ProfileName, parse_profile

if TYPE_CHECKING:
    from household.config import AttestedAccount, GatewayConfig

log = logging.getLogger("core_py.gateway")

MAX_TURN_WINDOW = 32
MAX_DYNAMIC_SLOTS = 64  # bounded per-connection memory for voice-introduced accounts
_VOICE_NEWCOMER_ACCOUNT = re.compile(r"voice-([a-z]{2,40})-[0-9a-f]{8}")


_KINDS = ("child", "teen", "adult")  # most protective first


def newcomer_kind(introduced_role: str, household_kind: str) -> str:
    """The kind a voice-introduced person counts as: the more protective of the satellite's and the household's."""
    return min(introduced_role, household_kind, key=_KINDS.index)


def is_voice_newcomer_account(account: str) -> str | None:
    """Return the lowercase person name for a ``voice-<name>-<hex>`` account, or ``None`` if it does not match."""
    match = _VOICE_NEWCOMER_ACCOUNT.fullmatch(account)
    return match.group(1) if match is not None else None
# Conservative product floor for recovery after a demotion. Initial account
# attestation and real-world score calibration are separate concerns.
MIN_REAUTH_SCORE = 0.6


def reauth_qualifies(method: str, score: float | None, minimum: float, demote_below: float) -> bool:
    """A demoted account needs positive, sufficiently strong voice evidence."""
    return (
        method in {"voice", "both"}
        and score is not None
        and type(score) in (float, int)
        and math.isfinite(score)
        and 0.0 <= score <= 1.0
        and score >= max(MIN_REAUTH_SCORE, minimum, demote_below)
    )


_GRANT_PRESETS = ("all_but_high_harm", "all")


def account_tag(account: str) -> str:
    """Short non-reversible SHA-256 prefix for logging an account without exposing it in clear."""
    return hashlib.sha256(account.encode("utf-8")).hexdigest()[:12]


def _always_valid() -> bool:
    return True


def _is_list_or_tuple(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, (list, tuple))


def validate_caps_grant(grant: object) -> str | tuple[str, ...]:
    """Validate ``gateway.attested_adult_caps`` or a per-account ``caps`` override."""
    if isinstance(grant, str):
        if grant not in _GRANT_PRESETS:
            raise ValueError(f"unknown caps grant {grant!r}; expected one of {_GRANT_PRESETS} or a list of Cap names")
        return grant
    if _is_list_or_tuple(grant):
        out: list[str] = []
        for item in grant:
            if not isinstance(item, str) or item not in Cap.__members__:
                raise ValueError(f"unknown Cap name in caps grant: {item!r}")
            out.append(item)
        return tuple(out)
    raise ValueError("caps grant must be 'all_but_high_harm', 'all', or a list of Cap names")


def caps_for(grant: str | Sequence[str], ceiling: str) -> Cap:
    """Resolve ``grant`` intersected with the account's configured ``ceiling`` profile (never exceeds ceiling)."""
    normalized = validate_caps_grant(grant)
    prof = parse_profile(ceiling)
    base = PROFILES[prof.value]
    if normalized == "all_but_high_harm":
        return base & ~HIGH_HARM
    if normalized == "all":
        return base
    mask = Cap.NONE
    for name in normalized:
        mask |= Cap.__members__[name]
    return base & mask


def high_harm_names(caps: Cap) -> list[str]:
    """Sorted names of any ``HIGH_HARM`` capabilities present in ``caps``."""
    return sorted(c.name for c in (caps & HIGH_HARM) if c.name is not None)


class SlotState(enum.Enum):
    """Per-connection attestation state of one gateway speaker slot."""

    NONE = "none"
    IDENTIFIED = "identified"
    DEMOTED = "demoted"


class TurnOutcome(enum.Enum):
    """Per-turn check classification on a speaker slot."""

    NEUTRAL = "neutral"  # score is None or mixed=True (no evidence / filtered; breaks bad streak)
    GOOD = "good"        # score >= demote_below
    BAD = "bad"          # score < demote_below
    HARD_BAD = "hard_bad"  # score < demote_hard_below


@dataclass(frozen=True)
class SlotView:
    """Immutable snapshot of a gateway speaker slot passed into ``decide_turn``."""

    account: str | None
    state: SlotState
    person: str | None = None
    ceiling: str = "unknown"
    caps: Cap = PROFILES["unknown"]
    others_listening: bool = False  # somebody else in the call hears this turn's reply


@dataclass(frozen=True)
class CheckResult:
    """Outcome of applying a late ``speaker.check`` on a connection."""

    state_event: m.SpeakerState | None = None
    error: str | None = None


class SpeakerSlot:
    """Sticky-but-revocable state machine for one configured account on one gateway connection."""

    def __init__(
        self,
        account: str,
        *,
        person: str | None,
        ceiling: str,
        caps: Cap,
        demote_below: float = 0.15,
        demote_after_consecutive: int = 2,
        demote_hard_below: float | None = None,
        identify_min_score: float = 0.0,
        window_size: int = MAX_TURN_WINDOW,
    ) -> None:
        self.account = account
        self.person = person
        self.ceiling = ceiling
        self.caps = caps
        self.demote_below = demote_below
        self.demote_after_consecutive = demote_after_consecutive
        self.demote_hard_below = demote_hard_below
        self.identify_min_score = identify_min_score
        self._window_size = max(window_size, demote_after_consecutive)
        self._lock = threading.Lock()
        self._state = SlotState.NONE
        self._epoch = 0
        self._turns: dict[str, tuple[int, TurnOutcome]] = {}

    @property
    def state(self) -> SlotState:
        with self._lock:
            return self._state

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def update_grant(self, *, ceiling: str, caps: Cap, person: str | None) -> bool:
        """Replace this dynamic slot's ceiling, caps, and person; returns True when any changed."""
        with self._lock:
            if self.ceiling == ceiling and self.caps == caps and self.person == person:
                return False
            self.ceiling = ceiling
            self.caps = caps
            self.person = person
            self._epoch += 1
            return True

    def identify(self, *, score: float | None, method: str) -> m.SpeakerState | None:
        """Apply primary identification. Refuses when ``score`` is set and below ``identify_min_score``."""
        with self._lock:
            if score is not None and score < self.identify_min_score:
                log.info(
                    "speaker.identify acct=%s method=%s score=%s outcome=refused_min_score",
                    account_tag(self.account),
                    method,
                    score,
                )
                cur = "identified" if self._state == SlotState.IDENTIFIED else "unknown"
                return m.SpeakerState(account=self.account, state=cur, reason="identify_refused")
            prev = self._state
            self._state = SlotState.IDENTIFIED
            self._epoch += 1
            log.info(
                "speaker.identify acct=%s method=%s score=%s outcome=identified",
                account_tag(self.account),
                method,
                score,
            )
            if prev != SlotState.IDENTIFIED:
                return m.SpeakerState(account=self.account, state="identified", reason="identified")
            return None

    def _classify(self, *, score: float | None, mixed: bool) -> TurnOutcome:
        if mixed or score is None:
            return TurnOutcome.NEUTRAL
        if self.demote_hard_below is not None and score < self.demote_hard_below:
            return TurnOutcome.HARD_BAD
        if score < self.demote_below:
            return TurnOutcome.BAD
        return TurnOutcome.GOOD

    def _trailing_bad_streak(self) -> int:
        streak = 0
        for epoch, outcome in reversed(self._turns.values()):
            if epoch != self._epoch:
                break
            if outcome in (TurnOutcome.BAD, TurnOutcome.HARD_BAD):
                streak += 1
            else:
                break
        return streak

    def record_check(self, turn_id: str, *, score: float | None, mixed: bool) -> m.SpeakerState | None:
        """Record or replace the check for ``turn_id`` (latest wins, preserving ordinal position)."""
        with self._lock:
            outcome = self._classify(score=score, mixed=mixed)
            if turn_id in self._turns:
                turn_epoch = self._turns[turn_id][0]
                self._turns[turn_id] = (turn_epoch, outcome)
            else:
                turn_epoch = self._epoch
                self._turns[turn_id] = (turn_epoch, outcome)
                while len(self._turns) > self._window_size:
                    self._turns.pop(next(iter(self._turns)))

            event: m.SpeakerState | None = None
            if self._state == SlotState.IDENTIFIED and turn_epoch == self._epoch:
                hard = outcome == TurnOutcome.HARD_BAD
                if hard or self._trailing_bad_streak() >= self.demote_after_consecutive:
                    self._state = SlotState.DEMOTED
                    event = m.SpeakerState(account=self.account, state="unknown", reason="demoted")
                    log.info(
                        "speaker.demoted turn=%s acct=%s score=%s reason=%s",
                        turn_id,
                        account_tag(self.account),
                        score,
                        "hard_below" if hard else "consecutive_bad",
                    )
            log.info(
                "speaker.check turn=%s acct=%s score=%s mixed=%s outcome=%s state=%s",
                turn_id,
                account_tag(self.account),
                score,
                mixed,
                outcome.value,
                self._state.value,
            )
            return event

    def snapshot(self) -> tuple[SlotView, Callable[[], bool]]:
        """Return an immutable ``SlotView`` plus a thread-safe ``still_valid()`` callable for this turn."""
        with self._lock:
            if self._state == SlotState.IDENTIFIED:
                view = SlotView(
                    account=self.account,
                    state=SlotState.IDENTIFIED,
                    person=self.person,
                    ceiling=self.ceiling,
                    caps=self.caps,
                )
                start_epoch = self._epoch

                def _still_valid() -> bool:
                    with self._lock:
                        return self._state == SlotState.IDENTIFIED and self._epoch == start_epoch

                return view, _still_valid
            view = SlotView(
                account=self.account,
                state=self._state,
                person=None,
                ceiling="unknown",
                caps=PROFILES["unknown"],
            )
            return view, _always_valid

    def view(self) -> SlotView:
        return self.snapshot()[0]


class GatewayRegistry:
    """Per-connection registry of gateway speaker slots and bounded recent-turn tracking."""

    def __init__(
        self,
        accounts: Mapping[str, AttestedAccount],
        gateway_cfg: GatewayConfig,
        *,
        window_size: int = MAX_TURN_WINDOW,
        reserved_people: Collection[str] = (),
        reserved_devices: Collection[str] = (),
    ) -> None:
        self._window_size = window_size
        self._gateway_cfg = gateway_cfg
        self._lock = threading.Lock()
        self._recent_turns: dict[str, str | None] = {}
        self._others_listening: set[str] = set()  # accounts whose latest turn is heard by others in the call, too
        self._slots: dict[str, SpeakerSlot] = {}
        self._configured_accounts: frozenset[str] = frozenset(accounts)
        self._dynamic_slots: set[str] = set()
        self._reserved_names = frozenset(
            n.strip().lower() for n in (*reserved_people, *reserved_devices) if n and n.strip()
        )
        for acct_key, spec in accounts.items():
            grant = spec.caps if spec.caps is not None else gateway_cfg.attested_adult_caps
            self._slots[acct_key] = SpeakerSlot(
                acct_key,
                person=spec.person,
                ceiling=spec.ceiling,
                caps=caps_for(grant, spec.ceiling),
                demote_below=gateway_cfg.demote_below,
                demote_after_consecutive=gateway_cfg.demote_after_consecutive,
                demote_hard_below=gateway_cfg.demote_hard_below,
                identify_min_score=gateway_cfg.identify_min_score,
                window_size=window_size,
            )

    def _newcomer_grant(self, introduced_role: str | None) -> tuple[str, Cap]:
        """Resolve ``(ceiling, caps)`` for a dynamic voice-newcomer slot from its attested role.

        Without an attestation, it stays ``unknown``. ``gateway.voice_newcomer_default_kind`` is the most any
        attestation can give. High-harm rights are never granted.
        """
        if introduced_role is not None:
            introduced_role = newcomer_kind(introduced_role, self._gateway_cfg.voice_newcomer_default_kind)
        prof = parse_profile(introduced_role) if introduced_role is not None else ProfileName.UNKNOWN
        ceiling = prof.value
        caps = caps_for(self._gateway_cfg.attested_adult_caps, ceiling) & ~HIGH_HARM
        return ceiling, caps

    @staticmethod
    def _is_grant_drop(slot: SpeakerSlot, new_ceiling: str, new_caps: Cap) -> bool:
        cur_prof = parse_profile(slot.ceiling)
        new_prof = parse_profile(new_ceiling)
        return (
            bool(slot.caps & ~new_caps)
            or bool(PROFILES[cur_prof.value] & ~PROFILES[new_prof.value])
            or (new_prof is ProfileName.UNKNOWN and cur_prof is not ProfileName.UNKNOWN)
        )

    def lower_newcomer(self, account: str, *, introduced_role: str | None) -> bool:
        """Immediately lower a dynamic voice-newcomer slot's grant when an attestation is lower or absent."""
        safe_role = introduced_role if introduced_role in m.SPEAKER_ROLES else None
        with self._lock:
            if account not in self._dynamic_slots:
                return False
            slot = self._slots.get(account)
        if slot is None:
            return False
        new_ceiling, new_caps = self._newcomer_grant(safe_role)
        if not self._is_grant_drop(slot, new_ceiling, new_caps):
            return False
        new_person = None if new_ceiling == ProfileName.UNKNOWN.value else is_voice_newcomer_account(account)
        return slot.update_grant(ceiling=new_ceiling, caps=new_caps, person=new_person)

    def _try_register_voice_newcomer(self, account: str, *, introduced_role: str | None = None) -> SpeakerSlot | None:
        if not self._gateway_cfg.allow_voice_newcomers:
            return None
        name = is_voice_newcomer_account(account)
        if name is None:
            return None
        with self._lock:
            if account in self._configured_accounts:
                return None
            if account in self._dynamic_slots:
                return self._slots[account]
            if len(self._dynamic_slots) >= MAX_DYNAMIC_SLOTS:
                return None
            if name in self._reserved_names:
                return None
            if any(
                k.lower() == name or (s.person or "").strip().lower() == name or is_voice_newcomer_account(k) == name
                for k, s in self._slots.items()
            ):
                return None
            ceiling, caps = self._newcomer_grant(introduced_role)
            person = None if ceiling == ProfileName.UNKNOWN.value else name
            slot = SpeakerSlot(
                account,
                person=person,
                ceiling=ceiling,
                caps=caps,
                demote_below=self._gateway_cfg.demote_below,
                demote_after_consecutive=self._gateway_cfg.demote_after_consecutive,
                demote_hard_below=self._gateway_cfg.demote_hard_below,
                identify_min_score=self._gateway_cfg.identify_min_score,
                window_size=self._window_size,
            )
            self._slots[account] = slot
            self._dynamic_slots.add(account)
            return slot

    def has_slot(self, account: str) -> bool:
        with self._lock:
            return account in self._slots

    def drop_slot(self, account: str) -> None:
        """Drop a dynamic voice-introduced slot (never touches configured accounts)."""
        with self._lock:
            if account in self._dynamic_slots:
                self._dynamic_slots.discard(account)
                self._slots.pop(account, None)

    def identify(
        self,
        account: str,
        *,
        score: float | None,
        method: str,
        introduced_role: str | None = None,
    ) -> m.SpeakerState | None:
        if introduced_role is not None:
            if introduced_role not in m.SPEAKER_ROLES:
                log.info(
                    "speaker.identify acct=%s method=%s score=%s outcome=refused_bad_role",
                    account_tag(account),
                    method,
                    score,
                )
                return m.SpeakerState(account=account, state="unknown", reason="identify_refused")
            if account in self._configured_accounts:
                log.info(
                    "speaker.identify acct=%s method=%s score=%s outcome=refused_configured_account",
                    account_tag(account),
                    method,
                    score,
                )
                return m.SpeakerState(account=account, state="unknown", reason="identify_refused")
            if not self._gateway_cfg.allow_voice_newcomers or is_voice_newcomer_account(account) is None:
                log.info(
                    "speaker.identify acct=%s method=%s score=%s outcome=refused_unlisted",
                    account_tag(account),
                    method,
                    score,
                )
                return m.SpeakerState(account=account, state="unknown", reason="identify_refused")
        if account in self._configured_accounts and is_voice_newcomer_account(account) is not None:
            log.info(
                "speaker.identify acct=%s method=%s score=%s outcome=refused_reserved_namespace",
                account_tag(account),
                method,
                score,
            )
            return m.SpeakerState(account=account, state="unknown", reason="identify_refused")
        with self._lock:
            is_dynamic = account in self._dynamic_slots
            existing_slot = self._slots.get(account)
        if is_dynamic and existing_slot is not None:
            new_ceiling, new_caps = self._newcomer_grant(introduced_role)
            new_person = None if new_ceiling == ProfileName.UNKNOWN.value else is_voice_newcomer_account(account)
            is_drop = self._is_grant_drop(existing_slot, new_ceiling, new_caps)
            changed = existing_slot.update_grant(ceiling=new_ceiling, caps=new_caps, person=new_person) if is_drop else False
            event = existing_slot.identify(score=score, method=method)
            if event is None or event.reason != "identify_refused":
                if not is_drop:
                    changed = existing_slot.update_grant(ceiling=new_ceiling, caps=new_caps, person=new_person)
                if event is None and changed:
                    return m.SpeakerState(account=account, state="identified", reason="identified")
            return event
        slot = existing_slot or self._try_register_voice_newcomer(account, introduced_role=introduced_role)
        if slot is None:
            log.info(
                "speaker.identify acct=%s method=%s score=%s outcome=refused_unlisted",
                account_tag(account),
                method,
                score,
            )
            return m.SpeakerState(account=account, state="unknown", reason="identify_refused")
        return slot.identify(score=score, method=method)

    def begin_turn(self, turn_id: str, speaker: m.TurnSpeaker | None) -> m.SpeakerState | None:
        """Register ``turn_id`` in this connection's bounded window and apply any inline speaker check."""
        acct = speaker.account if speaker is not None else None
        with self._lock:
            if turn_id in self._recent_turns:
                self._recent_turns.pop(turn_id)
            self._recent_turns[turn_id] = acct
            while len(self._recent_turns) > self._window_size:
                self._recent_turns.pop(next(iter(self._recent_turns)))
            if speaker is not None:
                (self._others_listening.add if speaker.others_listening else self._others_listening.discard)(speaker.account)
        if acct is None:
            return None
        slot = self._slots.get(acct)
        if slot is None:
            return None
        chk = speaker.check if speaker is not None else None
        return slot.record_check(
            turn_id,
            score=chk.score if chk is not None else None,
            mixed=chk.mixed if chk is not None else False,
        )

    def has_turn(self, turn_id: str) -> bool:
        with self._lock:
            return turn_id in self._recent_turns

    def apply_check(self, turn_id: str, account: str, *, score: float | None, mixed: bool) -> CheckResult:
        """Apply a late ``speaker.check`` for a turn started within the last 32 turns on this connection."""
        with self._lock:
            if turn_id not in self._recent_turns:
                return CheckResult(error="turn_id is not within the recent turn window")
            turn_acct = self._recent_turns[turn_id]
        if turn_acct != account:
            return CheckResult(error="speaker.check account does not match turn")
        slot = self._slots.get(account)
        if slot is None:
            return CheckResult()
        return CheckResult(state_event=slot.record_check(turn_id, score=score, mixed=mixed))

    def snapshot_for_turn(self, account: str | None) -> tuple[SlotView, Callable[[], bool]]:
        if account is None:
            return SlotView(account=None, state=SlotState.NONE), _always_valid
        slot = self._slots.get(account)
        if slot is None:
            return SlotView(account=account, state=SlotState.NONE), _always_valid
        view, still_valid = slot.snapshot()
        with self._lock:
            others = account in self._others_listening
        return replace(view, others_listening=others), still_valid

    def view_for(self, account: str | None) -> SlotView:
        return self.snapshot_for_turn(account)[0]


class DemotionLedger:
    """Persist a generation per gateway account so reconnects cannot erase a demotion."""

    def __init__(self, path: Any) -> None:
        import sqlite3

        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS demotions (key TEXT PRIMARY KEY, generation INTEGER NOT NULL)")
        self._db.commit()
        self._generations = dict(self._db.execute("SELECT key, generation FROM demotions"))

    @staticmethod
    def _key(device: str, account: str) -> str:
        return hashlib.sha256((device + "\0" + account).encode()).hexdigest()

    def generation(self, device: str, account: str) -> int:
        with self._lock:
            return self._generations.get(self._key(device, account), 0)

    def demote(self, device: str, account: str) -> None:
        key = self._key(device, account)
        with self._lock:
            generation = self._generations.get(key, 0) + 1
            with self._db:
                self._db.execute("INSERT OR REPLACE INTO demotions VALUES (?, ?)", (key, generation))
            self._generations[key] = generation

    def close(self) -> None:
        with self._lock:
            self._db.close()
