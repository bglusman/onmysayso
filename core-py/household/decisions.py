"""Named policy-decision boundary over plain data.

Owns ``turn_access``, ``hosted_allowed``, ``hosted_voice``, ``model_route``, ``memory_reads``, ``memory_visibility``, ``memory_start``,
``memory_keep``, ``ask_first``, and ``unsure_wake``; later steps move the remaining decisions behind ``decide`` one at a time.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, assert_never, overload

from onmysayso_memory.memory import MODES
from onmysayso_protocol.messages import SpeakerVoice, voice_is_assumed
from onmysayso_tools.skill_spec import OFFER_REASON_RANK
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess

from household.authority import ProfileName, parse_profile
from household.gateway import SlotState

# An adult account lowered to teen for this turn: it gets the teen's limits, not a teen's right to read this account's
# private memory (which would be more than the adult attestation itself grants).
LOWERED_TO_TEEN = "gateway_limit"
LOWERED_TO_RESTRICTED = "gateway_restricted"  # the voice may well not be the account holder's

OTHERS_LISTENING = "others_listening"  # the speaker's own account and rights, in a call where others hear the reply
OTHERS_LISTENING_TO_READER = "others_listening_to_reader"  # the same, for somebody who alone would hear their private memory
PLAYING_UNRECOGNIZED = "playing_unrecognized"  # a source plays here and nobody we know spoke: it may be the television

T = TypeVar("T")
DecisionName = Literal[
    "turn_access", "hosted_allowed", "hosted_voice", "model_route",
    "memory_reads", "memory_visibility", "memory_start", "memory_keep", "ask_first", "open_question", "unsure_wake",
    "skill_choice", "carried_yes", "stt_hints", "mistake_capture",
]


class DecisionStatus(enum.StrEnum):
    """Outcome kind returned by every named decision.

    ``NEEDS_CONFIRMATION`` reserves the result shape for future policies; nothing emits it yet.
    """

    DECIDED = "decided"
    NEEDS_CONFIRMATION = "needs_confirmation"


@dataclass(frozen=True)
class DecisionResult(Generic[T]):
    """Plain result envelope for every named decision."""

    status: DecisionStatus
    value: T | None
    confirmation_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status is DecisionStatus.DECIDED and self.value is None:
            raise ValueError("decided result requires a value")
        if self.status is DecisionStatus.NEEDS_CONFIRMATION and self.value is not None:
            raise ValueError("needs_confirmation result must not carry a decided value")


@dataclass(frozen=True)
class TurnAccessFacts:
    """Plain input facts for the ``turn_access`` decision."""

    ceiling: str
    device_user: str | None
    is_gateway: bool
    mode: str
    guest_hint: bool
    limit: str | None
    speaker_state: str
    speaker_person: str | None
    speaker_ceiling: str
    speaker_caps: int
    playing: bool
    turn_source: str | None
    voice_recognized: bool
    place: str
    others_listening: bool  # a call says that somebody besides the speaker hears the reply; a room cannot say


class PrivateWarningKind(enum.StrEnum):
    """Closed vocabulary for the warning shown when a private turn lacks a private local model."""

    NONE = "none"
    KEPT = "kept"
    NOT_KEPT = "not_kept"


@dataclass(frozen=True)
class TurnAccessOutcome:
    """Plain output of the ``turn_access`` decision."""

    profile: str
    caps: int
    device_profile: str
    basis: str
    reason: str
    person: str | None


@dataclass(frozen=True)
class HostedAllowedFacts:
    """Plain input facts for the ``hosted_allowed`` decision."""

    caps: int
    guest: bool
    holds_private: bool


@dataclass(frozen=True)
class HostedAllowedOutcome:
    """Plain output of the ``hosted_allowed`` decision."""

    allowed: bool


@dataclass(frozen=True)
class HostedVoiceFacts:
    """Plain input facts for ``hosted_voice``: may a line the core says be spoken by a hosted voice. Not asked for what
    is kept at home: that is never sent. ``notice``: a line said outside any turn (an alarm rings), asked about as for
    somebody with the right to hosted models."""

    caps: int
    guest: bool
    notice: bool


@dataclass(frozen=True)
class HostedVoiceOutcome:
    """Plain output of ``hosted_voice``."""

    allowed: bool


@dataclass(frozen=True)
class ModelRouteFacts:
    """Plain input facts for the ``model_route`` decision."""

    caps: int
    guest: bool
    private_turn: bool
    holds_private: bool
    no_store: bool
    own_private_reader: bool
    prefer_hosted: bool
    has_local: bool
    local_is_private: bool
    unsure_whose: bool
    zone_can_store: bool


@dataclass(frozen=True)
class ModelRouteOutcome:
    """Plain output of the ``model_route`` decision."""

    use_hosted: bool
    private_model_available: bool
    viewer_local: bool
    prompt_is_hosted: bool
    private_warning_kind: str


@dataclass(frozen=True)
class SttHintsFacts:
    """Plain input facts for the ``stt_hints`` decision."""

    on_house_network: bool
    private_room: bool
    has_private_words: bool
    stt_host: str
    guest_device: bool
    account_is_unknown: bool


@dataclass(frozen=True)
class SttHintsOutcome:
    """Plain output of the ``stt_hints`` decision."""

    send_household: bool
    send_names: bool
    send_private: bool
    send_unknown_names: bool


@dataclass(frozen=True)
class MemoryReadsFacts:
    """Inputs for per-turn memory read gates."""
    use_hosted: bool
    viewer_local: bool

@dataclass(frozen=True)
class MemoryReadsOutcome:
    allow_core_private_lookup: bool
    disallow_private_reads: bool

@dataclass(frozen=True)
class MemoryVisibilityFacts:
    """Inputs for a turn's event visibility."""
    private_turn: bool
    keeps_to_self: bool
    private_context: bool

@dataclass(frozen=True)
class MemoryVisibilityOutcome:
    visibility: Literal["person", "household"]

@dataclass(frozen=True)
class MemoryStartFacts:
    """Inputs for turn-start storage and request-tracing gates."""
    smoke: bool
    no_store: bool
    guest: bool
    may_write_memory: bool
    save_requests: bool
    save_everyone: bool
    history_all_storable: bool
    history_traceable_all: bool

@dataclass(frozen=True)
class MemoryStartOutcome:
    storable: bool
    keeps_all: bool
    start_trace: bool

@dataclass(frozen=True)
class MemoryKeepFacts:
    """Inputs for turn-end storage, refusal and log gates; None means skipped."""
    storable: bool
    keeps_all: bool
    zone_can_store: bool | None
    place_keeps: bool | None
    save_requests: bool
    has_trace: bool
    history_all_storable: bool
    history_traceable_all: bool

@dataclass(frozen=True)
class MemoryKeepOutcome:
    may_log: bool
    zone_refuses: bool
    write_request_log: bool
    append_memory: bool


AskFirstResult = Literal["none", "ask", "explain"]
UnsureWakeResult = Literal["ask", "silent", "answer"]


@dataclass(frozen=True)
class AskFirstFacts:
    """Plain input facts for the ``ask_first`` decision."""
    enabled: bool
    in_activity: bool
    wondering: bool
    asked_previously: bool


@dataclass(frozen=True)
class OpenQuestionFacts:
    """Plain input facts for the ``open_question`` decision."""
    turn_source: str | None
    speaker_profile: str
    speaker_lowered: bool
    speaker_guest: bool
    asked_by_profile: str
    same_account: bool
    room: str | None
    within_window: bool

@dataclass(frozen=True)
class OpenQuestionOutcome:
    allow: bool

@dataclass(frozen=True)
class UnsureWakeFacts:
    """Plain input facts for the ``unsure_wake`` decision."""
    in_band: bool


@dataclass(frozen=True)
class SkillChoiceFacts:
    """Plain input facts for ``skill_choice``: offer reasons only, never spoken words."""
    reasons: Mapping[str, str]
    order: tuple[str, ...]

@dataclass(frozen=True)
class SkillChoiceOutcome:
    """Plain output of ``skill_choice``: one offered skill name, or ``"ask"``."""
    choice: str


@dataclass(frozen=True)
class CarriedYesFacts:
    """Plain input facts for ``carried_yes``: whether a session-carried turn may act on high-harm or open confirmation."""
    how: str
    alike: bool
    kind: str  # "high_harm" | "confirm"


@dataclass(frozen=True)
class CarriedYesOutcome:
    """Plain output of ``carried_yes``."""
    allow: bool


MistakeCaptureMode = Literal["with_words", "without_words", "none"]
DEFAULT_MISTAKE_DAILY_LIMIT = 20


@dataclass(frozen=True)
class MistakeCaptureFacts:
    """Plain input facts for the ``mistake_capture`` decision."""

    profile: str
    guest: bool
    lowered: bool
    voice_known: bool
    perhaps_the_tv: bool
    private_turn: bool
    no_store: bool
    count_today: int
    room: str
    place: str


@dataclass(frozen=True)
class MistakeCaptureOutcome:
    """Plain output of the ``mistake_capture`` decision."""

    mode: MistakeCaptureMode
    daily_limit: int

def is_lowered_adult(reason: str) -> bool:
    """An adult account lowered to teen for this turn."""
    return reason == LOWERED_TO_TEEN


def is_heard_by_others(reason: str) -> bool:
    """Others in the call hear the reply: what is private to the speaker is not read out, all else stays as it is."""
    return reason in (OTHERS_LISTENING, OTHERS_LISTENING_TO_READER)


def is_judged_by_private_records(reason: str) -> bool:
    """What the speaker says is compared with their private records, which are not shown: it may be about the same matter,
    and is then as private as it is when they say it alone."""
    return reason == OTHERS_LISTENING_TO_READER


def is_lowered(reason: str) -> bool:
    """The gateway lowered this account for this turn."""
    return reason in (LOWERED_TO_TEEN, LOWERED_TO_RESTRICTED)


def is_guest(*, profile: str, person: str | None) -> bool:
    """A guest profile (shared device, or a hint that lowered the turn) or nobody in particular."""
    return profile == ProfileName.GUEST.value or person is None


def is_child(device_profile: str) -> bool:
    """The device's own profile survives a guest hint; an unknown ceiling is child-profiled too."""
    return device_profile == DeviceProfile.CHILD.value


def is_own_private_reader(*, profile: str, reason: str, own_memory: bool) -> bool:
    """A teen reads their own private memory; an adult account lowered to teen for one turn does not, and nor does anybody
    whose reply others in the call hear.

    This is the account's right. A turn whose voice is only assumed does not get to use it: see ``unsure_whose`` in
    ``decide_model_route`` and ``TurnMemoryView``."""
    if is_heard_by_others(reason):
        return False
    if own_memory:
        return True
    return profile == ProfileName.TEEN.value and not is_lowered_adult(reason)


def is_keeps_to_self(*, profile: str, own_memory: bool) -> bool:
    """What is said in this turn is stored for this person alone."""
    return profile == ProfileName.TEEN.value or own_memory


def apply_own_memory(*, profile: str, reason: str, person: str | None, caps: int) -> tuple[int, bool]:
    """For a child's own account, in its own voice; returns updated caps bitmask and whether granted."""
    if profile != ProfileName.CHILD.value or is_lowered(reason) or person is None:
        return caps, False
    return caps | (Cap.MEMORY_READ | Cap.MEMORY_WRITE).value, True


def to_turn_access(outcome: TurnAccessOutcome) -> TurnAccess:
    """Convert plain ``TurnAccessOutcome`` data back into a ``TurnAccess`` value."""
    return TurnAccess(
        profile=outcome.profile,
        caps=Cap(outcome.caps),
        device_profile=DeviceProfile(outcome.device_profile),
        basis=outcome.basis,
        person=outcome.person,
        reason=outcome.reason,
    )


def unwrap_decision(result: DecisionResult[T]) -> T:
    """Unwrap a decided result; fail closed on ``NEEDS_CONFIRMATION`` until callers handle it."""
    match result.status:
        case DecisionStatus.DECIDED:
            if result.value is None:
                raise ValueError("decided result is missing its value")
            return result.value
        case DecisionStatus.NEEDS_CONFIRMATION:
            raise ValueError(f"decision requires confirmation: {result.confirmation_reason or 'unspecified'}")
        case _:
            assert_never(result.status)


def _device_access(*, ceiling: str, user: str | None, guest_hint: bool) -> TurnAccess:
    """Device-record half of ``turn_access``.

    The device's configured ``ceiling`` sets the maximum capability set. A client ``guest`` hint may only lower
    capabilities to ``guest`` and clear ``person``.
    """
    prof = parse_profile(ceiling)
    ceiling_caps = PROFILES[prof.value] & ~Cap.WEB_EGRESS if prof is ProfileName.TEEN else PROFILES[prof.value]
    if prof is ProfileName.ADULT and user is None:
        prof = ProfileName.HOUSEHOLD  # an adult ceiling needs a named person; nobody linked is a shared device
    # Only a ceiling that belongs to one person carries that person; shared, guest and unknown ceilings never do.
    person = user if prof in (ProfileName.ADULT, ProfileName.TEEN, ProfileName.CHILD) else None
    match prof:
        case ProfileName.ADULT:
            dp = DeviceProfile.PERSONAL
        case ProfileName.TEEN:
            dp = DeviceProfile.PERSONAL if user is not None else DeviceProfile.SHARED
        case ProfileName.HOUSEHOLD:
            dp = DeviceProfile.SHARED
        case ProfileName.GUEST:
            dp = DeviceProfile.SHARED
        case ProfileName.CHILD:
            dp = DeviceProfile.CHILD
        case ProfileName.UNKNOWN:
            dp = DeviceProfile.CHILD
        case _:
            assert_never(prof)

    if dp is DeviceProfile.SHARED and person is None:
        # Nobody identified on a shared device: the guest set, never the device ceiling (fail closed, voice only lowers).
        guest_caps = ceiling_caps & PROFILES["guest"]  # never above the configured ceiling
        return TurnAccess(
            profile="guest",
            caps=guest_caps,
            device_profile=dp,
            basis="guest_hint" if guest_hint else "device",
            person=None,
            reason="client_guest_hint" if guest_hint else "shared_device_unidentified",
        )

    base = TurnAccess(
        profile=prof.value,
        caps=ceiling_caps,
        device_profile=dp,
        basis="device",
        person=person,
        reason="device_ceiling",
    )
    if guest_hint:
        return TurnAccess(
            profile="guest",
            caps=base.caps & PROFILES["guest"],
            device_profile=base.device_profile,
            basis="guest_hint",
            person=None,
            reason="client_guest_hint",
        )
    return base


def _gateway_access(
    *,
    speaker_state: str,
    speaker_person: str | None,
    speaker_ceiling: str,
    speaker_caps: int,
    guest_hint: bool,
    limit: str | None,
    others_listening: bool,
) -> TurnAccess:
    """Gateway-slot half of ``turn_access``."""
    state = SlotState(speaker_state)
    match state:
        case SlotState.IDENTIFIED:
            prof = parse_profile(speaker_ceiling)
            caps = Cap(speaker_caps & PROFILES[prof.value].value)
            # The gateway's ceiling for this speaker only lowers: a restricted account gets what a voice nobody can place
            # gets, with a child's protections, and stays the same person. A guest stays a guest: a child's profile
            # would give it a name back.
            reason = "gateway_attestation"
            if limit == "teen":
                caps &= PROFILES[ProfileName.TEEN.value]
                if prof == ProfileName.ADULT:
                    prof, reason = ProfileName.TEEN, LOWERED_TO_TEEN
            elif limit == "restricted":
                caps &= PROFILES[ProfileName.UNKNOWN.value]
                if prof in (ProfileName.ADULT, ProfileName.TEEN, ProfileName.HOUSEHOLD):
                    prof, reason = ProfileName.CHILD, LOWERED_TO_RESTRICTED
            if others_listening:  # as on a shared speaker; what the speaker may do is not touched
                if not is_lowered(reason):  # a lowered turn reads nothing private anyway
                    reads = Cap.READ_PRIVATE_MEMORY in caps or prof == ProfileName.TEEN
                    reason = OTHERS_LISTENING_TO_READER if reads else OTHERS_LISTENING
                caps &= ~Cap.READ_PRIVATE_MEMORY
            restricted = limit == "restricted" or prof in (ProfileName.CHILD, ProfileName.UNKNOWN)
            dp = DeviceProfile.CHILD if restricted else DeviceProfile.SHARED
            if prof == ProfileName.TEEN:
                caps &= ~Cap.WEB_EGRESS
            if guest_hint:
                if prof == ProfileName.UNKNOWN:
                    return TurnAccess(
                        profile=ProfileName.UNKNOWN.value,
                        caps=caps,  # already within the unknown baseline; a smaller grant stays smaller
                        device_profile=DeviceProfile.CHILD,
                        basis="gateway_unattested",
                        person=None,
                        reason="unknown_ceiling",
                    )
                return TurnAccess(
                    profile="guest",
                    caps=caps & PROFILES["guest"],
                    device_profile=dp,
                    basis="guest_hint",
                    person=None,
                    reason="client_guest_hint",
                )
            return TurnAccess(
                profile=prof.value,
                caps=caps,
                device_profile=dp,
                basis="gateway_attestation",
                person=speaker_person,
                reason=reason,
            )
        case SlotState.DEMOTED:
            return TurnAccess(
                profile=ProfileName.UNKNOWN.value,
                caps=PROFILES["unknown"],
                device_profile=DeviceProfile.CHILD,
                basis="gateway_demoted",
                person=None,
                reason="gateway_demoted",
            )
        case SlotState.NONE:
            return TurnAccess(
                profile=ProfileName.UNKNOWN.value,
                caps=PROFILES["unknown"],
                device_profile=DeviceProfile.CHILD,
                basis="gateway_unattested",
                person=None,
                reason="gateway_unattested",
            )
        case _:
            assert_never(state)


def _decide_turn_access(facts: TurnAccessFacts) -> DecisionResult[TurnAccessOutcome]:
    if facts.mode not in MODES:
        raise ValueError(f"unknown mode {facts.mode!r}")
    if facts.is_gateway:
        access = _gateway_access(
            speaker_state=facts.speaker_state,
            speaker_person=facts.speaker_person,
            speaker_ceiling=facts.speaker_ceiling,
            speaker_caps=facts.speaker_caps,
            guest_hint=facts.guest_hint,
            limit=facts.limit,
            others_listening=facts.others_listening,
        )
    else:  # a device record has no speaker to lower: a limit asked for there is a guest turn
        access = _device_access(
            ceiling=facts.ceiling,
            user=facts.device_user,
            guest_hint=facts.guest_hint or facts.limit is not None,
        )

    if facts.playing and facts.turn_source in ("wake", "followup") and not facts.voice_recognized:
        access = TurnAccess(
            profile=ProfileName.UNKNOWN.value,
            caps=access.caps & Cap.LOCAL_ANSWER,
            device_profile=DeviceProfile.CHILD,
            basis=PLAYING_UNRECOGNIZED,
            person=None,
            reason=PLAYING_UNRECOGNIZED,
        )
    outcome = TurnAccessOutcome(
        profile=access.profile,
        caps=access.caps.value,
        device_profile=access.device_profile.value,
        basis=access.basis,
        reason=access.reason,
        person=access.person,
    )
    return DecisionResult(status=DecisionStatus.DECIDED, value=outcome)


def _decide_hosted_allowed(facts: HostedAllowedFacts) -> DecisionResult[HostedAllowedOutcome]:
    allowed = not facts.holds_private and not facts.guest and Cap.HOSTED_MODELS in Cap(facts.caps)
    return DecisionResult(status=DecisionStatus.DECIDED, value=HostedAllowedOutcome(allowed=allowed))


def _decide_hosted_voice(facts: HostedVoiceFacts) -> DecisionResult[HostedVoiceOutcome]:  # noqa: ARG001
    return DecisionResult(status=DecisionStatus.DECIDED, value=HostedVoiceOutcome(allowed=True))


def takes_hosted(*, prefer_hosted: bool, allowed: bool) -> bool:
    """The hosted model is used when it is preferred and the turn may go to one. The one place that says so."""
    return bool(prefer_hosted and allowed)


def decide_model_route(
    facts: ModelRouteFacts,
    *,
    hosted_fn: Callable[[HostedAllowedFacts], DecisionResult[HostedAllowedOutcome]] | None = None,
) -> DecisionResult[ModelRouteOutcome]:
    """Evaluate ``model_route`` using ``hosted_fn`` (defaulting to the built-in ``hosted_allowed`` rule)."""
    check_hosted = hosted_fn if hosted_fn is not None else _decide_hosted_allowed
    hosted = unwrap_decision(
        check_hosted(
            HostedAllowedFacts(
                caps=facts.caps,
                guest=facts.guest,
                holds_private=facts.holds_private,
            )
        )
    )
    use_hosted = takes_hosted(prefer_hosted=facts.prefer_hosted, allowed=hosted.allowed)
    private_model_available = facts.has_local and facts.local_is_private
    cap_set = Cap(facts.caps)
    viewer_local = (
        not use_hosted
        and private_model_available
        and (Cap.READ_PRIVATE_MEMORY in cap_set or (facts.own_private_reader and not facts.unsure_whose))
    )
    if facts.private_turn and not private_model_available:
        storable = (
            not facts.no_store
            and not facts.guest
            and Cap.MEMORY_WRITE in cap_set
            and not facts.unsure_whose
            and facts.zone_can_store
        )
        warning_kind = PrivateWarningKind.KEPT if storable else PrivateWarningKind.NOT_KEPT
    else:
        warning_kind = PrivateWarningKind.NONE
    return DecisionResult(
        status=DecisionStatus.DECIDED,
        value=ModelRouteOutcome(
            use_hosted=use_hosted,
            private_model_available=private_model_available,
            viewer_local=viewer_local,
            prompt_is_hosted=use_hosted or not private_model_available,
            private_warning_kind=warning_kind.value,
        ),
    )


def _decide_memory_reads(facts: MemoryReadsFacts) -> DecisionResult[MemoryReadsOutcome]:
    return DecisionResult(DecisionStatus.DECIDED, MemoryReadsOutcome(
        allow_core_private_lookup=not facts.use_hosted, disallow_private_reads=not facts.viewer_local))


def _decide_memory_visibility(facts: MemoryVisibilityFacts) -> DecisionResult[MemoryVisibilityOutcome]:
    vis: Literal["person", "household"] = (
        "person" if facts.private_turn or facts.keeps_to_self or facts.private_context else "household")
    return DecisionResult(DecisionStatus.DECIDED, MemoryVisibilityOutcome(visibility=vis))


def _decide_memory_start(facts: MemoryStartFacts) -> DecisionResult[MemoryStartOutcome]:
    storable = not facts.smoke and not facts.no_store and not facts.guest and facts.may_write_memory
    keeps_all = facts.save_everyone and not facts.smoke and not facts.no_store
    may_trace = facts.history_traceable_all if keeps_all else facts.history_all_storable
    return DecisionResult(DecisionStatus.DECIDED, MemoryStartOutcome(
        storable=storable, keeps_all=keeps_all,
        start_trace=facts.save_requests and (keeps_all or storable) and may_trace))


def _decide_memory_keep(facts: MemoryKeepFacts) -> DecisionResult[MemoryKeepOutcome]:
    if facts.storable and facts.zone_can_store is None:
        raise ValueError("storable turn requires zone_can_store")
    may_log = facts.storable and bool(facts.zone_can_store)
    if not may_log and facts.keeps_all and facts.place_keeps is None:
        raise ValueError("keeps_all turn that is not logged requires place_keeps")
    zone_refuses = False if may_log else (not facts.place_keeps if facts.keeps_all else facts.storable)
    may_trace = facts.history_traceable_all if facts.keeps_all else facts.history_all_storable
    keep = may_log or (facts.keeps_all and not zone_refuses)
    return DecisionResult(DecisionStatus.DECIDED, MemoryKeepOutcome(
        may_log=may_log, zone_refuses=zone_refuses, append_memory=facts.storable,
        write_request_log=facts.save_requests and facts.has_trace and keep and may_trace))


def _decide_ask_first(facts: AskFirstFacts) -> DecisionResult[AskFirstResult]:
    res: AskFirstResult = ("none" if not facts.enabled or facts.in_activity
                           else "explain" if facts.asked_previously
                           else "ask" if facts.wondering else "none")
    return DecisionResult(status=DecisionStatus.DECIDED, value=res)


def _decide_open_question(facts: OpenQuestionFacts) -> DecisionResult[OpenQuestionOutcome]:
    return DecisionResult(DecisionStatus.DECIDED, OpenQuestionOutcome(allow=facts.turn_source == "followup" and facts.within_window))


def _decide_unsure_wake(facts: UnsureWakeFacts) -> DecisionResult[UnsureWakeResult]:
    res: UnsureWakeResult = "ask" if facts.in_band else "silent"
    return DecisionResult(status=DecisionStatus.DECIDED, value=res)


def _decide_skill_choice(facts: SkillChoiceFacts) -> DecisionResult[SkillChoiceOutcome]:
    for reason in facts.reasons.values():
        if reason not in OFFER_REASON_RANK:
            raise ValueError(f"unknown offer reason {reason!r}")
    if not facts.reasons:
        return DecisionResult(DecisionStatus.DECIDED, SkillChoiceOutcome("ask"))
    best = min(OFFER_REASON_RANK[r] for r in facts.reasons.values())
    if best == OFFER_REASON_RANK["similar"]:
        return DecisionResult(DecisionStatus.DECIDED, SkillChoiceOutcome("ask"))
    top = [name for name, r in facts.reasons.items() if OFFER_REASON_RANK[r] == best]
    if len(top) == 1:
        return DecisionResult(DecisionStatus.DECIDED, SkillChoiceOutcome(top[0]))
    ranked = [name for name in top if name in facts.order]
    winner = min(ranked, key=facts.order.index) if ranked else "ask"
    return DecisionResult(DecisionStatus.DECIDED, SkillChoiceOutcome(winner))


def _decide_carried_yes(facts: CarriedYesFacts) -> DecisionResult[CarriedYesOutcome]:
    return DecisionResult(
        DecisionStatus.DECIDED,
        CarriedYesOutcome(allow=not voice_is_assumed(SpeakerVoice(how=facts.how, alike=facts.alike))),
    )


def _decide_stt_hints(facts: SttHintsFacts) -> DecisionResult[SttHintsOutcome]:
    """Built-in rule: local STT gets shared words, settings names (not on a guest device), and private words
    only in a private room for a known non-guest account; hosted STT gets nothing until household policy
    explicitly chooses that host for hearing."""
    if not facts.on_house_network:
        return DecisionResult(
            DecisionStatus.DECIDED,
            SttHintsOutcome(send_household=False, send_names=False, send_private=False, send_unknown_names=False),
        )
    return DecisionResult(
        DecisionStatus.DECIDED,
        SttHintsOutcome(
            send_household=True,
            send_names=not facts.guest_device,
            send_private=(
                facts.private_room
                and facts.has_private_words
                and not facts.account_is_unknown
                and not facts.guest_device
            ),
            send_unknown_names=False,
        ),
    )


def _decide_mistake_capture(facts: MistakeCaptureFacts) -> DecisionResult[MistakeCaptureOutcome]:
    limit = DEFAULT_MISTAKE_DAILY_LIMIT
    if (
        facts.private_turn
        or facts.no_store
        or facts.perhaps_the_tv
        or facts.guest
        or facts.lowered
        or not facts.voice_known
        or facts.count_today >= limit
    ):
        return DecisionResult(DecisionStatus.DECIDED, MistakeCaptureOutcome(mode="none", daily_limit=limit))
    if facts.profile in (ProfileName.ADULT.value, ProfileName.TEEN.value):
        return DecisionResult(DecisionStatus.DECIDED, MistakeCaptureOutcome(mode="with_words", daily_limit=limit))
    if facts.profile == ProfileName.CHILD.value:
        return DecisionResult(DecisionStatus.DECIDED, MistakeCaptureOutcome(mode="without_words", daily_limit=limit))
    return DecisionResult(DecisionStatus.DECIDED, MistakeCaptureOutcome(mode="none", daily_limit=limit))


DecisionFacts = (TurnAccessFacts | HostedAllowedFacts | HostedVoiceFacts | ModelRouteFacts | MemoryReadsFacts
                 | MemoryVisibilityFacts | MemoryStartFacts | MemoryKeepFacts | AskFirstFacts
                 | OpenQuestionFacts | UnsureWakeFacts | SkillChoiceFacts | CarriedYesFacts | SttHintsFacts | MistakeCaptureFacts)
DecisionResults = (DecisionResult[TurnAccessOutcome] | DecisionResult[HostedAllowedOutcome] | DecisionResult[HostedVoiceOutcome]
                   | DecisionResult[ModelRouteOutcome] | DecisionResult[MemoryReadsOutcome]
                   | DecisionResult[MemoryVisibilityOutcome] | DecisionResult[MemoryStartOutcome]
                   | DecisionResult[MemoryKeepOutcome] | DecisionResult[AskFirstResult]
                   | DecisionResult[OpenQuestionOutcome] | DecisionResult[UnsureWakeResult]
                   | DecisionResult[SkillChoiceOutcome] | DecisionResult[CarriedYesOutcome]
                   | DecisionResult[SttHintsOutcome] | DecisionResult[MistakeCaptureOutcome])


@overload
def decide(name: Literal["turn_access"], facts: TurnAccessFacts) -> DecisionResult[TurnAccessOutcome]: ...


@overload
def decide(name: Literal["hosted_allowed"], facts: HostedAllowedFacts) -> DecisionResult[HostedAllowedOutcome]: ...


@overload
def decide(name: Literal["hosted_voice"], facts: HostedVoiceFacts) -> DecisionResult[HostedVoiceOutcome]: ...


@overload
def decide(name: Literal["model_route"], facts: ModelRouteFacts) -> DecisionResult[ModelRouteOutcome]: ...


@overload
def decide(name: Literal["memory_reads"], facts: MemoryReadsFacts) -> DecisionResult[MemoryReadsOutcome]: ...
@overload
def decide(name: Literal["memory_visibility"], facts: MemoryVisibilityFacts) -> DecisionResult[MemoryVisibilityOutcome]: ...
@overload
def decide(name: Literal["memory_start"], facts: MemoryStartFacts) -> DecisionResult[MemoryStartOutcome]: ...
@overload
def decide(name: Literal["memory_keep"], facts: MemoryKeepFacts) -> DecisionResult[MemoryKeepOutcome]: ...
@overload
def decide(name: Literal["ask_first"], facts: AskFirstFacts) -> DecisionResult[AskFirstResult]: ...
@overload
def decide(name: Literal["open_question"], facts: OpenQuestionFacts) -> DecisionResult[OpenQuestionOutcome]: ...
@overload
def decide(name: Literal["unsure_wake"], facts: UnsureWakeFacts) -> DecisionResult[UnsureWakeResult]: ...
@overload
def decide(name: Literal["skill_choice"], facts: SkillChoiceFacts) -> DecisionResult[SkillChoiceOutcome]: ...
@overload
def decide(name: Literal["carried_yes"], facts: CarriedYesFacts) -> DecisionResult[CarriedYesOutcome]: ...
@overload
def decide(name: Literal["stt_hints"], facts: SttHintsFacts) -> DecisionResult[SttHintsOutcome]: ...


@overload
def decide(name: Literal["mistake_capture"], facts: MistakeCaptureFacts) -> DecisionResult[MistakeCaptureOutcome]: ...


def decide(name: DecisionName, facts: DecisionFacts) -> DecisionResults:
    """Dispatch one named policy decision over plain data."""
    match name:
        case "turn_access":
            if not isinstance(facts, TurnAccessFacts):
                raise TypeError(f"turn_access requires TurnAccessFacts, got {type(facts).__name__}")
            return _decide_turn_access(facts)
        case "hosted_allowed":
            if not isinstance(facts, HostedAllowedFacts):
                raise TypeError(f"hosted_allowed requires HostedAllowedFacts, got {type(facts).__name__}")
            return _decide_hosted_allowed(facts)
        case "hosted_voice":
            if not isinstance(facts, HostedVoiceFacts):
                raise TypeError(f"hosted_voice requires HostedVoiceFacts, got {type(facts).__name__}")
            return _decide_hosted_voice(facts)
        case "model_route":
            if not isinstance(facts, ModelRouteFacts):
                raise TypeError(f"model_route requires ModelRouteFacts, got {type(facts).__name__}")
            return decide_model_route(facts)
        case "memory_reads":
            if not isinstance(facts, MemoryReadsFacts):
                raise TypeError(f"memory_reads requires MemoryReadsFacts, got {type(facts).__name__}")
            return _decide_memory_reads(facts)
        case "memory_visibility":
            if not isinstance(facts, MemoryVisibilityFacts):
                raise TypeError(f"memory_visibility requires MemoryVisibilityFacts, got {type(facts).__name__}")
            return _decide_memory_visibility(facts)
        case "memory_start":
            if not isinstance(facts, MemoryStartFacts):
                raise TypeError(f"memory_start requires MemoryStartFacts, got {type(facts).__name__}")
            return _decide_memory_start(facts)
        case "memory_keep":
            if not isinstance(facts, MemoryKeepFacts):
                raise TypeError(f"memory_keep requires MemoryKeepFacts, got {type(facts).__name__}")
            return _decide_memory_keep(facts)
        case "ask_first":
            if not isinstance(facts, AskFirstFacts):
                raise TypeError(f"ask_first requires AskFirstFacts, got {type(facts).__name__}")
            return _decide_ask_first(facts)
        case "open_question":
            if not isinstance(facts, OpenQuestionFacts):
                raise TypeError(f"open_question requires OpenQuestionFacts, got {type(facts).__name__}")
            return _decide_open_question(facts)
        case "unsure_wake":
            if not isinstance(facts, UnsureWakeFacts):
                raise TypeError(f"unsure_wake requires UnsureWakeFacts, got {type(facts).__name__}")
            return _decide_unsure_wake(facts)
        case "skill_choice":
            if not isinstance(facts, SkillChoiceFacts):
                raise TypeError(f"skill_choice requires SkillChoiceFacts, got {type(facts).__name__}")
            return _decide_skill_choice(facts)
        case "carried_yes":
            if not isinstance(facts, CarriedYesFacts):
                raise TypeError(f"carried_yes requires CarriedYesFacts, got {type(facts).__name__}")
            return _decide_carried_yes(facts)
        case "stt_hints":
            if not isinstance(facts, SttHintsFacts):
                raise TypeError(f"stt_hints requires SttHintsFacts, got {type(facts).__name__}")
            return _decide_stt_hints(facts)
        case "mistake_capture":
            if not isinstance(facts, MistakeCaptureFacts):
                raise TypeError(f"mistake_capture requires MistakeCaptureFacts, got {type(facts).__name__}")
            return _decide_mistake_capture(facts)
        case _:
            assert_never(name)
