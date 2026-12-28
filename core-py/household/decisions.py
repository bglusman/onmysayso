"""Named policy-decision boundary over plain data.

Owns ``turn_access``, ``hosted_allowed`` and ``model_route``; later steps move the remaining decisions behind ``decide``
one at a time.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, assert_never, overload

from onmysayso_memory.memory import MODES
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess

from household.authority import ProfileName, parse_profile
from household.gateway import SlotState

# An adult account lowered to teen for this turn: it gets the teen's limits, not a teen's right to read this account's
# private memory (which would be more than the adult attestation itself grants).
LOWERED_TO_TEEN = "gateway_limit"
LOWERED_TO_RESTRICTED = "gateway_restricted"  # the voice may well not be the account holder's

T = TypeVar("T")
DecisionName = Literal["turn_access", "hosted_allowed", "model_route"]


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



def is_lowered_adult(reason: str) -> bool:
    """An adult account lowered to teen for this turn."""
    return reason == LOWERED_TO_TEEN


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
    """A teen reads their own private memory; an adult account lowered to teen for one turn does not."""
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
        )
    else:  # a device record has no speaker to lower: a limit asked for there is a guest turn
        access = _device_access(
            ceiling=facts.ceiling,
            user=facts.device_user,
            guest_hint=facts.guest_hint or facts.limit is not None,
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


def takes_hosted(*, prefer_hosted: bool, allowed: bool) -> bool:
    """The hosted model is used when it is preferred and the turn may go to one. The one place that says so."""
    return bool(prefer_hosted and allowed)


def _decide_model_route(facts: ModelRouteFacts) -> DecisionResult[ModelRouteOutcome]:
    hosted = unwrap_decision(
        decide(
            "hosted_allowed",
            HostedAllowedFacts(
                caps=facts.caps,
                guest=facts.guest,
                holds_private=facts.holds_private,
            ),
        )
    )
    use_hosted = takes_hosted(prefer_hosted=facts.prefer_hosted, allowed=hosted.allowed)
    private_model_available = facts.has_local and facts.local_is_private
    cap_set = Cap(facts.caps)
    viewer_local = (
        not use_hosted
        and private_model_available
        and (Cap.READ_PRIVATE_MEMORY in cap_set or facts.own_private_reader)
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


DecisionFacts = TurnAccessFacts | HostedAllowedFacts | ModelRouteFacts
DecisionResults = (
    DecisionResult[TurnAccessOutcome] | DecisionResult[HostedAllowedOutcome] | DecisionResult[ModelRouteOutcome]
)


@overload
def decide(name: Literal["turn_access"], facts: TurnAccessFacts) -> DecisionResult[TurnAccessOutcome]: ...


@overload
def decide(name: Literal["hosted_allowed"], facts: HostedAllowedFacts) -> DecisionResult[HostedAllowedOutcome]: ...


@overload
def decide(name: Literal["model_route"], facts: ModelRouteFacts) -> DecisionResult[ModelRouteOutcome]: ...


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
        case "model_route":
            if not isinstance(facts, ModelRouteFacts):
                raise TypeError(f"model_route requires ModelRouteFacts, got {type(facts).__name__}")
            return _decide_model_route(facts)
        case _:
            assert_never(name)
