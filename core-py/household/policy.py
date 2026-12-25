"""The turn decision: one frozen value, built once per turn, consumed everywhere authority is checked.

``TurnDecision`` holds only what cannot be derived: the ``TurnAccess`` (profile, caps, basis), the privacy ``mode``, the
``person`` and the memory zone. Everything else (guest, child, hosted, text logging) is a property of those, so no
two fields can disagree. ``decide_turn`` is the only constructor call in production code (AGENTS.md authority
patterns 1 and 3); consumers take it as a required keyword-only argument.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import assert_never

from librarian_memory.memory import MODES
from librarian_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess

from household.authority import ProfileName, access_for_turn, parse_profile
from household.gateway import SlotState, SlotView


@dataclass(frozen=True)
class TurnDecision:
    """What one turn may do. Never Optional, never defaulted at a call site."""

    access: TurnAccess
    mode: str
    person: str | None
    memory_zone: str | None = None
    context_private: bool = False
    own_memory: bool = False  # a child whose household gave them a memory: what they said, and nobody else's

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")

    @property
    def profile(self) -> ProfileName:
        return ProfileName(self.access.profile)

    @property
    def lowered_adult(self) -> bool:
        """An adult account lowered to teen for this turn: what fuller turns left behind is not this voice's to read."""
        return self.access.reason == _LOWERED_TO_TEEN

    @property
    def lowered(self) -> bool:
        """The gateway lowered this account for this turn, mostly because the voice did not match its holder."""
        return self.access.reason in (_LOWERED_TO_TEEN, _LOWERED_TO_RESTRICTED)

    @property
    def own_private_reader(self) -> bool:
        """A teen reads their own private memory; an adult account lowered to teen for one turn does not."""
        if self.own_memory:
            return True
        return self.profile == ProfileName.TEEN and not self.lowered_adult

    @property
    def keeps_to_self(self) -> bool:
        """What is said in this turn is stored for this person alone."""
        return self.profile == ProfileName.TEEN or self.own_memory

    def with_own_memory(self) -> TurnDecision:
        """For a child's own account, in its own voice; anybody else stays as they are."""
        if self.profile != ProfileName.CHILD or self.lowered or self.person is None:
            return self
        caps = self.access.caps | Cap.MEMORY_READ | Cap.MEMORY_WRITE
        return replace(self, access=replace(self.access, caps=caps), own_memory=True)

    @property
    def private_turn(self) -> bool:
        """The speaker asked for this turn to be private or off the record: no timers, programs or game either."""
        return self.mode != "normal"

    @property
    def holds_private(self) -> bool:
        """The prompt may carry private content, from this turn or an earlier one: nothing may leave the house, and what
        is said or stored is this person's alone. Local tools are only withheld by ``private_turn``."""
        return self.private_turn or self.context_private

    @property
    def no_store(self) -> bool:
        return self.mode == "off_the_record"

    @property
    def child(self) -> bool:
        # The device's own profile survives a guest hint (a child device lowered to guest is still a child's device).
        # An unknown ceiling is CHILD-profiled, so it is a child here too: the one deliberate tightening of this refactor.
        return self.access.device_profile == DeviceProfile.CHILD

    @property
    def guest(self) -> bool:
        """A guest profile (shared device, or a hint that lowered the turn) or nobody in particular (D29)."""
        return self.access.profile == ProfileName.GUEST.value or self.person is None

    def allows(self, cap: Cap) -> bool:
        return self.access.allows(cap)

    @property
    def hosted_allowed(self) -> bool:
        """A hosted model may see this turn: nothing private in it, not a guest, and the caps include hosted models."""
        return not self.holds_private and not self.guest and self.access.allows(Cap.HOSTED_MODELS)

    @property
    def logs_text(self) -> bool:
        """Only a full-adult non-gateway turn may keep utterance text in a log, and a turn holding private content never does."""
        return (
            self.access.logs_text
            and self.access.basis != "gateway_attestation"
            and not self.holds_private
            and not self.guest
        )


# An adult account lowered to teen for this turn: it gets the teen's limits, not a teen's right to read this account's
# private memory (which would be more than the adult attestation itself grants).
_LOWERED_TO_TEEN = "gateway_limit"
_LOWERED_TO_RESTRICTED = "gateway_restricted"  # the voice may well not be the account holder's


def _gateway_access(*, speaker: SlotView, guest_hint: bool, limit: str | None) -> TurnAccess:
    match speaker.state:
        case SlotState.IDENTIFIED:
            prof = parse_profile(speaker.ceiling)
            caps = speaker.caps & PROFILES[prof.value]
            # The gateway's ceiling for this speaker only lowers: a restricted account gets what a voice nobody can place
            # gets, with a child's protections, and stays the same person (so a timer it was promised still rings). A guest
            # stays a guest: a child's profile would give it a name back.
            reason = "gateway_attestation"
            if limit == "teen":
                caps &= PROFILES[ProfileName.TEEN.value]
                if prof == ProfileName.ADULT:
                    prof, reason = ProfileName.TEEN, _LOWERED_TO_TEEN
            elif limit == "restricted":
                caps &= PROFILES[ProfileName.UNKNOWN.value]
                if prof in (ProfileName.ADULT, ProfileName.TEEN, ProfileName.HOUSEHOLD):
                    prof, reason = ProfileName.CHILD, _LOWERED_TO_RESTRICTED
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
                person=speaker.person,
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
            assert_never(speaker.state)


def decide_turn(
    *,
    ceiling: str,
    user: str | None,
    mode: str,
    guest_hint: bool,
    memory_zone: str | None = None,
    speaker: SlotView | None = None,
    limit: str | None = None,
) -> TurnDecision:
    """Build the decision from the device record (``ceiling``, ``user``), mode, hint, and optional gateway slot."""
    if speaker is not None:
        access = _gateway_access(speaker=speaker, guest_hint=guest_hint, limit=limit)
    else:  # a device record has no speaker to lower: a limit asked for there is a guest turn
        access = access_for_turn(ceiling=ceiling, user=user, guest_hint=guest_hint or limit is not None)
    return TurnDecision(access=access, mode=mode, person=access.person, memory_zone=memory_zone)
