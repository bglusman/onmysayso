"""The turn decision: one frozen value, built once per turn, consumed everywhere authority is checked.

``TurnDecision`` holds only what cannot be derived: the ``TurnAccess`` (profile, caps, basis), the privacy ``mode``, the
``person`` and the memory zone. Everything else (guest, child, hosted, text logging) is a property of those, so no
two fields can disagree. ``household.decisions.decide("turn_access", ...)`` owns the logic; ``decide_turn`` is a thin
wrapper over it, and consumers take ``TurnDecision`` as a required keyword-only argument.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from onmysayso_memory.memory import MODES
from onmysayso_voice.speakerid.access import Cap, TurnAccess

from household.authority import ProfileName
from household.decisions import (
    PLAYING_UNRECOGNIZED,
    HostedAllowedFacts,
    TurnAccessFacts,
    apply_own_memory,
    decide,
    is_child,
    is_guest,
    is_keeps_to_self,
    is_lowered,
    is_lowered_adult,
    is_own_private_reader,
    to_turn_access,
    unwrap_decision,
)
from household.gateway import SlotView

if TYPE_CHECKING:
    from household.policy_engine import PolicyDispatcher


@dataclass(frozen=True)
class TurnDecision:
    """What one turn may do. Never Optional, never defaulted at a call site."""

    access: TurnAccess
    mode: str
    person: str | None
    memory_zone: str | None = None
    context_private: bool = False
    own_memory: bool = False  # a child whose household gave them a memory: what they said, and nobody else's
    assumed_high_harm: bool = False  # HIGH_HARM stripped because this turn's voice is only assumed
    dispatcher: PolicyDispatcher | None = field(default=None, compare=False, repr=False)
    set_home: bool = False  # a device or client set to private or off the record: its words stay home, as it was promised
    kept_home: bool = False  # "keep this at home": no hosted model sees this turn's words, whatever a policy answers
    after_kept_home: bool = False  # a turn kept at home is in this conversation: this one may be about it

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")

    @property
    def profile(self) -> ProfileName:
        return ProfileName(self.access.profile)

    @property
    def perhaps_the_tv(self) -> bool:
        """A source plays, and neither a button nor a known voice says that a person spoke."""
        return self.access.reason == PLAYING_UNRECOGNIZED

    @property
    def lowered_adult(self) -> bool:
        """An adult account lowered to teen for this turn: what fuller turns left behind is not this voice's to read."""
        return is_lowered_adult(self.access.reason)

    @property
    def lowered(self) -> bool:
        """The gateway lowered this account for this turn, mostly because the voice did not match its holder."""
        return is_lowered(self.access.reason)

    @property
    def own_private_reader(self) -> bool:
        """A teen reads their own private memory; an adult account lowered to teen for one turn does not."""
        return is_own_private_reader(profile=self.access.profile, reason=self.access.reason, own_memory=self.own_memory)

    @property
    def keeps_to_self(self) -> bool:
        """What is said in this turn is stored for this person alone."""
        return is_keeps_to_self(profile=self.access.profile, own_memory=self.own_memory)

    def with_own_memory(self) -> TurnDecision:
        """For a child's own account, in its own voice; anybody else stays as they are."""
        caps, granted = apply_own_memory(
            profile=self.access.profile,
            reason=self.access.reason,
            person=self.person,
            caps=self.access.caps.value,
        )
        if not granted:
            return self
        return replace(self, access=replace(self.access, caps=Cap(caps)), own_memory=True)

    @property
    def private_turn(self) -> bool:
        """The speaker asked for this turn to be private or off the record: no timers, programs or game either."""
        return self.mode != "normal" or self.kept_home

    @property
    def holds_private(self) -> bool:
        """The prompt may carry private content, from this turn or an earlier one: no network tool gets it, and what
        is said or stored is this person's alone. Local tools are only withheld by ``private_turn``. Which models may hear
        it is ``hosted_allowed``."""
        return self.private_turn or self.context_private or self.after_kept_home

    @property
    def no_store(self) -> bool:
        return self.mode == "off_the_record"

    @property
    def child(self) -> bool:
        # The device's own profile survives a guest hint (a child device lowered to guest is still a child's device).
        # An unknown ceiling is CHILD-profiled, so it is a child here too: the one deliberate tightening of this refactor.
        return is_child(self.access.device_profile.value)

    @property
    def guest(self) -> bool:
        """A guest profile (shared device, or a hint that lowered the turn) or nobody in particular (D29)."""
        return is_guest(profile=self.access.profile, person=self.person)

    def allows(self, cap: Cap) -> bool:
        return self.access.allows(cap)

    @property
    def hosted_allowed(self) -> bool:
        """A hosted model may see this turn: nothing in the prompt that stays home, not a guest, and the caps include hosted
        models. "Just for me" and "off the record" are about the household and about saving, and do not stop it."""
        return not (self.kept_home or self.after_kept_home) and unwrap_decision(
            (self.dispatcher.decide if self.dispatcher is not None else decide)(
                "hosted_allowed",
                HostedAllowedFacts(
                    caps=self.access.caps.value,
                    guest=self.guest,
                    holds_private=self.context_private or self.set_home,
                ),
            )
        ).allowed

    @property
    def decision_model_may_hear(self) -> bool:
        """This turn's own words, and nothing from before it, may go to a hosted decision model: to ask whether they were
        meant for the assistant and which skill they are for. Something private that the home models would read beside them
        does not stop that; keeping at home does, also for what is said after it."""
        return replace(self, context_private=False).hosted_allowed

    @property
    def decision_model_may_pick(self) -> bool:
        """As ``hosted_allowed``, for what a skill asks later, which may carry what earlier turns filled in."""
        return self.hosted_allowed

    @property
    def logs_text(self) -> bool:
        """Only a full-adult non-gateway turn may keep utterance text in a log, and a turn holding private content never does."""
        return (
            self.access.logs_text
            and self.access.basis != "gateway_attestation"
            and not self.holds_private
            and not self.guest
        )


def decide_turn(
    *,
    ceiling: str,
    user: str | None,
    mode: str,
    guest_hint: bool,
    memory_zone: str | None = None,
    speaker: SlotView | None = None,
    limit: str | None = None,
    playing: bool = False,
    turn_source: str | None = None,
    voice_recognized: bool = False,
    place: str = "home",
    dispatcher: PolicyDispatcher | None = None,
) -> TurnDecision:
    """Asks the ``turn_access`` decision and gives callers its answer as a ``TurnDecision``."""
    if speaker is not None:
        facts = TurnAccessFacts(
            ceiling=ceiling,
            device_user=None,
            is_gateway=True,
            mode=mode,
            guest_hint=guest_hint,
            limit=limit,
            speaker_state=speaker.state.value,
            speaker_person=speaker.person,
            speaker_ceiling=speaker.ceiling,
            speaker_caps=speaker.caps.value,
            playing=playing,
            turn_source=turn_source,
            voice_recognized=voice_recognized,
            place=place,
            others_listening=speaker.others_listening,
        )
    else:
        facts = TurnAccessFacts(
            ceiling=ceiling,
            device_user=user,
            is_gateway=False,
            mode=mode,
            guest_hint=guest_hint,
            limit=limit,
            speaker_state="none",
            speaker_person=None,
            speaker_ceiling="unknown",
            speaker_caps=0,
            playing=playing,
            turn_source=turn_source,
            voice_recognized=voice_recognized,
            place=place,
            others_listening=False,
        )
    outcome = unwrap_decision(
        dispatcher.decide("turn_access", facts) if dispatcher is not None else decide("turn_access", facts)
    )
    return TurnDecision(
        access=to_turn_access(outcome),
        mode=mode,
        person=outcome.person,
        memory_zone=memory_zone,
        dispatcher=dispatcher,
    )
