"""The turn's access: the transport's ceiling, lowered (never raised) by a voice result.

Built from the existing identity modules: ``Tier``/``Decision`` (policy), ``PROFILES``/``TurnAccess`` (access) and
``from_participant`` (the LiveKit directory). A remote room is a SHARED channel, so no turn here reaches the high-harm
capabilities whatever the account (the same cap a shared device has).
"""

from __future__ import annotations

from librarian_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
from librarian_voice.speakerid.livekit import ParticipantDirectory, from_participant
from librarian_voice.speakerid.policy import Decision, Tier

_PROFILE = {Tier.ADULT: "adult", Tier.TEEN: "teen", Tier.RESTRICTED: "unknown"}
CHANNEL = DeviceProfile.SHARED


def ceiling_for(identity: str, directory: ParticipantDirectory) -> Tier:
    """The ceiling of an authenticated identity: its directory role, and RESTRICTED for any identity not listed (a
    guest, an unknown account) or listed as a shared device (whose voices need identification)."""
    return from_participant(identity, directory).tier


def access_for(ceiling: Tier, voice: Decision | None) -> TurnAccess:
    """``voice`` None means no voice evidence: the ceiling stands. A voice that places the turn BELOW the ceiling lowers
    it; a voice that says higher changes nothing."""
    tier, basis = ceiling, "transport_ceiling"
    if voice is not None and voice.tier < ceiling:
        tier, basis = Tier(voice.tier), "voice_lower"
    profile = _PROFILE[tier]
    return TurnAccess(profile, PROFILES[profile] & CHANNEL.ceiling, CHANNEL, basis, None, "transport")
