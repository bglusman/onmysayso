"""LiveKit path: each participant's token-authenticated identity names the speaker; no voice model needed."""

from __future__ import annotations

from dataclasses import dataclass

from librarian_voice.speakerid.policy import ROLE_TIER, Decision, Role, Tier


@dataclass(frozen=True)
class ParticipantDirectory:
    """participant identity (set by our token service, never by the client) -> (profile, role).
    ``shared`` identities (a room speaker, a kiosk) carry many voices and need voice identification."""

    members: dict[str, tuple[str, Role]]
    shared: frozenset[str] = frozenset()


def from_participant(identity: str, directory: ParticipantDirectory, voice: Decision | None = None) -> Decision:
    """Authenticated personal track -> that member. Shared participant -> the voice decision if given, else
    RESTRICTED. Unknown (unauthenticated) participant -> always RESTRICTED, whatever the voice says. A voice decision may only lower the tier for a personal track, never raise it."""
    if identity in directory.members and identity not in directory.shared:
        name, role = directory.members[identity]
        d = Decision(name, ROLE_TIER[role], 1.0, 1.0, "livekit_token", (name,))
        if voice is not None and voice.tier < d.tier:  # e.g. a child talking into a parent's open phone
            return Decision(None, Tier(voice.tier), voice.confidence, voice.margin_to_next, "voice_lowers_tier")
        return d
    if identity in directory.shared and voice is not None:
        return voice
    return Decision.fail_closed("unknown_participant" if identity not in directory.members else "shared_without_voice")
