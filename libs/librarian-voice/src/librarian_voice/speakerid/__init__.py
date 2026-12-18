"""Per-person voice identification: profiles, a fail-closed policy, evaluation, and the STT-side side channel.

Privacy default everywhere: unknown, low-confidence, ambiguous or too-short means the most restrictive viewer
(``Tier.RESTRICTED``, treated as a child). Embeddings are voice-derived data: they stay on local disk outside any
git checkout (``ProfileStore.save`` refuses a path inside one). No module here opens a network connection.
"""

from librarian_voice.speakerid.access import (
    Cap, DeviceProfile, IdentityConfig, IdentityMode, TurnAccess, UnknownVoice, resolve_access,
)
from librarian_voice.speakerid.ledger import IdentityLedger, Match
from librarian_voice.speakerid.policy import Decision, Policy, ProfileStore, Role, Tier, decide

__all__ = ["Cap", "DeviceProfile", "IdentityConfig", "IdentityMode", "TurnAccess", "UnknownVoice", "resolve_access",
           "Decision", "IdentityLedger", "Match", "Policy", "ProfileStore", "Role", "Tier", "decide"]
