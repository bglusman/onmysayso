"""Pure Roster resolution for gateway attested accounts and non-gateway devices.

The household ``Roster`` is the single source of person IDs when memory zones are enabled:
- Every gateway attested account must map to a roster person via exact Matrix account lookup; its ``person`` field is
  replaced with the roster id, and a roster person with ``profile="child"`` can never be attested above ``child``.
- Non-gateway devices resolve their memory person by device id first, then by exact (case-insensitive) roster name;
  unknown speakers resolve to ``None``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from librarian_memory.people import PersonId, Roster
from librarian_voice.speakerid.access import PROFILES

from household.config import AttestedAccount
from household.gateway import account_tag


def resolve_gateway_accounts(
    accounts: Mapping[str, AttestedAccount],
    roster: Roster,
) -> dict[str, AttestedAccount]:
    """Validate and resolve gateway attested accounts against ``roster``, replacing ``person`` with the roster id."""
    resolved: dict[str, AttestedAccount] = {}
    for account, spec in accounts.items():
        person_id = roster.by_matrix(account)
        if person_id is None:
            raise ValueError(f"attested account {account_tag(account)} is not on the roster")
        entry = roster.get(person_id)
        if entry is not None and entry.profile == "child" and (PROFILES[spec.ceiling] & ~PROFILES["child"]):
            raise ValueError(
                f"attested account {account_tag(account)} ceiling {spec.ceiling!r} exceeds roster profile 'child'"
            )
        resolved[account] = replace(spec, person=str(person_id))
    return resolved


def memory_person(roster: Roster, device_id: str, user: str | None) -> PersonId | None:
    """Resolve the roster person for a non-gateway device (device id first, then user name; ``None`` if neither)."""
    return roster.by_device(device_id) or roster.by_name(user)
