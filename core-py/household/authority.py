"""Turn authority: single builder for ``TurnAccess``, tool capability mapping, and dispatch enforcement.

Follows AGENTS.md authority patterns 1-5:
- ``TurnAccess`` is built in ONE place (``access_for_turn``) and passed as a required keyword-only argument everywhere
  routing, memory, tool offering, or tool dispatch is decided. Never Optional, never defaulted.
- Closed vocabulary ``ProfileName`` is consumed with ``match`` and ``assert_never``; any unknown ceiling string fails
  closed to ``ProfileName.UNKNOWN``.
- ``TOOL_CAP`` covers every tool in ``librarian_tools.tools.BY_NAME``; an unknown tool name maps to ``Cap.LOCKS``
  (most restrictive, denied unless explicitly permitted).
- Tool capability is checked both when building the offered schema list AND again at dispatch time.
"""

from __future__ import annotations

import enum
from typing import Any, assert_never

from librarian_tools.tools import BY_NAME, Tool, ToolContext, dispatch, offered
from librarian_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess


class ProfileName(enum.Enum):
    """Closed vocabulary of ceiling profile names from ``librarian_voice.speakerid.access.PROFILES``."""

    ADULT = "adult"
    TEEN = "teen"
    HOUSEHOLD = "household"
    GUEST = "guest"
    CHILD = "child"
    UNKNOWN = "unknown"


def parse_profile(name: str) -> ProfileName:
    """Resolve a ceiling name; any unknown value fails closed to ``ProfileName.UNKNOWN``."""
    key = (name or "").strip().lower()
    try:
        return ProfileName(key)
    except ValueError:
        return ProfileName.UNKNOWN


def access_for_turn(*, ceiling: str, user: str | None, guest_hint: bool) -> TurnAccess:
    """Single builder for a turn's ``TurnAccess``.

    The device's configured ``ceiling`` sets the maximum capability set. A client ``guest`` hint may only lower
    capabilities to ``guest`` and clear ``person``.
    """
    prof = parse_profile(ceiling)
    ceiling_caps = PROFILES[prof.value]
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
        caps=PROFILES[prof.value],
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


# Capability required by every tool in librarian_tools.tools.BY_NAME. Tested equal to BY_NAME.keys().
TOOL_CAP: dict[str, Cap] = {
    "set_timer": Cap.TIMERS,
    "query_timer": Cap.TIMERS,
    "list_timers": Cap.TIMERS,
    "cancel_timer": Cap.TIMERS,
    "office_light": Cap.DEVICE_CONTROL,
    "ha_state": Cap.DEVICE_CONTROL,
    "weather": Cap.LOCAL_ANSWER,
    "web_search": Cap.WEB_EGRESS,
    "fetch_url": Cap.WEB_EGRESS,
    "remember": Cap.MEMORY_WRITE,
    "memory_search": Cap.MEMORY_READ,
    "forget": Cap.MEMORY_WRITE,
    "get_time": Cap.LOCAL_ANSWER,
}


def cap_for_tool(name: str) -> Cap:
    """Capability required to offer or run ``name``. Unknown tool names map to the most restrictive cap."""
    return TOOL_CAP.get(name, Cap.LOCKS)


def offered_tools(*, access: TurnAccess, private: bool, child: bool) -> list[Tool]:
    """Tools offered to the model for this turn: intersection of privacy/child rules and ``TurnAccess`` caps."""
    return [t for t in offered(private, child) if access.allows(cap_for_tool(t.name))]


def dispatch_tool(name: str, args: dict[str, Any], ctx: ToolContext, *, access: TurnAccess) -> str:
    """Check ``TurnAccess`` again at call time before delegating to ``librarian_tools.tools.dispatch``."""
    if name not in BY_NAME:
        return f"error: unknown tool {name!r}"
    if not access.allows(cap_for_tool(name)):
        return f"refused: {name} is not permitted for this turn"
    return dispatch(name, args, ctx)


def may_use_hosted(*, access: TurnAccess, mode: str, guest: bool, prefer_hosted: bool) -> bool:
    """True only when hosted is preferred, mode is normal, not guest, and ``TurnAccess`` grants HOSTED_MODELS."""
    return bool(prefer_hosted and mode == "normal" and not guest and access.allows(Cap.HOSTED_MODELS))
