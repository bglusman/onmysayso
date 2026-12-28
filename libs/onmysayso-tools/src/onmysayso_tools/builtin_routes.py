"""Allowlisted built-in decision route groups configured by name."""

from __future__ import annotations

from collections.abc import Sequence

from onmysayso_tools.light_routes import LIGHT_ROUTES, TARGET_PICKERS, make_light_routes
from onmysayso_tools.skill_spec import Skill
from onmysayso_tools.timer_routes import TIMER_ROUTES

BUILTIN_ROUTE_GROUPS: dict[str, tuple[Skill, ...]] = {
    "timers": TIMER_ROUTES,
    "lights": LIGHT_ROUTES,
}

BUILTIN_ROUTE_NAMES: tuple[str, ...] = tuple(BUILTIN_ROUTE_GROUPS)


def load_builtin_routes(names: Sequence[str], *, target_picker: str = "model") -> tuple[Skill, ...]:
    """Return all declared routes for the configured group names."""
    if target_picker not in TARGET_PICKERS:
        raise ValueError(f"unknown target_picker {target_picker!r}; expected one of {TARGET_PICKERS}")
    out: list[Skill] = []
    for name in names:
        if name not in BUILTIN_ROUTE_GROUPS:
            raise ValueError(f"unknown decisions route group {name!r}; expected one of {BUILTIN_ROUTE_NAMES}")
        if name == "lights":
            out.extend(LIGHT_ROUTES if target_picker == "model" else make_light_routes(target_picker=target_picker))
        else:
            out.extend(BUILTIN_ROUTE_GROUPS[name])
    return tuple(out)
