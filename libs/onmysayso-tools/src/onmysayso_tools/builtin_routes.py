"""Allowlisted built-in decision route groups configured by name."""

from __future__ import annotations

from collections.abc import Sequence

from onmysayso_tools.skill_spec import Skill
from onmysayso_tools.timer_routes import TIMER_ROUTES

BUILTIN_ROUTE_GROUPS: dict[str, tuple[Skill, ...]] = {
    "timers": TIMER_ROUTES,
}

BUILTIN_ROUTE_NAMES: tuple[str, ...] = tuple(BUILTIN_ROUTE_GROUPS)


def load_builtin_routes(names: Sequence[str]) -> tuple[Skill, ...]:
    """Return all declared routes for the configured group names."""
    out: list[Skill] = []
    for name in names:
        if name not in BUILTIN_ROUTE_GROUPS:
            raise ValueError(f"unknown decisions route group {name!r}; expected one of {BUILTIN_ROUTE_NAMES}")
        out.extend(BUILTIN_ROUTE_GROUPS[name])
    return tuple(out)
