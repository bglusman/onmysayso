"""Allowlisted built-in decision route groups configured by name."""

from __future__ import annotations

from collections.abc import Sequence

from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
from onmysayso_tools.announce_skill import ANNOUNCE_SKILL
from onmysayso_tools.books_skill import BOOKS_SKILL
from onmysayso_tools.light_skill import LIGHTS_SKILL, make_lights_skill
from onmysayso_tools.skill_spec import Skill
from onmysayso_tools.timer_routes import TIMER_ROUTES
from onmysayso_tools.weather_skill import WEATHER_SKILL

TARGET_PICKERS: tuple[str, ...] = ("model", "exact")

BUILTIN_ROUTE_GROUPS: dict[str, tuple[Skill, ...]] = {
    "announce": (ANNOUNCE_SKILL,),
    "books": (BOOKS_SKILL,),
    "timers": TIMER_ROUTES,
    "lights": (LIGHTS_SKILL,),
    "weather": (WEATHER_SKILL,),
    "alarms": (ALARM_SKILL,),
    "reminders": (REMINDER_SKILL,),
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
            out.append(make_lights_skill(send_targets=(target_picker == "model")))
        else:
            out.extend(BUILTIN_ROUTE_GROUPS[name])
    return tuple(out)
