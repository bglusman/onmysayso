"""Allowlisted built-in decision route groups configured by name."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from onmysayso_tools.alarm_skills import ALARM_SKILL, REMINDER_SKILL
from onmysayso_tools.announce_skill import ANNOUNCE_SKILL
from onmysayso_tools.books_skill import BOOKS_SKILL
from onmysayso_tools.calculator_skill import CALCULATOR_SKILL
from onmysayso_tools.calendar_skill import CALENDAR_SKILL, CalendarSettings, parse_calendar_settings
from onmysayso_tools.light_skill import LIGHTS_SKILL, make_lights_skill
from onmysayso_tools.list_skill import LISTS_SKILL, ListSettings, make_lists_skill, parse_list_settings
from onmysayso_tools.media_skill import MEDIA_SKILL, parse_music_settings
from onmysayso_tools.skill_spec import Skill
from onmysayso_tools.spoken_routes import (
    CLOCK_SKILL, FORGET_SKILL, GAME_SKILL, LEARNING_SKILL, LISTENING_SKILL, RECALL_SKILL, RECIPE_SKILL, REMEMBER_SKILL, WEB_SKILL,
    make_devices_skill, make_web_skill, parse_web_settings,
)
from onmysayso_tools.timer_routes import TIMER_ROUTES
from onmysayso_tools.weather_skill import WEATHER_SKILL

TARGET_PICKERS: tuple[str, ...] = ("model", "exact")

BUILTIN_ROUTE_GROUPS: dict[str, tuple[Skill, ...]] = {
    "announce": (ANNOUNCE_SKILL,),
    "books": (BOOKS_SKILL,),
    "timers": TIMER_ROUTES,
    "lights": (LIGHTS_SKILL,),
    "lists": (LISTS_SKILL,),
    "calendar": (CALENDAR_SKILL,),
    "weather": (WEATHER_SKILL,),
    "alarms": (ALARM_SKILL,),
    "reminders": (REMINDER_SKILL,),
    "calculator": (CALCULATOR_SKILL,),
    "media": (MEDIA_SKILL,),
    "clock": (CLOCK_SKILL,),
    "memory": (REMEMBER_SKILL, RECALL_SKILL, FORGET_SKILL),
    "web": (WEB_SKILL,),
    "devices": (make_devices_skill(),),
    "recipes": (RECIPE_SKILL,),
    "listening": (LISTENING_SKILL,),
    "learning": (LEARNING_SKILL,),
    "game": (GAME_SKILL,),
}

BUILTIN_ROUTE_NAMES: tuple[str, ...] = tuple(BUILTIN_ROUTE_GROUPS)

_SETTINGS_PARSERS: dict[str, Any] = {
    "lists": parse_list_settings,
    "calendar": parse_calendar_settings,
    MEDIA_SKILL.name: parse_music_settings,
    WEB_SKILL.name: parse_web_settings,
}


def left_out_routes(names: Sequence[str], skill_settings: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Skills that are set up under ``skills`` and yet off, because ``decisions.routes`` does not name them."""
    return tuple(n for n in ("calendar",) if n not in names and not unconfigured_routes((n,), skill_settings))


def unconfigured_routes(names: Sequence[str], skill_settings: Mapping[str, Any] | None = None) -> frozenset[str]:
    """Those of ``names`` that stay off because nothing has been set up for them: a calendar skill with no calendar."""
    raw = skill_settings.get("calendar") if isinstance(skill_settings, Mapping) else None
    settings = raw if isinstance(raw, CalendarSettings) else parse_calendar_settings(raw)
    return frozenset(n for n in names if n == "calendar" and not settings.calendars)


def equipped_routes(names: Sequence[str], places: Iterable[Any]) -> tuple[str, ...]:
    """``names`` without the groups that no place of the household has the equipment for."""
    places = tuple(places)
    speakers = any(place.media is not None for place in places)
    recipes = any(getattr(place, "recipes", None) is not None for place in places)  # set on the household itself
    return tuple(name for name in names if (name != "media" or speakers) and (name != "recipes" or recipes))


def place_skill_extra(place: Any) -> dict[str, Any]:
    """Per-turn settings, by skill name, that come from the equipment of the place."""
    return {} if place.media is None else {MEDIA_SKILL.name: place.media.skill_context()}


def validate_skill_settings(raw_skills: Mapping[str, Any]) -> dict[str, Any]:
    """Validate known built-in skill settings; unknown skill sections stay as plain dicts."""
    out: dict[str, Any] = {}
    for name, value in raw_skills.items():
        parser = _SETTINGS_PARSERS.get(name)
        out[name] = parser(value) if parser is not None else dict(value)
    return out


def load_builtin_routes(
    names: Sequence[str],
    *,
    target_picker: str = "model",
    skill_settings: Mapping[str, Any] | None = None,
) -> tuple[Skill, ...]:
    """Return all declared routes for the configured group names."""
    if target_picker not in TARGET_PICKERS:
        raise ValueError(f"unknown target_picker {target_picker!r}; expected one of {TARGET_PICKERS}")
    out: list[Skill] = []
    for name in names:
        if name not in BUILTIN_ROUTE_GROUPS:
            raise ValueError(f"unknown decisions route group {name!r}; expected one of {BUILTIN_ROUTE_NAMES}")
        if name == "lights":
            out.append(make_lights_skill(send_targets=(target_picker == "model")))
        elif name == "devices":
            out.append(make_devices_skill(send_targets=(target_picker == "model")))
        elif name == "web":
            raw = skill_settings.get(WEB_SKILL.name) if isinstance(skill_settings, Mapping) else None
            out.append(make_web_skill(**parse_web_settings(raw)))
        elif name == "lists":
            raw = skill_settings.get("lists") if isinstance(skill_settings, Mapping) else None
            settings = raw if isinstance(raw, ListSettings) else parse_list_settings(raw)
            out.append(make_lists_skill(settings=settings))
        else:
            out.extend(BUILTIN_ROUTE_GROUPS[name])
    return tuple(out)
