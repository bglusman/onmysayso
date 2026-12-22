"""Spoken descriptions of the tools available on the current turn."""
from __future__ import annotations

import re
from collections.abc import Iterable

from household.questions import GAME_DESCRIPTION
from household.socratic import DESCRIPTION as SOCRATIC_DESCRIPTION

_GROUPS = (
    ({"get_time"}, "tell the time"),
    ({"weather"}, "check the weather"),
    ({"set_timer", "query_timer", "list_timers", "cancel_timer"}, "manage timers"),
    ({"office_light", "ha_state", "home_assistant"}, "check or control permitted home devices"),
    ({"remember", "memory_search", "forget"}, "save, recall and forget information"),
    ({"web_search", "fetch_url"}, "search and read web pages"),
    ({"run_program"}, "combine permitted tools in a program"),
)


def skill_listing(text: str, available: Iterable[str], *, socratic_available: bool = False) -> str | None:
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    names = set(available)
    if normalized in ("what games can we play", "what games can you play", "list your games"):
        return GAME_DESCRIPTION if "questions_game" in names else "No games are available on this turn."
    if normalized in ("what learning modes do you have", "what is socratic mode", "what is learning mode"):
        return SOCRATIC_DESCRIPTION if socratic_available else "No learning mode is available on this turn."
    if normalized not in ("what can you do", "list your skills", "list skills", "what are your skills",
                           "what skills do you have", "tell me your skills", "what can you help with",
                           "show your skills", "what are you able to do"):
        return None
    descriptions = [label for group, label in _GROUPS if names & group]
    parts = ["I can " + ", ".join(descriptions) + "."] if descriptions else []
    if "questions_game" in names:
        parts.append(GAME_DESCRIPTION)
    if socratic_available:
        parts.append(SOCRATIC_DESCRIPTION)
    return " ".join(parts) if parts else "I have no tools available on this turn."
