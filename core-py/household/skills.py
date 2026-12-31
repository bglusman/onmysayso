"""Spoken descriptions of the tools available on the current turn."""
from __future__ import annotations

import re
from collections.abc import Iterable

from onmysayso_tools.skill_index import spoken_abilities

from household.questions import GAME_DESCRIPTION
from household.socratic import DESCRIPTION as SOCRATIC_DESCRIPTION


MAX_SPOKEN_WORDS = 45


def _join_short(items: list[str]) -> str:
    """Join spoken labels into one sentence staying within ``MAX_SPOKEN_WORDS``."""
    kept: list[str] = []
    for i, item in enumerate(items):
        candidate = kept + [item]
        tail = candidate if i == len(items) - 1 else candidate + ["more"]
        body = tail[0] if len(tail) == 1 else ", ".join(tail[:-1]) + ", and " + tail[-1]
        if len(f"I can {body}.".split()) <= MAX_SPOKEN_WORDS:
            kept = candidate
        else:
            if kept:
                return f"I can {', '.join(kept)}, and more."
            return "I can " + " ".join(item.split()[: MAX_SPOKEN_WORDS - 3]) + "."
    if len(kept) == 1:
        return f"I can {kept[0]}."
    if len(kept) == 2:
        return f"I can {kept[0]} and {kept[1]}."
    return f"I can {', '.join(kept[:-1])}, and {kept[-1]}."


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
    descriptions = spoken_abilities(names)
    if socratic_available and descriptions:
        descriptions.append("teach you something if you say start learning mode")
    descriptions += sorted({f"use {name.partition('__')[0].replace('_', ' ')}" for name in names if "__" in name})  # MCP servers
    if not descriptions and socratic_available:
        return "Socratic learning mode is available. Say start learning mode to try it."
    return _join_short(descriptions) if descriptions else "I have no tools available on this turn."


MEDIA_PROMPT = ("You can play music and audiobooks on the house speakers with the media tool: call it for any request to "
                "play, pause, skip, change the volume of, or ask about what is playing. For a song named without an artist, "
                "film or album, set known_for to the artist of its best-known recording if you know one. Confirm in a few words; never "
                "read out ids or links. If it says something failed or isn't set up, say so with the reason it gives, in "
                "plain words, never just that there was an error.")
RECIPE_PROMPT = ("Recipes come ONLY from the recipe tool, never from your own knowledge: for any request for a recipe, "
                 "ingredients or a cooking step, call it first, and if it finds nothing say so instead of inventing one. "
                 "You can look up recipes with the recipe tool. Say the dish name and its ingredients first, then offer "
                 "the steps; read exactly one step per reply and wait for the user to say next, repeat or stop.")


def capability_prompt(available: Iterable[str]) -> str:
    """System-prompt lines for the optional skills that are offered on this turn (nothing for a skill that is not)."""
    names = set(available)
    return " ".join(p for n, p in (("media", MEDIA_PROMPT), ("recipe", RECIPE_PROMPT)) if n in names)
