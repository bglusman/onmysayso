"""What each skill says about itself, in words for the people who live in the house.

``Skill`` (``skill_spec``) describes a skill to a model and to the router. ``About`` describes it to a person: what it can do, what
to say, what leaves the house, how far it has been tried, and which setting switches it. An admin page, an index of skills or a
spoken "what can you do" can all be made from it. Who may use a skill is never written here: it follows from the tools it names,
and the core knows the rights of each tool.

``abouts()`` covers every tool of the core exactly once (``apps/household-admin/tests/test_abouts.py``).
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from onmysayso_tools.calculator_skill import CALCULATOR_SKILL
from onmysayso_tools.light_skill import LIGHTS_SKILL
from onmysayso_tools.skill_spec import Skill
from onmysayso_tools.timer_routes import TIMER_ROUTES


class Proof(enum.StrEnum):
    """How far a skill has been tried. Say no more than there is evidence for."""

    HOME = "home"  # used in a real home
    TESTED = "tested"  # automated tests only
    PLANNED = "planned"  # not built yet


@dataclass(frozen=True)
class Switch:
    """The setting of ``household.json`` that turns a skill on or off, as a dotted path.

    ``default`` is what counts when the setting is left out, and ``inside`` when its section is there but does not mention it.
    ``section``: the skill is on when that section exists, and off when it does not. ``needs`` names a section that has to be filled
    in first, because the skill cannot run on a bare switch.
    """

    path: str
    default: bool
    inside: bool = False
    section: bool = False
    needs: str = ""
    on: Any = True  # what is written for on and off
    off: Any = False

    def is_on(self, settings: dict[str, Any]) -> bool:
        value: Any = settings
        *sections, last = self.path.split(".")
        for part in sections:
            if not isinstance(value, dict) or value.get(part) is None:
                return self.default
            value = value[part]
        if not isinstance(value, dict) or last not in value:
            return self.inside if sections else self.default
        value = value[last]
        return value is not None if self.section else value not in (False, None, "none", "")


@dataclass(frozen=True)
class About:
    """One skill, described for a person."""

    name: str
    title: str
    what: str
    examples: tuple[str, ...]
    leaves_house: str  # what goes out, and to whom; "" when nothing does
    proof: Proof
    tools: tuple[str, ...] = ()  # the core's tools it stands for: its rights come from them
    switch: Switch | None = None  # None: it cannot be switched off
    note: str = ""
    route: str = ""  # the group of ``decisions.routes`` it comes with: on unless that list leaves it out

    def __post_init__(self) -> None:
        if not self.name or not self.title or not self.what or not self.examples:
            raise ValueError(f"skill {self.name!r} must say what it is called, what it does and what to say")
        if self.proof is Proof.PLANNED and self.tools:
            raise ValueError(f"skill {self.name!r} is planned, so it has no tools yet")


def _said(skills: Iterable[Skill], each: int = 1) -> tuple[str, ...]:
    """Example sentences taken from the skills themselves, so that they are what the router is really told."""
    return tuple(e for s in skills for e in s.examples[:each])


ABOUTS: tuple[About, ...] = (
    About("timers", "Timers", "Counts down and tells you when time is up. Several at once, each with a name if you like.",
          _said(TIMER_ROUTES), "", Proof.HOME, ("set_timer", "query_timer", "list_timers", "cancel_timer"),
          note="A timer set by one person is announced without its name when others can hear."),
    About("home", "Lights and devices", "Switches and checks what Home Assistant shares with it.",
          (*_said((LIGHTS_SKILL,), 2), "what is the thermostat set to?"), "", Proof.HOME,
          ("home_assistant", "office_light", "ha_state"), Switch("ha.home_tool", default=False),
          note="Locks, garage doors and blinds need a right of their own."),
    About("music", "Music and audiobooks", "Plays, pauses and finds music on the speakers of a room.",
          ("play some jazz in the kitchen", "turn it down", "what is playing?"),
          "The name of what you ask for goes to your music service.", Proof.HOME, ("media",),
          Switch("media.music.backend", default=False, needs="media", on="music_assistant", off="none"),
          note="Audiobooks on Sonos speakers do not work yet."),
    About("recipes", "Recipes", "Finds a recipe and reads it one step at a time.",
          ("find a recipe for pancakes", "what do I need?", "next step"),
          "The name of the dish goes to TheMealDB, a public recipe site.", Proof.TESTED, ("recipe",),
          Switch("recipes.enabled", default=False, inside=True)),
    About("web", "Web search", "Looks something up on the internet and tells you what it found.",
          ("who won the match last night?", "look up opening hours of the pool"),
          "Your search words go to a search engine, and pages it opens see your address.", Proof.TESTED, ("web_search", "fetch_url")),
    About("weather", "Weather", "Tells you what it is like outside, from Home Assistant or Open-Meteo.",
          ("what is the weather like?", "do I need an umbrella?"),
          "When using Open-Meteo, sends only coordinates rounded to one decimal (about 10 km), forecast days and units to Open-Meteo.com (never who asked or the words). Open-Meteo is not called on private turns; ordinary turns of children, guests and unknown voices may still get the weather.",
          Proof.TESTED, ("weather",),
          note="Set weather.place (name, latitude, longitude) in household.json to use Open-Meteo. Weather data by Open-Meteo.com (CC BY 4.0)."),
    About("calculator", "Conversions and sums", "Converts between units of measure and works out simple sums and percentages.",
          CALCULATOR_SKILL.examples, "", Proof.TESTED,
          note="Plain forms only, not money or dates. Volumes are US measures."),
    About("clock", "Time and date", "Tells you the time and the day.", ("what time is it?", "what day is it today?"),
          "", Proof.HOME, ("get_time",)),
    About("memory", "Memory", "Remembers what you ask it to, for you alone or for everyone at home, and forgets it again.",
          ("remember that bins go out on Tuesday", "what did I ask you to remember?", "forget that"), "", Proof.HOME,
          ("remember", "memory_search", "forget"),
          note="Say “off the record” and that part of the conversation is not kept."),
    About("game", "Game of questions", "A word game: answer every question with another question.",
          ("let's play the question game", "what games can we play?"), "", Proof.TESTED, ("questions_game",),
          note="Children can play only when you allow it."),
    About("learning", "Learning mode", "Helps somebody work a thing out by asking the next question instead of giving the answer.",
          ("start learning mode", "help me understand fractions"), "", Proof.TESTED,
          note="It can also be the usual way of answering for one person: see People."),
    About("programs", "Several steps in one go", "Puts a few allowed things together, such as waiting and then switching a light.",
          ("blink the lamp three times",), "", Proof.TESTED, ("run_program",), Switch("programs", default=False, section=True),
          note="It can never do more than the person asking may do."),
    About("lists", "Shopping and to-do lists", "Adds to the lists you keep in Home Assistant, reads them out and ticks things off.",
          ("add milk to the shopping list", "what is on the shopping list?"), "", Proof.TESTED, route="lists",
          note="Needs the to-do lists of Home Assistant. Guests may not use them."),
    About("calendar", "Calendar", "Reads what is on the calendars you keep in Home Assistant: today, tomorrow or this week.",
          ("what's on today?", "do we have anything on this week?"), "", Proof.TESTED, route="calendar",
          note="Off until you list calendars under skills.calendar. It only reads. A person's calendar is read to that person."),
    About("alarms", "Alarms", "Wakes you at a set time, once or on the days you say.",
          ("wake me at half past six", "what alarms do I have?"), "", Proof.TESTED, route="alarms"),
    About("reminders", "Reminders", "Reminds you, or somebody else at home, of something at a set time.",
          ("remind me to call the dentist at ten",), "", Proof.TESTED, route="reminders"),
    About("announce", "Announcements", "Says your message out loud at home: to everybody, to one room, or to one person.",
          ("tell everybody dinner is ready", "tell the kitchen the parcel is here"), "", Proof.TESTED, route="announce",
          note="Guests and unrecognized voices reach only their own room. Not on private turns. Off when announce.mode is ha_only."),
    About("listening", "How it listens", "Changes, for one conversation, whether it needs its name first.",
          ("you don't need to wait for your name", "only answer when I say your name"), "", Proof.TESTED, ("set_listening_mode",)),
)

# Agreed next steps, listed so that a household can see what is missing.
PLANNED: tuple[About, ...] = (
    About("calendar_changes", "Adding to a calendar", "Adds an event, and asks before it does.",
          ("put the dentist on the calendar on Friday",), "", Proof.PLANNED),
    About("news", "News, radio and podcasts", "Plays or reads from the sources you choose.",
          ("play the morning news",), "", Proof.PLANNED),
    About("reading", "Your own ebooks", "Reads a book aloud from the page you were on.",
          ("read me my book",), "", Proof.PLANNED),
)


def abouts(*, planned: bool = False) -> tuple[About, ...]:
    """Every skill that is there, and with ``planned`` also those that are not yet."""
    return (*ABOUTS, *PLANNED) if planned else ABOUTS
