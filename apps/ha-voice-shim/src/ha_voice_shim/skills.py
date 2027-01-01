"""Skills the shim runs itself when the router is confident, and the read-only tools it runs for the LLM.

A skill hit never reaches the LLM: it runs here and the reply is spoken as-is. The skills are the ones the router
can name (``onmysayso_router.route.SKILLS``) that onmysayso-tools already implements: timers, weather, the clock and
home-device switching. Anything the shim cannot do safely is DECLINED (``handled=False``) and goes to the LLM
exactly as before, so a router mistake can cost a spoken refusal but never an unvetted action.

Device writes keep the shim's write allowlist (``allowlist.vet_call``): lights only on this path, a target (a room)
is required, and HA does the switching through its REST API. Media players and the Apple TV script have no router
skill, so they stay on the LLM path where the same allowlist filters HA's own tool calls.
"""

from __future__ import annotations

import copy
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from onmysayso_memory.memory import make_memory
from onmysayso_tools.ha import WEATHER_ENTITY, AllowlistError, HaClient, HaError
from onmysayso_tools.logic import (
    MAX_TIMER_S,
    TimerManager,
    describe_duration,
    describe_timers,
    normalize_light,
    plan_action,
    weather_say,
)
from onmysayso_tools.tools import ToolContext, dispatch

from ha_voice_shim.allowlist import vet_call
from ha_voice_shim.timers import TimerScheduler

log = logging.getLogger("ha_voice_shim")

# The skills this shim runs itself, by router skill name, with the phrase the system prompt uses for each. Skills.run
# dispatches from this table, so the prompt's "what I can do" list cannot drift from what actually runs.
SKILL_PHRASES: dict[str, str] = {
    "timer": "set, check and cancel timers",
    "fact_lookup": "tell the time and date and read the weather outside",
    "ha_device": "switch the lights in a named room on or off",
}
HA_DOWN = "Sorry, I couldn't reach Home Assistant."
# Only a plain "what time is it" or "what is the date": "what time does the game start" or "what is the date of the
# eclipse" are not the clock's questions (they go to the LLM).
_TIME = re.compile(r"^(?:hey |please |can you tell me |tell me |could you tell me )?"
                   r"(?:what(?:'s| is)? (?:the )?(?:current )?(?:time|date|day)(?: it is| is it)?(?: now| right now| today)?|"
                   r"what time is it(?: now| right now)?|what day is it(?: today)?|the (?:current )?time|today'?s date)\W*$",
                   re.IGNORECASE)
_CLOCK_WORDS = re.compile(r"\b(time|date|day)\b", re.IGNORECASE)
# A day other than now: the weather skill speaks current conditions only, so these go to the LLM.
_OTHER_DAY = re.compile(r"\b(tomorrow|tonight|yesterday|weekend|next|later|this (?:afternoon|evening|morning)|"
                        r"forecast|will (?:it|the|there)|monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|rain(?:ing)? "
                        r"(?:at|by|on)|will it|going to)\b", re.IGNORECASE)
# "weather in Paris": the skill knows only the home's own conditions.
_PLACE = re.compile(r"\b(?:in|for|near|at)\s+(?!here\b|town\b|the\b|today\b|now\b|my\b|our\b|this\b|outside\b|right\b)\w+",
                    re.IGNORECASE)
# A question about state ("which lights are on in the kitchen") is not a command, whatever bare "on" it contains.
_QUESTION = re.compile(r"^\s*(?:hey |please |ok |okay )?(?:which|what|what's|whats|is|are|how many|how|do|does|did|why|when|where|who|"
                       r"(?:can|could|would|will) you (?:please )?(?:tell|check|see|show|let) me|tell me (?:if|whether|which|what|how)|"
                       r"let me know|check (?:if|whether)|do you know|i wonder|i'm wondering)\b", re.IGNORECASE)
# Words that make "turn off ... lights" mean something other than "switch that room's lights": negation, exceptions,
# everything. The skill never guesses these; the LLM, which reads the whole sentence, handles them.
_NEGATED = re.compile(r"\b(?:except|but|not|don't|do not|doesn't|never|besides|other than|instead|unless|without|"
                      r"all|every|everything|everywhere|whole house|each)\b|n't\b", re.IGNORECASE)
# A qualified room ("guest bedroom") or a deferred command ("in ten minutes") is not "the bedroom, now".
_QUALIFIER = re.compile(r"\b(guest|main|master|second|spare|kids?|kid's|upstairs|downstairs|front|back|little|baby|"
                        r"big|small|other|new|old)\s+(?:living room|dining room|kitchen|bedroom|basement|porch|garage|"
                        r"bathroom|office|hallway|den|nursery|attic|laundry|patio|yard)\b", re.IGNORECASE)
_DEFERRED = re.compile(r"\b(?:in|after|for)\s+(?:\w+\s+){1,3}?(?:sec|secs|seconds?|min|mins|minutes?|hr|hrs|hours?)\b|"
                       r"\bin\s+half an hour\b|\b(?:later|tomorrow|tonight|then|when|until|before|after)\b|"
                       r"\bat\s+(?:\d|noon|midnight|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
                       re.IGNORECASE)
# single spaces and a bounded label keep this linear: the caller collapses whitespace first
_CANCEL_NAMED = re.compile(r"\b(?:cancel|stop|clear|delete|end) (?:the |my |that |this )?(?!all\b|every\b|timers?\b|it\b|the\b|my\b|that\b|this\b|a\b)"
                           r"(?P<label>[\w' -]{1,200}?) timer\b", re.IGNORECASE)
# Words that say the question is about the house, not the weather outside: HA's own sensors answer those (LLM path).
_INDOORS = re.compile(r"\b(inside|in here|indoors|in the house|thermostat|upstairs|downstairs)\b", re.IGNORECASE)


@dataclass
class SkillResult:
    handled: bool       # False: nothing ran, the turn goes to the LLM
    skill: str          # the skill attempted (timer, weather, time, ha_device)
    reply: str = ""
    ok: bool = True
    note: str = ""      # why it was declined, or the error type when ok is False


def declined(skill: str, why: str) -> SkillResult:
    return SkillResult(False, skill, note=why)


class Skills:
    def __init__(self, ha: HaClient, timers: TimerManager | TimerScheduler | None = None) -> None:
        self.ha = ha
        self.timers = timers or TimerManager(lambda label: log.warning("timer done (no way to ring it yet): %s", label))
        self.handlers: dict[str, Callable[..., SkillResult]] = {
            "timer": self._timer, "fact_lookup": self._fact, "ha_device": self._device}

    def run(self, skill: str, params: dict[str, Any], text: str, *, no_store: bool = False,
            private: bool = False) -> SkillResult:
        """Run the router's skill for this utterance. Never raises. ``no_store``: an off-the-record turn; ``private``:
        a private or off-the-record turn (a timer then lives in memory only)."""
        try:
            if skill == "timer":
                return self._timer(params, text, no_store=no_store, ephemeral=private or no_store)
            if skill in self.handlers:
                return self.handlers[skill](params, text)
        except HaError as e:
            log.warning("skill %s: HA unreachable: %s", skill, str(e)[:120])
            return SkillResult(True, skill, HA_DOWN, ok=False, note="HaError")
        except Exception as e:  # noqa: BLE001 - spoken as an apology, error logged
            log.warning("skill %s failed: %s: %s", skill, type(e).__name__, str(e)[:120])
            return SkillResult(True, skill, "Sorry, that didn't work.", ok=False, note=type(e).__name__)
        return declined(skill, "no shim skill")

    # ------------------------------------------------------------------ timers
    def _timer(self, params: dict[str, Any], text: str, *, no_store: bool = False,
               ephemeral: bool = False) -> SkillResult:
        a = plan_action("timer", False, params, text)
        if a.kind == "clarify":
            say = a.say + (" Say it in one go, like set a timer for five minutes." if "long" in a.say else "")
            return SkillResult(True, "timer", say)
        action = a.params["action"]
        if action == "cancel":
            if m := _CANCEL_NAMED.search(" ".join(text.split())):  # "cancel the pasta timer": only that one, never all of them
                n = self.timers.cancel_label(m["label"])
                return SkillResult(True, "timer", f"Cancelled {n} timer{'s' if n != 1 else ''}." if n
                                   else "No matching timers were running.")
            n = self.timers.cancel_all()
            return SkillResult(True, "timer", f"Cancelled {n} timer{'s' if n != 1 else ''}." if n
                               else "There are no timers running.")
        if action in ("query", "list"):
            return SkillResult(True, "timer", describe_timers(self.timers.remaining()))
        s = a.params["duration_s"]
        if not 0 < s <= MAX_TIMER_S:
            return SkillResult(True, "timer", "I can set timers from one second up to a day.")
        if isinstance(self.timers, TimerScheduler):
            self.timers.set(s, no_store=no_store, ephemeral=ephemeral)
            return SkillResult(True, "timer", f"Timer set for {describe_duration(s)}. {self.timers.announce_note()}")
        self.timers.set(s)
        return SkillResult(True, "timer", f"Timer set for {describe_duration(s)}. It won't announce itself, so ask me "
                           "how much time is left.")

    # ------------------------------------------------------------------ weather and the clock
    def _fact(self, params: dict[str, Any], text: str) -> SkillResult:
        if _TIME.match(text.strip()):
            return SkillResult(True, "time", self.clock())
        if _CLOCK_WORDS.search(text) and "weather" not in text.lower():
            return declined("fact_lookup", "a time or date question about something else")
        a = plan_action("fact_lookup", False, params, text)
        if a.kind != "weather":
            return declined("fact_lookup", "not weather or time")
        if normalize_light({}, text).get("room") or _INDOORS.search(text):
            return declined("weather", "about the house, not outside")
        if _OTHER_DAY.search(text) or _PLACE.search(text):
            return declined("weather", "asks about a day other than now")
        return SkillResult(True, "weather", weather_say(self.ha.state(WEATHER_ENTITY)))

    @staticmethod
    def clock() -> str:
        return time.strftime("It's %-I:%M %p on %A, %B %-d.")

    # ------------------------------------------------------------------ devices
    def _device(self, params: dict[str, Any], text: str) -> SkillResult:
        if _QUESTION.match(text):
            return declined("ha_device", "a question about state, not a command")
        if _NEGATED.search(text):
            return declined("ha_device", "negation, an exception or an all-lights command")
        p = normalize_light(params, text)
        if p.get("device") != "light":
            return declined("ha_device", f"device {p.get('device') or 'unnamed'} is not a light")
        if p.get("action") not in ("on", "off"):
            return declined("ha_device", "action is not on or off")
        room = p.get("room")
        if not room or room == "multiple":
            return declined("ha_device", "no single room named")
        if normalize_light({}, text).get("room") != room:
            return declined("ha_device", "the room was named by the router, not in the utterance")
        if _QUALIFIER.search(text) or _DEFERRED.search(text):
            return declined("ha_device", "a qualified room or a deferred command")
        on = p["action"] == "on"
        # The same vetting as a call the LLM asks HA to make: lights only, and a target is required.
        if vet_call("intent__HassTurnOn" if on else "intent__HassTurnOff", {"area": room, "domain": ["light"]}) is None:
            return declined("ha_device", "refused by the write allowlist")
        ids = self.ha.area_lights(room)
        if not ids:
            return declined("ha_device", f"no lights found in area {room}")
        # The client's write allowlist is narrowed to the lights of the one resolved room. That narrows nothing beyond
        # the area lookup itself (the IDs come from the same HA answer), so the real guards are: light domain only,
        # turn_on/turn_off only (check_allowed), and one named room (above). It does NOT consult Assist exposure:
        # every light in the area is switched, exposed or not (all lights are exposed today; see the PR).
        scoped = copy.copy(self.ha)
        scoped.allowlist = frozenset(ids)
        done = 0
        dry_run = False
        try:
            for eid in ids:
                call = scoped.light(eid, on)
                dry_run = bool(call["dry_run"])
                done += 1
        except HaError as e:
            if not done:
                raise
            log.warning("device skill: %s of %s lights switched: %s", done, len(ids), str(e)[:100])
            return SkillResult(True, "ha_device", f"I switched {done} of the {len(ids)} {room} lights, then couldn't "
                               "reach Home Assistant for the rest.", ok=False, note="HaError partial")
        except AllowlistError as e:
            return SkillResult(True, "ha_device", "I'm not allowed to control that.", ok=False, note=str(e)[:80])
        dry = " This was a dry run, nothing was sent." if dry_run else ""
        return SkillResult(True, "ha_device", f"Okay, the {room} lights are {'on' if on else 'off'}.{dry}")


# ---------------------------------------------------------------------------------------- tools for the LLM path

SHIM_TOOLS: tuple[str, ...] = ("get_time", "weather", "memory_search", "remember")  # forget: follow-up, see README
# A voice room has no per-person identity, so it gets an allowlist, not a denylist: stateless reads only. Memory (which
# is per person) and the shared timers are never reachable from a room, whatever the router or the LLM names.
ROOM_SHIM_TOOLS: tuple[str, ...] = ("get_time", "weather")
ROOM_SKILLS: frozenset[str] = frozenset({"fact_lookup"})  # the clock and the weather outside
# Offered to the LLM on a NORMAL turn only: a private or off-the-record turn keeps exactly SHIM_TOOLS (the timer tools
# take a label and persist it, which an off-the-record turn must not do).
TIMER_TOOLS: tuple[str, ...] = ("set_timer", "query_timer", "list_timers", "cancel_timer")


class _ToolHost:
    """What onmysayso_tools.tools expects of ``ctx.assistant``: timers, the HA client and an honest weather."""

    def __init__(self, ha: HaClient, timers: TimerManager | TimerScheduler) -> None:
        self.timers, self.c = timers, SimpleNamespace(ha=ha, child=False)

    def _weather(self) -> str:
        try:
            return weather_say(self.c.ha.state(WEATHER_ENTITY))
        except Exception as e:  # noqa: BLE001 - reported to the model
            return f"error: could not read the weather: {type(e).__name__}"


class ShimTools:
    """The tools the shim runs itself when the LLM calls them, then feeds the result back for the spoken answer:
    read-only ones, ``remember`` (household memory store only) and, on a normal turn, the timer tools. Tool bodies are
    onmysayso_tools'."""

    def __init__(self, ha: HaClient, timers: TimerManager | TimerScheduler, memory: Any | None, user: str = "robin") -> None:
        from onmysayso_tools.tools import BY_NAME
        self.host, self.memory, self.user = _ToolHost(ha, timers), memory, user
        # one stand-in for the life of the shim: each MemoryPolicy starts a writer thread
        self._no_memory = None if memory is not None else make_memory("none")
        base = tuple(n for n in SHIM_TOOLS if memory is not None or n not in ("memory_search", "remember"))
        self.base_names = base
        self.names = base + TIMER_TOOLS  # every tool the shim runs (its calls are stripped from replies to HA)
        self._tools = {n: BY_NAME[n] for n in self.names}
        self.schemas = [self._tools[n].schema() for n in base]  # what a private or off-the-record turn is offered

    def offered(self, mode: str = "normal") -> list[str]:
        """Names offered to the LLM for a turn in this privacy mode."""
        return list(self.names if mode == "normal" else self.base_names)

    def schemas_for(self, mode: str = "normal") -> list[dict[str, Any]]:
        return [self._tools[n].schema() for n in self.offered(mode)]

    def capabilities(self, mode: str = "normal", ha_tools: list[str] | None = None,
                     allowed: tuple[str, ...] | None = None) -> str:
        """The "what I can do" section of the system prompt, generated from the skill table, the tool registry
        (names and descriptions) and the HA tools actually on offer, so it lists exactly what exists."""
        offered = [n for n in self.offered(mode) if allowed is None or n in allowed]
        skills = [v for k, v in SKILL_PHRASES.items() if mode == "normal" or k != "timer"]  # the LLM has no timers then
        if allowed is not None and not any(n in allowed for n in TIMER_TOOLS):
            skills = [v for k, v in SKILL_PHRASES.items() if k != "timer"]
        lines = ["What you can do (answer questions about your abilities from this list, and never claim more):",
                 "Quick skills I run directly: " + "; ".join(skills) + ".",
                 "Tools you can call: " + " ".join(f"{n} ({self._tools[n].description.rstrip('.')})." for n in offered)]
        if ha_tools:
            lines.append("Home tools you can call: " + ", ".join(sorted(t.split("__", 1)[-1] for t in ha_tools)) + ".")
        if mode == "normal" and isinstance(self.host.timers, TimerScheduler):
            t = self.host.timers
            how = t.config.channels()
            lines.append(f"A finished timer is announced by {how}." if t.deliverable else
                         "Announcements are configured but Home Assistant is in dry-run or has no token, so nothing is sent; "
                         "say so if asked." if how else
                         "Nothing is set up to announce a finished timer; say so if asked.")
        return " ".join(lines)

    def run(self, name: str, args: dict[str, Any], *, private: bool = False,
            no_store: bool = False, turn_id: str = "", access: Any | None = None, factor: Any | None = None,
            device: str = "") -> str:
        """``access`` (identity on): the turn's tier. A tool its capabilities do not cover is refused here even if the
        model names it, and reading private memory needs the second factor whatever the tier."""
        user, child = self.user, False
        if access is not None:
            from onmysayso_voice.speakerid.access import ALL as ALL_CAPS
            from onmysayso_voice.speakerid.gate import Action, authorize

            from ha_voice_shim.identity import TOOL_CAP, acts_as_device_owner
            if name in self.names and not access.allows(TOOL_CAP.get(name, ALL_CAPS)):
                return "refused: not available to this speaker"
            if not acts_as_device_owner(access):  # nobody below a device adult acts as the device owner
                user, child = access.person or "household", access.profile in ("child", "unknown")
            if access.profile != "adult":
                if name == "memory_search":
                    private = False  # a local viewer would read person-private memory: they read household-visible only
            elif name == "memory_search" and private and not authorize(
                    access, Action.READ_PRIVATE_MEMORY, factor, device=device).allowed:
                return "refused: reading private memory needs a second confirmation"
        if name not in self.names:
            return f"error: unknown tool {name!r}"
        if name in TIMER_TOOLS and (private or no_store):
            return "refused: timers are not available on a private or off-the-record turn"
        sid = self.memory.session_id() if self.memory is not None else ""
        mem: Any = self.memory if self.memory is not None else self._no_memory
        ctx = ToolContext(self.host, mem, user, sid, private=private, no_store=no_store, child=child,
                          turn_id=turn_id)
        out = dispatch(name, args if isinstance(args, dict) else {}, ctx)
        if name == "set_timer" and out.startswith("Timer set") and isinstance(self.host.timers, TimerScheduler):
            out = f"{out} {self.host.timers.announce_note()}"
        return out
