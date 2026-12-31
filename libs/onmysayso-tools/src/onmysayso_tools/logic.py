"""Pure logic for the PTT demo: privacy rule, wake strip, skill dispatch, timers (key-hold detection is in the app)."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from onmysayso_voice.wake import match_wake
from onmysayso_router.route import extract_params, timer_intent

# Anaphoric follow-ups that only make sense with the conversation ("make it ten minutes", "what was that recipe"):
# the fast path cannot resolve them, so they go to the agent, which sees the session window.
_FOLLOWUP = re.compile(r"^(no,? )?(make|change|set|turn) (it|that|them)\b|\binstead\b|\b(that|the) (recipe|one|"
                       r"timer|link|article|page|result)\b|^(and|what about|how about)\b|\b(it|that) again\b",
                       re.IGNORECASE)


def is_private(text: str) -> bool:
    """Household-default phrases only: "private" (or "keep this private", "off the record") anywhere keeps router,
    LLM, tools and TTS local. Turns use ``onmysayso_memory.memory.Privacy.resolve`` (device, user and custom phrases)."""
    from onmysayso_memory.memory import Privacy
    return Privacy().resolve(text) != "normal"


def is_followup(text: str) -> bool:
    return bool(_FOLLOWUP.search((text or "").strip()))


def strip_wake(text: str, wake: str = "librarian") -> str:
    """Push-to-talk needs no wake word, but a leading "Librarian, ..." is removed."""
    rest = match_wake(text, wake)
    return text.strip() if rest is None else rest


# ------------------------------------------------------------------------------------------- skills

@dataclass
class Action:
    """What the pipeline should do with a routed utterance."""
    kind: str  # "timer" | "light" | "weather" | "clarify" | "llm" | "say"
    params: dict[str, Any] = field(default_factory=dict)
    say: str = ""


# Words that name a light fixture.
_LIGHT_WORDS = re.compile(r"\b(lights?|lamps?|spots?|spotlights?|downlights?)\b")
_ROOMS = ("living room", "dining room", "kitchen", "bedroom", "basement", "porch", "garage", "bathroom",
          "office", "hallway", "den", "nursery", "attic", "laundry", "patio", "yard")


def _rooms_in(s: str) -> set[str]:
    return {r for r in _ROOMS if re.search(rf"\b{r}\b", s)}


def normalize_light(params: dict[str, Any], text: str) -> dict[str, Any]:
    """Fold free-form router naming into device="light" + room.

    Routers return names like "office light", "office lights", "the office lamp" or the entity ID. Any of those,
    in the router params or the utterance, becomes device "light" with the room taken from wherever it was said.
    Room "none" stays missing, so an unqualified "the lights" is never assumed to be the office.
    """
    p = {**extract_params("ha_device", text), **{k: v for k, v in params.items() if v not in (None, "")}}
    dev = str(p.get("device") or "").lower().replace("_", " ").replace(".", " ")
    room = str(p.get("room") or "").lower().strip()
    t = text.lower()
    if dev and _LIGHT_WORDS.search(dev) or (not dev and _LIGHT_WORDS.search(t)):
        p["device"] = "light"
    rooms = _rooms_in(t) | _rooms_in(dev) | _rooms_in(room)
    if len(rooms) == 1:
        p["room"] = rooms.pop()
    elif rooms:
        p["room"] = "multiple"  # "office and kitchen": refused, never half-done
    else:
        p.pop("room", None)
    return p


def plan_action(skill: str | None, ambiguous: bool, params: dict[str, Any], text: str) -> Action:
    """Map a router decision to a demo action. Anything not handled here goes to the LLM."""
    t = text.lower()
    if ambiguous:
        return Action("clarify", say="Sorry, did you mean a timer, a light, or something else?")
    if skill == "timer":
        # The words decide the intent; router params (hosted or local) only supply a duration for a "set".
        intent = timer_intent(text)
        if intent == "set" and params.get("action") in ("cancel", "query", "list") and "duration_s" not in params:
            intent = params["action"]
        if intent != "set":
            return Action("timer", {"action": intent})
        if "duration_s" not in params:
            return Action("clarify", say="How long should the timer be?")
        return Action("timer", {"action": "set", "duration_s": int(params["duration_s"])})
    if skill == "ha_device":
        p = normalize_light(params, text)
        if p.get("device") != "light" or p.get("room") != "office":
            return Action("say", say="I can only control the office light in this demo.")
        if p.get("action") not in ("on", "off"):
            return Action("clarify", say="Should I turn the office light on or off?")
        return Action("light", {"on": p["action"] == "on"})
    if skill == "fact_lookup" and (params.get("type") == "weather" or "weather" in t):
        return Action("weather", {"when": params.get("when", "today")})
    return Action("llm")


MAX_TIMER_S = 24 * 3600  # longest timer the tools and the shim will set


def weather_say(s: dict[str, Any]) -> str:
    """Spoken sentence for an HA ``weather.*`` state (the demo and the HA voice shim's weather skill)."""
    a = s.get("attributes") or {}
    unit = {"°F": "degrees Fahrenheit", "°C": "degrees Celsius"}.get(str(a.get("temperature_unit")), "degrees")
    cond = {"clear-night": "clear", "partlycloudy": "partly cloudy"}.get(str(s.get("state")), str(s.get("state")))
    temp = a.get("temperature")
    if isinstance(temp, (int, float)) and not isinstance(temp, bool) and math.isfinite(temp):
        return f"It's {cond.replace('-', ' ')} and {temp} {unit} outside."
    return f"It's {cond.replace('-', ' ')} outside."


def describe_duration(seconds: int) -> str:
    if seconds % 3600 == 0 and seconds >= 3600:
        n, unit = seconds // 3600, "hour"
    elif seconds % 60 == 0 and seconds >= 60:
        n, unit = seconds // 60, "minute"
    else:
        n, unit = seconds, "second"
    return f"{n} {unit}{'' if n == 1 else 's'}"


def describe_timers(remaining: list[tuple[str, int]]) -> str:
    """Spoken answer to "how long is left" / "what timers do I have"."""
    if not remaining:
        return "There are no timers running."

    def left(s: int) -> str:
        m, sec = divmod(s, 60)
        if m >= 60:
            h, m = divmod(m, 60)
            return f"{h} hour{'s' if h != 1 else ''}" + (f" {m} minute{'s' if m != 1 else ''}" if m else "")
        if m:
            return f"{m} minute{'s' if m != 1 else ''}" + (f" {sec} second{'s' if sec != 1 else ''}" if sec else "")
        return f"{sec} second{'s' if sec != 1 else ''}"
    if len(remaining) == 1:
        label, s = remaining[0]
        return f"{left(s)} left on the {label} timer."
    parts = ", ".join(f"{label} with {left(s)} left" for label, s in remaining)
    return f"You have {len(remaining)} timers: {parts}."


# ------------------------------------------------------------------------------------------- timers

def _norm_label(label: str) -> str:
    s = (label or "").lower().strip().removesuffix(" timer")
    p = extract_params("timer", f"set a timer for {s}")
    return describe_duration(int(p["duration_s"])) if "duration_s" in p else s

class TimerManager:
    """Real in-process timers. ``on_done(label)`` runs on a background thread when a timer fires."""

    def __init__(self, on_done: Callable[[str], None], scale: float = 1.0) -> None:
        self.on_done, self.scale = on_done, scale  # scale < 1 shortens timers (tests only)
        self._timers: dict[int, threading.Timer] = {}
        self._meta: dict[int, tuple[str, float, float]] = {}  # label, deadline, scale
        self._next = 1
        self._lock = threading.Lock()
        self.fired: list[str] = []

    def set(self, seconds: int, label: str = "") -> int:
        with self._lock:
            tid = self._next
            self._next += 1
            label = label or describe_duration(seconds)
            t = threading.Timer(seconds * self.scale, self._fire, args=(tid, label))
            t.daemon = True
            self._timers[tid] = t
            self._meta[tid] = (label, time.monotonic() + seconds * self.scale, self.scale)
            t.start()
        return tid

    def _fire(self, tid: int, label: str) -> None:
        with self._lock:
            self._timers.pop(tid, None)
            self._meta.pop(tid, None)
            self.fired.append(label)
        self.on_done(label)

    def cancel_all(self) -> int:
        with self._lock:
            n = len(self._timers)
            for t in self._timers.values():
                t.cancel()
            self._timers.clear()
            self._meta.clear()
        return n

    def cancel_label(self, label: str) -> int:
        """Cancel the timers whose label matches (case-insensitive; "10 minutes" also matches "ten minutes")."""
        want = _norm_label(label)
        with self._lock:
            ids = [i for i, (lab, _, _) in self._meta.items() if _norm_label(lab) == want]
            for i in ids:
                self._timers.pop(i).cancel()
                self._meta.pop(i)
        return len(ids)

    def remaining(self) -> list[tuple[str, int]]:
        """(label, whole seconds left in real-timer terms), soonest first."""
        now = time.monotonic()
        with self._lock:
            out = [(label, max(0, round((end - now) / scale))) for label, end, scale in self._meta.values()]
        return sorted(out, key=lambda x: x[1])

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._timers)

    def wait(self, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while self.pending and time.monotonic() < end:
            time.sleep(0.05)
        return not self.pending
