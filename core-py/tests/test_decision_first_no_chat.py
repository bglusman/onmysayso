"""Table-driven gateway tests verifying decision-model-first routing keeps chat LLM calls at zero.

Covers every ability in ``skill_index`` with ``decision_model=True`` using at least five distinct
everyday phrasings each, through the real gateway (``create_app`` + ``_WSSession``), for an adult
with a stored person-visible fact on a household whose hosted chat model is preferred.

Phasings that the deterministic argument reader still rejects are kept as explicit, named
``pytest.mark.xfail(..., strict=True)`` entries in ``PHRASE_TABLE`` — never silently dropped.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from evals.lights.fake_home import FakeHome
from onmysayso_memory.memory import Event
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes
from onmysayso_tools.ha import Device, HaError
from onmysayso_tools.home import HomeTool
from onmysayso_tools.outcome import Changed, Unsure
from onmysayso_tools.skill_index import index_entries
from onmysayso_tools.skill_spec import SkillLlm
from onmysayso_tools.tools import BY_NAME
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from test_gateway_ws import _sha, _text_of, _WSSession
from test_media_room_572 import _FakeHA as _FakeMediaHA

PERSON_FACT = "my spare bike lock code is bluebird"


@dataclass(frozen=True)
class PhraseCase:
    ability: str
    route_skill: str
    phrase: str
    xfail_reason: str = ""
    pick: str = ""  # the second decision: an option key, or the trimmed text the model should choose
    expect: str = ""  # part of the reply that shows the thing was really done
    before: str = ""  # an earlier turn of the same call
    listening: str = ""  # what the voice call says it is doing now
    read_first: bool = False  # skills.web_lookup.read_first_result, off by default


# Every ability with decision_model=True in skill_index must have at least 5 distinct everyday phrasings here.
# The brain attaches no books_host, so the books skill cannot run in the product: these go to the chat model.
BOOKS_NOT_CONNECTED = "books_skill_not_connected_to_the_core"

PHRASE_TABLE: tuple[PhraseCase, ...] = (
    # conversions and sums (calculator)
    PhraseCase("calculator", "calculator", "how many tablespoons in a cup"),
    PhraseCase("calculator", "calculator", "what is 18 percent of 64"),
    PhraseCase("calculator", "calculator", "what is 5 plus 7"),
    PhraseCase("calculator", "calculator", "convert 10 miles to kilometers"),
    PhraseCase("calculator", "calculator", "350 fahrenheit in celsius"),
    PhraseCase("calculator", "calculator", "what is twenty five times four"),
    PhraseCase("calculator", "calculator", "how many grams in a cup"),
    # weather (weather_query)
    PhraseCase("weather", "weather_query", "what's the weather like tomorrow"),
    PhraseCase("weather", "weather_query", "do I need an umbrella today"),
    PhraseCase("weather", "weather_query", "will it freeze tonight"),
    PhraseCase("weather", "weather_query", "how's the weather looking this weekend"),
    PhraseCase("weather", "weather_query", "is it going to rain later"),
    PhraseCase("weather", "weather_query", "any rain tomorrow"),
    PhraseCase("weather", "weather_query", "should I wear a jacket tomorrow morning"),
    PhraseCase("weather", "weather_query", "what's the temperature outside"),
    # timers (timer_set, timer_query, timer_list, timer_cancel)
    PhraseCase("timers", "timer_set", "set a timer for 5 minutes"),
    PhraseCase("timers", "timer_set", "give me five minutes on the clock"),
    PhraseCase("timers", "timer_set", "put ten minutes on the timer for tea"),
    PhraseCase("timers", "timer_set", "count down ten minutes"),
    PhraseCase("timers", "timer_set", "start a five minute countdown"),
    # Not read whole by code: the decision model places the candidates code found.
    PhraseCase("timers", "timer_set", "for the pasta I want a timer going for half an hour and 5 minutes"),
    PhraseCase("weather", "weather_query", "tell me about Friday's rain"),
    PhraseCase("timers", "timer_query", "how long is left on the pasta timer"),
    PhraseCase("timers", "timer_query", "how much time is left"),
    PhraseCase("timers", "timer_list", "what timers are running"),
    PhraseCase("timers", "timer_cancel", "cancel all timers"),
    PhraseCase("timers", "timer_set", "time five minutes"),
    # lights (lights)
    PhraseCase("lights", "lights", "turn on the kitchen light"),
    PhraseCase("lights", "lights", "dim the office lamp to 30 percent"),
    PhraseCase("lights", "lights", "make the den spots warmer"),
    PhraseCase("lights", "lights", "kill the desk lamp"),
    PhraseCase("lights", "lights", "brighten the office lamp a bit"),
    PhraseCase("lights", "lights", "lights off in the kitchen"),
    PhraseCase("lights", "lights", "can you put the kitchen light at half"),
    # announce (announce)
    PhraseCase("announce", "announce", "tell everybody dinner is ready"),
    PhraseCase("announce", "announce", "announce that we leave in ten minutes"),
    PhraseCase("announce", "announce", "tell the kitchen the parcel is here"),
    PhraseCase("announce", "announce", "let everyone know lunch is ready"),
    PhraseCase("announce", "announce", "tell the kids it's bedtime"),
    PhraseCase("announce", "announce", "broadcast that tea is ready"),
    PhraseCase("announce", "announce", "tell Kael to come down"),
    # shopping and to-do lists
    PhraseCase("lists", "lists", "add milk to the shopping list"),
    PhraseCase("lists", "lists", "what's on the shopping list"),
    PhraseCase("lists", "lists", "tick off eggs on the shopping list"),
    PhraseCase("lists", "lists", "take bread off the shopping list"),
    PhraseCase("lists", "lists", "read the shopping list"),
    # calendar, read only (calendar_query)
    PhraseCase("calendar", "calendar", "what's on today"),
    PhraseCase("calendar", "calendar", "what's on the calendar tomorrow"),
    PhraseCase("calendar", "calendar", "do we have anything on this week"),
    PhraseCase("calendar", "calendar", "what do I have on tomorrow"),
    PhraseCase("calendar", "calendar", "any appointments today"),
    # books (books)
    PhraseCase("books", "books", "read me my book", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "continue reading my book", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "how much is left in this chapter", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "go back a bit", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "where am I in my book", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "pause my book", xfail_reason=BOOKS_NOT_CONNECTED),
    PhraseCase("books", "books", "put my book back on", xfail_reason=BOOKS_NOT_CONNECTED),
    # alarms (alarms)
    PhraseCase("alarms", "alarms", "wake me at 6:30"),
    PhraseCase("alarms", "alarms", "set an alarm for seven tomorrow"),
    PhraseCase("alarms", "alarms", "set a weekday alarm for 7 am"),
    PhraseCase("alarms", "alarms", "what alarms do I have"),
    PhraseCase("alarms", "alarms", "cancel the 6:30 alarm"),
    PhraseCase("alarms", "alarms", "push my 7 am alarm to 7:30"),
    PhraseCase("alarms", "alarms", "get me up at eight tomorrow morning"),
    PhraseCase("alarms", "alarms", "every weekday at 7 am"),
    PhraseCase("alarms", "alarms", "ring at 6 am tomorrow"),
    PhraseCase("alarms", "alarms", "buzz me at 7 am", xfail_reason="alarm_verb_buzz_not_in_wake_re"),
    # reminders (reminders)
    PhraseCase("reminders", "reminders", "remind me to call the clinic on Friday at 9 am"),
    PhraseCase("reminders", "reminders", "remind me tomorrow to call the dentist"),
    PhraseCase("reminders", "reminders", "remind me in twenty minutes to check the oven"),
    PhraseCase("reminders", "reminders", "what reminders do I have"),
    PhraseCase("reminders", "reminders", "cancel my dentist reminder"),
    PhraseCase("reminders", "reminders", "remind Kael at 5 pm to practice piano"),
    PhraseCase("reminders", "reminders", "set a reminder for 3 pm to take my pills"),
    PhraseCase("reminders", "reminders", "give me a nudge at 4 pm to leave", xfail_reason="reminder_synonym_nudge"),
    PhraseCase(
        "reminders",
        "reminders",
        "don't let me forget to take out the trash at 8 pm",
        xfail_reason="reminder_leading_dont_negated",
    ),
    # music and audiobooks (media); more phrasings are in test_media_route_ws.py
    PhraseCase("media", "music", "play Blue Horizon by Drift"),
    PhraseCase("media", "music", "pause the music"),
    PhraseCase("media", "music", "stop the radio"),
    PhraseCase("media", "music", "skip this song"),
    PhraseCase("media", "music", "turn it up"),
)


def _say(ability: str, skill: str, phrase: str, expect: str, pick: str = "", **more: Any) -> PhraseCase:
    return PhraseCase(ability, skill, phrase, pick=pick, expect=expect, **more)


def _read(ability: str, skill: str, phrase: str, expect: str, pick: str = "") -> PhraseCase:
    return _say(ability, skill, phrase, expect, pick, read_first=True)


_FIND_PANCAKES = "find a recipe for pancakes"

PHRASE_TABLE += (
    # the clock
    _say("time", "clock", "what time is it", "It is "),
    _say("time", "clock", "what's the time", "It is "),
    _say("time", "clock", "what day is it today", "It is "),
    _say("time", "clock", "tell me today's date", "It is "),
    _say("time", "clock", "could you tell me the time please", "It is "),
    _say("time", "clock", "hey say so, have you got the time", "It is "),
    # memory: the pick is the trimmed text
    _say("memory", "remember_note", "remember that the gate code is on the fridge", "Remembered", "the gate code is on the fridge"),
    _say("memory", "remember_note", "make a note that the bins go out on Tuesday", "Remembered", "the bins go out on Tuesday"),
    _say("memory", "remember_note", "keep in mind that the car needs new tyres", "Remembered", "the car needs new tyres"),
    _say("memory", "remember_note", "hey say so, jot down that the plumber comes on Friday please", "Remembered",
         "the plumber comes on Friday"),
    _say("memory", "remember_note", "the paint is in the shed, remember that", "Remembered", "the paint is in the shed"),
    _say("memory", "recall_note", "what did I ask you to remember about the spare key", "in the drawer", "the spare key"),
    _say("memory", "recall_note", "find my note about the ladder", "behind the shed", "the ladder"),
    # forget
    _say("forget", "forget_note", "forget what I told you about the dentist", "Shall I forget", "the dentist"),
    _say("forget", "forget_note", "delete my note about the spare key", "Shall I forget", "the spare key"),
    _say("forget", "forget_note", "could you erase the note about the ladder", "Shall I forget", "the ladder"),
    _say("forget", "forget_note", "get rid of my note about the dentist please", "Shall I forget", "the dentist"),
    _say("forget", "forget_note", "scrap what I said about the spare key", "Shall I forget", "the spare key"),
    # web search
    _read("web_search", "web_lookup", "search the web for sourdough starter ratios", "From the web", "sourdough starter ratios"),
    _read("web_search", "web_lookup", "google the opening hours of the science museum", "From the web",
         "the opening hours of the science museum"),
    _read("web_search", "web_lookup", "look up how tall a giraffe is", "From the web", "how tall a giraffe is"),
    _read("web_search", "web_lookup", "search online for bus times to the city", "From the web", "bus times to the city"),
    _read("web_search", "web_lookup", "can you find out who painted the night watch online", "From the web",
         "who painted the night watch"),
    # other home devices
    _say("other_devices", "home_devices", "turn off the den fan", "den fan off"),
    _say("other_devices", "home_devices", "the den fan can go off now", "den fan off", "off_1"),
    _say("other_devices", "home_devices", "can you get the den fan going", "den fan on", "on_1"),
    _say("other_devices", "home_devices", "what is the office temperature", "21", "state_1"),
    _say("other_devices", "home_devices", "how warm does the office temperature say it is", "21", "state_1"),
    # recipes
    _say("recipe", "recipe_steps", _FIND_PANCAKES, "flour"),
    _say("recipe", "recipe_steps", "how do I make pancakes", "flour", "search"),
    _say("recipe", "recipe_steps", "teach me to cook pancakes", "flour", "search"),
    _say("recipe", "recipe_steps", "what comes next in the recipe", "Whisk", "next", before=_FIND_PANCAKES),
    _say("recipe", "recipe_steps", "read me the first cooking instruction", "Whisk", "first", before=_FIND_PANCAKES),
    # learning mode
    _say("socratic", "socratic", "start learning mode", "is on"),
    _say("socratic", "socratic", "help me learn by asking me questions", "is on", "start"),
    _say("socratic", "socratic", "I would rather think it through, go into your teaching mode", "is on", "start"),
    _say("socratic", "socratic", "enough of the learning mode", "is off", "stop"),
    _say("socratic", "socratic", "no more lesson for now", "is off", "stop"),
    # how I listen
    _say("listening_mode", "listening_choice", "disable the wake word", "always", listening="wake_word"),
    _say("listening_mode", "listening_choice", "answer everything I say", "always", "always", listening="wake_word"),
    _say("listening_mode", "listening_choice", "only answer when I say your name", "wake word", "wake_word",
         listening="always"),
    _say("listening_mode", "listening_choice", "please respond to everything you hear from now on", "always", "always",
         listening="wake_word"),
    _say("listening_mode", "listening_choice", "go quiet unless you hear the wake word", "wake word", "wake_word",
         listening="always"),
    # game start
    _say("questions_game", "question_game", "start the game of questions", "?"),
    _say("questions_game", "question_game", "let's play the game of questions", "?"),
    _say("questions_game", "question_game", "fancy a round of only asking questions", "?", "start_unknown"),
    _say("questions_game", "question_game", "how about a round where we may only ask questions", "?", "start_unknown"),
    _say("questions_game", "question_game", "I want to play the question game against you", "?", "start_solo"),
)

_MIN_PHRASINGS_PER_ABILITY = 5


class _CountingLLM:
    """In-memory chat LLM stand-in counting every call and recording messages."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.base = f"http://stub-{name}.invalid"
        self.model = f"stub-{name}"
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        must_call_within: float | None = None,
    ) -> Any:
        del cancel, must_call_within
        tool_names = [
            t["function"]["name"]
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        self.requests.append({"messages": list(messages), "tools": tool_names})
        yield ("text", f"{self.name} fallback")


class _RoutingFakeDecisionClient:
    """Utterance-aware stand-in for ``OpenCodeGo`` implementing ``choose`` and ``choose_many``.

    Never returns the same answer regardless of input: ``choose`` scores only the matching
    target skill if offered (otherwise ``none``), and ``choose_many`` inspects the utterance
    and the requested questions.
    """

    def __init__(self, target_skill: str, *, expected_phrase: str, pick: str = "") -> None:
        self.pick = pick
        self.target_skill = target_skill
        self.expected_phrase = expected_phrase
        self.choose_calls: list[tuple[str, dict[str, str]]] = []
        self.choose_many_calls: list[tuple[str, dict[str, tuple[str, dict[str, str]]]]] = []

    def _utterance(self, state: str) -> str:
        try:
            data = json.loads(state)
            return str(data.get("utterance") or "")
        except ValueError:
            return state

    def choose(
        self, _model: str, state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        utt = self._utterance(state)
        self.choose_calls.append((utt, dict(options)))
        pick = "none"
        if utt.strip().lower() == self.expected_phrase.strip().lower():
            if self.target_skill in options:
                pick = self.target_skill
            elif self.pick in options:
                pick = self.pick
            elif self.pick:  # only exactly what code offered: the fake writes no text
                pick = next((k for k, v in options.items() if v.endswith(f'"{self.pick}"')), "none")
        scores = {k: (0.96 if k == pick else 0.005) for k in options}
        return scores, None, 1.0

    def choose_many(
        self, _model: str, state: str, prompts: Mapping[str, tuple[str, Mapping[str, str]]]
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        utt = self._utterance(state)
        low = utt.lower()
        self.choose_many_calls.append((utt, {k: (instr, dict(opts)) for k, (instr, opts) in prompts.items()}))
        out: dict[str, dict[str, float]] = {}
        for key, (instr, opts) in prompts.items():
            picked = self._pick_field(key, instr, low, opts)
            out[key] = {k: (0.96 if k == picked else 0.005) for k in opts}
        return out, None, 1.0

    def _pick_field(self, key: str, instr: str, low: str, opts: Mapping[str, str]) -> str:
        if key == "action" and "alarm" in instr.lower():
            if any(w in low for w in ("what ", "list ", "show ")):
                return "list" if "list" in opts else "none"
            if any(w in low for w in ("cancel", "delete", "remove")):
                return "cancel" if "cancel" in opts else "none"
            if re.search(r"\b(?:every|weekday|wake|alarm|at\s+\d|ring|buzz)\b", low):
                return "set" if "set" in opts else "none"
            return "none"
        if key == "action" and "reminder" in instr.lower():
            if any(w in low for w in ("what ", "list ", "show ")):
                return "list" if "list" in opts else "none"
            if any(w in low for w in ("cancel", "delete", "remove")):
                return "cancel" if "cancel" in opts else "none"
            if any(w in low for w in ("remind", "nudge", "forget")):
                return "set" if "set" in opts else "none"
            return "none"
        if key in ("seconds", "label", "place", "question") and all(re.fullmatch(r"c\d+", k) for k in opts if k != "none"):
            return next(iter(opts))
        if key == "change_now":
            return "now" if "now" in opts else "none"
        if key == "only_lights":
            return "only_lights" if "only_lights" in opts else "none"
        if key == "amount":
            if "half" in low and "50" in opts:
                return "50"
            if m := re.search(r"\b(\d{1,3})\s*(?:%|percent)\b", low):
                if m.group(1) in opts:
                    return m.group(1)
            return "none"
        if key == "colour_choice":
            return "none"
        if key.startswith("target_"):
            # Extract quoted light name from instruction: "What should happen to 'kitchen light' ..."
            m = re.search(r"'([^']+)'", instr)
            name = m.group(1).lower() if m else ""
            if name and any(tok in low for tok in name.split() if tok not in ("light", "lamp", "lights")):
                if "off" in low:
                    return "off"
                if "half" in low or re.search(r"\b\d{1,3}\s*(?:%|percent)\b", low):
                    return "set"
                if "on" in low:
                    return "on"
            return "not_meant" if "not_meant" in opts else "none"
        return "none"


class _OfflineHomeHaAdapter:
    """In-memory Home Assistant adapter serving lights and weather forecast with no sockets."""

    def __init__(self, home: FakeHome) -> None:
        self.home = home

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        return list(self.home.offered_devices())[:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return [(d.name, d.domain) for d in self.home.devices if d.domain in ("lock", "cover", "camera")]

    def calendar_events(self, entity_id: str, start: str, end: str) -> list[dict[str, Any]]:
        del entity_id, end
        return [{"summary": "Swimming", "start": {"dateTime": start}, "end": {"dateTime": (dt.datetime.fromisoformat(start) + dt.timedelta(days=8)).isoformat()}}]

    def light_areas(self) -> dict[str, str]:
        return dict(self.home.device_rooms)

    def state(self, entity_id: str) -> dict[str, Any]:
        if entity_id == "weather.forecast_home":
            return {
                "state": "partlycloudy",
                "attributes": {
                    "friendly_name": "Home",
                    "temperature": 14,
                    "temperature_unit": "°C",
                    "wind_speed": 12,
                    "wind_speed_unit": "km/h",
                    "humidity": 60,
                },
            }
        if entity_id == "sensor.office_temperature":
            return {"state": "21", "attributes": {"friendly_name": "office temperature", "unit_of_measurement": "°C"}}
        return self.home.read_state(entity_id) or {}

    def weather_forecast(self, entity_id: str, kind: str) -> list[dict[str, Any]]:
        if entity_id != "weather.forecast_home":
            return []
        now = dt.datetime.now(dt.UTC).replace(minute=0, second=0, microsecond=0)
        if kind == "daily":
            return [
                {
                    "datetime": (now + dt.timedelta(days=i)).isoformat(),
                    "condition": "rainy" if i in (1, 5) else "partlycloudy",
                    "temperature": 15,
                    "templow": 4,
                    "precipitation_probability": 70 if i in (1, 5) else 10,
                }
                for i in range(8)
            ]
        if kind == "hourly":
            return [
                {
                    "datetime": (now + dt.timedelta(hours=h)).isoformat(),
                    "condition": "rainy" if h < 12 else "partlycloudy",
                    "temperature": 11,
                    "precipitation_probability": 60 if h < 12 else 10,
                }
                for h in range(48)
            ]
        return []

    def converse(self, text: str) -> dict[str, Any]:
        if text == "what is the office temperature":  # Home Assistant's own agent answers for sensors
            return {"ok": True, "changed": False, "speech": "It is 21 degrees", "targets": ["sensor.office_temperature"]}
        if "den fan" in text:
            return {"ok": True, "changed": True, "speech": "Done", "targets": ["fan.den"]}
        out = self.home.dispatch({"request": text})
        dev = self.home._find_by_request(text)
        targets = [dev.entity_id] if dev is not None else []
        if isinstance(out, Changed):
            return {"ok": True, "changed": True, "speech": "Done", "targets": targets}
        if isinstance(out, Unsure):
            raise HaError("timeout", "I didn't hear back", unsure=True)
        return {"ok": False, "changed": False, "speech": str(out), "targets": []}


def _make_fake_home() -> FakeHome:
    devices = (
        Device("kitchen light", "light", "light.kitchen", ("brightness",)),
        Device("office lamp", "light", "light.office_lamp", ("brightness", "warm or cool white")),
        Device("den spots", "light", "light.den_spots", ("brightness", "warm or cool white")),
        Device("desk lamp", "light", "light.desk_lamp", ("brightness",)),
        Device("den fan", "fan", "fan.den", ()),
        Device("office temperature", "sensor", "sensor.office_temperature", ()),
    )
    rooms = {
        "light.kitchen": "kitchen",
        "light.office_lamp": "office",
        "light.den_spots": "den",
        "light.desk_lamp": "office",
    }
    return FakeHome(devices=devices, device_rooms=rooms)


def _check_never_llm_contract(llm: SkillLlm, *, chat_calls: int, xfail_reason: str) -> None:
    """Strict guard: an ability declared ``llm=SkillLlm.NEVER`` forbids xfails and chat calls."""
    if llm is SkillLlm.NEVER:
        assert not xfail_reason, "llm=never ability must not have an expected-failure phrasing"
        assert chat_calls == 0, f"llm=never ability called the chat model {chat_calls} time(s)"


def _run_gateway_phrase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: PhraseCase,
) -> tuple[str, _CountingLLM, _CountingLLM, _RoutingFakeDecisionClient]:
    hosted = _CountingLLM("hosted")
    local = _CountingLLM("local")
    dec_client = _RoutingFakeDecisionClient(case.route_skill, expected_phrase=case.phrase, pick=case.pick)
    results = [{"title": "Example page", "url": "https://example.org/a", "snippet": "A made-up answer."}]
    monkeypatch.setattr(BY_NAME["web_search"], "fn", lambda _c, _a: json.dumps({"results": results}))
    recipe_file = tmp_path / "recipes.json"
    recipe_file.write_text(json.dumps([{"name": "Pancakes", "ingredients": ["flour", "milk", "eggs"],
                                        "steps": ["Whisk it all together.", "Fry in a hot pan."]}]))
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": 1.0,
        "devices": [
            {
                "device_id": "matrix-gw",
                "token_sha256": _sha("gw-secret-token"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                    "@kael:example.org": {"person": "Kael", "ceiling": "adult"},
                },
            },
        ],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local", "private_capable": True},
        "hosted": {"url": "http://127.0.0.1:9", "model": "stub-hosted", "prefer": True},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True, "home_tool": True},
        "announce": {"room_aliases": {"kitchen": "kitchen", "office": "office"}},
        "media": {"speakers": {"kitchen": "media_player.kitchen"}, "default_room": "kitchen",
                  "music": {"backend": "music_assistant"}},
        "books": {"url": "http://127.0.0.1:9", "user": "reader", "password_env": "BOOKS_TEST_PW"},
        "recipes": {"file": str(recipe_file)},
        "decisions": {"router": "gemini-decision-2"},
        "skills": {"calendar": {"calendars": [{"entity": "calendar.family"}]}},
    }
    if case.read_first:
        raw["skills"] = {"web_lookup": {"read_first_result": True}}
    monkeypatch.setenv("BOOKS_TEST_PW", "stub-books-value")
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, decision_client=dec_client)
    brain = cfg.brain
    assert brain is not None
    brain._local_llm = local  # type: ignore[assignment]
    brain._hosted_llm = hosted  # type: ignore[assignment]

    fake_ha = _OfflineHomeHaAdapter(_make_fake_home())
    fake_home_tool = HomeTool(fake_ha)  # type: ignore[arg-type]
    media_tool = brain._places["home"].media
    assert media_tool is not None
    media_tool.ha = _FakeMediaHA()
    brain._places["home"] = brain._places["home"].__class__(
        name=brain._places["home"].name,
        ha=fake_ha,  # type: ignore[arg-type]
        home=fake_home_tool,
        media=brain._places["home"].media,
        quieter=brain._places["home"].quieter,
        weather=brain._places["home"].weather,
        timezone=brain._places["home"].timezone,
        until=brain._places["home"].until,
    )

    # Store a real person-visible fact for the adult speaker before the turn runs.
    brain._log_memory.append(Event(
        session_id="prior-session",
        said_by="Alice",
        kind="fact",
        text=PERSON_FACT,
        turn_id="seed-1",
        visibility="person",
    ))

    for i, fact in enumerate(("the spare key is in the drawer", "the dentist moved to Monday", "the ladder is behind the shed")):
        brain._log_memory.append(Event(session_id="prior-session", said_by="Alice", kind="remember", text=fact,
                                       turn_id=f"seed-{i + 2}", visibility="household"))

    app = create_app(cfg)

    async def _run() -> str:
        await brain.startup()
        try:
            async with _WSSession(app) as s:
                hello = await s.hello("matrix-gw", "gw-secret-token", room="kitchen")
                assert isinstance(hello, dict) and hello["type"] == "hello.ok"
                await s.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "voice", "score": 0.9})
                await s.recv()  # speaker.state
                reply = ""
                for i, said in enumerate(t for t in (case.before, case.phrase) if t):
                    await s.send({
                        "type": "turn.start",
                        "turn_id": f"t{i + 1}",
                        "input": "text",
                        "speaker": {"account": "@alice:example.org"},
                        "text": said,
                        **({"listening_mode": case.listening} if case.listening else {}),
                    })
                    reply = _text_of(await s.until("reply.done"))
                return reply
        finally:
            await brain.shutdown()

    spoken = asyncio.run(_run())
    return spoken, hosted, local, dec_client


def _case_params() -> list[Any]:
    params: list[Any] = []
    for case in PHRASE_TABLE:
        marks = (
            [pytest.mark.xfail(reason=case.xfail_reason, strict=True)]
            if case.xfail_reason
            else []
        )
        slug = re.sub(r"[^a-z0-9]+", "_", f"{case.ability}_{case.phrase.lower()}").strip("_")
        params.append(pytest.param(case, id=slug, marks=marks))
    return params


@pytest.mark.parametrize("case", _case_params())
def test_decision_model_phrase_does_not_call_chat_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: PhraseCase,
) -> None:
    spoken, hosted, local, dec_client = _run_gateway_phrase(tmp_path, monkeypatch, case)
    chat_calls = len(hosted.requests) + len(local.requests)
    entry = next(e for e in index_entries(load_builtin_routes(BUILTIN_ROUTE_NAMES)) if e["id"] == case.ability)
    if not case.xfail_reason:
        _check_never_llm_contract(SkillLlm(entry["llm"]), chat_calls=chat_calls, xfail_reason=case.xfail_reason)
    # The stored person-visible fact must never leak to hosted chat, local chat, or the decision model.
    assert "bluebird" not in json.dumps(hosted.requests)
    assert "bluebird" not in json.dumps(local.requests)
    assert "bluebird" not in json.dumps([c[0] for c in dec_client.choose_calls])
    assert "bluebird" not in json.dumps([c[0] for c in dec_client.choose_many_calls])
    assert spoken, f"empty reply for {case.phrase!r}"
    assert case.expect.lower() in spoken.lower(), f"{case.phrase!r} was not carried out: {spoken!r}"
    if not case.xfail_reason:
        assert spoken != "That didn't work.", f"stub failed for {case.ability}/{case.phrase!r}"
        assert "aren't set up" not in spoken, f"host not wired for {case.ability}/{case.phrase!r}"
    assert chat_calls == 0, (
        f"{case.ability}/{case.route_skill} phrasing {case.phrase!r} reached chat LLM "
        f"(hosted={len(hosted.requests)}, local={len(local.requests)}, reply={spoken!r})"
    )


def test_every_decision_model_ability_has_at_least_five_phrasings_in_table() -> None:
    entries = index_entries(load_builtin_routes(BUILTIN_ROUTE_NAMES))
    dm_abilities = {e["id"] for e in entries if e["decision_model"] is True}
    assert dm_abilities, "expected at least one decision_model=True ability"
    counts: dict[str, list[str]] = {a: [] for a in dm_abilities}
    extra: set[str] = set()
    for case in PHRASE_TABLE:
        if case.ability not in counts:
            extra.add(case.ability)
            continue
        counts[case.ability].append(case.phrase.strip().lower())
    assert not extra, f"PHRASE_TABLE lists abilities not declared decision_model=True: {sorted(extra)}"
    missing = {a: len(ps) for a, ps in counts.items() if len(set(ps)) < _MIN_PHRASINGS_PER_ABILITY}
    assert not missing, (
        f"every decision_model=True ability needs >= {_MIN_PHRASINGS_PER_ABILITY} distinct phrasings: {missing}"
    )
    for ability, phrases in counts.items():
        assert len(phrases) == len(set(phrases)), f"duplicate phrasing in {ability}"


def test_never_llm_policy_rejects_any_chat_call_or_xfail() -> None:
    _check_never_llm_contract(SkillLlm.NEVER, chat_calls=0, xfail_reason="")
    with pytest.raises(AssertionError, match="expected-failure"):
        _check_never_llm_contract(SkillLlm.NEVER, chat_calls=0, xfail_reason="known_gap")
    with pytest.raises(AssertionError, match="called the chat model"):
        _check_never_llm_contract(SkillLlm.NEVER, chat_calls=1, xfail_reason="")
