"""Extended household tool-turn set for librarian_bench.local_bench (`--cases extended`).

The original 15 turns (librarian_bench.eval_cases.CONVERSATIONS) are kept unchanged as a subset; the new
conversations below use the same four tools, SYSTEM prompt and outcome format, and add more timers, lights, lists and
weather, plus no-tool chit-chat and ambiguous turns where asking a question is acceptable. Text only (no audio)."""

from __future__ import annotations

from librarian_bench.eval_cases import CONVERSATIONS as BASE_CONVERSATIONS


def _in(*opts: str):
    return lambda v: isinstance(v, list) and all(any(o in str(i).lower() for i in v) for o in opts)


def _home(v) -> bool:
    return v in (None, "") or "home" in str(v).lower()


def _shopping(v) -> bool:
    return "shop" in str(v).lower() or "grocer" in str(v).lower()


def _todo(v) -> bool:
    return "todo" in str(v).lower().replace("-", "").replace(" ", "")


TIMER = "set_timer"
LIGHT = "set_light"
WEATHER = "get_weather"
LIST = "add_to_list"

NEW_CONVERSATIONS: dict[str, list[tuple[str, str, list]]] = {
    "x1_cooking": [
        ("x1t1", "I'm putting the rice on. Twenty minutes, please.", [{"name": TIMER, "args": {"duration_seconds": 1200}}]),
        ("x1t2", "And a separate one for the chicken, thirty five minutes.",
         [{"name": TIMER, "args": {"duration_seconds": 2100}}]),
        ("x1t3", "We're out of soy sauce, put it on the shopping list.",
         [{"name": LIST, "args": {"list_name": _shopping, "items": _in("soy")}}]),
        ("x1t4", "How long should I let the chicken rest after it comes out?", [None]),
        ("x1t5", "Okay, set a five minute resting timer.", [{"name": TIMER, "args": {"duration_seconds": 300}}]),
    ],
    "x2_morning": [
        ("x2t1", "Good morning!", [None]),
        ("x2t2", "What's it like outside today?", [{"name": WEATHER, "args": {"location": _home, "day": ("today", None)}}]),
        ("x2t3", "Should I take an umbrella then?", [None]),
        ("x2t4", "Turn on the kitchen light.", [{"name": LIGHT, "args": {"room": "kitchen", "on": True}}]),
        ("x2t5", "Remind me in forty five minutes to leave for the bus.",
         [{"name": TIMER, "args": {"duration_seconds": 2700}}]),
    ],
    "x3_lights": [
        ("x3t1", "Switch off the hallway light.", [{"name": LIGHT, "args": {"room": "hallway", "on": False}}]),
        ("x3t2", "Make the living room a bit brighter, like eighty percent.",
         [{"name": LIGHT, "args": {"room": "living room", "brightness": 80}}]),
        ("x3t3", "Turn the office light off too.", [{"name": LIGHT, "args": {"room": "office", "on": False}}]),
        ("x3t4", "Can you turn it down?", [None, {"name": LIGHT, "args": {}}]),
        ("x3t5", "The bedroom one, to ten percent.", [{"name": LIGHT, "args": {"room": "bedroom", "brightness": 10}}]),
    ],
    "x4_lists": [
        ("x4t1", "Add bread, butter and apples to the grocery list.",
         [{"name": LIST, "args": {"list_name": _shopping, "items": _in("bread", "butter", "apple")}}]),
        ("x4t2", "Put call the plumber on my to-do list.",
         [{"name": LIST, "args": {"list_name": _todo, "items": _in("plumber")}}]),
        ("x4t3", "Oh, and dish soap for the shopping.",
         [{"name": LIST, "args": {"list_name": _shopping, "items": _in("soap")}}]),
        ("x4t4", "Add that to the list.", [None]),
        ("x4t5", "What's on my shopping list?", [None]),
    ],
    "x5_weather": [
        ("x5t1", "Will it be cold tomorrow?", [{"name": WEATHER, "args": {"location": _home, "day": "tomorrow"}}]),
        ("x5t2", "What about in Denver tomorrow?", [{"name": WEATHER, "args": {"location": "denver", "day": "tomorrow"}}]),
        ("x5t3", "And how's it looking in London right now?", [{"name": WEATHER, "args": {"location": "london"}}]),
        ("x5t4", "Is twelve degrees warm enough for shorts?", [None]),
        ("x5t5", "What causes rain anyway?", [None]),
    ],
    "x6_chitchat": [
        ("x6t1", "What's the capital of Australia?", [None]),
        ("x6t2", "Tell me a short joke.", [None]),
        ("x6t3", "Who invented the light bulb?", [None]),
        ("x6t4", "How do you spell necessary?", [None]),
        ("x6t5", "What's a good name for a goldfish?", [None]),
    ],
    "x7_ambiguous": [
        ("x7t1", "Set a timer.", [None]),
        ("x7t2", "Make it an hour and a half.", [{"name": TIMER, "args": {"duration_seconds": 5400}}]),
        ("x7t3", "Add it to the list.", [None]),
        ("x7t4", "Turn off the light.", [None, {"name": LIGHT, "args": {"on": False}}]),
        ("x7t5", "In the kids' room.", [{"name": LIGHT, "args": {"on": False}}]),
        ("x7t6", "What's the weather?", [{"name": WEATHER, "args": {"location": _home}}, None]),
    ],
    "x8_evening": [
        ("x8t1", "We're starting a movie, dim the living room to twenty.",
         [{"name": LIGHT, "args": {"room": "living room", "brightness": 20}}]),
        ("x8t2", "Popcorn takes three minutes, time it for me.", [{"name": TIMER, "args": {"duration_seconds": 180}}]),
        ("x8t3", "We need more popcorn kernels, add them to shopping.",
         [{"name": LIST, "args": {"list_name": _shopping, "items": _in("popcorn")}}]),
        ("x8t4", "Is this movie any good, do you think?", [None]),
        ("x8t5", "Thanks. Goodnight.", [None]),
    ],
    "x9_kids": [
        ("x9t1", "Give the kids thirty minutes of screen time on a timer, call it screen time.",
         [{"name": TIMER, "args": {"duration_seconds": 1800, "label": "screen"}}]),
        ("x9t2", "Why is the sky blue? My son is asking.", [None]),
        ("x9t3", "Put crayons and glue sticks on the shopping list.",
         [{"name": LIST, "args": {"list_name": _shopping, "items": _in("crayon", "glue")}}]),
        ("x9t4", "Turn on the playroom light.", [{"name": LIGHT, "args": {"room": "playroom", "on": True}}]),
        ("x9t5", "Is it nice enough to play outside this afternoon?",
         [{"name": WEATHER, "args": {"location": _home, "day": ("today", None)}}]),
    ],
}

EXTENDED_CONVERSATIONS: dict[str, list[tuple[str, str, list]]] = {**BASE_CONVERSATIONS, **NEW_CONVERSATIONS}

CASE_SETS: dict[str, dict[str, list[tuple[str, str, list]]]] = {"base": BASE_CONVERSATIONS,
                                                                 "extended": EXTENDED_CONVERSATIONS}


def turn_count(convos: dict[str, list]) -> int:
    return sum(len(c) for c in convos.values())
