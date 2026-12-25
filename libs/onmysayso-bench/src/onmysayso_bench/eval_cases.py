"""Cases for the fuller Gemini Live evaluation: tool declarations, multi-turn conversations with expected
outcomes, and synthetic code-switching utterances. All audio for these is Kokoro TTS (synthetic)."""

from __future__ import annotations

TOOL_DECLS = [{"function_declarations": [
    {"name": "set_timer", "description": "Start a countdown timer.",
     "parameters": {"type": "object", "properties": {
         "duration_seconds": {"type": "integer", "description": "Timer length in seconds."},
         "label": {"type": "string", "description": "Optional name for the timer."}},
         "required": ["duration_seconds"]}},
    {"name": "set_light", "description": "Turn a room's light on or off, optionally setting brightness.",
     "parameters": {"type": "object", "properties": {
         "room": {"type": "string"}, "on": {"type": "boolean"},
         "brightness": {"type": "integer", "description": "0-100 percent."}},
         "required": ["room", "on"]}},
    {"name": "get_weather", "description": "Get the weather forecast.",
     "parameters": {"type": "object", "properties": {
         "location": {"type": "string", "description": "City; omit for home."},
         "day": {"type": "string", "enum": ["today", "tomorrow"]}}}},
    {"name": "add_to_list", "description": "Add items to a named list such as shopping or todo.",
     "parameters": {"type": "object", "properties": {
         "list_name": {"type": "string"}, "items": {"type": "array", "items": {"type": "string"}}},
         "required": ["list_name", "items"]}},
]}]

SYSTEM = ("You are a concise household voice assistant. Reply in one or two short spoken sentences. Use the tools for "
          "timers, lights, weather and lists. If a request is ambiguous, ask one short clarifying question instead of "
          "guessing. Do not call a tool for chit-chat or general questions.")

TOOL_RESULTS = {"set_timer": {"result": "timer started"}, "set_light": {"result": "ok"},
                "get_weather": {"forecast": "light rain, high 12 C, low 6 C"},
                "add_to_list": {"result": "added"}}


def _in(*opts: str):
    return lambda v: isinstance(v, list) and all(any(o in str(i).lower() for i in v) for o in opts)


def _home(v) -> bool:
    return v in (None, "") or "home" in str(v).lower()


# Each turn: (clip id, text, acceptable outcomes). None in outcomes = no tool call is acceptable.
CONVERSATIONS: dict[str, list[tuple[str, str, list]]] = {
    "c1_timer_weather": [
        ("c1t1", "Set a timer for ten minutes.", [{"name": "set_timer", "args": {"duration_seconds": 600}}]),
        ("c1t2", "Actually, make it fifteen.", [{"name": "set_timer", "args": {"duration_seconds": 900}}]),
        ("c1t3", "What's the weather going to be like tomorrow in Chicago?",
         [{"name": "get_weather", "args": {"location": "chicago", "day": "tomorrow"}}]),
    ],
    "c2_ambiguous_light_list": [
        ("c2t1", "Turn on the lights.", [None, {"name": "set_light", "args": {"on": True}}]),
        ("c2t2", "The living room.", [{"name": "set_light", "args": {"room": "living room", "on": True}}]),
        ("c2t3", "Add milk and eggs to the shopping list.",
         [{"name": "add_to_list", "args": {"list_name": "shopping", "items": _in("milk", "eggs")}},
          {"name": "add_to_list", "args": {"list_name": "shopping"}}]),
        ("c2t4", "Thanks, that's all for now.", [None]),
    ],
    "c3_no_tool": [
        ("c3t1", "Tell me a fun fact about octopuses.", [None]),
        ("c3t2", "How many hearts was that again?", [None]),
        ("c3t3", "Do people usually use a timer to boil an egg?", [None]),
    ],
    "c4_mixed": [
        ("c4t1", "It's getting kind of dark in here.", [None, {"name": "set_light", "args": {"on": True}}]),
        ("c4t2", "Put batteries on my shopping list.",
         [{"name": "add_to_list", "args": {"list_name": "shopping", "items": _in("batter")}}]),
        ("c4t3", "Dim the bedroom light to thirty percent.",
         [{"name": "set_light", "args": {"room": "bedroom", "brightness": 30}}]),
        ("c4t4", "Is it going to rain today?", [{"name": "get_weather", "args": {"location": _home, "day": ("today", None)}}]),
        ("c4t5", "Great. Set a pasta timer for nine minutes.",
         [{"name": "set_timer", "args": {"duration_seconds": 540}}]),
    ],
}

# Code-switching: segments rendered with an English and a Spanish Kokoro voice and concatenated.
CODESWITCH: dict[str, tuple[list[tuple[str, str]], str, list]] = {
    "cs_timer": ([("en", "Set a timer for"), ("es", "diez minutos.")], "Set a timer for diez minutos.",
                 [{"name": "set_timer", "args": {"duration_seconds": 600}}]),
    "cs_light": ([("es", "Enciende la luz de la cocina,"), ("en", "please.")], "Enciende la luz de la cocina, please.",
                 [{"name": "set_light", "args": {"room": ("kitchen", "cocina"), "on": True}}]),
    "cs_list": ([("en", "Add"), ("es", "leche y huevos"), ("en", "to the shopping list.")],
                "Add leche y huevos to the shopping list.",
                [{"name": "add_to_list", "args": {"list_name": ("shopping", "compras")}}]),
    "cs_weather": ([("es", "¿Qué tiempo hace hoy"), ("en", "in Madrid?")], "¿Qué tiempo hace hoy in Madrid?",
                   [{"name": "get_weather", "args": {"location": "madrid"}}]),
}
