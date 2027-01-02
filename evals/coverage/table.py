"""All 60 MASSIVE v1.1 en-US intents classified into four separate classes (never added up).

Classes:
- ``own_skill``: dedicated built-in skill or deterministic route (headline number only).
  Records the eval and its measured number, or ``"not measured"``; the report counts the two apart.
- ``chat_tool``: a tool the chat model may call (always ``"not measured"`` here).
- ``chat_only``: answered directly by the chat model with no tool needed.
- ``not_yet`` (issue number) / ``not_planned`` (reason): not handled today.

Note: Announcements inside the house (the announce skill) have no matching MASSIVE intent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CoverageStatus = Literal["own_skill", "chat_tool", "chat_only", "not_yet", "not_planned"]
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class CoverageRow:
    intent: str
    kind: str  # MASSIVE scenario
    status: CoverageStatus
    target: str = ""  # ability or skill id for own_skill/chat_tool, issue number for not_yet
    note: str = ""  # one-line reason checked against what the tools really do
    measured: str = ""  # eval name + number for own_skill, or "not measured"


COVERAGE: tuple[CoverageRow, ...] = (
    CoverageRow("alarm_query", "alarm", "own_skill", "alarms", "Says which alarms are set; what the code does not read goes to the chat model, which cannot.",
                "evals/alarms/run.py on 2026-12-30: alarms and reminders together 498/995 right, 6 wrong, 109 asked back, 4 wrong claims in 14821"),
    CoverageRow("alarm_remove", "alarm", "own_skill", "alarms", "Cancels an alarm by its time, day or name; what the code does not read goes to the chat model, which cannot.",
                "evals/alarms/run.py on 2026-12-30: alarms and reminders together 498/995 right, 6 wrong, 109 asked back, 4 wrong claims in 14821"),
    CoverageRow("alarm_set", "alarm", "own_skill", "alarms", "Sets an alarm, once or repeating; what the code does not read goes to the chat model, which cannot.",
                "evals/alarms/run.py on 2026-12-30: alarms and reminders together 498/995 right, 6 wrong, 109 asked back, 4 wrong claims in 14821"),
    CoverageRow("audio_volume_down", "audio", "chat_tool", "media", "Chat model calls media volume down; no standalone volume route.", NOT_MEASURED),
    CoverageRow("audio_volume_mute", "audio", "chat_tool", "media", "Chat model sets media volume to 0; no mute toggle or restore.", NOT_MEASURED),
    CoverageRow("audio_volume_other", "audio", "chat_tool", "media", "Chat model calls media volume on configured speakers.", NOT_MEASURED),
    CoverageRow("audio_volume_up", "audio", "chat_tool", "media", "Chat model calls media volume up; no standalone volume route.", NOT_MEASURED),
    CoverageRow("calendar_query", "calendar", "own_skill", "calendar", "Reads the Home Assistant calendars set up for it: today, tomorrow or this week. Not one named day or event.", NOT_MEASURED),
    CoverageRow("calendar_remove", "calendar", "not_yet", "2", "The calendar is read only. A spoken reminder can be set, listed and cancelled (reminders skill), which is not an event."),
    CoverageRow("calendar_set", "calendar", "not_yet", "2", "The calendar is read only. A spoken reminder can be set, listed and cancelled (reminders skill), which is not an event."),
    CoverageRow("cooking_query", "cooking", "chat_tool", "recipe", "No general cooking Q&A tool; chat model uses recipe tool or web search.", NOT_MEASURED),
    CoverageRow("cooking_recipe", "cooking", "own_skill", "recipe", "Recipe route searches TheMealDB or household recipes and reads steps.", NOT_MEASURED),
    CoverageRow("datetime_convert", "datetime", "not_yet", "2", "No timezone conversion tool yet (only local clock time)."),
    CoverageRow("datetime_query", "datetime", "own_skill", "time", "Clock tool reports the current local date and time.", NOT_MEASURED),
    CoverageRow("email_addcontact", "email", "not_yet", "2", "Email and contacts are not built yet."),
    CoverageRow("email_query", "email", "not_yet", "2", "Email and contacts are not built yet."),
    CoverageRow("email_querycontact", "email", "not_yet", "2", "Email and contacts are not built yet."),
    CoverageRow("email_sendemail", "email", "not_yet", "2", "Email and contacts are not built yet."),
    CoverageRow("general_greet", "general", "chat_only", "", "Greeting answered directly by the chat model; no tool needed."),
    CoverageRow("general_joke", "general", "chat_only", "", "Joke answered directly by the chat model; no tool needed."),
    CoverageRow("general_quirky", "general", "chat_only", "", "Playful or quirky chat answered directly by the chat model."),
    CoverageRow("iot_cleaning", "iot", "not_yet", "2", "No vacuum skill; only forwards to HA conversation if a vacuum is exposed."),
    CoverageRow("iot_coffee", "iot", "not_yet", "2", "No coffee machine skill; cannot set brew time or strength (HA switch on/off only)."),
    CoverageRow("iot_hue_lightchange", "iot", "own_skill", "lights", "Lights skill handles colour and warmth changes via Home Assistant.", NOT_MEASURED),
    CoverageRow("iot_hue_lightdim", "iot", "own_skill", "lights", "Lights skill dims lights by percentage or step via Home Assistant.", NOT_MEASURED),
    CoverageRow("iot_hue_lightoff", "iot", "own_skill", "lights", "Lights skill turns lights off via Home Assistant.", NOT_MEASURED),
    CoverageRow("iot_hue_lighton", "iot", "own_skill", "lights", "Lights skill turns lights on via Home Assistant.", NOT_MEASURED),
    CoverageRow("iot_hue_lightup", "iot", "own_skill", "lights", "Lights skill brightens lights by percentage or step via Home Assistant.", NOT_MEASURED),
    CoverageRow("iot_wemo_off", "iot", "chat_tool", "other_devices", "home_route/home_assistant can switch an exposed HA plug off.", NOT_MEASURED),
    CoverageRow("iot_wemo_on", "iot", "chat_tool", "other_devices", "home_route/home_assistant can switch an exposed HA plug on.", NOT_MEASURED),
    CoverageRow("lists_createoradd", "lists", "own_skill", "lists", "Adds items to Home Assistant shopping and to-do lists (cannot create new lists).", NOT_MEASURED),
    CoverageRow("lists_query", "lists", "own_skill", "lists", "Reads, pages, checks items, and names Home Assistant shopping and to-do lists.", NOT_MEASURED),
    CoverageRow("lists_remove", "lists", "own_skill", "lists", "Removes items, ticks off, and clears (asking first) Home Assistant lists (cannot delete whole lists).", NOT_MEASURED),
    CoverageRow("music_dislikeness", "music", "not_planned", "", "No music rating store in the media tool."),
    CoverageRow("music_likeness", "music", "not_planned", "", "No music rating store in the media tool."),
    CoverageRow("music_query", "music", "chat_tool", "media", "Chat model can ask media what plays now; no lyrics or library search.", NOT_MEASURED),
    CoverageRow("music_settings", "music", "not_yet", "2", "Shuffle and repeat are not exposed in the media tool yet."),
    CoverageRow("news_query", "news", "chat_tool", "web_search", "No news tool; chat model can only run a web search (needs web egress).", NOT_MEASURED),
    CoverageRow("play_audiobook", "play", "chat_tool", "media", "Audiobookshelf client exists (adults only) but Sonos live play does not work yet.", NOT_MEASURED),
    CoverageRow("play_game", "play", "own_skill", "questions_game", "Built-in Game of Questions (children get spoken word games instead).", NOT_MEASURED),
    CoverageRow("play_music", "play", "chat_tool", "media", "Chat model searches and plays via Music Assistant or Spotify.", NOT_MEASURED),
    CoverageRow("play_podcasts", "play", "not_yet", "2", "Podcast playback, feeds, and resume are not built yet."),
    CoverageRow("play_radio", "play", "chat_tool", "media", "Chat model uses Music Assistant radio search when configured.", NOT_MEASURED),
    CoverageRow("qa_currency", "qa", "chat_tool", "web_search", "No currency converter tool; chat model can only search the web (needs web egress).", NOT_MEASURED),
    CoverageRow("qa_definition", "qa", "chat_only", "", "No dictionary tool; chat model answers definitions directly."),
    CoverageRow("qa_factoid", "qa", "chat_tool", "web_search", "No factoid tool; chat model answers or runs web search (needs web egress).", NOT_MEASURED),
    CoverageRow("qa_maths", "qa", "own_skill", "calculator", "Calculator skill does plain sums, percentages and unit conversions; other maths goes to the chat model.", NOT_MEASURED),
    CoverageRow("qa_stock", "qa", "chat_tool", "web_search", "No stock quote tool; chat model can only search the web (needs web egress).", NOT_MEASURED),
    CoverageRow("recommendation_events", "recommendation", "chat_tool", "web_search", "No events tool; chat model can only search the web (needs web egress).", NOT_MEASURED),
    CoverageRow("recommendation_locations", "recommendation", "chat_tool", "web_search", "No places or maps tool; chat model can only search the web (needs web egress).", NOT_MEASURED),
    CoverageRow("recommendation_movies", "recommendation", "chat_tool", "web_search", "No movie tool; chat model answers or searches the web (needs web egress).", NOT_MEASURED),
    CoverageRow("social_post", "social", "not_planned", "", "Posting to social networks is out of scope."),
    CoverageRow("social_query", "social", "not_planned", "", "Social media accounts are out of scope."),
    CoverageRow("takeaway_order", "takeaway", "not_planned", "", "Buying food and making purchases are not planned."),
    CoverageRow("takeaway_query", "takeaway", "not_yet", "2", "Delivery tracking needs an external account."),
    CoverageRow("transport_query", "transport", "not_yet", "2", "Transit schedules need a route provider."),
    CoverageRow("transport_taxi", "transport", "not_planned", "", "Booking rides and purchases are not planned."),
    CoverageRow("transport_ticket", "transport", "not_planned", "", "Buying tickets and purchases are not planned."),
    CoverageRow("transport_traffic", "transport", "not_yet", "2", "Live traffic needs a route provider; web search cannot give route times."),
    CoverageRow(
        "weather_query",
        "weather",
        "own_skill",
        "weather",
        "Strict whole-sentence weather skill with Home Assistant's daily and hourly forecast (home only; offers web search for other places).",
        "evals/coverage/weather_eval.py --all: 361/855 matched, 0/184 wrong day (0.0%), 0/89 wrong place (0.0%), 0/400 wrong claims",
    ),
)

BY_INTENT: dict[str, CoverageRow] = {row.intent: row for row in COVERAGE}
COVERAGE_DISCLAIMER = (
    "Note: this set shows what it covers, not how often people ask. "
    "The four classes are shown separately and never added up; the headline is only own skill."
)
