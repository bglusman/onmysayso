"""Single human-facing catalogue of built-in abilities and registered skills.

Lives in ``onmysayso_tools`` so ``core-py/household/`` does not gain skill names (see ``tests/test_core_names_no_skill.py``).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_voice.speakerid.access import Cap

from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillMaturity, leaves_house_text, who_may_default

# Date of the README "What you can try today" live-use verification.
LIVE_USE_DATE = "2026-12-28"
HOSTED_MODEL_EGRESS_NOTE = (
    "When your chat model or deciding model is hosted, the words of your request also go to that service "
    "(except on private turns routed to a local model). The \"What leaves the house\" column below only covers "
    "extra data that each ability itself sends outside your home."
)
HOUSEHOLD_PROFILE_NOTE = (
    "In \"Who may by default\", \"household\" means an unidentified shared-room turn before a voice is recognized: "
    "it is treated as a guest without web egress, so it may use timers and permitted home devices, but not memory "
    "or anything that leaves the house (see the hosted-model note above)."
)
CHAT_LLM_NOTE = (
    "\"Chat LLM\" says whether answering the ability may call a chat model (`never`, `sometimes`, or `always`); "
    "decision-model use does not count. \"Decision model\" says whether the decision model can pick it."
)


@dataclass(frozen=True)
class AbilityDescription:
    """One ability's human-facing description; rights and egress text are derived from the fields."""

    id: str
    title: str
    spoken_label: str
    summary: str
    examples: tuple[str, ...]
    tools: tuple[str, ...]
    cap: Cap
    egress: bool
    egress_note: str = ""
    require_egress: bool = True
    allow_private: bool = True
    allow_guest: bool = True
    allow_child: bool = True
    adult_only: bool = False
    maturity: SkillMaturity = SkillMaturity.TESTS_ONLY
    tested_date: str = ""
    note: str = ""
    llm: SkillLlm = field(kw_only=True)
    decision_model: bool = field(kw_only=True)
    minor: bool = field(default=False, kw_only=True)  # said last, so it is the first to go when the spoken list is full

    def __post_init__(self) -> None:
        if not 1 <= len(self.examples) <= 3:
            raise ValueError(f"ability {self.id!r}: examples must have 1 to 3 entries")
        if self.egress and not self.egress_note.strip():
            raise ValueError(f"ability {self.id!r}: egress abilities require a plain egress_note")
        if not isinstance(self.llm, SkillLlm):
            raise ValueError(f"ability {self.id!r}: llm must be a SkillLlm")
        if not isinstance(self.decision_model, bool):
            raise ValueError(f"ability {self.id!r}: decision_model must be boolean")

    def who_may(self) -> str:
        return who_may_default(
            self.cap, egress=self.egress, require_egress=self.require_egress, allow_private=self.allow_private,
            allow_guest=self.allow_guest, allow_child=self.allow_child, adult_only=self.adult_only,
        )

    def leaves_house(self) -> str:
        return leaves_house_text(self.egress, self.egress_note)

    def tested_label(self) -> str:
        return f"{self.maturity.value} (as of {self.tested_date})" if self.tested_date else self.maturity.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "summary": self.summary,
            "examples": list(self.examples), "who_may": self.who_may(),
            "leaves_house": self.leaves_house(), "maturity": self.tested_label(),
            "tools": list(self.tools), "note": self.note,
            "llm": self.llm.value, "decision_model": self.decision_model,
        }


_T = SkillMaturity.TESTS_ONLY
_L = SkillMaturity.IN_DAILY_USE
ABILITY_TABLE: tuple[AbilityDescription, ...] = (
    AbilityDescription("time", "Time and Date", "tell the time",
                       "Report the current local date and time.",
                       ("what time is it", "what is today's date"),
                       ("get_time",), Cap.LOCAL_ANSWER, False, maturity=_T,
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("weather", "Weather", "check the weather",
                       "Read current conditions, today, tonight, tomorrow, named days, or the next few days from Home Assistant or Open-Meteo, plus rain, freeze, and clothing questions.",
                       ("what's the weather like tomorrow", "do I need a coat today", "weather this week"),
                       ("weather",), Cap.LOCAL_ANSWER, False,
                       egress_note="Reads Home Assistant state (its integration may contact its provider); when using Open-Meteo, sends only coordinates rounded to one decimal (about 10 km), forecast days and units to api.open-meteo.com (never who asked or the words). Open-Meteo is not called on private turns; ordinary turns of children, guests and unknown voices may still get the weather.",
                       maturity=_T,
                       note="Uses Home Assistant when available, otherwise Open-Meteo if `weather.place` is set in `household.json` (Weather data by Open-Meteo.com, CC BY 4.0). For another place it says so and offers web search when allowed.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("timers", "Timers", "set timers",
                       "Start, check, list, and cancel countdown timers that announce when finished.",
                       ("set a timer for 5 minutes", "how long is left on the pasta timer", "cancel all timers"),
                       ("set_timer", "query_timer", "list_timers", "cancel_timer"), Cap.TIMERS, False,
                       allow_private=False, maturity=_L, tested_date=LIVE_USE_DATE,
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("lights", "Lights", "control home devices",
                       "Switch, dim, or change the colour of allowlisted lights, including the office light.",
                       ("turn on the kitchen light", "dim the office lamp to 30 percent", "make the den spots warmer"),
                       ("office_light",), Cap.DEVICE_CONTROL, False,
                       maturity=_L, tested_date=LIVE_USE_DATE,
                       note="The fast lights route is off for guests and private turns; those fall back to the home devices tool.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("other_devices", "Other Home Devices", "control home devices",
                       "Read allowlisted Home Assistant sensors and control permitted devices.",
                       ("what is the office temperature", "turn off the den fan", "check the front door sensor"),
                       ("ha_state", "home_assistant"), Cap.DEVICE_CONTROL, False,
                       maturity=_L, tested_date=LIVE_USE_DATE,
                       note="Locks, covers, valves and the house alarm require an identified grown-up; people, cameras, the alarm and sensors named after a person are not offered to guests and children. Without `ha.home_tool` (off by default) only allowlisted sensors can be read.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("memory", "Memory", "use memory",
                       "Remember facts and search earlier conversations or saved facts for permitted speakers.",
                       ("remember that the spare key is in the drawer", "what did I ask you to remember"),
                       ("remember", "memory_search"), Cap.MEMORY_READ, False, maturity=_T,
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("forget", "Forget", "use memory",
                       "Remove remembered facts or past conversation entries matching what you name.",
                       ("forget what I told you about the dentist", "forget my note from yesterday"),
                       ("forget",), Cap.MEMORY_WRITE, False, maturity=_T,
                       note="Always asks for your spoken yes before removing anything.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("web_search", "Web Search and Fetch", "search the web",
                       "Search the web via Brave or DuckDuckGo HTML and fetch readable text from public web pages.",
                       ("search the web for sourdough starter ratios", "read example dot com to me"),
                       ("web_search", "fetch_url"), Cap.WEB_EGRESS, True,
                       egress_note="Your search query or requested public URL leaves the house.",
                       allow_private=False, allow_child=False, maturity=_T,
                       llm=SkillLlm.ALWAYS, decision_model=True),
    AbilityDescription("media", "Music, Radio and Audiobooks", "play music",
                       "Play music, radio, and Audiobookshelf audiobooks on configured speakers and control playback.",
                       ("play jazz in the living room", "pause the music", "play me an audiobook"),
                       ("media",), Cap.DEVICE_CONTROL, True,
                       egress_note="Music search goes to Spotify or Music Assistant (needs web egress); playback controls and Audiobookshelf stay local.",
                       require_egress=False, allow_private=False, allow_child=False,
                       maturity=_L, tested_date=LIVE_USE_DATE,
                       note="Household turns can control playback but cannot run music searches. Audiobooks are for identified grown-ups and do not work on Sonos in live use yet. Plain requests picked by the decision model are tested with fakes only, not yet tried at home.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("recipe", "Recipes", "find recipes",
                       "Look up recipes from your household file or TheMealDB and read ingredients and steps one at a time.",
                       ("find a recipe for arrabiata", "what ingredients do I need for pancakes", "next step"),
                       ("recipe",), Cap.WEB_EGRESS, True,
                       egress_note="The dish name leaves the house for TheMealDB if it is not in your household recipe file.",
                       allow_private=False, allow_child=False, maturity=_T,
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("programs", "Multi-step Actions", "run programs",
                       "Run short sandboxed programs that combine permitted tools under time and call limits.",
                       ("check the weather and set a timer if it is sunny",),
                       ("run_program",), Cap.DEVICE_CONTROL, False, allow_private=False, maturity=_T,
                       llm=SkillLlm.ALWAYS, decision_model=False),
    AbilityDescription("questions_game", "Game of Questions", "play the Game of Questions",
                       "Play or umpire the Game of Questions with tennis scoring.",
                       ("start the game of questions", "what games can we play"),
                       ("questions_game",), Cap.LOCAL_ANSWER, False,
                       allow_private=False, allow_guest=False, maturity=_T,
                       note="Children only when `questions_allow_children` is on (off by default); otherwise they get spoken word games.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("socratic", "Learning Mode", "",
                       "Switch into Socratic learning mode with one guiding question at a time.",
                       ("start learning mode", "stop learning mode", "what is learning mode"),
                       (), Cap.LOCAL_ANSWER, False, allow_guest=False, maturity=_T,
                       note="Needs a recognized person: not for guests and voices that are not recognized.",
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("listening_mode", "How I Listen", "",
                       "Change how this voice call listens (push to talk or continuous).",
                       ("switch to push to talk", "listen continuously"),
                       ("set_listening_mode",), Cap.DEVICE_CONTROL, False,
                       allow_guest=False, allow_child=False, adult_only=True, maturity=_T,
                       llm=SkillLlm.SOMETIMES, decision_model=True),
    AbilityDescription("calculator", "Conversions and Sums", "do sums and unit conversions",
                       "Convert between units of length, weight, volume, temperature and time, or work out a simple sum or percentage.",
                       ("how many tablespoons in a cup", "what is 18 percent of 64", "350 fahrenheit in celsius"),
                       ("calculator",), Cap.LOCAL_ANSWER, False, maturity=_T,
                       note="Plain forms only, not money or dates. Volumes are US measures, and the answer says so where an imperial one differs.",
                       llm=SkillLlm.NEVER, decision_model=True, minor=True),
)

ABILITY_BY_ID: dict[str, AbilityDescription] = {a.id: a for a in ABILITY_TABLE}
DESCRIBED_TOOLS: frozenset[str] = frozenset(t for a in ABILITY_TABLE for t in a.tools)


def spoken_abilities(available: Iterable[str], then: Iterable[str] = ()) -> list[str]:
    """Unique spoken labels for the tools and skills present in ``available``: table order, ``then``, and the minor ones last."""
    names = set(available)
    labels: list[str] = []
    minor: list[str] = []
    for entry in ABILITY_TABLE:
        label = entry.spoken_label
        if entry.id == "lights" and "lists" in names:  # a skill with no tool of the core, so no row of its own here
            labels.append("keep shopping and to-do lists")
        if entry.id == "lights" and "calendar" in names:
            labels.append("read your calendar")
        if entry.id == "timers":
            kinds = [kind for kind, there in (("timers", names & set(entry.tools)), ("alarms", "alarms" in names), ("reminders", "reminders" in names)) if there]
            label = "set " + (", ".join(kinds[:-1]) + " and " + kinds[-1] if len(kinds) > 1 else "".join(kinds))
            if not kinds:
                continue
        elif not (label and entry.tools and names & set(entry.tools)):
            continue
        if entry.minor:
            minor.append(label)
            continue
        if label not in labels:
            labels.append(label)
        if entry.id == "timers" and "announce" in names:
            labels.append("make announcements")
    return [*labels, *then, *minor] if labels or minor else []


def index_entries(skills: Iterable[Skill] = ()) -> list[dict[str, Any]]:
    """Return each ability once, plus any extra skill whose tool is not already described."""
    entries = [a.to_dict() for a in ABILITY_TABLE]
    covered_ids = set(ABILITY_BY_ID)
    for skill in skills:
        tool_name = skill.tool if skill.tool is not None else skill.name
        if skill.name in covered_ids or tool_name in DESCRIBED_TOOLS or skill.router_only:
            continue
        desc = skill.describe()
        desc["note"] = ""
        entries.append(desc)
    return entries


def render_json(skills: Iterable[Skill] = ()) -> str:
    return json.dumps(index_entries(skills), indent=2) + "\n"


def render_markdown(skills: Iterable[Skill] = ()) -> str:
    items = index_entries(skills)
    lines = [
        "# Skills and Abilities",
        "",
        "Generated by `python -m household.skill_index --format md`. Do not edit by hand.",
        "",
        f"Spoken chat, speaker recognition, and privacy modes (`normal`, `private`, `off_the_record`) are in live household use as of {LIVE_USE_DATE} (from the README's \"What you can try today\").",
        "",
        f"> {HOSTED_MODEL_EGRESS_NOTE}",
        "",
        HOUSEHOLD_PROFILE_NOTE,
        "",
        CHAT_LLM_NOTE,
        "",
        "| Ability | Try saying | Decision model | Chat LLM | Who may by default | What leaves the house | Tested |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in items:
        examples = "; ".join(f'"{e}"' for e in item["examples"][:3])
        dm = "yes" if item["decision_model"] else "no"
        lines.append(f"| {item['title']} | {examples} | {dm} | {item['llm']} | {item['who_may']} | {item['leaves_house']} | {item['maturity']} |")
    lines.extend(["", "## Details", ""])
    for item in items:
        examples = "; ".join(f'"{e}"' for e in item["examples"][:3])
        dm = "yes" if item["decision_model"] else "no"
        lines.append(f"### {item['title']}")
        lines.append("")
        lines.append(item["summary"])
        lines.append("")
        lines.append(f"- **Try saying:** {examples}")
        lines.append(f"- **Decision model:** {dm}")
        lines.append(f"- **Chat LLM:** {item['llm']}")
        lines.append(f"- **Who may by default:** {item['who_may']}")
        lines.append(f"- **What leaves the house:** {item['leaves_house']}")
        lines.append(f"- **Tested:** {item['maturity']}")
        if item.get("note"):
            lines.append(f"- **Note:** {item['note']}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes

    ap = argparse.ArgumentParser(description="Print the skill and ability index as JSON or Markdown.")
    ap.add_argument("--format", choices=("json", "md"), default="json")
    ap.add_argument("--write", type=Path, default=None, help="Optional output file path.")
    args = ap.parse_args(argv)
    text = (render_markdown if args.format == "md" else render_json)(load_builtin_routes(BUILTIN_ROUTE_NAMES))
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
