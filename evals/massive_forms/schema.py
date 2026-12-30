"""Form definitions and MASSIVE en-US slot mapping."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SLOT_RE = re.compile(r"\[([a-z_]+)\s*:\s*([^\]]+)\]", re.I)


@dataclass(frozen=True)
class FieldSpec:
    name: str
    field_type: str  # "enum" | "color" | "number" | "duration" | "date" | "time" | "text"
    massive_slots: tuple[str, ...]
    required: bool = False


@dataclass(frozen=True)
class SkillForm:
    skill: str
    category: str
    intents: tuple[str, ...]
    fields: tuple[FieldSpec, ...]


SKILL_FORMS: tuple[SkillForm, ...] = (
    SkillForm(
        skill="lights",
        category="home",
        intents=("iot_hue_lighton", "iot_hue_lightoff", "iot_hue_lightdim", "iot_hue_lightup", "iot_hue_lightchange"),
        fields=(
            FieldSpec("place", "enum", ("house_place",)),
            FieldSpec("device", "enum", ("device_type",)),
            FieldSpec("color", "color", ("color_type",)),
            FieldSpec("amount", "number", ("change_amount",)),
        ),
    ),
    SkillForm(
        skill="media",
        category="media",
        intents=(
            "play_music",
            "play_radio",
            "play_audiobook",
            "play_podcasts",
            "audio_volume_up",
            "audio_volume_down",
            "audio_volume_mute",
            "audio_volume_other",
        ),
        fields=(
            FieldSpec("song", "text", ("song_name",)),
            FieldSpec("artist", "text", ("artist_name",)),
            FieldSpec("genre", "enum", ("music_genre",)),
            FieldSpec("station", "text", ("radio_name", "podcast_name", "audiobook_name")),
            FieldSpec("setting", "enum", ("player_setting",)),
            FieldSpec("amount", "number", ("change_amount",)),
        ),
    ),
    SkillForm(
        skill="alarm",
        category="time",
        intents=("alarm_set", "alarm_query", "alarm_remove"),
        fields=(
            FieldSpec("time", "time", ("time",)),
            FieldSpec("date", "date", ("date",)),
            FieldSpec("timeofday", "enum", ("timeofday",)),
            FieldSpec("label", "text", ("event_name",)),
        ),
    ),
    SkillForm(
        skill="weather",
        category="info",
        intents=("weather_query",),
        fields=(
            FieldSpec("condition", "enum", ("weather_descriptor",)),
            FieldSpec("date", "date", ("date",)),
            FieldSpec("place", "text", ("place_name",)),
            FieldSpec("timeofday", "enum", ("timeofday",)),
        ),
    ),
    SkillForm(
        skill="calendar",
        category="personal",
        intents=("calendar_set", "calendar_query", "calendar_remove"),
        fields=(
            FieldSpec("event", "text", ("event_name",)),
            FieldSpec("date", "date", ("date",)),
            FieldSpec("time", "time", ("time",)),
            FieldSpec("person", "text", ("person", "relation")),
        ),
    ),
)

INTENT_TO_SKILL: dict[str, SkillForm] = {
    intent: form for form in SKILL_FORMS for intent in form.intents
}

# Category grouping for MASSIVE intents (18 scenarios -> 6 top-level groups; largest group has 13 intents).
SCENARIO_TO_GROUP: dict[str, str] = {
    "iot": "home",
    "audio": "home",
    "play": "media",
    "music": "media",
    "alarm": "time",
    "datetime": "time",
    "calendar": "personal",
    "lists": "personal",
    "email": "personal",
    "social": "personal",
    "weather": "info",
    "news": "info",
    "qa": "info",
    "general": "info",
    "recommendation": "info",
    "cooking": "everyday",
    "takeaway": "everyday",
    "transport": "everyday",
}


def parse_massive_slots(annot_utt: str) -> dict[str, str]:
    """Extract ``{slot_name: normalized_text}`` from a MASSIVE ``annot_utt`` string (last occurrence wins)."""
    out: dict[str, str] = {}
    for m in _SLOT_RE.finditer(annot_utt):
        name = m.group(1).strip().lower()
        val = " ".join(m.group(2).strip().lower().split())
        if name and val:
            out[name] = val
    return out


def gold_form_fields(form: SkillForm, annot_utt: str) -> dict[str, str]:
    """Map a MASSIVE ``annot_utt`` onto the skill's declared form field names."""
    raw = parse_massive_slots(annot_utt)
    gold: dict[str, str] = {}
    for spec in form.fields:
        for slot_name in spec.massive_slots:
            if slot_name in raw:
                gold[spec.name] = raw[slot_name]
                break
    return gold


def load_massive(path: Path, *, split: str = "dev") -> list[dict[str, Any]]:
    """Load records for one MASSIVE partition (``train`` | ``dev`` | ``test``)."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("partition") == split:
                rows.append(row)
    return rows
