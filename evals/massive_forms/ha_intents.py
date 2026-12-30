"""Static curated Home Assistant `intents` (CC-BY-4.0) English sentence sample & overlap checks.

Credit: Home Assistant `intents` (https://github.com/home-assistant/intents, CC-BY-4.0).
No raw repo files are vendored; this module defines a compact static curated sample of canonical English
examples and template counts across core household intents plus overlapping multi-skill phrasing cases
useful for testing skill offers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IntentSample:
    ha_intent: str
    sub_file: str
    pattern_count: int
    example: str
    expected_skills: tuple[str, ...]
    overlap_note: str = ""


# Canonical examples extracted from home-assistant/intents sentences/en/ (CC-BY-4.0, checked 2026-12-30).
HA_INTENT_SAMPLES: tuple[IntentSample, ...] = (
    IntentSample("HassGetWeather", "default.yaml", 1, "what is the weather like", ("weather",)),
    IntentSample(
        "HassLightSet",
        "area_brightness.yaml",
        13,
        "set the bedroom brightness to 50%",
        ("lights",),
    ),
    IntentSample(
        "HassLightSet",
        "area_color.yaml",
        3,
        "set the bedroom color to red",
        ("lights",),
    ),
    IntentSample(
        "HassMediaSearchAndPlay",
        "name_area.yaml",
        1,
        "play The Office on the TV in the kitchen",
        ("media",),
        overlap_note="TV/media target shares room area with lights/switches.",
    ),
    IntentSample(
        "HassStartTimer",
        "minutes_only.yaml",
        10,
        "timer for 5 minutes",
        ("timers",),
    ),
    IntentSample(
        "HassStartTimer",
        "name_minutes.yaml",
        5,
        "5 minutes timer named pizza",
        ("timers",),
    ),
    IntentSample(
        "HassTurnOn",
        "area_domain.yaml",
        21,
        "turn on the lights in the kitchen",
        ("lights", "home_assistant"),
        overlap_note="Overlaps specialized lights skill and generic HA turn-on.",
    ),
    IntentSample(
        "HassTurnOn",
        "area_domain.yaml",
        21,
        "turn on the fans in the kitchen",
        ("home_assistant",),
    ),
)

# Multi-skill / overlapping phrasing probes for dry-run offers.
OVERLAP_CASES: tuple[IntentSample, ...] = (
    IntentSample(
        "Overlap_LightsAndTimer",
        "synthetic",
        0,
        "turn on the kitchen lights for 10 minutes",
        ("lights", "timers"),
        overlap_note="Delayed/timed light control spans lights + timers.",
    ),
    IntentSample(
        "Overlap_MediaAndRoom",
        "synthetic",
        0,
        "play jazz in the living room",
        ("media", "lights"),
        overlap_note="Room-named request where area name collides with lights/speakers.",
    ),
    IntentSample(
        "Overlap_LightsAndHA",
        "synthetic",
        0,
        "dim the office lights to 30%",
        ("lights", "home_assistant"),
        overlap_note="Specialized lights skill should outrank generic HA tool.",
    ),
)


def summarize_ha_samples(samples: tuple[IntentSample, ...] = HA_INTENT_SAMPLES) -> dict[str, Any]:
    """Return aggregate counts for the HA intents sample and overlap probes."""
    by_skill: dict[str, int] = {}
    unique_patterns: dict[tuple[str, str], int] = {}
    for s in samples:
        key = (s.ha_intent, s.sub_file)
        if key in unique_patterns and unique_patterns[key] != s.pattern_count:
            raise ValueError(
                f"conflicting pattern_count for {key}: {unique_patterns[key]} vs {s.pattern_count}"
            )
        unique_patterns[key] = s.pattern_count
        for sk in s.expected_skills:
            by_skill[sk] = by_skill.get(sk, 0) + 1
    return {
        "source": "home-assistant/intents sentences/en (CC-BY-4.0)",
        "sample_count": len(samples),
        "unique_subfiles": len(unique_patterns),
        "total_patterns": sum(unique_patterns.values()),
        "overlap_case_count": len(OVERLAP_CASES),
        "samples_by_skill": dict(sorted(by_skill.items())),
    }
