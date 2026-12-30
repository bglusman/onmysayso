"""Offline tests for the HA intents (CC-BY-4.0) sample & overlap cases."""

from __future__ import annotations

import pytest

from evals.massive_forms.ha_intents import (
    HA_INTENT_SAMPLES,
    OVERLAP_CASES,
    IntentSample,
    summarize_ha_samples,
)


def test_ha_intent_samples_non_empty_and_unique_examples() -> None:
    assert len(HA_INTENT_SAMPLES) == 8
    examples = [s.example.strip() for s in HA_INTENT_SAMPLES]
    assert all(examples)
    assert len(examples) == len(set(examples))
    for s in HA_INTENT_SAMPLES:
        assert s.ha_intent.startswith("Hass") and len(s.ha_intent) > len("Hass")
        assert s.sub_file.strip()
        assert s.pattern_count > 0
        assert len(s.expected_skills) >= 1
        assert all(sk.strip() for sk in s.expected_skills)


def test_overlap_cases_cover_multiple_skills() -> None:
    assert len(OVERLAP_CASES) == 3
    examples = [case.example.strip() for case in OVERLAP_CASES]
    assert all(examples)
    assert len(examples) == len(set(examples))
    for case in OVERLAP_CASES:
        assert len(set(case.expected_skills)) >= 2
        assert all(sk.strip() for sk in case.expected_skills)
        assert case.overlap_note.strip()


def test_summarize_ha_samples_counts_unique_subfiles() -> None:
    summary = summarize_ha_samples()
    assert summary["source"] == "home-assistant/intents sentences/en (CC-BY-4.0)"
    # HassTurnOn/area_domain.yaml appears twice (lights & fans), so unique_subfiles == len - 1.
    assert summary["sample_count"] == len(HA_INTENT_SAMPLES)
    assert summary["unique_subfiles"] == len(HA_INTENT_SAMPLES) - 1
    assert summary["total_patterns"] == 54
    assert summary["overlap_case_count"] == len(OVERLAP_CASES)
    expected_by_skill = {
        "home_assistant": 2,
        "lights": 3,
        "media": 1,
        "timers": 2,
        "weather": 1,
    }
    assert summary["samples_by_skill"] == expected_by_skill
    assert list(summary["samples_by_skill"].keys()) == sorted(expected_by_skill.keys())


def test_summarize_ha_samples_rejects_conflicting_pattern_count() -> None:
    conflicting = (
        IntentSample("HassTurnOn", "area_domain.yaml", 21, "turn on lights", ("lights",)),
        IntentSample("HassTurnOn", "area_domain.yaml", 99, "turn on fans", ("home_assistant",)),
    )
    with pytest.raises(ValueError, match="conflicting pattern_count"):
        summarize_ha_samples(conflicting)
