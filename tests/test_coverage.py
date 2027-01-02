"""Tests keeping the 60-intent MASSIVE coverage table complete and split into four classes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from evals.coverage.report import summarize
from evals.coverage.table import BY_INTENT, COVERAGE, COVERAGE_DISCLAIMER, NOT_MEASURED
from evals.massive_forms.schema import SCENARIO_TO_GROUP
from onmysayso_tools.calendar_skill import CALENDAR_SKILL
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES
from onmysayso_tools.skill_index import ABILITY_BY_ID

ROOT = Path(__file__).resolve().parents[1]


def test_coverage_table_has_all_60_unique_intents_across_18_scenarios() -> None:
    intents = [r.intent for r in COVERAGE]
    assert len(intents) == 60
    assert len(set(intents)) == 60
    assert {r.kind for r in COVERAGE} == set(SCENARIO_TO_GROUP)


def test_every_row_points_to_valid_class_target_and_one_line_reason() -> None:
    for row in COVERAGE:
        assert row.note.strip() and "\n" not in row.note, f"{row.intent}: needs a one-line reason"
        if row.status == "own_skill":
            assert row.target in ABILITY_BY_ID or row.target in BUILTIN_ROUTE_NAMES, f"{row.intent}: unknown ability {row.target!r}"
            assert row.measured.strip(), f"{row.intent}: own_skill must name eval+number or 'not measured'"
        elif row.status == "chat_tool":
            assert row.target in ABILITY_BY_ID, f"{row.intent}: unknown ability {row.target!r}"
            assert row.measured == NOT_MEASURED, f"{row.intent}: chat_tool must be 'not measured'"
        elif row.status == "chat_only":
            assert row.target == "", f"{row.intent}: chat_only has no target tool"
        elif row.status == "not_yet":
            assert row.target.isdigit(), f"{row.intent}: expected numeric issue, got {row.target!r}"
        elif row.status == "not_planned":
            assert row.target == "", f"{row.intent}: not_planned has no target"
        else:
            raise AssertionError(f"unexpected status {row.status!r}")
    assert BY_INTENT["news_query"].status == "chat_tool"
    assert BY_INTENT["recommendation_events"].status == "chat_tool"
    assert BY_INTENT["iot_coffee"].status == "not_yet"
    assert BY_INTENT["play_podcasts"].status == "not_yet"
    assert BY_INTENT["transport_traffic"].status == "not_yet"
    assert BY_INTENT["qa_currency"].status == "chat_tool"
    assert "weather_eval.py" in BY_INTENT["weather_query"].measured


# What a built skill deliberately does not do, and may therefore still be "not built yet". Only while it changes nothing.
_NOT_DONE_BY_A_READ_ONLY_SKILL = {"calendar_set": CALENDAR_SKILL, "calendar_remove": CALENDAR_SKILL}


def test_the_table_does_not_say_of_a_skill_that_it_is_not_built() -> None:
    """A row was left saying "not built yet" in the change that built it."""
    built = {"alarm": "alarms", "weather": "weather", "datetime": "time"}
    for row in COVERAGE:
        if row.kind in built and row.target == built[row.kind]:
            assert row.status == "own_skill"
        reader = _NOT_DONE_BY_A_READ_ONLY_SKILL.get(row.intent)
        if reader is not None and not reader.changes:
            continue
        assert not (row.status == "not_yet" and any(row.kind in name for name in BUILTIN_ROUTE_NAMES)), row.intent


def test_report_cli_prints_four_classes_apart_without_served_sum(tmp_path: Path) -> None:
    sample = tmp_path / "sample.jsonl"
    rows = [
        {"intent": "weather_query"},
        {"intent": "weather_query"},
        {"intent": "news_query"},
        {"intent": "general_greet"},
        {"intent": "play_podcasts"},
        {"intent": "play_game"},
        {"intent": "social_post"},
    ]
    sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "evals.coverage.report", "--massive", str(sample)],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    assert COVERAGE_DISCLAIMER in out
    assert "Headline — own skill (rows): 3/7 (42.9%)" in out
    assert "with a measured skill: 2, not measured: 1" in out
    assert "chat tool (not measured)=1" in out
    assert "chat only=1" in out
    assert "not yet=1" in out
    assert "not planned=1" in out
    assert "served" not in out.lower()


def test_summarize_unweighted_matches_table_and_never_sums_classes() -> None:
    s = summarize()
    assert "overall" not in s
    assert s["headline"]["total"] == 60
    assert s["headline"]["own_skill"] == sum(1 for r in BY_INTENT.values() if r.status == "own_skill")
    assert sum(s["classes"].values()) == 60
    assert s["disclaimer"] == COVERAGE_DISCLAIMER
