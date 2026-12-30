"""Offline tests for evals/massive_forms — zero network."""

from __future__ import annotations

import json
from pathlib import Path

from evals.massive_forms.code_filler import fill_code_alone, score_fields
from evals.massive_forms.grouped_router import analyze_flat_vs_grouped
from evals.massive_forms.run import evaluate_code_alone
from evals.massive_forms.schema import INTENT_TO_SKILL, gold_form_fields, load_massive, parse_massive_slots
from evals.massive_forms.slurp_asr import summarize_slurp


def test_parse_massive_slots_normalization_and_multispot_fallback(tmp_path: Path) -> None:
    annot = "Call [Person :  Alice ]  or [relation : mom] and [empty :   ]"
    raw = parse_massive_slots(annot)
    assert raw == {"person": "alice", "relation": "mom"}
    cal = INTENT_TO_SKILL["calendar_set"]
    assert gold_form_fields(cal, annot) == {"person": "alice"}

    p = tmp_path / "massive.jsonl"
    p.write_text(
        "\n".join(
            [
                "",
                json.dumps({"partition": "train", "intent": "alarm_set"}),
                json.dumps({"partition": "dev", "intent": "weather_query"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_massive(p, split="dev")
    assert len(rows) == 1
    assert rows[0]["intent"] == "weather_query"


def test_code_alone_all_five_skills_and_word_boundaries() -> None:
    lights = fill_code_alone(INTENT_TO_SKILL["iot_hue_lightchange"], "MAKE the Bedroom Lamp Warm White 50%")
    assert lights == {"place": "bedroom", "device": "lamp", "color": "warm white", "amount": "50%"}

    # Word boundaries: 'den' must not match 'garden', 'pop' must not match 'popular'.
    assert fill_code_alone(INTENT_TO_SKILL["iot_hue_lighton"], "turn on the garden") == {}
    assert fill_code_alone(INTENT_TO_SKILL["play_music"], "play something popular") == {}
    assert fill_code_alone(INTENT_TO_SKILL["play_music"], "shuffle jazz") == {"genre": "jazz", "setting": "shuffle"}

    assert fill_code_alone(INTENT_TO_SKILL["alarm_set"], "wake me at 7:30 am Friday morning") == {
        "time": "7:30 am",
        "date": "friday",
        "timeofday": "morning",
    }
    assert fill_code_alone(INTENT_TO_SKILL["weather_query"], "will it rain tomorrow evening") == {
        "condition": "rain",
        "date": "tomorrow",
        "timeofday": "evening",
    }
    assert fill_code_alone(INTENT_TO_SKILL["calendar_set"], "meeting Monday at 2 pm") == {
        "date": "monday",
        "time": "2 pm",
    }


def test_score_fields_exact_wrong_extra_and_empty() -> None:
    assert score_fields({}, {}) == {
        "exact": 1,
        "wrong": 0,
        "missed": 0,
        "extra": 0,
        "gold_fields": 0,
        "matched_fields": 0,
    }
    # Substring containment must NOT count as an exact match.
    assert score_fields({"place": "bedroom"}, {"place": "room"})["wrong"] == 1
    assert score_fields({"color": "warm white"}, {"color": "warm"})["exact"] == 0
    assert score_fields({"place": "kitchen"}, {"place": "kitchen", "device": "light"})["extra"] == 1
    assert score_fields({"place": "kitchen"}, {"place": "kitchen", "device": "light"})["exact"] == 0


def test_grouped_routing_exact_math() -> None:
    # Small input: no oversized groups -> avg_calls is exactly 2.00.
    small = {
        "iot": [f"iot_{i}" for i in range(6)],
        "play": [f"play_{i}" for i in range(5)],
    }
    plans_small = {p.strategy: p for p in analyze_flat_vs_grouped(small)}
    assert plans_small["flat"].max_options_per_call == 12
    assert plans_small["grouped_capped10"].avg_calls_per_turn == 2.0

    # 59 intents matching MASSIVE en-US: batched final round needs 9 + 1 = 10 options (not clamped to 8!).
    large = {
        "iot": [f"iot_{i}" for i in range(13)],
        "play": [f"play_{i}" for i in range(10)],
        "alarm": [f"alarm_{i}" for i in range(9)],
        "weather": [f"w_{i}" for i in range(9)],
        "calendar": [f"c_{i}" for i in range(9)],
        "cooking": [f"k_{i}" for i in range(9)],
    }
    plans = {p.strategy: p for p in analyze_flat_vs_grouped(large)}
    assert plans["flat"].max_options_per_call == 60
    assert plans["grouped_2round"].max_options_per_call == 14
    assert plans["grouped_capped10"].max_options_per_call == 10
    assert plans["grouped_capped10"].avg_calls_per_turn == round(2.0 + (23 / 59), 2)
    assert plans["batched_tournament_8"].max_options_per_call == 10
    assert plans["batched_tournament_8"].avg_calls_per_turn == 10.0


def test_evaluate_code_alone_and_slurp_buckets(tmp_path: Path) -> None:
    res = evaluate_code_alone(
        [
            {"intent": "alarm_set", "utt": "set alarm for 7 am", "annot_utt": "set alarm for [time : 7 am]"},
            {"intent": "unknown_intent", "utt": "hello", "annot_utt": "hello"},
        ]
    )
    assert res["rows"] == 1
    assert res["overall_exact_rate"] == 1.0
    assert evaluate_code_alone([])["overall_exact_rate"] == 0.0

    slurp = tmp_path / "slurp.jsonl"
    slurp.write_text(
        json.dumps(
            {
                "intent": "alarm_set",
                "sentence": "alarm 7 am",
                "sentence_annotation": "alarm [time : 7 am]",
                "recordings": [
                    {"wer": 0.0, "ent_wer": 0.0},
                    {"wer": 0.35, "ent_wer": 0.5},
                    {"wer": 0.36, "ent_wer": 0.0},
                    {"wer": None, "ent_wer": None},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    s = summarize_slurp(slurp)
    assert s["wer_buckets"]["clean_wer_0"]["recordings"] == 1
    assert s["wer_buckets"]["mild_wer_le_0.35"]["ent_err"] == 1
    assert s["wer_buckets"]["heavy_wer_gt_0.35"]["recordings"] == 1
    assert s["wer_buckets"]["unknown_wer"]["recordings"] == 1
