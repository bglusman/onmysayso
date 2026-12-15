"""The route log summary and the labelling helpers."""

import json

import pytest

from ha_voice_shim import route_report as rr
from ha_voice_shim.routelog import FIELDS


def row(**kw):
    base = dict.fromkeys(FIELDS)
    base.update(ts="2026-12-14T10:00:00.000+00:00", text="x", decision="llm", result="ok", router_used="hosted",
                hosted_won=True, route_ms=100.0, total_ms=900.0, top_skill="timer", top_score=0.95, ambiguous=False)
    base.update(kw)
    return base


ROWS = [
    row(decision="skill", skill="timer", text="timer for 5 minutes", total_ms=150.0, skill_ms=1.0),
    row(decision="skill", skill="weather", text="what's the weather", total_ms=450.0),
    row(decision="llm", text="tell me a joke", top_score=0.4, llm_ms=2000.0, total_ms=2100.0, hosted_won=False,
        router_used="local"),
    row(decision="ambiguous", text="make it warmer", ambiguous=True, top_score=0.7, total_ms=1900.0),
    row(decision="llm", text="turn on the thermostat", skill_declined="ha_device: device thermostat is not a light",
        top_score=0.97, total_ms=1800.0),
    row(decision="skill", skill="ha_device", result="error", error="HaError", text="lights on", total_ms=300.0),
]


def test_summary_counts_rates_latency_and_errors():
    s = rr.summarize(ROWS)
    assert s["utterances"] == 6 and s["decisions"] == {"skill": 3, "llm": 2, "ambiguous": 1}
    assert s["skill_rate"] == 0.5 and s["llm_rate"] == 0.5
    assert s["hosted_win_rate"] == 0.833 and s["router_used"] == {"hosted": 5, "local": 1}
    assert s["latency_ms"]["total_ms"]["p50"] == 450.0 and s["latency_ms"]["total_ms"]["max"] == 2100.0
    assert s["errors"] == {"skill: HaError": 1} and s["skills_run"] == {"timer": 1, "weather": 1, "ha_device": 1}


def test_low_confidence_lists_ambiguous_declined_and_low_scores_worst_first():
    lc = rr.low_confidence(ROWS)
    assert [r["text"] for r in lc] == ["tell me a joke", "make it warmer", "turn on the thermostat"]
    assert "tell me a joke" in rr.render(ROWS)


def test_empty_log_summarizes_without_dividing_by_zero():
    assert rr.summarize([])["skill_rate"] is None and "utterances: 0" in rr.render([])


def test_load_skips_garbage_lines_and_filters_by_date(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(row(ts="2026-12-13T00:00:00")) + "\nnot json\n" + json.dumps(row(ts="2026-12-14T00:00:00")) + "\n")
    assert len(rr.load(p)) == 2 and len(rr.load(p, since="2026-12-14")) == 1


def test_label_template_dedupes_and_skips_off_the_record_rows():
    rows = ROWS + [row(decision="llm", text=None, top_score=0.1), row(decision="llm", text="tell me a joke", top_score=0.3)]
    tpl = rr.label_template(rows)
    assert [t["text"] for t in tpl] == ["tell me a joke", "make it warmer", "turn on the thermostat"]
    assert tpl[0]["kind"] == "" and tpl[0]["router_guess"]["top"] == "timer"


@pytest.fixture
def intents(tmp_path):
    p = tmp_path / "intents.jsonl"
    p.write_text(json.dumps({"id": 7, "text": "existing", "skill": None, "kind": "open", "params": {}, "split": "dev"}) + "\n")
    return p


def test_append_labeled_adds_validated_rows_with_the_next_ids(intents):
    new = rr.append_labeled([
        {"text": "turn on the thermostat", "skill": "ha_device", "kind": "skill", "params": {"action": "on", "device": "thermostat"}},
        {"text": "make it warmer", "skill": None, "kind": "ambiguous", "split": "test"},
        {"text": "existing", "skill": None, "kind": "open"},
    ], intents)
    assert [(r["id"], r["split"]) for r in new] == [(8, "dev"), (9, "test")]
    lines = [json.loads(x) for x in intents.read_text().splitlines()]
    assert len(lines) == 3 and lines[1]["skill"] == "ha_device" and lines[2]["params"] == {}


@pytest.mark.parametrize("bad", [
    {"text": "t", "skill": None, "kind": ""},                    # still unlabelled
    {"text": "t", "skill": "not_a_skill", "kind": "skill"},
    {"text": "t", "skill": "timer", "kind": "open"},
    {"text": "t", "skill": None, "kind": "skill"},
])
def test_append_labeled_rejects_bad_rows_before_writing_anything(intents, bad):
    before = intents.read_text()
    with pytest.raises(ValueError):
        rr.append_labeled([{"text": "ok", "skill": None, "kind": "open"}, bad], intents)
    assert intents.read_text() == before


def test_cli_summary_template_and_append(tmp_path, capsys, intents):
    log = tmp_path / "route.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    assert rr.main([str(log)]) == 0 and "low-confidence" in capsys.readouterr().out
    tpl = tmp_path / "todo.jsonl"
    assert rr.main([str(log), "--label-template", str(tpl)]) == 0
    rows = [json.loads(x) for x in tpl.read_text().splitlines()]
    for r in rows:
        r["kind"] = "open"
    tpl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert rr.main(["--append-labeled", str(tpl), "--intents", str(intents)]) == 0
    assert len(intents.read_text().splitlines()) == 1 + len(rows)
    assert rr.main([str(tmp_path / "missing.jsonl")]) == 1


def test_private_and_off_the_record_rows_are_never_offered_for_labelling():
    rows = [row(text="my secret", privacy_mode="private", top_score=0.1), row(text="shh", privacy_mode="off_the_record", top_score=0.1),
            row(text="tell me a joke", privacy_mode="normal", top_score=0.1)]
    assert [r["text"] for r in rr.low_confidence(rows)] == ["tell me a joke"]
    assert [t["text"] for t in rr.label_template(rows)] == ["tell me a joke"]
