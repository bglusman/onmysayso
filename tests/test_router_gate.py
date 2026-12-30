"""Offline CI replay gate and unit tests for evals/router_gate."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import warnings
from pathlib import Path
from typing import Any

import pytest

from evals.router_gate.common import (
    DEFAULT_BASELINE,
    DEFAULT_RECORDING,
    MASSIVE_INTENT_TO_SKILL,
    MAX_RECORDING_BYTES,
    RECORD_COMMAND,
    SCORECARD_METHOD,
    ScriptedDecisionClient,
    build_registry,
    default_decision,
    expected_request_hash,
    gold_skill_for_intent,
    request_hash,
    served_massive_intents,
)
from evals.router_gate.record import main as record_main
from evals.router_gate.record import record_cases, sample_massive
from evals.router_gate.replay import (
    NOTE_COMMAND,
    STALE_WARNING,
    ReplaySummary,
    SourceStats,
    check_regression,
    check_staleness,
    format_report,
    load_baseline,
    load_recording,
    main as replay_main,
    replay_recording,
)
from evals.scorecard.producers import git_commit, produce_routing_accuracy
from evals.scorecard.schema import validate_result
import household.skill_router as skill_router
from household.skill_router import ROUTER_MODEL, SkillRouter
from household.skill_spec import NONE_OPTION, Skill, SkillRegistry
from onmysayso_voice.speakerid.access import Cap


# ------------------------------------------------------------------ Committed CI gate

MADE_UP_RECORDING = Path(__file__).parent / "data" / "router_gate_made_up.jsonl"
MADE_UP_BASELINE = Path(__file__).parent / "data" / "router_gate_made_up_baseline.json"


def _made_up() -> Path:
    """The made-up answers, always as if given to today's wording: they test the code's decisions, not a model."""
    out = Path(tempfile.mkdtemp()) / "made_up.jsonl"
    meta, *rows = [json.loads(ln) for ln in MADE_UP_RECORDING.read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = [x.name for x in build_registry().all()]  # a skill added since then got no part of these made-up answers
    now = [{**row, "model": skill_router.ROUTER_MODEL, "request_hash": expected_request_hash(row["text"]),
            "probs": {**dict.fromkeys(names, 0.0), **row["probs"]} if row.get("probs") else row.get("probs")} for row in rows]
    out.write_text("\n".join(json.dumps(x) for x in ({**meta, "model": skill_router.ROUTER_MODEL}, *now)) + "\n", encoding="utf-8")
    return out


def test_router_gate_replay_meets_baseline() -> None:
    """CI regression gate: fails when wrong starts rise or accuracy falls by >1 case vs baseline."""
    summary = replay_recording(DEFAULT_RECORDING)
    baseline = load_baseline(DEFAULT_BASELINE)
    ok, errors, warns = check_regression(summary, baseline)
    for w in warns:
        warnings.warn(w, UserWarning, stacklevel=1)
    assert ok, format_report(summary, baseline, errors=errors, warnings=warns)


def test_router_gate_made_up_meets_baseline() -> None:
    """Made-up fixture is replayed with the code's OWN default thresholds against its own baseline."""
    summary = replay_recording(_made_up())
    baseline = load_baseline(MADE_UP_BASELINE)
    assert summary.stale == 0
    ok, errors, warns = check_regression(summary, baseline)
    assert ok, format_report(summary, baseline, errors=errors, warnings=warns)


def test_router_gate_recording_not_too_stale() -> None:
    """A changed wording must be noted once; then there are 14 days to record again."""
    summary = replay_recording(DEFAULT_RECORDING)
    ok, errors, warns = check_staleness(summary)
    for w in warns:
        warnings.warn(w, UserWarning, stacklevel=1)
    assert ok, format_report(summary, errors=errors, warnings=warns)


def test_router_gate_recording_size_licence_and_intent_table() -> None:
    size = DEFAULT_RECORDING.stat().st_size
    assert 0 < size <= MAX_RECORDING_BYTES
    meta, rows = load_recording(DEFAULT_RECORDING)
    assert "CC BY 4.0" in str(meta.get("licence", ""))
    assert len(rows) > 0
    assert len(MASSIVE_INTENT_TO_SKILL) == 60
    reg_names = {s.name for s in build_registry().all()}
    for intent in served_massive_intents():
        assert MASSIVE_INTENT_TO_SKILL[intent] in reg_names, intent


# ------------------------------------------------------------------ Regression & staleness limits


def _summary(
    *,
    skill_n: int = 10,
    skill_hits: int = 9,
    none_n: int = 10,
    wrong_starts: int = 1,
    stale: int = 0,
    age_days: int = 0,
) -> ReplaySummary:
    n = skill_n + none_n
    return ReplaySummary(
        n=n,
        skill_n=skill_n,
        skill_hits=skill_hits,
        none_n=none_n,
        wrong_starts=wrong_starts,
        stale=stale,
        age_days=age_days,
        stale_since="2026-12-30" if stale else None,
        recorded_at="2026-12-30",
        model=ROUTER_MODEL,
        synthetic=True,
        cases_hash="a" * 16,
        by_source={"massive": SourceStats(n=n, skill_n=skill_n, skill_hits=skill_hits, none_n=none_n, wrong_starts=wrong_starts)},
        failures=(),
    )


def test_regression_tolerance_one_case_boundary() -> None:
    base = {"n": 20, "skill_n": 10, "skill_hits": 9, "none_n": 10, "wrong_starts": 1}
    # At/within 1-case tolerance on both watched metrics: passes.
    assert check_regression(_summary(skill_hits=9, wrong_starts=1), base)[0] is True
    assert check_regression(_summary(skill_hits=8, wrong_starts=2), base)[0] is True
    # Past 1-case tolerance on wrong starts (+2): fails.
    ok_ws, errs_ws, _ = check_regression(_summary(skill_hits=10, wrong_starts=3), base)
    assert ok_ws is False
    assert any("a skill started that should not" in e for e in errs_ws)
    # Past 1-case tolerance on skill hits (-2): fails even if wrong_starts improved (overall share unchanged!).
    ok_sh, errs_sh, _ = check_regression(_summary(skill_hits=7, wrong_starts=0), base)
    assert ok_sh is False
    assert any("asked for a skill and got it" in e for e in errs_sh)


def test_staleness_warning_and_limits_boundaries() -> None:
    base = {"n": 10, "skill_n": 5, "skill_hits": 4, "none_n": 5, "wrong_starts": 0}
    # When ALL rows are stale, regression check warns and does NOT fail.
    ok_reg, errs_reg, warns_reg = check_regression(_summary(skill_n=5, skill_hits=0, none_n=5, wrong_starts=5, stale=10, age_days=5), base)
    assert ok_reg is True
    assert errs_reg == []
    assert any(STALE_WARNING in w for w in warns_reg)

    # 0 stale never fails staleness, even after 60 days.
    assert check_staleness(_summary(skill_n=5, none_n=5, stale=0, age_days=60))[0] is True

    # 100% stale at 14 days (just at the 14-day limit) -> warns and passes (does NOT turn CI red at once).
    ok_edge, errs_edge, warns_edge = check_staleness(_summary(skill_n=5, none_n=5, stale=10, age_days=14))
    assert ok_edge is True
    assert errs_edge == []
    assert any(STALE_WARNING in w for w in warns_edge)

    # Past 14-day limit: stale at 15 days -> fails with the exact re-record command.
    ok_age, errs_age, _ = check_staleness(_summary(skill_n=5, none_n=5, stale=1, age_days=15))
    assert ok_age is False
    assert any("15 days" in e and RECORD_COMMAND in e for e in errs_age)


# ------------------------------------------------------------------ Real router thresholds, groups & staleness


def test_replay_threshold_changes_trip_regression_gate() -> None:
    baseline = load_baseline(MADE_UP_BASELINE)
    # Raising min_confidence flips near-threshold hits into misses -> skill hits fall > 1 case.
    hi_conf = replay_recording(
        _made_up(),
        router_factory=lambda c: SkillRouter(c, min_confidence=0.80),
    )
    ok_hi, errs_hi, _ = check_regression(hi_conf, baseline)
    assert ok_hi is False
    assert hi_conf.misses >= 2
    assert any("asked for a skill and got it" in e for e in errs_hi)

    # Lowering min_confidence flips tempting non-skill requests into wrong starts -> rises > 1 case.
    lo_conf = replay_recording(
        _made_up(),
        router_factory=lambda c: SkillRouter(c, min_confidence=0.55),
    )
    ok_lo, errs_lo, _ = check_regression(lo_conf, baseline)
    assert ok_lo is False
    assert lo_conf.wrong_starts >= 2
    assert any("a skill started that should not" in e for e in errs_lo)

    # Raising min_margin flips near-margin hits into misses -> skill hits fall > 1 case.
    hi_margin = replay_recording(
        _made_up(),
        router_factory=lambda c: SkillRouter(c, min_margin=0.65),
    )
    ok_m, errs_m, _ = check_regression(hi_margin, baseline)
    assert ok_m is False
    assert any("asked for a skill and got it" in e for e in errs_m)


def test_the_real_recording_notices_a_router_that_hardly_dares(tmp_path: Path) -> None:
    """The recorded model is nearly always sure, so only a large change shows there; small ones are the made-up recording's part."""
    baseline = load_baseline(DEFAULT_BASELINE)
    summary = replay_recording(DEFAULT_RECORDING, router_factory=lambda c: SkillRouter(c, min_confidence=0.999))
    assert summary.skill_hits < int(baseline["skill_hits"]) - 1

    # Also verify check_regression fails on the real probabilities when rows carry current request_hash.
    meta, rows = load_recording(DEFAULT_RECORDING)
    reg, dec = build_registry(), default_decision()
    fresh_copy = tmp_path / "fresh_real.jsonl"
    lines = [json.dumps({**meta, "model": skill_router.ROUTER_MODEL}, separators=(",", ":"))]
    for r in rows:
        stamped = {**r, "model": skill_router.ROUTER_MODEL, "request_hash": expected_request_hash(str(r["text"]), model=skill_router.ROUTER_MODEL, registry=reg, decision=dec)}
        lines.append(json.dumps(stamped, separators=(",", ":")))
    fresh_copy.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fresh_summary = replay_recording(fresh_copy, router_factory=lambda c: SkillRouter(c, min_confidence=0.999))
    ok, errors, _ = check_regression(fresh_summary, baseline)
    assert not ok and any("asked for a skill and got it" in e for e in errors)


def test_replay_prompt_or_option_change_warns_without_backoff_or_regression_fail(tmp_path: Path) -> None:
    baseline = load_baseline(DEFAULT_BASELINE)
    # Add a new skill so both request_hash and option key set differ from the recording.
    extra = Skill(
        name="extra_note",
        tool=None,
        description="Take a short spoken note.",
        examples=("take a note",),
        read_args=lambda _t: {},
        run=lambda _a, _c: None,  # type: ignore[arg-type]
        speak=lambda _r: "Noted.",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=False,
        allow_guest=True,
        allow_child=True,
    )
    changed_reg = SkillRegistry([*build_registry().all(), extra])
    assert expected_request_hash("turn on the kitchen light", registry=changed_reg) != expected_request_hash("turn on the kitchen light")

    summary_day0 = replay_recording(DEFAULT_RECORDING, registry=changed_reg, today=dt.date(2026, 12, 30))
    assert summary_day0.stale == summary_day0.n
    # Regression gate warns and does NOT fail on hash difference.
    ok_reg, errs_reg, warns_reg = check_regression(summary_day0, baseline)
    assert ok_reg is True and errs_reg == [] and any(STALE_WARNING in w for w in warns_reg)
    # Not noted yet: it fails and names both commands, whatever the age of the recording.
    for day in (dt.date(2026, 12, 30), dt.date(2027, 6, 1)):
        ok_stale, errs_stale, _ = check_staleness(replay_recording(DEFAULT_RECORDING, registry=changed_reg, today=day, stale_since_path=tmp_path / "none"))
        assert ok_stale is False and NOTE_COMMAND in errs_stale[0] and RECORD_COMMAND in errs_stale[0]


def test_replay_exercises_clash_groups_and_unsure_handling(tmp_path: Path) -> None:
    music = Skill(
        name="music_player",
        tool=None,
        description="Play music and songs.",
        examples=("play {title}",),
        read_args=lambda _t: {},
        run=lambda _a, _c: None,  # type: ignore[arg-type]
        speak=lambda _r: "Playing.",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=False,
        allow_guest=True,
        allow_child=True,
        kinds=("music", "song"),
    )
    book = Skill(
        name="book_player",
        tool=None,
        description="Play audiobooks and stories.",
        examples=("play {title}",),
        read_args=lambda _t: {},
        run=lambda _a, _c: None,  # type: ignore[arg-type]
        speak=lambda _r: "Reading.",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=False,
        allow_guest=True,
        allow_child=True,
        kinds=("audiobook", "book"),
    )
    reg = SkillRegistry([music, book])
    cases = [
        {"id": "grp-direct", "source": "own", "intent": None, "text": "play the audiobook dune", "expected": "book_player"},
        {"id": "grp-tie", "source": "own", "intent": None, "text": "play dune", "expected": NONE_OPTION},
        {"id": "grp-refuse", "source": "own", "intent": None, "text": "do not play music", "expected": NONE_OPTION},
    ]
    client = ScriptedDecisionClient(overrides={
        "play the audiobook dune": {"group_0": 0.92, "music_player": 0.03, "book_player": 0.03, "none": 0.02},
        "play dune": {"group_0": 0.90, "music_player": 0.04, "book_player": 0.04, "none": 0.02},
        "do not play music": {"group_0": 0.88, "music_player": 0.04, "book_player": 0.04, "none": 0.04},
    })
    rec = tmp_path / "grp.jsonl"
    record_cases(cases, client=client, model=ROUTER_MODEL, out_path=rec, registry=reg, synthetic=True, today="2026-12-30")

    # Without skill_order, "play dune" ties -> asks -> does not start a skill ("none").
    summary = replay_recording(rec, registry=reg, today=dt.date(2026, 12, 30))
    assert summary.stale == 0
    assert summary.correct == 3 and summary.wrong_starts == 0 and summary.misses == 0

    # With skill_order=("music_player",), "play dune" resolves to music_player (now a wrong start vs "none").
    ordered = replay_recording(rec, registry=reg, skill_order=("music_player",), today=dt.date(2026, 12, 30))
    assert ordered.wrong_starts == 1
    assert ordered.failures[0]["id"] == "grp-tie" and ordered.failures[0]["actual"] == "music_player"


# ------------------------------------------------------------------ Record sampling, resume, size & CLI


def test_sample_massive_seed_and_per_intent_cap(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for i in range(35):
        rows.append({"id": f"on-{i}", "partition": "test", "intent": "iot_hue_lighton", "utt": f"turn on room {i} light"})
        rows.append({"id": f"off-{i}", "partition": "test", "intent": "iot_hue_lightoff", "utt": f"turn off room {i} light"})
    # Train-partition row must be excluded when split='test'.
    rows.append({"id": "tr-1", "partition": "train", "intent": "iot_hue_lighton", "utt": "turn on train light"})
    for idx, intent in enumerate(("datetime_query", "iot_wemo_on", "transport_query", "play_music", "qa_factoid")):
        for j in range(10):
            rows.append({"id": f"n-{idx}-{j}", "partition": "test", "intent": intent, "utt": f"sample {intent} utterance {j}"})
    massive = tmp_path / "en-US.jsonl"
    massive.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s1 = sample_massive(massive, seed=42, per_served_intent=25, target_total=80, own_count=10, split="test")
    s2 = sample_massive(massive, seed=42, per_served_intent=25, target_total=80, own_count=10, split="test")
    s3 = sample_massive(massive, seed=99, per_served_intent=25, target_total=80, own_count=10, split="test")
    assert s1 == s2
    assert [r["id"] for r in s1] != [r["id"] for r in s3]
    assert len(s1) == 70
    assert sum(1 for r in s1 if r["intent"] == "iot_hue_lighton") == 25
    assert sum(1 for r in s1 if r["intent"] == "iot_hue_lightoff") == 25
    assert sum(1 for r in s1 if r["expected"] == "lights") == 50
    assert sum(1 for r in s1 if r["expected"] == NONE_OPTION) == 20
    assert all(r["id"] != "massive-iot_hue_lighton-tr-1" for r in s1)


def test_reminders_are_told_from_alarms_and_the_calendar() -> None:
    assert gold_skill_for_intent("alarm_set", "wake me at seven") == "alarms"
    assert gold_skill_for_intent("alarm_set", "Remind me to call at seven") == "reminders"
    assert gold_skill_for_intent("calendar_set", "remind me about the dentist") == "reminders"
    assert gold_skill_for_intent("calendar_set", "add the dentist to my calendar") == NONE_OPTION
    assert gold_skill_for_intent("qa_factoid", "who said remind me") == NONE_OPTION


def test_record_resumable_and_enforces_size_limit(tmp_path: Path) -> None:
    cases = [
        {"id": "c1", "source": "own", "intent": None, "text": "turn on the kitchen light", "expected": "lights"},
        {"id": "c2", "source": "own", "intent": None, "text": "set a timer for five minutes", "expected": "timer_set"},
        {"id": "c3", "source": "own", "intent": None, "text": "why is the sky blue", "expected": NONE_OPTION},
    ]
    out = tmp_path / "rec.jsonl"
    c_first = ScriptedDecisionClient()
    w1, s1 = record_cases(cases[:2], client=c_first, model="scripted-v1", out_path=out, synthetic=True, today="2026-12-30")
    assert (w1, s1, c_first.calls) == (2, 0, 2)

    # Resume with all 3 cases: only the 1 missing case is sent to the client.
    c_resume = ScriptedDecisionClient()
    w2, s2 = record_cases(cases, client=c_resume, model="scripted-v1", out_path=out, synthetic=True, today="2026-12-30")
    assert (w2, s2, c_resume.calls) == (1, 2, 1)
    _, loaded = load_recording(out)
    assert [r["id"] for r in loaded] == ["c1", "c2", "c3"]

    # Size limit boundary: exact size passes, 1 byte smaller fails.
    exact = out.stat().st_size
    record_cases(cases, client=ScriptedDecisionClient(), model="scripted-v1", out_path=out, synthetic=True, today="2026-12-30", max_bytes=exact)
    with pytest.raises(ValueError, match="exceeding"):
        record_cases(cases, client=ScriptedDecisionClient(), model="scripted-v1", out_path=out, synthetic=True, today="2026-12-30", max_bytes=exact - 1)


def test_record_replay_cli_and_scorecard_producer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    massive = tmp_path / "m.jsonl"
    massive.write_text(
        "\n".join([
            json.dumps({"id": "1", "partition": "test", "intent": "iot_hue_lighton", "utt": "turn on the porch light"}),
            json.dumps({"id": "2", "partition": "test", "intent": "datetime_query", "utt": "what day is it"}),
        ]) + "\n",
        encoding="utf-8",
    )
    own = tmp_path / "own.jsonl"
    own.write_text(json.dumps({"id": "o1", "text": "set a timer for three minutes", "expected": "timer_set"}) + "\n", encoding="utf-8")
    rec = tmp_path / "rec.jsonl"
    base = tmp_path / "base.json"

    assert record_main([
        "--massive", str(massive), "--own-cases", str(own),
        "--out", str(rec), "--baseline", str(base), "--backend", "scripted", "--force",
    ]) == 0
    assert replay_main(["--recording", str(rec), "--baseline", str(base), "--check-stale"]) == 0
    out_text = capsys.readouterr().out
    # MASSIVE unseen split is reported before own cases.
    assert out_text.index("massive") < out_text.index("own")

    res = produce_routing_accuracy(date="2027-01-05", commit=git_commit(), recording=rec)
    assert res.metric == "routing_accuracy"
    assert res.method == SCORECARD_METHOD
    assert res.n == 2 and res.value == 1.0
    assert res.cases_hash is not None and len(res.cases_hash) == 16
    assert res.parts == {
        "cases": 3,
        "own_cases": 1,
        "skill_cases": 2,
        "skill_hits": 2,
        "none_cases": 1,
        "wrong_starts": 0,
        "misses": 0,
        "stale": 0,
    }
    validate_result(res.to_dict())


# ------------------------------------------------------------------ Review-fault regression tests


def test_replay_runs_through_run_routed_skill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 1: replay must execute household.skill_router.run_routed_skill itself, not a copy."""
    # Break A: run_routed_skill returns nothing -> 0 skill hits -> gate fails.
    monkeypatch.setattr(skill_router, "run_routed_skill", lambda *_a, **_kw: None)
    nothing = replay_recording(_made_up())
    assert nothing.skill_hits == 0
    ok_none, errs_none, _ = check_regression(nothing, load_baseline(MADE_UP_BASELINE))
    assert ok_none is False
    assert any("asked for a skill and got it" in e for e in errs_none)

    # Break B: run_routed_skill always runs the first registered skill -> wrong starts & misses -> gate fails.
    def _always_first(_cmd: str, **kw: Any) -> str:
        first = kw["registry"].all()[0]
        first.run({}, kw["ctx"])
        return "ok"

    monkeypatch.setattr(skill_router, "run_routed_skill", _always_first)
    first_only = replay_recording(_made_up())
    assert first_only.wrong_starts == first_only.none_n
    ok_first, errs_first, _ = check_regression(first_only, load_baseline(MADE_UP_BASELINE))
    assert ok_first is False
    assert any("a skill started that should not" in e for e in errs_first)


def test_model_and_request_settings_belong_to_recording_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fault 3: changing ROUTER_MODEL or request payload marks ALL rows stale (including compound)."""
    cases = [
        {"id": "c1", "source": "own", "intent": None, "text": "turn on the kitchen light", "expected": "lights"},
        {"id": "c2", "source": "own", "intent": None, "text": "turn on the kitchen light and then set a five minute timer", "expected": NONE_OPTION},
    ]
    rec = tmp_path / "rec.jsonl"
    record_cases(cases, client=ScriptedDecisionClient(), model=ROUTER_MODEL, out_path=rec, synthetic=True, today="2026-12-30")
    assert replay_recording(rec, today=dt.date(2026, 12, 30)).stale == 0

    # Changing ROUTER_MODEL makes EVERY row stale, including compound rows that didn't call the model.
    monkeypatch.setattr(skill_router, "ROUTER_MODEL", "different-decision-model")
    other = replay_recording(rec, today=dt.date(2026, 12, 30))
    assert other.stale == other.n == 2

    # Per-row request_hash changes on option order, utterance text, extra state field, instructions, or model.
    h0 = request_hash("m1", '{"utterance":"hi"}', "inst", {"a": "one", "b": "two"})
    assert request_hash("m1", '{"utterance":"hi"}', "inst", {"b": "two", "a": "one"}) != h0
    assert request_hash("m1", '{"utterance":"bye"}', "inst", {"a": "one", "b": "two"}) != h0
    assert request_hash("m1", '{"utterance":"hi","room":"kitchen"}', "inst", {"a": "one", "b": "two"}) != h0
    assert request_hash("m2", '{"utterance":"hi"}', "inst", {"a": "one", "b": "two"}) != h0


def test_stale_grace_14_days_note_stale_and_partial_baseline_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """14 days from the note, whatever the age of the recording; a second note gives no more; fresh rows are still checked."""
    cases = [
        {"id": "s1", "source": "own", "intent": None, "text": "turn on the kitchen light", "expected": "lights"},
        {"id": "s2", "source": "own", "intent": None, "text": "dim the office lamp to thirty percent", "expected": "lights"},
        {"id": "s3", "source": "own", "intent": None, "text": "make the den spots warmer", "expected": "lights"},
        {"id": "n1", "source": "own", "intent": None, "text": "wake me up at seven tomorrow morning", "expected": NONE_OPTION},
        {"id": "n2", "source": "own", "intent": None, "text": "set an alarm for six thirty", "expected": NONE_OPTION},
    ]
    rec = tmp_path / "rec.jsonl"
    base_path = tmp_path / "base.json"
    stale_file = tmp_path / "stale_since.json"
    record_cases(cases, client=ScriptedDecisionClient(), model=ROUTER_MODEL, out_path=rec, synthetic=True, today="2026-12-01")
    base = replay_recording(rec, today=dt.date(2026, 12, 1)).to_baseline_dict(licence="test")
    base_path.write_text(json.dumps(base), encoding="utf-8")

    # A wording change makes everything stale: it fails until it is noted.
    monkeypatch.setattr(skill_router, "INSTRUCTIONS", skill_router.INSTRUCTIONS + " Extra wording.")
    s_no_note = replay_recording(rec, today=dt.date(2026, 12, 30), stale_since_path=stale_file)
    assert s_no_note.stale == 5
    ok_old, errs_old, _ = check_staleness(s_no_note)
    assert ok_old is False
    assert any(RECORD_COMMAND in e for e in errs_old)

    # --note-stale writes stale_since.json with today's date -> warns and passes for 14 days, fails on day 15.
    assert replay_main([
        "--recording", str(rec), "--baseline", str(base_path),
        "--stale-since", str(stale_file), "--date", "2026-12-30", "--note-stale",
    ]) == 0
    assert stale_file.is_file()
    assert replay_main(["--recording", str(rec), "--baseline", str(base_path), "--stale-since", str(stale_file), "--date", "2027-01-10", "--note-stale"]) == 0
    assert json.loads(stale_file.read_text())["since"] == "2026-12-30"

    s_day14 = replay_recording(rec, today=dt.date(2027, 1, 13), stale_since_path=stale_file)
    ok_14, errs_14, warns_14 = check_staleness(s_day14)
    assert ok_14 is True and errs_14 == [] and warns_14
    ok_reg14, _, _ = check_regression(s_day14, base)
    assert ok_reg14 is True

    s_day15 = replay_recording(rec, today=dt.date(2027, 1, 14), stale_since_path=stale_file)
    ok_15, errs_15, _ = check_staleness(s_day15)
    assert ok_15 is False
    assert any(RECORD_COMMAND in e for e in errs_15)

    # Partial staleness: restore INSTRUCTIONS, make ONLY s1 stale; fresh rows (s2, s3, n1, n2) are still checked!
    monkeypatch.undo()
    lines = rec.read_text(encoding="utf-8").splitlines()
    edited = []
    for ln in lines:
        obj = json.loads(ln)
        if obj.get("id") == "s1":
            obj["request_hash"] = "0" * 16
        edited.append(json.dumps(obj, separators=(",", ":")))
    rec.write_text("\n".join(edited) + "\n", encoding="utf-8")

    # Without regression on the 4 fresh rows: passes with warning.
    s_part_ok = replay_recording(rec, today=dt.date(2026, 12, 1))
    assert s_part_ok.stale == 1
    ok_p, errs_p, warns_p = check_regression(s_part_ok, base)
    assert ok_p is True and errs_p == [] and warns_p

    # With a regression on the 4 fresh rows (min_confidence=0.55 flips n1 and n2 to wrong starts): FAILS!
    s_part_bad = replay_recording(rec, router_factory=lambda c: SkillRouter(c, min_confidence=0.55), today=dt.date(2026, 12, 1))
    assert s_part_bad.stale == 1
    ok_pb, errs_pb, _ = check_regression(s_part_bad, base)
    assert ok_pb is False
    assert any("a skill started that should not" in e for e in errs_pb)


def test_record_without_flags_refreshes_missing_and_stale_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fault 4: record.py without flags records exactly missing + stale rows, replaces in place, idempotent."""
    rec = tmp_path / "recording.jsonl"
    base = tmp_path / "baseline.json"
    own = tmp_path / "own_cases.jsonl"
    own.write_text(
        json.dumps({"id": "own-1", "text": "set a timer for five minutes", "expected": "timer_set"}) + "\n",
        encoding="utf-8",
    )
    init_cases = [
        {"id": "massive-iot_hue_lighton-1", "source": "massive", "intent": "iot_hue_lighton", "text": "turn on the porch light", "expected": "lights"},
        {"id": "massive-weather_query-2", "source": "massive", "intent": "weather_query", "text": "will it rain today", "expected": NONE_OPTION},
        {"id": "own-1", "source": "own", "intent": None, "text": "set a timer for five minutes", "expected": "timer_set"},
    ]
    record_cases(init_cases, client=ScriptedDecisionClient(), model=ROUTER_MODEL, out_path=rec, synthetic=True, today="2026-12-30")

    # Mark 1 massive row stale and add 1 new own case.
    rows_raw = [json.loads(ln) for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows_raw:
        if r.get("id") == "massive-iot_hue_lighton-1":
            r["request_hash"] = "0" * 16
    rec.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows_raw) + "\n", encoding="utf-8")
    own.write_text(
        "\n".join([
            json.dumps({"id": "own-1", "text": "set a timer for five minutes", "expected": "timer_set"}),
            json.dumps({"id": "own-2", "text": "cancel all timers", "expected": "timer_cancel"}),
        ]) + "\n",
        encoding="utf-8",
    )

    import evals.router_gate.record as rec_mod

    monkeypatch.setattr(rec_mod, "DEFAULT_RECORDING", rec)
    monkeypatch.setattr(rec_mod, "DEFAULT_BASELINE", base)
    monkeypatch.setattr(rec_mod, "DEFAULT_OWN_CASES", own)

    client1 = ScriptedDecisionClient()
    monkeypatch.setattr(rec_mod, "make_client", lambda *_a, **_kw: (client1, ROUTER_MODEL, True))
    # Run record.main with ZERO flags!
    assert record_main([]) == 0
    # Exactly 2 calls: 1 stale massive row + 1 missing own case.
    assert client1.calls == 2
    lines1 = [ln for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Replaced in place: 1 meta + 4 case rows = 5 lines (no duplicates!).
    assert len(lines1) == 5
    assert rec.stat().st_size <= MAX_RECORDING_BYTES
    assert replay_recording(rec).stale == 0

    # Running a second time without flags makes 0 calls and leaves file unchanged.
    client2 = ScriptedDecisionClient()
    monkeypatch.setattr(rec_mod, "make_client", lambda *_a, **_kw: (client2, ROUTER_MODEL, True))
    before = rec.read_text(encoding="utf-8")
    assert record_main([]) == 0
    assert client2.calls == 0
    assert rec.read_text(encoding="utf-8") == before


def test_honest_reporting_scorecard_and_readme() -> None:
    """Fault 5 & 6: honest output, scorecard value is skill_hits/skill_n (n=233), README links licence & MASSIVE."""
    summary = replay_recording(DEFAULT_RECORDING)
    report = format_report(summary, load_baseline(DEFAULT_BASELINE))
    assert "42" in report and "267" in report and "53.4%" in report
    assert "asked for a skill and got it" in report and "210/233" in report and "90.1%" in report
    assert "a skill started that should not" in report and "0/267" in report

    res = produce_routing_accuracy(date="2027-01-05", commit=git_commit())
    assert res.n == 233
    assert res.value == round(210 / 233, 4)
    assert "42" in res.limits and "267" in res.limits and "53.4%" in res.limits
    assert "210" in res.limits and "233" in res.limits and "0" in res.limits
    validate_result(res.to_dict())

    readme = (Path(__file__).resolve().parents[1] / "evals" / "router_gate" / "README.md").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by/4.0/" in readme
    assert "https://github.com/alexa/massive" in readme
    assert "42" in readme and "267" in readme and "53.4" in readme
    assert "210" in readme and "233" in readme and "90.1" in readme and "0 of 267" in readme
