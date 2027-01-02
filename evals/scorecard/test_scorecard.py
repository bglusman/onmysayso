"""Tests for evals/scorecard schema, privacy checks, comparison, CLI, and real JUnit XML producers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from evals.scorecard.__main__ import main as cli_main
from evals.scorecard.compare import (
    build_rows,
    compare_change,
    format_markdown,
    format_terminal,
    poisson_rate_interval,
    wilson_interval,
)
from evals.scorecard.producers import (
    HOMONYM_TEST,
    SCENES_TEST,
    CaseOutcome,
    git_commit,
    parse_junit,
    produce_all,
    produce_false_refusals,
    produce_routing_accuracy,
    produce_scenes,
)
from evals.scorecard.schema import (
    BASELINE_DATE,
    DEFAULT_DIR,
    MAX_TEXT_LEN,
    METRICS,
    METRIC_ORDER,
    REPO_ROOT,
    Result,
    ScorecardError,
    load_dir,
    load_file,
    validate_result,
    write_result,
)

HEAD = git_commit()
HASH_A = "a" * 16
HASH_B = "b" * 16


def _valid(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "metric": "false_refusal_rate",
        "value": 0.0,
        "unit": "rate",
        "better": "lower",
        "n": 8,
        "method": "homonym-pytest-v1",
        "limits": "Small homonym corpus only with no live speech.",
        "source": "tests/test_household_contracts.py",
        "commit": HEAD,
        "date": "2027-01-05",
        "cases_hash": HASH_A,
    }
    base.update(overrides)
    return base


# ------------------------------------------------------------------ Baseline files


def roadmap_at(commit: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{commit}:docs/ROADMAP.md"], cwd=Path(__file__).resolve().parents[2], capture_output=True, check=False).returncode == 0


def test_committed_baseline_matches_roadmap_and_cites_real_commit() -> None:
    by_date = load_dir(REPO_ROOT / DEFAULT_DIR)
    assert BASELINE_DATE in by_date
    base = by_date[BASELINE_DATE]
    assert set(base) == set(METRIC_ORDER)
    # Rows where docs/ROADMAP.md section 1 has no single headline must be null.
    for metric in ("first_audio_s", "false_wake_per_hour", "missed_request_rate", "routing_accuracy", "task_completion", "conversation_survives", "hosted_only_share"):
        assert base[metric].value is None, metric
    assert base["first_audio_s"].parts == {"living_bedroom_s": 2.5, "office_s": 2.9, "turns_approx": 200}
    assert base["false_wake_per_hour"].stage == "wake_stage"
    assert base["false_wake_per_hour"].parts == {"wake_wakes": 1, "wake_s": 599, "addressed_caught": 113, "addressed_total": 120, "addressed_cutoff": 0.85}
    assert base["missed_request_rate"].parts == {"addressed_ignored_count": 4, "addressed_total": 120, "addressed_cutoff": 0.85, "synthetic_noise_clips": 8}
    assert base["routing_accuracy"].parts == {"requests_per_model": 452}
    assert base["false_refusal_rate"].value == 0.0
    assert base["false_refusal_rate"].n == 8
    for res in base.values():
        assert res.method == "roadmap-v1"
        assert roadmap_at(res.commit), res.commit  # the numbers come from the roadmap as it was then


# ------------------------------------------------------------------ Schema & validation


def test_text_length_boundary_300_allowed_301_refused() -> None:
    ok_limits = "x" * MAX_TEXT_LEN
    res = validate_result(_valid(limits=ok_limits))
    assert len(res.limits) == MAX_TEXT_LEN
    with pytest.raises(ScorecardError, match="300 characters"):
        validate_result(_valid(limits="x" * (MAX_TEXT_LEN + 1)), source_name="boundary.json")


@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        (_valid(metric="unknown_metric"), "unknown metric"),
        ({k: v for k, v in _valid().items() if k != "limits"}, "missing required field"),
        ({k: v for k, v in _valid().items() if k != "method"}, "missing required field"),
        (_valid(limits="   "), "must not be empty"),
        (_valid(extra_key=1), "unknown field"),
        (_valid(unit="ms"), "expects unit='rate'"),
        (_valid(metric="first_audio_s", unit="ms", better="lower", value=2400.0, n=200), "expects unit='s'"),
        (_valid(better="higher"), "expects better='lower'"),
        (_valid(n=0, value=1.0), "requires n > 0"),
        (_valid(n=-1), "non-negative"),
        (_valid(n=True), "non-negative"),
        (_valid(value=1.01), "out of range"),
        (_valid(value=-0.1), "out of range"),
        (_valid(value=True), "finite number or null"),
        (_valid(method="no-version"), "method"),
        (_valid(cases_hash="not-hex"), "cases_hash"),
        (_valid(metric="missed_request_rate", value=0.03, n=120, stage=None), "single stage"),
        (_valid(metric="missed_request_rate", value=0.03, n=120, stage="combined"), "unknown stage"),
        (_valid(stage="wake_stage"), "unknown stage"),
        (_valid(date="2026-13-40"), "invalid calendar date"),
        (_valid(date="12/29/2026"), "YYYY-MM-DD"),
        (_valid(parts=None), "must be an object"),
        (_valid(parts={"made_up_part": 1}), "unknown part"),
        (_valid(parts={"cases": "bad"}), "must be a finite number"),
        (_valid(parts={"cases": True}), "must be a finite number"),
        (_valid(metric="task_completion", better="higher", value=1.0, n=1, parts={"family": 1}), "unknown part"),
        (_valid(metric="hosted_only_share", better="higher", value=0.75, n=4, parts={"solo": 1.0}), "unknown part"),
        (_valid(metric="task_completion", better="higher", value=1.0, n=1, parts={"family_passed": 1}), "provided together"),
        (_valid(metric="task_completion", better="higher", value=1.0, n=1, parts={"family_passed": 2, "family_total": 1}), "between 0 and"),
        (_valid(metric="task_completion", better="higher", value=1.0, n=1, parts={"family_passed": 0.5, "family_total": 1}), "whole number"),
        (_valid(value=0.5, n=8, parts={"false_refusals": 1, "cases": 8}), "does not match"),
        (_valid(value=0.12, n=8, parts={"false_refusals": 1, "cases": 8}), "does not match"),
        (_valid(value=0.5, n=8, parts={"false_refusals": 9, "cases": 8}), "between 0 and"),
        (_valid(metric="hosted_only_share", better="higher", value=0.9, n=20, parts={"tasks_passed": 10, "tasks_total": 20}), "does not match"),
        (_valid(metric="missed_request_rate", value=0.5, n=120, stage="addressed_ignored", parts={"addressed_ignored_count": 4, "addressed_total": 120}), "does not match"),
        (_valid(metric="missed_request_rate", value=0.5, n=10, stage="missed_wake", parts={"missed_wake_count": 1, "missed_wake_clips": 10}), "does not match"),
        (_valid(metric="missed_request_rate", value=0.5, n=10, stage="cut_off", parts={"cut_off_count": 1, "cut_off_total": 10}), "does not match"),
        (_valid(metric="first_audio_s", unit="s", better="lower", value=2.5, n=100, parts={"ci_low": 2.0}), "provided together"),
        (_valid(metric="first_audio_s", unit="s", better="lower", value=2.5, n=100, parts={"ci_low": 2.6, "ci_high": 3.0}), "invalid interval"),
    ],
)
def test_validation_rejects_invalid_records(bad: dict[str, Any], pattern: str) -> None:
    with pytest.raises(ScorecardError, match=f"bad\\.json.*{pattern}"):
        validate_result(bad, source_name="bad.json")


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("limits", "First sentence. Second sentence.", "one sentence"),
        ("limits", "Line one\nline two", "one sentence"),
        ("limits", "Someone said yes yesterday.", "limits"),  # baseline sanity handled below
        ("limits", "Quoted 'words' are not allowed.", "quotation marks"),
        ("limits", 'Quoted "words" are not allowed.', "quotation marks"),
        ("limits", "Smart \u201cquotes\u201d are not allowed.", "quotation marks"),
        ("limits", "Clip stored at /Users/me/private/clip.wav", "absolute paths"),
        ("limits", "Clip stored at ~/private/clip.wav", "absolute paths"),
        ("limits", "Recorded at 12 Elm Street yesterday.", "street addresses"),
        ("limits", "Recorded at 44 Main Ave.", "street addresses"),
        ("limits", "Contact user@example.com for details.", "URLs, emails, or IP"),
        ("limits", "Uploaded to https://example.com/report", "URLs, emails, or IP"),
        ("limits", "Host was 10.20.30.40 today.", "URLs, emails, or IP"),
        ("source", "/Users/me/private/clip.wav", "repo path, repo command"),
        ("source", "unit-test", "does not exist"),
        ("source", "nonexistent/path.py", "does not exist"),
        ("source", "../outside.py", "inside the repository"),
        ("source", "python -m evals.scorecard; rm -rf x", "disallowed syntax"),
        ("source", "python -m evals.scorecard /abs/path", "disallowed syntax"),
        ("commit", "not-a-hash", "hex commit hash"),
        ("commit", "unknown", "hex commit hash"),
        ("commit", "deadbeef0000", "does not exist in git"),
    ],
)
def test_privacy_and_provenance_checks(field: str, value: str, pattern: str) -> None:
    if field == "limits" and value == "Someone said yes yesterday.":
        res = validate_result(_valid(**{field: value}))
        assert res.limits == value
        return
    with pytest.raises(ScorecardError, match=pattern):
        validate_result(_valid(**{field: value}), source_name="bad.json")


def test_allowed_source_forms() -> None:
    assert validate_result(_valid(source="#1")).source == "#1"
    assert validate_result(_valid(source="tests/test_household_contracts.py")).source == "tests/test_household_contracts.py"
    assert validate_result(_valid(source=HOMONYM_TEST)).source == HOMONYM_TEST
    assert validate_result(_valid(source="python -m evals.scorecard produce --only false_refusal_rate")).source.startswith("python -m evals.")


def test_privacy_scan_blocks_household_name_without_leaking_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "Zorblatt")
    with pytest.raises(ScorecardError) as exc:
        validate_result(_valid(limits="Zorblatt spoke during the test."), source_name="bad.json")
    assert "privacy_scan flagged name" in str(exc.value)
    assert "Zorblatt" not in str(exc.value)

    with pytest.raises(ScorecardError) as exc2:
        validate_result(_valid(source="python -m evals.scorecard --note Zorblatt"), source_name="bad.json")
    assert "privacy_scan flagged name" in str(exc2.value)
    assert "Zorblatt" not in str(exc2.value)

    for bad_method in ("zorblatt-kitchen-v1", "kitchen_zorblatt-v1", "kitchen_zorblatt_v1", "pre-zorblatt_post-v1"):
        with pytest.raises(ScorecardError) as exc3:
            validate_result(_valid(method=bad_method), source_name="bad.json")
        assert "privacy_scan flagged name" in str(exc3.value)
        assert "Zorblatt" not in str(exc3.value)
        assert "zorblatt" not in str(exc3.value)


def test_cli_add_rejects_household_name_in_method(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "Zorblatt")
    rc = cli_main([
        "add", "--dir", str(tmp_path), "--metric", "false_refusal_rate", "--value", "0.0",
        "--n", "8", "--method", "zorblatt-kitchen-v1", "--date", "2027-01-05",
        "--limits", "Synthetic check only.", "--source", "#1", "--commit", HEAD,
    ])
    err = capsys.readouterr().err
    assert rc == 1
    assert "privacy_scan flagged name" in err
    assert "Zorblatt" not in err and "zorblatt" not in err
    assert not list(tmp_path.glob("*.json"))


def test_cli_add_and_produce_note_when_no_privacy_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("ONMYSAYSO_PRIVACY_NAMES", raising=False)
    monkeypatch.delenv("ONMYSAYSO_PRIVACY_NAMES_FILE", raising=False)
    monkeypatch.setattr("checks.privacy_scan.NAMES_FILE", tmp_path / "absent-names")
    rc = cli_main([
        "add", "--dir", str(tmp_path), "--metric", "hosted_only_share", "--value", "0.75",
        "--n", "20", "--method", "hosted-v1", "--date", "2027-01-05",
        "--limits", "Synthetic check only.", "--source", "#1", "--commit", HEAD,
    ])
    cap = capsys.readouterr()
    assert rc == 0
    assert "name check" in (cap.out + cap.err).lower() and "skipped" in (cap.out + cap.err).lower()
    assert cli_main(["produce", "--only", "routing_accuracy"]) == 0
    cap2 = capsys.readouterr()
    assert "name check" in (cap2.out + cap2.err).lower() and "skipped" in (cap2.out + cap2.err).lower()

    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "Zorblatt")
    assert cli_main(["produce", "--only", "routing_accuracy"]) == 0
    cap3 = capsys.readouterr()
    assert "name check" not in (cap3.out + cap3.err).lower()


def test_load_file_checks_filename_and_corrupt_json(tmp_path: Path) -> None:
    mismatch = tmp_path / "2027-01-04-false_refusal_rate.json"
    mismatch.write_text(json.dumps(_valid(date="2027-01-05")), encoding="utf-8")
    with pytest.raises(ScorecardError, match="2027-01-04-false_refusal_rate\\.json"):
        load_file(mismatch)

    broken = tmp_path / "2027-01-05-false_refusal_rate.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ScorecardError, match="2027-01-05-false_refusal_rate\\.json"):
        load_file(broken)

    with pytest.raises(ScorecardError, match="2027-01-04-false_refusal_rate\\.json"):
        load_dir(tmp_path)


# ------------------------------------------------------------------ No overwrite


def test_write_result_never_overwrites_without_replace(tmp_path: Path) -> None:
    first = Result(**_valid(date="2027-01-05", value=0.0, n=8))
    path = write_result(tmp_path, first)
    assert path.is_file()

    with pytest.raises(ScorecardError, match="already exists"):
        write_result(tmp_path, Result(**_valid(date="2027-01-05", value=0.125, n=8)))

    # Even with replace=True, refusing null over a measured value.
    with pytest.raises(ScorecardError, match="measured value with null"):
        write_result(tmp_path, Result(**_valid(date="2027-01-05", value=None, n=0)), replace=True)

    # Explicit replace=True with a measured value succeeds.
    write_result(tmp_path, Result(**_valid(date="2027-01-05", value=0.125, n=8)), replace=True)
    assert load_file(path).value == 0.125


def test_baseline_date_refused_in_default_dir_without_replace() -> None:
    res = Result(**_valid(date=BASELINE_DATE, metric="task_completion", better="higher", value=0.5, n=10))
    with pytest.raises(ScorecardError, match=f"baseline date {BASELINE_DATE}"):
        write_result(REPO_ROOT / DEFAULT_DIR, res)


def test_replace_over_null_row_keeps_existing_parts(tmp_path: Path) -> None:
    base = Result(**_valid(
        metric="first_audio_s", unit="s", better="lower", value=None, n=200,
        method="roadmap-v1", limits="Roadmap baseline median only.", source="docs/ROADMAP.md",
        cases_hash=None, date=BASELINE_DATE,
        parts={"living_bedroom_s": 2.5, "office_s": 2.9, "turns_approx": 200},
    ))
    path = write_result(tmp_path, base)
    repl = Result(**_valid(
        metric="first_audio_s", unit="s", better="lower", value=None, n=0,
        method="not-measured-v1", limits="Refreshed placeholder.", source="docs/ROADMAP.md",
        cases_hash=None, date=BASELINE_DATE, parts=None,
    ))
    write_result(tmp_path, repl, replace=True)
    assert load_file(path).parts == {"living_bedroom_s": 2.5, "office_s": 2.9, "turns_approx": 200}

    repl2 = Result(**_valid(
        metric="first_audio_s", unit="s", better="lower", value=None, n=0,
        method="not-measured-v1", limits="Refreshed placeholder.", source="docs/ROADMAP.md",
        cases_hash=None, date=BASELINE_DATE, parts={"office_s": 3.0},
    ))
    write_result(tmp_path, repl2, replace=True)
    assert load_file(path).parts == {"living_bedroom_s": 2.5, "office_s": 3.0, "turns_approx": 200}


def test_show_marks_unreachable_commit_without_failing_whole_scorecard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _valid(metric="false_refusal_rate", value=0.0, n=8, date="2027-01-05", commit=HEAD)
    bad = _valid(metric="task_completion", better="higher", value=0.5, n=10, date="2027-01-05", commit="deadbeef0000")
    (tmp_path / "2027-01-05-false_refusal_rate.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "2027-01-05-task_completion.json").write_text(json.dumps(bad), encoding="utf-8")

    # Strict validation still refuses an unreachable commit.
    with pytest.raises(ScorecardError, match="does not exist in git"):
        load_dir(tmp_path)

    assert cli_main(["show", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "False refusals" in out and "0.0%" in out
    assert "deadbeef0000" in out
    task_line = next(line for line in out.splitlines() if line.startswith("Task completion"))
    ref_line = next(line for line in out.splitlines() if line.startswith("False refusals"))
    assert "unreachable" in task_line.lower()
    assert "unreachable" not in ref_line.lower()

    assert cli_main(["show", "--dir", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    rows_by_id = {r["metric"]: r for r in payload["rows"]}
    assert rows_by_id["task_completion"]["commit_unreachable"] is True
    assert rows_by_id["false_refusal_rate"]["commit_unreachable"] is False


# ------------------------------------------------------------------ Comparison & rendering


def test_compare_requires_same_method_unit_stage_and_cases_hash() -> None:
    spec_tc = METRICS["task_completion"]
    base = Result(**_valid(metric="task_completion", better="higher", value=0.60, n=200, method="scenes-pytest-v1", cases_hash=HASH_A, date="2027-01-01"))
    diff_method = Result(**_valid(metric="task_completion", better="higher", value=0.85, n=200, method="scenes-pytest-v2", cases_hash=HASH_A))
    diff_cases = Result(**_valid(metric="task_completion", better="higher", value=0.85, n=200, method="scenes-pytest-v1", cases_hash=HASH_B))
    no_hash = Result(**_valid(metric="task_completion", better="higher", value=0.85, n=200, method="scenes-pytest-v1", cases_hash=None))
    assert compare_change(spec_tc, diff_method, base) == "measured differently"
    assert compare_change(spec_tc, diff_cases, base) == "measured differently"
    assert compare_change(spec_tc, no_hash, base) == "measured differently"

    spec_mr = METRICS["missed_request_rate"]
    s1 = Result(**_valid(metric="missed_request_rate", better="lower", value=0.10, n=120, method="m-v1", stage="addressed_ignored", cases_hash=HASH_A))
    s2 = Result(**_valid(metric="missed_request_rate", better="lower", value=0.05, n=120, method="m-v1", stage="missed_wake", cases_hash=HASH_A))
    assert compare_change(spec_mr, s2, s1) == "measured differently"

    spec_lat = METRICS["first_audio_s"]
    l1 = Result(**_valid(metric="first_audio_s", unit="s", better="lower", value=2.5, n=200, method="lat-v1", cases_hash=None))
    l2 = Result(**_valid(metric="first_audio_s", unit="s", better="lower", value=2.9, n=200, method="lat-v1", cases_hash=None))
    assert compare_change(spec_lat, l2, l1) == "no interval"
    # With data-supplied intervals: overlap -> cannot tell; separated -> arrow.
    li1 = Result(**_valid(metric="first_audio_s", unit="s", better="lower", value=2.5, n=200, method="lat-v1", cases_hash=None, parts={"ci_low": 2.3, "ci_high": 2.6}))
    li_ov = Result(**_valid(metric="first_audio_s", unit="s", better="lower", value=2.8, n=200, method="lat-v1", cases_hash=None, parts={"ci_low": 2.55, "ci_high": 3.0}))
    li_hi = Result(**_valid(metric="first_audio_s", unit="s", better="lower", value=2.9, n=200, method="lat-v1", cases_hash=None, parts={"ci_low": 2.7, "ci_high": 3.1}))
    assert compare_change(spec_lat, li_ov, li1) == "cannot tell at this n"
    assert compare_change(spec_lat, li_hi, li1).startswith("↓")


def test_intervals_and_rendering_wording(tmp_path: Path) -> None:
    lo0, hi0 = wilson_interval(0.0, 8)
    assert lo0 == 0.0 and 0.30 < hi0 < 0.40
    # 0/8 vs 4/8 overlaps -> cannot tell at this n (not "no clear change").
    prev = Result(**_valid(metric="task_completion", better="higher", value=0.0, n=8, method="s-v1", cases_hash=HASH_A))
    cur = Result(**_valid(metric="task_completion", better="higher", value=0.5, n=8, method="s-v1", cases_hash=HASH_A))
    assert compare_change(METRICS["task_completion"], cur, prev) == "cannot tell at this n"

    prev_big = Result(**_valid(metric="task_completion", better="higher", value=0.60, n=200, method="s-v1", cases_hash=HASH_A))
    cur_big = Result(**_valid(metric="task_completion", better="higher", value=0.85, n=200, method="s-v1", cases_hash=HASH_A))
    assert compare_change(METRICS["task_completion"], cur_big, prev_big) == "↑ +25.0 pp (better)"

    # Zero wakes in 60 s shows exact 95% upper bound (~221/h).
    _, hi_fw = poisson_rate_interval(0.0, 60.0)
    assert 220.0 < hi_fw < 222.0
    fw0 = Result(**_valid(metric="false_wake_per_hour", unit="per_hour", better="lower", value=0.0, n=60.0, method="a-v1", stage="wake_stage", cases_hash=None, date="2027-01-05"))
    write_result(tmp_path, fw0)
    rows = build_rows(load_dir(tmp_path), "2027-01-05", None)
    term = format_terminal(rows, date="2027-01-05", compare_date=None)
    md = format_markdown(rows, date="2027-01-05", compare_date=None)
    assert "95% upper bound" in term and "(wake_stage)" in term
    assert "95% upper bound" in md and "| --- |" in md


# ------------------------------------------------------------------ CLI


def test_cli_add_requires_date_and_supports_replace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["add", "--dir", str(tmp_path), "--metric", "hosted_only_share", "--value", "0.75",
                  "--n", "20", "--method", "hosted-v1", "--limits", "Synthetic check only.", "--source", "#1", "--commit", HEAD])
    assert exc.value.code == 2

    base_args = ["add", "--dir", str(tmp_path), "--metric", "hosted_only_share", "--value", "0.75",
                 "--n", "20", "--method", "hosted-v1", "--cases-hash", HASH_A, "--date", "2027-01-05",
                 "--limits", "Synthetic check only.", "--source", "#1", "--commit", HEAD,
                 "--part", "solo_passed=4", "--part", "solo_total=4"]
    assert cli_main(base_args) == 0
    assert "2027-01-05-hosted_only_share.json" in capsys.readouterr().out
    assert cli_main(base_args) == 1
    assert "already exists" in capsys.readouterr().err
    assert cli_main([*base_args, "--replace"]) == 0

    assert cli_main(["produce", "--write", "--out-dir", str(tmp_path), "--only", "routing_accuracy"]) == 1
    assert "--date is required" in capsys.readouterr().err


# ------------------------------------------------------------------ Real JUnit XML & scenes


def test_real_conftest_forwards_scorecard_markers_and_param_overrides(tmp_path: Path) -> None:
    real_conftest = REPO_ROOT / "apps/esphome-satellite/tests/conftest.py"
    (tmp_path / "conftest.py").write_text(
        "import importlib.util\n"
        f"_spec = importlib.util.spec_from_file_location('sat_conftest', {str(real_conftest)!r})\n"
        "_mod = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_mod)\n"
        "pytest_collection_modifyitems = _mod.pytest_collection_modifyitems\n",
        encoding="utf-8",
    )
    (tmp_path / "test_fwd.py").write_text(
        "import pytest\n"
        "@pytest.mark.scorecard(kind='couple', followup=True, person='adult')\n"
        "@pytest.mark.parametrize('is_child', [False, pytest.param(True, marks=pytest.mark.scorecard(person='child'))])\n"
        "def test_pair(is_child): pass\n",
        encoding="utf-8",
    )
    xml = tmp_path / "junit.xml"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "--rootdir", str(tmp_path),
         "--confcutdir", str(tmp_path), "-p", "no:cacheprovider", f"--junitxml={xml}", str(tmp_path / "test_fwd.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    outcomes = {o.name: o for o in parse_junit(xml)}
    assert outcomes["test_pair[False]"].props == {"scorecard_kind": "couple", "scorecard_followup": "True", "scorecard_person": "adult"}
    assert outcomes["test_pair[True]"].props == {"scorecard_kind": "couple", "scorecard_followup": "True", "scorecard_person": "child"}


def test_parse_junit_on_real_pytest_output(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        "        for m in reversed(list(item.iter_markers('scorecard'))):\n"
        "            for k, v in m.kwargs.items():\n"
        "                item.user_properties.append((f'scorecard_{k}', str(v)))\n",
        encoding="utf-8",
    )
    (tmp_path / "test_mini.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def boom():\n"
        "    raise RuntimeError('setup boom')\n"
        "@pytest.mark.scorecard(kind='solo', followup=True, person='adult')\n"
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "def test_sc_pass(x): pass\n"
        "@pytest.mark.scorecard(kind='couple', followup=True, person='adult')\n"
        "@pytest.mark.xfail(strict=True, reason='known')\n"
        "def test_sc_xfail(): assert False\n"
        "@pytest.mark.scorecard(kind='guest', followup=False, person='unknown')\n"
        "@pytest.mark.xfail(strict=True, reason='fixed')\n"
        "def test_sc_xpass(): pass\n"
        "@pytest.mark.scorecard(kind='family', followup=False, person='child')\n"
        "@pytest.mark.skip(reason='not ready')\n"
        "def test_sc_skip(): pass\n"
        "@pytest.mark.scorecard(kind='solo', followup=False, person='adult')\n"
        "def test_sc_err(boom): pass\n",
        encoding="utf-8",
    )
    xml = tmp_path / "junit.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "--rootdir", str(tmp_path),
         "--confcutdir", str(tmp_path), "-p", "no:cacheprovider", f"--junitxml={xml}", str(tmp_path / "test_mini.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    assert xml.is_file()
    outcomes = parse_junit(xml)
    by_name = {o.name: o for o in outcomes}
    assert by_name["test_sc_pass[1]"].status == "passed"
    assert by_name["test_sc_pass[2]"].status == "passed"
    assert by_name["test_sc_xfail"].status == "xfailed"
    assert by_name["test_sc_xpass"].status == "failed"
    assert by_name["test_sc_skip"].status == "skipped"
    assert by_name["test_sc_err"].status == "failed"
    assert by_name["test_sc_pass[1]"].props["scorecard_kind"] == "solo"
    assert by_name["test_sc_pass[1]"].props["scorecard_followup"] == "True"

    tc, cs = produce_scenes(date="2027-01-05", commit=HEAD, runner=lambda _: outcomes)
    # 5 unique scenarios (not 6 variants); only test_sc_pass passes all variants.
    assert tc.n == 5 and tc.value == pytest.approx(0.2)
    assert tc.parts is not None
    assert tc.parts["variants"] == 6 and tc.parts["variants_xfail"] == 1
    assert tc.parts["variants_skipped"] == 1 and tc.parts["variants_failed"] == 2
    assert tc.parts["solo_passed"] == 1 and tc.parts["solo_total"] == 2
    assert tc.parts["couple_passed"] == 0 and tc.parts["couple_total"] == 1
    assert tc.parts["family_passed"] == 0 and tc.parts["family_total"] == 1
    assert tc.parts["guest_passed"] == 0 and tc.parts["guest_total"] == 1
    assert "solo" not in tc.parts and "family" not in tc.parts
    assert cs.n == 2 and cs.value == pytest.approx(0.5)
    assert cs.parts is not None
    assert cs.parts["adult_passed"] == 1 and cs.parts["adult_total"] == 2
    assert "adult" not in cs.parts
    assert cs.cases_hash != tc.cases_hash

    rendered = format_terminal([build_rows({"2027-01-05": {"task_completion": tc}}, "2027-01-05", None)[5]], date="2027-01-05", compare_date=None)
    assert "solo 1/2" in rendered and "family 0/1" in rendered
    assert "family=" not in rendered and "solo=" not in rendered


def test_produce_scenes_buckets_per_variant_and_rejects_missing_markers() -> None:
    missing = [CaseOutcome("s::t", "t", "passed", {})]
    with pytest.raises(ScorecardError, match="missing or invalid scorecard marker"):
        produce_scenes(date="2027-01-05", commit=HEAD, runner=lambda _: missing)

    mixed = [
        CaseOutcome("s::t", "t[adult]", "passed", {"scorecard_kind": "solo", "scorecard_followup": "True", "scorecard_person": "adult"}),
        CaseOutcome("s::t", "t[guest]", "failed", {"scorecard_kind": "guest", "scorecard_followup": "False", "scorecard_person": "unknown"}),
    ]
    tc_m, cs_m = produce_scenes(date="2027-01-05", commit=HEAD, runner=lambda _: mixed)
    assert tc_m.n == 1 and tc_m.value == 0.0 and tc_m.parts is not None
    assert tc_m.parts["solo_passed"] == 1 and tc_m.parts["solo_total"] == 1
    assert tc_m.parts["guest_passed"] == 0 and tc_m.parts["guest_total"] == 1
    assert cs_m.n == 1 and cs_m.value == 1.0 and cs_m.parts is not None
    assert cs_m.parts["adult_passed"] == 1 and cs_m.parts["adult_total"] == 1
    assert "unknown_total" not in cs_m.parts

    props = {"scorecard_kind": "solo", "scorecard_followup": "True", "scorecard_person": "adult"}
    run_a = [CaseOutcome("s::a", "a[1]", "passed", props), CaseOutcome("s::a", "a[2]", "skipped", props)]
    run_b = [CaseOutcome("s::a", "a[1]", "passed", props)]
    tc_a, _ = produce_scenes(date="2027-01-05", commit=HEAD, runner=lambda _: run_a)
    tc_b, _ = produce_scenes(date="2027-01-06", commit=HEAD, runner=lambda _: run_b)
    # Skipped variant makes scenario fail (never dropped); removing it changes cases_hash -> measured differently.
    assert tc_a.value == 0.0 and tc_a.parts is not None and tc_a.parts["variants_skipped"] == 1
    assert tc_b.value == 1.0
    assert compare_change(METRICS["task_completion"], tc_b, tc_a) == "measured differently"


def test_a_bucket_counts_a_scenario_only_when_every_variant_in_it_passed() -> None:
    props = {"scorecard_kind": "solo", "scorecard_followup": "True", "scorecard_person": "adult"}
    half = [CaseOutcome("s::a", "a[1]", "passed", props), CaseOutcome("s::a", "a[2]", "failed", props)]
    tc, cs = produce_scenes(date="2027-01-05", commit=HEAD, runner=lambda _: half)
    assert tc.parts is not None and (tc.parts["solo_passed"], tc.parts["solo_total"]) == (0, 1)
    assert cs.parts is not None and (cs.parts["adult_passed"], cs.parts["adult_total"]) == (0, 1)


@pytest.mark.parametrize(("over", "said"), [
    ({"value": 0.0, "n": 3000, "parts": {"false_refusals": 0, "cases": 8}}, "number of cases counted"),
    ({"value": 0.37, "n": 8}, "no whole number"),
    ({"value": 0.5, "n": 7.5}, "no whole number"),
])
def test_a_rate_claims_no_more_cases_than_were_counted(over: dict[str, Any], said: str) -> None:
    with pytest.raises(ScorecardError, match=said):
        validate_result(_valid(metric="false_refusal_rate", better="lower", unit="rate", **over))
    validate_result(_valid(metric="false_refusal_rate", better="lower", unit="rate", value=0.375, n=8, parts={"false_refusals": 3, "cases": 8}))


def test_real_scenes_have_markers_and_close_stop_are_not_followups() -> None:
    import ast
    tree = ast.parse((REPO_ROOT / SCENES_TEST).read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_scene_"):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and ast.unparse(dec.func) == "pytest.mark.scorecard":
                    found[node.name] = {kw.arg: ast.literal_eval(kw.value) for kw in dec.keywords if kw.arg}
    all_tests = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_scene_")]
    assert set(found) == set(all_tests) and len(found) == 33
    # Close/stop/silence/chatter-drop scenes must NOT be counted as conversation_survives.
    for non_fu in (
        "test_scene_c_timer_rings_and_stop_works",
        "test_scene_c_an_alarm_rings_until_somebody_says_stop",
        "test_scene_c_stop_said_as_the_alarm_rings_again_still_stops_it",
        "test_scene_c_stop_exemption_lets_quit_through_addressed_gate",
        "test_scene_d_chatter_and_unknown_voice_in_followup",
        "test_scene_d_addressed_on_closes_previous_wake_window_too",
        "test_scene_e_wake_then_silence",
        "test_scene_f_tv_starts_during_open_followup_closes_mic",
        "test_scene_g_stop_after_reply_ends_conversation",
        "test_scene_g_stop_after_timer_set_and_ring_ends_conversation",
        "test_scene_g_stop_still_stops_active_game",
        "test_scene_g_stop_still_stops_running_program_while_followup_still_judged",
        "test_scene_h_wake_word_or_expired_window_or_private_question_sees_nothing",
        "test_scene_h_truncated_long_reply_and_barge_in_never_hand_over_unspoken_question",
    ):
        assert found[non_fu]["followup"] is False, non_fu
    # Contextual follow-up scenes MUST be counted as conversation_survives.
    for fu in (
        "test_scene_a_adult_introduces_newcomer_every_question_heard",
        "test_scene_b_assistant_asks_question_answer_heard_and_acted_on",
        "test_scene_c_timer_ringing_lets_snooze_through_addressed_gate",
        "test_scene_c_an_announcement_does_not_swallow_the_answer_to_a_question",
        "test_scene_e_introduction_then_silence_prompts_again_and_listens",
        "test_scene_f_tv_playing_question_still_hears_answer",
        "test_scene_g_game_countdown_and_engaged_answer_still_work",
        "test_scene_h_open_question_yes_every_speaker_and_room",
        "test_scene_h_lowered_answer_keeps_lowered_rights_and_two_questions_in_a_row",
    ):
        assert found[fu]["followup"] is True, fu


def test_real_scenes_collect_variant_markers_for_child_and_adult_chatter() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", str(REPO_ROOT / SCENES_TEST)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    script = (
        "import importlib.util, sys, pytest\n"
        f"spec = importlib.util.spec_from_file_location('sat_conftest', {str(REPO_ROOT / 'apps/esphome-satellite/tests/conftest.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "seen = {}\n"
        "class P:\n"
        "    def pytest_collection_modifyitems(self, items):\n"
        "        for it in items:\n"
        "            seen[it.name] = dict(it.user_properties)\n"
        f"pytest.main(['--collect-only', '-q', '-o', 'addopts=', {str(REPO_ROOT / SCENES_TEST)!r}], plugins=[P()])\n"
        "import json; print('MARKERS:' + json.dumps(seen))\n"
    )
    res = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("MARKERS:"))
    markers = json.loads(line.removeprefix("MARKERS:"))
    scene_a_child = [k for k in markers if k.startswith("test_scene_a_adult_introduces_newcomer_every_question_heard[") and k.endswith("-True]")]
    assert scene_a_child
    for k in scene_a_child:
        assert markers[k]["scorecard_person"] == "child", (k, markers[k])
    scene_d_maya = [k for k in markers if k.startswith("test_scene_d_chatter_and_unknown_voice_in_followup[maya-")]
    assert len(scene_d_maya) == 6
    for k in scene_d_maya:
        assert markers[k]["scorecard_kind"] != "guest", (k, markers[k])
        assert markers[k]["scorecard_person"] == "adult", (k, markers[k])
    scene_d_stranger = [k for k in markers if k.startswith("test_scene_d_chatter_and_unknown_voice_in_followup[stranger-")]
    assert len(scene_d_stranger) == 6
    for k in scene_d_stranger:
        assert markers[k]["scorecard_kind"] == "guest", (k, markers[k])
        assert markers[k]["scorecard_person"] == "unknown", (k, markers[k])


def test_produce_false_refusals_counts_skipped_and_produce_all_leaves_others_unmeasured() -> None:
    outcomes = [
        CaseOutcome("t::h", "h[1]", "passed", {}),
        CaseOutcome("t::h", "h[2]", "skipped", {}),
    ]
    res = produce_false_refusals(date="2027-01-05", commit=HEAD, runner=lambda _: outcomes)
    assert res.n == 2 and res.value is None and res.parts == {"false_refusals": 0, "cases": 2, "skipped": 1, "xfailed": 0}
    all_pass = [CaseOutcome("t::h", "h[1]", "passed", {}), CaseOutcome("t::h", "h[2]", "failed", {})]
    res_ok = produce_false_refusals(date="2027-01-05", commit=HEAD, runner=lambda _: all_pass)
    assert res_ok.n == 2 and res_ok.value == 0.5 and res_ok.parts == {"false_refusals": 1, "cases": 2, "skipped": 0, "xfailed": 0}

    unmeasured = produce_all(
        date="2027-01-05", commit=HEAD,
        only={"first_audio_s", "false_wake_per_hour", "missed_request_rate", "hosted_only_share"},
    )
    assert len(unmeasured) == 4
    for r in unmeasured:
        assert r.value is None and r.n == 0 and r.method == "not-measured-v1"

    routed = produce_all(date="2027-01-05", commit=HEAD, only={"routing_accuracy"})
    assert len(routed) == 1
    ra = routed[0]
    assert ra.metric == "routing_accuracy" and ra.method == "router-gate-replay-v1"
    assert ra.value is not None and ra.n > 0 and ra.cases_hash is not None
    assert validate_result(ra.to_dict()).cases_hash == ra.cases_hash
    direct = produce_routing_accuracy(date="2027-01-05", commit=HEAD)
    assert direct == ra
