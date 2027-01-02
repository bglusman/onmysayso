"""Tests for file-level pytest sharding, count verification, and the CI closing gate."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from checks.pytest_parts import (
    TIMINGS_PATH,
    UNKNOWN_FILE_SECONDS,
    _strip_xdist_args,
    _uses_xdist,
    _write_merged_timings,
    collect_counts,
    load_timings,
    main as pytest_parts_main,
    parse_jobs,
    parse_part,
    refresh_timings,
    run_part,
    run_suite,
    split_files,
    timings_from_ci,
    verify_counts,
    verify_job_results,
    xdist_args,
)

ROOT = Path(__file__).resolve().parents[2]
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"
PART_YML = ROOT / ".github" / "workflows" / "pytest-part.yml"
PINNED_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")


# ------------------------------------------------------------------ parse_part & timings

@pytest.mark.parametrize("spec,expected", [("1/1", (1, 1)), ("1/8", (1, 8)), ("3/6", (3, 6)), ("8/8", (8, 8))])
def test_parse_part_valid(spec: str, expected: tuple[int, int]) -> None:
    assert parse_part(spec) == expected


@pytest.mark.parametrize("bad", ["", "3", "0/6", "7/6", "1/0", "-1/4", "a/b", "1/2/3"])
def test_parse_part_rejects_bad_values(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_part(bad)


def test_committed_timings_file_loads() -> None:
    timings = load_timings(TIMINGS_PATH)
    assert len(timings) > 100
    assert all(isinstance(k, str) and v >= 0 for k, v in timings.items())


@pytest.mark.parametrize("payload", [
    "[]",
    '{"a.py": -1}',
    '{"a.py": true}',
    '{"a.py": "10"}',
    '{"a.py": NaN}',
])
def test_load_timings_rejects_malformed_data(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "timings.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_timings(path)


# ------------------------------------------------------------------ split_files

@pytest.mark.parametrize("total", [1, 2, 3, 5, 6, 8, 12, 30])
def test_every_file_is_in_exactly_one_part_for_any_n(total: int) -> None:
    files = [f"tests/test_{i:02d}.py" for i in range(20)]
    timings = {f: float(i * 3) for i, f in enumerate(files[:15])}
    parts = split_files(files, total, timings)
    assert len(parts) == total
    flat = [p for part in parts for p in part]
    assert len(flat) == len(files)
    assert sorted(flat) == sorted(files)


def test_split_is_stable_balances_heavy_files_and_picks_up_unknown_files() -> None:
    files = [f"tests/test_{i}.py" for i in range(10)]
    timings = {"tests/test_0.py": 100.0, "tests/test_1.py": 95.0, "tests/test_2.py": 90.0}
    baseline = split_files(files, 3, timings)
    shuffled = list(files)
    random.Random(20261231).shuffle(shuffled)
    assert split_files(shuffled, 3, timings) == baseline
    # The three heaviest files must land in three separate parts.
    heavy_bins = [{p for p in part if p in timings} for part in baseline]
    assert all(len(b) == 1 for b in heavy_bins)
    # Adding a new unknown file puts it in exactly one part without editing any list.
    with_new = split_files([*files, "tests/test_new_unknown.py"], 3, timings)
    assert sum("tests/test_new_unknown.py" in part for part in with_new) == 1
    assert UNKNOWN_FILE_SECONDS > 0


def test_split_deduplicates_and_rejects_invalid_args() -> None:
    assert split_files(["a.py", "a.py", "b.py"], 2, {}) == [["a.py"], ["b.py"]]
    with pytest.raises(ValueError):
        split_files(["a.py"], 0, {})
    with pytest.raises(ValueError):
        split_files(["a.py"], 2, {}, default_seconds=-1.0)


# ------------------------------------------------------------------ verify_counts

def _good_fixture() -> tuple[dict, list[dict]]:
    full = {"exitstatus": 0, "collected": 5, "files": ["a.py", "b.py"], "by_file": {"a.py": 2, "b.py": 3}}
    parts = [
        {"part": "1/2", "exitstatus": 0, "collected": 2, "run": 2, "files": ["a.py"], "by_file": {"a.py": 2}},
        {"part": "2/2", "exitstatus": 0, "collected": 3, "run": 3, "files": ["b.py"], "by_file": {"b.py": 3}},
    ]
    return full, parts


def test_verify_counts_passes_when_exact() -> None:
    full, parts = _good_fixture()
    assert verify_counts(full, parts, 2) == []


def test_verify_counts_catches_file_in_no_part() -> None:
    full, parts = _good_fixture()
    full["by_file"]["c.py"] = 1
    full["files"].append("c.py")
    full["collected"] = 6
    errs = verify_counts(full, parts, 2)
    assert any("in no part" in e and "c.py" in e for e in errs)


def test_verify_counts_catches_file_in_two_parts() -> None:
    full, parts = _good_fixture()
    parts[1]["by_file"]["a.py"] = 2
    parts[1]["files"].append("a.py")
    parts[1]["collected"] = 5
    parts[1]["run"] = 5
    errs = verify_counts(full, parts, 2)
    assert any("both part" in e and "a.py" in e for e in errs)


def test_verify_counts_catches_missing_and_duplicate_parts() -> None:
    full, parts = _good_fixture()
    assert any("missing part" in e for e in verify_counts(full, [parts[0]], 2))
    assert any("duplicate part" in e for e in verify_counts(full, [parts[0], parts[0]], 2))


def test_verify_counts_catches_count_mismatch_and_run_shortfall() -> None:
    full, parts = _good_fixture()
    # Per-file counts shifted even though sum stays 5 (a.py -1, b.py +1).
    parts[0]["by_file"]["a.py"] = 1
    parts[0]["collected"] = 1
    parts[0]["run"] = 1
    parts[1]["by_file"]["b.py"] = 4
    parts[1]["collected"] = 4
    parts[1]["run"] = 4
    errs = verify_counts(full, parts, 2)
    assert any("a.py" in e and "full collection has 2" in e for e in errs)
    assert any("b.py" in e and "full collection has 3" in e for e in errs)

    # Fewer run than collected.
    full2, parts2 = _good_fixture()
    parts2[1]["run"] = 2
    assert any("ran 2 tests but collected 3" in e for e in verify_counts(full2, parts2, 2))

    # Non-zero exitstatus in a part or full collection.
    full3, parts3 = _good_fixture()
    parts3[0]["exitstatus"] = 1
    assert any("exited with 1" in e for e in verify_counts(full3, parts3, 2))
    full3["exitstatus"] = 2
    assert any("full collection exited with 2" in e for e in verify_counts(full3, parts3, 2))


# ------------------------------------------------------------------ verify_job_results

def test_verify_job_results_requires_exact_success() -> None:
    expected = ["checks", "pytest-1", "admin-browser"]
    assert verify_job_results({k: "success" for k in expected}, expected) == []
    for bad in ("skipped", "cancelled", "failure", "", None):
        results = {k: "success" for k in expected}
        if bad is None:
            results.pop("pytest-1")
        else:
            results["pytest-1"] = bad
        errs = verify_job_results(results, expected)
        assert errs and "pytest-1" in errs[0]
    assert verify_job_results({}, [])


# ------------------------------------------------------------------ real mini-repo pytest run

def test_collect_run_and_verify_end_to_end_including_empty_part(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', encoding="utf-8")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    (tdir / "test_a.py").write_text("import pytest\n@pytest.mark.parametrize('x', [1, 2])\ndef test_ok(x): assert x > 0\n", encoding="utf-8")
    (tdir / "test_b.py").write_text("import pytest\ndef test_skip(): pytest.skip('reason')\ndef test_pass(): assert True\n", encoding="utf-8")
    (tdir / "test_empty.py").write_text("def helper(): return 1\n", encoding="utf-8")
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_a.py": 5.0, "tests/test_b.py": 1.0}\n', encoding="utf-8")

    full_path = tmp_path / "full.json"
    rc, full = collect_counts(full_path, root=tmp_path)
    assert rc == 0 and full["collected"] == 4 and full["files"] == ["tests/test_a.py", "tests/test_b.py"]

    # N=4 with only 2 non-empty files exercises empty shards (must report 0/0, never invoke bare pytest).
    part_datas = []
    for i in range(1, 5):
        out = tmp_path / f"part-{i}.json"
        assert run_part(f"{i}/4", out, ["-q"], root=tmp_path, timings_path=timings) == 0
        part_datas.append(json.loads(out.read_text(encoding="utf-8")))
    assert sum(p["collected"] == 0 for p in part_datas) == 2
    assert sum(p["passed"] for p in part_datas) == 3
    assert sum(p["skipped"] for p in part_datas) == 1
    assert verify_counts(full, part_datas, 4) == []


# ------------------------------------------------------------------ scripts/check CLI validation

@pytest.mark.parametrize("args", [
    ["--part", "unknown"],
    ["--part", "pytest:9/8"],
    ["--part", "pytest-count"],
    ["--part", "core", "--lib", "onmysayso-lua"],
])
def test_scripts_check_rejects_invalid_part_args(args: list[str]) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    res = subprocess.run([bash, str(ROOT / "scripts" / "check"), *args], capture_output=True, text=True, check=False)
    assert res.returncode == 2


# ------------------------------------------------------------------ workflow contract tests

def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_workflows_keep_security_invariants_and_closing_check() -> None:
    ci = _load_yaml(CI_YML)
    part = _load_yaml(PART_YML)
    ci_text = CI_YML.read_text(encoding="utf-8")
    part_text = PART_YML.read_text(encoding="utf-8")

    # Fork-safe permissions, cancel-in-progress, no secrets context referenced.
    assert ci["permissions"] == {"contents": "read"}
    assert part["permissions"] == {"contents": "read"}
    assert ci["concurrency"]["cancel-in-progress"] is True
    for text in (ci_text, part_text):
        non_comment = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
        assert not re.search(r"\bsecrets\.", non_comment)
        assert not re.search(r"^\s*secrets\s*:", non_comment, re.M)

    # Every external action is pinned by a 40-char hex SHA.
    for wf in (ci, part):
        for job in wf["jobs"].values():
            for step in job.get("steps", ()):
                uses = step.get("uses")
                if uses and not uses.startswith("./"):
                    assert PINNED_SHA.match(uses), f"unpinned action: {uses}"

    jobs = ci["jobs"]
    n_parts = int(ci["env"]["PYTEST_PARTS"])
    expected_pytest = [f"pytest-{i}" for i in range(1, n_parts + 1)]
    expected_needs = {"scope", "site", "checks", "pytest-count", *expected_pytest, "core", "rest", "policy", "admin-browser", "flaky-plan", "flaky", "livekit-image", "libs", "lib"}

    # Closing job named exactly `check`, never skipped, push-to-main guard permission scoped to it.
    closing = jobs["check"]
    assert closing["if"] == "always()"
    assert set(closing["needs"]) == expected_needs
    assert closing["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert any("checks.main_push_guard" in s.get("run", "") for s in closing["steps"])

    # Every required job appears in the closing step's R_* env vars.
    needs_step = next(s for s in closing["steps"] if s.get("name") == "Every required job succeeded")
    wired = {k[2:].replace("_", "-") for k in needs_step["env"] if k.startswith("R_")}
    assert wired == expected_needs

    # Executing that exact closing step fails when any single part is skipped or cancelled.
    env_ok = {**os.environ, **{k: "success" for k in needs_step["env"] if k.startswith("R_")}, "R_site": "skipped", "SITE_ONLY": "false"}
    assert subprocess.run(["bash", "-euo", "pipefail", "-c", needs_step["run"]], cwd=ROOT, env=env_ok, capture_output=True, text=True).returncode == 0
    assert needs_step["env"]["R_lib"] == "${{ needs.libs.outputs.libs == '[]' && 'success' || needs.lib.result }}"
    for key in ("R_pytest_3", "R_livekit_image", "R_libs", "R_lib"):
        for bad_state in ("skipped", "cancelled", "failure"):
            env_bad = {**env_ok, key: bad_state}
            res = subprocess.run(["bash", "-euo", "pipefail", "-c", needs_step["run"]], cwd=ROOT, env=env_bad, capture_output=True, text=True)
            assert res.returncode != 0, f"closing check accepted {key}={bad_state}"

    # Count step wires full + every shard output.
    count_step = next(s for s in closing["steps"] if s.get("name") == "Every collected pytest test ran")
    assert "COUNT_FULL" in count_step["env"]
    for i in range(1, n_parts + 1):
        assert f"COUNT_PART_{i}" in count_step["env"]

    # PR range checks (commit_messages + gitleaks) and full history in `checks`.
    checks_job = jobs["checks"]
    assert checks_job["steps"][0]["with"]["fetch-depth"] == 0
    assert any("Install gitleaks" in s.get("name", "") for s in checks_job["steps"])
    assert any("--part checks --range" in s.get("run", "") for s in checks_job["steps"])

    # Dafny installed in `rest`.
    rest_job = jobs["rest"]
    assert any("Install Dafny" in s.get("name", "") for s in rest_job["steps"])
    assert any("DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1" in s.get("run", "") for s in rest_job["steps"])

    # Every shard calls the local reusable workflow and passes through ./scripts/check (no second test list).
    for i, jname in enumerate(expected_pytest, 1):
        assert jobs[jname]["uses"] == "./.github/workflows/pytest-part.yml"
        assert jobs[jname]["with"]["part"] == f"{i}/{n_parts}"
    assert './scripts/check --part "pytest:$PART"' in part_text


def test_a_part_has_what_the_single_job_had() -> None:
    """Without the history, node or the same Python some tests would be skipped, and a count of skipped tests still looks complete."""
    root = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    ci, part = (yaml.safe_load((root / name).read_text(encoding="utf-8")) for name in ("ci.yml", "pytest-part.yml"))
    assert part["env"]["PYTHON_VERSION"] == ci["env"]["PYTHON_VERSION"]
    for job in (part["jobs"]["run"], ci["jobs"]["core"], ci["jobs"]["rest"]):
        used = {s["uses"].split("@")[0]: s.get("with", {}) for s in job["steps"] if "uses" in s}
        assert used["actions/checkout"]["fetch-depth"] == 0
        assert used["actions/setup-node"]["node-version"] == "26"
    # GitHub refuses a workflow that hands `env` to a called one.
    assert not any("env." in str(job.get("with", "")) for job in ci["jobs"].values() if "uses" in job)


def test_a_test_file_others_import_from_has_a_name_of_its_own() -> None:
    """Two files of one name: which one `from test_session import running` finds would depend on what else runs in the same part."""
    root = Path(__file__).resolve().parents[2]
    files = [p for top in ("apps", "libs", "core-py", "evals", "tests") for p in (root / top).rglob("*.py") if ".venv" not in p.parts]
    names = [p.stem for p in files if "tests" in p.parts or top_is_evals(p, root)]
    imported = {name for p in files for name in re.findall(r"^\s*(?:from|import) (test_\w+)", p.read_text(encoding="utf-8"), re.M)}
    assert imported and {n: names.count(n) for n in imported if names.count(n) != 1} == {}


def top_is_evals(path: Path, root: Path) -> bool:
    return path.relative_to(root).parts[0] == "evals"


# ------------------------------------------------------------------ xdist / parallel / serial / timings

@pytest.mark.parametrize("raw,expected", [("auto", "auto"), ("1", 1), ("4", 4), ("20", 20)])
def test_parse_jobs_and_xdist_args(raw: str, expected: str | int) -> None:
    assert parse_jobs(raw) == expected
    if expected == 1:
        assert xdist_args(expected) == []
    else:
        assert xdist_args(expected) == ["-n", raw, "--dist", "loadgroup"]


@pytest.mark.parametrize("bad", ["", "0", "-1", "abc", "1.5", " 2"])
def test_parse_jobs_rejects_bad_values(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_jobs(bad)


def test_uses_and_strip_xdist_args() -> None:
    assert not _uses_xdist(["-q"])
    assert not _uses_xdist(["-q", "-n", "0"])
    assert not _uses_xdist(["-q", "-n", "1"])
    assert not _uses_xdist(["-q", "--numprocesses=1"])
    assert _uses_xdist(["-q", "-n", "auto"])
    assert _uses_xdist(["-q", "-n2"])
    assert _uses_xdist(["-q", "--numprocesses=4"])
    assert _strip_xdist_args(["-q", "-n", "auto", "--dist", "loadgroup", "-k", "ok"]) == ["-q", "-k", "ok"]
    assert _strip_xdist_args(["-q", "-n4", "--dist=loadgroup", "--numprocesses=2"]) == ["-q"]


def test_verify_counts_catches_duplicates_mismatch_and_unique_run() -> None:
    full, parts = _good_fixture()
    dup_parts = [dict(parts[0], duplicate_nodeids=["a.py::test_1"]), parts[1]]
    assert any("exactly once" in e and "a.py::test_1" in e for e in verify_counts(full, dup_parts, 2))

    mm_parts = [dict(parts[0], collection_mismatch="worker gw1 collected 1 items vs 2"), parts[1]]
    assert any("disagreed on collection" in e for e in verify_counts(full, mm_parts, 2))

    uniq_parts = [dict(parts[0], unique_run=1), parts[1]]
    assert any("unique tests" in e for e in verify_counts(full, uniq_parts, 2))


def test_xdist_run_part_and_serial_isolation_verify_exact_counts(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    marker_file = tmp_path / "seen.jsonl"
    (tdir / "test_mixed.py").write_text(
        "import json, os, pytest\n"
        f"OUT = {str(marker_file)!r}\n"
        "@pytest.mark.parametrize('x', [1, 2, 3])\n"
        "def test_par(x):\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': f'par-{x}', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "    assert x > 0\n"
        "@pytest.mark.serial(reason='shares a single marker')\n"
        "def test_ser():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'ser', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "def test_skip(): pytest.skip('s')\n"
        "@pytest.mark.xfail\n"
        "def test_xf(): assert False\n",
        encoding="utf-8",
    )
    (tdir / "test_only_serial.py").write_text(
        "import os, pytest\n"
        "@pytest.mark.serial(reason='exclusive')\n"
        "def test_alone(): assert 'PYTEST_XDIST_WORKER' not in os.environ\n",
        encoding="utf-8",
    )
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_mixed.py": 10.0, "tests/test_only_serial.py": 5.0}\n', encoding="utf-8")

    full_path = tmp_path / "full.json"
    rc, full = collect_counts(full_path, root=tmp_path)
    assert rc == 0 and full["collected"] == 7
    assert full["serial_files"] == ["tests/test_mixed.py", "tests/test_only_serial.py"]

    part_datas = []
    for i in (1, 2):
        out = tmp_path / f"part-{i}.json"
        assert run_part(f"{i}/2", out, ["-q", "-n", "2", "--dist", "loadgroup"], root=tmp_path, timings_path=timings) == 0
        part_datas.append(json.loads(out.read_text(encoding="utf-8")))
    assert verify_counts(full, part_datas, 2) == []
    assert sum(p["passed"] for p in part_datas) == 5
    assert sum(p["skipped"] for p in part_datas) == 1
    assert sum(p["xfailed"] for p in part_datas) == 1

    seen = [json.loads(line) for line in marker_file.read_text(encoding="utf-8").splitlines()]
    by_test = {row["t"]: row["w"] for row in seen}
    assert sorted(by_test) == ["par-1", "par-2", "par-3", "ser"]
    assert all(by_test[f"par-{x}"] is not None for x in (1, 2, 3))
    assert by_test["ser"] is None


def test_run_suite_isolates_serial_tests_and_honors_serial_flag(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    seen_file = tmp_path / "suite_seen.jsonl"
    (tdir / "test_suite.py").write_text(
        "import json, os, pytest\n"
        f"OUT = {str(seen_file)!r}\n"
        "@pytest.mark.parametrize('i', [1, 2, 3])\n"
        "def test_par(i):\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': f'par-{i}', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "@pytest.mark.serial(reason='alone')\n"
        "def test_ser():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'ser', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "    assert 'PYTEST_XDIST_WORKER' not in os.environ\n",
        encoding="utf-8",
    )
    assert run_suite(2, ["-q"], root=tmp_path) == 0
    par_seen = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sorted(par_seen) == ["par-1", "par-2", "par-3", "ser"]
    assert all(par_seen[f"par-{i}"] is not None for i in (1, 2, 3))
    assert par_seen["ser"] is None

    seen_file.unlink()
    assert run_suite(1, ["-q"], root=tmp_path) == 0
    ser_seen = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sorted(ser_seen) == ["par-1", "par-2", "par-3", "ser"]
    assert all(w is None for w in ser_seen.values())


def test_run_suite_isolates_suffix_file_and_dynamic_serial_markers(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    seen_file = tmp_path / "dyn_seen.jsonl"
    (tdir / "conftest.py").write_text(
        "import pytest\n"
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        "        if item.name == 'test_hook_serial':\n"
        "            item.add_marker(pytest.mark.serial(reason='added by hook'))\n",
        encoding="utf-8",
    )
    (tdir / "serial_helper.py").write_text(
        "import pytest\nSHARED_MARK = pytest.mark.serial(reason='imported mark')\n",
        encoding="utf-8",
    )
    (tdir / "suite_test.py").write_text(
        "import json, os, pytest\n"
        f"OUT = {str(seen_file)!r}\n"
        "@pytest.mark.serial(reason='suffix file')\n"
        "def test_suffix_serial():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'suffix', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n",
        encoding="utf-8",
    )
    (tdir / "test_dynamic.py").write_text(
        "import json, os\n"
        f"OUT = {str(seen_file)!r}\n"
        "def test_hook_serial():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'hook', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "def test_normal():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'normal', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n",
        encoding="utf-8",
    )
    (tdir / "test_imported.py").write_text(
        "import json, os\n"
        "from serial_helper import SHARED_MARK\n"
        "pytestmark = SHARED_MARK\n"
        f"OUT = {str(seen_file)!r}\n"
        "def test_imp_serial():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'imported', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n",
        encoding="utf-8",
    )
    assert run_suite(2, ["-q"], root=tmp_path) == 0
    seen = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sorted(seen) == ["hook", "imported", "normal", "suffix"]
    assert seen["normal"] is not None
    assert seen["suffix"] is None
    assert seen["hook"] is None
    assert seen["imported"] is None


def test_serial_invocations_override_pytest_addopts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    seen_file = tmp_path / "addopts_seen.jsonl"
    (tdir / "test_a.py").write_text(
        "import json, os, pytest\n"
        f"OUT = {str(seen_file)!r}\n"
        "def test_par():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'par', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "@pytest.mark.serial(reason='alone')\n"
        "def test_ser():\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'ser', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n",
        encoding="utf-8",
    )
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_a.py": 1.0}\n', encoding="utf-8")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 2 --tb=short")

    assert run_suite(1, ["-q"], root=tmp_path) == 0
    s1 = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert s1 == {"par": None, "ser": None}

    seen_file.unlink()
    assert run_suite(2, ["-q"], root=tmp_path) == 0
    s2 = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert s2["par"] is not None and s2["ser"] is None

    seen_file.unlink()
    out = tmp_path / "part.json"
    assert run_part("1/1", out, ["-q", "-n", "2", "--dist", "loadgroup"], root=tmp_path, timings_path=timings) == 0
    sp = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sp["par"] is not None and sp["ser"] is None


def test_marker_filters_combine_with_serial_isolation(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone", "keep: keep test", "onlyser: only serial"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    seen_file = tmp_path / "marker_seen.jsonl"
    (tdir / "test_markers.py").write_text(
        "import json, os, pytest\n"
        f"OUT = {str(seen_file)!r}\n"
        "def _rec(name):\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': name, 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "@pytest.mark.keep\n"
        "def test_keep_par(): _rec('keep_par')\n"
        "@pytest.mark.keep\n"
        "@pytest.mark.onlyser\n"
        "@pytest.mark.serial(reason='exclusive')\n"
        "def test_keep_ser(): _rec('keep_ser')\n"
        "def test_drop_par(): _rec('drop_par')\n"
        "@pytest.mark.serial(reason='exclusive')\n"
        "def test_drop_ser(): _rec('drop_ser')\n",
        encoding="utf-8",
    )
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_markers.py": 1.0}\n', encoding="utf-8")

    assert run_suite(2, ["-q", "-m", "keep"], root=tmp_path) == 0
    s_suite = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sorted(s_suite) == ["keep_par", "keep_ser"]
    assert s_suite["keep_par"] is not None and s_suite["keep_ser"] is None

    seen_file.unlink()
    out = tmp_path / "part.json"
    assert run_part("1/1", out, ["-q", "-n", "2", "--dist", "loadgroup", "-m", "keep"], root=tmp_path, timings_path=timings) == 0
    s_part = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert sorted(s_part) == ["keep_par", "keep_ser"]
    assert s_part["keep_par"] is not None and s_part["keep_ser"] is None

    seen_file.unlink()
    out2 = tmp_path / "part_onlyser.json"
    assert run_part("1/1", out2, ["-q", "-n", "2", "--dist", "loadgroup", "-m", "onlyser"], root=tmp_path, timings_path=timings) == 0
    s_only = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert s_only == {"keep_ser": None}


def test_refresh_timings_merges_drops_stale_and_skips_on_failure(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', encoding="utf-8")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    (tdir / "test_a.py").write_text("import time\ndef test_a(): time.sleep(0.05)\n", encoding="utf-8")
    (tdir / "test_b.py").write_text("def test_b(): assert True\n", encoding="utf-8")
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_stale.py": 9.99, "tests/test_a.py": 0.01}\n', encoding="utf-8")

    assert refresh_timings(timings, ["-q", "-n", "2", "--dist", "loadgroup"], root=tmp_path) == 0
    updated = load_timings(timings)
    assert "tests/test_stale.py" not in updated
    assert set(updated) == {"tests/test_a.py", "tests/test_b.py"}
    assert updated["tests/test_a.py"] >= 0.04

    # A failing run must not overwrite existing timings.
    before = timings.read_text(encoding="utf-8")
    (tdir / "test_fail.py").write_text("def test_f(): assert False\n", encoding="utf-8")
    assert refresh_timings(timings, ["-q"], root=tmp_path) != 0
    assert timings.read_text(encoding="utf-8") == before


def test_refresh_timings_isolates_serial_and_sums_mixed_and_skips_on_failure(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        'markers = ["serial(reason): run alone"]\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    tdir = tmp_path / "tests"
    tdir.mkdir()
    seen_file = tmp_path / "timings_seen.jsonl"
    (tdir / "test_mixed.py").write_text(
        "import json, os, time, pytest\n"
        f"OUT = {str(seen_file)!r}\n"
        "def test_par():\n"
        "    time.sleep(0.06)\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'par', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "@pytest.mark.serial(reason='exclusive')\n"
        "def test_ser():\n"
        "    time.sleep(0.06)\n"
        "    with open(OUT, 'a') as f: f.write(json.dumps({'t': 'ser', 'w': os.environ.get('PYTEST_XDIST_WORKER')}) + '\\n')\n"
        "    assert 'PYTEST_XDIST_WORKER' not in os.environ\n",
        encoding="utf-8",
    )
    timings = tmp_path / "timings.json"
    assert refresh_timings(timings, ["-q", "-n", "2", "--dist", "loadgroup"], root=tmp_path) == 0
    seen = {r["t"]: r["w"] for r in (json.loads(line) for line in seen_file.read_text(encoding="utf-8").splitlines())}
    assert seen["par"] is not None and seen["ser"] is None
    updated = load_timings(timings)
    assert updated["tests/test_mixed.py"] >= 0.10

    before = timings.read_text(encoding="utf-8")
    (tdir / "test_mixed.py").write_text(
        "import time, pytest\n"
        "def test_par(): time.sleep(0.02)\n"
        "@pytest.mark.serial(reason='exclusive')\n"
        "def test_ser(): assert False\n",
        encoding="utf-8",
    )
    assert refresh_timings(timings, ["-q", "-n", "2", "--dist", "loadgroup"], root=tmp_path) != 0
    assert timings.read_text(encoding="utf-8") == before


def test_write_merged_timings_locks_and_writes_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tdir = tmp_path / "tests"
    tdir.mkdir()
    for i in range(40):
        (tdir / f"test_{i}.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    timings = tmp_path / "timings.json"

    def writer(start: int) -> None:
        for i in range(start, start + 20):
            _write_merged_timings(timings, {f"tests/test_{i}.py": float(i)}, replace=False, root=tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(writer, 0)
        f2 = pool.submit(writer, 20)
        f1.result()
        f2.result()
    loaded = load_timings(timings)
    assert len(loaded) == 40
    assert all(loaded[f"tests/test_{i}.py"] == float(i) for i in range(40))

    before = timings.read_text(encoding="utf-8")

    def boom(_src: str | os.PathLike[str], _dst: str | os.PathLike[str]) -> None:
        raise RuntimeError("interrupted replace")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(RuntimeError, match="interrupted replace"):
        _write_merged_timings(timings, {"tests/test_0.py": 999.0}, replace=False, root=tmp_path)
    assert timings.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("args,env_extra", [
    (["--jobs", "0"], {}),
    (["--jobs", "bad"], {}),
    ([], {"ONMYSAYSO_PYTEST_JOBS": "0"}),
    ([], {"ONMYSAYSO_PYTEST_JOBS": "nope"}),
])
def test_scripts_check_rejects_invalid_jobs(args: list[str], env_extra: dict[str, str]) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    env = {**os.environ, **env_extra}
    res = subprocess.run([bash, str(ROOT / "scripts" / "check"), *args], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 2


def test_shared_state_suites_are_xdist_grouped() -> None:
    client_proto = (ROOT / "tests/conformance/client_protocol/test_client_protocol.py").read_text(encoding="utf-8")
    assert 'pytest.mark.xdist_group("client_protocol_server")' in client_proto
    browser_conf = (ROOT / "apps/household-admin/tests/browser/conftest.py").read_text(encoding="utf-8")
    assert 'pytest.mark.xdist_group("admin-browser")' in browser_conf


# ------------------------------------------------------------------ seconds per file from CI

def _suite_with_a_serial_test(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\nmarkers = ["serial: one process"]\n', encoding="utf-8"
    )
    (root / "tests").mkdir()
    (root / "tests" / "test_mixed.py").write_text(
        "import time, pytest\n"
        "def test_par(): time.sleep(0.3)\n"
        "@pytest.mark.serial(reason='x')\n"
        "def test_ser(): time.sleep(0.3)\n",
        encoding="utf-8",
    )


def test_a_part_and_a_suite_write_the_seconds_of_both_passes(tmp_path: Path) -> None:
    _suite_with_a_serial_test(tmp_path)
    timings = tmp_path / "timings.json"
    timings.write_text("{}\n", encoding="utf-8")
    part_out, suite_out = tmp_path / "part-seconds.json", tmp_path / "suite-seconds.json"
    assert run_part("1/1", None, ["-q", "-n", "2"], root=tmp_path, timings_path=timings, durations_out=part_out) == 0
    assert run_suite(2, ["-q"], root=tmp_path, durations_out=suite_out) == 0
    for out in (part_out, suite_out):
        assert load_timings(out)["tests/test_mixed.py"] >= 0.55, out.name  # 0.3 in each pass


def test_seconds_are_written_only_where_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that runs a part of its own must not add its files to the seconds of the part it runs in."""
    _suite_with_a_serial_test(tmp_path)
    outer = tmp_path / "outer.json"
    monkeypatch.setenv("PYTEST_PARTS_DURATIONS", str(outer))
    assert run_part("1/1", None, ["-q"], root=tmp_path, timings_path=tmp_path / "none.json") == 0
    assert not outer.exists()


def _fake_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifacts: dict[str, str]) -> Path:
    """A `gh` that lists run 77 and "downloads" ``artifacts`` (artifact name to its JSON); it logs its arguments."""
    log = tmp_path / "gh.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "gh"
    script.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        f"open({str(log)!r}, 'a').write(' '.join(args) + '\\n')\n"
        "if args[:2] == ['run', 'list']:\n"
        "    print(77)\n"
        "else:\n"
        "    for name, text in " + repr(artifacts) + ".items():\n"
        "        folder = pathlib.Path(args[args.index('--dir') + 1]) / name\n"
        "        folder.mkdir()\n"
        "        (folder / 'durations.json').write_text(text)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def test_timings_come_from_the_artifacts_of_the_latest_green_run_on_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tests").mkdir()
    for name in ("test_a.py", "test_b.py", "test_kept.py"):
        (tmp_path / "tests" / name).write_text("def test_ok(): pass\n", encoding="utf-8")
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_a.py": 99.0, "tests/test_kept.py": 3.0, "tests/test_gone.py": 5.0}\n', encoding="utf-8")
    log = _fake_gh(tmp_path, monkeypatch, {
        "pytest-durations-1-of-2": '{"tests/test_a.py": 1.5}',
        "pytest-durations-2-of-2": '{"tests/test_b.py": 2.5, "tests/test_elsewhere.py": 4.0}',
    })

    assert timings_from_ci(None, timings, root=tmp_path) == 0
    assert load_timings(timings) == {"tests/test_a.py": 1.5, "tests/test_b.py": 2.5, "tests/test_kept.py": 3.0}
    calls = log.read_text(encoding="utf-8").splitlines()
    assert "--branch main --status success" in calls[0]
    assert calls[1].startswith("run download 77 --pattern pytest-durations-*")


@pytest.mark.parametrize("artifacts", [{}, {"pytest-durations-1-of-1": '{"tests/test_elsewhere.py": 1.0}'}])
def test_a_run_without_usable_seconds_leaves_the_timings_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifacts: dict[str, str]
) -> None:
    timings = tmp_path / "timings.json"
    timings.write_text('{"tests/test_a.py": 1.0}\n', encoding="utf-8")
    log = _fake_gh(tmp_path, monkeypatch, artifacts)
    assert timings_from_ci("12", timings, root=tmp_path) != 0
    assert timings.read_text(encoding="utf-8") == '{"tests/test_a.py": 1.0}\n'
    assert "run list" not in log.read_text(encoding="utf-8")


def test_verify_says_which_files_have_no_seconds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = {"by_file": {"tests/test_never_timed.py": 1}, "files": ["tests/test_never_timed.py"], "collected": 1, "exitstatus": 0}
    (tmp_path / "full.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "part.json").write_text(json.dumps({**report, "part": "1/1", "run": 1}), encoding="utf-8")
    assert pytest_parts_main(["verify", "--full", str(tmp_path / "full.json"), "--parts", "1", str(tmp_path / "part.json")]) == 0
    assert "::notice::1 test file(s) have no seconds" in capsys.readouterr().out


def test_every_part_and_the_core_job_upload_their_seconds() -> None:
    ci, part = _load_yaml(CI_YML), _load_yaml(PART_YML)
    for job, name in ((part["jobs"]["run"], "${{ steps.run.outputs.name }}"), (ci["jobs"]["core"], "pytest-durations-core")):
        run = next(s for s in job["steps"] if "./scripts/check --part" in s.get("run", ""))
        assert '--durations-out "$RUNNER_TEMP/durations.json"' in run["run"]
        upload = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@"))
        assert upload["with"]["name"] == name
        assert upload["with"]["path"] == "${{ runner.temp }}/durations.json"
    naming = next(s for s in part["jobs"]["run"]["steps"] if s.get("id") == "run")["run"].splitlines()[-1]
    bash = shutil.which("bash")
    assert bash is not None
    out = subprocess.run([bash, "-c", naming.replace('>> "$GITHUB_OUTPUT"', "")], env={"PART": "3/8"}, capture_output=True, text=True, check=True)
    assert out.stdout == "name=pytest-durations-3-of-8\n"
