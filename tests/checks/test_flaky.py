"""Tests for checks/flaky.py, scripts/check --flaky, CI flaky job, nightly workflow, and CONTRIBUTING guidance."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from checks import flaky

ROOT = Path(__file__).resolve().parents[2]
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"
NIGHTLY_YML = ROOT / ".github" / "workflows" / "nightly-flaky.yml"
CONTRIBUTING = ROOT / "CONTRIBUTING.md"
PINNED_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _init_repo(tmp_path: Path) -> str:
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@example.invalid"], check=True)
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    subprocess.run(["git", "-C", str(tmp_path), "add", "pyproject.toml"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "chore: init"], check=True)
    return subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_split_suites_never_mixes_core_and_root() -> None:
    suites = flaky.split_suites(["tests/test_a.py", "core-py/tests/test_c.py", "libs/x/tests/test_b.py"])
    assert suites == [
        ("root", ["libs/x/tests/test_b.py", "tests/test_a.py"]),
        ("core", ["core-py/tests/test_c.py"]),
    ]


def test_choose_companions_picks_two_short_same_suite_files() -> None:
    all_tests = [
        "tests/test_target.py",
        "tests/test_s1.py",
        "tests/test_s2.py",
        "tests/test_s3.py",
        "core-py/tests/test_core_fast.py",
    ]
    timings = {
        "tests/test_s1.py": 0.1,
        "tests/test_s2.py": 0.2,
        "tests/test_s3.py": 0.3,
        "core-py/tests/test_core_fast.py": 0.01,
    }
    comp = flaky.choose_companions(["tests/test_target.py"], "root", all_tests, timings, seed=42, count=2)
    assert len(comp) == 2
    assert all(not c.startswith("core-py/") for c in comp)
    assert "tests/test_target.py" not in comp
    # Deterministic for the same seed.
    assert flaky.choose_companions(["tests/test_target.py"], "root", all_tests, timings, seed=42, count=2) == comp


def test_choose_env_differs_from_current() -> None:
    hs, tz = flaky.choose_env(123, {"PYTHONHASHSEED": "555", "TZ": "UTC"})
    assert hs.isdigit() and hs != "555"
    assert tz in flaky.ALT_TIMEZONES and tz != "UTC"


def test_busy_machine_starts_and_stops_workers_on_exit() -> None:
    pids: list[int] = []
    with pytest.raises(RuntimeError, match="boom"):
        with flaky.busy_machine(2) as started:
            pids = list(started)
            assert len(pids) == 2
            for pid in pids:
                os.kill(pid, 0)  # alive while inside context
            raise RuntimeError("boom")
    # Every worker is stopped and reaped after exiting the context.
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_no_changed_test_files_passes_immediately(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _init_repo(tmp_path)
    _write(tmp_path, "notes.txt", "docs only\n")
    rc = flaky.main(["--root", str(tmp_path), "--base", base])
    assert rc == 0
    assert "no changed test files" in capsys.readouterr().out


def test_first_plain_failure_is_reported_as_failing_not_flaky(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_broken.py", "def test_always_bad():\n    assert False\n")
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=5, base_seed=7)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAILING TEST" in out
    assert "not flaky" in out
    assert "test_always_bad" in out
    assert "repro:" in out
    assert "--kind plain" in out


def test_budget_stop_passes_and_reports_run_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_ok.py", "import time\ndef test_slow_ok():\n    time.sleep(0.15)\n")
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=0.05, max_runs=50, base_seed=1)
    out = capsys.readouterr().out
    assert rc == 0
    assert "stopped on" in out and "passing run(s)" in out


def test_sound_file_passes(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_c1.py", "def test_c1(): assert True\n")
    _write(tmp_path, "tests/test_c2.py", "def test_c2(): assert True\n")
    tfile = _write(tmp_path, "tests/test_sound.py", "def test_a(): assert 1 + 1 == 2\ndef test_b(): assert 'x' * 2 == 'xx'\n")
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=6, base_seed=11)
    assert rc == 0


def test_flaky_order_detected_and_repro_command_replays(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(
        tmp_path,
        "tests/test_order_flake.py",
        """
STATE = []
def test_first():
    STATE.append(1)
    assert STATE == [1]
def test_second():
    assert STATE == [1]
""",
    )
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=6, base_seed=100)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FLAKY TEST" in out
    assert "kind=order" in out
    assert "test_second" in out
    repro_line = next(line for line in out.splitlines() if line.startswith("repro: "))
    repro_cmd = shlex.split(repro_line.removeprefix("repro: "))
    replay = subprocess.run([*repro_cmd[:3], "--root", str(tmp_path), *repro_cmd[3:]], capture_output=True, text=True, timeout=30)
    assert replay.returncode != 0


def test_flaky_env_detected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    orig_tz = os.environ.get("TZ", "")
    tfile = _write(
        tmp_path,
        "tests/test_env_flake.py",
        f"""
import os
def test_depends_on_tz():
    assert os.environ.get("TZ", "") == {orig_tz!r}
""",
    )
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=len(flaky.RUN_CYCLE), base_seed=21)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FLAKY TEST" in out
    assert "kind=env" in out


def test_flaky_after_others_detected_for_colliding_helper(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/test_companion_a.py",
        "import sys, types\ndef test_a():\n    sys.modules.setdefault('dup_helper', types.SimpleNamespace(VAL='other'))\n",
    )
    _write(
        tmp_path,
        "tests/test_companion_b.py",
        "import sys, types\ndef test_b():\n    sys.modules.setdefault('dup_helper', types.SimpleNamespace(VAL='other'))\n",
    )
    tfile = _write(
        tmp_path,
        "tests/test_needs_own_helper.py",
        "import sys, types\ndef test_helper_val():\n    m = sys.modules.setdefault('dup_helper', types.SimpleNamespace(VAL='mine'))\n    assert m.VAL == 'mine'\n",
    )
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=6, base_seed=5)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FLAKY TEST" in out
    assert "kind=after-others" in out


def test_flaky_busy_detected_for_tight_timing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    # Measure a real CPU loop with no busy workers, then assert busy contention stretches it past 1.25x baseline.
    work_code = (
        "import time\n"
        "def _burn():\n"
        "    acc = 0\n"
        "    for i in range(1_500_000):\n"
        "        acc = (acc * 1664525 + 1013904223 + i) & 0xFFFFFFFF\n"
        "    return acc\n"
    )
    probe = _write(
        tmp_path,
        "tests/test_probe.py",
        work_code + "def test_burn():\n    t0 = time.monotonic()\n    assert _burn() >= 0\n    print(f'DT={time.monotonic() - t0:.6f}')\n",
    )
    plain_res = flaky.run_once("plain", [probe.relative_to(tmp_path).as_posix()], root=tmp_path, seed=1, pytest_args=("-s", "-q"))
    assert plain_res.returncode == 0
    m = re.search(r"DT=([0-9.]+)", plain_res.output)
    assert m is not None, plain_res.output
    threshold = float(m.group(1)) * 1.25
    tfile = _write(
        tmp_path,
        "tests/test_busy_flake.py",
        work_code + f"def test_tight_budget():\n    t0 = time.monotonic()\n    assert _burn() >= 0\n    assert (time.monotonic() - t0) < {threshold:.6f}\n",
    )
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=6, base_seed=3)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "FLAKY TEST" in out
    assert "kind=busy" in out


def test_flaky_slow_loop_detected_for_a_wait_counted_in_rounds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Twenty short waits take next to no time on a fast machine, and a quarter of a second on one that is held up."""
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_rounds.py", """import asyncio, time
def test_the_end_is_noticed():
    async def case():
        for _ in range(20):
            await asyncio.sleep(0.0001)
    begun = time.monotonic()
    asyncio.run(case())
    assert time.monotonic() - begun < 0.2
""")
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=60, max_runs=2, base_seed=10)
    out = capsys.readouterr().out
    assert rc == 1 and "FLAKY TEST" in out and "kind=slow-loop" in out


def test_nightly_part_reports_flips_and_writes_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _init_repo(tmp_path)
    counter = tmp_path / "count.txt"
    counter.write_text("0", encoding="utf-8")
    tfile = _write(
        tmp_path,
        "tests/test_flip_nightly.py",
        f"""
from pathlib import Path
def test_flips():
    p = Path({str(counter)!r})
    n = int(p.read_text()) + 1
    p.write_text(str(n))
    assert n != 2
""",
    )
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    rc = flaky.run_nightly_part("1/1", root=tmp_path, seed=1, busy_procs=0, files_override=[tfile.relative_to(tmp_path).as_posix()])
    assert rc == 1
    summary = summary_file.read_text(encoding="utf-8")
    assert "test_flips" in summary
    assert "passed" in summary and "failed" in summary
    assert "issues: write" in summary


def test_compare_outcomes_lists_only_flips() -> None:
    runs = [
        {"t_flip": "passed", "t_bad": "failed", "t_ok": "passed", "t_skip": "skipped"},
        {"t_flip": "failed", "t_bad": "failed", "t_ok": "passed", "t_skip": "skipped"},
        {"t_flip": "passed", "t_bad": "failed", "t_ok": "passed", "t_skip": "skipped"},
    ]
    flaky_list, always_bad = flaky.compare_outcomes(runs)
    assert flaky_list == [("t_flip", ["passed", "failed", "passed"])]
    assert always_bad == [("t_bad", ["failed", "failed", "failed"])]


def test_ci_and_nightly_workflows_and_contributing() -> None:
    ci = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    nightly = yaml.safe_load(NIGHTLY_YML.read_text(encoding="utf-8"))

    # CI flaky job: named "flaky (changed tests)", pinned SHAs, no retry / continue-on-error, in closing check.
    fjob = ci["jobs"]["flaky"]
    assert fjob["name"] == "flaky (changed tests)"
    assert not fjob.get("continue-on-error")
    assert "flaky" in ci["jobs"]["check"]["needs"]
    for step in fjob["steps"]:
        assert not step.get("continue-on-error")
        uses = step.get("uses")
        if uses:
            assert PINNED_SHA.match(uses), f"unpinned action: {uses}"
    assert any("--flaky" in s.get("run", "") for s in fjob["steps"])

    # Nightly workflow: schedule + dispatch, read-only, pinned SHAs, matches ci.yml Python version, 3 runs (1 busy).
    assert "schedule" in nightly[True] if True in nightly else "schedule" in nightly["on"]
    assert nightly["permissions"] == {"contents": "read"}
    assert nightly["env"]["PYTHON_VERSION"] == ci["env"]["PYTHON_VERSION"]
    njob = nightly["jobs"]["nightly-flaky"]
    assert njob["strategy"]["fail-fast"] is False
    parts = njob["strategy"]["matrix"]["part"]
    assert "core" in parts and "1/8" in parts and "8/8" in parts
    for step in njob["steps"]:
        uses = step.get("uses")
        if uses:
            assert PINNED_SHA.match(uses), f"unpinned action: {uses}"
    assert any("--nightly-part" in s.get("run", "") for s in njob["steps"])

    # CONTRIBUTING.md flaky section <= 25 lines and covers the key rules.
    text = CONTRIBUTING.read_text(encoding="utf-8")
    m = re.search(r"## Flaky tests\n(.*?)(?=\n## |\Z)", text, re.S)
    assert m is not None
    section = m.group(1).strip()
    assert len(section.splitlines()) <= 25
    for word in ("repeat", "clock", "order", "files", "ports", "threads", "logging", "environment", "queue", "lock", "timeout", "retry", "skip"):
        assert word in section.lower(), f"missing {word!r} in CONTRIBUTING.md flaky section"
