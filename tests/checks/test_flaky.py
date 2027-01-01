"""Tests for checks/flaky.py, scripts/check --flaky/--flaky-new, CI flaky parts, nightly workflow, and docs."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from checks import flaky

ROOT = Path(__file__).resolve().parents[2]
CI_YML = ROOT / ".github" / "workflows" / "ci.yml"
FLAKY_PART_YML = ROOT / ".github" / "workflows" / "flaky-part.yml"
NIGHTLY_YML = ROOT / ".github" / "workflows" / "nightly-flaky.yml"
CONTRIBUTING = ROOT / "CONTRIBUTING.md"
AGENTS = ROOT / "AGENTS.md"
PINNED_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _commit_all(root: Path, msg: str = "chore: update") -> str:
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", msg], check=True)
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(tmp_path: Path) -> str:
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@example.invalid"], check=True)
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    return _commit_all(tmp_path, "chore: init")


# ------------------------------------------------------------------ core helpers


def test_split_suites_never_mixes_core_and_root() -> None:
    suites = flaky.split_suites([
        "tests/test_a.py::test_1",
        "core-py/tests/test_c.py::test_2",
        "libs/x/tests/test_b.py",
    ])
    assert suites == [
        ("root", ["libs/x/tests/test_b.py", "tests/test_a.py::test_1"]),
        ("core", ["core-py/tests/test_c.py::test_2"]),
    ]


def test_default_min_rounds_covers_every_kind_in_run_cycle() -> None:
    assert "stall" in flaky.RUN_CYCLE
    assert flaky.DEFAULT_MIN_ROUNDS >= len(flaky.RUN_CYCLE)
    covered = {flaky.RUN_CYCLE[i % len(flaky.RUN_CYCLE)] for i in range(flaky.DEFAULT_MIN_ROUNDS)}
    assert covered == set(flaky.REQUIRED_KINDS)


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
    comp = flaky.choose_companions(["tests/test_target.py::test_one"], "root", all_tests, timings, seed=42, count=2)
    assert len(comp) == 2
    assert all(not c.startswith("core-py/") for c in comp)
    assert "tests/test_target.py" not in comp
    assert flaky.choose_companions(["tests/test_target.py::test_one"], "root", all_tests, timings, seed=42, count=2) == comp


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
                os.kill(pid, 0)
            raise RuntimeError("boom")
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


# ------------------------------------------------------------------ AST selection


def test_new_test_in_big_file_selects_only_new_test_and_its_params(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    big_lines = ["import pytest\n"]
    for i in range(40):
        big_lines.append(f"def test_old_{i}():\n    assert {i} == {i}\n")
    _write(tmp_path, "tests/test_big.py", "\n".join(big_lines))
    base = _commit_all(tmp_path, "test: add big file")

    # Insert a new parametrized test AND a new import used only by it, plus a blank line above existing tests.
    updated = (
        "import json\nimport pytest\n\n"
        "@pytest.mark.parametrize('val', [1, 2, 3])\n"
        "def test_brand_new(val):\n"
        "    assert json.loads(str(val)) == val\n\n"
        + "\n".join(big_lines[1:])
    )
    _write(tmp_path, "tests/test_big.py", updated)

    selectors, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert selectors == ["tests/test_big.py::test_brand_new"]

    plan, errors = flaky.build_plan(selectors, root=tmp_path, min_rounds=len(flaky.RUN_CYCLE), base_seed=1)
    assert errors == []
    assert plan["expected_nodeids"] == [
        "tests/test_big.py::test_brand_new[1]",
        "tests/test_big.py::test_brand_new[2]",
        "tests/test_big.py::test_brand_new[3]",
    ]


def test_changed_helper_and_fixture_select_only_users(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    src = """import pytest

def helper_a():
    return 1

def helper_b():
    return helper_a() + 1

@pytest.fixture
def fix_used():
    return 10

@pytest.fixture
def fix_child(fix_used):
    return fix_used + 1

def test_uses_helper_chain():
    assert helper_b() == 2

def test_uses_fixture_chain(fix_child):
    assert fix_child == 11

@pytest.mark.usefixtures("fix_used")
def test_uses_mark():
    assert True

def test_unrelated():
    assert 2 + 2 == 4
"""
    _write(tmp_path, "tests/test_deps.py", src)
    base = _commit_all(tmp_path, "test: add deps")

    # Change helper_a -> selects only test_uses_helper_chain (transitively via helper_b).
    _write(tmp_path, "tests/test_deps.py", src.replace("return 1\n", "return 1 + 0\n"))
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == ["tests/test_deps.py::test_uses_helper_chain"]

    # Change fix_used -> selects test_uses_fixture_chain and test_uses_mark, NOT test_unrelated.
    _write(tmp_path, "tests/test_deps.py", src.replace("return 10", "return 5 + 5"))
    sels2, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels2 == ["tests/test_deps.py::test_uses_fixture_chain", "tests/test_deps.py::test_uses_mark"]


def test_unclear_change_and_autouse_fixture_select_whole_file(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    src = """import pytest

@pytest.fixture(autouse=True)
def auto_setup():
    yield

def test_a():
    assert True

def test_b():
    assert True
"""
    _write(tmp_path, "tests/test_auto.py", src)
    base = _commit_all(tmp_path, "test: add autouse")

    _write(tmp_path, "tests/test_auto.py", src.replace("yield", "x = 1\n    yield"))
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == ["tests/test_auto.py"]

    # Dynamic lookup fallback.
    dyn = """def helper():
    return 1

def test_a():
    assert globals()["helper"]() == 1

def test_b():
    assert True
"""
    _write(tmp_path, "tests/test_dyn.py", dyn)
    base2 = _commit_all(tmp_path, "test: add dyn")
    _write(tmp_path, "tests/test_dyn.py", dyn.replace("return 1", "return 1 + 0"))
    sels2, _ = flaky.select_changed_tests(base=base2, root=tmp_path)
    assert sels2 == ["tests/test_dyn.py"]


def test_changed_conftest_selects_users_or_whole_scope_for_hooks(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    conftest = """import pytest

@pytest.fixture
def shared_val():
    return 7

def pytest_configure(config):
    pass
"""
    _write(tmp_path, "tests/conftest.py", conftest)
    _write(tmp_path, "tests/test_one.py", "def test_uses(shared_val):\n    assert shared_val == 7\ndef test_nope():\n    assert True\n")
    _write(tmp_path, "tests/sub/test_two.py", "def test_sub_uses(shared_val):\n    assert shared_val == 7\ndef test_sub_nope():\n    assert True\n")
    base = _commit_all(tmp_path, "test: add conftest")

    # Change fixture -> only tests that use shared_val across scope.
    _write(tmp_path, "tests/conftest.py", conftest.replace("return 7", "return 3 + 4"))
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == ["tests/sub/test_two.py::test_sub_uses", "tests/test_one.py::test_uses"]

    # Change pytest hook -> all files in scope.
    _write(tmp_path, "tests/conftest.py", conftest.replace("pass", "x = 1"))
    sels2, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels2 == ["tests/sub/test_two.py", "tests/test_one.py"]


def test_renamed_and_moved_tests_count_as_new(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_old.py", "def test_stay():\n    assert True\ndef test_rename_me():\n    assert True\ndef test_move_me():\n    assert True\n")
    base = _commit_all(tmp_path, "test: initial")

    _write(
        tmp_path,
        "tests/test_old.py",
        "def test_stay():\n    assert True\ndef test_renamed():\n    assert True\nclass TestBox:\n    def test_move_me(self):\n        assert True\n",
    )
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == ["tests/test_old.py::TestBox::test_move_me", "tests/test_old.py::test_renamed"]

    # Moved to another file.
    _write(tmp_path, "tests/test_moved.py", "def test_stay():\n    assert True\n")
    sels2, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_moved.py" in sels2


def test_changed_helper_imported_by_another_test_file_is_selected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_src.py", "def shared_fn():\n    return 42\ndef test_local():\n    assert True\n")
    _write(
        tmp_path,
        "tests/test_consumer.py",
        "from test_src import shared_fn\ndef test_uses_shared():\n    assert shared_fn() == 42\ndef test_other():\n    assert True\n",
    )
    base = _commit_all(tmp_path, "test: cross-file helper")
    _write(tmp_path, "tests/test_src.py", "def shared_fn():\n    return 40 + 2\ndef test_local():\n    assert True\n")
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == ["tests/test_consumer.py::test_uses_shared"]


def test_no_changed_tests_and_deleted_test_file_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_gone.py", "def test_gone():\n    assert True\n")
    base = _commit_all(tmp_path, "test: add gone")
    _write(tmp_path, "notes.txt", "docs only\n")
    (tmp_path / "tests" / "test_gone.py").unlink()
    rc = flaky.main(["--root", str(tmp_path), "--base", base])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no new or changed tests" in out


# ------------------------------------------------------------------ strict pass/fail rules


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


def test_running_out_of_time_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_ok.py", "import time\ndef test_slow_ok():\n    time.sleep(0.15)\n")
    rc = flaky.run_flaky(
        [tfile.relative_to(tmp_path).as_posix()],
        root=tmp_path,
        budget=0.6,
        max_runs=len(flaky.RUN_CYCLE),
        min_rounds=len(flaky.RUN_CYCLE),
        base_seed=1,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL" in out
    assert "stopped on" in out or "not proven steady" in out or "incomplete run" in out


def test_zero_rounds_completed_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_long.py", "import time\ndef test_long():\n    time.sleep(4)\n")
    rc = flaky.run_flaky(
        [tfile.relative_to(tmp_path).as_posix()],
        root=tmp_path,
        budget=0.5,
        max_runs=len(flaky.RUN_CYCLE),
        min_rounds=len(flaky.RUN_CYCLE),
        base_seed=1,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL" in out
    assert "0/" in out


def test_collection_error_and_nothing_collected_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    bad = _write(tmp_path, "tests/test_syntax.py", "def test_bad(\n")
    rc = flaky.run_flaky([bad.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30)
    out = capsys.readouterr().out
    assert rc == 1
    assert "collection failed" in out

    empty = _write(tmp_path, "tests/test_empty.py", "def helper():\n    return 1\n")
    rc2 = flaky.run_flaky([empty.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30)
    out2 = capsys.readouterr().out
    assert rc2 == 1
    assert "nothing collected" in out2


def test_skipped_everywhere_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    skip_file = _write(tmp_path, "tests/test_skip.py", "import pytest\ndef test_always_skipped():\n    pytest.skip('nope')\n")
    rc = flaky.run_flaky(
        [skip_file.relative_to(tmp_path).as_posix()],
        root=tmp_path,
        budget=60,
        max_runs=len(flaky.RUN_CYCLE),
        min_rounds=len(flaky.RUN_CYCLE),
        base_seed=1,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "not proven steady" in out
    assert "skipped" in out


def test_fewer_rounds_than_cycle_fails_even_if_min_rounds_lowered(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_few.py", "def test_a(): assert True\n")
    rc = flaky.run_flaky(
        [tfile.relative_to(tmp_path).as_posix()],
        root=tmp_path,
        budget=30,
        max_runs=2,
        min_rounds=2,
        base_seed=1,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "missing kind(s)" in out


def test_sound_file_passes_full_cycle(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_c1.py", "def test_c1(): assert True\n")
    _write(tmp_path, "tests/test_c2.py", "def test_c2(): assert True\n")
    tfile = _write(tmp_path, "tests/test_sound.py", "def test_a(): assert 1 + 1 == 2\ndef test_b(): assert 'x' * 2 == 'xx'\n")
    rc = flaky.run_flaky(
        [tfile.relative_to(tmp_path).as_posix()],
        root=tmp_path,
        budget=60,
        max_runs=len(flaky.RUN_CYCLE),
        min_rounds=len(flaky.RUN_CYCLE),
        base_seed=11,
    )
    assert rc == 0


# ------------------------------------------------------------------ flaky kinds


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
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=len(flaky.RUN_CYCLE), base_seed=100)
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
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=30, max_runs=len(flaky.RUN_CYCLE), base_seed=5)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FLAKY TEST" in out
    assert "kind=after-others" in out


def test_flaky_busy_is_one_of_the_kinds_and_named_in_the_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    tfile = _write(tmp_path, "tests/test_busy_flake.py", "import os\ndef test_tight_budget():\n    assert os.environ['FLAKY_KIND'] != 'busy'\n")
    rc = flaky.run_flaky([tfile.relative_to(tmp_path).as_posix()], root=tmp_path, budget=60, max_runs=len(flaky.RUN_CYCLE), base_seed=3, busy_procs=1)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "FLAKY TEST" in out
    assert "kind=busy" in out


def test_flaky_slow_loop_detected_for_a_wait_counted_in_rounds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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


def test_stall_breaks_fixed_short_wait_while_plain_slow_loop_and_busy_pass(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    thread_wait = _write(
        tmp_path,
        "tests/test_thread_short_wait.py",
        """import threading, time
def test_fixed_thread_wait():
    done = threading.Event()
    t = threading.Thread(target=lambda: (time.sleep(0.02), done.set()), daemon=True)
    t.start()
    try:
        assert done.wait(timeout=0.1)
    finally:
        t.join(timeout=2.0)
""",
    )
    async_wait = _write(
        tmp_path,
        "tests/test_async_short_wait.py",
        """import asyncio
def test_fixed_async_wait():
    async def case():
        async def work():
            await asyncio.sleep(0.02)
        await asyncio.wait_for(work(), timeout=0.1)
    asyncio.run(case())
""",
    )
    for tfile in (thread_wait, async_wait):
        rel = tfile.relative_to(tmp_path).as_posix()
        for kind in ("plain", "slow-loop", "busy"):
            res = flaky.run_once(kind, [rel], root=tmp_path, seed=42, busy_procs=1, timeout=30)
            assert res.returncode == 0, f"{rel} failed under {kind}: {res.output}"
        stall_res = flaky.run_once("stall", [rel], root=tmp_path, seed=42, timeout=30)
        assert stall_res.returncode != 0, f"{rel} unexpectedly passed under stall"


# ------------------------------------------------------------------ exceptions & parts verification


def test_exceptions_are_loaded_printed_and_validated(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/slow/test_browser_like.py",
        "import pytest\ndef test_skip():\n    pytest.skip('no browser')\n",
    )
    exc_file = _write(
        tmp_path,
        "exceptions.toml",
        '[[exception]]\npattern = "tests/slow/test_browser_like.py"\nreason = "Needs a real browser"\n',
    )
    rc = flaky.run_flaky(
        ["tests/slow/test_browser_like.py"],
        root=tmp_path,
        exceptions_path=exc_file,
        min_rounds=len(flaky.RUN_CYCLE),
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "exempt tests/slow/test_browser_like.py" in out
    assert "Needs a real browser" in out

    # Malformed and folder-wide exceptions must fail.
    for bad_toml, match in (
        ('[[exception]]\npattern = "tests/a.py"\nreason = ""\n', "reason"),
        ('[[exception]]\npattern = "a.py"\nreason = "r"\nextra = 1\n', "unknown key"),
        ('[[exception]]\npattern = "tests/slow/"\nreason = "folder"\n', "folder-wide"),
        ('[[exception]]\npattern = "tests/slow"\nreason = "folder no slash"\n', "folder-wide"),
        ('[[exception]]\npattern = "tests/*.py"\nreason = "glob"\n', "glob"),
        ('[[exception]]\npattern = "/abs/test_a.py"\nreason = "abs"\n', "repo-relative"),
    ):
        bad_exc = _write(tmp_path, "bad.toml", bad_toml)
        with pytest.raises(ValueError, match=match):
            flaky.load_exceptions(bad_exc)

    # Parametrized nodeid with brackets is allowed.
    param_exc = _write(
        tmp_path,
        "param.toml",
        '[[exception]]\npattern = "tests/a.py::test_x[1]"\nreason = "single param"\n',
    )
    assert flaky.load_exceptions(param_exc)[0].pattern == "tests/a.py::test_x[1]"

    # Repo exceptions file itself is valid and has no folder-wide patterns.
    repo_excs = flaky.load_exceptions(flaky.EXCEPTIONS_PATH)
    assert repo_excs and all(not e.pattern.endswith("/") for e in repo_excs)


def test_parts_plan_run_and_verify_end_to_end(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/test_p.py", "def test_one(): assert True\ndef test_two(): assert True\n")
    plan, errs = flaky.build_plan(
        ["tests/test_p.py::test_one", "tests/test_p.py::test_two"],
        root=tmp_path,
        parts=4,
        target_seconds=None,
        min_rounds=len(flaky.RUN_CYCLE),
        base_seed=5,
    )
    assert errs == []
    assert plan["parts"] == 4
    reports = [flaky.run_plan_part(f"{i}/4", plan, root=tmp_path, budget=60, busy_procs=1) for i in range(1, 5)]
    assert flaky.verify_reports(plan, reports, 4) == []

    # Missing part fails.
    assert any("missing part" in e for e in flaky.verify_reports(plan, reports[:3], 4))
    # Duplicate part fails.
    assert any("duplicate part" in e for e in flaky.verify_reports(plan, [reports[0], reports[0], reports[2], reports[3]], 4))
    # Dropped test-round fails.
    dropped = [dict(r) for r in reports]
    first_nid = next(iter(dropped[0]["executed"]))
    dropped[0] = {**dropped[0], "executed": {**dropped[0]["executed"], first_nid: dropped[0]["executed"][first_nid][1:]}}
    assert any("incomplete run" in e for e in flaky.verify_reports(plan, dropped, 4))
    # Dropped passing count / missing kind fails.
    short = [dict(r) for r in reports]
    short[0] = {**short[0], "passed": {}}
    assert any("not proven steady" in e for e in flaky.verify_reports(plan, short, 4))
    # Non-zero exitstatus fails.
    failed_part = [dict(r) for r in reports]
    failed_part[1] = {**failed_part[1], "exitstatus": 1, "error": "timed out"}
    assert any("part 2/4 failed" in e for e in flaky.verify_reports(plan, failed_part, 4))


# ------------------------------------------------------------------ nightly & workflows & docs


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


def test_scripts_check_flaky_new_cli_validation() -> None:
    bash = shutil.which("bash")
    assert bash is not None
    for bad in (
        ["--flaky-new", "--part", "checks"],
        ["--flaky-new", "--lib", "onmysayso-lua"],
        ["--flaky-new", "tests/test_a.py"],
    ):
        res = subprocess.run([bash, str(ROOT / "scripts" / "check"), *bad], capture_output=True, text=True, check=False)
        assert res.returncode == 2, bad


def test_ci_and_nightly_workflows_and_docs() -> None:
    ci = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    fpart = yaml.safe_load(FLAKY_PART_YML.read_text(encoding="utf-8"))
    nightly = yaml.safe_load(NIGHTLY_YML.read_text(encoding="utf-8"))

    # CI flaky plan -> dynamic matrix calling flaky-part.yml -> artifact verify in `check`.
    pjob = ci["jobs"]["flaky-plan"]
    assert not pjob.get("continue-on-error")
    assert "flaky-plan" in ci["jobs"]["check"]["needs"]
    assert "flaky" in ci["jobs"]["check"]["needs"]
    assert "plan" not in pjob.get("outputs", {})
    assert "shards" in pjob["outputs"] and "parts" in pjob["outputs"]
    plan_run = next(s["run"] for s in pjob["steps"] if "checks.flaky plan" in s.get("run", ""))
    assert "$RUNNER_TEMP/base" in plan_run and "--exceptions" in plan_run and "--bootstrap" in plan_run
    assert any(s.get("uses", "").startswith("actions/upload-artifact@") for s in pjob["steps"])
    for step in pjob["steps"]:
        assert not step.get("continue-on-error")
        uses = step.get("uses")
        if uses:
            assert PINNED_SHA.match(uses), f"unpinned action: {uses}"

    fjob = ci["jobs"]["flaky"]
    assert fjob["uses"] == "./.github/workflows/flaky-part.yml"
    assert "needs.flaky-plan.outputs.shards" in str(fjob["strategy"]["matrix"]["part"])
    assert fjob["strategy"]["fail-fast"] is False
    assert "plan" not in fjob.get("with", {})

    assert fpart["env"]["PYTHON_VERSION"] == ci["env"]["PYTHON_VERSION"]
    assert fpart["permissions"] == {"contents": "read"}
    assert "outputs" not in fpart
    assert any(s.get("uses", "").startswith("actions/download-artifact@") for s in fpart["jobs"]["run"]["steps"])
    assert any(s.get("uses", "").startswith("actions/upload-artifact@") for s in fpart["jobs"]["run"]["steps"])
    part_run = next(s["run"] for s in fpart["jobs"]["run"]["steps"] if "checks.flaky part" in s.get("run", ""))
    assert "$RUNNER_TEMP/base" in part_run
    for step in fpart["jobs"]["run"]["steps"]:
        assert not step.get("continue-on-error")
        uses = step.get("uses")
        if uses:
            assert PINNED_SHA.match(uses), f"unpinned action: {uses}"

    closing_steps = ci["jobs"]["check"]["steps"]
    assert any(s.get("uses", "").startswith("actions/download-artifact@") and s.get("with", {}).get("name") == "flaky-plan" for s in closing_steps)
    assert any(s.get("uses", "").startswith("actions/download-artifact@") and s.get("with", {}).get("pattern") == "flaky-report-*" for s in closing_steps)
    verify_step = next(s for s in closing_steps if s.get("name") == "Every selected flaky test completed required rounds")
    assert "checks.flaky verify" in verify_step["run"]
    assert "$RUNNER_TEMP/base" in verify_step["run"]
    assert "FLAKY_PLAN" not in verify_step.get("env", {})
    assert not any(k.startswith("FLAKY_REPORT_") for k in verify_step.get("env", {}))

    # Verify closing needs step rejects skipped flaky matrix job.
    needs_step = next(s for s in closing_steps if s.get("name") == "Every required job succeeded")
    env_ok = {**os.environ, **{k: "success" for k in needs_step["env"]}}
    env_bad = {**env_ok, "R_flaky": "skipped"}
    res = subprocess.run(["bash", "-euo", "pipefail", "-c", needs_step["run"]], cwd=ROOT, env=env_bad, capture_output=True, text=True)
    assert res.returncode != 0

    # Nightly workflow invariants.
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

    # Docs mention --flaky-new and CONTRIBUTING flaky section stays concise with key terms.
    agents_text = AGENTS.read_text(encoding="utf-8")
    assert "--flaky-new" in agents_text and "flaky_exceptions.toml" in agents_text

    text = CONTRIBUTING.read_text(encoding="utf-8")
    assert "--flaky-new" in text and "flaky_exceptions.toml" in text
    m = re.search(r"## Flaky tests\n(.*?)(?=\n## |\Z)", text, re.S)
    assert m is not None
    section = m.group(1).strip()
    assert len(section.splitlines()) <= 25
    for word in ("repeat", "clock", "order", "files", "ports", "threads", "logging", "environment", "queue", "lock", "timeout", "retry", "skip"):
        assert word in section.lower(), f"missing {word!r} in CONTRIBUTING.md flaky section"


# ------------------------------------------------------------------ review hole regressions


def test_selection_catches_helpers_and_data_files(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "core-py/tests"]\n')
    _write(tmp_path, "core-py/tests/call_rig.py", "def make(): return 1\n")
    _write(tmp_path, "core-py/tests/test_rig_user.py", "import call_rig\ndef test_a(): assert call_rig.make() == 1\n")
    _write(tmp_path, "tests/rig.py", "VAL = 2\n")
    _write(tmp_path, "tests/test_uses_rig.py", "import rig\ndef test_b(): assert rig.VAL == 2\n")
    _write(tmp_path, "tests/helpers/hmod.py", "K = 3\n")
    _write(tmp_path, "tests/test_uses_helper.py", "from helpers import hmod\ndef test_c(): assert hmod.K == 3\n")
    _write(tmp_path, "tests/data/items.txt", "alpha\n")
    _write(tmp_path, "tests/test_reads_data.py", "from pathlib import Path\nP = Path(__file__).parent / 'data' / 'items.txt'\ndef test_d(): pass\n")
    base = _commit_all(tmp_path, "test: helpers and data")

    _write(tmp_path, "core-py/tests/call_rig.py", "def make(): return 1 + 0\n")
    _write(tmp_path, "tests/rig.py", "VAL = 1 + 1\n")
    _write(tmp_path, "tests/helpers/hmod.py", "K = 1 + 2\n")
    _write(tmp_path, "tests/data/items.txt", "beta\n")
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == [
        "core-py/tests/test_rig_user.py",
        "tests/test_reads_data.py",
        "tests/test_uses_helper.py",
        "tests/test_uses_rig.py",
    ]


def test_selection_catches_autouse_dep_pytestmark_getfixturevalue_and_fixture_name(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    # 1. autouse depending on a changed helper
    src_auto = "import pytest\ndef _prep(): return 1\n@pytest.fixture(autouse=True)\ndef auto(): _prep()\ndef test_a(): pass\ndef test_b(): pass\n"
    _write(tmp_path, "tests/test_auto_dep.py", src_auto)
    # 2. module pytestmark usefixtures
    src_pm = "import pytest\n@pytest.fixture\ndef fx(): return 1\npytestmark = pytest.mark.usefixtures('fx')\ndef test_a(): pass\ndef test_b(): pass\n"
    _write(tmp_path, "tests/test_pm.py", src_pm)
    # 3. class usefixtures
    src_cls = "import pytest\n@pytest.fixture\ndef fx(): return 1\n@pytest.mark.usefixtures('fx')\nclass TestC:\n    def test_1(self): pass\ndef test_out(): pass\n"
    _write(tmp_path, "tests/test_cls_fx.py", src_cls)
    # 4. request.getfixturevalue
    src_gfv = "import pytest\n@pytest.fixture\ndef fx(): return 1\ndef test_g(request): assert request.getfixturevalue('fx') == 1\ndef test_no(): pass\n"
    _write(tmp_path, "tests/test_gfv.py", src_gfv)
    # 5. fixture(name=...)
    src_name = "import pytest\n@pytest.fixture(name='aliased')\ndef _impl(): return 1\ndef test_u(aliased): assert aliased == 1\ndef test_no(): pass\n"
    _write(tmp_path, "tests/test_fname.py", src_name)
    base = _commit_all(tmp_path, "test: fixture edge cases")

    _write(tmp_path, "tests/test_auto_dep.py", src_auto.replace("return 1", "return 1 + 0"))
    _write(tmp_path, "tests/test_pm.py", src_pm.replace("return 1", "return 1 + 0"))
    _write(tmp_path, "tests/test_cls_fx.py", src_cls.replace("return 1", "return 1 + 0"))
    _write(tmp_path, "tests/test_gfv.py", src_gfv.replace("return 1", "return 1 + 0"))
    _write(tmp_path, "tests/test_fname.py", src_name.replace("return 1", "return 1 + 0"))
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_auto_dep.py" in sels
    assert "tests/test_pm.py" in sels
    assert "tests/test_cls_fx.py::TestC::test_1" in sels
    assert "tests/test_cls_fx.py::test_out" not in sels
    assert "tests/test_gfv.py::test_g" in sels
    assert "tests/test_gfv.py::test_no" not in sels
    assert "tests/test_fname.py::test_u" in sels
    assert "tests/test_fname.py::test_no" not in sels


def test_selection_catches_syntax_shapes_imported_tests_and_non_ascii(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "tests/helpers/ext.py", "def test_ext(): assert True\n")
    src_shapes = (
        "import unittest\n"
        "def test_keep(): assert True\n"
        "class MyMixin:\n    def helper(self): return 1\n"
        "class TestChild(MyMixin):\n    def test_m(self): assert self.helper() == 1\n"
        "class TestBase:\n    def helper(self): return 2\n"
        "class TestSub(TestBase):\n    def test_s(self): assert self.helper() == 2\n"
        "class OuterSuite(unittest.TestCase):\n    def test_u(self): self.assertEqual(1, 1)\n"
        "def make_test():\n    def _t(): assert True\n    return _t\n"
        "test_dyn = make_test()\n"
    )
    _write(tmp_path, "tests/test_shapes.py", src_shapes)
    _write(tmp_path, "tests/test_café.py", "def test_old(): assert True\n")
    base = _commit_all(tmp_path, "test: shapes")

    # TestCase subclass with other name, mixin, test subclass, factory assignment, imported test,
    # def testNew, nested class, non-ASCII file name.
    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes.replace("return 1", "return 1 + 0"))
    _write(tmp_path, "tests/test_imp.py", "from helpers.ext import test_ext\n")
    _write(tmp_path, "tests/test_café.py", "def test_old(): assert True\ndef testNew(): assert True\n")
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_imp.py" in sels
    assert "tests/test_café.py::testNew" in sels

    # In-place changes inside existing files.
    base2 = _commit_all(tmp_path, "test: shapes2")
    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes.replace("self.assertEqual(1, 1)", "self.assertEqual(2, 2)"))
    assert "tests/test_shapes_mixin.py" in flaky.select_changed_tests(base=base2, root=tmp_path)[0]

    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes.replace("return 1", "return 2"))
    assert "tests/test_shapes_mixin.py" in flaky.select_changed_tests(base=base2, root=tmp_path)[0]

    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes.replace("return 2\n", "return 2 + 0\n"))
    assert "tests/test_shapes_mixin.py" in flaky.select_changed_tests(base=base2, root=tmp_path)[0]

    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes.replace("test_dyn = make_test()", "test_dyn = make_test()  # changed\ntest_dyn2 = make_test()"))
    assert "tests/test_shapes_mixin.py" in flaky.select_changed_tests(base=base2, root=tmp_path)[0]

    _write(tmp_path, "tests/test_shapes_mixin.py", src_shapes + "\nclass TestOuter:\n    class TestInner:\n        def test_n(self): assert True\n")
    assert "tests/test_shapes_mixin.py" in flaky.select_changed_tests(base=base2, root=tmp_path)[0]


def test_sharding_sizes_matrix_from_timings_and_splits_slow_file(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    nodeids: list[str] = []
    timings: dict[str, float] = {}
    for i in range(29):
        fp = f"tests/test_slow_{i}.py"
        _write(tmp_path, fp, "def test_a(): assert True\ndef test_b(): assert True\n")
        nodeids.extend([f"{fp}::test_a", f"{fp}::test_b"])
        timings[fp] = 10.0  # 29 files * 10s = 290s total per round

    shards = flaky._build_shards(
        nodeids,
        total_rounds=18,
        outer_seed=1,
        timings=timings,
        total_by_file={nodeid_file: 2 for nodeid_file in timings},
        parts=None,
        target_seconds=180.0,
    )
    assert len(shards) > 4
    assert all(s["est_seconds"] <= 180.0 for s in shards)
    # Every (nodeid, round) assigned exactly once.
    assigned = [
        (nid, b["round"])
        for s in shards
        for b in s["batches"]
        for nid in b["nodeids"]
    ]
    assert len(assigned) == len(nodeids) * 18
    assert len(set(assigned)) == len(assigned)
    # For order rounds on normal files, both tests in the file stay together.
    for s in shards:
        for b in s["batches"]:
            if b["kind"] == "order":
                assert len(b["nodeids"]) == 2

    # A single file whose busy round exceeds target_seconds splits across shards.
    huge_shards = flaky._build_shards(
        ["tests/test_huge.py::test_1", "tests/test_huge.py::test_2", "tests/test_huge.py::test_3"],
        total_rounds=1,
        outer_seed=1,
        timings={"tests/test_huge.py": 300.0},
        total_by_file={"tests/test_huge.py": 3},
        parts=None,
        target_seconds=180.0,
    )
    assert len(huge_shards) >= 2


def test_marker_skip_and_xfail_reported_not_proven_and_do_not_block(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/test_markers.py",
        """import pytest

@pytest.mark.skip(reason="not on this platform")
def test_skip_mark():
    assert False

@pytest.mark.skipif(True, reason="linux only")
def test_skipif_mark():
    assert False

@pytest.mark.xfail(reason="known upstream issue")
def test_xfail_mark():
    assert False

def test_real():
    assert True
""",
    )
    rc = flaky.run_flaky(["tests/test_markers.py"], root=tmp_path, budget=60, max_runs=len(flaky.RUN_CYCLE), min_rounds=len(flaky.RUN_CYCLE), base_seed=1)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "proven 1 test(s)" in out
    assert "3 skipped/xfail by marker, not proven" in out
    assert "test_skip_mark" in out and "test_skipif_mark" in out and "test_xfail_mark" in out


def test_uncollected_test_file_fails_gate(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "stray/test_hidden.py", "def test_never_runs(): assert True\n")
    with pytest.raises(ValueError, match="outside collected pytest folders"):
        flaky.select_changed_tests(base="HEAD", root=tmp_path)


def test_flaky_new_requires_origin_main_and_refuses_lower_rounds(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    # Without origin/main, flaky --flaky-new fails instead of comparing to HEAD.
    assert flaky.main(["--root", str(tmp_path), "--flaky-new"]) == 2
    # Lower --min-rounds or --runs refused (SystemExit(2) from argparse.error).
    with pytest.raises(SystemExit) as exc1:
        flaky.main(["--root", str(tmp_path), "--flaky-new", "--min-rounds", "1"])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        flaky.main(["--root", str(tmp_path), "--flaky-new", "--runs", "2"])
    assert exc2.value.code == 2

    # Same through scripts/check.
    bash = shutil.which("bash")
    assert bash is not None
    for bad in (["--flaky-new", "--min-rounds", "1"], ["--flaky-new", "--runs", "2"]):
        res = subprocess.run([bash, str(ROOT / "scripts" / "check"), *bad], capture_output=True, text=True, check=False)
        assert res.returncode == 2, bad


def test_cross_file_aliases_module_imports_reexports_local_imports_and_new_module(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/test_src.py",
        "def shared_fn():\n    return 1\nclass BaseUnit:\n    pass\ndef test_local():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_alias.py",
        "from test_src import shared_fn as helper\ndef test_uses_alias():\n    assert helper() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_modqual.py",
        "import test_src as ts\ndef test_uses_mod():\n    assert ts.shared_fn() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_reexport.py",
        "from test_src import shared_fn as re_fn\ndef test_noop():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_leaf.py",
        "from test_reexport import re_fn as leaf_fn\ndef test_uses_reexport():\n    assert leaf_fn() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_star_reexport.py",
        "from test_src import *\ndef test_noop():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_star_leaf.py",
        "from test_star_reexport import shared_fn\ndef test_uses_star_leaf():\n    assert shared_fn() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_local_imp.py",
        "def test_has_local_import():\n    from test_src import shared_fn as lf\n    assert lf() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_local_helper_imp.py",
        "def _load():\n    from test_src import shared_fn\n    return shared_fn()\ndef test_calls_loader():\n    assert _load() == 1\ndef test_other():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_auto_imp.py",
        "import pytest\nfrom test_src import shared_fn\n@pytest.fixture(autouse=True)\ndef _boot():\n    shared_fn()\ndef test_a():\n    assert True\ndef test_b():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_cls_auto_imp.py",
        "import pytest\nfrom test_src import shared_fn\nclass TestBox:\n    @pytest.fixture(autouse=True)\n    def _init(self):\n        self._cfg()\n    def _cfg(self):\n        return shared_fn()\n    def test_1(self):\n        assert True\ndef test_outside():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_uses_new_mod.py",
        "from test_new_helper import extra\ndef test_uses_new():\n    assert extra() == 9\ndef test_other():\n    assert True\n",
    )
    base = _commit_all(tmp_path, "test: cross-file graph")

    _write(
        tmp_path,
        "tests/test_src.py",
        "def shared_fn():\n    return 0 + 1\nclass BaseUnit:\n    pass\ndef test_local():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/test_new_helper.py",
        "def extra():\n    return 9\ndef test_new_local():\n    assert True\n",
    )
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_alias.py::test_uses_alias" in sels
    assert "tests/test_alias.py::test_other" not in sels
    assert "tests/test_modqual.py::test_uses_mod" in sels
    assert "tests/test_modqual.py::test_other" not in sels
    assert "tests/test_leaf.py::test_uses_reexport" in sels
    assert "tests/test_leaf.py::test_other" not in sels
    assert "tests/test_star_reexport.py" in sels
    assert "tests/test_star_leaf.py::test_uses_star_leaf" in sels
    assert "tests/test_star_leaf.py::test_other" not in sels
    assert "tests/test_local_imp.py::test_has_local_import" in sels
    assert "tests/test_local_imp.py::test_other" not in sels
    assert "tests/test_local_helper_imp.py::test_calls_loader" in sels
    assert "tests/test_local_helper_imp.py::test_other" not in sels
    assert "tests/test_auto_imp.py" in sels
    assert "tests/test_cls_auto_imp.py::TestBox::test_1" in sels
    assert "tests/test_cls_auto_imp.py::test_outside" not in sels
    assert "tests/test_new_helper.py" in sels
    assert "tests/test_uses_new_mod.py::test_uses_new" in sels
    assert "tests/test_uses_new_mod.py::test_other" not in sels


def test_descendant_and_same_conftest_fixture_chains(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    parent_cf = """import pytest

@pytest.fixture
def shared():
    return 1

@pytest.fixture
def parent_derived(shared):
    return shared + 10
"""
    _write(tmp_path, "tests/conftest.py", parent_cf)
    _write(
        tmp_path,
        "tests/test_parent.py",
        "def test_uses_derived(parent_derived):\n    assert parent_derived == 11\ndef test_nope():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/sub/conftest.py",
        "import pytest\n@pytest.fixture\ndef child(shared):\n    return shared + 100\n",
    )
    _write(
        tmp_path,
        "tests/sub/test_sub.py",
        "def test_uses_child(child):\n    assert child == 101\ndef test_nope():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/sub_auto/conftest.py",
        "import pytest\n@pytest.fixture(autouse=True)\ndef auto_sub(shared):\n    return shared\n",
    )
    _write(tmp_path, "tests/sub_auto/test_auto.py", "def test_a():\n    assert True\ndef test_b():\n    assert True\n")
    base = _commit_all(tmp_path, "test: conftest chains")

    _write(tmp_path, "tests/conftest.py", parent_cf.replace("return 1", "return 0 + 1"))
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_parent.py::test_uses_derived" in sels
    assert "tests/test_parent.py::test_nope" not in sels
    assert "tests/sub/test_sub.py::test_uses_child" in sels
    assert "tests/sub/test_sub.py::test_nope" not in sels
    assert "tests/sub_auto/test_auto.py" in sels


@pytest.mark.parametrize(
    ("name", "old_src", "new_src", "expected"),
    [
        (
            "getattr",
            "import sys\ndef helper(): return 1\ndef test_a(): assert getattr(sys.modules[__name__], 'helper')() == 1\ndef test_b(): assert True\n",
            "import sys\ndef helper(): return 0 + 1\ndef test_a(): assert getattr(sys.modules[__name__], 'helper')() == 1\ndef test_b(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "pytest_plugins",
            "pytest_plugins = []\ndef test_a(): assert True\ndef test_b(): assert True\n",
            "pytest_plugins = ['plug_mod']\ndef test_a(): assert True\ndef test_b(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "xunit_module",
            "STATE = []\ndef setup_module(module): STATE.append(1)\ndef test_a(): assert True\ndef test_b(): assert True\n",
            "STATE = []\ndef setup_module(module): STATE.append(2)\ndef test_a(): assert True\ndef test_b(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "xunit_class_helper",
            "class TestSuite:\n    def setup_method(self): self._prep()\n    def _prep(self): self.x = 1\n    def test_1(self): assert self.x == 1\ndef test_outside(): assert True\n",
            "class TestSuite:\n    def setup_method(self): self._prep()\n    def _prep(self): self.x = 2\n    def test_1(self): assert self.x == 1\ndef test_outside(): assert True\n",
            ["tests/test_case.py::TestSuite::test_1"],
        ),
        (
            "removed_side_effect_import",
            "import os\ndef test_a(): assert True\ndef test_b(): assert True\n",
            "def test_a(): assert True\ndef test_b(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "star_import_swap",
            "from one_mod import *\ndef test_a(): assert True\n",
            "from two_mod import *\ndef test_a(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "indirect_testcase_subclass",
            "import unittest\nclass BaseCase(unittest.TestCase):\n    VAL = 1\n    def test_val(self): self.assertEqual(self.VAL, self.VAL)\nclass ChildCase(BaseCase):\n    VAL = 2\ndef test_unrelated(): assert True\n",
            "import unittest\nclass BaseCase(unittest.TestCase):\n    VAL = 1\n    def test_val(self): self.assertEqual(self.VAL, self.VAL)\nclass ChildCase(BaseCase):\n    VAL = 3\ndef test_unrelated(): assert True\n",
            ["tests/test_case.py"],
        ),
        (
            "class_autouse_helper",
            "import pytest\nclass TestSuite:\n    @pytest.fixture(autouse=True)\n    def initialize(self): self.configure()\n    def configure(self): self.x = 1\n    def test_1(self): assert self.x == 1\ndef test_outside(): assert True\n",
            "import pytest\nclass TestSuite:\n    @pytest.fixture(autouse=True)\n    def initialize(self): self.configure()\n    def configure(self): self.x = 2\n    def test_1(self): assert self.x == 1\ndef test_outside(): assert True\n",
            ["tests/test_case.py::TestSuite::test_1"],
        ),
    ],
)
def test_dynamic_getattr_implicit_hooks_side_effect_removal_star_swap_and_testcase_subclass(
    tmp_path: Path, name: str, old_src: str, new_src: str, expected: list[str]
) -> None:
    _init_repo(tmp_path)
    if name == "pytest_plugins":
        _write(tmp_path, "tests/plug_mod.py", "")
    elif name == "star_import_swap":
        _write(tmp_path, "tests/one_mod.py", "A = 1\n")
        _write(tmp_path, "tests/two_mod.py", "A = 1\n")
    _write(tmp_path, "tests/test_case.py", old_src)
    base = _commit_all(tmp_path, f"test: {name}")
    _write(tmp_path, "tests/test_case.py", new_src)
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert sels == expected


def test_cross_file_imported_testcase_subclass_selects_whole_importer(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/test_tc_src.py",
        "import unittest\nclass SharedCase(unittest.TestCase):\n    def test_one(self): self.assertEqual(1, 1)\n",
    )
    _write(
        tmp_path,
        "tests/test_tc_imp.py",
        "from test_tc_src import SharedCase\ndef test_other(): assert True\n",
    )
    base = _commit_all(tmp_path, "test: tc import")
    _write(
        tmp_path,
        "tests/test_tc_src.py",
        "import unittest\nclass SharedCase(unittest.TestCase):\n    def test_one(self): self.assertEqual(2, 2)\n",
    )
    sels, _ = flaky.select_changed_tests(base=base, root=tmp_path)
    assert "tests/test_tc_imp.py" in sels


def test_same_file_sibling_order_flake_is_caught_and_exempt_param_is_not_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _init_repo(tmp_path)
    _write(
        tmp_path,
        "tests/test_sib.py",
        """STATE = []
def test_polluter():
    STATE.append(1)
def test_new():
    assert STATE == []
""",
    )
    _write(tmp_path, "tests/test_c1.py", "def test_c1(): assert True\n")
    rc = flaky.run_flaky(["tests/test_sib.py::test_new"], root=tmp_path, budget=60, max_runs=len(flaky.RUN_CYCLE), base_seed=3)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "FLAKY TEST" in out
    assert "test_polluter" in out

    # Exempting one failing parameter of a parametrized test runs only the non-exempt parameter.
    _write(
        tmp_path,
        "tests/test_param_exc.py",
        "import pytest\n@pytest.mark.parametrize('v', ['bad', 'good'])\ndef test_p(v):\n    assert v == 'good'\n",
    )
    exc = _write(
        tmp_path,
        "exc.toml",
        '[[exception]]\npattern = "tests/test_param_exc.py::test_p[bad]"\nreason = "known issue"\n',
    )
    plan, errs = flaky.build_plan(["tests/test_param_exc.py"], root=tmp_path, parts=1, min_rounds=1, max_runs=1, exceptions_path=exc, base_seed=1)
    assert errs == []
    assert plan["expected_nodeids"] == ["tests/test_param_exc.py::test_p[good]"]
    assert "tests/test_param_exc.py::test_p[bad]" not in plan.get("siblings_by_file", {}).get("tests/test_param_exc.py", [])
    report = flaky.run_plan_part("1/1", plan, root=tmp_path, budget=30)
    assert report["exitstatus"] == 0, report


def test_stall_allowance_resets_per_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _init_repo(tmp_path)
    tfile = _write(
        tmp_path,
        "tests/test_many_stall.py",
        """import threading, time
def _short_wait():
    done = threading.Event()
    t = threading.Thread(target=lambda: (time.sleep(0.02), done.set()), daemon=True)
    t.start()
    try:
        return done.wait(timeout=0.1)
    finally:
        t.join(timeout=2.0)

def test_1():
    time.sleep(0.05)

def test_2():
    time.sleep(0.05)

def test_3():
    assert _short_wait()
""",
    )
    monkeypatch.setattr(flaky, "STALL_MAX_TOTAL_S", 0.3)
    monkeypatch.setattr(flaky, "STALL_MS", (250, 260))
    res = flaky.run_once("stall", [tfile.relative_to(tmp_path).as_posix()], root=tmp_path, seed=42, timeout=30)
    assert res.returncode != 0, f"expected test_3 to fail under stall after earlier tests exhausted 0.3s cap: {res.output}"
    assert "tests/test_many_stall.py::test_3" in res.failed


def test_every_part_saves_its_report_under_its_own_name() -> None:
    """The closing job downloads all reports into one folder: one shared file name would mangle them."""
    text = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "flaky-part.yml").read_text(encoding="utf-8")
    assert "/flaky-part.json" not in text and text.count("${{ steps.slug.outputs.name }}.json") == 2
    assert "id: slug" in text
