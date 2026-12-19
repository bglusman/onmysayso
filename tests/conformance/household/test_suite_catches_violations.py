"""The household suite must fail on a core that breaks a rule: run its cases against ``reference_core.py`` (a small
correct core) and against that core with one seeded violation, and check the case for that rule fails.

Also checks the harness itself: a scrubbed core environment, and a wrapped ``--server-cmd`` that leaves no process behind.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from household_harness import Household, core_env

HERE = Path(__file__).resolve().parent
SUITE = HERE / "test_household.py"
CORE = HERE / "reference_core.py"


def core_cmd(*extra: str) -> str:
    return shlex.join([sys.executable, str(CORE), "--port", "{port}", "--config", "{config}", *extra])


def run_suite(select: str, *extra: str) -> subprocess.CompletedProcess[str]:
    keep = ("CONFORMANCE_TIME_SLACK",)  # the cancel bound's slack applies to the inner run too
    env = {k: v for k, v in os.environ.items()
           if (not k.startswith("CONFORMANCE_") or k in keep) and k != "PYTEST_ADDOPTS"}
    cmd = [sys.executable, "-m", "pytest", str(SUITE), "-q", "-p", "no:cacheprovider", "-k", select,
           "--rootdir", str(HERE), "-o", "addopts=--import-mode=importlib", "-rf", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env, check=False)


CASES = [
    ("kidcanned", "test_lower_ceiling_never_sees_higher_context"),
    ("kidhosted", "test_lower_ceiling_never_sees_higher_context"),
    ("timer_instant", "test_timer_survives_core_kill"),
    ("otr_log", "test_off_the_record_stores_nothing_and_stays_local"),
    ("privhosted", "test_private_turn_stays_on_the_local_brain"),
    ("nostream", "test_cancel_mid_reply"),
    ("serial", "test_two_clients_interleaved_without_crosstalk"),
    ("histtier", "test_multi_turn_history_stays_with_its_speaker"),
]


@pytest.mark.parametrize("mutant,failing", CASES)
def test_the_suite_fails_on_a_seeded_violation(mutant: str, failing: str) -> None:
    ok = run_suite(failing, "--server-cmd", core_cmd())
    assert ok.returncode == 0, f"{failing} must pass against the unbroken reference core first:\n{ok.stdout[-2000:]}"
    broken = run_suite(failing, "--server-cmd", core_cmd("--mutant", mutant))
    assert broken.returncode != 0, f"{failing} passed against mutant {mutant}:\n{broken.stdout[-2000:]}"
    assert any(ln.startswith("FAILED") and f"test_household.py::{failing}" in ln for ln in broken.stdout.splitlines()), (
        broken.stdout[-2000:])


def test_the_server_cmd_option_registers_when_the_suite_runs_standalone() -> None:
    cmd = [sys.executable, "-m", "pytest", str(SUITE), "-q", "-p", "no:cacheprovider", "--co", "--server-cmd", "true",
           "--confcutdir", str(HERE), "--rootdir", str(HERE), "-o", "addopts=--import-mode=importlib"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout[-1000:] + done.stderr[-1000:]


def test_the_core_environment_drops_credentials_and_keeps_the_minimum() -> None:
    env = core_env({
        "PATH": "/usr/bin", "HOME": "/home/x", "LC_ALL": "C", "HA_TOKEN": "t", "HA_URL": "u", "OPENAI_API_KEY": "k",
        "ANTHROPIC_API_KEY": "k", "UV_ENV_FILE": "f", "CONFORMANCE_SERVER_CMD": "c", "GITHUB_TOKEN": "g",
    })
    assert env == {"PATH": "/usr/bin", "HOME": "/home/x", "LC_ALL": "C"}


def test_a_wrapped_core_leaves_no_process_behind(tmp_path: Path) -> None:
    pidfile = tmp_path / "core.pid"
    script = f'{shlex.quote(sys.executable)} {shlex.quote(str(CORE))} --port {{port}} --config {{config}} & ' \
             f'echo $! > {shlex.quote(str(pidfile))}; wait'
    hh = Household(shlex.join(["sh", "-c", script]), tmp_path / "root")
    hh.start()
    try:
        pid = int(pidfile.read_text())
        os.kill(pid, 0)  # the core itself is a grandchild and is alive
    finally:
        hh.teardown()
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    os.kill(pid, 9)  # do not leave it running if the assertion below fails
    pytest.fail(f"core process {pid} outlived Household.teardown()")
