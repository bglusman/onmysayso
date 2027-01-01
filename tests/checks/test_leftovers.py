"""Tests for the root leftovers pytest plugin (conftest.py)."""

from __future__ import annotations

import asyncio
import importlib.util
import locale
import logging
import os
import shutil
import socket
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFTEST_PATH = ROOT / "conftest.py"


def _load_conftest() -> Any:
    spec = importlib.util.spec_from_file_location("_root_leftovers_plugin", CONFTEST_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_pytest(tmp_path: Path, test_source: str, *extra_args: str, filename: str = "test_sample.py") -> subprocess.CompletedProcess[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFTEST_PATH, tmp_path / "conftest.py")
    (tmp_path / filename).write_text(test_source, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            f"--basetemp={tmp_path / 'bt'}",
            "-o",
            f"cache_dir={tmp_path / 'cache'}",
            *extra_args,
            str(tmp_path / filename),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_clean_file_passes(tmp_path: Path) -> None:
    res = _run_pytest(
        tmp_path,
        """
import logging
import os

def test_clean_with_monkeypatch(monkeypatch, caplog):
    monkeypatch.setenv("LEFTOVER_CLEAN_TEST", "ok")
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("fresh.default.logger").debug("hi")
    assert os.environ["LEFTOVER_CLEAN_TEST"] == "ok"
""",
    )
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize(
    "body,expected_text",
    [
        (
            "import logging\ndef test_leak():\n    logging.getLogger().setLevel(logging.CRITICAL)\n",
            "logging root logger",
        ),
        (
            "import logging\ndef test_leak():\n    logging.getLogger('leaked.lvl').setLevel(logging.WARNING)\n",
            "leaked.lvl",
        ),
        (
            "import logging\ndef test_leak():\n    logging.getLogger('leaked.dis').disabled = True\n",
            "leaked.dis",
        ),
        (
            "import logging\ndef test_leak():\n    logging.getLogger('leaked.prop').propagate = False\n",
            "leaked.prop",
        ),
        (
            "import logging\ndef test_leak():\n    logging.disable(logging.WARNING)\n",
            "logging.disable",
        ),
        (
            "import os\ndef test_leak():\n    os.environ['LEFTOVER_SECRET_TOKEN'] = 'super-secret-value-xyz'\n",
            "os.environ added: ['LEFTOVER_SECRET_TOKEN']",
        ),
        (
            "import os, tempfile\ndef test_leak():\n    os.chdir(tempfile.gettempdir())\n",
            "working directory (cwd)",
        ),
        (
            "import sys\ndef test_leak():\n    sys.path.append('/tmp/leftover-path-entry')\n",
            "sys.path",
        ),
        (
            "import socket\ndef test_leak():\n    socket.setdefaulttimeout(12.5)\n",
            "socket default timeout",
        ),
        (
            "import threading, time\ndef test_leak():\n    t = threading.Thread(target=time.sleep, args=(8,), daemon=False, name='leaked-worker')\n    t.start()\n",
            "leaked-worker",
        ),
        (
            "import subprocess, sys\ndef test_leak():\n    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'])\n",
            "child processes left running",
        ),
        (
            "import asyncio\nclass _Custom(asyncio.DefaultEventLoopPolicy): pass\ndef test_leak():\n    asyncio.set_event_loop_policy(_Custom())\n",
            "asyncio event loop policy",
        ),
        (
            "import warnings\ndef test_leak():\n    warnings.filterwarnings('ignore', message='leftover-warn-xyz')\n",
            "warnings filters",
        ),
    ],
)
def test_each_leftover_fails_file(tmp_path: Path, body: str, expected_text: str) -> None:
    res = _run_pytest(tmp_path, body)
    out = res.stdout + res.stderr
    assert res.returncode != 0, f"expected failure for {expected_text}, got:\n{out}"
    assert expected_text in out, f"expected {expected_text!r} in:\n{out}"
    assert "super-secret-value-xyz" not in out, "env var value leaked into output"


def test_existing_logger_change_is_caught(tmp_path: Path) -> None:
    res = _run_pytest(
        tmp_path,
        """
import logging
_L = logging.getLogger("already.existed")
_L.setLevel(logging.INFO)
def test_resets_existing():
    _L.setLevel(logging.DEBUG)
""",
    )
    out = res.stdout + res.stderr
    assert res.returncode != 0
    assert "already.existed" in out


def test_locale_change_detected_by_diff() -> None:
    mod = _load_conftest()
    before = mod.take_snapshot()
    after = mod.Snapshot(
        logging_disable=before.logging_disable,
        logging_root=before.logging_root,
        loggers=dict(before.loggers),
        environ=dict(before.environ),
        cwd=before.cwd,
        sys_path=list(before.sys_path),
        socket_timeout=before.socket_timeout,
        locale_state={**before.locale_state, "LC_TIME": "fr_FR.UTF-8" if before.locale_state.get("LC_TIME") != "fr_FR.UTF-8" else "C"},
        threads=dict(before.threads),
        children=dict(before.children),
        asyncio_policy=before.asyncio_policy,
        warnings_filters=list(before.warnings_filters),
    )
    diffs = mod.diff_snapshots(before, after)
    assert any("locale:" in d and "LC_TIME" in d for d in diffs)


def test_locale_leak_fails_file_when_available(tmp_path: Path) -> None:
    alt = None
    orig = locale.setlocale(locale.LC_TIME)
    for cand in ("C", "C.UTF-8", "en_US.UTF-8"):
        try:
            now = locale.setlocale(locale.LC_TIME, cand)
        except locale.Error:
            continue
        locale.setlocale(locale.LC_TIME, orig)
        if now != orig:  # POSIX, for one, is only another name of C
            alt = cand
            break
    if alt is None:
        pytest.skip("no alternate LC_TIME locale installed")
    res = _run_pytest(
        tmp_path,
        f"""
import locale
def test_leak_locale():
    locale.setlocale(locale.LC_TIME, {alt!r})
""",
    )
    assert res.returncode != 0
    assert "locale:" in res.stdout + res.stderr


def test_per_test_option_catches_mid_file_leak(tmp_path: Path) -> None:
    source = """
import os
def test_one_leaks():
    os.environ["TEMP_MID_LEAK"] = "1"
def test_two_cleans():
    os.environ.pop("TEMP_MID_LEAK", None)
"""
    # Default mode checks file boundaries, so test_one + test_two net out clean.
    res_file = _run_pytest(tmp_path / "by_file", source)
    assert res_file.returncode == 0, res_file.stdout + res_file.stderr
    # With --leftovers-per-test, test_one fails right away.
    res_test = _run_pytest(tmp_path / "by_test", source, "--leftovers-per-test")
    out = res_test.stdout + res_test.stderr
    assert res_test.returncode != 0
    assert "test_one_leaks" in out
    assert "TEMP_MID_LEAK" in out


def test_non_allowlisted_session_fixture_child_fails(tmp_path: Path) -> None:
    source = """
import subprocess, sys, pytest
@pytest.fixture(scope="session")
def rogue_server():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    yield p
def test_uses(rogue_server):
    assert rogue_server.poll() is None
"""
    res = _run_pytest(tmp_path, source)
    assert res.returncode != 0
    assert "child processes left running" in res.stdout + res.stderr


def test_session_fixture_that_cleans_up_passes(tmp_path: Path) -> None:
    source = """
import subprocess, sys, pytest
@pytest.fixture(scope="session")
def clean_server():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    yield p
    p.terminate()
    p.wait(timeout=2)
def test_uses(clean_server):
    assert clean_server.poll() is None
"""
    res = _run_pytest(tmp_path, source)
    assert res.returncode == 0, res.stdout + res.stderr


def test_default_diff_ignores_pytest_own_env_and_default_new_logger() -> None:
    mod = _load_conftest()
    before = mod.take_snapshot()
    after = mod.Snapshot(
        logging_disable=before.logging_disable,
        logging_root=before.logging_root,
        loggers={**before.loggers, "brand.new.clean.logger": (logging.NOTSET, False, True)},
        environ={**before.environ, "PYTEST_CURRENT_TEST": "foo::bar (call)"},
        cwd=before.cwd,
        sys_path=list(before.sys_path),
        socket_timeout=before.socket_timeout,
        locale_state=dict(before.locale_state),
        threads=dict(before.threads),
        children=dict(before.children),
        asyncio_policy=asyncio.get_event_loop_policy(),
        warnings_filters=list(warnings.filters),
    )
    assert mod.diff_snapshots(before, after) == []
    assert os.environ.get("LEFTOVER_SECRET_TOKEN") is None
    assert socket.getdefaulttimeout() is None or isinstance(socket.getdefaulttimeout(), float)


def test_leftovers_guard_catches_leak_under_xdist(tmp_path: Path) -> None:
    shutil.copy2(CONFTEST_PATH, tmp_path / "conftest.py")
    (tmp_path / "test_clean.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (tmp_path / "test_leaky.py").write_text(
        "import os\ndef test_leak(): os.environ['XDIST_LEFTOVER_VAR'] = '1'\n",
        encoding="utf-8",
    )
    res_clean = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "2", "--dist", "loadgroup", str(tmp_path / "test_clean.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )
    assert res_clean.returncode == 0, res_clean.stdout + res_clean.stderr

    res_leak = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "2", "--dist", "loadgroup",
         str(tmp_path / "test_clean.py"), str(tmp_path / "test_leaky.py")],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )
    out = res_leak.stdout + res_leak.stderr
    assert res_leak.returncode != 0, out
    assert "XDIST_LEFTOVER_VAR" in out


@pytest.mark.parametrize("decorator", ["@pytest.mark.serial", "@pytest.mark.serial(reason='')", "@pytest.mark.serial(reason='   ')"])
def test_serial_marker_requires_reason(tmp_path: Path, decorator: str) -> None:
    res = _run_pytest(tmp_path, f"import pytest\n{decorator}\ndef test_x(): pass\n")
    assert res.returncode != 0
    assert "requires a non-empty reason" in (res.stdout + res.stderr)
