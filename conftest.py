"""Root pytest plugin catching state left behind by a test file (or each test with --leftovers-per-test).

Lives at the repo root so both pytest suites (root and core-py/tests) and standalone ``--lib`` sparse checkouts
load it with zero third-party dependencies.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import locale
import logging
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
import warnings
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

# No test gets a real key. With a hosted model's key in the shell, brains built by tests sent their made-up sentences to
# that service, on the owner's account, and answered differently. Done at import, before any test or library reads it.
for _name in [n for n in os.environ if n.endswith(("_API_KEY", "_TOKEN", "_SECRET"))]:
    del os.environ[_name]

# Session fixtures that intentionally change state for the whole suite (never add a leak that can be repaired).
# Key: "<repo-relative fixture file>::<fixture name>" -> (categories allowed to persist, reason).
SESSION_FIXTURE_ALLOWLIST: dict[str, tuple[frozenset[str], str]] = {
    "tests/conformance/client_protocol/conftest.py::server": (
        frozenset({"child_process"}),
        "starts one mock server process for the whole conformance session and stops it in session teardown",
    ),
}

# Loggers of other people's libraries: whoever starts the library sets their level, and nothing of ours is said through them.
LIBRARY_LOGGERS = ("uvicorn", "aioesphomeapi", "zeroconf", "libav")  # libav: PyAV makes it at its first import
# Threads that are made once for the whole process, on purpose: prefix of the name -> reason.
PROCESS_THREADS = {"skill-offer": "one small pool for all skills of the process, made at the first offer (household/skill_offers.py)"}

_LOCALE_CATS: tuple[tuple[str, int], ...] = tuple(
    (name, getattr(locale, name))
    for name in ("LC_CTYPE", "LC_NUMERIC", "LC_TIME", "LC_COLLATE", "LC_MONETARY", "LC_MESSAGES")
    if hasattr(locale, name)
)
_HAS_PROC_CHILDREN = Path("/proc/self/task").is_dir()

_TRACKED_POPENS: weakref.WeakSet[subprocess.Popen[Any]] = weakref.WeakSet()
_POPEN_LOCK = threading.Lock()
_POPEN_PATCHED = False
_ALLOWED_CHILD_PIDS: set[int] = set()
_PYTEST_OWN_ENV = frozenset({"PYTEST_CURRENT_TEST"})
_MISSING_CWD = "<missing cwd>"


def _install_popen_tracker() -> None:
    global _POPEN_PATCHED
    if _POPEN_PATCHED:
        return
    with _POPEN_LOCK:
        if _POPEN_PATCHED:
            return
        orig_init = subprocess.Popen.__init__

        def _tracked_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            with _POPEN_LOCK:
                _TRACKED_POPENS.add(self)

        subprocess.Popen.__init__ = _tracked_init  # type: ignore[method-assign]
        _POPEN_PATCHED = True


def _proc_label(proc: subprocess.Popen[Any]) -> str:
    """Short executable basename only (never full argv, which may hold secrets)."""
    raw = getattr(proc, "args", None)
    if isinstance(raw, (list, tuple)) and raw:
        head = str(raw[0])
    elif isinstance(raw, (str, os.PathLike)):
        head = os.fspath(raw)
        if isinstance(head, bytes):
            head = head.decode("utf-8", "replace")
        head = head.split(" ", 1)[0]
    else:
        head = "unknown"
    return os.path.basename(head) or "unknown"


def _alive_children() -> dict[int, str]:
    found: dict[int, str] = {}
    for child in multiprocessing.active_children():
        if child.pid is not None:
            found[child.pid] = f"multiprocessing:{child.name}"
    with _POPEN_LOCK:
        popens = list(_TRACKED_POPENS)
    for proc in popens:
        if proc.returncode is None and proc.poll() is None:
            found.setdefault(proc.pid, f"subprocess:{_proc_label(proc)}")
    if _HAS_PROC_CHILDREN:
        try:
            for entry in os.scandir("/proc/self/task"):
                child_file = os.path.join(entry.path, "children")
                try:
                    with open(child_file, encoding="ascii") as fh:
                        text = fh.read().strip()
                except OSError:
                    continue
                if text:
                    for tok in text.split():
                        if tok.isdigit():
                            found.setdefault(int(tok), "os-child")
        except OSError:
            pass
    return found


def _snapshot_logging() -> tuple[int, tuple[int, bool, bool], dict[str, tuple[int, bool, bool]]]:
    root = logging.getLogger()
    root_state = (root.level, root.disabled, root.propagate)
    disable_level = root.manager.disable
    loggers: dict[str, tuple[int, bool, bool]] = {}
    try:
        items = list(root.manager.loggerDict.items())
    except RuntimeError:
        items = list(dict(root.manager.loggerDict).items())
    for name, obj in items:
        if isinstance(obj, logging.Logger):
            loggers[name] = (obj.level, obj.disabled, obj.propagate)
    return disable_level, root_state, loggers


def _snapshot_locale() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, cat in _LOCALE_CATS:
        try:
            out[name] = locale.setlocale(cat)
        except locale.Error:
            continue
    return out


def _snapshot_cwd() -> str:
    try:
        return os.getcwd()
    except OSError:
        return _MISSING_CWD


def _snapshot_threads() -> dict[int, str]:
    me = threading.current_thread()
    out: dict[int, str] = {}
    for t in threading.enumerate():
        if t is not me and not t.daemon and t.is_alive() and t.ident is not None:
            out[t.ident] = t.name
    return out


@dataclass(frozen=True)
class Snapshot:
    logging_disable: int
    logging_root: tuple[int, bool, bool]
    loggers: dict[str, tuple[int, bool, bool]]
    environ: dict[str, str]
    cwd: str
    sys_path: list[str]
    socket_timeout: float | None
    locale_state: dict[str, str]
    threads: dict[int, str]
    children: dict[int, str]
    asyncio_policy: Any
    warnings_filters: list[tuple[Any, ...]]


def take_snapshot() -> Snapshot:
    """Capture process-wide state that a test file should restore before exiting."""
    log_disable, log_root, loggers = _snapshot_logging()
    return Snapshot(
        logging_disable=log_disable,
        logging_root=log_root,
        loggers=loggers,
        environ=dict(os.environ),
        cwd=_snapshot_cwd(),
        sys_path=list(sys.path),
        socket_timeout=socket.getdefaulttimeout(),
        locale_state=_snapshot_locale(),
        threads=_snapshot_threads(),
        children=_alive_children(),
        asyncio_policy=asyncio.get_event_loop_policy(),
        warnings_filters=list(warnings.filters),
    )


def _fmt_logger_state(state: tuple[int, bool, bool]) -> str:
    lvl, disabled, propagate = state
    return f"(level={logging.getLevelName(lvl)}, disabled={disabled}, propagate={propagate})"


def diff_snapshots(before: Snapshot, after: Snapshot, *, allowed_child_pids: set[int] | None = None) -> list[str]:
    """Return human-readable descriptions of every state item left changed (never prints env var values)."""
    diffs: list[str] = []

    if after.logging_disable != before.logging_disable:
        diffs.append(
            f"logging.disable: {logging.getLevelName(before.logging_disable)} -> {logging.getLevelName(after.logging_disable)}"
        )
    if after.logging_root != before.logging_root:
        diffs.append(f"logging root logger: {_fmt_logger_state(before.logging_root)} -> {_fmt_logger_state(after.logging_root)}")

    def ours(name: str) -> bool:
        return name.partition(".")[0] not in LIBRARY_LOGGERS

    changed_loggers: list[str] = []
    for name, b_state in before.loggers.items():
        a_state = after.loggers.get(name)
        if a_state is not None and a_state != b_state and ours(name):
            changed_loggers.append(f"{name}: {_fmt_logger_state(b_state)} -> {_fmt_logger_state(a_state)}")
    default_logger = (logging.NOTSET, False, True)
    for name, a_state in after.loggers.items():
        if name not in before.loggers and a_state != default_logger and ours(name):
            changed_loggers.append(f"{name}: <new> -> {_fmt_logger_state(a_state)}")
    if changed_loggers:
        shown = ", ".join(sorted(changed_loggers)[:10])
        more = f" (+{len(changed_loggers) - 10} more)" if len(changed_loggers) > 10 else ""
        diffs.append(f"logging loggers: {shown}{more}")

    # Environment variable keys only — never print values (may hold secrets or tokens).
    before_keys = set(before.environ) - _PYTEST_OWN_ENV
    after_keys = set(after.environ) - _PYTEST_OWN_ENV
    added_env = sorted(after_keys - before_keys)
    removed_env = sorted(before_keys - after_keys)
    changed_env = sorted(k for k in before_keys & after_keys if before.environ[k] != after.environ[k])
    if added_env:
        diffs.append(f"os.environ added: {added_env}")
    if removed_env:
        diffs.append(f"os.environ removed: {removed_env}")
    if changed_env:
        diffs.append(f"os.environ changed: {changed_env}")

    if after.cwd != before.cwd:
        diffs.append(f"working directory (cwd): {before.cwd!r} -> {after.cwd!r}")

    if after.sys_path != before.sys_path:
        added_p = [p for p in after.sys_path if p not in before.sys_path]
        removed_p = [p for p in before.sys_path if p not in after.sys_path]
        detail: list[str] = []
        if added_p:
            detail.append(f"added {added_p[:5]}")
        if removed_p:
            detail.append(f"removed {removed_p[:5]}")
        if not detail:
            detail.append("reordered")
        diffs.append(f"sys.path: {', '.join(detail)}")

    if after.socket_timeout != before.socket_timeout:
        diffs.append(f"socket default timeout: {before.socket_timeout!r} -> {after.socket_timeout!r}")

    if after.locale_state != before.locale_state:
        changed_loc = [
            f"{k}: {before.locale_state.get(k)!r} -> {after.locale_state.get(k)!r}"
            for k in sorted(set(before.locale_state) | set(after.locale_state))
            if before.locale_state.get(k) != after.locale_state.get(k)
        ]
        diffs.append(f"locale: {', '.join(changed_loc)}")

    new_threads = _new_threads(before, after)
    if new_threads:
        diffs.append(f"non-daemon threads left running: {sorted(new_threads)}")

    ignore_pids = allowed_child_pids or set()
    new_children = [
        f"pid={pid} ({label})"
        for pid, label in sorted(after.children.items())
        if pid not in before.children and pid not in ignore_pids
    ]
    if new_children:
        diffs.append(f"child processes left running: {new_children}")

    if after.asyncio_policy is not before.asyncio_policy:
        diffs.append(
            f"asyncio event loop policy: {type(before.asyncio_policy).__name__} -> {type(after.asyncio_policy).__name__}"
        )

    if after.warnings_filters != before.warnings_filters:
        added_w = [repr(w) for w in after.warnings_filters if w not in before.warnings_filters]
        removed_w = [repr(w) for w in before.warnings_filters if w not in after.warnings_filters]
        detail_w: list[str] = []
        if added_w:
            detail_w.append(f"added {added_w[:3]}")
        if removed_w:
            detail_w.append(f"removed {removed_w[:3]}")
        if not detail_w:
            detail_w.append("reordered")
        diffs.append(f"warnings filters: {', '.join(detail_w)}")

    return diffs


def _new_threads(before: Snapshot, after: Snapshot) -> list[str]:
    return [name for ident, name in after.threads.items() if ident not in before.threads and not name.startswith(tuple(PROCESS_THREADS))]


def _settled(before: Snapshot) -> Snapshot:
    """What is left now. The threads of a pool that nobody holds any more end as soon as it is collected: they get a moment for that."""
    after = take_snapshot()
    until = time.monotonic() + 5.0  # costs nothing where nothing is left
    while _new_threads(before, after) and time.monotonic() < until:
        gc.collect()
        time.sleep(0.02)
        after = take_snapshot()
    return after


def _fixture_key(fixturedef: Any, request: pytest.FixtureRequest) -> str:
    code = getattr(fixturedef.func, "__code__", None)
    if code is None:
        return f"::{fixturedef.argname}"
    root = Path(request.config.rootpath).resolve()
    fpath = Path(code.co_filename).resolve()
    try:
        rel = fpath.relative_to(root).as_posix()
    except ValueError:
        rel = fpath.as_posix()
    return f"{rel}::{fixturedef.argname}"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--leftovers-per-test",
        action="store_true",
        default=False,
        help="Check for leaked process state after every test instead of only after each test file.",
    )


def pytest_configure(config: pytest.Config) -> None:
    _install_popen_tracker()
    with contextlib.suppress(ImportError):
        import numpy  # noqa: F401 - sets warning filters when it is first loaded: whoever came first would be blamed for them
    with contextlib.suppress(ImportError):
        import scipy.signal  # noqa: F401 - the same: a test that loads it last in its file on a worker is blamed for its filters


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for mark in item.iter_markers(name="serial"):
            reason = mark.kwargs.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise pytest.UsageError(
                    f"{item.nodeid}: @pytest.mark.serial requires a non-empty reason=..."
                )


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef: Any, request: pytest.FixtureRequest) -> Iterator[None]:
    if getattr(fixturedef, "scope", None) != "session":
        yield
        return
    entry = SESSION_FIXTURE_ALLOWLIST.get(_fixture_key(fixturedef, request))
    if entry is None:
        yield
        return
    allowed_kinds, _reason = entry
    before_children = _alive_children() if "child_process" in allowed_kinds else {}
    yield
    if "child_process" in allowed_kinds:
        after_children = _alive_children()
        _ALLOWED_CHILD_PIDS.update(pid for pid in after_children if pid not in before_children)


@pytest.fixture(autouse=True, scope="session")
def _leftovers_session_guard(request: pytest.FixtureRequest) -> Iterator[None]:
    before = take_snapshot()
    yield
    after = _settled(before)
    diffs = diff_snapshots(before, after, allowed_child_pids=_ALLOWED_CHILD_PIDS)
    if diffs:
        raise AssertionError("leftover state changed after pytest session:\n- " + "\n- ".join(diffs))


@pytest.fixture(autouse=True, scope="module")
def _leftovers_module_guard(request: pytest.FixtureRequest) -> Iterator[None]:
    before = take_snapshot()
    yield
    after = _settled(before)
    diffs = diff_snapshots(before, after, allowed_child_pids=_ALLOWED_CHILD_PIDS)
    if diffs:
        label = request.node.nodeid
        raise AssertionError(f"leftover state changed after {label}:\n- " + "\n- ".join(diffs))


@pytest.fixture(autouse=True, scope="function")
def _leftovers_test_guard(request: pytest.FixtureRequest) -> Iterator[None]:
    if not request.config.getoption("--leftovers-per-test"):
        yield
        return
    before = take_snapshot()
    yield
    after = _settled(before)
    diffs = diff_snapshots(before, after, allowed_child_pids=_ALLOWED_CHILD_PIDS)
    if diffs:
        label = request.node.nodeid
        raise AssertionError(f"leftover state changed after {label}:\n- " + "\n- ".join(diffs))
