"""Opt-in debug log of the exact requests sent to the language model and what came back, so that an odd turn can be replayed.

It holds what people said, so it follows the memory rules: ``HouseholdBrain`` gives a turn a ``TurnTrace`` only when that
turn and all of the recent conversation in its prompt may be stored (or, with ``save_everyone``, none of it is off the record or
refused by a zone), and drops it if the speaker's identity was withdrawn
before the end. Files stay in ``state_dir``, are
readable by this user only, and are deleted after ``keep_days``. "Forget that" does not reach them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DIR_NAME = "request-log"
MAX_DAY_BYTES = 200_000_000
_FILE = re.compile(r"requests-(\d{4}-\d{2}-\d{2})\.jsonl")  # retention deletes nothing else


@dataclass
class ModelCall:
    """One completion. ``body`` is the text that was sent; the lists grow while the reply streams in."""

    model: str
    url: str
    body: str
    started: float = field(default_factory=time.time)
    text: list[str] = field(default_factory=list)  # as the model wrote it, before the speech filter
    tool_calls: list[Any] = field(default_factory=list)  # as streamed: pieces of a call share an ``index``
    other: list[str] = field(default_factory=list)  # raw, whatever is no text or tool call: finish reason, reasoning, an error
    status: int | None = None
    first_ms: float | None = None
    total_ms: float | None = None  # None: still running when the turn ended
    error: str | None = None
    key: str | None = field(default=None, repr=False)  # never written: some proxies repeat the refused key in their error
    _clock: float = field(default_factory=time.perf_counter)

    def heard(self, *, text: str | None = None, calls: list[Any] | None = None) -> None:
        if self.first_ms is None:
            self.first_ms = self._ms()
        if text:
            self.text.append(text)
        self.tool_calls.extend(calls or [])

    def end(self, error: str | None = None) -> None:
        self.total_ms = self._ms()
        self.error = error

    def _ms(self) -> float:
        return round((time.perf_counter() - self._clock) * 1000, 1)

    def as_dict(self) -> dict[str, Any]:
        other = [o.replace(self.key, "<key>") if self.key else o for o in self.other]
        return {"model": self.model, "url": self.url, "started": self.started, "body": json.loads(self.body), "text": "".join(self.text),
                "tool_calls": list(self.tool_calls), "other": other, "status": self.status, "first_ms": self.first_ms,
                "total_ms": self.total_ms, "error": self.error}


class TurnTrace:
    """The model calls of one turn, kept in memory until the turn's end decides whether they may be written."""

    def __init__(self) -> None:
        self.calls: list[ModelCall] = []

    def start(self, *, model: str, url: str, body: str, key: str | None = None) -> ModelCall:
        call = ModelCall(model, url, body, key=key)
        self.calls.append(call)
        return call


def _code_version() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True,
                             timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None  # installed without git: the record says so by leaving it empty
    return out.stdout.strip()


def _private_dir(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"{directory} must be a directory that only this user can read")


def prune(directory: Path, keep_days: int, *, now: datetime) -> None:
    """Delete day files older than ``keep_days``."""
    if not directory.is_dir():
        return
    oldest = (now - timedelta(days=keep_days)).date().isoformat()
    for path in directory.iterdir():
        found = _FILE.fullmatch(path.name)
        if found and found[1] < oldest:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("could not delete old request log %s: %s", path.name, exc)


class Expiry:
    """Deletes old day files at start-up and every hour, also when the log is off or nobody speaks."""

    def __init__(self, directory: Path, keep_days: int, *, every_s: float = 3600.0,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._dir, self._keep_days, self._every_s, self._now = directory, keep_days, every_s, now
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="request-log-expiry").start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while True:
            try:
                prune(self._dir, self._keep_days, now=self._now())
            except OSError as exc:
                log.warning("request log expiry failed: %s", type(exc).__name__)
            if self._stop.wait(self._every_s):
                return


class RequestLog:
    """Appends one JSON line per turn to today's file. A failed write is reported and never fails the turn."""

    def __init__(self, directory: Path, *, keep_days: int, now: Callable[[], datetime] = lambda: datetime.now(UTC),
                 max_day_bytes: int = MAX_DAY_BYTES) -> None:
        _private_dir(directory)
        self._dir, self._now, self._max = directory, now, max_day_bytes
        self._lock = threading.Lock()
        self._day = ""
        self._full = False
        self._code = _code_version()
        log.warning("request log ON: what people say is saved in %s for %d days", directory, keep_days)

    def write(self, trace: TurnTrace, **turn: Any) -> None:
        now = self._now()
        day = now.date().isoformat()
        with self._lock:
            if day != self._day:
                self._day, self._full = day, False
            if self._full:
                return
            try:
                _private_dir(self._dir)  # it may have been deleted to clear the log
                line = json.dumps({"version": 1, "ts": now.isoformat(), "code": self._code, **turn,
                                   "calls": [c.as_dict() for c in list(trace.calls)]}) + "\n"
                data = line.encode()
                fd = os.open(self._dir / f"requests-{day}.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "ab") as out:
                    if os.fstat(out.fileno()).st_size + len(data) > self._max:
                        log.warning("request log is full for today (%d bytes): nothing more is saved until tomorrow", self._max)
                        self._full = True
                        return
                    out.write(data)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("request log write failed: %s", type(exc).__name__)
