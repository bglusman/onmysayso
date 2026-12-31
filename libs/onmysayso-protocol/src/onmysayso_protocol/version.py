"""Build version (commit short sha and optional ISO date) shared across protocol, core, clients, and admin."""

from __future__ import annotations

import datetime as dt
import functools
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

SHORT_SHA_LEN = 10
COMMIT_FILE = ".onmysayso-commit"
COMMIT_DATE_FILE = ".onmysayso-commit-date"
SYNCED_COMMIT_FILE = Path(".venv") / ".synced-commit"

_HEX_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class BuildVersion:
    """The source commit (short hex sha or ``"unknown"``) and optional ISO date (``YYYY-MM-DD``) a side runs from."""

    commit: str
    date: str | None = None


UNKNOWN_VERSION = BuildVersion(commit="unknown")


def is_valid_commit(value: object) -> TypeGuard[str]:
    """True for ``"unknown"`` or a lowercase hex sha of 7..40 chars."""
    return isinstance(value, str) and (value == "unknown" or _HEX_COMMIT.fullmatch(value) is not None)


def is_valid_date(value: object) -> TypeGuard[str]:
    """True for a valid calendar date formatted as ``YYYY-MM-DD``."""
    if not isinstance(value, str) or _ISO_DATE.fullmatch(value) is None:
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _read_commit_file(path: Path) -> str | None:
    raw = _read_text(path).lower()
    if _HEX_COMMIT.fullmatch(raw):
        return raw[:SHORT_SHA_LEN]
    return None


def _read_date_file(path: Path) -> str | None:
    raw = _read_text(path)
    return raw if is_valid_date(raw) else None


def _read_git(root: Path) -> BuildVersion | None:
    if not (root / ".git").exists():
        return None
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "log", "-1", "--format=%H %cs"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    parts = done.stdout.strip().split()
    if not parts or _HEX_COMMIT.fullmatch(parts[0].lower()) is None:
        return None
    commit = parts[0].lower()[:SHORT_SHA_LEN]
    date = parts[1] if len(parts) > 1 and is_valid_date(parts[1]) else None
    return BuildVersion(commit=commit, date=date)


def _read_from_root(root: Path) -> BuildVersion | None:
    for marker in (root / COMMIT_FILE, root / SYNCED_COMMIT_FILE):
        if (commit := _read_commit_file(marker)) is not None:
            return BuildVersion(commit=commit, date=_read_date_file(root / COMMIT_DATE_FILE))
    return _read_git(root)


def _candidate_roots() -> list[Path]:
    candidates: list[Path] = []
    here = Path(__file__).resolve()
    if len(here.parents) > 4:
        candidates.append(here.parents[4])
    candidates.append(Path(sys.prefix).parent)
    out: list[Path] = []
    for c in candidates:
        resolved = c.resolve()
        if resolved not in out:
            out.append(resolved)
    return out


@functools.lru_cache(maxsize=1)
def _default_version() -> BuildVersion:
    for root in _candidate_roots():
        if (ver := _read_from_root(root)) is not None:
            return ver
    return UNKNOWN_VERSION


def read_version(root: Path | None = None) -> BuildVersion:
    """Find the running version once from installer markers or git; returns ``UNKNOWN_VERSION`` on any miss/error."""
    if root is None:
        return _default_version()
    return _read_from_root(root) or UNKNOWN_VERSION


def _same_commit(a: str, b: str) -> bool:
    if a == b:
        return True
    return len(a) >= 7 and len(b) >= 7 and (a.startswith(b) or b.startswith(a))


def format_version_date(iso_date: str, reference_iso: str | None = None) -> str:
    """Format ``YYYY-MM-DD`` as ``31 December`` (or ``31 December 2025`` when year differs from ``reference_iso``)."""
    d = dt.date.fromisoformat(iso_date)
    ref_year = dt.date.fromisoformat(reference_iso).year if reference_iso and is_valid_date(reference_iso) else None
    base = f"{d.day} {d.strftime('%B')}"
    return base if ref_year is None or d.year == ref_year else f"{base} {d.year}"


def format_version(version: BuildVersion | None) -> str:
    """Compact string for a single log line (never contains secrets)."""
    if version is None or version.commit == "unknown":
        return "unknown"
    return f"{version.commit} ({version.date})" if version.date else version.commit


def compare_versions(satellite: BuildVersion | None, core: BuildVersion | None) -> tuple[str, str]:
    """Compare a satellite's version against the core's, returning ``(state, plain_words)``.

    States: ``"same"``, ``"older"``, ``"newer"``, ``"different"``, ``"unknown"``.
    """
    if satellite is None or core is None or satellite.commit == "unknown" or core.commit == "unknown":
        return "unknown", "not known"
    if _same_commit(satellite.commit, core.commit):
        return "same", "same version as the core"
    sat_date = satellite.date if is_valid_date(satellite.date) else None
    core_date = core.date if is_valid_date(core.date) else None
    if sat_date is not None and core_date is not None:
        label = format_version_date(sat_date, core_date)
        if sat_date < core_date:
            return "older", f"older: {label}"
        if sat_date > core_date:
            return "newer", f"newer: {label}"
        return "different", f"different version: {label}"
    if sat_date is not None:
        return "different", f"different version: {format_version_date(sat_date)}"
    return "different", f"different version: {satellite.commit}"
