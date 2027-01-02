"""JSONL results recorder shared by all experiments."""

from __future__ import annotations

import json
import os
import platform
import resource
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from onmysayso_infra.machine_info import _linux_info, _mac_info
from onmysayso_infra.machine_info import hardware_info as hardware_info


def machine_info() -> dict:
    if platform.system() == "Darwin":
        chip, ram_gb = _mac_info()
    else:
        chip, ram_gb = _linux_info()
    return {
        "host": socket.gethostname(),
        "chip": chip or platform.processor() or platform.machine() or "unknown",
        "ram_gb": round(ram_gb, 1),
        "os": f"{platform.system()} {platform.release()}",
    }


def git_commit(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """Return ``(commit_sha, dirty)`` from git in ``cwd`` (or ``(None, None)`` if unavailable)."""
    args = ["git", *(["-C", str(cwd)] if cwd is not None else [])]
    try:
        sha = subprocess.run([*args, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        if not sha:
            return None, None
        status = subprocess.run([*args, "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=True).stdout
        return sha, bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def read_peak_memory_gb() -> float | None:
    """Best-effort peak resident set size of this process in GiB."""
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except OSError:
        return None
    if rss <= 0:
        return None
    scale = 2**30 if platform.system() == "Darwin" else 2**20
    return round(rss / scale, 4)


def write_run(path: Path, payload: dict[str, Any]) -> Path:
    """Write one standalone JSON run file (creates parent directories, forbids NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return path


def _results_dir() -> Path:
    """``$HA_RESULTS_DIR``, else ``results/`` under the working directory (the repo root for ``uv run``)."""
    return Path(os.environ.get("HA_RESULTS_DIR") or Path.cwd() / "results")


def record(
    spike: str,
    backend: str,
    metrics: dict,
    status: str = "ok",
    notes: str = "",
    license: str = "permissive",
    machine: dict | None = None,
) -> dict:
    """Append one result row. Pass ``machine`` when inference ran on another host (e.g. a GPU machine)."""
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "spike": spike,
        "backend": backend,
        "status": status,
        "metrics": metrics,
        "notes": notes,
        "license": license,
        "machine": machine if machine is not None else machine_info(),
    }
    out_dir = _results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{spike}.jsonl").open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def record_blocked(spike: str, backend: str, reason: str) -> dict:
    return record(spike, backend, {}, status="blocked", notes=reason)
