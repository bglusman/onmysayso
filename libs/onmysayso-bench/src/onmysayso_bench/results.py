"""JSONL results recorder shared by all experiments."""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def _mac_info() -> tuple[str, float]:
    chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    mem = _run(["sysctl", "-n", "hw.memsize"])
    return chip, int(mem) / 2**30 if mem.isdigit() else 0.0


def _linux_info() -> tuple[str, float]:
    chip = ""
    ram_gb = 0.0
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                chip = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / 2**20
                break
    except (OSError, ValueError, IndexError):
        pass
    if shutil.which("nvidia-smi"):
        gpu = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        if gpu:
            chip = f"{chip} + {gpu.splitlines()[0]}".strip(" +")
    return chip, ram_gb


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
