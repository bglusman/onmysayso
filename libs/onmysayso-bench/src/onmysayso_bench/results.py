"""JSONL results recorder shared by all experiments."""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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


def _linux_cpu_name() -> str:
    fallback = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, sep, val = line.partition(":")
            if not sep:
                continue
            k = key.strip().lower()
            v = val.strip()
            if k == "model name" and v:
                return v
            if not fallback and k in ("hardware", "model") and v:
                fallback = v
    except OSError:
        pass
    if fallback:
        return fallback
    try:
        dt_model = Path("/proc/device-tree/model").read_text(errors="ignore").replace("\x00", "").strip()
        if dt_model:
            return dt_model
    except OSError:
        pass
    if shutil.which("lscpu"):
        for line in _run(["lscpu"]).splitlines():
            if line.lower().startswith("model name:"):
                v = line.split(":", 1)[1].strip()
                if v and v != "-":
                    return v
    return ""


def _linux_info() -> tuple[str, float]:
    chip = _linux_cpu_name()
    ram_gb = 0.0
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


def _mac_details() -> dict[str, Any]:
    ver = _run(["sw_vers", "-productVersion"])
    driver = f"macOS {ver}" if ver else None
    power_mode = None
    pmset = _run(["pmset", "-g"])
    for line in pmset.splitlines():
        if "lowpowermode" in line.lower():
            parts = line.split()
            if parts and parts[-1] == "1":
                power_mode = "low_power"
            elif parts and parts[-1] == "0":
                power_mode = "normal"
            break
    return {"gpu": "Apple Silicon" if platform.machine() == "arm64" else None, "driver": driver, "power_mode": power_mode}


def _linux_details() -> dict[str, Any]:
    gpu = None
    driver = None
    power_mode = None
    if shutil.which("nvidia-smi"):
        raw = _run(["nvidia-smi", "--query-gpu=name,driver_version,power.limit", "--format=csv,noheader"])
        if raw:
            cols = [c.strip() for c in raw.splitlines()[0].split(",")]
            if cols and cols[0] and cols[0].lower() != "[n/a]":
                gpu = cols[0]
            if len(cols) > 1 and cols[1] and cols[1].lower() != "[n/a]":
                driver = cols[1]
            if len(cols) > 2 and cols[2] and cols[2].lower() != "[n/a]":
                power_mode = f"power_limit={cols[2]}"
    if power_mode is None and shutil.which("nvpmodel"):
        nvp = _run(["nvpmodel", "-q"])
        for line in nvp.splitlines():
            if "NV Power Mode:" in line:
                power_mode = line.split(":", 1)[1].strip() or None
                break
    if power_mode is None:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        try:
            text = gov.read_text().strip()
            if text:
                power_mode = f"cpufreq={text}"
        except OSError:
            pass
    return {"gpu": gpu, "driver": driver, "power_mode": power_mode}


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


def hardware_info() -> dict[str, Any]:
    """Privacy-safe hardware descriptor: deliberately omits host names, user names, paths, and addresses."""
    if platform.system() == "Darwin":
        chip, ram_gb = _mac_info()
        details = _mac_details()
    else:
        chip, ram_gb = _linux_info()
        details = _linux_details()
    return {
        "chip": chip or platform.processor() or platform.machine() or "unknown",
        "arch": platform.machine() or "unknown",
        "ram_gb": round(ram_gb, 1),
        "os": f"{platform.system()} {platform.release()}",
        "gpu": details["gpu"],
        "driver": details["driver"],
        "power_mode": details["power_mode"],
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
