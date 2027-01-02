"""What this machine is: chip, memory, operating system, GPU. Shared by the benchmark and the problem report; deliberately
no host name, user name, path or address in ``hardware_info``."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path
from typing import Any

from onmysayso_infra import ssh_transport as ssh


def _run(cmd: list[str]) -> str:
    res = ssh.subprocess_runner(cmd, 10.0)   # this lib's one way to start a program
    return res.stdout.strip() if res.code == 0 else ""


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
