"""Intel Macs are not supported: the lock leaves them out, and the gate says so before it starts."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MESSAGE = "does not support Intel Macs"


def test_lock_has_no_cryptography_kept_back_for_intel_macs() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    majors = [int(p["version"].split(".")[0]) for p in lock["package"] if p["name"] == "cryptography"]
    assert majors and min(majors) >= 50


@pytest.mark.parametrize(("system", "machine", "arm_hardware", "refused"), [
    ("Darwin", "x86_64", "0", True),
    ("Darwin", "x86_64", "1", False),  # Apple silicon, shell under Rosetta
    ("Darwin", "arm64", "1", False),
    ("Linux", "x86_64", "0", False),
])
def test_gate_refuses_only_an_intel_mac(tmp_path: Path, system: str, machine: str, arm_hardware: str, refused: bool) -> None:
    for name, script in (("uname", f'[ "$1" = -s ] && echo {system} || echo {machine}'), ("sysctl", f"echo {arm_hardware}")):
        stub = tmp_path / name
        stub.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    # --help prints the usage and exits: nothing is checked or installed.
    run = subprocess.run(["bash", str(ROOT / "scripts" / "check"), "--help"], env=env, capture_output=True, text=True, timeout=30)
    assert (MESSAGE in run.stderr) is refused
    assert run.returncode == (2 if refused else 0)
