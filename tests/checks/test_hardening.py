"""Workflow hardening, Dependabot, pytest faulthandler, and livekit Dockerfile pin/CI build rules."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CI_YML = WORKFLOWS / "ci.yml"
DEPENDABOT_YML = ROOT / ".github" / "dependabot.yml"
DOCKERFILE = ROOT / "deploy" / "livekit" / "Dockerfile"
PIN_ENV = ROOT / "scripts" / "uv-pin.env"
PINNED_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def test_dependabot_config_covers_ecosystems_weekly_grouped_with_cooldown() -> None:
    data = yaml.safe_load(DEPENDABOT_YML.read_text(encoding="utf-8"))
    assert data["version"] == 2
    by_eco = {u["package-ecosystem"]: u for u in data["updates"]}
    assert set(by_eco) == {"uv", "github-actions", "docker"}
    assert by_eco["uv"]["directory"] == "/"
    assert by_eco["github-actions"]["directory"] == "/"
    assert by_eco["docker"]["directory"] == "/deploy/livekit"
    for eco, entry in by_eco.items():
        assert entry["schedule"]["interval"] == "weekly", eco
        cooldown = entry.get("cooldown", {})
        assert isinstance(cooldown.get("default-days"), int) and cooldown["default-days"] >= 1, eco
        groups = entry.get("groups", {})
        assert groups and all(g.get("patterns") for g in groups.values()), eco


def test_every_workflow_checkout_disables_persist_credentials() -> None:
    found = 0
    for wf_path in sorted(WORKFLOWS.glob("*.yml")):
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        for job_name, job in wf["jobs"].items():
            for step in job.get("steps", ()):
                uses = step.get("uses", "")
                if uses.startswith("actions/checkout@"):
                    found += 1
                    assert step.get("with", {}).get("persist-credentials") is False, (
                        f"{wf_path.name}:{job_name} checkout keeps credentials"
                    )
    assert found > 0


def test_pytest_faulthandler_timeout_configured_and_dumps_traceback(tmp_path: Path) -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    timeout = cfg["tool"]["pytest"]["ini_options"].get("faulthandler_timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0

    probe = tmp_path / "test_hang_probe.py"
    probe.write_text("import time\ndef test_slow():\n    time.sleep(1.0)\n", encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-o", "faulthandler_timeout=0.2", str(probe)],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )
    assert res.returncode == 0
    combined = res.stdout + res.stderr
    assert "Timeout" in combined and "test_slow" in combined, combined


def test_livekit_dockerfile_uv_version_matches_pin() -> None:
    pin_m = re.search(r"^UV_PIN=([0-9.]+)\s*$", PIN_ENV.read_text(encoding="utf-8"), re.M)
    assert pin_m is not None
    df_m = re.search(r"^ARG\s+UV_VERSION=([0-9.]+)\s*$", DOCKERFILE.read_text(encoding="utf-8"), re.M)
    assert df_m is not None
    assert df_m.group(1) == pin_m.group(1)


@pytest.mark.parametrize("path,expected", [
    ("deploy/livekit/Dockerfile", "true"),
    ("pyproject.toml", "true"),
    ("uv.lock", "true"),
    ("scripts/uv-pin.env", "true"),
    ("libs/onmysayso-voice/src/x.py", "true"),
    ("apps/livekit-agent/src/x.py", "true"),
    ("apps/ha-voice-shim/src/x.py", "true"),
    (".github/workflows/ci.yml", "true"),
    ("docs/README.md", "false"),
    ("apps/ptt-demo/src/x.py", "false"),
])
def test_livekit_image_job_path_filter_and_hardening(tmp_path: Path, path: str, expected: str) -> None:
    ci = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    job = ci["jobs"]["livekit-image"]
    checkout = job["steps"][0]
    assert PINNED_SHA.match(checkout["uses"])
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    assert not any(
        s.get("uses", "").startswith("astral-sh/setup-uv@") and s.get("with", {}).get("enable-cache") is True
        for s in job["steps"]
    )
    assert any("docker build -f deploy/livekit/Dockerfile" in s.get("run", "") for s in job["steps"])

    filter_step = next(s for s in job["steps"] if s.get("id") == "filter")
    assert "--no-ext-diff" in filter_step["run"]

    repo = tmp_path / "repo"
    repo.mkdir()
    git = shutil.which("git")
    assert git is not None
    subprocess.run([git, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([git, "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run([git, "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run([git, "add", "base.txt"], cwd=repo, check=True)
    subprocess.run([git, "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run([git, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("change\n", encoding="utf-8")
    subprocess.run([git, "add", path], cwd=repo, check=True)
    subprocess.run([git, "commit", "-q", "-m", "change"], cwd=repo, check=True)
    head = subprocess.run([git, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    out_file = tmp_path / "out"
    env = {**os.environ, "EVENT": "pull_request", "RANGE": f"{base}..{head}", "GITHUB_OUTPUT": str(out_file)}
    bash = shutil.which("bash")
    assert bash is not None
    subprocess.run([bash, "-euo", "pipefail", "-c", filter_step["run"]], cwd=repo, env=env, check=True)
    assert out_file.read_text(encoding="utf-8").strip() == f"build={expected}"

    # On push (non-PR), always build.
    out_push = tmp_path / "out_push"
    env_push = {**os.environ, "EVENT": "push", "RANGE": "", "GITHUB_OUTPUT": str(out_push)}
    subprocess.run([bash, "-euo", "pipefail", "-c", filter_step["run"]], cwd=repo, env=env_push, check=True)
    assert out_push.read_text(encoding="utf-8").strip() == "build=true"


def test_the_check_script_lints_the_workflows() -> None:
    script = (Path(__file__).resolve().parents[2] / "scripts" / "check").read_text(encoding="utf-8")
    assert "uv run actionlint" in script and "uv run zizmor --offline --min-severity medium" in script
