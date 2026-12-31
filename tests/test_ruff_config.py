"""The ruff scoping in pyproject.toml, pinned by running ruff on synthetic sources under real paths: the authority
rules (unused argument, boolean trap) apply only to speakerid, the core and the shim, the new families apply to all
code. If a glob stops matching, one of these fails instead of a rule silently moving."""

import json
import subprocess
import sys

import pytest

from tests.test_architecture import ROOT

AUTHORITY = "apps/ha-voice-shim/src/ha_voice_shim/seed.py"
CORE = "core-py/household/seed.py"
SPEAKERID = "libs/onmysayso-voice/src/onmysayso_voice/speakerid/seed.py"
ELSEWHERE = "libs/onmysayso-bench/src/onmysayso_bench/seed.py"
APP_ELSEWHERE = "apps/ptt-demo/src/ptt_demo/seed.py"
ARG_AND_BOOL = "def f(x, flag: bool = False):\n    return 1\n\n\nclass A:\n    def m(self, y):\n        return 1\n"
BLIND = "def g():\n    try:\n        return 1\n    except Exception:\n        pass\n"
LOOP = "def h(items):\n    out = []\n    for i in items:\n        out.append(lambda: i)\n    return out\n"
ZIP = "def z(a, b):\n    return list(zip(a, b))\n"


def codes(path: str, source: str) -> set[str]:
    run = subprocess.run([sys.executable, "-m", "ruff", "check", "--stdin-filename", path, "--output-format", "json", "-"],
                         cwd=ROOT, input=source, capture_output=True, text=True, check=False)
    assert run.returncode in (0, 1), run.stderr
    return {d["code"] for d in json.loads(run.stdout)}


@pytest.mark.parametrize("path", [AUTHORITY, SPEAKERID, CORE])
def test_unused_argument_and_boolean_trap_rules_apply_to_authority_code(path):
    assert {"ARG001", "ARG002", "FBT001", "FBT002"} <= codes(path, ARG_AND_BOOL)


@pytest.mark.parametrize("path", [ELSEWHERE, APP_ELSEWHERE, "tests/seed.py", "core-py/tests/seed.py", "libs/onmysayso-voice/src/onmysayso_voice/seed.py",
                                  "apps/ha-voice-shim/tests/seed.py"])
def test_unused_argument_and_boolean_trap_rules_do_not_apply_elsewhere(path):
    assert not {"ARG001", "ARG002", "FBT001", "FBT002"} & codes(path, ARG_AND_BOOL)


@pytest.mark.parametrize("path", [AUTHORITY, ELSEWHERE, "tests/seed.py"])
def test_the_new_families_apply_to_code(path):
    assert {"BLE001", "S110"} <= codes(path, BLIND)
    assert "B023" in codes(path, LOOP)
    assert "B905" in codes(path, ZIP)

