"""A package with a pytest configuration of its own is its own pytest root: a run of its tests alone (`scripts/check --lib`, or
pytest on one of its files) then never loads the root conftest.py, which takes the keys in the shell away and looks for leftovers."""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_package_has_a_pytest_configuration_of_its_own() -> None:
    packages = [p.parent for pattern in ("apps/*/pyproject.toml", "libs/*/pyproject.toml") for p in ROOT.glob(pattern)]
    assert packages
    own = [p.name for p in packages if "pytest" in tomllib.loads((p / "pyproject.toml").read_text()).get("tool", {})]
    own += [f"{p.name}/{name}" for p in packages for name in ("pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg") if (p / name).exists()]
    assert own == []


def test_a_run_of_one_package_alone_loads_the_root_conftest() -> None:
    # --leftovers-per-test is an option only the root conftest.py adds
    run = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--leftovers-per-test",
                          "libs/onmysayso-protocol/tests"], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
