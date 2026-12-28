"""The model's vectors can fail: each seeded defect in the policy code is a wrong permission, and a named vector must catch it.

A defect is a text replacement in a private copy of the policy sources; the vector runners then run against that copy in
their own process. Nothing in the checkout changes. A defect whose text is gone fails here, so a rename cannot retire one quietly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VOICE_SRC = "libs/onmysayso-voice/src"
ACCESS = f"{VOICE_SRC}/onmysayso_voice/speakerid/access.py"
RUNNERS = ("test_spec_vectors.py", "test_gateway_spec_vectors.py", "test_reauth_vectors.py")


@dataclass(frozen=True)
class Defect:
    path: str
    old: str
    new: str
    caught_by: str  # one vector that must fail


WITHDRAWN = '''    if cap != Cap.LOCAL_ANSWER and not still_valid():
        return "refused: speaker identity was withdrawn"
    if cap == Cap.WEB_EGRESS and decision.holds_private:'''
DEFECTS = {
    "a guest reads household memory": Defect(
        ACCESS, "_GUEST = Cap.LOCAL_ANSWER |", "_GUEST = Cap.MEMORY_READ | Cap.LOCAL_ANSWER |", "td_2"),
    "a voice match on a shared device unlocks doors": Defect(
        ACCESS, "caps = base.caps | (PROFILES[prof] & dp.ceiling)", "caps = base.caps | PROFILES[prof]", "va_e276"),
    "a typo in a ceiling opens the household's rights": Defect(
        "core-py/household/authority.py", "    except ValueError:\n        return ProfileName.UNKNOWN",
        "    except ValueError:\n        return ProfileName.HOUSEHOLD", "td_18"),
    "a tool the caps withhold runs when the model asks": Defect(
        "core-py/household/authority.py", "    if not decision.allows(cap):\n        return f\"refused: {name} is not permitted for this turn\"\n    if cap",
        "    if cap", "td_14"),
    "a withdrawn speaker keeps every tool for the turn": Defect(
        "core-py/household/authority.py", WITHDRAWN, WITHDRAWN.splitlines()[-1], "td_10"),
    "a recipe search leaves the house with private context": Defect(
        "core-py/household/authority.py", "        if decision.holds_private:\n            return REFUSED_PRIVATE_NETWORK",
        "        if decision.private_turn:\n            return REFUSED_PRIVATE_NETWORK", "td_c10"),
    "a music search leaves the house for a voice without web access": Defect(
        "core-py/household/authority.py", "may_send_out=not decision.holds_private and decision.allows(Cap.WEB_EGRESS)",
        "may_send_out=not decision.holds_private", "td_2"),
    "a hosted model sees private context": Defect(
        "core-py/household/policy.py", "return not self.holds_private and not self.guest and self.access.allows(Cap.HOSTED_MODELS)",
        "return not self.private_turn and not self.guest and self.access.allows(Cap.HOSTED_MODELS)", "td_c10"),
    "a restricted speaker keeps a teen's rights": Defect(
        "core-py/household/decisions.py", "caps &= PROFILES[ProfileName.UNKNOWN.value]", "caps &= PROFILES[ProfileName.TEEN.value]", "gr_x144"),
    "an adult lowered to teen reads the adult's private memory": Defect(
        "core-py/household/decisions.py", "return profile == ProfileName.TEEN.value and not is_lowered_adult(reason)",
        "return profile == ProfileName.TEEN.value", "gr_x72"),
    "attested adults hold locks without an opt-in": Defect(
        "core-py/household/gateway.py", "return base & ~HIGH_HARM", "return base", "ac_0"),
    "one bad voice check too many before a demotion": Defect(
        "core-py/household/gateway.py", "self._trailing_bad_streak() >= self.demote_after_consecutive",
        "self._trailing_bad_streak() > self.demote_after_consecutive", "exh2-c0-s5"),
    "a demoted account returns without a voice check": Defect(
        "core-py/household/gateway.py", 'method in {"voice", "both"}', 'method in {"voice", "both", "account"}', "ra_15"),
}


def _run(tree: Path, defect: Defect | None) -> str:
    """Copy the policy sources and the runners to ``tree``, seed the defect there and return pytest's report."""
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "core-py/household", tree / "core-py/household", ignore=skip)
    shutil.copytree(ROOT / VOICE_SRC, tree / VOICE_SRC, ignore=skip)
    shutil.copytree(ROOT / "tests/spec_vectors", tree / "tests/spec_vectors", ignore=skip)
    shutil.copytree(ROOT / "spec", tree / "spec", ignore=shutil.ignore_patterns("dafny"))
    (tree / "core-py/tests").mkdir()
    for name in ("spec_adapter.py", *RUNNERS):
        shutil.copy(ROOT / "core-py/tests" / name, tree / "core-py/tests" / name)
    if defect is not None:
        source = tree / defect.path
        text = source.read_text(encoding="utf-8")
        assert text.count(defect.old) == 1, f"{defect.path}: the text to break occurs {text.count(defect.old)} times: {defect.old!r}"
        source.write_text(text.replace(defect.old, defect.new), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tree / VOICE_SRC), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=importlib", "--tb=no", "-rf", "--rootdir", str(tree),
           *(str(tree / "core-py/tests" / r) for r in RUNNERS)]
    done = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=300, check=False)
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, str]]:
    base = tmp_path_factory.mktemp("defects")
    cases: dict[str, Defect | None] = {"none": None, **DEFECTS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = {name: pool.submit(_run, base / str(n), defect) for n, (name, defect) in enumerate(cases.items())}
        yield {name: run.result() for name, run in runs.items()}


def test_the_copy_passes_without_a_defect(reports: dict[str, str]) -> None:
    assert " passed" in reports["none"] and "FAILED" not in reports["none"] and "ERROR" not in reports["none"], reports["none"][-2000:]


@pytest.mark.parametrize("name", DEFECTS)
def test_the_vectors_catch_the_defect(name: str, reports: dict[str, str]) -> None:
    failed = [line for line in reports[name].splitlines() if line.startswith("FAILED")]
    assert any(f"[{DEFECTS[name].caught_by}]" in line for line in failed), f"{name}: {failed[:5]}\n{reports[name][-1500:]}"
