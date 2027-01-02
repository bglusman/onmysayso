"""The model's vectors can fail: each seeded defect in the policy code is a wrong permission, and a named vector must catch it.

The rules themselves are compiled from the model (``libs/onmysayso-policy``), where its proofs guard them, so a defect
here is mostly one in how the core asks them.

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


DEFECTS = {
    "a guest reads household memory": Defect(
        "core-py/household/decisions.py", "return TurnAccess(profile, _caps(caps), DeviceProfile(dev)",
        "return TurnAccess(profile, _caps(caps) | (Cap.MEMORY_READ if profile == \"guest\" else Cap.NONE), DeviceProfile(dev)", "td_2"),
    "a voice match on a shared device unlocks doors": Defect(
        ACCESS, "caps = base.caps | (PROFILES[prof] & dp.ceiling)", "caps = base.caps | PROFILES[prof]", "va_e276"),
    "a typo in a ceiling opens the household's rights": Defect(
        "core-py/household/decisions.py", "device_access(ceiling, user is not None, guest_hint)",
        "device_access(ceiling if parse_profile(ceiling) is not ProfileName.UNKNOWN else \"household\", user is not None, guest_hint)",
        "td_18"),
    "a tool the caps withhold runs when the model asks": Defect(
        "core-py/household/authority.py", "    if verdict != \"allowed\":\n        return _refused(name, verdict)\n    if name == \"forget\":",
        "    if name == \"forget\":", "td_14"),
    "a withdrawn speaker keeps every tool for the turn": Defect(
        "core-py/household/authority.py", "    valid = still_valid()\n", "    valid = True\n", "td_10"),
    "a recipe search leaves the house with private context": Defect(
        "core-py/household/authority.py", "        decision.context_private,\n    )", "        False,\n    )", "td_c10"),
    "a music search leaves the house for a voice without web access": Defect(
        "core-py/household/authority.py", "may_send_out=not decision.holds_private and decision.allows(Cap.WEB_EGRESS)",
        "may_send_out=not decision.holds_private", "td_2"),
    "a hosted model sees private context": Defect(
        "core-py/household/policy.py", "                    holds_private=self.context_private or self.set_home,",
        "                    holds_private=self.private_turn,", "td_c10"),
    "a restricted speaker keeps a teen's rights": Defect(
        "core-py/household/decisions.py", "speaker_limit = limit if limit in (\"teen\", \"restricted\") else None",
        "speaker_limit = \"teen\" if limit in (\"teen\", \"restricted\") else None", "gr_x144"),
    "an adult lowered to teen reads the adult's private memory": Defect(
        "core-py/household/decisions.py", "return profile == ProfileName.TEEN.value and not is_lowered_adult(reason)",
        "return profile == ProfileName.TEEN.value", "gr_x72"),
    "attested adults hold locks without an opt-in": Defect(
        "core-py/household/gateway.py", "attested_caps(preset, explicit,",
        "attested_caps(\"all\" if preset == \"all_but_high_harm\" else preset, explicit,", "ac_0"),
    "one bad voice check too many before a demotion": Defect(
        "core-py/household/gateway.py", "Slot(demote_below, demote_after_consecutive,",
        "Slot(demote_below, demote_after_consecutive + 1,", "exh2-c0-s5"),
    "a demoted account returns without a voice check": Defect(
        "core-py/household/gateway.py", "reauth_accepted(1, method,",
        "reauth_accepted(1, \"voice\" if method == \"account\" else method,", "ra_15"),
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
