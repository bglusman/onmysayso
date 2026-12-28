"""The type gate (checks/typecheck.py) fails on a seeded error, and on a config that checks less than it should.
Each case runs the real ``[tool.pyright]`` table on a small tree laid out like the repository."""

import re
import tomllib

import pytest

from checks.typecheck import ROOT, SCOPE, problems

PYPROJECT = (ROOT / "pyproject.toml").read_text()
CONFIG = tomllib.loads(PYPROJECT)["tool"]["pyright"]
CLEAN = "def f(x: int) -> int:\n    return x\n"
WRONG = "def f(x: int) -> str:\n    return x\n"
UNANNOTATED = "def f(x):\n    return x\n"  # an error only under strict
# The files that decide permissions and voice access. Named here too, so that none can leave the config unnoticed.
STRICT = {"core-py/household/decisions.py", "core-py/household/authority.py", "core-py/household/gateway.py", "core-py/household/people.py",
          "core-py/household/policy.py", "core-py/household/policy_engine.py",
          "libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py",
          "libs/onmysayso-voice/src/onmysayso_voice/speakerid/policy.py"}


def seeded(root, pyproject=PYPROJECT, **files):
    (root / "pyproject.toml").write_text(pyproject)
    strict = tomllib.loads(pyproject)["tool"]["pyright"].get("strict", [])
    for rel in [*(f"{d}/seed.py" for d in CONFIG["include"]), *strict]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CLEAN)
    for rel, source in files.items():
        (root / rel).write_text(source)
    return root


def test_the_clean_tree_passes(tmp_path):
    assert problems(seeded(tmp_path), floor=1) == []


@pytest.mark.parametrize("directory", CONFIG["include"])
def test_a_type_error_fails_the_gate_in_every_checked_directory(tmp_path, directory):
    found = problems(seeded(tmp_path, **{f"{directory}/seed.py": WRONG}), floor=1)
    assert len(found) == 1 and found[0].startswith(f"{directory}/seed.py:2:") and "reportReturnType" in found[0]


@pytest.mark.parametrize("path", CONFIG["strict"])
def test_the_files_that_decide_permissions_are_checked_strictly(tmp_path, path):
    found = problems(seeded(tmp_path, **{path: UNANNOTATED}), floor=1)
    assert any(p.startswith(f"{path}:1:") and "reportUnknownParameterType" in p for p in found)


def test_a_strict_entry_that_names_no_file_fails_the_gate(tmp_path):
    seeded(tmp_path)
    (tmp_path / "core-py/household/policy.py").unlink()
    assert "strict entry core-py/household/policy.py is not a file" in problems(tmp_path, floor=1)


def test_an_include_that_matches_nothing_fails_the_gate(tmp_path):
    empty = PYPROJECT.replace('include = [', 'include = ["libs/*/src"]\nignored = [', 1)  # pyright exits 0 on this
    seeded(tmp_path)
    (tmp_path / "pyproject.toml").write_text(empty)
    assert any("are in scope" in p for p in problems(tmp_path, floor=1))


def test_a_library_left_out_of_include_fails_the_gate(tmp_path):
    seeded(tmp_path, **{"libs/onmysayso-voice/src/seed.py": CLEAN})
    short = PYPROJECT.replace('    "libs/onmysayso-voice/src",\n', "", 1)
    assert short != PYPROJECT
    (tmp_path / "pyproject.toml").write_text(short)
    assert any("are in scope" in p for p in problems(tmp_path, floor=1))


def test_fewer_files_than_the_floor_fails_the_gate(tmp_path):
    assert any("at least 10000 are expected" in p for p in problems(seeded(tmp_path), floor=10000))


def test_every_library_is_checked_and_resolved_as_source():
    dirs = {p.relative_to(ROOT).as_posix() for pattern in SCOPE for p in ROOT.glob(pattern)}
    assert set(CONFIG["include"]) == dirs
    # Without extraPaths an editable install reads as a third-party package with no stubs, which strict rejects.
    assert {d for d in dirs if d.startswith("libs/")} <= set(CONFIG["extraPaths"])


def test_no_permission_file_leaves_the_strict_list():
    assert set(CONFIG["strict"]) >= STRICT
    assert CONFIG["typeCheckingMode"] == "standard"


@pytest.mark.parametrize("path", sorted(STRICT))
def test_no_permission_file_turns_its_own_checks_down(path):
    # A comment on its own line holds for the whole file; one after code holds for that line only.
    assert not re.search(r"^\s*#\s*(pyright|type):", (ROOT / path).read_text(), re.MULTILINE)
