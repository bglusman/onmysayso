"""The type gate (checks/typecheck.py) fails on a seeded error, and on a config that checks less than it should.
Each case runs the real ``[tool.pyright]`` table on a small tree laid out like the repository."""

import re
import tomllib

import pytest

from checks.typecheck import NOT_CHECKED, ROOT, problems, scope_files, uncovered_files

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


def _seed_target(entry: str) -> str:
    return entry if entry.endswith(".py") else f"{entry}/seed.py"


def seeded(root, pyproject=PYPROJECT, **files):
    (root / "pyproject.toml").write_text(pyproject)
    strict = tomllib.loads(pyproject)["tool"]["pyright"].get("strict", [])
    for rel in [*(_seed_target(d) for d in CONFIG["include"]), *strict]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CLEAN)
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


def test_the_clean_tree_passes(tmp_path):
    assert problems(seeded(tmp_path), floor=1) == []


@pytest.mark.parametrize("entry", CONFIG["include"])
def test_a_type_error_fails_the_gate_in_every_checked_directory(tmp_path, entry):
    target = _seed_target(entry)
    found = problems(seeded(tmp_path, **{target: WRONG}), floor=1)
    assert len(found) == 1 and found[0].startswith(f"{target}:2:") and "reportReturnType" in found[0]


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
    assert any("not in [tool.pyright] include" in p or "are in scope" in p for p in problems(tmp_path, floor=1))


def test_a_library_left_out_of_include_fails_the_gate(tmp_path):
    seeded(tmp_path, **{"libs/onmysayso-voice/src/seed.py": CLEAN})
    short = PYPROJECT.replace('    "libs/onmysayso-voice/src",\n', "", 1)
    assert short != PYPROJECT
    (tmp_path / "pyproject.toml").write_text(short)
    assert any("libs/onmysayso-voice/src" in p for p in problems(tmp_path, floor=1))


def test_a_new_folder_is_in_scope_unless_listed_with_a_reason(tmp_path):
    seeded(tmp_path, **{"new_folder/mod.py": CLEAN})
    found = problems(tmp_path, floor=1)
    assert any("new_folder/mod.py" in p for p in found)
    # Excluding it with a non-empty reason takes it out of scope cleanly.
    with_reason = {**NOT_CHECKED, "new_folder": "temporary fixture for test"}
    assert problems(tmp_path, floor=1, not_checked=with_reason) == []
    # Excluding it with a blank reason fails the gate.
    no_reason = {**NOT_CHECKED, "new_folder": "   "}
    assert any("NOT_CHECKED entry new_folder has no reason" in p for p in problems(tmp_path, floor=1, not_checked=no_reason))


def test_a_new_app_folder_is_in_scope_by_default(tmp_path):
    seeded(tmp_path, **{"apps/new-app/src/new_app/mod.py": CLEAN})
    assert "apps/new-app/src/new_app/mod.py" in uncovered_files(tmp_path, CONFIG["include"])
    assert any("apps/new-app/src/new_app/mod.py" in p for p in problems(tmp_path, floor=1))


def test_fewer_files_than_the_floor_fails_the_gate(tmp_path):
    assert any("at least 10000 are expected" in p for p in problems(seeded(tmp_path), floor=10000))


def test_every_in_scope_file_is_checked_and_every_library_is_resolved_as_source():
    assert uncovered_files(ROOT, CONFIG["include"]) == []
    assert scope_files(ROOT)
    for pattern, reason in NOT_CHECKED.items():
        assert isinstance(reason, str) and reason.strip(), f"NOT_CHECKED[{pattern!r}] needs a reason"
    # Without extraPaths an editable install reads as a third-party package with no stubs, which strict rejects.
    libs = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("libs/*/src")}
    assert libs <= set(CONFIG["extraPaths"])


def test_no_permission_file_leaves_the_strict_list():
    assert set(CONFIG["strict"]) >= STRICT
    assert CONFIG["typeCheckingMode"] == "standard"


@pytest.mark.parametrize("path", sorted(STRICT))
def test_no_permission_file_turns_its_own_checks_down(path):
    # A comment on its own line holds for the whole file; one after code holds for that line only.
    assert not re.search(r"^\s*#\s*(pyright|type):", (ROOT / path).read_text(), re.MULTILINE)
