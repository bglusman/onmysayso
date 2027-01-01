"""Tests for checks/impacted.py and the --impacted mode of scripts/check."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from checks import impacted

ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_repo(tmp_path: Path) -> str:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", "tester")
    _git(tmp_path, "config", "user.email", "tester@example.invalid")
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "libs", "apps"]\n')
    _git(tmp_path, "add", "pyproject.toml")
    _git(tmp_path, "commit", "-q", "-m", "chore: init")
    return _git(tmp_path, "rev-parse", "HEAD")


def test_changed_lib_module_finds_direct_and_transitive_tests(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "libs", "apps"]\n')
    _write(tmp_path, "libs/onmysayso-a/src/onmysayso_a/__init__.py", "")
    _write(tmp_path, "libs/onmysayso-a/src/onmysayso_a/mod.py", "X = 1\n")
    _write(tmp_path, "libs/onmysayso-a/src/onmysayso_a/helper.py", "from onmysayso_a.mod import X\nY = X + 1\n")
    _write(tmp_path, "libs/onmysayso-a/tests/test_direct.py", "from onmysayso_a.mod import X\ndef test_x(): assert X == 1\n")
    _write(tmp_path, "libs/onmysayso-a/tests/test_trans.py", "from onmysayso_a.helper import Y\ndef test_y(): assert Y == 2\n")
    _write(tmp_path, "libs/onmysayso-a/tests/test_other.py", "def test_ok(): assert True\n")

    p = impacted.plan(["libs/onmysayso-a/src/onmysayso_a/mod.py"], root=tmp_path, seconds_map={})
    distances = {path: d for path, d, _ in p.impacted}
    assert distances == {
        "libs/onmysayso-a/tests/test_direct.py": 1,
        "libs/onmysayso-a/tests/test_trans.py": 2,
    }
    assert list(p.selected) == [
        "libs/onmysayso-a/tests/test_direct.py",
        "libs/onmysayso-a/tests/test_trans.py",
    ]


def test_changed_lua_and_json_and_folder_find_their_readers(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "libs", "apps"]\n')
    _write(tmp_path, "docs/examples/rule.lua", "return true\n")
    _write(tmp_path, "docs/STRUCTURE.md", "| a | - |\n")
    _write(tmp_path, "core-py/tests/table.expected.json", "{}\n")
    _write(tmp_path, "apps/app-a/src/app_a/static/app.js", "export const ok = true;\n")
    _write(
        tmp_path,
        "tests/test_lua_reader.py",
        'from pathlib import Path\nROOT = Path(".")\nP = ROOT / "docs" / "examples" / "rule.lua"\ndef test_r(): pass\n',
    )
    _write(
        tmp_path,
        "core-py/tests/test_table.py",
        'from pathlib import Path\nHERE = Path(__file__).parent\nP = HERE / "table.expected.json"\ndef test_t(): pass\n',
    )
    _write(
        tmp_path,
        "checks/graph_reader.py",
        'from pathlib import Path\ndef read(root: Path):\n    return (root / "docs" / "STRUCTURE.md").read_text()\n',
    )
    _write(
        tmp_path,
        "tests/test_graph_reader.py",
        "from checks import graph_reader\ndef test_g(): assert graph_reader\n",
    )
    _write(
        tmp_path,
        "apps/app-a/tests/test_static_dir.py",
        'from pathlib import Path\nSTATIC = Path(__file__).parent.parent / "src" / "app_a" / "static"\ndef test_s(): pass\n',
    )
    _write(
        tmp_path,
        "apps/app-b/tests/test_other_static.py",
        'URL = "/static/app.js"\ndef test_o(): pass\n',
    )
    _write(tmp_path, "tests/test_unrelated.py", '"""See docs/examples/rule.lua"""\ndef test_u(): pass\n')

    lua_plan = impacted.plan(["docs/examples/rule.lua"], root=tmp_path, seconds_map={})
    assert list(lua_plan.selected) == ["tests/test_lua_reader.py"]

    json_plan = impacted.plan(["core-py/tests/table.expected.json"], root=tmp_path, seconds_map={})
    assert list(json_plan.selected) == ["core-py/tests/test_table.py"]

    md_plan = impacted.plan(["docs/STRUCTURE.md"], root=tmp_path, seconds_map={})
    assert list(md_plan.selected) == ["tests/test_graph_reader.py"]

    js_plan = impacted.plan(["apps/app-a/src/app_a/static/app.js"], root=tmp_path, seconds_map={})
    assert list(js_plan.selected) == ["apps/app-a/tests/test_static_dir.py"]


def test_changed_conftest_selects_only_tests_below_it(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "libs", "apps"]\n')
    _write(tmp_path, "apps/app-a/tests/conftest.py", "")
    _write(tmp_path, "apps/app-a/tests/test_one.py", "def test_1(): pass\n")
    _write(tmp_path, "apps/app-a/tests/sub/test_two.py", "def test_2(): pass\n")
    _write(tmp_path, "apps/app-b/tests/test_three.py", "def test_3(): pass\n")

    p = impacted.plan(["apps/app-a/tests/conftest.py"], root=tmp_path, seconds_map={})
    assert list(p.selected) == [
        "apps/app-a/tests/sub/test_two.py",
        "apps/app-a/tests/test_one.py",
    ]


def test_new_untracked_test_file_is_found(tmp_path: Path) -> None:
    base = _init_repo(tmp_path)
    _write(tmp_path, "tests/test_existing.py", "def test_e(): assert True\n")
    _git(tmp_path, "add", "tests/test_existing.py")
    _git(tmp_path, "commit", "-q", "-m", "test: existing")

    _write(tmp_path, "tests/test_brand_new.py", "def test_n(): assert True\n")
    changed = impacted.changed_files(base, root=tmp_path)
    assert "tests/test_brand_new.py" in changed

    p = impacted.plan(changed, root=tmp_path, base=base, seconds_map={})
    assert "tests/test_brand_new.py" in p.selected
    assert dict((path, d) for path, d, _ in p.impacted)["tests/test_brand_new.py"] == 0


def test_budget_is_kept_and_left_out_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "libs", "apps"]\n')
    _write(tmp_path, "libs/onmysayso-a/src/onmysayso_a/__init__.py", "")
    _write(tmp_path, "libs/onmysayso-a/src/onmysayso_a/hub.py", "V = 1\n")
    for name in ("t1", "t2", "t3", "t4"):
        _write(tmp_path, f"tests/test_{name}.py", "from onmysayso_a.hub import V\ndef test_v(): assert V == 1\n")
    _write(tmp_path, "tests/test_unimpacted.py", "def test_u(): pass\n")
    seconds = {
        "tests/test_t1.py": 1.0,
        "tests/test_t2.py": 2.0,
        "tests/test_t3.py": 5.0,
        "tests/test_t4.py": 10.0,
        "tests/test_unimpacted.py": 1.0,
    }

    p = impacted.plan(["libs/onmysayso-a/src/onmysayso_a/hub.py"], root=tmp_path, budget=3.0, seconds_map=seconds)
    assert list(p.selected) == ["tests/test_t1.py", "tests/test_t2.py"]
    assert p.estimated_seconds == pytest.approx(3.0)
    assert list(p.deferred) == ["tests/test_t3.py", "tests/test_t4.py"]

    summary = impacted._format_summary(p, ran=True)
    assert "left to GitHub (over budget): 2 impacted test file(s)" in summary
    assert "left to GitHub: 3 of 5 test file(s) not run here" in summary
    assert "all passed" not in summary

    # Just under the 3.0s boundary excludes test_t2.py (2.0s).
    tight = impacted.plan(["libs/onmysayso-a/src/onmysayso_a/hub.py"], root=tmp_path, budget=2.9, seconds_map=seconds)
    assert list(tight.selected) == ["tests/test_t1.py"]
    assert list(tight.deferred) == ["tests/test_t2.py", "tests/test_t3.py", "tests/test_t4.py"]


def test_changed_pyproject_uses_lib_graph_closure(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["libs"]\n')
    _write(tmp_path, "libs/onmysayso-a/pyproject.toml", '[project]\nname = "onmysayso-a"\ndependencies = []\n')
    _write(
        tmp_path,
        "libs/onmysayso-b/pyproject.toml",
        '[project]\nname = "onmysayso-b"\ndependencies = ["onmysayso-a"]\n'
        '[tool.uv.sources]\nonmysayso-a = { workspace = true }\n',
    )
    _write(tmp_path, "libs/onmysayso-c/pyproject.toml", '[project]\nname = "onmysayso-c"\ndependencies = []\n')
    _write(tmp_path, "libs/onmysayso-a/tests/test_a.py", "def test_a(): pass\n")
    _write(tmp_path, "libs/onmysayso-b/tests/test_b.py", "def test_b(): pass\n")
    _write(tmp_path, "libs/onmysayso-c/tests/test_c.py", "def test_c(): pass\n")

    p = impacted.plan(["libs/onmysayso-a/pyproject.toml"], root=tmp_path, seconds_map={})
    assert list(p.selected) == ["libs/onmysayso-a/tests/test_a.py", "libs/onmysayso-b/tests/test_b.py"]


def test_failing_test_makes_command_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _init_repo(tmp_path)
    _write(tmp_path, "tests/test_pass.py", "def test_ok(): assert True\n")
    _write(tmp_path, "tests/test_fail.py", "def test_bad(): assert False\n")

    rc_serial = impacted.main(["--root", str(tmp_path), "--base", base, "--budget", "60", "--jobs", "1"])
    out_serial = capsys.readouterr().out
    assert rc_serial != 0
    assert "impacted: FAIL" in out_serial
    assert "all passed" not in out_serial

    rc_parallel = impacted.main(["--root", str(tmp_path), "--base", base, "--budget", "60", "--jobs", "2"])
    out_parallel = capsys.readouterr().out
    assert rc_parallel != 0
    assert "impacted: FAIL" in out_parallel


def test_passing_cli_reports_left_to_github_and_not_all_passed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _init_repo(tmp_path)
    _write(tmp_path, "tests/test_other.py", "def test_o(): assert True\n")
    _git(tmp_path, "add", "tests/test_other.py")
    _git(tmp_path, "commit", "-q", "-m", "test: other")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _write(tmp_path, "tests/test_new.py", "def test_n(): assert True\n")
    rc = impacted.main(["--root", str(tmp_path), "--base", base, "--budget", "60", "--jobs", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "left to GitHub: 1 of 2 test file(s) not run here" in out
    assert "all passed" not in out


def test_the_measured_seconds_are_valid() -> None:
    data = json.loads((ROOT / impacted.SECONDS_FILE).read_text(encoding="utf-8"))
    assert isinstance(data, dict) and len(data) > 100
    assert all(isinstance(k, str) and isinstance(v, (int, float)) and v >= 0 for k, v in data.items())


def test_scripts_check_wires_impacted_without_all_passed() -> None:
    script = (ROOT / "scripts" / "check").read_text(encoding="utf-8")
    assert "--impacted" in script
    assert "checks.impacted" in script
    assert 'impacted passed (partial' in script


def test_the_tests_of_the_core_get_a_process_of_their_own() -> None:
    files = [*(f"core-py/tests/test_{i}.py" for i in range(5)), *(f"tests/test_{i}.py" for i in range(9))]
    for jobs in (1, 2, 4):
        chunks = impacted._partition(files, {}, jobs)
        assert sorted(f for c in chunks for f in c) == sorted(files) and len(chunks) <= max(jobs, 2)
        assert all(len({f.startswith("core-py/") for f in c}) == 1 for c in chunks)
    assert len(impacted._partition(files[5:], {}, 4)) == 4


def test_changed_files_handles_non_ascii_names(tmp_path: Path) -> None:
    base = _init_repo(tmp_path)
    _write(tmp_path, "tests/test_café.py", "def test_ok(): assert True\n")
    _git(tmp_path, "add", "tests/test_café.py")
    _git(tmp_path, "commit", "-q", "-m", "test: non-ascii")
    _write(tmp_path, "tests/test_café.py", "def test_ok(): assert 1 == 1\n")
    _write(tmp_path, "tests/test_naïve.py", "def test_new(): assert True\n")
    changed = impacted.changed_files(base, root=tmp_path)
    assert "tests/test_café.py" in changed
    assert "tests/test_naïve.py" in changed


def test_changed_helper_propagates_through_conftest_and_txt_data(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    _write(tmp_path, "tests/helpers/shared.py", "VAL = 1\n")
    _write(tmp_path, "tests/conftest.py", "from helpers import shared\nX = shared.VAL\n")
    _write(tmp_path, "tests/test_one.py", "def test_one(): assert True\n")
    _write(tmp_path, "tests/data/sample.txt", "hello\n")
    _write(tmp_path, "tests/test_reader.py", "from pathlib import Path\nP = Path(__file__).parent / 'data' / 'sample.txt'\ndef test_r(): pass\n")

    p_helper = impacted.plan(["tests/helpers/shared.py"], root=tmp_path, seconds_map={})
    assert {t for t, _, _ in p_helper.impacted} == {"tests/test_one.py", "tests/test_reader.py"}

    p_data = impacted.plan(["tests/data/sample.txt"], root=tmp_path, seconds_map={})
    assert {t for t, _, _ in p_data.impacted} == {"tests/test_reader.py"}
