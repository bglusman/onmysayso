"""The report of which changed lines the tests run (checks/changed_coverage.py). It informs; it never gates."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from checks import changed_coverage

ROOT = Path(__file__).resolve().parents[2]
PINNED_ACTION = r"^[\w./-]+@[0-9a-f]{40}$"


def _git(repo: Path, *args: str) -> str:
    git = shutil.which("git")
    assert git is not None
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    return subprocess.run([git, *identity, *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "pkg" / "tests").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "a.py").write_text("one = 1\ntwo = 2\nthree = 3\nfour = 4\nfive = 5\n", encoding="utf-8")
    (repo / "pkg" / "old.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_changed_lines_are_the_new_lines_of_python_that_is_not_a_test(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    (repo / "pkg" / "a.py").write_text("one = 1\n++ b/fake\nthree = 3\nfour = 4\nfive = 55\n", encoding="utf-8")
    (repo / "pkg" / "old.py").unlink()
    (repo / "pkg" / "new.py").write_text("y = 1\nz = 2\n", encoding="utf-8")
    (repo / "pkg" / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (repo / "pkg" / "tests" / "helpers.py").write_text("h = 1\n", encoding="utf-8")
    (repo / "pkg" / "notes.md").write_text("words\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    assert changed_coverage.changed_lines(base, repo) == {"pkg/a.py": {2, 5}, "pkg/new.py": {1, 2}}


def test_the_report_counts_statements_and_names_the_lines_not_run() -> None:
    changed = {"pkg/a.py": {1, 2, 3, 4, 7, 9}, "pkg/comment.py": {1}, "tool.py": {1}}
    measured = {
        "pkg/a.py": {"executed_lines": [1, 7, 20], "missing_lines": [2, 3, 4, 30]},
        "pkg/comment.py": {"executed_lines": [5], "missing_lines": []},
    }
    text = changed_coverage.report(changed, measured)
    assert "**2 of 5 changed statements run by the tests (40%).**" in text
    assert "| `pkg/a.py` | 2 of 5 | 2-4 |" in text
    assert "pkg/comment.py" not in text
    assert "Not measured" in text and "`tool.py`" in text


def test_a_failing_test_run_is_said_in_the_summary_and_does_not_fail_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base = _repo(tmp_path)
    (repo / "pkg" / "a.py").write_text("one = 1\ntwo = 22\nthree = 3\nfour = 4\nfive = 5\n", encoding="utf-8")
    monkeypatch.setattr(
        changed_coverage, "_coverage_json",
        lambda *args: (1, {"pkg/a.py": {"executed_lines": [2], "missing_lines": []}}),
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert changed_coverage.main(["--base", base, "--root", str(repo)]) == 0
    text = summary.read_text(encoding="utf-8")
    assert "1 of 1 changed statements" in text and "did not pass (exit 1)" in text
    assert text.strip() in capsys.readouterr().out


def test_no_changed_python_runs_no_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    repo, base = _repo(tmp_path)
    monkeypatch.setattr(changed_coverage, "_coverage_json", lambda *args: pytest.fail("tests ran"))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert changed_coverage.main(["--base", base, "--root", str(repo)]) == 0
    assert "No changed lines of Python" in capsys.readouterr().out


def test_code_with_no_source_does_not_stop_the_report(tmp_path: Path) -> None:
    """As PyAV's compiled modules do: code that names a file, relative to the working folder, that is not there."""
    pytest.importorskip("coverage")
    (tmp_path / "used.py").write_text("one = 1\ndef two():\n    return 2\n", encoding="utf-8")
    (tmp_path / "never.py").write_text("three = 3\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "import used\nexec(compile('x = 1', 'generated/gone.py', 'exec'))\n", encoding="utf-8")
    rc_file = tmp_path / "rc"
    rc_file.write_text(f"[run]\nsource = {tmp_path}\ndata_file = {tmp_path / 'data'}\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "coverage", "run", f"--rcfile={rc_file}", "main.py"], cwd=tmp_path, check=True)
    measured = changed_coverage._measured(["used.py"], rc_file, tmp_path / "out.json", tmp_path)
    assert list(measured) == ["used.py"] and measured["used.py"]["missing_lines"] == [3]
    assert changed_coverage._measured(["absent/x.py"], rc_file, tmp_path / "out.json", tmp_path) == {}
    (tmp_path / "used.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):  # any other failure still fails the job
        changed_coverage._measured(["used.py"], rc_file, tmp_path / "out.json", tmp_path)


def test_the_json_report_is_of_the_changed_files_and_only_no_data_is_forgiven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same without coverage.py, which the gate does not install."""
    asked: list[list[str]] = []
    said = [(0, ""), (1, "No data to report.\n"), (1, "No source for code: 'x.py'\n")]

    def run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        asked.append(cmd)
        code, text = said[len(asked) - 1]
        if not code:
            Path(cmd[cmd.index("-o") + 1]).write_text('{"files": {"b.py": {}}}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, code, text, "")

    monkeypatch.setattr(changed_coverage.subprocess, "run", run)
    def measured() -> object:
        return changed_coverage._measured({"b.py", "a.py"}, tmp_path / "rc", tmp_path / "out.json", tmp_path)

    assert measured() == {"b.py": {}}
    assert f"--include={tmp_path / 'a.py'},{tmp_path / 'b.py'}" in asked[0]
    assert measured() == {}
    with pytest.raises(subprocess.CalledProcessError):
        measured()


def test_the_workflow_reports_and_is_no_gate() -> None:
    folder = ROOT / ".github" / "workflows"
    text = (folder / "coverage.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {"contents": "read"}
    assert not re.search(r"\$\{\{\s*secrets\b", text) and "pull_request_target" not in text
    steps = workflow["jobs"]["changed-lines"]["steps"]
    assert all(re.match(PINNED_ACTION, s["uses"]) for s in steps if "uses" in s)
    assert steps[0]["with"] == {"fetch-depth": 0, "persist-credentials": False}
    assert steps[-1]["run"] == "./scripts/check --part coverage --base HEAD^1"
    # The one required status is ci.yml's `check`, which knows nothing of this report.
    ci = yaml.safe_load((folder / "ci.yml").read_text(encoding="utf-8"))
    assert "changed-lines" not in ci["jobs"] and "coverage" not in ci["jobs"]


def test_the_tool_is_pinned_with_hashes() -> None:
    lines = (ROOT / "checks" / "coverage-requirements.txt").read_text(encoding="utf-8").splitlines()
    body = [line.strip().rstrip("\\").strip() for line in lines if line and not line.startswith("#")]
    assert body[0].startswith("coverage==")
    assert len(body) > 1 and all(line.startswith("--hash=sha256:") for line in body[1:])
    gate = (ROOT / "scripts" / "check").read_text(encoding="utf-8")
    assert "uv pip install --quiet --require-hashes -r checks/coverage-requirements.txt" in gate
