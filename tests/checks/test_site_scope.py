"""A website-only pull request runs the quick checks; anything else, and any doubt, runs everything."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from checks.pytest_parts import verify_job_results
from checks.site_scope import site_only, skipped_jobs

ROOT = Path(__file__).resolve().parents[2]
CI = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


class Repo:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        for name in ("site/index.html", "site/img/a.webp", "docs/a.md", "README.md"):
            self.write(name, f"{name}\n" * 20)
        self.base = self.commit()

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.path, env=ENV, check=True, capture_output=True, text=True).stdout.strip()

    def write(self, name: str, text: str) -> None:
        (self.path / name).parent.mkdir(parents=True, exist_ok=True)
        (self.path / name).write_text(text, encoding="utf-8")

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path / "repo")


def test_changes_added_and_removed_files_of_the_site_are_website_only(repo: Repo) -> None:
    repo.write("site/index.html", "new\n")
    repo.write("site/new page é.html", "new\n")
    (repo.path / "site/img/a.webp").unlink()
    assert site_only(repo.path, repo.base, repo.commit())


@pytest.mark.parametrize("name", ["docs/a.md", "README.md", "sitemap.xml", "site.py", "website/index.html", "docs/site/x.html", "checks/site_links.py", "site/x.py",
                                  ".github/workflows/ci.yml"])
def test_one_file_outside_the_site_runs_everything(repo: Repo, name: str) -> None:
    repo.write("site/index.html", "new\n")
    repo.write(name, "new\n")
    assert not site_only(repo.path, repo.base, repo.commit())


def test_a_move_within_the_site_is_website_only(repo: Repo) -> None:
    repo.git("config", "diff.renames", "true")
    repo.git("mv", "site/index.html", "site/start.html")
    assert site_only(repo.path, repo.base, repo.commit())


@pytest.mark.parametrize("old,new", [("site/index.html", "docs/index.html"), ("docs/a.md", "site/a.md")])
def test_a_move_out_of_or_into_the_site_runs_everything(repo: Repo, old: str, new: str) -> None:
    repo.git("config", "diff.renames", "true")
    repo.git("mv", old, new)
    assert not site_only(repo.path, repo.base, repo.commit())


def test_a_removal_outside_the_site_runs_everything(repo: Repo) -> None:
    repo.write("site/index.html", "new\n")
    (repo.path / "docs/a.md").unlink()
    assert not site_only(repo.path, repo.base, repo.commit())


def test_a_link_or_a_submodule_in_the_site_runs_everything(repo: Repo) -> None:
    (repo.path / "site/link.md").symlink_to("../docs/a.md")
    linked = repo.commit()
    assert not site_only(repo.path, repo.base, linked)
    (repo.path / "site/link.md").unlink()
    unlinked = repo.commit()
    assert not site_only(repo.path, linked, unlinked)  # taking one away is looked at too
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{repo.base},site/sub")
    repo.git("config", "diff.ignoreSubmodules", "all")
    repo.write("site/index.html", "beside it\n")
    repo.git("add", "site/index.html")
    repo.git("commit", "-q", "-m", "sub")
    assert not site_only(repo.path, unlinked, repo.git("rev-parse", "HEAD"))


def test_what_main_gained_since_the_branch_point_does_not_count(repo: Repo) -> None:
    repo.git("checkout", "-q", "-b", "pr")
    repo.write("site/index.html", "new\n")
    head = repo.commit()
    repo.git("checkout", "-q", "main")
    repo.write("docs/a.md", "moved on\n")
    assert site_only(repo.path, repo.commit(), head)


def test_doubt_runs_everything(repo: Repo, tmp_path: Path) -> None:
    repo.write("site/index.html", "new\n")
    head = repo.commit()
    assert site_only(repo.path, repo.base, head)
    assert not site_only(repo.path, head, head)                 # no change
    assert not site_only(repo.path, "", head)                   # no base, as on a push
    assert not site_only(repo.path, "main~1", head)             # not a commit id
    assert not site_only(repo.path, "0" * 40, head)             # a commit that is not there
    assert not site_only(tmp_path / "nowhere", repo.base, head)  # git fails


def test_two_merge_bases_run_everything(repo: Repo) -> None:
    repo.git("checkout", "-q", "-b", "other")
    repo.write("site/other.html", "o\n")
    other = repo.commit()
    repo.git("checkout", "-q", "main")
    repo.write("site/mine.html", "m\n")
    mine = repo.commit()
    repo.git("merge", "-q", "--no-ff", "-m", "m1", other)
    left = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "other")
    repo.git("merge", "-q", "--no-ff", "-m", "m2", mine)
    repo.write("site/index.html", "new\n")
    assert not site_only(repo.path, left, repo.commit())


# ------------------------------------------------------------------ the workflow

def _scope(repo: Repo, tmp_path: Path, event: str, head: str, base_ref: str = "main") -> str:
    step = next(s for s in CI["jobs"]["scope"]["steps"] if s.get("id") == "scope")
    out, temp = tmp_path / "out", tmp_path / "runner"
    out.write_text("")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir()
    repo.git("worktree", "prune")
    env = {**ENV, "EVENT": event, "BASE_REF": base_ref, "BASE": repo.base, "HEAD": head, "GITHUB_OUTPUT": str(out), "GITHUB_WORKSPACE": str(repo.path), "RUNNER_TEMP": str(temp)}
    subprocess.run(["bash", "-euo", "pipefail", "-c", step["run"]], cwd=repo.path, env=env, check=True, capture_output=True)
    return out.read_text().strip()


def test_the_scope_step_asks_the_base_commit_and_only_for_a_pull_request(repo: Repo, tmp_path: Path) -> None:
    repo.write("checks/site_scope.py", (ROOT / "checks" / "site_scope.py").read_text(encoding="utf-8"))
    repo.base = repo.commit()
    repo.write("site/index.html", "new\n")
    head = repo.commit()
    assert _scope(repo, tmp_path, "pull_request", head) == "site_only=true"
    assert _scope(repo, tmp_path, "push", head) == "site_only=false"
    for other in ("other", "main-2", ""):  # retargeting to main starts no new run, so the shortcut's green check would stay
        assert _scope(repo, tmp_path, "pull_request", head, base_ref=other) == "site_only=false"
    assert next(s for s in CI["jobs"]["scope"]["steps"] if s.get("id") == "scope")["env"]["BASE_REF"] == "${{ github.event.pull_request.base.ref }}"
    repo.write("checks/site_scope.py", "print('true')\n")  # a pull request that answers for itself
    repo.write("docs/a.md", "new\n")
    assert _scope(repo, tmp_path, "pull_request", repo.commit()) == "site_only=false"


def test_a_base_without_the_test_or_with_a_broken_one_runs_everything(repo: Repo, tmp_path: Path) -> None:
    repo.write("site/index.html", "new\n")
    assert _scope(repo, tmp_path, "pull_request", repo.commit()) == "site_only=false"
    repo.write("checks/site_scope.py", "print('true')\nraise SystemExit(1)\n")
    repo.base = repo.commit()
    repo.write("site/index.html", "newer\n")
    assert _scope(repo, tmp_path, "pull_request", repo.commit()) == "site_only=false"


def test_only_the_quick_jobs_run_for_a_website_only_pull_request() -> None:
    jobs = CI["jobs"]
    assert "if" not in jobs["checks"] and "needs" not in jobs["checks"]  # privacy, secrets, commit messages: always
    assert jobs["site"]["if"] == "needs.scope.outputs.site_only == 'true'"
    assert any(s.get("run") == "./scripts/check --part site" for s in jobs["site"]["steps"])
    for name in set(jobs) - {"scope", "checks", "site", "check", "flaky", "lib"}:
        assert jobs[name]["needs"] == ["scope"] and jobs[name]["if"] == "needs.scope.outputs.site_only != 'true'", name
    assert jobs["flaky"]["needs"] == ["flaky-plan"] and "if" not in jobs["flaky"]  # skipped with what they need
    assert jobs["lib"]["needs"] == "libs" and "always" not in jobs["lib"]["if"]


def test_the_quick_part_has_the_browser_it_reads_the_website_in() -> None:
    steps = CI["jobs"]["site"]["steps"]
    runs = [s.get("run", "") for s in steps]
    part = runs.index("./scripts/check --part site")
    assert any("--group browser" in r for r in runs[:part]) and any("playwright install" in r and "chromium" in r for r in runs[:part])
    assert steps[part]["env"]["ADMIN_BROWSERS"] == "chromium"  # without it a missing browser is a skip, and the check stays green


def test_the_closing_check_expects_exactly_the_jobs_of_the_run() -> None:
    jobs = CI["jobs"]["check"]["needs"]
    assert skipped_jobs(jobs, False) == {"site"}
    assert skipped_jobs(jobs, True) == set(jobs) - {"scope", "checks", "site"}
    step = next(s for s in CI["jobs"]["check"]["steps"] if s.get("name") == "Every required job succeeded")

    def passes(site: str, results: dict[str, str]) -> bool:
        env = {**os.environ, **{f"R_{k.replace('-', '_')}": v for k, v in results.items()}, "SITE_ONLY": site}
        return subprocess.run(["bash", "-euo", "pipefail", "-c", step["run"]], cwd=ROOT, env=env, capture_output=True, check=False).returncode == 0

    quick = {j: "success" if j in ("scope", "checks", "site") else "skipped" for j in jobs}
    full = {j: "skipped" if j == "site" else "success" for j in jobs}
    assert passes("true", quick) and passes("false", full)
    assert not passes("false", quick) and not passes("", quick) and not passes("true", full)
    for name in ("scope", "checks", "site"):
        for bad in ("failure", "cancelled", "skipped"):
            assert not passes("true", {**quick, name: bad}), (name, bad)
    assert not passes("true", {**quick, "pytest-1": "failure"})
    assert verify_job_results({"a": "success"}, ["a"], {"a"})  # a job that should have been left out, and ran


def test_the_checks_of_the_collected_tests_are_left_out_only_when_the_tests_are() -> None:
    for step in CI["jobs"]["check"]["steps"]:
        if re.search(r"collected pytest|flaky", step.get("name", "")):
            assert step["if"] == "needs.scope.outputs.site_only != 'true'", step["name"]
    assert "if" not in next(s for s in CI["jobs"]["check"]["steps"] if s.get("name") == "Every required job succeeded")


def test_every_test_that_names_the_site_is_in_the_quick_part() -> None:
    gate = (ROOT / "scripts" / "check").read_text(encoding="utf-8")
    listed = {m.split("::")[0] for m in re.findall(r"^\s+((?:[\w-]+/)+test_\w+\.py(?:::\w+)?)", gate, re.M)}
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    names_site = re.compile(r"""/\s*["']site["']|["']site/""")
    naming = {p for p in tracked if Path(p).name.startswith("test_") and (ROOT / p).is_file() and names_site.search((ROOT / p).read_text(encoding="utf-8"))}
    naming.discard("tests/checks/test_site_scope.py")  # its site/ is a made-up one
    assert naming and naming - listed == set()
