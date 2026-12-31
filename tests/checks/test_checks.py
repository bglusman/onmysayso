"""Repo policy checks: the current tree passes, and a seeded violation of each rule fails."""

import io
import os
import subprocess
import urllib.error

import pytest

from checks import commit_messages, forbidden_files, infra_literals, main_push_guard

FAKE_KEY = "abcdefghij" + "klmnop1234"  # built at runtime so secret scanners skip it
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


# ------------------------------------------------------------------ forbidden files

def test_tracked_tree_has_no_forbidden_files():
    assert forbidden_files.main([]) == 0


@pytest.mark.parametrize("path", [
    "recordings/kitchen.wav", "apps/ptt-demo/src/ptt_demo/owner/take1.m4a", "voice memo.mp3", "spikes/x/clip.FLAC",
    "owner-clips/owner-01.json", "data/Apt3-2.txt", "notes/123 Main St timer.txt", "x/42_elm_ave.wav",
])
def test_seeded_forbidden_file_fails(path):
    assert forbidden_files.violations([path]) and forbidden_files.main([path]) == 1


@pytest.mark.parametrize("path", ["apps/ptt-demo/src/ptt_demo/clips/agent/a1_recipe.wav",
                                  "docs/ROADMAP.md", "apps/ptt-demo/src/ptt_demo/fx.py"])
def test_allowed_paths_pass(path):
    assert forbidden_files.violations([path]) == []


# ------------------------------------------------------------------ commit messages

@pytest.mark.parametrize("msg", ["feat(ptt): add a tool" + TRAILER, "fix: x", "docs: no trailer is fine",
                                 "ci(checks)!: break it" + TRAILER])
def test_good_commit_messages_pass(msg):
    assert commit_messages.problems(msg) == []


@pytest.mark.parametrize("msg,why", [
    ("added stuff" + TRAILER, "Conventional"),
    ("feat: " + "x" * 80 + TRAILER, "longer"),
    ("Feat(ptt): capitalised type" + TRAILER, "Conventional"),
])
def test_seeded_bad_commit_messages_fail(msg, why):
    assert any(why in p for p in commit_messages.problems(msg))


def test_commit_range_check_on_a_seeded_repo(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True, text=True).stdout
    git("init", "-q", "-b", "main")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "chore: root" + TRAILER)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "fix: ok" + TRAILER)
    rng = f"{git('rev-list', '--max-parents=0', 'HEAD').strip()}..HEAD"

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert commit_messages.main([rng]) == 0
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "wip")
        assert commit_messages.main([rng]) == 1
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------ direct pushes to main

def test_push_from_a_merged_pr_passes():
    pulls = lambda repo, sha: [{"merged_at": "2026-12-08T00:00:00Z", "base": {"ref": "main"}}]
    assert main_push_guard.check("o/r", "abc", pulls) is None


@pytest.mark.parametrize("pulls", [[], [{"merged_at": None, "base": {"ref": "main"}}],
                                   [{"merged_at": "2026-12-08T00:00:00Z", "base": {"ref": "other"}}]])
def test_seeded_direct_push_fails(pulls):
    assert "without a merged pull request" in main_push_guard.check("o/r", "abcdef1234567", lambda r, s: pulls)


@pytest.mark.parametrize("code,body,new", [
    (404, b'{"message": "No common ancestor between a and b."}', True),
    (404, b'{"message": "Not Found"}', False), (500, b"no common ancestor", False), (None, b"", False)])
def test_only_a_history_with_nothing_in_common_needs_no_pull_request(monkeypatch, code, body, new):
    asked = []

    def get(path):
        asked.append(path)
        if code is not None:
            raise urllib.error.HTTPError("u", code, "m", None, io.BytesIO(body))
        return {"status": "diverged"}

    assert main_push_guard.new_history("o/r", "a", "b", get) is new and asked == ["o/r/compare/a...b"]
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(main_push_guard, "check", lambda repo, sha: "direct push")
    monkeypatch.setattr(main_push_guard, "new_history", lambda repo, before, sha: new)
    assert main_push_guard.main(["b", "a"]) == (0 if new else 1) and main_push_guard.main(["b"]) == 1


# ------------------------------------------------------------------ infrastructure literals (report-only)

@pytest.mark.parametrize("line,kind", [
    ('URL = "http://192.168.7.20:8080"', "private-ip"), ('H = "10.2.3.4"', "private-ip"),
    ('T = "100.101.1.2"', "private-ip"), ('H = "studio.local"', "hostname"), ('H = "box.tail1234.ts.net"', "hostname"),
    ('E = "light.kitchen_main"', "ha-entity"), (f'api_key = "{FAKE_KEY}"', "key-literal"),
])
def test_seeded_infra_literal_is_reported(line, kind):
    found = infra_literals.scan_text("x.py", line)
    assert found and kind in found[0]


def test_key_values_are_never_printed():
    assert FAKE_KEY not in " ".join(infra_literals.scan_text("x.py", f'token = "{FAKE_KEY}"'))


@pytest.mark.parametrize("line", ['URL = "http://192.0.2.10:8080"', "x = self.local", 'S = "light.turn_on"',
                                  'H = "127.0.0.1"', 'H = "example.invalid"'])
def test_placeholders_and_code_are_not_reported(line):
    assert infra_literals.scan_text("x.py", line) == []


def test_report_only_by_default_strict_fails(tmp_path):
    p = tmp_path / "x.py"
    p.write_text('H = "192.168.9.9"\n')
    assert infra_literals.main([str(p)]) == 0 and infra_literals.main(["--strict", str(p)]) == 1
