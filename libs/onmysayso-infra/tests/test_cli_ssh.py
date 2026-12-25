"""The command with an ssh host: site trust (confirmation required, nothing written without it) and the doctor
reporting an unreachable ssh host. A fake runner replaces ssh; no connection is opened."""

import io
import json
import stat as statmod

import pytest

from onmysayso_infra import cli
from onmysayso_infra.ssh_transport import RunResult

SITE = """
schema = 1
site = "t"
[hosts.dock]
transport = "ssh"
address = "192.0.2.10"
user = "onmysayso"
[hosts.here]
transport = "local"
[components.core]
host = "dock"
[components.core.config]
config_path = "/etc/onmysayso/household.json"
commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
llm_url = "http://192.0.2.20:8080"
llm_model = "m"
"""
SCAN = "192.0.2.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample"


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "site.toml").write_text(SITE)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("ONMYSAYSO_SITE", str(tmp_path / "site.toml"))
    return tmp_path


def _runner(up=True):
    def run(argv, timeout):
        if argv[0] == "ssh-keyscan":
            return RunResult(0, SCAN + "\n")
        if argv[0] == "ssh-keygen":
            return RunResult(0, "256 SHA256:exampleFingerprint (ED25519)\n")
        return RunResult(0 if up else 255, "")
    return run


def test_trust_needs_a_typed_yes_and_writes_nothing_otherwise(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RUNNER", _runner())
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    assert cli.main(["site", "trust", "dock"]) == 1
    known = env / "state" / "onmysayso" / "known_hosts"
    assert not known.exists() or known.read_text() == ""
    assert "SHA256:exampleFingerprint" in capsys.readouterr().out


def test_trust_with_nobody_to_answer_trusts_nothing(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RUNNER", _runner())
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert cli.main(["site", "trust", "dock"]) == 1
    known = env / "state" / "onmysayso" / "known_hosts"
    assert not known.exists() or known.read_text() == ""
    assert "Nothing was trusted" in capsys.readouterr().out


def test_trust_on_yes_writes_the_doctor_owned_file_only(env, monkeypatch):
    monkeypatch.setattr(cli, "RUNNER", _runner())
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert cli.main(["site", "trust", "dock"]) == 0
    known = env / "state" / "onmysayso" / "known_hosts"
    assert known.read_text() == SCAN + "\n" and statmod.S_IMODE(known.stat().st_mode) == 0o600


@pytest.mark.parametrize("host", ["here", "nope"])
def test_trust_refuses_a_non_ssh_or_unknown_host(env, monkeypatch, host):
    monkeypatch.setattr(cli, "RUNNER", _runner())
    assert cli.main(["site", "trust", host]) == 2


def test_doctor_reports_an_unreachable_ssh_host_with_the_trust_hint(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RUNNER", _runner(up=False))
    root = env / "root"
    (root / "deploy" / "core").mkdir(parents=True)
    (root / "apps").mkdir()
    (root / "deploy" / "core" / "component.toml").write_text(
        'schema = 2\nid = "core"\nversion = "1.0.0"\nsummary = "s"\n[[config]]\nkey = "commit"\ntype = "string"\nrequired = true\n'
        '[[health]]\nname = "p"\nkind = "process"\nname_contains = "python"\n')
    code = cli.main(["doctor", "--json", "--root", str(root), "--component", "core"])
    out = capsys.readouterr().out
    assert code == 1
    assert json.loads(out)["summary"]["unreachable"] == 1
    assert "onmysayso site trust dock" in out


def test_trust_refuses_a_changed_key_and_replaces_it_only_with_the_flag(env, monkeypatch, capsys):
    known = env / "state" / "onmysayso" / "known_hosts"
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    monkeypatch.setattr(cli, "RUNNER", _runner())
    assert cli.main(["site", "trust", "dock"]) == 0
    first = known.read_text()
    changed = SCAN.replace("IExample", "IChanged")

    def run(argv, timeout):
        if argv[0] == "ssh-keyscan":
            return RunResult(0, changed + "\n")
        return RunResult(0, "256 SHA256:other (ED25519)\n")
    monkeypatch.setattr(cli, "RUNNER", run)
    assert cli.main(["site", "trust", "dock"]) == 2
    assert "REFUSED" in capsys.readouterr().err and known.read_text() == first
    assert cli.main(["site", "trust", "dock", "--replace"]) == 0
    assert known.read_text() == changed + "\n"
