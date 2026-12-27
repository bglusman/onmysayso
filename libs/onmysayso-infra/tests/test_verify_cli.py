"""Tests for ``onmysayso verify`` (local and remote SSH paths). No real SSH connection is opened."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import pytest

from onmysayso_infra import cli
from onmysayso_infra.ssh_transport import RunResult, local_verify_runner
from onmysayso_infra.verify_cli import VerifyCliError, parse_env_file

SITE_SSH = """
schema = 1
site = "home"
[hosts.dock]
transport = "ssh"
address = "192.0.2.10"
user = "onmysayso"
[components.core]
host = "dock"
[components.core.config]
app_dir = "/srv/onmysayso"
commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
llm_url = "http://192.0.2.20:8080"
llm_model = "m"
"""

SITE_SSH_DEFAULT_APP_DIR = """
schema = 1
site = "home"
[hosts.dock]
transport = "ssh"
address = "192.0.2.10"
user = "onmysayso"
[components.core]
host = "dock"
[components.core.config]
commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
llm_url = "http://192.0.2.20:8080"
llm_model = "m"
"""

SITE_LOCAL = """
schema = 1
site = "home"
[hosts.me]
transport = "local"
[components.core]
host = "me"
[components.core.config]
app_dir = "/nonexistent/onmysayso"
commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
llm_url = "http://127.0.0.1:8080"
llm_model = "m"
"""


def test_parse_env_file_no_shell_eval_and_no_secret_leak(tmp_path: Path):
    env_file = tmp_path / "secrets.env"
    env_file.write_text(
        "# comment line\n"
        "\n"
        "TOKEN=abc $NOT_EXPANDED $(touch nope) ; part\n"
        'QUOTED="hello $WORLD"\n'
        "SINGLE='raw value'\n"
        "export EXPORTED=yes\n",
        encoding="utf-8",
    )
    parsed = parse_env_file(env_file)
    assert parsed == {
        "TOKEN": "abc $NOT_EXPANDED $(touch nope) ; part",
        "QUOTED": "hello $WORLD",
        "SINGLE": "raw value",
        "EXPORTED": "yes",
    }

    bad = tmp_path / "bad.env"
    bad.write_text("SECRET_CANARY_VALUE_XYZ\n", encoding="utf-8")
    with pytest.raises(VerifyCliError, match="line 1") as exc_info:
        parse_env_file(bad)
    assert "SECRET_CANARY_VALUE_XYZ" not in str(exc_info.value)


def test_local_verify_invokes_module_and_loads_env_file_without_shell(tmp_path: Path, monkeypatch, capsys):
    sat = tmp_path / "sat.toml"
    sat.write_text('[room]\nname = "k"\n', encoding="utf-8")
    env_file = tmp_path / "core.env"
    marker = tmp_path / "should_not_exist"
    env_file.write_text(f"MY_VERIFY_CANARY=a$(touch {marker}) $HOME\n", encoding="utf-8")

    seen: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_local(argv, timeout, env=None):
        seen.append((list(argv), env))
        assert timeout == 60.0
        return RunResult(0, "PASS accounts: ok\nSummary: 5/5 passed\n")

    monkeypatch.setattr(cli, "LOCAL_RUNNER", fake_local)
    assert cli.main(["verify", "--satellite", str(sat)]) == 0
    assert seen[-1] == ([sys.executable, "-m", "onmysayso_client.verify", "--config", str(sat.resolve())], None)
    assert "Summary: 5/5 passed" in capsys.readouterr().out

    assert cli.main(["verify", "--satellite", str(sat), "--env-file", str(env_file)]) == 0
    argv, env = seen[-1]
    assert argv == [sys.executable, "-m", "onmysayso_client.verify", "--config", str(sat.resolve())]
    assert env is not None
    assert env["MY_VERIFY_CANARY"] == f"a$(touch {marker}) $HOME"
    assert not marker.exists()

    # Confirm real local_verify_runner passes env cleanly without executing shell syntax.
    res = local_verify_runner(
        [sys.executable, "-c", "import os; print(os.environ.get('MY_VERIFY_CANARY'))"],
        timeout=10.0,
        env=env,
    )
    assert res.code == 0 and res.stdout.strip() == f"a$(touch {marker}) $HOME"
    assert not marker.exists()


def test_local_verify_propagates_failure_filters_stderr_and_rejects_missing_files(tmp_path: Path, monkeypatch, capsys):
    sat = tmp_path / "sat.toml"
    sat.write_text('[room]\nname = "k"\n', encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "LOCAL_RUNNER",
        lambda argv, timeout, env=None: RunResult(1, "FAIL room: bad\nSummary: 4/5 passed\n", "SECRET_STDERR_CANARY\n"),
    )
    assert cli.main(["verify", "--satellite", str(sat)]) == 1
    out = capsys.readouterr()
    assert "FAIL room: bad" in out.out
    assert "SECRET_STDERR_CANARY" not in out.err

    monkeypatch.setattr(
        cli,
        "LOCAL_RUNNER",
        lambda argv, timeout, env=None: RunResult(2, "", "SECRET_STDERR_CANARY\n"),
    )
    assert cli.main(["verify", "--satellite", str(sat)]) == 2
    err = capsys.readouterr().err
    assert "exited with code 2" in err
    assert "SECRET_STDERR_CANARY" not in err

    assert cli.main(["verify", "--satellite", str(tmp_path / "missing.toml")]) == 2
    assert "not found" in capsys.readouterr().err

    assert cli.main(["verify", "--satellite", str(sat), "--env-file", str(tmp_path / "missing.env")]) == 2
    assert "not found" in capsys.readouterr().err


def test_ssh_verify_uses_site_app_dir_and_python_env_loader(tmp_path: Path, monkeypatch, capsys):
    site = tmp_path / "site.toml"
    site.write_text(SITE_SSH, encoding="utf-8")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    calls: list[list[str]] = []

    def fake_ssh(argv, timeout):
        calls.append(list(argv))
        assert timeout == 60.0
        return RunResult(0, "PASS accounts: ok\nSummary: 5/5 passed\n")

    monkeypatch.setattr(cli, "RUNNER", fake_ssh)
    code = cli.main(
        [
            "verify",
            "--site",
            str(site),
            "--host",
            "dock",
            "--satellite",
            "/etc/onmysayso/kitchen.toml",
            "--env-file",
            "/etc/onmysayso/core.env",
        ]
    )
    assert code == 0
    assert "Summary: 5/5 passed" in capsys.readouterr().out
    argv = calls[0]
    assert argv[0] == "ssh" and argv[1] == "-F" and argv[3] == "--" and argv[4] == "dock"
    remote = shlex.split(argv[5])
    assert remote[0] == "/srv/onmysayso/.venv/bin/python"
    assert remote[1] == "-c"
    assert remote[3:] == [
        "/etc/onmysayso/core.env",
        "/srv/onmysayso/.venv/bin/python",
        "-m",
        "onmysayso_client.verify",
        "--config",
        "/etc/onmysayso/kitchen.toml",
    ]
    # Execute the remote env-loader snippet locally to confirm it loads NAME=value literally with no shell evaluation.
    env_file = tmp_path / "remote.env"
    marker = tmp_path / "remote_marker"
    env_file.write_text(f"TOK=abc$(touch {marker}) $NOPE\n", encoding="utf-8")
    res = local_verify_runner(
        [
            sys.executable,
            "-c",
            remote[2],
            str(env_file),
            sys.executable,
            "-c",
            "import os; print(os.environ.get('TOK'))",
        ],
        timeout=10.0,
    )
    assert res.code == 0 and res.stdout.strip() == f"abc$(touch {marker}) $NOPE"
    assert not marker.exists()

    # Invalid line on remote must print verify's error without echoing the line value.
    bad_env = tmp_path / "bad_remote.env"
    bad_env.write_text("SECRET_REMOTE_LINE_CANARY\n", encoding="utf-8")
    bad_res = local_verify_runner(
        [sys.executable, "-c", remote[2], str(bad_env), sys.executable, "-c", "pass"],
        timeout=10.0,
    )
    assert bad_res.code == 2
    assert "onmysayso verify: error: invalid line 1 in env file" in bad_res.stderr
    assert "SECRET_REMOTE_LINE_CANARY" not in bad_res.stderr


def test_ssh_verify_reports_exit_code_forwards_only_verify_errors_and_distinguishes_timeout(tmp_path: Path, monkeypatch, capsys):
    site = tmp_path / "site.toml"
    site.write_text(SITE_SSH, encoding="utf-8")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    # Remote exit 2 with empty stdout and no verify error line -> names host and exit code.
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: RunResult(2, "", "SECRET_REMOTE_STDERR\n"))
    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/k.toml"]) == 2
    err = capsys.readouterr().err
    assert "dock" in err and "2" in err
    assert "SECRET_REMOTE_STDERR" not in err

    # Remote exit 2 carrying verify's own error line alongside arbitrary stderr -> forwards only verify's line.
    monkeypatch.setattr(
        cli,
        "RUNNER",
        lambda argv, timeout: RunResult(
            2,
            "",
            "noise: SECRET_TOKEN_CANARY\nonmysayso verify: error: environment variable T is unset or blank\n",
        ),
    )
    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/k.toml"]) == 2
    err = capsys.readouterr().err
    assert "onmysayso verify: error: environment variable T is unset or blank" in err
    assert "SECRET_TOKEN_CANARY" not in err

    # Remote timeout -> reports timeout naming host, NOT unreachable / site trust.
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: RunResult(255, "", "", timed_out=True))
    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/k.toml"]) == 1
    err = capsys.readouterr().err
    assert "dock" in err and "timed out" in err and "60s" in err
    assert "site trust" not in err


def test_ssh_verify_falls_back_to_manifest_app_dir_default(tmp_path: Path, monkeypatch):
    site = tmp_path / "site.toml"
    site.write_text(SITE_SSH_DEFAULT_APP_DIR, encoding="utf-8")
    root = tmp_path / "root"
    (root / "deploy" / "core").mkdir(parents=True)
    (root / "apps").mkdir()
    (root / "deploy" / "core" / "component.toml").write_text(
        'schema = 2\nid = "core"\nversion = "1.0.0"\nsummary = "s"\n'
        '[[config]]\nkey = "app_dir"\ntype = "path"\ndefault = "/opt/from-manifest"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    calls: list[list[str]] = []
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: (calls.append(list(argv)), RunResult(0, "Summary: 5/5 passed\n"))[1])

    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--root", str(root), "--satellite", "/etc/onmysayso/k.toml"]) == 0
    remote = shlex.split(calls[0][5])
    assert remote == ["/opt/from-manifest/.venv/bin/python", "-m", "onmysayso_client.verify", "--config", "/etc/onmysayso/k.toml"]


def test_ssh_verify_rejects_bad_paths_and_reports_unreachable(tmp_path: Path, monkeypatch, capsys):
    site = tmp_path / "site.toml"
    site.write_text(SITE_SSH, encoding="utf-8")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/../escape.toml"]) == 2
    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/k.toml", "--env-file", "/etc/a;b"]) == 2
    assert cli.main(["verify", "--site", str(site), "--host", "missing", "--satellite", "/etc/k.toml"]) == 2

    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: RunResult(255, ""))
    assert cli.main(["verify", "--site", str(site), "--host", "dock", "--satellite", "/etc/k.toml"]) == 1
    err = capsys.readouterr().err
    assert "unreachable" in err and "onmysayso site trust dock" in err


def test_local_host_in_site_file_runs_locally(tmp_path: Path, monkeypatch):
    site = tmp_path / "site.toml"
    site.write_text(SITE_LOCAL, encoding="utf-8")
    sat = tmp_path / "sat.toml"
    sat.write_text('[room]\nname = "k"\n', encoding="utf-8")
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "LOCAL_RUNNER", lambda argv, timeout, env=None: (seen.append(list(argv)), RunResult(0, "Summary: 5/5 passed\n"))[1])
    assert os.environ.get("PATH") is not None
    assert cli.main(["verify", "--site", str(site), "--host", "me", "--satellite", str(sat)]) == 0
    assert seen[0] == [sys.executable, "-m", "onmysayso_client.verify", "--config", str(sat.resolve())]
