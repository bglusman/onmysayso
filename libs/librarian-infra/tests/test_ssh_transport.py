"""SSH transport: pinned config, argv shape, hostile values, remote probes against a fake runner, and the doctor
with an ssh host (reachable, unreachable). No test opens a real connection."""

import re
import stat as statmod
from pathlib import Path

import pytest

from librarian_infra.doctor import run_doctor
from librarian_infra.doctor_report import Severity
from librarian_infra.manifest import load_manifests
from librarian_infra.probes import FileStat
from librarian_infra.site import Host, load_site
from librarian_infra.ssh_transport import (HostKey, RunResult, SshProbes, TransportError, check_remote_path,
                                           fetch_host_keys, quote_argv, render_ssh_config, ssh_argv, state_dir,
                                           subprocess_runner, trust_host_keys, write_ssh_config)

CFG = Path("/state/ssh_config")
HOST = Host("dock", "ssh", "192.0.2.10", "librarian", "/keys/id_ed25519")


class FakeRunner:
    """Answers by the remote command's first word; records every argv it was given."""

    def __init__(self, answers=None, down=False):
        self.answers, self.down, self.calls = dict(answers or {}), down, []

    def __call__(self, argv, timeout):
        self.calls.append(list(argv))
        if self.down:
            return RunResult(255, "")
        remote = argv[-1].split()[0]
        return self.answers.get(remote, RunResult(0, ""))


def test_config_pins_every_option_and_never_inherits():
    text = render_ssh_config([HOST], Path("/state/known_hosts"))
    for line in ("BatchMode yes", "StrictHostKeyChecking yes", "GlobalKnownHostsFile /dev/null", "IdentitiesOnly yes",
                 "IdentityAgent none", "ForwardAgent no", "ClearAllForwardings yes", "PermitLocalCommand no",
                 "VerifyHostKeyDNS no", 'UserKnownHostsFile "/state/known_hosts"', "HostName 192.0.2.10", "User librarian",
                 'IdentityFile "/keys/id_ed25519"'):
        assert line in text
    for banned in ("ProxyCommand", "ProxyJump", "Include", "accept-new", "StrictHostKeyChecking no", "ControlPersist"):
        assert banned not in text
    assert "ControlMaster no" in text and "ControlPath none" in text   # a persistent master hangs captured callers


def test_argv_puts_dash_f_first_and_dashdash_before_the_alias_and_quotes_once():
    argv = ssh_argv(CFG, "dock", ["stat", "-c", "%f %s", "--", "/etc/a b"])
    assert argv[:3] == ["ssh", "-F", str(CFG)] and argv[3] == "--" and argv[4] == "dock"
    assert argv[5] == "stat -c '%f %s' -- '/etc/a b'" and len(argv) == 6
    assert quote_argv(["echo", "a;rm -rf /"]) == "echo 'a;rm -rf /'"


@pytest.mark.parametrize("bad", [
    Host("dock", "ssh", "-oProxyCommand=evil", "librarian", ""),
    Host("dock", "ssh", "192.0.2.10", "-x", ""),
    Host("dock", "ssh", "192.0.2.10", "Bad User", ""),
    Host("dock", "ssh", "192.0.2.10", "librarian", "/keys/../id"),
    Host("-dock", "ssh", "192.0.2.10", "librarian", ""),
    Host("do ck", "ssh", "192.0.2.10", "librarian", ""),
    Host("here", "local", "127.0.0.1", "", ""),
])
def test_hostile_or_wrong_host_values_are_refused(bad):
    with pytest.raises(ValueError):
        render_ssh_config([bad], Path("/state/known_hosts"))
    with pytest.raises(ValueError):
        SshProbes(bad, CFG, FakeRunner())


@pytest.mark.parametrize("path", ["etc/x", "/a/../b", "/a b", "/a;b", "/a\nb", "/$(x)"])
def test_remote_paths_are_validated_before_use(path):
    with pytest.raises(ValueError):
        check_remote_path(path)
    with pytest.raises(ValueError):
        SshProbes(HOST, CFG, FakeRunner()).stat(path)


def test_stat_process_and_ping_use_only_fixed_argv():
    r = FakeRunner({"stat": RunResult(0, "81a4 12\n"), "ps": RunResult(0, "systemd\n/usr/bin/python3\nendpoint.py\n")})
    p = SshProbes(HOST, CFG, r)
    assert p.stat("/etc/x") == FileStat(mode=0o100644, size=12, is_file=True)
    assert "endpoint.py" in p.process_names() and "python3" in p.process_names()
    assert p.ping() == (True, "")
    assert [c[-1] for c in r.calls][0] == "stat -c '%f %s' -- /etc/x"
    assert all(c[:3] == ["ssh", "-F", str(CFG)] for c in r.calls)


def test_missing_file_is_none_and_a_dead_host_raises():
    assert SshProbes(HOST, CFG, FakeRunner({"stat": RunResult(1, "")})).stat("/nope") is None
    with pytest.raises(TransportError):
        SshProbes(HOST, CFG, FakeRunner(down=True)).stat("/x")
    assert SshProbes(HOST, CFG, FakeRunner(down=True)).ping() == (False, "unreachable")
    with pytest.raises(TransportError):
        SshProbes(HOST, CFG, FakeRunner({"stat": RunResult(0, "garbage")})).stat("/x")


def test_directory_is_not_a_regular_file():
    r = FakeRunner({"stat": RunResult(0, f"{statmod.S_IFDIR | 0o755:x} 4096\n")})
    assert SshProbes(HOST, CFG, r).stat("/etc").is_file is False


def test_runner_clears_the_environment_and_times_out(tmp_path, monkeypatch):
    script = tmp_path / "ssh"
    script.write_text("#!/bin/sh\necho \"${SECRET_SENTINEL:-unset}\"\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("SECRET_SENTINEL", "leaked")
    assert subprocess_runner(["ssh"], 5) == RunResult(0, "unset\n")
    assert subprocess_runner(["definitely-not-a-command"], 5).code == 255


CORE_LIKE = """
schema = 2
id = "core"
version = "1.0.0"
summary = "core-like manifest for the ssh doctor tests"
[[config]]
key = "port"
type = "port"
default = 8765
[[config]]
key = "config_path"
type = "path"
default = "/etc/librarian/household.json"
[[config]]
key = "commit"
type = "string"
required = true
[[config]]
key = "llm_url"
type = "url"
required = true
[[config]]
key = "llm_model"
type = "string"
required = true
[[health]]
name = "port"
title = "accepts connections"
kind = "tcp"
host = "127.0.0.1"
on_host = true
port = "${port}"
[[health]]
name = "process"
title = "process is running"
kind = "process"
name_contains = "python"
severity = "warn"
[[health]]
name = "household-file"
title = "household file"
kind = "file"
path = "${config_path}"
mode_max = "0640"
non_empty = true
severity = "warn"
fix = "tighten-mode"
"""

SITE = """
schema = 1
site = "t"
[hosts.dock]
transport = "ssh"
address = "192.0.2.10"
user = "librarian"
[components.core]
host = "dock"
[components.core.config]
config_path = "/etc/librarian/household.json"
commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
llm_url = "http://192.0.2.20:8080"
llm_model = "m"
"""


def _doctor(tmp_path, runner):
    s = tmp_path / "site.toml"
    s.write_text(SITE)
    site = load_site(s)
    m = tmp_path / "m" / "component.toml"
    m.parent.mkdir()
    m.write_text(CORE_LIKE)
    probes = SshProbes(site.hosts["dock"], CFG, runner)
    return run_doctor(site, load_manifests([m]), probes, host_probes={"dock": probes}, timeout_cap=0.2)


def test_doctor_checks_files_and_processes_on_an_ssh_host(tmp_path):
    r = FakeRunner({"stat": RunResult(0, "81a0 40\n"), "ps": RunResult(0, "python3\n")})   # 0640, non-empty
    comp = _doctor(tmp_path, r).components[0]
    by = {c.name: c.severity for c in comp.checks}
    assert by["process"] == Severity.OK and by["household-file"] == Severity.OK


def test_doctor_flags_a_wide_mode_on_the_remote_file(tmp_path):
    r = FakeRunner({"stat": RunResult(0, "81a4 40\n"), "ps": RunResult(0, "python3\n")})   # 0644 > 0640
    comp = _doctor(tmp_path, r).components[0]
    assert {c.name: c.severity for c in comp.checks}["household-file"] == Severity.WARN


def test_doctor_reports_an_unreachable_host_once_and_skips_the_rest(tmp_path):
    comp = _doctor(tmp_path, FakeRunner(down=True)).components[0]
    sev = [(c.name, c.severity) for c in comp.checks]
    assert ("host", Severity.UNREACHABLE) in sev
    assert all(s == Severity.SKIP for n, s in sev if n not in ("host", "config"))
    assert not any(c.severity == Severity.FAIL for c in comp.checks if c.name != "host")


def test_only_listed_modules_may_import_subprocess_or_socket():
    """Design section 4: inside this lib only the probe and ssh modules open sockets or run processes."""
    allowed = {"probes.py", "ssh_transport.py"}
    src = Path(__file__).resolve().parents[1] / "src" / "librarian_infra"

    def bad(text):
        return re.search(r"^\s*(import|from)\s+(subprocess|socket)\b", text, re.M)

    assert sorted(p.name for p in src.glob("*.py") if bad(p.read_text())) == sorted(allowed)
    assert bad("import subprocess\n") and bad("from socket import x\n") and not bad("# import subprocess\n")


SCAN = "192.0.2.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample"


def _trust_runner(calls):
    def run(argv, timeout):
        calls.append(list(argv))
        if argv[0] == "ssh-keyscan":
            return RunResult(0, SCAN + "\n# comment\nnot a key line\n")
        if argv[0] == "ssh-keygen":
            return RunResult(0, "256 SHA256:abc192.0.2.10 (ED25519)\n")
        return RunResult(255, "")
    return run


def test_state_dir_follows_xdg_and_config_is_private(tmp_path):
    assert state_dir({"XDG_STATE_HOME": "/x"}, Path("/home/u")) == Path("/x/librarian")
    assert state_dir({}, Path("/home/u")) == Path("/home/u/.local/state/librarian")
    cfg = write_ssh_config([HOST], tmp_path / "state")
    assert statmod.S_IMODE(cfg.stat().st_mode) == 0o600
    assert statmod.S_IMODE((tmp_path / "state").stat().st_mode) == 0o700
    assert statmod.S_IMODE((tmp_path / "state" / "known_hosts").stat().st_mode) == 0o600
    assert "HostName 192.0.2.10" in cfg.read_text()


def test_fetch_shows_fingerprints_and_trusts_nothing(tmp_path):
    calls = []
    keys = fetch_host_keys(HOST, tmp_path, _trust_runner(calls))
    assert [k.keytype for k in keys] == ["ssh-ed25519"] and "SHA256:" in keys[0].fingerprint
    assert calls[0][:2] == ["ssh-keyscan", "-T"] and calls[0][-2:] == ["--", "192.0.2.10"]
    assert not (tmp_path / "known_hosts").exists() or (tmp_path / "known_hosts").read_text() == ""
    assert not (tmp_path / "scan.tmp").exists()


def test_trust_appends_only_confirmed_keys_once_to_the_doctor_owned_file(tmp_path):
    keys = [HostKey(SCAN, "ssh-ed25519", "SHA256:abc")]
    assert trust_host_keys(keys, tmp_path) == 1 and trust_host_keys(keys, tmp_path) == 0
    known = tmp_path / "known_hosts"
    assert known.read_text() == SCAN + "\n" and statmod.S_IMODE(known.stat().st_mode) == 0o600


def test_fetch_refuses_a_hostile_address(tmp_path):
    with pytest.raises(ValueError):
        fetch_host_keys(Host("dock", "ssh", "-oProxyCommand=x", "librarian", ""), tmp_path, _trust_runner([]))


def test_on_host_connect_runs_one_fixed_script_and_maps_exit_codes():
    for code, ok, reason in ((0, True, ""), (111, False, "refused"), (124, False, "timeout"), (255, False, "unreachable"), (1, False, "error")):
        r = FakeRunner({"python3": RunResult(code, "")})
        out = SshProbes(HOST, CFG, r).tcp_connect_on_host("127.0.0.1", 8765, 3)
        assert (out.ok, out.reason) == (ok, reason)
    argv = r.calls[0]
    assert argv[:3] == ["ssh", "-F", str(CFG)] and argv[3] == "--" and argv[4] == "dock"
    assert argv[5].startswith("python3 -c ") and argv[5].endswith(" 127.0.0.1 8765 3")      # host and port are positional
    for bad in (("-oProxyCommand=x", 80), ("a b", 80), ("127.0.0.1", 0), ("127.0.0.1", 70000)):
        with pytest.raises(ValueError):
            SshProbes(HOST, CFG, FakeRunner()).tcp_connect_on_host(*bad, 3)


def test_the_doctor_uses_the_on_host_connect_for_a_loopback_service(tmp_path):
    r = FakeRunner({"python3": RunResult(0, ""), "stat": RunResult(0, "81a0 40\n"), "ps": RunResult(0, "python3\n")})
    comp = _doctor(tmp_path, r).components[0]
    assert {c.name: c.severity for c in comp.checks}["port"] == Severity.OK
    assert any(c[-1].startswith("python3 -c ") for c in r.calls)


def test_on_host_get_runs_one_fixed_script_and_returns_the_status():
    r = FakeRunner({"python3": RunResult(0, "200\n")})
    out = SshProbes(HOST, CFG, r).http_get_on_host("http://127.0.0.1:18090/v1/models", 3)
    assert out.status == 200 and r.calls[0][5].startswith("python3 -c ") and r.calls[0][5].endswith(" 127.0.0.1 18090 /v1/models 3")
    assert SshProbes(HOST, CFG, FakeRunner({"python3": RunResult(0, "401\n")})).http_get_on_host("http://127.0.0.1:1/", 3).status == 401
    assert SshProbes(HOST, CFG, FakeRunner({"python3": RunResult(111, "")})).http_get_on_host("http://127.0.0.1:1/", 3).reason == "refused"
    for bad in ("https://127.0.0.1/", "http://-oProxyCommand=x/", "http://127.0.0.1/a b", "http://127.0.0.1/;rm"):
        with pytest.raises(ValueError):
            SshProbes(HOST, CFG, FakeRunner()).http_get_on_host(bad, 3)


def test_a_scanned_key_line_for_another_host_is_ignored(tmp_path):
    def run(argv, timeout, input=None):
        if argv[0] == "ssh-keyscan":
            return RunResult(0, "* ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIWild\n192.0.2.99 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOther\n"
                                "192.0.2.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMine\n")
        return RunResult(0, "256 SHA256:x (ED25519)\n")
    keys = fetch_host_keys(HOST, tmp_path, run)
    assert [k.line.split()[0] for k in keys] == ["192.0.2.10"]


def test_a_changed_host_key_is_refused_unless_replace_is_given(tmp_path):
    from librarian_infra.ssh_transport import HostKeyChanged
    old = HostKey("192.0.2.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOld", "ssh-ed25519", "SHA256:old")
    new = HostKey("192.0.2.10 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINew", "ssh-ed25519", "SHA256:new")
    assert trust_host_keys([old], tmp_path) == 1
    with pytest.raises(HostKeyChanged):
        trust_host_keys([new], tmp_path)
    assert (tmp_path / "known_hosts").read_text() == old.line + "\n"            # nothing was added beside it
    assert trust_host_keys([new], tmp_path, replace=True) == 1
    assert (tmp_path / "known_hosts").read_text() == new.line + "\n"            # replaced, not duplicated
    assert trust_host_keys([new], tmp_path) == 0


def test_a_state_directory_with_a_space_still_works_and_a_quote_is_refused(tmp_path):
    d = tmp_path / "my state"
    cfg = write_ssh_config([HOST], d)
    assert f'UserKnownHostsFile "{d}/known_hosts"' in cfg.read_text()
    with pytest.raises(ValueError):
        render_ssh_config([HOST], Path('/tmp/a"b/known_hosts'))
