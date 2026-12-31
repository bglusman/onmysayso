"""`onmysayso setup` end to end into a staging directory: plan is read-only, apply needs the reviewed hash,
a second apply does nothing, rollback leaves the staging directory empty."""

import io
import re

import pytest
from infra_fakes import local_ssh_runner

from onmysayso_infra import cli
from onmysayso_infra.ssh_transport import RunResult

MANIFEST = '''
schema = 2
id = "demo"
version = "1.0.0"
summary = "demo"
[[config]]
key = "state_dir"
type = "path"
required = true
[[install]]
id = "state"
kind = "dir"
path = "${state_dir}"
mode = "0700"
[[install]]
id = "env"
kind = "secret-file"
path = "${state_dir}/demo.env"
mode = "0600"
names = ["DEMO_TOKEN"]
after = ["state"]
[[install]]
id = "conf"
kind = "file"
path = "${state_dir}/demo.conf"
mode = "0640"
content_file = "demo.conf.tmpl"
after = ["state"]
'''
SITE = '''
schema = 1
site = "t"
[hosts.here]
transport = "local"
[components.demo]
host = "here"
[components.demo.config]
state_dir = "/var/lib/demo"
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "deploy" / "demo"
    root.mkdir(parents=True)
    (root / "component.toml").write_text(MANIFEST)
    (root / "demo.conf.tmpl").write_text("state=${state_dir}\n")
    (tmp_path / "repo" / "apps").mkdir()
    (tmp_path / "site.toml").write_text(SITE)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("ONMYSAYSO_SITE", str(tmp_path / "site.toml"))
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: RunResult(0, ""))
    stage = tmp_path / "stage"
    stage.mkdir()
    return tmp_path, ["--root", str(tmp_path / "repo"), "--destdir", str(stage)], stage


def _hash(capsys):
    return re.search(r"Plan hash: ([0-9a-f]{64})", capsys.readouterr().out).group(1)


def test_plan_changes_nothing_and_apply_needs_the_reviewed_hash(env, capsys):
    tmp, common, stage = env
    assert cli.main(["setup", "plan", *common]) == 0
    h = _hash(capsys)
    assert list(stage.iterdir()) == []
    assert cli.main(["setup", "apply", "--plan-hash", "0" * 64, "--yes", *common]) == 2
    assert list(stage.iterdir()) == []
    assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common]) == 0
    assert (stage / "var/lib/demo/demo.conf").read_text() == "state=/var/lib/demo\n"
    assert "DEMO_TOKEN=" in (stage / "var/lib/demo/demo.env").read_text()


def test_a_second_apply_does_nothing_and_confirmation_is_required_without_yes(env, capsys, monkeypatch):
    tmp, common, stage = env
    cli.main(["setup", "plan", *common])
    h = _hash(capsys)
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    assert cli.main(["setup", "apply", "--plan-hash", h, *common]) == 1
    assert list(stage.iterdir()) == []
    assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common]) == 0
    cli.main(["setup", "plan", *common])
    h2 = _hash(capsys)
    assert cli.main(["setup", "apply", "--plan-hash", h2, "--yes", *common]) == 0
    assert "Nothing to do" in capsys.readouterr().out


def test_with_no_terminal_it_changes_nothing_and_names_the_option(env, capsys, monkeypatch):
    _, common, stage = env
    cli.main(["setup", "plan", *common])
    h = _hash(capsys)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert cli.main(["setup", "apply", *common, "--plan-hash", h]) == 1
    assert list(stage.iterdir()) == []
    assert "--yes" in capsys.readouterr().out
    cli.main(["setup", "plan", *common])
    assert _hash(capsys) == h and cli.main(["setup", "apply", *common, "--plan-hash", h, "--yes"]) == 0


def test_rollback_by_run_id_empties_the_staging_directory(env, capsys):
    tmp, common, stage = env
    cli.main(["setup", "plan", *common])
    h = _hash(capsys)
    cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common])
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    assert cli.main(["setup", "rollback", run_id, "--yes", *common]) == 0
    assert not (stage / "var/lib/demo").exists()


def test_an_unset_setting_and_an_ssh_host_are_clear_errors(env, capsys, tmp_path):
    tmp, common, stage = env
    (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', ""))
    assert cli.main(["setup", "plan", *common]) == 2
    (tmp / "site.toml").write_text(SITE.replace('transport = "local"', 'transport = "ssh"\naddress = "192.0.2.9"'))
    assert cli.main(["setup", "plan", *common]) == 2


def test_setup_over_an_ssh_host_plans_applies_and_rolls_back(env, capsys, monkeypatch):
    tmp, common, stage = env
    monkeypatch.setattr(cli, "RUNNER", local_ssh_runner())
    base = tmp / "remote" / "demo"
    (tmp / "site.toml").write_text(SITE.replace('transport = "local"', 'transport = "ssh"\naddress = "192.0.2.9"\nuser = "onmysayso"')
                                   .replace("/var/lib/demo", str(base)))
    args = ["--root", str(tmp / "repo")]
    (tmp / "remote").mkdir()
    assert cli.main(["setup", "plan", *args]) == 0
    h = _hash(capsys)
    assert not base.exists()
    assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *args]) == 0
    assert (base / "demo.conf").read_text() == f"state={base}\n" and "DEMO_TOKEN=" in (base / "demo.env").read_text()
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    assert cli.main(["setup", "rollback", run_id, "--yes", *args]) == 0
    assert not base.exists()


def test_setup_over_an_unreachable_ssh_host_is_a_clear_error(env, capsys, monkeypatch):
    tmp, common, stage = env
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout, input=None: RunResult(255, ""))
    (tmp / "site.toml").write_text(SITE.replace('transport = "local"', 'transport = "ssh"\naddress = "192.0.2.9"'))
    assert cli.main(["setup", "plan", "--root", str(tmp / "repo")]) == 2
    assert "unreachable" in capsys.readouterr().err


def test_a_transport_error_while_planning_is_a_plan_error_not_an_internal_error(env, capsys, monkeypatch):
    from onmysayso_infra import setup_cli
    from onmysayso_infra.ssh_transport import TransportError
    tmp, common, stage = env

    def dropped(*a, **k):
        raise TransportError("link dropped while checking")
    monkeypatch.setattr(setup_cli, "make_plan", dropped)
    assert cli.main(["setup", "plan", *common]) == 2
    assert "link dropped" in capsys.readouterr().err


REPAIR_MANIFEST = MANIFEST + '''
[[health]]
name = "env-file"
kind = "file"
path = "${state_dir}/demo.env"
mode_max = "0600"
non_empty = true
fix = "tighten-mode"
'''


def test_repair_tighten_mode_plans_applies_and_rolls_back(env, capsys, monkeypatch):
    tmp, common, stage = env
    (tmp / "repo/deploy/demo/component.toml").write_text(REPAIR_MANIFEST)
    cli.main(["setup", "plan", *common])
    cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common])
    capsys.readouterr()
    env_file = stage / "var/lib/demo/demo.env"
    env_file.chmod(0o644)                                                     # the seeded fault
    assert cli.main(["repair", "plan", "tighten-mode", "--component", "demo", *common]) == 0
    out = capsys.readouterr().out
    assert "TODO" in out and (env_file.stat().st_mode & 0o777) == 0o644       # a plan changes nothing
    h = re.search(r"Plan hash: ([0-9a-f]{64})", out).group(1)
    assert cli.main(["repair", "apply", "tighten-mode", "--component", "demo", "--plan-hash", h, "--yes", *common]) == 0
    assert (env_file.stat().st_mode & 0o777) == 0o600
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    assert cli.main(["repair", "rollback", "tighten-mode", run_id, "--component", "demo", "--yes", *common]) == 0
    assert (env_file.stat().st_mode & 0o777) == 0o644


def test_repair_refuses_an_unmarked_component_and_an_unknown_name(env, capsys):
    tmp, common, stage = env
    assert cli.main(["repair", "plan", "tighten-mode", "--component", "demo", *common]) == 2   # no check marks a fix
    with pytest.raises(SystemExit):
        cli.main(["repair", "plan", "format-disk", "--component", "demo", *common])


def _site(tmp, extra=""):
    (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', 'state_dir = "/var/lib/demo"\n' + extra))


def test_setup_refuses_placeholders_bad_types_and_credentialed_urls(env, capsys):
    tmp, common, stage = env
    m = (tmp / "repo/deploy/demo/component.toml")
    m.write_text(m.read_text().replace('required = true\n[[install]]', 'required = true\n[[config]]\nkey = "endpoint"\ntype = "url"\ndefault = "http://127.0.0.1:1/x"\n[[install]]', 1))
    for extra, needle in (('endpoint = "http://user:pw@host/x"', "credentials"), ('endpoint = "http://h/x?token=1"', "secret"),
                          ('endpoint = "not a url"', "not a valid url"), ('state_dir = "CHANGE-ME"', "placeholder")):
        text = SITE.replace('state_dir = "/var/lib/demo"', 'state_dir = "/var/lib/demo"\n' + extra) if "state_dir" not in extra else SITE.replace('state_dir = "/var/lib/demo"', extra)
        (tmp / "site.toml").write_text(text)
        assert cli.main(["setup", "plan", *common]) == 2
        err = capsys.readouterr().err
        assert needle in err and "pw" not in err and "token=1" not in err, (extra, err)


def test_rollback_works_after_the_site_file_was_edited_and_refuses_another_target(env, capsys):
    tmp, common, stage = env
    cli.main(["setup", "plan", *common])
    h = _hash(capsys)
    cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common])
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', 'state_dir = "/var/lib/elsewhere"'))   # the site changed since the apply
    assert cli.main(["setup", "rollback", run_id, "--yes", *common]) == 0                  # the journal, not the site, says what to undo
    assert not (stage / "var/lib/demo").exists()


def test_rollback_refuses_a_host_with_the_same_name_but_another_address(env, capsys, monkeypatch):
    tmp, common, stage = env
    monkeypatch.setattr(cli, "RUNNER", local_ssh_runner())
    base = tmp / "remote" / "demo"
    (tmp / "remote").mkdir()
    site = SITE.replace('transport = "local"', 'transport = "ssh"\naddress = "192.0.2.9"\nuser = "onmysayso"').replace("/var/lib/demo", str(base))
    (tmp / "site.toml").write_text(site)
    args = ["--root", str(tmp / "repo")]
    cli.main(["setup", "plan", *args])
    cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *args])
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    (tmp / "site.toml").write_text(site.replace("192.0.2.9", "192.0.2.77"))        # same name, different machine
    assert cli.main(["setup", "rollback", run_id, "--yes", *args]) == 2
    assert base.exists()


def test_setup_refuses_a_value_that_would_change_how_a_unit_or_config_reads_it(env, capsys):
    tmp, common, stage = env
    (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', 'state_dir = "/var/lib/demo/a b"'))
    assert cli.main(["setup", "plan", *common]) == 2
    assert "letters, digits" in capsys.readouterr().err


def test_setup_refuses_a_non_secret_query_or_fragment_and_userinfo_in_a_url_setting(env, capsys):
    """The site loader stops secret-shaped values first; these shapes reach the wizard's own guard."""
    tmp, common, stage = env
    m = tmp / "repo/deploy/demo/component.toml"
    m.write_text(m.read_text().replace('required = true\n[[install]]', 'required = true\n[[config]]\nkey = "endpoint"\ntype = "url"\ndefault = "http://127.0.0.1:1/x"\n[[install]]', 1))
    for value in ("http://h/x?a=1", "http://h/x#frag", "http://user@h/x"):
        (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', f'state_dir = "/var/lib/demo"\nendpoint = "{value}"'))
        assert cli.main(["setup", "plan", *common]) == 2, value
        assert "endpoint" in capsys.readouterr().err


def test_the_plan_shows_what_each_step_will_do_and_where_the_manifests_came_from(env, capsys):
    tmp, common, stage = env
    assert cli.main(["setup", "plan", *common]) == 0
    out = capsys.readouterr().out
    assert "Manifests from:" in out and "content sha256" in out and "generates DEMO_TOKEN on the host (values never shown)" in out


def test_apply_into_a_staging_directory_fails_a_command_step_instead_of_running_it_for_real(env, capsys, monkeypatch):
    tmp, common, stage = env
    ran = []
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout, input=None: ran.append(argv) or RunResult(0, ""))
    m = tmp / "repo/deploy/demo/component.toml"
    m.write_text(m.read_text() + '\n[[install]]\nid = "cmd"\nkind = "run"\nargv = ["touch", "/tmp/should-not-exist-from-a-staged-run"]\n'
                 'check = ["false"]\nundo = "none"\nleaves_behind = "nothing"\n')
    assert cli.main(["setup", "plan", *common]) == 2
    assert "staging root" in capsys.readouterr().err
    assert ran == []                                  # no command reached the runner, not even the plan's check


def test_rollback_previews_what_it_will_undo_and_needs_a_typed_yes(env, capsys, monkeypatch):
    tmp, common, stage = env
    cli.main(["setup", "plan", *common])
    cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common])
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    assert cli.main(["setup", "rollback", run_id, *common]) == 1
    out = capsys.readouterr().out
    assert "undoes, newest first" in out and "demo/state" in out and (stage / "var/lib/demo").exists()   # previewed, nothing changed


def test_a_branch_name_for_a_git_sha_setting_is_refused_at_plan_time(tmp_path):
    from onmysayso_infra.setup import SetupError, steps_for_host
    from onmysayso_infra.manifest import load_manifest
    from onmysayso_infra.site import load_site
    m = tmp_path / "d" / "component.toml"
    m.parent.mkdir()
    m.write_text('schema = 2\nid = "x"\nversion = "1"\nsummary = "s"\n[[config]]\nkey = "commit"\ntype = "git-sha"\nrequired = true\n'
                 '[[install]]\nid = "t"\nkind = "tree"\ndest = "/opt/x"\ncommit = "${commit}"\n')
    for bad in ("main", "abc123", "A" * 40):
        s = tmp_path / "s.toml"
        s.write_text(f'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.x]\nhost = "h"\n[components.x.config]\ncommit = "{bad}"\n')
        with pytest.raises(SetupError):
            steps_for_host(load_site(s), {"x": load_manifest(m)}, "h")


@pytest.mark.parametrize("value", ["a b", 'a"b', "a%b", "a$b", "a;b", "a`b", "a\\b", "a'b"])
def test_every_character_outside_the_safe_set_is_refused_in_a_site_setting(env, capsys, value):
    tmp, common, stage = env
    m = tmp / "repo/deploy/demo/component.toml"
    m.write_text(m.read_text().replace('required = true\n[[install]]', 'required = true\n[[config]]\nkey = "label"\ntype = "string"\ndefault = "ok"\n[[install]]', 1))
    (tmp / "site.toml").write_text(SITE.replace('state_dir = "/var/lib/demo"', 'state_dir = "/var/lib/demo"\nlabel = ' + __import__("json").dumps(value)))
    assert cli.main(["setup", "plan", *common]) == 2
    assert "letters, digits" in capsys.readouterr().err


TREE_MANIFEST = '''
schema = 2
id = "demo"
version = "1.0.0"
summary = "demo"
[[config]]
key = "commit"
type = "git-sha"
required = true
[[install]]
id = "source"
kind = "tree"
dest = "/opt/demo"
commit = "${commit}"
[[install]]
id = "unit"
kind = "unit"
name = "demo.service"
content_file = "demo.service.tmpl"
after = ["source"]
'''


def _tree_env(tmp_path, monkeypatch, commit):
    import io as _io
    import tarfile
    from onmysayso_infra import setup_cli

    root = tmp_path / "repo" / "deploy" / "demo"
    root.mkdir(parents=True)
    (root / "component.toml").write_text(TREE_MANIFEST)
    (root / "demo.service.tmpl").write_text("[Service]\nExecStart=/opt/demo/bin\n")
    (tmp_path / "repo" / "apps").mkdir()
    site_path = tmp_path / "site.toml"
    site_text = (
        'schema = 1\nsite = "t"\n[hosts.here]\ntransport = "local"\n'
        f'[components.demo]\nhost = "here"\n[components.demo.config]\ncommit = "{commit}"\n'
    )
    site_path.write_text(site_text)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("ONMYSAYSO_SITE", str(site_path))
    active = {"demo.service": False}

    def runner(argv, timeout, input=None):
        if argv[:2] == ["systemctl", "is-active"]:
            return RunResult(0 if active.get(argv[3]) else 3, "")
        if argv[:2] == ["systemctl", "is-enabled"]:
            return RunResult(0, "")
        if argv[:2] == ["systemctl", "start"]:
            active[argv[3]] = True
        if argv[:2] == ["systemctl", "stop"]:
            active[argv[3]] = False
        return RunResult(0, "")

    def fake_archive(repo, sha):
        buf = _io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            data = f"code-{sha}\n".encode()
            info = tarfile.TarInfo("code.txt")
            info.size = len(data)
            tf.addfile(info, _io.BytesIO(data))
        return buf.getvalue()

    monkeypatch.setattr(cli, "RUNNER", runner)
    monkeypatch.setattr(setup_cli.ssh, "git_archive", fake_archive)

    class _FakeHost(setup_cli.LocalTarget):
        def __init__(self, dest, r):
            super().__init__(dest, r)
            self._allow = True   # runner above is in-memory; never calls real systemctl

    monkeypatch.setattr(setup_cli, "LocalTarget", _FakeHost)
    stage = tmp_path / "stage"
    (stage / "etc/systemd/system").mkdir(parents=True)
    return site_path, ["--root", str(tmp_path / "repo"), "--destdir", str(stage)], stage, active


def _set_commit(site_path, old, new):
    site_path.write_text(site_path.read_text().replace(old, new))


def test_update_apply_prints_commits_and_rollback_is_refused_with_nothing_changed(tmp_path, capsys, monkeypatch):
    sha1, sha2 = "1" * 40, "2" * 40
    site_path, common, stage, active = _tree_env(tmp_path, monkeypatch, sha1)
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    capsys.readouterr()

    _set_commit(site_path, sha1, sha2)
    (tmp_path / "repo/deploy/demo/demo.service.tmpl").write_text("[Service]\nExecStart=/opt/demo/bin --v2\n")
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    out = capsys.readouterr().out
    assert f"demo/source: updated from {sha1} to {sha2}" in out
    run2 = re.search(r"Run (\S+):", out).group(1)

    assert cli.main(["setup", "rollback", run2, "--yes", *common]) == 1
    out = capsys.readouterr().out
    assert f'this run replaced {sha1}' in out and f"{sha2}  run {run2}  finished" in out
    assert "setup plan" in out and "setup apply --plan-hash" in out
    assert "Nothing was changed." in out
    assert (stage / "opt/demo/.onmysayso-commit").read_text().strip() == sha2
    assert (stage / "opt/demo/code.txt").read_text() == f"code-{sha2}\n"
    assert "--v2" in (stage / "etc/systemd/system/demo.service").read_text()
    assert active["demo.service"] is True


def test_a_settings_only_change_is_undone_and_an_environment_rebuild_is_refused(tmp_path, capsys, monkeypatch):
    from onmysayso_infra.engine import Journal
    sha1 = "1" * 40
    _, common, stage, active = _tree_env(tmp_path, monkeypatch, sha1)
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    capsys.readouterr()

    (tmp_path / "repo/deploy/demo/demo.service.tmpl").write_text("[Service]\nExecStart=/opt/demo/bin --v2\n")
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    run2 = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    assert cli.main(["setup", "rollback", run2, "--yes", *common]) == 0
    assert "--v2" not in (stage / "etc/systemd/system/demo.service").read_text()
    assert (stage / "opt/demo/code.txt").read_text() == f"code-{sha1}\n" and active["demo.service"] is True
    capsys.readouterr()

    j = Journal(tmp_path / "state/onmysayso/journal.jsonl")
    j.add(run="r-venv", step="demo/venv", state="started", kind="run", params={"argv": ["x"], "check": ["c"], "undo": ["rm", "-rf", "--", "/opt/demo/.venv"]}, host="here@127.0.0.1", running=False)
    j.add(run="r-venv", step="demo/venv", state="done", receipt={"preexisting": ["/opt/demo/.venv"]})
    assert cli.main(["setup", "rollback", "r-venv", "--yes", *common]) == 1
    out = capsys.readouterr().out
    assert f"{sha1}  run " in out and "Nothing was changed." in out


def test_fresh_install_with_tree_is_still_undone_step_by_step(tmp_path, capsys, monkeypatch):
    sha1 = "1" * 40
    _, common, stage, active = _tree_env(tmp_path, monkeypatch, sha1)
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    out = capsys.readouterr().out
    assert "updated from" not in out
    run1 = re.search(r"Run (\S+):", out).group(1)
    assert cli.main(["setup", "rollback", run1, "--yes", *common]) == 0
    assert not (stage / "opt/demo").exists()
    assert not (stage / "etc/systemd/system/demo.service").exists()
    assert active["demo.service"] is False


def test_garbage_marker_is_never_printed_or_recorded(tmp_path, capsys, monkeypatch):
    sha2 = "2" * 40
    garbage = "GARBAGE-MARKER-SHOULD-NOT-APPEAR"
    _, common, stage, _ = _tree_env(tmp_path, monkeypatch, sha2)
    (stage / "opt/demo").mkdir(parents=True)
    (stage / "opt/demo/.onmysayso-commit").write_text(garbage + "\n")
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    apply_out = capsys.readouterr().out
    assert garbage not in apply_out
    assert f"demo/source: updated from unknown commit to {sha2}" in apply_out
    run_id = re.search(r"Run (\S+):", apply_out).group(1)

    assert cli.main(["setup", "rollback", run_id, "--yes", *common]) == 1
    rollback_out = capsys.readouterr().out
    assert garbage not in rollback_out
    assert "this run replaced" not in rollback_out and f"{sha2}  run {run_id}  finished" in rollback_out
    assert "Nothing was changed." in rollback_out
    journal_text = (tmp_path / "state/onmysayso/journal.jsonl").read_text()
    assert garbage not in journal_text


def test_without_root_it_says_so_first_and_gives_the_command_to_paste(env, capsys, monkeypatch):
    from onmysayso_infra import setup_cli
    tmp, common, stage = env
    monkeypatch.setattr(setup_cli.os, "geteuid", lambda: 1000)
    ran = []
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout: ran.append(argv) or RunResult(0, ""))
    assert cli.main(["setup", "apply", "--plan-hash", "0" * 64, "--root", str(tmp / "repo")]) == 2
    err = capsys.readouterr().err
    assert "needs root" in err and f"sudo {setup_cli.sys.executable.rsplit('/', 1)[0]}/onmysayso setup apply --site {tmp / 'site.toml'}" in err
    assert ran == [] and not (tmp / "state").exists()   # refused before a command ran or a run was written down


def test_the_plan_ends_with_the_command_that_applies_it(env, capsys):
    tmp, common, stage = env
    assert cli.main(["setup", "plan", *common]) == 0
    out = capsys.readouterr().out
    h = re.search(r"Plan hash: ([0-9a-f]{64})", out).group(1)
    last = out.rstrip().splitlines()[-1].split()
    assert last[0].endswith("/onmysayso") and last[1:3] == ["setup", "apply"] and last[-2:] == ["--plan-hash", h]
    assert "--site" in last and "demo: demo - 3 step(s) to do" in out
    assert cli.main([*last[1:], "--yes"]) == 0          # what it says can be pasted and works
    assert "demo/state ..." in capsys.readouterr().out


def test_a_missing_site_file_names_the_command_that_writes_one(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ONMYSAYSO_SITE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert cli.main(["setup", "plan"]) == 2 and "onmysayso site init" in capsys.readouterr().err
    assert cli.main(["doctor"]) == 2 and "onmysayso site init" in capsys.readouterr().err


def test_a_plan_over_an_installation_that_only_root_can_read_gives_the_command_with_sudo(env, capsys, monkeypatch):
    from onmysayso_infra import setup_cli
    tmp, common, stage = env

    def denied(*a, **k):
        raise PermissionError(13, "Permission denied", "/etc/onmysayso/core.env")
    monkeypatch.setattr(setup_cli.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(setup_cli, "make_plan", denied)
    assert cli.main(["setup", "plan", "--root", str(tmp / "repo")]) == 2
    err = capsys.readouterr().err
    assert "/etc/onmysayso/core.env" in err and "sudo " in err and "setup plan --site" in err


def test_rolling_back_an_unknown_run_names_the_runs_there_are(env, capsys):
    tmp, common, stage = env
    cli.main(["setup", "plan", *common])
    cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common])
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    assert cli.main(["setup", "rollback", "which", "--yes", *common]) == 0
    assert run_id in capsys.readouterr().out
    assert cli.main(["setup", "rollback", run_id, "--yes", *common]) == 0
    capsys.readouterr()
    assert cli.main(["setup", "rollback", "which", "--yes", *common]) == 0
    assert run_id not in capsys.readouterr().out          # nothing of it is left to undo


def test_a_failed_run_says_how_to_go_on_and_how_to_undo_it(tmp_path, capsys, monkeypatch):
    import shlex
    site_path, common, stage, _ = _tree_env(tmp_path, monkeypatch, "1" * 40)
    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout, input=None: RunResult(1, ""))    # systemctl fails
    cli.main(["setup", "plan", *common])
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 1
    out = capsys.readouterr().out
    run_id = re.search(r"Run (\S+): done", out).group(1)
    undo = shlex.split(out.rstrip().splitlines()[-1])
    assert "plan and apply again" in out
    assert undo[1:] == ["setup", "rollback", "--site", str(site_path), "--host", "here",
                        "--root", str(tmp_path / "repo"), "--destdir", str(stage.resolve()), run_id]


def test_a_failed_update_does_not_print_a_refused_undo_and_says_new_files_remain(tmp_path, capsys, monkeypatch):
    sha1, sha2 = "1" * 40, "2" * 40
    site_path, common, stage, active = _tree_env(tmp_path, monkeypatch, sha1)
    assert cli.main(["setup", "plan", *common]) == 0
    assert cli.main(["setup", "apply", "--plan-hash", _hash(capsys), "--yes", *common]) == 0
    capsys.readouterr()

    _set_commit(site_path, sha1, sha2)
    (tmp_path / "repo/deploy/demo/demo.service.tmpl").write_text("[Service]\nExecStart=/opt/demo/bin --v2\n")
    assert cli.main(["setup", "plan", *common]) == 0
    h2 = _hash(capsys)
    state = {"started": False, "checks": 0}

    def flaky(argv, timeout, input=None):
        if argv[:2] == ["systemctl", "is-active"] and state["started"]:
            state["checks"] += 1
            if state["checks"] == 2:
                return RunResult(3, "inactive")
            return RunResult(0, "")
        if argv[:2] == ["systemctl", "is-active"]:
            return RunResult(0 if active.get(argv[3]) else 3, "")
        if argv[:2] == ["systemctl", "is-enabled"]:
            return RunResult(0, "")
        if argv[:2] == ["systemctl", "start"]:
            active[argv[3]] = True
            state["started"] = True
        if argv[:2] == ["systemctl", "stop"]:
            active[argv[3]] = False
        return RunResult(0, "")

    monkeypatch.setattr(cli, "RUNNER", flaky)
    assert cli.main(["setup", "apply", "--plan-hash", h2, "--yes", *common]) == 1
    out = capsys.readouterr().out
    assert "only the unit file was put back" in out
    assert "new program files are still on the host" in out
    assert "setup rollback" not in out
    assert f'this run replaced {sha1}: `commit = "{sha1}"`' in out
    assert "setup plan" in out and "setup apply --plan-hash" in out


def test_successful_apply_tells_the_person_to_run_the_doctor(env, capsys):
    import shlex
    tmp, common, stage = env
    assert cli.main(["setup", "plan", *common]) == 0
    h = _hash(capsys)
    assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common]) == 0
    last = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert "doctor" in last
    cmd = shlex.split(last.split(": ", 1)[1])
    assert cmd[1:4] == ["doctor", "--site", str((tmp / "site.toml").resolve())]
    assert cmd[4:] == ["--root", str((tmp / "repo").resolve())]


def test_printed_undo_includes_host_and_works_with_two_hosts_and_hostile_folder_names(tmp_path, capsys, monkeypatch):
    import shlex
    weird = tmp_path / "my it's dir"
    weird.mkdir()
    site_path, _, stage, _ = _tree_env(weird, monkeypatch, "1" * 40)
    site_path.write_text(site_path.read_text() + '\n[hosts.other]\ntransport = "ssh"\naddress = "192.0.2.55"\n')
    common = ["--root", str(weird / "repo"), "--host", "here", "--destdir", str(stage)]
    assert cli.main(["setup", "plan", *common]) == 0
    plan_out = capsys.readouterr().out
    apply_cmd = shlex.split(plan_out.rstrip().splitlines()[-1])
    assert apply_cmd[1:3] == ["setup", "apply"] and "--site" in apply_cmd and str(site_path.resolve()) in apply_cmd

    monkeypatch.setattr(cli, "RUNNER", lambda argv, timeout, input=None: RunResult(1, ""))
    assert cli.main(["setup", "apply", "--plan-hash", re.search(r"Plan hash: ([0-9a-f]{64})", plan_out).group(1), "--yes", *common]) == 1
    fail_out = capsys.readouterr().out
    undo_cmd = shlex.split(fail_out.rstrip().splitlines()[-1])
    assert undo_cmd[1:3] == ["setup", "rollback"]
    assert "--host" in undo_cmd and undo_cmd[undo_cmd.index("--host") + 1] == "here"
    assert "--root" in undo_cmd and undo_cmd[undo_cmd.index("--root") + 1] == str((weird / "repo").resolve())
    assert "--site" in undo_cmd and undo_cmd[undo_cmd.index("--site") + 1] == str(site_path.resolve())
    assert "--destdir" in undo_cmd and undo_cmd[undo_cmd.index("--destdir") + 1] == str(stage.resolve())
    # Pasting the undo command directly works (carries --host and --destdir; rc 1 only because demo/unit had failed)
    assert cli.main([*undo_cmd[1:], "--yes"]) == 1
    rollback_cap = capsys.readouterr()
    assert "choose a host" not in rollback_cap.err
    assert "Undid 1 step(s): demo/source." in rollback_cap.out


def test_program_uses_sudo_when_sudo_uid_is_set_even_as_root(monkeypatch):
    import argparse
    from onmysayso_infra import setup_cli
    a = argparse.Namespace(needs_root=True)
    monkeypatch.setattr(setup_cli.os, "geteuid", lambda: 0)
    monkeypatch.delenv("SUDO_UID", raising=False)
    assert setup_cli._program(a)[0] != "sudo"
    monkeypatch.setenv("SUDO_UID", "1000")
    assert setup_cli._program(a)[0] == "sudo"
    monkeypatch.setattr(setup_cli.os, "geteuid", lambda: 1000)
    monkeypatch.delenv("SUDO_UID", raising=False)
    assert setup_cli._program(a)[0] == "sudo"
    a.needs_root = False
    assert setup_cli._program(a)[0] != "sudo"


def test_setup_apply_and_rollback_refuse_when_host_lock_is_held(env, capsys):
    from onmysayso_infra.engine import host_lock
    tmp, common, stage = env
    assert cli.main(["setup", "plan", *common]) == 0
    h = _hash(capsys)
    state = tmp / "state" / "onmysayso"
    state.mkdir(parents=True, exist_ok=True)
    with host_lock(state, tmp / "site.toml", "here@127.0.0.1"):
        assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common]) == 2
        assert "another setup is running" in capsys.readouterr().err
    assert list(stage.iterdir()) == []
    # Apply succeeds once unlocked; then rollback refuses while the lock is held
    assert cli.main(["setup", "apply", "--plan-hash", h, "--yes", *common]) == 0
    run_id = re.search(r"Run (\S+):", capsys.readouterr().out).group(1)
    with host_lock(state, tmp / "site.toml", "here@127.0.0.1"):
        assert cli.main(["setup", "rollback", run_id, "--yes", *common]) == 2
        assert "another setup is running" in capsys.readouterr().err
    assert (stage / "var/lib/demo/demo.conf").exists()
