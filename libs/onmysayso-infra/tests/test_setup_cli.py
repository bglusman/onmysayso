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
