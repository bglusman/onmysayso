"""LocalTarget on a real temp filesystem, and the engine end to end on it."""

import os
import stat as statmod

import pytest
from infra_fakes import local_ssh_runner

from onmysayso_infra.engine import Journal, Step, apply, make_plan, rollback
from onmysayso_infra.ssh_transport import RunResult
from onmysayso_infra.site import Host
from onmysayso_infra.targets import LocalTarget, SshTarget


def _runner(units):
    def run(argv, timeout):
        if argv[:2] == ["systemctl", "is-active"]:
            return RunResult(0 if units.get(argv[3]) == "active" else 3, "")
        if argv[:2] == ["systemctl", "start"]:
            units[argv[3]] = "active"
        if argv[:2] in (["systemctl", "stop"], ["systemctl", "disable"]):
            units[argv[3]] = "inactive"
        return RunResult(0, "")
    return run


@pytest.fixture
def t(tmp_path):
    (tmp_path / "etc/systemd/system").mkdir(parents=True)
    return LocalTarget(tmp_path, _runner({}), allow_commands=True)


def test_write_is_atomic_private_and_does_not_follow_a_symlink(t, tmp_path):
    (tmp_path / "var/lib").mkdir(parents=True)
    victim = tmp_path / "victim"
    victim.write_text("keep")
    os.symlink(victim, tmp_path / "var/lib/x")
    t.write_file("/var/lib/x", b"new", 0o600)
    assert victim.read_text() == "keep"                           # the link was replaced, not written through
    assert (tmp_path / "var/lib/x").read_bytes() == b"new" and not os.path.islink(tmp_path / "var/lib/x")
    assert statmod.S_IMODE((tmp_path / "var/lib/x").stat().st_mode) == 0o600
    assert [p.name for p in (tmp_path / "var/lib").iterdir()] == ["x"]   # no temp file left behind


def test_read_refuses_a_symlink_and_a_directory(t, tmp_path):
    (tmp_path / "d").mkdir()
    os.symlink(tmp_path / "d", tmp_path / "l")
    with pytest.raises(OSError):
        t.read_file("/l")
    with pytest.raises(OSError):
        t.read_file("/d")
    assert t.read_file("/missing") is None


def test_make_dir_sets_the_mode_even_under_a_loose_umask(t, tmp_path):
    old = os.umask(0)
    try:
        t.make_dir("/srv/onmysayso", 0o700)
    finally:
        os.umask(old)
    assert statmod.S_IMODE((tmp_path / "srv/onmysayso").stat().st_mode) == 0o700


def test_remove_dir_if_empty_keeps_a_directory_with_files(t, tmp_path):
    t.make_dir("/srv/a", 0o700)
    (tmp_path / "srv/a/f").write_text("x")
    t.remove_dir_if_empty("/srv/a")
    assert (tmp_path / "srv/a").exists()
    (tmp_path / "srv/a/f").unlink()
    t.remove_dir_if_empty("/srv/a")
    assert not (tmp_path / "srv/a").exists()


def test_secret_file_is_created_private_keeps_existing_values_and_reports_names_only(t, tmp_path):
    t.make_dir("/srv/s", 0o700)
    t.generate_secret_file("/srv/s/a.env", ["MATRIX_ACCESS_TOKEN"], 0o600)
    first = (tmp_path / "srv/s/a.env").read_text()
    assert statmod.S_IMODE((tmp_path / "srv/s/a.env").stat().st_mode) == 0o600
    t.generate_secret_file("/srv/s/a.env", ["MATRIX_ACCESS_TOKEN", "CORE_GATEWAY_TOKEN"], 0o600)
    second = (tmp_path / "srv/s/a.env").read_text()
    assert second.startswith(first) and second.count("\n") == 2          # the old value is untouched
    assert t.secret_names("/srv/s/a.env") == {"MATRIX_ACCESS_TOKEN", "CORE_GATEWAY_TOKEN"}
    with pytest.raises(ValueError):
        t.generate_secret_file("/srv/s/b.env", ["bad name; rm"], 0o600)


def test_engine_end_to_end_on_a_real_filesystem_then_rollback(t, tmp_path):
    steps = [
        Step("dir", "dir", {"path": "/var/lib/onmysayso", "mode": "0700"}),
        Step("cfg", "file", {"path": "/var/lib/onmysayso/household.json", "mode": "0640", "content": "{}"}, ("dir",)),
        Step("sec", "secret-file", {"path": "/var/lib/onmysayso/agent.env", "mode": "0600", "names": ["CORE_GATEWAY_TOKEN"]},
             ("dir",)),
        Step("unit", "unit", {"name": "onmysayso-core.service", "content": "[Service]\nExecStart=/bin/true\n"},
             ("cfg", "sec")),
    ]
    plan = make_plan(steps, t)
    j = Journal(tmp_path / "journal.jsonl")
    res = apply(plan, plan.hash, t, j, "r1")
    assert not res.failed and res.done == ["dir", "cfg", "sec", "unit"]
    assert all(p.satisfied for p in make_plan(steps, t).steps)
    assert "CORE_GATEWAY_TOKEN=" in (tmp_path / "var/lib/onmysayso/agent.env").read_text()
    assert "CORE_GATEWAY_TOKEN=" not in (tmp_path / "journal.jsonl").read_text()
    rollback(plan, t, j, "r1")
    assert not (tmp_path / "var/lib/onmysayso").exists()
    assert not (tmp_path / "etc/systemd/system/onmysayso-core.service").exists()


# ---- SshTarget: the fixed shell scripts really run (locally, standing in for the remote shell) -------------------



@pytest.fixture
def ssht(tmp_path):
    calls = []
    host = Host("dock", "ssh", "192.0.2.10", "librarian", "")
    return SshTarget(host, tmp_path / "cfg", local_ssh_runner(calls)), tmp_path, calls


def test_ssh_target_scripts_write_read_remove_and_keep_modes(ssht):
    t, root, calls = ssht
    d = str(root / "srv/lib")
    t.make_dir(str(root / "srv"), 0o755)
    t.make_dir(d, 0o700)
    assert statmod.S_IMODE(os.stat(d).st_mode) == 0o700
    t.write_file(f"{d}/a.conf", b"hello\n", 0o640)
    assert t.read_file(f"{d}/a.conf") == b"hello\n" and statmod.S_IMODE(os.stat(f"{d}/a.conf").st_mode) == 0o640
    assert not [p for p in os.listdir(d) if ".tmp." in p]
    assert t.read_file(f"{d}/missing") is None
    t.remove_file(f"{d}/a.conf")
    assert not os.path.exists(f"{d}/a.conf")
    t.remove_dir_if_empty(d)
    assert not os.path.exists(d)
    assert all(c[:3] == ["ssh", "-F", str(root / "cfg")] and c[3] == "--" for c in calls)


def test_ssh_target_refuses_symlinks_and_directories(ssht):
    t, root, _ = ssht
    (root / "real").mkdir()
    os.symlink(root / "real", root / "link")
    with pytest.raises(OSError):
        t.read_file(str(root / "link"))
    with pytest.raises(OSError):
        t.make_dir(str(root / "link"), 0o700)
    with pytest.raises(OSError):
        t.remove_file(str(root / "real"))


def test_ssh_target_secret_values_are_made_on_the_host_and_never_cross_the_wire(ssht):
    t, root, calls = ssht
    d = root / "sec"
    t.make_dir(str(d), 0o700)
    f = str(d / "agent.env")
    t.generate_secret_file(f, ["MATRIX_ACCESS_TOKEN", "CORE_GATEWAY_TOKEN"], 0o600)
    first = open(f).read()
    values = [line.split("=", 1)[1] for line in first.splitlines()]
    assert len(values) == 2 and all(len(v) >= 30 for v in values) and statmod.S_IMODE(os.stat(f).st_mode) == 0o600
    t.generate_secret_file(f, ["MATRIX_ACCESS_TOKEN"], 0o600)                      # again: nothing changes
    assert open(f).read() == first
    assert t.secret_names(f) == {"MATRIX_ACCESS_TOKEN", "CORE_GATEWAY_TOKEN"}
    assert not any(v in " ".join(c) for c in calls for v in values)                # no value in any argv
    with pytest.raises(ValueError):
        t.generate_secret_file(f, ["x; rm -rf /"], 0o600)


def test_ssh_target_reports_a_dead_host_as_an_error(tmp_path):
    host = Host("dock", "ssh", "192.0.2.10", "librarian", "")
    t = SshTarget(host, tmp_path / "cfg", lambda argv, timeout, input=None: RunResult(255, ""))
    with pytest.raises(OSError):
        t.make_dir("/srv/x", 0o700)


def test_engine_runs_over_the_ssh_target_and_rolls_back(ssht):
    t, root, _ = ssht
    base = str(root / "e2e")
    steps = [Step("dir", "dir", {"path": base, "mode": "0700"}),
             Step("cfg", "file", {"path": f"{base}/c.json", "mode": "0640", "content": "{}"}, ("dir",)),
             Step("sec", "secret-file", {"path": f"{base}/a.env", "mode": "0600", "names": ["CORE_GATEWAY_TOKEN"]}, ("dir",))]
    plan = make_plan(steps, t)
    j = Journal()
    assert apply(plan, plan.hash, t, j, "r1").done == ["dir", "cfg", "sec"]
    assert all(p.satisfied for p in make_plan(steps, t).steps)
    rollback(plan, t, j, "r1")
    assert not os.path.exists(base)


def test_local_extract_tar_refuses_escapes_and_remove_tree_only_under_safe_roots(t, tmp_path):
    import io
    import tarfile

    def tar(*members):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    t.make_dir("/opt/app", 0o755)
    t.extract_tar("/opt/app", tar(("a/b.txt", b"hi")))
    assert (tmp_path / "opt/app/a/b.txt").read_bytes() == b"hi"
    with pytest.raises(tarfile.FilterError):
        t.extract_tar("/opt/app", tar(("../evil", b"x")))
    assert not (tmp_path / "opt/evil").exists()
    for bad in ("/etc/x/y", "/opt", "/opt/", "/var/lib"):
        with pytest.raises(ValueError):
            t.remove_tree(bad)
    t.remove_tree("/opt/app")
    assert not (tmp_path / "opt/app").exists()


def test_ssh_extract_and_remove_tree_run_through_the_fixed_scripts(ssht):
    import io
    import tarfile
    t, root, _ = ssht
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("x/y.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"ok"))
    base = root / "opt" / "app"
    (root / "opt").mkdir()
    t.make_dir(str(base), 0o755)
    t.extract_tar(str(base), buf.getvalue())
    assert (base / "x/y.txt").read_bytes() == b"ok"
    bad = io.BytesIO()
    with tarfile.open(fileobj=bad, mode="w") as tf:
        info = tarfile.TarInfo("../evil")
        info.size = 0
        tf.addfile(info, io.BytesIO(b""))
    with pytest.raises(ValueError):
        t.extract_tar(str(base), bad.getvalue())


def test_local_secret_file_tightens_a_loose_existing_file_and_ends_an_unterminated_line(t, tmp_path):
    t.make_dir("/srv/s", 0o700)
    f = tmp_path / "srv/s/a.env"
    f.write_text("OLD=1")                       # loose mode, no trailing newline
    f.chmod(0o644)
    t.generate_secret_file("/srv/s/a.env", ["NEW_TOKEN"], 0o600)
    lines = f.read_text().splitlines()
    assert lines[0] == "OLD=1" and lines[1].startswith("NEW_TOKEN=") and statmod.S_IMODE(f.stat().st_mode) == 0o600


def test_ssh_secret_script_does_the_same_on_a_host(ssht):
    t, root, _ = ssht
    d = root / "sec"
    d.mkdir()
    f = d / "a.env"
    f.write_text("OLD=1")
    f.chmod(0o644)
    t.generate_secret_file(str(f), ["NEW_TOKEN"], 0o600)
    lines = f.read_text().splitlines()
    assert lines[0] == "OLD=1" and lines[1].startswith("NEW_TOKEN=") and statmod.S_IMODE(f.stat().st_mode) == 0o600


def test_a_staging_root_refuses_commands_because_they_would_act_on_the_real_machine(tmp_path):
    calls = []
    staged = LocalTarget(tmp_path, lambda argv, timeout, input=None: calls.append(argv) or RunResult(0, ""))
    with pytest.raises(OSError):
        staged.run(["apt-get", "install", "x"])
    assert calls == []
    live = LocalTarget(None, lambda argv, timeout, input=None: calls.append(argv) or RunResult(0, ""))
    live.run(["true"])
    assert calls == [["true"]]
    LocalTarget(tmp_path, lambda argv, timeout, input=None: RunResult(0, ""), allow_commands=True).run(["true"])   # tests opt in explicitly
