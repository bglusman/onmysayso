"""The apply engine against an in-memory host: plan hash, idempotence, secrets never leave the target, failure at each
step, resume, and rollback that restores what existed and removes only what the run created."""

import json
import stat as statmod

import pytest

from onmysayso_infra.engine import Journal, Step, StepError, apply, make_plan, rollback
from onmysayso_infra.probes import FileStat
from onmysayso_infra.ssh_transport import RunResult

SENTINEL = "s3cr3t-value-that-must-never-leave-the-target"


class FakeTarget:
    def __init__(self, fail_on=None):
        self.files: dict[str, tuple[bytes, int]] = {}
        self.dirs: dict[str, int] = {}
        self.units: dict[str, str] = {}     # unit name -> "active" | "inactive"
        self.secret_values: dict[str, str] = {}
        self.calls: list[str] = []
        self.reads: list[str] = []
        self.enabled: dict[str, bool] = {}
        self.fail_on = fail_on              # a call name that raises OSError

    def _maybe(self, name):
        self.calls.append(name)
        if self.fail_on == name:
            raise OSError("injected")

    def stat(self, path):
        if path in self.dirs:
            return FileStat(mode=statmod.S_IFDIR | self.dirs[path], size=0, is_file=False)
        if path in self.files:
            data, mode = self.files[path]
            return FileStat(mode=statmod.S_IFREG | mode, size=len(data), is_file=True)
        return None

    def read_file(self, path):
        self.reads.append(path)
        return self.files[path][0] if path in self.files else None

    def make_dir(self, path, mode):
        self._maybe(f"make_dir:{path}")
        self.dirs[path] = mode

    def write_file(self, path, data, mode):
        self._maybe(f"write:{path}")
        self.files[path] = (data, mode)

    def file_sha256(self, path):
        import hashlib
        return hashlib.sha256(self.files[path][0]).hexdigest() if path in self.files else None

    def copy_file(self, src, dst, mode):
        self._maybe(f"copy:{dst}")
        self.files[dst] = (self.files[src][0], mode)

    def remove_file(self, path):
        self._maybe(f"remove:{path}")
        self.files.pop(path, None)

    def set_mode(self, path, mode):
        self._maybe(f"chmod:{path}")
        if path in self.dirs:
            self.dirs[path] = mode
            return
        data, _ = self.files[path]
        self.files[path] = (data, mode)

    def remove_dir_if_empty(self, path):
        self._maybe(f"rmdir:{path}")
        if not any(f.startswith(path + "/") for f in self.files):
            self.dirs.pop(path, None)

    def secret_names(self, path):
        return set(self.secret_values) if path in self.files else set()

    def generate_secret_file(self, path, names, mode):
        self._maybe(f"secret:{path}")
        for n in names:
            self.secret_values[n] = SENTINEL
        self.files[path] = (b"", mode)   # the value lives on the host; this fake keeps it out of read_file

    def extract_tar(self, dest, data):
        self._maybe(f"extract:{dest}")
        self.files[dest + "/EXTRACTED"] = (data, 0o644)

    def remove_tree(self, path):
        self._maybe(f"rmtree:{path}")
        for f in [f for f in self.files if f.startswith(path + "/")]:
            del self.files[f]
        self.dirs.pop(path, None)

    def prune_tree(self, path):
        self._maybe(f"prune:{path}")

    def run(self, argv, timeout=30):
        self.calls.append("run:" + " ".join(argv[:2]))
        if argv[:2] == ["systemctl", "is-active"]:
            return RunResult(0 if self.units.get(argv[3]) == "active" else 3, "")
        if argv[:2] == ["systemctl", "is-enabled"]:
            return RunResult(0 if self.enabled.get(argv[3]) else 1, "")
        if argv[:2] in (["systemctl", "enable"], ["systemctl", "disable"]):
            self.enabled[argv[3]] = argv[1] == "enable"
        if argv[:2] == ["systemctl", "start"]:
            self.units[argv[3]] = "active"
        if argv[:2] == ["systemctl", "stop"]:
            self.units[argv[3]] = "inactive"
        return RunResult(0, "")


def steps():
    return [
        Step("state-dir", "dir", {"path": "/var/lib/onmysayso", "mode": "0700"}),
        Step("config", "file", {"path": "/var/lib/onmysayso/household.json", "mode": "0640", "content": '{"a":1}'},
             after=("state-dir",)),
        Step("secrets", "secret-file", {"path": "/var/lib/onmysayso/agent.env", "mode": "0600",
                                         "names": ["CORE_GATEWAY_TOKEN"]}, after=("state-dir",)),
        Step("unit", "unit", {"name": "onmysayso-core.service", "content": "[Service]\nExecStart=/bin/true\n"},
             after=("config", "secrets")),
    ]


def run_all(t, journal=None, run="r1", resume=False):
    j = journal or Journal()
    plan = make_plan(steps(), t)
    return plan, j, apply(plan, plan.hash, t, j, run, resume=resume)


def test_plan_hash_is_stable_and_changes_with_parameters():
    t = FakeTarget()
    a, b = make_plan(steps(), t), make_plan(steps(), t)
    assert a.hash == b.hash
    changed = steps()
    changed[1] = Step("config", "file", {"path": "/var/lib/onmysayso/household.json", "mode": "0640", "content": '{"a":2}'},
                      after=("state-dir",))
    assert make_plan(changed, t).hash != a.hash


def test_apply_refuses_a_plan_that_is_not_the_reviewed_one():
    t = FakeTarget()
    plan = make_plan(steps(), t)
    with pytest.raises(StepError):
        apply(plan, "0" * 64, t, Journal(), "r1")
    assert t.files == {} and t.dirs == {}


def test_apply_builds_everything_then_a_second_run_changes_nothing():
    t = FakeTarget()
    plan, j, res = run_all(t)
    assert res.done == ["state-dir", "config", "secrets", "unit"] and not res.failed
    assert t.units["onmysayso-core.service"] == "active"
    t.calls.clear()
    plan2 = make_plan(steps(), t)
    assert all(p.satisfied for p in plan2.steps)
    res2 = apply(plan2, plan2.hash, t, Journal(), "r2")
    assert res2.done == [] and sorted(res2.skipped) == sorted(s.id for s in steps())
    assert not [c for c in t.calls if c.startswith(("write", "make_dir", "remove", "secret"))]


def test_a_secret_value_never_reaches_the_journal_or_a_receipt():
    t = FakeTarget()
    _, j, _ = run_all(t)
    assert SENTINEL in t.secret_values.values()
    assert SENTINEL not in json.dumps(j.events)


@pytest.mark.parametrize("fail_at,failed_step", [
    ("make_dir:/var/lib/onmysayso", "state-dir"),
    ("write:/var/lib/onmysayso/household.json", "config"),
    ("secret:/var/lib/onmysayso/agent.env", "secrets"),
    ("write:/etc/systemd/system/onmysayso-core.service", "unit"),
])
def test_failure_stops_the_run_names_the_step_and_resume_finishes(fail_at, failed_step):
    t = FakeTarget(fail_on=fail_at)
    plan, j, res = run_all(t)
    assert res.failed == failed_step
    order = [s.id for s in steps()]
    assert not any(i in res.done for i in order[order.index(failed_step):])
    t.fail_on = None
    plan2 = make_plan(steps(), t)
    res2 = apply(plan2, plan2.hash, t, j, "r1", resume=True)
    assert not res2.failed and t.units["onmysayso-core.service"] == "active"
    assert set(res.done) <= set(res2.skipped)   # what was done before the failure is not redone


def test_rollback_removes_only_what_the_run_created_and_restores_what_existed():
    t = FakeTarget()
    t.dirs["/var/lib/onmysayso"] = 0o700
    t.files["/var/lib/onmysayso/household.json"] = (b'{"old":true}', 0o600)
    t.files["/var/lib/onmysayso/agent.env"] = (b"", 0o600)
    t.secret_values["CORE_GATEWAY_TOKEN"] = "pre-existing"
    plan, j, res = run_all(t)
    assert not res.failed
    undone, attention = rollback(plan, t, j, "r1")
    assert undone == ["unit", "config"] and attention == []   # satisfied steps were skipped, so they are not undone
    assert t.files["/var/lib/onmysayso/household.json"] == (b'{"old":true}', 0o600)   # restored
    assert "/var/lib/onmysayso/agent.env" in t.files                                    # not ours: kept
    assert "/var/lib/onmysayso" in t.dirs                                               # not ours: kept
    assert "/etc/systemd/system/onmysayso-core.service" not in t.files and t.units["onmysayso-core.service"] == "inactive"


def test_rollback_of_a_fresh_install_leaves_no_files_and_names_unfinished_steps():
    t = FakeTarget()
    plan, j, _ = run_all(t)
    rollback(plan, t, j, "r1")
    assert t.files == {} and t.dirs == {}
    t2 = FakeTarget(fail_on="secret:/var/lib/onmysayso/agent.env")
    plan2, j2, res = run_all(t2)
    undone, attention = rollback(plan2, t2, j2, "r1")
    assert attention == ["secrets"] and undone == ["config", "state-dir"]


@pytest.mark.parametrize("bad", [
    [Step("a", "teleport", {})],
    [Step("a", "dir", {"path": "/x", "mode": "0700"}), Step("a", "dir", {"path": "/y", "mode": "0700"})],
    [Step("a", "dir", {"path": "/x", "mode": "0700"}, after=("later",)), Step("later", "dir", {"path": "/y", "mode": "0700"})],
])
def test_bad_step_lists_are_refused(bad):
    with pytest.raises(StepError):
        make_plan(bad, FakeTarget())


def test_a_path_with_dotdot_or_a_space_is_refused():
    for path in ("/var/../etc/x", "/var/lib/a b"):
        with pytest.raises(ValueError):
            make_plan([Step("a", "dir", {"path": path, "mode": "0700"})], FakeTarget())


def test_journal_file_is_private_and_reloads(tmp_path):
    p = tmp_path / "journal.jsonl"
    j = Journal(p)
    j.add(run="r", step="s", state="done", receipt={"created": True})
    assert statmod.S_IMODE(p.stat().st_mode) == 0o600
    assert Journal(p).state("r", "s") == "done" and Journal(p).receipt("r", "s") == {"created": True}


def test_rollback_keeps_a_directory_the_run_only_re_moded():
    t = FakeTarget()
    t.dirs["/var/lib/onmysayso"] = 0o755          # exists with the wrong mode: the step runs but did not create it
    plan, j, res = run_all(t)
    assert "state-dir" in res.done and t.dirs["/var/lib/onmysayso"] == 0o700
    t.files.clear()   # what the run wrote is gone after rollback; the directory itself was never ours
    rollback(plan, t, j, "r1")
    assert "/var/lib/onmysayso" in t.dirs and t.dirs["/var/lib/onmysayso"] == 0o755   # the mode it had before the run

def test_mode_repair_only_removes_bits_and_rolls_back():
    t = FakeTarget()
    t.files["/srv/a.env"] = (b"x", 0o644)
    t.files["/srv/ok.env"] = (b"x", 0o400)
    steps = [Step("a", "mode", {"path": "/srv/a.env", "mode": "0600"}), Step("ok", "mode", {"path": "/srv/ok.env", "mode": "0600"})]
    plan = make_plan(steps, t)
    assert [p.satisfied for p in plan.steps] == [False, True]                 # 0400 is already within 0600: untouched
    j = Journal()
    assert apply(plan, plan.hash, t, j, "r1").done == ["a"]
    assert t.files["/srv/a.env"][1] == 0o600 and t.files["/srv/ok.env"][1] == 0o400   # never widened
    rollback(plan, t, j, "r1")
    assert t.files["/srv/a.env"][1] == 0o644


def test_start_unit_repair_starts_a_stopped_unit_and_rollback_stops_it():
    t = FakeTarget()
    t.units["x.service"] = "inactive"
    plan = make_plan([Step("s", "unit-active", {"name": "x.service"})], t)
    j = Journal()
    assert apply(plan, plan.hash, t, j, "r1").done == ["s"] and t.units["x.service"] == "active"
    rollback(plan, t, j, "r1")
    assert t.units["x.service"] == "inactive"
    assert make_plan([Step("s", "unit-active", {"name": "x.service"})], FakeTarget()).steps[0].satisfied is False


def test_run_step_is_the_reviewed_escape_hatch_check_decides_done_and_undo_runs():
    t = FakeTarget()
    done = {"flag": False}

    def run(argv, timeout=30):
        t.calls.append("run:" + " ".join(argv))
        if argv[0] == "check":
            return RunResult(0 if done["flag"] else 1, "")
        if argv[0] == "make":
            done["flag"] = True
        if argv[0] == "unmake":
            done["flag"] = False
        return RunResult(0, "")
    t.run = run
    s = [Step("x", "run", {"argv": ["make"], "check": ["check"], "undo": ["unmake"]})]
    plan = make_plan(s, t)
    assert plan.steps[0].satisfied is False
    j = Journal()
    assert apply(plan, plan.hash, t, j, "r1").done == ["x"] and done["flag"]
    assert make_plan(s, t).steps[0].satisfied is True                     # idempotent: the check says done
    rollback(plan, t, j, "r1")
    assert done["flag"] is False and "run:unmake" in t.calls
    plan2 = make_plan([Step("n", "run", {"argv": ["make"], "check": ["check"], "undo": "none"})], t)
    j2 = Journal()
    apply(plan2, plan2.hash, t, j2, "r2")
    calls = len(t.calls)
    rollback(plan2, t, j2, "r2")
    assert len(t.calls) == calls                                           # undo = "none" runs nothing


def test_run_step_failure_is_a_failed_step():
    t = FakeTarget()
    t.run = lambda argv, timeout=30: RunResult(1, "")
    plan = make_plan([Step("x", "run", {"argv": ["boom"], "check": ["never"], "undo": "none"})], t)
    assert apply(plan, plan.hash, t, Journal(), "r1").failed == "x"


def test_tree_step_extracts_the_pinned_commit_marks_it_and_rollback_removes_only_what_it_made():
    from onmysayso_infra import engine
    t = FakeTarget()
    engine.set_source_provider(lambda commit: b"tar-bytes-for-" + commit.encode(), date_fn=lambda _c: "2026-12-31")
    try:
        sha = "a" * 40
        s = [Step("src", "tree", {"dest": "/opt/onmysayso", "commit": sha})]
        plan = make_plan(s, t)
        j = Journal()
        assert apply(plan, plan.hash, t, j, "r1").done == ["src"]
        assert t.files["/opt/onmysayso/.onmysayso-commit"][0].decode().strip() == sha
        assert t.files["/opt/onmysayso/.onmysayso-commit-date"][0].decode().strip() == "2026-12-31"
        assert make_plan(s, t).steps[0].satisfied is True
        assert make_plan([Step("src", "tree", {"dest": "/opt/onmysayso", "commit": "b" * 40})], t).steps[0].satisfied is False
        rollback(plan, t, j, "r1")
        assert not any(f.startswith("/opt/onmysayso/") for f in t.files)
        engine.set_source_provider(None)
        plan3 = make_plan(s, t)
        assert apply(plan3, plan3.hash, t, Journal(), "r3").failed == "src"        # no provider: fails closed
    finally:
        engine.set_source_provider(None)


def test_run_step_with_several_argvs_runs_them_in_order_and_stops_at_the_first_failure():
    t = FakeTarget()
    seen = []

    def run(argv, timeout=30):
        seen.append(argv[0])
        return RunResult(1 if argv[0] in ("second", "c") else 0, "")      # the check never passes; "second" fails
    t.run = run
    plan = make_plan([Step("x", "run", {"argv": [["first"], ["second"], ["third"]], "check": ["c"], "undo": "none"})], t)
    seen.clear()
    assert apply(plan, plan.hash, t, Journal(), "r1").failed == "x"
    assert seen == ["c", "first", "second"]          # the plan's check, then the commands until the failure


def test_changing_a_running_units_content_stops_then_starts_it_so_the_new_unit_takes_effect():
    t = FakeTarget()
    t.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t.units["x.service"] = "active"
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t)
    assert plan.steps[0].satisfied is False
    t.calls.clear()
    apply(plan, plan.hash, t, Journal(), "r1")
    runs = [c for c in t.calls if c.startswith("run:systemctl")]
    assert runs.index("run:systemctl stop") < runs.index("run:systemctl start")
    assert t.units["x.service"] == "active"


def test_an_rm_undo_may_only_name_install_paths_one_level_down():
    t = FakeTarget()
    for bad in (["rm", "-rf", "--", "/"], ["rm", "-rf", "--", "/etc"], ["rm", "-rf", "--", "/opt"], ["rm", "-rf", "--", "/home/u/x"],
                ["rm", "-rf", "--", "/var/lib/../etc/x"], ["rm", "-rf", "--", "/opt/."], ["rm", "-rf", "--", "/opt//x"], ["rm", "-f", "--", "/opt/ok", "/usr/bin/x"]):
        with pytest.raises((StepError, ValueError)):
            make_plan([Step("x", "run", {"argv": ["a"], "check": ["c"], "undo": bad})], t)
    make_plan([Step("x", "run", {"argv": ["a"], "check": ["c"], "undo": ["rm", "-rf", "--", "/opt/app/.venv", "/etc/onmysayso/x"]})], t)


def test_a_run_step_does_not_undo_what_it_did_not_create():
    t = FakeTarget()
    t.files["/opt/tools/bin"] = (b"x", 0o755)           # existed before the run
    ran = []
    made = {"yes": False}

    def run(argv, timeout=30):
        ran.append(argv[0])
        if argv[0] == "make":
            made["yes"] = True
        return RunResult(0 if (argv[0] != "c" or made["yes"]) else 1, "")
    t.run = run
    s = [Step("v", "run", {"argv": ["make"], "check": ["c"], "undo": ["rm", "-rf", "--", "/opt/tools"], "creates": ["/opt/tools/bin"]})]
    plan = make_plan(s, t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1")
    ran.clear()
    rollback(plan, t, j, "r1")
    assert "rm" not in ran                                # the declared path pre-existed: nothing is removed
    made["yes"] = False
    t2 = FakeTarget()
    t2.run = run
    plan2 = make_plan(s, t2)
    j2 = Journal()
    apply(plan2, plan2.hash, t2, j2, "r2")
    ran.clear()
    rollback(plan2, t2, j2, "r2")
    assert "rm" in ran                                    # created by this run: removed


def test_rollback_uses_what_was_recorded_when_the_run_applied_not_the_current_plan():
    t = FakeTarget()
    old = [Step("f", "file", {"path": "/srv/old/a.conf", "mode": "0644", "content": "x"})]
    plan = make_plan(old, t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1", host="h1")
    assert "/srv/old/a.conf" in t.files
    changed = make_plan([Step("f", "file", {"path": "/srv/NEW/a.conf", "mode": "0644", "content": "y"})], t)   # the site changed since
    rollback(changed, t, j, "r1", host="h1")
    assert "/srv/old/a.conf" not in t.files and "/srv/NEW/a.conf" not in t.files


def test_rollback_refuses_a_different_host_than_the_run_recorded():
    t = FakeTarget()
    plan = make_plan([Step("f", "file", {"path": "/srv/a.conf", "mode": "0644", "content": "x"})], t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1", host="h1")
    with pytest.raises(StepError):
        rollback(plan, t, j, "r1", host="h2")
    assert "/srv/a.conf" in t.files


def test_a_secret_file_with_a_group_or_world_readable_mode_is_not_satisfied():
    t = FakeTarget()
    t.secret_values["N"] = "v"
    for mode, ok in ((0o600, True), (0o400, True), (0o444, False), (0o440, False), (0o404, False), (0o640, False)):
        t.files["/etc/onmysayso/x.env"] = (b"", mode)
        plan = make_plan([Step("s", "secret-file", {"path": "/etc/onmysayso/x.env", "mode": "0600", "names": ["N"]})], t)
        assert plan.steps[0].satisfied is ok, oct(mode)


def test_the_journal_never_holds_file_content_and_the_old_file_is_restored_from_the_host():
    t = FakeTarget()
    t.files["/etc/onmysayso/app.conf"] = (b"registration_token = SECRET-VALUE\n", 0o600)
    plan = make_plan([Step("f", "file", {"path": "/etc/onmysayso/app.conf", "mode": "0644", "content": "new"})], t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1")
    assert "SECRET-VALUE" not in json.dumps(j.events)
    backups = [k for k in t.files if ".onmysayso-prev" in k]
    assert len(backups) == 1 and t.files[backups[0]][1] == 0o600                  # kept on the host, private
    rollback(plan, t, j, "r1")
    assert t.files["/etc/onmysayso/app.conf"] == (b"registration_token = SECRET-VALUE\n", 0o600)
    assert not [k for k in t.files if ".onmysayso-prev" in k]


def test_a_transport_error_during_apply_is_a_recorded_failed_step_not_an_escaping_exception():
    from onmysayso_infra.ssh_transport import TransportError
    t = FakeTarget()

    def boom(path, mode):
        raise TransportError("unreachable")
    t.make_dir = boom
    plan = make_plan([Step("d", "dir", {"path": "/srv/x", "mode": "0700"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "d" and j.state("r1", "d") == "failed"


def test_a_torn_last_journal_line_does_not_make_the_journal_unreadable(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(json.dumps({"run": "r", "step": "s", "state": "done"}) + "\n" + '{"run": "r", "step": "t", "sta')
    assert Journal(p).state("r", "s") == "done"


def test_a_kept_run_step_is_reported_for_a_person_not_as_undone():
    t = FakeTarget()
    t.files["/opt/tools/bin"] = (b"x", 0o755)
    made = {"y": False}

    def run(argv, timeout=30):
        if argv[0] == "make":
            made["y"] = True
        return RunResult(0 if (argv[0] != "c" or made["y"]) else 1, "")
    t.run = run
    plan = make_plan([Step("v", "run", {"argv": ["make"], "check": ["c"], "undo": ["rm", "-rf", "--", "/opt/tools"], "creates": ["/opt/tools/bin"]})], t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1")
    undone, attention = rollback(plan, t, j, "r1")
    assert undone == [] and attention == ["v"]


def test_two_applies_then_rollbacks_each_restore_the_file_they_replaced():
    t = FakeTarget()
    t.files["/etc/onmysayso/a.conf"] = (b"A", 0o644)
    p1 = make_plan([Step("f", "file", {"path": "/etc/onmysayso/a.conf", "mode": "0644", "content": "B"})], t)
    j = Journal()
    apply(p1, p1.hash, t, j, "run1")
    p2 = make_plan([Step("f", "file", {"path": "/etc/onmysayso/a.conf", "mode": "0644", "content": "C"})], t)
    apply(p2, p2.hash, t, j, "run2")
    assert t.files["/etc/onmysayso/a.conf"][0] == b"C"
    rollback(p2, t, j, "run2")
    assert t.files["/etc/onmysayso/a.conf"][0] == b"B"          # run2 gave back what it replaced, not run1's original
    rollback(p1, t, j, "run1")
    assert t.files["/etc/onmysayso/a.conf"][0] == b"A"


def test_a_unit_that_fails_to_start_is_put_back_and_a_retry_starts_clean():
    t = FakeTarget()
    real = t.run

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "start"]:
            return RunResult(1, "")
        return real(argv, timeout)
    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "u"
    assert "/etc/systemd/system/x.service" not in t.files and not [k for k in t.files if ".onmysayso-prev" in k]
    t.run = real
    plan2 = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t)
    assert apply(plan2, plan2.hash, t, Journal(), "r2").done == ["u"]


def test_file_and_unit_steps_never_read_file_content_into_the_controller():
    t = FakeTarget()
    t.files["/etc/onmysayso/app.conf"] = (b"registration_token = SECRET\n", 0o600)
    t.files["/etc/systemd/system/x.service"] = (b"[Service]\nEnvironment=KEY=SECRET\n", 0o644)
    steps = [Step("f", "file", {"path": "/etc/onmysayso/app.conf", "mode": "0644", "content": "n"}),
             Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})]
    t.units["x.service"] = "active"
    plan = make_plan(steps, t)
    j = Journal()
    apply(plan, plan.hash, t, j, "r1")
    rollback(plan, t, j, "r1")
    assert t.reads == []                                  # checks hash on the host, backups are host-side copies
    assert "SECRET" not in json.dumps(j.events)


def test_a_failed_unit_start_restores_the_previous_unit_enabled_and_running_state_in_the_right_order():
    t = FakeTarget()
    t.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t.units["x.service"] = "active"
    t.enabled["x.service"] = False                      # was running but NOT enabled
    real = t.run
    order: list[str] = []

    def run(argv, timeout=30):
        order.append(" ".join(argv[:2]))
        if argv[:2] == ["systemctl", "start"] and len([o for o in order if o == "systemctl start"]) == 1:
            return RunResult(1, "")                     # the first start (of the new unit) fails
        return real(argv, timeout)
    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t)
    assert apply(plan, plan.hash, t, Journal(), "r1").failed == "u"
    assert t.files["/etc/systemd/system/x.service"][0] == b"old"
    assert t.enabled["x.service"] is False and t.units["x.service"] == "active"      # exactly as before
    undo_part = order[order.index("systemctl start") + 1:]
    assert undo_part.index("systemctl daemon-reload") < undo_part.index("systemctl start")   # reload before the restored unit starts


def test_a_step_that_ran_but_whose_check_still_fails_is_undone_with_its_own_receipt():
    t = FakeTarget()
    t.files["/etc/onmysayso/a.conf"] = (b"ORIGINAL", 0o644)
    plan = make_plan([Step("f", "file", {"path": "/etc/onmysayso/a.conf", "mode": "0644", "content": "NEW"})], t)
    real_sha = t.file_sha256
    t.file_sha256 = lambda path: "never-matches" if path == "/etc/onmysayso/a.conf" and t.files[path][0] == b"NEW" else real_sha(path)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "f"
    assert t.files["/etc/onmysayso/a.conf"][0] == b"ORIGINAL"                       # put back, not left half done
    assert not [k for k in t.files if ".onmysayso-prev" in k]
    failed = [e for e in j.events if e["state"] == "failed"][0]
    assert failed["undone"] is True


def test_the_plan_hash_includes_the_host_so_a_reviewed_plan_cannot_run_elsewhere():
    t = FakeTarget()
    steps = [Step("d", "dir", {"path": "/srv/x", "mode": "0700"})]
    a, b = make_plan(steps, t, "h@192.0.2.1"), make_plan(steps, t, "h@192.0.2.2")
    assert a.hash != b.hash and make_plan(steps, t, "h@192.0.2.1").hash == a.hash


def test_a_link_that_drops_while_checking_a_step_is_a_failed_step_not_an_internal_error():
    """A dropped ssh connection between steps must leave a journaled failure and a result naming the step, so the run id is printed and resume works."""
    t = FakeTarget()
    plan = make_plan(steps(), t)
    j = Journal()
    real = t.stat
    fired = []

    def flaky(path):
        if path == "/var/lib/onmysayso/household.json" and not fired:   # the config step's pre-check, after state-dir finished
            fired.append(path)
            raise OSError("link dropped")
        return real(path)
    t.stat = flaky
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "config"
    assert res.done == ["state-dir"]
    assert j.state("r1", "config") == "failed"
    assert j.state("r1", "secrets") == "" and j.state("r1", "unit") == ""
    t.stat = real
    plan2 = make_plan(steps(), t)
    res2 = apply(plan2, plan2.hash, t, j, "r1", resume=True)
    assert not res2.failed and set(res.done) <= set(res2.skipped)


def test_tree_apply_records_only_a_full_40_hex_previous_commit_and_preexisting_tree_is_never_undone():
    from onmysayso_infra import engine
    old_sha, new_sha = "a" * 40, "b" * 40
    engine.set_source_provider(lambda commit: b"tar-" + commit.encode())
    try:
        t = FakeTarget()
        t.dirs["/opt/app"] = 0o755
        t.files["/opt/app/.onmysayso-commit"] = (f"{old_sha}\n".encode(), 0o644)
        p1 = make_plan([Step("core/source", "tree", {"dest": "/opt/app", "commit": new_sha})], t)
        j = Journal()
        assert apply(p1, p1.hash, t, j, "r1").done == ["core/source"]
        assert j.receipt("r1", "core/source") == {"created": False, "previous_commit": old_sha}

        for garbage in (None, b"", b"main\n", b"abc123\n", ("A" * 40 + "\n").encode(), b"deadbeef;rm\n", b"\xff\xfe\n"):
            t2 = FakeTarget()
            t2.dirs["/opt/app"] = 0o755
            if garbage is not None:
                t2.files["/opt/app/.onmysayso-commit"] = (garbage, 0o644)
            p2 = make_plan([Step("core/source", "tree", {"dest": "/opt/app", "commit": new_sha})], t2)
            j2 = Journal()
            assert apply(p2, p2.hash, t2, j2, "r2").done == ["core/source"]
            assert j2.receipt("r2", "core/source") == {"created": False}
            undone, attention = rollback(p2, t2, j2, "r2")
            assert undone == [] and attention == ["core/source"]
            assert j2.state("r2", "core/source") == "done"
            assert "/opt/app" in t2.dirs
    finally:
        engine.set_source_provider(None)


def test_installed_versions_say_how_each_run_ended_and_a_change_that_failed_still_counts():
    from onmysayso_infra import engine
    j = Journal()

    def tree(run, commit, *, existed, state, undone=False):
        j.add(run=run, step="core/src", state="started", kind="tree", params={"dest": "/opt/x", "commit": commit}, host="h",
              existed=existed)
        j.add(run=run, step="core/src", state=state, receipt={"created": not existed} if state == "done" else {})
        if undone:
            j.add(run=run, step="core/src", state="undone")

    tree("r1", "a" * 40, existed=False, state="done")
    tree("r2", "b" * 40, existed=True, state="failed")
    tree("r3", "c" * 40, existed=True, state="done", undone=True)
    assert engine.installed_versions(j, "core", host="h") == [
        ("c" * 40, "r3", "rolled back"), ("b" * 40, "r2", "did not finish: core/src"), ("a" * 40, "r1", "finished")]
    assert engine.installed_versions(j, "core", host="other") == []
    assert engine.changed_in_place(j, "r2") == {"core": None}   # the tree step failed over an existing tree: not undone for you
    assert engine.changed_in_place(j, "r1") == {} and engine.changed_in_place(j, "r3") == {}


def test_a_rebuild_that_failed_over_an_existing_environment_still_counts_as_a_change():
    from onmysayso_infra import engine
    t = FakeTarget()
    t.dirs["/opt/x/.venv"] = 0o755

    def run(argv, timeout=30):
        return RunResult(1, "")

    t.run = run
    plan = make_plan([Step("core/venv", "run", {"argv": ["build"], "check": ["built"], "creates": ["/opt/x/.venv"],
                                                "undo": ["rm", "-rf", "--", "/opt/x/.venv"]})], t)
    j = Journal()
    assert apply(plan, plan.hash, t, j, "r1").failed == "core/venv"
    assert engine.changed_in_place(j, "r1") == {"core": None}


def test_a_retry_of_a_failed_update_cannot_be_undone_but_a_later_change_of_settings_can():
    from onmysayso_infra import engine
    j = Journal()

    def step(run, sid, kind, state, **started):
        j.add(run=run, step=sid, state="started", kind=kind, params={}, host="h", **started)
        j.add(run=run, step=sid, state=state, receipt={"created": False} if kind == "tree" else {})

    step("update", "core/src", "tree", "done", existed=True)
    step("update", "core/unit", "unit", "failed", existed=True)
    step("retry", "core/unit", "unit", "done", existed=True)
    step("later", "core/unit", "unit", "done", existed=True)
    assert engine.changed_in_place(j, "retry") == {"core": None}
    assert engine.changed_in_place(j, "later") == {}


@pytest.mark.parametrize("stopped_at", ["core/unit", "other/thing"])
def test_a_run_stopped_at_a_check_is_still_an_unfinished_update(stopped_at):
    from onmysayso_infra import engine
    j = Journal()
    j.add(run="update", step="core/src", state="started", kind="tree", params={}, host="h", existed=True)
    j.add(run="update", step="core/src", state="done", receipt={"created": False})
    j.add(run="update", step=stopped_at, state="failed", error="TransportError", undone=False, receipt={})   # never "started"
    j.add(run="retry", step="core/unit", state="started", kind="unit", params={}, host="h", existed=True)
    j.add(run="retry", step="core/unit", state="done", receipt={})
    assert engine.changed_in_place(j, "retry") == {"core": None}


def test_a_failed_command_says_which_one_and_what_it_said_but_the_journal_does_not():
    t = FakeTarget()
    t.run = lambda argv, timeout=30: RunResult(1, "", "Reading lists...\nE: Unable to locate package nope\n")
    plan = make_plan([Step("x", "run", {"argv": ["apt-get", "install", "nope"], "check": ["never"], "undo": "none"})], t)
    j = Journal()
    why = apply(plan, plan.hash, t, j, "r1").why
    assert "apt-get install nope" in why and "Unable to locate package nope" in why
    assert "Unable to locate" not in json.dumps(j.events)


def test_a_failed_script_is_not_repeated_in_full():
    t = FakeTarget()
    t.run = lambda argv, timeout=30: RunResult(3, "")
    plan = make_plan([Step("x", "run", {"argv": ["sh", "-c", "one\ntwo\nthree"], "check": ["never"], "undo": "none"})], t)
    why = apply(plan, plan.hash, t, Journal(), "r1").why
    assert "two" not in why and "exit code 3" in why


def test_a_source_that_cannot_be_read_says_why_and_leaves_no_empty_directory():
    from onmysayso_infra import engine
    t = FakeTarget()

    def refused(commit):
        raise OSError("git archive failed: fatal: detected dubious ownership")
    engine.set_source_provider(refused)
    try:
        plan = make_plan([Step("src", "tree", {"dest": "/opt/x", "commit": "a" * 40})], t)
        res = apply(plan, plan.hash, t, Journal(), "r1")
    finally:
        engine.set_source_provider(None)
    assert res.failed == "src" and "dubious ownership" in res.why and "/opt/x" not in t.dirs


def test_each_step_is_named_before_it_runs():
    t = FakeTarget()
    named = []
    plan = make_plan([Step("a", "dir", {"path": "/srv/a", "mode": "0755"})], t)
    apply(plan, plan.hash, t, Journal(), "r1", starting=lambda s: named.append((s.id, "/srv/a" in t.dirs)))
    assert named == [("a", False)]


def test_a_service_that_dies_right_after_its_start_is_a_failed_step_and_is_taken_away_again():
    t = FakeTarget()
    asked = []
    known = t.run

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "is-active"] and t.units.get("x.service") == "active":
            asked.append(argv)
            if len(asked) == 3:                                            # up twice, then it is being started again
                return RunResult(3, "activating")
        return known(argv)
    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t)
    res = apply(plan, plan.hash, t, Journal(), "r1")
    assert res.failed == "u" and "journalctl -u x.service" in res.why
    assert "only the unit file was put back" in res.why and "still there" in res.why
    assert "Undo the whole run" not in res.why
    assert "/etc/systemd/system/x.service" not in t.files and t.units["x.service"] == "inactive"


def test_unit_apply_waits_full_eight_seconds_and_catches_death_on_last_check(monkeypatch):
    from onmysayso_infra import engine
    sleeps: list[float] = []
    monkeypatch.setattr(engine, "_sleep", lambda s: sleeps.append(s))

    t = FakeTarget()
    asked = []
    known = t.run

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "is-active"] and t.units.get("x.service") == "active":
            asked.append(argv)
            if len(asked) == 8:
                return RunResult(3, "inactive")
        return known(argv)

    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t)
    res = apply(plan, plan.hash, t, Journal(), "r1")
    assert res.failed == "u" and len(asked) == 8 and sleeps == [1] * 8

    sleeps.clear()
    t2 = FakeTarget()
    plan2 = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t2)
    res2 = apply(plan2, plan2.hash, t2, Journal(), "r2")
    assert not res2.failed and sleeps == [1] * 8


def test_unit_apply_treats_exit_255_as_lost_connection_not_dead_service():
    t = FakeTarget()
    known = t.run
    t.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t.units["x.service"] = "inactive"

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "is-active"] and t.units.get("x.service") == "active":
            return RunResult(255, "")
        return known(argv)

    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "u"
    assert "connection to the host was lost" in res.why
    assert "stops soon" not in res.why
    assert t.files["/etc/systemd/system/x.service"][0] == b"new"   # unit_undo was NOT called over a dead link
    assert [e for e in j.events if e["state"] == "failed"][0]["error"] == "TransportError"

    # Also during systemctl start itself
    t2 = FakeTarget()
    known2 = t2.run
    t2.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t2.run = lambda argv, timeout=30: RunResult(255, "") if argv[:2] == ["systemctl", "start"] else known2(argv, timeout)
    plan2 = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t2)
    res2 = apply(plan2, plan2.hash, t2, Journal(), "r2")
    assert res2.failed == "u" and "connection to the host was lost" in res2.why


def test_a_service_that_is_slow_to_stop_is_put_back_and_no_lost_connection():
    t = FakeTarget()
    known = t.run
    t.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t.units["x.service"] = "active"
    stops = []

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "stop"] and not stops:
            stops.append(argv)
            return RunResult(255, "", "", timed_out=True)
        return known(argv)

    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t)
    res = apply(plan, plan.hash, t, Journal(), "r1")
    assert res.failed == "u" and stops and "connection" not in res.why
    assert t.files["/etc/systemd/system/x.service"][0] == b"old" and t.units["x.service"] == "active"


def test_oserror_and_transport_error_report_their_reason_without_leaking_to_journal():
    import errno
    from onmysayso_infra.ssh_transport import TransportError

    t = FakeTarget()

    def full_disk(path, data, mode):
        raise OSError(errno.ENOSPC, "No space left on device", path)

    t.write_file = full_disk
    plan = make_plan([Step("f", "file", {"path": "/var/lib/x", "mode": "0644", "content": "hi"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "f" and "No space left on device" in res.why and "/var/lib/x" in res.why
    assert "No space left" not in json.dumps(j.events)

    t2 = FakeTarget()

    def dropped(path):
        raise TransportError("link dropped")

    plan2 = make_plan([Step("d", "dir", {"path": "/var/lib/x", "mode": "0755"})], t2)
    t2.stat = dropped
    j2 = Journal()
    res2 = apply(plan2, plan2.hash, t2, j2, "r2")
    assert res2.failed == "d" and res2.why == "link dropped"


def test_run_step_timeout_says_it_took_too_long():
    t = FakeTarget()
    t.run = lambda argv, timeout=30: RunResult(255, "", "", timed_out=True)
    plan = make_plan([Step("x", "run", {"argv": ["slow"], "check": ["never"], "undo": "none"})], t)
    res = apply(plan, plan.hash, t, Journal(), "r1")
    assert res.failed == "x" and "it took too long" in res.why and "exit code 255" not in res.why


def test_journal_runs_filters_by_host_and_orders_newest_first():
    j = Journal()
    j.add(run="r-a1", step="s", state="started", host="host-a")
    j.add(run="r-a1", step="s", state="done")
    j.add(run="r-b1", step="s", state="started", host="host-b")
    j.add(run="r-b1", step="s", state="done")
    j.add(run="r-a2", step="s", state="started", host="host-a")
    j.add(run="r-a2", step="s", state="done")
    j.add(run="r-a3", step="s", state="started", host="host-a")
    j.add(run="r-a3", step="s", state="done")
    j.add(run="r-a3", step="s", state="undone")
    assert j.runs("host-a") == ["r-a2", "r-a1"]
    assert j.runs("host-b") == ["r-b1"]
    assert j.runs("host-c") == []


@pytest.mark.parametrize("fail_cmd", ["stop", "disable"])
def test_failed_fresh_unit_rollback_keeps_unit_file_and_receipt(fail_cmd):
    t = FakeTarget()
    known = t.run

    def run(argv, timeout=30):
        if argv[:2] == ["systemctl", "start"]:
            return RunResult(1, "")
        if argv[:2] == ["systemctl", fail_cmd]:
            return RunResult(1, "")
        return known(argv)

    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "[Service]\n"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "u"
    assert "/etc/systemd/system/x.service" in t.files
    assert "NOT put back" in res.why
    assert "journalctl -u x.service" in res.why and f"systemctl {fail_cmd} x.service" in res.why
    failed = [e for e in j.events if e["state"] == "failed"][0]
    assert failed["receipt"] and failed["receipt"]["existed"] is False


@pytest.mark.parametrize("fail_at", ["stop", "daemon-reload", "enable", "start", "is-active-after-start"])
def test_failed_existing_unit_rollback_keeps_backup_and_receipt(fail_at):
    t = FakeTarget()
    t.files["/etc/systemd/system/x.service"] = (b"old", 0o644)
    t.units["x.service"] = "active"
    t.enabled["x.service"] = True
    known = t.run
    starts = 0
    stops = 0
    reloads = 0
    enables = 0
    in_undo = False

    def run(argv, timeout=30):
        nonlocal starts, stops, reloads, enables, in_undo
        if argv[:2] == ["systemctl", "start"]:
            starts += 1
            if starts == 1:
                in_undo = True
                return RunResult(1, "")
            if fail_at == "start":
                return RunResult(1, "")
            t.units[argv[3]] = "active"
            return RunResult(0, "")
        if argv[:2] == ["systemctl", "is-active"] and in_undo:
            if fail_at == "is-active-after-start":
                return RunResult(3, "failed")
            return known(argv)
        if argv[:2] == ["systemctl", "stop"] and in_undo:
            stops += 1
            if fail_at == "stop":
                return RunResult(1, "")
        if argv[:2] == ["systemctl", "daemon-reload"] and in_undo:
            reloads += 1
            if fail_at == "daemon-reload":
                return RunResult(1, "")
        if argv[:2] == ["systemctl", "enable"] and in_undo:
            enables += 1
            if fail_at == "enable":
                return RunResult(1, "")
        return known(argv)

    t.run = run
    plan = make_plan([Step("u", "unit", {"name": "x.service", "content": "new"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "u"
    backups = [k for k in t.files if ".onmysayso-prev" in k]
    assert len(backups) == 1 and t.files[backups[0]][0] == b"old"
    assert "x.service is NOT as it was before" in res.why
    assert "journalctl -u x.service" in res.why
    assert "systemctl start x.service" in res.why
    failed = [e for e in j.events if e["state"] == "failed"][0]
    assert failed["receipt"] and failed["receipt"]["backup"] == backups[0]


def test_run_step_error_redacts_secrets_in_why_and_journal():
    t = FakeTarget()
    t.run = lambda argv, timeout=30: RunResult(1, "", "bad LLM_API_KEY=bbbb2222 and Bearer jwtToken9876543210abcdef\n")
    plan = make_plan([Step("x", "run", {"argv": ["curl", "http://127.0.0.1"], "check": ["never"], "undo": "none"})], t)
    j = Journal()
    res = apply(plan, plan.hash, t, j, "r1")
    assert res.failed == "x"
    assert "bbbb2222" not in res.why and "jwtToken9876543210abcdef" not in res.why
    assert "<redacted>" in res.why
    assert "bbbb2222" not in json.dumps(j.events)


def test_host_lock_blocks_same_site_and_host_only(tmp_path):
    from onmysayso_infra.engine import host_lock

    site_a = tmp_path / "a.toml"
    site_b = tmp_path / "b.toml"
    site_a.write_text("")
    site_b.write_text("")
    state = tmp_path / "state"
    state.mkdir()
    with host_lock(state, site_a, "h1@127.0.0.1"):
        with pytest.raises(StepError, match="another setup is running"):
            with host_lock(state, site_a, "h1@127.0.0.1"):
                pass
        # Different host or different site is allowed
        with host_lock(state, site_a, "h2@127.0.0.1"):
            with host_lock(state, site_b, "h1@127.0.0.1"):
                pass
    # Released after exiting the context
    with host_lock(state, site_a, "h1@127.0.0.1"):
        pass


def _tar(*names: str) -> bytes:
    import io
    import tarfile
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tf:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
    return out.getvalue()


@pytest.mark.parametrize("dest", ["/opt/app", "/opt/target/__pycache__/app"])
@pytest.mark.parametrize("target", ["local", "ssh"])
def test_a_tree_step_takes_out_what_the_new_commit_dropped_and_nothing_else(tmp_path, target, dest):
    """Going back to a commit without a library must not leave its directory behind, build outputs included; a file the
    installer did not put there stays."""
    import subprocess

    from onmysayso_infra import engine, targets
    old, new = "a" * 40, "b" * 40
    sources = {old: _tar("keep.py", "gone.py", "libs/rules/pyproject.toml", "libs/rules/src/rules/__init__.py",
                         "libs/other/notes.py"),
               new: _tar("keep.py")}
    local = targets.LocalTarget(tmp_path)
    app = tmp_path / dest.lstrip("/")   # a `target` above the tree does not make its files build outputs
    engine.set_source_provider(sources.__getitem__)
    try:
        engine.tree_apply(local, {"dest": dest, "commit": old})
        leftovers = ["libs/rules/target/release/x", "libs/rules/src/rules/_native.abi3.so",
                     "libs/rules/src/rules/__pycache__/i.pyc"]
        mine = ["settings.toml", "libs/other/my-data.db", "libs/rules/notes.txt"]
        for name in [*leftovers, *mine]:
            (app / name).parent.mkdir(parents=True, exist_ok=True)
            (app / name).write_text("y")
        if target == "ssh":   # the same two verbs through the scripts an ssh host runs
            def sh(script: str, *args: str, **_: object) -> engine.RunResult:
                done = subprocess.run(["sh", "-c", script, "sh", *(str(tmp_path) + a for a in args)], check=False)
                return engine.RunResult(done.returncode, "")

            remote = targets.SshTarget.__new__(targets.SshTarget)
            remote._sh = sh   # type: ignore[method-assign]
            local.remove_file, local.prune_tree = remote.remove_file, remote.prune_tree   # type: ignore[method-assign]
        engine.tree_apply(local, {"dest": dest, "commit": new})
    finally:
        engine.set_source_provider(None)
    assert (app / "keep.py").exists() and not (app / "gone.py").exists()
    assert sorted(p.name for p in (app / "libs" / "rules").rglob("*")) == ["notes.txt"]
    assert all((app / name).read_text() == "y" for name in mine)
