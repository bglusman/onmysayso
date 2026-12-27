"""Each check kind passes and fails against a fake host; the doctor never writes and never prints a secret."""

import pytest

from infra_fakes import FakeProbes, file_stat
from onmysayso_infra.doctor import DoctorConfigError, run_doctor
from onmysayso_infra.manifest import load_manifests
from onmysayso_infra.site import load_site

SENTINEL = "not a port, hunter2 sentinel"


def doctor(write, manifests: dict[str, str], site: str, probes, **kw):
    paths = [write(f"m/{n}/component.toml", t) for n, t in manifests.items()]
    return run_doctor(load_site(write("site.toml", site)), load_manifests(paths), probes, **kw)


def only(report, cid="a"):
    return {c.name: c for c in next(c for c in report.components if c.id == cid).checks}


HEAD = 'schema = 2\nid = "{id}"\nversion = "1"\nsummary = "s"\n'
SITE = """
    schema = 1
    site = "t"
    [hosts.h]
    transport = "local"
    address = "192.0.2.5"
    [hosts.far]
    transport = "ssh"
    address = "192.0.2.6"
    [components.a]
    host = "h"
    secrets_dir = "/srv/a"
    [components.a.config]
    port = 8080
"""


def m(body, id_="a"):
    return HEAD.format(id=id_) + body


def test_tcp_ok_and_every_failure_reason(write):
    body = m('[[health]]\nname = "t"\ntitle = "the port"\nkind = "tcp"\nport = 8080\n')
    ok = doctor(write, {"a": body}, SITE, FakeProbes(tcp={("192.0.2.5", 8080): ""}))
    assert only(ok)["t"].severity == "ok"
    for reason, sev in [("refused", "fail"), ("timeout", "fail"), ("unreachable", "unreachable"), ("error", "fail")]:
        r = doctor(write, {"a": body}, SITE, FakeProbes(tcp={("192.0.2.5", 8080): reason}))
        assert only(r)["t"].severity == sev, reason
        assert "192.0.2.5:8080" in only(r)["t"].message


def test_tcp_host_can_be_another_setting(write):
    body = m('[[config]]\nkey = "peer"\ntype = "ip"\nrequired = true\n'
             '[[health]]\nname = "t"\nkind = "tcp"\nhost = "${peer}"\nport = 1\n')
    site = SITE.replace("port = 8080", 'peer = "192.0.2.77"')
    probes = FakeProbes(tcp={("192.0.2.77", 1): ""})
    assert only(doctor(write, {"a": body}, site, probes))["t"].severity == "ok"
    assert ("tcp", "192.0.2.77", 1) in probes.calls


def test_http_status_expected_wrong_and_down(write):
    body = m('[[health]]\nname = "h"\nkind = "http"\nurl = "http://${host}:8080/x?token=abc"\nexpect_status = 200\n')
    url = "http://192.0.2.5:8080/x?token=abc"
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(http={url: 200})))["h"].severity == "ok"
    bad = only(doctor(write, {"a": body}, SITE, FakeProbes(http={url: 503})))["h"]
    assert (bad.severity, "503" in bad.message, "200" in bad.message) == ("fail", True, True)
    assert "token=abc" not in bad.message                                  # a query string never reaches the output
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(http={url: "timeout"})))["h"].severity == "fail"


def test_file_missing_mode_empty_and_ok(write):
    body = m('[[health]]\nname = "f"\nkind = "file"\npath = "${secrets_dir}/agent.env"\nmode_max = "0600"\n'
             'non_empty = true\nseverity = "warn"\n')
    path = "/srv/a/agent.env"
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(files={path: file_stat()})))["f"].severity == "ok"
    assert only(doctor(write, {"a": body}, SITE, FakeProbes()))["f"].severity == "warn"                     # missing
    wide = only(doctor(write, {"a": body}, SITE, FakeProbes(files={path: file_stat(mode=0o644)})))["f"]
    assert wide.severity == "warn" and "0644" in wide.message
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(files={path: file_stat(size=0)})))["f"].severity == "warn"


def test_optional_file_check_allows_absence_but_still_checks_mode(write):
    body = m('[[health]]\nname = "k"\nkind = "file"\npath = "${secrets_dir}/secrets.env"\nmode_max = "0600"\n'
             'optional = true\nseverity = "fail"\n')
    path = "/srv/a/secrets.env"
    assert only(doctor(write, {"a": body}, SITE, FakeProbes()))["k"].severity == "ok"
    wide = only(doctor(write, {"a": body}, SITE, FakeProbes(files={path: file_stat(mode=0o644)})))["k"]
    assert wide.severity == "fail" and "0644" in wide.message
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(files={path: file_stat(mode=0o600)})))["k"].severity == "ok"


def test_process_present_and_absent(write):
    body = m('[[health]]\nname = "p"\nkind = "process"\nname_contains = "shim"\n')
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(procs=["ha-voice-shim"])))["p"].severity == "ok"
    assert only(doctor(write, {"a": body}, SITE, FakeProbes(procs=["other"])))["p"].severity == "fail"


def test_file_and_process_on_a_ssh_host_are_skipped_not_guessed(write):
    body = m('[[health]]\nname = "p"\nkind = "process"\nname_contains = "x"\n'
             '[[health]]\nname = "f"\nkind = "file"\npath = "/etc/x"\n')
    probes = FakeProbes(procs=["x"], files={"/etc/x": file_stat()})
    r = only(doctor(write, {"a": body}, SITE.replace('host = "h"', 'host = "far"'), probes))
    assert (r["p"].severity, r["f"].severity) == ("skip", "skip") and "SSH" in r["p"].message
    assert probes.calls == []                                              # nothing on the local machine was inspected


def test_check_kinds_not_built_yet_are_skipped_with_a_reason(write):
    body = m('[[health]]\nname = "l"\nkind = "log"\ncontainer = "c"\nexpect = "ok"\n')
    c = only(doctor(write, {"a": body}, SITE, FakeProbes()))["l"]
    assert c.severity == "skip" and "later release" in c.message


def test_config_check_names_missing_and_wrong_keys_without_values(write):
    body = m('[[config]]\nkey = "port"\ntype = "port"\nrequired = true\n'
             '[[config]]\nkey = "mode"\ntype = "enum"\nvalues = ["a", "b"]\nrequired = true\n'
             '[[config]]\nkey = "gone"\ntype = "string"\nrequired = true\n')
    site = SITE.replace("port = 8080", f'port = "{SENTINEL}"\n    mode = "c"')
    c = only(doctor(write, {"a": body}, site, FakeProbes()))["config"]
    assert c.severity == "fail"
    assert all(k in c.message for k in ("port", "mode", "gone")) and SENTINEL not in c.message


def test_config_ok_when_defaults_and_site_cover_the_keys(write):
    body = m('[[config]]\nkey = "port"\ntype = "port"\nrequired = true\n'
             '[[config]]\nkey = "mode"\ntype = "enum"\nvalues = ["a"]\ndefault = "a"\n')
    assert only(doctor(write, {"a": body}, SITE, FakeProbes()))["config"].severity == "ok"


def test_a_check_that_needs_a_failed_check_is_skipped(write):
    body = m('[[config]]\nkey = "gone"\ntype = "string"\nrequired = true\n'
             '[[health]]\nname = "t"\nkind = "tcp"\nport = 1\nrequires = ["config"]\n')
    probes = FakeProbes(tcp={("192.0.2.5", 1): ""})
    t = only(doctor(write, {"a": body}, SITE, probes))["t"]
    assert t.severity == "skip" and "config" in t.message and probes.calls == []


def test_an_unresolved_setting_skips_the_check_that_uses_it(write):
    body = m('[[health]]\nname = "t"\nkind = "tcp"\nport = "${nothing}"\n')
    t = only(doctor(write, {"a": body}, SITE, FakeProbes()))["t"]
    assert t.severity == "skip" and "nothing" in t.message


def test_dependency_failure_skips_the_dependent_and_names_the_root_cause(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n')
    b = m('depends_on = ["a"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "b")
    site = SITE + '    [components.b]\n    host = "h"\n'
    probes = FakeProbes()                                                   # everything refuses
    r = doctor(write, {"a": a, "b": b}, site, probes)
    assert only(r, "a")["t"].severity == "fail"
    skipped = only(r, "b")["t"]
    assert skipped.severity == "skip" and "a" in skipped.message
    assert ("tcp", "192.0.2.5", 2) not in probes.calls
    assert [c.id for c in r.components] == ["a", "b"]                       # dependency order


def test_a_dependency_missing_from_the_site_is_a_warning_and_checks_still_run(write):
    b = m('depends_on = ["ghost"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "b")
    site = SITE.replace("[components.a]", "[components.b]").replace("[components.a.config]", "[components.b.config]")
    r = doctor(write, {"b": b}, site, FakeProbes(tcp={("192.0.2.5", 2): ""}))
    c = only(r, "b")
    assert c["depends_on"].severity == "warn" and c["t"].severity == "ok"


def test_component_filter_and_not_configured_list(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n')
    z = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n', "z")
    r = doctor(write, {"a": a, "z": z}, SITE, FakeProbes(), only=["a"])
    assert [c.id for c in r.components] == ["a"] and r.not_configured == ["z"]
    with pytest.raises(DoctorConfigError, match="nope"):
        doctor(write, {"a": a}, SITE, FakeProbes(), only=["nope"])


def test_a_site_component_without_a_manifest_is_a_config_error(write):
    with pytest.raises(DoctorConfigError, match="a"):
        doctor(write, {}, SITE, FakeProbes())


def test_declared_secret_files_are_checked_for_existence_and_mode_only(write):
    body = m('[[secrets]]\nname = "K"\nfile = "agent.env"\n[[secrets]]\nname = "J"\nfile = "shim.env"\nrequired = false\n')
    probes = FakeProbes(files={"/srv/a/agent.env": file_stat(mode=0o644)})
    r = only(doctor(write, {"a": body}, SITE, probes))
    assert r["secrets:agent.env"].severity == "fail" and "0644" in r["secrets:agent.env"].message   # group/world readable
    assert {c[0] for c in probes.calls} == {"stat"}                         # nothing but stat
    r2 = only(doctor(write, {"a": body}, SITE, FakeProbes()))
    assert r2["secrets:agent.env"].severity == "fail"                       # required and absent


def test_a_file_a_service_loads_must_exist_even_when_its_secret_is_optional(write):
    # compose loads shim.env through env_file without `required: false`: the value is optional, the file is not
    body = m('[[secrets]]\nname = "J"\nfile = "shim.env"\nrequired = false\n')
    assert only(doctor(write, {"a": body}, SITE, FakeProbes()))["secrets:shim.env"].severity == "fail"
    empty = FakeProbes(files={"/srv/a/shim.env": file_stat(size=0)})
    assert only(doctor(write, {"a": body}, SITE, empty))["secrets:shim.env"].severity == "ok"   # empty is fine


def test_a_file_declared_not_required_may_be_absent(write):
    body = m('[[secrets]]\nname = "J"\nfile = "shim.env"\nrequired = false\nfile_required = false\n')
    assert only(doctor(write, {"a": body}, SITE, FakeProbes()))["secrets:shim.env"].severity == "info"


def test_a_required_secret_file_that_is_empty_warns(write):
    body = m('[[secrets]]\nname = "K"\nfile = "agent.env"\n')
    r = only(doctor(write, {"a": body}, SITE, FakeProbes(files={"/srv/a/agent.env": file_stat(size=0)})))
    assert r["secrets:agent.env"].severity == "warn"


def test_secret_files_without_a_secrets_dir_get_one_info_line(write):
    body = m('[[secrets]]\nname = "K"\nfile = "agent.env"\n')
    r = only(doctor(write, {"a": body}, SITE.replace('secrets_dir = "/srv/a"', ""), FakeProbes()))
    assert r["secrets"].severity == "info"


def test_a_probe_that_crashes_is_a_failed_check_not_a_crashed_run(write):
    class Boom(FakeProbes):
        def tcp_connect(self, host, port, timeout):
            raise RuntimeError("kaboom")

    body = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n')
    c = only(doctor(write, {"a": body}, SITE, Boom()))["t"]
    assert c.severity == "fail" and "RuntimeError" in c.message


def test_the_timeout_option_caps_each_check(write):
    seen = []

    class Spy(FakeProbes):
        def tcp_connect(self, host, port, timeout):
            seen.append(timeout)
            return super().tcp_connect(host, port, timeout)

    body = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\ntimeout_s = 10\n')
    doctor(write, {"a": body}, SITE, Spy(), timeout_cap=1.5)
    assert seen == [1.5]


def test_dependency_skip_is_transitive_and_names_the_root_cause(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n', "alpha")
    b = m('depends_on = ["alpha"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "beta")
    c = m('depends_on = ["beta"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 3\n', "gamma")
    site = SITE.replace("[components.a]", "[components.alpha]").replace("[components.a.config]", "[components.alpha.config]")
    site += '    [components.beta]\n    host = "h"\n    [components.gamma]\n    host = "h"\n'
    probes = FakeProbes(tcp={("192.0.2.5", 3): ""})
    r = doctor(write, {"alpha": a, "beta": b, "gamma": c}, site, probes)
    for cid in ("beta", "gamma"):
        assert only(r, cid)["t"].message == "Not checked: alpha has a problem."
    assert ("tcp", "192.0.2.5", 3) not in probes.calls
    assert {c.id: c.state for c in r.components} == {"alpha": "fail", "beta": "skip", "gamma": "skip"}


def test_a_malformed_url_setting_fails_that_components_config_not_the_run(write):
    body = m('[[config]]\nkey = "u"\ntype = "url"\ndefault = "http://[::1"\n')   # reaches the check via a manifest default
    c = only(doctor(write, {"a": body}, SITE, FakeProbes()))["config"]
    assert c.severity == "fail" and "u" in c.message


def test_a_file_check_with_an_empty_secrets_dir_is_skipped_with_a_reason(write):
    body = m('[[health]]\nname = "f"\nkind = "file"\npath = "${secrets_dir}/agent.env"\n')
    probes = FakeProbes()
    f = only(doctor(write, {"a": body}, SITE.replace('secrets_dir = "/srv/a"', ""), probes))["f"]
    assert f.severity == "skip" and "secrets_dir" in f.message
    assert probes.calls == []                                               # '/agent.env' was never probed


def test_a_failed_check_inside_a_blocked_component_is_still_counted_and_named(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n', "alpha")
    b = m('depends_on = ["alpha"]\n[[config]]\nkey = "need"\ntype = "string"\nrequired = true\n'
          '[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "beta")
    site = SITE.replace("[components.a]", "[components.alpha]").replace("[components.a.config]", "[components.alpha.config]")
    site += '    [components.beta]\n    host = "h"\n'
    r = doctor(write, {"alpha": a, "beta": b}, site, FakeProbes())
    assert only(r, "beta")["config"].severity == "fail" and only(r, "beta")["t"].severity == "skip"
    assert r.counts()["fail"] == 2
    assert r.spoken() == "2 problems in alpha and beta. Some checks were skipped."
    from onmysayso_infra.doctor_report import render_human, render_json
    assert {c.id: c.state for c in r.components} == {"alpha": "fail", "beta": "fail"}
    assert "beta  on h" in render_human(r) and "FAIL  Settings are complete and valid" in render_human(r)
    assert '"state": "fail"' in render_json(r)


def test_a_dependent_of_a_blocked_component_with_its_own_failure_names_that_failure(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n', "alpha")
    b = m('depends_on = ["alpha"]\n[[config]]\nkey = "need"\ntype = "string"\nrequired = true\n'
          '[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "beta")
    c = m('depends_on = ["beta"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 3\n', "gamma")
    site = SITE.replace("[components.a]", "[components.alpha]").replace("[components.a.config]", "[components.alpha.config]")
    site += '    [components.beta]\n    host = "h"\n    [components.gamma]\n    host = "h"\n'
    r = doctor(write, {"alpha": a, "beta": b, "gamma": c}, site, FakeProbes())
    assert only(r, "gamma")["t"].message == "Not checked: beta has a problem."      # beta's own failure, not only alpha
    assert only(r, "beta")["t"].message == "Not checked: alpha has a problem."
    assert r.spoken().startswith("2 problems in alpha and beta.")


def test_a_blocked_component_with_only_a_warning_is_a_warning_not_a_skip(write):
    a = m('[[health]]\nname = "t"\nkind = "tcp"\nport = 1\n', "alpha")
    b = m('depends_on = ["alpha", "ghost"]\n[[health]]\nname = "t"\nkind = "tcp"\nport = 2\n', "beta")
    site = SITE.replace("[components.a]", "[components.alpha]").replace("[components.a.config]", "[components.alpha.config]")
    site += '    [components.beta]\n    host = "h"\n'
    r = doctor(write, {"alpha": a, "beta": b}, site, FakeProbes())
    assert {c.id: c.state for c in r.components}["beta"] == "warn" and r.counts()["warn"] == 1
