import json
from pathlib import Path

import pytest

from infra_fakes import FakeProbes, file_stat
from librarian_infra.doctor import run_doctor
from librarian_infra.manifest import load_manifests
from librarian_infra.doctor_report import redact, render_human, render_json
from librarian_infra.site import load_site

DATA = Path(__file__).parent / "data"

MANIFEST_A = """
    schema = 2
    id = "alpha"
    version = "1.0.0"
    summary = "first"
    [[health]]
    name = "server"
    title = "server answers"
    kind = "http"
    url = "http://${host}:7880/"
    hint = "Start the container."
    [[health]]
    name = "env"
    title = "agent.env is private"
    kind = "file"
    path = "${secrets_dir}/agent.env"
    mode_max = "0600"
    severity = "warn"
"""
MANIFEST_B = """
    schema = 2
    id = "beta"
    version = "1.0.0"
    summary = "second"
    depends_on = ["alpha"]
    [[health]]
    name = "port"
    title = "port answers"
    kind = "tcp"
    port = 10300
"""
SITE = """
    schema = 1
    site = "golden"
    [hosts.one]
    transport = "local"
    address = "192.0.2.10"
    [components.alpha]
    host = "one"
    secrets_dir = "/srv/alpha"
    [components.beta]
    host = "one"
"""


def build(write, probes, **kw):
    paths = [write("m/a/component.toml", MANIFEST_A), write("m/b/component.toml", MANIFEST_B)]
    return run_doctor(load_site(write("site.toml", SITE)), load_manifests(paths), probes,
                      clock=lambda: 1_800_000_000.0, run_id="run-1", **kw)


HEALTHY = dict(http={"http://192.0.2.10:7880/": 200}, tcp={("192.0.2.10", 10300): ""},
               files={"/srv/alpha/agent.env": file_stat()})


def test_healthy_golden(write):
    r = build(write, FakeProbes(**HEALTHY))
    assert render_human(r) == (DATA / "healthy.txt").read_text()
    assert json.loads(render_json(r)) == json.loads((DATA / "healthy.json").read_text())
    assert r.exit_code() == 0


def test_broken_golden(write):
    bad = dict(HEALTHY, http={"http://192.0.2.10:7880/": 503}, files={"/srv/alpha/agent.env": file_stat(mode=0o644)})
    r = build(write, FakeProbes(**bad))
    assert render_human(r) == (DATA / "broken.txt").read_text()
    assert json.loads(render_json(r)) == json.loads((DATA / "broken.json").read_text())
    assert r.exit_code() == 1


def test_warnings_fail_only_under_strict(write):
    warn_only = dict(HEALTHY, files={"/srv/alpha/agent.env": file_stat(mode=0o644)})
    r = build(write, FakeProbes(**warn_only))
    assert (r.exit_code(), r.exit_code(strict=True)) == (0, 1)


def test_unreachable_counts_as_failure(write):
    r = build(write, FakeProbes(**dict(HEALTHY, tcp={("192.0.2.10", 10300): "unreachable"})))
    assert r.exit_code() == 1 and r.counts()["unreachable"] == 1


def test_spoken_summary_names_components_never_addresses(write):
    bad = dict(HEALTHY, http={"http://192.0.2.10:7880/": 503})
    s = build(write, FakeProbes(**bad)).spoken()
    assert "alpha" in s and "192.0.2" not in s and "http" not in s
    assert build(write, FakeProbes(**HEALTHY)).spoken() == "Everything is ok."


def test_json_schema_keys_are_stable(write):
    d = json.loads(render_json(build(write, FakeProbes(**HEALTHY))))
    assert list(d) == ["schema", "run_id", "site", "started", "duration_ms", "summary", "components", "not_configured"]
    assert list(d["summary"]) == ["ok", "info", "warn", "fail", "skip", "unreachable", "exit", "spoken"]
    assert list(d["components"][0]) == ["id", "host", "state", "checks"]
    assert list(d["components"][0]["checks"][0]) == ["name", "title", "kind", "severity", "message", "hint", "fix", "ms"]


@pytest.mark.parametrize("text", [
    "GET http://user:hunter2@192.0.2.1/x failed",
    "Authorization: Bearer abcdef0123456789abcdef",
    "OMLX_API_KEY=sk-live-abcdefghij failed",
    "api_secret: topsecretvalue1",
    "token " + "A" * 40,
    "see https://192.0.2.1/x?token=abc123&k=v now",
])
def test_redact_removes_secret_shaped_text(text):
    out = redact(text)
    for leak in ("hunter2", "abcdef0123456789abcdef", "sk-live-abcdefghij", "topsecretvalue1", "A" * 40, "abc123"):
        assert leak not in out


def test_redact_keeps_ordinary_sentences():
    s = "connection to 192.0.2.10:7880 refused"
    assert redact(s) == s


LEAKS = ("sk-live-abcdefghij", "abcdef0123456789abcdef", "T" * 40, "hunter2")
LEAKY_MANIFEST = """
    schema = 2
    id = "leaky"
    version = "1.0.0"
    summary = "s"
    [[health]]
    name = "api"
    title = "Answers with OMLX_API_KEY=sk-live-abcdefghij"
    kind = "http"
    url = "http://user:hunter2@192.0.2.10:7880/x/%s?token=hunter2"
    hint = "Send Authorization: Bearer abcdef0123456789abcdef"
""" % ("T" * 40)
LEAKY_SITE = """
    schema = 1
    site = "leaky"
    [hosts.one]
    transport = "local"
    address = "192.0.2.10"
    [components.leaky]
    host = "one"
"""


def leaky_blob(write):
    paths = [write("m/l/component.toml", LEAKY_MANIFEST)]
    r = run_doctor(load_site(write("site.toml", LEAKY_SITE)), load_manifests(paths),
                   FakeProbes(http={"http://user:hunter2@192.0.2.10:7880/x/" + "T" * 40 + "?token=hunter2": 503}),
                   clock=lambda: 0.0, run_id="r")
    return r, render_human(r) + render_json(r) + r.spoken()


def test_secret_shaped_text_never_reaches_any_output(write):
    r, blob = leaky_blob(write)
    assert r.counts()["fail"] == 1                                  # the failing check really carried the text
    for leak in LEAKS:
        assert leak not in blob, leak


def test_that_test_can_fail_when_redaction_is_the_identity(write, monkeypatch):
    # The leak path is real: with redact() replaced by the identity the same run must expose the text.
    monkeypatch.setattr("librarian_infra.doctor.redact", lambda t: t)
    _, blob = leaky_blob(write)
    assert any(leak in blob for leak in LEAKS)


def test_a_file_probe_never_reads_content(write, tmp_path):
    secret_file = tmp_path / "agent.env"
    secret_file.write_text("LIVEKIT_API_" + "SECRET=" + "SENTINEL-" + "s3cret-" + "0123456789" * 3 + "\n")
    from librarian_infra.probes import LocalProbes
    paths = [write("m/a/component.toml", MANIFEST_A.replace("${secrets_dir}/agent.env", str(secret_file)))]
    site = SITE.replace('secrets_dir = "/srv/alpha"', f'secrets_dir = "{tmp_path}"').replace(
        '[components.beta]\n    host = "one"', "")
    r = run_doctor(load_site(write("site.toml", site)), load_manifests(paths), LocalProbes(), clock=lambda: 0.0, run_id="r")
    blob = render_human(r) + render_json(r)
    assert "SENTINEL" not in blob and "s3cret" not in blob


def test_nothing_checked_is_not_ok(write):
    site = 'schema = 1\nsite = "e"\n[hosts.h]\ntransport = "local"\n'
    r = run_doctor(load_site(write("s.toml", site)), {}, FakeProbes(), clock=lambda: 0.0, run_id="r")
    assert r.exit_code() == 1
    assert "nothing was checked" in render_human(r).lower() and r.spoken() == "Nothing could be checked."


def test_all_skipped_is_not_ok_and_some_skipped_is_said_aloud(write):
    only_skips = dict(HEALTHY, files={})
    manifest = MANIFEST_A.replace('kind = "http"', 'kind = "log"\n    container = "c"\n    expect = "x"').replace(
        'url = "http://${host}:7880/"\n', "").replace('kind = "file"', 'kind = "process"').replace(
        'path = "${secrets_dir}/agent.env"\n    mode_max = "0600"', 'name_contains = "x"')
    paths = [write("m/a/component.toml", manifest)]
    site = SITE.replace('transport = "local"', 'transport = "ssh"').replace(
        '[components.beta]\n    host = "one"', "")
    r = run_doctor(load_site(write("s.toml", site)), load_manifests(paths), FakeProbes(**only_skips),
                   clock=lambda: 0.0, run_id="r")
    assert r.counts()["skip"] == 2 and r.exit_code() == 1
    ok = build(write, FakeProbes(**HEALTHY))
    assert "skipped" not in ok.spoken()
