"""The command end to end: real manifests and site files on disk, real sockets on loopback."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from onmysayso_infra.cli import main

MANIFEST = """
    schema = 2
    id = "svc"
    version = "1.0.0"
    summary = "s"
    [[config]]
    key = "port"
    type = "port"
    required = true
    [[health]]
    name = "http"
    title = "svc answers"
    kind = "http"
    url = "http://${host}:${port}/"
    hint = "start svc"
"""


@pytest.fixture
def served():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def setup(write, port):
    write("root/apps/svc/component.toml", MANIFEST)
    return write("site.toml", f"""
        schema = 1
        site = "e2e"
        [hosts.me]
        transport = "local"
        [components.svc]
        host = "me"
        [components.svc.config]
        port = {port}
    """)


def run(args, capsys):
    code = main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_healthy_exits_zero_and_prints_human(write, served, capsys, tmp_path):
    site = setup(write, served)
    code, out, _ = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 0 and "svc answers" in out and "Result: OK" in out


def test_down_service_exits_one_with_the_hint(write, capsys, tmp_path):
    site = setup(write, free_port())
    code, out, _ = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 1 and "FAIL" in out and "start svc" in out and "NOT OK" in out


def test_json_output_parses_and_matches_the_exit_code(write, capsys, tmp_path):
    site = setup(write, free_port())
    code, out, _ = run(["doctor", "--json", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    d = json.loads(out)
    assert code == d["summary"]["exit"] == 1 and d["components"][0]["checks"][-1]["severity"] == "fail"


def test_invalid_site_exits_two(write, capsys, tmp_path):
    bad = write("site.toml", "schema = 1\nbogus = 1\n")
    code, out, err = run(["doctor", "--site", str(bad), "--root", str(tmp_path / "root")], capsys)
    assert code == 2 and "bogus" in err and out == ""


def test_missing_site_file_exits_two_and_says_where_it_looked(write, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ONMYSAYSO_SITE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    code, _, err = run(["doctor", "--root", str(tmp_path)], capsys)
    assert code == 2 and "onmysayso.site.toml" in err


def test_invalid_manifest_exits_two(write, capsys, tmp_path):
    site = setup(write, 1)
    write("root/apps/bad/component.toml", "schema = 2\nid = 'bad'\nversion = '1'\nsummary = 's'\nbogus = 1\n")
    code, _, err = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 2 and "bogus" in err


def test_unknown_component_exits_two(write, capsys, tmp_path):
    site = setup(write, 1)
    code, _, err = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root"), "--component", "nope"], capsys)
    assert code == 2 and "nope" in err


def test_unexpected_internal_error_exits_three(write, capsys, tmp_path, monkeypatch):
    site = setup(write, 1)
    monkeypatch.setattr("onmysayso_infra.cli.run_doctor", lambda *a, **k: 1 / 0)
    code, _, err = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 3 and "ZeroDivisionError" in err


@pytest.mark.parametrize("value", ["0", "-1", "-0.5", "abc"])
def test_timeout_must_be_a_positive_number(write, capsys, tmp_path, value):
    site = setup(write, 1)
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--site", str(site), "--root", str(tmp_path / "root"), "--timeout", value])
    assert e.value.code == 2


def test_a_site_with_no_component_exits_non_zero_because_nothing_was_checked(write, capsys, tmp_path):
    site = write("site.toml", 'schema = 1\nsite = "empty"\n[hosts.me]\ntransport = "local"\n')
    write("root/apps/svc/component.toml", MANIFEST)
    code, out, _ = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 1 and "nothing was checked" in out.lower()


def test_a_malformed_url_in_the_site_file_is_a_config_error_not_a_crash(write, capsys, tmp_path):
    write("root/apps/svc/component.toml", MANIFEST)
    site = write("site.toml", 'schema = 1\n[hosts.me]\ntransport = "local"\n[components.svc]\nhost = "me"\n'
                              '[components.svc.config]\nport = 1\nbase_url = "http://[::1"\n')
    code, out, err = run(["doctor", "--site", str(site), "--root", str(tmp_path / "root")], capsys)
    assert code == 2 and "base_url" in err and "internal error" not in err
