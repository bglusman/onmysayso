"""The real probes against loopback servers started by the test: nothing leaves this machine."""

import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from onmysayso_infra.probes import LocalProbes


@pytest.fixture
def http_server():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/ok":
                self.send_response(200)
            elif self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://192.0.2.99/elsewhere")  # must never be followed
            else:
                self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def test_tcp_open_and_refused():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    assert LocalProbes().tcp_connect("127.0.0.1", port, 1).ok
    srv.close()
    out = LocalProbes().tcp_connect("127.0.0.1", port, 1)
    assert (out.ok, out.reason) == (False, "refused")


def test_http_status_and_no_redirect_follow(http_server):
    p = LocalProbes()
    assert p.http_get(f"http://127.0.0.1:{http_server}/ok", 2).status == 200
    assert p.http_get(f"http://127.0.0.1:{http_server}/other", 2).status == 503
    assert p.http_get(f"http://127.0.0.1:{http_server}/redirect", 2).status == 302  # reported, not followed


def test_http_refused_and_hang():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)  # accepts connections, never answers
    port = srv.getsockname()[1]
    try:
        out = LocalProbes().http_get(f"http://127.0.0.1:{port}/", 0.5)
        assert (out.status, out.reason) == (None, "timeout")
    finally:
        srv.close()
    out = LocalProbes().http_get(f"http://127.0.0.1:{port}/", 0.5)
    assert (out.status, out.reason) == (None, "refused")


def test_http_rejects_other_schemes():
    assert LocalProbes().http_get("file:///etc/passwd", 1).reason == "error"


def test_stat_reports_mode_and_size_only(tmp_path):
    f = tmp_path / "agent.env"
    f.write_text("SENTINEL-SECRET-VALUE")
    f.chmod(0o640)
    st = LocalProbes().stat(str(f))
    assert (st.mode & 0o777, st.size, st.is_file) == (0o640, 21, True)
    assert LocalProbes().stat(str(tmp_path / "missing")) is None
    assert not hasattr(LocalProbes, "read")  # there is no way to read a file through a probe


def test_process_names_from_the_listing_command():
    probes = LocalProbes(ps_argv=(sys.executable, "-c", "print('/usr/bin/alpha'); print('beta')"))
    assert probes.process_names() == ["alpha", "beta"]
    assert LocalProbes(ps_argv=("/nonexistent/ps",)).process_names() == []
