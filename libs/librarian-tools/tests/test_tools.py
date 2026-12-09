"""fetch_url SSRF guard: public addresses only, every redirect hop re-checked, resolved IP pinned."""

import http.server
import socket
import threading

import pytest

from librarian_tools import tools
from librarian_memory.memory import MemoryPolicy, NoMemory

PUBLIC = "93.184.216.34"  # a global address; the test dialer sends it to the local server instead


@pytest.mark.parametrize("addr", [
    "127.0.0.1", "10.0.0.5", "172.16.1.1", "192.168.7.99", "169.254.169.254", "100.100.1.1", "0.0.0.0",
    "::1", "fd12:3456::1", "fe80::1", "::ffff:127.0.0.1", "::ffff:192.168.7.8", "224.0.0.1",
])
def test_non_global_addresses_are_refused(addr):
    with pytest.raises(tools.FetchRefused):
        tools.check_target("example.com", 80, lambda h, p: [addr])


def test_any_internal_address_among_several_refuses():
    with pytest.raises(tools.FetchRefused):
        tools.check_target("example.com", 80, lambda h, p: [PUBLIC, "10.1.2.3"])


@pytest.mark.parametrize("host", ["localhost", "homeassistant.local", "db.internal", "nas", "x.localhost"])
def test_local_names_are_refused_without_lookup(host):
    def resolve(h, p):
        raise AssertionError("looked up")
    with pytest.raises(tools.FetchRefused):
        tools.check_target(host, 80, resolve)


def test_public_address_is_returned_for_pinning():
    assert tools.check_target("example.com", 443, lambda h, p: [PUBLIC]) == PUBLIC


@pytest.fixture
def server():
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {"/to-loopback": "http://127.0.0.1/secret", "/to-name": "http://evil.test/secret",
                      "/to-public": "/page", "/loop": "/loop"}
            if self.path in routes:
                self.send_response(302)
                self.send_header("Location", routes[self.path])
                self.end_headers()
                return
            body = (f"host={self.headers['Host']}" if self.path == "/page" else "SECRET").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_port
    srv.shutdown()
    srv.server_close()


def ctx(port, dialed):
    names = {"pub.test": [PUBLIC], "evil.test": ["127.0.0.1"]}

    def dial(ip, p, timeout):
        dialed.append(ip)
        assert ip == PUBLIC  # only validated addresses are ever dialled
        return socket.create_connection(("127.0.0.1", port), timeout=timeout)
    return tools.ToolContext(None, MemoryPolicy(NoMemory()), "robin", "s1",
                             resolve=lambda h, p: names.get(h, [h]), dial=dial)


def test_direct_loopback_fetch_is_refused(server):
    c = tools.ToolContext(None, MemoryPolicy(NoMemory()), "robin", "s1")
    assert tools.dispatch("fetch_url", {"url": f"http://127.0.0.1:{server}/secret"}, c).startswith("refused")
    assert tools.dispatch("fetch_url", {"url": f"http://localhost:{server}/secret"}, c).startswith("refused")


def test_public_fetch_connects_to_the_pinned_ip_with_the_original_host(server):
    dialed = []
    out = tools.dispatch("fetch_url", {"url": f"http://pub.test:{server}/to-public"}, ctx(server, dialed))
    assert out == f"host=pub.test:{server}" and dialed == [PUBLIC, PUBLIC]


@pytest.mark.parametrize("path", ["/to-loopback", "/to-name"])
def test_redirect_to_an_internal_target_is_refused(server, path):
    dialed = []
    out = tools.dispatch("fetch_url", {"url": f"http://pub.test:{server}{path}"}, ctx(server, dialed))
    assert out.startswith("refused") and "SECRET" not in out and dialed == [PUBLIC]


def test_redirect_loops_stop(server):
    out = tools.dispatch("fetch_url", {"url": f"http://pub.test:{server}/loop"}, ctx(server, []))
    assert out.startswith("refused") and "redirects" in out


def test_credentials_in_url_are_refused():
    c = tools.ToolContext(None, MemoryPolicy(NoMemory()), "robin", "s1", resolve=lambda h, p: [PUBLIC])
    assert tools.dispatch("fetch_url", {"url": "http://u:p@pub.test/"}, c).startswith("refused")
