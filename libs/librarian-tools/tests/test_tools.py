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


def test_area_lights_renders_a_template_and_keeps_only_light_entities():
    from librarian_tools.ha import HaClient, HaError

    class H(HaClient):
        def _req(self, method, path, body=None):
            self.seen = (method, path, body)
            return ["light.kitchen_ceiling", "switch.kitchen_fan", "light.kitchen_ceiling", "lock.front", 7]

    h = H(token="t")
    assert h.area_lights("kitchen") == ["light.kitchen_ceiling"]
    assert h.seen[:2] == ("POST", "/api/template") and "lower == 'kitchen'" in h.seen[2]["template"]
    for bad in ("kitchen' %}{{ states }}{% set x='", "", "Kitchen", "a" * 41):
        try:
            h.area_lights(bad)
        except HaError:
            continue
        raise AssertionError(f"{bad!r} must be refused")


def test_weather_say_formats_an_ha_weather_state():
    from librarian_tools.logic import weather_say
    s = {"state": "partlycloudy", "attributes": {"temperature": 18, "temperature_unit": "°C"}}
    assert weather_say(s) == "It's partly cloudy and 18 degrees Celsius outside."


def test_via_curl_keeps_the_token_and_body_out_of_argv(monkeypatch):
    import subprocess
    from librarian_tools.ha import HaClient, HaError
    seen = {}

    def run(argv, input=None, **kw):
        seen.update(argv=argv, cfg=input)
        return subprocess.CompletedProcess(argv, 0, stdout='{"state": "on"}\n200', stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    h = HaClient(token="sekrit-token", url="http://ha.invalid:8123", via_curl=True)
    assert h._req("POST", "/api/services/light/turn_on", {"entity_id": 'a"b'}) == {"state": "on"}
    assert "sekrit-token" not in " ".join(seen["argv"]) and "ha.invalid" not in " ".join(seen["argv"])
    assert "Bearer sekrit-token" in seen["cfg"] and 'request = "POST"' in seen["cfg"] and r'a\\\"b' in seen["cfg"]
    monkeypatch.setattr(subprocess, "run", lambda a, **k: subprocess.CompletedProcess(a, 0, stdout="\n404", stderr=""))
    try:
        h._req("GET", "/api/states/x")
    except HaError as e:
        assert "sekrit" not in str(e)
    else:
        raise AssertionError("an HTTP error must raise HaError")


def test_via_curl_escapes_newlines_and_reports_timeouts(monkeypatch):
    import subprocess
    from librarian_tools.ha import HaClient, HaError
    seen = {}

    def run(argv, input=None, **kw):
        seen["cfg"] = input
        return subprocess.CompletedProcess(argv, 0, stdout="\n204", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    h = HaClient(token="t", url="http://ha.invalid", via_curl=True)
    assert h._req("POST", "/api/x", {"a": "line1\nline2"}) is None  # empty body
    assert "\n" not in seen["cfg"].split("data = ", 1)[1].split("\n", 1)[0] and r"\\n" in seen["cfg"]

    def boom(*a, **k):
        raise subprocess.TimeoutExpired("curl", 1)
    monkeypatch.setattr(subprocess, "run", boom)
    try:
        h._req("GET", "/api/states/x")
    except HaError as e:
        assert "TimeoutExpired" in str(e)
    else:
        raise AssertionError("a curl timeout must raise HaError")


def test_the_clients_that_carry_a_credential_share_one_opener_that_follows_no_redirect():
    from librarian_tools import audiobookshelf, ha, spotify

    assert audiobookshelf.AbsClient.opener is ha.no_redirect_open and spotify.SpotifyClient.opener is ha.no_redirect_open


@pytest.mark.parametrize("code", [100, 302, 307, 400, 500])
def test_only_a_2xx_answer_through_curl_is_a_success(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    from librarian_tools import audiobookshelf, ha

    for module, client in ((ha, ha.HaClient(token="t", url="http://ha.invalid", via_curl=True)),
                           (audiobookshelf, audiobookshelf.AbsClient("http://abs.invalid", "t", via_curl=True))):
        call = client._req if isinstance(client, ha.HaClient) else client._call
        monkeypatch.setattr(module, "curl", lambda *a: (204, "{}"))
        call("GET", "/x")
        monkeypatch.setattr(module, "curl", lambda *a: (code, "{}"))
        with pytest.raises((ha.HaError, audiobookshelf.AbsError)):
            call("GET", "/x")
