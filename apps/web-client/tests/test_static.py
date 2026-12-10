"""The static page is served as-is (no JS runs here), with its security headers; nothing else is reachable."""

import asyncio

import pytest
from web_client.server import PAGES, SECURITY_HEADERS, STATIC, create_app
from ws_harness import run


async def request(method: str, path: str) -> tuple[int, dict[bytes, bytes], bytes]:
    out: list[dict] = []

    async def send(ev):
        out.append(ev)

    async def receive():
        return {"type": "http.request"}

    await create_app()({"type": "http", "method": method, "path": path, "headers": []}, receive, send)
    start, body = out
    return start["status"], dict(start["headers"]), body["body"]


def get(path: str, method: str = "GET"):
    return run(request(method, path))


@pytest.mark.parametrize("path,ctype,needle", [
    ("/", "text/html", b'id="ptt"'), ("/index.html", "text/html", b"<!doctype html>"),
    ("/app.js", "javascript", b"turn.start"), ("/worklet.js", "javascript", b"registerProcessor"),
    ("/style.css", "text/css", b"touch-action: none"),
])
def test_page_files_are_served_with_the_right_type(path, ctype, needle):
    status, headers, body = get(path)
    assert status == 200 and ctype in headers[b"content-type"].decode() and needle in body
    assert int(headers[b"content-length"]) == len(body)


def test_security_headers_are_on_every_response():
    for path in ("/", "/app.js", "/nope"):
        _, headers, _ = get(path)
        for name, value in SECURITY_HEADERS:
            assert headers[name] == value
    csp = dict(SECURITY_HEADERS)[b"content-security-policy"].decode()
    assert "default-src 'self'" in csp and "connect-src 'self';" in csp and "ws:" not in csp and "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert b"microphone=(self)" in dict(SECURITY_HEADERS)[b"permissions-policy"]


def test_the_page_markup_has_the_ptt_chat_badge_and_guest_marker():
    html = get("/")[2].decode()
    for needle in ('id="ptt"', 'id="log"', 'id="text-form"', 'id="mode-badge"', 'id="guest-marker"',
                   'type="password"', "viewport-fit=cover"):
        assert needle in html


@pytest.mark.parametrize("path", ["/../server.py", "/app.js/../server.py", "/static/app.js", "/%2e%2e/server.py",
                                  "/server.py", "/app.js/", "/ws", "//etc/passwd"])
def test_only_listed_paths_are_served(path):
    assert get(path)[0] == 404


def test_other_methods_are_refused_and_head_has_no_body():
    status, headers, _ = get("/", "POST")
    assert status == 405 and headers[b"allow"] == b"GET, HEAD"
    status, headers, body = get("/", "HEAD")
    assert status == 200 and body == b"" and int(headers[b"content-length"]) > 0


def test_every_file_in_static_is_listed_and_every_listed_file_exists():
    on_disk = {p.name for p in STATIC.iterdir() if p.is_file()}
    assert on_disk == set(PAGES.values())


def test_lifespan_starts_and_stops():
    async def case():
        q: asyncio.Queue = asyncio.Queue()
        out: list = []
        await q.put({"type": "lifespan.startup"})
        await q.put({"type": "lifespan.shutdown"})

        async def send(ev):
            out.append(ev["type"])
        await create_app()({"type": "lifespan"}, q.get, send)
        return out
    assert run(case()) == ["lifespan.startup.complete", "lifespan.shutdown.complete"]
