"""Rules for the mock server and the page, checked on the source, each with a seeded violation that must fail.

1. The server opens no outbound connection and imports no HTTP client (it only listens).
2. A device token is never logged or printed, and is compared with ``hmac.compare_digest``, never ``==``.
3. The page makes no request to another origin, and keeps the token out of URLs, the console and the DOM.
4. The page writes server text with textContent only (no HTML injection).
5. Binding beyond loopback needs an explicit origin allowlist (``build_config``).
"""

import ast
import re
from pathlib import Path

import pytest
from web_client.__main__ import build_config, is_loopback
from web_client.server import STATIC

SRC = Path(__file__).resolve().parents[1] / "src" / "web_client"
NET_LIBS = {"urllib.request", "http.client", "socket", "requests", "httpx", "httpx2", "aiohttp", "websocket",
            "ssl", "urllib3"}  # `websockets` is uvicorn's own server side; this app never imports it


def py_sources() -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted(SRC.glob("*.py"))}


# ----------------------------------------------------------------------------------------------- 1. egress


def net_imports(src: str) -> list[str]:
    out = []
    for n in ast.walk(ast.parse(src)):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
               [n.module or ""] + [f"{n.module}.{a.name}" for a in n.names] if isinstance(n, ast.ImportFrom) else []
        out += [m for m in mods if m in NET_LIBS or m.split(".")[0] in NET_LIBS - {"urllib.request", "http.client"}]
    return sorted(set(out))


def test_server_code_opens_no_outbound_connection():
    assert {n: v for n, s in py_sources().items() if (v := net_imports(s))} == {}


def test_seeded_outbound_import_is_caught():
    assert net_imports("import httpx\n") == ["httpx"]
    assert net_imports("from urllib.request import urlopen\n") == ["urllib.request"]
    assert net_imports("import socket\ndef f():\n    socket.create_connection(('x', 1))\n") == ["socket"]
    assert net_imports("import asyncio\nfrom collections import abc\n") == []


# -------------------------------------------------------------------------------------------- 2. secrets


def _mentions_token(node: ast.AST) -> bool:
    return any((isinstance(n, ast.Name) and "token" in n.id.lower()) or
               (isinstance(n, ast.Attribute) and "token" in n.attr.lower()) for n in ast.walk(node))


def token_logging(src: str) -> list[int]:
    """Lines where a token (or an object holding one: ``hello``) goes to a logger or print."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            owner = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else ""
            if (owner in ("log", "logging", "logger") or name == "print") and \
                    any(_mentions_token(a) or (isinstance(a, ast.Name) and a.id in ("hello", "raw", "msg", "ev"))
                        for a in [*n.args, *[k.value for k in n.keywords]]):
                bad.append(n.lineno)
    return bad


def token_compares(src: str) -> list[int]:
    return [n.lineno for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Compare)
            and any(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in n.ops)
            and _mentions_token(n)]


def test_tokens_are_never_logged_or_compared_with_equals():
    for name, src in py_sources().items():
        assert token_logging(src) == [], name
        assert token_compares(src) == [], name
    assert "compare_digest" in py_sources()["devices.py"]


def test_seeded_token_logging_and_equality_are_caught():
    assert token_logging("log.info('hello %s', hello.token)\n") == [1]
    assert token_logging("log.debug('got %s', raw)\n") == [1]
    assert token_logging("print(self.pairing_token)\n") == [1]
    assert token_logging("log.info('hello ok device=%s', dev.device_id)\n") == []
    assert token_compares("if hello.token == dev.token:\n    pass\n") == [1]
    assert token_compares("ok = hmac.compare_digest(a, b)\n") == []


# ---------------------------------------------------------------------------------------------- 3 and 4. page

EXTERNAL = re.compile(r"""(?:https?:)?//(?!localhost\b|127\.0\.0\.1\b)[a-z0-9.-]+\.[a-z]{2,}""", re.I)


def page_violations(name: str, src: str) -> list[str]:
    bad = []
    code = re.sub(r"(?<![:'\"`\w])//[^\n]*", "", src) if name.endswith(".js") else src  # line comments may name URLs
    if EXTERNAL.search(code):
        bad.append(f"{name}: request to another origin")
    if name.endswith(".js"):
        if re.search(r"new WebSocket\([^)]*[?&]", code) or re.search(r"[?&]token=|token=\$\{", code):
            bad.append(f"{name}: token or query string in a URL")
        if re.search(r"console\.\w+\([^)]*(token|pairing)", code, re.I):
            bad.append(f"{name}: token to the console")
        if re.search(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write|\beval\(|new Function\(", code):
            bad.append(f"{name}: HTML or code injection sink")
        if re.search(r"textContent\s*=\s*[^;]*\btoken\b", code):
            bad.append(f"{name}: token written to the DOM")
    if name.endswith(".html") and re.search(r"<script(?![^>]*\bsrc=)[^>]*>|\son\w+\s*=", src, re.I):
        bad.append(f"{name}: inline script or handler (the CSP forbids it)")
    return bad


def test_the_page_follows_the_rules():
    files = {p.name: p.read_text() for p in sorted(STATIC.iterdir())}
    assert {n: v for n, s in files.items() if (v := page_violations(n, s))} == {}


@pytest.mark.parametrize("name,src,needle", [
    ("app.js", "fetch('https://cdn.example.com/x.js')", "another origin"),
    ("index.html", '<script src="//cdn.example.com/x.js"></script>', "another origin"),
    ("app.js", "const ws = new WebSocket(`wss://${location.host}/ws?token=${t}`);", "token or query string"),
    ("app.js", "new WebSocket(url + '?a=1')", "token or query string"),
    ("app.js", "console.log('pairing', st.pairing.token)", "console"),
    ("app.js", "el.innerHTML = m.text", "injection sink"),
    ("app.js", "el.insertAdjacentHTML('beforeend', x)", "injection sink"),
    ("app.js", "$('status').textContent = token", "DOM"),
    ("index.html", "<script>alert(1)</script>", "inline script"),
    ("index.html", '<button onclick="go()">', "inline script"),
])
def test_seeded_page_violations_are_caught(name, src, needle):
    assert any(needle in v for v in page_violations(name, src))


def test_comments_and_local_urls_are_not_false_positives():
    assert page_violations("app.js", "// see https://example.com/spec\nconst a = 1;") == []
    assert page_violations("app.js", "new WebSocket(`${scheme}://${location.host}/ws`)") == []
    assert page_violations("index.html", '<script src="/app.js" defer></script>') == []


# ------------------------------------------------------------------------------------------ 5. loopback


def test_loopback_default_and_explicit_origins():
    cfg = build_config("127.0.0.1", 9000, [], 60.0)
    assert cfg.allowed_origins == {"http://localhost:9000", "http://127.0.0.1:9000"}
    assert build_config("0.0.0.0", 9000, ["https://studio.example.net"], 60.0).allowed_origins == \
        {"https://studio.example.net"}
    assert all(is_loopback(h) for h in ("localhost", "127.0.0.1", "::1", "127.0.0.2"))


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.7.5", "::", "studio.local"])
def test_seeded_non_loopback_bind_without_origins_is_refused(host):
    with pytest.raises(SystemExit):
        build_config(host, 9000, [], 60.0)
