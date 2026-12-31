"""Tests for onmysayso_books.place: KOReader sync, partial MD5, XPointer mapping, and write-back decision."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from books_fakes import TINY_PNG, FakeSynthesizer, make_epub3

from onmysayso_books.epub import _ChapterParser, read_epub
from onmysayso_books.place import (
    KOREADER_ACCEPT,
    MAX_RESPONSE_BYTES,
    HttpResponse,
    KoreaderSync,
    PlaceAuthError,
    PlaceConfigError,
    PlaceError,
    PlaceNotFoundError,
    PlaceResponseError,
    PlaceUnreachableError,
    ReadingPlace,
    SyncAction,
    TextPlace,
    _format_xpointer,
    _index_chapter_html,
    _locate_dom_element,
    _parse_xpointer,
    choose_start_sentence,
    decide,
    partial_md5,
    place_from_dict,
    place_to_dict,
    position_to_xpointer,
    start_sentence_for_place,
    validate_server_url,
    xpointer_to_position,
)
from onmysayso_books.speak import SpeakOptions, synthesize_book_async
from onmysayso_books.where import at_place, load_map

SECRET_PW = "not a real one"
SECRET_MD5 = hashlib.md5(SECRET_PW.encode("utf-8"), usedforsecurity=False).hexdigest()


# ------------------------------------------------------------------ partial MD5


def test_partial_md5_matches_koreader_block_schedule(tmp_path: Path) -> None:
    # Empty file -> MD5 of b""
    empty = tmp_path / "empty.epub"
    empty.write_bytes(b"")
    assert partial_md5(empty) == hashlib.md5(b"", usedforsecurity=False).hexdigest()

    # Exact 1024 bytes -> only block at offset 0 (offset 1024 == size stops)
    exact_1k = tmp_path / "exact1k.epub"
    data_1k = bytes(range(256)) * 4
    exact_1k.write_bytes(data_1k)
    assert partial_md5(exact_1k) == hashlib.md5(data_1k, usedforsecurity=False).hexdigest()

    # 2000 bytes -> [0:1024] + [1024:2000]
    small = tmp_path / "small.epub"
    data_2k = bytes((i * 13) % 256 for i in range(2000))
    small.write_bytes(data_2k)
    assert partial_md5(small) == hashlib.md5(data_2k[:1024] + data_2k[1024:2000], usedforsecurity=False).hexdigest()

    # 20_000 bytes -> offsets 0, 1024, 4096, 16384; bytes between sampled blocks do NOT change the hash.
    large = tmp_path / "large.epub"
    buf = bytearray((i * 31 + 7) % 256 for i in range(20_000))
    large.write_bytes(buf)
    expected = hashlib.md5(
        buf[0:1024] + buf[1024:2048] + buf[4096:5120] + buf[16384:17408],
        usedforsecurity=False,
    ).hexdigest()
    assert partial_md5(large) == expected

    # Mutating an unsampled region (e.g. offset 2500) keeps partial_md5 identical.
    buf[2500] ^= 0xFF
    large.write_bytes(buf)
    assert partial_md5(large) == expected

    # Mutating a sampled block (offset 4096) changes partial_md5.
    buf[4096] ^= 0xFF
    large.write_bytes(buf)
    assert partial_md5(large) != expected


# ------------------------------------------------------------------ URL scheme & private address filter


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8080/api/koreader",
        "http://localhost/api/koreader/",
        "http://sync.localhost:8080",
        "http://127.0.0.1:8080/api/koreader",
        "http://[::1]:8080/api/koreader",
        "http://10.0.0.5:8080/api/koreader",
        "http://172.16.0.5:8080/api/koreader",
        "http://192.168.2.5:8080/api/koreader",
        "http://[fd00::1]:8080/api/koreader",
        "http://[fe80::1]:8080/api/koreader",
        "http://100.64.0.5:8080/api/koreader",
        "https://books.example.com/api/koreader",
        "https://8.8.8.8/api/koreader",
    ],
)
def test_validate_server_url_accepts_private_http_and_any_https(url: str) -> None:
    assert validate_server_url(url) == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        "http://books.example.com/api/koreader",
        "http://8.8.8.8/api/koreader",
        "http://1.1.1.1:8080/api/koreader",
        "http://[::ffff:8.8.8.8]:8080/api/koreader",
        "http://0.0.0.0:8080/api/koreader",
        "http://[::]:8080/api/koreader",
        "http://224.0.0.1:8080/api/koreader",
        "http://127.0.0.1.example.com/api/koreader",
        "http://localhost.example.com/api/koreader",
        "http://2130706433/api/koreader",
        "http://0x7f000001/api/koreader",
        "http://reader:secret@localhost:8080/api/koreader",
        "https://reader:secret@books.example.com/api/koreader",
        "ftp://localhost/api/koreader",
        "http://localhost:8080/api/koreader?x=1",
        "http://localhost:8080/api/koreader#frag",
        "http://localhost:99999/api/koreader",
        "not-a-url",
        "",
    ],
)
def test_validate_server_url_rejects_public_http_and_unsafe_urls(url: str) -> None:
    with pytest.raises(PlaceConfigError):
        validate_server_url(url)


# ------------------------------------------------------------------ Client over injected transport


class _FakeTransport:
    """In-memory KOReader / Booklore protocol simulator (no sockets)."""

    def __init__(self, *, user: str = "reader", password: str = SECRET_PW, booklore_404: bool = False) -> None:
        self.user = user
        self.auth_key = hashlib.md5(password.encode("utf-8"), usedforsecurity=False).hexdigest()
        self.booklore_404 = booklore_404
        self.store: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str, dict[str, str], bytes | None, float]] = []
        self.put_status = 200

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        self.requests.append((method, url, dict(headers), body, timeout))
        if headers.get("accept") != KOREADER_ACCEPT:
            return HttpResponse(406, b'{"message":"bad accept"}')
        if headers.get("x-auth-user") != self.user or headers.get("x-auth-key") != self.auth_key:
            return HttpResponse(401, b'{"message":"Unauthorized"}')

        if method == "GET" and url.endswith("/users/auth"):
            return HttpResponse(200, b'{"authorized":"OK"}')
        if method == "GET" and "/syncs/progress/" in url:
            doc = url.rsplit("/syncs/progress/", 1)[1]
            row = self.store.get(doc)
            if row is None:
                return HttpResponse(404, b'{"message":"not found"}') if self.booklore_404 else HttpResponse(200, b"{}")
            return HttpResponse(200, json.dumps(row).encode("utf-8"))
        if method == "PUT" and url.endswith("/syncs/progress"):
            assert body is not None
            data = json.loads(body.decode("utf-8"))
            data["timestamp"] = 1700000000
            self.store[data["document"]] = data
            return HttpResponse(self.put_status, json.dumps({"document": data["document"], "timestamp": 1700000000}).encode())
        return HttpResponse(404, b'{"message":"unknown route"}')


def test_koreader_sync_protocol_headers_check_get_put_and_secret_redaction(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "harbor.epub")
    transport = _FakeTransport(booklore_404=True)
    client = KoreaderSync(
        "http://127.0.0.1:8080/api/koreader/",
        "reader",
        SECRET_PW,
        device="harbor-box",
        device_id="box-01",
        timeout=4.5,
        transport=transport,
    )
    assert isinstance(client, ReadingPlace)

    # Secrets must never appear in repr.
    rep = repr(client)
    assert SECRET_PW not in rep and SECRET_MD5 not in rep and "127.0.0.1" in rep

    # check() succeeds and sends exact KOReader headers.
    client.check()
    method, url, headers, body, timeout = transport.requests[-1]
    assert (method, url, body, timeout) == ("GET", "http://127.0.0.1:8080/api/koreader/users/auth", None, 4.5)
    assert headers == {"accept": KOREADER_ACCEPT, "x-auth-user": "reader", "x-auth-key": SECRET_MD5}

    # Unknown book: Booklore 404 -> PlaceNotFoundError mentioning files differ.
    with pytest.raises(PlaceNotFoundError, match="same EPUB file") as exc_404:
        client.get(epub)
    assert SECRET_PW not in str(exc_404.value) and SECRET_MD5 not in str(exc_404.value)

    # Unknown book: official KOReader server `{}` -> PlaceNotFoundError too.
    transport.booklore_404 = False
    with pytest.raises(PlaceNotFoundError, match="same EPUB file"):
        client.get(epub)

    # put() writes XPointer + percentage; accepts both 200 and 202.
    target = TextPlace(chapter_index=2, paragraph=1, char=4)
    transport.put_status = 202
    written = client.put(epub, target)
    assert written.document == partial_md5(epub)
    assert written.progress.startswith("/body/DocFragment[2]/body/p/text().")
    assert 0.0 <= written.percentage <= 1.0
    m_put, u_put, h_put, b_put, _ = transport.requests[-1]
    assert m_put == "PUT" and u_put == "http://127.0.0.1:8080/api/koreader/syncs/progress"
    assert h_put["content-type"] == "application/json"
    assert b_put is not None
    sent = json.loads(b_put.decode("utf-8"))
    assert sent["device"] == "harbor-box" and sent["device_id"] == "box-01"

    # get() reads it back with exact round-trip coordinates and server metadata.
    got = client.get(epub)
    assert got.exact is True
    assert got.key == target.key
    assert got.device == "harbor-box" and got.device_id == "box-01" and got.timestamp == 1700000000.0


def test_koreader_sync_typed_errors_and_never_leaks_secret(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "harbor.epub")

    # Wrong login (401)
    bad_auth = KoreaderSync("http://127.0.0.1:8080/api/koreader", "reader", SECRET_PW, transport=_FakeTransport(password="other"))
    for call in (lambda: bad_auth.check(), lambda: bad_auth.get(epub), lambda: bad_auth.put(epub, TextPlace(1, 0, 0))):
        with pytest.raises(PlaceAuthError, match="wrong login") as exc_info:
            call()
        assert SECRET_PW not in str(exc_info.value) and SECRET_MD5 not in str(exc_info.value)

    # Server unreachable / timeout
    def _boom(*_a: object) -> HttpResponse:
        raise PlaceUnreachableError("sync server timed out after 1s: check that the server is running")

    unreachable = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, timeout=1.0, transport=_boom)
    with pytest.raises(PlaceUnreachableError, match="timed out") as exc_unreach:
        unreachable.check()
    assert SECRET_PW not in str(exc_unreach.value) and SECRET_MD5 not in str(exc_unreach.value)

    # Bad answers: non-JSON, non-object JSON, out-of-range percentage, missing percentage, bool percentage, 302 redirect, 500
    for resp in (
        HttpResponse(200, b"<html>not json</html>"),
        HttpResponse(200, b"[1, 2, 3]"),
        HttpResponse(200, b'{"progress": "/body/DocFragment[1]/body/p/text().0"}'),
        HttpResponse(200, b'{"percentage": 1.5, "progress": "/body/DocFragment[1]/body/p/text().0"}'),
        HttpResponse(200, b'{"percentage": true, "progress": "/body/DocFragment[1]/body/p/text().0"}'),
        HttpResponse(200, b'{"percentage": 0.5, "progress": 123}'),
        HttpResponse(200, b'{"percentage": 0.5, "timestamp": "bad"}'),
        HttpResponse(302, b""),
        HttpResponse(500, b"server error"),
    ):
        c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a, r=resp: r)
        with pytest.raises(PlaceResponseError) as exc_bad:
            c.get(epub)
        assert SECRET_PW not in str(exc_bad.value) and SECRET_MD5 not in str(exc_bad.value)


def test_default_transport_response_size_limit_at_and_past_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    from onmysayso_books.place import _default_transport

    bodies: list[bytes] = []

    class _StubResp:
        status = 200

        def read(self, n: int) -> bytes:
            return bodies[-1][:n]

    class _StubConn:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def request(self, *_a: object, **_kw: object) -> None:
            pass

        def getresponse(self) -> _StubResp:
            return _StubResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPConnection", _StubConn)

    # Just at MAX_RESPONSE_BYTES -> succeeds
    bodies.append(b"x" * MAX_RESPONSE_BYTES)
    resp = _default_transport("GET", "http://127.0.0.1:8080/users/auth", {}, None, 2.0)
    assert resp.status == 200 and len(resp.body) == MAX_RESPONSE_BYTES

    # 1 byte past MAX_RESPONSE_BYTES -> rejected
    bodies.append(b"x" * (MAX_RESPONSE_BYTES + 1))
    with pytest.raises(PlaceResponseError, match="too large"):
        _default_transport("GET", "http://127.0.0.1:8080/users/auth", {}, None, 2.0)

    # https:// uses HTTPSConnection with a real TLS context
    seen_https: list[tuple[str, object]] = []

    class _StubHttpsConn(_StubConn):
        def __init__(self, host: str, port: int | None = None, *, timeout: float = 0, context: object = None) -> None:
            seen_https.append((host, context))

    monkeypatch.setattr("http.client.HTTPSConnection", _StubHttpsConn)
    bodies.append(b'{"authorized":"OK"}')
    resp_tls = _default_transport("GET", "https://books.example.com/api/koreader/users/auth", {}, None, 2.0)
    assert resp_tls.status == 200
    assert len(seen_https) == 1 and seen_https[0][0] == "books.example.com" and seen_https[0][1] is not None


def test_koreader_sync_rejects_bad_config() -> None:
    with pytest.raises(PlaceConfigError):
        KoreaderSync("http://127.0.0.1:8080", "", SECRET_PW)
    with pytest.raises(PlaceConfigError):
        KoreaderSync("http://127.0.0.1:8080", "bad\r\nuser", SECRET_PW)
    with pytest.raises(PlaceConfigError):
        KoreaderSync("http://127.0.0.1:8080", "reader", "")
    with pytest.raises(PlaceConfigError):
        KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, timeout=0)
    with pytest.raises(PlaceConfigError):
        KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, timeout=float("nan"))


def test_position_to_xpointer_error_cases_and_include_skipped(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)
    with pytest.raises(PlaceError, match="chapter"):
        position_to_xpointer(epub, TextPlace(99, 0, 0))
    with pytest.raises(PlaceError, match="paragraph"):
        position_to_xpointer(epub, TextPlace(3, 99, 0))
    with pytest.raises(PlaceError, match="char"):
        position_to_xpointer(epub, TextPlace(3, 0, 999))

    # With include_skipped=True, cover (chapter 1) maps directly to itself instead of skipping ahead.
    cover_pos = xpointer_to_position(epub, "/body/DocFragment[1]/body/section/p/text().0", 0.0, include_skipped=True)
    assert cover_pos.exact is True and cover_pos.chapter_index == 1 and cover_pos.paragraph == 0 and cover_pos.char == 0


# ------------------------------------------------------------------ Fake localhost HTTP server


def _start_fake_server(
    *, user: str = "reader", password: str = SECRET_PW, booklore_404: bool = True
) -> tuple[ThreadingHTTPServer, int, dict[str, dict[str, Any]]]:
    auth_key = hashlib.md5(password.encode("utf-8"), usedforsecurity=False).hexdigest()
    store: dict[str, dict[str, Any]] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _authed(self) -> bool:
            return (
                self.headers.get("accept") == KOREADER_ACCEPT
                and self.headers.get("x-auth-user") == user
                and self.headers.get("x-auth-key") == auth_key
            )

        def _reply(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._authed():
                self._reply(401, b'{"message":"Unauthorized"}')
                return
            if self.path == "/api/koreader/users/auth":
                self._reply(200, b'{"authorized":"OK"}')
                return
            if self.path.startswith("/api/koreader/syncs/progress/"):
                doc = self.path.rsplit("/", 1)[-1]
                if doc == "oversized":
                    self._reply(200, b" " * (MAX_RESPONSE_BYTES + 1))
                    return
                if doc == "atlimit":
                    prefix = b'{"percentage":0.5,"progress":"","device":"'
                    suffix = b'"}'
                    pad = b"a" * (MAX_RESPONSE_BYTES - len(prefix) - len(suffix))
                    self._reply(200, prefix + pad + suffix)
                    return
                row = store.get(doc)
                if row is None:
                    self._reply(404, b'{"message":"not found"}') if booklore_404 else self._reply(200, b"{}")
                else:
                    self._reply(200, json.dumps(row).encode("utf-8"))
                return
            self._reply(404, b"{}")

        def do_PUT(self) -> None:
            if not self._authed():
                self._reply(401, b'{"message":"Unauthorized"}')
                return
            if self.path == "/api/koreader/syncs/progress":
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                data["timestamp"] = 1700000123
                store[data["document"]] = data
                self._reply(200, json.dumps({"document": data["document"], "timestamp": 1700000123}).encode("utf-8"))
                return
            self._reply(404, b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, store


def test_koreader_sync_against_real_localhost_http_server(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "harbor.epub")
    server, port, _store = _start_fake_server(booklore_404=True)
    try:
        base = f"http://127.0.0.1:{port}/api/koreader"
        client = KoreaderSync(base, "reader", SECRET_PW, timeout=3.0)
        client.check()
        with pytest.raises(PlaceNotFoundError):
            client.get(epub)

        pos = TextPlace(chapter_index=1, paragraph=1, char=16)
        client.put(epub, pos)
        got = client.get(epub)
        assert got.exact is True and got.key == pos.key and got.timestamp == 1700000123.0

        # Response size limit: just at limit passes, 1 byte past fails.
        at_lim = client.get_raw("atlimit")
        assert at_lim.percentage == 0.5
        with pytest.raises(PlaceResponseError, match="too large"):
            client.get_raw("oversized")

        # Wrong password fails with PlaceAuthError.
        bad = KoreaderSync(base, "reader", "wrong-pass", timeout=3.0)
        with pytest.raises(PlaceAuthError):
            bad.check()
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ XPointer <-> text position mapping


def _build_rich_epub(tmp_path: Path) -> Path:
    """Small EPUB covering nested tags, inline tags, multiple text nodes, entities, empty/skipped items, German & accents."""
    chapters = [
        ("cov", "cover.xhtml", "<section epub:type='cover'><p>Cover Page</p></section>"),
        ("emp", "empty.xhtml", "<div>   </div>"),
        (
            "c1",
            "ch1.xhtml",
            "<h1>Erstes Kapitel</h1>"
            "<div><section>"
            "<p>Über die <em>breite <b>Brücke</b></em> ging es zur Straße &amp; zum Hafen &mdash; Öl und Übung.</p>"
            "<p>Erste Zeile.<span epub:type='pagebreak'>12</span> Zweite Zeile<sup><a href='#fn1'>1</a></sup> im café naïve.<br/>Dritte Zeile am 1<sup>st</sup> Pier.</p>"
            "<aside epub:type='footnote'><p>1. Eine Fußnote.</p></aside>"
            "<p>   Viele   Leerzeichen\n   und   Umlaute: ÄÖÜ äöüß.  </p>"
            "</section></div>",
        ),
        (
            "c2",
            "ch2.xhtml",
            "<h1>Zweites Kapitel</h1>"
            "<p>Die Glocke läutete im Nebel. Kein Schiff bewegte sich. Das Licht blieb hell. Der Wind drehte. Stille kehrte zurück.</p>",
        ),
        ("nts", "notes.xhtml", "<section epub:type='notes'><p>Endnote Eins.</p></section>"),
    ]
    return make_epub3(
        tmp_path / "rich.epub",
        title="Die Hafenglocke",
        author="A. Laterne",
        language="de",
        chapters=chapters,
        landmarks=[("cover", "cover.xhtml", "Cover"), ("notes", "notes.xhtml", "Notes")],
    )


def test_xpointer_dom_index_matches_epub_chapter_parser(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)
    from onmysayso_books.epub import _read_spine_documents

    for _idx, _path, html in _read_spine_documents(epub):
        assert html is not None
        p = _ChapterParser()
        p.feed(html)
        p.close()
        assert _index_chapter_html(html).paragraphs == p.finalize()


def test_xpointer_nested_inline_multiple_text_nodes_entities_german_and_exact_roundtrip(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)
    book = read_epub(epub)
    # Spine indices: 1=cover (skip), 2=empty (skip), 3=ch1 (active), 4=ch2 (active), 5=notes (skip)
    ch1 = book.chapters[2]
    assert ch1.index == 3 and not ch1.skipped

    # Direct XPointer into nested <div><section><p> -> inline <em><b>Brücke</b></em>
    p_bold = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/p/em/b/text().0", 0.1)
    assert p_bold.exact is True
    assert p_bold.chapter_index == 3 and p_bold.paragraph == 1
    # Paragraph 1 is: "Über die breite Brücke ging es zur Straße & zum Hafen — Öl und Übung."
    para1 = "Über die breite Brücke ging es zur Straße & zum Hafen — Öl und Übung."
    assert para1[p_bold.char:p_bold.char + 6] == "Brücke"

    # Second text node of <p> after <em>, with HTML entities (&amp;, &mdash;) and German chars (ß, Ö, Ü)
    # Text node 2 of <p> is: " ging es zur Straße & zum Hafen — Öl und Übung."
    t2_text = " ging es zur Straße & zum Hafen — Öl und Übung."
    oel_off = t2_text.index("Öl")
    p_oel = xpointer_to_position(epub, f"/body/DocFragment[3]/body/div/section/p/text()[2].{oel_off}", 0.2)
    assert p_oel.exact is True and p_oel.chapter_index == 3 and p_oel.paragraph == 1
    assert para1[p_oel.char:p_oel.char + 2] == "Öl"

    # Multiple text nodes in p[2] around inline pagebreak, footnote sup, <br/>, and kept 1<sup>st</sup>
    # p[2] children: text[1]="Erste Zeile.", span, text[2]=" Zweite Zeile", sup(fn), text[3]=" im café naïve.", br, text[4]="Dritte Zeile am 1", sup("st"), text[5]=" Pier."
    p_cafe = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/p[2]/text()[3].4", 0.3)
    assert p_cafe.exact is True and p_cafe.chapter_index == 3 and p_cafe.paragraph == 2
    para2 = "Erste Zeile. Zweite Zeile im café naïve. Dritte Zeile am 1st Pier."
    assert para2[p_cafe.char:p_cafe.char + 4] == "café"

    p_sup_st = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/p[2]/sup[2]/text().0", 0.35)
    assert p_sup_st.exact is True and para2[p_sup_st.char:p_sup_st.char + 2] == "st"

    # Whitespace-collapsed paragraph p[3]
    p_uml = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/p[3]/text().0", 0.4)
    assert p_uml.exact is True and p_uml.chapter_index == 3 and p_uml.paragraph == 3 and p_uml.char == 0

    # Round-trip EVERY sentence start AND several mid-sentence offsets across ALL active chapters!
    for ch in book.active_chapters:
        for sent in ch.sentences:
            for offset in (sent.anchor.char_start, (sent.anchor.char_start + sent.anchor.char_end) // 2, sent.anchor.char_end - 1):
                src = TextPlace(chapter_index=ch.index, paragraph=sent.anchor.paragraph, char=offset)
                xp, pct = position_to_xpointer(epub, src)
                back = xpointer_to_position(epub, xp, pct)
                assert back.exact is True, f"round-trip lost exactness for {src} -> {xp}"
                assert back.key == src.key, f"round-trip mismatch for {src} -> {xp} -> {back}"

    # Also round-trip the <br/>-induced space in para2!
    br_space = para2.index(" Dritte")
    xp_br, pct_br = position_to_xpointer(epub, TextPlace(3, 2, br_space))
    back_br = xpointer_to_position(epub, xp_br, pct_br)
    assert back_br.exact is True and back_br.key == (3, 2, br_space)


def test_xpointer_in_skipped_text_advances_to_next_spoken_text(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)

    # Point in cover (DocFragment[1]) -> advances to ch1, NEVER exact=True elsewhere.
    from_cover = xpointer_to_position(epub, "/body/DocFragment[1]/body/section/p/text().0", 0.0)
    assert from_cover.exact is False and from_cover.fallback_reason and from_cover.key == (3, 0, 0)

    # Point in empty spine item (DocFragment[2]) -> advances to ch1, not exact=True elsewhere.
    from_empty = xpointer_to_position(epub, "/body/DocFragment[2]/body/div", 0.0)
    assert from_empty.exact is False and from_empty.fallback_reason and from_empty.key == (3, 0, 0)

    # Point in skipped inline pagebreak -> next spoken text ("Zweite Zeile"), exact=False.
    from_pb = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/p[2]/span/text().0", 0.25)
    assert from_pb.exact is False and from_pb.fallback_reason
    assert from_pb.chapter_index == 3 and from_pb.paragraph == 2
    para2 = "Erste Zeile. Zweite Zeile im café naïve. Dritte Zeile am 1st Pier."
    assert para2[from_pb.char:].startswith("Zweite")

    # Point in skipped inline footnote <aside> -> next paragraph (p[3]), exact=False.
    from_aside = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/section/aside/p/text().0", 0.4)
    assert from_aside.exact is False and from_aside.fallback_reason and from_aside.key == (3, 3, 0)

    # Point in back-matter endnotes (DocFragment[5]) -> last spoken sentence of ch2, exact=False.
    book = read_epub(epub)
    last_sent = book.active_chapters[-1].sentences[-1]
    from_notes = xpointer_to_position(epub, "/body/DocFragment[5]/body/section/p/text().0", 0.99)
    assert from_notes.exact is False and from_notes.fallback_reason
    assert from_notes.key == (last_sent.chapter_index, last_sent.anchor.paragraph, last_sent.anchor.char_start)

    # Point inside a skipped cover section of a mixed story file -> exact=False, while story text is exact=True.
    mixed = make_epub3(
        tmp_path / "mixed_skip.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<section epub:type='cover'><p>Cover text</p></section>"
                "<section><p>Story sentence.</p></section>",
            )
        ],
    )
    in_cov = xpointer_to_position(mixed, "/body/DocFragment[1]/body/section/p/text().0", 0.0)
    assert in_cov.exact is False and in_cov.fallback_reason and in_cov.key == (1, 0, 0)
    in_story = xpointer_to_position(mixed, "/body/DocFragment[1]/body/section[2]/p/text().0", 0.5)
    assert in_story.exact is True and in_story.key == (1, 0, 0)


@pytest.mark.parametrize(
    "bad_xp",
    [
        "",
        "not-an-xpointer",
        "/body/DocFragment[0]/body/p/text().0",
        "/body/DocFragment[99]/body/p/text().0",
        "/body/DocFragment[3]/div/p/text().0",
        "/body/DocFragment[3]/body/div/section/p[99]/text().0",
        "/body/DocFragment[3]/body/div/section/p/text()[9].0",
        "/body/DocFragment[3]/body/div/section/p/text().9999",
    ],
)
def test_xpointer_mismatch_falls_back_to_percentage_with_exact_false(tmp_path: Path, bad_xp: str) -> None:
    epub = _build_rich_epub(tmp_path)
    res = xpointer_to_position(epub, bad_xp, 0.75)
    assert res.exact is False
    assert res.pct == 75.0
    assert res.chapter_index in (3, 4)


# ------------------------------------------------------------------ Write-back decision rule


def test_decide_full_truth_table() -> None:
    p1 = TextPlace(1, 0, 0)
    p2 = TextPlace(1, 1, 0)
    p3 = TextPlace(2, 0, 0)
    p4 = TextPlace(2, 1, 5)

    # Server did not move since we read it
    assert decide(p2, p2, p3) is SyncAction.WRITE
    assert decide(p2, p2, p2) is SyncAction.KEEP
    assert decide(p2, p2, p2, allow_back=True) is SyncAction.KEEP
    assert decide(p2, p2, p1) is SyncAction.KEEP
    assert decide(p2, p2, p1, allow_back=True) is SyncAction.WRITE

    # Book was not on server before or now
    assert decide(None, None, p1) is SyncAction.WRITE

    # Server moved meanwhile to another place -> ASK (even if ours is further or allow_back=True)
    assert decide(p2, p4, p3) is SyncAction.ASK
    assert decide(p2, p3, p4) is SyncAction.ASK
    assert decide(p2, p1, p3) is SyncAction.ASK
    assert decide(p2, p1, p1, allow_back=True) is SyncAction.KEEP  # server moved to our exact place
    assert decide(p2, p3, p1, allow_back=True) is SyncAction.ASK
    assert decide(None, p2, p3) is SyncAction.ASK
    assert decide(None, p2, p2) is SyncAction.KEEP
    assert decide(p2, None, p3) is SyncAction.ASK

    # Server place is an approximate guess from percentage (exact=False): refuse without allow_back even if ours looks ahead.
    approx_server = TextPlace(1, 1, 0, pct=30.0, exact=False, fallback_reason="element path not found in chapter")
    assert decide(approx_server, approx_server, p3) is SyncAction.ASK
    assert decide(approx_server, approx_server, p2) is SyncAction.ASK
    assert decide(approx_server, approx_server, p1) is SyncAction.ASK
    assert decide(approx_server, approx_server, p3, allow_back=True) is SyncAction.WRITE
    assert decide(approx_server, approx_server, p1, allow_back=True) is SyncAction.WRITE


# ------------------------------------------------------------------ Start sentence & where.at_place


def test_start_sentence_and_at_place_exact_vs_inexact_rewind(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)
    book = read_epub(epub)
    work = tmp_path / "work"
    asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions()))
    entries = load_map(work)

    # Pick the 6th sentence in the active book (index 5)
    all_sents = [s for ch in book.active_chapters for s in ch.sentences]
    assert len(all_sents) >= 7
    target_sent = all_sents[5]
    exact_place = TextPlace(
        chapter_index=target_sent.chapter_index,
        paragraph=target_sent.anchor.paragraph,
        char=target_sent.anchor.char_start + 2,
        sentence_id=target_sent.id,
        pct=target_sent.pct_start,
        exact=True,
    )
    inexact_place = TextPlace(
        chapter_index=target_sent.chapter_index,
        paragraph=target_sent.anchor.paragraph,
        char=target_sent.anchor.char_start,
        sentence_id=target_sent.id,
        pct=(target_sent.pct_start + target_sent.pct_end) / 2,
        exact=False,
    )

    # Exact -> sentence itself; inexact -> 3 sentences earlier.
    assert start_sentence_for_place(book, exact_place).id == all_sents[5].id
    assert start_sentence_for_place(book, inexact_place).id == all_sents[2].id

    loc_exact = at_place(entries, exact_place)
    loc_inexact = at_place(entries, inexact_place)
    assert loc_exact is not None and loc_exact.sentence_id == all_sents[5].id
    assert loc_inexact is not None and loc_inexact.sentence_id == all_sents[2].id
    assert loc_inexact.second < loc_exact.second

    # Near start of book, inexact rewind clamps cleanly to the first sentence.
    early = TextPlace(all_sents[0].chapter_index, 0, 0, pct=0.0, exact=False)
    assert start_sentence_for_place(book, early).id == all_sents[0].id
    loc_early = at_place(entries, early)
    assert loc_early is not None and loc_early.sentence_id == all_sents[0].id


def test_place_dict_roundtrip_and_invalid() -> None:
    p = TextPlace(
        2, 1, 7, chapter_char=42, sentence_id="c002-s00002", pct=33.5, exact=False,
        fallback_reason="element path not found in chapter", xpointer="/x", device="d", device_id="id", timestamp=12.0,
    )
    assert place_from_dict(place_to_dict(p)) == p
    with pytest.raises(PlaceError):
        place_from_dict({"chapter_index": "bad"})


# ------------------------------------------------------------------ Review fixes


def test_single_paragraph_builder_agrees_on_stray_end_self_closing_and_comments(tmp_path: Path) -> None:
    cases = [
        ("stray_end", "<p>Alpha.</p>Loose text</div> beta text.<p>Target</p>"),
        ("self_closing", "<div>Text a one.<p/>Text b two.</div><p>Target</p>"),
        (
            "nested_comments_br_notes",
            "<div><p>Lead <em>nested <b>bold</b></em><!-- hidden --> end.<br/>"
            "After break<span epub:type='pagebreak'>14</span><sup><a href='#n1'>1</a></sup> "
            "and 2<sup>nd</sup> mark.</p>"
            "<aside epub:type='footnote'><p>Footnote body.</p></aside>"
            "<p>Target.</p></div>",
        ),
    ]
    for name, body in cases:
        epub = make_epub3(tmp_path / f"{name}.epub", chapters=[("c1", "ch1.xhtml", body)])
        book = read_epub(epub)
        p_only = _ChapterParser()
        p_only.feed(f"<html><body>{body}</body></html>")
        p_only.close()
        idx = _index_chapter_html(f"<html><body>{body}</body></html>")
        assert idx.paragraphs == p_only.finalize()
        assert idx.paragraphs[-1].startswith("Target")

        ch = book.active_chapters[0]
        assert len(ch.sentences) >= 2
        for sent in ch.sentences:
            src = TextPlace(ch.index, sent.anchor.paragraph, sent.anchor.char_start)
            xp, pct = position_to_xpointer(epub, src)
            back = xpointer_to_position(epub, xp, pct)
            assert back.exact is True and back.key == src.key


def _gen_random_chapter(rng: random.Random) -> str:
    words = ["harbor", "bell", "fog", "stone", "lantern", "tide", "pier", "mist", "salt", "watch", "lamp", "wind"]
    parts: list[str] = []
    open_tags: list[str] = []
    n_tokens = rng.randint(5, 22)
    for _ in range(n_tokens):
        pick = rng.random()
        if pick < 0.28:
            w = rng.choice(words)
            if rng.random() < 0.2:
                w += rng.choice([" &amp; ", " &mdash; ", "   ", "\n  "])
            parts.append(w + rng.choice(["", ".", " ", "  "]))
        elif pick < 0.44:
            tag = rng.choice(["p", "div", "section", "blockquote", "h1"])
            parts.append(f"<{tag}>")
            open_tags.append(tag)
        elif pick < 0.56:
            tag = rng.choice(["em", "b", "span", "i"])
            parts.append(f"<{tag}>")
            open_tags.append(tag)
        elif pick < 0.64:
            parts.append(rng.choice(["<p/>", "<div/>", "<br/>", "<br>", "<img src='a.png'/>"]))
        elif pick < 0.74:
            if open_tags and rng.random() < 0.6:
                tag = open_tags.pop()
                parts.append(f"</{tag}>")
            else:
                parts.append(f"</{rng.choice(['div', 'p', 'span', 'section'])}>")
        elif pick < 0.82:
            parts.append(f"<!-- {rng.choice(words)} -->")
        elif pick < 0.92:
            parts.append(rng.choice([
                "<span epub:type='pagebreak'>12</span>",
                "<aside epub:type='footnote'><p>Note text.</p></aside>",
                "<sup><a href='#fn'>1</a></sup>",
                "<sup>3</sup>",
                "<script>ignored();</script>",
            ]))
        else:
            parts.append("<sup>st</sup>")
    for tag in reversed(open_tags):
        if rng.random() < 0.7:
            parts.append(f"</{tag}>")
    body = "".join(parts)
    return f"<html><head><title>T</title></head><body>{body}</body></html>" if rng.random() < 0.8 else body


def test_seeded_random_2000_documents_epub_and_place_agree() -> None:
    rng = random.Random(178)
    checked_paras = 0
    for doc_i in range(2000):
        html = _gen_random_chapter(rng)
        epub_parser = _ChapterParser()
        epub_parser.feed(html)
        epub_parser.close()
        epub_paras = epub_parser.finalize()

        place_idx = _index_chapter_html(html)
        # Invariant 1: both readings produce the exact same paragraphs.
        assert place_idx.paragraphs == epub_paras, f"doc {doc_i}: paragraph mismatch"

        for p_idx, para in enumerate(place_idx.paragraphs):
            checked_paras += 1
            srcs = place_idx.para_sources[p_idx]
            assert len(srcs) == len(para), f"doc {doc_i} para {p_idx}: source length mismatch"
            # Invariant 2: every recorded source char maps back to (p_idx, c_idx) and matches the text.
            for c_idx, src in enumerate(srcs):
                if src is None:
                    assert para[c_idx] == " ", f"doc {doc_i} para {p_idx} char {c_idx}: non-space without source"
                    continue
                node, raw_off = src
                assert place_idx.text_to_pos[id(node)][raw_off] == (p_idx, c_idx), f"doc {doc_i}: reverse map mismatch"
                if para[c_idx] == " ":
                    assert node.text[raw_off].isspace(), f"doc {doc_i}: space source not whitespace"
                else:
                    assert node.text[raw_off] == para[c_idx], f"doc {doc_i}: char mismatch"

            # Invariant 3: formatting an XPointer and locating it back recovers the exact (p_idx, c_idx).
            for c_idx in {0, len(para) // 2, len(para) - 1}:
                src = srcs[c_idx]
                if src is None:
                    continue
                node, raw_off = src
                xp = _format_xpointer(1, place_idx.body, node, raw_off)
                parsed = _parse_xpointer(xp)
                assert parsed is not None, f"doc {doc_i}: unparseable xpointer {xp}"
                _s_idx, steps, t_idx, ch_off = parsed
                elem = _locate_dom_element(place_idx.body, steps)
                assert elem is not None and t_idx is not None, f"doc {doc_i}: failed to locate {xp}"
                t_children = [c for c in elem.children if hasattr(c, "text_index")]
                target = t_children[t_idx - 1]
                assert place_idx.text_to_pos[id(target)][ch_off] == (p_idx, c_idx), f"doc {doc_i}: xpointer roundtrip mismatch"

    assert checked_paras > 3000


def test_5000_nested_elements_no_recursion_error(tmp_path: Path) -> None:
    depth = 5000
    body = ("<div>" * depth) + "<p>Deep harbor bell.</p>" + ("</div>" * depth)
    epub = make_epub3(tmp_path / "deep.epub", chapters=[("c1", "ch1.xhtml", body)])
    book = read_epub(epub)
    assert book.active_chapters[0].sentences[0].text == "Deep harbor bell."
    src = TextPlace(1, 0, 5)
    xp, pct = position_to_xpointer(epub, src)
    back = xpointer_to_position(epub, xp, pct)
    assert back.exact is True and back.key == src.key


def test_check_get_put_strict_json_validation(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "harbor.epub")
    html_200 = HttpResponse(200, b"<html><body>Login page</body></html>")

    # check() accepts only a JSON object
    for bad in (html_200, HttpResponse(200, b""), HttpResponse(200, b"[1, 2]"), HttpResponse(200, b'"ok"'), HttpResponse(200, b"null")):
        c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a, r=bad: r)
        with pytest.raises(PlaceResponseError, match="answer not understood"):
            c.check()

    # get() accepts only a JSON object
    for bad in (html_200, HttpResponse(200, b""), HttpResponse(200, b"[1, 2]"), HttpResponse(200, b'"ok"')):
        c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a, r=bad: r)
        with pytest.raises(PlaceResponseError, match="answer not understood"):
            c.get(epub)

    # put() accepts empty body and valid JSON, refuses HTML 200 and non-JSON
    for ok_resp in (HttpResponse(200, b""), HttpResponse(202, b"   "), HttpResponse(200, b'{"ok":true}'), HttpResponse(200, b"true")):
        c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a, r=ok_resp: r)
        c.put(epub, TextPlace(1, 0, 0))

    for bad in (html_200, HttpResponse(200, b"OK"), HttpResponse(202, b"<html>saved</html>")):
        c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a, r=bad: r)
        with pytest.raises(PlaceResponseError, match="answer not understood"):
            c.put(epub, TextPlace(1, 0, 0))


def test_xpointer_without_offset_and_image_elements_are_exact(tmp_path: Path) -> None:
    chapters = [
        ("c1", "ch1.xhtml", "<h1>One</h1><p>First.</p>"),
        (
            "c2",
            "ch2.xhtml",
            "<div><p>Para zero.</p><p>Para one.</p><p>Para two target.</p><p><img src='../images/fig.png'/></p><p>After image.</p></div>",
        ),
        ("c3", "empty_img.xhtml", "<div><img src='../images/fig.png'/></div>"),
        ("c4", "ch4.xhtml", "<h1>Four</h1><p>Fourth chapter start.</p>"),
    ]
    epub = make_epub3(
        tmp_path / "no_offset.epub",
        chapters=chapters,
        extra_manifest_items=[("pic", "images/fig.png", "image/png", "")],
        extra_spine_refs=[("pic", "")],
        extra_files={"OEBPS/images/fig.png": TINY_PNG},
    )

    # /body/DocFragment[2]/body/div/p[3] (no offset)
    p_elem = xpointer_to_position(epub, "/body/DocFragment[2]/body/div/p[3]", 0.0)
    assert p_elem.exact is True and p_elem.fallback_reason == ""
    assert p_elem.key == (2, 2, 0)

    # .../p[3].0
    p_zero = xpointer_to_position(epub, "/body/DocFragment[2]/body/div/p[3].0", 0.0)
    assert p_zero.exact is True and p_zero.key == (2, 2, 0)

    # /body/DocFragment[4] and /body/DocFragment[4].0
    d4 = xpointer_to_position(epub, "/body/DocFragment[4]", 0.0)
    d4_zero = xpointer_to_position(epub, "/body/DocFragment[4].0", 0.0)
    assert d4.exact is True and d4.key == (4, 0, 0)
    assert d4_zero.exact is True and d4_zero.key == (4, 0, 0)

    # Element without text (an image inside p[4]) -> next spoken text ("After image.", para 3)
    p_img = xpointer_to_position(epub, "/body/DocFragment[2]/body/div/p[4]/img", 0.0)
    p_img_zero = xpointer_to_position(epub, "/body/DocFragment[2]/body/div/p[4]/img.0", 0.0)
    assert p_img.exact is True and p_img.key == (2, 3, 0)
    assert p_img_zero.exact is True and p_img_zero.key == (2, 3, 0)

    # Image-only XHTML chapter (DocFragment[3]) -> next spoken text (chapter 4 start)
    img_ch = xpointer_to_position(epub, "/body/DocFragment[3]/body/div/img", 0.0)
    assert img_ch.exact is True and img_ch.key == (4, 0, 0)

    # Non-XHTML image spine item (DocFragment[5]) with .0 -> last spoken sentence (end of book)
    raw_img = xpointer_to_position(epub, "/body/DocFragment[5].0", 0.0)
    assert raw_img.exact is True and raw_img.chapter_index == 4

    # Non-zero offset on element pointer falls back with reason
    bad_off = xpointer_to_position(epub, "/body/DocFragment[4].5", 0.5)
    assert bad_off.exact is False and "non-zero offset" in bad_off.fallback_reason


def test_default_transport_total_deadline_under_and_past_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from onmysayso_books.place import _default_transport

    now = [0.0]
    monkeypatch.setattr("onmysayso_books.place.time.monotonic", lambda: now[0])

    def _run_chunks(chunk_delays: list[float], timeout: float) -> tuple[HttpResponse, list[float]]:
        now[0] = 0.0
        timeouts_seen: list[float] = []
        remaining_chunks = [b"chunk"] * len(chunk_delays)
        delays = list(chunk_delays)

        class _FakeSock:
            def settimeout(self, t: float) -> None:
                timeouts_seen.append(round(t, 4))

        class _StubResp:
            status = 200

            def read1(self, _n: int) -> bytes:
                if not remaining_chunks:
                    return b""
                now[0] += delays.pop(0)
                return remaining_chunks.pop(0)

        class _StubConn:
            def __init__(self, *_a: object, **_kw: object) -> None:
                self.sock = _FakeSock()

            def request(self, *_a: object, **_kw: object) -> None:
                pass

            def getresponse(self) -> _StubResp:
                return _StubResp()

            def close(self) -> None:
                pass

        monkeypatch.setattr("http.client.HTTPConnection", _StubConn)
        resp = _default_transport("GET", "http://127.0.0.1:8080/users/auth", {}, None, timeout)
        return resp, timeouts_seen

    # Just under total deadline: 2 reads of 0.45s each (0.90s < 1.0s) succeeds; timeout tightens each read.
    resp, seen = _run_chunks([0.45, 0.45], timeout=1.0)
    assert resp.body == b"chunkchunk"
    assert seen[0] == 1.0 and seen[-1] < 0.6

    # Past total deadline even though every individual read (0.4s) is well below timeout (1.0s).
    with pytest.raises(PlaceUnreachableError, match="timed out"):
        _run_chunks([0.4, 0.4, 0.4], timeout=1.0)


def test_header_unsafe_user_or_key_and_injected_transport_oserror(tmp_path: Path) -> None:
    from onmysayso_books.place import _default_transport

    # Non-ASCII, NUL, DEL, obs-fold CR/LF in username -> PlaceConfigError
    for bad_user in ("reader\u20ac", "caf\u00e9", "read\x00er", "read\x7fer", "bad\r\n user"):
        with pytest.raises(PlaceConfigError) as exc_u:
            KoreaderSync("http://127.0.0.1:8080", bad_user, SECRET_PW)
        assert bad_user not in str(exc_u.value)

    # Header-unsafe auth key -> PlaceConfigError without leaking the key
    bad_key = "bad-key-\u20ac-secret"
    c = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=lambda *_a: HttpResponse(200, b"{}"))
    c._auth_key = bad_key
    with pytest.raises(PlaceConfigError) as exc_k:
        c.check()
    assert bad_key not in str(exc_k.value)

    # _default_transport directly with bad header value -> PlaceConfigError
    with pytest.raises(PlaceConfigError):
        _default_transport("GET", "http://127.0.0.1:8080/users/auth", {"x-auth-user": "bad\u20ac"}, None, 1.0)

    # Injected transport raising OSError / ConnectionRefusedError / TimeoutError -> PlaceUnreachableError
    epub = make_epub3(tmp_path / "harbor.epub")
    for err in (OSError("broken pipe"), ConnectionRefusedError("refused"), TimeoutError("slow")):
        def _fail(*_a: object, e: BaseException = err) -> HttpResponse:
            raise e

        client = KoreaderSync("http://127.0.0.1:8080", "reader", SECRET_PW, transport=_fail)
        with pytest.raises(PlaceUnreachableError) as exc_t:
            client.get(epub)
        assert SECRET_PW not in str(exc_t.value) and SECRET_MD5 not in str(exc_t.value)


def test_fallback_reason_and_shared_rewind_count(tmp_path: Path) -> None:
    epub = _build_rich_epub(tmp_path)
    book = read_epub(epub)
    work = tmp_path / "work"
    asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions()))
    entries = load_map(work)

    # Every fallback case carries a non-empty fallback_reason; exact does not.
    exact = xpointer_to_position(epub, "/body/DocFragment[3]/body/h1/text().0", 0.0)
    assert exact.exact is True and exact.fallback_reason == ""

    for bad_xp, expected_substr in (
        ("", "missing xpointer"),
        ("not-an-xpointer", "unrecognized"),
        ("/body/DocFragment[99]/body/p/text().0", "out of range"),
        ("/body/DocFragment[3]/body/div/section/p[99]/text().0", "element path"),
        ("/body/DocFragment[3]/body/div/section/p/text()[9].0", "text node"),
        ("/body/DocFragment[3]/body/div/section/p/text().9999", "character offset"),
    ):
        fb = xpointer_to_position(epub, bad_xp, 0.75)
        assert fb.exact is False and expected_substr in fb.fallback_reason

    # choose_start_sentence and at_place report the exact same sentence and rewind count.
    fb = xpointer_to_position(epub, "/body/DocFragment[3]/body/missing/text().0", 0.8)
    sent, rewound = choose_start_sentence(book, fb)
    loc = at_place(entries, fb)
    assert loc is not None
    assert loc.sentence_id == sent.id
    assert loc.rewound_sentences == rewound == 3
    assert loc.fallback_reason == fb.fallback_reason

    # Clamped near the start of the book: actual rewind count is 1 (not 3).
    all_sents = [s for ch in book.active_chapters for s in ch.sentences]
    second_sent_place = TextPlace(
        all_sents[1].chapter_index, 0, 0, pct=(all_sents[1].pct_start + all_sents[1].pct_end) / 2,
        exact=False, fallback_reason="missing xpointer",
    )
    sent_clamped, rewound_clamped = choose_start_sentence(book, second_sent_place)
    loc_clamped = at_place(entries, second_sent_place)
    assert rewound_clamped == 1 and sent_clamped.id == all_sents[0].id
    assert loc_clamped is not None and loc_clamped.rewound_sentences == 1 and loc_clamped.sentence_id == all_sents[0].id


def test_unknown_spine_entry_does_not_shift_docfragment_index_vs_koreader(tmp_path: Path) -> None:
    # Build an EPUB whose spine starts with an unknown manifest idref before c1 and c2.
    # KOReader ignores unknown spine idrefs, so c1 is DocFragment[1] and c2 is DocFragment[2].
    epub = make_epub3(
        tmp_path / "ghost_spine.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>First chapter line.</p>"),
            ("c2", "ch2.xhtml", "<p>Second chapter line.</p>"),
        ],
    )
    import zipfile

    patched = tmp_path / "ghost_spine_patched.epub"
    with zipfile.ZipFile(epub, "r") as zin, zipfile.ZipFile(patched, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "OEBPS/content.opf":
                data = data.replace(b"<spine>", b'<spine><itemref idref="ghost_unknown"/>')
            zout.writestr(info, data)

    pos = xpointer_to_position(patched, "/body/DocFragment[1]/body/p/text().0", 0.0)
    assert pos.exact is True and pos.chapter_index == 1 and pos.paragraph == 0 and pos.char == 0

    xp, _pct = position_to_xpointer(patched, TextPlace(1, 0, 0))
    assert xp.startswith("/body/DocFragment[1]/")
    xp2, _pct2 = position_to_xpointer(patched, TextPlace(2, 0, 0))
    assert xp2.startswith("/body/DocFragment[2]/")


def test_put_sends_exact_text_percentage_across_book(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "pct_book.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Alpha one two three. Bravo four five six.</p>"),
            ("c2", "ch2.xhtml", "<p>Charlie seven eight. Delta nine ten eleven.</p>"),
        ],
    )
    book = read_epub(epub)
    all_sents = [s for ch in book.active_chapters for s in ch.sentences]
    total_chars = sum(len(s.text) for s in all_sents)
    assert len(all_sents) == 4 and total_chars > 0

    transport = _FakeTransport(booklore_404=True)
    client = KoreaderSync("http://127.0.0.1:8080/api/koreader", "reader", SECRET_PW, transport=transport)

    # Check exact PUT percentage at start of each sentence and midpoint of sentence 2.
    seen_pcts: list[float] = []
    cursor = 0
    for sent in all_sents:
        pos = TextPlace(sent.chapter_index, sent.anchor.paragraph, sent.anchor.char_start)
        client.put(epub, pos)
        sent_body = json.loads((transport.requests[-1][3] or b"{}").decode("utf-8"))
        expected = cursor / total_chars
        assert sent_body["percentage"] == pytest.approx(expected, abs=1e-4)
        seen_pcts.append(sent_body["percentage"])
        cursor += len(sent.text)

    # Midpoint of sentence 2 (halfway through its characters).
    s2 = all_sents[1]
    mid_offset = (s2.anchor.char_end - s2.anchor.char_start) // 2
    mid_pos = TextPlace(s2.chapter_index, s2.anchor.paragraph, s2.anchor.char_start + mid_offset)
    client.put(epub, mid_pos)
    mid_body = json.loads((transport.requests[-1][3] or b"{}").decode("utf-8"))
    expected_mid = (len(all_sents[0].text) + mid_offset) / total_chars
    assert mid_body["percentage"] == pytest.approx(expected_mid, abs=1e-4)
    assert seen_pcts[0] == 0.0
    assert seen_pcts == sorted(seen_pcts) and len(set(seen_pcts)) == 4


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_never_taken_as_success_or_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    epub = make_epub3(tmp_path / "redir.epub")
    conn_count = 0

    class _RedirResp:
        def __init__(self, code: int) -> None:
            self.status = code

        def read(self, _n: int) -> bytes:
            return b'{"authorized":"OK","percentage":0.5,"progress":""}'

    class _RedirConn:
        def __init__(self, *_a: object, **_kw: object) -> None:
            nonlocal conn_count
            conn_count += 1

        def request(self, *_a: object, **_kw: object) -> None:
            pass

        def getresponse(self) -> _RedirResp:
            return _RedirResp(status)

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPConnection", _RedirConn)
    client = KoreaderSync("http://127.0.0.1:8080/api/koreader", "reader", SECRET_PW)

    for op in (lambda: client.check(), lambda: client.get(epub), lambda: client.put(epub, TextPlace(1, 0, 0))):
        before_conns = conn_count
        with pytest.raises(PlaceResponseError, match=f"HTTP {status}"):
            op()
        # Must NOT follow the redirect with a second HTTP connection.
        assert conn_count == before_conns + 1


def test_missing_chapter_file_keeps_koreader_docfragment_number(tmp_path: Path) -> None:
    import zipfile

    epub = make_epub3(
        tmp_path / "three_ch.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Chapter one harbor bell.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two missing file.</p>"),
            ("c3", "ch3.xhtml", "<p>Chapter three stone pier.</p>"),
        ],
    )
    patched = tmp_path / "missing_ch2.epub"
    with zipfile.ZipFile(epub, "r") as zin, zipfile.ZipFile(patched, "w") as zout:
        for info in zin.infolist():
            if info.filename != "OEBPS/text/ch2.xhtml":
                zout.writestr(info, zin.read(info.filename))

    book = read_epub(patched)
    ch3 = next(c for c in book.active_chapters if c.spine_path == "OEBPS/text/ch3.xhtml")

    # KOReader numbers ch3 as DocFragment[3] because c2 is still in the manifest and spine.
    pos = xpointer_to_position(patched, "/body/DocFragment[3]/body/p/text().0", 0.6)
    assert pos.exact is True
    assert pos.chapter_index == ch3.index and pos.paragraph == 0 and pos.char == 0

    xp, _pct = position_to_xpointer(patched, TextPlace(ch3.index, 0, 0))
    assert xp.startswith("/body/DocFragment[3]/")


def test_default_transport_rejects_body_shorter_than_content_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client
    import io
    from onmysayso_books.booklore import BookloreClient
    from onmysayso_books.place import _default_transport

    # In-process real http.client.HTTPResponse over a fake socket (no real socket needed).
    raw_http = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/epub+zip\r\n"
        b"Content-Length: 1000\r\n"
        b"\r\n"
        + b"PK\x03\x04"
        + b"x" * 100
    )

    class _FakeSock:
        def settimeout(self, _t: float) -> None:
            pass

        def makefile(self, _mode: str = "r", _buffering: int | None = None, **_kw: object) -> io.BytesIO:
            return io.BytesIO(raw_http)

    class _FakeConn:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self.sock = _FakeSock()
            self.response_class = http.client.HTTPResponse

        def request(self, *_a: object, **_kw: object) -> None:
            pass

        def getresponse(self) -> http.client.HTTPResponse:
            r = self.response_class(self.sock)  # type: ignore[arg-type]
            r.begin()
            return r

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPConnection", _FakeConn)
    with pytest.raises(PlaceResponseError, match="Content-Length"):
        _default_transport("GET", "http://127.0.0.1:8080/api/v1/books/1/content", {}, None, 2.0)

    # Also prove a cut-off download through BookloreClient.fetch never replaces a good cached file.
    good = make_epub3(tmp_path / "good.epub")
    cached = tmp_path / "cache" / "1.epub"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(good.read_bytes())
    client = BookloreClient("http://127.0.0.1:8080", "reader", SECRET_PW)
    client._access_token = "tok"
    with pytest.raises(PlaceResponseError, match="Content-Length"):
        client.fetch("1", dest=cached)
    assert cached.read_bytes() == good.read_bytes()


def test_default_transport_loopback_connection_close_slow_body_and_truncated() -> None:
    import socket
    import threading
    import time
    from onmysayso_books.place import _default_transport

    # 1. Connection: close without Content-Length (tests keeping socket open via makefile).
    payload_close = b"{" + b'"k":"' + (b"a" * 80_000) + b'"}'

    def _serve_close(conn: socket.socket) -> None:
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n")
        conn.sendall(payload_close[:20_000])
        time.sleep(0.05)
        conn.sendall(payload_close[20_000:])
        conn.close()

    # 2. Slow body: headers arrive at once, each chunk takes 0.25s (< 0.6s timeout), total takes 2.5s.
    def _serve_slow(conn: socket.socket) -> None:
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
        for _ in range(10):
            try:
                conn.sendall(b"0123456789")
            except OSError:
                break
            time.sleep(0.25)
        conn.close()

    # 3. Truncated Content-Length: claims 1000 bytes, sends 100 and closes.
    def _serve_trunc(conn: socket.socket) -> None:
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n" + b"x" * 100)
        conn.close()

    def _run_one(handler) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def _accept() -> None:
            try:
                c, _ = srv.accept()
                handler(c)
            finally:
                srv.close()

        threading.Thread(target=_accept, daemon=True).start()
        return port

    port_close = _run_one(_serve_close)
    resp = _default_transport("GET", f"http://127.0.0.1:{port_close}/close", {}, None, 2.0)
    assert resp.status == 200 and resp.body == payload_close

    port_slow = _run_one(_serve_slow)
    t0 = time.monotonic()
    with pytest.raises(PlaceUnreachableError, match="timed out"):
        _default_transport("GET", f"http://127.0.0.1:{port_slow}/slow", {}, None, 0.6)
    assert time.monotonic() - t0 < 1.5

    port_trunc = _run_one(_serve_trunc)
    with pytest.raises(PlaceResponseError, match="Content-Length"):
        _default_transport("GET", f"http://127.0.0.1:{port_trunc}/trunc", {}, None, 2.0)
