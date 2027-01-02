"""A fake Booklore over real HTTP, small made-up EPUB files and a fake Wyoming voice, for reading a book aloud end to end."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event

RATE = 24000
NARRATOR = 330.0  # the pitch of the fake narrator, in Hz
SENTENCES = [f"Sentence number {n} of the almanac is about the tide." for n in range(1, 41)]
PASSWORD = "SECRET_BOOKS_PASSWORD"


def epub_bytes(title: str, author: str, sentences: list[str] = SENTENCES) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="b.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("b.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                   f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:creator>{author}</dc:creator></metadata>'
                   '<manifest><item id="c" href="c.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>')
        z.writestr("c.xhtml", '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>'
                   + "".join(f"<p>{s}</p>" for s in sentences) + "</body></html>")
    return out.getvalue()


def _record(book_id: int, title: str, author: str, percent: float | None) -> dict[str, Any]:
    out: dict[str, Any] = {"id": book_id, "metadata": {"title": title, "authors": [author]},
                           "primaryFile": {"id": book_id + 100, "bookType": "EPUB"}}
    if percent is not None:
        out |= {"lastReadTime": "2026-12-01T10:00:00Z", "epubProgress": {"cfi": "", "percentage": percent}}
    return out


class FakeBooklore:
    """"The Salt Almanac" is half read; "Harbour Lights" was never started. ``saved`` is every place written back."""

    def __init__(self) -> None:
        self.books = {1: _record(1, "The Salt Almanac", "C. Compass", 50.0), 2: _record(2, "Harbour Lights", "Ida Sund", None)}
        self.paths: list[str] = []
        self.saved: list[dict[str, Any]] = []
        self.koreader: dict[str, dict[str, Any]] = {}  # the places of the login a KOReader syncs with, by file hash
        files = {i: epub_bytes(b["metadata"]["title"], b["metadata"]["authors"][0]) for i, b in self.books.items()}
        self.files = files
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None: ...

            def _send(self, status: int, body: bytes = b"") -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                owner.paths.append(self.path)
                if self.path.startswith("/api/koreader/"):
                    assert self.headers["x-auth-user"] == "device"
                    place = owner.koreader.get(self.path.rsplit("/", 1)[1])
                    return self._send(404) if place is None else self._send(200, json.dumps(place).encode())
                if self.path.startswith("/api/v1/opds"):
                    return self._catalog()
                parts = self.path.strip("/").split("/")[3:]
                if not parts:
                    return self._send(200, json.dumps(list(owner.books.values())).encode())
                book = owner.books[int(parts[0])]
                if parts[1:] == ["content"]:
                    return self._send(200, files[int(parts[0])])
                self._send(200, json.dumps(book).encode())

            def _catalog(self) -> None:
                if self.headers.get("Authorization") != "Basic " + base64.b64encode(f"catalog:{PASSWORD}".encode()).decode():
                    return self._send(401)
                if self.path.endswith("/download"):
                    return self._send(200, files[int(self.path.split("/")[-2])])
                entries = "".join(
                    f"<entry><id>urn:{i}</id><title>{b['metadata']['title']}</title><author><name>{b['metadata']['authors'][0]}</name></author>"
                    f'<link rel="http://opds-spec.org/acquisition" type="application/epub+zip" href="/api/v1/opds/{i}/download"/></entry>'
                    for i, b in owner.books.items())
                self._send(200, f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode())

            def do_PUT(self) -> None:
                owner.paths.append(self.path)
                assert self.headers["x-auth-user"] == "device"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.koreader[body["document"]] = body
                self._send(200, b"{}")

            def do_POST(self) -> None:
                owner.paths.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/login"):
                    assert body["password"] == PASSWORD
                    return self._send(200, json.dumps({"accessToken": "a", "refreshToken": "r"}).encode())
                progress = body["fileProgress"]
                owner.saved.append(progress)
                owner.books[body["bookId"]] |= {"lastReadTime": "2027-01-01T10:00:00Z", "epubProgress": {
                    "cfi": progress["positionData"], "href": progress["positionHref"], "percentage": progress["progressPercent"]}}
                self._send(204)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class FakeVoice:
    """A Wyoming speech server: every text it was sent, answered with a short tone at the narrator's pitch."""

    def __init__(self) -> None:
        self.read: list[str] = []
        self.port = 0

    async def start(self) -> None:
        tone = (6000 * np.sin(2 * np.pi * NARRATOR * np.arange(int(RATE * 0.5)) / RATE)).astype("<i2").tobytes()

        async def speak(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            event = await async_read_event(reader)
            if event is None:
                return
            self.read.append(event.data["text"])
            await async_write_event(AudioStart(rate=RATE, width=2, channels=1).event(), writer)
            await async_write_event(AudioChunk(rate=RATE, width=2, channels=1, audio=tone).event(), writer)
            await async_write_event(AudioStop().event(), writer)
            writer.close()

        self._server = await asyncio.start_server(speak, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    def stop(self) -> None:
        self._server.close()


def books_sections(booklore: FakeBooklore, voice: FakeVoice, **more: Any) -> dict[str, Any]:
    return {"url": booklore.url, "user": "reader", "password_env": "BOOKS_PW", "owner": "Alice",
            "tts": {"host": "127.0.0.1", "port": voice.port}, **more}
