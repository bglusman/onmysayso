"""An OPDS catalog as a source, and the KOReader sync login whose place goes first. Both servers are fakes."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest
from books_fakes import make_epub3
from onmysayso_books import opds
from onmysayso_books.koreader_places import KoreaderPlaces
from onmysayso_books.opds import MAX_PAGES, OpdsSource
from onmysayso_books.mobi import read_book
from onmysayso_books.place import (
    HttpResponse,
    KoreaderSync,
    PlaceResponseError,
    PlaceUnreachableError,
    TextPlace,
    partial_md5,
    position_to_xpointer,
)
from onmysayso_books.settings import parse_books
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import MAX_CACHED_BOOKS, FolderSource, Library, SourceUnavailable, UnreadableBook

ROOT = "http://127.0.0.1:8083/api/v1/opds"
CHAPTERS = [("c1", "ch1.xhtml", "<h1>One</h1><p>" + " ".join(f"Bell {n} rang." for n in range(1, 11)) + "</p>"),
            ("c2", "ch2.xhtml", "<h1>Two</h1><p>" + " ".join(f"Tide {n} turned." for n in range(1, 11)) + "</p>")]
ACQUIRE = "http://opds-spec.org/acquisition"


def _feed(inner: str) -> bytes:
    return f'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">{inner}</feed>'.encode()


def _entry(number: int, title: str, author: str, href: str, kind: str = "application/epub+zip") -> str:
    return (f"<entry><id>urn:book:{number}</id><title>{title}</title><author><name>{author}</name></author>"
            f'<link rel="{ACQUIRE}" type="{kind}" href="{href}"/></entry>')


class Catalog:
    """One book, "The Harbor Bell", behind HTTP Basic auth. ``asked`` is every address requested."""

    def __init__(self, tmp_path: Path, *, search: bool = True) -> None:
        self.file = make_epub3(tmp_path / "server.epub", title="The Harbor Bell", author="A. Lantern", chapters=CHAPTERS, include_cover=False)
        self.asked: list[str] = []
        self.down = False
        entry = _entry(1, "The Harbor Bell", "A. Lantern", "/api/v1/opds/1/download")
        link = '<link rel="search" type="application/atom+xml" href="/api/v1/opds/search?q={searchTerms}"/>' if search else ""
        self.pages = {
            "/api/v1/opds": _feed(link + '<entry><title>All</title><link type="application/atom+xml;profile=opds-catalog" href="opds/all"/></entry>'),
            "/api/v1/opds/all": _feed(_entry(2, "Paper Moon", "B. Reed", "2/download", "application/pdf")
                                      + '<link rel="next" type="application/atom+xml" href="all?page=2"/>'),
            "/api/v1/opds/all?page=2": _feed(entry),
            "/api/v1/opds/search": _feed(entry),
        }

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        self.asked.append(url)
        parts = urllib.parse.urlsplit(url)
        assert method == "GET" and parts.hostname == "127.0.0.1"
        if self.down:
            raise OSError("down")
        if headers.get("Authorization") != "Basic " + base64.b64encode(b"catalog:pw").decode():
            return HttpResponse(401, b"")
        if parts.path.endswith("/download"):
            return HttpResponse(200, self.file.read_bytes())
        page = self.pages.get(parts.path + (f"?{parts.query}" if parts.path.endswith("all") and parts.query else ""))
        return HttpResponse(404, b"") if page is None else HttpResponse(200, page)


class Sync:
    """A KOReader sync server for one login."""

    def __init__(self, percentage: float | None = None, document: str = "", progress: str = "") -> None:
        self.places = {} if percentage is None else {document: {"percentage": percentage, "progress": progress, "timestamp": 1.0}}
        self.puts: list[float] = []

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        assert headers["x-auth-user"] == "device" and headers["x-auth-key"] == hashlib.md5(b"ko").hexdigest()
        if method == "PUT":
            sent = json.loads(body or b"{}")
            self.puts.append(sent["percentage"])
            self.places[sent["document"]] = sent
            return HttpResponse(200, b"{}")
        place = self.places.get(url.rsplit("/", 1)[1])
        return HttpResponse(404, b"") if place is None else HttpResponse(200, json.dumps(place).encode())


def _xpointer(path: Path, place: tuple[int, int]) -> str:
    chapter = read_book(path).active_chapters[place[0]]
    anchor = chapter.sentences[place[1]].anchor
    return position_to_xpointer(path, TextPlace(chapter.index, anchor.paragraph, anchor.char_start))[0]


def _library(tmp_path: Path, catalog: Catalog, sync: Sync | None = None, *, password: str = "pw") -> tuple[Library, OpdsSource]:
    source = OpdsSource(ROOT, "catalog", password, cache=tmp_path / "cache", places=EbookShelf(None, progress_path=tmp_path / "places.json"),
                        known=tmp_path / "opds.json", transport=catalog)
    koreader = None if sync is None else KoreaderPlaces(
        KoreaderSync("http://127.0.0.1:8083/api/koreader", "device", "ko", transport=sync), tmp_path / "ko.json")
    return Library([source], koreader=koreader), source


@pytest.mark.parametrize("search", [True, False])
def test_a_book_is_found_by_search_or_by_walking_the_catalog_and_read(tmp_path: Path, search: bool) -> None:
    catalog = Catalog(tmp_path, search=search)
    library, source = _library(tmp_path, catalog)
    assert library.books() == []  # OPDS cannot say what is being read
    [book] = library.find("harbor bell")
    assert book.title == "The Harbor Bell" and not book.started
    if not search:  # a book with only a PDF is there, and that it cannot be read is said
        [moon] = library.find("paper moon")
        assert not moon.readable
        with pytest.raises(UnreadableBook, match="no EPUB or MOBI"):
            library.fetch(moon.book_id)
    path, read, mark = library.open(book.book_id)
    assert path.stat().st_mode & 0o077 == 0 and read.active_chapters and mark.start == (0, 0)
    mark.save((1, 3), final=True)
    again, _ = _library(tmp_path, catalog)  # after a restart
    [reading] = again.reading()
    assert reading.title == "The Harbor Bell" and again.open(reading.book_id)[2].start == (1, 3)


def test_a_link_to_another_server_is_not_followed_and_pages_are_bounded(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path, search=False)
    away = ["http://elsewhere.example/book", "https://127.0.0.1:8083/book", "http://127.0.0.1:9/book", "//elsewhere.example/b"]
    catalog.pages["/api/v1/opds"] = _feed("".join(_entry(n, f"Away {n}", "X", href) for n, href in enumerate(away))
                                          + f'<link rel="next" href="{away[0]}" type="application/atom+xml"/>')
    library, source = _library(tmp_path, catalog)
    assert library.find("away") == [] and catalog.asked == [ROOT, ROOT]
    catalog.asked.clear()
    catalog.pages["/api/v1/opds/all"] = _feed('<link rel="next" type="application/atom+xml" href="all?page=2"/>')

    def endless(method: str, url: str, *rest: object) -> HttpResponse:
        n = len(catalog.asked)
        catalog.asked.append(url)
        return HttpResponse(200, _feed(f'<link rel="next" type="application/atom+xml" href="/p{n}"/>'))

    source._transport = endless  # type: ignore[assignment]
    library.find("anything")
    assert len(catalog.asked) <= MAX_PAGES + 2


@pytest.mark.parametrize("body", [
    b'<!DOCTYPE feed [<!ENTITY a "aaaa">]><feed xmlns="http://www.w3.org/2005/Atom">&a;</feed>',
    b"<feed", "<feed/>".encode("utf-16"), _feed(" " * 5_000_001),
])
def test_a_feed_that_is_not_plain_and_small_is_refused(tmp_path: Path, body: bytes) -> None:
    catalog = Catalog(tmp_path)
    catalog.pages["/api/v1/opds"] = body
    library, _ = _library(tmp_path, catalog)
    with pytest.raises(SourceUnavailable):
        library.find("bell")


def test_a_refused_login_and_a_file_that_is_no_epub_are_said(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    library, _ = _library(tmp_path, catalog, password="wrong")
    with pytest.raises(SourceUnavailable):
        library.find("bell")
    assert library.failed == ("the OPDS catalog (the login was refused)",)
    library, _ = _library(tmp_path, catalog)
    [book] = library.find("bell")
    catalog.file.write_bytes(b"<html>sign in</html>")
    with pytest.raises(Exception, match="EPUB"):
        library.fetch(book.book_id)
    with pytest.raises(UnreadableBook):
        library.fetch("opds-unknown")


def test_the_koreader_place_goes_first_and_is_never_moved_back(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    sync = Sync(0.6, partial_md5(catalog.file), _xpointer(catalog.file, (1, 1)))
    library, _ = _library(tmp_path, catalog, sync)
    [book] = library.find("harbor bell")
    assert book.in_progress and book.pct == pytest.approx(60.0)
    assert [b.title for b in library.reading()] == ["The Harbor Bell"]
    mark = library.open(book.book_id)[2]
    assert mark.start[0] == 1  # the second half
    mark.save((1, 9), final=True)
    assert len(sync.puts) == 1 and sync.puts[0] > 0.6
    sync.places[partial_md5(catalog.file)]["progress"] = _xpointer(catalog.file, (1, 10))  # another device read on meanwhile
    mark.save((1, 10), final=True)
    assert len(sync.puts) == 1


def test_reading_again_from_the_start_resumes_there_and_leaves_koreader_alone(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    sync = Sync(0.6, partial_md5(catalog.file))
    library, _ = _library(tmp_path, catalog, sync)
    [book] = library.find("harbor bell")
    mark = library.open(book.book_id, restart=True)[2]
    assert mark.start == (0, 0)
    mark.save((0, 4), final=True)
    assert sync.puts == [] and library.open(book.book_id)[2].start == (0, 4)


def test_a_sync_server_that_is_away_is_named(tmp_path: Path) -> None:
    def down(*_a: object) -> HttpResponse:
        raise OSError("down")

    library, _ = _library(tmp_path, Catalog(tmp_path), down)  # type: ignore[arg-type]
    library.find("harbor bell")
    assert library.failed == ("KOReader sync",)


def _parse(raw: dict) -> object:
    return parse_books(raw, environ={"A": "a", "B": "b"}, known=set(), here=None, places={})


def test_each_login_is_its_own_and_plain_http_stays_at_home() -> None:
    config = _parse({"opds": {"url": ROOT, "user": "catalog", "password_env": "A"},
                     "koreader": {"url": "http://127.0.0.1:8083/api/koreader", "user": "device", "password_env": "B"}})
    assert (config.opds.user, config.opds.password, config.koreader.user, config.koreader.password) == ("catalog", "a", "device", "b")  # type: ignore[attr-defined]
    assert "'a'" not in repr(config)
    assert _parse({"opds": {"url": ROOT}}).opds.user == ""  # type: ignore[attr-defined]
    for raw in ({"opds": {"url": "http://books.example.com/opds"}},
                {"opds": {"url": ROOT}, "koreader": {"url": ROOT}},
                {"opds": {"url": ROOT, "user": "x"}},
                {"opds": {"url": ROOT, "password": "literal"}}):
        with pytest.raises(ValueError):
            _parse(raw)


def test_the_section_with_every_book_is_walked_alone_and_the_walk_is_kept(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path, search=False)
    sections = "".join(f'<entry><title>{s}</title><link type="application/atom+xml;profile=opds-catalog" href="/api/v1/opds/{s}"/></entry>'
                       for s in ("recent", "authors", "catalog"))
    catalog.pages["/api/v1/opds"] = _feed(sections)
    catalog.pages["/api/v1/opds/catalog"] = _feed(_entry(1, "The Harbor Bell", "A. Lantern", "/api/v1/opds/1/download"))
    library, _ = _library(tmp_path, catalog)
    assert library.find("harbor bell") and library.find("harbor bell")
    assert catalog.asked == [ROOT, ROOT + "/catalog", ROOT]


@pytest.mark.parametrize("said", ["heaven and earth grocery store", "the heaven & earth grocery store", "Heaven and Earth Grocery Store"])
def test_a_title_written_with_a_sign_is_found_however_it_is_said(tmp_path: Path, said: str) -> None:
    catalog = Catalog(tmp_path)
    title = "The Heaven &amp; Earth Grocery Store"
    hit = _feed(_entry(3, title, "J. Harbour", "/api/v1/opds/3/download"))

    def search(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        parts = urllib.parse.urlsplit(url)
        if parts.path != "/api/v1/opds/search":
            return catalog(method, url, headers, body, timeout)
        terms = urllib.parse.parse_qs(parts.query)["q"][0].lower()  # a search that takes the words as they are written
        return HttpResponse(200, hit if terms in "the heaven & earth grocery store" else _feed(""))

    library, source = _library(tmp_path, catalog)
    source._transport = search
    assert [b.title for b in library.find(said)] == ["The Heaven & Earth Grocery Store"]


# What a server may answer for a book nobody has read, and what it may answer when something is wrong.
NO_PLACE = [{"document": "x", "percentage": None, "progress": None}, {"document": "x", "device": None, "timestamp": None}]
BROKEN = [{"percentage": "half"}, {"percentage": 7}]


@pytest.mark.parametrize("answer", [*NO_PLACE, *BROKEN])
def test_a_place_that_cannot_be_looked_up_never_stops_the_reading(tmp_path: Path, answer: dict) -> None:
    def sync(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        assert method == "GET" or answer in NO_PLACE
        return HttpResponse(200, json.dumps(answer).encode() if method == "GET" else b"{}")

    library, _ = _library(tmp_path, Catalog(tmp_path), sync)  # type: ignore[arg-type]
    [book] = library.find("harbor bell")
    assert not book.started and (library.failed == ()) is (answer in NO_PLACE)
    mark = library.open(book.book_id)[2]
    assert mark.start == (0, 0)
    mark.save((0, 5), final=True)
    assert library.open(book.book_id)[2].start == (0, 5)


@pytest.mark.parametrize(("theirs", "percentage", "written"), [
    ((1, 6), 0.40, False),  # further on in the book, though its page count says less than ours
    ((1, 4), 0.40, False),  # the same sentence: there may be more of it read than we know
    ((0, 2), 0.72, True),  # behind us, though its page count says a little more
    ((0, 2), 0.90, False),  # behind us, but its count is too far on to trust either
    (None, 0.10, False),  # a position that is not in this file
])
def test_the_koreader_place_is_compared_by_position_and_only_a_write_is_called_saved(
        tmp_path: Path, theirs: tuple[int, int] | None, percentage: float, written: bool) -> None:
    catalog = Catalog(tmp_path)
    digest = partial_md5(catalog.file)
    sync = Sync(0.1, digest, _xpointer(catalog.file, (0, 1)))
    library, _ = _library(tmp_path, catalog, sync)
    [book] = library.find("harbor bell")
    mark = library.open(book.book_id)[2]
    xpointer = "/body/DocFragment[40]/body/p/text().0" if theirs is None else _xpointer(catalog.file, theirs)
    sync.places[digest] = {"percentage": percentage, "progress": xpointer, "timestamp": 2.0}
    mark.save((1, 4), final=True)
    assert (bool(sync.puts), mark.saved) == (written, written)
    mark.save((1, 4), final=True)  # the place it now holds is its own: still saved, and not written again
    assert (len(sync.puts), mark.saved) == (int(written), written)


def test_a_bad_address_in_a_catalog_loses_neither_the_other_books_nor_the_other_sources(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    catalog.pages["/api/v1/opds/search"] = _feed(
        _entry(3, "The Harbor Bell Again", "X", "http://[bad/x.epub") + _entry(4, "The Harbor Bell Too", "X", "http://127.0.0.1:nan/x")
        + _entry(1, "The Harbor Bell", "A. Lantern", "/api/v1/opds/1/download"))
    library, _ = _library(tmp_path, catalog)
    assert [b.title for b in library.find("harbor bell")] == ["The Harbor Bell"] and library.failed == ()
    catalog.pages["/api/v1/opds"] = _feed('<link rel="search" type="application/opensearchdescription+xml" href="/api/v1/opds/desc"/>')
    catalog.pages["/api/v1/opds/desc"] = (b'<OpenSearchDescription><Url type="application/atom+xml" '
                                          b'template="http://[bad/{searchTerms}"/></OpenSearchDescription>')
    folder = tmp_path / "ebooks"
    folder.mkdir()
    make_epub3(folder / "a.epub", title="The Harbor Bell", author="A. Lantern", chapters=CHAPTERS, include_cover=False)
    source = library.sources[0]
    both = Library([source, FolderSource(EbookShelf(folder, progress_path=tmp_path / "dir.json"))])
    assert [b.book_id[:4] for b in both.find("harbor bell")] == ["dir-"] and both.failed == ("the OPDS catalog",)


def test_a_feed_with_nul_bytes_is_refused(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    catalog.pages["/api/v1/opds"] = ('<?xml version="1.0"?><!DOCTYPE feed [<!ENTITY a "aaaa">]>'
                                     '<feed xmlns="http://www.w3.org/2005/Atom">&a;</feed>').encode("utf-16-le")
    library, source = _library(tmp_path, catalog)
    with pytest.raises(PlaceResponseError):
        source.candidates("bell")


def test_reading_a_catalog_has_one_deadline_and_half_a_catalog_is_not_an_answer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(opds, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    catalog = Catalog(tmp_path, search=False)
    waits: list[float] = []

    def slow(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        waits.append(timeout)
        now[0] += 8.0
        return HttpResponse(200, _feed(f'<link rel="next" type="application/atom+xml" href="/p{len(waits)}"/>'))

    catalog_source = _library(tmp_path, catalog)[1]
    catalog_source._transport = slow  # type: ignore[assignment]
    with pytest.raises(PlaceUnreachableError):
        catalog_source.candidates("bell")
    assert waits == [10.0, 10.0, 10.0, pytest.approx(6.0)]


def test_the_file_being_read_is_neither_thrown_out_nor_replaced(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path)
    catalog.pages["/api/v1/opds/search"] = _feed("".join(
        _entry(n, f"Bell {n}", "A. Lantern", f"/api/v1/opds/{n}/download") for n in range(1, 10)))
    library, source = _library(tmp_path, catalog)
    books = source.candidates("bell")
    path = library.open(books[0].book_id)[0]
    os.utime(path, (1.0, 1.0))  # the oldest file there, and older than an hour
    before = len(catalog.asked)
    for book in books[1:]:
        source.fetch(book.book_id)
    assert path.is_file() and len(list(path.parent.iterdir())) == MAX_CACHED_BOOKS
    assert source.fetch(books[0].book_id) == path and len(catalog.asked) == before + len(books) - 1
    catalog.file.write_bytes(catalog.file.read_bytes() + b"changed")
    os.utime(path, (1.0, 1.0))
    assert source.fetch(books[0].book_id).read_bytes() != catalog.file.read_bytes()  # a look-up leaves what is being read
    assert library.open(books[0].book_id)[0].read_bytes() == catalog.file.read_bytes()  # the next opening looks again
