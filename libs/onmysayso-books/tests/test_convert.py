"""A book the reader here cannot unpack, read from a converted copy. The converter is a made-up script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from books_fakes import make_epub3
from onmysayso_books.convert import Converter
from onmysayso_books.koreader_places import KoreaderPlaces
from onmysayso_books.mobi import MobiDrmError, MobiError
from onmysayso_books.place import HttpResponse, KoreaderSync, partial_md5
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import BookSource, Library, ShelfBook, UnreadableBook
from fake_booklore import make_mobi

CHAPTERS = [("c1", "ch1.xhtml", "<h1>One</h1><p>" + " ".join(f"Bell {n} rang." for n in range(1, 31)) + "</p>")]


class One(BookSource):
    name = "one"

    def __init__(self, file: Path) -> None:
        self.file = file

    def owns(self, book_id: str) -> bool:
        return True

    def books(self) -> list[ShelfBook]:
        return [ShelfBook("x-1", "The Harbor Bell")]

    def fetch(self, book_id: str) -> Path:
        return self.file


def _converter(tmp_path: Path, body: str, **kwargs: object) -> Converter:
    epub = make_epub3(tmp_path / "made.epub", title="The Harbor Bell", author="A. Lantern", chapters=CHAPTERS, include_cover=False)
    script = tmp_path / "convert.py"
    script.write_text(f"import shutil, sys, time, pathlib\nMADE = {str(epub)!r}\n{body}\n")
    return Converter(tmp_path / "converted", [sys.executable, str(script)], **kwargs)  # type: ignore[arg-type]


def _book(tmp_path: Path, **mobi: object) -> Path:
    return make_mobi(tmp_path / "book.mobi", "<html><body><p>Bell rang.</p></body></html>", **mobi)  # type: ignore[arg-type]


def _library(tmp_path: Path, path: Path, converter: Converter, koreader: KoreaderPlaces | None = None) -> Library:
    return Library([One(path)], converter=converter, places=EbookShelf(None, progress_path=tmp_path / "places.json"), koreader=koreader)


def test_a_huffman_book_is_read_from_a_private_copy_and_keeps_its_place(tmp_path: Path) -> None:
    path = _book(tmp_path, compression_override=17480)
    before = path.read_bytes()
    library = _library(tmp_path, path, _converter(tmp_path, "shutil.copy(MADE, sys.argv[2])"))
    made, book, mark = library.open("x-1")
    assert made.parent == tmp_path / "converted" and made.stat().st_mode & 0o077 == 0 and path.read_bytes() == before
    assert book.active_chapters and mark.start == (0, 0)
    mark.save((0, 7), final=True)
    assert library.open("x-1")[2].start == (0, 7)
    assert [p.name for p in (tmp_path / "converted").iterdir()] == [made.name]  # the working copies are gone


def test_the_koreader_percentage_of_the_original_is_followed_and_not_written(tmp_path: Path) -> None:
    path = _book(tmp_path, compression_override=17480)
    asked: list[str] = []

    def sync(method: str, url: str, *_a: object) -> HttpResponse:
        assert method == "GET"
        asked.append(url.rsplit("/", 1)[1])
        return HttpResponse(200, json.dumps({"percentage": 0.5, "progress": "/body/x"}).encode())

    koreader = KoreaderPlaces(KoreaderSync("http://127.0.0.1:9", "device", "ko", transport=sync), tmp_path / "ko.json")
    mark = _library(tmp_path, path, _converter(tmp_path, "shutil.copy(MADE, sys.argv[2])"), koreader).open("x-1")[2]
    assert 5 < mark.start[1] < 20
    mark.save((0, 25), final=True)
    assert set(asked) == {partial_md5(path)}  # the file the device has, not the copy


@pytest.mark.parametrize(("body", "said"), [
    ("sys.exit(1)", "could not be converted"), ("pass", "could not be converted"), ("time.sleep(30)", "took too long"),
])
def test_a_conversion_that_fails_is_said(tmp_path: Path, body: str, said: str) -> None:
    library = _library(tmp_path, _book(tmp_path, compression_override=17480), _converter(tmp_path, body, timeout=2.0))
    with pytest.raises(UnreadableBook, match=said):
        library.open("x-1")


def test_without_a_converter_it_says_so_and_a_protected_book_never_reaches_one(tmp_path: Path) -> None:
    library = _library(tmp_path, _book(tmp_path, compression_override=17480), Converter(tmp_path / "converted", []))
    with pytest.raises(UnreadableBook, match="Calibre"):
        library.open("x-1")
    ran = tmp_path / "ran"
    converter = _converter(tmp_path, f"pathlib.Path({str(ran)!r}).touch()")
    for compression in (2, 17480):
        with pytest.raises(UnreadableBook, match="copy-protected"):
            _library(tmp_path, _book(tmp_path, encryption_type=2, compression_override=compression), converter).open("x-1")
    assert not ran.exists()
    assert issubclass(MobiDrmError, MobiError)


@pytest.mark.parametrize(("theirs", "own", "start"), [
    (0.2, (0, 20), (0, 20)),  # listened further than the device read: never gone back on
    (0.9, (0, 3), None),  # the device read on
])
def test_a_converted_book_starts_at_the_later_of_its_two_places(
        tmp_path: Path, theirs: float, own: tuple[int, int], start: tuple[int, int] | None) -> None:
    path = _book(tmp_path, compression_override=17480)

    def sync(*_a: object) -> HttpResponse:
        return HttpResponse(200, json.dumps({"percentage": theirs, "progress": "/body/x"}).encode())

    converter = _converter(tmp_path, "shutil.copy(MADE, sys.argv[2])")
    _library(tmp_path, path, converter).open("x-1")[2].save(own, final=True)
    koreader = KoreaderPlaces(KoreaderSync("http://127.0.0.1:9", "device", "ko", transport=sync), tmp_path / "ko.json")
    library = _library(tmp_path, path, converter, koreader)
    mark = library.open("x-1")[2]
    assert mark.start == start if start else mark.start[1] > 15
    mark.save((0, mark.start[1] - 1), final=True)  # gone back within this reading
    assert library.open("x-1")[2].start >= max(own, mark.start)
