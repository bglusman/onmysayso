"""The three places books come from, and the one library over them. Made-up titles and authors only."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from books_fakes import make_epub3
from fake_booklore import FakeBooklore
from onmysayso_books.account import AccountShelf
from onmysayso_books.booklore import BookloreClient
from onmysayso_books.mobi import read_book
from onmysayso_books.place import PlaceResponseError
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import (
    MAX_CACHED_BOOKS,
    BookloreSource,
    CalibreSource,
    FolderSource,
    Library,
    SourceUnavailable,
    UnreadableBook,
)

CHAPTERS = [("c1", "ch1.xhtml", "<h1>One</h1><p>" + " ".join(f"Bell {n} rang." for n in range(1, 11)) + "</p>"),
            ("c2", "ch2.xhtml", "<h1>Two</h1><p>" + " ".join(f"Tide {n} turned." for n in range(1, 11)) + "</p>")]


def _book(path: Path, title: str, author: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return make_epub3(path, title=title, author=author, chapters=CHAPTERS, include_cover=False)


def _calibre(folder: Path, books: list[tuple[str, str, str, str]]) -> Path:
    """``books``: (title, author, folder inside the library, format)."""
    folder.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(folder / "metadata.db")
    con.executescript("CREATE TABLE books(id INTEGER PRIMARY KEY, uuid TEXT, title TEXT, path TEXT);"
                      "CREATE TABLE authors(id INTEGER PRIMARY KEY, name TEXT);"
                      "CREATE TABLE books_authors_link(id INTEGER PRIMARY KEY, book INTEGER, author INTEGER);"
                      "CREATE TABLE data(book INTEGER, format TEXT, name TEXT);")
    for n, (title, author, sub, fmt) in enumerate(books, 1):
        con.execute("INSERT INTO books VALUES (?, ?, ?, ?)", (n, f"uuid-{n}", title, sub))
        con.execute("INSERT INTO authors VALUES (?, ?)", (n, author))
        con.execute("INSERT INTO books_authors_link VALUES (?, ?, ?)", (n, n, n))
        con.execute("INSERT INTO data VALUES (?, ?, ?)", (n, fmt, "file"))
    con.commit()
    con.close()
    return folder


def _places(tmp_path: Path) -> EbookShelf:
    return EbookShelf(None, progress_path=tmp_path / "places.json")


def _booklore(tmp_path: Path, fake: FakeBooklore) -> BookloreSource:
    return BookloreSource(BookloreClient("http://127.0.0.1:6060", fake.user, fake.password, transport=fake), tmp_path / "cache")


def _dto(title: str, author: str, progress: dict | None = None, fmt: str = "EPUB") -> dict:
    out = {"metadata": {"title": title, "authors": [author]}, "primaryFile": {"id": 7, "bookType": fmt}}
    if progress is not None:
        out |= {"epubProgress": progress, "lastReadTime": "2026-12-01T10:00:00Z"}
    return out


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_calibre_lists_epub_books_reads_them_and_never_writes_into_the_library(tmp_path: Path) -> None:
    library = _calibre(tmp_path / "calibre", [("The Harbor Bell", "A. Lantern", "A/Bell (1)", "EPUB"),
                                              ("Paper Moon", "B. Reed", "B/Moon (2)", "PDF")])
    _book(library / "A/Bell (1)/file.epub", "The Harbor Bell", "A. Lantern")
    _book(library / "B/Moon (2)/file.epub", "Paper Moon", "B. Reed")  # lies there, but Calibre lists only its PDF
    assert [b.title for b in CalibreSource(library, _places(tmp_path)).books()] == ["The Harbor Bell"]
    before = {p.relative_to(library): _digest(p) for p in library.rglob("*") if p.is_file()}
    source = CalibreSource(library, _places(tmp_path))
    (found,) = source.find("the harbor bell")
    assert (found.title, found.author, found.in_progress) == ("The Harbor Bell", "A. Lantern", False)
    path, _book_read, mark = Library([source]).open(found.book_id)
    assert path == library / "A/Bell (1)/file.epub" and mark.start == (0, 0)
    mark.save((1, 3), final=True)
    assert [b.title for b in source.reading()] == ["The Harbor Bell"]
    assert CalibreSource(library, _places(tmp_path)).place(found.book_id, path, _book_read).start == (1, 3)
    assert {p.relative_to(library): _digest(p) for p in library.rglob("*") if p.is_file()} == before


def test_calibre_takes_nothing_from_outside_its_folder(tmp_path: Path) -> None:
    library = _calibre(tmp_path / "calibre", [("Dotted", "A", "../outside", "EPUB"), ("Linked", "B", "B/Linked", "EPUB"),
                                              ("Inside", "C", "C/Inside", "EPUB")])
    outside = _book(tmp_path / "outside" / "file.epub", "Elsewhere", "X")
    (library / "B/Linked").mkdir(parents=True)
    (library / "B/Linked/file.epub").symlink_to(outside)
    inside_file = _book(library / "C/Inside/file.epub", "Inside", "C")
    source = CalibreSource(library, _places(tmp_path))
    (only,) = source.books()
    assert only.title == "Inside" and source.fetch(only.book_id) == inside_file
    inside_file.unlink()
    inside_file.symlink_to(outside)  # swapped after it was listed
    with pytest.raises(UnreadableBook):
        source.fetch(only.book_id)


def test_a_database_that_is_a_link_out_of_the_library_is_not_opened(tmp_path: Path) -> None:
    other = _calibre(tmp_path / "other", [])
    (tmp_path / "calibre").mkdir()
    (tmp_path / "calibre" / "metadata.db").symlink_to(other / "metadata.db")
    with pytest.raises(SourceUnavailable):
        CalibreSource(tmp_path / "calibre", _places(tmp_path)).books()


def test_the_folder_takes_nothing_through_a_link_that_leads_out(tmp_path: Path) -> None:
    folder = tmp_path / "ebooks"
    inside_file = _book(folder / "kept.epub", "Kept", "A")
    outside = _book(tmp_path / "private" / "secret.epub", "Secret", "B")
    (folder / "file-link.epub").symlink_to(outside)
    (folder / "dir-link").symlink_to(outside.parent, target_is_directory=True)
    source = FolderSource(EbookShelf(folder, progress_path=tmp_path / "p.json"))
    (only,) = source.books()
    assert only.title == "Kept" and source.fetch(only.book_id) == inside_file
    inside_file.unlink()
    inside_file.symlink_to(outside)
    with pytest.raises(UnreadableBook):
        source.fetch(only.book_id)


def test_the_folder_shares_its_places_with_the_speaker_tool(tmp_path: Path) -> None:
    folder = tmp_path / "ebooks"
    _book(folder / "a.epub", "The Harbor Bell", "A. Lantern")
    shelf = EbookShelf(folder, progress_path=tmp_path / "p.json")
    source = FolderSource(shelf)
    assert source.reading() == []
    shelf.save_progress(shelf.list_books()[0].item_id, chapter_index=1, sentence_index=2)
    (book,) = source.reading()
    path, read, mark = Library([source]).open(book.book_id)
    assert mark.start == (1, 2)
    mark.save((0, 1), final=True)  # gone back: the saved place stays
    assert shelf.get_progress(shelf.list_books()[0].item_id)["chapter_index"] == 1
    again = source.place(book.book_id, path, read, restart=True)
    assert again.start == (0, 0)
    again.save((0, 1), final=True)  # asked to start again: the place moves with it
    assert shelf.get_progress(shelf.list_books()[0].item_id)["chapter_index"] == 0


def test_one_book_in_two_sources_is_offered_once_the_one_being_read_first(tmp_path: Path) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("The Harbor Bell", "A. Lantern"))
    folder = tmp_path / "ebooks"
    _book(folder / "a.epub", "The Harbor Bell", "A. Lantern")
    shelf = EbookShelf(folder, progress_path=tmp_path / "p.json")
    library = Library([_booklore(tmp_path, fake), FolderSource(shelf)])
    (found,) = library.find("harbor bell")
    assert found.book_id == "bl-1"  # neither is being read: the first source's
    shelf.save_progress(shelf.list_books()[0].item_id, chapter_index=1)
    (found,) = library.find("harbor bell")
    assert found.book_id.startswith("dir-") and found.in_progress and library.reading() == [found]


def test_a_source_that_does_not_answer_is_named_and_never_counted_as_empty(tmp_path: Path) -> None:
    def down(*_: object) -> object:
        raise ConnectionRefusedError("no server")

    booklore = BookloreSource(BookloreClient("http://127.0.0.1:6060", "reader", "x", transport=down), tmp_path / "cache")  # type: ignore[arg-type]
    with pytest.raises(SourceUnavailable):
        Library([booklore]).find("anything")
    folder = tmp_path / "ebooks"
    _book(folder / "a.epub", "The Harbor Bell", "A. Lantern")
    library = Library([booklore, FolderSource(EbookShelf(folder, progress_path=tmp_path / "p.json"))])
    assert [b.title for b in library.find("harbor bell")] == ["The Harbor Bell"] and library.failed == ("Booklore",)


def test_a_booklore_file_is_private_and_only_the_last_few_are_kept(tmp_path: Path) -> None:
    fake = FakeBooklore()
    content = _book(tmp_path / "src.epub", "A Book", "A").read_bytes()
    for n in range(1, MAX_CACHED_BOOKS + 4):
        fake.add_book(str(n), _dto(f"Book {n}", "A"), content)
    source = _booklore(tmp_path, fake)
    for n in range(1, MAX_CACHED_BOOKS + 4):
        path = source.fetch(f"bl-{n}")
    assert path.exists() and path.stat().st_mode & 0o777 == 0o600 and (tmp_path / "cache").stat().st_mode & 0o077 == 0
    assert len(list((tmp_path / "cache").iterdir())) == MAX_CACHED_BOOKS


def test_a_booklore_book_that_is_no_epub_or_mobi_says_so(tmp_path: Path) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("Paper Moon", "B. Reed", fmt="PDF"))
    source = _booklore(tmp_path, fake)
    assert source.books()[0].readable is False
    with pytest.raises(UnreadableBook, match="not an EPUB or MOBI"):
        source.fetch("bl-1")


def test_a_place_known_only_by_percentage_is_written_only_once_it_is_passed(tmp_path: Path) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("The Harbor Bell", "A. Lantern", {"cfi": "", "percentage": 50.0}),
                  _book(tmp_path / "src.epub", "The Harbor Bell", "A. Lantern").read_bytes())
    _path, book, mark = Library([_booklore(tmp_path, fake)]).open("bl-1")
    flat = [(c, s) for c, ch in enumerate(book.active_chapters) for s in range(len(ch.sentences))]
    start = flat.index(mark.start)
    assert book.active_chapters[mark.start[0]].sentences[mark.start[1]].pct_start <= 50.0
    for place in flat[start:]:
        mark.save(place, final=True)
        written = fake.books["1"]["epubProgress"]["percentage"]
        assert written >= 50.0, place
    assert fake.books["1"]["epubProgress"]["percentage"] > 60.0 and fake.books["1"]["epubProgress"]["cfi"]


def test_a_booklore_place_that_cannot_be_read_is_an_error_and_from_the_start_writes_nothing_over_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("The Harbor Bell", "A. Lantern", {"percentage": 50.0, "cfi": ""}),
                  _book(tmp_path / "a.epub", "The Harbor Bell", "A. Lantern").read_bytes())
    source = _booklore(tmp_path, fake)
    path = source.fetch("bl-1")

    def broken(_id: str) -> None:
        raise PlaceResponseError("invalid percentage")

    monkeypatch.setattr(source.client, "get_progress", broken)
    with pytest.raises(PlaceResponseError):  # not started somewhere guessed
        source.place("bl-1", path, read_book(path))
    mark = source.place("bl-1", path, read_book(path), restart=True)
    mark.save((1, 3), final=True)
    assert mark.start == (0, 0) and mark.saved is False


def _damaged(path: Path) -> Path:
    path.write_bytes(b"PK\x03\x04garbage")
    return path


def _protected(path: Path) -> Path:
    _book(path, "The Harbor Bell", "A. Lantern")
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("META-INF/encryption.xml", '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                   'xmlns:e="http://www.w3.org/2001/04/xmlenc#"><e:EncryptedData><e:EncryptionMethod '
                   'Algorithm="http://www.w3.org/2001/04/xmlenc#aes256-cbc"/><e:CipherData><e:CipherReference '
                   'URI="OEBPS/ch1.xhtml"/></e:CipherData></e:EncryptedData></encryption>')
    return path


def _deflate_garbage(path: Path) -> Path:
    """A good directory over compressed data that is not: what fails is nothing the reader names."""
    _book(path, "The Harbor Bell", "A. Lantern")
    with zipfile.ZipFile(path) as z:
        info = next(i for i in z.infolist() if i.compress_type == zipfile.ZIP_DEFLATED)
    data = bytearray(path.read_bytes())
    start = info.header_offset + 30 + len(info.filename) + len(info.extra)
    data[start:start + info.compress_size] = b"\xff" * info.compress_size
    path.write_bytes(bytes(data))
    return path


@pytest.mark.parametrize(("spoil", "said"), [
    (_damaged, "damaged"), (_protected, "copy-protected"), (_deflate_garbage, "damaged|couldn't open"),
])
def test_a_file_that_cannot_be_read_is_told_in_words(tmp_path: Path, spoil: Callable[[Path], Path], said: str) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("The Harbor Bell", "A. Lantern"), spoil(tmp_path / "a.epub").read_bytes())
    shelf = AccountShelf(Library([_booklore(tmp_path, fake)]))
    assert re.search(said, shelf.prepare("bl-1", "The Harbor Bell", "A. Lantern"))
    assert shelf.get("bl-1") is None


def test_a_booklore_place_that_cannot_be_read_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeBooklore()
    fake.add_book("1", _dto("The Harbor Bell", "A. Lantern"), _book(tmp_path / "a.epub", "The Harbor Bell", "A. Lantern").read_bytes())
    source = _booklore(tmp_path, fake)

    def broken(_id: str) -> None:
        raise PlaceResponseError("invalid percentage")

    monkeypatch.setattr(source.client, "get_progress", broken)
    said = AccountShelf(Library([source])).prepare("bl-1", "The Harbor Bell", "A. Lantern")
    assert "reading place is kept" in said
