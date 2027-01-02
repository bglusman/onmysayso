"""Where the owner's books come from, behind one interface: Booklore, an OPDS catalog (``opds``), a Calibre library, a plain
folder of EPUB files.

A ``BookSource`` lists its books (``books``, from which ``find`` and ``reading`` follow), hands out the file of one (``fetch``)
and keeps the place in it (``place`` returns a ``Bookmark``: where to start, and saving what was heard). A place is
``(chapter, sentence)``, counted in the chapters that are read aloud. Booklore keeps its own places; the other two have none,
so SaySo keeps them in a private file. No source writes into a library, and a saved place is never moved back unless the
reading was asked to start again.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
import urllib.parse
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from onmysayso_books.booklore import BookloreClient, ReadingSession, _norm_text, match_books, resolve_book_place
from onmysayso_books.convert import ConversionError, Converter
from onmysayso_books.epub import Book, EpubDrmError, EpubError, Sentence
from onmysayso_books.mobi import MobiDrmError, MobiError, read_book
from onmysayso_books.place import PlaceAuthError, PlaceError, TextPlace
from onmysayso_books.shelf import EbookShelf, inside
from onmysayso_books.where import INEXACT_REWIND_SENTENCES

log = logging.getLogger(__name__)

Place = tuple[int, int]  # (chapter, sentence) of the chapters that are read aloud

_BOOKLORE_FORMATS = ("epub", "mobi", "azw3", "azw", "prc")
MAX_CACHED_BOOKS = 5
MAX_CALIBRE_BOOKS = 100_000
MAX_LOOKED_UP = 3  # how many matches have their file fetched to ask KOReader for a place
DAMAGED = "That book's file is damaged, so I can't read it aloud."


class SourceUnavailable(RuntimeError):
    """A source did not answer: nothing is known about what it holds."""


class UnreadableBook(ValueError):
    """The book is there, but not as a file that can be read aloud."""


@dataclass(frozen=True)
class ShelfBook:
    book_id: str  # says which source: bl-, cal-, dir-
    title: str
    author: str = ""
    last_read_at: float | None = None
    pct: float = 0.0
    started: bool = False
    finished: bool = False
    readable: bool = True

    @property
    def latest_read_at(self) -> float | None:  # what ``match_books`` orders by
        return self.last_read_at

    @property
    def in_progress(self) -> bool:
        return self.started and not self.finished


def keep_last(folder: Path, newest: Path, count: int, held: Sequence[Path] = ()) -> None:
    """Remove all but ``newest``, the ``held`` files (opened for reading) and the latest others, ``count`` in all."""
    others = sorted((p for p in folder.iterdir() if p.is_file() and p != newest and p not in held),
                    key=lambda p: p.stat().st_mtime)
    for old in others[: max(0, len(others) - max(0, count - 1 - len(held)))]:
        old.unlink(missing_ok=True)


def _sentence(book: Book, place: Place) -> Sentence:
    return book.active_chapters[place[0]].sentences[place[1]]


def place_of(book: Book, chapter_index: int, paragraph: int, char: int) -> Place:
    """The sentence that holds this position; a skipped chapter counts as the beginning of the next one that is read."""
    chapters = book.active_chapters
    for number, chapter in enumerate(chapters):
        if chapter.index > chapter_index:
            return number, 0
        if chapter.index == chapter_index:
            at = [i for i, s in enumerate(chapter.sentences) if (s.anchor.paragraph, s.anchor.char_start) <= (paragraph, char)]
            return number, max(at, default=0)
    return max(0, len(chapters) - 1), 0


def place_at(book: Book, percent: float) -> Place:
    """The sentence a few before the one at this percentage: a percentage says only about where."""
    places = [(c, s) for c, chapter in enumerate(book.active_chapters) for s in range(len(chapter.sentences))]
    at = next((i for i, (c, s) in enumerate(places) if book.active_chapters[c].sentences[s].pct_end >= percent), len(places) - 1)
    return places[max(0, at - INEXACT_REWIND_SENTENCES)]


class Bookmark:
    """The place in one opened book. ``write`` saves; behind ``floor`` nothing is written."""

    def __init__(self, start: Place, write: Callable[[Place, bool, bool, bool], bool | None], *, restart: bool) -> None:
        self.start: Place = (0, 0) if restart else start
        self._floor: Place | None = None if restart else start
        self._write = write  # (place, final, finished, restarting) -> saved, None when it was not time to write yet
        self.saved: bool | None = None

    def save_at(self, place: Place, final: bool, finished: bool, restarting: bool) -> bool | None:
        """``write``, for a second bookmark that starts elsewhere."""
        return self._write(place, final, finished, restarting)

    def save(self, place: Place, *, final: bool = False, finished: bool = False) -> None:
        if self._floor is not None and place < self._floor:
            return  # gone back in the book: the saved place stays where it was
        restarting = self._floor is None
        try:
            saved = self._write(place, final, finished, restarting)
        except (PlaceError, OSError, ValueError) as exc:
            log.warning("could not save the reading place: %s", type(exc).__name__)
            self.saved = False
            return
        if saved is not None:
            self.saved = saved
            if saved:
                self._floor = place


class BookSource:
    name = ""  # as it is said: "I couldn't reach <name>"
    held: tuple[Path, ...] = ()  # the files opened for reading last: a download folder keeps them

    def opening(self, book_id: str) -> None:
        """The book is about to be opened again: a source that looks for a changed file may do so now."""

    def hold(self, path: Path) -> None:
        self.held = (*(p for p in self.held if p != path), path)[-(MAX_CACHED_BOOKS - 2):]

    def books(self) -> list[ShelfBook]:
        raise NotImplementedError

    def find(self, query: str) -> list[ShelfBook]:
        return match_books(self.books(), query)  # type: ignore[arg-type,return-value]

    def reading(self) -> list[ShelfBook]:
        return sorted((b for b in self.books() if b.in_progress), key=lambda b: b.last_read_at or 0.0, reverse=True)

    def candidates(self, query: str) -> list[ShelfBook]:
        """The books ``query`` is matched against; a source that can search returns fewer than all of them."""
        return self.books()

    def percent(self, book_id: str) -> float | None:
        """How far this source itself says the book was read, 0..100, for a copy its own places do not fit."""
        return None

    def remember(self, book_id: str) -> None:
        """A book was opened or has a known place: a source that cannot list what is being read keeps note of it."""

    def owns(self, book_id: str) -> bool:
        raise NotImplementedError

    def fetch(self, book_id: str) -> Path:
        raise NotImplementedError

    def place(self, book_id: str, path: Path, book: Book, *, restart: bool = False) -> Bookmark:
        raise NotImplementedError


class BookloreSource(BookSource):
    """One Booklore account. Books are downloaded into a private folder that keeps only the last few."""

    name = "Booklore"

    def __init__(self, client: BookloreClient, cache: Path) -> None:
        self.client, self.cache = client, cache

    def owns(self, book_id: str) -> bool:
        return book_id.startswith("bl-")

    def books(self) -> list[ShelfBook]:
        out = []
        for record in self.client.list_books():
            progress = record.progress
            read = [p for p in (progress.epub_percentage, progress.koreader_percentage) if p is not None]
            out.append(ShelfBook(
                f"bl-{record.book_id}", record.title, record.author, last_read_at=record.latest_read_at, pct=max(read, default=0.0),
                started=progress.has_any, finished=progress.finished,
                readable=not record.formats or record.formats[0] in _BOOKLORE_FORMATS))
        return out

    def fetch(self, book_id: str) -> Path:
        number = book_id.removeprefix("bl-")
        record = self.client.get_book(number)
        fmt = record.formats[0] if record.formats else ""
        if fmt not in _BOOKLORE_FORMATS:
            raise UnreadableBook(f"{record.title} is not an EPUB or MOBI file, so I can't read it aloud")
        path = self.client.fetch(number, self.cache / f"{number}.{fmt}")
        keep_last(self.cache, path, MAX_CACHED_BOOKS, self.held)
        return path

    def percent(self, book_id: str) -> float | None:
        progress = self.client.get_progress(book_id.removeprefix("bl-"))
        read = [p for p in (progress.epub_percentage, progress.koreader_percentage) if p is not None]
        return max(read, default=None)

    def place(self, book_id: str, path: Path, book: Book, *, restart: bool = False) -> Bookmark:
        number = book_id.removeprefix("bl-")
        try:
            progress = self.client.get_progress(number)
        except PlaceError as exc:
            if not restart:  # where to go on is not known, and starting anywhere else would be a guess: it is said
                raise
            log.warning("could not look up the reading place: %s", type(exc).__name__)
            return Bookmark((0, 0), lambda *_a: False, restart=False)  # and nothing is saved over what was not seen
        resolved = resolve_book_place(path, progress)
        session = ReadingSession(self.client, number, path, resolved, started_at=time.time())
        here = resolved.place
        start = place_of(book, here.chapter_index, here.paragraph, here.char) if resolved.has_progress else (0, 0)
        # Known only by percentage, reading starts a little before it: nothing is written until it is passed.
        known = max((p for p in (progress.epub_percentage, progress.koreader_percentage) if p is not None), default=0.0)

        def write(place: Place, final: bool, finished: bool, restarting: bool) -> bool | None:
            sentence = _sentence(book, place)
            ours = TextPlace(chapter_index=book.active_chapters[place[0]].index, paragraph=sentence.anchor.paragraph,
                             char=sentence.anchor.char_start, sentence_id=sentence.id,
                             pct=100.0 if finished else sentence.pct_start)
            if not here.exact and not restarting and not finished and ours.pct <= known:
                return None
            # Booklore's own place may be known only by percentage; writing further than that is not going back.
            forward = not here.exact and (finished or ours.pct > known)
            if final:
                outcome = session.on_pause(ours, time.time(), allow_back=restarting or forward)
            else:
                periodic = session.on_progress(ours, time.time())
                if periodic is None:
                    return None
                outcome = periodic
            return session.conflict is None and (outcome.verified or not outcome.written)

        return Bookmark(start, write, restart=restart)


class OwnPlaces(BookSource):
    """A source that keeps no reading places: SaySo's own private file does."""

    def __init__(self, places: EbookShelf) -> None:
        self.places = places

    def _key(self, book_id: str) -> str:
        return book_id

    def _described(self, book_id: str, title: str, author: str) -> ShelfBook:
        saved = self.places.get_progress(self._key(book_id))
        return ShelfBook(book_id, title, author, last_read_at=saved.get("at"), pct=float(saved.get("pct") or 0.0),
                         started=bool(saved), finished=bool(saved.get("finished")))

    def place(self, book_id: str, path: Path, book: Book, *, restart: bool = False) -> Bookmark:
        key = self._key(book_id)
        saved = self.places.get_progress(key)
        chapters = book.active_chapters
        chapter = min(max(0, int(saved.get("chapter_index", 0))), max(0, len(chapters) - 1))
        sentence = int(saved.get("sentence_index", 0))
        sentence = sentence if chapters and 0 <= sentence < len(chapters[chapter].sentences) else 0

        def write(place: Place, final: bool, finished: bool, restarting: bool) -> bool:
            self.places.save_progress(key, chapter_index=place[0], sentence_index=place[1], total_chapters=len(book.active_chapters),
                                      pct=100.0 if finished else _sentence(book, place).pct_start, finished=finished)
            return True

        return Bookmark((chapter, sentence), write, restart=restart)


class FolderSource(OwnPlaces):
    """A plain folder of EPUB files (``media.ebooks.folder``), with the places the speaker tool keeps for the same folder."""

    name = "the ebook folder"

    def __init__(self, shelf: EbookShelf) -> None:
        super().__init__(shelf)

    def owns(self, book_id: str) -> bool:
        return book_id.startswith("dir-")

    def _key(self, book_id: str) -> str:
        return "eb-" + book_id.removeprefix("dir-")

    def books(self) -> list[ShelfBook]:
        if self.places.root is None or not self.places.root.is_dir():
            raise SourceUnavailable("the ebook folder is not there")
        return [self._described("dir-" + e.item_id.removeprefix("eb-"), e.title, e.author)
                for e in self.places.list_books()]

    def fetch(self, book_id: str) -> Path:
        entry = self.places.get(self._key(book_id))
        if entry is None or self.places.root is None or not inside(self.places.root, entry.path):
            raise UnreadableBook("that book is no longer in the folder")
        return entry.path


class CalibreSource(OwnPlaces):
    """A Calibre library folder: ``metadata.db`` opened read-only, books that have an EPUB."""

    name = "the Calibre library"

    def __init__(self, folder: Path, places: EbookShelf) -> None:
        super().__init__(places)
        self.folder = folder
        self._files: dict[str, Path] = {}

    def owns(self, book_id: str) -> bool:
        return book_id.startswith("cal-")

    def _rows(self) -> tuple[list[tuple[int, str, str, str, str]], list[tuple[int, str]]]:
        database = self.folder / "metadata.db"
        if not inside(self.folder, database):
            raise SourceUnavailable("there is no metadata.db in the Calibre library folder")
        con = sqlite3.connect(f"file:{urllib.parse.quote(str(database.resolve()))}?mode=ro", uri=True, timeout=2.0)
        try:
            books = con.execute("SELECT b.id, b.uuid, b.title, b.path, d.name FROM books b JOIN data d ON d.book = b.id "
                                "WHERE upper(d.format) = 'EPUB' LIMIT ?", (MAX_CALIBRE_BOOKS,)).fetchall()
            authors = con.execute("SELECT l.book, a.name FROM books_authors_link l JOIN authors a ON a.id = l.author "
                                  "ORDER BY l.id").fetchall()
        finally:
            con.close()
        return books, authors

    def books(self) -> list[ShelfBook]:
        rows, author_rows = self._rows()
        authors: dict[int, list[str]] = {}
        for number, name in author_rows:
            authors.setdefault(number, []).append(str(name).replace("|", ","))
        out: list[ShelfBook] = []
        files: dict[str, Path] = {}
        for number, uuid, title, folder, name in rows:
            path = self.folder / str(folder) / f"{name}.epub"
            if not title or not inside(self.folder, path):
                continue
            book_id = "cal-" + hashlib.sha256(str(uuid or number).encode()).hexdigest()[:12]
            files[book_id] = path
            out.append(self._described(book_id, str(title), ", ".join(authors.get(number, []))))
        self._files = files
        return out

    def fetch(self, book_id: str) -> Path:
        if book_id not in self._files:
            self.books()
        path = self._files.get(book_id)
        if path is None or not inside(self.folder, path):
            raise UnreadableBook("that book is no longer in the Calibre library")
        return path


def _same_book(book: ShelfBook) -> tuple[str, frozenset[str]]:
    title = re.sub(r"^(?:the|a|an) ", "", _norm_text(book.title))
    return title, frozenset(_norm_text(book.author).split())


class Library:
    """Several sources as one. A book held by two is offered once: the copy that is being read, else the first source's.
    ``koreader`` (``koreader_places.KoreaderPlaces``) is the place that goes before every source's own. ``failed`` names
    what did not answer the last time it was asked."""

    def __init__(self, sources: Sequence[BookSource], *, koreader: Any = None, converter: Converter | None = None,
                 places: EbookShelf | None = None) -> None:
        """``converter`` and ``places``: for a book that is read from a converted copy, whose place SaySo keeps."""
        self.sources = tuple(sources)
        self.koreader = koreader
        self.converter, self.places = converter, places
        self.failed: tuple[str, ...] = ()

    def _gather(self, ask: Callable[[BookSource], list[ShelfBook]]) -> list[ShelfBook]:
        chosen: dict[tuple[str, frozenset[str]], ShelfBook] = {}
        failed = []
        known = self.koreader.known_places() if self.koreader is not None else {}
        for source in self.sources:
            try:
                found = ask(source)
            except (PlaceError, SourceUnavailable, OSError, sqlite3.Error, ValueError) as exc:  # the others are still asked
                log.warning("books: %s did not answer: %s", source.name, type(exc).__name__)
                failed.append(source.name + (" (the login was refused)" if isinstance(exc, PlaceAuthError) else ""))
                continue
            for book in found:
                if seen := known.get(book.book_id):
                    book = _placed(book, seen)
                held = chosen.get(_same_book(book))
                if held is None or _better(book) > _better(held):
                    chosen[_same_book(book)] = book
        self.failed = tuple(failed)
        if failed and not chosen:
            raise SourceUnavailable(" and ".join(failed))
        return list(chosen.values())

    def books(self) -> list[ShelfBook]:
        return self._gather(lambda source: source.books())

    def find(self, query: str, *, look_up: bool = True) -> list[ShelfBook]:
        """``look_up``: fetch the file of a few matches to ask KOReader where they are; off, nothing is downloaded."""
        found: list[ShelfBook] = match_books(self._gather(lambda source: source.candidates(query)), query)  # type: ignore[arg-type,assignment]
        if look_up and self.koreader is not None and len(found) <= MAX_LOOKED_UP:
            found = [self._look_up(book) for book in found]
        return found

    def _look_up(self, book: ShelfBook) -> ShelfBook:
        """With the KOReader place of the file, which may belong to another login than the source's."""
        if not book.readable:
            return book
        source = self.source_of(book.book_id)
        try:
            seen = self.koreader.look(book.book_id, source.fetch(book.book_id))
        except UnreadableBook:
            return book
        except (PlaceError, SourceUnavailable, OSError, ValueError, zipfile.BadZipFile) as exc:  # no book is lost over it
            log.warning("books: no KOReader place: %s", type(exc).__name__)
            self.failed = (*self.failed, self.koreader.name)
            return book
        if seen is None:
            return book
        source.remember(book.book_id)
        return _placed(book, seen)

    def reading(self) -> list[ShelfBook]:
        return sorted((b for b in self.books() if b.in_progress), key=lambda b: b.last_read_at or 0.0, reverse=True)

    def source_of(self, book_id: str) -> BookSource:
        for source in self.sources:
            if source.owns(book_id):
                return source
        raise UnreadableBook("I don't have that book any more")

    def fetch(self, book_id: str) -> Path:
        return self.source_of(book_id).fetch(book_id)

    def open(self, book_id: str, *, restart: bool = False) -> tuple[Path, Book, Bookmark]:
        source = self.source_of(book_id)
        source.opening(book_id)
        path = original = source.fetch(book_id)
        source.hold(original)
        try:
            book = read_book(path)
        except EpubDrmError:
            raise UnreadableBook("That book is copy-protected (DRM), so I can't read it aloud.") from None
        except MobiDrmError:
            raise UnreadableBook("That book is copy-protected (DRM), so I can't read it aloud.") from None
        except MobiError:
            if self.converter is None or self.places is None:
                raise
            try:
                path = self.converter.epub_of(original)
            except ConversionError as exc:
                raise UnreadableBook(str(exc)) from None
            book = read_book(path)
        except (EpubError, zipfile.BadZipFile):  # after MobiError, which is one too
            raise UnreadableBook(DAMAGED) from None
        # A chapter with no sentence cannot be a place.
        book = replace(book, chapters=tuple(c for c in book.chapters if c.sentences))
        if not book.active_chapters:
            raise UnreadableBook("that book has no readable text")
        if path == original:
            mark = source.place(book_id, path, book, restart=restart)
        else:  # the source's positions belong to the other file
            mark = OwnPlaces(self.places).place(book_id, path, book, restart=restart)  # type: ignore[arg-type]
            if not restart and mark.start == (0, 0) and (percent := source.percent(book_id)):
                mark = Bookmark(place_at(book, percent), mark.save_at, restart=False)
        source.remember(book_id)
        if self.koreader is not None:
            mark = self.koreader.over(book_id, original, path, book, mark, restart=restart)
        return path, book, mark


def _placed(book: ShelfBook, seen: dict[str, Any]) -> ShelfBook:
    return replace(book, started=True, pct=float(seen.get("pct") or 0.0), last_read_at=seen.get("at") or book.last_read_at,
                   finished=bool(seen.get("finished")))


def _better(book: ShelfBook) -> tuple[bool, bool, float]:
    return book.readable, book.in_progress, book.last_read_at or 0.0
