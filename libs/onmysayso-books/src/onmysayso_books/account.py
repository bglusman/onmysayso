"""The owner's books as something the speaker tool can read aloud: ``EbookShelf``'s streaming, with the file and the reading
place from a ``Library``. Text goes only to the voice server; places are saved as what the device says was heard."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from onmysayso_books.epub import Book
from onmysayso_books.place import PlaceError
from onmysayso_books.shelf import EbookEntry, EbookShelf, is_drm_protected
from onmysayso_books.sources import Bookmark, Library, Place, SourceUnavailable, UnreadableBook

log = logging.getLogger(__name__)

WORDS_PER_SECOND = 2.5


@dataclass(frozen=True)
class Found:
    """One of the owner's books, as the speaker tool looks ebooks up (``EbookShelf.search``)."""

    item_id: str
    title: str
    author: str
    pct: float = 0.0
    started: bool = False
    finished: bool = False
    last_read_at: float | None = None
    protected: bool = False  # a protected file is found out when it is opened


@dataclass
class _Open:
    entry: EbookEntry
    book: Book
    mark: Bookmark
    at: Place


class AccountShelf(EbookShelf):
    def __init__(self, library: Library, **kwargs: Any) -> None:
        super().__init__(None, **kwargs)
        self.library = library
        self._books_open: dict[str, _Open] = {}
        self._final: dict[str, bool] = {}
        self._found: dict[str, Found] = {}
        self._open_lock = threading.Lock()
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="book-place")  # a slow server holds up no turn

    def search(self, query: str, *, look_up: bool = True) -> list[Found]:  # type: ignore[override]
        try:
            books = self.library.find(query, look_up=look_up)
        except SourceUnavailable as exc:
            log.warning("books: nothing answered: %s", type(exc).__name__)
            return []
        found = [Found(b.book_id, b.title, b.author, b.pct, b.started, b.finished, b.last_read_at) for b in books if b.readable]
        self._found.update((f.item_id, f) for f in found)
        return found

    def seen(self, item_id: str) -> Found | None:
        """What the last search said about a book."""
        return self._found.get(item_id)

    def owns(self, item_id: str) -> bool:
        return any(source.owns(item_id) for source in self.library.sources)

    def check(self) -> tuple[str, ...]:
        """The sources that do not answer."""
        try:
            self.library.books()
        except SourceUnavailable:
            pass  # ``failed`` names them
        return self.library.failed

    def flush(self) -> None:
        """Wait until every place heard so far has been written."""
        self._writer.submit(lambda: None).result(timeout=30)

    def prepare(self, item_id: str, title: str, author: str, *, restart: bool = False) -> str:
        """Open the book for reading. "" when it can be read, else what to tell."""
        self.flush()
        try:
            path, book, mark = self.library.open(item_id, restart=restart)
            if path.suffix.lower() == ".epub" and is_drm_protected(path):
                return "This ebook is copy-protected (DRM), so I cannot read it aloud."
        except UnreadableBook as exc:
            return str(exc)
        except (PlaceError, SourceUnavailable) as exc:
            log.warning("could not open a book: %s", type(exc).__name__)
            return f"I couldn't reach where {title} or its reading place is kept, so I haven't started it."
        except Exception as exc:  # noqa: BLE001 - a file or an answer nobody foresaw is still answered in words
            log.warning("could not open a book: %s", type(exc).__name__)
            return f"I couldn't open {title}, so I haven't started it."
        with self._open_lock:
            self._books_open[item_id] = _Open(EbookEntry(item_id, title, author, path), book, mark, mark.start)
        return ""

    def get(self, item_id: str) -> EbookEntry | None:
        opened = self._books_open.get(item_id)
        return opened.entry if opened else None

    def read_book(self, entry: EbookEntry) -> Book:
        return self._books_open[entry.item_id].book

    def get_progress(self, item_id: str) -> dict[str, Any]:
        opened = self._books_open.get(item_id)
        return {"chapter_index": opened.at[0], "sentence_index": opened.at[1]} if opened else {}

    def save_progress(self, item_id: str, *, chapter_index: int, sentence_index: int = 0, position_s: float = 0.0,
                      total_chapters: int = 0, pct: float | None = None, finished: bool = False) -> None:
        opened = self._books_open.get(item_id)
        if opened is None:
            return
        opened.at = (chapter_index, sentence_index)
        final = self._final.get(item_id, True) or finished
        self._writer.submit(opened.mark.save, opened.at, final=final, finished=finished)

    def heard(self, item_id: str, chapter_index: int, position_s: float, *, ended: bool, marks_key: str = "",
              paused: bool = True) -> None:
        opened = self._books_open.get(item_id)
        if opened is None:
            return
        self._final[item_id] = paused or ended
        chapters = opened.book.active_chapters
        if ended and chapter_index + 1 >= len(chapters):  # the last chapter: finished, not back to the beginning
            self.save_progress(item_id, chapter_index=chapter_index, sentence_index=len(chapters[chapter_index].sentences) - 1,
                               finished=True)
            return
        super().heard(item_id, chapter_index, position_s, ended=ended, marks_key=marks_key)

    def keep(self, item_id: str) -> None:
        """Write where this book was last heard, now (a device went away)."""
        opened = self._books_open.get(item_id)
        if opened is not None:
            self._writer.submit(opened.mark.save, opened.at, final=True)

    def back(self, item_id: str, seconds: float) -> None:
        """Start again about this much earlier. Nothing is saved until the reading passes the saved place."""
        opened = self._books_open[item_id]
        chapters = opened.book.active_chapters
        flat = [(c, s) for c, chapter in enumerate(chapters) for s in range(len(chapter.sentences))]
        number = flat.index(opened.at)
        words = seconds * WORDS_PER_SECOND
        while number > 0 and words > 0:
            number -= 1
            chapter, sentence = flat[number]
            words -= len(chapters[chapter].sentences[sentence].text.split())
        opened.at = flat[number]

    def where(self, item_id: str) -> tuple[int, str, float] | None:
        """``(chapter number, chapter title, percent)`` of where an opened book is."""
        opened = self._books_open.get(item_id)
        if opened is None:
            return None
        chapter = opened.book.active_chapters[opened.at[0]]
        return opened.at[0] + 1, chapter.title, chapter.sentences[opened.at[1]].pct_start

    def saved(self, item_id: str) -> bool | None:
        opened = self._books_open.get(item_id)
        return opened.mark.saved if opened else None
