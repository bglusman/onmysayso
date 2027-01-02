"""The books skill's ``BookPlayer``: the owner's books read aloud on the device that asks (a call, a computer satellite), over the
speaker tool's streaming. One per turn; ``MediaTool.account_books`` opens the files and keeps the places."""

from __future__ import annotations

from dataclasses import replace

from onmysayso_books.place import PlaceError
from onmysayso_books.sources import SourceUnavailable, UnreadableBook

from onmysayso_tools.books_skill import BookSummary, ReadingStatus
from onmysayso_tools.media import CallerTarget, MediaTool


class AccountBookPlayer:
    def __init__(self, media: MediaTool, caller: CallerTarget) -> None:
        self.media, self.caller = media, caller

    def start(self, book: BookSummary, *, rewind_s: float = 0.0, restart: bool = False) -> ReadingStatus:
        try:
            problem = self.media.read_account_book(book.book_id, book.title, book.author, caller=self.caller, restart=restart)
        except UnreadableBook as exc:
            problem = str(exc)
        except (PlaceError, SourceUnavailable):
            problem = f"I couldn't reach where {book.title} or its reading place is kept, so I haven't started it."
        st = self.status()
        if problem or st is None:
            return ReadingStatus(book.book_id, book.title, book.author, playing=False, problem=problem)
        return replace(st, author=book.author)

    def _sentence(self, book_id: str) -> tuple[int, str, float]:
        shelf = self.media.account_books
        return (shelf.where(book_id) if shelf is not None else None) or (0, "", 0.0)

    def status(self) -> ReadingStatus | None:
        held = self.media.account_book_here(self.caller)
        if held is None:
            return None
        book_id, title, state = held
        chapter, chapter_title, pct = self._sentence(book_id)
        return ReadingStatus(book_id, title, chapter_index=chapter, chapter_title=chapter_title, pct=pct, playing=state != "paused")

    def resume(self) -> ReadingStatus | None:
        st = self.status()
        if st is None:
            return None
        self.media.control_account_book(self.caller, "resume")
        return ReadingStatus(st.book_id, st.title, chapter_index=st.chapter_index, pct=st.pct, playing=True)

    def stop(self) -> ReadingStatus | None:
        st = self.status()
        if st is not None:
            self.media.control_account_book(self.caller, "stop")
        return st

    def rewind(self, seconds: float) -> ReadingStatus | None:
        return self.status() if self.media.rewind_account_book(self.caller, seconds) else None
