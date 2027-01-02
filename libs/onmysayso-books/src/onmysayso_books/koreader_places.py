"""The reading place of the owner's KOReader sync login, which goes before every source's own. A book is known to it by a
hash of the file. The KOReader place is never moved back: positions in the text are compared (a percentage counted in pages
says nothing about ours), and one that cannot be placed in the file is left as it is. Not even a book read again from the
start changes it until the reading passes it."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from onmysayso_books.booklore import DEFAULT_SAVE_INTERVAL_S
from onmysayso_books.epub import Book
from onmysayso_books.place import (
    KoreaderSync,
    PlaceError,
    PlaceNotFoundError,
    TextPlace,
    partial_md5,
    position_to_xpointer,
    xpointer_to_position,
)
from onmysayso_books.sources import Bookmark, Place, place_at, place_of
from onmysayso_books.speak import write_private_bytes

MAX_KNOWN = 500
# A device this far on by its own count is not written over, whatever the positions say: the two are then in doubt.
FURTHEST_AHEAD = 0.15
log = logging.getLogger(__name__)


class KoreaderPlaces:
    name = "KOReader sync"

    def __init__(self, sync: KoreaderSync, known: Path, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.sync, self.known, self._clock = sync, known, clock

    def _data(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.known.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        return {"books": data.get("books") or {}, "again": data.get("again") or {}}

    def _keep(self, part: str, key: str, value: Any) -> None:
        data = self._data()
        data[part].pop(key, None)
        if value is not None:
            data[part][key] = value
        data[part] = dict(list(data[part].items())[-MAX_KNOWN:])
        write_private_bytes(self.known, json.dumps(data).encode("utf-8"))

    def known_places(self) -> dict[str, Any]:
        """Places seen before, by book id: the sync protocol cannot list what is being read."""
        return self._data()["books"]

    def _remote(self, path: Path) -> Any:
        try:
            return self.sync.get_raw(partial_md5(path))
        except PlaceNotFoundError:
            return None

    def _seen_at(self, path: Path) -> Any:
        """``_remote`` for starting to read, which a place that cannot be looked up never stops."""
        try:
            return self._remote(path)
        except (PlaceError, OSError) as exc:
            log.warning("could not look up the KOReader place: %s", type(exc).__name__)
            return None

    def look(self, book_id: str, path: Path) -> dict[str, Any] | None:
        """``{pct, at, finished}`` of this file's place, None when the login has none."""
        if (remote := self._remote(path)) is None:
            return None
        found = {"pct": remote.percentage * 100.0, "at": remote.timestamp, "finished": remote.percentage >= 0.999}
        self._keep("books", book_id, found)
        return found

    @staticmethod
    def _theirs(path: Path, book: Book, remote: Any) -> Place | None:
        """The sentence the other device is at, None when its position cannot be found in this file."""
        here = xpointer_to_position(path, remote.progress, remote.percentage)
        return place_of(book, here.chapter_index, here.paragraph, here.char) if here.xpointer else None

    def over(self, book_id: str, original: Path, path: Path, book: Book, own: Bookmark, *, restart: bool) -> Bookmark:
        """``own`` (the source's place) with the KOReader place before it; for a copy that is not one EPUB, the later of
        the two, so neither is gone back on. ``original`` is the file the device has, ``path``
        the one read here: when they are not one EPUB, the KOReader place is only read, by percentage, never written
        (a position KOReader can go to cannot be said for it)."""
        if original != path or path.suffix.lower() != ".epub":
            remote = self._seen_at(original)
            if remote is None or restart or (theirs := place_at(book, remote.percentage * 100.0)) <= own.start:
                return own
            return Bookmark(theirs, own.save_at, restart=False)
        digest = partial_md5(path)
        remote = self._seen_at(path)
        again = restart or bool(self._data()["again"].get(digest))
        if restart:
            self._keep("again", digest, True)
        start = own.start
        if remote is not None and not again:
            try:
                here = self.sync.get(path)
                start = place_of(book, here.chapter_index, here.paragraph, here.char)
            except (PlaceError, OSError, ValueError) as exc:
                log.warning("could not use the KOReader place: %s", type(exc).__name__)
        last = [self._clock()]

        def write(place: Place, final: bool, finished: bool, restarting: bool) -> bool | None:
            own.save(place, final=final, finished=finished)
            if not final and not finished and self._clock() - last[0] < DEFAULT_SAVE_INTERVAL_S:
                return None
            last[0] = self._clock()
            chapter = book.active_chapters[place[0]]
            sentence = chapter.sentences[place[1]]
            position = TextPlace(chapter.index, sentence.anchor.paragraph, sentence.anchor.char_start, sentence_id=sentence.id,
                                 pct=100.0 if finished else sentence.pct_start)
            xpointer, pct = position_to_xpointer(path, position)
            pct = 1.0 if finished else pct
            now = self._remote(path)  # another device may have read on meanwhile
            if now is not None:
                if now.progress == xpointer and now.percentage >= pct:
                    return own.saved is not False  # it holds exactly this place already
                if now.percentage - pct > FURTHEST_AHEAD:
                    return False
                theirs = self._theirs(path, book, now)
                if theirs is None or place < theirs or (place == theirs and not finished):
                    return False  # not written, so not said to be saved
            self.sync.put_raw(digest, xpointer, pct)
            self._keep("books", book_id, {"pct": pct * 100.0, "at": time.time(), "finished": finished})
            self._keep("again", digest, None)
            return own.saved is not False

        # The floor is where this reading starts: going back within it saves nothing anywhere.
        return Bookmark(start, write, restart=restart)
