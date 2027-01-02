"""The ``books`` settings made into a library for each place, and reading aloud hung on its speaker tool. The speaker tool and
the place are the caller's objects; this package does not import them."""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from onmysayso_client.wyoming_client import WyomingSynthesizer

from onmysayso_books.account import AccountShelf
from onmysayso_books.booklore import BookloreClient
from onmysayso_books.convert import Converter
from onmysayso_books.koreader_places import KoreaderPlaces
from onmysayso_books.opds import OpdsSource
from onmysayso_books.place import KoreaderSync
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import BookloreSource, BookSource, CalibreSource, FolderSource, Library

log = logging.getLogger(__name__)


def open_shelves(books: Any, state_dir: Path, settings: Mapping[str, Any], places: Mapping[str, Any]) -> dict[str, Library]:
    """``books``: the ``books`` section, or None. ``settings`` and ``places``: each place as configured and as it runs.
    Booklore and Calibre are the same everywhere; the ebook folder is that of the place."""
    if books is None:
        return {}
    own = EbookShelf(None, progress_path=state_dir / "books-places.json")  # places of a Calibre library and of OPDS books
    shared: list[BookSource] = []
    if books.url:
        shared.append(BookloreSource(BookloreClient(books.url, books.user, books.password), state_dir / "books-cache"))
    if books.opds is not None:
        shared.append(OpdsSource(books.opds.url, books.opds.user, books.opds.password, cache=state_dir / "opds-cache",
                                 places=own, known=state_dir / "opds-known.json"))
    koreader = None
    if books.koreader is not None:
        koreader = KoreaderPlaces(KoreaderSync(books.koreader.url, books.koreader.user, books.koreader.password),
                                  state_dir / "koreader-known.json")
    if books.calibre is not None:
        shared.append(CalibreSource(books.calibre, own))
    out: dict[str, Library] = {}
    for name, place in places.items():
        configured = settings[name].media if name in settings else None
        shelf = configured.ebooks if configured is not None else None
        tool = place.quieter
        folder = [FolderSource(tool.ebooks)] if tool is not None and isinstance(tool.ebooks, EbookShelf) else []
        out[name] = library = Library([*shared, *folder], koreader=koreader, places=own,
                                      converter=Converter(state_dir / "books-converted"))
        tts = books.tts or (shelf.tts if shelf is not None else None)
        if tool is None or tts is None:
            log.warning("books (%s): nothing is read aloud there; that takes a media section and books.tts or media.ebooks", name)
            continue
        rate = shelf.sample_rate if shelf is not None else None
        tool.account_books = AccountShelf(library, synth_factory=functools.partial(
            WyomingSynthesizer, tts.host, tts.port, voice=books.voice or (shelf.voice if shelf is not None else None),
            **({"sample_rate": rate} if rate else {})))
    return out
