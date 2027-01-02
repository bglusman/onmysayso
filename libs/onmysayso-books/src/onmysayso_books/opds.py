"""An OPDS 1 catalog (Booklore, Calibre-Web and the Calibre server serve one) as a source of books. Feeds and files are
untrusted: sizes and page counts are bounded, and no link that leads to another server is followed. OPDS keeps no reading
places, so SaySo's own file does (and KOReader's, when configured)."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from onmysayso_books.booklore import match_books, parse_book_query
from onmysayso_books.place import (
    PlaceAuthError,
    PlaceError,
    PlaceResponseError,
    PlaceUnreachableError,
    Transport,
    _default_transport,
    validate_server_url,
)
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import MAX_CACHED_BOOKS, OwnPlaces, ShelfBook, UnreadableBook, keep_last
from onmysayso_books.speak import write_private_bytes

MAX_FEED_BYTES = 5_000_000
MAX_BOOK_BYTES = 50 * 1024 * 1024
MAX_PAGES = 200
MAX_ENTRIES = 5000
MAX_KNOWN = 200
FEED_TIMEOUT = 10.0
BOOK_TIMEOUT = 30.0
WALK_TIMEOUT = 30.0  # for all the pages one question reads

_ATOM = "{http://www.w3.org/2005/Atom}"
_ACQUIRE = "http://opds-spec.org/acquisition"
_EPUB = "application/epub+zip"
# What can be read, best first, and the file it is kept as. MOBI and AZW3 are read here, or converted (``convert``).
_FORMATS = {_EPUB: ".epub", "application/x-mobipocket-ebook": ".mobi", "application/vnd.amazon.ebook": ".azw3"}
LISTING_KEPT_S = 600.0


def _search_terms(title: str, query: str) -> list[str]:
    """What to ask a catalog's search for, until something that matches comes back. Its search takes the words as written,
    so "and" and "&", a leading article and punctuation are tried other ways, and at last the longest words alone."""
    bare = re.sub(r"^(?:the|a|an)\s+", "", title.strip(), flags=re.IGNORECASE)
    marked = re.sub(r"\band\b", "&", bare, flags=re.IGNORECASE)
    spelled = " ".join(bare.replace("&", " and ").split())
    words = sorted((w for w in re.findall(r"[^\W_]+", bare) if len(w) > 3), key=len, reverse=True)
    return list(dict.fromkeys(t for t in (title, query, bare, marked, spelled, *words[:3]) if t.strip()))


class OpdsSource(OwnPlaces):
    name = "the OPDS catalog"

    def __init__(self, url: str, user: str, password: str, *, cache: Path, places: EbookShelf, known: Path,
                 transport: Transport | None = None) -> None:
        super().__init__(places)
        self.url = validate_server_url(url)
        self._headers = {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()} if user else {}
        self.cache, self.known = cache, known
        self._transport = transport
        self._seen: dict[str, tuple[str, ...]] = {}  # book id -> (file link, title, author, file kind)
        self._listing: tuple[float, dict[str, tuple[str, ...]]] | None = None  # the walked catalog, without search

    def owns(self, book_id: str) -> bool:
        return book_id.startswith("opds-")

    # -- the server ----------------------------------------------------

    def _ours(self, base: str, href: str) -> str | None:
        """``href`` of a feed at ``base`` as a full address, None when it leads anywhere but the catalog's own server."""
        try:
            url = urllib.parse.urljoin(base, href.strip())
            a, b = urllib.parse.urlsplit(url), urllib.parse.urlsplit(self.url)
            if (a.scheme, a.hostname, a.port) != (b.scheme, b.hostname, b.port) or a.username is not None:
                return None
        except ValueError:  # a port or bracket that is none
            return None
        return url if url.isascii() and not any(c.isspace() or ord(c) < 32 for c in url) else None

    def _get(self, url: str, limit: int, timeout: float) -> bytes:
        if self._transport is not None:
            response = self._transport("GET", url, dict(self._headers), None, timeout)
        else:
            response = _default_transport("GET", url, dict(self._headers), None, timeout, max_bytes=limit)
        if response.status in (401, 403):
            raise PlaceAuthError("the OPDS catalog refused the login")
        if response.status != 200:
            raise PlaceResponseError(f"the OPDS catalog answered HTTP {response.status}")
        if len(response.body) > limit:
            raise PlaceResponseError("the OPDS catalog's answer is too large")
        return response.body

    def _feed(self, url: str, deadline: float | None = None) -> ET.Element:
        timeout = FEED_TIMEOUT if deadline is None else min(FEED_TIMEOUT, deadline - time.monotonic())
        if timeout <= 0:  # part of a catalog must not pass for all of it
            raise PlaceUnreachableError("the OPDS catalog took too long")
        body = self._get(url, MAX_FEED_BYTES, timeout)
        if b"\x00" in body:  # UTF-16 would pass the document type check below unseen
            raise PlaceResponseError("the OPDS catalog's answer is not a feed")
        try:
            text = body.decode("utf-8-sig")
            if "<!DOCTYPE" in text or "<!ENTITY" in text:
                raise PlaceResponseError("the OPDS catalog sent a document type, which a feed has no use for")
            return ET.fromstring(text.encode("utf-8"))
        except (UnicodeDecodeError, ET.ParseError) as exc:
            raise PlaceResponseError("the OPDS catalog's answer is not a feed") from exc

    def _books_in(self, feed: ET.Element, base: str) -> Iterator[tuple[str, tuple[str, ...]]]:
        for entry in feed.findall(f"{_ATOM}entry"):
            title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())[:300]
            links = [link for link in entry.findall(f"{_ATOM}link") if link.get("rel", "").startswith(_ACQUIRE)]
            if not title or not links:
                continue
            kinds = {link.get("type", "").split(";")[0]: self._ours(base, link.get("href", "")) for link in links}
            # "" and "": the book is there, in no form that can be read, which is said when it is asked for
            url, kind = next(((u, suffix) for k, suffix in _FORMATS.items() if (u := kinds.get(k))), ("", ""))
            if not url and set(kinds) & set(_FORMATS):
                continue  # its file is said to be on another server: not a book of this catalog
            identity = entry.findtext(f"{_ATOM}id") or url or title
            authors = ", ".join(" ".join((a.findtext(f"{_ATOM}name") or "").split()) for a in entry.findall(f"{_ATOM}author"))
            yield "opds-" + hashlib.sha256(identity.encode()).hexdigest()[:12], (url, title, authors[:300], kind)

    def _search_template(self, root: ET.Element, deadline: float) -> str | None:
        for link in root.findall(f"{_ATOM}link"):
            if link.get("rel") != "search":
                continue
            href = link.get("href", "")
            if "{searchTerms}" in href:
                return href
            if "opensearchdescription" in link.get("type", "") and (url := self._ours(self.url, href)):
                for element in self._feed(url, deadline).iter():
                    template = element.get("template", "")
                    if element.tag.endswith("Url") and "atom" in element.get("type", "") and "{searchTerms}" in template:
                        return urllib.parse.urljoin(url, template)
        return None

    def _pages(self, start: str, deadline: float, *, into_sections: bool) -> Iterator[tuple[ET.Element, str]]:
        todo, seen = [start], {start}
        while todo and len(seen) <= MAX_PAGES:
            url = todo.pop(0)
            feed = self._feed(url, deadline)
            yield feed, url
            links = list(feed.findall(f"{_ATOM}link"))
            if into_sections:
                links += [link for entry in feed.findall(f"{_ATOM}entry") for link in entry.findall(f"{_ATOM}link")]
            for link in links:
                section = into_sections and "atom+xml" in link.get("type", "") and link.get("rel", "") not in (
                    "self", "start", "up", "search", "previous") and not link.get("rel", "").startswith(_ACQUIRE)
                if (link.get("rel") == "next" or section) and (target := self._ours(url, link.get("href", ""))) and target not in seen:
                    seen.add(target)
                    todo.append(target)

    # -- the source ----------------------------------------------------

    def _collect(self, start: str, deadline: float, *, into_sections: bool) -> dict[str, tuple[str, ...]]:
        found: dict[str, tuple[str, ...]] = {}
        for feed, base in self._pages(start, deadline, into_sections=into_sections):
            found.update(self._books_in(feed, base))
            if len(found) >= MAX_ENTRIES:
                break
        return found

    def _whole_catalog(self, root: ET.Element, deadline: float) -> dict[str, tuple[str, ...]]:
        """For a catalog without search. The section that holds every book is walked alone when there is one; the walk is
        kept for some minutes."""
        if self._listing is not None and time.monotonic() - self._listing[0] < LISTING_KEPT_S:
            return self._listing[1]
        every = next((url for entry in root.findall(f"{_ATOM}entry") for link in entry.findall(f"{_ATOM}link")
                      if (url := self._ours(self.url, link.get("href", "")))
                      and urllib.parse.urlsplit(url).path.rstrip("/").endswith("/catalog")), None)
        found = self._collect(every or self.url, deadline, into_sections=every is None)
        self._listing = time.monotonic(), found
        return found

    def candidates(self, query: str) -> list[ShelfBook]:
        deadline = time.monotonic() + WALK_TIMEOUT
        root = self._feed(self.url, deadline)
        template = self._search_template(root, deadline)
        found: dict[str, tuple[str, ...]] = {}
        if template is None:
            found = self._whole_catalog(root, deadline)
        else:
            title, author = parse_book_query(query)
            template = re.sub(r"\{[^{}]*\?\}", "", template)  # the parameters that may be left out
            for terms in _search_terms(title or author, query):
                url = self._ours(self.url, template.replace("{searchTerms}", urllib.parse.quote(terms, safe="")))
                if url is None:
                    break
                found.update(self._collect(url, deadline, into_sections=False))
                if match_books([ShelfBook(i, e[1], e[2]) for i, e in found.items()], query):  # type: ignore[misc,arg-type]
                    break
        self._seen.update(found)
        return [self._listed(book_id, entry) for book_id, entry in found.items()]

    def _listed(self, book_id: str, entry: tuple[str, ...]) -> ShelfBook:
        return replace(self._described(book_id, entry[1], entry[2]), readable=bool(entry[3]))

    def _remembered(self) -> dict[str, list[str]]:
        try:
            data = json.loads(self.known.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def remember(self, book_id: str) -> None:
        if (entry := self._seen.get(book_id)) is None:
            return
        data = self._remembered()
        data.pop(book_id, None)
        data[book_id] = list(entry)
        write_private_bytes(self.known, json.dumps(dict(list(data.items())[-MAX_KNOWN:])).encode("utf-8"))

    def books(self) -> list[ShelfBook]:
        """The books of the catalog that have been opened or have a known place: OPDS itself cannot say what is being read."""
        self._feed(self.url)  # a catalog that does not answer is said to be away
        out = []
        for book_id, (link, title, author, kind) in self._remembered().items():
            if self._ours(self.url, link):
                self._seen.setdefault(book_id, (link, title, author, kind))
                out.append(self._described(book_id, title, author))
        return out

    def opening(self, book_id: str) -> None:
        self.held = tuple(p for p in self.held if p.stem != book_id)

    def fetch(self, book_id: str) -> Path:
        entry = self._seen.get(book_id) or tuple(self._remembered().get(book_id) or ())
        if entry and not entry[3]:
            raise UnreadableBook(f"{entry[1]} has no EPUB or MOBI copy in the catalog, so I can't read it aloud")
        url = self._ours(self.url, entry[0]) if entry else None
        if url is None:
            raise UnreadableBook("that book is no longer in the catalog")
        suffix = entry[3] if entry[3] in _FORMATS.values() else ".epub"
        path = self.cache / f"{book_id}{suffix}"
        # A copy from the last hour is used again; so is one being read, until the book is next opened.
        if not (path.is_file() and (path in self.held or time.time() - path.stat().st_mtime < 3600)):
            data = self._get(url, MAX_BOOK_BYTES, BOOK_TIMEOUT)
            if not (data.startswith(b"PK\x03\x04") if suffix == ".epub" else data[60:68] in (b"BOOKMOBI", b"TEXtREAd")):
                raise PlaceError(f"the OPDS catalog did not send an {suffix[1:].upper()} file")
            write_private_bytes(path, data)
        keep_last(self.cache, path, MAX_CACHED_BOOKS, self.held)
        return path
