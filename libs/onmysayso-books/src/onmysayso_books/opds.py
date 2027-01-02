"""An OPDS 1 catalog (Booklore, Calibre-Web and the Calibre server serve one) as a source of books. Feeds and files are
untrusted: sizes and page counts are bounded, and no link that leads to another server is followed. OPDS keeps no reading
places, so SaySo's own file does (and KOReader's, when configured)."""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

from onmysayso_books.booklore import parse_book_query
from onmysayso_books.place import PlaceAuthError, PlaceError, PlaceResponseError, Transport, _default_transport, validate_server_url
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

_ATOM = "{http://www.w3.org/2005/Atom}"
_ACQUIRE = "http://opds-spec.org/acquisition"
_EPUB = "application/epub+zip"


class OpdsSource(OwnPlaces):
    name = "the OPDS catalog"

    def __init__(self, url: str, user: str, password: str, *, cache: Path, places: EbookShelf, known: Path,
                 transport: Transport | None = None) -> None:
        super().__init__(places)
        self.url = validate_server_url(url)
        self._headers = {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()} if user else {}
        self.cache, self.known = cache, known
        self._transport = transport
        self._seen: dict[str, tuple[str, str, str]] = {}  # book id -> (file link, title, author)

    def owns(self, book_id: str) -> bool:
        return book_id.startswith("opds-")

    # -- the server ----------------------------------------------------

    def _ours(self, base: str, href: str) -> str | None:
        """``href`` of a feed at ``base`` as a full address, None when it leads anywhere but the catalog's own server."""
        url = urllib.parse.urljoin(base, href.strip())
        a, b = urllib.parse.urlsplit(url), urllib.parse.urlsplit(self.url)
        if (a.scheme, a.hostname, a.port) != (b.scheme, b.hostname, b.port) or a.username is not None:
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

    def _feed(self, url: str) -> ET.Element:
        body = self._get(url, MAX_FEED_BYTES, FEED_TIMEOUT)
        try:
            text = body.decode("utf-8-sig")
            if "<!DOCTYPE" in text or "<!ENTITY" in text:
                raise PlaceResponseError("the OPDS catalog sent a document type, which a feed has no use for")
            return ET.fromstring(text.encode("utf-8"))
        except (UnicodeDecodeError, ET.ParseError) as exc:
            raise PlaceResponseError("the OPDS catalog's answer is not a feed") from exc

    def _books_in(self, feed: ET.Element, base: str) -> Iterator[tuple[str, str, str, str]]:
        for entry in feed.findall(f"{_ATOM}entry"):
            title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())[:300]
            for link in entry.findall(f"{_ATOM}link"):
                if link.get("rel", "").startswith(_ACQUIRE) and link.get("type", "").split(";")[0] == _EPUB:
                    url = self._ours(base, link.get("href", ""))
                    if url and title:
                        identity = entry.findtext(f"{_ATOM}id") or url
                        authors = ", ".join(" ".join((a.findtext(f"{_ATOM}name") or "").split()) for a in entry.findall(f"{_ATOM}author"))
                        yield "opds-" + hashlib.sha256(identity.encode()).hexdigest()[:12], url, title, authors[:300]
                    break

    def _search_template(self, root: ET.Element) -> str | None:
        for link in root.findall(f"{_ATOM}link"):
            if link.get("rel") != "search":
                continue
            href = link.get("href", "")
            if "{searchTerms}" in href:
                return href
            if "opensearchdescription" in link.get("type", "") and (url := self._ours(self.url, href)):
                for element in self._feed(url).iter():
                    template = element.get("template", "")
                    if element.tag.endswith("Url") and "atom" in element.get("type", "") and "{searchTerms}" in template:
                        return urllib.parse.urljoin(url, template)
        return None

    def _pages(self, start: str, *, into_sections: bool) -> Iterator[tuple[ET.Element, str]]:
        todo, seen = [start], {start}
        while todo and len(seen) <= MAX_PAGES:
            url = todo.pop(0)
            feed = self._feed(url)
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

    def candidates(self, query: str) -> list[ShelfBook]:
        template = self._search_template(self._feed(self.url))
        found: dict[str, tuple[str, str, str]] = {}
        if template is not None:
            title, author = parse_book_query(query)
            for terms in dict.fromkeys((title or author, query)):
                url = self._ours(self.url, template.replace("{searchTerms}", urllib.parse.quote(terms, safe="")))
                if url is None:
                    break
                for feed, base in self._pages(url, into_sections=False):
                    for book_id, link, name, by in self._books_in(feed, base):
                        found[book_id] = link, name, by
                    if len(found) >= MAX_ENTRIES:
                        break
                if found:
                    break
        else:  # no search: the whole catalog is walked, as far as the bounds allow
            for feed, base in self._pages(self.url, into_sections=True):
                for book_id, link, name, by in self._books_in(feed, base):
                    found[book_id] = link, name, by
                if len(found) >= MAX_ENTRIES:
                    break
        self._seen.update(found)
        return [self._described(book_id, name, by) for book_id, (_, name, by) in found.items()]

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
        for book_id, (link, title, author) in self._remembered().items():
            if self._ours(self.url, link):
                self._seen.setdefault(book_id, (link, title, author))
                out.append(self._described(book_id, title, author))
        return out

    def fetch(self, book_id: str) -> Path:
        entry = self._seen.get(book_id) or tuple(self._remembered().get(book_id) or ())
        url = self._ours(self.url, entry[0]) if entry else None
        if url is None:
            raise UnreadableBook("that book is no longer in the catalog")
        path = self.cache / f"{book_id}.epub"
        # A copy from the last hour is used again: a changed file on the server is picked up after that.
        if not (path.is_file() and time.time() - path.stat().st_mtime < 3600):
            data = self._get(url, MAX_BOOK_BYTES, BOOK_TIMEOUT)
            if not data.startswith(b"PK\x03\x04"):
                raise PlaceError("the OPDS catalog did not send an EPUB file")
            write_private_bytes(path, data)
        keep_last(self.cache, path, MAX_CACHED_BOOKS)
        return path
