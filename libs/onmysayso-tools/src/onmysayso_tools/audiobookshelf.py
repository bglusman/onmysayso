"""Audiobookshelf client: search a library, start a playback session, save a listening position.

The one place the voice assistant talks to Audiobookshelf. An egress module like ``ha.py`` (it is listed in the
architecture test's EGRESS set); the server is on the LAN and the bearer token comes from the launch environment, never
from the repo, and is never logged. ``opener`` is injectable so tests run against recorded responses.

Endpoint shapes follow the published API reference, which says itself that it is out of date: every call is NOT TESTED
against a live server until the trial.
"""

from __future__ import annotations

import json
import logging
import random
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from onmysayso_tools.ha import curl, curl_bytes, http_reason, no_redirect_open
from onmysayso_tools.stream_proxy import IterableStreamSource, RangedFile, wav_from

log = logging.getLogger(__name__)
SERVER = "the audiobook server"
MAX_BODY = 1_000_000


class AbsError(RuntimeError):
    """``reason``: one short plain phrase that may be spoken and logged (no URL, no token, no id)."""

    def __init__(self, message: str, reason: str = "") -> None:
        super().__init__(message)
        self.reason = reason or "the audiobook server gave an answer I couldn't use"


_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _safe_id(value: str, what: str) -> str:
    if not _ID.fullmatch(value or ""):
        raise AbsError(f"{what} is not a valid id")
    return value


@dataclass(frozen=True)
class AbsBook:
    item_id: str
    title: str
    author: str


@dataclass(frozen=True)
class AbsPlayback:
    """What to hand a speaker: the track containing the resume point, and where inside it to start."""

    item_id: str
    title: str
    url: str  # absolute URL of one audio track
    offset_s: float  # seconds into THIS track to start (0 for a fresh book)
    track_start_s: float  # where this track begins in the whole book
    duration_s: float  # the whole book
    track_duration_s: float = 0.0  # this track alone (0 when the server did not say)


def _books(items: list[Any]) -> list[AbsBook]:
    found: list[AbsBook] = []
    for item in items:
        meta = ((item or {}).get("media") or {}).get("metadata") or {} if isinstance(item, dict) else {}
        if isinstance(item, dict) and isinstance(item.get("id"), str) and meta.get("title"):
            found.append(AbsBook(item["id"], str(meta["title"]), str(meta.get("authorName") or "")))
    return found


@dataclass
class AbsClient:
    url: str
    token: str = field(repr=False)
    library_id: str = ""
    timeout: float = 8.0
    opener: Callable[..., Any] = no_redirect_open  # injectable for tests
    via_curl: bool = False  # as HaClient.via_curl: launchd's Python may not reach LAN hosts, /usr/bin/curl may

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        where, url = f"{method} {path.split('?')[0]}", self.url.rstrip("/") + path
        data = json.dumps(body) if body is not None else None
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        try:
            if self.via_curl:
                code, raw = curl(method, url, headers, data, self.timeout)
                if not 200 <= code < 300:
                    raise AbsError(f"{where}: http {code}", http_reason(SERVER, code, ""))
            else:
                req = urllib.request.Request(url, method=method, data=data.encode() if data is not None else None, headers=headers)
                with self.opener(req, timeout=self.timeout) as r:
                    raw = r.read(MAX_BODY).decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            raise AbsError(f"{where}: http {e.code}", http_reason(SERVER, e.code, "")) from None
        except (TimeoutError, subprocess.TimeoutExpired):
            raise AbsError(f"{where}: timeout", f"{SERVER} took too long to answer") from None
        except (urllib.error.URLError, OSError) as e:
            raise AbsError(f"{where}: {type(e).__name__}", f"{SERVER} could not be reached") from None
        try:
            return json.loads(raw) if raw.strip() else None
        except ValueError as e:
            raise AbsError(f"{where}: not JSON") from e

    def _library(self) -> str:
        if self.library_id:
            return self.library_id
        libs = self._call("GET", "/api/libraries")
        books = [lib for lib in (libs or {}).get("libraries", []) if isinstance(lib, dict) and lib.get("mediaType") == "book"]
        if not books or not isinstance(books[0].get("id"), str):
            raise AbsError("no book library found")
        self.library_id = books[0]["id"]
        return self.library_id

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        q = urllib.parse.urlencode({"q": query[:200], "limit": limit})
        out = self._call("GET", f"/api/libraries/{_safe_id(self._library(), "library")}/search?{q}")
        return _books([hit.get("libraryItem") for hit in (out or {}).get("book", []) if isinstance(hit, dict)])[:limit]

    def in_progress(self, limit: int = 5) -> list[AbsBook]:
        """Books this account is part way through, most recent first."""
        out = self._call("GET", f"/api/me/items-in-progress?limit={int(limit)}")
        library = self._library()
        return _books([i for i in (out or {}).get("libraryItems", []) if isinstance(i, dict)
                       and i.get("mediaType", "book") == "book" and i.get("libraryId", library) == library])[:limit]

    def recent(self, limit: int = 3) -> tuple[list[AbsBook], int]:
        """The newest books, and how many the library holds."""
        out = self._items(f"limit={int(limit)}&sort=addedAt&desc=1") or {}
        return _books(out.get("results") or []), int(out.get("total") or 0)

    def any_one(self, total: int) -> list[AbsBook]:
        """One book at random (an empty list when the library is empty)."""
        return _books((self._items(f"limit=1&page={random.randrange(total)}") or {}).get("results") or []) if total > 0 else []

    def _items(self, query: str) -> Any:
        return self._call("GET", f"/api/libraries/{_safe_id(self._library(), 'library')}/items?minified=1&{query}")

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        """Open a playback session (which carries the saved listening position) and pick the track holding it."""
        sess = self._call("POST", f"/api/items/{_safe_id(item_id, 'item')}/play", {
            "deviceInfo": {"clientName": "On My Say-So"}, "forceDirectPlay": True,
            "supportedMimeTypes": ["audio/mpeg", "audio/mp4", "audio/x-m4b", "audio/flac", "audio/ogg"]})
        if not isinstance(sess, dict):
            raise AbsError("play: no session")
        tracks = [t for t in sess.get("audioTracks") or [] if isinstance(t, dict) and isinstance(t.get("contentUrl"), str)]
        if not tracks:
            raise AbsError("play: no audio tracks")
        at = float(sess.get("currentTime") or sess.get("startTime") or 0)
        track = next((t for t in tracks if float(t.get("startOffset") or 0) <= at
                      < float(t.get("startOffset") or 0) + float(t.get("duration") or 0)), tracks[0])
        start = float(track.get("startOffset") or 0)
        base = self.url.rstrip("/") + "/"
        content = track["contentUrl"]
        if content.startswith("/api/"):
            # Newer servers give an address that needs a login. A speaker has none, takes the refusal for the file and
            # reports an illegal type. The open session has an address of its own for players.
            content = f"public/session/{_safe_id(str(sess.get('id') or ''), 'session')}/track/{int(track.get('index') or 1)}"
        stream = urllib.parse.urljoin(base, content)
        if urllib.parse.urlsplit(stream)[:2] != urllib.parse.urlsplit(base)[:2]:  # an absolute contentUrl must not redirect us
            raise AbsError("play: the track is not on the Audiobookshelf server")
        return AbsPlayback(
            item_id=item_id, title=title or str(sess.get("displayTitle") or ""), url=stream,
            offset_s=max(0.0, at - start), track_start_s=start, duration_s=float(sess.get("duration") or 0),
            track_duration_s=float(track.get("duration") or 0))

    def fetch(self, playback: AbsPlayback, start: int, length: int) -> tuple[bytes, int]:
        """``length`` bytes of the track from ``start`` on, and its whole size. Neither the address nor the key leaves the core."""
        if urllib.parse.urlsplit(playback.url)[:2] != urllib.parse.urlsplit(self.url)[:2]:
            raise AbsError("stream: the track is not on the Audiobookshelf server")
        headers = {"Authorization": f"Bearer {self.token}", "Range": f"bytes={start}-{start + length - 1}"}
        try:
            if self.via_curl:
                code, said, data = curl_bytes(playback.url, headers, self.timeout, length)
            else:
                with self.opener(urllib.request.Request(playback.url, headers=headers), timeout=self.timeout) as r:
                    code, said, data = int(r.status), str(r.headers.get("Content-Range") or ""), r.read(length)
        except urllib.error.HTTPError as e:
            raise AbsError(f"GET stream: http {e.code}", http_reason(SERVER, e.code, "")) from None
        except (TimeoutError, subprocess.TimeoutExpired):
            raise AbsError("GET stream: timeout", f"{SERVER} took too long to answer") from None
        except (urllib.error.URLError, OSError) as e:
            raise AbsError(f"GET stream: {type(e).__name__}", f"{SERVER} could not be reached") from None
        size = said.rpartition("/")[2]
        if code != 206 or not size.isdigit():
            raise AbsError(f"GET stream: http {code} without a range", f"{SERVER} does not give parts of a file")
        return data, int(size)

    def open_stream(self, playback: AbsPlayback) -> IterableStreamSource:
        """The sound from the saved place on, as WAV."""
        file = RangedFile(lambda start, length: self.fetch(playback, start, length))
        return IterableStreamSource(wav_from(file, playback.offset_s), "audio/wav")

    def progress(self, item_id: str) -> tuple[float, float] | None:
        """``(percent, last listened, epoch seconds)``; None for a book never started or a server that does not say."""
        try:
            got = self._call("GET", f"/api/me/progress/{_safe_id(item_id, 'item')}")
            if not isinstance(got, dict) or got.get("isFinished"):
                return None
            return float(got.get("progress") or 0) * 100.0, float(got.get("lastUpdate") or 0) / 1000.0
        except (AbsError, TypeError, ValueError):
            return None  # never started answers 404

    def save_progress(self, item_id: str, current_s: float, duration_s: float) -> None:
        body: dict[str, Any] = {"currentTime": round(current_s, 1)}
        if duration_s > 0:
            body["duration"] = round(duration_s, 1)
            body["progress"] = round(min(1.0, current_s / duration_s), 5)
        self._call("PATCH", f"/api/me/progress/{_safe_id(item_id, 'item')}", body)
