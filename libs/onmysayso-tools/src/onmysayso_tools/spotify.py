"""Spotify catalogue search with app-only credentials, for the ``spotify`` music backend.

It only looks a name up: playing is done by the Sonos speaker, which accepts a ``spotify:`` URI when Spotify is linked in the
Sonos app (Home Assistant's own Spotify integration is not needed). No user signs in and no listening data is read. What
leaves the house is a short artist, album, track or playlist name (``music_name``) and the app's own credentials, to two fixed
hosts. An egress module, listed in the architecture test.

Rules checked 2026-12-22 on developer.spotify.com: search works with the Client Credentials flow; since 2026-02 ``limit`` is at
most 10; since 2026-12 a new app is on the "Personal" tier, its owner needs Spotify Premium, and ``best_match`` exists. A
search with no user needs a ``market``.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from onmysayso_tools.ha import no_redirect_open

log = logging.getLogger(__name__)
TOKEN_URL = "https://accounts.spotify.com/api/token"
SEARCH_URL = "https://api.spotify.com/v1/search"
KINDS = ("track", "album", "artist", "playlist")
MAX_BODY = 2_000_000
ARTIST_TRACKS = 5  # Sonos cannot be handed an artist: a few of their tracks are queued
MAX_NAME_WORDS, MAX_NAME_CHARS = 8, 80
MIN_CLAUSE_WORDS = 6  # shorter is a title: "Because the Night", "Who Let the Dogs Out"
_URI = re.compile(r"spotify:(?:track|album|playlist):[A-Za-z0-9]{10,40}")
# Words that make a "name" a sentence about someone rather than something to play: not sent out.
_CLAUSE = frozenset("because who whom whose which said says told tell remember reminded asked".split())


class SpotifyError(RuntimeError):
    """``reason``: one short plain phrase that may be spoken and logged (no URL, no token)."""

    def __init__(self, message: str, reason: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.reason, self.transient = reason, transient  # transient: nothing is wrong with the set-up


def words(text: str) -> list[str]:
    """The words of ``text`` in any script, without case or punctuation. Marks stay with their letters."""
    plain = text.replace("\u2019", "").replace("'", "").casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in plain).split()


def key(text: str) -> str:
    """A name as compared: no accents, case, punctuation or leading article."""
    base, kept = "", []
    for c in unicodedata.normalize("NFKD", text):
        if not unicodedata.combining(c):
            base = c
        elif base.isascii():
            continue  # an accent on a Latin letter; elsewhere a mark makes another letter (バ/パ) or vowel
        kept.append(c)
    return re.sub(r"^(?:the|a|an) ", "", " ".join(words("".join(kept).replace("&", " and "))))


def matches_name(query: str, name: str, artists: Iterable[str] = ()) -> bool:
    """Whether ``name`` (by ``artists``) is ``query`` exactly, or ``<title> by <artist>``."""
    called = key(name)
    if not called:  # a name with nothing to compare is nobody's exact match
        return False
    if called == key(query):
        return True
    title, by, who = query.lower().rpartition(" by ")
    return bool(by and key(who) and called == key(title) and key(who) in {key(a) for a in artists})


def music_name(query: str) -> str | None:
    """The query if it is a short name worth sending out, else None."""
    q = " ".join(query.split())
    words = q.lower().split()
    if (not words or len(words) > MAX_NAME_WORDS or len(q) > MAX_NAME_CHARS or "://" in q or "@" in q
            or re.search(r"\d{5,}", q) or (len(words) >= MIN_CLAUSE_WORDS and _CLAUSE & set(words))):
        return None
    return q


@dataclass(frozen=True)
class Found:
    kind: str
    name: str
    artist: str
    uris: tuple[str, ...]  # played in order
    exact: bool  # the name is what was asked for, not just the best guess

    @property
    def spoken(self) -> str:
        return f"{self.name} by {self.artist}" if self.artist and self.kind in ("track", "album") else self.name


@dataclass
class SpotifyClient:
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)
    market: str = "US"
    timeout: float = 6.0
    opener: Callable[..., Any] = no_redirect_open  # injectable for tests
    clock: Callable[[], float] = time.monotonic
    _token: str = field(default="", repr=False)
    _expires: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _call(self, req: urllib.request.Request, what: str) -> dict[str, Any]:
        try:
            with self.opener(req, timeout=self.timeout) as r:
                out = json.loads(r.read(MAX_BODY))
        except urllib.error.HTTPError as e:
            reason = {429: "Spotify's request limit is used up for now",
                      403: "Spotify refused the app; its owner's account needs Spotify Premium"}.get(e.code)
            if reason is None:
                reason = ("Spotify did not accept the client ID and secret" if e.code == 401 or (what == "token" and e.code == 400)
                          else f"Spotify answered with an error ({e.code})")
            raise SpotifyError(f"{what}: http {e.code}", reason, transient=e.code == 429 or e.code >= 500) from None
        except (urllib.error.URLError, OSError) as e:
            raise SpotifyError(f"{what}: {type(e).__name__}", "Spotify could not be reached", transient=True) from None
        except ValueError:
            raise SpotifyError(f"{what}: not JSON", "Spotify gave an answer I couldn't use") from None
        return out if isinstance(out, dict) else {}

    def _bearer(self) -> str:
        with self._lock:
            if not self._token or self.clock() >= self._expires:
                basic = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
                out = self._call(urllib.request.Request(TOKEN_URL, data=b"grant_type=client_credentials", method="POST", headers={
                    "Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"}), "token")
                if not isinstance(out.get("access_token"), str):
                    raise SpotifyError("token: no access_token", "Spotify did not give an access token")
                self._token, self._expires = out["access_token"], self.clock() + float(out.get("expires_in") or 3600) - 60
            return self._token

    def _search(self, q: str, kinds: tuple[str, ...], limit: int, *, best: bool = False) -> dict[str, Any]:
        params = {"q": q, "type": ",".join(kinds), "market": self.market, "limit": str(limit)} | ({"best_match": "true"} if best else {})
        for attempt in (1, 2):
            bearer = self._bearer()
            try:
                return self._call(urllib.request.Request(f"{SEARCH_URL}?{urllib.parse.urlencode(params)}",
                                                         headers={"Authorization": f"Bearer {bearer}"}), "search")
            except SpotifyError as e:
                if attempt == 2 or not str(e).endswith("401"):
                    raise
                with self._lock:  # the kept token was withdrawn: get a new one, once
                    if self._token == bearer:
                        self._token = ""
        raise AssertionError("unreachable")

    def check(self) -> None:
        """Raise ``SpotifyError`` unless a search works with these credentials."""
        self._search("Miles Davis", ("artist",), 1)

    def find(self, name: str, kind: str | None = None) -> Found | None:
        """The best thing called ``name`` (of ``kind``, when the user said), or None when Spotify has nothing."""
        if kind == "artist":
            return self._artist(name)
        kinds = (kind,) if kind in KINDS else KINDS
        out = self._search(name, kinds, 5, best=len(kinds) > 1)
        best = ((out.get("best_match") or {}).get("items") or [None])[0]
        best = best if isinstance(best, dict) else None
        items = [i for k in kinds for i in (out.get(f"{k}s") or {}).get("items") or [] if isinstance(i, dict)]
        def is_exact(item: dict[str, Any]) -> bool:
            artists = (str(a.get("name") or "") for a in item.get("artists") or [] if isinstance(a, dict))
            return matches_name(name, str(item.get("name") or ""), artists)

        exact = [i for i in items if is_exact(i)]
        # The service's own best match first, when it is what was asked for; then an exact name; then its first guess.
        order = ([best] if best is not None and (best in exact or not exact) else []) + exact + ([best] if best else []) + items
        for item in order:
            if (found := self._found(item, exact=is_exact(item))) is not None:
                return found
        return None

    def _found(self, item: dict[str, Any], *, exact: bool) -> Found | None:
        kind, name, uri = str(item.get("type") or ""), str(item.get("name") or ""), str(item.get("uri") or "")
        if kind == "artist":
            found = self._artist(name)
            return replace(found, exact=exact) if found is not None else None
        artists = item.get("artists") or []
        artist = str(artists[0].get("name") or "") if artists and isinstance(artists[0], dict) else ""
        return Found(kind, name, artist, (uri,), exact) if _URI.fullmatch(uri) and name else None

    def _artist(self, name: str) -> Found | None:
        clean = name.replace('"', " ")
        out = self._search(f'artist:"{clean}"', ("track",), 10)
        uris: list[str] = []
        who = ""
        for t in (out.get("tracks") or {}).get("items") or []:
            names = [str(a.get("name") or "") for a in (t or {}).get("artists") or [] if isinstance(a, dict)]
            match = next((n for n in names if key(n) == key(name)), None)
            if match and _URI.fullmatch(str(t.get("uri") or "")):
                who = who or match
                uris.append(t["uri"])
        return Found("artist", who, "", tuple(uris[:ARTIST_TRACKS]), True) if uris else None
