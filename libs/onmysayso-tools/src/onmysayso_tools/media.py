"""Speaker media tool: play music or an audiobook in a named room, pause, resume, skip, set the volume, say what plays.

Everything goes through ``onmysayso_tools.ha.HaClient.media_call`` (a closed list of media services on configured
``media_player`` entities); nothing here opens a connection except the optional Audiobookshelf client. Which room is
resolved by an exact name from the site's configuration, never by fuzzy matching: an unknown room is an error that lists
the known ones. A speaker that is playing from a TV or line input is never taken over (see ``media.tv``).

Music reaches a speaker through one configured backend: ``music_assistant`` (``music_assistant.search`` with
``?return_response``, then ``music_assistant.play_media`` with the matched URI on a Music Assistant player), ``plex`` (``media_player.play_media`` with a ``plex://`` content id, which a Sonos speaker
resolves itself), ``spotify`` (the name is looked up with ``SpotifyClient`` and its ``spotify:`` URI handed to a Sonos speaker
that has Spotify linked in the Sonos app) or ``none``. ``check_music`` says whether the backend can work at all: a backend that
cannot (a Plex server with no such library) is reported as not set up, not as an error at each request. Audiobooks need the ``audiobookshelf`` section and are off unless it says ``enabled``. Reading an
EPUB aloud is not offered: the schema does not list it.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from onmysayso_protocol import messages as proto_m
from onmysayso_tools.announce import external_input
from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsError
from onmysayso_tools.ha import PLAYER_FREE, AllowlistError, HaClient, HaError
from onmysayso_tools.music_kinds import kind_asked, kind_words, may_be_a_title
from onmysayso_tools.outcome import Changed, Failed, Heard, Looked, Malformed, Unsure, Untried
from onmysayso_tools.spotify import Found, SpotifyClient, SpotifyError, key, matches_name, music_name, words
from onmysayso_tools.stream_proxy import STOP_REPORT_GRACE_S, IterableStreamSource, StreamChunkSource, StreamGrant, StreamRegistry
from onmysayso_voice.transport.wake_gate import PLAIN_STOP_PAUSE

log = logging.getLogger(__name__)

MEDIA_TOOL = "media"
LISTENING_DECISION = "listening_media"
MEDIA_ROOM_DECISION = "media_room"
QUIET_TIMEOUT_S = 20.0
HA_LAG_S = 2.0  # what a speaker reports may be this old
OWN_COMMAND_S = 10.0  # a change this soon after our command was made by it
RESTORE_RETRY_DELAYS_S: tuple[float, ...] = (1.0, 3.0, 10.0)
DEFAULT_MUSIC_DUCK_PCT = 25
VOL_MATCH_TOL = 0.017  # a speaker cuts to whole percents, or has only some thirty steps
RESUME_WITHIN_S = 600.0  # after this a paused book is not started again by itself
MUSIC_BACKENDS: frozenset[str] = frozenset({"music_assistant", "plex", "spotify", "none"})
MUSIC_TYPES: tuple[str, ...] = ("artist", "album", "track", "playlist", "radio")
_MA_KEYS: dict[str, str] = {"artist": "artists", "album": "albums", "track": "tracks", "playlist": "playlists", "radio": "radio"}
_CHANGES: dict[str, bool] = {"play": True, "pause": True, "resume": True, "stop": True, "next": True, "previous": True,
                             "volume": True, "now_playing": False, "suggest_audiobooks": False}  # does the action change something?
ACTIONS: tuple[str, ...] = tuple(_CHANGES)
# How each action is asked for in plain words. A word that is not here or in what was passed on is told to the chat model: it may be
# a second wish ("set a timer"), or how it is wanted ("quietly", "two songs").
_PLAYER = "music song songs track album playlist audiobook book playback speaker speakers it this that the a some my".split()
_PLAIN_WORDS: dict[str, frozenset[str]] = {a: frozenset([*_PLAYER, *w.split()]) for a, w in {
    "play": "play put on start listen to hear by from again of soundtrack movie film show radio station shuffle shuffled artists",
    "pause": "pause hold stop playing", "resume": "resume continue unpause go on play playing keep", "stop": "stop playing",  # not "turn off": with a room's name it is a wish of its own
    "next": "next skip one forward go to", "previous": "previous last back go to one again",
    "volume": "volume turn up down louder quieter softer lower raise make set to percent bit little too loud quiet its is sound more",
}.items()}
RESUMING = "resuming at"
SAME_AGAIN_S = 300.0  # asked for the same words again so soon: more likely the wrong song than a favourite
_AGAIN = re.compile(r"\b(?:again|repeat|replay|one more time|once more|from the (?:start|beginning|top)|start (?:it |that )?over)\b", re.IGNORECASE)
_WORD_HOUR = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:\s+(?:o['’]?clock|fifteen|thirty|forty[- ]five))?(?:\s*[ap]\.?m\.?)?"
_TIME_LIMIT = re.compile(
    r"\b(?:for\s+(?:about\s+|around\s+|the\s+next\s+)?(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|fifteen|twenty|thirty|forty|forty[- ]five|half\s+an?|quarter\s+of\s+an?)\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)|"
    rf"until\s+(?:\d{{1,2}}(?::\d{{2}})?(?:\s*[ap]\.?m\.?)?|{_WORD_HOUR}|midnight|noon|bedtime))\b",
    re.IGNORECASE,
)
_NO_SHUFFLE = re.compile(
    r"\b(?:don['’]t|do\s+not|without|never|no|not|turn\s+off|stop)\s+(?:use\s+|using\s+|on\s+|putting\s+it\s+on\s+)?(?:shuffl(?:e|ing|ed))"
    r"|\bin\s+order\b(?!\s+to\b)|\bno\s+shuffl(?:e|ing)\b",
    re.IGNORECASE,
)
_SHUFFLE_REQ = re.compile(r"\b(?:shuffle|shuffled|on\s+shuffle)\b", re.IGNORECASE)
_QUERY_MARK = "\x00"
_ONLY_ARTIST = re.compile(
    r"\bonly\b(?!\s+(?:in|on|at|for|until|till|once|after|before|if|when|while|during|from|with|without|one|two|three|first|last|today|tonight|now)\b)"
    rf"|\bjust\s+(?:{_QUERY_MARK}|(?:them|him|her|that|this|those)\b)"
    r"|\bnothing\s+(?:but|else)\b|\bkeep\s+playing\b"
    r"|\b(?:don['’]t\s+play\s+)?(?:anybody|anyone|nobody|no\s+one)\s+else\b|\bno\s+other\s+artists?\b",
    re.IGNORECASE,
)
_LIKE_ARTIST = re.compile(
    r"\b(?:something like|music like|songs? like|artists? like|similar to)\b", re.IGNORECASE)


def _parse_play_modifiers(said: str, query: str, rooms: Iterable[str] = ()) -> tuple[bool, bool, bool, str]:
    """Parse ``(wants_shuffle, wants_only, negated_shuffle, time_limit)`` from ``said`` after replacing ``query``
    with a marker and removing room/duration phrases so band names and clauses never trigger artist-only shuffle."""
    if not said:
        return False, False, False, ""
    rem = said.replace(_QUERY_MARK, " ")
    q = query.strip()
    if q:
        variants = [q]
        if q.lower().startswith("the "):
            variants.append(q[4:].strip())
        for v in variants:
            if v:
                rem = re.sub(rf"(?<!\w)(?:the\s+)?{re.escape(v)}(?!\w)", f" {_QUERY_MARK} ", rem, flags=re.IGNORECASE)
    time_limit = ""
    if tm := _TIME_LIMIT.search(rem):
        time_limit = tm.group(0).strip()
        rem = re.sub(rf"(?:\bbut\s+)?(?:\bonly\s+)?{re.escape(tm.group(0))}", " ", rem, flags=re.IGNORECASE)
    rem = re.sub(r"\b(?:only|just)\s+(?:in|on|at)\s+(?:the\s+)?[a-z0-9]+(?:\s+room)?\b", " ", rem, flags=re.IGNORECASE)
    for r in rooms:
        if r.strip():
            rem = re.sub(rf"\b(?:only|just)\s+(?:in|on|at)\s+(?:the\s+)?{re.escape(r.strip())}\b", " ", rem, flags=re.IGNORECASE)
    negated_shuffle = bool(_NO_SHUFFLE.search(rem))
    if negated_shuffle:
        rem = _NO_SHUFFLE.sub(" ", rem)
    wants_shuffle = not negated_shuffle and bool(_SHUFFLE_REQ.search(rem))
    wants_only = not bool(_LIKE_ARTIST.search(rem)) and bool(_ONLY_ARTIST.search(rem))
    return wants_shuffle, wants_only, negated_shuffle, time_limit
# Words that, with the names of the speakers, make a turn one about this skill.
WORDS: tuple[str, ...] = ("play", "pause", "resume", "skip", "music", "song", "album", "track", "playlist", "radio", "audiobook",
                          "volume", "louder", "quieter", "speaker")
REFUSED_SEARCH = Failed("refused: no music search may leave the house on this turn (the conversation holds private content, or this voice may "
                        "not use the web); the speaker controls still work", "no music search may leave the house on this turn")
REFUSED_BOOK = Failed("refused: audiobooks are played for an identified adult only", "I only play audiobooks for an adult I recognize")
NO_BOOKS = Untried("error: audiobook playback is not turned on", "audiobooks are not turned on")
EMPTY_LIBRARY = Untried("The audiobook library is empty.", "the audiobook library is empty")
SPOTIFY_NO_STREAM = Untried(
    "error: Spotify does not let other programs have its sound, so it cannot be played on this device. Name a room of the house to play it there.",
    "Spotify doesn't let other programs have its sound, so I can't play it on this device. Name a room of the house and I'll play it there")
PLEX_NO_STREAM = Untried(
    "error: Plex music cannot be played on this device yet. Name a room of the house to play it there.",
    "I can't play Plex music on this device yet. Name a room of the house and I'll play it there")
NO_STREAM_BACKEND = Untried(
    "error: music cannot be played on this device yet. Name a room of the house to play it there.",
    "I can't play music on this device yet. Name a room of the house and I'll play it there")
NO_SKIPPING = Untried("error: skipping is not possible in what plays on this device", "I can't skip in what plays on this device yet")
DRM_EBOOK_MSG = "that ebook is copy-protected, so I can't read it aloud. If you have an unprotected copy or an audiobook version, I can play that"
GENERIC_MUSIC_MSG = "What would you like to listen to? Name an artist, album, song, playlist, or book."
SATELLITE_PREFIX = "satellite:"
END_MARGIN_S = 15.0
RECHECK_S = 60.0  # how long a "music is not set up" answer stands before the backend is looked at again
_AUDIOBOOK = re.compile(r"\baudio ?books?\b", re.I)
_EBOOK_WORDS = re.compile(r"\be-?books?\b", re.I)
_READ_WORD = re.compile(r"\bread\b", re.I)
_BOOK_WORDS = re.compile(r"\b(?:books?|novel|chapters?|read(?: me| to me| aloud)?)\b", re.I)
_MUSIC_WORDS = re.compile(r"\b(?:some|music|songs?|albums?|tracks?|artists?|band|playlists?|radio|station|soundtrack|spotify)\b", re.I)
_EXPLICIT_MUSIC = re.compile(r"\b(?:songs?|albums?|tracks?|artists?|band|playlists?|radio|station|soundtrack|spotify)\b", re.I)
_HERE_NAMED = re.compile(r"^(?:here|this|self|current|(?:this|my) (?:device|call|speaker|computer|laptop|phone|browser))$", re.I)
_HERE_DEVICE = re.compile(r"\b(?:(?:on|in|to|through) (?:this|my) (?:device|call|speaker|computer|laptop|phone|browser)|this (?:device|call)|"
                          r"(?:device|phone|computer|laptop|tablet|speaker|call|thing|one) (?:that |which )?(?:i'm|i am|we're|we are) (?:talking|speaking|calling))", re.I)
_HERE_SAID = re.compile(r"\b(?:right here|here|where i am)\b", re.I)
_BY_AUTHOR = re.compile(r"\bby\s+[a-z0-9]", re.I)
_PLAIN_AUDIO_URL = re.compile(r"https?://\S+", re.I)
_ROOM = re.compile(r"[a-z0-9 ]{1,40}")
_ENTITY = re.compile(r"media_player\.[a-z0-9_]{1,80}")
_SENSOR = re.compile(r"sensor\.[a-z0-9_]{1,80}")


@dataclass(frozen=True)
class CallerTarget:
    """The satellite that asked this turn, when it may receive a direct ``/stream/<token>`` audio stream."""

    session_id: str
    device_id: str
    can_play: bool
    in_house: bool = True
    label: str = "this device"
    room: str = ""
    owner: str = ""
    send_play: Callable[[proto_m.StreamPlay], None] | None = None
    send_control: Callable[[proto_m.StreamControl], None] | None = None

    @property
    def entity(self) -> str:
        return f"{SATELLITE_PREFIX}{self.session_id}"


@dataclass(frozen=True)
class _SatMeta:
    device_id: str
    room: str  # raw id for ("!", "#"), normalized room key for house rooms, "" when none
    label: str
    owner: str


def _norm_sat_room(room: str | None) -> str:
    raw = room.strip() if isinstance(room, str) else ""
    if not raw:
        return ""
    return raw if raw.startswith(("!", "#")) else _room_key(raw)


def _near_end(pos_s: float, expected_len_s: float) -> bool:
    """True only when ``pos_s`` is close to ``expected_len_s`` so an early stop or IDLE never counts as ended."""
    if expected_len_s <= 0:
        return False
    return pos_s >= expected_len_s - min(END_MARGIN_S, expected_len_s * 0.1)


@dataclass(frozen=True)
class EbookItem:
    item_id: str
    title: str
    author: str
    protected: bool = False


class EbookBackend(Protocol):
    """Interface for local EPUB reading (implemented by ``onmysayso_books.shelf.EbookShelf``)."""

    def search(self, query: str, limit: int = 4) -> list[Any]: ...

    def get(self, item_id: str) -> Any: ...

    def stream_chapter(self, entry: Any, *, chapter_index: int | None = None,
                       marks_key: str = "", on_done: Callable[[float], None] | None = None) -> tuple[str, Iterable[bytes], int, int]: ...

    def heard(self, item_id: str, chapter_index: int, position_s: float, *, ended: bool, marks_key: str = "") -> None: ...

    def problem(self) -> str: ...


StreamOpener = Callable[[Found | str, str], StreamChunkSource]


def _is_generic_music(query: str, *, origin: str = "") -> bool:
    """True for requests with no title, artist or genre ("some music", "music", "a song", "something")."""
    if origin:
        return False
    low = query.replace("\u2019", "'").lower()
    if any(sep in low for sep in (" by ", " from ", "'s ")):
        return False
    toks = _bare(query)
    return bool(toks) and toks <= (_ANYTHING | _KINDS | _SMALL)


def _of_kind(style: str, name: str) -> bool:
    """Whether a playlist or station of this name is of that kind."""
    return set(kind_words(style)) <= set(kind_words(name))


def _titled_so(name: str, query: str) -> bool:
    """``name`` is these words, "the" and "my" included, beside a guest or an edition: "My House (Remastered)"."""
    return words(re.sub(r"[(\[].*?[)\]]| [-\u2013\u2014] .*", " ", name)) == words(query)


def _percent(pct: float) -> str:
    return f"{max(1, round(pct))} percent"


def _when(at: float) -> str:
    """", read today" and the like, without saying "read" of something listened to."""
    if at <= 0:
        return ""
    then, now = time.localtime(at), time.localtime()
    if then[:3] == now[:3]:
        return " from today"
    days = max(1, int((time.time() - at) // 86400))
    return " from yesterday" if days == 1 else f" from {days} days ago"


def _named_as_book(said: str, query: str) -> tuple[bool, bool]:
    """Whether the title itself was called an audiobook, or an ebook ("the audiobook Dune", "Dune as an e-book"). The word
    elsewhere in the sentence ("stop the audiobook and play jazz") says nothing about this title."""
    title = re.sub(r"^(?:the|a|an) ", "", _plain(query))
    if not title or re.search(r"\b(?:audio ?|e ?)books?\b", title):
        return False, False

    def called(word: str) -> bool:
        return bool(re.search(rf"\b{word}(?: version| copy)?(?: of| called| named)?(?: the| a| an)? {re.escape(title)}\b|"
                              rf"\b{re.escape(title)}(?: as an?| the| on)? {word}\b", _plain(said)))

    ebook = called("e ?book")
    return called("audio ?book") and not ebook, ebook


def _is_resembling_only(query: str, found: Found, *, origin: str = "") -> bool:
    """True when ``found`` only resembles ``query`` rather than matching it (offer, don't play)."""
    if found.exact or origin:
        return False
    low = query.replace("\u2019", "'").lower()
    if any(sep in low for sep in (" by ", " from ", "'s ")):
        return False
    if found.kind == "playlist":
        return False
    if _OTHER_VERSION.search(query):
        return False
    asked = _bare(query) - _ANYTHING - _SMALL
    if not asked:
        return False
    if found.kind == "artist" and asked <= _bare(found.name):
        return False
    if found.kind == "album" and (asked - _ALBUM_WORDS) and (asked - _ALBUM_WORDS) <= _bare(found.name):
        return False
    if found.artist and (asked & _bare(found.artist)):
        rest = asked - _bare(found.artist) - {"no", "number"}
        if rest and rest <= _bare(found.name):
            return False
    said_spellings = (
        "".join(key(query).split()),
        "".join(w for w in key(query).split() if w not in _ANYTHING),
    )
    if any(_alike(q, "".join(key(n).split())) for q in said_spellings for n in (found.name, f"{found.name} {found.artist}")):
        return False
    return True


def _is_satellite(entity: str) -> bool:
    return entity.startswith(SATELLITE_PREFIX)


def _ma_name(query: str) -> str | None:
    """``music_name``, which also lets a long title pass with who it is by: each part is a short name."""
    title, by, artist = query.rpartition(" by ")
    if by and music_name(title) and music_name(artist) and len(artist.split()) <= 4 and len(query.split()) <= MOST_SENT:
        return " ".join(query.split())
    return music_name(query)


# A stop or a pause that can only be about what plays. Anything more in the sentence is for the model.
_PLAIN = PLAIN_STOP_PAUSE
_SAT_ITEM = r"(?: (?:it|that|(?:the |this |my )?(?:music|song|track|book|audiobook|ebook|playback)))?"
_PLAIN_SAT_RESUME = re.compile(rf"(?:resume|continue|unpause|carry on|go on|keep (?:playing|reading)|play){_SAT_ITEM}")
_PLAIN_SAT_VOL_UP = re.compile(r"(?:(?:a (?:bit|little) )?louder|(?:turn|bring|put)(?: it)? up|volume up|raise(?: the)? volume|make it louder)")
_PLAIN_SAT_VOL_DOWN = re.compile(r"(?:(?:a (?:bit|little) )?(?:quieter|softer|lower)|(?:turn|bring|put)(?: it)? down|volume down|lower(?: the)? volume|make it (?:quieter|softer))")


# What this tool does is heard when it works: "One moment" before it would only be in the way, unless it takes really long.
HEARD_AFTER_S = {MEDIA_TOOL: 4.0}


def say_stopped(out: str) -> str:
    """What is said after a plain local media control ("stop", "pause", "louder", "carry on")."""
    if isinstance(out, (Changed, Untried)):
        return str(out)
    return f"Sorry, {out.said if isinstance(out, Failed) else 'I may not stop that for you'}."


def _unheard(out: Untried) -> Untried:
    out.nothing_by_name = True
    return out


class BookOffer(str):
    """A result that lists audiobooks to choose from: only right after one does "pick one" mean a book.

    ``said``: what may be said aloud where the text is instructions to the chat model."""

    said = ""

    def __new__(cls, text: str, said: str = "") -> BookOffer:
        out = super().__new__(cls, text)
        out.said = said
        return out


def changes(args: Mapping[str, Any]) -> bool:
    """Whether this call is there to change something. An unknown action counts as one."""
    return _CHANGES.get(str(args.get("action")), True)


def _log_reason(e: Exception) -> str:
    """Why it failed, fit for the log: a service's own words may quote what somebody asked to play, so not those."""
    status = getattr(e, "status", None)
    return f"http {status}" if status else str(getattr(e, "reason", "not allowed"))


def _room_key(text: str) -> str:
    return re.sub(r"^(?:the|my)\s+", "", " ".join(re.findall(r"[a-z0-9]+", (text or "").lower())))


def spoken_title(title: str) -> str:
    """A library title as a person says it: a shelf mark in front ("D: Heavy Water") is dropped."""
    return re.sub(r"^\w{1,2}: +", "", title).strip() or title


def _title_key(title: str) -> str:
    """The main title for an exact comparison: no shelf mark, subtitle, case, punctuation or leading article."""
    main = re.split(r": | - | \(", spoken_title(title), maxsplit=1)[0]
    return re.sub(r"^(?:the|a|an) ", "", _plain(main.replace("&", " and ")))


def _is_called(book: AbsBook, query: str) -> bool:
    """``query`` is the book's main title, or the title "by" a name its author shares ("Stand by Me" is not The Stand)."""
    title, by, author = query.rpartition(" by ")
    return _title_key(book.title) == _title_key(query) or bool(
        by and _title_key(book.title) == _title_key(title) and set(_plain(author).split()) & set(_plain(book.author).split()))


def _plain(text: str) -> str:
    return " ".join(words(text))


# Words that say what kind of thing is wanted, or that people add to a title without meaning them as part of it.
_FILLERS = frozenset("this is the a an and from by of in song track single album music soundtrack ost score original movie film show "
                     "series musical game version cast".split())
_OTHER_VERSION = re.compile(r"\b(?:a ?cappella|acapella|acoustic|cover|karaoke|instrumental|sing[- ]along|inspired by|tribute|remix|live|sped up|"
                            r"slowed|nightcore|rock version|demo|made famous)\b", re.IGNORECASE)
_ANYTHING = _FILLERS | frozenset("some any something anything songs tracks albums hits tunes stuff best top great greatest good "
                                   "more new newest latest recent old older early popular famous biggest classic classics favorite "
                                   "favourite random few bit lot mix playlist radio kind sort play".split())
_KINDS = frozenset("song songs music track tracks album albums hits tunes playlist something anything everything stuff".split())  # "love songs": a kind of thing, no title
_SMALL = frozenset("for to me my with".split())  # "music for cooking"
_ALBUM_WORDS = frozenset("album soundtrack ost score".split())
_ALIKE = 0.8  # "Pink" and "P!nk", "The Weekend" and "The Weeknd", "Rapsody" and "Rhapsody"
_WELL_BACKED = 3  # so many other hits by the same people: the search is sure whom it means, and more say no more
_ENOUGH = 0.6  # of the words asked for: "The Sound of Music" is not the song "Sound"
MOST_SENT = 12  # words of a title and what it is from together


_NUMBERS = {w: str(n) for n, both in enumerate((
    "one first", "two second", "three third", "four fourth", "five fifth", "six sixth", "seven seventh", "eight eighth", "nine ninth"), 1)
    for w in both.split()}


def _bare(text: str) -> frozenset[str]:
    """The words of a name as compared: no accents, case or punctuation, "&" is "and", and "symphony number five" is "No. 5"."""
    return frozenset(_NUMBERS.get(w, w) for w in key(text).split())


def _alike(a: str, b: str) -> bool:
    return bool(a and b) and difflib.SequenceMatcher(None, a, b).ratio() >= _ALIKE


@dataclass(frozen=True)
class _Hit:
    kind: str
    rank: int
    found: Found
    title: frozenset[str]  # the words of its name, without what stands in brackets or after a dash
    says: frozenset[str]  # all its words: name, version, artists, album
    run: str  # the same without spaces: "K-pop" is "KPop"
    by: frozenset[str]  # its artists, one by one
    album: str
    other_version: bool
    artists: frozenset[str] = frozenset()  # full artist names as compared (no split on "&")

    @property
    def self_titled(self) -> bool:
        return self.title - _FILLERS <= frozenset(" ".join(self.by).split())

    def is_from(self, origin: str) -> bool:
        """It names ``origin`` somewhere, or its artist or album is spelled nearly like it."""
        wanted = [w for w in key(origin).split() if w not in _FILLERS] or key(origin).split()
        run = "".join(wanted)
        return bool(run) and (set(wanted) <= self.says or run in self.run
                              or any(_alike(run, "".join(n.split())) for n in (*self.by, self.album)))

    def is_near(self, wanted: frozenset[str], query: str) -> bool:
        """Spelled nearly like it, or most of the words that say something are about it ("relaxing piano for dinner"). An artist only
        by the spelling or when all of it is in the name ("Beethoven"): sharing a word with a name says nothing."""
        asked, name = wanted - _ANYTHING - _SMALL or wanted, self.found.name
        said = key(query).split()
        spellings = ("".join(said), "".join(w for w in said if w not in _ANYTHING))  # "some Pink songs" is "Pink"
        if any(_alike(q, "".join(key(n).split())) for q in spellings for n in (name, f"{name} {self.found.artist}")):
            return True
        return asked <= self.title if self.kind == "artist" else len(asked & self.says) >= _ENOUGH * len(asked)

    def is_called_about(self, wanted: frozenset[str], query: str) -> bool:
        """For a hit already known to be from the right place: a part of a longer title, or nearly the same, will do."""
        name = "".join(key(re.sub(r"[(\[].*?[)\]]| [-\u2013\u2014] .*", " ", self.found.name)).split())
        return self.title <= wanted or wanted <= self.says or _alike("".join(key(query).split()), name)

    def fits(self, wanted: frozenset[str]) -> bool:
        """Its title is among the words asked for, those words are mostly about it, and the rest of them says nothing."""
        return (bool(self.title - _FILLERS) and self.title <= wanted and wanted - self.says <= _FILLERS
                and len(wanted & self.says) >= _ENOUGH * len(wanted))


def _ma_hits(results: Mapping[str, list[dict[str, Any]]], query: str, mtype: str | None) -> list[_Hit]:
    """What Music Assistant found, in the order of the categories and its own order in each."""
    hits: list[_Hit] = []
    for kind in (mtype,) if mtype in _MA_KEYS else tuple(_MA_KEYS):
        for rank, item in enumerate(results.get(_MA_KEYS[kind]) or ()):
            uri, name = item.get("uri"), item.get("name")
            if not (isinstance(uri, str) and uri.strip() and isinstance(name, str) and name.strip()):
                continue
            artists = item.get("artists")
            names = [str(a.get("name") or "").strip() for a in artists if isinstance(a, dict)] if isinstance(artists, list) else []
            raw_type = item.get("media_type")
            item_kind = raw_type if isinstance(raw_type, str) and raw_type in _MA_KEYS else kind
            album = item.get("album")
            version = str(item.get("version") or "")
            whose = [name] if item_kind == "artist" else names
            about = " ".join([name, version, *names, str(album.get("name") or "") if isinstance(album, dict) else ""])
            hits.append(_Hit(
                kind=item_kind, rank=rank,
                found=Found(item_kind, name.strip(), names[0] if names else "", (uri.strip(),), matches_name(query, name, names)),
                title=_bare(re.sub(r"[(\[].*?[)\]]| [-\u2013\u2014] .*", " ", name)) or _bare(name), says=_bare(about) | frozenset(words(about)),
                run="".join(key(about).split()),
                by=frozenset(key(part) for n in whose for part in re.split(r"[,&;]", n) if key(part)),
                album=key(str(album.get("name") or "")) if isinstance(album, dict) else "",
                other_version=bool(_OTHER_VERSION.search(f"{name} {version}")),
                artists=frozenset("".join(key(n).split()) for n in whose if key(n))))
    return hits


def _by_artist(hit: _Hit, artist: str) -> bool:
    return bool(artist) and any(_alike(artist, a) for a in hit.artists)


def _artist_in_query(query: str, hits: list[_Hit]) -> bool:
    return " by " in query.lower() and not any(key(h.found.name) == key(query) for h in hits if h.kind == "track")


def _ma_pick(results: Mapping[str, list[dict[str, Any]]], query: str, mtype: str | None, origin: str = "",
             known_for: str = "") -> Found | None:
    """The hit that is meant. For nearly every title there is somebody unknown who is called exactly that, or has a single of that
    name, so an exact name alone does not decide: what counts is whether other songs and albums among the hits are by the same
    people. "Radiohead" is the band, "Let It Be" is not an artist, and "This Is What It Sounds Like" is the film song "What It
    Sounds Like". A title that only fits needs that; an exact one does not, when nothing better backed is there.
    ``origin``, the film, album or artist it is from: only a hit that says so, or None. ``known_for``: hint only."""
    hits, wanted, source = _ma_hits(results, query, mtype), _bare(query), _bare(origin) - _FILLERS
    asked_other = bool(_OTHER_VERSION.search(query))
    hint_run = ("".join(key(known_for).split()) if mtype in (None, "track") and not source and not asked_other
                and not _artist_in_query(query, hits) else "")

    def is_hinted(hit: _Hit) -> bool:
        return bool(hint_run) and hit.kind == "track" and hit.found.exact and not hit.other_version and _by_artist(hit, hint_run)

    def theirs_count(hit: _Hit) -> int:
        others = (o for o in hits if o is not hit and o.kind in ("track", "album"))
        return sum(bool(o.by & hit.by) for o in others)

    def backing(hit: _Hit) -> int:
        return min(_WELL_BACKED, theirs_count(hit))

    def order(hit: _Hit) -> tuple[bool, bool, int, bool, int]:
        return hit.other_version and not asked_other, not is_hinted(hit), -backing(hit), hit.kind != "track", hit.rank

    songs = [h for h in hits if h.kind in ("track", "album")]
    if source and source != wanted - _FILLERS:
        named = [h for h in songs if h.is_from(origin)]
        whose = "".join(key(origin).split())  # "Pink" is P!nk before it is Pink Floyd
        theirs = [h for h in named if any(_alike(whose, "".join(n.split())) for n in h.by)]
        called = [h for h in named if h.found.exact]
        clear = called or ([] if wanted <= _ANYTHING else [h for h in named if h.title <= wanted or h.fits(wanted | source)]
                           or [h for h in named if h.is_called_about(wanted, query)])
        if clear:
            return min(clear, key=lambda h: (h not in theirs, *order(h))).found
        named = theirs or named
        if wanted <= _ANYTHING or wanted & _KINDS:  # "some songs", "love songs" by somebody, "the soundtrack" of a film
            run = "".join(key(origin).split())

            def nearness(h: _Hit) -> float:
                return difflib.SequenceMatcher(None, run, "".join(key(h.found.name).split())).ratio()

            people = [h for h in hits if h.kind == "artist" and (source <= h.title or nearness(h) >= _ALIKE)]
            # Somebody called that comes before one whose name only contains it, unless that one is far better known.
            most = max(map(theirs_count, people), default=0)
            people.sort(key=lambda h: (nearness(h) < _ALIKE or 2 * theirs_count(h) < most, -backing(h), -nearness(h), h.rank))
            known = [h for h in people if backing(h)]  # an unknown artist called "Frozen" does not sing the songs of the film
            if known and not wanted & _ALBUM_WORDS:
                return known[0].found
            albums = sorted((h for h in named if h.kind == "album"), key=order)
            best = next(iter(albums or known or sorted(named, key=order) or people), None)
            return best.found if best is not None else None
        return None
    exact = [h for h in hits if h.found.exact]
    if exact and " by " in query.lower():
        return min((h for h in songs if h.found.exact), key=order, default=exact[0]).found
    if not exact and wanted & _KINDS and not wanted & _ALBUM_WORDS:  # "Fleetwood Mac music" is not the album "Fleetwood Mac"
        makers = [h for h in hits if h.kind == "artist" and h.title - _FILLERS == wanted - _ANYTHING and backing(h)]
        if makers:
            return min(makers, key=order).found
    listed = any(h.kind == "playlist" for h in exact)  # "This Is Queen" is the playlist, not the album "Queen"
    fits = sorted((h for h in songs if h.found.exact or (
        h.fits(wanted) and (backing(h) == _WELL_BACKED or not exact) and not (listed and h.self_titled))), key=order)
    artist = next((h for h in exact if h.kind == "artist"), None)
    # A hint names one song; "Kiss" is still the band, when the other hits show how well known it is.
    if artist is not None and (not fits or backing(artist) >= (_WELL_BACKED if is_hinted(fits[0]) else max(1, backing(fits[0])))):
        return artist.found
    best = next(iter(fits), None) or next(iter(exact), None)
    if best is None:  # "some songs by Adele", "the songs from Frozen", all of it in the query
        for middle in (" by ", " from "):
            what, found_it, whose = query.lower().rpartition(middle)
            if found_it and what.strip() and whose.strip() and (named_hit := _ma_pick(results, what, mtype, whose)) is not None:
                return named_hit
        whose, found_it, what = query.replace("\u2019", "'").partition("'s ")  # "Pink's new album"
        if found_it and what.strip() and whose.strip() and (named_hit := _ma_pick(results, what, mtype, whose)) is not None:
            return named_hit
        best = next((h for h in hits if h.is_near(wanted, query)), None)
    return best.found if best is not None else None  # nothing like it: a search always finds something, which is no reason to play it


@dataclass(frozen=True)
class TvSource:
    """How to tell whether a room's speaker, when its source is the TV, is really playing the TV."""

    player: str | None = None        # media_player.<x>: the TV or streaming box
    input_sensor: str | None = None  # sensor.<y>: audio input format ("no input connected" means free)

    def __post_init__(self) -> None:
        if self.player is None and self.input_sensor is None:
            raise ValueError("media.tv entry must set player, input_sensor, or both")
        if self.player is not None and not _ENTITY.fullmatch(self.player):
            raise ValueError("media.tv player must be a media_player.<name> entity")
        if self.input_sensor is not None and not _SENSOR.fullmatch(self.input_sensor):
            raise ValueError("media.tv input_sensor must be a sensor.<name> entity")


def parse_tv(raw: Any) -> dict[str, TvSource]:
    """Validate the ``media.tv`` mapping: room -> ``{"player"?, "input_sensor"?}``."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("media.tv must map a room of media.speakers to an object with player and/or input_sensor")
    out: dict[str, TvSource] = {}
    for room, entry in raw.items():
        if not isinstance(room, str) or not isinstance(entry, dict) or set(entry) - {"player", "input_sensor"}:
            raise ValueError("media.tv must map a room name to an object with player and/or input_sensor")
        key = room.strip().lower()
        if key in out:
            raise ValueError(f"media.tv lists room {key!r} more than once")
        vals: dict[str, str | None] = {}
        for field_name in ("player", "input_sensor"):
            val = entry.get(field_name)
            if val is not None and not isinstance(val, str):
                raise ValueError(f"media.tv[{key!r}].{field_name} must be an entity id string")
            vals[field_name] = val.strip() if isinstance(val, str) else None
        out[key] = TvSource(player=vals["player"], input_sensor=vals["input_sensor"])
    return out


@dataclass(frozen=True)
class MediaConfig:
    speakers: Mapping[str, str]  # room name (lowercase) -> media_player entity
    default_room: str
    music_backend: str = "none"  # music is off until the site names a backend
    plex_library: str = "Music"  # plex backend: the Plex music library's name
    max_volume: int = 70  # percent; a spoken request never goes above this
    volume_step: int = 10  # percent, for "louder" / "quieter"
    aliases: Mapping[str, str] = field(default_factory=dict)  # another spoken name -> a room of ``speakers`` ("sonos")
    audiobooks: bool = False  # needs ``AbsClient``; off unless the site turns it on
    tv: Mapping[str, TvSource] = field(default_factory=dict)  # room of ``speakers`` -> how to tell whether its TV is playing

    def __post_init__(self) -> None:
        if not self.speakers:
            raise ValueError("media.speakers must name at least one room")
        for room, ent in self.speakers.items():
            if not _ROOM.fullmatch(room) or room != _room_key(room):
                raise ValueError(f"media.speakers room {room!r} must be lowercase words, single-spaced, not starting with the or my")
            if not _ENTITY.fullmatch(ent):
                raise ValueError(f"media.speakers[{room!r}] must be a media_player.<name> entity")
        for name, room in self.aliases.items():
            if not _ROOM.fullmatch(name) or name != _room_key(name) or name in self.speakers:
                raise ValueError(f"media.aliases {name!r} must be lowercase words that are not already a room")
            if room not in self.speakers:
                raise ValueError(f"media.aliases[{name!r}] must be one of media.speakers")
        for room, src in self.tv.items():
            if room not in self.speakers:
                raise ValueError(f"media.tv[{room!r}] must be one of media.speakers")
            if not isinstance(src, TvSource):
                raise ValueError(f"media.tv[{room!r}] must be a TvSource")
        if self.default_room not in self.speakers:
            raise ValueError("media.default_room must be one of media.speakers")
        if self.music_backend not in MUSIC_BACKENDS:
            raise ValueError(f"media.music.backend must be one of {sorted(MUSIC_BACKENDS)}")
        if not 1 <= self.max_volume <= 100 or not 1 <= self.volume_step <= 50:
            raise ValueError("media.max_volume is 1-100 and media.volume_step is 1-50")


def _attrs(state: Mapping[str, Any]) -> Mapping[str, Any]:
    attrs = state.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def media_schema(config: MediaConfig, *, ebooks: bool = False) -> dict[str, Any]:
    kinds = ["music"] + (["audiobook"] if config.audiobooks else []) + (["ebook"] if ebooks else [])
    actions = [a for a in ACTIONS if config.audiobooks or a != "suggest_audiobooks"]
    also = {r: sorted(a for a, room in config.aliases.items() if room == r) for r in config.speakers}
    rooms = ", ".join(r + (f" (also called {', '.join(also[r])})" if also[r] else "") for r in sorted(config.speakers))
    books = ("kind=audiobook is for a book: use it when the user has been talking about audiobooks. suggest_audiobooks says "
             "which books there are (never say there are none without it). To pick one for the user, play kind=audiobook "
             "with pick=true. " if config.audiobooks else "")
    ebook_note = ("kind=ebook reads a local ebook aloud chapter by chapter on the asking device. " if ebooks else "")
    hint = ("For a song named without an artist, film or album, set known_for to the artist of its best-known recording if you know one. "
            if config.music_backend == "music_assistant" else "")
    return {"type": "function", "function": {
        "name": MEDIA_TOOL,
        "description": (
            "Play music or a book, and control what is playing. action=play needs kind and "
            "query (an artist, album, song, playlist, or book title; leave query as 'music' when none was named). Other actions: pause, resume, stop, next, "
            "previous, volume (level 0-100, or change=up/down), now_playing. Pass room='here' when the user asks "
            "for this device or this call; pass a room name only when the user named one; otherwise leave room out. "
            f"Rooms: {rooms}. {books}{ebook_note}{hint}If it fails, do not retry in another room; tell the user the reason it gives. "
            "Say briefly what you did, naming the room when it is not the user's room; never read out ids or URLs."),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": actions},
            "kind": {"type": "string", "enum": kinds},
            "query": {"type": "string", "description": "what to play, in the user's words"},
            **({"from": {"type": "string", "description": "music only: the film, show, game, album or artist it is from. Always give "
                         "it when the user said one, and keep it out of query"},
                "known_for": {"type": "string", "description": "song only: for a song named without an artist, film or album, "
                              "the artist of its best-known recording if you know one (a hint only)"},
                "shuffle": {"type": "boolean", "description": "music only: shuffle the artist's tracks"},
                "only": {"type": "boolean", "description": "music only: play only this artist on shuffle and repeat"},
                "radio_mode": {"type": "boolean", "description": "music only: true for 'something like <artist>', false to stay on the artist"}}
               if config.music_backend == "music_assistant" else {}),
            "media_type": {"type": "string", "enum": list(MUSIC_TYPES),
                           "description": "music only: what the query names, when the user said (an album, a playlist)"},
            "item_id": {"type": "string", "description": "audiobook only: an id returned by an earlier ambiguous search"},
            **({"pick": {"type": "boolean", "description": "audiobook only: choose a book for the user"}} if config.audiobooks else {}),
            "room": {"type": "string"},
            "level": {"type": "integer", "description": "volume percent"},
            "change": {"type": "string", "enum": ["up", "down"]}},
            "required": ["action"]}}}


@dataclass(frozen=True)
class ListeningMediaFacts:
    """Plain input facts for the ``listening_media`` policy decision."""

    kind: Literal["audiobook", "music"]
    room: str
    source: str


@dataclass(frozen=True)
class ListeningMediaOutcome:
    """Plain output of ``listening_media``: pause, duck music to ``percent`` of its volume, or do nothing."""

    action: Literal["none", "pause", "volume"]
    percent: int


def decide_listening_media(facts: ListeningMediaFacts) -> ListeningMediaOutcome:
    """Built-in default: pause an audiobook, turn music down to 25 percent of its current volume; only for a wake word or the button.
    In the moment of listening after something began, the microphone takes the music itself for speech."""
    if facts.source == "speech":
        return LISTENING_MEDIA_FALLBACK
    if facts.kind == "audiobook":
        return ListeningMediaOutcome(action="pause", percent=0)
    return ListeningMediaOutcome(action="volume", percent=DEFAULT_MUSIC_DUCK_PCT)


LISTENING_MEDIA_FALLBACK = ListeningMediaOutcome(action="none", percent=0)


@dataclass(frozen=True)
class MediaRoomFacts:
    """Facts for the ``media_room`` policy decision."""
    room_known: bool
    room_has_speaker: bool
    has_default_room: bool
    private_room: bool
    action_kind: Literal["start", "control", "read"]
    single_speaker: bool = False
    outside: bool = False  # a call or a chat: who asks is not in a room of the house, and named none


@dataclass(frozen=True)
class MediaRoomOutcome:
    """Outcome of ``media_room``: ask first, use the default room, or refuse."""
    action: Literal["ask", "default_room", "refuse"]


MEDIA_ROOM_FALLBACK = MediaRoomOutcome(action="refuse")


def decide_media_room(facts: MediaRoomFacts) -> MediaRoomOutcome:
    """Default: never in the house for somebody outside it who named no room; a lone speaker with no known room uses
    default_room; no default refuses; else ask."""
    if facts.room_has_speaker:
        return MediaRoomOutcome(action="default_room")
    if facts.outside or not facts.has_default_room:
        return MEDIA_ROOM_FALLBACK
    return MediaRoomOutcome(action="default_room" if not facts.room_known and facts.single_speaker else "ask")


@dataclass(frozen=True)
class _OwnModes:
    """Previous repeat/shuffle values to restore after WE changed them (``None`` means we did not change that mode)."""

    repeat_prev: str | None = None
    shuffle_prev: bool | None = None
    repeat_set: str = "all"
    shuffle_set: bool = True


@dataclass(frozen=True)
class MediaAction:
    """Exact resolved play call ready to run on yes (no new search or word parsing)."""
    room: str
    entity: str
    kind: Literal["music", "audiobook", "ebook"] = "music"
    title: str = ""
    found: Found | None = None
    item_id: str = ""
    query: str = ""
    media_type: str | None = None
    needs_egress: bool = False
    elsewhere: bool = False
    shuffle: bool = False
    only: bool = False
    radio_mode: bool | None = None
    time_limit: str = ""


class ConfirmAsk(Looked):
    """Tool question carrying the exact action to run on yes."""
    confirm: tuple[str, dict[str, Any]]

    def __new__(cls, text: str, action: MediaAction) -> ConfirmAsk:
        out = super().__new__(cls, text)
        out.confirm = (MEDIA_ROOM_DECISION, {"_exact": action})
        return out


class _Followup(str):
    asked_rooms: tuple[str, ...]

    def __new__(cls, text: str, rooms: tuple[str, ...]) -> _Followup:
        out = super().__new__(cls, text)
        out.asked_rooms = rooms
        return out


_PLACE = re.compile(r"\b(?:(?:in|on|at)\s+the\s+([a-z0-9]+)|over\s+there)\b", re.I)


_NO_PLACE = frozenset(("morning", "afternoon", "evening", "night", "meantime", "background", "speaker", "speakers"))


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _has_name(said: str, name: str) -> bool:
    toks, target = re.findall(r"[a-z0-9]+", (said or "").lower()), _compact(name)
    return bool(target) and any("".join(toks[i:j]) == target for i in range(len(toks)) for j in range(i + 1, min(len(toks), i + 5) + 1))


def _valid_vol(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return float(raw)


def _near_vol(a: float | None, b: float | None, tol: float = VOL_MATCH_TOL) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def _stored_content_id(val: Any) -> str | None:
    if not isinstance(val, str) or not (text := val.strip()):
        return None
    parts = urllib.parse.urlsplit(text)
    if parts.scheme in ("http", "https"):
        return parts.path or None
    return text


def _stamp(raw: Any) -> datetime | None:
    try:
        when = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def _raw_state(state: Mapping[str, Any]) -> str:
    return str(state.get("state") or "").strip().lower()


def _norm_attr(attrs: Mapping[str, Any], name: str) -> str:
    return str(attrs.get(name) or "").strip().lower()


def _name_matches(a: str, b: str) -> bool:
    x, y = set(key(a).split()), set(key(b).split())
    return bool(x and y) and (x <= y or y <= x)


@dataclass
class _Music:
    uris: tuple[str, ...]
    kind: str
    title: str = ""
    origin: dict[str, str] = field(default_factory=dict)  # the source, app and queue it plays from, once seen

    def named_by(self, attrs: Mapping[str, Any]) -> bool:
        """False when the speaker names something else than this. A list or a station may not be named at all: True."""
        if any(now and self.origin.get(name, now) != now for name in _ORIGIN for now in (_norm_attr(attrs, name),)):
            return False
        if self.kind == "track":
            title = str(attrs.get("media_title") or "").strip()
            return attrs.get("media_content_id") in self.uris or not title or key(title) == key(self.title)
        reported = str(attrs.get(_NAMED_IN.get(self.kind, "")) or "").strip()
        return not reported or _name_matches(self.title, reported)


_ORIGIN = ("source", "app_name", "active_queue", "queue_id")
_NAMED_IN = {"artist": "media_artist", "album": "media_album_name", "playlist": "media_playlist"}


@dataclass
class _Quiet:
    """A speaker that we turned down or paused while somebody speaks. ``volume`` and ``resume`` are what is owed to it."""
    entity: str
    volume: float | None = None  # to go back to
    quiet_volume: float | None = None  # what we set instead
    resume: bool = False  # it was playing, so it goes on
    at: float = 0.0  # when we made it quiet
    content_id: str | None = None
    source: str = ""
    app_name: str = ""
    holders: set[str] = field(default_factory=set)  # who is listening; nobody: it is being put back
    changed: bool = False  # somebody asked for something since, so it may be loud again

    @property
    def settled(self) -> bool:
        return self.volume is None and not self.resume

    def saved(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if k not in ("entity", "holders", "changed")}


class _Timer(Protocol):
    def cancel(self) -> None: ...


def _later(seconds: float, then: Callable[[], None]) -> _Timer:
    timer = threading.Timer(seconds, then)
    timer.daemon = True
    timer.start()
    return timer


@dataclass
class _Playing:
    item_id: str
    track_start_s: float
    duration_s: float
    url: str  # what we queued: only a speaker still playing THIS is playing the book
    track_duration_s: float = 0.0
    keep_s: float = 0.0  # the saved place in the track that it did not start from: nothing before it is saved over it


def _same_track(reported: Any, queued: str) -> bool:
    """The speaker reports the track we queued (compared by path: HA may add or drop a query string or host)."""
    return isinstance(reported, str) and urllib.parse.urlsplit(reported).path == urllib.parse.urlsplit(queued).path != ""


def _listed(books: list[AbsBook]) -> str:
    names = [spoken_title(b.title) for b in books]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class MediaTool:
    ha: HaClient
    config: MediaConfig
    abs: AbsClient | None = None
    spotify: SpotifyClient | None = None
    ebooks: EbookBackend | None = None
    account_books: Any = None  # ``onmysayso_books.account.AccountShelf``: the owner's books, opened only through the books skill
    streams: StreamRegistry = field(default_factory=StreamRegistry)
    stream_opener: StreamOpener | None = None
    music_problem: str = ""  # why the music backend cannot work, once a check said so ("" = none known)
    unchecked: str = ""  # why the last check could not tell (``--check`` reports it; at start-up it is only logged)
    _checked: float = 0.0
    _books: dict[str, _Playing] = field(default_factory=dict)  # speaker entity -> the audiobook we started on it
    _sat_ebooks: dict[str, tuple[str, str, int, int]] = field(default_factory=dict)  # satellite entity -> (item_id, title, ch, total)
    _sat_volume: dict[str, int] = field(default_factory=dict)
    _sat_callers: dict[str, CallerTarget] = field(default_factory=dict)
    _sat_meta: dict[str, _SatMeta] = field(default_factory=dict)
    stream_answer_s: float = 6.0  # how long "it plays" waits for the satellite to say so: a book has to be fetched, or read aloud
    _last_played: dict[str, tuple[tuple[str, ...], float]] = field(default_factory=dict)  # speaker entity -> music we started, when
    _music: dict[str, _Music] = field(default_factory=dict)  # speaker entity -> music we started (all backends)
    _own_modes: dict[str, _OwnModes] = field(default_factory=dict)  # entity -> previous modes to restore when WE changed them
    _started: dict[str, float] = field(default_factory=dict)  # speaker entity -> when we last started something on it
    _acted: dict[str, int] = field(default_factory=dict)  # speaker entity -> sequence of our last command on it
    _stopped_seq: dict[str, int] = field(default_factory=dict)  # speaker entity -> count of stop requests
    _play_seq: dict[str, int] = field(default_factory=dict)  # speaker entity -> count of play requests started
    _act_seq: int = 0
    _own_at: dict[str, datetime] = field(default_factory=dict)  # speaker entity -> our last command
    _reported_vol: dict[str, float] = field(default_factory=dict)  # speaker entity -> the volume it last reported
    _set_vol: dict[str, tuple[float, float, frozenset[float]]] = field(default_factory=dict)  # -> what we set, when, what it replaced
    _set_state: dict[str, tuple[str, float]] = field(default_factory=dict)  # speaker entity -> (state we last caused, when)
    _crossing: dict[str, list[tuple[str | None, float | None]]] = field(default_factory=dict)  # while a restore runs: what a person asked for
    _quiet: dict[str, _Quiet] = field(default_factory=dict)  # speaker entity -> quiet, or not yet put back
    _plays: set[str] = field(default_factory=set)  # speaker entities that play something of ours, or would but for the quiet
    _busy: set[tuple[str, str]] = field(default_factory=set)  # (holder, what goes on there): signs of life
    _timers: dict[tuple[str, str], tuple[object, _Timer]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)  # never held during a call to Home Assistant
    _speaker_locks: dict[str, threading.RLock] = field(default_factory=dict)  # per-speaker playback/mode serialization
    _quiet_io_lock: threading.Lock = field(default_factory=threading.Lock)  # one quieting or restoring at a time; no turn takes it
    _this_turn: threading.local = field(default_factory=threading.local)  # ``run``'s ``on_owner``, for the thread it runs on
    clock: Callable[[], datetime] = _now
    monotonic: Callable[[], float] = time.monotonic
    quiet_state_path: Path | None = None
    mode_state_path: Path | None = None
    quiet_timeout_s: float = QUIET_TIMEOUT_S
    later: Callable[[float, Callable[[], None]], _Timer] = _later
    on_change: Callable[[], None] = lambda: None  # something of ours began or ended somewhere; must return at once
    quiet_policy: Callable[[ListeningMediaFacts], ListeningMediaOutcome] = decide_listening_media
    room_policy: Callable[[MediaRoomFacts], MediaRoomOutcome] = decide_media_room
    room_decision: str = MEDIA_ROOM_DECISION

    def schema(self) -> dict[str, Any]:
        return media_schema(self.config, ebooks=self.ebooks is not None)

    def skill_context(self) -> dict[str, Any]:
        """What the skill that reads requests for this tool needs to know of it."""
        return {"media_rooms": (*self.config.speakers, *self.config.aliases), "media_audiobooks": bool(self.config.audiobooks),
                "media_fills_artist": self.config.music_backend == "music_assistant"}  # the chat model passes ``known_for``

    def check_books(self) -> list[str]:
        """What stands in the way of a book, for ``endpoint.py --check`` (read-only calls)."""
        problems = []
        if self.abs is not None:
            try:
                self.abs.recent(1)
            except AbsError as e:
                problems.append(f"media.audiobookshelf: {e.reason}")
        if self.ebooks is not None and (problem := self.ebooks.problem()):
            problems.append(f"media.ebooks: {problem}")
        if self.account_books is not None:
            problems.extend(f"books: {name} did not answer" for name in self.account_books.check())
        return problems

    def phrases(self) -> list[str]:
        """What a person says when a turn is about this skill."""
        return [*WORDS, *self.config.speakers, *self.config.aliases]

    def _clear_sat_locked(self, entity: str) -> None:
        self._books.pop(entity, None)
        self._music.pop(entity, None)
        self._sat_ebooks.pop(entity, None)
        self._sat_meta.pop(entity, None)
        self._note_locked(entity, False)

    def _active_satellite(self, room: str | None = None, *, device_id: str | None = None,
                          session_id: str | None = None, include_paused: bool = False) -> tuple[str, _SatMeta, StreamGrant] | None:
        """Find a satellite stream belonging to this session, device+room, or house room."""
        norm = _norm_sat_room(room)
        with self._lock:
            metas = list(self._sat_meta.items())
            plays = frozenset(e for e in self._plays if _is_satellite(e))
        if session_id:
            ent = f"{SATELLITE_PREFIX}{session_id}"
            grant = self.streams.active_for_session(session_id)
            if grant is not None and grant.state not in ("ended", "stopped", "error"):
                if include_paused or ent in plays:
                    meta = dict(metas).get(ent) or _SatMeta(grant.device_id, norm, "this device", "")
                    return ent, meta, grant
        for ent, meta in metas:
            if not include_paused and ent not in plays:
                continue
            same_dev = bool(device_id) and meta.device_id == device_id
            same_room = bool(norm) and not norm.startswith(("!", "#")) and norm == meta.room
            if (same_dev and (not norm or not meta.room or norm == meta.room)) or same_room:
                grant = self.streams.active_for_session(ent.removeprefix(SATELLITE_PREFIX))
                if grant is not None and grant.state not in ("ended", "stopped", "error"):
                    return ent, meta, grant
        return None

    def on_stream_state(self, session_id: str, stream_id: str, state: str, position_s: float | None = None,
                        volume: int | None = None, detail: str | None = None) -> bool:
        """Record a ``stream.state`` report, strictly scoped to the session that owns ``stream_id``."""
        ok = self.streams.report_state(session_id, stream_id, state, position_s=position_s, volume=volume, detail=detail)
        if not ok:
            return False
        entity = f"{SATELLITE_PREFIX}{session_id}"
        active = self.streams.active_for_session(session_id)
        if active is None:
            with self._lock:
                self._clear_sat_locked(entity)
        elif active.stream_id == stream_id:
            with self._lock:
                if active.state == "playing":
                    self._note_locked(entity, True)
                elif active.state == "paused":
                    self._note_locked(entity, False)
        return True

    def save_satellite_positions(self) -> None:
        """Best-effort flush of active satellite book/ebook positions before shutdown (owner streams only)."""
        for grant in self.streams.active_grants():
            if grant.on_state is not None and grant.position_s > 0:
                try:
                    grant.on_state("paused", grant.position_s, grant.volume, None)
                except Exception as exc:  # noqa: BLE001 - shutdown must not fail
                    log.warning("could not save satellite position on shutdown: %s", type(exc).__name__)
        if self.account_books is not None:
            self.account_books.flush()

    def disconnect_caller(self, session_id: str) -> None:
        """Revoke all stream grants and forget state for a disconnected satellite session."""
        self.streams.revoke_session(session_id)
        entity = f"{SATELLITE_PREFIX}{session_id}"
        if self.account_books is not None and self._holds_account_book(entity):
            self.account_books.keep(self._sat_ebooks[entity][0])
        with self._lock:
            self._clear_sat_locked(entity)
            self._sat_volume.pop(entity, None)
            self._sat_callers.pop(entity, None)

    # ------------------------------------------------------------------ entry point
    def run(self, args: Mapping[str, Any], *, room_hint: str | None = None, may_play_audiobooks: bool = False,
            said: str | None = None, about_books: bool = False, may_send_out: bool = False,
            followup_rooms: Iterable[str] = (), last_room: str | None = None,
            on_room: Callable[[str], None] | None = None, room_blocked: set[str] | None = None,
            caller: CallerTarget | None = None, may_hear_owner: bool = False,
            on_owner: Callable[[], None] | None = None) -> str:
        """One call. Never raises; failures come back as text for the model to explain (no ids, no URLs, no tokens).
        ``may_play_audiobooks``: the turn is an identified adult's. The library and its saved place are the household's, so
        any other turn (a guest, a teen, nobody identified) cannot start or resume a book. Pausing or stopping a book an
        adult started saves its true place (the same value, only when the speaker is still on that track), whoever asks.
        ``said`` is what the person said and ``about_books`` whether the last turns were about audiobooks: together they
        decide between a book and music of the same name, because a small model often picks the wrong ``kind``.
        ``may_send_out``: False once the conversation holds private content, or on a turn that may not use the web. Speakers, the book library and Plex are in the
        house and still work; a backend that searches a streaming provider is not asked.
        ``on_owner``: called when the answer tells something about the owner's books, so the reply is kept private."""
        self._this_turn.on_owner = on_owner
        if isinstance(args, Mapping) and isinstance(exact := args.get("_exact"), MediaAction):
            return self.execute(exact, may_play_audiobooks=may_play_audiobooks, may_send_out=may_send_out,
                                on_room=on_room, caller=caller, may_hear_owner=may_hear_owner)
        action = args.get("action") if isinstance(args, Mapping) else None
        if action not in ACTIONS:
            return Malformed(f"error: action must be one of {list(ACTIONS)}")
        if room_blocked is not None and action in room_blocked and not (isinstance(rm := args.get("room"), str) and rm.strip() and self._room_ok(rm, said or "", None)):
            return Failed("refused: not starting in another room after a room error on this turn",
                          "I didn't start it in another room")
        if not may_play_audiobooks and (action == "suggest_audiobooks" or (action == "play" and args.get("kind") in ("audiobook", "ebook"))):
            return REFUSED_BOOK
        if action == "suggest_audiobooks":
            try:
                return self._tag_followup(self.suggest_audiobooks(), said)  # no speaker is involved, so an unknown room is no reason to fail
            except AbsError as e:
                log.warning("media %s failed: %s (%s)", action, type(e).__name__, _log_reason(e))
                return f"error: could not look at the audiobooks: {e.reason}. Tell the user that reason."
        resolved = self._room(args.get("room"), room_hint, action, said=said, followup_rooms=followup_rooms,
                              last_room=last_room, caller=caller)
        if isinstance(resolved, str):
            if room_blocked is not None:
                room_blocked.add(action)
            return resolved
        room, entity, elsewhere, ask_where, guess_room, remember = resolved
        said_text = said or ""
        try:
            if not _is_satellite(entity) and action != "now_playing" and (guess_room is None or guess_room == room) and (refused := self._someone_elses(room, entity)) is not None:
                return refused
            if _is_satellite(entity) and caller is not None and caller.entity == entity:
                with self._lock:
                    self._sat_callers[entity] = caller
            if action == "play":
                out = self._play(args, room, entity, may_books=may_play_audiobooks, said=said_text, about_books=about_books,
                                 may_send_out=may_send_out, elsewhere=elsewhere, room_ask=(ask_where, guess_room, said_text),
                                 may_hear_owner=may_hear_owner, caller=caller)
                if room_blocked is not None and isinstance(out, ConfirmAsk):
                    room_blocked.add(action)
                if remember and isinstance(out, Changed) and on_room is not None and not _is_satellite(entity):
                    on_room(room)
                if RESUMING in out and _AGAIN.search(said_text):  # "from the start", and it goes on from the saved place: told
                    return Changed(out)
                return self._tag_followup(self._told(args, room, out), said)
            if action == "resume" and not may_play_audiobooks and self._holds_book(entity):
                return REFUSED_BOOK
            if self._holds_account_book(entity):
                if may_hear_owner:
                    self._told_of_owner()
                elif action in ("resume", "next", "previous"):
                    return REFUSED_BOOK
                elif action == "now_playing":
                    return "A book is being read."
            if _is_satellite(entity) and action in ("stop", "pause", "resume", "volume"):
                out = getattr(self, f"_{action}")(args, room, entity, actor=caller)
            else:
                out = getattr(self, f"_{action}")(args, room, entity)
            if remember and not isinstance(out, Failed) and on_room is not None and not _is_satellite(entity):
                on_room(room)
            return self._told(args, room, out)
        except (HaError, AllowlistError, AbsError, SpotifyError) as e:
            return self._failed(action, room, str(args.get("query") or ""), e)

    def said_rooms(self, said: str | None) -> tuple[str, ...]:
        return tuple(r for r in sorted(self.config.speakers) if any(_has_name(said or "", n) for n in (r, *(a for a, x in self.config.aliases.items() if x == r)))) if said else ()

    def _tag_followup(self, out: str, said: str | None) -> str:
        rooms = self.said_rooms(said)
        if not rooms:
            return out
        if isinstance(out, BookOffer):
            out.asked_rooms = rooms  # type: ignore[attr-defined]
            return out
        return _Followup(out, rooms) if "Ask the user which one" in out or "Who is yours by" in out else out

    def execute(self, act: MediaAction, *, may_play_audiobooks: bool = False, may_send_out: bool = False,
                on_room: Callable[[str], None] | None = None, caller: CallerTarget | None = None,
                may_hear_owner: bool = False) -> str:
        """Run one exact, already-resolved play action after the person agreed (no new search, no word parsing)."""
        if act.kind in ("audiobook", "ebook") and not may_play_audiobooks:
            return REFUSED_BOOK
        if act.needs_egress and not may_send_out:
            return REFUSED_SEARCH
        try:
            if not _is_satellite(act.entity) and (refused := self._someone_elses(act.room, act.entity)) is not None:
                return refused
            if _is_satellite(act.entity) and caller is not None and caller.entity == act.entity:
                with self._lock:
                    self._sat_callers[act.entity] = caller
            if act.kind == "ebook" and self.account_books is not None and self.account_books.owns(act.item_id):
                if not (may_hear_owner and self._asker_reads(caller, act.entity)):
                    return REFUSED_BOOK
                out = self._read_owners(act.item_id, act.title, act.room, caller)  # type: ignore[arg-type]
            elif act.kind == "ebook":
                out = self._start_ebook(act.item_id, act.title, act.room, act.entity, caller=caller)
            elif act.kind == "audiobook":
                out = (NO_BOOKS if not (self.config.audiobooks and self.abs)
                       else self._start_book(act.item_id, act.title, act.room, act.entity,
                                             elsewhere=act.elsewhere or not _is_satellite(act.entity), caller=caller))
            else:
                out = self._play_music(act.query, act.media_type, act.found, act.room, act.entity,
                                       elsewhere=act.elsewhere or not _is_satellite(act.entity),
                                       shuffle=act.shuffle, only=act.only, radio_mode=act.radio_mode,
                                       time_limit=act.time_limit, caller=caller)
            if isinstance(out, Changed):
                if act.kind == "music" and act.found is not None and not _is_satellite(act.entity):
                    self._last_played[act.entity] = (act.found.uris, time.monotonic())
                if on_room is not None and not _is_satellite(act.entity):
                    on_room(act.room)
            return out
        except (HaError, AllowlistError, AbsError, SpotifyError) as e:
            return self._failed("play", act.room, act.query or act.title, e)

    def _failed(self, action: str, room: str, query: str, e: Exception) -> str:
        why = getattr(e, "reason", "") or "that is not allowed"
        log.warning("media %s failed: %s (%s)", action, type(e).__name__, _log_reason(e))
        text = f"error: could not {action.replace('_', ' ')} in the {room}: {why}. Tell the user that reason."
        if getattr(e, "unsure", False):
            return Unsure(text, "I'm not sure whether it started playing" if action == "play" else "")
        return Failed(text, name=query, named=f"that didn't work: {why}")

    # ------------------------------------------------------------------ is the music backend there?
    def check_music(self) -> str:
        """Look (read-only) whether the configured backend can work; returns and remembers the problem, "" when none is
        known. Not being able to look is not a problem: Home Assistant may still be starting."""
        backend, problem, self.unchecked = self.config.music_backend, "", ""
        try:
            if backend == "none":
                problem = "no music service is configured"
            elif backend == "spotify":
                if self.spotify is None:
                    problem = "no Spotify app credentials are configured"
                else:
                    self.spotify.check()
            elif backend == "music_assistant":
                if "music_assistant" not in self.ha.service_domains():
                    problem = "Home Assistant has no Music Assistant integration"
                elif not any(self.ha.music_assistant_entry(e) for e in self.config.speakers.values()):
                    problem = "none of the configured speakers is a Music Assistant player"
            elif (libraries := self._plex_libraries()) is None:
                problem = "the speaker has no Plex server"
            elif self.config.plex_library.lower() not in libraries:
                problem = f"the Plex server has no music library called {self.config.plex_library}"
        except SpotifyError as e:
            problem, self.unchecked = ("", f"could not be checked: {e.reason}") if e.transient else (e.reason, "")
            log.warning("music backend check: %s", e.reason)
        except (HaError, AllowlistError) as e:
            self.unchecked = f"could not be checked: {getattr(e, 'reason', type(e).__name__)}"
            log.warning("music backend %s could not be checked: %s", backend, _log_reason(e))
        if problem:
            log.error("music is not set up: %s (media.music.backend = %s)", problem, backend)
        self.music_problem, self._checked = problem, time.monotonic()
        return problem

    def _plex_libraries(self) -> set[str] | None:
        """The music libraries a speaker's media browser lists under Plex (lowercase), None when it has no Plex at all."""
        entity = self.config.speakers[self.config.default_room]
        if not any(c.get("media_content_type") == "plex" for c in self.ha.browse_media(entity, "", "")):
            return None
        found: set[str] = set()
        for node in self.ha.browse_media(entity, "plex", ""):
            found.add(str(node.get("title") or "").lower())
            if node.get("media_content_type") == "server":  # more than one server: their libraries are one level down
                found |= {str(c.get("title") or "").lower() for c in self.ha.browse_media(
                    entity, "server", str(node.get("media_content_id") or ""))}
        return found

    def _not_set_up(self) -> str:
        if self.music_problem and time.monotonic() - self._checked > RECHECK_S:
            self.check_music()
        elif self.config.music_backend == "none" or (self.config.music_backend == "spotify" and self.spotify is None):
            self.check_music()
        return Untried(f"error: music isn't set up: {self.music_problem}. Tell the user music isn't set up yet, and why.",
                      f"music isn't set up: {self.music_problem}") if self.music_problem else ""

    # ------------------------------------------------------------------ helpers
    def _resolve_key(self, text: str) -> str:
        name = _room_key(text)
        if name not in self.config.speakers and name not in self.config.aliases:
            name = re.sub(r" (?:speakers?|sound ?bar)$", "", name)  # "the Sonos speaker"
        if (hit := self.config.aliases.get(name, name)) in self.config.speakers:
            return hit
        return {**{_compact(a): r for a, r in self.config.aliases.items()}, **{_compact(r): r for r in self.config.speakers}}.get(_compact(name), name)

    def _said_room(self, said: str, named: str, resolved: str) -> bool:
        return any(_has_name(said, n) for n in (resolved, _room_key(named), *(a for a, r in self.config.aliases.items() if r == resolved)))

    def _no_speaker(self, named: str, resolved: str) -> Untried:
        rooms = ", ".join(sorted(self.config.speakers))
        return Untried(f"error: no speaker called {named.strip()[:40]!r}; the rooms are {rooms}",
                       f"there's no speaker in the {resolved or named.strip()[:40]}. I can play in: {rooms}",
                       among="there's no speaker in {n} of those rooms")

    def _active_own_room(self) -> tuple[str, str] | None:
        """Room where something we started plays or is paused (last acted on, if several)."""
        with self._lock:
            cands = sorted(((self._acted.get(e, 0), r, e) for r, e in self.config.speakers.items() if e in self._plays or e in self._books or e in self._music), reverse=True)
        for _, room, ent in cands:
            try:
                st = self._state(ent)
            except (HaError, AllowlistError):
                continue
            with self._lock:
                if (self._ours_locked(ent, st) or ent in self._plays) and self._state_locked(ent, _raw_state(st)) in ("playing", "paused", "buffering"):
                    return room, ent
        return None

    def _maybe_ask(self, act: MediaAction, ask: tuple[str | None, str | None, str]) -> str | None:
        ask_where, guess_room, said = ask
        if guess_room is not None:
            tw = f" {' '.join(re.findall(r'[a-z0-9]+', (act.title or '').lower()))} "
            if any(f" {' '.join(re.findall(r'[a-z0-9]+', m.group(0).lower()))} " not in tw for m in _PLACE.finditer(said)):
                ent = self.config.speakers[guess_room]
                return self._someone_elses(guess_room, ent) or ConfirmAsk(f"Shall I play {act.title or 'it'} in the {guess_room}?", replace(act, room=guess_room, entity=ent))
            if guess_room != act.room and (refused := self._someone_elses(act.room, act.entity)) is not None:
                return refused
        return ConfirmAsk(f"{ask_where[0].upper()}{ask_where[1:]}. Shall I play {act.title or 'it'} in the {act.room}?", act) if ask_where is not None else None

    def _room_ok(self, named: str, said: str, last_room: str | None) -> bool:
        k = self._resolve_key(named)
        return k in self.config.speakers and (self._said_room(said, named, k) or (last_room is not None and k == self._resolve_key(last_room)))

    def _unknown_place(self, said: str, title: str = "") -> str | None:
        tw = f" {' '.join(re.findall(r'[a-z0-9]+', title.lower()))} "
        known = {_compact(n) for r in self.config.speakers for n in (r, *(a for a, x in self.config.aliases.items() if x == r))}
        for m in _PLACE.finditer(said):
            if f" {' '.join(re.findall(r'[a-z0-9]+', m.group(0).lower()))} " in tw:
                continue
            if (m.group(1) or "").lower() in _NO_PLACE or re.search(r"\b(?:turn|switch|put|leave|keep)\s+$", said[:m.start()], re.I):
                continue
            rest = re.findall(r"[a-z0-9]+", said[m.start(1):].lower()) if m.group(1) else []
            if any("".join(rest[:k]) in known for k in range(1, min(len(rest), 4) + 1)):
                continue
            return f"{m.group(1)} room" if len(rest) > 1 and rest[1] == "room" else (m.group(1) or "")
        return None

    def _no_speaker_place(self, place: str) -> Untried:
        rooms = ", ".join(sorted(self.config.speakers))
        msg = f"there's no speaker in the {place}. I can play in: {rooms}" if place else f"I don't know which room you mean. I can play in: {rooms}"
        return Untried(f"refused: {msg}.", msg)

    def script_room(self, *, code: str | None = None, args: Mapping[str, Any] | None = None, room_hint: str | None = None,
                    said: str = "", last_room: str | None = None, followup_rooms: Iterable[str] = ()) -> Failed | None:
        """Refuse a program starting sound without a room (or in an unknown place) before any step runs, and at each call."""
        if args is not None:
            if args.get("action") != "play":
                return None
            res = self._room(args.get("room"), room_hint, "play", said=said, followup_rooms=followup_rooms, last_room=last_room)
            if isinstance(res, str):
                return res if isinstance(res, Failed) else Failed(res)
            room, _ent, _away, ask_where, guess_room, _rem = res
            if ask_where is not None:
                return Failed(f"refused: {ask_where}. Say which room, for example the {room}.", f"{ask_where}. Say which room, for example the {room}")
            if guess_room is not None:
                query = str(args.get("query") or "")
                if (place := self._unknown_place(said, query)) is not None:
                    return self._no_speaker_place(place)
                tw = f" {' '.join(re.findall(r'[a-z0-9]+', query.lower()))} "
                if any((m.group(1) or "").lower() not in _NO_PLACE and f" {' '.join(re.findall(r'[a-z0-9]+', m.group(0).lower()))} " not in tw for m in _PLACE.finditer(said)):
                    return Failed(f"refused: you didn't ask for the {guess_room}", f"I didn't start it in the {guess_room}")
            return None
        src = re.sub(r"--[^\n]*", "", code or "")
        plays = [b for b in re.findall(r"""\bcall\s*\(\s*["']media["']\s*,\s*\{([^}]*)\}""", src) if re.search(r"""\baction\s*=\s*["']play["']""", b)]
        if not plays or self.said_rooms(said):
            return None
        for b in plays:
            qm = re.search(r"""\bquery\s*=\s*["']([^"']+)["']""", b)
            rm_lit = re.search(r"""\broom\s*=\s*["']([^"']+)["']""", b)
            if rm_lit is not None and room_hint and self._resolve_key(rm_lit.group(1)) == self._resolve_key(room_hint):
                continue  # the room the person is in
            if qm is not None and rm_lit is not None and (place := self._unknown_place(said, qm.group(1))) is not None:
                return self._no_speaker_place(place)
        if not any((rm := re.search(r"""\broom\s*=\s*([^,}\s][^,}]*)""", b)) is None or rm.group(1).strip() in ("nil", '""', "''") for b in plays):
            return None
        res = self._room(None, room_hint, "play")
        if isinstance(res, str):
            return res if isinstance(res, Failed) else Failed(res)
        return Failed(f"refused: {res[3]}. Say which room, for example the {res[0]}.", f"{res[3]}. Say which room, for example the {res[0]}") if res[3] is not None else None

    def _caller_target(self, caller: CallerTarget | None, named_here: bool, *, action: str) -> tuple[str, str, bool, str | None, str | None, bool] | str | None:
        if caller is None:
            return None
        if not caller.can_play:
            return Untried(f"refused: {caller.label} cannot play audio directly yet",
                           f"{caller.label} can't play audio directly yet")
        return caller.label, caller.entity, False, None, None, False

    def _caller_active(self, caller: CallerTarget | None) -> bool:
        if caller is None:
            return False
        with self._lock:
            return caller.entity in self._plays or caller.entity in self._books or caller.entity in self._music or caller.entity in self._sat_ebooks

    def _room(self, named: Any, hint: str | None, action: str, *, said: str | None = None,
              followup_rooms: Iterable[str] = (), last_room: str | None = None,
              caller: CallerTarget | None = None) -> tuple[str, str, bool, str | None, str | None, bool] | str:
        raw_hint = hint.strip() if isinstance(hint, str) else ""
        caller_in_house = caller.in_house if caller is not None else not raw_hint.startswith(("!", "#"))
        room_known = bool(raw_hint) and not raw_hint.startswith(("!", "#")) and caller_in_house
        hint_key = self._resolve_key(raw_hint) if room_known else ""
        own_has = room_known and hint_key in self.config.speakers
        named_str = named.strip() if isinstance(named, str) and named.strip() else ""
        said_text = said or ""
        asked_here_device = bool(_HERE_NAMED.fullmatch(named_str)) or bool(_HERE_DEVICE.search(said_text.replace("\u2019", "'")))
        asked_here = asked_here_device or bool(_HERE_SAID.search(said_text))
        if asked_here_device and caller is not None:
            # Explicit "on this device" / "in this call": never jump to a room speaker!
            res = self._caller_target(caller, True, action=action)
            assert res is not None
            return res
        if _HERE_NAMED.fullmatch(named_str):
            named_str = ""
        key_ = self._resolve_key(named_str) if named_str else ""
        own_room, person_named = bool(key_) and room_known and key_ == hint_key, bool(named_str) and (said is None or self._said_room(said, named_str, key_))
        sp, default = self.config.speakers, self.config.default_room
        def _away(r: str) -> bool:
            return (room_known and hint_key != r) or (not caller_in_house) or (not room_known and len(sp) > 1)
        if action != "play":
            if named_str and not (own_room and not own_has and not person_named):
                return (key_, sp[key_], _away(key_), None, None, person_named or (own_has and key_ == hint_key)) if key_ in sp else self._no_speaker(named_str, key_)
            if caller is not None:
                hit = self._active_satellite(raw_hint or caller.room, device_id=caller.device_id,
                                             session_id=caller.session_id, include_paused=True)
                if hit is not None:
                    return hit[1].label, hit[0], False, None, None, False
            if not caller_in_house:
                if caller is not None and caller.can_play:
                    return caller.label, caller.entity, False, None, None, False
                if caller is not None:
                    return Untried("refused: nothing is playing here. Name a house room to control a speaker there.",
                                   "nothing is playing here. Name a room to control a house speaker")
            if own_has:
                return hint_key, sp[hint_key], False, None, None, True
            if caller is not None and caller.can_play:
                return Untried("refused: nothing is playing here. Name a room to control a speaker there.",
                               "nothing is playing here. Name a room to control a speaker there")
            if (active := self._active_own_room()) is not None:
                return active[0], active[1], True, None, None, self._said_room(said_text, active[0], active[0])
            return default, sp[default], _away(default), None, None, self._said_room(said_text, default, default)
        guess: str | None = None
        if named_str:
            if person_named or own_room or (last_room is not None and key_ == self._resolve_key(last_room)) or key_ in frozenset(followup_rooms):
                if key_ in sp:
                    return key_, sp[key_], _away(key_), None, None, True
                if person_named:
                    return self._no_speaker(named_str, key_)
            else:
                guess = key_ if key_ in sp else (default if default in sp else None)
        if asked_here and caller is not None and caller.can_play and not (own_has and not asked_here_device):
            return caller.label, caller.entity, False, None, guess, False
        if not caller_in_house and caller is not None and caller.can_play:
            # Outside the house with no named room: play on the asking satellite, never in the house!
            return caller.label, caller.entity, False, None, None, False
        if own_has:
            return hint_key, sp[hint_key], False, None, guess, True
        if caller is not None and caller.can_play:
            # Room in the house with no configured speaker: play on the asking satellite itself!
            return caller.label, caller.entity, False, None, guess, False
        choice = self.room_policy(MediaRoomFacts(room_known, False, default in sp, False, "start", len(sp) == 1, not caller_in_house))
        if choice.action == "default_room" and default in sp:
            return default, sp[default], _away(default), None, guess, False
        where = f"there's no speaker in the {hint_key}" if room_known else "I don't know which room you're in"
        if choice.action == "refuse" and not caller_in_house:
            return Untried("refused: I won't play in the house from outside unless you name a room, and this device can't play audio directly.",
                           "I can't play in the house unless you name a room, and this device can't play audio directly")
        if choice.action == "refuse" or default not in sp:
            return Untried(f"refused: {where}", f"I can't do that because {where}")
        return default, sp[default], True, where, guess, False

    def _state(self, entity: str) -> dict[str, Any]:
        st = self.ha.state(entity)
        out = st if isinstance(st, dict) else {}
        with self._lock:
            if (volume := _valid_vol(_attrs(out).get("volume_level"))) is not None:
                self._reported_vol[entity] = volume
            ours, quiet = self._ours_locked(entity, out), self._quiet.get(entity)
            if entity in self._music and not ours and not self._just_commanded(entity, self.clock()):
                del self._music[entity]  # somebody else plays there now
            if quiet is not None and quiet.resume:
                self._note_locked(entity, entity in self._plays and not external_input(out))
            else:
                self._note_locked(entity, ours and self._state_locked(entity, _raw_state(out)) in ("playing", "buffering"))
        return out

    def _in_use_refusal(self, room: str) -> Failed:
        return Failed(f"refused: the {room} speaker is playing from a TV or line input, so I left it alone",
                      "that speaker is playing from a TV or line input, so I left it alone")

    def _input_sensor_refusal(self, room: str, sensor: str, *, guessed: bool, pcm_is_silence: bool = False) -> Failed | None:
        try:
            arriving = self.ha.state(sensor)
        except (HaError, AllowlistError) as e:
            if guessed and isinstance(e, HaError) and e.status == 404:
                return Untried(
                    f"error: the {room} speaker is on its TV source, but I cannot tell whether the TV is playing because "
                    f"its input sensor is missing; set media.tv for {room} in the config",
                    f"I can't tell whether the {room} TV is playing because media.tv is not set up for it")
            return self._in_use_refusal(room)  # it cannot be told: left alone
        heard = str(arriving.get("state")).strip().lower() if isinstance(arriving, dict) else ""
        if heard == "no input connected" or (pcm_is_silence and re.search(r"\bpcm\b", heard)):
            return None
        return self._in_use_refusal(room)

    def _someone_elses(self, room: str, entity: str) -> Failed | None:
        """Is the speaker on a TV or line input that somebody is using? A soundbar stays switched to the TV after the TV is
        off and says it is playing it. ``media.tv`` names the TV player and/or input sensor; without it, the guessed Sonos
        sensor decides (and a missing sensor is reported as the missing setting)."""
        state = self._state(entity)
        if not external_input(state):
            return None
        if str((state.get("attributes") or {}).get("source") or "").strip().lower() != "tv":
            return self._in_use_refusal(room)
        tv = self.config.tv.get(room)
        if tv is not None and tv.player is not None:
            try:
                tv_state = self.ha.state(tv.player)
            except (HaError, AllowlistError):
                return self._in_use_refusal(room)  # unreadable: left alone
            if not isinstance(tv_state, dict):
                return self._in_use_refusal(room)
            cur = str(tv_state.get("state") or "").strip().lower()
            if cur in PLAYER_FREE:
                if tv.input_sensor is None:
                    return None
                # Something else may be playing through the same TV. A box that is paused or asleep can keep plain PCM going,
                # so PCM says nothing here; a compressed format is only sent by something that plays.
                return self._input_sensor_refusal(room, tv.input_sensor, guessed=False, pcm_is_silence=True)
            if cur == "on" and tv.input_sensor is not None:
                return self._input_sensor_refusal(room, tv.input_sensor, guessed=False)
            return self._in_use_refusal(room)  # playing, buffering, on without sensor, unavailable, unknown, etc.
        if tv is not None and tv.input_sensor is not None:
            return self._input_sensor_refusal(room, tv.input_sensor, guessed=False)
        return self._input_sensor_refusal(room, f"sensor.{entity.split('.', 1)[-1]}_audio_input_format", guessed=True)

    def _told(self, args: Mapping[str, Any], room: str, out: str) -> str:
        """A result that is heard says which words of the request it answers."""
        if isinstance(out, Heard):
            level, passed_on = args.get("level"), [room, *(str(args[k]) for k in ("query", "from", "room") if args.get(k))]
            passed_on += [f"{level:g}"] if isinstance(level, (int, float)) else []
            passed_on += [name for name, of in self.config.aliases.items() if of == room]
            out.accounts_for = _PLAIN_WORDS[str(args.get("action"))] | frozenset(w for text in passed_on for w in key(text).split())
        return out

    def _done(self, text: str, *, heard: bool = True) -> str:
        """The result of an action the speaker took. Every other text of this tool is a failure, a question or a look."""
        if self.ha.dry_run:
            return Changed(f"{text} (dry run, nothing sent).")
        return Heard(f"{text}.") if heard else Changed(f"{text}.")

    # ------------------------------------------------------------------ actions
    def _play(self, args: Mapping[str, Any], room: str, entity: str, *, may_books: bool, said: str, about_books: bool,
              may_send_out: bool, elsewhere: bool = False, room_ask: tuple[str | None, str | None, str] = (None, None, ""),
              caller: CallerTarget | None = None, may_hear_owner: bool = False) -> str:
        kind, query = args.get("kind"), str(args.get("query") or "").strip()[:200]
        item_id = str(args.get("item_id") or "").strip()
        books = self.config.audiobooks and self.abs is not None and may_books
        has_ebooks = self.ebooks is not None and may_books
        on_sat = _is_satellite(entity)
        # The owner's books are read only to the owner, on the device that asks.
        owners = may_hear_owner and may_books and self._asker_reads(caller, entity)
        if kind == "ebook":
            if owners and (theirs := self._owners_called(query, item_id, loose=True)):
                return self._read_or_ask(theirs, room, entity, caller)  # type: ignore[arg-type]
            if not has_ebooks:
                return Untried("error: ebook reading is not turned on", "ebook reading is not turned on")
            return self._play_ebook(query, item_id, room, entity, caller=caller)
        if kind == "audiobook":
            return self._play_audiobook(query, item_id, args.get("pick") is True, room, entity, elsewhere=elsewhere,
                                        room_ask=room_ask, caller=caller)
        if kind not in (None, "", "music"):
            allowed_kinds = ["music"] + (["audiobook"] if self.config.audiobooks else []) + (["ebook"] if self.ebooks is not None else [])
            return Malformed(f"error: kind must be {', '.join(allowed_kinds)}")
        if not query:
            return Malformed("error: missing argument(s) ['query']")
        if "://" in query:
            if on_sat and self.stream_opener is not None and _PLAIN_AUDIO_URL.fullmatch(query):
                return self._start_satellite_stream(
                    caller, room, entity, "radio", query, query,
                    lambda: self.stream_opener(query, "radio"),  # type: ignore[misc]
                )
            return Malformed("error: say what to play, not a link")
        origin = str(args.get("from") or "").strip() if self.config.music_backend == "music_assistant" else ""
        if on_sat and self.stream_opener is None and _is_generic_music(query, origin=origin):
            return self._no_music_here()  # before asking what they would like, which could not be played either
        # Generic no-title request ("play me some music", "play a song"): never search for an album called "Music".
        if _is_generic_music(query, origin=origin):
            return Untried(f"error: no title, artist, or genre was named. {GENERIC_MUSIC_MSG}", GENERIC_MUSIC_MSG)
        # The model says "music" for a book too often to be believed: what was said, and the libraries, decide.
        asked_music = bool(_MUSIC_WORDS.search(said)) and not _AUDIOBOOK.search(said) and not _EBOOK_WORDS.search(said)
        explicit_music = bool(_EXPLICIT_MUSIC.search(said)) and not _AUDIOBOOK.search(said) and not _EBOOK_WORDS.search(said)
        asked_ebook = bool(_EBOOK_WORDS.search(said))
        asked_book = not explicit_music and bool(_AUDIOBOOK.search(said) or _EBOOK_WORDS.search(said) or _BOOK_WORDS.search(said))
        by_author = not explicit_music and bool(_BY_AUTHOR.search(query) or _BY_AUTHOR.search(said))
        # "The audiobook Dune": the word for the kind decides, and music of that name is never a stand-in.
        named_book, named_ebook = _named_as_book(said, query)
        if named_book and not books:
            return REFUSED_BOOK if self.config.audiobooks and self.abs is not None else NO_BOOKS
        # "Play some jazz" asks for a kind of music: a playlist or a station, not a song or a book that is called "Jazz".
        searches = self.config.music_backend in ("spotify", "music_assistant")  # Plex takes the words as they are
        style = kind_asked(query, said) if searches and not (origin or asked_book) else ""
        doubtful = bool(style) and may_be_a_title(query)  # "My House": a song of exactly that name comes first
        hits: list[AbsBook] = []
        ebook_hits: list[Any] = []
        if style and not (about_books or doubtful):
            books = has_ebooks = False
        if books and (asked_book or by_author or not asked_music):
            hits = self._books_called(query, loose=asked_book or about_books)
        if has_ebooks and (asked_book or asked_ebook or by_author or not asked_music):
            ebook_hits = self._ebooks_called(query, loose=asked_book or asked_ebook or about_books)
        theirs = None
        # A plain "play X" is most often music: the owner's books are asked at once only when the words say a book.
        book_words = asked_book or asked_ebook or bool(_READ_WORD.search(said))
        if owners and not named_book and book_words:
            theirs = self._owners_called(query, "", loose=asked_book or asked_ebook or about_books)
        if theirs is not None:
            ebook_hits, has_ebooks = [theirs], True
            # "Read me X" is the book, whatever else is called X.
            if named_ebook or (_READ_WORD.search(said) and not _AUDIOBOOK.search(said)):
                return self._read_or_ask(theirs, room, entity, caller)  # type: ignore[arg-type]
        if named_book and not ebook_hits:
            return self._play_audiobook(query, "", False, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)
        if named_ebook and not has_ebooks:
            return Untried("error: ebook reading is not turned on", "ebook reading is not turned on")
        if named_ebook:
            if not ebook_hits:
                return self._play_ebook(query, "", room, entity, caller=caller)
            hits = []
        elif named_book and hits:
            ebook_hits = []
        if hits and ebook_hits and theirs is not None:
            return self._which_one(hits[0], theirs, room, entity, elsewhere=elsewhere)
        if hits and ebook_hits:
            title = spoken_title(hits[0].title)
            return BookOffer(f"I have {title} as both an audiobook and an ebook. Which would you like?")
        if ebook_hits and not hits and (asked_book or asked_ebook or about_books):
            return self._offer_ebook(ebook_hits[0], room, entity)
        second = owners and not (book_words or asked_music or named_book)  # may still be one of theirs, never downloaded
        if hits and about_books and second and (theirs := self._owners_called(query, "", loose=True, look_up=False)):
            return self._which_one(hits[0], theirs, room, entity, elsewhere=elsewhere)
        if hits and (asked_book or about_books):
            return self._start_one_of(hits, query, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)
        mtype = args.get("media_type") if args.get("media_type") in MUSIC_TYPES else None
        if not may_send_out and self.config.music_backend in ("spotify", "music_assistant"):
            problem = REFUSED_SEARCH  # before any stream or set-up check
        elif on_sat and self.stream_opener is None:
            problem = self._no_music_here()
        else:
            problem = self._not_set_up()
        found: Found | None = None
        nearest = ""
        if not problem and self.config.music_backend == "spotify":
            assert self.spotify is not None
            if mtype == "radio":
                return Untried("error: Spotify cannot play radio; ask for an artist, album, song or playlist")
            if (name := music_name(style or query)) is None:
                return Malformed("error: query must be just the name of an artist, album, song or playlist")
            try:
                if doubtful and (titled_as := music_name(query)) is not None:
                    found = self.spotify.find(titled_as, mtype)
                    if found is not None and (found.exact and words(found.name) == words(query)
                                              or found.kind in ("track", "album") and _titled_so(found.name, query)):
                        style = ""
                    else:
                        found = None
                if found is None:
                    found = self.spotify.find(name, "playlist" if style else mtype)
                    if style and found is not None and not _of_kind(style, found.name):
                        found = None
            except SpotifyError as e:
                if not (hits or ebook_hits):
                    raise
                log.warning("music lookup failed, checking books instead: %s", _log_reason(e))
            if found is None and not ebook_hits and second and (
                    offer := self._owners_offer(query, hits, room, entity, elsewhere=elsewhere)):
                return offer
            if found is None and style and not (hits or ebook_hits):
                return Untried(f"Spotify has no {style} playlist. Nothing was changed. Say so; do not play another thing unasked.",
                               f"I didn't find a {style} playlist", name=query, named=f"I didn't find a {style} playlist")
            if found is None and not (hits or ebook_hits):
                return _unheard(Untried(f"Spotify has nothing called {query}.", "Spotify has nothing by that name",
                               among="Spotify has nothing for {n} of those", name=query, named=f"Spotify has nothing called {query}"))
        name = _ma_name(style or query) if not problem and self.config.music_backend == "music_assistant" else None
        raw_hint = args["known_for"].strip() if isinstance(args.get("known_for"), str) else ""
        known_for = (raw_hint if self.config.music_backend == "music_assistant" and mtype in (None, "track") and not origin
                     and not _OTHER_VERSION.search(f"{query} {said}") and music_name(raw_hint) is not None else "")
        if origin and (music_name(origin) is None or len(f"{query} {origin}".split()) > MOST_SENT):
            return Malformed("error: from must be just the name of a film, show, game, album or artist, and query just the title")
        if not problem and self.config.music_backend == "music_assistant":
            if name is None and not (hits or ebook_hits):
                return Malformed("error: query must be just the name of an artist, album, song or playlist. A film, show, album or "
                                 "artist it is from belongs in from")
        if name is not None:  # a long title is still an owned book's title: it is played, and never sent to the search
            try:
                entry_id = self.ha.music_assistant_entry(entity) if not on_sat else (
                    next((eid for sp_ent in self.config.speakers.values() if (eid := self.ha.music_assistant_entry(sp_ent))), None)
                )
                if entry_id is None:
                    problem = Untried(f"error: the {room} speaker is not a Music Assistant player.",
                                      f"the {room} speaker is not a Music Assistant player")
                elif style and doubtful and (found := self._ma_titled(entry_id, query, mtype)) is not None:
                    style = ""
                elif style and doubtful and self._ma_has_version(entry_id, query, mtype):  # offered, as any near title is
                    style = ""
                    found, nearest = self._ma_find(entry_id, _ma_name(query) or name, mtype, "")
                elif style:
                    found, titled = self._ma_find_kind(entry_id, style, mtype)
                    if found is None and not (hits or ebook_hits):
                        none = f"I didn't find a {style} playlist or station"
                        if titled is None:
                            return Untried(f"Music Assistant has no {style} playlist or station. Nothing was changed. Say so; do not "
                                           "play another thing unasked.", none, name=query, named=none)
                        act = MediaAction(room, entity, kind="music", title=titled.spoken, found=titled, query=query,
                                          media_type=titled.kind, needs_egress=True, elsewhere=elsewhere)
                        what = "a song" if titled.kind == "track" else "an album"
                        return ConfirmAsk(f"{none}. There is {what} called {titled.spoken}. Shall I play that?", act)
                else:
                    found, nearest = self._ma_find(entry_id, name, mtype, origin or "", known_for)
            except HaError as e:
                if not (hits or ebook_hits):
                    raise
                log.warning("music lookup failed, checking books instead: %s", _log_reason(e))
            if not problem and found is None and not ebook_hits and second and (
                    offer := self._owners_offer(query, hits, room, entity, elsewhere=elsewhere)):
                return offer
            if not problem and found is None and not (hits or ebook_hits) and origin:
                return Untried(f"Music Assistant has no {query} from {origin}. Nothing was changed. Say so; do not play another one unasked.",
                               "I didn't find that one", name=query, named=f"I didn't find {query} from {origin}")
            if not problem and found is None and not (hits or ebook_hits):
                ask = f" The first song it found is {nearest}: if that may be meant, ask whether it is." if nearest else ""
                return _unheard(Untried(f"Music Assistant has nothing like {query}. Nothing was changed.{ask} If it is no music at all (a film, a "
                               "series), say that this cannot be played here.", "Music Assistant has nothing by that name",
                               among="Music Assistant has nothing for {n} of those", name=query,
                               named=f"Music Assistant has nothing called {query}"))
        # Music that could not be searched, or (with no streaming search) that only the player itself will look for.
        if problem and not ebook_hits and second and (offer := self._owners_offer(query, hits, room, entity, elsewhere=elsewhere)):
            return offer
        # Part of a book's title, and no music of that very name: the book is offered, never another song started.
        if (searches and not (problem or hits or ebook_hits or origin or style) and books and not asked_music
                and len(_title_key(query).split()) > 1 and (found is None or not found.exact)
                and (near := self._books_called(query, loose=True))):
            if len(near) > 1:
                return self._start_one_of(near, query, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)
            title = spoken_title(near[0].title)
            act = MediaAction(room, entity, kind="audiobook", title=title, item_id=near[0].item_id, elsewhere=elsewhere)
            return ConfirmAsk(f"There is an audiobook called {title}. Shall I play it?", act)
        if ebook_hits and not hits:
            if problem or (self.config.music_backend in ("spotify", "music_assistant") and (found is None or not found.exact)):
                return self._offer_ebook(ebook_hits[0], room, entity)
            other = f"the music ({found.spoken})" if found is not None else "music of that name"
            return BookOffer(f"I have {ebook_hits[0].title} as an ebook and {other}. Ask the user which one, then call again with that kind.")
        if hits:
            title = spoken_title(hits[0].title)
            if problem or (self.config.music_backend in ("spotify", "music_assistant") and (found is None or not found.exact)):
                return self._start_one_of(hits, query, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)
            other = f"the music ({found.spoken})" if found is not None else "music of that name"
            return f"There is an audiobook called {title} and {other}. Ask the user which one, then call again with that kind."
        if problem:
            return problem
        if self.config.music_backend == "plex" and mtype == "radio":
            return Untried("error: the Plex backend cannot play radio; ask for an artist, album, track or playlist")
        if style and found is not None:
            mtype = found.kind
        # A title that only resembles what was asked is offered, never played.
        if found is not None and not style and _is_resembling_only(query, found, origin=origin):
            act = MediaAction(room, entity, kind="music", title=found.spoken, found=found, query=query,
                              media_type=mtype, needs_egress=self.config.music_backend in ("spotify", "music_assistant"),
                              elsewhere=elsewhere)
            return ConfirmAsk(f"I didn't find an exact match for {query}. Did you mean {found.spoken}?", act)
        wants_shuffle, wants_only, negated_shuffle, time_limit = _parse_play_modifiers(
            said, query, (*self.config.speakers, *self.config.aliases)
        )
        said_had_only = bool(said and re.search(r"\bonly\b|\bnothing\s+but\b", said, re.IGNORECASE))
        effective_only = wants_only or (args.get("only") is True and not said_had_only)
        effective_shuffle = False if negated_shuffle else (args.get("shuffle") is True or wants_shuffle or effective_only)
        effective_radio = True if (args.get("radio_mode") is True or bool(_LIKE_ARTIST.search(said))) else None
        if effective_radio is True:
            effective_only = False
        changes_modes = effective_shuffle or effective_only or negated_shuffle or effective_radio is True
        if not on_sat and found is not None and self.config.music_backend == "music_assistant" and not _AGAIN.search(said) and not changes_modes:
            before = self._last_played.get(entity)
            now = self._state(entity)
            if (before is not None and before[0] == found.uris and time.monotonic() - before[1] < SAME_AGAIN_S
                    and not origin and " by " not in query.lower()
                    and now.get("state") == "playing" and key(str(_attrs(now).get("media_title") or "")) == key(found.name)):
                return Failed(f"refused: {found.spoken} is playing already, so it is probably not the one they mean. Nothing was changed. "
                              "Ask who it is by, or what film or album it is from, then call again with from.",
                              f"that is the one playing now, {found.spoken}. Who is yours by, or what is it from")
        act = MediaAction(room, entity, kind="music", title=found.spoken if found is not None else query, found=found,
                          query=query, media_type=mtype, needs_egress=self.config.music_backend in ("spotify", "music_assistant"),
                          elsewhere=elsewhere, shuffle=effective_shuffle, only=effective_only, radio_mode=effective_radio, time_limit=time_limit)
        if not on_sat and (asked := self._maybe_ask(act, room_ask)) is not None:
            return asked
        out = self._play_music(query, mtype, found, room, entity, elsewhere=elsewhere,
                               shuffle=effective_shuffle, only=effective_only, radio_mode=effective_radio,
                               time_limit=time_limit, caller=caller)
        if found is None and isinstance(out, Untried) and second and (
                offer := self._owners_offer(query, hits, room, entity, elsewhere=elsewhere)):
            return offer
        if not on_sat and found is not None and isinstance(out, Changed):
            self._last_played[entity] = (found.uris, time.monotonic())
        return out

    def _ma_find(self, entry_id: str, query: str, mtype: str | None, origin: str, known_for: str = "") -> tuple[Found | None, str]:
        """What is meant, or None and the first song that was found, to ask about: it knows songs by a line of their text."""
        if key(known_for) == key(query):  # "Bad Company" by Bad Company: the name was said, not a song
            known_for = ""
        results = self.ha.music_assistant_search(entry_id, f"{query} {origin}".strip(), media_type=mtype, limit=10)
        found = _ma_pick(results, query, mtype, origin, known_for=known_for)
        hits = _ma_hits(results, query, mtype)
        nearest = next((h.found.spoken for h in hits if h.kind == "track"), "")
        if origin:
            return found, nearest
        title, by, artist = query.rpartition(" by ")
        if (found is None or not found.exact) and by and title.strip() and artist.strip() and mtype in (None, "album", "track"):
            found = _ma_pick(self.ha.music_assistant_search(
                entry_id, title.strip(), media_type=mtype, artist=artist.strip()), query, mtype) or found
        elif known_for and mtype in (None, "track") and not _artist_in_query(query, hits):
            tracks, want = [h for h in hits if h.kind == "track"], "".join(key(known_for).split())
            if any(h.found.exact for h in tracks[:10]) and not any(h.found.exact and _by_artist(h, want) for h in tracks):
                try:
                    more = self.ha.music_assistant_search(entry_id, query, media_type="track", artist=known_for, limit=10)
                except HaError as e:
                    log.warning("music hint lookup failed: %s", _log_reason(e))
                else:
                    theirs = next((h.found.uris[0] for h in _ma_hits(more, query, "track")
                                   if h.found.exact and not h.other_version and _by_artist(h, want)), None)
                    song = [t for t in more.get("tracks") or () if str(t.get("uri") or "").strip() == theirs][:1]
                    if song:  # chosen among all of them: a well-known band of that name stays the band
                        found = _ma_pick({**results, "tracks": [*(results.get("tracks") or ()), *song]}, query, mtype, origin, known_for=known_for)
        return found, nearest

    def _ma_titled(self, entry_id: str, query: str, mtype: str | None) -> Found | None:
        """Something called exactly these words, "the" and "my" included."""
        if (name := _ma_name(query)) is None:
            return None
        results = self.ha.music_assistant_search(entry_id, name, media_type=mtype, limit=10)
        same = {k: [i for i in v if words(str(i.get("name") or "")) == words(query)] for k, v in results.items()}
        return _ma_pick(same, query, mtype)

    def _ma_has_version(self, entry_id: str, query: str, mtype: str | None) -> bool:
        """A song or album of this title with a guest or an edition beside it."""
        if (name := _ma_name(query)) is None:
            return False
        results = self.ha.music_assistant_search(entry_id, name, media_type=mtype, limit=10)
        return any(h.kind in ("track", "album") and _titled_so(h.found.name, query) for h in _ma_hits(results, query, mtype))

    def _ma_find_kind(self, entry_id: str, style: str, mtype: str | None) -> tuple[Found | None, Found | None]:
        """A playlist or station of that kind; or, when there is none, a song or album of that very name, to ask about."""
        only = mtype if mtype in ("playlist", "radio") else None
        hits = _ma_hits(self.ha.music_assistant_search(entry_id, style, media_type=only, limit=10), style, None)
        fitting = sorted((h for h in hits if h.kind in ("playlist", "radio") and _of_kind(style, h.found.name)),
                         key=lambda h: (h.kind != "playlist", not h.found.exact, h.rank))
        if fitting:
            return fitting[0].found, None
        return None, next((h.found for h in hits if h.kind in ("track", "album") and h.found.exact), None)

    def _no_music_here(self) -> Untried:
        return {"spotify": SPOTIFY_NO_STREAM, "plex": PLEX_NO_STREAM}.get(self.config.music_backend, NO_STREAM_BACKEND)

    def _start_satellite_stream(
        self,
        caller: CallerTarget | None,
        room: str,
        entity: str,
        kind: str,
        title: str,
        query_label: str,
        open_stream: Callable[[], StreamChunkSource],
        *,
        seek_s: float = 0.0,
        duration_s: float = 0.0,
        track_start_s: float = 0.0,
        item_id: str = "",
        on_state: Callable[[str, float | None, int | None, str | None], None] | None = None,
        ended_check: Callable[[float], bool] | None = None,
        goes_on: bool = False,
    ) -> str:
        """``goes_on``: the next part of what plays already, started by the satellite's own report: nobody waits for an answer."""
        target = caller or self._sat_callers.get(entity)
        if target is None or not target.can_play or target.send_play is None:
            return Untried(f"refused: {room} cannot play audio streams right now",
                           f"{room} can't play audio streams right now")
        vol = self._sat_volume.get(entity, self.config.max_volume)
        grant = self.streams.register(
            session_id=target.session_id,
            device_id=target.device_id,
            kind=kind,
            title=title[:200],
            open_stream=open_stream,
            seek_s=seek_s,
            duration_s=duration_s,
            track_start_s=track_start_s,
            item_id=item_id,
            volume=vol,
            on_state=on_state,
            ended_check=ended_check,
        )
        with self._lock:
            self._sat_callers[entity] = target
            self._sat_meta[entity] = _SatMeta(
                device_id=target.device_id,
                room=_norm_sat_room(target.room or room),
                label=target.label,
                owner=target.owner,
            )
        msg = proto_m.StreamPlay(
            stream_id=grant.stream_id,
            url=grant.path,
            kind=kind,
            title=title[:200],
            seek_s=seek_s if seek_s >= 5 else None,
            volume=vol,
        )
        target.send_play(msg)
        heard = goes_on or grant.answered.wait(self.stream_answer_s)
        if grant.state in ("error", "stopped"):
            return Failed(f"error: {target.label} could not play it. Do not retry.", f"I couldn't get it to play on {target.label}")
        with self._lock:
            self._note_locked(entity, True)
            self._started[entity] = self.monotonic()
        if not heard:
            return Unsure(f"error: {target.label} has not said whether it plays yet.", f"I'm not sure yet whether it plays on {target.label}")
        return self._done(f"Playing {title or query_label} on {target.label}", heard=True)

    def _entity_lock(self, entity: str) -> threading.RLock:
        with self._lock:
            lock = self._speaker_locks.get(entity)
            if lock is None:
                lock = threading.RLock()
                self._speaker_locks[entity] = lock
            return lock

    def _modes_path(self) -> Path | None:
        if self.mode_state_path is not None:
            return self.mode_state_path
        if self.quiet_state_path is not None:
            return self.quiet_state_path.with_name(f"{self.quiet_state_path.stem}.modes.json")
        return None

    def _persist_modes_locked(self) -> None:
        path = self._modes_path()
        if path is None or self.ha.dry_run:
            return
        entries = {
            e: {"repeat_prev": m.repeat_prev, "shuffle_prev": m.shuffle_prev,
                "repeat_set": m.repeat_set, "shuffle_set": m.shuffle_set}
            for e, m in self._own_modes.items()
            if m.repeat_prev is not None or m.shuffle_prev is not None
        }
        try:
            if not entries:
                path.unlink(missing_ok=True)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp")
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump(entries, f, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError as e:
            log.warning("could not persist playback mode state: %s", type(e).__name__)

    @staticmethod
    def _mode_state_missing(state: Mapping[str, Any]) -> bool:
        return _raw_state(state) in ("unavailable", "unknown", "")

    def _schedule_mode_retry(self, entity: str, tries: int) -> None:
        if self.ha.dry_run or tries >= len(RESTORE_RETRY_DELAYS_S):
            return

        def again() -> None:
            lock = self._entity_lock(entity)
            if not lock.acquire(blocking=False):
                self._schedule_mode_retry(entity, tries + 1)
                return
            try:
                with self._lock:
                    mode = self._own_modes.get(entity)
                if mode is None:
                    return
                try:
                    state = self._state(entity)
                except (HaError, AllowlistError) as e:
                    log.warning("could not read state during mode retry: %s", _log_reason(e))
                    self._schedule_mode_retry(entity, tries + 1)
                    return
                raw = _raw_state(state)
                if raw in ("playing", "buffering"):
                    return
                if raw in ("unavailable", "unknown", ""):
                    self._schedule_mode_retry(entity, tries + 1)
                    return
                self._restore_mode_subset_locked(entity)
                with self._lock:
                    still = entity in self._own_modes
                if still:
                    self._schedule_mode_retry(entity, tries + 1)
            finally:
                lock.release()

        with self._lock:
            self._after_locked("modes", entity, RESTORE_RETRY_DELAYS_S[tries], again)

    def _restore_mode_subset_locked(self, entity: str, *, restore_repeat: bool = True,
                                    restore_shuffle: bool = True) -> None:
        """Restore only the repeat/shuffle that WE changed, never what a person set by hand.
        Confirm by reading state afterwards; keep unconfirmed/unavailable entries to retry later."""
        with self._lock:
            mode = self._own_modes.get(entity)
        if mode is None or (mode.repeat_prev is None and mode.shuffle_prev is None):
            with self._lock:
                self._own_modes.pop(entity, None)
                self._persist_modes_locked()
            return
        try:
            state = self._state(entity)
        except (HaError, AllowlistError) as e:
            log.warning("could not read state to restore playback modes: %s", _log_reason(e))
            return
        if self._mode_state_missing(state):
            log.warning("speaker is %s; keeping saved playback modes to restore later", _raw_state(state) or "unknown")
            return
        attrs = _attrs(state)
        rem_repeat = mode.repeat_prev
        tried_repeat = False
        if restore_repeat and rem_repeat is not None:
            cur_rep = attrs.get("repeat")
            if cur_rep == rem_repeat:
                rem_repeat = None
            elif cur_rep is not None and cur_rep != mode.repeat_set:
                rem_repeat = None  # user changed repeat manually
            else:
                try:
                    self._command("media_player/repeat_set", entity, {"repeat": rem_repeat})
                    tried_repeat = True
                except (HaError, AllowlistError) as e:
                    log.warning("could not restore repeat: %s", _log_reason(e))
        rem_shuffle = mode.shuffle_prev
        tried_shuffle = False
        if restore_shuffle and rem_shuffle is not None:
            cur_shuf = attrs.get("shuffle")
            if cur_shuf == rem_shuffle:
                rem_shuffle = None
            elif cur_shuf is not None and cur_shuf != mode.shuffle_set:
                rem_shuffle = None  # user changed shuffle manually
            else:
                try:
                    self._command("media_player/shuffle_set", entity, {"shuffle": rem_shuffle})
                    tried_shuffle = True
                except (HaError, AllowlistError) as e:
                    log.warning("could not restore shuffle: %s", _log_reason(e))
        if tried_repeat or tried_shuffle:
            try:
                after = self._state(entity)
            except (HaError, AllowlistError) as e:
                log.warning("could not confirm playback mode restore: %s", _log_reason(e))
            else:
                if self._mode_state_missing(after):
                    log.warning("speaker became %s before playback mode restore was confirmed", _raw_state(after) or "unknown")
                else:
                    after_attrs = _attrs(after)
                    if tried_repeat and after_attrs.get("repeat") == mode.repeat_prev:
                        rem_repeat = None
                    if tried_shuffle and after_attrs.get("shuffle") == mode.shuffle_prev:
                        rem_shuffle = None
        with self._lock:
            if self._own_modes.get(entity) is not mode:
                return
            if rem_repeat is None and rem_shuffle is None:
                self._own_modes.pop(entity, None)
            else:
                self._own_modes[entity] = _OwnModes(
                    repeat_prev=rem_repeat, shuffle_prev=rem_shuffle,
                    repeat_set=mode.repeat_set, shuffle_set=mode.shuffle_set,
                )
            self._persist_modes_locked()

    def _clear_own_modes(self, entity: str) -> None:
        with self._entity_lock(entity):
            self._restore_mode_subset_locked(entity)

    def _play_ma(self, found: Found, room: str, entity: str, *, elsewhere: bool,
                 shuffle: bool, only: bool, radio_mode: bool | None, time_limit: str = "") -> str:
        """Music Assistant play_media with artist-only lock, shuffle, repeat, and graceful fallback on older servers."""
        with self._entity_lock(entity):
            return self._play_ma_locked(found, room, entity, elsewhere=elsewhere, shuffle=shuffle,
                                        only=only, radio_mode=radio_mode, time_limit=time_limit)

    def _begin_play(self, entity: str) -> tuple[int, int]:
        with self._lock:
            play_seq = self._play_seq.get(entity, 0) + 1
            self._play_seq[entity] = play_seq
            return self._stopped_seq.get(entity, 0), play_seq

    def _stopped_since(self, entity: str, seq: int) -> bool:
        with self._lock:
            return self._stopped_seq.get(entity, 0) > seq

    def _superseded_by_play(self, entity: str, play_seq: int) -> bool:
        with self._lock:
            return self._play_seq.get(entity, 0) > play_seq

    def _cancel_interrupted_play(self, entity: str, room: str, play_seq: int) -> str:
        with self._lock:
            if self._play_seq.get(entity, 0) > play_seq:
                return f"Play on the {room} speaker was replaced by a newer request."
            self._music.pop(entity, None)
            self._books.pop(entity, None)
            self._last_played.pop(entity, None)
        try:
            self._command("media_player/media_stop", entity, state="idle")
        except (HaError, AllowlistError) as e:
            log.warning("could not stop speaker after interrupted play: %s", _log_reason(e))
        with self._entity_lock(entity):
            if not self._superseded_by_play(entity, play_seq):
                self._restore_mode_subset_locked(entity)
        return f"Stopped playback on the {room} speaker because stop was asked while it was starting."

    def _play_ma_locked(self, found: Found, room: str, entity: str, *, elsewhere: bool,
                        shuffle: bool, only: bool, radio_mode: bool | None, time_limit: str = "") -> str:
        artist_only = (only or shuffle) and found.kind == "artist" and radio_mode is not True
        want_shuffle = shuffle and (artist_only or found.kind in ("playlist", "album"))
        effective_radio = True if radio_mode is True else (False if found.kind == "artist" else None)
        prev_repeat: str | None = None
        prev_shuffle: bool | None = None
        prior: _OwnModes | None = None
        if not (want_shuffle or artist_only):
            self._restore_mode_subset_locked(entity)
            with self._lock:
                prior = self._own_modes.get(entity)
        else:
            with self._lock:
                prior = self._own_modes.get(entity)
            attrs = _attrs(self._state(entity))
            raw_rep = attrs.get("repeat")
            if prior is not None and prior.repeat_prev is not None and raw_rep in (None, prior.repeat_set):
                prev_repeat = prior.repeat_prev
            elif isinstance(raw_rep, str) and raw_rep in ("off", "one", "all"):
                prev_repeat = raw_rep
            raw_shuf = attrs.get("shuffle")
            if prior is not None and prior.shuffle_prev is not None and raw_shuf in (None, prior.shuffle_set):
                prev_shuffle = prior.shuffle_prev
            elif isinstance(raw_shuf, bool):
                prev_shuffle = raw_shuf
            if prior is not None and (not want_shuffle or not artist_only):
                self._restore_mode_subset_locked(entity, restore_repeat=not artist_only, restore_shuffle=not want_shuffle)
                with self._lock:
                    prior = self._own_modes.get(entity)
        # Persist intended changes before sending commands so a crash mid-play still leaves recovery state.
        if want_shuffle or artist_only:
            intended_repeat = (
                (prev_repeat if prev_repeat is not None else "off")
                if (artist_only and prev_repeat != "all")
                else (prior.repeat_prev if prior is not None else None)
            )
            intended_shuffle = (
                (prev_shuffle if prev_shuffle is not None else False)
                if (want_shuffle and prev_shuffle is not True)
                else (prior.shuffle_prev if prior is not None else None)
            )
            if intended_repeat is not None or intended_shuffle is not None:
                with self._lock:
                    self._own_modes[entity] = _OwnModes(repeat_prev=intended_repeat, shuffle_prev=intended_shuffle)
                    self._persist_modes_locked()
        payload: dict[str, Any] = {"media_id": found.uris[0], "media_type": found.kind, "enqueue": "replace"}
        if effective_radio is not None:
            payload["radio_mode"] = effective_radio
        if want_shuffle:
            payload["shuffle"] = True
        caveats: list[str] = []
        sent_shuffle = want_shuffle
        sent_radio = effective_radio is not None
        stop_before, play_seq = self._begin_play(entity)
        while True:
            try:
                self._command("music_assistant/play_media", entity, payload, state="playing")
                break
            except HaError as e:
                msg = str(e).lower()
                if e.status != 400 and "extra keys" not in msg and "unexpected" not in msg:
                    if not e.unsure and (want_shuffle or artist_only):
                        with self._lock:
                            if prior is None:
                                self._own_modes.pop(entity, None)
                            else:
                                self._own_modes[entity] = prior
                            self._persist_modes_locked()
                    raise
                drop_radio = sent_radio and "radio_mode" in payload and "radio_mode" in msg and "shuffle" not in msg
                drop_shuffle = sent_shuffle and "shuffle" in payload and "shuffle" in msg and "radio_mode" not in msg
                if drop_radio:
                    payload.pop("radio_mode")
                    sent_radio = False
                    caveats.append("I could not turn off similar music" if effective_radio is False
                                   else "I could not turn on similar music")
                    continue
                if drop_shuffle or (sent_shuffle and "shuffle" in payload):
                    payload.pop("shuffle")
                    sent_shuffle = False
                    continue
                if sent_radio and "radio_mode" in payload:
                    payload.pop("radio_mode")
                    sent_radio = False
                    caveats.append("I could not turn off similar music" if effective_radio is False
                                   else "I could not turn on similar music")
                    continue
                if not e.unsure and (want_shuffle or artist_only):
                    with self._lock:
                        if prior is None:
                            self._own_modes.pop(entity, None)
                        else:
                            self._own_modes[entity] = prior
                        self._persist_modes_locked()
                raise
        if self._stopped_since(entity, stop_before):
            return self._cancel_interrupted_play(entity, room, play_seq)
        shuffle_ok = sent_shuffle
        shuffle_ours = sent_shuffle
        repeat_ours = False
        if want_shuffle and not sent_shuffle:
            try:
                self._command("media_player/shuffle_set", entity, {"shuffle": True})
                shuffle_ok = shuffle_ours = True
            except HaError as e:
                if e.unsure:
                    shuffle_ours = True
                    caveats.append("I'm not sure whether shuffle turned on")
                else:
                    caveats.append("I could not turn on shuffle")
            except AllowlistError:
                caveats.append("I could not turn on shuffle")
        if artist_only:
            try:
                self._command("media_player/repeat_set", entity, {"repeat": "all"})
                repeat_ours = True
            except HaError as e:
                if e.unsure:
                    repeat_ours = True
                    caveats.append("I'm not sure whether repeat turned on")
                else:
                    caveats.append("I could not turn on repeat, so it may stop instead of starting over")
            except AllowlistError:
                caveats.append("I could not turn on repeat, so it may stop instead of starting over")
        if self._stopped_since(entity, stop_before):
            return self._cancel_interrupted_play(entity, room, play_seq)
        rec_repeat = (
            (prev_repeat if prev_repeat is not None else "off")
            if (repeat_ours and prev_repeat != "all")
            else (prior.repeat_prev if prior is not None else None)
        )
        rec_shuffle = (
            (prev_shuffle if prev_shuffle is not None else False)
            if (shuffle_ours and prev_shuffle is not True)
            else (prior.shuffle_prev if prior is not None else None)
        )
        with self._lock:
            if self._play_seq.get(entity, 0) > play_seq:
                return f"Play on the {room} speaker was replaced by a newer request."
            if rec_repeat is not None or rec_shuffle is not None:
                self._own_modes[entity] = _OwnModes(repeat_prev=rec_repeat, shuffle_prev=rec_shuffle)
            else:
                self._own_modes.pop(entity, None)
            self._persist_modes_locked()
        if time_limit:
            caveats.append(f"I can't set a time limit ({time_limit}), so it will keep playing until you stop it")
        self._record_music(entity, found.uris, found.kind, found.name)
        if artist_only:
            how = ", shuffled" if shuffle_ok else ""
            base = f"Playing only {found.name}{how}" if not elsewhere else f"Playing only {found.name}{how} on the {room} speaker"
        elif want_shuffle:
            how = ", shuffled" if shuffle_ok else ""
            base = f"Playing {found.spoken}{how} on the {room} speaker"
        else:
            base = f"Playing {found.spoken} on the {room} speaker"
        if caveats:
            return self._done(f"{base} ({'; '.join(caveats)})", heard=False)
        return self._done(base, heard=not elsewhere)

    def _play_music(self, query: str, mtype: str | None, found: Found | None, room: str, entity: str, *,
                    elsewhere: bool = False, shuffle: bool = False, only: bool = False,
                    radio_mode: bool | None = None, time_limit: str = "", caller: CallerTarget | None = None) -> str:
        if _is_satellite(entity):
            if self.stream_opener is None:
                return self._no_music_here()
            src_key: Found | str = found if found is not None else query
            title = found.spoken if found is not None else query
            stream_kind = "radio" if mtype == "radio" else "music"
            out = self._start_satellite_stream(
                caller, room, entity, stream_kind, title, query,
                lambda: self.stream_opener(src_key, stream_kind),  # type: ignore[misc]
            )
            if isinstance(out, Changed):
                self._record_music(entity, found.uris if found else (), found.kind if found else stream_kind, title)
            return out
        backend = self.config.music_backend
        if backend == "plex" and mtype == "radio":
            return Untried("error: the Plex backend cannot play radio; ask for an artist, album, track or playlist")
        if backend != "music_assistant":
            unapplied = [*(("artist-only playback",) if only else ()), *(("shuffle",) if shuffle else ())]
            if unapplied:
                label = "Plex" if backend == "plex" else "Spotify"
                what = " and ".join(unapplied)
                return Failed(f"refused: {label} doesn't support {what} here. Nothing was changed.",
                              f"{label} doesn't support {what} here")
        self._save_book_position(entity, forget=True)
        if backend == "music_assistant":
            assert found is not None
            return self._play_ma(found, room, entity, elsewhere=elsewhere, shuffle=shuffle, only=only,
                                 radio_mode=radio_mode, time_limit=time_limit)
        self._clear_own_modes(entity)
        stop_before, play_seq = self._begin_play(entity)
        if found is not None:
            for i, uri in enumerate(found.uris):
                try:
                    self._command("media_player/play_media", entity, {
                        "media_content_type": "music", "media_content_id": uri, "enqueue": "add" if i else "replace"}, state="playing")
                except HaError as e:
                    if not i:
                        raise
                    log.warning("only %d of %d tracks were queued: %s", i, len(found.uris), _log_reason(e))
                    break
                if self._stopped_since(entity, stop_before):
                    return self._cancel_interrupted_play(entity, room, play_seq)
            if self._superseded_by_play(entity, play_seq):
                return f"Play on the {room} speaker was replaced by a newer request."
            self._record_music(entity, found.uris, found.kind, found.name)
            base = f"Playing {found.spoken} on the {room} speaker"
            if time_limit:
                return self._done(f"{base} (I can't set a time limit ({time_limit}), so it will keep playing until you stop it)", heard=False)
            return self._done(base, heard=not elsewhere)
        key = {"artist": "artist_name", "album": "album_name", "track": "track_name",
               "playlist": "playlist_name"}[mtype or "artist"]
        self._command("media_player/play_media", entity, {
            "media_content_type": "music",
            "media_content_id": "plex://" + json.dumps({"library_name": self.config.plex_library, key: query})}, state="playing")
        if self._stopped_since(entity, stop_before):
            return self._cancel_interrupted_play(entity, room, play_seq)
        if self._superseded_by_play(entity, play_seq):
            return f"Play on the {room} speaker was replaced by a newer request."
        self._record_music(entity, (), mtype or "plex", query)
        base = f"Asked for {query} on the {room} speaker"
        if time_limit:
            return self._done(f"{base} (I can't set a time limit ({time_limit}), so it will keep playing until you stop it)", heard=False)
        return self._done(base, heard=not elsewhere)

    def _record_music(self, entity: str, uris: tuple[str, ...], kind: str, title: str) -> None:
        with self._lock:
            self._music[entity] = _Music(uris, kind, title)
            self._started[entity] = self.monotonic()

    # ------------------------------------------------------------------ ebooks
    def _ebooks_called(self, query: str, *, loose: bool) -> list[Any]:
        if self.ebooks is None:
            return []
        try:
            hits = list(self.ebooks.search(query))
        except Exception as e:  # noqa: BLE001 - a failing ebook scan must not break music
            log.warning("ebook lookup failed: %s", type(e).__name__)
            return []
        wanted = _title_key(query)
        exact = [h for h in hits if _title_key(h.title) == wanted or (
            " by " in query and _title_key(h.title) == _title_key(query.rpartition(" by ")[0])
            and set(_plain(query.rpartition(" by ")[2]).split()) & set(_plain(h.author).split()))]
        return exact or ([h for h in hits if wanted and f" {wanted} " in f" {_plain(h.title)} "] if loose else [])

    # ------------------------------------------------------------------ the owner's books
    def _asker_reads(self, caller: CallerTarget | None, entity: str) -> bool:
        return self.account_books is not None and caller is not None and caller.can_play and caller.entity == entity

    def _told_of_owner(self) -> None:
        if (tell := getattr(self._this_turn, "on_owner", None)) is not None:
            tell()

    def _owners_called(self, query: str, item_id: str, *, loose: bool, look_up: bool = True) -> Any:
        """The owner's book of this id or name, else None."""
        if item_id:
            if (seen := self.account_books.seen(item_id)) is not None:
                self._told_of_owner()
            return seen
        if not query:
            return None
        try:
            hits = self.account_books.search(query, look_up=look_up)
        except Exception as e:  # noqa: BLE001 - a failing book server must not break music
            log.warning("book lookup failed: %s", type(e).__name__)
            return None
        wanted = _title_key(query.rpartition(" by ")[0] or query)
        exact = [h for h in hits if _title_key(h.title) in (wanted, _title_key(query))]
        named = exact or ([h for h in hits if wanted and f" {wanted} " in f" {_plain(h.title.replace('&', ' and '))} "] if loose else [])
        if len(named) != 1:
            return None
        self._told_of_owner()
        return named[0]

    def _owners_offer(self, query: str, hits: list[AbsBook], room: str, entity: str, *, elsewhere: bool) -> str | None:
        """For a plain "play X" that nothing else has: the owner's book of that name, asked about. Nothing is downloaded."""
        if (book := self._owners_called(query, "", loose=False, look_up=False)) is None:
            return None
        if hits:
            return self._which_one(hits[0], book, room, entity, elsewhere=elsewhere)
        return self._offer_ebook(book, room, entity)

    def _read_owners(self, item_id: str, title: str, room: str, caller: CallerTarget, *, restart: bool = False) -> str:
        self._told_of_owner()
        seen = self.account_books.seen(item_id)
        if problem := self.account_books.prepare(item_id, title, seen.author if seen else "",
                                                 restart=restart or bool(seen and seen.finished)):
            return Untried(f"error: {problem}", problem)
        with self._lock:
            self._sat_callers[caller.entity] = caller
        return self._start_ebook(item_id, title, room, caller.entity, caller=caller)

    def _read_or_ask(self, book: Any, room: str, entity: str, caller: CallerTarget) -> str:
        """A book being read goes on; one not started, or finished, is asked about first."""
        title = spoken_title(book.title)
        if book.started and not book.finished:
            return self._read_owners(book.item_id, title, room, caller)
        act = MediaAction(room, entity, kind="ebook", title=title, item_id=book.item_id)
        what = "You've finished" if book.finished else "You haven't started"
        return ConfirmAsk(f"{what} {title}. Shall I read it from the start?", act)

    def _which_one(self, audio: Any, book: Any, room: str, entity: str, *, elsewhere: bool) -> str:
        """An audiobook and a book of one name: say where the person is in each and offer the one used last."""
        title = spoken_title(book.title)
        heard = self.abs.progress(audio.item_id) if self.abs is not None else None
        read = (book.pct, book.last_read_at or 0.0) if book.started and not book.finished else None
        if heard is None and read is None:
            return BookOffer(f"I have {title} as a book and as an audiobook, neither of them started. Which would you like?")
        take_book = read is not None and (heard is None or read[1] >= heard[1])
        said = [f"{_percent(read[0])} in the book{_when(read[1])}" if read else "not started the book",
                f"{_percent(heard[0])} in the audiobook{_when(heard[1])}" if heard else "not started the audiobook"]
        act = (MediaAction(room, entity, kind="ebook", title=title, item_id=book.item_id) if take_book else
               MediaAction(room, entity, kind="audiobook", title=title, item_id=audio.item_id, elsewhere=elsewhere))
        return ConfirmAsk(f"I have {title} both ways. You are {said[0]}, and {said[1]}. Shall I go on with "
                          f"{'the book' if take_book else 'the audiobook'}, or would you like the other?", act)

    def _offer_ebook(self, entry: Any, room: str, entity: str) -> str:
        title = spoken_title(entry.title)
        if getattr(entry, "protected", False):
            return Untried(f"error: {title} is copy-protected (DRM), so I cannot read it aloud.",
                           f"{title} is {DRM_EBOOK_MSG}")
        act = MediaAction(room, entity, kind="ebook", title=title, item_id=entry.item_id)
        return ConfirmAsk(f"I have {title} as an ebook. Shall I read it to you?", act)

    def _play_ebook(self, query: str, item_id: str, room: str, entity: str, *,
                    caller: CallerTarget | None = None) -> str:
        if self.ebooks is None:
            return Untried("error: ebook reading is not turned on", "ebook reading is not turned on")
        if item_id:
            return self._start_ebook(item_id, query, room, entity, caller=caller)
        hits = self._ebooks_called(query, loose=True)
        if not hits:
            return Untried(f"No ebook matching {query!r}.", "I didn't find that ebook", name=query,
                           named=f"I didn't find {query} among the ebooks")
        return self._start_ebook(hits[0].item_id, spoken_title(hits[0].title), room, entity, caller=caller)

    def _start_ebook(self, item_id: str, title: str, room: str, entity: str, *,
                     caller: CallerTarget | None = None, chapter_index: int | None = None, goes_on: bool = False) -> str:
        account = self.account_books is not None and self.account_books.owns(item_id)
        shelf: Any = self.account_books if account else self.ebooks
        if shelf is None:
            return Untried("error: ebook reading is not turned on", "ebook reading is not turned on")
        entry = shelf.get(item_id)
        if entry is None:
            return Untried(f"No ebook with id {item_id!r}.", "I didn't find that ebook")
        label = spoken_title(entry.title or title)
        if getattr(entry, "protected", False):
            return Untried(f"error: {label} is copy-protected (DRM), so I cannot read it aloud. "
                           "An unprotected copy or an audiobook version works instead.",
                           f"{label} is {DRM_EBOOK_MSG}")
        if not _is_satellite(entity):
            return Untried(f"error: {label} is an ebook and can only be read aloud on a satellite device or call.",
                           f"I can read {label} aloud on a computer satellite, call, or web client")
        target = caller or self._sat_callers.get(entity)
        marks_key = f"{entity}:{self.monotonic():.6f}"
        plan = getattr(shelf, "chapter_plan", None)
        try:
            if callable(plan):
                planned: tuple[int, int] = plan(entry, chapter_index=chapter_index, marks_key=marks_key)  # type: ignore[assignment]
                ch_idx, total = planned
                ctype = "audio/wav"
            else:
                ctype, _chunks, ch_idx, total = shelf.stream_chapter(entry, chapter_index=chapter_index)
        except Exception as e:  # noqa: BLE001
            if "protected" in str(e).lower() or "drm" in str(e).lower():
                return Untried(f"error: {label} is copy-protected (DRM), so I cannot read it aloud.",
                               f"{label} is {DRM_EBOOK_MSG}")
            log.warning("ebook read failed: %s", type(e).__name__)
            return Failed(f"error: could not read {label} aloud.", f"I couldn't read {label} aloud")

        marks_key = f"{marks_key}:{ch_idx}"
        if callable(plan):
            plan(entry, chapter_index=ch_idx, marks_key=marks_key)
        done_dur: list[float | None] = [None]

        def chapter_ended(pos: float) -> bool:
            return done_dur[0] is not None and _near_end(pos, done_dur[0])

        def open_ebook() -> StreamChunkSource:
            done_dur[0] = None
            try:
                ct, ch_iter, _ci, _tot = shelf.stream_chapter(
                    entry, chapter_index=ch_idx, marks_key=marks_key, on_done=lambda d: done_dur.__setitem__(0, d)
                )
            except TypeError:
                ct, ch_iter, _ci, _tot = shelf.stream_chapter(entry, chapter_index=ch_idx)
                done_dur[0] = 0.0
            return IterableStreamSource(ch_iter, content_type=ct)

        def on_state(state: str, pos: float | None, _vol: int | None, _detail: str | None) -> None:
            is_end = state == "ended" and (done_dur[0] is None or done_dur[0] == 0.0 or chapter_ended(pos or 0.0))
            if pos is not None:
                if account:
                    shelf.heard(item_id, ch_idx, pos, ended=is_end, marks_key=marks_key, paused=state != "playing")
                else:
                    try:
                        shelf.heard(item_id, ch_idx, pos, ended=is_end, marks_key=marks_key)
                    except TypeError:
                        shelf.heard(item_id, ch_idx, pos, ended=is_end)
            if is_end and ch_idx + 1 < total and target is not None:
                self._start_ebook(item_id, label, room, entity, caller=target, chapter_index=ch_idx + 1, goes_on=True)

        out = self._start_satellite_stream(
            target, room, entity, "ebook", f"{label} (chapter {ch_idx + 1} of {total})", label,
            open_ebook,
            item_id=item_id,
            on_state=on_state,
            ended_check=chapter_ended,
            goes_on=goes_on,
        )
        if isinstance(out, (Changed, Unsure)):
            with self._lock:
                self._sat_ebooks[entity] = (item_id, label, ch_idx, total)
                self._books.pop(entity, None)
                self._music.pop(entity, None)
        return out

    # ------------------------------------------------------------------ the owner's books (books skill)
    def _holds_account_book(self, entity: str) -> bool:
        with self._lock:
            held = self._sat_ebooks.get(entity)
        return held is not None and self.account_books is not None and bool(self.account_books.owns(held[0]))

    def account_book_here(self, caller: CallerTarget) -> tuple[str, str, str] | None:
        """``(id, title, state)`` of the owner's book on the device that asks."""
        grant = self.streams.active_for_session(caller.session_id)
        if grant is None or grant.state in ("ended", "stopped", "error") or not self._holds_account_book(caller.entity):
            return None
        with self._lock:
            held = self._sat_ebooks[caller.entity]
        return held[0], held[1], grant.state

    def control_account_book(self, caller: CallerTarget, action: str) -> None:
        with self._lock:
            self._sat_callers[caller.entity] = caller
        self._sat_control(caller.entity, caller.room or "this device", action)

    def read_account_book(self, item_id: str, title: str, author: str, *, caller: CallerTarget, restart: bool = False) -> str:
        """Read this book aloud on the asking device. "" once it plays or may play, else what to tell."""
        if self.account_books is None or not caller.can_play:
            return "I can't play audio on this device."
        if problem := self.account_books.prepare(item_id, title, author, restart=restart):
            return problem
        with self._lock:
            self._sat_callers[caller.entity] = caller
        out = self._start_ebook(item_id, title, caller.room or "this device", caller.entity, caller=caller)
        return "" if isinstance(out, (Changed, Unsure)) else getattr(out, "spoken", "") or f"I couldn't start reading {title}."

    def rewind_account_book(self, caller: CallerTarget, seconds: float) -> bool:
        held = self.account_book_here(caller)
        if held is None:
            return False
        self.account_books.back(held[0], seconds)
        chapter = self.account_books.get_progress(held[0])["chapter_index"]
        self._start_ebook(held[0], held[1], caller.room or "this device", caller.entity, caller=caller, chapter_index=chapter,
                          goes_on=True)
        return True

    # ------------------------------------------------------------------ audiobooks
    def _books_called(self, query: str, *, loose: bool) -> list[AbsBook]:
        """Books whose title is ``query`` (``loose``: contains it), for a request that did not say it was a book. A library
        that does not answer is logged and counts as none: the request may well be for music."""
        try:
            hits = self._search_books(query)
        except AbsError as e:
            log.warning("audiobook lookup failed: %s", _log_reason(e))
            return []
        wanted = _title_key(query)
        exact = [h for h in hits if _is_called(h, query)]
        return exact or ([h for h in hits if f" {wanted} " in f" {_plain(h.title)} "] if loose and wanted else [])

    def _search_books(self, query: str) -> list[AbsBook]:
        """The library matches titles only: for "Heavy Water by Neal Stephenson" the title is searched and the author picks."""
        assert self.abs is not None
        hits = self.abs.search(query)
        title, by, _ = query.rpartition(" by ")
        return [h for h in self.abs.search(title) if _is_called(h, query)] if not hits and by else hits

    def suggest_audiobooks(self) -> str:
        """A few books to choose from, as a sentence that can be spoken: the ones in progress, then new ones, then any."""
        if not self.config.audiobooks or self.abs is None:
            return NO_BOOKS
        going = self.abs.in_progress(3)
        recent, total = self.abs.recent(4)
        seen = {b.item_id for b in going}
        new = [b for b in recent if b.item_id not in seen][:2]
        extra = [b for b in self.abs.any_one(total) if b.item_id not in seen | {n.item_id for n in new}]
        if not going and not new and not extra:
            return EMPTY_LIBRARY
        parts = [f"You are part way through {_listed(going)}."] if going else []
        if new:
            parts.append(f"Newly added: {_listed(new)}.")
        if extra:
            parts.append(f"There is also {_listed(extra)}.")
        parts.append(f"That is out of {total} audiobooks. Which one would you like?" if total > 6 else "Which one would you like?")
        return BookOffer(" ".join(parts))

    def _pick_one(self) -> list[AbsBook]:
        assert self.abs is not None
        return self.abs.in_progress(1) or self.abs.any_one(self.abs.recent(1)[1])

    def _play_audiobook(self, query: str, item_id: str, pick: bool, room: str, entity: str, *, elsewhere: bool = False,
                        room_ask: tuple[str | None, str | None, str] = (None, None, ""),
                        caller: CallerTarget | None = None) -> str:
        if not self.config.audiobooks or self.abs is None:
            return NO_BOOKS
        if item_id:
            return self._start_book(item_id, query, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)
        if not query:
            if not pick:
                return self.suggest_audiobooks()
            chosen = self._pick_one()
            return self._start_one_of(chosen, "", room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller) if chosen else EMPTY_LIBRARY
        hits = self._search_books(query)
        if not hits and (near := self.abs.search(query.rpartition(" by ")[0]) if " by " in query else []):
            return BookOffer("No book by that author, but there is this; ask if it is the one, then call again with kind=audiobook and "
                             "its item_id: " + json.dumps([{"item_id": h.item_id, "title": spoken_title(h.title), "author": h.author}
                                                  for h in near[:3]]),
                             f"I have no book by that author, but there is {_listed(near[:3])}. Shall I play it?")
        if not hits:
            return _unheard(Untried(f"No audiobook matching {query!r}. Use suggest_audiobooks to say which books there are.",
                           "I didn't find that audiobook", among="I didn't find {n} of those audiobooks",
                           name=query, named=f"I didn't find {query} among the audiobooks"))
        return self._start_one_of(hits, query, room, entity, elsewhere=elsewhere, room_ask=room_ask, caller=caller)

    def _start_one_of(self, hits: list[AbsBook], query: str, room: str, entity: str, *, elsewhere: bool = False,
                      room_ask: tuple[str | None, str | None, str] = (None, None, ""),
                      caller: CallerTarget | None = None) -> str:
        exact = [h for h in hits if _is_called(h, query)]
        if len(hits) > 1 and len(exact) != 1:
            return BookOffer("Several audiobooks match; ask which one, then call again with kind=audiobook and its item_id: "
                             + json.dumps([{"item_id": h.item_id, "title": spoken_title(h.title), "author": h.author} for h in hits[:3]]),
                             f"Several audiobooks match: {_listed(hits[:3])}. Which one?")
        chosen = exact[0] if exact else hits[0]
        return self._start_book(chosen.item_id, spoken_title(chosen.title), room, entity, elsewhere=elsewhere,
                                room_ask=room_ask, caller=caller)

    def _start_book(self, item_id: str, title: str, room: str, entity: str, *, elsewhere: bool = False,
                    room_ask: tuple[str | None, str | None, str] = (None, None, ""),
                    caller: CallerTarget | None = None, goes_on: bool = False) -> str:
        assert self.abs is not None
        if _is_satellite(entity):
            if self.ha.dry_run:
                return self._done(f"Would play the audiobook {title or item_id} on {room}", heard=True)
            pb = self.abs.start(item_id, title)
            abs_client = self.abs
            seek_s = pb.offset_s if pb.offset_s >= 5 else 0.0
            pb = replace(pb, offset_s=seek_s)
            begins_s = pb.track_start_s + seek_s  # what the satellite gets begins here: it counts from 0
            track_len_s = pb.track_duration_s if pb.track_duration_s > 0 else max(0.0, pb.duration_s - pb.track_start_s)
            expected_play_s = max(0.0, track_len_s - seek_s)

            def book_ended(pos_s: float) -> bool:
                return _near_end(pos_s, expected_play_s)

            def save_sat_progress(state: str, pos_s: float | None, _vol: int | None, _detail: str | None) -> None:
                if pos_s is None or pos_s <= 0:
                    return
                track_end_s = pb.track_start_s + pb.track_duration_s
                more = state == "ended" and book_ended(pos_s) and pb.track_duration_s > 0 and track_end_s < pb.duration_s - 1  # a book of several files
                try:
                    abs_client.save_progress(item_id, track_end_s if more else begins_s + pos_s, pb.duration_s)
                    if more:
                        self._start_book(item_id, title, room, entity, caller=caller, goes_on=True)
                except AbsError as e:
                    log.warning("could not save satellite audiobook position: %s", _log_reason(e))

            out = self._start_satellite_stream(
                caller, room, entity, "audiobook", pb.title or title, title,
                lambda: abs_client.open_stream(pb),
                duration_s=pb.duration_s,
                track_start_s=begins_s,
                item_id=item_id,
                on_state=save_sat_progress,
                ended_check=book_ended,
                goes_on=goes_on,
            )
            if isinstance(out, (Changed, Unsure)):
                with self._lock:
                    self._books[entity] = _Playing(item_id, pb.track_start_s, pb.duration_s, "", pb.track_duration_s, keep_s=seek_s)
                    self._music.pop(entity, None)
                    self._sat_ebooks.pop(entity, None)
                if seek_s and isinstance(out, Changed):
                    return self._done(f"Playing {pb.title or title} on {room}, {RESUMING} {int(seek_s + pb.track_start_s) // 60} minutes", heard=True)
            return out
        if (asked := self._maybe_ask(MediaAction(room, entity, kind="audiobook", title=title, item_id=item_id), room_ask)) is not None:
            return asked
        if self.ha.dry_run:
            # Starting a session records the book as in progress on the real server: a dry run opens none and saves
            # nothing (the search above is a read).
            return self._done(f"Would play the audiobook {title or item_id} on the {room} speaker", heard=not elsewhere)
        stop_before, play_seq = self._begin_play(entity)
        self._save_book_position(entity, forget=True)
        self._clear_own_modes(entity)
        pb = self.abs.start(item_id, title)
        if self._stopped_since(entity, stop_before):
            if self._superseded_by_play(entity, play_seq):
                return f"Play on the {room} speaker was replaced by a newer request."
            return f"Stopped playback on the {room} speaker because stop was asked while it was starting."
        self._command("media_player/play_media", entity, {
            "media_content_type": "music", "media_content_id": pb.url}, state="playing")
        if self._stopped_since(entity, stop_before):
            return self._cancel_interrupted_play(entity, room, play_seq)
        playing = f"Playing {pb.title or title} on the {room} speaker"
        seek_s = pb.offset_s if pb.offset_s >= 5 else 0.0
        book = _Playing(item_id, pb.track_start_s, pb.duration_s, pb.url, pb.track_duration_s, keep_s=seek_s)
        with self._lock:
            if self._play_seq.get(entity, 0) > play_seq:
                return f"Play on the {room} speaker was replaced by a newer request."
            self._books[entity] = book
            self._music.pop(entity, None)
            self._last_played.pop(entity, None)
            self._started[entity] = self.monotonic()
        if not seek_s:
            return self._done(playing, heard=not elsewhere)
        try:
            self.ha.media_call("media_player/media_seek", entity, {"seek_position": seek_s})
        except HaError as e:  # it plays all the same, only from an earlier place
            if self._stopped_since(entity, stop_before):
                return self._cancel_interrupted_play(entity, room, play_seq)
            log.warning("audiobook seek failed: %s", _log_reason(e))
            if e.unsure:
                return Unsure(f"{playing}, but it is not known whether it skipped ahead to your place.",
                              "it's playing, but I'm not sure I skipped ahead to your place")
            return Failed(f"{playing}, but I could not skip ahead to your place.", "it's playing, but I couldn't skip ahead to your place")
        if self._stopped_since(entity, stop_before):
            return self._cancel_interrupted_play(entity, room, play_seq)
        book.keep_s = 0.0
        return self._done(f"{playing}, {RESUMING} {int(seek_s + pb.track_start_s) // 60} minutes", heard=not elsewhere)

    def _save_book_position(self, entity: str, *, forget: bool) -> None:
        """Save where an audiobook we started on this speaker got to, so a later play resumes there. Best effort: a
        failure is logged by type and never blocks what the user asked for. ``forget``: the book is no longer playing.
        Nothing is saved unless the speaker is still on the track we queued and its position can be dated: a position
        HA last refreshed long ago, or another app's track, would overwrite real progress."""
        with self._lock:
            book = self._books.pop(entity, None) if forget else self._books.get(entity)
        if book is None or self.abs is None or self.ha.dry_run:
            return
        try:
            state = self._state(entity)
            attrs = _attrs(state)
            if not _same_track(attrs.get("media_content_id"), book.url):
                log.warning("audiobook position not saved: the speaker is not playing the queued track")
                return
            pos = self._position(state, attrs, book)
            if pos is not None and pos > book.keep_s:
                self.abs.save_progress(book.item_id, book.track_start_s + pos, book.duration_s)
        except (HaError, AbsError, ValueError, TypeError) as e:
            log.warning("could not save audiobook position: %s", type(e).__name__)

    def _holds_book(self, entity: str) -> bool:
        """An audiobook or ebook we started is what this speaker or satellite would resume. A speaker that does not say what it
        holds counts as yes; one that names another app's track does not."""
        if _is_satellite(entity):
            with self._lock:
                return entity in self._books or entity in self._sat_ebooks
        with self._lock:
            book = self._books.get(entity)
        if book is None:
            return False
        reported = _attrs(self._state(entity)).get("media_content_id")
        return not reported or _same_track(reported, book.url)

    def _position(self, state: Mapping[str, Any], attrs: Mapping[str, Any], book: _Playing) -> float | None:
        """Seconds into the track now. HA reports ``media_position`` as of ``media_position_updated_at`` and only refreshes
        it on a state change, so a playing speaker's position is that plus the time since."""
        pos = float(attrs.get("media_position") or 0)
        kind = state.get("state")
        if kind == "playing":
            stamp = attrs.get("media_position_updated_at")
            if not isinstance(stamp, str):
                log.warning("audiobook position not saved: the speaker did not date its position")
                return None
            when = datetime.fromisoformat(stamp)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            pos += max(0.0, (self.clock() - when).total_seconds())
        elif kind != "paused":
            return None  # idle, off, buffering: nothing says where the book is
        track_s = float(attrs.get("media_duration") or 0) or book.track_duration_s \
            or max(0.0, book.duration_s - book.track_start_s)
        return min(pos, track_s) if track_s > 0 else pos

    def _simple(self, service: str, say: str, args: Mapping[str, Any], room: str, entity: str, state: str | None = None) -> str:
        self._command(f"media_player/{service}", entity, state=state)
        return self._done(f"{say} in the {room}")

    def _sat_control(self, entity: str, room: str, action: str, *, volume: int | None = None,
                     actor: CallerTarget | None = None) -> str:
        session_id = entity.removeprefix(SATELLITE_PREFIX)
        grant = self.streams.active_for_session(session_id)
        target = self._sat_callers.get(entity)
        if grant is None or target is None or target.send_control is None:
            return Untried(f"error: nothing is playing on {room}", f"nothing is playing on {room}")
        target.send_control(proto_m.StreamControl(stream_id=grant.stream_id, action=action, volume=volume))
        if action == "stop":
            self.streams.revoke(grant.stream_id, keep_report_s=STOP_REPORT_GRACE_S)
            with self._lock:
                self._clear_sat_locked(entity)
            return self._done(f"Stopped on {room}")
        if action == "pause":
            with self._lock:
                self._note_locked(entity, False)
            return self._done(f"Paused on {room}")
        if action == "resume":
            with self._lock:
                self._note_locked(entity, True)
            return self._done(f"Resumed on {room}")
        if action == "volume" and volume is not None:
            with self._lock:
                self._sat_volume[entity] = volume
            return self._done(f"Volume on {room} is {volume} percent")
        return self._done(f"Done on {room}")

    def _pause(self, args: Mapping[str, Any], room: str, entity: str, *, actor: CallerTarget | None = None) -> str:
        if _is_satellite(entity):
            return self._sat_control(entity, room, "pause", actor=actor)
        self._save_book_position(entity, forget=False)
        return self._simple("media_pause", "Paused", args, room, entity, "paused")

    def _resume(self, args: Mapping[str, Any], room: str, entity: str, *, actor: CallerTarget | None = None) -> str:
        if _is_satellite(entity):
            return self._sat_control(entity, room, "resume", actor=actor)
        return self._simple("media_play", "Resumed", args, room, entity, "playing")

    def _stop(self, args: Mapping[str, Any], room: str, entity: str, *, actor: CallerTarget | None = None) -> str:
        if _is_satellite(entity):
            return self._sat_control(entity, room, "stop", actor=actor)
        with self._lock:
            self._stopped_seq[entity] = self._stopped_seq.get(entity, 0) + 1
        self._save_book_position(entity, forget=True)
        out = self._simple("media_stop", "Stopped", args, room, entity, "idle")
        with self._lock:
            self._music.pop(entity, None)
        lock = self._entity_lock(entity)
        if lock.acquire(blocking=False):
            try:
                self._restore_mode_subset_locked(entity)
            finally:
                lock.release()
        else:
            self._schedule_mode_retry(entity, 0)
        return out

    def _next(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        if _is_satellite(entity):
            if (eb := self._sat_ebooks.get(entity)) is not None and eb[2] + 1 < eb[3]:
                return self._start_ebook(eb[0], eb[1], room, entity, chapter_index=eb[2] + 1)
            return NO_SKIPPING
        self._save_book_position(entity, forget=True)  # skipping tracks breaks the saved offset: stop tracking this book
        return self._simple("media_next_track", "Skipped ahead", args, room, entity)

    def _previous(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        if _is_satellite(entity):
            if (eb := self._sat_ebooks.get(entity)) is not None and eb[2] > 0:
                return self._start_ebook(eb[0], eb[1], room, entity, chapter_index=eb[2] - 1)
            return NO_SKIPPING
        self._save_book_position(entity, forget=True)
        return self._simple("media_previous_track", "Went back", args, room, entity)

    def _volume(self, args: Mapping[str, Any], room: str, entity: str, *, actor: CallerTarget | None = None) -> str:
        cap = self.config.max_volume
        level = args.get("level")
        if _is_satellite(entity):
            if isinstance(level, bool) or not isinstance(level, (int, float)) or not math.isfinite(level):
                change = args.get("change")
                if change not in ("up", "down"):
                    return Malformed("error: give a level from 0 to 100, or change up or down")
                cur_pct = self._sat_volume.get(entity, cap)
                level = cur_pct + (self.config.volume_step if change == "up" else -self.config.volume_step)
            pct = int(max(0, min(cap, round(level))))
            out = self._sat_control(entity, room, "volume", volume=pct, actor=actor)
            if level > cap and isinstance(out, Changed):
                return Changed(f"Volume on {room} is {pct} percent (the most I will set).")
            return out
        if isinstance(level, bool) or not isinstance(level, (int, float)) or not math.isfinite(level):
            change = args.get("change")
            if change not in ("up", "down"):
                return Malformed("error: give a level from 0 to 100, or change up or down")
            reported = _attrs(self._state(entity)).get("volume_level")
            with self._lock:
                cur, quiet = self._volume_locked(entity, reported), self._quiet.get(entity)
                if quiet is not None and quiet.volume is not None and (cur is None or _near_vol(cur, quiet.quiet_volume)):
                    cur = quiet.volume  # counted from what they heard before they spoke
            if cur is None:
                return Untried(f"error: the {room} speaker did not report its volume", "that speaker doesn't say how loud it is")
            level = cur * 100 + (self.config.volume_step if change == "up" else -self.config.volume_step)
        pct = int(max(0, min(cap, round(level))))
        target = pct / 100
        self._command("media_player/volume_set", entity, {"volume_level": target}, volume=target)
        capped = " (the most I will set)" if level > cap else ""
        return self._done(f"Volume in the {room} is {pct} percent{capped}", heard=not capped)  # less than was asked for: told

    def _now_playing(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        if _is_satellite(entity):
            grant = self.streams.active_for_session(entity.removeprefix(SATELLITE_PREFIX))
            if grant is None:
                return f"Nothing is playing on {room}."
            return f"{room[0].upper()}{room[1:]} is {grant.state}: {grant.title}."
        st = self._state(entity)
        attrs = _attrs(st)
        state = str(st.get("state") or "unknown")
        if state not in ("playing", "paused", "buffering"):
            return f"Nothing is playing in the {room} (the speaker is {state})."
        with self._lock:
            quiet = self._quiet.get(entity)
            if state == "paused" and quiet is not None and quiet.resume and quiet.holders:
                state = "playing"  # only while they speak
        title, who = str(attrs.get("media_title") or "").strip(), str(attrs.get("media_artist") or "").strip()
        what = f"{title} by {who}" if title and who else title or "something I can't name"
        return f"The {room} speaker is {state}: {what}."

    # ------------------------------------------------------------------ quiet while listening
    quiet_decision: str = LISTENING_DECISION
    tool_name: str = MEDIA_TOOL

    def _quiet_entity(self, room: str | None) -> tuple[str, str] | None:
        """Exact room lookup for listening quiet. Never falls back to ``default_room`` and ignores Matrix chat ids."""
        if not isinstance(room, str) or not room.strip() or room.startswith(("!", "#")):
            return None
        name = _room_key(room)
        if name not in self.config.speakers and name not in self.config.aliases:
            name = re.sub(r" (?:speakers?|sound ?bar)$", "", name)
        name = self.config.aliases.get(name, name)
        entity = self.config.speakers.get(name)
        return (name, entity) if entity is not None else None

    def _command(self, service: str, entity: str, data: dict[str, Any] | None = None, *, state: str | None = None,
                 volume: float | None = None) -> None:
        """What a person asked for. ``state``, ``volume``: what it brings about. One whose answer never came counts as done."""
        try:
            self.ha.media_call(service, entity, data)
        except HaError as e:
            if e.unsure:
                self._commanded(entity, state, volume)
            raise
        self._commanded(entity, state, volume)

    def _commanded(self, entity: str, state: str | None, volume: float | None) -> None:
        with self._lock:
            self._act_seq += 1
            self._acted[entity] = self._act_seq
            if entity in self._crossing:
                self._crossing[entity].append((state, volume))
            self._did_locked(entity, state, volume)
            if state is not None:
                self._note_locked(entity, state == "playing")
            quiet = self._quiet.get(entity)
            if quiet is None:
                return
            quiet.changed = True
            if volume is not None:
                quiet.volume = volume if quiet.volume is not None else None
            else:
                quiet.resume = quiet.resume and state is None
                quiet.content_id, quiet.source, quiet.app_name = None, "", ""  # something else may play now, and it is ours
            if quiet.settled and not quiet.holders:
                self._drop_locked(quiet)
            self._persist_locked()
            owed = state == "playing" and self._quiet.get(entity) is quiet
            if owed:
                quiet.holders.clear()
        if owed:  # what was just asked for is to be heard, also while the microphone is still open
            self._restore_later(quiet, 0)

    # -- what a bare "stop" is about
    def _note_locked(self, entity: str, plays: bool) -> None:
        if plays != (entity in self._plays):
            (self._plays.add if plays else self._plays.discard)(entity)
            self.on_change()

    def stop_here(self, room: str | None, *, device_id: str | None = None) -> dict[str, Any] | None:
        """The call that stops what we play in this room or on this satellite, also while it is quiet. None: nothing of ours plays there."""
        if self._active_satellite(room, device_id=device_id, include_paused=False) is not None:
            return {"action": "stop"}
        resolved = self._quiet_entity(room)
        with self._lock:
            return {"action": "stop", "room": resolved[0]} if resolved is not None and resolved[1] in self._plays else None

    def holds_book_here(self, room: str | None) -> bool:
        """An audiobook or ebook we started is on this room's speaker, also when it is paused."""
        resolved = self._quiet_entity(room)
        with self._lock:
            return resolved is not None and (resolved[1] in self._books or resolved[1] in self._sat_ebooks)

    def asked_here(self, room: str | None, said: str, *, device_id: str | None = None) -> dict[str, Any] | None:
        """The call for a plain local media control ("stop", "pause", and on a satellite also "louder"/"quieter"/"carry on")."""
        if self._active_satellite(room, device_id=device_id, include_paused=True) is not None:
            if plain := _PLAIN.fullmatch(said):
                return {"action": plain[1]}
            if _PLAIN_SAT_RESUME.fullmatch(said):
                return {"action": "resume"}
            if _PLAIN_SAT_VOL_UP.fullmatch(said):
                return {"action": "volume", "change": "up"}
            if _PLAIN_SAT_VOL_DOWN.fullmatch(said):
                return {"action": "volume", "change": "down"}
            return None
        plain = _PLAIN.fullmatch(said)
        call = self.stop_here(room, device_id=device_id) if plain else None
        return {**call, "action": plain[1]} if plain and call else None

    # -- what the speaker is really doing: Home Assistant may still report what was there before our last command
    def _did_locked(self, entity: str, state: str | None, volume: float | None) -> None:
        now = self.monotonic()
        self._own_at[entity] = self.clock()
        if state is not None:
            self._set_state[entity] = (state, now)
        if volume is not None:
            last = self._set_vol.get(entity)
            replaced = {self._reported_vol[entity]} if entity in self._reported_vol else set()
            if last is not None:
                replaced |= {last[0]} | (last[2] if now - last[1] < HA_LAG_S else frozenset())
            self._set_vol[entity] = (volume, now, frozenset(replaced))

    def _volume_locked(self, entity: str, reported: Any) -> float | None:
        volume, last = _valid_vol(reported), self._set_vol.get(entity)
        if last is not None and self.monotonic() - last[1] < HA_LAG_S and (
                volume is None or any(_near_vol(volume, v) for v in (last[0], *last[2]))):
            return last[0]
        return volume

    def _state_locked(self, entity: str, reported: str) -> str:
        last = self._set_state.get(entity)
        return last[0] if last is not None and self.monotonic() - last[1] < HA_LAG_S else reported

    # -- whether it is ours
    def _just_commanded(self, entity: str, when: datetime) -> bool:
        own = self._own_at.get(entity)
        return own is not None and (when - own).total_seconds() < OWN_COMMAND_S

    def _ours_locked(self, entity: str, state: Mapping[str, Any]) -> bool:
        """The speaker plays what we started: it names nothing else, never stopped, and nobody else gave it a command."""
        attrs, raw = _attrs(state), _raw_state(state)
        book, music = self._books.get(entity), self._music.get(entity)
        if (book is None and music is None) or external_input(dict(state)):
            return False
        started = self._started.get(entity)
        if started is not None and self.monotonic() - started < HA_LAG_S:
            return True
        if book is not None and attrs.get("media_content_id"):
            return _same_track(attrs.get("media_content_id"), book.url)
        if raw in ("idle", "off", "standby") or (music is not None and not music.named_by(attrs)):
            return False
        changed = _stamp(state.get("last_changed")) if raw in ("playing", "buffering") else None
        context = state.get("context")
        by_somebody = isinstance(context, dict) and (context.get("user_id") or context.get("parent_id"))
        commanded = _stamp(state.get("last_updated")) if by_somebody else None
        if any(when is not None and not self._just_commanded(entity, when) for when in (changed, commanded)):
            return False
        if music is not None:
            music.origin.update({n: v for n in _ORIGIN if (v := _norm_attr(attrs, n))})
        return True

    # -- timers
    def _cancel_locked(self, what: str, whose: str) -> None:
        if (timer := self._timers.pop((what, whose), None)) is not None:
            timer[1].cancel()

    def _after_locked(self, what: str, whose: str, seconds: float, then: Callable[[], None]) -> None:
        self._cancel_locked(what, whose)
        mine = object()

        def fire() -> None:
            with self._lock:
                if self._timers.get((what, whose), (None,))[0] is not mine:
                    return
                del self._timers[what, whose]
            then()

        self._timers[what, whose] = mine, self.later(seconds, fire)

    def _watch_locked(self, holder: str) -> None:
        """Give the speaker back when nothing more is heard of this holder. A turn or a reply in progress is a sign of life."""
        self._cancel_locked("holder", holder)
        if any(holder in q.holders for q in self._quiet.values()) and not any(h == holder for h, _ in self._busy):
            self._after_locked("holder", holder, self.quiet_timeout_s, lambda: self._timed_out(holder))

    def _timed_out(self, holder: str) -> None:
        log.info("nothing heard from a listener for %gs; restoring its speaker", self.quiet_timeout_s)
        self.end_listening(holder)

    # -- the file that lets the next start put back what this one could not
    def _save_quiet_state(self, entries: dict[str, dict[str, Any]]) -> None:
        path = self.quiet_state_path
        if path is None:
            return
        try:
            if not entries:
                path.unlink(missing_ok=True)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entries, f, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError as e:
            log.warning("could not persist listening quiet state: %s", type(e).__name__)

    def _persist_locked(self) -> None:
        self._save_quiet_state({e: q.saved() for e, q in self._quiet.items() if not q.settled})

    def _drop_locked(self, quiet: _Quiet) -> None:
        if self._quiet.get(quiet.entity) is quiet:
            del self._quiet[quiet.entity]
        self._cancel_locked("restore", quiet.entity)
        for holder in quiet.holders:
            self._cancel_locked("holder", holder)
        self._persist_locked()

    def _hold_locked(self, quiet: _Quiet, holder: str) -> None:
        self._cancel_locked("restore", quiet.entity)
        quiet.holders.add(holder)
        self._watch_locked(holder)

    # -- what the core tells us
    # ``heard_from`` and ``turn`` never wait for Home Assistant.
    def heard_from(self, holder: str, source: str) -> None:
        """What goes on at the microphone of this holder now. Somebody's speech and our own last as long as they last."""
        with self._lock:
            self._busy -= {(holder, "speech"), (holder, "speaking")}
            if source in ("speech", "speaking"):
                self._busy.add((holder, source))
            self._watch_locked(holder)

    def turn(self, by: str, holders: Iterable[str] = ()) -> None:
        """A turn of ``by`` began, for all ``holders`` at its microphone; without any, it ended."""
        with self._lock:
            what = f"turn {by}"
            had = {h for h, w in self._busy if w == what}
            self._busy -= {(h, what) for h in had}
            self._busy |= {(h, what) for h in holders}
            for holder in had | set(holders):
                self._watch_locked(holder)

    def start_listening(self, holder: str, room: str | None, source: str = "wake") -> None:
        """Quiet the room's speaker if we started what is playing on it. Failures are logged and never raise."""
        resolved = self._quiet_entity(room)
        if self.ha.dry_run or resolved is None:
            return
        with self._quiet_io_lock:
            self._release(holder, keep=resolved[1])
            self._make_quiet(holder, *resolved, source)

    def end_listening(self, holder: str) -> None:
        """This holder no longer listens: the speaker is put back unless somebody else in the room does."""
        with self._quiet_io_lock:
            self._release(holder)

    def disconnect(self, holder: str) -> None:
        self.turn(holder)
        with self._lock:
            self._busy = {(h, w) for h, w in self._busy if h != holder}
        self.end_listening(holder)

    def _quiet_choice(self, room: str, entity: str, source: str) -> ListeningMediaOutcome:
        with self._lock:
            kind: Literal["audiobook", "music"] | None = (
                "audiobook" if entity in self._books else "music" if entity in self._music else None)
        if kind is None:
            return LISTENING_MEDIA_FALLBACK
        choice = self.quiet_policy(ListeningMediaFacts(kind=kind, room=room, source=source))
        if choice.action == "volume" and not 0 <= choice.percent <= 100:
            log.warning("listening_media returned invalid percent=%r; leaving %s alone", choice.percent, room)
            return LISTENING_MEDIA_FALLBACK
        return choice

    def _make_quiet(self, holder: str, room: str, entity: str, source: str) -> None:
        with self._lock:
            before = self._unexpired_locked(self._quiet.get(entity))
            if before is not None and before.holders:
                self._hold_locked(before, holder)
                if not before.changed:
                    return
            if before is None and entity not in self._books and entity not in self._music:
                return
        choice = self._quiet_choice(room, entity, source)
        try:
            state = self._state(entity)
        except (HaError, AllowlistError, OSError) as e:
            log.warning("could not read speaker state to quiet %s: %s", room, type(e).__name__)
            return
        attrs = _attrs(state)
        with self._lock:
            now, volume = self._state_locked(entity, _raw_state(state)), self._volume_locked(entity, attrs.get("volume_level"))
            before = self._quiet.get(entity)
            if before is not None and ((before.resume and now == "paused") or (
                    before.volume is not None and _near_vol(volume, before.quiet_volume))):
                self._hold_locked(before, holder)  # still quiet
                before.changed = False
                return
            if choice.action == "none" or now not in ("playing", "buffering") or not self._ours_locked(entity, state):
                return
            quiet = _Quiet(entity, content_id=_stored_content_id(attrs.get("media_content_id")),
                           source=_norm_attr(attrs, "source"), app_name=_norm_attr(attrs, "app_name"),
                           at=self.clock().timestamp(), holders=set(before.holders) if before is not None else set())
            if choice.action == "pause":
                quiet.resume = True
            elif volume is None:
                log.warning("could not turn down %s: the speaker did not report its volume", room)
                return
            else:
                quiet.volume, quiet.quiet_volume = volume, max(0.01, round(volume * choice.percent / 100, 2))
                if abs(quiet.quiet_volume - volume) < 0.005:
                    return
            self._quiet[entity] = quiet
            self._hold_locked(quiet, holder)
            self._persist_locked()  # before the call: a crash in between must not leave it quiet
        try:
            if quiet.resume:
                self.ha.media_call("media_player/media_pause", entity)
            else:
                self.ha.media_call("media_player/volume_set", entity, {"volume_level": quiet.quiet_volume})
        except Exception as e:  # noqa: BLE001 - whatever it was, the speaker may be quiet now
            log.warning("could not quiet %s (%s): %s", room, choice.action, type(e).__name__)
            if self._no_such_speaker(e):
                with self._lock:
                    self._drop_locked(quiet)
                return
        with self._lock:
            asked_state = self._set_state[entity][0] if choice.action == "pause" and not quiet.resume else None
            asked_volume = quiet.volume if quiet.volume != volume and choice.action == "volume" else None
            self._did_locked(entity, "paused" if quiet.resume or asked_state == "playing" else None, quiet.quiet_volume)
        # A person asked for something while ours was under way: which came last is not known, so theirs is sent again.
        try:
            if asked_state == "playing":
                self.ha.media_call("media_player/media_play", entity)
            elif asked_volume is not None:
                self.ha.media_call("media_player/volume_set", entity, {"volume_level": asked_volume})
            else:
                return
        except (HaError, AllowlistError, OSError) as e:
            log.warning("could not repeat what was asked for: %s", type(e).__name__)
            return
        with self._lock:
            self._did_locked(entity, asked_state, asked_volume)

    def _release(self, holder: str, *, keep: str | None = None) -> None:
        with self._lock:
            quiet = next((q for q in self._quiet.values() if holder in q.holders and q.entity != keep), None)
            if quiet is None:
                return
            quiet.holders.discard(holder)
            self._cancel_locked("holder", holder)
            if quiet.holders:
                return
            if quiet.settled:
                self._drop_locked(quiet)
                return
        self._restore(quiet)

    def _restore(self, quiet: _Quiet, tries: int = 0) -> None:
        """Look at the speaker and give back what is owed. Until that worked, the entry and its file stay."""
        entity, play, volume = quiet.entity, False, None
        with self._lock:
            if self._unexpired_locked(quiet) is None:
                return
            self._crossing[entity] = []
        try:
            state = self._state(entity)
            if _raw_state(state) in ("", "unavailable", "unknown"):
                raise HaError("the speaker is unavailable")
            with self._lock:
                play = (quiet.resume and self._state_locked(entity, _raw_state(state)) == "paused"
                        and not self._taken_over(quiet, state))
                if quiet.volume is not None:  # whoever plays there now: our quiet volume is not theirs
                    now = self._volume_locked(entity, _attrs(state).get("volume_level"))
                    if now is None:
                        raise HaError("the speaker did not report its volume")
                    volume = quiet.volume if _near_vol(now, quiet.quiet_volume) else None  # else somebody set it by hand
            if play:
                self.ha.media_call("media_player/media_play", entity)
            if volume is not None:
                self.ha.media_call("media_player/volume_set", entity, {"volume_level": volume})
        except Exception as e:  # noqa: BLE001 - whatever it was, it is tried again
            with self._lock:
                self._crossing.pop(entity, None)
            log.warning("could not restore a speaker: %s", type(e).__name__)
            if not self._no_such_speaker(e):
                self._restore_later(quiet, tries)
                return
        else:
            self._repeat_asked(entity, "playing" if play else None, volume)
        with self._lock:
            self._drop_locked(quiet)

    def _repeat_asked(self, entity: str, state: str | None, volume: float | None) -> None:
        """The restore sent ``state`` and ``volume``. What a person asked for meanwhile may have come before it: that is sent again."""
        with self._lock:
            asked = self._crossing.pop(entity, [])
            said_state = next((a for a, _ in reversed(asked) if a is not None), None) if state is not None else None
            said_volume = next((v for _, v in reversed(asked) if v is not None), None) if volume is not None else None
            if state is not None or volume is not None:
                self._did_locked(entity, said_state or state, said_volume if said_volume is not None else volume)
        try:
            if said_state is not None and said_state != "playing":
                self.ha.media_call("media_player/media_pause" if said_state == "paused" else "media_player/media_stop", entity)
            if said_volume is not None:
                self.ha.media_call("media_player/volume_set", entity, {"volume_level": said_volume})
        except (HaError, AllowlistError, OSError) as e:
            log.warning("could not repeat what was asked for: %s", type(e).__name__)

    def _unexpired_locked(self, quiet: _Quiet | None) -> _Quiet | None:
        """A book is not started again long after; the volume is owed for good. None when nothing is left."""
        if quiet is not None and quiet.resume and self.clock().timestamp() - quiet.at > RESUME_WITHIN_S:
            quiet.resume = False
            self._note_locked(quiet.entity, False)
            if quiet.settled:
                self._drop_locked(quiet)
                return None
            self._persist_locked()
        return quiet

    @staticmethod
    def _no_such_speaker(e: Exception) -> bool:
        return isinstance(e, AllowlistError) or getattr(e, "status", None) == 404

    @staticmethod
    def _taken_over(quiet: _Quiet, state: Mapping[str, Any]) -> bool:
        """The speaker is on another input, app or, for something paused, another track than the one we made quiet."""
        attrs = _attrs(state)
        for was, now in ((quiet.source, _norm_attr(attrs, "source")), (quiet.app_name, _norm_attr(attrs, "app_name"))):
            if was and now and was != now:
                return True
        track = attrs.get("media_content_id")
        return external_input(dict(state)) or bool(
            quiet.resume and quiet.content_id and track and _stored_content_id(track) != quiet.content_id)

    def _restore_later(self, quiet: _Quiet, tries: int) -> None:
        def again() -> None:
            with self._quiet_io_lock:
                with self._lock:
                    if self._quiet.get(quiet.entity) is not quiet or quiet.holders:
                        return
                self._restore(quiet, tries + 1)

        if tries < len(RESTORE_RETRY_DELAYS_S):
            with self._lock:
                self._after_locked("restore", quiet.entity, RESTORE_RETRY_DELAYS_S[tries], again)

    def _restore_stale_modes(self) -> None:
        path = self._modes_path()
        if self.ha.dry_run or path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            loaded: dict[str, _OwnModes] = {}
            for entity, m in raw.items():
                if entity not in self.config.speakers.values():
                    continue
                rep = m.get("repeat_prev")
                shuf = m.get("shuffle_prev")
                rep_set = str(m.get("repeat_set") or "all")
                shuf_set = bool(m.get("shuffle_set", True))
                if (rep is None or isinstance(rep, str)) and (shuf is None or isinstance(shuf, bool)):
                    loaded[entity] = _OwnModes(repeat_prev=rep, shuffle_prev=shuf, repeat_set=rep_set, shuffle_set=shuf_set)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("unreadable playback mode state removed: %s", type(e).__name__)
            try:
                path.unlink(missing_ok=True)
            except OSError as unlink_err:
                log.warning("could not remove unreadable playback mode state: %s", type(unlink_err).__name__)
            return
        with self._lock:
            self._own_modes.update(loaded)
            self._persist_modes_locked()
        for entity in list(loaded):
            try:
                cur = _raw_state(self._state(entity))
            except (HaError, AllowlistError) as e:
                log.warning("could not read state during mode recovery: %s", _log_reason(e))
                self._schedule_mode_retry(entity, 0)
                continue
            if cur in ("unavailable", "unknown", ""):
                log.warning("speaker is %s during mode recovery; keeping saved modes to retry", cur or "unknown")
                self._schedule_mode_retry(entity, 0)
                continue
            if cur not in ("playing", "buffering"):
                self._clear_own_modes(entity)
                with self._lock:
                    still = entity in self._own_modes
                if still:
                    self._schedule_mode_retry(entity, 0)

    def restore_stale(self) -> None:
        """At start: put back the speakers that were left quiet or with changed playback modes when the core last ended."""
        self._restore_stale_modes()
        path = self.quiet_state_path
        if self.ha.dry_run or path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            left = [_Quiet(entity, _valid_vol(q["volume"]), _valid_vol(q["quiet_volume"]), q["resume"] is True, float(q["at"]),
                           _stored_content_id(q["content_id"]), str(q["source"]), str(q["app_name"]))
                    for entity, q in raw.items() if entity in self.config.speakers.values()]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("unreadable listening quiet state removed: %s", type(e).__name__)
            path.unlink(missing_ok=True)
            return
        with self._quiet_io_lock:
            with self._lock:
                self._quiet.update({q.entity: q for q in left})
                self._persist_locked()
            for quiet in left:
                self._restore(quiet)

    def close_timers(self) -> None:
        """The core ends. What is still quiet stays in the file for the next start."""
        with self._lock:
            for key_ in list(self._timers):
                self._cancel_locked(*key_)
