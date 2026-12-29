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
import re
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from onmysayso_tools.announce import external_input
from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsError
from onmysayso_tools.ha import PLAYER_FREE, AllowlistError, HaClient, HaError
from onmysayso_tools.outcome import Changed, Failed, Heard, Malformed, Unsure, Untried
from onmysayso_tools.spotify import Found, SpotifyClient, SpotifyError, key, matches_name, music_name, words

log = logging.getLogger(__name__)

MEDIA_TOOL = "media"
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
    "play": "play put on start listen to hear by from again of soundtrack movie film show radio station",
    "pause": "pause hold stop playing", "resume": "resume continue unpause go on play playing keep", "stop": "stop playing",  # not "turn off": with a room's name it is a wish of its own
    "next": "next skip one forward go to", "previous": "previous last back go to one again",
    "volume": "volume turn up down louder quieter softer lower raise make set to percent bit little too loud quiet its is sound more",
}.items()}
RESUMING = "resuming at"
SAME_AGAIN_S = 300.0  # asked for the same words again so soon: more likely the wrong song than a favourite
_AGAIN = re.compile(r"\b(?:again|repeat|replay|one more time|once more|from the (?:start|beginning|top)|start (?:it |that )?over)\b", re.IGNORECASE)
# Words that, with the names of the speakers, make a turn one about this skill.
WORDS: tuple[str, ...] = ("play", "pause", "resume", "skip", "music", "song", "album", "track", "playlist", "radio", "audiobook",
                          "volume", "louder", "quieter", "speaker")
REFUSED_SEARCH = Failed("refused: no music search may leave the house on this turn (the conversation holds private content, or this voice may "
                        "not use the web); the speaker controls still work", "no music search may leave the house on this turn")
REFUSED_BOOK = Failed("refused: audiobooks are played for an identified adult only", "I only play audiobooks for an adult I recognize")
NO_BOOKS = Untried("error: audiobook playback is not turned on", "audiobooks are not turned on")
EMPTY_LIBRARY = Untried("The audiobook library is empty.", "the audiobook library is empty")
RECHECK_S = 60.0  # how long a "music is not set up" answer stands before the backend is looked at again
_AUDIOBOOK = re.compile(r"\baudio ?books?\b", re.I)
_BOOK_WORDS = re.compile(r"\b(?:books?|novel)\b", re.I)
_MUSIC_WORDS = re.compile(r"\b(?:some|music|songs?|albums?|tracks?|artists?|band|playlists?|radio|station|soundtrack|spotify)\b", re.I)
_ROOM = re.compile(r"[a-z0-9 ]{1,40}")
_ENTITY = re.compile(r"media_player\.[a-z0-9_]{1,80}")
_SENSOR = re.compile(r"sensor\.[a-z0-9_]{1,80}")


def _ma_name(query: str) -> str | None:
    """``music_name``, which also lets a long title pass with who it is by: each part is a short name."""
    title, by, artist = query.rpartition(" by ")
    if by and music_name(title) and music_name(artist) and len(artist.split()) <= 4 and len(query.split()) <= MOST_SENT:
        return " ".join(query.split())
    return music_name(query)


class BookOffer(str):
    """A result that lists audiobooks to choose from: only right after one does "pick one" mean a book."""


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
    return re.sub(r"^(?:the|a|an) ", "", _plain(re.split(r": | - | \(", spoken_title(title), maxsplit=1)[0]))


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
_OTHER_VERSION = re.compile(r"\b(?:a ?cappella|acapella|cover|karaoke|instrumental|sing[- ]along|inspired by|tribute|remix|live|sped up|"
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
                other_version=bool(_OTHER_VERSION.search(f"{name} {version}"))))
    return hits


def _ma_pick(results: Mapping[str, list[dict[str, Any]]], query: str, mtype: str | None, origin: str = "") -> Found | None:
    """The hit that is meant. For nearly every title there is somebody unknown who is called exactly that, or has a single of that
    name, so an exact name alone does not decide: what counts is whether other songs and albums among the hits are by the same
    people. "Radiohead" is the band, "Let It Be" is not an artist, and "This Is What It Sounds Like" is the film song "What It
    Sounds Like". A title that only fits needs that; an exact one does not, when nothing better backed is there.
    ``origin``, the film, album or artist it is from: only a hit that says so, or None."""
    hits, wanted, source = _ma_hits(results, query, mtype), _bare(query), _bare(origin) - _FILLERS

    def backing(hit: _Hit) -> int:
        others = (o for o in hits if o is not hit and o.kind in ("track", "album"))
        return min(_WELL_BACKED, sum(bool(o.by & hit.by) for o in others))

    def order(hit: _Hit) -> tuple[bool, int, bool, int]:
        return hit.other_version and not _OTHER_VERSION.search(query), -backing(hit), hit.kind != "track", hit.rank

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
            people.sort(key=lambda h: (-backing(h), -nearness(h), h.rank))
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
    if artist is not None and (not fits or backing(artist) >= max(1, backing(fits[0]))):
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


def media_schema(config: MediaConfig) -> dict[str, Any]:
    kinds = ["music"] + (["audiobook"] if config.audiobooks else [])
    actions = [a for a in ACTIONS if config.audiobooks or a != "suggest_audiobooks"]
    also = {r: sorted(a for a, room in config.aliases.items() if room == r) for r in config.speakers}
    rooms = ", ".join(r + (f" (also called {', '.join(also[r])})" if also[r] else "") for r in sorted(config.speakers))
    books = ("kind=audiobook is for a book: use it when the user has been talking about audiobooks. suggest_audiobooks says "
             "which books there are (never say there are none without it). To pick one for the user, play kind=audiobook "
             "with pick=true. " if config.audiobooks else "")
    return {"type": "function", "function": {
        "name": MEDIA_TOOL,
        "description": (
            "Play music or an audiobook on the house speakers, and control what is playing. action=play needs kind and "
            "query (an artist, album, song, playlist, or an audiobook title). Other actions: pause, resume, stop, next, "
            "previous, volume (level 0-100, or change=up/down), now_playing. room is optional (it defaults to the room "
            f"the user is in). Rooms: {rooms}. {books}If it fails, tell the user the reason it gives. Say briefly what you did; never read out ids or URLs."),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": actions},
            "kind": {"type": "string", "enum": kinds},
            "query": {"type": "string", "description": "what to play, in the user's words"},
            **({"from": {"type": "string", "description": "music only: the film, show, game, album or artist it is from. Always give "
                         "it when the user said one, and keep it out of query"}} if config.music_backend == "music_assistant" else {}),
            "media_type": {"type": "string", "enum": list(MUSIC_TYPES),
                           "description": "music only: what the query names, when the user said (an album, a playlist)"},
            "item_id": {"type": "string", "description": "audiobook only: an id returned by an earlier ambiguous search"},
            **({"pick": {"type": "boolean", "description": "audiobook only: choose a book for the user"}} if config.audiobooks else {}),
            "room": {"type": "string"},
            "level": {"type": "integer", "description": "volume percent"},
            "change": {"type": "string", "enum": ["up", "down"]}},
            "required": ["action"]}}}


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
    music_problem: str = ""  # why the music backend cannot work, once a check said so ("" = none known)
    unchecked: str = ""  # why the last check could not tell (``--check`` reports it; at start-up it is only logged)
    _checked: float = 0.0
    _books: dict[str, _Playing] = field(default_factory=dict)  # speaker entity -> the audiobook we started on it
    _last_played: dict[str, tuple[tuple[str, ...], float]] = field(default_factory=dict)  # speaker entity -> music we started, when
    _lock: threading.Lock = field(default_factory=threading.Lock)
    clock: Callable[[], datetime] = _now

    def schema(self) -> dict[str, Any]:
        return media_schema(self.config)

    def phrases(self) -> list[str]:
        """What a person says when a turn is about this skill."""
        return [*WORDS, *self.config.speakers, *self.config.aliases]

    # ------------------------------------------------------------------ entry point
    def run(self, args: Mapping[str, Any], *, room_hint: str | None = None, may_play_audiobooks: bool = False,
            said: str = "", about_books: bool = False, may_send_out: bool = False) -> str:
        """One call. Never raises; failures come back as text for the model to explain (no ids, no URLs, no tokens).
        ``may_play_audiobooks``: the turn is an identified adult's. The library and its saved place are the household's, so
        any other turn (a guest, a teen, nobody identified) cannot start or resume a book. Pausing or stopping a book an
        adult started saves its true place (the same value, only when the speaker is still on that track), whoever asks.
        ``said`` is what the person said and ``about_books`` whether the last turns were about audiobooks: together they
        decide between a book and music of the same name, because a small model often picks the wrong ``kind``.
        ``may_send_out``: False once the conversation holds private content, or on a turn that may not use the web. Speakers, the book library and Plex are in the
        house and still work; a backend that searches a streaming provider is not asked."""
        action = args.get("action") if isinstance(args, Mapping) else None
        if action not in ACTIONS:
            return Malformed(f"error: action must be one of {list(ACTIONS)}")
        if not may_play_audiobooks and (action == "suggest_audiobooks" or (action == "play" and args.get("kind") == "audiobook")):
            return REFUSED_BOOK
        if action == "suggest_audiobooks":
            try:
                return self.suggest_audiobooks()  # no speaker is involved, so an unknown room is no reason to fail
            except AbsError as e:
                log.warning("media %s failed: %s (%s)", action, type(e).__name__, _log_reason(e))
                return f"error: could not look at the audiobooks: {e.reason}. Tell the user that reason."
        resolved = self._room(args.get("room"), room_hint)
        if isinstance(resolved, str):
            return resolved
        room, entity = resolved
        try:
            if action != "now_playing" and (refused := self._someone_elses(room, entity)) is not None:
                return refused
            if action == "play":
                out = self._play(args, room, entity, may_books=may_play_audiobooks, said=said, about_books=about_books,
                                 may_send_out=may_send_out)
                if RESUMING in out and _AGAIN.search(said):  # "from the start", and it goes on from the saved place: told
                    return Changed(out)
                return self._told(args, room, out)
            if action == "resume" and not may_play_audiobooks and self._holds_book(entity):
                return REFUSED_BOOK
            return self._told(args, room, getattr(self, f"_{action}")(args, room, entity))
        except (HaError, AllowlistError, AbsError, SpotifyError) as e:
            why = getattr(e, "reason", "") or "that is not allowed"
            log.warning("media %s failed: %s (%s)", action, type(e).__name__, _log_reason(e))
            text = f"error: could not {action.replace('_', ' ')} in the {room}: {why}. Tell the user that reason."
            if getattr(e, "unsure", False):
                return Unsure(text, "I'm not sure whether it started playing" if action == "play" else "")
            # The reason may quote the query, which the model may have taken from what this turn must not say aloud.
            return Failed(text, name=str(args.get("query") or ""), named=f"that didn't work: {why}")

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
    def _room(self, named: Any, hint: str | None) -> tuple[str, str] | str:
        if isinstance(named, str) and named.strip():
            key = _room_key(named)
            if key not in self.config.speakers and key not in self.config.aliases:
                key = re.sub(r" (?:speakers?|sound ?bar)$", "", key)  # "the Sonos speaker"
            key = self.config.aliases.get(key, key)
            if key not in self.config.speakers:
                return Untried(f"error: no speaker called {named.strip()[:40]!r}; the rooms are {', '.join(sorted(self.config.speakers))}",
                              "I don't know that speaker", among="I don't know the speaker for {n} of those")
        else:
            key = _room_key(hint or "")
            if key not in self.config.speakers:
                key = self.config.default_room
        return key, self.config.speakers[key]

    def _state(self, entity: str) -> dict[str, Any]:
        st = self.ha.state(entity)
        return st if isinstance(st, dict) else {}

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
              may_send_out: bool) -> str:
        kind, query = args.get("kind"), str(args.get("query") or "").strip()[:200]
        item_id = str(args.get("item_id") or "").strip()
        books = self.config.audiobooks and self.abs is not None and may_books
        if kind == "audiobook":
            return self._play_audiobook(query, item_id, args.get("pick") is True, room, entity)
        if kind not in (None, "", "music"):
            return Malformed("error: kind must be music" + (" or audiobook" if self.config.audiobooks else ""))
        if not query:
            return Malformed("error: missing argument(s) ['query']")
        if "://" in query:
            return Malformed("error: say what to play, not a link")
        # The model says "music" for a book too often to be believed: what was said, and the library, decide.
        # "Some jazz" is music, and so is a song called "Book of Love"; only the word audiobook settles it the other way.
        asked_music = bool(_MUSIC_WORDS.search(said)) and not _AUDIOBOOK.search(said)
        asked_book = not asked_music and bool(_AUDIOBOOK.search(said) or _BOOK_WORDS.search(said))
        hits: list[AbsBook] = []
        if books and (asked_book or not asked_music):
            hits = self._books_called(query, loose=asked_book or about_books)
            if hits and (asked_book or about_books):
                return self._start_one_of(hits, query, room, entity)
        mtype = args.get("media_type") if args.get("media_type") in MUSIC_TYPES else None
        if not may_send_out and self.config.music_backend in ("spotify", "music_assistant"):
            problem = REFUSED_SEARCH  # before the set-up check, which would itself ask Spotify
        else:
            problem = self._not_set_up()
        found: Found | None = None
        nearest = ""
        if not problem and self.config.music_backend == "spotify":
            assert self.spotify is not None
            if mtype == "radio":
                return Untried("error: Spotify cannot play radio; ask for an artist, album, song or playlist")
            if (name := music_name(query)) is None:
                return Malformed("error: query must be just the name of an artist, album, song or playlist")
            try:
                found = self.spotify.find(name, mtype)
            except SpotifyError as e:
                if not hits:
                    raise
                log.warning("music lookup failed, playing the book instead: %s", _log_reason(e))
            if found is None and not hits:
                return Untried(f"Spotify has nothing called {query}.", "Spotify has nothing by that name",
                               among="Spotify has nothing for {n} of those", name=query, named=f"Spotify has nothing called {query}")
        name = _ma_name(query) if not problem and self.config.music_backend == "music_assistant" else None
        origin = str(args.get("from") or "").strip() if self.config.music_backend == "music_assistant" else ""
        if origin and (music_name(origin) is None or len(f"{query} {origin}".split()) > MOST_SENT):
            return Malformed("error: from must be just the name of a film, show, game, album or artist, and query just the title")
        if not problem and self.config.music_backend == "music_assistant":
            if name is None and not hits:
                return Malformed("error: query must be just the name of an artist, album, song or playlist. A film, show, album or "
                                 "artist it is from belongs in from")
        if name is not None:  # a long title is still an owned book's title: it is played, and never sent to the search
            try:
                entry_id = self.ha.music_assistant_entry(entity)
                if entry_id is None:
                    problem = Untried(f"error: the {room} speaker is not a Music Assistant player.",
                                      f"the {room} speaker is not a Music Assistant player")
                else:
                    found, nearest = self._ma_find(entry_id, name, mtype, origin or "")
            except HaError as e:
                if not hits:
                    raise
                log.warning("music lookup failed, playing the book instead: %s", _log_reason(e))
            if not problem and found is None and not hits and origin:
                return Untried(f"Music Assistant has no {query} from {origin}. Nothing was changed. Say so; do not play another one unasked.",
                               "I didn't find that one", name=query, named=f"I didn't find {query} from {origin}")
            if not problem and found is None and not hits:
                ask = f" The first song it found is {nearest}: if that may be meant, ask whether it is." if nearest else ""
                return Untried(f"Music Assistant has nothing like {query}. Nothing was changed.{ask} If it is no music at all (a film, a "
                               "series), say that this cannot be played here.", "Music Assistant has nothing by that name",
                               among="Music Assistant has nothing for {n} of those", name=query,
                               named=f"Music Assistant has nothing called {query}")
        if hits:
            title = spoken_title(hits[0].title)
            if problem or (self.config.music_backend in ("spotify", "music_assistant") and (found is None or not found.exact)):
                return self._start_one_of(hits, query, room, entity)
            other = f"the music ({found.spoken})" if found is not None else "music of that name"
            return f"There is an audiobook called {title} and {other}. Ask the user which one, then call again with that kind."
        if problem:
            return problem
        if found is not None and self.config.music_backend == "music_assistant" and not _AGAIN.search(said):
            before = self._last_played.get(entity)
            now = self._state(entity)
            if (before is not None and before[0] == found.uris and time.monotonic() - before[1] < SAME_AGAIN_S
                    and not origin and " by " not in query.lower()
                    and now.get("state") == "playing" and key(str(_attrs(now).get("media_title") or "")) == key(found.name)):
                return Failed(f"refused: {found.spoken} is playing already, so it is probably not the one they mean. Nothing was changed. "
                              "Ask who it is by, or what film or album it is from, then call again with from.",
                              f"that is the one playing now, {found.spoken}. Who is yours by, or what is it from")
        out = self._play_music(query, mtype, found, room, entity)
        if found is not None and isinstance(out, Changed):
            self._last_played[entity] = (found.uris, time.monotonic())
        return out

    def _ma_find(self, entry_id: str, query: str, mtype: str | None, origin: str) -> tuple[Found | None, str]:
        """What is meant, or None and the first song that was found, to ask about: it knows songs by a line of their text."""
        results = self.ha.music_assistant_search(entry_id, f"{query} {origin}".strip(), media_type=mtype, limit=10)
        found = _ma_pick(results, query, mtype, origin)
        nearest = next((h.found.spoken for h in _ma_hits(results, query, mtype) if h.kind == "track"), "")
        if origin:
            return found, nearest
        title, by, artist = query.rpartition(" by ")
        if (found is None or not found.exact) and by and title.strip() and artist.strip() and mtype in (None, "album", "track"):
            found = _ma_pick(self.ha.music_assistant_search(
                entry_id, title.strip(), media_type=mtype, artist=artist.strip()), query, mtype) or found
        return found, nearest

    def _play_music(self, query: str, mtype: str | None, found: Found | None, room: str, entity: str) -> str:
        backend = self.config.music_backend
        if backend == "plex" and mtype == "radio":
            return Untried("error: the Plex backend cannot play radio; ask for an artist, album, track or playlist")
        self._save_book_position(entity, forget=True)
        if backend == "music_assistant":
            assert found is not None
            self.ha.media_call("music_assistant/play_media", entity, {
                "media_id": found.uris[0], "media_type": found.kind, "enqueue": "replace"})
            return self._done(f"Playing {found.spoken} on the {room} speaker")
        if found is not None:
            for i, uri in enumerate(found.uris):
                try:
                    self.ha.media_call("media_player/play_media", entity, {
                        "media_content_type": "music", "media_content_id": uri, "enqueue": "add" if i else "replace"})
                except HaError as e:
                    if not i:
                        raise
                    log.warning("only %d of %d tracks were queued: %s", i, len(found.uris), _log_reason(e))
                    break
            return self._done(f"Playing {found.spoken} on the {room} speaker")
        key = {"artist": "artist_name", "album": "album_name", "track": "track_name",
               "playlist": "playlist_name"}[mtype or "artist"]
        self.ha.media_call("media_player/play_media", entity, {
            "media_content_type": "music",
            "media_content_id": "plex://" + json.dumps({"library_name": self.config.plex_library, key: query})})
        return self._done(f"Asked for {query} on the {room} speaker")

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

    def _play_audiobook(self, query: str, item_id: str, pick: bool, room: str, entity: str) -> str:
        if not self.config.audiobooks or self.abs is None:
            return NO_BOOKS
        if item_id:
            return self._start_book(item_id, query, room, entity)
        if not query:
            if not pick:
                return self.suggest_audiobooks()
            chosen = self._pick_one()
            return self._start_one_of(chosen, "", room, entity) if chosen else EMPTY_LIBRARY
        hits = self._search_books(query)
        if not hits and (near := self.abs.search(query.rpartition(" by ")[0]) if " by " in query else []):
            return BookOffer("No book by that author, but there is this; ask if it is the one, then call again with kind=audiobook and "
                             "its item_id: " + json.dumps([{"item_id": h.item_id, "title": spoken_title(h.title), "author": h.author}
                                                  for h in near[:3]]))
        if not hits:
            return Untried(f"No audiobook matching {query!r}. Use suggest_audiobooks to say which books there are.",
                           "I didn't find that audiobook", among="I didn't find {n} of those audiobooks",
                           name=query, named=f"I didn't find {query} among the audiobooks")
        return self._start_one_of(hits, query, room, entity)

    def _start_one_of(self, hits: list[AbsBook], query: str, room: str, entity: str) -> str:
        exact = [h for h in hits if _is_called(h, query)]
        if len(hits) > 1 and len(exact) != 1:
            return BookOffer("Several audiobooks match; ask which one, then call again with kind=audiobook and its item_id: "
                             + json.dumps([{"item_id": h.item_id, "title": spoken_title(h.title), "author": h.author} for h in hits[:3]]))
        chosen = exact[0] if exact else hits[0]
        return self._start_book(chosen.item_id, spoken_title(chosen.title), room, entity)

    def _start_book(self, item_id: str, title: str, room: str, entity: str) -> str:
        assert self.abs is not None
        if self.ha.dry_run:
            # Starting a session records the book as in progress on the real server: a dry run opens none and saves
            # nothing (the search above is a read).
            return self._done(f"Would play the audiobook {title or item_id} on the {room} speaker")
        self._save_book_position(entity, forget=True)
        pb = self.abs.start(item_id, title)
        self.ha.media_call("media_player/play_media", entity, {
            "media_content_type": "music", "media_content_id": pb.url})
        playing = f"Playing {pb.title or title} on the {room} speaker"
        seek_s = pb.offset_s if pb.offset_s >= 5 else 0.0
        book = _Playing(item_id, pb.track_start_s, pb.duration_s, pb.url, pb.track_duration_s, keep_s=seek_s)
        with self._lock:
            self._books[entity] = book
        if not seek_s:
            return self._done(playing)
        try:
            self.ha.media_call("media_player/media_seek", entity, {"seek_position": seek_s})
        except HaError as e:  # it plays all the same, only from an earlier place
            log.warning("audiobook seek failed: %s", _log_reason(e))
            if e.unsure:
                return Unsure(f"{playing}, but it is not known whether it skipped ahead to your place.",
                              "it's playing, but I'm not sure I skipped ahead to your place")
            return Failed(f"{playing}, but I could not skip ahead to your place.", "it's playing, but I couldn't skip ahead to your place")
        book.keep_s = 0.0
        return self._done(f"{playing}, {RESUMING} {int(seek_s + pb.track_start_s) // 60} minutes")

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
        """An audiobook we started is what this speaker would resume. A speaker that does not say what it holds counts as
        yes; one that names another app's track does not."""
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

    def _simple(self, service: str, say: str, args: Mapping[str, Any], room: str, entity: str) -> str:
        self.ha.media_call(f"media_player/{service}", entity)
        return self._done(f"{say} in the {room}")

    def _pause(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        self._save_book_position(entity, forget=False)
        return self._simple("media_pause", "Paused", args, room, entity)

    def _resume(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        return self._simple("media_play", "Resumed", args, room, entity)

    def _stop(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        self._save_book_position(entity, forget=True)
        return self._simple("media_stop", "Stopped", args, room, entity)

    def _next(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        self._save_book_position(entity, forget=True)  # skipping tracks breaks the saved offset: stop tracking this book
        return self._simple("media_next_track", "Skipped ahead", args, room, entity)

    def _previous(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        self._save_book_position(entity, forget=True)
        return self._simple("media_previous_track", "Went back", args, room, entity)

    def _volume(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        cap = self.config.max_volume
        level = args.get("level")
        if isinstance(level, bool) or not isinstance(level, (int, float)) or not math.isfinite(level):
            change = args.get("change")
            if change not in ("up", "down"):
                return Malformed("error: give a level from 0 to 100, or change up or down")
            cur = _attrs(self._state(entity)).get("volume_level")
            if not isinstance(cur, (int, float)):
                return Untried(f"error: the {room} speaker did not report its volume", "that speaker doesn't say how loud it is")
            level = cur * 100 + (self.config.volume_step if change == "up" else -self.config.volume_step)
        pct = int(max(0, min(cap, round(level))))
        self.ha.media_call("media_player/volume_set", entity, {"volume_level": pct / 100})
        capped = " (the most I will set)" if level > cap else ""
        return self._done(f"Volume in the {room} is {pct} percent{capped}", heard=not capped)  # less than was asked for: told

    def _now_playing(self, args: Mapping[str, Any], room: str, entity: str) -> str:
        st = self._state(entity)
        attrs = _attrs(st)
        state = str(st.get("state") or "unknown")
        if state not in ("playing", "paused", "buffering"):
            return f"Nothing is playing in the {room} (the speaker is {state})."
        title, who = str(attrs.get("media_title") or "").strip(), str(attrs.get("media_artist") or "").strip()
        what = f"{title} by {who}" if title and who else title or "something I can't name"
        return f"The {room} speaker is {state}: {what}."
