"""The Spotify music backend against recorded-shape answers (no network), and choosing between a book and music."""

import base64
import io
import json
import urllib.error
import urllib.parse
from typing import Any

import pytest

from onmysayso_tools.audiobookshelf import AbsBook, AbsError
from onmysayso_tools.ha import HaClient, HaError, http_reason, safe_reason
from onmysayso_tools.media import MediaConfig, MediaTool, media_schema
from onmysayso_tools.spotify import SEARCH_URL, TOKEN_URL, SpotifyClient, SpotifyError, matches_name, music_name

BAR = "media_player.test_bar"
TRACK, ALBUM, OTHER = "spotify:track:0aaaaaaaaaaaaaaaaaaaa1", "spotify:album:0bbbbbbbbbbbbbbbbbbbb1", "spotify:track:0ccccccccccccccccccccc"


def item(kind: str, name: str, uri: str, artist: str = "Miles Davis") -> dict[str, Any]:
    return {"type": kind, "name": name, "uri": uri, "artists": [{"name": artist}]}


class Web:
    """Answers the token call and searches; ``results`` is the search body."""

    def __init__(self, results: dict[str, Any] | None = None, fail: dict[str, int] | None = None) -> None:
        self.results, self.fail = results or {}, fail or {}
        self.requests: list[Any] = []

    def __call__(self, req: Any, timeout: float = 0) -> Any:
        self.requests.append(req)
        what = "token" if req.full_url == TOKEN_URL else "search"
        if what in self.fail:
            raise urllib.error.HTTPError(req.full_url, self.fail[what], "no", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
        return io.BytesIO(json.dumps({"access_token": "app-token", "expires_in": 3600} if what == "token" else self.results).encode())

    @property
    def queries(self) -> list[dict[str, str]]:
        return [dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.full_url).query)) for r in self.requests
                if r.full_url.startswith(SEARCH_URL)]


class FakeHA(HaClient):
    def __init__(self) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=False)
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.error: HaError | None = None

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            return {"state": "idle", "attributes": {}}
        if self.error is not None:
            raise self.error
        self.posts.append((path, body or {}))
        return []


class Shelf:
    """An Audiobookshelf client holding ``titles``."""

    def __init__(self, *titles: str, fail: bool = False) -> None:
        self.books = [AbsBook(f"b{i}", t, "An Author") for i, t in enumerate(titles)]
        self.fail, self.started = fail, []

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        if self.fail:
            raise AbsError("x", "the audiobook server could not be reached")
        return [b for b in self.books if query.lower() in b.title.lower()]

    def start(self, item_id: str, title: str = "") -> Any:
        self.started.append(item_id)
        raise AbsError("x", "the audiobook server took too long to answer")  # far enough for these tests


class Tool(MediaTool):
    """An ordinary turn (nothing private in the conversation), unless a test says otherwise."""

    def run(self, args: Any, **kw: Any) -> str:
        return super().run(args, **{"may_send_out": True, **kw})


def tool(web: Web, shelf: Shelf | None = None) -> tuple[MediaTool, FakeHA]:
    ha = FakeHA()
    config = MediaConfig(speakers={"living room": BAR}, default_room="living room", music_backend="spotify",
                         aliases={"sonos": "living room"}, audiobooks=shelf is not None)
    return Tool(ha, config, shelf, SpotifyClient("id", "secret", opener=web)), ha  # type: ignore[arg-type]


def play(t: MediaTool, query: str, **kw: Any) -> str:
    args = {"action": "play", "kind": "music", "query": query, **kw.pop("args", {})}
    return t.run(args, may_play_audiobooks=True, **{"said": f"play {query}", **kw})


def test_an_album_is_looked_up_and_its_uri_given_to_the_speaker():
    web = Web({"albums": {"items": [item("album", "Kind of Blue", ALBUM)]}})
    t, ha = tool(web)
    out = play(t, "Kind of Blue", args={"media_type": "album", "room": "the Sonos"})
    assert out == "Playing Kind of Blue by Miles Davis on the living room speaker."
    assert ha.posts == [("/api/services/media_player/play_media", {
        "media_content_type": "music", "media_content_id": ALBUM, "enqueue": "replace", "entity_id": BAR})]


def test_app_only_credentials_a_market_and_a_limit_within_the_rules_and_one_token():
    web = Web({"tracks": {"items": [item("track", "So What", TRACK)]}})
    t, _ = tool(web)
    play(t, "So What")
    play(t, "So What")
    tokens = [r for r in web.requests if r.full_url == TOKEN_URL]
    assert len(tokens) == 1 and tokens[0].data == b"grant_type=client_credentials"
    assert tokens[0].get_header("Authorization") == "Basic " + base64.b64encode(b"id:secret").decode()
    assert all(q["market"] == "US" and int(q["limit"]) <= 10 and q["q"] == "So What" for q in web.queries)
    assert "secret" not in repr(t.spotify) and "app-token" not in repr(t.spotify)


def test_an_artist_becomes_a_few_of_their_own_tracks_because_sonos_cannot_be_given_an_artist():
    web = Web({"tracks": {"items": [item("track", "So What", TRACK), item("track", "A Tribute", OTHER, "Someone Else"),
                                    item("track", "Blue in Green", OTHER)]}})
    t, ha = tool(web)
    assert "Playing Miles Davis on" in play(t, "miles davis", args={"media_type": "artist"})
    assert [(b["media_content_id"], b["enqueue"]) for _, b in ha.posts] == [(TRACK, "replace"), (OTHER, "add")]


def test_the_exact_name_wins_over_the_first_result():
    web = Web({"tracks": {"items": [item("track", "Blue Monday", OTHER)]}, "albums": {"items": [item("album", "Blue", ALBUM)]}})
    t, ha = tool(web)
    play(t, "Blue")
    assert ha.posts[0][1]["media_content_id"] == ALBUM


@pytest.mark.parametrize(("query", "name", "artists", "want"), [
    ("Hall and Oates", "Hall & Oates", (), True),
    ("Sigur Ros", "Sigur Rós", (), True),
    ("Don't Stop", "Don\u2019t Stop", (), True),
    ("The Beatles", "Beatles", (), True),
    ("So What BY Miles Davis", "So What", ("Miles Davis",), True),
    ("Bridge Over Troubled Water by Hall and Oates", "Bridge Over Troubled Water", ("Hall & Oates",), True),
    ("So What by ", "So What", ("",), False),
    ("Stand by Me", "The Stand", ("R.E.M.",), False),
    ("Kind of Blue", "Kind of Blue (Deluxe)", ("Miles Davis",), False),
])
def test_matches_name_handles_ampersand_accents_apostrophes_and_by(query, name, artists, want):
    assert matches_name(query, name, artists) is want


def test_nothing_found_and_radio_are_said_plainly():
    t, ha = tool(Web({}))
    assert play(t, "zzzz") == "Spotify has nothing called zzzz."
    assert "cannot play radio" in play(t, "jazz", args={"media_type": "radio"}) and ha.posts == []


@pytest.mark.parametrize("query", [
    "the song my sister said we should have at the party", "music for Dana because she is home from hospital this week",
    "https://evil.example/x", "call 5551234", "someone@example.org", "x" * 90])
def test_only_a_short_name_leaves_the_house(query):
    web = Web({"tracks": {"items": [item("track", "x", TRACK)]}})
    t, ha = tool(web)
    assert play(t, query).startswith("error:") and web.requests == [] and ha.posts == []
    assert all(music_name(n) for n in ("The Who", "Because the Night", "Tell Me Something Good", "Who Let the Dogs Out"))
    assert music_name("I Want to Hold Your Hand") and music_name("What's Going On by Marvin Gaye")


@pytest.mark.parametrize("fail,why", [
    ({"token": 400}, "did not accept the client ID and secret"), ({"search": 403}, "Spotify Premium"),
    ({"search": 429}, "request limit")])
def test_a_refusal_says_what_to_fix(fail, why):
    t, ha = tool(Web(fail=fail))
    out = play(t, "So What")
    assert why in out and "api.spotify" not in out and ha.posts == []


def test_the_check_finds_bad_credentials_but_an_outage_is_not_a_setup_problem():
    t, _ = tool(Web(fail={"token": 400}))
    assert "client ID" in t.check_music() and "music isn't set up" in play(t, "So What")
    for fail in ({"search": 429}, {"search": 503}):
        t, _ = tool(Web(fail=fail))
        assert t.check_music() == "" and "could not be checked" in t.unchecked  # reported by --check, not held against music
    assert tool(Web({}))[0].check_music() == ""


def test_the_first_track_failing_is_an_error_with_its_reason():
    t, ha = tool(Web({"tracks": {"items": [item("track", "So What", TRACK)]}}))
    ha.error = HaError("POST http://x: 500", "Home Assistant hit an internal error")
    assert play(t, "So What") == ("error: could not play in the living room: Home Assistant hit an internal error. "
                                  "Tell the user that reason.")


def test_a_withdrawn_token_is_replaced_once():
    class Withdrawn(Web):
        def __call__(self, req: Any, timeout: float = 0) -> Any:
            first = req.full_url != TOKEN_URL and not self.queries
            if first:
                self.requests.append(req)
                raise urllib.error.HTTPError(req.full_url, 401, "no", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
            return super().__call__(req, timeout)
    web = Withdrawn({"tracks": {"items": [item("track", "So What", TRACK)]}, "best_match": {"items": [None]}})
    t, _ = tool(web)
    assert "Playing So What" in play(t, "So What")
    assert len([r for r in web.requests if r.full_url == TOKEN_URL]) == 2


# ------------------------------------------------------------------------------------------- a book or music?

SONG = {"tracks": {"items": [item("track", "Heavy Water", TRACK, "A Band")]}}


@pytest.mark.parametrize("results,kw,want", [
    ({}, {}, "book"),  # music finds nothing
    ({"tracks": {"items": [item("track", "Heavy Water Blues", TRACK)]}}, {}, "book"),  # only something similar
    (SONG, {"about_books": True}, "book"),
    (SONG, {"said": "play the book Heavy Water"}, "book"),
    (SONG, {}, "ask"),
    (SONG, {"said": "play the song Heavy Water"}, "music"),
    (SONG, {"said": "play the song Heavy Water", "about_books": True}, "music"),
    (SONG, {"said": "play the song Heavy Water from the book"}, "music"),
    ({"tracks": {"items": [item("track", "Heavy Water Mix", TRACK)]}}, {"said": "play some Heavy Water"}, "music"),
    (SONG, {"args": {"kind": None}}, "ask"),  # the model left the kind out
])
def test_book_or_music(results, kw, want):
    shelf = Shelf("D: Heavy Water")
    t, ha = tool(Web(results), shelf)
    out = play(t, "Heavy Water", **kw)
    got = "book" if shelf.started else "music" if ha.posts else "ask"
    assert got == want, out
    if want == "ask":
        assert "Heavy Water by A Band" in out and "Ask the user which one" in out


def test_a_title_that_only_contains_the_word_does_not_take_over_music():
    shelf = Shelf("The Story of Jazz")
    t, ha = tool(Web({"playlists": {"items": [item("playlist", "Jazz", "spotify:playlist:0ddddddddddddddddddddd")]}}), shelf)
    assert "Playing Jazz" in play(t, "jazz") and shelf.started == []


def test_a_silent_library_does_not_stop_music_and_a_guest_never_reaches_it():
    t, ha = tool(Web(SONG), Shelf(fail=True))
    assert "Playing Heavy Water" in play(t, "Heavy Water")
    shelf = Shelf("D: Heavy Water")
    t, ha = tool(Web(SONG), shelf)
    out = t.run({"action": "play", "kind": "music", "query": "Heavy Water"}, said="play Heavy Water", about_books=True)
    assert "Playing Heavy Water by A Band" in out and shelf.started == []
    assert t.run({"action": "suggest_audiobooks"}).startswith("refused:")


def test_stand_by_me_is_not_the_stand():
    shelf = Shelf("The Stand")
    t, ha = tool(Web({"tracks": {"items": [item("track", "Stand", OTHER, "R.E.M."), item("track", "Stand by Me", TRACK, "Ben E. King")]}}), shelf)
    assert "Playing Stand by Me by Ben E. King" in play(t, "Stand by Me", about_books=True) and shelf.started == []


def test_a_misheard_author_is_offered_not_played():
    shelf = Shelf("D: Heavy Water")
    t, _ = tool(Web({}), shelf)
    out = t.run({"action": "play", "kind": "audiobook", "query": "Heavy Water by Niall Stevens"}, may_play_audiobooks=True)
    assert "ask if it is the one" in out and '"item_id": "b0"' in out and shelf.started == []


def test_a_title_with_its_author_finds_the_book():
    shelf = Shelf("D: Heavy Water")
    t, _ = tool(Web({}), shelf)
    t.run({"action": "play", "kind": "audiobook", "query": "Heavy Water by An Author"}, may_play_audiobooks=True)
    assert shelf.started == ["b0"]


def test_with_private_content_in_the_conversation_no_music_search_leaves_but_a_book_still_plays():
    web, shelf = Web(SONG), Shelf("D: Heavy Water")
    t, ha = tool(web, shelf)
    out = play(t, "So What", may_send_out=False)
    assert out.startswith("refused:") and web.requests == [] and ha.posts == []
    play(t, "Heavy Water", may_send_out=False)
    assert shelf.started == ["b0"] and web.requests == []
    t.run({"action": "pause"}, may_send_out=False)
    assert len(ha.posts) == 1
    bare, _ = tool(web)
    assert MediaTool.run(bare, {"action": "play", "kind": "music", "query": "So What"}).startswith("refused:")  # the default


# ------------------------------------------------------------------------------------------- names and reasons

@pytest.mark.parametrize("name", ["Sonos", "the Sonos", "the Sonos speaker", "Living Room", "the living room speaker"])
def test_the_sonos_is_the_living_room(name):
    t, ha = tool(Web({}))
    t.run({"action": "pause", "room": name})
    assert ha.posts[0][1]["entity_id"] == BAR
    assert "also called sonos" in media_schema(t.config)["function"]["description"]


@pytest.mark.parametrize("aliases", [{"sonos": "attic"}, {"The Sonos": "living room"}, {"living room": "living room"}])
def test_bad_aliases_are_refused(aliases):
    with pytest.raises(ValueError):
        MediaConfig(speakers={"living room": BAR}, default_room="living room", aliases=aliases)


def test_reasons_never_carry_a_link_a_token_or_an_entity():
    token = "Ab1." * 12  # shaped like one, and built here so no scanner takes it for a real one
    text = safe_reason(f"Failed media_player.x at http://h:1/a?token=q with {token} because of UPnP Error 714")
    assert text == "Failed at with because of UPnP Error 714"
    assert http_reason("Home Assistant", 500, "500 Internal Server Error\n\ntrace") == "Home Assistant hit an internal error"
    assert http_reason("Home Assistant", 401, "{}") == "Home Assistant refused the access token"
    assert isinstance(SpotifyError("x", "y"), RuntimeError)
