"""Speaker media tool against a fake Home Assistant and a fake Audiobookshelf (no network, no real speaker)."""

import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsError, AbsPlayback
from onmysayso_tools.ha import AllowlistError, HaClient, HaError, check_media, http_reason
from onmysayso_tools.media import _PLAIN, REFUSED_BOOK, ConfirmAsk, Found, MediaConfig, MediaTool, TvSource, parse_tv
from onmysayso_tools.music_kinds import kind_asked
from onmysayso_voice.transport.wake_gate import PLAIN_STOP_PAUSE
from onmysayso_tools.outcome import Changed, Failed, Heard, Malformed, Untried

SOUNDBAR = "media_player.test_bar"
KITCHEN = "media_player.test_kitchen"


def _ma_item(media_type: str, name: str, uri: str, *artists: str) -> dict[str, Any]:
    out: dict[str, Any] = {"media_type": media_type, "uri": uri, "name": name, "version": "", "image": None}
    if artists:
        out["artists"] = [{"media_type": "artist", "uri": f"library://artist/{a}", "name": a, "version": "", "image": None}
                          for a in artists]
    return out


DEFAULT_MA_CATALOG: dict[str, list[dict[str, Any]]] = {
    "artists": [_ma_item("artist", "Miles Davis", "library://artist/1")],
    "albums": [_ma_item("album", "Kind of Blue", "library://album/2", "Miles Davis")],
    "tracks": [
        _ma_item("track", "So What", "spotify://track/3", "Miles Davis"),
        _ma_item("track", "Stand by Me", "spotify://track/4", "Ben E. King"),
    ],
    "playlists": [_ma_item("playlist", "Late Night Jazz", "library://playlist/5")],
    "radio": [_ma_item("radio", "Jazz FM", "library://radio/6")],
}
MA_KEYS = {"artist": "artists", "album": "albums", "track": "tracks", "playlist": "playlists", "radio": "radio"}


class FakeHA(HaClient):
    """Records every request; entity states come from ``states`` and Music Assistant searches from ``ma_catalog``."""

    def __init__(self, *, dry_run: bool = False, ma_players: set[str] | None = None,
                 ma_catalog: dict[str, list[dict[str, Any]]] | None = None) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=dry_run)
        self.states: dict[str, dict[str, Any]] = {}
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.reads: list[tuple[str, dict[str, Any]]] = []
        self.ma_players: set[str] = {SOUNDBAR, KITCHEN} if ma_players is None else ma_players
        self.ma_catalog: dict[str, list[dict[str, Any]]] = DEFAULT_MA_CATALOG if ma_catalog is None else ma_catalog

    def _ma_search(self, body: dict[str, Any]) -> dict[str, Any]:
        assert body.get("config_entry_id") == "ma-entry-1"
        q = str(body.get("name") or "").lower()
        artist = str(body.get("artist") or "").lower()
        wanted = {MA_KEYS[t] for t in body.get("media_type") or MA_KEYS if t in MA_KEYS}
        res = {k: [] for k in ("artists", "albums", "tracks", "playlists", "radio", "audiobooks", "podcasts")}
        for k in wanted:
            for item in self.ma_catalog.get(k, ()):
                names = [str(a.get("name") or "").lower() for a in item.get("artists") or ()]
                if q and q in str(item.get("name") or "").lower() and (not artist or any(artist in n for n in names)):
                    res[k].append(item)
        return {"changed_states": [], "service_response": res}

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            if path == "/api/services":
                return [{"domain": "media_player"}, {"domain": "music_assistant"}]
            return self.states.get(path.rsplit("/", 1)[-1], {"state": "idle", "attributes": {}})
        data = body or {}
        if path == "/api/template":
            self.reads.append((path, data))
            tpl = str(data.get("template") or "")
            return "ma-entry-1" if any(f"'{e}'" in tpl for e in self.ma_players) else None
        if path == "/api/services/music_assistant/search?return_response":
            self.reads.append((path, data))
            return self._ma_search(data)
        self.posts.append((path, data))
        entity_id = data.get("entity_id")
        if isinstance(entity_id, str):
            cur = self.states.get(entity_id)
            cur_state = str((cur or {}).get("state") or "idle").strip().lower()
            if cur_state not in ("unavailable", "unknown"):
                if path == "/api/services/media_player/repeat_set" and "repeat" in data:
                    entry = self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})
                    entry.setdefault("attributes", {})["repeat"] = data["repeat"]
                elif path == "/api/services/media_player/shuffle_set" and "shuffle" in data:
                    entry = self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})
                    entry.setdefault("attributes", {})["shuffle"] = data["shuffle"]
                elif path == "/api/services/music_assistant/play_media" and "shuffle" in data:
                    entry = self.states.setdefault(entity_id, {"state": "playing", "attributes": {}})
                    entry.setdefault("attributes", {})["shuffle"] = bool(data["shuffle"])
        return []


def cfg(**kw: Any) -> MediaConfig:
    base: dict[str, Any] = {"speakers": {"living room": SOUNDBAR, "kitchen": KITCHEN}, "default_room": "living room",
                            "music_backend": "music_assistant"}
    return MediaConfig(**{**base, **kw})


class Tool(MediaTool):
    """An ordinary turn (nothing private in the conversation), unless a test says otherwise."""

    def run(self, args: Any, **kw: Any) -> str:
        return super().run(args, **{"may_send_out": True, "room_hint": "living room", **kw})


def tool(ha: FakeHA | None = None, abs_client: AbsClient | None = None, **kw: Any) -> tuple[MediaTool, FakeHA]:
    ha = ha or FakeHA()
    return Tool(ha, cfg(audiobooks=abs_client is not None, **kw), abs_client), ha


# ------------------------------------------------------------------------------------------- music

def test_music_assistant_play_searches_then_plays_the_matched_uri():
    t, ha = tool()
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert out == "Playing Miles Davis on the living room speaker."
    assert ha.reads[-1] == ("/api/services/music_assistant/search?return_response",
                            {"config_entry_id": "ma-entry-1", "name": "Miles Davis", "limit": 10, "media_type": ["artist"]})
    assert ha.posts == [("/api/services/music_assistant/play_media",
                         {"media_id": "library://artist/1", "media_type": "artist", "enqueue": "replace",
                          "radio_mode": False, "entity_id": SOUNDBAR})]


@pytest.mark.parametrize(("query", "mtype", "uri", "spoken"), [
    ("Kind of Blue", "album", "library://album/2", "Kind of Blue by Miles Davis"),
    ("So What", "track", "spotify://track/3", "So What by Miles Davis"),
    ("Late Night Jazz", "playlist", "library://playlist/5", "Late Night Jazz"),
    ("Jazz FM", "radio", "library://radio/6", "Jazz FM"),
    ("Stand by Me", "track", "spotify://track/4", "Stand by Me by Ben E. King"),
])
def test_music_assistant_plays_album_track_playlist_radio_and_titles_with_by(query, mtype, uri, spoken):
    t, ha = tool()
    out = t.run({"action": "play", "kind": "music", "query": query, "media_type": mtype})
    assert out == f"Playing {spoken} on the living room speaker."
    assert ha.posts == [("/api/services/music_assistant/play_media",
                         {"media_id": uri, "media_type": mtype, "enqueue": "replace", "entity_id": SOUNDBAR})]
    assert len([p for p, _ in ha.reads if "search" in p]) == 1


@pytest.mark.parametrize("said", [
    "Shuffle the Beatles",
    "play the Beatles on shuffle",
    "only the Beatles",
    "nothing but the Beatles",
    "keep playing the Beatles",
    "don't play anybody else",
])
def test_artist_only_shuffled_sends_radio_false_shuffle_and_repeat_all(said):
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said=said)
    assert out == "Playing only The Beatles, shuffled."
    assert ha.posts == [
        ("/api/services/music_assistant/play_media",
         {"media_id": "library://artist/42", "media_type": "artist", "enqueue": "replace",
          "radio_mode": False, "shuffle": True, "entity_id": SOUNDBAR}),
        ("/api/services/media_player/repeat_set", {"repeat": "all", "entity_id": SOUNDBAR}),
    ]


def test_artist_plain_vs_something_like_and_mode_cleanup_never_touches_manual_modes():
    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "playlists": [_ma_item("playlist", "Late Night Jazz", "library://playlist/5")],
    }
    ha = FakeHA(ma_catalog=cat)
    t, _ = tool(ha)
    # 1. Start artist-only shuffled
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="Shuffle the Beatles")
    ha.posts.clear()
    # 2. Next different request clears ONLY the repeat/shuffle WE set
    t.run({"action": "play", "kind": "music", "query": "Late Night Jazz", "media_type": "playlist"}, said="play Late Night Jazz")
    assert ha.posts == [
        ("/api/services/media_player/repeat_set", {"repeat": "off", "entity_id": SOUNDBAR}),
        ("/api/services/media_player/shuffle_set", {"shuffle": False, "entity_id": SOUNDBAR}),
        ("/api/services/music_assistant/play_media",
         {"media_id": "library://playlist/5", "media_type": "playlist", "enqueue": "replace", "entity_id": SOUNDBAR}),
    ]
    # 3. Manual modes set by hand in the app are NEVER touched on the next request
    ha.posts.clear()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="play something like the Beatles")
    assert ha.posts == [
        ("/api/services/music_assistant/play_media",
         {"media_id": "library://artist/42", "media_type": "artist", "enqueue": "replace",
          "radio_mode": True, "entity_id": SOUNDBAR}),
    ]
    # 4. If user manually changed repeat away from "all", we do not overwrite it (while restoring shuffle WE set)
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "off", "shuffle": False}}
    ha.posts.clear()
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.posts.clear()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "one", "shuffle": True}}
    t.run({"action": "stop"}, said="stop")
    assert [p for p, _ in ha.posts] == [
        "/api/services/media_player/media_stop",
        "/api/services/media_player/shuffle_set",
    ]


def test_artist_only_falls_back_honestly_on_older_server():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}

    class OlderHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "music_assistant/play_media" and data and ("radio_mode" in data or "shuffle" in data):
                raise HaError("extra keys not allowed @ data['radio_mode']", status=400)
            if service == "media_player/repeat_set":
                raise HaError("service not found", status=400)
            super().media_call(service, entity_id, data)

    t, ha = tool(OlderHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    assert "Playing only The Beatles, shuffled" in out
    assert "could not turn off similar music" in out
    assert "could not turn on repeat" in out
    assert ha.posts[0][0] == "/api/services/music_assistant/play_media"
    assert "radio_mode" not in ha.posts[0][1] and "shuffle" not in ha.posts[0][1]


@pytest.mark.parametrize(("query", "said", "extra_args"), [
    ("The Only Ones", "Play The Only Ones", {"only": True}),
    ("Nothing But Thieves", "Play Nothing But Thieves", {"only": True}),
    ("The Beatles", "Play the Beatles only in the kitchen", {"only": True, "room": "kitchen"}),
    ("The Beatles", "Don't shuffle, play the Beatles", {"shuffle": True}),
])
def test_only_and_shuffle_false_positives_do_not_turn_on_artist_only(query, said, extra_args):
    cat = {"artists": [_ma_item("artist", query, "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": query, "media_type": "artist", **extra_args}, said=said)
    assert "Playing only" not in out
    assert "shuffle" not in ha.posts[0][1]
    assert all(p != "/api/services/media_player/repeat_set" for p, _ in ha.posts)


def test_time_limit_is_not_dropped_and_does_not_trigger_artist_only():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist", "only": True},
                said="Play the Beatles but only for half an hour")
    assert "Playing only" not in out
    assert "shuffle" not in ha.posts[0][1]
    assert "time limit" in out.lower() and "half an hour" in out.lower()


def test_shuffle_failure_does_not_contradict_and_playlist_shuffle_is_applied():
    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "playlists": [_ma_item("playlist", "Workout", "library://playlist/7")],
    }

    class NoShuffleHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "music_assistant/play_media" and data and "shuffle" in data:
                raise HaError("extra keys not allowed @ data['shuffle']", status=400)
            if service == "media_player/shuffle_set":
                raise HaError("service not found", status=400)
            super().media_call(service, entity_id, data)

    t, _ = tool(NoShuffleHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    assert "shuffled" not in out.lower().replace("could not turn on shuffle", "")
    assert "could not turn on shuffle" in out.lower()
    # Workout playlist shuffle is actually applied!
    t2, ha2 = tool(FakeHA(ma_catalog=cat))
    out2 = t2.run({"action": "play", "kind": "music", "query": "Workout", "media_type": "playlist"}, said="shuffle my workout playlist")
    assert "shuffled" in out2.lower()
    assert ha2.posts[0][1].get("shuffle") is True


def test_clear_own_modes_retains_state_on_failure_and_stops_cleanly():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}

    class FlakyModesHA(FakeHA):
        fail_state = False
        fail_repeat = False

        def state(self, entity_id: str) -> dict[str, Any]:
            if self.fail_state:
                raise HaError("ha unavailable", status=503)
            return super().state(entity_id)

        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if self.fail_repeat and service == "media_player/repeat_set":
                raise HaError("repeat failed", status=500)
            super().media_call(service, entity_id, data)

    ha = FlakyModesHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    # 1. State lookup failure does not crash stop or drop saved mode state.
    ha.fail_state = True
    t.run({"action": "stop"})
    assert SOUNDBAR in t._own_modes
    # 2. Repeat restore failure keeps repeat_prev while clearing shuffle_prev that succeeded.
    ha.fail_state = False
    ha.fail_repeat = True
    t._clear_own_modes(SOUNDBAR)
    assert SOUNDBAR in t._own_modes and t._own_modes[SOUNDBAR].repeat_prev == "off"
    assert t._own_modes[SOUNDBAR].shuffle_prev is None
    # 3. Retry restores repeat cleanly and clears saved state.
    ha.fail_repeat = False
    ha.posts.clear()
    t._clear_own_modes(SOUNDBAR)
    assert SOUNDBAR not in t._own_modes
    assert any(p[0].endswith("repeat_set") and p[1]["repeat"] == "off" for p in ha.posts)


def test_current_artist_can_be_shuffled_and_spotify_plex_refuse_unapplied_modifiers():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    ha = FakeHA(ma_catalog=cat)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="play the Beatles")
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"media_title": "The Beatles", "repeat": "off", "shuffle": False}}
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="shuffle the Beatles")
    assert "Playing only The Beatles, shuffled." == out
    # Plex refuses shuffle / artist-only instead of ignoring them and reporting success.
    plex_cfg = MediaConfig(speakers={"kitchen": SOUNDBAR}, default_room="kitchen", music_backend="plex", plex_library="Music")
    plex = MediaTool(FakeHA(), plex_cfg)
    res_plex = plex.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    assert "doesn't support" in res_plex.lower() and "artist-only" in res_plex.lower()
    # Spotify refuses shuffle / artist-only instead of ignoring them and reporting success.
    class FakeSpotify:
        def find(self, query, media_type=None):
            return Found("artist", "The Beatles", "The Beatles", ("spotify:artist:1",), True)
    sp_cfg = MediaConfig(speakers={"kitchen": SOUNDBAR}, default_room="kitchen", music_backend="spotify")
    sp = MediaTool(FakeHA(), sp_cfg, spotify=FakeSpotify())
    res_sp = sp.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                    said="shuffle the Beatles", may_send_out=True)
    assert "doesn't support" in res_sp.lower() and "shuffle" in res_sp.lower()


def test_overlapping_playback_on_same_speaker_is_serialized():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "albums": [_ma_item("album", "Kind of Blue", "library://album/9")],
    }
    in_call = threading.Event()
    release = threading.Event()
    events: list[str] = []

    class SlowHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            events.append(f"start:{service}:{data.get('media_type', data.get('repeat', data.get('shuffle', '')))}")
            if service == "music_assistant/play_media" and data and data.get("media_type") == "artist":
                in_call.set()
                release.wait(timeout=3.0)
            super().media_call(service, entity_id, data)
            events.append(f"end:{service}")

    ha = SlowHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t, _ = tool(ha)
    with ThreadPoolExecutor(2) as pool:
        f1 = pool.submit(t.run, {"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
        assert in_call.wait(timeout=2.0)
        f2 = pool.submit(t.run, {"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "album"}, said="play Kind of Blue")
        threading.Event().wait(0.05)
        release.set()
        f1.result(timeout=5.0)
        f2.result(timeout=5.0)
    # Second call must not interleave before first call finishes setting repeat_set.
    first_repeat_end = next(i for i, e in enumerate(events) if e == "end:media_player/repeat_set")
    second_album_start = next(i for i, e in enumerate(events) if "album" in e)
    assert first_repeat_end < second_album_start
    assert SOUNDBAR not in t._own_modes


def test_persisted_playback_modes_recover_after_restart(tmp_path):
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    state_file = tmp_path / "quiet.json"
    ha = FakeHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    cfg = MediaConfig(speakers={"kitchen": SOUNDBAR}, default_room="kitchen", music_backend="music_assistant")
    t1 = MediaTool(ha, cfg, quiet_state_path=state_file)
    t1.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
           said="only the Beatles", may_send_out=True)
    # Simulate restart while speaker is now idle with repeat=all and shuffle=True left behind.
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "all", "shuffle": True}}
    ha.posts.clear()
    t2 = MediaTool(ha, cfg, quiet_state_path=state_file)
    t2.restore_stale()
    assert SOUNDBAR not in t2._own_modes
    assert any(p[0].endswith("repeat_set") and p[1]["repeat"] == "off" for p in ha.posts)
    assert any(p[0].endswith("shuffle_set") and p[1]["shuffle"] is False for p in ha.posts)


def test_restores_previous_modes_clears_on_audiobook_and_handles_unsure_504():
    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "playlists": [_ma_item("playlist", "Late Night Jazz", "library://playlist/5")],
    }
    ha = FakeHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "one", "shuffle": True}}
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.posts.clear()
    # Next play restores repeat="one" and leaves shuffle=True alone (we didn't change shuffle).
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    t.run({"action": "play", "kind": "music", "query": "Late Night Jazz", "media_type": "playlist"}, said="play Late Night Jazz")
    assert ha.posts[0] == ("/api/services/media_player/repeat_set", {"repeat": "one", "entity_id": SOUNDBAR})
    assert all(p != "/api/services/media_player/shuffle_set" for p, _ in ha.posts)

    # Unsure 504 at repeat_set counts as ours so stop restores previous repeat="off".
    class TimeoutRepeatHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "media_player/repeat_set" and data and data.get("repeat") == "all":
                raise HaError("timeout", status=504, unsure=True)
            super().media_call(service, entity_id, data)

    ha_t = TimeoutRepeatHA(ma_catalog=cat)
    ha_t.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "off", "shuffle": False}}
    t_t, _ = tool(ha_t)
    t_t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha_t.posts.clear()
    ha_t.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    t_t.run({"action": "stop"}, said="stop")
    assert ("/api/services/media_player/repeat_set", {"repeat": "off", "entity_id": SOUNDBAR}) in ha_t.posts

    # Starting an audiobook clears what WE set.
    from onmysayso_tools.audiobookshelf import AbsBook, AbsPlayback
    from onmysayso_tools.media import MediaConfig

    class FakeAbs:
        def search(self, q):
            return [AbsBook("b1", "Dune", "Frank Herbert")] if "dune" in q.lower() else []

        def start(self, item_id, title=""):
            return AbsPlayback("b1", "Dune", "http://abs/b1.mp3", 0.0, 0.0, 3600.0)

    cfg = MediaConfig(speakers={"living room": SOUNDBAR, "kitchen": KITCHEN}, default_room="living room",
                      music_backend="music_assistant", audiobooks=True)
    ha_b = FakeHA(ma_catalog=cat)
    ha_b.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "off", "shuffle": False}}
    t_b = MediaTool(ha_b, cfg, abs=FakeAbs())
    t_b.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
            room_hint="living room", may_send_out=True, said="only the Beatles")
    ha_b.posts.clear()
    ha_b.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    t_b.run({"action": "play", "kind": "audiobook", "query": "Dune"}, room_hint="living room", may_play_audiobooks=True, said="play audiobook Dune")
    assert ("/api/services/media_player/repeat_set", {"repeat": "off", "entity_id": SOUNDBAR}) in ha_b.posts
    assert ("/api/services/media_player/shuffle_set", {"shuffle": False, "entity_id": SOUNDBAR}) in ha_b.posts


def test_only_survives_room_confirmation_question():
    from onmysayso_tools.media import ConfirmAsk

    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    ha = FakeHA(ma_catalog=cat)
    t, _ = tool(ha)
    asked = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                  room_hint="office", said="only the Beatles")
    assert isinstance(asked, ConfirmAsk)
    out = t.run({"_exact": asked.confirm[1]["_exact"]})
    assert "Playing only The Beatles, shuffled" in out
    assert ha.posts[0][1].get("shuffle") is True and ha.posts[0][1].get("radio_mode") is False
    assert ha.posts[1] == ("/api/services/media_player/repeat_set", {"repeat": "all", "entity_id": SOUNDBAR})


@pytest.mark.parametrize(("said", "extra_args", "expect_time"), [
    ("Play only the Beatles in the kitchen", {"only": True, "room": "kitchen"}, None),
    ("Play only the Beatles in the kitchen", {}, None),
    ("Play only the Beatles for an hour", {"only": True}, "for an hour"),
    ("Play only the Beatles tonight", {"only": True}, None),
    ("Play just the Beatles", {}, None),
    ("Play just the Beatles in the kitchen", {"room": "kitchen"}, None),
    ("Play the Beatles and nobody else", {}, None),
])
def test_artist_only_before_query_with_room_time_and_alt_wordings(said, extra_args, expect_time):
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist", **extra_args}, said=said)
    assert "Playing only The Beatles, shuffled" in out
    assert ha.posts[0][1].get("radio_mode") is False
    assert ha.posts[0][1].get("shuffle") is True
    if expect_time:
        assert expect_time in out.lower()


def test_just_play_the_beatles_is_not_artist_only():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                said="Just play the Beatles")
    assert "Playing only" not in out
    assert "shuffle" not in ha.posts[0][1]


def test_until_word_time_limit_is_noticed_and_not_artist_only():
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    for phrase in ("until ten", "until ten thirty"):
        ha.posts.clear()
        out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                    said=f"Play the Beatles {phrase}")
        assert "Playing only" not in out
        assert "shuffle" not in ha.posts[0][1]
        assert "time limit" in out.lower() and phrase in out.lower()


@pytest.mark.parametrize("said", [
    "Play only the Beatles, don't shuffle",
    "Play the Beatles in order, only them",
])
def test_artist_only_without_shuffle_respects_no_shuffle(said):
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    t, ha = tool(FakeHA(ma_catalog=cat))
    out = t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said=said)
    assert out == "Playing only The Beatles."
    assert "shuffled" not in out.lower()
    assert ha.posts[0][1].get("radio_mode") is False
    assert "shuffle" not in ha.posts[0][1]
    assert ha.posts[1] == ("/api/services/media_player/repeat_set", {"repeat": "all", "entity_id": SOUNDBAR})


def test_two_only_requests_on_slow_server_keep_original_modes():
    cat = {
        "artists": [
            _ma_item("artist", "The Beatles", "library://artist/42"),
            _ma_item("artist", "Queen", "library://artist/99"),
        ],
    }
    ha = FakeHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "off", "shuffle": False}}
    t, _ = tool(ha)
    # 1. First only request
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    # 2. Second only request while HA STILL reports OUR repeat="all", shuffle=True
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"repeat": "all", "shuffle": True}}
    t.run({"action": "play", "kind": "music", "query": "Queen", "media_type": "artist"}, said="only Queen")
    ha.posts.clear()
    # 3. Stop must STILL restore user's original repeat="off", shuffle=False
    t.run({"action": "stop"}, said="stop")
    assert ("/api/services/media_player/repeat_set", {"repeat": "off", "entity_id": SOUNDBAR}) in ha.posts
    assert ("/api/services/media_player/shuffle_set", {"shuffle": False, "entity_id": SOUNDBAR}) in ha.posts


def test_music_assistant_retries_title_by_artist_and_prefers_exact_match_across_categories():
    cat = {
        "artists": [_ma_item("artist", "So What Band", "library://artist/9")],
        "tracks": [_ma_item("track", "So What", "spotify://track/3", "Miles Davis")],
    }
    t, ha = tool(FakeHA(ma_catalog=cat))
    assert t.run({"action": "play", "kind": "music", "query": "So What by Miles Davis"}) == (
        "Playing So What by Miles Davis on the living room speaker.")
    searches = [b for p, b in ha.reads if "search" in p]
    assert searches == [
        {"config_entry_id": "ma-entry-1", "name": "So What by Miles Davis", "limit": 10},
        {"config_entry_id": "ma-entry-1", "name": "So What", "limit": 5, "artist": "Miles Davis"},
    ]
    ha.reads.clear()
    ha.posts.clear()
    assert t.run({"action": "play", "kind": "music", "query": "So What"}) == (
        "Playing So What by Miles Davis on the living room speaker.")
    assert ha.posts[0][1]["media_id"] == "spotify://track/3"


def test_music_assistant_reports_nothing_found_and_skips_items_without_uri():
    t, ha = tool(FakeHA(ma_catalog={"tracks": [_ma_item("track", "Ghost", "")]}))
    out = t.run({"action": "play", "kind": "music", "query": "Ghost"})
    assert type(out) is Untried and "Music Assistant has nothing like Ghost. Nothing was changed. If it is no music at all (a film, a series), say that this cannot be played here." == out and ha.posts == []
    # Wrong media_type does not fall back to another category.
    t2, ha2 = tool()
    out2 = t2.run({"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "track"})
    assert type(out2) is Untried and "nothing like Kind of Blue" in out2 and ha2.posts == []


def test_music_assistant_reports_a_non_ma_speaker_and_keeps_transport_controls_working():
    ha = FakeHA(ma_players={SOUNDBAR})
    t, _ = tool(ha)
    assert t.check_music() == ""  # one speaker IS a Music Assistant player
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "room": "kitchen"})
    assert type(out) is Untried and "kitchen speaker is not a Music Assistant player" in out
    assert ha.posts == [] and not any("search" in p for p, _ in ha.reads)
    assert isinstance(t.run({"action": "pause", "room": "kitchen"}), Changed)
    assert ha.posts[-1][0] == "/api/services/media_player/media_pause"
    # None of the configured speakers is a Music Assistant player: reported at check time too.
    t_none, _ = tool(FakeHA(ma_players=set()))
    assert t_none.check_music() == "none of the configured speakers is a Music Assistant player"


def test_music_assistant_search_errors_and_guards():
    with pytest.raises(AllowlistError):
        FakeHA().music_assistant_entry("light.office")
    with pytest.raises(HaError, match="config_entry_id"):
        FakeHA().music_assistant_search("", "jazz")

    class BadSearch(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if "search" in path:
                return {"changed_states": []}
            return super()._req(method, path, body)

    out = tool(BadSearch())[0].run({"action": "play", "kind": "music", "query": "Miles Davis"})
    assert isinstance(out, Failed) and "answer I couldn't use" in out

    class FailingSearch(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if "search" in path:
                raise HaError("POST search: http 500", "Home Assistant hit an internal error", status=500)
            return super()._req(method, path, body)

    out2 = tool(FailingSearch())[0].run({"action": "play", "kind": "music", "query": "Miles Davis"})
    assert isinstance(out2, Failed) and "internal error" in out2


def test_music_assistant_play_media_failure_and_no_domain_check(caplog: pytest.LogCaptureFixture) -> None:
    class FailingPlay(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/api/services/music_assistant/play_media":
                raise HaError("POST play_media: http 500",
                              http_reason("Home Assistant", 500, '{"message": "Player unavailable for Miles Davis"}'),
                              status=500)
            return super()._req(method, path, body)

    out = tool(FailingPlay())[0].run({"action": "play", "kind": "music", "query": "Miles Davis"})
    assert isinstance(out, Failed) and "Player unavailable" in out
    assert "HaError (http 500)" in caplog.text and "Miles Davis" not in caplog.text

    class NoMA(FakeHA):
        def service_domains(self) -> set[str]:
            return {"media_player", "light"}

    assert tool(NoMA())[0].check_music() == "Home Assistant has no Music Assistant integration"


def test_music_assistant_audiobook_disambiguation() -> None:
    cat = {"tracks": [_ma_item("track", "Heavy Water", "spotify://track/10", "Some Artist"),
                      _ma_item("track", "Blue Water", "spotify://track/11", "Other Artist")]}
    t, ha, fake = abs_tool()
    ha.ma_catalog = cat
    fake.search_books = [hit("li_1", "Heavy Water")]
    # Exact music match + matching audiobook -> asks which one
    out = t.run({"action": "play", "kind": "music", "query": "Heavy Water"}, may_play_audiobooks=True)
    assert "Ask the user which one" in out and "Heavy Water by Some Artist" in out and ha.posts == []
    # Partial music match only + matching audiobook -> plays the audiobook
    ha.ma_catalog = {"tracks": [_ma_item("track", "Heavy Water Blues", "spotify://track/12", "Other")]}
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": "/t/1"}]}
    out2 = t.run({"action": "play", "kind": "music", "query": "Heavy Water"}, may_play_audiobooks=True)
    assert out2.startswith("Playing Heavy Water") and ha.posts[-1][0] == "/api/services/media_player/play_media"
    # Non-MA speaker + matching audiobook -> plays the audiobook
    ha.ma_players = set()
    ha.posts.clear()
    out3 = t.run({"action": "play", "kind": "music", "query": "Heavy Water"}, may_play_audiobooks=True)
    assert out3.startswith("Playing Heavy Water") and ha.posts[-1][0] == "/api/services/media_player/play_media"


@pytest.mark.parametrize(("query", "ma_item", "book_author"), [
    ("Hall and Oates", _ma_item("artist", "Hall & Oates", "library://artist/20"), "A. Author"),
    ("Sigur Ros", _ma_item("artist", "Sigur Rós", "library://artist/21"), "A. Author"),
    ("Bridge Over Troubled Water by Hall and Oates",
     _ma_item("track", "Bridge Over Troubled Water", "library://track/22", "Hall & Oates"), "Hall & Oates"),
    ("Don't Stop", _ma_item("track", "Don\u2019t Stop", "library://track/23", "Fleetwood Mac"), "A. Author"),
])
def test_music_assistant_exact_match_handles_ampersand_accents_and_disambiguation(
    query: str, ma_item: dict[str, Any], book_author: str
) -> None:
    class ExactSearchHA(FakeHA):
        def _ma_search(self, body: dict[str, Any]) -> dict[str, Any]:
            res = {k: [] for k in ("artists", "albums", "tracks", "playlists", "radio", "audiobooks", "podcasts")}
            res[MA_KEYS[ma_item["media_type"]]].append(ma_item)
            return {"changed_states": [], "service_response": res}

    t, _, fake = abs_tool()
    ha_search = ExactSearchHA()
    t.ha = ha_search
    book_title = query.rpartition(" by ")[0] if " by " in query else query
    fake.search_books = [{"libraryItem": {"id": "li_1", "media": {"metadata": {"title": book_title, "authorName": book_author}}}}]
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": "/t/1"}]}
    out = t.run({"action": "play", "kind": "music", "query": query}, may_play_audiobooks=True)
    assert "Ask the user which one" in out and ha_search.posts == []
    assert len([p for p, _ in ha_search.reads if "search" in p]) == 1


@pytest.mark.parametrize("query", [
    "the song my sister said reminded her of jane@example.com 90210",
    "call 5551234",
])
def test_music_assistant_refuses_non_name_query_without_searching(query: str) -> None:
    t, ha = tool()
    out = t.run({"action": "play", "kind": "music", "query": query})
    assert type(out) is Malformed and ha.posts == [] and ha.reads == []


def test_music_assistant_entry_lookup_failure_falls_back_to_audiobook() -> None:
    class FailingTemplate(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/api/template":
                raise HaError("POST template: http 500", "Home Assistant hit an internal error", status=500)
            return super()._req(method, path, body)

    t, ha, fake = abs_tool()
    t.ha = failing = FailingTemplate()
    fake.search_books = [hit("li_1", "Heavy Water")]
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": "/t/1"}]}
    out = t.run({"action": "play", "kind": "music", "query": "Heavy Water"}, may_play_audiobooks=True)
    assert out.startswith("Playing Heavy Water") and failing.posts[-1][0] == "/api/services/media_player/play_media"
    # Without a matching audiobook, the template failure is still reported.
    fake.search_books = []
    out2 = t.run({"action": "play", "kind": "music", "query": "Miles Davis"}, may_play_audiobooks=True)
    assert isinstance(out2, Failed) and "internal error" in out2


def test_music_assistant_entry_template_checks_integration_and_tojson() -> None:
    t, ha = tool()
    t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    tpl = next(b["template"] for p, b in ha.reads if p == "/api/template")
    assert "integration_entities('music_assistant')" in tpl and "config_entry_id(e) | tojson" in tpl


def test_plex_backend_uses_a_plex_content_id_on_the_speaker():
    t, ha = tool(music_backend="plex", plex_library="Music")
    t.run({"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "album"})
    path, body = ha.posts[0]
    assert path == "/api/services/media_player/play_media" and body["entity_id"] == SOUNDBAR
    assert body["media_content_type"] == "music"
    assert body["media_content_id"] == 'plex://{"library_name": "Music", "album_name": "Kind of Blue"}'


def test_room_is_resolved_by_exact_name_then_the_calling_room_then_the_default():
    t, ha = tool()
    t.run({"action": "pause", "room": "the Kitchen"})
    t.run({"action": "pause"}, room_hint="kitchen")
    t.run({"action": "pause"}, room_hint="garage")
    assert [b["entity_id"] for _, b in ha.posts] == [KITCHEN, KITCHEN, SOUNDBAR]


def test_an_unknown_room_is_an_error_that_lists_the_known_ones_and_sends_nothing():
    t, ha = tool()
    out = t.run({"action": "play", "kind": "music", "query": "x", "room": "bathroom"})
    assert out.startswith("error: no speaker called") and "kitchen" in out and ha.posts == []


def test_a_speaker_on_a_tv_input_is_left_alone():
    t, ha = tool()
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"source": "TV"}}
    out = t.run({"action": "play", "kind": "music", "query": "jazz"})
    assert out.startswith("refused:") and ha.posts == []


def test_dry_run_sends_nothing_and_says_so():
    ha = FakeHA(dry_run=True)
    t, _ = tool(ha)
    out = t.run({"action": "play", "kind": "music", "query": "jazz"})
    assert out.endswith("(dry run, nothing sent).") and ha.posts == [] and len(ha.calls) == 1


@pytest.mark.parametrize("args", [{}, {"action": "launch"}, {"action": "play", "kind": "video", "query": "x"},
                                  {"action": "play", "kind": "music"}])
def test_bad_arguments_are_errors(args):
    t, ha = tool()
    assert t.run(args).startswith("error:") and ha.posts == []


def test_transport_actions_map_to_media_services():
    t, ha = tool()
    for a in ("pause", "resume", "stop", "next", "previous"):
        t.run({"action": a})
    assert [p.rsplit("/", 1)[-1] for p, _ in ha.posts] == [
        "media_pause", "media_play", "media_stop", "media_next_track", "media_previous_track"]


def test_volume_is_capped_and_relative_changes_use_the_speakers_level():
    t, ha = tool(max_volume=60, volume_step=10)
    assert "60 percent" in t.run({"action": "volume", "level": 100})
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"volume_level": 0.3}}
    assert "40 percent" in t.run({"action": "volume", "change": "up"})
    assert [b["volume_level"] for _, b in ha.posts] == [0.6, 0.4]
    assert t.run({"action": "volume"}).startswith("error:")


def test_now_playing_reads_state_and_never_writes():
    t, ha = tool()
    assert "Nothing is playing" in t.run({"action": "now_playing"})
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"media_title": "So What", "media_artist": "Miles Davis"}}
    assert t.run({"action": "now_playing"}) == "The living room speaker is playing: So What by Miles Davis."
    assert ha.posts == []


def test_audiobooks_and_book_reading_are_off_by_default():
    t, ha = tool()
    assert "not turned on" in t.run({"action": "play", "kind": "audiobook", "query": "Dune"}, may_play_audiobooks=True)
    assert "audiobook" not in json.dumps(t.schema()["function"]["parameters"]["properties"]["kind"])
    assert t.run({"action": "play", "kind": "book", "query": "Dune"}).startswith("error:") and ha.posts == []


# ------------------------------------------------------------------------------------------- guards

@pytest.mark.parametrize("path", ["/api/services/light/turn_on", "/api/services/lock/unlock", "/api/services/script/turn_on",
                                  "/api/services/media_player/select_source", "/api/states", "/api/services/media_player/"])
def test_check_media_refuses_anything_but_the_media_services(path):
    with pytest.raises(AllowlistError):
        check_media(path)


@pytest.mark.parametrize("entity", ["light.office", "lock.front", "media_player.", "media_player.A", "media_player.x/../y"])
def test_media_call_refuses_non_media_player_targets(entity):
    with pytest.raises(AllowlistError):
        FakeHA().media_call("media_player/media_pause", entity)


def test_media_config_rejects_bad_sites():
    with pytest.raises(ValueError):
        MediaConfig(speakers={}, default_room="x")
    with pytest.raises(ValueError):
        MediaConfig(speakers={"den": "light.den"}, default_room="den")
    with pytest.raises(ValueError):
        cfg(default_room="attic")
    with pytest.raises(ValueError):
        cfg(music_backend="tidal")


# ------------------------------------------------------------------------------------------- audiobooks

class FakeAbs:
    """An opener serving recorded-shape Audiobookshelf responses; records (method, path, body)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.search_books: list[dict[str, Any]] = []
        self.session: dict[str, Any] = {}

    def __call__(self, req: Any, timeout: float = 0) -> Any:
        path = req.full_url.split(":13378", 1)[1]
        body = json.loads(req.data) if req.data else None
        self.calls.append((req.get_method(), path, body))
        assert req.get_header("Authorization") == "Bearer abs-secret"
        if "/search" in path:
            out: Any = {"book": self.search_books}
        elif path.endswith("/play"):
            out = self.session
        else:
            out = {}
        return _Resp(json.dumps(out).encode())


class _Resp(io.BytesIO):
    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: object) -> None:
        return None


def hit(item_id: str, title: str) -> dict[str, Any]:
    return {"libraryItem": {"id": item_id, "media": {"metadata": {"title": title, "authorName": "A. Author"}}}}


NOW = datetime(2026, 12, 22, 12, 0, 0, tzinfo=UTC)
TRACK2 = "http://abs.example:13378/public/session/s1/track/2"


def abs_tool(dry_run: bool = False) -> tuple[MediaTool, FakeHA, FakeAbs]:
    fake = FakeAbs()
    client = AbsClient("http://abs.example:13378", "abs-secret", library_id="lib1", opener=fake)
    t, ha = tool(FakeHA(dry_run=dry_run), abs_client=client)
    t.clock = lambda: NOW
    return t, ha, fake


def on_speaker(pos: float, *, state: str = "playing", url: str = TRACK2, updated: timedelta | None = timedelta(0),
               duration: float | None = None) -> dict[str, Any]:
    """What HA reports: ``media_position`` as of ``media_position_updated_at`` (``updated`` before NOW)."""
    attrs: dict[str, Any] = {"media_position": pos, "media_content_id": url}
    if updated is not None:
        attrs["media_position_updated_at"] = (NOW - updated).isoformat()
    if duration is not None:
        attrs["media_duration"] = duration
    return {"state": state, "attributes": attrs}


def start_long_walk(t: MediaTool, fake: FakeAbs) -> None:
    fake.search_books = [hit("li_1", "The Long Walk")]
    fake.session = {"displayTitle": "The Long Walk", "currentTime": 4000, "duration": 36000, "audioTracks": [
        {"startOffset": 0, "duration": 3600, "contentUrl": "/public/session/s1/track/1"},
        {"startOffset": 3600, "duration": 3600, "contentUrl": "/public/session/s1/track/2"}]}
    assert t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True).startswith("Playing")


def saves(fake: FakeAbs) -> list[Any]:
    return [c for c in fake.calls if c[0] == "PATCH"]


def test_audiobook_play_starts_the_track_at_the_saved_position_and_pause_saves_it_back():
    t, ha, fake = abs_tool()
    fake.search_books = [hit("li_1", "The Long Walk")]
    fake.session = {"displayTitle": "The Long Walk", "currentTime": 4000, "duration": 36000, "audioTracks": [
        {"startOffset": 0, "duration": 3600, "contentUrl": "/public/session/s1/track/1"},
        {"startOffset": 3600, "duration": 3600, "contentUrl": "/public/session/s1/track/2"}]}
    out = t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True)
    assert out == "Playing The Long Walk on the living room speaker, resuming at 66 minutes."
    (p1, b1), (p2, b2) = ha.posts
    assert p1.endswith("/media_player/play_media") and b1["media_content_id"] == "http://abs.example:13378/public/session/s1/track/2"
    assert p2.endswith("/media_player/media_seek") and b2["seek_position"] == 400
    ha.states[SOUNDBAR] = on_speaker(700)
    t.run({"action": "pause"})
    assert fake.calls[-1] == ("PATCH", "/api/me/progress/li_1",
                              {"currentTime": 4300.0, "duration": 36000.0, "progress": 0.11944})


def test_ambiguous_audiobook_search_asks_instead_of_guessing():
    t, ha, fake = abs_tool()
    fake.search_books = [hit("a", "Dune"), hit("b", "Dune Messiah")]
    out = t.run({"action": "play", "kind": "audiobook", "query": "dun"}, may_play_audiobooks=True)
    assert out.startswith("Several audiobooks match") and '"item_id": "b"' in out and ha.posts == []
    fake.search_books = [hit("a", "Dune"), hit("b", "Dune Messiah")]
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": "/t/1"}]}
    assert t.run({"action": "play", "kind": "audiobook", "query": "Dune"}, may_play_audiobooks=True).startswith("Playing")


def test_audiobook_failure_is_an_error_without_the_token_or_url():
    t, ha, fake = abs_tool()
    fake.search_books = [hit("a", "Dune")]
    fake.session = {"audioTracks": []}
    out = t.run({"action": "play", "kind": "audiobook", "query": "Dune"}, may_play_audiobooks=True)
    assert out.startswith("error:") and "abs-secret" not in out and "abs.example" not in out and ha.posts == []
    assert "abs-secret" not in repr(t.abs)
    assert isinstance(AbsError("x"), RuntimeError)


# ------------------------------------------------------------------------------------------- review fixes

def test_a_link_is_not_something_to_play_and_plex_cannot_play_radio():
    t, ha = tool()
    assert t.run({"action": "play", "kind": "music", "query": "http://evil.example/x.mp3"}).startswith("error:")
    p, ha2 = tool(music_backend="plex")
    assert "cannot play radio" in p.run({"action": "play", "kind": "music", "query": "jazz", "media_type": "radio"})
    assert ha.posts == [] and ha2.posts == []


def test_room_names_in_config_must_already_be_in_the_form_a_spoken_name_resolves_to():
    for bad in ("the den", "living  room", " den"):
        with pytest.raises(ValueError):
            MediaConfig(speakers={bad: SOUNDBAR}, default_room=bad)


def test_next_stops_tracking_a_book_so_a_later_pause_cannot_save_a_wrong_offset():
    t, ha, fake = abs_tool()
    fake.search_books = [hit("li_1", "The Long Walk")]
    fake.session = {"currentTime": 10, "duration": 100, "audioTracks": [{"startOffset": 0, "duration": 100, "contentUrl": "/t/1"}]}
    t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True)
    ha.states[SOUNDBAR] = on_speaker(30, url="http://abs.example:13378/t/1")
    t.run({"action": "next"})
    saved = [c for c in fake.calls if c[0] == "PATCH"]
    t.run({"action": "pause"})
    assert len(saved) == 1 and [c for c in fake.calls if c[0] == "PATCH"] == saved


@pytest.mark.parametrize("track", ["http://evil.example/a.mp3", "//evil.example/a.mp3", "file:///etc/passwd"])
def test_a_track_url_off_the_audiobookshelf_server_is_refused(track):
    t, ha, fake = abs_tool()
    fake.search_books = [hit("li_1", "Dune")]
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": track}]}
    assert t.run({"action": "play", "kind": "audiobook", "query": "Dune"}, may_play_audiobooks=True).startswith("error:") and ha.posts == []


@pytest.mark.parametrize("item_id", ["../x", "a/b", "..", "a b", "x" * 80])
def test_an_item_id_must_look_like_an_id(item_id):
    t, ha, fake = abs_tool()
    assert t.run({"action": "play", "kind": "audiobook", "item_id": item_id}, may_play_audiobooks=True).startswith("error:")
    assert ha.posts == [] and not any(c[1].startswith("/api/items") for c in fake.calls)


def test_a_nonsense_volume_level_is_an_error_not_a_crash():
    t, ha = tool()
    assert t.run({"action": "volume", "level": float("nan")}).startswith("error:") and ha.posts == []


# ------------------------------------------------------------------------------------------- review fixes

def test_a_playing_speakers_stale_position_is_brought_up_to_now_before_it_is_saved():
    """HA only refreshes media_position on a state change: 30 minutes into the book it still says what it said at the start."""
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(400, updated=timedelta(minutes=30))
    t.run({"action": "pause"})
    assert saves(fake)[-1][2]["currentTime"] == 3600 + 400 + 1800


def test_a_position_past_the_end_of_the_track_is_held_to_the_track():
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(400, updated=timedelta(hours=5), duration=3600)
    t.run({"action": "pause"})
    assert saves(fake)[-1][2]["currentTime"] == 3600 + 3600


def test_a_playing_position_that_is_not_dated_is_not_saved():
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(400, updated=None)
    t.run({"action": "pause"})
    assert saves(fake) == []


def test_a_paused_speakers_position_is_saved_as_reported_and_an_idle_one_is_not():
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(900, state="paused", updated=timedelta(hours=2))
    t.run({"action": "stop"})
    assert saves(fake)[-1][2]["currentTime"] == 3600 + 900
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(900, state="idle")
    t.run({"action": "stop"})
    assert len(saves(fake)) == 1


@pytest.mark.parametrize("action", ["pause", "stop", "next", "previous"])
def test_pause_or_stop_does_not_save_what_another_app_is_playing_as_the_books_position(action):
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(12, url="spotify:track:other")  # someone cast something else to the speaker
    t.run({"action": action})
    assert saves(fake) == []


def test_playing_music_over_a_book_saves_the_book_first_and_only_when_it_is_still_the_book():
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(200)
    t.run({"action": "play", "kind": "music", "query": "jazz"})
    assert saves(fake)[-1][2]["currentTime"] == 3800


def test_a_dry_run_opens_no_session_and_writes_nothing_to_audiobookshelf():
    t, ha, fake = abs_tool(dry_run=True)
    fake.search_books = [hit("li_1", "The Long Walk")]
    out = t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True)
    assert out.startswith("Would play the audiobook The Long Walk") and "dry run" in out
    ha.states[SOUNDBAR] = on_speaker(200)
    t.run({"action": "pause"})
    t.run({"action": "stop"})
    assert [c for c in fake.calls if c[0] != "GET"] == [] and t._books == {}


def test_a_book_already_tracked_is_not_saved_once_the_client_is_in_dry_run():
    """The guard in the save path itself, not only the fact that dry run never starts a book."""
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)
    ha.states[SOUNDBAR] = on_speaker(200)
    ha.dry_run = True
    t.run({"action": "pause"})
    assert saves(fake) == []


def test_without_the_speakers_duration_a_position_is_held_to_the_tracks_own_length_not_the_books():
    t, ha, fake = abs_tool()
    start_long_walk(t, fake)  # track 2 runs 3600 s of a 36000 s book
    ha.states[SOUNDBAR] = on_speaker(100, updated=timedelta(hours=9))
    t.run({"action": "pause"})
    assert saves(fake)[-1][2]["currentTime"] == 3600 + 3600


def test_only_an_identified_adults_turn_plays_an_audiobook():
    t, ha, fake = abs_tool()
    fake.search_books = [hit("li_1", "The Long Walk")]
    for kwargs in ({}, {"may_play_audiobooks": False}):
        assert t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, **kwargs).startswith("refused:")
    assert fake.calls == [] and ha.posts == []
    assert t.run({"action": "play", "kind": "music", "query": "jazz"}).startswith("Playing Late Night Jazz")  # music is for everyone


@pytest.mark.parametrize("client", [AbsClient, HaClient])
def test_a_token_is_never_sent_on_to_a_redirect_target(client: Any) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: list[tuple[int, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            seen.append((self.server.server_port, self.headers.get("Authorization")))
            if self.server is first:
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{second.server_port}/api/libraries")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

    first, second = HTTPServer(("127.0.0.1", 0), Handler), HTTPServer(("127.0.0.1", 0), Handler)
    threads = [threading.Thread(target=srv.serve_forever, daemon=True) for srv in (first, second)]
    for th in threads:
        th.start()
    try:
        url = f"http://127.0.0.1:{first.server_port}"
        with pytest.raises((AbsError, HaError), match="302"):
            client(url, "abs-secret")._call("GET", "/x") if client is AbsClient else client("ha-secret", url)._req("GET", "/x")
    finally:
        for srv in (first, second):
            srv.shutdown()
            srv.server_close()
    assert [port for port, _ in seen] == [first.server_port]  # the second host was never contacted


# ------------------------------------------------------------------------------------------- what went wrong, said and logged


def test_a_failure_logs_the_status_and_never_what_was_asked_to_play(caplog: pytest.LogCaptureFixture) -> None:
    class Refuses(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if method == "POST":
                raise HaError("POST x: http 500", http_reason("Home Assistant", 500, '{"message": "Media not found: Miles Davis"}'), status=500)
            return super()._req(method, path, body)
    out = tool(Refuses())[0].run({"action": "play", "kind": "music", "query": "Miles Davis"})
    assert isinstance(out, Failed) and "Miles Davis" in out  # the model still gets the reason
    assert "HaError (http 500)" in caplog.text and "Miles" not in caplog.text
    # Aloud, the reason is given only in a turn that has the query in it already.
    assert out.tell(lambda name: name == "Miles Davis") == "that didn't work: Home Assistant said: Media not found: Miles Davis"
    assert out.tell(lambda name: False) == "that didn't work"


def test_a_question_back_a_look_and_an_action_are_told_apart() -> None:
    t, _ = tool()
    assert isinstance(t.run({"action": "pause"}), Changed)
    assert type(t.run({"action": "dance"})) is type(t.run({"action": "play"})) is Malformed
    assert type(t.run({"action": "pause", "room": "attic"})) is Untried  # well said, but there is no such speaker
    assert type(t.run({"action": "now_playing"})) is str


def test_a_book_that_plays_but_does_not_seek_is_tracked_and_keeps_its_saved_place() -> None:
    t, ha, fake = abs_tool()
    real = ha.media_call

    def no_seek(service: str, *args: Any, **kw: Any) -> Any:
        if service.endswith("media_seek"):
            raise HaError("still loading", "it is still loading", status=500)
        return real(service, *args, **kw)
    ha.media_call = no_seek  # type: ignore[method-assign]
    start_long_walk(t, fake)  # saved at 4000 s, which is 400 s into the second track
    out = t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True)
    assert isinstance(out, Failed) and out.said == "it's playing, but I couldn't skip ahead to your place"
    ha.states[SOUNDBAR] = on_speaker(30)
    assert t.run({"action": "resume"}, may_play_audiobooks=False) == REFUSED_BOOK
    assert isinstance(t.run({"action": "pause"}), Changed) and saves(fake) == []  # 30 s in: the real place stays
    ha.states[SOUNDBAR] = on_speaker(500)
    t.run({"action": "pause"})
    assert len(saves(fake)) == 1 and saves(fake)[0][2]["currentTime"] == 4100


def test_a_pause_while_the_seek_is_on_its_way_keeps_the_saved_place() -> None:
    t, ha, fake = abs_tool()
    real = ha.media_call

    def slow_seek(service: str, *args: Any, **kw: Any) -> Any:
        if service.endswith("media_seek"):
            ha.states[SOUNDBAR] = on_speaker(3)
            t.run({"action": "pause"})
        return real(service, *args, **kw)
    ha.media_call = slow_seek  # type: ignore[method-assign]
    start_long_walk(t, fake)
    assert saves(fake) == []
    ha.states[SOUNDBAR] = on_speaker(200)  # once it has skipped ahead, going back is the listener's own doing
    t.run({"action": "pause"})
    assert [s[2]["currentTime"] for s in saves(fake)] == [3800]


def test_what_home_assistant_says_about_a_request_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    t, ha = tool()

    def refuse(*a: Any, **kw: Any) -> Any:
        body = json.dumps({"message": "Media not found: Music, artist_name: Miles Davis"})
        raise HaError("GET x: http 500", http_reason("Home Assistant", 500, body), status=500)
    ha.media_call = ha.service_domains = refuse  # type: ignore[method-assign]
    t.check_music()
    t.run({"action": "play", "kind": "music", "query": "Miles Davis"}, may_send_out=True)
    assert caplog.text.count("http 500") >= 2 and "Miles" not in caplog.text


def test_a_request_that_nothing_matches_or_that_is_turned_down_says_so() -> None:
    t, ha, fake = abs_tool()

    def play(**kw: Any) -> Any:
        return t.run({"action": "play", **kw}, may_play_audiobooks=True)
    fake.search_books = []
    assert type(play(kind="audiobook", query="Dune")) is Untried
    t.abs.any_one = lambda total: []  # type: ignore[union-attr,method-assign]
    t.abs.in_progress = lambda n: []  # type: ignore[union-attr,method-assign]
    t.abs.recent = lambda n: ([], 0)  # type: ignore[union-attr,method-assign]
    for kw in ({"pick": True}, {}):
        assert type(play(kind="audiobook", **kw)) is Untried and play(kind="audiobook", **kw) == "The audiobook library is empty."
    assert type(t.run({"action": "volume", "change": "up"})) is Untried  # the speaker does not report its volume
    assert type(tool()[0].run({"action": "play", "kind": "audiobook", "query": "x"}, may_play_audiobooks=True)) is Untried  # not turned on
    assert type(t.run({"action": "suggest_audiobooks"})) is Failed  # no adult
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    assert type(t.run({"action": "pause"})) is Failed
    assert ha.posts == []


@pytest.mark.parametrize("backend", ["plex", "spotify"])
def test_a_radio_station_is_turned_down_where_there_is_none(backend: str) -> None:
    t, ha = tool(music_backend=backend)
    t._not_set_up = lambda: ""  # type: ignore[method-assign]
    t.spotify = object()  # type: ignore[assignment]
    out = t.run({"action": "play", "kind": "music", "query": "jazz", "media_type": "radio"}, may_send_out=True)
    assert type(out) is Untried and "radio" in out and ha.posts == []


@pytest.mark.parametrize(("arriving", "plays"), [("No input connected", True), ("Dolby Digital Plus 5.1", False), (None, False)])
def test_a_soundbar_left_on_the_tv_input_with_nothing_arriving_is_free(arriving, plays):
    t, ha = tool()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    if arriving is not None:
        ha.states["sensor." + SOUNDBAR.split(".")[1] + "_audio_input_format"] = {"state": arriving, "attributes": {}}
    said = t.run({"action": "pause"})
    assert ("line input" not in said) is plays and bool(ha.posts) is plays


class _TvHA(FakeHA):
    """FakeHA that tracks state reads and can raise errors (such as 404) for specific entities."""

    def __init__(self) -> None:
        super().__init__()
        self.state_reads: list[str] = []
        self.errors: dict[str, Exception] = {}

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET" and path.startswith("/api/states/"):
            ent = path.rsplit("/", 1)[-1]
            self.state_reads.append(ent)
            if ent in self.errors:
                raise self.errors[ent]
            return self.states[ent] if ent in self.states else {"state": "idle", "attributes": {}}
        return super()._req(method, path, body)


TV_PLAYER = "media_player.test_tv"
TV_SENSOR = "sensor.test_arc_audio_input_format"
GUESSED_SENSOR = "sensor." + SOUNDBAR.split(".")[1] + "_audio_input_format"


@pytest.mark.parametrize("tv_state", ["paused", "idle", "standby", "off"])
def test_tv_player_free_states_allow_music_even_with_constant_pcm_sensor(tv_state: str) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": tv_state, "attributes": {}}
    ha.states[TV_SENSOR] = {"state": "Linear PCM 2.0", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert isinstance(out, Changed) and out == "Playing Miles Davis on the living room speaker."
    assert TV_PLAYER in ha.state_reads and ha.posts


@pytest.mark.parametrize("arriving", ["Dolby Digital Plus 5.1", "Dolby Atmos (TrueHD)", "unavailable", HaError("GET: 500", "boom", status=500)])
@pytest.mark.parametrize("tv_state", ["paused", "off"])
def test_something_else_playing_through_the_tv_keeps_the_speaker(tv_state: str, arriving: Any) -> None:
    """A console on the same TV: the named box is off, but a compressed signal still arrives."""
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": tv_state, "attributes": {}}
    if isinstance(arriving, Exception):
        ha.errors[TV_SENSOR] = arriving
    else:
        ha.states[TV_SENSOR] = {"state": arriving, "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Failed and ha.posts == []


@pytest.mark.parametrize("tv_state", ["playing", "buffering"])
def test_tv_player_active_states_refuse_even_if_input_sensor_says_no_input(tv_state: str) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": tv_state, "attributes": {}}
    ha.states[TV_SENSOR] = {"state": "No input connected", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Failed and "TV or line input" in out and ha.posts == []
    assert TV_SENSOR not in ha.state_reads


def test_tv_player_on_without_input_sensor_is_in_use() -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": "on", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Failed and "TV or line input" in out and ha.posts == []


@pytest.mark.parametrize(("arriving", "plays"), [
    ("No input connected", True),
    ("Dolby Digital Plus 5.1", False),
    ("unavailable", False),
    (HaError("GET: 404", "not found", status=404), False),
    (HaError("GET: 500", "boom", status=500), False),
    (AllowlistError("nope"), False),
])
def test_tv_player_on_with_input_sensor_defers_to_sensor(arriving: Any, plays: bool) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": "on", "attributes": {}}
    if isinstance(arriving, Exception):
        ha.errors[TV_SENSOR] = arriving
    else:
        ha.states[TV_SENSOR] = {"state": arriving, "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert isinstance(out, Changed) is plays and bool(ha.posts) is plays
    if not plays:
        assert type(out) is Failed and "TV or line input" in out


@pytest.mark.parametrize("bad", [
    {"state": "unavailable", "attributes": {}},
    {"state": "unknown", "attributes": {}},
    {"state": "", "attributes": {}},
    {"state": "surprise", "attributes": {}},
    "not-a-dict",
    HaError("GET: 404", "not found", status=404),
    HaError("GET: 500", "boom", status=500),
    AllowlistError("nope"),
])
def test_tv_player_unreadable_or_unavailable_is_in_use(bad: Any) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    if isinstance(bad, Exception):
        ha.errors[TV_PLAYER] = bad
    else:
        ha.states[TV_PLAYER] = bad  # type: ignore[assignment]
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Failed and "TV or line input" in out and ha.posts == []
    assert TV_SENSOR not in ha.state_reads


@pytest.mark.parametrize(("arriving", "plays"), [
    ("No input connected", True),
    ("Dolby Digital Plus 5.1", False),
    (HaError("GET: 404", "not found", status=404), False),
    (HaError("GET: 500", "boom", status=500), False),
])
def test_tv_input_sensor_without_player_replaces_guessed_name(arriving: Any, plays: bool) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    if isinstance(arriving, Exception):
        ha.errors[TV_SENSOR] = arriving
    else:
        ha.states[TV_SENSOR] = {"state": arriving, "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(input_sensor=TV_SENSOR)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert isinstance(out, Changed) is plays and bool(ha.posts) is plays
    assert TV_SENSOR in ha.state_reads and GUESSED_SENSOR not in ha.state_reads
    if not plays:
        assert type(out) is Failed and "TV or line input" in out


def test_missing_guessed_sensor_reports_missing_tv_setting_not_tv_playing() -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.errors[GUESSED_SENSOR] = HaError("GET: 404", "Home Assistant does not know that request", status=404)
    t, _ = tool(ha)
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Untried and "media.tv" in out and "media.tv" in out.said
    assert "line input" not in out and "playing from a TV" not in out
    assert SOUNDBAR not in out and GUESSED_SENSOR not in out and GUESSED_SENSOR not in out.said
    assert ha.posts == []
    # A transient error (non-404) on the guessed sensor still refuses as TV or line input.
    ha.errors[GUESSED_SENSOR] = HaError("GET: 500", "Home Assistant hit an internal error", status=500)
    out2 = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out2) is Failed and "TV or line input" in out2 and ha.posts == []


@pytest.mark.parametrize("attrs", [{"source": "HDMI"}, {"source": "Line In"}, {"source": "Optical"}, {"source": "HDMI", "app_name": "TV"}])
def test_non_tv_line_input_stays_somebody_elses_even_when_tv_is_off(attrs: dict[str, str]) -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": attrs}
    ha.states[TV_PLAYER] = {"state": "off", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER)})
    out = t.run({"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"})
    assert type(out) is Failed and "TV or line input" in out and ha.posts == []
    assert TV_PLAYER not in ha.state_reads


def test_stop_pause_volume_and_now_playing_follow_tv_state_as_today() -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV", "volume_level": 0.3, "media_title": "TV"}}
    ha.states[TV_PLAYER] = {"state": "playing", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER)})
    for args in ({"action": "stop"}, {"action": "pause"}, {"action": "volume", "level": 20}):
        out = t.run(args)
        assert type(out) is Failed and "TV or line input" in out
    assert ha.posts == []
    assert "playing: TV" in t.run({"action": "now_playing"})
    ha.states[TV_PLAYER] = {"state": "paused", "attributes": {}}
    assert isinstance(t.run({"action": "stop"}), Changed)
    assert isinstance(t.run({"action": "pause"}), Changed)
    assert isinstance(t.run({"action": "volume", "level": 20}), Changed)
    assert [p.rsplit("/", 1)[-1] for p, _ in ha.posts] == ["media_stop", "media_pause", "volume_set"]


def test_tv_config_and_parser_validate_entries() -> None:
    assert parse_tv(None) == {}
    assert parse_tv({"Living Room": {"player": TV_PLAYER}}) == {"living room": TvSource(player=TV_PLAYER)}
    assert parse_tv({"living room": {"input_sensor": TV_SENSOR}}) == {"living room": TvSource(input_sensor=TV_SENSOR)}
    assert parse_tv({"living room": {"player": TV_PLAYER, "input_sensor": TV_SENSOR}}) == {
        "living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)}
    assert parse_tv({"living room": {"player": None, "input_sensor": TV_SENSOR}}) == {
        "living room": TvSource(input_sensor=TV_SENSOR)}
    for bad_tv in (
        [],
        {"living room": "media_player.x"},
        {"living room": {}},
        {"living room": {"player": None, "input_sensor": None}},
        {"living room": {"player": TV_PLAYER, "extra": 1}},
        {"living room": {"player": 123}},
        {"living room": {"input_sensor": ""}},
        {"living room": {"player": "light.tv"}},
        {"living room": {"input_sensor": "media_player.tv"}},
        {"living room": {"player": "media_player.TV"}},
        {"Living Room": {"player": TV_PLAYER}, "living room": {"input_sensor": TV_SENSOR}},
    ):
        with pytest.raises(ValueError):
            parse_tv(bad_tv)
    with pytest.raises(ValueError):
        cfg(tv={"attic": TvSource(player=TV_PLAYER)})
    with pytest.raises(ValueError):
        cfg(tv={"living room": {"player": TV_PLAYER}})  # type: ignore[dict-item]


def test_a_stream_that_needs_a_login_is_replaced_by_the_sessions_own_address_for_players():
    client = AbsClient("http://abs.invalid:13378", "t", "lib1")
    client._call = lambda *a, **k: {"id": "0f8fad5b-d9cb-469f-a165-70867728950e", "currentTime": 4000, "audioTracks": [
        {"index": 1, "startOffset": 0, "duration": 3600, "contentUrl": "/api/items/i1/file/1"},
        {"index": 2, "startOffset": 3600, "duration": 3600, "contentUrl": "/api/items/i1/file/2"}]}
    assert client.start("i1").url == "http://abs.invalid:13378/public/session/0f8fad5b-d9cb-469f-a165-70867728950e/track/2"


def test_names_in_other_alphabets_are_compared_and_never_all_equal() -> None:
    from onmysayso_tools.spotify import key, matches_name

    assert not matches_name("Кино", "Ария") and matches_name("кино", "Кино")
    assert key("Sigur Rós") == key("sigur ros") and key("Hall & Oates") == key("hall and oates")
    assert not matches_name("???", "!!!")


def test_a_long_book_title_plays_on_music_assistant_and_is_not_sent_to_the_search() -> None:
    t, ha, fake = abs_tool()
    title = "The Man Who Mistook His Wife for a Hat"
    fake.search_books = [hit("li_1", title)]
    fake.session = {"currentTime": 0, "duration": 10, "audioTracks": [{"startOffset": 0, "duration": 10, "contentUrl": "/t/1"}]}
    out = t.run({"action": "play", "kind": "music", "query": title}, may_play_audiobooks=True)
    assert out.startswith("Playing " + title[:10])
    assert not any("music_assistant/search" in path for path, *_ in ha.posts + ha.reads)


@pytest.mark.parametrize(("query", "other"), [("Кино", "Кино и немцы"), ("バス", "パス"), ("काला", "कोली")])
def test_titles_and_names_in_other_scripts_are_not_merged(query: str, other: str) -> None:
    from onmysayso_tools.media import _plain
    from onmysayso_tools.spotify import matches_name

    assert _plain(query) != _plain(other) and not matches_name(query, other) and matches_name(query, query)


def test_each_room_is_judged_by_its_own_tv() -> None:
    ha = _TvHA()
    for speaker in (SOUNDBAR, KITCHEN):
        ha.states[speaker] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER], ha.states["media_player.test_tv_2"] = {"state": "off", "attributes": {}}, {"state": "playing", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER), "kitchen": TvSource(player="media_player.test_tv_2")})
    ask = {"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"}
    assert type(t.run(ask | {"room": "kitchen"})) is Failed and ha.posts == []
    assert isinstance(t.run(ask | {"room": "living room"}), Changed)


@pytest.mark.parametrize("source", [TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR), TvSource(input_sensor=TV_SENSOR)])
def test_plain_pcm_is_somebody_watching_unless_the_named_player_is_known_to_be_free(source: TvSource) -> None:
    """Without a player that says otherwise ("on" says nothing more), any signal means that the TV is in use."""
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[TV_PLAYER] = {"state": "on", "attributes": {}}
    ask = {"action": "play", "kind": "music", "query": "Miles Davis", "media_type": "artist"}
    for signal in ("Linear PCM 2.0", "Dolby Multichannel PCM 5.1"):
        ha.states[TV_SENSOR] = {"state": signal, "attributes": {}}
        t, _ = tool(ha, tv={"living room": source})
        assert type(t.run(ask)) is Failed and ha.posts == [], signal
    ha.states[TV_PLAYER] = {"state": "paused", "attributes": {}}
    t, _ = tool(ha, tv={"living room": TvSource(player=TV_PLAYER, input_sensor=TV_SENSOR)})
    assert isinstance(t.run(ask), Changed)  # both spellings of PCM: the last one here, "Linear PCM" above


def test_plain_pcm_on_the_guessed_sensor_is_somebody_watching() -> None:
    ha = _TvHA()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"source": "TV"}}
    ha.states[GUESSED_SENSOR] = {"state": "Dolby Multichannel PCM 5.1", "attributes": {}}
    t, _ = tool(ha)
    assert type(t.run({"action": "play", "kind": "music", "query": "Miles Davis"})) is Failed and ha.posts == []


# ------------------------------------------------------------------------------------------- which song is meant

FILM, CAST = "KPop Demon Hunters (Soundtrack from the Netflix Film)", ("HUNTR/X, EJAE, AUDREY NUNA, REI AMI & KPop Demon Hunters Cast",)


def ma_hit(name: str, artists: tuple[str, ...] = (), album: str = "", version: str = "", uri: str = "") -> dict[str, Any]:
    return {"name": name, "version": version, "artists": [{"name": a} for a in artists], "album": {"name": album},
            "uri": uri or "x://" + "-".join([name, *artists, album, version]).replace(" ", "_")}


# An answer of Music Assistant in its order: the song that is meant is not alone.
SOUNDS_LIKE: dict[str, list[dict[str, Any]]] = {
    "tracks": [ma_hit("What It Sounds Like", CAST, FILM, uri="x://meant"),
               ma_hit("What It Sounds Like", ("HUNTR/X", "EJAE", "AUDREY NUNA", "REI AMI", "KPop Demon Hunters Cast"), FILM),
               ma_hit("What It Sounds Like", ("Kenshi",), "Hunters of Rock - EP", "Rock Version"),
               ma_hit("Takedown", ("HUNTR/X", "EJAE", "AUDREY NUNA", "REI AMI", "KPop Demon Hunters Cast"), FILM),
               ma_hit("What It Sounds Like (Acapella)", CAST, FILM)],
    "albums": [ma_hit("This Is What It Sounds Like", ("Joshua Piper",), version="Single", uri="x://stranger"),
               ma_hit("This Is What It Sounds Like", ("Baby Chuch",), version="Single"),
               ma_hit("This Is What It Sounds Like (Inspired By Kpop Demon Hunters)", ("SouniQ.Music",), version="Single"),
               ma_hit("What It Sounds Like (from the Netflix film KPop Demon Hunters)", ("KPop Demon Hunters Cast", "HUNTR/X")),
               ma_hit(FILM, ("KPop Demon Hunters Cast", "HUNTR/X", "Saja Boys"))],
    "playlists": [ma_hit("This is what it sounds like"), ma_hit("This Is Lorde")]}


class AnswersHA(FakeHA):
    """Music Assistant's own answer, whatever is asked: its search is fuzzy, the fake catalogue's is not."""

    def _ma_search(self, body: dict[str, Any]) -> dict[str, Any]:
        self.asked = body
        return {"changed_states": [], "service_response": self.ma_catalog}


def played(ha: FakeHA) -> list[str]:
    return [d["media_id"] for p, d in ha.posts if p.endswith("play_media")]


def test_the_film_song_is_played_and_not_a_stranger_whose_title_has_the_same_words() -> None:
    t, ha = tool(AnswersHA(ma_catalog=SOUNDS_LIKE))
    t.run({"action": "play", "query": "This Is What It Sounds Like"})
    assert played(ha) == ["x://meant"]


@pytest.mark.parametrize("film", ["KPop Demon Hunters", "K-pop Demon Hunters", "the KPop Demon Hunters movie"])
def test_naming_the_film_plays_the_song_from_it(film: str) -> None:
    others = {**SOUNDS_LIKE, "tracks": [ma_hit("This Is What It Sounds Like", ("Mr. Shadow",), "Can't Be Stopped"), *SOUNDS_LIKE["tracks"]]}
    t, ha = tool(AnswersHA(ma_catalog=others))
    t.run({"action": "play", "query": "This Is What It Sounds Like", "from": film})
    assert played(ha) == ["x://meant"] and film in ha.asked["name"]  # type: ignore[attr-defined]


def test_a_song_that_is_not_from_that_film_is_not_played_instead() -> None:
    t, ha = tool(AnswersHA(ma_catalog=SOUNDS_LIKE))
    out = t.run({"action": "play", "query": "This Is What It Sounds Like", "from": "Frozen"})
    assert isinstance(out, Untried) and "Frozen" in out.named and played(ha) == []


def test_the_song_that_is_playing_already_is_not_started_again_for_the_same_words() -> None:
    t, ha = tool(AnswersHA(ma_catalog={"tracks": [ma_hit("Hello", ("Somebody",))]}))
    ask = {"action": "play", "query": "Hello"}
    assert isinstance(t.run(ask), Changed)
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"media_title": "Hello"}}
    out = t.run(ask, said="play hello")
    assert isinstance(out, Failed) and "Who is yours by" in out.said and len(played(ha)) == 1
    assert isinstance(t.run(ask, said="play hello again"), Changed)  # said so: it is meant
    for answer in ({**ask, "from": "Somebody"}, {**ask, "query": "Hello by Somebody"}):  # the question answered: not asked again
        assert isinstance(t.run(answer, said="it is by somebody"), Changed)
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"media_title": "Morning News"}}
    assert isinstance(t.run(ask, said="play hello"), Changed)  # something else is playing by now
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"media_title": "Hello"}}
    ha.ma_catalog = {"tracks": [ma_hit("Hello", ("Another",))]}
    assert isinstance(t.run(ask, said="play hello"), Changed)  # the search means another one now
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    assert isinstance(t.run(ask, said="play hello"), Changed)  # over or stopped: a new wish


@pytest.mark.parametrize(("query", "results", "meant"), [
    ("Joshua Piper", {"artists": [ma_hit("Joshua Piper", uri="x://him")], **SOUNDS_LIKE}, "x://him"),
    ("Radiohead", {"artists": [ma_hit("Radiohead", uri="x://band")], "albums": [ma_hit("Radiohead", ("Somebody",))],
                   "tracks": [ma_hit("Creep", ("Radiohead",)), ma_hit("Karma Police", ("Radiohead",))]}, "x://band"),
    ("Let It Be", {"artists": [ma_hit("Let It Be"), ma_hit("Let It Be", uri="x://2"), ma_hit("Let It Be", uri="x://3")], "albums": [ma_hit("Let It Be", ("Somebody",))],
                   "tracks": [ma_hit("Let It Be", ("The Beatles",), uri="x://b"), ma_hit("Let It Be", ("Labrinth",))]}, "x://b"),
    ("This Is What It Sounds Like by Joshua Piper", SOUNDS_LIKE, "x://stranger"),
    ("The Sound of Music", {"tracks": [ma_hit("Sound", ("Somebody",))], "albums": [ma_hit("The Sound of Music", ("Cast",), uri="x://m")]}, "x://m"),
    ("The Sound of Music", {"tracks": [ma_hit(n, ("Band",)) for n in ("Sound", "One", "Two", "Three")],
                            "albums": [ma_hit("The Sound of Music", ("Cast",), uri="x://m")]}, "x://m"),
    ("This Sounds Like Rain", {"tracks": [ma_hit("Sounds Like Rain", ("Band",)), ma_hit("One", ("Band",)),
                                        ma_hit("This Sounds Like Rain", ("Somebody",), uri="x://m")]}, "x://m"),
    ("This Is Radiohead", {"tracks": [ma_hit("Radiohead", ("Somebody",))], "playlists": [ma_hit("This Is Radiohead", uri="x://m")]}, "x://m"),
    ("This Is Earth Wind and Fire", {"albums": [ma_hit("Earth, Wind & Fire", ("Earth, Wind & Fire",))], "playlists": [
        ma_hit("This Is Earth, Wind & Fire", uri="x://m")], "tracks": [ma_hit(n, ("Earth, Wind & Fire",)) for n in ("One", "Two", "Three")]}, "x://m"),
    ("KPop Demon Hunters soundtrack", {"tracks": [ma_hit("Soundtrack", ("Somebody",))], "albums": [ma_hit("Soundtracks", ("Else",)),
        ma_hit("KPop Demon Hunters (Soundtrack from the Netflix Film)", ("KPop Demon Hunters Cast",), uri="x://m")]}, "x://m"),
    ("Fleetwood Mac music", {"artists": [ma_hit("Fleetwood Mac", uri="x://m")], "albums": [ma_hit("Fleetwood Mac", ("Fleetwood Mac",))],
                             "tracks": [ma_hit(n, ("Fleetwood Mac",)) for n in ("Dreams", "The Chain", "Everywhere")]}, "x://m"),
    ("Johnny Cash music", {"artists": [ma_hit("Johnny Cash", uri="x://m")], "tracks": [
        ma_hit("Johnny Cash", ("Somebody",)), ma_hit("Hurt", ("Johnny Cash",))]}, "x://m"),
    ("Stand by Me", {"artists": [ma_hit("Stand by Me")], "tracks": [ma_hit("Stand by Me", ("Ben E. King",), uri="x://m")]}, "x://m"),
    ("Rumours", {"albums": [ma_hit("Rumours", ("Fleetwood Mac",), uri="x://m")],
                 "tracks": [ma_hit("Rumours", ("Somebody",)), ma_hit("Dreams", ("Fleetwood Mac",)), ma_hit("The Chain", ("Fleetwood Mac",))]}, "x://m"),
    ("let it be beatles", {"tracks": [ma_hit("Let It Be", ("Labrinth",)), ma_hit("Let It Be", ("The Beatles",), uri="x://b")]}, "x://b"),
    ("What It Sounds Like acapella", SOUNDS_LIKE, "x://What_It_Sounds_Like_(Acapella)-" + CAST[0].replace(" ", "_") + "-" + FILM.replace(" ", "_") + "-"),
])
def test_names_that_say_whom_they_mean_still_win(query: str, results: dict[str, Any], meant: str) -> None:
    t, ha = tool(AnswersHA(ma_catalog=results))
    t.run({"action": "play", "query": query})
    assert played(ha) == [meant]


def test_only_music_assistant_is_told_what_a_song_is_from() -> None:
    def fields(backend: str) -> set[str]:
        return set(MediaTool(FakeHA(), cfg(music_backend=backend)).schema()["function"]["parameters"]["properties"])

    assert "from" in fields("music_assistant") and "from" not in fields("plex")


def test_another_version_is_played_only_when_asked_for() -> None:
    sung = SOUNDS_LIKE["tracks"]
    t, ha = tool(AnswersHA(ma_catalog={**SOUNDS_LIKE, "tracks": [sung[4], *sung[:4]]}))  # the a cappella version comes first
    t.run({"action": "play", "query": "This Is What It Sounds Like"})
    assert played(ha) == ["x://meant"]


@pytest.mark.parametrize(("query", "origin", "results"), [
    ("Halo", "Beyonce", {"tracks": [ma_hit("Halo", ("Somebody",)), ma_hit("Halo", ("Beyonc\u00e9",), uri="x://m")]}),
    ("Bridge", "Hall and Oates", {"tracks": [ma_hit("Bridge", ("Somebody",)), ma_hit("Bridge", ("Hall & Oates",), uri="x://m")]}),
    ("My Heart Will Go On", "Titanic", {"tracks": [ma_hit("My Heart Will Go On - Love Theme from Titanic", ("C\u00e9line Dion",), uri="x://m")]}),
    ("the soundtrack", "Frozen", {"artists": [ma_hit("Frozen")], "tracks": [ma_hit("Frozen", ("Madonna",))], "albums": [ma_hit("Frozen (Original Soundtrack)", ("Cast",), uri="x://m")]}),
    ("Radiohead", "Radiohead", {"artists": [ma_hit("Radiohead", uri="x://m")], "tracks": [ma_hit("Creep", ("Radiohead",))]}),
    ("some songs", "Adele", {"artists": [ma_hit("Adele", uri="x://m")], "tracks": [ma_hit("Hello", ("Adele",)), ma_hit("Some Songs", ("Else",))]}),
    ("Something", "The Beatles", {"artists": [ma_hit("The Beatles")], "tracks": [ma_hit("One", ("The Beatles",)), ma_hit("Something", ("The Beatles",), uri="x://m")]}),
    ("The Best", "Tina Turner", {"artists": [ma_hit("Tina Turner")], "tracks": [ma_hit("One", ("Tina Turner",)), ma_hit("The Best", ("Tina Turner",), uri="x://m")]}),
    ("More", "Usher", {"artists": [ma_hit("Usher")], "tracks": [ma_hit("One", ("Usher",)), ma_hit("More", ("Usher",), uri="x://m")]}),
    ("the new album", "Taylor Swift", {"artists": [ma_hit("Taylor Swift")], "tracks": [ma_hit("Fearless", ("Taylor Swift",))],
                                       "albums": [ma_hit("Midnights", ("Taylor Swift",), uri="x://m")]}),
    *((q, "Adele", {"artists": [ma_hit("Adele", uri="x://m")], "tracks": [ma_hit("Hello", ("Adele",))]}) for q in (
        "something else", "everything", "something slow", "all the songs", "love songs",
         "Christmas songs", "my favorite songs", "a couple of songs", "the first album", "popular songs", "a few songs",
        "greatest hits", "a playlist", "a bit of music", "something new")),
    ("Let It Go", "Frozen", {"tracks": [ma_hit("Snow", ("Frozen",)), ma_hit("Let It Go", ("Idina Menzel",), "Frozen", uri="x://m")]}),
    ("My Shot", "Hamilton", {"tracks": [ma_hit("Alexander Hamilton", ("Hamilton Cast",)), ma_hit("My Shot", ("Lin-Manuel Miranda",), "Hamilton", uri="x://m")]}),
    ("So What", "Pink", {"tracks": [ma_hit("So What", ("Pink Floyd",)), ma_hit("So What", ("P!nk",), uri="x://m")]}),
    ("the new album", "Pink", {"artists": [ma_hit("P!nk")], "tracks": [ma_hit(n, ("Pink Floyd",)) for n in ("Time", "Money", "Dogs")],
                               "albums": [ma_hit("The Wall", ("Pink Floyd",)), ma_hit("Trustfall", ("P!nk",), uri="x://m")]}),
    ("some songs", "Pink", {"artists": [ma_hit("Pink Floyd"), ma_hit("P!nk", uri="x://m")]}),
    ("some songs", "Elvis", {"artists": [ma_hit("Elvis"), ma_hit("Elvis Presley", uri="x://m")], "tracks": [ma_hit("Hound Dog", ("Elvis Presley",))]}),
    ("something", "Adele", {"tracks": [ma_hit("Something", ("The Beatles",)), ma_hit("Hello", ("Adele",), uri="x://m")]}),
    ("the songs", "Frozen", {"artists": [ma_hit("Frozen")], "tracks": [ma_hit("Let It Go", ("Cast",), "Frozen")], "albums": [ma_hit("Frozen (Original Soundtrack)", ("Cast",), uri="x://m")]}),
    ("So What", "Pink", {"tracks": [ma_hit("So What", ("Miles Davis",)), ma_hit("So What", ("P!nk",), uri="x://m")]}),
    ("Blinding Lights", "The Weekend", {"tracks": [ma_hit("Blinding Lights", ("Somebody",)), ma_hit("Blinding Lights", ("The Weeknd",), uri="x://m")]}),
    ("Symphony No. 5", "Beethoven", {"tracks": [ma_hit("Symphony No. 5 in C Minor, Op. 67: I. Allegro", ("Ludwig van Beethoven",), uri="x://m")]}),
    ("Bohemian Rapsody", "Queen", {"tracks": [ma_hit("Bohemian Rhapsody", ("Queen",), uri="x://m")]}),
])
def test_what_a_song_is_from_is_recognized_as_people_say_it(query: str, origin: str, results: dict[str, Any]) -> None:
    t, ha = tool(AnswersHA(ma_catalog=results))
    t.run({"action": "play", "query": query, "from": origin})
    assert played(ha) == ["x://m"]


@pytest.mark.parametrize("args", [
    {"query": "songs for my wife after her stay at the hospital on Monday"},
    {"query": "something calm for a bad day at home", "from": "the things my sister told me this morning at breakfast"},
    {"query": "Hello", "from": "my sister told me this morning at breakfast yes"},
    {"query": "one two three four five six seven", "from": "eight nine ten eleven twelve thirteen"},
])
def test_a_sentence_is_not_sent_to_the_search_in_two_halves_either(args: dict[str, str]) -> None:
    t, ha = tool(AnswersHA(ma_catalog=SOUNDS_LIKE))
    assert type(t.run({"action": "play", **args})) is Malformed and ha.reads == [] and ha.posts == []


@pytest.mark.parametrize(("ask", "heard"), [({"level": 40}, True), ({"level": 100}, False), ({"change": "up"}, False)])
def test_less_than_was_asked_for_is_no_result_that_speaks_for_itself(ask: dict[str, Any], heard: bool) -> None:
    t, ha = tool()
    ha.states[SOUNDBAR] = {"state": "playing", "attributes": {"volume_level": 0.7}}  # the most that is set
    out = t.run({"action": "volume", **ask})
    assert isinstance(out, Changed) and isinstance(out, Heard) is heard and ("most I will set" in out) is not heard


@pytest.mark.parametrize(("said", "heard"), [("play the long walk", True), ("play the long walk from the start", False)])
def test_going_on_from_the_saved_place_is_told_to_somebody_who_wants_the_start(said: str, heard: bool) -> None:
    t, _, fake = abs_tool()
    start_long_walk(t, fake)
    out = t.run({"action": "play", "kind": "audiobook", "query": "long walk"}, may_play_audiobooks=True, said=said)
    assert "resuming at 66 minutes" in out and isinstance(out, Heard) is heard


@pytest.mark.parametrize("query", ["The Last Living Pickpocket in New York City", "that thing from yesterday", "last night in New York"])
def test_a_search_result_that_is_nothing_like_it_is_not_played(query: str) -> None:
    """Asked for something it does not have, it must not play a band with a similar word in its name."""
    found = {"artists": [ma_hit("The La's"), ma_hit("New York Night")], "albums": [ma_hit("New York", ("Lou Reed",))], "tracks": [ma_hit("Last Train", ("Somebody",))],
             "playlists": [ma_hit("City Sounds")]}
    t, ha = tool(AnswersHA(ma_catalog=found))
    out = t.run({"action": "play", "query": query})
    assert isinstance(out, Untried) and "nothing like" in out and played(ha) == []
    assert "Last Train by Somebody: if that may be meant, ask" in out  # a line of a song finds the song: the person decides


@pytest.mark.parametrize(("query", "results"), [
    ("some Adele", {"artists": [ma_hit("Adele", uri="x://m")]}),
    ("Beethoven", {"artists": [ma_hit("Ludwig van Beethoven", uri="x://m")], "albums": [ma_hit("Complete Symphonies", ("Ludwig van Beethoven",))]}),
    ("some Pink songs", {"artists": [ma_hit("P!nk", uri="x://m")], "albums": [ma_hit("Songs", ("Somebody",))]}),
    ("some Colplay", {"artists": [ma_hit("Coldplay", uri="x://m")]}),
    ("music for cooking", {"artists": [ma_hit("For Me")], "playlists": [ma_hit("Cooking Music", uri="x://m")]}),
    *((q, {"artists": [ma_hit("P!nk")], "tracks": [ma_hit(n, ("Pink Floyd",)) for n in ("Time", "Money")],
           "albums": [ma_hit("The Wall", ("Pink Floyd",)), ma_hit("Trustfall", ("P!nk",), uri="x://m")]}) for q in ("Pink's new album", "Pink\u2019s new album")),
    ("Pachelbel's Canon", {"tracks": [ma_hit("Canon in D Major", ("Johann Pachelbel",), uri="x://m")]}),
    ("songs for the road trip", {"playlists": [ma_hit("Road Trip Songs", uri="x://m")]}),
    ("some songs by Adele", {"artists": [ma_hit("Adele", uri="x://m")], "tracks": [ma_hit("Hello", ("Adele",))]}),
    ("the songs from Frozen", {"artists": [ma_hit("Frozen")], "albums": [ma_hit("Frozen (Original Soundtrack)", ("Cast",), uri="x://m")]}),
    ("some music from the 80s", {"artists": [ma_hit("Eighty")], "playlists": [ma_hit("80s Hits", uri="x://m")]}),
    ("Beyonse", {"artists": [ma_hit("Beyonc\u00e9", uri="x://m")]}),
    ("relaxing piano for dinner", {"artists": [ma_hit("Dinner")], "playlists": [ma_hit("Relaxing Dinner Piano", uri="x://m")]}),
    ("Beethoven symphony number five", {"tracks": [ma_hit("Symphony No. 5: I. Allegro", ("Ludwig van Beethoven",), uri="x://m")]}),
    ("Bohemian Rapsody", {"artists": [ma_hit("Rap")], "tracks": [ma_hit("Bohemian Rhapsody", ("Queen",), uri="x://m")]}),
])
def test_what_is_nearly_it_still_plays(query: str, results: dict[str, Any]) -> None:
    t, ha = tool(AnswersHA(ma_catalog=results))
    t.run({"action": "play", "query": query})
    assert played(ha) == ["x://m"]


# ------------------------------------------------------------------------------------------- known_for hint

def ma_track(name: str, artists: tuple[str, ...], album: str = "", version: str = "", uri: str = "",
             *, explicit: bool = False, favorite: bool = False) -> dict[str, Any]:
    """Made-up Music Assistant track hit in the shape of a real search result."""
    return {
        "album": {"name": album, "uri": f"library://album/{album or name}"},
        "artists": [{"name": a, "uri": f"library://artist/{a}"} for a in artists],
        "explicit": explicit,
        "favorite": favorite,
        "image": None,
        "media_type": "track",
        "name": name,
        "uri": uri or "x://" + "-".join([name, *artists, version]).replace(" ", "_"),
        "version": version,
    }


class MultiSearchHA(FakeHA):
    """Records every Music Assistant search and serves a separate response when ``artist`` is given."""

    def __init__(self, first: dict[str, list[dict[str, Any]]],
                 by_artist: dict[str, list[dict[str, Any]]] | HaError | None = None) -> None:
        super().__init__(ma_catalog=first)
        self.by_artist = by_artist
        self.searches: list[dict[str, Any]] = []

    def _ma_search(self, body: dict[str, Any]) -> dict[str, Any]:
        self.searches.append(body)
        if body.get("artist"):
            if isinstance(self.by_artist, HaError):
                raise self.by_artist
            return {"changed_states": [], "service_response": self.by_artist or {}}
        return {"changed_states": [], "service_response": self.ma_catalog}


def _rich_girl_catalog() -> dict[str, list[dict[str, Any]]]:
    return {"tracks": [
        ma_track("Rich Girl", ("Disturbed",), "Immortalized", uri="x://disturbed"),
        ma_track("Down with the Sickness", ("Disturbed",), "The Sickness"),
        ma_track("Stricken", ("Disturbed",), "Ten Thousand Fists"),
        ma_track("The Light", ("Disturbed",), "Immortalized"),
        ma_track("Rich Girl", ("Hall & Oates",), "Sounds of Silence", uri="x://sg"),
    ]}


def test_known_for_prefers_hinted_recording_and_never_says_known_for(caplog: pytest.LogCaptureFixture) -> None:
    ha = MultiSearchHA(_rich_girl_catalog())
    t, _ = tool(ha)
    with caplog.at_level("DEBUG"):
        out = t.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": "Hall & Oates"})
    assert played(ha) == ["x://sg"]
    assert len(ha.searches) == 1
    assert "Hall & Oates" in out
    assert "known for" not in out.lower() and "known_for" not in out.lower()
    assert "known for" not in caplog.text.lower() and "known_for" not in caplog.text.lower()
    if isinstance(out, Heard):
        assert "oates" not in out.accounts_for


@pytest.mark.parametrize("hint", ["Jeff Buckley", "Leonard Cohen", "Rufus Wainwright"])
def test_known_for_hallelujah_picks_well_known_version_over_obscure_library_tracks(hint: str) -> None:
    catalog = {"tracks": [
        ma_track("Hallelujah", ("Echo Collective",), "Home Demo", uri="x://obscure-1"),
        ma_track("Hallelujah", ("Nightfall Trio",), "Basement Tape", uri="x://obscure-2"),
        ma_track("Hallelujah", ("Jeff Buckley",), "Grace", uri="x://Jeff_Buckley"),
        ma_track("Hallelujah", ("Leonard Cohen",), "Various Positions", uri="x://Leonard_Cohen"),
        ma_track("Hallelujah", ("Rufus Wainwright",), "Shrek", uri="x://Rufus_Wainwright"),
    ]}
    ha = MultiSearchHA(catalog)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Hallelujah", "known_for": hint})
    assert played(ha) == ["x://" + hint.replace(" ", "_")]
    assert len(ha.searches) == 1


def test_known_for_hurt_beats_other_artist_and_same_named_band() -> None:
    catalog = {
        "artists": [ma_hit("Hurt", uri="x://hurt-band")],
        "albums": [ma_hit("Vol. 1", ("Hurt",))],
        "tracks": [
            ma_track("Hurt", ("Nine Inch Nails",), "The Downward Spiral", uri="x://nin"),
            ma_track("Hurt", ("Johnny Cash",), "American IV", uri="x://cash"),
        ],
    }
    ha = MultiSearchHA(catalog)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Hurt", "known_for": "Johnny Cash"})
    assert played(ha) == ["x://cash"]


def test_known_for_wrong_hint_keeps_todays_choice_without_failing() -> None:
    base_ha = MultiSearchHA(_rich_girl_catalog())
    base_t, _ = tool(base_ha)
    base_out = base_t.run({"action": "play", "kind": "music", "query": "Rich Girl"})
    # Even if the second search returns an unrelated track or fails, the fallback is exactly today's choice.
    for second in ({"tracks": [ma_track("Silent Night", ("Nonexistent Orchestra",), uri="x://unrelated")]},
                   HaError("http 500", "down")):
        ha = MultiSearchHA(_rich_girl_catalog(), by_artist=second)
        t, _ = tool(ha)
        out = t.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": "Nonexistent Orchestra"})
        assert played(ha) == played(base_ha) == ["x://disturbed"]
        assert out == base_out and isinstance(out, Changed)
        assert len(ha.searches) == 2 and ha.searches[1]["artist"] == "Nonexistent Orchestra"


@pytest.mark.parametrize("hint", ["Hall and Oates", "Hall & Oats", "hall AND oates"])
def test_known_for_matches_alternate_artist_spelling(hint: str) -> None:
    ha = MultiSearchHA(_rich_girl_catalog())
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": hint})
    assert played(ha) == ["x://sg"]
    assert len(ha.searches) == 1


def test_known_for_is_ignored_when_user_names_artist_or_origin() -> None:
    catalog = _rich_girl_catalog()
    for args in (
        {"action": "play", "kind": "music", "query": "Rich Girl", "from": "Disturbed", "known_for": "Hall & Oates"},
        {"action": "play", "kind": "music", "query": "Rich Girl by Disturbed", "known_for": "Hall & Oates"},
    ):
        ha = MultiSearchHA(catalog)
        t, _ = tool(ha)
        t.run(args)
        assert played(ha) == ["x://disturbed"]
        assert len(ha.searches) == 1


@pytest.mark.parametrize(("ask_word", "version"), [("live", "Live"), ("acoustic", "Acoustic"),
                                                   ("instrumental", "Instrumental"), ("cover", "Cover")])
def test_known_for_still_plays_requested_other_version(ask_word: str, version: str) -> None:
    catalog = {"tracks": [
        ma_track("Rich Girl", ("Disturbed",), "Live Album", version=version, uri="x://other"),
        ma_track("Rich Girl", ("Hall & Oates",), "Sounds of Silence", uri="x://sg"),
    ]}
    ha = MultiSearchHA(catalog)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": f"Rich Girl {ask_word}", "known_for": "Hall & Oates"})
    assert played(ha) == ["x://other"]
    assert len(ha.searches) == 1


def test_known_for_skips_live_and_acoustic_versions_when_ordinary_exists() -> None:
    catalog = {"tracks": [
        ma_track("Rich Girl", ("Hall & Oates",), "Live 1969", version="Live", uri="x://sg-live"),
        ma_track("Rich Girl", ("Hall & Oates",), "Unplugged", version="Acoustic", uri="x://sg-acoustic"),
        ma_track("Rich Girl", ("Disturbed",), "Immortalized", uri="x://disturbed"),
        ma_track("Rich Girl", ("Hall & Oates",), "Sounds of Silence", uri="x://sg-studio"),
    ]}
    ha = MultiSearchHA(catalog)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": "Hall & Oates"})
    assert played(ha) == ["x://sg-studio"]


def test_known_for_second_search_only_when_first_ten_hold_title_only_by_others() -> None:
    ten_others = {"tracks": [ma_track("Rich Girl", (f"Cover Band {i}",), uri=f"x://c{i}") for i in range(10)]}
    second = {"tracks": [
        ma_track("Rich Girl", ("Hall & Oates",), "Live", version="Live", uri="x://sg-live"),
        ma_track("Rich Girl", ("Hall & Oates",), "Sounds of Silence", uri="x://sg"),
    ]}
    ha = MultiSearchHA(ten_others, by_artist=second)
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": "Hall & Oates"})
    assert played(ha) == ["x://sg"]
    assert len(ha.searches) == 2 and ha.searches[1]["artist"] == "Hall & Oates"

    # No exact title hit at all in the first search: no second search.
    unrelated = {"tracks": [ma_track("Totally Different Song", ("Other Band",), uri="x://other")]}
    ha2 = MultiSearchHA(unrelated, by_artist=second)
    t2, _ = tool(ha2)
    t2.run({"action": "play", "kind": "music", "query": "Rich Girl", "known_for": "Hall & Oates"})
    assert len(ha2.searches) == 1 and played(ha2) == []


@pytest.mark.parametrize("mtype", ["album", "playlist", "radio", "artist"])
def test_known_for_is_never_used_for_non_tracks(mtype: str) -> None:
    catalog = {
        "tracks": [ma_track("Rich Girl", ("Disturbed",), uri="x://disturbed")],
        "albums": [ma_hit("Rich Girl", ("Disturbed",), uri="x://album-d"),
                   ma_hit("Rich Girl", ("Hall & Oates",), uri="x://album-sg")],
        "playlists": [ma_hit("Rich Girl", ("Disturbed",), uri="x://pl-d"),
                      ma_hit("Rich Girl", ("Hall & Oates",), uri="x://pl-sg")],
        "radio": [ma_hit("Rich Girl", ("Disturbed",), uri="x://rad-d")],
        "artists": [ma_hit("Rich Girl", uri="x://art-d")],
    }
    ha = MultiSearchHA(catalog, by_artist={"tracks": [ma_track("Rich Girl", ("Hall & Oates",), uri="x://sg")]})
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": "Rich Girl", "media_type": mtype,
           "known_for": "Hall & Oates"})
    assert len(ha.searches) == 1
    assert played(ha) != ["x://sg"] and played(ha) != ["x://album-sg"] and played(ha) != ["x://pl-sg"]


def test_known_for_ignores_invalid_hint_and_is_only_in_music_assistant_schema() -> None:
    ha = MultiSearchHA(_rich_girl_catalog())
    t, _ = tool(ha)
    out = t.run({"action": "play", "kind": "music", "query": "Rich Girl",
                 "known_for": "https://example.com/not-an-artist"})
    assert isinstance(out, Changed) and played(ha) == ["x://disturbed"] and len(ha.searches) == 1
    ma_schema = MediaTool(FakeHA(), cfg(music_backend="music_assistant")).schema()["function"]
    plex_schema = MediaTool(FakeHA(), cfg(music_backend="plex")).schema()["function"]
    assert "known_for" in ma_schema["parameters"]["properties"] and "known_for" in ma_schema["description"]
    assert "known_for" not in plex_schema["parameters"]["properties"] and "known_for" not in plex_schema["description"]


def test_known_for_is_never_used_for_audiobooks() -> None:
    t, ha, _ = abs_tool()
    t.run({"action": "play", "kind": "audiobook", "query": "long walk", "known_for": "Hall & Oates"},
          may_play_audiobooks=True)
    assert ha.reads == []


@pytest.mark.parametrize(("query", "hint"), [("Kiss", "Prince"), ("Bad Company", "Bad Company")])
def test_known_for_never_turns_a_well_known_band_into_one_song(query: str, hint: str) -> None:
    band = [ma_track(f"Song {n}", (query,), uri=f"x://band-{n}") for n in range(3)]
    ha = MultiSearchHA({"artists": [ma_hit(query, uri="x://the-band")], "albums": [],
                        "tracks": [ma_track(query, (hint,), uri="x://one-song"), *band]})
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": query, "known_for": hint})
    assert played(ha) == ["x://the-band"]


@pytest.mark.parametrize(("query", "hint", "songs"), [("Kiss", "Prince", 3), ("Bad Company", "Bad Company", 1)])
def test_known_for_from_a_second_search_does_not_beat_the_band_either(query: str, hint: str, songs: int) -> None:
    band = [ma_track(f"Song {n}", (query,), uri=f"x://band-{n}") for n in range(songs)]
    first = {"artists": [ma_hit(query, uri="x://the-band")], "albums": [],
             "tracks": [ma_track(query, ("Somebody Else",), uri="x://somebody"), *band]}
    ha = MultiSearchHA(first, by_artist={"tracks": [ma_track(query, (hint,), uri="x://one-song")]})
    t, _ = tool(ha)
    t.run({"action": "play", "kind": "music", "query": query, "known_for": hint})
    assert played(ha) == ["x://the-band"]
    assert len(ha.searches) == (1 if hint == query else 2)


def test_plain_stop_pause_pattern_is_shared_with_voice_library() -> None:
    assert _PLAIN is PLAIN_STOP_PAUSE


# -- Review alike4 fixes & surviving rule tests ----------------------------------------------------------------------


def test_p2_4_ordinary_ma_play_retains_unconfirmed_modes_on_failure(tmp_path) -> None:
    """P2-4: ordinary album/playlist plays never pop unconfirmed playback modes after restore or state-read failure,
    and a 200 OK restore whose state read still disagrees keeps the entry."""
    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "albums": [_ma_item("album", "Kind of Blue", "library://album/9")],
        "playlists": [_ma_item("playlist", "Workout", "library://playlist/5")],
    }
    state_file = tmp_path / "quiet.json"
    modes_file = tmp_path / "quiet.modes.json"

    class FlakyHA(FakeHA):
        fail_repeat = False
        fail_state = False
        ignore_repeat = False

        def state(self, entity_id: str) -> dict[str, Any]:
            if self.fail_state:
                raise HaError("ha down", status=503)
            return super().state(entity_id)

        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "media_player/repeat_set":
                if self.fail_repeat:
                    raise HaError("repeat failed", status=500)
                if self.ignore_repeat:
                    self.posts.append((f"/api/services/{service}", {"entity_id": entity_id, **(data or {})}))
                    return  # does not change state!
            super().media_call(service, entity_id, data)

    # 1. Artist -> album while repeat_set fails keeps repeat_prev="off" in memory and file; later stop restores it.
    ha = FlakyHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    cfg_ = cfg()
    t = Tool(ha, cfg_, quiet_state_path=state_file)
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.fail_repeat = True
    t.run({"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "album"}, said="play Kind of Blue")
    assert SOUNDBAR in t._own_modes and t._own_modes[SOUNDBAR].repeat_prev == "off"
    assert modes_file.exists()
    ha.fail_repeat = False
    ha.posts.clear()
    t.run({"action": "stop"}, said="stop")
    assert SOUNDBAR not in t._own_modes and not modes_file.exists()
    assert any(p[0].endswith("repeat_set") and p[1]["repeat"] == "off" for p in ha.posts)

    # 2. Artist -> album while state() fails keeps both repeat_prev and shuffle_prev.
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.fail_state = True
    t.run({"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "album"}, said="play Kind of Blue")
    assert SOUNDBAR in t._own_modes
    assert t._own_modes[SOUNDBAR].repeat_prev == "off" and t._own_modes[SOUNDBAR].shuffle_prev is False
    ha.fail_state = False
    t.run({"action": "stop"}, said="stop")
    assert SOUNDBAR not in t._own_modes

    # 3. Artist -> shuffled playlist while repeat_set fails keeps repeat_prev="off".
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.fail_repeat = True
    t.run({"action": "play", "kind": "music", "query": "Workout", "media_type": "playlist"}, said="shuffle my workout playlist")
    assert SOUNDBAR in t._own_modes and t._own_modes[SOUNDBAR].repeat_prev == "off"
    ha.fail_repeat = False
    t.run({"action": "stop"}, said="stop")
    assert SOUNDBAR not in t._own_modes

    # 4. 200 OK restore whose state read still reports repeat="all" MUST keep the saved entry.
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    ha.ignore_repeat = True
    t._clear_own_modes(SOUNDBAR)
    assert SOUNDBAR in t._own_modes and t._own_modes[SOUNDBAR].repeat_prev == "off"
    assert modes_file.exists()


@pytest.mark.parametrize("bad_state", ["unavailable", "unknown"])
def test_p2_5_unavailable_and_unknown_speaker_keep_modes_and_retry(tmp_path, bad_state: str) -> None:
    """P2-5: unavailable/unknown at start sends no commands, keeps entry & file, and restores once speaker returns."""
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    state_file = tmp_path / "quiet.json"
    modes_file = tmp_path / "quiet.modes.json"
    ha = FakeHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    cfg_ = cfg()
    t1 = Tool(ha, cfg_, quiet_state_path=state_file)
    t1.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    assert modes_file.exists()

    state_reads = [0]
    orig_state = ha.state

    def count_state(entity_id: str) -> dict[str, Any]:
        state_reads[0] += 1
        return orig_state(entity_id)

    ha.state = count_state
    ha.states[SOUNDBAR] = {"state": bad_state, "attributes": {}}
    ha.posts.clear()
    t2 = Tool(ha, cfg_, quiet_state_path=state_file)
    try:
        t2.restore_stale()
        assert ha.posts == [] and state_reads[0] == 1
        assert SOUNDBAR in t2._own_modes and modes_file.exists()
        assert ("modes", SOUNDBAR) in t2._timers
        # Once speaker comes back idle with repeat="all", next cleanup restores and clears.
        ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "all", "shuffle": True}}
        t2._clear_own_modes(SOUNDBAR)
        assert SOUNDBAR not in t2._own_modes and not modes_file.exists()
        assert any(p[0].endswith("repeat_set") and p[1]["repeat"] == "off" for p in ha.posts)
    finally:
        t2.close_timers()


def test_p3_crash_window_persists_modes_before_play_command(tmp_path) -> None:
    """P3: modes file is already written before play_media runs."""
    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    state_file = tmp_path / "quiet.json"
    modes_file = tmp_path / "quiet.modes.json"
    seen_during_play: list[bool] = []

    class InspectHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "music_assistant/play_media":
                seen_during_play.append(modes_file.exists())
            super().media_call(service, entity_id, data)

    ha = InspectHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t = Tool(ha, cfg(), quiet_state_path=state_file)
    t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
    assert seen_during_play == [True]


def test_p3_unreadable_modes_dir_unknown_speaker_and_playing_recovery(tmp_path) -> None:
    """Covers unreadable modes file, unlink failure (directory), unknown speaker entry, and restore-only-when-idle."""
    import json

    state_file = tmp_path / "quiet.json"
    modes_file = tmp_path / "quiet.modes.json"
    quiet_payload = {
        SOUNDBAR: {"volume": 0.5, "quiet_volume": 0.1, "resume": False, "at": 0.0,
                   "content_id": "", "source": "", "app_name": ""},
    }
    state_file.write_text(json.dumps(quiet_payload), encoding="utf-8")

    # 1. Corrupt modes JSON is removed and quiet.json is still restored.
    modes_file.write_text("{not json", encoding="utf-8")
    ha = FakeHA()
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"volume_level": 0.1}}
    t = Tool(ha, cfg(), quiet_state_path=state_file)
    t.restore_stale()
    assert not modes_file.exists()
    assert any(p[0].endswith("volume_set") and p[1]["volume_level"] == 0.5 for p in ha.posts)

    # 2. Directory at modes path (unlink raises OSError) still restores quiet.json without crashing.
    modes_file.mkdir()
    state_file.write_text(json.dumps(quiet_payload), encoding="utf-8")
    ha.posts.clear()
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"volume_level": 0.1}}
    t2 = Tool(ha, cfg(), quiet_state_path=state_file)
    t2.restore_stale()
    assert any(p[0].endswith("volume_set") and p[1]["volume_level"] == 0.5 for p in ha.posts)
    modes_file.rmdir()

    # 3. Unknown speaker entry is ignored/dropped while configured speaker is restored.
    modes_file.write_text(json.dumps({
        "media_player.stranger": {"repeat_prev": "off", "shuffle_prev": False, "repeat_set": "all", "shuffle_set": True},
        SOUNDBAR: {"repeat_prev": "off", "shuffle_prev": None, "repeat_set": "all", "shuffle_set": True},
    }), encoding="utf-8")
    ha.posts.clear()
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "all"}}
    t3 = Tool(ha, cfg(), quiet_state_path=state_file)
    t3.restore_stale()
    assert all(p[1].get("entity_id") != "media_player.stranger" for p in ha.posts)
    assert any(p[0].endswith("repeat_set") and p[1].get("entity_id") == SOUNDBAR for p in ha.posts)
    assert "media_player.stranger" not in t3._own_modes

    # 4. Speaker playing/buffering at start keeps modes untouched.
    for active in ("playing", "buffering"):
        modes_file.write_text(json.dumps({
            SOUNDBAR: {"repeat_prev": "off", "shuffle_prev": None, "repeat_set": "all", "shuffle_set": True},
        }), encoding="utf-8")
        ha.posts.clear()
        ha.states[SOUNDBAR] = {"state": active, "attributes": {"repeat": "all"}}
        t4 = Tool(ha, cfg(), quiet_state_path=state_file)
        t4.restore_stale()
        assert ha.posts == [] and SOUNDBAR in t4._own_modes and modes_file.exists()


def test_p3_stop_does_not_wait_for_slow_play() -> None:
    """P3: stop sends media_stop immediately without blocking behind an in-flight play."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    in_play = threading.Event()
    release_play = threading.Event()
    stop_finished = threading.Event()

    class SlowPlayHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            if service == "music_assistant/play_media":
                in_play.set()
                release_play.wait(timeout=3.0)
            super().media_call(service, entity_id, data)

    ha = SlowPlayHA(ma_catalog=cat)
    t, _ = tool(ha)
    try:
        with ThreadPoolExecutor(2) as pool:
            f_play = pool.submit(t.run, {"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                                 said="only the Beatles")
            assert in_play.wait(timeout=2.0)
            f_stop = pool.submit(lambda: (t.run({"action": "stop"}, said="stop"), stop_finished.set()))
            assert stop_finished.wait(timeout=0.5), "stop waited for slow play"
            release_play.set()
            f_play.result(timeout=3.0)
            f_stop.result(timeout=3.0)
    finally:
        t.close_timers()


def test_surviving_clear_own_modes_serializes_with_play_ma() -> None:
    """Surviving rule: _clear_own_modes acquires the speaker lock so it does not interleave with _play_ma."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    in_play = threading.Event()
    release_play = threading.Event()
    events: list[str] = []

    class TraceHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            events.append(f"call:{service}")
            if service == "music_assistant/play_media":
                in_play.set()
                release_play.wait(timeout=2.0)
            super().media_call(service, entity_id, data)

    ha = TraceHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "all", "shuffle": True}}
    t, _ = tool(ha)
    from onmysayso_tools.media import _OwnModes
    t._own_modes[SOUNDBAR] = _OwnModes(repeat_prev="off", shuffle_prev=False)
    with ThreadPoolExecutor(2) as pool:
        f_play = pool.submit(t.run, {"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                             said="only the Beatles")
        assert in_play.wait(timeout=2.0)
        f_clear = pool.submit(t._clear_own_modes, SOUNDBAR)
        threading.Event().wait(0.05)
        # While play_media holds the lock, _clear_own_modes must not have posted repeat_set yet.
        assert events == ["call:music_assistant/play_media"]
        release_play.set()
        f_play.result(timeout=3.0)
        f_clear.result(timeout=3.0)
    assert events.index("call:media_player/repeat_set") > events.index("call:music_assistant/play_media")


def test_p3_stop_during_slow_play_sends_stop_again_and_leaves_idle() -> None:
    """P3: when stop arrives during a slow play_media, play checks afterwards, sends media_stop again,
    skips shuffle_set/repeat_set, and leaves the speaker idle with no leftover playback state."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cat = {"artists": [_ma_item("artist", "The Beatles", "library://artist/42")]}
    in_play = threading.Event()
    release_play = threading.Event()
    stop_finished = threading.Event()
    calls: list[str] = []

    class SlowPlayStateHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            calls.append(service)
            if service == "music_assistant/play_media":
                in_play.set()
                release_play.wait(timeout=3.0)
                self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})["state"] = "playing"
                return
            if service == "media_player/media_stop":
                self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})["state"] = "idle"
                return
            super().media_call(service, entity_id, data)

    ha = SlowPlayStateHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t, _ = tool(ha)
    try:
        with ThreadPoolExecutor(2) as pool:
            f_play = pool.submit(t.run, {"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"},
                                 said="only the Beatles")
            assert in_play.wait(timeout=2.0)
            f_stop = pool.submit(lambda: (t.run({"action": "stop"}, said="stop"), stop_finished.set()))
            assert stop_finished.wait(timeout=0.5), "stop waited for slow play"
            release_play.set()
            play_out = f_play.result(timeout=3.0)
            f_stop.result(timeout=3.0)
        assert calls.count("media_player/media_stop") == 2, f"expected second stop after slow play: {calls}"
        assert "media_player/shuffle_set" not in calls and "media_player/repeat_set" not in calls
        assert ha.states[SOUNDBAR]["state"] == "idle"
        assert SOUNDBAR not in t._music and SOUNDBAR not in t._last_played and SOUNDBAR not in t._own_modes
        assert "stopped" in play_out.lower()
    finally:
        t.close_timers()


def test_p3_stop_during_slow_spotify_play_stops_queue_and_sends_stop_again() -> None:
    """P3: on Spotify multi-track play, a stop during track 1 sends stop again and does not queue track 2."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    in_play = threading.Event()
    release_play = threading.Event()
    stop_finished = threading.Event()
    calls: list[tuple[str, str | None]] = []

    class SlowSpotifyHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            calls.append((service, (data or {}).get("media_content_id")))
            if service == "media_player/play_media":
                in_play.set()
                release_play.wait(timeout=3.0)
                self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})["state"] = "playing"
                return
            if service == "media_player/media_stop":
                self.states.setdefault(entity_id, {"state": "idle", "attributes": {}})["state"] = "idle"
                return
            super().media_call(service, entity_id, data)

    class TwoTrackSpotify:
        def find(self, name: str, mtype: str | None) -> Found:
            return Found("album", "Help", "Help", ("spotify:track:1", "spotify:track:2"), True)

    ha = SlowSpotifyHA()
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    t = Tool(ha, cfg(music_backend="spotify"), spotify=TwoTrackSpotify())
    try:
        with ThreadPoolExecutor(2) as pool:
            f_play = pool.submit(t.run, {"action": "play", "kind": "music", "query": "Help", "media_type": "album"},
                                 said="play Help", may_send_out=True)
            assert in_play.wait(timeout=2.0)
            f_stop = pool.submit(lambda: (t.run({"action": "stop"}, said="stop"), stop_finished.set()))
            assert stop_finished.wait(timeout=0.5)
            release_play.set()
            play_out = f_play.result(timeout=3.0)
            f_stop.result(timeout=3.0)
        play_ids = [cid for svc, cid in calls if svc == "media_player/play_media"]
        stop_count = sum(1 for svc, _ in calls if svc == "media_player/media_stop")
        assert play_ids == ["spotify:track:1"]
        assert stop_count == 2
        assert ha.states[SOUNDBAR]["state"] == "idle"
        assert SOUNDBAR not in t._music and SOUNDBAR not in t._last_played
        assert "stopped" in play_out.lower()
    finally:
        t.close_timers()


@pytest.mark.parametrize("bad_state", ["unavailable", "unknown"])
def test_unavailable_speaker_at_stop_or_play_keeps_saved_modes(tmp_path, bad_state: str) -> None:
    """Point 4d: unavailable/unknown speaker at stop or play sends no mode commands and keeps saved modes."""
    cat = {
        "artists": [_ma_item("artist", "The Beatles", "library://artist/42")],
        "albums": [_ma_item("album", "Kind of Blue", "library://album/9")],
    }
    state_file = tmp_path / "quiet.json"
    modes_file = tmp_path / "quiet.modes.json"
    ha = FakeHA(ma_catalog=cat)
    ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "off", "shuffle": False}}
    t = Tool(ha, cfg(), quiet_state_path=state_file)
    try:
        t.run({"action": "play", "kind": "music", "query": "The Beatles", "media_type": "artist"}, said="only the Beatles")
        assert SOUNDBAR in t._own_modes and modes_file.exists()

        # Unavailable/unknown at stop: keeps entry and file, sends no repeat_set/shuffle_set.
        ha.states[SOUNDBAR] = {"state": bad_state, "attributes": {}}
        ha.posts.clear()
        t.run({"action": "stop"}, said="stop")
        assert not any(p[0].endswith(("repeat_set", "shuffle_set")) for p in ha.posts)
        assert SOUNDBAR in t._own_modes and modes_file.exists()

        # Unavailable/unknown at ordinary play: keeps entry and file, sends no repeat_set/shuffle_set.
        ha.posts.clear()
        t.run({"action": "play", "kind": "music", "query": "Kind of Blue", "media_type": "album"}, said="play Kind of Blue")
        assert not any(p[0].endswith(("repeat_set", "shuffle_set")) for p in ha.posts)
        assert SOUNDBAR in t._own_modes and modes_file.exists()

        # Once speaker returns idle with repeat="all"/shuffle=True, stop restores both and clears file.
        ha.states[SOUNDBAR] = {"state": "idle", "attributes": {"repeat": "all", "shuffle": True}}
        ha.posts.clear()
        t.run({"action": "stop"}, said="stop")
        assert any(p[0].endswith("repeat_set") and p[1]["repeat"] == "off" for p in ha.posts)
        assert any(p[0].endswith("shuffle_set") and p[1]["shuffle"] is False for p in ha.posts)
        assert SOUNDBAR not in t._own_modes and not modes_file.exists()
    finally:
        t.close_timers()


def test_audiobook_start_checks_stop_and_second_play_survives_late_first_return() -> None:
    """Point 5: starting an audiobook checks for an intervening stop, and a second play started after
    stop is never stopped or cleared by the first play returning late."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from onmysayso_tools.audiobookshelf import AbsBook, AbsPlayback

    def make_shelf(on_start):
        class SlowShelf:
            def search(self, query: str) -> list[AbsBook]:
                if "two" in query.lower():
                    return [AbsBook("b2", "Book Two", "Author B")]
                return [AbsBook("b1", "Book One", "Author A")]

            def start(self, item_id: str, title: str) -> AbsPlayback:
                on_start(item_id)
                return AbsPlayback(item_id, title, f"http://abs.invalid/track/{item_id}.mp3", 120.0, 0.0, 1200.0, 1200.0)

            def save_progress(self, *args: Any) -> None:
                pass

        return SlowShelf()

    # A. Stop arrives while abs.start() is running -> no play_media, no media_seek, no _books.
    in_start = threading.Event()
    release_start = threading.Event()
    calls_a: list[str] = []

    class TrackHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            calls_a.append(service)
            super().media_call(service, entity_id, data)

    ha_a = TrackHA()
    ha_a.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    t_a = Tool(ha_a, cfg(audiobooks=True), abs=make_shelf(lambda _id: (in_start.set(), release_start.wait(timeout=3.0))))
    try:
        with ThreadPoolExecutor(2) as pool:
            f_book = pool.submit(t_a.run, {"action": "play", "kind": "audiobook", "query": "Book One"},
                                 may_play_audiobooks=True)
            assert in_start.wait(timeout=2.0)
            t_a.run({"action": "stop"}, said="stop")
            release_start.set()
            out_a = f_book.result(timeout=3.0)
        assert "media_player/play_media" not in calls_a
        assert "media_player/media_seek" not in calls_a
        assert SOUNDBAR not in t_a._books
        assert "stopped" in out_a.lower()
    finally:
        t_a.close_timers()

    # B. Stop arrives while audiobook play_media is running -> sends second stop, skips seek, leaves idle.
    in_play_b = threading.Event()
    release_play_b = threading.Event()
    calls_b: list[str] = []

    class SlowBookHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            calls_b.append(service)
            if service == "media_player/play_media":
                in_play_b.set()
                release_play_b.wait(timeout=3.0)
                self.states[entity_id] = {"state": "playing", "attributes": {}}
                return
            if service == "media_player/media_stop":
                self.states[entity_id] = {"state": "idle", "attributes": {}}
                return
            super().media_call(service, entity_id, data)

    ha_b = SlowBookHA()
    ha_b.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    t_b = Tool(ha_b, cfg(audiobooks=True), abs=make_shelf(lambda _id: None))
    try:
        with ThreadPoolExecutor(2) as pool:
            f_book = pool.submit(t_b.run, {"action": "play", "kind": "audiobook", "query": "Book One"},
                                 may_play_audiobooks=True)
            assert in_play_b.wait(timeout=2.0)
            t_b.run({"action": "stop"}, said="stop")
            release_play_b.set()
            out_b = f_book.result(timeout=3.0)
        assert calls_b.count("media_player/media_stop") == 2
        assert "media_player/media_seek" not in calls_b
        assert ha_b.states[SOUNDBAR]["state"] == "idle"
        assert SOUNDBAR not in t_b._books
        assert "stopped" in out_b.lower()
    finally:
        t_b.close_timers()

    # C. Second audiobook play starts after stop; first audiobook returning late must NOT stop or clear it.
    in_play_c = threading.Event()
    release_play_c = threading.Event()
    calls_c: list[tuple[str, str | None]] = []

    class LateFirstBookHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            cid = (data or {}).get("media_content_id")
            calls_c.append((service, cid))
            if service == "media_player/play_media" and cid and "b1" in cid:
                in_play_c.set()
                release_play_c.wait(timeout=3.0)
                self.states[entity_id] = {"state": "playing", "attributes": {"media_content_id": cid}}
                return
            if service == "media_player/play_media":
                self.states[entity_id] = {"state": "playing", "attributes": {"media_content_id": cid}}
                return
            if service == "media_player/media_stop":
                self.states[entity_id] = {"state": "idle", "attributes": {}}
                return
            super().media_call(service, entity_id, data)

    ha_c = LateFirstBookHA()
    ha_c.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    t_c = Tool(ha_c, cfg(audiobooks=True), abs=make_shelf(lambda _id: None))
    try:
        with ThreadPoolExecutor(2) as pool:
            f_first = pool.submit(t_c.run, {"action": "play", "kind": "audiobook", "query": "Book One"},
                                  may_play_audiobooks=True)
            assert in_play_c.wait(timeout=2.0)
            t_c.run({"action": "stop"}, said="stop")
            out_second = t_c.run({"action": "play", "kind": "audiobook", "query": "Book Two"},
                                 may_play_audiobooks=True)
            assert out_second.startswith("Playing Book Two")
            release_play_c.set()
            f_first.result(timeout=3.0)
        assert sum(1 for svc, _ in calls_c if svc == "media_player/media_stop") == 1
        assert ha_c.states[SOUNDBAR]["state"] == "playing"
        assert SOUNDBAR in t_c._books and t_c._books[SOUNDBAR].item_id == "b2"
    finally:
        t_c.close_timers()

    # D. Second Spotify play starts after stop; first Spotify play returning late must NOT stop or queue track 2.
    in_play_d = threading.Event()
    release_play_d = threading.Event()
    calls_d: list[tuple[str, str | None]] = []

    class LateFirstSpotifyHA(FakeHA):
        def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> None:
            cid = (data or {}).get("media_content_id")
            calls_d.append((service, cid))
            if service == "media_player/play_media" and cid == "spotify:track:first1":
                in_play_d.set()
                release_play_d.wait(timeout=3.0)
                self.states[entity_id] = {"state": "playing", "attributes": {"media_content_id": cid}}
                return
            if service == "media_player/play_media":
                self.states[entity_id] = {"state": "playing", "attributes": {"media_content_id": cid}}
                return
            if service == "media_player/media_stop":
                self.states[entity_id] = {"state": "idle", "attributes": {}}
                return
            super().media_call(service, entity_id, data)

    class TwoQuerySpotify:
        def find(self, name: str, mtype: str | None) -> Found:
            if name == "Second":
                return Found("album", "Second", "Second", ("spotify:track:second1",), True)
            return Found("album", "First", "First", ("spotify:track:first1", "spotify:track:first2"), True)

    ha_d = LateFirstSpotifyHA()
    ha_d.states[SOUNDBAR] = {"state": "idle", "attributes": {}}
    t_d = Tool(ha_d, cfg(music_backend="spotify"), spotify=TwoQuerySpotify())
    try:
        with ThreadPoolExecutor(2) as pool:
            f_first = pool.submit(t_d.run, {"action": "play", "kind": "music", "query": "First", "media_type": "album"},
                                  said="play First", may_send_out=True)
            assert in_play_d.wait(timeout=2.0)
            t_d.run({"action": "stop"}, said="stop")
            out_second = t_d.run({"action": "play", "kind": "music", "query": "Second", "media_type": "album"},
                                 said="play Second", may_send_out=True)
            assert out_second.startswith("Playing Second")
            release_play_d.set()
            f_first.result(timeout=3.0)
        assert sum(1 for svc, _ in calls_d if svc == "media_player/media_stop") == 1
        assert all(cid != "spotify:track:first2" for _, cid in calls_d)
        assert ha_d.states[SOUNDBAR]["state"] == "playing"
        assert SOUNDBAR in t_d._music and t_d._music[SOUNDBAR].title == "Second"
    finally:
        t_d.close_timers()


# ------------------------------------------------------------------------------------------- a kind of music, and books

KINDS = [
    ("jazz", "play some jazz", "jazz"), ("jazz", "play jazz", "jazz"), ("some jazz", "play some jazz", "jazz"),
    ("jazz music", "put on jazz music", "jazz"), ("classical", "play classical", "classical"),
    ("classical music", "play some classical music", "classical"), ("the blues", "play the blues", "blues"),
    ("hip-hop", "play hip-hop", "hip hop"), ("drum and bass", "play drum and bass", "drum and bass"),
    ("R&B", "play some R&B", "r and b"), ("rock and roll", "play rock and roll", "rock and roll"),
    ("heavy metal", "play heavy metal", "heavy metal"), ("lo-fi", "play some lo-fi", "lo fi"),
    ("country", "play country", "country"), ("dinner music", "play dinner music", "dinner"),
    ("relaxing music", "play relaxing music", "relaxing"), ("something relaxing", "play something relaxing", "relaxing"),
    ("chill tunes", "play chill tunes", "chill"), ("sad songs", "play sad songs", "sad"),
    ("love songs", "play love songs", "love"), ("workout music", "play workout music", "workout"),
    ("Christmas music", "play Christmas music", "christmas"), ("some xmas songs", "play some xmas songs", "christmas"),
    ("party playlist", "play a party playlist", "party"), ("80s", "play the 80s", "80s"),
    ("80's music", "play 80's music", "80s"), ("the eighties", "play the eighties", "80s"),
    ("90s hits", "play 90s hits", "90s"), ("sixties rock", "play some sixties rock", "60s rock"),
    ("relaxing piano", "play relaxing piano", "relaxing piano"),
]
TITLES = [
    ("Jazz", "play the song Jazz"), ("Jazz", "play a song called Jazz"), ("Jazz", "play the album Jazz"),
    ("Blues", "play the band Blues"), ("Happy", "play Happy"), ("Christmas", "play Christmas"), ("Party", "play Party"),
    ("All That Jazz", "play All That Jazz"), ("Jazz FM", "play Jazz FM"), ("Jazz by Quill Harbor", "play Jazz by Quill Harbor"),
    ("Miles Davis", "play Miles Davis"), ("some music", "play some music"), ("Dance Monkey", "play Dance Monkey"),
]


@pytest.mark.parametrize(("query", "said", "kind"), KINDS)
def test_a_kind_of_music_is_told_from_a_title(query: str, said: str, kind: str) -> None:
    assert kind_asked(query, said) == kind


@pytest.mark.parametrize(("query", "said"), TITLES)
def test_a_title_stays_a_title(query: str, said: str) -> None:
    assert kind_asked(query, said) == ""


def catalogue(*playlists: str, radio: tuple[str, ...] = ()) -> dict[str, list[dict[str, Any]]]:
    return {"tracks": [ma_hit("Jazz", ("Quill Harbor",), uri="x://song")],
            "playlists": [ma_hit(n, uri=f"x://list-{i}") for i, n in enumerate(playlists)],
            "radio": [ma_hit(n, uri=f"x://radio-{i}") for i, n in enumerate(radio)]}


def ask(t: Any, query: str, said: str, **args: Any) -> Any:
    return t.run({"action": "play", "kind": "music", "query": query, **args}, said=said)


@pytest.mark.parametrize("mtype", [None, "track", "artist"])
def test_some_jazz_plays_a_playlist_not_the_song_called_jazz(mtype: str | None) -> None:
    t, ha = tool(AnswersHA(ma_catalog=catalogue("Porch Songs", "Evening Jazz")))
    assert ask(t, "jazz", "play some jazz", media_type=mtype) == "Playing Evening Jazz on the living room speaker."
    assert played(ha) == ["x://list-1"]


def test_a_station_will_do_when_there_is_no_playlist() -> None:
    t, ha = tool(AnswersHA(ma_catalog=catalogue("Porch Songs", radio=("Jazz FM",))))
    ask(t, "jazz", "play some jazz")
    assert played(ha) == ["x://radio-0"]


def test_the_song_jazz_still_plays_the_song() -> None:
    t, ha = tool(AnswersHA(ma_catalog=catalogue("Evening Jazz")))
    ask(t, "Jazz", "play the song Jazz", media_type="track")
    assert played(ha) == ["x://song"]


def test_with_no_playlist_the_song_of_that_name_is_only_offered() -> None:
    t, ha = tool(AnswersHA(ma_catalog=catalogue("Porch Songs")))
    out = ask(t, "jazz", "play some jazz")
    assert isinstance(out, ConfirmAsk) and "There is a song called Jazz by Quill Harbor" in out
    assert played(ha) == []
    t.run(out.confirm[1], may_send_out=True)
    assert played(ha) == ["x://song"]


def test_with_nothing_of_the_kind_the_nearest_name_is_not_played() -> None:
    t, ha = tool(AnswersHA(ma_catalog={"tracks": [ma_hit("Dinner Bell", ("Quill Harbor",))], "playlists": [ma_hit("Porch Songs")]}))
    assert "no dinner playlist" in ask(t, "dinner music", "play dinner music")
    assert played(ha) == []


def test_a_book_called_jazz_is_not_started_for_a_kind_of_music() -> None:
    t, ha = tool(AnswersHA(ma_catalog=catalogue("Evening Jazz")), Shelf([AbsBook("b1", "Jazz", "Ada Vale")]))
    t.run({"action": "play", "kind": "music", "query": "jazz"}, said="play jazz", may_play_audiobooks=True)
    assert played(ha) == ["x://list-0"]


@pytest.mark.parametrize("known_first", [True, False])
def test_songs_by_an_artist_whose_name_is_inside_a_better_known_one(known_first: bool) -> None:
    longer = [ma_hit("Lantern Club", uri="x://longer")]
    exact = [ma_hit("Lantern", uri="x://exact")]
    artists = [{**a, "media_type": "artist", "artists": []} for a in (longer + exact if known_first else exact + longer)]
    songs = [ma_hit(f"Song {i}", ("Lantern Club",)) for i in range(3)] + [ma_hit("Dusk", ("Lantern",)), ma_hit("Dawn", ("Lantern",))]
    t, ha = tool(AnswersHA(ma_catalog={"artists": artists, "tracks": songs}))
    t.run({"action": "play", "query": "some songs", "from": "Lantern"})
    assert played(ha) == ["x://exact"]


# ------------------------------------------------------------------------------------------- books

OTHER_SONG = {"tracks": [ma_hit("Salt Road Waltz", ("Quill Harbor",), uri="x://waltz")]}


class Shelf:
    """An Audiobookshelf that finds the books whose title contains what is searched."""

    def __init__(self, books: list[Any]) -> None:
        self.books, self.started = books, []  # type: ignore[var-annotated]

    def search(self, query: str) -> list[Any]:
        return [b for b in self.books if query.lower() in b.title.lower()]

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        self.started.append(item_id)
        return AbsPlayback(item_id, title, "http://abs.example/book.mp3", 0.0, 0.0, 3600.0)


def books(*titles: str, catalogue: dict[str, Any] = OTHER_SONG) -> tuple[Any, Any, Any]:
    shelf = Shelf([AbsBook(f"b{i}", title, "Ada Vale") for i, title in enumerate(titles)])
    t, ha = tool(AnswersHA(ma_catalog=catalogue), shelf)
    return t, ha, shelf


def listen(t: Any, query: str, said: str, **kw: Any) -> Any:
    return t.run({"action": "play", "kind": "music", "query": query}, said=said, may_play_audiobooks=True, **kw)


@pytest.mark.parametrize("said", ["play the audiobook Salt Road", "play Salt Road as an audiobook"])
def test_the_audiobook_that_is_not_there_never_becomes_a_song(said: str) -> None:
    t, ha, _ = books("Green Lamp", catalogue={"tracks": [ma_hit("Salt Road", ("Quill Harbor",))]})
    assert "No audiobook matching" in listen(t, "Salt Road", said)
    assert played(ha) == [] and ha.posts == []


def test_the_audiobook_word_needs_the_right_to_books() -> None:
    t, ha, shelf = books("Salt Road")
    out = t.run({"action": "play", "kind": "music", "query": "Salt Road"}, said="play the audiobook Salt Road")
    assert out.startswith("refused") and ha.posts == [] and shelf.started == []


def test_the_audiobook_word_elsewhere_in_the_sentence_leaves_the_music_alone() -> None:
    t, ha, _ = books("Green Lamp")
    listen(t, "Salt Road Waltz", "stop the audiobook and play Salt Road Waltz")
    assert played(ha) == ["x://waltz"]


def test_part_of_a_books_title_offers_the_book_and_starts_no_other_song() -> None:
    t, ha, shelf = books("The Keeper of the Salt Road")
    out = listen(t, "salt road", "listen to salt road")
    assert isinstance(out, ConfirmAsk) and "audiobook called The Keeper of the Salt Road" in out
    assert played(ha) == [] and shelf.started == []
    t.run(out.confirm[1], may_play_audiobooks=True)
    assert shelf.started == ["b0"]


def test_a_song_of_that_very_name_still_plays_beside_a_longer_book_title() -> None:
    t, ha, _ = books("The Keeper of the Salt Road", catalogue={"tracks": [ma_hit("Salt Road", ("Quill Harbor",), uri="x://song")]})
    listen(t, "salt road", "listen to salt road")
    assert played(ha) == ["x://song"]


@pytest.mark.parametrize("title", ["My House", "Rock Me", "The Rock", "My Country"])
def test_a_title_with_my_me_or_the_in_it_plays_the_title(title: str) -> None:
    word = next(w for w in title.lower().split() if w not in ("my", "me", "the"))
    results = {"tracks": [ma_hit(title, ("Quill Harbor",), uri="x://song")], "playlists": [ma_hit(f"{word} evenings", uri="x://list")]}
    t, ha = tool(AnswersHA(ma_catalog=results))
    ask(t, title, f"play {title}", media_type="track")
    assert played(ha) == ["x://song"]


@pytest.mark.parametrize("query", ["the blues", "my workout music"])
def test_with_no_title_of_exactly_those_words_it_is_still_a_kind(query: str) -> None:
    kind = "blues" if "blues" in query else "workout"
    results = {"tracks": [ma_hit(kind.title(), ("Quill Harbor",), uri="x://song")], "playlists": [ma_hit(f"{kind} mix", uri="x://list")]}
    t, ha = tool(AnswersHA(ma_catalog=results))
    ask(t, query, f"play {query}")
    assert played(ha) == ["x://list"]


@pytest.mark.parametrize("said", ["stop the music and play Happy", "turn off the radio and play Happy",
                                  "no more songs from that, play Happy"])
def test_music_elsewhere_in_the_sentence_does_not_make_a_title_a_mood(said: str) -> None:
    assert kind_asked("Happy", said) == ""


@pytest.mark.parametrize("said", ["stop that and play some happy", "play happy music"])
def test_the_words_next_to_it_make_it_a_mood(said: str) -> None:
    assert kind_asked("happy", said) == "happy"


@pytest.mark.parametrize(("query", "said"), [
    ("Jazz", "play the Jazz song"), ("Blues", "put on the Blues album"), ("the Blues", "play the Blues album"),
    ("the Jazz song", ""), ("Happy", "play that Happy track"),
])
def test_the_jazz_song_and_the_blues_album_are_names(query: str, said: str) -> None:
    assert kind_asked(query, said) == ""


def test_an_unknown_namesake_does_not_beat_the_famous_artist() -> None:
    artists = [{**ma_hit(n, uri=f"x://{n.split()[0]}"), "media_type": "artist", "artists": []} for n in ("Wren", "Tobias Wren")]
    songs = [ma_hit(f"Song {i}", ("Tobias Wren",)) for i in range(3)] + [ma_hit("Demo", ("Wren",))]
    t, ha = tool(AnswersHA(ma_catalog={"artists": artists, "tracks": songs}))
    t.run({"action": "play", "query": "some songs", "from": "Wren"})
    assert played(ha) == ["x://Tobias"]


def test_plex_requests_are_not_taken_over_by_part_of_a_books_title() -> None:
    ha = FakeHA()
    shelf = Shelf([AbsBook("b0", "The Keeper of the Salt Road", "Ada Vale")])
    plex = MediaTool(ha, cfg(audiobooks=True, music_backend="plex", plex_library="Music"), shelf)
    out = listen(plex, "salt road", "listen to salt road", may_send_out=True, room_hint="living room")
    assert not isinstance(out, ConfirmAsk) and shelf.started == []
    assert any(p.endswith("play_media") and "salt road" in d["media_content_id"] for p, d in ha.posts)


# ------------------------------------------------------------------------------------------- titles that look like a kind


@pytest.mark.parametrize("playlist", [True, False])
@pytest.mark.parametrize("suffix", [" (feat. Vee)", " - Remastered 2011", " (Remastered)"])
@pytest.mark.parametrize("title", ["My House", "The Rock", "Rock Me"])
def test_a_version_of_the_title_is_offered_not_taken_for_a_kind(title: str, suffix: str, playlist: bool) -> None:
    word = "house" if "House" in title else "rock"
    results = {"tracks": [ma_hit(title + suffix, ("Quill Harbor",), uri="x://song")],
               "playlists": [ma_hit(f"{word} evenings", uri="x://list")] if playlist else []}
    t, ha = tool(AnswersHA(ma_catalog=results))
    out = ask(t, title, f"play {title}")
    assert isinstance(out, ConfirmAsk) and f"Did you mean {title + suffix}" in out
    assert played(ha) == []
    t.run(out.confirm[1], may_send_out=True)
    assert played(ha) == ["x://song"]


@pytest.mark.parametrize("suffix", [" (feat. Vee)", " - Remastered 2011", " (Remastered)"])
def test_spotify_offers_a_version_of_the_title(suffix: str) -> None:
    class OneSong:
        def find(self, query: str, media_type: str | None = None) -> Found:
            if media_type == "playlist":
                return Found("playlist", "house evenings", "", ("spotify:playlist:1",), False)
            return Found("track", "My House" + suffix, "Quill Harbor", ("spotify:track:1",), False)

    sp = MediaTool(FakeHA(), cfg(music_backend="spotify"), spotify=OneSong())  # type: ignore[arg-type]
    out = sp.run({"action": "play", "kind": "music", "query": "My House"}, said="play My House", may_send_out=True)
    assert isinstance(out, ConfirmAsk) and "My House" + suffix in out


@pytest.mark.parametrize("namesakes", [1, 2])
def test_songs_by_a_name_go_to_the_artist_with_far_more_songs(namesakes: int) -> None:
    artists = [{**ma_hit(n, uri=f"x://{n.split()[0]}"), "media_type": "artist", "artists": []} for n in ("Wren", "Tobias Wren")]
    songs = [ma_hit(f"Song {i}", ("Tobias Wren",)) for i in range(6)] + [ma_hit(f"Demo {i}", ("Wren",)) for i in range(namesakes)]
    t, ha = tool(AnswersHA(ma_catalog={"artists": artists, "tracks": songs}))
    t.run({"action": "play", "query": "songs", "from": "Wren"})
    assert played(ha) == ["x://Tobias"]


def test_a_song_called_pop_song_plays_beside_a_pop_playlist() -> None:
    results = {"tracks": [ma_hit("Pop Song", ("Quill Harbor",), uri="x://song")], "playlists": [ma_hit("pop now", uri="x://list")]}
    t, ha = tool(AnswersHA(ma_catalog=results))
    ask(t, "Pop Song", "play Pop Song")
    assert played(ha) == ["x://song"]
