"""A speaker goes quiet while somebody speaks and is put back afterwards. Nothing here waits: the clock and the timers are fake,
and the player is reported late, as Home Assistant does."""

from __future__ import annotations

import copy
import http.client
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from onmysayso_tools.audiobookshelf import AbsClient, AbsPlayback
from onmysayso_tools import ha as ha_module
from onmysayso_tools.ha import HaClient, HaError
from onmysayso_tools.media import QUIET_TIMEOUT_S, MediaConfig, MediaTool, decide_listening_media

BAR, HALL = "media_player.test_bar", "media_player.test_hall"
BOOK = "http://abs.example/api/items/b1/file/1"
START = datetime(2027, 1, 1, tzinfo=UTC)
LAG = 1.5
DOWN = HaError("down")


class Clock:
    """Time passes only in ``wait``, which also runs the timers that come due."""

    def __init__(self) -> None:
        self.now, self.timers = 1000.0, []

    def later(self, seconds: float, then: Callable[[], None]) -> Any:
        timer = _Timer(self.now + seconds, then)
        self.timers.append(timer)
        return timer

    def wait(self, seconds: float) -> None:
        end = self.now + seconds
        while due := [t for t in self.timers if t.then and t.at <= end]:
            timer = min(due, key=lambda t: t.at)
            self.now, then, timer.then = max(self.now, timer.at), timer.then, None
            then()
        self.now = end

    def wall(self) -> datetime:
        return START + timedelta(seconds=self.now)


class _Timer:
    def __init__(self, at: float, then: Callable[[], None]) -> None:
        self.at, self.then = at, then

    def cancel(self) -> None:
        self.then = None


class Player(HaClient):
    """One speaker. A command reaches it at once and is reported ``lag`` seconds later."""

    def __init__(self, clock: Clock, lag: float) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=False)
        self.clock, self.lag = clock, lag
        self.real: dict[str, Any] = {"state": "idle", "attributes": {"volume_level": 0.4}}
        self.seen: list[tuple[float, dict[str, Any]]] = []
        self.sent: list[str] = []
        self.fail: list[Exception] = []  # one for each POST to come
        self.lost: Exception | None = None  # the next POST is carried out, and answered with this
        self.while_sent: Callable[[], None] = lambda: None  # what happens while a POST is under way, after it was carried out
        self.before_done: Callable[[], None] = lambda: None  # ... before
        self.kind = "artist"
        self.steps: Callable[[float], float] = lambda volume: volume  # what the speaker makes of a volume
        self._report()

    def change(self, *, user: str | None = None, state: str | None = None, **attrs: Any) -> None:
        """Somebody else does something: by hand (no user), or through Home Assistant."""
        self.real["attributes"].update(attrs)
        self._report(state=state, user=user)

    def _report(self, state: str | None = None, user: str | None = None) -> None:
        at = self.clock.now + self.lag
        stamp = (self.clock.wall() + timedelta(seconds=self.lag)).isoformat()
        if (state is not None and state != self.real["state"]) or "last_changed" not in self.real:
            self.real["last_changed"] = stamp
        self.real.update(state=state or self.real["state"], last_updated=stamp, context={"id": str(at), "user_id": user})
        self.seen.append((at if len(self.seen) else 0.0, copy.deepcopy(self.real)))

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if path.endswith(HALL):
            return {"state": "idle", "attributes": {}}
        if method == "GET":
            return copy.deepcopy([s for at, s in self.seen if at <= self.clock.now][-1])
        if path == "/api/template":
            return "entry"
        if path.startswith("/api/services/music_assistant/search"):
            hit = {"uri": f"x://{self.kind}/1", "name": "One", "media_type": self.kind, "artists": [{"name": "One"}]}
            return {"service_response": {f"{self.kind}s": [hit]}}
        service, data = path.rsplit("/", 1)[-1], body or {}
        self.sent.append(f"{service} {data['volume_level']:g}" if service == "volume_set" else service)
        if self.fail:
            raise self.fail.pop(0)
        self.before_done()
        if service == "volume_set":
            self.change(user="us", volume_level=self.steps(data["volume_level"]))
        elif service == "play_media":
            track = data.get("media_id") or data["media_content_id"]
            self.change(user="us", state="playing", media_content_id=track, media_artist="One", media_title="One")
        elif service in ("media_next_track", "media_previous_track"):
            self.change(user="us", media_content_id="x://track/next", media_title="Next")
        else:
            self.change(user="us", state={"media_pause": "paused", "media_play": "playing", "media_stop": "idle"}[service])
        self.while_sent()
        if self.lost is not None:
            lost, self.lost = self.lost, None
            raise lost
        return []

    @property
    def now(self) -> tuple[str, float]:
        return self.real["state"], self.real["attributes"]["volume_level"]


class Books(AbsClient):
    def __init__(self) -> None:
        super().__init__(url="http://abs.example", token="t", library_id="l")

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        return AbsPlayback(item_id=item_id, title="Book", url=BOOK, offset_s=0.0, track_start_s=0.0, duration_s=3600.0,
                           track_duration_s=3600.0)

    def save_progress(self, item_id: str, current_time: float, duration: float) -> None:
        return


class Room:
    def __init__(self, tmp_path: Any, lag: float = LAG, playing: str = "") -> None:
        self.clock = Clock()
        self.player = Player(self.clock, lag)
        self.file = tmp_path / "quiet.json"
        self.start()
        if playing == "book":
            self.say("play", kind="audiobook", item_id="b1")
        elif playing:
            self.player.kind = playing
            self.say("play", kind="music", query="One", media_type=playing)
        self.clock.wait(60)
        assert self.player.sent == (["play_media"] if playing else [])
        self.player.sent.clear()

    def start(self) -> None:
        """The core starts (again)."""
        cfg = MediaConfig(speakers={"den": BAR, "hall": HALL}, default_room="den", music_backend="music_assistant", audiobooks=True)
        self.tool = MediaTool(self.player, cfg, Books(), quiet_state_path=self.file, monotonic=lambda: self.clock.now,
                              clock=self.clock.wall, later=self.clock.later)

    def say(self, action: str, **args: Any) -> str:
        return self.tool.run({"action": action, "room": "den", **args}, may_play_audiobooks=True, may_send_out=True)

    def wake(self, after: float = 0.0) -> None:
        self.tool.start_listening("c", "den", "wake")
        self.clock.wait(after)

    def quiet_for_speech(self) -> None:
        """A household whose policy wants it."""
        self.tool.quiet_policy = lambda facts: decide_listening_media(replace(facts, source="wake"))

    def end(self, after: float = 0.0) -> None:
        self.tool.end_listening("c")
        self.clock.wait(after)


@pytest.fixture(params=[0.0, LAG], ids=["at once", "late"])
def lag(request: pytest.FixtureRequest) -> float:
    return request.param


# -- decisions 2 and 8: three wakes in a row
@pytest.mark.parametrize("spoken_s", [0.2, 1.4, 1.6, 5.0])
@pytest.mark.parametrize("gap_s", [0.0, 0.3, 1.0, 1.9, 2.5])
def test_three_wakes_in_a_row_leave_the_volume_exactly_as_it_was(tmp_path, spoken_s, gap_s):
    room = Room(tmp_path, playing="artist")
    for _ in range(3):
        room.wake(spoken_s)
        assert room.player.now == ("playing", 0.1)
        room.end(gap_s)
        assert room.player.now == ("playing", 0.4)
    assert not room.file.exists()


@pytest.mark.parametrize("gap_s", [0.0, 0.3, 1.0, 1.9, 2.5])
def test_a_second_wake_right_after_a_restore_pauses_the_book_again(tmp_path, gap_s):
    room = Room(tmp_path, playing="book")
    for _ in range(3):
        room.wake(3)
        assert room.player.now[0] == "paused"
        room.end(gap_s)
        assert room.player.now[0] == "playing"


def test_a_book_that_a_person_just_paused_stays_paused(tmp_path):
    room = Room(tmp_path, playing="book")
    room.say("pause")
    room.clock.wait(0.3)
    room.wake(1)  # still reported as playing
    room.end()
    assert room.player.now[0] == "paused"


# -- decision 1: volume and playing go back each on its own
LOUDER, QUIETER = {"action": "volume", "change": "up"}, {"action": "volume", "change": "down"}
SET, NEW = {"action": "volume", "level": 25}, {"action": "play", "kind": "music", "query": "One", "media_type": "artist"}
NEXT, PREVIOUS, PAUSE, RESUME, STOP = ({"action": a} for a in ("next", "previous", "pause", "resume", "stop"))


@pytest.mark.parametrize(("commands", "after"), [
    ([NEXT], ("playing", 0.4)), ([PREVIOUS], ("playing", 0.4)), ([NEW], ("playing", 0.4)),
    ([PAUSE], ("paused", 0.4)), ([PAUSE, RESUME], ("playing", 0.4)), ([STOP], ("idle", 0.4)),
    ([LOUDER], ("playing", 0.5)), ([QUIETER], ("playing", 0.3)), ([SET], ("playing", 0.25)),
    ([LOUDER, LOUDER], ("playing", 0.6)), ([LOUDER, NEXT], ("playing", 0.5)),
])
def test_music_goes_back_to_its_volume_after_every_command(tmp_path, lag, commands, after):
    room = Room(tmp_path, lag, playing="artist")
    room.wake(1)
    for c in commands:
        room.say(**c)
        room.clock.wait(0.4)
    room.end(30)
    assert room.player.now == after
    assert not room.file.exists()


@pytest.mark.parametrize(("commands", "after"), [
    ([LOUDER], ("playing", 0.5)), ([QUIETER], ("playing", 0.3)), ([SET], ("playing", 0.25)),
    ([NEXT], ("playing", 0.4)), ([PREVIOUS], ("playing", 0.4)), ([NEW], ("playing", 0.4)),
    ([PAUSE], ("paused", 0.4)), ([STOP], ("idle", 0.4)), ([PAUSE, RESUME], ("playing", 0.4)), ([LOUDER, PAUSE], ("paused", 0.5)),
])
def test_a_book_goes_on_after_every_command_but_pause_and_stop(tmp_path, lag, commands, after):
    room = Room(tmp_path, lag, playing="book")
    room.wake(1)
    for c in commands:
        room.say(**c)
        room.clock.wait(0.4)
    room.end(30)
    assert room.player.now == after
    assert not room.file.exists()


def test_a_wake_right_after_a_volume_command_goes_back_to_the_new_volume(tmp_path):
    room = Room(tmp_path, playing="artist")
    room.say(**SET)
    room.clock.wait(0.5)  # 40 percent is still reported
    room.wake(3)
    room.end()
    assert room.player.now == ("playing", 0.25)


def test_several_volumes_within_the_lag_are_all_known_as_ours(tmp_path):
    room = Room(tmp_path, playing="artist")
    for command in (SET, LOUDER):
        room.say(**command)
        room.clock.wait(0.3)
    room.wake(1)  # at its end the first of the three is still reported
    room.end(30)
    assert room.player.now == ("playing", 0.35)


def test_what_is_playing_is_not_paused_only_because_somebody_speaks(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    assert "is playing" in room.say("now_playing")
    room.say("pause")
    room.clock.wait(3)
    assert "is paused" in room.say("now_playing")


# -- decision 3: look before restoring
@pytest.mark.parametrize("playing", ["book", "artist"])
@pytest.mark.parametrize("other", [{"source": "TV"}, {"source": "Line-in"}, {"app_name": "HDMI 1"}])
def test_a_speaker_that_went_to_another_input_only_gets_its_volume_back(tmp_path, playing, other):
    room = Room(tmp_path, playing=playing)
    room.wake(3)
    room.player.change(state="playing", **other)
    room.clock.wait(3)
    room.player.sent.clear()
    room.end(30)
    assert room.player.sent == ([] if playing == "book" else ["volume_set 0.4"])
    assert not room.file.exists()


def test_a_volume_set_by_hand_on_the_other_input_stays(tmp_path):
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.player.change(source="TV", volume_level=0.12)
    room.clock.wait(3)
    room.end(30)
    assert room.player.now[1] == 0.12


def test_nothing_starts_again_when_another_app_or_track_took_the_speaker(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.player.change(state="paused", media_content_id="spotify:track:other")
    room.clock.wait(3)
    room.player.sent.clear()
    room.end(30)
    assert room.player.sent == []
    room = Room(tmp_path, playing="artist")
    room.player.change(app_name="music assistant")
    room.clock.wait(3)
    room.wake(3)
    room.player.change(app_name="spotify")
    room.clock.wait(3)
    room.player.sent.clear()
    room.end(30)
    assert room.player.sent == ["volume_set 0.4"]


@pytest.mark.parametrize("by_hand", [0.2, 0.05, 0.8])
def test_a_volume_set_by_hand_meanwhile_stays_and_counts_for_louder(tmp_path, by_hand):
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.player.change(volume_level=by_hand)
    room.clock.wait(3)
    room.end(30)
    assert room.player.now == ("playing", by_hand)
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.player.change(volume_level=0.2)
    room.clock.wait(3)
    room.say(**LOUDER)
    room.end(30)
    assert room.player.now == ("playing", 0.3)


@pytest.mark.parametrize("steps", [lambda v: int(v * 100) / 100, lambda v: round(v, 2), lambda v: round(v * 30) / 30],
                         ids=["cuts to percents", "rounds to percents", "30 steps"])
def test_a_speaker_with_steps_goes_back_from_every_volume(tmp_path, steps):
    for percent in range(8, 71):
        room = Room(tmp_path, playing="artist")
        room.player.steps = steps
        room.player.change(volume_level=steps(percent / 100))
        room.clock.wait(3)
        before = room.player.now[1]
        for _ in range(3):
            room.wake(3)
            assert room.player.now[1] < before
            room.end(3)
        assert abs(room.player.now[1] - before) <= 0.011, percent  # cutting may cost one percent, once


@pytest.mark.parametrize("when", ["before_done", "while_sent"])
@pytest.mark.parametrize(("playing", "ask", "after"), [
    ("book", {"action": "stop"}, ("idle", 0.4)), ("book", {"action": "pause"}, ("paused", 0.4)),
    ("book", {"action": "volume", "level": 25}, ("playing", 0.25)), ("book", {"action": "next"}, ("playing", 0.4)),
    ("book", {"action": "previous"}, ("playing", 0.4)),
    ("artist", {"action": "volume", "level": 25}, ("playing", 0.25)), ("artist", {"action": "next"}, ("playing", 0.4)),
    ("artist", {"action": "previous"}, ("playing", 0.4)), ("artist", {"action": "stop"}, ("idle", 0.4)),
    ("artist", {"action": "pause"}, ("paused", 0.4))])
def test_what_a_person_asks_while_the_restore_is_under_way_counts(tmp_path, when, playing, ask, after):
    """Theirs is carried out just before the restore, or just after it."""
    room = Room(tmp_path, playing=playing)
    room.wake(3)

    def crossing() -> None:
        setattr(room.player, when, lambda: None)
        room.say(**ask)

    setattr(room.player, when, crossing)
    room.end(30)
    assert room.player.now == after
    for _ in range(2):  # and the wakes after it take nothing else for the real volume
        room.wake(3)
        room.end(30)
    assert room.player.now == after


def test_music_started_on_a_speaker_that_was_off_at_the_restore_is_not_left_quiet(tmp_path):
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.player.real["attributes"].pop("volume_level")
    room.player.change(state="off")
    room.clock.wait(3)
    room.end(60)
    room.player.change(state="idle", volume_level=0.1)  # on again, as it was left
    room.clock.wait(3)
    room.say("play", kind="music", query="One", media_type="artist")
    room.clock.wait(30)
    assert room.player.now == ("playing", 0.4)


# -- decision 4: failures
ANSWERS = (HaError("timed out", unsure=True), HaError("500", status=500), ConnectionResetError(), http.client.IncompleteRead(b""),
           json.JSONDecodeError("x", "", 0))


@pytest.mark.parametrize("body", [b"<html>", b"", b'{"a"', http.client.IncompleteRead(b""), ConnectionResetError()])
def test_an_answer_that_is_cut_off_or_no_json_means_that_it_may_have_been_done(monkeypatch, body):
    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, *_):
            if isinstance(body, Exception):
                raise body
            return body

    monkeypatch.setattr(ha_module, "no_redirect_open", lambda *_a, **_k: Answer())
    client = HaClient(token="t", url="http://ha.example:8123", dry_run=False)
    with pytest.raises(HaError) as sent:
        client.media_call("media_player/media_pause", BAR)
    assert sent.value.unsure
    with pytest.raises(HaError) as read:
        client.state(BAR)
    assert not read.value.unsure


@pytest.mark.parametrize(("playing", "before"), [("book", "media_play"), ("artist", "volume_set 0.4")])
def test_a_failed_restore_is_tried_again_after_1_3_and_10_seconds_and_at_the_next_start(tmp_path, playing, before):
    room = Room(tmp_path, playing=playing)
    room.wake(3)
    room.player.sent.clear()
    room.player.fail = [DOWN] * 5
    room.end()
    tried = [len(room.player.sent)]
    for wait in (0.9, 0.2, 2.8, 0.2, 9.7, 0.3, 300):
        room.clock.wait(wait)
        tried.append(len(room.player.sent))
    assert tried == [1, 1, 2, 2, 3, 3, 4, 4]
    assert set(room.player.sent) == {before} and room.file.exists()
    room.start()
    room.tool.restore_stale()  # the fifth failure: Home Assistant is still starting
    assert room.file.exists()
    room.clock.wait(1.1)
    assert room.player.now == ("playing", 0.4) and not room.file.exists()


def test_an_unavailable_speaker_is_put_back_when_it_returns(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.player.change(state="unavailable")
    room.clock.wait(2)
    room.end(0.5)
    assert room.file.exists()
    room.player.change(state="paused")
    room.clock.wait(4)
    assert room.player.now[0] == "playing" and not room.file.exists()


@pytest.mark.parametrize("playing", ["book", "artist"])
def test_a_wake_before_the_next_try_keeps_it_quiet_and_goes_back_to_the_first_volume(tmp_path, playing):
    room = Room(tmp_path, playing=playing)
    room.wake(3)
    quiet = room.player.now
    room.player.fail = [DOWN]
    room.end(0.5)
    room.wake(8)
    assert room.player.now == quiet  # the retry did not come in between
    room.end()
    assert room.player.now == ("playing", 0.4)


@pytest.mark.parametrize("playing", ["book", "artist"])
@pytest.mark.parametrize("answer", ANSWERS, ids=lambda e: type(e).__name__ + str(getattr(e, "status", "")))
def test_a_quieting_that_was_carried_out_but_answered_with_an_error_is_undone(tmp_path, playing, answer):
    room = Room(tmp_path, playing=playing)
    room.player.lost = answer
    room.wake(3)
    assert room.player.now != ("playing", 0.4) and room.file.exists()
    room.end()
    assert room.player.now == ("playing", 0.4) and not room.file.exists()


@pytest.mark.parametrize("answer", ANSWERS, ids=lambda e: type(e).__name__ + str(getattr(e, "status", "")))
def test_no_answer_ends_the_tries_to_restore(tmp_path, answer):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.player.fail = [answer] * 3
    room.end(5)
    assert room.file.exists()
    room.clock.wait(10)
    assert room.player.now[0] == "playing" and not room.file.exists()


@pytest.mark.parametrize("playing", ["book", "artist"])
def test_a_quieting_that_failed_leaves_nothing_behind(tmp_path, playing):
    room = Room(tmp_path, playing=playing)
    room.player.fail = [DOWN]
    room.wake(3)
    room.end(30)
    assert room.player.now == ("playing", 0.4) and len(room.player.sent) == 1
    assert not room.file.exists()


def test_a_speaker_that_does_not_exist_any_more_is_not_tried_again(tmp_path):
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.player.sent.clear()
    room.player.fail = [HaError("gone", status=404)] * 9
    room.end(600)
    assert len(room.player.sent) == 1 and not room.file.exists()


@pytest.mark.parametrize("restart", [False, True])
def test_a_book_is_not_started_again_long_after_but_the_volume_goes_back(tmp_path, restart):
    for playing, after in (("book", ("paused", 0.4)), ("artist", ("playing", 0.4))):
        room = Room(tmp_path / playing, playing=playing)
        room.wake(3)
        state = room.player.now[0]
        room.player.change(state="unavailable")
        room.clock.wait(3)
        room.end(60)  # every try fails
        room.player.change(state=state)
        room.clock.wait(8 * 3600)
        if restart:
            room.start()
            room.tool.restore_stale()
        room.wake(3)  # an unrelated request
        room.end(30)
        assert room.player.now == after and not room.file.exists()


def test_a_book_goes_on_within_ten_minutes(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.player.change(state="unavailable")
    room.clock.wait(3)
    room.end(60)
    room.player.change(state="paused")
    room.clock.wait(500)
    room.wake(3)
    room.end(30)
    assert room.player.now[0] == "playing"


def test_a_pause_asked_for_whose_answer_never_came_is_not_undone(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.player.lost = HaError("timed out", unsure=True)
    room.say("pause")
    room.end(30)
    assert room.player.now[0] == "paused"


def test_the_core_ended_while_it_was_quiet_and_the_next_start_puts_it_back(tmp_path):
    room = Room(tmp_path, playing="artist")
    room.wake(3)
    room.tool.close_timers()
    room.clock.wait(600)
    assert room.player.now[1] == 0.1
    assert set(json.loads(room.file.read_text())) == {BAR}
    room.start()
    room.tool.restore_stale()
    assert room.player.now == ("playing", 0.4) and not room.file.exists()


# -- decision 5: signs of life
def test_twenty_seconds_of_nothing_restore_but_a_turn_and_a_long_reply_do_not(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(QUIET_TIMEOUT_S - 1)
    room.tool.heard_from("c", "speech")
    room.clock.wait(30)
    assert room.player.now[0] == "paused"
    room.tool.turn("b", ["b", "c"])  # the voice was somebody's with a connection of their own
    room.tool.heard_from("c", "followup")
    room.clock.wait(60)
    room.tool.heard_from("c", "speaking")
    room.tool.turn("b")
    room.clock.wait(30)
    assert room.player.now[0] == "paused"
    room.tool.heard_from("c", "followup")
    room.clock.wait(QUIET_TIMEOUT_S - 1)
    assert room.player.now[0] == "paused"
    room.wake(QUIET_TIMEOUT_S - 1)  # it listens again: one more sign of life
    assert room.player.now[0] == "paused"
    room.clock.wait(1)
    assert room.player.now[0] == "playing"


def test_a_turn_whose_connection_was_lost_holds_nothing(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake()
    room.tool.turn("b", ["b", "c"])
    room.tool.disconnect("b")
    room.clock.wait(QUIET_TIMEOUT_S)
    assert room.player.now[0] == "playing"


# -- what was asked for while it was quiet, and what a bare "stop" is about
@pytest.mark.parametrize(("playing", "command", "loud", "quiet"), [
    ("artist", LOUDER, ("playing", 0.5), ("playing", 0.12)), ("artist", NEW, ("playing", 0.1), ("playing", 0.1)),
    ("book", RESUME, ("playing", 0.4), ("paused", 0.4)), ("book", NEW, ("playing", 0.4), ("playing", 0.1)),
    ("book", PAUSE, ("paused", 0.4), ("paused", 0.4)),
])
def test_what_is_loud_again_after_a_command_goes_quiet_when_somebody_speaks_on(tmp_path, playing, command, loud, quiet):
    room = Room(tmp_path, playing=playing)
    room.quiet_for_speech()
    room.wake(1)
    room.say(**command)
    room.clock.wait(3)
    assert room.player.now == loud
    room.tool.start_listening("c", "den", "speech")
    room.clock.wait(3)
    assert room.player.now == quiet
    room.end(30)
    assert room.player.now == (loud[0], 0.5 if command is LOUDER else 0.4)


@pytest.mark.parametrize(("playing", "ask"), [("artist", {"kind": "audiobook", "item_id": "b1"}), ("book", {"kind": "music", "query": "One", "media_type": "artist"})])
def test_what_was_just_asked_for_is_loud_at_once_also_while_the_microphone_stays_open(tmp_path, playing, ask):
    room = Room(tmp_path, playing=playing)
    room.wake(3)
    room.say("play", **ask)
    room.clock.wait(3)
    assert room.player.now == ("playing", 0.4)
    room.tool.heard_from("c", "followup")
    room.clock.wait(3)
    room.end(30)
    assert room.player.now == ("playing", 0.4)


@pytest.mark.parametrize("playing", ["artist", "book"])
def test_what_sounds_like_speech_changes_nothing_by_itself(tmp_path, playing):
    """The first notes of a song can be taken for a person: that must not turn it down."""
    room = Room(tmp_path, playing=playing)
    room.tool.start_listening("c", "den", "speech")
    room.clock.wait(3)
    assert room.player.now == ("playing", 0.4) and room.player.sent == []
    room.wake(3)  # called by its name it does, and speech then keeps it so
    quiet = room.player.now
    assert quiet != ("playing", 0.4)
    room.tool.start_listening("c", "den", "speech")
    room.clock.wait(3)
    assert room.player.now == quiet
    room.end(3)
    assert room.player.now == ("playing", 0.4)


@pytest.mark.parametrize("when", ["before_done", "while_sent"])
def test_a_new_book_asked_for_while_the_pause_is_under_way_plays(tmp_path, when):
    room = Room(tmp_path, playing="book")

    def new_book() -> None:
        setattr(room.player, when, lambda: None)
        room.say("play", kind="audiobook", item_id="b2")

    setattr(room.player, when, new_book)
    room.wake(3)
    assert room.player.now[0] == "playing"
    room.end(30)
    assert room.player.now[0] == "playing"


@pytest.mark.parametrize("when", ["before_done", "while_sent"])
def test_a_volume_asked_for_while_the_quieting_is_under_way_counts(tmp_path, when):
    room = Room(tmp_path, playing="artist")
    room.quiet_for_speech()

    def louder() -> None:
        setattr(room.player, when, lambda: None)
        room.say(**LOUDER)

    setattr(room.player, when, louder)
    room.wake(0.5)
    assert room.player.now == ("playing", 0.5)
    room.tool.start_listening("c", "den", "speech")  # it is known to be loud, whatever is still reported
    assert room.player.now == ("playing", 0.12)
    room.end(30)
    assert room.player.now == ("playing", 0.5)


def test_a_listener_that_moves_to_another_room_gives_the_first_speaker_back(tmp_path):
    room = Room(tmp_path, playing="book")
    room.wake(3)
    room.tool.start_listening("c", "hall", "wake")
    assert room.player.now[0] == "playing"


@pytest.mark.parametrize("playing", ["book", "artist"])
def test_a_bare_stop_is_about_what_plays_or_is_quiet_here(tmp_path, playing):
    room = Room(tmp_path)
    told: list[bool] = []
    room.tool.on_change = lambda: told.append(True)
    assert room.tool.stop_here("den") is None
    room = Room(tmp_path, playing=playing)
    assert room.tool.stop_here("hall") is None and room.tool.stop_here(None) is None
    room.wake(3)
    room.say("now_playing")  # another look, at a speaker that is quiet by now
    room.tool.on_change = lambda: told.append(True)
    call = room.tool.stop_here("den")
    assert call == {"action": "stop", "room": "den"}
    room.tool.run(call)
    assert room.tool.stop_here("den") is None and told == [True]
    room.end(30)
    assert room.player.now == ("idle", 0.4)


@pytest.mark.parametrize("change", [{"state": "idle"}, {"state": "paused"}, {"source": "TV"}])
def test_a_bare_stop_is_not_about_what_ended_or_was_taken_over(tmp_path, change):
    room = Room(tmp_path, playing="artist")
    room.player.change(**change)
    room.clock.wait(60)
    room.wake()  # looks at the speaker
    assert room.tool.stop_here("den") is None


# -- decision 6: only what we started
@pytest.mark.parametrize("kind", ["track", "artist", "album", "playlist"])
def test_our_music_is_still_ours_hours_later_and_on_its_next_track(tmp_path, kind):
    room = Room(tmp_path, playing=kind)
    if kind != "track":
        room.clock.wait(7200)
        room.player.change(media_title="Two", media_content_id="x://track/2")  # its context is new each time
    room.clock.wait(7200)
    room.wake()
    assert room.player.now[1] == 0.1


OTHER = {"media_title": "Other", "media_content_id": "x://track/other"}


@pytest.mark.parametrize(("kind", "steps"), [
    ("track", [OTHER]),
    ("artist", [{**OTHER, "media_artist": "Other"}]),
    ("album", [{**OTHER, "media_album_name": "Other"}]),
    ("playlist", [{**OTHER, "media_playlist": "Other"}]),
    ("playlist", [{"state": "idle"}, {**OTHER, "state": "playing"}]),  # it stopped in between
    ("playlist", [{"state": "paused"}, {**OTHER, "state": "playing"}]),
    ("playlist", [{**OTHER, "user": "somebody"}]),  # somebody else's command
    ("playlist", [{"app_name": "music assistant"}, None, {**OTHER, "app_name": "spotify"}]),
    ("playlist", [{"active_queue": "ours"}, None, {**OTHER, "active_queue": "theirs"}]),
])
def test_music_that_somebody_else_started_is_not_touched(tmp_path, kind, steps):
    room = Room(tmp_path, playing=kind)
    for step in steps:
        if step is None:
            room.say("now_playing")  # any look at the speaker learns where ours plays from
        else:
            room.player.change(**step)
        room.clock.wait(60)
    room.wake(3)
    room.end(30)
    assert room.player.sent == []
    room.say(**LOUDER)  # their volume, by voice: that does not make the music ours
    room.clock.wait(3)
    room.wake(3)
    room.end(30)
    assert room.player.sent == ["volume_set 0.5"]
