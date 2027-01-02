"""Reading the owner's books: what the books skill offers, and what the speaker tool does with a book that is being read.

Made-up titles, authors and accounts only.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from onmysayso_books.place import PlaceError
from onmysayso_books.sources import UnreadableBook
from onmysayso_books.account import AccountShelf, Found
from onmysayso_books.shelf import EbookShelf
from onmysayso_tools.audiobookshelf import AbsBook
from onmysayso_books.sources import FolderSource, Library
from onmysayso_tools.books_player import AccountBookPlayer
from onmysayso_tools.books_skill import BOOKS_FORM, BookSummary, run_books
from onmysayso_tools.form import Ask, Executed, FormStore, HandOn
from onmysayso_tools.media import REFUSED_BOOK, ConfirmAsk, MediaTool
from onmysayso_tools.spotify import Found as Found_

from tests.test_books_skill import FakeBooksHost, _turn_call
from tests.test_satellite_media import AnsweringTool, FakeHA, FakeSynth, RecordingCaller, _cfg, _write_epub


def _say(text: str, host: FakeBooksHost, store: FormStore) -> object:
    assert BOOKS_FORM.run_turn is not None
    return BOOKS_FORM.run_turn(_turn_call(text, host, store=store))


def _started(host: FakeBooksHost) -> list[object]:
    return [call for call in host.player.calls if call[0] == "start"]


def test_the_one_book_being_read_by_that_name_is_started_and_named() -> None:
    host = FakeBooksHost([BookSummary("1", "The Salt Almanac", "C. Compass", pct=20.0)])
    out = _say("read me The Salt Almanac", host, FormStore())
    assert isinstance(out, Executed) and out.spoken.startswith("Reading The Salt Almanac by C. Compass")
    assert _started(host) == [("start", "1")]


@pytest.mark.parametrize("yes", ["yes", "yes please", "sure", "go ahead", "okay"])
def test_a_book_never_started_is_asked_about_first(yes: str) -> None:
    host, store = FakeBooksHost([BookSummary("1", "The Salt Almanac", "C. Compass")]), FormStore()
    ask = _say("read me The Salt Almanac", host, store)
    assert isinstance(ask, Ask) and "haven't started" in ask.question and _started(host) == []
    out = _say(yes, host, store)
    assert isinstance(out, Executed) and out.spoken.startswith("Reading The Salt Almanac"), out
    assert _started(host) == [("start", "1")]


def test_no_starts_nothing() -> None:
    host, store = FakeBooksHost([BookSummary("1", "The Salt Almanac")]), FormStore()
    _say("read me The Salt Almanac", host, store)
    out = _say("no", host, store)
    assert isinstance(out, Executed) and "nothing started" in out.spoken and _started(host) == []


def test_only_a_resembling_name_is_asked_about_even_when_being_read() -> None:
    host = FakeBooksHost([BookSummary("1", "The Salt Almanac", pct=20.0)])
    ask = _say("read me salt", host, FormStore())
    assert isinstance(ask, Ask) and "Did you mean The Salt Almanac" in ask.question and _started(host) == []


def test_several_are_listed_with_the_one_in_progress_first() -> None:
    host = FakeBooksHost([BookSummary("1", "Tide Tables"), BookSummary("2", "Tide Pools", pct=5.0)])
    ask = _say("read me tide", host, FormStore())
    assert isinstance(ask, Ask) and ask.question.index("Tide Pools") < ask.question.index("Tide Tables")


def test_a_finished_book_is_started_again_only_after_saying_the_place_moves() -> None:
    restarted: list[bool] = []
    host, store = FakeBooksHost([BookSummary("1", "The Salt Almanac", pct=100.0, finished=True)]), FormStore()
    ask = _say("read me The Salt Almanac", host, store)
    assert isinstance(ask, Ask) and "saved place would move back" in ask.question and _started(host) == []
    start = host.player.start

    def recording(book: BookSummary, *, rewind_s: float = 0.0, restart: bool = False) -> object:
        restarted.append(restart)
        return start(book)

    host.player.start = recording  # type: ignore[method-assign, assignment]
    _say("yes", host, store)
    assert restarted == [True]


class _Away(FakeBooksHost):
    def unreachable(self) -> tuple[str, ...]:
        return ("Booklore",)


@pytest.mark.parametrize("said", ["read me The Salt Almanac", "read me my book", "continue reading my book"])
def test_with_a_source_away_nothing_is_started_unasked(said: str) -> None:
    host = _Away([BookSummary("1", "The Salt Almanac", pct=20.0, last_read_at=5.0)])
    ask = _say(said, host, FormStore())
    assert isinstance(ask, Ask) and "couldn't reach Booklore" in ask.question, ask
    assert _started(host) == []


def test_a_name_nobody_has_is_said_so_and_nothing_else_is_picked() -> None:
    host = FakeBooksHost([BookSummary("1", "The Salt Almanac", pct=20.0)])
    out = _say("read me the book Paper Moon", host, FormStore())
    assert isinstance(out, Executed) and out.spoken == "I couldn't find a book called Paper Moon."
    assert isinstance(_say("read me the shopping list", host, FormStore()), HandOn) and _started(host) == []


def test_anybody_may_stop_a_book_and_is_told_nothing_about_it() -> None:
    host = FakeBooksHost([BookSummary("1", "The Salt Almanac", pct=20.0)])
    _say("read me The Salt Almanac", host, FormStore())
    host.speaker_profile, host.speaker_child = "child", True
    out = _say("stop reading", host, FormStore())
    assert isinstance(out, Executed) and out.spoken == "Stopped." and host.player.current is not None
    assert host.player.current.playing is False
    assert run_books({"action": "read_current"}, host).reason == "child"


# ------------------------------------------------------------------ the speaker tool


def _reading(tmp_path: Path) -> tuple[AnsweringTool, RecordingCaller, EbookShelf, str]:
    folder = tmp_path / "ebooks"
    folder.mkdir()
    _write_epub(folder / "a.epub", title="Harbor Signal", chapters=("First Crossing", "Second Crossing", "Third Crossing"))
    shelf = EbookShelf(folder, progress_path=tmp_path / "places.json")
    library = Library([FolderSource(shelf)])
    tool = AnsweringTool(FakeHA(), _cfg(audiobooks=False))
    tool.account_books = AccountShelf(library, synth_factory=FakeSynth)
    caller = RecordingCaller()
    book_id = library.books()[0].book_id

    def send(msg: object) -> None:
        caller.played.append(msg)  # type: ignore[arg-type]
        tool.on_stream_state(caller.target.session_id, msg.stream_id, "playing", position_s=0.0)  # type: ignore[attr-defined]

    caller.target = replace(caller.target, send_play=send)
    return tool, caller, shelf, book_id


def _saved(shelf: EbookShelf) -> tuple[int, int]:
    place = shelf.get_progress(shelf.list_books()[0].item_id)
    return place.get("chapter_index", 0), place.get("sentence_index", 0)


def _hear_to_the_end(tool: AnsweringTool, caller: RecordingCaller) -> None:
    sent = caller.played[-1]
    opened = tool.streams.open(sent.url.removeprefix("/stream/"))
    assert opened is not None
    seconds = (len(b"".join(opened[1].iter_chunks())) - 44) / (2 * 24000)
    tool.on_stream_state(caller.target.session_id, sent.stream_id, "ended", position_s=seconds)


def test_chapters_follow_each_other_and_the_last_one_leaves_the_place_at_the_end(tmp_path: Path) -> None:
    tool, caller, shelf, book_id = _reading(tmp_path)
    player = AccountBookPlayer(tool, caller.target)
    assert player.start(BookSummary(book_id, "Harbor Signal", "M. Verne")).playing
    for chapter in (1, 2):
        _hear_to_the_end(tool, caller)
        tool.account_books.flush()
        assert _saved(shelf)[0] == chapter
    _hear_to_the_end(tool, caller)
    tool.account_books.flush()
    (book,) = FolderSource(shelf).books()
    assert _saved(shelf)[0] == 2 and book.finished and len(caller.played) == 3


def test_going_back_reads_from_earlier_and_leaves_the_saved_place(tmp_path: Path) -> None:
    tool, caller, shelf, book_id = _reading(tmp_path)
    shelf.save_progress(shelf.list_books()[0].item_id, chapter_index=1, sentence_index=1)
    player = AccountBookPlayer(tool, caller.target)
    assert player.start(BookSummary(book_id, "Harbor Signal")).playing
    assert player.rewind(30.0) is not None and "chapter 1 of 3" in caller.played[-1].title
    tool.on_stream_state(caller.target.session_id, caller.played[-1].stream_id, "paused", position_s=0.5)
    tool.account_books.flush()
    assert _saved(shelf) == (1, 1)


def test_a_device_that_goes_away_has_its_last_heard_place_written_at_once(tmp_path: Path) -> None:
    tool, caller, _shelf, book_id = _reading(tmp_path)
    AccountBookPlayer(tool, caller.target).start(BookSummary(book_id, "Harbor Signal"))
    sent = caller.played[-1]
    opened = tool.streams.open(sent.url.removeprefix("/stream/"))
    assert opened is not None
    b"".join(opened[1].iter_chunks())
    saves: list[tuple[tuple[int, int], bool]] = []
    tool.account_books._books_open[book_id].mark.save = (  # type: ignore[method-assign]
        lambda place, *, final=False, finished=False: saves.append((place, final)))
    tool.on_stream_state(caller.target.session_id, sent.stream_id, "playing", position_s=60.0)
    tool.disconnect_caller(caller.target.session_id)
    tool.account_books.flush()
    (heard, periodic), (kept, at_once) = saves
    assert heard == kept > (0, 0) and not periodic and at_once


@pytest.mark.parametrize("action", ["resume", "next", "previous"])
def test_somebody_who_may_not_hear_the_books_cannot_go_on_with_one(tmp_path: Path, action: str) -> None:
    tool, caller, _shelf, book_id = _reading(tmp_path)
    AccountBookPlayer(tool, caller.target).start(BookSummary(book_id, "Harbor Signal"))
    args = {"action": action, "room": "here"}
    out = tool.run(args, room_hint="!call:example.org", may_play_audiobooks=True, caller=caller.target)
    assert out == REFUSED_BOOK and len(caller.played) == 1 and caller.controls == []
    allowed = tool.run(args, room_hint="!call:example.org", may_play_audiobooks=True, may_hear_owner=True,
                       caller=caller.target)
    assert allowed != REFUSED_BOOK


def test_what_is_playing_names_the_book_only_to_who_may_hear_it(tmp_path: Path) -> None:
    tool, caller, _shelf, book_id = _reading(tmp_path)
    AccountBookPlayer(tool, caller.target).start(BookSummary(book_id, "Harbor Signal"))
    args = {"action": "now_playing", "room": "here"}
    assert "Harbor" not in tool.run(args, room_hint="!call:example.org", caller=caller.target)
    assert "Harbor Signal" in tool.run(args, room_hint="!call:example.org", may_hear_owner=True, caller=caller.target)


@pytest.mark.parametrize(("error", "said"), [(PlaceError("down"), "couldn't reach"), (UnreadableBook("that book is gone"), "that book is gone"),
                                              (RuntimeError("boom"), "couldn't open")])
def test_a_book_that_cannot_be_had_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, said: str) -> None:
    tool, caller, _shelf, book_id = _reading(tmp_path)

    def broken(*_a: object, **_k: object) -> None:
        raise error

    monkeypatch.setattr(tool.account_books.library, "open", broken)
    status = AccountBookPlayer(tool, caller.target).start(BookSummary(book_id, "Harbor Signal"))
    assert not status.playing and said in (status.problem or "")
    tool.account_books._writer.shutdown()  # its thread, which the raised error would keep alive


# ------------------------------------------------------------------ a book that is also an audiobook


class AudioShelf:
    """One audiobook, of the same name as the book in the folder. ``heard``: (percent, when), None for never started."""

    def __init__(self, heard: tuple[float, float] | None) -> None:
        self.heard = heard

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        return [AbsBook("li_1", "Harbor Signal", "M. Verne")]

    def progress(self, item_id: str) -> tuple[float, float] | None:
        return self.heard


def _both(tmp_path: Path, *, heard: tuple[float, float] | None, read: bool = True) -> tuple[MediaTool, RecordingCaller, str]:
    tool, caller, shelf, book_id = _reading(tmp_path)
    if read:
        shelf.save_progress("eb-" + book_id.removeprefix("dir-"), chapter_index=1, sentence_index=0, total_chapters=2, pct=40.0)
    tool.config = replace(tool.config, audiobooks=True)
    tool.abs = AudioShelf(heard)  # type: ignore[assignment]
    return tool, caller, book_id


def _ask_for(tool: MediaTool, caller: RecordingCaller, said: str, **args: object) -> object:
    return tool.run({"action": "play", "query": "Harbor Signal", **args}, said=said, caller=caller.target,
                    room_hint=caller.target.room, may_play_audiobooks=True, may_hear_owner=True)


def _agreed(tool: MediaTool, caller: RecordingCaller, ask: ConfirmAsk) -> object:
    return tool.run(ask.confirm[1], caller=caller.target, may_play_audiobooks=True, may_hear_owner=True)


def test_read_me_is_the_book_and_the_audiobook_is_the_audiobook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool, caller, book_id = _both(tmp_path, heard=(12.0, time.time()))
    played: list[str] = []
    monkeypatch.setattr(tool, "_start_book", lambda item_id, *_a, **_k: played.append(item_id) or "audio")
    _ask_for(tool, caller, "read me Harbor Signal")
    assert [s.url.startswith("/stream/") for s in caller.played] == [True] and played == []
    assert tool.account_books.get(book_id) is not None
    _ask_for(tool, caller, "play the audiobook of Harbor Signal")
    assert played == ["li_1"] and len(caller.played) == 1


def test_with_both_the_one_used_last_is_offered_and_both_places_are_said(tmp_path: Path) -> None:
    tool, caller, book_id = _both(tmp_path, heard=(12.0, time.time() - 30 * 86400))
    ask = _ask_for(tool, caller, "play Harbor Signal")
    assert isinstance(ask, ConfirmAsk) and caller.played == []
    assert "40 percent in the book from today" in ask and "12 percent in the audiobook from 30 days ago" in ask
    assert ask.confirm[1]["_exact"].kind == "ebook" and "go on with the book" in ask
    _agreed(tool, caller, ask)
    assert len(caller.played) == 1 and tool.account_books.get(book_id) is not None


def test_an_audiobook_listened_to_since_is_offered_instead(tmp_path: Path) -> None:
    tool, caller, _ = _both(tmp_path, heard=(12.0, time.time() + 60))
    ask = _ask_for(tool, caller, "play Harbor Signal")
    assert isinstance(ask, ConfirmAsk) and ask.confirm[1]["_exact"].kind == "audiobook" and "go on with the audiobook" in ask


def test_with_neither_started_it_is_only_asked_which(tmp_path: Path) -> None:
    tool, caller, _ = _both(tmp_path, heard=None, read=False)
    out = _ask_for(tool, caller, "play Harbor Signal")
    assert not isinstance(out, ConfirmAsk) and "Which would you like" in str(out) and caller.played == []


def test_the_owners_book_is_not_looked_up_for_anybody_else_or_started_unasked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool, caller, _ = _both(tmp_path, heard=(12.0, time.time()), read=False)
    ask = _ask_for(tool, caller, "read me Harbor Signal")
    assert isinstance(ask, ConfirmAsk) and "haven't started" in ask and caller.played == []
    refused = tool.run(ask.confirm[1], caller=caller.target, may_play_audiobooks=True, may_hear_owner=False)
    assert refused == REFUSED_BOOK and caller.played == []
    played: list[str] = []
    monkeypatch.setattr(tool, "_start_book", lambda item_id, *_a, **_k: played.append(item_id) or "audio")
    tool.run({"action": "play", "query": "Harbor Signal"}, said="read me Harbor Signal", caller=caller.target,
             may_play_audiobooks=True, may_hear_owner=False)
    assert played == ["li_1"] and caller.played == []  # the household's audiobook, and no book of the owner's


@pytest.mark.parametrize("said", ["Heaven and Earth Grocery Store", "the heaven and earth grocery store"])
def test_and_is_the_sign_in_a_title_so_one_clear_book_starts(said: str, monkeypatch: pytest.MonkeyPatch) -> None:
    book = BookSummary("1", "The Heaven & Earth Grocery Store: A Novel", pct=10.0)
    host = FakeBooksHost([book])
    monkeypatch.setattr(host, "find", lambda _q: [book])  # what the library found; how sure that is, is asked here
    out = _say(f"read me {said}", host, FormStore())
    assert isinstance(out, Executed) and _started(host) == [("start", "1")], out


def test_and_finds_the_sign_for_the_speaker_tool_too(tmp_path: Path) -> None:
    tool, caller, _shelf, _ = _reading(tmp_path)
    tool.account_books.search = lambda _q, **_k: [Found("dir-1", "Salt & Tide", "X", started=True)]  # type: ignore[method-assign]
    assert tool._owners_called("salt and tide", "", loose=False).item_id == "dir-1"
    assert tool._owners_called("and tide", "", loose=True).item_id == "dir-1"


# ------------------------------------------------------------------ a plain "play X", and what stays private


class Spy(FolderSource):
    """A source that says when it is asked and when a file is fetched."""

    def __init__(self, shelf: EbookShelf) -> None:
        super().__init__(shelf)
        self.did: list[str] = []

    def books(self) -> list[object]:  # type: ignore[override]
        self.did.append("list")
        return super().books()  # type: ignore[return-value]

    def fetch(self, book_id: str) -> Path:
        self.did.append("fetch")
        return super().fetch(book_id)


class NoPlaces:
    name = "KOReader sync"

    def known_places(self) -> dict[str, object]:
        return {}

    def look(self, *_a: object) -> None:
        return None


def _spied(tmp_path: Path, music: bool | None) -> tuple[AnsweringTool, RecordingCaller, Spy]:
    """``music``: whether a Spotify search has the name; None for no streaming search at all."""
    tool, caller, shelf, _ = _reading(tmp_path)
    spy = Spy(shelf)
    tool.account_books = AccountShelf(Library([spy], koreader=NoPlaces()), synth_factory=FakeSynth)
    if music is not None:
        found = Found_("track", "Harbor Signal", "", ("spotify:track:1",), True)
        tool.config = replace(tool.config, music_backend="spotify")
        tool.spotify = SimpleNamespace(find=lambda *_a: found if music else None)  # type: ignore[assignment]
        tool._not_set_up = lambda: None  # type: ignore[method-assign]
        tool.stream_opener = lambda *_a: None  # type: ignore[assignment, return-value]  # this device can play music
        tool._play_music = lambda *_a, **_k: "music"  # type: ignore[method-assign]
    return tool, caller, spy


def test_a_plain_play_that_is_music_never_goes_to_the_owners_books(tmp_path: Path) -> None:
    tool, caller, spy = _spied(tmp_path, music=True)
    told: list[bool] = []
    assert tool.run({"action": "play", "query": "Harbor Signal"}, said="play harbor signal", caller=caller.target,
                    may_play_audiobooks=True, may_hear_owner=True, may_send_out=True,
                    on_owner=lambda: told.append(True)) == "music"
    assert spy.did == [] and told == []


def test_a_name_no_music_has_is_offered_from_the_owners_books_without_a_download(tmp_path: Path) -> None:
    tool, caller, spy = _spied(tmp_path, music=False)
    told: list[bool] = []
    out = tool.run({"action": "play", "query": "Harbor Signal"}, said="play harbor signal", caller=caller.target,
                   may_play_audiobooks=True, may_hear_owner=True, may_send_out=True, on_owner=lambda: told.append(True))
    assert isinstance(out, ConfirmAsk) and "as an ebook" in out and caller.played == []
    assert spy.did == ["list"] and told
    assert "fetch" not in spy.did


def test_with_the_audiobook_too_a_plain_play_asks_which_without_a_download(tmp_path: Path) -> None:
    tool, caller, spy = _spied(tmp_path, music=False)
    tool.config = replace(tool.config, audiobooks=True)
    tool.abs = AudioShelf((12.0, time.time()))  # type: ignore[assignment]
    out = tool.run({"action": "play", "query": "Harbor Signal"}, said="play harbor signal", caller=caller.target,
                   may_play_audiobooks=True, may_hear_owner=True, may_send_out=True)
    assert isinstance(out, ConfirmAsk) and "both ways" in out and "fetch" not in spy.did


@pytest.mark.parametrize("action", ["pause", "now_playing", "stop"])
def test_whatever_is_told_of_a_book_being_read_is_reported_as_the_owners(tmp_path: Path, action: str) -> None:
    tool, caller, shelf, _ = _reading(tmp_path)
    shelf.save_progress(shelf.list_books()[0].item_id, chapter_index=1, sentence_index=0, total_chapters=3, pct=33.0)
    told: list[str] = []

    def run(args: dict[str, str], said: str) -> object:
        return tool.run(args, said=said, caller=caller.target, room_hint=caller.target.room, may_play_audiobooks=True,
                        may_hear_owner=True, on_owner=lambda: told.append(said))

    run({"action": "play", "query": "Harbor Signal"}, "read me Harbor Signal")
    assert caller.played and "read me Harbor Signal" in told
    run({"action": action, "room": "here"}, action)
    assert action in told


def test_agreeing_to_the_offer_is_reported_as_the_owners_too(tmp_path: Path) -> None:
    tool, caller, _ = _both(tmp_path, heard=(12.0, time.time()), read=False)
    ask = _ask_for(tool, caller, "read me Harbor Signal")
    assert isinstance(ask, ConfirmAsk)
    told: list[bool] = []
    tool.run(ask.confirm[1], caller=caller.target, may_play_audiobooks=True, may_hear_owner=True,
             on_owner=lambda: told.append(True))
    assert told and caller.played
