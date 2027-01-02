"""Reading the owner's books: what the books skill offers, and what the speaker tool does with a book that is being read.

Made-up titles, authors and accounts only.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from onmysayso_books.place import PlaceError
from onmysayso_books.sources import UnreadableBook
from onmysayso_books.account import AccountShelf
from onmysayso_books.shelf import EbookShelf
from onmysayso_books.sources import FolderSource, Library
from onmysayso_tools.books_player import AccountBookPlayer
from onmysayso_tools.books_skill import BOOKS_FORM, BookSummary, run_books
from onmysayso_tools.form import Ask, Executed, FormStore, HandOn
from onmysayso_tools.media import REFUSED_BOOK

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_books_skill import FakeBooksHost, _turn_call
from test_satellite_media import AnsweringTool, FakeHA, FakeSynth, RecordingCaller, _cfg, _write_epub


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


@pytest.mark.parametrize(("error", "said"), [(PlaceError("down"), "couldn't reach"), (UnreadableBook("that book is gone"), "that book is gone")])
def test_a_book_that_cannot_be_had_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, said: str) -> None:
    tool, caller, _shelf, book_id = _reading(tmp_path)

    def broken(*_a: object, **_k: object) -> None:
        raise error

    monkeypatch.setattr(tool.account_books.library, "open", broken)
    status = AccountBookPlayer(tool, caller.target).start(BookSummary(book_id, "Harbor Signal"))
    assert not status.playing and said in (status.problem or "")
    tool.account_books._writer.shutdown()  # its thread, which the raised error would keep alive
