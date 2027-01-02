"""The books skill as the core runs it: a fake Booklore behind ``HouseholdBrain``, turns over the websocket, no network."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_books.place import HttpResponse
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import build_household_config
from household.config import parse_config
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from test_gateway_ws import _sha, _text_of, _WSSession
from test_skill_router import FakeDecisionClient, FakeLLM

MATCHED = {"how": "voice"}
UNMATCHED = {"how": "none", "why": "not_alike"}
TITLE = "The Salt Almanac"
OLDER = "Harbour Lights"


class FakeBooklore:
    """Answers login and the book list; ``down`` refuses every connection."""

    def __init__(self, *, down: bool = False, empty: bool = False) -> None:
        self.down, self.empty = down, empty
        self.paths: list[str] = []

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> HttpResponse:
        path = "/" + url.split("/", 3)[3]
        self.paths.append(path)
        if self.down:
            raise ConnectionRefusedError("no server")
        if path.endswith("/login"):
            return HttpResponse(200, json.dumps({"accessToken": "a", "refreshToken": "r"}).encode())
        return HttpResponse(200, json.dumps([] if self.empty else [
            _book(1, OLDER, "Ada Quillfeather", "2026-01-01T10:00:00Z", web=3.0),
            _book(2, TITLE, "C. Compass", "2026-02-01T10:00:00Z", web=12.0, koreader=27.0),
        ]).encode())


def _book(book_id: int, title: str, author: str, read_at: str, *, web: float, koreader: float | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": book_id, "metadata": {"title": title, "authors": [author]}, "primaryFile": {"id": book_id, "bookType": "EPUB"},
        "lastReadTime": read_at, "epubProgress": {"cfi": "", "percentage": web},
    }
    if koreader is not None:
        out["koreaderProgress"] = {"percentage": koreader}
    return out


class _Calls(FakeLLM):
    """A model that answers its first request with several tool calls at once."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        super().__init__()
        self.calls = calls

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any) -> Any:
        self.requests.append({"messages": list(messages), "tools": []})
        if any(m.get("role") == "tool" for m in messages):
            yield ("text", "Anything else?")
            return
        yield ("calls", [{"id": f"c{n}", "name": name, "args": dict(args)} for n, (name, args) in enumerate(self.calls)])


def _turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shelf: FakeBooklore, turns: list[tuple[str, str]],
    *, tool_call: tuple[str, dict[str, Any]] | None = None, tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    voice: dict[str, str] = MATCHED, audiobooks: bool = False, playing: bool = False, paused: bool = False,
    books: dict[str, Any] | None = None,
) -> tuple[list[str], list[FakeLLM]]:
    """``turns``: (who speaks, what is said). Returns the replies and the chat models, which only a handed-on turn reaches."""
    monkeypatch.setenv("BOOKS_TEST_PW", "stub-books-value")
    monkeypatch.setenv("ABS_TEST_TOKEN", "stub-abs-value")
    raw = {
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 5.0, "time_scale": 1.0,
        "devices": [{
            "device_id": "matrix-gw", "token_sha256": _sha("gw-secret-token"), "user": None, "ceiling": "unknown", "gateway": True,
            "attested_accounts": {
                "@alice:example.org": {"person": "Alice", "ceiling": "adult"},
                "@teo:example.org": {"person": "Teo", "ceiling": "teen"},
                "@sam:example.org": {"person": "Sam", "ceiling": "child"},
                "@gus:example.org": {"person": "Gus", "ceiling": "guest"},
                "@bea:example.org": {"person": "Bea", "ceiling": "adult"},
            },
        }],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub-local", "private_capable": True},
        "hosted": {"url": "http://127.0.0.1:9", "model": "stub-hosted", "prefer": True},
        "ha": {"url": "http://127.0.0.1:9", "token": "ha-tok", "dry_run": True},
        "books": {"url": "http://127.0.0.1:9", "user": "reader", "password_env": "BOOKS_TEST_PW", **({"owner": "Alice"} if books is None else books)},
        "decisions": {"router": "gemini-decision-2", "routes": ["books"]},
    }
    if audiobooks:
        raw["media"] = {"speakers": {"kitchen": "media_player.kitchen"}, "default_room": "kitchen",
                        "audiobookshelf": {"enabled": True, "url": "http://127.0.0.1:9", "token_env": "ABS_TEST_TOKEN"}}
    none = FakeDecisionClient(scores={"books": 0.005, "none": 0.99})
    twice = Skill(name="twice", description="A skill whose answer is said as it is.", examples=("twice",), read_args=lambda _t: None,
                  run=lambda _a, _c: SkillResult(SkillStatus.OK, "Twice."), speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER,
                  direct_reply=True, changes=False, egress=False, allow_private=True, allow_guest=True, allow_child=True)
    # A private record whose answer goes back to the model to be put into words, and a skill whose answer is said as it is.
    diary = Skill(name="diary", description="A private record.", examples=("diary",), read_args=lambda _t: None,
                  run=lambda _a, _c: SkillResult(SkillStatus.OK, "zqdiary", private=True), speak=lambda r: str(r.value),
                  cap=Cap.LOCAL_ANSWER, direct_reply=False, changes=False, egress=False, allow_private=True, allow_guest=True,
                  allow_child=True)
    cfg = build_household_config(parse_config(raw), decision_client=none, skills=SkillRegistry([twice, diary]))
    brain = cfg.brain
    assert brain is not None and brain._book_shelf is not None
    brain._book_shelf["home"].sources[0].client._transport = shelf  # type: ignore[attr-defined]
    if playing:
        monkeypatch.setattr(brain._places["home"].quieter, "asked_here", lambda _room, said, **_k: {"action": "stop"} if said == "stop" else None)
    if paused:  # an audiobook of ours that is on the room's speaker and not playing
        brain._places["home"].quieter._books["media_player.kitchen"] = object()  # type: ignore[index]
    local, hosted = (_Calls(tool_calls), _Calls(tool_calls)) if tool_calls else (FakeLLM(tool_call), FakeLLM(tool_call))
    brain._local_llm, brain._hosted_llm = local, hosted  # type: ignore[assignment]
    app = create_app(cfg)
    replies: list[str] = []

    async def case() -> None:
        await brain.startup()
        try:
            async with _WSSession(app) as s:
                await s.hello("matrix-gw", "gw-secret-token", room="kitchen")
                for n, (who, text) in enumerate(turns):
                    account = f"@{who}:example.org"
                    await s.send({"type": "speaker.identify", "account": account, "method": "voice", "score": 0.9})
                    await s.recv()
                    await s.send({"type": "turn.start", "turn_id": f"t{n}", "input": "text", "speaker": {"account": account, "voice": voice}, "text": text})
                    replies.append(_text_of(await s.until("reply.done")))
        finally:
            await brain.shutdown()

    asyncio.run(case())
    return replies, [local, hosted]


def _asked(llms: list[FakeLLM]) -> str:
    return json.dumps([llm.requests for llm in llms], default=str)


def test_an_adult_is_answered_from_the_shelf_without_the_chat_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [
        ("alice", "read me my book"),
        ("alice", "where am I in my book"),
        ("alice", "how much is left in this chapter"),
        ("alice", "how much is left in the book"),
    ])
    assert all(not llm.requests for llm in llms), replies
    assert replies[0] == f"You're at 27 percent of {TITLE} by C. Compass, but I can't read it aloud here yet."
    assert replies[1] == f"You're at 27 percent of {TITLE} by C. Compass."
    assert replies[2] == f"I can't tell how much is left in this chapter. You're at 27 percent of {TITLE}."
    assert replies[3] == f"I can't tell how long is left in {TITLE}. You're at 27 percent of {TITLE}."


@pytest.mark.parametrize("who", ["teo", "sam", "gus"])
def test_nobody_but_a_grown_up_reaches_the_shelf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [(who, "read me my book"), (who, "where am I in my book")])
    assert shelf.paths == []
    assert TITLE not in " ".join(replies) and TITLE not in _asked(llms)


def test_a_title_stop_and_go_on_are_left_to_what_can_play_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = FakeBooklore()
    said = [("teo", "read Harbour Lights"), ("alice", "read me the book Harbour Lights"), ("alice", "stop reading"),
            ("alice", "continue reading my book")]
    replies, llms = _turns(tmp_path, monkeypatch, shelf, said)
    assert shelf.paths == []
    assert sum(len(llm.requests) for llm in llms) >= len(said), replies


def test_what_came_off_the_shelf_is_not_sent_to_the_hosted_model_later(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, (local, hosted) = _turns(tmp_path, monkeypatch, FakeBooklore(), [
        ("alice", "where am I in my book"),
        ("alice", "tell me something about lighthouses"),
    ])
    assert TITLE in replies[0]
    assert hosted.requests or local.requests
    assert TITLE not in json.dumps(hosted.requests, default=str)


def test_a_chat_model_that_asks_the_skill_is_not_handed_the_books(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, llms = _turns(tmp_path, monkeypatch, FakeBooklore(), [("alice", "what was that novel of mine again")],
                           tool_call=("books", {"action": "where"}))
    assert replies == [f"You're at 27 percent of {TITLE} by C. Compass."]
    assert sum(len(llm.requests) for llm in llms) == 1  # asked once, and never shown what the skill answered


@pytest.mark.parametrize("said", ["go back a bit", "go back 30 seconds", "where am i", "where did i leave off"])
def test_an_unmatched_voice_is_not_told_about_books_it_did_not_mean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [("alice", said)], voice=UNMATCHED)
    assert "book" not in replies[0].lower().replace(said, ""), replies
    assert shelf.paths == [] and any(llm.requests for llm in llms)


def test_an_unmatched_voice_that_names_the_book_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = FakeBooklore()
    replies, _llms = _turns(tmp_path, monkeypatch, shelf, [("alice", "where am i in my book")], voice=UNMATCHED)
    assert "don't recognize your voice" in replies[0] and shelf.paths == []


@pytest.mark.parametrize("said", ["read me my book", "start my book", "open my book", "what chapter am i on",
                                  "how much is left in this chapter"])
def test_with_audiobooks_words_that_could_mean_one_are_left_to_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [("alice", said)], audiobooks=True)
    assert shelf.paths == [] and any(llm.requests for llm in llms), replies


def test_with_audiobooks_a_book_place_is_answered_only_when_nothing_plays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, llms = _turns(tmp_path, monkeypatch, FakeBooklore(), [("alice", "where am I in my book")], audiobooks=True)
    assert replies == [f"You're at 27 percent of {TITLE} by C. Compass."] and not any(llm.requests for llm in llms)
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path / "b", monkeypatch, shelf, [("alice", "where am I in my book")], audiobooks=True, playing=True)
    assert shelf.paths == [] and any(llm.requests for llm in llms), replies


@pytest.mark.parametrize("said", ["read me my book", "where am I in my book", "how much is left in the book"])
def test_an_empty_shelf_is_handed_on_and_not_claimed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    replies, llms = _turns(tmp_path, monkeypatch, FakeBooklore(empty=True), [("alice", said)])
    assert "don't have a book" not in replies[0] and any(llm.requests for llm in llms), replies


@pytest.mark.parametrize(("action", "audiobooks"), [("stop", False), ("resume", False), ("rewind", False), ("read_title", False),
                                                    ("read_current", True)])
def test_a_model_that_picks_books_for_playback_is_told_and_the_person_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, audiobooks: bool,
) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [("alice", "hush that story now")],
                           tool_call=("books", {"action": action}), audiobooks=audiobooks)
    assert "Use the media tool" in replies[0] and "Playback isn't set up" not in replies[0], replies
    assert shelf.paths == []


def test_a_duplicate_call_beside_the_books_does_not_send_them_to_the_hosted_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, (local, hosted) = _turns(tmp_path, monkeypatch, FakeBooklore(), [("alice", "what was that novel of mine again")],
                                      tool_calls=[("books", {"action": "where"}), ("twice", {}), ("twice", {})])
    assert len(hosted.requests) == 1 and not local.requests
    assert TITLE in replies[0] and "left it" in replies[0]


def test_a_private_record_read_after_the_books_is_not_shown_to_the_hosted_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, (local, hosted) = _turns(tmp_path, monkeypatch, FakeBooklore(), [("alice", "what was that novel of mine again")],
                                      tool_calls=[("books", {"action": "where"}), ("diary", {})])
    assert len(hosted.requests) == 1 and not local.requests, "asked once, and never shown what either read"
    assert "zqdiary" not in json.dumps(hosted.requests, default=str)
    assert TITLE in replies[0]


def test_a_shelf_that_breaks_never_says_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(FakeBooklore):
        def __call__(self, *_: Any) -> HttpResponse:
            raise KeyError("unexpected")

    replies, _llms = _turns(tmp_path, monkeypatch, Broken(), [("alice", "read me my book")])
    assert replies == ["I couldn't do that with your book."]


def test_a_shelf_that_is_down_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies, llms = _turns(tmp_path, monkeypatch, FakeBooklore(down=True), [("alice", "read me my book")])
    assert replies == ["I couldn't reach your book shelf right now."]
    assert all(not llm.requests for llm in llms)


@pytest.mark.parametrize(("books", "who", "told"), [
    ({"owner": "Alice"}, "bea", "another person's books"),
    ({"owner": "Alice", "other_adults": True}, "bea", TITLE),
    ({}, "alice", "don't know whose books"),
    ({"other_adults": True}, "bea", TITLE),
])
def test_only_the_owner_hears_the_books_unless_other_grown_ups_are_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, books: dict[str, Any], who: str, told: str,
) -> None:
    shelf = FakeBooklore()
    replies, _llms = _turns(tmp_path, monkeypatch, shelf, [(who, "where am I in my book")], books=books)
    assert told in replies[0]
    assert bool(shelf.paths) is (told == TITLE)


def test_an_owner_who_is_nobody_here_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="books.owner"):
        _turns(tmp_path, monkeypatch, FakeBooklore(), [], books={"owner": "Nobody Here"})


@pytest.mark.parametrize("who", ["teo", "bea"])
def test_with_audiobooks_whoever_may_not_open_the_shelf_is_handed_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str) -> None:
    shelf = FakeBooklore()
    said = [(who, "where am I in my book"), (who, "how much is left in the book")]
    replies, llms = _turns(tmp_path, monkeypatch, shelf, said, audiobooks=True)
    assert shelf.paths == [] and sum(len(llm.requests) for llm in llms) >= len(said), replies


@pytest.mark.parametrize("action", ["where", "left_chapter", "left_book"])
def test_a_model_asking_for_a_place_while_something_else_plays_is_sent_to_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    shelf = FakeBooklore()
    replies, _llms = _turns(tmp_path, monkeypatch, shelf, [("alice", "which part is the narrator at")],
                            tool_call=("books", {"action": action}), audiobooks=True, playing=True)
    assert shelf.paths == [] and "Use the media tool" in replies[0], replies


def test_a_paused_audiobook_counts_as_something_else_to_mean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shelf = FakeBooklore()
    replies, llms = _turns(tmp_path, monkeypatch, shelf, [("alice", "where am I in my book")], audiobooks=True, paused=True)
    assert shelf.paths == [] and any(llm.requests for llm in llms), replies


@pytest.mark.parametrize(("other", "rest"), [("get_time", "Anything else?"), ("no_such_tool", "Sorry, that didn't work. Anything else?")])
def test_what_else_was_asked_with_the_books_is_still_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str, rest: str,
) -> None:
    replies, (local, hosted) = _turns(tmp_path, monkeypatch, FakeBooklore(), [("alice", "what was that novel and the other thing")],
                                      tool_calls=[("books", {"action": "where"}), (other, {})])
    assert replies == [f"You're at 27 percent of {TITLE} by C. Compass. {rest}"]
    assert len(hosted.requests) == 2 and not local.requests
    assert TITLE not in json.dumps(hosted.requests, default=str)
    assert [m["name"] for m in hosted.requests[1]["messages"] if m.get("role") == "tool"] == ["books", other]


def _books_config(tmp_path: Path, books: dict[str, Any], **more: Any) -> Any:
    raw = {"version": 1, "state_dir": str(tmp_path), "llm": {"url": "http://127.0.0.1:9", "model": "m"},
           "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True},
           "devices": [{"device_id": "d", "token_sha256": _sha("t"), "user": "Alice", "ceiling": "adult"}], "books": books, **more}
    return parse_config(raw, environ={"PW": "x"}).books


def test_any_one_source_is_enough_for_books(tmp_path: Path) -> None:
    folder = {"speakers": {"k": "media_player.k"}, "default_room": "k",
              "ebooks": {"folder": str(tmp_path), "tts": {"host": "127.0.0.1", "port": 1}}}
    house = {"media": folder}
    assert _books_config(tmp_path, {"owner": "Alice"}, **house).url == ""
    calibre = _books_config(tmp_path, {"calibre": "/library", "tts": {"host": "127.0.0.1", "port": 2}, "voice": "v"})
    assert calibre.calibre == Path("/library") and calibre.tts.port == 2 and calibre.voice == "v"


@pytest.mark.parametrize(("books", "problem"), [
    ({"owner": "Alice"}, "needs a source"),
    ({"user": "reader", "password_env": "PW"}, "books.url"),
    ({"url": "http://127.0.0.1:9", "password_env": "PW"}, "books.user"),
    ({"calibre": ""}, "books.calibre"),
    ({"calibre": "/x", "tts": {"host": "h", "port": 0}}, "books"),
    ({"calibre": "/x", "voice": ""}, "books.voice"),
])
def test_a_half_written_books_section_is_refused(tmp_path: Path, books: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        _books_config(tmp_path, books)
