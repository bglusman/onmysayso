"""Tests for books_skill: strict parser, form disambiguation, policy gating, fake player, and household config."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from onmysayso_tools.books_skill import (
    BOOKS_DECISION,
    BOOKS_FORM,
    BOOKS_SKILL,
    DEFAULT_REWIND_S,
    BookSummary,
    BooksFacts,
    BooksOutcome,
    ReadingStatus,
    decide_books,
    parse_books_command,
    run_books,
)
from onmysayso_tools.form import (
    Ask,
    Executed,
    FormContext,
    FormKey,
    FormStore,
    FormTurnCall,
    HandOn,
    HandOnCounter,
)
from onmysayso_tools.skill_spec import SkillResult, SkillStatus

ROOT = Path(__file__).resolve().parents[1]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.config import parse_config  # noqa: E402


class FakeBookPlayer:
    """In-memory fake implementing ``BookPlayer``."""

    def __init__(self) -> None:
        self.current: ReadingStatus | None = None
        self.calls: list[tuple[str, Any]] = []

    def start(self, book: BookSummary, *, rewind_s: float = 0.0) -> ReadingStatus:
        self.calls.append(("start", book.book_id))
        self.current = ReadingStatus(
            book_id=book.book_id,
            title=book.title,
            author=book.author,
            chapter_index=book.chapter_index,
            chapter_title=book.chapter_title,
            pct=book.pct,
            chapter_minutes_left=book.chapter_minutes_left,
            book_minutes_left=book.book_minutes_left,
            playing=True,
        )
        return self.current

    def resume(self) -> ReadingStatus | None:
        self.calls.append(("resume", None))
        if self.current is None:
            return None
        self.current = ReadingStatus(**{**self.current.__dict__, "playing": True})
        return self.current

    def stop(self) -> ReadingStatus | None:
        self.calls.append(("stop", None))
        if self.current is None:
            return None
        self.current = ReadingStatus(**{**self.current.__dict__, "playing": False})
        return self.current

    def rewind(self, seconds: float) -> ReadingStatus | None:
        self.calls.append(("rewind", seconds))
        if self.current is None:
            return None
        return self.current

    def status(self) -> ReadingStatus | None:
        return self.current


class FakeBooksHost:
    def __init__(
        self,
        books: list[BookSummary],
        *,
        profile: str = "adult",
        guest: bool = False,
        child: bool = False,
        voice_known: bool = True,
        perhaps_tv: bool = False,
        private_turn: bool = False,
        owner: bool = True,
        owner_set: bool = True,
        other_adults: bool = False,
    ) -> None:
        self.speaker_is_owner, self.owner_set, self.other_adults = owner, owner_set, other_adults
        self._books = list(books)
        self.speaker_profile = profile
        self.speaker_guest = guest
        self.speaker_child = child
        self.speaker_voice_known = voice_known
        self.perhaps_the_tv = perhaps_tv
        self.private_turn = private_turn
        self.player = FakeBookPlayer()
        self.reading_calls = 0
        self.find_calls = 0
        self.other_playback = False

    def playing_here(self) -> bool:
        return False

    def unreachable(self) -> tuple[str, ...]:
        return ()

    def decide(self, facts: BooksFacts) -> BooksOutcome:
        return decide_books(facts)

    def reading(self) -> list[BookSummary]:
        self.reading_calls += 1
        in_prog = [b for b in self._books if b.last_read_at is not None]
        in_prog.sort(key=lambda b: b.last_read_at or 0.0, reverse=True)
        return in_prog

    def find(self, query: str) -> list[BookSummary]:
        self.find_calls += 1
        q = query.strip().lower()
        return [b for b in self._books if q in b.title.lower() or (b.author and q in b.author.lower())]


def _sample_books() -> list[BookSummary]:
    return [
        BookSummary(
            "1",
            "Harbour Lights",
            "Ada Quillfeather",
            last_read_at=100.0,
            pct=3.5,
            chapter_index=2,
            chapter_title="Chapter 2",
            chapter_minutes_left=14.0,
            book_minutes_left=412.0,
        ),
        BookSummary(
            "2",
            "The Salt Almanac",
            "C. Compass",
            last_read_at=200.0,
            pct=27.0,
            chapter_index=4,
            chapter_title="Chapter 4: Tides",
            chapter_minutes_left=8.0,
            book_minutes_left=135.0,
        ),
        BookSummary("3", "Harbour Lights: Illustrated", "M. Archivist", last_read_at=None, pct=0.0),
    ]


def _turn_call(
    text: str,
    host: FakeBooksHost | None,
    *,
    store: FormStore | None = None,
    key: FormKey | None = None,
) -> FormTurnCall:
    st = store if store is not None else FormStore()
    ctx = FormContext(key=key or FormKey("dev1", "Owner"), room="office", extra={"books_host": host} if host is not None else {})
    return FormTurnCall(
        text=text,
        ctx=ctx,
        dispatch=lambda args: run_books(args, host) if host is not None else "Books aren't set up here.",
        decision_client=None,
        store=st,
        handons=HandOnCounter(),
    )


def test_parse_all_requested_spoken_commands() -> None:
    assert parse_books_command("read me my book") == parse_books_command("Please read me my book.")
    assert parse_books_command("read me my book").action == "read_current"  # type: ignore[union-attr]
    assert parse_books_command("read Harbour Lights").action == "read_title"  # type: ignore[union-attr]
    assert parse_books_command("read Harbour Lights").query == "Harbour Lights"  # type: ignore[union-attr]
    assert parse_books_command("go on reading").action == "resume"  # type: ignore[union-attr]
    assert parse_books_command("stop reading").action == "stop"  # type: ignore[union-attr]
    rw = parse_books_command("go back a bit")
    assert rw is not None and rw.action == "rewind" and rw.seconds == DEFAULT_REWIND_S
    rw2 = parse_books_command("go back 2 minutes")
    assert rw2 is not None and rw2.action == "rewind" and rw2.seconds == 120.0
    assert parse_books_command("where am I").action == "where"  # type: ignore[union-attr]
    assert parse_books_command("how much is left in this chapter").action == "left_chapter"  # type: ignore[union-attr]
    assert parse_books_command("how much is left in the book").action == "left_book"  # type: ignore[union-attr]


def test_parser_hands_on_when_words_are_left_over_or_not_a_book() -> None:
    for sentence in (
        "read the news",
        "read my email",
        "read me a story",
        "read me a joke",
        "read that page",
        "read Harbour Lights tomorrow",
        "read Harbour Lights in the kitchen",
        "read Harbour Lights from chapter 3",
        "read my book tomorrow",
        "go back a bit and turn on the lights",
        "go back quickly please",
        "where am I on the map",
        "how much is left in this chapter tomorrow",
        "how much is left in the oven",
        "stop reading the recipe",
    ):
        assert parse_books_command(sentence) is None, f"should have handed on: {sentence!r}"


def test_my_book_picks_last_read_and_controls_playback() -> None:
    host = FakeBooksHost(_sample_books())
    store = FormStore()
    assert BOOKS_FORM.run_turn is not None

    # "read me my book" -> last read (id=2, The Salt Almanac)
    r1 = BOOKS_FORM.run_turn(_turn_call("read me my book", host, store=store))
    assert isinstance(r1, Executed) and not r1.failed
    assert "The Salt Almanac" in r1.spoken
    assert host.player.calls[-1] == ("start", "2")

    # "where am I"
    r2 = BOOKS_FORM.run_turn(_turn_call("where am I", host, store=store))
    assert isinstance(r2, Executed) and "27 percent" in r2.spoken and "Chapter 4: Tides" in r2.spoken

    # "how much is left in this chapter"
    r3 = BOOKS_FORM.run_turn(_turn_call("how much is left in this chapter", host, store=store))
    assert isinstance(r3, Executed) and "8 minutes" in r3.spoken and "Chapter 4: Tides" in r3.spoken

    # "how much is left in the book"
    r4 = BOOKS_FORM.run_turn(_turn_call("how much is left in the book", host, store=store))
    assert isinstance(r4, Executed) and "2 hours and 15 minutes" in r4.spoken

    # "go back a bit"
    r5 = BOOKS_FORM.run_turn(_turn_call("go back a bit", host, store=store))
    assert isinstance(r5, Executed) and not r5.failed
    assert host.player.calls[-1] == ("rewind", 30.0)

    # "stop reading"
    r6 = BOOKS_FORM.run_turn(_turn_call("stop reading", host, store=store))
    assert isinstance(r6, Executed) and not r6.failed
    assert host.player.current is not None and host.player.current.playing is False

    # "go on reading"
    r7 = BOOKS_FORM.run_turn(_turn_call("go on reading", host, store=store))
    assert isinstance(r7, Executed) and not r7.failed
    assert host.player.current is not None and host.player.current.playing is True


def test_disambiguates_when_two_books_fit() -> None:
    host = FakeBooksHost(_sample_books())
    store = FormStore()
    assert BOOKS_FORM.run_turn is not None

    ask = BOOKS_FORM.run_turn(_turn_call("read Harbour", host, store=store))
    assert isinstance(ask, Ask)
    assert "Harbour Lights" in ask.question and "Harbour Lights: Illustrated" in ask.question
    assert host.player.calls == []

    # Answer "the second one" starts id=3 and clears the form.
    picked = BOOKS_FORM.run_turn(_turn_call("the second one", host, store=store))
    assert isinstance(picked, Executed) and not picked.failed
    assert host.player.calls == [("start", "3")]
    assert store.peek(FormKey("dev1", "Owner")) is None

    # Cancel also clears an open disambiguation form.
    ask2 = BOOKS_FORM.run_turn(_turn_call("read Harbour", host, store=store))
    assert isinstance(ask2, Ask)
    cancelled = BOOKS_FORM.run_turn(_turn_call("never mind", host, store=store))
    assert isinstance(cancelled, Executed) and "nothing started" in cancelled.spoken.lower()
    assert store.peek(FormKey("dev1", "Owner")) is None


def test_non_book_sentence_hands_on_without_touching_shelf() -> None:
    host = FakeBooksHost(_sample_books())
    assert BOOKS_FORM.run_turn is not None
    out = BOOKS_FORM.run_turn(_turn_call("read the news", host))
    assert isinstance(out, HandOn)
    assert host.reading_calls == 0 and host.find_calls == 0 and host.player.calls == []


@pytest.mark.parametrize(
    ("kwargs", "expected_reason"),
    [
        ({"profile": "child", "child": True}, "child"),
        ({"profile": "guest", "guest": True}, "guest"),
        ({"profile": "unknown", "voice_known": False}, "unknown_voice"),
        ({"profile": "teen"}, "adult_only"),
        ({"profile": "adult", "private_turn": True}, "private_turn"),
        ({"profile": "adult", "perhaps_tv": True}, "perhaps_the_tv"),
    ],
)
def test_refuses_child_guest_unknown_teen_tv_and_private_turns_before_querying_shelf(
    kwargs: dict[str, Any], expected_reason: str
) -> None:
    host = FakeBooksHost(_sample_books(), **kwargs)
    assert BOOKS_FORM.run_turn is not None
    res_turn = BOOKS_FORM.run_turn(_turn_call("read me my book", host))
    assert isinstance(res_turn, Executed)
    assert res_turn.failed is True
    # Never touched shelf or player!
    assert host.reading_calls == 0 and host.find_calls == 0 and host.player.calls == []

    # Direct run_books also refuses with exact reason.
    res_direct = run_books({"action": "where"}, host)
    assert res_direct.status is SkillStatus.REFUSED
    assert res_direct.reason == expected_reason
    assert host.reading_calls == 0


def test_skill_metadata_and_policy_name() -> None:
    assert BOOKS_SKILL.name == "books"
    assert BOOKS_DECISION == "books"
    assert BOOKS_SKILL.who_may() == "grown-up (not on private turns)"
    assert BOOKS_SKILL.allow_private is False
    assert BOOKS_SKILL.allow_guest is False
    assert BOOKS_SKILL.allow_child is False


def _base_household_json() -> dict[str, Any]:
    return {
        "version": 1,
        "state_dir": "/tmp/onmysayso-books-test",
        "devices": [
            {"device_id": "d1", "room": "office", "token_sha256": "0" * 64, "user": "Owner", "ceiling": "adult"},
        ],
        "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
    }


def test_household_config_books_optional_and_validated() -> None:
    # Omitted -> off (None).
    cfg_off = parse_config(_base_household_json(), environ={})
    assert cfg_off.books is None

    # Complete -> loaded with secret resolved from env and hidden from repr.
    raw = _base_household_json()
    raw["books"] = {"url": "http://127.0.0.1:6060/", "user": "reader", "password_env": "BOOKS_PW"}
    cfg_on = parse_config(raw, environ={"BOOKS_PW": "secret-book-pw"})
    assert cfg_on.books is not None
    assert cfg_on.books.url == "http://127.0.0.1:6060"
    assert cfg_on.books.user == "reader"
    assert cfg_on.books.password == "secret-book-pw"
    assert "secret-book-pw" not in repr(cfg_on.books)

    # Missing env var -> clear ValueError.
    with pytest.raises(ValueError, match="BOOKS_PW"):
        parse_config(raw, environ={})

    # Unknown key -> rejected.
    bad_key = _base_household_json()
    bad_key["books"] = {"url": "http://127.0.0.1:6060", "user": "reader", "password_env": "BOOKS_PW", "extra": 1}
    with pytest.raises(ValueError, match="unknown books config key"):
        parse_config(bad_key, environ={"BOOKS_PW": "pw"})

    # Bad URL scheme -> rejected.
    bad_url = _base_household_json()
    bad_url["books"] = {"url": "ftp://127.0.0.1:6060", "user": "reader", "password_env": "BOOKS_PW"}
    with pytest.raises(ValueError, match="books.url"):
        parse_config(bad_url, environ={"BOOKS_PW": "pw"})

    # Public http and embedded credentials -> rejected without leaking password.
    pub_http = _base_household_json()
    pub_http["books"] = {"url": "http://books.example.com", "user": "reader", "password_env": "BOOKS_PW"}
    with pytest.raises(ValueError, match="books.url"):
        parse_config(pub_http, environ={"BOOKS_PW": "pw"})

    cred_url = _base_household_json()
    cred_url["books"] = {"url": "http://user:supersecret@127.0.0.1:6060", "user": "reader", "password_env": "BOOKS_PW"}
    with pytest.raises(ValueError, match="books.url") as exc_cred:
        parse_config(cred_url, environ={"BOOKS_PW": "pw"})
    assert "supersecret" not in str(exc_cred.value)


# ------------------------------------------------------------------ Round 3: skill & router repairs


def test_unconfigured_host_hands_on_and_brain_omits_books_without_config() -> None:
    assert BOOKS_FORM.run_turn is not None
    for sentence in (
        "read back my timers",
        "read me the ingredients",
        "go back 30 seconds",
        "where am I",
        "read me the lyrics",
        "keep reading",
        "stop reading",
        "read me a bedtime story",
    ):
        out = BOOKS_FORM.run_turn(_turn_call(sentence, None))
        assert isinstance(out, HandOn) and out.mine is False, sentence

    # HouseholdBrain._init_skill_router omits "books" completely when cfg.books is None,
    # both with and without an active decision router.
    from household.brain import HouseholdBrain
    from household.config import parse_config as _pc
    from onmysayso_tools.skill_spec import SkillRegistry

    cfg = _pc(_base_household_json(), environ={})
    assert cfg.books is None
    stub = HouseholdBrain.__new__(HouseholdBrain)
    stub._skills = SkillRegistry()
    stub.announce_ha_only = False
    stub._init_skill_router(cfg)
    assert "books" not in stub._skills

    # Even with a decision client active, unconfigured books must NOT be loaded for the router.
    stub2 = HouseholdBrain.__new__(HouseholdBrain)
    stub2._skills = SkillRegistry()
    stub2.announce_ha_only = False
    stub2._init_skill_router(cfg, decision_client=object())
    assert "books" not in stub2._skills

    # With books configured, the router DOES load the books skill.
    raw_on = _base_household_json()
    raw_on["books"] = {"url": "http://127.0.0.1:6060", "user": "reader", "password_env": "BOOKS_PW"}
    cfg_on = _pc(raw_on, environ={"BOOKS_PW": "pw"})
    stub3 = HouseholdBrain.__new__(HouseholdBrain)
    stub3._skills = SkillRegistry()
    stub3.announce_ha_only = False
    stub3._init_skill_router(cfg_on, decision_client=object())
    assert "books" in stub3._skills


def test_disambig_does_not_hijack_other_requests_and_rejects_the_and_4() -> None:
    books = [
        BookSummary("1", "The Salt Almanac", "C. Compass"),
        BookSummary("2", "Fahrenheit 451", "R. Bradbury"),
    ]
    host = FakeBooksHost(books)
    store = FormStore()
    key = FormKey("dev1", "Owner")
    assert BOOKS_FORM.run_turn is not None

    ask = BOOKS_FORM.run_turn(_turn_call("read a", host, store=store, key=key))
    assert isinstance(ask, Ask)

    for unrelated in ("turn on the lights", "what time is it", "set a timer for five minutes", "no, turn it off", "the", "4"):
        out = BOOKS_FORM.run_turn(_turn_call(unrelated, host, store=store, key=key))
        assert isinstance(out, HandOn) and out.mine is False, f"hijacked: {unrelated!r}"
        assert host.player.calls == []

    # open_only=True with no open form hands on immediately.
    ctx = FormContext(key=FormKey("dev2", "Owner"), room="office", extra={"books_host": host})
    call_oo = FormTurnCall(
        text="read me my book",
        ctx=ctx,
        dispatch=lambda args: run_books(args, host),
        decision_client=None,
        store=FormStore(),
        handons=HandOnCounter(),
        open_only=True,
    )
    out_oo = BOOKS_FORM.run_turn(call_oo)
    assert isinstance(out_oo, HandOn) and out_oo.mine is False


def test_guest_refused_before_find_and_on_disambig_answer() -> None:
    # 1. Guest asking "read Harbour Lights" never touches host.find!
    guest_host = FakeBooksHost(_sample_books(), profile="guest", guest=True)
    assert BOOKS_FORM.run_turn is not None
    r_guest = BOOKS_FORM.run_turn(_turn_call("read Harbour Lights", guest_host))
    assert isinstance(r_guest, Executed) and r_guest.failed is True
    assert guest_host.find_calls == 0 and guest_host.player.calls == []

    # 2. Owner opens disambiguation, then guest tries to pick "the second one" -> refused & cleared!
    owner_host = FakeBooksHost(_sample_books())
    store = FormStore()
    key = FormKey("dev1", "Owner")
    ask = BOOKS_FORM.run_turn(_turn_call("read Harbour", owner_host, store=store, key=key))
    assert isinstance(ask, Ask)
    r_pick = BOOKS_FORM.run_turn(_turn_call("the second one", guest_host, store=store, key=key))
    assert isinstance(r_pick, Executed) and r_pick.failed is True
    assert guest_host.player.calls == [] and owner_host.player.calls == []
    assert store.peek(key) is None


def test_honest_playback_saved_claims_missing_player_and_shelf_timeout() -> None:
    # 1. perhaps_the_tv refusal says television, NOT policy error.
    tv_host = FakeBooksHost(_sample_books(), profile="adult", perhaps_tv=True)
    r_tv = run_books({"action": "read_current"}, tv_host)
    assert r_tv.status is SkillStatus.REFUSED and r_tv.reason == "perhaps_the_tv"
    assert "television" in str(r_tv.value).lower()

    # 2. Player returning playing=False fails honestly.
    class _NotPlayingPlayer(FakeBookPlayer):
        def start(self, book: BookSummary, *, rewind_s: float = 0.0) -> ReadingStatus:
            self.current = ReadingStatus(book_id=book.book_id, title=book.title, author=book.author, playing=False)
            return self.current

        def resume(self) -> ReadingStatus | None:
            return ReadingStatus(book_id="1", title="Harbour Lights", playing=False)

    np_host = FakeBooksHost(_sample_books())
    np_host.player = _NotPlayingPlayer()
    r_start = run_books({"action": "read_current"}, np_host)
    assert r_start.status is SkillStatus.FAILED and "couldn't start" in str(r_start.value).lower()
    r_res = run_books({"action": "resume"}, np_host)
    assert r_res.status is SkillStatus.FAILED and "couldn't continue" in str(r_res.value).lower()

    # 3. Stop only claims saved when saved=True.
    class _SaveFlagPlayer(FakeBookPlayer):
        def __init__(self, saved_flag: bool | None) -> None:
            super().__init__()
            self._saved_flag = saved_flag

        def stop(self) -> ReadingStatus | None:
            return ReadingStatus(book_id="1", title="Harbour Lights", pct=40.0, playing=False, saved=self._saved_flag)

    for flag, must_contain, must_not_contain in (
        (True, "is saved", "couldn't save"),
        (False, "couldn't save", "is saved"),
        (None, "at 40 percent", "is saved"),
    ):
        sf_host = FakeBooksHost(_sample_books())
        sf_host.player = _SaveFlagPlayer(flag)
        r_stop = run_books({"action": "stop"}, sf_host)
        assert must_contain in str(r_stop.value).lower()
        assert must_not_contain not in str(r_stop.value).lower()

    # 4. player=None does not raise AttributeError.
    no_player_host = FakeBooksHost(_sample_books())
    no_player_host.player = None  # type: ignore[assignment]
    r_np = run_books({"action": "read_current"}, no_player_host)
    assert r_np.status is SkillStatus.FAILED

    # 5. Shelf timeout is caught cleanly in both run_books and run_turn.
    class _TimeoutHost(FakeBooksHost):
        def reading(self) -> list[BookSummary]:
            raise TimeoutError("shelf timed out")

        def find(self, query: str) -> list[BookSummary]:
            raise TimeoutError("shelf timed out")

    to_host = _TimeoutHost(_sample_books())
    r_to = run_books({"action": "read_current"}, to_host)
    assert r_to.status is SkillStatus.FAILED and "couldn't reach" in str(r_to.value).lower()
    assert BOOKS_FORM.run_turn is not None
    r_to_turn = BOOKS_FORM.run_turn(_turn_call("read Harbour Lights", to_host))
    assert isinstance(r_to_turn, Executed) and r_to_turn.failed is True


def test_parser_rejects_review_non_book_sentences_and_handles_real_ones() -> None:
    for sentence in (
        "read the time",
        "read the thermostat",
        "read the last message",
        "read the first email",
        "read the message from my neighbour",
        "read all my notifications",
        "read the letter from the school",
        "read between the lines",
        "read up on whales",
        "read it back",
        "start reading glasses reminder",
        "read back my timers",
        "read the lyrics",
        "read the ingredients",
        "read me a bedtime story",
    ):
        assert parse_books_command(sentence) is None, f"should pass on: {sentence!r}"

    assert parse_books_command("continue reading my book").action == "resume"  # type: ignore[union-attr]
    assert parse_books_command("stop reading my book").action == "stop"  # type: ignore[union-attr]
    it_cmd = parse_books_command("read the book It")
    assert it_cmd is not None and it_cmd.action == "read_title" and it_cmd.query == "It"


# ------------------------------------------------------------------ Round 4: P3 & review rules


def test_disambig_policy_checked_before_dispatch() -> None:
    owner_host = FakeBooksHost(_sample_books())
    guest_host = FakeBooksHost(_sample_books(), profile="guest", guest=True)
    store = FormStore()
    key = FormKey("dev1", "Owner")
    assert BOOKS_FORM.run_turn is not None

    ask = BOOKS_FORM.run_turn(_turn_call("read Harbour", owner_host, store=store, key=key))
    assert isinstance(ask, Ask)

    dispatched: list[dict[str, Any]] = []

    def _spy_dispatch(args: Any) -> SkillResult:
        dispatched.append(dict(args))
        return SkillResult(SkillStatus.OK, "should not run")

    ctx = FormContext(key=key, room="office", extra={"books_host": guest_host})
    call = FormTurnCall(
        text="the second one",
        ctx=ctx,
        dispatch=_spy_dispatch,
        decision_client=None,
        store=store,
        handons=HandOnCounter(),
    )
    res = BOOKS_FORM.run_turn(call)
    assert isinstance(res, Executed) and res.failed is True
    assert dispatched == []
    assert store.peek(key) is None


def test_shelf_errors_are_logged_without_titles_or_words(caplog: pytest.LogCaptureFixture) -> None:
    class _SecretFailHost(FakeBooksHost):
        def reading(self) -> list[BookSummary]:
            raise TimeoutError("failed opening Secret Title Of Mine")

        def find(self, query: str) -> list[BookSummary]:
            raise OSError(f"boom for {query}")

    host = _SecretFailHost(_sample_books())
    with caplog.at_level("WARNING", logger="onmysayso_tools.books_skill"):
        r1 = run_books({"action": "read_current"}, host)
        assert r1.status is SkillStatus.FAILED and r1.reason == "shelf_error"
        assert BOOKS_FORM.run_turn is not None
        r2 = BOOKS_FORM.run_turn(_turn_call("read Harbour Lights", host))
        assert isinstance(r2, Executed) and r2.failed is True

    msgs = [rec.getMessage() for rec in caplog.records]
    assert len(msgs) == 2
    assert any("TimeoutError" in m and "read_current" in m for m in msgs)
    assert any("OSError" in m and "read_title" in m for m in msgs)
    joined = "\n".join(msgs)
    assert "Secret Title Of Mine" not in joined
    assert "Harbour Lights" not in joined


def test_protected_book_gives_its_own_sentence(caplog: pytest.LogCaptureFixture) -> None:
    from onmysayso_tools.books_skill import BookProtectedError

    class EpubDrmError(ValueError):
        pass

    class MobiDrmError(ValueError):
        pass

    for exc in (
        BookProtectedError("Secret Novel"),
        EpubDrmError("encrypted Secret Novel"),
        MobiDrmError("type 2"),
        ValueError("book is DRM-protected (Secret Novel)"),
    ):
        class _DrmHost(FakeBooksHost):
            def reading(self, _e: Exception = exc) -> list[BookSummary]:
                raise _e

            def find(self, _query: str, _e: Exception = exc) -> list[BookSummary]:
                raise _e

        caplog.clear()
        with caplog.at_level("WARNING", logger="onmysayso_tools.books_skill"):
            res = run_books({"action": "read_current"}, _DrmHost(_sample_books()))
            assert res.status is SkillStatus.FAILED and res.reason == "protected_book"
            assert "copy-protected" in str(res.value).lower()
            assert BOOKS_FORM.run_turn is not None
            rt = BOOKS_FORM.run_turn(_turn_call("read Secret Novel", _DrmHost(_sample_books())))
            assert isinstance(rt, Executed) and rt.failed is True
            assert "copy-protected" in rt.spoken.lower()
        assert "Secret Novel" not in "\n".join(r.getMessage() for r in caplog.records)

    # Unrelated ValueError is NOT swallowed as a protected book.
    class _BadValueHost(FakeBooksHost):
        def reading(self) -> list[BookSummary]:
            raise ValueError("unrelated bug")

    with pytest.raises(ValueError, match="unrelated bug"):
        run_books({"action": "read_current"}, _BadValueHost(_sample_books()))


def test_still_taken_sentences_hand_on_when_no_match_or_not_playing() -> None:
    host = FakeBooksHost(_sample_books())
    assert BOOKS_FORM.run_turn is not None
    # Nothing is playing and none of these match a book on the shelf.
    for sentence in (
        "read me the forecast",
        "read the room",
        "read me the score",
        "read some news",
        "read that back to me",
        "go back 30 seconds",
        "where am I",
    ):
        out = BOOKS_FORM.run_turn(_turn_call(sentence, host))
        assert isinstance(out, HandOn) and out.mine is False, f"should hand on: {sentence!r}"

    # Explicit "where am I in my book" still answers from reading() even when paused.
    r_explicit = BOOKS_FORM.run_turn(_turn_call("where am I in my book", host))
    assert isinstance(r_explicit, Executed) and "The Salt Almanac" in r_explicit.spoken

    # Once a book IS playing, "where am I" and "go back 30 seconds" act on it.
    host.player.start(_sample_books()[1])
    r_where = BOOKS_FORM.run_turn(_turn_call("where am I", host))
    assert isinstance(r_where, Executed) and "The Salt Almanac" in r_where.spoken
    r_rw = BOOKS_FORM.run_turn(_turn_call("go back 30 seconds", host))
    assert isinstance(r_rw, Executed) and not r_rw.failed
    assert host.player.calls[-1] == ("rewind", 30.0)


def test_books_skill_description_and_docs_note_what_is_planned() -> None:
    desc = BOOKS_SKILL.description.lower()
    planned = "planned, not working yet: saying how much is left"
    assert planned in desc
    docs_md = (ROOT / "docs" / "skills.md").read_text(encoding="utf-8").lower()
    assert planned in docs_md


def test_parse_books_command_accepts_put_my_book_back_on() -> None:
    intent = parse_books_command("put my book back on")
    assert intent is not None and intent.action == "resume"
    assert parse_books_command("put my book back on quietly") is None
