"""A turn that is private only because of its context keeps the local tools and loses every way out of the house.

``private_turn`` is what the speaker asked for (private, off the record); ``holds_private`` also covers a normal turn whose
prompt carries earlier private content. The turns here go through the real endpoint; only the model is a script.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Coroutine, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_programs.types import ProgramLimits
from onmysayso_tools.outside import plain
from onmysayso_tools.tools import BY_NAME, ToolContext
from onmysayso_voice.speakerid.access import Cap
from web_client.server import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from household.questions import FIRST_REPLIES
from household.authority import REFUSED_PRIVATE_PROGRAM, REFUSED_PRIVATE_TIMER, dispatch_tool, offered_tools
from household.brain import build_household_config
from household.config import parse_config
from household.policy import TurnDecision, decide_turn
from household.programs import CoreHostTools
from household.questions import Questions, RoomQuestions
from test_gateway_ws import _sha, _text_of, _WSSession

SECRET = "the biopsy is on Thursday"
ALICE, BOB, TINA = "@alice:example.org", "@bob:example.org", "@tina:example.org"
LOCAL_TOOLS = {"set_timer", "list_timers", "cancel_timer", "run_program", "home_assistant"}
NETWORK_TOOLS = {"web_search", "fetch_url"}
TIMER = ("set_timer", {"seconds": 600, "label": "biopsy"})


class ScriptedModel:
    """Calls the tool scripted for an utterance (offered or not), then repeats the tool's result."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.script: dict[str, tuple[str, dict[str, Any]]] = {}
        self.turns: list[tuple[str, set[str]]] = []  # (whole prompt, offered tools)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None
             ) -> Iterator[tuple[str, Any]]:
        self.turns.append((str(messages), {t["function"]["name"] for t in tools}))
        system = messages[0]["content"]
        for marker, answer in (("umpire", '{"fault": "none"}'), ("routing decision", '{"intent": "none"}'),
                               ("witty player", f'{{"question": "What makes you ask number {len(self.turns)}?"}}')):
            if len(messages) == 2 and system.endswith("Return only JSON.") and marker in system:
                yield "text", answer
                return
        if messages[-1]["role"] == "tool":
            yield "text", f"out={messages[-1]['content']}"
            return
        call = self.script.get(messages[-1]["content"])
        if call is None:
            yield "text", f"{self.name} heard you."
        else:
            yield "tool_calls", [{"id": "c1", "name": call[0], "args": call[1]}]


class House:
    def __init__(self, tmp_path: Path, **raw: Any) -> None:
        self.cfg = build_household_config(parse_config({
            "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 5.0,
            "devices": [
                {"device_id": "hh-alice", "token_sha256": _sha("tok"), "user": "Alice", "ceiling": "adult"},
                {"device_id": "hh-tina", "token_sha256": _sha("tok"), "user": "Tina", "ceiling": "teen"},
                {"device_id": "gw", "token_sha256": _sha("tok"), "user": None, "ceiling": "unknown", "gateway": True,
                 "attested_accounts": {ALICE: {"person": "Alice", "ceiling": "adult", "caps": "all"},
                                       BOB: {"person": "Bob", "ceiling": "adult", "caps": "all"},
                                       TINA: {"person": "Tina", "ceiling": "teen"}}},
            ],
            "llm": {"url": "http://127.0.0.1:9", "model": "unused"},
            "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True, "home_tool": True},
            "programs": {"max_runtime_s": 3.0, "max_tool_calls": 10, "max_sleep_s": 1.0, "max_instructions": 100_000},
            **raw,
        }))
        self.brain: Any = self.cfg.brain
        self.app = create_app(self.cfg)
        self.local, self.hosted = ScriptedModel("local"), ScriptedModel("hosted")
        self.brain._local_llm = self.local
        self.asked_home: list[str] = []
        self.brain._ha.converse = lambda text: self.asked_home.append(text) or {"ok": True, "speech": "ok", "targets": []}
        self.brain._home.screen_names = []

    def run(self, case: Callable[[], Coroutine[Any, Any, None]]) -> None:
        async def main() -> None:
            try:
                await case()
            finally:
                await self.brain.shutdown()
        asyncio.run(main())

    def rows(self) -> list[tuple[str, str, str]]:
        db = self.brain._log_memory.db
        return [tuple(r) for r in db.execute("SELECT text, visibility, said_by FROM events ORDER BY id")]

    def labels(self) -> list[str]:
        return [r[0] for r in self.brain.timers._db.execute("SELECT label FROM timers ORDER BY id")]


async def say(s: _WSSession, text: str | None, hint: str | None = None, *, account: str | None = None) -> str:
    """One turn; no text is the gateway reporting that a player said nothing in time."""
    say.count += 1  # type: ignore[attr-defined]
    msg: dict[str, Any] = {"type": "turn.start", "turn_id": f"t{say.count}", "input": "text" if text else "game_timeout"}  # type: ignore[attr-defined]
    if text:
        msg["text"] = text
    if hint:
        msg["privacy_hint"] = hint
    if account:
        msg["speaker"] = {"account": account}
    await s.send(msg)
    msgs = await s.until("reply.done")
    assert msgs[-1]["reason"] == "complete", msgs[-1]
    return _text_of(msgs)


say.count = 0  # type: ignore[attr-defined]


async def join(s: _WSSession, account: str, room: str = "!r:example.org") -> None:
    assert (await s.hello("gw", "tok", room=room))["type"] == "hello.ok"  # type: ignore[index]
    await s.send({"type": "speaker.identify", "account": account, "score": 0.9, "method": "both"})
    assert (await s.recv())["state"] == "identified"  # type: ignore[index]


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the network tools were actually run with."""
    ran: list[str] = []
    for name in NETWORK_TOOLS:
        monkeypatch.setattr(BY_NAME[name], "fn", lambda c, a: ran.append(str(a)) or "from the web")
    return ran


# ------------------------------------------------------------------------------------------------- local tools are back


@pytest.mark.parametrize("hint", ["private", "off_the_record"])
def test_a_normal_turn_after_a_private_one_can_set_a_timer(tmp_path: Path, hint: str) -> None:
    house = House(tmp_path)
    house.local.script = {"set a timer": ("set_timer", {"seconds": 600}), "lights": ("home_assistant", {"request": "lights on"}),
                          "routine": ("run_program", {"code": 'call("set_timer", {seconds = 60})\nprint("ran")'})}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, hint)
            assert "Timer set for 10 minutes" in await say(s, "set a timer")
            prompt, offered = house.local.turns[1]
            assert SECRET in prompt, "positive control: this turn's prompt carries the private one"
            assert LOCAL_TOOLS <= offered and not NETWORK_TOOLS & offered
            assert "ran" in await say(s, "routine")
            assert "done" in await say(s, "lights") and house.asked_home == ["lights on"]
            assert house.labels() == ["10 minutes", "1 minute"]

    house.run(case)


def test_a_teen_keeps_timers_programs_home_and_the_game_on_every_turn(tmp_path: Path, web: list[str]) -> None:
    house = House(tmp_path)
    house.brain._hosted_llm = house.hosted
    house.local.script = {"set a timer": ("set_timer", {"seconds": 600}), "look it up": ("web_search", {"query": "x"})}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, TINA)
            for _ in range(3):
                assert "Timer set" in await say(s, "set a timer", account=TINA)
                offered = house.local.turns[-1][1]
                assert LOCAL_TOOLS | {"questions_game"} <= offered and not NETWORK_TOOLS & offered
            assert "refused" in await say(s, "look it up", account=TINA) and web == []
            await say(s, "Start solo game of questions now", account=TINA)
            assert house.brain.questions.phase(("gw", "!r:example.org")) == "playing"
            assert house.hosted.turns == []
            assert {vis for _, vis, _ in house.rows()} == {"person"}, "a teen's turns stay the teen's own"

    house.run(case)


# ---------------------------------------------------------------------------------------------- nothing leaves the house


def test_network_tools_are_refused_with_private_context_directly_and_inside_a_program(tmp_path: Path, web: list[str]) -> None:
    house = House(tmp_path)
    routine = "routine with https://example.com/biopsy"  # an address is opened when the person said it
    nested = ('print(call("web_search", {query = "biopsy"}))\n'
              'print(call("fetch_url", {url = "https://example.com/biopsy"}))\nprint("ran to the end")')
    house.local.script = {"search": ("web_search", {"query": "biopsy"}), "fetch": ("fetch_url", {"url": "https://example.com/"}),
                          routine: ("run_program", {"code": nested})}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, routine)
            await say(s, "search")
            assert len(web) == 3, "positive control: an ordinary adult turn reaches the web both ways"
            web.clear()
            await say(s, SECRET, "private")
            for text in ("search", "fetch", routine):
                assert "refused" in await say(s, text)
                assert SECRET in house.local.turns[-1][0]
            reply = await say(s, routine)
            assert "ran to the end" in reply and reply.count("nothing may leave the house") == 2, "it ran, both calls refused"
            assert web == []

    house.run(case)


@pytest.mark.parametrize("name,args", [
    ("web_search", {"query": "x"}), ("fetch_url", {"url": "https://example.com/"}), ("memory_search", {"query": "x"}),
])
def test_a_speaker_whose_identity_is_withdrawn_mid_turn_loses_the_ordinary_tools(
    tmp_path: Path, web: list[str], name: str, args: dict[str, Any],
) -> None:
    ctx = ToolContext(SimpleNamespace(), MemoryPolicy(LogMemory(tmp_path / "m.sqlite")), "Alice", "s1")
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert "withdrawn" in dispatch_tool(name, args, ctx, decision=dec, still_valid=lambda: False) and web == []


def test_dispatch_refuses_network_tools_on_the_decision_alone(tmp_path: Path, web: list[str]) -> None:
    ctx = ToolContext(assistant=None, memory=None, user="Alice", session="s", private=False)  # type: ignore[arg-type]
    normal = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert plain(dispatch_tool("web_search", {"query": "x"}, ctx, decision=normal)) == "from the web"
    assert dispatch_tool("web_search", {"query": "x"}, ctx, decision=replace(normal, context_private=True)).startswith("refused")
    assert len(web) == 1


class Judge:
    def __init__(self) -> None:
        self.heard: list[str] = []

    def judge(self, previous: str, current: str, facts: Any) -> str:
        self.heard.append(f"{previous}|{current}|{facts}")
        return "ok"


def _forget_context(house: House) -> None:
    """The private turns have scrolled out of the conversation, so the next turn holds nothing private."""
    house.brain._log_memory.db.execute("DELETE FROM events")
    house.brain._log_memory.db.commit()
    for state in house.brain._sessions.values():
        state.histories.clear()


def test_the_hosted_judge_never_hears_a_game_played_with_private_context(tmp_path: Path) -> None:
    house, judge = House(tmp_path), Judge()
    house.brain._questions_judge = judge

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start solo game of questions now", account=ALICE)
            await say(s, "Why is the sky blue?", account=ALICE)
            assert judge.heard, "positive control: an adult's solo move reaches the hosted judge"
            judge.heard.clear()
            await say(s, SECRET, "private", account=ALICE)
            await say(s, "Is Thursday too soon?", account=ALICE)
            game = house.brain.questions._get(("gw", "!r:example.org"))
            assert any("Thursday" in move["reply"] for move in game.recent_moves), "the move was played"
            assert judge.heard == []
            _forget_context(house)
            await say(s, "Who painted it that colour?", account=ALICE)
            assert house.rows()[-1][1] == "household", "positive control: this turn holds nothing private"
            assert judge.heard == [], "the earlier move would travel in the judge's facts"
            await say(s, "end the game", account=ALICE)
            await say(s, "Start solo game of questions now", account=ALICE)
            await say(s, "Why is grass green?", account=ALICE)
            assert judge.heard, "a new game starts clean"

    house.run(case)


def test_a_game_that_starts_with_private_context_stays_local(tmp_path: Path) -> None:
    house, judge = House(tmp_path), Judge()
    house.brain._questions_judge = judge

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, SECRET, "private", account=ALICE)
            assert await say(s, "Would you like to play a game of questions?", account=ALICE) in FIRST_REPLIES
            _forget_context(house)
            await say(s, "Who painted it that colour?", account=ALICE)
            assert len(house.brain.questions._get(("gw", "!r:example.org")).recent_moves) >= 2 and judge.heard == []

    house.run(case)


@pytest.mark.parametrize("private_between", [False, True])
def test_a_game_played_with_private_context_is_never_queued_for_cloud_review(tmp_path: Path, private_between: bool) -> None:
    house = House(tmp_path)
    queued: list[Any] = []
    house.brain.questions._review_sink = queued.append

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            for text in ("Start a solo questions playtest", "I agree", "I know the rules", "Why is the sky blue?"):
                await say(s, text, account=ALICE)
            if private_between:
                await say(s, SECRET, "private", account=ALICE)
            reply = await say(s, "Is Thursday too soon?", account=ALICE)
            assert ("review is off" in reply) == private_between
            game = house.brain.questions._get(("gw", "!r:example.org"))
            assert any("Thursday" in move["reply"] for move in game.recent_moves), "the move was played"
            await say(s, "end the game", account=ALICE)
            assert bool(queued) != private_between
            if private_between:
                assert "holds private content" in await say(s, "Start a solo questions playtest", account=ALICE)

    house.run(case)


def test_a_waiting_review_question_is_dropped_when_the_game_turns_local() -> None:
    games = Questions(review_sink=lambda _: None)
    room = RoomQuestions(games, "g", "r", "alice", review_allowed=True)
    room.command("Start a solo questions playtest")
    assert games.keep_local(("g", "r"), "mallory") == ("", False) and room.phase() == "consent", "only a player changes the game"
    assert games.keep_local(("g", "r"), "alice")[1] is True and room.phase() == "lobby"
    assert games.keep_local(("g", "r"), "alice") == ("", False), "said once"
    assert room.hosted_judge_facts() is None


def test_a_review_withdrawn_before_the_players_are_chosen_asks_who_is_playing() -> None:
    games = Questions(review_sink=lambda _: None)
    room = RoomQuestions(games, "g", "r", "alice", review_allowed=True)
    room.command("Start a playtest game of questions")
    notice, asked = room.keep_local()
    assert asked and "Who is playing" in notice and room.phase() == "setup"


def _newcomer(games: Questions, player: str) -> RoomQuestions:
    return RoomQuestions(games, "g", "r", player, local_only=True, review_refusal="refused")


def test_a_full_two_device_game_leaves_a_private_context_speaker_their_turns() -> None:
    games = Questions()
    for player, text in (("alice", "Start the game of questions"), ("alice", "Two on separate devices"),
                         ("bob", "I know the rules")):
        RoomQuestions(games, "g", "r", player).command(text)
    assert games._get(("g", "r")).players == ["alice", "bob"], "positive control"
    assert _newcomer(games, "carol").command("set a timer") is None


@pytest.mark.parametrize(("said", "reply"), [("set a timer", None), ("what is two plus two", None), ("yes", "refused"),
                                             ("I agree", "refused"), ("I'm here", "refused")])
def test_a_reviewed_game_waiting_for_players_takes_only_answers_from_a_private_context_speaker(
        said: str, reply: str | None) -> None:
    games = Questions(review_sink=lambda _: None)
    RoomQuestions(games, "g", "r", "alice", review_allowed=True).command("Start a playtest game of questions")
    assert _newcomer(games, "bob").command(said) == reply
    assert games._get(("g", "r")).players == ["alice"]


@pytest.mark.parametrize(("said", "joins"), [("set a timer", False), ("what is two plus two", False),
                                             ("I know the rules", True), ("yes", True)])
def test_only_a_wish_to_join_seats_a_private_context_speaker_in_a_waiting_game(said: str, joins: bool) -> None:
    games = Questions()
    for text in ("Start the game of questions", "Two on separate devices"):
        RoomQuestions(games, "g", "r", "alice").command(text)
    assert (_newcomer(games, "bob").command(said) is not None) == joins
    assert games._get(("g", "r")).players == (["alice", "bob"] if joins else ["alice"])


def test_a_private_context_speaker_joins_a_started_game_with_a_question() -> None:
    games = Questions()
    for text in ("Start the game of questions now", "Two on separate devices"):
        RoomQuestions(games, "g", "r", "alice").command(text)
    assert games._get(("g", "r")).phase == "playing", "positive control"
    assert _newcomer(games, "bob").command("set a timer") is None
    _newcomer(games, "bob").command("Why is the sky blue?")
    assert games._get(("g", "r")).players == ["alice", "bob"]


@pytest.mark.parametrize("review", [False, True])
def test_a_finished_game_does_not_hold_back_a_private_context_speaker(review: bool) -> None:
    games = Questions(review_sink=lambda _: None)
    host = RoomQuestions(games, "g", "r", "alice", review_allowed=True)
    host.command("Start a solo questions playtest" if review else "Play the game of questions with me")
    score = games._get(("g", "r")).score
    while not score.finished:
        score.point(0)
    newcomer = _newcomer(games, "bob")
    assert newcomer.command("set a timer") is None
    newcomer.command("start the game of questions")
    assert games._get(("g", "r")).players == ["bob"], "a new game replaced the finished one"


def test_a_two_device_choice_survives_the_withdrawn_review() -> None:
    games = Questions(review_sink=lambda _: None)
    room = RoomQuestions(games, "g", "r", "alice", review_allowed=True)
    for text in ("Start a playtest game of questions", "I agree", "Two on separate devices"):
        room.command(text)
    assert "alice" in games._get(("g", "r")).consent
    assert room.phase() == "consent" and room.keep_local()[1] and room.phase() == "lobby"
    assert games._get(("g", "r")).consent == set()


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_an_answer_about_review_is_not_taken_as_one_about_the_rules(tmp_path: Path, answer: str) -> None:
    house = House(tmp_path)
    house.brain.questions._review_sink = lambda _: None

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start a solo questions playtest", account=ALICE)
            await say(s, SECRET, "private", account=ALICE)
            assert await say(s, answer, account=ALICE) == (
                "Cloud review is off for this game. Do you know the rules, or should I explain?")
            assert house.brain.questions.phase(("gw", "!r:example.org")) == "lobby"

    house.run(case)


def test_a_player_with_private_context_cannot_join_a_reviewed_game(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.brain.questions._review_sink = lambda _: None

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as b:
            await join(a, ALICE)
            await join(b, BOB)
            for text in ("Start a playtest game of questions", "I agree", "Two on separate devices"):
                await say(a, text, account=ALICE)
            await say(b, SECRET, "private", account=BOB)
            game = house.brain.questions._get(("gw", "!r:example.org"))
            assert game.review_requested and game.players == [ALICE], "positive control"
            assert "holds private content" in await say(b, "I agree", account=BOB)
            assert game.players == [ALICE] and game.exchanges == []

    house.run(case)


@pytest.mark.parametrize(("other", "hint"), [(BOB, "private"), (TINA, None)], ids=["adult", "teen"])
@pytest.mark.parametrize("start", [("Start a solo questions playtest", "I agree"), ("Play the game of questions with me",)],
                         ids=["reviewed", "plain"])
def test_someone_elses_full_game_leaves_a_private_context_speaker_their_turns(
        tmp_path: Path, start: tuple[str, ...], other: str, hint: str | None) -> None:
    house = House(tmp_path)
    house.brain.questions._review_sink = lambda _: None
    house.local.script = {"set a timer": ("set_timer", {"seconds": 600})}

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as b:
            await join(a, ALICE)
            await join(b, other)
            for text in start:
                await say(a, text, account=ALICE)
            await say(b, SECRET, hint, account=other)
            assert await say(b, "what is two plus two", account=other) == "local heard you."
            await say(b, "set a timer", account=other)
            assert len(house.labels()) == 1
            game = house.brain.questions._get(("gw", "!r:example.org"))
            assert game is not None and game.players[0] == ALICE and other not in game.players, "positive control"

    house.run(case)


def test_a_game_swapped_in_during_the_turn_is_kept_local_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same person, on a second connection, starts a new game while this turn is being played."""
    house = House(tmp_path)
    key = ("gw", "!r:example.org")
    play = RoomQuestions.command

    def swapped(self: RoomQuestions, *args: Any, **kwargs: Any) -> str | None:
        self.games.control(key, ALICE, "start", solo=True, direct=True)
        assert not self.games._get(key).local_only, "positive control"
        return play(self, *args, **kwargs)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start solo game of questions now", account=ALICE)
            await say(s, SECRET, "private", account=ALICE)
            monkeypatch.setattr(RoomQuestions, "command", swapped)
            await say(s, "Is Thursday too soon?", account=ALICE)
            assert house.brain.questions._get(key).local_only

    house.run(case)


def test_stop_still_stops_the_game_when_the_review_question_was_just_withdrawn(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.brain.questions._review_sink = lambda _: None

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start a solo questions playtest", account=ALICE)
            await say(s, SECRET, "private", account=ALICE)
            assert "Game stopped" in await say(s, "end the game", account=ALICE)
            assert house.brain.questions.phase(("gw", "!r:example.org")) is None

    house.run(case)


def test_a_mode_command_still_says_that_the_review_question_is_gone(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.brain.questions._review_sink = lambda _: None

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start a solo questions playtest", account=ALICE)
            await say(s, SECRET, "private", account=ALICE)
            reply = await say(s, "stop socratic dialogue", account=ALICE)
            assert "Socratic dialogue is off. Cloud review is off" in reply and "Do you know the rules" in reply

    house.run(case)


@pytest.mark.parametrize("how", ["tool", "invitation"])
def test_a_game_is_local_from_the_moment_it_is_created(tmp_path: Path, how: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import household.questions as questions_module
    house = House(tmp_path)
    house.local.script = {"I am bored": ("questions_game", {"action": "solo_now"})}
    created: list[bool] = []
    build = questions_module._Game

    def spy(*args: Any, **kwargs: Any) -> Any:
        game = build(*args, **kwargs)
        created.append(game.local_only)
        return game

    monkeypatch.setattr(questions_module, "_Game", spy)
    text = "I am bored" if how == "tool" else "Would you like to play a game of questions?"

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, SECRET, "private", account=ALICE)
            await say(s, text, account=ALICE)
            assert created == [True]

    house.run(case)


@pytest.mark.parametrize("text", ["stop", "start socratic dialogue"])
def test_ending_a_game_by_a_mode_command_with_private_context_sends_no_review(tmp_path: Path, text: str) -> None:
    house = House(tmp_path)
    house.brain.questions._bare_stop = "end"
    queued: list[Any] = []
    house.brain.questions._review_sink = queued.append

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            for line in ("Start a solo questions playtest", "I agree", "I know the rules", "Why is the sky blue?"):
                await say(s, line, account=ALICE)
            await say(s, SECRET, "private", account=ALICE)
            await say(s, text, account=ALICE)
            assert not house.brain.questions.exists(("gw", "!r:example.org")), "positive control: the game ended"
            assert queued == [] and house.rows()[-1][1] == "person"

    house.run(case)


def test_a_turn_known_to_hold_private_content_is_never_searched_for_remotely(tmp_path: Path) -> None:
    house = House(tmp_path)
    queries: list[str] = []
    backend = house.brain._memory_policy.backend
    backend.capabilities = lambda: {"remote": True}
    backend.search = lambda query, *a, **k: queries.append(query) or []

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, "hello")
            assert "hello" in queries, "positive control"
            queries.clear()
            await say(s, SECRET, "private")
            await say(s, "is the biopsy fasting?")
            assert queries == []

    house.run(case)


def test_a_hosted_model_is_never_used_with_private_context() -> None:
    normal = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert normal.hosted_allowed and normal.logs_text
    held = replace(normal, context_private=True)
    assert not held.hosted_allowed and not held.logs_text


# --------------------------------------------------------------------------------------------- who may read it afterwards


def test_what_a_turn_with_private_context_says_and_remembers_is_that_persons_alone(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.local.script = {"note it": ("remember", {"fact": "biopsy Thursday"})}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, "hello")
            assert {v for _, v, _ in house.rows()} == {"household"}, "positive control"
            await say(s, SECRET, "private")
            await say(s, "note it")
            await say(s, "and now?")
            later = house.rows()[2:]
            assert "biopsy Thursday" in [t for t, _, _ in later]
            assert {v for _, v, _ in later} == {"person"}

    house.run(case)


# ------------------------------------------------------------------------------------------------------- timer labels


@pytest.mark.parametrize("nested", [False, True], ids=["tool", "program"])
def test_a_timer_set_with_private_context_is_announced_without_its_label(tmp_path: Path, nested: bool) -> None:
    house = House(tmp_path, time_scale=0.0001, announce={"mode": "ha_only", "notify": "notify.phones"})
    announced: list[str] = []
    house.brain.timers._announcer = lambda text: announced.append(text) or True
    house.local.script = {"set it": ("run_program", {"code": 'print(call("set_timer", {seconds = 600, label = "biopsy"}))'})
                          if nested else TIMER}

    async def announcement() -> str:
        for _ in range(200):
            if announced:
                return announced.pop()
            await asyncio.sleep(0.01)
        raise AssertionError("the timer never rang")

    async def case() -> None:
        await house.brain.startup()
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, "set it")
            assert "biopsy" in await announcement(), "positive control: an ordinary timer is announced by name"
            await say(s, SECRET, "private")
            assert "10 minutes" in await say(s, "set it")
            assert "biopsy" not in await announcement()
            assert house.labels() == ["biopsy", "10 minutes"], "the label is not even stored"

    house.run(case)


def test_the_model_is_told_that_the_timer_has_no_name(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.local.script = {"set it": TIMER}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, "private")
            assert "no name" in await say(s, "set it")

    house.run(case)


# ------------------------------------------------------------------------------- an explicitly private turn is as before


@pytest.mark.parametrize("hint", ["private", "off_the_record"])
@pytest.mark.parametrize("private_before", [False, True])
def test_an_explicitly_private_turn_still_refuses_timers_programs_and_the_game(tmp_path: Path, web: list[str], hint: str,
                                                                               private_before: bool) -> None:
    house = House(tmp_path)
    house.local.script = {"timer": TIMER, "routine": ("run_program", {"code": "print(1)"}),
                          "play": ("questions_game", {"action": "solo_now"}), "search": ("web_search", {"query": "x"})}

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            if private_before:
                await say(s, SECRET, "private", account=ALICE)
            assert REFUSED_PRIVATE_TIMER.said in await say(s, "timer", hint, account=ALICE)
            offered = house.local.turns[-2][1]
            assert "home_assistant" in offered
            assert not offered & ({"set_timer", "run_program", "questions_game"} | NETWORK_TOOLS)
            assert REFUSED_PRIVATE_PROGRAM.said in await say(s, "routine", hint, account=ALICE)
            assert "not allowed" in await say(s, "play", hint, account=ALICE)
            assert "refused" in await say(s, "search", hint, account=ALICE)
            assert web == [] and house.labels() == []
            assert not house.brain.questions.exists(("gw", "!r:example.org"))

    house.run(case)


def test_an_explicitly_private_turn_does_not_touch_a_running_game(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "Start solo game of questions now", account=ALICE)
            await say(s, "stop", "private", account=ALICE)
            assert house.brain.questions.exists(("gw", "!r:example.org"))
            assert await say(s, None, "private", account=ALICE) == ""
            assert "hesitation" in await say(s, None, account=ALICE), "private context does not stop the clock"

    house.run(case)


def test_a_program_lists_only_what_its_turn_may_do() -> None:
    ctx = ToolContext(assistant=None, memory=None, user="Alice", session="s")  # type: ignore[arg-type]
    normal = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    held = CoreHostTools(ctx, decision=replace(normal, context_private=True)).names()
    assert "set_timer" in held and not held & NETWORK_TOOLS
    assert CoreHostTools(ctx, decision=replace(normal, mode="private")).names() == frozenset()


@pytest.mark.parametrize("ceiling", ["adult", "teen", "child", "household", "guest", "unknown"])
def test_private_context_only_ever_takes_away(ceiling: str) -> None:
    """Over every ceiling: private context removes exactly the network tools, and grants nothing the profile lacks."""
    limits = ProgramLimits()
    room = RoomQuestions(Questions(), "g", "r", "p")

    def names(d: TurnDecision) -> set[str]:
        return {t.name for t in offered_tools(decision=d, programs=limits, questions=room)}

    normal = decide_turn(ceiling=ceiling, user="Pat", mode="normal", guest_hint=False)
    held = replace(normal, context_private=True)
    assert names(held) == names(normal) - NETWORK_TOOLS
    assert ("run_program" in names(held)) == normal.allows(Cap.DEVICE_CONTROL)
    assert (normal.private_turn, normal.holds_private) == (False, False)
    assert (held.private_turn, held.holds_private) == (False, True)
    asked = replace(normal, mode="private")
    assert (asked.private_turn, asked.holds_private) == (True, True)
    assert not names(asked) & (NETWORK_TOOLS | {"set_timer", "run_program", "questions_game"})
