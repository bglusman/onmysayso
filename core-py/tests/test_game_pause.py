"""What "stop", "that's all" and the wake word do in a running game of questions: over the websocket, then the game alone."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import ALICE, voice_call

from household.config import parse_config
from household.questions import QUESTION_SCHEMA, Questions, RoomQuestions, control_in

GAME_KEY = ("gw", "!room:example.org")
KEY = ("g", "r")
PAUSING = ["stop", "Stop.", "Stop now, please.", "Please stop", "Could you stop?", "Librarian, stop", "That's all.",
           "Okay, that's all, thanks", "Librarian, that's all", "That's all, Librarian.", "that's it", "all done",
           "pause", "Pause the game.", "Pause, please", "Okay, pause the game now",
           "stop the game", "Librarian, stop the game", "Please stop the game", "Could you stop the game now?"]
RESUMING = ["continue", "Resume.", "Keep going", "Okay, continue.", "Continue the game", "Librarian, resume the game please",
            "Let's keep going"]
ENDING = ["End the game.", "Librarian, end the game", "Please end the game", "Quit the game, please", "exit the game"]


def run(coro: Any) -> None:
    asyncio.run(asyncio.wait_for(coro, 60))


def _model(body: Any) -> list[tuple[Any, ...]]:
    """The umpire calls every move a statement, so a phrase that reaches it costs a point; the router ends nothing."""
    system = body["messages"][0]["content"]
    if "Classify" in system:
        return [("text", '{"intent": "none"}')]
    if "witty player" in system:
        return [("text", '{"question": "Where were you last night?"}')]
    if "Return only JSON" in system:  # the umpire
        return [("text", '{"fault": "statement"}')]
    return [("text", "An ordinary answer.")]


def _table(clock: Any = None, **settings: Any) -> tuple[Questions, RoomQuestions, RoomQuestions]:
    """Two people on two devices, one question asked, the second to answer."""
    games = Questions(**({"clock": clock} if clock else {}), **settings)
    first, second = RoomQuestions(games, *KEY, "first"), RoomQuestions(games, *KEY, "second")
    for room, line in ((first, "Start the game of questions"), (first, "Two on separate devices"),
                       (first, "I know the rules"), (second, "I know the rules"), (first, "Why do you ask?")):
        room.command(line, lambda *a, **k: "ok")
    assert games.phase(KEY) == "playing" and games._games[KEY].turn == "second"
    return games, first, second


def _no_judge(*args: Any, **kwargs: Any) -> str:
    raise AssertionError("this was judged as a move")


# ------------------------------------------------------------------------------------------ real turns

@pytest.mark.parametrize("phrase", PAUSING)
def test_a_bare_stop_or_a_closer_pauses_and_the_game_goes_on_where_it_was(tmp_path: Path, phrase: str) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, llm):
            question = await call.say("Would you like to play a game of questions?")
            games = kept[0].questions
            game = games._games[GAME_KEY]
            before = (game.turn, game.previous, set(game.used), list(game.score.points))
            assert await call.say(phrase) == "Paused."
            assert llm.seen == []  # at once: no model decides what "stop" means
            assert games.timeout(GAME_KEY, ALICE) == ""  # silence costs nothing now
            assert await call.say("turn off the office lights.") == "Okay, office lights off."
            asked = len(llm.seen)
            assert await call.say("I like blue") == "An ordinary answer."
            assert len(llm.seen) == asked + 1  # the game's router is not asked about it first
            assert await call.say("continue the game") == f"Back to the game. Player 1, the question was: {question}"
            assert (game.turn, game.previous, game.used, game.score.points) == before
            assert "Librarian leads, fifteen love." in await call.say("I like blue")  # a move again

    run(case())


def test_a_second_stop_keeps_the_game_and_says_how_to_end_it(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            assert await call.say("stop") == "Paused."
            for phrase in ("stop", "stop the game"):
                assert await call.say(phrase) == "The game is paused. Say end the game to finish it."
            assert await call.say("end the game") == "Game stopped."
            assert not kept[0].questions.exists(GAME_KEY)

    run(case())


def test_the_site_can_choose_that_a_bare_stop_ends_the_game(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append, questions_stop="end") as (call, _, _llm):
            for phrase in ("stop", "that's all"):
                await call.say("Would you like to play a game of questions?")
                assert await call.say(phrase) == "Game stopped."
                assert not kept[0].questions.exists(GAME_KEY)
            await call.say("Would you like to play a game of questions?")
            assert await call.say("pause the game") == "Paused."  # named outright, whatever the setting

    run(case())


@pytest.mark.parametrize("phrase", ["Librarian", "Hey Librarian.", "Um, librarian?"])
def test_the_wake_word_alone_is_not_a_move(tmp_path: Path, phrase: str) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, llm):
            await call.say("Would you like to play a game of questions?")
            game = kept[0].questions._games[GAME_KEY]
            assert await call.say(phrase) == "Yes?"
            assert llm.seen == [] and game.score.points == [0, 0] and not game.paused

    run(case())


def test_learning_mode_ends_a_paused_game(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            await call.say("stop")
            assert "Socratic dialogue is on" in await call.say("Start learning mode")
            assert not kept[0].questions.exists(GAME_KEY)

    run(case())


def test_other_ways_out_still_end_a_running_game_but_are_ordinary_words_while_it_is_paused(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            assert await call.say("cancel") == "Game stopped."
            await call.say("Would you like to play a game of questions?")
            await call.say("stop")
            assert await call.say("cancel") == "An ordinary answer."
            assert kept[0].questions.exists(GAME_KEY)

    run(case())


@pytest.mark.parametrize("bad", ["", "stop", True, None])
def test_an_unknown_setting_is_a_startup_error(bad: Any, tmp_path: Path) -> None:
    raw = {"version": 1, "state_dir": str(tmp_path), "devices": [], "llm": {"url": "http://127.0.0.1:1/v1", "model": "x"},
           "ha": {"url": "http://127.0.0.1:1", "dry_run": True}}
    assert parse_config(raw, environ={}).questions_stop == "pause"
    assert parse_config({**raw, "questions_stop": "end"}, environ={}).questions_stop == "end"
    with pytest.raises(ValueError, match="questions_stop"):
        parse_config({**raw, "questions_stop": bad}, environ={})


OTHER = ["play some jazz", "pause the music", "resume the music", "stop the music", "continue the recipe", "pause the timer"]


def test_after_another_request_the_model_is_told_of_the_pause_and_decides(tmp_path: Path) -> None:
    prompts: list[str] = []

    def model(body: Any) -> list[tuple[Any, ...]]:
        said = body["messages"][-1]
        prompts.append(body["messages"][0]["content"])
        if said["role"] == "user" and said["content"] == "resume":
            return [("text", "The music, or the game?")]
        if said["role"] == "user" and said["content"] == "the game":
            return [("call", "questions_game", {"action": "resume"})]
        return _model(body)

    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            games = kept[0].questions
            await call.say("stop")
            await call.say("play some jazz")
            assert await call.say("stop") == "An ordinary answer." and games.paused(GAME_KEY)
            assert await call.say("resume") == "The music, or the game?" and games.paused(GAME_KEY)
            assert "A game of questions was paused less than a minute ago." in prompts[-1]
            await call.say("the game")
            assert games.in_play(GAME_KEY)
            assert await call.say("stop") == "Paused."  # a new pause starts clean
            assert await call.say("end the game") == "Game stopped."
            await call.say("I like blue")
            assert "was paused" not in prompts[-1]

    run(case())


def test_the_game_named_outright_needs_no_model_whatever_came_since(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, _model) as (call, _, llm):
            await call.say("Would you like to play a game of questions?")
            for phrase, answer in (("continue the game", "Back to the game."), ("end the game", "Game stopped.")):
                await call.say("stop")
                await call.say("play some jazz")
                asked = len(llm.seen)
                assert (await call.say(phrase)).startswith(answer) and len(llm.seen) == asked

    run(case())


@pytest.mark.parametrize("line, intent, still_paused", [
    ("turn off the game on the TV", "stop", True), ("I want to play our game", "start_solo", False)])
def test_what_the_router_says_neither_ends_nor_replaces_a_paused_game(
        tmp_path: Path, line: str, intent: str, still_paused: bool) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        if "Classify" in body["messages"][0]["content"]:
            return [("text", json.dumps({"intent": intent}))]
        return _model(body)

    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            games = kept[0].questions
            game = games._games[GAME_KEY]
            await call.say("stop")
            await call.say(line)
            assert games._games[GAME_KEY] is game and game.paused is still_paused

    run(case())


def test_hanging_up_ends_a_paused_game(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            await call.say("stop")
            assert kept[0].questions.paused(GAME_KEY)
        assert not kept[0].questions.exists(GAME_KEY)

    run(case())


# ------------------------------------------------------------------------------------------ the game alone

@pytest.mark.parametrize("phrase", OTHER)
def test_other_things_are_not_the_games_to_pause_or_resume(phrase: str) -> None:
    assert control_in(phrase) is None
    _, first, second = _table()
    second.command(phrase, lambda *a, **k: "ok")
    assert first.active()
    first.command("stop")
    assert second.command(phrase, _no_judge) is None and first.paused()


def test_a_closer_with_a_question_mark_is_still_a_closer() -> None:
    _, _, second = _table()
    assert second.command("That's all?", _no_judge) == "Paused."


@pytest.mark.parametrize("phrase", ["stop", "continue"])
def test_an_old_pause_no_longer_owns_the_bare_words(phrase: str) -> None:
    now = [0.0]
    games, first, _ = _table(clock=lambda: now[0])
    first.command("stop")
    now[0] = 179.0
    assert first.command(phrase, _no_judge) is not None
    games, first, _ = _table(clock=lambda: now[0])
    first.command("stop")
    now[0] += 181.0
    assert first.command(phrase, _no_judge) is None and first.paused()
    assert "paused 3 minutes ago" in first.paused_note()
    assert RoomQuestions(games, *KEY, "stranger").paused_note() == ""
    assert first.run({"action": "resume"}).startswith("Back to the game.")
    assert first.paused_note() == ""


def test_the_resume_action_without_a_game_is_a_failure() -> None:
    assert '"resume"' in json.dumps(QUESTION_SCHEMA)
    assert RoomQuestions(Questions(), *KEY, "p").run({"action": "resume"}) == "There is no game of yours to go on with."


@pytest.mark.parametrize("line", ["play the Red Sox game", "what's the score of the match on TV", "play a movie review podcast"])
@pytest.mark.parametrize("word", ["stop", "stop playing", "quit"])
def test_other_requests_that_mention_a_game_or_a_score_are_other_requests(line: str, word: str) -> None:
    _, first, second = _table()
    first.command("stop")
    first.heard(line)
    assert second.command(word, _no_judge) is None and first.paused()


@pytest.mark.parametrize("move", ["Would you quit?", "Can you quit?", "Could you stop playing?"])
def test_a_polite_question_that_does_not_name_the_game_is_a_move(move: str) -> None:
    games, _, second = _table()
    assert second.command(move, lambda *a, **k: "ok") == "" and games._games[KEY].turn == "first"


@pytest.mark.parametrize("phrase", ["continue the game of questions", "Resume the questions game", "continue with our game"])
def test_longer_names_for_the_game_resume_it(phrase: str) -> None:
    _, first, second = _table()
    first.command("stop")
    first.heard("play some jazz")
    assert (second.command(phrase, _no_judge) or "").startswith("Back to the game.")


@pytest.mark.parametrize("line", ["play the game of questions with me", "play questions with two people on this phone",
                                  "start solo game of questions now"])
def test_a_start_phrase_does_not_silently_replace_a_paused_game(line: str) -> None:
    games, first, _ = _table()
    game = games._games[KEY]
    first.command("stop")
    assert (first.command(line) or "").startswith("The game is paused.") and games._games[KEY] is game
    assert first.run({"action": "solo"}).startswith("The game is paused.")  # nor does the model


@pytest.mark.parametrize("solo, local_only, quoted", [(True, False, True), (True, True, False), (False, False, False)])
def test_with_a_cloud_model_only_the_players_own_open_question_is_repeated(solo: bool, local_only: bool, quoted: bool) -> None:
    games, first, second = _table()
    games._games[KEY].solo, games._games[KEY].local_only = solo, local_only
    cloud = RoomQuestions(games, *KEY, "second", hosted=True)
    for resume in (lambda: cloud.command("continue"), lambda: cloud.run({"action": "resume"})):
        first.command("stop")
        assert ("Why do you ask?" in (resume() or "")) is quoted
    assert ("Why do you ask?" in (cloud.command("continue") or "")) is quoted  # said while it runs


def test_a_private_turn_counts_as_something_else_and_hears_nothing_of_the_game(tmp_path: Path) -> None:
    prompts: list[str] = []

    def model(body: Any) -> list[tuple[Any, ...]]:
        prompts.append(body["messages"][0]["content"])
        return _model(body)

    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, model, before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            await call.say("stop")
            await call.say("what is a good name for a cat", "private")
            assert "was paused" not in prompts[-1]
            await call.say("stop")
            assert kept[0].questions.paused(GAME_KEY) and "was paused" in prompts[-1]

    run(case())


@pytest.mark.parametrize("intent", ["start_solo", "start_unknown"])
def test_a_new_game_can_replace_the_players_own_paused_one(intent: str) -> None:
    room = RoomQuestions(Questions(), *KEY, "human")
    room.command("Start solo game of questions now")
    game = room.games._games[KEY]
    room.command("stop")
    room.command("Start a new game", intent=intent)
    assert room.games._games[KEY] is not game


@pytest.mark.parametrize("phrase", RESUMING)
def test_words_that_resume(phrase: str) -> None:
    _, first, second = _table()
    assert first.command("stop") == "Paused."
    assert second.command(phrase, _no_judge) == "Back to the game. Player 2, the question was: Why do you ask?"
    assert second.active()


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("phrase", ENDING)
def test_words_that_end_it_paused_or_not(phrase: str, paused: bool) -> None:
    games, first, second = _table()
    if paused:
        assert first.command("stop") == "Paused."
    assert second.command(phrase, _no_judge) == "Game stopped." and not games.exists(KEY)


def test_any_player_may_pause_and_nobody_else_can_touch_the_game() -> None:
    games, first, second = _table()
    stranger = RoomQuestions(games, *KEY, "stranger")
    for phrase in ("stop", "that's all", "pause"):
        assert stranger.command(phrase, _no_judge) == "Only a player can pause this game."
    assert first.active() and "stranger" not in games._games[KEY].players
    assert first.command("stop") == "Paused."  # not the one whose turn it is
    assert stranger.command("continue", _no_judge) is None and first.paused()
    assert stranger.command("stop", _no_judge) is None
    assert stranger.command("Start the game of questions") == "Someone else's game is paused here. A player has to stop it first."
    assert stranger.command("stop the game", _no_judge) == "Only a player can stop this game."
    assert stranger.command("I like blue", _no_judge) is None  # and their ordinary requests are not refused
    assert first.paused()


def test_a_newcomer_does_not_take_the_free_seat_with_a_closer() -> None:
    games = Questions()
    first, newcomer = RoomQuestions(games, *KEY, "first"), RoomQuestions(games, *KEY, "newcomer")
    for line in ("Start the game of questions now", "Two on separate devices", "Why do you ask?"):
        first.command(line, lambda *a, **k: "ok")
    assert games.phase(KEY) == "playing"
    assert newcomer.command("That's all", _no_judge) == "Only a player can pause this game."
    assert games._games[KEY].players == ["first"]
    assert first.command("stop") == "Paused."
    assert first.command("continue") == "Back to the game. Waiting for the other player."


def test_nothing_said_while_paused_is_a_move_and_the_score_can_be_asked() -> None:
    games, first, second = _table()
    first.command("stop")
    for line in ("Why not?", "I like blue", "that's all", "stop listening", "Librarian", "pause", "fault", "Um"):
        assert second.command(line, _no_judge) is None
    assert "Games 0 to 0" in (second.command("What is the score?") or "")
    assert second.paused() and games._games[KEY].turn == "second" and games._games[KEY].score.points == [0, 0]
    assert games.timeout(KEY, "second") == ""


def test_a_paused_game_is_forgotten_after_the_idle_time() -> None:
    now = [0.0]
    games, first, _ = _table(clock=lambda: now[0])
    now[0] = 3000.0
    assert first.command("stop") == "Paused."
    now[0] = 6600.0  # counted from the pause
    assert first.paused()
    first.command("turn off the light")  # other talk does not keep it alive
    now[0] = 6601.0
    assert not first.paused() and first.command("continue") is None
    now[0] = 0.0
    games, first, _ = _table(clock=lambda: now[0])
    first.command("stop")
    now[0] = 3000.0
    first.command("continue the game")
    now[0] = 6000.0  # and going on counts as play
    assert first.active()


@pytest.mark.parametrize("while_judging", ["stop", "that's all"])
def test_a_move_being_judged_when_the_game_is_paused_does_not_count(while_judging: str) -> None:
    games, first, second = _table()

    def judge(*args: Any, **kwargs: Any) -> str:
        assert first.command(while_judging) == "Paused."
        return "statement"

    assert second.command("I like blue", judge) == ""
    assert games._games[KEY].score.points == [0, 0] and first.paused()


def test_a_pause_while_the_assistant_thinks_gives_the_serve_back() -> None:
    games = Questions()
    room = RoomQuestions(games, *KEY, "human")
    room.command("Start solo game of questions now")

    def opponent(previous: str) -> str:
        assert room.command("stop") == "Paused."
        return "Where were you?"

    assert room.command("Why do you ask?", lambda *a, **k: "ok", opponent) == ""
    assert room.command("continue") == "Back to the game. Player 1, serve with a question."
    assert games._games[KEY].turn == "human"


def test_the_setup_has_nothing_to_keep_so_a_bare_stop_ends_it() -> None:
    for phrase in ("stop", "that's all"):
        room = RoomQuestions(Questions(), *KEY, "p")
        assert "Who is playing" in (room.command("Start the game of questions") or "")
        for word in ("continue", "pause", "Librarian"):
            assert "Say one with Librarian" in (room.command(word) or "")
        assert room.command(phrase) == "Game stopped." and not room.active()


def test_asking_to_start_while_paused_says_how_to_go_on_and_an_invitation_starts_afresh() -> None:
    games, first, _ = _table()
    first.command("stop")
    assert first.command("Start the game of questions") == "The game is paused. Say continue the game, or end the game."
    assert not first.may_invite()  # another person is in it
    solo = RoomQuestions(Questions(), *KEY, "human")
    solo.command("Start solo game of questions now")
    solo.command("stop")
    assert (solo.command("Would you like to play a game of questions?") or "").endswith("?") and solo.active()


def test_a_resume_word_in_a_running_game_repeats_the_question_but_a_question_is_a_move() -> None:
    _, _, second = _table()
    assert second.command("continue", _no_judge) == "Back to the game. Player 2, the question was: Why do you ask?"
    stranger = RoomQuestions(second.games, *KEY, "stranger")
    assert stranger.command("continue", _no_judge) == "This game already has two players."
    assert second.command("Keep going?", lambda *a, **k: "ok") == ""
    assert second.command("stop") == "Paused."
    assert (second.command("Continue?", _no_judge) or "").startswith("Back to the game.")


def test_a_transcript_with_no_words_is_not_taken_for_the_wake_word() -> None:
    _, _, second = _table()
    assert "Fault, silence" in (second.command("?!") or "")


def test_a_paused_game_with_a_cloud_review_does_not_refuse_other_requests_and_the_review_can_be_withdrawn() -> None:
    games, first, second = _table()
    games._games[KEY].review_requested = True
    allowed = RoomQuestions(games, *KEY, "first", review_allowed=True)
    assert second.command("turn off the light") == second.review_refusal
    assert first.command("stop") == "Paused."
    assert second.command("turn off the light") is None
    assert "Review withdrawn" in (allowed.command("withdraw review") or "")
    assert not games._games[KEY].review_requested


def test_asking_for_the_game_in_other_words_goes_on_with_the_paused_one(tmp_path: Path) -> None:
    phases: list[str] = []

    def model(body: Any) -> list[tuple[Any, ...]]:
        if "Classify" in body["messages"][0]["content"]:
            phases.append(json.loads(body["messages"][1]["content"])["phase"])
            return [("text", '{"intent": "start_unknown"}')]
        return _model(body)

    async def case() -> None:
        async with voice_call(tmp_path, model) as (call, _, _llm):
            question = await call.say("Would you like to play a game of questions?")
            await call.say("stop")
            assert await call.say("I want to get back to our game") == f"Back to the game. Player 1, the question was: {question}"
            assert phases == ["paused"]

    run(case())


def test_a_pause_after_an_upheld_challenge_keeps_the_assistant_quiet() -> None:
    games = Questions()
    room = RoomQuestions(games, *KEY, "human")
    room.command("Start solo game of questions now")
    room.command("Why do you ask?", lambda *a, **k: "ok", lambda previous: "I wonder why?")
    games._games[KEY].score.server = 1  # the point goes to the player, the serve to the assistant

    def opponent(previous: str) -> str:
        assert room.command("stop") == "Paused."
        return "Where were you?"

    assert room.command("Fault", lambda *a, **k: "statement", opponent) == ""
    assert room.command("continue") == "Back to the game. Player 1, serve with a question."
