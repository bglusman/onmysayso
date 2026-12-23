"""Getting out of a game of questions, words that are too few to be a move, and a second ruling: over the websocket, then the
game alone. The client is deaf while a reply is spoken and just after it, so the first word of a line is often lost."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import ALICE, voice_call

from household.questions import Questions, RoomQuestions, is_stop

GAME_KEY = ("gw", "!room:example.org")
KEY = ("g", "r")
HEARD = "keeps the red kite in a box under the stairs."


def run(coro: Any) -> None:
    asyncio.run(asyncio.wait_for(coro, 60))


def _ok(*args: Any, **kwargs: Any) -> str:
    return "ok"


def _statement(*args: Any, **kwargs: Any) -> str:
    return "statement"


def _no_judge(*args: Any, **kwargs: Any) -> str:
    raise AssertionError("this was judged as a move")


def _model(question: bool = True, asked: list[Any] | None = None) -> Any:
    """The umpire calls every move a statement; ``question`` is its answer when the ruling is disputed."""
    def model(body: Any) -> list[tuple[Any, ...]]:
        system = body["messages"][0]["content"]
        if "Classify" in system:
            return [("text", '{"intent": "none"}')]
        if "witty player" in system:
            return [("text", '{"question": "Who asked you to decide?"}')]
        if "Return only JSON" in system:
            data = json.loads(body["messages"][1]["content"])
            if "heard" in data:
                if asked is not None:
                    asked.append((system, data))
                return [("text", json.dumps({"said": f"Who {data['heard']}?" if question else data["heard"], "question": question}))]
            return [("text", json.dumps({"fault": "none" if data["reply"].endswith("?") else "statement"}))]
        return [("text", "An ordinary answer.")]
    return model


def _solo(question: str = "Where were you?") -> tuple[Questions, RoomQuestions]:
    """One person against the assistant, who has to answer ``question``."""
    games = Questions()
    room = RoomQuestions(games, *KEY, "human")
    room.command("Start solo game of questions now")
    assert (room.command("Why do you ask?", _ok, lambda previous: question) or "").endswith(question)
    return games, room


def _table(**settings: Any) -> tuple[Questions, RoomQuestions, RoomQuestions]:
    """Two people on two devices, one question asked, the second to answer."""
    games = Questions(**settings)
    first, second = RoomQuestions(games, *KEY, "first"), RoomQuestions(games, *KEY, "second")
    for room, line in ((first, "Start the game of questions"), (first, "Two on separate devices"),
                       (first, "I know the rules"), (second, "I know the rules"), (first, "Why do you ask?")):
        room.command(line, _ok)
    return games, first, second


def _state(games: Questions) -> tuple[Any, ...]:
    game = games._games[KEY]
    return (game.turn, game.previous, set(game.used), [dict(m) for m in game.recent_moves], game.score.server,
            list(game.score.points), list(game.score.games), list(game.score.sets), list(game.score.set_scores))


# ------------------------------------------------------------------------------------------ the live session

def test_the_session_in_which_nobody_could_stop_or_challenge(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        asked: list[Any] = []
        async with voice_call(tmp_path, _model(asked=asked), before=kept.append) as (call, _, llm):
            first = await call.say("Would you like to play a game of questions?")
            game = kept[0].questions._games[GAME_KEY]
            assert await call.say(HEARD) == "Fault, a statement. Librarian leads, fifteen love. Your serve."
            reply = await call.say("That was a question.")
            assert reply.startswith("Overturned. The point goes back. ")
            assert game.score.points[1] == 0 and len(asked) == 1
            system, data = asked[0]
            assert data == {"previous": first, "heard": HEARD}
            assert "loses the first word" in system
            points, seen = list(game.score.points), len(llm.seen)
            assert await call.say("up.") == "Do you want to stop?"
            assert (await call.say("no")).startswith("Back to the game. Player 1,")
            assert await call.say("the game.") == "Paused."
            assert game.score.points == points and len(llm.seen) == seen  # no model was needed for any of it
            assert await call.say("end the game") == "Game stopped."

    run(case())


def test_a_disputed_ruling_that_stands_changes_nothing(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model(False), before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            game = kept[0].questions._games[GAME_KEY]
            await call.say(HEARD)
            for claim in ("challenge", "I appeal."):  # no limit
                assert await call.say(claim) == "The fault stands. It did not ask anything. Your serve."
                assert game.score.points == [0, 1]

    run(case())


# ------------------------------------------------------------------------------------------ getting out

@pytest.mark.parametrize("phrase", ["the game", "The game.", "game", "playing", "this game", "playing the game", "the game, please",
                                    "enough", "That's enough.", "No more.", "I've had enough", "Let's stop.", "to stop",
                                    "I'd like to stop playing", "Can we stop the game?", "let's stop the game"])
def test_the_end_of_a_stop_phrase_pauses_as_stop_does(phrase: str) -> None:
    games, _, second = _table()
    before = _state(games)
    assert second.settles(phrase)
    assert second.command(phrase, _no_judge) == "Paused." and _state(games) == before
    ended, _, second = _table(bare_stop="end")
    assert second.command(phrase, _no_judge) == "Game stopped." and not ended.exists(KEY)


@pytest.mark.parametrize("phrase", ["give up", "I give up.", "I quit.", "I want to quit", "I'm done", "to end the game",
                                    "Let's end the game", "Can we end the game?", "I want to end the game, please"])
def test_other_ways_to_say_it_end_the_game(phrase: str) -> None:
    games, _, second = _table()
    assert second.settles(phrase)
    assert second.command(phrase, _no_judge) == "Game stopped." and not games.exists(KEY)


@pytest.mark.parametrize("phrase", ["up", "Done.", "the game?", "Playing?", "Give up?", "Enough?", "No more?"])
def test_what_may_be_something_else_is_asked_about(phrase: str) -> None:
    for answer, reply in (("yes", "Paused."), ("Yeah, please.", "Paused."), ("please", "Paused."), ("stop", "Paused."),
                          ("no", "Back to the game. Player 2, the question was: Why do you ask?"),
                          ("No, keep playing.", "Back to the game. Player 2, the question was: Why do you ask?")):
        games, _, second = _table()
        before = _state(games)
        assert second.settles(phrase)
        assert second.command(phrase, _no_judge) == "Do you want to stop?"
        assert second.settles(answer)
        assert second.command(answer, _no_judge) == reply and _state(games) == before


def test_a_move_after_the_offer_is_a_move_and_the_offer_is_over() -> None:
    games, _, second = _table()
    second.command("up", _no_judge)
    assert second.command("Why shouldn't I?", _ok) == "" and games._games[KEY].turn == "first"
    assert not second.settles("yes")
    games, first, second = _table()
    second.command("up", _no_judge)
    second.command("stop")
    second.command("continue")
    assert "Fault, a statement" in (second.command("yes", _statement) or "")


def test_silence_after_the_offer_pauses_and_costs_nothing() -> None:
    games, _, second = _table()
    second.command("up", _no_judge)
    assert games.timeout(KEY, "second") == "Paused." and games._games[KEY].score.points == [0, 0]


@pytest.mark.parametrize("move", ["Would you quit?", "Would you give up?", "Do you want to stop?", "Is that enough?",
                                  "What is the game?", "Who is playing?"])
def test_questions_about_stopping_are_still_moves(move: str) -> None:
    games, _, second = _table()
    assert not is_stop(move) and not second.settles(move)
    assert second.command(move, _ok) == "" and games._games[KEY].turn == "first"


def test_a_stranger_does_not_stop_the_game_with_the_end_of_a_phrase() -> None:
    games, first, _ = _table()
    stranger = RoomQuestions(games, *KEY, "stranger")
    for phrase in ("the game", "up", "blue"):
        assert not stranger.settles(phrase)
        assert stranger.command(phrase, _no_judge) == "This game already has two players."
    assert first.active()


def test_the_end_of_a_phrase_does_not_stop_the_setup_or_a_game_already_paused() -> None:
    room = RoomQuestions(Questions(), *KEY, "p")
    room.command("Start the game of questions")
    assert "Say one with Librarian" in (room.command("the game") or "") and room.active()
    _, first, _ = _table()
    first.command("stop")
    first.heard("the game")
    assert first.command("the game") == "The game is paused. Say end the game to finish it."
    first.heard("play some jazz")
    first.heard("the game")
    assert first.command("the game") is None  # it may be about something else: the model decides


# ------------------------------------------------------------------------------------------ too little to be a move

@pytest.mark.parametrize("words, heard", [("blue.", "blue"), ("the kitchen", "the kitchen"), ("It's.", "It's")])
def test_a_fragment_costs_nothing_and_the_second_offers_to_stop(words: str, heard: str) -> None:
    games, _, second = _table()
    before = _state(games)
    assert second.command(words, _no_judge) == f'I only caught "{heard}". Go again.'
    assert second.command(words, _no_judge) == f'I only caught "{heard}". Do you want to stop?'
    assert _state(games) == before
    assert second.command("yes", _no_judge) == "Paused."


def test_only_fragments_in_a_row_count() -> None:
    _, first, second = _table()
    assert "Go again" in (second.command("blue", _no_judge) or "")
    assert second.command("Why shouldn't I?", _ok) == ""
    assert "Go again" in (first.command("blue", _no_judge) or "")


@pytest.mark.parametrize("line", ["I like blue.", "I disagree.", "It's true", "No.", "Yes", "Maybe.", "No thanks", "Of course.",
                                  "The kitchen is blue."])
def test_a_whole_answer_is_still_a_fault(line: str) -> None:
    _, _, second = _table()
    assert (second.command(line, _statement) or "").startswith("Fault, a statement.")


@pytest.mark.parametrize("line", ["Says who?", "says who", "Really?", "why not", "So what"])
def test_a_short_question_is_a_move(line: str) -> None:
    games, _, second = _table()
    assert second.command(line, _ok) == "" and games._games[KEY].turn == "first"


def test_a_filler_is_still_hesitation_and_a_protest_on_the_serve_is_no_answer() -> None:
    _, _, second = _table()
    assert "Fault, hesitation" in (second.command("Um.", _no_judge) or "")
    games, room = _solo()
    room.command("I like blue.", _statement)
    assert room.command("No!", _no_judge) == 'I only caught "No". Go again.'
    assert games._games[KEY].score.points == [0, 1]


def test_a_fragment_out_of_turn_or_from_a_newcomer_takes_no_seat() -> None:
    _, first, _ = _table()
    assert first.command("blue", _no_judge) == "Wait for the other player's turn."
    games = Questions()
    alone, newcomer = RoomQuestions(games, *KEY, "first"), RoomQuestions(games, *KEY, "newcomer")
    for line in ("Start the game of questions now", "Two on separate devices", "Why do you ask?"):
        alone.command(line, _ok)
    newcomer.command("blue", _no_judge)
    assert games._games[KEY].players == ["first"]


# ------------------------------------------------------------------------------------------ a second ruling

@pytest.mark.parametrize("claim", ["That was a question.", "was a question", "a question", "No, that was a question!", "challenge",
                                   "Challenge that", "I challenge the ruling", "Challenge: that was a question", "objection",
                                   "I appeal", "appeal", "I want to appeal", "No it wasn't.", "it wasn't", "That's not fair",
                                   "That was not a fault", "not a fault", "I asked a question", "the ruling"])
def test_an_overturned_ruling_puts_the_game_back_and_plays_on(claim: str) -> None:
    games, room = _solo()
    room.command("I like blue.", _statement)  # an earlier point stays lost
    assert (room.command("Why now?", _ok, lambda previous: "Is it late?") or "") == "Is it late?"
    before = _state(games)
    assert "thirty love" in (room.command(HEARD, _statement) or "")
    calls: list[Any] = []

    def judge(previous: str, reply: str, claim: str | None = None, ruling: str | None = None) -> str:
        calls.append((previous, reply, claim, ruling))
        return "ok"

    assert room.settles(claim)
    assert room.command(claim, judge, lambda previous: "Who is asking?") == "Overturned. The point goes back. Who is asking?"
    assert calls[0] == ("Is it late?", HEARD, claim, "a statement")
    after = _state(games)
    assert after[4:] == before[4:]  # score and serve
    assert (after[0], after[1]) == ("human", "Who is asking?")
    assert [(m["reply"], m["fault"]) for m in after[3][len(before[3]):]] == [(HEARD, None), ("Who is asking?", None)]
    assert not room.settles(claim)  # decided


def test_an_overturned_ruling_gives_back_a_game_that_it_ended() -> None:
    games, _, second = _table()
    game = games._games[KEY]
    game.score.points, game.score.games = [3, 0], [5, 2]
    before = _state(games)
    assert second.command(HEARD, _statement) == (
        "Fault, a statement. Set to Player 1, 6 to 2. Player 1 leads, 1 set to 0. Player 2, your serve.")
    assert game.used == set()
    assert second.command("I appeal", _ok) == "Overturned. The point goes back. Player 1, your turn."
    after = _state(games)
    assert after[4:] == before[4:] and before[2] < after[2] and after[:2] == ("first", HEARD)


def test_the_assistants_serve_after_a_fault_is_undone_with_it() -> None:
    games, room = _solo()
    games._games[KEY].score.server = 1
    reply = room.command(HEARD, lambda previous, line, **k: "statement" if line == HEARD else "ok", lambda previous: "Is it late?")
    assert reply == "Fault, a statement. Librarian leads, fifteen love. Is it late?"
    seen: list[str] = []
    assert room.command("challenge", _ok, lambda previous: seen.append(previous) or "Says who?") == (
        "Overturned. The point goes back. Says who?")
    assert seen == [HEARD] and "is it late" not in games._games[KEY].used


def test_with_an_open_move_of_the_other_side_fault_is_about_that_one() -> None:
    def table() -> tuple[Questions, RoomQuestions]:
        games, room = _solo()
        games._games[KEY].score.server = 1
        room.command(HEARD, lambda previous, line, **k: "statement" if line == HEARD else "ok", lambda previous: "Is it late?")
        return games, room

    for claim in ("fault", "Fault, off topic", "challenge, off topic"):
        _, room = table()
        assert room.command(claim, lambda previous, line, **k: "ok" if line == "Is it late?" else "statement") == (
            "Challenge rejected. The move stands. Play on.")
    for claim in ("challenge", "challenge, that was a question"):
        _, room = table()
        assert room.command(claim, _statement) == "The fault stands. It did not ask anything. Your turn."


@pytest.mark.parametrize("line, verdict, reason", [
    ("I like blue.", "statement", "It did not ask anything."),
    ("What color is Mars?", "non sequitur", "It did not follow from the question before it."),
    ("Um, where were you?", "hesitation", "It started with a filler word."),
    ("Who do you think you are!", "rhetoric", "It could not be answered."),
    ("I like blue.", None, "The umpire could not look at it again.")])
def test_a_ruling_that_stands_gets_one_short_reason(line: str, verdict: str | None, reason: str) -> None:
    games, room = _solo()
    room.command(line, lambda *a, **k: verdict or "statement")
    before = _state(games)
    assert room.command("I appeal", lambda *a, **k: verdict) == f"The fault stands. {reason} Your serve."
    assert _state(games) == before


def test_an_exact_repeat_and_silence_need_no_second_opinion() -> None:
    games, room = _solo()
    room.command("Why do you ask?", _no_judge)
    assert room.command("I appeal", _no_judge) == "The fault stands. It was already asked in this game. Your serve."
    games.timeout(KEY, "human")
    assert room.command("that was a question", _no_judge) == "The fault stands. I heard nothing in time. Your serve."
    assert games._games[KEY].score.points == [0, 2]


def test_a_ruling_is_open_only_until_the_next_move_and_only_to_its_player() -> None:
    _, first, second = _table()
    second.command("I like blue.", _statement)
    assert first.command("that was a question", _no_judge) == "Only Player 2 can challenge that ruling."
    assert first.command("Shall we go on?", _ok) == ""
    assert not second.settles("that was a question")
    assert (second.command("that was a question", _statement) or "").startswith("Fault, a statement.")


def test_a_fault_the_other_side_called_can_be_disputed_too() -> None:
    games, first, second = _table()
    before = _state(games)
    assert "Player 2 leads, fifteen love." in (second.command("fault, that was a statement", _statement) or "")
    assert first.command("that was a question", _ok) == "Overturned. The point goes back. Player 2, your turn."
    assert _state(games) == before


def test_on_a_shared_microphone_the_faulted_player_disputes_and_the_other_answers() -> None:
    games = Questions()
    room = RoomQuestions(games, *KEY, "shared")
    for line in ("Start a two player game of questions on this device now", "Player 2 here", "Why do you ask?"):
        room.command(line, _ok)
    room.command(HEARD, _statement)  # Player 2
    assert room.command("challenge", _ok) == "Overturned. The point goes back. Player 1, your turn."
    assert games._games[KEY].previous == HEARD and games._games[KEY].score.points == [0, 0]


def test_a_move_made_while_the_ruling_is_looked_at_again_wins() -> None:
    games, first, second = _table()
    second.command("I like blue.", _statement)

    def judge(*args: Any, **kwargs: Any) -> str:
        assert first.command("Shall we go on?", _ok) == ""
        return "ok"

    assert second.command("I appeal", judge) == "The game changed. The challenge was not judged."
    assert games._games[KEY].score.points == [1, 0]


def test_a_withdrawn_review_does_not_come_back_with_an_overturned_ruling() -> None:
    games, first, second = _table()
    game = games._games[KEY]
    game.review_requested = True
    allowed = RoomQuestions(games, *KEY, "second", review_allowed=True)
    allowed.command("Why shouldn't I?", _ok)
    RoomQuestions(games, *KEY, "first", review_allowed=True).command("I like blue.", _statement)
    assert [e["fault"] for e in game.exchanges] == [None, "a statement"]
    RoomQuestions(games, *KEY, "first", review_allowed=True).command("I appeal", _ok)
    assert [e["fault"] for e in game.exchanges] == [None, None]
    allowed.command("I like red.", _statement)
    assert "Review withdrawn" in (allowed.command("withdraw review") or "")
    allowed.command("I appeal", _ok)
    assert game.exchanges == []


def test_the_second_ruling_never_goes_to_the_hosted_judge(tmp_path: Path) -> None:
    hosted: list[str] = []

    class Hosted:
        def judge(self, previous: str, reply: str, facts: Any) -> str:
            hosted.append(reply)
            return "statement"

    async def case() -> None:
        kept: list[Any] = []

        def before(brain: Any) -> None:
            kept.append(brain)
            brain._questions_judge = Hosted()

        asked: list[Any] = []
        async with voice_call(tmp_path, _model(False, asked), before=before) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            await call.say(HEARD)
            assert hosted == [HEARD]
            await call.say("That was a question")
            assert hosted == [HEARD] and len(asked) == 1

    run(case())


# ------------------------------------------------------------------------------------------ short rulings

@pytest.mark.parametrize("points, table, solo", [
    ([0, 0], "Player 1 leads, fifteen love.", "Librarian leads, fifteen love."),
    ([1, 0], "Fifteen all.", "Fifteen all."),
    ([3, 0], "Player 2 leads, forty fifteen.", "You lead, forty fifteen."),
    ([2, 2], "Player 1 leads, forty thirty.", "Librarian leads, forty thirty."),
    ([3, 2], "Deuce.", "Deuce."),
    ([3, 3], "Advantage Player 1.", "Advantage Librarian."),
    ([4, 2], "Advantage Player 2.", "Your advantage.")])
def test_a_ruling_says_the_points_only(points: list[int], table: str, solo: str) -> None:
    """``points``: of the player at fault, then of the other side."""
    games, room = _solo()
    games._games[KEY].score.points = list(points)
    assert room.command("I like blue.", _statement) == f"Fault, a statement. {solo} Your serve."
    games, _, second = _table()
    games._games[KEY].score.points = points[::-1]
    assert second.command("I like blue.", _statement) == f"Fault, a statement. {table} Player 1, your serve."


@pytest.mark.parametrize("score, said", [
    ({"points": [0, 3]}, "Game to Librarian. Librarian leads, 1 game to 0."),
    ({"points": [0, 3], "games": [1, 0]}, "Game to Librarian. 1 game all."),
    ({"points": [0, 3], "games": [6, 5]}, "Game to Librarian. 6 games all. Tiebreak."),
    ({"points": [0, 3], "games": [4, 5], "sets": [1, 0]}, "Set to Librarian, 6 to 4. 1 set all."),
    ({"points": [0, 3], "games": [4, 5], "sets": [1, 1]}, "Set to Librarian, 6 to 4. Librarian wins the match, 2 sets to 1."),
    ({"points": [2, 1], "games": [6, 6], "tiebreak_server": 0}, "2 all."),
    ({"points": [4, 1], "games": [6, 6], "tiebreak_server": 0}, "You lead the tiebreak, 4 to 2.")])
def test_games_and_sets_are_said_when_one_was_just_won(score: dict[str, Any], said: str) -> None:
    games, room = _solo()
    for name, value in score.items():
        setattr(games._games[KEY].score, name, value)
    reply = room.command("I like blue.", _statement) or ""
    assert reply.startswith(f"Fault, a statement. {said}")


def test_the_whole_score_is_there_for_the_asking() -> None:
    _, room = _solo()
    room.command("I like blue.", _statement)
    for phrase in ("What is the score?", "the score", "Score?"):
        assert room.command(phrase, _no_judge) == (
            "Player 1, Librarian. Player 1 love, Librarian fifteen. Games 0 to 0. Sets 0 to 0.")


def test_a_silence_is_called_as_shortly(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _model(), before=kept.append) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            assert kept[0].questions.timeout(GAME_KEY, ALICE) == "Fault, hesitation. Librarian leads, fifteen love. Your serve."

    run(case())


def test_an_off_topic_ruling_is_judged_again_on_the_whole_sentence(tmp_path: Path) -> None:
    """That it was a question does not make it an answer to the one before it."""
    judged: list[str] = []

    def model(body: Any) -> list[tuple[Any, ...]]:
        data = json.loads(body["messages"][1]["content"]) if "Return only JSON" in body["messages"][0]["content"] else {}
        if "reply" in data and "witty player" not in body["messages"][0]["content"]:
            judged.append(data["reply"])
            return [("text", json.dumps({"fault": "non sequitur"}))]
        return _model()(body)

    async def case() -> None:
        async with voice_call(tmp_path, model) as (call, _, _llm):
            await call.say("Would you like to play a game of questions?")
            assert (await call.say(HEARD)).startswith("Fault, off topic.")
            assert await call.say("That was a question.") == "The fault stands. It did not follow from the question before it. Your serve."
            assert judged == [HEARD, f"Who {HEARD}?"]

    run(case())


@pytest.mark.parametrize("line", ["Want to give up?", "Want to quit?", "I quit?", "We give up?"])
def test_asking_whether_to_stop_is_a_move(line: str) -> None:
    games, room = _solo()
    judged: list[str] = []
    room.command(line, lambda previous, reply, **kw: judged.append(reply) or "ok", lambda previous: "Why now?")
    assert judged[0] == line and games.in_play(KEY)


@pytest.mark.parametrize("line", ["It isn't?", "This is a question?", "Your decision?"])
def test_a_short_question_after_a_fault_is_a_move_and_no_appeal(line: str) -> None:
    _, room = _solo()
    room.command("I like blue.", lambda *a, **kw: "statement", lambda previous: "Why blue?")
    rulings: list[Any] = []
    room.command(line, lambda previous, reply, ruling=None, **kw: rulings.append((reply, ruling)) or "ok", lambda previous: "Why now?")
    assert rulings[0] == (line, None)


def test_the_rest_of_continue_the_game_does_not_end_a_paused_one() -> None:
    games = Questions(bare_stop="end")
    room = RoomQuestions(games, *KEY, "human")
    room.command("Start solo game of questions now")
    room.command("pause the game")
    room.steer("the game")
    assert games.exists(KEY)


def test_two_questions_are_a_fact_that_no_appeal_changes() -> None:
    _, room = _solo()
    assert "more than one question" in (room.command("Why? Where?", _ok, lambda previous: "Why both?") or "")
    assert (room.command("That was a question.", _no_judge) or "").startswith("The fault stands. It was more than one question.")


@pytest.mark.parametrize("answer,then", [
    ("No, I don't want to stop.", "Back to the game."), ("No, I want to keep playing.", "Back to the game."), ("Yes, I do want to.", "Paused."),
    ("Yeah, stop the game.", "Paused."), ("Yes, end the game.", "Game stopped."), ("No, end the game.", "Game stopped."),
    ("Okay, continue.", "Back to the game."), ("Yes, keep playing.", "Back to the game."), ("Sure, let's play on.", "Back to the game."),
    ("Yeah, no.", "Back to the game."), ("No, I'm not done.", "Back to the game."), ("No, let's not stop.", "Back to the game."),
    ("No more.", "Paused."), ("No, enough.", "Paused."), ("Nope, that's enough.", "Paused."), ("Okay, no more questions.", "Paused."),
    ("No, I don't want to play.", "Paused."), ("No.", "Back to the game."), ("Yes.", "Paused.")])
def test_any_answer_to_do_you_want_to_stop_is_no_move(answer: str, then: str) -> None:
    _, room = _solo()
    assert room.command("up.", _no_judge) == "Do you want to stop?"
    assert room.settles(answer)
    assert (room.command(answer, _no_judge) or "").startswith(then)


def test_a_question_after_do_you_want_to_stop_is_a_move() -> None:
    _, room = _solo()
    room.command("up.", _no_judge)
    judged: list[str] = []
    room.command("No what?", lambda previous, reply, **kw: judged.append(reply) or "ok", lambda previous: "Why now?")
    assert judged[0] == "No what?"


def test_an_appeal_after_do_you_want_to_stop_is_still_heard() -> None:
    _, room = _solo()
    room.command("decides what is fair", lambda *a, **kw: "statement", lambda previous: "Why blue?")
    room.command("up.", _no_judge)
    assert (room.command("No, that was a question.", _ok, lambda previous: "Why now?") or "").startswith("Overturned.")


@pytest.mark.parametrize("claim", ["Was a question?", "That was a question?", "It was a fair question?"])
def test_an_appeal_heard_with_a_question_mark_is_still_one(claim: str) -> None:
    _, room = _solo()
    room.command("decides what is fair", lambda *a, **kw: "statement", lambda previous: "Why blue?")
    assert (room.command(claim, _ok, lambda previous: "Why now?") or "").startswith("Overturned.")
