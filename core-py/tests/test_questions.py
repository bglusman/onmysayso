from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.authority import dispatch_tool, offered_tools
from household.policy import decide_turn
from household.questions import FIRST_REPLIES, Questions, RoomQuestions, TennisScore, ai_question, parse_generated_question
from onmysayso_tools.outside import TurnOutside

START_NOTICE = "You have 8 seconds to start speaking on your turn before hesitation is called."


def test_hesitation_window_is_configurable_and_announced_once():
    games = Questions(hesitation_s=2.5)
    room = RoomQuestions(games, "g", "r", "human")
    first = room.command("Start solo game of questions now")
    assert first == ("You have 2.5 seconds to start speaking on your turn before hesitation is called. "
                     "Player 1, serve with a question.")
    assert "You have" not in room.command("What is the score?")
    assert "You have" not in games.timeout(("g", "r"), "human")
    with pytest.raises(ValueError):
        Questions(hesitation_s=0)


def related(previous, current):
    return "ok"


def test_generated_question_accepts_one_plain_question_only():
    assert parse_generated_question('{"question":"Why do you ask?"}') == "Why do you ask?"
    assert parse_generated_question("Why do you ask?") == "Why do you ask?"
    assert parse_generated_question('{"question":"Why do you ask?"]}') == "Why do you ask?"
    assert parse_generated_question('{"question":"Why do you ask?}') == "Why do you ask?"
    assert parse_generated_question('{"question":"Why do you ask?."}') == "Why do you ask?"
    assert parse_generated_question("Why? What?") is None
    assert parse_generated_question("The answer is yes.") is None


def test_rules_check_for_both_players_and_direct_play():
    games = Questions()
    first = RoomQuestions(games, "gateway", "room", "first")
    second = RoomQuestions(games, "gateway", "room", "second")
    assert "Who is playing" in first.command("Let's play the game of questions.")
    assert "Does everyone know" in first.command("Two on separate devices")
    assert "Take" not in first.command("Explain the rules")
    assert "Are you ready" in first.command("Explain the rules")
    assert "other player" in first.command("I am ready")
    assert second.command("I am ready") == START_NOTICE + " Player 1, serve with a question."
    assert first.command("Why do you ask?", related) == ""
    assert second.command("Why shouldn't I?", related) == ""

    assert first.command("End the game") == "Game stopped."
    assert "Who is playing" in first.command("Start the game of questions now")
    assert first.command("Two on separate devices") == START_NOTICE + " Player 1, serve with a question."
    assert first.command("Why do you ask?", related) == ""


def test_two_humans_can_share_one_account_with_silent_valid_exchanges():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "@shared:home")
    other_account = RoomQuestions(games, "gateway", "room", "@other:home")
    assert room.command("Play the game of questions with two people on this phone") == (
        "Player 2, please say I'm here to join the game."
    )
    assert room.command("We both know the rules") == "Player 2, please say I'm here to join the game."
    assert room.command("I'm here") == "Do both players know the rules, or should I explain?"
    assert "Player 2" in room.command("I know the rules")
    assert room.command("I know the rules") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related) == ""
    assert room.command("Why shouldn't I?", related) == ""
    assert "Player 2 leads, fifteen love." in room.command("I don't know.", lambda a, b: "statement")
    assert "Player 2" in room.command("What is the score?")
    assert other_account.command("End the game") == "Only a player can stop this game."
    assert room.command("End the game") == "Game stopped."


def test_shared_game_direct_start_and_bystander_cannot_join():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "@shared:home")
    bystander = RoomQuestions(games, "gateway", "room", "@other:home")
    assert room.command("Start a two player game of questions on this device now") == (
        "Player 2, please say I'm here to join the game."
    )
    assert "already has two players" in bystander.command("Why do you ask?", related)
    assert room.command("Player 2 here") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related) == ""


def test_same_phone_request_replaces_game_waiting_for_second_account():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "@shared:home")
    assert "Who is playing" in room.command("Start the game of questions")
    assert "everyone" in room.command("Two on separate devices")
    assert room.command("We both know the rules") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related) == ""
    assert room.command("How would I know?", related) == "Wait for the other player's turn."
    assert room.command("Let's play the game of questions with two players on the same phone") == (
        "Player 2, please say I'm here to join the game."
    )
    assert room.command("I'm here") == "Do both players know the rules, or should I explain?"
    assert room.command("We both know the rules") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related) == ""
    assert room.command("How would I know?", related) == ""


def test_same_phone_request_accepts_natural_phrasing_and_rejects_bystander_restart():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "@shared:home")
    bystander = RoomQuestions(games, "gateway", "room", "@other:home")
    assert room.command("Can we start a questions game for two people on one device?") == (
        "Player 2, please say I'm here to join the game."
    )
    assert bystander.command("Play the game of questions with two people on this phone") == (
        "The game is already active. What would you like to do?"
    )
    assert room.command("Start the game of questions with two players on this device now") == (
        "Player 2, please say I'm here to join the game."
    )
    assert room.command("I am player two") == START_NOTICE + " Player 1, serve with a question."


def test_ambiguous_start_requires_player_count_and_second_human_confirmation():
    room = RoomQuestions(Questions(), "gateway", "room", "@first:home")
    assert "Who is playing" in room.command("Start the game of questions")
    assert "Say one with SaySo" in room.command("Why do you ask?", related)
    assert room.command("Two players on the same phone") == "Player 2, please say I'm here to join the game."
    assert room.command("We both know the rules") == "Player 2, please say I'm here to join the game."
    assert room.command("Player 2 here") == "Do both players know the rules, or should I explain?"


def test_same_device_phrasing_and_combined_presence_reply():
    room = RoomQuestions(Questions(), "gateway", "room", "@first:home")
    assert room.command("I want to play a game of questions with both players on the same device") == (
        "Player 2, please say I'm here to join the game."
    )
    assert room.command("I'm here. The second player is ready.") == (
        "Do both players know the rules, or should I explain?"
    )
    assert room.command("We both know the rules") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related) == ""
    assert room.command("How would I know?", related) == ""


def test_intent_decision_routes_unanticipated_wording_without_phrase_matching():
    room = RoomQuestions(Questions(), "gateway", "room", "@first:home")
    assert room.command("Can we do that together on this gadget?", intent="start_shared") == (
        "Player 2, please say I'm here to join the game."
    )
    assert room.command("Speaking now, ready to join", intent="presence_confirm") == (
        "Do both players know the rules, or should I explain?"
    )
    assert room.command("We learned it earlier", intent="rules_known_all") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Could we swap to one human versus you?", intent="start_solo") == (
        "Do you know the rules, or should I explain?"
    )


def test_break_word_ends_active_game_and_disconnect_only_ends_participating_game():
    games = Questions()
    first = RoomQuestions(games, "gateway", "one", "@first:home")
    other = RoomQuestions(games, "gateway", "two", "@other:home")
    first.command("Start the game of questions")
    other.command("Start the game of questions")
    assert first.command("Say So, break") == "Game stopped."
    assert not first.active()
    first.command("Start the game of questions")
    assert first.command("SaySo, break") == "Game stopped."
    assert not first.active()
    first.command("Start the game of questions")
    games.end_for_disconnect(("gateway", "one"), {"@bystander:home"})
    assert first.active()
    games.end_for_disconnect(("gateway", "one"), {"@first:home"})
    assert not first.active()
    assert other.active()


def test_fault_starts_next_rally_with_a_fresh_player_serve():
    room = RoomQuestions(Questions(), "gateway", "room", "@shared:home")
    room.command("Start a two player game of questions on this device now")
    room.command("Player 2 here")
    assert room.command("Why do you ask?", related) == ""
    assert room.command("How would I know?", related) == ""
    assert "Player 1, your serve." in room.command("I don't know.", lambda a, b: "statement")
    seen = []
    assert room.command("What is your favorite animal?", lambda a, b: seen.append(a) or "ok") == ""
    assert seen == [""]


def test_question_can_start_play_without_rules():
    games = Questions()
    room = RoomQuestions(games, "g", "r", "p")
    second = RoomQuestions(games, "g", "r", "q")
    room.command("Start the game of questions")
    room.command("Two on separate devices")
    seen = []
    assert room.command("Why do you ask?", lambda previous, reply: seen.append(previous) or "ok") == START_NOTICE
    assert seen == [""]
    assert second.command("Why shouldn't I?", related) == ""


def test_multiplayer_faults_are_scored_and_rooms_isolated():
    games = Questions()
    first = RoomQuestions(games, "g", "r", "first")
    second = RoomQuestions(games, "g", "r", "second")
    other = RoomQuestions(games, "g", "other", "second")
    first.command("Start the game of questions now")
    first.command("Two on separate devices")
    assert first.command("Why do you ask?", related) == ""
    assert "Wait" in first.command("What do you mean?", related)
    assert other.command("Why do you ask?", related) is None
    assert second.command("Why shouldn't I?", related) == ""
    assert "statement" in first.command("I don't know.", lambda a, b: "statement")
    assert "second 15" not in second.command("What is the score?")
    assert "fifteen" in second.command("What is the score?")
    assert "could not judge" in first.command("Where are we going?", lambda a, b: None)
    assert "off topic" in first.command("What is the moon made of?", lambda a, b: "non sequitur")
    assert "hesitation" in first.command("Um, where are we going?", related)


def test_silence_timeout_scores_only_a_waiting_human_in_the_game():
    games = Questions()
    key = ("g", "r")
    first = RoomQuestions(games, *key, "first")
    second = RoomQuestions(games, *key, "second")
    assert games.timeout(key, "first") == ""
    first.command("Start the game of questions now")
    assert games.timeout(key, "first") == ""  # lobby is not a timed turn
    first.command("Two on separate devices")
    assert games.timeout(key, "first") == ""  # no opponent has joined yet
    first.command("Why do you ask?", related)
    second.command("Why shouldn't I?", related)
    assert games.timeout(key, "stranger") == ""
    result = games.timeout(key, "first")
    assert result == "Fault, hesitation. Player 2 leads, fifteen love. Player 1, your serve."
    assert "fifteen" in second.command("What is the score?")
    assert games.timeout(("g", "other"), "first") == ""


def test_solo_silence_timeout_returns_serve_to_human():
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start solo game of questions now")
    result = games.timeout(("g", "r"), "human")
    assert "Fault, hesitation" in result
    assert games._games[("g", "r")].turn == "human"


def test_tennis_points_deuce_advantage_game_set_and_match():
    score = TennisScore()
    for winner in (0, 1, 0, 1, 0, 1):
        assert score.point(winner) == "point"
    assert score.points_text(["A", "B"]) == "Deuce"
    score.point(0)
    assert score.points_text(["A", "B"]) == "Advantage A"
    score.point(1)
    assert score.points_text(["A", "B"]) == "Deuce"
    score.point(0)
    assert score.point(0) == "game"
    assert score.games == [1, 0]
    for _ in range(4):
        for _ in range(4):
            score.point(0)
    for _ in range(4):
        outcome = score.point(0)
    assert outcome == "set"
    assert score.set_scores == [(6, 0)]
    for _ in range(5):
        for _ in range(4):
            score.point(0)
    for _ in range(4):
        outcome = score.point(0)
    assert outcome == "match"
    assert score.sets == [2, 0]


def test_tiebreak_serving_and_win_by_two():
    score = TennisScore(games=[5, 6], server=1)
    for _ in range(4):
        result = score.point(0)
    assert result == "game" and score.tiebreak
    first_server = score.tiebreak_server
    score.point(0)
    assert score.server == 1 - first_server
    for _ in range(5):
        score.point(1)
    score.point(0)
    assert score.points == [2, 5]
    for _ in range(4):
        score.point(0)
    assert score.points == [6, 5]
    score.point(1)
    score.point(0)
    assert score.point(0) == "set"
    assert score.set_scores == [(7, 6)]
    assert score.server == 1 - first_server


def test_solo_ai_can_play_and_fail():
    room = RoomQuestions(Questions(), "g", "r", "p")
    assert "Do you know" in room.command("Play the game of questions with me")
    room.command("I know the rules")
    assert "Where would you like to go?" in room.command(
        "Where are we going?", related, lambda previous: "Where would you like to go?")
    assert "Fault" in room.command("Why do you ask?", lambda a, b: "statement" if b == "I have no idea." else "ok", lambda previous: "I have no idea.")
    assert "unavailable" in room.command("Why should I care?", related, lambda previous: None)


def test_ai_fault_announcement_names_actual_next_player():
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start solo game of questions now")
    game = games._games[("g", "r")]
    game.score.server = 1  # Tennis would nominally give the AI the next serve.
    response = room.command("Where are we going?", related, lambda previous: "Um, why do you ask?")
    assert response == "Um, why do you ask? Fault, hesitation. You lead, fifteen love. Your serve."
    assert game.turn == "human"


def test_repetition_spans_points_but_resets_at_tennis_game_boundary():
    games = Questions()
    first = RoomQuestions(games, "g", "r", "first")
    second = RoomQuestions(games, "g", "r", "second")
    first.command("Start the game of questions now")
    first.command("Two on separate devices")
    assert first.command("Why do you ask?", related) == ""
    assert "statement" in second.command("I don't know.", lambda a, b: "statement")
    assert "repetition" in first.command("Why do you ask?", related)
    game = games._games[("g", "r")]
    game.score.points = [3, 0]
    game.turn = "second"
    assert "Game to Player 1. Player 1 leads, 1 game to 0." in second.command("I don't know.", lambda a, b: "statement")
    assert second.command("Why do you ask?", related) == ""


def test_clear_rhetoric_ruling_scores_a_point():
    games = Questions()
    first = RoomQuestions(games, "g", "r", "first")
    second = RoomQuestions(games, "g", "r", "second")
    first.command("Start the game of questions now")
    first.command("Two on separate devices")
    first.command("What did you mean?", related)
    assert "Fault, rhetoric" in second.command("Who do you think you are?", lambda a, b: "rhetoric")


def test_ai_pause_and_slips_are_injectable():
    class Fixed(Random):
        def __init__(self, slip):
            self.slip = slip

        def uniform(self, a, b):
            return 0.75

        def random(self):
            return 0.1 if self.slip else 0.9

        def choice(self, seq):
            return self.slip

    delays = []
    assert ai_question("Why?", lambda p: "How?", delays.append, rng=Fixed(None)) == "How?"
    assert ai_question("Why?", lambda p: "How?", delays.append, rng=Fixed("repeat")) == "Why?"
    assert ai_question("Why?", lambda p: "How?", delays.append, rng=Fixed("hesitation")).startswith("Um")
    assert delays == [0.75, 0.75, 0.75]


def test_private_and_revoked_turns_cannot_use_game():
    room = RoomQuestions(Questions(), "g", "r", "p")
    normal = decide_turn(ceiling="adult", user="p", mode="normal", guest_hint=False)
    private = decide_turn(ceiling="adult", user="p", mode="private", guest_hint=False)
    guest = decide_turn(ceiling="household", user=None, mode="normal", guest_hint=False)
    ctx = SimpleNamespace(assistant=SimpleNamespace(questions=room), outside=TurnOutside())
    assert "questions_game" in {t.name for t in offered_tools(decision=normal, questions=room)}
    for decision in (private, guest):
        assert "questions_game" not in {t.name for t in offered_tools(decision=decision, questions=room)}
        assert dispatch_tool("questions_game", {"action": "start"}, ctx, decision=decision).startswith("refused")
    assert dispatch_tool("questions_game", {"action": "start"}, ctx, decision=normal,
                         still_valid=lambda: False).startswith("refused")
    assert "Who is playing" in dispatch_tool("questions_game", {"action": "start"}, ctx, decision=normal)


def test_expiry_and_stop():
    clock = [0]
    room = RoomQuestions(Questions(clock=lambda: clock[0]), "g", "r", "p")
    room.command("Start the game of questions")
    clock[0] = 3601
    assert room.command("Where are we?") is None
    room.command("Start the game of questions")
    assert room.command("End the game") == "Game stopped."
    assert room.command("What is the score?") is None


def test_spoken_stop_commands_clear_active_game():
    for phrase in ("End the game", "Quit", "End this game", "Stop playing", "I want to stop", "I'm done"):
        room = RoomQuestions(Questions(), "g", "r", "p")
        room.command("Play the game of questions with me")
        assert room.command(phrase) == "Game stopped."
        assert not room.active()


def test_invitation_is_first_game_move():
    room = RoomQuestions(Questions(), "g", "r", "p")
    assert room.command("Would you like to play a game of questions?", related) in FIRST_REPLIES
    # no hesitation notice later either: it would explain the joke
    assert room.command("Have you ever lost?", related, lambda previous: "Where are you going?") == "Where are you going?"


def test_speech_punctuation_and_elliptical_questions_reach_umpire():
    room = RoomQuestions(Questions(), "g", "r", "p")
    room.command("Start the game of questions now")
    room.command("Two on separate devices")
    seen = []
    assert room.command("You think so.", lambda previous, reply: seen.append((previous, reply)) or "ok") == ""
    assert seen == [("", "You think so.")]


def test_natural_rules_acknowledgment_and_spoken_fault_label():
    room = RoomQuestions(Questions(), "g", "r", "p")
    room.command("Play the game of questions with me")
    assert room.command("Yeah I already know the rules already") == START_NOTICE + " Player 1, serve with a question."
    assert room.command("Why do you ask?", related, lambda a: "Where are you going?").startswith("Where are you going?")
    assert "off topic" in room.command("What color is a kangaroo?", lambda a, b: "non sequitur")


def test_game_description_in_skill_listing():
    from household.skills import MAX_SPOKEN_WORDS, skill_listing

    short = skill_listing("What skills do you have?", ["get_time", "questions_game"])
    assert short is not None and "Game of Questions" in short
    assert len(short.split()) <= MAX_SPOKEN_WORDS
    description = skill_listing("What games can we play?", ["questions_game"])
    assert "Tom Stoppard" in description and "Rosencrantz and Guildenstern Are Dead" in description
    assert "related questions" in description and "tennis" in description
    assert "Game of Questions" not in skill_listing("List your skills", ["get_time"])
    assert skill_listing("What games can we play?", []) == "No games are available on this turn."


def test_playtest_requires_each_players_consent_and_queues_only_after_stop():
    saved = []
    games = Questions(review_sink=saved.append)
    a, b = RoomQuestions(games, "g", "r", "@alice:s", review_allowed=True), RoomQuestions(games, "g", "r", "@bob:s", review_allowed=True)
    assert "a cloud model" in a.command("Start a playtest game of questions")
    assert "Who is playing" in a.command("I agree")
    assert "other player" in a.command("Two on separate devices")
    assert "Do you agree" in b.command("We agree")
    assert "Does everyone know" in b.command("I agree")
    a.command("We know the rules")
    assert a.command("Why do you ask?", related) == ""
    assert saved == []
    a.command("End the game")
    assert len(saved) == 1
    assert saved[0][0]["player"] == 1
    assert set(saved[0][0]) == {"player", "role", "previous", "reply", "fault", "points", "games", "sets"}
    assert "@alice" not in str(saved) and "@bob" not in str(saved)


def test_declining_review_and_ordinary_play_never_queue():
    saved = []
    games = Questions(review_sink=saved.append)
    a = RoomQuestions(games, "g", "r", "a", review_allowed=True)
    a.command("Start a solo questions playtest")
    assert "No review" in a.command("No")
    a.command("I know the rules")
    a.command("Why do you ask?", related, lambda previous: "Where are you going?")
    a.command("End the game")
    assert saved == []
    a.command("Start the game of questions now")
    a.command("Why do you ask?", related)
    a.command("End the game")
    assert saved == []


def test_review_queue_is_private(tmp_path):
    import json

    from household.reviews import review_sink

    directory = tmp_path / "queue"
    review_sink(str(directory))([{"player": 1, "reply": "Why?"}])
    [entry] = list(directory.glob("*.json"))
    assert entry.stat().st_mode & 0o077 == 0
    assert directory.stat().st_mode & 0o077 == 0
    assert json.loads(entry.read_text())["exchanges"][0]["reply"] == "Why?"


def test_skip_lobby_and_bystander_cannot_stop():
    games = Questions()
    a, stranger = RoomQuestions(games, "g", "r", "a"), RoomQuestions(games, "g", "r", "stranger")
    a.command("Start the game of questions")
    a.command("Two on separate devices")
    assert a.command("Skip the rules") == START_NOTICE + " Player 1, serve with a question."
    assert stranger.command("End the game") == "Only a player can stop this game."
    assert a.command("Why do you ask?", related) == ""


def test_lobby_question_starts_a_fair_rally():
    games = Questions()
    room = RoomQuestions(games, "g", "r", "p")
    second = RoomQuestions(games, "g", "r", "q")
    room.command("Start the game of questions")
    room.command("Two on separate devices")
    seen = []
    assert room.command("Why do you ask?", lambda a, b: seen.append(a) or "ok") == START_NOTICE
    assert seen == [""]
    second.command("Why shouldn't I?", lambda a, b: seen.append(a) or "ok")
    assert seen == ["", "Why do you ask?"]


def test_stopped_game_cannot_receive_a_late_ai_move():
    games = Questions()
    a = RoomQuestions(games, "g", "r", "a")
    a.command("Play the game of questions with me now")

    def replace_game(previous):
        a.command("End the game")
        a.command("Start the game of questions now")
        a.command("Two on separate devices")
        return "Where are you going?"

    assert a.command("Why do you ask?", related, replace_game) == ""
    assert a.command("Why do you ask?", related) == ""


def test_cloud_judge_is_only_for_a_solo_game():
    games = Questions()
    solo = RoomQuestions(games, "g", "solo-room", "@alice:s")
    solo.command("Start solo game of questions now")
    assert solo.hosted_judge_facts() is not None
    shared = RoomQuestions(games, "g", "shared-room", "@alice:s")
    shared.command("Start a shared game of questions now")
    assert shared.hosted_judge_facts() is None
    assert RoomQuestions(games, "g", "no-game-room", "@alice:s").hosted_judge_facts() is None


def test_direct_invitation_wins_over_ambiguous_routing_and_starts_solo():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "human")
    reply = room.command("Would you like to play a game of questions?", related, intent="start_unknown")
    assert reply in FIRST_REPLIES
    assert room.hosted_judge_facts() is not None and room.phase() == "playing"


def test_clear_questions_are_never_scored_as_statements():
    for text in ("How could you ask me that?", "What do you mean", "Is the sky blue?"):
        games = Questions()
        room = RoomQuestions(games, "gateway", "room", "human")
        room.command("Start solo game of questions now")
        games.move(("gateway", "room"), "human", text, lambda *_: "statement",
                   lambda _: "Why do you ask?")
        assert not any(games.judge_facts(("gateway", "room"))["score"]["points"])


def test_clear_questions_can_still_be_non_sequiturs():
    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "human")
    room.command("Start solo game of questions now")
    assert "Fault, off topic" in games.move(("gateway", "room"), "human", "What color is Mars?",
                                           lambda *_: "non sequitur", None)


def test_explicit_stop_overrides_misclassified_game_intent():
    room = RoomQuestions(Questions(), "g", "r", "p")
    room.command("Would you like to play a game of questions?")
    assert room.command("End the game", intent="start_solo") == "Game stopped."


def test_clear_question_does_not_override_imperatives_or_mixed_sentences():
    from household.questions import is_clear_question
    for phrase in ("Do the dishes.", "Do it now.", "Have a nice day.", "What do you mean? I disagree."):
        assert not is_clear_question(phrase)
    assert is_clear_question("How could you ask me that?")


def test_model_similarity_does_not_fault_a_distinct_followup():
    room = RoomQuestions(Questions(), "g", "r", "p")
    room.command("Would you like to play a game of questions?")
    response = room.command("Can I have the remote before dinner?", lambda *_: "repetition",
                            lambda _: "What channel is on after the news?")
    assert "Fault" not in response


def _solo_after_ai_move(ai_question="Where would you like to go?"):
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start solo game of questions now")
    room.command("Where are we going?", related, lambda previous: ai_question)
    return games, room


def test_a_player_can_challenge_the_ai_and_win_the_point():
    games, room = _solo_after_ai_move("I like the beach.")
    seen = {}

    def judge(previous, reply, claim=None):
        seen["claim"] = claim
        return "statement"

    reply = room.command("Fault: that was a statement", judge, lambda previous: "Why do you ask?")
    assert reply == "Challenge upheld. Fault, a statement. You lead, fifteen love. Your serve."
    assert seen["claim"] == "that was a statement"
    assert games._games[("g", "r")].score.points[0] == 1


def test_a_rejected_challenge_leaves_the_move_and_the_turn():
    games, room = _solo_after_ai_move()
    game = games._games[("g", "r")]
    turn, points = game.turn, list(game.score.points)
    reply = room.command("fault", lambda previous, reply, claim=None: "ok", None)
    assert reply == "Challenge rejected. The move stands. Play on."
    assert (game.turn, game.score.points) == (turn, points)


def test_a_player_cannot_challenge_their_own_move_or_an_empty_rally():
    room = RoomQuestions(Questions(), "g", "r", "human")
    room.command("Start solo game of questions now")
    assert "no opposing move" in room.command("Fault, off topic", lambda *a, **k: "non sequitur", None)


# ---------------------------------------------------------------------------- review fixes


def test_the_hosted_umpire_never_receives_the_account_id_of_a_player():
    import json
    games = Questions()
    room = RoomQuestions(games, "g", "r", "@secret-account:home.example")
    room.command("Start solo game of questions now")
    room.command("Where are we going?", related, lambda previous: "Why do you ask?")
    facts = games.judge_facts(("g", "r"))
    assert facts["recent_moves"] and all("player" not in m for m in facts["recent_moves"])
    assert "secret-account" not in json.dumps(facts)
    assert any("player" in m for m in games._games[("g", "r")].recent_moves)  # the game itself still keeps it


def _shared_game():
    games = Questions()
    room = RoomQuestions(games, "g", "r", "@shared:home")
    room.command("Start a two player game of questions on this device now")
    room.command("Player 2 here")
    return games, room


def test_on_a_shared_microphone_the_player_whose_turn_it_is_challenges_the_last_mover():
    games, room = _shared_game()
    assert room.command("Why do you ask?", related) == ""  # Player 1 moves
    reply = room.command("fault, that was a statement", lambda *a, **k: "statement", None)
    game = games._games[("g", "r")]
    assert reply.startswith("Challenge upheld. Fault, a statement. Player 2 leads, fifteen love.")
    assert game.score.points[1] == 1 and game.score.points[0] == 0  # the mover (Player 1) lost the point


def test_on_a_shared_microphone_an_empty_rally_has_nothing_to_challenge():
    _, room = _shared_game()
    assert "no opposing move" in room.command("fault", lambda *a, **k: "statement", None)


def test_an_umpire_that_cannot_judge_a_challenge_says_so_instead_of_rejecting_it():
    games, room = _solo_after_ai_move()
    game = games._games[("g", "r")]
    points = list(game.score.points)
    reply = room.command("fault", lambda previous, reply, claim=None: None, None)
    assert reply == "The umpire could not judge the challenge. The move stands."
    assert game.score.points == points


def test_a_challenge_that_leaves_the_ai_to_serve_recovers_when_there_is_no_opponent_generator():
    games, room = _solo_after_ai_move("I like the beach.")
    game = games._games[("g", "r")]
    game.score.points = [3, 0]  # the point wins the game, so the AI serves next
    reply = room.command("fault, that was a statement", lambda *a, **k: "statement", None)
    assert "Challenge upheld" in reply
    assert game.turn != "__librarian_opponent__"  # not left waiting on an AI move that will never come


def test_a_challenge_whose_ai_follow_up_cannot_be_judged_recovers_the_turn():
    games, room = _solo_after_ai_move("I like the beach.")
    game = games._games[("g", "r")]
    game.score.points = [3, 0]  # the point wins the game, so the AI serves next

    def judge(previous, reply, claim=None):
        return "statement" if claim is not None else None  # the umpire fails on the AI's next serve

    reply = room.command("fault, that was a statement", judge, lambda previous: "Why do you ask?")
    assert "could not be judged" in reply
    assert game.turn != "__librarian_opponent__"


def test_challenge_words_in_the_lobby_are_not_a_challenge():
    room = RoomQuestions(Questions(), "g", "r", "human")
    assert "Who is playing" in room.command("Let's play the game of questions.")  # the lobby, not yet playing
    out = room.command("Challenge, I mean two players")
    assert "no game in progress" not in (out or "") and "opposing move" not in (out or "")


def test_a_stop_between_start_now_and_its_announcement_does_not_crash_the_turn():
    """Each turn runs on its own thread, so another player can stop the game between the two lock holds."""
    games = Questions()
    room = RoomQuestions(games, "g", "r", "human")
    assert "Who is playing" in room.command("Let's play the game of questions.")
    room.command("Play with say so")
    skip_lobby = games.skip_lobby

    def skip_then_stop(key, player, normalized):
        skipped = skip_lobby(key, player, normalized)
        if skipped:
            assert games.control(key, player, "stop") == "Game stopped."
        return skipped

    games.skip_lobby = skip_then_stop
    assert room.command("Start now") == "No game is active. Say start the game of questions."


# ---------------------------------------------------------------------------- SaySo persona, rules loop, child gating

@pytest.mark.parametrize("choice", [
    "one with sayso", "one with say so", "one human with sayso", "play with sayso",
    "play with say so", "just me and sayso", "sayso and me",
])
def test_solo_mode_accepts_sayso(choice):
    room = RoomQuestions(Questions(), "g", "r", "human")
    prompt = room.command("Start the game of questions")
    assert "SaySo" in prompt and "Librarian" not in prompt
    assert room.command(choice) == "Do you know the rules, or should I explain?"


def test_spoken_labels_and_invitations_use_sayso():
    from household.questions import GAME_DESCRIPTION, is_invitation

    assert "SaySo" in GAME_DESCRIPTION and "Librarian" not in GAME_DESCRIPTION
    assert is_invitation("Hey SaySo, would you like to play a game of questions?")
    assert is_invitation("Would you like to play a game of questions, SaySo?")
    assert is_invitation("Would you like to play a game of questions, Say So?")
    room = RoomQuestions(Questions(), "g", "r", "human")
    room.command("Start solo game of questions now")
    reply = room.command("I like blue.", lambda a, b: "statement")
    assert "SaySo leads, fifteen love." in reply and "Librarian" not in reply


def test_after_rules_are_read_no_not_yet_stop_and_explain_behave_sensibly():
    def start_and_read_rules():
        games = Questions()
        room = RoomQuestions(games, "g", "r", "human")
        room.command("Start the game of questions")
        room.command("One with SaySo")
        rules = room.command("No")
        assert "Are you ready?" in rules
        assert games.rules_read(("g", "r"))
        return games, room, rules

    # "no" ends the game instead of repeating the rules (even if the router misclassifies it)
    for intent in (None, "rules_explain"):
        games, room, rules = start_and_read_rules()
        assert room.settles("No")
        reply = room.command("No", intent=intent)
        assert reply != rules and "Are you ready?" not in reply
        assert not games.active(("g", "r")) and not games.exists(("g", "r"))

    # "not yet" waits without repeating the rules, and "ready" can still start
    games, room, rules = start_and_read_rules()
    assert room.settles("Not yet")
    wait = room.command("Not yet")
    assert wait != rules and "Are you ready?" not in wait and games.active(("g", "r"))
    assert room.command("Ready") == START_NOTICE + " Player 1, serve with a question."

    # "stop" ends the game
    games, room, _ = start_and_read_rules()
    assert room.command("Stop") == "Game stopped."
    assert not games.exists(("g", "r"))

    # explicit request still re-reads the rules
    games, room, rules = start_and_read_rules()
    assert room.command("Explain the rules") == rules


def test_unanswered_lobby_expires_quickly_while_playing_game_stays_active():
    now = [0.0]
    games = Questions(clock=lambda: now[0])
    room = RoomQuestions(games, "g", "r", "human")
    room.command("Start the game of questions")
    room.command("One with SaySo")
    room.command("No")  # rules read, waiting for answer
    now[0] = 119.0
    assert games.active(("g", "r"))
    now[0] = 121.0
    assert not games.active(("g", "r")) and not games.exists(("g", "r"))

    now[0] = 0.0
    room.command("Start solo game of questions now")
    now[0] = 121.0
    assert games.active(("g", "r"))
    now[0] = 3601.0
    assert not games.active(("g", "r"))


def test_children_may_not_play_unless_the_household_says_so(tmp_path):
    from household.config import parse_config

    raw = {"version": 1, "state_dir": str(tmp_path), "devices": [], "llm": {"url": "http://127.0.0.1:1/v1", "model": "x"},
           "ha": {"url": "http://127.0.0.1:1", "dry_run": True}}
    assert parse_config(raw, environ={}).questions_allow_children is False
    assert parse_config({**raw, "questions_allow_children": True}, environ={}).questions_allow_children is True
    with pytest.raises(ValueError, match="questions_allow_children"):
        parse_config({**raw, "questions_allow_children": "yes"}, environ={})


def test_child_voice_turn_gates_game_and_includes_child_play_prompt(tmp_path, monkeypatch):
    import asyncio
    tests_dir = str(Path(__file__).resolve().parent)
    monkeypatch.syspath_prepend(tests_dir)
    from call_rig import Call, voice_call
    from household.questions import CHILD_PLAY_PROMPT, GAME_DESCRIPTION, GROWN_UP_REPLY

    kid = "@kid:example.org"

    def model(_body):
        return [("text", "Sure.")]

    async def identify_kid(call: Call):
        await call._send({"type": "speaker.identify", "account": kid, "score": 0.9, "method": "both"})
        assert (await call._recv())["state"] == "identified"

    async def say_as(call: Call, account: str, text: str, n: int) -> str:
        await call._send({"type": "turn.start", "turn_id": f"c{n}", "input": "text", "text": text,
                          "speaker": {"account": account}})
        said = ""
        while True:
            msg = await call._recv()
            if msg.get("type") == "reply.text" and not msg.get("interim"):
                said += msg["delta"]
            if msg.get("type") == "reply.done":
                return said

    async def case(allow_children: bool):
        kept = []
        async with voice_call(tmp_path / str(allow_children), model, before=kept.append,
                              accounts={kid: {"person": "Sam", "ceiling": "child"}},
                              questions_allow_children=allow_children) as (call, _, llm):
            # Adult turn does not get CHILD_PLAY_PROMPT
            await call.say("Why is the sky blue?")
            assert CHILD_PLAY_PROMPT not in llm.seen[-1][2]["messages"][0]["content"]

            await identify_kid(call)
            await say_as(call, kid, "Why is the sky blue?", 1)
            kid_body = llm.seen[-1][2]
            kid_sys = kid_body["messages"][0]["content"]
            kid_tools = {t["function"]["name"] for t in kid_body.get("tools") or []}
            assert CHILD_PLAY_PROMPT in kid_sys
            assert "animal" in CHILD_PLAY_PROMPT and "yes-or-no" in CHILD_PLAY_PROMPT
            assert "story" in CHILD_PLAY_PROMPT and "one sentence" in CHILD_PLAY_PROMPT
            assert "unasked" in CHILD_PLAY_PROMPT
            if not allow_children:
                assert "questions_game" not in kid_tools
                assert GAME_DESCRIPTION not in kid_sys
                assert await say_as(call, kid, "What games can we play?", 2) == "No games are available on this turn."
                seen = len(llm.seen)
                for i, ask in enumerate(("Let's play the game of questions",
                                         "Would you like to play a game of questions?",
                                         "What is the game of questions?"), start=3):
                    assert await say_as(call, kid, ask, i) == GROWN_UP_REPLY
                assert len(llm.seen) == seen
                assert not kept[0].questions.exists(("gw", "!room:example.org"))
            else:
                assert "questions_game" in kid_tools
                assert GAME_DESCRIPTION in kid_sys
                assert "Game of Questions" in await say_as(call, kid, "What games can we play?", 2)
                assert await say_as(call, kid, "Would you like to play a game of questions?", 3) in FIRST_REPLIES

    asyncio.run(asyncio.wait_for(case(False), 60))
    asyncio.run(asyncio.wait_for(case(True), 60))


def test_twenty_questions_is_not_this_game():
    from household.questions import is_game_ask

    for text in ("Can we play the twenty questions game?", "Let's play a 20 question game", "Let us play twenty-questions game",
                 "Let's play a 20-question game"):
        assert not is_game_ask(text), text
    assert is_game_ask("Can we play the questions game?")


def test_no_to_whether_the_other_player_knows_the_rules_explains_them():
    from household.questions import _RULES

    games = Questions()
    room = RoomQuestions(games, "gateway", "room", "@shared:home")
    room.command("Start a two player game of questions on this device")
    room.command("Player 2 here")
    assert room.command("explain the rules") == _RULES
    assert "Player 2" in room.command("I know the rules")
    assert room.command("no") == _RULES
    assert games.exists(("gateway", "room"))
