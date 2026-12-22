"""Unattended two-player matches exercise the same state machine as voice games."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.questions import Questions, RoomQuestions


def test_zero_human_matches_do_not_stall():
    for match in range(10):
        games = Questions()
        first = RoomQuestions(games, "sim", str(match), "model_a")
        second = RoomQuestions(games, "sim", str(match), "model_b")
        first.command("Start the game of questions now")
        assert "Player 1, serve" in first.command("Two on separate devices")
        for turn in range(400):
            game = games._games[("sim", str(match))]
            if game.score.finished:
                break
            actor = first if game.turn == "model_a" else second
            # One model deliberately faults; a complete tennis match must finish.
            question = "I know the answer." if game.turn == "model_b" else f"Why do you ask question {turn}?"
            result = actor.command(question, lambda previous, current: "statement" if current.startswith("I know") else "ok")
            assert result is not None
            assert "Wait for" not in result and "could not judge" not in result
        else:
            raise AssertionError("model-vs-model match did not finish")
        assert game.score.finished
