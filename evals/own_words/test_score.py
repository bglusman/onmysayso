"""Offline tests for evals/own_words scoring (no TTS or GPU required)."""

from pathlib import Path

from evals.own_words.run import LISTED_WORDS, Clip, contains_word, score_results


def test_contains_word_matches_whole_tokens_case_insensitively() -> None:
    assert contains_word("Feed pumpernickel in the conservatory!", "Pumpernickel")
    assert contains_word("play the nocturnes in fjord playlist", "Nocturnes in Fjord")
    assert not contains_word("play a sconced tune", "sconce")


def test_score_results_counts_misses_and_false_insertions() -> None:
    clips = [
        Clip("t1", "Feed Pumpernickel in the conservatory.", ("Pumpernickel", "conservatory"), Path("t1.wav")),
        Clip("t2", "Open the axolotl tank lid.", ("axolotl",), Path("t2.wav")),
        Clip("c1", "Turn off the kitchen lamp.", (), Path("c1.wav")),
    ]
    without = {
        "t1": "feed pump nickel in the conservatory",
        "t2": "open the axle tank lid",
        "c1": "turn off the kitchen lamp",
    }
    with_hints = {
        "t1": "feed pumpernickel in the conservatory",
        "t2": "open the axolotl tank lid",
        "c1": "turn off the quokka lamp",
    }
    s_off = score_results(clips, without, LISTED_WORDS)
    s_on = score_results(clips, with_hints, LISTED_WORDS)
    assert s_off.target_total == 3 and s_off.target_missed == 2
    assert s_off.control_false_insertions == 0
    assert s_on.target_total == 3 and s_on.target_missed == 0
    assert s_on.control_false_insertions == 1
    assert s_on.control_inserted_words == [("c1", "quokka")]
