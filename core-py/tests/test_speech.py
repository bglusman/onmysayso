"""Reasoning must never be forwarded to the voice output."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.speech import SpeechFilter


def test_reasoning_delimiters_split_across_chunks() -> None:
    speech = SpeechFilter()
    chunks = ["<thi", "nk>private reasoning", "</thi", "nk>Hello, ", "how are you?"]
    result = "".join(speech.feed(chunk) for chunk in chunks) + speech.feed("", final=True)
    assert result == "Hello, how are you?"


def test_unmarked_analysis_is_discarded() -> None:
    speech = SpeechFilter()
    assert speech.feed("It seems like the user is engaged in world building.", final=True) == ""


def test_analysis_with_final_answer() -> None:
    speech = SpeechFilter()
    assert speech.feed("Analysis: consider the request.\nFinal answer: I saved it.", final=True) == "I saved it."


def test_normal_short_and_long_replies() -> None:
    assert SpeechFilter().feed("Hello.", final=True) == "Hello."
    speech = SpeechFilter()
    text = "The planet has three moons. " * 10
    assert speech.feed(text[:100]) + speech.feed(text[100:]) + speech.feed("", final=True) == text


def test_reasoning_after_tag_and_unmatched_closing_are_removed() -> None:
    assert SpeechFilter().feed("<think>step</think>Analysis: plan.\nFinal answer: Hello.", final=True) == "Hello."
    assert SpeechFilter().feed("Check intent first.</think>Hello.", final=True) == "Hello."
    assert SpeechFilter().feed("<think>plan</think>\n\n", final=True) == ""
