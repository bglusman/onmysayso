from pathlib import Path

from librarian_voice.wake import match_wake, wake_exact, whisper_hint_prompt
from librarian_voice.wakeword import WAKE_PHRASES, keyword_lines


def test_exact_wake_word_returns_command():
    assert match_wake("Librarian, start the timer for five minutes.") == "start the timer for five minutes."


def test_plural_mishearing_is_accepted():
    assert match_wake("Librarians, start the timer.") == "start the timer."


def test_possessive_mishearing_is_accepted():
    assert match_wake("Librarian's start the timer") == "start the timer"


def test_wake_word_not_first_is_rejected():
    assert match_wake("I asked the librarian yesterday") is None


def test_similar_word_is_rejected():
    assert match_wake("Library, start the timer") is None


def test_empty_text_is_rejected():
    assert match_wake("") is None


def test_hey_prefix_is_accepted():
    assert match_wake("Hey Librarian, what time is it?") == "what time is it?"


def test_whisper_hint_is_plain_names_without_label():
    assert whisper_hint_prompt(["Librarian", "Quillabeth"]) == "Librarian, Quillabeth."


def test_whisper_hint_empty_is_none():
    assert whisper_hint_prompt([]) is None


# ---------------------------------------------------------------- review fixes

def test_capitalized_wake_argument_matches():
    assert match_wake("Librarian, set a timer", wake="Librarian") == "set a timer"


def test_curly_apostrophe_possessive_is_accepted():
    assert match_wake("Librarian’s, set a timer") == "set a timer"


def test_plural_possessive_is_accepted():
    assert match_wake("Librarians', set a timer") == "set a timer"


def test_leading_digit_is_not_skipped():
    assert match_wake("5 Librarian, set a timer") is None


def test_okay_prefix_is_accepted():
    assert match_wake("Okay Librarian, set a timer") == "set a timer"


# ---------------------------------------------------------------- review fixes

def test_command_keeps_original_casing():
    assert match_wake("Librarian, text Sarah") == "text Sarah"


def test_ok_prefix_is_accepted():
    assert match_wake("OK Librarian, set a timer") == "set a timer"


def test_semicolon_and_colon_delimiters_are_stripped():
    assert match_wake("Librarian; set a timer") == "set a timer"
    assert match_wake("Librarian: set a timer") == "set a timer"


def test_multi_word_wake_phrase_matches():
    assert match_wake("Mr Librarian, set a timer", wake="mr librarian") == "set a timer"
    assert match_wake("Hey Mr Librarian, set a timer", wake="mr librarian") == "set a timer"


def test_multi_word_wake_phrase_starting_with_hey():
    assert match_wake("Hey Jarvis, lights on", wake="hey jarvis") == "lights on"


def test_partial_multi_word_wake_phrase_is_rejected():
    assert match_wake("Librarian, set a timer", wake="mr librarian") is None
    assert match_wake("Mr Smith, set a timer", wake="mr librarian") is None


def test_dash_delimiters_are_stripped():
    assert match_wake("Librarian - turn on the light") == "turn on the light"
    assert match_wake("Librarian—turn on the light") == "turn on the light"
    assert match_wake("Librarian – turn on the light") == "turn on the light"


def test_wake_exact_accepts_exact_word():
    assert wake_exact("Librarian, start the timer.")


def test_wake_exact_rejects_plural():
    assert not wake_exact("Librarians, start the timer.")


def test_wake_exact_rejects_possessive():
    assert not wake_exact("Librarian's start the timer")


def test_wake_exact_accepts_hey_prefix():
    assert wake_exact("Hey Librarian what time is it")


def test_wake_exact_rejects_missing_word():
    assert not wake_exact("Start the timer.")


def test_wake_exact_rejects_empty():
    assert not wake_exact("")


def test_the_usual_phrases_need_no_tokenizer_and_each_says_which_it_is():
    lines = keyword_lines(WAKE_PHRASES, 2.0, 0.15, Path("/no/such/bpe.model"))
    assert [line.rsplit("@", 1)[1] for line in lines] == ["LIBRARIAN", "HEY_LIBRARIAN", "LIBRARIANS"]
    assert lines[0] == "\u2581LI B RA RI AN :2.0 #0.15 @LIBRARIAN"
