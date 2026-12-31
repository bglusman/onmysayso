"""Tests for shared STT hint normalization."""

from onmysayso_voice.stt_hints import clean_words, hint_prompt


def test_clean_words_strips_controls_collapses_spaces_and_deduplicates() -> None:
    raw = ["  Pumpernickel\n", "pumpernickel", "\t\x00  ", "Nocturnes   in\r\nFjord", "Conservatory", "CONSERVATORY"]
    assert clean_words(raw) == ("Pumpernickel", "Nocturnes in Fjord", "Conservatory")


def test_clean_words_imposes_no_count_ceiling() -> None:
    many = [f"word_{i}" for i in range(1500)]
    assert len(clean_words(many)) == 1500


def test_hint_prompt_is_plain_names_with_no_label() -> None:
    assert hint_prompt([]) is None
    assert hint_prompt(["  ", "\n"]) is None
    assert hint_prompt(["Pumpernickel", "conservatory"]) == "Pumpernickel, conservatory."
