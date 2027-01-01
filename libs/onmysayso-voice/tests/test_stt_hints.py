"""Tests for shared STT hint normalization."""

import pytest
from onmysayso_voice.stt_hints import bound_words, clean_words, hint_prompt


def test_clean_words_strips_controls_collapses_spaces_and_deduplicates() -> None:
    raw = ["  Pumpernickel\n", "pumpernickel", "\t\x00  ", "Nocturnes   in\r\nFjord", "Conservatory", "CONSERVATORY"]
    assert clean_words(raw) == ("Pumpernickel", "Nocturnes in Fjord", "Conservatory")


def test_clean_words_imposes_no_count_ceiling() -> None:
    many = [f"word_{i}" for i in range(1500)]
    assert len(clean_words(many)) == 1500


def test_bound_words_enforces_explicit_count_and_utf8_byte_limits() -> None:
    assert bound_words(["Alpha", "Beta", "Gamma"], max_count=2, max_bytes=100) == ("Alpha", "Beta")
    assert bound_words(["x" * 20, "Alpha", "Beta"], max_count=10, max_bytes=9) == ("Alpha", "Beta")
    assert bound_words(["Alpha", "Beta", "Gamma"], max_count=10, max_bytes=14) == ("Alpha", "Beta", "Gamma")
    assert bound_words(["café", "tea"], max_count=10, max_bytes=5) == ("café",)  # 5 UTF-8 bytes
    assert bound_words(["Alpha"], max_count=0, max_bytes=100) == ()
    assert bound_words(["Alpha"], max_count=10, max_bytes=0) == ()
    with pytest.raises(ValueError):
        bound_words(["Alpha"], max_count=-1, max_bytes=10)
    with pytest.raises(ValueError):
        bound_words(["Alpha"], max_count=10, max_bytes=-1)


def test_hint_prompt_is_plain_names_with_no_label() -> None:
    assert hint_prompt([]) is None
    assert hint_prompt(["  ", "\n"]) is None
    assert hint_prompt(["Pumpernickel", "conservatory"]) == "Pumpernickel, conservatory."
