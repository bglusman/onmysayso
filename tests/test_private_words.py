"""A device must take for private at least what the core does by default: it does not learn a voice from that speech."""

from librarian_memory.memory import DEFAULT_PHRASES

from librarian_voice.speakerid.introduce import PRIVATE_WORDS


def test_every_private_phrase_of_the_core_contains_a_word_the_devices_know():
    phrases = [p for some in DEFAULT_PHRASES.values() for p in some]
    assert phrases and all(any(f" {w} " in f" {p} " for w in PRIVATE_WORDS) for p in phrases)
