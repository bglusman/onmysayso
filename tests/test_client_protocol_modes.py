"""librarian-protocol has no internal deps, so it keeps its own copy of the privacy-mode order. Here, where both
libs may be imported, the copy must agree with librarian_memory (the owner of the order), pair by pair."""

import itertools

import pytest
from librarian_memory import memory
from librarian_protocol import messages as m


def test_mode_order_matches_librarian_memory():
    assert m.MODES == memory.MODES


@pytest.mark.parametrize("a,b", list(itertools.product(memory.MODES, memory.MODES)))
def test_tighten_agrees_with_most_restrictive(a, b):
    assert m.tighten(a, b) == memory.most_restrictive(a, b)


@pytest.mark.parametrize("derived", memory.MODES)
def test_guest_hint_never_changes_the_mode(derived):
    assert m.tighten(derived, "guest") == derived  # guest is a flag, not a mode; children are set by the device only


@pytest.mark.parametrize("derived", memory.MODES)
def test_a_speaker_limit_never_changes_the_mode(derived):
    assert [m.tighten(derived, limit) for limit in m.SPEAKER_LIMITS] == [derived] * len(m.SPEAKER_LIMITS)


def test_every_hint_is_a_mode_guest_or_a_speaker_limit():
    assert set(m.HINTS) == set(memory.MODES) | {memory.GUEST} | set(m.SPEAKER_LIMITS)


def test_seeded_mismatch_is_caught():
    swapped = ("normal", "off_the_record", "private")
    assert swapped != memory.MODES
    assert max(("private", "off_the_record"), key=swapped.index) != memory.most_restrictive("private", "off_the_record")
