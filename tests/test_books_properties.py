"""Properties of the two decisions that must hold for any input: what is offered, and that a saved place never goes back."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st
from onmysayso_books.sources import Bookmark
from onmysayso_tools.offer import offer

places = st.tuples(st.integers(0, 5), st.integers(0, 20))
matches = st.lists(st.tuples(st.integers(), st.booleans(), st.booleans()), max_size=6)  # (id, exact, going)


@given(matches, st.booleans())
def test_nothing_is_started_unasked_unless_it_is_the_one_clear_match(found: list[tuple[int, bool, bool]], sure: bool) -> None:
    out = offer(found, exact=lambda m: m[1], going=lambda m: m[2], sure=sure)
    assert (out.verdict == "none") == (not found) and all(item in found for item in out.items)
    if out.verdict == "start":
        assert sure and len(out.items) == 1 and out.items[0][1] and out.items[0][2]
        assert sum(1 for m in found if m[1] and m[2]) == 1
    if out.verdict == "confirm":
        assert len(out.items) == 1
    if out.verdict == "choose":
        going = [m[2] for m in out.items]
        assert len(going) > 1 and going == sorted(going, reverse=True)  # those in progress first


@given(places, st.lists(places, max_size=30))
def test_a_saved_place_never_goes_back(start: tuple[int, int], heard: list[tuple[int, int]]) -> None:
    written: list[tuple[int, int]] = []

    def write(place: tuple[int, int], *_: bool) -> bool:
        written.append(place)
        return True

    mark = Bookmark(start, write, restart=False)
    for place in heard:
        mark.save(place, final=True)
    assert written == sorted(written) and all(place >= start for place in written)
