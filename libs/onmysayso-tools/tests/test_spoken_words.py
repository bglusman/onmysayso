"""What somebody meant to say, without the sounds they began twice."""

import pytest
from onmysayso_tools.spoken_words import without_stutter


@pytest.mark.parametrize(("said", "meant"), [
    ("d-d-dinner is ready", "dinner is ready"), ("D-dinner is ready", "dinner is ready"), ("di-di-dinner is ready", "dinner is ready"),
    ("the the parcel is here", "the parcel is here"), ("The, the parcel is in the hall", "The parcel is in the hall"), ("I I I think we we should go", "I think we should go"),
    ("I-I think so", "I think so"), ("dinner is is ready", "dinner is ready"),
])
def test_what_was_begun_twice_is_said_once(said: str, meant: str) -> None:
    assert without_stutter(said) == meant


@pytest.mark.parametrize("text", [
    "bye bye", "bye-bye", "so-so", "re-read the letter", "your t-shirt", "no no no", "very very late", "we had had enough", "night night", "x-ray", "knock-knock", "she can't do it, it hurts, to be fair",
    "a day in, a day out", "ding ding ding", "well-lit", "the theatre", "to town", "co-op", "the light is on on the porch", "log in in ten minutes", "turn it on on time", "plan A, a good one, is on", "that that dog is gone",
    "what it is is a mess", "no-no-no", "ho-ho-ho",
])
def test_doubles_that_are_meant_stay(text: str) -> None:
    assert without_stutter(text) == text
