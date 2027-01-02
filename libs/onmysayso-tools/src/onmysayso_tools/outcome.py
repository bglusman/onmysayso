"""What a tool result proves. The model reads the text; the core must also know what happened, and say so when the model cannot be
relied on. A result that is none of these (an answer, a question back, nothing to do) proves nothing either way."""

from __future__ import annotations

from collections.abc import Callable
from typing import Self


class Outcome(str):
    """A result's text for the model, with what may be said aloud about it: ``said`` names nothing; ``named`` is the same with
    ``name`` in it, for a turn in which ``name`` was already said; ``among`` is ``said`` for a turn in which something else worked,
    with "{n}" where the number of such results belongs.
    All are sentences without a capital or a full stop."""

    said = among = ""
    named: str
    name: str

    def __new__(cls, text: str, said: str = "", *, named: str = "", name: str = "", among: str = "") -> Self:
        out = super().__new__(cls, text)
        out.said, out.among, out.named, out.name = said or cls.said, among or said or cls.among or cls.said, named, name
        return out

    def tell(self, may_say: Callable[[str], bool], *, among: bool = False) -> str:
        return self.named if self.named and may_say(self.name) else self.among if among else self.said


class Changed(Outcome):
    """Something really changed: returned only once the change was accepted (or, in a dry run, would have been sent)."""

    said = "part of it did go through"  # of what was asked: "the rest" would claim that nothing else is missing


class Heard(Changed):
    """What was done is heard by the person at once: a spoken turn that asked for nothing else needs no words about it."""

    accounts_for: frozenset[str] = frozenset()  # the words of a request that this answers: any other word may be a second wish


class Failed(Outcome):
    """A change was asked for and did not happen."""

    said = "that didn't work"
    among = "{n} of those didn't work"


class Partly(Failed):
    """Some of what the request reached changed and some did not."""


class Untried(Failed):
    """Nothing was attempted: the request was understood, but it cannot be done here or nothing matches it."""

    nothing_by_name = False  # nothing has the name that was asked for: it may have been misheard


class Closed(Untried):
    """Refused because of what the turn has read. Another try in this turn is refused too, so nobody is made to try."""


class Malformed(Untried):
    """The call itself was no good: an unknown tool, or an argument that is missing or of the wrong type or format."""


class Unsure(Failed):
    """A change was asked for and the answer never came: it may have happened."""

    said = "I'm not sure that went through"
    among = "I'm not sure {n} of those went through"


class LookupFailed(Outcome):
    """A read-only lookup failed or was refused; not a failed change, and not a successful answer."""

    said = "that didn't work"


def went_wrong(out: str) -> bool:
    """A refusal or an error, also of a tool that only looks something up and so returns plain text."""
    if isinstance(out, Looked):
        return False
    return isinstance(out, (Failed, LookupFailed)) or out.startswith(("error", "refused", "failed"))


class Looked(str):
    """The call turned out to change nothing by itself: a question was answered, or a program ran (its own calls count)."""
