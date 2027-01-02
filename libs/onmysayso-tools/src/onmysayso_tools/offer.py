"""What to offer when something was asked for by name: a read-only decision, for any skill that looks a thing up before it
starts it (books here; audiobooks, recipes and the like alike).

The caller searches, and says of every match whether its name is the one said (``exact``) and whether the person is in the
middle of it (``going``). Nothing here starts, saves or asks anything.

- ``start``: one exact match the person is in the middle of. Start it and name it.
- ``confirm``: one match that was never started, or only resembles what was said. Ask first.
- ``choose``: several. Ask which, those in progress first.
- ``none``: nothing fits. Say so; never pick something else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Offer(Generic[T]):
    verdict: str  # start, confirm, choose, none
    items: tuple[T, ...] = ()


def offer(matches: Sequence[T], *, exact: Callable[[T], bool], going: Callable[[T], bool], sure: bool = True) -> Offer[T]:
    """``matches``: best first. ``sure``: False when somewhere could not be searched, so nothing is started unasked."""
    if not matches:
        return Offer("none")
    named = [m for m in matches if exact(m)]
    pool = named or list(matches)
    ordered = tuple(sorted(pool, key=lambda m: not going(m)))
    if named and sum(1 for m in named if going(m)) == 1:
        return Offer("start" if sure else "confirm", ordered[:1])
    return Offer("confirm" if len(ordered) == 1 else "choose", ordered)
