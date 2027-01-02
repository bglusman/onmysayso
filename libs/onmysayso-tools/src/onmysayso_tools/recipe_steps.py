"""Plain recipe requests go to the recipe tool without the model deciding.

A small model asked for "a recipe for chicken curry" answered from its own memory and never called the tool, so the
recipe was invented. Clear requests ("find me a recipe for X", "ingredients for X", "next step") are matched here and run
through the same gated dispatch as a model call (``call`` is ``dispatch_tool`` bound to this turn). Everything else is left
to the model. The tool itself is stateless; the cursor below only remembers, per speaker and tier and for a while, which recipe
and step this route last read, so "next step" knows where it is. Bare commands ("next", "go back", "say that again") only
count while the last turn was a recipe turn; anything else the model handled makes the cursor stale, so those words go
back to media control and the model. Only a short dish or ingredient name is sent out, never the rest of an utterance.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace

from onmysayso_tools.outside import plain

CURSOR_TTL_S = 1800.0
CURSOR_MAX = 64
NOT_OFFERED = "I can't look up recipes on this turn."

_LEAD = r"^(?:(?:please|hey|ok|okay|say ?so|can you|could you|would you|will you|i(?: would|'d) like|i want|i need|what's|whats)[ ,]*)*"
_PUNCT = re.compile(r"[^\w' ]+|_")  # keeps accented letters: "crème brûlée" is one dish name
MAX_QUERY_WORDS = 5
# Words that make a "query" a sentence about someone, not a dish or an ingredient: left to the model, and not sent out.
_CLAUSE_WORDS = frozenset(
    "because that who whom whose which my our your after before when while since if she he her his they their we i me us "
    "is are was were has have had am do does did can could would should will shall not no".split())
_REFERENCE = frozenset({"that", "it", "this", "these", "those", "them", "that one", "this one", "it again"})
_ORDINAL = re.compile(r"^(?:the )?(?:first|second|third|fourth|fifth|last|other|same|previous|one before|one after)\b|\bones?$")
_FIND = (r"(?:(?:find|search for|look up|get|show|give|tell|read)(?: me)?\s+)?(?:a |an |the |some |any )?"
         r"(?:good |easy |simple |quick )?")
_SEARCH = re.compile(_LEAD + _FIND + r"recipes? (?:for|to make|of) (?P<q>.+)$")
_BY_ING = re.compile(_LEAD + _FIND + r"recipes? (?:with|using|that (?:uses|has|have)) (?P<q>.+)$")
_ING_FOR = re.compile(_LEAD + r"(?:what (?:are|is) )?(?:the )?ingredients (?:for|in|of|to make) (?P<q>.+)$")
_STEP_WORD = re.compile(r"\b(?:step|recipe|cooking)\b")
_ING_BARE = re.compile(_LEAD + r"(?:what (?:are|is) )?(?:the )?ingredients(?: again)?$")
_NEXT = re.compile(_LEAD + r"(?:go (?:on )?to |read |tell me |what's |whats |what is )?(?:the )?next(?: step)?$")
_REPEAT = re.compile(_LEAD + r"(?:repeat(?: (?:that|the|this)(?: last)? step| step)?|say (?:that|the step|that step) again)$")
_FIRST = re.compile(_LEAD + r"(?:start (?:the )?(?:recipe|cooking)|read (?:me )?(?:the )?first step|first step|begin(?: the recipe)?|read step (?:1|one))$")
_PREV = re.compile(_LEAD + r"(?:go back|previous step|(?:the )?step before(?: that)?)$")
_TAIL = re.compile(r"\s+(?:please|now|tonight|today|for dinner|for me)$")


@dataclass(frozen=True)
class RecipeAsk:
    kind: str  # search | ingredients | next | repeat | first | previous
    query: str = ""
    by: str = "name"
    explicit: bool = True  # the words "step" or "recipe" were said (a bare "next" is not clearly about the recipe)


def clean_query(raw: str) -> str | None:
    """A dish or ingredient name worth sending out: short, with no clause words. None otherwise (the model decides)."""
    q = re.sub(r"^(?:the|a|an|some)\s+", "", re.sub(r"\s+recipe$", "", _TAIL.sub("", raw).strip()))
    words = q.split()
    # A possessive ("dad's diet") names a person's thing, not a dish; "shepherd's pie" is left to the model, which can ask.
    if not words or len(words) > MAX_QUERY_WORDS or any(w in _CLAUSE_WORDS or "'" in w for w in words):
        return None
    return q


def recipe_directive(text: str) -> RecipeAsk | None:
    """The recipe action a plain spoken request asks for, else None (the model handles it)."""
    t = " ".join(_PUNCT.sub(" ", text.lower().replace("\u2019", "'")).split())
    if not t:
        return None
    for rx, by in ((_BY_ING, "ingredient"), (_SEARCH, "name")):
        if m := rx.match(t):
            q = _TAIL.sub("", m["q"]).strip()
            if q in _REFERENCE:  # "the recipe for that": the dish the cursor is on ("with that": the model decides)
                return RecipeAsk("ingredients") if by == "name" else None
            if _ORDINAL.search(q) or (q := clean_query(q)) is None:
                return None  # "the second one", or a whole sentence: the model has the conversation
            return RecipeAsk("search", q, by)
    if m := _ING_FOR.match(t):
        q = _TAIL.sub("", m["q"]).strip()
        if q in _REFERENCE:
            return RecipeAsk("ingredients", explicit="recipe" in t)
        # "ingredients in my blood pressure medication" is not a recipe: a name is searched only when a recipe is meant
        if "recipe" not in t or _ORDINAL.search(q) or (q := clean_query(q)) is None:
            return None
        return RecipeAsk("ingredients", q)
    if _ING_BARE.match(t):
        return RecipeAsk("ingredients", explicit=False)
    for rx, kind in ((_NEXT, "next"), (_FIRST, "first"), (_PREV, "previous"), (_REPEAT, "repeat")):
        if rx.match(t):
            return RecipeAsk(kind, explicit=bool(_STEP_WORD.search(t)))
    return None


@dataclass(frozen=True)
class RecipeKey:
    """Whose place in a recipe this is: the device, the account on it and the tier the turn ran at. A guest turn on a shared
    device never continues an adult's recipe."""

    device: str
    account: str
    tier: str


@dataclass
class _Place:
    rid: str
    name: str
    n: int
    expires: float
    fresh: bool = True  # the last turn for this key was a recipe turn
    followed: bool = False  # it still was when the turn now running began


class RecipeCursors:
    """Where each speaker is in a recipe this route read (in memory, bounded, expiring)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._lock = clock, threading.Lock()
        self._places: OrderedDict[RecipeKey, _Place] = OrderedDict()

    def get(self, key: RecipeKey) -> _Place | None:
        with self._lock:
            place = self._places.get(key)
            if place is not None and place.expires <= self._clock():
                del self._places[key]
                return None
            return place

    def put(self, key: RecipeKey, rid: str, name: str, n: int) -> None:
        with self._lock:
            self._places[key] = _Place(rid, name, n, self._clock() + CURSOR_TTL_S)
            self._places.move_to_end(key)
            while len(self._places) > CURSOR_MAX:
                self._places.popitem(last=False)

    def new_turn(self, key: RecipeKey, *, keep: bool) -> None:
        """A turn begins: remember whether it follows a recipe turn; without ``keep`` the place also turns stale."""
        with self._lock:
            if (place := self._places.get(key)) is not None:
                self._places[key] = replace(place, followed=place.fresh, fresh=place.fresh and keep)

    def followed(self, key: RecipeKey) -> bool:
        place = self.get(key)
        return place is not None and place.followed

    def stale(self, key: RecipeKey) -> None:
        """Another turn (the model's, media control) came between: bare "next" no longer means the recipe."""
        with self._lock:
            if (place := self._places.get(key)) is not None:
                self._places[key] = replace(place, fresh=False)

    def drop(self, key: RecipeKey) -> None:
        """The model read the recipe tool itself, so this position no longer says where the conversation is."""
        with self._lock:
            self._places.pop(key, None)


def _spoken_ingredients(out: str) -> str:
    """The tool's ingredient text without its instruction to the model."""
    return out.split(" Read the name", 1)[0].strip()


def _name_of(ingredients_text: str) -> str:
    return re.split(r" \(|: ", ingredients_text, maxsplit=1)[0].strip()


def run_recipe_ask(ask: RecipeAsk, call: Callable[[dict[str, object]], str], cursors: RecipeCursors,
                   key: RecipeKey) -> str | None:
    """Run one matched request through ``call`` (the gated tool dispatch) and return what to say; None leaves it to the
    model (a step command with no recipe in progress)."""
    place = cursors.get(key)

    def ingredients(rid: str, others: str = "") -> str:
        out = plain(call({"action": "ingredients", "id": rid}))
        if out.startswith(("error", "refused", "failed")):
            return "I couldn't read that recipe just now."
        text = _spoken_ingredients(out)
        cursors.put(key, rid, _name_of(text), 0)
        return f"{text} Say next step to begin.{others}"

    def find(query: str, by: str) -> str:
        out = plain(call({"action": "search", "query": query, "by": by}))
        if out.startswith("refused"):
            return NOT_OFFERED
        if out.startswith("error"):
            return "The recipe service isn't answering right now."
        try:
            hits = json.loads(out)["results"]
        except (ValueError, KeyError, TypeError):
            return f"I couldn't find a recipe for {query} in my collection. Should I look on the web?"
        if not hits:
            return f"I couldn't find a recipe for {query} in my collection. Should I look on the web?"
        more = [h["name"] for h in hits[1:3] if isinstance(h, dict) and h.get("name")]
        return ingredients(str(hits[0]["id"]), f" Other matches: {', '.join(more)}." if more else "")

    if ask.kind == "search":
        return find(ask.query, ask.by) if ask.query else None
    if ask.kind == "ingredients":
        if ask.query:
            return find(ask.query, "name")
        # a bare "what are the ingredients" or "...for that" only means the recipe while the last turn was a recipe turn
        return ingredients(place.rid) if place is not None and (ask.explicit or place.fresh) else None
    if place is None or not (ask.explicit or place.fresh):
        return None
    n = {"next": place.n + 1, "repeat": max(place.n, 1), "first": 1, "previous": max(place.n - 1, 1)}[ask.kind]
    out = plain(call({"action": "step", "id": place.rid, "n": n}))
    if out.startswith(("error", "refused")):
        return "I couldn't read that step just now."
    if out.startswith("Step "):
        cursors.put(key, place.rid, place.name, n)
    return out
