"""Forgetting takes two turns: the first says what would go and asks, and only a plain yes in the next one forgets exactly that.

The model decides neither: its ``forget`` call only finds. The question is the core's own sentence, whatever the model says, and the yes
is read here, before the model sees the turn."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Collection
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any

from onmysayso_memory.memory import Event, Viewer, fts_query, words
from onmysayso_tools.outcome import Failed, Looked, Malformed, Untried
from onmysayso_tools.tools import ToolContext

from household.private_match import hidden_from_household

log = logging.getLogger("household.forget")
ANSWER_S = 60.0  # for the yes
MOST = 5  # all of them are read out: more is nothing a person can agree to by ear
SHOWN_CHARS = 120
_ORDER = ("First", "Second", "Third", "Fourth", "Fifth")

_YES = re.compile(r"\W*(?:(?:yes|yeah|yep|yup|sure|please|ok|okay)\b\W*)*(?:(?:do it|do that|please do|go ahead|i'm sure|i’m sure|i am sure"
                  r"|(?:please )?(?:go ahead and )?(?:forget|delete|remove) (?:it|that|them|those|these|both|all|(?:all|both) of (?:it|them|those|these)))\W*(?:please\W*)?)?", re.I)
_THAT_ONE = re.compile(r"\W*(?:yes|yeah|yep|yup)\W+(?:please\W+)?(?:(?:forget|delete|remove)\W+)?(?:that|this) one\W*(?:please\W*)?", re.I)
_STARTS_YES = re.compile(r"\W*(?:yes|yeah|yep|yup)\b", re.I)
_SAID_YES = re.compile(r"\b(?:yes|yeah|yep|yup|sure|do it|do that|please do|go ahead|forget|delete|remove)\b", re.I)
_NO = re.compile(r"\W*(?:no|nope|nah|don't|don’t|do not|never ?mind|cancel|keep (?:it|that|them|those|these|all of (?:it|them)))\b"
                 r"(?:\W+(?:no|thanks|thank you|don't|don’t|do not|please|keep it|keep them|keep that|do it|do that|forget it|forget them|forget that))*\W*", re.I)


@dataclass(frozen=True)
class Asked:
    """What somebody was asked about: exactly these texts, all said by ``user``. Talk that says one of them again is among them."""

    user: str
    texts: tuple[str, ...]
    local: bool  # they may see person-private events: the question came from such a turn
    until: float
    read_out: tuple[str, ...] = ()  # as they were said, long ones shortened
    again: bool = False  # the question was put a second time, for a plain yes or no
    more: bool = False  # and for more words, to know the voice
    copies: tuple[str, ...] = ()  # what repeats a read-out text in the copies kept for a mark: goes with it, never to memory
    private: bool = True  # whether what was found, read out or deleted includes anything a household viewer could not see

    @property
    def it(self) -> str:
        return "it" if len(self.read_out) == 1 else "them"


def _plain(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.lower())) + " "


def repeats(text: str, fact: str) -> bool:
    """Whether ``text`` says ``fact`` again, in whatever case and punctuation."""
    return bool(_plain(fact).strip()) and _plain(fact) in _plain(text)


def _short(text: str) -> str:
    text = text.strip()
    return (text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS].rsplit(" ", 1)[0]).rstrip(".")




def closest(what: str, found: list[Event]) -> list[str]:
    """The texts that hold the most of the words of ``what``: a search returns whatever holds any of them. Remembered facts come
    before talk about them, or each time somebody asked for one would count as one more."""
    asked = words(fts_query(what).replace('"', "").replace(" OR ", " "))
    scored = [(len(asked & words(f"{e.text} {e.raw_transcript}")), e) for e in found]
    top = max((n for n, _ in scored), default=0)
    best = [e for n, e in scored if n == top and top]
    return list(dict.fromkeys(e.text for e in ([e for e in best if e.kind == "remember"] or best)))


class ForgetRequest:
    """One turn's part in it. ``before``: what the turn before asked about. ``asked``: what this one does, over all its calls."""

    def __init__(
        self,
        before: Asked | None = None,
        clock: Callable[[], float] = time.monotonic,
        *,
        find_extra: Callable[[str, str], list[str]] | None = None,
        delete_extra: Callable[[str, Collection[str]], int] | None = None,
    ) -> None:
        self._before, self._clock = before, clock
        self._find_extra = find_extra
        self._delete_extra = delete_extra
        self.asked: Asked | None = None
        self.touched_private = False
        self._named: tuple[str, ...] = ()  # what is read out
        self._too_many = 0
        self.put = False  # the question was part of the reply
        self.gone: tuple[str, ...] = ()

    @property
    def quiet(self) -> bool:
        """This turn repeats what is to be forgotten, so it does not go to memory either. (The debug request log is separate: it expires.)"""
        return self.asked is not None or bool(self.gone)

    @property
    def has_line(self) -> bool:
        return self.asked is not None or self._too_many > 0

    def line(self, *, after_words: bool) -> str:
        """What the core says at the end of this turn. ``after_words``: the model said something before, perhaps that it is done."""
        out = ["Nothing is forgotten yet."] if after_words else []
        if self._too_many:
            out.append(f"I found {self._too_many} {'other ' if self._named else ''}things like that, too many to forget at once. Please say more exactly which one you mean.")
        shown = [s if s == t.strip().rstrip(".") else f"{s}, and so on" for t, s in zip(self._named, map(_short, self._named), strict=True)]
        if len(shown) == 1:
            out.append(f"I have this: {shown[0]}. Shall I forget it?")
        elif shown:
            out.append(f"I have {len(shown)} things like that. {' '.join(f'{n}: {t}.' for n, t in zip(_ORDER, shown, strict=False))} Shall I forget all of them?")
        return " ".join(out)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        what = args.get("what")
        if not isinstance(what, str) or not what.strip():
            return Malformed("error: missing argument(s) ['what']")
        if ctx.guest or ctx.no_store:
            return Failed("refused: nothing can be forgotten for a guest or off the record", "I can't forget things on this turn")
        # Core-internal lookup uses the person's own read capability (enforced by TurnMemoryView._viewer),
        # only when the turn is NOT hosted (brain.py sets allow_core_private_lookup = not use_hosted).
        local = ctx.private or ctx.person_visibility or bool(getattr(ctx.memory, "allow_core_private_lookup", False))
        others = bool(getattr(ctx.memory, "others_listening", False))
        # What is found is read out, so with others listening it is looked up without the private records.
        core_ctx = nullcontext if others else getattr(ctx.memory, "allow_core_private", nullcontext)
        try:
            with core_ctx():
                found = ctx.memory.search(what, Viewer(ctx.user, local=local, guest=ctx.guest), scope="person", limit=50, strict=True)
        except Exception as e:  # noqa: BLE001 - said aloud and logged: "nothing found" would be wrong
            log.error("the search for what to forget failed: %s", type(e).__name__)
            return Failed("error: not all of the memory could be searched, so nothing is forgotten",
                          "I can't look through all of my memory right now, so I haven't forgotten anything")
        public = Viewer(ctx.user, local=False, guest=ctx.guest)
        found_private = any(hidden_from_household(e, public) for e in found)
        if found_private:
            self.touched_private = True
        own = [e for e in found if e.said_by == ctx.user]
        texts = closest(what, own)
        # Recent turns and marks say again what was said alone, and nothing tells which of it is private.
        extra = self._find_extra(ctx.user, what) if self._find_extra is not None and not others else []
        # Words only in a mark (its note) are a find of their own where memory has none, and are read out like one.
        # Not to an assumed voice: the copies do not say which of them are for this person alone.
        unsure = bool(getattr(ctx.memory, "unsure_whose", False))
        merged = texts or ([] if unsure else list(dict.fromkeys(extra)))
        if not merged and others:  # always the same words, so they do not tell that there is something
            return Untried(f"Nothing that others may hear matched {what!r}.", "I found nothing like that which others here may hear. Ask me again when we are alone")
        if not merged and unsure:
            # Said whether or not there is a private one: it must not tell.
            return Untried(f"Nothing matched {what!r}. Private notes were not searched, because it is not certain whose voice this is.",
                           "I couldn't tell whose voice that was, so I didn't look through private notes, and I found nothing else like that")
        if not merged:
            return Untried(f"Nothing matched {what!r}.", "I found nothing like that to forget", among="I found nothing to forget for {n} of those",
                           name=what, named=f"I found nothing about {what} to forget")
        named = tuple(dict.fromkeys([*self._named, *merged]))
        if len(named) > MOST:
            self._too_many = max(self._too_many, len(set(merged) - set(self._named)))
            return Looked(f"Nothing is forgotten. {len(merged)} things match {what!r}, too many at once. The person is told so after your reply. Do not mention it.")
        self._named = named
        talk = [e.text for e in own if any(repeats(e.text, t) for t in named)]  # it goes too: it says the same
        before = self.asked.texts if self.asked is not None else ()
        is_private = found_private or (bool(extra) and not texts) or (self.asked is not None and self.asked.private)
        ask_local = (self.asked.local if self.asked is not None else False) or (local and is_private)
        self.asked = Asked(ctx.user, tuple(dict.fromkeys([*named, *before, *talk])), ask_local, self._clock() + ANSWER_S,
                           tuple(map(_short, named)), private=is_private,
                           copies=tuple(t for t in extra if any(repeats(t, n) for n in named)))
        return Looked("Nothing is forgotten yet. After your reply the person is told what would be forgotten, and asked. Do not mention it, "
                      "and do not say that anything is or will be forgotten.")

    def answer(self, said: str, ctx: ToolContext, *, assumed: bool, no_voice_for: str | None = None) -> str | None:
        """The whole reply when ``said`` answers the question of the turn before. None: it does not, and the question is over.
        ``assumed``: it is taken for the person recognized a moment ago, and does not sound clearly most like them. That is not enough to forget anything."""
        before, self._before = self._before, None
        if before is None or before.user != ctx.user or ctx.guest:
            return None
        asks_back = said.rstrip().endswith("?")
        plain = not asks_back and ((_YES.fullmatch(said) and _SAID_YES.search(said)) or (len(before.read_out) == 1 and _THAT_ONE.fullmatch(said)))
        if self._clock() > before.until:
            return f"That was a while ago, so I kept {before.it}. If you still want that, ask me again." if plain else None
        if not asks_back and _NO.fullmatch(said):
            return f"Okay, I kept {before.it}."
        if not plain:
            if not _STARTS_YES.match(said):
                return None
            if before.again:
                return f"I didn't get a plain yes, so I kept {before.it}."
            # A yes and something more. The model would take it for a yes, and say that it is done.
            self.asked, self.put = replace(before, until=self._clock() + ANSWER_S, again=True), True
            return f"I haven't done anything yet. Shall I forget {before.it}? Please say just yes or no."
        if assumed:
            if before.more:
                return f"I still couldn't tell whose voice that was, so I kept {before.it}."
            self.asked, self.put = replace(before, until=self._clock() + ANSWER_S, more=True), True
            if no_voice_for:
                return f"I don't know your voice yet. Please ask somebody I know to say: meet {no_voice_for}."
            return f"I need to hear a little more to be sure it's you. Please say: yes, please go ahead and forget {before.it}."
        if before.private and getattr(ctx.memory, "others_listening", False):  # somebody joined since the question: it cannot be looked up now
            return f"Others are listening now, so I kept {before.it}. Ask me again when we are alone."
        self.gone = (*before.texts, *before.read_out)  # from here on they may be gone, also when this turn is cut short
        core_ctx = getattr(ctx.memory, "allow_core_private", nullcontext)
        try:
            with core_ctx():
                gone = ctx.memory.forget({"texts": list(before.texts)}, Viewer(ctx.user, local=before.local, guest=ctx.guest))
        except Exception as e:  # noqa: BLE001 - said aloud and logged: a remote store may be down, with the local part done
            log.error("forgetting failed: %s", type(e).__name__)
            return "I couldn't forget all of that just now. Please ask me again later."
        extra_gone = self._delete_extra(ctx.user, (*self.gone, *before.copies)) if self._delete_extra is not None else 0
        if not gone and not extra_gone:
            return "I couldn't forget that just now, so it is still there."
        return "Okay, I've forgotten that." if len(before.read_out) == 1 else f"Okay, I've forgotten those {len(before.read_out)} things."
