"""Short lists of trimmed versions of what was said, for a decision model to pick one of.

The model never writes text: every candidate is a contiguous slice of the person's own words, with the wake phrase,
politeness, the command words and, in one version, a trailing time cut off.
"""

from __future__ import annotations

import re

_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay|alright|um|uh|so|now|say ?so|please|just|also|actually|can you|could you|would you|will you|"
    r"go ahead and|i want you to|i need you to|i(?: would|'d) like you to)\b[ ,.!:]*)+",
    re.I,
)
_TAIL = re.compile(r"(?:[ ,]+(?:please|thanks|thank you|for me|ok|okay|say ?so))*[ .?!,;:]*$", re.I)
_TIME_TAIL = re.compile(
    r"[ ,]+(?:today|tonight|tomorrow|right now|now|later|this (?:morning|afternoon|evening|week|weekend))$", re.I)
_EMPTY = frozenset({"it", "that", "this", "them", "those", "these", "something", "one", "a", "the", "my", "all", "everything"})
MAX_CANDIDATES = 3


def plain_apostrophes(text: str) -> str:
    return text.replace("\u2019", "'")


def command_body(text: str) -> str:
    """``text`` without the wake phrase, politeness and closing punctuation."""
    body = plain_apostrophes(text).strip()
    body = _LEAD.sub("", body)
    return _TAIL.sub("", body).strip()


# Words about something, not a request to do it now: a question about what was done, a memory, a refusal.
_ASKED_ABOUT = re.compile(r"^(?:why|how come|did|didn't|have you|has|were you|was|when did|who|(?:you |do you )?remember when)\b", re.I)
_REFUSING = re.compile(
    r"\b(?:don't|do not|doesn't|does not|didn't|did not|shouldn't|should not|can't|cannot|couldn't|won't|wouldn't|never|"
    r"no need|stop (?!learning mode\b)\w+ing)\b", re.I)
_DO_REMEMBER = re.compile(r"\b(?:don't|do not|never) forget\b", re.I)  # "don't forget" asks for something


def must_not_act(text: str) -> bool:
    """Whether a routed action must leave ``text`` to the chat model. Shared by every route that changes something; it
    errs towards the chat model, which can read what was meant."""
    body = command_body(text)
    return bool(_ASKED_ABOUT.search(body) or _REFUSING.search(_DO_REMEMBER.sub("", body)))


def candidates(text: str, before: re.Pattern[str] | None = None, after: re.Pattern[str] | None = None) -> tuple[str, ...]:
    """The free text left once the command words are cut off, longest first; none when no command words were found.

    ``before`` is matched at the start of the body, ``after`` at its end. A version without a trailing time is offered too."""
    body = command_body(text)
    rest: str | None = None
    if before is not None and (m := before.match(body)):
        rest = body[m.end():]
        if after is not None and (tail := after.search(rest)):
            rest = rest[:tail.start()]
    elif after is not None and (m := after.search(body)) and m.start() > 0:
        rest = body[:m.start()]
    if rest is None:
        return ()
    rest = _TAIL.sub("", rest).strip(" ,:;-")
    out: list[str] = []
    for candidate in (rest, _TIME_TAIL.sub("", rest).strip(" ,:;-")):
        if candidate and candidate.lower() not in _EMPTY and candidate not in out:
            out.append(candidate)
    return tuple(out[:MAX_CANDIDATES])
