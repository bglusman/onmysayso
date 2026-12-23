"""Open-ended audiobook requests ("play me an audiobook", "pick one for me") go to the media tool without the model.

The model answered that there were no audiobooks without looking (there were 149). These few fixed requests are matched here and
run through the same gated dispatch as a model call. A request that names a book is left to the model and the tool.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from librarian_tools.outcome import Unsure

_LEAD = (r"^(?:(?:please|librarian|hey|hi|ok|okay|so|well|yes|yeah|can you|could you|would you|will you|just|i want you to|i(?: would| d) like"
         r"(?: you)? to|let s|try to) )*")
_NOT_ROOM = r"(?!(?:please|now|then|for|to|thanks|thank|speakers?|sound ?bar)\b)"
_ROOM = rf"(?: (?:on|in|through) (?:the |my )?(?P<room>{_NOT_ROOM}\w+(?: {_NOT_ROOM}\w+)?)(?: speakers?| sound ?bar)?)?"
_TAIL = r"(?: (?:please|now|then|for me|for us|to me|thanks|thank you))*$"
_BOOK = r"(?:audio ?books?|book on tape)"
_SUGGEST = (
    re.compile(_LEAD + rf"(?:play|start|put on|find|read|listen to|hear|suggest|recommend)(?: me| us)? (?:an?|some|any|another) {_BOOK}(?: for me)?"
               + _ROOM + _TAIL),
    re.compile(_LEAD + rf"(?:what|which) {_BOOK} (?:do (?:we|you|i) have|are there|are available|can you play|have (?:we|you) got)" + _TAIL),
    re.compile(_LEAD + rf"(?:do (?:we|you|i) have|are there|have (?:we|you) got) (?:any|some) {_BOOK}" + _TAIL),
    re.compile(_LEAD + rf"(?:list|show me|tell me) (?:the |my |our |your |some )?{_BOOK}" + _TAIL),
    re.compile(_LEAD + rf"(?:what|which) {_BOOK} (?:would|do) you (?:suggest|recommend)" + _TAIL),
)
_PICK_BOOK = re.compile(_LEAD + rf"(?:pick|choose|select) (?:me |us )?(?:an?|any|some) {_BOOK}(?: for me)?(?: and play it)?" + _ROOM + _TAIL)
# Only right after a list of audiobooks to choose from: these words name nothing themselves.
_PICK_ONE = re.compile(_LEAD + r"(?:(?:pick|choose|select|play) (?:one|any(?: one)?(?: of them)?|something|whichever)(?: of them)?(?: and play it)?"
                       r"|you (?:pick|choose|decide)(?: one)?|surprise me|any(?: one)?(?: of them)?|dealer s choice)(?: for me| for us)?" + _ROOM + _TAIL)
_ABOUT = re.compile(r"\baudio ?books?\b|\bbooks?\b|\bnovel\b", re.I)


@dataclass(frozen=True)
class AudiobookAsk:
    pick: bool  # choose one and play it; otherwise say what there is
    room: str = ""


def is_about_books(texts: Iterable[str]) -> bool:
    return any(_ABOUT.search(t) for t in texts)


def audiobook_directive(text: str, *, books_offered: bool) -> AudiobookAsk | None:
    said = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    for pick, forms in ((False, _SUGGEST), (True, (_PICK_BOOK, *((_PICK_ONE,) if books_offered else ())))):
        for form in forms:
            if m := form.match(said):
                return AudiobookAsk(pick, m.groupdict().get("room") or "")
    return None


def run_audiobook_ask(ask: AudiobookAsk, call: Callable[[dict[str, object]], str]) -> str | None:
    """Run it through ``call`` (the gated media dispatch) and return what to say; None leaves a refusal to the model."""
    room: dict[str, object] = {"room": ask.room} if ask.room else {}
    out = call({"action": "play", "kind": "audiobook", "pick": True, **room} if ask.pick
               else {"action": "suggest_audiobooks", **room})
    if out.startswith("refused"):
        return None
    if isinstance(out, Unsure):
        return "Sorry, I'm not sure whether it started playing."
    if out.startswith("error: "):
        why = out.removeprefix("error: ").removesuffix(" Tell the user that reason.")
        return f"Sorry, I {why}" if why.startswith("could not") else f"Sorry, {why}."
    return out
