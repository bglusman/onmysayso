"""Do a turn's words touch one of the person's private records? Only asked when the model may not see those records.

The answer decides who may see the turn later and whether it may use the network, so it must not miss a private matter named
by a word of its own ("dentist", "Zed"), and must not take everyday words ("go", "tomorrow") for one: then nearly
every turn would be private for a person who has a few private records.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from onmysayso_memory.memory import Viewer

from household.authority import PRIVATE_WARNINGS

BESIDE_PRIVATE = "beside_private"  # Event.meta: stored for one person only because a private matter was near, not for its words

# Words that say nothing about WHICH matter is meant: function words, everyday verbs and times. No noun that can BE the matter
# ("work", "house", "name"), and no skill's words: with those a turn is rather private once too often.
_EVERYDAY = frozenset("""
a about after again all also always am an and another any anybody anyone anything are as ask at away bad be because
been before being best better big bit both bring but by came can cannot come coming could day days did didn do does doesn
doing don done down each early else enough even ever every everybody everyone everything few find fine first for found from
gave get gets getting give go goes going gone good got great had has have haven having he hear heard hello help her here
hers hey him his hour hours how i if in into is isn it its just keep know last late later least left let lets like little ll
long look looking lot made make makes making many maybe me mean might mine minute minutes month more morning most much must
my myself need needs never new next nice night no nobody none not nothing now of off oh ok okay old on once one ones only or
other our out over own please probably put quite re really right said same saw say saying says see seen set shall she should
show since small so some somebody someone something soon sorry start still stop such sure take taken talking tell than thank
thanks that the their them then there these they thing things think this those though thought through time times to today
together told tomorrow tonight too took try trying turn turned two until up us use used ve very wait want wanted wants was
wasn way we week weeks well went were what whatever when where which while who whole whose why will with without won word
words would year years yes yesterday yet you your yours
""".split())


def distinctive(text: str) -> set[str]:
    """The words of ``text`` that could name a matter: folded as the full-text index folds them, everyday words left out."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c)).casefold()
    return {w for w in re.findall(r"[^\W_]+", plain) if len(w) > 1 and w not in _EVERYDAY}


_A_WILL = re.compile(r"\b(?:my|your|his|her|our|their|the|a|\w+['\u2019]s)\s+(?:(?:new|old|last|own|living)\s+)*will\b", re.IGNORECASE)  # the testament, not the verb


def _names(text: str, *, anywhere: bool) -> set[str]:
    """Everyday words written as names: "what about Will", "the Little House". A capital that starts a sentence says nothing by
    itself, so it counts only with ``anywhere``, for a record that is compared with a word the speaker did use as a name."""
    out = set()
    for m in re.finditer(r"(^|[.!?:]\s+|\s|[\"'(])([A-Z][a-z]+)", text or ""):
        starts = m.group(1) == "" or m.group(1)[0] in ".!?:"
        if (w := m.group(2).casefold()) in _EVERYDAY and (anywhere or not starts):
            out.add(w)
    return out | ({"a will"} if _A_WILL.search(text or "") else set())


def _own_words(event: Any) -> str:
    """What the record says, without the warning that the core puts before replies on private turns."""
    text = str(getattr(event, "text", "") or "")
    for warning in PRIVATE_WARNINGS:
        text = text.removeprefix(warning.strip())
    return f"{text} {getattr(event, 'raw_transcript', '') or ''}"


def hidden_from_household(event: Any, public: Viewer) -> bool:
    """True when ``event`` is not visibly household-safe to ``public`` (privacy first: unknown shape counts as private)."""
    vis = getattr(event, "visibility", None)
    no_store = getattr(event, "no_store", None)
    guest = getattr(event, "guest", None)
    if vis not in ("household", "person") or not isinstance(no_store, bool) or not isinstance(guest, bool):
        return True
    if not isinstance(getattr(event, "said_by", None), str):
        return True
    try:
        return not public.can_see(event)
    except Exception:  # noqa: BLE001 - privacy first: if we cannot tell, keep it private
        return True


def touches(command: str, event: Any, public: Viewer) -> bool:
    """Whether ``command`` shares a word that names something with this private record."""
    if not hidden_from_household(event, public):
        return False
    meta = getattr(event, "meta", None)
    if isinstance(meta, dict) and meta.get(BESIDE_PRIVATE) is True:
        return False
    record = _own_words(event)
    return bool(distinctive(command) & distinctive(record) or _names(command, anywhere=False) & _names(record, anywhere=True))
