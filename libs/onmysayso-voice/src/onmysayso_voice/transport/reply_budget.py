"""How much of a reply is SPOKEN: a ceiling in words, never a goal.

A spoken answer that runs half a minute is a lecture. The model is asked for short answers, and this module is the part
that guarantees it: a reply over the limit is cut at a sentence boundary and ends with an offer to go on, and the rest is
kept so "go on" speaks the next chunk without asking the model again. A short reply is never touched or padded.

Two limits, both in words: the *target* (what the reply aims to stay under) and the *absolute* maximum (never exceeded;
it defaults to the target plus a few words, so a reply that only just overruns its last sentence is spoken whole rather
than chopped). Pure functions, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from onmysayso_voice.chunking import ABBREV_END  # one abbreviation rule for the chunker and the reply cutter

WORDS_PER_SECOND = 2.5  # spoken English, for converting a limit to seconds in logs and docs only
DEFAULT_TARGET_WORDS = 40  # about 16 s spoken: replies were running 50-80 words
DEFAULT_DETAIL_WORDS = 75  # about 30 s: asked for "in detail", "everything", a story
ABSOLUTE_SLACK_WORDS = 8  # absolute max = target + this unless set on its own
OFFER = "Want me to go on?"
_MIN_FILL = 0.5  # a boundary under the target that says less than this share of it loses to a later one under the absolute max

_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
_CLAUSE_END = re.compile(r"[,;:](?=\s|$)|[—–]|\s-\s")  # a comma or colon inside a token ("3,500", "12:30") is no boundary
_DETAIL = re.compile(
    r"\bin (?:detail|depth)\b|\bat length\b|\btell me everything\b|\beverything (?:you know )?about\b|\bstep by step\b"
    r"|\bwalk me through\b|\b(?:tell|read) me (?:a|the|another) (?:\w+ ){0,2}story\b|\bexplain (?:it |that |this )?"
    r"(?:fully|thoroughly)\b|\bthe long version\b|\bfull explanation\b|\bexplain in detail\b",
    re.IGNORECASE,
)
_CONTINUE = frozenset({
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "please", "go on", "go ahead", "continue", "keep going",
    "carry on", "more", "tell me more", "go on please", "yes please", "yes go on", "yeah go on", "please go on",
    "please continue", "yes continue", "yeah continue", "sure go on", "ok go on", "okay go on", "go on then",
    "and then", "what else",
})


def words(text: str) -> int:
    return len(text.split())


def seconds(word_count: int) -> float:
    return word_count / WORDS_PER_SECOND


def absolute_for(target: int, absolute: int | None = None) -> int:
    """The hard cap that goes with ``target`` (never below it)."""
    return max(target, absolute if absolute is not None else target + ABSOLUTE_SLACK_WORDS)


def wants_detail(text: str) -> bool:
    """The user asked for the long version ("explain in detail", "tell me everything", a story)."""
    return _DETAIL.search(text) is not None


def is_continue(text: str) -> bool:
    """A bare "yes" / "go on" / "continue" (with a little politeness around it)."""
    norm = " ".join(re.findall(r"[a-z']+", text.lower()))
    return norm in _CONTINUE


@dataclass(frozen=True)
class Spoken:
    """``say``: what to speak now (the offer included when cut). ``rest``: what is left, '' when nothing was cut."""

    say: str
    rest: str = ""

    @property
    def cut(self) -> bool:
        return bool(self.rest)


MIN_EARLY_WORDS = 3  # a "sentence" shorter than this is an abbreviation or an interjection ("Dr.", "Okay."), not worth a TTS call
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "vs", "e.g", "i.e"})  # "Dr. Smith" is no boundary
_EARLY_END = re.compile(r"[.!?]+[\"')\]]*\s")  # a boundary needs the whitespace after it to have ARRIVED: "3." may become "3.5"


def _abbreviation(head: str) -> bool:
    """``head`` ends in "Dr.", "p.m." or "(e.g.": no sentence end. Everything ``budget`` calls an abbreviation is one here."""
    last = head.split()[-1].strip("\"'()[]")
    return last.lower().rstrip(".") in _ABBREVIATIONS or ABBREV_END.search(last) is not None


_LIST_ITEM = re.compile(r"(?m)^[ \t]*(?:\d+[.)]|[-*\u2022])(?:[ \t]+|$)")


def _needs_whole(head: str) -> bool:
    """Markup that ``plain_speech`` can only clean up in the whole reply: a list, or a link that is still open."""
    return _LIST_ITEM.search(head) is not None or head.count("[") > head.count("]") or head.count("](") > head.count(")")


def early_sentence(buffer: str, target: int | None) -> str | None:
    """The first complete sentence of a reply that is still being written, or None while there is none yet (or never).

    Safe to speak before the reply is finished: ``budget`` keeps a first sentence of at most ``target`` words in every
    outcome (a reply within the cap is whole; a longer one is cut at the last boundary under the target, or under the cap,
    and that boundary is never before this one), and a game ruling is spoken whole. A first sentence longer than the
    target is not returned: ``budget`` might cut inside it. ``target`` None means no limit."""
    for match in _EARLY_END.finditer(buffer):
        head = buffer[:match.end()].strip()
        count = words(head)
        if count < MIN_EARLY_WORDS or _abbreviation(head):
            continue
        return head if (target is None or count <= target) and not _needs_whole(head) else None
    return None


def early_prefix(buffer: str, target: int | None, spoken: int) -> str | None:
    """The longest run of complete sentences from the start of ``buffer`` that is within ``target`` words and longer than the
    ``spoken`` characters already said; None when there is no more yet. Safe for the same reason as ``early_sentence``:
    ``budget`` never cuts before a boundary that is within the target."""
    best: str | None = None
    for match in _EARLY_END.finditer(buffer):
        head = buffer[:match.end()].strip()
        if (target is not None and words(head) > target) or _needs_whole(head):
            break
        if len(head) > spoken and not _abbreviation(head):
            best = head
    return best


def _boundaries(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """``(end offset, words up to it)`` for each place ``pattern`` ends a unit, in order."""
    out: list[tuple[int, int]] = []
    for match in pattern.finditer(text):
        end = match.end()
        if pattern is _SENTENCE_END and ABBREV_END.search(text[:end]):
            continue  # "e.g." and "Dr." end a word, not a sentence
        count = words(text[:end])
        if count:
            out.append((end, count))
    return out


def plain_question(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def last_question(text: str, *, max_chars: int = 200) -> str | None:
    """The last sentence of ``text`` ending in '?', printable and within ``max_chars``, excluding ``OFFER``."""
    if not (s := text.strip()).endswith("?"):
        return None
    ends = _boundaries(s, _SENTENCE_END)
    q = s[max(ends[-2][0] if len(ends) >= 2 else 0, s.rfind("\n") + 1):].strip()
    return q if len(q) <= max_chars and not any(ord(c) < 32 or ord(c) == 127 for c in q) and plain_question(q) not in ("", plain_question(OFFER)) else None


def budget(text: str, target: int, absolute: int | None = None) -> Spoken:
    """Fit ``text`` to the limits. Unchanged when it is within the absolute max; otherwise cut at the last sentence
    boundary (preferring one under the target), else the last clause boundary, else at a word, always at or under the
    absolute max. The offer is appended after the cut and does not count toward either limit."""
    text = text.strip()
    cap = absolute_for(target, absolute)
    if words(text) <= cap:
        return Spoken(text)
    sentences = _boundaries(text, _SENTENCE_END)
    under_target = [b for b in sentences if b[1] <= target]
    under_cap = [b for b in sentences if b[1] <= cap]
    pick: tuple[int, int] | None = None
    if under_target and under_target[-1][1] >= target * _MIN_FILL:
        pick = under_target[-1]
    elif under_cap:
        pick = under_cap[-1]
    if pick is not None:
        head = text[:pick[0]].strip()
    else:
        clauses = [b for b in _boundaries(text, _CLAUSE_END) if b[1] <= cap]
        if clauses:
            pick = clauses[-1]
            head = text[:pick[0]].strip().rstrip(",;:-—– ") + "."
        else:
            ends = [m.end() for m in re.finditer(r"\S+", text)]
            pick = (ends[cap - 1], cap)
            head = text[:pick[0]].strip().rstrip(",;:-—– ") + "."
    return Spoken(f"{head} {OFFER}", text[pick[0]:].strip())  # by character offset: "w3—w4" is one token, two words
