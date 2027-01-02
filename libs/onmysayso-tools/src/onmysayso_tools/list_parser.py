"""Closed whole-sentence parser for the ``lists`` skill.

Every word must match an anchored shape; leftover words hand on. Unconfirmed ``X and Y`` item
phrases are flagged ``ambiguous`` so the form decision model (or chat model) decides whether
they are one item or two; code never guesses from a built-in word list.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from onmysayso_tools.form import HandOn, parse_bool_text
from onmysayso_tools.spoken_words import TAKEN_BACK_RE

ListAction = Literal["add", "read", "check", "tick", "remove", "clear", "names", "undo", "make_list", "delete_list"]

_LEAD_POLITE = re.compile(r"^(?:(?:please|hey|hi|ok|okay|just|can\s+you|could\s+you|would\s+you|will\s+you)[ ,]+)+", re.I)
_TAIL_POLITE = re.compile(r"(?:[ ,]+(?:please|thanks|thank\s+you|for\s+me|right\s+now|now))+[.!?]*$", re.I)
_BLOCK_RES = (
    (re.compile(r"^(?:no[, ]+)?(?:don't|do\s+not|didn't|did\s+not|never\s+mind|nevermind)\b|\b(?:don't|do\s+not)\s+(?:add|put|take|read|remove|delete|clear|make|create|tick|check|cross|mark)\b", re.I), "negated"),
    (re.compile(r"\b(?:tomorrow|tonight|yesterday|today|later|whenever|remind\s+me|every\s+(?:day|morning|night|evening|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|(?:on|this|next)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|weekend)|when\s+(?:i|we)\s+|if\s+(?:i|we)\s+|until\s+|after\s+we\s+|before\s+we\s+|in\s+(?:\d+|one|two|three|four|five|ten|fifteen|twenty|thirty)\s+(?:seconds?|minutes?|hours?|days?))\b", re.I), "timed_or_conditional"),
    (re.compile(r"\s+(?:and\s+then|then|and\s+also|also|plus|and)\s+(?:turn|switch|dim|brighten|set|play|stop|pause|skip|cancel|start|open|close|lock|unlock|remind|tell|ask|call|send|cook|make|check\s+the\s+weather|what(?:'s|\s+is)\s+the)\b", re.I), "compound_non_list"),
)
_SECOND_SENTENCE_RE = re.compile(r"[.!?;]\s+\S")
_NON_LIST_TARGETS = frozenset(
    "calendar calendars timer timers alarm alarms playlist playlists queue reminder reminders note notes "
    "diary journal email emails contact contacts tv television radio oven stove table floor wall shelf "
    "fridge counter fire light lights lamp lamps speaker speakers menu schedule".split()
)
_NON_LIST_LIST_WORDS = frozenset(
    "contact contacts email emails favorite favorites favourite favourites running playlist playlists "
    "music song songs note notes diary calendar reminder reminders mailing block blocked spam".split()
)
_NON_LIST_ITEMS = frozenset(
    "timer timers alarm alarms calendar playlist playlists weather song songs track tracks music "
    "email emails contact contacts reminder reminders note notes meeting appointment event events".split()
)
_CLEAR_BAD_WORDS = frozenset("on from off out ticked checked completed done finished".split())
_BAD_TARGET_WORDS = frozenset("from for off on onto in into out back what what's new with about".split())
_TICKED_PHRASE_RE = re.compile(r"^(?:the\s+|all(?:\s+the)?\s+)?(?:ticked|checked|completed|done|finished)(?:\s+off)?(?:\s+(?:ones|items|things|entries))?$", re.I)
_CLEAR_TICKED_RE = re.compile(
    r"^(?:clear|remove|delete|empty|clean\s+up)\s+(?:(?:the|all(?:\s+the)?)\s+)?(?:ticked|checked|completed|done|finished)(?:\s+off)?(?:\s+(?:ones|items|things|entries))?(?:\s+(?:from|off(?:\s+of)?|on|in)\s+(?P<list>.+))?$",
    re.I,
)
_TICK_PREFIX_RE = re.compile(r"^(?:tick|check|cross)\s+off\s+(?P<body>.+)$", re.I)
_TICK_SUFFIX_RE = re.compile(r"^(?:tick|check|cross)\s+(?P<items>.+?)\s+off(?:\s+(?:of\s+|on\s+|from\s+|in\s+)(?P<list>.+))?$", re.I)
_MARK_DONE_RE = re.compile(r"^mark\s+(?P<items>.+?)\s+(?:as\s+)?(?:done|completed|complete|ticked(?:\s+off)?|checked(?:\s+off)?|finished)(?:\s+(?:on|from|in)\s+(?P<list>.+))?$", re.I)
_SINGLE_SUFFIX = re.compile(r"\s+(?:as\s+(?:one|a\s+single)\s+(?:item|thing)|all\s+together|together)\s*$", re.I)
_UNDO_RE = re.compile(r"^undo(?:\s+(?:that|it))?$", re.I)
_NAMES_RE = re.compile(r"^(?:(?:what|which)\s+(?:are\s+)?(?:all\s+)?(?:the\s+|my\s+|our\s+)?lists(?:\s+(?:do\s+(?:we|i)\s+have|are\s+there))?|(?:list|show|name)\s+(?:all\s+)?(?:the\s+|my\s+|our\s+)?lists)$", re.I)
_READ_RE = re.compile(r"^(?:read(?:\s+me|\s+out)?|what(?:'s|\s+is)\s+on|list\s+(?:the\s+)?(?:items|things)\s+on)\s+(?P<list>.+)$", re.I)
_CHECK_RE = re.compile(r"^(?:is|are)\s+(?:there\s+(?:(?:any|some|an?)\s+)?|any\s+)?(?P<items>.+?)\s+on\s+(?P<list>.+)$", re.I)
_ANYTHING_RE = re.compile(r"^(?:anything|something|items|things)(?:\s+else)?$", re.I)
_PRONOUN_RE = re.compile(r"^(?:(?:all|both)(?:\s+of)?\s+)?(?:it|that|this|them|those|these)(?:\s+(?:one|ones|too|also|as\s+well))?$", re.I)
_CLEAR_ALL_RE = re.compile(r"^(?:(?:remove|delete|clear)\s+(?:all|everything)(?:\s+(?:items|entries|things))?\s+(?:from|off(?:\s+of)?|on)\s+(?P<l1>.+)|(?:clear(?:\s+out)?|empty)\s+(?P<l2>.+))$", re.I)
_MAKE_LIST_RE = re.compile(r"^(?:make|create|start)\s+(?:a\s+)?(?:new\s+)?list(?:\s+(?:called|named|for)\s+(?P<name>.+))?$", re.I)
_DELETE_LIST_RE = re.compile(r"^(?:delete|remove)\s+(?P<list>.+)$", re.I)
_REMOVE_ITEM_RE = re.compile(r"^(?:take|remove)\s+(?P<items>.+?)(?:\s+out)?\s+(?:off(?:\s+of)?|from)\s+(?P<list>.+)$", re.I)
_ADD_RE = re.compile(r"^(?:add|put)\s+(?P<body>.+)$", re.I)
_ALL_PREFIX_RE = re.compile(r"^(?:all|every)\s+\S", re.I)
_CORR_ONE_RE = re.compile(r"^(?:no[, ]+)?(?:that's|that\s+is|it's|it\s+is|make\s+that|make\s+it|keep\s+(?:it|them)\s+as)\s+(?:one|a\s+single)\s+(?:thing|item)(?:\s+together)?$|^(?:no[, ]+)?keep\s+(?:it|them)\s+together$", re.I)
_CORR_TWO_RE = re.compile(r"^(?:no[, ]+)?(?:that's|that\s+is|those\s+are|they're|they\s+are|make\s+(?:that|them|it)|split\s+(?:that|it|them)\s+into)\s+(?:two|separate)\s+(?:things|items)$|^(?:no[, ]+)?split\s+(?:that|it|them)$", re.I)
_CONTINUE_EXTRA = frozenset({
    "go on", "more", "next", "continue", "keep going", "read more", "read the rest", "keep reading",
    "yes please", "yes go on", "yeah go on", "yep go on", "sure go on",
    "go ahead", "yes go ahead", "yeah go ahead", "yep go ahead", "sure go ahead",
    "yes continue", "yeah continue", "yes keep going", "yeah keep going", "yes read more", "yes read the rest",
})
# Only a plain yes confirms. A sentence that names what to clear or remove is a new command, not an answer:
# "clear the ticked ones" said to "Clear all 3 items?" must never clear all three.
_CONFIRM_YES_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|sure)(?:\s+(?:please(?:\s+do\s+(?:it|that))?|do\s+it|do\s+that|go\s+ahead|clear\s+it|clear\s+the\s+list))?"
    r"|go\s+ahead|do\s+it)(?:\s+please)?$",
    re.I,
)
_NO_WORDS = frozenset({
    "no", "nope", "nah", "cancel", "never mind", "nevermind", "no thanks", "no thank you",
    "don't", "do not", "no don't", "no do not", "wait", "no wait", "hold on", "not yet",
    "don't clear", "don't delete", "don't remove", "don't do it",
    "that's enough", "thats enough", "that's all", "thats all", "stop", "leave them", "leave it",
})
_NO_CLAUSE = r"(?:no|nope|nah|don't|do\s+not|wait|hold\s+on|not\s+yet|never\s*mind|cancel|stop|leave\s+(?:it|them)|keep\s+(?:it|them))"
_PURE_NO_RE = re.compile(
    rf"^(?:(?:yes|yeah|yep|yup|actually|sorry|uh|um)\s+)*{_NO_CLAUSE}(?:\s+{_NO_CLAUSE})*(?:\s+(?:clear|remove|delete|do)(?:\s+(?:it|them|that|the\s+list))?)?(?:\s+(?:please|thanks|thank\s+you))?$",
    re.I,
)
_ORD_RE = re.compile(r"^(?:the\s+)?(first|second|third|last)(?:\s+(?:one|list))?$", re.I)
_ORD_IDX = {"first": 0, "second": 1, "third": 2, "last": -1}
_NOT_CHOICE_RE = re.compile(r"^(?:no[, ]+)?not\s+(?:the\s+)?(.+)$", re.I)
_GENERIC_REFS = frozenset({"list", "the list", "my list", "our list", "a list", "this list", "that list"})


@dataclass(frozen=True)
class ParsedListTurn:
    """Structured list request produced either by the plain parser or by the chat model tool."""

    action: ListAction
    items: tuple[str, ...] = ()
    list_name: str | None = None
    raw: str = ""
    from_model: bool = False
    scope: Literal["ticked", "all"] = "ticked"
    ambiguous: tuple[str, ...] = ()
    raw_phrase: str = ""


def _keep_char(ch: str) -> bool:
    return ch in ("'", "-") or ch.isspace() or unicodedata.category(ch)[0] in ("L", "M", "N")


def norm_list_text(text: str) -> str:
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = unicodedata.normalize("NFC", t).casefold()
    return " ".join("".join(ch if _keep_char(ch) else " " for ch in t).split())


def norm_list_key(name: str) -> str:
    t = re.sub(r"^(?:the|my|our|a|an)\s+", "", norm_list_text(name).replace("-", " "))
    return " ".join(re.sub(r"\bto\s+do\b", "todo", re.sub(r"\s+list$", "", t)).split())


def is_generic_list_ref(raw: str) -> bool:
    return norm_list_text(raw) in _GENERIC_REFS


def is_pronoun_item(item: str) -> bool:
    """"it" or "them" points at something said before: it is not the name of a thing to put on a list."""
    return _PRONOUN_RE.fullmatch(item.strip()) is not None


def _clean(text: str) -> str:
    s = " ".join(text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').split())
    return _TAIL_POLITE.sub("", _LEAD_POLITE.sub("", s).strip()).strip().rstrip(".!?").strip()


def split_items_with_ambiguity(raw: str, *, keep_together: Sequence[str] = ()) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    """Split explicit delimiters (quotes, ``as one item``, commas, ``keep_together``) and flag unconfirmed ``and`` segments."""
    text = " ".join(raw.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').split()).rstrip(".!?").strip()
    if not text:
        return (), (), ""
    if (len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'")) or _SINGLE_SUFFIX.search(text):
        inner = text[1:-1].strip() if text[0] in ('"', "'") and text[0] == text[-1] else _SINGLE_SUFFIX.sub("", text).strip(" ,\"'")
        return ((inner,) if inner else ()), (), text
    holders: dict[str, str] = {}
    prot = text
    for idx, phrase in enumerate(sorted({norm_list_text(p): p.strip() for p in keep_together if p and p.strip()}.values(), key=len, reverse=True)):
        pat = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.I)

        def _repl(match: re.Match[str], _i: int = idx) -> str:
            tok = f"__keep{_i}_{len(holders)}__"
            holders[tok] = match.group(0)
            return tok

        prot = pat.sub(_repl, prot)
    raw_segs = [s.strip() for s in re.split(r"\s*[,;]\s*", prot)] if ("," in prot or ";" in prot) else [prot]
    items, amb, seen = [], [], set()
    for seg in raw_segs:
        seg = re.sub(r"^and\s+", "", seg, flags=re.I).strip()
        restored = seg
        for tok, orig in holders.items():
            restored = restored.replace(tok, orig)
        restored = " ".join(restored.strip(" ,\"'").split())
        if restored and (rk := norm_list_text(restored)) not in seen:
            seen.add(rk)
            items.append(restored)
            if re.search(r"\band\b", seg, re.I):
                amb.append(restored)
    return tuple(items), tuple(amb), text


def _list_target(raw_target: str, known: set[str], priv: set[str]) -> tuple[bool, str | None]:
    cleaned = " ".join(raw_target.strip(" .!?,\"'").split())
    if not cleaned:
        return False, None
    if is_generic_list_ref(cleaned):
        return True, None
    stripped = re.sub(r"^(?:the|my|our|a|an)\s+", "", cleaned, flags=re.I).strip()
    key = norm_list_key(stripped)
    if not key or norm_list_text(cleaned) in _NON_LIST_TARGETS or key in _NON_LIST_TARGETS:
        return False, None
    is_known = key in known or key in priv
    words = set(key.split())
    if (not is_known and (words & (_NON_LIST_LIST_WORDS | _BAD_TARGET_WORDS))) or not (re.search(r"\blist$", stripped, re.I) or is_known):
        return False, None
    return True, stripped


def _bad_items(raw_items: str) -> bool:
    return bool(set(re.findall(r"[a-z]+", raw_items.lower())) & _NON_LIST_ITEMS)


def _item_turn(action: ListAction, raw_items: str, raw_list: str | None, raw: str, known: set[str], priv: set[str], kt: Sequence[str], *, reject_all: bool = False) -> ParsedListTurn | HandOn:
    ln: str | None = None
    if raw_list is not None:
        ok, ln = _list_target(raw_list, known, priv)
        if not ok:
            return HandOn("not_a_list_request")
    if is_pronoun_item(raw_items):
        return HandOn("pronoun_item")  # only the chat model, which has the conversation, can tell what is meant
    if _bad_items(raw_items) or (reject_all and (_ALL_PREFIX_RE.match(raw_items.strip()) or _TICKED_PHRASE_RE.fullmatch(raw_items.strip()))):
        return HandOn("not_a_list_request")
    items, amb, rp = split_items_with_ambiguity(raw_items, keep_together=kt)
    return ParsedListTurn(action, items, ln, raw, False, "ticked", amb, rp) if items else HandOn("missing_item")


def _tick_turn(body: str, raw: str, known: set[str], priv: set[str], kt: Sequence[str]) -> ParsedListTurn | HandOn:
    for match in reversed(list(re.finditer(r"\s+(?:on|from|in|off(?:\s+of)?)\s+", body, re.I))):
        left, right = body[: match.start()].strip(), body[match.end() :].strip()
        if left and right:
            if _list_target(right, known, priv)[0]:
                return _item_turn("tick", left, right, raw, known, priv, kt, reject_all=True)
            if set(norm_list_text(right).split()) & (_NON_LIST_TARGETS | _NON_LIST_LIST_WORDS):
                return HandOn("not_a_list_request")
    return _item_turn("tick", body, None, raw, known, priv, kt, reject_all=True)


def parse_list_turn(
    text: str, *, known_list_names: Sequence[str] = (), private_list_names: Sequence[str] = (), keep_together: Sequence[str] = (),
) -> ParsedListTurn | HandOn:
    """Parse strict whole-sentence list turns; leftover words or unconfirmed shapes hand on."""
    raw = text.strip()
    if not raw or _SECOND_SENTENCE_RE.search(raw):
        return HandOn("empty" if not raw else "compound_non_list")
    if not (cleaned := _clean(raw)):
        return HandOn("empty")
    if TAKEN_BACK_RE.search(cleaned):  # "tick off milk, don't" ticked two things, one of them "don't"
        return HandOn("negated")
    for pat, reason in _BLOCK_RES:
        if pat.search(cleaned):
            return HandOn(reason)
    if _UNDO_RE.fullmatch(cleaned):
        return ParsedListTurn("undo", raw=raw)
    if _NAMES_RE.fullmatch(cleaned):
        return ParsedListTurn("names", raw=raw)
    known = {norm_list_key(n) for n in known_list_names if norm_list_key(n)}
    priv = {norm_list_key(n) for n in private_list_names if norm_list_key(n)}
    if m := _MAKE_LIST_RE.fullmatch(cleaned):
        name = (m.group("name") or "").strip(" .!?") or None
        if name and (set(norm_list_text(name).split()) & (_NON_LIST_TARGETS | _NON_LIST_LIST_WORDS)):
            return HandOn("not_a_list_request")
        return ParsedListTurn("make_list", list_name=name, raw=raw)
    if m := _READ_RE.fullmatch(cleaned):
        ok, ln = _list_target(m.group("list"), known, priv)
        return ParsedListTurn("read", list_name=ln, raw=raw) if ok else HandOn("not_a_list_request")
    if m := _CHECK_RE.fullmatch(cleaned):
        if _ANYTHING_RE.fullmatch(m.group("items")):
            ok, ln = _list_target(m.group("list"), known, priv)
            return ParsedListTurn("read", list_name=ln, raw=raw) if ok else HandOn("not_a_list_request")
        return _item_turn("check", m.group("items"), m.group("list"), raw, known, priv, keep_together)
    if m := _CLEAR_TICKED_RE.fullmatch(cleaned):
        rl = m.group("list")
        if rl is None:
            return ParsedListTurn("clear", list_name=None, raw=raw, scope="ticked")
        ok, ln = _list_target(rl, known, priv)
        return ParsedListTurn("clear", list_name=ln, raw=raw, scope="ticked") if ok else HandOn("not_a_list_request")
    if m := _TICK_PREFIX_RE.fullmatch(cleaned):
        return _tick_turn(m.group("body").strip(), raw, known, priv, keep_together)
    if m := (_TICK_SUFFIX_RE.fullmatch(cleaned) or _MARK_DONE_RE.fullmatch(cleaned)):
        return _item_turn("tick", m.group("items"), m.group("list"), raw, known, priv, keep_together, reject_all=True)
    if m := _CLEAR_ALL_RE.fullmatch(cleaned):
        l2 = m.group("l2")
        if l2 and (set(norm_list_text(l2).split()) & _CLEAR_BAD_WORDS):
            return HandOn("not_a_list_request")
        ok, ln = _list_target(m.group("l1") or l2, known, priv)
        return ParsedListTurn("clear", list_name=ln, raw=raw, scope="all") if ok else HandOn("not_a_list_request")
    if m := _REMOVE_ITEM_RE.fullmatch(cleaned):
        return _item_turn("remove", m.group("items"), m.group("list"), raw, known, priv, keep_together, reject_all=True)
    if m := _DELETE_LIST_RE.fullmatch(cleaned):
        ok, ln = _list_target(m.group("list"), known, priv)
        return ParsedListTurn("delete_list", list_name=ln, raw=raw) if ok else HandOn("not_a_list_request")
    if m := _ADD_RE.fullmatch(cleaned):
        body = m.group("body").strip()
        for match in reversed(list(re.finditer(r"\s+(?:to(?!\s+do\b)|on|onto)\s+", body, re.I))):
            left, right = body[: match.start()].strip(), body[match.end() :].strip()
            if left and right and _list_target(right, known, priv)[0]:
                return _item_turn("add", left, right, raw, known, priv, keep_together)
    return HandOn("not_a_list_request")


def parse_split_correction(text: str) -> Literal["one", "two"] | None:
    cleaned = _clean(text)
    return "one" if cleaned and _CORR_ONE_RE.fullmatch(cleaned) else ("two" if cleaned and _CORR_TWO_RE.fullmatch(cleaned) else None)


def parse_yes_no_answer(text: str, *, mode: Literal["continue", "confirm"]) -> Literal["yes", "no"] | None:
    cleaned = norm_list_text(text)
    if not cleaned:
        return None
    if cleaned in _NO_WORDS or _PURE_NO_RE.fullmatch(cleaned):
        return "no"
    if mode == "confirm":
        return "yes" if _CONFIRM_YES_RE.fullmatch(cleaned) else None
    if (b := parse_bool_text(cleaned)) is not None:
        return "yes" if b else "no"
    return "yes" if cleaned in _CONTINUE_EXTRA else None


def parse_list_choice_answer(text: str, candidates: Sequence[tuple[str, str]]) -> str | Literal["cancel"] | None:
    cleaned = norm_list_text(text)
    if not cleaned:
        return None
    if cleaned in _NO_WORDS:
        return "cancel"
    if m := _ORD_RE.fullmatch(cleaned):
        idx = _ORD_IDX[m.group(1).lower()]
        return candidates[idx][0] if -len(candidates) <= idx < len(candidates) else None
    if m := _NOT_CHOICE_RE.fullmatch(cleaned):
        excl = norm_list_key(m.group(1))
        rem = [eid for eid, name in candidates if norm_list_key(name) != excl]
        return rem[0] if len(rem) == 1 and len(candidates) == 2 else None
    if not (ans_key := norm_list_key(cleaned)):
        return None
    exact = [eid for eid, name in candidates if norm_list_key(name) == ans_key]
    return exact[0] if len(exact) == 1 else (hits[0] if len(hits := [eid for eid, name in candidates if ans_key in norm_list_key(name).split()]) == 1 else None)


def is_full_list_request(text: str, *, known_list_names: Sequence[str] = ()) -> bool:
    return isinstance(parse_list_turn(text, known_list_names=known_list_names), ParsedListTurn)
