"""Closed whole-sentence shape parser for the lights skill.

Code acts alone ONLY when the whole sentence (after stripping politeness) matches one of a short
list of shapes, word by word, with nothing left over. Everything else goes to the decision model
(or hands on when no decision model is available).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from onmysayso_tools.form import NAMED_COLOURS, HandOn, parse_number_text
from onmysayso_tools.home import LOCK_WORDS, PEOPLE_WORDS
from onmysayso_tools.light_state import EXTRA_LIGHT_NOUNS, MAX_ASK_CANDIDATES, _norm_name, _singular_set, _word_stems


@dataclass(frozen=True)
class LightActionSpec:
    name: str
    label: str
    needs_cap: str | None = None
    needs_percent: bool = False
    needs_colour: bool = False
    relative: bool = False
    default_step: int = 0
    step_bit: int = 0
    step_lot: int = 0
    description: str = ""


LIGHT_ACTIONS: Mapping[str, LightActionSpec] = {
    "on": LightActionSpec("on", "turn on", description="Switch one or more lights on."),
    "off": LightActionSpec("off", "turn off", description="Switch one or more lights off."),
    "brightness": LightActionSpec("brightness", "set brightness", "brightness", needs_percent=True, description="Set brightness to an exact percentage (0-100)."),
    "brighter": LightActionSpec("brighter", "brighten", "brightness", relative=True, default_step=20, step_bit=10, step_lot=40, description="Make lights brighter by a step."),
    "dimmer": LightActionSpec("dimmer", "dim", "brightness", relative=True, default_step=20, step_bit=10, step_lot=40, description="Make lights dimmer by a step."),
    "warmer": LightActionSpec("warmer", "make warmer", "warm or cool white", relative=True, default_step=500, step_bit=250, step_lot=1000, description="Shift white colour temperature warmer."),
    "cooler": LightActionSpec("cooler", "make cooler", "warm or cool white", relative=True, default_step=500, step_bit=250, step_lot=1000, description="Shift white colour temperature cooler."),
    "colour": LightActionSpec("colour", "set colour", "colour", needs_colour=True, description="Set lights to a named colour."),
    "undo": LightActionSpec("undo", "undo", description="Restore the previous light state read before the last change."),
}

_POLITE_Q_RE = re.compile(r"^(?:(?:hey|please|thanks|okay|ok|good\s?night)[ ,]+)*(?:can|could|would|will)\s+you\b", re.IGNORECASE)
_LEAD_POLITE_RE = re.compile(r"^(?:(?:hey|please|thanks|okay|ok|good\s?night|(?:can|could|would)\s+you)(?:[ ,]+|$))+", re.IGNORECASE)
_TAIL_POLITE_RE = re.compile(r"(?:[ ,]+(?:please|for\s+me|thanks|right\s+now|now))+$", re.IGNORECASE)
_SHUT_OFF_MASK_RE = re.compile(r"\bshut(?=\s+(?:off|down)\b|\s+(?:(?:the|my|our)\s+)?(?:[a-z']+\s+){1,4}(?:off|down)\b)", re.IGNORECASE)
_QUESTION_START_RE = re.compile(r"^(?:what|whats|what's|which|who|whose|whom|where|why|how|is|are|was|were|do|does|did|should|shall|have|has|had)\b", re.IGNORECASE)
_LEADING_NEGATION_RE = re.compile(r"^(?:don't|dont|do\s+not|never|leave|keep)\b", re.IGNORECASE)

_WHOLE_HOUSE_RE = re.compile(r"^(?:all(?:\s+of)?\s+(?:the|my|our)\s+lights(?:\s+in\s+(?:the|my|our)\s+(?:house|home))?|all\s+lights|every\s+light)$", re.IGNORECASE)
_HERE_RE = re.compile(r"^the\s+lights\s+(?:in\s+here|in\s+this\s+room)$", re.IGNORECASE)
_SINGLE_TARGET_RE = re.compile(r"^(?:(?:the|my|our)\s+)?(?P<core>[a-z0-9']+(?:\s+[a-z0-9']+){0,3})$")
_SEP_SPLIT_RE = re.compile(r"\s*,\s+and\s+|\s*,\s*|\s+and\s+")
_BAD_SEP_RE = re.compile(r"^(?:,|and\b)|(?:,|\band)$|,\s*,|\band\s+and\b|\band\s*,")
_EXTRA_PUNCT_RE = re.compile(r"[^a-z0-9'%, -]")
_PCT_VAL_PAT = r"(?:\d{1,3}|[a-z]+(?:[- ][a-z]+)?)\s*(?:%|percent)"
_PCT_RE = re.compile(r"^(?P<num>\d{1,3}|[a-z]+(?:[- ][a-z]+)?)\s*(?:%|percent)$")
_COLOUR_ALT = "|".join(re.escape(c) for c in sorted(NAMED_COLOURS, key=len, reverse=True))
_MOD_ALT, _REL_ALT = r"a\s+bit|a\s+little|a\s+lot", r"brighter|dimmer|warmer|cooler"
_PLURAL_NOUN_RE = re.compile(r"\b(?:lights|lamps|spots|spotlights|chandeliers|sconces|strips|bulbs)$")
_SPECIAL_TARGETS: Mapping[str, tuple[str, tuple[str, ...], bool, bool]] = {
    "the lights": ("unspecified", (), True, True),
    "the light": ("unspecified", (), True, False),
    "it": ("last", (), False, False),
    "them": ("last", (), False, True),
}
_FORBIDDEN_IN_TARGET: frozenset[str] = frozenset(
    "turn switch make set dim brighten change put shut kill cut warm cool raise lower "
    "on off up down brighter dimmer warmer cooler percent half full "
    "the my our a an in at to of for by with from and or but except not no if when while until after before "
    "all every everything both some any it them this that these those i we you he she they is are was were".split()
)

# Anchored whole-sentence command shapes.
_PCT_SHAPES = tuple((re.compile(p), w, v) for p, w, v in (
    (r"^(?:turn|switch)\s+on\s+(?P<t>.+?)\s+at\s+(?P<v>.+)$", False, True),
    (r"^(?:set|dim|brighten|turn)\s+(?P<t>.+?)\s+to\s+(?P<v>.+)$", True, True),
    (r"^(?P<t>.+?)\s+to\s+(?P<v>.+)$", False, False),
    (rf"^(?P<t>.+?)\s+(?P<v>{_PCT_VAL_PAT})$", False, False),
))
_COL_SHAPES = tuple((re.compile(p), v) for p, v in (
    (rf"^(?:make|set|turn)\s+(?P<t>.+?)\s+to\s+(?P<c>{_COLOUR_ALT})$", True),
    (rf"^(?:make|set|turn)\s+(?P<t>.+?)\s+(?P<c>{_COLOUR_ALT})$", True),
    (rf"^(?P<t>.+?)\s+(?P<c>{_COLOUR_ALT})$", False),
))
_REL_SHAPES = tuple((re.compile(p), v) for p, v in (
    (r"^(?P<v>dim|brighten)\s+(?P<t>.+?)\s+by\s+(?P<by>.+)$", True),
    (rf"^(?P<v>dim|brighten)\s+(?P<t>.+?)\s+(?P<mod>{_MOD_ALT})$", True),
    (r"^(?P<v>dim|brighten)\s+(?P<t>.+)$", True),
    (rf"^make\s+(?P<t>.+?)\s+(?P<by>{_PCT_VAL_PAT})\s+(?P<adj>brighter|dimmer)$", True),
    (rf"^make\s+(?P<t>.+?)\s+(?P<adj>{_REL_ALT})\s+(?P<mod>{_MOD_ALT})$", True),
    (rf"^make\s+(?P<t>.+?)\s+(?P<mod>{_MOD_ALT})\s+(?P<adj>{_REL_ALT})$", True),
    (rf"^make\s+(?P<t>.+?)\s+(?P<adj>{_REL_ALT})$", True),
    (rf"^(?P<t>.+?)\s+(?P<adj>{_REL_ALT})$", False),
    (rf"^turn\s+(?P<t>.+?)\s+(?P<ud>up|down)\s+(?:by\s+)?(?P<by>{_PCT_VAL_PAT})$", True),
    (r"^turn\s+(?P<t>.+?)\s+(?P<ud>up|down)$", True),
))
_DIR_SHAPES = tuple((re.compile(p), v) for p, v in (
    (r"^(?:turn|switch)\s+(?P<d>on|off)\s+(?P<t>.+)$", True),
    (r"^(?:turn|switch)\s+(?P<t>.+?)\s+(?P<d>on|off)$", True),
    (r"^(?:kill|shut\s+off)\s+(?P<t>.+)$", True),
    (r"^shut\s+(?P<t>.+?)\s+off$", True),
    (r"^lights\s+(?P<d>on|off)$", False),
    (r"^(?P<t>.+?)\s+(?P<d>on|off)$", False),
))

# Anchored follow-up and open-form answer shapes.
_FU_UNDO_RE = re.compile(r"^(?:undo(?:\s+that|\s+it)?|revert(?:\s+that|\s+it)?|(?:put|change)\s+(?:it|them)\s+back)$")
_FU_BACK_RE = re.compile(r"^back\s+(?P<d>on|off)$")
_FU_MORE_RE = re.compile(rf"^(?:(?P<mod>{_MOD_ALT})\s+)?more$")
_FU_ALSO_RE = re.compile(r"^(?:and\s+)?(?P<t>.+?)\s+too$")
_CANCEL_ANSWERS = frozenset({"cancel", "never mind", "nevermind", "neither", "neither of them", "none", "none of them", "forget it", "no"})
_ORDINAL_MAP: Mapping[str, int] = {
    **{w: 0 for w in ("1", "one", "first", "the first", "first one", "the first one")},
    **{w: 1 for w in ("2", "two", "second", "the second", "second one", "the second one")},
    **{w: 2 for w in ("3", "three", "third", "the third", "third one", "the third one")},
}
_PLACE_ANS_RE = re.compile(r"^(?:the|my|our)\s+(?:light|lamp)\s+(?:on|in)\s+(?:the|my|our|this)\s+(?P<place>[a-z0-9']+(?:\s+[a-z0-9']+)?)$")
_CAND_REF_RE = re.compile(r"^(?:(?:the|my|our)\s+)?(?P<body>[a-z0-9']+(?:\s+[a-z0-9']+){0,3}?)(?:\s+(?:one|light|lamp))?$")
_VALUE_PREFIX_RE = re.compile(r"^(?:(?:make|turn)\s+(?:it|them|the\s+light)|set\s+(?:it|them|the\s+light)\s+to|the\s+light|to)\s+")


@dataclass(frozen=True)
class ParsedLightClause:
    raw: str
    action: str
    scope: str
    target_texts: tuple[str, ...] = ()
    percent: int | None = None
    step: int | None = None
    step_kind: str = "default"
    colour: str | None = None
    has_light_noun: bool = False
    is_plural: bool = False
    has_command_verb: bool = False


@dataclass(frozen=True)
class FollowUpRequest:
    kind: str
    turn_on: bool | None = None
    step_kind: str = "default"
    percent: int | None = None
    target_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedLightTurn:
    clauses: tuple[ParsedLightClause, ...] = ()
    follow_up: FollowUpRequest | None = None


def strip_polite(text: str) -> tuple[str, bool]:
    """Strip fixed politeness words at lead/tail (hey, please, thanks, ok/okay, can/could/would you, good night, for me, [right] now)."""
    raw = text.strip().replace("\u2019", "'")
    was_polite_q = bool(_POLITE_Q_RE.match(raw))
    trim = ".!?" if was_polite_q else ".!"
    s = raw
    for _ in range(4):
        nxt = _TAIL_POLITE_RE.sub("", _LEAD_POLITE_RE.sub("", s.rstrip(trim).strip())).strip()
        if nxt == s:
            break
        s = nxt
    return " ".join(s.rstrip(trim).strip().split()), was_polite_q


def screen_restricted(raw: str) -> HandOn | None:
    s = raw.strip().replace("\u2019", "'")
    return HandOn("empty") if not s else (HandOn("restricted") if _word_stems(_SHUT_OFF_MASK_RE.sub("", s)) & (LOCK_WORDS | PEOPLE_WORDS) else None)


def screen_utterance(raw: str) -> tuple[str, HandOn | None]:
    if (res := screen_restricted(raw)) is not None:
        return "", res
    stripped = raw.strip().replace("\u2019", "'")
    cleaned, _ = strip_polite(stripped)
    if not cleaned:
        return "", HandOn("empty")
    if stripped.endswith("?") and not _POLITE_Q_RE.match(stripped):
        return cleaned, HandOn("question")
    if _LEADING_NEGATION_RE.search(cleaned):
        return cleaned, HandOn("negated")
    return (cleaned, HandOn("question")) if _QUESTION_START_RE.search(cleaned) else (cleaned, None)


def _parse_int_0_100(text: str) -> int | None:
    s = text.strip().lower()
    if s == "one hundred":
        return 100
    if not s or "." in s or s.startswith("-") or re.search(r"\b(?:a|an|couple)\b", s):
        return None
    n = parse_number_text(s)
    return int(n) if n is not None and n.is_integer() and 0 <= int(n) <= 100 else None


def _parse_percent_value(text: str, *, allow_words: bool = False) -> int | None:
    s = text.strip().lower()
    if allow_words and s in ("half", "full"):
        return 50 if s == "half" else 100
    return _parse_int_0_100(m.group("num")) if (m := _PCT_RE.fullmatch(s)) is not None else None


def _parse_concrete_item(part: str, known_names_norm: frozenset[str]) -> str | None:
    if (m := _SINGLE_TARGET_RE.fullmatch(part.strip())) is None:
        return None
    core = m.group("core")
    if core in known_names_norm or re.sub(r"\s+(?:light|lamp|lights)$", "", core) in known_names_norm:
        return core
    return None if (set(core.split()) & _FORBIDDEN_IN_TARGET) else core


def _parse_target_list(raw_t: str, known_names_norm: frozenset[str]) -> tuple[str, tuple[str, ...], bool, bool] | None:
    t = raw_t.strip()
    if not t:
        return None
    if _WHOLE_HOUSE_RE.fullmatch(t):
        return "all", (), True, True
    if _HERE_RE.fullmatch(t):
        return "here", (), True, True
    if special := _SPECIAL_TARGETS.get(t):
        return special
    if _BAD_SEP_RE.search(t):
        return None
    parts = [p.strip() for p in _SEP_SPLIT_RE.split(t)]
    if not (1 <= len(parts) <= 3) or any(not p for p in parts):
        return None
    valid = tuple(c for p in parts if (c := _parse_concrete_item(p, known_names_norm)) is not None)
    if len(valid) != len(parts):
        return None
    return "named", valid, any(bool(_singular_set(c) & EXTRA_LIGHT_NOUNS) for c in valid), any(bool(_PLURAL_NOUN_RE.search(c)) for c in valid)


def _match_command_shape(cleaned: str, known_names_norm: frozenset[str]) -> ParsedLightClause | None:
    low = cleaned.lower().strip()
    if not low or _EXTRA_PUNCT_RE.search(low):
        return None

    def _make(raw_t: str, act: str, **kw: object) -> ParsedLightClause | None:
        pt = _parse_target_list(raw_t, known_names_norm)
        return None if pt is None else ParsedLightClause(raw=cleaned, action=act, scope=pt[0], target_texts=pt[1], has_light_noun=pt[2], is_plural=pt[3], **kw)  # type: ignore[arg-type]

    for pat, allow_words, has_v in _PCT_SHAPES:
        if (m := pat.fullmatch(low)) and (pct := _parse_percent_value(m.group("v"), allow_words=allow_words)) is not None and (c := _make(m.group("t"), "brightness", percent=pct, has_command_verb=has_v)):
            return c
    for pat, has_v in _COL_SHAPES:
        if (m := pat.fullmatch(low)) and (col := NAMED_COLOURS.get(m.group("c"))) is not None and (c := _make(m.group("t"), "colour", colour=col, has_command_verb=has_v)):
            return c
    for pat, has_v in _REL_SHAPES:
        if m := pat.fullmatch(low):
            gd = m.groupdict()
            act = gd.get("adj") or ("dimmer" if gd.get("v") == "dim" or gd.get("ud") == "down" else "brighter")
            mod, spec = gd.get("mod"), LIGHT_ACTIONS[act]
            if gd.get("by") is not None:  # "by 15%" is a step of its own, never the usual one
                by = _parse_percent_value(gd["by"])
                return _make(m.group("t"), act, step=by, step_kind="by", has_command_verb=has_v) if by else None
            stp, sk = (spec.step_bit, "bit") if mod in ("a bit", "a little") else ((spec.step_lot, "lot") if mod == "a lot" else (spec.default_step, "default"))
            if c := _make(m.group("t"), act, step=stp, step_kind=sk, has_command_verb=has_v):
                return c
    for pat, has_v in _DIR_SHAPES:
        if (m := pat.fullmatch(low)) and (gd := m.groupdict()) and (c := _make(gd.get("t") or "the lights", gd.get("d") or "off", has_command_verb=has_v)):
            return c
    return None


def parse_follow_up(text: str, *, known_names: Sequence[str] = ()) -> FollowUpRequest | None:
    low = strip_polite(text)[0].lower().strip()
    if not low or _EXTRA_PUNCT_RE.search(low):
        return None
    if _FU_UNDO_RE.fullmatch(low):
        return FollowUpRequest(kind="undo")
    if m := _FU_BACK_RE.fullmatch(low):
        return FollowUpRequest(kind="back", turn_on=(m.group("d") == "on"))
    if m := _FU_MORE_RE.fullmatch(low):
        mod = m.group("mod")
        return FollowUpRequest(kind="more", step_kind="bit" if mod in ("a bit", "a little") else ("lot" if mod == "a lot" else "default"))
    if (pct := _parse_percent_value(re.sub(r"^now\s+(?:to\s+)?", "", low))) is not None:
        return FollowUpRequest(kind="percent", percent=pct)
    if (m := _FU_ALSO_RE.fullmatch(low)) and (core := _parse_concrete_item(m.group("t"), frozenset(_norm_name(n) for n in known_names if _norm_name(n)))):
        return FollowUpRequest(kind="also", target_texts=(core,))
    return None


def parse_light_turn(text: str, *, has_history: bool = False, known_names: Sequence[str] = ()) -> ParsedLightTurn | HandOn:
    cleaned, refusal = screen_utterance(text)
    if refusal is not None:
        return refusal
    if (follow := parse_follow_up(cleaned, known_names=known_names)) is not None and (has_history or follow.kind == "undo"):
        return ParsedLightTurn(follow_up=follow)
    clause = _match_command_shape(cleaned, frozenset(_norm_name(n) for n in known_names if _norm_name(n)))
    return ParsedLightTurn(clauses=(clause,)) if clause is not None else HandOn("not_a_light_request")


def _match_candidate_shape(cleaned: str, candidates: tuple[str, ...], candidate_rooms: Mapping[str, str] | None = None) -> str | None:
    low = cleaned.lower().strip()
    if not low or _EXTRA_PUNCT_RE.search(low):
        return None
    bare = re.sub(r"^(?:the|my|our)\s+", "", low)
    if exact := next((c for c in candidates if _norm_name(c) == bare), None):
        return exact
    if m_place := _PLACE_ANS_RE.fullmatch(low):
        pt = _singular_set(m_place.group("place"))
        hits = [c for c in candidates if pt <= (_singular_set(c) | (_singular_set(candidate_rooms.get(c, "")) if candidate_rooms else frozenset()))]
        return hits[0] if len(hits) == 1 else None
    if m_ref := _CAND_REF_RE.fullmatch(low):
        body = m_ref.group("body")
        toks = _singular_set(body)
        sig = toks - EXTRA_LIGHT_NOUNS - {"room"}
        if not sig or (toks & _FORBIDDEN_IN_TARGET):
            return None
        hits = [c for c in candidates if toks <= (_singular_set(c) | EXTRA_LIGHT_NOUNS) and sig <= (_singular_set(c) - EXTRA_LIGHT_NOUNS)]
        if hits or not candidate_rooms:
            return hits[0] if len(hits) == 1 else None
        room_hits = [c for c in candidates if (r := candidate_rooms.get(c)) and (body in (r, f"{r} room") or r in (body, f"{body} room"))]
        return room_hits[0] if len(room_hits) == 1 else None
    return None


def parse_target_answer(text: str, candidates: tuple[str, ...], *, candidate_rooms: Mapping[str, str] | None = None) -> tuple[str, ...] | str | None:
    """Strictly parse a reply to an open target question using whole-sentence shapes only."""
    if not candidates or not (cleaned := strip_polite(text)[0].lower().strip()):
        return None
    if len(candidates) == 2 and (m := re.fullmatch(r"(?:no,?\s+)?not\s+(.+)", cleaned)):
        rejected = _match_candidate_shape(m.group(1), candidates, candidate_rooms)
        return (candidates[1] if rejected == candidates[0] else candidates[0],) if rejected is not None else None
    if (m_no := re.fullmatch(r"no,?\s+(.+)", cleaned)) and not m_no.group(1).startswith("not "):
        cleaned = m_no.group(1).strip()
    if cleaned in _CANCEL_ANSWERS:
        return "cancel"
    if cleaned in ("both", "both of them"):
        return candidates if len(candidates) == 2 else None
    if cleaned in ("all", "all of them"):
        return candidates
    if cleaned in ("the other one", "other one"):
        return (candidates[1],) if len(candidates) == 2 else None
    if len(candidates) <= MAX_ASK_CANDIDATES and (idx := _ORDINAL_MAP.get(cleaned)) is not None and idx < len(candidates):
        return (candidates[idx],)
    return (matched,) if (matched := _match_candidate_shape(cleaned, candidates, candidate_rooms)) is not None else None


def parse_value_answer(text: str, *, asked_field: str | None) -> tuple[str, int | None, str | None] | str | None:
    """Strictly parse a reply to an open action/percent/colour question using whole-sentence shapes only."""
    low = strip_polite(text)[0].lower().strip()
    if not low or _EXTRA_PUNCT_RE.search(low):
        return None
    if low in (_CANCEL_ANSWERS | {"nothing"}):
        return "cancel"
    val = _VALUE_PREFIX_RE.sub("", low)
    if asked_field == "action" and val in ("on", "off", "brighter", "dimmer", "warmer", "cooler"):
        return val, None, None
    if asked_field in ("action", "colour") and (col := NAMED_COLOURS.get(val)) is not None:
        return "colour", None, col
    if asked_field in ("action", "percent"):
        pct = _parse_int_0_100(val) if val.isdigit() else _parse_percent_value(val, allow_words=True)
        return ("brightness", pct, None) if pct is not None else None
    return None
