"""How the answer to a question of the core's own ("Shall I do it?") is read, before the model sees the turn.

It knows no word for what is asked about: "forget it" and "delete it" are a no here, whatever the change is. (To "Shall I forget it?" they are
a yes, so ``household.forget`` reads its answers itself.)"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

from onmysayso_protocol.messages import SpeakerVoice

ANSWER_S = 60.0  # for the yes
ASSUMED_REFUSAL = "I need to be sure it's you before I do that. Please say: yes, please do that."
ASSUMED_GAVE_UP = "I still couldn't tell whose voice that was, so I haven't done it."


def unknown_voice_name(voice: SpeakerVoice | None, person: str | None, household: Collection[str]) -> str | None:
    """When others have saved voices on this device and ``person`` does not, return ``person`` formatted for speech.

    A satellite tells the names its voices are saved under. When one of them is nobody in ``household`` (saved as "mum"), it may be
    this very person, so nothing is claimed."""
    if voice is None or not voice.saved or not person:
        return None
    name = person.strip()
    saved = {s.lower() for s in voice.saved}
    if not name or name.lower() in saved or not saved <= {p.lower() for p in household}:
        return None
    return name.title() if name.islower() else name


def assumed_refusal(*, request: str = "", no_voice_for: str | None = None) -> str:
    """Spoken refusal when an assumed voice hits a high-harm action or an open confirmation."""
    if no_voice_for:
        return f"I don't know your voice yet. Please ask somebody I know to say: meet {no_voice_for}."
    clean = request.strip().rstrip(".!?").strip()
    if clean:
        if len(clean) >= 2 and clean[0].isupper() and clean[1].islower():
            clean = clean[0].lower() + clean[1:]
        return f"I'm not sure who is speaking. Please say: {clean}."
    return ASSUMED_REFUSAL

_LEAD = r"\W*(?:(?:oh|ok|okay|actually|please|well|hey|just|sorry|um|uh|hm+)\b\W*)*"
_IT = r"(?:it|that|this|them|those|these|(?:the|that|this) (?:whole )?(?:thing|one)|about (?:it|that|this))"
_YES = re.compile(_LEAD + r"(?:(?:yes|yeah|yep|yup|sure|do it|do that|do so|please do|go ahead|i'm sure|i’m sure|i am sure)\b\W*(?:(?:ok|okay|please|thanks|thank you)\b\W*)*)+", re.I)
_REFUSAL = (r"(?:no|nope|nah|no way|not now|not yet|not that|absolutely not|definitely not|of course not|better not|rather not|i'd rather not|i’d rather not"
            r"|don't|don’t|do not|(?:don't|don’t|do not) (?:do|add|bother|change|send|want) ?(?:it|that|this|to)?|never ?mind|nevermind|i changed my mind"
            r"|wait|hold on|hang on|cancel|stop|quit|abort|undo|forget|delete|remove|erase|drop|skip|scrap|scratch|leave|ignore|dismiss|discard|keep)")
_NO = re.compile(_LEAD + rf"{_REFUSAL}\b(?:\W+(?:{_REFUSAL}|{_IT}|do (?:it|that)|alone|as it is|then|please|thanks|thank you|sorry|ok|okay)\b)*\W*", re.I)
_STARTS_YES = re.compile(_LEAD + r"(?:yes|yeah|yep|yup|sure)\b", re.I)
_YES_ACTION_LEAD = re.compile(_LEAD + r"(?:yes|yeah|yep|yup|sure)\b\W*(?:(?:ok|okay|please|go ahead|and)\b\W*)*", re.I)
_DIR_WORDS = frozenset(("from", "to", "into", "onto", "toward", "towards", "in", "out", "on", "off", "up", "down",
                         "before", "after", "between", "over", "under"))
_ARTICLES = frozenset(("the", "a", "an", "my", "our", "your", "it", "that", "this", "them", "those", "these",
                       "go", "ahead", "and", "do", "please"))
_ACTION_FILLER = _ARTICLES | _DIR_WORDS | frozenset(("for", "at", "of", "with"))
_TAIL_POLITE = frozenset(("please", "thanks", "thank", "you", "ok", "okay"))
_NOT_ACTION_YES = frozenset(("no", "not", "don't", "dont", "never", "but", "wait", "except", "unless", "cancel", "stop",
                             "instead", "maybe", "if", "later", "only", "or"))
_WORDS = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

_OFFER_LEAD = r"\W*(?:(?:oh|well|please|um|uh|hm+)\b\W*)*"
_YES_HEAD = r"(?:yes|yeah|yep|yup|sure|ok|okay|go ahead|play it|do it|do that|please do|that['’]s fine)"
_YES_TAIL = r"(?:please|thanks|thank you|ok|okay|go ahead|play it|do it|do that|please do|that['’]s fine|do|there)"
_OFFER_YES = re.compile(_OFFER_LEAD + _YES_HEAD + rf"\b(?:\W+{_YES_TAIL}\b)*\W*", re.I)
_OFFER_NO = re.compile(_OFFER_LEAD + r"(?:no|nope|nah|cancel(?: that| it)?|never ?mind|nevermind|not now|no way|don't(?: bother)?|don’t(?: bother)?)\b(?:\W*(?:thanks|thank you|please|ok|okay)\b)*\W*", re.I)

Answer = Literal["yes", "no", "yes and more"]


@dataclass(frozen=True)
class ConfirmKey:
    """Account, device and memory zone that may answer a stored confirmation."""
    device_id: str
    zone: str | None
    slot: str | None


@dataclass(frozen=True)
class ConfirmOffer:
    """Stored yes/no question of the core's own: why, exact call, and the asking turn's decision."""
    reason: str
    tool: str
    call: Any
    question: str
    key: ConfirmKey
    until: float
    asked_with: Any
    asked_between_two: bool = False  # it was asked by one of two who sound alike: a later turn on that account need not be theirs


def _direction_pairs(tokens: list[str]) -> list[tuple[str, str]]:
    """Pair each direction word with the next non-article token (or '' when trailing)."""
    compact = [w for w in tokens if w not in _ARTICLES]
    return [(w, compact[i + 1] if i + 1 < len(compact) else "") for i, w in enumerate(compact) if w in _DIR_WORDS]


def _repeats_action(said: str, action: str) -> bool:
    """True when ``said`` starts with yes and every remaining word only repeats ``action`` (plus filler/politeness),
    with matching direction-word targets."""
    m_lead = _YES_ACTION_LEAD.match(said)
    if m_lead is None:
        return False
    rest = _WORDS.findall(said[m_lead.end():].lower().replace("’", "'"))
    while rest and rest[-1] in _TAIL_POLITE:
        rest.pop()
    if not rest:
        return False
    act_tokens = _WORDS.findall(action.lower().replace("’", "'"))
    act_words = set(act_tokens) - _NOT_ACTION_YES
    act_content = act_words - _ACTION_FILLER
    if not act_content:
        return False
    if not (all(w in act_words or w in _ACTION_FILLER for w in rest) and any(w in act_content for w in rest)):
        return False
    act_pairs = _direction_pairs(act_tokens)
    act_dirs = {d for d, _ in act_pairs}
    act_pair_set = set(act_pairs)
    for d, target in _direction_pairs(rest):
        if target:
            if (d, target) not in act_pair_set:
                return False
        elif d not in act_dirs:
            return False
    return True


def read_answer(said: str, *, action: str = "") -> Answer | None:
    """Only "yes" is an agreement. "yes and more": it starts with a yes, and the rest may change what it means. None: it is no answer."""
    if not said.rstrip().endswith("?"):
        if _YES.fullmatch(said):
            return "yes"
        if _NO.fullmatch(said):
            return "no"
        if action and _repeats_action(said, action):
            return "yes"
    return "yes and more" if _STARTS_YES.match(said) else None


def read_offer_answer(said: str) -> Literal["yes", "no"] | None:
    """Whole-sentence yes or no only; everything else (stop, skip, 'yes, but ...') clears the offer."""
    if said.rstrip().endswith("?"):
        return None
    return "yes" if _OFFER_YES.fullmatch(said) else "no" if _OFFER_NO.fullmatch(said) else None
