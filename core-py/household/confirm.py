"""How the answer to a question of the core's own ("Shall I do it?") is read, before the model sees the turn.

It knows no word for what is asked about: "forget it" and "delete it" are a no here, whatever the change is. (To "Shall I forget it?" they are
a yes, so ``household.forget`` reads its answers itself.)"""

from __future__ import annotations

import re
from typing import Literal

ANSWER_S = 60.0  # for the yes

_LEAD = r"\W*(?:(?:oh|ok|okay|actually|please|well|hey|just|sorry|um|uh|hm+)\b\W*)*"
_IT = r"(?:it|that|this|them|those|these|(?:the|that|this) (?:whole )?(?:thing|one)|about (?:it|that|this))"
_YES = re.compile(_LEAD + r"(?:(?:yes|yeah|yep|yup|sure|do it|do that|do so|please do|go ahead|i'm sure|i’m sure|i am sure)\b\W*(?:(?:ok|okay|please|thanks|thank you)\b\W*)*)+", re.I)
_REFUSAL = (r"(?:no|nope|nah|no way|not now|not yet|not that|absolutely not|definitely not|of course not|better not|rather not|i'd rather not|i’d rather not"
            r"|don't|don’t|do not|(?:don't|don’t|do not) (?:do|add|bother|change|send|want) ?(?:it|that|this|to)?|never ?mind|nevermind|i changed my mind"
            r"|wait|hold on|hang on|cancel|stop|quit|abort|undo|forget|delete|remove|erase|drop|skip|scrap|scratch|leave|ignore|dismiss|discard|keep)")
_NO = re.compile(_LEAD + rf"{_REFUSAL}\b(?:\W+(?:{_REFUSAL}|{_IT}|do (?:it|that)|alone|as it is|then|please|thanks|thank you|sorry|ok|okay)\b)*\W*", re.I)
_STARTS_YES = re.compile(_LEAD + r"(?:yes|yeah|yep|yup|sure)\b", re.I)

Answer = Literal["yes", "no", "yes and more"]


def read_answer(said: str) -> Answer | None:
    """Only "yes" is an agreement. "yes and more": it starts with a yes, and the rest may change what it means. None: it is no answer."""
    if not said.rstrip().endswith("?"):
        if _YES.fullmatch(said):
            return "yes"
        if _NO.fullmatch(said):
            return "no"
    return "yes and more" if _STARTS_YES.match(said) else None
