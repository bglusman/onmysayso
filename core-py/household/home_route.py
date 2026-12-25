"""Plain "turn X on/off" commands go to the home tool without the model deciding.

"Turn off the office lights." was answered "Turning off the office lights." with no tool call, and the lights stayed on. A
command that names one light, room or known device and nothing else is matched here and run through the same gated dispatch as
a model call (``call`` is ``dispatch_tool`` bound to this turn), so permissions and the lock rules still apply. Anything
compound, timed, conditional or that needs the conversation ("the other one") is left to the model, except "it" right after a
turn about one device.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from onmysayso_tools.home import LOCK_WORDS, say_name
from onmysayso_tools.outcome import Changed

_LEAD = r"^(?:(?:please|librarian|hey|hi|ok|okay|alright|can you|could you|would you|will you|go ahead and|just|now)[ ,]+)*"
_TAIL = r"(?: (?:please|now|for me|thanks|thank you|again|right now|librarian))*$"
_VERB = r"(?:turn|switch|power|shut|flip|put)"
_FORMS = (
    re.compile(_LEAD + rf"{_VERB} (?P<state>on|off) (?P<target>.+?)" + _TAIL),
    re.compile(_LEAD + rf"{_VERB} (?P<target>.+?) (?P<state>on|off)" + _TAIL),
    re.compile(_LEAD + r"(?P<target>(?:\w+ ){0,5}(?:lights?|lamps?)) (?P<state>on|off)" + _TAIL),  # known names only, see below
)
_LIGHT = re.compile(r"\b(?:lights?|lamps?|spots?|spotlights?|chandeliers?|sconces?)\b")
_DET = re.compile(r"^(?:(?:all|both|of|the|my|our) )+")
# A word that makes the target more than one plain device: a second action, a time, a condition, or a reference to
# something said earlier. Those need the model.
_NOT_PLAIN = frozenset(
    "and then wait after before when if until unless while in for at by every except but or not on off it them that this "
    "those these one ones other rest same everything something anything is are was were do does did i you we they he she "
    "don't dont didn't can't won't never leave left keep kept prefer prefers want wants like likes maybe later tomorrow tonight "
    "soon once today morning evening afternoon night noon midnight always "
    "what which who why how turn switch dim set play second seconds minute minutes hour hours to percent".split())
_SWITCHABLE = frozenset({"light", "switch", "fan", "media_player"})
MAX_TARGET_WORDS = 6


@dataclass(frozen=True)
class SwitchAsk:
    on: bool
    target: str  # as said, without "the" ("office lights")

    @property
    def request(self) -> str:
        return f"turn {'on' if self.on else 'off'} the {self.target}"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def switch_directive(text: str, devices: Iterable[tuple[str, str]] = (), *, it: str = "") -> SwitchAsk | None:
    """The one on/off command ``text`` is, else None. ``devices``: the (name, domain) pairs the home tool offers this turn;
    a target that is not called a light must be one of them, or a room in their names ("turn off the office"). ``it``: the
    name of the one device the last turn was about."""
    if re.search(r"[.!?;]\s+\S", text.strip()):
        return None  # a second sentence: not a plain command
    said = " ".join(_words(text))
    offered = [(name, domain) for name, domain in devices if domain in _SWITCHABLE]
    names = [set(_words(name)) for name, _ in offered]
    for form in _FORMS:
        if (m := form.match(said)) is None:
            continue
        target = _DET.sub("", m["target"])
        words = target.split()
        if target in ("it", "them"):
            return SwitchAsk(m["state"] == "on", " ".join(it.lower().split())) if it and any(it == name for name, _ in offered) else None
        if all(_LIGHT.fullmatch(w) for w in words):
            return None  # "the lights": which ones is for the model, which has the conversation
        if (not words or len(words) > MAX_TARGET_WORDS or set(words) & (_NOT_PLAIN | LOCK_WORDS)
                or any(w.isdigit() for w in words)):
            return None
        named = any(set(words) <= name for name in names)
        if form is _FORMS[2] and text.rstrip().endswith("?"):
            return None  # "office lights on?" asks
        if form is _FORMS[2]:
            # No verb, so it may be a remark ("the porch light off"): every word must come from one device's name.
            named = any({w for w in words if not _LIGHT.fullmatch(w)} <= name for name in names)
        elif _LIGHT.fullmatch(words[-1]):
            named = True  # "turn off the porch light" is a light, known to us or not; "the porch light next week" has more to it
        if named:
            return SwitchAsk(m["state"] == "on", target)
        return None
    return None


def run_switch(ask: SwitchAsk, call: Callable[[dict[str, object]], str]) -> str | None:
    """Run it through ``call`` (the gated home tool dispatch). Says it is done only when Home Assistant said so; None (it
    was refused, failed, or no such device) leaves the turn to the model, which has the conversation to ask from."""
    out = call({"request": ask.request})
    if out.startswith("failed: a restricted"):  # it says not to try again, so the model must not get the chance
        return "Something I'm not allowed to change was affected, so I stopped there."
    if not isinstance(out, Changed):
        return None
    return f"Okay, {say_name(ask.target)} {'on' if ask.on else 'off'}."
