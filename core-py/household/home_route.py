"""Plain "turn X on/off" commands for non-light devices go to the home tool without the model deciding.

Lights belong to the lights skill (including "turn off the office" when the office has only lights). A command that names
one offered switch, fan or media player (and nothing else, with no light noun) is matched here and run through the same
gated dispatch as a model call (``call`` is ``dispatch_tool`` bound to this turn), so permissions and the lock rules
still apply. Anything compound, timed, conditional or that needs the conversation ("the other one") is left to the
model, except "it" right after a turn about one offered non-light device.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from onmysayso_tools.home import LOCK_WORDS, PEOPLE_WORDS, say_name
from onmysayso_tools.light_state import EXTRA_LIGHT_NOUNS, is_target_blocked
from onmysayso_tools.outcome import Changed

_POLITE_QUESTION_LEAD = re.compile(
    r"^(?:(?:please|librarian|hey|hi|ok|okay|alright)[ ,]+)*(?:can|could|would|will)\s+you\b",
    re.IGNORECASE,
)
_LEAD = r"^(?:(?:please|librarian|hey|hi|ok|okay|alright|can you|could you|would you|will you|go ahead and|just|now)[ ,]+)*"
_TAIL = r"(?: (?:please|now|for me|thanks|thank you|again|right now|librarian))*$"
_VERB = r"(?:turn|switch|power|shut|flip|put)"
_FORMS = (
    re.compile(_LEAD + rf"{_VERB} (?P<state>on|off) (?P<target>.+?)" + _TAIL),
    re.compile(_LEAD + rf"{_VERB} (?P<target>.+?) (?P<state>on|off)" + _TAIL),
)
_DET = re.compile(r"^(?:(?:all|both|of|the|my|our) )+")
# A word that makes the target more than one plain device: a second action, a time, a condition, or a reference to
# something said earlier. Those need the model.
_NOT_PLAIN = frozenset(
    "and then wait after before when if until unless while in for at by every except but or not on off it them that this "
    "those these one ones other rest same everything something anything is are was were do does did i you we they he she "
    "don't dont didn't can't won't never leave left keep kept prefer prefers want wants like likes maybe later tomorrow tonight "
    "soon once today morning evening afternoon night noon midnight always "
    "what which who why how turn switch dim set play second seconds minute minutes hour hours to percent".split())
_SWITCHABLE = frozenset({"switch", "fan", "media_player"})
MAX_TARGET_WORDS = 6


@dataclass(frozen=True)
class SwitchAsk:
    on: bool
    target: str  # as said, without "the" ("bedroom fan")

    @property
    def request(self) -> str:
        return f"turn {'on' if self.on else 'off'} the {self.target}"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def _has_fixture_noun(words: Iterable[str]) -> bool:
    return any((w.removesuffix("s") if len(w) > 2 else w) in EXTRA_LIGHT_NOUNS for w in words)


def switch_directive(
    text: str,
    devices: Iterable[tuple[str, str]] = (),
    *,
    it: str = "",
    allow_any_device: bool = False,
    blocked_names: Iterable[tuple[str, str]] = (),
) -> SwitchAsk | None:
    """The one plain on/off command ``text`` is, else None.

    By default only switches, fans and media players are matched (leaving fixture nouns to the skill).
    When ``allow_any_device=True`` (private/guest turns or unknown-name fallback after routing), plain
    on/off commands on non-blocked fixture names are also matched so Home Assistant can answer them.
    """
    stripped = text.strip()
    if re.search(r"[.!?;]\s+\S", stripped):
        return None  # a second sentence: not a plain command
    if stripped.endswith("?") and not _POLITE_QUESTION_LEAD.match(stripped):
        return None
    said = " ".join(_words(text))
    allowed_domains = _SWITCHABLE | {"light"} if allow_any_device else _SWITCHABLE
    offered = [(name, domain) for name, domain in devices if domain in allowed_domains]
    names = [set(_words(name)) for name, _ in offered]
    blocked_list = tuple(blocked_names) if allow_any_device and blocked_names else ()
    for form in _FORMS:
        if (m := form.match(said)) is None:
            continue
        target = _DET.sub("", m["target"])
        words = target.split()
        if target in ("it", "them"):
            return SwitchAsk(m["state"] == "on", " ".join(it.lower().split())) if it and any(it == name for name, _ in offered) else None
        has_noun = _has_fixture_noun(words)
        if not allow_any_device and has_noun:
            return None
        if (
            not words
            or len(words) > MAX_TARGET_WORDS
            or set(words) & (_NOT_PLAIN | LOCK_WORDS | PEOPLE_WORDS)
            or any(w.isdigit() for w in words)
        ):
            return None
        if blocked_list and is_target_blocked(target, blocked_list, spoken_noun="light" if has_noun else None):
            return None
        if any(set(words) <= name for name in names):
            return SwitchAsk(m["state"] == "on", target)
        if allow_any_device and has_noun and len(words) <= 3 and _has_fixture_noun((words[-1],)):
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
