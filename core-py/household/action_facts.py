"""What the tools did in one turn, and what the core says when a change failed. The model's English is never judged.

All from facts (``onmysayso_tools.outcome``: a tool states whether it changed something, failed or cannot tell):

- Something failed: the closing reply is ``report``, from the tools' own sentences. The model's closing words are dropped, unless
  nothing was even attempted (not found or malformed): then they follow the report. A
  refusal is a failure like any other: "I may not do that. It's open." would be worse than a lost answer.
- A failure is told unless (1) the same call works later, (2) the call was malformed and the same tool (any, if there was no such tool)
  gives a result that is no error in a later step, or (3) it was the core's own plain switch, before the model had the turn, and the home
  tool changes something later. Nothing guesses whether a different call made up for it.
- Nothing was changed, attempted or refused, although the turn has a word of this home, of the media skill or of timers in it or a call was tried in vain:
  the reply is held, and the model is asked one short question about the user's words (``ASKS``). Talk: the held words are spoken. A question
  about devices whose state the core read when the turn began: the core says that state itself. A change of those devices: the core sends
  the request the model worded, as if the model had called the home tool. Else the model must choose once, between a
  tool and ``no_action`` ("I am only talking"). After ``no_action`` the held words are spoken unchanged; when it does not choose,
  ``unproven`` is said instead, unless no device is concerned and the model server failed or a tool had answered.
- Otherwise the model's words are spoken as they are.

Known and accepted: a model that chooses ``no_action`` while it claims an action is believed. So is one that claims more than its
successful calls did, and one that claims an action in a turn with none of those words in it ("turn it off"). Words written before a
call that only looks something up are spoken at once. A request that found
nothing or failed, and that the model then words differently, is still told before what worked, and counted: one honest sentence too many.
An answer to the other half of the turn is lost beside a refusal, a failure or a change.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from onmysayso_tools.home import HOME_TOOL, UNANSWERED
from onmysayso_tools.outcome import Changed, Closed, Failed, Looked, LookupFailed, Malformed, Unsure, Untried, went_wrong

from household.authority import may_change

if TYPE_CHECKING:
    from household.skill_spec import SkillRegistry

_NUMBERS = {1: "one", 2: "two", 3: "three"}
NO_ACTION = "no_action"
NO_ACTION_SCHEMA: dict[str, Any] = {"type": "function", "function": {
    "name": NO_ACTION, "description": "Nothing is to be done: I am only talking or answering.",
    "parameters": {"type": "object", "properties": {}}}}
CHOOSE = ("The user has not heard that yet, and nothing in the home was changed in this turn. If the user asked for something to be done, "
          "call the tool that does it now. If you are only talking or answering, call no_action: your words are then said as they are. "
          "Write no other text: it would not be heard. If you cannot call a tool, write just no_action.")
_WITH_THE_TURN = frozenset({"set_timer", "cancel_timer"})  # done only when the turn completes (``timers.rollback``)
CHOICE_TEXT_CHARS = 120  # a model that writes more than this instead of choosing is repeating itself
ASKS = ('Classify the last thing a user said to a home assistant. Return only JSON: {"asks": "change"} if the user wants something in the home '
        'done, played or set, or a timer set or cancelled, {"asks": "state"} if the user asks or says what a device in the home is doing or was made to do, or what is left on a timer, or {"asks": "talk"} '
        'for anything else, such as a story, an opinion, thanks or general knowledge. For a change of one of '
        'the devices listed, add "request": the whole command in plain words with the name of the device, on or off, or a percentage, like '
        '{"asks": "change", "request": "set the hall lamp to 40% brightness"}.')
READ_NOW = "Read from the home just now, and true whatever was said earlier in the conversation: {now}."


def declines(text: str) -> bool:
    """``no_action`` written instead of called: not every model server makes a model call something."""
    return text.strip().strip("`*\"'().").casefold() == NO_ACTION


def _words(text: str) -> frozenset[str]:
    return frozenset(w.removesuffix("s") for w in re.findall(r"[a-z0-9]+", text.lower()))


def says_any(text: str, phrases: Iterable[str]) -> bool:
    said = _words(text)
    return any(_words(p) <= said for p in phrases)


def _same(name: str, args: dict[str, Any]) -> tuple[Any, ...]:
    """Equal for two calls that differ in nothing but case, spacing and "the" (and a flag the home tool no longer has)."""
    return name, *((k, *(w for w in str(v).casefold().split() if w != "the")) for k, v in sorted(args.items())
                   if (name, k) != (HOME_TOOL, "change"))


@dataclass(frozen=True)
class _Failure:
    name: str
    args: dict[str, Any]
    out: Failed
    step: int  # 0: the core's own attempt
    after_words: bool  # something had been said by then

    def cleared_by(self, name: str, args: dict[str, Any], out: str, step: int) -> bool:
        """``out`` is no error."""
        return (_same(name, args) == _same(self.name, self.args)
                or isinstance(self.out, Malformed) and step > self.step and (name == self.name or self.out.startswith("error: unknown tool"))
                or self.step == 0 and name == HOME_TOOL and isinstance(out, Changed))


@dataclass(frozen=True)
class _LookupFailure:
    name: str
    args: dict[str, Any]
    out: LookupFailed
    step: int

    def cleared_by(self, name: str, args: dict[str, Any], step: int) -> bool:
        """Same call succeeds, or a non-refusal lookup on the same tool succeeds in a later step."""
        if _same(name, args) == _same(self.name, self.args):
            return True
        return not self.out.startswith("refused") and step > self.step and name == self.name


@dataclass
class TurnFacts:
    command: str
    concerns: bool  # the turn has a word of this home, or of a skill that changes things, in it, or follows up on a device
    now: list[str] = field(default_factory=list)  # what the turn's devices are doing and which timers run, as the core read it at the start
    step: int = 0
    spoken: str = ""
    called: bool = False  # something was changed, or a change was attempted or refused
    looked: bool = False  # a tool answered: the reply may rest on that
    asked: bool = False  # the model was already made to choose
    changed: list[Changed] = field(default_factory=list)
    failed: list[_Failure] = field(default_factory=list)
    lookup_failed: list[_LookupFailure] = field(default_factory=list)
    _staged: list[Changed] = field(default_factory=list)  # of ``changed``: what is taken back when the turn breaks
    skills: SkillRegistry | None = None

    @classmethod
    def of(cls, command: str, phrases: Iterable[str], *, skills: SkillRegistry | None = None) -> TurnFacts:
        return cls(command, says_any(command, phrases), skills=skills)

    @property
    def must_choose(self) -> bool:
        return (self.concerns or bool(self.failed)) and not self.called and not self.asked

    @property
    def holds(self) -> bool:
        """What the model writes now may turn out not to be said."""
        return bool(self.failed) or self.must_choose or bool(self.lookup_failed)

    @property
    def nothing_tried(self) -> bool:
        return not self.changed and all(isinstance(f.out, Untried) for f in self.failed)

    def add(self, name: str, args: dict[str, Any], out: str) -> None:
        if isinstance(out, Failed):
            self.failed.append(_Failure(name, args, out, self.step, bool(self.spoken.strip())))
            self.called = self.called or not isinstance(out, Untried) or isinstance(out, Closed)
            return
        if isinstance(out, LookupFailed):
            self.lookup_failed.append(_LookupFailure(name, args, out, self.step))
            return
        self.called = self.called or isinstance(out, Changed) or (may_change(name, args, skills=self.skills) and not isinstance(out, Looked))
        if isinstance(out, Changed):
            self.changed.append(out)
            if name in _WITH_THE_TURN:
                self._staged.append(out)
        if not went_wrong(out):
            self.looked = True
            self.failed = [f for f in self.failed if not f.cleared_by(name, args, out, self.step)]
            self.lookup_failed = [f for f in self.lookup_failed if not f.cleared_by(name, args, self.step)]

    def rolled_back(self) -> None:
        """The turn broke: its timers were not set or cancelled after all."""
        self.changed = [c for c in self.changed if not any(c is s for s in self._staged)]

    def unproven(self, asks: str | None) -> str:
        """Instead of a reply that nothing stands behind. ``asks``: see ``ASKS``."""
        if not self.now:
            return "Sorry, I haven't done or checked anything for that."
        states = " ".join(f"{s[0].upper()}{s[1:]}." for s in self.now)
        return states if asks == "state" else f"I haven't changed anything. {states}"

    def report(self, running: tuple[str, dict[str, Any]] | None = None) -> str:
        """What did not happen and then what did, "" when nothing failed. ``running``: a call that has not answered."""
        failed: list[tuple[tuple[Any, ...], Failed]] = [(_same(f.name, f.args), f.out) for f in self.failed]
        after_words = any(f.after_words for f in self.failed)
        if running is not None and may_change(*running, skills=self.skills):
            failed.append((_same(*running), Unsure("", UNANSWERED if running[0] == HOME_TOOL else "")))
            after_words = after_words or bool(self.spoken.strip())
        if not failed:
            return ""
        heard = _words(f"{self.command} {self.spoken} the and")
        worked = {o.name for o in self.changed}  # not to be named as failed too: "that didn't work for X. X did change."
        once = {(call, o.tell(lambda n: _words(n) <= heard and n not in worked, among=bool(self.changed))): None for call, o in failed}
        count = Counter(text for _, text in once)  # the same call tried again is one failure
        told = dict.fromkeys([*(t.replace("{n}", _NUMBERS.get(n, "several")) for t, n in count.items()),
                              *(o.tell(lambda n: _words(n) <= heard) for o in self.changed)])
        first, *rest = [t.rstrip(".") for t in told]
        return " ".join([f"{'Oh, whoops' if after_words else 'Sorry'}, {first}.", *(f"{t[0].upper()}{t[1:]}." for t in rest)])

    def changed_report(self, *, skip: Iterable[Changed] = ()) -> str:
        """What changed in this turn, as sentences, "" when nothing new changed."""
        skipped = {id(c) for c in skip}
        remaining = [c for c in self.changed if id(c) not in skipped]
        if not remaining:
            return ""
        heard = _words(f"{self.command} {self.spoken} the and")
        told = dict.fromkeys(o.tell(lambda n: _words(n) <= heard).rstrip(".") for o in remaining)
        return " ".join(f"{t[0].upper()}{t[1:]}." for t in told if t)

    def lookup_report(self) -> str:
        """What failed or was refused among read-only lookups, "" when none."""
        if not self.lookup_failed:
            return ""
        seen: list[str] = []
        for f in self.lookup_failed:
            said = f.out.tell(lambda _n: False).strip()
            if not said:
                continue
            if said[-1] not in ".!?":
                said = f"{said[0].upper()}{said[1:]}."
            if said not in seen:
                seen.append(said)
        return " ".join(seen)
