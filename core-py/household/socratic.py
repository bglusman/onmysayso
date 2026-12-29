"""Session-scoped Socratic dialogue controls and teaching guidance.

This changes response style only. Tool permissions, routing, memory and privacy stay
under the ordinary turn policy.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from household.decisions import AskFirstFacts, decide, unwrap_decision

if TYPE_CHECKING:
    from household.policy_engine import PolicyDispatcher

DESCRIPTION = (
    "Socratic dialogue is a learning mode for children or adults. I ask one useful question at a time, "
    "give feedback and hints, and explain directly when you want or need that. Say start learning mode to try it."
)

PROMPT = (
    "Socratic dialogue is active for this conversation. Help the person reason about the topic rather than "
    "testing them or withholding knowledge. First establish their goal or current idea when useful. Ask one "
    "short, concrete question at a time and respond to what they actually said. Give accurate, specific feedback; "
    "if an answer is mistaken, kindly explain the key issue and offer a smaller hint or example. If they remain "
    "stuck after a hint, explain or model the answer, then invite them to apply it. Vary questions with brief "
    "explanations, examples and summaries. If they ask for the answer, give it. Handle timers, device commands, "
    "urgent or safety questions, and ordinary factual requests directly. Never invent a false premise or ask a "
    "question merely to keep the dialogue going. Keep spoken replies brief."
)

CHILD_PROMPT = (
    "For a child, use short sentences, familiar words and concrete examples suited to what they seem to know. "
    "Ask one simple question. Treat partial answers as useful clues and avoid pressure or a quiz tone. If they "
    "say they do not know, offer two concrete choices or an everyday analogy, then explain clearly if still stuck. "
    "Acknowledge effort and reasoning without empty praise."
)


_ASK_FIRST_HELP = (
    "If they ask for something else, or want the time, the date or to know what it is like outside, or are hurt, ill, scared or in "
    "danger, ignore this and just help, "
    "sending a child to a grown-up.")
ASK_FIRST_PROMPT = (
    "IMPORTANT: this person learns by thinking first. Your whole reply is one short friendly question asking what they "
    "think or have noticed; do not explain anything yet, not even a hint.\n"
    f'Example: "Why do cats purr?" -> "Ooh, good one! When have you heard a cat purr?"\n{_ASK_FIRST_HELP}')
ASK_FIRST_EXPLAIN_PROMPT = (
    "IMPORTANT: on the last turn you asked them to think first. If they are answering, say what was good in their "
    f"answer and then explain simply, without repeating the question.\n{_ASK_FIRST_HELP}")
ASK_FIRST_NOTE = "Ask-first is a per-person setting in the household configuration, not something you can change by voice."
ASK_FIRST_PAUSE_S = 30 * 60.0  # "stop learning mode" turns asking first off for this long, not for good
ASK_FIRST_TTL_S = 3 * 60.0
_WONDERING = re.compile(r"^(?:why|how|what(?:'?s| is| are| was| were| does| do| makes| causes| happens))\b")


def looks_like_wondering(text: str) -> bool:
    """Short check for a why/how/what-is style question of at least three words."""
    words = re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))
    return len(words) >= 3 and _WONDERING.match(" ".join(words)) is not None


def ask_first_prompt(
    session: SocraticSession | None,
    command: str,
    *,
    starting: bool,
    in_play: bool,
    dispatcher: PolicyDispatcher | None = None,
) -> tuple[str, bool]:
    """Return the system-prompt block and whether this turn asked the person to think first."""
    facts = AskFirstFacts(
        enabled=session is not None and session.asks_first(),
        in_activity=starting or (session is not None and session.active) or in_play,
        wondering=looks_like_wondering(command),
        asked_previously=session is not None and session.just_asked(),
    )
    mode = unwrap_decision(dispatcher.decide("ask_first", facts) if dispatcher is not None else decide("ask_first", facts))
    return (f"\n\n{ASK_FIRST_PROMPT}" if mode == "ask"
            else f"\n\n{ASK_FIRST_EXPLAIN_PROMPT}" if mode == "explain" else ""), mode == "ask"


@dataclass
class SocraticSession:
    active: bool = False
    ask_first: bool = False  # how this person is talked to when no lesson is running
    paused_until: float = 0.0
    asked_until: float = 0.0

    def asks_first(self) -> bool:
        return self.ask_first and not self.active and time.monotonic() >= self.paused_until

    def just_asked(self) -> bool:
        return time.monotonic() < self.asked_until

    def note_asked(self, *, asked: bool) -> bool:
        """Closes a turn. True while the mode is still on, so that "stop" has something here to end."""
        self.asked_until = time.monotonic() + ASK_FIRST_TTL_S if asked else 0.0
        return self.active

    def turn(self, *, on: bool, pause: bool = False) -> None:
        """``pause``: they named the mode, so asking first stops for a while too. A plain "stop" only ends a lesson."""
        self.active = on
        self.asked_until = 0.0
        if on:
            self.paused_until = 0.0
        elif pause:  # also from a voice that did not match: it was told that the mode is off, and it is only a preference
            self.paused_until = time.monotonic() + ASK_FIRST_PAUSE_S


@dataclass(frozen=True)
class Directive:
    action: str
    has_topic: bool = False
    generic: bool = False


def directive(text: str) -> Directive | None:
    """Recognize explicit spoken mode controls without interpreting a question about the method as one."""
    words = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    words = re.sub(r"^(?:(?:please|can you|could you|would you) )+", "", words)
    words = re.sub(r"(?: (?:please|now|thanks|thank you))+$", "", words)
    if words in ("start learning mode", "turn on learning mode", "switch to learning mode",
                 "enable learning mode", "let s start learning mode"):
        return Directive("start")
    if words in ("stop", "cancel", "exit mode"):
        return Directive("stop", generic=True)
    if re.fullmatch(r"(?:(?:go|switch) )?back to normal mode|return to normal mode", words):
        return Directive("stop", generic=True)
    if re.fullmatch(r"(?:let s )?(?:stop|end|exit|leave|quit|cancel|turn off|switch off) (?:the )?"
                    r"(?:learning mode|socratic (?:mode|dialogue|discussion|questions))", words):
        return Directive("stop")
    style = r"(?:\bsocratically\b|\b(?:with|using|in|through) (?:a |the )?socratic (?:mode|dialogue|questions)\b)"
    explicit = re.match(r"^(?:start|begin|enter|enable|use|switch to|turn on|let s try|let s have|"
                        r"can we try|can we have|could we have) (?:a |the )?socratic (?:mode|dialogue|discussion)\b",
                        words)
    guided = re.match(r"^(?:teach me|help me learn|walk me through|let s discuss|let s explore|"
                      r"let s talk about|can we discuss|can we explore|could we explore|"
                      r"explore|discuss|talk about)\b", words) and re.search(style, words)
    if not explicit and not guided:
        return None
    bare = (explicit is not None and explicit.end() == len(words)) or words == "teach me socratically"
    return Directive("start", has_topic=not bare)
