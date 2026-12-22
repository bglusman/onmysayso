"""Session-scoped Socratic dialogue controls and teaching guidance.

This changes response style only. Tool permissions, routing, memory and privacy stay
under the ordinary turn policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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


@dataclass
class SocraticSession:
    active: bool = False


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
