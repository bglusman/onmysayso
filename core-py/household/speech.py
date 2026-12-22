"""Remove model reasoning channels from text sent to speech.

Explicit reasoning blocks are discarded even when delimiters cross stream
chunks. Recognizable unmarked analysis is withheld until a final answer.
"""

from __future__ import annotations

import re

_OPEN = re.compile(r"<(think|analysis|reasoning)>", re.IGNORECASE)
_CLOSE = re.compile(r"</(?:think|analysis|reasoning)>", re.IGNORECASE)
_MARKERS = ("<think>", "<analysis>", "<reasoning>")
_PREFIXES = (
    "analysis:", "reasoning:", "let me think", "let me reason", "let me analyze",
    "it seems like the user", "it seems the user", "it looks like the user",
    "it appears that the user", "the user is", "the user wants", "the user asked",
    "the user seems", "we need to respond", "we need to answer", "we should respond",
)
_FINAL = re.compile(r"(?:^|\n)\s*(?:final(?: answer)?|answer|response)\s*:\s*", re.IGNORECASE)


class SpeechFilter:
    """Buffer delimiters and suppress internal analysis before emitting speech."""

    def __init__(self) -> None:
        self._pending = ""
        self._closing: str | None = None
        self._started = False
        self._meta = False
        self._whitespace = ""
        self._emitted = False

    def feed(self, text: str, *, final: bool = False) -> str:
        self._pending += text
        out = ""
        while self._pending:
            if self._closing is not None:
                pos = self._pending.lower().find(self._closing)
                if pos < 0:
                    self._pending = "" if final else self._pending[-(len(self._closing) - 1):]
                    break
                self._pending = self._pending[pos + len(self._closing):]
                self._closing = None
                self._started = False
                continue
            if not self._started:
                prefix = self._pending.lstrip().lower()
                if not final and any(p.startswith(prefix) for p in _PREFIXES):
                    break
                self._meta = any(prefix.startswith(p) for p in _PREFIXES)
                self._started = True
            if self._meta:
                match = _FINAL.search(self._pending)
                if not match:
                    if final:
                        self._pending = ""
                    break
                self._pending = self._pending[match.end():]
                self._meta = False
                continue
            close = _CLOSE.search(self._pending)
            opening = _OPEN.search(self._pending)
            if close and (opening is None or close.start() < opening.start()):
                self._pending = self._pending[close.end():]
                self._started = False
                continue
            match = opening
            if match:
                out += self._pending[:match.start()]
                self._closing = "</" + match.group(1).lower() + ">"
                self._pending = self._pending[match.end():]
                continue
            keep = 0
            if not final:
                lower = self._pending.lower()
                keep = max((n for p in _MARKERS for n in range(1, len(p)) if lower.endswith(p[:n])), default=0)
            out += self._pending[:len(self._pending) - keep]
            self._pending = self._pending[len(self._pending) - keep:] if keep else ""
            break
        if not out.strip():
            self._whitespace += out
            return ""
        if self._emitted:
            out = self._whitespace + out
        else:
            out = out.lstrip()
        self._whitespace = ""
        self._emitted = True
        return out
