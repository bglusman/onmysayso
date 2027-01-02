"""Log-only trial of a small local model that picks tools (``tool_shadow`` in the configuration, off unless set).

After the chat model has finished a turn that nothing before it answered, a second model on the house network is asked which
tool it would have called. Nothing it says is run or spoken. One line per turn records tool names, whether it would have left
the turn alone, how long it took and whether the chat model called the same tools: never what was said, and no arguments.

It is asked afterwards, not beside the chat model: on one GPU the two slow each other down, and the reply comes first.

It gets the command and the tools the chat model was offered, under a short fixed instruction. The chat system prompt holds
the time and the recent conversation, so a server could reuse nothing of it from one turn to the next.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from household.config import ToolShadowConfig
from household.llm import AbortableOpenAIToolChat, BrainError, CancelHandle, TurnCancelled

log = logging.getLogger("core_py.tool_shadow")

RULES = ("You control a home assistant. Call a tool only when the user clearly asks for that action now. For several actions, "
         "make one call each. If no tool does exactly what is asked, or it is a question for general knowledge, chat, a statement, "
         "or the user says not to do something, do not call any tool; reply only: NO. Use only words and numbers the user said.")
# A model that has written this much without calling is not going to: the rest is not waited for.
ENOUGH_TEXT = 40


def _record(line: dict[str, Any]) -> None:
    log.info("core_tool_shadow %s", json.dumps({"version": 1, **line}, separators=(",", ":"), sort_keys=True))


class ToolShadow:
    """The model server and the one question that may be open with it at a time. A turn that finds it busy is left out."""

    def __init__(self, cfg: ToolShadowConfig) -> None:
        self._llm = AbortableOpenAIToolChat(
            cfg.model, cfg.url, api_key=cfg.api_key, timeout=cfg.timeout_s, label_prefix="shadow",
            body={"max_tokens": 120, "temperature": 0}, private_capable=True,  # the configuration refuses any other address
        )
        self._timeout_s = cfg.timeout_s
        self._busy = threading.Lock()
        self._running: tuple[threading.Thread, CancelHandle] | None = None
        self._closed = False
        log.info("tool shadow ON: %s is asked which tool it would call; nothing it says is run", cfg.model)

    def turn(self) -> ShadowTurn:
        return ShadowTurn(self)

    def _start(self, command: str, tools: list[dict[str, Any]], chat_tools: list[str]) -> None:
        """Returns at once."""
        if self._closed:
            return
        if not self._busy.acquire(blocking=False):
            _record({"busy": True})
            return
        cancel = CancelHandle()
        thread = threading.Thread(target=self._ask, args=(command, tools, chat_tools, cancel), daemon=True, name="tool-shadow")
        self._running = (thread, cancel)
        thread.start()

    def _ask(self, command: str, tools: list[dict[str, Any]], chat_tools: list[str], cancel: CancelHandle) -> None:
        names: list[str] | None = None
        error = ""
        started = time.perf_counter()
        answered = threading.Event()

        def give_up_late() -> None:  # the socket's timeout is per read, not for the whole answer
            if not answered.wait(self._timeout_s):
                cancel.abort()

        threading.Thread(target=give_up_late, daemon=True, name="tool-shadow-deadline").start()
        try:
            calls: list[str] = []
            said = 0
            messages = [{"role": "system", "content": RULES}, {"role": "user", "content": command}]
            for kind, value in self._llm.chat(messages, tools, cancel=cancel):
                if kind == "tool_calls":
                    calls += [c["name"] for c in value]
                else:
                    said += len(value)
                    if said > ENOUGH_TEXT:
                        break
            names = calls
        except TurnCancelled:
            error = "timeout"
        except BrainError as exc:
            error = exc.category.value
        except (AttributeError, IndexError, KeyError, TypeError) as exc:  # JSON of the wrong shape
            error = type(exc).__name__
        finally:
            answered.set()
            ms = (time.perf_counter() - started) * 1000
            self._busy.release()
        if self._closed:
            return  # given up because the core stops: that says nothing about the model
        offered = {str((t.get("function") or t).get("name")) for t in tools}
        safe = None if names is None else [n if n in offered else "unknown" for n in names]
        _record({"ms": round(ms, 1), "tools": safe, "abstain": None if safe is None else not safe, "chat_tools": chat_tools,
                 "agree": None if safe is None else sorted(set(safe)) == sorted(set(chat_tools)),
                 **({"error": error} if error else {})})

    def close(self) -> None:
        self._closed = True
        if self._running is not None:
            thread, cancel = self._running
            cancel.abort()
            thread.join(1.0)


class ShadowTurn:
    """What one turn showed the chat model, kept until the chat model is done."""

    def __init__(self, shadow: ToolShadow) -> None:
        self._shadow = shadow
        self._shown: tuple[str, list[dict[str, Any]]] | None = None
        self.before = 0  # how many tools the turn had already run when the chat model was asked

    def shown(self, command: str, tools: Sequence[dict[str, Any]], *, before: int) -> None:
        """The chat model is about to be asked. Only the first call of a turn counts."""
        if self._shown is None:
            self._shown, self.before = (command, list(tools)), before

    def finish(self, chat_tools: Sequence[str] | None) -> None:
        """The turn is over. ``chat_tools``: what the chat model ran. None: the turn did not finish, or the speaker's identity
        was withdrawn, and nothing is sent."""
        if self._shown is None or chat_tools is None:
            return
        command, tools = self._shown
        self._shadow._start(command, tools, list(chat_tools))
