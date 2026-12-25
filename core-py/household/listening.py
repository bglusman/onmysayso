"""The ``set_listening_mode`` tool: an identified adult asks the voice room to change how it listens for this call.

The core cannot change a room's microphone behaviour itself. The tool records the request on the turn; after a completed
turn the brain sends one ``listening.mode`` frame to the gateway client (docs/interfaces/client-protocol.md), which applies
it to its own call state. Nothing is stored here or on the client: a new call starts from the site configuration.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from onmysayso_protocol.messages import LISTENING_MODES
from onmysayso_tools.outcome import Changed, Malformed

log = logging.getLogger(__name__)

LISTENING_TOOL = "set_listening_mode"
LISTENING_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": LISTENING_TOOL,
        "description": "Change how this voice call listens, for the rest of the call only. 'wake_word': ignore speech "
                       "unless it starts with the wake word. 'always': answer everything said. Call it whenever "
                       "the user asks to change how you listen: 'disable' or 'turn off' the wake word means mode='always'; "
                       "'enable' or 'turn on' the wake word means mode='wake_word'. Never decide yourself that it is "
                       "already set: call the tool, the result says "
                       "whether the mode changed or was already set: report exactly that in one short sentence.",
        "parameters": {
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": list(LISTENING_MODES)}},
            "required": ["mode"],
        },
    },
}
# The wake phrase is the voice agent's setting and never reaches the core, so none of this names it.
_SPOKEN = {"wake_word": "wake word mode. I will answer only when you start with the wake word",
           "always": "always listening mode. I will answer everything I hear"}


@dataclass
class ListeningRequest:
    """Per turn, created only for an identified adult on a gateway connection; ``requested`` is what the tool asked for."""

    requested: str | None = None
    current: str | None = None  # what the call reported at the start of this turn; None when the client did not say

    def run(self, args: dict[str, Any]) -> str:
        mode = args.get("mode") if isinstance(args, dict) else None
        log.debug("listening request requested=%s reported=%s", mode if mode in LISTENING_MODES else "invalid", self.current)
        if mode not in LISTENING_MODES:
            return Malformed(f"error: mode must be one of {', '.join(LISTENING_MODES)}")
        if mode == self.current:
            self.requested = None  # nothing to change, so no frame goes to the client
            return (f"no change: the call is already in {_SPOKEN[mode]}. Tell the user it was already in this mode "
                    "and that nothing was changed.")
        self.requested = mode
        return Changed(f"ok: listening mode will change to {_SPOKEN[mode]}. Confirm this to the user in one short sentence.",
                       "the listening mode did change")


_LEAD = r"^(?:(?:please|librarian|hey|ok|okay|can you|could you|would you|will you|go ahead and)[ ,]*)*"
_WAKE = r"(?:the )?w(?:ake|eak|ait)[ -]?(?:word|phrase)"
# The whole utterance must be the command: only a polite or scoping tail may follow it. Anything longer ("always listen to
# your mother", "disable the wake word on my phone", "... and turn off the lights") is left to the model.
_TAIL = r"(?:[ ,]+(?:mode|please|now|thanks|thank you|for now|for this call|for the call|for the rest of the call))*[ ,]*$"
_TO_ALWAYS = (
    re.compile(_LEAD + r"(?:disable|turn off|switch off|stop (?:using|requiring)|get rid of|drop|remove)\s+" + _WAKE + _TAIL),
    re.compile(_LEAD + r"(?:turn|switch)\s+" + _WAKE + r"\s+off\b" + _TAIL),
    re.compile(_LEAD + r"(?:always listen|listen (?:to )?everything|listen all the time|stay listening)" + _TAIL),
    re.compile(_LEAD + r"(?:set|switch|change)\s+(?:the |your )?(?:listening )?mode to always" + _TAIL),
)
_TO_WAKE = (
    re.compile(_LEAD + r"(?:enable|turn on|switch on|start (?:using|requiring)|use|require|bring back)\s+" + _WAKE + _TAIL),
    re.compile(_LEAD + r"(?:turn|switch)\s+" + _WAKE + r"\s+on\b" + _TAIL),
    re.compile(_LEAD + r"(?:only )?(?:answer|listen|respond)[a-z ]* (?:only )?when i (?:say|call|start with) (?:librarian|your name|" + _WAKE + r")" + _TAIL),
    re.compile(_LEAD + r"(?:set|switch|change)\s+(?:the |your )?(?:listening )?mode to " + _WAKE + _TAIL),
)


def listening_directive(text: str) -> str | None:
    """The mode an unambiguous spoken command asks for ("disable wake word" -> always), else None. A small model
    answered these from the prompt instead of calling the tool, so the plain commands are handled without it."""
    t = re.sub(r"[^a-z' -]+", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if any(r.search(t) for r in _TO_ALWAYS):
        return "always"
    if any(r.search(t) for r in _TO_WAKE):
        return "wake_word"
    return None


def spoken_result(mode: str, result: str) -> str:
    """A fixed spoken sentence for the tool's result (the plain-command path has no model to word it)."""
    name = "wake word mode" if mode == "wake_word" else "always listening mode"
    if result.startswith("no change"):
        return f"It is already in {name}, so nothing changed."
    if result.startswith("ok"):
        return f"Okay, {_SPOKEN[mode]}."
    return "Sorry, I could not change the listening mode."
