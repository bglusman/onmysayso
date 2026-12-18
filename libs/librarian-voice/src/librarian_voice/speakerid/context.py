"""Context follows the tier: a turn never sees earlier turns that were held at a higher tier.

Home Assistant resends the whole conversation with every request, so a child speaking after an adult would otherwise
carry the adult's earlier questions, tool results and memories into the model. ``ContextGuard`` remembers the
capability set each turn was answered under (keyed by device and the words of the conversation so far) and cuts every
earlier turn whose capabilities are not within the current turn's. An earlier turn it has no record of is treated as
the highest tier: it is cut unless the current turn is also full. A cut turn takes its assistant and tool messages
with it. System messages stay.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any

from librarian_voice.speakerid.access import ALL, Cap, TurnAccess


def session_key(device: str, profile: str, messages: list[dict[str, Any]]) -> str:
    """Conversation/session id keyed by device AND tier: the same words on the same device at a different tier are a
    different session (memory windows, route logs and caches key on this, never on the words alone)."""
    first = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    return "c" + hashlib.sha256(f"{device}\0{profile}\0{first}".encode()).hexdigest()[:11]


def _prefix_keys(device: str, messages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """(index of each user message, hash of the device and all user words up to and including it)."""
    out, h = [], hashlib.sha256(device.encode())
    for i, m in enumerate(messages):
        if m.get("role") == "user":
            h.update(b"\0" + str(m.get("content") or "").encode())
            out.append((i, h.hexdigest()[:24]))
    return out


def turn_key(device: str, messages: list[dict[str, Any]]) -> str | None:
    """Key of the newest user turn: the device and every user word of the conversation up to it (None: no user turn)."""
    keys = _prefix_keys(device, messages)
    return keys[-1][1] if keys else None


class ContextGuard:
    def __init__(self, max_turns: int = 4096) -> None:
        self._caps: OrderedDict[str, Cap] = OrderedDict()
        self._max = max_turns
        self._lock = threading.Lock()

    def apply(self, device: str, access: TurnAccess, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """(messages with higher-tier earlier turns removed, number of turns cut). Records the current turn."""
        keys = _prefix_keys(device, messages)
        with self._lock:
            if keys:
                # The words alone do not say who spoke them: a record is the UNION of every tier that said them, so a
                # lower tier repeating a higher tier's words can never lower the record (a cut errs toward cutting).
                self._caps[keys[-1][1]] = self._caps.get(keys[-1][1], Cap.NONE) | access.caps
                self._caps.move_to_end(keys[-1][1])
                while len(self._caps) > self._max:
                    self._caps.popitem(last=False)
            drop: set[int] = set()
            cut = 0
            for n, (i, k) in enumerate(keys[:-1]):
                held = self._caps.get(k, ALL)  # no record: assume the highest tier
                if held & ~access.caps:
                    cut += 1
                    end = keys[n + 1][0]
                    drop.update(range(i, end))
        if not drop:
            return messages, 0
        return [m for j, m in enumerate(messages) if j not in drop], cut
