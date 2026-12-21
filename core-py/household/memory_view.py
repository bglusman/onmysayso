"""Bounded per-connection turn history and ``TurnAccess``-enforced memory views for ``Agent``.

- ``ConnectionHistory`` keeps at most ``MAX_HISTORY_TURNS = 8`` turns in memory per WebSocket connection (no
  unbounded growth, no cross-device or cross-connection sharing).
- ``NoMemoryView`` is passed to ``Agent`` whenever ``not access.allows(Cap.MEMORY_READ)`` so ``Agent.system_prompt``
  and memory tools cannot touch ``LogMemory`` (zero persistent profile/search/writes), while ``recent()`` still
  exposes this connection's own bounded ``ConnectionHistory``.
- ``TurnMemoryView`` wraps the shared ``MemoryPolicy`` + this connection's ``ConnectionHistory``, enforcing
  ``TurnAccess`` (``MEMORY_READ`` / ``MEMORY_WRITE``), ``guest``, and ``no_store`` (``off_the_record``) on every
  read and write.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from librarian_memory.memory import Event, MemoryPolicy, Viewer
from librarian_voice.speakerid.access import Cap, TurnAccess

MAX_HISTORY_TURNS = 8


@dataclass(frozen=True)
class HistoryTurn:
    """One completed user/assistant exchange kept in a connection's bounded in-memory window."""

    user_text: str
    reply_text: str
    said_by: str
    visibility: str  # "household" | "person"
    no_store: bool
    guest: bool


class ConnectionHistory:
    """Bounded per-connection history (last N=8 turns), rendered as ``Event``s filtered by ``Viewer.can_see``."""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS) -> None:
        self._turns: deque[HistoryTurn] = deque(maxlen=max_turns)

    def __len__(self) -> int:
        return len(self._turns)

    def add(self, turn: HistoryTurn) -> None:
        self._turns.append(turn)

    def events(self, session_id: str, viewer: Viewer) -> list[Event]:
        out: list[Event] = []
        for t in self._turns:
            u = Event(
                session_id=session_id,
                said_by=t.said_by,
                kind="utterance",
                text=t.user_text,
                visibility=t.visibility,
                no_store=t.no_store,
                guest=t.guest,
            )
            a = Event(
                session_id=session_id,
                said_by=t.said_by,
                kind="assistant",
                text=t.reply_text,
                visibility=t.visibility,
                no_store=t.no_store,
                guest=t.guest,
            )
            if viewer.can_see(u):
                out.append(u)
            if viewer.can_see(a):
                out.append(a)
        return out


class NoMemoryView:
    """Thread-free no-persistent-memory policy for turns whose ``TurnAccess`` forbids ``Cap.MEMORY_READ``.

    Never touches ``MemoryPolicy`` or ``LogMemory``; ``recent()`` still returns this connection's own bounded
    ``ConnectionHistory`` (in memory only, never persisted or shared across connections).
    """

    name = "none"

    def __init__(
        self,
        history: ConnectionHistory | None = None,
        *,
        session_id: str = "",
        open_items_fn: Callable[[Viewer], list[str]] | None = None,
    ) -> None:
        self._history = history
        self._session = session_id
        self._open_items_fn = open_items_fn

    def profile(self, viewer: Viewer) -> str:
        return ""

    def open_items(self, viewer: Viewer) -> list[str]:
        return self._open_items_fn(viewer) if self._open_items_fn else []

    def recent(self, viewer: Viewer, n: int | None = None) -> list[Event]:
        if self._history is None:
            return []
        events = self._history.events(self._session, viewer)
        if n is None:
            return events
        return events[-n:] if n > 0 else []

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5) -> list[Event]:
        return []

    def append(self, event: Event) -> None:
        return None

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        return 0

    def flush(self) -> None:
        return None


class TurnMemoryView:
    """Per-turn facade over ``MemoryPolicy`` and ``ConnectionHistory`` gated by ``TurnAccess``."""

    def __init__(
        self,
        policy: MemoryPolicy,
        history: ConnectionHistory,
        *,
        session_id: str,
        access: TurnAccess,
        no_store: bool,
        guest: bool,
        open_items_fn: Callable[[Viewer], list[str]] | None = None,
    ) -> None:
        self._policy = policy
        self._history = history
        self._session = session_id
        self._access = access
        self._no_store = no_store
        self._guest = guest
        self._open_items_fn = open_items_fn

    @property
    def name(self) -> str:
        return self._policy.name

    def profile(self, viewer: Viewer) -> str:
        if self._guest or viewer.guest or not self._access.allows(Cap.MEMORY_READ):
            return ""
        self._policy.flush()
        return self._policy.profile(viewer)

    def open_items(self, viewer: Viewer) -> list[str]:
        return self._open_items_fn(viewer) if self._open_items_fn else []

    def recent(self, viewer: Viewer, n: int | None = None) -> list[Event]:
        events = self._history.events(self._session, viewer)
        if n is None:
            return events
        return events[-n:] if n > 0 else []

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5) -> list[Event]:
        if self._guest or viewer.guest or not self._access.allows(Cap.MEMORY_READ):
            return []
        return self._policy.search(query, viewer, scope=scope, limit=limit)

    def append(self, event: Event) -> None:
        if self._no_store or self._guest or not self._access.allows(Cap.MEMORY_WRITE):
            return
        if event.no_store or event.guest:
            return
        self._policy.append(event)

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        if self._no_store or self._guest or not self._access.allows(Cap.MEMORY_WRITE):
            return 0
        return self._policy.forget(selector, viewer)

    def flush(self) -> None:
        if self._no_store or self._guest or not self._access.allows(Cap.MEMORY_WRITE):
            return
        self._policy.flush()


def memory_for_turn(
    policy: MemoryPolicy,
    history: ConnectionHistory,
    *,
    session_id: str,
    access: TurnAccess,
    no_store: bool,
    guest: bool,
    open_items_fn: Callable[[Viewer], list[str]] | None = None,
) -> NoMemoryView | TurnMemoryView:
    """Build the memory view for one turn.

    A turn lacking ``Cap.MEMORY_READ`` gets ``NoMemoryView``, which exposes only this connection's bounded
    ``ConnectionHistory`` via ``recent()`` and never touches ``MemoryPolicy``.
    """
    if not access.allows(Cap.MEMORY_READ):
        return NoMemoryView(history, session_id=session_id, open_items_fn=open_items_fn)
    return TurnMemoryView(
        policy,
        history,
        session_id=session_id,
        access=access,
        no_store=no_store,
        guest=guest,
        open_items_fn=open_items_fn,
    )
