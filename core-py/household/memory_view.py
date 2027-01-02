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

import time
from collections import deque
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from household.decisions import is_heard_by_others, is_judged_by_private_records
from household.forget import repeats
from onmysayso_memory.memory import Event, MemoryPolicy, Viewer
from onmysayso_voice.speakerid.access import Cap, TurnAccess

MAX_HISTORY_TURNS = 8
FOLLOW_TURNS = 3
FOLLOW_S = 300.0
PRIVATE_MATTER_S = 300.0  # how long after it was last named a private matter is still repeated to the model
EndpointKey = tuple[str, str, str]  # (base_url, model, label); None means unknown / no endpoint saw it


@dataclass(frozen=True)
class HistoryTurn:
    """One completed user/assistant exchange kept in a connection's bounded in-memory window."""

    user_text: str
    reply_text: str
    said_by: str
    visibility: str  # "household" | "person"
    no_store: bool
    guest: bool
    offered_books: bool = False  # it listed audiobooks to choose from
    followup_rooms: tuple[str, ...] = ()  # rooms named by the person in a turn that asked a follow-up question
    speaker_room: str | None = None  # speaker room acted on in this turn, for follow-up starts within FOLLOW_S
    devices: tuple[str, ...] | None = None  # the home devices it read or acted on; (): it did something else; None: neither
    storable: bool = False  # these words may be written to disk
    at: float = field(default_factory=lambda: time.monotonic())
    refused: bool = False  # a memory zone would not keep it, though who spoke might have
    company: str | None = None  # the listeners in a call who all heard it; None: none, or not known
    private_turn: bool = False  # the speaker asked for private or off-the-record mode
    core_private_reply: bool = False  # the core read out something from a private record into the reply
    seen_by: EndpointKey | None = None  # the LLM endpoint that was already sent user_text and reply_text
    private_since: float | None = None  # when the private matter it belongs to was last named; turns beside it take that time over
    mark_tainted: bool = False  # True when private content beyond a person's own normal turns touched this turn
    outside_from: str = ""  # whose words the reply repeats, when strangers can write them


def _event(t: HistoryTurn, session_id: str, kind: str, text: str) -> Event:
    meta = {"outside": t.outside_from} if t.outside_from and kind == "assistant" else {}
    return Event(session_id=session_id, said_by=t.said_by, kind=kind, text=text, visibility=t.visibility, no_store=t.no_store, guest=t.guest,
                 meta=meta)


class ConnectionHistory:
    """Bounded per-connection history (last N=8 turns), rendered as ``Event``s filtered by ``Viewer.can_see``."""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS) -> None:
        self._turns: deque[HistoryTurn] = deque(maxlen=max_turns)
        self._kept_home = self._voice_kept_home = False
        self._said: set[str] = set()

    def __len__(self) -> int:
        return len(self._turns)

    def drop(self, texts: Collection[str]) -> None:
        """No later prompt repeats a turn that says one of these."""
        self._turns = deque((t for t in self._turns if not any(repeats(t.user_text, x) or repeats(t.reply_text, x) for x in texts)), maxlen=self._turns.maxlen)

    def add(self, turn: HistoryTurn) -> None:
        self._turns.append(turn)

    def last_texts(self, turns: int) -> list[str]:
        """What was said and answered in the last ``turns`` turns, for local routing decisions only."""
        return [t for turn in list(self._turns)[-turns:] for t in (turn.user_text, turn.reply_text)]

    def all_storable(self) -> bool:
        """False while a turn that must not be written to disk (off the record, a guest) is in the window: the next prompts repeat it."""
        return all(turn.storable for turn in self._turns)

    def may_be_traced_for_everyone(self) -> bool:
        """False while a turn said off the record, or one a memory zone refused, is in the window: the next prompts repeat it."""
        return not any(turn.no_store or turn.refused for turn in self._turns)

    def has_taint(self) -> bool:
        """True while any turn in the window is off the record, private, tainted by private context, or refused by a zone."""
        return any(
            turn.no_store or turn.private_turn or turn.core_private_reply or turn.refused or turn.mark_tainted
            for turn in self._turns
        )

    def has_kept_home(self) -> bool:
        return self._kept_home

    def voice_stays_home(self) -> bool:
        return self._voice_kept_home

    def keep_voice_home(self) -> None:
        """Something that stays home has been in this conversation, so a hosted voice says no later reply of it. This is
        about the voice alone: which models may answer is ``keep_at_home``'s."""
        self._voice_kept_home = True

    def first_time(self, what: str) -> bool:
        """True once in a conversation for each ``what``: for a notice that is said only once."""
        new = what not in self._said
        self._said.add(what)
        return new

    def keep_at_home(self) -> None:
        """Something in this conversation was to be kept at home. It stays so for the whole conversation: also when that turn
        failed or was cut short, and after it has left the window, since what is said and answered later may repeat it."""
        self._kept_home = True

    def just_offered_books(self) -> bool:
        return bool(self._turns) and self._turns[-1].offered_books

    def followup_rooms(self) -> tuple[str, ...]:
        return self._turns[-1].followup_rooms if self._turns and time.monotonic() - self._turns[-1].at <= 60.0 else ()

    def last_speaker_room(self) -> str | None:
        return next((t.speaker_room for t in reversed(self._turns) if time.monotonic() - t.at <= FOLLOW_S and t.speaker_room is not None), None)

    def last_devices(self, viewer: Viewer) -> tuple[tuple[str, ...], bool]:
        """The entity ids that a follow-up without a name is about, and whether the very last turn was about them. None once
        something else was done since, after ``FOLLOW_TURNS`` or ``FOLLOW_S``, or when a turn ``viewer`` may not see is in between."""
        for back, turn in enumerate(list(self._turns)[: -FOLLOW_TURNS - 1 : -1]):
            if time.monotonic() - turn.at > FOLLOW_S or not viewer.can_see(_event(turn, "", "utterance", turn.user_text)):
                break
            if turn.devices is not None:
                return turn.devices, back == 0
        return (), False

    def _may_replay_to(self, t: HistoryTurn, viewer: Viewer, endpoint: EndpointKey | None) -> bool:
        """Whether ``endpoint`` may see a person-visible turn it was already sent.

        Only when the same endpoint already received those words and that reply, and none of the exclusions apply:
        private/off-the-record turn, another person's turn, a guest, or a core-made readout from a private record.
        """
        return (
            endpoint is not None
            and t.seen_by == endpoint
            and not viewer.guest
            and not t.guest
            and not t.no_store
            and not t.private_turn
            and not t.core_private_reply
            and t.said_by == viewer.profile
            # A private matter is repeated only while it is being talked about; after that nothing it touched stays private.
            and not (t.private_since is not None and time.monotonic() - t.private_since > PRIVATE_MATTER_S)
        )

    def repeats_private(self, viewer: Viewer, endpoint: EndpointKey | None) -> float | None:
        """When the private matter was last named that the next prompt to ``endpoint`` repeats: what is said then may restate
        it. None: it repeats none. The time is handed on unchanged, so talking on about other things does not prolong it."""
        return max((t.private_since for t in self._turns if t.private_since is not None and self._may_replay_to(t, viewer, endpoint)),
                   default=None)

    def events(self, session_id: str, viewer: Viewer, *, endpoint: EndpointKey | None = None, company: str | None = None) -> list[Event]:
        """``company``: with others listening, only what was said aloud to these same listeners is replayed to ``endpoint``."""
        out: list[Event] = []
        for t in self._turns:
            u = _event(t, session_id, "utterance", t.user_text)
            a = _event(t, session_id, "assistant", t.reply_text)
            replay = not viewer.local and (company is None or t.company == company) and self._may_replay_to(t, viewer, endpoint)
            if viewer.can_see(u) or replay:
                out.append(u)
            if viewer.can_see(a) or replay:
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
        open_items_fn: Callable[[], list[str]] | None = None,
        unsure_whose: bool = False,
        session_unsure: bool = False,
    ) -> None:
        self.unsure_whose = unsure_whose  # as in ``TurnMemoryView``: a child without a memory has timers, too
        self.session_unsure = session_unsure
        self._history = history
        self._session = session_id
        self._open_items_fn = open_items_fn
        self._core_reads = False

    @contextmanager
    def allow_core_private(self) -> Iterator[None]:
        """As on ``TurnMemoryView``, for what the core itself needs to know from the recent turns."""
        prev, self._core_reads = self._core_reads, True
        try:
            yield
        finally:
            self._core_reads = prev

    def profile(self, viewer: Viewer) -> str:  # noqa: ARG002 - keeps no memory: every reader and query gets nothing
        return ""

    def open_items(self, viewer: Viewer) -> list[str]:  # noqa: ARG002 - the callback is already bound to this turn's owner
        return self._open_items_fn() if self._open_items_fn else []

    def recent(self, viewer: Viewer, n: int | None = None) -> list[Event]:
        if self.unsure_whose and not self._core_reads:  # whatever a model_route rule answers, as in ``TurnMemoryView``
            viewer = replace(viewer, local=False)
        events = [] if self._history is None else self._history.events(self._session, viewer)
        return events if n is None else (events[-n:] if n > 0 else [])

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5) -> list[Event]:  # noqa: ARG002 - keeps no memory: every reader and query gets nothing
        return []

    def can_store(self, event: Event) -> bool:  # noqa: ARG002 - keeps no memory: every reader and query gets nothing
        return False

    def append(self, event: Event) -> None:  # noqa: ARG002 - keeps no memory: every reader and query gets nothing
        return None

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:  # noqa: ARG002 - keeps no memory: every reader and query gets nothing
        return 0

    def flush(self) -> None:
        return None


def _is_remote(policy: MemoryPolicy) -> bool:
    """True unless the backend says it is local: a remote zone, or a backend that does not say."""
    zone = getattr(policy.backend, "zone", None)
    if zone is not None and zone.config.is_remote:
        return True
    capabilities = getattr(policy.backend, "capabilities", None)
    return capabilities is None or capabilities().get("remote", True)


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
        open_items_fn: Callable[[], list[str]] | None = None,
        private_reader: str | None = None,
        private: bool = False,
        own_only: bool = False,
        company: str | None = None,
        unsure_whose: bool,
        session_unsure: bool = False,
    ) -> None:
        self.company = company
        self.unsure_whose = unsure_whose  # the voice is assumed: nothing is written down as this person's, and their private notes are not read
        self.session_unsure = session_unsure  # a session turn without alike: not certain whose turn this is
        self._own_only = own_only  # whatever is asked for, only what this person said is found
        self._private = private
        self._allow_private_reads = True
        self._keep_home = False
        self.allow_core_private_lookup = False
        self.prompt_endpoint: EndpointKey | None = None
        self._private_reader = private_reader
        self._policy = policy
        self._history = history
        self._session = session_id
        self._access = access
        self.others_listening = is_heard_by_others(access.reason)  # nothing private to the speaker is read out or repeated
        # Who may not hear them now would alone: the core still compares what they say with their private records.
        self._judges_private = is_judged_by_private_records(access.reason) or (own_only and self.others_listening)
        self._in_core = False
        self._no_store = no_store
        self._guest = guest
        self._open_items_fn = open_items_fn

    def _viewer(self, viewer: Viewer) -> Viewer:
        # Tool implementations may request a local view on private turns. Both the capability and the model gate apply.
        # Reading one's own notes needs one's own voice: an assumed one may be anybody's (an adult's capability is gone by then).
        return replace(viewer, local=viewer.local and self._allow_private_reads and (
            self._access.allows(Cap.READ_PRIVATE_MEMORY) or (viewer.profile == self._private_reader and not self.unsure_whose)
            or (self._in_core and self._judges_private)
        ))

    def disallow_private_reads(self) -> None:
        """One-way cap: this turn's model may not receive private records."""
        self._allow_private_reads = False

    @contextmanager
    def allow_core_private(self) -> Iterator[None]:
        """Temporarily lift the model read cap for core-internal actions. With others listening what is found here may only
        decide something (whether the turn is private), never be shown or said."""
        prev = self._allow_private_reads, self._in_core
        self._allow_private_reads = self._in_core = True
        try:
            yield
        finally:
            self._allow_private_reads, self._in_core = prev

    @property
    def searches_away(self) -> bool:
        """A search of this memory sends the words out of the house."""
        return _is_remote(self._policy)

    def mark_private(self) -> None:
        """This turn turned out to hold private context after the view was built."""
        self._private = True

    def keep_home(self) -> None:
        """Nothing of this turn goes to a memory kept outside the house."""
        self._keep_home = True

    @property
    def _kept_from_here(self) -> bool:
        return self._keep_home and _is_remote(self._policy)

    @property
    def is_private(self) -> bool:
        """The turn, or the conversation it repeats, is private."""
        return self._private

    @property
    def name(self) -> str:
        return self._policy.name

    def profile(self, viewer: Viewer) -> str:
        if self._guest or viewer.guest or not self._access.allows(Cap.MEMORY_READ):
            return ""
        self._policy.flush()
        return self._policy.profile(self._viewer(viewer))

    def open_items(self, viewer: Viewer) -> list[str]:  # noqa: ARG002 - the callback is already bound to this turn's owner
        return self._open_items_fn() if self._open_items_fn else []

    def repeats_private(self, viewer: Viewer, endpoint: EndpointKey | None) -> float | None:
        return self._history.repeats_private(viewer, self._replay_to(endpoint))

    def _replay_to(self, endpoint: EndpointKey | None) -> EndpointKey | None:
        """That a model has seen a turn is no reason to tell it to an assumed voice: the earlier reply may repeat a private note."""
        return None if self.unsure_whose else endpoint

    def recent(self, viewer: Viewer, n: int | None = None) -> list[Event]:
        if self._in_core:  # whether the core asked something last is for the core to know, whoever answers
            events = self._history.events(self._session, viewer)
        # With others listening, what was said alone is not repeated: only what these same listeners have heard.
        elif (not self.others_listening or self.company is not None) and (endpoint := self._replay_to(self.prompt_endpoint)) is not None:
            events = self._history.events(self._session, self._viewer(viewer), endpoint=endpoint,
                                          company=self.company if self.others_listening else None)
        else:
            events = self._history.events(self._session, self._viewer(viewer))
        return events if n is None else (events[-n:] if n > 0 else [])

    def search(self, query: str, viewer: Viewer, scope: str = "person", limit: int = 5, *, strict: bool = False) -> list[Event]:
        """``strict``: raises when something that should be searched is not."""
        if self._guest or viewer.guest or not self._access.allows(Cap.MEMORY_READ):
            return []
        if (self._private or self._no_store) and _is_remote(self._policy):
            if strict:
                raise LookupError("a private turn does not search a remote memory")
            return []  # the query is what was just said: on a private turn it does not leave the house
        return self._policy.search(query, self._viewer(viewer), scope="person" if self._own_only else scope, limit=limit, strict=strict)

    def can_store(self, event: Event) -> bool:
        if self._no_store or self._guest or self._kept_from_here or not self._access.allows(Cap.MEMORY_WRITE):
            return False
        return self._policy.can_store(event)

    def append(self, event: Event) -> None:
        if self._no_store or self._guest or self._kept_from_here or not self._access.allows(Cap.MEMORY_WRITE):
            return
        if event.no_store or event.guest or self.unsure_whose:
            return
        self._policy.append(event)

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        if self._no_store or self._guest or not self._access.allows(Cap.MEMORY_WRITE):
            return 0
        if self._private and (selector.get("query") or selector.get("texts")) and _is_remote(self._policy):
            return 0  # matching remotely would send or store the words; forgetting by id still works
        return self._policy.forget(selector, self._viewer(viewer))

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
    open_items_fn: Callable[[], list[str]] | None = None,
    private_reader: str | None = None,
    private: bool = False,
    own_only: bool = False,
    company: str | None = None,
    unsure_whose: bool,
    session_unsure: bool = False,
) -> NoMemoryView | TurnMemoryView:
    """Build the memory view for one turn.

    A turn lacking ``Cap.MEMORY_READ`` gets ``NoMemoryView``, which exposes only this connection's bounded
    ``ConnectionHistory`` via ``recent()`` and never touches ``MemoryPolicy``.
    """
    if not access.allows(Cap.MEMORY_READ):
        return NoMemoryView(history, session_id=session_id, open_items_fn=open_items_fn,
                            unsure_whose=unsure_whose, session_unsure=session_unsure)
    return TurnMemoryView(
        policy,
        history,
        session_id=session_id,
        access=access,
        no_store=no_store,
        guest=guest,
        open_items_fn=open_items_fn,
        private_reader=private_reader,
        private=private,
        own_only=own_only,
        company=company,
        unsure_whose=unsure_whose,
        session_unsure=session_unsure,
    )
