"""Shared session base for rooms and households: membership, ordering, links, and local rights.

Carries short text turns or an opaque sound-target descriptor; sound never passes through here, and no
cryptography or networking lives here. Every transport peer is assumed authenticated by ``Link``.
"""
from __future__ import annotations

import copy
import enum
import logging
import math
import random
import secrets
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from time import monotonic
from typing import Any, Literal, NewType, Protocol, assert_never

log = logging.getLogger(__name__)
PROTOCOL_VERSION = 1
ENDING_SOON_THRESHOLDS_S = (300, 60)
GatheringId = NewType("GatheringId", str)
HouseholdId = NewType("HouseholdId", str)
PeerId = NewType("PeerId", str)

@dataclass(frozen=True)
class Ref:
    """Unique handle identifying a gathering by its host peer and gathering id."""
    peer: PeerId
    id: GatheringId
class GatheringKind(enum.StrEnum):
    PLAY, CALL = "play", "call"
class GatheringState(enum.StrEnum):
    INVITED, RINGING, OPEN, CLOSED = "invited", "ringing", "open", "closed"
class SeatState(enum.StrEnum):
    INVITED, RINGING, JOINED, GONE = "invited", "ringing", "joined", "gone"
class EndReason(enum.StrEnum):
    DECLINED, RING_TIMEOUT, IDLE_TIMEOUT, MAX_DURATION = "declined", "ring_timeout", "idle_timeout", "max_duration"
    LEFT, STOPPED, HOST_LOST, ENDED = "left", "stopped", "host_lost", "ended"
class ContactRight(enum.StrEnum):
    PLAY, CALL = "play", "call"
class PeerState(enum.StrEnum):
    UP, DOWN = "up", "down"
class EventKind(enum.StrEnum):
    INVITE, ACCEPT, DECLINE, MEMBER_JOINED, MEMBER_LEFT = "invite", "accept", "decline", "member_joined", "member_left"
    TURN, SOUND, STATE, LEAVE, STOP, CLOSE, HEARTBEAT, ACK = "turn", "sound", "state", "leave", "stop", "close", "heartbeat", "ack"

_RIGHT_FOR_KIND: dict[GatheringKind, ContactRight] = {GatheringKind.PLAY: ContactRight.PLAY, GatheringKind.CALL: ContactRight.CALL}
_BIDI = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_LINE_BREAKS = frozenset("\r\n\v\f\u0085\u2028\u2029")
_TERMINAL_KINDS = frozenset({EventKind.CLOSE, EventKind.LEAVE, EventKind.STOP, EventKind.DECLINE})
_WAKE_CLOSED_KINDS = frozenset({EventKind.HEARTBEAT, EventKind.STATE, EventKind.SOUND, EventKind.TURN, EventKind.ACCEPT})
_BYPASS_MAY_KINDS = _TERMINAL_KINDS

def _default_id() -> str: return secrets.token_hex(16)
def _clean_log(value: object) -> str: return _clean_short(str(value), limit=64) or "?"
def _is_valid_id(value: object, limit: int = 128) -> bool: return (c := _clean_short(value, limit=limit)) is not None and c == value
def _clean_short(value: object, *, limit: int = 64) -> str | None: return c if (c := _clean_text(value, limit=limit)) else None

def _num(value: object, *, allow_zero: bool = False) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        val = float(value)
    except OverflowError:
        return None
    return val if math.isfinite(val) and (val >= 0 if allow_zero else val > 0) else None

def _clean_text(value: object, *, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = "".join(" " if ch in _LINE_BREAKS else ch for ch in value if ch in _LINE_BREAKS or (ch.isprintable() and ch not in _BIDI)).strip()
    return cleaned if len(cleaned) <= limit else None

def _clean_sound_ref(value: object, *, limit: int = 256) -> str | None:
    if not isinstance(value, str) or not value or len(value) > limit or not value.strip():
        return None
    return None if any(ch in _LINE_BREAKS or ch in _BIDI or not ch.isprintable() for ch in value) else value

def _check_num(value: object, name: str, *, allow_zero: bool = False, require_int: bool = False) -> None:
    if isinstance(value, bool) or (require_int and not isinstance(value, int)) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} invalid")

def _contact_deadline(contact: Contact, now: datetime) -> datetime | None:
    cands = [datetime((d := contact.until + timedelta(days=1)).year, d.month, d.day, tzinfo=now.tzinfo)] if (contact.until is not None and contact.until < date.max) else []
    if contact.hours is not None and not ((s := contact.hours[0]) > (e := contact.hours[1]) and now.hour >= s and now.date() == date.max):
        d = now.date() + timedelta(days=1) if (s > e and now.hour >= s) else now.date()
        cands.append(datetime(d.year, d.month, d.day, e, tzinfo=now.tzinfo))
    return min(cands) if cands else None

def _scan_json(root: object, *, max_depth: int, max_bytes: int, clone: bool) -> dict[str, Any] | None:
    """Iterative size, type, and depth check; when clone=True returns a cleaned deep copy."""
    if not isinstance(root, Mapping):
        return None
    out_root: dict[str, Any] = {}
    stack: list[tuple[object, int, dict[str, Any] | list[Any] | None, str | None]] = [(root, 0, None, None)]
    used = 0
    while stack:
        obj, depth, parent, key = stack.pop()
        if depth > max_depth or used > max_bytes:
            return None
        val: Any = obj
        if obj is None or isinstance(obj, bool):
            used += 5
        elif isinstance(obj, int):
            used += 8 + (obj.bit_length() // 3)
        elif isinstance(obj, float):
            if not math.isfinite(obj):
                return None
            used += 16
        elif isinstance(obj, str):
            if (used := used + 2 + len(obj.encode("utf-8", errors="replace"))) > max_bytes:
                return None
            val = (_clean_text(obj, limit=max_bytes) or "") if clone else obj
        elif isinstance(obj, Mapping):
            used += 2 + len(obj) * 2
            child_d: dict[str, Any] | None = (out_root if depth == 0 else {}) if clone else None
            for k, v in obj.items():
                if not isinstance(k, str) or (used := used + 2 + len(k.encode("utf-8", errors="replace"))) > max_bytes:
                    return None
                ck = (_clean_text(k, limit=max_bytes) or None) if clone else k
                if ck is not None:
                    stack.append((v, depth + 1, child_d, ck))
            val = child_d
        elif isinstance(obj, (list, tuple)):
            used += 2 + len(obj)
            val = [] if clone else None
            stack.extend((item, depth + 1, val, None) for item in reversed(obj))
        else:
            return None
        if used > max_bytes:
            return None
        if clone and isinstance(parent, dict) and key is not None:
            parent[key] = val
        elif clone and isinstance(parent, list):
            parent.append(val)
    return out_root

def _remember(cache: OrderedDict[str, None], key: str, limit: int) -> None:
    cache[key] = None
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)

@dataclass(frozen=True)
class Limits:
    """Per-household time, rate, and size settings (no shared upper ceilings)."""
    ring_s: float = 45.0
    idle_s: float = 300.0
    max_s: float = 3600.0
    host_pause_s: float = 30.0
    longest_pause_s: float = 300.0  # the most silence another home may ask for
    retry_s: float = 1.0
    max_turn_chars: int = 500
    max_label_chars: int = 64
    max_sound_chars: int = 256
    max_frame_bytes: int = 16384
    max_frame_depth: int = 8
    max_state_bytes: int = 4096
    max_seq_gap: int = 32
    max_seen_ids: int = 256
    max_members: int = 32
    max_open_records: int = 128
    max_closed_records: int = 256
    closed_retention_s: float = 120.0
    max_rings_per_window: int = 3
    ring_window_s: float = 600.0
    decline_cooldown_s: float = 60.0
    max_audit_entries: int = 1000
    def __post_init__(self) -> None:
        for n in ("ring_s", "idle_s", "max_s", "host_pause_s", "longest_pause_s", "retry_s", "ring_window_s"):
            _check_num(getattr(self, n), n)
        for n in ("closed_retention_s", "decline_cooldown_s"):
            _check_num(getattr(self, n), n, allow_zero=True)
        for n in ("max_turn_chars", "max_label_chars", "max_sound_chars", "max_frame_bytes", "max_frame_depth", "max_state_bytes", "max_seq_gap", "max_seen_ids", "max_members", "max_open_records", "max_closed_records", "max_rings_per_window", "max_audit_entries"):
            _check_num(getattr(self, n), n, require_int=True)

@dataclass(frozen=True)
class Member:
    """Public member view: household, room, and chosen label."""
    household_id: HouseholdId
    place: str
    label: str
    untrusted: bool = False
    def __post_init__(self) -> None:
        if any(_clean_short(v) is None for v in (self.household_id, self.place, self.label)):
            raise ValueError("member household_id, place, and label must be printable non-empty text")
    @property
    def key(self) -> tuple[str, str, str]: return (str(self.household_id), self.place, self.label)
    def to_wire(self) -> dict[str, Any]: return {"household_id": str(self.household_id), "place": self.place, "label": self.label}
    @classmethod
    def from_wire(cls, raw: object, *, max_label_chars: int = 64) -> Member | None:
        if not isinstance(raw, Mapping):
            return None
        hh, place, label = (_clean_short(raw.get(k), limit=max_label_chars) for k in ("household_id", "place", "label"))
        return None if (hh is None or place is None or label is None) else cls(HouseholdId(hh), place, label, untrusted=True)

@dataclass(frozen=True)
class RemoteTurn:
    sender_household: HouseholdId
    sender_place: str
    sender_label: str
    text: str
    event_id: str
    untrusted: Literal[True] = True
@dataclass(frozen=True)
class RemoteState:
    sender_household: HouseholdId
    data: dict[str, Any]
    state_version: int
    untrusted: Literal[True] = True
@dataclass(frozen=True)
class RemoteSound:
    sender_household: HouseholdId
    descriptor: str
    untrusted: Literal[True] = True

@dataclass(frozen=True)
class Contact:
    """Authorization entry for one authenticated link peer."""
    peer: PeerId
    household_id: HouseholdId
    rights: frozenset[ContactRight]
    hours: tuple[int, int] | None = None
    rooms: frozenset[str] | None = None
    room: str | None = None
    until: date | None = None
    for_child: bool = False
    approved_by: str | None = None
    def __post_init__(self) -> None:
        if self.hours is not None:
            s, e = self.hours
            if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int) or not (0 <= s <= 23 and 0 <= e <= 23) or s == e:
                raise ValueError("contact hours must be two distinct integers in 0..23")
        if (self.approved_by is not None and _clean_short(self.approved_by) is None) or (self.room is not None and _clean_short(self.room) is None):
            raise ValueError("approved_by and room must be non-empty printable text")
def may(contact: Contact | None, kind: GatheringKind, room: str, now: datetime, *, is_child: bool = False, household_id: HouseholdId | None = None) -> bool:
    """Single authorization predicate used at invite, incoming invite, answer, accept, set_contacts, and every tick."""
    if contact is None or ((is_child or contact.for_child) and not contact.approved_by):
        return False
    if (household_id is not None and contact.household_id != household_id) or _RIGHT_FOR_KIND[kind] not in contact.rights or (contact.until is not None and now.date() > contact.until):
        return False
    h = contact.hours
    in_hours = True if h is None else ((h[0] <= now.hour < h[1]) if h[0] < h[1] else (now.hour >= h[0] or now.hour < h[1]))
    return in_hours and (contact.rooms is None or room in contact.rooms)
class ContactList:
    """Exact-match contact list; duplicate entries for one peer are a configuration error."""
    def __init__(self, entries: tuple[Contact, ...] | list[Contact] = ()) -> None:
        by_peer: dict[PeerId, Contact] = {}
        for entry in entries:
            if entry.peer in by_peer:
                raise ValueError(f"duplicate contact entry for peer {entry.peer!r}")
            by_peer[entry.peer] = entry
        self._by_peer = by_peer
    def get(self, peer: PeerId) -> Contact | None: return self._by_peer.get(peer)
@dataclass(frozen=True)
class AuditEntry:
    """Child-contact audit record: who, when (wall clock), and how it ended — never what."""
    ref: Ref
    kind: GatheringKind
    peer_household: HouseholdId
    peer_label: str
    started_at: datetime
    ended_at: datetime | None = None
    end_reason: EndReason | None = None
    approved_by: str | None = None
@dataclass(frozen=True)
class Event:
    """Versioned, numbered wire envelope carrying a single gathering event."""
    version: int
    event_id: str
    sender: HouseholdId
    seq: int
    gathering_id: GatheringId
    kind: EventKind
    payload: Mapping[str, Any] = field(default_factory=dict)
    def to_wire(self) -> dict[str, Any]:
        return {"version": self.version, "event_id": self.event_id, "sender": str(self.sender), "seq": self.seq,
                "gathering_id": str(self.gathering_id), "kind": self.kind.value, "payload": copy.deepcopy(dict(self.payload))}
    @classmethod
    def from_wire(cls, raw: object, *, max_label_chars: int = 64) -> Event | None:
        if not isinstance(raw, Mapping):
            return None
        v, seq, eid, snd, gid, rk, pl = (raw.get(k) for k in ("version", "seq", "event_id", "sender", "gathering_id", "kind", "payload"))
        if isinstance(v, bool) or v != PROTOCOL_VERSION or isinstance(seq, bool) or not isinstance(seq, int) or seq <= 0 or not _is_valid_id(eid) or not _is_valid_id(snd, max_label_chars) or not _is_valid_id(gid) or not isinstance(rk, str) or not isinstance(pl, Mapping):
            return None
        try:
            return cls(v, str(eid), HouseholdId(str(snd)), seq, GatheringId(str(gid)), EventKind(rk), pl)
        except ValueError:
            return None

class Link(Protocol):
    def send(self, peer: PeerId, message: Mapping[str, Any]) -> None: ...
    def on_message(self, peer: PeerId, message: Mapping[str, Any], age_s: float | None = None) -> None: ...
    def peer_state(self, peer: PeerId) -> PeerState: ...
class _Endpoint:
    def __init__(self, peer_id: PeerId, send_fn: Callable[[PeerId, PeerId, Mapping[str, Any]], None], state_fn: Callable[[PeerId, PeerId], PeerState]) -> None:
        self.peer_id, self._send_fn, self._state_fn = peer_id, send_fn, state_fn
        self._handler: Callable[[PeerId, Mapping[str, Any], float | None], None] | None = None
    def bind(self, handler: Callable[[PeerId, Mapping[str, Any], float | None], None]) -> None: self._handler = handler
    def send(self, peer: PeerId, message: Mapping[str, Any]) -> None: self._send_fn(self.peer_id, peer, message)
    def peer_state(self, peer: PeerId) -> PeerState: return self._state_fn(self.peer_id, peer)
    def on_message(self, peer: PeerId, message: Mapping[str, Any], age_s: float | None = None) -> None:
        if self._handler is not None:
            self._handler(peer, message, age_s)
class LocalLink:
    """In-process ordered link connecting rooms of one household without re-entrancy."""
    def __init__(self) -> None:
        self._endpoints: dict[PeerId, _Endpoint] = {}
        self._queue: list[tuple[PeerId, PeerId, dict[str, Any]]] = []
        self._flushing = False
    def endpoint(self, peer_id: PeerId) -> _Endpoint:
        if (ep := self._endpoints.get(peer_id)) is None:
            ep = self._endpoints[peer_id] = _Endpoint(peer_id, self._send, lambda _s, dst: PeerState.UP if dst in self._endpoints else PeerState.DOWN)
        return ep
    def _send(self, src: PeerId, dst: PeerId, message: Mapping[str, Any]) -> None:
        self._queue.append((src, dst, copy.deepcopy(dict(message))))
        if self._flushing:
            return
        self._flushing = True
        try:
            while self._queue:
                cs, cd, payload = self._queue.pop(0)
                if (target := self._endpoints.get(cd)) is not None:
                    target.on_message(cs, payload, 0.0)
        finally:
            self._flushing = False

class LossyLink:
    """Seeded test link that loses, repeats, delays, and reorders messages between households."""
    def __init__(self, *, seed: int = 0, clock: Callable[[], float] = monotonic, drop_prob: float = 0.0, dup_prob: float = 0.0, max_delay_s: float = 0.0) -> None:
        self._rng, self._clock, self._drop_prob, self._dup_prob, self._max_delay_s = random.Random(seed), clock, drop_prob, dup_prob, max_delay_s
        self._endpoints: dict[PeerId, _Endpoint] = {}
        self._down: set[tuple[PeerId, PeerId]] = set()
        self._pending: list[tuple[float, float, int, PeerId, PeerId, dict[str, Any]]] = []
        self._order, self.sent_by, self.delivered, self.dropped, self.duplicated = 0, {}, 0, 0, 0
    def endpoint(self, peer_id: PeerId) -> _Endpoint:
        if (ep := self._endpoints.get(peer_id)) is None:
            ep = self._endpoints[peer_id] = _Endpoint(peer_id, self._send, self._state)
        return ep
    def set_peer_state(self, a: PeerId, b: PeerId, state: PeerState) -> None:
        pair = (a, b) if a <= b else (b, a)
        self._down.add(pair) if state is PeerState.DOWN else self._down.discard(pair)
    def _state(self, src: PeerId, dst: PeerId) -> PeerState:
        return PeerState.DOWN if dst not in self._endpoints or ((src, dst) if src <= dst else (dst, src)) in self._down else PeerState.UP
    def _send(self, src: PeerId, dst: PeerId, message: Mapping[str, Any]) -> None:
        self.sent_by[src] = self.sent_by.get(src, 0) + 1
        if self._state(src, dst) is PeerState.DOWN or self._rng.random() < self._drop_prob:
            self.dropped += 1
            return
        copies = 2 if self._rng.random() < self._dup_prob else 1
        self.duplicated += int(copies == 2)
        now = self._clock()
        for _ in range(copies):
            self._order += 1
            self._pending.append((now + (self._rng.uniform(0.0, self._max_delay_s) if self._max_delay_s > 0 else 0.0), now, self._order, src, dst, copy.deepcopy(dict(message))))
    def pump(self, now: float | None = None) -> int:
        cutoff = self._clock() if now is None else now
        due = sorted((i for i in self._pending if i[0] <= cutoff), key=lambda i: (i[0], i[2]))
        self._pending = [i for i in self._pending if i[0] > cutoff]
        for _at, enqueued_at, _ord, src, dst, payload in due:
            if self._state(src, dst) is PeerState.DOWN:
                self.dropped += 1
            elif (target := self._endpoints.get(dst)) is not None:
                target.on_message(src, payload, max(0.0, cutoff - enqueued_at))
                self.delivered += 1
        return len(due)
@dataclass(frozen=True)
class GatheringView:
    ref: Ref
    kind: GatheringKind
    host: HouseholdId
    state: GatheringState
    caller_label: str
    members: tuple[Member, ...]
    paused: bool
    end_reason: EndReason | None
    sound: str | None
    public_state: dict[str, Any]

@dataclass
class _OutItem:
    event: Event
    last_sent: float
    expires_at: float
@dataclass
class _RxStream:
    next_seq: int = 1
    seen_ids: OrderedDict[str, None] = field(default_factory=OrderedDict)
    buffer: dict[int, Event] = field(default_factory=dict)
@dataclass
class Seat:
    """Single source of truth for one peer's state within a gathering."""
    peer: PeerId
    household_id: HouseholdId
    state: SeatState
    deadline: float
    last_heard: float
    paused_at: float | None = None
    member: Member | None = None
    invite_ids: set[str] = field(default_factory=set)
    next_tx_seq: int = 1
    rx: _RxStream = field(default_factory=_RxStream)
    outbox: dict[str, _OutItem] = field(default_factory=dict)

@dataclass
class _Record:
    ref: Ref
    kind: GatheringKind
    host: HouseholdId
    is_host: bool
    state: GatheringState
    local_member: Member
    caller_label: str
    max_s: float
    pause_s: float
    hb_s: float
    created_at: float
    ring_deadline: float
    last_activity_at: float
    seats: dict[PeerId, Seat] = field(default_factory=dict)
    remote_members: dict[tuple[str, str, str], Member] = field(default_factory=dict)
    paused: bool = False
    paused_at: float | None = None
    end_reason: EndReason | None = None
    closed_at: float | None = None
    sound: str | None = None
    public_state: dict[str, Any] = field(default_factory=dict)
    confirmed: bool = False
    has_local_label: bool = True
    ending_warned: set[int] = field(default_factory=set)
    applied_event_ids: OrderedDict[str, None] = field(default_factory=OrderedDict)
    state_version: int = 0
    last_hb_sent: float = 0.0
    @property
    def host_peer(self) -> PeerId: return self.ref.peer
    @property
    def id(self) -> GatheringId: return self.ref.id
    def joined(self) -> list[Seat]: return [s for s in self.seats.values() if s.state is SeatState.JOINED]
    def active(self) -> list[Seat]: return [s for s in self.seats.values() if s.state is not SeatState.GONE]

class GatheringService:
    """Per-household or per-room coordinator for shared play and call gatherings. Single-threaded."""
    def __init__(
        self, *, household_id: HouseholdId, peer_id: PeerId, room: str, link: Link, contacts: ContactList,
        limits: Limits | None = None, clock: Callable[[], float] = monotonic, wall_clock: Callable[[], datetime] = datetime.now,
        id_source: Callable[[], str] = _default_id, is_child: bool = False, child_rooms: frozenset[str] = frozenset(),
        child_labels: frozenset[str] = frozenset(), audit_sink: Callable[[AuditEntry], None] | None = None,
        on_incoming: Callable[[GatheringView], None] | None = None, on_member_joined: Callable[[Ref, Member], None] | None = None,
        on_member_left: Callable[[Ref, Member], None] | None = None, on_turn: Callable[[Ref, RemoteTurn], None] | None = None,
        on_state: Callable[[Ref, RemoteState], None] | None = None, on_sound: Callable[[Ref, RemoteSound], None] | None = None,
        on_closed: Callable[[Ref, EndReason], None] | None = None, on_pause: Callable[[Ref, bool], None] | None = None,
        on_ending_soon: Callable[[Ref, int], None] | None = None,
    ) -> None:
        self.household_id, self.peer_id, self.room = household_id, peer_id, room
        self._link, self._contacts, self._limits = link, contacts, limits or Limits()
        self._clock, self._wall_clock, self._id_source = clock, wall_clock, id_source
        self._is_child, self._child_rooms, self._child_labels, self._audit_sink = is_child, child_rooms, child_labels, audit_sink
        self._on_incoming, self._on_member_joined, self._on_member_left = on_incoming, on_member_joined, on_member_left
        self._on_turn, self._on_state, self._on_sound = on_turn, on_state, on_sound
        self._on_closed, self._on_pause, self._on_ending_soon = on_closed, on_pause, on_ending_soon
        self._records: dict[Ref, _Record] = {}
        self._audit: deque[AuditEntry] = deque(maxlen=self._limits.max_audit_entries)
        self._audit_open: dict[Ref, AuditEntry] = {}
        self._ring_times: dict[PeerId, deque[float]] = {}
        self._decline_until: dict[PeerId, float] = {}
        self._gone_told: dict[PeerId, float] = {}  # one entry for each contact at most

    def _default_hb_s(self) -> float: return max(0.25, self._limits.host_pause_s / 5.0)
    def _longest_pause(self) -> float: return max(self._limits.host_pause_s, self._limits.longest_pause_s)
    def _is_child_context(self, label: str | None = None) -> bool: return self._is_child or self.room in self._child_rooms or (label is not None and label in self._child_labels)
    def _new_id(self) -> str:
        if not _is_valid_id(raw := self._id_source()):
            raise ValueError("id_source must return printable non-empty text")
        return raw
    def _safe_send(self, peer: PeerId, message: Mapping[str, Any]) -> None:
        try:
            self._link.send(peer, message)
        except Exception as exc:  # noqa: BLE001 - link errors must never block hang-up or other gatherings
            log.warning("gathering send failed: peer=%s err=%s", _clean_log(peer), type(exc).__name__)
    def _safe_cb(self, name: str, fn: Callable[..., Any] | None, *args: Any) -> None:
        if fn is not None:
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - callback errors must never stall the event stream
                log.warning("gathering callback failed: cb=%s err=%s", name, type(exc).__name__)
    def _members_of(self, rec: _Record) -> tuple[Member, ...]:
        if rec.state is GatheringState.RINGING:
            return ()
        if rec.is_host:
            return (rec.local_member, *(s.member for s in rec.joined() if s.member is not None))
        items = [m for m in rec.remote_members.values() if m.key != rec.local_member.key]
        return (*items, rec.local_member) if rec.has_local_label else tuple(items)
    def _view(self, rec: _Record) -> GatheringView:
        sound = rec.sound if (rec.is_host or (rec.state is GatheringState.OPEN and rec.confirmed)) else None
        return GatheringView(rec.ref, rec.kind, rec.host, rec.state, rec.caller_label, self._members_of(rec), rec.paused, rec.end_reason, sound, copy.deepcopy(rec.public_state) if (rec.is_host or rec.state is GatheringState.OPEN) else {})
    def get(self, ref: Ref) -> GatheringView | None: return self._view(rec) if (rec := self._records.get(ref)) is not None else None
    def child_audit_log(self) -> tuple[AuditEntry, ...]: return tuple(self._audit)

    def set_contacts(self, contacts: ContactList) -> None:
        """Replace the contact list and immediately remove anyone who lost their right or changed household."""
        self._contacts = contacts
        now, wall_now = self._clock(), self._wall_clock()
        for rec in list(self._records.values()):
            if rec.state is not GatheringState.CLOSED:
                self._enforce_rights(rec, now, wall_now)
    def _record_audit(self, rec: _Record, *, start: tuple[Contact, str] | None = None, end_reason: EndReason | None = None, wall_now: datetime) -> None:
        if start is not None and rec.ref not in self._audit_open:
            entry = AuditEntry(rec.ref, rec.kind, start[0].household_id, _clean_log(start[1]), wall_now, approved_by=start[0].approved_by)
            self._audit.append(entry)
            self._audit_open[rec.ref] = entry
            self._safe_cb("audit_sink", self._audit_sink, entry)
        elif end_reason is not None and (entry := self._audit_open.pop(rec.ref, None)) is not None:
            closed = AuditEntry(entry.ref, entry.kind, entry.peer_household, entry.peer_label, entry.started_at, wall_now, end_reason, entry.approved_by)
            for i in range(len(self._audit) - 1, -1, -1):
                if self._audit[i] == entry:
                    self._audit[i] = closed
                    break
            self._safe_cb("audit_sink", self._audit_sink, closed)
    def _send_event(self, rec: _Record, seat: Seat, kind: EventKind, payload: dict[str, Any], *, reliable: bool = True, expires_at: float | None = None) -> str:
        seq = seat.next_tx_seq
        if reliable:
            seat.next_tx_seq = seq + 1
        now, event = self._clock(), Event(PROTOCOL_VERSION, self._new_id(), self.household_id, seq, rec.id, kind, payload)
        if reliable:
            seat.outbox[event.event_id] = _OutItem(event, now, expires_at if expires_at is not None else now + self._limits.host_pause_s)
        self._safe_send(seat.peer, event.to_wire())
        return event.event_id
    def _send_ctl(self, peer: PeerId, gid: GatheringId, kind: EventKind, payload: dict[str, Any]) -> None:
        self._safe_send(peer, Event(PROTOCOL_VERSION, self._new_id(), self.household_id, 1, gid, kind, payload).to_wire())
    def _ack(self, peer: PeerId, gid: GatheringId, event: Event) -> None:
        self._send_ctl(peer, gid, EventKind.ACK, {"ack_id": event.event_id, "ack_seq": event.seq})
    def _set_paused(self, rec: _Record, *, paused: bool, now: float) -> None:
        if rec.paused != paused:
            rec.paused, rec.paused_at = paused, (now if paused else None)
            self._safe_cb("on_pause", self._on_pause, rec.ref, paused)
    def _deny_seat(self, rec: _Record, seat: Seat, now: float, wall_now: datetime, reason: EndReason = EndReason.ENDED) -> None:
        self._move_seat(rec, seat, SeatState.GONE, now, wall_now, notify=(EventKind.CLOSE, reason), close_reason=reason) if rec.is_host else self._close_rec(rec, reason, now, wall_now, notify_peers=True, send_kind=EventKind.LEAVE, wire_reason=reason)
    def _broadcast(self, rec: _Record, kind: EventKind, payload: dict[str, Any]) -> None:
        for seat in rec.joined():
            self._send_event(rec, seat, kind, payload)

    def _move_seat(
        self, rec: _Record, seat: Seat, target: SeatState, now: float, wall_now: datetime, *,
        member: Member | None = None, notify: tuple[EventKind, EndReason | None] | None = None,
        clear_invites: bool = False, close_reason: EndReason = EndReason.ENDED,
    ) -> None:
        """Single transition function for a peer seat and every consequence that belongs to that step."""
        prev = seat.state
        if prev is SeatState.GONE or target is prev or (prev is SeatState.JOINED and target is not SeatState.GONE):
            return
        if target is SeatState.RINGING and prev is SeatState.INVITED:
            seat.state, seat.last_heard = SeatState.RINGING, now
            seat.invite_ids.clear()
            if rec.is_host and rec.kind is GatheringKind.CALL and rec.state is GatheringState.INVITED:
                for other in list(self._records.values()):
                    if not other.is_host and other.host_peer == seat.peer and other.kind is GatheringKind.CALL and other.state is GatheringState.RINGING and now < other.ring_deadline:
                        self._close_rec(other if (str(self.household_id), str(self.peer_id)) < (str(seat.household_id), str(seat.peer)) else rec, EndReason.ENDED, now, wall_now, notify_peers=True, wire_reason=EndReason.ENDED)
                        return
            return
        if target is SeatState.JOINED and prev in (SeatState.INVITED, SeatState.RINGING):
            seat.state, seat.member, seat.last_heard, seat.paused_at = SeatState.JOINED, member, now, None
            seat.invite_ids.clear()
            rec.state, rec.last_activity_at = GatheringState.OPEN, now
            if rec.is_host and member is not None:
                if rec.kind is GatheringKind.CALL:
                    for other in [s for s in rec.active() if s.peer != seat.peer]:
                        self._move_seat(rec, other, SeatState.GONE, now, wall_now, notify=(EventKind.CLOSE, EndReason.ENDED))
                self._broadcast(rec, EventKind.MEMBER_JOINED, {"member": member.to_wire(), "members": [m.to_wire() for m in self._members_of(rec)], "max_s": rec.max_s, "pause_s": rec.pause_s, "hb_s": rec.hb_s})
                if rec.kind is GatheringKind.CALL and rec.sound is not None:
                    self._send_event(rec, seat, EventKind.SOUND, {"sound": rec.sound})
                self._safe_cb("on_member_joined", self._on_member_joined, rec.ref, member)
            return
        if target is not SeatState.GONE:
            return
        leaving = seat.member
        seat.state, seat.member, seat.paused_at = SeatState.GONE, None, None
        seat.outbox = {k: v for k, v in seat.outbox.items() if v.event.kind in _TERMINAL_KINDS}
        if clear_invites:
            seat.invite_ids.clear()
        if notify is not None:  # also to one that has not confirmed the invitation: it may be ringing there all the same
            send_kind, wire_reason = notify
            ttl = min(now + self._limits.host_pause_s, seat.deadline) if prev is SeatState.INVITED else now + self._limits.host_pause_s
            self._send_event(rec, seat, send_kind, {} if send_kind in (EventKind.LEAVE, EventKind.STOP, EventKind.DECLINE) else {"reason": (wire_reason or close_reason).value}, expires_at=ttl)
            seat.invite_ids.clear()
        if not rec.is_host:
            if rec.state is not GatheringState.CLOSED:
                self._close_rec(rec, close_reason, now, wall_now, notify_peers=False)
            return
        if prev is SeatState.JOINED and leaving is not None:
            if rec.joined() and rec.state is not GatheringState.CLOSED:
                self._broadcast(rec, EventKind.MEMBER_LEFT, {"member": leaving.to_wire(), "members": [m.to_wire() for m in self._members_of(rec)]})
            self._safe_cb("on_member_left", self._on_member_left, rec.ref, leaving)
        if rec.state is GatheringState.CLOSED:
            return
        joined = rec.joined()
        if not rec.active() or (rec.state is GatheringState.OPEN and not joined):
            self._close_rec(rec, close_reason, now, wall_now, notify_peers=True)
        if rec.state is GatheringState.OPEN:
            self._set_paused(rec, paused=all(s.paused_at is not None for s in joined), now=now)
    def _close_rec(self, rec: _Record, reason: EndReason, now: float, wall_now: datetime, *, notify_peers: bool, send_kind: EventKind = EventKind.CLOSE, wire_reason: EndReason | None = None) -> None:
        if rec.state is GatheringState.CLOSED:
            return
        was_state = rec.state
        rec.state, rec.end_reason, rec.closed_at, rec.paused, rec.paused_at = GatheringState.CLOSED, reason, now, False, None
        self._record_audit(rec, end_reason=reason, wall_now=wall_now)
        self._safe_cb("on_closed", self._on_closed, rec.ref, reason)
        guest_kind = EventKind.DECLINE if (not rec.is_host and was_state is GatheringState.RINGING) else send_kind
        notify = (EventKind.CLOSE if rec.is_host else guest_kind, wire_reason or reason) if notify_peers else None
        for seat in rec.active():
            self._move_seat(rec, seat, SeatState.GONE, now, wall_now, notify=notify, clear_invites=not notify_peers, close_reason=reason)
    def _enforce_rights(self, rec: _Record, now: float, wall_now: datetime) -> bool:
        if rec.state is GatheringState.CLOSED:
            return False
        child_ctx = self._is_child_context(rec.local_member.label if rec.has_local_label else None)
        active_contacts: list[Contact] = []
        for seat in rec.active():
            contact = self._contacts.get(seat.peer)
            if not may(contact, rec.kind, self.room, wall_now, is_child=child_ctx, household_id=seat.household_id):
                self._deny_seat(rec, seat, now, wall_now)
                if rec.state is GatheringState.CLOSED:
                    return False
            elif contact is not None:
                active_contacts.append(contact)
        if rec.state is GatheringState.OPEN and (deadlines := [d for c in active_contacts if (d := _contact_deadline(c, wall_now)) is not None]) and (rem := (min(deadlines) - wall_now).total_seconds()) > 0:
            for threshold in ENDING_SOON_THRESHOLDS_S:
                if rem <= threshold and threshold not in rec.ending_warned:
                    rec.ending_warned.update((300, 60) if threshold == 60 else (threshold,))
                    self._safe_cb("on_ending_soon", self._on_ending_soon, rec.ref, threshold)
                    break
        return rec.state is not GatheringState.CLOSED

    def invite(self, *, peers: tuple[PeerId, ...] | list[PeerId], kind: GatheringKind, label: str, sound: str | None = None, gathering_id: GatheringId | None = None) -> Ref:
        if not peers or (clean_label := _clean_short(label, limit=self._limits.max_label_chars)) is None:
            raise ValueError("at least one peer and a non-empty printable label are required")
        if sound is not None and (kind is not GatheringKind.CALL or _clean_sound_ref(sound, limit=self._limits.max_sound_chars) is None):
            raise ValueError("sound is only allowed in calls and must be a printable single-line descriptor")
        now, wall_now, child_ctx = self._clock(), self._wall_clock(), self._is_child_context(clean_label)
        authorized: list[tuple[PeerId, Contact]] = []
        for peer in dict.fromkeys(peers):
            if not may(contact := self._contacts.get(peer), kind, self.room, wall_now, is_child=child_ctx):
                raise PermissionError(f"peer {peer!r} is not authorized for {kind.value}")
            assert contact is not None
            authorized.append((peer, contact))
        gid = gathering_id if gathering_id is not None else GatheringId(self._new_id())
        ref = Ref(self.peer_id, gid)
        if not _is_valid_id(gid) or ref in self._records:
            raise ValueError(f"gathering_id {gid!r} is invalid or already in use")
        deadline = now + self._limits.ring_s
        rec = _Record(ref, kind, self.household_id, True, GatheringState.INVITED, Member(self.household_id, self.room, clean_label), clean_label,
                      self._limits.max_s, self._limits.host_pause_s, self._default_hb_s(), now, deadline, now, sound=sound, confirmed=True)
        self._records[ref] = rec
        payload: dict[str, Any] = {"kind": kind.value, "label": clean_label, "remaining_s": round(self._limits.ring_s, 3)}
        for peer, contact in authorized:
            seat = rec.seats[peer] = Seat(peer, contact.household_id, SeatState.INVITED, deadline, now)
            if contact.for_child or child_ctx:
                self._record_audit(rec, start=(contact, str(peer)), wall_now=wall_now)
            seat.invite_ids.add(self._send_event(rec, seat, EventKind.INVITE, dict(payload), expires_at=deadline))
        return ref
    def answer(self, ref: Ref, *, label: str) -> bool:
        """Explicit human answer to a ringing invite; nothing auto-answers or opens a mic."""
        rec = self._records.get(ref)
        if rec is None or rec.state is not GatheringState.RINGING or rec.is_host or (clean_label := _clean_short(label, limit=self._limits.max_label_chars)) is None:
            return False
        now, wall_now = self._clock(), self._wall_clock()
        if now >= rec.ring_deadline:
            self._close_rec(rec, EndReason.RING_TIMEOUT, now, wall_now, notify_peers=False)
            return False
        contact = self._contacts.get(rec.host_peer)
        if not may(contact, rec.kind, self.room, wall_now, is_child=self._is_child_context(clean_label), household_id=rec.host):
            self._close_rec(rec, EndReason.ENDED, now, wall_now, notify_peers=True, send_kind=EventKind.DECLINE, wire_reason=EndReason.ENDED)
            return False
        rec.local_member, rec.has_local_label = (local := Member(self.household_id, self.room, clean_label)), True
        if contact is not None and (contact.for_child or self._is_child_context(clean_label)):
            self._record_audit(rec, start=(contact, rec.caller_label), wall_now=wall_now)
        self._move_seat(rec, host_seat := rec.seats[rec.host_peer], SeatState.JOINED, now, wall_now)
        self._send_event(rec, host_seat, EventKind.ACCEPT, {"member": local.to_wire(), "max_s": rec.max_s, "pause_s": rec.pause_s, "hb_s": rec.hb_s})
        return True
    def decline(self, ref: Ref) -> bool:
        if (rec := self._records.get(ref)) is None or rec.state is not GatheringState.RINGING or rec.is_host:
            return False
        self._decline_until[rec.host_peer] = (now := self._clock()) + self._limits.decline_cooldown_s
        self._close_rec(rec, EndReason.DECLINED, now, self._wall_clock(), notify_peers=True, send_kind=EventKind.DECLINE)
        return True
    def send_turn(self, ref: Ref, text: str) -> bool:
        rec, now, wall_now = self._records.get(ref), self._clock(), self._wall_clock()
        if rec is None or rec.state is not GatheringState.OPEN or rec.paused or not isinstance(text, str) or len(text) > self._limits.max_turn_chars or not self._enforce_rights(rec, now, wall_now) or (clean := _clean_text(text, limit=self._limits.max_turn_chars)) is None:
            return False
        rec.last_activity_at = now
        self._safe_cb("on_turn", self._on_turn, rec.ref, RemoteTurn(rec.local_member.household_id, rec.local_member.place, rec.local_member.label, clean, self._new_id())) if rec.is_host else self._send_event(rec, rec.seats[rec.host_peer], EventKind.TURN, {"text": clean})
        return True
    def publish_state(self, ref: Ref, state: Mapping[str, Any]) -> bool:
        """Host-only broadcast of public state (score, turn label, phase)."""
        rec, now, wall_now = self._records.get(ref), self._clock(), self._wall_clock()
        if rec is None or not rec.is_host or rec.state is not GatheringState.OPEN or not self._enforce_rights(rec, now, wall_now) or (cleaned := _scan_json(state, max_depth=self._limits.max_frame_depth, max_bytes=self._limits.max_state_bytes, clone=True)) is None:
            return False
        rec.state_version, rec.last_activity_at, rec.public_state = rec.state_version + 1, now, cleaned
        self._broadcast(rec, EventKind.STATE, {"state_version": rec.state_version, "state": cleaned})
        self._safe_cb("on_state", self._on_state, rec.ref, RemoteState(self.household_id, copy.deepcopy(cleaned), rec.state_version))
        return True
    def set_sound(self, ref: Ref, sound: str) -> bool:
        rec, now, wall_now = self._records.get(ref), self._clock(), self._wall_clock()
        if rec is None or not rec.is_host or rec.state is not GatheringState.OPEN or rec.kind is not GatheringKind.CALL or (clean_sound := _clean_sound_ref(sound, limit=self._limits.max_sound_chars)) is None or not self._enforce_rights(rec, now, wall_now):
            return False
        rec.sound, rec.last_activity_at = clean_sound, now
        self._broadcast(rec, EventKind.SOUND, {"sound": clean_sound})
        self._safe_cb("on_sound", self._on_sound, rec.ref, RemoteSound(self.household_id, clean_sound))
        return True
    def leave(self, ref: Ref) -> bool:
        if (rec := self._records.get(ref)) is None or rec.state is GatheringState.CLOSED:
            return False
        self._close_rec(rec, EndReason.LEFT, self._clock(), self._wall_clock(), notify_peers=True, send_kind=EventKind.CLOSE if rec.is_host else EventKind.LEAVE)
        return True
    def stop(self, ref: Ref) -> bool:
        if (rec := self._records.get(ref)) is None or rec.state is GatheringState.CLOSED:
            return False
        self._close_rec(rec, EndReason.STOPPED, self._clock(), self._wall_clock(), notify_peers=True, send_kind=EventKind.CLOSE if rec.is_host else (EventKind.STOP if (rec.kind is GatheringKind.PLAY and rec.state is GatheringState.OPEN) else EventKind.LEAVE))
        return True
    def _tick_record(self, rec: _Record, current: float, wall_now: datetime) -> None:
        if rec.state is not GatheringState.CLOSED and not self._enforce_rights(rec, current, wall_now):
            return
        if rec.is_host and rec.state is not GatheringState.CLOSED:
            for seat in [s for s in rec.active() if s.state in (SeatState.INVITED, SeatState.RINGING) and current >= s.deadline]:
                self._move_seat(rec, seat, SeatState.GONE, current, wall_now, notify=(EventKind.CLOSE, EndReason.RING_TIMEOUT), close_reason=EndReason.RING_TIMEOUT)
                if rec.state is GatheringState.CLOSED:
                    break
        if rec.state in (GatheringState.INVITED, GatheringState.RINGING):
            if (rec.is_host and not rec.active()) or (not rec.is_host and current >= rec.ring_deadline):
                self._close_rec(rec, EndReason.RING_TIMEOUT, current, wall_now, notify_peers=rec.is_host)
        elif rec.state is GatheringState.OPEN:
            if current - rec.created_at >= rec.max_s:
                self._close_rec(rec, EndReason.MAX_DURATION, current, wall_now, notify_peers=True, send_kind=EventKind.CLOSE if rec.is_host else EventKind.LEAVE)
            else:
                pause_s = rec.pause_s
                for seat in (rec.joined() if rec.is_host else [rec.seats[rec.host_peer]]):
                    silent_s, down = current - seat.last_heard, self._link.peer_state(seat.peer) is PeerState.DOWN
                    seat.paused_at = (seat.paused_at if seat.paused_at is not None else current) if (down or silent_s >= pause_s) else None
                    if silent_s >= 2.0 * pause_s or (down and seat.paused_at is not None and current - seat.paused_at >= 2.0 * pause_s):
                        self._deny_seat(rec, seat, current, wall_now, EndReason.HOST_LOST)
                if rec.state is GatheringState.OPEN:
                    joined = rec.joined()
                    self._set_paused(rec, paused=(bool(joined) and all(s.paused_at is not None for s in joined)), now=current)
                if rec.state is GatheringState.OPEN and rec.kind is GatheringKind.PLAY and not rec.paused and current - rec.last_activity_at >= self._limits.idle_s:
                    self._close_rec(rec, EndReason.IDLE_TIMEOUT, current, wall_now, notify_peers=True)
                elif rec.state is GatheringState.OPEN and current - rec.last_hb_sent >= rec.hb_s:
                    rec.last_hb_sent = current
                    for seat in (rec.joined() if rec.is_host else ([rec.seats[rec.host_peer]] if rec.confirmed or not rec.paused else [])):
                        self._send_event(rec, seat, EventKind.HEARTBEAT, {}, reliable=False)
        any_out = False
        for seat in rec.seats.values():
            for key, item in list(seat.outbox.items()):
                if current >= item.expires_at:
                    seat.outbox.pop(key, None)
                elif current - item.last_sent >= self._limits.retry_s and self._link.peer_state(seat.peer) is PeerState.UP:
                    item.last_sent = current
                    if item.event.kind is EventKind.INVITE:
                        item.event = Event(item.event.version, item.event.event_id, item.event.sender, item.event.seq, item.event.gathering_id, item.event.kind, {**item.event.payload, "remaining_s": round(item.expires_at - current, 3)})
                    self._safe_send(seat.peer, item.event.to_wire())
            any_out = any_out or bool(seat.outbox)
        if rec.state is GatheringState.CLOSED and not any_out:
            for seat in rec.seats.values():
                seat.rx.buffer.clear()
                seat.rx.seen_ids.clear()
            rec.applied_event_ids.clear()

    def _prune(self, current: float) -> None:
        cutoff = current - self._limits.ring_window_s
        for peer in list(self._ring_times):
            while self._ring_times[peer] and self._ring_times[peer][0] <= cutoff:
                self._ring_times[peer].popleft()
            if not self._ring_times[peer]:
                self._ring_times.pop(peer, None)
        for peer in [p for p, u in self._decline_until.items() if current >= u]:
            self._decline_until.pop(peer, None)
        closed = sorted(((k, r.closed_at or 0.0) for k, r in self._records.items() if r.state is GatheringState.CLOSED), key=lambda kv: kv[1])
        for k, closed_at in closed:
            if current - closed_at >= self._limits.closed_retention_s:
                self._records.pop(k, None)
        for k, _ in closed[: max(0, len(closed) - self._limits.max_closed_records)]:
            self._records.pop(k, None)
    def tick(self, now: float | None = None) -> None:
        current, wall_now = (self._clock() if now is None else now), self._wall_clock()
        for rec in list(self._records.values()):
            try:
                self._tick_record(rec, current, wall_now)
            except Exception as exc:  # noqa: BLE001 - one broken gathering must not block others
                log.warning("gathering tick failed: err=%s", type(exc).__name__)
        self._prune(current)
    def on_message(self, peer: PeerId, message: Mapping[str, Any], age_s: float | None = None) -> None:
        try:
            self._on_message_inner(peer, message, age_s)
        except Exception as exc:  # noqa: BLE001 - malformed wire data must never raise out of on_message
            log.warning("gathering message dropped: peer=%s err=%s", _clean_log(peer), type(exc).__name__)
    def _on_message_inner(self, peer: PeerId, message: Mapping[str, Any], age_s: float | None) -> None:
        if _scan_json(message, max_depth=self._limits.max_frame_depth, max_bytes=self._limits.max_frame_bytes, clone=False) is None:
            return
        event = Event.from_wire(message, max_label_chars=self._limits.max_label_chars)
        contact = self._contacts.get(peer) if event is not None else None
        if event is None or contact is None or contact.household_id != event.sender:
            return
        now, wall_now = self._clock(), self._wall_clock()
        if event.kind is EventKind.ACK:
            if isinstance(ack_id := event.payload.get("ack_id"), str):
                for ref in (Ref(self.peer_id, event.gathering_id), Ref(peer, event.gathering_id)):
                    if (r := self._records.get(ref)) is not None and (seat := r.seats.get(peer)) is not None:
                        if (it := seat.outbox.pop(ack_id, None)) is not None and it.event.kind is EventKind.INVITE:
                            self._move_seat(r, seat, SeatState.RINGING, now, wall_now)
                        elif r.state is GatheringState.CLOSED and r.is_host and ack_id in seat.invite_ids and now < seat.deadline:
                            seat.invite_ids.clear()
                            self._send_event(r, seat, EventKind.CLOSE, {"reason": (r.end_reason or EndReason.ENDED).value}, expires_at=min(now + self._limits.host_pause_s, seat.deadline))
                        break
            return
        if event.kind is EventKind.INVITE:
            self._handle_invite(peer, contact, event, now, wall_now, age_s)
            return
        rec = self._records.get(Ref(self.peer_id, event.gathering_id))
        if rec is None or peer not in rec.seats:
            rec = self._records.get(Ref(peer, event.gathering_id))
        seat = rec.seats.get(peer) if rec is not None else None
        if rec is None or seat is None:
            if event.kind is EventKind.ACCEPT:
                self._tell_gone(peer, contact, event.gathering_id, now, wall_now)
            return
        if rec.state is GatheringState.CLOSED or seat.state is SeatState.GONE:
            if event.kind is not EventKind.HEARTBEAT:
                self._ack(peer, rec.id, event)
            if event.kind is EventKind.ACCEPT:
                self._tell_gone(peer, contact, rec.id, now, wall_now)
            elif event.kind in _WAKE_CLOSED_KINDS:
                self._send_ctl(peer, rec.id, EventKind.CLOSE, {"reason": EndReason.ENDED.value})
            return
        if event.kind is EventKind.HEARTBEAT:
            if rec.state is GatheringState.OPEN and seat.state is SeatState.JOINED:
                seat.last_heard, seat.paused_at = now, None
                if rec.paused and self._link.peer_state(peer) is PeerState.UP and (not rec.is_host or all(s.paused_at is None for s in rec.joined())):
                    self._set_paused(rec, paused=False, now=now)
            return
        stream = seat.rx
        if event.seq > stream.next_seq:
            if event.seq - stream.next_seq > self._limits.max_seq_gap or len(stream.buffer) >= self._limits.max_seq_gap:
                return
            self._ack(peer, rec.id, event)
            if (not rec.is_host and peer == rec.host_peer and event.kind is EventKind.CLOSE) or (rec.is_host and seat.state in (SeatState.INVITED, SeatState.RINGING) and event.kind in _TERMINAL_KINDS):
                self._safe_apply(rec, seat, contact, event, now, wall_now)
            elif event.event_id not in stream.seen_ids and event.seq not in stream.buffer:
                stream.buffer[event.seq] = event
                _remember(stream.seen_ids, event.event_id, self._limits.max_seen_ids)
            return
        self._ack(peer, rec.id, event)
        if event.kind is EventKind.CLOSE and not rec.is_host and peer == rec.host_peer:
            self._safe_apply(rec, seat, contact, event, now, wall_now)
            return
        if event.event_id in stream.seen_ids or event.seq < stream.next_seq:
            return
        stream.next_seq += 1
        _remember(stream.seen_ids, event.event_id, self._limits.max_seen_ids)
        self._safe_apply(rec, seat, contact, event, now, wall_now)
        while stream.next_seq in stream.buffer:
            queued = stream.buffer.pop(stream.next_seq)
            stream.next_seq += 1
            self._safe_apply(rec, seat, contact, queued, now, wall_now)
    def _tell_gone(self, peer: PeerId, contact: Contact, gid: GatheringId, now: float, wall_now: datetime) -> None:
        """An answer to a call that is over gets a ``close``: only for a contact that could call at this moment, and not again and again."""
        if any(may(contact, GatheringKind(k.value), self.room, wall_now, is_child=self._is_child_context()) for k in contact.rights) and now >= self._gone_told.get(peer, -math.inf):
            self._gone_told[peer] = now + self._limits.retry_s / 2.0
            self._send_ctl(peer, gid, EventKind.CLOSE, {"reason": EndReason.ENDED.value})
    def _safe_apply(self, rec: _Record, seat: Seat, contact: Contact, event: Event, now: float, wall_now: datetime) -> None:
        try:
            self._apply_event(rec, seat, contact, event, now, wall_now)
        except Exception as exc:  # noqa: BLE001 - isolate failures so later events still apply
            log.warning("gathering apply failed: kind=%s err=%s", event.kind.value, type(exc).__name__)
    def _make_guest_rec(self, ref: Ref, kind: GatheringKind, peer: PeerId, event: Event, label: str, now: float, deadline: float, gstate: GatheringState, sstate: SeatState, end_reason: EndReason | None = None) -> _Record:
        rec = _Record(ref, kind, event.sender, False, gstate, Member(self.household_id, self.room, "pending"), label, self._limits.max_s, self._limits.host_pause_s, self._default_hb_s(), now, deadline, now, closed_at=now if gstate is GatheringState.CLOSED else None, end_reason=end_reason, has_local_label=False)
        rec.seats[peer] = Seat(peer, event.sender, sstate, deadline, now, rx=_RxStream(next_seq=event.seq + 1, seen_ids=OrderedDict([(event.event_id, None)])))
        self._records[ref] = rec
        return rec
    def _handle_invite(self, peer: PeerId, contact: Contact, event: Event, now: float, wall_now: datetime, age_s: float | None) -> None:
        try:
            kind = GatheringKind(event.payload["kind"]) if isinstance(event.payload.get("kind"), str) else None
        except ValueError:
            return
        rem = _num(event.payload.get("remaining_s"))
        if age_s is not None:
            # A clock that is a little ahead gives an age just below zero: that is a new message, not an invalid one.
            checked_age = 0.0 if isinstance(age_s, (int, float)) and not isinstance(age_s, bool) and -math.inf < age_s < 0 else _num(age_s, allow_zero=True)
            if checked_age is None or rem is None or (rem := rem - checked_age) <= 0:
                log.info("gathering invitation not rung: the link says it is too old")
                return
        if kind is None or rem is None or not may(contact, kind, self.room, wall_now, is_child=self._is_child_context()):
            return
        ref = Ref(peer, event.gathering_id)
        if (existing := self._records.get(ref)) is not None:
            if (seat := existing.seats.get(peer)) is not None and event.event_id in seat.rx.seen_ids:
                self._ack(peer, existing.id, event)
            return
        label = _clean_short(event.payload.get("label"), limit=self._limits.max_label_chars)
        if label is None or now < self._decline_until.get(peer, -math.inf) or any(r.host_peer == peer and r.state is GatheringState.RINGING for r in self._records.values()):
            return
        dq = self._ring_times.setdefault(peer, deque())
        while dq and dq[0] <= now - self._limits.ring_window_s:
            dq.popleft()
        if len(dq) >= self._limits.max_rings_per_window or sum(1 for r in self._records.values() if r.state is not GatheringState.CLOSED) >= self._limits.max_open_records:
            return
        if kind is GatheringKind.CALL:
            for other in list(self._records.values()):
                if other.is_host and other.kind is GatheringKind.CALL and (oseat := other.seats.get(peer)) is not None and oseat.state is SeatState.RINGING and now < oseat.deadline:
                    dq.append(now)
                    if (str(self.household_id), str(self.peer_id)) < (str(event.sender), str(peer)):
                        stub = self._make_guest_rec(ref, kind, peer, event, label, now, now, GatheringState.CLOSED, SeatState.GONE, EndReason.ENDED)
                        self._ack(peer, stub.id, event)
                        self._send_ctl(peer, stub.id, EventKind.CLOSE, {"reason": EndReason.ENDED.value})
                        return
                    self._close_rec(other, EndReason.ENDED, now, wall_now, notify_peers=True, wire_reason=EndReason.ENDED)
                    break
        dq.append(now)
        rec = self._make_guest_rec(ref, kind, peer, event, label, now, now + min(self._limits.ring_s, rem), GatheringState.RINGING, SeatState.RINGING)
        if contact.for_child or self._is_child_context():
            self._record_audit(rec, start=(contact, label), wall_now=wall_now)
        self._ack(peer, rec.id, event)
        self._safe_cb("on_incoming", self._on_incoming, self._view(rec))

    def _apply_event(self, rec: _Record, seat: Seat, contact: Contact, event: Event, now: float, wall_now: datetime) -> None:
        if event.event_id in rec.applied_event_ids or rec.state is GatheringState.CLOSED or seat.state is SeatState.GONE:
            return
        _remember(rec.applied_event_ids, event.event_id, self._limits.max_seen_ids)
        child_ctx = self._is_child_context(rec.local_member.label if rec.has_local_label else None)
        if event.kind not in _BYPASS_MAY_KINDS and not may(contact, rec.kind, self.room, wall_now, is_child=child_ctx, household_id=seat.household_id):
            self._deny_seat(rec, seat, now, wall_now)
            return
        if not rec.is_host and rec.state is GatheringState.RINGING and event.kind is not EventKind.CLOSE:
            return
        if seat.state is SeatState.JOINED:
            seat.last_heard, seat.paused_at = now, None
        match event.kind:
            case EventKind.ACCEPT:
                if not rec.is_host or rec.state not in (GatheringState.INVITED, GatheringState.OPEN):
                    return
                if seat.state not in (SeatState.INVITED, SeatState.RINGING) or now >= seat.deadline or len(rec.joined()) + 1 >= self._limits.max_members:
                    self._deny_seat(rec, seat, now, wall_now, EndReason.RING_TIMEOUT if now >= seat.deadline else EndReason.ENDED)
                    return
                member = Member.from_wire(event.payload.get("member"), max_label_chars=self._limits.max_label_chars)
                g_max, g_pause, g_hb = _num(event.payload.get("max_s", rec.max_s)), _num(event.payload.get("pause_s", rec.pause_s)), _num(event.payload.get("hb_s", rec.hb_s))
                if member is None or g_max is None or g_pause is None or g_hb is None or g_hb >= (g_pause := min(g_pause, self._longest_pause())) or member.household_id != event.sender or (event.sender == self.household_id and member.place == self.room) or (contact.room is not None and member.place != contact.room):
                    self._deny_seat(rec, seat, now, wall_now)
                    return
                rec.max_s, rec.pause_s, rec.hb_s = min(rec.max_s, g_max), max(rec.pause_s, g_pause), max(rec.hb_s, g_hb)
                self._move_seat(rec, seat, SeatState.JOINED, now, wall_now, member=Member(member.household_id, member.place, member.label, untrusted=True))
            case EventKind.DECLINE:
                if rec.is_host and seat.state in (SeatState.INVITED, SeatState.RINGING):
                    self._move_seat(rec, seat, SeatState.GONE, now, wall_now, clear_invites=True, close_reason=EndReason.DECLINED)
            case EventKind.MEMBER_JOINED:
                if rec.is_host or rec.state is not GatheringState.OPEN:
                    return
                if (h_max := _num(event.payload.get("max_s"))) is not None:
                    rec.max_s = min(rec.max_s, h_max)
                if (h_pause := _num(event.payload.get("pause_s"))) is not None:
                    rec.pause_s = max(rec.pause_s, min(h_pause, self._longest_pause()))
                if (h_hb := _num(event.payload.get("hb_s"))) is not None and h_hb < rec.pause_s:
                    rec.hb_s = max(rec.hb_s, h_hb)
                rec.confirmed, outside = True, rec.host != self.household_id
                ok = lambda m: m is not None and not (outside and m.household_id == self.household_id and m.key != rec.local_member.key)
                if isinstance(raw_members := event.payload.get("members"), list):
                    for item in raw_members:
                        if len(rec.remote_members) < self._limits.max_members and ok(p := Member.from_wire(item, max_label_chars=self._limits.max_label_chars)):
                            assert p is not None
                            rec.remote_members[p.key] = p
                if ok(member := Member.from_wire(event.payload.get("member"), max_label_chars=self._limits.max_label_chars)):
                    assert member is not None
                    rec.remote_members[member.key], rec.last_activity_at = member, now
                    self._safe_cb("on_member_joined", self._on_member_joined, rec.ref, member)
            case EventKind.MEMBER_LEFT:
                if rec.is_host or rec.state is not GatheringState.OPEN:
                    return
                leaving = Member.from_wire(event.payload.get("member"), max_label_chars=self._limits.max_label_chars)
                if leaving is not None and leaving.key != rec.local_member.key and not (rec.host != self.household_id and leaving.household_id == self.household_id):
                    rec.remote_members.pop(leaving.key, None)
                    rec.last_activity_at = now
                    self._safe_cb("on_member_left", self._on_member_left, rec.ref, leaving)
            case EventKind.TURN:
                member, raw_text = seat.member, event.payload.get("text")
                if rec.is_host and rec.state is GatheringState.OPEN and seat.state is SeatState.JOINED and member is not None and member.household_id == event.sender and isinstance(raw_text, str) and len(raw_text) <= self._limits.max_turn_chars and (clean := _clean_text(raw_text, limit=self._limits.max_turn_chars)) is not None:
                    rec.last_activity_at = now
                    self._safe_cb("on_turn", self._on_turn, rec.ref, RemoteTurn(member.household_id, member.place, member.label, clean, event.event_id))
            case EventKind.STATE:
                ver = event.payload.get("state_version")
                if not rec.is_host and rec.state is GatheringState.OPEN and not isinstance(ver, bool) and isinstance(ver, int) and ver > rec.state_version and (cleaned := _scan_json(event.payload.get("state"), max_depth=self._limits.max_frame_depth, max_bytes=self._limits.max_state_bytes, clone=True)) is not None:
                    rec.state_version, rec.public_state, rec.last_activity_at = ver, cleaned, now
                    if rec.paused and self._link.peer_state(rec.host_peer) is PeerState.UP:
                        self._set_paused(rec, paused=False, now=now)
                    self._safe_cb("on_state", self._on_state, rec.ref, RemoteState(rec.host, copy.deepcopy(cleaned), ver))
            case EventKind.SOUND:
                if not rec.is_host and rec.state is GatheringState.OPEN and rec.kind is GatheringKind.CALL and rec.confirmed and (clean_sound := _clean_sound_ref(event.payload.get("sound"), limit=self._limits.max_sound_chars)) is not None:
                    rec.sound, rec.last_activity_at = clean_sound, now
                    self._safe_cb("on_sound", self._on_sound, rec.ref, RemoteSound(rec.host, clean_sound))
            case EventKind.LEAVE | EventKind.STOP | EventKind.CLOSE:
                if rec.is_host and seat.state in (SeatState.INVITED, SeatState.RINGING):
                    self._move_seat(rec, seat, SeatState.GONE, now, wall_now, clear_invites=True, close_reason=EndReason.DECLINED)
                elif rec.is_host and event.kind is EventKind.STOP and rec.kind is GatheringKind.PLAY:
                    self._close_rec(rec, EndReason.STOPPED, now, wall_now, notify_peers=True)
                elif rec.is_host:
                    self._move_seat(rec, seat, SeatState.GONE, now, wall_now, clear_invites=True, close_reason=EndReason.LEFT)
                elif event.kind is EventKind.CLOSE:
                    try:
                        reason = EndReason(event.payload["reason"]) if isinstance(event.payload.get("reason"), str) else EndReason.ENDED
                    except ValueError:
                        reason = EndReason.ENDED
                    self._close_rec(rec, reason, now, wall_now, notify_peers=False)
            case EventKind.INVITE | EventKind.ACK | EventKind.HEARTBEAT:
                return
            case _ as unreachable:
                assert_never(unreachable)
