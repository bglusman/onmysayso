"""MatrixRTC (Element Call) data rules, pure: membership event shapes, state keys, who is in a call, and which LiveKit
identity belongs to which Matrix account. Sources, all read 2026-12-17: matrix-js-sdk ``MembershipManager`` (legacy state
event shape and key), ``membershipData/rtc.ts`` (sticky shape), lk-jwt-service ``helper.rs`` (identity hash) and ``requests.rs``.

Trust: a participant's LiveKit identity from lk-jwt-service is a HASH, not the Matrix id. The account behind it is learned
only from the room's membership state events, whose ``sender`` the homeserver authenticates (state keys that embed a user
id are checked against the sender). A display name is never read; an identity that no membership explains is unknown.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

CALL_MEMBER = "org.matrix.msc3401.call.member"  # legacy state event (Element Call "legacy" and "compatibility" modes)
STICKY_MEMBER = "m.rtc.member"  # sticky event (Element Call "2.0" mode); not part of room state
ENCRYPTION = "m.room.encryption"
POWER_LEVELS = "m.room.power_levels"
SLOT_ID = "m.call#ROOM"  # the room-wide call slot; lk-jwt-service maps it to its stable spelling
APPLICATION = "m.call"
MAX_STICKY_MS = 3_600_000  # homeservers cap sticky duration (matrix-js-sdk MAX_STICKY_DURATION_MS)


def member_id(user_id: str, device_id: str) -> str:
    """The member id this agent presents to lk-jwt-service (Element Call's session events use user:device)."""
    return f"{user_id}:{device_id}"


def state_key(user_id: str, device_id: str) -> str:
    # Prefixed with "_" because auth rules reject state keys starting with "@" unless they are exactly the sender's id.
    return f"_{user_id}_{device_id}_{APPLICATION}"


def _hash(parts: list[str]) -> str:
    """sha256 over the compact JSON array of the strings (serde_json: no spaces, non-ASCII kept), unpadded base64."""
    data = json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    return base64.b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def livekit_identities(user_id: str, device_id: str, mid: str) -> frozenset[str]:
    """Every LiveKit identity lk-jwt-service may have given this membership: the current hash of (user, member id), the
    legacy hash of (user, device, member id), and the pre-hash plain ``user:device`` form of older deployments."""
    return frozenset({_hash([user_id, mid]), _hash([user_id, device_id, mid]), member_id(user_id, device_id)})


@dataclass(frozen=True)
class Member:
    user_id: str  # the event's authenticated sender
    device_id: str
    mid: str

    @property
    def identities(self) -> frozenset[str]:
        return livekit_identities(self.user_id, self.device_id, self.mid)


def parse_members(state: Iterable[Mapping[str, Any]], now_ms: int, *, default_ttl_ms: int | None = None) -> list[Member]:
    """Active legacy call members from a room's state events: a non-empty ``org.matrix.msc3401.call.member`` event for the
    ``m.call`` application from an account that is currently joined to the room (a left, kicked or banned account is gone at
    once), and not expired. ``expires`` is OPTIONAL in matrix-js-sdk's ``SessionMembershipData``
    (src/matrixrtc/membershipData/session.ts, read 2026-12-17): an event that states none (or null) is live while its sender is
    joined (``default_ttl_ms`` is unused and kept for callers); a stated value counts from the timestamp. A stated value that is not a finite non-negative number
    (inf, NaN, negative, bool, text) is expired, never endless. A left member's content is empty. Malformed events are
    skipped, never trusted."""
    events = list(state)
    joined = {ev.get("state_key") for ev in events if ev.get("type") == "m.room.member"
              and isinstance(ev.get("content"), dict) and ev["content"].get("membership") == "join"}
    out: list[Member] = []
    for ev in events:
        c = ev.get("content")
        if ev.get("type") != CALL_MEMBER or not isinstance(c, dict) or c.get("application") != APPLICATION:
            continue
        sender, device = ev.get("sender"), c.get("device_id")
        if not isinstance(sender, str) or sender not in joined or not isinstance(device, str) or not device:
            continue
        ts, expires = ev.get("origin_server_ts"), c.get("expires")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            continue
        if expires is not None:  # stated: it counts from the event's timestamp and must be a usable number
            if isinstance(expires, bool) or not isinstance(expires, (int, float)):
                continue
            try:
                if not math.isfinite(ts) or not math.isfinite(expires) or expires < 0 or ts + expires < now_ms:
                    continue
            except OverflowError:  # an integer too large for a float: not a real timestamp
                continue
        else:
            # None stated (matrix-js-sdk types it optional): a state event is the LATEST from its device by construction (one
            # per state key), so while its sender is joined it is that device's current membership, however old it is.
            try:
                if not math.isfinite(ts):
                    continue
            except OverflowError:
                continue
        mid = c.get("membershipID")
        out.append(Member(sender, device, mid if isinstance(mid, str) and mid else member_id(sender, device)))
    return out


def identity_index(members: Iterable[Member]) -> dict[str, str]:
    """LiveKit identity -> Matrix user id, for identities that name exactly ONE sender. The hashed forms include the sender, so
    one account cannot produce another's; the plain ``user:device`` form of older deployments is only a string join and can
    collide across accounts ("@x:srv" + device "8448:D" and "@x:srv:8448" + device "D"). An identity claimed by two senders
    belongs to neither (unknown, restricted)."""
    senders: dict[str, set[str]] = {}
    for m in members:
        for ident in m.identities:
            senders.setdefault(ident, set()).add(m.user_id)
    return {ident: next(iter(users)) for ident, users in senders.items() if len(users) == 1}


def others(members: Iterable[Member], user_id: str, device_id: str) -> list[Member]:
    return [m for m in members if (m.user_id, m.device_id) != (user_id, device_id)]


def is_encrypted(state: Iterable[Mapping[str, Any]]) -> bool:
    return any(ev.get("type") == ENCRYPTION for ev in state)


def _creators(state: Iterable[Mapping[str, Any]]) -> set[str]:
    """Creators of a room version 12 (or later) room: the create event's sender and ``additional_creators``; empty before v12."""
    create = next((ev for ev in state if ev.get("type") == "m.room.create" and ev.get("state_key") == ""), None)
    content = create.get("content") if create else None
    version = content.get("room_version") if isinstance(content, dict) else None
    if not isinstance(content, dict) or not isinstance(version, str) or not re.fullmatch(r"[0-9]+", version) or int(version) < 12:
        return set()
    extra = content.get("additional_creators")
    sender = create.get("sender") if create else None
    return {x for x in [sender, *(extra if isinstance(extra, list) else [])] if isinstance(x, str)}


def can_send_state(state: Iterable[Mapping[str, Any]], user_id: str, event_type: str = CALL_MEMBER) -> bool:
    """Whether the room's power levels let ``user_id`` send this state event type."""
    if user_id in _creators(state):
        return True  # room version 12: creators have infinite power and need no power-levels entry
    pl = next((ev.get("content") for ev in state if ev.get("type") == POWER_LEVELS and ev.get("state_key") == ""), None)
    if not isinstance(pl, dict):
        return False  # no power-levels event: we cannot tell, so do not claim we can
    raw_users, raw_events = pl.get("users"), pl.get("events")
    users = raw_users if isinstance(raw_users, dict) else {}
    events = raw_events if isinstance(raw_events, dict) else {}
    mine = users.get(user_id, pl.get("users_default", 0))
    needed = events.get(event_type, pl.get("state_default", 50))
    return isinstance(mine, int) and isinstance(needed, int) and mine >= needed


def legacy_content(user_id: str, device_id: str, transports: list[dict[str, Any]], *, expires_ms: int,
                   created_ts: int | None = None) -> dict[str, Any]:
    """The legacy ``org.matrix.msc3401.call.member`` content, as matrix-js-sdk writes it (``call_id`` stays "" for the
    room-wide call)."""
    content: dict[str, Any] = {
        "application": APPLICATION, "call_id": "", "scope": "m.room", "device_id": device_id,
        "membershipID": member_id(user_id, device_id), "expires": expires_ms, "m.call.intent": "audio",
        "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"},
        "foci_preferred": [{**t, "type": "livekit"} for t in transports],
    }
    if created_ts is not None:
        content["created_ts"] = created_ts
    return content


def sticky_content(user_id: str, device_id: str, transports: list[dict[str, Any]]) -> dict[str, Any]:
    """The sticky ``m.rtc.member`` content (matrix-js-sdk ``RtcMembershipData``). NOT verified against a live
    homeserver: the legacy form is the default for that reason."""
    return {
        "slot_id": SLOT_ID, "application": {"type": APPLICATION},
        "member": {"user_id": user_id, "device_id": device_id, "id": member_id(user_id, device_id), "membership": "join"},
        "transports": {"published": transports, "can_subscribe": []},
        "msc4354_sticky_key": member_id(user_id, device_id),  # the sticky key is the member id
    }
