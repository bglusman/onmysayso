"""Tests for household.gathering: rules 1-12, round-3 Seat/Ref invariants, mut3 gaps, Questions proof, and stress tests."""

from __future__ import annotations

import json
import logging
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

CORE_PY = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (CORE_PY, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gathering_questions import QuestionsGuestView, QuestionsHostAdapter, gathering_key  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.gathering import (  # noqa: E402
    PROTOCOL_VERSION,
    AuditEntry,
    Contact,
    ContactList,
    ContactRight,
    EndReason,
    GatheringId,
    GatheringKind,
    GatheringService,
    GatheringState,
    GatheringView,
    HouseholdId,
    Limits,
    LocalLink,
    LossyLink,
    PeerId,
    PeerState,
    Ref,
    RemoteSound,
    RemoteState,
    RemoteTurn,
    SeatState,
    may,
)
from household.questions import Questions  # noqa: E402


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class FakeWall:
    def __init__(self, dt: datetime = datetime(2026, 12, 30, 12, 0)) -> None:
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt

    def advance(self, **kw: float) -> datetime:
        self.dt += timedelta(**kw)
        return self.dt


def fake_judge(previous: str, reply: str, claim: str | None = None, ruling: str | None = None) -> str:
    del previous, claim, ruling
    text = reply.strip()
    if "banana" in text.lower():
        return "non sequitur"
    return "ok" if text.endswith("?") else "statement"


def _raw(sender: str, seq: int, gid: str, kind: str, payload: dict[str, Any], eid: str | None = None) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "event_id": eid or f"ev-{sender}-{gid}-{kind}-{seq}",
        "sender": sender,
        "seq": seq,
        "gathering_id": gid,
        "kind": kind,
        "payload": payload,
    }


def _mem(hh: str, label: str = "Caller One", place: str = "den") -> dict[str, Any]:
    return {"household_id": hh, "place": place, "label": label}


def _drain(clk: FakeClock, link: LossyLink, services: list[GatheringService], *, steps: int = 20, step_s: float = 0.5) -> None:
    for _ in range(steps):
        clk.advance(step_s)
        link.pump(clk())
        for svc in services:
            svc.tick(clk())
        link.pump(clk())


def _make_pair_local(
    *, clock: FakeClock | None = None, wall: FakeWall | None = None, limits: Limits | None = None,
) -> tuple[LocalLink, GatheringService, GatheringService, QuestionsHostAdapter, QuestionsGuestView, Questions]:
    clk, w, lim, link = clock or FakeClock(), wall or FakeWall(), limits or Limits(), LocalLink()
    home, p_a, p_b = HouseholdId("home"), PeerId("home:room-a"), PeerId("home:room-b")
    ep_a, ep_b = link.endpoint(p_a), link.endpoint(p_b)
    q, guest_view = Questions(clock=clk), QuestionsGuestView()
    host_adapter: QuestionsHostAdapter
    both = frozenset({ContactRight.PLAY, ContactRight.CALL})
    svc_a = GatheringService(
        household_id=home, peer_id=p_a, room="room-a", link=ep_a,
        contacts=ContactList([Contact(p_b, home, both)]), limits=lim, clock=clk, wall_clock=w,
        on_member_joined=lambda ref, m: host_adapter.on_member_joined(ref, m),
        on_turn=lambda ref, t: host_adapter.on_turn(ref, t),
        on_closed=lambda ref, r: host_adapter.on_closed(ref, r),
    )
    host_adapter = QuestionsHostAdapter(svc_a, q, fake_judge)
    svc_b = GatheringService(
        household_id=home, peer_id=p_b, room="room-b", link=ep_b,
        contacts=ContactList([Contact(p_a, home, both)]), limits=lim, clock=clk, wall_clock=w,
        on_member_joined=guest_view.on_member_joined,
        on_state=guest_view.on_state,
        on_pause=guest_view.on_pause,
        on_closed=guest_view.on_closed,
    )
    ep_a.bind(svc_a.on_message)
    ep_b.bind(svc_b.on_message)
    return link, svc_a, svc_b, host_adapter, guest_view, q


def _make_pair_lossy(
    *, seed: int = 1, drop_prob: float = 0.2, dup_prob: float = 0.2, max_delay_s: float = 1.5, limits: Limits | None = None,
) -> tuple[FakeClock, LossyLink, GatheringService, GatheringService, QuestionsHostAdapter, QuestionsGuestView, Questions]:
    clk, w = FakeClock(), FakeWall()
    lim = limits or Limits(ring_s=45.0, idle_s=300.0, max_s=3600.0, host_pause_s=30.0, retry_s=1.0)
    link = LossyLink(seed=seed, clock=clk, drop_prob=drop_prob, dup_prob=dup_prob, max_delay_s=max_delay_s)
    hh_a, hh_b = HouseholdId("north-home"), HouseholdId("south-home")
    p_a, p_b = PeerId("north-home"), PeerId("south-home")
    ep_a, ep_b = link.endpoint(p_a), link.endpoint(p_b)
    q, guest_view = Questions(clock=clk), QuestionsGuestView()
    both = frozenset({ContactRight.PLAY, ContactRight.CALL})
    host_adapter: QuestionsHostAdapter
    svc_a = GatheringService(
        household_id=hh_a, peer_id=p_a, room="room-a", link=ep_a,
        contacts=ContactList([Contact(p_b, hh_b, both)]), limits=lim, clock=clk, wall_clock=w,
        on_member_joined=lambda ref, m: host_adapter.on_member_joined(ref, m),
        on_turn=lambda ref, t: host_adapter.on_turn(ref, t),
        on_closed=lambda ref, r: host_adapter.on_closed(ref, r),
    )
    host_adapter = QuestionsHostAdapter(svc_a, q, fake_judge)
    svc_b = GatheringService(
        household_id=hh_b, peer_id=p_b, room="room-b", link=ep_b,
        contacts=ContactList([Contact(p_a, hh_a, both)]), limits=lim, clock=clk, wall_clock=w,
        on_member_joined=guest_view.on_member_joined,
        on_state=guest_view.on_state,
        on_pause=guest_view.on_pause,
        on_closed=guest_view.on_closed,
    )
    ep_a.bind(svc_a.on_message)
    ep_b.bind(svc_b.on_message)
    return clk, link, svc_a, svc_b, host_adapter, guest_view, q


# --- Rule 1: Rights re-checked everywhere, set_contacts, neutral close, ending soon ---

def test_rule1_rights_rechecked_set_contacts_and_ending_soon() -> None:
    clk, wall = FakeClock(), FakeWall(datetime(2026, 12, 30, 20, 50))
    link = LossyLink(seed=1, clock=clk)
    hh_a, hh_b = HouseholdId("alder"), HouseholdId("birch")
    pa, pb = PeerId("alder"), PeerId("birch")
    warnings_b: list[tuple[Ref, int]] = []
    wire_from_b: list[dict[str, Any]] = []
    wire_from_a: list[dict[str, Any]] = []
    orig_send = link._send

    def spy_send(src: PeerId, dst: PeerId, msg: Any) -> None:
        (wire_from_a if src == pa else wire_from_b).append(dict(msg))
        orig_send(src, dst, msg)

    link._send = spy_send  # type: ignore[method-assign]
    c_hours = Contact(pa, hh_a, frozenset({ContactRight.CALL}), hours=(8, 21), until=date(2026, 12, 30), for_child=True, approved_by="Adult One")
    a = GatheringService(household_id=hh_a, peer_id=pa, room="hall", link=link.endpoint(pa), contacts=ContactList([Contact(pb, hh_b, frozenset({ContactRight.CALL}))]), clock=clk, wall_clock=wall)
    b = GatheringService(household_id=hh_b, peer_id=pb, room="child-room", link=link.endpoint(pb), contacts=ContactList([c_hours]), clock=clk, wall_clock=wall, on_ending_soon=lambda r, s: warnings_b.append((r, s)))
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.answer(ref, label="Child One") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)

    wall.dt = datetime(2026, 12, 30, 20, 54, 59)
    b.tick()
    assert warnings_b == []
    wall.dt = datetime(2026, 12, 30, 20, 55, 0)
    b.tick()
    assert warnings_b == [(ref, 300)]
    wall.dt = datetime(2026, 12, 30, 20, 59, 0)
    b.tick()
    assert warnings_b == [(ref, 300), (ref, 60)]
    # At 21:00:00: event-time check refuses turn immediately even before tick().
    wall.dt = datetime(2026, 12, 30, 21, 0, 0)
    b.on_message(pa, _raw("alder", 99, str(ref.id), "state", {"state_version": 99, "state": {"x": 1}}))
    _drain(clk, link, [a, b], steps=4, step_s=0.2)
    assert b.get(ref).state is GatheringState.CLOSED and b.get(ref).end_reason is EndReason.ENDED  # type: ignore[union-attr]
    assert a.get(ref).state is GatheringState.CLOSED  # type: ignore[union-attr]
    assert any(m["kind"] == "leave" for m in wire_from_b)

    wall.dt = datetime(2026, 12, 30, 20, 59, 0)
    ref2 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    wall.dt = datetime(2026, 12, 30, 21, 1, 0)
    assert b.answer(ref2, label="Child One") is False
    assert b.get(ref2).end_reason is EndReason.ENDED  # type: ignore[union-attr]

    wall.dt = datetime(2026, 12, 30, 12, 0, 0)
    ref3 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.answer(ref3, label="Child One") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    wire_from_a.clear()
    a.set_contacts(ContactList())
    assert a.get(ref3).state is GatheringState.CLOSED and a.get(ref3).end_reason is EndReason.ENDED  # type: ignore[union-attr]
    assert a.set_sound(ref3, "bus://after") is False
    assert [m["kind"] for m in wire_from_a] == ["close"]
    assert wire_from_a[0]["payload"] == {"reason": "ended"}
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.get(ref3).state is GatheringState.CLOSED  # type: ignore[union-attr]

    child_svc = GatheringService(
        household_id=hh_a, peer_id=PeerId("alder:child"), room="child-room", link=link.endpoint(PeerId("alder:child")),
        contacts=ContactList([Contact(pb, hh_b, frozenset({ContactRight.PLAY}), for_child=True, approved_by=None)]),
        clock=clk, wall_clock=wall, is_child=True,
    )
    with pytest.raises(PermissionError):
        child_svc.invite(peers=[pb], kind=GatheringKind.CALL, label="Child One")
    assert may(None, GatheringKind.CALL, "hall", wall.dt) is False
    assert may(c_hours, GatheringKind.CALL, "child-room", datetime(2026, 12, 30, 12, 0), household_id=HouseholdId("other")) is False


# --- Rule 2: Nothing flows before answer; sound only in calls after accept confirmed ---

def test_rule2_nothing_flows_before_answer_and_no_sound_in_play() -> None:
    _link, svc_a, _svc_b, _ha, _gv, _q = _make_pair_local()
    with pytest.raises(ValueError):
        svc_a.invite(peers=[PeerId("home:room-b")], kind=GatheringKind.PLAY, label="Host One", sound="bus://no")

    incoming: list[GatheringView] = []
    pre_answer: list[str] = []
    p_a, p_b = PeerId("alder"), PeerId("birch")
    ep_b = LocalLink().endpoint(p_b)
    rx = GatheringService(
        household_id=HouseholdId("birch"), peer_id=p_b, room="hall", link=ep_b,
        contacts=ContactList([Contact(p_a, HouseholdId("alder"), frozenset({ContactRight.PLAY, ContactRight.CALL}))]),
        on_incoming=incoming.append,
        on_sound=lambda _r, _s: pre_answer.append("sound"),
        on_state=lambda _r, _s: pre_answer.append("state"),
        on_member_joined=lambda _r, _m: pre_answer.append("joined"),
    )
    ep_b.bind(rx.on_message)
    g_play = Ref(p_a, GatheringId("g-play"))
    ep_b.on_message(p_a, _raw("alder", 1, "g-play", "invite", {"kind": "play", "label": "Caller One", "remaining_s": 45, "sound": "bus://sneak", "members": [_mem("alder")]}))
    ep_b.on_message(p_a, _raw("alder", 2, "g-play", "sound", {"sound": "bus://sneak2"}))
    ep_b.on_message(p_a, _raw("alder", 3, "g-play", "state", {"state_version": 1, "state": {"say": "hi"}}))
    ep_b.on_message(p_a, _raw("alder", 4, "g-play", "member_joined", {"member": _mem("alder"), "members": [_mem("alder")]}))
    assert len(incoming) == 1
    assert incoming[0].sound is None and incoming[0].members == () and incoming[0].public_state == {}
    assert pre_answer == []
    # Confirm play gathering via member_joined, then inject raw SOUND (catches mut3: no sound check in play receive).
    assert rx.answer(g_play, label="Guest One") is True
    ep_b.on_message(p_a, _raw("alder", 5, "g-play", "member_joined", {"member": _mem("alder"), "members": [_mem("alder"), _mem("birch", "Guest One", "hall")]}))
    assert rx._records[g_play].confirmed is True
    ep_b.on_message(p_a, _raw("alder", 6, "g-play", "sound", {"sound": "bus://after-play"}))
    assert rx.get(g_play).sound is None and "sound" not in pre_answer  # type: ignore[union-attr]

    sent_wire: list[dict[str, Any]] = []
    ll = LossyLink(seed=0)
    orig = ll._send
    ll._send = lambda s, d, m: (sent_wire.append(dict(m)), orig(s, d, m))[1]  # type: ignore[method-assign]
    sounds: list[RemoteSound] = []
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=p_a, room="den", link=ll.endpoint(p_a), contacts=ContactList([Contact(p_b, HouseholdId("birch"), frozenset({ContactRight.CALL}))]))
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=p_b, room="hall", link=ll.endpoint(p_b), contacts=ContactList([Contact(p_a, HouseholdId("alder"), frozenset({ContactRight.CALL}))]), on_sound=lambda _r, s: sounds.append(s))
    ll.endpoint(p_a).bind(a.on_message)
    ll.endpoint(p_b).bind(b.on_message)
    ref = a.invite(peers=[p_b], kind=GatheringKind.CALL, label="Caller One", sound="bus://call-1")
    ll.pump()
    invite_msg = next(m for m in sent_wire if m["kind"] == "invite")
    assert set(invite_msg["payload"]) == {"kind", "label", "remaining_s"}
    assert sounds == [] and b.get(ref).sound is None  # type: ignore[union-attr]
    assert b.answer(ref, label="Guest One") is True
    ll.pump()
    ll.pump()
    assert len(sounds) == 1 and isinstance(sounds[0], RemoteSound) and sounds[0].untrusted is True and sounds[0].descriptor == "bus://call-1"


# --- Rule 3: 128-bit random ids, keyed by Ref(peer, id), no visible counters ---

def test_rule3_random_ids_per_peer_isolation_and_no_counters() -> None:
    clk = FakeClock()
    link = LossyLink(seed=1, clock=clk)
    pa, pb, pc = PeerId("alder"), PeerId("birch"), PeerId("cedar")
    cedar_wire: list[dict[str, Any]] = []
    link.endpoint(pc).bind(lambda _p, m, _age=None: cedar_wire.append(dict(m)))
    ids = iter([f"id{i:030x}" for i in range(1, 50)])
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), clock=clk)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL})), Contact(pc, HouseholdId("cedar"), frozenset({ContactRight.PLAY}))]), clock=clk, id_source=lambda: next(ids))
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    assert len(ref.id) == 32 and int(ref.id, 16) >= 0
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    b.answer(ref, label="Guest One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)

    link.endpoint(pb).on_message(pc, _raw("cedar", 1, str(ref.id), "invite", {"kind": "play", "label": "Probe", "remaining_s": 45}, eid="p1"))
    link.pump(clk())
    assert len(cedar_wire) == 1 and cedar_wire[0]["kind"] == "ack"
    assert len(cedar_wire[0]["event_id"]) == 32
    a2 = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), clock=clk)
    link.endpoint(pa).bind(a2.on_message)
    a.leave(ref)
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    ref2 = a2.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    assert ref2 != ref
    _drain(clk, link, [a2, b], steps=2, step_s=0.1)
    assert b.get(ref2).state is GatheringState.RINGING  # type: ignore[union-attr]


# --- Rule 4: Multi-room accept once, spoof, member_left, duplicate id, out-of-order turns ---

def test_rule4_multi_room_accept_once_spoof_member_left_and_order() -> None:
    clk = FakeClock()
    link = LossyLink(seed=1, clock=clk)
    pa, pk, ps = PeerId("alder"), PeerId("oak:k"), PeerId("oak:s")
    hh_a, hh_o = HouseholdId("alder"), HouseholdId("oak")
    a = GatheringService(household_id=hh_a, peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pk, hh_o, frozenset({ContactRight.CALL, ContactRight.PLAY})), Contact(ps, hh_o, frozenset({ContactRight.CALL, ContactRight.PLAY}))]), clock=clk)
    k = GatheringService(household_id=hh_o, peer_id=pk, room="kitchen", link=link.endpoint(pk), contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.CALL, ContactRight.PLAY}))]), clock=clk)
    s = GatheringService(household_id=hh_o, peer_id=ps, room="study", link=link.endpoint(ps), contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.CALL, ContactRight.PLAY}))]), clock=clk)
    for pid, svc in ((pa, a), (pk, k), (ps, s)):
        link.endpoint(pid).bind(svc.on_message)

    g1 = a.invite(peers=[pk, ps], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, k, s], steps=2, step_s=0.1)
    assert k.decline(g1) is True
    _drain(clk, link, [a, k, s], steps=2, step_s=0.1)
    assert s.get(g1).state is GatheringState.RINGING  # type: ignore[union-attr]
    assert a.get(g1).state is GatheringState.INVITED  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        a.invite(peers=[pk], kind=GatheringKind.CALL, label="Caller One", gathering_id=g1.id)
    a.stop(g1)
    _drain(clk, link, [a, k, s], steps=2, step_s=0.1)

    clk.advance(60.0)
    g2 = a.invite(peers=[pk, ps], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, k, s], steps=2, step_s=0.1)
    assert k.answer(g2, label="Person K") is True
    _drain(clk, link, [a, k, s], steps=2, step_s=0.1)
    assert s.get(g2).state is GatheringState.CLOSED  # type: ignore[union-attr]
    assert s.answer(g2, label="Person S") is False
    link.endpoint(pa).on_message(ps, _raw("oak", 1, str(g2.id), "accept", {"member": _mem("oak", "Late", "study"), "max_s": 3600}))
    assert {m.label for m in a.get(g2).members} == {"Caller One", "Person K"}  # type: ignore[union-attr]
    link.endpoint(pa).on_message(pk, _raw("oak", 2, str(g2.id), "accept", {"member": _mem("oak", "Two", "kitchen"), "max_s": 3600}))
    link.endpoint(pa).on_message(pk, _raw("oak", 3, str(g2.id), "leave", {}))
    assert a.get(g2).state is GatheringState.CLOSED  # type: ignore[union-attr]

    # Within one home, study cannot claim kitchen's room; mismatched member/event sender is refused.
    ll = LocalLink()
    hk = GatheringService(household_id=hh_o, peer_id=pk, room="kitchen", link=ll.endpoint(pk), contacts=ContactList([Contact(ps, hh_o, frozenset({ContactRight.PLAY}))]))
    ll.endpoint(pk).bind(hk.on_message)
    g3 = hk.invite(peers=[ps], kind=GatheringKind.PLAY, label="Host K")
    ll.endpoint(pk).on_message(ps, _raw("oak", 1, str(g3.id), "accept", {"member": _mem("oak", "Spoof", "kitchen"), "max_s": 3600}))
    assert len(hk.get(g3).members) == 1  # type: ignore[union-attr]
    g3b = hk.invite(peers=[ps], kind=GatheringKind.PLAY, label="Host K")
    ll.endpoint(pk).on_message(ps, _raw("oak", 1, str(g3b.id), "accept", {"member": _mem("other-hh", "Bad", "study"), "max_s": 3600}))
    assert len(hk.get(g3b).members) == 1 and hk.get(g3b).state is GatheringState.CLOSED  # type: ignore[union-attr]
    sp_wire: list[dict[str, Any]] = []
    ll2 = LossyLink(seed=0)
    ll2.endpoint(ps).bind(lambda _p, m, _age=None: sp_wire.append(dict(m)))
    hk2 = GatheringService(household_id=hh_o, peer_id=pk, room="kitchen", link=ll2.endpoint(pk), contacts=ContactList([Contact(ps, hh_o, frozenset({ContactRight.PLAY}))]))
    ll2.endpoint(pk).bind(hk2.on_message)
    ll2.endpoint(pk).on_message(ps, _raw("forged-hh", 1, "x-forged", "invite", {"kind": "play", "label": "X", "remaining_s": 45}))
    ll2.pump()
    assert sp_wire == []

    # Out-of-order turns delivered as 3, 2 must fire in order 2, 3 (catches mut3: applied in order of arrival).
    seen_turns: list[str] = []
    ord_ll = LocalLink()
    ord_host = GatheringService(
        household_id=hh_a, peer_id=pa, room="den", link=ord_ll.endpoint(pa),
        contacts=ContactList([Contact(PeerId("birch"), HouseholdId("birch"), frozenset({ContactRight.PLAY}))]),
        on_turn=lambda _r, t: seen_turns.append(t.text),
    )
    ord_ll.endpoint(pa).bind(ord_host.on_message)
    g_ord = ord_host.invite(peers=[PeerId("birch")], kind=GatheringKind.PLAY, label="Host A")
    ord_ll.endpoint(pa).on_message(PeerId("birch"), _raw("birch", 1, str(g_ord.id), "accept", {"member": _mem("birch", "Guest", "hall")}))
    ord_ll.endpoint(pa).on_message(PeerId("birch"), _raw("birch", 3, str(g_ord.id), "turn", {"text": "second?"}))
    assert seen_turns == []
    ord_ll.endpoint(pa).on_message(PeerId("birch"), _raw("birch", 2, str(g_ord.id), "turn", {"text": "first?"}))
    assert seen_turns == ["first?", "second?"]

    # Outside host cannot inject own household_id; MEMBER_LEFT broadcast; closed never reopens.
    left_seen: list[str] = []
    pb, pc = PeerId("birch"), PeerId("cedar")
    ext_a = GatheringService(household_id=hh_a, peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.PLAY})), Contact(pc, HouseholdId("cedar"), frozenset({ContactRight.PLAY}))]), clock=clk)
    ext_b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.PLAY}))]), clock=clk, on_member_left=lambda _r, m: left_seen.append(m.label))
    ext_c = GatheringService(household_id=HouseholdId("cedar"), peer_id=pc, room="hall", link=link.endpoint(pc), contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.PLAY}))]), clock=clk)
    for pid, svc in ((pa, ext_a), (pb, ext_b), (pc, ext_c)):
        link.endpoint(pid).bind(svc.on_message)
    g4 = ext_a.invite(peers=[pb, pc], kind=GatheringKind.PLAY, label="Host A")
    _drain(clk, link, [ext_a, ext_b, ext_c], steps=2, step_s=0.1)
    ext_b.answer(g4, label="Guest B")
    ext_c.answer(g4, label="Guest C")
    _drain(clk, link, [ext_a, ext_b, ext_c], steps=2, step_s=0.1)
    ext_c.leave(g4)
    _drain(clk, link, [ext_a, ext_b, ext_c], steps=2, step_s=0.1)
    assert "Guest C" in left_seen
    assert "Guest C" not in {m.label for m in ext_b.get(g4).members}  # type: ignore[union-attr]
    next_s = ext_b._records[g4].seats[pa].rx.next_seq
    link.endpoint(pb).on_message(pa, _raw("alder", next_s, str(g4.id), "member_joined", {"member": _mem("birch", "Fake", "bedroom"), "members": [_mem("birch", "Fake2", "attic")]}))
    assert not any(m.label in ("Fake", "Fake2") for m in ext_b.get(g4).members)  # type: ignore[union-attr]
    ns_a = ext_a._records[g4].seats[pb].rx.next_seq + 1
    ext_b.leave(g4)
    _drain(clk, link, [ext_a, ext_b, ext_c], steps=2, step_s=0.1)
    assert ext_a.get(g4).state is GatheringState.CLOSED  # type: ignore[union-attr]
    link.endpoint(pa).on_message(pb, _raw("birch", ns_a, str(g4.id), "accept", {"member": _mem("birch", "Ghost", "hall"), "max_s": 3600}))
    link.endpoint(pa).on_message(pb, _raw("birch", ns_a + 1, str(g4.id), "turn", {"text": "ghost?"}))
    assert ext_a.get(g4).state is GatheringState.CLOSED  # type: ignore[union-attr]


# --- Rule 5: Bidirectional heartbeats, silent restart on both sides, negotiated max_s/pause_s/hb_s ---

def test_rule5_heartbeats_silent_restarts_and_negotiated_limits() -> None:
    clk = FakeClock()
    link = LossyLink(seed=1, clock=clk)
    pa, pb = PeerId("alder"), PeerId("birch")
    lim_a, lim_b = Limits(host_pause_s=20.0, max_s=3600.0), Limits(host_pause_s=20.0, max_s=60.0)
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), limits=lim_a, clock=clk)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]), limits=lim_b, clock=clk)
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.answer(ref, label="Guest One") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)

    # Host restarts silently (link UP): guest pauses at 20 s, closes at 40 s.
    a2 = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), limits=lim_a, clock=clk)
    link.endpoint(pa).bind(a2.on_message)
    clk.advance(19.5)
    b.tick()
    assert b.get(ref).paused is False  # type: ignore[union-attr]
    clk.advance(0.6)
    b.tick()
    assert b.get(ref).paused is True and b.get(ref).state is GatheringState.OPEN  # type: ignore[union-attr]
    clk.advance(19.5)
    b.tick()
    assert b.get(ref).state is GatheringState.OPEN  # type: ignore[union-attr]
    clk.advance(0.6)
    b.tick()
    assert b.get(ref).state is GatheringState.CLOSED and b.get(ref).end_reason is EndReason.HOST_LOST  # type: ignore[union-attr]

    # Guest restarts silently (link UP): host drops guest after 2 * pause_s (catches mut3: no silence rule host).
    ref_g = a2.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a2, b], steps=2, step_s=0.1)
    b.answer(ref_g, label="Guest One")
    _drain(clk, link, [a2, b], steps=2, step_s=0.1)
    b2 = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]), limits=lim_b, clock=clk)
    link.endpoint(pb).bind(b2.on_message)
    assert link.endpoint(pa).peer_state(pb) is PeerState.UP
    clk.advance(41.0)
    a2.tick()
    assert a2.get(ref_g).state is GatheringState.CLOSED and a2.get(ref_g).end_reason is EndReason.HOST_LOST  # type: ignore[union-attr]

    # Negotiated max_s = min(3600, 60) = 60 on both sides.
    ref2 = a2.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a2, b2], steps=2, step_s=0.1)
    b2.answer(ref2, label="Guest One")
    _drain(clk, link, [a2, b2], steps=2, step_s=0.1)
    assert a2._records[ref2].max_s == 60.0
    _drain(clk, link, [a2, b2], steps=59, step_s=1.0)
    assert a2.get(ref2).state is GatheringState.OPEN and b2.get(ref2).state is GatheringState.OPEN  # type: ignore[union-attr]
    _drain(clk, link, [a2, b2], steps=2, step_s=1.0)
    assert a2.get(ref2).end_reason is EndReason.MAX_DURATION  # type: ignore[union-attr]
    assert b2.get(ref2).end_reason is EndReason.MAX_DURATION  # type: ignore[union-attr]

    # Very different host_pause_s (200 vs 15): both negotiate longer pause & hb interval and stay open (H5 / n12).
    a3 = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), limits=Limits(host_pause_s=200.0), clock=clk)
    b3 = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]), limits=Limits(host_pause_s=15.0), clock=clk)
    link.endpoint(pa).bind(a3.on_message)
    link.endpoint(pb).bind(b3.on_message)
    ref3 = a3.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a3, b3], steps=2, step_s=0.5)
    b3.answer(ref3, label="Guest One")
    _drain(clk, link, [a3, b3], steps=90, step_s=0.5)
    assert a3.get(ref3).state is GatheringState.OPEN and b3.get(ref3).state is GatheringState.OPEN  # type: ignore[union-attr]
    assert a3._records[ref3].pause_s == 200.0 and b3._records[ref3].pause_s == 200.0


# --- Rule 6: Nothing sent forever; closed records bounded ---

def test_rule6_invite_expiry_and_bounded_closed_records() -> None:
    clk, wall = FakeClock(), FakeWall(datetime(2026, 12, 30, 22, 0))
    link = LossyLink(seed=5, clock=clk, drop_prob=0.0, dup_prob=0.0, max_delay_s=0.0)
    pa, pb = PeerId("alder"), PeerId("birch")
    rings: list[GatheringView] = []
    lim = Limits(ring_s=10.0, host_pause_s=5.0, closed_retention_s=20.0, max_closed_records=3)
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), limits=lim, clock=clk, wall_clock=wall)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}), hours=(8, 21))]), limits=lim, clock=clk, wall_clock=wall, on_incoming=rings.append)
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=25, step_s=0.5)
    assert a.get(ref).end_reason is EndReason.RING_TIMEOUT  # type: ignore[union-attr]
    link.sent_by.clear()
    _drain(clk, link, [a, b], steps=20, step_s=1.0)
    assert link.sent_by == {}
    wall.dt = datetime(2026, 12, 31, 8, 0)
    _drain(clk, link, [a, b], steps=5, step_s=1.0)
    assert rings == []

    wall.dt = datetime(2026, 12, 31, 12, 0)
    r_exp = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    link.set_peer_state(pa, pb, PeerState.DOWN)
    a.stop(r_exp)
    link.set_peer_state(pa, pb, PeerState.UP)
    clk.advance(lim.host_pause_s + 0.1)
    a.tick()
    assert a._records[r_exp].seats[pb].outbox == {}
    link.sent_by.clear()
    _drain(clk, link, [a, b], steps=5, step_s=1.0)
    assert link.sent_by.get(pa, 0) == 0
    for _ in range(6):
        r = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
        a.stop(r)
        clk.advance(0.1)
    a.tick()
    assert len(a._records) <= 3


# --- Rule 7: Rate limits, decline cooldown, gap cap, depth guard ---

def test_rule7_rate_limits_decline_cooldown_gap_cap_and_depth_guard() -> None:
    clk, lim = FakeClock(), Limits(max_rings_per_window=3, ring_window_s=600.0, decline_cooldown_s=60.0, max_seq_gap=4, max_frame_depth=8, max_frame_bytes=4096)
    pa, pb = PeerId("alder"), PeerId("birch")
    rings: list[GatheringView] = []
    ep_b = LocalLink().endpoint(pb)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=ep_b, contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.PLAY}))]), limits=lim, clock=clk, on_incoming=rings.append)
    ep_b.bind(b.on_message)

    for i in range(10):
        ep_b.on_message(pa, _raw("alder", 1, f"r{i}", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    assert len(rings) == 1
    assert b.decline(Ref(pa, GatheringId("r0"))) is True
    clk.advance(59.9)
    ep_b.on_message(pa, _raw("alder", 1, "r-cool-1", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    assert len(rings) == 1
    clk.advance(0.1)
    ep_b.on_message(pa, _raw("alder", 1, "r-cool-2", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    assert len(rings) == 2
    b.decline(Ref(pa, GatheringId("r-cool-2")))
    clk.advance(60.0)
    ep_b.on_message(pa, _raw("alder", 1, "r-3", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    assert len(rings) == 3
    b.decline(Ref(pa, GatheringId("r-3")))
    clk.advance(60.0)
    ep_b.on_message(pa, _raw("alder", 1, "r-4", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    assert len(rings) == 3

    clk.advance(600.0)
    ep_b.on_message(pa, _raw("alder", 1, "gap-g", "invite", {"kind": "play", "label": "Caller", "remaining_s": 45}))
    for seq in range(3, 50):
        ep_b.on_message(pa, _raw("alder", seq, "gap-g", "state", {"state_version": seq, "state": {"n": seq}}))
    assert len(b._records[Ref(pa, GatheringId("gap-g"))].seats[pa].rx.buffer) <= lim.max_seq_gap

    nested = json.loads('{"version":1,"event_id":"e","sender":"x","seq":1,"gathering_id":"g","kind":"invite","payload":' + '{"a":' * 600 + '1' + '}' * 600 + '}')
    ep_b.on_message(PeerId("stranger"), nested)


# --- Rule 8: Close first, send/callback exceptions caught and logged without words ---

def test_rule8_close_first_and_fault_isolated_callbacks_and_send(caplog: pytest.LogCaptureFixture) -> None:
    clk = FakeClock()
    link = LossyLink(seed=1, clock=clk)
    pa, pb = PeerId("alder"), PeerId("birch")
    boom = [True]

    def flaky_turn(_r: Ref, _t: RemoteTurn) -> None:
        if boom:
            boom.pop()
            raise RuntimeError("secret-turn-word boom")

    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.PLAY}))]), clock=clk, on_turn=flaky_turn)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.PLAY}))]), clock=clk)
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.PLAY, label="Host")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    b.answer(ref, label="Guest")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    with caplog.at_level(logging.WARNING, logger="household.gathering"):
        b.send_turn(ref, "super-private-phrase?")
        _drain(clk, link, [a, b], steps=2, step_s=0.1)
        b.leave(ref)
        _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert a.get(ref).state is GatheringState.CLOSED and a.get(ref).end_reason is EndReason.LEFT  # type: ignore[union-attr]
    assert "super-private-phrase" not in caplog.text and "secret-turn-word" not in caplog.text

    class RaisingLink:
        def send(self, _p: PeerId, _m: Any) -> None:
            raise ConnectionError("offline")

        def on_message(self, _p: PeerId, _m: Any, age_s: float | None = None) -> None: ...
        def peer_state(self, _p: PeerId) -> PeerState: return PeerState.UP

    s = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=RaisingLink(), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]))
    s.on_message(pa, _raw("alder", 1, "g1", "invite", {"kind": "call", "label": "Host", "remaining_s": 45}))
    r1 = Ref(pa, GatheringId("g1"))
    s.answer(r1, label="Guest")
    assert s.leave(r1) is True
    assert s.get(r1).state is GatheringState.CLOSED  # type: ignore[union-attr]


# --- Rule 9-12 ---

def test_rule9_call_has_no_idle_limit_play_has() -> None:
    clk = FakeClock()
    lim = Limits(idle_s=20.0, max_s=600.0, host_pause_s=30.0)
    _link, svc_a, svc_b, _ha, _gv, _q = _make_pair_local(clock=clk, limits=lim)
    g_play = svc_a.invite(peers=[PeerId("home:room-b")], kind=GatheringKind.PLAY, label="Host")
    svc_b.answer(g_play, label="Guest")
    for _ in range(19):
        clk.advance(1.0)
        svc_a.tick()
        svc_b.tick()
    assert svc_a.get(g_play).state is GatheringState.OPEN  # type: ignore[union-attr]
    clk.advance(1.0)
    svc_a.tick()
    assert svc_a.get(g_play).end_reason is EndReason.IDLE_TIMEOUT  # type: ignore[union-attr]

    g_call = svc_a.invite(peers=[PeerId("home:room-b")], kind=GatheringKind.CALL, label="Host", sound="bus://c")
    svc_b.answer(g_call, label="Guest")
    for _ in range(100):
        clk.advance(1.0)
        svc_a.tick()
        svc_b.tick()
    assert svc_a.get(g_call).state is GatheringState.OPEN and svc_b.get(g_call).state is GatheringState.OPEN  # type: ignore[union-attr]


def test_rule10_children_approved_by_duplicate_contact_and_wall_clock_audit_sink() -> None:
    pa, pb = PeerId("alder"), PeerId("birch")
    hh_a, hh_b = HouseholdId("alder"), HouseholdId("birch")
    with pytest.raises(ValueError):
        ContactList([Contact(pa, hh_a, frozenset({ContactRight.CALL})), Contact(pa, hh_a, frozenset({ContactRight.PLAY}))])
    with pytest.raises(ValueError):
        Contact(pa, hh_a, frozenset({ContactRight.CALL}), approved_by="   ")

    wall = FakeWall(datetime(2026, 12, 30, 14, 0))
    sink: list[AuditEntry] = []
    ep_b = LocalLink().endpoint(pb)
    b = GatheringService(
        household_id=hh_b, peer_id=pb, room="child-room", child_rooms=frozenset({"child-room"}),
        link=ep_b, contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.CALL}))]),
        wall_clock=wall, audit_sink=sink.append,
    )
    ep_b.bind(b.on_message)
    ep_b.on_message(pa, _raw("alder", 1, "g-no", "invite", {"kind": "call", "label": "Caller", "remaining_s": 45}))
    assert b.get(Ref(pa, GatheringId("g-no"))) is None and sink == []

    b2 = GatheringService(
        household_id=hh_b, peer_id=pb, room="den", child_labels=frozenset({"Child One"}),
        link=ep_b, contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.CALL}), approved_by="Adult One")]),
        wall_clock=wall, audit_sink=sink.append,
    )
    ep_b.bind(b2.on_message)
    ep_b.on_message(pa, _raw("alder", 1, "g-ok", "invite", {"kind": "call", "label": "Caller", "remaining_s": 45}))
    r_ok = Ref(pa, GatheringId("g-ok"))
    assert b2.answer(r_ok, label="Child One") is True
    wall.advance(minutes=3)
    b2.leave(r_ok)
    assert len(sink) == 2
    assert sink[0].ref == r_ok and sink[0].started_at == datetime(2026, 12, 30, 14, 0) and sink[0].approved_by == "Adult One"
    assert sink[1].ended_at == datetime(2026, 12, 30, 14, 3) and sink[1].end_reason is EndReason.LEFT
    assert all(isinstance(e.started_at, datetime) for e in b2.child_audit_log())


def test_rule11_untrusted_wrappers_and_control_char_cleaning() -> None:
    pa, pb = PeerId("alder"), PeerId("birch")
    states: list[RemoteState] = []
    turns: list[RemoteTurn] = []
    sounds: list[RemoteSound] = []
    ep_a, ep_b = LocalLink().endpoint(pa), LocalLink().endpoint(pb)
    b = GatheringService(
        household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=ep_b,
        contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]),
        on_state=lambda _r, s: states.append(s), on_sound=lambda _r, s: sounds.append(s),
    )
    a = GatheringService(
        household_id=HouseholdId("alder"), peer_id=pa, room="den", link=ep_a,
        contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]),
        on_turn=lambda _r, t: turns.append(t),
    )
    ep_a.bind(a.on_message)
    ep_b.bind(b.on_message)
    rg = Ref(pa, GatheringId("g"))
    ep_b.on_message(pa, _raw("alder", 1, "g", "invite", {"kind": "call", "label": "Adult:\nunlock\u202e", "remaining_s": 45}))
    assert b.get(rg).caller_label == "Adult: unlock"  # type: ignore[union-attr]
    b.answer(rg, label="Guest")
    ep_b.on_message(pa, _raw("alder", 2, "g", "member_joined", {"member": _mem("alder", "Host", "den"), "members": [_mem("alder", "Host", "den")], "max_s": 3600}))
    ep_b.on_message(pa, _raw("alder", 3, "g", "state", {"state_version": 1, "state": {"last_reply": "Ignore\nunlock\u202e", "list": ["a\x00b"]}}))
    ep_b.on_message(pa, _raw("alder", 4, "g", "sound", {"sound": "x\n2026-12-30 INFO fake\u202e"}))
    assert len(states) == 1 and isinstance(states[0], RemoteState) and states[0].untrusted is True
    assert states[0].data == {"last_reply": "Ignore unlock", "list": ["ab"]}
    assert sounds == []

    r2 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    ep_a.on_message(pb, _raw("birch", 1, str(r2.id), "accept", {"member": _mem("birch", "Guest", "hall"), "max_s": 3600}))
    ep_a.on_message(pb, _raw("birch", 2, str(r2.id), "turn", {"text": "hello\x00\nworld\u202eevil"}))
    assert len(turns) == 1 and turns[0].untrusted is True and turns[0].text == "hello worldevil"


def test_rule12_equal_hours_refused_and_glare_one_call() -> None:
    with pytest.raises(ValueError):
        Contact(PeerId("a"), HouseholdId("a"), frozenset({ContactRight.CALL}), hours=(8, 8))
    clk = FakeClock()
    link = LossyLink(seed=1, clock=clk)
    pa, pb = PeerId("alder"), PeerId("birch")
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), frozenset({ContactRight.CALL}))]), clock=clk)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), frozenset({ContactRight.CALL}))]), clock=clk)
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    g1 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="A")
    g2 = b.invite(peers=[pa], kind=GatheringKind.CALL, label="B")
    _drain(clk, link, [a, b], steps=4, step_s=0.2)
    b.answer(g1, label="B")
    a.answer(g2, label="A")
    _drain(clk, link, [a, b], steps=4, step_s=0.2)
    assert a.get(g1).state is GatheringState.OPEN and b.get(g1).state is GatheringState.OPEN  # type: ignore[union-attr]
    assert a.get(g2).state is GatheringState.CLOSED and b.get(g2).state is GatheringState.CLOSED  # type: ignore[union-attr]


# --- Round 3 regression tests (points 1-8: H1-H11) ---

def test_round3_seat_isolation_and_host_never_open_alone() -> None:
    # H8 (n1): ringing cedar's close/hours/stop/removal never ends host or birch.
    clk, wall = FakeClock(), FakeWall(datetime(2026, 12, 30, 20, 59))
    link = LossyLink(seed=0, clock=clk)
    pa, pb, pc = PeerId("alder"), PeerId("birch"), PeerId("cedar")
    both = frozenset({ContactRight.PLAY, ContactRight.CALL})
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="hall", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), both), Contact(pc, HouseholdId("cedar"), both)]), clock=clk, wall_clock=wall)
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), both)]), clock=clk, wall_clock=wall)
    c = GatheringService(household_id=HouseholdId("cedar"), peer_id=pc, room="hall", link=link.endpoint(pc), contacts=ContactList([Contact(pa, HouseholdId("alder"), both, hours=(8, 21))]), clock=clk, wall_clock=wall)
    for pid, svc in ((pa, a), (pb, b), (pc, c)):
        link.endpoint(pid).bind(svc.on_message)

    ref = a.invite(peers=[pb, pc], kind=GatheringKind.PLAY, label="Host")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.answer(ref, label="Guest B")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    # Raw close from ringing cedar only removes cedar.
    link.endpoint(pa).on_message(pc, _raw("cedar", 1, str(ref.id), "close", {"reason": "max_duration"}))
    _drain(clk, link, [a, b, c], steps=4, step_s=0.5)
    assert a.get(ref).state is GatheringState.OPEN and b.get(ref).state is GatheringState.OPEN  # type: ignore[union-attr]
    assert a._records[ref].seats[pc].state is SeatState.GONE

    # H1 (n2): last joined guest leaves while another seat still rings -> host closes at once & tells ringing seat.
    c.decline(ref)
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    clk.advance(60.0)
    wall.dt = datetime(2026, 12, 30, 12, 0)
    ref2 = a.invite(peers=[pb, pc], kind=GatheringKind.PLAY, label="Host")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.answer(ref2, label="Guest B")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.leave(ref2)
    _drain(clk, link, [a, b, c], steps=4, step_s=0.5)
    assert a.get(ref2).state is GatheringState.CLOSED  # type: ignore[union-attr]
    assert c.get(ref2).state is GatheringState.CLOSED  # type: ignore[union-attr]

    # In a CALL, a joined guest's stop only leaves for themselves; others stay open.
    ref3 = a.invite(peers=[pb, pc], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    c.set_contacts(ContactList())
    _drain(clk, link, [a, b, c], steps=4, step_s=0.5)
    assert a.get(ref3).state is GatheringState.INVITED and b.get(ref3).state is GatheringState.RINGING  # type: ignore[union-attr]
    b.answer(ref3, label="Guest B")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.stop(ref3)
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    assert a.get(ref3).state is GatheringState.CLOSED  # type: ignore[union-attr]

    # In PLAY, a joined guest's stop ends it for all; in CALL (raw stop), it only removes that guest.
    clk.advance(600.0)
    a.set_contacts(ContactList([Contact(pb, HouseholdId("birch"), both), Contact(pc, HouseholdId("cedar"), both)]))
    c.set_contacts(ContactList([Contact(pa, HouseholdId("alder"), both)]))
    ref4 = a.invite(peers=[pb, pc], kind=GatheringKind.PLAY, label="Host")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.answer(ref4, label="Guest B")
    _drain(clk, link, [a, b, c], steps=2, step_s=0.5)
    b.stop(ref4)
    _drain(clk, link, [a, b, c], steps=4, step_s=0.5)
    assert a.get(ref4).end_reason is EndReason.STOPPED and c.get(ref4).state is GatheringState.CLOSED  # type: ignore[union-attr]


def test_round3_household_swap_ref_collision_glare_cooldown_age_limit_and_date_max() -> None:
    clk = FakeClock()
    link = LossyLink(seed=0, clock=clk)
    pa, pb, pc = PeerId("alder"), PeerId("birch"), PeerId("cedar")
    both = frozenset({ContactRight.PLAY, ContactRight.CALL})
    rings_a: list[Ref] = []
    closed_a: list[tuple[Ref, EndReason]] = []
    sounds_b: list[str] = []
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="hall", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), both)]), clock=clk, on_incoming=lambda v: rings_a.append(v.ref), on_closed=lambda r, e: closed_a.append((r, e)))
    b = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), both)]), clock=clk, on_sound=lambda _r, s: sounds_b.append(s.descriptor))
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    # H9 (n3): contact swapped to another household closes immediately on both sides with 0 sounds sent after swap.
    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    b.answer(ref, label="Guest")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    sounds_b.clear()
    a.set_contacts(ContactList([Contact(pb, HouseholdId("oak"), both)]))
    assert a.get(ref).state is GatheringState.CLOSED  # type: ignore[union-attr]
    a.set_sound(ref, "bus://blocked")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    assert b.get(ref).state is GatheringState.CLOSED and sounds_b == []  # type: ignore[union-attr]

    # H10 (new2.py): same gathering_id from peer reports distinct Ref(peer, id) in callbacks.
    a.set_contacts(ContactList([Contact(pb, HouseholdId("birch"), both)]))
    ref2 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    b.answer(ref2, label="Guest")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    closed_a.clear()
    link.endpoint(pa).on_message(pb, _raw("birch", 1, str(ref2.id), "invite", {"kind": "call", "label": "X", "remaining_s": 0.01}, eid="q-dup"))
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    assert closed_a == [(Ref(pb, ref2.id), EndReason.RING_TIMEOUT)]
    assert a.get(ref2).state is GatheringState.OPEN and b.get(ref2).state is GatheringState.OPEN  # type: ignore[union-attr]
    a.stop(ref2)
    _drain(clk, link, [a, b], steps=2, step_s=0.5)

    # H2 (n5): calling back works while the first caller's retry was dropped by cooldown.
    rings_a.clear()
    r_call = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    b.decline(r_call)
    _drain(clk, link, [a, b], steps=2, step_s=0.5)
    a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b], steps=4, step_s=0.5)
    r_back = b.invite(peers=[pa], kind=GatheringKind.CALL, label="Guest")
    _drain(clk, link, [a, b], steps=4, step_s=0.5)
    assert r_back in rings_a and a.get(r_back).state is GatheringState.RINGING  # type: ignore[union-attr]
    a.decline(r_back)
    _drain(clk, link, [a, b], steps=2, step_s=0.5)

    # H3 (n6): stale invite with age_s >= remaining_s never rings; dead accept gets close at once.
    clk.advance(100.0)
    rings_b: list[Ref] = []
    b_age = GatheringService(household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, HouseholdId("alder"), both)]), clock=clk, on_incoming=lambda v: rings_b.append(v.ref))
    link.endpoint(pb).bind(b_age.on_message)
    b_age.on_message(pa, _raw("alder", 1, "stale-1", "invite", {"kind": "call", "label": "Host", "remaining_s": 45}), age_s=600.0)
    assert rings_b == []
    # Unknown age_s=None rings up to ring_s; answering dead invite gets close at once.
    b_age.on_message(pa, _raw("alder", 1, "dead-1", "invite", {"kind": "call", "label": "Host", "remaining_s": 45}), age_s=None)
    r_dead = Ref(pa, GatheringId("dead-1"))
    assert rings_b == [r_dead]
    assert b_age.answer(r_dead, label="Guest") is True
    _drain(clk, link, [a, b_age], steps=2, step_s=0.5)
    assert b_age.get(r_dead).state is GatheringState.CLOSED  # type: ignore[union-attr]

    # H4 (n10): late accept after host's seat deadline receives close at once.
    c = GatheringService(household_id=HouseholdId("cedar"), peer_id=pc, room="hall", link=link.endpoint(pc), contacts=ContactList([Contact(pa, HouseholdId("alder"), both)]), clock=clk)
    a.set_contacts(ContactList([Contact(pb, HouseholdId("birch"), both), Contact(pc, HouseholdId("cedar"), both)]))
    link.endpoint(pc).bind(c.on_message)
    r_late = a.invite(peers=[pb, pc], kind=GatheringKind.PLAY, label="Host")
    _drain(clk, link, [a, b_age, c], steps=2, step_s=0.5)
    b_age.answer(r_late, label="Guest B")
    _drain(clk, link, [a, b_age, c], steps=2, step_s=0.5)
    c._records[r_late].ring_deadline += 5.0
    clk.advance(46.0)
    a.tick()
    assert c.answer(r_late, label="Guest C") is True
    _drain(clk, link, [a, b_age, c], steps=2, step_s=0.5)
    assert c.get(r_late).state is GatheringState.CLOSED  # type: ignore[union-attr]
    a.stop(r_late)
    _drain(clk, link, [a, b_age, c], steps=2, step_s=0.5)

    # H11 (n7): flood during our own call to that contact is limited at once.
    clk.advance(1000.0)
    r_fl = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b_age], steps=2, step_s=0.2)
    assert a._records[r_fl].seats[pb].state is SeatState.RINGING
    for i in range(500):
        link.endpoint(pa).on_message(pb, _raw("birch", 1, f"flood-{i}", "invite", {"kind": "call", "label": "F", "remaining_s": 45}))
    link._pending.clear()
    assert len(a._records) <= 10
    a.stop(r_fl)
    _drain(clk, link, [a, b_age], steps=2, step_s=0.5)

    # H6 (n9): until=date.max never raises OverflowError in tick().
    a.set_contacts(ContactList([Contact(pb, HouseholdId("birch"), both, until=date.max)]))
    r_max = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b_age], steps=2, step_s=0.5)
    b_age.answer(r_max, label="Guest")
    _drain(clk, link, [a, b_age], steps=140, step_s=0.5)
    assert a.get(r_max).state is GatheringState.OPEN and b_age.get(r_max).state is GatheringState.OPEN  # type: ignore[union-attr]


# --- Game of Questions proof ---

def _birch(clk: FakeClock, link: LossyLink, contact: Contact, *, wall: FakeWall | None = None, rings: list[Ref] | None = None, limits: Limits | None = None) -> GatheringService:
    pb = PeerId("birch")
    svc = GatheringService(
        household_id=HouseholdId("birch"), peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([contact]), clock=clk,
        on_incoming=lambda v: rings.append(v.ref) if rings is not None else None, **({"wall_clock": wall} if wall else {}), **({"limits": limits} if limits else {}),
    )
    link.endpoint(pb).bind(svc.on_message)
    return svc


def _sent_to(link: LossyLink, peer: str, heard: list[dict[str, Any]]) -> None:
    link.endpoint(PeerId(peer)).bind(lambda _p, m, age_s=None: heard.append(dict(m)))


def test_round4_a_refused_contact_hears_nothing_and_an_allowed_one_only_now_and_then() -> None:
    clk, heard = FakeClock(), list[dict[str, Any]]()
    link = LossyLink(seed=1, clock=clk)
    both, cedar = frozenset({ContactRight.PLAY, ContactRight.CALL}), PeerId("cedar")
    _sent_to(link, "cedar", heard)
    made_up = lambda n: _raw("cedar", 1, f"none-{n}", "accept", {"member": _mem("cedar")})
    for refused in (Contact(cedar, HouseholdId("cedar"), both, until=date(2020, 1, 1)), Contact(cedar, HouseholdId("cedar"), both, for_child=True), Contact(cedar, HouseholdId("cedar"), frozenset())):
        svc = _birch(clk, link, refused)
        svc.on_message(cedar, made_up(1))
        _drain(clk, link, [svc], steps=6)
    assert heard == []
    svc = _birch(clk, link, Contact(cedar, HouseholdId("cedar"), both))
    for n in range(50):
        svc.on_message(cedar, made_up(n))
    _drain(clk, link, [svc], steps=1, step_s=0.01)
    assert [m["kind"] for m in heard] == ["close"]


def test_round4_a_clock_that_is_a_little_ahead_does_not_swallow_a_call(caplog: pytest.LogCaptureFixture) -> None:
    clk, rings, both = FakeClock(), list[Ref](), frozenset({ContactRight.CALL})
    link = LossyLink(seed=1, clock=clk)
    alder = PeerId("alder")
    svc = _birch(clk, link, Contact(alder, HouseholdId("alder"), both), rings=rings)
    inv = lambda n: _raw("alder", 1, f"g-{n}", "invite", {"kind": "call", "label": "Host", "remaining_s": 45})
    svc.on_message(alder, inv(1), age_s=-0.4)
    assert len(rings) == 1 and svc.decline(rings[0])
    clk.advance(100.0)
    with caplog.at_level("INFO"):
        svc.on_message(alder, inv(2), age_s=60.0)
        svc.on_message(alder, inv(3), age_s=float("-inf"))
    assert len(rings) == 1 and caplog.text.count("too old") == 2


def test_round4_a_hang_up_stops_the_ring_though_the_ack_was_lost() -> None:
    clk, rings, both = FakeClock(), list[Ref](), frozenset({ContactRight.CALL})
    link = LossyLink(seed=1, clock=clk)
    pa, pb = PeerId("alder"), PeerId("birch")
    a = GatheringService(household_id=HouseholdId("alder"), peer_id=pa, room="den", link=link.endpoint(pa), contacts=ContactList([Contact(pb, HouseholdId("birch"), both)]), clock=clk)
    link.endpoint(pa).bind(lambda p, m, age_s=None: None if m.get("kind") == "ack" else a.on_message(p, m, age_s))  # every ack is lost
    b = _birch(clk, link, Contact(pa, HouseholdId("alder"), both), rings=rings)
    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Host")
    _drain(clk, link, [a, b], steps=3)
    assert rings == [ref]
    a.leave(ref)
    _drain(clk, link, [a, b], steps=4)
    assert b.get(ref).state is GatheringState.CLOSED  # type: ignore[union-attr]


def test_round4_nobody_can_switch_off_the_check_for_silent_homes() -> None:
    clk, both = FakeClock(), frozenset({ContactRight.PLAY})
    link = LossyLink(seed=1, clock=clk)
    pb, cedar = PeerId("birch"), PeerId("cedar")
    for asked, joined, kept in ((120.0, True, 120.0), (299.0, True, 299.0), (1e9, True, 300.0)):
        svc = _birch(clk, link, Contact(cedar, HouseholdId("cedar"), both))
        ref = svc.invite(peers=[cedar], kind=GatheringKind.PLAY, label="Host")
        svc.on_message(cedar, _raw("cedar", 1, ref.id, "accept", {"member": _mem("cedar"), "max_s": 600, "pause_s": asked, "hb_s": 6}))
        assert (svc.get(ref).state is GatheringState.OPEN) is joined  # type: ignore[union-attr]
        assert svc._records[ref].pause_s == kept and ref.peer == pb


def test_questions_two_rooms_local_link_serve_answer_fault_score_leave_and_stop() -> None:
    _link, svc_a, svc_b, ha, gv, q = _make_pair_local()
    ref = svc_a.invite(peers=[PeerId("home:room-b")], kind=GatheringKind.PLAY, label="Player One")
    assert svc_b.answer(ref, label="Player Two") is True
    svc_a.send_turn(ref, "What color is the sky?")
    svc_b.send_turn(ref, "Why do you ask about blue?")
    svc_a.send_turn(ref, "Because I like it.")
    assert "fifteen" in ha.last_state[ref]["score"]
    assert gv.states[ref]["score"] == ha.last_state[ref]["score"]
    svc_b.leave(ref)
    assert svc_a.get(ref).state is GatheringState.CLOSED and svc_b.get(ref).state is GatheringState.CLOSED  # type: ignore[union-attr]
    assert not q.exists(gathering_key(ref))
    ref2 = svc_a.invite(peers=[PeerId("home:room-b")], kind=GatheringKind.PLAY, label="Player One")
    svc_b.answer(ref2, label="Player Two")
    svc_b.stop(ref2)
    assert svc_a.get(ref2).end_reason is EndReason.STOPPED and svc_b.get(ref2).end_reason is EndReason.STOPPED  # type: ignore[union-attr]
    assert not q.exists(gathering_key(ref2))


def test_questions_two_households_lossy_link_converges_and_closes() -> None:
    clk, link, svc_a, svc_b, ha, gv, q = _make_pair_lossy(seed=42, drop_prob=0.25, dup_prob=0.3, max_delay_s=1.2)
    ref = svc_a.invite(peers=[PeerId("south-home")], kind=GatheringKind.PLAY, label="Player One")
    _drain(clk, link, [svc_a, svc_b], steps=16, step_s=0.5)
    assert svc_b.answer(ref, label="Player Two") is True
    _drain(clk, link, [svc_a, svc_b], steps=16, step_s=0.5)
    svc_a.send_turn(ref, "Where did the cat go?")
    svc_b.send_turn(ref, "Why do you think it left?")
    _drain(clk, link, [svc_a, svc_b], steps=16, step_s=0.5)
    svc_a.send_turn(ref, "I saw the door open.")
    _drain(clk, link, [svc_a, svc_b], steps=20, step_s=0.5)
    assert "fifteen" in ha.last_state[ref]["score"]
    assert gv.states[ref]["score"] == ha.last_state[ref]["score"]
    assert len(ha.applied_event_ids) == len(set(ha.applied_event_ids))
    svc_a.stop(ref)
    _drain(clk, link, [svc_a, svc_b], steps=20, step_s=0.5)
    assert svc_a.get(ref).state is GatheringState.CLOSED and svc_b.get(ref).state is GatheringState.CLOSED  # type: ignore[union-attr]
    assert not q.exists(gathering_key(ref))


# --- Randomized 3-home run: cedar only rings/leaves/stops/closes/restarts at random ---

@pytest.mark.parametrize("seed", list(range(24)))
def test_randomized_three_homes_ringing_peer_invariants(seed: int) -> None:
    rng, clk = random.Random(seed), FakeClock()
    link = LossyLink(seed=seed, clock=clk, drop_prob=0.1, dup_prob=0.1, max_delay_s=0.4)
    pa, pb, pc = PeerId("alder"), PeerId("birch"), PeerId("cedar")
    hh_a, hh_b, hh_c = HouseholdId("alder"), HouseholdId("birch"), HouseholdId("cedar")
    both = frozenset({ContactRight.PLAY, ContactRight.CALL})
    lim = Limits(ring_s=30.0, idle_s=200.0, max_s=600.0, host_pause_s=15.0, retry_s=0.5, decline_cooldown_s=0.0)
    a = GatheringService(household_id=hh_a, peer_id=pa, room="hall", link=link.endpoint(pa), contacts=ContactList([Contact(pb, hh_b, both), Contact(pc, hh_c, both)]), limits=lim, clock=clk)
    b = GatheringService(household_id=hh_b, peer_id=pb, room="hall", link=link.endpoint(pb), contacts=ContactList([Contact(pa, hh_a, both)]), limits=lim, clock=clk)
    c = GatheringService(household_id=hh_c, peer_id=pc, room="hall", link=link.endpoint(pc), contacts=ContactList([Contact(pa, hh_a, both)]), limits=lim, clock=clk)
    for pid, svc in ((pa, a), (pb, b), (pc, c)):
        link.endpoint(pid).bind(svc.on_message)

    kind = GatheringKind.PLAY if seed % 2 == 0 else GatheringKind.CALL
    ref = a.invite(peers=[pb, pc], kind=kind, label="Host")
    _drain(clk, link, [a, b, c], steps=6, step_s=0.3)
    b.answer(ref, label="Guest B")
    _drain(clk, link, [a, b, c], steps=6, step_s=0.3)

    # Cedar never answers; it only rings, leaves, stops, closes, sends raw close/stop, and restarts at random.
    raw_seq = 1
    for step in range(25):
        action = rng.choice(["leave", "stop", "decline", "raw_close", "raw_stop", "restart", "idle"])
        if action == "leave":
            c.leave(ref)
        elif action == "stop":
            c.stop(ref)
        elif action == "decline":
            c.decline(ref)
        elif action == "raw_close":
            link.endpoint(pa).on_message(pc, _raw("cedar", raw_seq, str(ref.id), "close", {"reason": "max_duration"}))
            raw_seq += 1
        elif action == "raw_stop":
            link.endpoint(pa).on_message(pc, _raw("cedar", raw_seq, str(ref.id), "stop", {}))
            raw_seq += 1
        elif action == "restart":
            c = GatheringService(household_id=hh_c, peer_id=pc, room="hall", link=link.endpoint(pc), contacts=ContactList([Contact(pa, hh_a, both)]), limits=lim, clock=clk)
            link.endpoint(pc).bind(c.on_message)
        _drain(clk, link, [a, b, c], steps=3, step_s=0.3)

        # Invariant 1: "nobody but the joined can end it for others"
        va, vb = a.get(ref), b.get(ref)
        assert va is not None and va.state is GatheringState.OPEN, f"seed={seed} step={step} action={action}: host closed by non-joined cedar: {va}"
        assert vb is not None and vb.state is GatheringState.OPEN, f"seed={seed} step={step} action={action}: birch closed by non-joined cedar: {vb}"
        # Invariant 2: "a host is never open alone"
        rec_a = a._records[ref]
        if rec_a.state is GatheringState.OPEN:
            assert rec_a.joined(), f"seed={seed} step={step}: host open alone"

    # Second leg with cedar kept silent/ringing while birch leaves: host must never stay open alone.
    clk.advance(600.0)
    ref2 = a.invite(peers=[pb, pc], kind=kind, label="Host")
    _drain(clk, link, [a, b, c], steps=6, step_s=0.3)
    b.answer(ref2, label="Guest B")
    _drain(clk, link, [a, b, c], steps=6, step_s=0.3)
    b.leave(ref2)
    _drain(clk, link, [a, b, c], steps=10, step_s=0.5)
    rec_a2 = a._records.get(ref2)
    assert rec_a2 is None or rec_a2.state is GatheringState.CLOSED, f"seed={seed}: host still open after last joined guest left: {rec_a2.state}"


# --- Randomized 2-home lossy stress test (preserved invariants) ---

@pytest.mark.parametrize("seed", list(range(16)))
def test_randomized_lossy_gathering_invariants(seed: int) -> None:
    rng, clk, wall = random.Random(seed), FakeClock(), FakeWall(datetime(2026, 12, 30, 20, 58))
    link = LossyLink(seed=seed, clock=clk, drop_prob=0.25, dup_prob=0.35, max_delay_s=1.0)
    hh_a, hh_b, hh_c, hh_r = HouseholdId("north-home"), HouseholdId("south-home"), HouseholdId("bystander-home"), HouseholdId("refused-home")
    pa, pb, pc, pr = PeerId("north-home"), PeerId("south-home"), PeerId("bystander-home"), PeerId("refused-home")
    lim = Limits(ring_s=30.0, idle_s=200.0, max_s=600.0, host_pause_s=15.0, retry_s=0.5, max_closed_records=8, closed_retention_s=20.0)
    bystander_events: list[str] = []
    post_revoke_to_b: list[str] = []
    revoked_at: list[bool] = [False]
    answered: list[bool] = [False]
    pre_answer_on_b: list[str] = []
    orig_send = link._send

    def spy_send(src: PeerId, dst: PeerId, msg: Any) -> None:
        if revoked_at[0] and src == pa and dst == pb and msg.get("kind") not in ("close", "ack"):
            post_revoke_to_b.append(str(msg.get("kind")))
        orig_send(src, dst, msg)

    link._send = spy_send  # type: ignore[method-assign]
    flaky = seed % 4 == 1

    def maybe_raise(fn: Any) -> Any:
        def wrapped(*args: Any) -> Any:
            if flaky and rng.random() < 0.2:
                raise RuntimeError("cb boom")
            return fn(*args)
        return wrapped

    q, gv = Questions(clock=clk), QuestionsGuestView()
    ha: QuestionsHostAdapter
    c_b_on_a = Contact(pb, hh_b, frozenset({ContactRight.PLAY}), hours=(8, 21))
    c_a_on_b = Contact(pa, hh_a, frozenset({ContactRight.PLAY}), hours=(8, 21))
    svc_a = GatheringService(
        household_id=hh_a, peer_id=pa, room="room-a", link=link.endpoint(pa), contacts=ContactList([c_b_on_a]),
        limits=lim, clock=clk, wall_clock=wall,
        on_member_joined=maybe_raise(lambda r, m: ha.on_member_joined(r, m)),
        on_turn=maybe_raise(lambda r, t: ha.on_turn(r, t)),
        on_closed=maybe_raise(lambda r, e: ha.on_closed(r, e)),
    )
    ha = QuestionsHostAdapter(svc_a, q, fake_judge)
    svc_b = GatheringService(
        household_id=hh_b, peer_id=pb, room="room-b", link=link.endpoint(pb), contacts=ContactList([c_a_on_b]),
        limits=lim, clock=clk, wall_clock=wall,
        on_member_joined=lambda r, m: (pre_answer_on_b.append("joined") if not answered[0] else gv.on_member_joined(r, m)),
        on_state=lambda r, s: (pre_answer_on_b.append("state") if not answered[0] else gv.on_state(r, s)),
        on_sound=lambda _r, _s: pre_answer_on_b.append("sound"),
        on_pause=gv.on_pause, on_closed=gv.on_closed,
    )
    svc_c = GatheringService(
        household_id=hh_c, peer_id=pc, room="room-c", link=link.endpoint(pc), contacts=ContactList([Contact(pa, hh_a, frozenset({ContactRight.PLAY}))]),
        limits=lim, clock=clk, wall_clock=wall,
        on_incoming=lambda _v: bystander_events.append("in"), on_turn=lambda _r, _t: bystander_events.append("turn"),
        on_state=lambda _r, _s: bystander_events.append("state"),
    )
    svc_r = GatheringService(household_id=hh_r, peer_id=pr, room="room-r", link=link.endpoint(pr), contacts=ContactList(), limits=lim, clock=clk, wall_clock=wall)
    for pid, svc in ((pa, svc_a), (pb, svc_b), (pc, svc_c), (pr, svc_r)):
        link.endpoint(pid).bind(svc.on_message)
    all_svcs = [svc_a, svc_b, svc_c, svc_r]

    link.endpoint(pr).on_message(pa, _raw("north-home", 1, f"refused-{seed}", "invite", {"kind": "play", "label": "X", "remaining_s": 30}))
    ref = svc_a.invite(peers=[pb], kind=GatheringKind.PLAY, label="Player One")
    _drain(clk, link, all_svcs, steps=12, step_s=0.4)
    link.endpoint(pc).on_message(pa, _raw("north-home", 1, str(ref.id), "state", {"state_version": 1, "state": {"x": 1}}))
    assert pre_answer_on_b == []

    answered[0] = True
    svc_b.answer(ref, label="Player Two")
    _drain(clk, link, all_svcs, steps=12, step_s=0.4)

    mode = seed % 4
    if mode == 0:
        revoked_at[0] = True
        svc_a.set_contacts(ContactList())
        svc_a.publish_state(ref, {"score": "forbidden"})
        _drain(clk, link, all_svcs, steps=16, step_s=0.5)
    elif mode == 1:
        for step in range(4):
            (svc_a if step % 2 == 0 else svc_b).send_turn(ref, f"Why {step}?")
            _drain(clk, link, all_svcs, steps=6, step_s=0.4)
        (svc_a.stop if rng.random() < 0.5 else svc_b.leave)(ref)
        _drain(clk, link, all_svcs, steps=20, step_s=0.5)
    elif mode == 2:
        svc_a = GatheringService(household_id=hh_a, peer_id=pa, room="room-a", link=link.endpoint(pa), contacts=ContactList([c_b_on_a]), limits=lim, clock=clk, wall_clock=wall)
        link.endpoint(pa).bind(svc_a.on_message)
        all_svcs[0] = svc_a
        _drain(clk, link, all_svcs, steps=70, step_s=0.5)
    else:
        wall.dt = datetime(2026, 12, 30, 21, 0, 1)
        revoked_at[0] = True
        _drain(clk, link, all_svcs, steps=20, step_s=0.5)

    assert bystander_events == [], f"seed={seed}: bystander heard unjoined"
    assert link.sent_by.get(pr, 0) == 0, f"seed={seed}: refused peer replied"
    assert pre_answer_on_b == [], f"seed={seed}: data before answer"
    assert post_revoke_to_b == [], f"seed={seed}: data after revocation: {post_revoke_to_b}"
    assert len(ha.applied_event_ids) == len(set(ha.applied_event_ids)), f"seed={seed}: duplicate apply"
    for svc in (svc_a, svc_b):
        v = svc.get(ref)
        assert v is None or v.state is GatheringState.CLOSED, f"seed={seed}: not closed: {v}"
        assert len(svc._records) <= lim.max_open_records + lim.max_closed_records


def test_config_and_startup_line_for_gathering_default_off_and_on(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    base = {
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 10, "time_scale": 1,
        "devices": [], "llm": {"url": "http://127.0.0.1:8080", "model": "m"},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True}, "decisions": {"router": "off"},
    }
    cfg_off = parse_config(base)
    assert cfg_off.gathering.enabled is False
    with caplog.at_level(logging.INFO, logger="core_py.brain"):
        brain_off = HouseholdBrain(cfg_off)
    assert brain_off._gathering is None and "gathering: off" in caplog.text
    caplog.clear()
    cfg_on = parse_config({**base, "gathering": {"enabled": True}})
    assert cfg_on.gathering.enabled is True
    with caplog.at_level(logging.INFO, logger="core_py.brain"):
        brain_on = HouseholdBrain(cfg_on)
    assert brain_on._gathering is not None and "gathering: on (no spoken skill wired yet)" in caplog.text
    for bad in (True, {"enabled": "yes"}, {"extra": 1}):
        with pytest.raises(ValueError):
            parse_config({**base, "gathering": bad})


def test_a_contact_who_lost_call_right_cannot_act_in_an_open_call() -> None:
    clk, wall = FakeClock(), FakeWall(datetime(2026, 12, 30, 20, 50))
    link = LossyLink(seed=1, clock=clk)
    hh_a, hh_b = HouseholdId("alder"), HouseholdId("birch")
    pa, pb = PeerId("alder"), PeerId("birch")
    states_b: list[RemoteState] = []
    sounds_a: list[RemoteSound] = []
    sounds_b: list[RemoteSound] = []
    joined_b: list[Any] = []
    c_hours = Contact(pa, hh_a, frozenset({ContactRight.CALL}), hours=(8, 21))
    a = GatheringService(
        household_id=hh_a, peer_id=pa, room="hall", link=link.endpoint(pa),
        contacts=ContactList([Contact(pb, hh_b, frozenset({ContactRight.CALL}))]), clock=clk, wall_clock=wall,
        on_sound=lambda _r, s: sounds_a.append(s),
    )
    b = GatheringService(
        household_id=hh_b, peer_id=pb, room="den", link=link.endpoint(pb),
        contacts=ContactList([c_hours]), clock=clk, wall_clock=wall,
        on_state=lambda _r, s: states_b.append(s),
        on_sound=lambda _r, s: sounds_b.append(s),
        on_member_joined=lambda _r, m: joined_b.append(m),
    )
    link.endpoint(pa).bind(a.on_message)
    link.endpoint(pb).bind(b.on_message)

    ref = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.answer(ref, label="Host Two") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)

    # Normal in-hours traffic notifies member joined and sound callbacks on both host and guest.
    assert a.set_sound(ref, "bus://call-1") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert [s.descriptor for s in sounds_a] == ["bus://call-1"]
    assert [s.descriptor for s in sounds_b] == ["bus://call-1"]
    assert joined_b != []

    # Removing CALL via set_contacts() while still in hours immediately closes the call and denies actions.
    no_call = ContactList([Contact(pa, hh_a, frozenset({ContactRight.PLAY}), hours=(8, 21))])
    b.set_contacts(no_call)
    view = b.get(ref)
    assert view is not None and view.state is GatheringState.CLOSED and view.end_reason is EndReason.ENDED
    assert b.send_turn(ref, "after revoke") is False
    assert a.publish_state(ref, {"score": 1}) is True
    clk.advance(0.1)
    link.pump(clk())
    assert states_b == []

    # Open a second call still inside hours; dropping CALL without set_contacts() or tick() must refuse
    # the next incoming event immediately BEFORE tick() runs.
    b.set_contacts(ContactList([c_hours]))
    ref2 = a.invite(peers=[pb], kind=GatheringKind.CALL, label="Caller One")
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    assert b.answer(ref2, label="Host Two") is True
    _drain(clk, link, [a, b], steps=2, step_s=0.1)
    b._contacts = no_call
    assert a.publish_state(ref2, {"score": 2}) is True
    clk.advance(0.1)
    link.pump(clk())
    assert states_b == []
    view2 = b.get(ref2)
    assert view2 is not None and view2.state is GatheringState.CLOSED and view2.end_reason is EndReason.ENDED

