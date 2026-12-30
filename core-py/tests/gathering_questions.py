"""Adapter proving GatheringService carries the real Game of Questions across rooms and households.

Lives under ``core-py/tests/`` so ``core-py/household/`` stays free of skill names (``test_core_names_no_skill.py``).
Does not modify any rule of ``household.questions.Questions``: uses ``(str(ref.peer), str(ref.id))`` as the
game key and a host-local member key as player. Guests receive only the host's public score/reply snapshot.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

CORE_PY = Path(__file__).resolve().parents[1]
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.gathering import (  # noqa: E402
    EndReason,
    GatheringService,
    Member,
    Ref,
    RemoteState,
    RemoteTurn,
)
from household.questions import Judge, Questions  # noqa: E402


def member_player_id(member: Member) -> str:
    """Host-local player token derived from a Gathering Member (never broadcast)."""
    return f"{member.household_id}:{member.place}:{member.label}"


def gathering_key(ref: Ref) -> tuple[str, str]:
    """Use the gathering ref as the Questions room key."""
    return (f"{ref.peer}:{ref.id}", "gathering")


class QuestionsHostAdapter:
    """Runs ``Questions`` on the hosting household/room and publishes public snapshots over a gathering."""

    def __init__(self, service: GatheringService, questions: Questions, judge: Judge) -> None:
        self.service = service
        self.questions = questions
        self.judge = judge
        self.players: dict[Ref, set[str]] = {}
        self.applied_event_ids: list[str] = []
        self.last_state: dict[Ref, dict[str, Any]] = {}
        self.closed_reasons: dict[Ref, EndReason] = {}

    def on_member_joined(self, ref: Ref, member: Member) -> None:
        view = self.service.get(ref)
        if view is None:
            return
        key = gathering_key(ref)
        host_member = next((m for m in view.members if m.household_id == view.host and m.place == self.service.room), None)
        if host_member is None:
            return
        host_pid = member_player_id(host_member)
        guest_pid = member_player_id(member)
        seen = self.players.setdefault(ref, {host_pid})
        if not self.questions.exists(key):
            self.questions.control(key, host_pid, "start", direct=True)
            self.questions.lobby(key, host_pid, "two on separate devices")
        seen.add(guest_pid)
        self._publish(ref, host_pid, reply="Ready. Player 1, serve with a question.", speaker=host_member.label)

    def on_turn(self, ref: Ref, turn: RemoteTurn) -> None:
        self.applied_event_ids.append(turn.event_id)
        view = self.service.get(ref)
        if view is None:
            return
        key = gathering_key(ref)
        host_member = next((m for m in view.members if m.household_id == view.host and m.place == self.service.room), None)
        if host_member is None:
            return
        host_pid = member_player_id(host_member)
        player = f"{turn.sender_household}:{turn.sender_place}:{turn.sender_label}"
        self.players.setdefault(ref, {host_pid}).add(player)
        reply = self.questions.move(key, player, turn.text, self.judge, None)
        self._publish(ref, host_pid, reply=reply or "", speaker=turn.sender_label)

    def on_closed(self, ref: Ref, reason: EndReason) -> None:
        self.closed_reasons[ref] = reason
        players = self.players.pop(ref, set())
        if players:
            self.questions.end_for_disconnect(gathering_key(ref), players)

    def _publish(self, ref: Ref, host_pid: str, *, reply: str, speaker: str) -> None:
        key = gathering_key(ref)
        score = self.questions.control(key, host_pid, "status")
        snapshot = {
            "score": score,
            "last_reply": reply,
            "last_speaker": speaker,
            "active": self.questions.active(key),
        }
        self.last_state[ref] = dict(snapshot)
        self.service.publish_state(ref, snapshot)


class QuestionsGuestView:
    """Read-only observer on a non-host room or household holding only public snapshots."""

    def __init__(self) -> None:
        self.states: dict[Ref, dict[str, Any]] = {}
        self.state_events: int = 0
        self.joined: list[tuple[Ref, Member]] = []
        self.paused: dict[Ref, bool] = {}
        self.closed_reasons: dict[Ref, EndReason] = {}

    def on_member_joined(self, ref: Ref, member: Member) -> None:
        self.joined.append((ref, member))

    def on_state(self, ref: Ref, state: RemoteState) -> None:
        self.state_events += 1
        self.states[ref] = dict(state.data)

    def on_pause(self, ref: Ref, paused: bool) -> None:
        self.paused[ref] = paused

    def on_closed(self, ref: Ref, reason: EndReason) -> None:
        self.closed_reasons[ref] = reason
