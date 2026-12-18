"""How a turn's identity tier enters the shim.

``IdentityRuntime`` resolves one turn's ``TurnAccess`` BEFORE any logging, hosted call or tool use. With
``identity.mode`` off (the shipped default) it is never built: the shim behaves exactly as before. Otherwise it claims
the STT-side voice evidence for the turn's exact words on this device, resolves it through the device profile and the
configured switches (``librarian_voice.speakerid.access``), writes a decision record (no text, no audio) and returns
the access. A device profile or a LiveKit token names a CEILING; a voice may lower a turn and, only if configured, raise
a shared device's turn to an adult's standing. Nothing here grants a high-harm action: ``gate.authorize`` does that
only with a second factor.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from librarian_voice.speakerid.access import (
    Cap, DecisionLog, DeviceProfile, IdentityConfig, IdentityMode, Resolution, TurnAccess, decision_record, device_access,
    resolve_access,
)
from librarian_voice.speakerid.context import ContextGuard, turn_key
from librarian_voice.speakerid.gate import NoSecondFactor, SecondFactor
from librarian_voice.speakerid.ledger import IdentityLedger
from librarian_voice.speakerid.policy import Decision, Policy, Role

log = logging.getLogger("ha_voice_shim")

# What each shim tool and skill needs. A name missing here is refused for a restricted turn.
TOOL_CAP: dict[str, Cap] = {
    "get_time": Cap.LOCAL_ANSWER, "weather": Cap.LOCAL_ANSWER, "memory_search": Cap.MEMORY_READ,
    "remember": Cap.MEMORY_WRITE, "set_timer": Cap.TIMERS, "query_timer": Cap.TIMERS, "list_timers": Cap.TIMERS,
    "cancel_timer": Cap.TIMERS,
}
SKILL_CAP: dict[str, Cap] = {"timer": Cap.TIMERS, "fact_lookup": Cap.LOCAL_ANSWER, "ha_device": Cap.DEVICE_CONTROL}


def acts_as_device_owner(access: TurnAccess | None) -> bool:
    """Only a turn the DEVICE itself makes an adult (or identity off) acts as the device owner. A voice-raised adult on a
    shared device is the matched person, limited by the ceiling, and every lower tier is that person or the household."""
    return access is None or (access.profile == "adult" and access.basis != "voice_raise")


@dataclass
class IdentityRuntime:
    cfg: IdentityConfig
    device: str = ""
    ledger: IdentityLedger | None = None  # fed by the STT-side step (transport is out of this module)
    roles: Mapping[str, Role] = field(default_factory=dict)
    policy: Policy = field(default_factory=Policy)
    guard: ContextGuard = field(default_factory=ContextGuard)
    decision_log: DecisionLog | None = None
    factor: SecondFactor = field(default_factory=NoSecondFactor)
    max_turns: int = 4096
    ttl_s: float = 120.0  # how long a turn's tier is kept for its tool-result follow-ups; after that it is unknown
    clock: Callable[[], float] = time.monotonic
    _turns: OrderedDict[str, tuple[TurnAccess, float]] = field(default_factory=OrderedDict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.cfg.mode != IdentityMode.OFF and self.ledger is None:
            log.warning("identity mode %s without a voice ledger: every turn resolves as an unknown voice",
                        self.cfg.mode.value)

    @property
    def active(self) -> bool:
        """Identity applies: a mode other than off, or a device profile other than the shipped personal one (with the
        mode off the device profile alone decides; personal + off is exactly the behaviour before this layer)."""
        return self.cfg.mode != IdentityMode.OFF or self.cfg.device_profile != DeviceProfile.PERSONAL

    def access_for(self, messages: list[dict[str, Any]], text: str | None) -> TurnAccess:
        """A new user turn (``text``) is resolved and remembered; a tool-result follow-up gets its turn's tier back.
        Never raises: any failure is the unknown profile."""
        try:
            if text:
                access = self.resolve(text)
                self.remember(messages, access)
                return access
            return self.recall(messages)
        except Exception:  # noqa: BLE001 - never guess upward; logged
            log.exception("identity failed, restricting the turn")
            return self.restricted("error")

    def resolve(self, text: str) -> TurnAccess:
        """The access for this utterance. Never raises: any failure resolves to the most restrictive named profile
        (``unknown``) in enforce mode and to the device profile otherwise."""
        if self.cfg.mode == IdentityMode.OFF:
            return device_access(self.cfg)
        d: Decision | None = None
        try:
            if self.ledger is not None:
                d = self.ledger.claim(text, device=self.device).decision
            res = resolve_access(self.cfg, d, self.roles, self.policy)
        except Exception:  # noqa: BLE001 - identity must never cost a turn or guess upward; logged
            log.exception("identity resolution failed")
            base = device_access(self.cfg)
            return base if self.cfg.mode == IdentityMode.LEARN else base.lower_to("unknown", "voice_lower", None, "error")
        self._record(d, res)
        return res.applied

    def remember(self, messages: list[dict[str, Any]], access: TurnAccess) -> None:
        """Keep the tier a new user turn was decided at, for the tool-result follow-ups HA sends for the same turn."""
        key = turn_key(self.device, messages)
        if key is None:
            return
        now = self.clock()
        with self._lock:
            held = self._turns.get(key)
            if held is not None and now - held[1] <= self.ttl_s:
                # The words do not say who spoke them: a later turn may only LOWER a pending record, never raise it.
                access = held[0].only_lower(access)
            self._turns[key] = (access, now)
            self._turns.move_to_end(key)
            while len(self._turns) > self.max_turns:
                self._turns.popitem(last=False)

    def recall(self, messages: list[dict[str, Any]]) -> TurnAccess:
        """The tier of the turn a tool-result follow-up belongs to. A follow-up this runtime did not decide (a restart,
        an evicted record, no user turn) is an unknown voice: it fails closed, never to the device profile."""
        key = turn_key(self.device, messages)
        with self._lock:
            held = self._turns.get(key) if key is not None else None
        if held is not None and self.clock() - held[1] <= self.ttl_s:
            return held[0]
        return self.restricted("followup_unknown" if held is None else "followup_expired")

    def restricted(self, reason: str) -> TurnAccess:
        """The most restrictive named profile, for anything that could not be identified."""
        return device_access(self.cfg).lower_to("unknown", "voice_lower", None, reason)

    def _record(self, d: Decision | None, res: Resolution) -> None:
        if self.decision_log is None:
            return
        try:
            self.decision_log.write(decision_record(self.cfg, self.device, d, res))
        except Exception as e:  # noqa: BLE001 - logging must never cost a turn; logged
            log.error("identity decision record failed: %s: %s", type(e).__name__, e)

    def cut_context(self, access: TurnAccess, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        return self.guard.apply(self.device, access, messages)
