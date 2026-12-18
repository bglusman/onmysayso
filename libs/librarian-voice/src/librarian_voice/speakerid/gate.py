"""The policy gate: capability check, then the second factor for anything high-harm, whatever the mode.

Voice (identity by voice, or the account a device is signed into) can lower a turn and can raise it only within the
switches, but it is never the only thing that grants a high-harm action (a lock, a purchase, reading private memory,
turning on hosted audio): those need ``SecondFactor.confirm`` to say yes. The factor itself (a phone confirmation, a
device unlock) is out of scope here: this is the interface, a fail-closed default and a fake for tests.

Text and model output can only LOWER privilege. A spoken "use Gemini" (turns the privacy rules off for the device)
or "tell everyone" (widens who may see a memory) is a directive that needs a certain adult from the DEVICE, or the
factor; a transcript can never make a turn less private on its own.
"""

from __future__ import annotations

import enum
import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

from librarian_voice.speakerid.access import HIGH_HARM, Cap, TurnAccess

log = logging.getLogger("librarian_voice.identity")


class Action(enum.Enum):
    LOCK = "lock"
    PURCHASE = "purchase"
    READ_PRIVATE_MEMORY = "read_private_memory"
    ENABLE_HOSTED_AUDIO = "enable_hosted_audio"
    CONTROL_DEVICE = "control_device"
    SET_TIMER = "set_timer"
    READ_MEMORY = "read_memory"
    WRITE_MEMORY = "write_memory"
    WEB_SEARCH = "web_search"
    USE_HOSTED_MODEL = "use_hosted_model"
    ANSWER = "answer"
    USE_HOSTED_SWITCH = "use_hosted_switch"  # spoken "use Gemini"
    WIDEN_VISIBILITY = "widen_visibility"  # spoken "tell everyone"


ACTION_CAP: dict[Action, Cap] = {
    Action.LOCK: Cap.LOCKS, Action.PURCHASE: Cap.PURCHASES, Action.READ_PRIVATE_MEMORY: Cap.READ_PRIVATE_MEMORY,
    Action.ENABLE_HOSTED_AUDIO: Cap.HOSTED_AUDIO, Action.CONTROL_DEVICE: Cap.DEVICE_CONTROL,
    Action.SET_TIMER: Cap.TIMERS, Action.READ_MEMORY: Cap.MEMORY_READ, Action.WRITE_MEMORY: Cap.MEMORY_WRITE,
    Action.WEB_SEARCH: Cap.WEB_EGRESS, Action.USE_HOSTED_MODEL: Cap.HOSTED_MODELS, Action.ANSWER: Cap.LOCAL_ANSWER,
    Action.USE_HOSTED_SWITCH: Cap.PRIVACY_OVERRIDE, Action.WIDEN_VISIBILITY: Cap.PRIVACY_OVERRIDE,
}
HIGH_HARM_ACTIONS = frozenset(a for a, c in ACTION_CAP.items() if c in HIGH_HARM)
DIRECTIVE_ACTIONS = frozenset({Action.USE_HOSTED_SWITCH, Action.WIDEN_VISIBILITY})


class SecondFactor(Protocol):
    """A non-voice confirmation (phone prompt, device unlock). Returns True only on an explicit yes."""

    def confirm(self, action: str, *, device: str = "", person: str | None = None) -> bool: ...


class NoSecondFactor:
    """The default until a real factor is wired: every confirmation is a no."""

    def confirm(self, action: str, *, device: str = "", person: str | None = None) -> bool:
        return False


@dataclass
class FakeSecondFactor:
    approve: bool = True
    raises: Exception | None = None
    calls: list[tuple[str, str, str | None]] = field(default_factory=list)

    def confirm(self, action: str, *, device: str = "", person: str | None = None) -> bool:
        self.calls.append((action, device, person))
        if self.raises:
            raise self.raises
        return self.approve


@dataclass(frozen=True)
class GateResult:
    allowed: bool
    reason: str  # ok | missing_capability | second_factor_denied | second_factor_error | needs_certain_adult
    second_factor_used: bool = False


def authorize(access: TurnAccess, action: Action, factor: SecondFactor | None = None, *, device: str = "") -> GateResult:
    """Capability first (no factor can add a capability the tier lacks), then the factor for high-harm actions."""
    need = ACTION_CAP[action]
    if not access.allows(need):
        return GateResult(False, "missing_capability")
    if action in DIRECTIVE_ACTIONS:
        if access.certain_adult:
            return GateResult(True, "ok")
        return _factor(action, factor, device, access, "needs_certain_adult")
    if action in HIGH_HARM_ACTIONS:
        return _factor(action, factor, device, access, "second_factor_denied")
    return GateResult(True, "ok")


def _factor(action: Action, factor: SecondFactor | None, device: str, access: TurnAccess, denied: str) -> GateResult:
    try:
        ok = bool((factor or NoSecondFactor()).confirm(action.value, device=device, person=access.person))
    except Exception:  # noqa: BLE001 - a broken factor is a no; logged, never a yes
        log.exception("second factor failed for %s", action.value)
        return GateResult(False, "second_factor_error", True)
    return GateResult(True, "ok", True) if ok else GateResult(False, denied, True)


# --------------------------------------------------------------------------------------- spoken directives

_USE_HOSTED = re.compile(r"\b(?:use|switch to|go to|turn on|enable)\s+(?:gemini|the hosted (?:model|voice))\b|\bgo hosted\b")
_WIDEN = re.compile(r"\btell everyone\b|\bshare (?:this|that|it) with (?:everyone|the (?:whole )?(?:family|household))\b|"
                    r"\bmake (?:this|that|it) (?:public|visible to everyone)\b")


def classify_directives(text: str) -> frozenset[Action]:
    """Spoken switches that would loosen privacy. Matching is on lower-cased words and is deliberately broad: a false
    hit only asks for the stronger proof."""
    t = " ".join(re.findall(r"[\w']+", (text or "").lower()))
    out = set()
    if _USE_HOSTED.search(t):
        out.add(Action.USE_HOSTED_SWITCH)
    if _WIDEN.search(t):
        out.add(Action.WIDEN_VISIBILITY)
    return frozenset(out)


def privacy_from_text(floor: str, text_mode: str) -> str:
    """Privacy mode derived from a transcript may only make the turn MORE restrictive than the floor."""
    order = ("normal", "private", "off_the_record")  # as librarian_memory.memory.MODES
    if floor not in order or text_mode not in order:
        raise ValueError(f"unknown privacy mode: {floor!r} / {text_mode!r}")
    return max(floor, text_mode, key=order.index)
