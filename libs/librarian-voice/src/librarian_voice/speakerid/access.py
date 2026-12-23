"""What a turn may do: capability sets, device profiles, the identity mode, and the voice-to-access resolution.

Voice identification is a convenience layer, not a security boundary (SECURITY.md). The device decides the CEILING of a turn; a voice result may only move it
within what the switches allow:

* ``degrade_on_non_adult`` (personal device): a child or other clear non-adult match lowers the turn.
* ``degrade_on_non_owner`` (personal device): the owner has an enrolled voice and a window clearly is not them.
* ``raise_on_adult_match`` (shared device): a PURE adult match (every window, see ``windows``) raises the turn to that
  adult's standing, never above the device's high-harm ceiling.

``identity.mode``: ``off`` (the device profile alone decides, no voice processing, nothing stored), ``learn`` (the
device profile is applied unchanged; what ``enforce`` would have done is only logged), ``enforce`` (the switches apply).
Shipped defaults are mode off and every switch false. Nothing here reads audio or text.
"""

from __future__ import annotations

import datetime
import enum
import json
import logging
import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from librarian_voice.speakerid.policy import Decision, Policy, Role, Tier, assert_outside_git

log = logging.getLogger("librarian_voice.identity")


class Cap(enum.Flag):
    NONE = 0
    LOCAL_ANSWER = enum.auto()  # time, weather, small talk from local models
    TIMERS = enum.auto()
    DEVICE_CONTROL = enum.auto()  # lights, media players
    MEMORY_READ = enum.auto()  # household-visible memory
    MEMORY_WRITE = enum.auto()
    WEB_EGRESS = enum.auto()  # a search query or a fetch leaves the house
    HOSTED_MODELS = enum.auto()  # the text of the turn may go to a hosted router, LLM or agent
    PRIVACY_OVERRIDE = enum.auto()  # spoken switches that turn privacy rules off or widen who sees a memory
    # High harm: voice can never be the only thing that grants these (see ``gate``).
    LOCKS = enum.auto()
    PURCHASES = enum.auto()
    READ_PRIVATE_MEMORY = enum.auto()
    HOSTED_AUDIO = enum.auto()


HIGH_HARM = Cap.LOCKS | Cap.PURCHASES | Cap.READ_PRIVATE_MEMORY | Cap.HOSTED_AUDIO
ALL = Cap(sum(c.value for c in Cap))

_CHILD = Cap.LOCAL_ANSWER | Cap.TIMERS  # no devices, no memory, nothing leaves the house
_GUEST = Cap.LOCAL_ANSWER | Cap.TIMERS | Cap.DEVICE_CONTROL | Cap.WEB_EGRESS  # the query alone may leave the house
_TEEN = _CHILD | Cap.DEVICE_CONTROL | Cap.MEMORY_READ | Cap.MEMORY_WRITE | Cap.WEB_EGRESS
PROFILES: dict[str, Cap] = {
    "adult": ALL,
    "teen": _TEEN,
    "household": Cap.LOCAL_ANSWER | Cap.TIMERS | Cap.DEVICE_CONTROL | Cap.MEMORY_READ | Cap.MEMORY_WRITE,
    "guest": _GUEST,
    "child": _CHILD,
    # A voice nobody can place may be a guest or a child, so it gets only what BOTH may do (no web egress, no devices).
    "unknown": _CHILD & _GUEST,
}
ROLE_PROFILE = {Role.ADULT: "adult", Role.TEEN: "teen", Role.CHILD: "child"}


class DeviceProfile(enum.Enum):
    PERSONAL = "personal"  # starts at full adult permissions
    SHARED = "shared"  # starts restricted (household)
    CHILD = "child"

    @property
    def base(self) -> str:
        return {"personal": "adult", "shared": "household", "child": "child"}[self.value]

    @property
    def ceiling(self) -> Cap:
        """The most a voice may raise this device to: a shared device never reaches the high-harm capabilities."""
        return {"personal": ALL, "shared": ALL & ~HIGH_HARM, "child": PROFILES["child"]}[self.value]


class IdentityMode(enum.Enum):
    OFF = "off"
    LEARN = "learn"
    ENFORCE = "enforce"


class UnknownVoice(enum.Enum):
    RESTRICT = "restrict"  # a voice nobody can place gets the "unknown" profile (personal devices)
    DEVICE_DEFAULT = "device_default"


def _enum(cls: type, v: Any, what: str) -> Any:
    try:
        return v if isinstance(v, cls) else cls(str(v).strip().lower())
    except ValueError:
        raise ValueError(f"{what} must be one of {[m.value for m in cls]}, got {v!r}") from None  # type: ignore[attr-defined]


@dataclass(frozen=True)
class IdentityConfig:
    mode: IdentityMode = IdentityMode.OFF
    device_profile: DeviceProfile = DeviceProfile.PERSONAL
    degrade_on_non_adult: bool = False
    degrade_on_non_owner: bool = False
    raise_on_adult_match: bool = False
    unknown_voice: UnknownVoice = UnknownVoice.RESTRICT
    owner: str | None = None  # profile name of this personal device's owner (needs an enrolled voice)
    owner_margin: float = 0.1  # "clearly not the owner": this far BELOW the owner threshold in the window
    min_snr_db: float = 10.0  # a window noisier than this never counts as a confident mismatch
    standing: Mapping[str, str] = field(default_factory=dict[str, str])  # adult profile -> standing profile name (default by role)

    def __post_init__(self) -> None:
        for p in self.standing.values():
            if p not in PROFILES:
                raise ValueError(f"unknown standing profile {p!r}; expected one of {sorted(PROFILES)}")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "IdentityConfig":
        """``[identity]`` table: mode, device_profile, degrade_on_non_adult, degrade_on_non_owner,
        raise_on_adult_match, unknown_voice, owner. Unknown keys are an error (a typo must not silently stay off)."""
        d = dict(d or {})
        known = {"mode", "device_profile", "degrade_on_non_adult", "degrade_on_non_owner", "raise_on_adult_match",
                 "unknown_voice", "owner", "owner_margin", "min_snr_db", "standing"}
        if extra := set(d) - known:
            raise ValueError(f"unknown identity setting(s): {sorted(extra)}")
        kw: dict[str, Any] = {}
        if "mode" in d:
            kw["mode"] = _enum(IdentityMode, d["mode"], "identity.mode")
        if "device_profile" in d:
            kw["device_profile"] = _enum(DeviceProfile, d["device_profile"], "identity.device_profile")
        if "unknown_voice" in d:
            kw["unknown_voice"] = _enum(UnknownVoice, d["unknown_voice"], "identity.unknown_voice")
        for k in ("degrade_on_non_adult", "degrade_on_non_owner", "raise_on_adult_match"):
            if k in d:
                if not isinstance(d[k], bool):
                    raise ValueError(f"identity.{k} must be true or false, got {d[k]!r}")
                kw[k] = d[k]
        for k in ("owner_margin", "min_snr_db"):
            if k in d:
                kw[k] = float(d[k])
        if d.get("owner"):
            kw["owner"] = str(d["owner"])
        if "standing" in d:
            kw["standing"] = dict(d["standing"])
        return cls(**kw)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "IdentityConfig":
        """SHIM_IDENTITY_MODE, SHIM_DEVICE_PROFILE, SHIM_DEGRADE_ON_NON_ADULT, SHIM_DEGRADE_ON_NON_OWNER,
        SHIM_RAISE_ON_ADULT_MATCH, SHIM_UNKNOWN_VOICE, SHIM_IDENTITY_OWNER. Unset means the shipped default (off)."""
        e = os.environ if env is None else env
        d: dict[str, Any] = {}
        for key, name in (("mode", "SHIM_IDENTITY_MODE"), ("device_profile", "SHIM_DEVICE_PROFILE"),
                          ("unknown_voice", "SHIM_UNKNOWN_VOICE"), ("owner", "SHIM_IDENTITY_OWNER")):
            if e.get(name):
                d[key] = e[name]
        for key, name in (("degrade_on_non_adult", "SHIM_DEGRADE_ON_NON_ADULT"),
                          ("degrade_on_non_owner", "SHIM_DEGRADE_ON_NON_OWNER"),
                          ("raise_on_adult_match", "SHIM_RAISE_ON_ADULT_MATCH")):
            if e.get(name):
                v = e[name].strip().lower()
                if v not in ("0", "1", "true", "false"):
                    raise ValueError(f"{name} must be 1/0 or true/false, got {e[name]!r}")
                d[key] = v in ("1", "true")
        return cls.from_dict(d)


@dataclass(frozen=True)
class TurnAccess:
    """What one turn may do. ``basis``: device (the profile alone), voice_lower, voice_raise or restored."""

    profile: str
    caps: Cap
    device_profile: DeviceProfile
    basis: str = "device"
    person: str | None = None
    reason: str = ""

    def allows(self, cap: Cap) -> bool:
        return cap in self.caps if cap != Cap.NONE else True

    @property
    def privacy_floor(self) -> str:
        """A turn that may not use hosted models is at least ``private`` (routed locally, nothing leaves the house)."""
        return "normal" if Cap.HOSTED_MODELS in self.caps else "private"

    @property
    def logs_text(self) -> bool:
        """Only a full-adult turn keeps the utterance text in logs; every lower tier is logged without text. A room turn
        (basis ``request_profile``) is never logged with its text, whoever spoke: a room has no per-person identity."""
        return self.profile == "adult" and self.basis != "request_profile"

    @property
    def certain_adult(self) -> bool:
        """Adult by the DEVICE itself (a personal device no voice lowered). A voice raise on a shared device is a
        probability, not a certainty, so it does not count."""
        return self.profile == "adult" and self.basis == "device"

    def lower_to(self, profile: str, basis: str, person: str | None = None, reason: str = "") -> "TurnAccess":
        """Intersection with ``profile``: only ever fewer capabilities."""
        return TurnAccess(profile, self.caps & PROFILES[profile], self.device_profile, basis, person or self.person, reason)

    def only_lower(self, other: "TurnAccess") -> "TurnAccess":
        """Combine with something derived from text, model output or a later turn: never more than either side has.
        The result keeps ``self``'s person only if nothing changed; when the capabilities or the person differ it is
        nobody in particular (never the higher record's person) and carries the lower side's basis."""
        caps = self.caps & other.caps
        if caps == self.caps and other.person == self.person:
            return self
        lower = other if caps != self.caps else self
        prof = lower.profile
        return TurnAccess(prof, caps, self.device_profile, lower.basis, None, lower.reason)


def device_access(cfg: IdentityConfig) -> TurnAccess:
    return TurnAccess(cfg.device_profile.base, PROFILES[cfg.device_profile.base], cfg.device_profile, "device",
                      None, "device_profile")


def _standing(cfg: IdentityConfig, label: str, role: Role) -> str:
    return cfg.standing.get(label) or ROLE_PROFILE[role]


def _other_adult_not_owner(cfg: IdentityConfig, d: Decision, *, adult_pure: bool, roles: Mapping[str, Role]) -> bool:
    """A pure match for ANOTHER enrolled adult: the owner is not verified, so owner standing is not kept even when the
    owner's own windows are too noisy to prove a mismatch (continuous speech has no noise floor to read)."""
    return bool(adult_pure and cfg.owner and cfg.owner in roles and d.label != cfg.owner)


def _owner_clearly_absent(cfg: IdentityConfig, d: Decision, roles: Mapping[str, Role], policy: Policy) -> bool:
    """True if some speech window is clearly not the enrolled owner: the owner's score is well below the threshold,
    the window is clean enough (signal to noise) and was scored at all. Low scores in noisy or quiet audio are NOT a
    confident mismatch and never count here."""
    if not cfg.owner or cfg.owner not in roles or d.evidence is None:
        return False
    for w in d.evidence.windows:
        s = w.score(cfg.owner)
        if s is None or w.snr_db < cfg.min_snr_db:
            continue
        if s <= policy.threshold_for(w.seconds) - cfg.owner_margin:
            return True
    return False


def enforce_access(cfg: IdentityConfig, d: Decision | None, roles: Mapping[str, Role], policy: Policy) -> TurnAccess:
    """The access the switches give this voice result. ``d`` None (no evidence at all) is an unknown voice."""
    base = device_access(cfg)
    dp = cfg.device_profile
    if dp == DeviceProfile.CHILD:
        return base  # a child device is never raised, and is already the lowest named tier
    if d is None:
        d = Decision.fail_closed("no_evidence")
    adult_pure = d.evidence is not None and d.evidence.adult_pure and d.tier == Tier.ADULT and d.label is not None \
        and roles.get(d.label) == Role.ADULT
    if dp == DeviceProfile.SHARED:
        if cfg.raise_on_adult_match and adult_pure and d.label is not None:
            prof = _standing(cfg, d.label, Role.ADULT)
            caps = base.caps | (PROFILES[prof] & dp.ceiling)
            return TurnAccess(prof, caps, dp, "voice_raise", d.label, "adult_match_pure")
        return base
    # personal device: a voice may only lower
    if cfg.degrade_on_non_owner and (_owner_clearly_absent(cfg, d, roles, policy) or _other_adult_not_owner(cfg, d, adult_pure=adult_pure, roles=roles)):
        # another enrolled adult is a known person but not this device's owner; anyone else is unknown
        return base.lower_to("household" if adult_pure else "unknown", "voice_lower", d.label if adult_pure else None,
                             "clear_non_owner" if not adult_pure else "not_the_owner")
    if adult_pure:
        return base
    if cfg.degrade_on_non_adult:
        # An enrolled profile this store has no role for is never assumed adult.
        non_adult = [n for n in d.plausible if roles.get(n, Role.CHILD) != Role.ADULT]
        if non_adult:
            by_role = min((roles.get(n, Role.CHILD) for n in non_adult), key=lambda r: ROLE_PROFILE_ORDER[r])
            by_tier = {Tier.RESTRICTED: Role.CHILD, Tier.TEEN: Role.TEEN}.get(d.tier, Role.ADULT)  # the decision's own tier
            low = min((by_role, by_tier), key=lambda r: ROLE_PROFILE_ORDER[r])
            who = d.label if d.label in non_adult else None
            return base.lower_to(ROLE_PROFILE[low], "voice_lower", who, "non_adult_match")
    if (cfg.degrade_on_non_adult or cfg.degrade_on_non_owner) and cfg.unknown_voice == UnknownVoice.RESTRICT:
        return base.lower_to("unknown", "voice_lower", None, f"unknown_voice:{d.reason}")
    return base


ROLE_PROFILE_ORDER = {Role.CHILD: 0, Role.TEEN: 1, Role.ADULT: 2}


@dataclass(frozen=True)
class Resolution:
    applied: TurnAccess  # what the turn actually gets
    would_be: TurnAccess | None  # learn mode: what enforce would have given (logged only)


def resolve_access(cfg: IdentityConfig, d: Decision | None, roles: Mapping[str, Role], policy: Policy) -> Resolution:
    """off: the device profile, voice ignored. learn: the device profile, with the enforce result recorded beside it.
    enforce: the switches apply."""
    if cfg.mode == IdentityMode.OFF:
        return Resolution(device_access(cfg), None)
    enforced = enforce_access(cfg, d, roles, policy)
    if cfg.mode == IdentityMode.LEARN:
        return Resolution(device_access(cfg), enforced)
    return Resolution(enforced, None)


def restore_via_factor(access: TurnAccess, cfg: IdentityConfig, factor: "Any", *, device: str = "") -> TurnAccess:
    """The non-voice recovery path: an owner the voice did not recognise (a cold, noise, a new microphone) confirms
    on another channel and gets the device profile back for THIS turn. Fails (returns ``access``) on any error."""
    if access.basis != "voice_lower":
        return access
    try:
        ok = bool(factor.confirm("restore_device_tier", device=device, person=cfg.owner))
    except Exception:
        log.exception("second factor failed while restoring a tier")
        return access
    if not ok:
        return access
    return TurnAccess(device_access(cfg).profile, device_access(cfg).caps, access.device_profile, "restored",
                      cfg.owner, "second_factor")


# ---------------------------------------------------------------------------------------------- decision record

RECORD_SCHEMA = "identity-decision/1"


def decision_record(cfg: IdentityConfig, device: str, d: Decision | None, res: Resolution, *,
                    ts: datetime.datetime | None = None) -> dict[str, Any]:
    """One shadow/enforce log row. NO text, NO audio, NO embedding. ``person`` is a profile name from the household
    config; the row is as sensitive as that config."""
    ev = d.evidence if d is not None else None
    return {
        "schema": RECORD_SCHEMA,
        "ts": (ts or datetime.datetime.now(datetime.UTC)).isoformat(timespec="milliseconds"),
        "device": device,
        "mode": cfg.mode.value,
        "device_profile": cfg.device_profile.value,
        "switches": {"degrade_on_non_adult": cfg.degrade_on_non_adult, "degrade_on_non_owner": cfg.degrade_on_non_owner,
                     "raise_on_adult_match": cfg.raise_on_adult_match, "unknown_voice": cfg.unknown_voice.value},
        "voice": None if d is None else {
            "reason": d.reason, "tier": d.tier.name.lower(), "person": d.label,
            "confidence": _num(d.confidence), "margin": _num(d.margin_to_next),
            "windows": len(ev.windows) if ev else 0, "adult_pure": bool(ev and ev.adult_pure)},
        "applied_profile": res.applied.profile, "applied_basis": res.applied.basis,
        "would_be_profile": res.would_be.profile if res.would_be else None,
    }


def _num(x: float) -> float | None:
    return round(float(x), 4) if math.isfinite(x) else None


class DecisionLog:
    """JSONL, owner-only (0600), outside any git checkout. Writes nothing in mode off."""

    def __init__(self, path: Path | str, mode: IdentityMode) -> None:
        self.mode = mode
        self.path = assert_outside_git(Path(path)) if mode != IdentityMode.OFF else Path(path)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        if self.mode == IdentityMode.OFF:
            return
        line = json.dumps(record, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError as e:
            log.warning("identity decision log write failed: %s", e)
