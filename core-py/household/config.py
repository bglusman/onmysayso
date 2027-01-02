"""Household JSON configuration loader and typed config objects.

Reads the language-neutral household suite config file (``--config PATH``), validates schema fields, strips any
trailing ``/v1`` from OpenAI-compatible LLM URLs, and builds ``web_client.devices.Device`` records with raw 32-byte
SHA-256 digests for constant-time authentication. Token digests and API credentials are excluded from ``repr``.
"""

from __future__ import annotations

import datetime
import enum
import ipaddress
import json
import logging
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from onmysayso_books.shelf import ShelfConfig, parse_shelf
from onmysayso_client.settings import (
    STT_KEYS, TTS_KEYS, SttSettings, TtsSettings, on_house_network, stt_settings, tts_settings,
)
from onmysayso_memory.memory import MODES
from onmysayso_programs.types import DEFAULT_LIMITS, ProgramLimits
from onmysayso_tools.announce import AnnounceConfig
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, TARGET_PICKERS, validate_skill_settings
from onmysayso_tools.media import MediaConfig, parse_tv
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap
from onmysayso_voice.stt_hints import clean_words
from web_client.devices import Device

from household.mcp_config import DEFAULT_MAX_TOOLS, DEFAULT_TIMEOUT_S, McpConfig, McpServerConfig, McpToolConfig, Users, Who
from household.gateway import MAX_TURN_WINDOW, caps_for, high_harm_names, is_voice_newcomer_account, validate_caps_grant
from household.policy_engine import DECISION_NAMES, PolicyEngine, PolicySpec, validate_policies
from household.policy_lua import default_policy_engines
from household.questions import BareStop
from household.wait_line import DEFAULT_AFTER_S

_S = TypeVar("_S")

log = logging.getLogger(__name__)
gw_log = logging.getLogger("core_py.gateway")

_GATEWAY_KEYS = frozenset({
    "attested_adult_caps",
    "demote_below",
    "demote_after_consecutive",
    "demote_hard_below",
    "identify_min_score",
    "allow_voice_newcomers",
    "voice_newcomer_default_kind",
    "voice_newcomers_can_manage",
})
_MEMORY_KEYS = frozenset({
    "zones_path",
    "people_path",
    "allow_honcho",
})
_ANNOUNCE_KEYS = frozenset({
    "mode",
    "notify",
    "tts_engine",
    "media_player",
    "when_busy",
    "media_interrupt",
    "late_after_s",
    "room_aliases",
})
_PROGRAMS_KEYS = frozenset({
    "max_runtime_s",
    "max_tool_calls",
    "max_sleep_s",
    "max_instructions",
    "foreground_s",
    "background_s",
    "background_per_person",
})
_BOOKS_KEYS = frozenset({"url", "user", "password_env"})
_WEATHER_KEYS = frozenset({"source", "place", "units"})


DEFAULT_FOREGROUND_S = 4.0
DEFAULT_BACKGROUND_S = 600.0
DEFAULT_PER_PERSON = 2
DEFAULT_PLACE = "home"
_PLACE_NAME_RE = re.compile(r"[a-z][a-z0-9_-]*")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class AnnounceMode(enum.StrEnum):
    """Closed vocabulary of timer announcement delivery modes (no ``both`` mode)."""

    WS_ONLY = "ws_only"
    WS_THEN_HA = "ws_then_ha"
    HA_ONLY = "ha_only"


def normalize_llm_base(url: str) -> str:
    """Strip trailing slashes and a trailing ``/v1`` so OpenAIToolChat can append ``/v1/chat/completions``."""
    base = url.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    if not base:
        raise ValueError("LLM url must not be empty")
    return base


def _parse_sha256_hex(raw: str) -> bytes:
    if not isinstance(raw, str) or len(raw) != 64:
        raise ValueError("token_sha256 must be a 64-character hex string: the SHA-256 of the device's token, not the token itself")
    try:
        digest = bytes.fromhex(raw)
    except ValueError as e:
        raise ValueError("token_sha256 must be valid hexadecimal") from e
    if len(digest) != 32:
        raise ValueError("token_sha256 must decode to 32 bytes")
    return digest


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    out = float(value)
    if not (math.isfinite(out) and out > 0):
        raise ValueError(f"{name} must be finite and greater than 0")
    return out


def _non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative number")
    out = float(value)
    if not (math.isfinite(out) and out >= 0):
        raise ValueError(f"{name} must be finite and >= 0")
    return out


def _unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in 0..1")
    out = float(value)
    if not (math.isfinite(out) and 0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be finite and in 0..1")
    return out


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be an integer > 0")
    return value


@dataclass(frozen=True)
class AttestedAccount:
    """One account that a gateway device may attest to."""

    person: str
    ceiling: str
    caps: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.person, str) or not self.person.strip():
            raise ValueError("attested account person must be a non-empty string")
        if self.ceiling not in PROFILES:
            raise ValueError(f"unknown attested account ceiling {self.ceiling!r}")
        if self.caps is not None:
            validate_caps_grant(self.caps)


@dataclass(frozen=True)
class GatewayConfig:
    """Gateway speaker attestation thresholds and default capability grant."""

    attested_adult_caps: str | tuple[str, ...] = "all_but_high_harm"
    demote_below: float = 0.15
    demote_after_consecutive: int = 2
    demote_hard_below: float | None = None
    identify_min_score: float = 0.0
    allow_voice_newcomers: bool = True
    voice_newcomer_default_kind: str = "adult"
    voice_newcomers_can_manage: bool = False

    def __post_init__(self) -> None:
        validate_caps_grant(self.attested_adult_caps)
        demote = _unit_float(self.demote_below, "gateway.demote_below")
        _unit_float(self.identify_min_score, "gateway.identify_min_score")
        if not isinstance(self.allow_voice_newcomers, bool):
            raise ValueError("gateway.allow_voice_newcomers must be boolean")
        if self.voice_newcomer_default_kind not in ("adult", "teen", "child"):
            raise ValueError("gateway.voice_newcomer_default_kind must be 'adult', 'teen', or 'child'")
        if not isinstance(self.voice_newcomers_can_manage, bool):
            raise ValueError("gateway.voice_newcomers_can_manage must be boolean")
        if isinstance(self.demote_after_consecutive, bool) or not isinstance(self.demote_after_consecutive, int):
            raise ValueError("gateway.demote_after_consecutive must be an integer >= 1")
        if self.demote_after_consecutive < 1:
            raise ValueError("gateway.demote_after_consecutive must be >= 1")
        if self.demote_after_consecutive > MAX_TURN_WINDOW:
            # The per-slot history holds the last MAX_TURN_WINDOW turns, so a longer streak could never be seen.
            raise ValueError(f"gateway.demote_after_consecutive must be <= {MAX_TURN_WINDOW}")
        if self.demote_hard_below is not None:
            hard = _unit_float(self.demote_hard_below, "gateway.demote_hard_below")
            if not (0.0 <= hard < demote <= 1.0):
                raise ValueError("gateway requires 0 <= demote_hard_below < demote_below <= 1")


DEFAULT_STT_HINT_MAX_COUNT = 128
DEFAULT_STT_HINT_MAX_BYTES = 2048


@dataclass(frozen=True)
class SttHintsConfig:
    """Configured bounds on recognition-hint lists returned in ``hello.ok``."""

    max_count: int = DEFAULT_STT_HINT_MAX_COUNT
    max_bytes: int = DEFAULT_STT_HINT_MAX_BYTES


def _parse_stt_host(raw: Any, *, dev_id: str) -> str | None:
    if raw is None:
        return None
    if (not isinstance(raw, str) or not 1 <= len(raw) <= 253 or not raw.isascii()
            or not re.fullmatch(r"[A-Za-z0-9._:\[\]-]+", raw)):
        raise ValueError(f"device {dev_id!r}: stt_host must be an ASCII hostname or IP address")
    if "[" in raw or "]" in raw:
        if not (raw.startswith("[") and raw.endswith("]")):
            raise ValueError(f"device {dev_id!r}: stt_host must be an ASCII hostname or IP address")
        try:
            ipaddress.IPv6Address(raw[1:-1])
        except ValueError as exc:
            raise ValueError(f"device {dev_id!r}: stt_host must be a valid IPv6 literal inside brackets") from exc
    elif ":" in raw:
        try:
            ipaddress.IPv6Address(raw)
        except ValueError as exc:
            raise ValueError(f"device {dev_id!r}: stt_host must not include a port") from exc
    return raw


def _parse_speech(raw: Any, name: str, keys: frozenset[str], parse: Callable[[dict[str, Any], list[str]], _S]) -> _S | None:
    """The ``stt`` or ``tts`` section, written as in a satellite's file; None when it is not there."""
    if raw is None:
        return None
    section = _keys(raw, set(keys), name=name)
    errors: list[str] = []
    settings = parse({name: section}, errors)
    if errors:
        raise ValueError("; ".join(errors))
    return settings


def _parse_stt_hints(raw: Any) -> SttHintsConfig:
    if raw is None:
        return SttHintsConfig()
    if not isinstance(raw, dict):
        raise ValueError("stt_hints must be an object with optional max_count and max_bytes")
    if extra := set(raw) - {"max_count", "max_bytes"}:
        raise ValueError(f"unknown stt_hints key(s): {sorted(extra)}")
    max_count = raw.get("max_count", DEFAULT_STT_HINT_MAX_COUNT)
    max_bytes = raw.get("max_bytes", DEFAULT_STT_HINT_MAX_BYTES)
    if type(max_count) is not int or max_count < 0:
        raise ValueError("stt_hints.max_count must be a non-negative integer")
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("stt_hints.max_bytes must be a non-negative integer")
    return SttHintsConfig(max_count=max_count, max_bytes=max_bytes)


@dataclass(frozen=True)
class DeviceRecord:
    """One paired device entry from the household config."""

    device_id: str
    token_sha256: bytes = field(repr=False)
    user: str | None
    ceiling: str
    default_mode: str = "normal"
    gateway: bool = False
    attested_accounts: Mapping[str, AttestedAccount] = field(default_factory=dict)
    place: str = DEFAULT_PLACE
    stt_host: str | None = None  # optional configured STT host; overrides client-reported hello.stt_host

    def __post_init__(self) -> None:
        if not self.device_id:
            raise ValueError("device_id must not be empty")
        if len(self.token_sha256) != 32:
            raise ValueError("token_sha256 must be 32 bytes")
        if self.default_mode not in MODES:
            raise ValueError(f"unknown default_mode {self.default_mode!r}")
        if self.user is not None and not self.user.strip():
            raise ValueError(f"device {self.device_id!r}: user must be a non-empty name or null")
        if self.ceiling not in PROFILES:
            raise ValueError(f"device {self.device_id!r}: unknown ceiling {self.ceiling!r}")
        if self.ceiling in ("household", "guest") and self.user is not None:
            raise ValueError(f"device {self.device_id!r}: a {self.ceiling} ceiling must not name a user")
        if self.ceiling == "adult" and self.user is None:
            raise ValueError(f"device {self.device_id!r}: an adult ceiling needs a user")
        if not isinstance(self.gateway, bool):
            raise ValueError("gateway must be boolean")
        if self.gateway:
            if self.user is not None:
                raise ValueError(f"gateway device {self.device_id!r} requires user=null")
            if self.ceiling != "unknown":
                raise ValueError(f"gateway device {self.device_id!r} requires ceiling='unknown'")
            if not self.attested_accounts:
                raise ValueError(f"gateway device {self.device_id!r} requires non-empty attested_accounts")
            for acct in self.attested_accounts:
                if (not isinstance(acct, str) or not 1 <= len(acct) <= 128 or not acct.strip()
                        or acct != acct.lower() or any(ord(ch) < 32 or ord(ch) == 127 for ch in acct)):
                    raise ValueError(f"gateway device {self.device_id!r}: account keys must be lowercase 1..128 chars")
                if is_voice_newcomer_account(acct) is not None:
                    raise ValueError(f"gateway device {self.device_id!r}: account key {acct!r} uses the reserved voice-newcomer format")
        elif self.attested_accounts:
            raise ValueError(f"non-gateway device {self.device_id!r} must not set attested_accounts")

    def to_web_device(self) -> Device:
        """Convert to ``web_client.devices.Device`` for protocol handshake and constant-time auth."""
        shared = self.ceiling == "guest" or self.user is None
        mode = self.default_mode
        return Device(
            device_id=self.device_id,
            token_sha256=self.token_sha256,
            user=self.user,
            shared=shared,
            child=self.ceiling == "child",
            default_mode=mode,
            gateway=self.gateway,
        )


@dataclass(frozen=True)
class LLMEndpoint:
    """An OpenAI-compatible chat completions endpoint."""

    url: str
    model: str
    prefer: bool = False
    api_key: str | None = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)  # what this server wants besides the usual
    body: Mapping[str, Any] = field(default_factory=dict, repr=False)  # added to every request; null leaves a usual field out
    private_capable: bool | None = field(default=None, repr=False)  # None: infer via on_house_network

    @property
    def base_url(self) -> str:
        return normalize_llm_base(self.url)


def endpoint_is_private_capable(endpoint: LLMEndpoint) -> bool:
    """Whether ``endpoint`` may receive private turns and private memories.

    An explicit ``private_capable`` flag always wins. When omitted, the endpoint has to be at home.
    """
    if endpoint.private_capable is not None:
        return endpoint.private_capable
    return endpoint_is_at_home(endpoint)


def endpoint_is_at_home(endpoint: LLMEndpoint) -> bool:
    """Whether the address of ``endpoint`` is on the house network. ``private_capable`` does not count here: it may be set
    for a model that a company runs, which is not where words "kept at home" may go.

    Reuses ``onmysayso_client.settings.on_house_network`` on ``endpoint.base_url`` (rejecting trailing-dot single-label
    TLDs such as ``http://ai./v1``).
    """
    base = endpoint.base_url
    try:
        host = (urlsplit(base).hostname or "").strip()
    except ValueError:
        return False
    if not host or host.endswith("."):
        return False
    return on_house_network(base)


@dataclass(frozen=True)
class HAConfig:
    """Home Assistant REST endpoint settings."""

    url: str
    token: str | None = field(default=None, repr=False)
    dry_run: bool = False
    via_curl: bool = False  # a launchd Python may be refused the LAN by macOS; /usr/bin/curl can (HaClient._curl)
    home_tool: bool = False
    home_refresh_s: float = 600.0


@dataclass(frozen=True)
class PlaceConfig:
    """One place served by the core: its own Home Assistant, speakers, forecast, timezone, and optional end date."""

    name: str
    ha: HAConfig | None = None
    media: MediaSettings | None = None
    weather: WeatherConfig = field(default_factory=lambda: WeatherConfig())
    timezone: str | None = None
    until: datetime.date | None = None


@dataclass(frozen=True)
class MemoryConfig:
    """Memory zones and household roster file paths (paths only, no secrets)."""

    zones_path: Path
    people_path: Path
    allow_honcho: bool = False

    def __post_init__(self) -> None:
        if not str(self.zones_path).strip():
            raise ValueError("memory.zones_path must be a non-empty path")
        if not str(self.people_path).strip():
            raise ValueError("memory.people_path must be a non-empty path")
        if not isinstance(self.allow_honcho, bool):
            raise ValueError("memory.allow_honcho must be boolean")


@dataclass(frozen=True)
class CoreAnnounceConfig:
    """Validated core ``announce`` section: delivery mode, HA targets, and late threshold."""

    mode: AnnounceMode = AnnounceMode.WS_THEN_HA
    targets: AnnounceConfig = field(default_factory=AnnounceConfig)
    late_after_s: float = 30.0
    room_aliases: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProgramsConfig:
    """Validated core sandboxed Lua execution limits."""

    max_runtime_s: float = DEFAULT_LIMITS.max_runtime_s
    max_tool_calls: int = DEFAULT_LIMITS.max_tool_calls
    max_sleep_s: float = DEFAULT_LIMITS.max_sleep_s
    max_instructions: int = DEFAULT_LIMITS.max_instructions
    foreground_s: float = DEFAULT_FOREGROUND_S  # one that takes longer goes on after the turn ...
    background_s: float = DEFAULT_BACKGROUND_S  # ... for at most this long in all, its sleeps included; 0: it ends with the turn
    background_per_person: int = DEFAULT_PER_PERSON

    def __post_init__(self) -> None:
        _positive_float(self.foreground_s, "programs.foreground_s")
        _non_negative_float(self.background_s, "programs.background_s")
        _positive_int(self.background_per_person, "programs.background_per_person")
        _positive_float(self.max_runtime_s, "programs.max_runtime_s")
        _non_negative_int(self.max_tool_calls, "programs.max_tool_calls")
        _positive_float(self.max_sleep_s, "programs.max_sleep_s")
        _positive_int(self.max_instructions, "programs.max_instructions")

    def to_limits(self) -> ProgramLimits:
        """Build a ``ProgramLimits`` instance using these validated overrides."""
        return ProgramLimits(
            max_runtime_s=self.max_runtime_s,
            max_tool_calls=self.max_tool_calls,
            max_sleep_s=self.max_sleep_s,
            max_instructions=self.max_instructions,
        )

    def background_limits(self) -> ProgramLimits | None:
        """For one that may go on after its turn, its time within the turn included; None: none may."""
        if self.background_s == 0:
            return None
        return replace(self.to_limits(), max_runtime_s=self.background_s, max_sleep_s=self.background_s)


@dataclass(frozen=True)
class DebugConfig:
    """Validated core ``debug`` section. ``save_requests`` writes what people say to disk, so it is off unless asked for.
    ``save_everyone``: also the turns of guests, of voices that are not recognized and of speakers whose turns memory does not
    keep. Never off-the-record ones. A household that turns it on tells the people who can be heard."""

    save_requests: bool = False
    keep_days: int = 7
    save_everyone: bool = False


_DEBUG_KEYS = frozenset({"save_requests", "keep_days", "save_everyone"})
_DECISIONS_KEYS = frozenset({
    "router", "routes", "target_picker", "local", "addressed",
    "addressed_wake_threshold", "addressed_followup_threshold", "addressed_run",
    "skill_order", "skill_words", "offer_timeout_s",
})
_DECISION_ROUTERS = ("auto", "off", "gemini-decision-2", "local")
_ADDRESSED_MODES = ("off", "log", "on")
_ADDRESSED_RUN_MODES = ("parallel", "serial")
_SKILL_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
DEFAULT_OFFER_TIMEOUT_S = 0.8
DEFAULT_DECISION_ROUTES: tuple[str, ...] = BUILTIN_ROUTE_NAMES  # every built-in group


@dataclass(frozen=True)
class DecisionsConfig:
    """Validated core ``decisions`` section: where fixed-choice decision points run (separate from LLM endpoints).

    With ``target_picker="model"`` (default), enabled route groups may send eligible offered target names to the
    decision model on permitted turns; ``"exact"`` sends no target names.
    ``addressed`` controls ignoring satellite speech not meant for the assistant (``off`` | ``log`` | ``on``).
    ``addressed_run`` controls whether the addressed check and skill route decision run in ``parallel`` or ``serial``.
    """

    router: str = "auto"
    routes: tuple[str, ...] = DEFAULT_DECISION_ROUTES
    target_picker: str = "model"
    local: LLMEndpoint | None = None
    addressed: str = "log"
    addressed_wake_threshold: float = 0.05
    addressed_followup_threshold: float = 0.30
    addressed_run: str = "parallel"
    skill_order: tuple[str, ...] = ()
    skill_words: Mapping[str, str] = field(default_factory=dict)
    offer_timeout_s: float = DEFAULT_OFFER_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.router not in _DECISION_ROUTERS:
            raise ValueError(f"decisions.router must be one of {_DECISION_ROUTERS}")
        if not isinstance(self.routes, tuple) or not all(isinstance(r, str) and r in BUILTIN_ROUTE_NAMES for r in self.routes):
            raise ValueError(f"decisions.routes entries must be in {BUILTIN_ROUTE_NAMES}")
        if self.target_picker not in TARGET_PICKERS:
            raise ValueError(f"decisions.target_picker must be one of {TARGET_PICKERS}")
        if self.addressed not in _ADDRESSED_MODES:
            raise ValueError(f"decisions.addressed must be one of {_ADDRESSED_MODES}")
        if self.addressed_run not in _ADDRESSED_RUN_MODES:
            raise ValueError(f"decisions.addressed_run must be one of {_ADDRESSED_RUN_MODES}")
        _unit_float(self.addressed_wake_threshold, "decisions.addressed_wake_threshold")
        _unit_float(self.addressed_followup_threshold, "decisions.addressed_followup_threshold")
        if not isinstance(self.skill_order, tuple) or not all(isinstance(s, str) and _SKILL_NAME_RE.fullmatch(s) for s in self.skill_order):
            raise ValueError("decisions.skill_order must contain valid skill names")
        if not isinstance(self.skill_words, Mapping) or not all(
            isinstance(w, str) and w.strip() and isinstance(s, str) and _SKILL_NAME_RE.fullmatch(s)
            for w, s in self.skill_words.items()
        ):
            raise ValueError("decisions.skill_words must map non-empty phrases to valid skill names")
        _positive_float(self.offer_timeout_s, "decisions.offer_timeout_s")


def _parse_decisions(raw: Any, *, environ: Mapping[str, str]) -> DecisionsConfig:
    if raw is None:
        return DecisionsConfig()
    if not isinstance(raw, dict):
        raise ValueError("decisions must be an object")
    if extra := set(raw) - _DECISIONS_KEYS:
        raise ValueError(f"unknown decisions config key(s): {sorted(extra)}")
    router = raw.get("router", "auto")
    if not isinstance(router, str) or router not in _DECISION_ROUTERS:
        raise ValueError(f"decisions.router must be one of {_DECISION_ROUTERS}")
    raw_routes = raw.get("routes", DEFAULT_DECISION_ROUTES)
    if not isinstance(raw_routes, (list, tuple)) or not all(isinstance(r, str) for r in raw_routes):
        raise ValueError("decisions.routes must be a list of route group names")
    routes = tuple(dict.fromkeys(raw_routes))
    if unknown := [r for r in routes if r not in BUILTIN_ROUTE_NAMES]:
        raise ValueError(f"decisions.routes contains unknown group(s): {unknown}; expected one of {BUILTIN_ROUTE_NAMES}")
    target_picker = raw.get("target_picker", "model")
    if not isinstance(target_picker, str) or target_picker not in TARGET_PICKERS:
        raise ValueError(f"decisions.target_picker must be one of {TARGET_PICKERS}")
    local_raw = raw.get("local")
    local = _parse_endpoint(local_raw, name="decisions.local", environ=environ) if local_raw is not None else None
    if local is not None:
        try:
            parts = urlsplit(local.url)
        except ValueError as exc:
            raise ValueError("decisions.local.url must be a valid URL") from exc
        if parts.username is not None or parts.password is not None:
            raise ValueError("decisions.local.url must not carry credentials (userinfo); use api_key_env")
        if not endpoint_is_private_capable(local):
            raise ValueError("decisions.local must be on the house network or set private_capable=true")
    addressed = raw.get("addressed", "log")
    if not isinstance(addressed, str) or addressed not in _ADDRESSED_MODES:
        raise ValueError(f"decisions.addressed must be one of {_ADDRESSED_MODES}")
    addressed_run = raw.get("addressed_run", "parallel")
    if not isinstance(addressed_run, str) or addressed_run not in _ADDRESSED_RUN_MODES:
        raise ValueError(f"decisions.addressed_run must be one of {_ADDRESSED_RUN_MODES}")
    wake_t = _unit_float(raw.get("addressed_wake_threshold", 0.05), "decisions.addressed_wake_threshold")
    followup_t = _unit_float(raw.get("addressed_followup_threshold", 0.30), "decisions.addressed_followup_threshold")
    raw_order = raw.get("skill_order", ())
    if not isinstance(raw_order, (list, tuple)) or not all(isinstance(s, str) and _SKILL_NAME_RE.fullmatch(s) for s in raw_order):
        raise ValueError("decisions.skill_order must be a list of valid skill names")
    skill_order = tuple(dict.fromkeys(raw_order))
    raw_words = raw.get("skill_words", {})
    if not isinstance(raw_words, dict) or not all(
        isinstance(w, str) and w.strip() and isinstance(s, str) and _SKILL_NAME_RE.fullmatch(s)
        for w, s in raw_words.items()
    ):
        raise ValueError("decisions.skill_words must map non-empty phrases to valid skill names")
    skill_words = {w.strip().lower(): s for w, s in raw_words.items()}
    offer_timeout_s = _positive_float(raw.get("offer_timeout_s", DEFAULT_OFFER_TIMEOUT_S), "decisions.offer_timeout_s")
    return DecisionsConfig(router=router, routes=routes, target_picker=target_picker, local=local,
                           addressed=addressed, addressed_wake_threshold=wake_t, addressed_followup_threshold=followup_t,
                           addressed_run=addressed_run, skill_order=skill_order, skill_words=skill_words,
                           offer_timeout_s=offer_timeout_s)


def _parse_debug(raw: Any) -> DebugConfig:
    if raw is None:
        return DebugConfig()
    if not isinstance(raw, dict):
        raise ValueError("debug must be an object")
    if extra := set(raw) - _DEBUG_KEYS:
        raise ValueError(f"unknown debug config key(s): {sorted(extra)}")
    save = raw.get("save_requests", False)
    if not isinstance(save, bool):
        raise ValueError("debug.save_requests must be boolean")
    keep_days = _positive_int(raw.get("keep_days", 7), "debug.keep_days")
    if keep_days > 365:
        raise ValueError("debug.keep_days must be at most 365")
    everyone = raw.get("save_everyone", False)
    if not isinstance(everyone, bool):
        raise ValueError("debug.save_everyone must be boolean")
    return DebugConfig(save_requests=save, keep_days=keep_days, save_everyone=everyone)


@dataclass(frozen=True)
class ToolShadowConfig:
    """Validated core ``tool_shadow`` section: a small model on the house network, asked only to see what it would have called."""

    url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 10.0  # a server that has not seen these tools yet takes several seconds


_TOOL_SHADOW_KEYS = frozenset({"url", "model", "api_key", "api_key_env", "timeout_s"})


def _parse_tool_shadow(raw: Any, *, environ: Mapping[str, str]) -> ToolShadowConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("tool_shadow must be an object")
    if extra := set(raw) - _TOOL_SHADOW_KEYS:
        raise ValueError(f"unknown tool_shadow config key(s): {sorted(extra)}")
    url = str(raw.get("url") or "").strip()
    model = str(raw.get("model") or "").strip()
    if not url or not model:
        raise ValueError("tool_shadow requires non-empty url and model")
    # By the address itself: unlike the other models, no flag makes a server elsewhere count as one at home.
    base = normalize_llm_base(url)
    if urlsplit(base).username is not None or urlsplit(base).password is not None:
        raise ValueError("tool_shadow.url must not carry credentials (userinfo); use api_key_env")
    if not on_house_network(base):
        raise ValueError("tool_shadow.url must be an address on the house network")
    return ToolShadowConfig(url=url, model=model, api_key=_secret(raw, "api_key", "api_key_env", name="tool_shadow", environ=environ),
                            timeout_s=_positive_float(raw.get("timeout_s", 10.0), "tool_shadow.timeout_s"))


@dataclass(frozen=True)
class AudiobookshelfConfig:
    url: str
    token: str = field(repr=False)
    library_id: str = ""


@dataclass(frozen=True)
class SpotifyConfig:
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)
    market: str = "US"


@dataclass(frozen=True)
class MediaSettings:
    """Validated speaker, room, music backend, and optional audio settings."""

    config: MediaConfig
    audiobookshelf: AudiobookshelfConfig | None = None
    spotify: SpotifyConfig | None = None
    ebooks: ShelfConfig | None = None


@dataclass(frozen=True)
class RecipesConfig:
    api_key: str = field(default="1", repr=False)  # TheMealDB's published test key
    file: Path | None = None  # household file, looked in first


_MEDIA_KEYS = frozenset({"speakers", "default_room", "music", "max_volume", "volume_step", "audiobookshelf", "ebooks", "aliases", "tv"})


def _parse_ha(raw: Any, *, environ: Mapping[str, str], name: str = "ha") -> HAConfig:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    ha_url = str(raw.get("url") or "").strip()
    if not ha_url:
        raise ValueError(f"{name}.url must not be empty")
    ha_tok = _secret(raw, "token", "token_env", name=name, environ=environ)
    ha_dry = raw.get("dry_run", False)
    if not isinstance(ha_dry, bool):
        raise ValueError(f"{name}.dry_run must be boolean")
    ha_curl = raw.get("via_curl", False)
    if not isinstance(ha_curl, bool):
        raise ValueError(f"{name}.via_curl must be boolean")
    ha_home_tool = raw.get("home_tool", False)
    if not isinstance(ha_home_tool, bool):
        raise ValueError(f"{name}.home_tool must be boolean")
    ha_home_refresh_s = _positive_float(raw.get("home_refresh_s", 600.0), f"{name}.home_refresh_s")
    return HAConfig(
        url=ha_url,
        token=ha_tok,
        dry_run=ha_dry,
        via_curl=ha_curl,
        home_tool=ha_home_tool,
        home_refresh_s=ha_home_refresh_s,
    )


def _parse_media(raw: Any, *, environ: Mapping[str, str], name: str = "media") -> MediaSettings | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    if extra := set(raw) - _MEDIA_KEYS:
        raise ValueError(f"unknown {name} config key(s): {sorted(extra)}")
    speakers = raw.get("speakers")
    if not isinstance(speakers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in speakers.items()):
        raise ValueError(f"{name}.speakers must map a room name to a media_player entity")
    music = raw.get("music", {})
    if not isinstance(music, dict) or set(music) - {"backend", "plex_library", "client_id_env", "client_secret_env", "market"}:
        raise ValueError(f"{name}.music must be an object with backend, and plex_library (plex) or client_id_env, "
                         "client_secret_env and market (spotify)")
    spotify: SpotifyConfig | None = None
    if music.get("backend") == "spotify":
        client_id, client_secret = (
            _secret({f"{n}_env": music.get(f"{n}_env")}, n, f"{n}_env", name=f"{name}.music", environ=environ)
            for n in ("client_id", "client_secret"))
        if not client_id or not client_secret:
            raise ValueError(f"{name}.music.client_id_env and client_secret_env are required for the spotify backend: they name "
                             "the environment variables holding the Spotify app's client ID and client secret")
        market = str(music.get("market", "US")).upper()
        if len(market) != 2 or not market.isalpha():
            raise ValueError(f"{name}.music.market must be a two-letter country code")
        spotify = SpotifyConfig(client_id=client_id, client_secret=client_secret, market=market)
    aliases = raw.get("aliases", {})
    if not isinstance(aliases, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in aliases.items()):
        raise ValueError(f"{name}.aliases must map another spoken name to a room of {name}.speakers")
    abs_raw = raw.get("audiobookshelf")
    abs_cfg: AudiobookshelfConfig | None = None
    if abs_raw is not None:
        if not isinstance(abs_raw, dict) or set(abs_raw) - {"enabled", "url", "token_env", "library_id"}:
            raise ValueError(f"{name}.audiobookshelf must be an object with enabled, url, token_env, library_id")
        enabled = abs_raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(f"{name}.audiobookshelf.enabled must be boolean")
        if enabled:
            url = str(abs_raw.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"{name}.audiobookshelf.url must be an http(s) URL")
            token = _secret({"token_env": abs_raw.get("token_env")}, "token", "token_env", name=f"{name}.audiobookshelf",
                            environ=environ)
            if not token:
                raise ValueError(f"{name}.audiobookshelf.token_env is required when audiobookshelf is enabled")
            abs_cfg = AudiobookshelfConfig(url=url, token=token, library_id=str(abs_raw.get("library_id") or ""))
    kwargs: dict[str, Any] = {}
    for key in ("max_volume", "volume_step"):
        if key in raw:
            kwargs[key] = _positive_int(raw[key], f"{name}.{key}")
    cfg = MediaConfig(
        speakers={k.strip().lower(): v for k, v in speakers.items()},
        default_room=str(raw.get("default_room") or "").strip().lower(),
        music_backend=str(music.get("backend", "none")),
        plex_library=str(music.get("plex_library", "Music")),
        audiobooks=abs_cfg is not None,
        aliases={k.strip().lower(): v.strip().lower() for k, v in aliases.items()},
        tv=parse_tv(raw.get("tv")),
        **kwargs,
    )
    return MediaSettings(config=cfg, audiobookshelf=abs_cfg, spotify=spotify, ebooks=parse_shelf(raw.get("ebooks")))


def _parse_tz(raw: Any, *, name: str = "timezone") -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty IANA timezone name")
    tz = raw.strip()
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"{name}: unknown timezone {tz!r}") from exc
    return tz


_SPEAKERS_KEY, _FORECAST_KEY = "media", "weather"
_PLACE_KEYS = frozenset({"ha", _SPEAKERS_KEY, _FORECAST_KEY, "timezone", "until"})


def _parse_places(raw: Any, *, environ: Mapping[str, str]) -> dict[str, PlaceConfig]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("places must be a non-empty object mapping place names to settings")
    out: dict[str, PlaceConfig] = {}
    for pname, spec in raw.items():
        if not isinstance(pname, str) or len(pname) > 32 or not _PLACE_NAME_RE.fullmatch(pname):
            raise ValueError(f"place name {pname!r} must be lowercase letters, digits, '-' or '_', starting with a letter")
        where = f"places.{pname}"
        if not isinstance(spec, dict):
            raise ValueError(f"{where} must be an object")
        if extra := set(spec) - _PLACE_KEYS:
            raise ValueError(f"unknown {where} config key(s): {sorted(extra)}")
        ha_raw = spec.get("ha")
        ha = _parse_ha(ha_raw, environ=environ, name=f"{where}.ha") if ha_raw is not None else None
        speakers = _parse_media(spec.get(_SPEAKERS_KEY), environ=environ, name=f"{where}.{_SPEAKERS_KEY}")
        if speakers is not None and ha is None:
            raise ValueError(f"place {pname!r}: speakers require ha")
        forecast = _parse_weather(spec.get(_FORECAST_KEY), section=f"{where}.{_FORECAST_KEY}")
        tz = _parse_tz(spec.get("timezone"), name=f"{where}.timezone")
        until_raw = spec.get("until")
        until: datetime.date | None = None
        if until_raw is not None:
            if not isinstance(until_raw, str) or not _DATE_RE.fullmatch(until_raw):
                raise ValueError(f"{where}.until must be a date in YYYY-MM-DD format")
            try:
                until = datetime.date.fromisoformat(until_raw)
            except ValueError as exc:
                raise ValueError(f"{where}.until is not a valid date: {until_raw!r}") from exc
        out[pname] = PlaceConfig(pname, ha, speakers, forecast, tz, until)
    return out


def _parse_recipes(raw: Any) -> RecipesConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"enabled", "backend", "api_key", "file"}:
        raise ValueError("recipes must be an object with enabled, backend, api_key, file")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("recipes.enabled must be boolean")
    if raw.get("backend", "themealdb") != "themealdb":
        raise ValueError("recipes.backend must be 'themealdb'")
    if not enabled:
        return None
    file = raw.get("file")
    if file is not None and (not isinstance(file, str) or not file.strip()):
        raise ValueError("recipes.file must be the path of a JSON file with the household's recipes")
    return RecipesConfig(api_key=str(raw.get("api_key") or "1"), file=Path(file).expanduser() if file else None)


@dataclass(frozen=True)
class PolicyConfig:
    """Validated core ``policy`` section: optional policy directory and per-decision policy specs."""

    dir: Path | None = None
    decisions: Mapping[str, PolicySpec] = field(default_factory=dict)


def _load_config_json(text: str) -> Any:
    """The file as JSON. A key written twice is refused where it could drop a policy silently: in the ``policy`` section,
    or the section itself. Elsewhere the last one wins, as before."""
    repeated: list[tuple[dict[str, Any], str]] = []

    def collect(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                repeated.append((out, key))
            out[key] = value
        return out

    data = json.loads(text, object_pairs_hook=collect)
    inside: set[int] = set()
    todo = [data.get("policy")] if isinstance(data, dict) else []
    while todo:
        value = todo.pop()
        if isinstance(value, dict):
            inside.add(id(value))
            todo.extend(value.values())
        elif isinstance(value, list):
            todo.extend(value)
    for obj, key in repeated:
        if id(obj) in inside or (obj is data and key == "policy"):
            raise ValueError(f"duplicate JSON key: {key!r}")
    return data


def _read_policy_file(policy_dir: Path | None, file_raw: Any, *, name: str) -> str:
    where = f"policy.decisions.{name}.file"
    if not isinstance(file_raw, str) or not file_raw.strip():
        raise ValueError(f"{where} must be a non-empty relative path")
    if policy_dir is None:
        raise ValueError(f"policy.dir is required for {where}")
    if file_raw.startswith("~") or Path(file_raw).is_absolute():
        raise ValueError(f"{where} escapes policy.dir: {file_raw!r}")
    try:
        resolved = (policy_dir / file_raw).resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{where} is invalid: {exc}") from exc
    if not resolved.is_relative_to(policy_dir):
        raise ValueError(f"{where} escapes policy.dir: {file_raw!r}")
    if not resolved.exists() or not resolved.is_file():
        kind = "does not exist" if not resolved.exists() else "is not a regular file"
        raise ValueError(f"{where} {kind}: {file_raw!r}")
    try:
        return resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{where} is unreadable: {exc}") from exc


def _parse_policy(raw: Any, *, config_dir: Path | None, engines: Mapping[str, PolicyEngine] | None) -> PolicyConfig:
    if raw is None:
        return PolicyConfig()
    raw = _keys(raw, {"dir", "decisions"}, name="policy")
    resolved_engines = default_policy_engines() if engines is None else engines
    available = {"builtin", *resolved_engines}
    policy_dir: Path | None = None
    if (dir_raw := raw.get("dir")) is not None:
        if not isinstance(dir_raw, str) or not dir_raw.strip():
            raise ValueError("policy.dir must be a non-empty directory path")
        dir_path = Path(dir_raw.strip()).expanduser()
        if not dir_path.is_absolute() and config_dir is not None:
            dir_path = config_dir / dir_path
        try:
            policy_dir = dir_path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"policy.dir must be an existing directory: {dir_raw!r}") from exc
        if not policy_dir.is_dir():
            raise ValueError(f"policy.dir must be an existing directory: {dir_raw!r}")
    raw_decisions = raw.get("decisions")
    if raw_decisions is None:
        return PolicyConfig(dir=policy_dir)
    if not isinstance(raw_decisions, dict):
        raise ValueError("policy.decisions must be an object")
    if unknown := set(raw_decisions) - DECISION_NAMES:
        raise ValueError(f"unknown policy decision(s): {sorted(unknown)}")
    specs: dict[str, PolicySpec] = {}
    for name, entry in raw_decisions.items():
        where = f"policy.decisions.{name}"
        entry = _keys(entry, {"engine", "file", "delegates"}, name=where)
        engine = entry.get("engine")
        if not isinstance(engine, str) or not engine.strip():
            raise ValueError(f"{where}.engine must be a non-empty string")
        if engine not in available:
            raise ValueError(f"{where}: unknown engine {engine!r} (not available)")
        delegates_raw = entry.get("delegates", [])
        if not isinstance(delegates_raw, list) or not all(isinstance(d, str) and d for d in delegates_raw):
            raise ValueError(f"{where}.delegates must be a list of strings")
        delegates = tuple(dict.fromkeys(delegates_raw))
        if engine == "builtin":
            if entry.get("file") is not None:
                raise ValueError(f"{where}: builtin engine does not use a file")
            if delegates:
                raise ValueError(f"{where}: builtin engine does not take delegates")
            specs[name] = PolicySpec(engine="builtin")
        else:
            specs[name] = PolicySpec(engine=engine, source=_read_policy_file(policy_dir, entry.get("file"), name=name),
                                     delegates=delegates)
    validated = validate_policies(specs, available_engines=available)
    return PolicyConfig(dir=policy_dir, decisions={k: v for k, v in validated.items() if k in specs})


@dataclass(frozen=True)
class PersonStyle:
    """How one person is talked to. ``style`` and ``ask_first`` are preferences; only ``memory`` grants something."""

    style: str = ""  # added to the model's instructions, in the household's own words
    ask_first: bool = False  # ask what they think before telling them, until they turn it off for a while
    memory: bool = False  # for a child, whose profile has none: remember what they say, for them alone
    words: tuple[str, ...] = ()  # private recognition-hint words for this person (never read aloud, never authority)


@dataclass(frozen=True)
class GatheringConfig:
    """Validated optional gathering groundwork settings (off by default)."""

    enabled: bool = False


def _parse_gathering(raw: Any) -> GatheringConfig:
    if raw is None:
        return GatheringConfig()
    if not isinstance(raw, dict):
        raise ValueError("gathering must be an object")
    extra = set(raw) - {"enabled"}
    if extra:
        raise ValueError(f"unknown gathering config key(s): {sorted(extra)}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("gathering.enabled must be boolean")
    return GatheringConfig(enabled=enabled)


@dataclass(frozen=True)
class WeatherPlace:
    """Household place for Open-Meteo (coordinates sent rounded to one decimal, ~10 km)."""

    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class WeatherConfig:
    """Validated forecast source settings (default: ``auto``, no place)."""

    source: str = "auto"
    place: WeatherPlace | None = None
    units: str = "metric"  # of Open-Meteo; Home Assistant answers in its own

    def startup_note(self, *, ha_ready: bool) -> str | None:
        if self.source == "off":
            return "forecast: off (source is 'off')"
        if self.source == "open_meteo" and self.place is None:
            return "forecast: open_meteo selected but place is not set; nothing will leave the house"
        if self.source == "auto" and not ha_ready and self.place is None:
            return "forecast: no Home Assistant token and no place set"
        return None

    def as_dict(self) -> dict[str, Any]:
        place = None if self.place is None else {
            "name": self.place.name, "latitude": self.place.latitude, "longitude": self.place.longitude,
        }
        return {"source": self.source, "place": place, "units": self.units}


def _coord(value: Any, name: str, bound: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in {-bound:g}..{bound:g}")
    out = float(value)
    if not (math.isfinite(out) and -bound <= out <= bound):
        raise ValueError(f"{name} must be finite and in {-bound:g}..{bound:g}")
    return out


def _parse_weather(raw: Any, *, section: str = "weather") -> WeatherConfig:
    if raw is None:
        return WeatherConfig()
    where = section
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be an object")
    if extra := set(raw) - _WEATHER_KEYS:
        raise ValueError(f"unknown {where} config key(s): {sorted(extra)}")
    sources = ("auto", "home_assistant", "open_meteo", "off")
    source = raw.get("source", "auto")
    if not isinstance(source, str) or source not in sources:
        raise ValueError(f"{where}.source must be one of {sources}")
    units = raw.get("units", "metric")
    if units not in ("metric", "imperial"):
        raise ValueError(f"{where}.units must be 'metric' or 'imperial'")
    place_raw = raw.get("place")
    if place_raw is None:
        return WeatherConfig(source=source, units=units)
    pwhere = f"{where}.place"
    if not isinstance(place_raw, dict):
        raise ValueError(f"{pwhere} must be an object with name, latitude and longitude")
    if extra := set(place_raw) - {"name", "latitude", "longitude"}:
        raise ValueError(f"unknown {pwhere} key(s): {sorted(extra)}")
    name = place_raw.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
        raise ValueError(f"{pwhere}.name must be a non-empty string of at most 100 characters")
    lat = _coord(place_raw.get("latitude"), f"{pwhere}.latitude", 90.0)
    lon = _coord(place_raw.get("longitude"), f"{pwhere}.longitude", 180.0)
    return WeatherConfig(source=source, place=WeatherPlace(name=name.strip(), latitude=lat, longitude=lon), units=units)


@dataclass(frozen=True)
class BooksConfig:
    """Validated core ``books`` section for Booklore access (off when omitted)."""

    url: str
    user: str
    password: str = field(repr=False)


@dataclass(frozen=True)
class HouseholdConfig:
    """Validated top-level household configuration."""

    version: int
    state_dir: Path
    turn_deadline_s: float
    time_scale: float
    devices: tuple[DeviceRecord, ...]
    llm: LLMEndpoint
    hosted: LLMEndpoint | None
    ha: HAConfig | None
    places: Mapping[str, PlaceConfig] = field(default_factory=dict)
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    memory: MemoryConfig | None = None
    announce: CoreAnnounceConfig | None = None
    books: BooksConfig | None = None
    programs: ProgramsConfig | None = None
    language: str | None = "English"  # the language of every reply; None = answer in the language of the question
    people: Mapping[str, PersonStyle] = field(default_factory=dict)  # by person name, the same on every device
    words: tuple[str, ...] = ()  # household recognition-hint words (never read aloud, never authority)
    stt_hints: SttHintsConfig = field(default_factory=SttHintsConfig)
    stt: SttSettings | None = None  # speech-to-text for what the core itself must hear (the web page's microphone)
    tts: TtsSettings | None = None  # the voice it answers such a turn with; None = written only
    questions_judge: str = "local"
    questions_stop: BareStop = "pause"  # what "stop" or "that's all" does when active; "end" always ends it
    questions_allow_children: bool = False
    decisions: DecisionsConfig = field(default_factory=DecisionsConfig)
    skills: Mapping[str, Any] = field(default_factory=dict)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    gathering: GatheringConfig = field(default_factory=GatheringConfig)
    media: MediaSettings | None = None  # speaker tool; None = not offered
    recipes: RecipesConfig | None = None  # None = not offered
    weather: WeatherConfig = field(default_factory=lambda: WeatherConfig())
    mcp: McpConfig | None = None  # tools of MCP servers; None = there are none
    wait_line_after_s: float = DEFAULT_AFTER_S  # a tool this slow, with nothing said yet, gets "One moment." in a call; 0 = never
    timezone: str | None = None  # IANA timezone for alarms and reminders; None = system local timezone
    tool_shadow: ToolShadowConfig | None = None  # a log-only trial of a small tool-picking model; None = off

    def __post_init__(self) -> None:
        if not self.places:
            object.__setattr__(self, "places", {
                DEFAULT_PLACE: PlaceConfig(DEFAULT_PLACE, self.ha, self.media, self.weather, self.timezone),
            })

    def web_devices(self) -> dict[str, Device]:
        return {d.device_id: d.to_web_device() for d in self.devices}

    def device_records(self) -> dict[str, DeviceRecord]:
        return {d.device_id: d for d in self.devices}


def _secret(raw: dict[str, Any], literal: str, env_key: str, *, name: str, environ: Mapping[str, str]) -> str | None:
    """A secret is either a literal (the household suite's fakes) or the NAME of an env var, never both. A named variable
    that is unset or empty is a startup error, so a deployed core cannot silently run without its key. Values never
    appear in an error."""
    lit, env_name = raw.get(literal), raw.get(env_key)
    if lit and env_name:
        raise ValueError(f"{name}: set {literal} or {env_key}, not both")
    if env_name is None:
        return str(lit) if lit else None
    if not isinstance(env_name, str) or not env_name.strip():
        raise ValueError(f"{name}.{env_key} must be an environment variable name")
    value = environ.get(env_name.strip(), "").strip()  # a line ending from a file is not part of the key
    if not value:
        raise ValueError(f"{name}.{env_key}: environment variable {env_name.strip()!r} is unset or empty")
    return value


_FIXED_HEADERS = {"authorization", "content-type", "content-length", "connection", "host", "transfer-encoding"}
_FIXED_BODY = {"model", "messages", "tools", "tool_choice", "stream"}


def _parse_endpoint(raw: Any, *, name: str, environ: Mapping[str, str]) -> LLMEndpoint:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    url = str(raw.get("url") or "").strip()
    model = str(raw.get("model") or "").strip()
    if not url or not model:
        raise ValueError(f"{name} requires non-empty url and model")
    normalize_llm_base(url)
    prefer = raw.get("prefer", False)
    if not isinstance(prefer, bool):
        raise ValueError(f"{name}.prefer must be boolean")
    private_capable = raw.get("private_capable")
    if private_capable is not None and not isinstance(private_capable, bool):
        raise ValueError(f"{name}.private_capable must be boolean")
    api_key = _secret(raw, "api_key", "api_key_env", name=name, environ=environ)
    headers, body = raw.get("headers", {}), raw.get("body", {})
    if not isinstance(headers, dict) or not all(re.fullmatch(r"[A-Za-z0-9-]+", k) and isinstance(v, str) and v.isascii() and v.isprintable()
                                                for k, v in headers.items()):
        raise ValueError(f"{name}.headers must be an object of header name to plain text")
    if taken := sorted(k for k in headers if k.lower() in _FIXED_HEADERS):
        raise ValueError(f"{name}.headers: {', '.join(taken)} cannot be set here (the model's key goes in api_key_env)")
    if not isinstance(body, dict):
        raise ValueError(f"{name}.body must be an object")
    if taken := sorted(_FIXED_BODY & set(body)):
        raise ValueError(f"{name}.body: {', '.join(taken)} cannot be set here")
    return LLMEndpoint(url=url, model=model, prefer=prefer, api_key=api_key, headers=dict(headers), body=dict(body),
                       private_capable=private_capable)


def _parse_announce(raw: Any, *, ha: HAConfig | None) -> CoreAnnounceConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("announce must be an object")
    extra = set(raw) - _ANNOUNCE_KEYS
    if extra:
        raise ValueError(f"unknown announce config key(s): {sorted(extra)}")
    if "mode" not in raw:
        mode = AnnounceMode.WS_THEN_HA
    else:
        raw_mode = raw["mode"]
        if not isinstance(raw_mode, str):
            raise ValueError("announce.mode must be 'ws_only', 'ws_then_ha', or 'ha_only'")
        try:
            mode = AnnounceMode(raw_mode.strip().lower())
        except ValueError:
            raise ValueError("announce.mode must be 'ws_only', 'ws_then_ha', or 'ha_only'") from None
    late_after_s = _non_negative_float(raw.get("late_after_s", 30.0), "announce.late_after_s")
    raw_aliases = raw.get("room_aliases", {})
    if not isinstance(raw_aliases, dict) or not all(isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip() for k, v in raw_aliases.items()):
        raise ValueError("announce.room_aliases must map a spoken room alias to a room name")
    room_aliases = {k.strip().lower(): v.strip().lower() for k, v in raw_aliases.items()}
    targets = AnnounceConfig.from_dict(raw)
    if mode != AnnounceMode.WS_ONLY:
        if ha is None:
            raise ValueError("announce requires a 'home' place with ha when announce.mode is not ws_only")
        if not ha.dry_run and not ha.token:
            raise ValueError("announce requires ha.token or ha.token_env when ha.dry_run is false")
    return CoreAnnounceConfig(mode=mode, targets=targets, late_after_s=late_after_s, room_aliases=room_aliases)


def _parse_programs(raw: Any, *, turn_deadline_s: float) -> ProgramsConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("programs must be an object")
    extra = set(raw) - _PROGRAMS_KEYS
    if extra:
        raise ValueError(f"unknown programs config key(s): {sorted(extra)}")
    max_runtime_s = (
        _positive_float(raw["max_runtime_s"], "programs.max_runtime_s")
        if "max_runtime_s" in raw
        else DEFAULT_LIMITS.max_runtime_s
    )
    max_runtime_s = min(max_runtime_s, turn_deadline_s)
    max_tool_calls = (
        _non_negative_int(raw["max_tool_calls"], "programs.max_tool_calls")
        if "max_tool_calls" in raw
        else DEFAULT_LIMITS.max_tool_calls
    )
    max_sleep_s = (
        _positive_float(raw["max_sleep_s"], "programs.max_sleep_s")
        if "max_sleep_s" in raw
        else DEFAULT_LIMITS.max_sleep_s
    )
    max_instructions = (
        _positive_int(raw["max_instructions"], "programs.max_instructions")
        if "max_instructions" in raw
        else DEFAULT_LIMITS.max_instructions
    )
    return ProgramsConfig(
        max_runtime_s=max_runtime_s,
        max_tool_calls=max_tool_calls,
        max_sleep_s=max_sleep_s,
        max_instructions=max_instructions,
        foreground_s=_positive_float(raw.get("foreground_s", DEFAULT_FOREGROUND_S), "programs.foreground_s"),
        background_s=_non_negative_float(raw.get("background_s", DEFAULT_BACKGROUND_S), "programs.background_s"),
        background_per_person=_positive_int(raw.get("background_per_person", DEFAULT_PER_PERSON), "programs.background_per_person"),
    )


def _parse_memory(raw: Any) -> MemoryConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("memory must be an object")
    extra = set(raw) - _MEMORY_KEYS
    if extra:
        raise ValueError(f"unknown memory config key(s): {sorted(extra)}")
    zones_raw = raw.get("zones_path")
    if not isinstance(zones_raw, str) or not zones_raw.strip():
        raise ValueError("memory.zones_path must be a non-empty path string")
    people_raw = raw.get("people_path")
    if not isinstance(people_raw, str) or not people_raw.strip():
        raise ValueError("memory.people_path is required when memory.zones_path is set")
    allow_honcho = raw.get("allow_honcho", False)
    if not isinstance(allow_honcho, bool):
        raise ValueError("memory.allow_honcho must be boolean")
    return MemoryConfig(
        zones_path=Path(zones_raw.strip()),
        people_path=Path(people_raw.strip()),
        allow_honcho=allow_honcho,
    )


def _parse_gateway(raw: Any) -> GatewayConfig:
    if raw is None:
        return GatewayConfig()
    if not isinstance(raw, dict):
        raise ValueError("gateway must be an object")
    extra = set(raw) - _GATEWAY_KEYS
    if extra:
        raise ValueError(f"unknown gateway config key(s): {sorted(extra)}")
    grant = validate_caps_grant(raw.get("attested_adult_caps", "all_but_high_harm"))
    demote_below = _unit_float(raw.get("demote_below", 0.15), "gateway.demote_below")
    consecutive = raw.get("demote_after_consecutive", 2)
    hard_raw = raw.get("demote_hard_below")
    hard = None if hard_raw is None else _unit_float(hard_raw, "gateway.demote_hard_below")
    identify_min = _unit_float(raw.get("identify_min_score", 0.0), "gateway.identify_min_score")
    allow_voice_newcomers = raw.get("allow_voice_newcomers", True)
    if not isinstance(allow_voice_newcomers, bool):
        raise ValueError("gateway.allow_voice_newcomers must be boolean")
    voice_kind = str(raw.get("voice_newcomer_default_kind", "adult")).strip().lower()
    if voice_kind not in ("adult", "teen", "child"):
        raise ValueError("gateway.voice_newcomer_default_kind must be 'adult', 'teen', or 'child'")
    voice_newcomers_can_manage = raw.get("voice_newcomers_can_manage", False)
    if not isinstance(voice_newcomers_can_manage, bool):
        raise ValueError("gateway.voice_newcomers_can_manage must be boolean")
    return GatewayConfig(
        attested_adult_caps=grant,
        demote_below=demote_below,
        demote_after_consecutive=consecutive,
        demote_hard_below=hard,
        identify_min_score=identify_min,
        allow_voice_newcomers=allow_voice_newcomers,
        voice_newcomer_default_kind=voice_kind,
        voice_newcomers_can_manage=voice_newcomers_can_manage,
    )


def _parse_attested_accounts(raw: Any, *, dev_id: str) -> dict[str, AttestedAccount]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"gateway device {dev_id!r} requires a non-empty attested_accounts object")
    out: dict[str, AttestedAccount] = {}
    for acct, spec in raw.items():
        if (not isinstance(acct, str) or not 1 <= len(acct) <= 128 or not acct.strip()
                or acct != acct.lower() or any(ord(ch) < 32 or ord(ch) == 127 for ch in acct)):
            raise ValueError(f"gateway device {dev_id!r}: account keys must be lowercase 1..128 chars")
        if is_voice_newcomer_account(acct) is not None:
            raise ValueError(f"gateway device {dev_id!r}: account key {acct!r} uses the reserved voice-newcomer format")
        if not isinstance(spec, dict):
            raise ValueError(f"gateway device {dev_id!r}: attested account entry must be an object")
        person = spec.get("person")
        if not isinstance(person, str) or not person.strip():
            raise ValueError(f"gateway device {dev_id!r}: attested account requires non-empty person")
        ceiling = str(spec.get("ceiling", "unknown") or "").strip().lower()  # left out: the least
        if ceiling not in PROFILES:
            raise ValueError(f"gateway device {dev_id!r}: unknown attested account ceiling {ceiling!r}")
        caps_raw = spec.get("caps")
        caps = None if caps_raw is None else validate_caps_grant(caps_raw)
        out[acct] = AttestedAccount(person=person.strip(), ceiling=ceiling, caps=caps)
    return out


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SECRET_WORDS = frozenset({"PASSWORD", "PASSWD", "PASS", "TOKEN", "SECRET", "KEY", "APIKEY"})


def _keys(raw: Any, allowed: set[str], *, name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    if extra := set(raw) - allowed:
        raise ValueError(f"{name}: unknown key(s): {sorted(extra)}")
    return raw


def _bool(raw: dict[str, Any], key: str, default: bool, *, name: str) -> bool:  # noqa: FBT001 - the default of a config key
    if not isinstance(value := raw.get(key, default), bool):
        raise ValueError(f"{name}.{key} must be boolean")
    return value


def _parse_mcp_users(raw: Any, *, name: str, known: set[str]) -> Users:
    if raw in (Who.ADULTS.value, Who.FAMILY.value):
        return Users(Who(raw))
    if not isinstance(raw, list) or not raw or not all(isinstance(p, str) for p in raw):
        raise ValueError(f'{name}.who must be "adults", "family", or a list of people')
    if unknown := set(raw) - known:
        raise ValueError(f"{name}.who: not the person of any device or attested account: {sorted(unknown)}")
    return Users(Who.NAMED, frozenset(raw))


_DEVICE_KEYS = frozenset({"device_id", "token_sha256", "user", "ceiling", "default_mode", "gateway", "attested_accounts", "place", "stt_host"})


def _parse_mcp_server(raw: Any, *, known: set[str], environ: Mapping[str, str], places: Mapping[str, PlaceConfig]) -> McpServerConfig:
    raw = _keys(raw, {"name", "command", "env", "env_from", "url", "token_env", "outside", "timeout_s", "who", "tools", "places"}, name="mcp server")
    server = raw.get("name")
    if not isinstance(server, str) or not re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", server) or len(server) > 24:
        raise ValueError("an mcp server's name must be lowercase words joined by single underscores, at most 24 characters")
    name = f"mcp server {server}"
    outside = _bool(raw, "outside", True, name=name)
    command, url, env = raw.get("command"), raw.get("url"), dict[str, str]()
    if (command is None) == (url is None):
        raise ValueError(f"{name} needs either command (a list) or url")
    token = None
    if url is not None:
        if raw.get("env") is not None or raw.get("env_from") is not None:
            raise ValueError(f"{name}: env and env_from are for a command")
        try:
            parts = urlsplit(url) if isinstance(url, str) else None
            ok = parts is not None and parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0 and url.isascii() and url.isprintable() and " " not in url
        except ValueError:
            parts, ok = None, False
        if not ok or parts is None:
            raise ValueError(f"{name}.url must be an http(s) URL")
        if parts.username is not None or parts.password is not None:
            raise ValueError(f"{name}.url must not hold a password: use token_env")
        if outside and parts.scheme != "https":
            raise ValueError(f"{name}.url must be https for a server outside the house (outside: false says that it is inside)")
        token = _secret({"token_env": raw.get("token_env")}, "token", "token_env", name=name, environ=environ)
    else:
        if raw.get("token_env") is not None:
            raise ValueError(f"{name}: token_env is for a url; use env_from for a command")
        if not isinstance(command, list) or not command or not all(isinstance(c, str) and c for c in command):
            raise ValueError(f"{name}.command must be a list: the program and its arguments")
        plain, secret = raw.get("env") or {}, raw.get("env_from") or {}
        for part in (plain, secret):
            if not isinstance(part, dict) or not all(_ENV_NAME.fullmatch(k) and isinstance(v, str) for k, v in part.items()):
                raise ValueError(f"{name}: env maps variable names to values, and env_from to the names of the core's own variables")
        if named := sorted(k for k in plain if _SECRET_WORDS & set(k.upper().split("_"))):
            raise ValueError(f"{name}.env: {named} looks like a secret: name the variable that holds it in env_from")
        env = {**plain, **{k: _secret({"v_env": v}, "v", "v_env", name=f"{name}.env_from {k}", environ=environ) or "" for k, v in secret.items()}}
    tools_raw = raw.get("tools")
    if not isinstance(tools_raw, dict):
        raise ValueError(f"{name}.tools must map the name of each allowed tool to its settings ({{}} for the defaults)")
    tools = []
    for tool, settings in tools_raw.items():
        where = f"{name}.tools.{tool}"
        settings = _keys(settings, {"changes", "ask_first", "who", "description"}, name=where)
        offered_as = f"{server}__{tool.replace('.', '_')}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", tool) or len(offered_as) > 64:
            raise ValueError(f"{where}: a tool's name may have letters, digits, '_', '-' and '.', and 64 characters with the server's name")
        changes = _bool(settings, "changes", True, name=where)
        if not changes and "ask_first" in settings:
            raise ValueError(f"{where}.ask_first is for a tool that changes something")
        description = settings.get("description", "")
        if not isinstance(description, str) or len(description) > 1000:
            raise ValueError(f"{where}.description must be text of at most 1000 characters")
        tools.append(McpToolConfig(name=tool, offered_as=offered_as, changes=changes, ask_first=_bool(settings, "ask_first", True, name=where),
                                   users=_parse_mcp_users(settings.get("who", raw.get("who", Who.ADULTS.value)), name=where, known=known),
                                   description=description.strip()))
    raw_places = raw.get("places")
    place_choices = ", ".join(sorted(places))
    if raw_places is None:
        if DEFAULT_PLACE not in places and len(places) > 1:
            raise ValueError(f"{name}.places must be set when places has multiple entries and none is {DEFAULT_PLACE!r} (choose from: {place_choices})")
        server_places = frozenset({DEFAULT_PLACE}) if DEFAULT_PLACE in places else frozenset(places)  # its only place, whatever its name
    else:
        if not isinstance(raw_places, list) or not raw_places or not all(isinstance(p, str) and p.strip() for p in raw_places):
            raise ValueError(f"{name}.places must be a non-empty list of place names")
        server_places = frozenset(p.strip() for p in raw_places)
        if unknown_p := sorted(server_places - set(places)):
            raise ValueError(f"{name}.places names unknown place(s) {unknown_p}; choose from: {place_choices}")
    return McpServerConfig(name=server, tools=tuple(tools), command=tuple(command or ()), env=env, url=url or "", token=token, outside=outside,
                           timeout_s=_positive_float(raw.get("timeout_s", DEFAULT_TIMEOUT_S), f"{name}.timeout_s"),
                           places=server_places)


def _parse_mcp(raw: Any, *, known: set[str], environ: Mapping[str, str], places: Mapping[str, PlaceConfig]) -> McpConfig | None:
    if raw is None:
        return None
    raw = _keys(raw, {"servers", "max_tools"}, name="mcp")
    if not isinstance(raw.get("servers"), list):
        raise ValueError("mcp.servers must be a list")
    servers = tuple(_parse_mcp_server(s, known=known, environ=environ, places=places) for s in raw["servers"])
    if len({s.name for s in servers}) != len(servers):
        raise ValueError("mcp.servers: two servers have the same name")
    names = [t.offered_as for s in servers for t in s.tools]
    if len(set(names)) != len(names):
        raise ValueError("mcp.servers: two tools would have the same name")
    most = _positive_int(raw.get("max_tools", DEFAULT_MAX_TOOLS), "mcp.max_tools")
    if len(names) > most:
        raise ValueError(f"mcp.servers allow {len(names)} tools and mcp.max_tools is {most}: a small model gets worse with every tool it is "
                         "offered. Allow fewer, or raise max_tools and try it out")
    return McpConfig(servers) if servers else None


def _parse_language(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"[^\W\d_][^\W\d_ ()-]*(?:[ -][^\W\d_ ()-]+){0,3}", raw.strip()) or len(raw) > 40:
        raise ValueError('language must be the name of a language, such as "English", or null to answer in the language of the question')
    return raw.strip()


def _parse_words(raw: Any, *, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"{name} must be a list of strings")
    return clean_words(raw)


def _parse_people(raw: Any, *, known: set[str]) -> dict[str, PersonStyle]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("people must be an object of person name to settings")
    out: dict[str, PersonStyle] = {}
    for name, spec in raw.items():
        if name not in known:
            raise ValueError(f"people: {name!r} is not the person of any device or attested account")
        if not isinstance(spec, dict):
            raise ValueError(f"people.{name} must be an object")
        if extra := set(spec) - {"style", "ask_first", "memory", "words"}:
            raise ValueError(f"people.{name}: unknown key(s): {sorted(extra)}")
        style, ask_first = spec.get("style", ""), spec.get("ask_first", False)
        if not isinstance(style, str) or len(style) > 1000:
            raise ValueError(f"people.{name}.style must be text of at most 1000 characters")
        if not isinstance(ask_first, bool):
            raise ValueError(f"people.{name}.ask_first must be boolean")
        if not isinstance(memory := spec.get("memory", False), bool):
            raise ValueError(f"people.{name}.memory must be boolean")
        words = _parse_words(spec.get("words"), name=f"people.{name}.words")
        out[name] = PersonStyle(style=style.strip(), ask_first=ask_first, memory=memory, words=words)
    return out


def _parse_books(raw: Any, *, environ: Mapping[str, str]) -> BooksConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("books must be an object with url, user, and password_env")
    if extra := set(raw) - _BOOKS_KEYS:
        raise ValueError(f"unknown books config key(s): {sorted(extra)}")
    from onmysayso_books.place import PlaceConfigError, validate_server_url

    raw_url = str(raw.get("url") or "").strip()
    try:
        url = validate_server_url(raw_url)
    except PlaceConfigError as exc:
        raise ValueError(f"books.url invalid: {exc}") from exc
    user = str(raw.get("user") or "").strip()
    if not user:
        raise ValueError("books.user must be a non-empty string")
    password_env = raw.get("password_env")
    if not isinstance(password_env, str) or not password_env.strip():
        raise ValueError("books.password_env must be an environment variable name")
    password = _secret({"password_env": password_env}, "password", "password_env", name="books", environ=environ)
    if not password:
        raise ValueError("books.password_env must refer to a non-empty environment variable")
    return BooksConfig(url=url, user=user, password=password)


def _parse_skills(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("skills must be an object mapping skill names to settings")
    checked: dict[str, Mapping[str, Any]] = {}
    for name, val in raw.items():
        if not isinstance(name, str) or not _SKILL_NAME_RE.fullmatch(name):
            raise ValueError(f"skills: invalid skill name {name!r}")
        if not isinstance(val, dict):
            raise ValueError(f"skills.{name} must be an object")
        checked[name] = val
    return validate_skill_settings(checked)


def parse_config(
    raw: dict[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    policy_engines: Mapping[str, PolicyEngine] | None = None,
    _config_dir: Path | None = None,
) -> HouseholdConfig:
    """Validate a decoded household JSON object into a ``HouseholdConfig``. ``environ`` defaults to ``os.environ``."""
    env = os.environ if environ is None else environ
    version = raw.get("version")
    if version != 1:
        raise ValueError(f"unsupported household config version: {version!r}")
    state_raw = raw.get("state_dir")
    if not isinstance(state_raw, str) or not state_raw.strip():
        raise ValueError("state_dir must be a non-empty path string")
    turn_deadline_s = _positive_float(raw.get("turn_deadline_s", 3.0), "turn_deadline_s")
    time_scale = _positive_float(raw.get("time_scale", 1.0), "time_scale")
    gateway = _parse_gateway(raw.get("gateway"))
    memory = _parse_memory(raw.get("memory"))
    programs = _parse_programs(raw.get("programs"), turn_deadline_s=turn_deadline_s)
    books = _parse_books(raw.get("books"), environ=env)
    recipes = _parse_recipes(raw.get("recipes"))
    has_places = "places" in raw and raw["places"] is not None
    if has_places:
        if any(raw.get(k) is not None for k in _PLACE_KEYS - {"until"}):
            raise ValueError("use places or top-level ha/speakers/forecast/timezone, not both.")
        places = _parse_places(raw["places"], environ=env)
        hp = places.get(DEFAULT_PLACE)
        ha, speakers, forecast, timezone = (
            (hp.ha, hp.media, hp.weather, hp.timezone) if hp is not None else (None, None, WeatherConfig(), None)
        )
    else:
        ha = _parse_ha(raw.get("ha"), environ=env)
        speakers = _parse_media(raw.get("media"), environ=env)
        forecast = _parse_weather(raw.get("weather"))
        timezone = _parse_tz(raw.get("timezone"))
        places = {DEFAULT_PLACE: PlaceConfig(DEFAULT_PLACE, ha, speakers, forecast, timezone)}
    decisions = _parse_decisions(raw.get("decisions"), environ=env)
    skills = _parse_skills(raw.get("skills"))
    policy = _parse_policy(raw.get("policy"), config_dir=_config_dir, engines=policy_engines)
    debug = _parse_debug(raw.get("debug"))
    tool_shadow = _parse_tool_shadow(raw.get("tool_shadow"), environ=env)
    gathering = _parse_gathering(raw.get("gathering"))
    wait_line_after_s = _non_negative_float(raw.get("wait_line_after_s", DEFAULT_AFTER_S), "wait_line_after_s")
    language = _parse_language(raw.get("language", "English"))
    questions_judge = raw.get("questions_judge", "local")
    if questions_judge not in ("local", "gemini-decision-2"):
        raise ValueError("questions_judge must be local or gemini-decision-2")
    questions_stop = raw.get("questions_stop", "pause")
    if questions_stop not in ("pause", "end"):
        raise ValueError("questions_stop must be pause or end")
    questions_allow_children = raw.get("questions_allow_children", False)
    if not isinstance(questions_allow_children, bool):
        raise ValueError("questions_allow_children must be boolean")

    raw_devices = raw.get("devices")
    if not isinstance(raw_devices, list):
        raise ValueError("devices must be a list")
    devices: list[DeviceRecord] = []
    seen_ids: set[str] = set()
    for entry in raw_devices:
        if not isinstance(entry, dict):
            raise ValueError("each device entry must be an object")
        dev_id = str(entry.get("device_id") or "").strip()
        if extra := sorted(set(entry) - _DEVICE_KEYS):
            message = f"device {dev_id!r}: unknown key(s) {extra}; valid keys are {sorted(_DEVICE_KEYS)}"
            if raw.get("places") is not None:  # a typo in "place" would leave open which home it belongs to
                raise ValueError(message)
            log.warning("%s", message)
        if dev_id in seen_ids:
            raise ValueError(f"duplicate device_id: {dev_id!r}")
        seen_ids.add(dev_id)
        user_val = entry.get("user")
        if user_val is not None and not isinstance(user_val, str):
            raise ValueError(f"device {dev_id!r}: user must be string or null")
        ceiling = str(entry.get("ceiling") or "unknown").strip().lower()
        default_mode = str(entry.get("default_mode") or "normal").strip()
        is_gateway = entry.get("gateway", False)
        if not isinstance(is_gateway, bool):
            raise ValueError(f"device {dev_id!r}: gateway must be boolean")
        if is_gateway:
            attested = _parse_attested_accounts(entry.get("attested_accounts"), dev_id=dev_id)
        else:
            if "attested_accounts" in entry and entry["attested_accounts"] is not None:
                raise ValueError(f"non-gateway device {dev_id!r} must not set attested_accounts")
            attested = {}
        place_choices = ", ".join(sorted(places))
        if has_places and "place" not in entry:
            raise ValueError(f"device {dev_id!r}: missing place; choose one of: {place_choices}")
        place_raw = entry.get("place") if has_places else entry.get("place", DEFAULT_PLACE)
        if not isinstance(place_raw, str) or not place_raw.strip():
            raise ValueError(f"device {dev_id!r}: place must be a non-empty place name (choose one of: {place_choices})")
        place_name = place_raw.strip()
        if place_name not in places:
            raise ValueError(f"device {dev_id!r} names unknown place {place_name!r}; choose one of: {place_choices}")
        devices.append(DeviceRecord(
            device_id=dev_id,
            token_sha256=_parse_sha256_hex(entry.get("token_sha256", "")),
            user=user_val,
            ceiling=ceiling,
            default_mode=default_mode,
            gateway=is_gateway,
            attested_accounts=attested,
            place=place_name,
            stt_host=_parse_stt_host(entry.get("stt_host"), dev_id=dev_id),
        ))

    if has_places:
        used_places = {d.place for d in devices}
        if unused := [p for p in places if p not in used_places]:
            raise ValueError(f"place {unused[0]!r} is not used by any device.")

    everybody = {d.user for d in devices if d.user} | {a.person for d in devices for a in d.attested_accounts.values()}
    people = _parse_people(raw.get("people"), known=everybody)
    words = _parse_words(raw.get("words"), name="words")
    stt_hints = _parse_stt_hints(raw.get("stt_hints"))
    stt = _parse_speech(raw.get("stt"), "stt", STT_KEYS, stt_settings)
    tts = _parse_speech(raw.get("tts"), "tts", TTS_KEYS, tts_settings)
    mcp = _parse_mcp(raw.get("mcp"), known=everybody, environ=env, places=places)

    llm = _parse_endpoint(raw.get("llm"), name="llm", environ=env)
    hosted_raw = raw.get("hosted")
    hosted = _parse_endpoint(hosted_raw, name="hosted", environ=env) if hosted_raw is not None else None
    announce = _parse_announce(raw.get("announce"), ha=ha)
    if announce is not None and announce.mode == AnnounceMode.HA_ONLY and set(places) != {DEFAULT_PLACE}:
        raise ValueError("announce.mode 'ha_only' speaks only at home: what is due at another place would never be heard; use 'ws_then_ha'")

    granted_high_harm: Cap = caps_for(gateway.attested_adult_caps, "adult") & HIGH_HARM
    for dev in devices:
        if dev.gateway:
            for spec in dev.attested_accounts.values():
                grant = spec.caps if spec.caps is not None else gateway.attested_adult_caps
                granted_high_harm |= caps_for(grant, spec.ceiling) & HIGH_HARM
    if granted_high_harm:
        gw_log.warning("gateway config grants high-harm capabilities: %s", ", ".join(high_harm_names(granted_high_harm)))

    raw_state_path = Path(state_raw.strip())
    try:
        state_dir = raw_state_path.expanduser()
    except RuntimeError as exc:
        raise ValueError(f"state_dir could not be expanded ({state_raw.strip()!r}): {exc}") from exc
    if state_dir != raw_state_path and raw_state_path.exists():
        there = "which also exists: move what is in the first one into it" if state_dir.exists() else "move it there"
        raise ValueError(f"state_dir {raw_state_path} means {state_dir}, but older data lies in the folder {raw_state_path.absolute()}; {there} before starting")

    return HouseholdConfig(
        version=1,
        state_dir=state_dir,
        turn_deadline_s=turn_deadline_s,
        time_scale=time_scale,
        devices=tuple(devices),
        llm=llm,
        hosted=hosted,
        ha=ha,
        places=places,
        gateway=gateway,
        memory=memory,
        announce=announce,
        books=books,
        programs=programs,
        media=speakers,
        recipes=recipes,
        weather=forecast,
        mcp=mcp,
        wait_line_after_s=wait_line_after_s,
        language=language,
        people=people,
        words=words,
        stt_hints=stt_hints,
        stt=stt,
        tts=tts,
        questions_judge=questions_judge,
        questions_stop=questions_stop,
        questions_allow_children=questions_allow_children,
        decisions=decisions,
        skills=skills,
        policy=policy,
        debug=debug,
        timezone=timezone,
        gathering=gathering,
        tool_shadow=tool_shadow,
    )


def load_config(
    path: Path | str,
    *,
    environ: Mapping[str, str] | None = None,
    policy_engines: Mapping[str, PolicyEngine] | None = None,
) -> HouseholdConfig:
    """Load and validate a household JSON config file (secrets named by ``*_env`` come from ``environ``)."""
    cfg_path = Path(path)
    data = _load_config_json(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("household config root must be a JSON object")
    return parse_config(data, environ=environ, policy_engines=policy_engines, _config_dir=cfg_path.resolve().parent)
