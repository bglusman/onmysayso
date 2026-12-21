"""Household JSON configuration loader and typed config objects.

Reads the language-neutral household suite config file (``--config PATH``), validates schema fields, strips any
trailing ``/v1`` from OpenAI-compatible LLM URLs, and builds ``web_client.devices.Device`` records with raw 32-byte
SHA-256 digests for constant-time authentication. Token digests and API credentials are excluded from ``repr``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from librarian_memory.memory import MODES, most_restrictive
from librarian_voice.speakerid.access import PROFILES, Cap
from web_client.devices import Device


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
        raise ValueError("token_sha256 must be a 64-character hex string")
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


@dataclass(frozen=True)
class DeviceRecord:
    """One paired device entry from the household config."""

    device_id: str
    token_sha256: bytes = field(repr=False)
    user: str | None
    ceiling: str
    default_mode: str = "normal"

    def __post_init__(self) -> None:
        if not self.device_id:
            raise ValueError("device_id must not be empty")
        if len(self.token_sha256) != 32:
            raise ValueError("token_sha256 must be 32 bytes")
        if self.default_mode not in MODES:
            raise ValueError(f"unknown default_mode {self.default_mode!r}")
        # A shared or guest device is nobody's: a linked user there would widen authority to that person's memory.
        if self.ceiling in ("household", "guest") and self.user is not None:
            raise ValueError(f"device {self.device_id!r}: a {self.ceiling} ceiling must not name a user")
        if self.ceiling == "adult" and self.user is None:
            raise ValueError(f"device {self.device_id!r}: an adult ceiling needs a user")

    def to_web_device(self) -> Device:
        """Convert to ``web_client.devices.Device`` for protocol handshake and constant-time auth."""
        shared = self.ceiling == "guest" or self.user is None
        mode = self.default_mode
        if not shared and Cap.HOSTED_MODELS not in PROFILES[self.ceiling]:
            # A person's turn that may not use hosted models is at least private (AccessPolicy.privacy_floor): teens,
            # children and unknown voices. A guest turn follows the guest rules instead (local, nothing stored).
            mode = most_restrictive(mode, "private")
        return Device(
            device_id=self.device_id,
            token_sha256=self.token_sha256,
            user=self.user,
            shared=shared,
            child=self.ceiling == "child",
            default_mode=mode,
        )


@dataclass(frozen=True)
class LLMEndpoint:
    """An OpenAI-compatible chat completions endpoint."""

    url: str
    model: str
    prefer: bool = False
    api_key: str | None = field(default=None, repr=False)

    @property
    def base_url(self) -> str:
        return normalize_llm_base(self.url)


@dataclass(frozen=True)
class HAConfig:
    """Home Assistant REST endpoint settings."""

    url: str
    token: str | None = field(default=None, repr=False)
    dry_run: bool = False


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
    ha: HAConfig

    def web_devices(self) -> dict[str, Device]:
        return {d.device_id: d.to_web_device() for d in self.devices}

    def device_records(self) -> dict[str, DeviceRecord]:
        return {d.device_id: d for d in self.devices}


def _parse_endpoint(raw: Any, *, name: str) -> LLMEndpoint:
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
    api_key = raw.get("api_key")
    return LLMEndpoint(url=url, model=model, prefer=prefer, api_key=str(api_key) if api_key else None)


def parse_config(raw: dict[str, Any]) -> HouseholdConfig:
    """Validate a decoded household JSON object into a ``HouseholdConfig``."""
    version = raw.get("version")
    if version != 1:
        raise ValueError(f"unsupported household config version: {version!r}")
    state_raw = raw.get("state_dir")
    if not isinstance(state_raw, str) or not state_raw.strip():
        raise ValueError("state_dir must be a non-empty path string")
    turn_deadline_s = _positive_float(raw.get("turn_deadline_s", 3.0), "turn_deadline_s")
    time_scale = _positive_float(raw.get("time_scale", 1.0), "time_scale")

    raw_devices = raw.get("devices")
    if not isinstance(raw_devices, list):
        raise ValueError("devices must be a list")
    devices: list[DeviceRecord] = []
    seen_ids: set[str] = set()
    for entry in raw_devices:
        if not isinstance(entry, dict):
            raise ValueError("each device entry must be an object")
        dev_id = str(entry.get("device_id") or "").strip()
        if dev_id in seen_ids:
            raise ValueError(f"duplicate device_id: {dev_id!r}")
        seen_ids.add(dev_id)
        user_val = entry.get("user")
        if user_val is not None and not isinstance(user_val, str):
            raise ValueError(f"device {dev_id!r}: user must be string or null")
        if user_val is not None and not user_val.strip():
            raise ValueError(f"device {dev_id!r}: user must be a non-empty name or null")
        ceiling = str(entry.get("ceiling") or "unknown").strip().lower()
        if ceiling not in PROFILES:
            raise ValueError(f"device {dev_id!r}: unknown ceiling {ceiling!r}; expected one of {sorted(PROFILES)}")
        default_mode = str(entry.get("default_mode") or "normal").strip()
        devices.append(DeviceRecord(
            device_id=dev_id,
            token_sha256=_parse_sha256_hex(entry.get("token_sha256", "")),
            user=user_val,
            ceiling=ceiling,
            default_mode=default_mode,
        ))

    llm = _parse_endpoint(raw.get("llm"), name="llm")
    hosted_raw = raw.get("hosted")
    hosted = _parse_endpoint(hosted_raw, name="hosted") if hosted_raw is not None else None

    ha_raw = raw.get("ha")
    if not isinstance(ha_raw, dict):
        raise ValueError("ha must be an object")
    ha_url = str(ha_raw.get("url") or "").strip()
    if not ha_url:
        raise ValueError("ha.url must not be empty")
    ha_tok = ha_raw.get("token")
    ha_dry = ha_raw.get("dry_run", False)
    if not isinstance(ha_dry, bool):
        raise ValueError("ha.dry_run must be boolean")
    ha = HAConfig(url=ha_url, token=str(ha_tok) if ha_tok else None, dry_run=ha_dry)

    return HouseholdConfig(
        version=1,
        state_dir=Path(state_raw),
        turn_deadline_s=turn_deadline_s,
        time_scale=time_scale,
        devices=tuple(devices),
        llm=llm,
        hosted=hosted,
        ha=ha,
    )


def load_config(path: Path | str) -> HouseholdConfig:
    """Load and validate a household JSON config file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("household config root must be a JSON object")
    return parse_config(data)
