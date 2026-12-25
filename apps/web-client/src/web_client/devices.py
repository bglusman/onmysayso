"""Paired devices for the mock server. The real core pairs devices from an admin page (D18); the mock has three
fixed, obviously fake ones so every identity case can be exercised. Tokens are compared by constant-time digest."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from onmysayso_memory.memory import MODES


@dataclass(frozen=True)
class Device:
    """A device record. ``user`` is the linked profile's display name (None: nobody is linked)."""
    device_id: str
    token_sha256: bytes = b""
    user: str | None = None
    shared: bool = False
    child: bool = False
    default_mode: str = "normal"
    gateway: bool = False

    def __post_init__(self) -> None:
        if self.default_mode not in MODES:
            raise ValueError(f"unknown mode {self.default_mode!r}")

    @property
    def guest(self) -> bool:
        """D29: a shared device, or one with no linked profile, resolves to a guest."""
        return self.shared or self.user is None

    def __repr__(self) -> str:  # never show the digest either
        return f"Device({self.device_id!r}, user={self.user!r}, shared={self.shared}, child={self.child})"


def digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def make_device(device_id: str, token: str, **kw: object) -> Device:
    return Device(device_id, digest(token), **kw)  # type: ignore[arg-type]


def authenticate(devices: dict[str, Device], device_id: str, token: str) -> Device | None:
    """The device if the token matches. Unknown device and wrong token take the same path (one comparison)."""
    dev = devices.get(device_id)
    ok = hmac.compare_digest(dev.token_sha256 if dev else digest("no such device"), digest(token))
    return dev if dev and ok else None


def mock_devices() -> dict[str, Device]:
    """Three fake devices (README lists their tokens): a personal adult phone, a shared kitchen tablet (guest),
    and a child's device whose default mode is private."""
    devs = [
        make_device("web-alice", "mock-alice-token", user="Alice"),
        make_device("web-kitchen", "mock-kitchen-token", shared=True),
        make_device("web-kid", "mock-kid-token", user="Sam", child=True, default_mode="private"),
    ]
    return {d.device_id: d for d in devs}
