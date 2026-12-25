"""The one place that decides how this process joins a room: end-to-end encrypted, or (by explicit config) not."""

from __future__ import annotations

from collections.abc import Mapping

from livekit import rtc

from onmysayso_client.settings import ConfigError, secret
from livekit_agent.config import Config


def encryption_for(cfg: Config, room: str, environ: Mapping[str, str] | None = None) -> rtc.E2EEOptions | None:
    """E2EE options for a room (shared key, P1), or None for a plaintext room. A missing key is an error, never a
    silent downgrade to plaintext. The agent's job entrypoint and the probe both call this and nothing else."""
    if not cfg.e2ee_for(room):
        return None
    key = secret(cfg.e2ee_key_env, environ)
    if key is None:
        raise ConfigError(f"room {room!r} is encrypted but {cfg.e2ee_key_env} is not set")
    return rtc.E2EEOptions(key_provider_options=rtc.KeyProviderOptions(shared_key=key.encode()))
