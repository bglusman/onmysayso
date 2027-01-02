"""Satellite capability & behavior parity contract.

Satellites differ in real hardware/channel properties (a room speaker has a physical button
and on-device wake word; a Mac or call uses STT-prefix wake). Everything else — configurable
wake phrases, no hardcoded legacy assistant name — must stay aligned across every transport.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SatelliteCapabilities:
    """Explicit hardware/channel differences only — never missing household features."""

    name: str
    config_file: str
    wake_config_key: str
    wake_mode: Literal["on_device", "stt_prefix"]
    has_hardware_button: bool
    has_local_mic: bool


SATELLITES: tuple[SatelliteCapabilities, ...] = (
    SatelliteCapabilities(
        name="esphome",
        config_file="apps/esphome-satellite/src/esphome_satellite/config.py",
        wake_config_key="wake_words",
        wake_mode="on_device",
        has_hardware_button=True,
        has_local_mic=True,
    ),
    SatelliteCapabilities(
        name="local",
        config_file="apps/local-satellite/src/local_satellite/config.py",
        wake_config_key="phrases",
        wake_mode="stt_prefix",
        has_hardware_button=False,
        has_local_mic=True,
    ),
    SatelliteCapabilities(
        name="livekit",
        config_file="apps/livekit-agent/src/livekit_agent/config.py",
        wake_config_key="wake_phrases",
        wake_mode="stt_prefix",
        has_hardware_button=False,
        has_local_mic=False,
    ),
)

# Ratchet: files already scrubbed of hardcoded legacy assistant name "librarian".
# Add remaining modules here as PR #49 lands and follow-up rename slices complete.
NO_LEGACY_NAME_PATHS: tuple[str, ...] = (
    "apps/ha-voice-shim/src/ha_voice_shim/server.py",
    "apps/ha-voice-shim/src/ha_voice_shim/translate.py",
    "apps/ha-voice-shim/e2e_check.py",
    "core-py/household/home_route.py",
    "core-py/household/listening.py",
    "core-py/household/media_route.py",
    "core-py/household/programs.py",
    "libs/onmysayso-tools/src/onmysayso_tools/recipe_steps.py",
)


@pytest.mark.parametrize("sat", SATELLITES, ids=[s.name for s in SATELLITES])
def test_every_satellite_exposes_configurable_wake_setting(sat: SatelliteCapabilities) -> None:
    path = ROOT / sat.config_file
    assert path.is_file(), f"missing satellite config module: {sat.config_file}"
    text = path.read_text(encoding="utf-8")
    assert sat.wake_config_key in text, f"{sat.name} config must expose {sat.wake_config_key!r}"


def test_satellite_manifest_names_are_unique() -> None:
    names = [s.name for s in SATELLITES]
    assert len(names) == len(set(names))
    assert set(names) == {"esphome", "local", "livekit"}


@pytest.mark.parametrize("rel_path", NO_LEGACY_NAME_PATHS)
def test_cleaned_modules_have_no_legacy_name(rel_path: str) -> None:
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    assert "librarian" not in text.lower(), f"legacy name crept back into {rel_path}"
