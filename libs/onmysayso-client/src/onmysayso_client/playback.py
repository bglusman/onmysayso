"""Playback mode: a device behaves more carefully while something it can hear is playing. Pure logic; the core says when it is."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from onmysayso_protocol.messages import MAX_WATCHED, WATCHABLE

MODES = ("off", "careful", "button")
LINGER_S = 120.0  # a player reports a short stop between scenes: the mode stays on over it


def is_audio_input_format(entity: str) -> bool:
    return entity.startswith("sensor.") and entity.endswith("_audio_input_format")


@dataclass(frozen=True)
class PlaybackSettings:
    sources: tuple[str, ...] = ()  # everything this device can hear: any one playing turns it on
    behavior: str = "careful"  # careful: no listening again, and only this very turn's voice counts. button: no wake words
    linger_s: float = LINGER_S


def playback_settings(section: dict[str, Any], errors: list[str], *, people: bool = False) -> PlaybackSettings:
    if "ignore_unknown" in section:
        errors.append("[while_playing] ignore_unknown was removed: delete the line (an unrecognized voice is always ignored while a source plays)")
    if unknown := sorted(set(section) - {"sources", "behavior", "linger_s", "ignore_unknown"}):
        errors.append(f"[while_playing] unknown setting(s): {', '.join(unknown)}")
    sources = section.get("sources", [])
    if not isinstance(sources, list) or len(sources) > MAX_WATCHED:
        errors.append(f"[while_playing] sources must be a list of up to {MAX_WATCHED} entity ids")
        sources = []
    if bad := [s for s in sources if not (isinstance(s, str) and WATCHABLE.fullmatch(s))]:  # the core refuses the whole hello
        errors.append(f"[while_playing] sources: {bad[0]!r} is not a media player, a soundbar's ..._audio_input_format sensor or a "
                      "..._playing binary sensor (lower case, digits and _)")
        sources = []
    behavior = section.get("behavior", "careful")
    if behavior not in MODES:
        errors.append(f"[while_playing] behavior must be one of {', '.join(MODES)}")
        behavior = "careful"
    elif sources and not people and behavior != "button":
        errors.append(f'[while_playing] behavior = "{behavior}" needs [people]: a room without voice profiles cannot tell a person from a television, so set behavior = "button"')
    linger = section.get("linger_s", LINGER_S)
    if isinstance(linger, bool) or not isinstance(linger, (int, float)) or not 0 <= linger <= 3600:
        errors.append("[while_playing] linger_s must be between 0 and 3600")
        linger = LINGER_S
    return PlaybackSettings(tuple(sources), str(behavior), float(linger))


class PlaybackMode:
    """``mode`` is what applies now: "off" while nothing the device can hear is playing."""

    def __init__(self, settings: PlaybackSettings, clock: Callable[[], float] = time.monotonic) -> None:
        self.settings, self._clock = settings, clock
        self._on, self._until = False, float("-inf")

    def heard(self, on: bool) -> None:
        if self._on and not on:
            self._until = self._clock() + self.settings.linger_s
        self._on = on

    @property
    def active(self) -> bool:
        """Whether any source in ``sources`` is playing now (or within ``linger_s``), regardless of ``behavior``."""
        return bool(self.settings.sources) and (self._on or self._clock() < self._until)

    @property
    def mode(self) -> str:
        return self.settings.behavior if self.active else "off"
