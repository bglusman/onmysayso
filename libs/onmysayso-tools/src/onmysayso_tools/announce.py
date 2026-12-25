"""Timer announcement targets, busy-speaker guarding, and delivery through ``HaClient``.

No network code lives here: every Home Assistant read and service call goes through ``onmysayso_tools.ha.HaClient``.
Used by the household core. The HA voice shim still has its own copy (``ha_voice_shim/timers.py``), which is
being retired with the shim; fixes here are not picked up there.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from onmysayso_tools.ha import AllowlistError, HaClient, HaError

log = logging.getLogger(__name__)

ANNOUNCE_TRIES = 2
_IDLE_STATES: frozenset[str] = frozenset({"idle", "off", "standby", "unavailable", "unknown", ""})
_BUSY_INPUTS: tuple[str, ...] = ("tv", "hdmi", "optical", "line")
WHEN_BUSY_MODES: frozenset[str] = frozenset({"skip", "notify_only"})
MEDIA_INTERRUPT_MODES: frozenset[str] = frozenset({"off", "pause_resume"})


def speaker_busy(state: dict[str, Any] | None) -> bool:
    """True when a media_player state looks busy (not idle/off/standby/unavailable/unknown, or on a TV/line input)."""
    if not isinstance(state, dict):
        return False
    cur = str(state.get("state") or "").strip().lower()
    if cur not in _IDLE_STATES:
        return True
    return external_input(state)


def external_input(state: dict[str, Any] | None) -> bool:
    """True when a media_player is on a TV, HDMI, optical or line input (a person is watching something else)."""
    attrs = state.get("attributes") if isinstance(state, dict) else None
    if isinstance(attrs, dict):
        for key in ("source", "app_name"):
            val = str(attrs.get(key) or "").lower()
            if any(m in val for m in _BUSY_INPUTS):
                return True
    return False


def _opt_str(raw: Mapping[str, Any], key: str) -> str:
    val = raw.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{key} must be a string")
    return val


@dataclass(frozen=True)
class AnnounceConfig:
    notify: str | None = None        # "notify.<service>"
    tts_engine: str | None = None    # "tts.<engine>"
    media_player: str | None = None  # "media_player.<name>"
    when_busy: str = "skip"          # "skip" or explicit alias "notify_only" (identical: skip busy speaker)
    media_interrupt: str = "off"     # "off" or "pause_resume"

    @classmethod
    def _parse(
        cls,
        *,
        notify_raw: str,
        engine_raw: str,
        player_raw: str,
        busy_raw: str,
        interrupt_raw: str,
        names: tuple[str, str, str, str, str],
    ) -> AnnounceConfig:
        notify_name, engine_name, player_name, busy_name, interrupt_name = names
        notify = notify_raw.strip().lower() or None
        if notify and "." not in notify:
            notify = f"notify.{notify}"
        engine = engine_raw.strip().lower() or None
        player = player_raw.strip().lower() or None
        for value, domain, name in (
            (notify, "notify", notify_name),
            (engine, "tts", engine_name),
            (player, "media_player", player_name),
        ):
            if value and not re.fullmatch(rf"{domain}\.[a-z0-9_]{{1,80}}", value):
                raise ValueError(f"{name} must look like {domain}.<name>")
        if bool(engine) != bool(player):
            raise ValueError(f"{engine_name} and {player_name} must be set together")
        when_busy = busy_raw.strip().lower() or "skip"
        if when_busy not in WHEN_BUSY_MODES:
            raise ValueError(f"{busy_name} must be 'skip' or 'notify_only'")
        media_interrupt = interrupt_raw.strip().lower() or "off"
        if media_interrupt not in MEDIA_INTERRUPT_MODES:
            raise ValueError(f"{interrupt_name} must be 'off' or 'pause_resume'")
        return cls(notify, engine, player, when_busy, media_interrupt)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AnnounceConfig:
        """Read and validate the config. Raises ValueError for a malformed entity, half a tts pair, or unknown mode."""
        e = os.environ if env is None else env
        return cls._parse(
            notify_raw=e.get("SHIM_ANNOUNCE_NOTIFY") or "",
            engine_raw=e.get("SHIM_ANNOUNCE_TTS_ENGINE") or "",
            player_raw=e.get("SHIM_ANNOUNCE_MEDIA_PLAYER") or "",
            busy_raw=e.get("SHIM_ANNOUNCE_WHEN_BUSY") or "",
            interrupt_raw=e.get("SHIM_MEDIA_INTERRUPT") or "",
            names=(
                "SHIM_ANNOUNCE_NOTIFY",
                "SHIM_ANNOUNCE_TTS_ENGINE",
                "SHIM_ANNOUNCE_MEDIA_PLAYER",
                "SHIM_ANNOUNCE_WHEN_BUSY",
                "SHIM_MEDIA_INTERRUPT",
            ),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AnnounceConfig:
        """Read and validate the config from a mapping with the same rules as ``from_env``."""
        if not isinstance(raw, Mapping):
            raise ValueError("announce config must be a mapping")
        return cls._parse(
            notify_raw=_opt_str(raw, "notify"),
            engine_raw=_opt_str(raw, "tts_engine"),
            player_raw=_opt_str(raw, "media_player"),
            busy_raw=_opt_str(raw, "when_busy"),
            interrupt_raw=_opt_str(raw, "media_interrupt"),
            names=("notify", "tts_engine", "media_player", "when_busy", "media_interrupt"),
        )

    @property
    def configured(self) -> bool:
        return bool(self.notify or self.tts_engine)

    def describe(self) -> str:
        """How a finished timer will be announced, in a spoken-style phrase (empty when nothing is set up)."""
        parts = []
        if self.notify:
            parts.append("send it to your phone")
        if self.tts_engine:
            parts.append("say it on the speaker")
        return "I'll " + " and ".join(parts) + " when it's done." if parts else ""

    def channels(self) -> str:
        """The same fact for the system prompt (third person, empty when nothing is set up)."""
        return " and ".join(c for c, on in (("a phone notification", self.notify), ("speech on a speaker", self.tts_engine)) if on)


class Announcer:
    """Say one short sentence on every configured target. A failing target never stops the others."""

    def __init__(self, ha: HaClient, config: AnnounceConfig) -> None:
        self.ha, self.config = ha, config

    def __call__(self, text: str) -> bool:
        ok = False
        c = self.config
        if c.notify:
            ok |= self._try("notify", lambda: self.ha.notify(c.notify or "", text))
        if c.tts_engine and c.media_player:
            ok |= self._speak(text)
        return ok

    def _speak(self, text: str) -> bool:
        """Speak on the configured media player unless it is busy (or pause/resume when configured)."""
        c = self.config
        engine, player = c.tts_engine or "", c.media_player or ""
        state: dict[str, Any] | None = None
        try:
            state = self.ha.state(player)
        except (HaError, AllowlistError) as e:
            log.warning("could not read speaker state (%s): %s; speaking anyway", player, str(e)[:120])
        paused = False
        if speaker_busy(state):
            cur = str((state or {}).get("state") or "").strip().lower()
            if c.media_interrupt != "pause_resume":
                log.warning("timer announcement skipped on a busy speaker (%s, state=%s)", player, cur)
                return False
            if cur == "playing":
                try:
                    self.ha.media_pause(player)
                    paused = True
                except (HaError, AllowlistError) as e:
                    log.warning("could not pause speaker (%s): %s", player, str(e)[:120])
        try:
            return self._try("tts.speak", lambda: self.ha.tts_speak(engine, player, text))
        finally:
            if paused:
                try:
                    self.ha.media_play(player)
                except (HaError, AllowlistError) as e:
                    log.warning("could not resume speaker (%s): %s", player, str(e)[:120])

    @staticmethod
    def _try(what: str, send: Callable[[], Any]) -> bool:
        for attempt in range(ANNOUNCE_TRIES):
            try:
                send()
                return True
            except (HaError, AllowlistError) as e:
                log.warning("timer announcement via %s failed (try %d): %s", what, attempt + 1, str(e)[:120])
        return False


def announcement(label: str, *, late: bool = False) -> str:
    """The short sentence. An empty label (an off-the-record timer) gives a plain 'Your timer is done.'"""
    name = f"{label} " if label else ""
    return f"Your {name}timer is done{' (late)' if late else ''}."
