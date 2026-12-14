"""Tool allowlist for the HA voice slice: read anything exposed, change only lights, media players and one script.

HA's Ollama integration sends its "Device control" tools with every chat request and executes whatever tool call
the model returns. The shim filters both directions: the tool list offered to the model, and the tool calls it
returns, so a hallucinated or injected call to anything off-list never reaches HA. HA's own entity exposure is a
second, independent layer.
"""

from __future__ import annotations

from typing import Any

# HA 2026.12 names every LLM tool "<api>__<tool>" (seen in the tool list HA sends; checked 2026-12-14).
# Read-only tools may reach every exposed entity (Librarian must be able to read the
# thermostat, sensors and the rest of the home state). Climate, cover, lock, timer, broadcast and media-search
# tools are not offered: only reads are broad, writes stay narrow.
READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "homeassistant__GetLiveContext",  # current state of every exposed entity
    "llm__GetDateTime",
    "todo__get_items",  # lists on exposed todo entities
})
# State-changing tools that act on a named target (lights and media players); each needs a target, see vet_call.
TARGETED_WRITE_TOOLS: frozenset[str] = frozenset({
    "intent__HassTurnOn", "intent__HassTurnOff", "light__HassLightSet",
    "media_player__HassMediaPause", "media_player__HassMediaUnpause", "media_player__HassMediaNext",
    "media_player__HassMediaPrevious", "media_player__HassSetVolume", "media_player__HassSetVolumeRelative",
    "media_player__HassMediaPlayerMute", "media_player__HassMediaPlayerUnmute",
})
# The one script exposed for "open <app> on the Apple TV" (the script validates the app against the Apple TV
# source list itself; the shim passes its arguments through). Defined in the design doc.
SCRIPT_WRITE_TOOLS: frozenset[str] = frozenset({"script__apple_tv_open_app"})
STATE_CHANGING_TOOLS: frozenset[str] = TARGETED_WRITE_TOOLS | SCRIPT_WRITE_TOOLS
ALLOWED_TOOLS: frozenset[str] = READ_ONLY_TOOLS | STATE_CHANGING_TOOLS
ALLOWED_DOMAINS: tuple[str, ...] = ("light", "media_player")
# A state-changing call must name what it acts on (the model fills it from the conversation, so "turn it off"
# works); domain alone is not a target.
TARGET_KEYS: tuple[str, ...] = ("name", "area", "floor", "device_class")
# Tools whose `domain` argument can reach other device types: it is forced into ALLOWED_DOMAINS.
DOMAIN_SCOPED: frozenset[str] = frozenset({"intent__HassTurnOn", "intent__HassTurnOff"})


def filter_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Keep only allowlisted tool definitions (Ollama/OpenAI function format)."""
    return [t for t in tools or [] if (t.get("function") or {}).get("name") in ALLOWED_TOOLS]


def vet_call(name: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Return the (possibly narrowed) arguments for an allowed call, or None to drop the call."""
    if name not in ALLOWED_TOOLS or not isinstance(args, dict):
        return None
    if name in READ_ONLY_TOOLS or name in SCRIPT_WRITE_TOOLS:
        return args
    if not any(args.get(k) for k in TARGET_KEYS):
        return None  # no target at all would mean every light and media player in the house
    if name not in DOMAIN_SCOPED:
        dom = args.get("domain")
        if dom is not None and not set(_as_list(dom)) <= set(ALLOWED_DOMAINS):
            return None
        return args
    requested = _as_list(args.get("domain"))
    if not requested:
        return {**args, "domain": list(ALLOWED_DOMAINS)}
    if not set(requested) <= set(ALLOWED_DOMAINS):
        return None
    return {**args, "domain": requested}


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else [str(x) for x in v]
