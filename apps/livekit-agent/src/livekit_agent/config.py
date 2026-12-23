"""Site configuration for the LiveKit agent: one TOML file plus environment overrides, validated up front.

Nothing about a site (hosts, URLs, room names) lives in code. ``load_config`` reads the file named by
``LIVEKIT_AGENT_CONFIG`` (or the path given), applies ``LIVEKIT_AGENT_<SECTION>_<KEY>`` environment overrides, and
raises ``ConfigError`` listing every problem at once. Secrets are never keys in the file: it names the environment
variable that holds each one (``*_env``), and ``secret()`` reads it.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from librarian_voice.speakerid.livekit import ParticipantDirectory
from librarian_voice.speakerid.policy import Role

log = logging.getLogger("livekit_agent.config")
CONFIG_ENV = "LIVEKIT_AGENT_CONFIG"
PREFIX = "LIVEKIT_AGENT_"


class ConfigError(ValueError):
    """One or more configuration problems; the message lists all of them."""


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int


@dataclass(frozen=True)
class CoreConfig:
    url: str                         # ws:// or wss:// URL of core-py on the house network (no query string)
    device_id: str                   # gateway device id configured in core-py
    token_env: str                   # environment variable holding the gateway device token (never the token)
    connect_timeout_s: float = 5.0
    turn_timeout_s: float = 20.0
    reidentify_min_score: float = 0.6
    voice_check: str = "off"         # "off" or "windows"
    voice_labels: Mapping[str, str] = field(default_factory=dict)  # lowercase account -> enrolled voice label
    voice_model: str | None = None
    voice_profiles: str | None = None


@dataclass(frozen=True)
class Config:
    livekit_url: str                 # ws:// or wss:// URL of the LiveKit server
    api_key_env: str                 # names of the environment variables holding the API key and secret
    api_secret_env: str
    rooms: tuple[str, ...]           # the agent serves only these rooms
    e2ee_default: bool               # rooms are end-to-end encrypted unless listed in plaintext_rooms
    plaintext_rooms: frozenset[str]  # rooms that opt out of E2EE
    plaintext_identities: frozenset[str]  # identities allowed to be minted a token for a plaintext room
    e2ee_key_env: str                # environment variable holding the shared E2EE key
    stt: Endpoint                    # Wyoming speech-to-text server
    stt_language: str
    tts: Endpoint                    # Wyoming text-to-speech server
    tts_voice: str | None
    tts_sample_rate: int
    llm_base_url: str                # OpenAI-compatible endpoint (the voice shim's /v1)
    llm_model: str
    llm_api_key_env: str | None
    allow_hosted_llm: bool           # explicit opt-in: base_url may point outside the house network
    agent_name: str                  # identity the agent joins with
    remote_enabled: bool             # remote mode: clients outside the LAN (TURN/TLS and an edge route, added later)
    remote_public_url: str | None    # wss:// URL clients use in remote mode
    token_ttl_seconds: int
    min_interruption_duration: float  # seconds of speech before the agent is interrupted
    playout_timeout_s: float         # core engine: a reply still playing after this long is cut (a stalled playout frees the voice)
    echo_guard_s: float              # core engine: keep the mic muted this long after a reply was heard
    engine: str                      # "session" (LiveKit AgentSession, one participant) or "core" (transport core, many)
    participants: ParticipantDirectory  # identity -> role: the CEILING of each authenticated identity; unlisted = restricted
    brain: str = "core"              # "shim" (ha-voice-shim) or "core" (core-py gateway WebSocket)
    core: CoreConfig | None = None
    barge_in: bool = False
    barge_in_ms: int = 250
    barge_in_min_words: int = 2      # core engine: real words the overlap must hold before it cuts a reply (0: energy alone cuts)
    barge_in_verify_ms: int = 700    # core engine: overlap captured and transcribed before deciding
    barge_in_voice_ms: int = 240     # core engine: voiced audio (speech model, not energy) an overlap needs to count at all (0: off)
    wake_word: str = "off"           # core engine: "off" (every utterance is a turn) or "required" (a wake phrase opens a turn)
    wake_phrases: tuple[str, ...] = ("librarian", "hey librarian")
    wake_idle_s: float = 20.0        # a conversation opened by a wake phrase closes after this long without a turn
    wake_word_rooms: Mapping[str, str] = field(default_factory=dict)  # room -> "off" | "required": overrides wake_word
    stream_first_sentence: bool = False  # core engine: speak a reply's first sentence while the model writes the rest (default off)
    reply_target_max_words: int = 40   # core engine: a spoken reply aims to stay under this (a ceiling, never padded to reach it)
    reply_absolute_max_words: int | None = None  # the hard cap on a spoken reply; None = target + 8
    reply_detail_max_words: int = 75   # the target when the user asks for detail, everything, or a story
    extras: dict[str, Any] = field(default_factory=dict)

    def wake_mode_for(self, room: str) -> str:
        """The listening mode a call in ``room`` starts in: ``always`` or ``wake_word`` (a voice can switch it later)."""
        return "wake_word" if self.wake_word_rooms.get(room, self.wake_word) == "required" else "always"

    def e2ee_for(self, room: str) -> bool:
        return self.e2ee_default and room not in self.plaintext_rooms

    def client_url(self) -> str:
        """The URL clients connect to: the remote URL in remote mode, else the LAN URL."""
        return self.remote_public_url if self.remote_enabled and self.remote_public_url else self.livekit_url


def secret(env_name: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """The value of the named environment variable, or None when unset or blank. Never logged."""
    if not env_name:
        return None
    return ((environ if environ is not None else os.environ).get(env_name) or "").strip() or None


_TRUE, _FALSE = ("1", "true", "yes", "on"), ("0", "false", "no", "off")


def _flag(raw: dict[str, Any], key: str, name: str, default: bool, errors: list[str]) -> bool:
    """A boolean setting. Only a bool or a recognised spelling counts: anything else (a typo, blank, null) is an error,
    never a silent False, because a False here can turn encryption off."""
    if key not in raw:
        return default
    v = raw[key]
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and (word := v.strip().lower()) in _TRUE + _FALSE:
        return word in _TRUE
    errors.append(f"{name} must be true or false, got {v!r}")
    return default


def _number(raw: dict[str, Any], key: str, name: str, default: int | float, kind: type, errors: list[str],
            *, minimum: float | None = None, positive: bool = False) -> Any:
    """An int or float setting (from TOML or, as a string, from the environment). A problem is listed, not raised."""
    v = raw.get(key, default)
    try:
        if isinstance(v, bool) or v is None:
            raise ValueError
        n = kind(v.strip() if isinstance(v, str) else v)
        if kind is int and isinstance(v, float) and v != n:
            raise ValueError
        if not math.isfinite(n) or (positive and n <= 0) or (minimum is not None and n < minimum):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        errors.append(f"{name} must be a{'' if positive else ' non-negative'} number"
                      f"{' above zero' if positive else ''}, got {v!r}")
        return kind(default)
    return n


# Settings that are lists: decided by name, not by what the file happens to hold, so an override of a key the file
# leaves out is still split on commas (a bare string would otherwise become a set of single characters).
LIST_KEYS = {("rooms", "names"), ("e2ee", "plaintext_rooms"), ("e2ee", "plaintext_identities"),
             ("participants", "adults"), ("participants", "teens"), ("participants", "children"),
             ("participants", "shared"), ("agent", "wake_phrases")}
WAKE_WORD_MODES = ("off", "required")
SECTIONS = {"livekit", "rooms", "e2ee", "stt", "tts", "llm", "remote", "agent", "participants", "core"}
ENGINES = ("session", "core")
BRAINS = ("shim", "core")
VOICE_CHECKS = ("off", "windows")
_CORE_KEYS = frozenset({
    "url", "device_id", "token_env", "connect_timeout_s", "turn_timeout_s",
    "reidentify_min_score", "voice_check", "voice_labels", "voice_model", "voice_profiles",
})
ROLE_KEYS = {"adults": Role.ADULT, "teens": Role.TEEN, "children": Role.CHILD}


def _core_section(raw: dict[str, Any], errors: list[str]) -> CoreConfig | None:
    """Validate optional ``[core]`` section (gateway WebSocket client settings; house-network URL only, no opt-out)."""
    if "core" not in raw or raw["core"] is None:
        return None
    sec = raw["core"]
    if not isinstance(sec, dict):
        errors.append("[core] must be a table")
        return None
    if "token" in sec:
        errors.append("[core] token must not appear in config; set [core] token_env to an environment variable name")
    if unknown := sorted(set(sec) - _CORE_KEYS - {"token"}):
        errors.append(f"[core] unknown key(s): {', '.join(unknown)}")
    try:
        url = _url(sec.get("url"), "[core] url", ("ws", "wss"), errors, hide_value=True)
    except ValueError:
        errors.append("[core] url is malformed")
        url = ""
    if url:
        u = urlparse(url)
        if u.username is not None or u.password is not None:
            errors.append("[core] url must not contain user information")
        if u.query or u.fragment:
            errors.append("[core] url must not contain a query string or fragment")
        if u.scheme in ("ws", "wss") and u.hostname and not _on_house_network(url):
            errors.append(
                "[core] url is not on the house network (loopback, private address, .local or "
                "a single-label name; 100.64.0.0/10 CGNAT counts as private)"
            )
    device_id = str(sec.get("device_id") or "").strip()
    if not device_id:
        errors.append("[core] device_id is required")
    token_env = str(sec.get("token_env") or "").strip()
    if not token_env:
        errors.append("[core] token_env is required (name of the environment variable holding the gateway token)")
    connect_timeout_s = _number(sec, "connect_timeout_s", "[core] connect_timeout_s", 5.0, float, errors, positive=True)
    turn_timeout_s = _number(sec, "turn_timeout_s", "[core] turn_timeout_s", 20.0, float, errors, positive=True)
    reid_min = _number(sec, "reidentify_min_score", "[core] reidentify_min_score", 0.6, float, errors, minimum=0)
    if reid_min > 1.0 and not any("reidentify_min_score" in e for e in errors):
        errors.append(f"[core] reidentify_min_score must be in 0..1, got {reid_min}")
    voice_check = str(sec.get("voice_check") or "off").strip().lower()
    if voice_check not in VOICE_CHECKS:
        errors.append(f"[core] voice_check must be one of {', '.join(VOICE_CHECKS)}, got {voice_check!r}")
    voice_model = sec.get("voice_model")
    voice_profiles = sec.get("voice_profiles")
    voice_model = voice_model.strip() if isinstance(voice_model, str) else None
    voice_profiles = voice_profiles.strip() if isinstance(voice_profiles, str) else None
    if voice_check == "windows":
        from librarian_voice.speakerid.embedders import MODELS

        if voice_model not in MODELS:
            errors.append(f"[core] voice_model must be one of {', '.join(MODELS)} for windows")
        if not isinstance(voice_profiles, str) or not voice_profiles.strip():
            errors.append("[core] voice_profiles is required for windows")
    labels_raw = sec.get("voice_labels")
    voice_labels: dict[str, str] = {}
    if labels_raw is not None:
        if not isinstance(labels_raw, dict):
            errors.append("[core.voice_labels] must be a table mapping account -> voice label")
        else:
            for k, v in labels_raw.items():
                ks = str(k).strip().lower()
                vs = str(v).strip() if isinstance(v, str) else ""
                if not ks or not vs:
                    errors.append("[core.voice_labels] entries must map non-empty accounts to non-empty voice labels")
                else:
                    voice_labels[ks] = vs
    return CoreConfig(
        url=url,
        device_id=device_id,
        token_env=token_env,
        connect_timeout_s=connect_timeout_s,
        turn_timeout_s=turn_timeout_s,
        reidentify_min_score=reid_min,
        voice_check=voice_check,
        voice_labels=voice_labels,
        voice_model=voice_model if isinstance(voice_model, str) else None,
        voice_profiles=voice_profiles if isinstance(voice_profiles, str) else None,
    )


def _participants(raw: dict[str, Any], errors: list[str]) -> ParticipantDirectory:
    """[participants] adults / teens / children / shared: authenticated identities and their ceiling. An identity that
    is not listed (or is listed as shared) is restricted: a missing table means everyone is."""
    section = raw.get("participants") or {}
    if not isinstance(section, dict):
        errors.append("[participants] must be a table of lists (adults, teens, children, shared)")
        return ParticipantDirectory({}, frozenset())
    for key in ("adults", "teens", "children", "shared"):
        if key in section and not isinstance(section[key], list):  # a bare string would be read one character at a time
            errors.append(f"[participants] {key} must be a list of identities, got {type(section[key]).__name__}")
            section = {k: v for k, v in section.items() if k != key}
    if unknown := sorted(set(section) - set(ROLE_KEYS) - {"shared"}):
        errors.append(f"[participants] unknown key(s): {', '.join(unknown)}")
    members: dict[str, tuple[str, Role]] = {}
    for key, role in ROLE_KEYS.items():
        for ident in (str(i).strip() for i in section.get(key) or []):
            if not ident:
                errors.append(f"[participants] {key} has a blank identity")
            elif ident in members:
                errors.append(f"[participants] identity {ident!r} is listed twice")
            else:
                members[ident] = (ident, role)
    shared = frozenset(str(i).strip() for i in section.get("shared") or [] if str(i).strip())
    if unlisted := sorted(shared - set(members)):
        errors.append(f"[participants] shared identities must also be in adults, teens or children: {', '.join(unlisted)}")
    return ParticipantDirectory(members, shared)


def _apply_env(raw: dict[str, Any], environ: Mapping[str, str]) -> None:
    """LIVEKIT_AGENT_<SECTION>_<KEY>=value overrides raw[section][key] (lists are comma-separated)."""
    for name, value in environ.items():
        if not name.startswith(PREFIX) or name == CONFIG_ENV:
            continue
        section, _, key = name[len(PREFIX):].lower().partition("_")
        if not key or section not in SECTIONS or not isinstance(raw.setdefault(section, {}), dict):
            continue
        listy = (section, key) in LIST_KEYS or isinstance(raw[section].get(key), list)
        raw[section][key] = [x.strip() for x in value.split(",") if x.strip()] if listy else value


def _endpoint(raw: dict[str, Any], section: str, errors: list[str]) -> Endpoint:
    s = raw.get(section) or {}
    host, port = str(s.get("host") or "").strip(), s.get("port")
    if not host:
        errors.append(f"[{section}] host is required")
    try:
        if port is None or isinstance(port, bool):
            raise ValueError
        port_n = int(port)
        if not 0 < port_n < 65536:
            raise ValueError
    except (TypeError, ValueError):
        errors.append(f"[{section}] port must be 1-65535, got {port!r}")
        port_n = 0
    return Endpoint(host, port_n)


def _url(value: Any, name: str, schemes: tuple[str, ...], errors: list[str], *, hide_value: bool = False) -> str:
    v = str(value or "").strip()
    u = urlparse(v)
    if not v or u.scheme not in schemes or not u.hostname:
        detail = "" if hide_value else f", got {v!r}"
        errors.append(f"{name} must be a URL starting with {' or '.join(s + '://' for s in schemes)}{detail}")
    return v


CGNAT = ipaddress.ip_network("100.64.0.0/10")  # shared address space (Tailscale and similar): the house's own overlay
_NUMERIC_LABEL = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)")


def _ip_on_house_network(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_private or (isinstance(ip, ipaddress.IPv4Address) and ip in CGNAT)


def _aton(host: str) -> ipaddress.IPv4Address | None:
    """An IPv4 address written the way inet_aton reads it: 1-4 parts, each decimal, 0x hex or 0 octal, the last part
    filling the remaining bytes (``134744072``, ``0x08080808``, ``127.1``). None when it is not that form."""
    parts = host.split(".")
    if not 1 <= len(parts) <= 4:
        return None
    nums = []
    for p in parts:
        try:
            nums.append(int(p, 16) if p.lower().startswith("0x") else int(p, 8) if len(p) > 1 and p.startswith("0")
                        else int(p, 10))
        except ValueError:
            return None
        if nums[-1] < 0 or not p.isalnum():
            return None
    head, last = nums[:-1], nums[-1]
    if any(n > 255 for n in head) or last >= 256 ** (4 - len(head)):
        return None
    value = last
    for i, n in enumerate(head):
        value |= n << (8 * (3 - i))
    return ipaddress.IPv4Address(value)


def _on_house_network(url: str) -> bool:
    """Judge the host the way a connecting client would read it. An address (IPv4 in any inet_aton spelling such as
    ``134744072`` or ``0x7f.1``, IPv6, IPv4-mapped) is judged by its parsed value: loopback, private or CGNAT. Otherwise
    ``localhost``, a ``.local`` name or a single-label name (a compose service); a name made only of numeric labels that
    no parser accepted is refused. Names are judged by shape: no DNS lookup is ever made."""
    if not url.isascii() or re.search(r"[\\\s\x00-\x1f]", url):  # urlparse would case-fold or normalise lookalikes
        return False
    try:
        host = (urlparse(url).hostname or "").rstrip(".")
    except ValueError:
        return False
    if not re.fullmatch(r"[a-z0-9._:-]+", host):  # plain ASCII only: no lookalike dots, digits, letters or controls
        return False
    try:
        return _ip_on_house_network(ipaddress.ip_address(host))
    except ValueError:
        pass
    if (packed := _aton(host)) is not None:
        return _ip_on_house_network(packed)
    labels = host.split(".")
    if all(_NUMERIC_LABEL.fullmatch(x) for x in labels):
        return False
    return host == "localhost" or host.endswith(".local") or len(labels) == 1


def parse_config(raw: dict[str, Any], environ: Mapping[str, str] | None = None) -> Config:
    """Validate a parsed TOML document (after environment overrides) into a Config."""
    environ = os.environ if environ is None else environ
    raw = {k: dict(v) if isinstance(v, dict) else v for k, v in raw.items()}
    _apply_env(raw, environ)
    errors: list[str] = []
    lk, rooms, e2ee = raw.get("livekit") or {}, raw.get("rooms") or {}, raw.get("e2ee") or {}
    llm, remote, agent = raw.get("llm") or {}, raw.get("remote") or {}, raw.get("agent") or {}
    brain = str(agent.get("brain") or "core").strip().lower()
    tts = raw.get("tts") or {}
    url = _url(lk.get("url"), "[livekit] url", ("ws", "wss"), errors)
    names = tuple(str(r) for r in rooms.get("names") or [])
    if not names:
        errors.append("[rooms] names must list at least one room")
    plain = frozenset(str(r) for r in e2ee.get("plaintext_rooms") or [])
    if unknown := sorted(plain - set(names)):
        errors.append(f"[e2ee] plaintext_rooms not in [rooms] names: {', '.join(unknown)}")
    e2ee_default = _flag(e2ee, "default", "[e2ee] default", True, errors)
    e2ee_env = str(e2ee.get("key_env") or "LIVEKIT_E2EE_KEY")
    if any(e2ee_default and r not in plain for r in names) and not secret(e2ee_env, environ):
        errors.append(f"E2EE is on for at least one room but the environment variable {e2ee_env} (shared key) is not set")
    stt, tts_ep = _endpoint(raw, "stt", errors), _endpoint(raw, "tts", errors)
    base = (_url(llm.get("base_url"), "[llm] base_url", ("http", "https"), errors)
            if llm or brain == "shim" else "")
    allow_hosted = _flag(llm, "allow_hosted_llm", "[llm] allow_hosted_llm", False, errors)
    if base and not allow_hosted and not _on_house_network(base):
        errors.append(f"[llm] base_url {base!r} is not on the house network (loopback, private address, .local or "
                      "a single-label name; 100.64.0.0/10 CGNAT counts as private): every room transcript would be sent to it, bypassing the shim's room "
                      "rules; set [llm] allow_hosted_llm = true only if that is intended")
    if (llm or brain == "shim") and not str(llm.get("model") or "").strip():
        errors.append("[llm] model is required")
    remote_on = _flag(remote, "enabled", "[remote] enabled", False, errors)
    public = str(remote.get("public_url") or "").strip() or None
    if remote_on and (not e2ee_default or plain):
        errors.append("[remote] enabled requires every room to be end-to-end encrypted: set [e2ee] default = true "
                      "and no plaintext_rooms, or turn remote off")
    if remote_on:
        _url(public, "[remote] public_url (required when remote is enabled)", ("wss",), errors)
    ttl = _number(lk, "token_ttl_seconds", "[livekit] token_ttl_seconds", 600, int, errors)
    if not 30 <= ttl <= 3600 and not any("token_ttl_seconds" in e for e in errors):
        errors.append(f"[livekit] token_ttl_seconds must be 30-3600, got {ttl}")
    sample_rate = _number(tts, "sample_rate", "[tts] sample_rate", 24000, int, errors, positive=True)
    playout = _number(agent, "playout_timeout_s", "[agent] playout_timeout_s", 30.0, float, errors, positive=True)
    guard_ms = _number(agent, "echo_guard_ms", "[agent] echo_guard_ms", 300, int, errors, minimum=0)
    interruption = _number(agent, "min_interruption_duration", "[agent] min_interruption_duration", 0.5, float, errors,
                           minimum=0)
    barge = _flag(agent, "barge_in", "[agent] barge_in", False, errors)
    barge_ms = _number(agent, "barge_in_ms", "[agent] barge_in_ms", 250, int, errors, positive=True)
    barge_words = _number(agent, "barge_in_min_words", "[agent] barge_in_min_words", 2, int, errors, minimum=0)
    barge_verify = _number(agent, "barge_in_verify_ms", "[agent] barge_in_verify_ms", 700, int, errors, positive=True)
    barge_voice = _number(agent, "barge_in_voice_ms", "[agent] barge_in_voice_ms", 240, int, errors, minimum=0)
    wake = str(agent.get("wake_word") or "off").strip().lower()
    if wake not in WAKE_WORD_MODES:
        errors.append(f"[agent] wake_word must be one of {', '.join(WAKE_WORD_MODES)}, got {wake!r}")
    phrases_raw = agent.get("wake_phrases")
    phrases = tuple(str(p).strip() for p in (phrases_raw if phrases_raw is not None else ("librarian", "hey librarian"))
                    if str(p).strip())
    if not phrases:
        errors.append("[agent] wake_phrases must list at least one phrase")
    wake_idle = _number(agent, "wake_idle_s", "[agent] wake_idle_s", 20.0, float, errors, positive=True)
    target_words = _number(agent, "reply_target_max_words", "[agent] reply_target_max_words", 40, int, errors, positive=True)
    detail_words = _number(agent, "reply_detail_max_words", "[agent] reply_detail_max_words", 75, int, errors, positive=True)
    for key, value in (("reply_target_max_words", target_words), ("reply_detail_max_words", detail_words)):
        if not 5 <= value <= 2000:  # the core's turn.start refuses anything else: every turn would fail
            errors.append(f"[agent] {key} must be between 5 and 2000 words, got {value!r}")
    absolute_words: int | None = None
    if agent.get("reply_absolute_max_words") is not None:
        absolute_words = _number(agent, "reply_absolute_max_words", "[agent] reply_absolute_max_words", 48, int, errors,
                                 positive=True)
        if absolute_words < target_words:
            errors.append("[agent] reply_absolute_max_words must be at least reply_target_max_words")
    stream_first = _flag(agent, "stream_first_sentence", "[agent] stream_first_sentence", False, errors)
    wake_rooms_raw = agent.get("wake_word_rooms") or {}
    wake_rooms: dict[str, str] = {}
    if not isinstance(wake_rooms_raw, dict):
        errors.append("[agent.wake_word_rooms] must be a table of room = \"off\" or \"required\"")
    else:
        for room_key, value in wake_rooms_raw.items():
            if str(value).strip().lower() not in WAKE_WORD_MODES:
                errors.append(f"[agent.wake_word_rooms] {room_key!r} must be one of {', '.join(WAKE_WORD_MODES)}, got {value!r}")
            else:
                wake_rooms[str(room_key)] = str(value).strip().lower()
    engine = str(agent.get("engine") or "core").strip().lower()
    if engine not in ENGINES:
        errors.append(f"[agent] engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    if brain not in BRAINS:
        errors.append(f"[agent] brain must be one of {', '.join(BRAINS)}, got {brain!r}")
    core_cfg = _core_section(raw, errors)
    if brain == "core":
        if engine != "core":
            errors.append("[agent] brain = 'core' requires [agent] engine = 'core'")
        if core_cfg is None and not any("[core]" in e for e in errors):
            errors.append("[agent] brain = 'core' requires the [core] section")
    directory = _participants(raw, errors)
    if (wake != "off" or wake_rooms) and engine != "core" and not errors:
        log.warning("[agent] wake_word is set but engine is %r: only core reads it", engine)
    if barge and engine != "core" and not errors:
        log.warning("[agent] barge_in is on but engine is %r: only core reads it", engine)
    if errors:
        raise ConfigError("invalid LiveKit agent configuration:\n  - " + "\n  - ".join(errors))
    return Config(
        livekit_url=url, api_key_env=str(lk.get("api_key_env") or "LIVEKIT_API_KEY"),
        api_secret_env=str(lk.get("api_secret_env") or "LIVEKIT_API_SECRET"), rooms=names,
        e2ee_default=e2ee_default, plaintext_rooms=plain,
        plaintext_identities=frozenset(str(i) for i in e2ee.get("plaintext_identities") or []),
        e2ee_key_env=e2ee_env, stt=stt, stt_language=str((raw.get("stt") or {}).get("language") or "en"),
        tts=tts_ep, tts_voice=str(tts.get("voice") or "") or None, tts_sample_rate=sample_rate,
        llm_base_url=base, allow_hosted_llm=allow_hosted, llm_model=str(llm.get("model") or ""),
        llm_api_key_env=str(llm.get("api_key_env") or "") or None,
        agent_name=str(agent.get("name") or "librarian-agent"),
        remote_enabled=remote_on, remote_public_url=public, token_ttl_seconds=ttl,
        min_interruption_duration=interruption, echo_guard_s=guard_ms / 1000, playout_timeout_s=playout,
        engine=engine, participants=directory, brain=brain, core=core_cfg,
        barge_in=barge, barge_in_ms=barge_ms, barge_in_min_words=barge_words,
        barge_in_verify_ms=barge_verify, barge_in_voice_ms=barge_voice, wake_word=wake, wake_phrases=phrases, wake_idle_s=wake_idle,
        wake_word_rooms=wake_rooms, reply_target_max_words=target_words, reply_absolute_max_words=absolute_words,
        reply_detail_max_words=detail_words, stream_first_sentence=stream_first)


def load_config(path: str | Path | None = None, environ: Mapping[str, str] | None = None) -> Config:
    environ = os.environ if environ is None else environ
    p = path or environ.get(CONFIG_ENV)
    if not p:
        raise ConfigError(f"no configuration file: pass a path or set {CONFIG_ENV} (see config.example.toml)")
    try:
        raw = tomllib.loads(Path(p).read_text())
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e.strerror}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{p} is not valid TOML: {e}") from e
    return parse_config(raw, environ)
