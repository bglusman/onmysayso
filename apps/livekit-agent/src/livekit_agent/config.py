"""Site configuration for the LiveKit agent: one TOML file plus environment overrides, validated up front.

Nothing about a site (hosts, URLs, room names) lives in code. ``load_config`` reads the file named by
``LIVEKIT_AGENT_CONFIG`` (or the path given), applies ``LIVEKIT_AGENT_<SECTION>_<KEY>`` environment overrides, and
raises ``ConfigError`` listing every problem at once. Secrets are never keys in the file: it names the environment
variable that holds each one (``*_env``), and ``secret()`` reads it.
"""

from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from onmysayso_voice.turn_config import TurnDetectorSettings, parse_turn_detector_settings
from pathlib import Path
from typing import Any

from onmysayso_client.people import PEOPLE_KEYS, People, people_section, unknown_ceiling_setting
from onmysayso_client.settings import (
    ConfigError, CoreConfig, Endpoint, HostedVoiceConfig, core_section, flag, hosted_voice_section, local_voice, number,
    on_house_network, secret, url_setting, stt_settings,
)
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role, Tier

log = logging.getLogger("livekit_agent.config")
CONFIG_ENV = "LIVEKIT_AGENT_CONFIG"
PREFIX = "LIVEKIT_AGENT_"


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
    tts: Endpoint | None             # Wyoming text-to-speech server; None: only the hosted voice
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
    barge_in_pause: bool = True     # core engine: a reply falls silent for a voice over it, and goes on if no words come of it
    barge_in_voice_ms: int = 240     # core engine: voiced audio (speech model, not energy) an overlap needs to count at all (0: off)
    wake_word: str = "required"      # core engine: "required" (default: a wake phrase opens a turn) or "off" (every utterance is a turn)
    wake_phrases: tuple[str, ...] = ("librarian", "hey librarian")
    wake_idle_s: float = 20.0        # a conversation opened by a wake phrase closes after this long without a turn
    wake_word_rooms: Mapping[str, str] = field(default_factory=dict)  # room -> "off" | "required": overrides wake_word
    stream_first_sentence: bool = False  # core engine: speak a reply's first sentence while the model writes the rest (default off)
    reply_target_max_words: int = 40   # core engine: a spoken reply aims to stay under this (a ceiling, never padded to reach it)
    reply_absolute_max_words: int | None = None  # the hard cap on a spoken reply; None = target + 8
    reply_detail_max_words: int = 75   # the target when the user asks for detail, everything, or a story
    turn_detector: TurnDetectorSettings = field(default_factory=TurnDetectorSettings)
    people: People | None = None
    unknown_ceiling: Tier = Tier.RESTRICTED
    extras: dict[str, Any] = field(default_factory=dict)
    hosted_voice: HostedVoiceConfig | None = None  # core engine: a hosted voice, for what need not stay home
    announce_wait_s: float = 30.0   # core engine: an announcement waits this long at most while something is said to the assistant

    def wake_mode_for(self, room: str) -> str:
        """The listening mode a call in ``room`` starts in: ``always`` or ``wake_word`` (a voice can switch it later)."""
        return "wake_word" if self.wake_word_rooms.get(room, self.wake_word) == "required" else "always"

    def e2ee_for(self, room: str) -> bool:
        return self.e2ee_default and room not in self.plaintext_rooms

    def client_url(self) -> str:
        """The URL clients connect to: the remote URL in remote mode, else the LAN URL."""
        return self.remote_public_url if self.remote_enabled and self.remote_public_url else self.livekit_url


# Settings that are lists: decided by name, not by what the file happens to hold, so an override of a key the file
# leaves out is still split on commas (a bare string would otherwise become a set of single characters).
LIST_KEYS = {("rooms", "names"), ("e2ee", "plaintext_rooms"), ("e2ee", "plaintext_identities"),
             ("participants", "adults"), ("participants", "teens"), ("participants", "children"),
             ("participants", "shared"), ("agent", "wake_phrases")}
WAKE_WORD_MODES = ("off", "required")
DEFAULT_WAKE_WORD = "required"


def wake_word_status_line(cfg: Config, room: str | None = None) -> str:
    """One-line description of which call wake-word setting is in force and how to change it."""
    if room is not None:
        effective = "required" if cfg.wake_mode_for(room) == "wake_word" else "off"
        return (f"wake word for {room}: {effective} "
                '(set [agent] wake_word = "off" or "required", or [agent.wake_word_rooms] to change)')
    overrides = ", ".join(f"{r}={m}" for r, m in sorted(cfg.wake_word_rooms.items()))
    suffix = f"; room overrides: {overrides}" if overrides else ""
    return (f"wake word for calls: {cfg.wake_word}{suffix} "
            '(set [agent] wake_word = "off" or "required", or [agent.wake_word_rooms] to change)')
SECTIONS = {"livekit", "rooms", "e2ee", "stt", "tts", "llm", "remote", "agent", "participants", "core", "people", "hosted_voice"}
ENGINES = ("session", "core")
BRAINS = ("shim", "core")
ROLE_KEYS = {"adults": Role.ADULT, "teens": Role.TEEN, "children": Role.CHILD}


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


def parse_config(raw: dict[str, Any], environ: Mapping[str, str] | None = None) -> Config:
    """Validate a parsed TOML document (after environment overrides) into a Config."""
    environ = os.environ if environ is None else environ
    raw = {k: dict(v) if isinstance(v, dict) else v for k, v in raw.items()}
    _apply_env(raw, environ)
    errors: list[str] = []
    lk, rooms, e2ee = raw.get("livekit") or {}, raw.get("rooms") or {}, raw.get("e2ee") or {}
    llm, remote, agent = raw.get("llm") or {}, raw.get("remote") or {}, raw.get("agent") or {}
    brain = str(agent.get("brain") or "core").strip().lower()
    url = url_setting(lk.get("url"), "[livekit] url", ("ws", "wss"), errors)
    names = tuple(str(r) for r in rooms.get("names") or [])
    if not names:
        errors.append("[rooms] names must list at least one room")
    plain = frozenset(str(r) for r in e2ee.get("plaintext_rooms") or [])
    if unknown := sorted(plain - set(names)):
        errors.append(f"[e2ee] plaintext_rooms not in [rooms] names: {', '.join(unknown)}")
    e2ee_default = flag(e2ee, "default", "[e2ee] default", True, errors)
    e2ee_env = str(e2ee.get("key_env") or "LIVEKIT_E2EE_KEY")
    if any(e2ee_default and r not in plain for r in names) and not secret(e2ee_env, environ):
        errors.append(f"E2EE is on for at least one room but the environment variable {e2ee_env} (shared key) is not set")
    hosted_voice = hosted_voice_section(raw, errors)
    hearing = stt_settings(raw, errors)
    tts_ep, tts_voice, sample_rate = local_voice(raw, hosted_voice, errors)
    base = (url_setting(llm.get("base_url"), "[llm] base_url", ("http", "https"), errors)
            if llm or brain == "shim" else "")
    allow_hosted = flag(llm, "allow_hosted_llm", "[llm] allow_hosted_llm", False, errors)
    if base and not allow_hosted and not on_house_network(base):
        errors.append(f"[llm] base_url {base!r} is not on the house network (loopback, private address, .local or "
                      "a single-label name; 100.64.0.0/10 CGNAT counts as private): every room transcript would be sent to it, bypassing the shim's room "
                      "rules; set [llm] allow_hosted_llm = true only if that is intended")
    if (llm or brain == "shim") and not str(llm.get("model") or "").strip():
        errors.append("[llm] model is required")
    remote_on = flag(remote, "enabled", "[remote] enabled", False, errors)
    public = str(remote.get("public_url") or "").strip() or None
    if remote_on and (not e2ee_default or plain):
        errors.append("[remote] enabled requires every room to be end-to-end encrypted: set [e2ee] default = true "
                      "and no plaintext_rooms, or turn remote off")
    if remote_on:
        url_setting(public, "[remote] public_url (required when remote is enabled)", ("wss",), errors)
    ttl = number(lk, "token_ttl_seconds", "[livekit] token_ttl_seconds", 600, int, errors)
    if not 30 <= ttl <= 3600 and not any("token_ttl_seconds" in e for e in errors):
        errors.append(f"[livekit] token_ttl_seconds must be 30-3600, got {ttl}")
    playout = number(agent, "playout_timeout_s", "[agent] playout_timeout_s", 30.0, float, errors, positive=True)
    announce_wait = number(agent, "announce_wait_s", "[agent] announce_wait_s", 30.0, float, errors, minimum=0)
    guard_ms = number(agent, "echo_guard_ms", "[agent] echo_guard_ms", 300, int, errors, minimum=0)
    interruption = number(agent, "min_interruption_duration", "[agent] min_interruption_duration", 0.5, float, errors,
                           minimum=0)
    barge = flag(agent, "barge_in", "[agent] barge_in", False, errors)
    barge_ms = number(agent, "barge_in_ms", "[agent] barge_in_ms", 250, int, errors, positive=True)
    barge_words = number(agent, "barge_in_min_words", "[agent] barge_in_min_words", 2, int, errors, minimum=0)
    barge_verify = number(agent, "barge_in_verify_ms", "[agent] barge_in_verify_ms", 700, int, errors, positive=True)
    barge_pause = flag(agent, "barge_in_pause", "[agent] barge_in_pause", True, errors)
    barge_voice = number(agent, "barge_in_voice_ms", "[agent] barge_in_voice_ms", 240, int, errors, minimum=0)
    wake = str(agent.get("wake_word") or DEFAULT_WAKE_WORD).strip().lower()
    if wake not in WAKE_WORD_MODES:
        errors.append(f"[agent] wake_word must be one of {', '.join(WAKE_WORD_MODES)}, got {wake!r}")
    phrases_raw = agent.get("wake_phrases")
    phrases = tuple(str(p).strip() for p in (phrases_raw if phrases_raw is not None else ("librarian", "hey librarian"))
                    if str(p).strip())
    if not phrases:
        errors.append("[agent] wake_phrases must list at least one phrase")
    wake_idle = number(agent, "wake_idle_s", "[agent] wake_idle_s", 20.0, float, errors, positive=True)
    target_words = number(agent, "reply_target_max_words", "[agent] reply_target_max_words", 40, int, errors, positive=True)
    detail_words = number(agent, "reply_detail_max_words", "[agent] reply_detail_max_words", 75, int, errors, positive=True)
    for key, value in (("reply_target_max_words", target_words), ("reply_detail_max_words", detail_words)):
        if not 5 <= value <= 2000:  # the core's turn.start refuses anything else: every turn would fail
            errors.append(f"[agent] {key} must be between 5 and 2000 words, got {value!r}")
    absolute_words: int | None = None
    if agent.get("reply_absolute_max_words") is not None:
        absolute_words = number(agent, "reply_absolute_max_words", "[agent] reply_absolute_max_words", 48, int, errors,
                                 positive=True)
        if absolute_words < target_words:
            errors.append("[agent] reply_absolute_max_words must be at least reply_target_max_words")
    stream_first = flag(agent, "stream_first_sentence", "[agent] stream_first_sentence", False, errors)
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
    core_cfg = core_section(raw, errors)
    if raw.get("hosted_voice") is not None and (brain != "core" or engine != "core"):
        errors.append("[hosted_voice] needs [agent] engine = 'core' and brain = 'core': only the household core says which replies stay home")
    if brain == "core":
        if engine != "core":
            errors.append("[agent] brain = 'core' requires [agent] engine = 'core'")
        if core_cfg is None and not any("[core]" in e for e in errors):
            errors.append("[agent] brain = 'core' requires the [core] section")
    directory = _participants(raw, errors)
    people: People | None = None
    unknown_ceiling = Tier.RESTRICTED
    if "people" in raw:
        people_raw = raw.get("people")
        if not isinstance(people_raw, dict):
            errors.append("[people] must be a table")
        else:
            if extra := sorted(set(people_raw) - set(PEOPLE_KEYS)):
                errors.append(f"[people] unknown key(s): {', '.join(extra)}")
            people = people_section(people_raw, errors)
            unknown_ceiling = unknown_ceiling_setting(people_raw, errors)
    voices_apart = brain == "core" and (people is not None or (core_cfg is not None and core_cfg.voice_check != "off"))
    turn_detector = parse_turn_detector_settings(agent, "[agent]", errors, voices_apart=voices_apart)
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
        e2ee_key_env=e2ee_env, stt=hearing.endpoint, stt_language=hearing.language,
        tts=tts_ep, tts_voice=tts_voice, tts_sample_rate=sample_rate,
        llm_base_url=base, allow_hosted_llm=allow_hosted, llm_model=str(llm.get("model") or ""),
        llm_api_key_env=str(llm.get("api_key_env") or "") or None,
        agent_name=str(agent.get("name") or "onmysayso-agent"),
        remote_enabled=remote_on, remote_public_url=public, token_ttl_seconds=ttl,
        min_interruption_duration=interruption, echo_guard_s=guard_ms / 1000, playout_timeout_s=playout, announce_wait_s=announce_wait,
        engine=engine, participants=directory, brain=brain, core=core_cfg,
        barge_in=barge, barge_in_ms=barge_ms, barge_in_min_words=barge_words,
        barge_in_verify_ms=barge_verify, barge_in_voice_ms=barge_voice, barge_in_pause=barge_pause, wake_word=wake, wake_phrases=phrases, wake_idle_s=wake_idle,
        wake_word_rooms=wake_rooms, reply_target_max_words=target_words, reply_absolute_max_words=absolute_words,
        reply_detail_max_words=detail_words, stream_first_sentence=stream_first,
        turn_detector=turn_detector,
        people=people, unknown_ceiling=unknown_ceiling, hosted_voice=hosted_voice)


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
