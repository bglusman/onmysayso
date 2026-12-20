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
    barge_in: bool = False           # core engine: talking over a reply cuts it (only where clients cancel echo)
    barge_in_ms: int = 250           # core engine: speech needed to cut a reply when barge_in is on
    extras: dict[str, Any] = field(default_factory=dict)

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
             ("participants", "shared")}
SECTIONS = {"livekit", "rooms", "e2ee", "stt", "tts", "llm", "remote", "agent", "participants"}
ENGINES = ("session", "core")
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


def _endpoint(raw: dict[str, Any], section: str, errors: list[str]) -> Endpoint:
    s = raw.get(section) or {}
    host, port = str(s.get("host") or "").strip(), s.get("port")
    if not host:
        errors.append(f"[{section}] host is required")
    try:
        port_n = int(port)
        if isinstance(port, bool) or not 0 < port_n < 65536:
            raise ValueError
    except (TypeError, ValueError):
        errors.append(f"[{section}] port must be 1-65535, got {port!r}")
        port_n = 0
    return Endpoint(host, port_n)


def _url(value: Any, name: str, schemes: tuple[str, ...], errors: list[str]) -> str:
    v = str(value or "").strip()
    u = urlparse(v)
    if not v or u.scheme not in schemes or not u.hostname:
        errors.append(f"{name} must be a URL starting with {' or '.join(s + '://' for s in schemes)}, got {v!r}")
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
    base = _url(llm.get("base_url"), "[llm] base_url", ("http", "https"), errors)
    allow_hosted = _flag(llm, "allow_hosted_llm", "[llm] allow_hosted_llm", False, errors)
    if base and not allow_hosted and not _on_house_network(base):
        errors.append(f"[llm] base_url {base!r} is not on the house network (loopback, private address, .local or "
                      "a single-label name; 100.64.0.0/10 CGNAT counts as private): every room transcript would be sent to it, bypassing the shim's room "
                      "rules; set [llm] allow_hosted_llm = true only if that is intended")
    if not str(llm.get("model") or "").strip():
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
    engine = str(agent.get("engine") or "session").strip().lower()
    if engine not in ENGINES:
        errors.append(f"[agent] engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    directory = _participants(raw, errors)
    if barge and engine != "core" and not errors:
        log.warning("[agent] barge_in is on but engine is %r: only engine = \"core\" reads it, so it has no effect", engine)
    if errors:
        raise ConfigError("invalid LiveKit agent configuration:\n  - " + "\n  - ".join(errors))
    return Config(
        livekit_url=url, api_key_env=str(lk.get("api_key_env") or "LIVEKIT_API_KEY"),
        api_secret_env=str(lk.get("api_secret_env") or "LIVEKIT_API_SECRET"), rooms=names,
        e2ee_default=e2ee_default, plaintext_rooms=plain,
        plaintext_identities=frozenset(str(i) for i in e2ee.get("plaintext_identities") or []),
        e2ee_key_env=e2ee_env, stt=stt, stt_language=str((raw.get("stt") or {}).get("language") or "en"),
        tts=tts_ep, tts_voice=str(tts.get("voice") or "") or None, tts_sample_rate=sample_rate,
        llm_base_url=base, allow_hosted_llm=allow_hosted, llm_model=str(llm.get("model")),
        llm_api_key_env=str(llm.get("api_key_env") or "") or None,
        agent_name=str(agent.get("name") or "librarian-agent"),
        remote_enabled=remote_on, remote_public_url=public, token_ttl_seconds=ttl,
        min_interruption_duration=interruption, echo_guard_s=guard_ms / 1000, playout_timeout_s=playout, engine=engine, participants=directory,
        barge_in=barge, barge_in_ms=barge_ms)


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
