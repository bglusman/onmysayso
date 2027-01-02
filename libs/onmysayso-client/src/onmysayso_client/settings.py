"""Settings every voice client of the core reads the same way: the ``[core]`` section, typed values with every problem listed at
once, secrets named by environment variable (never in a file), and the rule that a core connection without encryption stays on the house network."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse


class ConfigError(ValueError):
    """One or more configuration problems; the message lists all of them."""


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int


KNOWN_CAPABILITIES = ("stream",)


@dataclass(frozen=True)
class CoreConfig:
    url: str                         # wss:// URL of core-py, or ws:// on the house network (no query string)
    device_id: str                   # gateway device id configured in core-py
    token_env: str                   # environment variable holding the gateway device token (never the token)
    connect_timeout_s: float = 5.0
    turn_timeout_s: float = 20.0
    reidentify_min_score: float = 0.6
    voice_check: str = "off"         # "off" or "windows"
    voice_labels: Mapping[str, str] = field(default_factory=dict)  # lowercase account -> enrolled voice label
    voice_model: str | None = None
    voice_profiles: str | None = None
    heartbeat_s: float | None = None  # ping an idle connection this often, so a dead tunnel is noticed (None: never)
    stream_url: str | None = None  # reachable HTTP(S) base URL devices use to fetch /stream/<token> when url is loopback
    disable_capabilities: tuple[str, ...] = ()  # declared transport capabilities withheld from hello and unwired


def secret(env_name: str | None, environ: Mapping[str, str] | None = None) -> str | None:
    """The value of the named environment variable, or None when unset or blank. Never logged."""
    if not env_name:
        return None
    return ((environ if environ is not None else os.environ).get(env_name) or "").strip() or None


_TRUE, _FALSE = ("1", "true", "yes", "on"), ("0", "false", "no", "off")


def flag(raw: dict[str, Any], key: str, name: str, default: bool, errors: list[str]) -> bool:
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


def number(raw: dict[str, Any], key: str, name: str, default: int | float, kind: type, errors: list[str],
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


VOICE_CHECKS = ("off", "windows")

_CORE_KEYS = frozenset({
    "url", "device_id", "token_env", "connect_timeout_s", "turn_timeout_s",
    "reidentify_min_score", "voice_check", "voice_labels", "voice_model", "voice_profiles",
    "stream_url", "disable_capabilities",
})


def core_section(raw: dict[str, Any], errors: list[str]) -> CoreConfig | None:
    """Validate optional ``[core]`` section (gateway WebSocket client settings). ``wss`` may go to any host: its certificate is checked, and
    where the core runs is the user's choice. Plain ``ws`` stays on the house network."""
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
        url = url_setting(sec.get("url"), "[core] url", ("ws", "wss"), errors, hide_value=True)
    except ValueError:
        errors.append("[core] url is malformed")
        url = ""
    if url:
        u = urlparse(url)
        if u.username is not None or u.password is not None:
            errors.append("[core] url must not contain user information")
        if u.query or u.fragment:
            errors.append("[core] url must not contain a query string or fragment")
        if u.scheme == "ws" and u.hostname and not on_house_network(url):
            errors.append(
                "[core] url must be wss unless it is on the house network (loopback, private address, .local or "
                "a single-label name; 100.64.0.0/10 CGNAT counts as private)"
            )
    device_id = str(sec.get("device_id") or "").strip()
    if not device_id:
        errors.append("[core] device_id is required")
    token_env = str(sec.get("token_env") or "").strip()
    if not token_env:
        errors.append("[core] token_env is required (name of the environment variable holding the gateway token)")
    connect_timeout_s = number(sec, "connect_timeout_s", "[core] connect_timeout_s", 5.0, float, errors, positive=True)
    turn_timeout_s = number(sec, "turn_timeout_s", "[core] turn_timeout_s", 20.0, float, errors, positive=True)
    reid_min = number(sec, "reidentify_min_score", "[core] reidentify_min_score", 0.6, float, errors, minimum=0)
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
        from onmysayso_voice.speakerid.embedders import MODELS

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
    stream_url: str | None = None
    if sec.get("stream_url") is not None and str(sec.get("stream_url")).strip():
        try:
            su = url_setting(sec.get("stream_url"), "[core] stream_url", ("http", "https"), errors, hide_value=True)
        except ValueError:
            errors.append("[core] stream_url is malformed")
            su = ""
        if su:
            sp = urlparse(su)
            if sp.username is not None or sp.password is not None:
                errors.append("[core] stream_url must not contain user information")
            elif sp.query or sp.fragment:
                errors.append("[core] stream_url must not contain a query string or fragment")
            elif sp.hostname and (sp.hostname.lower() == "localhost" or _is_loopback_ip(sp.hostname)):
                errors.append("[core] stream_url must not be a loopback address (devices cannot reach 127.0.0.1 or localhost)")
            else:
                stream_url = su.rstrip("/")
    disable_capabilities: list[str] = []
    if "disable_capabilities" in sec and sec["disable_capabilities"] is not None:
        raw_dis = sec["disable_capabilities"]
        if not isinstance(raw_dis, list) or not all(isinstance(x, str) and x.strip() for x in raw_dis):
            errors.append("[core] disable_capabilities must be a list of capability names")
        else:
            seen_dis: set[str] = set()
            for item in raw_dis:
                name = item.strip().lower()
                if name not in KNOWN_CAPABILITIES:
                    errors.append(
                        f"[core] disable_capabilities contains unknown capability {item!r} "
                        f"(known: {', '.join(KNOWN_CAPABILITIES)})"
                    )
                elif name not in seen_dis:
                    seen_dis.add(name)
                    disable_capabilities.append(name)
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
        stream_url=stream_url,
        disable_capabilities=tuple(disable_capabilities),
    )


_HOSTED_VOICE_KEYS = frozenset({"provider", "voice", "style", "model", "key_env", "timeout_s"})


@dataclass(frozen=True)
class HostedVoiceConfig:
    provider: str                    # one of onmysayso_voice.voices.HOSTED_CHOICES
    key_env: str                     # environment variable holding the provider's key (never the key)
    voice: str | None = None
    style: str | None = None
    model: str | None = None
    timeout_s: float = 5.0           # the longest wait for the next piece of audio before the local voice takes over


def hosted_voice_section(raw: dict[str, Any], errors: list[str]) -> HostedVoiceConfig | None:
    """The optional ``[hosted_voice]`` section. Without it no reply is ever sent to a hosted voice. It needs ``[core]``:
    only the household core says which replies stay home."""
    if raw.get("hosted_voice") is None:
        return None
    sec = raw["hosted_voice"]
    if not isinstance(sec, dict):
        errors.append("[hosted_voice] must be a table")
        return None
    from onmysayso_voice.hosted_tts import HOSTED_DEFAULTS

    if "key" in sec or "api_key" in sec:
        errors.append("[hosted_voice] the key must not appear in config; set key_env to an environment variable name")
    if unknown := sorted(set(sec) - _HOSTED_VOICE_KEYS - {"key", "api_key"}):
        errors.append(f"[hosted_voice] unknown key(s): {', '.join(unknown)}")
    if not raw.get("core"):
        errors.append("[hosted_voice] needs [core]: only the household core says which replies stay home")
    provider = str(sec.get("provider") or "").strip().lower()
    if provider not in HOSTED_DEFAULTS:
        errors.append(f"[hosted_voice] provider must be one of {', '.join(HOSTED_DEFAULTS)}, got {provider!r}")
        return None
    text = {k: str(sec.get(k) or "").strip() or None for k in ("voice", "style", "model", "key_env")}
    return HostedVoiceConfig(
        provider=provider, key_env=text["key_env"] or HOSTED_DEFAULTS[provider][0], voice=text["voice"], style=text["style"],
        model=text["model"], timeout_s=number(sec, "timeout_s", "[hosted_voice] timeout_s", 5.0, float, errors, positive=True))


def spoken_voice(local: Any, cfg: HostedVoiceConfig | None, environ: Mapping[str, str] | None = None, *,
                 sample_rate: int = 24000) -> Any:
    """The synthesizer a voice client speaks with: ``local``, or the chosen hosted voice with ``local`` (which may then be
    None) beside it. ``sample_rate``: what the hosted voice is given at when there is no local one.
    Raises ``ConfigError`` when one is chosen and its key is not in the environment."""
    if cfg is None:
        return local
    from onmysayso_voice.hosted_tts import SpokenVoice

    key = secret(cfg.key_env, environ)
    if key is None:
        # Only the usual name is repeated: somebody may have put the key itself in key_env.
        from onmysayso_voice.hosted_tts import HOSTED_DEFAULTS

        usual = HOSTED_DEFAULTS[cfg.provider][0]
        which = usual if cfg.key_env == usual else "the variable that key_env names (a variable's name, never the key)"
        raise ConfigError(f"set {which} in the environment (the key of the [hosted_voice] provider)")
    return SpokenVoice(local, cfg.provider, key, voice=cfg.voice, style=cfg.style, model=cfg.model, timeout_s=cfg.timeout_s,
                       sample_rate=sample_rate)


def _is_loopback_ip(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint(raw: dict[str, Any], section: str, errors: list[str]) -> Endpoint:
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


@dataclass(frozen=True)
class SttSettings:
    """The ``stt`` section: a Wyoming speech-to-text server and the language spoken to it."""

    endpoint: Endpoint
    language: str


@dataclass(frozen=True)
class TtsSettings:
    """The ``tts`` section: a Wyoming text-to-speech server, its voice, and the rate the sound is expected in."""

    endpoint: Endpoint
    voice: str | None
    sample_rate: int


STT_KEYS = frozenset({"host", "port", "language"})
TTS_KEYS = frozenset({"host", "port", "voice", "sample_rate"})


def stt_settings(raw: dict[str, Any], errors: list[str]) -> SttSettings:
    """``raw`` is the whole settings file; the same section in a satellite's file and in the core's."""
    s = raw.get("stt") or {}
    return SttSettings(endpoint(raw, "stt", errors), str(s.get("language") or "en"))


def tts_settings(raw: dict[str, Any], errors: list[str]) -> TtsSettings:
    s = raw.get("tts") or {}
    return TtsSettings(endpoint(raw, "tts", errors), str(s.get("voice") or "") or None,
                       number(s, "sample_rate", "[tts] sample_rate", 24000, int, errors, positive=True))


def local_voice(raw: dict[str, Any], hosted: HostedVoiceConfig | None, errors: list[str]) -> tuple[Endpoint | None, str | None, int]:
    """A satellite's ``[tts]``: the speech server at home, its voice and the rate. The server may be left out only where a
    hosted voice is chosen."""
    table = raw.get("tts") or {}
    if hosted is not None and not str(table.get("host") or "").strip() and table.get("port") is None:
        return None, None, number(table, "sample_rate", "[tts] sample_rate", 24000, int, errors, positive=True)
    speaking = tts_settings(raw, errors)
    return speaking.endpoint, speaking.voice, speaking.sample_rate


def url_setting(value: Any, name: str, schemes: tuple[str, ...], errors: list[str], *, hide_value: bool = False) -> str:
    v = str(value or "").strip()
    u = urlparse(v)
    if not v or u.scheme not in schemes or not u.hostname:
        detail = "" if hide_value else f", got {v!r}"
        errors.append(f"{name} must be a URL starting with {' or '.join(s + '://' for s in schemes)}{detail}")
    return v


CGNAT = ipaddress.ip_network("100.64.0.0/10")  # shared address space (Tailscale and similar): the house's own overlay

_NUMERIC_LABEL = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)")


def ip_on_house_network(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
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


def on_house_network(url: str) -> bool:
    """Judge the host the way a connecting client would read it. An address (IPv4 in any inet_aton spelling such as
    ``134744072`` or ``0x7f.1``, IPv6, IPv4-mapped) is judged by its parsed value: loopback, private or CGNAT. Otherwise
    ``localhost``, a ``.local`` name or a single-label name (a compose service); a name made only of numeric labels that
    no parser accepted is refused. Names are judged by shape: no DNS lookup is ever made."""
    if not url.isascii() or re.search(r"[\\\s\x00-\x1f]", url):  # urlparse would case-fold or normalise lookalikes
        return False
    try:
        named = urlparse(url).hostname or ""
    except ValueError:
        return False
    host = named.rstrip(".")
    if named != host and "." not in host and host != "localhost":  # "ai." with its dot is the top-level domain and no name at home
        return False
    if not re.fullmatch(r"[a-z0-9._:-]+", host):  # plain ASCII only: no lookalike dots, digits, letters or controls
        return False
    try:
        return ip_on_house_network(ipaddress.ip_address(host))
    except ValueError:
        pass
    if (packed := _aton(host)) is not None:
        return ip_on_house_network(packed)
    labels = host.split(".")
    if all(_NUMERIC_LABEL.fullmatch(x) for x in labels):
        return False
    return host == "localhost" or host.endswith(".local") or len(labels) == 1


def host_on_house_network(host: str) -> bool:
    """Whether a bare hostname or IP literal (including IPv6, bracketed or not) is on the house network."""
    raw = host.strip()
    if not raw or not raw.isascii() or re.search(r"[\s\x00-\x1f/\\?#@]", raw):
        return False
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")):
            return False
        inner = raw[1:-1]
        try:
            ipaddress.IPv6Address(inner)
        except ValueError:
            return False
        return on_house_network(f"http://[{inner}]")
    if ":" in raw:
        try:
            ipaddress.IPv6Address(raw)
        except ValueError:
            return False
        return on_house_network(f"http://[{raw}]")
    return on_house_network(f"http://{raw}")
