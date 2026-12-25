"""``[matrix]``: the Matrix (Element Call) adapter's settings, parsed from the same site file as the rest of the agent.

Nothing site-specific is in code: the homeserver, account and rooms come from the file; the access token only from the
environment variable the file names. ``allow_unencrypted_rooms`` is false unless set, and while it is true every status
report and every call join says so (``doctor_findings``).
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from onmysayso_client.settings import ConfigError, flag, number, on_house_network, secret
from livekit_agent.config import CONFIG_ENV, Config, load_config

MEMBERSHIPS = ("legacy", "sticky")
JWT_MODES = ("homeserver", "service")
ROOM_ID = re.compile(r"![^\s:]+(?::[^\s]+)?")
USER_ID = re.compile(r"@[^\s:]+:[^\s]+")


@dataclass(frozen=True)
class MatrixConfig:
    homeserver_url: str
    user_id: str
    device_id: str
    access_token_env: str
    rooms: tuple[str, ...]            # room allowlist (room ids): the agent joins calls in these rooms only
    allow_unencrypted_rooms: bool     # FIRST-TEST switch: join calls whose media is not end-to-end encrypted
    membership: str                   # "legacy" (state event) or "sticky" (unverified)
    jwt_mode: str                     # "homeserver" (MSC4512 get_token through the homeserver) or "service" (direct, OpenID)
    jwt_service_url: str | None       # jwt_mode = "service": the lk-jwt-service base URL; None otherwise
    sfu_url: str | None               # override the SFU URL otherwise taken from the homeserver's RTC transports
    membership_expires_ms: int
    fallback_expires_ms: int          # membership lifetime when the homeserver has no delayed events (short: nothing clears it)
    delayed_leave_ms: int             # the homeserver removes our membership this long after the agent dies
    restart_ms: int                   # how often the delayed leave is pushed back (must be well under delayed_leave_ms)
    sync_timeout_ms: int
    resolve_wait_s: float             # how long a new participant may wait for its membership event to explain it
    accept_dm_from: tuple[str, ...] = ()  # accounts whose direct-message invites are accepted (empty: none)
    dm_auto_allow: bool = False       # a direct room from such an account is added to the live allowlist (and remembered)
    display_name: str | None = None   # the agent's Matrix display name, set at start when it differs


def _text(raw: dict[str, Any], key: str) -> str:
    return str(raw.get(key) or "").strip()


def parse_matrix(raw: dict[str, Any], environ: Mapping[str, str] | None = None) -> MatrixConfig:
    """Validate ``[matrix]``; every problem is listed at once, like the rest of the config."""
    m = dict(raw.get("matrix") or {})
    errors: list[str] = []
    hs = _text(m, "homeserver_url").rstrip("/")
    u = urlparse(hs)
    if u.scheme not in ("https", "http") or not u.hostname:
        errors.append(f"[matrix] homeserver_url must be an http(s) URL, got {hs!r}")
    elif u.scheme == "http" and not on_house_network(hs):
        errors.append("[matrix] homeserver_url must be https unless it is on the house network (the access token is sent to it)")
    user, device = _text(m, "user_id"), _text(m, "device_id")
    if not USER_ID.fullmatch(user):
        errors.append(f"[matrix] user_id must look like @name:server, got {user!r}")
    if not device:
        errors.append("[matrix] device_id is required (a stable name for this agent's device)")
    rooms = tuple(str(r).strip() for r in m.get("rooms") or [])
    if not rooms:
        errors.append("[matrix] rooms must list at least one room id (the allowlist)")
    errors += [f"[matrix] rooms entry {r!r} is not a room id (!id:server or v12 !hash)" for r in rooms if not ROOM_ID.fullmatch(r)]
    allow = flag(m, "allow_unencrypted_rooms", "[matrix] allow_unencrypted_rooms", False, errors)
    membership = (_text(m, "membership") or "legacy").lower()
    if membership not in MEMBERSHIPS:
        errors.append(f"[matrix] membership must be one of {', '.join(MEMBERSHIPS)}, got {membership!r}")
    mode = (_text(m, "jwt_mode") or "homeserver").lower()
    if mode not in JWT_MODES:
        errors.append(f"[matrix] jwt_mode must be one of {', '.join(JWT_MODES)}, got {mode!r}")
    svc = _text(m, "jwt_service_url").rstrip("/") or None
    if mode == "service" and (svc is None or urlparse(svc).scheme not in ("https", "http")):
        errors.append("[matrix] jwt_mode = service needs jwt_service_url (an http(s) URL)")
    if svc is not None and urlparse(svc).scheme == "http" and not on_house_network(svc):
        errors.append("[matrix] jwt_service_url must be https unless it is on the house network (an OpenID token is sent to it)")
    sfu = _text(m, "sfu_url") or None
    if sfu is not None and urlparse(sfu).scheme not in ("ws", "wss"):
        errors.append(f"[matrix] sfu_url must start with ws:// or wss://, got {sfu!r}")
    elif sfu is not None and urlparse(sfu).scheme == "ws" and not on_house_network(sfu):
        errors.append("[matrix] sfu_url must be wss unless it is on the house network (the call's access token goes to it)")
    expires = number(m, "membership_expires_ms", "[matrix] membership_expires_ms", 14_400_000, int, errors, positive=True)
    fallback = number(m, "fallback_expires_ms", "[matrix] fallback_expires_ms", 120_000, int, errors, positive=True)
    if fallback < 20_000:
        errors.append("[matrix] fallback_expires_ms must be at least 20000 (the membership is refreshed at half of it)")
    delay = number(m, "delayed_leave_ms", "[matrix] delayed_leave_ms", 18_000, int, errors, positive=True)
    restart = number(m, "restart_ms", "[matrix] restart_ms", 4_000, int, errors, positive=True)
    if restart * 2 > delay:
        errors.append("[matrix] restart_ms must be at most half of delayed_leave_ms")
    sync = number(m, "sync_timeout_ms", "[matrix] sync_timeout_ms", 30_000, int, errors, positive=True)
    wait = number(m, "resolve_wait_s", "[matrix] resolve_wait_s", 5.0, float, errors, minimum=0)
    dm_from = tuple(str(u).strip() for u in m.get("accept_dm_from") or [])
    errors += [f"[matrix] accept_dm_from entry {u!r} is not an account (@name:server)" for u in dm_from if not USER_ID.fullmatch(u)]
    dm_auto = flag(m, "dm_auto_allow", "[matrix] dm_auto_allow", False, errors)
    if errors:
        raise ConfigError("invalid [matrix] configuration:\n  - " + "\n  - ".join(errors))
    return MatrixConfig(hs, user, device, _text(m, "access_token_env") or "MATRIX_ACCESS_TOKEN", rooms, allow, membership,
                        mode, svc, sfu, expires, fallback, delay, restart, sync, wait, dm_from, dm_auto,
                        _text(m, "display_name") or None)


def load_matrix(path: str | Path | None = None, environ: Mapping[str, str] | None = None) -> tuple[Config, MatrixConfig]:
    """The agent config and its ``[matrix]`` section from one file. The access token is checked to be set."""
    cfg = load_config(path, environ)
    p = Path(path or (os.environ if environ is None else environ)[CONFIG_ENV])  # load_config already checked it is set
    mcfg = parse_matrix(tomllib.loads(p.read_text()), environ)
    if secret(mcfg.access_token_env, environ) is None:
        raise ConfigError(f"set {mcfg.access_token_env} in the environment (the Matrix access token)")
    return cfg, mcfg


def doctor_findings(mcfg: MatrixConfig, delayed_events: bool | None = None) -> list[str]:
    """What a status or doctor report must show. Empty means nothing unusual. ``delayed_events``: whether the homeserver
    advertises MSC4140 (None: not known)."""
    out = []
    if delayed_events is False and mcfg.membership == "legacy":
        out.append("WARNING the homeserver does not advertise delayed events (MSC4140): the agent's call membership is a plain "
                   f"state event that lives {mcfg.fallback_expires_ms // 1000} s and is refreshed; after a crash it stays that long.")
    if mcfg.allow_unencrypted_rooms:
        out.append("WARNING matrix.allow_unencrypted_rooms is true: calls in rooms WITHOUT end-to-end encryption are joined and "
                   "their audio is not protected from the homeserver and SFU operators. First-test setting; turn it off after.")
    if mcfg.accept_dm_from and not mcfg.dm_auto_allow:
        out.append("NOTE matrix.accept_dm_from is set but dm_auto_allow is false: direct chats are not joined; their room id is "
                   "logged so it can be added to matrix.rooms.")
    if mcfg.membership == "sticky":
        out.append("NOTE matrix.membership = sticky is unverified against a live homeserver; legacy is the default (its shape is copied from matrix-js-sdk and not yet checked against a live homeserver either).")
    return out
