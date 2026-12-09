"""Home Assistant client for the PTT demo, locked to a hard allowlist of office lights.

Only ``light.turn_on`` / ``light.turn_off`` on entity IDs in ``OFFICE_LIGHTS`` can ever be sent. Every
other entity, domain or service is refused in code (``AllowlistError``), whatever the router or LLM says.
Dry-run is the default: the exact service call is logged and nothing is sent.

Reads (``state``) have their own allowlist, separate from the write allowlist: the weather entity,
office sensors (``sensor.office_*``), the office light itself, and anything added to ``read_allowlist``. A hard
domain denylist (locks, alarms, cameras, people, device trackers) applies to guests and children even if such an
entity is listed. Dry-run governs service calls only: a read on the allowlist is a GET with no side effect, and
the weather skill needs the real value.

Credentials come from the environment (``HOME_ASSISTANT_TOKEN``, set by the launcher) and are
never printed. The URL defaults to http://homeassistant.local:8123 (``HOME_ASSISTANT_URL`` overrides).
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# An example: the one light this demo may switch. Put your own entity here.
OFFICE_LIGHTS: frozenset[str] = frozenset({"light.office_lamp"})
OFFICE_LIGHT = "light.office_lamp"  # the one light the office_light skill and tool switch
ALLOWED_SERVICES: frozenset[str] = frozenset({"turn_on", "turn_off"})
READ_ALLOWLIST: frozenset[str] = frozenset({"weather.forecast_home"}) | OFFICE_LIGHTS
READ_PATTERNS: tuple[str, ...] = (r"sensor\.office_[a-z0-9_]+",)
RESTRICTED_READ_DOMAINS: frozenset[str] = frozenset(
    {"lock", "alarm_control_panel", "camera", "person", "device_tracker"})
DEFAULT_URL = "http://homeassistant.local:8123"


class AllowlistError(PermissionError):
    pass


class HaError(RuntimeError):
    pass


def check_allowed(entity_id: str, service: str, allowlist: frozenset[str] = OFFICE_LIGHTS) -> None:
    """Raise AllowlistError unless this is light.turn_on/turn_off on an allowlisted entity."""
    domain = entity_id.split(".", 1)[0]
    if domain != "light":
        raise AllowlistError(f"domain {domain!r} is not allowed (lights only)")
    if entity_id not in allowlist:
        raise AllowlistError(f"entity {entity_id!r} is not on the office allowlist")
    if service not in ALLOWED_SERVICES:
        raise AllowlistError(f"service light.{service} is not allowed")


def check_readable(entity_id: str, read_allowlist: frozenset[str] = READ_ALLOWLIST,
                   restricted: bool = False) -> None:
    """Raise AllowlistError unless ``entity_id`` may be read. ``restricted`` (guest or child): the domain
    denylist wins over any allowlist entry."""
    domain = entity_id.split(".", 1)[0]
    if restricted and domain in RESTRICTED_READ_DOMAINS:
        raise AllowlistError(f"domain {domain!r} cannot be read by guests or children")
    if entity_id in read_allowlist or any(re.fullmatch(p, entity_id) for p in READ_PATTERNS):
        return
    raise AllowlistError(f"entity {entity_id!r} is not on the read allowlist")


@dataclass
class HaClient:
    token: str | None = None
    url: str = DEFAULT_URL
    dry_run: bool = True
    allowlist: frozenset[str] = OFFICE_LIGHTS  # WRITE allowlist (light service calls)
    read_allowlist: frozenset[str] = READ_ALLOWLIST
    office_light: str = OFFICE_LIGHT
    timeout: float = 5.0
    calls: list[dict[str, Any]] = field(default_factory=list)  # every service call attempted (dry or real)

    @classmethod
    def from_env(cls, dry_run: bool = True) -> HaClient:
        tok = os.environ.get("HOME_ASSISTANT_TOKEN") or os.environ.get("HASS_TOKEN") or None
        url = os.environ.get("HOME_ASSISTANT_URL", DEFAULT_URL)
        # No token -> stay in dry-run whatever the flag says.
        return cls(token=tok, url=url, dry_run=dry_run or not tok)

    def office_light_id(self) -> str:
        """The office light by name, not by allowlist position (the allowlist may hold more than one entity)."""
        if self.office_light not in self.allowlist:
            raise AllowlistError(f"entity {self.office_light!r} is not on the office allowlist")
        return self.office_light

    @property
    def has_token(self) -> bool:
        return bool(self.token)

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if not self.token:
            raise HaError("no Home Assistant token")
        req = urllib.request.Request(
            self.url.rstrip("/") + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            raise HaError(f"{method} {path}: {e}") from e

    def state(self, entity_id: str) -> dict[str, Any]:
        """Read-only GET of one entity's state."""
        return self._req("GET", f"/api/states/{entity_id}")

    def light(self, entity_id: str, on: bool) -> dict[str, Any]:
        service = "turn_on" if on else "turn_off"
        check_allowed(entity_id, service, self.allowlist)
        call = {"method": "POST", "path": f"/api/services/light/{service}", "body": {"entity_id": entity_id},
                "dry_run": self.dry_run}
        self.calls.append(call)
        if self.dry_run:
            log.warning("HA DRY-RUN would call: POST %s %s", call["path"], json.dumps(call["body"]))
            return call
        log.warning("HA REAL call: POST %s %s", call["path"], json.dumps(call["body"]))
        self._req("POST", call["path"], call["body"])
        return call
