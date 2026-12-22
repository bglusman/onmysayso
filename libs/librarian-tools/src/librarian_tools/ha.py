"""Home Assistant client for the PTT demo and the HA voice shim, locked to a hard allowlist of lights.

Only ``light.turn_on`` / ``light.turn_off`` on entity IDs in ``OFFICE_LIGHTS`` can ever be sent. Every
other entity, domain or service is refused in code (``AllowlistError``), whatever the router or LLM says.
Dry-run is the default: the exact service call is logged and nothing is sent. The shim narrows ``allowlist`` to the
lights of one named room per command (see ha_voice_shim.skills); ``area_lights`` is the one read-only template call.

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
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# An example: the one light this demo may switch. Put your own entity here.
OFFICE_LIGHTS: frozenset[str] = frozenset({"light.office_lamp"})
OFFICE_LIGHT = "light.office_lamp"  # the one light the office_light skill and tool switch
ALLOWED_SERVICES: frozenset[str] = frozenset({"turn_on", "turn_off"})
WEATHER_ENTITY = "weather.forecast_home"
READ_ALLOWLIST: frozenset[str] = frozenset({WEATHER_ENTITY}) | OFFICE_LIGHTS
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


def check_announce(path: str) -> None:
    """Raise AllowlistError unless ``path`` is one announcement service call: notify.<name>, tts.speak, or
    media_player.media_pause/media_play. The only non-light writes the client makes; the targets themselves come
    from the site's configuration."""
    if not re.fullmatch(r"/api/services/(?:notify/[a-z0-9_]{1,80}|tts/speak|media_player/media_(?:pause|play))",
                        path or ""):
        raise AllowlistError(f"{path!r} is not an announcement service call")


CONVERSATION_PATH = "/api/conversation/process"
CONVERSATION_AGENT = "conversation.home_assistant"


def check_conversation(path: str, agent_id: str) -> None:
    """Raise AllowlistError unless this is the one conversation call the client makes: Home Assistant's own built-in agent
    (never an agent that calls back into the shim) at the exact conversation path."""
    if path != CONVERSATION_PATH or agent_id != CONVERSATION_AGENT:
        raise AllowlistError(f"{path!r} with agent {agent_id!r} is not the Home Assistant conversation call")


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
    # macOS Local Network privacy blocks an unsigned launchd Python from reaching LAN hosts (EHOSTUNREACH) while
    # Apple's /usr/bin/curl is allowed: on the main model server the shim sets HOME_ASSISTANT_VIA_CURL=1 to send requests that way.
    via_curl: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)  # every service call attempted (dry or real)

    @classmethod
    def from_env(cls, dry_run: bool = True) -> HaClient:
        tok = os.environ.get("HOME_ASSISTANT_TOKEN") or os.environ.get("HASS_TOKEN") or None
        url = os.environ.get("HOME_ASSISTANT_URL", DEFAULT_URL)
        # No token -> stay in dry-run whatever the flag says.
        return cls(token=tok, url=url, dry_run=dry_run or not tok,
                   via_curl=os.environ.get("HOME_ASSISTANT_VIA_CURL") == "1")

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
        if self.via_curl:
            return self._curl(method, path, body)
        req = urllib.request.Request(
            self.url.rstrip("/") + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            raise HaError(f"{method} {path}: {e}") from e

    def _curl(self, method: str, path: str, body: dict[str, Any] | None) -> Any:
        """The same request through /usr/bin/curl. The URL, token and body go in a config on stdin, never in argv."""
        def q(v: str) -> str:
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
        cfg = [f"url = {q(self.url.rstrip('/') + path)}", f"request = {q(method)}",
               f"header = {q('Authorization: Bearer ' + (self.token or ''))}", 'header = "Content-Type: application/json"']
        if body is not None:
            cfg.append(f"data = {q(json.dumps(body))}")
        try:
            r = subprocess.run(["/usr/bin/curl", "-sS", "-K", "-", "-m", str(int(self.timeout)), "-w", "\n%{http_code}"],
                               input="\n".join(cfg), capture_output=True, text=True, timeout=self.timeout + 2)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise HaError(f"{method} {path}: curl {type(e).__name__}") from e
        out, _, code = r.stdout.rpartition("\n")
        if r.returncode != 0 or not code.isdigit() or int(code) >= 400:
            raise HaError(f"{method} {path}: curl exit {r.returncode} http {code or '-'}")
        return json.loads(out) if out.strip() else None

    def state(self, entity_id: str) -> dict[str, Any]:
        """Read-only GET of one entity's state."""
        return self._req("GET", f"/api/states/{entity_id}")

    def converse(self, text: str) -> dict[str, Any]:
        """Hand one request to Home Assistant's own built-in conversation agent (never an agent that calls back into the
        shim). Returns ``{"ok": bool, "speech": str, "code": Any, "targets": list[str]}``. Dry run sends nothing."""
        check_conversation("/api/conversation/process", "conversation.home_assistant")
        if self.dry_run:
            self.calls.append({"path": "/api/conversation/process", "dry_run": True})
            return {"ok": True, "speech": "(dry run: nothing was sent to Home Assistant)", "code": None, "targets": []}
        out = self._req("POST", "/api/conversation/process", {"text": text, "language": "en",
                                                                    "agent_id": "conversation.home_assistant"})
        resp = (out or {}).get("response") if isinstance(out, dict) else None
        if not isinstance(resp, dict):
            raise HaError("conversation reply had no response")
        speech = (((resp.get("speech") or {}).get("plain") or {}).get("speech")) or ""
        data = resp.get("data") if isinstance(resp.get("data"), dict) else {}
        code = data.get("code")
        success = data.get("success")
        targets = [
            item["id"]
            for item in (success if isinstance(success, list) else [])
            if isinstance(item, dict) and item.get("type") == "entity" and isinstance(item.get("id"), str)
        ]
        return {
            "ok": resp.get("response_type") in ("action_done", "query_answer"),
            "speech": str(speech),
            "code": code,
            "targets": targets,
        }

    EXPOSED_DOMAINS = ("climate", "light", "cover", "media_player", "switch", "scene", "fan", "sensor")  # locks, cameras, people: never

    def exposed_names(self, limit: int = 150) -> list[tuple[str, str]]:
        """(friendly name, domain) of the devices the voice agent may be told about, in a fixed order (domain priority, then
        name), at most ``limit``. A read-only GET of every state; names only, never states or attributes."""
        states = self._req("GET", "/api/states")
        if not isinstance(states, list):
            raise HaError("states did not return a list")
        found = []
        for st in states:
            eid = st.get("entity_id", "") if isinstance(st, dict) else ""
            domain = eid.split(".", 1)[0]
            name = ((st.get("attributes") or {}).get("friendly_name") or "").strip() if isinstance(st, dict) else ""
            if domain in self.EXPOSED_DOMAINS and name:
                found.append((self.EXPOSED_DOMAINS.index(domain), name, domain))
        return [(n, d) for _, n, d in sorted(found)[:limit]]

    def restricted_names(self) -> list[tuple[str, str]]:
        """(friendly name, domain) of locks, covers, the alarm, cameras and people. For screening requests only: these
        names are never offered to a model."""
        states = self._req("GET", "/api/states")
        if not isinstance(states, list):
            raise HaError("states did not return a list")
        found = []
        for st in states:
            eid = st.get("entity_id", "") if isinstance(st, dict) else ""
            domain = eid.split(".", 1)[0]
            name = ((st.get("attributes") or {}).get("friendly_name") or "").strip() if isinstance(st, dict) else ""
            if domain in RESTRICTED_READ_DOMAINS | {"cover"} and name:
                found.append((name, domain))
        return found

    def area_lights(self, area: str) -> list[str]:
        """Light entity IDs in the HA area named ``area`` (case-insensitive). Read-only: it renders a template,
        which changes nothing. The name is a plain lowercase room word, never free text."""
        if not re.fullmatch(r"[a-z0-9 ]{1,40}", area or ""):
            raise HaError(f"not a room name: {area!r}")
        tpl = ("{% set ns = namespace(ids=[]) %}{% for a in areas() %}{% if area_name(a) | lower == '" + area + "' %}"
               "{% set ns.ids = ns.ids + (area_entities(a) | select('match', 'light[.]') | list) %}{% endif %}"
               "{% endfor %}{{ ns.ids | tojson }}")
        ids = self._req("POST", "/api/template", {"template": tpl})
        if not isinstance(ids, list):
            raise HaError("template did not return a list")
        return sorted({i for i in ids if isinstance(i, str) and re.fullmatch(r"light\.[a-z0-9_]+", i)})

    def notify(self, service: str, message: str) -> dict[str, Any]:
        """Send ``message`` through one configured ``notify.<name>`` service (a phone push, say). The caller supplies
        the service from configuration; it must look like ``notify.<name>``, so this can never reach another domain."""
        if not re.fullmatch(r"notify\.[a-z0-9_]{1,80}", service or ""):
            raise AllowlistError(f"{service!r} is not a notify service")
        return self._announce(f"/api/services/notify/{service.split('.', 1)[1]}", {"message": message})

    def tts_speak(self, tts_entity: str, media_player: str, message: str) -> dict[str, Any]:
        """Speak ``message`` with ``tts.speak`` through the TTS engine entity on the one configured media player."""
        if not re.fullmatch(r"tts\.[a-z0-9_]{1,80}", tts_entity or "") or not re.fullmatch(
                r"media_player\.[a-z0-9_]{1,80}", media_player or ""):
            raise AllowlistError("tts.speak needs a tts.<engine> entity and a media_player.<name> entity")
        return self._announce("/api/services/tts/speak", {"entity_id": tts_entity, "media_player_entity_id": media_player,
                                                          "message": message})

    def media_pause(self, media_player: str) -> dict[str, Any]:
        """Pause ``media_player`` (``media_player.<name>``) before a spoken announcement."""
        if not re.fullmatch(r"media_player\.[a-z0-9_]{1,80}", media_player or ""):
            raise AllowlistError(f"{media_player!r} is not a media_player entity")
        return self._announce("/api/services/media_player/media_pause", {"entity_id": media_player})

    def media_play(self, media_player: str) -> dict[str, Any]:
        """Resume ``media_player`` (``media_player.<name>``) after a spoken announcement."""
        if not re.fullmatch(r"media_player\.[a-z0-9_]{1,80}", media_player or ""):
            raise AllowlistError(f"{media_player!r} is not a media_player entity")
        return self._announce("/api/services/media_player/media_play", {"entity_id": media_player})

    def _announce(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        check_announce(path)
        call = {"method": "POST", "path": path, "body": body, "dry_run": self.dry_run}
        self.calls.append(call)
        if self.dry_run:
            log.warning("HA DRY-RUN would call: POST %s", path)  # the message text is household content: not logged
            return call
        log.warning("HA REAL call: POST %s", path)  # the message text is household content: not logged
        self._req("POST", path, body)
        return call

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
