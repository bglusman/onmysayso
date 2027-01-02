"""Home Assistant client for the PTT demo and the HA voice shim, locked to a hard allowlist of lights.

Only ``light.turn_on`` / ``light.turn_off`` on entity IDs in ``OFFICE_LIGHTS`` can ever be sent. Every
other entity, domain or service is refused in code (``AllowlistError``), whatever the router or LLM says.
Dry-run is the default: the exact service call is logged and nothing is sent. The shim narrows ``allowlist`` to the
lights of one named room per command (see ha_voice_shim.skills); ``area_lights`` is the one read-only template call.

Reads (``state``) have their own allowlist, separate from the write allowlist: the weather entity,
office sensors (``sensor.office_*``), the office light itself, and anything added to ``read_allowlist``. A hard
domain denylist (locks, alarms, cameras, people, device trackers) applies to guests and children even if such an
entity is listed. Dry-run governs service calls only: a read on the allowlist is a GET with no side effect, and
the weather skill needs the real value. A forecast is read the same way, with the one service call that answers with
it (``weather_forecast``).

Credentials come from the environment (``HOME_ASSISTANT_TOKEN``, set by the launcher) and are
never printed. The URL defaults to http://homeassistant.local:8123 (``HOME_ASSISTANT_URL`` overrides).
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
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
FORECAST_KINDS: frozenset[str] = frozenset({"daily", "hourly"})
PLAYER_FREE: frozenset[str] = frozenset({"paused", "idle", "standby", "off"})
DEFAULT_URL = "http://homeassistant.local:8123"


class AllowlistError(PermissionError):
    pass


class HaError(RuntimeError):
    """``reason`` is one short plain phrase that may be spoken and logged: never a URL, a token or an entity id.
    ``unsure``: a change was sent and no answer came, so it may have happened. ``status``: the HTTP status, when it answered."""

    def __init__(self, message: str, reason: str = "", *, unsure: bool = False, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.unsure = unsure
        self.reason = reason or "Home Assistant could not do it"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A credential goes to the configured server only: a redirect (an SSO proxy, a moved server) is an error, never
    followed to another host."""

    def redirect_request(self, *a: Any, **k: Any) -> None:
        return None


no_redirect_open = urllib.request.build_opener(_NoRedirect).open  # for every client here that sends a secret


_UNSAFE = re.compile(r"\b\w+://\S+|\b[A-Za-z0-9_\-.+/=]{24,}|\b[a-z_]+\.[a-z0-9_]+\b|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|\b(?:sk|key|token)[-_=]\S+|[{}\[\]<>\"]")


def safe_reason(text: str, limit: int = 140) -> str:
    """Somebody else's error text, fit to say: links, long tokens, entity ids and markup removed, one line, short."""
    return " ".join(_UNSAFE.sub(" ", text).split())[:limit].strip(" .:;,-")


def http_reason(service: str, code: int, body: str) -> str:
    """Why ``service`` answered ``code``, in plain words. Its own message is used only from a JSON ``message``/``error``."""
    if code in (401, 403):
        return f"{service} refused the access token"
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    said = data.get("message") or data.get("error") if isinstance(data, dict) else None
    if isinstance(said, str) and (said := safe_reason(said)):
        return f"{service} said: {said}"
    if code == 404:
        return f"{service} does not know that request"
    return f"{service} hit an internal error" if code >= 500 else f"{service} rejected the request"


def curl(method: str, url: str, headers: dict[str, str], body: str | None, timeout: float) -> tuple[int, str]:
    """One request through /usr/bin/curl: (HTTP status, body). The URL, headers and body go in a config on stdin, never in
    argv. Redirects are not followed. Raises OSError or subprocess.TimeoutExpired; curl's own failures are an OSError."""
    def q(v: str) -> str:
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    cfg = [f"url = {q(url)}", f"request = {q(method)}", *(f"header = {q(f'{k}: {v}')}" for k, v in headers.items())]
    if body is not None:
        cfg.append(f"data = {q(body)}")
    r = subprocess.run(["/usr/bin/curl", "-sS", "-K", "-", "-m", str(int(timeout)), "-w", "\n%{http_code}"],
                       input="\n".join(cfg), capture_output=True, text=True, timeout=timeout + 2)
    out, _, code = r.stdout.rpartition("\n")
    if r.returncode == 28:
        raise TimeoutError("curl timed out")
    if r.returncode != 0 or not code.isdigit():
        raise OSError(f"curl exit {r.returncode}")
    return int(code), out


def curl_bytes(url: str, headers: dict[str, str], timeout: float, most: int) -> tuple[int, str, bytes]:
    """A part of a file through /usr/bin/curl, as ``curl``: (HTTP status, Content-Range, the bytes). No more than ``most`` are taken."""
    def q(v: str) -> str:
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    cfg = [f"url = {q(url)}", f"max-filesize = {most}", *(f"header = {q(f'{k}: {v}')}" for k, v in headers.items())]
    r = subprocess.run(["/usr/bin/curl", "-sS", "-i", "-K", "-", "-m", str(int(timeout))],
                       input="\n".join(cfg).encode(), capture_output=True, timeout=timeout + 2)
    if r.returncode == 28:
        raise TimeoutError("curl timed out")
    head, blank, data = r.stdout.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    code = lines[0].split(" ")[1] if " " in lines[0] else ""
    if r.returncode != 0 or not blank or not code.isdigit():
        raise OSError(f"curl exit {r.returncode}")
    part = next((v.strip() for n, _, v in (x.partition(":") for x in lines[1:]) if n.lower() == "content-range"), "")
    return int(code), part, data[:most]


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


# Media control services (the speaker tool): the only other writes. The targets come from the site's configuration.
MEDIA_SERVICES: frozenset[str] = frozenset({
    "media_player/media_pause", "media_player/media_play", "media_player/media_stop",
    "media_player/media_next_track", "media_player/media_previous_track", "media_player/volume_set",
    "media_player/media_seek", "media_player/play_media", "media_player/repeat_set",
    "media_player/shuffle_set", "music_assistant/play_media"})
_MEDIA_ENTITY = re.compile(r"media_player\.[a-z0-9_]{1,80}")


def check_media(path: str) -> None:
    """Raise AllowlistError unless ``path`` is one of the ``MEDIA_SERVICES`` calls. Nothing else is reachable through
    ``media_call``: no light, lock, cover or script services."""
    m = re.fullmatch(r"/api/services/([a-z_]+/[a-z_]+)", path or "")
    if m is None or m.group(1) not in MEDIA_SERVICES:
        raise AllowlistError(f"{path!r} is not a media service call")


# To-do list write services (the lists skill). Targets must be ``todo.<name>`` entities.
TODO_SERVICES: frozenset[str] = frozenset({"todo/add_item", "todo/update_item", "todo/remove_item"})
_TODO_ENTITY = re.compile(r"todo\.[a-z0-9_]{1,80}")


def check_todo(path: str) -> None:
    """Raise AllowlistError unless ``path`` is one of the ``TODO_SERVICES`` calls. Nothing else is reachable through
    ``todo_call``: no light, lock, cover, media, or script services."""
    m = re.fullmatch(r"/api/services/(todo/[a-z_]+)", path or "")
    if m is None or m.group(1) not in TODO_SERVICES:
        raise AllowlistError(f"{path!r} is not a to-do service call")


_CALENDAR_ENTITY = re.compile(r"calendar\.[a-z0-9_]{1,80}")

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


def check_forecast(entity_id: str, kind: str, read_allowlist: frozenset[str] = READ_ALLOWLIST) -> None:
    """Raise AllowlistError unless this asks for the forecast of one readable weather entity. Home Assistant offers a forecast only as the
    answer of a service call, which changes nothing."""
    if not re.fullmatch(r"weather\.[a-z0-9_]{1,80}", entity_id or "") or kind not in FORECAST_KINDS:
        raise AllowlistError(f"{entity_id!r} ({kind!r}) is not a weather forecast")
    check_readable(entity_id, read_allowlist)


def _body(e: urllib.error.HTTPError) -> str:
    try:
        return e.read(4000).decode("utf-8", "replace")
    except (OSError, ValueError, AttributeError):
        return ""


def _slow(e: BaseException) -> bool:
    return isinstance(e, (TimeoutError, subprocess.TimeoutExpired)) or isinstance(getattr(e, "reason", None), TimeoutError)


def _unreachable(e: BaseException) -> str:
    return "Home Assistant took too long to answer" if _slow(e) else "Home Assistant could not be reached"


@dataclass(frozen=True)
class Device:
    name: str
    domain: str
    entity_id: str
    can: tuple[str, ...] = ()  # beyond being on or off, as Home Assistant reports it


def abilities(domain: str, attributes: dict[str, Any]) -> tuple[str, ...]:
    """What a device can do beyond on and off, from the attributes Home Assistant gives it."""
    raw = attributes.get("supported_color_modes")
    modes = {str(m) for m in raw} if isinstance(raw, list) else set[str]()
    features = attributes.get("supported_features")
    bits = features if isinstance(features, int) else 0
    has = {"light": [("brightness", bool(modes - {"onoff", "unknown"})), ("colour", bool(modes & {"hs", "xy", "rgb", "rgbw", "rgbww"})),
                     ("warm or cool white", "color_temp" in modes)],
           "fan": [("speed", bool(bits & 1))], "cover": [("position", bool(bits & 4))], "media_player": [("volume", bool(bits & 4))],
           "climate": [("temperature", bool(bits & 3))]}
    return tuple(name for name, yes in has.get(domain, ()) if yes)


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
            with no_redirect_open(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise HaError(f"{method} {path}: {e}", http_reason("Home Assistant", e.code, _body(e)),
                          unsure=method == "POST" and e.code == 504, status=e.code) from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise HaError(f"{method} {path}: {e}", _unreachable(e), unsure=method == "POST" and _slow(e)) from e
        except (OSError, http.client.HTTPException, ValueError) as e:  # sent, and the answer was cut off or made no sense
            raise HaError(f"{method} {path}: {type(e).__name__}", "Home Assistant's answer was cut off", unsure=method == "POST") from e

    def _curl(self, method: str, path: str, body: dict[str, Any] | None) -> Any:
        """The same request through /usr/bin/curl. The URL, token and body go in a config on stdin, never in argv."""
        try:
            code, out = curl(method, self.url.rstrip("/") + path,
                             {"Authorization": f"Bearer {self.token or ''}", "Content-Type": "application/json"},
                             json.dumps(body) if body is not None else None, self.timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise HaError(f"{method} {path}: curl {type(e).__name__}", _unreachable(e), unsure=method == "POST" and _slow(e)) from e
        if not 200 <= code < 300:
            raise HaError(f"{method} {path}: http {code}", http_reason("Home Assistant", code, out), unsure=method == "POST" and code == 504,
                          status=code)
        try:
            return json.loads(out) if out.strip() else None
        except ValueError as e:
            raise HaError(f"{method} {path}: not JSON", "Home Assistant's answer was cut off", unsure=method == "POST") from e

    def state(self, entity_id: str) -> dict[str, Any]:
        """Read-only GET of one entity's state."""
        return self._req("GET", f"/api/states/{entity_id}")

    def weather_forecast(self, entity_id: str, kind: str) -> list[dict[str, Any]]:
        """The ``daily`` or ``hourly`` forecast of a weather entity: a forecast is no part of its state. Read only."""
        check_forecast(entity_id, kind, self.read_allowlist)
        out = self._req("POST", "/api/services/weather/get_forecasts?return_response", {"entity_id": entity_id, "type": kind})
        resp = out.get("service_response") if isinstance(out, dict) else None
        mine = resp.get(entity_id) if isinstance(resp, dict) else None
        entries = mine.get("forecast") if isinstance(mine, dict) else None
        if not isinstance(entries, list):
            raise HaError("weather.get_forecasts did not return a forecast", "Home Assistant has no such forecast")
        return [e for e in entries if isinstance(e, dict)]

    def any_playing(self, players: list[str]) -> bool | None:
        """Is any of these playing: a media player, a soundbar input carrying sound, a ``..._playing`` binary sensor? None: none of them could be read. Read only, and nothing but the answer."""
        seen = False
        player_seen = False
        players_free = True
        format_pcm = False
        for entity in players:
            player = entity.startswith("media_player.")
            sound = entity.startswith("sensor.") and entity.endswith("_audio_input_format")
            flag = entity.startswith("binary_sensor.") and entity.endswith("_playing")
            if not (player or sound or flag):
                continue
            try:
                cur = str(self.state(entity).get("state")).strip().lower()
            except HaError:
                continue
            if cur in ("unavailable", "unknown"):
                continue
            seen = True
            if player:
                player_seen = True
                if cur in ("playing", "buffering"):
                    return True
                if cur not in PLAYER_FREE:
                    players_free = False
            elif flag:
                if cur == "on":
                    return True
            elif not cur.startswith("no "):
                # PCM alone is left out only when every readable media_player is in PLAYER_FREE; other formats always count.
                if "pcm" in cur:
                    format_pcm = True
                else:
                    return True
        if format_pcm and not (player_seen and players_free):
            return True
        return False if seen else None

    def converse(self, text: str) -> dict[str, Any]:
        """Hand one request to Home Assistant's own built-in conversation agent (never an agent that calls back into the
        shim). Returns ``{"ok": bool, "speech": str, "code": Any, "targets": list[str]}``, and in
        ``failed`` the names of what it could not change. Dry run sends nothing."""
        check_conversation("/api/conversation/process", "conversation.home_assistant")
        if self.dry_run:
            self.calls.append({"path": "/api/conversation/process", "dry_run": True})
            return {"ok": True, "speech": "(dry run: nothing was sent to Home Assistant)", "code": None, "targets": [],
                    "changed": True}
        out = self._req("POST", "/api/conversation/process", {"text": text, "language": "en",
                                                                    "agent_id": "conversation.home_assistant"})
        resp = (out or {}).get("response") if isinstance(out, dict) else None
        if not isinstance(resp, dict):
            raise HaError("conversation reply had no response")
        speech = (((resp.get("speech") or {}).get("plain") or {}).get("speech")) or ""
        raw_data = resp.get("data")
        data = raw_data if isinstance(raw_data, dict) else {}
        code = data.get("code")
        success = data.get("success")
        targets = [
            item["id"]
            for item in (success if isinstance(success, list) else [])
            if isinstance(item, dict) and item.get("type") == "entity" and isinstance(item.get("id"), str)
        ]
        return {
            "ok": resp.get("response_type") in ("action_done", "query_answer"),
            "changed": resp.get("response_type") == "action_done",  # a query_answer only read something
            "speech": str(speech),
            "code": code,
            "targets": targets,
            "failed": [str(item.get("name") or "") for item in data.get("failed") or [] if isinstance(item, dict)],
        }

    EXPOSED_DOMAINS = ("climate", "light", "cover", "media_player", "switch", "scene", "fan", "sensor")  # locks, cameras, people: never

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        """The devices the voice agent may be told about, in a fixed order (domain priority, then name), at most ``limit``.
        A read-only GET of every state; what each is and can do, never its state."""
        states = self._req("GET", "/api/states")
        if not isinstance(states, list):
            raise HaError("states did not return a list")
        found = []
        for st in states:
            eid = st.get("entity_id", "") if isinstance(st, dict) else ""
            domain = eid.split(".", 1)[0]
            name = ((st.get("attributes") or {}).get("friendly_name") or "").strip() if isinstance(st, dict) else ""
            if domain in self.EXPOSED_DOMAINS and name:
                found.append((self.EXPOSED_DOMAINS.index(domain), name, domain, eid, abilities(domain, st["attributes"])))
        return [Device(*d) for _, *d in sorted(found)[:limit]]

    def restricted_names(self) -> list[tuple[str, str]]:
        """(friendly name, domain) of locks, covers, valves, the alarm, cameras and people. For screening requests only: these
        names are never offered to a model."""
        states = self._req("GET", "/api/states")
        if not isinstance(states, list):
            raise HaError("states did not return a list")
        found = []
        for st in states:
            eid = st.get("entity_id", "") if isinstance(st, dict) else ""
            domain = eid.split(".", 1)[0]
            name = ((st.get("attributes") or {}).get("friendly_name") or "").strip() if isinstance(st, dict) else ""
            if domain in RESTRICTED_READ_DOMAINS | {"cover", "valve"} and name:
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

    def light_areas(self) -> dict[str, str]:
        """Map light entity IDs to lowercase HA area names via one read-only template render."""
        tpl = (
            "{% set ns = namespace(m={}) %}"
            "{% for a in areas() %}"
            "{% set name = area_name(a) %}"
            "{% if name %}"
            "{% for e in area_entities(a) | select('match', 'light[.]') %}"
            "{% set ns.m = dict(ns.m, **{e: name}) %}"
            "{% endfor %}"
            "{% endif %}"
            "{% endfor %}"
            "{{ ns.m | tojson }}"
        )
        raw = self._req("POST", "/api/template", {"template": tpl})
        if not isinstance(raw, dict):
            raise HaError("template did not return a dict")
        return {
            k: " ".join(v.strip().lower().split())
            for k, v in raw.items()
            if isinstance(k, str)
            and re.fullmatch(r"light\.[a-z0-9_]+", k)
            and isinstance(v, str)
            and v.strip()
        }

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

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """One ``MEDIA_SERVICES`` call on one ``media_player.<name>`` entity (``service`` looks like
        ``media_player/play_media``). The caller supplies the entity from configuration; dry-run sends nothing."""
        if not _MEDIA_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a media_player entity")
        path = f"/api/services/{service}"
        check_media(path)
        body = {**(data or {}), "entity_id": entity_id}
        call = {"method": "POST", "path": path, "body": body, "dry_run": self.dry_run}
        self.calls.append(call)
        if self.dry_run:
            log.warning("HA DRY-RUN would call: POST %s", path)  # the body holds what the household asked to play
            return call
        log.warning("HA REAL call: POST %s", path)
        self._req("POST", path, body)
        return call

    def service_domains(self) -> set[str]:
        """The integrations that offer services (read-only GET), to check that a configured backend exists."""
        out = self._req("GET", "/api/services")
        if not isinstance(out, list):
            raise HaError("services did not return a list")
        return {d["domain"] for d in out if isinstance(d, dict) and isinstance(d.get("domain"), str)}

    def music_assistant_entry(self, entity_id: str) -> str | None:
        """The Music Assistant ``config_entry_id`` owning ``entity_id``, or None if it is not a Music Assistant player.
        Read-only template render."""
        if not _MEDIA_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a media_player entity")
        tpl = (f"{{% set e = '{entity_id}' %}}{{% if e in integration_entities('music_assistant') %}}"
               "{{ config_entry_id(e) | tojson }}{% else %}null{% endif %}")
        out = self._req("POST", "/api/template", {"template": tpl})
        return out if isinstance(out, str) and out else None

    def music_assistant_search(self, config_entry_id: str, name: str, *, media_type: str | None = None,
                               artist: str | None = None, limit: int = 5) -> dict[str, list[dict[str, Any]]]:
        """Search Music Assistant (read-only service call with ``?return_response``). Never logs what was searched."""
        if not isinstance(config_entry_id, str) or not config_entry_id.strip():
            raise HaError("missing Music Assistant config_entry_id", "Music Assistant is not set up")
        data: dict[str, Any] = {"config_entry_id": config_entry_id, "name": name, "limit": limit}
        if media_type:
            data["media_type"] = [media_type]
        if artist:
            data["artist"] = artist
        out = self._req("POST", "/api/services/music_assistant/search?return_response", data)
        resp = out.get("service_response") if isinstance(out, dict) else None
        if not isinstance(resp, dict):
            raise HaError("music_assistant.search did not return results", "Music Assistant gave an answer I couldn't use")
        return {k: [i for i in v if isinstance(i, dict)] for k, v in resp.items() if isinstance(v, list)}

    def browse_media(self, entity_id: str, content_type: str, content_id: str) -> list[dict[str, Any]]:
        """The children of one node of a speaker's media browser. It only lists: nothing is played or changed."""
        if not _MEDIA_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a media_player entity")
        out = self._req("POST", "/api/services/media_player/browse_media?return_response", {
            "entity_id": entity_id,
            # The top level is asked for with neither field: sent empty, Home Assistant answers "Media not found: /".
            **({"media_content_type": content_type, "media_content_id": content_id} if content_type else {})})
        node = ((out or {}).get("service_response") or {}).get(entity_id) if isinstance(out, dict) else None
        if not isinstance(node, dict):
            raise HaError("browse_media did not return a listing")
        return [c for c in node.get("children") or [] if isinstance(c, dict)]

    def todo_lists(self) -> list[Device]:
        """All Home Assistant ``todo.*`` list entities (read-only GET of ``/api/states``), sorted by friendly name."""
        states = self._req("GET", "/api/states")
        if not isinstance(states, list):
            raise HaError("states did not return a list")
        found: list[Device] = []
        for st in states:
            eid = st.get("entity_id", "") if isinstance(st, dict) else ""
            if not _TODO_ENTITY.fullmatch(eid):
                continue
            attrs = st.get("attributes") if isinstance(st, dict) else None
            raw_name = (attrs.get("friendly_name") or "").strip() if isinstance(attrs, dict) else ""
            name = raw_name or eid.split(".", 1)[1].replace("_", " ").title()
            found.append(Device(name=name, domain="todo", entity_id=eid))
        return sorted(found, key=lambda d: (d.name.lower(), d.entity_id))

    def todo_get_items(self, entity_id: str, *, status: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Read items on one ``todo.<name>`` list (read-only service call with ``?return_response``)."""
        if not _TODO_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a todo entity")
        body: dict[str, Any] = {"entity_id": entity_id}
        if status:
            body["status"] = list(status)
        out = self._req("POST", "/api/services/todo/get_items?return_response", body)
        node = ((out or {}).get("service_response") or {}).get(entity_id) if isinstance(out, dict) else None
        if not isinstance(node, dict) or not isinstance(node.get("items"), list):
            raise HaError("todo.get_items did not return items", "Home Assistant gave an answer I couldn't use")
        return [item for item in node["items"] if isinstance(item, dict)]

    def todo_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        """One ``TODO_SERVICES`` call on one ``todo.<name>`` entity. Never logs item text; dry-run sends nothing."""
        if not _TODO_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a todo entity")
        path = f"/api/services/{service}"
        check_todo(path)
        body = {**(data or {}), "entity_id": entity_id}
        call = {"method": "POST", "path": path, "body": body, "dry_run": self.dry_run}
        self.calls.append(call)
        if self.dry_run:
            log.warning("HA DRY-RUN would call: POST %s", path)  # item text is household content: not logged
            return call
        log.warning("HA REAL call: POST %s", path)  # item text is household content: not logged
        self._req("POST", path, body)
        return call

    def todo_add_item(self, entity_id: str, item: str) -> dict[str, Any]:
        """Add ``item`` to ``todo.<name>`` via ``todo.add_item``."""
        return self.todo_call("todo/add_item", entity_id, {"item": item})

    def todo_update_item(
        self, entity_id: str, item: str, *, status: str | None = None, rename: str | None = None
    ) -> dict[str, Any]:
        """Update ``item`` on ``todo.<name>`` via ``todo.update_item`` (e.g. ``status='completed'``)."""
        data: dict[str, Any] = {"item": item}
        if status is not None:
            data["status"] = status
        if rename is not None:
            data["rename"] = rename
        return self.todo_call("todo/update_item", entity_id, data)

    def todo_remove_item(self, entity_id: str, item: str) -> dict[str, Any]:
        """Remove ``item`` from ``todo.<name>`` via ``todo.remove_item``."""
        return self.todo_call("todo/remove_item", entity_id, {"item": item})

    def calendar_events(self, entity_id: str, start: str, end: str) -> list[dict[str, Any]]:
        """The events of one ``calendar.<name>`` that overlap ``start`` to ``end`` (ISO times with offset). A GET: read only."""
        if not _CALENDAR_ENTITY.fullmatch(entity_id or ""):
            raise AllowlistError(f"{entity_id!r} is not a calendar entity")
        query = urllib.parse.urlencode({"start": start, "end": end})
        out = self._req("GET", f"/api/calendars/{entity_id}?{query}")
        if not isinstance(out, list):
            raise HaError("calendar did not return a list", "Home Assistant gave an answer I couldn't use")
        return [event for event in out if isinstance(event, dict)]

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
