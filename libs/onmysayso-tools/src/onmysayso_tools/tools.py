"""Tools for the PTT agent: the demo skills, read-only HA state, web search, URL fetch, memory and the clock.

Hard limits live here, in code, whatever the model asks:

* ``office_light`` goes through ``HaClient.light``, so only ``light.office_lamp`` can be switched (and only
  for real with ``--ha-real``). ``ha_state`` is GET-only and limited to the HA READ allowlist
  (``onmysayso_tools.ha.check_readable``), with a hard domain denylist for guests and children.
* ``web_search`` and ``fetch_url`` are ``network`` tools: on a private turn they are not offered and ``dispatch``
  refuses them if called anyway. Guests may use them (only the query leaves).
  Children (``child = true`` profile) get neither, by default (issue #2: a moderated search may come later).
* ``fetch_url`` only reaches public addresses: every hop (redirects are followed by hand, at most
  ``FETCH_MAX_REDIRECTS``) is resolved and refused unless every address is ``ip.is_global`` (no loopback, RFC1918,
  link-local, CGNAT/Tailscale 100.64/10, IPv6 ULA or loopback, IPv4-mapped private) and the name is not
  ``localhost``/``.local``/``.internal``. The connection then goes to the validated IP (pinned; no second DNS
  lookup), with the original name for Host and TLS SNI/certificate checks, so DNS rebinding cannot swap it.
* Web search uses Brave Search (``BRAVE_API_KEY`` from the launch environment; never printed) or, without a key,
  the keyless DuckDuckGo HTML page.
"""

from __future__ import annotations

import html
import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from onmysayso_tools.alarm_time import now_in_zone
from onmysayso_tools.ha import AllowlistError, check_readable, safe_reason
from onmysayso_tools.logic import MAX_TIMER_S, describe_duration, describe_timers
from onmysayso_tools.outcome import Changed, Failed, Malformed, Unsure, Untried
from onmysayso_tools.outside import NOTHING_REMEMBERED, TurnOutside
from onmysayso_memory.memory import Event, MemoryPolicy, Viewer

log = logging.getLogger(__name__)
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
FETCH_MAX_BYTES = 1_500_000  # download cap
FETCH_MAX_CHARS = 4000  # text handed to the model
RESULT_MAX_CHARS = 4500  # any tool result
FETCH_MAX_REDIRECTS = 5
BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".lan", ".home.arpa")


def _resolve(host: str, port: int) -> list[str]:
    return [str(i[4][0]) for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def _dial(ip: str, port: int, timeout: float) -> socket.socket:
    return socket.create_connection((ip, port), timeout=timeout)


@dataclass
class ToolContext:
    assistant: Any  # ptt_demo.pipeline.Assistant: .timers, .c.ha, ._weather()
    memory: MemoryPolicy
    user: str
    session: str
    private: bool = False  # private turn: local LLM, no network tools, person visibility
    no_store: bool = False  # "off the record"
    guest: bool = False  # guest mode: nothing persisted, own session window only
    person_visibility: bool = False
    child: bool = False  # child profile: guest HA read denylist, and no network tools (issue #2)
    turn_id: str = ""
    opener: Callable[..., Any] = urllib.request.urlopen  # web_search and the recipe tool (one fixed host each); injectable for tests
    resolve: Callable[[str, int], list[str]] = _resolve  # fetch_url: name -> addresses (injectable for tests)
    dial: Callable[[str, int, float], socket.socket] = _dial  # fetch_url: connect to a VALIDATED ip
    outside: TurnOutside = field(default_factory=TurnOutside)  # what this turn has read from the web or from memory


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, Any]  # JSON schema "properties"
    fn: Callable[[ToolContext, dict[str, Any]], str]
    required: tuple[str, ...] = ()
    network: bool = False  # sends data out of the house: never on a private turn
    changes: bool = False  # it is there to change something, so a refusal or an error means that did not happen

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.params, "required": list(self.required)}}}


class PrivacyRefused(PermissionError):
    pass


# ------------------------------------------------------------------------------------------- timers

# Words that make a turn one about timers: a reply to it that rests on no tool is not believed (``household.action_facts``).
TIMER_WORDS: tuple[str, ...] = ("timer", "alarm", "countdown", "remind", "reminder")

def _set_timer(c: ToolContext, a: dict[str, Any]) -> str:
    try:
        s = int(a["seconds"])
    except (TypeError, ValueError, OverflowError):
        return Malformed("error: seconds must be a whole number", "the timer isn't set")
    if s <= 0 or s > MAX_TIMER_S:
        return Untried(f"error: seconds must be between 1 and {MAX_TIMER_S}", "I can't set a timer of that length",
                       among="I can't set {n} of those timers")
    c.assistant.timers.set(s, a.get("label") or "")
    return Changed(f"Timer set for {describe_duration(s)}.", "the timer is set")


def _list_timers(c: ToolContext, a: dict[str, Any]) -> str:
    return describe_timers(c.assistant.timers.remaining())


def _cancel_timer(c: ToolContext, a: dict[str, Any]) -> str:
    label = str(a.get("label") or "")
    if not label and getattr(c.memory, "session_unsure", False):  # all of them: session turn without alike
        return Failed("It is not certain enough whose voice this is, so no timer was cancelled. Ask them to say it again in a full sentence.",
                      "I need to hear a little more to be sure it's you, so no timer was cancelled. Please say it again in a full sentence")
    n = c.assistant.timers.cancel_label(label) if label else c.assistant.timers.cancel_all()
    if n:
        return Changed(f"Cancelled {n} timer{'s' if n != 1 else ''}.", "the timer is cancelled")
    return Untried("No matching timers were running.", "no such timer was running", among="I found no timer for {n} of those",
                   name=label, named=label and f"no timer called {label} was running")


# ------------------------------------------------------------------------------------------- home

def _office_light(c: ToolContext, a: dict[str, Any]) -> str:
    on = bool(a["on"])
    ha = c.assistant.c.ha
    try:
        call = ha.light(ha.office_light_id(), on)
    except AllowlistError as e:
        return f"refused: {e}"
    return Changed(f"Office light turned {'on' if on else 'off'}" + (" (dry run, nothing sent)." if call["dry_run"] else "."),
                   "the office light did change")


def _ha_state(c: ToolContext, a: dict[str, Any]) -> str:
    eid = str(a["entity_id"]).strip()
    if not re.fullmatch(r"[a-z_]+\.[a-z0-9_]+", eid):
        return "error: entity_id must look like domain.object_id"
    ha = c.assistant.c.ha
    try:
        check_readable(eid, ha.read_allowlist, restricted=c.guest or c.child)
    except AllowlistError as e:
        return f"refused: {e}"
    try:
        s = ha.state(eid)
    except Exception as e:  # noqa: BLE001 - reported to the model
        return f"error: could not read {eid}: {type(e).__name__}: {str(e)[:120]}"
    attrs = {k: v for k, v in (s.get("attributes") or {}).items() if k in (
        "friendly_name", "unit_of_measurement", "temperature", "temperature_unit", "humidity", "brightness",
        "current_temperature", "device_class")}
    return json.dumps({"entity_id": eid, "state": s.get("state"), "attributes": attrs})


WEATHER_WAIT_S = 2.5  # for all that Home Assistant is asked about the weather, when the turn does not say how long it has


def _open_meteo_fetch(
    url: str,
    timeout: float,
    opener: Callable[..., Any] | None = None,
    *,
    deadline: float | None = None,
) -> bytes:
    """GET the fixed Open-Meteo URL with no redirects, a byte cap and one overall deadline."""
    from onmysayso_tools.ha import no_redirect_open
    from onmysayso_tools.weather_skill import OPEN_METEO_MAX_BYTES, WeatherProviderError, check_open_meteo_url

    check_open_meteo_url(url)
    end = time.monotonic() + timeout if deadline is None else deadline
    left = end - time.monotonic()
    if left <= 0:
        raise WeatherProviderError("Open-Meteo took too long to answer", timed_out=True)
    call = no_redirect_open if opener is None or opener is urllib.request.urlopen else opener
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "onmysayso-weather/1"})
    chunks: list[bytes] = []
    total = 0
    try:
        with call(req, timeout=left) as r:
            status = getattr(r, "status", 200)
            if isinstance(status, int) and status in (301, 302, 303, 307, 308):
                raise WeatherProviderError("Open-Meteo tried to redirect the request")
            fp = getattr(r, "fp", None)
            raw_sock = getattr(getattr(fp, "raw", None), "_sock", None)
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    raise WeatherProviderError("Open-Meteo took too long to answer", timed_out=True)
                if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                    raw_sock.settimeout(max(0.05, left))
                want = min(16_384, OPEN_METEO_MAX_BYTES + 1 - total)
                if want <= 0:
                    break
                part = r.read(want)
                if not part:
                    break
                chunks.append(part)
                total += len(part)
                if total > OPEN_METEO_MAX_BYTES:
                    raise WeatherProviderError("Open-Meteo returned a response that was too large")
    except WeatherProviderError:
        raise
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            raise WeatherProviderError("Open-Meteo tried to redirect the request") from e
        raise WeatherProviderError("Open-Meteo refused the forecast request") from e
    except TimeoutError as e:
        raise WeatherProviderError("Open-Meteo took too long to answer", timed_out=True) from e
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            raise WeatherProviderError("Open-Meteo took too long to answer", timed_out=True) from e
        raise WeatherProviderError("Open-Meteo could not be reached") from e
    if time.monotonic() > end:
        raise WeatherProviderError("Open-Meteo took too long to answer", timed_out=True)
    return b"".join(chunks)


def fetch_open_meteo(
    place: Any,
    *,
    timeout: float,
    opener: Callable[..., Any] | None = None,
    cache: Any = None,
    days: int = 7,
    temperature_unit: str = "celsius",
    wind_speed_unit: str = "kmh",
    deadline: float | None = None,
) -> Any:
    """Fetch (or return cached) normalized Open-Meteo weather for ``place`` (rounded to 1 decimal)."""
    from onmysayso_tools.weather_skill import (
        DEFAULT_OPEN_METEO_CACHE, WeatherProviderError, build_open_meteo_url, parse_open_meteo_response,
    )

    store = DEFAULT_OPEN_METEO_CACHE if cache is None else cache
    key = (place.rounded_latitude, place.rounded_longitude, days, temperature_unit, wind_speed_unit)
    if (cached := store.get(key)) is not None:
        return cached
    url = build_open_meteo_url(place, days=days, temperature_unit=temperature_unit, wind_speed_unit=wind_speed_unit)
    raw = _open_meteo_fetch(url, timeout, opener=opener, deadline=deadline)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise WeatherProviderError("Open-Meteo returned invalid JSON") from e
    data = parse_open_meteo_response(payload, place_name=place.name)
    store.put(key, data)
    return data


def _weather_setting(assistant: Any) -> tuple[bool, str, Any, bool]:
    """Return ``(configured, source, WeatherPlace | None, imperial)`` from ``assistant.skill_extra['weather']``."""
    from onmysayso_tools.weather_skill import WeatherPlace

    extra = getattr(assistant, "skill_extra", None)
    raw = extra.get("weather") if isinstance(extra, dict) else None
    if not isinstance(raw, dict):
        return False, "auto", None, False
    source = str(raw.get("source") or "auto")
    place_raw = raw.get("place")
    if isinstance(place_raw, WeatherPlace):
        place: WeatherPlace | None = place_raw
    elif isinstance(place_raw, dict) and {"name", "latitude", "longitude"} <= set(place_raw):
        place = WeatherPlace(str(place_raw["name"]), float(place_raw["latitude"]), float(place_raw["longitude"]))
    else:
        place = None
    return True, source, place, raw.get("units") == "imperial"


def _weather(c: ToolContext, a: dict[str, Any]) -> str:
    from onmysayso_tools.ha import WEATHER_ENTITY, HaError
    from onmysayso_tools.weather_skill import (
        NO_PLACE_MESSAGE, OPEN_METEO_TIMEOUT_S, PRIVATE_WEATHER_MESSAGE, SET_PLACE_MESSAGE, WEATHER_OFF_MESSAGE,
        WeatherProviderError, forecasts_needed, format_weather_answer, same_place,
    )

    configured, source, place_cfg, imperial = _weather_setting(c.assistant)
    if source == "off":
        return WEATHER_OFF_MESSAGE
    ha = getattr(getattr(c.assistant, "c", None), "ha", None)
    ha_ready = ha is not None and bool(getattr(ha, "has_token", True))
    has_args = any(a.get(k) for k in ("day", "place", "question"))
    if not configured and (ha is None or not has_args):
        return c.assistant._weather()

    day, part, place, question = str(a.get("day") or "now").strip().lower(), str(a.get("part") or ""), str(a.get("place") or ""), str(a.get("question") or "")
    left: Callable[[], float] | None = getattr(c.assistant, "seconds_left", None)
    now_m = time.monotonic()
    until = now_m + (max(0.3, left() - 0.7) if left is not None else WEATHER_WAIT_S)  # the answer still has to be given
    ha_until = (
        now_m + (until - now_m) * 0.6
        if source == "auto" and place_cfg is not None and not c.private
        else until
    )
    tz_name = getattr(c.assistant, "timezone", None) or getattr(getattr(c.assistant, "timers", None), "tz_name", None)
    now = now_in_zone(tz_name)
    can_web = not c.private and not c.child

    def answer_open_meteo(*, ha_failed: bool = False) -> str:
        if c.private:
            return PRIVATE_WEATHER_MESSAGE
        if place_cfg is None:
            return SET_PLACE_MESSAGE
        home = place_cfg.name
        if place and not same_place(place, home):
            return format_weather_answer({"state": "cloudy", "attributes": {"friendly_name": home}}, day=day, part=part, place=place,
                                         question=question, home_place=home, now=now, can_web_search=can_web, source_name="Open-Meteo")
        om_deadline = min(until, time.monotonic() + OPEN_METEO_TIMEOUT_S)
        timeout = max(0.0, om_deadline - time.monotonic())
        try:
            data = fetch_open_meteo(place_cfg, timeout=timeout, opener=c.opener, deadline=om_deadline,
                                    temperature_unit="fahrenheit" if imperial else "celsius", wind_speed_unit="mph" if imperial else "kmh")
        except WeatherProviderError as e:
            reason = safe_reason(e.reason) or "unknown error"
            if ha_failed:
                log.warning("Open-Meteo fallback failed after Home Assistant failure: %s", reason)
                return "Neither Home Assistant nor Open-Meteo could give me the weather right now."
            log.warning("Open-Meteo weather request failed: %s", reason)
            return f"I can't get the weather: {reason}."
        by_kind = {"daily": data.daily, "hourly": data.hourly}
        return format_weather_answer(data.state, day=day, part=part, place=place, question=question, home_place=home, now=now,
                                     forecast=lambda kind: by_kind.get(kind), can_web_search=can_web, source_name=data.source_name)

    if source == "open_meteo":
        return answer_open_meteo()
    if source == "home_assistant" and not ha_ready:
        return "Home Assistant isn't set up for the weather."
    if source == "auto" and not ha_ready:
        return answer_open_meteo()
    if not has_args and (source == "home_assistant" or place_cfg is None):
        return c.assistant._weather()
    assert ha is not None

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="weather")
    asked: dict[str, Future[Any]] = {}
    late = False
    forecast_failed = False

    def answer_to(what: str, call: Callable[..., Any], *args: str) -> Any:
        if what not in asked:
            asked[what] = pool.submit(call, *args)
        return asked[what].result(timeout=max(0.0, ha_until - time.monotonic()))

    def forecast(kind: str) -> list[dict[str, Any]] | None:
        nonlocal late, forecast_failed
        try:
            return answer_to(kind, ha.weather_forecast, WEATHER_ENTITY, kind)
        except TimeoutError:
            late = True
            forecast_failed = True
        except HaError as e:  # an integration may offer only one of the two
            forecast_failed = True
            log.info("no %s weather forecast: %s", kind, e.reason)
        return None

    try:
        for kind in () if place else forecasts_needed(day, part, question):  # all at once: one after the other they could take the whole turn
            asked[kind] = pool.submit(ha.weather_forecast, WEATHER_ENTITY, kind)
        try:
            state = answer_to("state", ha.state, WEATHER_ENTITY)
        except TimeoutError:
            return answer_open_meteo(ha_failed=True) if source == "auto" and place_cfg is not None else "Home Assistant took too long to tell me the weather."
        except HaError as e:
            if source == "auto" and place_cfg is not None:
                return answer_open_meteo(ha_failed=True)
            return NO_PLACE_MESSAGE if e.status == 404 else f"I can't look at the weather: {e.reason}."

        if (
            not isinstance(state, Mapping)
            or str(state.get("state") or "").strip().lower() in ("", "unknown", "unavailable")
        ) and source == "auto" and place_cfg is not None:
            return answer_open_meteo(ha_failed=True)

        def answer(**more: str) -> str:
            return format_weather_answer(state, day=day, part=part, place=place, question=question, now=now, forecast=forecast,
                                         can_web_search=can_web, **more)

        said = answer()
        if (late or forecast_failed) and source == "auto" and place_cfg is not None:
            return answer_open_meteo(ha_failed=True)
        return answer(missing="Home Assistant took too long to give me the forecast for") if late else said
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------------------------------- web

def search_provider() -> str:
    return "brave" if os.environ.get("BRAVE_API_KEY") else "duckduckgo-html"


def _web_search(c: ToolContext, a: dict[str, Any]) -> str:
    q = str(a["query"])[:300]
    key = os.environ.get("BRAVE_API_KEY")
    if key:
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": q, "count": 5})
        req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": key,
                                                   "User-Agent": UA})
        with c.opener(req, timeout=8) as r:
            d = json.load(r)
        hits = [{"title": h.get("title"), "url": h.get("url"), "snippet": _strip_tags(h.get("description", ""))}
                for h in (d.get("web") or {}).get("results", [])[:5]]
        c.outside.found(str(h["url"]) for h in hits)
        return json.dumps({"provider": "brave", "results": hits})
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with c.opener(req, timeout=8) as r:
        page = r.read(FETCH_MAX_BYTES).decode("utf-8", "replace")
    found = parse_ddg(page)[:5]
    c.outside.found(h["url"] for h in found)
    return json.dumps({"provider": "duckduckgo-html", "results": found})


def parse_ddg(page: str) -> list[dict[str, str]]:
    out = []
    for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>(.*?)class="result__snippet"[^>]*>'
                         r'(.*?)</a>', page, re.DOTALL):
        href = html.unescape(m.group(1))
        if "uddg=" in href:
            href = urllib.parse.unquote(urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)["uddg"][0])
        out.append({"title": _strip_tags(m.group(2)), "url": href, "snippet": _strip_tags(m.group(4))})
    return out


def _strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


class _Text(HTMLParser):
    SKIP = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"})

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.depth = 0
        self.ld: list[str] = []
        self._in_ld = False

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("type") == "application/ld+json":
            self._in_ld = True
        if tag in self.SKIP:
            self.depth += 1
        if tag in ("p", "li", "br", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        if tag == "script":
            self._in_ld = False

    def handle_data(self, data):
        if self._in_ld:
            self.ld.append(data)
        elif not self.depth:
            self.parts.append(data)


def _find_recipe(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, list):
        for o in obj:
            if r := _find_recipe(o):
                return r
    elif isinstance(obj, dict):
        t = obj.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            return obj
        for k in ("@graph", "mainEntity"):
            if k in obj and (r := _find_recipe(obj[k])):
                return r
    return None


def page_text(page: str) -> str:
    """Readable text of an HTML page; a schema.org Recipe (JSON-LD), if present, comes first and compact."""
    p = _Text()
    p.feed(page)
    head = ""
    for blob in p.ld:
        try:
            r = _find_recipe(json.loads(blob))
        except ValueError:
            continue
        if r:
            steps = r.get("recipeInstructions") or []
            steps = [s.get("text", "") if isinstance(s, dict) else str(s) for s in steps] if isinstance(
                steps, list) else [str(steps)]
            head = ("RECIPE: " + _strip_tags(str(r.get("name", ""))) + "\nTime: " + str(r.get("totalTime", "")) +
                    "\nIngredients: " + "; ".join(_strip_tags(str(i)) for i in r.get("recipeIngredient") or []) +
                    "\nSteps: " + " ".join(_strip_tags(s) for s in steps) + "\n\n")
            break
    body = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.parts))
    body = re.sub(r"\s*\n\s*", "\n", body).strip()
    return head + body


class FetchRefused(PermissionError):
    pass


_NAT64 = ipaddress.ip_network("64:ff9b::/96")  # an IPv4 address behind a translator: judged as that address
# Forms that Python may call global: the local-use translator prefix, the old IPv4-compatible addresses and the IPv4-translated ones.
_NOT_PUBLIC_V6 = tuple(ipaddress.ip_network(n) for n in ("64:ff9b:1::/48", "::/96", "::ffff:0:0:0/96"))


def check_target(host: str, port: int, resolve: Callable[[str, int], list[str]] = _resolve) -> str:
    """The one address fetch_url may connect to for ``host``, or FetchRefused. Every resolved address must be
    global: a name that resolves to any internal address is refused outright."""
    h = (host or "").rstrip(".").lower()
    if not h or h == "localhost" or h.endswith(BLOCKED_SUFFIXES) or "." not in h and ":" not in h:
        raise FetchRefused(f"host {host!r} is local-only")
    try:
        addrs = resolve(h, port)
    except (OSError, UnicodeError) as e:
        raise FetchRefused(f"cannot resolve {host!r}: {type(e).__name__}") from e
    if not addrs:
        raise FetchRefused(f"cannot resolve {host!r}")
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%", 1)[0])
        mapped = getattr(ip, "ipv4_mapped", None) or getattr(ip, "sixtofour", None)
        if ip in _NAT64:
            mapped = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        inside = getattr(ip, "is_site_local", False) or any(ip in net for net in _NOT_PUBLIC_V6)
        if inside or not ip.is_global or ip.is_multicast or (mapped is not None and not mapped.is_global):
            raise FetchRefused(f"host {host!r} resolves to a non-public address")
    return addrs[0]


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, ip: str, dial: Callable[..., socket.socket], timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self._ip, self._dial = ip, dial

    def connect(self) -> None:
        self.sock = self._dial(self._ip, self.port, self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, ip: str, dial: Callable[..., socket.socket], timeout: float) -> None:
        self._tls = ssl.create_default_context()
        super().__init__(host, port, timeout=timeout, context=self._tls)
        self._ip, self._dial = ip, dial

    def connect(self) -> None:
        sock = self._dial(self._ip, self.port, self.timeout)
        self.sock = self._tls.wrap_socket(sock, server_hostname=self.host)  # cert checked against the name


def guarded_get(url: str, c: ToolContext, timeout: float = 10.0) -> tuple[bytes, str]:
    """GET a public URL: (body, content type). Re-validates and re-pins on every redirect hop."""
    for _hop in range(FETCH_MAX_REDIRECTS + 1):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise FetchRefused("only http(s) URLs")
        if u.username or u.password:
            raise FetchRefused("URLs with credentials are not fetched")
        port = u.port or (443 if u.scheme == "https" else 80)
        ip = check_target(u.hostname, port, c.resolve)
        conn = (_PinnedHTTPS if u.scheme == "https" else _PinnedHTTP)(u.hostname, port, ip, c.dial, timeout)
        try:
            conn.request("GET", (u.path or "/") + (f"?{u.query}" if u.query else ""), headers={
                "User-Agent": UA, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9"})
            r = conn.getresponse()
            if r.status in (301, 302, 303, 307, 308):
                loc = r.getheader("Location")
                if not loc:
                    raise FetchRefused(f"redirect {r.status} without Location")
                url = urllib.parse.urljoin(url, loc)
                continue
            if r.status >= 400:
                raise RuntimeError(f"HTTP {r.status}")
            return r.read(FETCH_MAX_BYTES), r.getheader("Content-Type", "") or ""
        finally:
            conn.close()
    raise FetchRefused(f"more than {FETCH_MAX_REDIRECTS} redirects")


def _fetch_url(c: ToolContext, a: dict[str, Any]) -> str:
    url = str(a["url"])
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        return "error: only http(s) URLs"
    try:
        raw, ctype = guarded_get(url, c)
    except FetchRefused as e:
        log.warning("fetch_url refused: %s", e)
        return f"refused: {e}"
    text = raw.decode("utf-8", "replace")
    out = text if "text/plain" in ctype else page_text(text)
    return out[:FETCH_MAX_CHARS] + ("\n[truncated]" if len(out) > FETCH_MAX_CHARS else "")


# ------------------------------------------------------------------------------------------- memory, clock

def _remember(c: ToolContext, a: dict[str, Any]) -> str:
    fact = str(a["fact"]).strip()[:500]
    if c.guest:
        return Failed("I can't remember things for guests, so nothing was stored.", "I can't remember things for guests")
    if c.no_store:
        return Failed("This turn is off the record, so nothing was stored.", "this turn is off the record, so nothing was stored")
    if c.memory.name == "none":
        return Failed("Memory is turned off (--memory none); nothing was stored.", "memory is turned off, so nothing was stored")
    if getattr(c.memory, "unsure_whose", False):
        if (who := getattr(c.assistant, "no_voice_for", None)):
            return Failed(f"I don't know {who}'s voice yet, so nothing was stored.",
                          f"I don't know your voice yet, so nothing was stored. Please ask somebody I know to say: meet {who}.")
        return Failed("It is not sure who is speaking, so nothing was stored.",
                      "I'm not sure who is speaking, so I didn't save that.")
    vis = "person" if c.private or c.person_visibility else "household"
    event = Event(session_id=c.session, said_by=c.user, kind="remember", text=fact, turn_id=c.turn_id, visibility=vis)
    can_store = getattr(c.memory, "can_store", None)
    if can_store is not None and not can_store(event):
        return Failed("I can't save that here, so nothing was stored.", "I can't save that here, so nothing was stored")
    c.memory.append(event)
    return Changed(f"Remembered{' just for you' if c.private or c.person_visibility else ''}: {fact}", "I've saved that")


def _memory_search(c: ToolContext, a: dict[str, Any]) -> str:
    scope = str(a.get("scope"))
    if scope not in ("session", "person", "household"):
        scope = "person"
    hits = c.memory.search(str(a["query"]), Viewer(c.user, local=c.private or c.person_visibility, guest=c.guest), scope=scope, limit=5)
    if not hits:
        return NOTHING_REMEMBERED
    tz_name = getattr(c.assistant, "timezone", None) or getattr(getattr(c.assistant, "timers", None), "tz_name", None)
    return json.dumps([{"kind": e.kind, "when": now_in_zone(tz_name, e.ts).strftime("%Y-%m-%d %H:%M"),
                        "text": e.text[:400]} for e in hits])


def _forget(c: ToolContext, a: dict[str, Any]) -> str:
    what = str(a["what"])
    # local=c.private: a hosted turn may only forget (and so only learn of) household-visible items.
    n = c.memory.forget({"query": what}, Viewer(c.user, local=c.private or c.person_visibility, guest=c.guest))
    if n:
        return Changed(f"Forgot {n} item{'s' if n != 1 else ''} matching {what!r}.", "I've forgotten that")
    return Untried(f"Nothing matched {what!r}.", "I found nothing like that to forget", among="I found nothing to forget for {n} of those",
                   name=what, named=f"I found nothing about {what} to forget")


def _get_time(c: ToolContext, a: dict[str, Any]) -> str:
    tz = getattr(c.assistant, "timezone", None) or getattr(getattr(c.assistant, "timers", None), "tz_name", None)
    return now_in_zone(tz).strftime("It is %A %B %-d %Y, %-I:%M %p (%Z).")


TOOLS: list[Tool] = [
    Tool("set_timer", "Start a countdown timer. The assistant announces it aloud by itself when it is done, so never say you cannot alert the user or offer to check on it. "
         "That is all it does: it cannot switch or change anything when it is done.", {
        "seconds": {"type": "integer", "description": "duration in seconds"},
        "label": {"type": "string", "description": "optional name, e.g. 'pasta'"}}, _set_timer, ("seconds",), changes=True),
    Tool("query_timer", "How long is left on the running timers.", {}, _list_timers),
    Tool("list_timers", "List the running timers.", {}, _list_timers),
    Tool("cancel_timer", "Cancel timers. With a label, only that timer (labels look like '5 minutes' or a name); "
         "without, all. To change a timer's length, cancel it and set a new one.",
         {"label": {"type": "string"}}, _cancel_timer, changes=True),
    Tool("office_light", "Turn the office light on or off. Other lights need home_assistant, if you have it.",
         {"on": {"type": "boolean"}}, _office_light, ("on",), changes=True),
    Tool("weather", "Weather and forecast at home (supports day, place, umbrella or freeze questions). "
         "Uses Home Assistant when available; otherwise sends only rounded coordinates (~10 km), days and units "
         "to api.open-meteo.com (never who asked or the words, and never on private turns).",
         {"day": {"type": "string"}, "place": {"type": "string"}, "question": {"type": "string"}}, _weather),
    Tool("ha_state", "Read-only state of one Home Assistant entity, e.g. sensor.office_temperature.",
         {"entity_id": {"type": "string"}}, _ha_state, ("entity_id",)),
    Tool("web_search", "Search the web. Returns titles, URLs and snippets.",
         {"query": {"type": "string"}}, _web_search, ("query",), network=True),
    Tool("fetch_url", "Fetch a web page as text (recipes come back as ingredients and steps). Only an address that the "
         "person said, or one that web_search returned in this turn: search first when you have none.",
         {"url": {"type": "string"}}, _fetch_url, ("url",), network=True),
    Tool("remember", "Store a fact for later, when the user asks you to remember something.",
         {"fact": {"type": "string", "description": "self-contained, e.g. 'Grandma's birthday is March 3'"}},
         _remember, ("fact",), changes=True),
    Tool("memory_search", "Search earlier conversations and remembered facts (not needed for this session's "
         "recent turns, which you already see).",
         {"query": {"type": "string"}, "scope": {"type": "string", "enum": ["session", "person", "household"]}},
         _memory_search, ("query",)),
    Tool("forget", "Forget remembered facts or past conversation matching some words.",
         {"what": {"type": "string"}}, _forget, ("what",), changes=True),
    Tool("get_time", "Current local date and time.", {}, _get_time),
]
BY_NAME = {t.name: t for t in TOOLS}


def offered(private: bool, child: bool = False) -> list[Tool]:
    return [t for t in TOOLS if not ((private or child) and t.network)]


@dataclass(frozen=True)
class ToolDecision:
    """A policy decision owned by a tool module, registered generically by the core policy engine."""

    name: str
    facts_type: type[Any]
    out_type: type[Any]
    builtin: Callable[[Any], Any]
    fallback: Callable[[Any], Any]


def tool_decisions() -> tuple[ToolDecision, ...]:
    """Policy decisions defined by tools in this package."""
    from onmysayso_tools.alarm_skills import (
        ALARM_STOP_DECISION, ALARM_STOP_FALLBACK, REMIND_OTHERS_DECISION, REMIND_OTHERS_FALLBACK,
        AlarmStopFacts, AlarmStopOutcome, decide_alarm_stop, RemindOthersFacts, RemindOthersOutcome, decide_remind_others,
    )
    from onmysayso_tools.announce_skill import (
        ANNOUNCE_DECISION, ANNOUNCE_FALLBACK, AnnounceFacts, AnnounceOutcome, decide_announce,
    )
    from onmysayso_tools.books_skill import (
        BOOKS_DECISION, BOOKS_FALLBACK, BooksFacts, BooksOutcome, decide_books,
    )
    from onmysayso_tools.calendar_skill import (
        CALENDAR_ACCESS_DECISION, CALENDAR_ACCESS_FALLBACK, CalendarAccessFacts, CalendarAccessOutcome,
        decide_calendar_access,
    )
    from onmysayso_tools.list_skill import (
        LIST_ACCESS_DECISION, LIST_ACCESS_FALLBACK, ListAccessFacts, ListAccessOutcome, decide_list_access,
    )
    from onmysayso_tools.media import (
        LISTENING_DECISION, LISTENING_MEDIA_FALLBACK, MEDIA_ROOM_DECISION, MEDIA_ROOM_FALLBACK,
        ListeningMediaFacts, ListeningMediaOutcome, MediaRoomFacts, MediaRoomOutcome,
        decide_listening_media, decide_media_room,
    )
    return (
        ToolDecision(ALARM_STOP_DECISION, AlarmStopFacts, AlarmStopOutcome, decide_alarm_stop,
                     lambda _f: ALARM_STOP_FALLBACK),
        ToolDecision(ANNOUNCE_DECISION, AnnounceFacts, AnnounceOutcome, decide_announce,
                     lambda _f: ANNOUNCE_FALLBACK),
        ToolDecision(BOOKS_DECISION, BooksFacts, BooksOutcome, decide_books,
                     lambda _f: BOOKS_FALLBACK),
        ToolDecision(LISTENING_DECISION, ListeningMediaFacts, ListeningMediaOutcome, decide_listening_media,
                     lambda _f: LISTENING_MEDIA_FALLBACK),
        ToolDecision(CALENDAR_ACCESS_DECISION, CalendarAccessFacts, CalendarAccessOutcome, decide_calendar_access,
                     lambda _f: CALENDAR_ACCESS_FALLBACK),
        ToolDecision(LIST_ACCESS_DECISION, ListAccessFacts, ListAccessOutcome, decide_list_access,
                     lambda _f: LIST_ACCESS_FALLBACK),
        ToolDecision(MEDIA_ROOM_DECISION, MediaRoomFacts, MediaRoomOutcome, decide_media_room,
                     lambda _f: MEDIA_ROOM_FALLBACK),
        ToolDecision(REMIND_OTHERS_DECISION, RemindOthersFacts, RemindOthersOutcome, decide_remind_others,
                     lambda _f: REMIND_OTHERS_FALLBACK),
    )


def dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> str:
    """Run one tool call. Never raises: errors come back as text for the model to explain."""
    t = BY_NAME.get(name)
    if t is None:
        return f"error: unknown tool {name!r}"
    if ctx.private and t.network:
        return f"refused: {name} is not allowed on a private turn (nothing leaves the house)"
    if ctx.child and t.network:
        return f"refused: {name} is not available on a child profile"
    missing = [k for k in t.required if k not in args]
    if missing:
        return f"error: missing argument(s) {missing}"
    try:
        out = t.fn(ctx, args)
    except Exception as e:  # noqa: BLE001 - reported to the model and logged
        log.warning("tool %s failed: %s", name, e)
        out = f"error: {name} failed: {type(e).__name__}: {str(e)[:200]}"
        if getattr(e, "unsure", False):
            out = Unsure(out)
    return out if len(out) <= RESULT_MAX_CHARS else type(out)(out[:RESULT_MAX_CHARS])
