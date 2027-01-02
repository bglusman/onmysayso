"""Where words, sound and keys go, and which key may go where.

A key belongs to a service and to an address. ``admin/keys.json`` holds, for each key, the services and addresses the owner agreed
to: by typing the key for that service, or by saying yes to a question that names the key and the new address. This program never
sends a key anywhere else, whatever a settings file says, and a key of one service is never paired with another.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from onmysayso_voice.hosted_tts import HOSTED_DEFAULTS

from household_admin.files import put_aside, write_atomic

ONLINE_DECISIONS = "https://opencode.ai"
# What a key can be typed for. The part of ``Destination.service`` before the colon.
SERVICES: dict[str, str] = {"chat": "the chat model", "second": "the second chat model", "decision": "the decision model", "home": "Home Assistant", "books": "the audiobook server", "shadow": "the small model on trial",
                            "music": "the music service", "voice": "the rented voice", "addon": "an add-on"}

# Where each rented voice of a satellite's [hosted_voice] section is asked.
VOICE_SERVICES = {"elevenlabs": "https://api.elevenlabs.io", "openai": "https://api.openai.com", "gemini": "https://generativelanguage.googleapis.com"}


@dataclass(frozen=True)
class Destination:
    """One way out of this computer: what goes there, and the key that goes with it."""

    service: str  # "chat", "home", "addon:calendar", "hearing:kitchen-speaker"
    title: str
    to: str  # scheme, host and port; for a program its command
    what: str  # what goes there, as the beginning of "... goes to"
    keys: tuple[str, ...] = ()  # names of variables, or literal:<digest> for one that is written in the file

    @property
    def kind(self) -> str:
        return self.service.partition(":")[0]

    @property
    def host(self) -> str:
        """The address in words, without anything that may be secret."""
        return self.to if self.kind == "addon" and "://" not in self.to else (urlsplit(self.to).netloc.rpartition("@")[2] or "an unknown address")


def origin(url: Any) -> str:
    """Scheme, host and port: what decides which computer is asked."""
    try:
        u = urlsplit(str(url or ""))
        port = u.port or {"http": 80, "ws": 80, "https": 443, "wss": 443}.get(u.scheme, 0)
        return f"{u.scheme}://{(u.hostname or '').lower()}:{port}" if u.hostname else ""
    except ValueError:
        return ""


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _keys(section: Mapping[str, Any], *literal: str) -> tuple[str, ...]:
    """The keys of one section: names of variables, and literal ones by a digest. Headers count, they often hold one."""
    named = [str(v) for k, v in section.items() if k.endswith("_env") and isinstance(v, str) and v]
    found = [f"literal:{hashlib.sha256(str(section[k]).encode()).hexdigest()[:16]}" for k in literal if section.get(k)]
    if headers := _dict(section.get("headers")):
        found.append(f"literal:{hashlib.sha256(json.dumps(headers, sort_keys=True).encode()).hexdigest()[:16]}")
    return tuple(named + found)


def destinations(household: Mapping[str, Any], satellites: Mapping[str, dict[str, Any]] | None = None, *, decision_key: str = "OPENCODE_GO_API_KEY") -> list[Destination]:
    """Every address that the settings name, for the core and for each satellite."""
    out: list[Destination] = []

    def add(service: str, title: str, url: Any, what: str, keys: tuple[str, ...] = ()) -> None:
        if where := origin(url):
            out.append(Destination(service, title, where, what, keys))

    llm, hosted, ha, decisions, media = (_dict(household.get(k)) for k in ("llm", "hosted", "ha", "decisions", "media"))
    add("chat", "the chat model", llm.get("url"), "What everybody says, as text,", _keys(llm, "api_key"))
    add("second", "the second chat model", hosted.get("url"), "What known adults say, as text,", _keys(hosted, "api_key"))
    local = _dict(decisions.get("local"))
    add("decision", "the decision model at home", local.get("url"), "What everybody says, as text,", _keys(local, "api_key"))
    shadow = _dict(household.get("tool_shadow"))
    add("shadow", "the small model on trial", shadow.get("url"), "What the chat model is asked, as text,", _keys(shadow, "api_key"))
    if decisions.get("router", "auto") in ("gemini-decision-2", "auto") or household.get("questions_judge") == "gemini-decision-2":
        add("decision", "the online decision model", ONLINE_DECISIONS, "What known adults say, as text,", (decision_key,))
    raw_places = _dict(household.get("places"))
    place_entries: list[tuple[str, Mapping[str, Any]]] = (
        [(pname, _dict(pspec)) for pname, pspec in raw_places.items() if isinstance(pname, str)]
        if raw_places else [("home", {"ha": ha, "media": media, "weather": _dict(household.get("weather"))})]
    )
    for pname, pspec in place_entries:
        p_ha, p_media, p_weather = _dict(pspec.get("ha")), _dict(pspec.get("media")), _dict(pspec.get("weather"))
        label = "Home Assistant" if pname == "home" else f"Home Assistant ({pname})"
        add("home" if pname == "home" else f"home:{pname}", label, p_ha.get("url"), "What people ask of the house", _keys(p_ha, "token"))
        books = _dict(p_media.get("audiobookshelf"))
        add("books" if pname == "home" else f"books:{pname}", "the audiobook server", books.get("url"), "What people listen to", _keys(books))
        reader = _dict(_dict(p_media.get("ebooks")).get("tts"))
        if reader.get("host"):
            add("reading" if pname == "home" else f"reading:{pname}", "the voice that reads ebooks aloud", f"tcp://{reader['host']}:{reader.get('port') or 0}", "The text of the books that are read aloud")
        if _dict(p_media.get("music")).get("backend") == "spotify":
            add("music" if pname == "home" else f"music:{pname}", "Spotify", "https://api.spotify.com", "What music people ask for", _keys(_dict(p_media.get("music"))))
        if p_weather.get("source", "auto") in ("auto", "open_meteo") and isinstance(p_weather.get("place"), dict):
            add("weather" if pname == "home" else f"weather:{pname}", "Open-Meteo (weather)", "https://api.open-meteo.com",
                "Coordinates rounded to one decimal (about 10 km), forecast days and units (never who asked or the words)")
    for service, title, section, what in (("hearing", "speech to text, for the web page", "stt", "The sound of what is said to the web page"),
                                          ("speaking", "the voice, for the web page", "tts", "What the web page is answered aloud")):
        speech = _dict(household.get(section))
        if speech.get("host"):
            add(service, title, f"tcp://{speech['host']}:{speech.get('port') or 0}", what)
    shelf = _dict(household.get("books"))
    add("shelf", "the ebook server", shelf.get("url"), "Which book is read, and how far", _keys(shelf))
    servers = _dict(household.get("mcp")).get("servers")
    for s in servers if isinstance(servers, list) else ():
        s = _dict(s)
        service, title = f"addon:{s.get('name')}", f"the add-on {str(s.get('name')).replace('_', ' ')}"
        secret = tuple(str(v) for v in _dict(s.get("env_from")).values())
        if s.get("url"):
            query = urlsplit(str(s["url"])).query
            inside = (f"literal:{hashlib.sha256(query.encode()).hexdigest()[:16]}",) if query else ()
            add(service, title, s["url"], "What people ask it", (*_keys(s), *inside))
        elif isinstance(s.get("command"), list) and s["command"]:
            out.append(Destination(service, title, " ".join(map(str, s["command"])), "What people ask it", secret))
    for name, raw in (satellites or {}).items():
        core, stt, tts, device = (_dict(raw.get(k)) for k in ("core", "stt", "tts", "device"))
        add(f"core:{name}", f"the core, for {name}", core.get("url"), f"What is said at {name}, and its key,")
        for service, title, section, what in (("hearing", "speech to text", stt, f"The sound of the room of {name}"), ("speaking", "the voice", tts, f"What {name} answers")):
            if section.get("host"):
                add(f"{service}:{name}", f"{title}, for {name}", f"tcp://{section['host']}:{section.get('port') or 0}", what)
        rented = _dict(raw.get("hosted_voice"))
        if (provider := str(rented.get("provider") or "").strip().lower()) in VOICE_SERVICES:
            add(f"voice:{name}", f"the rented voice, for {name}", VOICE_SERVICES[provider],
                f"What {name} says aloud, as text (what stays home is said by the voice at home, where there is one),",
                _keys(rented) or (HOSTED_DEFAULTS[provider][0],))
        if device.get("host"):
            add(f"device:{name}", f"the voice device of {name}", f"tcp://{device['host']}:{device.get('port') or 6053}", f"What {name} says, and the key of the device,")
    return out


def key_words(name: str) -> str:
    return "The key that is written in the settings file" if name.startswith("literal:") else f"The key {name}"


class KeyBook:
    """Which key the owner let go where. ``known`` is None until the first look: what is there then is taken as agreed."""

    def __init__(self, file: Path) -> None:
        self._file = file

    def read(self) -> dict[str, dict[str, list[str]]] | None:
        if not self._file.exists():
            return None
        try:
            book = json.loads(self._file.read_text(encoding="utf-8"))
            if not (isinstance(book, dict) and all(isinstance(s, dict) and all(isinstance(p, list) for p in s.values()) for s in book.values())):
                raise TypeError
            return book
        except (ValueError, TypeError) as exc:
            put_aside(self._file, exc)
            self.write({})  # nothing was agreed: an empty book, and not none, which would agree to all that is there now
            return {}

    def write(self, book: dict[str, dict[str, list[str]]]) -> None:
        write_atomic(self._file, json.dumps(book, indent=1, sort_keys=True), mode=0o600)

    def start(self, there: Iterable[Destination]) -> None:
        if self.read() is None:
            self.write({})
            self.agree(there)

    def agree(self, there: Iterable[Destination]) -> None:
        """The owner said yes to these."""
        book = self.read() or {}
        for d in there:
            for key in d.keys:
                places = book.setdefault(key, {}).setdefault(d.service, [])
                if d.to not in places:
                    places.append(d.to)
        self.write(book)

    def allowed(self, key: str, d: Destination) -> bool:
        return d.to in (self.read() or {}).get(key, {}).get(d.service, [])

    def owner_of(self, key: str) -> set[str]:
        """The kinds of service a key was typed for."""
        return {s.partition(":")[0] for s in (self.read() or {}).get(key, {})}

    def typed(self, key: str, kind: str, there: Iterable[Destination]) -> None:
        """A key was typed for a service: it may go to where that service is now, and nowhere else."""
        book = self.read() or {}
        book[key] = {kind: []}
        for d in there:
            if key in d.keys and d.kind == kind:
                book[key].setdefault(d.service, []).append(d.to)
        self.write(book)

    def forget(self, key: str) -> None:
        book = self.read() or {}
        book.pop(key, None)
        self.write(book)


def moved(old: Iterable[Destination], new: Iterable[Destination]) -> list[Destination]:
    """What goes somewhere it did not go before."""
    before = {(d.service, d.to) for d in old}
    return [d for d in new if (d.service, d.to) not in before]


Allowed = Callable[[str, Destination], bool]
