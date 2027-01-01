"""Home Assistant conversation tool with exposed-name hints and 3-layer gating of locks, covers, valves and the alarm.

Pure module (no network I/O; ``onmysayso_tools.ha`` remains the single HA egress module). Extracted from the voice
shim for ``core-py``; the shim keeps its own copy until it is retired.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

from onmysayso_tools.ha import RESTRICTED_READ_DOMAINS, Device, HaClient
from onmysayso_tools.outcome import Changed, Failed, Looked, Malformed, Partly, Unsure, Untried

log = logging.getLogger(__name__)

HOME_TOOL = "home_assistant"
NO_HOME_REPLY = "I can't control anything here."
NO_HOME_PROMPT = (
    "\n\nThis place has no home control, lights, locks, or speakers. "
    f"If asked to control devices, lights, locks, or music here, reply: {NO_HOME_REPLY}"
)
HOME_CONTROL_TOOLS: frozenset[str] = frozenset({"office_light", "ha_state", HOME_TOOL, "media"})
FORECAST_TOOL = "weather"
_NO_HOME_ASK = re.compile(
    r"^\s*(?:(?:please|hey|okay|ok|can you|could you|would you|will you)\s+)*"
    r"(?:"
    r"(?:turn|switch|dim|brighten|toggle|shut|flip|put)\s+(?:on|off|up|down)\s+(?:all\s+|both\s+)?(?:the\s+|my\s+|our\s+)?(?:\w+\s+){0,2}(?:lights?|lamps?|fans?|switch(?:es)?|outlets?|plugs?|tv|television|blinds|shades?|curtains?|thermostat|heat|heating|heater|ac|air(?:\s+conditioning)?|cooling|music|audio|radio|volume)\b"
    r"|(?:turn|switch|shut|flip)\s+(?:all\s+|both\s+)?(?:the\s+|my\s+|our\s+)?(?:\w+\s+){0,2}(?:lights?|lamps?|fans?|switch(?:es)?|outlets?|plugs?|tv|television|heater|ac|heating|cooling|music|radio)\s+(?:on|off|up|down)\b"
    r"|(?:dim|brighten|toggle)\s+(?:all\s+|both\s+)?(?:the\s+|my\s+|our\s+)?(?:\w+\s+){0,2}(?:lights?|lamps?)\b"
    r"|(?:lock|unlock|open|close|shut)\s+(?:all\s+|both\s+)?(?:the\s+|my\s+|our\s+)?(?:\w+\s+){0,2}(?:doors?|locks?|garage(?:\s+door)?|gate|blinds|shades?|curtains?|windows?)\b"
    r"|make\s+(?:it|the\s+(?:\w+\s+){0,2}(?:room|house|apartment|flat|place|kitchen|bedroom|living\s+room|office)|things)\s+(?:a\s+(?:little|bit|little\s+bit)\s+)?(?:warmer|cooler|hotter|colder|brighter|dimmer|darker|quieter|louder)\b"
    r"|(?:play|put\s+on)\s+(?:some\s+|the\s+|my\s+|a\s+)?(?:\w+\s+){0,2}(?:music|songs?|tracks?|albums?|playlists?|radio|audiobooks?|podcasts?)\b"
    r"|(?:stop|pause|resume|skip|mute|unmute)\s+(?:the\s+|my\s+|our\s+)?(?:\w+\s+){0,2}(?:music|song|track|album|playlist|radio|audiobook|podcast|tv|television|speakers?|audio)\b"
    r")"
    r"(?:\s+in\s+(?:the\s+|my\s+|our\s+)?\w+(?:\s+\w+)?)?"
    r"(?:\s+please)?\s*[.!?]*\s*$",
    re.I,
)


def asks_home_control(text: str) -> bool:
    """True only when the whole sentence is a bare direct command to control devices, lights, locks, or speakers."""
    s = text.strip()
    if s.endswith("?") and re.match(r"^\s*(?:why|when|who|how|what)\b", s, re.I):
        return False
    return bool(_NO_HOME_ASK.match(s))


HOME_TOOL_TEXT = ("Control or query anything in the home: lights, thermostat, heating, cooling, temperature, covers, media, "
                  "sensors, scenes. In brackets: what a device can do beyond on and off. For anything about the home ALWAYS "
                  "call home_assistant; never say you lack access. Pass the request in plain words (for example 'turn on the office light', 'set the office light to 40% brightness' or 'what is the thermostat set to').")
HOME_REFRESH_S = 600.0
HOME_NAME_LIMIT = 150
_STOP = frozenset({"the", "a", "an", "of", "to", "in", "on", "off", "is", "what", "whats", "set", "turn", "my", "it", "up", "down",
                   "for", "and", "please", "me", "at"})

_MISSES = ("no_intent_match", "no_valid_targets")  # Home Assistant found nothing that the request is about, so it did nothing

UNANSWERED = "I didn't hear back about that"  # true of a question and of a command

# Domains gated by Cap.LOCKS (cover includes garage doors). The house alarm is gated as a whole, arming too: what Home Assistant
# reports does not say whether it armed or disarmed.
LOCK_DOMAINS: tuple[str, ...] = ("lock", "cover", "valve", "alarm_control_panel")
# Fixed token backstop for allow_locks=False (conservative; deliberately allowed to over-refuse e.g. "open the window").
LOCK_WORDS: frozenset[str] = frozenset({
    "lock", "unlock", "locked", "deadbolt", "door", "doors", "garage", "gate",
    "cover", "covers", "shutter", "shutters", "blind", "blinds", "curtain", "curtains",
    "awning", "open", "close", "shut", "valve", "valves",
})
_ALARM_WORDS = frozenset({"alarm", "alarms", "arm", "armed", "arming", "disarm", "disarmed", "disarming",
                          "rearm", "rearmed", "rearming", "unarm", "unarmed"})
# An alarm that plainly wakes somebody is not the house alarm. Only these forms; any other "alarm" is taken for the house's.
_ALARM_CLOCK = re.compile(
    r"\b(?:alarm clocks?|clock alarms?|(?:morning|wake[ -]?up) alarms?|\d{1,2}(?:[:.]\d\d)? ?(?:a\.?m\.?|p\.?m\.?|o'?clock) alarms?"
    r"|(?:set|create|add|make) (?:me )?(?:an?|another) alarm (?:for|at|in)(?= (?:\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|quarter)\b)))",
    re.I,
)
# Words of a name that are said about all sorts of things ("the house lights", "the main lights"). They mean that device only when
# the request says no more than its name ("turn off home").
_SAID_OF_ANYTHING: dict[str, frozenset[str]] = {"alarm_control_panel": frozenset({"home", "house"}), "valve": frozenset({"main"})}
REFUSED_LOCKS = Failed("refused: locks and covers need a higher permission for this turn", "I may not control locks and covers on this turn")
# Questions a guest or child may not put to the home agent (people, cameras, the alarm); allowed to over-refuse.
PEOPLE_WORDS: frozenset[str] = frozenset({"alarm", "camera", "cameras", "who", "whos", "anyone", "anybody", "someone", "somebody",
                                          "away", "armed", "disarm", "arm"})
RESTRICTED_AFFECTED = Unsure("failed: a restricted lock, cover, valve or alarm entity was affected; do not retry this request",
                             "something I'm not allowed to change may have been affected")
REFUSED_UNSCREENED = Failed("refused: the home's device list is not available yet, so this request cannot be checked",
                            "the list of devices isn't ready yet")
REFUSED_PEOPLE = Failed("refused: questions about people, cameras and the alarm need a household member",
                        "I can only do that for a household member")


READ_WITHIN_S = 1.0  # a turn does not wait longer than this for the state of its devices
MAX_READ = 8  # more devices than this are not read one by one: Home Assistant is asked instead
# What a follow-up without a device's name says ("turn it on", "now 10%", "no it's not"): one of ``_ASKS`` together with a
# reference, or in a few words. Only looked for just after a turn about a device. ``_LEVELS`` also makes a place enough: "the office is too bright".
_REFERS = frozenset({"it", "its", "them", "they", "that", "those", "these", "this", "both"})
_LEVELS = frozenset({"percent", "dim", "bright", "brighter", "dimmer", "brightness", "warmer", "cooler", "higher", "lower", "up", "down", "colour", "color"})
_ASKS = _LEVELS | {"on", "off", "not", "isn", "isnt", "aren", "arent", "still", "again", "turn", "switch", "set", "make"}
_FEW_WORDS = 4
# Words that add nothing to such a request. Everything else means that there is more to it (a time, a condition, another thing), or that
# it is about something else, so the core leaves it to the model. Known words, not forbidden ones: nobody can list all ways to say "later".
_PLAIN = frozenset("""no yes yeah now please thanks ok okay hey to at in the a an is are was were be s t d m re ve ll there and just more less little bit much too
way i you we said say saying told tell telling asked ask asking want wanted would could can will did didn do does don like likes need back right
actually well so sorry but for me us thank then go ahead change librarian brightness level color colour red green blue white yellow orange purple pink""".split())
_ASIDE = re.compile(r"\b(?:(?:a )?few|a couple(?: of)?|a|an|\w+) (?:second|minute|hour|moment)s? ago\b|\ball the way\b", re.IGNORECASE)
# Plain words that together say "later": "at 9", "for 5", "in a bit", "in a little".
_A_TIME = re.compile(r"\b(?:(?:at|in|for|by) \d+(?![\d%]|\s*(?:%|percent))|(?:in|for) (?:an?|just an?|a?\s*little)\b)", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:do|did) ?(?:not|n[o'\u2019]?t)\b|\bnever\b", re.IGNORECASE)
_SEVERAL = frozenset({"and", "but", "all", "both", "then"})  # in a request that the core sends: more than one thing
# How a request that only asks begins. Home Assistant understands few questions ("what is the state of" is not one), so it is not sent one
# about a device whose state can be read.
_QUESTION = frozenset({"what", "whats", "how", "is", "are", "which", "check", "read", "state", "status"})


# Things nobody can switch: their names do not make a turn one about changing something.
_READ_ONLY_DOMAINS = frozenset({"sensor", "camera", "person", "device_tracker"})


def home_schema(devices: str = "") -> dict[str, Any]:
    """The tool's schema. The device list sits at the END of the description so the prompt prefix stays stable between refreshes."""
    return {"type": "function", "function": {
        "name": HOME_TOOL, "description": HOME_TOOL_TEXT + (f" Devices: {devices}." if devices else ""),
        "parameters": {"type": "object", "properties": {"request": {"type": "string", "description": "what to do or ask"}},
                       "required": ["request"]}}}


def _singular(text: str) -> set[str]:
    return {t.removesuffix("s") for t in _tokens(text)}


def state_sentence(device: Device, state: dict[str, Any]) -> str:
    """What ``device`` is doing, in words that can be said, "" when Home Assistant does not say."""
    value, attrs = state.get("state"), state.get("attributes") or {}
    if not isinstance(value, str) or not value:
        return ""
    words = "not responding" if value in ("unavailable", "unknown") else value.replace("_", " ")
    if isinstance(unit := attrs.get("unit_of_measurement"), str):
        words += f" {unit}"
    if isinstance(level := attrs.get("brightness"), (int, float)):
        words += f", at {round(level / 2.55)} percent brightness"
    if isinstance(level := attrs.get("percentage"), (int, float)):
        words += f", at {round(level)} percent"
    if isinstance(goal := attrs.get("temperature"), (int, float)):
        words += f", set to {goal} degrees"
    if isinstance(now := attrs.get("current_temperature"), (int, float)):
        words += f", with {now} degrees in the room"
    return f"{_spoken([device.name])} {'are' if device.name.lower().endswith('s') else 'is'} {words}"


def say_name(name: str) -> str:
    """``name`` fit to say: an area put before a name that has it already gives "Study Study  Lamps"."""
    words = name.split()
    return " ".join(w for i, w in enumerate(words) if i == 0 or w.lower() != words[i - 1].lower())


def _spoken(names: Iterable[str]) -> str:
    return " and ".join(n if "'" in n else f"the {n.lower()}" for n in map(say_name, names))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def closest_name(request: str, names: list[str]) -> str | None:
    """The one exposed name sharing the most (non-stop) words with the request; None on no overlap or a tie. Nothing fuzzy."""
    words = set(_tokens(request)) - _STOP
    scored = sorted(((len(words & (set(_tokens(n)) - _STOP)), n) for n in names), reverse=True)
    if not scored or scored[0][0] == 0 or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def rewrite_with_name(request: str, name: str) -> str:
    """Replace the request's words that appear in ``name`` with the whole name (first occurrence of each word's run)."""
    shared = (set(_tokens(request)) - _STOP) & set(_tokens(name))
    first = next((m for m in re.finditer(r"[A-Za-z0-9]+", request) if m.group(0).lower() in shared), None)
    if first is None:
        return request
    end = first.end()
    for m in re.finditer(r"[A-Za-z0-9]+", request[first.end():]):  # extend over an adjacent run of shared words
        if m.group(0).lower() in shared and request[end:first.end() + m.start()].strip() == "":
            end = first.end() + m.end()
        else:
            break
    return f"{request[:first.start()]}{name}{request[end:]}"


def _restricted_target_count(out: dict[str, Any]) -> int:
    """Count entity targets in HA's conversation reply belonging to ``LOCK_DOMAINS``."""
    targets: list[str] = []
    raw_targets = out.get("targets")
    if isinstance(raw_targets, list):
        targets.extend(t for t in raw_targets if isinstance(t, str))
    else:
        data = out.get("data")
        if isinstance(data, dict) and isinstance(data.get("success"), list):
            for item in data["success"]:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "entity"
                    and isinstance(item.get("id"), str)
                ):
                    targets.append(item["id"])
    return sum(1 for eid in targets if "." in eid and eid.split(".", 1)[0] in LOCK_DOMAINS)


def _room_from_name(name: str, known_rooms: Iterable[str]) -> str | None:
    """Second source for a light's room: match a unique known room phrase inside ``name``."""
    name_toks = _tokens(name)
    if not name_toks:
        return None
    matches: list[tuple[int, str]] = []
    for room in known_rooms:
        r_toks = _tokens(room)
        if not r_toks or len(r_toks) > len(name_toks):
            continue
        if any(name_toks[i : i + len(r_toks)] == r_toks for i in range(len(name_toks) - len(r_toks) + 1)):
            matches.append((len(r_toks), room))
    if not matches:
        return None
    best_len = max(length for length, _ in matches)
    winners = {room for length, room in matches if length == best_len}
    return next(iter(winners)) if len(winners) == 1 else None


class HomeTool:
    """Run free-text Home Assistant requests through the built-in conversation agent with lock/cover gating.

    When ``allow_locks=False``, gating is enforced in three layers (no fuzzy matching):
    1. Offer: ``schema(allow_locks=False)`` omits ``LOCK_DOMAINS`` (``lock``, ``cover``, ``valve``,
       ``alarm_control_panel``) from the exposed device list.
    2. Pre-screen (fail closed): ``run(allow_locks=False)`` refuses, without calling HA, any request containing a token
       from ``LOCK_WORDS`` or about the alarm (not an alarm clock), or matching a friendly name of those domains via exact token overlap against the full
       internal name list. This is a conservative backstop and is allowed to over-refuse (e.g. "open the window").
    3. Post-check (detection, not prevention): after a call with ``allow_locks=False``, if HA's reply reports any
       entity target of ``LOCK_DOMAINS`` in ``response.data.success``, logs one ``home_lock_bypass`` warning
       (count only, never request text or entity IDs) and returns a ``failed:`` message telling the model not to retry.
       The action may already have happened; layer 2 and HA's own Assist exposure settings are the prevention.
    """

    def __init__(self, ha: HaClient, *, known_rooms: Iterable[str] = ()) -> None:
        self._ha = ha
        self._lock = threading.Lock()
        self.names: list[tuple[str, str]] = []
        self.devices: list[Device] = []
        self._known_rooms: frozenset[str] = frozenset(
            " ".join(r.strip().lower().split()) for r in known_rooms if isinstance(r, str) and r.strip()
        )
        self.device_rooms: dict[str, str] = {}
        self._readers = ThreadPoolExecutor(MAX_READ, thread_name_prefix="home-read")
        # Locks, covers, alarm, cameras, people: screened, never offered. None until Home Assistant has listed them.
        self.screen_names: list[tuple[str, str]] | None = None

    def refresh(self) -> int:
        """Fetch exposed ``(friendly_name, domain)`` pairs and light areas (read-only). On failure, keep previous list."""
        try:
            found = self._ha.exposed_devices(HOME_NAME_LIMIT)
            screen = self._ha.restricted_names()
        except Exception as e:  # noqa: BLE001 - startup/refresh stage, error type logged; the old list stays
            log.warning("home device list refresh failed: %s", type(e).__name__)
            return 0
        ha_areas: dict[str, str] = {}
        if hasattr(self._ha, "light_areas"):
            try:
                raw_areas = self._ha.light_areas()
                if isinstance(raw_areas, Mapping):
                    ha_areas = {
                        k: " ".join(v.strip().lower().split())
                        for k, v in raw_areas.items()
                        if isinstance(k, str) and isinstance(v, str) and v.strip()
                    }
            except Exception as e:  # noqa: BLE001 - area lookup failure falls back to known room names
                log.warning("home light areas refresh failed: %s", type(e).__name__)
        known = self._known_rooms | frozenset(ha_areas.values())
        light_rooms: dict[str, str] = {}
        for dev in found:
            if dev.domain != "light":
                continue
            if dev.entity_id in ha_areas:
                light_rooms[dev.entity_id] = ha_areas[dev.entity_id]
            elif known and (inferred := _room_from_name(dev.name, known)) is not None:
                light_rooms[dev.entity_id] = inferred
        with self._lock:
            self.devices = found
            self.names = [(d.name, d.domain) for d in found]
            self.screen_names = list(screen)
            self.device_rooms = light_rooms
        return len(found)

    def start_refresh(
        self,
        every: float = HOME_REFRESH_S,
        stop: threading.Event | None = None,
    ) -> threading.Thread:
        """Refresh now and then every ``every`` seconds on a daemon thread until ``stop`` is set."""
        ev = stop if stop is not None else threading.Event()

        def loop() -> None:
            while not ev.is_set():
                self.refresh()
                if ev.wait(every):
                    break

        t = threading.Thread(target=loop, daemon=True, name="home-names")
        t.start()
        return t

    def _person_sensors(self) -> frozenset[str]:
        """Names of the sensors that name a person Home Assistant knows ("Alex phone battery"): they are about that person."""
        with self._lock:
            known = [*self.names, *(self.screen_names or ())]
        people = {t for name, domain in known if domain == "person" for t in _tokens(name) if len(t) > 1} - _STOP
        return frozenset(name for name, domain in known if domain == "sensor" and people & set(_tokens(name)))

    def _is_people_request(self, request: str) -> bool:
        tokens = _tokens(request)
        if set(tokens) & PEOPLE_WORDS or any(set(_tokens(name)) - _STOP <= set(tokens) for name in self._person_sensors()):
            return True
        with self._lock:
            exposed, screen = list(self.names), list(self.screen_names or ())
        left = [t for t in tokens if t not in _STOP]
        # A device named in full and in order ("Alex lamp") is not a question about the person who shares a word with
        # it. A one-word device name accounts for nothing: it could be that person's name.
        for name, domain in exposed:
            said = [t for t in _tokens(name) if t not in _STOP]
            if domain in (*RESTRICTED_READ_DOMAINS, *LOCK_DOMAINS) or len(said) < 2:
                continue
            for i in range(len(left) - len(said) + 1):
                if left[i:i + len(said)] == said:
                    left[i:i + len(said)] = [""]  # a placeholder keeps the words around it apart
                    break
        return any(domain in RESTRICTED_READ_DOMAINS - {"lock"} and (set(_tokens(name)) - _STOP) & set(left)
                   for name, domain in exposed + screen)

    def phrases(self) -> list[str]:
        """What a person says when a turn is about this home: a word of a device's name or its kind ("light"), or a scene's
        whole name. Never offered to a model: it includes locks and covers."""
        with self._lock:
            known = {*self.names, *(self.screen_names or ())}
        return [p for name, domain in known if domain not in _READ_ONLY_DOMAINS for p in (
            [name] if domain == "scene" else
            [domain.partition("_")[0], *(w for w in _tokens(name) if w not in _STOP and len(w) > 2 and not w.isdigit())])]

    def _named(self, request: str) -> str:
        """The devices ``request`` calls by their whole name: "the office lights and the bedroom fan", "" when none."""
        words = _singular(request)
        with self._lock:
            found = {n: _singular(n) for n, _ in self.names if _singular(n) <= words}
        return _spoken(n for n, own in found.items() if own and not any(own < other for other in found.values()))

    def _offered(self, allow_locks: bool, allow_people: bool) -> list[Device]:
        with self._lock:
            devices = list(self.devices)
        offered = set(self.offered_names(allow_locks=allow_locks, allow_people=allow_people))
        return [d for d in devices if (d.name, d.domain) in offered]

    def offered_devices(self, *, allow_locks: bool, allow_people: bool = True) -> list[Device]:
        """Offered ``Device`` objects permitted under ``allow_locks`` and ``allow_people``."""
        return self._offered(allow_locks, allow_people)

    def read_state_if_offered(self, entity_id: str, *, allow_locks: bool, allow_people: bool = True) -> dict[str, Any] | None:
        """Read one entity's raw state dict only if it is currently offered under this turn's permissions."""
        if not any(d.entity_id == entity_id for d in self._offered(allow_locks, allow_people)):
            return None
        try:
            st = self._ha.state(entity_id)
        except Exception as exc:  # noqa: BLE001 - unreadable state falls back to defaults without failing the turn
            log.warning("home state read failed: %s", type(exc).__name__)
            return None
        return st if isinstance(st, dict) else None

    def find(self, text: str, *, last: Iterable[str] = (), allow_locks: bool, allow_people: bool) -> list[Device]:
        """The devices ``text`` is about: those it names in full, else those of a kind it names with a word of their own name
        ("study light" for "Study Lamps"), else adjustable ones by a word of their name when it says a level, else, when it
        names none and reads as a follow-up, ``last`` (entity ids). None when ``run`` would refuse ``text`` on this turn, and none that this turn is not offered."""
        if self.screen_names is None or self._refusal(text, allow_locks=allow_locks, allow_people=allow_people) is not None:
            return []  # (never waits for Home Assistant: this is asked on every turn)
        # Sensors are left to Home Assistant's own agent: it knows which ones it may tell, and the states API gives them all.
        offered = [d for d in self._offered(allow_locks, allow_people) if d.domain != "scene" and d.domain not in _READ_ONLY_DOMAINS]
        words = _singular(text)
        own = {d: _singular(d.name) for d in offered}
        full = [d for d in offered if own[d] and own[d] <= words]
        if found := [d for d in full if not any(own[d] < own[other] for other in full)]:
            return found
        if found := [d for d in offered if d.domain in words and (own[d] | _singular(d.entity_id)) & words - {d.domain} - _STOP]:
            return found
        said = _tokens(text)
        number = any(t.isdigit() for t in said)
        if (number or _LEVELS & set(said)) and (found := [d for d in offered if d.can and own[d] & words - _STOP]):  # "make the office a bit dimmer"
            return found
        if not (number or _ASKS & set(said)) or not (_REFERS & set(said) or len(said) <= _FEW_WORDS):
            return []
        kept = set(last)
        return [d for d in offered if d.entity_id in kept and self.only_about(text, [d])]

    @staticmethod
    def only_about(text: str, devices: Iterable[Device], *, one_thing: bool = False) -> bool:
        """Whether every word of ``text`` is understood: a word of ``devices``, of a plain request, or a level. "At nine", "when I leave" and
        "and the shade" are not. ``one_thing``: nor may it join several."""
        known = _ASKS | _REFERS | _PLAIN
        if one_thing:
            known -= _SEVERAL
        ours = {w for d in devices for w in (*_singular(d.name), *_singular(d.domain))}
        text = _ASIDE.sub(" ", text)
        if _A_TIME.search(text):
            return False
        return all(t in known or t.isdigit() or t.removesuffix("s") in ours for t in _tokens(text))

    @staticmethod
    def negated(text: str) -> bool:
        """"Don't turn it off": about the device, but nothing to do for whoever reads only the rest."""
        return _NEGATED.search(text) is not None

    def read(self, devices: Iterable[Device]) -> list[str]:
        """What each of ``devices`` is doing now, a sentence each, from the states API. Nothing when there are too many
        or none answers in time; one that does not is named as unread. ``devices`` come from ``find``, which screens them."""
        devices = list(devices)
        if len(devices) > MAX_READ:
            return []
        asked = [(d, self._readers.submit(self._ha.state, d.entity_id)) for d in devices]
        wait([f for _, f in asked], timeout=READ_WITHIN_S)
        out, unread = [], []
        for d, f in asked:
            if not f.done():
                f.cancel()
                log.warning("home state read timed out")
                unread.append(d.name)
            elif (e := f.exception()) is not None:
                log.warning("home state read failed: %s status=%s", type(e).__name__, getattr(e, "status", None))
                unread.append(d.name)
            elif said := state_sentence(d, f.result()):
                out.append(said)
            else:
                unread.append(d.name)
        return [*out, f"{_spoken(unread)} could not be read"] if out and unread else out

    def offered_names(self, *, allow_locks: bool, allow_people: bool = True) -> list[tuple[str, str]]:
        """The ``(friendly_name, domain)`` pairs this turn may be told about."""
        with self._lock:
            names = list(self.names)
        about_people = frozenset() if allow_people else self._person_sensors()
        return [(n, d) for n, d in names if (allow_locks or d not in LOCK_DOMAINS)
                and (allow_people or d not in RESTRICTED_READ_DOMAINS) and not (d == "sensor" and n in about_people)]

    def target_screening_names(self, *, allow_locks: bool, allow_people: bool = True) -> list[tuple[str, str]]:
        """Offered names plus local-only ``__blocked__`` entries for restricted/screened devices.

        Restricted lock/cover/people devices are never returned with their real domain (so no target picker
        can offer them), yet keeping their names under ``"__blocked__"`` ensures lowering ``allow_locks`` or
        ``allow_people`` never weakens local collision or blocked-target checks.
        """
        with self._lock:
            names = list(self.names)
            screen = None if self.screen_names is None else list(self.screen_names)
        if not allow_locks and screen is None:
            return []
        out: list[tuple[str, str]] = []
        offered = set(self.offered_names(allow_locks=allow_locks, allow_people=allow_people))
        for n, d in names:
            if (n, d) in offered:
                out.append((n, d))
            else:
                out.append((n, "__blocked__"))
        if screen:
            for n, _d in screen:
                out.append((n, "__blocked__"))
        return out

    def schema(self, *, allow_locks: bool, allow_people: bool = True) -> dict[str, Any]:
        """Tool schema for this turn. When ``allow_locks`` is False, lock and cover names are omitted."""
        can = {(d.name, d.domain): f" ({', '.join(d.can)})" for d in self._offered(allow_locks, allow_people) if d.can}
        return home_schema("; ".join(n + can.get((n, d), "") for n, d in self.offered_names(allow_locks=allow_locks, allow_people=allow_people)))

    def about_locks(self, request: str) -> bool:
        """Whether ``request`` would be refused to a turn without the right to locks and covers. Over-refuses, see the class."""
        return self._is_lock_or_cover_request(request)

    def _is_lock_or_cover_request(self, request: str) -> bool:
        raw_tokens = set(_tokens(_ALARM_CLOCK.sub(" ", request)))
        if raw_tokens & (LOCK_WORDS | _ALARM_WORDS):
            return True
        req_words = raw_tokens - _STOP
        if not req_words:
            return False
        said = req_words - {"switch"}  # like "turn", a verb that _STOP does not have
        with self._lock:
            names = list(self.names) + [(n, d) for n, d in self.screen_names or () if d in LOCK_DOMAINS]
        for name, domain in names:
            if domain not in LOCK_DOMAINS:
                continue
            name_words = set(_tokens(name)) - _STOP
            if name_words and name_words <= req_words and (said <= name_words or not name_words <= _SAID_OF_ANYTHING.get(domain, frozenset())):
                return True
        scored = []
        for name, domain in names:
            name_words = set(_tokens(name)) - _STOP
            if not said <= name_words:
                name_words -= _SAID_OF_ANYTHING.get(domain, frozenset())
            scored.append((len(req_words & name_words), domain))
        if scored:
            best = max(s for s, _ in scored)
            if best > 0:
                top_domains = {d for s, d in scored if s == best}
                if top_domains <= set(LOCK_DOMAINS):
                    return True
        return False

    @staticmethod
    def _only_asks(request: str, found: list[Device]) -> list[Device]:
        """``found`` when ``request`` begins as a question, or says nothing but which device it means; else none."""
        said = _tokens(request)
        named = _singular("the light brightness").union(*({d.domain} | _singular(d.name) | _singular(d.entity_id) for d in found))
        return found if said and "and" not in said and (said[0] in _QUESTION or _singular(request) <= named) else []

    def _refusal(self, request: str, *, allow_locks: bool, allow_people: bool) -> Failed | None:
        """Why this turn may not put ``request`` to the home, None when it may."""
        if not (allow_locks and allow_people) and self.screen_names is None:
            self.refresh()  # the start-up attempt may have run while Home Assistant was still booting
            if self.screen_names is None:
                return REFUSED_UNSCREENED
        if not allow_locks and self._is_lock_or_cover_request(request):
            return REFUSED_LOCKS
        if not allow_people and self._is_people_request(request):
            return REFUSED_PEOPLE
        return None

    def run(
        self,
        args: dict[str, Any],
        *,
        allow_locks: bool,
        allow_people: bool = True,
        retry_on_miss: bool = True,
    ) -> str:
        """Send one request to Home Assistant's built-in conversation agent. Never raises; never logs request text."""
        request = args.get("request") if isinstance(args, dict) else None
        if not isinstance(request, str) or not request.strip():
            return Malformed("error: missing argument(s) ['request']")
        request = request.strip()[:500]
        name = self._named(request)
        if (refused := self._refusal(request, allow_locks=allow_locks, allow_people=allow_people)) is not None:
            return refused
        if about := self._only_asks(request, self.find(request, allow_locks=allow_locks, allow_people=allow_people)):
            if now := self.read(about):
                return Looked(f"done: right now {'; '.join(now)}. Nothing was changed.")
        try:
            out = self._ha.converse(request)
            if not allow_locks and (bypassed := _restricted_target_count(out)) > 0:
                log.warning("home_lock_bypass count=%d", bypassed)
                return RESTRICTED_AFFECTED
            if retry_on_miss and not out["ok"] and out.get("code") in _MISSES:
                with self._lock:
                    candidates = [n for n, d in self.names if allow_locks or d not in LOCK_DOMAINS]
                if (closest := closest_name(request, candidates)) is not None:
                    again = rewrite_with_name(request, closest)
                    if again != request:  # one retry, with the target named as HA knows it
                        if (refused := self._refusal(again, allow_locks=allow_locks, allow_people=allow_people)) is not None:
                            return refused
                        out = self._ha.converse(again)
                        name = self._named(again) if out["ok"] else name
                        if not allow_locks and (bypassed := _restricted_target_count(out)) > 0:
                            log.warning("home_lock_bypass count=%d", bypassed)
                            return RESTRICTED_AFFECTED
            targets = [t for t in out.get("targets") or [] if isinstance(t, str)]
            if not allow_people and any(t.split(".", 1)[0] in RESTRICTED_READ_DOMAINS for t in targets):
                return Failed(REFUSED_PEOPLE, REFUSED_PEOPLE.said)  # the reply is about something this turn may not read; it was sent
        except Exception as e:  # noqa: BLE001 - reported to the model; type only (the request may be household content)
            if isinstance(e, TimeoutError) or getattr(e, "unsure", False):
                return Unsure("error: Home Assistant took too long to answer, so it is not known whether that happened",
                              UNANSWERED, among="I didn't hear back about {n} of those", name=name, named=name and f"I didn't hear back about {name}")
            return Failed(f"error: Home Assistant did not answer: {type(e).__name__}", name=name, named=name and f"that didn't work for {name}")
        said = f"{'done' if out['ok'] else 'failed'}: {out['speech']}".strip()
        if not out["ok"]:
            named = name and f"that didn't work for {name}"
            if out.get("code") in _MISSES:
                if now := self.read(self.find(request, allow_locks=allow_locks, allow_people=allow_people)):  # it is there: only the words were not understood
                    return Untried(f"failed: that was not understood, so nothing was changed. Right now {'; '.join(now)}.", "the home didn't understand that",
                                   among="the home didn't understand {n} of those", name=name, named=named)
                return Untried(said, "I didn't find that", among="I didn't find {n} of those", name=name, named=named)
            return Failed(said, name=name, named=named)
        if left := out.get("failed"):  # it did only a part, or none of it
            offered = {n for n, _ in self.offered_names(allow_locks=allow_locks, allow_people=allow_people)}
            which, rest = _spoken(left) if offered.issuperset(left) else "", ", but the rest did" if targets else ""
            return (Partly if targets else Failed)(f"failed: {which or 'something'} didn't change{rest}. {out['speech']}", f"{'part of ' if targets else ''}that didn't change{rest}",
                                                   name=which, named=which and f"{which} didn't change{rest}")
        return Changed(said, name=name, named=name and f"{name} did change") if out.get("changed") else Looked(said)
