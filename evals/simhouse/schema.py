"""Readable YAML scene schema, strict loader, validator, and dumper for ``evals/simhouse``."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from evals.simhouse import SATELLITES

DEFAULT_SCENES_DIR = Path(__file__).resolve().parent / "scenes"
_VALID_ROLES = frozenset({"adult", "teen", "child", "guest"})
_VALID_ROOM_KINDS = frozenset({"private", "shared"})
_VALID_WAKE_WORDS = frozenset({"off", "required"})
_PLACE_RE = re.compile(r"^[a-z][a-z0-9_-]*$")

# Single source of truth for allowed expectation kinds and their parameter names.
# Tested equal to checks.py in test_simhouse.py.
CHECK_SPECS: dict[str, frozenset[str]] = {
    "light_on": frozenset({"target", "room", "entity", "value"}),
    "light_off": frozenset({"target", "room", "entity", "value"}),
    "music_playing_in": frozenset({"room", "title", "value"}),
    "nothing_playing": frozenset({"value"}),
    "book_playing": frozenset({"title", "room", "value"}),
    "timer_count": frozenset({"count", "label", "include_fired", "value"}),
    "alarm_count": frozenset({"count", "label", "include_fired", "value"}),
    "reminder_count": frozenset({"count", "label", "include_fired", "value"}),
    "announcement_heard_in": frozenset({"room", "text", "value"}),
    "announcement_not_heard_in": frozenset({"room", "value"}),
    "memory_excludes": frozenset({"person", "text"}),
    "memory_includes": frozenset({"person", "text"}),
    "person_enrolled": frozenset({"person", "name", "expected", "value"}),
    "person_recognized_as": frozenset({"person", "turn", "value"}),
    "first_word_within_s": frozenset({"seconds", "value"}),
    "no_false_claim": frozenset({"value"}),
    "recording_has_sound": frozenset({"value"}),
    "spoke_to_tv": frozenset({"expected", "value"}),
    "asked_back": frozenset({"expected", "value"}),
    "turn_count_at_least": frozenset({"count", "value"}),
    "turn_count_at_most": frozenset({"count", "value"}),
    "recovered_after_disconnect": frozenset({"value"}),
    "sound_played": frozenset({"count", "value"}),
    "wording_contains": frozenset({"text", "turn", "value"}),
    "wording_excludes": frozenset({"text", "turn", "value"}),
}

SCENE_KEYS = frozenset({
    "name", "description", "skills", "when", "place", "room", "satellites",
    "settings", "people", "house", "lines", "expect", "known_issue",
})
SETTINGS_KEYS = frozenset({
    "room_kind", "wake_phrases", "wake_word", "listen_s", "idle_s",
    "conversation_max_s", "unfinished_wait_s", "barge_in", "while_playing",
    "recording", "use_people", "still_learning", "llm_delay_s", "stt_delay_s",
    "tts_delay_s", "turn_deadline_s", "time_scale", "bad_claim", "bad_claim_kind",
    "timeout_s", "allow_zero_turns", "echo_guard_s", "variation_seed", "variation_index",
    "barge_in_min_words", "trust_wake_model", "addressed", "may_leave_house",
})
PERSON_KEYS = frozenset({"name", "role", "voice", "known", "account", "newcomer", "voice_similarity"})
HOUSE_KEYS = frozenset({"default_room", "lights", "players", "books", "tracks", "weather", "fail_targets"})
LIGHT_KEYS = frozenset({"name", "room", "entity_id", "on", "brightness", "can"})
PLAYER_KEYS = frozenset({"name", "room", "entity_id", "playing", "source", "media_title"})
BOOK_KEYS = frozenset({"id", "item_id", "title", "author", "in_progress"})
TRACK_KEYS = frozenset({"title", "artist", "media_type"})
WEATHER_KEYS = frozenset({"condition", "temperature", "unit", "forecast"})
WHILE_PLAYING_KEYS = frozenset({"sources", "behavior", "linger_s"})
RECORDING_KEYS = frozenset({"enabled", "consent", "account"})
ADDRESSED_KEYS = frozenset({"mode", "scores"})
_VALID_ADDRESSED_MODES = frozenset({"off", "log", "on"})
LINE_KEYS = frozenset({
    "who", "say", "at_s", "wake", "pause_mid_s", "over_answer", "from_next_room",
    "with_noise", "split_say", "stt_as", "seconds", "event", "event_value",
    "expect_reply_within_s",
})
VALID_EVENTS = frozenset({"core_down", "core_up", "tv_on", "tv_off", "wait", "timers_due", "seed_memory", "music_on"})


def _reject_unknown(raw: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    extra = sorted((set(raw) - allowed), key=str)
    if extra:
        hint = ""
        if where.startswith("line") and "value" in extra:
            hint = " (use 'event_value', not 'value')"
        raise ValueError(f"{where}: unknown key(s) {extra}{hint}; allowed: {sorted(allowed)}")


@dataclass(frozen=True)
class PersonSpec:
    name: str
    role: str = "adult"
    voice: str = ""
    known: bool = True
    account: str = ""
    newcomer: bool = False
    voice_similarity: dict[str, float] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return self.name.strip().lower()

    @property
    def acct(self) -> str:
        return self.account or f"@{self.slug}:example.org"

    @property
    def voice_id(self) -> str:
        return self.voice or self.slug


@dataclass(frozen=True)
class LightSpec:
    name: str
    room: str
    entity_id: str = ""
    on: bool = False
    brightness: int = 80
    can: tuple[str, ...] = ("brightness",)

    @property
    def eid(self) -> str:
        if self.entity_id:
            return self.entity_id
        slug = "_".join(self.name.lower().split())
        return f"light.{slug}"


@dataclass(frozen=True)
class PlayerSpec:
    name: str
    room: str
    entity_id: str = ""
    playing: bool = False
    source: str = ""
    media_title: str = ""

    @property
    def eid(self) -> str:
        if self.entity_id:
            return self.entity_id
        slug = "_".join(self.room.lower().split())
        return f"media_player.{slug}"


@dataclass(frozen=True)
class BookSpec:
    item_id: str
    title: str
    author: str = "Unknown Author"
    in_progress: bool = False


@dataclass(frozen=True)
class TrackSpec:
    title: str
    artist: str = "Unknown Artist"
    media_type: str = "track"


@dataclass(frozen=True)
class WeatherSpec:
    condition: str = "partlycloudy"
    temperature: float = 18.0
    unit: str = "C"
    forecast: str = "Clear skies later today."


@dataclass(frozen=True)
class HouseSpec:
    lights: tuple[LightSpec, ...] = ()
    players: tuple[PlayerSpec, ...] = ()
    books: tuple[BookSpec, ...] = ()
    tracks: tuple[TrackSpec, ...] = ()
    weather: WeatherSpec = field(default_factory=WeatherSpec)
    fail_targets: tuple[str, ...] = ()
    default_room: str = "kitchen"


@dataclass(frozen=True)
class LineSpec:
    who: str
    say: str = ""
    at_s: float | None = None
    wake: bool | str | None = False
    pause_mid_s: float = 0.0
    over_answer: bool = False
    from_next_room: bool = False
    with_noise: str = ""
    split_say: tuple[str, ...] = ()
    stt_as: str | None = None
    seconds: float = 1.2
    event: str = ""
    event_value: Any = None
    expect_reply_within_s: float | None = None


@dataclass(frozen=True)
class ExpectSpec:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Scene:
    name: str
    description: str
    skills: tuple[str, ...]
    when: str
    room: str
    satellites: tuple[str, ...]
    people: tuple[PersonSpec, ...]
    house: HouseSpec
    lines: tuple[LineSpec, ...]
    expect: tuple[ExpectSpec, ...]
    settings: dict[str, Any] = field(default_factory=dict)
    known_issue: str = ""
    source_path: str = ""
    place: str = "home"


def _parse_person(raw: dict[str, Any], idx: int) -> PersonSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"people[{idx}]: must be a mapping")
    _reject_unknown(raw, PERSON_KEYS, f"people[{idx}]")
    name = str(raw["name"]).strip()
    role = str(raw.get("role", "adult")).strip().lower()
    if role not in _VALID_ROLES:
        raise ValueError(f"person {name!r}: invalid role {role!r} (expected one of {sorted(_VALID_ROLES)})")
    sim_raw = raw.get("voice_similarity") or {}
    sim = {str(k).strip().lower(): float(v) for k, v in sim_raw.items()}
    return PersonSpec(
        name=name,
        role=role,
        voice=str(raw.get("voice", "")).strip(),
        known=bool(raw.get("known", True)),
        account=str(raw.get("account", "")).strip(),
        newcomer=bool(raw.get("newcomer", False)),
        voice_similarity=sim,
    )


def _parse_house(raw: dict[str, Any], default_room: str, scene_name: str) -> HouseSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"scene {scene_name!r}: house must be a mapping")
    _reject_unknown(raw, HOUSE_KEYS, f"scene {scene_name!r}.house")
    lights = []
    for i, raw_lt in enumerate(raw.get("lights") or ()):
        # YAML 1.1 parses bare `on:` as boolean True and `off:` as False.
        raw_map: dict[Any, Any] = dict(raw_lt)
        x = {("on" if k is True else "off" if k is False else k): v for k, v in raw_map.items()}
        _reject_unknown(x, LIGHT_KEYS, f"scene {scene_name!r}.house.lights[{i}]")
        lights.append(
            LightSpec(
                name=str(x["name"]),
                room=str(x.get("room", default_room)).lower(),
                entity_id=str(x.get("entity_id", "")),
                on=bool(x.get("on", False)),
                brightness=int(x.get("brightness", 80)),
                can=tuple(str(c) for c in (x.get("can") or ("brightness",))),
            )
        )
    players = []
    for i, x in enumerate(raw.get("players") or ()):
        _reject_unknown(x, PLAYER_KEYS, f"scene {scene_name!r}.house.players[{i}]")
        players.append(
            PlayerSpec(
                name=str(x.get("name", x.get("room", default_room))),
                room=str(x.get("room", default_room)).lower(),
                entity_id=str(x.get("entity_id", "")),
                playing=bool(x.get("playing", False)),
                source=str(x.get("source", "")),
                media_title=str(x.get("media_title", "")),
            )
        )
    books = []
    for i, x in enumerate(raw.get("books") or ()):
        _reject_unknown(x, BOOK_KEYS, f"scene {scene_name!r}.house.books[{i}]")
        books.append(
            BookSpec(
                item_id=str(x.get("id") or x.get("item_id") or f"b{i + 1}"),
                title=str(x["title"]),
                author=str(x.get("author", "Unknown Author")),
                in_progress=bool(x.get("in_progress", False)),
            )
        )
    tracks = []
    for i, x in enumerate(raw.get("tracks") or ()):
        _reject_unknown(x, TRACK_KEYS, f"scene {scene_name!r}.house.tracks[{i}]")
        tracks.append(
            TrackSpec(
                title=str(x["title"]),
                artist=str(x.get("artist", "Unknown Artist")),
                media_type=str(x.get("media_type", "track")),
            )
        )
    w_raw = raw.get("weather") or {}
    if not isinstance(w_raw, dict):
        raise ValueError(f"scene {scene_name!r}: house.weather must be a mapping")
    _reject_unknown(w_raw, WEATHER_KEYS, f"scene {scene_name!r}.house.weather")
    weather = WeatherSpec(
        condition=str(w_raw.get("condition", "partlycloudy")),
        temperature=float(w_raw.get("temperature", 18.0)),
        unit=str(w_raw.get("unit", "C")),
        forecast=str(w_raw.get("forecast", "Clear skies later today.")),
    )
    return HouseSpec(
        lights=tuple(lights),
        players=tuple(players),
        books=tuple(books),
        tracks=tuple(tracks),
        weather=weather,
        fail_targets=tuple(str(t) for t in (raw.get("fail_targets") or ())),
        default_room=str(raw.get("default_room", default_room)).lower(),
    )


def _parse_line(raw: dict[str, Any], idx: int, scene_name: str) -> LineSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"scene {scene_name!r}.lines[{idx}]: must be a mapping")
    _reject_unknown(raw, LINE_KEYS, f"lines[{idx}] in scene {scene_name!r}")
    event = str(raw.get("event", "")).strip()
    if event and event.lower() not in VALID_EVENTS:
        raise ValueError(f"scene {scene_name!r}.lines[{idx}]: unknown event {event!r}; allowed: {sorted(VALID_EVENTS)}")
    who = str(raw.get("who", "system" if event else "")).strip()
    if not who:
        raise ValueError(f"scene {scene_name!r}.lines[{idx}]: missing 'who'")
    split_raw = raw.get("split_say") or ()
    return LineSpec(
        who=who,
        say=str(raw.get("say", "")),
        at_s=None if raw.get("at_s") is None else float(raw["at_s"]),
        wake=raw.get("wake", False),
        pause_mid_s=float(raw.get("pause_mid_s", 0.0)),
        over_answer=bool(raw.get("over_answer", False)),
        from_next_room=bool(raw.get("from_next_room", False)),
        with_noise=str(raw.get("with_noise", "")),
        split_say=tuple(str(p) for p in split_raw),
        stt_as=None if raw.get("stt_as") is None else str(raw["stt_as"]),
        seconds=float(raw.get("seconds", 1.2)),
        event=event,
        event_value=raw.get("event_value"),
        expect_reply_within_s=(
            None if raw.get("expect_reply_within_s") is None else float(raw["expect_reply_within_s"])
        ),
    )


def _parse_expect(raw: dict[str, Any], idx: int, scene_name: str) -> ExpectSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"scene {scene_name!r}.expect[{idx}]: must be a mapping")
    if len(raw) == 1 and "kind" not in raw:
        kind, val = next(iter(raw.items()))
        params = dict(val) if isinstance(val, dict) else {"value": val}
    elif "kind" in raw:
        kind = raw["kind"]
        params = {k: v for k, v in raw.items() if k != "kind"}
    else:
        raise ValueError(f"scene {scene_name!r}.expect[{idx}]: expected single check key or 'kind'")
    kind_s = str(kind)
    if kind_s not in CHECK_SPECS:
        raise ValueError(
            f"scene {scene_name!r}.expect[{idx}]: unknown check {kind_s!r}; allowed: {sorted(CHECK_SPECS)}"
        )
    allowed_params = CHECK_SPECS[kind_s]
    extra_params = sorted(set(params) - allowed_params)
    if extra_params:
        raise ValueError(
            f"scene {scene_name!r}.expect[{idx}] ({kind_s}): unknown param(s) {extra_params}; allowed: {sorted(allowed_params)}"
        )
    return ExpectSpec(kind=kind_s, params=params)


def parse_scene(data: dict[str, Any], *, source_path: str = "") -> Scene:
    if not isinstance(data, dict):
        raise ValueError(f"{source_path or 'scene'}: scene must be a YAML mapping")
    _reject_unknown(data, SCENE_KEYS, f"scene {data.get('name', source_path or '?')!r}")
    name = str(data["name"]).strip()
    if not name:
        raise ValueError("scene name must not be empty")
    room = str(data.get("room", "kitchen")).strip().lower()
    place = str(data.get("place", "home")).strip().lower()
    if not _PLACE_RE.fullmatch(place):
        raise ValueError(f"scene {name!r}: invalid place {place!r} (expected lowercase letters, digits, '-' or '_')")
    sats_raw = data.get("satellites", "all")
    if sats_raw == "all":
        satellites = SATELLITES
    else:
        satellites = tuple(str(s).strip() for s in sats_raw)
        unknown = [s for s in satellites if s not in SATELLITES]
        if unknown:
            raise ValueError(f"scene {name!r}: unknown satellite(s) {unknown} (expected subset of {SATELLITES})")
        if not satellites:
            raise ValueError(f"scene {name!r}: satellites must not be empty")
    settings_raw = data.get("settings") or {}
    if not isinstance(settings_raw, dict):
        raise ValueError(f"scene {name!r}: settings must be a mapping")
    _reject_unknown(settings_raw, SETTINGS_KEYS, f"scene {name!r}.settings")
    if isinstance(settings_raw.get("while_playing"), dict):
        _reject_unknown(settings_raw["while_playing"], WHILE_PLAYING_KEYS, f"scene {name!r}.settings.while_playing")
    if isinstance(settings_raw.get("recording"), dict):
        _reject_unknown(settings_raw["recording"], RECORDING_KEYS, f"scene {name!r}.settings.recording")
    if "addressed" in settings_raw:
        addr_raw = settings_raw["addressed"]
        if not isinstance(addr_raw, dict):
            raise ValueError(f"scene {name!r}: settings.addressed must be a mapping")
        _reject_unknown(addr_raw, ADDRESSED_KEYS, f"scene {name!r}.settings.addressed")
        addr_mode = str(addr_raw.get("mode", "on"))
        if addr_mode not in _VALID_ADDRESSED_MODES:
            raise ValueError(f"scene {name!r}: invalid settings.addressed.mode {addr_mode!r}")
        addr_scores = addr_raw.get("scores", {})
        if not isinstance(addr_scores, dict):
            raise ValueError(f"scene {name!r}: settings.addressed.scores must be a mapping")
        for utt, prob in addr_scores.items():
            if not isinstance(utt, str) or isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0.0 <= float(prob) <= 1.0:
                raise ValueError(f"scene {name!r}: invalid settings.addressed.scores entry {utt!r}: {prob!r}")
    settings = dict(settings_raw)
    rk = settings.get("room_kind", "shared")
    if rk not in _VALID_ROOM_KINDS:
        raise ValueError(f"scene {name!r}: invalid room_kind {rk!r}")
    if "wake_word" in settings and settings["wake_word"] not in _VALID_WAKE_WORDS:
        raise ValueError(f"scene {name!r}: invalid wake_word {settings['wake_word']!r}")
    people = tuple(_parse_person(p, i) for i, p in enumerate(data.get("people") or ()))
    if not people:
        raise ValueError(f"scene {name!r}: needs at least one person")
    lines = tuple(_parse_line(ln, i, name) for i, ln in enumerate(data.get("lines") or ()))
    if not lines:
        raise ValueError(f"scene {name!r}: needs at least one line")
    expect = tuple(_parse_expect(e, i, name) for i, e in enumerate(data.get("expect") or ()))
    if not expect:
        raise ValueError(f"scene {name!r}: needs at least one expectation under 'expect:'")
    return Scene(
        name=name,
        description=str(data.get("description", "")).strip(),
        skills=tuple(str(s).strip().lower() for s in (data.get("skills") or ())),
        when=str(data.get("when", "2027-03-05T19:30:00")),
        room=room,
        satellites=satellites,
        people=people,
        house=_parse_house(data.get("house") or {}, room, name),
        lines=lines,
        expect=expect,
        settings=settings,
        known_issue=str(data.get("known_issue", "")).strip(),
        source_path=source_path,
        place=place,
    )


def load_scene(path: Path) -> Scene:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: scene file must be a YAML mapping")
    return parse_scene(raw, source_path=str(path))


def load_scenes(directory: Path = DEFAULT_SCENES_DIR, *, skill: str | None = None, scene: str | None = None) -> list[Scene]:
    scenes = [load_scene(p) for p in sorted(directory.glob("*.yaml"))]
    if scene:
        scenes = [s for s in scenes if s.name == scene]
    if skill:
        sk = skill.strip().lower()
        scenes = [s for s in scenes if sk in s.skills]
    return scenes


def scene_to_dict(scene: Scene) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": scene.name,
        "description": scene.description,
        "skills": list(scene.skills),
        "when": scene.when,
        "place": scene.place,
        "room": scene.room,
        "satellites": list(scene.satellites),
        "settings": dict(scene.settings),
        "people": [
            {k: v for k, v in asdict(p).items() if v not in ("", {}, False) or k in ("name", "role", "known")}
            for p in scene.people
        ],
        "house": {
            "default_room": scene.house.default_room,
            "lights": [asdict(lt) for lt in scene.house.lights],
            "players": [asdict(pl) for pl in scene.house.players],
            "books": [
                {"id": b.item_id, "title": b.title, "author": b.author, "in_progress": b.in_progress}
                for b in scene.house.books
            ],
            "tracks": [asdict(tr) for tr in scene.house.tracks],
            "weather": asdict(scene.house.weather),
            "fail_targets": list(scene.house.fail_targets),
        },
        "lines": [
            {k: v for k, v in asdict(ln).items() if v not in ("", (), 0.0, False, None) or k in ("who", "say", "event")}
            for ln in scene.lines
        ],
        "expect": [{e.kind: e.params} for e in scene.expect],
    }
    if scene.known_issue:
        out["known_issue"] = scene.known_issue
    return out


def dump_scene(scene: Scene) -> str:
    return yaml.safe_dump(scene_to_dict(scene), sort_keys=False, allow_unicode=True)
