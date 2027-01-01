"""State snapshots, history, screening, matching, and request formatting for ``light_skill``."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from onmysayso_tools.form import OPEN_FORM_TTL_S, FormKey
from onmysayso_tools.ha import Device
from onmysayso_tools.home import LOCK_WORDS, PEOPLE_WORDS, say_name
from onmysayso_tools.skill_spec import NONE_OPTION

MAX_HISTORY_ENTRIES = 256
MAX_ASK_CANDIDATES = 3
DEFAULT_BRIGHTNESS_ON_PCT = 50
DEFAULT_KELVIN = 3000
MIN_KELVIN = 2000
MAX_KELVIN = 6500
_LIGHT_DOMAINS: frozenset[str] = frozenset({"light"})
_LIGHT_NOUNS: frozenset[str] = frozenset({
    "light", "lamp", "spot", "spotlight", "chandelier", "sconce",
})
_NON_LIGHT_NOUNS: frozenset[str] = frozenset({
    "fan", "tv", "television", "plug", "socket", "outlet", "heater", "speaker", "thermostat",
    "vacuum", "kettle", "oven", "microwave", "dishwasher", "washer", "dryer",
})
EXTRA_LIGHT_NOUNS: frozenset[str] = _LIGHT_NOUNS | frozenset({"strip", "bulb"})
_GENERIC_LIGHT_NOUNS: frozenset[str] = frozenset({"light", "lamp", "bulb"})
LIGHT_NOUN_RE: str = "(?:" + "|".join(
    f"{n}s?" for n in sorted(EXTRA_LIGHT_NOUNS, key=len, reverse=True)
) + ")"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def _singular_word(word: str) -> str:
    return word.removesuffix("s") if len(word) > 2 else word


def _word_stems(text: str) -> frozenset[str]:
    """Apostrophe-split and singularized tokens so possessive/plural restricted words never bypass screening."""
    raw = re.findall(r"[a-z0-9]+", text.lower().replace("\u2019", "'"))
    return frozenset(raw) | frozenset(_singular_word(w) for w in raw)


def _norm_name(text: str) -> str:
    return " ".join(_tokens(text))


def _singular_set(text: str) -> frozenset[str]:
    return frozenset(_singular_word(t) for t in _tokens(text))


def _request_target_name(name: str) -> str:
    """Device-name phrase sent to ``home_assistant``, keeping light nouns verbatim."""
    cleaned = " ".join(name.strip().split())
    if _singular_set(cleaned) & _LIGHT_NOUNS:
        return cleaned
    return f"{cleaned} light"


def _request_collides_with_non_light(
    name: str,
    non_light_norms: frozenset[str],
    non_light_sets: frozenset[frozenset[str]],
) -> bool:
    req_name = _request_target_name(name)
    req_norm = _norm_name(req_name)
    req_set = _singular_set(req_name)
    return req_norm in non_light_norms or any(req_set <= nl_set for nl_set in non_light_sets)


def _partition_offered(
    offered: Sequence[tuple[str, str]],
) -> tuple[
    dict[str, str],
    frozenset[str],
    frozenset[frozenset[str]],
    frozenset[str],
    frozenset[frozenset[str]],
    frozenset[frozenset[str]],
    frozenset[frozenset[str]],
    frozenset[frozenset[str]],
    frozenset[str],
]:
    """Partition offered ``(name, domain)`` pairs into safe unique lights and blocked names.

    Strictly ``domain == "light"``, never duplicated, never colliding with a non-light device
    (including after appending ``"light"``), never ``"none"``, and never containing lock/people words.
    """
    non_light_norms: set[str] = set()
    non_light_sets: set[frozenset[str]] = set()
    blocked_light_content_sets: set[frozenset[str]] = set()
    light_collision_content_sets: set[frozenset[str]] = set()
    light_norm_counts: dict[str, int] = {}
    light_set_counts: dict[frozenset[str], int] = {}
    raw_lights: list[str] = []

    for name, domain in offered:
        norm = _norm_name(name)
        sset = _singular_set(name)
        if not norm or not sset:
            continue
        if domain in _LIGHT_DOMAINS:
            raw_lights.append(name)
            light_norm_counts[norm] = light_norm_counts.get(norm, 0) + 1
            light_set_counts[sset] = light_set_counts.get(sset, 0) + 1
        else:
            non_light_norms.add(norm)
            non_light_sets.add(sset)
            if sset & _LIGHT_NOUNS:
                content = sset - _LIGHT_NOUNS
                if content:
                    blocked_light_content_sets.add(content)

    frozen_nl_norms = frozenset(non_light_norms)
    frozen_nl_sets = frozenset(non_light_sets)
    blocked_norms: set[str] = set(non_light_norms)
    blocked_sets: set[frozenset[str]] = set(non_light_sets)
    options: dict[str, str] = {}

    def _block_light(norm: str, sset: frozenset[str], *, add_content: bool = True) -> None:
        blocked_norms.add(norm)
        blocked_sets.add(sset)
        if add_content:
            content = sset - _LIGHT_NOUNS
            if content:
                blocked_light_content_sets.add(content)

    for name in raw_lights:
        norm = _norm_name(name)
        sset = _singular_set(name)
        if norm == NONE_OPTION:
            _block_light(norm, sset)
            continue
        if light_norm_counts.get(norm, 0) > 1 or light_set_counts.get(sset, 0) > 1:
            _block_light(norm, sset)
            continue
        if norm in non_light_norms or sset in non_light_sets:
            _block_light(norm, sset)
            continue
        req_name = _request_target_name(name)
        req_norm = _norm_name(req_name)
        req_set = _singular_set(req_name)
        if _request_collides_with_non_light(name, frozen_nl_norms, frozen_nl_sets):
            _block_light(norm, sset)
            continue
        if (req_norm != norm and light_norm_counts.get(req_norm, 0) > 0) or (
            req_set != sset and light_set_counts.get(req_set, 0) > 0
        ):
            _block_light(norm, sset, add_content=False)
            content = sset - _LIGHT_NOUNS
            if content:
                light_collision_content_sets.add(content)
            continue
        if (set(_tokens(name)) | _word_stems(name)) & (LOCK_WORDS | PEOPLE_WORDS):
            _block_light(norm, sset)
            continue
        cleaned = " ".join(name.strip().split())
        options[cleaned] = cleaned
    eligible_sets = frozenset(_singular_set(name) for name in options)
    eligible_norms = frozenset(_norm_name(name) for name in options)
    return (
        options,
        frozenset(blocked_norms),
        frozenset(blocked_sets),
        frozen_nl_norms,
        frozen_nl_sets,
        eligible_sets,
        frozenset(blocked_light_content_sets),
        frozenset(light_collision_content_sets),
        eligible_norms,
    )


def _target_is_blocked(
    raw_target: str,
    spoken_noun: str | None,
    blocked_norms: frozenset[str],
    blocked_sets: frozenset[frozenset[str]],
    non_light_sets: frozenset[frozenset[str]],
    light_sets: frozenset[frozenset[str]],
    blocked_light_content_sets: frozenset[frozenset[str]] = frozenset(),
    light_collision_content_sets: frozenset[frozenset[str]] = frozenset(),
    eligible_norms: frozenset[str] = frozenset(),
) -> bool:
    norm_target = _norm_name(raw_target)
    target_set = _singular_set(raw_target)
    if norm_target in blocked_norms or target_set in blocked_sets:
        return True
    target_content = target_set - _LIGHT_NOUNS
    if target_content and any(target_content <= b_set for b_set in blocked_light_content_sets):
        return True
    if (
        target_content
        and norm_target not in eligible_norms
        and any(target_content <= c_set for c_set in light_collision_content_sets)
    ):
        return True
    if spoken_noun is not None:
        spoken_set = target_set | {_singular_word(spoken_noun.lower())}
        if any(spoken_set <= b_set for b_set in blocked_sets):
            return True
    else:
        for b_set in blocked_sets:
            if target_set <= b_set:
                # A bare room/light name (e.g. "hall") is not a non-light device (e.g. "Hall Fan")
                # unless the non-light noun was said; light/switch/lock/duplicate collisions still block.
                if (
                    any(target_set <= l_set for l_set in light_sets)
                    and b_set in non_light_sets
                    and bool(b_set & _NON_LIGHT_NOUNS)
                    and not bool(target_set & _NON_LIGHT_NOUNS)
                ):
                    continue
                return True
        matches_light = any(target_set <= l_set for l_set in light_sets)
        if not matches_light and (
            any(target_set <= nl_set for nl_set in non_light_sets)
            or bool(target_set & _NON_LIGHT_NOUNS)
        ):
            return True
    return False


def is_target_blocked(raw_target: str, offered: Sequence[tuple[str, str]], *, spoken_noun: str | None = None) -> bool:
    """True when ``raw_target`` matches a blocked, restricted, duplicate, or colliding name in ``offered``."""
    _, b_norms, b_sets, _, nl_sets, e_sets, b_lc, lc_c, e_norms = _partition_offered(offered)
    return _target_is_blocked(raw_target, spoken_noun, b_norms, b_sets, nl_sets, e_sets, b_lc, lc_c, e_norms)


@dataclass(frozen=True)
class LightSnapshot:
    """State of one light read before a change, so ``undo that`` can restore it."""

    name: str
    entity_id: str
    is_on: bool | None
    brightness_pct: int | None = None
    color_temp_kelvin: int | None = None
    rgb_color: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class LightHistoryEntry:
    """Recent light turn stored per ``FormKey(device, person)`` for 60s follow-ups."""

    action: str
    targets: tuple[str, ...]
    percent: int | None = None
    step: int | None = None
    colour: str | None = None
    before: tuple[LightSnapshot, ...] = ()
    expires_at: float = 0.0
    changes: int = 0  # the count of changing turns when this was done, see ``FormStore.changes``
    undoable: bool = True  # False once something else was changed or set: "undo that" means that then


class LightHistory:
    """Bounded thread-safe store of recent light actions keyed by ``FormKey(device, person)``."""

    def __init__(
        self,
        *,
        ttl_s: float = OPEN_FORM_TTL_S,
        max_entries: int = MAX_HISTORY_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[FormKey, LightHistoryEntry] = OrderedDict()

    def get(self, key: FormKey) -> LightHistoryEntry | None:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return entry

    def put(self, key: FormKey, entry: LightHistoryEntry) -> None:
        stored = LightHistoryEntry(
            action=entry.action,
            targets=entry.targets,
            percent=entry.percent,
            step=entry.step,
            colour=entry.colour,
            before=entry.before,
            expires_at=self._clock() + self._ttl_s,
            changes=entry.changes,
            undoable=entry.undoable,
        )
        with self._lock:
            self._entries[key] = stored
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def amend(self, key: FormKey, **fields: Any) -> None:
        """Change stamps on the stored entry without extending its time limit."""
        with self._lock:
            if (entry := self._entries.get(key)) is not None:
                self._entries[key] = replace(entry, **fields)

    def clear(self, key: FormKey) -> None:
        with self._lock:
            self._entries.pop(key, None)


@dataclass(frozen=True)
class ScreenedLights:
    """Result of screening a turn's offered devices through ``_partition_offered``."""

    by_clean: dict[str, Device]
    safe_options: dict[str, str]
    blocked_norms: frozenset[str]
    blocked_sets: frozenset[frozenset[str]]
    non_light_sets: frozenset[frozenset[str]]
    eligible_sets: frozenset[frozenset[str]]
    blocked_light_content_sets: frozenset[frozenset[str]]
    light_collision_content_sets: frozenset[frozenset[str]]
    eligible_norms: frozenset[str]


def device_room(dev: Device, device_rooms: Mapping[str, str]) -> str | None:
    raw = device_rooms.get(dev.entity_id)
    if isinstance(raw, str) and raw.strip():
        return _norm_name(raw)
    return None


def safe_lights_for_turn(
    devices: tuple[Device, ...],
    screening_names: tuple[tuple[str, str], ...],
    *,
    allowed_rooms: frozenset[str] | None = None,
    device_rooms: Mapping[str, str] = (),  # type: ignore[assignment]
) -> ScreenedLights:
    """Screen devices through ``_partition_offered`` and apply optional ``allowed_rooms``."""
    rooms = device_rooms if isinstance(device_rooms, Mapping) else {}
    (
        options,
        blocked_norms,
        blocked_sets,
        _nl_norms,
        non_light_sets,
        eligible_sets,
        blocked_light_content_sets,
        light_collision_content_sets,
        eligible_norms,
    ) = _partition_offered(screening_names)

    by_clean: dict[str, Device] = {}
    room_blocked_norms: set[str] = set()
    room_blocked_sets: set[frozenset[str]] = set()
    allowed_norm = {_norm_name(r) for r in allowed_rooms} if allowed_rooms is not None else None
    for dev in devices:
        if dev.domain != "light":
            continue
        cleaned = " ".join(dev.name.strip().split())
        if cleaned not in options:
            continue
        if allowed_norm is not None:
            room = device_room(dev, rooms)
            if room is None or room not in allowed_norm:
                room_blocked_norms.add(_norm_name(cleaned))
                room_blocked_sets.add(_singular_set(cleaned))
                continue
        by_clean[cleaned] = dev

    return ScreenedLights(
        by_clean=by_clean,
        safe_options={name: name for name in by_clean},
        blocked_norms=blocked_norms | frozenset(room_blocked_norms),
        blocked_sets=blocked_sets | frozenset(room_blocked_sets),
        non_light_sets=non_light_sets,
        eligible_sets=eligible_sets,
        blocked_light_content_sets=blocked_light_content_sets,
        light_collision_content_sets=light_collision_content_sets,
        eligible_norms=eligible_norms,
    )


def resolve_exact_code_target(
    phrase: str,
    screened: ScreenedLights,
    device_rooms: Mapping[str, str],
    *,
    allow_bare_room: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Resolve one code-shape target phrase strictly by exact light name or exact room name.

    Returns ``("exact", (name,))``, ``("room", (names...))``, ``("ambiguous", (names...))``,
    ``("non_light", ())``, ``("blocked", ())``, or ``("missing", ())``.
    """
    norm_phrase = _norm_name(phrase)
    if not norm_phrase:
        return "missing", ()
    phrase_sing = _singular_set(norm_phrase)
    spoken_noun = "light" if (phrase_sing & EXTRA_LIGHT_NOUNS) else None
    if _target_is_blocked(
        norm_phrase,
        spoken_noun,
        screened.blocked_norms,
        screened.blocked_sets,
        screened.non_light_sets,
        screened.eligible_sets,
        screened.blocked_light_content_sets,
        screened.light_collision_content_sets,
        screened.eligible_norms,
    ):
        return ("non_light", ()) if (phrase_sing & _NON_LIGHT_NOUNS) else ("blocked", ())

    by_clean = screened.by_clean
    exact = [name for name in by_clean if _norm_name(name) == norm_phrase]
    if len(exact) == 1:
        return "exact", (exact[0],)
    parts = norm_phrase.split()
    if len(parts) >= 2 and parts[-1] in ("light", "lamp", "lights"):
        base = " ".join(parts[:-1])
        exact_base = [name for name in by_clean if _norm_name(name) == base]
        if len(exact_base) == 1:
            return "exact", (exact_base[0],)
    if len(parts) >= 2 and parts[-1] == "lights":
        room_part = " ".join(parts[:-1])
        if room_part != "room":
            room_hits = tuple(
                name for name, dev in by_clean.items()
                if device_room(dev, device_rooms) in (room_part, f"{room_part} room")
            )
            if room_hits:
                return "room", room_hits
    if len(parts) >= 2 and parts[-1].endswith("s") and (noun_sing := _singular_word(parts[-1])) in EXTRA_LIGHT_NOUNS:
        room_part = " ".join(parts[:-1])
        if room_part != "room":
            in_room = tuple(
                name for name, dev in by_clean.items()
                if device_room(dev, device_rooms) in (room_part, f"{room_part} room")
            )
            if in_room:
                noun_hits = tuple(name for name in in_room if noun_sing in _singular_set(name))
                return ("room", noun_hits) if noun_hits else ("missing", ())
    if len(parts) >= 2 and parts[-1] in ("light", "lamp"):
        room_part = " ".join(parts[:-1])
        if room_part != "room":
            room_hits = tuple(
                name for name, dev in by_clean.items()
                if device_room(dev, device_rooms) in (room_part, f"{room_part} room")
            )
            if len(room_hits) == 1:
                return "exact", room_hits
            if len(room_hits) > 1:
                return "ambiguous", room_hits
    if allow_bare_room and norm_phrase != "room":
        room_hits = tuple(
            name for name, dev in by_clean.items()
            if device_room(dev, device_rooms) in (norm_phrase, f"{norm_phrase} room")
        )
        if len(room_hits) == 1:
            return "exact", room_hits
        if len(room_hits) > 1:
            return "ambiguous", room_hits
    return "missing", ()


def match_target_phrase(
    phrase: str,
    screened: ScreenedLights,
    device_rooms: Mapping[str, str],
    *,
    is_room: bool,
    spoken_noun: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve one spoken target phrase against safe lights.

    Returns ``("exact", (name,))``, ``("room", (names...))``, ``("ambiguous", (names...))``,
    ``("blocked", ())``, or ``("missing", ())``.
    """
    norm_phrase = _norm_name(phrase)
    if _target_is_blocked(
        phrase,
        spoken_noun,
        screened.blocked_norms,
        screened.blocked_sets,
        screened.non_light_sets,
        screened.eligible_sets,
        screened.blocked_light_content_sets,
        screened.light_collision_content_sets,
        screened.eligible_norms,
    ):
        return "blocked", ()

    by_clean = screened.by_clean
    room_matches = [
        name for name, dev in by_clean.items()
        if norm_phrase and norm_phrase != "room"
        and device_room(dev, device_rooms) in (norm_phrase, f"{norm_phrase} room")
    ]
    if is_room and room_matches:
        return "room", tuple(room_matches)

    exact = [
        name for name in by_clean
        if _norm_name(name) == norm_phrase
        or (spoken_noun is not None and _norm_name(name) == _norm_name(f"{phrase} {spoken_noun}"))
    ]
    if len(exact) == 1:
        return "exact", (exact[0],)
    if len(exact) > 1:
        return "ambiguous", tuple(exact)

    phrase_content = _singular_set(phrase) - EXTRA_LIGHT_NOUNS - {"room"}
    if not phrase_content:
        distinctive = _singular_set(phrase) - _GENERIC_LIGHT_NOUNS - {"room"}
        if distinctive:
            by_noun = [name for name in by_clean if distinctive <= _singular_set(name)]
            if len(by_noun) == 1:
                return "exact", (by_noun[0],)
            if len(by_noun) > 1:
                return "ambiguous", tuple(by_noun)
        return "missing", ()

    partial = [
        name for name in by_clean
        if phrase_content <= (_singular_set(name) - EXTRA_LIGHT_NOUNS)
    ]
    if len(partial) == 1:
        return "exact", (partial[0],)
    if len(partial) > 1:
        return "ambiguous", tuple(partial)
    if room_matches:
        return "room", tuple(room_matches)
    return "missing", ()


_GROUNDING_STOP: frozenset[str] = frozenset({
    "the", "a", "an", "my", "our", "in", "on", "of", "at", "to", "for", "room",
})


def _light_match_profile(
    name: str,
    dev: Device,
    spoken_tokens: frozenset[str],
    device_rooms: Mapping[str, str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(content_name, hit_content, hit_name_content, hit_full_name)`` for ``name``."""
    full_name = _singular_set(name) - _GROUNDING_STOP
    content_name = full_name - _LIGHT_NOUNS
    room = device_room(dev, device_rooms)
    room_words = (_singular_set(room) - _GROUNDING_STOP - _LIGHT_NOUNS) if room else frozenset()
    hit_name_content = content_name & spoken_tokens
    hit_room = room_words & spoken_tokens
    hit_content = hit_name_content | hit_room
    hit_full_name = full_name & spoken_tokens
    return content_name, hit_content, hit_name_content, hit_full_name


def _beats_candidate(
    cand_prof: tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]],
    other_prof: tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]],
) -> int:
    """Compare two light profiles: >0 if cand beats other, 0 if tied, <0 if other beats cand.

    Only uses generic light nouns (``lamp`` vs ``light``) to break a tie when both lights have the
    exact same non-noun content words (e.g. ``Office Lamp`` vs ``Office Lights``) or when neither
    light matched any content/room word.
    """
    c_content_name, c_hit_content, c_hit_name_content, c_hit_full = cand_prof
    o_content_name, o_hit_content, o_hit_name_content, o_hit_full = other_prof
    c_main = (len(c_hit_content), len(c_hit_name_content))
    o_main = (len(o_hit_content), len(o_hit_name_content))
    if c_main != o_main:
        return 1 if c_main > o_main else -1
    if c_content_name == o_content_name or (len(c_hit_content) == 0 and len(o_hit_content) == 0):
        if len(c_hit_full) != len(o_hit_full):
            return 1 if len(c_hit_full) > len(o_hit_full) else -1
    return 0


def _utterance_names_blocked(
    spoken_tokens: frozenset[str],
    picked_names: Sequence[str],
    screened: ScreenedLights,
) -> bool:
    """True when ``spoken_tokens`` names a blocked, restricted, or non-light device."""
    picked_content_hits = [
        (_singular_set(n) - _GROUNDING_STOP - _LIGHT_NOUNS) & spoken_tokens
        for n in picked_names
    ]
    picked_full_hits = [
        (_singular_set(n) - _GROUNDING_STOP) & spoken_tokens
        for n in picked_names
    ]
    for b_set in screened.blocked_sets:
        if not b_set or not (b_set <= spoken_tokens):
            continue
        if b_set & _NON_LIGHT_NOUNS:
            return True
        # Allow a bare blocked name only when the picked safe light strictly matched more words.
        if any(b_set < p_full for p_full in picked_full_hits) and not (b_set & _LIGHT_NOUNS):
            continue
        return True
    for b_content in screened.blocked_light_content_sets:
        if not b_content or not (b_content <= spoken_tokens):
            continue
        # Strictly more specific safe light content match (e.g. blocked "Kitchen Light" vs safe "Kitchen Strip").
        if any(b_content < p_cont for p_cont in picked_content_hits):
            continue
        # Distinct safe light fixture noun explicitly said while blocked device's full name was not said
        # (e.g. safe "Office Lamp" vs blocked "Office Light" switch when user said "office lamp").
        if picked_full_hits and all(
            bool((p_full - b_content) & _LIGHT_NOUNS) for p_full in picked_full_hits
        ):
            continue
        return True
    return False


def matching_light_candidates(
    text: str,
    screened: ScreenedLights,
    device_rooms: Mapping[str, str],
    *,
    telling: bool = False,
) -> tuple[str, ...]:
    """Return the top-scoring safe lights whose telling words or room appear in ``text``.

    When none does and ``telling`` is False, matches only a distinctive fixture noun (e.g.
    ``chandelier``, ``spots``, ``strip``) — never generic ``light``/``lamp``/``bulb`` — so an
    unknown light like "bathroom light" never offers unrelated lights.
    """
    spoken_tokens = _singular_set(text)
    profiles = {
        name: _light_match_profile(name, dev, spoken_tokens, device_rooms)
        for name, dev in screened.by_clean.items()
    }
    has_content = any(bool(prof[1]) for prof in profiles.values())
    if has_content:
        scored = [(name, prof) for name, prof in profiles.items() if prof[1]]
    elif telling:
        return ()
    else:
        scored = [
            (name, prof) for name, prof in profiles.items()
            if prof[3] - _GENERIC_LIGHT_NOUNS
        ]
    if not scored:
        return ()
    winners: list[str] = []
    for name, prof in scored:
        if not any(_beats_candidate(other_prof, prof) > 0 for other_name, other_prof in scored if other_name != name):
            winners.append(name)
    return tuple(winners)


# Words that pick a light by where it is. When no offered light has such a word in its name or room, the person means a
# light we do not know, however well the rest fits: "the upstairs hall light" is not the "Hall Light".
_PLACE_WORDS: frozenset[str] = frozenset(_singular_word(w) for w in (
    "upstairs", "downstairs", "upper", "outside", "outdoor", "outdoors", "inside", "indoor", "indoors", "front", "rear",
    "left", "top", "bottom", "middle", "first", "second", "third", "other", "attic", "loft", "basement", "cellar",
    "guest", "neighbour", "neighbor",
))
# "The tall one", "that overhead thing": a description, or a reference to something said before.
_STAND_INS: frozenset[str] = frozenset({"one", "ones", "thing"})


def misfit_description(
    target_texts: Sequence[str], screened: ScreenedLights, device_rooms: Mapping[str, str],
) -> str:
    """Why the words said for a light fit none that is offered: ``described_target``, ``unknown_place``, or ``""``."""
    known: set[str] = set()
    for name, dev in screened.by_clean.items():
        known |= _singular_set(name) | _singular_set(device_room(dev, device_rooms) or "")
    said = frozenset().union(*(_singular_set(re.sub(r"\bsee\s+a\s+thing\b", " ", t, flags=re.IGNORECASE)) for t in target_texts))
    unknown = said - known - _GROUNDING_STOP
    if said & _STAND_INS and unknown - _STAND_INS:
        return "described_target"
    return "unknown_place" if unknown & _PLACE_WORDS else ""


_EXCLUSION_SPLIT_RE = re.compile(
    r"\b(?:except(?:\s+for)?|but(?:\s+not|\s+leave|\s+keep)?|apart\s+from|other\s+than|instead\s+of|rather\s+than)\b|,\s*not\b|\bnot\s+(?=(?:the|my|our|in)\b)",
    re.IGNORECASE,
)
_CORRECTION_WORD_RE = re.compile(r"\b(?:no|wait|actually|sorry|i\s+mean)\b", re.IGNORECASE)
_WHOLE_HOUSE_RE = re.compile(
    r"\b(?:(?:all(?:\s+of)?(?:\s+the|\s+my|\s+our)?|every(?:\s+single)?)\s+" + LIGHT_NOUN_RE
    + r"(?:\s+in\s+(?:the|my|our)\s+(?:house|home))?"
    + r"|everything|everywhere|whole\s+(?:house|home)|entire\s+(?:house|home))[.!?,;\s]*$",
    re.IGNORECASE,
)
_HERE_SCOPE_RE = re.compile(r"\b(?:in\s+here|this\s+room|right\s+here)\b", re.IGNORECASE)
_PLURAL_SCOPE_RE = re.compile(
    r"\b(?:lights|lamps|spots|spotlights|chandeliers|sconces|strips|bulbs|both|all|every|everything|everywhere)\b",
    re.IGNORECASE,
)


def _is_excluded_pick(
    picked: str, dev: Device, inc_tokens: frozenset[str], exc_tokens: frozenset[str], device_rooms: Mapping[str, str],
) -> bool:
    """True when ``picked`` is named in the excluded tail (after except/but/instead of) and not uniquely in the head."""
    content = _singular_set(picked) - _GROUNDING_STOP - _LIGHT_NOUNS
    room = device_room(dev, device_rooms)
    room_words = (_singular_set(room) - _GROUNDING_STOP - _LIGHT_NOUNS) if room else frozenset()
    own_words = content - room_words
    return bool(
        (own_words and (own_words & exc_tokens) and not (own_words & inc_tokens))
        or (content and (content <= exc_tokens) and not (content <= inc_tokens))
    )


def ground_picked_targets(
    text: str,
    picked_names: Sequence[str],
    screened: ScreenedLights,
    device_rooms: Mapping[str, str],
    *,
    room: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Validate decision-model target pick(s) using telling words, rooms, and exclusion guards."""
    if not picked_names or any(n not in screened.by_clean for n in picked_names):
        return "ungrounded", ()
    spoken_tokens = _singular_set(text)
    if _utterance_names_blocked(spoken_tokens, picked_names, screened):
        return "blocked", ()

    excl_m = _EXCLUSION_SPLIT_RE.search(text)
    has_exclusion = excl_m is not None
    inc_text, exc_text = (text[: excl_m.start()], text[excl_m.end() :]) if excl_m is not None else (text, "")
    inc_tokens, exc_tokens = _singular_set(inc_text), _singular_set(exc_text)
    has_correction = bool(_CORRECTION_WORD_RE.search(text))
    in_here_room = _norm_name(room) if (room and _HERE_SCOPE_RE.search(inc_text)) else None
    profiles = {
        n: _light_match_profile(n, d, inc_tokens if has_exclusion else spoken_tokens, device_rooms)
        for n, d in screened.by_clean.items()
    }
    any_content_hit = any(bool(prof[1]) for prof in profiles.values())
    inc_has_hit = any(bool(_light_match_profile(n, d, inc_tokens, device_rooms)[1]) for n, d in screened.by_clean.items())
    whole_house = not _HERE_SCOPE_RE.search(inc_text) and not inc_has_hit and bool(_WHOLE_HOUSE_RE.search(inc_text))
    picked_set = set(picked_names)
    scope_text_pre = inc_text
    if has_correction and (corr_ms := list(_CORRECTION_WORD_RE.finditer(inc_text))) and (tail := inc_text[corr_ms[-1].end() :].strip(" ,")):
        if any(_light_match_profile(n, d, _singular_set(tail), device_rooms)[1] for n, d in screened.by_clean.items()):
            scope_text_pre = tail
    plural_fixtures = {
        _singular_word(t) for t in _tokens(scope_text_pre)
        if t.endswith("s") and _singular_word(t) in EXTRA_LIGHT_NOUNS - {"light"}
    }
    scope_nouns = _singular_set(scope_text_pre) & EXTRA_LIGHT_NOUNS

    for picked in picked_names:
        dev = screened.by_clean[picked]
        if has_exclusion and _is_excluded_pick(picked, dev, inc_tokens, exc_tokens, device_rooms):
            return "ungrounded", ()
        if whole_house or (in_here_room is not None and device_room(dev, device_rooms) == in_here_room):
            continue
        p_prof = profiles[picked]
        if not p_prof[1] and not (p_prof[3] - _GENERIC_LIGHT_NOUNS):
            return "ungrounded", ()
        if plural_fixtures and not (_singular_set(picked) & scope_nouns):
            dev_room = device_room(dev, device_rooms)
            r_words = (_singular_set(dev_room) - _GROUNDING_STOP - _LIGHT_NOUNS) if dev_room else frozenset()
            if not (p_prof[2] - r_words):
                return "ungrounded", ()
        if not has_exclusion and not has_correction and len(picked_names) == 1:
            tied = [picked]
            for other_name, o_prof in profiles.items():
                if other_name in picked_set:
                    continue
                cmp = _beats_candidate(p_prof, o_prof)
                if cmp < 0:
                    return "ungrounded", ()
                if cmp == 0 and (o_prof[1] if any_content_hit else (o_prof[3] - _GENERIC_LIGHT_NOUNS)):
                    tied.append(other_name)
            if len(tied) > 1:
                return "ambiguous", tuple(tied)

    scope_text = inc_text
    if has_correction and (corr_ms := list(_CORRECTION_WORD_RE.finditer(inc_text))) and (tail := inc_text[corr_ms[-1].end() :].strip(" ,")):
        if any(_light_match_profile(n, d, _singular_set(tail), device_rooms)[1] for n, d in screened.by_clean.items()):
            scope_text = tail
    if len(picked_names) > 1 and not whole_house and in_here_room is None and not _PLURAL_SCOPE_RE.search(scope_text):
        for picked in picked_names:
            p_room = device_room(screened.by_clean[picked], device_rooms)
            if p_room and any(
                other != picked
                and device_room(screened.by_clean[other], device_rooms) == p_room
                and _beats_candidate(profiles[other], profiles[picked]) > 0
                for other in picked_names
            ):
                return "ungrounded", ()
        picked_rooms = {device_room(screened.by_clean[n], device_rooms) for n in picked_names}
        if (set(_tokens(scope_text)) & _GENERIC_LIGHT_NOUNS) and len(picked_rooms) == 1 and None not in picked_rooms:
            if len({_light_match_profile(n, screened.by_clean[n], _singular_set(scope_text), device_rooms)[1] for n in picked_names}) == 1:
                return "ambiguous", tuple(picked_names)

    if whole_house:
        expected = {
            n for n, d in screened.by_clean.items()
            if not (has_exclusion and _is_excluded_pick(n, d, inc_tokens, exc_tokens, device_rooms))
        }
        if picked_set != expected:
            return "ungrounded", ()

    return "ok", tuple(picked_names)


def snapshot_device(dev: Device, read_state: Callable[[str], Mapping[str, Any] | None] | None) -> LightSnapshot:
    """Capture a light's current state dict for later ``undo that`` restoration."""
    st = read_state(dev.entity_id) if read_state is not None else None
    if not isinstance(st, Mapping):
        return LightSnapshot(name=dev.name, entity_id=dev.entity_id, is_on=None)
    raw_state = st.get("state")
    is_on = True if raw_state == "on" else (False if raw_state == "off" else None)
    raw_attrs = st.get("attributes")
    attrs: Mapping[str, Any] = raw_attrs if isinstance(raw_attrs, Mapping) else {}
    raw_bri = attrs.get("brightness")
    bri_pct = round(raw_bri / 2.55) if isinstance(raw_bri, (int, float)) and not isinstance(raw_bri, bool) else None
    raw_kelvin = attrs.get("color_temp_kelvin")
    if isinstance(raw_kelvin, (int, float)) and not isinstance(raw_kelvin, bool):
        kelvin: int | None = round(raw_kelvin)
    else:
        raw_mired = attrs.get("color_temp")
        kelvin = (
            round(1_000_000 / raw_mired)
            if isinstance(raw_mired, (int, float)) and not isinstance(raw_mired, bool) and raw_mired > 0
            else None
        )
    raw_rgb = attrs.get("rgb_color")
    rgb: tuple[int, int, int] | None = None
    if (
        isinstance(raw_rgb, (list, tuple))
        and len(raw_rgb) == 3
        and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in raw_rgb)
    ):
        rgb = (int(raw_rgb[0]), int(raw_rgb[1]), int(raw_rgb[2]))
    return LightSnapshot(
        name=dev.name,
        entity_id=dev.entity_id,
        is_on=is_on,
        brightness_pct=bri_pct,
        color_temp_kelvin=kelvin,
        rgb_color=rgb,
    )


def format_name_list(names: list[str] | tuple[str, ...]) -> str:
    spoken = [say_name(n) for n in names]
    if not spoken:
        return ""
    if len(spoken) == 1:
        return f"the {spoken[0]}"
    if len(spoken) == 2:
        return f"the {spoken[0]} and the {spoken[1]}"
    return ", ".join(f"the {s}" for s in spoken[:-1]) + f", and the {spoken[-1]}"


def format_question(candidates: tuple[str, ...]) -> str:
    shown = candidates[:MAX_ASK_CANDIDATES]
    if len(shown) == 2:
        return f"Did you mean the {say_name(shown[0])} or the {say_name(shown[1])}?"
    return f"Did you mean {', '.join('the ' + say_name(c) for c in shown[:-1])}, or the {say_name(shown[-1])}?"


def build_ha_request(
    action: str,
    target_name: str,
    *,
    percent: int | None = None,
    step: int | None = None,
    colour: str | None = None,
    snap: LightSnapshot | None = None,
) -> str:
    """Build a strictly code-generated ``home_assistant`` request string (never model text)."""
    safe_target = _request_target_name(target_name)
    if action == "on":
        return f"turn on the {safe_target}"
    if action == "off":
        return f"turn off the {safe_target}"
    if action == "brightness":
        pct = max(0, min(100, int(percent if percent is not None else DEFAULT_BRIGHTNESS_ON_PCT)))
        return f"turn off the {safe_target}" if pct == 0 else f"set the {safe_target} brightness to {pct} percent"
    if action in ("brighter", "dimmer"):
        from onmysayso_tools.light_parser import LIGHT_ACTIONS

        delta = max(1, min(100, int(step if step is not None else LIGHT_ACTIONS[action].default_step)))
        default_base = (
            0 if action == "brighter" and snap is not None and snap.is_on is False else DEFAULT_BRIGHTNESS_ON_PCT
        )
        base = snap.brightness_pct if snap is not None and snap.brightness_pct is not None else default_base
        target_pct = max(1, min(100, base + delta if action == "brighter" else base - delta))
        return f"set the {safe_target} brightness to {target_pct} percent"
    if action in ("warmer", "cooler"):
        from onmysayso_tools.light_parser import LIGHT_ACTIONS

        delta = max(100, min(2000, int(step if step is not None else LIGHT_ACTIONS[action].default_step)))
        base_k = snap.color_temp_kelvin if snap is not None and snap.color_temp_kelvin is not None else DEFAULT_KELVIN
        target_k = max(MIN_KELVIN, min(MAX_KELVIN, base_k - delta if action == "warmer" else base_k + delta))
        return f"set the {safe_target} color temperature to {target_k} kelvin"
    if action == "colour":
        return f"set the {safe_target} to {colour or 'white'}"
    raise ValueError(f"unsupported light action {action!r}")


def build_restore_request(snap: LightSnapshot) -> str | None:
    safe_target = _request_target_name(snap.name)
    if snap.is_on is False:
        return f"turn off the {safe_target}"
    if snap.is_on is not True:
        return None
    if snap.brightness_pct is not None and snap.color_temp_kelvin is None and snap.rgb_color is None:
        return f"set the {safe_target} brightness to {max(1, min(100, snap.brightness_pct))} percent"
    parts = [f"turn on the {safe_target}"]
    if snap.brightness_pct is not None:
        parts.append(f"at {max(1, min(100, snap.brightness_pct))} percent brightness")
    if snap.color_temp_kelvin is not None:
        parts.append(f"and {max(MIN_KELVIN, min(MAX_KELVIN, snap.color_temp_kelvin))} kelvin")
    elif snap.rgb_color is not None:
        r, g, b = snap.rgb_color
        parts.append(f"rgb {r} {g} {b}")
    return " ".join(parts)


def describe_action_done(action: str, names: list[str], *, percent: int | None, colour: str | None) -> str:
    who = format_name_list(names)
    if action == "brightness" and percent is not None:
        return f"Set {who} to {percent} percent."
    if action == "colour" and colour:
        return f"Set {who} to {colour}."
    templates = {
        "on": f"Turned on {who}.",
        "off": f"Turned off {who}.",
        "brighter": f"Brightened {who}.",
        "dimmer": f"Dimmed {who}.",
        "warmer": f"Made {who} warmer.",
        "cooler": f"Made {who} cooler.",
    }
    return templates.get(action, f"Updated {who}.")


def unsupported_phrase(action: str, names: list[str]) -> str:
    from onmysayso_tools.light_parser import LIGHT_ACTIONS

    cap_name = LIGHT_ACTIONS[action].needs_cap or action
    who = format_name_list(names)
    verb = "don't" if len(names) > 1 else "doesn't"
    return f"{who[0].upper()}{who[1:]} {verb} support {cap_name}."
