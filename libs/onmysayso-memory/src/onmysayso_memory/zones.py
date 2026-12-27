"""Memory zones: config loader, deterministic zone router, per-zone runtimes, and strict cross-zone isolation.

Each zone owns its own storage, local cache, ``PeopleMemory``, ``ContextFetcher``, and ``TurnWriter``.
``cross_zone_read`` is parsed for schema forward-compatibility and rejected if non-empty.
Person-private facts are never allowed on remote (Azure / Honcho) zones.
"""

from __future__ import annotations

import importlib
import datetime
import logging
import re
import sys
import threading
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from onmysayso_memory.memory import Event, LogMemory, MemoryStore, NoMemory, Viewer, _phrase_re
from onmysayso_memory.people import (
    GUEST_PERSON,
    ContextFetcher,
    NullPeopleMemory,
    PeopleMemory,
    PeopleStore,
    PersonId,
    Roster,
    StoragePeopleMemory,
    TurnWriter,
)
from onmysayso_memory.storage import (
    ScanEntries,
    EncryptedStorage,
    EventStorage,
    LocalSQLiteStorage,
    MemoryStorage,
    _query_tokens,
)
from onmysayso_memory.storage_crypto import AesGcmCipher, Cipher, validate_key_env_name

log = logging.getLogger("onmysayso_memory")

_ZONE_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_ENGINES = ("log", "honcho", "none")
_LOCATIONS = ("local", "azure_blob", "memory")
_ENCRYPTIONS = ("none", "aes-gcm")


SCAN_ALL = 100_000


def _str_list(sec: Mapping[str, Any], key: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    val = sec.get(key)
    if val is None:
        return ()
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"{key} must be a list of non-empty strings, got {val!r}")
    out = tuple(x.strip() for x in val)
    if not allow_empty and not out:
        raise ValueError(f"{key} must not be empty")
    return out


# --------------------------------------------------------------------------------------------- config dataclasses

@dataclass(frozen=True)
class TimeWindow:
    days: tuple[str, ...]
    start: tuple[int, int]
    end: tuple[int, int]
    tz: str

    def matches(self, now: datetime.datetime) -> bool:
        local = now.astimezone(ZoneInfo(self.tz))
        day = _DAYS[local.weekday()]
        cur = (local.hour, local.minute)
        if self.start <= self.end:
            return day in self.days and self.start <= cur < self.end
        prev_day = _DAYS[(local.weekday() - 1) % 7]
        return (day in self.days and cur >= self.start) or (prev_day in self.days and cur < self.end)


@dataclass(frozen=True)
class ZoneLocation:
    kind: str
    path: str = ""
    account_url: str = ""
    container: str = ""
    prefix: str = ""
    local_cache_path: str = ""
    encryption: str = "none"
    key_env: str = ""


@dataclass(frozen=True)
class ZoneConfig:
    name: str
    engine: str = "log"
    retention_days: int = 0
    readers: tuple[str, ...] = ()
    cross_zone_read: tuple[str, ...] = ()
    allow_person_private: bool = True
    location: ZoneLocation = field(default_factory=lambda: ZoneLocation(kind="memory"))
    honcho: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_remote(self) -> bool:
        return self.location.kind == "azure_blob" or self.engine == "honcho"

    def allows_reader(self, person: PersonId | None, roster: Roster) -> bool:
        """True iff ``person`` is a known roster person authorized to read/write this zone."""
        if person is None or person == GUEST_PERSON:
            return False
        if roster.known(person) is None:
            return False
        if "*" in self.readers:
            return True
        return str(person) in self.readers


@dataclass(frozen=True)
class RoutingRule:
    zone: str
    phrase: tuple[str, ...] = ()
    exit_phrase: tuple[str, ...] = ()
    ttl_minutes: float = 60.0
    matrix_accounts: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    rooms: tuple[str, ...] = ()
    time_window: TimeWindow | None = None


@dataclass(frozen=True)
class ZonesConfig:
    default_zone: str
    zones: Mapping[str, ZoneConfig]
    rules: tuple[RoutingRule, ...] = ()
    seed_file: str | None = None


@dataclass(frozen=True)
class TurnContext:
    device: str = ""
    room: str = ""
    matrix_account: str | None = None
    utterance: str = ""
    now: datetime.datetime | float | None = None
    session_id: str = ""
    person: PersonId | None = None


# --------------------------------------------------------------------------------------------- TOML parser & validation

def _parse_hhmm(raw: Any, label: str) -> tuple[int, int]:
    if not isinstance(raw, str) or not (m := _HHMM.fullmatch(raw.strip())):
        raise ValueError(f"time_window.{label} must be HH:MM (00:00..23:59), got {raw!r}")
    return int(m[1]), int(m[2])


def _parse_time_window(raw: Any) -> TimeWindow:
    if not isinstance(raw, Mapping):
        raise ValueError("time_window must be a table")
    days = _str_list(raw, "days", allow_empty=False)
    for d in days:
        if d not in _DAYS:
            raise ValueError(f"unknown time_window day {d!r}; choose from {_DAYS}")
    start = _parse_hhmm(raw.get("start"), "start")
    end = _parse_hhmm(raw.get("end"), "end")
    tz = str(raw.get("tz") or "").strip()
    if not tz:
        raise ValueError("time_window.tz must be a valid IANA timezone")
    try:
        ZoneInfo(tz)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown timezone {tz!r}") from exc
    return TimeWindow(days=days, start=start, end=end, tz=tz)


def _parse_location(raw: Any, *, engine: str) -> ZoneLocation:
    if raw is None:
        if engine == "none":
            return ZoneLocation(kind="memory")
        raise ValueError(f"zone with engine {engine!r} requires a [zones.<name>.location] table")
    if not isinstance(raw, Mapping):
        raise ValueError("zone location must be a table")
    if "key" in raw:
        raise ValueError("raw encryption 'key' must never appear in config; use 'key_env'")
    kind = str(raw.get("kind") or "").strip().lower()
    if kind not in _LOCATIONS:
        raise ValueError(f"unknown location.kind {kind!r}; choose from {_LOCATIONS}")
    encryption = str(raw.get("encryption") or "none").strip().lower()
    if encryption not in _ENCRYPTIONS:
        raise ValueError(f"unknown location.encryption {encryption!r}; choose from {_ENCRYPTIONS}")
    key_env = str(raw.get("key_env") or "").strip()
    if encryption == "aes-gcm":
        validate_key_env_name(key_env)
    elif key_env:
        validate_key_env_name(key_env)

    if kind == "azure_blob":
        from onmysayso_memory.storage_azure import validate_azure_location
        validate_azure_location(raw)
        return ZoneLocation(
            kind="azure_blob",
            account_url=str(raw["account_url"]).strip(),
            container=str(raw["container"]).strip(),
            prefix=str(raw.get("prefix") or "").strip(),
            local_cache_path=str(raw.get("local_cache_path") or "").strip(),
            encryption=encryption,
            key_env=key_env,
        )
    if kind == "local":
        path = str(raw.get("path") or "").strip()
        if not path:
            raise ValueError("local zone location requires a non-empty 'path'")
        return ZoneLocation(kind="local", path=path, encryption=encryption, key_env=key_env)
    return ZoneLocation(kind="memory", encryption=encryption, key_env=key_env)


def _parse_zone(name: str, sec: Any) -> ZoneConfig:
    if not _ZONE_NAME.fullmatch(name):
        raise ValueError(f"invalid zone name {name!r}: use lowercase letters, digits, '-' or '_'")
    if not isinstance(sec, Mapping):
        raise ValueError(f"[zones.{name}] must be a table")
    engine = str(sec.get("engine") or "log").strip().lower()
    if engine not in _ENGINES:
        raise ValueError(f"zone {name!r}: unknown engine {engine!r}; choose from {_ENGINES}")
    retention_days = int(sec.get("retention_days", 0))
    if retention_days != 0:
        # Nothing deletes old events yet: accepting a number would promise a deletion that never happens.
        raise ValueError(f"zone {name!r}: retention_days is not implemented; set it to 0")
    readers = _str_list(sec, "readers")
    if engine == "honcho" and str((sec.get("location") or {}).get("encryption") or "none").strip().lower() != "none":
        raise ValueError(f"zone {name!r}: the honcho engine does not encrypt its local log; remove location.encryption")
    cross_zone_read = _str_list(sec, "cross_zone_read")
    if cross_zone_read:
        raise ValueError(f"zone {name!r}: cross_zone_read is not supported yet")
    location = _parse_location(sec.get("location"), engine=engine)
    is_remote = location.kind == "azure_blob" or engine == "honcho"
    if "allow_person_private" in sec:
        allow_person_private = bool(sec["allow_person_private"])
    else:
        allow_person_private = not is_remote
    if is_remote and allow_person_private:
        raise ValueError(f"zone {name!r}: allow_person_private=true is not allowed on a remote/azure zone")
    honcho = dict(sec.get("honcho") or {})
    return ZoneConfig(
        name=name,
        engine=engine,
        retention_days=retention_days,
        readers=readers,
        cross_zone_read=cross_zone_read,
        allow_person_private=allow_person_private,
        location=location,
        honcho=honcho,
    )


def _parse_rule(raw: Any, known_zones: Mapping[str, ZoneConfig]) -> RoutingRule:
    if not isinstance(raw, Mapping):
        raise ValueError("each [[rules]] entry must be a table")
    zone = str(raw.get("zone") or "").strip()
    if zone not in known_zones:
        raise ValueError(f"routing rule references unknown zone {zone!r}")
    phrase = _str_list(raw, "phrase")
    exit_phrase = _str_list(raw, "exit_phrase")
    ttl_minutes = float(raw.get("ttl_minutes", 60.0))
    if ttl_minutes <= 0:
        raise ValueError("rule ttl_minutes must be > 0")
    matrix_accounts = _str_list(raw, "matrix_accounts")
    devices = _str_list(raw, "devices")
    rooms = _str_list(raw, "rooms")
    tw = _parse_time_window(raw["time_window"]) if "time_window" in raw and raw["time_window"] is not None else None
    if not (phrase or exit_phrase or matrix_accounts or devices or rooms or tw is not None):
        raise ValueError(f"routing rule for zone {zone!r} has no matching criteria")
    return RoutingRule(
        zone=zone,
        phrase=phrase,
        exit_phrase=exit_phrase,
        ttl_minutes=ttl_minutes,
        matrix_accounts=matrix_accounts,
        devices=devices,
        rooms=rooms,
        time_window=tw,
    )


def parse_zones_config(cfg: Mapping[str, Any]) -> ZonesConfig:
    """Parse and strictly validate a zones config dictionary (fail early at load time)."""
    raw_zones = cfg.get("zones")
    if not isinstance(raw_zones, Mapping) or not raw_zones:
        raise ValueError("zones config requires a non-empty [zones] table")
    zones = {str(name): _parse_zone(str(name), sec) for name, sec in raw_zones.items()}
    default_zone = str(cfg.get("default_zone") or "").strip()
    if default_zone not in zones:
        raise ValueError(f"default_zone {default_zone!r} must name a configured zone")
    raw_rules = cfg.get("rules") or []
    if not isinstance(raw_rules, list):
        raise ValueError("rules must be a list of tables")
    rules = tuple(_parse_rule(r, zones) for r in raw_rules)
    seed_file_raw = cfg.get("seed_file")
    seed_file = str(seed_file_raw).strip() if seed_file_raw else None
    return ZonesConfig(default_zone=default_zone, zones=zones, rules=rules, seed_file=seed_file)


def load_zones_config(path: Path | str) -> ZonesConfig:
    """Load and validate a zones TOML file."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"zones config file {str(p)!r} does not exist")
    return parse_zones_config(tomllib.loads(p.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------------- router

class ZoneRouter:
    """Deterministic zone selector with strict precedence, fewest-readers conflict resolution, and phrase TTL."""

    def __init__(
        self,
        config: ZonesConfig,
        *,
        device_rooms: Mapping[str, str] | None = None,
        clock: Callable[[], datetime.datetime | float] | None = None,
    ) -> None:
        self.config = config
        self._device_rooms = {k.strip(): v.strip() for k, v in (device_rooms or {}).items()}
        self._clock = clock or (lambda: datetime.datetime.now(datetime.UTC))
        self._lock = threading.Lock()
        self._overrides: dict[str, tuple[str, float]] = {}  # session_key -> (zone_name, expires_ts)

    def _now_dt(self, override: datetime.datetime | float | None) -> datetime.datetime:
        val = self._clock() if override is None else override
        if isinstance(val, (int, float)):
            return datetime.datetime.fromtimestamp(float(val), tz=datetime.UTC)
        if val.tzinfo is None:
            return val.replace(tzinfo=datetime.UTC)
        return val

    def _reader_rank(self, zone_name: str) -> tuple[int, str]:
        z = self.config.zones[zone_name]
        count = sys.maxsize if "*" in z.readers else len(set(z.readers))
        return (count, zone_name)

    def _pick(self, candidates: list[str]) -> str:
        return min(dict.fromkeys(candidates), key=self._reader_rank)

    def clear_override(self, session_id: str = "") -> None:
        skey = (session_id or "").strip()
        if not skey:
            return
        with self._lock:
            self._overrides.pop(skey, None)

    def select(self, ctx: TurnContext) -> str:
        """Select the zone name for ``ctx`` using precedence:
        phrase override > matrix account > device > room(+time window) > time window alone > default_zone.
        """
        now_dt = self._now_dt(ctx.now)
        now_ts = now_dt.timestamp()
        skey = (ctx.session_id or "").strip()
        utterance = ctx.utterance or ""

        # Tier 1: exit phrases and phrase overrides (highest precedence)
        if utterance:
            for rule in self.config.rules:
                rx_exit = _phrase_re(rule.exit_phrase)
                if rx_exit is not None and rx_exit.search(utterance):
                    if skey:
                        with self._lock:
                            self._overrides.pop(skey, None)
                    return self.config.default_zone
                if rule.zone == self.config.default_zone and rule.phrase:
                    rx_def = _phrase_re(rule.phrase)
                    if rx_def is not None and rx_def.search(utterance):
                        if skey:
                            with self._lock:
                                self._overrides.pop(skey, None)
                        return self.config.default_zone

            phrase_hits: list[RoutingRule] = []
            for rule in self.config.rules:
                if rule.phrase and rule.zone != self.config.default_zone:
                    rx = _phrase_re(rule.phrase)
                    if rx is not None and rx.search(utterance):
                        phrase_hits.append(rule)
            if phrase_hits:
                winner = self._pick([r.zone for r in phrase_hits])
                if skey:
                    ttl = max(r.ttl_minutes for r in phrase_hits if r.zone == winner)
                    with self._lock:
                        self._overrides[skey] = (winner, now_ts + ttl * 60.0)
                return winner

        if skey:
            with self._lock:
                active = self._overrides.get(skey)
                if active is not None:
                    if now_ts < active[1]:
                        return active[0]
                    self._overrides.pop(skey, None)

        # Tier 2: matrix account
        if ctx.matrix_account:
            acct = ctx.matrix_account.strip().lower()
            hits = [
                r.zone
                for r in self.config.rules
                if r.matrix_accounts
                and acct in {a.lower() for a in r.matrix_accounts}
                and (r.time_window is None or r.time_window.matches(now_dt))
            ]
            if hits:
                return self._pick(hits)

        # Tier 3: device
        dev = (ctx.device or "").strip()
        if dev:
            hits = [
                r.zone
                for r in self.config.rules
                if r.devices
                and dev in r.devices
                and (r.time_window is None or r.time_window.matches(now_dt))
            ]
            if hits:
                return self._pick(hits)

        # Tier 4: room (+ optional time window)
        room = (ctx.room or self._device_rooms.get(dev, "")).strip().lower()
        if room:
            hits = [
                r.zone
                for r in self.config.rules
                if r.rooms
                and room in {rm.lower() for rm in r.rooms}
                and (r.time_window is None or r.time_window.matches(now_dt))
            ]
            if hits:
                return self._pick(hits)

        # Tier 5: time window alone
        hits = [
            r.zone
            for r in self.config.rules
            if r.time_window is not None
            and not (r.phrase or r.exit_phrase or r.matrix_accounts or r.devices or r.rooms)
            and r.time_window.matches(now_dt)
        ]
        if hits:
            return self._pick(hits)

        # Tier 6: default zone
        return self.config.default_zone


# --------------------------------------------------------------------------------------------- runtime & tool store

class ZoneToolStore:
    """MemoryStore adapter bound to one ZoneRuntime with strict zone ACL and privacy enforcement."""

    def __init__(self, zone: ZoneRuntime, roster: Roster) -> None:
        self.zone = zone
        self.roster = roster
        self.name = f"zone:{zone.config.name}"
        self._honcho_store: PeopleStore | None = None
        if zone.config.engine == "honcho" and zone.local_log is not None:
            self._honcho_store = PeopleStore(
                zone.memory,
                zone.local_log,
                allowed=self._allowed_writer,
                changed=zone.fetcher.invalidate,
            )

    def _authorized(self, name: str) -> PersonId | None:
        person = self.roster.known(name)
        if person is None or not self.zone.config.allows_reader(person, self.roster):
            return None
        return person

    def _allowed_writer(self, name: str) -> PersonId | None:
        person = self._authorized(name)
        if person is None or not self.roster.stores(person):
            return None
        return person

    def can_store(self, event: Event) -> bool:
        """Whether ``append`` would keep this event, so nothing is confirmed that is then dropped."""
        return self._allowed_writer(event.said_by) is not None and self.place_keeps(event)

    def place_keeps(self, event: Event) -> bool:
        """Whether this zone keeps such a turn at all, whoever said it."""
        if self.zone.config.engine == "none":
            return False
        if self._honcho_store is not None:
            return True  # written to the zone's local log first
        storage = self.zone.storage
        return storage is not None and not (
            event.visibility == "person" and (storage.is_remote or not self.zone.config.allow_person_private))

    def append(self, event: Event) -> int:
        if event.no_store or event.guest:
            raise ValueError("no_store and guest events must not reach a backend")
        person = self._allowed_writer(event.said_by)
        if person is None or self.zone.config.engine == "none":
            return 0
        if self._honcho_store is not None:
            return self._honcho_store.append(event)
        storage = self.zone.storage
        if storage is None:
            return 0
        if event.visibility == "person" and (storage.is_remote or not self.zone.config.allow_person_private):
            return 0
        storage.append(event)
        self.zone.fetcher.invalidate(person)
        return event.id or 1

    strict_search = True

    def recent(self, session_id: str, n: int, viewer: Viewer) -> list[Event]:
        if viewer.guest or self._authorized(viewer.profile) is None or self.zone.config.engine == "none":
            return []
        if self._honcho_store is not None:
            return self._honcho_store.recent(session_id, n, viewer)
        storage = self.zone.storage
        if storage is None:
            return []
        rows = storage.scan(
            session_id=session_id,
            kinds=("utterance", "assistant", "tool_result", "correction"),
            limit=SCAN_ALL,  # oldest first: a smaller limit would drop the newest
        )
        visible = [e for e in rows if viewer.can_see(e)]
        return visible[-n:]

    def search(
        self,
        query: str,
        viewer: Viewer,
        scope: str = "person",
        limit: int = 5,
        session_id: str | None = None,
        *,
        strict: bool = False,
    ) -> list[Event]:
        if viewer.guest or self._authorized(viewer.profile) is None or self.zone.config.engine == "none":
            return []
        if self._honcho_store is not None:
            return self._honcho_store.search(query, viewer, scope, limit, session_id, strict=strict)
        storage = self.zone.storage
        if storage is None:
            return []
        person_arg = viewer.profile if scope == "person" else None
        sid_arg = session_id if scope == "session" else None
        hits = storage.search(query, person=person_arg, session_id=sid_arg, limit=limit * 2)
        return [e for e in hits if viewer.can_see(e)][:limit]

    def profile(self, viewer: Viewer, max_chars: int = 1500) -> str:
        if viewer.guest or self._authorized(viewer.profile) is None or self.zone.config.engine == "none":
            return ""
        if self._honcho_store is not None:
            return self._honcho_store.profile(viewer, max_chars)
        storage = self.zone.storage
        if storage is None:
            return ""
        rows = [
            e
            for e in storage.scan(person=viewer.profile, kinds=("remember",), limit=SCAN_ALL)
            if viewer.can_see(e)
        ]
        rows.sort(key=lambda e: (e.ts, e.id or 0), reverse=True)
        out: list[str] = []
        used = 0
        for row in rows[:50]:
            if used + len(row.text) > max_chars:
                break
            out.append(row.text)
            used += len(row.text) + 2
        return "; ".join(out[::-1])

    def forget(self, selector: dict[str, Any], viewer: Viewer) -> int:
        person = self._authorized(viewer.profile)
        if viewer.guest or person is None or self.zone.config.engine == "none":
            return 0
        if self._honcho_store is not None:
            return self._honcho_store.forget(selector, viewer)
        storage = self.zone.storage
        if storage is None:
            return 0
        if selector.get("ids"):
            target_ids = [str(i) for i in selector["ids"]]
            if not viewer.local:
                scan_entries: ScanEntries | None = getattr(storage, "scan_entries", None)
                if callable(scan_entries):
                    visible_ids = {
                        eid
                        for eid, e in scan_entries(person=viewer.profile, limit=100_000)
                        if viewer.can_see(e)
                    }
                    target_ids = [i for i in target_ids if i in visible_ids]
            count = storage.tombstone(event_ids=target_ids, person=viewer.profile) if target_ids else 0
        elif selector.get("query"):
            if not viewer.local and not storage.is_remote:
                from onmysayso_memory.memory import words

                tokens = _query_tokens(str(selector["query"]))
                scan_entries: ScanEntries | None = getattr(storage, "scan_entries", None)
                if tokens and callable(scan_entries):
                    ids = [
                        eid
                        for eid, e in scan_entries(person=viewer.profile, limit=100_000)
                        if viewer.can_see(e) and (tokens & (words(e.text) | words(e.raw_transcript)))
                    ]
                    count = storage.tombstone(event_ids=ids, person=viewer.profile) if ids else 0
                else:
                    count = 0
            else:
                count = storage.tombstone(person=viewer.profile, query=str(selector["query"]))
        elif selector.get("session_id"):
            scan_entries: ScanEntries | None = getattr(storage, "scan_entries", None)
            if callable(scan_entries):
                entries = scan_entries(
                    person=viewer.profile,
                    session_id=str(selector["session_id"]),
                    limit=100_000,
                )
                ids = [eid for eid, e in entries if viewer.can_see(e)]
                count = storage.tombstone(event_ids=ids, person=viewer.profile) if ids else 0
            else:
                count = 0
        elif selector.get("texts"):
            scan_entries: ScanEntries | None = getattr(storage, "scan_entries", None)
            entries = scan_entries(person=viewer.profile, limit=100_000) if callable(scan_entries) else []
            ids = [eid for eid, e in entries if viewer.can_see(e) and e.text in selector["texts"]]
            count = storage.tombstone(event_ids=ids, person=viewer.profile) if ids else 0
        else:
            raise ValueError("forget needs ids, query, session_id or texts")
        if count:
            self.zone.fetcher.invalidate(person)
        return count

    def health(self) -> str:
        if self.zone.storage is not None:
            return self.zone.storage.health()
        if self.zone.local_log is not None:
            return self.zone.local_log.health()
        return "ok"

    def capabilities(self) -> dict[str, bool]:
        return self.zone.memory.capabilities()


class _KeepsNothing(NoMemory):
    """The store of a zone whose engine is "none": not even a debugging log keeps what was said there."""

    def place_keeps(self, event: Event) -> bool:
        return False


@dataclass
class ZoneRuntime:
    """Isolated runtime resources for a single memory zone."""

    config: ZoneConfig
    local_log: LogMemory | None
    storage: EventStorage | None
    memory: PeopleMemory
    fetcher: ContextFetcher
    writer: TurnWriter

    def tool_store(self, roster: Roster) -> MemoryStore:
        if self.config.engine == "none":
            return _KeepsNothing()
        return ZoneToolStore(self, roster)

    def close(self) -> None:
        self.writer.close()
        self.fetcher.close()


def _require_extras(zone: ZoneConfig, *, needs_azure: bool, needs_crypto: bool) -> None:
    """Fail at startup, not on the first write, when a zone needs an optional dependency that is not installed."""
    wanted = []
    if needs_azure and zone.location.kind == "azure_blob":
        wanted += [("azure.storage.blob", "azure"), ("azure.identity", "azure")]
    if needs_crypto and zone.location.encryption == "aes-gcm":
        wanted.append(("cryptography", "crypto"))
    for module, extra in wanted:
        try:
            importlib.import_module(module)
        except ImportError as e:
            raise ValueError(f"zone {zone.name!r} needs the onmysayso-memory[{extra}] extra") from e


def make_zone_memory(
    zone: ZoneConfig,
    roster: Roster,
    env: Mapping[str, str] | None = None,
    *,
    budget_s: float = 0.3,
    ttl_s: float = 180.0,
    container_client_factory: Callable[[], Any] | None = None,
    cipher: Cipher | None = None,
) -> ZoneRuntime:
    """Build an isolated ``ZoneRuntime`` for ``zone``."""
    del roster  # validated on ZoneConfig / enforced at turn time
    if zone.engine == "none":
        memory: PeopleMemory = NullPeopleMemory()
        return ZoneRuntime(
            config=zone,
            local_log=None,
            storage=None,
            memory=memory,
            fetcher=ContextFetcher(memory, budget_s=budget_s, ttl_s=ttl_s),
            writer=TurnWriter(memory),
        )

    if zone.engine == "honcho":
        from onmysayso_memory.honcho import HonchoPeopleMemory

        local_path = zone.location.local_cache_path or zone.location.path or None
        local_log = LogMemory(local_path) if local_path else None
        memory = HonchoPeopleMemory.from_config({"memory": {"honcho": dict(zone.honcho)}}, env)
        return ZoneRuntime(
            config=zone,
            local_log=local_log,
            storage=None,
            memory=memory,
            fetcher=ContextFetcher(memory, budget_s=budget_s, ttl_s=ttl_s),
            writer=TurnWriter(memory),
        )

    # engine == "log"
    _require_extras(zone, needs_azure=container_client_factory is None, needs_crypto=cipher is None)
    local_log = None
    storage: EventStorage
    if zone.location.kind == "local":
        local_log = LogMemory(zone.location.path)
        storage = LocalSQLiteStorage(local_log)
    elif zone.location.kind == "memory":
        storage = MemoryStorage()
    elif zone.location.kind == "azure_blob":
        from onmysayso_memory.storage_azure import AzureBlobStorage

        cache = zone.location.local_cache_path or None
        storage = AzureBlobStorage(
            zone.location.account_url,
            zone.location.container,
            zone.location.prefix,
            local_cache=cache,
            container_client_factory=container_client_factory,
        )
    else:
        raise ValueError(f"unsupported location kind {zone.location.kind!r}")

    if zone.location.encryption == "aes-gcm":
        active_cipher = cipher if cipher is not None else AesGcmCipher.from_env(zone.location.key_env, env)
        storage = EncryptedStorage(storage, active_cipher, zone=zone.name)

    memory = StoragePeopleMemory(
        storage,
        local_cache=local_log,
        allow_person_private=zone.allow_person_private,
    )
    return ZoneRuntime(
        config=zone,
        local_log=local_log,
        storage=storage,
        memory=memory,
        fetcher=ContextFetcher(memory, budget_s=budget_s, ttl_s=ttl_s),
        writer=TurnWriter(memory),
    )


class ZoneRegistry:
    """Holds all configured ``ZoneRuntime`` instances and the ``ZoneRouter``."""

    def __init__(
        self,
        config: ZonesConfig,
        roster: Roster,
        runtimes: Mapping[str, ZoneRuntime],
        router: ZoneRouter,
    ) -> None:
        self.config = config
        self.roster = roster
        self._runtimes = dict(runtimes)
        self.router = router

    @classmethod
    def from_config(
        cls,
        config: ZonesConfig,
        roster: Roster,
        *,
        env: Mapping[str, str] | None = None,
        budget_s: float = 0.3,
        ttl_s: float = 180.0,
        device_rooms: Mapping[str, str] | None = None,
        clock: Callable[[], datetime.datetime | float] | None = None,
        container_client_factories: Mapping[str, Callable[[], Any]] | None = None,
        ciphers: Mapping[str, Cipher] | None = None,
    ) -> ZoneRegistry:
        factories = container_client_factories or {}
        cipher_map = ciphers or {}
        runtimes = {
            name: make_zone_memory(
                zcfg,
                roster,
                env,
                budget_s=budget_s,
                ttl_s=ttl_s,
                container_client_factory=factories.get(name),
                cipher=cipher_map.get(name),
            )
            for name, zcfg in config.zones.items()
        }
        router = ZoneRouter(config, device_rooms=device_rooms, clock=clock)
        return cls(config, roster, runtimes, router)

    @property
    def default_zone(self) -> ZoneRuntime:
        return self._runtimes[self.config.default_zone]

    def zone(self, name: str) -> ZoneRuntime:
        if name not in self._runtimes:
            raise ValueError(f"unknown zone {name!r}")
        return self._runtimes[name]

    def zone_names(self) -> tuple[str, ...]:
        return tuple(self._runtimes)

    def select(self, ctx: TurnContext) -> ZoneRuntime:
        return self._runtimes[self.router.select(ctx)]

    def close(self) -> None:
        for rt in self._runtimes.values():
            rt.close()
