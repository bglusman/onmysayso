"""Household seed file parser, validator, idempotent loader, and CLI.

Seed files live in site config (never in the repository; see ``examples/seed.example.toml`` for fake-data syntax).
Each fact is written as a ``kind="remember"``, ``visibility="household"``, ``guest=False`` event tagged with
the fact's path in the seed file as its ``seed_key`` meta. Re-runs skip unchanged facts, tombstone+replace changed
ones, and ``--prune`` tombstones removed ones. Guest entries are written as household facts (never ``guest=True``).

CLI:
    python -m librarian_memory.seed --seed /etc/librarian/seed.toml --zones /etc/librarian/zones.toml [--prune]
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from librarian_memory.memory import Event
from librarian_memory.people import GUEST_PERSON, Roster, load_people_config
from librarian_memory.storage import EventStorage, ScanEntries
from librarian_memory.zones import ZoneRegistry, load_zones_config

log = logging.getLogger("librarian_memory")
_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


def _opt_str(sec: Mapping[str, Any], key: str) -> str:
    val = sec.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{key} must be a string, got {val!r}")
    return val.strip()


def _str_list(sec: Mapping[str, Any], key: str) -> tuple[str, ...]:
    val = sec.get(key)
    if val is None:
        return ()
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"{key} must be a list of non-empty strings, got {val!r}")
    return tuple(x.strip() for x in val)


def _missing_tier(pid: str) -> str:
    raise ValueError(f"[people.{pid}] needs a tier (no default: it says how much the person may be told)")


@dataclass(frozen=True)
class SeedPerson:
    id: str
    tier: str
    name: str = ""
    birthday: str = ""
    routines: tuple[str, ...] = ()
    preferences: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeedGuest:
    id: str
    name: str
    relationship: str = ""
    host: str = ""
    preferences: tuple[str, ...] = ()
    dietary: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeedDevice:
    id: str
    area: str
    label: str = ""


@dataclass(frozen=True)
class SeedHouse:
    rooms: tuple[str, ...] = ()
    devices: Mapping[str, SeedDevice] = field(default_factory=dict)


@dataclass(frozen=True)
class SeedConfig:
    version: int
    target_zone: str
    people: Mapping[str, SeedPerson] = field(default_factory=dict)
    guests: Mapping[str, SeedGuest] = field(default_factory=dict)
    house: SeedHouse = field(default_factory=SeedHouse)


@dataclass(frozen=True)
class SeedFact:
    seed_key: str
    said_by: str
    text: str


@dataclass(frozen=True)
class SeedReport:
    added: int
    updated: int
    unchanged: int
    pruned: int
    warnings: tuple[str, ...] = ()


def parse_seed_config(cfg: Mapping[str, Any]) -> SeedConfig:
    """Parse and validate a seed TOML dictionary."""
    meta = cfg.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError("seed file requires a [meta] table")
    version = int(meta.get("version", 0))
    if version != 1:
        raise ValueError(f"unsupported seed version {version!r}; expected 1")
    target_zone = _opt_str(meta, "target_zone")
    if not target_zone:
        raise ValueError("[meta].target_zone must be a non-empty zone name")

    people: dict[str, SeedPerson] = {}
    for pid, sec in (cfg.get("people") or {}).items():
        if not isinstance(sec, Mapping) or not _ID_RE.fullmatch(pid) or pid == GUEST_PERSON:
            raise ValueError(f"[people.{pid}] must be a table with a valid lowercase id other than 'guest'")
        people[pid] = SeedPerson(
            id=pid,
            name=_opt_str(sec, "name"),
            tier=_opt_str(sec, "tier") or _missing_tier(pid),
            birthday=_opt_str(sec, "birthday"),
            routines=_str_list(sec, "routines"),
            preferences=_str_list(sec, "preferences"),
            facts=_str_list(sec, "facts"),
        )

    guests: dict[str, SeedGuest] = {}
    for gid, sec in (cfg.get("guests") or {}).items():
        if not isinstance(sec, Mapping) or not _ID_RE.fullmatch(gid):
            raise ValueError(f"[guests.{gid}] must be a table with a valid lowercase id")
        gname = _opt_str(sec, "name")
        if not gname:
            raise ValueError(f"[guests.{gid}] requires a non-empty 'name'")
        guests[gid] = SeedGuest(
            id=gid,
            name=gname,
            relationship=_opt_str(sec, "relationship"),
            host=_opt_str(sec, "host"),
            preferences=_str_list(sec, "preferences"),
            dietary=_str_list(sec, "dietary"),
            facts=_str_list(sec, "facts"),
        )

    raw_house = cfg.get("house") or {}
    if not isinstance(raw_house, Mapping):
        raise ValueError("[house] must be a table")
    rooms = _str_list(raw_house, "rooms")
    devices: dict[str, SeedDevice] = {}
    for dev_id, dsec in (raw_house.get("devices") or {}).items():
        if not isinstance(dsec, Mapping):
            raise ValueError(f"[house.devices.{dev_id}] must be a table")
        area = _opt_str(dsec, "area")
        if not area:
            raise ValueError(f"[house.devices.{dev_id}] requires a non-empty 'area'")
        devices[str(dev_id).strip()] = SeedDevice(
            id=str(dev_id).strip(),
            area=area,
            label=_opt_str(dsec, "label"),
        )
    return SeedConfig(
        version=version,
        target_zone=target_zone,
        people=people,
        guests=guests,
        house=SeedHouse(rooms=rooms, devices=devices),
    )


def load_seed_file(path: Path | str) -> SeedConfig:
    """Load and validate a seed TOML file from disk."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ValueError(f"seed file {str(p)!r} does not exist")
    return parse_seed_config(tomllib.loads(p.read_text(encoding="utf-8")))


def device_room_map(seed: SeedConfig) -> dict[str, str]:
    """Return ``{device_id: area}`` from ``[house.devices]`` for zone routing."""
    return {dev_id: dev.area for dev_id, dev in seed.house.devices.items()}


def seed_facts(seed: SeedConfig) -> list[SeedFact]:
    """Expand a ``SeedConfig`` into deterministic ``SeedFact`` items."""
    out: list[SeedFact] = []
    for pid, p in sorted(seed.people.items()):
        display = p.name or pid.capitalize()
        if p.name:
            out.append(SeedFact(f"seed:people.{pid}.name", pid, f"Name: {p.name}"))
        if p.birthday:
            out.append(SeedFact(f"seed:people.{pid}.birthday", pid, f"{display}'s birthday is {p.birthday}"))
        for idx, routine in enumerate(p.routines):
            out.append(SeedFact(f"seed:people.{pid}.routines.{idx}", pid, routine))
        for idx, pref in enumerate(p.preferences):
            out.append(SeedFact(f"seed:people.{pid}.preferences.{idx}", pid, pref))
        for idx, fact in enumerate(p.facts):
            out.append(SeedFact(f"seed:people.{pid}.facts.{idx}", pid, fact))

    for gid, g in sorted(seed.guests.items()):
        host = g.host or "household"
        label = f"Guest {g.name} ({g.relationship})" if g.relationship else f"Guest {g.name}"
        emitted = False
        if g.dietary:
            out.append(SeedFact(f"seed:guests.{gid}.dietary", host, f"{label} dietary: {', '.join(g.dietary)}"))
            emitted = True
        if g.preferences:
            out.append(
                SeedFact(f"seed:guests.{gid}.preferences", host, f"{label} preferences: {', '.join(g.preferences)}")
            )
            emitted = True
        for idx, fact in enumerate(g.facts):
            out.append(SeedFact(f"seed:guests.{gid}.facts.{idx}", host, f"{label}: {fact}"))
            emitted = True
        if not emitted and g.relationship:
            out.append(SeedFact(f"seed:guests.{gid}.info", host, label))

    if seed.house.rooms:
        out.append(SeedFact("seed:house.rooms", "household", f"House rooms: {', '.join(seed.house.rooms)}"))
    for dev_id, dev in sorted(seed.house.devices.items()):
        desc = f"Device {dev_id} ({dev.label}) is in {dev.area}" if dev.label else f"Device {dev_id} is in {dev.area}"
        out.append(SeedFact(f"seed:house.devices.{dev_id}", "household", desc))
    return out


def _scan_seed_entries(storage: EventStorage, *, include_tombstoned: bool = False) -> dict[str, list[tuple[str, Event]]]:
    scan_entries: ScanEntries | None = getattr(storage, "scan_entries", None)
    if callable(scan_entries):
        entries = list(scan_entries(kinds=("remember",), include_tombstoned=include_tombstoned, limit=100_000))
    else:
        entries = [
            (str(e.id) if e.id is not None else "", e)
            for e in storage.scan(kinds=("remember",), include_tombstoned=include_tombstoned, limit=100_000)
        ]
    grouped: dict[str, list[tuple[str, Event]]] = {}
    for eid, ev in entries:
        if ev.meta.get("source") == "seed" and ev.meta.get("seed_key"):
            grouped.setdefault(str(ev.meta["seed_key"]), []).append((eid, ev))
    return grouped


def apply_seed(
    seed: SeedConfig,
    storage: EventStorage,
    *,
    roster: Roster | None = None,
    prune: bool = False,
    dry_run: bool = False,
) -> SeedReport:
    """Idempotently load ``seed`` into ``storage`` as ``remember`` events (guest=False, visibility=household)."""
    warnings: list[str] = []
    if roster is not None:
        for pid in sorted(seed.people):
            if roster.known(pid) is None:
                msg = f"seed person {pid!r} is not in the roster"
                log.warning(msg)
                warnings.append(msg)
        for gid, g in sorted(seed.guests.items()):
            if g.host and roster.known(g.host) is None:
                msg = f"seed guest {gid!r} host {g.host!r} is not in the roster"
                log.warning(msg)
                warnings.append(msg)

    desired = seed_facts(seed)
    existing = _scan_seed_entries(storage)
    desired_keys = {f.seed_key for f in desired}
    # Facts that were once loaded and are now gone: forgotten (or pruned). The same words are not brought back.
    gone = {(key, ev.text) for key, entries in _scan_seed_entries(storage, include_tombstoned=True).items()
            if key not in existing for _, ev in entries}

    added = updated = unchanged = pruned = 0
    for fact in desired:
        current = existing.get(fact.seed_key)
        if not current and (fact.seed_key, fact.text) in gone:
            unchanged += 1  # change the text in the seed file to load it again
            continue
        if current:
            if len(current) == 1 and current[0][1].text == fact.text and current[0][1].said_by == fact.said_by:
                unchanged += 1
                continue
            if not dry_run:
                old_ids = [eid for eid, _ in current if eid]
                if old_ids:
                    storage.tombstone(event_ids=old_ids, reason="seed_update")
                storage.append(
                    Event(
                        session_id="seed",
                        said_by=fact.said_by,
                        kind="remember",
                        text=fact.text,
                        visibility="household",
                        guest=False,
                        meta={"source": "seed", "seed_key": fact.seed_key},
                    )
                )
            updated += 1
        else:
            if not dry_run:
                storage.append(
                    Event(
                        session_id="seed",
                        said_by=fact.said_by,
                        kind="remember",
                        text=fact.text,
                        visibility="household",
                        guest=False,
                        meta={"source": "seed", "seed_key": fact.seed_key},
                    )
                )
            added += 1

    if prune:
        for key, items in existing.items():
            if key not in desired_keys:
                if not dry_run:
                    old_ids = [eid for eid, _ in items if eid]
                    if old_ids:
                        storage.tombstone(event_ids=old_ids, reason="seed_prune")
                pruned += 1

    return SeedReport(added=added, updated=updated, unchanged=unchanged, pruned=pruned, warnings=tuple(warnings))


def apply_seed_to_registry(
    seed: SeedConfig,
    registry: ZoneRegistry,
    *,
    zone_name: str | None = None,
    prune: bool = False,
    dry_run: bool = False,
) -> SeedReport:
    """Apply ``seed`` into its target zone (or ``zone_name``) in ``registry``."""
    target = zone_name or seed.target_zone
    zone_rt = registry.zone(target)
    if zone_rt.storage is None:
        raise ValueError(f"zone {target!r} has no EventStorage to seed (engine={zone_rt.config.engine!r})")
    report = apply_seed(seed, zone_rt.storage, roster=registry.roster, prune=prune, dry_run=dry_run)
    if not dry_run:
        for p in registry.roster.people:
            zone_rt.fetcher.invalidate(p.id)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m librarian_memory.seed")
    parser.add_argument("--seed", required=True, help="Path to site seed.toml")
    parser.add_argument("--zones", required=True, help="Path to site zones.toml")
    parser.add_argument("--people", default=os.environ.get("SHIM_PEOPLE_FILE", ""), help="Path to site people.toml")
    parser.add_argument("--zone", default=None, help="Override [meta].target_zone")
    parser.add_argument("--prune", action="store_true", help="Tombstone seed keys removed from the seed file")
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing")
    args = parser.parse_args(argv)

    seed = load_seed_file(args.seed)
    zcfg = load_zones_config(args.zones)
    roster = Roster.from_toml(load_people_config(args.people)) if args.people else Roster()
    registry = ZoneRegistry.from_config(zcfg, roster)
    try:
        report = apply_seed_to_registry(seed, registry, zone_name=args.zone, prune=args.prune, dry_run=args.dry_run)
    finally:
        registry.close()
    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"{prefix}added={report.added} updated={report.updated} unchanged={report.unchanged} pruned={report.pruned}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
