"""Tests for household seed file parsing, validation, idempotent loading, updates, pruning, and guest safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from onmysayso_memory.memory import LogMemory
from onmysayso_memory.people import Roster
from onmysayso_memory.seed import (
    apply_seed,
    device_room_map,
    load_seed_file,
    main,
    parse_seed_config,
)
from onmysayso_memory.storage import LocalSQLiteStorage
from onmysayso_memory.zones import load_zones_config

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


SAMPLE_SEED: dict[str, object] = {
    "meta": {"version": 1, "target_zone": "home"},
    "people": {
        "alex": {
            "name": "Alex Rivera",
            "tier": "adult",
            "birthday": "1980-01-01",
            "routines": ["Walks the dog at 07:00"],
            "preferences": ["Prefers metric units"],
        }
    },
    "guests": {
        "maya": {
            "name": "Maya Patel",
            "relationship": "Alex's sister",
            "tier": "guest",
            "preferences": ["Drinks chamomile tea"],
            "dietary": ["Vegetarian", "Peanut allergy"],
        }
    },
    "house": {
        "rooms": ["kitchen", "office"],
        "devices": {
            "kitchen-mic": {"area": "kitchen", "label": "Kitchen counter speaker"},
            "desk-work-mic": {"area": "office", "label": "Alex's desk mic"},
        },
    },
}


def test_example_seed_and_zones_toml_files_exist_and_validate() -> None:
    seed_path = EXAMPLES_DIR / "seed.example.toml"
    zones_path = EXAMPLES_DIR / "zones.example.toml"
    assert seed_path.exists() and zones_path.exists()
    assert "site config" in seed_path.read_text(encoding="utf-8").lower()
    assert "site config" in zones_path.read_text(encoding="utf-8").lower()

    seed = load_seed_file(seed_path)
    assert seed.target_zone == "home"
    assert "kitchen-mic" in device_room_map(seed)

    zcfg = load_zones_config(zones_path)
    assert zcfg.default_zone == "home"
    assert "work" in zcfg.zones


def test_seed_idempotent_update_tombstone_and_prune(tmp_path: Path) -> None:
    log = LogMemory(tmp_path / "home.sqlite")
    storage = LocalSQLiteStorage(log)
    roster = Roster.from_toml({"people": {"alex": {}}})

    seed1 = parse_seed_config(SAMPLE_SEED)
    rep1 = apply_seed(seed1, storage, roster=roster)
    assert rep1.added > 0 and rep1.updated == 0 and rep1.unchanged == 0 and rep1.pruned == 0

    # Second run with identical seed is a complete no-op
    rep2 = apply_seed(seed1, storage, roster=roster)
    assert rep2.added == 0 and rep2.updated == 0 and rep2.unchanged == rep1.added and rep2.pruned == 0

    # Changing a preference tombstones the old event and inserts the replacement
    modified = {
        **SAMPLE_SEED,
        "people": {
            "alex": {
                "name": "Alex Rivera",
                "tier": "adult",
                "birthday": "1980-01-01",
                "routines": ["Walks the dog at 07:00"],
                "preferences": ["Prefers imperial units"],
            }
        },
    }
    rep3 = apply_seed(parse_seed_config(modified), storage, roster=roster)
    assert rep3.updated == 1 and rep3.added == 0
    assert storage.search("metric", person="alex") == []
    assert len(storage.search("imperial", person="alex")) == 1
    assert any("metric" in e.text for e in storage.scan(person="alex", include_tombstoned=True))

    # Removing a guest and running with prune=True tombstones removed seed_keys
    without_guest = {k: v for k, v in modified.items() if k != "guests"}
    rep4 = apply_seed(parse_seed_config(without_guest), storage, roster=roster, prune=True)
    assert rep4.pruned >= 2
    assert storage.search("Peanut allergy") == []


def test_seed_guest_facts_are_household_facts_never_guest_flag(tmp_path: Path) -> None:
    log = LogMemory(tmp_path / "home.sqlite")  # LogMemory raises ValueError on guest=True
    storage = LocalSQLiteStorage(log)
    seed = parse_seed_config(SAMPLE_SEED)
    apply_seed(seed, storage)

    guest_events = [e for e in storage.scan() if e.meta.get("seed_key", "").startswith("seed:guests.maya.")]
    assert len(guest_events) == 2
    assert all(e.guest is False for e in guest_events)
    assert all(e.visibility == "household" for e in guest_events)
    assert all(e.said_by == "household" for e in guest_events)
    assert any("Peanut allergy" in e.text for e in guest_events)


def test_seed_validation_rejects_bad_version_and_guest_person_id() -> None:
    with pytest.raises(ValueError):
        parse_seed_config({"meta": {"version": 99, "target_zone": "home"}})
    with pytest.raises(ValueError):
        parse_seed_config({"meta": {"version": 1, "target_zone": "home"}, "people": {"guest": {"name": "Bad"}}})


def test_seed_cli_loads_into_target_zone(tmp_path: Path) -> None:
    seed_file = tmp_path / "seed.toml"
    seed_file.write_text((EXAMPLES_DIR / "seed.example.toml").read_text(encoding="utf-8"), encoding="utf-8")
    zones_file = tmp_path / "zones.toml"
    zones_file.write_text(
        'default_zone = "home"\n'
        "[zones.home]\n"
        'engine = "log"\n'
        'readers = ["alex", "kid"]\n'
        "[zones.home.location]\n"
        'kind = "local"\n'
        f'path = "{tmp_path / "home.sqlite"}"\n',
        encoding="utf-8",
    )
    people_file = tmp_path / "people.toml"
    people_file.write_text('[people.alex]\n[people.kid]\nprofile = "child"\n', encoding="utf-8")

    rc = main(["--seed", str(seed_file), "--zones", str(zones_file), "--people", str(people_file)])
    assert rc == 0

    storage = LocalSQLiteStorage(LogMemory(tmp_path / "home.sqlite"))
    assert storage.search("dinosaurs", person="kid")
    assert storage.search("Peanut allergy", person="household")


def test_seed_person_without_a_tier_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs a tier"):
        parse_seed_config({"meta": {"version": 1, "target_zone": "home"}, "people": {"alex": {"name": "Alex"}}})
