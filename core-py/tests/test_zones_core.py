"""Unit tests for memory zones in ``core-py/household``: config, Roster resolution, seed, and ACLs."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any

import pytest
from librarian_memory.memory import Viewer
from librarian_memory.people import PersonId, Roster
from librarian_memory.testing import FakeHoncho
from librarian_tools.tools import ToolContext

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import dispatch_tool  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import AttestedAccount, MemoryConfig, parse_config  # noqa: E402
from household.gateway import account_tag  # noqa: E402
from household.memory_view import ConnectionHistory, memory_for_turn  # noqa: E402
from household.people import memory_person, resolve_gateway_accounts  # noqa: E402
from household.policy import decide_turn  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _write_people(path: Path) -> Path:
    path.write_text(
        "[people.alice]\n"
        'profile = "adult"\n'
        'matrix = ["@alice:example.org", "@alice:corp.example"]\n'
        'devices = ["hh-alice-desk"]\n'
        "\n"
        "[people.bob]\n"
        'profile = "adult"\n'
        'matrix = ["@bob:example.org"]\n'
        "\n"
        "[people.kid]\n"
        'profile = "child"\n'
        'matrix = ["@kid:example.org"]\n'
        'devices = ["hh-kid"]\n'
        "\n"
        "[privacy]\n"
        "store_guests = false\n"
        "store_children = true\n",
        encoding="utf-8",
    )
    return path


def _write_zones(
    path: Path,
    db_dir: Path,
    *,
    seed_file: Path | None = None,
    home_readers: tuple[str, ...] = ("alice", "bob"),
    honcho_url: str | None = None,
) -> Path:
    lines: list[str] = ['default_zone = "home"\n']
    if seed_file is not None:
        lines.append(f'seed_file = "{seed_file}"\n')
    readers_toml = ", ".join(f'"{r}"' for r in home_readers)
    lines.append(
        "\n"
        "[zones.home]\n"
        'engine = "log"\n'
        f"readers = [{readers_toml}]\n"
        "cross_zone_read = []\n"
        "allow_person_private = true\n"
        "[zones.home.location]\n"
        'kind = "local"\n'
        f'path = "{db_dir / "home.sqlite"}"\n'
        "\n"
        "[zones.work]\n"
        'engine = "log"\n'
        'readers = ["alice"]\n'
        "cross_zone_read = []\n"
        "allow_person_private = false\n"
        "[zones.work.location]\n"
        'kind = "local"\n'
        f'path = "{db_dir / "work.sqlite"}"\n'
    )
    if honcho_url is not None:
        lines.append(
            "\n"
            "[zones.legacy]\n"
            'engine = "honcho"\n'
            'readers = ["alice"]\n'
            "allow_person_private = false\n"
            "[zones.legacy.location]\n"
            'kind = "local"\n'
            f'path = "{db_dir / "legacy.sqlite"}"\n'
            "[zones.legacy.honcho]\n"
            f'url = "{honcho_url}"\n'
            'workspace = "ws-test"\n'
            "[zones.legacy.honcho.peers]\n"
            'alice = "owner"\n'
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write_seed(path: Path, *, fact: str = "Alice drinks oolong tea every morning") -> Path:
    path.write_text(
        "[meta]\n"
        "version = 1\n"
        'target_zone = "home"\n'
        "\n"
        "[people.alice]\n"
        'name = "Alice"\n'
        'tier = "adult"\n'
        f'facts = ["{fact}"]\n',
        encoding="utf-8",
    )
    return path


def _base_cfg(tmp_path: Path, **over: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 3.0,
        "time_scale": 1.0,
        "devices": [
            {
                "device_id": "hh-alice",
                "token_sha256": _sha("alice-tok"),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "ha-tok"},
    }
    raw.update(over)
    return raw


# -------------------------------------------------------------------------- config validation


def test_memory_config_absent_keeps_memory_none(tmp_path: Path) -> None:
    cfg = parse_config(_base_cfg(tmp_path))
    assert cfg.memory is None


def test_memory_config_validation_rules(tmp_path: Path) -> None:
    zones_p = str(tmp_path / "zones.toml")
    people_p = str(tmp_path / "people.toml")

    cfg = parse_config(_base_cfg(tmp_path, memory={"zones_path": zones_p, "people_path": people_p}))
    assert cfg.memory == MemoryConfig(
        zones_path=Path(zones_p),
        people_path=Path(people_p),
        allow_honcho=False,
    )

    cfg_honcho = parse_config(
        _base_cfg(tmp_path, memory={"zones_path": zones_p, "people_path": people_p, "allow_honcho": True})
    )
    assert cfg_honcho.memory is not None and cfg_honcho.memory.allow_honcho is True

    # zones_path without people_path -> error
    with pytest.raises(ValueError, match="people_path"):
        parse_config(_base_cfg(tmp_path, memory={"zones_path": zones_p}))
    with pytest.raises(ValueError, match="people_path"):
        parse_config(_base_cfg(tmp_path, memory={"zones_path": zones_p, "people_path": ""}))

    # people_path without zones_path -> error
    with pytest.raises(ValueError, match="zones_path"):
        parse_config(_base_cfg(tmp_path, memory={"people_path": people_p}))

    # unknown keys, wrong types
    with pytest.raises(ValueError, match="unknown memory"):
        parse_config(
            _base_cfg(tmp_path, memory={"zones_path": zones_p, "people_path": people_p, "seed_path": "/tmp/s"})
        )
    with pytest.raises(ValueError, match="allow_honcho"):
        parse_config(
            _base_cfg(tmp_path, memory={"zones_path": zones_p, "people_path": people_p, "allow_honcho": "yes"})
        )
    with pytest.raises(ValueError, match="memory must be an object"):
        parse_config(_base_cfg(tmp_path, memory="bad"))


def test_honcho_zone_refused_unless_allow_honcho_true(tmp_path: Path) -> None:
    people_p = _write_people(tmp_path / "people.toml")
    with FakeHoncho() as fake:
        zones_p = _write_zones(tmp_path / "zones.toml", tmp_path / "dbs", honcho_url=fake.url)

        # Default allow_honcho=False refuses startup.
        cfg_refused = parse_config(
            _base_cfg(tmp_path, memory={"zones_path": str(zones_p), "people_path": str(people_p)})
        )
        with pytest.raises(ValueError, match="honcho"):
            HouseholdBrain(cfg_refused)

        # Explicit allow_honcho=True succeeds.
        cfg_allowed = parse_config(
            _base_cfg(
                tmp_path,
                memory={"zones_path": str(zones_p), "people_path": str(people_p), "allow_honcho": True},
            )
        )
        brain = HouseholdBrain(cfg_allowed)
        asyncio.run(brain.shutdown())


def test_missing_or_corrupt_files_fail_startup_naming_path_only(tmp_path: Path) -> None:
    people_p = _write_people(tmp_path / "people.toml")
    zones_p = _write_zones(tmp_path / "zones.toml", tmp_path / "dbs")

    missing_zones = tmp_path / "missing-zones.toml"
    cfg1 = parse_config(_base_cfg(tmp_path, memory={"zones_path": str(missing_zones), "people_path": str(people_p)}))
    with pytest.raises(ValueError) as ei1:
        HouseholdBrain(cfg1)
    assert str(missing_zones) in str(ei1.value)

    missing_people = tmp_path / "missing-people.toml"
    cfg2 = parse_config(_base_cfg(tmp_path, memory={"zones_path": str(zones_p), "people_path": str(missing_people)}))
    with pytest.raises(ValueError) as ei2:
        HouseholdBrain(cfg2)
    assert str(missing_people) in str(ei2.value)

    # Missing seed file names path only.
    missing_seed = tmp_path / "missing-seed.toml"
    zones_missing_seed = _write_zones(tmp_path / "zones-mseed.toml", tmp_path / "dbs", seed_file=missing_seed)
    cfg3 = parse_config(
        _base_cfg(tmp_path, memory={"zones_path": str(zones_missing_seed), "people_path": str(people_p)})
    )
    with pytest.raises(ValueError) as ei3:
        HouseholdBrain(cfg3)
    assert str(missing_seed) in str(ei3.value)

    # Invalid seed file names the path and NEVER leaks fact text.
    secret_fact = "CANARY_SECRET_SEED_FACT_98765"
    bad_seed = tmp_path / "bad-seed.toml"
    bad_seed.write_text(
        "[meta]\n"
        "version = 1\n"
        'target_zone = "home"\n'
        "[people.alice]\n"
        'tier = "adult"\n'
        f'facts = [123, "{secret_fact}"]\n',
        encoding="utf-8",
    )
    zones_bad_seed = _write_zones(tmp_path / "zones-bseed.toml", tmp_path / "dbs", seed_file=bad_seed)
    cfg4 = parse_config(
        _base_cfg(tmp_path, memory={"zones_path": str(zones_bad_seed), "people_path": str(people_p)})
    )
    with pytest.raises(ValueError) as ei4:
        HouseholdBrain(cfg4)
    assert str(bad_seed) in str(ei4.value)
    assert secret_fact not in str(ei4.value)

    # Corrupt TOML in people file names path and never leaks contents.
    canary_line = "CANARY_CORRUPT_PEOPLE_CONTENT_54321"
    bad_people = tmp_path / "bad-people.toml"
    bad_people.write_text(f"[people.alice\nname = {canary_line}\n", encoding="utf-8")
    cfg5 = parse_config(_base_cfg(tmp_path, memory={"zones_path": str(zones_p), "people_path": str(bad_people)}))
    with pytest.raises(ValueError) as ei5:
        HouseholdBrain(cfg5)
    assert str(bad_people) in str(ei5.value)
    assert canary_line not in str(ei5.value)


# -------------------------------------------------------------------------- resolve_gateway_accounts & memory_person


def test_resolve_gateway_accounts_replaces_person_with_roster_id_and_rejects_unrostered_or_child_escalation(
    tmp_path: Path,
) -> None:
    roster = Roster.from_toml({
        "people": {
            "alice": {"profile": "adult", "matrix": ["@alice:example.org"]},
            "kid": {"profile": "child", "matrix": ["@kid:example.org"]},
        }
    })

    # Happy path: replaces display name with roster id, keeps ceiling and caps.
    resolved = resolve_gateway_accounts(
        {
            "@alice:example.org": AttestedAccount(person="Alice Display", ceiling="adult", caps="all"),
            "@kid:example.org": AttestedAccount(person="Leo Display", ceiling="child"),
        },
        roster,
    )
    assert resolved["@alice:example.org"] == AttestedAccount(person="alice", ceiling="adult", caps="all")
    assert resolved["@kid:example.org"] == AttestedAccount(person="kid", ceiling="child", caps=None)

    # Child roster with unknown ceiling is not above child -> allowed.
    resolved_unk = resolve_gateway_accounts(
        {"@kid:example.org": AttestedAccount(person="Leo", ceiling="unknown")},
        roster,
    )
    assert resolved_unk["@kid:example.org"].person == "kid"

    # Unrostered account fails with account_tag, never the clear account string.
    unrostered = "@mallory:example.org"
    with pytest.raises(ValueError) as ei_unr:
        resolve_gateway_accounts(
            {unrostered: AttestedAccount(person="Mallory", ceiling="adult")},
            roster,
        )
    assert account_tag(unrostered) in str(ei_unr.value)
    assert "not on the roster" in str(ei_unr.value)
    assert unrostered not in str(ei_unr.value)

    # Roster child cannot be attested above child (adult / teen / household / guest).
    for bad_ceiling in ("adult", "teen", "household", "guest"):
        with pytest.raises(ValueError) as ei_esc:
            resolve_gateway_accounts(
                {"@kid:example.org": AttestedAccount(person="Leo", ceiling=bad_ceiling)},
                roster,
            )
        assert account_tag("@kid:example.org") in str(ei_esc.value)
        assert "@kid:example.org" not in str(ei_esc.value)

    # Startup through HouseholdBrain enforces both checks.
    people_p = _write_people(tmp_path / "people.toml")
    zones_p = _write_zones(tmp_path / "zones.toml", tmp_path / "dbs")

    cfg_unrostered = parse_config(
        _base_cfg(
            tmp_path,
            memory={"zones_path": str(zones_p), "people_path": str(people_p)},
            devices=[
                {
                    "device_id": "matrix-gw",
                    "token_sha256": _sha("gw-tok"),
                    "user": None,
                    "ceiling": "unknown",
                    "gateway": True,
                    "attested_accounts": {
                        "@stranger:example.org": {"person": "Stranger", "ceiling": "adult"},
                    },
                }
            ],
        )
    )
    with pytest.raises(ValueError) as ei_gw1:
        HouseholdBrain(cfg_unrostered)
    assert account_tag("@stranger:example.org") in str(ei_gw1.value)
    assert "@stranger:example.org" not in str(ei_gw1.value)

    cfg_child_adult = parse_config(
        _base_cfg(
            tmp_path,
            memory={"zones_path": str(zones_p), "people_path": str(people_p)},
            devices=[
                {
                    "device_id": "matrix-gw",
                    "token_sha256": _sha("gw-tok"),
                    "user": None,
                    "ceiling": "unknown",
                    "gateway": True,
                    "attested_accounts": {
                        "@kid:example.org": {"person": "Kid", "ceiling": "adult"},
                    },
                }
            ],
        )
    )
    with pytest.raises(ValueError) as ei_gw2:
        HouseholdBrain(cfg_child_adult)
    assert account_tag("@kid:example.org") in str(ei_gw2.value)
    assert "@kid:example.org" not in str(ei_gw2.value)


def test_memory_person_device_then_name_then_none() -> None:
    roster = Roster.from_toml({
        "people": {
            "alice": {"profile": "adult", "devices": ["hh-alice-desk"]},
            "bob": {"profile": "adult"},
        }
    })
    # Device match wins even if user is None or names someone else.
    assert memory_person(roster, "hh-alice-desk", None) == PersonId("alice")
    assert memory_person(roster, "hh-alice-desk", "Bob") == PersonId("alice")
    # Falls back to user name (case-insensitive).
    assert memory_person(roster, "hh-other", "Bob") == PersonId("bob")
    assert memory_person(roster, "hh-other", "ALICE") == PersonId("alice")
    # Neither matches -> None.
    assert memory_person(roster, "hh-other", None) is None
    assert memory_person(roster, "hh-other", "stranger") is None
    assert memory_person(roster, "hh-other", "guest") is None


# -------------------------------------------------------------------------- seed idempotency & reader ACL


def test_seed_applied_once_and_filtered_by_roster_guest_and_zone_readers(tmp_path: Path) -> None:
    people_p = _write_people(tmp_path / "people.toml")
    seed_p = _write_seed(tmp_path / "seed.toml", fact="Alice grows heirloom tomatoes in July")
    # Only alice is in home.readers; bob is on the roster but NOT in home.readers.
    zones_p = _write_zones(
        tmp_path / "zones.toml",
        tmp_path / "dbs",
        seed_file=seed_p,
        home_readers=("alice",),
    )
    cfg = parse_config(_base_cfg(tmp_path, memory={"zones_path": str(zones_p), "people_path": str(people_p)}))

    # First startup applies seed facts.
    brain1 = HouseholdBrain(cfg)
    try:
        assert brain1._seed_report is not None
        first_added = brain1._seed_report.added
        assert first_added >= 1
        assert brain1._seed_report.unchanged == 0
    finally:
        asyncio.run(brain1.shutdown())

    # Second startup on the same DB adds 0 facts (idempotent).
    brain2 = HouseholdBrain(cfg)
    try:
        assert brain2._seed_report is not None
        assert brain2._seed_report.added == 0
        assert brain2._seed_report.updated == 0
        assert brain2._seed_report.unchanged == first_added

        home_policy = brain2._zone_policies["home"]

        # Roster person in readers (alice) finds the seeded fact through memory_search.
        alice_dec = decide_turn(ceiling="adult", user="alice", mode="normal", guest_hint=False)
        alice_view = memory_for_turn(
            home_policy, ConnectionHistory(), unsure_whose=False, session_id="s-a", access=alice_dec.access, no_store=False, guest=False
        )
        alice_ctx = ToolContext(None, alice_view, "alice", "s-a")  # type: ignore[arg-type]
        out_alice = dispatch_tool("memory_search", {"query": "heirloom tomatoes"}, alice_ctx, decision=alice_dec)
        assert "heirloom tomatoes" in out_alice

        # Guest gets refused at tool dispatch AND returns nothing from policy search.
        guest_dec = decide_turn(ceiling="adult", user="alice", mode="normal", guest_hint=True)
        guest_view = memory_for_turn(
            home_policy, ConnectionHistory(), unsure_whose=False, session_id="s-g", access=guest_dec.access, no_store=False, guest=True
        )
        guest_ctx = ToolContext(None, guest_view, "guest", "s-g", guest=True)  # type: ignore[arg-type]
        out_guest = dispatch_tool("memory_search", {"query": "heirloom tomatoes"}, guest_ctx, decision=guest_dec)
        assert out_guest.startswith("refused:")
        assert home_policy.search("heirloom tomatoes", Viewer("alice", local=True, guest=True), scope="household") == []

        # Another roster person NOT in home.readers (bob) gets nothing even with scope="household".
        bob_dec = decide_turn(ceiling="adult", user="bob", mode="normal", guest_hint=False)
        bob_view = memory_for_turn(
            home_policy, ConnectionHistory(), unsure_whose=False, session_id="s-b", access=bob_dec.access, no_store=False, guest=False
        )
        bob_ctx = ToolContext(None, bob_view, "bob", "s-b")  # type: ignore[arg-type]
        out_bob = dispatch_tool(
            "memory_search", {"query": "heirloom tomatoes", "scope": "household"}, bob_ctx, decision=bob_dec
        )
        assert "heirloom tomatoes" not in out_bob
        assert "Nothing relevant found" in out_bob
    finally:
        asyncio.run(brain2.shutdown())
