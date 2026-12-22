"""Tests for read-only Honcho conclusion export and approved-line import CLI."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import pytest

from librarian_memory.honcho import HonchoClient
from librarian_memory.honcho_import import (
    export_conclusions,
    import_approved,
    main,
    render_export,
)
from librarian_memory.people import PersonId, Roster
from librarian_memory.testing import FakeHoncho
from librarian_memory.zones import ZoneRegistry, parse_zones_config

ALEX = PersonId("alex")


@pytest.fixture
def fake() -> Any:
    with FakeHoncho() as f:
        yield f


def _make_registry(tmp_path: Path, *, allow_private: bool = True, readers: list[str] | None = None) -> ZoneRegistry:
    roster = Roster.from_toml(
        {
            "people": {
                "alex": {"matrix": ["@alex:home.example"]},
                "kid": {"profile": "child"},
            },
            "privacy": {"store_children": False},
        }
    )
    cfg = parse_zones_config(
        {
            "default_zone": "home",
            "zones": {
                "home": {
                    "engine": "log",
                    "readers": readers if readers is not None else ["alex", "kid"],
                    "allow_person_private": allow_private,
                    "location": {"kind": "local", "path": str(tmp_path / "home.sqlite")},
                }
            },
        }
    )
    return ZoneRegistry.from_config(cfg, roster)


def test_honcho_export_format_golden_dedupe_and_flatten() -> None:
    by_peer = {
        "alex": [
            {
                "id": "c1",
                "content": "Collects   paper\nkites in the garden",
                "created_at": "2026-12-01T08:00:00Z",
                "level": "explicit",
                "observer_id": "peer-one",
                "observed_id": "peer-one",
                "session_id": "s1",
            },
            {
                "id": "c2",
                "content": "collects paper kites in the garden",
                "created_at": "2026-12-02T09:00:00Z",
                "level": "inferred",
                "observer_id": "peer-one",
                "observed_id": "peer-one",
                "session_id": "s2",
            },
            {
                "id": "c3",
                "content": "Owns a purple ladder",
                "created_at": "2026-12-03T10:00:00Z",
                "level": "explicit",
                "observer_id": "peer-one",
                "observed_id": "peer-one",
                "session_id": "s3",
            },
        ]
    }
    got = render_export(
        by_peer,
        url="http://127.0.0.1:8001",
        workspace="made-up-workspace",
        exported_at="2026-01-02T03:04:05Z",
        peer_ids={"alex": "peer-one"},
    )
    expected = (
        "# honcho-export v1\n"
        "# source: http://127.0.0.1:8001 workspace=made-up-workspace exported_at=2026-01-02T03:04:05Z\n"
        "# Flip [ ] to [x] to approve a fact (you may edit the text after '|'). Unchecked lines are ignored.\n"
        "\n"
        "[person:alex]\n"
        "# peer=peer-one conclusions=2\n"
        "# level=explicit created=2026-12-01T08:00:00Z\n"
        "[ ] c1 | Collects paper kites in the garden\n"
        "# duplicate of c1\n"
        "# level=explicit created=2026-12-03T10:00:00Z\n"
        "[ ] c3 | Owns a purple ladder\n"
    )
    assert got == expected


def test_honcho_export_paginates_readonly_mode_600_and_refuses_overwrite(fake: Any, tmp_path: Path) -> None:
    for i in range(5):
        fake.conclusions.append(
            {
                "id": f"c_{i}",
                "content": f"Fact number {i}",
                "created_at": f"2026-12-0{i + 1}T00:00:00Z",
                "level": "explicit",
                "observer_id": "peer-one",
                "observed_id": "peer-one",
                "session_id": f"s{i}",
            }
        )
    out_file = tmp_path / "review.txt"
    client = HonchoClient(fake.url, "ws-test")
    export_conclusions(
        client,
        peers=[("peer-one", "alex")],
        out_path=out_file,
        url=fake.url,
        workspace="ws-test",
        page_size=2,
        exported_at="2026-01-02T03:04:05Z",
    )

    # Strictly read-only POST /conclusions/list across 3 pages (2 + 2 + 1)
    assert all(m == "POST" and p.endswith("/conclusions/list") for m, p in fake.requests)
    assert len(fake.requests) == 3
    assert [q.get("page") for q in fake.queries] == ["1", "2", "3"]
    assert all(q.get("size") == "2" for q in fake.queries)

    # File created with mode 0600 and contains all 5 facts
    mode = stat.S_IMODE(out_file.stat().st_mode)
    assert mode == 0o600
    body = out_file.read_text(encoding="utf-8")
    for i in range(5):
        assert f"[ ] c_{i} | Fact number {i}" in body

    # Refuses overwrite without force=True
    with pytest.raises(FileExistsError):
        export_conclusions(client, peers=[("peer-one", "alex")], out_path=out_file, url=fake.url, workspace="ws-test")

    # Overwrites cleanly with force=True
    export_conclusions(
        client, peers=[("peer-one", "alex")], out_path=out_file, url=fake.url, workspace="ws-test", force=True
    )
    assert stat.S_IMODE(out_file.stat().st_mode) == 0o600


def test_honcho_import_only_checked_preserves_edits_dry_run_and_idempotent(tmp_path: Path) -> None:
    review = tmp_path / "review.txt"
    review.write_text(
        "# honcho-export v1\n"
        "# source: http://127.0.0.1:8001 workspace=ws exported_at=2026-01-02T03:04:05Z\n"
        "# Flip [ ] to [x] to approve a fact (you may edit the text after '|'). Unchecked lines are ignored.\n"
        "\n"
        "[person:alex]\n"
        "# level=explicit created=2026-12-01T08:00:00Z\n"
        "[ ] c1 | Do not import unchecked fact\n"
        "# level=explicit created=2026-12-02T08:00:00Z\n"
        "[x] c2 | Edited: Owns a green and a purple ladder\n"
        "# level=explicit created=2026-12-03T08:00:00Z\n"
        "[x] c3 | off the record secret should be skipped\n"
        "\n"
        "[person:kid]\n"
        "# level=explicit created=2026-12-04T08:00:00Z\n"
        "[x] c4 | Child fact skipped because store_children=false\n",
        encoding="utf-8",
    )

    reg = _make_registry(tmp_path)
    try:
        # Dry run writes nothing
        dry = import_approved(review, reg, "home", dry_run=True)
        assert dry.imported == 1 and dry.skipped_policy == 2
        assert reg.zone("home").storage is not None
        assert reg.zone("home").storage.scan() == []

        # Real run imports ONLY checked, policy-allowed edited line
        rep = import_approved(review, reg, "home", dry_run=False)
        assert rep.imported == 1 and rep.skipped_existing == 0 and rep.skipped_policy == 2
        events = reg.zone("home").storage.scan(person="alex", kinds=("remember",))
        assert len(events) == 1
        assert events[0].text == "Edited: Owns a green and a purple ladder"
        assert events[0].meta["honcho_id"] == "c2"
        assert events[0].meta["source"] == "honcho_import"

        # Re-run is idempotent via meta.honcho_id
        rep2 = import_approved(review, reg, "home", dry_run=False)
        assert rep2.imported == 0 and rep2.skipped_existing == 1
        assert len(reg.zone("home").storage.scan(person="alex", kinds=("remember",))) == 1

        # A forgotten fact stays forgotten when the same file is imported again
        assert reg.zone("home").storage.tombstone(person="alex", query="ladder") == 1
        rep3 = import_approved(review, reg, "home", dry_run=False)
        assert rep3.imported == 0 and rep3.skipped_existing == 1
        assert reg.zone("home").storage.scan(person="alex", kinds=("remember",)) == []
    finally:
        reg.close()


def test_honcho_import_cli_roundtrip(fake: Any, tmp_path: Path) -> None:
    fake.conclusions.append(
        {
            "id": "c_cli",
            "content": "Paints wooden ducks",
            "created_at": "2026-12-10T00:00:00Z",
            "level": "explicit",
            "observer_id": "alex",
            "observed_id": "alex",
            "session_id": "s1",
        }
    )
    out_file = tmp_path / "cli_review.txt"
    people_file = tmp_path / "people.toml"
    people_file.write_text('[people.alex]\nmatrix = ["@alex:home.example"]\n', encoding="utf-8")
    zones_file = tmp_path / "zones.toml"
    zones_file.write_text(
        'default_zone = "home"\n'
        "[zones.home]\n"
        'engine = "log"\n'
        'readers = ["alex"]\n'
        "[zones.home.location]\n"
        'kind = "local"\n'
        f'path = "{tmp_path / "home.sqlite"}"\n',
        encoding="utf-8",
    )

    rc = main(["export", "--url", fake.url, "--workspace", "ws", "--peers", "alex", "--out", str(out_file)])
    assert rc == 0
    approved_text = out_file.read_text(encoding="utf-8").replace("[ ] c_cli |", "[x] c_cli |")
    out_file.write_text(approved_text, encoding="utf-8")

    rc2 = main(
        [
            "import-approved",
            "--file",
            str(out_file),
            "--zones",
            str(zones_file),
            "--people",
            str(people_file),
            "--zone",
            "home",
        ]
    )
    assert rc2 == 0
    reg = ZoneRegistry.from_config(
        parse_zones_config(
            {
                "default_zone": "home",
                "zones": {
                    "home": {
                        "engine": "log",
                        "readers": ["alex"],
                        "location": {"kind": "local", "path": str(tmp_path / "home.sqlite")},
                    }
                },
            }
        ),
        Roster.from_toml({"people": {"alex": {}}}),
    )
    try:
        assert any("wooden ducks" in t for t in reg.zone("home").memory.search(ALEX, "ducks"))
    finally:
        reg.close()
