"""Zone read isolation (``zone_read`` vectors) against ``librarian_memory.zones``: what a person reads in a turn routed to a zone.

Each vector builds real log-engine zones (a sqlite file each), a roster of the people the household knows, stores the
vector's events directly in each zone's storage (household visibility, so only the zone ACL decides), and reads back
through ``ZoneToolStore.recent`` as the routed zone. ``person: null`` is a guest viewer; a person that is not on the roster
is a viewer the roster does not know (the model's ``roster.known`` check). The expected ``allowed`` is
``ZoneConfig.allows_reader``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as sv

from librarian_memory import memory, people, zones

VECS = sv.load("zone_read")


def _name(pid: int) -> str:
    return f"p{pid}"


@pytest.mark.parametrize("vec", VECS, ids=sv.ids(VECS))
def test_zone_read(vec: dict[str, Any], tmp_path: Path) -> None:
    i, want = vec["input"], vec["expected"]
    roster = people.Roster.from_toml({"people": {_name(p): {} for p in i["roster"]}})
    raw_zones = {
        f"z{z['id']}": {
            "engine": "log",
            "readers": ["*"] if z["wildcard"] else [_name(p) for p in z["readers"]],
            "cross_zone_read": [],
            "allow_person_private": True,
            "location": {"kind": "local", "path": str(tmp_path / f"z{z['id']}.sqlite")},
        }
        for z in i["zones"]
    }
    cfg = zones.parse_zones_config({"default_zone": "z0", "zones": raw_zones})
    reg = zones.ZoneRegistry.from_config(cfg, roster)
    try:
        for entry in i["events"]:
            storage = reg.zone(f"z{entry['zone']}").storage
            assert storage is not None
            for eid in entry["ids"]:
                storage.append(memory.Event(session_id="s", said_by="household", kind="utterance", text=f"evt{eid}"))
        routed = reg.zone(f"z{i['routed']}")
        person = i["person"]
        if person is None:
            viewer = memory.Viewer("guest", local=True, guest=True)
            allowed = routed.config.allows_reader(None, roster)
        else:
            viewer = memory.Viewer(_name(person), local=True)
            # allows_reader itself must refuse a person the roster does not know (no pre-check here)
            allowed = routed.config.allows_reader(people.PersonId(_name(person)), roster)
        read = sorted(int(e.text.removeprefix("evt")) for e in routed.tool_store(roster).recent("s", 100, viewer))
        assert {"allowed": allowed, "read": read} == want
    finally:
        reg.close()
