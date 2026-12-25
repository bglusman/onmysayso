"""Zone routing (``zone_route`` vectors) against ``onmysayso_memory.zones.ZoneRouter``.

The model abstracts regex, time-window and string matching into one hit flag per rule and trigger; this adapter makes
those flags true or false for real: a phrase hit is the rule's phrase in the utterance, an account/device/room hit is
the matching context value, and a window hit is a time window that does or does not contain the turn's time. The
router state (phrase overrides) is the router's own and lives across the turns of one vector.
"""

from __future__ import annotations

import dataclasses
import datetime
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as sv

from onmysayso_memory import zones

VECS = sv.load("zone_route")
BASE = datetime.datetime(2026, 1, 5, 10, 0, tzinfo=datetime.UTC)  # a Monday; every window below is on UTC
ALL_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
ALWAYS = zones.TimeWindow(days=ALL_DAYS, start=(0, 0), end=(23, 59), tz="UTC")
NEVER = zones.TimeWindow(days=ALL_DAYS, start=(0, 0), end=(0, 0), tz="UTC")
# A turn carries one account, one device and one room, so every rule with that trigger kind shares the value: such rules hit
# together (the vectors never ask for a subset). Phrases are per rule, so any subset of them can hit.
ACCOUNT, DEVICE, ROOM = "@acct:example.org", "dev", "room"


def _name(zid: int) -> str:
    return f"z{zid}"


def _rules(specs: list[dict[str, Any]], hits: list[dict[str, bool]]) -> tuple[Any, ...]:
    out = []
    for r, (spec, hit) in enumerate(zip(specs, hits, strict=True)):
        out.append(zones.RoutingRule(
            zone=_name(spec["zone"]),
            phrase=(f"phrase{r}",) if spec["phrase"] else (),
            exit_phrase=(f"exitphrase{r}",) if spec["exit"] else (),
            ttl_minutes=float(spec["ttl_min"]),
            matrix_accounts=(ACCOUNT,) if spec["account"] else (),
            devices=(DEVICE,) if spec["device"] else (),
            rooms=(ROOM,) if spec["room"] else (),
            time_window=(ALWAYS if hit["window_only"] else NEVER) if spec["window_only"] else None,
        ))
    return tuple(out)


def _context(specs: list[dict[str, Any]], turn: dict[str, Any]) -> Any:
    """A TurnContext whose phrase, account, device and room values hit exactly the rules the vector says."""
    hits = turn["hits"]
    for kind in ("account", "device", "room"):
        flags = {hits[r][kind] for r, s in enumerate(specs) if s[kind]}
        assert len(flags) <= 1, f"{kind} rules share one context value, so they must hit together: {flags}"
    words: list[str] = []
    acct = dev = room = ""
    for r, (spec, hit) in enumerate(zip(specs, hits, strict=True)):
        if spec["phrase"] and hit["phrase"]:
            words.append(f"phrase{r}")
        if spec["exit"] and hit["exit"]:
            words.append(f"exitphrase{r}")
        if spec["account"] and hit["account"]:
            acct = ACCOUNT
        if spec["device"] and hit["device"]:
            dev = DEVICE
        if spec["room"] and hit["room"]:
            room = ROOM
    # has_utterance false means no utterance text at all (phrases cannot hit, whatever the flags say).
    utterance = ("please " + " and ".join(words) + " now") if turn["has_utterance"] and words else (
        "hello there" if turn["has_utterance"] else "")
    return zones.TurnContext(
        device=dev, room=room, matrix_account=acct or None, utterance=utterance,
        now=BASE + datetime.timedelta(minutes=turn["now_min"]), session_id=str(turn["session"]) if turn["session"] else "",
    )


@pytest.mark.parametrize("vec", VECS, ids=sv.ids(VECS))
def test_zone_route(vec: dict[str, Any]) -> None:
    cfgj, turns = vec["input"]["config"], vec["input"]["turns"]
    # The vectors come with the rule table in `config.rules` and per-turn hit flags aligned to it.
    specs = cfgj["rules"]
    zmap = {
        _name(z["id"]): zones.ZoneConfig(
            name=_name(z["id"]),
            readers=("*",) if z["wildcard"] else tuple(f"p{k}" for k in range(z["reader_count"])),
        )
        for z in cfgj["zones"]
    }
    base_cfg = zones.ZonesConfig(default_zone=_name(cfgj["default_zone"]), zones=zmap, rules=())
    router = zones.ZoneRouter(base_cfg, clock=lambda: BASE)
    got: list[int] = []
    for turn in turns:
        router.config = dataclasses.replace(base_cfg, rules=_rules(specs, turn["hits"]))
        got.append(int(router.select(_context(specs, turn))[1:]))
    assert got == vec["expected"]["zones"]
