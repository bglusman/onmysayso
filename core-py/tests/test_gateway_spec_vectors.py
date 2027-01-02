"""core-py's gateway against the model-generated vectors ``attested_caps`` and ``demotion`` (``gateway_resolve`` is in
``test_spec_vectors.py``). Model scores are per-mille integers; core-py scores are floats in 0..1, so scores are divided by 1000.
Nothing here computes an expected value.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_adapter as sa
import vectors as sv
from household.config import AttestedAccount, GatewayConfig
from household.gateway import GatewayRegistry, caps_for
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import Cap

CAPS = sv.load("attested_caps")
DEMOTION = sv.load("demotion")
ACCT = sa.ACCT


def _score(v: int | None) -> float | None:
    return None if v is None else v / 1000.0


@pytest.mark.parametrize("vec", CAPS, ids=sv.ids(CAPS))
def test_attested_caps(vec: dict[str, Any]) -> None:
    i = vec["input"]
    grant = i["account_caps"] if i["account_caps"] is not None else i["attested_adult_caps"]
    assert sa.cap_names(caps_for(sa.grant(grant), i["account_ceiling"])) == vec["expected"]["caps"]


@pytest.mark.parametrize("vec", DEMOTION, ids=sv.ids(DEMOTION))
def test_demotion(vec: dict[str, Any]) -> None:
    c = vec["input"]["config"]
    cfg = GatewayConfig(
        demote_below=c["demote_below"] / 1000.0,
        demote_after_consecutive=c["demote_after_consecutive"],
        demote_hard_below=None if c["demote_hard_below"] is None else c["demote_hard_below"] / 1000.0,
        identify_min_score=c["identify_min_score"] / 1000.0,
    )
    reg = GatewayRegistry({ACCT: AttestedAccount(person="Alice", ceiling="adult")}, cfg)
    states: list[str] = []
    turns = 0
    for ev in vec["input"]["events"]:
        if ev["ev"] == "identify":
            reg.identify(ACCT, score=_score(ev["score"]), method="account")
        elif ev["ev"] == "turn":
            turns += 1
            reg.begin_turn(f"t{turns}", m.TurnSpeaker(ACCT, m.InlineSpeakerCheck(score=_score(ev["score"]), mixed=ev["mixed"])))
        elif ev["ev"] == "check":
            reg.apply_check(f"t{ev['turn']}", ACCT, score=_score(ev["score"]), mixed=ev["mixed"])
        elif ev["ev"] == "regrant":  # what registering a newcomer again does when their role changed
            slot = reg._slots[ACCT]
            assert slot.update_grant(ceiling=slot.ceiling, caps=slot.caps ^ Cap.LOCKS, person=slot.person)
        else:
            raise AssertionError(ev)
        states.append(reg.view_for(ACCT).state.value)
    assert states == vec["expected"]["states"]
