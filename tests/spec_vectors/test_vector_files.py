"""Structural checks of the committed vectors; they run in the gate without Dafny or any core.

The model-versus-vectors comparison (are these the vectors the model generates?) is ``spec/dafny/generate.sh --check``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vectors as v


@pytest.mark.parametrize("kind", v.KINDS)
def test_vector_file_is_well_formed(kind: str) -> None:
    vecs = v.load(kind)
    assert vecs, f"no {kind} vectors"
    ident = v.ids(vecs)
    assert len(set(ident)) == len(ident), f"duplicate ids in {kind}"
    for vec in vecs:
        assert set(vec) == {"kind", "id", "input", "expected"}, vec["id"]
        assert isinstance(vec["input"], dict) and isinstance(vec["expected"], dict), vec["id"]


def test_no_unlisted_vector_file() -> None:
    on_disk = sorted(p.stem for p in v.VECTOR_DIR.glob("*.jsonl"))
    assert on_disk == sorted(v.KINDS), "a vector file exists that the loader does not know (or the reverse)"


def test_voice_vectors_cover_every_fact_on_personal_and_shared_devices() -> None:
    """Every one of the 30 well-formed fact combinations has an enforce vector on each device, for every switch setting.

    (An earlier generator sampled facts with a stride that was a multiple of 30, so two thirds of the facts, including
    every lower-to-teen one, had no vector and a core ignoring Role.TEEN passed.)
    """
    vecs = v.load("voice_access")
    for dev in ("personal", "shared"):
        seen: dict[tuple[bool, bool, bool, str], set[str]] = {}
        for vec in vecs:
            i = vec["input"]
            if i["mode"] == "enforce" and i["device_profile"] == dev:
                f = i["facts"]
                switches = (i["degrade_on_non_adult"], i["degrade_on_non_owner"], i["raise_on_adult_match"], i["unknown_voice"])
                seen.setdefault(switches, set()).add(repr(sorted(f.items())))
        assert len(seen) == 16, f"{dev}: {len(seen)} switch settings have vectors, expected 16"
        assert all(len(facts) == 30 for facts in seen.values()), f"{dev}: some switch setting lacks a fact combination"
    lowers_to_teen = [
        vec for vec in vecs
        if vec["input"]["mode"] == "enforce" and vec["input"]["device_profile"] == "personal"
        and vec["input"]["facts"]["non_adult"] == "teen" and vec["expected"]["profile"] == "teen"
    ]
    assert lowers_to_teen, "no vector lowers a personal device to teen"


def test_gateway_vectors_cover_every_limit_and_hint_for_every_account_ceiling() -> None:
    seen: set[tuple[str, str | None, bool]] = set()
    for vec in v.load("gateway_resolve"):
        i = vec["input"]
        if i["slot"] == "identified":
            seen.add((i["account"]["ceiling"], i["limit"], i["guest_hint"]))
    ceilings = ("adult", "teen", "household", "guest", "child", "unknown")
    assert seen == {(c, limit, hint) for c in ceilings for limit in (None, "teen", "restricted") for hint in (False, True)}


def test_turn_vectors_cover_private_context_in_every_mode_and_every_device_limit() -> None:
    inputs = [vec["input"] for vec in v.load("turn_decision")]
    assert {(i["mode"], i["guest_hint"]) for i in inputs if i["context_private"]} == {
        (mode, hint) for mode in ("normal", "private", "off_the_record") for hint in (False, True)}
    assert {(i["limit"], i["mode"]) for i in inputs if i["limit"]} == {
        (limit, mode) for limit in ("teen", "restricted") for mode in ("normal", "private", "off_the_record")}


def test_demotion_vectors_probe_every_threshold_at_t_minus_1_t_and_t_plus_1() -> None:
    """A `<` flipped to `<=` on any of the three thresholds must change some vector's expected states."""
    probed: dict[str, dict[int, set[int]]] = {"demote_below": {}, "demote_hard_below": {}, "identify_min_score": {}}
    for vec in v.load("demotion"):
        c = vec["input"]["config"]
        scores = {e["score"] for e in vec["input"]["events"] if e.get("score") is not None}
        for key in probed:
            if c[key] is not None:
                probed[key].setdefault(c[key], set()).update(scores)
    for key, by_threshold in probed.items():
        full = [t for t, sc in by_threshold.items() if {t, *([t - 1] if t >= 1 else []), *([t + 1] if t < 1000 else [])} <= sc]
        assert len(full) >= 3, f"{key}: only thresholds {sorted(full)} are probed at t-1, t and t+1"
    assert any(c.get("mixed") for vec in v.load("demotion") for c in vec["input"]["events"] if c["ev"] == "check"), "no mixed check"
