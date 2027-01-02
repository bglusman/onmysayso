"""core-py against the model-generated vectors (``spec/vectors``), in process.

``turn_decision`` and ``gateway_resolve`` go through the real ``decide_turn``, ``offered_tools``, ``dispatch_tool`` and
``may_use_hosted`` (``spec_adapter.py``); ``home_request`` through ``dispatch_tool`` into the real ``HomeTool`` with a fake Home Assistant;
``voice_access`` through ``resolve_access`` from the voice library, with the model's abstract facts turned into real ``Decision``
objects. ``attested_caps``, ``demotion`` and ``reauth`` have their own files. ``tests/conformance/household/test_spec_vectors.py``
runs ``turn_decision`` through the WebSocket protocol, which is how a core in another language is checked.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_tools.home import HomeTool
from onmysayso_tools.outside import TurnOutside
from onmysayso_voice.speakerid.access import (
    DeviceProfile,
    IdentityConfig,
    IdentityMode,
    UnknownVoice,
    resolve_access,
)
from onmysayso_voice.speakerid.policy import Decision, Evidence, Policy, Role, Tier, WindowEvidence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_adapter as sa
import vectors as sv
from household.authority import dispatch_tool
from household.policy import decide_turn

TURN = sv.load("turn_decision")
RESOLVE = sv.load("gateway_resolve")
HOME = sv.load("home_request")
VOICE = sv.load("voice_access")
GAPS = sv.known_gaps(sa.IN_PROCESS_GAPS, {*TURN[0]["expected"], *HOME[0]["expected"]})


def test_known_gaps_name_real_vectors() -> None:
    assert set(GAPS) <= {v["id"] for v in TURN + RESOLVE + HOME}


@pytest.mark.parametrize("vec", TURN, ids=sv.ids(TURN))
def test_turn_decision(vec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    i = vec["input"]
    sv.check(vec, sa.observe(sa.device_decision(i), prefer_hosted=i["prefer_hosted"], monkeypatch=monkeypatch), GAPS)


@pytest.mark.parametrize("vec", RESOLVE, ids=sv.ids(RESOLVE))
def test_gateway_resolve(vec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    i = vec["input"]
    sv.check(vec, sa.observe(sa.gateway_decision(i), prefer_hosted=i["prefer_hosted"], monkeypatch=monkeypatch), GAPS)


# ------------------------------------------------------------------------------------------------ questions to the home
HOME_NAMES = [("Office lamp", "light"), ("Alex", "person"), ("Alex Phone Geocoded Location", "sensor"), ("Front door", "lock")]
HOME_REQUESTS = {
    "device": "turn on the office lamp",
    "person": "where is Alex",
    "person_sensor": "what is the Alex Phone Geocoded Location",
    "lock": "unlock the front door",
}


@pytest.mark.parametrize("vec", HOME, ids=sv.ids(HOME))
def test_home_request(vec: dict[str, Any]) -> None:
    i = vec["input"]
    asked: list[str] = []

    class Ha:
        def converse(self, request: str) -> dict[str, Any]:
            asked.append(request)
            return {"ok": True, "speech": "ok", "targets": []}

    home = HomeTool(Ha())  # type: ignore[arg-type]
    home.names, home.screen_names = list(HOME_NAMES), []
    d = decide_turn(ceiling=i["ceiling"], user=i["user"], mode="normal", guest_hint=i["guest_hint"])
    ctx = SimpleNamespace(assistant=SimpleNamespace(home=home), outside=TurnOutside())
    out = dispatch_tool("home_assistant", {"request": HOME_REQUESTS[i["about"]]}, ctx, decision=d)  # type: ignore[arg-type]
    assert out.startswith("done") == bool(asked) and (asked or out.startswith("refused")), out
    sv.check(vec, {"answered": bool(asked)}, GAPS)


# ------------------------------------------------------------------------------------------------ voice access
_OWNER = "Olive"  # the personal device's enrolled owner
_ADULT = "Adam"  # another enrolled adult
_KID = "Kid"
_TEEN = "Teen1"


def _decision(facts: dict[str, Any]) -> tuple[Decision, dict[str, Role]]:
    roles = {_OWNER: Role.ADULT, _ADULT: Role.ADULT, _KID: Role.CHILD, _TEEN: Role.TEEN}
    plausible: list[str] = []
    windows: tuple[WindowEvidence, ...] = ()
    if facts["owner_absent"]:
        # A clean (high snr) window whose owner score is far below the threshold: "clearly not the owner".
        windows = (WindowEvidence(scores=((_OWNER, 0.0),), rms=0.1, seconds=2.0, snr_db=30.0),)
    if facts["adult_pure"]:
        label = _ADULT if facts["other_adult"] else _OWNER
        plausible.append(label)
        tier = Tier.ADULT
    else:
        label = None
        tier = Tier.RESTRICTED
    non_adult = facts["non_adult"]
    if non_adult == "child":
        plausible.append(_KID)
    elif non_adult == "teen":
        plausible.append(_TEEN)
        if not facts["adult_pure"]:
            tier = Tier.TEEN
    evidence = Evidence(windows=windows, adult_pure=bool(facts["adult_pure"]))
    return Decision(label, tier, 0.9, 0.5, "ok", tuple(plausible), evidence), roles


@pytest.mark.parametrize("vec", VOICE, ids=sv.ids(VOICE))
def test_voice_access(vec: dict[str, Any]) -> None:
    i, want = vec["input"], vec["expected"]
    d, roles = _decision(i["facts"])
    cfg = IdentityConfig(
        mode=IdentityMode(i["mode"]),
        device_profile=DeviceProfile(i["device_profile"]),
        degrade_on_non_adult=i["degrade_on_non_adult"],
        degrade_on_non_owner=i["degrade_on_non_owner"],
        raise_on_adult_match=i["raise_on_adult_match"],
        unknown_voice=UnknownVoice(i["unknown_voice"]),
        owner=_OWNER,
        standing={_ADULT: i["facts"]["standing"], _OWNER: i["facts"]["standing"]},
    )
    applied = resolve_access(cfg, d, roles, Policy()).applied
    # `voice`: the voice changed the turn (basis voice_lower or voice_raise) rather than leaving the device's own profile.
    got = {"profile": applied.profile, "caps": sa.cap_names(applied.caps), "voice": applied.basis in ("voice_lower", "voice_raise")}
    assert got == want
