"""Unit tests for ``home_assistant`` wiring in ``core-py/household``."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_programs.schema import PROGRAM_TOOL
from onmysayso_protocol import messages as m
from onmysayso_tools.ha import HaClient
from onmysayso_tools.home import HOME_TOOL, REFUSED_LOCKS, HomeTool
from onmysayso_tools.tools import BY_NAME, ToolContext
from onmysayso_voice.speakerid.access import Cap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import TOOL_CAP, cap_for_tool, dispatch_tool, offered_tools  # noqa: E402
from household.config import AttestedAccount, GatewayConfig, parse_config  # noqa: E402
from household.gateway import GatewayRegistry  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


class _FakeHA(HaClient):
    """In-memory HaClient recording every request without network I/O."""

    def __init__(self) -> None:
        super().__init__(token="ha-tok", url="http://127.0.0.1:18123", dry_run=False)
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.requests.append((method, path, body))
        if method == "GET" and path == "/api/states":
            return [
                {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Light"}},
                {"entity_id": "cover.garage_door", "attributes": {"friendly_name": "Garage Door"}},
                {"entity_id": "lock.front_door", "attributes": {"friendly_name": "Front Door"}},
            ]
        text = (body or {}).get("text", "") if isinstance(body, dict) else ""
        return {
            "response": {
                "response_type": "action_done",
                "speech": {"plain": {"speech": f"Executed: {text}"}},
                "data": {"success": []},
            }
        }

    @property
    def conversation_calls(self) -> list[dict[str, Any]]:
        return [b for m_, p, b in self.requests if m_ == "POST" and p == "/api/conversation/process" and b is not None]


def _make_ctx(tmp_path: Path, home: HomeTool | None, *, user: str = "Alice") -> tuple[ToolContext, MemoryPolicy]:
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    assistant = SimpleNamespace(home=home)
    ctx = ToolContext(assistant, mem, user, "s1")
    return ctx, mem


def _raw_cfg(tmp_path: Path, ha_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ha_cfg: dict[str, Any] = {"url": "http://127.0.0.1:18123", "token": "ha-tok"}
    if ha_extra:
        ha_cfg.update(ha_extra)
    return {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [
            {"device_id": "hh-alice", "token_sha256": _sha("alice-tok"), "user": "Alice", "ceiling": "adult"}
        ],
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local"},
        "ha": ha_cfg,
    }


def _attested_decision(grant: str | tuple[str, ...]) -> TurnDecision:
    reg = GatewayRegistry(
        {"@alice:example.org": AttestedAccount(person="Alice", ceiling="adult")},
        GatewayConfig(attested_adult_caps=grant),
    )
    reg.identify("@alice:example.org", score=0.9, method="both")
    return decide_turn(
        ceiling="unknown",
        user=None,
        mode="normal",
        guest_hint=False,
        speaker=reg.view_for("@alice:example.org"),
    )


# -------------------------------------------------------------------- config & TOOL_CAP


def test_ha_home_tool_config_defaults_and_validation(tmp_path: Path) -> None:
    cfg_default = parse_config(_raw_cfg(tmp_path))
    assert cfg_default.ha.home_tool is False
    assert cfg_default.ha.home_refresh_s == 600.0

    cfg_on = parse_config(_raw_cfg(tmp_path, {"home_tool": True, "home_refresh_s": 120}))
    assert cfg_on.ha.home_tool is True
    assert cfg_on.ha.home_refresh_s == 120.0

    with pytest.raises(ValueError, match="home_tool"):
        parse_config(_raw_cfg(tmp_path, {"home_tool": "yes"}))
    with pytest.raises(ValueError, match="home_refresh_s"):
        parse_config(_raw_cfg(tmp_path, {"home_refresh_s": 0}))
    with pytest.raises(ValueError, match="home_refresh_s"):
        parse_config(_raw_cfg(tmp_path, {"home_refresh_s": True}))


def test_tool_cap_includes_home_assistant_with_device_control() -> None:
    assert set(TOOL_CAP) == set(BY_NAME) | {HOME_TOOL, PROGRAM_TOOL, "questions_game", "set_listening_mode", "media", "recipe"}
    assert TOOL_CAP[HOME_TOOL] == Cap.DEVICE_CONTROL
    assert cap_for_tool(HOME_TOOL) == Cap.DEVICE_CONTROL


# -------------------------------------------------------------------- restricted speakers: refused & not offered


def test_restricted_speakers_are_neither_offered_nor_dispatched_home_assistant(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)
    home.refresh()
    ha.requests.clear()

    reg = GatewayRegistry(
        {"@alice:example.org": AttestedAccount(person="Alice", ceiling="adult")},
        GatewayConfig(demote_below=0.15, demote_after_consecutive=1),
    )
    reg.identify("@alice:example.org", score=0.9, method="voice")
    reg.begin_turn("t1", m.TurnSpeaker("@alice:example.org", m.InlineSpeakerCheck(score=0.05, mixed=False)))
    demoted_view = reg.view_for("@alice:example.org")
    unlisted_view = reg.view_for("@mallory:example.org")
    missing_view = reg.view_for(None)

    restricted_decisions = [
        ("unknown", decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False)),
        ("child", decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)),
        ("demoted_gw", decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=demoted_view)),
        ("unlisted_gw", decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=unlisted_view)),
        ("missing_gw", decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=missing_view)),
    ]

    ctx, mem = _make_ctx(tmp_path, home)
    try:
        for label, decision in restricted_decisions:
            names = {t.name for t in offered_tools(decision=decision, home=home)}
            assert HOME_TOOL not in names, f"{label} was offered {HOME_TOOL}"
            out = dispatch_tool(HOME_TOOL, {"request": "turn on the kitchen light"}, ctx, decision=decision)
            assert out.startswith("refused:"), (label, out)
        assert ha.requests == []
    finally:
        mem.close()


def test_guests_may_use_the_home_tool_but_never_reach_locks_or_covers(tmp_path: Path) -> None:
    """Guests hold DEVICE_CONTROL (as for office_light) and never LOCKS: lights yes, doors and covers refused."""
    ha = _FakeHA()
    home = HomeTool(ha)
    home.refresh()
    ha.requests.clear()
    ctx, mem = _make_ctx(tmp_path, home)
    seen = 0
    try:
        for label, decision in (
            ("guest_ceiling", decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)),
            ("guest_hint", decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=True)),
        ):
            assert HOME_TOOL in {t.name for t in offered_tools(decision=decision, home=home)}, label
            for text in ("open the garage door", "unlock the front door", "close the blinds"):
                out = dispatch_tool(HOME_TOOL, {"request": text}, ctx, decision=decision)
                assert out.startswith("refused:"), (label, text, out)
            before = len(ha.conversation_calls)
            assert before == seen, label
            assert dispatch_tool(HOME_TOOL, {"request": "turn on the kitchen light"}, ctx, decision=decision).startswith("done:")
            seen = len(ha.conversation_calls)
            assert seen == before + 1, label
    finally:
        mem.close()


# -------------------------------------------------------------------- attested adult grants


def test_attested_adult_default_grant_allows_lights_but_refuses_locks_and_covers(tmp_path: Path) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)
    home.refresh()
    ha.requests.clear()

    decision = _attested_decision("all_but_high_harm")
    tools = offered_tools(decision=decision, home=home)
    home_offers = [t for t in tools if t.name == HOME_TOOL]
    assert len(home_offers) == 1
    desc = home_offers[0].schema()["function"]["description"]
    assert "Kitchen Light" in desc
    assert "Garage Door" not in desc

    ctx, mem = _make_ctx(tmp_path, home)
    try:
        ok = dispatch_tool(HOME_TOOL, {"request": "turn on the kitchen light"}, ctx, decision=decision)
        assert ok.startswith("done:")
        assert len(ha.conversation_calls) == 1
        assert ha.conversation_calls[0]["text"] == "turn on the kitchen light"

        ha.requests.clear()
        for restricted in ("open the garage door", "unlock the front door"):
            out = dispatch_tool(HOME_TOOL, {"request": restricted}, ctx, decision=decision)
            assert out == REFUSED_LOCKS, (restricted, out)
        assert ha.conversation_calls == []

        # Mid-turn identity withdrawal refuses before reaching HA.
        withdrawn = dispatch_tool(
            HOME_TOOL,
            {"request": "turn on the kitchen light"},
            ctx,
            decision=decision,
            still_valid=lambda: False,
        )
        assert withdrawn == "refused: speaker identity was withdrawn"
        assert ha.conversation_calls == []
    finally:
        mem.close()


@pytest.mark.parametrize(
    "grant",
    [
        "all",
        ("LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "LOCKS"),
    ],
)
def test_attested_adult_with_locks_grant_reaches_ha_for_garage_door(
    tmp_path: Path, grant: str | tuple[str, ...]
) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)
    home.refresh()
    ha.requests.clear()

    decision = _attested_decision(grant)
    tools = offered_tools(decision=decision, home=home)
    home_offers = [t for t in tools if t.name == HOME_TOOL]
    assert len(home_offers) == 1
    assert "Garage Door" in home_offers[0].schema()["function"]["description"]

    ctx, mem = _make_ctx(tmp_path, home)
    try:
        out = dispatch_tool(HOME_TOOL, {"request": "open the garage door"}, ctx, decision=decision)
        assert out.startswith("done:")
        assert len(ha.conversation_calls) == 1
        assert ha.conversation_calls[0]["text"] == "open the garage door"
    finally:
        mem.close()


def test_private_and_otr_adult_turns_offer_home_assistant_and_disabled_home_tool_returns_error(
    tmp_path: Path,
) -> None:
    ha = _FakeHA()
    home = HomeTool(ha)

    for mode in ("private", "off_the_record"):
        dec = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
        names = {t.name for t in offered_tools(decision=dec, home=home)}
        assert HOME_TOOL in names and "office_light" in names
        assert HOME_TOOL not in {t.name for t in offered_tools(decision=dec, home=None)}

    ctx_no_home, mem = _make_ctx(tmp_path, None)
    try:
        dec_adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
        out = dispatch_tool(HOME_TOOL, {"request": "turn on the kitchen light"}, ctx_no_home, decision=dec_adult)
        assert out == f"error: unknown tool {HOME_TOOL!r}"
    finally:
        mem.close()


def test_home_tool_refresh_builds_light_room_map_from_ha_areas_and_name_fallback() -> None:
    class _AreasHA(_FakeHA):
        def __init__(self, area_map: dict[str, str]) -> None:
            super().__init__()
            self._area_map = area_map

        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            self.requests.append((method, path, body))
            if method == "GET" and path == "/api/states":
                return [
                    {"entity_id": "light.reading_lamp", "attributes": {"friendly_name": "Reading Lamp"}},
                    {"entity_id": "light.kitchen_ceiling", "attributes": {"friendly_name": "Kitchen Ceiling Light"}},
                    {"entity_id": "light.porch", "attributes": {"friendly_name": "Porch Light"}},
                ]
            if method == "POST" and path == "/api/template":
                return dict(self._area_map)
            return super()._req(method, path, body)

    # Primary source: HA areas (even when the light's name does not contain the room name).
    # Secondary source: name matching against known rooms (from HA areas + seed known_rooms).
    ha = _AreasHA({"light.reading_lamp": "Bedroom"})
    home = HomeTool(ha, known_rooms=("kitchen",))
    home.refresh()
    assert home.device_rooms == {
        "light.reading_lamp": "bedroom",
        "light.kitchen_ceiling": "kitchen",
    }

    # Empty HA areas + no known rooms -> empty map (never invents rooms).
    ha_empty = _AreasHA({})
    home_empty = HomeTool(ha_empty)
    home_empty.refresh()
    assert home_empty.device_rooms == {}
