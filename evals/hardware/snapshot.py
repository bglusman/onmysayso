"""Build the canonical real-core system prompt and tool schemas for the hardware benchmark chat snapshot.

Usage:
  uv run python -m evals.hardware.snapshot --check
  uv run python -m evals.hardware.snapshot --write libs/onmysayso-bench/src/onmysayso_bench/chat_snapshots/core-chat-v2.json --version core-chat-v2 --case-set-version chat-core-v2

To issue a new snapshot version when the core's system prompt or tool schemas change:
  1. Write a new file (never overwrite a published version):
       uv run python -m evals.hardware.snapshot \\
         --write libs/onmysayso-bench/src/onmysayso_bench/chat_snapshots/core-chat-v2.json \\
         --version core-chat-v2 --case-set-version chat-core-v2
  2. Review the diff and update cases in the new JSON if any tool names or argument schemas changed.
  3. Bump CURRENT_CHAT_SNAPSHOT in libs/onmysayso-bench/src/onmysayso_bench/chat_snapshot.py.
  4. Run tests/test_hardware_chat_snapshot.py and libs/onmysayso-bench/tests/test_hardware.py.
  5. Note the new snapshot version in docs/BENCHMARKING.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from onmysayso_bench.chat_snapshot import CURRENT_CHAT_SNAPSHOT, load_snapshot, snapshot_path  # noqa: E402
from onmysayso_memory.memory import LogMemory, MemoryPolicy, Viewer  # noqa: E402
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes  # noqa: E402
from onmysayso_tools.ha import OFFICE_LIGHT, OFFICE_LIGHTS, Device, HaClient  # noqa: E402
from onmysayso_tools.home import HomeTool  # noqa: E402

from household.authority import offered_tools, validate_skills  # noqa: E402
from household.brain import HouseholdAgent, _AssistantAdapter, _prompt_place_line, _prompt_room_line  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.skill_spec import SkillRegistry  # noqa: E402
from household.skills import capability_prompt  # noqa: E402

FROZEN_NOW = dt.datetime(2027, 1, 1, 12, 0, tzinfo=dt.UTC)
CANONICAL_USER = "Adult"
CANONICAL_ROOM = "kitchen"
CANONICAL_DEVICES: tuple[Device, ...] = (
    Device(name="Kitchen light", domain="light", entity_id="light.kitchen", can=("brightness",)),
    Device(name="Living room light", domain="light", entity_id="light.living_room", can=("brightness",)),
    Device(name="Office lamp", domain="light", entity_id="light.office_lamp", can=("brightness",)),
    Device(name="Porch light", domain="switch", entity_id="switch.porch"),
)


class _SnapshotHaClient(HaClient):
    """Dry-run HA client returning fixed synthetic devices with zero network calls."""

    def __init__(self) -> None:
        super().__init__(
            token="dry-run-fake-token",
            url="http://127.0.0.1:0",
            dry_run=True,
            allowlist=OFFICE_LIGHTS,
            office_light=OFFICE_LIGHT,
        )

    def exposed_devices(self, limit: int = 80) -> list[Device]:
        return list(CANONICAL_DEVICES[:limit])

    def restricted_names(self) -> list[tuple[str, str]]:
        return []

    def light_areas(self) -> dict[str, str]:
        return {
            "light.kitchen": "kitchen",
            "light.living_room": "living room",
            "light.office_lamp": "office",
        }


HOW_TO_UPDATE = (
    "Do not edit an existing snapshot in place. Run "
    "`uv run python -m evals.hardware.snapshot --write "
    "libs/onmysayso-bench/src/onmysayso_bench/chat_snapshots/<new-version>.json "
    "--version <new-version> --case-set-version <new-case-set-version>`, "
    "review/update conversations for any changed tool schemas, update "
    "CURRENT_CHAT_SNAPSHOT in libs/onmysayso-bench/src/onmysayso_bench/chat_snapshot.py, "
    "and document the new version in docs/BENCHMARKING.md."
)


def build_core_prompt_and_tools() -> tuple[str, list[dict[str, Any]]]:
    """Build the real core system prompt and OpenAI tool schemas for a canonical adult local turn."""
    with tempfile.TemporaryDirectory() as td:
        log_mem = LogMemory(Path(td) / "memory.sqlite")
        try:
            mem = MemoryPolicy(log_mem)
            ha = _SnapshotHaClient()
            home = HomeTool(ha, known_rooms=("kitchen", "living room", "office", "porch"))
            home.refresh()
            assistant = _AssistantAdapter(
                timers=None,  # type: ignore[arg-type]
                ha=ha,
                child=False,
                home=home,
                timezone="UTC",
                room=CANONICAL_ROOM,
            )
            decision = decide_turn(
                ceiling="adult",
                user=CANONICAL_USER,
                mode="normal",
                guest_hint=False,
                place="home",
            )
            routes = [r for r in BUILTIN_ROUTE_NAMES if r != "books"]
            skills = SkillRegistry(load_builtin_routes(routes, target_picker="model"))
            validate_skills(skills)
            available = offered_tools(
                decision=decision,
                home=home,
                skills=skills,
                has_home=True,
                has_open_forecast=True,
            )
            names = {t.name for t in available}
            agent = HouseholdAgent(
                hosted=None,
                local=object(),
                memory=mem,
                assistant=assistant,
                user=CANONICAL_USER,
                local_is_private=True,
            )

            class _TurnLogStub:
                def __init__(self) -> None:
                    self.ms: dict[str, float] = {}

            with patch("onmysayso_tools.agent.now_in_zone", return_value=FROZEN_NOW):
                prompt = (
                    agent.system_prompt(
                        Viewer(CANONICAL_USER, local=True, guest=False),
                        "hello",
                        _TurnLogStub(),
                        hosted=False,
                    )
                    + _prompt_place_line("")
                    + _prompt_room_line(CANONICAL_ROOM)
                    + (" " + extra if (extra := capability_prompt(names)) else "")
                )
            tools = [t.schema() for t in available]
            return prompt, tools
        finally:
            log_mem.db.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check or generate a versioned core chat snapshot.")
    ap.add_argument("--check", action="store_true", help="compare current snapshot against core-py")
    ap.add_argument("--write", type=Path, default=None, help="write a new snapshot JSON file")
    ap.add_argument("--version", default=CURRENT_CHAT_SNAPSHOT, help="snapshot version id")
    ap.add_argument("--case-set-version", default=None, help="case_set_version label")
    a = ap.parse_args(argv)

    prompt, tools = build_core_prompt_and_tools()
    if a.write is not None:
        base = load_snapshot(CURRENT_CHAT_SNAPSHOT) if snapshot_path(CURRENT_CHAT_SNAPSHOT).is_file() else {}
        if a.write.exists() and a.version == CURRENT_CHAT_SNAPSHOT:
            print(f"error: refusing to overwrite published snapshot {a.write}; issue a new --version", file=sys.stderr)
            return 2
        payload = {
            "version": a.version,
            "case_set_version": a.case_set_version or f"chat-{a.version}",
            "frozen_now": FROZEN_NOW.isoformat(),
            "canonical_room": CANONICAL_ROOM,
            "canonical_user": CANONICAL_USER,
            "how_to_update": HOW_TO_UPDATE,
            "system_prompt": prompt,
            "tools": tools,
            "tool_results": base.get("tool_results", {}),
            "conversations": base.get("conversations", {}),
        }
        a.write.parent.mkdir(parents=True, exist_ok=True)
        a.write.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {a.write} ({len(tools)} tools)")
        return 0

    snap = load_snapshot(a.version)
    if snap["system_prompt"] != prompt or snap["tools"] != tools:
        print(f"DRIFT detected vs {a.version}. {HOW_TO_UPDATE}", file=sys.stderr)
        return 1
    print(f"OK: {a.version} matches core-py ({len(tools)} tools)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
