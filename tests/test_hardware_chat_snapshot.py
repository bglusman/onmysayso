"""Root drift test for the versioned core chat snapshot used by ``onmysayso_bench.hardware``.

Lives in ``tests/`` (not ``libs/onmysayso-bench/tests/``) because library tests must run without ``core-py/``.
"""

from __future__ import annotations

from pathlib import Path

from evals.hardware.snapshot import HOW_TO_UPDATE, build_core_prompt_and_tools
from onmysayso_bench import chat_snapshot


def test_core_chat_snapshot_matches_what_core_builds() -> None:
    snap = chat_snapshot.load_snapshot(chat_snapshot.CURRENT_CHAT_SNAPSHOT)
    prompt, tools = build_core_prompt_and_tools()
    assert snap["system_prompt"] == prompt, (
        f"core system prompt drifted from snapshot {chat_snapshot.CURRENT_CHAT_SNAPSHOT}. {HOW_TO_UPDATE}"
    )
    assert snap["tools"] == tools, (
        f"core tool schemas drifted from snapshot {chat_snapshot.CURRENT_CHAT_SNAPSHOT}. {HOW_TO_UPDATE}"
    )
    tool_names = {t["function"]["name"] for t in snap["tools"]}
    assert {"announce", "lists", "alarms", "reminders"} <= tool_names
    assert len(snap["tools"]) == 19


def test_core_chat_snapshot_cases_match_tool_schemas() -> None:
    snap = chat_snapshot.load_snapshot(chat_snapshot.CURRENT_CHAT_SNAPSHOT)
    tool_map = {t["function"]["name"]: t["function"]["parameters"] for t in snap["tools"]}
    total_turns = 0
    for conv_name, turns in snap["conversations"].items():
        for turn in turns:
            total_turns += 1
            for outcome in turn["expected"]:
                if outcome is None:
                    continue
                name = outcome["name"]
                assert name in tool_map, f"{conv_name}/{turn['id']}: unknown tool {name!r}"
                props = tool_map[name].get("properties", {})
                for arg_name in (outcome.get("args") or {}):
                    assert arg_name in props, f"{conv_name}/{turn['id']}: unknown arg {arg_name!r} for {name!r}"
    # Ensure p95 TTFT is computable on the canonical core case set.
    assert total_turns >= 20
    # Ensure compiled conversations work with eval_score.grade_turn.
    _, _, _, _, compiled, digest = chat_snapshot.chat_case_set(chat_snapshot.CURRENT_CHAT_SNAPSHOT)
    assert len(digest) == 16
    assert sum(len(c) for c in compiled.values()) == total_turns


def test_snapshot_cli_refuses_to_overwrite_published_version(tmp_path: Path) -> None:
    from evals.hardware import snapshot as snap_mod

    target = tmp_path / f"{chat_snapshot.CURRENT_CHAT_SNAPSHOT}.json"
    target.write_text("{}", encoding="utf-8")
    rc = snap_mod.main(["--write", str(target), "--version", chat_snapshot.CURRENT_CHAT_SNAPSHOT])
    assert rc == 2
    assert target.read_text(encoding="utf-8") == "{}"
