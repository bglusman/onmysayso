"""Exhaustive decision-table test pinning today's turn-authority behaviour before refactoring.

Calls ONLY the real production functions — no copied policy logic:
- ``household.policy.decide_turn`` and ``TurnDecision.with_own_memory`` / ``.logs_text`` / ``.own_private_reader`` /
  ``.keeps_to_self`` / ``.private_turn`` / ``.no_store`` / ``.guest`` / ``.child`` / ``.allows``
- ``household.authority.select_turn_models``, ``may_use_hosted``, ``offered_tools``, ``may_set_listening``,
  and ``mcp_refusal`` (via ``offered_tools``)
- ``household.memory_view.memory_for_turn`` (``TurnMemoryView`` / ``NoMemoryView``: ``profile``, ``search``,
  ``can_store``, ``append``)
- ``household.timers.timer_scope``

Regenerating the checked-in expected table after an intentional behaviour change::

    uv run python core-py/tests/test_decision_table.py --write

Then inspect ``git diff --no-ext-diff core-py/tests/decision_table.expected.json`` carefully.

When a decision changes without regenerating, ``test_decision_table_matches_expected`` reports:
- the total number of changed input combinations,
- each ``(old -> new)`` transition with only the decision fields that changed, and
- the exact input combinations affected, merged into compact product terms.

Axes in the Cartesian product (3,456 combinations):
- ``ceiling``: ``adult``, ``teen``, ``household``, ``guest``, ``child``, ``unknown``
- ``guest``: ``False``, ``True`` (passed as ``guest_hint`` to ``decide_turn``)
- ``mode``: ``normal``, ``private``, ``off_the_record``
  (``TurnDecision.__post_init__`` only accepts ``MODES``; there is no separate ``private=True, off_the_record=True``)
- ``gw``: ``device`` (non-gateway, ``user="Alice"``), ``gw_all`` (gateway ``IDENTIFIED`` with full ``PROFILES["adult"]``),
  ``gw_no_hh`` (gateway ``IDENTIFIED`` with default ``PROFILES["adult"] & ~HIGH_HARM``)
- ``prefer_hosted``: ``False``, ``True``
- ``local_is_private``: ``False``, ``True``
- ``memory_write``: ``False``, ``True`` (``True`` calls ``decision.with_own_memory()``; ``False`` masks
  ``~Cap.MEMORY_WRITE`` on gateway only — on non-gateway turns ``False`` has no effect except for a non-guest ``child``)
- ``zone_can_store``: ``False``, ``True`` (passed to ``select_turn_models`` and returned by the stub backend's ``can_store``)
- ``unsure_whose``: ``False``, ``True`` (passed to ``select_turn_models`` and ``memory_for_turn``)

Decided inline in brain.py, not pinned; extract in the refactor:
- The ``storable`` gate (``not state.smoke and not no_store and not guest and access.allows(Cap.MEMORY_WRITE)``),
  ``may_log()``, and the ``memory_view.append`` guard. The derived ``may_store`` column was removed; the table records
  ``view_can_store`` from ``mem.can_store`` directly.
- Event visibility (``turn_visibility()``: ``"person"`` when ``private_turn``, ``keeps_to_self``, or
  ``private_context``, else ``"household"``). The table passes a default-visibility ``Event`` as wiring only and
  records ``decision.keeps_to_self`` directly.
- When ``disallow_private_reads()`` is called (``if not models.viewer_local``).
- When ``private_reader`` is passed to ``memory_for_turn`` (``agent_user if decision.own_private_reader else None``).
  Kept in the test solely as wiring to call ``memory_for_turn`` so ``mem.profile`` matches ``models.viewer_local``.
- The request-log gate (``keeps_all or storable`` + ``may_trace()`` + ``may_log()``). ``logs_text`` records
  ``decision.logs_text`` directly, which ``brain.py`` never reads.

Gaps / decisions not reachable without editing production code (or outside this product):
- ``resolve_turn_models`` does not exist; the real function in ``household/authority.py`` is ``select_turn_models``.
- ``private=True`` and ``off_the_record=True`` cannot be combined: ``MODES`` is ``("normal", "private", "off_the_record")``.
- Storage checks disagree in three places, all exposed by recording ``view_can_store``, ``append_fwd``, and ``warn``:
  1. ``select_turn_models`` (``warn``) checks ``not no_store and not guest and MEMORY_WRITE and not unsure_whose and zone_can_store``.
  2. ``TurnMemoryView.can_store`` (``view_can_store``, used by ``brain.py``'s ``may_log()``) ignores ``unsure_whose``.
  3. ``TurnMemoryView.append`` (``append_fwd``) checks ``unsure_whose`` but does NOT call ``policy.can_store``
     (real ``ZoneStore.append`` re-checks store policy in the backend). ``_StubMemoryBackend.append`` raises on
     ``no_store``/``guest`` and returns ``0`` without incrementing ``appended`` when ``can_store`` is ``False``, while
     still counting ``forwarded`` so ``append_fwd`` keeps meaning "the view forwarded the write".
- ``context_private=True`` is set dynamically in ``HouseholdAgent.run_turn`` from memory contents (``_holds_private``),
  not by ``decide_turn``, so it is not in this static product.
- ``has_local=False`` is accepted by ``select_turn_models`` but ``HouseholdBrain`` always configures ``self._local_llm``.
- Gateway ``SlotState.DEMOTED`` / ``SlotState.NONE``, ``limit`` (``"teen"`` / ``"restricted"``), non-gateway
  ``user=None``, unrecognized ``ceiling`` strings, mid-turn withdrawal (``still_valid=False``), ``mcp.closed_by``,
  ``skills`` (``skill_refusal``), remote memory backends (``_is_remote``), ``smoke``, ``debug.save_everyone``, and
  ``TurnAccess.only_lower`` / ``restore_via_factor`` are outside this product.
- ``Cap.PRIVACY_OVERRIDE``, ``Cap.PURCHASES``, and ``Cap.HOSTED_AUDIO`` appear in ``caps`` but have no gate in
  ``core-py/household/``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EXPECTED_PATH = HERE / "decision_table.expected.json"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from household.authority import (  # noqa: E402
    may_set_listening,
    may_use_hosted,
    offered_tools,
    select_turn_models,
)
from household.gateway import SlotState, SlotView  # noqa: E402
from household.mcp_config import McpServerConfig, McpToolConfig, Users, Who  # noqa: E402
from household.memory_view import ConnectionHistory, memory_for_turn  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.timers import timer_scope  # noqa: E402
from onmysayso_memory.memory import Event, MemoryPolicy, Viewer  # noqa: E402
from onmysayso_programs.types import ProgramLimits  # noqa: E402
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap  # noqa: E402

AXES: dict[str, tuple[Any, ...]] = {
    "ceiling": ("adult", "teen", "household", "guest", "child", "unknown"),
    "guest": (False, True),
    "mode": ("normal", "private", "off_the_record"),
    "gw": ("device", "gw_all", "gw_no_hh"),
    "prefer_hosted": (False, True),
    "local_is_private": (False, True),
    "memory_write": (False, True),
    "zone_can_store": (False, True),
    "unsure_whose": (False, True),
}
AXIS_NAMES: tuple[str, ...] = tuple(AXES)
INPUT_COMBOS: tuple[tuple[Any, ...], ...] = tuple(itertools.product(*(AXES[k] for k in AXIS_NAMES)))
ALL_VALUES: tuple[frozenset[Any], ...] = tuple(frozenset(AXES[k]) for k in AXIS_NAMES)

# Short key aliases used only for compact human-readable display in the expected table.
_KEY_ALIAS: dict[str, str] = {
    "ceiling": "ceiling",
    "guest": "guest",
    "mode": "mode",
    "gw": "gw",
    "prefer_hosted": "prefer_hosted",
    "local_is_private": "local_is_private",
    "memory_write": "mem_w",
    "zone_can_store": "zone",
    "unsure_whose": "unsure",
}
_ALIAS_TO_KEY: dict[str, str] = {v: k for k, v in _KEY_ALIAS.items()}


class _StubBody:
    """Minimal stand-in for an optional tool provider passed to ``offered_tools``."""

    def __init__(self) -> None:
        self.offered: dict[str, Any] = {}

    def schema(self, **kw: Any) -> dict[str, Any]:
        self.offered = kw
        return {}


class _StubMcpOffer:
    def __init__(self, server: McpServerConfig, tool: McpToolConfig) -> None:
        self.server = server
        self.tool = tool
        self.name = tool.offered_as

    def schema(self) -> dict[str, Any]:
        return {}


class _StubMcp:
    """Two representative MCP tools covering Who.ADULTS (local read) and Who.FAMILY (outside change)."""

    closed_by: frozenset[str] = frozenset()
    place = "home"
    _offers = (
        _StubMcpOffer(
            McpServerConfig(name="in", tools=(), outside=False),
            McpToolConfig(name="read", offered_as="mcp_adults_in", users=Users(Who.ADULTS), changes=False),
        ),
        _StubMcpOffer(
            McpServerConfig(name="out", tools=(), outside=True),
            McpToolConfig(name="act", offered_as="mcp_family_out_chg", users=Users(Who.FAMILY), changes=True),
        ),
    )

    def offers(self) -> tuple[_StubMcpOffer, ...]:
        return self._offers


class _StubMemoryBackend:
    """In-memory stub backend for ``MemoryPolicy``.

    Returns a sentinel private profile iff ``viewer.local``, records the ``scope`` passed to ``search``, and mirrors a
    real store's ``append`` contract: raises ``ValueError`` on ``no_store``/``guest`` events and returns ``0`` without
    incrementing ``appended`` when ``can_store`` is ``False``. ``forwarded`` counts every ``append`` call that reached
    the backend, so ``append_fwd`` keeps meaning "the view forwarded the write".
    """

    name = "stub"

    def __init__(self, *, can_store_value: bool) -> None:
        self._can_store = can_store_value
        self.forwarded = 0
        self.appended = 0
        self.last_search_scope: str | None = None

    def can_store(self, _event: Event) -> bool:
        return self._can_store

    def append(self, event: Event) -> int:
        if event.no_store or event.guest:
            raise ValueError("no_store and guest events must not reach a backend")
        self.forwarded += 1
        if not self._can_store:
            return 0
        self.appended += 1
        return self.appended

    def recent(self, _session_id: str, _n: int, _viewer: Viewer) -> list[Event]:
        return []

    def search(
        self, _query: str, _viewer: Viewer, scope: str = "person", _limit: int = 5, _session_id: str | None = None
    ) -> list[Event]:
        self.last_search_scope = scope
        return []

    def profile(self, viewer: Viewer, _max_chars: int = 1500) -> str:
        return "private-sentinel" if viewer.local else ""

    def forget(self, _selector: dict[str, Any], _viewer: Viewer) -> int:
        return 0

    def health(self) -> str:
        return "ok"

    def capabilities(self) -> dict[str, bool]:
        return {"semantic_search": False, "dialectic": False, "remote": False}


def _close_policy(policy: MemoryPolicy) -> None:
    policy.flush()
    policy.close()
    policy._worker.join(timeout=2.0)


def _warning_tag(text: str) -> str:
    if not text:
        return "none"
    if "kept for you locally" in text:
        return "kept"
    if "nothing is kept locally" in text:
        return "not_kept"
    return f"other:{text}"


def _format_val(val: Any) -> str:
    if isinstance(val, bool):
        return "T" if val else "F"
    return str(val)


def _parse_val(axis: str, token: str) -> Any:
    if isinstance(AXES[axis][0], bool):
        if token == "T":
            return True
        if token == "F":
            return False
        raise ValueError(f"invalid bool token {token!r} for axis {axis!r}")
    if token not in AXES[axis]:
        raise ValueError(f"invalid value {token!r} for axis {axis!r}; expected one of {AXES[axis]}")
    return token


def _merge_cubes(rows: Iterable[tuple[Any, ...]]) -> list[tuple[frozenset[Any], ...]]:
    """Greedily merge adjacent input tuples into disjoint product terms for compact display only."""
    cubes: list[tuple[frozenset[Any], ...]] = [tuple(frozenset([v]) for v in r) for r in sorted(rows, key=_sort_key)]
    changed = True
    while changed:
        changed = False
        new_cubes: list[tuple[frozenset[Any], ...]] = []
        used = [False] * len(cubes)
        for i, ci in enumerate(cubes):
            if used[i]:
                continue
            cur = ci
            for j in range(i + 1, len(cubes)):
                if used[j]:
                    continue
                cj = cubes[j]
                diffs = [k for k in range(len(cur)) if cur[k] != cj[k]]
                if len(diffs) == 1:
                    k = diffs[0]
                    merged = list(cur)
                    merged[k] = cur[k] | cj[k]
                    cur = tuple(merged)
                    used[j] = True
                    changed = True
            new_cubes.append(cur)
        cubes = new_cubes
    return cubes


def _sort_key(combo: tuple[Any, ...]) -> tuple[int, ...]:
    return tuple(AXES[axis].index(val) for axis, val in zip(AXIS_NAMES, combo, strict=True))


def _format_cube(cube: tuple[frozenset[Any], ...]) -> str:
    parts: list[str] = []
    for axis, values, domain in zip(AXIS_NAMES, cube, ALL_VALUES, strict=True):
        alias = _KEY_ALIAS[axis]
        if values == domain:
            parts.append(f"{alias}=*")
        elif len(values) == 1:
            (only,) = values
            parts.append(f"{alias}={_format_val(only)}")
        else:
            ordered = [v for v in AXES[axis] if v in values]
            parts.append(f"{alias}={{{','.join(_format_val(v) for v in ordered)}}}")
    return " ".join(parts)


def _expand_cube(expr: str) -> list[tuple[Any, ...]]:
    tokens = expr.split()
    if len(tokens) != len(AXIS_NAMES):
        raise ValueError(f"expected {len(AXIS_NAMES)} tokens in cube {expr!r}, got {len(tokens)}")
    per_axis: dict[str, tuple[Any, ...]] = {}
    for tok in tokens:
        alias, sep, raw = tok.partition("=")
        if not sep or alias not in _ALIAS_TO_KEY:
            raise ValueError(f"bad cube token {tok!r} in {expr!r}")
        axis = _ALIAS_TO_KEY[alias]
        if axis in per_axis:
            raise ValueError(f"duplicate axis {axis!r} in {expr!r}")
        if raw == "*":
            per_axis[axis] = AXES[axis]
        elif raw.startswith("{") and raw.endswith("}"):
            per_axis[axis] = tuple(_parse_val(axis, v) for v in raw[1:-1].split(","))
        else:
            per_axis[axis] = (_parse_val(axis, raw),)
    return list(itertools.product(*(per_axis[axis] for axis in AXIS_NAMES)))


def _decision_key(decision: Mapping[str, Any]) -> str:
    return json.dumps(decision, sort_keys=True, separators=(",", ":"))


def _evaluate_all() -> dict[tuple[Any, ...], dict[str, Any]]:
    """Run the real production decision functions across every input combination."""
    mcp = _StubMcp()
    program_limits = ProgramLimits()
    policies: dict[bool, tuple[MemoryPolicy, _StubMemoryBackend]] = {}
    for can_store_val in (False, True):
        backend = _StubMemoryBackend(can_store_value=can_store_val)
        policies[can_store_val] = (MemoryPolicy(backend), backend)

    results: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        for combo in INPUT_COMBOS:
            (
                ceiling,
                guest,
                mode,
                gw,
                prefer_hosted,
                local_is_private,
                memory_write,
                zone_can_store,
                unsure_whose,
            ) = combo

            if gw == "device":
                decision = decide_turn(ceiling=ceiling, user="Alice", mode=mode, guest_hint=guest)
            else:
                base_caps = PROFILES["adult"] if gw == "gw_all" else (PROFILES["adult"] & ~HIGH_HARM)
                slot_caps = base_caps if memory_write else (base_caps & ~Cap.MEMORY_WRITE)
                slot = SlotView(
                    account="@a:example.org",
                    state=SlotState.IDENTIFIED,
                    person="Alice",
                    ceiling=ceiling,
                    caps=slot_caps,
                )
                decision = decide_turn(ceiling="unknown", user=None, mode=mode, guest_hint=guest, speaker=slot)

            if memory_write:
                decision = decision.with_own_memory()

            models = select_turn_models(
                decision=decision,
                prefer_hosted=prefer_hosted,
                has_local=True,
                local_is_private=local_is_private,
                unsure_whose=unsure_whose,
                zone_can_store=zone_can_store,
            )
            assert models.use_hosted == may_use_hosted(decision=decision, prefer_hosted=prefer_hosted), (
                f"select_turn_models.use_hosted disagreed with may_use_hosted for {combo}"
            )

            policy, backend = policies[zone_can_store]
            backend.forwarded = 0
            backend.appended = 0
            backend.last_search_scope = None
            policy._window.clear()
            policy.errors.clear()
            agent_user = decision.person or "household"  # wiring
            mem = memory_for_turn(
                policy,
                ConnectionHistory(),
                session_id="s1",
                access=decision.access,
                no_store=decision.no_store,
                guest=decision.guest,
                # wiring only (decided inline in brain.py; see module docstring)
                private_reader=agent_user if decision.own_private_reader else None,
                own_only=decision.own_memory,
                unsure_whose=unsure_whose,
                private=decision.private_turn,
            )
            viewer = Viewer(agent_user, local=models.viewer_local, guest=decision.guest)  # wiring
            priv_mem_visible = mem.profile(viewer) == "private-sentinel"
            assert priv_mem_visible == models.viewer_local, (
                f"memory_view.profile visibility ({priv_mem_visible}) disagreed with "
                f"select_turn_models.viewer_local ({models.viewer_local}) for {combo}"
            )
            mem.search("hello", viewer, scope="household")
            search_scope = backend.last_search_scope

            # Wiring only: ``visibility`` and the ``storable`` gate are decided inline in brain.py (not pinned here).
            ev = Event(session_id="s1", said_by=agent_user, kind="utterance", text="hello")
            view_can_store = mem.can_store(ev)
            mem.append(ev)
            mem.flush()
            assert not policy.errors, f"backend rejected event for {combo}: {policy.errors}"
            append_fwd = backend.forwarded > 0

            home, programs, game, listening, media, recipes = (_StubBody() for _ in range(6))
            offers = offered_tools(
                decision=decision,
                home=home,  # type: ignore[arg-type]
                programs=program_limits,
                questions=game,  # type: ignore[arg-type]
                listening=listening,  # type: ignore[arg-type]
                media=media,  # type: ignore[arg-type]
                recipes=recipes,  # type: ignore[arg-type]
                mcp=mcp,  # type: ignore[arg-type]
            )
            for offer in offers:
                if offer.name == "home_assistant":
                    offer.schema()
            tools = sorted(offer.name for offer in offers)
            assert ("set_listening_mode" in tools) == may_set_listening(decision), (
                f"offered set_listening_mode disagreed with may_set_listening for {combo}"
            )

            timer_owner, timer_quiet = timer_scope(decision=decision)
            caps = [c.name for c in Cap if c in decision.access.caps and c.name is not None]
            results[combo] = {
                "hosted": models.use_hosted,
                "prompt_hosted": models.prompt_is_hosted,
                "priv_mem": priv_mem_visible,
                "keeps_to_self": decision.keeps_to_self,
                "search_scope": search_scope,
                "view_can_store": view_can_store,
                "append_fwd": append_fwd,
                "warn": _warning_tag(models.private_warning),
                "logs_text": decision.logs_text,
                "profile": decision.access.profile,
                "guest": decision.guest,
                "child": decision.child,
                "timer_owner": timer_owner,
                "timer_quiet": timer_quiet,
                "home_locks": home.offered.get("allow_locks"),
                "home_people": home.offered.get("allow_people"),
                "caps": caps,
                "tools": tools,
            }
    finally:
        for policy, _ in policies.values():
            _close_policy(policy)

    return results


def _build_table(actual: Mapping[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, tuple[dict[str, Any], list[tuple[Any, ...]]]] = {}
    for combo, decision in actual.items():
        key = _decision_key(decision)
        if key not in grouped:
            grouped[key] = (decision, [])
        grouped[key][1].append(combo)

    rows: list[dict[str, Any]] = []
    for idx, (_key, (decision, combos)) in enumerate(sorted(grouped.items()), start=1):
        cubes = [_format_cube(c) for c in _merge_cubes(combos)]
        rows.append({"id": idx, "decision": decision, "inputs": sorted(cubes)})

    return {
        "schema": 1,
        "axes": {k: list(v) for k, v in AXES.items()},
        "combos": len(actual),
        "distinct_outcomes": len(rows),
        "rows": rows,
    }


def _serialize_table(table: Mapping[str, Any]) -> str:
    """Format one compact JSON object per distinct outcome row for clean git diffs."""
    lines = [
        "{",
        f'  "schema": {json.dumps(table["schema"])},',
        f'  "axes": {json.dumps(table["axes"])},',
        f'  "combos": {json.dumps(table["combos"])},',
        f'  "distinct_outcomes": {json.dumps(table["distinct_outcomes"])},',
        '  "rows": [',
    ]
    rows = table["rows"]
    for i, row in enumerate(rows):
        comma = "," if i < len(rows) - 1 else ""
        lines.append(f"    {json.dumps(row, separators=(',', ':'))}{comma}")
    lines.extend(["  ]", "}"])
    return "\n".join(lines) + "\n"


def _load_expected(path: Path = EXPECTED_PATH) -> dict[tuple[Any, ...], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("axes") != {k: list(v) for k, v in AXES.items()}:
        raise AssertionError("expected table axes do not match AXES in test_decision_table.py; regenerate with --write")

    expected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in data["rows"]:
        decision = row["decision"]
        for expr in row["inputs"]:
            for combo in _expand_cube(expr):
                if combo in expected:
                    raise AssertionError(f"duplicate input combination {combo} in row id={row['id']} of {path.name}")
                expected[combo] = decision

    missing = set(INPUT_COMBOS) - set(expected)
    extra = set(expected) - set(INPUT_COMBOS)
    if missing or extra:
        raise AssertionError(
            f"expected table does not partition AXES: {len(missing)} missing, {len(extra)} extra combinations"
        )
    return expected


def _format_diff_report(
    expected: Mapping[tuple[Any, ...], dict[str, Any]],
    actual: Mapping[tuple[Any, ...], dict[str, Any]],
) -> str:
    """Group changed combinations by their changed-field diff and show which inputs changed."""
    transitions: dict[str, tuple[dict[str, tuple[Any, Any]], list[tuple[Any, ...]]]] = {}
    total_changed = 0
    total_combos = len(expected)
    for combo in sorted(expected, key=_sort_key):
        exp = expected[combo]
        act = actual[combo]
        if exp == act:
            continue
        total_changed += 1
        all_keys = sorted(set(exp) | set(act))
        field_diffs = {k: (exp.get(k), act.get(k)) for k in all_keys if exp.get(k) != act.get(k)}
        tkey = json.dumps(field_diffs, sort_keys=True, separators=(",", ":"))
        if tkey not in transitions:
            transitions[tkey] = (field_diffs, [])
        transitions[tkey][1].append(combo)

    lines = [
        f"decision table changed for {total_changed}/{total_combos} combinations "
        f"across {len(transitions)} diff(s):",
    ]
    for i, (_tkey, (field_diffs, combos)) in enumerate(sorted(transitions.items()), start=1):
        lines.append(f"  [{i}] {len(combos)} combination(s):")
        for field_name, (old, new) in field_diffs.items():
            lines.append(f"      {field_name}: {old!r} -> {new!r}")
        lines.append("      inputs:")
        for cube in sorted(_format_cube(c) for c in _merge_cubes(combos)):
            lines.append(f"        {cube}")
    lines.append("If intentional, regenerate with: uv run python core-py/tests/test_decision_table.py --write")
    return "\n".join(lines)


def test_decision_table_matches_expected() -> None:
    expected = _load_expected()
    actual = _evaluate_all()
    if actual != expected:
        raise AssertionError(_format_diff_report(expected, actual))


def test_cube_formatter_and_diff_report_are_exact() -> None:
    sample = INPUT_COMBOS[:2]
    assert {c for expr in (_format_cube(cube) for cube in _merge_cubes(sample)) for c in _expand_cube(expr)} == set(
        sample
    )
    baseline = {c: {"hosted": False, "warn": "none"} for c in sample}
    mutated = {sample[0]: {"hosted": True, "warn": "none"}, sample[1]: {"hosted": False, "warn": "none"}}
    report = _format_diff_report(baseline, mutated)
    assert "1/" in report
    assert "hosted: False -> True" in report
    assert "unsure=F" in report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or regenerate decision_table.expected.json")
    parser.add_argument("--write", action="store_true", help=f"Overwrite {EXPECTED_PATH}")
    args = parser.parse_args()
    actual = _evaluate_all()
    table = _build_table(actual)
    if args.write:
        EXPECTED_PATH.write_text(_serialize_table(table), encoding="utf-8")
        print(
            f"Wrote {EXPECTED_PATH}: {table['combos']} combinations, "
            f"{table['distinct_outcomes']} distinct outcomes."
        )
    else:
        print(f"{table['combos']} combinations, {table['distinct_outcomes']} distinct outcomes.")
        print("Pass --write to regenerate the checked-in table.")


if __name__ == "__main__":
    _main()
