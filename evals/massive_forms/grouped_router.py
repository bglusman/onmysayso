"""Flat vs. grouped routing topology analysis (option-count limits on small local models)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from evals.massive_forms.schema import SCENARIO_TO_GROUP


@dataclass(frozen=True)
class RoutingPlan:
    strategy: str
    total_intents: int
    max_options_per_call: int
    avg_calls_per_turn: float
    groups: int


def analyze_flat_vs_grouped(intents_by_scenario: dict[str, list[str]], *, include_none: bool = True) -> list[RoutingPlan]:
    """Compute exact option-count ceilings and call budgets for flat, grouped (2-round), and batched routing."""
    none = 1 if include_none else 0
    all_intents = [i for items in intents_by_scenario.values() for i in items]
    n_total = len(all_intents)

    grouped: dict[str, list[str]] = defaultdict(list)
    for scenario, items in intents_by_scenario.items():
        grp = SCENARIO_TO_GROUP.get(scenario, "other")
        grouped[grp].extend(items)

    max_group_size = max((len(v) for v in grouped.values()), default=0)
    round1_opts = len(grouped) + none
    max_grouped_opts = max(round1_opts, max_group_size + none)

    # Capped-10 grouped routing: split any group larger than (10 - none) into sub-buckets of at most (10 - none).
    leaf_cap = 10 - none
    oversized_intents = sum(len(v) for v in grouped.values() if len(v) > leaf_cap)
    # Round 1 picks the group; Round 2 picks intent (or sub-bucket for oversized groups, adding Round 3).
    capped_avg_calls = 2.0 + (oversized_intents / n_total if n_total else 0.0)
    capped_max_opts = max(round1_opts, min(max_group_size + none, 10))
    if round1_opts > 10:
        # Round 1 itself exceeds 10; note exact ceiling instead of claiming <=10.
        capped_max_opts = round1_opts

    # Batched tournament with batch size 7 (+ none = 8 options per batch): final round has n_batches + none options.
    batch_size = 7
    n_batches = (n_total + batch_size - 1) // batch_size
    tournament_max_opts = max(batch_size + none, n_batches + none)

    return [
        RoutingPlan(
            strategy="flat",
            total_intents=n_total,
            max_options_per_call=n_total + none,
            avg_calls_per_turn=1.0,
            groups=1,
        ),
        RoutingPlan(
            strategy="grouped_2round",
            total_intents=n_total,
            max_options_per_call=max_grouped_opts,
            avg_calls_per_turn=2.0,
            groups=len(grouped),
        ),
        RoutingPlan(
            strategy="grouped_capped10",
            total_intents=n_total,
            max_options_per_call=capped_max_opts,
            avg_calls_per_turn=round(capped_avg_calls, 2),
            groups=len(grouped),
        ),
        RoutingPlan(
            strategy="batched_tournament_8",
            total_intents=n_total,
            max_options_per_call=tournament_max_opts,
            avg_calls_per_turn=float(n_batches + 1),
            groups=n_batches,
        ),
    ]
