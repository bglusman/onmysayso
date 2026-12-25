"""Per-utterance router score storage and offline replay of decision rules.

eval.py writes one JSONL file per backend under results/router_scores/ with the raw per-skill
scores (after any trained head) for every held-out utterance, both full text and the 60% prefix.
``replay`` re-applies ``decide`` with other parameters and rescores, with no model or API calls.

    uv run python -m onmysayso_bench.replay [--threshold 0.7] [--gap 0.15]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from onmysayso_bench.results import _results_dir
from onmysayso_router.route import RouteResult, decide, extract_params, underspecified_hint


def scores_dir() -> Path:
    return _results_dir() / "router_scores"


def scores_path(backend: str) -> Path:
    return scores_dir() / (re.sub(r"[^A-Za-z0-9._-]+", "_", backend) + ".jsonl")


def dump_scores(backend: str, rows: list[dict[str, Any]], variants: dict[str, list[RouteResult]],
                ) -> Path:
    """Overwrite the score file for ``backend`` (one current file per backend, like router.jsonl)."""
    p = scores_path(backend)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for variant, res in variants.items():
            for r, o in zip(rows, res, strict=True):
                f.write(json.dumps({
                    "backend": backend, "variant": variant, "id": r.get("id"), "text": r["text"],
                    "kind": r["kind"], "gold_skill": r["skill"], "gold_params": r["params"],
                    "scores": o.scores, "skill": o.skill, "ambiguous": o.ambiguous,
                    "params": o.params, "amb_hint": bool(o.extra.get("amb_hint", False)),
                    "latency_ms": o.latency_ms, "cost_usd": o.cost_usd,
                    "answers": o.extra.get("answers"),
                }, default=str) + "\n")
    return p


def load_scores(path: Path, variant: str = "full") -> list[dict[str, Any]]:
    return [d for ln in path.read_text().splitlines() if ln.strip()
            and (d := json.loads(ln))["variant"] == variant]


def replay(stored: list[dict[str, Any]], threshold: float = 0.7, ambiguity_gap: float = 0.15,
           head_hint: bool = True) -> tuple[list[dict[str, Any]], list[RouteResult]]:
    """Rebuild (rows, results) under a new decision rule, ready for eval.score.

    Params: the stored params are reused when the replayed skill equals the stored one (this keeps
    small_llm's own extraction); otherwise the shared rule extractor runs on the new skill.
    The backend's own ambiguity hint (e.g. Jev raw "underspecified" >= 0.7) still applies to a
    fall-through, as it did live. With ``head_hint`` (the current rule) the hint is
    recomputed from the stored answers, so head-mode arms recorded before the fix get it too;
    ``head_hint=False`` reproduces the stored live decisions.
    """
    rows, res = [], []
    for d in stored:
        skill, amb = decide(d["scores"], threshold=threshold, ambiguity_gap=ambiguity_gap)
        hint = d.get("amb_hint") or (head_hint and underspecified_hint(d.get("answers")))
        if skill is None and hint:
            amb = True
        params = d["params"] if skill == d["skill"] else extract_params(skill, d["text"])
        rows.append({"text": d["text"], "kind": d["kind"], "skill": d["gold_skill"],
                     "params": d["gold_params"]})
        res.append(RouteResult(skill, d["scores"], params, amb, d["latency_ms"], d["cost_usd"]))
    return rows, res


def main() -> None:
    from onmysayso_router.intents import score

    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--gap", type=float, default=0.15)
    ap.add_argument("--live-hint", action="store_true",
                    help="use only the stored hint (reproduces the recorded decisions)")
    a = ap.parse_args()
    for p in sorted(scores_dir().glob("*.jsonl")):
        m = score(*replay(load_scores(p), a.threshold, a.gap, head_hint=not a.live_hint))
        print(p.stem, {k: m[k] for k in ("skill_acc", "false_fast_path_rate",
                                         "ambiguity_detection", "ambiguous_flag_on_skill",
                                         "param_exact")})


if __name__ == "__main__":
    main()
