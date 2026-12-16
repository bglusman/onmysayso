"""Summarize the route decision log and turn low-confidence utterances into labelled intents.

    python -m ha_voice_shim.route_report [route.jsonl] [--low 0.85] [--since 2026-12-14]
    python -m ha_voice_shim.route_report --label-template todo.jsonl     # rows to fill in by hand
    python -m ha_voice_shim.route_report --append-labeled todo.jsonl     # append the filled rows to intents.jsonl

The summary: counts by decision, skill-versus-LLM rate, how often hosted Jev won the race, latency percentiles
(route, skill, LLM, total), errors, and the list of low-confidence decisions worth labelling. Private and off-the-record turns are never listed or
labelled. A decision is low
confidence when the router flagged it ambiguous, or the top score is below ``--low``, or the shim declined the
router's skill.

Labelling: ``--label-template`` writes one row per low-confidence utterance with the router's guess and empty gold
fields. Fill ``skill`` (a name from librarian_router.route.SKILLS, or null), ``kind`` (skill | open | ambiguous) and
``params`` and run ``--append-labeled``; it validates every row and appends it to ``intents.jsonl`` with the next id
(split ``dev`` unless the row says ``test``; the dev split trains the head, so a new dev row changes routing).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_LOG = Path.home() / "ha-voice" / "logs" / "route.jsonl"
KINDS = ("skill", "open", "ambiguous")


def load(path: Path, since: str | None = None) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            print(f"skipping line {n}: not JSON", file=sys.stderr)
            continue
        if since is None or str(row.get("ts", "")) >= since:
            rows.append(row)
    return rows


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[max(0, min(len(v) - 1, math.ceil(q / 100 * len(v)) - 1))], 1)  # nearest rank


def low_confidence(rows: list[dict[str, Any]], low: float = 0.85) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if (r.get("privacy_mode") or "normal") != "normal":
            continue  # a private or off-the-record utterance is never offered for labelling (intents.jsonl is tracked)
        score = r.get("top_score")
        if r.get("ambiguous") or r.get("skill_declined") or (score is not None and score < low):
            out.append(r)
    return sorted(out, key=lambda r: (r.get("top_score") is None, r.get("top_score") or 0.0))


def summarize(rows: list[dict[str, Any]], low: float = 0.85) -> dict[str, Any]:
    n = len(rows)
    dec = Counter(r.get("decision") for r in rows)
    lat = {k: [r[k] for r in rows if r.get(k) is not None] for k in ("route_ms", "skill_ms", "llm_ms", "total_ms")}
    by_dec: dict[str, dict[str, float | None]] = {}
    for d in dec:
        t = [r["total_ms"] for r in rows if r.get("decision") == d and r.get("total_ms") is not None]
        by_dec[str(d)] = {"p50": pct(t, 50), "p95": pct(t, 95)}
    routed = [r for r in rows if r.get("router_used") in ("hosted", "local", "gemini-choice")]
    return {
        "utterances": n,
        "decisions": dict(dec),
        "skill_rate": round(dec["skill"] / n, 3) if n else None,
        "llm_rate": round((dec["llm"] + dec["ambiguous"]) / n, 3) if n else None,
        "skills_run": dict(Counter(r["skill"] for r in rows if r.get("skill"))),
        "declined": dict(Counter(r["skill_declined"] for r in rows if r.get("skill_declined"))),
        "router_used": dict(Counter(r.get("router_used") for r in rows)),
        "hosted_win_rate": round(sum(1 for r in routed if r.get("hosted_won")) / len(routed), 3) if routed else None,
        "latency_ms": {k: {"p50": pct(v, 50), "p90": pct(v, 90), "p95": pct(v, 95), "max": max(v) if v else None}
                       for k, v in lat.items()},
        "total_ms_by_decision": by_dec,
        "errors": dict(Counter(f"{r.get('decision')}: {r.get('error')}" for r in rows if r.get("result") == "error")),
        "low_confidence": len(low_confidence(rows, low)),
    }


def render(rows: list[dict[str, Any]], low: float = 0.85) -> str:
    s = summarize(rows, low)
    lines = [f"utterances: {s['utterances']}", f"decisions: {s['decisions']}",
             f"skill rate {s['skill_rate']}  llm rate {s['llm_rate']}  hosted won {s['hosted_win_rate']}",
             f"skills run: {s['skills_run']}", f"declined: {s['declined']}", f"router used: {s['router_used']}",
             "latency ms:"]
    lines += [f"  {k:9s} p50 {v['p50']}  p90 {v['p90']}  p95 {v['p95']}  max {v['max']}" for k, v in s["latency_ms"].items()]
    lines.append(f"total ms by decision: {s['total_ms_by_decision']}")
    lines.append(f"errors: {s['errors']}")
    lc = low_confidence(rows, low)
    lines.append(f"low-confidence decisions to label ({len(lc)}):")
    for r in lc:
        lines.append(f"  {r.get('ts', '')[:19]} {r.get('decision'):9s} top={r.get('top_skill')} {r.get('top_score')} "
                     f"runner-up={r.get('runner_up')} {r.get('runner_up_score')} "
                     f"{'declined: ' + r['skill_declined'] if r.get('skill_declined') else ''} | {r.get('text')!r}")
    return "\n".join(lines)


def label_template(rows: list[dict[str, Any]], low: float = 0.85) -> list[dict[str, Any]]:
    """One unlabelled row per distinct low-confidence utterance (off-the-record turns have no text and are skipped)."""
    seen, out = set(), []
    for r in low_confidence(rows, low):
        t = r.get("text")
        if t and t not in seen:
            seen.add(t)
            out.append({"text": t, "skill": None, "kind": "", "params": {},
                        "router_guess": {"top": r.get("top_skill"), "score": r.get("top_score"),
                                         "decision": r.get("decision")}})
    return out


def append_labeled(labeled: list[dict[str, Any]], intents: Path) -> list[dict[str, Any]]:
    """Validate owner-labelled rows and append them to intents.jsonl. Raises ValueError before writing anything."""
    from librarian_router.route import SKILLS
    existing = [json.loads(line) for line in intents.read_text().splitlines() if line.strip()]
    known = {r["text"] for r in existing}
    nid = max((r["id"] for r in existing), default=-1) + 1
    new = []
    for r in labeled:
        text, kind, skill = str(r.get("text") or "").strip(), r.get("kind"), r.get("skill")
        if not text:
            raise ValueError("a labelled row has no text")
        if kind not in KINDS:
            raise ValueError(f"{text!r}: kind must be one of {KINDS}, got {kind!r} (rows still unlabelled?)")
        if (kind == "skill") != (skill is not None) or (skill is not None and skill not in SKILLS):
            raise ValueError(f"{text!r}: kind skill needs a skill from {SKILLS}; other kinds need skill null")
        if text in known:
            continue  # already in the dataset
        known.add(text)
        new.append({"id": nid, "text": text, "skill": skill, "kind": kind, "params": r.get("params") or {},
                    "split": "test" if r.get("split") == "test" else "dev"})
        nid += 1
    with intents.open("a", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--low", type=float, default=0.85, help="top scores below this are low confidence")
    ap.add_argument("--since", help="only rows with ts >= this ISO prefix, e.g. 2026-12-14T09")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--label-template", type=Path, help="write unlabelled low-confidence rows here")
    ap.add_argument("--append-labeled", type=Path, help="append this file's labelled rows to intents.jsonl")
    ap.add_argument("--intents", type=Path, default=None, help="intents.jsonl (default: the librarian_router copy)")
    a = ap.parse_args(argv)
    if a.append_labeled:
        from librarian_router.intents import INTENTS
        labeled = [json.loads(x) for x in a.append_labeled.read_text(encoding="utf-8").splitlines() if x.strip()]
        added = append_labeled(labeled, a.intents or INTENTS)
        print(f"appended {len(added)} rows (of {len(labeled)}) to {a.intents or INTENTS}")
        return 0
    if not a.log.exists():
        print(f"no log at {a.log}", file=sys.stderr)
        return 1
    rows = load(a.log, a.since)
    if a.label_template:
        tpl = label_template(rows, a.low)
        a.label_template.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tpl), encoding="utf-8")
        print(f"wrote {len(tpl)} rows to {a.label_template}")
        return 0
    print(json.dumps(summarize(rows, a.low), indent=2) if a.json else render(rows, a.low))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
