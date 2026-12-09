"""Print results as markdown: blocked/pending rows first, then one table per experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from librarian_bench.results import _results_dir

MAX_METRICS = 6
MAX_NOTE = 120


def load(results_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: bad JSON: {exc}") from exc
    return rows


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _scalars(metrics: dict) -> str:
    items = [(k, v) for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None]
    return "; ".join(f"{k}={_fmt(v)}" for k, v in items[:MAX_METRICS])


def _cell(text: str) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= MAX_NOTE else text[: MAX_NOTE - 3] + "..."


def render(rows: list[dict]) -> str:
    out: list[str] = []
    not_ok = [r for r in rows if r.get("status") != "ok"]
    if not_ok:
        out += ["## Blocked or pending", "", "| spike | backend | status | notes |", "|---|---|---|---|"]
        out += [f"| {r['spike']} | {r['backend']} | {r['status']} | {_cell(r.get('notes', ''))} |" for r in not_ok]
        out.append("")
    spikes = sorted({r["spike"] for r in rows if r.get("status") == "ok"})
    for spike in spikes:
        out += [f"## {spike}", "", "| backend | machine | licence | key metrics |", "|---|---|---|---|"]
        for r in (r for r in rows if r["spike"] == spike and r.get("status") == "ok"):
            chip = (r.get("machine") or {}).get("chip", "")
            out.append(f"| {r['backend']} | {_cell(chip)} | {r.get('license', '')} | {_cell(_scalars(r.get('metrics') or {}))} |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> None:
    results_dir = Path(argv[1]) if len(argv) > 1 else _results_dir()
    print(render(load(results_dir)))


if __name__ == "__main__":
    main(sys.argv)
