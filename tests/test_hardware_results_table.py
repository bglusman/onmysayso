"""The published hardware results table matches the result files. Here, not in the library: a library's tests run
without the rest of the repository."""

from __future__ import annotations

import re
from pathlib import Path

from onmysayso_bench import hardware

RESULTS = Path(__file__).resolve().parents[1] / "evals" / "hardware" / "results"


def test_the_published_results_table_is_current_and_holds_no_address() -> None:
    readme = (RESULTS / "README.md").read_text(encoding="utf-8")
    assert readme == hardware.render_results_table(RESULTS)
    assert not re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", readme)
