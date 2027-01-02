"""The published hardware results table matches the result files. Here, not in the library: a library's tests run
without the rest of the repository."""

from __future__ import annotations

import re
from pathlib import Path

from onmysayso_bench import hardware

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "hardware" / "results"
CONTACT = "hello@onmysayso.org"


def test_the_published_results_table_is_current_and_holds_no_address() -> None:
    readme = (RESULTS / "README.md").read_text(encoding="utf-8")
    assert readme == hardware.render_results_table(RESULTS)
    # the project's own public address is the one exception
    assert not re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", readme.replace(CONTACT, ""))


def test_every_submission_guide_offers_the_private_email_and_says_what_happens_to_it() -> None:
    for path in (RESULTS / "README.md", ROOT / "docs" / "BENCHMARKING.md", ROOT / ".github" / "ISSUE_TEMPLATE" / "hardware-benchmark.yml"):
        text = " ".join(path.read_text(encoding="utf-8").split())
        assert CONTACT in text, path.name
        assert "not an anonymous one" in text, path.name
        assert "published or added to this repository without your permission" in text, path.name
