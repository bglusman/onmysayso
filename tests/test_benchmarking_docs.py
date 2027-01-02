"""The benchmarking guide's example command (needs the repository, so not a library test)."""

from __future__ import annotations

from pathlib import Path

_DOCS = Path(__file__).resolve().parents[1] / "docs" / "BENCHMARKING.md"


def test_benchmarking_docs_example_uses_real_prompt_and_six_stages():
    doc = (_DOCS).read_text(encoding="utf-8")
    assert "five stages" not in doc.lower()
    assert "all six stages" in doc.lower()
    assert "--chat-cases core" in doc
    assert "--chat-cases base" not in doc
    assert "core-chat-v4.json" in doc
