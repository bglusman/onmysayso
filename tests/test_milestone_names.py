"""Milestones are "Slice 1..7": "M1", "M2" collide with Apple chip names, so "M<n>" in
docs may only mean a chip. Fails on milestone-style "M<n>" in docs, AGENTS.md, READMEs and workflows.

Allowed chip mentions: "M1 Ultra", "M1 Max", "M5 Pro", "Apple M1", "MacBook M5", "M3+" (a chip generation),
"Apple M1/M2", "Splash M1" (the M1 build), code spans, and the dev laptop "M5" ("the M5", "M5 Ollama"), except where it reads as a milestone ("in M5", "→ M5").
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = re.compile(r"\bM([0-9])\b")
CODE = re.compile(r"`[^`]*`")
CHIP_AFTER = re.compile(r"(?:\s(?:Ultra|Max|Pro)\b|\+)")
CHIP_BEFORE = re.compile(r"(?:(?:Apple|MacBook)\s|Apple M\d/|Splash[ -])$")
M5_AS_MILESTONE = re.compile(r"(?:\b(?:in|after|before|until|from|to)|→|^\s*\d+\.)\s+$")
M5_LAPTOP_AFTER = re.compile(r"(?:'s|\s(?:laptop|Ollama|mic|speakers|HF|env))\b")


def milestone_refs(text: str) -> list[str]:
    bad = []
    for n, line in enumerate(text.splitlines(), 1):
        line = CODE.sub("``", line)  # paths and commands in code spans are not prose
        for m in M.finditer(line):
            before, after = line[:m.start()], line[m.end():]
            if CHIP_AFTER.match(after) or CHIP_BEFORE.search(before):
                continue
            if m.group(1) == "5" and not (M5_AS_MILESTONE.search(before) and not M5_LAPTOP_AFTER.match(after)):
                continue
            bad.append(f"{n}: {line.strip()[:100]}")
    return bad


def doc_files() -> list[str]:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return [p for p in tracked if (p.startswith("docs/") and p.endswith(".md")) or p == "AGENTS.md"
            or (p.endswith("README.md") and p.startswith(("libs/", "apps/", "workers/")))
            or p.startswith(".github/workflows/")]


def test_docs_name_milestones_as_slices():
    found = {p: b for p in doc_files() if (b := milestone_refs((ROOT / p).read_text()))}
    assert found == {}


def test_seeded_milestone_names_are_caught():
    assert milestone_refs("Lands in M1.") and milestone_refs("the M2 comparison") and milestone_refs("5. M5: HA")
    assert milestone_refs("push-to-talk in M5.") and milestone_refs("moved to M7")


def test_chip_names_pass():
    ok = ("Studio A (M1 Ultra)", "Studio B M1 Max 64 GB", "Apple M2", "MacBook M5", "needs M3+",
          "Apple M1/M2 port", "Splash M1 1.7", "`Splash-M1/`", "on the M5", "the M5 Ollama fallback", "the M5's own mic", "in M5 Ollama", "Slice 1 ports it")
    assert [t for t in ok if milestone_refs(t)] == []
