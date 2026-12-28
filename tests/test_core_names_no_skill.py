"""The core should know no skill by name. It does today, so this is a ratchet: the count may fall, never rise."""

import re
from pathlib import Path

from onmysayso_router.route import SKILLS

CORE = Path(__file__).resolve().parents[1] / "core-py" / "household"
# Extra skill words used in the core beyond the router's SKILLS vocabulary.
EXTRA_SKILL_WORDS = (
    "questions",
    "game",
    "socratic",
    "audiobook",
    "media",
    "light",
    "weather",
    "home_assistant",
    "forget",
    "program",
    "web_search",
)
# Derived from SKILLS plus core-only skill names, anchored at identifier boundaries (allowing underscores and plurals).
SKILL_WORDS = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(w) for w in dict.fromkeys((*SKILLS, *EXTRA_SKILL_WORDS))) + r")(?:s|es)?(?![A-Za-z])",
    re.I,
)
# Every core file and how many skill-word occurrences it contains. A file not listed may contain none. Lower a number
# when you remove some; never raise one or add a file.
CEILING: dict[str, int] = {
    "__init__.py": 14,
    "action_facts.py": 9,
    "authority.py": 117,
    "brain.py": 508,
    "config.py": 102,
    "confirm.py": 4,
    "forget.py": 23,
    "home_route.py": 20,
    "listening.py": 1,
    "mcp_tools.py": 1,
    "media_route.py": 10,
    "memory_view.py": 6,
    "policy.py": 3,
    "programs.py": 73,
    "questions.py": 891,
    "questions_judge.py": 10,
    "recipe_route.py": 39,
    "request_log.py": 1,
    "reviews.py": 1,
    "skills.py": 51,
    "socratic.py": 11,
    "timers.py": 86,
    "wait_line.py": 2,
}


def counts(core: Path = CORE) -> dict[str, int]:
    found = {
        str(f.relative_to(core)): sum(len(SKILL_WORDS.findall(line)) for line in f.read_text().splitlines())
        for f in sorted(core.rglob("*.py"))
    }
    return {name: n for name, n in found.items() if n}


def test_the_core_names_skills_no_more_than_before() -> None:
    now = counts()
    grew = {n: (CEILING.get(n, 0), c) for n, c in now.items() if c > CEILING.get(n, 0)}
    assert grew == {}, "the core gained skill-name references (was, now): put them in the skill"
    shrank = {n: (c, now.get(n, 0)) for n, c in CEILING.items() if now.get(n, 0) < c}
    assert shrank == {}, "fewer skill-name references (was, now): lower CEILING to keep it that way"


def test_a_new_core_file_may_not_name_a_skill(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "new.py").write_text("TIMER = 1\n")
    assert counts(tmp_path) == {"sub/new.py": 1}


def test_router_skills_and_core_skill_names_match() -> None:
    for skill in (*SKILLS, "home_assistant", "forget", "program", "web_search"):
        assert SKILL_WORDS.search(f"if skill == {skill!r}:"), f"missing skill word {skill!r}"


def test_substrings_are_not_counted_as_skill_words() -> None:
    for line in ("abort immediately", "highlight", "slightly", "intermediate"):
        assert not SKILL_WORDS.search(line), f"substring matched in {line!r}"


def test_multiple_skill_words_on_one_line_are_each_counted(tmp_path: Path) -> None:
    (tmp_path / "dup.py").write_text("if skill in ('timer', 'calendar'):\n")
    assert counts(tmp_path) == {"dup.py": 2}
